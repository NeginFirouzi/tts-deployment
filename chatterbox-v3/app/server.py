"""OpenAI-compatible TTS server for Chatterbox Multilingual V3, with personas."""
import io
import logging
import os
import re
import shutil
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml
from chatterbox.mtl_tts import SUPPORTED_LANGUAGES, ChatterboxMultilingualTTS
from fastapi import Body, FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("chatterbox-server")

# An empty HF_TOKEN would be sent to Hugging Face as an invalid "Bearer " header.
# The model is public, so no token is needed.
if not os.environ.get("HF_TOKEN"):
    os.environ.pop("HF_TOKEN", None)

MODEL_ID = os.getenv("MODEL_ID", "ResembleAI/chatterbox-multilingual-v3")
T3_MODEL = os.getenv("T3_MODEL", "v3")
DEVICE = os.getenv("DEVICE", "cuda")
PERSONAS_DIR = Path(os.getenv("PERSONAS_DIR", "/app/personas"))
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "20000"))
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "300"))
CHUNK_PAUSE_SECONDS = float(os.getenv("CHUNK_PAUSE_SECONDS", "0.12"))
MAX_CACHED_VOICES = int(os.getenv("MAX_CACHED_VOICES", "64"))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_CLIP_SECONDS, MAX_CLIP_SECONDS = 5.0, 120.0
# The generator stops at 1000 speech tokens (about 40 s), and these scripts use
# far more tokens per character than alphabetic ones.
DENSE_SCRIPT_CHUNK_CHARS = {"zh": 120, "ja": 120, "ko": 150}
# conds.pt, the voice used when a persona has no clips, is treated as English.
BUILTIN_VOICE_LANGUAGE = "en"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VOICE_RE = re.compile(r"^([a-z0-9][a-z0-9_-]*)(?::([a-z0-9_-]+))?(?:@([a-z_-]+))?$")
SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？؟।۔\n])\s*")
CLAUSE_RE = re.compile(r"(?<=[,;:،؛，、；：])\s*")
MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "flac": "audio/flac",
    "opus": "audio/ogg",
    "pcm": "audio/pcm",
}
DEFAULT_SETTINGS = {
    "exaggeration": 0.5,
    "cfg_weight": 0.5,
    "temperature": 0.8,
    "repetition_penalty": 1.2,
    "min_p": 0.05,
    "top_p": 1.0,
    "speed": 1.0,
}


class VoiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exaggeration: float | None = Field(None, ge=0.0, le=2.0)
    cfg_weight: float | None = Field(None, ge=0.0, le=1.0)
    temperature: float | None = Field(None, gt=0.0, le=5.0)
    repetition_penalty: float | None = Field(None, ge=1.0, le=2.0)
    min_p: float | None = Field(None, ge=0.0, le=1.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    speed: float | None = Field(None, ge=0.5, le=2.0)


class Persona(VoiceSettings):
    description: str = ""
    language: str = "en"
    references: dict[str, str] = Field(default_factory=dict)
    styles: dict[str, VoiceSettings] = Field(default_factory=dict)


class SpeechRequest(VoiceSettings):
    # Clients such as the OpenAI SDK may send fields this server does not use.
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    input: str = Field(min_length=1)
    voice: str = "default"
    response_format: Literal["mp3", "wav", "flac", "opus", "pcm"] = "mp3"
    language: str | None = None
    style: str | None = None
    seed: int | None = None


def normalize_language(language: str) -> str:
    code = language.strip().lower().replace("_", "-").split("-")[0]
    if code not in SUPPORTED_LANGUAGES:
        raise HTTPException(422, f"Unsupported language '{language}'. Supported: {', '.join(SUPPORTED_LANGUAGES)}")
    return code


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise HTTPException(422, "Persona name must match [a-z0-9][a-z0-9_-]* (max 64 characters)")
    return name


def persona_path(name: str) -> Path:
    return PERSONAS_DIR / check_name(name)


def load_persona(name: str) -> Persona:
    file = persona_path(name) / "persona.yaml"
    if not file.is_file():
        raise HTTPException(404, f"Unknown persona '{name}'. Available: {', '.join(persona_names())}")
    try:
        return Persona.model_validate(yaml.safe_load(file.read_text(encoding="utf-8")) or {})
    except (yaml.YAMLError, ValidationError) as e:
        raise HTTPException(500, f"Invalid {name}/persona.yaml: {e}") from e


def save_persona(name: str, persona: Persona) -> None:
    file = persona_path(name) / "persona.yaml"
    data = persona.model_dump(exclude_none=True)
    data["styles"] = {k: v.model_dump(exclude_none=True) for k, v in persona.styles.items()}
    tmp = file.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp.replace(file)


def persona_names() -> list[str]:
    if not PERSONAS_DIR.is_dir():
        return []
    return sorted(p.name for p in PERSONAS_DIR.iterdir() if NAME_RE.match(p.name) and (p / "persona.yaml").is_file())


def read_clip(file: UploadFile) -> tuple[np.ndarray, int]:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Reference clip is larger than 25 MB")
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:
        raise HTTPException(422, "Could not decode the clip. Upload WAV, FLAC, MP3 or OGG.") from e
    duration = len(audio) / sr
    if not MIN_CLIP_SECONDS <= duration <= MAX_CLIP_SECONDS:
        raise HTTPException(422, f"Clip is {duration:.1f}s; it must be {MIN_CLIP_SECONDS:.0f}-{MAX_CLIP_SECONDS:.0f}s (10-30s is best)")
    return audio.mean(axis=1), sr


def write_reference(name: str, persona: Persona, language: str, audio: np.ndarray, sr: int) -> None:
    filename = f"{language}.wav"
    sf.write(persona_path(name) / filename, audio, sr, subtype="PCM_16")
    persona.references[language] = filename


def split_text(text: str, language: str) -> list[str]:
    limit = min(MAX_CHUNK_CHARS, DENSE_SCRIPT_CHUNK_CHARS.get(language, MAX_CHUNK_CHARS))
    pieces: list[str] = []
    for sentence in SENTENCE_RE.split(text):
        sentence = sentence.strip()
        if len(sentence) <= limit:
            pieces.append(sentence)
            continue
        for clause in CLAUSE_RE.split(sentence):
            clause = clause.strip()
            while len(clause) > limit:
                cut = clause.rfind(" ", 0, limit)
                cut = cut if cut > 0 else limit
                pieces.append(clause[:cut].strip())
                clause = clause[cut:].strip()
            pieces.append(clause)

    chunks: list[str] = []
    for piece in pieces:
        if not re.search(r"\w", piece):
            continue
        if chunks and len(chunks[-1]) + len(piece) + 1 <= limit:
            chunks[-1] = f"{chunks[-1]} {piece}"
        else:
            chunks.append(piece)
    return chunks


class Engine:
    """Owns the model. A lock is required because generate() reads model.conds."""

    def __init__(self) -> None:
        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this container. Check the Docker GPU setup.")
        log.info("Loading Chatterbox Multilingual t3_model=%s on %s", T3_MODEL, DEVICE)
        self.model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE, t3_model=T3_MODEL)
        self.builtin_conds = self.model.conds
        self.voices: OrderedDict[tuple[str, float], Any] = OrderedDict()
        self.lock = threading.Lock()
        log.info("Model ready, sample rate %s", self.model.sr)

    def _select_voice(self, clip: Path | None) -> None:
        if clip is None:
            if self.builtin_conds is None:
                raise HTTPException(422, "This persona has no reference clip and the model has no built-in voice")
            self.model.conds = self.builtin_conds
            return
        # mtime in the key means replacing a clip takes effect without a restart.
        key = (str(clip), clip.stat().st_mtime)
        if key not in self.voices:
            with torch.no_grad():
                self.model.prepare_conditionals(str(clip))
            self.voices[key] = self.model.conds
            if len(self.voices) > MAX_CACHED_VOICES:
                self.voices.popitem(last=False)
        self.voices.move_to_end(key)
        self.model.conds = self.voices[key]

    def synthesize(self, chunks: list[str], language: str, clip: Path | None, settings: dict, seed: int | None) -> np.ndarray:
        generate_args = {k: v for k, v in settings.items() if k != "speed"}
        pause = np.zeros(int(CHUNK_PAUSE_SECONDS * self.model.sr), dtype=np.float32)
        parts: list[np.ndarray] = []
        with self.lock:
            if seed is not None:
                torch.manual_seed(seed)
            self._select_voice(clip)
            for i, chunk in enumerate(chunks):
                wav = self.model.generate(chunk, language_id=language, **generate_args)
                if i:
                    parts.append(pause)
                parts.append(wav.squeeze(0).cpu().numpy())
        audio = np.concatenate(parts)
        if settings["speed"] != 1.0:
            audio = librosa.effects.time_stretch(audio, rate=settings["speed"])
        return audio


engine: Engine | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    PERSONAS_DIR.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    yield


app = FastAPI(title="Chatterbox Multilingual V3", lifespan=lifespan)


def resolve_voice(req: SpeechRequest) -> tuple[str, str, Path | None, dict]:
    match = VOICE_RE.match(req.voice.strip().lower())
    if not match:
        raise HTTPException(422, "voice must look like name, name:style, name@lang or name:style@lang")
    name, voice_style, voice_language = match.groups()
    persona = load_persona(name)
    language = normalize_language(req.language or voice_language or persona.language)

    settings = dict(DEFAULT_SETTINGS)
    settings.update(persona_settings(persona))
    style = req.style or voice_style
    if style:
        if style not in persona.styles:
            raise HTTPException(404, f"Persona '{name}' has no style '{style}'. Available: {', '.join(persona.styles) or 'none'}")
        settings.update(persona_settings(persona.styles[style]))
    settings.update(persona_settings(req))

    clip_language = language if language in persona.references else persona.language
    if clip_language not in persona.references and persona.references:
        clip_language = next(iter(persona.references))
    clip = None
    if persona.references:
        directory = persona_path(name).resolve()
        clip = (directory / persona.references[clip_language]).resolve()
        if not clip.is_relative_to(directory) or not clip.is_file():
            raise HTTPException(500, f"Persona '{name}' points to a missing clip: {persona.references[clip_language]}")
    else:
        clip_language = BUILTIN_VOICE_LANGUAGE

    # Model card guidance: when clip and text languages differ, cfg_weight=0
    # stops the clip's accent carrying over. An explicit request value still wins.
    if clip_language != language and req.cfg_weight is None:
        settings["cfg_weight"] = 0.0
    return name, language, clip, settings


def persona_settings(source: VoiceSettings) -> dict:
    return {k: v for k in DEFAULT_SETTINGS if (v := getattr(source, k)) is not None}


def encode_audio(audio: np.ndarray, sr: int, response_format: str) -> bytes:
    audio = np.clip(audio, -1.0, 1.0)
    if response_format == "pcm":
        return (audio * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    if response_format == "opus":
        sf.write(buffer, audio, sr, format="OGG", subtype="OPUS")
    else:
        sf.write(buffer, audio, sr, format=response_format.upper())
    return buffer.getvalue()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_ID, "t3_model": T3_MODEL}


@app.get("/v1/models")
def models() -> dict:
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "resemble-ai"}]}


@app.get("/v1/languages")
def languages() -> dict:
    return SUPPORTED_LANGUAGES


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest) -> Response:
    if len(req.input) > MAX_INPUT_CHARS:
        raise HTTPException(413, f"input is longer than {MAX_INPUT_CHARS} characters")
    name, language, clip, settings = resolve_voice(req)
    chunks = split_text(req.input, language)
    if not chunks:
        raise HTTPException(422, "input contains no speakable text")
    log.info("persona=%s language=%s chunks=%d chars=%d", name, language, len(chunks), len(req.input))
    audio = engine.synthesize(chunks, language, clip, settings, req.seed)
    return Response(encode_audio(audio, engine.model.sr, req.response_format), media_type=MEDIA_TYPES[req.response_format])


@app.get("/v1/personas")
def list_personas() -> dict:
    result = {}
    for name in persona_names():
        try:
            result[name] = load_persona(name).model_dump(exclude_none=True)
        except HTTPException as e:
            result[name] = {"error": e.detail}
    return {"personas": result}


@app.get("/v1/personas/{name}")
def get_persona(name: str) -> dict:
    return load_persona(name).model_dump(exclude_none=True)


@app.post("/v1/personas", status_code=201)
def create_persona(
    name: str = Form(...),
    language: str = Form("en"),
    description: str = Form(""),
    file: UploadFile = File(...),
) -> dict:
    directory = persona_path(name)
    language = normalize_language(language)
    if directory.exists():
        raise HTTPException(409, f"Persona '{name}' already exists")
    audio, sr = read_clip(file)
    directory.mkdir(parents=True)
    persona = Persona(description=description, language=language)
    write_reference(name, persona, language, audio, sr)
    save_persona(name, persona)
    return persona.model_dump(exclude_none=True)


@app.patch("/v1/personas/{name}")
def update_persona(name: str, changes: dict[str, Any] = Body(...)) -> dict:
    current = load_persona(name).model_dump(exclude_none=True)
    try:
        persona = Persona.model_validate(current | changes)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False, include_input=False)) from e
    persona.language = normalize_language(persona.language)
    save_persona(name, persona)
    return persona.model_dump(exclude_none=True)


@app.put("/v1/personas/{name}/references/{language}")
def put_reference(name: str, language: str, file: UploadFile = File(...)) -> dict:
    persona = load_persona(name)
    language = normalize_language(language)
    audio, sr = read_clip(file)
    write_reference(name, persona, language, audio, sr)
    save_persona(name, persona)
    return persona.model_dump(exclude_none=True)


@app.delete("/v1/personas/{name}")
def delete_persona(name: str) -> dict:
    if name == "default":
        raise HTTPException(400, "The default persona cannot be deleted")
    load_persona(name)
    shutil.rmtree(persona_path(name))
    return {"deleted": name}
