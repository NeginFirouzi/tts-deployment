# Chatterbox Multilingual V3 TTS Server

Self-host [Chatterbox Multilingual V3](https://huggingface.co/ResembleAI/chatterbox) text-to-speech with one Docker command. It works as a drop-in replacement for OpenAI's `/v1/audio/speech` API.

- **23 languages**: `ar da de el en es fi fr he hi it ja ko ms nl no pl pt ru sv sw tr zh`
- **Voice cloning**: give it 10-30 seconds of someone speaking and it talks in that voice
- **Personas**: save a voice with its language and styles (calm, excited...) and call it by name
- **Long text**: split into chunks and joined automatically (up to 20,000 characters)
- **OpenAI SDK compatible**, with an optional [LiteLLM](https://github.com/BerriAI/litellm) proxy included

## Requirements

- Linux with an NVIDIA GPU (about 8 GB of VRAM is enough)
- [Docker](https://docs.docker.com/engine/install/) with Compose
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- About 20 GB of free disk space

Check that Docker can see your GPU. This should print your GPU table:

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

## Quick start

Copy this repository to your GPU machine (clone it, or use **Code → Download ZIP** on GitHub and unzip it), then open a terminal in the `chatterbox-v3` folder:

```bash
cd chatterbox-v3        # from the top of the downloaded repo
docker compose up -d --build
docker compose logs -f chatterbox-tts
```

The first start downloads about 3 GB of model weights. The server is ready when the log shows `Model ready`. Then check it:

```bash
curl http://localhost:8000/health
```

Generate your first clip:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello! This is my own text to speech server.", "response_format": "mp3"}' \
  -o hello.mp3
```

Open `hello.mp3`. That is the built-in voice. Next, add your own.

Interactive API docs are at http://localhost:8000/docs.

## Create a persona (your own voice)

A persona is a voice plus its settings. Each one is a folder in `personas/`, and changes take effect on the next request without a restart.

### 1. Record a reference clip

- 10-30 seconds of one person speaking naturally
- Quiet room, no music or echo
- Speak the way the persona should sound: the clip's tone becomes the persona's tone
- WAV, FLAC, MP3 or OGG, up to 25 MB

Only clone voices you have permission to use. Every generated clip carries Resemble AI's invisible PerTh watermark.

### 2. Upload it

```bash
curl -X POST http://localhost:8000/v1/personas \
  -F "name=maya" \
  -F "language=en" \
  -F "description=Friendly support agent" \
  -F "file=@maya_en.wav"
```

Optionally add a clip in another language, so the voice speaks it without an accent:

```bash
curl -X PUT http://localhost:8000/v1/personas/maya/references/fr -F "file=@maya_fr.wav"
```

Add styles:

```bash
curl -X PATCH http://localhost:8000/v1/personas/maya \
  -H "Content-Type: application/json" \
  -d '{"styles": {"calm": {"exaggeration": 0.3}, "excited": {"exaggeration": 0.8, "cfg_weight": 0.3}}}'
```

List or delete personas:

```bash
curl http://localhost:8000/v1/personas
curl -X DELETE http://localhost:8000/v1/personas/maya
```

### Or create it with files

```
personas/maya/
  persona.yaml
  en.wav
  fr.wav
```

```yaml
description: Friendly support agent
language: en            # used when a request names no language
references:             # language -> clip in this folder
  en: en.wav
  fr: fr.wav
exaggeration: 0.5
cfg_weight: 0.5
temperature: 0.8
speed: 1.0
styles:
  calm:
    exaggeration: 0.3
  excited:
    exaggeration: 0.8
    cfg_weight: 0.3
```

## Use a persona

Pick the voice with `name`, `name:style`, `name@language` or `name:style@language`:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"voice": "maya:excited@fr", "input": "Bonjour ! Comment puis-je vous aider ?"}' \
  -o maya.mp3
```

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
response = client.audio.speech.create(
    model="ResembleAI/chatterbox-multilingual-v3",
    voice="maya:calm@en",
    input="Thanks for calling. How can I help you today?",
    response_format="mp3",
)
response.write_to_file("maya.mp3")
```

### Request options

Settings are layered: server defaults, then the persona, then the style, then the request. Later ones win.

| Field | Default | What it does |
|---|---|---|
| `input` | required | The text to speak |
| `voice` | `default` | Persona, as shown above |
| `response_format` | `mp3` | `mp3`, `wav`, `flac`, `opus` or `pcm` (24 kHz, 16-bit) |
| `language` | persona's | Language code from the list at the top |
| `style` | none | One of the persona's styles |
| `exaggeration` | 0.5 | Emotion, 0-2. Higher is also faster |
| `cfg_weight` | 0.5 | How closely to follow the clip, 0-1. Lower is slower |
| `temperature` | 0.8 | Variation between takes |
| `speed` | 1.0 | 0.5-2. Stay near 1.0 for the cleanest sound |
| `seed` | none | Set it to make a take repeatable |

### Tuning tips

| Goal | Try |
|---|---|
| General use | `exaggeration 0.5`, `cfg_weight 0.5` |
| Speech too fast | Lower `exaggeration` and `cfg_weight` (e.g. 0.3) |
| Expressive or dramatic | `exaggeration 0.7` or more, `cfg_weight 0.3` |
| Accent from the wrong language | Add a clip in that language |

When the text's language has no matching clip, the server sets `cfg_weight` to 0 automatically to reduce accent carry-over.

## Optional: LiteLLM proxy

`docker compose up` also starts LiteLLM on port 4000, so you can serve this alongside other models behind one endpoint. Use model `openai/ResembleAI/chatterbox-multilingual-v3`:

```bash
curl http://localhost:4000/v1/audio/speech \
  -H "Content-Type: application/json" -H "Authorization: Bearer none" \
  -d '{"model": "openai/ResembleAI/chatterbox-multilingual-v3", "voice": "maya:calm", "input": "Hello there."}' \
  -o out.mp3
```

Pick personas through `voice` rather than extra fields, because the proxy may not forward extra fields. Manage personas on port 8000.

If you don't need LiteLLM, run only the TTS server with `docker compose up -d chatterbox-tts`.

## Security

Both ports listen on **localhost only**, and neither has a login by default.

- **Port 8000** can create and delete personas. Keep it private. To manage personas on a remote server, use an SSH tunnel (`ssh -L 8000:localhost:8000 you@your-server`) and open http://localhost:8000/docs.
- **Port 4000 (LiteLLM)** only generates speech. Before you open it to other machines, set an API key in `litellm_config.yaml`:

  ```yaml
  general_settings:
    master_key: sk-choose-a-long-random-key
  ```

  Then change `127.0.0.1:4000:4000` to `4000:4000` in `docker-compose.yml`, restart, and use that key in the `Authorization` header. Never publish your real key.

## Everyday commands

```bash
docker compose logs --tail 50 chatterbox-tts   # recent logs
docker compose restart chatterbox-tts          # restart
docker compose down                            # stop (personas and weights stay on disk)
docker compose up -d --build                   # rebuild after changing the code
```

Back up the `personas/` folder: it holds all your voices.

## Limitations

- **One request at a time.** Requests queue. For more throughput, run more containers behind LiteLLM.
- **No streaming.** The whole clip is generated and then returned.
- **Hebrew and Russian** skip some optional text preprocessing (diacritics and stress marks), so check how they sound.
- **Regional variants** such as `pt-BR` are treated as the base language (`pt`).

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA is not available` | Run the `docker run --gpus all ... nvidia-smi` check above and install the NVIDIA Container Toolkit |
| Container stays `starting` | The weights are still downloading. Watch `docker compose logs -f chatterbox-tts` |
| Build fails at the `pkuseg()` step | The build couldn't download the Chinese segmenter. Check your network or DNS and rebuild |
| `Unknown multilingual T3 model` | An old `chatterbox-tts` from PyPI was installed. Rebuild from `requirements.lock.txt` (don't `pip install chatterbox-tts`) |
| Port already in use | Change the left-hand port in `docker-compose.yml`, e.g. `127.0.0.1:8001:8000` |
| Wrong accent | Add a clip in the target language |

## Project files

| File | Purpose |
|---|---|
| `app/server.py` | API server and persona logic (FastAPI) |
| `personas/` | Your personas. `default` uses the built-in voice |
| `Dockerfile`, `docker-compose.yml` | Container image and services |
| `litellm_config.yaml` | LiteLLM model list |
| `requirements.in`, `requirements.lock.txt` | Dependencies, fully pinned |

## Why not `pip install chatterbox-tts` or vLLM?

- The PyPI package (0.1.7) is older than V3, so the lock file pins the GitHub commit that includes it.
- Chatterbox needs `torch 2.6`, `transformers 5.2` and `numpy<2`, so it gets its own image.
- vLLM does not support Chatterbox, so this uses a small FastAPI server.

To regenerate the lock file after editing `requirements.in`:

```bash
uv pip compile requirements.in --python-version 3.11 --python-platform x86_64-unknown-linux-gnu \
  --emit-index-url --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu124 -o requirements.lock.txt
```

## Credits

- Model: [Chatterbox by Resemble AI](https://github.com/resemble-ai/chatterbox), pinned at commit `5de7a54`
- [Model card on Hugging Face](https://huggingface.co/ResembleAI/chatterbox)

## License

[MIT](../LICENSE)
