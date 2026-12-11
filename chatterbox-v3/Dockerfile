FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore

# git: Chatterbox and Perth install from GitHub. build-essential: spacy-pkuseg
# may compile from source. The torch wheels bundle the CUDA runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.lock.txt /tmp/requirements.lock.txt
# --no-deps: the lock is complete, and pip's resolver rejects the Perth commit pin
# because Chatterbox requests the same package as @master.
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements.lock.txt
RUN pip check

# Fail the build early if V3 or the watermarker is missing. Perth's import error
# is swallowed by the package, so it has to be checked explicitly.
RUN python -c "from chatterbox.mtl_tts import MULTILINGUAL_T3_MODELS as m; assert 'v3' in m" && \
    python -c "import perth; assert perth.PerthImplicitWatermarker is not None"

# Bake in the Chinese segmenter model: the tokenizer loads it at every startup.
RUN python -c "from spacy_pkuseg import pkuseg; pkuseg()"

COPY app/server.py /app/server.py

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
