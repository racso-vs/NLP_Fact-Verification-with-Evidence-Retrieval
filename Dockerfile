# Website of the fact-verification project (React front end + Python API, CPU image).
#
#   docker build -t fact-verification .
#   docker run --rm -p 8080:8080 fact-verification      # then open http://localhost:8080
#
# The verifier is models/checkpoints/deberta-v3-base-verifier if it is in the folder (after
# `make train`), otherwise the zero-shot model is downloaded during the build.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ .
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=8080
WORKDIR /app

# CPU-only torch first (much smaller than the default CUDA build), then the other packages.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
COPY --from=web /web/dist web/dist

# The processed data is copied from the folder when it exists (fresh clone: download it).
RUN if [ ! -f data/processed/scifact/corpus.jsonl ] || [ ! -f data/processed/climate_fever/corpus.jsonl ]; then \
      python data/scripts/download_data.py && python -m src.preprocessing; fi
# Models stored in the image, so the container starts without any download.
RUN python -m src.download_models --only demo
ENV HF_HUB_OFFLINE=1

EXPOSE 8080
CMD ["python", "-m", "server.api"]
