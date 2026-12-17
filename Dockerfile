# Gradio demo of the fact-verification pipeline (CPU image).
#
#   docker build -t fact-verification .
#   docker run -p 7860:7860 fact-verification        # then open http://localhost:7860
#
# The build downloads the datasets and the demo models once (it needs internet). If
# models/checkpoints/deberta-v3-base-verifier exists in the folder (after `make train`), it
# is copied into the image and the demo uses it; otherwise it uses the zero-shot model.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# CPU-only torch first (much smaller than the default CUDA build), then the other packages.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Data: download and preprocess (the processed files are not in git).
RUN python data/scripts/download_data.py && python -m src.preprocessing
# Models used by the demo, stored in the image so the container starts without downloads.
RUN python -m src.download_models --only demo

EXPOSE 7860
CMD ["python", "app.py"]
