FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LOW_MEMORY_MODE=true \
    DISABLE_FP32_EXACT=true

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r backend/requirements.txt

COPY backend ./backend
COPY data ./data
COPY results ./results

RUN mkdir -p /app/backend/models/pruned /app/backend/models/distilled /app/backend/models/mobile && \
    python -c "from backend.engine.quantizer import quantize_to_int8; quantize_to_int8('distilbert/distilbert-base-uncased-finetuned-sst-2-english')" && \
    rm -f /app/backend/models/distilbert--distilbert-base-uncased-finetuned-sst-2-english/model_fp32.onnx && \
    rm -rf /root/.cache/huggingface/hub/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english && \
    python -c "from transformers import AutoConfig, AutoTokenizer, AutoModel; AutoConfig.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
