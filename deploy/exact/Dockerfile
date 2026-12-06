FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1
WORKDIR /build

RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install transformers onnx onnxscript

RUN mkdir -p /export/tokenizer && \
    python -c "import torch; from transformers import AutoTokenizer, AutoModelForSequenceClassification; m='distilbert/distilbert-base-uncased-finetuned-sst-2-english'; tok=AutoTokenizer.from_pretrained(m); tok.save_pretrained('/export/tokenizer'); mod=AutoModelForSequenceClassification.from_pretrained(m); mod.eval(); inp=tok('hello', return_tensors='pt'); torch.onnx.export(mod, (inp['input_ids'], inp['attention_mask']), '/export/model_fp32.onnx', input_names=['input_ids','attention_mask'], output_names=['logits'], dynamic_axes={'input_ids':{0:'batch',1:'seq'},'attention_mask':{0:'batch',1:'seq'},'logits':{0:'batch'}}, opset_version=14)"

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    EXACT_MODEL_DIR=/app/model

WORKDIR /app

COPY requirements-exact.txt ./requirements-exact.txt
RUN pip install --upgrade pip && pip install -r requirements-exact.txt

COPY --from=builder /export /app/model
COPY exact_server.py ./exact_server.py

EXPOSE 10000

CMD ["sh", "-c", "uvicorn exact_server:app --host 0.0.0.0 --port ${PORT:-10000}"]
