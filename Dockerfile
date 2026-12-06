FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    LOW_MEMORY_MODE=true

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r backend/requirements.txt

COPY backend ./backend
COPY data ./data
COPY results ./results

RUN mkdir -p /app/backend/models/pruned /app/backend/models/distilled /app/backend/models/mobile /app/backend/models/sentence-transformers--all-MiniLM-L6-v2 && \
    python -c "from backend.engine.quantizer import quantize_to_int8; quantize_to_int8('distilbert/distilbert-base-uncased-finetuned-sst-2-english')" && \
    python -c "import torch, onnxruntime.quantization as oq; from transformers import AutoTokenizer, AutoModel; m_id='sentence-transformers/all-MiniLM-L6-v2'; tok=AutoTokenizer.from_pretrained(m_id); mod=AutoModel.from_pretrained(m_id); mod.eval(); inp=tok('hello', return_tensors='pt'); fp32='/tmp/minilm_fp32.onnx'; out='/app/backend/models/sentence-transformers--all-MiniLM-L6-v2/model_int8.onnx'; torch.onnx.export(mod, (inp['input_ids'], inp['attention_mask']), fp32, input_names=['input_ids','attention_mask'], output_names=['last_hidden_state'], dynamic_axes={'input_ids':{0:'batch',1:'seq'},'attention_mask':{0:'batch',1:'seq'},'last_hidden_state':{0:'batch',1:'seq'}}, opset_version=14); oq.quantize_dynamic(fp32, out, weight_type=oq.QuantType.QInt8)" && \
    rm -f /tmp/minilm_fp32.onnx && \
    rm -rf /root/.cache/huggingface/hub/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english /root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2 && \
    python -c "from transformers import AutoConfig, AutoTokenizer; AutoConfig.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased-finetuned-sst-2-english'); AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
