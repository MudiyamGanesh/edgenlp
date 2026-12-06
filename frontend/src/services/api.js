const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "https://edgenlp-backend.onrender.com/api";
const EXACT_API_BASE_URL = import.meta.env.VITE_EXACT_API_BASE_URL || "https://edgenlp-sentiment-exact.onrender.com/api";
const INTENT_API_BASE_URL = import.meta.env.VITE_INTENT_API_BASE_URL || "https://edgenlp-intent.onrender.com/api";

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error("Backend offline or unreachable");
  return res.json();
}

export async function fetchModels() {
  const res = await fetch(`${API_BASE_URL}/models`);
  if (!res.ok) throw new Error("Failed to load model registry");
  return res.json();
}

export async function predict(text, modelId, precision = "fp32") {
  const baseUrl = precision === "fp32" ? EXACT_API_BASE_URL : API_BASE_URL;
  const res = await fetch(`${baseUrl}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      model_id: modelId,
      precision
    })
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Inference failed" }));
    throw new Error(err.detail || "Prediction error");
  }
  return res.json();
}

export async function triggerBenchmark(modelId, texts = null, runsPerText = 15, warmupRuns = 3) {
  const res = await fetch(`${API_BASE_URL}/benchmark`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      texts,
      runs_per_text: runsPerText,
      warmup_runs: warmupRuns
    })
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Benchmark execution failed" }));
    throw new Error(err.detail || "Benchmark error");
  }
  return res.json();
}

export async function triggerEvaluation(modelId, dataset = "test_sentiment.json") {
  const res = await fetch(`${API_BASE_URL}/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      dataset
    })
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Evaluation failed" }));
    throw new Error(err.detail || "Evaluation error");
  }
  return res.json();
}

export function getExportUrl(exportType, target, modelId) {
  return `${API_BASE_URL}/export?export_type=${exportType}&target=${target}&model_id=${encodeURIComponent(modelId)}`;
}

export async function fetchDefaultIntentCandidates() {
  const res = await fetch(`${INTENT_API_BASE_URL}/intent/default-candidates`);
  if (!res.ok) throw new Error("Failed to load default intent candidates");
  return res.json();
}

export async function matchIntent(text, candidates = null, threshold = 0.3) {
  const res = await fetch(`${INTENT_API_BASE_URL}/intent/match`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      candidates,
      threshold
    })
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Intent matching failed" }));
    throw new Error(err.detail || "Intent matching error");
  }
  return res.json();
}

export async function evaluateIntentMatcher() {
  const res = await fetch(`${INTENT_API_BASE_URL}/intent/evaluate-matcher`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({})
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Intent evaluation failed" }));
    throw new Error(err.detail || "Intent evaluation error");
  }
  return res.json();
}


export async function triggerPrune(sparsity = 0.3) {
  const res = await fetch(`${API_BASE_URL}/optimize/prune?sparsity=${sparsity}`, {
    method: "POST"
  });
  if (!res.ok) throw new Error("Pruning failed");
  return res.json();
}

export async function triggerDistill() {
  const res = await fetch(`${API_BASE_URL}/optimize/distill`, {
    method: "POST"
  });
  if (!res.ok) throw new Error("Distillation failed");
  return res.json();
}
