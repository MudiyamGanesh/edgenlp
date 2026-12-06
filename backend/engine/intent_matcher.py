import gc
import os
import time
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from backend.config import MODELS_CACHE_DIR

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.50


@dataclass
class IntentCandidate:
    id: str
    name: str
    description: str


def compute_candidate_fingerprint(candidate: IntentCandidate) -> str:
    """Deterministic hash of candidate identity and text content."""
    raw = f"{candidate.id.strip()}::{candidate.name.strip().lower()}::{candidate.description.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class IntentEmbeddingMatcher:
    """
    On-device Semantic Intent Matcher using sentence embeddings (all-MiniLM-L6-v2).
    Compares input text against user-defined candidate intents via cosine similarity.
    Maintains a candidate embedding cache to avoid recomputing embeddings on every query.
    """

    def __init__(self, model_id: str = DEFAULT_EMBEDDING_MODEL):
        self.model_id = model_id
        self._tokenizer = None
        self._model = None
        self._ort_session = None
        self._device = "cpu"
        self._candidate_cache: Dict[str, np.ndarray] = {}

    def _get_onnx_path(self):
        slug = self.model_id.replace("/", "--").replace(" ", "_").strip()
        return MODELS_CACHE_DIR / slug / "model_int8.onnx"

    def unload(self):
        """Release cached model/session and tokenizer to free RAM."""
        had_model = self._model is not None or self._ort_session is not None or self._tokenizer is not None
        self._model = None
        self._ort_session = None
        self._tokenizer = None
        if had_model:
            gc.collect()

    def _ensure_model_loaded(self):
        if (self._model is not None or self._ort_session is not None) and self._tokenizer is not None:
            return
        if os.getenv("LOW_MEMORY_MODE", "").lower() in ("1", "true", "yes"):
            from backend.engine.inference import session_manager
            session_manager.invalidate_cache()
            gc.collect()
        from transformers import AutoTokenizer
        onnx_path = self._get_onnx_path()
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if onnx_path.exists():
                import onnxruntime as ort
                low_mem = os.getenv("LOW_MEMORY_MODE", "").lower() in ("1", "true", "yes")
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 2 if low_mem else 4
                sess_options.inter_op_num_threads = 1
                if low_mem:
                    sess_options.enable_cpu_mem_arena = False
                    sess_options.enable_mem_pattern = False
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                else:
                    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_session = ort.InferenceSession(str(onnx_path), sess_options, providers=["CPUExecutionProvider"])
            else:
                from transformers import AutoModel
                self._model = AutoModel.from_pretrained(self.model_id)
                self._model.eval()
                self._model.to(self._device)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load sentence embedding model '{self.model_id}': {str(e)}. "
                "Ensure network access for the first download or verify local cache."
            )

    def encode_texts(self, texts: List[str], max_length: int = 128) -> np.ndarray:
        """
        Encode a list of texts into normalized 384-dimensional sentence embeddings
        using mean pooling over token embeddings.
        """
        self._ensure_model_loaded()
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        # Clean and truncate texts safely
        cleaned_texts = [t.strip() if t and t.strip() else " " for t in texts]

        if self._ort_session is not None:
            inputs = self._tokenizer(
                cleaned_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np"
            )
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            token_embeddings = self._ort_session.run(None, ort_inputs)[0]
            mask = np.expand_dims(inputs["attention_mask"].astype(np.float32), axis=-1)
            sum_embeddings = np.sum(token_embeddings * mask, axis=1)
            sum_mask = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = sum_embeddings / sum_mask
            norm = np.linalg.norm(pooled, ord=2, axis=1, keepdims=True)
            return (pooled / np.clip(norm, a_min=1e-9, a_max=None)).astype(np.float32)

        import torch
        inputs = self._tokenizer(
            cleaned_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            token_embeddings = outputs[0]  # First element is last hidden state
            attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

            # Mean pooling
            sum_embeddings = torch.sum(token_embeddings * attention_mask, 1)
            sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
            pooled = sum_embeddings / sum_mask

            # L2 normalization for direct cosine similarity via dot product
            norm = torch.norm(pooled, p=2, dim=1, keepdim=True)
            normalized = pooled / torch.clamp(norm, min=1e-9)

            return normalized.cpu().numpy()

    def get_or_compute_candidate_embeddings(
        self,
        candidates: List[IntentCandidate]
    ) -> Tuple[np.ndarray, bool]:
        """
        Retrieve candidate embeddings from cache, computing only for new/modified candidates.
        Returns array of shape (N, 384) and a boolean indicating if full cache hit occurred.
        """
        embeddings_list = []
        all_cached = True

        for c in candidates:
            fp = compute_candidate_fingerprint(c)
            if fp in self._candidate_cache:
                embeddings_list.append(self._candidate_cache[fp])
            else:
                all_cached = False
                # Format: "Name: Description" for balanced representation
                candidate_text = f"{c.name.strip()}: {c.description.strip()}"
                emb = self.encode_texts([candidate_text])[0]
                self._candidate_cache[fp] = emb
                embeddings_list.append(emb)

        if not embeddings_list:
            return np.empty((0, 384), dtype=np.float32), True

        return np.array(embeddings_list, dtype=np.float32), all_cached

    def match(
        self,
        query: str,
        candidates: List[IntentCandidate],
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    ) -> Dict[str, Any]:
        """
        Match a query against user-defined candidates.
        Returns ranked candidates with cosine similarities and abstention status.
        """
        if not query or not query.strip():
            raise ValueError("Input query cannot be empty.")

        if not candidates:
            return {
                "text": query,
                "matched": False,
                "best_match": None,
                "status": "unmatched",
                "status_message": "No candidate intents provided.",
                "threshold": threshold,
                "candidates_ranked": [],
                "timing_ms": {"inference_time_ms": 0.0}
            }

        # Deduplicate candidates by id or name
        unique_candidates: List[IntentCandidate] = []
        seen_keys = set()
        for c in candidates:
            key = c.id.strip().lower() or c.name.strip().lower()
            if key not in seen_keys:
                seen_keys.add(key)
                unique_candidates.append(c)

        t0 = time.perf_counter()

        # 1. Encode query
        query_embedding = self.encode_texts([query])[0]

        # 2. Get candidate embeddings (cached when unchanged)
        candidate_embeddings, cache_hit = self.get_or_compute_candidate_embeddings(unique_candidates)

        # 3. Vectorized cosine similarity (dot product of L2 normalized vectors)
        # Result shape: (N,)
        similarities = np.dot(candidate_embeddings, query_embedding)
        # Clip to [-1.0, 1.0] for floating point safety
        similarities = np.clip(similarities, -1.0, 1.0)

        inference_time_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Rank candidates descending by similarity
        ranked_indices = np.argsort(-similarities)
        ranked_list = []
        for idx in ranked_indices:
            c = unique_candidates[idx]
            sim = round(float(similarities[idx]), 4)
            ranked_list.append({
                "id": c.id,
                "name": c.name,
                "description": c.description,
                "similarity_score": sim,
                "meets_threshold": bool(sim >= threshold)
            })

        top_match = ranked_list[0] if ranked_list else None
        is_matched = bool(top_match and top_match["similarity_score"] >= threshold)

        if is_matched:
            status = "matched"
            status_message = (
                f"Matched to '{top_match['name']}' with similarity {top_match['similarity_score']:.2f} "
                f"(>= threshold {threshold:.2f})."
            )
            best_match_result = top_match
        else:
            status = "unmatched"
            top_score = top_match['similarity_score'] if top_match else 0.0
            status_message = (
                f"No confident match: Highest similarity score was {top_score:.2f}, "
                f"which is below the threshold of {threshold:.2f}."
            )
            best_match_result = None

        return {
            "text": query,
            "matched": is_matched,
            "best_match": best_match_result,
            "top_candidate": top_match,
            "status": status,
            "status_message": status_message,
            "threshold": threshold,
            "candidates_ranked": ranked_list,
            "timing_ms": {
                "inference_time_ms": inference_time_ms
            },
            "encoding_details": {
                "model_id": self.model_id,
                "embedding_dim": 384,
                "cached_candidates_used": cache_hit,
                "total_candidates": len(unique_candidates)
            }
        }


# Global singleton instance
intent_matcher = IntentEmbeddingMatcher()
