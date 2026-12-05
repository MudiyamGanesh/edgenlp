from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class ModelTask(str, Enum):
    SENTIMENT = "sentiment"
    INTENT = "intent"
    DECISION = "decision"


class Precision(str, Enum):
    FP32 = "fp32"
    INT8 = "int8"


@dataclass
class ModelMetadata:
    model_id: str
    name: str
    task: ModelTask
    architecture: str
    license: str
    description: str
    parameter_count_million: float
    num_classes: Optional[int] = None
    classes: List[str] = field(default_factory=list)
    dataset: Optional[str] = None
    is_default: bool = False
    is_optional: bool = False
    notes: Optional[str] = None


SUPPORTED_MODELS: Dict[str, ModelMetadata] = {
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": ModelMetadata(
        model_id="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        name="DistilBERT SST-2 (Sentiment)",
        task=ModelTask.SENTIMENT,
        architecture="DistilBERT",
        license="Apache-2.0",
        description="Stanford Sentiment Treebank fine-tuned DistilBERT for binary sentiment classification.",
        parameter_count_million=66.95,
        num_classes=2,
        classes=["NEGATIVE", "POSITIVE"],
        dataset="SST-2",
        is_default=True,
        is_optional=False,
        notes="Standard edge NLP baseline. Fast CPU latency and high accuracy."
    ),
    "transformersbook/distilbert-base-uncased-distilled-clinc": ModelMetadata(
        model_id="transformersbook/distilbert-base-uncased-distilled-clinc",
        name="DistilBERT CLINC150 (Intent)",
        task=ModelTask.INTENT,
        architecture="DistilBERT",
        license="Apache-2.0",
        description="DistilBERT fine-tuned on CLINC150 across 10 conversational domains.",
        parameter_count_million=66.95,
        num_classes=151,
        dataset="CLINC150",
        is_default=True,
        is_optional=False,
        notes="Official NLP with Transformers book checkpoint for multi-domain intent classification."
    ),
    "lxyuan/banking-intent-distilbert-classifier": ModelMetadata(
        model_id="lxyuan/banking-intent-distilbert-classifier",
        name="DistilBERT Banking77 (Intent Alternative)",
        task=ModelTask.INTENT,
        architecture="DistilBERT",
        license="Apache-2.0",
        description="DistilBERT fine-tuned on the BANKING77 dataset for 77 financial service intents.",
        parameter_count_million=66.95,
        num_classes=77,
        dataset="BANKING77",
        is_default=False,
        is_optional=False,
        notes="Alternative intent classification benchmark focusing on banking customer service."
    ),
    "sentence-transformers/all-MiniLM-L6-v2": ModelMetadata(
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        name="MiniLM-L6-v2 (Semantic Intent Embeddings)",
        task=ModelTask.INTENT,
        architecture="BERT-6L-384D",
        license="Apache-2.0",
        description="Sentence embedding model for open-domain candidate intent matching via cosine similarity.",
        parameter_count_million=22.71,
        dataset="Sentence-Transformers",
        is_default=True,
        is_optional=False,
        notes="384-dimensional dense embeddings for open-domain intent candidate ranking."
    ),
    "distilbert-sst2-pruned": ModelMetadata(
        model_id="distilbert-sst2-pruned",
        name="DistilBERT SST-2 (Magnitude Pruned)",
        task=ModelTask.SENTIMENT,
        architecture="DistilBERT-Pruned",
        license="Apache-2.0",
        description="DistilBERT SST-2 with unstructured magnitude weight pruning on linear projections.",
        parameter_count_million=66.95,
        num_classes=2,
        classes=["NEGATIVE", "POSITIVE"],
        dataset="SST-2",
        is_default=False,
        is_optional=False,
        notes="Evaluates weight sparsity impact on edge CPU inference and file compression."
    ),
    "bert-tiny-sst2-distilled": ModelMetadata(
        model_id="bert-tiny-sst2-distilled",
        name="BERT-Tiny SST-2 (Distilled Student)",
        task=ModelTask.SENTIMENT,
        architecture="BERT-2L-128D",
        license="Apache-2.0",
        description="Ultra-compact 2-layer student distilled from DistilBERT teacher using temperature scaling.",
        parameter_count_million=4.38,
        num_classes=2,
        classes=["NEGATIVE", "POSITIVE"],
        dataset="SST-2",
        is_default=False,
        is_optional=False,
        notes="15.2x smaller than DistilBERT teacher. Suitable for mobile and edge gateways."
    )
}


def get_model_metadata(model_id: str) -> Optional[ModelMetadata]:
    return SUPPORTED_MODELS.get(model_id)
