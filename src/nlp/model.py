"""DistilBERT sequence-classification model factory."""

from __future__ import annotations

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.config import load_config
from src.nlp.dataset import ID_TO_LABEL, LABEL_TO_ID


def build_tokenizer() -> PreTrainedTokenizerBase:
    cfg = load_config("nlp")["model"]
    return AutoTokenizer.from_pretrained(cfg["architecture"])


def build_model() -> PreTrainedModel:
    cfg = load_config("nlp")["model"]
    return AutoModelForSequenceClassification.from_pretrained(
        cfg["architecture"],
        num_labels=cfg["num_labels"],
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
