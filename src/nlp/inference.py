"""Run the trained DistilBERT checkpoint over arbitrary text, for use outside the eval loop
(event feature construction, the API, the simulated-stream demo)."""

from __future__ import annotations

from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import PROJECT_ROOT, load_config
from src.nlp.dataset import ID_TO_LABEL
from src.vision.model import get_device

# classes that indicate the post is at least plausibly about an actual wildfire situation --
# "false_alarm_noise" is deliberately EXCLUDED: a post that says "turned out not to be a fire"
# should count as low relevance, not high, even though it's topically about a fire.
_RELEVANT_LABELS = {"active_report", "smoke_observation", "evacuation_impact"}


@lru_cache(maxsize=1)
def _load_checkpoint():
    cfg = load_config("nlp")
    ckpt_dir = PROJECT_ROOT / cfg["checkpoint_dir"] / "distilbert_best.pt"
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def score_texts(texts: list[str], max_length: int = 128) -> list[dict]:
    """Return, per text: predicted_label, label_probabilities (dict), and a scalar
    `relevance_probability` = summed probability mass on the "active fire situation" classes.
    """
    if not texts:
        return []
    tokenizer, model, device = _load_checkpoint()
    encoding = tokenizer(
        texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt"
    ).to(device)
    logits = model(**encoding).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()

    results = []
    for row in probs:
        label_probs = {ID_TO_LABEL[i]: float(p) for i, p in enumerate(row)}
        relevance = sum(p for label, p in label_probs.items() if label in _RELEVANT_LABELS)
        predicted_label = max(label_probs, key=label_probs.get)
        results.append(
            {
                "predicted_label": predicted_label,
                "label_probabilities": label_probs,
                "relevance_probability": relevance,
            }
        )
    return results
