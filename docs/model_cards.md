# Model Cards

Following the spirit of Mitchell et al. (2019), "Model Cards for Model Reporting," for each of the
three trained models in this project.

---

## Vision: ResNet-18 / ResNet-50 wildfire tile classifier

**Purpose:** binary classification of a 350×350px satellite tile as containing visible wildfire
evidence or not. One input signal among several feeding event-level fusion — not a standalone
detector.

**Architecture:** ResNet-18 (primary/production) and ResNet-50 (comparison), ImageNet-pretrained,
final FC layer replaced for 2-class output, backbone frozen for 2 warm-up epochs then fine-tuned.

**Training data:** Kaggle `wildfire-prediction-dataset` (REAL), 27,656 tiles surviving a
geographic-block leakage-safe re-split (19,375 train / 4,256 valid / 4,025 test) — see
[data.md](data.md) for why the shipped splits weren't trusted as-is.

**Evaluation data:** the held-out geographic-block test split (4,025 tiles), never seen during
training or model selection.

**Metrics** (test set):

| architecture | ROC-AUC | PR-AUC | precision | recall | F1 | accuracy |
|---|---|---|---|---|---|---|
| ResNet-18 | 0.9995 | 0.9996 | 0.9869 | 0.9918 | 0.9893 | 0.9883 |
| ResNet-50 | 0.9998 | 0.9998 | 0.9936 | 0.9950 | 0.9943 | 0.9938 |

**Intended use:** research/portfolio demonstration of satellite fire-tile classification and its
role in a multimodal corroboration pipeline. Not validated for, and not intended for, operational
wildfire detection or emergency response.

**Known limitations / failure modes:** see [error_analysis.md](error_analysis.md) — at least one
concrete false-negative example suggests possible label-quality issues in the source dataset
(a "wildfire"-labeled tile with no visible fire signature); the dataset's own geographic coverage
(Canada) may not represent fire behavior/vegetation in other regions.

**Explainability:** Grad-CAM against the final residual block (`src/vision/explain.py`); see
[error_analysis.md](error_analysis.md) for real example heatmaps.

---

## NLP: DistilBERT wildfire relevance/context classifier

**Purpose:** classify a short social-media-style post into one of 6 classes describing its
wildfire relevance and context (`not_wildfire`, `active_report`, `smoke_observation`,
`evacuation_impact`, `general_discussion`, `false_alarm_noise`).

**Architecture:** `distilbert-base-uncased`, sequence-classification head, fine-tuned end-to-end.

**Training data:** SYNTHETIC, template-generated (`src/nlp/synthetic_generator.py`), 5,954 posts
from 80 templates, template-disjoint stratified split (4,151/1,038/765 roughly by post count) —
see [data.md](data.md) for why the split protocol matters here specifically.

**Evaluation data:** the template-disjoint synthetic test split (SYNTHETIC), plus a real held-out
cross-domain check against 1,191 real, human-labeled CrisisLexT26 tweets (REAL, binary-collapsed,
never trained on) — see [experiments.md](experiments.md).

**Metrics** (synthetic test split): accuracy 0.8534, macro F1 0.8342, weighted F1 0.8490.

**Intended use:** research demonstration of text-based wildfire-relevance classification, trained
on synthetic data because no adequate real, redistributable, full-text corpus with this label
taxonomy exists publicly (see [data.md](data.md)). Not validated on organic real-world social
media at scale.

**Known limitations / failure modes:** see [error_analysis.md](error_analysis.md) — real,
measured confusion between `active_report`/`smoke_observation`/`false_alarm_noise` (shared fire
vocabulary, different narrative framing); a model trained purely on synthetic text carries real
risk of not transferring perfectly to genuine social-media register despite the template-disjoint
split and CrisisLex cross-check.

---

## Fusion: baseline weighted sum + learned GradientBoostingClassifier

**Purpose:** combine vision probability, text probability, spatial compatibility, temporal
compatibility, source count, and data-quality score into a single event-level wildfire
corroboration confidence.

**Architecture:** (1) a fixed, interpretable weighted sum (no training) and (2) a
`GradientBoostingClassifier` (150 estimators, depth 3, learning rate 0.05) trained on all 6
features — see [methodology.md](methodology.md) for why a GBM was chosen over a neural fusion net
at this data scale.

**Training data:** 300 constructed demo events (150 real FIRMS-derived positives, 150 constructed
negatives), event-level hash split (197 train / 56 valid / 47 test) — see [data.md](data.md) §4
for the full construction methodology and its honest caveats.

**Evaluation data:** the 47-event held-out test split, plus a dedicated 19-event
"vision-uncertain" subset used to test the project's actual research question — see
[experiments.md](experiments.md).

**Metrics** (test set): baseline ROC-AUC 0.9542 / F1 0.8814; learned ROC-AUC 0.9469 / F1 0.9057.
Ablation study (6 feature-subset experiments × 2 subsets) reported in full in
[experiments.md](experiments.md), including the headline finding: fusion recovers ROC-AUC from
0.556 (vision alone, vision-uncertain subset) to 0.789 (vision+NLP+spatial).

**Intended use:** research demonstration of multimodal event-level fusion and ablation
methodology. The 300-event evaluation set is small (project spec's own scale for a laptop-scale
capstone) — see [limitations.md](limitations.md) for the explicit statistical-power caveat.

**Known limitations / failure modes:** see [error_analysis.md](error_analysis.md) — the hardest
real error mode is a negative (no real fire) event whose attached posts include a
spatially/temporally-aligned "misleading false alarm," combined with an also-uncertain vision
score; this is the single hardest case in the dataset by construction, and fusion performance is
weakest exactly there.
