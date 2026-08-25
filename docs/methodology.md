# Methodology

Every formula below corresponds to code that actually runs (linked inline). This document is the
technical justification layer; see [experiments.md](experiments.md) for the results those choices
produced, and [data.md](data.md) for dataset provenance.

## 1. Vision: architecture and patch aggregation

**Backbone:** ResNet-18, transfer-learned from ImageNet, with the final FC layer replaced for
binary classification. The backbone is frozen for the first 2 epochs (only the new head trains),
then fine-tuned end-to-end — a standard warm-start that avoids the randomly-initialized head's
large early gradients corrupting well-trained backbone features.
**Why ResNet-18 as primary, not something bigger:** fire/smoke signatures are visually
high-contrast in RGB satellite imagery (this is a known-tractable remote-sensing task), so a
small backbone was hypothesized to already be near a ceiling. ResNet-50 was trained as the
explicit architecture comparison (project spec §6) to test that: it reached test ROC-AUC 0.9998
vs. ResNet-18's 0.9995 — a real but marginal +0.0003 improvement for ~3× the parameters. See
[experiments.md](experiments.md) for the full comparison; this is the concrete evidence behind
choosing ResNet-18 as the primary/production model.

**Overlapping-patch pipeline** (`src/vision/patching.py`): dataset-agnostic, unit-tested sliding
window over a larger scene, `stride = patch_size × (1 - overlap)`, with a final row/column forced
to the far edge so the whole image is always covered. Patches with pixel standard deviation below
a threshold are flagged invalid (near-uniform regions — typically no-data fill or heavy cloud) but
still returned so the caller can report how many were discarded.

Three aggregation strategies are implemented so the choice is empirical, not assumed:

| method | formula | failure mode it avoids | failure mode it risks |
|---|---|---|---|
| mean | $\frac{1}{n}\sum_i p_i$ | one noisy patch dominating | dilutes a small real fire in a big cold scene |
| max | $\max_i p_i$ | undercounting small fires | one glare/rooftop false-positive patch flips the whole image |
| max-top-k-mean (default) | $\frac{1}{k}\sum_{i \in \text{top-}k} p_i$ | both of the above, partially | needs ≥k patches to actually be fire before triggering |

`max_topk_mean` (k=3 by default) requires several patches to agree the region looks like fire,
which is robust to a single noisy patch, while remaining sensitive to fires covering only a
fraction of a scene, unlike a flat mean. The project's native vision dataset ships as pre-tiled
350×350 chips (see [data.md](data.md) for why), so this module is exercised directly against
larger composite scenes in the inference pipeline rather than applied to already-tile-sized
training images — that distinction is kept explicit rather than silently glossed over.

**Explainability:** Grad-CAM (`src/vision/explain.py`) against the final residual block
(`layer4`, the standard target for ResNet). See [error_analysis.md](error_analysis.md) for real
example heatmaps, including one that reveals a likely dataset label-quality issue.

## 2. NLP: model and label design

**Model:** DistilBERT (`distilbert-base-uncased`), not full BERT. ~40% fewer parameters, ~60%
faster inference, retains ~97% of BERT's GLUE performance — a defensible efficiency tradeoff on
an 8GB-VRAM laptop GPU where the NLP model has to share memory with vision and fusion runs, and
where the actual bottleneck (as the ablation study shows) is data/labeling rigor, not model
capacity.
**Labels:** 6 classes, chosen because the source data (synthetic, by necessity — see
[data.md](data.md)) supports them by construction; no label was invented that the data can't
actually teach.
**Split protocol:** template-disjoint, stratified per label (`src/etl/build_text_datasets.py`) —
justified at length in [data.md](data.md)'s leakage section, since the choice of split protocol
*is* the methodological finding here.

**Text relevance score used downstream** (`src/nlp/inference.py`): rather than exposing the raw
6-way softmax to the fusion layer, a scalar `relevance_probability` is defined as the summed
probability mass on the "active fire situation" classes:

$$P_{\text{relevant}} = P(\text{active\_report}) + P(\text{smoke\_observation}) + P(\text{evacuation\_impact})$$

`false_alarm_noise` is deliberately **excluded** from this sum even though it's topically about a
fire — a post that says "turned out not to be a fire" should count as *low* corroborating
evidence, not high, despite sharing vocabulary with genuine reports.

## 3. Geospatial reasoning

**Distance:** haversine great-circle distance (`src/geospatial/distance.py`), not string matching.

**Spatial compatibility:**

$$\text{spatial}(\,d, t, c\,) = \exp\!\left(-\frac{d}{s(t)}\right) \times c \quad \text{if } d \le d_{\max}, \text{ else } 0$$

where $d$ is haversine distance in km, $t$ is the mention's place-type (city / county / state /
park_or_forest / landmark), $s(t)$ is a per-type decay scale, and $c$ is the geocoder's confidence
for that resolved point. A "county" or "national forest" mention implies a much larger true search
radius than a "city" mention at the same raw distance, so each place-type gets its own scale
rather than one global decay constant.

Scale values (`configs/geospatial.yaml`) were revised once, with the reasoning documented in the
config itself: an initial calibration (city=15km, landmark=10km) implicitly assumed dense,
near-complete town coverage, appropriate for a full production geocoder. This project's
event-linking gazetteer is a curated 67-place list, nowhere near that dense across two large
states — the median real-event-to-nearest-curated-place distance is ~88km (see
[data.md](data.md)), and colloquial "near X" in a real social post is understood as "in X's
general area," which realistically spans tens of km for a small town, not its literal city
limits. Scales were widened accordingly (city→40km, landmark→25km) to reflect what this
gazetteer's precision can actually support, rather than an idealized geocoder's.

**NER + gazetteer fallback** (`src/geospatial/ner.py`): spaCy `en_core_web_sm` frequently
misclassifies short, low-context place names as `ORG`/`PERSON` rather than `GPE`/`LOC` — measured
directly at a **47% miss rate** on the demo-event corroboration posts (posts where a place name
was deliberately inserted into the text, see [error_analysis.md](error_analysis.md)). A documented
gazetteer fallback (case-insensitive, word-boundary matching against the known coverage-area place
list) recovers most of these misses specifically where such a gazetteer is legitimately available
(this project's own demo events), without silently replacing general-purpose NER everywhere.

## 4. Temporal reasoning

**Temporal compatibility:**

$$\text{temporal}(\Delta h) = 0.5^{\,|\Delta h| / h_{1/2}} \times \begin{cases}p_{\text{pre}} & \Delta h < -g \\ 1 & \text{otherwise}\end{cases}, \quad \text{0 if } |\Delta h| > \Delta h_{\max}$$

Exponential half-life decay ($h_{1/2}=6$ hours by default): evidence exactly one half-life away
from the event scores 0.5. Evidence posted more than a grace period ($g=2$ hours) *before* the
event start is further discounted by $p_{\text{pre}}=0.7$ — a post can't corroborate a fire that
hasn't been detected yet, though an early smoke sighting preceding official detection is
plausible, so it's penalized rather than zeroed.

## 5. Event schema and fusion

**Schema** (`src/data/schema.py`): a single `WildfireEvent` pydantic model is the canonical
record every subsystem reads/writes, rather than an ad-hoc join of an image table to a text table.
Every piece of evidence — and the event as a whole — carries an explicit `Provenance`
(`REAL` / `SYNTHETIC` / `SIMULATED_STREAM`), so it's always possible to answer "is this observed
or constructed?" for any field, downstream, without re-deriving it.

**Two fusion strategies, compared empirically** (`src/fusion/models.py`):

1. **Baseline — fixed weighted sum:**
   $$\text{score} = \sum_f w_f \cdot x_f \Big/ \sum_f w_f$$
   Interpretable, zero training, a transparent reference point. Weights in
   `configs/fusion.yaml`.
2. **Learned — GradientBoostingClassifier** on all 6 event-level features (150 estimators, depth
   3, lr 0.05). Chosen over a small neural fusion net: the feature vectors are low-dimensional (6
   features) and the event set is small (hundreds, not millions of rows) — a regime where GBMs
   reliably outperform and are far less prone to overfitting than an MLP, while still capturing
   feature interactions a linear model can't (e.g. "spatial compatibility only matters once text
   probability is already reasonably high").

**Ablation protocol** (`src/fusion/train.py`): the 6 experiments required by project spec §14 are
each trained as a **separate logistic regression** on a specific feature subset, deliberately
*not* the GBM — using one simple, low-capacity model across every subset isolates the marginal
information value of each feature group, rather than conflating it with a stronger model's ability
to exploit any given subset. See [experiments.md](experiments.md) for the results and the
methodological correction that made them meaningful (the vision-uncertainty noise model).

## 6. Splitting and leakage discipline (cross-cutting)

Two independent leakage failures were found and fixed in this project — vision's spatial
near-duplication and NLP's template memorization (both detailed in [data.md](data.md)) — using the
same underlying principle: **never split at the row level when rows share structure with other
rows** (adjacent pixels of the same terrain; the same template sentence with a place swapped).
Both fixes use the identical mechanism — assign whole *groups* (grid cells; templates), never
individual rows, to a split, via a deterministic hash — applied independently per stratum
(vision: none needed, the geography is naturally balanced; NLP: per label, since template pools
are small enough that a single global split can starve a class of test coverage). This is
presented as a repeatable pattern, not two unrelated one-off fixes.
