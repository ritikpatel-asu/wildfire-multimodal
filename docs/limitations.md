# Limitations

This project is a research prototype investigating whether social-media text can corroborate
satellite wildfire detections. It is **not**, and does not claim to be, an operational wildfire
detection or emergency-response system. Read this document before drawing any conclusion from the
project's numbers.

## Data limitations

**No real dataset pairs satellite imagery, real geolocated social posts, and ground truth for the
same wildfire events.** This is not an implementation shortcut — it appears to be a genuine gap in
publicly available data, and is itself part of why the project's research question is a real
question. The event-level fusion evaluation (Experiments C/D/E, the ablation study) is therefore
built on a **controlled construction**: real FIRMS coordinates/timestamps, real trained-model
vision scores, and synthetic corroborating text with documented, controlled relevance/decoy
ratios (see [data.md](data.md) §4). This lets spatial/temporal feature *value* be measured against
known ground truth (which posts are truly related), which a purely observational dataset couldn't
provide either — but it means the *absolute* numbers describe this constructed evaluation, not a
field deployment. Treat directional findings (fusion helps more when vision is uncertain) as more
trustworthy than exact metric values at n=19–47 test events.

**Synthetic NLP training data has known artifacts.** The generator draws from ~80 templates
across 6 labels; even with template-disjoint splitting, a model trained on it may still learn
generator-specific surface regularities (sentence length, punctuation patterns, the specific slice
of vocabulary chosen) that don't fully match real social media's register. The CrisisLexT26
cross-domain check (see [experiments.md](experiments.md)) is the intended mitigation, but it's a
binary-collapsed, single-event (2012 Colorado wildfires), Twitter-not-Reddit comparison — a
genuinely different real dataset (multi-event, Reddit-native, with the project's actual 6-class
taxonomy) does not exist publicly and would be needed to fully validate generalization.

**Geographic and demographic bias.** Both the vision dataset (Canadian wildfire regions per the
Kaggle source) and the event-construction backbone (California + Oregon FIRMS data only, chosen
for reasonable API pull size within the free tier) cover a narrow slice of global wildfire
geography and none of the demographic/linguistic diversity of real global social media. Findings
should not be assumed to transfer to other regions, languages, or social platforms without
re-validation.

**Social-media bias is not modeled.** Real Reddit/Twitter wildfire discussion is skewed toward
populated, English-speaking, internet-connected areas — remote wildfires with no nearby population
would have essentially no social corroboration in reality, a limitation the synthetic construction
doesn't represent (every constructed event gets exactly 3 posts, regardless of population
density). A production system would need to model "no social signal available" as a distinct,
common case, not an edge case.

## Vision limitations

**Satellite tile resolution and coverage.** The training tiles are single, cloud-cover-free
350×350px RGB snapshots with no visible-spectrum-only limitation modeling (no thermal/infrared
channel, no explicit cloud-cover flag). Real operational satellite monitoring deals routinely with
cloud obstruction, smoke self-obstruction, and night-time imagery — the project's
`vision_uncertain` simulation (see [experiments.md](experiments.md)) approximates the *effect* of
these (an uninformative vision score) without modeling the *causes* directly from real degraded
imagery.

**Possible label-quality issues in the source dataset.** At least one concrete false-negative
example (see [error_analysis.md](error_analysis.md)) shows a `wildfire`-labeled tile with no
visible fire signature — plausibly a labeling granularity issue (event-level polygon vs.
pixel-level truth) in the upstream Kaggle dataset, not verified against the original data
provider's methodology.

## NLP limitations

**Geocoding ambiguity is unresolved, not fixed.** The documented "Paradise, NV vs. Paradise, CA"
failure (see [error_analysis.md](error_analysis.md)) reflects a real, general problem —
unconstrained place-name geocoding is ambiguous whenever multiple towns share a name — that this
project mitigates only for its own known coverage area (the 67-place gazetteer), not in general.

**NER on short/context-free text has a measured ~47% miss rate** for bare place names without
disambiguating context (see [error_analysis.md](error_analysis.md)) — a real, non-trivial error
source that directly weakens the spatial-compatibility feature wherever the gazetteer fallback
doesn't apply.

## Fusion / system-level limitations

**Small evaluation sample.** 300 constructed events, 47 test events overall, 19 in the
vision-uncertain subset. Directionally consistent with the research hypothesis, but not large
enough to report tight confidence intervals; treated as a research proof of concept, not a
statistically powered study.

**No temporal detection-lead-time evaluation.** Project spec §15 asks for "detection lead time
where the dataset permits" — this project's constructed events don't have a meaningful notion of
"time to human detection" to compare against (FIRMS detection time *is* the event start by
construction), so this metric is not reported rather than fabricated.

**No localization-accuracy-beyond-corroboration evaluation.** Spatial compatibility measures
whether corroborating text is *near enough* to be plausible, not independent geolocation of the
fire itself — the project doesn't claim social text can localize a fire better than the satellite
detection that anchors each event.

## What this project does not claim

- It does not claim operational wildfire detection capability.
- It does not claim social media can independently confirm a wildfire exists — the explicit
  framing throughout is "weak, noisy corroborating signal," and the evaluation is designed to
  measure, not assume, that value.
- It does not claim the synthetic training data represents real Reddit posts, and every place this
  data is displayed (API `mode`/`provenance` fields, frontend badges, this documentation) says so
  explicitly.
- It does not claim the exact ablation metric values would replicate at production scale or in
  regions/languages outside the two US states studied.

## Future work that would address these

- A real, redistributable, full-text, geolocated wildfire social-media corpus (would require new
  data collection under current platform terms, likely IRB-reviewed given social-media data).
- Larger historical FIRMS pulls (more regions, a full fire season or multiple years) to shrink
  confidence intervals on the ablation study.
- A genuine degraded-imagery vision track (real cloud-cover/night imagery, not simulated noise) to
  replace the current `vision_uncertain` approximation.
- Population-density-aware social-signal modeling, so "no posts available" is represented as the
  common case it would be for remote wildfires.
