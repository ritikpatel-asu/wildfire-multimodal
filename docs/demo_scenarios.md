# Demo Scenarios

10 representative event scenarios selected by concrete, reproducible filters
(`scripts/curate_demo_scenarios.py`) on the real fusion_events dataset -- not
hand-picked by eyeballing. Each demonstrates a specific reason event-level fusion,
rather than any single modality, is needed. Explore any of these live via
`GET /api/events/{event_id}` or the frontend's Event Intelligence page.

## 1. Strong satellite + strong Reddit evidence

Both modalities agree confidently.

- **Event ID:** `firms_evt_00064`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 1.000
- **Text probability:** 0.990
- **Spatial compatibility:** 0.000
- **Temporal compatibility:** 0.916
- **Source count:** 3
- **Data quality score:** 1.000

## 2. Strong satellite + relatively weaker Reddit evidence

Text probability is the lowest among real events -- still fire-related content (this demo's synthetic decoys always retain some fire vocabulary), but the weakest signal available.

- **Event ID:** `firms_evt_00000`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 0.371 (simulated uncertain)
- **Text probability:** 0.913
- **Spatial compatibility:** 0.000
- **Temporal compatibility:** 0.932
- **Source count:** 3
- **Data quality score:** 1.000

## 3. Weak/uncertain satellite + strong Reddit evidence

Simulated cloud cover; text corroborates.

- **Event ID:** `firms_evt_00306`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 0.487 (simulated uncertain)
- **Text probability:** 0.990
- **Spatial compatibility:** 0.075
- **Temporal compatibility:** 0.593
- **Source count:** 3
- **Data quality score:** 1.000

## 4. Strong visual evidence + geographically unrelated posts

Vision confident, but attached posts don't corroborate location well.

- **Event ID:** `firms_evt_00043`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 1.000
- **Text probability:** 0.989
- **Spatial compatibility:** 0.065
- **Temporal compatibility:** 0.845
- **Source count:** 3
- **Data quality score:** 1.000

## 5. Temporally stale social signal

Attached posts are old relative to the real detection.

- **Event ID:** `firms_evt_00176`
- **Region:** Oregon
- **True label:** real wildfire
- **Vision probability:** 0.455 (simulated uncertain)
- **Text probability:** 0.985
- **Spatial compatibility:** 0.485
- **Temporal compatibility:** 0.150
- **Source count:** 3
- **Data quality score:** 1.000

## 6. Contradictory evidence

Text sounds like an active fire report; vision + FIRMS disagree (real negative event).

- **Event ID:** `neg_evt_00001`
- **Region:** Oregon
- **True label:** negative (no real fire)
- **Vision probability:** 0.000
- **Text probability:** 0.990
- **Spatial compatibility:** 0.017
- **Temporal compatibility:** 0.795
- **Source count:** 3
- **Data quality score:** 1.000

## 7. Weakest non-visual corroboration

Lowest combined text/spatial/temporal evidence among real events -- this event relies almost entirely on the satellite signal. (Every demo event has exactly 3 attached posts by construction -- see docs/data.md -- so a true 'zero posts' scenario isn't represented here; this is the closest real analogue.)

- **Event ID:** `firms_evt_00073`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 0.683 (simulated uncertain)
- **Text probability:** 0.984
- **Spatial compatibility:** 0.000
- **Temporal compatibility:** 0.534
- **Source count:** 3
- **Data quality score:** 1.000

## 8. Data-quality note

Every synthetic post in this demo passes basic validity checks by construction (data_quality_score = 1.0 uniformly), so no real event here demonstrates a quality penalty -- see docs/data.md's vision-track data-quality section for a genuine example (2 corrupted source images, detected and auto-excluded before training).

- **Event ID:** `firms_evt_00001`
- **Region:** California
- **True label:** real wildfire
- **Vision probability:** 1.000
- **Text probability:** 0.978
- **Spatial compatibility:** 0.116
- **Temporal compatibility:** 0.840
- **Source count:** 3
- **Data quality score:** 1.000

## 9. Ambiguous location

Extracted location resolves far from the true event coordinates.

- **Event ID:** `firms_evt_00297`
- **Region:** Oregon
- **True label:** real wildfire
- **Vision probability:** 0.999
- **Text probability:** 0.984
- **Spatial compatibility:** 0.026
- **Temporal compatibility:** 0.799
- **Source count:** 3
- **Data quality score:** 1.000

## 10. False-positive example

Both vision and text look convincing, but this is a constructed negative event.

- **Event ID:** `neg_evt_00131`
- **Region:** California
- **True label:** negative (no real fire)
- **Vision probability:** 0.988
- **Text probability:** 0.983
- **Spatial compatibility:** 0.002
- **Temporal compatibility:** 0.295
- **Source count:** 3
- **Data quality score:** 1.000
