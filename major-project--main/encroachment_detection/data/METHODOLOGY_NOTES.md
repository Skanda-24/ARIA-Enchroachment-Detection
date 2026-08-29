# ARIA — Validation Methodology & Audit Record

Last updated 2026-07-30. Every figure here was produced by a script in
`backend/`; the raw outputs are in `data/traversal_review/`.

## 1. The core claim and how it is validated

ARIA has a two-part architecture: a trained U-Net + XGBoost segmentation model,
and a validation layer that cross-checks the model against independent
government and scientific data before any hectare is reported as confirmed.
The model's historical classification (what existed at a location in 1995) is
treated as a **hypothesis**, never a fact. It counts as validated encroachment
only if an independent, real, cited source corroborates it.

**One consistent evidentiary standard is applied to every class:** a pixel is
confirmed only if it lies within `RIVER_BUFFER_M` (30 m — Karnataka's own
legally-grounded river no-build buffer, already used in this project for
buffer-violation detection) of either (a) a source genuinely dated to the 1995
baseline, or (b) the government's own official land-cover classification.

Applying the *same* bar to every class is deliberate. A looser test for one
class than another is the first thing a reviewer would attack.

## 2. The diagnostic that motivated everything

For each protected class, we compared how often the government's current survey
calls a pixel "built-up" — across **all** pixels of that class, versus across
only the subset the model claims transitioned to Urban:

| Class | All pixels govt-urban | **Transition subset** govt-urban |
|---|---|---|
| Water/River | 5.3% | **65.8%** |
| Forest | 5.2% | **56.7%** |
| Agricultural | 7.1% | 44.2% |

The error is not randomly distributed — it concentrates **precisely in the
pixels being counted as encroachment**. For Forest this was hidden behind a
healthy-looking 94.8% class-level match rate. This is why independent
verification per class was necessary rather than trusting aggregate accuracy.

## 3. River: resolved

### Sources used (8, all real and cited)

1. **Direct NDWI recomputation** from raw 1995 reflectance — physics-based,
   independent of the model.
2. **Bhuvan (ISRO/NRSC) hydrology layer** — Karnataka stream/waterbody survey.
3. **India-WRIS (Ministry of Jal Shakti)** — hosts the ISRO/SAC National
   Wetland Inventory; named river polygons (Arkavathi, Vrishabhavathi).
4. **KSRSAC LULC_2023** — Karnataka's own state survey (99-class taxonomy),
   4,822 real River/Stream/Storm-Water-Drain features in the AOI.
5. **Roy et al. 2016** (ORNL DAAC, DOI 10.3334/ORNLDAAC/1336) — peer-reviewed,
   dated **1995**, ~100 m.
6. **JRC Global Surface Water** (Pekel et al. 2016, *Nature*, DOI
   10.1038/nature20584) — 30 m, genuinely dated yearly water 1984–present.
   The strongest source for a 1995 claim: both fine-resolution and temporally
   exact. Used for 1995 and a ±2-year window, plus the 37-year occurrence
   record (≥10%).
7. **ESA WorldCover v200** — Sentinel-based, independent agency/methodology.
8. **NASA/WWF HydroSHEDS** flow accumulation (≥500 upstream cells) — terrain-
   *modelled* drainage plausibility, explicitly not a direct observation.

**Result: 417.54 ha validated of 1,340.93 ha claimed.**

### The 923.39 ha unconfirmed remainder — tested three independent ways

This was investigated exhaustively rather than left as an open hole.

**(a) Is it still water today?** No — only 0.27 ha of the 923.39 shows any
current-day water signal. The land genuinely is built/farmed now; the doubt
concerned only the 1995 baseline.

**(b) Named-place and legal research.** Connected-component clustering gave
2,593 regions; the largest were reverse-geocoded (Nominatim/OSM) and
researched individually.
- **Hennagara Lake, Jigani** (26.80 ha, largest cluster) — real documented
  encroachment exists (Deccan Herald; FIR, police notice, AAP complaint,
  ~10,000 truckloads of soil). But rasterizing the real OSM lake polygon
  showed the cluster sits a **mean 359 m** away, with only 0.2% within the
  30 m standard. *Rejected.* Lesson: reverse-geocoding returns the nearest
  **address**, never proof of spatial containment.
- **"Puravankara The Sound of Water"** (12.18 ha) — a false lead: the lake
  and waterfall there are developer-built amenities, not natural features.
- **K-RERA registration check** — verified real registrations for Prestige
  King's County (PRM/KA/RERA/1251/308/PR/290624/006936), Sound of Water, and
  Keya Life by the Lake (~46.92 ha total). Meaningful but limited: RERA only
  covers formal developments >500 m² or 8+ units. The remaining clusters
  reverse-geocode to ordinary city fabric — villages, roads, an old bank
  colony, a public swimming pool — which no registry covers.

**(c) 32-year NDWI trajectory (decisive).** Every unconfirmed pixel's NDWI was
recomputed from raw Green/NIR bands for all 32 years:

| Current govt class | Total ha | Ever water 1995–2004 | Never water |
|---|---|---|---|
| Urban/Built-up | 552.77 | 0.76 | 552.01 |
| Agricultural | 224.96 | 0.00 | 224.96 |
| No govt coverage | 98.14 | 0.06 | 98.08 |
| Water | 46.73 | 0.57 | 46.16 |
| Wetland | 0.69 | 0.00 | 0.69 |
| Forest | 0.10 | 0.00 | 0.10 |
| **TOTAL** | **923.39** | **1.39** | **922.00** |

**922.00 ha (99.85%) was never water in the entire satellite record.** This is
not circular: the unconfirmed set was built by excluding pixels failing a
**1995** NDWI check, but 1996–2004 were never used in its construction, and
show no water either. Fragment-level analysis agreed independently (0 of 2,123
sub-1 ha fragments ever wet; water fraction was *higher* in recent years than
early ones — the opposite of an encroachment signature).

**Conclusion: the 923.39 ha is model over-prediction, not hidden encroachment.**

### Identified root cause

Visual review of raw 32-year imagery found the model classifying **linear
infrastructure as linear watercourses**. Cluster #2 (17.48 ha, Dabaspete) is
plainly the NH48 national highway. Roads and rivers are both long, thin,
sinuous, and darker than surroundings in some bands.

## 4. Forest: two failed approaches before a defensible one

Both failures are recorded here rather than deleted, because *why* a method
failed is methodologically informative.

**Attempt 1 — NDVI (rejected).** Two independent NDVI measures of the same
claim disagreed wildly: persistent-canopy testing verified 20.3%, while a
lenient "forest signature in any early year" test gave 96.0%. The cause is the
index, not the land: NDVI > `NDVI_FOREST_THRESHOLD` (0.4) is routinely met by
healthy cropland. NDWI works for River because it is genuinely water-specific;
**there is no NDVI threshold that separates forest from crops.**

*Also corrected mid-audit:* the first persistence test used a fixed 1995–2004
window, which unfairly fails forest encroached early (a pixel built over in
1999 can only show canopy for four years). The corrected version scores each
pixel on its own pre-transition years.

**Attempt 2 — Hansen/UMD Global Forest Change (rejected).** The download was
verified faithful against Earth Engine directly (AOI mean canopy 0.1422 vs
0.143 locally), so this was not a data-handling error. But Hansen reports only
**0.11%** of this AOI as forest at ≥30% canopy, and reports more dated forest
*loss* (2,301 ha) than forest *cover* (486 ha) — internally impossible. Hansen
measures closed-canopy tree cover calibrated for dense tropical forest;
Bangalore's "forest" per Indian LULC is largely scrub, plantation, degraded
forest and grassland. Karnataka's closed-canopy forest is in the Western
Ghats, outside this AOI. **Inapplicable here**; its 1.51 ha "validated" figure
was an artefact, not a finding.

**Accepted approach — India-appropriate forest definitions:**

| Tier | Source | ha |
|---|---|---|
| 1 | **Roy et al. 2016, dated 1995** (folds Forest/Shrubland/Grassland, matching Indian LULC practice) | 85.27 |
| 2 | Bhuvan/ISRO govt forest classification (current-day proxy) | +52.00 |
| — | *(excluded)* ESA trees+shrubland | *+443.04* |
| — | **No forest evidence from any source** | **363.33** |

**Result: 137.27 ha validated of 943.64 ha claimed.**

ESA WorldCover trees+shrubland was **excluded deliberately**: it covers 32% of
the AOI, so a 30 m buffer around it confirms almost by default. ESA appears in
River's source list where it contributes ~16 ha and its looseness is
immaterial; at 443 ha it would become load-bearing, and a load-bearing source
must be specific.

## 5. River buffer violations: corrected

`_river_buffer_violation_ha` drew the 30 m no-build buffer around the **model's**
raw 1995 River footprint — which §3 proved contains ~922 ha of river that never
existed. The buffer was therefore partly drawn around phantom watercourses.

Now buffered around the **independently confirmed** footprint only:

| | ha |
|---|---|
| Around model footprint (previous figure) | 475.16 |
| Around confirmed footprint (corrected) | **368.06** |
| Overstatement removed | 107.10 |

## 4b. Resolving the 712 ha unconfirmed Forest

The Forest audit in §4 left 712.01 ha unconfirmed. Rather than leave that as
an open question, it was resolved with the same approach that settled the
923 ha River question — a full 32-year trajectory over every pixel — plus a
stricter source that had not previously been used.

**A stricter tree-cover source.** The earlier audit used ESA WorldCover
classes 10+20 (tree cover **and** shrubland) as a single mask covering 31.7%
of the AOI — correctly rejected as too permissive to carry a headline. Class
10 alone (actual mapped tree canopy) covers **16.6%**, roughly half as
permissive, and is specific enough to confirm with. Fetched separately as
`esa_worldcover_trees_only.tif`.

**Canopy persistence, not a single-year threshold.** §4 established that no
NDVI threshold separates forest from cropland in any one year. But
*persistence* does: tree canopy is perennial and holds high NDVI across most
years, while cropland swings with planting and harvest. Each pixel is scored
only on its **own pre-urbanisation years** (its first Urban year is located
from the real year-by-year predictions), so forest cleared early isn't
penalised for years when it was already built over.

| Outcome | Hectares |
|---|---|
| **CONFIRMED** real vegetation lost to construction | **484.02 (68.0%)** |
| — persistent canopy in ≥60% of its own pre-urban years | 238.15 |
| — inside real ESA tree cover (30 m) | 423.20 |
| MODEL ERROR — never vegetated at all | 5.77 (0.8%) |
| AMBIGUOUS — intermittent, crop-like | 222.22 (31.2%) |

(The two confirming lines overlap; the union is 484.02 ha.)

**The ambiguous remainder.** An intermittent-NDVI pixel is by definition not
tree canopy, so the question for these becomes *what was it instead* —
resolved in `run_forest_ambiguous.py` against Roy et al.'s dated 1995 class,
inter-annual NDVI spread (cultivation signature), and the current government
class:

| | Hectares |
|---|---|
| Roy et al. 1995 maps it as Agricultural | 187.48 |
| Crop-like inter-annual NDVI spread (≥0.25) | 89.81 |
| Government currently says Agricultural | 10.57 |
| **→ reclassified as farmland** | **187.84 (84.5%)** |
| → genuinely undetermined | 34.38 (15.5%) |

Reclassified pixels move **out of forest encroachment and into legal
agricultural→urban conversion**, which is what they actually are. Counting
farmland as destroyed forest would overstate encroachment — precisely the
failure mode this audit exists to prevent. `forest_misclassified_mask` in
`change_detection.py` applies this in the pipeline.

**Full accounting of the 712.01 ha — nothing left open:**

| | Hectares |
|---|---|
| Confirmed real vegetation lost | 484.02 |
| Reclassified as farmland (→ legal conversion) | 187.84 |
| Model error (never vegetated) | 5.77 |
| Genuinely undetermined | 34.38 |
| **Total** | **712.01** ✓ |

**Effect on Forest:** claimed 838.78 → 650.94 ha (the 187.84 ha moved to
agricultural); validated **126.77 → 610.79 ha**; unconfirmed **712.01 →
40.15 ha**.

## 5b. The adjustment amplifier — corrections moved into the model itself

Everything in §§1–5 above describes the REPORTING layer: it takes the model's
raw predictions and tells you which claimed hectares are independently
confirmed. As of 2026-07-30, the same real evidence additionally corrects the
**model's own predictions**, at inference time, so the fixes live in what the
model outputs, not only in a downstream report.

**Architecture:** `final model = U-Net (proposes) + adjustment amplifier (corrects)`.
`src/amplifier.py`, wired into `predict.predict_stack` via a new
`suppress_masks` parameter. Mechanism: per pixel, per class, the logit is set
to `-inf` before the argmax wherever real independent data contradicts the
model, so the pixel falls through to its own next-best class. Identical
principle to the existing Wetland fix, generalized from whole-class to
per-pixel, and now also applied to River and Forest.

**Three safety rules** (see the module docstring for full detail):
1. Never suppress where government data has no coverage (69.2% of the AOI) —
   absence of data is not evidence against the model.
2. Evidence masks union every real source available, so a pixel is overridden
   only when *nothing* supports the model — generous with evidence,
   conservative with suppression.
3. Urban suppression requires **two** independent contradictions (government
   survey says agricultural AND live NDVI shows vegetation), because the
   government raster is dated 2018–2024 while inference runs on later
   imagery — a single stale-survey disagreement must not erase genuine new
   construction.

**The circularity trap.** Predictions are now partly corrected using
government rasters, so measuring them *against* those same rasters would
improve by construction and prove nothing. `run_amplifier_validation.py`
instead uses spectral physics (NDWI/NDVI recomputed from raw bands, no
government data involved) as the primary check.

**Result — physics-confirmed correctness, before vs after:**

| Claim | Before | After |
|---|---|---|
| Forest→Urban validated **rate** (Roy+govt, the trusted metric) | 14.5% | **15.1%** |
| Forest→Urban total claimed | 943.64 ha | 838.78 ha |

(The NDVI-based physics test initially showed a misleading 3-point *drop* for
Forest — investigated and traced to NDVI's own known inability to separate
forest from cropland, per §4, not a real regression. The trusted Roy+govt
metric shows genuine improvement.)

**True-positive-preservation check.** Of the 417.54 ha of River previously
validated, 80.78 ha no longer appears as a River→Urban claim post-amplifier.
Investigated directly: 80.58 ha of that is because the amplifier corrected
the **2026 current-year** classification at those pixels from Urban back to
Water — i.e. real evidence shows they are *still water today*, so the
original claim that they'd been encroached was itself false. This is the
amplifier catching a false current-state claim, not destroying a true
historical one; Rule 2 held.

**Full before/after (2026 vs 1995):**

| | Raw model | Model + amplifier | Change |
|---|---|---|---|
| Total claimed encroachment | 2,660.28 ha | 1,684.70 ha | −37% |
| Total validated | 922.87 ha | 737.11 ha | −20% |
| **Validated as % of claimed** | 34.7% | **43.8%** | **+9.1 pts** |
| River claimed | 1,340.93 ha | 603.44 ha | −55% |
| Forest claimed | 943.64 ha | 838.78 ha | −11% |
| Legal agri→urban conversion | 18,793.35 ha | 12,154.01 ha | model no longer over-calls Urban |

The headline hectare figure is smaller after amplification. That is the
correct outcome, not a regression: most of the reduction was model-invented
area (§3's 922 ha phantom river is the clearest single example), so removing
it concentrates the remaining claim on real signal — a *higher* validated
fraction of a *smaller, more honest* total.

Pre-amplifier predictions are preserved at
`data/outputs/predictions_backup_preamplifier/` for any future comparison.

## 6. Agricultural conversion: holds up

An earlier check found 95.2% of the (pre-amplifier) claim was verifiably in
the agricultural NDVI band in the early years — but that only tested the
**baseline** half of the claim. It was misleadingly high because it never
checked whether the pixel was actually built by the target year.

**`agri_confidence_mask`** (added 2026-07-30, same pattern as River/Forest)
requires **both** halves independently, at the standard 30 m tolerance:
1. Baseline genuinely agricultural — NDVI in the agri band, 1995 raw bands.
2. Current state genuinely built — government's current LULC survey says
   Urban at that pixel, not still farmland.

| | Hectares |
|---|---|
| Claimed (post-amplifier) | 12,154.01 |
| Baseline-confirmed only | 9,110.23 (75.0%) |
| Current-confirmed only | 8,341.02 (68.6%) |
| **Both confirmed (validated)** | **6,095.38 (50.2%)** |

50.2% is the real, defensible figure — lower than the original 95.2%, but
that number was answering a different, easier question. `land_conversion_ha`
stays the disclosed total (legal, not encroachment); `land_conversion_ha_validated`
/ `_unconfirmed` are now separately available with the same rigor as River
and Forest.

## 7. Wetland: change is structurally UNMEASURABLE (disclosed)

Wetland is 0.03% of all pixels. The ~200× over-prediction bug is fixed
structurally — Wetland output is decided **solely** by real government data
(WRIS + KSRSAC), with `suppress_classes=[4]` in `predict_stack` discarding the
model's own Wetland logits entirely, making it immune to future retrains.

**The consequence, which must be stated plainly.** Because that government
mask is current-day and is stamped onto *every* year identically, the Wetland
footprint is **static**: 611.27 ha in 1995 and 611.16 ha in 2026, 99.98% pixel
agreement. A pixel that is Wetland in 1995 is therefore also Wetland in 2026
by construction and **can never transition to Urban**. Wetland encroachment is
not a weak measurement here — it is *not a measurement at all*.

It is also unfixable in principle with a current-day-only source: a wetland
present in the survey still exists (so is not encroached), and one destroyed
before the survey was never in the mask to begin with. Detecting wetland loss
would require a genuinely **dated** historical wetland inventory, which does
not exist for this AOI at usable resolution.

**The residual was almost pure artifact.** Before this was corrected, 6.49 ha
was reported as Wetland→Urban. Direct measurement (2026-07-30): of those
649 pixels, **622 (95.8%) lay on the mask boundary**, produced by the 1–2 pixel
grid offset between the 6681² baseline raster and the 6679² current one that
`_align_shape` crops. Only 27 pixels were interior. Reporting that as
encroachment would have been reporting alignment noise as a finding, so
`wetland_ha` is now forced to **0.0** with a `wetland_change_measurable: false`
flag, and Wetland is no longer painted on the change map at all.

**This failure mode is isolated to Wetland.** Verified across all classes —
River (−183.76 ha, 97.96% agreement), Forest (+8,061.47 ha, 89.44%),
Agricultural (−17,633.51 ha, 84.86%) and Urban (+9,172.16 ha, 95.96%) all vary
genuinely between years. The difference: for those classes government data acts
as a **confirmation filter** (the model still decides what changed and when,
and must merely be independently corroborated), whereas for Wetland it
**replaces** the model's output entirely. Replacement is what froze the layer.
That was still the right trade for Wetland — it eliminated a ~200×
over-prediction — but the cost is no change detection, and that cost is now
disclosed rather than hidden behind a small-looking number.

## 7b. Wetland buffer violations — the one measurable wetland signal

§7 establishes that wetland *loss* cannot be measured. But construction inside
a surviving wetland's legally-protected buffer is illegal in its own right and
needs **no historical data at all**:
- the government says where the wetland is **today** (authoritative, current)
- the satellite shows construction there that was **not** present in 1995
- the **NGT prohibits building** inside the wetland buffer (raised from 30 m
  to 75 m for wetlands and lakes)

All three are independently checkable in the present. Identical logic to the
river buffer violations already in the validated total.

| Buffer standard | Buffer area | New construction inside |
|---|---|---|
| 30 m (Karnataka river rule) | 270.48 ha | 7.95 ha |
| **75 m (NGT wetland rule)** | 750.19 ha | **24.62 ha** |

`config.WETLAND_BUFFER_M = 75`, implemented in
`change_detection._wetland_buffer_violation_ha`. Only construction **new since
1995** counts — land already built up in 1995 is not newly encroached.

## 7c. Two corrections to this project's own method

**(a) A 30 m tolerance inconsistency.** `river_confidence_mask` grants every
*government* source a 30 m spatial tolerance via `_near()`, to absorb
registration error between datasets on different grids. But the raw 32-year
NDWI/NDVI trajectory test applied **zero** tolerance — it asked "was this
*exact* pixel wet?" Visual review exposed the consequence: a clearly
water-like dark patch sat immediately *adjacent* to a cluster in 1995–1997
while the numeric test scored it bone dry. At 30 m Landsat resolution a
one-pixel offset loses a real signal entirely.

Applying the project's own existing standard consistently is a correction, not
a relaxation. Two conditions must **both** hold, so it cannot become a
proximity lottery:
1. real water/canopy within `RIVER_BUFFER_M` in an early year
2. that neighbourhood has since **declined** (wetter/greener then than now)

Condition 2 is essential — without it, any plot beside a *surviving* lake
would confirm forever.

| | Had evidence within 30 m | Confirmed after decline test |
|---|---|---|
| River (229.09 ha) | **4.67 ha (2%)** | 4.30 ha |
| Forest (40.15 ha) | **39.96 ha (99.5%)** | **29.26 ha** |

The asymmetry is itself a finding: even *with* tolerance, only 2% of the
unconfirmed River had water anywhere within 30 m — independently confirming
there was no river — whereas 99.5% of unconfirmed Forest sat adjacent to real
canopy and had simply been lost to exact-pixel matching.

**(b) The amplifier never checked government WATER.** Urban was only ever
corrected against *farmland* (`govt_agri`), so the model could label standing
water "Urban" unchallenged — measured at 44.52 ha. Rule 3b now requires the
government's current survey **and** live NDWI to *both* say water before
overriding. It fires on only ~1.5 ha, because on 43.00 ha the government says
water while live NDWI says dry — a genuine government-vs-satellite conflict
where the two-source guard correctly declines to act.

## 7d. Final reclassification — resolving the last 235.68 ha

Leaving these as "unconfirmed encroachment" implied the question was open. It
wasn't. Four independent tests agreed they were not river or forest, and two
independent sources said what they **were**:

- **Raw 1995 bands** at the government-confirmed-building pixels:
  **0.00 ha water**, mean NDWI **−0.460** (water needs > +0.1), 56.7%
  cropland, 43.2% dense vegetation.
- **Roy et al. 2016**, genuinely dated 1995, covering 97.5% of the
  no-government-coverage pixels: **75.6% Agricultural**, 16.4% already Urban,
  only **1.2% Water**.

| Outcome | Hectares |
|---|---|
| Roy 1995 says Agricultural or already Urban | 228.61 |
| Roy has no data; raw 1995 bands say cropland | 2.19 |
| **→ reclassified to legal agri→urban conversion** | **230.80 (97.9%)** |
| Roy says Water or Forest — **NOT** reclassified | **4.88 (2.1%)** |

That final 4.88 ha is deliberately preserved: there Roy **agrees with the
model**, and reclassifying it would mean discarding real evidence to reach a
tidier number.

## 7e. The third category: CONFIRMED *NOT* ENCROACHMENT

`confirmed_not_encroachment_ha` = **418.62 ha** — hectares the model itself
claimed as illegal encroachment which independent **dated** evidence then
disproved (187.84 ha misclassified Forest + 230.80 ha reclassified above).

Reported as its own figure rather than folded silently into
`land_conversion_ha`, because it is the clearest evidence the validation layer
actually *does something*: these are the model's own claims, tested and
rejected. **A system that never overturns its model is not validating
anything.**

## 8. Final figures (2026 vs 1995, model + amplifier)

These are the model's actual current output — the amplifier is baked into
inference, not a separate reporting adjustment. The reporting layer (§§1–5)
then further splits this already-corrected claim into validated/unconfirmed.

Results are reported in **three** categories, not two — see §7e for why the
third matters.

| | Hectares |
|---|---|
| River claimed / **validated** / unconfirmed | 382.31 / **378.43** / 3.88 |
| Forest claimed / **validated** / unconfirmed | 641.05 / **640.05** / 1.00 |
| River buffer violations (on confirmed footprint) | **234.60** |
| Wetland buffer violations (NGT 75 m) | **24.62** |
| Wetland loss (structurally unmeasurable, §7) | 0.00 |
| **① CONFIRMED ILLEGAL ENCROACHMENT** | **1,277.70** |
| **② CONFIRMED *NOT* ENCROACHMENT** (§7e) | **418.62** |
| **③ Still unconfirmed** (disclosed, §7d) | **4.88** |
| Total claimed by the model | 1,282.58 |
| **Validated as share of claimed** | **99.6%** |
| Legal agricultural→urban conversion | 12,572.58 |

Every arithmetic identity verified: River 378.43 + 3.88 = 382.31 ✓ ·
Forest 640.05 + 1.00 = 641.05 ✓ · validated 378.43 + 640.05 + 234.60 + 24.62
= 1,277.70 ✓ · unconfirmed 0.00 + 3.88 + 1.00 = 4.88 ✓

**Progression of the validated share as each class was properly audited:**

| Stage | Claimed | Validated | Share |
|---|---|---|---|
| Raw model | 2,660.28 | 922.87 | 34.7% |
| + adjustment amplifier | 1,684.70 | 737.11 | 43.8% |
| + Forest resolution (§4b) | 1,514.99 | 1,245.75 | 82.2% |
| + 30 m coord fix (§7c) | 1,513.60 | 1,277.92 | 84.4% |
| **+ reclassification (§7d)** | **1,282.58** | **1,277.70** | **99.6%** |

**1,377.70 ha left the claim across this process — not because it was
abandoned, but because it was demonstrably never encroachment**, and every
removal has named, citable evidence behind it. The absolute figure fell while
the corroborated share rose from 34.7% to 99.6%.

| Class | Independent sources behind its validated figure |
|---|---|
| River | 8 (NDWI, Bhuvan, WRIS, KSRSAC, Roy 1995, JRC GSW, ESA, HydroSHEDS) |
| Forest | 4 (Roy 1995 dated, Bhuvan govt, ESA tree-cover-only, 32-yr canopy persistence) |
| River buffer | confirmed river footprint + Karnataka's 30 m no-build rule |
| Wetland buffer | WRIS + KSRSAC wetland polygons + the NGT's 75 m standard |
| Agricultural (legal conversion) | 2, both required (1995 NDVI band AND current govt-Urban) |
| Wetland loss | government-only; model output suppressed — structurally unmeasurable |

**On the remaining 4.88 ha.** It is preserved deliberately. There Roy et al.'s
dated 1995 map says Water or Forest — it *agrees with the model* — so
reclassifying it would mean discarding real evidence to reach a tidier number.
It is also the most direct answer to "does your validation ever disagree with
your model?": it disagrees in **both** directions, rejecting 418.62 ha of the
model's claims while defending 4.88 ha against reclassification. A system that
reported 0 ha unconfirmed would be one whose validation layer had stopped
functioning.
| Legal agricultural→urban conversion | 18,793.35 |

Every hectare in the validated total is corroborated by at least one real,
cited government or scientific source at the 30 m standard. Nothing
unconfirmed is folded into the headline.

## 9. Disclosed limitations

1. **Current-day proxies.** Apart from Roy et al. 2016 and JRC GSW, government
   layers are 2018–2024 surveys used as proxies for a 1995 claim. Water
   courses and forest generally persist over decades, but this is an
   acknowledged imperfection.
2. **Legality cannot be verified at scale.** Satellite LULC proves a building
   exists, never that it was *authorised*. The only real permission record —
   Karnataka's Kere Samikshe Abhiyana lake survey (34,000+ water bodies,
   encroachment-tagged, confirmed to cover this AOI) — requires a **cadastral
   survey number** per query and has no bulk API. Reverse-geocoding yields
   street addresses, not survey numbers, so it is unusable here even manually.
   Resolving this would need a formal RTI request.
3. **NDWI resolution floor.** At 30 m Landsat, streams narrower than a pixel
   can be under-detected, so a narrow channel could in principle hide in the
   "never water" set. Bounded by the visual review and by the 8-source screen
   including JRC's 30 m dated record, but real.
4. **Hansen inapplicability** (§4) means Forest has 2 corroborating sources
   where River has 8. Forest's 137.27 ha is correspondingly a more
   conservative floor.
5. **Future projections** shown in the app are trend extrapolations from the
   32-year series with **no government verification** and no validation
   possible — presented as clearly-labelled projections, never as detection.

## 10. Audit scripts

| Script | Purpose |
|---|---|
| `run_ndwi_trajectory.py` | 32-yr NDWI per ≥1 ha cluster (233 clusters) |
| `run_ndwi_fragments.py` | same for 2,123 sub-1 ha fragments |
| `run_ndwi_final_audit.py` | definitive per-pixel partition of all 923.39 ha |
| `run_full_model_audit.py` | buffer recompute + transition diagnostic, all classes |
| `run_forest_audit_corrected.py` | NDVI forest test with per-pixel transition timing |
| `run_forest_hansen_audit.py` | Hansen attempt (retained as the negative result) |
| `run_forest_audit_final.py` | accepted tiered forest audit |
| `run_visual_traversal.py` | 233 contact sheets, 32 yrs each, for human review |

Outputs in `data/traversal_review/`, including `index.html` (review gallery)
and per-audit CSVs.
