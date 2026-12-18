# Spec Delta

## Purpose

Per-slice evaluation of any `peru-dev` run from its saved logits, and a reference-vs-variant
comparison that shows where a change acted.

## ADDED Requirements

### Requirement: Slice counts from dev logits
`scripts/slice_counts.py` SHALL read one run's per-chip water logits (174 `peru-dev` chips), the
labels and the 13-band chips. It SHALL write per-chip, per-slice TP/FP/FN/TN counts over labelled
pixels (label ≠ −1), with prediction = logit > 0. Slices SHALL be those of design decision 3 and
SHALL need no auxiliary raster. It SHALL NOT read any test-split file.

#### Scenario: Global IoU matches the run
- **WHEN** counts are computed for a run whose logged best `val/IoU_Flood` is known
- **THEN** the water IoU pooled from the counts of slice `all` equals it to 4 decimals, and the script prints both

#### Scenario: A chip is missing
- **WHEN** the logits directory holds fewer than the 174 dev chips
- **THEN** the script stops with an error naming the missing chips

### Requirement: October reference reproduced
Counts from the October Peru-only logits SHALL reproduce the recorded numbers before they are used
as the reference.

#### Scenario: Reference check
- **WHEN** `slice_report.py` reads reference counts of `peru/unet` seeds 0–2
- **THEN** it reports the global IoU mean ± std (expected 0.9415 ± 0.0019), the edge-band IoU (expected 0.740 ± 0.007) and the low-contrast IoU (expected 0.531 ± 0.007), and flags any difference above 0.001

### Requirement: Reference-vs-variant report
`scripts/slice_report.py` SHALL take a reference group and a variant group of slice-count files.
For every slice value it SHALL report:
- IoU, recall, precision and FPR as mean ± std over seeds;
- Δ IoU and Δ recall (variant − reference);
- a 95 % chip-bootstrap CI for each Δ (2,000 resamples, seed 0, the same chips for both groups).

It SHALL repeat the table without the dev chips flagged `doubtful`, and SHALL mark each slice as
`decision`, `explanatory` or `exploratory` as declared for the experiment.

#### Scenario: Report files
- **WHEN** the report runs for one experiment
- **THEN** it writes `report.md`, `report.csv` and a figure of the explanatory slices' Δ with CIs to the experiment's output directory

#### Scenario: Adoption line
- **WHEN** the report runs
- **THEN** it states the adoption outcome from global IoU with the rule of `sprint-ablations`, and states that slices do not decide it
