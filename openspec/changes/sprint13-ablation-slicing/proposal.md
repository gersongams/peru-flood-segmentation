## Why

The course's last sprint (weeks 13–14, "Catálogo de experimentos del último Sprint") asks for one
experiment, compared with the best stable configuration of the previous sprint, plus an optional
second one. Results go in a Markdown write-up with tables, figures, code links and evidence of
execution. A minimal deployment plan is due in week 14.

State at the start of the sprint (2026-12-11):
- **Best stable configuration.** The Peru-only U-Net, 0.9415 ± 0.0019 water IoU on `peru-dev`.
  Sprint action M1 (Optuna search, branch `avance-sem12-busqueda-bayesiana`) found nothing
  better: its best configuration scored 0.9395 ± 0.0017 and was not adopted (`docs/m1_hallazgos.md`).
- **Run-to-run variation.** M1 measured it: the same configuration and seed differ by up to
  0.0047 dev IoU between runs. Differences below that are not improvements.
- **Where the errors are** (`docs/failure_analysis_dev.md`):
  - the 1 px band at the water edge: 2.9 % of pixels, 59–66 % of the errors;
  - water bodies under 1 ha: recall 45–58 %;
  - low-contrast water (NDWI between −0.1 and 0.1): IoU 0.45–0.53.

  The foundation models (FMs) lose to the U-Net almost entirely in the edge band.
- **The FM decoder never sees full resolution.** In TerraTorch 1.2.13, `UNetDecoder` after
  `LearnedInterpolateToPyramidal` ends at 1/4 of the input resolution (128 × 128 for a 512 chip).
  `PixelWiseModel` then upsamples the logits ×4 bilinearly. This is a concrete mechanism for the
  edge gap.
- **Two actions of the week-11 plan target these slices and are not yet run:**
  - M2: a full-resolution branch for TerraMind and Prithvi;
  - M4: MNDWI and NDWI as extra U-Net input channels.

The authors chose M2 and M4 as this sprint's experiments, each analysed by slices. **Global dev
IoU decides adoption. The slices explain where a change acted.** They do not decide.

## What Changes

- **Branch.** `avance-sem13-ablacion-slicing`, from `avance-sem12-busqueda-bayesiana`. That
  branch holds M1 and the fixed pod scripts, and is not merged to `main`.
- **Slice evaluation.** Two parts:
  - `scripts/slice_counts.py` turns one run's dev logits into per-chip, per-slice
    TP/FP/FN/TN counts (a small CSV).
  - `scripts/slice_report.py` compares a variant group with a reference group. Per slice it
    reports mean ± std over seeds and the Δ with a chip-level bootstrap 95 % CI. It also gives
    results with and without the doubtful-label chips, and figures.

  Counts are computed where the logits live: the pod for new runs, the M4 Max for the October
  references. Only the CSVs travel.
- **M4.** `floodseg.transforms.AppendWaterIndices`, an albumentations transform that appends
  MNDWI and NDWI computed from the raw bands before normalization. Their mean and std come from
  `peru-train` only (`scripts/index_stats.py`). The U-Net takes 15 input channels
  (`configs/variants/unet_indices.yaml`). Nothing else changes.
- **M2.** `floodseg.hires.HiResBranchModel` wraps the unchanged TerraTorch encoder–decoder. A
  shallow CNN on the normalized input gives features at 1/1, 1/2 and 1/4. They are fused with the
  decoder output at 1/4 and while upsampling to 1/2 and 1/1, then a new head follows. Configs:
  `configs/variants/terramind_hires.yaml` and `prithvi_hires.yaml`. Nothing else changes.
- **Pod queue.** `scripts/cloud/run_sprint13.sh` runs, for each run:
  1. fit;
  2. `validate` of the best checkpoint with `SaveValPredictions`;
  3. `slice_counts`.

  It copies results to the volume as they finish, and the pod stops itself when the queue ends
  (lesson of M1).
- **Write-up.** `docs/sprint13_ablacion_slicing.md` (Spanish, for the course): design, results,
  slice tables, figures, interpretation, decision, links to code and logs, and the deployment
  plan. Plus EXPERIMENT_LOG and METHODS_NOTES entries.

## Capabilities

### New Capabilities
- `slice-evaluation`: per-slice counts from dev logits, and a reference-vs-variant report with
  chip-bootstrap CIs, usable for any run.
- `sprint-ablations`: the M2 and M4 ablations (one change each against the Peru-only reference,
  3 seeds, pre-registered decision and explanatory slices).

### Modified Capabilities
None.

## Impact

- New code:
  - `src/floodseg/{transforms,hires,slices}.py`;
  - `scripts/{slice_counts,slice_report,index_stats}.py`;
  - `scripts/cloud/run_sprint13.sh`;
  - `configs/variants/*.yaml`.

  Existing configs, `configs/frozen.yaml` and the data are unchanged.
- Compute: RunPod RTX 4090, about 9 training runs (3 U-Net + 3 TerraMind + 3 Prithvi), estimated
  under 10 USD. The authors have about 15 USD.
- Splits: `peru-train` for training, `peru-dev` for every decision. No test split is read.
- Reference counts need the October dev logits (`outputs/logits_dev/peru/<model>/seed<s>`, on the
  M4 Max). Fallback: retrain the references on the pod (`ref_*` runs).
