# Design

## Context

- **Machines.**
  - **This clone** (M1 Pro, macOS 13) cannot install the locked torch and has no `outputs/`.
    Code is written here. Torch-free scripts (`index_stats`, `slice_counts`, `slice_report`) run
    here with the no-project environment.
  - **The pod** trains and saves logits.
  - **The M4 Max** holds the October checkpoints and dev logits
    (`outputs/logits_dev/peru/<model>/seed<s>/*.npy`, float32 water logit, 174 chips).
- **M1 lessons:**
  - the pod must stop itself at the end of the queue;
  - copy small results as runs finish, not checkpoints at the end (pod download ran at 0.4 MB/s);
  - repeated runs differ by up to 0.0047 IoU.
- **TerraTorch 1.2.13 facts** (read from the wheel):
  - Transforms run on the raw HWC float32 image; `Normalize(means, stds)` runs after, on the batch.
  - `val_transform` / `test_transform` default to tensor conversion only, so M4 must set them.
  - `SemanticSegmentationTask(model=...)` accepts any `nn.Module` and skips the factory. M2 uses
    this.
  - The FM path (`LearnedInterpolateToPyramidal` → `UNetDecoder` [512, 256, 128, 64]) outputs
    64 channels at 1/4 resolution; `PixelWiseModel` upsamples the logits ×4.

## Goals / Non-Goals

**Goals:**
- Two ablations, M4 (U-Net + indices) and M2 (FM + full-resolution branch). Each has one change,
  3 seeds and the same data, splits, loss, optimizer and stopping rule as the reference.
- A reusable slice evaluation that explains where each change acted.

**Non-Goals:**
- Any test-split evaluation. All test sets were used once in October; EMSR936 is a separate
  action.
- Hyperparameter tuning of the variants. They keep the reference hyperparameters, which is the
  ablation rule.
- Prithvi or TerraMind with M4: added channels break their pretrained patch embedding.

## Decisions

1. **Adoption is decided on global dev water IoU** (authors, 2026-12-11).
   - **Rule:** adopt a variant if its 3-seed mean exceeds the reference mean by more than
     max(0.0047, 2 × the larger of the two seed std).
   - The 0.0047 is M1's measured run-to-run variation.
   - Otherwise the variant is not adopted. A negative or null result is reported as such.
2. **Slices explain; they do not decide.** Each experiment pre-declares its explanatory slices:
   - **M2:** IoU in the edge band (≤ 1 px); recall on water bodies < 1 ha; boundary-tolerant IoU
     (pixels ≥ 1.5 px from an edge); IoU > 10 px from an edge (control: the branch should not
     change far-from-edge pixels).
   - **M4:** IoU in the low-contrast band (−0.1 ≤ NDWI < 0.1, all labelled pixels); water recall
     by NDWI band.

   All other slices are exploratory and labelled so.
3. **Slices** (`floodseg.slices`) come from the label and the 13-band chip only, with no
   auxiliary rasters, so they run on any machine with `data/peru`. Same bins as
   `scripts/analyze_dev.py`, so the October numbers can be checked:

   | Slice | Bins |
   |---|---|
   | distance to label water edge | `edge (≤1 px)`, `2-3 px`, `4-10 px`, `>10 px` (`floodseg.metrics.edge_distance`) |
   | water body size (label water only; recall) | `<1 ha`, `1-10 ha`, `10-100 ha`, `>100 ha`; `dry` |
   | contrast (NDWI, all pixels) | `< -0.1`, `low (-0.1 to 0.1)`, `>= 0.1` |
   | water NDWI (label water only; recall) | `< -0.1`, `-0.1-0`, `0-0.1`, `0.1-0.3`, `> 0.3`; `dry` |
   | distance to thick cloud | `<5 px`, `5-20 px`, `20-50 px`, `>50 px` (rule of `build_peru_unosat.thick_cloud`) |
   | tolerant | `scored` (≥ 1.5 px from an edge) / `edge-excluded` |
   | date (chip) | `2023-03-22`, `2023-04-01` |
   | label quality (chip) | `doubtful`, `minor`, `ok` (all-blob flag in `docs/peru_doubtful_chips.md`) |
   | chip water fraction (chip) | `no water`, `<10 %`, `10-50 %`, `>50 %` |

   - NDWI uses the int8 ×100 rounding of `build_strata.py`, so band edges match.
   - Pixel-level slices are on labelled pixels (label ≠ −1). Prediction = logit > 0.
4. **Counts, not logits, travel.**
   - `slice_counts.py` writes one long CSV per run: run, chip, slice, value, tp, fp, fn, tn.
     That is about 174 × 35 rows.
   - **Check:** global IoU from the counts must equal the run's logged `val/IoU_Flood` to
     4 decimals (as in October).
5. **Report.**
   - Per group (reference or variant, 3 seeds): per-slice IoU, recall, precision and FPR, each
     pooled over chips per seed, then mean ± std over seeds.
   - **Δ CI:** 2,000 chip bootstrap resamples (rng seed 0), the same resampled chips for both
     groups. In each resample, IoU is pooled per seed, averaged over seeds, and the group means
     are subtracted. The 2.5–97.5 percentiles give the 95 % CI.
   - Seeds are not paired: the variant's seed s is a different network.
   - The chip bootstrap reflects that slice pixels cluster in few chips (October finding).
   - **Sensitivity:** the whole table is repeated without the dev chips flagged `doubtful`.
   - Outputs: `report.md`, `report.csv`, and one forest-style figure of the explanatory slices.
6. **M4 transform.**
   - Appended channels:
     - MNDWI = (B03 − B11) / (B03 + B11);
     - NDWI = (B03 − B08) / (B03 + B08);
     - the denominator is guarded with + 1e-6;
     - band order is that of the 13-band file: B03 index 2, B08 index 7, B11 index 11.
   - They are appended in train, val and test transforms, after D4 in training, so the indices
     follow the flips.
   - Means and stds for the two new channels come from all labelled and unlabelled pixels of the
     753 `peru-train` chips (`scripts/index_stats.py`). The 13 band stats stay those of
     `configs/unet.yaml`.
   - `in_channels: 15`. SMP adapts the ImageNet first conv to 15 channels (same mechanism as for
     13).
   - Rejected: precomputing 15-band files (about 20 GB of float32 and a second data copy).
7. **M2 branch.**
   - `HiResBranchModel(model_args, branch_channels=(32, 64, 64))` builds the standard model with
     `EncoderDecoderFactory` (same `model_args` as the reference config) and replaces only the
     path after the decoder.
   - **Branch:** conv-BN-ReLU ×2 at 1/1 (in → 32), then stride-2 blocks to 1/2 (64) and 1/4 (64),
     on the normalized input the model receives.
   - **Fusion:**
     - concat(decoder 1/4, branch 1/4) → conv block 64;
     - up ×2 → concat(branch 1/2) → conv block 64;
     - up ×2 → concat(branch 1/1) → conv block 32;
     - new head (dropout 0.1 + 1×1 conv → 2 classes).
   - Returns TerraTorch `ModelOutput`, so the task, loss, metrics and `SaveValPredictions` work
     unchanged.
   - The branch takes the model's input as the reference config feeds it: 13 bands for TerraMind
     and the 6 Prithvi bands for Prithvi (`output_bands` of `configs/prithvi_eo_v2_300.yaml`).
   - Learning rate: the reference LR for the whole model. The new layers are small, and a separate
     LR would be a second change.
   - Rejected:
     - UperNet (works at 1/16 here, `docs/feasibility.md`);
     - 2× input upsampling (4× tokens);
     - an edge-weighted loss (tests a different hypothesis; kept as the fallback if the branch
       fails to train).
8. **Queue.**
   - `run_sprint13.sh "<run specs>"`, where a spec is `<variant>:<seed>` and variant is one of
     `unet_indices`, `terramind_hires`, `prithvi_hires`, `ref_unet`, `ref_terramind_v1_base`,
     `ref_prithvi_eo_v2_300`.
   - Two runs in parallel on the 4090, as in October.
   - After each fit:
     1. `terratorch validate` with the best checkpoint and `SaveValPredictions`;
     2. `slice_counts`;
     3. rsync to the volume;
     4. delete `last.ckpt`.
   - At the end: `ALL_DONE`, then `runpodctl stop pod $RUNPOD_POD_ID` if `AUTO_STOP=1`.
9. **Reference counts.**
   - **Preferred:** run `slice_counts.py` on the M4 Max over the October logits
     (`peru/<model>/seed0..2`). Its global IoU must reproduce 0.9415 / 0.9265 / 0.9218 per seed,
     and its edge-band and low-contrast IoU must match `docs/failure_analysis_dev.md`.
   - **Fallback:** `ref_*` runs on the pod (+3 runs per model).

## Risks / Trade-offs

- **The custom `model` path is untested here (no torch).** A 2-epoch smoke run on the pod comes
  first. It checks that the checkpoint saves and reloads in `validate`, since
  `save_hyperparameters` may store the module.
- **M4 low-contrast slice vs label noise.** The low-contrast water is where UNOSAT labels are
  least reliable (Finding 2). The no-doubtful sensitivity and the write-up must say this.
- **The reference comes from October runs on another pod and commit.** The run-to-run term
  (0.0047) in the rule absorbs this. It is disclosed.
- **Prithvi + branch memory.** The reference Prithvi config uses batch 4. The branch adds
  full-resolution activations; if it does not fit, stop and decide. Changing the batch size
  would be a second change.
