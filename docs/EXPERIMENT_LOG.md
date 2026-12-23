# Experiment log

What was run, when, from which commit, and where each number comes from.
This is the trace for the thesis and paper: every number below is read from
the file named next to it (`metrics.csv` best epoch on `val/IoU_Flood`, or the
`terratorch validate` output log). Run directories live under `outputs/`, which
git ignores; each run directory holds `run.json` (seed, commit, dirty flag,
device, precision, versions, hardware, wall clock) and the resolved config.

Add an entry for every run or evaluation, newest at the bottom. Record failed
and discarded runs too, with the reason.

"Water IoU" = `val/IoU_Flood` (IoU of the water class, ignore pixels −1
excluded). "dev" = `peru-dev` (UNOSAT 2023 labels, 174 chips). Sen1Floods11
`valid` (89 chips) and `peru-dev` scores are not comparable with each other.

## 2026-09-29 — MPS feasibility

Commit `d5ecafa`. Details and measured speed/memory in `docs/feasibility.md`.

## 2026-10-11/12 — Sen1Floods11 baselines, seed 0 (Mac, MPS, fp32)

Train on Sen1Floods11 official `train` (252), select on `valid` (89).

| Model | Best valid water IoU | mIoU | Best epoch / epochs run | Wall clock | Commit | Run dir |
|---|---|---|---|---|---|---|
| U-Net (ResNet-34) | 0.8188 | 0.8973 | 69 / 90 | 1.5 h | `3762328` | `outputs/runs/unet/lightning_logs/version_1` |
| TerraMind v1-B | 0.8168 | 0.8958 | 97 / 100 (hit cap) | 3.8 h | `3762328` | `outputs/runs/terramind_v1_base/lightning_logs/version_1` |
| Prithvi-EO-2.0 300M | 0.8327 | 0.9052 | 72 / 93 | 6.5 h | `5961853` | `outputs/runs/prithvi_eo_v2_300/lightning_logs/version_1` |

All `dirty: false`. Only seed 0 exists so far (tasks 3.4–3.6 open).

## 2026-10-12 — Peru dataset built (no manual labelling)

- UNOSAT 2023 chips: `scripts/build_peru_unosat.py` (commit `9505a7b`), 1,291 chips
  (668 for 2023-03-22, 623 for 2023-04-01), manifest `data/peru/unosat2023/manifest.csv`.
- Spatial-block split: `scripts/split_peru_unosat.py` (commit `53190c4`), train 753 /
  dev 174 / test 172 / buffer 192 chips, `data/peru/unosat2023/splits/`.
- `peru-2017-test`: `scripts/build_peru_emsr2017.py` (commit `f06df2c`), 204 chips,
  `data/peru/emsr2017/manifest.csv`.
- Label sources: `docs/peru_label_sources.md`.
- Held-out guard (`check_train_split`) added in commit `93022b1`.

## 2026-10-12 — Peru-only U-Net demo (Mac)

`outputs/runs_peru/unet_demo/lightning_logs/version_0`, commit `f06df2c` (dirty, demo
mode), 3 epochs: dev water IoU 0.6195. Pipeline check only.

## 2026-10-12/13 — Peru-only, seed 0 (Mac, MPS, fp32)

Pretrained backbone → `peru-train`, early stopping (patience 20) on `peru-dev`.
Command: `terratorch fit -c configs/<m>.yaml -c configs/datasets/peru_unosat.yaml -c configs/trainer/mps.yaml --seed_everything 0`.

| Model | Best dev water IoU | mIoU | Best epoch / epochs run | Wall clock | Commit | Run dir |
|---|---|---|---|---|---|---|
| U-Net | 0.9413 | 0.9664 | 51 / 72 | 2.0 h | `93022b1` | `outputs/runs_peru/unet/lightning_logs/version_0` |
| TerraMind v1-B | 0.9270 | 0.9581 | 50 / 71 | 6.2 h | `483e123` | `outputs/runs_peru/terramind_v1_base/lightning_logs/version_0` |
| Prithvi-EO-2.0 300M | 0.9215 | 0.9550 | 53 / 74 | 13.4 h | `483e123` | `outputs/runs_peru/prithvi_eo_v2_300/lightning_logs/version_0` |

Wall clock includes the Mac sleeping or hibernating (lid closed, battery empty), so it
is not a speed measurement. These runs are kept as a cross-device check; the reported
Peru-only results are the cloud runs below.

Discarded: a U-Net seed-1 run started on the Mac and stopped after about 20 minutes when
training moved to RunPod (`outputs/runs_peru/unet/lightning_logs/version_1`, incomplete).

## 2026-10-13 — RunPod speed test (demo gate)

Pod `r62ve4bh8iksdj`, RTX 4090, Secure Cloud, US-NC-1, $0.89/h (RunPod catalog read).
Commit `7fa328b`, 2 epochs per model, 16-mixed (`configs/trainer/cuda.yaml`):
U-Net 54 s, TerraMind 67 s, Prithvi 96 s wall clock (`run.json`). Estimated full job
(3 models × 3 seeds) about 7 h, about $6–7.

Problems hit and fixed during the cloud set-up (scripts in `scripts/cloud/`):
1. rsync failed on the volume (`chown` not permitted) → `-rlt` (commit `7f39102`).
2. The queue log inside the repo made the tree dirty → provenance guard refused to train.
3. The `/workspace` volume quota filled (12 GB venv + 4.8 GB uv cache) → checkpoint
   writes hung after the first save; venv, cache and run outputs moved to container
   disk (commits `f7c1b49`, `55c5e04`).
4. Container disk filled with checkpoints (Prithvi 3.9 GB each) → Prithvi seed-1
   crashed with `OSError: [Errno 28]`; finished runs now keep only `best-*.ckpt`
   (commit `45270f1`). The failed attempt and a just-started U-Net seed 2 were deleted
   and rerun from scratch.

## 2026-10-13/14 — Peru-only, 3 seeds (RunPod RTX 4090, 16-mixed)

Same configs as the Mac Peru-only runs; only device and precision differ.
Queue: `scripts/cloud/run_queue.sh "unet terramind_v1_base prithvi_eo_v2_300" "0 1 2"`.
Run dirs: `outputs/runs_cloud/<model>/lightning_logs/seed<s>`; per-run table:
`outputs/runs_cloud/summary_peru_dev.csv`. All runs `dirty: false`, commit `55c5e04`
or `45270f1` (these differ only in `scripts/cloud/run_queue.sh`).

| Model | seed 0 | seed 1 | seed 2 | Dev water IoU mean ± std | Dev mIoU mean ± std |
|---|---|---|---|---|---|
| U-Net | 0.9397 | 0.9434 | 0.9414 | **0.9415 ± 0.0019** | 0.9665 ± 0.0011 |
| TerraMind v1-B | 0.9275 | 0.9237 | 0.9283 | 0.9265 ± 0.0025 | 0.9579 ± 0.0014 |
| Prithvi-EO-2.0 300M | 0.9212 | 0.9225 | 0.9217 | 0.9218 ± 0.0007 | 0.9552 ± 0.0004 |

std is the sample std over 3 seeds. Best epochs: U-Net 51/98/63, TerraMind 92/93/88
(all three hit the 100-epoch cap, so TerraMind may be slightly under-trained),
Prithvi 48/51/44. Training time per run 22–35 min (`run.json` wall clock).

Cross-device check, seed 0, Mac fp32 vs 4090 16-mixed: U-Net 0.9413 vs 0.9397,
TerraMind 0.9270 vs 0.9275, Prithvi 0.9215 vs 0.9212.

Cost: pod uptime 24,930 s (RunPod `get-pod` read) × $0.89/h ≈ $6.2 GPU time, plus the
stopped-volume fee. Pod stopped 2026-10-14; results copied to the Mac and checked
file by file.

## 2026-10-14 — Sen1Floods11-only models evaluated on `peru-dev` (comparison row)

The seed-0 Sen1Floods11 checkpoints above, without Peru training, evaluated on
`peru-dev` with each model's own normalization. Commit `45270f1` (clean), Mac MPS fp32.
Command: `terratorch validate -c configs/<m>.yaml -c configs/datasets/peru_unosat.yaml -c configs/trainer/mps.yaml --ckpt_path <best ckpt>`.
Logs: `outputs/eval_s1f11_<m>.log`.

| Model | Checkpoint | Dev water IoU | Dev mIoU | Peru-only mean (above) |
|---|---|---|---|---|
| U-Net | `outputs/runs/unet/.../best-epoch=69.ckpt` | 0.8354 | 0.9041 | 0.9415 |
| TerraMind v1-B | `outputs/runs/terramind_v1_base/.../best-epoch=97.ckpt` | 0.7951 | 0.8797 | 0.9265 |
| Prithvi-EO-2.0 300M | `outputs/runs/prithvi_eo_v2_300/.../best-epoch=72.ckpt` | 0.8758 | 0.9281 | 0.9218 |

Single seed only. Without Peru data Prithvi transfers best and TerraMind worst; with
Peru training the order flips and U-Net leads.

## 2026-10-14 — Peru dataset frozen (v1)

`scripts/freeze_peru.py` (commit `f5319e5`): all 2,990 chip files match their manifest
SHA-256; manifests and split lists pinned in `docs/peru_v1_checksums.txt`. Data card:
`docs/peru_data_card.md`.

## 2026-10-14 — Sen1Floods11 → Peru fine-tuning, 3 seeds (RunPod RTX 4090, 16-mixed)

Same Peru-only configs, but the weights start from the seed-0 Sen1Floods11 best
checkpoints above (`floodseg.callbacks.InitFromCheckpoint`, model weights only;
optimizer and epochs start fresh). Commit `0edf781`. Local check first (Mac, 1 epoch,
U-Net): dev water IoU 0.879 after one epoch, so the weights load.
Pod `827muf75pdgnme` (RTX 4090, Secure Cloud, EUR-IS-2, $0.89/h; the first pod could
not restart because its host had no free GPU). Queue:
`INIT_DIR=/workspace/init_s1f11 scripts/cloud/run_queue.sh ... "0 1 2"`, outputs
`runs_cloud_s1f11_ft`. First epoch of U-Net seed 0: dev water IoU 0.910 (from scratch on
the 4090: 0.556).

Results (run dirs `outputs/runs_cloud_s1f11_ft/<model>/lightning_logs/seed<s>`, per-run
table `outputs/runs_cloud_s1f11_ft/summary_peru_dev.csv`; all `dirty: false`, commit
`0edf781`; all 9 runs `exit=0` and marked done; copy verified file by file, 82 files):

| Model | seed 0 | seed 1 | seed 2 | Dev water IoU mean ± std | Dev mIoU mean ± std | Best epochs |
|---|---|---|---|---|---|---|
| U-Net | 0.9400 | 0.9364 | 0.9385 | 0.9383 ± 0.0018 | 0.9647 ± 0.0011 | 52 / 28 / 31 |
| TerraMind v1-B | 0.9279 | 0.9291 | 0.9275 | 0.9282 ± 0.0009 | 0.9588 ± 0.0005 | 23 / 22 / 15 |
| Prithvi-EO-2.0 300M | 0.9229 | 0.9240 | 0.9240 | 0.9236 ± 0.0006 | 0.9562 ± 0.0004 | 38 / 58 / 37 |

All three seeds start from the same seed-0 Sen1Floods11 checkpoint, so the std covers
only the Peru stage. Pod uptime 19,926 s (RunPod `pod-action stop` read) × $0.89/h ≈
$4.9; pod stopped 2026-10-14 after the download was verified.

## 2026-10-14 — Failure analysis on `peru-dev` (phase C)

- Strata (task 6.1): `scripts/build_strata.py dev` → `data/peru/strata/unosat2023/`
  (ESA WorldCover 2021 v200 tiles S06W081, S09W081; Copernicus DEM GLO-30 tiles
  S06/S07 × W080/W081, from the public AWS buckets, in `data/aux/`; UNOSAT existing
  water; thick-cloud distance; NDWI).
- Predictions: `terratorch validate ... --trainer.callbacks+=floodseg.callbacks.SaveValPredictions`
  (commit `7662657`) for the 9 Peru-only cloud checkpoints and the 3 Sen1Floods11-only
  checkpoints, on the Mac (MPS, fp32) → `outputs/preds_dev/`. The re-evaluated dev
  water IoU of every cloud run matches its training log to 4 decimals (e.g. U-Net seed 0
  0.9397, TerraMind seed 0 0.9275, Prithvi seed 0 0.9212).
- Analysis: `scripts/analyze_dev.py`, `scripts/report_dev.py`, `scripts/plot_dev_chips.py`
  → `outputs/analysis_dev/`. Write-up with all tables: `docs/failure_analysis_dev.md`.
- Follow-up checks (same day): NDWI binned over all labelled pixels (precision/recall
  in the low-contrast band), ECE/AUROC restricted to pixels within 10 px of a water
  edge, patch size checked in code (16 px for both foundation models). Fine-tuned
  models' predictions added (`outputs/preds_dev/s1f11_ft/`; re-evaluated dev IoU matches
  each training log to 4 decimals). Results in `docs/failure_analysis_dev.md`.

## 2026-10-14 — Cloud clean-up

Both RunPod pods (`r62ve4bh8iksdj`, `827muf75pdgnme`) terminated on the user's request after
all results were on the Mac; `list-pods` returns none. Nothing on RunPod bills any more.

## 2026-10-14 — Uncertainty on `peru-dev` (tasks 5.1, 5.3, 5.4) and an AUROC correction

- `scripts/uncertainty_dev.py` → `outputs/analysis_dev/uncertainty.csv`, write-up
  `docs/uncertainty_dev.md`: seed ensembles (entropy, MI) and temperature scaling
  (2-fold by chip on dev) for the Peru-only and Sen1Floods11 → Peru models.
- Correction: the error-detection AUROC in the first version of
  `docs/failure_analysis_dev.md` used a 1000-bin histogram that overstated it (U-Net
  0.710 instead of 0.662). `scripts/analyze_dev.py` now uses the exact rank-based AUROC
  (checked against `scipy.stats.rankdata`: 0.6574 on the same pixels); the document was
  corrected.

## 2026-10-14 — TerraMind Peru-only, 200-epoch cap (under-training check)

Pod `n7g3tfutcmy68k` (RTX 4090, Secure Cloud, US-IL-1, $0.89/h). Commit `0c3ee97`.
`RUN_NAME=runs_cloud_tm200 run_queue.sh terramind_v1_base 0 --trainer.max_epochs=200`.
Result (`outputs/runs_cloud_tm200/terramind_v1_base/lightning_logs/seed0`, `dirty: false`,
29 min): early stopping ended it after 98 epochs; best dev water IoU **0.9270** (mIoU
0.9582) at epoch 77, against 0.9275 at epoch 92 with the 100-epoch cap (seed 0). The cap
was not limiting TerraMind. Copy verified (10 files); pod created 11:42 UTC and deleted
right after the copy, about 45 min ≈ $0.7; `list-pods` returns none.

## 2026-10-14 — Sen1Floods11 `valid` predictions; second AUROC correction (float16 saturation); logits re-inference

- Sen1Floods11 `valid` predictions of the three seed-0 Sen1Floods11 checkpoints
  (`terratorch validate -c configs/<m>.yaml -c configs/trainer/mps.yaml --ckpt_path <best ckpt>`
  with `SaveValPredictions`), commit `b48fb97` (clean), Mac MPS fp32 →
  `outputs/preds_valid/` (float16 probabilities; superseded below). Water IoU 0.8188 /
  0.8168 / 0.8327 = training log.
- **Correction.** `SaveValPredictions` stored float16 probabilities. float16 has only two
  values in [0.99951, 1] (0.99951 and 1.0) but resolves down to ~1e-7 near 0, and 99 % of
  dev pixels lie in that saturated range, so the confidence ranking of confident pixels
  depended on the predicted class. This biased every error-detection AUROC and the
  temperature fits (e.g. Prithvi Peru-only seed 0 AUROC 0.607 as stored vs 0.687 with
  symmetric clipping; ensemble 0.862 vs 0.771). IoU, recall/FPR strata and raw ECE are not
  affected (they depend only on the 0.5 threshold and the top confidence bin). The
  "|logit| ≈ 7.6" caveat in the first `docs/uncertainty_dev.md` was also wrong (1.0 mapped to
  +13.8 with the 1e-6 clip).
- Fix: `SaveValPredictions` now saves the float32 water logit z = logit_water − logit_other
  (commit `583c018`); analysis scripts work on logits in float64, ensemble logit from both
  tails in log space. All 24 predictions recomputed from the same checkpoints, Mac MPS fp32,
  commit `583c018` (clean): 9 Peru-only + 9 Sen1Floods11 → Peru + 3 Sen1Floods11-only on
  `peru-dev` → `outputs/logits_dev/`, 3 Sen1Floods11-only on `valid` → `outputs/logits_valid/`
  (logs next to them). Every run's water IoU matches its training log to 4 decimals.
  Size of the old bias: `scripts/float16_diagnostic.py`.
  `outputs/preds_dev/` and `outputs/preds_valid/` are kept only as a record of the old numbers.

## 2026-10-14 — Calibration analysis on the logits (tasks 5.3, 5.4, 6.4)

`scripts/analyze_dev.py`, `scripts/uncertainty_dev.py`, `scripts/calibration_dev.py`,
`scripts/report_dev.py`, `scripts/report_calibration.py` on `outputs/logits_dev/` and
`outputs/logits_valid/` → `outputs/analysis_dev/` (log `run_logits.log`). Temperatures fitted
on Sen1Floods11 `valid` (seed-0 Sen1Floods11 models, `temperatures_valid.json`): U-Net 1.73,
TerraMind 1.01, Prithvi 2.80. Results: `docs/calibration_dev.md`, `docs/uncertainty_dev.md`
(rewritten), AUROC rows of `docs/failure_analysis_dev.md` corrected. Mac CPU, about 1 h 20 min
in total. Method and decisions: `docs/METHODS_NOTES.md`.

## 2026-10-14 — Label QA, band statistics and transfer matrix (tasks 4.4, 6.2)

- Peru-only and Sen1Floods11 → Peru checkpoints (all 18) evaluated on Sen1Floods11 `valid`:
  `terratorch validate -c configs/<m>.yaml -c configs/trainer/mps.yaml --ckpt_path <best ckpt>`,
  commit `71ccc9c` (clean), Mac MPS fp32, logs `outputs/eval_valid/{peru,s1f11_ft}_<m>_seed<s>.log`.
  All 18 finished. Water IoU, mean ± std over seeds: Peru-only U-Net 0.6898 ± 0.0065,
  TerraMind 0.6559 ± 0.0131, Prithvi 0.6527 ± 0.0190; Sen1Floods11 → Peru 0.7019 ± 0.0133,
  0.6911 ± 0.0234, 0.6805 ± 0.0056. Matrix with the existing logs:
  `scripts/transfer_matrix.py` → `outputs/transfer/matrix.{md,csv}`.
- `scripts/label_qa.py [--figs] [--check]` → `outputs/label_qa/` (no model used for the flags;
  `--check` compares with the Peru-only logits afterwards). List: `docs/peru_doubtful_chips.md`.
  Threshold revision (±0.2 → 0.5 / −0.1) recorded in `docs/METHODS_NOTES.md`.
- `scripts/band_stats.py` → `outputs/band_stats/`.
- Write-up: `docs/domain_shift_dev.md`. CPU parts about 2 min each on the Mac.

## 2026-10-14 — Edge-tolerant IoU, index baselines, UNOSAT provenance (no training)

CPU evaluations on existing outputs, Mac; no test split used.
- `scripts/edge_tolerance.py` (commit `266281b`) on `outputs/logits_dev/{peru,s1f11_ft}` →
  `outputs/analysis_dev/edge_tolerance.{md,csv}`.
- `scripts/index_baseline.py` (commit `822a9c4`) on `peru-dev` and Sen1Floods11 `valid` →
  `outputs/analysis_dev/index_baseline.{md,csv}` (MNDWI/NDWI threshold sweep; Otsu on unlabelled
  `peru-train`: t = 0.0391, dev IoU 0.5718).
- `scripts/unosat_provenance.py` (commit `5d769fe`) on `data/unosat2023/raw/` →
  `outputs/label_qa/unosat_geometry.csv`.
Results and interpretation: `docs/METHODS_NOTES.md` (entries of 2026-10-14).

## 2026-10-14/15 — Sen1Floods11 source models for phase D (phase-D tasks 1.1–1.4; plan 3.4–3.6)

RunPod, EU-RO-1, RTX 4090 Secure Cloud ($0.89/h), `16-mixed`, commit `8a8fee4` (clean on the
pod; every `run.json` has `dirty: false`), torch 2.14.0, lightning 2.6.6, terratorch 1.2.13.
Launched with `DATASET=s1f11 RUN_NAME=<name> bash scripts/cloud/run_queue.sh <model> <seeds>
--optimizer.init_args.lr=<lr> [--trainer.max_epochs=200]`. Official Sen1Floods11 splits
(train 252 / valid 89); early stopping and best checkpoint on `val/IoU_Flood` (patience 20),
so the `valid` IoU below is the selection score, not an unbiased estimate.
Copied back with `scripts/cloud/fetch_results.sh` → `outputs/<name>/`; every folder verified
file by file (three transfers dropped with "rsync: unexpected end of file" and were resumed;
all matched on the retry). Queue logs: `outputs/{setup,sweep,extra,final,tm5}.log`,
`outputs/final_choice.txt`. Numbers below recomputed from each run's `metrics.csv`
(max of `val/IoU_Flood`).

Pods:
- `0abbsqm79fyphu`: failed setup. Host CUDA 12.8 (driver 570), but the lockfile's torch
  2.14.0+cu130 needs CUDA 13. Deleted; $0.28 (pod billing read). Fix for later pods: create
  with `gpu.minCudaVersion: "13.0"`.
- `rev6hvyw1g0fdl`: image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, driver 580,
  created 2026-10-14 21:50 UTC, deleted 2026-10-15 after verification; $4.28 (pod billing:
  $1.946 on 10-14 + $2.335 on 10-15). Includes ≈ 50 min idle between the last run
  (00:41 UTC) and the start of the copy. **Section 1 total $4.56.**

LR sweep, seed 0, max 100 epochs (best `valid` water IoU, epoch of best, last epoch):

| Model | LR | Folder | IoU | best ep | last ep |
|---|---|---|---|---|---|
| U-Net | 3e-5 | `s1f11_lr3e-5` | 0.7964 | 63 | 83 |
| U-Net | 1e-4 | `s1f11_lr1e-4` | 0.8140 | 39 | 59 |
| U-Net | **3e-4** | `s1f11_lr3e-4` | **0.8325** | 95 | 99 (cap) |
| U-Net | 1e-3 | `s1f11_lr1e-3` | 0.8154 | 39 | 59 |
| TerraMind v1-B | 1e-5 | `s1f11_lr1e-5` | 0.7504 | 38 | 58 |
| TerraMind v1-B | 2e-5 | `s1f11_lr2e-5` | 0.8197 | 99 | 99 (cap) |
| TerraMind v1-B | **5e-5** | `s1f11_lr5e-5` | **0.8354** | 60 | 80 |

Final runs, max 200 epochs (cap raised because two sweep runs peaked at the 100-epoch cap;
authors approved):

| Model, LR | Folder | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|---|
| U-Net, 3e-4 | `s1f11_src_unet` | 0.8330 (ep 83) | 0.8300 (ep 74) | 0.8315 (ep 89) | **0.8315 ± 0.0015** |
| TerraMind, 5e-5 | `s1f11_src_terramind_lr5e-5` | 0.8333 (ep 52) | 0.8359 (ep 88) | 0.8355 (ep 63) | **0.8349 ± 0.0014** |
| TerraMind, 2e-5 (superseded) | `s1f11_src_terramind` | 0.8258 (ep 112) | 0.7971 (ep 47) | 0.8194 (ep 86) | 0.8141 ± 0.0151 |

- **Mistake, superseded runs.** The TerraMind final runs were first queued with LR 2e-5,
  hardcoded before the 5e-5 sweep run had finished. 5e-5 was better, so the three seeds were
  rerun at 5e-5. The 2e-5 runs are kept and logged but not used.
- **Reproducibility (plan 3.5).** U-Net seed 0 rerun with identical settings
  (`s1f11_src_unet_repeat`): 0.8161 (best ep 34, stopped ep 54) vs 0.8330 (best ep 83). Run-to-run
  difference on the 4090 = 1.7 IoU points, larger than the seed std (0.15). Not bit-reproducible
  (cuDNN nondeterminism + mixed precision), amplified by early stopping on a noisy curve.
- `run.json`/`hparams.yaml` show `lr: 0.001` (the task's unused `lr` field). The optimizer
  actually used is in `config.yaml` → `optimizer.init_args.lr` (3e-4 U-Net, 5e-5 TerraMind).
- Wall clock per run: U-Net 336–648 s, TerraMind 379–839 s.
- Phase-D source checkpoints: `outputs/s1f11_src_unet/unet/lightning_logs/seed{0,1,2}/checkpoints/`
  and `outputs/s1f11_src_terramind_lr5e-5/terramind_v1_base/lightning_logs/seed{0,1,2}/checkpoints/`.

## 2026-10-15 — Phase-D source-only models and index baselines on `peru-dev` (tasks 3.1, 3.2)

Mac MPS fp32, commit `b846843` (clean). Logits of the phase-D Sen1Floods11 source models on
`peru-dev`: `terratorch validate -c configs/<m>.yaml -c configs/datasets/peru_unosat.yaml
-c configs/trainer/mps.yaml --trainer.callbacks+=floodseg.callbacks.SaveValPredictions
--trainer.callbacks.out_dir=outputs/logits_dev/<regime>/<m>/seed<s> --ckpt_path <best ckpt>`.
- `s1f11_src`: U-Net (`outputs/s1f11_src_unet`) and TerraMind LR 5e-5
  (`outputs/s1f11_src_terramind_lr5e-5`), seeds 0–2. Dev water IoU (TerraTorch log):
  U-Net 0.8433 / 0.8545 / 0.8114; TerraMind 0.7639 / 0.5978 / 0.7464.
- `s1f11_src_lr2e-5`: the superseded TerraMind LR 2e-5 runs (`outputs/s1f11_src_terramind`),
  diagnostic only: 0.7314 / 0.5788 / 0.7660.
- Logs `outputs/logits_dev/log_s1f11_src*_seed<s>.txt`; 174 logit files per run.
Table: `scripts/phaseD_dev_table.py` (new `src/floodseg/metrics.py`) → `outputs/phaseD/dev_table.md`,
`outputs/phaseD/dev_table_runs.csv`. The script's IoU equals the TerraTorch logs to 4 decimals.
Interpretation: `docs/METHODS_NOTES.md` (2026-10-15).

## 2026-10-15 — AdaBN, U-Net, 3 seeds (task 3.3)

`uv run python scripts/adabn.py`, commit `d48fc3f` (clean), Mac MPS. Sources:
`outputs/s1f11_src_unet/unet/lightning_logs/seed{0,1,2}` (best `valid` checkpoints). Pool
`peru-train` (753 images). Output `outputs/logits_dev/adabn/unet/seed<s>/` (+ `run.json`).
Dev water IoU (`scripts/phaseD_dev_table.py`): 0.9052 / 0.9071 / 0.8783, mean 0.8969 ± 0.0161
(source-only 0.8364 ± 0.0224). 43–66 s per seed.

## 2026-10-15 — Test-time alignment, TerraMind decoder AdaBN, self-training demos (tasks 3.4 part 1, 4.4)

Mac MPS fp32. `scripts/adabn.py terramind_v1_base` and `scripts/input_alignment_dev.py`,
commit `4903b5f` (clean) → `outputs/logits_dev/{adabn,hm,fda}/<model>/seed<s>/` (+ run.json).
Dev water IoU (`scripts/phaseD_dev_table.py`): TerraMind decoder AdaBN 0.7333 / 0.5407 / 0.6948;
HM U-Net 0.8748 / 0.8677 / 0.8778, TerraMind 0.8152 / 0.8091 / 0.8024; FDA U-Net
0.0105 / 0.0117 / 0.0125, TerraMind 0.0085 / 0.0114 / 0.0112. Demos of `scripts/self_train.py
--variant mic --demo` (20 iterations) for U-Net and TerraMind seed 0, commit `db9c33a` +
uncommitted runner (dirty; demo only): logs `outputs/phaseD/demo_{unet,terramind}_mic.log`.

## 2026-10-15 — Phase-D self-training on RunPod (tasks 4.5–4.7, 4.9): pod session

Pod `otv36sv0k42lyh` ("peru-flood-phaseD-selftrain"), Secure Cloud RTX 4090, $0.89/h,
EUR-IS-1 (EU-RO-1 had no capacity at create time), CUDA 13.0 host, driver 580.65.06, 16 vCPU
allocated, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk,
60 GB `/workspace` (network filesystem). Created 12:55 UTC. Code: commit `e8a5841` (clean),
`bash /workspace/setup_pod.sh e8a5841` (torch 2.14.0+cu130).
- **Data on the pod, no Peru label file:** 753 pool + 174 dev images, Peru split lists,
  Sen1Floods11 downloaded on the pod (`scripts/download_sen1floods11.py`, official GCS bucket),
  slim source checkpoints (sha256 checked after transfer). `read_manifest` verified all 753
  pool images against the manifest checksums; no `label`, `emsr2017` or raw UNOSAT folder.
- **Upload problem:** a single SSH stream from the Mac to Iceland ran at ≈ 0.5 MB/s (the Mac's
  uplink measured 475 Mbps), so `sync_phaseD.sh` would have taken > 2 h. Fixed with 16
  parallel rsync streams (≈ 17 MB/s; too many simultaneous connections were reset by sshd and
  were retried) and 50 MB checkpoint chunks sent in parallel. Upload and setup took until
  13:43 UTC (≈ 48 min of pod time). For later sessions: parallel transfer from the start,
  download public data on the pod.
- Queues started 13:43 UTC: `scripts/cloud/run_phaseD.sh scripts/cloud/jobs_phaseD_<model>.txt`,
  U-Net and TerraMind in parallel on the GPU. Early speed (shared GPU): TerraMind ≈ 4 it/s,
  U-Net ≈ 2.7 it/s (input-bound; GPU utilization 40 %).
- **Queues finished** (`outputs/phaseD/pod_logs/queue_*.log`, all 22 runs exit 0): TerraMind
  17:50 UTC, U-Net 19:34 UTC. All runs at commit `e8a5841` (clean), 4,000 iterations,
  16-mixed precision, 0 collapse events (see the METHODS_NOTES caveat: the watch only detects
  a *shrinking* water fraction). Wall clock under shared GPU load: TerraMind `st` 890–1,025 s,
  `mic` 1,112–1,286 s; U-Net `st` 1,391–1,693 s, `mic` 1,871–1,989 s. Peak memory (CUDA, per
  process): TerraMind 6.8 GB (`mic` 8.9 GB), U-Net 4.5 GB (`mic` 6.1 GB).
- **Fetch:** `scripts/cloud/fetch_phaseD.sh 157.157.221.29 30398 10` failed first (BSD
  `xargs -I` limits a substituted argument to 255 bytes: "command line cannot be assembled,
  too long"); fixed by passing the folder as `$1` to `bash -c`. Re-run: "verified: 4048 files
  match" (same file list and sizes on pod and Mac). Local: `outputs/phaseD/self_train/<tag>/<model>/seed<s>/`
  (run.json, metrics.csv, train/eval logs, packed dev predictions iter 1,000–3,000, final
  teacher + student `iter4000.pt`), `outputs/logits_dev/<tag>/<model>/seed<s>/` (final dev logits).
- **Pod deleted** 19:41 UTC (`list-pods` empty afterwards). Billing read at ≈ 19:42 UTC
  (`list-pod-billing`, podId `otv36sv0k42lyh`): $5.34 (GPU $5.249 + disk $0.089). Expected
  ≈ $6.0 from uptime × rate (12:55–19:41 UTC ≈ 6.8 h × $0.89/h); the billing record lags.
  Second read ≈ 20:30 UTC: $5.72 (GPU $5.620 + disk $0.095), still converging to ≈ $6.0.
- **Scoring (Mac):** `uv run python scripts/phaseD_dev_table.py` → `outputs/phaseD/dev_table.md`,
  `dev_table_runs.csv`; `uv run python scripts/phaseD_oracle.py` → `outputs/phaseD/oracle_selection.{csv,md}`;
  paired per-seed deltas → `outputs/phaseD/paired_deltas.csv`; teacher water fraction on pool
  batches from `metrics.csv` → `outputs/phaseD/water_frac_trajectory.csv`. Results:
  METHODS_NOTES 2026-10-15 "Self-training results on `peru-dev`".

## 2026-10-15 — Post-hoc diagnostic: self-training teachers evaluated without AdaBN (Mac)

`uv run python scripts/eval_adapted.py outputs/phaseD/self_train/<st|mic>/<model>/seed<s> --no_adabn`
for both backbones, seeds 0–2 (12 evaluations, MPS, final teacher `iter4000.pt`) →
`outputs/logits_dev/<st|mic>_noadabn/<model>/seed<s>/`; scored with `scripts/phaseD_dev_table.py`
(rows labelled "post-hoc diagnostic"). Code: commit `ef9ec28`.
Results and the correction they cause: METHODS_NOTES 2026-10-15 "Correction: the
evaluation-time AdaBN pass causes most of the self-training drop".

Addendum: the 10 seed-0 oracle-grid runs (5 per backbone) were also evaluated with `--no_adabn`
(final teacher) → `outputs/logits_dev/st_a*_noadabn/<model>/seed0/`; scored inline (pooled
counts with `floodseg.metrics`, 174 files asserted) → `outputs/phaseD/oracle_grid_noadabn.md`.

## 2026-10-15 — Phase-D diagnostics as a script (no new runs)

`uv run python scripts/phaseD_diagnostics.py` (after `scripts/phaseD_dev_table.py`) →
`outputs/phaseD/{paired_deltas.csv, water_frac_trajectory.csv, dev_water_fraction.csv, oracle_grid_noadabn.md}`;
reproduces the inline results of the earlier phase-D entries (METHODS_NOTES 2026-10-15, reproducibility entry).

## 2026-10-15/16 — Pod session 2 (Prithvi source models, training-time HM/FDA): launch

Pre-registration: METHODS_NOTES 2026-10-15 "Pod session 2". Pod `dkck0ayqh3cylh`
("peru-flood-phaseD2-prithvi-align"), Secure RTX 4090, $0.89/h, EUR-IS-2 (availability read:
LOW stock in EU-CZ-1, EU-RO-1, EUR-IS-1, EUR-IS-2), CUDA 13.2 host, 18 vCPU, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk, 60 GB `/workspace`.
Code commit `e8001a4`; `scripts/cloud/sync_phaseD2.sh` (repo bundle + `train_params.npz`,
sha256 checked; no Peru data on the pod, checked); Sen1Floods11 downloaded on the pod (446 S2Hand chips).
- **Launch problems:** (1) the pod had only the official split CSVs; the `.txt` lists TerraTorch
  reads are written by `floodseg.sen1floods11.write_split_lists`, which neither the setup nor the
  download script runs. The first launch was stopped before any epoch; lists written (252/89/90)
  and both queues relaunched clean at 23:13 UTC (pod clock). For later: run `write_split_lists`
  in setup. (2) `pkill -f queue_phaseD2.sh` inside the SSH command matched the SSH command line
  itself and killed the session; processes are now stopped by PID from a script file.
- Queues: `bash scripts/cloud/queue_phaseD2.sh A` (Prithvi sweep → finals) and `... B`
  (train-time HM/FDA). At start: 13.4 GB of 24 GB GPU memory with Prithvi + U-Net running together.
- **Queue B restarted with 8 DataLoader workers (23:21 UTC).** U-Net + HM ran ~25 s/epoch vs 5.8 s
  without the transform: input-bound with the config's 4 workers (HM 0.11 s/chip, FDA 0.26
  s/chip on CPU). Queue B was stopped by PID at epoch 1 of `s1f11_trhm_unet` seed 0, its outputs and
  log deleted, and restarted from `/workspace/queueB8.sh` (copy in `outputs/phaseD/pod2/`): the same runs
  and settings plus `--data.init_args.num_workers=8` (recorded in each run's `config.yaml`). Queue A untouched.
- **Queue A done (01:54 UTC).** Sweep, max `val/IoU_Flood` (seed 0, 100 epochs): 3e-5 0.8247,
  1e-4 0.8257, 3e-4 0.8170 → LR 1e-4 (interior: no edge run); finals seeds 0–2 at 1e-4.
- **Watcher failure.** The local watcher never worked: in zsh, `$S` holding the ssh command was
  not word-split, so every poll failed ("no such file or directory: ssh -n ...") and it ran
  to its 540-min limit without reporting. Pod checked by hand at 08:20 UTC; replaced by a script-file watcher.
- **Budget ceiling raised; Prithvi HM started in parallel (08:22 UTC).** At 08:20, ≈ 9.2 h × $0.89
  ≈ $8.2 spent vs the pre-registered $9 ceiling, with TerraMind + FDA seed 1 at epoch 101 (FDA is
  CPU-bound: ~1¾ h per TerraMind seed, GPU mostly idle) and seed 2 and Prithvi HM still to run.
  The $9 was a conservative guard set by us; the user had asked to "run all you can" with the
  ≈ $16.4 balance, so the remaining runs are completed (projected total ≈ $11). To save wall time,
  the outer loop of queue B was stopped by PID (its running `run_queue.sh` for TerraMind FDA
  continues) and `/workspace/queueBp.sh` (copy in `outputs/phaseD/pod2/`) started the Prithvi HM runs
  now, on the idle GPU, with the same settings as queue B except `num_workers` left at the
  config's 4 (HM on 6 bands is cheap; the CPUs are busy with FDA). No result had been looked at.
- **Checkpoints.** The three sweep checkpoints stay on the pod (selection uses metrics only). The
  Prithvi final checkpoints are stripped of optimizer/scheduler state (`best-*.ckpt` 3.7 GB →
  1.24 GB; every `state_dict` tensor checked equal before replacing) to fit the Mac's free disk.
- **Done.** Queue B: Prithvi HM finished 09:57 UTC, TerraMind FDA 10:38 UTC; all 21 runs exit 0 (3 sweep + 3 Prithvi finals + 9 trHM + 6 trFDA; the trHM U-Net attempt stopped at epoch 1 before the 8-worker restart is not counted)
  (`outputs/<run>/queue.txt`). Copied with `scripts/cloud/fetch_phaseD2.sh` (verified: 186 files
  match), pod deleted 2026-10-16 ≈ 10:45 UTC (`list-pods` empty). Billing (pod-billing read after
  deletion): $9.68 = GPU $9.51 + disk $0.16. Session 1 (`otv36sv0k42lyh`) billing read $6.19 (2026-10-16); the earlier balance drop implied ≈ $6.98, not reconciled.
- Run folders (best `val/IoU_Flood` @ best epoch / last epoch, seeds 0/1/2):
  `outputs/s1f11_prithvi_lr{3e-5,1e-4,3e-4}` (seed 0, 100-epoch cap; checkpoints left on the pod):
  0.8247@74/94, 0.8257@74/94, 0.8170@64/84;
  `outputs/s1f11_src_prithvi` (LR 1e-4): 0.8330@74/94, 0.8263@42/62, 0.8354@111/131;
  `outputs/s1f11_trhm_unet`: 0.8194@42, 0.8214@107, 0.8129@53; `s1f11_trhm_terramind_v1_base`:
  0.8316@57, 0.8324@88, 0.8292@62; `s1f11_trhm_prithvi_eo_v2_300`: 0.8306@53, 0.8307@79, 0.8343@95;
  `s1f11_trfda_unet`: 0.7270@34, 0.7158@41, 0.7269@57; `s1f11_trfda_terramind_v1_base`: 0.7642@87,
  0.7762@152, 0.7638@71 (train-time rows: on transformed `valid`). Queue logs and scripts in
  `outputs/phaseD/pod2/`.

## 2026-10-16 — Pod session 2 evaluation on `peru-dev` (Mac, no training)

Commits `3eb2092` (scripts) and `7e872ff` (table regimes); MPS fp32.
- Dev logits: `bash scripts/phaseD2_dev_logits.sh` → `outputs/logits_dev/{s1f11_src/prithvi_eo_v2_300,
  trhm/*, trfda/*}` (174 files per run; logs `outputs/logits_dev/log_<regime>_<model>_seed<s>.txt`;
  console output `outputs/phaseD/pod2/dev_logits_run{1,2}.txt`).
- Prithvi local regimes (`outputs/phaseD/pod2/prithvi_local_regimes.txt`):
  `phaseD_valid_logits.py prithvi_eo_v2_300` → `outputs/logits_valid/s1f11_src/prithvi_eo_v2_300`
  (pooled IoU = logged best: 0.8330 / 0.8263 / 0.8354); `adabn.py prithvi_eo_v2_300` (9 decoder BN
  layers, 753 pool images, ≈ 175 s each) → `logits_dev/adabn/prithvi_eo_v2_300`;
  `input_alignment_dev.py prithvi_eo_v2_300` → `logits_dev/{hm,fda}/prithvi_eo_v2_300`. Run records
  say `git_dirty: true`: the only uncommitted change was `scripts/phaseD_dev_table.py` (not used by them).
- `scripts/phaseD_dev_table.py` → `outputs/phaseD/dev_table.md`, `dev_table_runs.csv`. Dev water IoU:
  Prithvi source 0.8691 / 0.8699 / 0.8712, AdaBN 0.8744 / 0.8566 / 0.8709, HM 0.8088 / 0.8295 / 0.8174,
  FDA ≈ 0.008; trHM U-Net 0.9148 / 0.9098 / 0.9108, TerraMind 0.8170 / 0.8415 / 0.8736, Prithvi
  0.8687 / 0.8610 / 0.8493; trFDA U-Net 0.7251 / 0.5009 / 0.6193, TerraMind 0.8353 / 0.8373 / 0.8368.
  Table IoU equals the TerraTorch-logged dev IoU for the 18 `terratorch validate` runs (max |diff| 2.7e-8, compared by a one-off check). Paired deltas:
  `phaseD_diagnostics.py` → `outputs/phaseD/paired_deltas.csv`. Results and interpretation:
  METHODS_NOTES 2026-10-16.

## 2026-10-15 — Phase-D analysis of the best label-free methods (tasks 5.2, 5.3; Mac, no training)

`uv run python scripts/phaseD_valid_logits.py` (Sen1Floods11 `valid` logits of the 6 phase-D
source models → `outputs/logits_valid/s1f11_src/`; pooled valid IoU equals each run's logged best
`val/IoU_Flood`: U-Net 0.8330/0.8300/0.8315, TerraMind 0.8333/0.8359/0.8355), then
`uv run python scripts/phaseD_analysis.py` (log `outputs/phaseD/analysis_run.log`) →
`outputs/phaseD/analysis/`. Commit: see this entry's commit. Results: METHODS_NOTES 2026-10-15
"Where the best label-free methods still fail".

## 2026-10-16 — Freeze (phase-D 6.1, plan 7.1/7.2) and pre-test check on `peru-dev`

`uv run python scripts/build_frozen.py` → `configs/frozen.yaml` (14 groups, 42 checkpoints with
sha256 and training commits; artifacts: pool manifest, test-time HM map, temperatures, label-QA
table). Decision: METHODS_NOTES 2026-10-16 "Phase-D freeze". Check, Mac MPS fp32, uncommitted
tree on `c3eb94b`: `uv run python scripts/evaluate_frozen.py peru-dev` (log
`outputs/frozen_check_dev.log`; 33 runs) then `uv run python scripts/score_frozen.py peru-dev
--logits_root outputs/frozen_check/logits_dev --compare` → `outputs/phaseD/test/peru-dev_check*`
(`_compare.csv`: 31/33 runs bit-identical (first written as 28/30, a miscount, corrected 2026-10-16) to `outputs/logits_dev`; AdaBN U-Net seeds 0 and 2
differ, IoU +0.0004 / +0.0069, cause not identified, see METHODS_NOTES). Check logits deleted
afterwards (5.6 GB; regenerable with the same command). Freeze commit: see this entry's commit.

## 2026-10-16 — Disk cleanup (authors' request)

Deleted `outputs/phaseD/upload/` (1.4 GB; slim upload copies of the phase-D source checkpoints,
regenerable with `scripts/cloud/stage_phaseD.py`; the originals are kept) and the arrays in
`outputs/preds_dev/{peru,s1f11,s1f11_ft}/` (float16 probabilities superseded by the float32 logits
on 2026-10-14; the `log_*.txt` files are kept). Consequence: `scripts/float16_diagnostic.py` can no
longer be rerun; its result stays as recorded in METHODS_NOTES 2026-10-14.

## 2026-10-16 — One-time test evaluation, phase-D pass (task 6.2)

`uv run python scripts/evaluate_frozen.py peru-test` then `peru-2017-test`, commit `f1f61d6`
(clean, frozen), Mac MPS fp32; 33 runs each (11 groups × 3 seeds) → `outputs/logits_test/`,
`outputs/logits_2017/` (float32, 172 / 204 files per run, run.json each); logs
`outputs/phaseD/test/eval_{peru-test,peru-2017-test}.log`. Scoring:
`uv run python scripts/score_frozen.py peru-test` / `peru-2017-test` →
`outputs/phaseD/test/<split>{.md,_groups.csv,_runs.csv,_chip_counts.csv}` (rescored once after the
gap-closed fix, same logits); `uv run python scripts/bootstrap_frozen.py` →
`outputs/phaseD/test/bootstrap_{groups,diffs}.csv`. Results: METHODS_NOTES 2026-10-16 "One-time
test evaluation". Commit: see this entry's commit.

## 2026-10-16 — Feature engineering pixel classifier (course progress, week 5; branch `avance-sem5-feature-engineering`)

`uv run python scripts/feature_engineering.py` (Mac CPU, ~8 min; HistGradientBoosting, 2
training sets × 4 feature sets × 3 seeds + 2 MNDWI thresholds; peru-dev only, 1/4 of the pixels;
no test split read) → `outputs/feature_engineering/{results_runs,results,auroc,importance}.csv`,
`summary.md`, `figs/`, log `run.log`. Notebook: `uv run python notebooks/build_feature_engineering_nb.py`
→ `notebooks/feature_engineering.ipynb` (executed). Results: METHODS_NOTES 2026-10-16 "Feature
engineering for a pixel classifier". Commit: see this entry's commit (script first committed in
the previous commit on the branch, unchanged since).

## 2026-10-16 — Test calibration of the frozen phase-D rows

`uv run python scripts/calibration_frozen.py`, commit `f2ad639` (method fixed in METHODS_NOTES
before running). Reads the logits of the one-time pass, the frozen `valid` temperatures (sha256
checked) and `outputs/logits_dev` for the dev-label reference. Output:
`outputs/phaseD/test/calibration{.md,.csv,_runs.csv,_temperatures_dev.json}`, log
`calibration.log`. Results: METHODS_NOTES 2026-10-16 "Test calibration … results".

## 2026-10-16 — Section-7 pass (one-time test evaluation of the deferred frozen rows)

- `uv run python scripts/evaluate_frozen.py peru-test --pass section7` (commit `d42c861`) → 9 runs
  `s1f11_ft` × 3 models, `outputs/logits_test/s1f11_ft/`.
- Then `peru-2017-test --pass section7` (`78844bb`) → `outputs/logits_2017/s1f11_ft/`.
- Then `test` (`78844bb`) → 9 runs `s1f11_src` × 3 models on Sen1Floods11 `test` (90 chips),
  `outputs/logits_s1f11_test/`.
- Mac MPS fp32; all `git_dirty: false`; logs `outputs/phaseD/test/eval_section7_*.log`,
  `eval_s1f11_test.log`.
- Scoring: `scripts/score_frozen.py {peru-test,peru-2017-test,test}`. The earlier rows were
  reproduced exactly.
- Bootstrap: `scripts/bootstrap_frozen.py` (extended to `test` and the `s1f11_ft` diffs; earlier
  CIs reproduced exactly).
- Results: METHODS_NOTES 2026-10-16 "Section-7 pass: results", `docs/published_comparison.md`.

Commit: see this entry's commit.

## 2026-10-16 — EDA notebook (course progress, week 4)

`uv run python notebooks/build_eda_nb.py` → `notebooks/eda.ipynb` (executed). Reads the
manifests, train/dev and Sen1Floods11 train/valid labels, 60 `peru-train` images, and
`outputs/{band_stats,label_qa}`. No test labels are read. Results: METHODS_NOTES 2026-10-16 "EDA
notebook". Commit: see this entry's commit.

## 2026-10-18 — System development runs (full-tile pipeline; dev benchmark, not the HE3 measurement)

- `uv run python -m floodseg.system.pipeline 17MNP 2023-03-22 --keep-archive`, first version
  (overlapping 512 px windows, 64 px tent blending). Product
  `S2B_MSIL1C_20230322T153619_N0510_R068_T17MNP_20240829T023421.SAFE` (771 MB). Stage times (s):
  auth 1.4, catalog 0.8, download 303.9, read 15.8, mask 2.0, inference 39.6, write 7.9; total
  371.6 s. Log `outputs/system/spike_17MNP.log`.
- `uv run python scripts/system_rf3_check.py 17MNP 2023-03-22` on that output: 49 `peru-test`
  chips, MAD 0.0075, IoU 0.934 → RF3 fails (IoU < 0.95).
- Diagnostics (scratch scripts, not kept): tile input = chip input, bit-identical in all 13 bands
  for the 8 chips checked; disagreement concentrated in the outer 48 px of the chips (IoU 0.887
  vs 0.958 inside); on 73 `peru-dev` chips of the tile, IoU against labels 0.9532 (tile windows)
  vs 0.9523 (chip windows, `outputs/viewer/chips`).
- Second version, chip-aligned non-overlapping windows (archive reused, no download): read 12.3,
  mask 2.4, inference 31.9, write 7.8; total 56.7 s. RF3 check: MAD 1.8e-5, IoU 0.99994, pass.
  Outputs `outputs/system/scenes/17MNP_2023-03-22/`, check `outputs/system_eval/rf/rf3_17MNP_2023-03-22.json`.
- Mac M4 Max, MPS; commit: uncommitted working tree (`git_commit` in `meta.json` ends in
  `-dirty`). These runs only check the pipeline; the timed HE3 runs follow the protocol at a tagged
  commit.

## 2026-10-18 — System: RF5 chip check, trHM comparison run, pre-event and 1 Apr scenes

- `uv run python scripts/system_rf5_check.py` → `outputs/system_eval/rf/rf5_chips.json`: the
  system's counting code on all 172 `peru-test` chips (frozen `peru/unet` logits, chip labels,
  per-seed pooled, mean over seeds) gives IoU 0.828048, precision 0.966298, recall 0.852683 —
  identical to `outputs/phaseD/test/peru-test_groups.csv` (`full`). RF5 chip test: pass.
- Through the app/API (server at the working tree of this day, uncommitted at run time):
  17MNP 2023-04-01 (163 s; download 101.8 s), pre-event selection + 17MNP 2023-01-26 (197.5 s, of
  which ranking 54.5 s), 17MNP 2023-03-22 re-run with the comparison model (timed path 428.8 s,
  download 361.2 s; trHM after the timer 41.1 s). Server logs `outputs/system/server.log`,
  `outputs/system/jobs.jsonl`; scene metadata `outputs/system/scenes/*/meta.json`.
- Development runs, not the HE3 measurement. The measurement script is `scripts/system_timing.py`
  (refuses to run on an untagged or dirty tree).

## 2026-10-20 — System: 2017 scenes, EMS reference, RF1 and RF5 (2017) checks

- `uv run python -m floodseg.system.pipeline <tile> 2017-04-07 --keep-archive` (archive kept only
  to build the EMS reference, deleted afterwards):
  17MNP `S2A_MSIL1C_20170407T153621_N0500_R068_T17MNP_20230907T220406.SAFE`: download 319.1 s,
  read 12.6, mask 3.0, inference 30.2, write 6.9; total 374.2 s.
  17MNQ `S2A_MSIL1C_20170407T153621_N0500_R068_T17MNQ_20230907T220406.SAFE`: download 207.5 s,
  read 8.3, mask 2.2, inference 23.0, write 7.0; total 251.2 s (31.0 M no-data pixels: orbit edge).
  Outputs `outputs/system/scenes/17MN{P,Q}_2017-04-07/` (`git_commit` ab04bc8-dirty).
- `uv run python scripts/system_rf5_check.py` → `outputs/system_eval/rf/rf5_chips.json`: peru-test
  (172 chips) unchanged; peru-2017-test `no_2023_train_overlap` (101 chips): IoU 0.878004,
  precision 0.999948, recall 0.878044, identical to `outputs/phaseD/test/peru-2017-test_groups.csv`.
  Pass for both.
- `uv run python scripts/system_ref2017_check.py 17MNP_2017-04-07 17MNQ_2017-04-07` →
  `outputs/system_eval/rf/rf5_ref2017.json`: scene reference vs chip labels on 159 / 41 chips,
  agreement 1.0 on 32 304 181 / 8 435 547 pixels scored by both. Scene metrics (ensemble mean,
  p > 0.5) on the 17MNP no-overlap test chips: IoU 0.881, precision 0.9996, recall 0.881.
- RF1: in the app (Nuevo análisis, Yaku 2023, 17MNP, Shift-drag rectangle, 2023-03-22) job
  `258b4948ad1e` logged `tile=17MNP date=2023-03-22 bounds=[-80.778, -6.161, -80.266, -5.652]`
  (served from cache); rectangle inside the 17MNP footprint → `outputs/system_eval/rf/rf1.json`, pass.

## 2026-10-21 — System: 5 more 17MNP dates (2023) and the 3D view photo timeline

- `uv run python -m floodseg.system.pipeline 17MNP <date>` (commit be562e2, clean for these files):
  2023-03-15 (R111, 57.3 s), 2023-03-25 (R111, 128.4 s), 2023-03-27 (R068, 143.3 s),
  2023-03-30 (R111, 54.1 s), 2023-04-09 (R111, 73.2 s). The R111 orbit covers only ~30 % of the 3D
  zone (swath edge). Outputs `outputs/system/scenes/17MNP_<date>/`.
- `uv run python scripts/system/terrain_export.py` → `app/public/terrain/piura/` (meta.json with zone
  statistics, water_<date>.png, weather.json). Zone statistics per date (km², zone of 50 × 50 km):
  2023-03-22 flooded 384.2 (observed 93.8 %), 2023-03-27 flooded 364.8 (86.4 %), 2023-04-01 flooded
  374.4 (93.6 %); partial dates (≥ 69 % without result) not comparable. Spread on pixels valid at
  both comparable dates and at the pre-event date (~82 % of the zone): 22 → 27 Mar +17.6 / −32.0 km²,
  net −2.9 km²/day; 27 Mar → 1 Apr +33.7 / −25.5 km², net +1.6 km²/day. Reference in the zone: UNOSAT
  22 Mar IoU 0.960, 1 Apr 0.963; EMS 2017-04-07 IoU 0.914 (zone mostly 2023 training locations).
- `uv run python scripts/system/terrain_frames.py` → 77 acquisitions of 17MNP (Jan–May 2017: 17;
  Jan–May 2023: 60), 2048 px frames and composites; 18 clear (CLP > 0.8 share ≤ 0.2, valid ≥ 0.9).
  Process API ~21 PU per frame. Raw responses cached in `data/system/frames_cache` (1.0 GB).
- Weather: ERA5 daily precipitation at (−5.79, −80.64) and GloFAS v4 discharge at (−5.175, −80.675)
  via Open-Meteo, retrieved 2026-10-21. GloFAS 2017 peak 2 569 m³/s vs INDECI 3 800 m³/s (27 Mar 2017,
  Compendio 2017 p. 28): the model is low; shown as a model, not a measurement.


## 2026-10-23 — Data rebuilt on a second machine; Peru v1 verified

On a fresh clone without `data/`:
- `scripts/download_sen1floods11.py`: 1,338 files, 1,022 MB. `scripts/verify_sen1floods11.py`:
  train 252 / valid 89 / test 90 chips, all ok.
- UNOSAT shapefiles from HDX (`FL0230321PER_SHP.zip`, `EQ20230321PER_SHP.zip`) into
  `data/unosat2023/raw/`.
- EMSR199 vectors for the 5 AOIs from the Copernicus EMS S3 bucket
  (`cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/EMSR199/<product>_vector.zip`;
  the old `emergency.copernicus.eu` paths return 404) into `data/emsr199/raw/<product>/`.
- `scripts/build_peru_unosat.py`: CDSE credentials in `.env`. A 502 from the Process API stopped
  the build at location 411 of 668; it was resumed from `manifest.csv`.
- `scripts/split_peru_unosat.py`.
- `scripts/build_peru_emsr2017.py`: one 502, then a full re-run.

Check: `scripts/freeze_peru.py --check` reports that all 2,990 chip files match their manifests,
and the manifests and split lists match `docs/peru_v1_checksums.txt`, so the rebuild is
bit-identical to Peru v1. No training.

## 2026-10-23 — Baseline-and-variants notebook (course progress, week 6; no new runs)

*Revised the same day (data A/B as the main experiment): see the entry below.*

`uv run python notebooks/build_baseline_nb.py` → `notebooks/baseline_variantes.ipynb` (executed),
figures and tables in `docs/figs/sprint6/`. Reads only `notebooks/results/sprint6_results.csv`
(values transcribed from the entries of 2026-10-13/14 and 2026-10-14 above and from
`docs/phaseD_dev.md` / `docs/phaseD_test.md`); no training, no evaluation, no file under `data/`.
Results: METHODS_NOTES 2026-10-23 "Baseline-and-variants notebook". Commit: see this entry's commit.

## 2026-10-23 — Week-6 notebook revised: data A/B experiment (course progress, week 6; no new runs)

`uv run python notebooks/build_baseline_nb.py` → `notebooks/baseline_variantes.ipynb` (executed).
Figures and tables in `docs/figs/sprint6/`: `fig_ab_datos`, `fig_anexo_modelos`, `tabla_ab*.csv`,
`tabla_anexo_modelos.csv`. The old figures and tables were removed.
- The three rows are existing runs: `outputs/s1f11_src_unet` (commit `8a8fee4`), and
  `outputs/s1f11_trhm_unet` and `outputs/s1f11_trfda_unet` (commit `e8001a4`). Their values were
  transcribed into `notebooks/results/sprint6_results.csv`.
- No training, no evaluation, and no file under `data/` read.

Results: METHODS_NOTES 2026-10-23 "Week-6 revision". Commit: see this entry's commit.

## 2026-10-28 — Storage: unfrozen checkpoints moved to S3

To free disk, 400 files (44.47 GB) were moved to a private S3 bucket (name in `.env` as
`ARCHIVE_BUCKET`; us-east-1, storage class GLACIER_IR, same relative paths as keys). List:
`docs/s3_archive_manifest.txt`. Every file was checked in S3 by byte size before the local copy was
deleted. Moved:
- `.ckpt` files of runs not in `configs/frozen.yaml` (`runs/`, `runs_peru/`, `s1f11_lr*`,
  `s1f11_src_terramind`, `s1f11_trhm_prithvi_eo_v2_300`, `s1f11_trfda_unet`, `runs_cloud_tm200`,
  `s1f11_src_unet_repeat`); their metrics, logs and configs stay local.
- Self-training checkpoints `outputs/phaseD/self_train/**/*.pt` (dev only; none frozen).
- `outputs/preds_valid/` (superseded) and `data/system/frames_cache/` (raw Process API responses).
The 36 frozen checkpoints and all logits stay local. Run directories above that cite a checkpoint now
need `aws s3 cp s3://$ARCHIVE_BUCKET/<path> <path>` before re-use.

## 2026-10-30 — Variable importance on peru-dev (course deliverable, week 7)

`uv run python scripts/variable_importance_dev.py` (commit `eb0583e` + uncommitted script), peru-dev
only. Band permutation importance (chip-swap permutation, 2 permutations, seed 0) of the frozen
`peru/unet`: base IoU 0.9397 (matches dev table 0.93966). Drops: B11 0.8815, B8A 0.3676, B05 0.3342;
groups SWIR 0.8795, red edge 0.3702, NIR 0.2264, visible 0.1029, atmospheric 0.0141. Run stopped
after the U-Net for time; TerraMind and Prithvi pending. Results rebuilt from the run log
(`outputs/variable_importance/run.log`) into `importance.csv`. Notebook
`entregables/matriz_consistencia/importancia_variables.ipynb` (builder
`notebooks/build_importancia_variables_nb.py`) adds a two-factor variance decomposition of the
phase-D dev runs (`outputs/phaseD/dev_table_runs.csv`): architecture × training scheme η² 0.177 /
0.526 / interaction 0.169 / seeds 0.128; architecture × adaptation (U-Net, TerraMind) method 0.923
with test-time FDA, interaction 0.496 without it.

## 2026-11-03 — Hyperparameter optimization notebook (course deliverable; branch `avance-sem8-hiperparametros`)

No new runs. `uv run python notebooks/build_hiperparametros_nb.py` →
`notebooks/optimizacion_hiperparametros.ipynb` (executed). Reads `outputs/s1f11_lr*`,
`outputs/s1f11_prithvi_lr*`, `outputs/s1f11_src_*`, `outputs/runs_cloud`, `outputs/runs_cloud_tm200`,
`outputs/runs/<model>/lightning_logs/version_1`, `outputs/phaseD/dev_table_runs.csv`,
`outputs/phaseD/oracle_selection.csv` and `outputs/analysis_dev/index_baseline.csv`; no test split.
Sweep values recomputed from `metrics.csv` match the 2026-10-14/15 and 2026-10-15/16 entries.
Write-up: METHODS_NOTES 2026-11-03.

## 2026-11-13/16 — Data rebuilt on a third machine (M1 Pro, macOS 13.6); Peru v1 verified

Fresh clone at commit `d70c271`, no `data/` or `outputs/`. `uv sync --frozen` fails here (torch 2.14.0
has no macOS 13 wheel), so the data scripts ran in a throwaway environment without the project lock:
`uv run --no-project --no-build --python 3.12 --with "requests,numpy,pandas,scipy,shapely,rasterio,geopandas,pyproj"`
(resolved rasterio 1.4.1, geopandas 1.1.4, pyproj 3.6.1, numpy 2.5.4). The `.env` key is
`CDSE_CLIENT`; the scripts read `CDSE_CLIENT_ID`, passed as an environment variable.
- `scripts/download_sen1floods11.py`: 1,338 files, 1,022 MB. `scripts/verify_sen1floods11.py`:
  train 252 / valid 89 / test 90, all ok.
- UNOSAT `FL0230321PER_SHP.zip` from HDX (resource of dataset `69d4820c-…`) into
  `data/unosat2023/raw/0401/`. EMSR199 vectors for Salinas, Parachique and Piura from the CEMS S3
  bucket (same URLs as the 2026-10-23 entry) into `data/emsr199/raw/<product>/`.
- `scripts/build_peru_unosat.py`: stopped at location 425 of 668 (847 chips) when the session ended;
  the 847 rows were checked (12 fields each, file SHA-256 equal to the manifest) and the build resumed
  from `manifest.csv`. 1,291 chips (668 + 623), no Process API error.
- `scripts/split_peru_unosat.py`: train 753 / dev 174 / test 172 / buffer 192 chips.
- `scripts/build_peru_emsr2017.py`: 204 chips.

Check: `scripts/freeze_peru.py --check` → "ok: 2990 chip files match their manifests; manifests and
splits match the v1 record". The rebuild is bit-identical to Peru v1 despite the older geo library
versions. No training.

## 2026-12-04/05 — M1: Optuna search on Peru data, U-Net (RunPod; branch `avance-sem12-busqueda-bayesiana`)

Pod `m70uqiq5fjbxeu` (RTX 4090, Secure Cloud US-NC-1, 0.89 USD/h, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), created 2026-12-04 23:12 UTC, terminated
2026-12-05 05:17 UTC. Queue: `MODELS=unet WORKERS=2 TOP=1 N_unet=20 SEARCH_MINUTES=175
scripts/cloud/run_m1.sh`, 23:56–02:26 UTC. Commits: `1c0d01f` (M0, first search worker,
confirmation) and `b079045` (second search worker from 01:19 UTC, own sampler seed). Train
`peru-train`, select `peru-dev`; no test split read. Method and decision: METHODS_NOTES 2026-12-04
and 2026-12-05. Write-up: `docs/m1_busqueda_bayesiana.md`.

Results in `outputs/m1/` (193 files verified against the pod by size and path): `runs.jsonl`,
`optuna_unet.db`, `report/trials_unet.csv`, `report/historia_busqueda.png`, `logs/`, and
`unet/lightning_logs/<run>/` (config, `metrics.csv`, provenance). **Checkpoints were not copied**
(9 files, 2.6 GB; the transfer ran at about 0.4 MB/s and the balance did not cover it).

Dev water IoU (best epoch), all from `outputs/m1/runs.jsonl`:

| Run | lr | weight decay | batch | seed | IoU | epochs |
|---|---|---|---|---|---|---|
| `m0_seed0` (current configuration) | 1.00e-4 | 0.0500 | 8 | 0 | 0.9382 | 59 |
| `trial00` | 1.25e-4 | 0.0591 | 4 | 0 | 0.9410 | 71 |
| `trial01` (same as trial 0) | 1.25e-4 | 0.0591 | 4 | 0 | 0.9378 | 95 |
| `trial02` | 1.96e-4 | 0.0121 | 8 | 0 | 0.9367 | 82 |
| `trial03` | 3.83e-4 | 0.0204 | 8 | 0 | 0.9354 | 100 |
| `trial04` (same as trial 2) | 1.96e-4 | 0.0121 | 8 | 0 | 0.9414 | 100 |
| `trial19` | 1.85e-4 | 0.0091 | 4 | 0 | 0.9410 | 68 |
| `top1_trial04_seed1` | 1.96e-4 | 0.0121 | 8 | 1 | 0.9383 | 58 |
| `top1_trial04_seed2` | 1.96e-4 | 0.0121 | 8 | 2 | 0.9388 | 100 |

Trials 5 and 7–18 (13 trials) were pruned after 11–22 epochs (`report/trials_unet.csv`). Trial 6
never trained: its worker was stopped 2 s after proposing it, and it stays `RUNNING` in the
database. Best configuration, 3 seeds: 0.9395 ± 0.0017, against the baseline 0.9415 ± 0.0019.
**Not adopted; the current U-Net hyperparameters stay.** TerraMind was not searched.

Cost: 5.41 USD (balance 5.89 → 0.48). The queue ended at 02:26 UTC and the pod stayed idle until
05:17 UTC (about 2.5 USD) because the local command that watched for the end of the queue failed.
`list-pods` after termination: no pods.

## 2026-12-11 — Sprint 13 preparation: index statistics and slice pipeline check (no training)

Branch `avance-sem13-ablacion-slicing` (from `310fb11`), M1 Pro clone, no-project uv environment
(numpy, pandas, scipy, rasterio, albumentations 2.0.8). OpenSpec change `sprint13-ablation-slicing`.
- `scripts/index_stats.py` → `configs/stats/peru_train_indices.json`: MNDWI mean −0.078472, std
  0.203817; NDWI mean −0.1591, std 0.184052. Over the 753 `peru-train` chips, all pixels
  (197,394,432), raw DN. No other split read.
- `scripts/slice_counts.py` on synthetic logits (+10 on label water, −10 elsewhere) for the 174
  `peru-dev` chips: count IoU 1.0000. The slice pixel counts reproduce the October failure
  analysis (`docs/failure_analysis_dev.md`):
  - water per NDWI band: 36,034 / 85,409 / 171,942 / 893,962 / 3,700,291 px;
  - low-contrast water: 257,351 px;
  - edge band: 2.9 % of labelled pixels.
- `scripts/slice_report.py` on synthetic groups (2 % random flips vs 2 %, and 2 % vs 4 %):
  - equal noise: Δ IoU +0.0000 [−0.0002, +0.0003];
  - more noise: Δ −0.1101 [−0.1310, −0.0949].

  Synthetic files stayed in a scratch directory; nothing under `outputs/`.
- Tests: `tests/test_slices.py`, `tests/test_transforms.py`, `tests/test_metrics.py`, 10 passed.
  `tests/test_hires.py` needs torch and runs on the pod.

## 2026-12-11/16 — Sprint 13 (M4, M2): RunPod sessions (OpenSpec change `sprint13-ablation-slicing`)

Branch `avance-sem13-ablacion-slicing`. All runs: train `peru-train`, select `peru-dev`, 3 seeds; no
test split read. Queue `scripts/cloud/run_sprint13.sh`; each run does fit → `validate` of the best
checkpoint with `SaveValPredictions` (dev logits) → `scripts/slice_counts.py`, which checks that
the count-based water IoU equals the logged best `val/IoU_Flood` to 4 decimals. Infrastructure
problems and fixes: METHODS_NOTES 2026-12-12.

Pods (all RTX 4090, Secure Cloud, 0.89 USD/h, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`):

| Pod | Data centre | Use | Outcome |
|---|---|---|---|
| `fwi5wcjmn8ymwj` | US-IL-1 | smoke runs; first queue | CPUs at ≈ 693 MHz (10M-step Python loop 6.2 s), ≈ 2 min per U-Net epoch; all runs discarded (kept on its volume as `sprint13_lento_descartado`, not used); stopped 2026-12-12 06:57 UTC |
| `2hlsi10opwelsr` | EUR-IS-2 | queue from 2026-12-12 03:37 UTC (commit `5fbf1b0`) | 8 runs finished (table below); the 40 GB volume filled with stale checkpoints at ≈ 06:28 UTC, so later work stayed on the container disk and was lost when the pod stopped (09:21 UTC) |
| `76k8yu9y0g2ctt` | EUR-IS-2 | RunPod migration of `2hlsi10opwelsr` | stopped by RunPod after migrating; no free GPU to start it; not used |
| `ev1x333elgpfdk` | US-NC-1 | remaining 10 runs, 2026-12-16 04:27–10:06 UTC (commit `fee5bfb`) | all 10 finished; self-stopped 10:51 UTC; results copied to the Mac 2026-12-17 (182 files, sizes checked) and the pod stopped |

Runs finished on `2hlsi10opwelsr` (commit `5fbf1b0`; best dev water IoU, count check passed for each):

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `unet_indices` (M4) | 0.9368 | 0.9404 | 0.9375 |
| `ref_unet` | 0.9397 | 0.9386 | (resumed on `ev1x333elgpfdk` from epoch 32) |
| `terramind_hires` (M2) | 0.9461 | 0.9445 | (on `ev1x333elgpfdk`) |
| `ref_terramind_v1_base` | 0.9281 | (on `ev1x333elgpfdk`) | (on `ev1x333elgpfdk`) |

Source: `outputs/sprint13/queue.txt`, `outputs/sprint13/counts/*.csv`, `outputs/sprint13/logs/`
(copied from the volume of `2hlsi10opwelsr`; logits and checkpoints of these runs stay on that
volume). The ref_unet seed-2 run resumed from its last checkpoint on the volume (epoch 32), on a
different machine; this is noted for that run.

Runs finished on `ev1x333elgpfdk` (commit `fee5bfb`; count check passed for each):

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `ref_unet` | | | 0.9385 (resumed) |
| `terramind_hires` | | | 0.9472 |
| `ref_terramind_v1_base` | | 0.9288 | 0.9293 |
| `prithvi_hires` | 0.9384 | 0.9396 | 0.9386 |
| `ref_prithvi_eo_v2_300` | 0.9196 | 0.9250 | 0.9208 |

Results and decisions: METHODS_NOTES 2026-12-16 (M4, not adopted) and 2026-12-17 (M2, adopted
for TerraMind and Prithvi). Reports: `outputs/sprint13/report/`; copies in `docs/figs/sprint13/`.
Logits and checkpoints stay on the pod volumes: `2hlsi10opwelsr` for the first 8 runs,
`ev1x333elgpfdk` for the other 10. The pods are stopped, not terminated.

**Cost.** ≈ 22 USD in all, from the account balance read through the API: 15.00 → 1.91 USD
(2026-12-11 → 12-15), then 51.01 → 41.97 USD (2026-12-16 → 12-17, after a top-up). This includes
storage of stopped pods, the slow pod, and the runs lost when the volume filled.

## 2026-12-22 — Storage: TerraMind and Prithvi checkpoints and most logits moved to S3

To free disk, 32,073 files (79.43 GB) were moved to the same private bucket as on 2026-10-28
(`ARCHIVE_BUCKET` in `.env`; us-east-1, GLACIER_IR, same relative paths as keys). This replaces the
2026-10-28 rule that the 36 frozen checkpoints and all logits stay local. List:
`docs/s3_archive_manifest.txt` (checkpoints per file, logits per directory).

Moved:
- The 24 frozen TerraMind and Prithvi checkpoints (45.82 GB).
- The `.npy` files of `outputs/logits_dev`, `logits_valid`, `logits_s1f11_test`, and `logits_2017`
  except `logits_2017/peru/unet` (32,049 files, 33.61 GB).

Still local: all U-Net checkpoints, `outputs/logits_test`, `outputs/logits_2017/peru/unet` (read by
the system), and every `run.json`, metric, log and config.

Checks before deleting: the 24 checkpoints matched the sha256 in `configs/frozen.yaml`; the S3 ETag of
every file matched the MD5 of the local copy; one checkpoint (`runs_cloud/terramind_v1_base` seed 0)
was downloaded again and matched its sha256.

Scripts that read these files (dev analysis, calibration, 2017 scoring, `evaluate_frozen.py`) need them
restored first, from the repo root:
- one file: `aws s3 cp s3://$ARCHIVE_BUCKET/<path> <path>`
- a directory: `aws s3 sync s3://$ARCHIVE_BUCKET/<dir> <dir>`
