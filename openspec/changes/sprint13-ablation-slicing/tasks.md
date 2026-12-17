# Tasks

## 1. Branch and pre-registration

- [x] 1.1 Create `avance-sem13-ablacion-slicing` from `origin/avance-sem12-busqueda-bayesiana`. Verify: `git log -1` shows `310fb11` as the base.
- [x] 1.2 METHODS_NOTES entry "Sprint 13: M2 and M4 pre-registration", written before any result. Contents:
  - the adoption rule (design 1);
  - the explanatory slices (design 2);
  - the slice definitions (design 3);
  - the bootstrap (design 5);
  - the variants (design 6–7);
  - the reference source (design 9).

## 2. Slice evaluation (local, no torch)

- [x] 2.1 `src/floodseg/slices.py`: slice definitions (design 3). Verify: a synthetic label/image test gives the expected bins.
- [x] 2.2 `scripts/slice_counts.py` (spec "Slice counts from dev logits"). Verify: it runs on synthetic logits for the 174 dev chips on this machine (a logit = +10 where label water, −10 elsewhere gives IoU 1).
- [x] 2.3 `scripts/slice_report.py` (spec "Reference-vs-variant report"). Verify: two synthetic groups give a Δ CI that contains 0, and a shifted group gives one that excludes 0.

## 3. Variants

- [x] 3.1 `scripts/index_stats.py` → `configs/stats/peru_train_indices.json`. Verify: it reads the 753 train chips only.
- [x] 3.2 `src/floodseg/transforms.py` `AppendWaterIndices`; `configs/variants/unet_indices.yaml`. Verify: the transform appends the right values on a synthetic image.
- [x] 3.3 `src/floodseg/hires.py` `HiResBranchModel`; `configs/variants/{terramind,prithvi}_hires.yaml`. Code and configs written; the inner `model_args` diff against the reference configs is empty. Verify on the pod: `uv run pytest tests/test_hires.py` (needs torch), then the smoke run (task 4.2).
- [x] 3.4 `scripts/cloud/run_sprint13.sh` (design 8).

## 4. Runs (RunPod; authors' OK before creating the pod)

- [x] 4.1 Commit the branch. Create an RTX 4090 pod (from the machine that holds the RunPod key; this clone has none). Then:
  - on the Mac: `REF=avance-sem13-ablacion-slicing scripts/cloud/sync_data.sh <host> <port>`;
  - on the pod: `REF=avance-sem13-ablacion-slicing bash /workspace/setup_pod.sh <commit>`;
  - then `uv run pytest -q tests/test_hires.py tests/test_slices.py tests/test_transforms.py`.
- [x] 4.2 Smoke run: `AUTO_STOP=0 RUN_NAME=sprint13_smoke bash scripts/cloud/run_sprint13.sh "unet_indices:0 terramind_hires:0 prithvi_hires:0" -- --trainer.max_epochs=2`. Verify in `queue.txt`:
  - fit, validate and slice_counts all exit 0;
  - 174 logits per run;
  - "count IoU = logged" in each log;
  - GPU memory of two lanes fits (`nvidia-smi`).
- [x] 4.3 Queue: `setsid nohup bash scripts/cloud/run_sprint13.sh "unet_indices:0 terramind_hires:0 unet_indices:1 terramind_hires:1 unet_indices:2 terramind_hires:2 prithvi_hires:0 prithvi_hires:1 prithvi_hires:2" > /root/run_sprint13.log 2>&1 &`. The pod stops itself 45 min after `ALL_DONE`.
- [x] 4.4 Fetch `outputs/sprint13/`: counts, `queue.txt`, `logs/`, and each run's `metrics.csv`, `config.yaml` and provenance. Skip logits and checkpoints unless time allows. EXPERIMENT_LOG entry with pod, commit and cost.

## 5. Reference counts (M4 Max, or fallback)

- [x] 5.1 (fallback used: same-pod `ref_*` runs; October logits not reachable) On the M4 Max (this branch checked out, `data/peru` present), compute the reference counts:
  ```
  for m in unet terramind_v1_base prithvi_eo_v2_300; do
    uv run python scripts/slice_counts.py --out outputs/sprint13/counts \
      $(for s in 0 1 2; do echo --run ref_${m}_seed$s=outputs/logits_dev/peru/$m/seed$s; done)
  done
  ```
  Copy `outputs/sprint13/counts/ref_*.csv` (about 9 × 0.3 MB) to the analysis machine. Verify: `slice_report.py --check-ref <model>` reports "ok" for global, edge-band and low-contrast IoU. Fallback: `ref_*` runs on the pod.

## 6. Analysis and write-up

- [x] 6.1 `slice_report.py` for M4 (U-Net), M2-TerraMind and M2-Prithvi, plus FM+branch vs U-Net on the edge slices.
- [x] 6.2 `docs/sprint13_ablacion_slicing.md` (Spanish):
  - design;
  - tables;
  - figures;
  - interpretation;
  - adoption decision;
  - errors by slice;
  - limitations;
  - links;
  - week-14 deployment plan.
- [ ] 6.3 METHODS_NOTES results entry; README row; update `docs/NEXT_STEPS.md`.
