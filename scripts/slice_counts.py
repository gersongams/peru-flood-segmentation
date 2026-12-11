"""Per-chip, per-slice confusion counts of `peru-dev` runs (sprint 13, spec `slice-evaluation`).

Reads each run's water logits saved by floodseg.callbacks.SaveValPredictions
(<dir>/<stem>.npy, 174 dev chips), the labels and the 13-band chips, and writes one CSV per run
with columns run, chip, slice, value, tp, fp, fn, tn (labelled pixels only; prediction =
logit > 0). Slices: floodseg.slices. Only `peru-dev` is read.

    uv run python scripts/slice_counts.py --run unet_indices_seed0=outputs/sprint13/.../logits \
        --expect 0.9401 --out outputs/sprint13/counts
    # October references (M4 Max):
    uv run python scripts/slice_counts.py --out outputs/sprint13/counts \
        --run ref_unet_seed0=outputs/logits_dev/peru/unet/seed0 ...

Prints the water IoU pooled from the counts; with --expect (one value per --run, same order) it
fails if they differ by 5e-5 or more (the 4-decimal check of the spec).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

from floodseg.slices import confusion_by_slice, label_quality, pixel_codes

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "peru" / "unosat2023"


def dev_stems() -> list[str]:
    return [s.strip() for s in (DATA / "splits" / "dev.txt").read_text().splitlines() if s.strip()]


def read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="name=logits_dir (repeatable)")
    ap.add_argument("--expect", type=float, nargs="*", help="logged best val/IoU_Flood per run, same order")
    ap.add_argument("--out", type=Path, required=True, help="directory for <name>.csv")
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.run]
    if args.expect and len(args.expect) != len(runs):
        sys.exit("--expect needs one value per --run")
    stems = dev_stems()
    for name, d in runs:
        missing = [s for s in stems if not (Path(d) / f"{s}.npy").exists()]
        if missing:
            sys.exit(f"{name}: {len(missing)} dev chips without logits in {d}, e.g. {missing[:3]}")
    quality = label_quality()
    rows = {name: [] for name, _ in runs}
    for i, st in enumerate(stems):
        y = read(DATA / "label" / f"{st}.tif")[0]
        codes = pixel_codes(st, y, read(DATA / "s2" / f"{st}.tif"), quality)
        for name, d in runs:
            z = np.load(Path(d) / f"{st}.npy")
            if z.shape != y.shape:
                sys.exit(f"{name} {st}: logits {z.shape} vs label {y.shape}")
            rows[name] += [(name, st, *r) for r in confusion_by_slice(z > 0, y, codes)]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(stems)} chips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    bad = []
    for k, (name, _) in enumerate(runs):
        with (args.out / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "chip", "slice", "value", "tp", "fp", "fn", "tn"])
            w.writerows(rows[name])
        tp, fp, fn = (sum(r[i] for r in rows[name] if r[2] == "all") for i in (4, 5, 6))
        iou = tp / (tp + fp + fn)
        msg = f"{name}: water IoU from counts {iou:.4f}"
        if args.expect:
            msg += f", logged {args.expect[k]:.4f}"
            if abs(iou - args.expect[k]) >= 5e-5:
                bad.append(name)
                msg += "  <-- MISMATCH"
        print(msg, flush=True)
    print(f"wrote {len(runs)} files to {args.out}")
    if bad:
        sys.exit(f"count IoU differs from the logged IoU for {bad}")


if __name__ == "__main__":
    main()
