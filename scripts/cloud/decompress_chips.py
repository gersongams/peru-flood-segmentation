"""Write an uncompressed working copy of the Peru chips on a pod's local disk (sprint 13).

The Peru v1 chips are deflate-compressed GeoTIFFs with one-row strips (512 strips per chip).
Decoding one 13-band chip takes about 250 ms of CPU (still ~110 ms uncompressed, because of the
one-row strips and pixel interleaving), which starves the GPU on pods with a small CPU quota (pod fwi5wcjmn8ymwj, 2026-12-12). This script writes the same arrays, uncompressed, to
<dest>/<same relative path> and checks every chip: the decoded arrays, dtype, CRS and transform
must be identical to the source. Peru v1 itself is not modified.

    python scripts/cloud/decompress_chips.py /root/data/peru /root/data/peru_raw --workers 12
"""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio


def convert(args: tuple[Path, Path]) -> str:
    src, dst = args
    dst.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src) as s:
        a = s.read()
        prof = s.profile.copy()
    for k in ("compress", "predictor", "blockysize", "blockxsize", "tiled", "interleave"):
        prof.pop(k, None)
    # Band-interleaved, one 512 × 512 block per band: each band is one contiguous read. (GDAL ignored
    # a one-strip request, and pixel interleaving forces a per-pixel de-interleave of 13 bands.)
    prof.update(compress=None, interleave="band", tiled=True, blockxsize=a.shape[2], blockysize=a.shape[1])
    with rasterio.open(dst, "w", **prof) as d:
        d.write(a)
    with rasterio.open(src) as s, rasterio.open(dst) as d:
        b = d.read()
        if not (np.array_equal(a, b) and a.dtype == b.dtype and s.crs == d.crs and s.transform == d.transform
                and s.nodata == d.nodata):
            raise RuntimeError(f"mismatch after rewrite: {src}")
    return src.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tifs = sorted(args.src.rglob("*.tif"))
    jobs = [(p, args.dest / p.relative_to(args.src)) for p in tifs]
    with ProcessPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(convert, jobs, chunksize=8), 1):
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    # Everything that is not a GeoTIFF (manifests, split lists, CSVs) is copied as is.
    n_other = 0
    for p in args.src.rglob("*"):
        if p.is_file() and p.suffix != ".tif":
            q = args.dest / p.relative_to(args.src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            n_other += 1
    print(f"ok: {len(jobs)} GeoTIFFs rewritten uncompressed and verified identical; {n_other} other files copied")


if __name__ == "__main__":
    main()
