"""Write `<chip>.npy` next to every GeoTIFF under a directory, for floodseg.cached_data (sprint 13).

Each `.npy` holds the file's raw array (bands, rows, cols) in its own integer dtype. Only files
without a nodata value are cached. Every file is checked: `np.load(npy).astype(float32)` must equal
`rioxarray.open_rasterio(path, masked=True)` (values and dtype, no NaN), which is what TerraTorch's
dataset reads. Run on the pod's local working copy, never on the tracked data.

    python scripts/cloud/build_npy_cache.py /root/data/peru_raw --workers 8
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import rioxarray


def one(path: Path) -> str:
    with rasterio.open(path) as s:
        if s.nodata is not None:
            return "skipped (nodata)"
        a = s.read()
    ref = rioxarray.open_rasterio(path, masked=True).to_numpy()
    got = a.astype(np.float32)
    if ref.dtype != np.float32 or np.isnan(ref).any() or not np.array_equal(ref, got):
        raise RuntimeError(f"cache would differ from the rioxarray path: {path}")
    np.save(path.with_suffix(".npy"), a)
    return "cached"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tifs = sorted(args.root.rglob("*.tif"))
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, tifs, chunksize=8))
    n = sum(r == "cached" for r in res)
    print(f"ok: {n} of {len(tifs)} GeoTIFFs cached and verified equal to the rioxarray path; "
          f"{len(tifs) - n} skipped (nodata)")


if __name__ == "__main__":
    main()
