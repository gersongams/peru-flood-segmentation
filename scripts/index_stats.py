"""Mean and std of MNDWI and NDWI over `peru-train` (sprint 13, action M4).

Reads only the chips of data/peru/unosat2023/splits/train.txt (guarded by
floodseg.peru.check_train_split), computes the two indices exactly as
floodseg.transforms.water_indices does on the raw DN, over all pixels (as the model sees them),
and writes configs/stats/peru_train_indices.json.

    uv run python scripts/index_stats.py
"""

import json
from pathlib import Path

import numpy as np
import rasterio

from floodseg.peru import check_train_split
from floodseg.transforms import water_indices

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "peru" / "unosat2023"
SPLIT = DATA / "splits" / "train.txt"
OUT = REPO / "configs" / "stats" / "peru_train_indices.json"


def main() -> None:
    check_train_split(SPLIT)
    stems = [s.strip() for s in SPLIT.read_text().splitlines() if s.strip()]
    s1 = np.zeros(2)
    s2 = np.zeros(2)
    n = 0
    for st in stems:
        with rasterio.open(DATA / "s2" / f"{st}.tif") as src:
            img = np.moveaxis(src.read(), 0, -1)
        x = water_indices(img).reshape(-1, 2).astype(np.float64)
        s1 += x.sum(0)
        s2 += (x**2).sum(0)
        n += x.shape[0]
    mean = s1 / n
    std = np.sqrt(s2 / n - mean**2)
    out = {
        "source": f"Peru v1 UNOSAT 2023, peru-train ({len(stems)} chips), all pixels, from raw L1C DN "
                  "(floodseg.transforms.water_indices; scripts/index_stats.py)",
        "pixels": int(n),
        "channels": ["MNDWI", "NDWI"],
        "means": [round(float(v), 6) for v in mean],
        "stds": [round(float(v), 6) for v in std],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
