"""Slices of `peru-dev` for the sprint-13 slice analysis (OpenSpec change `sprint13-ablation-slicing`,
design decision 3).

Every slice is computed from the label and the 13-band L1C chip only (no auxiliary raster), so it
runs on any machine with `data/peru`. Bins follow `scripts/analyze_dev.py` and
`scripts/build_strata.py` so the October failure-analysis numbers can be reproduced:
- NDWI is stored there as int8 of round(100 · NDWI), so band edges are compared on that scale;
- cloud distance is stored as uint8 of clip(distance, 0, 255).

`pixel_codes` returns, for each slice, an integer code per pixel that indexes `SLICES[name]`.
Chip-level slices (date, label quality, water fraction) give one code for the whole chip.
"""

import re
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as cc_label

from floodseg.metrics import edge_distance

REPO = Path(__file__).resolve().parents[2]
DOUBTFUL_MD = REPO / "docs" / "peru_doubtful_chips.md"
PX_HA = 0.01  # one 10 m pixel = 0.01 ha
B_BLUE, B_GREEN, B_NIR, B_SWIR1 = 1, 2, 7, 11  # band order of the 13-band chips (B01…B12)

NDWI5 = ["< -0.1", "-0.1-0", "0-0.1", "0.1-0.3", "> 0.3"]
SLICES: dict[str, list[str]] = {
    "all": ["all"],
    "distance to water edge": ["edge (≤1 px)", "2-3 px", "4-10 px", ">10 px"],
    "tolerant": ["scored (≥1.5 px from edge)", "edge-excluded"],
    "water body size": ["<1 ha", "1-10 ha", "10-100 ha", ">100 ha", "dry"],
    "contrast": ["< -0.1", "low (-0.1 to 0.1)", ">= 0.1"],
    "NDWI (all pixels)": NDWI5,
    "water NDWI": [*NDWI5, "dry"],
    "distance to thick cloud": ["<5 px", "5-20 px", "20-50 px", ">50 px"],
    "date": ["2023-03-22", "2023-04-01"],
    "label quality": ["doubtful", "minor", "ok"],
    "chip water fraction": ["no water", "<10 %", "10-50 %", ">50 %"],
}


def thick_cloud(s2: np.ndarray) -> np.ndarray:
    """Thick-cloud rule of scripts/build_peru_unosat.py (copied to avoid its geo imports; a test
    checks the two agree)."""
    blue, swir = s2[B_BLUE].astype(float), s2[B_SWIR1].astype(float)
    return (blue > 4500) & (swir < 1.15 * blue)


def ndwi100(s2: np.ndarray) -> np.ndarray:
    """McFeeters NDWI × 100, rounded and clipped to int8 as in scripts/build_strata.py."""
    g, n = s2[B_GREEN].astype(float), s2[B_NIR].astype(float)
    return np.clip(np.round(100 * (g - n) / (g + n + 1e-6)), -100, 100).astype(np.int8)


def label_quality(path: Path = DOUBTFUL_MD) -> dict[str, str]:
    """Chip stem → all-blob flag ('doubtful' or 'minor') from the tracked table; absent chips are 'ok'."""
    flags = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\|\s*(\d{4}-\d{2}-\d{2}_E\d+_N\d+)\s*\|\s*\w+\s*\|\s*(doubtful|minor)\s*\|", line)
        if m:
            flags[m.group(1)] = m.group(2)
    return flags


def _code(name: str, value: str, shape) -> np.ndarray:
    return np.full(shape, SLICES[name].index(value), np.int16)


def pixel_codes(stem: str, y: np.ndarray, s2: np.ndarray, quality: dict[str, str]) -> dict[str, np.ndarray]:
    """Per-pixel slice codes for one chip. y: label (−1 ignore, 0 dry, 1 water); s2: (13, H, W) DN."""
    water = y == 1
    shape = y.shape
    d_edge = edge_distance(water)
    comp, _ = cc_label(water)
    size = np.bincount(comp.ravel())[comp] * PX_HA
    nd = ndwi100(s2)
    cloud = thick_cloud(s2)
    cd = distance_transform_edt(~cloud) if cloud.any() else np.full(shape, 255.0)
    cd = np.clip(cd, 0, 255).astype(np.uint8)
    nd5 = np.digitize(nd, [-10, 0, 10, 30])
    labelled = y != -1
    frac = water.sum() / labelled.sum() if labelled.any() else 0.0
    frac_name = "no water" if frac == 0 else "<10 %" if frac < 0.1 else "10-50 %" if frac <= 0.5 else ">50 %"
    return {
        "all": np.zeros(shape, np.int16),
        "distance to water edge": np.digitize(d_edge, [1.5, 3.5, 10.5]).astype(np.int16),
        "tolerant": (d_edge < 1.5).astype(np.int16),
        "water body size": np.where(water, np.digitize(size, [1, 10, 100]), 4).astype(np.int16),
        "contrast": np.digitize(nd, [-10, 10]).astype(np.int16),
        "NDWI (all pixels)": nd5.astype(np.int16),
        "water NDWI": np.where(water, nd5, 5).astype(np.int16),
        "distance to thick cloud": np.digitize(cd, [5, 20, 50]).astype(np.int16),
        "date": _code("date", stem[:10], shape),
        "label quality": _code("label quality", quality.get(stem, "ok"), shape),
        "chip water fraction": _code("chip water fraction", frac_name, shape),
    }


def confusion_by_slice(pred: np.ndarray, y: np.ndarray, codes: dict[str, np.ndarray]) -> list[tuple[str, str, int, int, int, int]]:
    """(slice, value, tp, fp, fn, tn) over labelled pixels, for every slice value present in the chip."""
    ok = y != -1
    true = (y == 1)[ok]
    p = pred[ok]
    cm = 2 * (~p) + (~true)  # 0 TP, 1 FP, 2 FN, 3 TN
    rows = []
    for name, values in SLICES.items():
        k = codes[name][ok].astype(np.int64)
        a = np.bincount(k * 4 + cm, minlength=4 * len(values)).reshape(-1, 4)
        for v, (tp, fp, fn, tn) in zip(values, a):
            if tp + fp + fn + tn:
                rows.append((name, v, int(tp), int(fp), int(fn), int(tn)))
    return rows
