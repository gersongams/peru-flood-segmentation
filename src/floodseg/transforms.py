"""Input transforms (sprint 13, action M4).

`AppendWaterIndices` appends MNDWI = (B03 − B11) / (B03 + B11) and NDWI = (B03 − B08) /
(B03 + B08) to the 13-band image. TerraTorch applies albumentations transforms to the raw
channels-last float32 image and normalizes the batch afterwards (`Normalize(means, stds)` in the
datamodule), so the indices are computed from raw L1C DN and then standardized with the two extra
means/stds given in the config (from `peru-train`, configs/stats/peru_train_indices.json).
"""

import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform

GREEN, NIR, SWIR1 = 2, 7, 11  # B03, B08, B11 in the 13-band order B01…B12
EPS = 1e-6


def water_indices(img: np.ndarray) -> np.ndarray:
    """(H, W, 13) raw DN → (H, W, 2) [MNDWI, NDWI], float32."""
    g, n, s = (img[..., i].astype(np.float32) for i in (GREEN, NIR, SWIR1))
    return np.stack([(g - s) / (g + s + EPS), (g - n) / (g + n + EPS)], axis=-1).astype(np.float32)


class AppendWaterIndices(ImageOnlyTransform):
    """Append MNDWI and NDWI as channels 14 and 15 (expects 13 raw bands, channels last)."""

    def __init__(self, p: float = 1.0):
        super().__init__(p=p)

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        if img.shape[-1] != 13:
            raise ValueError(f"AppendWaterIndices expects 13 bands, got {img.shape[-1]}")
        return np.concatenate([img.astype(np.float32), water_indices(img)], axis=-1)

    def get_transform_init_args_names(self) -> tuple:
        return ("p",)
