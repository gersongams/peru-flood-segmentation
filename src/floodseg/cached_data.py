"""Faster chip loading for TerraTorch's generic segmentation data (sprint 13, pod runs).

TerraTorch's `GenericNonGeoSegmentationDataset._load_file` opens every chip with
`rioxarray.open_rasterio(masked=True)` on every epoch. On the sprint-13 pod that costs ≈ 150 ms per
image and ≈ 100 ms per label of CPU, and data loading starved the GPU (METHODS_NOTES 2026-12-12).

`NpyCachedSegmentationDataset` reads `<chip>.npy`, written next to the GeoTIFF by
`scripts/cloud/build_npy_cache.py`, when it exists, and returns exactly what the rioxarray path
returns: the Peru chips have no nodata value, so `masked=True` yields the integer values cast to
float32 with no NaN, and `fillna` changes nothing. The cache builder only writes `.npy` for files
without nodata and checks every file against the rioxarray result (values and dtype). Files
without a cache file, or a dataset asked for georeferences, use TerraTorch's own path.

`CachedGenericNonGeoSegmentationDataModule` is TerraTorch's datamodule with that dataset class;
select it with the overlay `configs/datasets/npy_cache.yaml`.
"""

from pathlib import Path

import numpy as np
from terratorch.datamodules import GenericNonGeoSegmentationDataModule
from terratorch.datasets import GenericNonGeoSegmentationDataset


class _Array:
    """The one part of xarray.DataArray that the dataset's __getitem__ uses."""

    def __init__(self, a: np.ndarray) -> None:
        self._a = a

    def to_numpy(self) -> np.ndarray:
        return self._a


class NpyCachedSegmentationDataset(GenericNonGeoSegmentationDataset):
    def _load_file(self, path, nan_replace: int | float | None = None):
        npy = Path(path).with_suffix(".npy")
        if npy.exists() and not getattr(self, "return_georeference", False):
            return _Array(np.load(npy).astype(np.float32)), None
        return super()._load_file(path, nan_replace=nan_replace)


class CachedGenericNonGeoSegmentationDataModule(GenericNonGeoSegmentationDataModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.dataset_class = NpyCachedSegmentationDataset
