import numpy as np
import pytest

pytest.importorskip("terratorch")
rasterio = pytest.importorskip("rasterio")


def test_npy_cache_matches_rioxarray(tmp_path):
    from rasterio.transform import from_origin

    from floodseg.cached_data import NpyCachedSegmentationDataset

    a = np.random.default_rng(0).integers(0, 9000, (3, 8, 8)).astype(np.uint16)
    p = tmp_path / "chip.tif"
    with rasterio.open(p, "w", driver="GTiff", width=8, height=8, count=3, dtype="uint16",
                       transform=from_origin(0, 80, 10, 10), crs="EPSG:32717") as d:
        d.write(a)
    ds = NpyCachedSegmentationDataset.__new__(NpyCachedSegmentationDataset)
    ref = ds._load_file(p, nan_replace=0)[0].to_numpy()  # rioxarray path (no .npy yet)
    np.save(p.with_suffix(".npy"), a)
    got = ds._load_file(p, nan_replace=0)[0].to_numpy()
    assert got.dtype == ref.dtype == np.float32
    assert np.array_equal(got, ref)
