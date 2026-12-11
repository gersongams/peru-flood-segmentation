import numpy as np
import pytest

pytest.importorskip("albumentations")
from floodseg.transforms import AppendWaterIndices  # noqa: E402


def test_append_water_indices():
    img = np.zeros((4, 4, 13), np.float32)
    img[..., 2], img[..., 7], img[..., 11] = 3000, 1000, 1000  # B03, B08, B11
    out = AppendWaterIndices()(image=img)["image"]
    assert out.shape == (4, 4, 15)
    np.testing.assert_allclose(out[..., :13], img)
    np.testing.assert_allclose(out[..., 13], 0.5, atol=1e-6)  # MNDWI
    np.testing.assert_allclose(out[..., 14], 0.5, atol=1e-6)  # NDWI
    assert np.isfinite(AppendWaterIndices()(image=np.zeros((2, 2, 13), np.float32))["image"]).all()


def test_rejects_wrong_band_count():
    with pytest.raises(ValueError):
        AppendWaterIndices()(image=np.zeros((2, 2, 6), np.float32))
