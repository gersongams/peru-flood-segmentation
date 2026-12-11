import numpy as np

from floodseg.slices import SLICES, confusion_by_slice, label_quality, ndwi100, pixel_codes, thick_cloud


def chip(h=60, w=60):
    s2 = np.full((13, h, w), 1000, np.int16)
    y = np.zeros((h, w), np.int64)
    y[5:45, 5:45] = 1  # 1600 px = 16 ha water body
    y[52, 52] = 1  # 1 px body, < 1 ha
    y[0, :] = -1
    s2[2], s2[7] = 1500, 500  # NDWI 0.5 everywhere
    s2[2, 50:, 50:], s2[7, 50:, 50:] = 1000, 1000  # NDWI 0 in one corner (low contrast)
    return y, s2


def test_codes_and_counts():
    y, s2 = chip()
    codes = pixel_codes("2023-04-01_E517120_N9308160", y, s2, {"2023-04-01_E517120_N9308160": "doubtful"})
    v = lambda name, code: SLICES[name][code]  # noqa: E731
    assert v("water body size", codes["water body size"][10, 10]) == "10-100 ha"
    assert v("water body size", codes["water body size"][52, 52]) == "<1 ha"
    assert v("water body size", codes["water body size"][55, 5]) == "dry"
    assert v("distance to water edge", codes["distance to water edge"][25, 25]) == ">10 px"
    assert v("distance to water edge", codes["distance to water edge"][5, 15]) == "edge (≤1 px)"
    assert v("contrast", codes["contrast"][55, 55]) == "low (-0.1 to 0.1)"
    assert v("contrast", codes["contrast"][10, 10]) == ">= 0.1"
    assert v("label quality", codes["label quality"][0, 0]) == "doubtful"
    assert v("date", codes["date"][0, 0]) == "2023-04-01"
    assert v("distance to thick cloud", codes["distance to thick cloud"][0, 0]) == ">50 px"
    rows = {(r[0], r[1]): r[2:] for r in confusion_by_slice(y == 1, y, codes)}
    labelled = int((y != -1).sum())
    assert rows[("all", "all")] == (1601, 0, 0, labelled - 1601)
    assert sum(sum(c) for (s, _), c in rows.items() if s == "distance to water edge") == labelled


def test_ndwi_and_cloud_rules():
    s2 = np.zeros((13, 1, 3), np.int16)
    s2[2], s2[7] = [[1100, 1000, 900]], [[900, 1000, 1100]]
    assert ndwi100(s2).tolist() == [[10, 0, -10]]
    s2[1], s2[11] = [[5000, 5000, 100]], [[100, 9000, 100]]
    assert thick_cloud(s2).tolist() == [[True, False, False]]


def test_thick_cloud_matches_build_script():
    import pytest

    bp = pytest.importorskip("build_peru_unosat", reason="geo stack not installed")
    rng = np.random.default_rng(0)
    s2 = rng.integers(0, 9000, (13, 16, 16))
    assert (bp.thick_cloud(s2) == thick_cloud(s2)).all()


def test_label_quality_table():
    q = label_quality()
    assert q["2023-04-01_E542720_N9349120"] == "doubtful" and q["2023-04-01_E537600_N9338880"] == "minor"
    assert sum(1 for k, f in q.items() if f == "doubtful") == 16 + 8 + 6 + 2  # all splits, all blobs
