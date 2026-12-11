import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("terratorch")


@pytest.mark.parametrize("backbone,bands,extra", [
    ("terramind_v1_base", 13, {"backbone_modalities": ["S2L1C"], "necks": [
        {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
        {"name": "ReshapeTokensToImage", "remove_cls_token": False},
        {"name": "LearnedInterpolateToPyramidal"}]}),
    ("prithvi_eo_v2_300", 6, {"backbone_bands": ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
                              "head_channel_list": [256], "necks": [
        {"name": "SelectIndices", "indices": [5, 11, 17, 23]},
        {"name": "ReshapeTokensToImage"},
        {"name": "LearnedInterpolateToPyramidal"}]}),
])
def test_hires_output_is_full_resolution(backbone, bands, extra):
    from floodseg.hires import HiResBranchModel

    args = {"backbone": backbone, "backbone_pretrained": False, "decoder": "UNetDecoder",
            "decoder_channels": [512, 256, 128, 64], "head_dropout": 0.1, "num_classes": 2, **extra}
    m = HiResBranchModel(args, in_channels=bands).eval()
    with torch.no_grad():
        d = m.base.decoder([f.clone() for f in m.base.neck(m.base.encoder(torch.zeros(1, bands, 64, 64)), image_size=(64, 64))])
        out = m(torch.zeros(1, bands, 64, 64)).output
    assert d.shape[-2:] == (16, 16)  # the reference decoder ends at 1/4 resolution
    assert out.shape == (1, 2, 64, 64)
