"""Full-resolution branch for the foundation models (sprint 13, action M2).

In TerraTorch 1.2.13 the foundation-model path (LearnedInterpolateToPyramidal → UNetDecoder with
channels [512, 256, 128, 64]) ends at 1/4 of the input resolution, and PixelWiseModel upsamples the
2-class logits ×4 bilinearly. `HiResBranchModel` keeps the encoder, neck and decoder exactly as
`EncoderDecoderFactory` builds them from the reference `model_args`, drops the original head, and
adds:
- a shallow CNN on the model's normalized input with features at 1/1, 1/2 and 1/4;
- fusion: concat(decoder 1/4, branch 1/4) → block; ×2 → concat(branch 1/2) → block;
  ×2 → concat(branch 1/1) → block; dropout + 1×1 conv to the classes.

Used through `SemanticSegmentationTask(model=...)` (configs/variants/*_hires.yaml), so loss,
metrics and floodseg.callbacks.SaveValPredictions are unchanged.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


def conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )  # fmt: skip


class HiResBranchModel(nn.Module):
    def __init__(
        self,
        model_args: dict,
        in_channels: int,
        branch_channels: list[int] = [32, 64, 64],  # noqa: B006 (jsonargparse needs a literal default)
        fuse_channels: list[int] = [64, 64, 32],  # noqa: B006
        head_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        from terratorch.models.encoder_decoder_factory import EncoderDecoderFactory

        args = dict(model_args)
        num_classes = args["num_classes"]
        self.base = EncoderDecoderFactory().build_model("segmentation", **args)
        self.base.head = nn.Identity()  # replaced by self.head below; keeps no unused parameters
        c1, c2, c4 = branch_channels
        f4, f2, f1 = fuse_channels
        self.b1 = conv_block(in_channels, c1)
        self.b2 = conv_block(c1, c2, stride=2)
        self.b4 = conv_block(c2, c4, stride=2)
        dec = self.base.decoder.out_channels
        self.f4 = conv_block(dec + c4, f4)
        self.f2 = conv_block(f4 + c2, f2)
        self.f1 = conv_block(f2 + c1, f1)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Conv2d(f1, num_classes, 1))

    def forward(self, x: torch.Tensor, **kwargs):
        from terratorch.models.model import ModelOutput

        size = x.shape[-2:]
        if size[0] % 16 or size[1] % 16:
            raise ValueError(f"input {tuple(size)} must be a multiple of the 16 px patch (no padding path here)")
        base = self.base
        feats = base.neck(base.encoder(x, **kwargs), image_size=size)
        d = base.decoder([f.clone() for f in feats])  # (B, 64, H/4, W/4)
        s1 = self.b1(x)
        s2 = self.b2(s1)
        s4 = self.b4(s2)
        h = self.f4(torch.cat([F.interpolate(d, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], 1))
        h = self.f2(torch.cat([F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], 1))
        h = self.f1(torch.cat([F.interpolate(h, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], 1))
        return ModelOutput(output=self.head(h))
