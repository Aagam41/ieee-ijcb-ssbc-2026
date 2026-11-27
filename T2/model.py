"""Enhanced U²-Net (Wang et al., 2025) for sclera segmentation.

Extends the original U²-Net (Qin et al., 2020) to a 7-level encoder and 6-level
decoder with an enhanced saliency-graph fusion module. The forward pass returns
a list of 7 side maps + 1 fused map (deep supervision); training uses all maps
with the supervised composite loss, while inference uses only the fused map.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class REBNCONV(nn.Module):
    """Conv + BatchNorm + ReLU with optional dilation."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        pad = 1 * dilation
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=pad, dilation=dilation)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


def _upsample_like(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return F.interpolate(src, size=tgt.shape[2:], mode="bilinear", align_corners=False)


class RSU(nn.Module):
    """Standard Residual U-block (height L)."""

    def __init__(self, L: int, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        assert L >= 2
        self.L = L
        self.in_conv = REBNCONV(in_ch, out_ch)

        # encoder side
        self.enc = nn.ModuleList()
        self.enc.append(REBNCONV(out_ch, mid_ch))
        for _ in range(L - 2):
            self.enc.append(REBNCONV(mid_ch, mid_ch))
        self.bottom = REBNCONV(mid_ch, mid_ch, dilation=2)

        # decoder side
        self.dec = nn.ModuleList()
        for _ in range(L - 2):
            self.dec.append(REBNCONV(2 * mid_ch, mid_ch))
        self.dec.append(REBNCONV(2 * mid_ch, out_ch))

        self.pool = nn.MaxPool2d(2, ceil_mode=True)

    def forward(self, x):
        x_in = self.in_conv(x)

        # ---- encoder ----
        feats = []
        h = self.enc[0](x_in)
        feats.append(h)
        for layer in self.enc[1:]:
            h = layer(self.pool(h))
            feats.append(h)
        # bottom (dilated)
        h = self.bottom(h)

        # ---- decoder ----
        for i, layer in enumerate(self.dec):
            skip = feats[-(i + 1)]
            h = layer(torch.cat([h, skip], dim=1))
            if i < len(self.dec) - 1:
                h = _upsample_like(h, feats[-(i + 2)])

        return h + x_in


class RSU4F(nn.Module):
    """Dilated Residual U-block (no downsampling) for low-resolution stages."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.in_conv = REBNCONV(in_ch, out_ch)
        self.e1 = REBNCONV(out_ch, mid_ch, dilation=1)
        self.e2 = REBNCONV(mid_ch, mid_ch, dilation=2)
        self.e3 = REBNCONV(mid_ch, mid_ch, dilation=4)
        self.bottom = REBNCONV(mid_ch, mid_ch, dilation=8)
        self.d3 = REBNCONV(2 * mid_ch, mid_ch, dilation=4)
        self.d2 = REBNCONV(2 * mid_ch, mid_ch, dilation=2)
        self.d1 = REBNCONV(2 * mid_ch, out_ch, dilation=1)

    def forward(self, x):
        x_in = self.in_conv(x)
        e1 = self.e1(x_in)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        b = self.bottom(e3)
        d3 = self.d3(torch.cat([b, e3], dim=1))
        d2 = self.d2(torch.cat([d3, e2], dim=1))
        d1 = self.d1(torch.cat([d2, e1], dim=1))
        return d1 + x_in


# ---------------------------------------------------------------------------
# Enhanced U²-Net (7 encoder levels, 6 decoder levels)
# ---------------------------------------------------------------------------
class EnhancedU2Net(nn.Module):
    """The 7-encoder / 6-decoder variant from Wang et al. (Fig. 3).

    Side outputs are produced from En_7, De_6, De_5, De_4, De_3, De_2, De_1
    (seven maps total), then concatenated and fused via a 1×1 conv.

    forward(x) returns:
        d_fuse, [d1, d2, d3, d4, d5, d6, d7]
    All maps are in input resolution and *pre*-sigmoid (logits). The greyscale
    probabilistic prediction is sigmoid(d_fuse).
    """

    # depth schedule of the RSU blocks at each encoder stage (paper)
    _RSU_HEIGHTS = (8, 7, 6, 5, 4)            # En_1 .. En_5

    def __init__(self, in_ch: int = 3, out_ch: int = 1):
        super().__init__()
        self.pool = nn.MaxPool2d(2, ceil_mode=True)

        # ---- encoder ----
        self.stage1 = RSU(8, in_ch, 16, 64)
        self.stage2 = RSU(7, 64, 16, 128)
        self.stage3 = RSU(6, 128, 32, 256)
        self.stage4 = RSU(5, 256, 64, 512)
        self.stage5 = RSU(4, 512, 128, 512)
        self.stage6 = RSU4F(512, 256, 512)
        self.stage7 = RSU4F(512, 256, 512)

        # ---- decoder ----
        self.stage6d = RSU4F(1024, 256, 512)
        self.stage5d = RSU(4, 1024, 128, 512)
        self.stage4d = RSU(5, 1024, 64, 256)
        self.stage3d = RSU(6, 512, 32, 128)
        self.stage2d = RSU(7, 256, 16, 64)
        self.stage1d = RSU(8, 128, 16, 64)

        # ---- side outputs (3x3 conv, no sigmoid here — return logits) ----
        self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side2 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side3 = nn.Conv2d(128, out_ch, 3, padding=1)
        self.side4 = nn.Conv2d(256, out_ch, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side6 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side7 = nn.Conv2d(512, out_ch, 3, padding=1)

        # ---- fusion ----
        self.fuse = nn.Conv2d(7 * out_ch, out_ch, 1)

    def forward(self, x):
        # ---- encoder ----
        e1 = self.stage1(x)
        e2 = self.stage2(self.pool(e1))
        e3 = self.stage3(self.pool(e2))
        e4 = self.stage4(self.pool(e3))
        e5 = self.stage5(self.pool(e4))
        e6 = self.stage6(self.pool(e5))
        e7 = self.stage7(self.pool(e6))

        # ---- decoder ----
        d6 = self.stage6d(torch.cat([_upsample_like(e7, e6), e6], dim=1))
        d5 = self.stage5d(torch.cat([_upsample_like(d6, e5), e5], dim=1))
        d4 = self.stage4d(torch.cat([_upsample_like(d5, e4), e4], dim=1))
        d3 = self.stage3d(torch.cat([_upsample_like(d4, e3), e3], dim=1))
        d2 = self.stage2d(torch.cat([_upsample_like(d3, e2), e2], dim=1))
        d1 = self.stage1d(torch.cat([_upsample_like(d2, e1), e1], dim=1))

        # ---- side outputs upsampled to input size ----
        s1 = self.side1(d1)
        s2 = _upsample_like(self.side2(d2), x)
        s3 = _upsample_like(self.side3(d3), x)
        s4 = _upsample_like(self.side4(d4), x)
        s5 = _upsample_like(self.side5(d5), x)
        s6 = _upsample_like(self.side6(d6), x)
        s7 = _upsample_like(self.side7(e7), x)

        d_fuse = self.fuse(torch.cat([s1, s2, s3, s4, s5, s6, s7], dim=1))
        return d_fuse, [s1, s2, s3, s4, s5, s6, s7]


# Quick sanity-check when run directly
if __name__ == "__main__":
    m = EnhancedU2Net()
    x = torch.randn(1, 3, 256, 256)
    fuse, sides = m(x)
    print("fuse:", fuse.shape, "  sides:", [s.shape for s in sides])
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"params: {n_params:.2f} M")
