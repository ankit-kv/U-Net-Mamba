from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class MambaBlock(nn.Module):
    """Apply the imported Mamba layer after converting a 2D map to a sequence.

    It is the spatial-to-sequence wrapper used by the paper's MambaConvBlock.
    """

    def __init__(
        self,
        channels: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dropout: float,
        residual: bool,
        scan_order: str,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "mamba-ssm is required for U-Net-Mamba. Install a build compatible "
                "with the active PyTorch/CUDA environment."
            )
        if scan_order not in {"raster", "serpentine", "bidirectional"}:
            raise ValueError(f"Unsupported scan_order={scan_order}")
        self.channels = channels
        self.scan_order = scan_order
        self.residual = residual
        self.norm = nn.LayerNorm(channels)
        self.mamba = Mamba(
            d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _serpentine(x: torch.Tensor) -> torch.Tensor:
        # x is B,C,H,W. Reverse every second image row before flattening.
        y = x.clone()
        y[:, :, 1::2, :] = torch.flip(y[:, :, 1::2, :], dims=[-1])
        return y

    def _run(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.mamba(self.norm(sequence)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        ordered = self._serpentine(x) if self.scan_order == "serpentine" else x
        sequence = ordered.flatten(2).transpose(1, 2)
        transformed = self._run(sequence)
        if self.scan_order == "bidirectional":
            reverse = torch.flip(sequence, dims=[1])
            transformed_reverse = torch.flip(self._run(reverse), dims=[1])
            transformed = 0.5 * (transformed + transformed_reverse)
        if self.residual:
            transformed = sequence + transformed
        out = transformed.transpose(1, 2).reshape(batch, channels, height, width)
        if self.scan_order == "serpentine":
            out = self._serpentine(out)
        return out


class MambaConvBlock(nn.Module):
    """DoubleConv -> optional MambaBlock -> optional channel attention.

    With both options enabled this is the MambaConvBlock reported in the paper.
    Flags are retained only to run the requested controlled ablations.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: dict,
        enable_mamba: bool,
        enable_attention: bool,
    ):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, float(cfg.get("dropout", 0.1)))
        self.context = None
        if enable_mamba:
            self.context = MambaBlock(
                out_channels,
                int(cfg.get("d_state", 16)),
                int(cfg.get("d_conv", 4)),
                int(cfg.get("expand", 2)),
                float(cfg.get("dropout", 0.1)),
                bool(cfg.get("use_residual", True)),
                str(cfg.get("scan_order", "raster")),
            )
        self.attention = ChannelAttention(out_channels) if enable_attention else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.context is not None:
            x = self.context(x)
        return self.attention(x)


@dataclass(frozen=True)
class Placement:
    encoder: bool
    bottleneck: bool
    decoder: bool


def _placement(name: str) -> Placement:
    table = {
        "none": Placement(False, False, False),
        "encoder": Placement(True, False, False),
        "bottleneck": Placement(False, True, False),
        "decoder": Placement(False, False, True),
        "all": Placement(True, True, True),
    }
    if name not in table:
        raise ValueError(f"Unknown mamba_placement={name}")
    return table[name]


class ConfigurableUNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        base = int(cfg.get("base_channels", 64))
        channels = [base, base * 2, base * 4, base * 8, base * 16]
        placement = _placement(str(cfg.get("mamba_placement", "all")))
        use_mamba = bool(cfg.get("use_mamba", True))
        use_attention = bool(cfg.get("use_channel_attention", True))

        def block(in_c, out_c, where):
            enabled = use_mamba and getattr(placement, where)
            return MambaConvBlock(in_c, out_c, cfg, enabled, use_attention)

        self.encoders = nn.ModuleList(
            [
                block(int(cfg.get("input_channels", 3)), channels[0], "encoder"),
                block(channels[0], channels[1], "encoder"),
                block(channels[1], channels[2], "encoder"),
                block(channels[2], channels[3], "encoder"),
            ]
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(channels[3], channels[4], "bottleneck")
        self.ups = nn.ModuleList(
            [nn.ConvTranspose2d(channels[i], channels[i - 1], 2, stride=2) for i in range(4, 0, -1)]
        )
        self.decoders = nn.ModuleList(
            [block(channels[i - 1] * 2, channels[i - 1], "decoder") for i in range(4, 0, -1)]
        )
        self.head = nn.Conv2d(channels[0], int(cfg.get("num_classes", 1)), 1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)  # raw logits; sigmoid belongs in evaluation only


def build_model(cfg: dict) -> nn.Module:
    name = str(cfg["name"]).lower()
    if name != "unet_mamba":
        raise ValueError(f"Unknown model: {name}")
    return ConfigurableUNet(dict(cfg))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
