from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels, out_channels, use_batchnorm=use_batchnorm, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class SODEncoderDecoder(nn.Module):
    """CNN encoder-decoder for binary salient object masks."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if depth < 3 or depth > 4:
            raise ValueError("depth must be 3 or 4 for this project architecture")

        encoder_channels = [base_channels * (2**i) for i in range(depth)]
        self.encoder = nn.ModuleList()
        prev_channels = in_channels
        for channels in encoder_channels:
            self.encoder.append(ConvBlock(prev_channels, channels, use_batchnorm=use_batchnorm, dropout=dropout))
            prev_channels = channels

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(prev_channels, prev_channels * 2, use_batchnorm=use_batchnorm, dropout=dropout)

        decoder_channels = list(reversed(encoder_channels))
        self.decoder = nn.ModuleList()
        prev_channels = prev_channels * 2
        for channels in decoder_channels:
            self.decoder.append(UpBlock(prev_channels, channels, use_batchnorm=use_batchnorm, dropout=dropout))
            prev_channels = channels

        self.output = nn.Conv2d(prev_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.encoder:
            x = block(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for block in self.decoder:
            x = block(x)
        return self.output(x)


def build_model(variant: str = "baseline", image_size: int = 128, dropout: float = 0.0, use_batchnorm: bool = False) -> SODEncoderDecoder:
    if image_size % 16 != 0:
        raise ValueError("image_size must be divisible by 16 for the default 4-level encoder-decoder")

    if variant == "baseline":
        return SODEncoderDecoder(base_channels=32, depth=4, use_batchnorm=False, dropout=0.0)
    if variant == "improved":
        return SODEncoderDecoder(base_channels=32, depth=4, use_batchnorm=use_batchnorm or True, dropout=dropout or 0.2)
    raise ValueError(f"Unknown model variant: {variant}")
