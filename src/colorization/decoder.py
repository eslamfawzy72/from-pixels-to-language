"""U-Net decoder and the full colorization model (encoder + decoder).

The decoder turns the encoder's 5 feature maps into 2 numbers per pixel: a and b (divided by
AB_SCALE). It climbs back up the encoder's resolutions, and at each one it receives the
encoder's map of the same size (skip connection): the deep map says WHAT is there (which
colors are likely), the skip says WHERE the edges are (so colors stay inside the bird).

Shapes for a ResNet-50 encoder at 224 x 224 (default channels):

    layer4  2048 x 7 x 7 --1x1 conv--> 512 x 7 x 7                       "reduce"
    up 1:   upsample to 14  + layer3 (1024) -> 2 x conv3x3 -> 256 x 14 x 14
    up 2:   upsample to 28  + layer2 (512)  -> 2 x conv3x3 -> 128 x 28 x 28
    up 3:   upsample to 56  + layer1 (256)  -> 2 x conv3x3 ->  64 x 56 x 56
    up 4:   upsample to 112 + stem   (64)   -> 2 x conv3x3 ->  32 x 112 x 112
    head:   upsample to 224 -> conv3x3 -> conv1x1 -> 2 x 224 x 224 -> tanh   (= ab / AB_SCALE)

Upsampling is bilinear interpolation to the exact size of the skip map (not a fixed x2), so
images of any size work. The "reduce" 1x1 conv shrinks layer4 from 2048 to 512 channels;
without it, the first 3x3 conv alone would need about 14M weights.

With ``skip_connections=False`` the decoder uses only layer4 (a plain encoder-decoder), for the
experiment that shows what the skips add.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.colorization.encoder import ResNetEncoder

DECODER_CHANNELS = (256, 128, 64, 32)
BOTTLENECK_CHANNELS = 512


def conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 conv (same size) + BatchNorm + ReLU. No conv bias: BatchNorm adds its own."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    """Upsample to the skip map's size, concatenate the skip (if any), then two 3x3 convs."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(conv_bn_relu(in_channels + skip_channels, out_channels),
                                   conv_bn_relu(out_channels, out_channels))

    def forward(self, x: torch.Tensor, size: tuple[int, int], skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)  # channels: decoder's "what" + encoder's "where"
        return self.convs(x)


class UNetDecoder(nn.Module):
    """Decoder for the 5 encoder maps (finest first), returning ab / AB_SCALE in [-1, 1].

    Args:
        encoder_channels: Channels of the 5 encoder maps, e.g. (64, 256, 512, 1024, 2048).
        decoder_channels: Output channels of the 4 up-blocks, coarse to fine.
        bottleneck_channels: Channels of the 1x1 "reduce" conv on the deepest map.
        skip_connections: Concatenate the encoder maps (U-Net). False: plain encoder-decoder.
    """

    def __init__(self, encoder_channels: Sequence[int], decoder_channels: Sequence[int] = DECODER_CHANNELS,
                 bottleneck_channels: int = BOTTLENECK_CHANNELS, skip_connections: bool = True) -> None:
        super().__init__()
        if len(encoder_channels) != 5 or len(decoder_channels) != 4:
            raise ValueError("Expected 5 encoder channel counts and 4 decoder channel counts")
        self.skip_connections = skip_connections
        self.reduce = nn.Sequential(nn.Conv2d(encoder_channels[-1], bottleneck_channels, 1, bias=False),
                                    nn.BatchNorm2d(bottleneck_channels), nn.ReLU(inplace=True))
        skips = list(reversed(encoder_channels[:-1]))  # layer3, layer2, layer1, stem
        blocks, channels = [], bottleneck_channels
        for skip, out in zip(skips, decoder_channels):
            blocks.append(UpBlock(channels, skip if skip_connections else 0, out))
            channels = out
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(conv_bn_relu(channels, channels), nn.Conv2d(channels, 2, kernel_size=1), nn.Tanh())

    def forward(self, features: Sequence[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        x = self.reduce(features[-1])
        for block, skip in zip(self.blocks, reversed(features[:-1])):
            x = block(x, skip.shape[-2:], skip if self.skip_connections else None)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.head(x)


class ColorizationNet(nn.Module):
    """Gray image (3 equal channels, ImageNet-normalized) -> ab / AB_SCALE, same height and width."""

    def __init__(self, encoder: ResNetEncoder, decoder: UNetDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_is_frozen():
            # Nothing in the encoder is trained, so its activations need not be kept for the
            # backward pass: less memory, faster. Gradients still flow through the decoder.
            with torch.no_grad():
                features = self.encoder(x)
        else:
            features = self.encoder(x)
        return self.decoder(features, x.shape[-2:])

    def encoder_is_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())


def build_colorization_model(encoder: ResNetEncoder, trainable_stages: Sequence[str] = (),
                             decoder_channels: Sequence[int] = DECODER_CHANNELS,
                             bottleneck_channels: int = BOTTLENECK_CHANNELS,
                             skip_connections: bool = True) -> ColorizationNet:
    """Freeze the encoder except ``trainable_stages`` (Option A: none; Stage B: layer3, layer4)."""
    encoder.freeze()
    if trainable_stages:
        encoder.unfreeze(trainable_stages)
    decoder = UNetDecoder(encoder.channels, decoder_channels, bottleneck_channels, skip_connections)
    return ColorizationNet(encoder, decoder)
