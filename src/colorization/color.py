"""sRGB <-> CIE Lab conversion in PyTorch (D65 white point, the sRGB standard).

Why Lab: L is lightness (0-100), a is green(-) to red(+), b is blue(-) to yellow(+).
The grayscale input IS the L channel, so the network only has to predict a and b, and the
output always has exactly the brightness of the input.

The conversion has three steps each way:

    sRGB (0-1) --gamma--> linear RGB --3x3 matrix--> XYZ --cube root--> Lab

1. sRGB values are gamma-encoded (stored brightness is not proportional to light);
   undo it to get linear light.
2. A fixed matrix maps linear RGB to the CIE XYZ color space (Y is luminance).
3. Lab compresses X, Y, Z with a cube root, which roughly matches how human vision
   perceives differences, then takes differences of them for the two color axes.

All functions take tensors whose channel dimension is -3: ``[3, H, W]`` or ``[N, 3, H, W]``.
The values match ``skimage.color.rgb2lab`` / ``lab2rgb``.
"""

from __future__ import annotations

import torch

# Linear RGB -> XYZ for the sRGB primaries and the D65 white point.
_RGB_TO_XYZ = torch.tensor([
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
])
_XYZ_TO_RGB = torch.linalg.inv(_RGB_TO_XYZ)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])  # XYZ of D65 white; Lab measures relative to it

_DELTA = 6 / 29  # below DELTA**3 the cube root is replaced by a straight line (avoids an infinite slope at 0)


def _apply_matrix(matrix: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Multiply the 3 channels (dimension -3) of every pixel by a 3x3 matrix."""
    return torch.einsum("ij,...jhw->...ihw", matrix.to(x), x)


def _channels(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape a length-3 vector so it broadcasts over the channel dimension of x."""
    return values.to(x).view(3, 1, 1)


def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp(min=0.0)
    return torch.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] -> Lab with L in [0, 100] and a, b roughly in [-110, 110]."""
    xyz = _apply_matrix(_RGB_TO_XYZ, srgb_to_linear(rgb)) / _channels(_WHITE, rgb)
    f = torch.where(xyz > _DELTA ** 3, xyz.clamp(min=_DELTA ** 3) ** (1 / 3), xyz / (3 * _DELTA ** 2) + 4 / 29)
    fx, fy, fz = f.unbind(dim=-3)
    lightness = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return torch.stack([lightness, a, b], dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Lab -> sRGB in [0, 1]. Colors outside what a screen can show are clipped."""
    lightness, a, b = lab.unbind(dim=-3)
    fy = (lightness + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], dim=-3)
    xyz = torch.where(f > _DELTA, f ** 3, 3 * _DELTA ** 2 * (f - 4 / 29)) * _channels(_WHITE, lab)
    return linear_to_srgb(_apply_matrix(_XYZ_TO_RGB, xyz)).clamp(0.0, 1.0)


def gray_from_lightness(lightness: torch.Tensor) -> torch.Tensor:
    """The grayscale image a person would see: L with no color (a = b = 0), as 3 equal sRGB channels.

    With a = b = 0 the color is the white point scaled by the luminance Y, so linear R = G = B = Y:
    invert L = 116 f(Y) - 16 for Y, then gamma-encode. Computed directly (not through
    ``lab_to_rgb``) so the three channels are exactly equal.

    Args:
        lightness: ``[1, H, W]`` or ``[N, 1, H, W]``, values in [0, 100].
    """
    fy = (lightness + 16) / 116
    luminance = torch.where(fy > _DELTA, fy ** 3, 3 * _DELTA ** 2 * (fy - 4 / 29))
    gray = linear_to_srgb(luminance).clamp(0.0, 1.0)
    return gray.expand(*gray.shape[:-3], 3, *gray.shape[-2:]).contiguous()
