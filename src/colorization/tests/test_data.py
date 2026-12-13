"""Tests for the Lab conversion and the colorization pairs (synthetic images, no download needed)."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from src.colorization.color import gray_from_lightness, lab_to_rgb, rgb_to_lab
from src.colorization.dataset import (AB_SCALE, GRAYSCALE_IMAGES, CUBColorizationDataset, _without_grayscale,
                                      build_rgb_transform, is_grayscale, lab_pair)


def _pixel(r: float, g: float, b: float) -> torch.Tensor:
    return torch.tensor([r, g, b]).view(3, 1, 1)


class TestLab(unittest.TestCase):
    def test_reference_colors(self) -> None:
        # Reference values: skimage.color.rgb2lab (D65)
        cases = {(1.0, 1.0, 1.0): (100.0, 0.0, 0.0), (0.0, 0.0, 0.0): (0.0, 0.0, 0.0),
                 (1.0, 0.0, 0.0): (53.24, 80.09, 67.20), (0.0, 0.0, 1.0): (32.30, 79.19, -107.86)}
        for rgb, expected in cases.items():
            with self.subTest(rgb=rgb):
                lab = rgb_to_lab(_pixel(*rgb)).flatten()
                self.assertTrue(torch.allclose(lab, torch.tensor(expected), atol=0.05), lab)

    def test_round_trip(self) -> None:
        rgb = torch.rand(4, 3, 16, 16)
        self.assertLess((lab_to_rgb(rgb_to_lab(rgb)) - rgb).abs().max().item(), 1e-4)

    def test_gray_has_equal_channels_and_same_lightness(self) -> None:
        lightness = rgb_to_lab(torch.rand(3, 8, 8))[:1]
        gray = gray_from_lightness(lightness)
        self.assertTrue(torch.equal(gray[0], gray[1]) and torch.equal(gray[1], gray[2]))
        self.assertLess((rgb_to_lab(gray)[:1] - lightness).abs().max().item(), 1e-3)


class TestPairs(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.photo = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))

    def test_shapes_and_ranges(self) -> None:
        for train in (True, False):
            with self.subTest(train=train):
                rgb = build_rgb_transform(64, train=train)(self.photo)
                inputs, ab, lightness = lab_pair(rgb)
                self.assertEqual(tuple(inputs.shape), (3, 64, 64))
                self.assertEqual(tuple(ab.shape), (2, 64, 64))
                self.assertEqual(tuple(lightness.shape), (1, 64, 64))
                self.assertLessEqual(ab.abs().max().item(), 1.0)
                self.assertTrue(0 <= lightness.min().item() and lightness.max().item() <= 100.0)

    def test_target_rebuilds_the_photo(self) -> None:
        rgb = build_rgb_transform(64)(self.photo)
        _, ab, lightness = lab_pair(rgb)
        rebuilt = lab_to_rgb(torch.cat([lightness, ab * AB_SCALE]))
        self.assertLess((rebuilt - rgb).abs().max().item(), 1e-3)

    def test_input_contains_no_color(self) -> None:
        inputs, _, _ = lab_pair(build_rgb_transform(64)(self.photo))
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        gray = inputs * std + mean  # undo the normalization
        self.assertLess((gray[0] - gray[2]).abs().max().item(), 1e-5)

    def test_dataset_item(self) -> None:
        fake_hf = [{"image": self.photo}, {"image": self.photo.convert("L")}]
        dataset = CUBColorizationDataset(fake_hf, [0], build_rgb_transform(32))
        inputs, ab, lightness = dataset[0]
        self.assertEqual((len(dataset), tuple(inputs.shape), tuple(ab.shape)), (1, (3, 32, 32), (2, 32, 32)))


class TestGrayscaleFilter(unittest.TestCase):
    def test_detects_gray_photos(self) -> None:
        rng = np.random.default_rng(0)
        color = Image.fromarray(rng.integers(0, 256, (50, 50, 3), dtype=np.uint8))
        self.assertFalse(is_grayscale(color))
        self.assertTrue(is_grayscale(color.convert("L")))
        self.assertTrue(is_grayscale(color.convert("L").convert("RGB")))

    def test_known_gray_photos_are_removed(self) -> None:
        kept = _without_grayscale(range(3000), "train")
        self.assertEqual(len(kept), 3000 - len(GRAYSCALE_IMAGES["train"]))
        self.assertFalse(set(kept) & set(GRAYSCALE_IMAGES["train"]))


if __name__ == "__main__":
    unittest.main()
