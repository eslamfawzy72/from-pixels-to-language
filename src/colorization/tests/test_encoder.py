"""Tests for the shared Milestone 2 encoder (random weights, no dataset or download needed)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.colorization.encoder import STAGES, ResNetEncoder, load_encoder
from src.models.pretrained import resnet18_pretrained, resnet50_pretrained
from src.models.resnet import resnet18
from src.training.checkpoint import save_checkpoint

IMAGE_SIZE = 224


def _bn_stats(module: torch.nn.Module) -> list[torch.Tensor]:
    return [buffer.clone() for name, buffer in module.named_buffers() if "running_" in name]


class TestEncoderShapes(unittest.TestCase):
    def test_resnet50_feature_maps(self) -> None:
        encoder = ResNetEncoder(resnet50_pretrained(200, pretrained=False)).eval()
        with torch.no_grad():
            features = encoder(torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE))
        expected = [(64, 112), (256, 56), (512, 28), (1024, 14), (2048, 7)]
        self.assertEqual(len(features), len(STAGES))
        for feature, (channels, size) in zip(features, expected):
            self.assertEqual(tuple(feature.shape), (2, channels, size, size))
        self.assertEqual(encoder.channels, (64, 256, 512, 1024, 2048))

    def test_resnet18_channels(self) -> None:
        for model in (resnet18_pretrained(200, pretrained=False), resnet18(200)):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(ResNetEncoder(model).channels, (64, 64, 128, 256, 512))


class TestFreezing(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = ResNetEncoder(resnet18_pretrained(200, pretrained=False))

    def test_frozen_encoder_has_no_trainable_parameters(self) -> None:
        self.encoder.freeze()
        self.assertFalse(any(p.requires_grad for p in self.encoder.parameters()))

    def test_frozen_batchnorm_statistics_do_not_change_in_train_mode(self) -> None:
        self.encoder.freeze().train()
        before = _bn_stats(self.encoder)
        self.encoder(torch.randn(4, 3, 64, 64))
        for old, new in zip(before, _bn_stats(self.encoder)):
            self.assertTrue(torch.equal(old, new))

    def test_unfreeze_selected_stages(self) -> None:
        self.encoder.freeze().unfreeze(["layer3", "layer4"]).train()
        for name in STAGES:
            stage = getattr(self.encoder, name)
            trainable = name in ("layer3", "layer4")
            self.assertEqual(all(p.requires_grad for p in stage.parameters()), trainable, name)
            self.assertEqual(stage.training, trainable, name)

    def test_unknown_stage_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.encoder.freeze(["layer5"])


class TestLoadEncoder(unittest.TestCase):
    def test_weights_come_from_the_checkpoint(self) -> None:
        model = resnet18_pretrained(200, pretrained=False)
        config = {"model_name": "resnet18_pretrained", "num_classes": 200, "model_kwargs": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory) / "best.pt", model, config=config)
            encoder = load_encoder(path)
        self.assertTrue(torch.equal(encoder.layer4[-1].conv2.weight, model.layer4[-1].conv2.weight))
        self.assertTrue(torch.equal(encoder.stem[0].weight, model.conv1.weight))

    def test_unsupported_model_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory) / "best.pt", torch.nn.Linear(1, 1),
                                   config={"model_name": "vgg16", "num_classes": 200})
            with self.assertRaises(ValueError):
                load_encoder(path)


if __name__ == "__main__":
    unittest.main()
