"""Decoder, frozen-encoder training step, and metrics (random weights, tiny tensors)."""

from __future__ import annotations

import unittest

import torch

from src.colorization.decoder import UNetDecoder, build_colorization_model
from src.colorization.encoder import ResNetEncoder
from src.colorization.metrics import image_scores
from src.colorization.train import ColorizationConfig, build_optimizer, evaluate_model, train_one_epoch
from src.models.pretrained import resnet18_pretrained, resnet50_pretrained
from src.models.utils import count_parameters


def tiny_model(**kwargs):
    return build_colorization_model(ResNetEncoder(resnet18_pretrained(10, pretrained=False)), **kwargs)


def smooth_batch(size: int = 64):
    """Two images whose target colors are flat (learnable in a few steps)."""
    inputs = torch.randn(2, 3, size, size)
    ab = torch.zeros(2, 2, size, size)
    ab[0, 0], ab[0, 1], ab[1, 0], ab[1, 1] = 0.4, -0.3, -0.2, 0.5
    lightness = torch.full((2, 1, size, size), 60.0)
    return inputs, ab, lightness


class TestDecoder(unittest.TestCase):
    def test_resnet50_output_shape_range_and_size(self) -> None:
        model = build_colorization_model(ResNetEncoder(resnet50_pretrained(200, pretrained=False))).eval()
        with torch.no_grad():
            for height, width in ((224, 224), (160, 256)):
                output = model(torch.randn(1, 3, height, width))
                self.assertEqual(tuple(output.shape), (1, 2, height, width))
                self.assertLessEqual(output.abs().max().item(), 1.0)
        total, trainable = count_parameters(model)
        self.assertEqual(trainable, count_parameters(model.decoder)[0])  # Option A: only the decoder
        self.assertLess(trainable, 8_000_000)

    def test_without_skip_connections(self) -> None:
        model = tiny_model(skip_connections=False).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(1, 3, 64, 64)).shape), (1, 2, 64, 64))

    def test_bad_channel_lists(self) -> None:
        with self.assertRaises(ValueError):
            UNetDecoder((64, 64, 128, 256), (256, 128, 64, 32))


class TestTrainingStep(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = ColorizationConfig(epochs=2, warmup_epochs=0, learning_rate=1e-3, amp=False, device="cpu")
        self.batch = smooth_batch()

    def test_frozen_encoder_does_not_change(self) -> None:
        model = tiny_model()
        encoder_before = {k: v.clone() for k, v in model.encoder.state_dict().items()}  # weights + BN stats
        decoder_before = {k: v.clone() for k, v in model.decoder.state_dict().items()}
        optimizer = build_optimizer(model, self.config)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        train_one_epoch(model, [self.batch], optimizer, torch.device("cpu"), scaler, amp=False)
        for key, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, encoder_before[key]), key)
        changed = [k for k, v in model.decoder.state_dict().items() if not torch.equal(v, decoder_before[k])]
        self.assertTrue(changed)

    def test_optimizer_groups(self) -> None:
        self.assertEqual(len(build_optimizer(tiny_model(), self.config).param_groups), 1)
        optimizer = build_optimizer(tiny_model(trainable_stages=["layer3", "layer4"]), self.config)
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-3, 1e-3 * self.config.encoder_lr_scale])

    def test_loss_goes_down(self) -> None:
        model = tiny_model()
        optimizer = build_optimizer(model, self.config)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        device = torch.device("cpu")
        first = evaluate_model(model, [self.batch], device)["loss"]
        for _ in range(40):
            train_one_epoch(model, [self.batch], optimizer, device, scaler, amp=False)
        self.assertLess(evaluate_model(model, [self.batch], device)["loss"], 0.5 * first)

    def test_config_rejects_unknown_keys_and_stages(self) -> None:
        with self.assertRaises(ValueError):
            ColorizationConfig.from_dict({"learnig_rate": 0.1})
        with self.assertRaises(ValueError):
            ColorizationConfig(trainable_stages=["layer5"])


class TestMetrics(unittest.TestCase):
    def test_perfect_and_gray_predictions(self) -> None:
        _, ab, lightness = smooth_batch(16)
        perfect = image_scores(lightness, ab, ab)
        self.assertTrue(torch.allclose(perfect["mae"], torch.zeros(2), atol=1e-6))
        self.assertTrue(torch.all(perfect["psnr"] >= 99))
        gray = image_scores(lightness, torch.zeros_like(ab), ab)
        self.assertTrue(torch.all(gray["mae"] > 0) and torch.all(gray["psnr"] < 40))
        self.assertTrue(torch.allclose(gray["ab_l1"], ab.abs().flatten(1).mean(1)))

    def test_psnr_formula(self) -> None:
        _, ab, lightness = smooth_batch(8)
        scores = image_scores(lightness, torch.zeros_like(ab), ab)
        from src.colorization.metrics import rebuild_rgb
        mse = ((rebuild_rgb(lightness, torch.zeros_like(ab)) - rebuild_rgb(lightness, ab)) ** 2).flatten(1).mean(1)
        self.assertTrue(torch.allclose(scores["psnr"], 10 * torch.log10(1 / mse)))


if __name__ == "__main__":
    unittest.main()
