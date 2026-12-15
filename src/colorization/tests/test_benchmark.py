"""The open-source colorization benchmark (Zhang et al. 2016), on random weights: no download needed."""

import unittest

import torch

from src.colorization.benchmark import ECCV16Colorizer, eccv16_predict_ab


class ECCV16Test(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = ECCV16Colorizer().eval()

    def test_output_has_input_size_and_two_channels(self) -> None:
        with torch.no_grad():
            ab = self.model(torch.rand(2, 1, 256, 256) * 100)
        self.assertEqual(tuple(ab.shape), (2, 2, 256, 256))

    def test_predict_ab_matches_our_format(self) -> None:
        """224 x 224 L in, 224 x 224 ab / AB_SCALE out, within [-1, 1] like our model's tanh output."""
        with torch.no_grad():
            ab = eccv16_predict_ab(self.model, torch.rand(3, 1, 224, 224) * 100)
        self.assertEqual(tuple(ab.shape), (3, 2, 224, 224))
        self.assertLessEqual(float(ab.abs().max()), 1.0)

    def test_layer_names_match_the_released_weights(self) -> None:
        names = {key.split(".")[0] for key in self.model.state_dict()}
        self.assertEqual(names, {f"model{i}" for i in range(1, 9)} | {"model_out"})


if __name__ == "__main__":
    unittest.main()
