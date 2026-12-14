"""Caption datasets on fake features and fake descriptions (no download)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.captioning.dataset import CaptionEvalDataset, CaptionTrainDataset, caption_dataset, caption_loader
from src.captioning.features import save_features
from src.data.captions import Vocabulary

DESCRIPTIONS = [
    "This bird is brown with a lighter brown crest.\nA small bird.\nthis bird is brown with a lighter brown crest",
    "a red bird with black wings\nbird\n",
    "a grey bird with a long tail and a white belly",
]
SPEC = {"model_name": "fake", "num_classes": 1, "model_kwargs": {}}


def fake_features(rows: int) -> torch.Tensor:
    return torch.arange(rows * 4 * 3, dtype=torch.float16).view(rows, 4, 3)  # 4 regions, 3 channels


class TestTrainDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = Vocabulary(["bird", "a", "brown", "with", "this", "is", "red", "black", "wings", "grey"])
        self.dataset = CaptionTrainDataset(fake_features(3), DESCRIPTIONS, self.vocab, max_length=8)

    def test_one_item_per_kept_caption(self) -> None:
        # photo 0: 1 kept (the 3rd line duplicates the 1st after cleaning; "A small bird." has 3 words: kept)
        # -> 2; photo 1: "bird" is too short -> 1; photo 2: 1
        self.assertEqual(len(self.dataset), 4)
        self.assertEqual(self.dataset.rows.tolist(), [0, 0, 1, 2])

    def test_inputs_and_targets_are_shifted_by_one(self) -> None:
        features, inputs, targets = self.dataset[0]
        self.assertEqual(tuple(features.shape), (4, 3))
        self.assertEqual(features.dtype, torch.float32)
        self.assertTrue(torch.equal(features, fake_features(3)[0].float()))
        self.assertEqual(len(inputs), 7)
        self.assertTrue(torch.equal(inputs[1:], targets[:-1]))  # same caption, one step apart
        self.assertEqual(inputs[0].item(), self.vocab.start_id)
        words = [self.vocab.itos[i] for i in targets.tolist()]
        self.assertEqual(words, ["this", "bird", "is", "brown", "with", "a", "<end>"])  # cut to max_length

    def test_items_of_the_same_photo_share_its_features(self) -> None:
        self.assertTrue(torch.equal(self.dataset[0][0], self.dataset[1][0]))
        self.assertFalse(torch.equal(self.dataset[0][0], self.dataset[2][0]))

    def test_loader_batches(self) -> None:
        features, inputs, targets = next(iter(caption_loader(self.dataset, batch_size=3, shuffle=True)))
        self.assertEqual((tuple(features.shape), tuple(inputs.shape), tuple(targets.shape)),
                         ((3, 4, 3), (3, 7), (3, 7)))

    def test_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            CaptionTrainDataset(fake_features(2), DESCRIPTIONS, self.vocab)


class TestEvalDataset(unittest.TestCase):
    def test_references_are_cleaned_but_not_filtered(self) -> None:
        dataset = CaptionEvalDataset(fake_features(3), DESCRIPTIONS)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.references[0], ["this bird is brown with a lighter brown crest", "a small bird",
                                                 "this bird is brown with a lighter brown crest"])
        self.assertEqual(dataset.references[1], ["a red bird with black wings", "bird"])  # short one kept
        features, row = dataset[2]
        self.assertEqual((tuple(features.shape), row), ((4, 3), 2))


class TestFromFeatureFiles(unittest.TestCase):
    def test_rows_are_matched_to_their_photos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # train.pt holds photos 2 and 0 of the "train" split, in that order
            save_features(Path(tmp) / "train.pt", fake_features(2), [2, 0], "train", 64, SPEC, (2, 2))
            save_features(Path(tmp) / "test.pt", fake_features(1), [0], "test", 64, SPEC, (2, 2))
            descriptions = {"train": DESCRIPTIONS, "test": ["a black bird with a short beak"]}
            vocab = Vocabulary(["a", "grey", "bird", "this"])
            train = caption_dataset("train", tmp, vocab, descriptions)
            self.assertEqual(train.rows.tolist(), [0, 1, 1])  # row 0 = photo 2 (1 caption), row 1 = photo 0 (2)
            self.assertEqual(train.indices, [2, 0])
            self.assertEqual(vocab.decode(train.ids[0].tolist()),
                             "a grey bird <unk> a <unk> <unk> <unk> a <unk> <unk>")  # photo 2, unknown words
            test = caption_dataset("test", tmp, vocab, descriptions)
            self.assertEqual(test.references, [["a black bird with a short beak"]])
            test_pairs = caption_dataset("test", tmp, vocab, descriptions, pairs=True)  # e.g. validation loss
            self.assertEqual((len(test_pairs), test_pairs.rows.tolist()), (1, [0]))


if __name__ == "__main__":
    unittest.main()
