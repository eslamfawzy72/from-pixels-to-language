"""Decoders on random features (no download): shapes, attention, generation, and that they can learn."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from src.captioning.decoder import AttentionDecoder, ShowTellDecoder, build_decoder

VOCAB, REGIONS, FEATURES, PAD, START, END = 30, 49, 2048, 0, 1, 2


def batch(size: int = 4, length: int = 9):
    torch.manual_seed(0)
    features = torch.rand(size, REGIONS, FEATURES)
    words = torch.randint(4, VOCAB, (size, length))
    words[:, 0] = START
    words[:, -2] = END
    words[:, -1] = PAD
    return features, words[:, :-1], words[:, 1:]


class TestShapes(unittest.TestCase):
    def test_teacher_forcing_outputs(self) -> None:
        features, inputs, _ = batch()
        for name in ("lstm", "attention"):
            with self.subTest(name=name):
                decoder = build_decoder(name, VOCAB).eval()
                scores, alphas = decoder(features, inputs)
                self.assertEqual(tuple(scores.shape), (4, 8, VOCAB))
                if name == "lstm":
                    self.assertIsNone(alphas)
                else:
                    self.assertEqual(tuple(alphas.shape), (4, 8, REGIONS))
                    self.assertTrue(torch.allclose(alphas.sum(dim=2), torch.ones(4, 8), atol=1e-5))

    def test_same_shared_sizes(self) -> None:
        plain, attention = ShowTellDecoder(1112), AttentionDecoder(1112)
        for part in ("project", "embed", "init_h", "init_c", "out"):
            self.assertEqual(sum(p.numel() for p in getattr(plain, part).parameters()),
                             sum(p.numel() for p in getattr(attention, part).parameters()), part)
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertLess(count(plain), count(attention))

    def test_unknown_decoder(self) -> None:
        with self.assertRaises(ValueError):
            build_decoder("gru", VOCAB)


class TestGeneration(unittest.TestCase):
    def test_greedy_stops_and_pads_with_end(self) -> None:
        features, _, _ = batch(size=3)
        decoder = build_decoder("attention", VOCAB).eval()
        with torch.no_grad():
            decoder.out.bias.fill_(-10)
            decoder.out.bias[END] = 10  # makes <end> the best word at every step
        ids, alphas = decoder.greedy(features, START, END, max_length=12)
        self.assertEqual(ids.tolist(), [[END]] * 3)  # stops after one step when every caption has ended
        self.assertEqual(tuple(alphas.shape), (3, 1, REGIONS))

    def test_greedy_matches_teacher_forcing_on_its_own_words(self) -> None:
        features, _, _ = batch(size=2)
        decoder = build_decoder("lstm", VOCAB).eval()
        ids, _ = decoder.greedy(features, START, END, max_length=6)
        inputs = torch.cat([torch.full((2, 1), START), ids[:, :-1]], dim=1)
        scores, _ = decoder(features, inputs)
        self.assertTrue(torch.equal(scores.argmax(dim=2), ids))


class TestLearning(unittest.TestCase):
    def test_both_decoders_memorize_a_small_batch(self) -> None:
        features, inputs, targets = batch()
        loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
        for name in ("lstm", "attention"):
            with self.subTest(name=name):
                torch.manual_seed(0)
                decoder = build_decoder(name, VOCAB, dropout=0.0)
                optimizer = torch.optim.Adam(decoder.parameters(), lr=3e-3)
                losses = []
                for _ in range(60):
                    scores, _ = decoder(features, inputs)
                    loss = loss_fn(scores.reshape(-1, VOCAB), targets.reshape(-1))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                self.assertLess(losses[-1], 0.1 * losses[0])

    def test_padding_word_gets_no_update(self) -> None:
        features, inputs, targets = batch()
        decoder = build_decoder("attention", VOCAB)
        scores, _ = decoder(features, inputs)
        nn.CrossEntropyLoss(ignore_index=PAD)(scores.reshape(-1, VOCAB), targets.reshape(-1)).backward()
        self.assertEqual(decoder.embed.weight.grad[PAD].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
