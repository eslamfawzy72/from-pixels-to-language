"""Step 5a of captioning: generate captions from a trained decoder.

Greedy (decoder.greedy): at every step take the single most likely word. Fast, but one early
mistake cannot be undone.

Beam search (beam_search): keep the ``beam_size`` most likely partial captions at every step.
Each partial caption is extended by every word; the best ``beam_size`` of all extensions survive.
A caption that reaches <end> is finished. Scores are summed log-probabilities, so a longer caption
always has a lower raw score; to compare finished captions of different lengths the score is
divided by length ** length_penalty (0: no correction, 1: average log-probability per word).
beam_size = 1 gives exactly the greedy caption.
"""

from __future__ import annotations

from typing import Optional

import torch

from src.captioning.decoder import CaptionDecoder


def _select(state: dict[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Keep the given beams (rows) of every state tensor (all are batch-first)."""
    return {name: value.index_select(0, rows) for name, value in state.items()}


@torch.no_grad()
def beam_search(decoder: CaptionDecoder, features: torch.Tensor, start_id: int, end_id: int, beam_size: int = 3,
                max_length: int = 31, length_penalty: float = 0.7
                ) -> tuple[list[int], Optional[torch.Tensor]]:
    """Beam search for ONE image. features [regions, channels].

    Returns the word ids of the best caption (ending with <end> when it finished) and its attention
    weights [steps, regions] (None for the plain LSTM).
    """
    decoder.eval()
    state = decoder.init_state(features.unsqueeze(0))
    words = torch.tensor([start_id], device=features.device)
    scores = torch.zeros(1, device=features.device)                 # summed log-probabilities per beam
    sequences: list[list[int]] = [[]]
    attentions: list[list[torch.Tensor]] = [[]]
    finished: list[tuple[float, list[int], list[torch.Tensor]]] = []

    for _ in range(max_length):
        logits, state, alpha = decoder.step(words, state)
        log_probs = torch.log_softmax(logits.float(), dim=1)        # [beams, vocab]
        candidates = (scores.unsqueeze(1) + log_probs).flatten()     # every beam x every word
        top_scores, top = candidates.topk(min(beam_size, len(candidates)))
        vocab_size = log_probs.shape[1]
        beams, next_words = top // vocab_size, top % vocab_size

        keep = []
        for score, beam, word in zip(top_scores.tolist(), beams.tolist(), next_words.tolist()):
            sequence = sequences[beam] + [word]
            attention = attentions[beam] + ([alpha[beam]] if alpha is not None else [])
            if word == end_id:
                finished.append((score / len(sequence) ** length_penalty, sequence, attention))
            else:
                keep.append((score, beam, sequence, attention))
        if len(finished) >= beam_size or not keep:
            break
        rows = torch.tensor([beam for _, beam, _, _ in keep], device=features.device)
        state = _select(state, rows)
        scores = torch.tensor([score for score, _, _, _ in keep], device=features.device)
        words = torch.tensor([sequence[-1] for _, _, sequence, _ in keep], device=features.device)
        sequences = [sequence for _, _, sequence, _ in keep]
        attentions = [attention for _, _, _, attention in keep]

    if not finished:  # nothing reached <end> within max_length: take the best unfinished caption
        finished = [(score / len(seq) ** length_penalty, seq, att)
                    for score, seq, att in zip(scores.tolist(), sequences, attentions)]
    _, best, attention = max(finished, key=lambda item: item[0])
    return best, (torch.stack(attention) if attention else None)


@torch.no_grad()
def generate_captions(decoder: CaptionDecoder, features: torch.Tensor, start_id: int, end_id: int,
                      beam_size: int = 1, batch_size: int = 128, max_length: int = 31,
                      device: torch.device | str = "cpu") -> list[list[int]]:
    """Word ids of a caption for every image of features [N, regions, channels].

    beam_size 1 runs greedy decoding in batches; larger beams run one image at a time.
    """
    decoder = decoder.to(device).eval()
    results: list[list[int]] = []
    if beam_size == 1:
        for start in range(0, len(features), batch_size):
            ids, _ = decoder.greedy(features[start:start + batch_size].float().to(device), start_id, end_id,
                                    max_length)
            results.extend(ids.tolist())
    else:
        for image in features:
            ids, _ = beam_search(decoder, image.float().to(device), start_id, end_id, beam_size, max_length)
            results.append(ids)
    return results
