"""Step 3 of captioning: the decoders that turn an image's features into words.

Both decoders write one word per step, built from PyTorch layers (nn.Embedding, nn.LSTMCell,
nn.Linear). At every step the LSTM keeps a memory (h, c) of what it has written and outputs a
score for every vocabulary word; softmax turns the scores into next-word probabilities.

Shared pieces (same sizes in both, so the comparison is fair):
    projection  2048 -> 512 + ReLU   maps the frozen encoder's latent space into the decoder's
    embedding   word id -> 256 numbers
    init h, c   from the average of the projected regions: the LSTM knows the image before writing
    LSTM cell   hidden size 512
    output      512 -> vocabulary size (one score per word)

ShowTellDecoder ("Show and Tell", Vinyals et al. 2015), the baseline:
    the image enters only through the initial memory; each step sees only the previous word.

AttentionDecoder ("Show, Attend and Tell", Xu et al. 2015), the main model. At every step:
    e_i   = v . tanh(W_f f_i + W_h h)       score each of the 49 regions against the memory
    alpha = softmax(e)                      attention weights over the regions (sum to 1)
    z     = sum_i alpha_i f_i               context: mostly the regions being looked at
    z     = sigmoid(W_b h) * z              gate: less image for words like "a", "with"
    h, c  = LSTMCell([embed(word); z], (h, c))
alpha is returned for every step: it is the attention map shown in the report.

Training uses teacher forcing: ``forward(features, inputs)`` runs the steps with the true previous
words and returns the scores of every position. Generation (``greedy``) feeds back its own
best word, starting from <start>, until <end>.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

FEATURE_DIM = 2048   # channels of the encoder's layer4 (ResNet-50)
PROJECT_DIM = 512    # encoder features after the projection
EMBED_DIM = 256
HIDDEN_DIM = 512
ATTENTION_DIM = 256
DROPOUT = 0.5

State = dict[str, torch.Tensor]


class CaptionDecoder(nn.Module):
    """Shared parts and the step loop. Subclasses define ``cell`` and ``step``."""

    uses_attention = False

    def __init__(self, vocab_size: int, feature_dim: int = FEATURE_DIM, project_dim: int = PROJECT_DIM,
                 embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT,
                 pad_id: int = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.project = nn.Sequential(nn.Linear(feature_dim, project_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.init_h = nn.Linear(project_dim, hidden_dim)
        self.init_c = nn.Linear(project_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, features: torch.Tensor) -> State:
        """features [B, regions, feature_dim] -> projected regions and the initial memory (h, c)."""
        regions = self.project(features)          # [B, R, P]
        mean = regions.mean(dim=1)                # [B, P]: the whole image
        return {"regions": regions, "h": torch.tanh(self.init_h(mean)), "c": torch.tanh(self.init_c(mean))}

    def step(self, words: torch.Tensor, state: State) -> tuple[torch.Tensor, State, Optional[torch.Tensor]]:
        """One word for every image: words [B] -> scores [B, vocab], new state, attention [B, R] or None."""
        raise NotImplementedError

    def forward(self, features: torch.Tensor, inputs: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Teacher forcing: inputs [B, T] (true previous words) -> scores [B, T, vocab], attention [B, T, R]."""
        state = self.init_state(features)
        scores, alphas = [], []
        for t in range(inputs.shape[1]):
            step_scores, state, alpha = self.step(inputs[:, t], state)
            scores.append(step_scores)
            if alpha is not None:
                alphas.append(alpha)
        return torch.stack(scores, dim=1), (torch.stack(alphas, dim=1) if alphas else None)

    @torch.no_grad()
    def greedy(self, features: torch.Tensor, start_id: int, end_id: int, max_length: int = 31
               ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Generate by always taking the highest-scoring word. Returns ids [B, <= max_length] (no <start>)
        and the attention of every generated word [B, T, R] (None for the plain LSTM)."""
        state = self.init_state(features)
        words = torch.full((len(features),), start_id, dtype=torch.long, device=features.device)
        finished = torch.zeros(len(features), dtype=torch.bool, device=features.device)
        ids, alphas = [], []
        for _ in range(max_length):
            scores, state, alpha = self.step(words, state)
            words = scores.argmax(dim=1)
            words = torch.where(finished, torch.full_like(words, end_id), words)  # keep <end> after the end
            ids.append(words)
            if alpha is not None:
                alphas.append(alpha)
            finished |= words == end_id
            if finished.all():
                break
        return torch.stack(ids, dim=1), (torch.stack(alphas, dim=1) if alphas else None)


class ShowTellDecoder(CaptionDecoder):
    """Plain LSTM: the image only sets the initial memory."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, **kwargs) -> None:
        super().__init__(vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, **kwargs)
        self.cell = nn.LSTMCell(embed_dim, hidden_dim)

    def step(self, words, state):
        h, c = self.cell(self.embed(words), (state["h"], state["c"]))
        return self.out(self.dropout(h)), {**state, "h": h, "c": c}, None


class AttentionDecoder(CaptionDecoder):
    """LSTM with soft (additive) attention over the image regions at every step."""

    uses_attention = True

    def __init__(self, vocab_size: int, project_dim: int = PROJECT_DIM, embed_dim: int = EMBED_DIM,
                 hidden_dim: int = HIDDEN_DIM, attention_dim: int = ATTENTION_DIM, **kwargs) -> None:
        super().__init__(vocab_size, project_dim=project_dim, embed_dim=embed_dim, hidden_dim=hidden_dim, **kwargs)
        self.attend_regions = nn.Linear(project_dim, attention_dim)   # W_f
        self.attend_memory = nn.Linear(hidden_dim, attention_dim)     # W_h
        self.attend_score = nn.Linear(attention_dim, 1)               # v
        self.gate = nn.Linear(hidden_dim, project_dim)                # W_b
        self.cell = nn.LSTMCell(embed_dim + project_dim, hidden_dim)

    def init_state(self, features):
        state = super().init_state(features)
        state["keys"] = self.attend_regions(state["regions"])  # W_f f_i: the same at every step, so computed once
        return state

    def step(self, words, state):
        h, c = state["h"], state["c"]
        scores = self.attend_score(torch.tanh(state["keys"] + self.attend_memory(h).unsqueeze(1))).squeeze(2)
        alpha = torch.softmax(scores, dim=1)                                   # [B, R]
        context = (alpha.unsqueeze(2) * state["regions"]).sum(dim=1)           # [B, P]
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.cell(torch.cat([self.embed(words), context], dim=1), (h, c))
        return self.out(self.dropout(h)), {**state, "h": h, "c": c}, alpha


DECODERS = {"lstm": ShowTellDecoder, "attention": AttentionDecoder}


def build_decoder(name: str, vocab_size: int, **kwargs) -> CaptionDecoder:
    """``"lstm"`` (plain, baseline) or ``"attention"``."""
    if name not in DECODERS:
        raise ValueError(f"Unknown decoder {name!r}; choose from {', '.join(DECODERS)}")
    return DECODERS[name](vocab_size, **kwargs)
