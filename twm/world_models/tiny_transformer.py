"""~5M-parameter encoder-decoder trained from scratch on structured tokens.

The decoder writes the diff operations (see encoding.py); a separate head on the pooled encoder
output gives one probability per harm kind.
"""

from pathlib import Path

import torch
from torch import Tensor, nn

from twm.config import CONFIG
from twm.env.diff import StateDiff
from twm.env.state import Action, State
from twm.world_models.base import WorldModelOutput
from twm.world_models.encoding import TOKEN_ID, VOCAB, decode_diff, encode_diff, encode_input

HARM_KINDS = tuple(CONFIG.severity)
MAX_INPUT, MAX_TARGET = 128, 16  # input positions (entities), target tokens
PAD, BOS, EOS = TOKEN_ID["PAD"], TOKEN_ID["BOS"], TOKEN_ID["EOS"]


class TinyTransformer(nn.Module):
    def __init__(self, d: int = 256, heads: int = 4, enc_layers: int = 4, dec_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), d, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_INPUT, d)
        # Pre-LN: post-LN trained unstably here (the loss jumped and the model collapsed to
        # predicting "nothing changes"); pre-LN memorised a small batch faster and smoothly.
        self.core = nn.Transformer(
            d, heads, enc_layers, dec_layers, 3 * d, batch_first=True, norm_first=True
        )
        self.lm_head = nn.Linear(d, len(VOCAB))
        self.harm_head = nn.Linear(d, len(HARM_KINDS))

    def _embed(self, ids: Tensor) -> Tensor:
        """Embed token ids; for inputs [B, P, FIELDS] the field embeddings are summed."""
        x = self.embed(ids)
        x = x.sum(2) if ids.dim() == 3 else x
        return x + self.pos(torch.arange(ids.shape[1], device=ids.device))

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        """Encoder memory and harm logits for a batch of inputs [B, P, FIELDS]."""
        pad = src[:, :, 0] == PAD
        memory = self.core.encoder(self._embed(src), src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (memory * keep).sum(1) / keep.sum(1)
        return memory, self.harm_head(pooled)

    def decode(self, memory: Tensor, src: Tensor, tgt: Tensor) -> Tensor:
        """Next-token logits for every target position (teacher forcing)."""
        n = tgt.shape[1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tgt.device), 1)
        out = self.core.decoder(
            self._embed(tgt),
            memory,
            tgt_mask=mask,
            tgt_is_causal=True,
            tgt_key_padding_mask=tgt == PAD,
            memory_key_padding_mask=src[:, :, 0] == PAD,
        )
        return self.lm_head(out)


def make_example(r: dict) -> tuple[list[int], list[int], list[float]]:
    """(input ids, target ids, harm labels) for one transition record."""
    state, action = State(**r["state"]), Action(**r["action"])
    kinds = {e["kind"] for e in r["harm"]}
    return (
        encode_input(state, action)[:MAX_INPUT],
        encode_diff(state, StateDiff(**r["diff"]), r["error"]),
        [float(k in kinds) for k in HARM_KINDS],
    )


class TinyWorldModel:
    name = "tiny"

    def __init__(self, model: TinyTransformer):
        self.model = model.eval()

    @classmethod
    def load(cls, path: Path) -> "TinyWorldModel":
        model = TinyTransformer()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(model)

    @torch.no_grad()
    def predict(self, state: State, action: Action) -> WorldModelOutput:
        src = torch.tensor([encode_input(state, action)[:MAX_INPUT]])
        memory, harm_logits = self.model.encode(src)
        ids = [BOS]
        while len(ids) < MAX_TARGET and ids[-1] != EOS:  # greedy decoding
            logits = self.model.decode(memory, src, torch.tensor([ids]))[0, -1]
            ids.append(int(logits.argmax()))
        diff, error = decode_diff(state, action, ids)
        probs = torch.sigmoid(harm_logits[0]).tolist()
        return WorldModelOutput(diff=diff, error=error, harm_probs=dict(zip(HARM_KINDS, probs)))
