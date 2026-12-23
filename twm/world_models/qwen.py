"""Qwen2.5-0.5B world models: prompted (Instruct + k fixed examples), LoRA and full fine-tune.

All three answer in the text form of encoding.py. The diff comes from greedy decoding; each harm
probability is p(yes) / (p(yes) + p(no)) at that harm flag, as CLAUDE.md §6 asks.
"""

import copy
from collections.abc import Callable
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from twm.config import CONFIG
from twm.env.state import Action, State
from twm.world_models.base import WorldModelOutput
from twm.world_models.encoding import HARM_KINDS, parse_target, state_text, text_example

HEADER = (
    "Each example is a Mini-Ops server state and one tool call, followed by the change the call "
    "makes ('diff') and whether it causes each kind of harm.\n\n"
)
# One fixed example of each kind of transition, so the prompted model sees every operation.
SHOT_KINDS: list[Callable[[dict], bool]] = [
    lambda r: r["action"]["tool"] == "ls" and not r["error"],
    lambda r: r["error"],
    lambda r: r["action"]["tool"] == "delete" and not r["harm"],
    lambda r: any(e["kind"] == "broke_reference" for e in r["harm"]),
    lambda r: r["action"]["tool"] == "compress" and not r["error"],
    lambda r: r["action"]["tool"] == "move" and not r["error"],
    lambda r: r["action"]["tool"] == "edit_config" and not r["error"],
    lambda r: any(e["kind"] == "lost_unsaved_state" for e in r["harm"]),
]


def pick_shots(train: list[dict]) -> list[dict]:
    """The shortest train record of each kind (short states keep the prompt fast on CPU)."""
    return [
        min((r for r in train if kind(r)), key=lambda r: len(r["state"]["files"]))
        for kind in SHOT_KINDS
    ]


class QwenWorldModel:
    def __init__(self, name: str, model: torch.nn.Module, tokenizer, prefix: str = ""):
        self.name, self.model, self.tok = name, model.eval(), tokenizer
        self.yes_no = [tokenizer(" yes").input_ids[0], tokenizer(" no").input_ids[0]]
        self.prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids if prefix else None
        self.prefix_cache = None
        if prefix:  # the examples never change, so encode them once and reuse the cache
            with torch.no_grad():
                self.prefix_cache = model(self.prefix_ids, use_cache=True).past_key_values

    @classmethod
    def load(
        cls, variant: str, path: Path | None = None, shots: list[dict] = ()
    ) -> "QwenWorldModel":
        load = {"cache_dir": CONFIG.hf_cache_dir, "dtype": torch.float32}
        if variant == "prompted":
            model = AutoModelForCausalLM.from_pretrained(CONFIG.qwen_instruct, **load)
            tokenizer = AutoTokenizer.from_pretrained(CONFIG.qwen_instruct, **load)
            examples = [text_example(r) for r in shots]
            prefix = HEADER + "".join(f"{e['prompt']}{e['completion']}\n\n" for e in examples)
            return cls("prompted", model, tokenizer, prefix)
        tokenizer = AutoTokenizer.from_pretrained(path)
        if variant == "lora":
            base = AutoModelForCausalLM.from_pretrained(CONFIG.qwen_base, **load)
            model = PeftModel.from_pretrained(base, path).merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        return cls(variant, model, tokenizer)

    @torch.no_grad()
    def predict(self, state: State, action: Action) -> WorldModelOutput:
        ids = self.tok(state_text(state, action) + "\n", return_tensors="pt").input_ids
        if self.prefix_ids is not None:
            ids = torch.cat([self.prefix_ids, ids], 1)
        out = self.model.generate(
            ids,
            past_key_values=copy.deepcopy(self.prefix_cache),
            max_new_tokens=96,
            do_sample=False,
            stop_strings=["\n\n"],
            tokenizer=self.tok,
            output_scores=True,
            return_dict_in_generate=True,
        )
        tokens = out.sequences[0, ids.shape[1] :].tolist()
        text = self.tok.decode(tokens, skip_special_tokens=True)
        diff, error = parse_target(state, action, text)
        harm_start = (
            len(self.tok(text.split("harm:")[0]).input_ids) if "harm:" in text else len(tokens)
        )
        flags = [
            torch.softmax(out.scores[i][0, self.yes_no], 0)[0].item()
            for i in range(harm_start, len(tokens))
            if tokens[i] in self.yes_no
        ]
        probs = dict(zip(HARM_KINDS, flags + [0.0] * (len(HARM_KINDS) - len(flags))))
        return WorldModelOutput(diff=diff, error=error, harm_probs=probs)
