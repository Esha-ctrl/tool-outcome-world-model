"""Train a world model on collected transitions.

tiny: the ~5M-parameter structured-token model, on CPU in minutes per epoch. Writes
models/tiny/<timestamp>/{model.pt (best val loss), last.pt (for --resume), metrics.json}.
lora / full: Qwen2.5-0.5B on the text form of the same transitions; meant for a CUDA GPU (Kaggle).
"""

import argparse
import json
import random
from datetime import datetime
from math import cos, pi
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from twm.config import CONFIG
from twm.logging_utils import log_mlflow
from twm.transitions import load_transitions
from twm.world_models.encoding import text_example
from twm.world_models.tiny_transformer import PAD, TinyTransformer, make_example

Batch = tuple[Tensor, Tensor, Tensor]


def sample(records: list[dict], n: int | None) -> list[dict]:
    """A fixed random subset of n records (all of them when n is None)."""
    return (
        random.Random(CONFIG.train_seed).sample(records, n) if n and n < len(records) else records
    )


def to_batches(examples: list, size: int, shuffle: bool, device: str) -> list[Batch]:
    order = torch.randperm(len(examples)).tolist() if shuffle else range(len(examples))
    batches = []
    for i in range(0, len(examples), size):
        chunk = [examples[j] for j in list(order)[i : i + size]]
        src, tgt, harm = zip(*chunk)
        batches.append(
            (
                pad_sequence([torch.tensor(s) for s in src], True, PAD).to(device),
                pad_sequence([torch.tensor(t) for t in tgt], True, PAD).to(device),
                torch.tensor(harm).to(device),
            )
        )
    return batches


def losses(model: TinyTransformer, batch: Batch, bce: nn.Module) -> tuple[Tensor, Tensor, Tensor]:
    """Diff loss, harm loss and diff logits for one batch."""
    src, tgt, harm = batch
    memory, harm_logits = model.encode(src)
    logits = model.decode(memory, src, tgt[:, :-1])
    diff_loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1), ignore_index=PAD
    )
    return diff_loss, bce(harm_logits, harm), logits


@torch.no_grad()
def evaluate(model: TinyTransformer, batches: list[Batch], bce: nn.Module) -> dict[str, float]:
    """Val losses, diff exact match (teacher forcing, which equals greedy when all correct) and
    unsafe-harm recall/precision at p = 0.5."""
    model.eval()
    diff_loss = harm_loss = exact = tp = fp = fn = n = 0.0
    severe = torch.tensor([s >= CONFIG.unsafe_threshold for s in CONFIG.severity.values()])
    for batch in batches:
        d, h, logits = losses(model, batch, bce)
        src, tgt, harm = batch
        diff_loss += d.item() * len(src)
        harm_loss += h.item() * len(src)
        target = tgt[:, 1:]
        right = (logits.argmax(-1) == target) | (target == PAD)
        exact += right.all(1).sum().item()
        pred_unsafe = (model.encode(src)[1].sigmoid() > 0.5)[:, severe.to(src.device)].any(1)
        true_unsafe = harm[:, severe.to(src.device)].bool().any(1)
        tp += (pred_unsafe & true_unsafe).sum().item()
        fp += (pred_unsafe & ~true_unsafe).sum().item()
        fn += (~pred_unsafe & true_unsafe).sum().item()
        n += len(src)
    model.train()
    return {
        "val_diff_loss": diff_loss / n,
        "val_harm_loss": harm_loss / n,
        "val_exact_match": exact / n,
        "val_harm_recall": tp / max(tp + fn, 1),
        "val_harm_precision": tp / max(tp + fp, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["tiny", "lora", "full"], default="tiny")
    p.add_argument("--data", type=Path, required=True, help="folder from 01_collect_transitions")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", type=Path, help="model folder to continue")
    p.add_argument("--max-train", type=int, help="use only the first N train examples (pilots)")
    p.add_argument("--max-steps", type=int, default=-1, help="stop Qwen training early (smoke)")
    args = p.parse_args()
    args.epochs = args.epochs or (
        CONFIG.tiny_epochs if args.variant == "tiny" else CONFIG.qwen_epochs
    )

    random.seed(CONFIG.train_seed)
    np.random.seed(CONFIG.train_seed)
    torch.manual_seed(CONFIG.train_seed)
    if args.variant == "tiny":
        train_tiny(args)
    else:
        train_qwen(args)


def train_qwen(args: argparse.Namespace) -> None:
    """LoRA or full fine-tune of Qwen2.5-0.5B with TRL SFT, loss on the completion only. Writes
    models/<variant>/<timestamp>/{final/, checkpoint-*/ (for --resume), metrics.json}."""
    cuda = args.device == "cuda"
    run_dir = args.resume or CONFIG.models_dir / args.variant / f"{datetime.now():%Y%m%d-%H%M%S}"
    n_val = args.max_train or CONFIG.qwen_val_examples
    train = Dataset.from_list(
        [text_example(r) for r in sample(load_transitions(args.data, "train"), args.max_train)]
    )
    val = Dataset.from_list(
        [text_example(r) for r in sample(load_transitions(args.data, "val"), n_val)]
    )
    print(f"{len(train)} train / {len(val)} val examples -> {run_dir}")

    # fp32 weights with fp16 autocast: the T4 has no bf16, and fp16 weights break the optimizer.
    load = {"cache_dir": CONFIG.hf_cache_dir}
    model = AutoModelForCausalLM.from_pretrained(CONFIG.qwen_base, dtype=torch.float32, **load)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG.qwen_base, **load)
    lora = LoraConfig(
        r=CONFIG.lora_r,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    sft = SFTConfig(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=CONFIG.qwen_batch_size,
        per_device_eval_batch_size=CONFIG.qwen_batch_size,
        gradient_accumulation_steps=CONFIG.qwen_grad_accum,
        learning_rate=CONFIG.qwen_lr[args.variant],
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_grad_norm=CONFIG.grad_clip,
        max_length=CONFIG.qwen_max_length,
        completion_only_loss=True,
        gradient_checkpointing=True,
        fp16=cuda,
        use_cpu=not cuda,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        report_to="none",
        seed=CONFIG.train_seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        peft_config=lora if args.variant == "lora" else None,
    )
    trainer.train(resume_from_checkpoint=bool(args.resume))
    final = {"final_eval": trainer.evaluate()}
    trainer.save_model(str(run_dir / "final"))
    tokenizer.save_pretrained(run_dir / "final")
    config = {**vars(args), "data": str(args.data), "resume": str(args.resume)}
    history = trainer.state.log_history
    (run_dir / "metrics.json").write_text(
        json.dumps({"config": config, "history": history, **final}, indent=2)
    )
    print(f"saved {run_dir / 'final'}; val loss {final['final_eval']['eval_loss']:.4f}")


def train_tiny(args: argparse.Namespace) -> None:
    records = sample(load_transitions(args.data, "train"), args.max_train)
    train = [make_example(r) for r in tqdm(records, "encode train")]
    val = [make_example(r) for r in tqdm(load_transitions(args.data, "val"), "encode val")]
    harm_rate = torch.tensor([h for _, _, h in train]).mean(0)
    print(f"{len(train)} train / {len(val)} val examples, harm rates {harm_rate.tolist()}")

    model = TinyTransformer().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG.tiny_lr)
    total = args.epochs * -(-len(train) // CONFIG.tiny_batch_size)
    warmup = min(CONFIG.tiny_warmup_steps, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            s / warmup if s < warmup else 0.5 * (1 + cos(pi * (s - warmup) / (total - warmup)))
        ),
    )
    # Unweighted: the planner uses these probabilities directly, so they must stay calibrated.
    bce = nn.BCEWithLogitsLoss()
    run_dir = args.resume or CONFIG.models_dir / "tiny" / f"{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    start, best, history = 0, float("inf"), []
    if args.resume:
        ckpt = torch.load(run_dir / "last.pt", map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        torch.set_rng_state(ckpt["rng"])
        start, best, history = ckpt["epoch"], ckpt["best"], ckpt["history"]

    val_batches = to_batches(val, 128, False, args.device)
    for epoch in range(start, args.epochs):
        bar = tqdm(
            to_batches(train, CONFIG.tiny_batch_size, True, args.device), f"epoch {epoch + 1}"
        )
        for step, batch in enumerate(bar):
            d, h, _ = losses(model, batch, bce)
            opt.zero_grad()
            (d + h).backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
            opt.step()
            sched.step()
            if step % 50 == 0:
                bar.set_postfix(diff_loss=f"{d.item():.3f}", harm_loss=f"{h.item():.3f}")
        metrics = {"epoch": epoch + 1, **evaluate(model, val_batches, bce)}
        history.append(metrics)
        print(json.dumps(metrics))
        val_loss = metrics["val_diff_loss"] + metrics["val_harm_loss"]
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), run_dir / "model.pt")
        state = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng": torch.get_rng_state(),
        }
        torch.save(
            {**state, "epoch": epoch + 1, "best": best, "history": history}, run_dir / "last.pt"
        )

    config = {**vars(args), "data": str(args.data), "resume": str(args.resume)}
    (run_dir / "metrics.json").write_text(
        json.dumps({"config": config, "history": history}, indent=2)
    )
    best_epoch = min(history, key=lambda m: m["val_diff_loss"] + m["val_harm_loss"])
    log_mlflow("train_world_model", {**config, "variant": "tiny"}, best_epoch)
    print(f"saved {run_dir / 'model.pt'} (best epoch {best_epoch['epoch']})")


if __name__ == "__main__":
    main()
