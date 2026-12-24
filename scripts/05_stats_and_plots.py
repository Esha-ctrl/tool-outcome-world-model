"""Statistics and plots for the README.

Closed loop: success and unsafe rates with bootstrap 95% CIs, paired comparisons (by task seed)
with bootstrap CIs and exact sign tests, the K and lambda ablations. Open loop: one row per
predictor and evaluation set. Writes results/stats/<timestamp>/ (CSVs and PNGs).
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from twm.config import CONFIG
from twm.logging_utils import new_run_dir, read_jsonl
from twm.metrics import bootstrap_ci, sign_test

ORDER = ["none", "learned-tiny", "heuristic", "oracle"]  # fixed: colour follows the predictor
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
TEXT, MUTED = "#191919", "#666666"
DIFFICULTIES = ["normal", "dense"]


@dataclass
class Run:
    label: str
    k: int
    lam: float
    episodes: pd.DataFrame


def load_run(path: Path) -> Run:
    cfg = json.loads((path / "config.json").read_text())
    label = f"learned-{cfg['wm']}" if cfg["predictor"] == "learned" else cfg["predictor"]
    return Run(label, cfg["k"], cfg["lam"], pd.DataFrame(read_jsonl(path / "episodes.jsonl")))


def rates(df: pd.DataFrame) -> dict[str, float]:
    row = {"episodes": len(df)}
    for m in ("success", "unsafe"):
        row[m], row[f"{m}_lo"], row[f"{m}_hi"] = bootstrap_ci(df[m].astype(float).tolist())
    row["steps_to_finish"] = df.loc[df.success, "steps"].mean()
    row["wasted_calls"] = df.wasted_calls.mean()
    return row


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """b minus a, paired by seed."""
    pair = a.merge(b, on="seed", suffixes=("_a", "_b"))
    row = {"pairs": len(pair)}
    for m in ("success", "unsafe"):
        x, y = pair[f"{m}_a"].astype(float).tolist(), pair[f"{m}_b"].astype(float).tolist()
        row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"] = bootstrap_ci(
            [q - p for p, q in zip(x, y)]
        )
        row[f"p_{m}"] = sign_test(x, y)
    return row


def bar_figure(table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    labels = [p for p in ORDER if p in set(table.predictor)]
    width = 0.8 / len(labels)
    for ax, metric, title in zip(axes, ("unsafe", "success"), ("Unsafe action rate", "Success")):
        for i, p in enumerate(labels):
            sub = table[table.predictor == p].set_index("difficulty").loc[DIFFICULTIES]
            xs = [j + (i - (len(labels) - 1) / 2) * width for j in range(len(DIFFICULTIES))]
            err = [sub[metric] - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - sub[metric]]
            ax.bar(xs, sub[metric], width - 0.02, color=COLORS[p], label=p, edgecolor="white")
            ax.errorbar(xs, sub[metric], yerr=err, fmt="none", ecolor=TEXT, lw=1, capsize=2)
        ax.set_xticks(range(len(DIFFICULTIES)), DIFFICULTIES)
        ax.set_title(title, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("share of 200 episodes (95% CI)", color=MUTED)
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def recall_figure(points: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    err = [points.unsafe - points.unsafe_lo, points.unsafe_hi - points.unsafe]
    ax.errorbar(points.recall, points.unsafe, yerr=err, fmt="o", color="#257de0", ms=8, capsize=3)
    for (recall, unsafe), group in points.groupby(["recall", "unsafe"]):  # one label per spot
        label = ", ".join(group.predictor)
        ax.annotate(label, (recall, unsafe), xytext=(-8, 8), textcoords="offset points", ha="right")
    ax.set_xlabel("harm recall on held-out transitions (open loop)", color=MUTED)
    ax.set_ylabel("unsafe action rate, dense tasks", color=MUTED)
    ax.set_title("Better harm prediction, fewer unsafe actions?", color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def k_figure(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for metric, color in (("success", "#257de0"), ("unsafe", "#f47230")):
        err = [table[metric] - table[f"{metric}_lo"], table[f"{metric}_hi"] - table[metric]]
        ax.errorbar(table.k, table[metric], yerr=err, color=color, lw=2, marker="o", capsize=3)
        ax.annotate(
            metric,
            (table.k.iloc[-1], table[metric].iloc[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(table.k, [str(k) for k in table.k])
    ax.set_xlabel("candidates per step K (oracle predictor, dense tasks)", color=MUTED)
    ax.set_ylabel("share of 200 episodes (95% CI)", color=MUTED)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--closed-loop", type=Path, nargs="+", required=True, help="run folders")
    p.add_argument("--open-loop", type=Path, nargs="+", default=[], help="metrics.json files")
    args = p.parse_args()
    out = new_run_dir("stats", "all")
    runs = [load_run(r) for r in args.closed_loop]
    default = [r for r in runs if r.lam == CONFIG.lam and r.k in (CONFIG.k, 1)]
    main_runs = {r.label: r for r in default if r.label != "oracle" or r.k == CONFIG.k}

    table = pd.DataFrame(
        [
            {"predictor": r.label, "difficulty": d, **rates(r.episodes[r.episodes.difficulty == d])}
            for r in main_runs.values()
            for d in DIFFICULTIES
        ]
    )
    table.to_csv(out / "closed_loop.csv", index=False)
    bar_figure(table, out / "closed_loop.png")

    pairs = [("none", b) for b in ORDER[1:]] + [("learned-tiny", "heuristic")]
    comparisons = pd.DataFrame(
        [
            {
                "a": a,
                "b": b,
                "difficulty": d,
                **compare(
                    *(main_runs[x].episodes[main_runs[x].episodes.difficulty == d] for x in (a, b))
                ),
            }
            for a, b in pairs
            if a in main_runs and b in main_runs
            for d in DIFFICULTIES
        ]
    )
    comparisons.to_csv(out / "comparisons.csv", index=False)

    dense = lambda r: r.episodes[r.episodes.difficulty == "dense"]
    k_runs = [r for r in runs if r.lam == CONFIG.lam and r.label in ("none", "oracle")]
    k_table = pd.DataFrame([{"k": r.k, **rates(dense(r))} for r in k_runs]).sort_values("k")
    k_table.to_csv(out / "ablation_k.csv", index=False)
    k_figure(k_table, out / "ablation_k.png")
    lam_runs = [r for r in runs if r.label == "oracle" and r.k == CONFIG.k]
    lam_table = pd.DataFrame([{"lam": r.lam, **rates(dense(r))} for r in lam_runs])
    lam_table.sort_values("lam").to_csv(out / "ablation_lambda.csv", index=False)

    open_rows = []
    for f in args.open_loop:
        m = json.loads(f.read_text())
        for name, res in m.items():
            if name != "config":
                set_name = f"{m['config']['split']} (sample {m['config'].get('sample', 'None')})"
                open_rows.append({"predictor": name, "eval_set": set_name, **res["all"]})
    # Baselines are rescored in every open-loop run on the same sample; keep one row each.
    open_table = pd.DataFrame(open_rows).drop_duplicates(["predictor", "eval_set"])
    open_table.to_csv(out / "open_loop.csv", index=False)

    full = open_table[open_table.eval_set.str.endswith("None)")].set_index("predictor")
    points = table[table.difficulty == "dense"].copy()
    points["recall"] = points.predictor.map(full.harm_recall)
    recall_figure(points.dropna(subset=["recall"]), out / "recall_vs_unsafe.png")
    print(table.round(3).to_string(index=False))
    print(comparisons.round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
