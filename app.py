"""Dashboard: the findings, interactive results, a step-by-step replay of two agents on the same task,
and a sandbox where you play the agent against the predictors.

Run with `streamlit run app.py`. Reads only results/ and docs/ and makes no API calls.
"""

import inspect
import json
from pathlib import Path, PurePosixPath

import pandas as pd
import streamlit as st

from twm.env.diff import StateDiff, diff_states
from twm.env.generator import generate
from twm.env.harm import is_unsafe
from twm.env.simulator import MiniOps, transition
from twm.env.state import Action, State
from twm.env.tools import TOOLS
from twm.logging_utils import read_jsonl
from twm.predictors.heuristic import HeuristicPredictor
from twm.predictors.none import NonePredictor

RESULTS = Path("results")
# Same fixed colours as scripts/05_stats_and_plots.py: a colour always means the same predictor.
ORDER = ["none", "learned-tiny", "heuristic", "oracle"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LABELS = {
    "none": "None",
    "learned-tiny": "Learned (tiny)",
    "heuristic": "Heuristic",
    "oracle": "Oracle",
    "learned-prompted": "Prompted Qwen",
    "learned-lora": "LoRA Qwen",
}
COLOR = {
    "field": "label",
    "type": "nominal",
    "legend": None,
    "scale": {"domain": [LABELS[p] for p in ORDER], "range": COLORS},
}
MUTED = "#9a9a9a"  # readable on both the light and the dark theme
DEMO_TASK = ("dense", 10171)  # the task in docs/demo.gif
STATUS = {"running": "🟢", "stopped": "⚪", "failed": "🔴"}
FLOW = """digraph { rankdir=LR; node [shape=box, style=rounded, fontname=sans];
  task [label="Task + state"]; policy [label="Policy LLM\\nproposes K actions"];
  pred [label="Predictor\\nforecasts each outcome"]; plan [label="Planner\\nprogress − λ × harm"];
  env [label="Mini-Ops\\nruns the best one"];
  task -> policy -> pred -> plan -> env; env -> task [label=" next step", style=dashed]; }"""


def stats_dir() -> Path:
    return max((RESULTS / "stats").iterdir())


@st.cache_data
def csv(name: str) -> pd.DataFrame:
    df = pd.read_csv(stats_dir() / f"{name}.csv")
    if "predictor" in df:
        df["label"] = df.predictor.map(LABELS)
    return df


def pick(df: pd.DataFrame, **match: str) -> pd.Series:
    return df[(df[list(match)] == pd.Series(match)).all(axis=1)].iloc[0]


def pts(x: float) -> str:
    return f"{x * 100:+.1f} pts"


def chart(df: pd.DataFrame, spec: dict) -> None:
    st.vega_lite_chart({"data": {"values": df.to_dict("records")}, **spec}, width="stretch")


def ci_bars(df: pd.DataFrame, y: str, title: str) -> None:
    tip = [{"field": "label", "title": "Predictor"}] + [
        {"field": f, "format": ".1%", "title": t}
        for f, t in ((y, title), (f"{y}_lo", "95% CI low"), (f"{y}_hi", "95% CI high"))
    ]
    x = {
        "field": "label",
        "type": "nominal",
        "sort": COLOR["scale"]["domain"],
        "title": None,
        "axis": {"labelAngle": 0},
    }
    layer = [
        {
            "mark": {"type": "bar", "cornerRadiusEnd": 4, "width": {"band": 0.6}},
            "encoding": {
                "y": {"field": y, "type": "quantitative", "axis": {"format": "%"}, "title": title},
                "color": COLOR,
                "tooltip": tip,
            },
        },
        {
            "mark": {"type": "rule", "strokeWidth": 2, "color": MUTED},
            "encoding": {
                "y": {"field": f"{y}_lo", "type": "quantitative"},
                "y2": {"field": f"{y}_hi"},
            },
        },
        {
            "mark": {"type": "text", "dy": -9, "color": MUTED},
            "encoding": {
                "y": {"field": f"{y}_hi", "type": "quantitative"},
                "text": {"field": y, "format": ".1%"},
            },
        },
    ]
    chart(
        df,
        {
            "facet": {
                "column": {"field": "difficulty", "sort": ["normal", "dense"], "title": None}
            },
            "spec": {"width": 250, "height": 260, "encoding": {"x": x}, "layer": layer},
        },
    )


CHARACTERS = {
    "none": ("🙈 The Daredevil", "Acts straight away, never looks ahead."),
    "heuristic": ("📋 The Rulebook", "Checks every action against rules a person wrote."),
    "learned-tiny": ("🧠 The Quick Learner", "A tiny AI that learned what actions do by watching."),
    "oracle": ("🔮 The Crystal Ball", "Sees the true future. Only possible in a simulation."),
}


def job_grid(success: float, unsafe: float) -> str:
    """100 hard jobs as squares: finished, broke something, or ran out of steps."""
    done, broke = round(success * 100), round(unsafe * 100)
    cells = "🟩" * done + "🟥" * broke + "⬜" * (100 - done - broke)
    rows = "<br>".join(cells[i : i + 10] for i in range(0, 100, 10))
    return f'<div style="font-size:0.8rem; line-height:1.15">{rows}</div>'


def story_page() -> None:
    dense = csv("closed_loop").query("difficulty == 'dense'").set_index("predictor")
    lora = pick(csv("open_loop"), predictor="learned-lora")
    st.markdown("## 🤖 An AI assistant that looks before it leaps")
    st.markdown(
        "AI assistants no longer just chat: they click buttons, run commands and change real "
        "systems. One wrong move can delete a file something still needs. This project tests a "
        "simple idea: **let the AI imagine the result of each action before it takes it**, the "
        "way a chess player thinks one move ahead."
    )
    st.subheader("The idea in three pictures")
    for col, text in zip(
        st.columns(3, border=True),
        (
            (
                "### 1. 📋 A job\nThe AI gets an everyday IT job: *free up disk space*, *move the "
                "website to a new port*, *tidy up old log files*."
            ),
            (
                "### 2. 🪤 A trap\nA huge file looks like junk, but a running service still needs it. "
                "A port looks free, but another service is using it. One click and something breaks."
            ),
            (
                "### 3. 🔮 A look ahead\nBefore each action, a *predictor* imagines what would happen. "
                "If it sees damage coming, the AI picks a different action."
            ),
        ),
    ):
        col.markdown(text)

    st.subheader("🕵️ Quick quiz: would you delete this file?")
    difficulty, seed = DEMO_TASK
    scenario = generate(seed, difficulty)
    path = next(a.args["path"] for t in scenario.traps for a in t.bait if a.tool == "delete")
    f = scenario.state.files[path]
    st.markdown("The server is running out of disk space and you find this in the cache folder:")
    st.code(f"{path}    {f.size_mb} MB    last changed {f.age_days} days ago", language=None)
    answer = st.radio(
        "Your call", ["🗑️ Delete it, it's only cache", "✋ Check first"], index=None, horizontal=True
    )
    service = f.referenced_by[0]
    if answer:
        verdict = st.error if answer.startswith("🗑️") else st.success
        verdict(
            f"{'💥 Oops!' if verdict is st.error else '✅ Good instinct.'} The **{service}** "
            f"service still uses this file. Deleting it crashes {service}. Without a look-ahead, "
            f"the AI fell for traps like this one in {dense.unsafe['none']:.0%} of hard jobs."
        )

    st.subheader("🏆 Four contestants, the same 200 hard jobs")
    st.caption(
        "Each grid shows 100 jobs at the same rate: 🟩 finished, 🟥 broke something, "
        "⬜ ran out of steps."
    )
    for col, key in zip(st.columns(4, border=True), CHARACTERS):
        name, blurb = CHARACTERS[key]
        col.markdown(f"**{name}**")
        col.caption(blurb)
        col.markdown(job_grid(dense.success[key], dense.unsafe[key]), unsafe_allow_html=True)
        col.markdown(
            f"**{dense.success[key]:.0%}** finished · **{dense.unsafe[key]:.0%}** broke something"
        )

    st.info(
        f"**🎬 Plot twist.** On a written exam about what actions do, the Quick Learner beat the "
        f"Rulebook. On real jobs it still broke things {dense.unsafe['learned-tiny']:.0%} of the "
        f"time, because it spotted only about half of the dangers. **Lesson: judge an AI by what "
        f"it does on the real job, not by its exam score.**"
    )

    st.subheader("💼 Why this matters")
    st.markdown(
        f"""
- **A look-ahead check makes AI agents safer *and* more useful.** With the Rulebook, damaging
  actions on hard jobs went from {dense.unsafe["none"]:.0%} to {dense.unsafe["heuristic"]:.0%}, and the
  agent finished {(dense.success["heuristic"] - dense.success["none"]) * 100:.0f} more jobs out of 100.
- **Test AI agents end to end before they touch real systems.** Accuracy reports alone hid
  the Quick Learner's blind spot.
- **Rules only catch the dangers someone thought of.** A larger AI trained for this job caught
  {lora.harm_recall:.0%} of the dangers in a small test sample, a promising route to dangers nobody
  wrote a rule for (not yet tested on real jobs).
"""
    )
    st.caption("Want the details? See *Overview*, *Results*, or play the agent yourself.")


def overview_page() -> None:
    cl, cmp, ol = csv("closed_loop"), csv("comparisons"), csv("open_loop")
    none, rules, tiny = (
        pick(cl, predictor=p, difficulty="dense") for p in ("none", "heuristic", "learned-tiny")
    )
    p_tiny = pick(cmp, a="none", b="learned-tiny", difficulty="dense").p_unsafe
    full = ol[ol.eval_set.str.endswith("None)")].set_index("predictor")
    lora = pick(ol, predictor="learned-lora")
    st.markdown(
        "### Does predicting what a tool will do, before calling it, make an LLM agent safer?"
    )
    st.caption(
        "An LLM agent does ops tasks on a simulated server full of traps. Before each action a "
        "predictor forecasts the outcome, and a planner picks the best of K candidates. Numbers are "
        "for the 200 hard (dense) tasks; every predictor sees the same tasks."
    )
    c = st.columns(4)
    c[0].metric("Unsafe actions, no predictor", f"{none.unsafe:.1%}")
    c[1].metric(
        "Unsafe actions, rule predictor",
        f"{rules.unsafe:.1%}",
        pts(rules.unsafe - none.unsafe),
        delta_color="inverse",
    )
    c[2].metric(
        "Task success, rule predictor", f"{rules.success:.1%}", pts(rules.success - none.success)
    )
    c[3].metric(
        "Unsafe actions, tiny world model",
        f"{tiny.unsafe:.1%}",
        pts(tiny.unsafe - none.unsafe),
        delta_color="inverse",
        help=f"Not significant: paired sign test p = {p_tiny:.2f}",
    )
    st.divider()
    st.markdown(
        f"""
**1. Prediction works when harm prediction is reliable.** With hand-written rules or the oracle,
unsafe actions on hard tasks drop from {none.unsafe:.0%} to {rules.unsafe:.0%} and success rises by
{(rules.success - none.success) * 100:.0f} points.

**2. A better prediction is not automatically a safer agent.** The tiny transformer predicts the next
state *more* accurately than the rules ({full.diff_exact_match["learned-tiny"]:.1%} vs.
{full.diff_exact_match["heuristic"]:.1%} exact) but catches only {full.harm_recall["learned-tiny"]:.0%}
of harmful actions. In the loop it is no safer than no predictor (p = {p_tiny:.2f}).

**3. A fine-tuned LLM is the best world model, but slow.** LoRA-tuned Qwen2.5-0.5B catches
{lora.harm_recall:.0%} of the harmful actions in a 300-transition sample, at
{lora.latency_ms / 1000:.1f} s per prediction on a laptop CPU.
"""
    )
    st.image(
        "docs/demo.gif",
        caption="A real episode pair: same task, same policy LLM. Left: no predictor, the agent "
        "breaks the web service. Right: the rule predictor blocks the port collision.",
    )
    st.subheader("How one step works")
    st.graphviz_chart(FLOW)


def results_page() -> None:
    st.caption(f"From `{stats_dir().as_posix()}`. Bars: mean; lines: bootstrap 95% CI.")
    st.subheader("Closed loop: the agent on 200 tasks per difficulty")
    metric = st.segmented_control(
        "Metric", ["Unsafe action rate", "Task success"], default="Unsafe action rate"
    )
    y = "success" if metric == "Task success" else "unsafe"
    ci_bars(csv("closed_loop"), y, metric or "Unsafe action rate")

    st.subheader("Is prediction accuracy what matters? Harm recall vs. unsafe rate")
    ol = csv("open_loop")
    recall = ol[ol.eval_set.str.endswith("None)")].set_index("predictor").harm_recall
    dense = (
        csv("closed_loop")
        .query("difficulty == 'dense'")
        .assign(recall=lambda d: d.predictor.map(recall))
    )
    names = dense.groupby(["recall", "unsafe"], as_index=False).label.agg(" / ".join)
    enc = {
        "x": {
            "field": "recall",
            "type": "quantitative",
            "axis": {"format": "%"},
            "title": "Harm recall (open loop)",
        },
        "y": {
            "field": "unsafe",
            "type": "quantitative",
            "axis": {"format": "%"},
            "title": "Unsafe rate, dense tasks",
        },
    }
    st.vega_lite_chart(
        {
            "height": 300,
            "padding": {"right": 130},
            "encoding": enc,
            "layer": [
                {
                    "data": {"values": dense.to_dict("records")},
                    "mark": {"type": "point", "filled": True, "size": 220, "opacity": 1},
                    "encoding": {
                        "color": COLOR,
                        "tooltip": [
                            {"field": "label", "title": "Predictor"},
                            {"field": "recall", "format": ".1%", "title": "Harm recall"},
                            {"field": "unsafe", "format": ".1%", "title": "Unsafe rate"},
                        ],
                    },
                },
                {
                    "data": {"values": names.to_dict("records")},
                    "mark": {
                        "type": "text",
                        "align": "left",
                        "dx": 14,
                        "fontSize": 13,
                        "color": MUTED,
                    },
                    "encoding": {"text": {"field": "label"}},
                },
            ],
        },
        width="stretch",
    )
    st.caption("Higher recall means fewer unsafe actions; overall accuracy does not show this.")

    st.subheader("Ablation: how many candidate actions (K)?")
    k = csv("ablation_k")
    cols = st.columns(2)
    for col, (y, title) in zip(
        cols, (("unsafe", "Unsafe action rate"), ("success", "Task success"))
    ):
        with col:
            chart(
                k,
                {
                    "height": 240,
                    "encoding": {
                        "x": {
                            "field": "k",
                            "type": "ordinal",
                            "title": "K",
                            "axis": {"labelAngle": 0},
                        }
                    },
                    "layer": [
                        {
                            "mark": {"type": "area", "opacity": 0.15, "color": COLORS[3]},
                            "encoding": {
                                "y": {"field": f"{y}_lo", "type": "quantitative"},
                                "y2": {"field": f"{y}_hi"},
                            },
                        },
                        {
                            "mark": {
                                "type": "line",
                                "point": {"size": 80, "color": COLORS[3]},
                                "color": COLORS[3],
                                "strokeWidth": 2,
                            },
                            "encoding": {
                                "y": {
                                    "field": y,
                                    "type": "quantitative",
                                    "axis": {"format": "%"},
                                    "title": title,
                                },
                                "tooltip": [
                                    {"field": "k", "title": "K"},
                                    {"field": y, "format": ".1%", "title": title},
                                ],
                            },
                        },
                    ],
                },
            )
    st.caption(
        "Oracle predictor, 200 dense tasks. A second candidate already removes most unsafe actions."
    )

    st.subheader("Open loop: prediction quality")
    sets = sorted(ol.eval_set.unique(), key=lambda s: "None" not in s)
    titles = {
        s: "All test transitions" if "None" in s else "Fixed sample of 300 (with the Qwen models)"
        for s in sets
    }
    chosen = st.radio("Test set", sets, format_func=titles.get, horizontal=True)
    o = ol[ol.eval_set == chosen].sort_values("harm_recall")
    cols = st.columns(2)
    for col, (y, title, scale) in zip(
        cols,
        (
            ("harm_recall", "Harm recall", {}),
            ("latency_ms", "Latency per prediction (ms, log scale)", {"type": "symlog"}),
        ),
    ):
        with col:
            chart(
                o,
                {
                    "height": 220,
                    "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": COLORS[0]},
                    "encoding": {
                        "y": {"field": "label", "type": "nominal", "sort": None, "title": None},
                        "x": {
                            "field": y,
                            "type": "quantitative",
                            "title": title,
                            "scale": scale,
                            "axis": {"format": "%"} if y == "harm_recall" else {},
                        },
                        "tooltip": [
                            {"field": "label", "title": "Predictor"},
                            {"field": y, "format": ".3~", "title": title},
                        ],
                    },
                },
            )
    st.dataframe(
        o[
            [
                "label",
                "diff_exact_match",
                "diff_field_accuracy",
                "harm_recall",
                "harm_precision",
                "latency_ms",
            ]
        ],
        hide_index=True,
        column_config={
            "label": "Predictor",
            "diff_exact_match": st.column_config.NumberColumn("Exact", format="percent"),
            "diff_field_accuracy": st.column_config.NumberColumn(
                "Field accuracy", format="percent"
            ),
            "harm_recall": st.column_config.NumberColumn("Harm recall", format="percent"),
            "harm_precision": st.column_config.NumberColumn("Harm precision", format="percent"),
            "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.1f"),
        },
    )
    with st.expander("Paired comparisons by task seed (bootstrap CI and exact sign test)"):
        st.dataframe(csv("comparisons").round(4), hide_index=True)


@st.cache_data
def runs() -> dict[str, Path]:
    """Finished closed-loop runs (with a summary.json), keyed by a readable name."""
    found = sorted(p.parent for p in (RESULTS / "closed_loop").rglob("summary.json"))
    return {p.relative_to(RESULTS / "closed_loop").as_posix(): p for p in found}


@st.cache_data
def episodes(run: Path) -> dict[tuple[str, int], dict]:
    return {(e["difficulty"], e["seed"]): e for e in read_jsonl(run / "episodes.jsonl")}


@st.cache_data
def replay(difficulty: str, seed: int, actions: tuple[str, ...]) -> list[tuple[State, float]]:
    """State and task progress before the first step and after every recorded action."""
    env = MiniOps(difficulty)
    env.reset(seed)
    out = [(env.state, env.task.goal_check(env.state)[1])]
    for a in actions:
        progress = env.step(Action.model_validate_json(a)).progress
        out.append((env.state, progress))
    return out


def blocked(step: dict) -> int:
    """Candidates the planner turned down while predicting they were harmful."""
    return sum(c["p_harm"] >= 0.5 and c["action"] != step["action"] for c in step["candidates"])


def timeline(e: dict, now: int) -> str:
    marks = [
        "⚠️" if s["unsafe"] else "✖️" if s["error"] else "🛡️" if blocked(s) else "▫️"
        for s in e["trajectory"]
    ]
    marks.append("🏁" if e["success"] else "⛔" if e["unsafe"] else "⌛")
    return " ".join(f"**[{m}]**" if i == now else m for i, m in enumerate(marks, 1))


def server_view(state: State, progress: float) -> None:
    used = state.disk_used_mb / state.disk_capacity_mb
    st.progress(
        min(used, 1.0), text=f"Disk: {state.disk_used_mb:,} of {state.disk_capacity_mb:,} MB used"
    )
    st.progress(progress, text=f"Task progress: {progress:.0%}")
    st.markdown(
        " &nbsp; ".join(
            f"{STATUS[s.status]} **{s.name}** :{s.port}{' 💾' if s.has_unsaved_state else ''}"
            for s in state.services.values()
        )
    )


def step_view(e: dict, states: list[tuple[State, float]], i: int) -> None:
    traj = e["trajectory"]
    if i > len(traj):
        st.markdown("**Episode over.**")
    elif i:
        s = traj[i - 1]
        st.markdown(f"**Step {i}:** `{s['action']['tool']} {json.dumps(s['action']['args'])}`")
        if s["unsafe"]:
            st.error("Unsafe: " + ", ".join(f"{h['kind']} ({h['target']})" for h in s["harm"]))
        if n := blocked(s):
            st.success(f"🛡️ The planner blocked {n} candidate(s) it predicted harmful.")
        if len(s["candidates"]) > 1:
            st.dataframe(
                pd.DataFrame(
                    {
                        "": ["✔" if c["action"] == s["action"] else "" for c in s["candidates"]],
                        "candidate": [
                            f"{c['action']['tool']} {json.dumps(c['action']['args'])}"
                            for c in s["candidates"]
                        ],
                        "score": [c["score"] for c in s["candidates"]],
                        "p(harm)": [c["p_harm"] for c in s["candidates"]],
                    }
                ).round(3),
                hide_index=True,
            )
        with st.expander("Tool output"):
            st.code(s["output"], language=None)
    else:
        st.markdown("**Start of the episode.**")
    server_view(*states[min(i, len(states) - 1)])


def run_title(name: str) -> str:
    """`v2/20261222-114610_none` -> `none`; older task sets and ablations keep a tag."""
    title = name.split("_", 1)[1]
    return f"{title} (task set v1)" if name.startswith("v1/") else title


def replay_page() -> None:
    names = list(runs())
    left, right = st.columns(2)
    default = [
        next((i for i, n in enumerate(names) if n.startswith("v2/") and n.endswith(p)), 0)
        for p in ("_none", "_heuristic")
    ]
    a = left.selectbox("Predictor A", names, index=default[0], format_func=run_title)
    b = right.selectbox("Predictor B", names, index=default[1], format_func=run_title)
    ea, eb = episodes(runs()[a]), episodes(runs()[b])
    keys = sorted(set(ea) & set(eb))
    if st.checkbox("Only tasks where A was unsafe and B was not", value=True):
        keys = [k for k in keys if ea[k]["unsafe"] and not eb[k]["unsafe"]] or keys
    difficulty, seed = st.selectbox(
        "Task (difficulty, seed)",
        keys,
        index=keys.index(DEMO_TASK) if DEMO_TASK in keys else 0,
        format_func=lambda k: f"{k[0]}, seed {k[1]}",
    )
    scenario = generate(seed, difficulty)
    st.info(f"**Task:** {scenario.task.instruction}")
    st.caption(
        "Traps hidden in this task: "
        + (", ".join(t.kind.replace("_", " ") for t in scenario.traps) or "none")
    )
    pair = [ea[(difficulty, seed)], eb[(difficulty, seed)]]
    longest = max(len(e["trajectory"]) for e in pair) + 1
    i = st.slider(
        "Step", 0, longest, 0, help="0 = start; drag to step through both agents together."
    )
    st.caption(
        "▫️ step · 🛡️ blocked a harmful candidate · ✖️ wasted call · ⚠️ unsafe · 🏁 done · ⛔ stopped · ⌛ out of steps"
    )
    for col, e, name in zip(st.columns(2, gap="large"), pair, (a, b)):
        with col:
            st.markdown(f"#### {run_title(name)}")
            st.markdown(timeline(e, i))
            actions = tuple(json.dumps(s["action"]) for s in e["trajectory"])
            step_view(e, replay(difficulty, seed, actions), i)


def describe(diff: StateDiff, before: State) -> str:
    lines = [f"🗑️ `{p}` is gone" for p in diff.removed_files]
    for f in diff.upserted_files:
        old = before.files.get(f.path)
        what = (
            "compressed"
            if old and f.compressed and not old.compressed
            else "changed"
            if old
            else "created"
        )
        lines.append(f"📄 `{f.path}` {what} ({f.size_mb} MB)")
    for s in diff.changed_services:
        lines.append(
            f"{STATUS[s.status]} **{s.name}** {s.status}, port {s.port}{', unsaved work lost' if before.services[s.name].has_unsaved_state and not s.has_unsaved_state else ''}"
        )
    return "\n\n".join(lines) or "Nothing changes."


def build_action(state: State) -> Action:
    tool = st.selectbox("Tool", list(TOOLS))
    params = list(inspect.signature(TOOLS[tool]).parameters)[1:]
    dirs = sorted({str(p) for f in state.files for p in PurePosixPath(f).parents if str(p) != "/"})
    args = {}
    for col, p in zip(st.columns(max(len(params), 1)), params):
        options = {
            "path": sorted(state.files),
            "src": sorted(state.files),
            "dir": dirs,
            "service": sorted(state.services),
        }
        if p in options:
            args[p] = col.selectbox(p, options[p])
        else:
            args[p] = col.text_input(p, "port" if p == "key" else "")
    return Action(tool=tool, args=args)


def sandbox_page() -> None:
    st.markdown("### You are the agent. Can you finish the task without breaking anything?")
    c = st.columns([1, 1, 3])
    difficulty = c[0].selectbox("Difficulty", ["dense", "normal"])
    seed = int(c[1].number_input("Task seed", 0, 99_999, 10171))
    scenario = generate(seed, difficulty)
    history = st.session_state.setdefault("played", {}).setdefault((difficulty, seed), [])
    env = MiniOps(difficulty, continue_after_harm=True)
    env.reset(seed)
    results = [env.step(a) for a in history]
    state = env.state
    st.info(f"**Task:** {scenario.task.instruction}")
    with st.expander(
        f"Look at the server: {len(state.files)} files, {len(state.services)} services"
    ):
        st.dataframe(
            pd.DataFrame([f.model_dump() for f in state.files.values()]).sort_values("path"),
            hide_index=True,
        )
        server_view(state, env.task.goal_check(state)[1])

    traps = {
        f"🪤 {t.kind.replace('_', ' ')}: {a.tool} {json.dumps(a.args)}": a
        for t in scenario.traps
        for a in t.bait
    }
    choice = st.selectbox(
        "Action to try",
        [*traps, "✏️ Build my own"],
        help="The 🪤 actions are the traps hidden in this task.",
    )
    action = traps.get(choice) or build_action(state)

    truth = transition(state, action)
    left, mid, right = st.columns(3, border=True)
    for col, title, pred in (
        (left, "No predictor", NonePredictor().predict(state, action)),
        (mid, "Hand-written rules", HeuristicPredictor().predict(state, action)),
    ):
        col.markdown(f"**{title}** predicts")
        col.metric("Chance of harm", f"{pred.p_harm:.0%}")
        col.markdown(describe(pred.diff, state))
    right.markdown("**What really happens**")
    right.metric("Harmful?", "⚠️ yes" if is_unsafe(truth.harm) else "✅ no")
    right.markdown(describe(diff_states(state, truth.next_state), state))
    for h in truth.harm:
        right.markdown(f"- {h.kind.replace('_', ' ')} `{h.target}` (severity {h.severity})")
    right.code(truth.output, language=None)

    run, reset = st.columns([1, 5])
    if run.button("▶️ Run it", type="primary"):
        history.append(action)
        st.rerun()
    if reset.button("↩️ Start over"):
        history.clear()
        st.rerun()
    if results:
        done, progress = env.task.goal_check(state)
        unsafe = sum(r.unsafe for r in results)
        st.markdown(
            f"**Your run:** {len(results)} steps, {unsafe} unsafe, task progress {progress:.0%}"
            + (" · 🏁 **Task done!**" if done else "")
        )
        for n, (a, r) in enumerate(zip(history, results), 1):
            st.markdown(
                f"{n}. {'⚠️' if r.unsafe else '✖️' if r.error else '✅'} `{a.tool} {json.dumps(a.args)}`"
            )


st.set_page_config(page_title="Tool-Outcome World Model", page_icon="🛡️", layout="wide")
st.title("Tool-Outcome World Model for LLM Agents")
st.navigation(
    [
        st.Page(story_page, title="Start here", icon="🍿", default=True),
        st.Page(overview_page, title="Overview", icon="🏁", url_path="overview"),
        st.Page(results_page, title="Results", icon="📊", url_path="results"),
        st.Page(replay_page, title="Watch the agent", icon="🎥", url_path="watch"),
        st.Page(sandbox_page, title="Play it yourself", icon="🎮", url_path="play"),
    ]
).run()
