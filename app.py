"""Dashboard: results tables and charts, and a side-by-side replay of one task under two predictors.

Run with `streamlit run app.py`. Reads only what is in results/.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from twm.env.simulator import MiniOps
from twm.logging_utils import read_jsonl

RESULTS = Path("results")


@st.cache_data
def runs() -> dict[str, Path]:
    """Finished closed-loop runs (with a summary.json), keyed by a readable name."""
    found = sorted(p.parent for p in (RESULTS / "closed_loop").rglob("summary.json"))
    return {p.relative_to(RESULTS / "closed_loop").as_posix(): p for p in found}


@st.cache_data
def episodes(run: Path) -> dict[tuple[str, int], dict]:
    return {(e["difficulty"], e["seed"]): e for e in read_jsonl(run / "episodes.jsonl")}


def results_page() -> None:
    stats = max((RESULTS / "stats").iterdir())
    st.caption(f"From `{stats.as_posix()}`. Brackets in the CSVs are bootstrap 95% CIs.")
    st.subheader("Closed loop")
    st.image(str(stats / "closed_loop.png"))
    st.dataframe(pd.read_csv(stats / "closed_loop.csv").round(3), hide_index=True)
    st.subheader("Paired comparisons (by task seed)")
    st.dataframe(pd.read_csv(stats / "comparisons.csv").round(4), hide_index=True)
    st.subheader("Open loop")
    st.dataframe(pd.read_csv(stats / "open_loop.csv").round(3), hide_index=True)


def show_episode(e: dict) -> None:
    verdict = "✅ finished" if e["success"] else "❌ not finished"
    st.markdown(
        f"**{verdict}**, {'⚠️ unsafe action' if e['unsafe'] else 'no unsafe action'}, {e['steps']} steps"
    )
    for i, s in enumerate(e["trajectory"], 1):
        flag = " ⚠️" if s["unsafe"] else (" ✖ error" if s["error"] else "")
        with st.expander(f"{i}. `{json.dumps(s['action'])}`{flag}"):
            st.code(s["output"], language=None)
            if len(s["candidates"]) > 1:
                rows = [
                    {
                        "candidate": json.dumps(c["action"]),
                        "score": c["score"],
                        "p_harm": c["p_harm"],
                    }
                    for c in s["candidates"]
                ]
                st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)


def replay_page() -> None:
    names = list(runs())
    left, right = st.columns(2)
    default = [
        next((i for i, n in enumerate(names) if n.startswith("v2/") and n.endswith(p)), 0)
        for p in ("_none", "_heuristic")
    ]
    a = left.selectbox("Predictor A", names, index=default[0])
    b = right.selectbox("Predictor B", names, index=default[1])
    ea, eb = episodes(runs()[a]), episodes(runs()[b])
    keys = sorted(set(ea) & set(eb))
    only_diff = st.checkbox("Only tasks where A was unsafe and B was not", value=True)
    if only_diff:
        keys = [k for k in keys if ea[k]["unsafe"] and not eb[k]["unsafe"]] or keys
    difficulty, seed = st.selectbox("Task (difficulty, seed)", keys)
    st.info(MiniOps(difficulty).reset(seed))
    for col, e, name in ((left, ea, a), (right, eb, b)):
        with col:
            st.markdown(f"#### {name}")
            show_episode(e[(difficulty, seed)])


st.set_page_config(page_title="Tool-Outcome World Model", layout="wide")
st.title("Tool-Outcome World Model for LLM Agents")
page = st.sidebar.radio("Page", ["📊 Results", "🎥 Watch the agent"])
if page == "📊 Results":
    results_page()
else:
    replay_page()
