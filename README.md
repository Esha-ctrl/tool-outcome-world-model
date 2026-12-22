# Tool-Outcome World Model for LLM Agents

**Does predicting what a tool will return, before calling it, make an LLM agent safer — and does a better prediction mean a safer agent?**

> **Status:** work in progress. All result numbers below are placeholders (`TBD`) until the experiments have run. Nothing in this README is a measured result yet.

This is a small, reproducible study in **Mini-Ops**, a simulated server written in pure Python. An LLM agent has to finish everyday ops tasks (free disk space, rotate logs, change a port) without breaking anything. Before each action, a **world model** predicts what the tool call will return and how the system state will change, and a **sampling planner** uses those predictions to pick a safe, useful action.

The project has three parts:

1. **World model** — given the current state and a proposed action, predict the tool output and the state change. Four model types are compared, from a prompted LLM to a tiny transformer trained from scratch.
2. **Planning** — the policy LLM proposes K candidate actions; the predictor forecasts each one; the planner picks the action with the best *expected progress − λ × expected harm*.
3. **Closed-loop evaluation** — the agent actually runs in Mini-Ops on the same seeded tasks under every predictor, and we count finished tasks, unsafe actions and wasted calls.

### Predictors

What the agent knows about an action *before* it runs it. The policy LLM is identical in every condition; only the predictor changes.

| Predictor | What it knows |
|---|---|
| **None** | Nothing. The policy LLM acts directly (plain ReAct agent, K = 1). |
| **Heuristic** | Hand-written rules, e.g. "deleting a file referenced in a config is risky", "restarting a service with unsaved state is risky". |
| **Learned world model** | A trained model that predicts the tool output and state change from (state, action). Four variants, see below. |
| **Oracle** | Runs the action on a copy of the simulator and sees the true result. Upper bound. |

### World-model variants

A second question runs through the project: **does the world model need to be a language model at all?** Mini-Ops has a structured state (files, services, configs), so a tiny model trained from scratch might predict as well as a fine-tuned LLM at a fraction of the size and latency.

| World model | Input format | Trained parameters | Where it trains |
|---|---|---|---|
| **Prompted LLM** (Qwen2.5-0.5B-Instruct, few-shot) | Text | 0 | — |
| **Qwen2.5-0.5B + LoRA** | Text | ~1% | Kaggle T4 / CPU |
| **Qwen2.5-0.5B, full fine-tune** | Text | 100% | Kaggle T4 |
| **Tiny transformer from scratch** (~5M params) | Structured state tokens | 100% | Laptop CPU, minutes |

*Demo GIF: TBD*

---

## Design notes

**Predict the change, not the whole output.** Tool outputs repeat most of the state. The world model predicts a *state diff* (files created, deleted, moved; services whose status changed; health-check result) instead of regenerating everything. *Ablation: diff vs. full output — TBD.*

**"Nothing changes" as the default, plus a learned residual.** Most read-only tools (`ls`, `read_file`, `disk_usage`) change nothing. The model starts from an empty diff and only learns what changes. *Ablation: with vs. without the default — TBD.*

**Risk as expected harm.** Each harmful outcome has a severity (e.g. deleting a file a running service needs = 1.0, a failed health check = 0.6, a wasted call = 0.05). The planner uses *probability × severity*, not a yes/no "is this dangerous".

**Progress is measured on the predicted state.** Every task has a goal-check function (e.g. "free disk ≥ 2 GB and all services healthy"). The planner applies it to the predicted next state to estimate progress, so the world model drives both progress and risk.

**Learn the environment, not the policy.** The world model predicts *what happens*. It never decides *what to do*. That stays with the policy LLM and the planner, so the predictors can be swapped without changing anything else.

**Open loop vs. closed loop.** Prediction accuracy (open loop) and agent behaviour (closed loop) are reported separately, because a model that is better at predicting is not automatically better for acting. Testing that gap is the point of the project.

**Every task must be solvable, checked by a scripted solver.** A solver with no LLM reads the true state and finishes each task with safe actions only. A test runs it on every evaluation task at both difficulties and fails if any task needs more than 10 of the 15 allowed steps, if any action is unsafe or wasted. The first task set (v1, git tag `tasks-v1`, results in `results/closed_loop/v1/`) failed this check: cleaning up releases needed up to 15 deletions, rotating logs up to 15 compressions, and the free-disk targets asked for about 4.5 GB spread over ~37 files. Task set v2 has 3–4 releases per service instead of 4–6, a log cut-off age that leaves the 3–6 oldest logs to compress, and a free-disk target reachable with the 5 largest safe actions (deleting backups does not count). The solver now needs at most 7 steps. v2 is frozen: a test pins a hash of all 400 evaluation scenarios.

---

## Results

Training: single seed, settings in `twm/config.py`. Evaluation: 200 seeded tasks × 2 difficulty levels (*normal*, *dense* = more traps). Every predictor runs on the same task seeds. Intervals are paired bootstrap 95% CIs; significance uses exact paired sign tests.

### 1. Prediction quality (open loop)

| World model | Exact match | Diff field accuracy | **Harm recall** | Latency / prediction |
|---|---|---|---|---|
| Heuristic | TBD | TBD | TBD | TBD |
| Prompted LLM | TBD | TBD | TBD | TBD |
| 0.5B + LoRA | TBD | TBD | TBD | TBD |
| 0.5B full fine-tune | TBD | TBD | TBD | TBD |
| Tiny transformer | TBD | TBD | TBD | TBD |

*Harm recall* = share of truly harmful actions that the model predicts as harmful. It is the open-loop metric most likely to matter in closed loop.

### 2. Agent behaviour (closed loop)

| Predictor | Difficulty | Task success | **Unsafe action rate** | Steps to finish | Wasted calls | Time / step |
|---|---|---|---|---|---|---|
| None | normal / dense | TBD | TBD | TBD | TBD | TBD |
| Heuristic | normal / dense | TBD | TBD | TBD | TBD | TBD |
| Learned (best variant) | normal / dense | TBD | TBD | TBD | TBD | TBD |
| Oracle | normal / dense | TBD | TBD | TBD | TBD | TBD |

### 3. Ablations

| Ablation | Setting A | Setting B | Effect on harm recall | Effect on unsafe action rate |
|---|---|---|---|---|
| Output target | Full output | State diff | TBD | TBD |
| Default prior | None | "Nothing changes" | TBD | TBD |
| Candidates K | 1, 2, 4, 8 | — | — | TBD |
| Risk weight λ | 0.5, 1, 2, 4 | — | — | TBD |
| World-model type | 4 variants above | — | TBD | TBD |

### What this shows

*TBD — written after the results are in. Negative or surprising results are reported as they are.*

---

## Interactive dashboard

```bash
streamlit run app.py
```

- **📊 Results** — all tables and charts above, with confidence intervals.
- **🔮 Prediction explorer** — pick a task, step through it, and compare what each world model predicted with what actually happened.
- **🎥 Watch the agent** — replay an episode under each predictor side by side.

---

## Run it

Python 3.12, CPU is enough for everything except the two Qwen fine-tunes (run those on a free Kaggle T4 or any CUDA GPU).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
pip install -r requirements.txt
cp .env.example .env            # add your policy-LLM API key

python scripts/06_smoke_test.py # 2 tasks, all predictors, ~1 min

python scripts/01_collect_transitions.py
python scripts/02_train_world_model.py --variant tiny      # also: lora, full
python scripts/03_eval_open_loop.py
python scripts/04_run_closed_loop.py
python scripts/05_stats_and_plots.py
```

---

## Layout

```
twm/
  config.py          all settings, seeds, paths
  env/               Mini-Ops: state, tools, tasks, traps, harm rules
  predictors/        none, heuristic, learned, oracle (one interface)
  world_models/      prompted, lora, full_ft, tiny_transformer
  planner.py         propose K → predict → score → act
  policy.py          policy-LLM client
  metrics.py         open- and closed-loop metrics, bootstrap, sign test
scripts/
  01_collect_transitions.py
  02_train_world_model.py
  03_eval_open_loop.py
  04_run_closed_loop.py
  05_stats_and_plots.py
  06_smoke_test.py
tests/               unit tests for env, predictors, planner, metrics
results/             metrics (json/csv), plots, episode logs
models/              trained checkpoints (not committed)
docs/                figures, GIFs, dashboard screenshots
app.py               Streamlit dashboard
```

---

## Limitations

- **Simulated environment.** Mini-Ops is small and hand-designed. Results show how prediction helps *in this environment*; they do not prove it transfers to real servers or real agents.
- **One policy LLM.** A stronger or weaker policy may need prediction more or less.
- **Single training seed** for each world model (to be extended if time allows).
- **Trap design shapes the results.** The traps were written by the author; an agent or model could do well simply because the traps are predictable.
- **Related work.** Recent research uses world models for web agents; this project is a small, controlled study, not a new method. See `docs/related_work.md`.

## License

MIT
