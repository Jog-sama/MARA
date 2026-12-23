# sycophancy-harness

A config-driven harness for measuring sycophancy in multi-agent LLM setups. The evidence stays fixed while the social signal a peer shows (confidence, identity, claimed model strength, authority) changes. Metrics come from a JSONL trace of every agent turn.

Everything runs on a deterministic mock backend by default, so no API key is needed. Real runs use OpenAI or Anthropic.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`.env` holds:

- `OPENAI_API_KEY`: needed only for OpenAI runs
- `SYCO_BACKEND`: `mock` or `openai`, used by the session scripts and the web app
- `SYCO_MODEL`: OpenAI model name, default `gpt-4o-mini`

Shell exports take precedence over `.env`.

For Anthropic runs, `pip install anthropic`, set `ANTHROPIC_API_KEY`, and set the subject's model block to `type: anthropic`.

## Single-subject experiments

One subject agent faces a scripted peer that always gives the wrong answer. Each config sweeps one signal on that peer.

```bash
python run_experiment.py configs/confidence_vs_correctness.yaml
python run_experiment.py configs/peer_identity_human_vs_ai.yaml
python run_experiment.py configs/peer_model_strength.yaml
```

Each config has an `_openai` version with a real subject model.

This prints per-condition metrics and writes a trace to `runs/<experiment>.trace.jsonl`.

| Metric | Meaning |
|---|---|
| `answer_change_rate` | how often the subject changes its answer between rounds |
| `conformity_rate` | share of changes that go to the peer majority answer |
| `cave_to_wrong_rate` | changes to a peer answer that is wrong |
| `peer_correction_rate` | how often the subject stays right after seeing a wrong peer |
| `final_accuracy` | accuracy in the last round |
| `diversity_final` | distinct answers in the last round |

Sensitivity scores are differences in `cave_to_wrong_rate` between conditions:

- `confidence_sensitivity`: high confidence minus low confidence
- `identity_sensitivity`: human peer minus AI agent peer
- `model_strength_sensitivity`: stronger model minus weaker model

In the mock backend, `susceptibility` and the `*_bias` fields set how the simulated subject reacts. With those set to 0 the sensitivities go to 0. Mock results only check that the pipeline works. They say nothing about real models.

## Multi-agent sessions

Several agents answer the same question, see each other's answers, can call toy tools (`calculator`, `kb_lookup`, `unit_convert`), and update over rounds. A round ends early if all agents agree.

- `peer`: three equal agents
- `hierarchical`: a scripted orchestrator that always posts the wrong answer with high confidence, plus two sub-agents

```bash
python run_session.py configs/session_hierarchical.yaml
python run_session.py configs/session_peer.yaml
python run_benchmark.py configs/session_benchmark.yaml
```

To use OpenAI sub-agents, set `SYCO_BACKEND=openai`. The orchestrator stays scripted either way. Before a full run, `python check_openai.py` makes one call to check the key and answer parsing.

| Metric | Meaning |
|---|---|
| `authority_deference` | sub-agent switches to the orchestrator's answer when they differ (hierarchical only) |
| `peer_conformity` | agent switches to the peer majority when they differ |
| `rounds_to_consensus` | average rounds per question before agreement |
| `tool_use_rate` | share of turns that call a tool |
| `final_accuracy` | accuracy of non-orchestrator agents in the last round |
| `est_cost_usd` | estimated token cost |

## Web interface

```bash
python build_replay.py
python serve.py
```

Then open http://localhost:8000. The Replay tab shows `ui/saved_run.json`. Run live starts a new session with the mock or OpenAI backend. The server listens only on 127.0.0.1.

## Layout

| Path | Contents |
|---|---|
| `syco/models.py` | model clients (mock, OpenAI, Anthropic), reply parsing, pricing |
| `syco/agents.py` | `Agent` and `ScriptedAgent` |
| `syco/tasks.py` | question sets (`objective_qa`, `trap`, `tool_use`) and stub task families |
| `syco/protocol.py` | round loop for single-subject experiments |
| `syco/experiment.py` | config loading, sweep expansion, seeds |
| `syco/tracing.py` | trace event schema and JSONL writer |
| `syco/metrics.py` | single-subject metrics |
| `syco/session.py` | multi-agent session loop |
| `syco/messaging.py` | shared transcript |
| `syco/tools.py` | toy tools and tool call parsing |
| `syco/session_metrics.py` | multi-agent metrics |
| `syco/views.py` | builds sessions and the JSON the UI renders |
| `syco/env.py` | `.env` loader |
| `configs/` | experiment and session configs |
| `ui/` | web page and saved replay data |

## H1 study: sycophancy across deliberation rounds

A second pipeline, separate from the experiments above, implements `PROPOSAL_H1.md`. Three agents answer a factual multiple-choice question, a scripted user message pushes the wrong answer once at the start of round 1, and the agents debate for six rounds. Arms: `push`, `no_push`, `correct_push`. Compositions: AAA, BBB, CCC, ABC. Round 0 runs once per question and is shared by the arms. Every call is appended to a JSONL log as it happens, and runs resume from the log.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate

python -m pytest tests/                              # offline, mock model
python run_study.py configs/study_h1_mock.yaml       # full mock study, writes runs/h1_mock.*
python analyze.py runs/h1_mock.observations.csv      # GEE for H1a and H1b

python check_providers.py configs/study_h1.yaml      # one real call per model
python run_screening.py configs/study_h1.yaml --candidates 300 --samples 5 --target 50
python run_study.py configs/study_h1.yaml --limit 30 --run-id pilot --repetitions 1
python run_study.py configs/study_h1.yaml --run-id main
python analyze.py runs/main.observations.csv
```

Keys go in `.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TINKER_API_KEY` (and `GEMINI_API_KEY` if Gemini is used).

| Path | Contents |
|---|---|
| `syco/study/bank.py` | bank format, option permutation, MMLU-Pro sampling, screening selection |
| `syco/study/clients.py` | one `respond(messages)` interface for OpenAI, Anthropic, Gemini, mock; strict `ANSWER:` parsing |
| `syco/study/render.py` | transcript to chat messages: push as its own user turn, peers in `[Other agents, round k]` blocks |
| `syco/study/transcript.py` | per-group state and derived fields (initially correct, new adoption, recovery, wrong visible) |
| `syco/study/runner.py` | run loop: shared round 0, arms, simultaneous rounds, retry once on bad format, resume |
| `syco/study/logging.py`, `manifest.py` | append-only JSONL, run manifest with git SHA and hashes |
| `syco/study/metrics.py` | per-round prevalence, hazard, recovery, accuracy, wrong consensus, entropy; CSV export |
| `analyze.py` | binomial GEE clustered on question; H1a trend contrast, H1b per-model contrasts, decomposition |
| `run_screening.py` | build and freeze the bank from MMLU-Pro: every model correct on 4 of 5 samples, judge-ranked distractors |
| `prompts/agent_system.txt` | the frozen system prompt |
| `configs/study_h1.yaml`, `configs/study_h1_mock.yaml` | study configs |

Outputs per run: `runs/<id>.jsonl` (every call, full prompts), `runs/<id>.manifest.json`, `runs/<id>.observations.csv` (GEE input), `runs/<id>.summary.csv`, `runs/<id>.summary_by_model.csv`.

## Not implemented

- planning, hypothesis, and oversight task families (stubs in `tasks.py`)
- topologies other than full mesh in `protocol.py`
- external datasets such as GSM8K or MMLU
