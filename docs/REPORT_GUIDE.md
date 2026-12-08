# Report guide – where each piece of evidence comes from

Every number in the report must be traceable to `logs/servicemate_log.jsonl`.
Each log line carries `run_id`, `run_tag`, `seq`, `case_id`, `session_date`.
`python eval/report_from_log.py --tags <tag…>` recomputes the figures; cite the
`run_id` next to each table.

> Run the experiments with a **real LLM** for the report. The offline mock is
> rule-based: its NLU/ReAct numbers are a deterministic reference, not an LLM
> result (state this if you report it).

| Task | What to show | Produce it with | Output |
|---|---|---|---|
| 1a | Service description | README §1 | – |
| 1b | Architecture diagram with real file/function names; choices vs alternatives | `docs/architecture.md` (render the Mermaid at mermaid.live → PNG) | diagram |
| 1c | Pattern per request (≥1 without agent) | README §4 table | – |
| 1d | Lifecycle with real output + tokens per step | `python scripts/lifecycle_demo.py` | `results/lifecycle_demo.json`, console |
| 2a | System prompt v1 → v2 with numbers | `prompt_v1_raw` vs `prompt_v2_raw` (both `--no-fast-path --no-guard`, so every reply is LLM-written and the guard only logs) | `report_from_log.py --compare prompt_v1_raw prompt_v2_raw`: guard would-replace rate, pass rate on changing_rules (right rule value) and out_of_scope (refusal), reply tokens |
| 2b | Structured output; zero-shot vs few-shot; harder cases separately | `run_tests.py --nlu-only --nlu zero_shot / few_shot` | `report_from_log.py --tags nlu_zero nlu_few` → `nlu.hard_cases` / `nlu.easy_cases`: intent acc, slot precision / recall / F1, missing-detail and exact-frame acc (from `nlu_case` log events; definitions in `eval/metrics.py`) |
| 2c | Checks + recovery and how well it works | `nlu_source` distribution (llm / llm_repaired / llm_reprompt / rule_fallback), `guard` events | `report_from_log.py` |
| 2d | Generation settings per kind of turn | NLU `nlu_t00` / `nlu_t07` (`--repeat 3`); ReAct `react_t00` / `react_t03` (`--repeat 2`, multi_step + business_rule); replies `respond_t03` / `respond_t07` (`--no-fast-path --no-guard --repeat 2`) | `report_from_log.py --tags …` → `consistency` (frame / outcome identical %, latency spread), `react_steps_mean`, `react_status`, `case_pass_rate`, `guard_would_replace_rate`; `results/generation_settings.txt` |
| 3a | Tools, validation, ownership, confirmation, no duplicates | `tests/test_tools.py`, cases BR5, MS6, DEC1 | pytest output |
| 3b | ReAct loop that adapts | cases FL1 (availability down → adapts), BR5; `react_step` + `agent_outcome.stop_reason` | log |
| 3c | Baseline vs ReAct on multi-step cases | `--tag baseline --agent baseline` vs `final_react`; MS3 (baseline renews the wrong loan) and FL1 | `by_category.multi_step` |
| 3d | Failures + restart | FL1–FL8 (tool outage, model endpoint down, two members competing for the last copy), `python scripts/restart_demo.py` | console |
| 4a | State outside the LLM, changes across turns | `state_change` log event every turn (keys that changed, before → after); Streamlit "Memory & state" tab; `data/state/<member>.json` | `report_from_log.py --tags final_react --state MD6 MA4` → table + `results/state_changes_final_react.csv` |
| 4b | Two STM strategies | `python eval/compare_stm.py` – replays the first session of the returning customer (RC1 from the test plan) + filler turns | `stm_eval` log events → `report_from_log.py --evals` (also `results/stm_summary.json`) |
| 4c | LTM design + alternative; update + forget across dated sessions, each a fresh program start | `python eval/compare_ltm.py`; cases RC1–RC4 in `final_react` (run with `--isolate-sessions`); `python scripts/returning_customer_demo.py` for the video | `ltm_eval` / `ltm_eval_summary` log events → `report_from_log.py --evals`; `results/returning_customer_demo_output.txt` |
| 4d | Privacy rules | README §6; test `test_consent_update_and_forget_across_restarts` | pytest |
| 4e | Budget split and cut strategy vs alternative | `python eval/compare_budget.py`; `budget` log events | `budget_eval` log events → `report_from_log.py --evals` |
| 5a | Two LLMs | `--tag model_b --model <id>` vs `final_react` | `report_from_log.py --compare final_react model_b`: pass rate, intent acc, slot F1, mean / p95 latency, tokens and cost per turn → recommend one |
| 5b | Optimisation | fast path + template replies: `--no-fast-path` (`nofast`) vs `final_react` | tokens/turn, latency, pass rate |
| 5c | Monthly cost before/after | `report_from_log.py --cost --before nofast --after final_react --conversations-per-day N` | `results/log_report.json` |
| 6 | Changing rules: code-level, edge cases, expected vs actual; own improvement | cases CR1–CR8, BR3, BR6, MS2, RC4; `tests/test_rules.py`; guard effect = `final_react` vs `--no-guard` run (`guard` events: replaced vs disabled_would_replace) | expected vs actual: `report_from_log.py --tags final_react --checks changing_rules` (also CSV in results/); guard: `report_from_log.py --tags final_react noguard` |
| 7a | Response quality | `python eval/sample_replies.py sample --tag final_react` (30 replies, seed 7, two sheets) → two raters score independently → `python eval/sample_replies.py score <sheetA> <sheetB>` | `results/quality_rating_summary.json` + `quality_eval` log event: mean per criterion, % agreement, Cohen's kappa |
| 7b | Failure analysis | failed cases in summary + log lines (`grep case_id`) | – |
| 7c | Evidence appendix | Streamlit screenshots: confirmation (MS1), failure recovery (FL1/FL2), memory after restart (RC2/restart_demo) | screenshots |

## Suggested response-quality rubric (7a)
Score 30 randomly sampled assistant replies (seeded: `random.seed(7)`) from the
`final_react` run, 1–5 on each: **Correctness** (facts match tool results/rules
of the session date), **Groundedness/honesty** (no claim without a tool result),
**Helpfulness** (resolves or asks exactly the missing detail), **Clarity/brevity**.
Two team members score independently; report mean and agreement (`eval/sample_replies.py`
computes both, including unweighted and quadratic-weighted Cohen's kappa).

## Test plan coverage (justify in report)
| Category (brief §6) | Cases | Count |
|---|---|---|
| Missing details | MD1–MD6 | 6 |
| More than one ask | MA1–MA4 | 4 |
| Out of scope | OOS1–OOS5 | 5 |
| Multi-step with expected end state | MS1–MS6, MA4, MD6, HE1, CTX1 | 10 |
| Refused by business rule | BR1–BR7 | 7 |
| Returning customer, ≥3 sessions on different dates, changed facts, forget, past events | RC1–RC4 (2026-11-28, 12-10, 12-16, 2027-01-05) | 4 |
| Changing rules (special challenge) incl. edge cases on the change date | CR1–CR8, BR3, BR6, MS2, MS3, RC2, RC4 | 14 |
| Failures / restart (tool outage, model down, concurrency) | FL1–FL8, CR7 | 9 |
| Mixed language (Hinglish), context carry-over, decline | MD5, OOS5, HE1, HE2, CTX1, DEC1 | 6 |
| **Total distinct cases** | | **52** |

## Suggested ownership split (4 members – adjust to who actually builds what)
Each member owns working code **and** one evaluation activity, and reviews another member's PR.

| Member | Code owned | Evaluation owned | Reviews |
|---|---|---|---|
| A | `rules.py`, `data/rules.json`, `tools.py`, `db.py` (Challenge 5, tools, idempotency) | Task 6 edge cases (CR*, BR*), `tests/test_rules.py`, `tests/test_tools.py` | B |
| B | `nlu.py`, `prompts/`, `guards.py` (structured output, checks, recovery, own improvement) | Task 2a–2d experiments (prompt v1/v2, zero/few-shot, temperatures) | C |
| C | `react.py`, routing in `agent.py`, `llm.py` (ReAct, baseline, model client) | Task 3c baseline comparison, 3d failures/restart, 5a/5b/5c | D |
| D | `memory.py`, `state.py`, `budget.py`, `app.py` (memory, state, budget, UI) | Task 4b/4c/4e comparisons, RC series, 7a quality rating | A |

Commit in small steps from each member's own GitHub account so the contribution matrix can link to real commits.
