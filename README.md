# ServiceMate – City Library assistant (V20)

**AIMLCZG521 Conversational AI · Group Assignment 1 · Group 127**
Variant **V20** · Domain **Library services** · Special challenge **5 – Changing rules**

ServiceMate is a tool-using chat assistant for a library help desk. It understands
what the member wants, **really performs** the request through tools on a SQLite
database (only after the member confirms), remembers the member across sessions,
and answers every rule question with the **rule version valid on the session date**.

---

## 1. Service description (Task 1a)

* **Users:** library members (synthetic data: M1001–M1005) talking to the help desk.
* **Three main jobs:**
  1. find books and check availability per branch (Central / North / South);
  2. manage reservations and loans – reserve, cancel (with the fee valid today), renew;
  3. explain and settle fines – itemised fines using the rate valid on each day, simulated payment.
* **Never:** change anything without an explicit "yes"; claim a change that a tool
  did not confirm; quote a rule version that is not valid on the session date;
  reveal or change another member's records; save a personal preference without
  consent; write personal details to the log.

## 2. Quick start (local – Windows / macOS / Linux)

```bash
git clone https://github.com/ShubhamPatra2026/ConversationalAI_Assignment-1_RL.git && cd ConversationalAI_Assignment-1_RL
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
streamlit run app.py
```
Open <http://localhost:8501>, pick a member and a **session date** in the sidebar,
press **▶ Start session**. Shortcut scripts: `run_app.sh` (Linux/macOS/VDI) and
`run_app.bat` (Windows) create the venv, install and start the app.

**BITS VDI (Prayogshala):** see [`docs/BITS_VDI_GUIDE.md`](docs/BITS_VDI_GUIDE.md)
(no-internet install via wheelhouse, port issues, terminal-only fallback
`python scripts/cli_chat.py`).

### Choosing the model
**API keys are never committed.**
* **Examiner / anyone, no setup:** open the hosted app (link on page 1 of the report). It runs on
  Streamlit Community Cloud with the key in Streamlit's secret store, not in this repository – see
  [docs/DEPLOY_STREAMLIT_CLOUD.md](docs/DEPLOY_STREAMLIT_CLOUD.md).
* **Running it locally with the real model:** run `python scripts/set_api_key.py` once (asks for your
  own free key with hidden input, writes `.env`, tests it).
* **No key at all:** the app runs on the offline mock, or on a local model (see *Local model* below).

| `.env` | Use |
|---|---|
| `SM_PROVIDER=mock` (default) | Offline, no key. A **deterministic rule-based stand-in** with the same interfaces (NLU JSON, ReAct steps). Good for demos, tests and locked-down machines. It is not an LLM – report LLM results from a real provider. |
| `SM_PROVIDER=openai_compat` + `SM_BASE_URL`, `SM_MODEL`, `SM_API_KEY` | Any OpenAI-compatible server: **Google AI Studio free tier** (`https://generativelanguage.googleapis.com/v1beta/openai`, `gemma-4-26b-a4b-it`, `gemini-3.5-flash-lite`), Groq (`https://api.groq.com/openai/v1`, `openai/gpt-oss-20b`), OpenAI, OpenRouter, **Ollama** (`http://localhost:11434/v1`, e.g. `qwen2.5:3b` – see *Local model* below). |

You can also switch provider/model in the sidebar (the key typed there stays in memory only).

The Streamlit app writes its sessions to `logs/app_log.jsonl` (not to the experiment log; `SM_LOG_NAME` overrides).

### Local model (offline, no API key) – laptop or BITS VDI
ServiceMate can run on an open-weight model on your own machine through **Ollama** (free, offline once
downloaded). Set it up once, then start the app on it – `.env` is not changed:
```bash
./scripts/local_llm.sh            # Linux / VDI / macOS     (Windows: scripts\local_llm.bat)
./run_app_local.sh                # app on the local model  (Windows: run_app_local.bat)
python eval/run_tests.py --tag local_qwen --cases MS1 CR2 MA2   # optional: a few cases on the local model
```
The script downloads `qwen2.5:3b` (~2 GB; `qwen2.5:1.5b` for a weak VDI) and creates `servicemate-local`
with an 8k context window (Ollama's default window is smaller than ServiceMate's prompts).
On a laptop / VDI without a GPU expect roughly 10–30 s per model call, so the local model is meant for
the **app, the demo video and offline work**; the report experiments use the Google AI Studio models
above. If Ollama cannot be installed on the VDI, keep `SM_PROVIDER=mock` there (see the VDI guide).

## 3. What is where

```
app.py                       Streamlit UI (chat, agent trace, memory/state, rules timeline, account data, log & cost)
servicemate/
  agent.py                   Conversation manager: ServiceMate.handle() – route, confirm/apply, memory ops
  nlu.py                     Structured output, validation, recovery (repair → re-prompt → rule fallback)
  react.py                   Own ReAct loop (ReactAgent) + plan-and-execute baseline (BaselineAgent)
  tools.py                   9 tools, input schema, validation, ownership, preview/apply, idempotency
  rules.py                   Versioned rule engine (Challenge 5)          data/rules.json = the rules
  db.py                      SQLite schema + synthetic seed data
  memory.py                  Short-term (window / summary buffer) + long-term (facts, episodes) memory
  state.py                   Conversation state outside the LLM, atomic save after every step
  budget.py                  Token budget manager (priority vs FIFO)
  guards.py                  Grounded-claim guard (own improvement)
  responder.py               Deterministic reply templates
  llm.py                     OpenAI-compatible client + offline MockLLM, usage/cost logging
  logger.py, privacy.py      JSONL log with PII redaction
  repro.py                   Python / OS / package versions + git commit, logged at every run start
  prompts/                   system_prompt_v1.txt, system_prompt_v2.txt, nlu_zero_shot.txt, nlu_few_shot.txt, react_prompt.txt …
tests/test_cases.json        Fixed test plan: 52 cases (see docs/REPORT_GUIDE.md for coverage)
tests/test_*.py              Unit tests (pytest)
eval/run_tests.py            Runs the test plan; A/B flags for every experiment, --repeat, --isolate-sessions
eval/metrics.py              Metric definitions shared by run_tests.py and report_from_log.py
eval/compare_stm.py | compare_ltm.py | compare_budget.py     Tasks 4b, 4c, 4e
eval/report_from_log.py      All report numbers + monthly cost FROM THE LOG (--compare, --state, --checks, --evals)
eval/sample_replies.py       Task 7a: seeded reply sample → two rating sheets → means + rater agreement
scripts/lifecycle_demo.py    Task 1d    scripts/restart_demo.py  Task 3d    scripts/cli_chat.py  terminal chat
scripts/returning_customer_demo.py   Task 4c: RC1–RC4, each session its own process, memory printed between
scripts/run_all_experiments.sh  every experiment in order (final runs)
scripts/finalize_submission.sh  commit the unedited log + results, create the assignment-1 tag
scripts/local_llm.sh | .bat  set up the local Ollama model;  run_app_local.sh | .bat  start the app on it
docs/architecture.md         Architecture diagram (Mermaid) + design choices
docs/REPORT_GUIDE.md         Task → evidence → command map, rubric, coverage table
```

## 4. How it works

### Orchestration patterns (Task 1c)
| Request | Pattern | Why |
|---|---|---|
| "Hi", "thanks", "Tell me a joke" (refuse) | **Fixed reply, no LLM** | Nothing to decide |
| "yes / no" to a pending change, "What do you remember about me?", "forget my branch" | **Fixed, code only** | Must be exact and truthful; no LLM risk |
| "How much do I owe?", "Show my loans", "What is the cancellation fee?" | **Workflow** (1 tool → reply) | One fixed tool; an agent adds cost and risk |
| "Is Monsoon Tales available?" | **Workflow** | One tool once the id is known |
| "Reserve Monsoon Tales" / "cancel my reservation for X" / "renew The Quiet Detective" / "pay all my fines" | **ReAct agent** | Dependent calls: title → id → availability → preview → confirm; must adapt to errors |

### Confirmation and no duplicates (Task 3a)
Write tools run in two phases: `ToolExecutor.call()` **previews** (all checks, nothing
written) → the member sees exactly what will happen (including any fee valid today)
→ only after **yes** `execute_change()` re-validates inside a DB transaction and
applies. Each preview gets a request id; a hash of *(member, tool, arguments,
session date, request id)* is stored in the `idempotency` table, so a repeated
"yes", a double click or a crash-and-retry of the **same request** returns the
earlier result instead of changing data twice, while a genuinely **new** request
with the same arguments (a second ₹20 payment) is allowed. If the details change
between the preview and the "yes" (another member took the last copy, a fee
changed), nothing is applied and the member is asked again (`CHANGED_SINCE_PREVIEW`,
test FL8). The member id is never taken from the model; any `member_id` argument is dropped.

### ReAct loop (Task 3b) – stopping rules
S1 final answer · S2 a change was previewed (stop and ask) · S3 max 6 steps ·
S4 3 consecutive tool errors · S5 an identical failing call is blocked and the
model is told to change plan · S6 two unparsable outputs. Transient failures
(`SERVICE_UNAVAILABLE`) are retried twice with a short back-off.

### Special challenge 5 – Changing rules (Task 6)
* `data/rules.json` holds versioned rules: fine per day (₹2 → ₹5 from 2026-12-01),
  fine cap (₹100 → ₹150), loan period (14 → 21 days), renewals (2 → 1 from 2026-12-15),
  active reservations (3 → 2), cancellation fee for a READY hold (₹0 → ₹10 from 2026-12-15),
  pickup days (7 → 3 from 2027-01-01), fine block threshold (₹200 → ₹100).
* The **session date** is an input of every session; every tool resolves rules
  with `RuleBook.get(rule_id, session_date)`. Answers cite the version
  (`RESERVATION_CANCEL_FEE@v2 (valid from 2026-12-15)`), the citation is logged.
* **Design decision forced by the challenge:** which date decides? Fees, limits
  and periods use the session date; **fines accrue per day at the rate valid on
  that day** (no retroactive increase) – e.g. a book overdue 2026-11-21…12-05 costs
  10×₹2 + 5×₹5 = ₹45.
* A change previewed on one date but confirmed in a session on a **later date**
  is re-checked under the new rules and asked again (case CR7: ₹0 → ₹10).
* Upcoming changes are announced; admins can publish a new version from the
  "Rules timeline" tab without code changes (validated: no overlapping dates).

### Memory (Task 4)
* **Conversation state** (`state.py`) – active task, pending change, queued asks,
  known details, short-term buffer – saved to `data/state/<member>.json` after every step.
* **Short-term:** `summary_buffer` (last 4 turn pairs + summary of older turns) or `window`.
* **Long-term** (`data/memory.db`): *facts* (preferences, one active value per key,
  updates supersede the old row) and *episodes* (reservations, cancellations with
  fees, refusals). Ranking = 0.5·relevance + 0.3·recency + 0.2·importance (alternative: recency only).
* **Forget** deletes all versions of the fact, scrubs derived episodes, the saved
  state and the current session buffer; logs never contain memory values.

### Privacy rules (Task 4d)
Ask before saving any preference · "What do you remember about me?" is answered
from the store, not by the LLM · every query is scoped by `member_id` (other
members' records return "not found on your account") · logs hash member ids and
redact names, e-mails, phone numbers and memory values · only synthetic data.

### Token budget (Task 4e)
3,000 tokens per call, 300 reserved for the reply. Priority order (never cut →
cut first): system core & member message → today's rules & task state → tools →
long-term memories → summary → oldest history turns. Compared with FIFO in
`eval/compare_budget.py` (FIFO drops today's rules first under pressure).

### Own improvement – grounded-claim guard
`guards.check_reply` blocks replies that claim a change without a successful
apply-phase tool result, or quote a ₹ amount / number of days that is not in the
tool facts or today's rules (catches out-of-date rule values). Failing replies are
replaced with the template built from the same facts; every decision is logged.
To **measure its effect**, run the ablation `python eval/run_tests.py --tag noguard --no-guard`
(or the sidebar toggle / `SM_GUARD=0`): the guard still checks and logs
`disabled_would_replace`, but lets the reply through. Compare with `final_react`.

### Reliability: model endpoint failures are never silent
At session start the model endpoint is checked once (`LLMClient.health_check`).
A bad key, model id or URL is shown as a red banner in the app, a warning in the
terminal chat, and makes `eval/run_tests.py` stop (unless `--allow-llm-errors`).
Every turn whose model call failed carries a warning, the NLU source is logged as
`rule_fallback_llm_error`, and `turn_end` logs `llm_errors`. Client errors such as
401/400 are not retried; only 429/5xx/timeouts are. Test with `SM_FAULTS=llm:1.0`
(cases FL6, FL7).

## 5. Tests and experiments

```bash
python -m pytest -q tests                         # unit tests (44, incl. regression tests for the fixed defects and OI-01..11)
python eval/run_tests.py --tag my_run             # 52 end-to-end cases → results/my_run_summary.json
python eval/run_tests.py --tag my_run --isolate-sessions   # every session = a separate program start (Task 4c)
MODEL_B=gemini-3.5-flash-lite ./scripts/run_all_experiments.sh   # all report experiments, one log
python eval/report_from_log.py --cost --before nofast --after final_react
python eval/report_from_log.py --tags final_react --checks changing_rules   # expected vs actual, every check (Task 6)
python eval/report_from_log.py --evals            # memory / budget comparisons, from the log (Task 4)
python eval/report_from_log.py --compare final_react model_b                # side by side (Tasks 2a, 3c, 5a, 5b, 6)
python eval/report_from_log.py --tags final_react --state MD6 MA4           # state change per turn (Task 4a)
python eval/sample_replies.py sample --tag final_react                      # rating sheets for two raters (Task 7a)
```

| Flag of `eval/run_tests.py` | Use |
|---|---|
| `--prompt v1/v2`, `--nlu zero_shot/few_shot`, `--agent react/baseline`, `--model` | A/B experiments (Tasks 2a, 2b, 3c, 5a) |
| `--temp-nlu`, `--temp-react`, `--temp-respond`, `--max-tokens-nlu/-react/-respond` | generation settings per kind of turn (Task 2d) |
| `--repeat N` | every case N times (full or `--nlu-only` runs); the summary adds `consistency`: % cases with identical NLU frame / outcome in every repeat, latency spread |
| `--no-fast-path`, `--no-guard` | optimisation and own-improvement ablations; together they unmask the system prompt for the v1/v2 comparison |
| `--isolate-sessions` | each session runs in its own Python process (a real restart), same log and run_id |
| `--cases ID…`, `--categories CAT…`, `--sleep S` | subsets and free-tier rate limits |

**NLU metrics (Task 2b):** intent accuracy, slot **precision**, recall and F1 (a wrong or extra
detail lowers precision; `title` is not scored separately when the `book_id` is there, as it is
only its display name), missing-detail accuracy and exact-frame accuracy, each for all, hard
(missing details, several asks) and easy cases. Definitions: `eval/metrics.py`.
Free API tiers have per-minute token limits: use `--sleep 2` and/or `--cases MS1 MS2 …`.
**Every report number comes from the log:** NLU metrics (overall / hard / easy) are recomputed from
`case_result` and `nlu_case` events, expected-vs-actual of every check is in `case_result`, and the
memory / budget comparisons write `ltm_eval`, `stm_eval` and `budget_eval` events
(`tests/test_open_issues.py` checks that the log-derived numbers equal the scripts' own output).

`tests/test_defect_fixes.py` holds one regression test per defect fixed after the gap
review (forget residue, log leak, budget accounting, false duplicate, silent model
failure, missing failure cases, guard ablation). Open items that are not code fixes
are listed in `docs/ServiceMate_V20_Open_Issues.pdf`.

**Reproducibility:** model id, provider, endpoint, temperatures, max tokens, prompt version,
budget, memory settings, fault injection and seed are written in the `run_start` and
`session_start` log events, together with `env`: Python version, OS, versions of streamlit /
pandas / requests / python-dotenv / pytest / tiktoken and the git commit (`git_dirty` = uncommitted
changes). The database is reset from the seed for every case; dates come from the session date,
never the wall clock. `scripts/run_all_experiments.sh` writes `requirements-lock.txt`
(`pip freeze` of the environment that produced the numbers); `requirements.txt` keeps ranges.

| Model used | Provider / endpoint | Quantisation |
|---|---|---|
| `gemma-4-26b-a4b-it` (model A) | Gemini API free tier, `https://generativelanguage.googleapis.com/v1beta/openai` | served by Google (open weights; serving precision not published) |
| `gemini-3.5-flash-lite` (model B) | Gemini API free tier, same endpoint | proprietary, served by Google |
| `qwen2.5:3b` (optional local, VDI / offline demo) | Ollama, `http://localhost:11434/v1` | Ollama default tag – check with `ollama show qwen2.5:3b` |

Both API models are used on Google AI Studio's **free tier** (API key from aistudio.google.com, no card).
Gemma 4 has no paid tier, so its logged cost is 0 and the monthly cost (Task 5c) prices the measured
tokens at Flash-Lite's paid rate (`PRICE_MODEL`, `servicemate/config.py` `PRICES_PER_M`). Free-tier
limits are per project and change without notice: check them at aistudio.google.com/rate-limit.
Gemma 4 writes its thinking as `<thought>…</thought>` before the answer (up to ~1,200 tokens, so
`SM_MAXTOK_NLU/REACT/RESPOND` = 4096 each in `.env`; an open policy question needed > 1,500); `llm.py` removes it and logs its size as `reasoning_tokens`. The free endpoint often answers *503 high demand*; the client retries
(5xx back-off) and an evaluation run stops cleanly if a daily quota is used up – rerun with `RESUME=1`.
Earlier Groq models (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`) are no longer available to the
project's key; gpt-oss support (tool-call recovery, reasoning tokens) is kept in `llm.py`.

### Final runs and submission (OI-12 … OI-18)
1. Commit all code first – a code change after the final runs means running them again.
2. Put the real model in `.env`; start the app once – the health check must not show the red banner.
3. `MODEL_B=gemini-3.5-flash-lite ./scripts/run_all_experiments.sh` (Git Bash on Windows / VDI). If it is
   interrupted (network, quota, laptop asleep), run it again with `RESUME=1` in front: finished steps are skipped.
   It archives any old log, so `logs/servicemate_log.jsonl` holds only the final runs, and ends with a
   check that no model call failed outside FL6/FL7. Console evidence is kept in `results/*_output.txt`.
4. Two members fill in `results/quality_sheet_final_react_rater{A,B}.csv` independently, then
   `python eval/sample_replies.py score results/quality_sheet_final_react_raterA.csv results/quality_sheet_final_react_raterB.csv`.
5. `./scripts/finalize_submission.sh` – adds the unedited log, `requirements-lock.txt` and `results/`
   (`git add -f`), records the log's SHA-256 in `results/log_sha256.txt`, commits and creates the
   annotated tag `assignment-1`. It prints the push commands; never open or edit the log before this.

## 6. Submission checklist
- [ ] Variant calculation + all four BITS IDs on page 1 of report.pdf; GitHub + video links on page 1
- [ ] `git tag assignment-1 && git push origin assignment-1`; faculty added to the repo
- [ ] Unedited `logs/servicemate_log.jsonl` committed; numbers in the report match `eval/report_from_log.py`
- [ ] Contribution matrix (BITS ID, part owned, files/functions, commit links, video timestamps)
- [ ] ZIP named `<BITS_ID>_V20_MP1.zip` with report.pdf + repo copy at the tag
- [ ] AI assistance disclosed in the report

## 7. Known limitations
Synthetic single-library data; payments are simulated; the rule-based mock is
English/Hinglish keyword based; the token count without `tiktoken` is a
heuristic (provider-reported usage is logged for real models); the summary
buffer with the mock uses an extractive summariser.
