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
| `.env` | Use |
|---|---|
| `SM_PROVIDER=mock` (default) | Offline, no key. A **deterministic rule-based stand-in** with the same interfaces (NLU JSON, ReAct steps). Good for demos, tests and locked-down machines. It is not an LLM – report LLM results from a real provider. |
| `SM_PROVIDER=openai_compat` + `SM_BASE_URL`, `SM_MODEL`, `SM_API_KEY` | Any OpenAI-compatible server: Groq (`https://api.groq.com/openai/v1`, `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`), OpenAI, Gemini's OpenAI endpoint, OpenRouter, **Ollama** (`http://localhost:11434/v1`, e.g. `qwen2.5:3b`). |

You can also switch provider/model in the sidebar (the key typed there stays in memory only).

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
  prompts/                   system_prompt_v1.txt, system_prompt_v2.txt, nlu_zero_shot.txt, nlu_few_shot.txt, react_prompt.txt …
tests/test_cases.json        Fixed test plan: 52 cases (see docs/REPORT_GUIDE.md for coverage)
tests/test_*.py              Unit tests (pytest)
eval/run_tests.py            Runs the test plan; A/B flags for every experiment
eval/compare_stm.py | compare_ltm.py | compare_budget.py     Tasks 4b, 4c, 4e
eval/report_from_log.py      All report numbers + monthly cost FROM THE LOG
scripts/lifecycle_demo.py    Task 1d    scripts/restart_demo.py  Task 3d    scripts/cli_chat.py  terminal chat
scripts/run_all_experiments.sh  every experiment in order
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
python -m pytest -q tests                         # unit tests (34, incl. regression tests for the fixed defects and OI-01..03)
python eval/run_tests.py --tag my_run             # 52 end-to-end cases → results/my_run_summary.json
./scripts/run_all_experiments.sh                  # all report experiments, one log
python eval/report_from_log.py --cost --before nofast --after final_react
python eval/report_from_log.py --tags final_react --checks changing_rules   # expected vs actual, every check (Task 6)
python eval/report_from_log.py --evals            # memory / budget comparisons, from the log (Task 4)
```
Free API tiers have per-minute token limits: use `--sleep 2` and/or `--cases MS1 MS2 …`.
**Every report number comes from the log:** NLU metrics (overall / hard / easy) are recomputed from
`case_result` and `nlu_case` events, expected-vs-actual of every check is in `case_result`, and the
memory / budget comparisons write `ltm_eval`, `stm_eval` and `budget_eval` events
(`tests/test_open_issues.py` checks that the log-derived numbers equal the scripts' own output).

`tests/test_defect_fixes.py` holds one regression test per defect fixed after the gap
review (forget residue, log leak, budget accounting, false duplicate, silent model
failure, missing failure cases, guard ablation). Open items that are not code fixes
are listed in `docs/ServiceMate_V20_Open_Issues.pdf`.

**Reproducibility:** model id, temperatures, prompt version, budget, memory
settings, fault injection and seed are written in the `session_start` / `run_start`
log events; the database is reset from the seed for every case; dates come from
the session date, never the wall clock. Library versions: `pip freeze > results/pip_freeze.txt`.

**Final log:** `scripts/run_all_experiments.sh` archives any old log first, so
`logs/servicemate_log.jsonl` holds only the final runs. Commit it unedited:
`git add -f logs/servicemate_log.jsonl`.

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

## 8. AI assistance
Parts of this code base were drafted with an AI assistant (Claude, Anthropic)
and then reviewed, run and modified by the team. Each member must be able to
explain and reproduce the parts they own.
