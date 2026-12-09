# System prompt changelog (Task 2a)

## v1 (`system_prompt_v1.txt`) – first draft
One line: role + "be friendly". No session date, no rules, no scope, no honesty rules.

Problems we expected / measure with `eval/run_tests.py --prompt v1`:
* answers rule questions from the model's own knowledge → wrong or OLD fee (guard: "ungrounded amount")
* claims "I have reserved it" before the member confirmed (guard: "unsupported success claim")
* engages with out-of-scope requests

## v2 (`system_prompt_v2.txt`) – improved
| Change | Why | Metric to compare (v1 → v2) |
|---|---|---|
| Inject session date + "RULES VALID TODAY" snapshot (from RuleBook) and upcoming changes | Challenge 5: only today's version may be used | rule-question accuracy (CR cases), guard `ungrounded amount` count |
| Hard rule 2/3: never claim a change without ok=true tool result; changes only after confirmation | Company complaint #2 | guard `unsupported success claim` count, false-success rate |
| Explicit scope + one-sentence refusal | Out-of-scope handling | OOS pass rate |
| Ask for exactly the missing detail | Missing-detail cases | MD pass rate |
| Consent before remembering; only use relevant memory | Privacy (4d) | – |
| Style: ≤4 sentences, ₹, ISO dates | Shorter replies = fewer output tokens | completion tokens / reply |

Fill in the measured numbers from `results/prompt_v1_summary.json` vs `results/final_react_summary.json`
and the `guard` counts from `python eval/report_from_log.py --tags prompt_v1 final_react`.

## ReAct planner prompt (`react_prompt.txt`) – fixes after the first real-model run (2026-12-09)
| Change | Why (failing case in the first gemma-4-26b run) |
|---|---|
| reserve_book also when no copy is free or check_availability fails | FL1: availability service down → model gave up; RC2: no copy at North → model offered South in free text |
| No home-made yes/no questions about changes | RC2: the member's "yes" to the model's own question could not be acted on |
Code safeguards added at the same time (agent.py): duplicate reservation answered from the database before planning (MS6), and rule answers always state an upcoming rule change (CR1, CR8).
