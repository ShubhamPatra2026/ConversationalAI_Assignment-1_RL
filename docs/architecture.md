# ServiceMate V20 – Architecture (Task 1b)

```mermaid
flowchart LR
    U([Member]) -->|chat| UI["UI<br/>app.py (Streamlit)<br/>scripts/cli_chat.py"]
    UI -->|handle(text)| CM["Conversation manager<br/>agent.py · ServiceMate.handle()"]

    subgraph Understand
      NLU["nlu.py · NLU.understand()<br/>fast path → LLM JSON → validate_frame()<br/>→ repair / re-prompt → rule_based_nlu()"]
    end
    CM --> NLU
    NLU -->|frame| CM

    CM -->|route ROUTE{}| R{{"fixed · workflow · agent"}}
    R -->|fixed| TPL["responder.py<br/>templates (refusal, confirm,<br/>missing detail, memory recall)"]
    R -->|workflow| WF["ServiceMate._run_intent()<br/>one read tool → _compose()"]
    R -->|agent| RA["react.py · ReactAgent.run()<br/>think → act → observe (≤6 steps)<br/>BaselineAgent (plan-and-execute)"]

    RA -->|chat()| LLM[("llm.py · LLMClient<br/>OpenAICompatClient / MockLLM")]
    NLU -->|chat()| LLM
    WF -->|chat()| LLM

    RA --> TX["tools.py · ToolExecutor<br/>call() = read / PREVIEW<br/>execute_change() = APPLY after 'yes'<br/>validate_args · ownership · idempotency"]
    WF --> TX
    CM -->|_apply_pending() after confirmation| TX
    TX --> DB[("SQLite data/library.db<br/>db.py: members, books, copies,<br/>loans, reservations, charges,<br/>payments, idempotency")]
    TX --> RB["rules.py · RuleBook<br/>get(rule, session_date)<br/>compute_overdue_fine()"]
    RB --> RJ[("data/rules.json<br/>versioned rules")]

    CM --> G["guards.py · check_reply()<br/>success claims + number grounding"]
    CM --> BM["budget.py · BudgetManager.fit()<br/>3,000-token budget, priority cuts"]
    CM <--> ST[("state.py · StateStore<br/>data/state/&lt;member&gt;.json<br/>ConversationState")]
    CM <--> STM["memory.py · WindowMemory /<br/>SummaryBufferMemory (short-term)"]
    CM <--> LTM[("memory.py · LongTermMemory<br/>data/memory.db: facts, episodes")]
    CM --> LOG[("logger.py · JsonlLogger<br/>logs/servicemate_log.jsonl<br/>privacy.redact_obj()")]
    LLM --> LOG
    TX --> LOG
```

## Turn pipeline (`ServiceMate.handle`)

| Step | Code | What happens |
|---|---|---|
| 1 Understand | `NLU.understand` | Structured frame `{intents[], memory[], confirmation, missing[], language}`. Fast path for "yes/no/thanks/what do you remember" (no LLM). LLM output is checked in code (`validate_frame`) and recovered (repair → re-prompt → rule parser). |
| 2 Resolve pending | `handle` A–C | A pending change waits for **yes/no**; a pending memory save waits for **consent**; an interrupted task from an earlier session is offered for resume and **re-checked under today's rules**. |
| 3 Fill details | `_run_intent` | Carry-over from conversation state (`recent_slot`), saved preference (preferred branch), else ask for exactly the missing detail. |
| 4 Route | `ROUTE` | fixed / workflow / ReAct agent (see Task 1c table in README). |
| 5 Plan–act–observe | `ReactAgent.run` | Own ReAct loop with stopping rules S1–S6; a data-changing tool only **previews**; transient errors retried twice; repeated failing calls blocked. |
| 6 Confirm & apply | `_apply_pending` → `ToolExecutor.execute_change` | Re-validates inside a DB transaction; idempotency key prevents duplicates; episode written to long-term memory. |
| 7 Respond | `_compose` + `guards.check_reply` | LLM reply grounded on tool facts; guard replaces any reply with unsupported success claims or ungrounded ₹/day numbers by the template (`SM_GUARD=0` = ablation: check + log only). Every prompt (ReAct steps and replies, incl. tool definitions, scratchpad and facts) is built by `ServiceMate.build_prompt` under the token budget; the measured size is logged. |
| 8 Persist | `StateStore.save`, `JsonlLogger.log` | State saved atomically after every step; every LLM/tool call logged with tokens, latency, cost, rule citations. |

## Main design choices and rejected alternatives

| Choice | Why | Rejected alternative |
|---|---|---|
| Rules in a versioned JSON file, resolved in code by session date | Correctness cannot depend on the LLM remembering the right version; admin can publish a rule without code change | Rules written in the system prompt (model mixes old/new values; can't be tested) |
| Fines accrue per day at the rate valid on that day; cap/thresholds use session date | No retroactive penalty; matches how a real library would publish a fee change | Charging the whole overdue period at the new rate (retroactive, unfair, contestable) |
| Preview → confirm → apply with idempotency key | "Never claim a booking that did not happen"; a repeated "yes" or a crash cannot duplicate | Letting the LLM call the write tool directly after it believes the customer agreed |
| Router: fixed / workflow / agent | Cheapest pattern that solves each request; ReAct only for dependent multi-step tasks | ReAct for everything (more tokens, more latency, more chances to go wrong) |
| State outside the LLM (JSON file) | Restartable, inspectable, testable | Relying on chat history only |
| Long-term memory in SQLite with consent flag, supersede-on-update, hard delete on forget | Simple, local, auditable; per-member isolation by `member_id` in every query | Vector DB (overkill for < 20 facts per member, harder to guarantee deletion) |
| OpenAI-compatible HTTP client + offline mock | One code path for Groq / OpenAI / Gemini / Ollama; demo works on a locked-down VDI | Provider SDKs (version lock-in), LangChain agents (hides the loop we must show) |
