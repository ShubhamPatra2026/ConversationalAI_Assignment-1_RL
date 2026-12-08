#!/usr/bin/env bash
# Runs every experiment needed for the report, in order, writing to ONE log (OI-12).
# Configure the real model in .env first (SM_PROVIDER / SM_BASE_URL / SM_MODEL / SM_API_KEY)
# and start the app once: the health check must NOT show the red banner.
#
#   MODEL_B=gemini-3.5-flash-lite ./scripts/run_all_experiments.sh          (model A = SM_MODEL in .env)
#   RESUME=1 MODEL_B=gemini-3.5-flash-lite ./scripts/run_all_experiments.sh # after an interruption
#
#   MODEL_B   second model for Task 5a, e.g. gemini-3.5-flash-lite (required; ALLOW_NO_MODEL_B=1 skips it)
#   SLEEP     pause in seconds between test cases (free-tier rate limits)
#   CONV_PER_DAY / TURNS_PER_CONV   workload for the monthly cost estimate (Task 5c) - justify it in the report
#   ALLOW_MOCK=1   allow a dry run with the offline mock (numbers are NOT model results)
#   RESUME=1       continue after an interruption (network, daily limit, laptop asleep): keeps the log and
#                  skips every step that already finished; an unfinished step is run again from its start
#                  (report_from_log.py always uses the LATEST complete run of a tag)
#
# Every run that is compared with final_react uses --isolate-sessions too, so latency is comparable.
set -eo pipefail
cd "$(dirname "$0")/.."
export SM_STOP_ON_DAILY_LIMIT=1      # every script stops if the provider's daily quota runs out (no fallback results)
export SM_MAX_RETRIES="${SM_MAX_RETRIES:-20}"   # free endpoints answer "503 high demand" for minutes at a time
SLEEP="${SLEEP:-0}"
CONV_PER_DAY="${CONV_PER_DAY:-400}"
TURNS_PER_CONV="${TURNS_PER_CONV:-6}"
PY="${PYTHON:-python}"

MODEL_A="$($PY -c 'from servicemate.config import get_settings as g; s=g(); print(s.model)')"
PROVIDER="$($PY -c 'from servicemate.config import get_settings as g; s=g(); print(s.provider)')"
if [ "$PROVIDER" = "mock" ] && [ "${ALLOW_MOCK:-0}" != "1" ]; then
  echo "SM_PROVIDER is 'mock' - set the real model in .env first (or ALLOW_MOCK=1 for a dry run)." >&2
  exit 1
fi
if [ -z "$MODEL_B" ] && [ "${ALLOW_NO_MODEL_B:-0}" != "1" ]; then
  echo "Set MODEL_B (second model for Task 5a), e.g. MODEL_B=gemini-3.5-flash-lite" >&2
  exit 1
fi
# price used for the monthly cost (Task 5c): model A's own price, or - for a model with no paid tier
# (Gemma on the Gemini API is free only) - model B's paid price. Override with PRICE_MODEL=<id>.
if [ -z "$PRICE_MODEL" ]; then
  PRICE_MODEL="$($PY -c "import sys; from servicemate.config import PRICES_PER_M as P; a,b=sys.argv[1],sys.argv[2]; print(a if sum(P.get(a,(0,0)))>0 or not b else b)" "$MODEL_A" "${MODEL_B:-}")"
fi
echo "Model A: $MODEL_A ($PROVIDER)   Model B: ${MODEL_B:-none}   cost priced at: $PRICE_MODEL"

mkdir -p results
if [ "${RESUME:-0}" = "1" ] && [ -f logs/servicemate_log.jsonl ]; then
  echo "RESUME=1: continuing the existing log; finished steps are skipped."
else
  if [ -f logs/servicemate_log.jsonl ]; then
    mv logs/servicemate_log.jsonl "logs/archive_$(date +%Y%m%d_%H%M%S).jsonl"
    echo "Archived previous log (final log must contain only final runs)."
  fi
  rm -f results/.done_*
fi
# step NAME command... : runs once; a marker file records that it finished (used by RESUME=1)
step() {
  local name="$1"; shift
  if [ -f "results/.done_$name" ]; then echo "--- skip $name (already finished)"; return 0; fi
  echo; echo "=== $name: $*"
  "$@"
  touch "results/.done_$name"
}
step pytest $PY -m pytest -q tests
$PY -m pip freeze > requirements-lock.txt                                          # OI-10: exact versions of this run

R="$PY eval/run_tests.py --sleep $SLEEP"
# ---- main results + Task 3c, 4c (every session = its own program start) ------------------------------
step final_react $R --tag final_react --isolate-sessions                                            # Tasks 3, 4, 6, 7
step baseline $R --tag baseline --agent baseline --isolate-sessions                              # Task 3c
# ---- Task 2a: system prompt v1 vs v2 with fast path and guard OFF, so the prompt is really measured -----
step prompt_v1_raw $R --tag prompt_v1_raw --prompt v1 --no-fast-path --no-guard
step prompt_v2_raw $R --tag prompt_v2_raw --prompt v2 --no-fast-path --no-guard
# ---- Task 2b: structured output, zero-shot vs few-shot --------------------------------------------------
step nlu_zero $R --tag nlu_zero --nlu zero_shot --nlu-only
step nlu_few $R --tag nlu_few --nlu few_shot --nlu-only
# ---- Task 2d: generation settings per kind of turn, repeated --------------------------------------------
step nlu_t00 $R --tag nlu_t00 --nlu-only --temp-nlu 0.0 --repeat 3                             # NLU: consistency
step nlu_t07 $R --tag nlu_t07 --nlu-only --temp-nlu 0.7 --repeat 3
step react_t00 $R --tag react_t00 --temp-react 0.0 --repeat 2 --categories multi_step business_rule   # ReAct: steps, success
step react_t03 $R --tag react_t03 --temp-react 0.3 --repeat 2 --categories multi_step business_rule
step respond_t03 $R --tag respond_t03 --temp-respond 0.3 --no-fast-path --no-guard --repeat 2 --categories changing_rules multi_ask  # replies
step respond_t07 $R --tag respond_t07 --temp-respond 0.7 --no-fast-path --no-guard --repeat 2 --categories changing_rules multi_ask
# ---- Task 5b (before optimisation) and Task 6 (own improvement switched off) ------------------------------
step nofast $R --tag nofast --no-fast-path --isolate-sessions
step noguard $R --tag noguard --no-guard --isolate-sessions
# ---- Task 5a: second model ----------------------------------------------------------------------------------
if [ -n "$MODEL_B" ]; then
  step model_b $R --tag model_b --model "$MODEL_B" --isolate-sessions
fi
# ---- Task 4: memory and budget comparisons ----------------------------------------------------------------
step compare_stm $PY eval/compare_stm.py
step compare_ltm $PY eval/compare_ltm.py
step compare_budget $PY eval/compare_budget.py
# ---- Task 1d, 3d, 4c console evidence (kept for the appendix) ---------------------------------------------
step lifecycle_demo bash -o pipefail -c "$PY scripts/lifecycle_demo.py | tee results/lifecycle_demo_output.txt"
step restart_demo bash -o pipefail -c "$PY scripts/restart_demo.py | tee results/restart_demo_output.txt"
step returning_customer_demo bash -o pipefail -c "$PY scripts/returning_customer_demo.py | tee results/returning_customer_demo_output.txt"
# ---- Task 7a: rating sheets for two raters -------------------------------------------------------------------
step sample_replies $PY eval/sample_replies.py sample --tag final_react --n 30 --seed 7
# ---- Report numbers, all recomputed from the log ---------------------------------------------------------------
REP="$PY eval/report_from_log.py"
$REP --tags final_react nofast --cost --before nofast --after final_react --conversations-per-day "$CONV_PER_DAY" \
     --turns-per-conversation "$TURNS_PER_CONV" --price-model "$PRICE_MODEL" \
     --checks changing_rules --evals --state MD6 MA4 | tee results/report_output.txt
$REP --tags prompt_v1_raw prompt_v2_raw --compare prompt_v1_raw prompt_v2_raw | tee results/compare_prompt.txt   # 2a
$REP --tags nlu_t00 nlu_t07 react_t00 react_t03 respond_t03 respond_t07 | tee results/generation_settings.txt     # 2d
$REP --tags final_react baseline --compare final_react baseline | tee results/compare_baseline.txt                # 3c
$REP --tags final_react nofast --compare nofast final_react | tee results/compare_optimisation.txt                 # 5b
$REP --tags final_react noguard --compare final_react noguard | tee results/compare_guard.txt                     # 6
if [ -n "$MODEL_B" ]; then
  $REP --tags final_react model_b --compare final_react model_b | tee results/compare_models.txt                   # 5a
  $REP --tags model_b --cost --before model_b --after model_b --price-model "$MODEL_B" \
       --conversations-per-day "$CONV_PER_DAY" --turns-per-conversation "$TURNS_PER_CONV" | tee results/cost_model_b.txt
fi

# ---- Did any model call fail where it should not? (FL6/FL7 inject failures on purpose) ------------------------------
$PY - <<'EOF'
import json
bad = {}
for line in open("logs/servicemate_log.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("event") == "llm_call" and not r.get("ok", True) and r.get("case_id") not in ("FL6", "FL7"):
        bad[r.get("run_tag")] = bad.get(r.get("run_tag"), 0) + 1
if bad:
    print("\n!! WARNING: failed model calls outside FL6/FL7:", bad, "- check event=llm_call ok=false before using the numbers")
else:
    print("\nNo unexpected model-call failures.")
EOF
echo "All done. Results in results/, log in logs/servicemate_log.jsonl."
echo "Next: two members fill in results/quality_sheet_final_react_rater{A,B}.csv, then"
echo "  $PY eval/sample_replies.py score results/quality_sheet_final_react_raterA.csv results/quality_sheet_final_react_raterB.csv"
echo "and finally ./scripts/finalize_submission.sh (commits the unedited log and creates the assignment-1 tag)."
