#!/usr/bin/env bash
# Runs every experiment needed for the report, in order, writing to ONE log.
# Configure the model in .env first (SM_PROVIDER / SM_BASE_URL / SM_MODEL / SM_API_KEY).
# MODEL_B = second model for Task 5a, e.g. llama-3.3-70b-versatile
#
#   ./scripts/run_all_experiments.sh            # uses .env model as model A
#   MODEL_B=llama-3.3-70b-versatile SLEEP=2 ./scripts/run_all_experiments.sh
set -e
cd "$(dirname "$0")/.."
SLEEP="${SLEEP:-0}"
if [ -f logs/servicemate_log.jsonl ]; then
  mv logs/servicemate_log.jsonl "logs/archive_$(date +%Y%m%d_%H%M%S).jsonl"
  echo "Archived previous log (final log must contain only final runs)."
fi
python -m pytest -q tests
python eval/run_tests.py --tag final_react --sleep "$SLEEP"                     # main results (Tasks 3, 4, 6, 7)
python eval/run_tests.py --tag baseline --agent baseline --sleep "$SLEEP"         # Task 3c
python eval/run_tests.py --tag prompt_v1 --prompt v1 --sleep "$SLEEP"             # Task 2a (v1 vs v2 = final_react)
python eval/run_tests.py --tag nlu_zero --nlu zero_shot --nlu-only --sleep "$SLEEP"   # Task 2b
python eval/run_tests.py --tag nlu_few --nlu few_shot --nlu-only --sleep "$SLEEP"
python eval/run_tests.py --tag nlu_t00 --nlu-only --temp-nlu 0.0 --repeat 3 --sleep "$SLEEP"  # Task 2d
python eval/run_tests.py --tag nlu_t07 --nlu-only --temp-nlu 0.7 --repeat 3 --sleep "$SLEEP"
python eval/run_tests.py --tag nofast --no-fast-path --sleep "$SLEEP"             # Task 5b (before optimisation)
python eval/run_tests.py --tag noguard --no-guard --sleep "$SLEEP"               # Task 6 (own improvement: effect = final_react vs noguard)
if [ -n "$MODEL_B" ]; then
  python eval/run_tests.py --tag model_b --model "$MODEL_B" --sleep "$SLEEP"     # Task 5a
fi
python eval/compare_stm.py                                                        # Task 4b
python eval/compare_ltm.py                                                        # Task 4c
python eval/compare_budget.py                                                     # Task 4e
python scripts/lifecycle_demo.py                                                  # Task 1d
python scripts/restart_demo.py                                                    # Task 3d
python eval/report_from_log.py --cost --before nofast --after final_react --checks changing_rules --evals  # Tasks 2b, 4, 5c, 6, 7
echo "All done. Results in results/, log in logs/servicemate_log.jsonl"
