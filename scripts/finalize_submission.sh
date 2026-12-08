#!/usr/bin/env bash
# OI-13 + OI-18: commit the UNEDITED log and the results of the final runs, then create the
# annotated tag that faculty mark. Run it after scripts/run_all_experiments.sh and after the
# quality rating has been scored. It does not push - it prints the push commands at the end.
#
#   ./scripts/finalize_submission.sh            # first time
#   FORCE=1 ./scripts/finalize_submission.sh    # something changed after tagging: move the tag
set -eo pipefail
cd "$(dirname "$0")/.."
LOG=logs/servicemate_log.jsonl
TAG=assignment-1

[ -f "$LOG" ] || { echo "No $LOG - run scripts/run_all_experiments.sh first." >&2; exit 1; }
grep -q '"run_tag": "final_react"' "$LOG" || { echo "$LOG has no final_react run - is this the final log?" >&2; exit 1; }
if [ -n "$(git status --porcelain --untracked-files=no -- servicemate eval scripts app.py tests data/rules.json)" ]; then
  echo "WARNING: uncommitted changes in code files:" >&2
  git status --short --untracked-files=no -- servicemate eval scripts app.py tests data/rules.json >&2
  echo "The numbers must come from the committed code. If these are real code changes (not only line endings)," >&2
  echo "commit them and re-run the experiments first. Continue anyway? [y/N]" >&2
  read -r ans
  [ "$ans" = "y" ] || exit 1
fi

# fingerprint of the log as produced by the runs: anyone can check it was not edited afterwards
if command -v sha256sum >/dev/null; then sha256sum "$LOG" > results/log_sha256.txt
else python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(), sys.argv[1])" "$LOG" > results/log_sha256.txt; fi
echo "Log fingerprint: $(cat results/log_sha256.txt)"

git add -f "$LOG"
[ -f requirements-lock.txt ] && git add -f requirements-lock.txt
shopt -s nullglob
files=(results/*.json results/*.csv results/*.txt)
[ ${#files[@]} -gt 0 ] && git add -f "${files[@]}"
git commit -m "Final runs: unedited log, results and package lock (Group 127, V20)" || echo "(nothing new to commit)"

if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  if [ "${FORCE:-0}" = "1" ]; then
    git tag -f -a "$TAG" -m "Assignment 1 final submission (Group 127, V20)"
    echo "Moved tag $TAG to $(git rev-parse --short HEAD). Push it with:"
    echo "  git push origin HEAD && git push -f origin $TAG"
  else
    echo "Tag $TAG already exists (at $(git rev-parse --short "$TAG")). Use FORCE=1 to move it." >&2
    exit 1
  fi
else
  git tag -a "$TAG" -m "Assignment 1 final submission (Group 127, V20)"
  echo "Created tag $TAG at $(git rev-parse --short HEAD). Push it with:"
  echo "  git push origin HEAD && git push origin $TAG"
fi
echo "Then build the ZIP from the tag:  git archive --format=zip -o repo_at_$TAG.zip $TAG"
