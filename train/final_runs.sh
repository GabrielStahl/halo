#!/usr/bin/env bash
# The final runs on the held-out splits, once the models are chosen on dev: each model on test (60 seen-form + 90
# unseen-form dialogs) and fresh (default fresh seed, 100 dialogs) x the standard and the harder (headline) citizen
# x seeds 1-3, plus static extraction on test with each citizen and seed. One H200 job per model and split on Modal,
# launched LAUNCH_STAGGER_S (30) apart, then one CPU job for the intervals (each split by seen and unseen forms, and
# test + fresh pooled, the claims' unit) and the manifest's result numbers (`result.baseline`, `result.value`,
# `result.points`) for the first candidate against the baseline. The manifest is written only when every GPU job
# succeeded and every expected run's result is complete (`eval.run --check-complete`).
#
# Resumable: every run passes `eval.run --skip-complete` (it does nothing when its result file already scores every
# case on this commit with the same pins; a short, unreadable or other-commit file reruns), and the job commits the
# Volume after each run, so a job that dies keeps what it finished and the same command again runs only what is
# missing. A results folder belongs to one commit (its COMMIT file): the script refuses to resume from another.
# Launch from a checkout fixed at the finals commit (`git worktree add ../halo-finals <commit>`) and commit nothing
# there between attempts.
#
# Job timeouts come from the counts: 1.5 x (dialogs x SECONDS_PER_DIALOG + static transcripts x SECONDS_PER_STATIC
# + runs x SECONDS_PER_RUN) + STARTUP_MIN. Measured on H200: seconds per dialog from the results' `seconds` over the
# frozen dev rows (3 seeds, 64 dialogs open) and select-sft-v31; per-run overhead from the dev rehearsal (Dec 6):
#   dialog: base standard prompt 7.0 (harder citizen) / 6.5 (standard), base best prompt 8.2 / 7.7, SFT v3.1 step
#     100 5.8 / 3.9; the timeout charges the slowest, 8.2, to every model and citizen
#   static: 0.4-0.65 per transcript; charged 0.7
#   per run (process start, weights load, warm-up; not in a result's `seconds`): 14-36 s; charged 60
# Expected job times (cost at $5/h per H200): base test ~1.9 h, base fresh ~1.2 h, candidate test ~1.5 h, candidate
# fresh ~0.9 h: ~5.4 GPU-hours, ~$27 for base + one candidate (+~$18 with base best prompt as a third row, ~2.2 h
# and ~1.4 h). Timeouts: test 229 min, fresh 142 min. The CPU job costs cents.
#
# Usage: train/final_runs.sh RULES BASELINE CANDIDATE [MORE...]
#   each model is "<hub id or merged path>[,<prompt>]" (prompt default standard); the registered finals:
#   train/final_runs.sh g1_proposed mistralai/Ministral-3-8B-Instruct-2512-BF16 \
#     /mnt/halo/checkpoints/sft-v31/checkpoint-100-merged
# Writes /mnt/halo/results/final-<rules>/{COMMIT,<runs>.json,ci.json,ci.md,manifest.json} on the Volume.
# A rehearsal on dev writes elsewhere and no manifest (test and fresh go only to final-<rules>, which takes only
# the registered layout), and with LIMIT no intervals (eval.intervals pools no --limit run):
#   RESULTS_NAME=rehearsal-x SPLITS="dev" SEEDS=1 CITIZENS=scripted_hard LIMIT=3 train/final_runs.sh ...
# Static extraction runs in the job of every split but fresh. DRY_RUN=1 prints each job's timeout and command.
# The LLM-citizen and teacher rows run apart: one LLM-citizen seed would break the intervals' equal-seeds check.
set -euo pipefail
RULES=${1:?scoring-rules preset, e.g. g1_proposed}
shift
[ $# -ge 2 ] || { echo "give the baseline and at least one candidate model" >&2; exit 1; }
MODAL=${MODAL:-modal}
VOLUME=${HALO_VOLUME:-halo-runs}
SPLITS=${SPLITS:-test fresh}
SEEDS=${SEEDS:-1 2 3}
CITIZENS=${CITIZENS:-scripted_hard scripted}
LIMIT=${LIMIT:-}
NAME=${RESULTS_NAME:-final-$RULES}
OUT=/mnt/halo/results/$NAME
LAUNCH_STAGGER_S=${LAUNCH_STAGGER_S:-30}
RULE_PRESETS="current g1_proposed"  # eval.scoring.RULE_PRESETS
FRESH_CASES=100  # gen.profiles.FRESH_DEFAULT_SIZE
DECISECONDS_PER_DIALOG=82
DECISECONDS_PER_STATIC=7
SECONDS_PER_RUN=60
STARTUP_MIN=10

fail() { echo "$1" >&2; exit 2; }
[[ " $RULE_PRESETS " == *" $RULES "* ]] || fail "unknown scoring-rules preset $RULES: one of $RULE_PRESETS"
[ -z "$LIMIT" ] || [[ $LIMIT =~ ^[1-9][0-9]*$ ]] || fail "LIMIT must be a positive integer"
[[ $NAME != */* && $NAME != *..* ]] || fail "RESULTS_NAME must be a folder name, without / or .."
uniq_words() { local w seen=" "; for w in "$@"; do [[ $seen == *" $w "* ]] || { seen="$seen$w "; echo "$w"; }; done; }
# shellcheck disable=SC2086
SPLITS=$(uniq_words $SPLITS | tr '\n' ' ')
mapfile -t MODELS < <(uniq_words "$@")
if [ "$NAME" = "final-$RULES" ]; then
  [ -z "$LIMIT" ] && [ "$SEEDS" = "1 2 3" ] && [ "$CITIZENS" = "scripted_hard scripted" ] \
    || fail "$NAME takes only the registered runs: unset LIMIT, SEEDS and CITIZENS, or set RESULTS_NAME=rehearsal-..."
  for split in $SPLITS; do
    [[ $split == test || $split == fresh ]] || fail "$NAME holds only test and fresh, not $split"
  done
else
  [[ $NAME == rehearsal-* ]] || fail "RESULTS_NAME must be final-$RULES or rehearsal-..."
  for split in $SPLITS; do
    [[ $split != test && $split != fresh ]] || fail "$split runs only as the finals, into final-$RULES"
  done
fi

model_id() {  # the id eval.intervals gives a model: its last path part, "+<prompt>" unless standard
  local path=${1%%,*} prompt=standard
  [[ $1 == *,* ]] && prompt=${1#*,}
  path=${path%/}
  echo "${path##*/}$([ "$prompt" = standard ] || echo "+$prompt")"
}
ids=" "
for spec in "${MODELS[@]}"; do
  id=$(model_id "$spec")
  [[ $ids != *" $id "* ]] || fail "two models share the id $id, which the intervals could not tell apart"
  ids="$ids$id "
done
[ ${#MODELS[@]} -ge 2 ] || fail "give the baseline and at least one other candidate model"

git diff --quiet HEAD -- || { echo "uncommitted changes: commit them first, results record the commit" >&2; exit 1; }
COMMIT=$(git rev-parse HEAD)
# A resume must run on the commit the folder's results ran on, or the intervals refuse to pool them.
if stored=$("$MODAL" volume get "$VOLUME" "results/$NAME/COMMIT" - 2>&1); then
  [ "$stored" = "$COMMIT" ] \
    || fail "$OUT holds results of commit $stored, not $COMMIT: resume from a checkout of it (git worktree add ../halo-finals $stored)"
elif [[ $stored != *"does not exist"* ]]; then
  fail "cannot read $OUT/COMMIT to check the commit: $stored"
fi
EVAL="EVAL_GIT_COMMIT=$COMMIT python -m eval.run --scoring-rules $RULES --out $OUT --skip-complete${LIMIT:+ --limit $LIMIT}"

cases() {  # the cases one run of a split scores
  local n
  if [ "$1" = fresh ]; then n=$FRESH_CASES; else n=$(grep -c . "eval/data/$1.jsonl"); fi
  [ -n "$LIMIT" ] && [ "$LIMIT" -lt "$n" ] && n=$LIMIT
  echo "$n"
}
runs() {  # model spec, split: one command per dialog and static run; a local checkpoint must stop on EOS
  local model=${1%%,*} prompt=standard flags=""
  [[ $1 == *,* ]] && prompt=${1#*,}
  [[ $model == /* ]] && flags=" --require-clean-stops"
  for s in $SEEDS; do
    for citizen in $CITIZENS; do
      echo "$EVAL --split $2 --citizen $citizen --model $model --prompt $prompt --seed $s$flags"
    done
    if [ "$2" != fresh ]; then
      for citizen in $CITIZENS; do
        echo "$EVAL --split $2 --task static --citizen $citizen --model $model --prompt $prompt --seed $s$flags"
      done
    fi
  done
}
timeout_min() {  # split, number of runs: 1.5 x the measured time of the job, plus the container start
  local n runs=$2 dialogs statics
  n=$(cases "$1")
  dialogs=$(( $(wc -w <<< "$SEEDS") * $(wc -w <<< "$CITIZENS") * n ))
  statics=$([ "$1" = fresh ] && echo 0 || echo "$dialogs")
  local seconds=$(( (dialogs * DECISECONDS_PER_DIALOG + statics * DECISECONDS_PER_STATIC) / 10 + runs * SECONDS_PER_RUN ))
  echo $(( (3 * seconds / 2 + 59) / 60 + STARTUP_MIN ))
}
# The job claims the folder for this commit (or stops on another's), then every run goes ahead, the Volume is
# committed after each, and the job exits non-zero at the end if any failed.
job_cmd() {
  local cmd="export HF_HUB_OFFLINE=1; mkdir -p $OUT;" run
  cmd="$cmd if [ -f $OUT/COMMIT ] && [ \"\$(cat $OUT/COMMIT)\" != $COMMIT ]; then echo \"$OUT holds another commit's results\" >&2; exit 3; fi;"
  cmd="$cmd echo $COMMIT > $OUT/COMMIT; rc=0;"
  while read -r run; do cmd="$cmd $run || rc=1; touch \"\$HALO_COMMIT_REQUEST\";"; done <<< "$1"
  echo "$cmd exit \$rc"
}

pids=()
launched=0
for spec in "${MODELS[@]}"; do
  for split in $SPLITS; do
    jobs=$(runs "$spec" "$split")
    minutes=$(timeout_min "$split" "$(wc -l <<< "$jobs")")
    if [ -n "${DRY_RUN:-}" ]; then
      echo "[job $(model_id "$spec") $split] timeout $minutes min: $(job_cmd "$jobs")"
      continue
    fi
    # Modal has refused simultaneous app creations.
    [ $launched -eq 0 ] || sleep "$LAUNCH_STAGGER_S"
    "$MODAL" run train/modal_app.py --gpu H200 --timeout-min "$minutes" --cmd "$(job_cmd "$jobs")" &
    pids+=($!)
    launched=$((launched + 1))
  done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done

BASELINE=$(model_id "${MODELS[0]}")
PAIRS=""
for spec in "${MODELS[@]:1}"; do PAIRS="$PAIRS --pair $(model_id "$spec") $BASELINE"; done
INTERVALS="python -m eval.intervals --results $OUT --scoring-rules $RULES$PAIRS --out $OUT/ci.json"
if [ -n "$LIMIT" ]; then echo "no intervals: eval.intervals pools no --limit run" >&2; exit $rc; fi
if [ "$NAME" != "final-$RULES" ]; then
  CPU_CMD="$INTERVALS > $OUT/ci.md"
elif [ $rc -ne 0 ]; then
  echo "a GPU job failed: intervals without the manifest; rerun the same command to finish the missing runs" >&2
  CPU_CMD="$INTERVALS > $OUT/ci.md"
else
  # The manifest only from the full set, whichever SPLITS this launch ran: every registered run complete on this commit.
  CPU_CMD="missing=0;"
  for spec in "${MODELS[@]}"; do
    for split in test fresh; do
      while read -r run; do CPU_CMD="$CPU_CMD $run --check-complete || missing=1;"; done <<< "$(runs "$spec" "$split")"
    done
  done
  CPU_CMD="$CPU_CMD manifest='--manifest $OUT/manifest.json';"
  CPU_CMD="$CPU_CMD if [ \$missing != 0 ]; then echo 'incomplete results: no manifest' >&2; manifest=''; fi;"
  CPU_CMD="$CPU_CMD $INTERVALS \$manifest > $OUT/ci.md || exit 1; exit \$missing"
fi
if [ -n "${DRY_RUN:-}" ]; then echo "[intervals] $CPU_CMD"; exit 0; fi
"$MODAL" run train/modal_app.py --gpu none --timeout-min 60 --cmd "$CPU_CMD" || rc=1
exit $rc
