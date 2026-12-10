#!/usr/bin/env bash
# Rerun every dev scoreboard row on the frozen eval (G1), dev splits only (test and fresh: train/final_runs.sh).
# Rows: base (standard prompt), base (best prompt), SFT v1, SFT v2 (checkpoint 146), optionally v3; and the two API
# references, Mistral Large 2512 (standard prompt) and the teacher DeepSeek-V4.1-Flash-1017 (best prompt).
# Per row: dev, dev_unseen and dev_unseen2 x the standard (`scripted`) and the harder (`scripted_hard`, headline)
# citizen x seeds 1-3, plus static extraction on dev with each citizen and seed: 18 dialog runs (1,200 dialogs) and
# 6 static runs (600 transcripts). One H200 job per local row on Modal, in parallel; the API rows run here, one
# after the other, with the keys from .env.
#
# Cost estimate (measured timings, $5/h per H200; API at list prices, not invoices):
#   base row: ~17 min per 100 harder-eval dialogs with the load -> ~3.5 h, ~$18; two rows ~$35
#   SFT row: ~11 min per 100 dialogs with the merge -> ~2.2 h, ~$11; v1 + v2 ~$22, v3 +$11
#   static: under 5 min per row
#   GPU: ~$57 for four rows, ~$68 with v3 (wall time ~3.5 h, the jobs run in parallel)
#   Mistral Large 2512: per 100 harder dialogs ~0.97M tokens in, 66k out (measured); at the assumed list
#     price $0.5 / $1.5 per 1M (no cache discount counted) ~$0.6 -> ~$8 for the row; ~20 min per 100 dialogs at
#     our rate limit -> ~7 h
#   DeepSeek teacher on Nebius: ~1.18M in (1.09M cached at $0.006 per 1M), 113k out at $0.30 / $1.20 per 1M
#     -> ~$0.17 per 100 dialogs, ~$2 for the row, ~1 h
#   Total about $67 (four GPU rows and both API rows), about $78 with v3.
# API rows are best-effort reproducible: the provider may change the model behind a dated ID or its sampling.
#
# Usage: train/rerun_frozen.sh g1_proposed [V3_MERGED_PATH]
#   API_ONLY=1 / GPU_ONLY=1 run one half; API_OUT sets the local result folder of the API rows.
set -euo pipefail
RULES=${1:?scoring-rules preset, e.g. g1_proposed}
V3=${2:-}
MODAL=${MODAL:-modal}
BASE=mistralai/Ministral-3-8B-Instruct-2512-BF16
CK=/mnt/halo/checkpoints
OUT=/mnt/halo/results/frozen-$RULES
API_OUT=${API_OUT:-${HALO_DATA_ROOT:-$HOME}/results/frozen-$RULES}
SLICES="dev dev_unseen dev_unseen2"
CITIZENS="scripted_hard scripted"

# Every result records the commit it ran on, so the tree must be that commit.
git diff --quiet HEAD -- || { echo "uncommitted changes: commit them first, results record the commit" >&2; exit 1; }
COMMIT=$(git rev-parse HEAD)

runs() {  # eval.run prefix, model, prompt, extra flags: one command per dialog run and static run
  for s in 1 2 3; do
    for split in $SLICES; do
      for citizen in $CITIZENS; do
        echo "$1 --split $split --citizen $citizen --model $2 --prompt $3 --seed $s ${4:-};"
      done
    done
    for citizen in $CITIZENS; do
      echo "$1 --split dev --task static --citizen $citizen --model $2 --prompt $3 --seed $s ${4:-};"
    done
  done
}
# Every run of a job goes ahead; the job exits non-zero at the end if any failed.
keep_going() { echo "rc=0; $(echo "$1" | sed 's/;/ || rc=1;/g') exit \$rc"; }
gpu_job() {  # timeout in minutes, model, prompt, extra flags
  local eval="EVAL_GIT_COMMIT=$COMMIT python -m eval.run --scoring-rules $RULES --out $OUT"
  local cmd
  cmd=$(keep_going "$(runs "$eval" "$2" "$3" "${4:-}")")
  "$MODAL" run train/modal_app.py --gpu H200 --timeout-min "$1" --cmd "$cmd"
}

pids=()
if [ -z "${API_ONLY:-}" ]; then
  gpu_job 300 "$BASE" standard & pids+=($!)
  gpu_job 300 "$BASE" best & pids+=($!)
  # Our candidates fail on a turn that ends on an untrained control token; base and references only report it.
  gpu_job 200 "$CK/sft-v1-merged" standard --require-clean-stops & pids+=($!)
  gpu_job 200 "$CK/sft-v2/checkpoint-146-merged" standard --require-clean-stops & pids+=($!)
  if [ -n "$V3" ]; then gpu_job 200 "$V3" standard --require-clean-stops & pids+=($!); fi
fi
rc=0
if [ -z "${GPU_ONLY:-}" ]; then
  API="python3 -m eval.run --scoring-rules $RULES --out $API_OUT"
  MISTRAL="$API --api-base-url https://api.mistral.ai/v1 --api-key-env MISTRAL_API_KEY"
  NEBIUS="$API --api-base-url https://api.tokenfactory.nebius.com/v1 --api-key-env NEBIUS_API_KEY"
  bash -c "$(keep_going "$(runs "$NEBIUS" deepseek-ai/DeepSeek-V4.1-Flash-1017 best) \
    $(runs "$MISTRAL" mistral-large-2512 standard)")" || rc=1
fi
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit $rc
