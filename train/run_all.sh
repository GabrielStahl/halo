#!/usr/bin/env bash
# Reproduce the submitted model from a clean checkout: weights -> general rows -> data generation -> math
# distillation -> skill rows -> export -> dedup -> upload -> training -> (checkpoint pick) -> merge -> dev eval ->
# general check. Local stages run on this host (python3 and the repo's code), image and GPU stages on Modal
# through train/modal_app.py.
#
#   bash train/run_all.sh [--bundle DIR] [--from STAGE] [--to STAGE] [--seed N] [--force] [--dry-run] [--regenerate]
#                         [--distill] [--select]
#
# The default reproduces SFT v3.1 (train/sft-v31.yaml, seed 42) merged at step STEP and
# LoRA scale SCALE. RECIPE=train/sft-v2.yaml reproduces SFT v2 checkpoint 146. Each stage prints
# the exact command it runs and its wall time, and is skipped when its output already exists (--force reruns it);
# a local output counts only when it is newer than its inputs. Stage seconds go to $LOG_DIR/timings-<time>.tsv.
#
# Data generation is REUSED by default: the dialog batches and the v3 skill rows in $DATA_DIR came from paid API
# calls (about $30 on Nebius) and do not come out the same twice (sampled teacher and citizen; batches 1-3 used
# earlier best prompts), so regenerating gives a different training set. --regenerate calls the API for what is
# missing (needs NEBIUS_API_KEY in .env), and with --force every v2-era batch; train/gen_v3.sh makes the v3 batches
# and general_skills_v3, resuming a batch it has started. Without it, a missing batch stops the run. The
# self-distilled math rows (v3.1) are reused the same way: --distill asks the base model on a GPU when they are
# missing (with --force always); greedy decoding on another GPU need not repeat them byte for byte.
#
# Every input is checked against train/data_manifest.yaml (sha256, size, rows): --bundle DIR (or BUNDLE) reads the
# data from a bundle that `train/data_bundle.py build` made, in place of DATA_DIR, and verifies it before any stage
# (set <recipe>-sources when the run starts at or before the export, else the training file); the training job
# verifies the file it trains on, on the Volume, and the weights stage the pinned base model. A bundle holding only
# the training file (set sft-v31-train) serves --from upload.
#
# Parameters (environment): MODEL, RECIPE, STEP (the checkpoint merged), SCALE (LoRA merge scale: the merge adds
# SCALE times the trained update, through a copy of the adapter whose lora_alpha is multiplied by it), SEED,
# RUN_NAME, DATA_DIR, BUNDLE, LOG_DIR, MODAL, VOLUME (the Modal Volume every job mounts at /mnt/halo, passed to
# train/modal_app.py as HALO_VOLUME), GPU, PYTHON, LOCAL_PREFIX (prepended to local Python stages, e.g.
# LOCAL_PREFIX="nice -n 10"), TRAIN_ARGS (extra `--key=value` overrides for sft.py, e.g.
# TRAIN_ARGS="--max_steps=10 --save_steps=10" with STEP=10), FROM, TO. Training never writes over a run that holds
# the checkpoint: a retrain takes its own RUN_NAME (a second seed gets one by default).
set -euo pipefail

STAGES=(weights general generate distill skills export dedup upload train select merge eval general_check)

MODEL=${MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}
RECIPE=${RECIPE:-train/sft-v31.yaml}
SCALE=${SCALE:-1.0}
SEED=${SEED:-42}
DATA_DIR=${DATA_DIR:-$HOME/halo-data}
BUNDLE=${BUNDLE:-}
MODAL=${MODAL:-modal}
VOLUME=${VOLUME:-halo-runs}
GPU=${GPU:-H200}
PYTHON=${PYTHON:-python3}
LOCAL_PREFIX=${LOCAL_PREFIX:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
PY="${LOCAL_PREFIX:+$LOCAL_PREFIX }$PYTHON"
FROM=${FROM:-${STAGES[0]}}
TO=${TO:-${STAGES[-1]}}
FORCE=0 DRY_RUN=0 REGENERATE=0 DISTILL=0 SELECT=0

# name|gen.sft_data arguments of the v2-era batches. Batches 1, 2 and the v2 batches are the recorded
# commands verbatim; the --n/--where of batches 3 and 4 are read back from their stored case indices. A test pins all six
# against the generator. The v3 batches' arguments live in train/gen_v3.sh, which makes them.
BATCHES=(
  "sft_batch1|--n 1000 --offset 0"
  "sft_batch2|--n 2000 --offset 1000"
  "sft_batch3|--n 2400 --offset 3150 --where user_lang=en,pt"
  "sft_batch4|--n 4800 --offset 5550 --where user_lang=en persona=vague,rambling"
  "sft_v2_batch1|--n 4000 --offset 12558 --planned clarify skip language_request language_switch extra_fact"
  "sft_v2_batch2|--n 8000 --offset 16558 --planned language_switch"
)
GENERAL_ARGS="--n 900 --aya-n 220"
GENERAL_NAME=general_v2

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; echo "Stages: ${STAGES[*]}"; }

while (($#)); do
  case $1 in
    --bundle) BUNDLE=$2; shift ;;
    --from) FROM=$2; shift ;;
    --to) TO=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --force) FORCE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --regenerate) REGENERATE=1 ;;
    --distill) DISTILL=1 ;;
    --select) SELECT=1 ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ -n $BUNDLE ]]; then DATA_DIR=$BUNDLE; fi
LOG_DIR=${LOG_DIR:-$DATA_DIR/run_all}
export HALO_VOLUME=$VOLUME              # the Volume train/modal_app.py mounts at /mnt/halo

cd "$(dirname "$0")/.."
stage_index() {
  local i
  for i in "${!STAGES[@]}"; do [[ ${STAGES[$i]} == "$1" ]] && { echo "$i"; return; }; done
  echo "unknown stage: $1 (stages: ${STAGES[*]})" >&2
  exit 2
}
FROM_I=$(stage_index "$FROM")
TO_I=$(stage_index "$TO")

# The recipe names the training file: the export writes it and the upload sends it there.
REMOTE_DATA=$(sed -n 's#^- \(/mnt/halo/data/[^ ]*\.jsonl\)$#\1#p' "$RECIPE")
if [[ -z $REMOTE_DATA || $(wc -l <<<"$REMOTE_DATA") != 1 ]]; then
  echo "$RECIPE must list exactly one dataset under /mnt/halo/data/ (found: '$REMOTE_DATA')" >&2
  exit 2
fi
DATA_NAME=$(basename "$REMOTE_DATA" .jsonl)
MODEL_REVISION=$(sed -n 's/^model_revision: *\([0-9a-f]*\).*/\1/p' "$RECIPE")
if [[ -z $MODEL_REVISION ]]; then
  echo "$RECIPE must pin model_revision to a commit hash" >&2
  exit 2
fi
RECIPE_NAME=$(basename "$RECIPE" .yaml)

# Each recipe's data: the export's new batches (every kept row) and --old batches (a seeded sample of OLD_ROWS kept
# rows), the skill file (SKILLS: SKILLS_BASE with its arithmetic rows replaced by SKILLS's _math rows), what
# train/gen_v3.sh makes, the eval splits gen.dedup checks the kept rows against, and the step merged by default.
case $RECIPE_NAME in
  sft-v31)  # the v3 export with the v3.1 skill file
    NEW=(sft_v3_pilot sft_v3_train_only sft_v3_seen)
    OLD=(sft_batch1 sft_batch2 sft_batch3 sft_batch4 sft_v2_batch1 sft_v2_batch2)
    OLD_ROWS=720
    SKILLS=general_skills_v31 SKILLS_BASE=general_skills_v3
    GEN_V3=(sft_v3_pilot sft_v3_train_only sft_v3_seen general_skills_v3)
    DEDUP_SPLITS=(dev dev_unseen dev_unseen2 test)
    STEP=${STEP:-100}                   # v3.1's pick under the registered rule
    ;;
  sft-v2)
    NEW=(sft_batch1 sft_batch2 sft_batch3 sft_batch4 sft_v2_batch1 sft_v2_batch2)
    OLD=() OLD_ROWS="" SKILLS="" SKILLS_BASE="" GEN_V3=()
    DEDUP_SPLITS=(dev dev_unseen test)
    STEP=${STEP:-146}                   # picked on dev
    ;;
  *)
    echo "$RECIPE: run_all.sh holds the data of sft-v31 and sft-v2 only" >&2
    exit 2
    ;;
esac
if ! [[ $SCALE =~ ^[0-9]*\.?[0-9]+$ ]] || awk -v s="$SCALE" 'BEGIN { exit !(s <= 0) }'; then
  echo "SCALE must be a positive number, got '$SCALE'" >&2
  exit 2
fi

RECIPE_SEED=$(sed -n 's/^seed: *\([0-9]*\).*/\1/p' "$RECIPE")
if [[ $SEED == "$RECIPE_SEED" ]]; then RUN_NAME=${RUN_NAME:-$RECIPE_NAME}; else RUN_NAME=${RUN_NAME:-$RECIPE_NAME-seed$SEED}; fi
CK=/mnt/halo/checkpoints/$RUN_NAME
if awk -v s="$SCALE" 'BEGIN { exit !(s == 1) }'; then
  ADAPTER=$CK/checkpoint-$STEP SCALED=""
else
  ADAPTER=$CK/checkpoint-$STEP-scale$SCALE SCALED=-scale$SCALE
fi
MERGED=$ADAPTER-merged
RESULTS=/mnt/halo/results/run_all-$RUN_NAME-$STEP$SCALED
EVAL="python -m eval.run --scoring-rules g1_proposed --prompt standard --seed 1 --require-clean-stops --out $RESULTS"
GPU_ENV="export HF_HUB_OFFLINE=1"        # the weights stage put every file on the Volume
VERIFY_DATA="python train/data_bundle.py verify $(dirname "$REMOTE_DATA") --files $DATA_NAME.jsonl"

# step STAGE HELD COMMAND...: run COMMAND unless HELD (why the output already holds) is set and --force is not;
# prints the command, and its wall time when it runs. A dry run prints every command and runs none.
step() {
  local stage=$1 held=$2 cmd start
  shift 2
  cmd="$*"
  if [[ -n $held ]] && ((!FORCE)); then
    printf '[%s] skip: %s\n' "$stage" "$held"
    if ((DRY_RUN)); then printf '[%s] # to rerun: %s\n' "$stage" "$cmd"; fi
    return 0
  fi
  printf '[%s] $ %s\n' "$stage" "$cmd"
  if ((DRY_RUN)); then return 0; fi
  start=$(date +%s)
  bash -c "$cmd"
  printf '[%s] done in %d s\n' "$stage" $(($(date +%s) - start))
}

sq() { local s=${1//\'/\'\\\'\'}; printf "'%s'" "$s"; }  # single-quote one shell word

modal_job() {  # GPU TIMEOUT_MIN COMMAND: one Modal job inside the Halo image, this repo at /project
  printf '%s run train/modal_app.py --gpu %s --timeout-min %s --cmd %s' "$MODAL" "$1" "$2" "$(sq "$3")"
}

# fresh OUTPUT INPUT...: prints why OUTPUT holds when it exists and is newer than every input.
fresh() {
  local out=$1 in
  shift
  [[ -s $out ]] || return 0
  for in in "$@"; do [[ $out -nt $in ]] || return 0; done
  echo "$out is newer than its inputs"
}

# reused OPTION ON OUTPUT...: prints why the OUTPUTs hold when they all exist. When one is missing and ON (whether
# --OPTION, which remakes it, was given) is 0, stops the run, except in a dry run.
reused() {
  local option=$1 on=$2 out
  shift 2
  for out in "$@"; do
    [[ -s $out ]] && continue
    if ((!on && !DRY_RUN)); then
      echo "$out is missing: copy the stored file there, or pass --$option to make it again" >&2
      exit 1
    fi
    return 0
  done
  echo "$* exist (reused)"
}

# on_volume PATH: prints why PATH (under /mnt/halo) holds when it exists on the Volume; starts no container. A
# dry run does not look.
on_volume() {
  if ((DRY_RUN)); then return 0; fi
  if "$MODAL" volume ls "$VOLUME" "${1#/mnt/halo/}" >/dev/null 2>&1; then echo "$1 exists on $VOLUME"; fi
}

stage_weights() {
  step weights "$(on_volume "/mnt/halo/hf/hub/models--${MODEL//\//--}/snapshots/$MODEL_REVISION")" \
    "$MODAL run train/modal_app.py::download --model-id $MODEL --revision $MODEL_REVISION && $(modal_job none 30 \
      "python train/data_bundle.py verify-model --model $MODEL --revision $MODEL_REVISION")"
}

stage_general() {
  local out=$DATA_DIR/$GENERAL_NAME.jsonl held=""
  if [[ -s $out ]]; then held="$out exists"; fi
  # A CPU container, since `datasets` is only in the image; the Xet download has hung.
  step general "$held" "$(modal_job none 40 \
    "HF_HUB_DISABLE_XET=1 python -m gen.general_chat $GENERAL_ARGS --out /mnt/halo/data/$GENERAL_NAME.jsonl") \
&& $MODAL volume get --force $VOLUME data/$GENERAL_NAME.jsonl $out"
}

stage_generate() {
  local b name held gen_v3=()
  local FORCE=$((FORCE && REGENERATE))  # --force alone never calls the paid API
  for b in "${BATCHES[@]}"; do
    name=${b%%|*}
    [[ " ${NEW[*]} ${OLD[*]} " == *" $name "* ]] || continue
    held=$(reused regenerate "$REGENERATE" "$DATA_DIR/$name.jsonl")
    step generate "$held" "$PY -m gen.sft_data ${b#*|} --out $DATA_DIR/$name.jsonl > $DATA_DIR/$name.report"
  done
  if ((${#GEN_V3[@]})); then
    for name in "${GEN_V3[@]}"; do gen_v3+=("$DATA_DIR/$name.jsonl"); done
    held=$(reused regenerate "$REGENERATE" "${gen_v3[@]}")
    # gen_v3.sh skips what it has finished, so --force cannot make it call the API again.
    FORCE=0 step generate "$held" \
      "DATA_DIR=$DATA_DIR PYTHON=$PYTHON LOCAL_PREFIX=$(sq "$LOCAL_PREFIX") MODAL=$MODAL bash train/gen_v3.sh"
  fi
}

stage_distill() {
  local out=$DATA_DIR/${SKILLS}_math.jsonl held
  if [[ -z $SKILLS ]]; then
    printf '[distill] skip: %s has no skill rows\n' "$RECIPE_NAME"
    return 0
  fi
  local FORCE=$((FORCE && DISTILL))     # --force alone never spends GPU time on the rows
  held=$(reused distill "$DISTILL" "$out")
  # The base model's own GSM8K train solutions, greedy, from the pinned weights the weights stage put on
  # the Volume.
  step distill "$held" "$MODAL volume put --force $VOLUME $DATA_DIR/v3src/gsm8k_train.jsonl \
data/v3src/gsm8k_train.jsonl && $(modal_job "$GPU" 30 "$GPU_ENV && python -m gen.general_skills distill-math \
--sources /mnt/halo/data/v3src --out /mnt/halo/data/${SKILLS}_math.jsonl") \
&& $MODAL volume get --force $VOLUME data/${SKILLS}_math.jsonl $out"
}

stage_skills() {
  local out=$DATA_DIR/$SKILLS.jsonl base=$DATA_DIR/$SKILLS_BASE.jsonl math=$DATA_DIR/${SKILLS}_math.jsonl
  if [[ -z $SKILLS ]]; then
    printf '[skills] skip: %s has no skill rows\n' "$RECIPE_NAME"
    return 0
  fi
  step skills "$(fresh "$out" "$base" "$math")" \
    "$PY -m gen.general_skills merge-math --skills $base --math $math --out $out > $DATA_DIR/$SKILLS.report"
}

stage_export() {
  local out=$DATA_DIR/$DATA_NAME.jsonl general=$DATA_DIR/$GENERAL_NAME.jsonl name args
  local -a new=() old=() skills=()
  for name in "${NEW[@]}"; do new+=("$DATA_DIR/$name.jsonl"); done
  for name in "${OLD[@]}"; do old+=("$DATA_DIR/$name.jsonl"); done
  if [[ -n $SKILLS ]]; then skills=("$DATA_DIR/$SKILLS.jsonl"); fi
  args="${new[*]}${old[*]:+ --old ${old[*]} --old-rows $OLD_ROWS} --general $general${skills[*]:+ --skills ${skills[*]}}"
  step export "$(fresh "$out" "${new[@]}" "${old[@]}" "$general" "${skills[@]}")" \
    "$PY -m gen.export_sft $args --out $out --dedup-out $DATA_DIR/${DATA_NAME}_dedup.jsonl > $DATA_DIR/$DATA_NAME.report"
}

stage_dedup() {
  local in=$DATA_DIR/${DATA_NAME}_dedup.jsonl out=$DATA_DIR/${DATA_NAME}_dedup_report.json split splits=""
  for split in "${DEDUP_SPLITS[@]}"; do splits+="eval/data/$split.jsonl "; done
  # Exits non-zero on any exact or near-duplicate overlap with an eval split, which stops the run.
  step dedup "$(fresh "$out" "$in")" "$PY -m gen.dedup $splits$in > $out"
}

stage_upload() {
  local file=$DATA_DIR/$DATA_NAME.jsonl stamp=$LOG_DIR/upload-$DATA_NAME.sha256 held=""
  if [[ -s $file && -s $stamp && $(sha256sum "$file" | cut -d' ' -f1) == "$(cat "$stamp")" ]]; then
    held="$file was sent as it is now ($stamp)"
  fi
  step upload "$held" "$MODAL volume put --force $VOLUME $file ${REMOTE_DATA#/mnt/halo/}"
  if [[ -z $held || $FORCE == 1 ]] && ((!DRY_RUN)); then sha256sum "$file" | cut -d' ' -f1 >"$stamp"; fi
}

stage_train() {
  local held
  held=$(on_volume "$CK/checkpoint-$STEP")
  if [[ -n $held ]] && ((FORCE)); then
    echo "[train] $CK holds checkpoint-$STEP; a retrain writes over it, so give it its own RUN_NAME" >&2
    exit 1
  fi
  step train "$held" "$(modal_job "$GPU" 60 "$GPU_ENV && $VERIFY_DATA && cd /workspace && \
python scripts/training/sft.py /project/$RECIPE --model_name_or_path=$MODEL --seed=$SEED --output_dir=$CK\
${TRAIN_ARGS:+ $TRAIN_ARGS}")"
}

stage_select() {
  local held=""
  if ((!SELECT)); then held="off; --select merges and scores every checkpoint on dev (about 110 min of H200)"; fi
  step select "$held" "MODAL=$MODAL bash train/select_checkpoint.sh $RUN_NAME"
}

stage_merge() {
  # Halo's merge script has no scale option, so another scale merges a copy of the adapter with lora_alpha scaled.
  local scaled=""
  if [[ -n $SCALED ]]; then
    scaled="python train/scale_adapter.py --adapter $CK/checkpoint-$STEP --scale $SCALE --out $ADAPTER && "
  fi
  step merge "$(on_volume "$MERGED/config.json")" "$(modal_job "$GPU" 20 "$GPU_ENV && ${scaled}\
cd /workspace && python scripts/after_training/merge_peft_adapters.py --adapter_dir $ADAPTER --output_dir $MERGED \
--base_revision $MODEL_REVISION && cd /project && \
python train/check_merged.py --merged $MERGED --base-revision $MODEL_REVISION")"
}

stage_eval() {
  # Dev only (the pick rule's slices): test and fresh are scored once per shipped model, by hand.
  step eval "$(on_volume "$RESULTS/DONE")" "$(modal_job "$GPU" 75 "set -e; $GPU_ENV; \
$EVAL --model $MERGED --split dev; $EVAL --model $MERGED --split dev --task static; \
$EVAL --model $MERGED --split dev --citizen scripted_hard; \
$EVAL --model $MERGED --split dev_unseen --citizen scripted_hard; \
$EVAL --model $MERGED --split dev_unseen2 --citizen scripted_hard; \
touch $RESULTS/DONE")"
}

stage_general_check() {
  step general_check "$(on_volume "$RESULTS/GENERAL_DONE")" "$(modal_job "$GPU" 20 "set -e; $GPU_ENV; \
python -m eval.general --model $MERGED --require-clean-stops --out $RESULTS; touch $RESULTS/GENERAL_DONE")"
}

TIMINGS=$LOG_DIR/timings-$(date -u +%Y%m%dT%H%M%SZ).tsv
echo "run_all: $RECIPE seed $SEED -> $MERGED (step $STEP, scale $SCALE) on Volume $VOLUME;" \
  "data $DATA_DIR/$DATA_NAME.jsonl; stages $FROM..$TO"
if [[ -n $BUNDLE ]]; then
  # A run that exports needs the export's sources; one from the upload on needs only the training file.
  if ((FROM_I <= $(stage_index export))); then NEED="--set $RECIPE_NAME-sources"; else NEED="--files $DATA_NAME.jsonl"; fi
  printf '[bundle] $ %s\n' "$PY train/data_bundle.py verify $BUNDLE $NEED"
  # shellcheck disable=SC2086  # NEED is two words
  if ((!DRY_RUN)); then $PY train/data_bundle.py verify "$BUNDLE" $NEED; fi
fi
if ((!DRY_RUN)); then mkdir -p "$LOG_DIR" && printf 'stage\tseconds\n' >"$TIMINGS"; fi
for ((i = FROM_I; i <= TO_I; i++)); do
  stage=${STAGES[$i]}
  start=$(date +%s)
  "stage_$stage"
  if ((!DRY_RUN)); then printf '%s\t%d\n' "$stage" $(($(date +%s) - start)) >>"$TIMINGS"; fi
done
if ((!DRY_RUN)); then
  printf 'total\t%d\n' "$(awk -F'\t' 'NR > 1 {s += $2} END {print s}' "$TIMINGS")" >>"$TIMINGS"
  column -t -s $'\t' "$TIMINGS"
  echo "timings: $TIMINGS"
fi
