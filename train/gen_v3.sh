#!/usr/bin/env bash
# Generate the v3 data that the stored batches lack: new dialogs on all 18 training forms, and the
# general skill rows (worked arithmetic, word and bullet limits, answering in another language).
#
#   bash train/gen_v3.sh [--dry-run]
#
# Dialogs come from train index 30,000 on, where the generator also draws the 14 train_only forms (forms/roles.yaml,
# gen/profiles.TRAIN_ONLY_FROM), and only from cases whose citizen plan holds a clarification or a v3 plan
# (partial value, busy turn, surname only, legal question). Two batches: one keeps the train_only forms, the other
# the 4 seen forms, so the share of each in the kept rows is set here, about 40% train_only. Sizes come from the
# pilot (sft_v3_pilot.jsonl, rescored under fix E): train_only keeps 42% of conversations, seen forms about 42%
# (the v3 pilot), and
# 61% (seen) or 57% (train_only) of cases carry one of these plans. The train_only batch starts after the pilot's
# indices (30,000-30,134), whose 29 kept rows count toward its 600.
#   train_only: 3,135 indices -> about 1,400 conversations -> about 570 kept (+29 from the pilot)
#   seen:      15,700 indices -> about 2,140 conversations -> about 900 kept
# Cost at the pilot's rate (teacher $0.30/$1.20 per 1M, cached input $0.006; citizen $0.10/$0.30): about $0.002
# per conversation, $0.006 per kept row, so about $7-9 for both batches; about 3.5 h with 8 workers. The general
# rows cost about $0.2. Needs NEBIUS_API_KEY in .env. A dialog batch is skipped once its report exists (delete it
# to retry failed cases); an interrupted one resumes when the script is run again.
#
# Parameters (environment): DATA_DIR, PYTHON, LOCAL_PREFIX (e.g. LOCAL_PREFIX="nice -n 10"), MODAL.
set -euo pipefail

DATA_DIR=${DATA_DIR:-$HOME/halo-data}
PYTHON=${PYTHON:-python3}
LOCAL_PREFIX=${LOCAL_PREFIX:-}
MODAL=${MODAL:-modal}
PY="${LOCAL_PREFIX:+$LOCAL_PREFIX }$PYTHON"
DRY_RUN=0
[[ ${1:-} == --dry-run ]] && DRY_RUN=1

SEEN=address_registration,tax_id_request,health_insurance,bank_account
TRAIN_ONLY=gym_membership,library_card,blood_donation,sports_club,parking_permit,dentist_intake,internship_application
TRAIN_ONLY+=,language_course,coworking_membership,music_school,car_sharing
TRAIN_ONLY+=,hotel_registration,driving_school,postal_vote
PLANS="clarify partial_value busy_turn surname_only legal_question"

# name|command
STEPS=(
  "sft_v3_pilot|$PY -m gen.sft_data --n 135 --offset 30000 --where form_type=$TRAIN_ONLY --planned $PLANS"
  "sft_v3_train_only|$PY -m gen.sft_data --n 3135 --offset 30135 --where form_type=$TRAIN_ONLY --planned $PLANS"
  "sft_v3_seen|$PY -m gen.sft_data --n 15700 --offset 30000 --where form_type=$SEEN --planned $PLANS"
)

cd "$(dirname "$0")/.."
run() {
  echo "+ $*"
  ((DRY_RUN)) || eval "$@"
}

for step in "${STEPS[@]}"; do
  name=${step%%|*}
  out="$DATA_DIR/$name.jsonl"
  report="$DATA_DIR/$name.report"
  if [[ -s $report ]]; then echo "skip $name: finished ($report)"; continue; fi
  # gen.sft_data appends each finished dialog to $out and skips the cases it already holds, so after a crash the
  # same command resumes; the report is written only once every case has run.
  run "${step#*|} --out $out > $report.tmp 2>> $DATA_DIR/$name.log && mv $report.tmp $report"
done

# General skill rows: GSM8K train and Aya at pinned revisions, downloaded on a Modal CPU container (cents).
if [[ ! -s $DATA_DIR/v3src/gsm8k_train.jsonl || ! -s $DATA_DIR/v3src/aya.jsonl ]]; then
  run "HF_HUB_DISABLE_XET=1 $MODAL run train/modal_app.py --gpu none --timeout-min 25 --cmd" \
    "'HF_HUB_DISABLE_XET=1 python -m gen.general_skills download --out /mnt/halo/data/v3src'"
  run "mkdir -p $DATA_DIR/v3src && cd $DATA_DIR/v3src && $MODAL volume get halo-runs data/v3src/gsm8k_train.jsonl ." \
    "&& $MODAL volume get halo-runs data/v3src/aya.jsonl . && cd -"
fi
if [[ -s $DATA_DIR/general_skills_v3.jsonl ]]; then
  echo "skip general_skills_v3: exists"
else
  run "$PY -m gen.general_skills build --sources $DATA_DIR/v3src --exclude $DATA_DIR/general_v2.jsonl" \
    "$DATA_DIR/general.jsonl --out $DATA_DIR/general_skills_v3.jsonl > $DATA_DIR/general_skills_v3.report"
fi
