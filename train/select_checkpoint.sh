#!/usr/bin/env bash
# Merge every saved checkpoint of an SFT run and score each on dev only (seed 1, g1_proposed): dev under the
# standard citizen; dev and both unseen forms under the harder citizen; and the general check (1,120 items), so
# the pre-registered pick rule has every number it reads. One H200 job on Modal.
# Usage: train/select_checkpoint.sh sft-v3 [STEP ...]   (STEPs: score only those checkpoints, e.g. one job per step)
set -euo pipefail
RUN=${1:?run name under /mnt/halo/checkpoints, e.g. sft-v2}
shift
MODAL=${MODAL:-modal}
CK=/mnt/halo/checkpoints
if [ $# -gt 0 ]; then CKS=$(printf "$CK/$RUN/checkpoint-%s " "$@"); else CKS="\$(ls -d $CK/$RUN/checkpoint-* | sort -t- -k3 -n)"; fi
OUT=/mnt/halo/results/select-$RUN
COMMIT=$(git rev-parse HEAD)
EVAL="EVAL_GIT_COMMIT=$COMMIT python -m eval.run --scoring-rules g1_proposed --prompt standard --seed 1 --require-clean-stops --out $OUT"
CMD="set -e; export HF_HUB_OFFLINE=1; for c in $CKS; do
  m=\$c-merged; s=\$(basename \$c)
  [ -d \$m ] || (cd /workspace && python scripts/after_training/merge_peft_adapters.py --adapter_dir \$c --output_dir \$m)
  cd /project
  $EVAL --model \$m --split dev || echo \"FAILED \$s dev\"
  for split in dev dev_unseen dev_unseen2; do
    $EVAL --model \$m --split \$split --citizen scripted_hard || echo \"FAILED \$s \$split hard\"
  done
  python -m eval.general --model \$m --require-clean-stops --out $OUT || echo \"FAILED \$s general\"
done"
"$MODAL" run train/modal_app.py --gpu H200 --timeout-min 240 --cmd "$CMD"
