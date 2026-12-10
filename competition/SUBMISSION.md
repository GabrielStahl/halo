# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): none, this is a post-training track
- Reference row (optimization tracks): none
- Best-use tracks: modal, nebius, white-circle, lovable (Lovable pending the team's decision)
- Team lead: @GabrielStahl
- Branch of the public fork that holds the final code: `work`
- Writeup: https://pixel-perfect-recreation-1822.lovable.app
- X post: https://x.com/Gabriel_sthl/status/2131019988316098916

## What changed and why

Ministral 3 8B fills German forms for people new to Germany by asking them questions in their own language
(Portuguese, English or German). It takes only values the person stated and does not re-ask what it was told.
The base model answers English speakers in German, invents years and postcodes, and re-asks fields it was
given. We trained a LoRA adapter with Halo's SFT trainer, `train/sft-v31.yaml`, for 200 steps over 3,209 rows
on one H200 on Modal. Most rows are dialogs that DeepSeek-V4.1-Flash-1017 held with a Qwen3-30B-A3B-Instruct-2507
user, kept only when they scored fully correct and clean; multilingual general rows and the base model's own
GSM8K solutions keep its general skills. The eval (`eval/run.py`) plays a scripted user from hidden profiles and
scores every dialog. Halo itself is unchanged; the work is in `forms/`, `gen/`, `sim/`, `eval/`, `train/`,
`probe/` and `tests/form_filling/`.

## Result

Clean dialog rate under the harder scripted user on the sealed `test` split: base 8.0%, ours 68.7%. Ours is
checkpoint 100 of training seed 42 with the `train/sft-v31.yaml` recipe. The split holds 150 dialogs, 60 on 4 seen forms and 90 on 2 held-out forms; the rate is
the mean of eval seeds 1–3 at temperature 0.3 and top-p 0.95, on one H200. The base model uses the standard prompt. The checkpoint was chosen on
`dev` by a rule fixed before any score of its data version; `test` and `fresh` were scored once, after the
pick. `result.points` of `submission.yaml` holds every measured point: both scripted users, `test` and `fresh`, seen
and held-out forms, static extraction, and the open-weight LLM user at seed 1.

## How to reproduce

```bash
python -m eval.run --model gabsthl/ministral-3-8b-formfill-v3.1 --split test --citizen scripted_hard --seed 1 --require-clean-stops --out /tmp/halo-eval
```

One GPU, measured on H200, in the public Halo image, with no token and no API. `finetune.eval_command` is the
same line with the model and seed as variables (seeds 1, 2 and 3 give the headline mean). Retraining is
`finetune.command` on Modal: it downloads the published training file, checks its sha256, then trains and merges
step 100 (from the stored generated dialogs, `run_all.sh` also rebuilds that file byte for byte). GPU kernels are not deterministic,
so a retrain gives close but not identical weights.

## What it builds on

The same entries as `builds_on`. Published work the
submission reuses: Halo's SFT trainer and merge script; HuggingFaceH4/ultrachat_200k and CohereLabs/aya_dataset
for general rows; openai/gsm8k train problems for arithmetic rows; deepseek-ai/DeepSeek-V4.1-Flash-1017 and
Qwen/Qwen3-30B-A3B-Instruct-2507 for data generation; openai/gpt-oss-20b as the robustness user. Versions and licenses
are in the writeup.

## Limits

Simulated users and German forms only, one GPU type, no trial with real people. Held-out forms score well
below seen ones, clean .56 against .85 under the harder user with `test` and `fresh` pooled, and the teacher model still
leads on every whole split, though on `fresh` clean the intervals overlap. The clean-rate detector over-flags some questions about conditional fields, for
both models we read, ours and the teacher. Unseen-form results vary with the training seed. GSM8K stays within the registered margin. The
full list is `limitations` in `submission.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @julesdoh, 2026-12-01
- Rules read and accepted by: @GabrielStahl, 2026-12-03
