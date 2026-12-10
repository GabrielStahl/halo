"""The SFT training file: conversations from `gen.sft_data` replayed and rescored with the current logic, the
perfect and usable ones kept, marked as AI-generated, and mixed with general-chat rows from `gen.general_chat` in
fixed language shares, plus every skill row from `gen.general_skills` on top of that quota. Batches given with
`--old` contribute a seeded sample of `--old-rows` of their kept rows; every kept row of the others is exported.
`python -m gen.export_sft batch1.jsonl ... --general general.jsonl [--skills skills.jsonl] --out sft_train.jsonl`."""

import argparse
import json
import random
import sys
from collections import Counter

from eval.forms import load_form
from gen.profiles import build_split
from gen.prompt import build_system_prompt
from gen.sft_data import CITIZEN, TEACHER, assess, build_provenance, replay, shown_behaviours

GENERAL_FRACTION = 0.15
# English UltraChat beside short German and Portuguese Aya rows: v1's all-English general rows drifted the end of
# turn after short German and Portuguese answers.
GENERAL_LANG_SHARES = {"en": 0.5, "de": 0.25, "pt": 0.25}
MIX_SEED = 20261203
SLICE_KEYS = ("form_type", "user_lang", "persona", "opening_level")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore(row, case, form):
    """The row with `asked`, `stated`, `turn_langs`, score and verdict rebuilt from its messages and label lines by
    the current `gen.sft_data` and `eval` logic."""
    return {**row, **assess(row, case, form, replay(row, case, form))}


def select_kept(rows):
    """(kept, conversations, rejections): per case id the latest copy that passes now, with its case; how many
    case ids were seen; and how many copies each `data_rejections` kind turned down."""
    rows = [r for r in rows if "error" not in r]
    count = 1 + max(int(r["case_id"].rsplit("-", 1)[1]) for r in rows)
    cases = {c["case_id"]: c for c in build_split("train", count)}
    forms, kept, rejections = {}, {}, Counter()
    for row in rows:
        case = cases[row["case_id"]]
        form = forms.setdefault(case["form_type"], load_form(case["form_type"]))
        judged = rescore(row, case, form)
        rejections.update({reason.split(":", 1)[0] for reason in judged["rejections"]})
        if judged["kept"]:
            kept[row["case_id"]] = (judged, case)
    return list(kept.values()), len({r["case_id"] for r in rows}), rejections


def sample_old(old, new, n):
    """`new` kept rows plus a sample of `n` of `old` (seeded by `MIX_SEED`; all of `old` when it holds fewer), the
    old rows whose case id is also among the new dropped first; raises on a negative `n`."""
    if n < 0:
        raise ValueError(f"--old-rows must be at least 0, got {n}")
    new_ids = {row["case_id"] for row, _ in new}
    old = [pair for pair in old if pair[0]["case_id"] not in new_ids]
    return new + (random.Random(MIX_SEED).sample(old, n) if n < len(old) else old)


def build_form_row(row):
    """The training row of a kept conversation, its system prompt rebuilt by the current `build_system_prompt` so a
    stored batch exports with today's prompt (date line included); raises when the row opens on no system prompt."""
    system, *turns = row["messages"]
    if system["role"] != "system":
        raise ValueError(f"case {row['case_id']}: the first message is {system['role']!r}, not the system prompt")
    return {
        "case_id": row["case_id"],
        "messages": [
            {"role": "system", "content": build_system_prompt(row["form_type"])},
            *({"role": m["role"], "content": m["content"]} for m in turns),
        ],
        "source": "form",
        "generated_by": row.get("generated_by") or build_provenance(TEACHER, CITIZEN),
        **{k: row[k] for k in SLICE_KEYS},
    }


def build_general_row(row):
    return {
        "case_id": row["case_id"],
        "messages": row["messages"],
        "source": "general",
        "generated_by": row["generated_by"],
        **dict.fromkeys(SLICE_KEYS, "general"),
        "user_lang": row["lang"],
    }


def select_general(rows, n, shares=GENERAL_LANG_SHARES):
    """`n` general rows, the first of each language in file order, split by `shares` (rounded, English taking the
    rest); raises when a language has too few."""
    counts = {lang: round(n * share) for lang, share in shares.items() if lang != "en"}
    counts["en"] = n - sum(counts.values())
    chosen = []
    for lang, count in counts.items():
        pool = [r for r in rows if r["lang"] == lang]
        if len(pool) < count:
            raise ValueError(f"the general file holds {len(pool)} {lang} rows; the mix needs {count}")
        chosen += pool[:count]
    return chosen


def build_general_rows(general, n_general, skills=()):
    """The general rows of the mix: `n_general` of `general` by language share (`select_general`), then every row
    of `skills`, which the quota does not count."""
    return [build_general_row(r) for r in [*select_general(general, n_general), *skills]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", help="gen.sft_data outputs")
    parser.add_argument("--general", required=True, help="gen.general_chat output")
    parser.add_argument("--skills", help="gen.general_skills output, every row added beyond the general quota")
    parser.add_argument("--general-fraction", type=float, default=GENERAL_FRACTION)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dedup-out", help="kept cases with their messages, for gen.dedup")
    parser.add_argument("--old", nargs="+", default=[], help="gen.sft_data outputs sampled down to --old-rows")
    parser.add_argument("--old-rows", type=int, help="kept rows of the --old batches to export (required with --old)")
    args = parser.parse_args()
    if args.old and args.old_rows is None:
        parser.error("--old needs --old-rows")

    kept, total, rejections = select_kept([r for path in args.batches for r in _load(path)])
    n_new = len(kept)
    if args.old:
        old, old_total, old_rejections = select_kept([r for path in args.old for r in _load(path)])
        kept = sample_old(old, kept, args.old_rows)
        total += old_total
        rejections += old_rejections
    form_rows = [build_form_row(row) for row, _ in kept]
    n_general = round(len(form_rows) * args.general_fraction / (1 - args.general_fraction))
    skills = _load(args.skills) if args.skills else []
    general = build_general_rows(_load(args.general), n_general, skills)
    rows = form_rows + general
    random.Random(MIX_SEED).shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.dedup_out:
        with open(args.dedup_out, "w", encoding="utf-8") as f:
            for row, case in kept:
                f.write(json.dumps({**case, "messages": row["messages"]}, ensure_ascii=False) + "\n")
    report = {
        "conversations": total,
        "kept": len(form_rows),
        "kept_new": n_new,
        "kept_old": len(form_rows) - n_new,
        "rejected_copies": dict(rejections.most_common()),
        "shown": dict(Counter(b for row, _ in kept for b in shown_behaviours(row)).most_common()),
        "general": n_general,
        "skills": len(skills),
        "general_lang": dict(Counter(r["user_lang"] for r in general).most_common()),
        **{key: dict(Counter(r[key] for r in form_rows).most_common()) for key in SLICE_KEYS},
    }
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
