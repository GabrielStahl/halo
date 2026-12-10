"""Checks `eval/field_detect.py` against LLM labels on `dev`, a check of the eval's validity: `label` samples assistant
turns from dialog records and asks an LLM once per turn which fields it asks for; `measure` compares the detector
with those labels (exact match per turn, per-field precision and recall, undetected turns).
`python -m eval.label_turns label --base <dialog json> --out <labels.jsonl>`, then
`python -m eval.label_turns measure <labels.jsonl>`."""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.field_detect import detect_fields, has_question
from eval.forms import load_form
from eval.generate import ApiAssistant, load_env

REPO = Path(__file__).resolve().parent.parent
LABEL_MAX_TOKENS = 8192
LABEL_WORKERS = 8
JSON_BLOCK_RE = re.compile(r"```\s*json", re.I)
LIST_RE = re.compile(r"\[[^\[\]]*\]")

LABEL_PROMPT = """You audit a chat in which an assistant helps a person fill in a German form.
Below are the form's fields, the person's last message, and one assistant turn. Decide which form fields this
assistant turn ASKS the person for.

Rules:
- A field is asked when the turn requests its value, offers choices for it, asks a yes/no question that is that
  field, or asks the person to confirm or correct a specific value of that field.
- A yes/no question whether something applies (for example "Do you have a tax ID?") asks the yes/no field, not
  the field holding the value, unless the turn also asks for the value itself.
- A summary that lists many or all values and ends with one general "is everything correct?" asks no field.
- A value only repeated, acknowledged or explained, with no request about it, is not asked.
- Ask yourself what the person must answer; if the turn asks nothing about the form, the answer is [].
- Use only the field names listed below.

Form fields (name: German label / English label; options where the field has fixed choices):
{fields}

The person's last message:
<<<
{user}
>>>

The assistant turn to label:
<<<
{turn}
>>>

Answer with only a JSON list of field names, for example ["birth_date"] or ["street", "house_number"] or []."""


def _form_text(form):
    lines = []
    for f in form["fields"]:
        line = f"- {f['name']}: {f['label']['de']} / {f['label']['en']}"
        if f.get("option_labels"):
            line += "; options: " + ", ".join(f"{k} ({v['en']})" for k, v in f["option_labels"].items())
        elif f["type"] == "bool":
            line += "; yes/no"
        lines.append(line)
    return "\n".join(lines)


def _dialog_turns(source, case_id, form_type, user_lang, messages, asked, stated, applicable):
    """One item per assistant turn without a ```json block: its text, the user message before it, the fields
    still missing then and the detector's recorded output."""
    said, user, k = set(), "", 0
    for m in messages:
        if m["role"] == "user":
            user = m["content"]
        elif m["role"] == "assistant":
            said |= set(stated[k])
            if not JSON_BLOCK_RE.search(m["content"]):
                yield {
                    "source": source,
                    "case_id": case_id,
                    "turn": k,
                    "form_type": form_type,
                    "user_lang": user_lang,
                    "user": user,
                    "text": m["content"],
                    "missing": [n for n in applicable if n not in said],
                    "recorded": asked[k],
                }
            k += 1


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _base_turns(path, cases_path):
    cases = {c["case_id"]: c for c in _read_jsonl(cases_path)}
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    for row in rows:
        rec, case = row["record"], cases[row["case"]["case_id"]]
        yield from _dialog_turns(
            "base",
            case["case_id"],
            case["form_type"],
            case["user_lang"],
            rec["messages"],
            rec["asked"],
            rec["stated"],
            case["applicable"],
        )


def _teacher_turns(path, cases_path):
    cases = {c["case_id"]: c for c in _read_jsonl(cases_path)}
    for row in _read_jsonl(path):
        case = cases[row["case_id"]]
        yield from _dialog_turns(
            "teacher",
            row["case_id"],
            row["form_type"],
            row["user_lang"],
            row["messages"],
            row["asked"],
            row["stated"],
            case["applicable"],
        )


def _stratified_sample(turns, n, rng):
    """About `n` turns, an even share per (user language, form type) stratum, the rest spread by stratum size."""
    strata = defaultdict(list)
    for t in turns:
        strata[(t["user_lang"], t["form_type"])].append(t)
    keys = sorted(strata)
    share = n // len(keys)
    picked, rest = [], []
    for key in keys:
        pool = strata[key][:]
        rng.shuffle(pool)
        picked += pool[:share]
        rest += pool[share:]
    rng.shuffle(rest)
    return picked + rest[: n - len(picked)]


def _parse_label(reply, names):
    """The last JSON list of the reply, kept to the form's field names; None when there is none."""
    for raw in reversed(LIST_RE.findall(reply)):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return [n for n in names if n in value]
    return None


def label(args):
    env = load_env(REPO / ".env")
    labeller = ApiAssistant(args.base_url, env[args.key_env], args.model, LABEL_MAX_TOKENS)
    rng = random.Random(args.seed)
    turns = _stratified_sample(list(_base_turns(args.base, args.dev_cases)), args.n_base, rng)
    if args.teacher:
        turns += _stratified_sample(list(_teacher_turns(args.teacher, args.teacher_cases)), args.n_teacher, rng)
    forms = {t["form_type"]: load_form(t["form_type"]) for t in turns}

    def run(item):
        form = forms[item["form_type"]]
        prompt = LABEL_PROMPT.format(fields=_form_text(form), user=item["user"], turn=item["text"])
        reply = labeller.chat([{"role": "user", "content": prompt}], 0.0, 1.0, args.seed)
        return {**item, "label": _parse_label(reply, [f["name"] for f in form["fields"]]), "reply": reply}

    with ThreadPoolExecutor(LABEL_WORKERS) as pool:
        rows = list(pool.map(run, turns))
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({**row, "labeller": args.model}, ensure_ascii=False) + "\n")
    unparsed = sum(r["label"] is None for r in rows)
    sys.stdout.write(
        f"{len(rows)} turns labelled to {args.out}; {unparsed} unparsed; "
        f"tokens prompt={labeller.usage[0]} completion={labeller.usage[1]}\n"
    )


def _report(rows, show):
    exact, undetected, asking, field_counts = 0, 0, 0, defaultdict(Counter)
    errors = []
    for r in rows:
        form = load_form(r["form_type"])
        got, want = set(detect_fields(form, r["text"], r["missing"])), set(r["label"])
        exact += got == want
        if has_question(r["text"]):
            asking += 1
            undetected += not got
        for name in got & want:
            field_counts[name]["tp"] += 1
        for name in got - want:
            field_counts[name]["fp"] += 1
        for name in want - got:
            field_counts[name]["fn"] += 1
        if got != want:
            errors.append((r, sorted(got - want), sorted(want - got)))
    n = len(rows)
    out = [f"turns {n}  exact {exact / n:.3f}  undetected {undetected}/{asking} = {undetected / max(asking, 1):.3f}"]
    tp, fp, fn = (sum(c[k] for c in field_counts.values()) for k in ("tp", "fp", "fn"))
    out.append(f"micro precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}")
    ranked = sorted(field_counts.items(), key=lambda kv: -(kv[1]["fp"] + kv[1]["fn"]))
    for name, c in ranked:
        if c["fp"] or c["fn"]:
            p = c["tp"] / max(c["tp"] + c["fp"], 1)
            rec = c["tp"] / max(c["tp"] + c["fn"], 1)
            out.append(f"  {name:32s} tp {c['tp']:3d} fp {c['fp']:3d} fn {c['fn']:3d}  P {p:.2f} R {rec:.2f}")
    if show:
        for r, extra, lacking in errors:
            text = " ".join(r["text"].split())[:300]
            out.append(f"\n[{r['case_id']} t{r['turn']}] +{extra} -{lacking}\n  {text}")
    return "\n".join(out)


def measure(args):
    rows = [r for r in _read_jsonl(args.labels) if r["label"] is not None]
    for source in ("base", "teacher"):
        subset = [r for r in rows if r["source"] == source]
        if subset:
            sys.stdout.write(f"== {source}\n{_report(subset, args.errors)}\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="sample turns and label them with an LLM")
    lab.add_argument("--base", required=True, help="dialog results JSON of the base model on dev")
    lab.add_argument("--dev-cases", default=str(REPO / "eval" / "data" / "dev.jsonl"))
    lab.add_argument("--teacher", help="teacher dialogs JSONL (gen.sft_data output)")
    lab.add_argument("--teacher-cases", help="cases JSONL the teacher dialogs were generated from")
    lab.add_argument("--out", required=True)
    lab.add_argument("--n-base", type=int, default=200)
    lab.add_argument("--n-teacher", type=int, default=100)
    lab.add_argument("--seed", type=int, default=0)
    lab.add_argument("--base-url", default="https://api.tokenfactory.nebius.com/v1")
    lab.add_argument("--key-env", default="NEBIUS_API_KEY")
    lab.add_argument("--model", default="zai-org/GLM-5.3")
    lab.set_defaults(func=label)
    mea = sub.add_parser("measure", help="compare the detector with the labels")
    mea.add_argument("labels")
    mea.add_argument("--errors", action="store_true", help="list every disagreeing turn")
    mea.set_defaults(func=measure)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
