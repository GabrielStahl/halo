"""The results-explorer data: stored `eval.run` dialog results rescored with the current code under one scoring
preset, reduced to a score table (model x citizen x slice, averaged over seeds) and a deterministic sample of
dialogs per model with the detector's labels and the per-field verdicts. Dev slices by default; `--held-out` reads
only the sealed test and fresh results, for publishing once the finals are run.
`python -m eval.explorer_export --results <dirs or files...> --label sft-v1-merged="SFT v1" --out explorer.json`."""

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval.forms import FORMS_DIR
from eval.langid import detect_language
from eval.run import load_cases, resolve_form_slice, resolve_rates_with_dropped
from eval.scoring import DEFAULT_PRESET, RULE_PRESETS, extract_final_form, score_dialog, summarize
from gen.prompt import PROMPTS

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SLICES = ("dev", "dev_unseen", "dev_unseen2")
# Read by `eval.intervals` and by `--held-out` only, never while a model is still being selected.
HELD_OUT_SPLITS = ("test", "fresh")
POOLED = "+".join(HELD_OUT_SPLITS)
# `fully_correct_rate` and `clean_rate` count a dialog dropped for the LLM citizen as a failure (over `dialogs`);
# their `_kept` twins and every other metric are over `dialogs_kept`, the dialogs that were scored.
METRICS = (
    "fully_correct_rate",
    "fully_correct_rate_kept",
    "clean_rate",
    "clean_rate_kept",
    "reask_rate",
    "invented_form_rate",
    "wrong_language_dialog_rate",
    "mean_turns",
)
SAMPLES_PER_MODEL = 30


@dataclasses.dataclass(frozen=True)
class Run:
    """One stored result file: one model, citizen, slice and seed; `cases` names its cases (`load_split_cases`)."""

    file: str
    model: str
    citizen: str
    slice: str
    seed: int
    rows: list
    cases: tuple = ()


def find_result_files(paths):
    """The `*.json` files of each directory in `paths` (not recursive) and each file given directly."""
    files = []
    for path in map(Path, paths):
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        files += sorted(path.glob("*.json")) if path.is_dir() else [path]
    return files


def _model_name(model):
    return Path(model.rstrip("/")).name


def resolve_prompt(record, form):
    """The `gen.prompt.PROMPTS` row whose system prompt opens `record`; raises when none does."""
    system = record["messages"][0]["content"]
    for name, build in PROMPTS.items():
        if build(form) == system:
            return name
    raise ValueError(f"case {record['case_id']}: the system prompt matches no PROMPTS row of the current code")


def _cases_key(data):
    """What selects a result's cases: its split and, for `fresh`, the generator's seed and size."""
    if data["split"] != "fresh":
        return (data["split"],)
    if data["cases"].get("fresh_seed") is None:
        raise ValueError(f"a fresh result of {data['model']} records no fresh_seed; its cases cannot be rebuilt")
    return ("fresh", data["cases"]["fresh_seed"], data["cases"].get("n"))


def load_split_cases(key):
    """({case id: case}, forms) of a `_cases_key`."""
    split, *fresh = key
    args = argparse.Namespace(cases=None, split=split, limit=None, n=None, fresh_seed=None)
    if fresh:
        args.fresh_seed, args.n = fresh
    cases, forms = load_cases(args, FORMS_DIR)
    return {c["case_id"]: c for c in cases}, forms


def load_runs(files, cases, forms, splits=SLICES):
    """The dialog runs among `files`; `cases` maps a `_cases_key` to its cases and gains the keys it lacks, `forms`
    gains their forms. Static, general and `--limit` debugging files are skipped; a slice outside `splits` or two
    files for one model, citizen, slice and seed raise."""
    runs, seen = [], {}
    for file in files:
        data = json.loads(file.read_text(encoding="utf-8"))
        if data.get("task") != "dialog" or not data.get("rows"):
            logger.info("skip %s: not a dialog result", file.name)
            continue
        if data["cases"].get("limit"):
            logger.info("skip %s: a --limit debugging run", file.name)
            continue
        if data["split"] not in splits:
            raise ValueError(f"{file}: slice {data['split']!r}; this export reads only the {splits} slices")
        key = _cases_key(data)
        if key not in cases:
            cases[key], split_forms = load_split_cases(key)
            forms |= split_forms
        first = data["rows"][0]["record"]
        prompt = resolve_prompt(first, forms[cases[key][first["case_id"]]["form_type"]])
        model = _model_name(data["model"]) + ("" if prompt == "standard" else f"+{prompt}")
        citizens = {r["record"]["models"]["citizen"] for r in data["rows"]}
        if len(citizens) != 1:
            raise ValueError(f"{file}: rows from several citizens {sorted(citizens)}")
        run = Run(file.name, model, citizens.pop(), data["split"], data["sampling"]["seed"], data["rows"], key)
        key = (run.model, run.citizen, run.slice, run.seed)
        if key in seen:
            raise ValueError(f"{file.name} and {seen[key]} are both {key}")
        seen[key] = file.name
        runs.append(run)
    return runs


def rescore(row, case, form, rules):
    """The row's score and per-turn detected languages from the current `eval.scoring` and `eval.langid`."""
    replies = [m["content"] for m in row["record"]["messages"] if m["role"] == "assistant"]
    langs = [detect_language(r) for r in replies]
    return score_dialog(form, case, row["record"], langs, rules), langs


def _summarize_seed(scores):
    """A seed's summary as `eval.run` gives it: a dialog dropped for the LLM citizen (score None) counts as a failure
    in the fully correct and clean rates and is left out of every other metric."""
    kept = [s for s in scores if s is not None]
    dropped = len(scores) - len(kept)
    return resolve_rates_with_dropped(summarize(kept), dropped)


def load_scored(paths, rules, splits=SLICES):
    """The dialog runs under `paths` on `splits` and their rows rescored under `rules`, as (runs, scored items,
    forms); a scored item holds its run, row, case, score and detected languages; a row dropped for its LLM citizen
    has score and languages None (`eval.run` counts it as a failure). Raises when `paths` hold no dialog result."""
    cases, forms = {}, {}
    runs = load_runs(find_result_files(paths), cases, forms, splits)
    if not runs:
        raise ValueError(f"no dialog results under {list(map(str, paths))}")
    scored = []
    for run in runs:
        for row in run.rows:
            case = cases[run.cases][row["record"]["case_id"]]
            if row["record"].get("dropped"):
                scored.append({"run": run, "row": row, "case": case, "score": None, "langs": None})
                continue
            score, langs = rescore(row, case, forms[case["form_type"]], rules)
            scored.append({"run": run, "row": row, "case": case, "score": score, "langs": langs})
    return runs, scored, forms


def resolve_slices(item):
    """The slices a dialog counts in: its dev slice; on test or fresh, the whole split, the split's seen or unseen
    forms and the same forms pooled over both splits."""
    split = item["run"].slice
    if split not in HELD_OUT_SPLITS:
        return [split]
    part = resolve_form_slice(item["case"]["form_type"])
    return [split, f"{split}:{part}", f"{POOLED}:{part}"]


def build_score_table(scored):
    """One entry per model, citizen and slice (`resolve_slices`): each metric's mean, min and max over the seeds. A
    pooled slice is kept only when both held-out splits fed it."""
    groups = defaultdict(lambda: defaultdict(list))
    splits = defaultdict(set)
    for item in scored:
        run = item["run"]
        for slice_ in resolve_slices(item):
            groups[(run.model, run.citizen, slice_)][run.seed].append(item["score"])
            splits[(run.model, run.citizen, slice_)].add(run.slice)
    table = []
    for (model, citizen, slice_), by_seed in sorted(groups.items()):
        if slice_.startswith(f"{POOLED}:") and splits[(model, citizen, slice_)] != set(HELD_OUT_SPLITS):
            continue
        summaries = [_summarize_seed(scores) for _, scores in sorted(by_seed.items())]
        metrics = {}
        for name in METRICS:
            values = [s[name] for s in summaries if s[name] is not None]
            metrics[name] = (
                {"mean": sum(values) / len(values), "min": min(values), "max": max(values)} if values else None
            )
        table.append(
            {
                "model": model,
                "citizen": citizen,
                "slice": slice_,
                "seeds": sorted(by_seed),
                "seed_count": len(by_seed),
                "dialogs": sum(s["n"] + s["dropped"] for s in summaries),
                "dialogs_kept": sum(s["n"] for s in summaries),
                "dropped": sum(s["dropped"] for s in summaries),
                "metrics": metrics,
            }
        )
    return table


def _sample_id(item):
    run = item["run"]
    return f"{run.model}|{run.citizen}|{run.slice}|s{run.seed}|{item['case']['case_id']}"


def _traits(item):
    run = item["run"]
    return (("setting", run.citizen, run.slice), ("lang", item["case"]["user_lang"]))


def select_samples(scored, per_model):
    """Up to `per_model` dialogs per model, at most one per case. Each pick takes the dialog whose citizen and slice
    and language are least represented among the picks so far, ties broken by a hash of the dialog's id; the outcome
    is never looked at, so the picks pass and fail about as often as the model does, and every run reproduces them."""
    by_model = defaultdict(list)
    for item in scored:
        by_model[item["run"].model].append(item)
    picked = []
    for model in sorted(by_model):
        pool = sorted(by_model[model], key=lambda i: hashlib.sha1(_sample_id(i).encode()).hexdigest())
        seen, chosen = Counter(), 0
        while pool and chosen < per_model:
            item = min(pool, key=lambda i: sum(seen[t] for t in _traits(i)))
            seen.update(_traits(item))
            picked.append(item)
            chosen += 1
            pool = [i for i in pool if i["case"]["case_id"] != item["case"]["case_id"]]
    return picked


def _paired_key(item):
    run = item["run"]
    return run.citizen, run.slice, run.seed, item["case"]["case_id"]


def _paired_traits(item):
    run, case = item["run"], item["case"]
    return (
        ("citizen", run.citizen),
        ("slice", run.slice),
        ("lang", case["user_lang"]),
        ("form", case["form_type"]),
        ("part", resolve_form_slice(case["form_type"])),
        ("persona", case["persona"]),
    )


def select_paired_samples(scored, cases):
    """The dialogs of up to `cases` (citizen, slice, seed, case) keys that every model ran and scored, all models'
    dialogs for each key. Each pick takes the key whose citizen, slice, language, form, seen or held-out part and
    persona are least represented so far, ties broken by a hash of the key; the outcome is never looked at."""
    by_key = defaultdict(dict)
    for item in scored:
        by_key[_paired_key(item)][item["run"].model] = item
    models = {item["run"].model for item in scored}
    pool = sorted(
        (items for items in by_key.values() if set(items) == models),
        key=lambda items: hashlib.sha1(
            "|".join(map(str, _paired_key(next(iter(items.values()))))).encode()
        ).hexdigest(),
    )
    seen, picked, used = Counter(), [], set()
    while pool and len(picked) < cases:
        items = min(pool, key=lambda i: sum(seen[t] for t in _paired_traits(next(iter(i.values())))))
        first = next(iter(items.values()))
        seen.update(_paired_traits(first))
        picked.append(items)
        used.add(first["case"]["case_id"])
        pool = [i for i in pool if next(iter(i.values()))["case"]["case_id"] not in used]
    return [items[model] for items in picked for model in sorted(items)]


def build_turns(record, langs, case):
    """The dialog without its system prompt: user turns with the fields they stated and the citizen's behaviours,
    assistant turns with the fields the detector read, the turn kind and the detected and expected language."""
    expected = record.get("reply_langs") or [case["user_lang"]] * len(langs)
    events = defaultdict(list)
    for event in record.get("citizen_events") or []:
        events[event["message"]].append(event["behaviour"])
    turns, user, assistant = [], 0, 0
    for message in record["messages"][1:]:
        if message["role"] == "user":
            turns.append(
                {
                    "role": "user",
                    "text": message["content"],
                    "stated": record["stated"][user],
                    "behaviours": events[user],
                }
            )
            user += 1
        else:
            turns.append(
                {
                    "role": "assistant",
                    "text": message["content"],
                    "kind": record["turn_kinds"][assistant],
                    "asked": record["asked"][assistant],
                    "lang": langs[assistant],
                    "expected_lang": expected[assistant],
                }
            )
            assistant += 1
    return turns


def build_field_table(form, score, final_text):
    """Per form field: its German label, truth, final value and verdict. When the final JSON does not match the
    form, the final value is read leniently from the last block and `parsed` is False."""
    lenient = None if score["schema_ok"] else extract_final_form(final_text)[1]["lenient"]
    rows = []
    for field in form["fields"]:
        entry = score["fields"][field["name"]]
        final = entry["value"] if score["schema_ok"] else (lenient or {}).get(field["name"])
        rows.append(
            {
                "name": field["name"],
                "label": field["label"]["de"],
                "truth": entry["truth"],
                "final": final,
                "verdict": entry["verdict"],
            }
        )
    return rows


def build_sample(item, forms):
    run, case, score, record = item["run"], item["case"], item["score"], item["row"]["record"]
    form = forms[case["form_type"]]
    last = record["messages"][-1]
    final_text = last["content"] if last["role"] == "assistant" else ""
    counts = score["counts"]
    return {
        "id": _sample_id(item),
        "model": run.model,
        "citizen": run.citizen,
        "slice": run.slice,
        "seed": run.seed,
        "case_id": case["case_id"],
        "user_lang": case["user_lang"],
        "form_type": case["form_type"],
        "form_title": form["title"],
        "persona": case["persona"],
        "opening_level": case["opening_level"],
        "flags": {
            "clean": score["clean"],
            "fully_correct": score["fully_correct"],
            "json_valid": score["json_valid"],
            "parsed": score["schema_ok"],
            "reasks": score["reasks"],
            "not_applicable_asks": score["not_applicable_asks"],
            "multi_group_turns": score["multi_group_turns"],
            "wrong_language_turns": score["wrong_language_turns"],
            "undetected_turns": score["undetected_turns"],
            "invented_fields": counts["invented"] + counts["not_applicable_filled"],
            "turns": score["turns"],
            "points": score["points"],
        },
        "turns": build_turns(record, item["langs"], case),
        "fields": build_field_table(form, score, final_text),
    }


def _slice_order(entry):
    split, _, part = entry["slice"].partition(":")
    order = (*SLICES, *HELD_OUT_SPLITS, POOLED)
    return order.index(split), part


def build_explorer(
    paths, labels=None, preset=DEFAULT_PRESET, per_model=SAMPLES_PER_MODEL, splits=SLICES, paired_cases=None
):
    """The explorer document for the result files on `splits` under `paths`; `labels` maps a model id to its display
    name. With `paired_cases`, the samples are that many cases shown for every model (`select_paired_samples`)."""
    labels = labels or {}
    rules = RULE_PRESETS[preset]
    runs, scored, forms = load_scored(paths, rules, splits)
    table = build_score_table(scored)
    models = sorted({r.model for r in runs})
    unknown = set(labels) - set(models)
    if unknown:
        raise ValueError(f"--label names {sorted(unknown)}, not among the models {models}")
    kept = [i for i in scored if i["score"] is not None]
    picks = select_paired_samples(kept, paired_cases) if paired_cases else select_samples(kept, per_model)
    return {
        "schema_version": SCHEMA_VERSION,
        "scoring_rules": {"preset": preset, **dataclasses.asdict(rules)},
        "metrics": list(METRICS),
        "denominators": {
            "dialogs": "every dialog run; fully_correct_rate and clean_rate count a dropped one as a failure",
            "dialogs_kept": "the dialogs scored; the *_kept rates and every other metric",
        },
        "models": [{"id": m, "label": labels.get(m, m)} for m in models],
        "citizens": sorted({r.citizen for r in runs}),
        "slices": list(dict.fromkeys(entry["slice"] for entry in sorted(table, key=_slice_order))),
        "scores": table,
        "samples": [build_sample(item, forms) for item in picks],
        "sources": [
            {"file": r.file, "model": r.model, "citizen": r.citizen, "slice": r.slice, "seed": r.seed}
            for r in sorted(runs, key=lambda r: (r.model, r.citizen, r.slice, r.seed))
        ],
    }


def _label(text):
    model, sep, label = text.partition("=")
    if not sep or not model or not label:
        raise argparse.ArgumentTypeError(f"{text!r}: expected MODEL_ID=LABEL")
    return model, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True, help="eval.run result directories or files")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--label", type=_label, action="append", default=[], help="MODEL_ID=LABEL, e.g. sft-v1-merged='SFT v1'"
    )
    parser.add_argument("--scoring-rules", choices=sorted(RULE_PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--samples-per-model", type=int, default=SAMPLES_PER_MODEL)
    parser.add_argument(
        "--held-out", action="store_true", help="read only the sealed test and fresh results instead of the dev slices"
    )
    parser.add_argument(
        "--paired-cases", type=int, help="sample this many cases, each shown for every model, instead of per model"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    splits = HELD_OUT_SPLITS if args.held_out else SLICES
    explorer = build_explorer(
        args.results, dict(args.label), args.scoring_rules, args.samples_per_model, splits, args.paired_cases
    )
    Path(args.out).write_text(json.dumps(explorer, ensure_ascii=False, indent=1), encoding="utf-8")
    for entry in explorer["scores"]:
        metrics = entry["metrics"]
        sys.stdout.write(
            f"{entry['model']:42} {entry['citizen']:14} {entry['slice']:11} seeds={entry['seed_count']} "
            f"fully_correct={metrics['fully_correct_rate']['mean']:.3f} clean={metrics['clean_rate']['mean']:.3f}\n"
        )
    sys.stdout.write(f"{len(explorer['samples'])} samples -> {args.out}\n")


if __name__ == "__main__":
    main()
