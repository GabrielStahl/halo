"""Confidence intervals for the dialog rates of stored `eval.run` results, rescored as the results explorer rescores
them: each model's rate with a case-level bootstrap interval and, for a pair of models on the same cases, the paired
difference with its interval and a sign-flip permutation p-value; test and fresh also by seen and unseen forms and
pooled (`test+fresh`, the claims' unit). `--general A B` runs the paired test per task on two `eval.general` files.
`python -m eval.intervals --results <dirs or files...> --pair MODEL_A MODEL_B --metric fully_correct clean --out ci.json`.
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.explorer_export import HELD_OUT_SPLITS, POOLED, SLICES, find_result_files, load_scored, resolve_slices
from eval.run import DROPPED_AS_FAILURE_RATES, HEADLINE_CITIZEN
from eval.scoring import DEFAULT_PRESET, RULE_PRESETS, summarize

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
# `summarize` rates that are a mean of one 0/1 value per dialog; `--metric X` reads the summary's `X_rate`.
DIALOG_RATES = (
    "fully_correct",
    "clean",
    "json_valid",
    "fully_correct_lenient_json",
    "fully_correct_lenient_keys",
    "fully_correct_ignoring_format",
    "json_then_question",
    "invented_form",
    "reask",
    "not_applicable_ask",
    "multi_group_ask",
    "wrong_language_dialog",
)
DEFAULT_METRICS = ("fully_correct", "clean")
# The manifest's `result.metric`: the clean rate under the headline citizen on all of test.
HEADLINE_METRIC = "clean"


def _dialog_values(item, metrics):
    """One dialog's 0/1 values. A dialog dropped for its LLM citizen is 0 in `DROPPED_AS_FAILURE_RATES`, as
    `eval.run` counts it; any other metric refuses it rather than leave its case out of one seed's cases."""
    if item["score"] is not None:
        return summarize([item["score"]])
    other = sorted(m for m in metrics if f"{m}_rate" not in DROPPED_AS_FAILURE_RATES)
    if other:
        raise ValueError(
            f"{item['run'].file}: case {item['case']['case_id']} was dropped for its LLM citizen; {other} have no "
            f"value for it (only {[r.removesuffix('_rate') for r in DROPPED_AS_FAILURE_RATES]} count it as a failure)"
        )
    return dict.fromkeys(DROPPED_AS_FAILURE_RATES, 0.0)


def _require_one_value(values, what):
    """The one value all files of `values` ({file name: value}) record; raises when one records none or two differ."""
    missing = sorted(file for file, value in values.items() if value is None)
    if missing:
        raise ValueError(f"{missing[:3]} record no {what}; rerun them with the current eval.run")
    files_by_value = defaultdict(list)
    for file, value in sorted(values.items()):
        files_by_value[value].append(file)
    if len(files_by_value) > 1:
        found = "; ".join(f"{str(value)[:16]} in {files[:3]}" for value, files in files_by_value.items())
        raise ValueError(f"refusing to pool results with different {what}: {found}")
    return next(iter(files_by_value))


def verify_poolable(paths):
    """Raises unless the dialog results under `paths` (the files `load_scored` reads) ran on one code commit with a
    clean tree, one synonyms table, one case file per split and one definition per form."""
    commits, synonyms, cases, forms = {}, {}, defaultdict(dict), defaultdict(dict)
    for file in find_result_files(paths):
        data = json.loads(file.read_text(encoding="utf-8"))
        if data.get("task") != "dialog" or not data.get("rows") or data["cases"].get("limit"):
            continue
        code, pins = data.get("code") or {}, data.get("pins") or {}
        if code.get("dirty"):
            raise ValueError(f"{file.name} ran on a dirty tree; its commit does not name its code")
        commits[file.name] = code.get("commit")
        synonyms[file.name] = pins.get("synonyms_sha256")
        key = (data["split"], data["cases"].get("fresh_seed"), data["cases"].get("n"))
        cases[key][file.name] = data["cases"].get("sha256")
        if pins.get("forms_sha256") is None:
            raise ValueError(f"{file.name} records no form digests; rerun it with the current eval.run")
        for form_type, digest in pins["forms_sha256"].items():
            forms[form_type][file.name] = digest
    if not commits:
        raise ValueError(f"no dialog results under {paths} to pool (`--limit` debugging runs are left out)")
    _require_one_value(commits, "code commit")
    _require_one_value(synonyms, "synonyms digest")
    for key, values in cases.items():
        _require_one_value(values, f"case digest on {key[0]}")
    for form_type, values in forms.items():
        _require_one_value(values, f"digest of form {form_type}")


def _verify_same_seeds(by_group):
    """Raises unless every model, citizen and slice was run on the same seeds."""
    seeds = {key: tuple(sorted(by_seed)) for key, by_seed in by_group.items()}
    if len(set(seeds.values())) > 1:
        found = "; ".join(f"{'/'.join(key)}: seeds {list(s)}" for key, s in sorted(seeds.items()))
        raise ValueError(f"refusing to pool results with unequal seed sets per model, citizen and slice: {found}")


def build_groups(scored, metrics):
    """Per model, citizen and slice (`resolve_slices`): its seeds, its case ids (sorted) and per metric a cases x seeds
    array of 0/1 values (`_dialog_values`). A pooled group is kept only when both splits fed it. Raises when two
    groups ran on different seeds or the seeds of one group cover different cases."""
    by_group = defaultdict(lambda: defaultdict(dict))
    splits = defaultdict(set)
    for item in scored:
        run = item["run"]
        values = _dialog_values(item, metrics)
        for slice_ in resolve_slices(item):
            by_group[(run.model, run.citizen, slice_)][run.seed][item["case"]["case_id"]] = values
            splits[(run.model, run.citizen, slice_)].add(run.slice)
    _verify_same_seeds(by_group)
    groups = {}
    for key, by_seed in sorted(by_group.items()):
        if key[2].startswith(f"{POOLED}:") and splits[key] != set(HELD_OUT_SPLITS):
            continue
        seeds = sorted(by_seed)
        case_ids = sorted(by_seed[seeds[0]])
        for seed in seeds[1:]:
            if sorted(by_seed[seed]) != case_ids:
                raise ValueError(
                    f"{key}: seed {seed} covers other cases than seed {seeds[0]}; the case bootstrap needs every "
                    "seed of a model to cover the same cases"
                )
        values = {
            m: np.array([[by_seed[s][c][f"{m}_rate"] for s in seeds] for c in case_ids], dtype=float) for m in metrics
        }
        groups[key] = {"seeds": seeds, "cases": case_ids, "values": values}
    return groups


def _resample(rng, n, resamples):
    return rng.integers(0, n, size=(resamples, n))


def _interval(draws):
    return [float(q) for q in np.quantile(draws, [(1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2])]


def bootstrap_rate(values, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """The rate of a cases x seeds array of 0/1 values and its percentile interval from resampling cases with
    replacement, each drawn case bringing all its seeds. The case is the unit because the seeds of one case share
    its citizen, form and truth and so are correlated: resampling dialogs as independent rows would count a case
    run on three seeds as three pieces of evidence and give too narrow an interval."""
    case_means = values.mean(axis=1)
    draws = case_means[_resample(np.random.default_rng(seed), len(case_means), resamples)].mean(axis=1)
    low, high = _interval(draws)
    return {"rate": float(case_means.mean()), "low": low, "high": high}


def paired_difference(a, b, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """The rate difference a - b of two cases x seeds arrays over the same cases (row i of each is the same case,
    the seed counts may differ), its interval from resampling the cases jointly, and the two-sided p-value of a
    sign-flip permutation test on the per-case differences (exchangeable under no difference)."""
    diffs = a.mean(axis=1) - b.mean(axis=1)
    observed = float(diffs.mean())
    rng = np.random.default_rng(seed)
    draws = diffs[_resample(rng, len(diffs), resamples)].mean(axis=1)
    signs = rng.choice((-1.0, 1.0), size=(resamples, len(diffs)))
    flipped = np.abs((signs * diffs).mean(axis=1))
    # The tolerance keeps a flip that reproduces |observed| from losing to float rounding.
    extreme = int(np.count_nonzero(flipped >= abs(observed) - 1e-12))
    low, high = _interval(draws)
    return {"diff": observed, "low": low, "high": high, "p": (1 + extreme) / (1 + resamples)}


def build_rates(groups, metrics, resamples, seed):
    return [
        {
            "model": model,
            "citizen": citizen,
            "slice": slice_,
            "seeds": group["seeds"],
            "cases": len(group["cases"]),
            "metrics": {m: bootstrap_rate(group["values"][m], resamples, seed) for m in metrics},
        }
        for (model, citizen, slice_), group in groups.items()
    ]


def build_pairs(groups, pairs, metrics, resamples, seed):
    """For each pair (a, b), one entry per citizen and slice both models were run on. Raises on an unknown model,
    a pair with no shared setting, or a shared setting whose case sets differ."""
    models = sorted({key[0] for key in groups})
    entries = []
    for a, b in pairs:
        unknown = sorted({a, b} - set(models))
        if unknown:
            raise ValueError(f"--pair names {unknown}, not among the models {models}")
        settings = sorted({k[1:] for k in groups if k[0] == a} & {k[1:] for k in groups if k[0] == b})
        if not settings:
            raise ValueError(f"--pair {a} {b}: the two models share no citizen and slice")
        for citizen, slice_ in settings:
            ga, gb = groups[(a, citizen, slice_)], groups[(b, citizen, slice_)]
            if ga["cases"] != gb["cases"]:
                raise ValueError(f"--pair {a} {b}: on {citizen}/{slice_} the two models ran different cases")
            entries.append(
                {
                    "a": a,
                    "b": b,
                    "citizen": citizen,
                    "slice": slice_,
                    "cases": len(ga["cases"]),
                    "metrics": {
                        m: {
                            "a": float(ga["values"][m].mean()),
                            "b": float(gb["values"][m].mean()),
                            **paired_difference(ga["values"][m], gb["values"][m], resamples, seed),
                        }
                        for m in metrics
                    },
                }
            )
    return entries


def build_intervals(paths, pairs=(), metrics=DEFAULT_METRICS, preset=DEFAULT_PRESET, resamples=RESAMPLES):
    """The intervals document for the result files under `paths`; raises when they cannot be pooled
    (`verify_poolable`, `build_groups`)."""
    verify_poolable(paths)
    rules = RULE_PRESETS[preset]
    _, scored, _ = load_scored(paths, rules, (*SLICES, *HELD_OUT_SPLITS))
    groups = build_groups(scored, metrics)
    return {
        "schema_version": SCHEMA_VERSION,
        "scoring_preset": preset,
        "bootstrap": {"unit": "case", "resamples": resamples, "seed": BOOTSTRAP_SEED, "confidence": CONFIDENCE},
        "metrics": list(metrics),
        "rates": build_rates(groups, metrics, resamples, BOOTSTRAP_SEED),
        "pairs": build_pairs(groups, pairs, metrics, resamples, BOOTSTRAP_SEED),
    }


def build_manifest_points(doc, ours, baseline):
    """The manifest's `result` numbers for `ours` against `baseline`, in percent of dialogs (mean over seeds):
    `baseline` and `value` the headline metric on all of test under the headline citizen, and `points` every
    metric, citizen and held-out slice both models were run on. Raises when the headline cell is missing."""
    rates = {(e["model"], e["citizen"], e["slice"]): e["metrics"] for e in doc["rates"]}
    shared = {k[1:] for k in rates if k[0] == ours} & {k[1:] for k in rates if k[0] == baseline}
    points = []
    for citizen, slice_ in sorted(shared):
        if slice_.split(":")[0] not in (*HELD_OUT_SPLITS, POOLED):
            continue
        for metric in doc["metrics"]:
            points.append(
                {
                    "label": f"{metric}, {citizen}, {slice_.replace(':', ' ')}",
                    "baseline": round(100 * rates[(baseline, citizen, slice_)][metric]["rate"], 1),
                    "value": round(100 * rates[(ours, citizen, slice_)][metric]["rate"], 1),
                }
            )
    headline = f"{HEADLINE_METRIC}, {HEADLINE_CITIZEN}, test"
    point = next((p for p in points if p["label"] == headline), None)
    if point is None:
        raise ValueError(f"no {headline!r} rates for both {ours} and {baseline}: run both on test with that citizen")
    return {"baseline": point["baseline"], "value": point["value"], "points": points}


def _general_verdicts(path):
    """{task: {item id: verdict}} of an `eval.general` result file; a verdict is True, False or None (no verdict)."""
    verdicts = defaultdict(dict)
    for row in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]:
        verdicts[row["task"]][row["id"]] = row["correct"]
    return verdicts


def build_general_pairs(path_a, path_b, resamples=RESAMPLES):
    """Per task of two `eval.general` result files: both accuracies and `paired_difference` (a - b) over the items
    with a verdict in both files, the item as the unit. Raises when the files differ in their tasks or in the
    items of a task."""
    a, b = _general_verdicts(path_a), _general_verdicts(path_b)
    if sorted(a) != sorted(b):
        raise ValueError(f"{path_a} has tasks {sorted(a)}, {path_b} has {sorted(b)}")
    tasks = []
    for task in sorted(a):
        if sorted(a[task]) != sorted(b[task]):
            raise ValueError(f"{path_a} and {path_b} ran different {task} items; the paired test needs the same items")
        ids = [i for i in sorted(a[task]) if a[task][i] is not None and b[task][i] is not None]
        va = np.array([[float(a[task][i])] for i in ids])
        vb = np.array([[float(b[task][i])] for i in ids])
        tasks.append(
            {
                "task": task,
                "items": len(ids),
                "no_verdict": len(a[task]) - len(ids),
                "a": float(va.mean()),
                "b": float(vb.mean()),
                **paired_difference(va, vb, resamples, BOOTSTRAP_SEED),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "a": str(path_a),
        "b": str(path_b),
        "bootstrap": {"unit": "item", "resamples": resamples, "seed": BOOTSTRAP_SEED, "confidence": CONFIDENCE},
        "tasks": tasks,
    }


def _cell(value, low, high, signed=False):
    sign = "+" if signed else ""
    return f"{value:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"


def markdown_tables(doc):
    """The rates table and, when pairs were asked for, the paired-differences table."""
    metrics = doc["metrics"]
    level = f"{doc['bootstrap']['confidence']:.0%}"
    lines = [
        f"| model | citizen | slice | seeds | cases | {' | '.join(f'{m} [{level}]' for m in metrics)} |",
        "|" + "---|" * (5 + len(metrics)),
    ]
    for entry in doc["rates"]:
        cells = [_cell(r["rate"], r["low"], r["high"]) for r in (entry["metrics"][m] for m in metrics)]
        seeds = ",".join(map(str, entry["seeds"]))
        lines.append(
            f"| {entry['model']} | {entry['citizen']} | {entry['slice']} | {seeds} | {entry['cases']} | "
            f"{' | '.join(cells)} |"
        )
    if doc["pairs"]:
        lines += ["", f"| a | b | citizen | slice | cases | metric | a | b | a - b [{level}] | p |", "|" + "---|" * 10]
        for entry in doc["pairs"]:
            for m in metrics:
                r = entry["metrics"][m]
                lines.append(
                    f"| {entry['a']} | {entry['b']} | {entry['citizen']} | {entry['slice']} | {entry['cases']} | "
                    f"{m} | {r['a']:.3f} | {r['b']:.3f} | {_cell(r['diff'], r['low'], r['high'], signed=True)} | "
                    f"{r['p']:.4f} |"
                )
    return "\n".join(lines) + "\n"


def markdown_general_table(doc):
    """One row per task: items, both accuracies, a - b with its interval, p."""
    level = f"{doc['bootstrap']['confidence']:.0%}"
    lines = [f"a: {doc['a']}", f"b: {doc['b']}", "", f"| task | items | a | b | a - b [{level}] | p |"]
    lines.append("|" + "---|" * 6)
    for t in doc["tasks"]:
        lines.append(
            f"| {t['task']} | {t['items']} | {t['a']:.3f} | {t['b']:.3f} | "
            f"{_cell(t['diff'], t['low'], t['high'], signed=True)} | {t['p']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", nargs="+", help="eval.run result directories or files")
    source.add_argument(
        "--general", nargs=2, metavar=("A", "B"), help="two eval.general result files; reports A - B per task"
    )
    parser.add_argument("--out", required=True, help="the JSON document")
    parser.add_argument(
        "--pair", nargs=2, action="append", default=[], metavar=("A", "B"), help="model ids; reports A - B"
    )
    parser.add_argument("--metric", nargs="+", choices=DIALOG_RATES, default=list(DEFAULT_METRICS))
    parser.add_argument("--scoring-rules", choices=sorted(RULE_PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--manifest", help="JSON of the manifest's result numbers, first --pair (A ours, B base)")
    args = parser.parse_args()
    if args.manifest and not (args.results and args.pair):
        parser.error("--manifest needs --results and a --pair")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    if args.general:
        doc = build_general_pairs(*args.general, args.resamples)
        table = markdown_general_table(doc)
    else:
        doc = build_intervals(args.results, args.pair, args.metric, args.scoring_rules, args.resamples)
        table = markdown_tables(doc)
        if args.manifest:
            manifest = build_manifest_points(doc, *args.pair[0])
            Path(args.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.write(table)


if __name__ == "__main__":
    main()
