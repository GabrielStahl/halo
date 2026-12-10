"""The frozen GSM8K and MMLU subsets of the general check (`eval/data/general/`, provenance in its `sources.yaml`).
`download` dumps the pinned source files and the German and Portuguese Aya records to JSONL (Halo image only);
`build` grows each subset to its `items` count from those dumps, every row already there kept, skipping a
candidate that overlaps an SFT row or an Aya record. `python -m gen.general_check download --out DIR`, then
`python -m gen.general_check build --sources DIR --exclude general.jsonl general_v2.jsonl`."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from eval.general import DATA_DIR, LETTERS, load_items
from gen.dedup import shingles
from gen.general_rows import AYA, AYA_LANGUAGES, AYA_REVISION, item_text, overlapping_indices

SOURCES = DATA_DIR / "sources.yaml"
SELECTION_SEED = 20261203
GROWN_TASKS = ("gsm8k", "mmlu")
# Candidates screened beyond the target, so a few skipped for overlap still leave enough.
SCREEN_MARGIN = 100


def load_sources():
    with open(SOURCES, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download(out):
    """Writes `<task>.jsonl` (each source row with its `index`) for GSM8K and MMLU at the pinned revisions, and
    `aya.jsonl` with the German and Portuguese Aya train records (`index` in the full split)."""
    import pyarrow.parquet as pq  # noqa: PLC0415 (exists only in the image)
    from datasets import load_dataset  # noqa: PLC0415 (exists only in the image)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 (exists only in the image)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    for task in GROWN_TASKS:
        spec = sources[task]
        path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"], repo_type="dataset")
        rows = pq.read_table(path).to_pylist()
        _write_jsonl(out / f"{task}.jsonl", [{"index": i, **row} for i, row in enumerate(rows)])
    aya = load_dataset(AYA, revision=AYA_REVISION, split="train")
    wanted = set(AYA_LANGUAGES.values())
    keys = ("inputs", "targets", "language", "annotation_type")
    records = [{"index": i, **{k: r[k] for k in keys}} for i, r in enumerate(aya) if r["language"] in wanted]
    _write_jsonl(out / "aya.jsonl", records)


def build_gsm8k_item(row):
    return {
        "id": f"gsm8k-{row['index']}",
        "index": row["index"],
        "question": row["question"],
        "answer": row["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
    }


def build_mmlu_item(row):
    return {
        "id": f"mmlu-{row['index']}",
        "index": row["index"],
        "subject": row["subject"],
        "question": row["question"],
        "choices": row["choices"],
        "answer": LETTERS[row["answer"]],
    }


def order_gsm8k(n_rows, kept, excluded=frozenset(), seed=SELECTION_SEED):
    """Source indices in selection order: the `kept` rows (sorted), then the others shuffled with `seed`, less
    `excluded`."""
    rest = sorted(set(range(n_rows)) - set(kept))
    random.Random(seed).shuffle(rest)
    return sorted(kept) + [i for i in rest if i not in excluded]


def order_mmlu(subjects, kept, excluded=frozenset(), seed=SELECTION_SEED):
    """Source indices in selection order, a round-robin over the subjects (sorted, then shuffled with `seed`):
    each subject offers its `kept` rows first, then its other rows shuffled with `"{seed}/{subject}"`, less
    `excluded`. `subjects` maps each subject to its source indices."""
    kept = set(kept)
    order = sorted(subjects)
    random.Random(seed).shuffle(order)
    queues = {}
    for subject in order:
        rest = sorted(set(subjects[subject]) - kept)
        random.Random(f"{seed}/{subject}").shuffle(rest)
        queues[subject] = sorted(kept & set(subjects[subject])) + [i for i in rest if i not in excluded]
    longest = max(map(len, queues.values()))
    return [queues[s][level] for level in range(longest) for s in order if level < len(queues[s])]


def select(order, kept, n):
    """The first `n` indices of `order`, sorted. Raises when `order` is shorter or leaves out a kept index."""
    chosen = order[:n]
    if len(chosen) < n:
        raise ValueError(f"only {len(chosen)} candidates are left after the overlap screen; {n} requested")
    missing = sorted(set(kept) - set(chosen))
    if missing:
        raise ValueError(f"the first {n} candidates leave out kept rows {missing[:5]}; raise the target")
    return sorted(chosen)


def screen(texts, other_texts):
    """{position in `texts`: the first of `other_texts` it overlaps (`overlapping_indices`)} for each that does."""
    own = [shingles(t) for t in texts]
    hits = {}
    for other in other_texts:
        for i in overlapping_indices(other, own):
            hits.setdefault(i, other)
    return hits


def exclusion_texts(exclude_files, aya_records):
    """Every message of the SFT row files and the user turn and answer of every Aya record."""
    texts = [m["content"] for path in exclude_files for row in _read_jsonl(path) for m in row["messages"]]
    return texts + [r[k] for r in aya_records for k in ("inputs", "targets")]


def verify_kept(task, items, rows):
    """Raises when a frozen item differs from its source row as `build_<task>_item` reads it."""
    build = {"gsm8k": build_gsm8k_item, "mmlu": build_mmlu_item}[task]
    for item in items:
        if build(rows[item["index"]]) != item:
            raise ValueError(f"{item['id']} differs from {task} row {item['index']} of the source dump")


def _orders(gsm8k_rows, mmlu_subjects, kept, excluded):
    return {
        "gsm8k": order_gsm8k(gsm8k_rows, kept["gsm8k"], excluded["gsm8k"]),
        "mmlu": order_mmlu(mmlu_subjects, kept["mmlu"], excluded["mmlu"]),
    }


def build(sources_dir, exclude_files):
    """Grows the GSM8K and MMLU files in place to their `sources.yaml` counts. Returns a report: counts kept and
    added, candidates skipped for overlap, and the frozen rows of every task that overlap an exclusion text."""
    sources_dir = Path(sources_dir)
    targets = load_sources()
    frozen = load_items()
    rows = {task: _read_jsonl(sources_dir / f"{task}.jsonl") for task in GROWN_TASKS}
    for task in GROWN_TASKS:
        verify_kept(task, frozen[task], rows[task])
    kept = {task: [i["index"] for i in frozen[task]] for task in GROWN_TASKS}
    subjects = defaultdict(list)
    for row in rows["mmlu"]:
        subjects[row["subject"]].append(row["index"])
    build_item = {"gsm8k": build_gsm8k_item, "mmlu": build_mmlu_item}
    full = _orders(len(rows["gsm8k"]), subjects, kept, dict.fromkeys(GROWN_TASKS, frozenset()))
    candidates = [
        (task, i)
        for task in GROWN_TASKS
        for i in full[task][: targets[task]["items"] + SCREEN_MARGIN]
        if i not in set(kept[task])
    ]
    frozen_rows = [(task, item) for task, items in frozen.items() for item in items]
    texts = [item_text(build_item[t](rows[t][i])) for t, i in candidates] + [item_text(r) for _, r in frozen_rows]
    hits = screen(texts, exclusion_texts(exclude_files, _read_jsonl(sources_dir / "aya.jsonl")))
    excluded = {t: {i for k, (task, i) in enumerate(candidates) if task == t and k in hits} for t in GROWN_TASKS}
    report = {"skipped": {t: sorted(excluded[t]) for t in GROWN_TASKS}, "counts": {}}
    orders = _orders(len(rows["gsm8k"]), subjects, kept, excluded)
    for task in GROWN_TASKS:
        chosen = select(orders[task], kept[task], targets[task]["items"])
        unscreened = sorted(set(chosen) - set(kept[task]) - {i for t, i in candidates if t == task})
        if unscreened:
            raise ValueError(f"{task} rows {unscreened[:5]} were chosen unscreened; raise SCREEN_MARGIN")
        _write_jsonl(DATA_DIR / f"{task}.jsonl", [build_item[task](rows[task][i]) for i in chosen])
        report["counts"][task] = {"kept": len(kept[task]), "added": len(chosen) - len(kept[task])}
    report["frozen_overlaps"] = [
        {"id": item["id"], "text": hits[len(candidates) + k][:200]}
        for k, (_, item) in enumerate(frozen_rows)
        if len(candidates) + k in hits
    ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    down = sub.add_parser("download")
    down.add_argument("--out", required=True)
    grow = sub.add_parser("build")
    grow.add_argument("--sources", required=True, help="the download directory")
    grow.add_argument("--exclude", nargs="*", default=[], help="SFT row files (JSONL with messages)")
    args = parser.parse_args()
    if args.command == "download":
        download(args.out)
        return
    sys.stdout.write(json.dumps(build(args.sources, args.exclude), ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
