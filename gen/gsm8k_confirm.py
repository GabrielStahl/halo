"""The sealed GSM8K confirmation set (family `confirm` of `eval.general`): the GSM8K test items the general check
never asks, less every near or exact copy of a message of the general training rows, written to
`eval/data/general/gsm8k_confirm.jsonl` with its seal (`gsm8k_confirm.json`: ids, item hashes, the list's hash, the
screened files and the drops). `python -m gen.gsm8k_confirm --sources DIR --exclude ROWS.jsonl ...`, DIR holding
`gsm8k.jsonl` of `gen.general_check download`."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from eval.general import CONFIRM_TASK, DATA_DIR, item_sha256, load_items, seal_sha256
from gen.general_check import build_gsm8k_item, load_sources, screen, verify_kept
from gen.general_rows import item_text

SEAL = DATA_DIR / f"{CONFIRM_TASK}.json"


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fold(text):
    return " ".join(text.casefold().split())


def training_texts(paths):
    """{message text: "<file name>:<case id>" of its first row} over the general rows of `paths`: every row of a
    general or skill file, and the rows of an SFT export whose `form_type` is "general"."""
    texts = {}
    for path in paths:
        for row in _read_jsonl(path):
            if row.get("form_type", "general") != "general":
                continue
            for message in row["messages"]:
                texts.setdefault(message["content"], f"{Path(path).name}:{row['case_id']}")
    return texts


def screen_candidates(items, texts):
    """{item id: (reason, training row)} for each of `items` whose question a training text copies: "exact" when a
    message holds the question whitespace- and case-folded, else "near" when `screen` finds an overlap."""
    near = screen([item_text(i) for i in items], list(texts))
    folded = {}
    for text, row in texts.items():
        folded.setdefault(_fold(text), row)
    corpus = "\x00".join(folded)
    drops = {}
    for k, item in enumerate(items):
        question = _fold(item["question"])
        if question in corpus:
            drops[item["id"]] = ("exact", next(row for text, row in folded.items() if question in text))
        elif k in near:
            drops[item["id"]] = ("near", texts[near[k]])
    return drops


def build_confirmation(source_rows, check_items, texts):
    """(items, drops): the GSM8K items of `source_rows` (a test-split dump) outside `check_items`, sorted by index,
    less `screen_candidates`. Raises when a check item differs from its source row."""
    verify_kept("gsm8k", check_items, source_rows)
    asked = {item["index"] for item in check_items}
    candidates = [build_gsm8k_item(row) for row in source_rows if row["index"] not in asked]
    drops = screen_candidates(candidates, texts)
    return [i for i in candidates if i["id"] not in drops], drops


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_seal(items, drops, source_rows, check_items, exclude_files):
    spec = load_sources()["gsm8k"]
    return {
        "source": {k: spec[k] for k in ("repo", "revision", "file")},
        "source_rows": len(source_rows),
        "check_items_left_out": len(check_items),
        "screened_against": [{"file": Path(p).name, "sha256": _file_sha256(p)} for p in exclude_files],
        "dropped": [{"id": i, "reason": reason, "row": row} for i, (reason, row) in sorted(drops.items())],
        "items": [{"id": item["id"], "sha256": item_sha256(item)} for item in items],
        "sha256": seal_sha256(items),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, help="the gen.general_check download directory")
    parser.add_argument("--exclude", nargs="+", required=True, help="training row files (JSONL with messages)")
    args = parser.parse_args()
    source_rows = _read_jsonl(Path(args.sources) / "gsm8k.jsonl")
    check_items = load_items(tasks=("gsm8k",))["gsm8k"]
    items, drops = build_confirmation(source_rows, check_items, training_texts(args.exclude))
    seal = build_seal(items, drops, source_rows, check_items, args.exclude)
    with open(DATA_DIR / f"{CONFIRM_TASK}.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    SEAL.write_text(json.dumps(seal, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    reasons = [d["reason"] for d in seal["dropped"]]
    report = {
        "candidates": len(source_rows) - len(check_items),
        "items": len(items),
        "dropped": {r: reasons.count(r) for r in sorted(set(reasons))},
    }
    sys.stdout.write(json.dumps({**report, "sha256": seal["sha256"]}, indent=1) + "\n")


if __name__ == "__main__":
    main()
