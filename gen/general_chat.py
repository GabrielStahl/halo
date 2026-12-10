"""General-chat rows for the SFT mix (`gen.general_rows`): a fixed UltraChat sample and German and Portuguese Aya
rows, each dataset at a pinned revision. Needs `datasets`, so it runs in the Halo image.
`python -m gen.general_chat --n 600 --aya-n 200 --out general.jsonl`."""

import argparse
import json
import sys
from collections import Counter

from datasets import load_dataset

from gen.general_rows import (
    AYA,
    AYA_LANGUAGES,
    AYA_REVISION,
    ULTRACHAT,
    ULTRACHAT_REVISION,
    build_aya_rows,
    build_ultrachat_rows,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True, help="UltraChat conversations")
    parser.add_argument("--aya-n", type=int, default=0, help="Aya rows per language (de, pt)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = build_ultrachat_rows(load_dataset(ULTRACHAT, revision=ULTRACHAT_REVISION, split="train_sft"), args.n)
    if args.aya_n:
        aya = load_dataset(AYA, revision=AYA_REVISION, split="train")
        wanted = set(AYA_LANGUAGES.values())
        records = [(i, r) for i, r in enumerate(aya) if r["language"] in wanted]
        for lang in AYA_LANGUAGES:
            rows += build_aya_rows(records, lang, args.aya_n)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "rows": len(rows),
        "lang": Counter(r["lang"] for r in rows),
        "limited": sum(bool(r.get("limit")) for r in rows),
    }
    sys.stdout.write(json.dumps(report, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
