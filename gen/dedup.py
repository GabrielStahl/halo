"""Overlap between splits, run before every training run: exact pool values shared by two splits, and near-duplicate
rows by character n-gram Jaccard, both on the variable spans (profile values) and on whole rows.
`python -m gen.dedup eval/data/dev.jsonl eval/data/test.jsonl train.jsonl ...`."""

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations

# Values drawn from split-disjoint pools or generated per case; a value in two splits is a leak.
DISJOINT_FIELDS = (
    "family_name",
    "given_names",
    "birth_city",
    "previous_insurer",
    "birth_name",
    "child_given_names",
    "street",
    "city",
    "previous_city",
    "employer_name",
    "university",
    "tax_id",
    "iban",
    "us_tin",
    "meter_number",
    "email",
    "phone",
    "current_landlord",
    "sibling_given_names",
    "parent_employer",
)
NGRAM = 5
NEAR_DUPLICATE_JACCARD = 0.8


def variable_spans(row):
    """The text that differs between rows of one form type: profile values and their phrasings, plus the
    citizen's messages when the row is a conversation."""
    parts = [json.dumps(row.get(k, {}), ensure_ascii=False, sort_keys=True) for k in ("truth", "known_as", "vague")]
    parts += [m["content"] for m in row.get("messages", []) if m["role"] == "user"]
    return "\n".join(parts)


def whole_row(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def shingles(text, n=NGRAM):
    text = " ".join(text.lower().split())
    return {text[i : i + n] for i in range(max(1, len(text) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


def exact_overlaps(rows_by_split):
    """{field: {value: sorted splits}} for every disjoint-pool value found in more than one split."""
    seen = defaultdict(lambda: defaultdict(set))
    for split, rows in rows_by_split.items():
        for row in rows:
            for name in DISJOINT_FIELDS:
                if name in row.get("truth", {}):
                    seen[name][str(row["truth"][name])].add(split)
    return {
        name: {v: sorted(s) for v, s in values.items() if len(s) > 1}
        for name, values in seen.items()
        if any(len(s) > 1 for s in values.values())
    }


def near_duplicates(rows_by_split, text_of, threshold=NEAR_DUPLICATE_JACCARD):
    """Pairs of rows from different splits whose `text_of` shingle sets have Jaccard >= threshold, plus the
    highest Jaccard seen per split pair (the report shows how close the closest rows are)."""
    sets = {s: [(r.get("case_id"), shingles(text_of(r))) for r in rows] for s, rows in rows_by_split.items()}
    pairs, closest = [], {}
    for a, b in combinations(sorted(sets), 2):
        best = 0.0
        for id_a, sh_a in sets[a]:
            for id_b, sh_b in sets[b]:
                j = jaccard(sh_a, sh_b)
                best = max(best, j)
                if j >= threshold:
                    pairs.append((a, id_a, b, id_b, round(j, 3)))
        closest[f"{a}-{b}"] = round(best, 3)
    return pairs, closest


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help=".jsonl files; each row's `split` key groups it")
    args = parser.parse_args()
    rows_by_split = defaultdict(list)
    for path in args.files:
        for row in _load(path):
            rows_by_split[row["split"]].append(row)
    exact = exact_overlaps(rows_by_split)
    near_spans, closest_spans = near_duplicates(rows_by_split, variable_spans)
    _, closest_rows = near_duplicates(rows_by_split, whole_row, threshold=1.1)
    report = {
        "rows": {s: len(r) for s, r in rows_by_split.items()},
        "exact_overlaps": exact,
        "near_duplicates_variable_spans": near_spans,
        "closest_jaccard_variable_spans": closest_spans,
        "closest_jaccard_whole_rows": closest_rows,
    }
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    sys.exit(1 if exact or near_spans else 0)


if __name__ == "__main__":
    main()
