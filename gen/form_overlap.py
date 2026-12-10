"""How close each train-only form (`train_only` in forms/roles.yaml) is to each held-out form: the field keys they
share, the fields with similar labels, and the share of their structure (field types and conditions) in common,
counted over the fields outside the identity and address core every form asks. Fails above the limits below.
`python -m gen.form_overlap` prints the table and exits 1 when a pair is too close."""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter

from eval.forms import LANGS, load_form, load_roles

# A field asked by this many seen forms is core (name, birth, address, contact): sharing it says nothing.
CORE_MIN_SEEN_FORMS = 2
# Labels this close (token Jaccard in any one language) name the same thing under another key.
SIMILAR_LABEL = 0.5
# Label words are compared by their first letters, so "Haushalt" and "Haushalts" are one word but
# "Geburtsname" and "Geburtsdatum" are two.
STEM_LETTERS = 8
# Words of three letters or more that carry no meaning of their own in a label.
FILLER_WORDS = frozenset(
    [
        "der",
        "die",
        "das",
        "des",
        "dem",
        "den",
        "ein",
        "eine",
        "einer",
        "eines",
        "für",
        "bei",
        "von",
        "vom",
        "zum",
        "zur",
        "und",
        "oder",
        "mit",
        "ihr",
        "ihre",
        "ihres",
        "dos",
        "das",
        "para",
        "com",
        "por",
        "seu",
        "sua",
        "uma",
        "pro",
        "per",
        "the",
        "for",
        "and",
        "your",
        "with",
        "you",
    ]
)
# The most a train-only form may hold of a held-out form. `content`, the share of the held-out form's non-core
# fields it matches by key or label, stays below the closest seen pair (health_insurance and rental_application,
# 0.33, the overlap behind the rental form's misreading). `structure`, the multiset Jaccard of non-core field
# signatures, is what the new forms exist to vary and seen pairs reach 0.45 with no content in common
# (address_registration and daycare_registration), so alone it flags only a near copy; a pair that shares content
# keeps to the seen pairs' 0.45 (`shared_structure`).
LIMITS = {"content": 0.25, "structure": 0.6, "shared_structure": 0.45}


def _fold(text):
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _label_stems(label):
    words = re.findall(r"[^\W\d_]{3,}", _fold(label))
    return {w[:STEM_LETTERS] for w in words if w not in FILLER_WORDS}


def label_similarity(a, b):
    """The highest token Jaccard of the two fields' labels over the languages."""
    best = 0.0
    for lang in LANGS:
        x, y = _label_stems(a["label"][lang]), _label_stems(b["label"][lang])
        if x | y:
            best = max(best, len(x & y) / len(x | y))
    return best


def resolve_core(roles=None):
    """Field names that at least CORE_MIN_SEEN_FORMS seen forms ask."""
    roles = roles or load_roles()
    counts = Counter(f["name"] for t in roles["seen"] for f in load_form(t)["fields"])
    return frozenset(name for name, n in counts.items() if n >= CORE_MIN_SEEN_FORMS)


def _signature(field, by_name):
    """A field's structure: its type and, when conditional, the type of its gate and what opens it."""
    cond = field.get("required_if")
    if cond is None:
        return field["type"], None
    gate = by_name[cond["field"]]
    opens = "enum" if gate["type"] == "enum" else str(cond["in"][0]).lower()
    return field["type"], (gate["type"], opens)


def _multiset_jaccard(a, b):
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


def compare(form, heldout, core):
    """The overlap of `form` with `heldout` outside `core`: shared keys, similar-label pairs, `content` (the share of
    the held-out form's non-core fields matched by key or label) and `structure` (multiset Jaccard of the non-core
    field signatures)."""
    own = [f for f in form["fields"] if f["name"] not in core]
    theirs = [f for f in heldout["fields"] if f["name"] not in core]
    shared = sorted({f["name"] for f in own} & {f["name"] for f in theirs})
    similar = sorted(
        (a["name"], b["name"], round(s, 2))
        for a in own
        for b in theirs
        if a["name"] != b["name"] and (s := label_similarity(a, b)) >= SIMILAR_LABEL
    )
    matched = set(shared) | {h for _, h, _ in similar}
    signatures = [
        Counter(_signature(f, {g["name"]: g for g in whole["fields"]}) for f in fields)
        for fields, whole in ((own, form), (theirs, heldout))
    ]
    return {
        "form": form["form_type"],
        "heldout": heldout["form_type"],
        "shared_keys": shared,
        "similar_labels": similar,
        "content": round(len(matched) / len(theirs), 2) if theirs else 0.0,
        "structure": round(_multiset_jaccard(*signatures), 2),
    }


def is_too_close(row, limits=LIMITS):
    shared_limit = limits["shared_structure"] if row["content"] > 0 else limits["structure"]
    return row["content"] > limits["content"] or row["structure"] > shared_limit


def find_violations(rows, limits=LIMITS):
    return [r for r in rows if is_too_close(r, limits)]


def build_table(form_types, heldout_forms, core):
    return [compare(load_form(t), h, core) for t in form_types for h in heldout_forms]


def get_heldout_types(roles=None):
    roles = roles or load_roles()
    return [t for role, types in roles.items() if role.startswith("heldout") for t in types]


def load_heldout_forms(roles=None):
    """The held-out forms of forms/ by type."""
    return {t: load_form(t) for t in get_heldout_types(roles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="train_only", help="the forms to check against every held-out form")
    parser.add_argument("--json", action="store_true", help="one JSON row per pair instead of the table")
    args = parser.parse_args()
    roles = load_roles()
    heldout = load_heldout_forms(roles).values()
    rows = build_table(roles[args.role], list(heldout), resolve_core(roles))
    for r in rows:
        if args.json:
            sys.stdout.write(json.dumps(r, ensure_ascii=False) + "\n")
        else:
            similar = ", ".join(f"{a}~{b}" for a, b, _ in r["similar_labels"])
            sys.stdout.write(
                f"{r['form']:24} {r['heldout']:22} content {r['content']:.2f} structure {r['structure']:.2f}"
                f"  keys [{', '.join(r['shared_keys'])}] labels [{similar}]\n"
            )
    violations = find_violations(rows)
    for r in violations:
        sys.stdout.write(f"TOO CLOSE: {r['form']} vs {r['heldout']} (limits {LIMITS})\n")
    sys.exit(1 if violations else 0)


if __name__ == "__main__":
    main()
