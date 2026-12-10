"""Checks a form definition and a hidden-profile case file; `python -m eval.validate --forms DIR --cases FILE`."""

import argparse
import json
import re
import sys
from pathlib import Path

from eval.forms import FIELD_TYPES, FORMS_DIR, LANGS, get_form_types, load_form, resolve_applicable

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
OPTION_RE = re.compile(r"^[a-zäöüß][a-zäöüß0-9_]*$")  # option keys are German words
SPLITS = ("train", "dev", "test", "fresh")
PERSONAS = ("precise", "rambling", "vague", "terse", "typo", "non_native", "elderly")
OPENING_LEVELS = ("none", "some", "most")
VALUE_PATTERNS = {
    "date": re.compile(r"^\d{2}\.\d{2}\.\d{4}$"),
    "postcode": re.compile(r"^\d{5}$"),
    "phone": re.compile(r"^\+\d[\d ]{6,}$"),
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$"),
    "number": re.compile(r"^\d+(,\d+)?$"),
    "integer": re.compile(r"^\d+$"),
}


def _labels_errors(where, labels):
    if not isinstance(labels, dict) or set(labels) != set(LANGS):
        return [f"{where}: label needs exactly the languages {LANGS}"]
    return [f"{where}: empty {lang} label" for lang in LANGS if not str(labels[lang]).strip()]


def validate_form(form, form_type=None):
    """Returns the list of problems in a form definition; empty when it is valid."""
    errors = []
    if form_type is not None and form.get("form_type") != form_type:
        errors.append(f"form_type {form.get('form_type')!r} differs from its folder {form_type!r}")
    if form.get("language") != "de":
        errors.append("language must be de")
    if not str(form.get("title", "")).strip():
        errors.append("title is missing")
    if form.get("formats", {}).get("date") != "DD.MM.YYYY":
        errors.append("formats.date must be DD.MM.YYYY")
    fields = form.get("fields") or []
    if not fields:
        errors.append("no fields")
    seen = {}
    for f in fields:
        name = f.get("name", "")
        where = f"field {name!r}"
        if not NAME_RE.match(name):
            errors.append(f"{where}: name must be snake_case")
        if name in seen:
            errors.append(f"{where}: duplicate name")
        errors += _labels_errors(where, f.get("label"))
        ftype = f.get("type")
        if ftype not in FIELD_TYPES:
            errors.append(f"{where}: type {ftype!r} not in {FIELD_TYPES}")
        if ftype == "enum":
            options = f.get("options") or []
            if not options or not all(OPTION_RE.match(o) for o in options):
                errors.append(f"{where}: enum needs lowercase snake_case option keys")
            option_labels = f.get("option_labels") or {}
            if set(option_labels) != set(options):
                errors.append(f"{where}: option_labels must cover exactly the options")
            for o, labels in option_labels.items():
                errors += _labels_errors(f"{where} option {o!r}", labels)
        elif "options" in f or "option_labels" in f:
            errors.append(f"{where}: only an enum has options")
        has_required = f.get("required") is True
        cond = f.get("required_if")
        if has_required == (cond is not None):
            errors.append(f"{where}: needs exactly one of `required: true` and `required_if`")
        if cond is not None:
            target = seen.get(cond.get("field"))
            if target is None:
                errors.append(f"{where}: required_if refers to {cond.get('field')!r}, not an earlier field")
            elif target.get("required_if") is not None:
                errors.append(f"{where}: required_if must refer to an unconditional field")
            elif target["type"] == "enum" and not set(cond.get("in") or []) <= set(target["options"]):
                errors.append(f"{where}: required_if values are not options of {target['name']!r}")
            elif target["type"] == "bool" and not all(v in (True, False) for v in cond.get("in") or [None]):
                errors.append(f"{where}: required_if on a bool takes true or false")
            elif target["type"] not in ("enum", "bool"):
                errors.append(f"{where}: required_if must refer to an enum or bool field")
        seen[name] = f
    groups = [f.get("group") for f in fields]
    for g in {g for g in groups if g}:
        idx = [i for i, x in enumerate(groups) if x == g]
        if idx != list(range(idx[0], idx[-1] + 1)):
            errors.append(f"group {g!r}: its fields must be adjacent")
    return errors


def _value_errors(where, field, value):
    ftype = field["type"]
    if ftype == "enum":
        return [] if value in field["options"] else [f"{where}: {value!r} is not an option"]
    if ftype == "bool":
        return [] if isinstance(value, bool) else [f"{where}: must be true or false"]
    if ftype == "list":
        ok = isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)
        return [] if ok else [f"{where}: must be a non-empty list of strings"]
    if not isinstance(value, str) or not value.strip():
        return [f"{where}: must be a non-empty string"]
    pattern = VALUE_PATTERNS.get(ftype)
    return [f"{where}: {value!r} does not match the {ftype} format"] if pattern and not pattern.match(value) else []


def validate_case(case, forms):
    """Returns the list of problems in one hidden-profile case; `forms` maps form_type to its definition."""
    cid = case.get("case_id", "?")
    errors = []
    for key, allowed in (
        ("split", SPLITS),
        ("user_lang", LANGS),
        ("persona", PERSONAS),
        ("opening_level", OPENING_LEVELS),
    ):
        if case.get(key) not in allowed:
            errors.append(f"{cid}: {key} {case.get(key)!r} not in {allowed}")
    form = forms.get(case.get("form_type"))
    if form is None:
        return errors + [f"{cid}: unknown form_type {case.get('form_type')!r}"]
    truth = case.get("truth") or {}
    by_name = {f["name"]: f for f in form["fields"]}
    applicable = resolve_applicable(form, truth)
    if case.get("applicable") != applicable:
        errors.append(f"{cid}: applicable must be {applicable}, as the conditions on truth give")
    if set(truth) != set(applicable):
        errors.append(f"{cid}: truth must hold exactly the applicable fields")
    for name, value in truth.items():
        if name in by_name:
            errors += _value_errors(f"{cid} truth.{name}", by_name[name], value)
    for key in ("known_as", "vague", "accept", "vague_first", "traps"):
        extra = set(case.get(key) or {}) - set(applicable)
        if extra:
            errors.append(f"{cid}: {key} has fields that do not apply: {sorted(extra)}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forms", default=str(FORMS_DIR), help="folder of <form_type>/de.yaml")
    parser.add_argument("--cases", help="a .jsonl of hidden profiles to check against the forms")
    args = parser.parse_args()
    forms = {t: load_form(t, args.forms) for t in get_form_types(args.forms)}
    errors = [f"{t}: {e}" for t, form in forms.items() for e in validate_form(form, t)]
    if args.cases:
        with open(args.cases, encoding="utf-8") as f:
            errors += [e for line in f if line.strip() for e in validate_case(json.loads(line), forms)]
    if errors:
        sys.exit("\n".join(errors))
    sys.stdout.write(f"ok: {len(forms)} forms" + (f", cases in {Path(args.cases).name}" if args.cases else "") + "\n")


if __name__ == "__main__":
    main()
