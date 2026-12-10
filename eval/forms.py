"""Form definitions (`forms/<form_type>/de.yaml`): loading, the field types, and which fields apply to a person."""

from pathlib import Path

import yaml

FORMS_DIR = Path(__file__).resolve().parent.parent / "forms"
LANGS = ("de", "pt", "en")
FIELD_TYPES = ("string", "date", "enum", "number", "list", "phone", "email", "bool", "postcode", "id", "integer")


def load_form(form_type, forms_dir=FORMS_DIR):
    with open(Path(forms_dir) / form_type / "de.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_roles(forms_dir=FORMS_DIR):
    with open(Path(forms_dir) / "roles.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_form_types(forms_dir=FORMS_DIR):
    return sorted(p.parent.name for p in Path(forms_dir).glob("*/de.yaml"))


def is_applicable(field, values):
    """A field applies when it is required, or when its `required_if` condition holds on `values`."""
    cond = field.get("required_if")
    if cond is None:
        return True
    return cond["field"] in values and values[cond["field"]] in cond["in"]


def resolve_applicable(form, values):
    """Names of the fields that apply, in form order, given the values of the fields conditions refer to."""
    return [f["name"] for f in form["fields"] if is_applicable(f, values)]
