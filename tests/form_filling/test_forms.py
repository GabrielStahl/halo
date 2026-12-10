"""Form definitions, the validator, applicability and the standard prompt."""

import copy
import json
from pathlib import Path

import pytest

from eval.forms import FORMS_DIR, get_form_types, load_form, load_roles, resolve_applicable
from eval.validate import validate_case, validate_form
from gen.prompt import PROMPTS, TODAY, build_system_prompt

pytestmark = pytest.mark.cpu

FORM_TYPES = get_form_types()
TEMPLATE_CASE = Path(__file__).resolve().parents[2] / "eval" / "templates" / "case.jsonl"


def test_nine_forms_split_by_role():
    roles = load_roles()
    assert sorted(f for forms in roles.values() for f in forms) == FORM_TYPES
    assert {k: len(v) for k, v in roles.items()} == {
        "seen": 4,
        "heldout_test": 2,
        "heldout_fresh": 1,
        "heldout_dev": 1,
        "heldout_dev2": 1,
        "train_only": 14,
    }


@pytest.mark.parametrize("form_type", FORM_TYPES)
def test_form_is_valid_and_has_a_condition(form_type):
    form = load_form(form_type)
    assert validate_form(form, form_type) == []
    assert any("required_if" in f for f in form["fields"])


@pytest.mark.parametrize("form_type", FORM_TYPES)
def test_committed_prompt_matches_builder(form_type):
    committed = (FORMS_DIR / form_type / "prompt.txt").read_text(encoding="utf-8")
    assert committed == build_system_prompt(form_type) + "\n"


def _break(mutate):
    form = copy.deepcopy(load_form("address_registration"))
    mutate({f["name"]: f for f in form["fields"]}, form)
    return validate_form(form, "address_registration")


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda f, _: f["family_name"]["label"].pop("pt"), "label needs exactly"),
        (lambda f, _: f["sex"]["option_labels"].pop("divers"), "option_labels must cover"),
        (lambda f, _: f["sex"].update(options=["Männlich", "weiblich", "divers", "ohne_angabe"]), "option keys"),
        (lambda f, _: f["previous_city"].update(required_if={"field": "nope", "in": [True]}), "not an earlier field"),
        (lambda f, _: f["previous_city"].update(required_if={"field": "sex", "in": ["unknown"]}), "not options of"),
        (lambda f, _: f["previous_city"].update(required_if={"field": "city", "in": ["Berlin"]}), "enum or bool"),
        (lambda f, _: f["previous_city"].update(required=True), "exactly one of"),
        (lambda f, _: f["street"].update(type="address"), "not in"),
        (lambda f, form: form["fields"].append(copy.deepcopy(f["city"])), "duplicate name"),
        (lambda f, _: f["birth_date"].update(group="new_address"), "must be adjacent"),
    ],
)
def test_validator_rejects_broken_form(mutate, expected):
    errors = _break(mutate)
    assert any(expected in e for e in errors), errors


def test_applicable_follows_conditions():
    form = load_form("address_registration")
    from_abroad = resolve_applicable(form, {"moved_from_abroad": True})
    within = resolve_applicable(form, {"moved_from_abroad": False})
    assert "previous_country" in from_abroad and "previous_city" not in from_abroad
    assert "previous_city" in within and "previous_country" not in within
    unknown = resolve_applicable(form, {})
    assert "previous_city" not in unknown and "previous_country" not in unknown


def test_template_case_is_valid_and_validator_catches_errors():
    forms = {t: load_form(t) for t in FORM_TYPES}
    case = json.loads(TEMPLATE_CASE.read_text(encoding="utf-8"))
    assert validate_case(case, forms) == []
    bad = copy.deepcopy(case)
    bad["truth"]["birth_date"] = "1990-11-03"
    bad["truth"]["delivery"] = "email"
    errors = validate_case(bad, forms)
    assert any("date format" in e for e in errors)
    assert any("applicable must be" in e for e in errors)  # delivery=email makes the email field apply
    assert any("exactly the applicable" in e for e in errors)


def test_prompt_lists_every_field_and_condition():
    form = load_form("bank_account")
    prompt = build_system_prompt(form)
    for f in form["fields"]:
        assert f"- {f['name']}: {f['label']['de']}" in prompt
    assert "(Pflichtfeld, wenn has_tax_id = true)" in prompt
    assert "Optionen:" not in build_system_prompt("tax_id_request").split("- delivery")[0]


@pytest.mark.parametrize("prompt", sorted(PROMPTS))
def test_every_prompt_names_today_once(prompt):
    assert PROMPTS[prompt]("address_registration").count(f"Heute ist der {TODAY:%d.%m.%Y}.") == 1
