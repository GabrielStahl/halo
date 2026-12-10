"""The train-only forms: their value draws, synonyms and overlap check, that training draws them and no eval split
does, and that their phrases leave every eval form's question detection as it is."""

import collections
import copy
import functools
import random
from datetime import date

import pytest
import yaml

from eval.field_detect import SYNONYMS_PATH, _FormIndex, detect_fields, load_synonyms
from eval.forms import get_form_types, load_form, load_roles
from eval.scoring import score_dialog
from eval.validate import validate_case
from gen import form_overlap, profiles
from sim.scripted_assistant import run_scripted_dialog

pytestmark = pytest.mark.cpu

ROLES = load_roles()
TRAIN_ONLY = ROLES["train_only"]
EVAL_FORMS = [t for t in get_form_types() if t not in TRAIN_ONLY]
HELDOUT = form_overlap.get_heldout_types(ROLES)
HELDOUT_FORMS = form_overlap.load_heldout_forms(ROLES)
CORE = form_overlap.resolve_core(ROLES)
CASES_PER_FORM = 40
SHIFTED_TRAIN_ONLY_FROM = 60


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as mp:
        yield mp


@pytest.fixture(scope="module")
def train_cases(monkeypatch_module):
    """The train split's cases around its first train-only index, moved down to SHIFTED_TRAIN_ONLY_FROM so the split
    builds in seconds: the seen-only cases before it, then CASES_PER_FORM per trained form."""
    monkeypatch_module.setattr(profiles, "load_form", functools.lru_cache(maxsize=None)(profiles.load_form))
    monkeypatch_module.setattr(profiles, "TRAIN_ONLY_FROM", SHIFTED_TRAIN_ONLY_FROM)
    n = (len(ROLES["seen"]) + len(TRAIN_ONLY)) * CASES_PER_FORM
    cases = profiles.build_split("train", SHIFTED_TRAIN_ONLY_FROM + n)
    return cases[:SHIFTED_TRAIN_ONLY_FROM], cases[SHIFTED_TRAIN_ONLY_FROM:]


def _names(form_types):
    forms = [load_form(t) for t in form_types]
    return {f["name"] for form in forms for f in form["fields"]}, {
        f["group"] for form in forms for f in form["fields"] if "group" in f
    }


def test_train_only_forms_are_in_no_other_role():
    others = {t for role, types in ROLES.items() if role != "train_only" for t in types}
    assert TRAIN_ONLY and not set(TRAIN_ONLY) & others
    assert set(profiles.TRAIN_FORMS["draws"]) == set(TRAIN_ONLY)


def test_every_drawn_pool_is_a_split_pool():
    pools = [
        spec["pool"] for draws in profiles.TRAIN_FORMS["draws"].values() for spec in draws.values() if "pool" in spec
    ]
    assert set(profiles.TRAIN_FORMS["pools"]) <= set(pools) <= set(profiles.SPLIT_OF)


def test_every_train_only_field_has_a_value_or_a_shared_one():
    shared, _ = _names(ROLES["seen"])
    for form_type in TRAIN_ONLY:
        own = set(profiles.TRAIN_FORMS["draws"][form_type])
        fields = [f["name"] for f in load_form(form_type)["fields"]]
        assert own <= set(fields), form_type
        assert set(fields) - own <= shared, form_type


def test_every_new_field_and_group_has_synonyms():
    table = load_synonyms()
    eval_fields, eval_groups = _names(EVAL_FORMS)
    new_fields, new_groups = _names(TRAIN_ONLY)
    for name in new_fields - eval_fields:
        assert set(table["fields"].get(name, {})) == {"de", "pt", "en"}, name
    for group in new_groups - eval_groups:
        assert set(table["groups"].get(group, {})) == {"de", "pt", "en"}, group


def test_training_draws_train_only_forms_from_their_first_index_only(train_cases):
    before, after = train_cases
    assert {c["form_type"] for c in before} == set(ROLES["seen"])
    counts = collections.Counter(c["form_type"] for c in after)
    assert counts == dict.fromkeys(ROLES["seen"] + TRAIN_ONLY, CASES_PER_FORM)
    assert not set(counts) & set(HELDOUT)
    forms = {t: load_form(t) for t in counts}
    assert all(validate_case(c, forms) == [] for c in after)


def test_train_only_cases_open_and_close_every_condition(train_cases):
    for form_type in TRAIN_ONLY:
        cases = [c for c in train_cases[1] if c["form_type"] == form_type]
        for field in load_form(form_type)["fields"]:
            if "required_if" in field:
                applies = {field["name"] in c["truth"] for c in cases}
                assert applies == {True, False}, (form_type, field["name"])


def test_perfect_assistant_fills_every_train_only_case(train_cases):
    failed = []
    for case in train_cases[1]:
        if case["form_type"] in TRAIN_ONLY:
            record = run_scripted_dialog(case).record()
            turns = sum(m["role"] == "assistant" for m in record["messages"])
            result = score_dialog(load_form(case["form_type"]), case, record, [case["user_lang"]] * turns)
            if not (result["fully_correct"] and result["clean"]):
                failed.append(case["case_id"])
    assert failed == []


def test_training_takes_a_train_only_form_and_refuses_a_held_out_one():
    profiles.reject_untrained_form(TRAIN_ONLY[0])
    for form_type in HELDOUT:
        with pytest.raises(ValueError, match="held-out form"):
            profiles.reject_untrained_form(form_type)


def test_no_eval_split_holds_a_train_only_form():
    splits = [profiles.build_split(s) for s in ("dev", "test", *profiles.SLICES)] + [profiles.build_split("fresh")]
    assert not {c["form_type"] for cases in splits for c in cases} & set(TRAIN_ONLY)


def test_train_only_forms_stay_apart_from_every_held_out_form():
    heldout = HELDOUT_FORMS
    rows = form_overlap.build_table(TRAIN_ONLY, list(heldout.values()), CORE)
    assert len(rows) == len(TRAIN_ONLY) * len(heldout) and set(HELDOUT) <= set(heldout)
    assert form_overlap.find_violations(rows) == []


def test_no_train_only_field_key_is_a_held_out_key_outside_core():
    """A shared key shares its synonyms entry, so a train-only form would change how a held-out form is read."""
    heldout_keys = {f["name"] for form in HELDOUT_FORMS.values() for f in form["fields"]}
    train_keys, _ = _names(TRAIN_ONLY)
    assert (train_keys & heldout_keys) - CORE == set()


class _UniqueKeyLoader(yaml.SafeLoader):
    """Raises on a mapping key given twice, which `yaml.safe_load` resolves silently to the last one."""

    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        duplicates = sorted({k for k in keys if keys.count(k) > 1}, key=str)
        if duplicates:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate keys {duplicates}", node.start_mark)
        return super().construct_mapping(node, deep=deep)


def test_synonyms_have_no_duplicate_key():
    with open(SYNONYMS_PATH, encoding="utf-8") as f:
        assert yaml.load(f, Loader=_UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass


def test_unique_key_loader_refuses_a_duplicate_key():
    with pytest.raises(yaml.constructor.ConstructorError, match="household_members"):
        yaml.load("fields:\n  household_members: [a]\n  household_members: [b]\n", Loader=_UniqueKeyLoader)  # noqa: S506


def _year(value):
    return int(value.split(".")[2])


def _age_cases(train_cases, form_type, field):
    return [c for c in train_cases[1] if c["form_type"] == form_type and field in c["truth"]]


@pytest.mark.parametrize(
    "form_type, field", [("library_card", "discount_reason"), ("language_course", "reduction_reason")]
)
def test_reductions_fit_the_age(train_cases, form_type, field):
    years = profiles.TRAIN_FORMS["draws"][form_type][field]["birth_years"]
    cases = _age_cases(train_cases, form_type, field)
    assert cases
    for case in cases:
        reason, born = case["truth"][field], _year(case["truth"]["birth_date"])
        if reason in years:
            assert years[reason][0] <= born <= years[reason][1], (reason, born)


def test_driving_pupils_are_mostly_young_and_licensed_after_seventeen(train_cases):
    cases = [c for c in train_cases[1] if c["form_type"] == "driving_school"]
    over_40 = [c for c in cases if _year(c["truth"]["birth_date"]) < 1987]
    assert len(over_40) <= 0.2 * len(cases)
    for case in _age_cases(train_cases, "driving_school", "held_licence_since"):
        born = date(*reversed([int(p) for p in case["truth"]["birth_date"].split(".")]))
        issued = date(*reversed([int(p) for p in case["truth"]["held_licence_since"].split(".")]))
        assert (issued - born).days >= 17 * 365 and issued <= date(2026, 6, 30)


def test_age_aware_draws_skip_a_value_outside_its_birth_years():
    spec = {"weights": {"schüler": 1, "rente": 1}, "birth_years": {"schüler": [2002, 2014], "rente": [1930, 1963]}}
    for seed in range(20):
        rng = random.Random(seed)
        assert profiles._spec_value(rng, spec, {"birth_date": "01.01.1955"}, None) == "rente"


def test_overlap_check_flags_a_renamed_copy_of_a_held_out_form():
    core = form_overlap.resolve_core(ROLES)
    rental = load_form("rental_application")
    copied = copy.deepcopy(rental)
    for field in copied["fields"]:
        if field["name"] not in core:
            field["name"] = f"my_{field['name']}"
    for field in copied["fields"]:
        if "required_if" in field:
            field["required_if"]["field"] = f"my_{field['required_if']['field']}"
    row = form_overlap.compare(copied, rental, core)
    assert row["shared_keys"] == [] and row["content"] == 1.0 and row["structure"] == 1.0
    assert form_overlap.is_too_close(row)
    smoker = next(f for f in rental["fields"] if f["name"] == "smoker")
    one_field = {**rental, "fields": [*(f for f in rental["fields"] if f["name"] in core), smoker]}
    row = form_overlap.compare(one_field, rental, core)
    assert row["shared_keys"] == ["smoker"] and not form_overlap.is_too_close(row)


@pytest.mark.parametrize(
    "form_type, text, expected",
    [
        ("gym_membership", "Wie lautet die Telefonnummer Ihres Notfallkontakts?", ["emergency_contact_phone"]),
        ("gym_membership", "What's your phone number?", ["phone"]),
        (
            "gym_membership",
            "What's the name and phone number of your emergency contact?",
            ["emergency_contact_name", "emergency_contact_phone"],
        ),
        ("music_school", "What is your household's monthly net income?", ["household_income"]),
        ("coworking_membership", "How many people will use the office?", ["team_size"]),
        ("coworking_membership", "Soll die Rechnung an eine Firma gehen?", ["invoice_to_company"]),
        ("language_course", "Should we contact you by email or by phone?", ["contact_preference"]),
        ("parking_permit", "Who is the car registered to?", ["vehicle_keeper_name"]),
        ("car_sharing", "Which country issued your driving licence?", ["licence_country"]),
        ("sports_club", "Have you been a member of another sports club before?", ["previous_club_member"]),
        ("blood_donation", "Haben Sie schon einmal Blut gespendet?", ["donated_before"]),
        ("blood_donation", "Quanto você pesa?", ["body_weight"]),
        ("blood_donation", "When did you come back from the trip?", ["travel_return_date"]),
        ("dentist_intake", "Você toma anticoagulante?", ["takes_blood_thinners"]),
        ("hotel_registration", "Wann sind Sie angereist und wann reisen Sie ab?", ["arrival_date", "departure_date"]),
        ("postal_vote", "To which address should we send them?", ["mailing_address"]),
    ],
)
def test_detector_reads_train_only_questions(form_type, text, expected):
    assert detect_fields(load_form(form_type), text) == expected


def _without_train_only_keys(table):
    """The synonyms table without the entries keyed by a field, group or context only train-only forms have."""
    eval_fields, eval_groups = _names(EVAL_FORMS)
    stripped = copy.deepcopy(table)
    for section in ("fields", "bare_questions"):
        stripped[section] = {k: v for k, v in table[section].items() if k in eval_fields}
    stripped["groups"] = {k: v for k, v in table["groups"].items() if k in eval_groups}
    stripped["contextual"] = {
        k: v for k, v in table["contextual"].items() if k in eval_groups or set(v["fields"]) & eval_fields
    }
    return stripped


def _state(value):
    """A comparable form of a phrase index attribute: sets and dicts sorted, recursively."""
    if isinstance(value, dict):
        return sorted((repr(k), _state(v)) for k, v in value.items())
    if isinstance(value, set | frozenset):
        return sorted(repr(_state(v)) for v in value)
    if isinstance(value, list | tuple):
        return [_state(v) for v in value]
    return value


@pytest.mark.parametrize("form_type", EVAL_FORMS)
def test_train_only_synonyms_leave_eval_forms_index_unchanged(form_type):
    table = load_synonyms()
    stripped = _without_train_only_keys(table)
    assert stripped != table
    form = load_form(form_type)
    assert _state(vars(_FormIndex(form, table))) == _state(vars(_FormIndex(form, stripped)))
