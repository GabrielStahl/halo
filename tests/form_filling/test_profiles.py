"""Hidden profiles, phrasing templates, split-disjoint pools and the dedup report."""

import collections
import copy
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from eval.forms import LANGS, load_form, load_roles
from eval.scoring import score_fields
from eval.validate import validate_case
from gen import dedup, phrasing, profiles, sft_data
from gen.prompt import TODAY

pytestmark = pytest.mark.cpu

DATA_DIR = Path(__file__).resolve().parents[2] / "eval" / "data"
# Truths of train cases 0..299: generated batches map case ids to cases by index, so train draws never change.
TRAIN_300_TRUTHS_SHA256 = "95cbf8f6c6a116cc29aa592f3b92466175398edb39f22216967dacf75eabe6ac"
# Train cases 0..299, whole rows byte for byte: resizing an eval split must leave train as it is.
TRAIN_300_SHA256 = "922e021cee9c2eb4444b9743f6b4ba7edfa3dcdb55b559ff8e35deaf40bc759e"
# The committed case files and the default fresh cases, byte for byte: a new form, pool or field draw must leave
# every existing split as it is.
CASE_FILE_SHA256 = {
    "dev": "bac0c55d7ab1c475af8bdcc8c78b6f5c1d9856d4106baeb1bb49f6ab596a9054",
    "test": "f0bb748707e0cf53be06ec876e6c775542f8b8499bf146a8b6fc8d86454ba775",
    "dev_unseen": "d4f624ccfd32930c9294bf8ef558f188cbe6174f042982093a0d5d07f0d7cc24",
    "dev_unseen2": "8df340ab32ce74c630718b958ca03430ad5566ff98aad83354df71ccc82bdda4",
}
FRESH_100_SHA256 = "ddb424e8c7329ee21b9fc06d8279ecef7abceb49fa82f96c294d3cbcff4e98b0"
# Date fields that name a start or a validity still to come; every other date field is one the person has lived.
DATES_AFTER_TODAY = (
    "care_start_date",
    "contract_start",
    "membership_start",
    "internship_start",
    "work_permit_valid_until",
    "departure_date",
)


@pytest.fixture(scope="module")
def splits():
    return {
        "dev": profiles.build_split("dev"),
        "test": profiles.build_split("test"),
        "fresh": profiles.build_split("fresh"),
        "train": profiles.build_split("train", 300),
    }


def _jsonl(cases):
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases).encode("utf-8")


@pytest.mark.parametrize("split", ["dev", "test", "dev_unseen", "dev_unseen2"])
def test_committed_case_files_match_generator(split, splits):
    committed = (DATA_DIR / f"{split}.jsonl").read_bytes()
    assert hashlib.sha256(committed).hexdigest() == CASE_FILE_SHA256[split]
    assert committed == _jsonl(splits[split] if split in splits else profiles.build_split(split))


def test_default_fresh_cases_are_unchanged(splits):
    assert hashlib.sha256(_jsonl(splits["fresh"])).hexdigest() == FRESH_100_SHA256


def test_train_rows_are_unchanged(splits):
    assert hashlib.sha256(_jsonl(splits["train"])).hexdigest() == TRAIN_300_SHA256


@pytest.mark.parametrize(
    "split, sizes",
    [
        (
            "test",
            {"address_registration": 15, "tax_id_request": 15, "health_insurance": 15, "bank_account": 15}
            | {"child_benefit": 45, "broadcast_fee": 45},
        ),
        (
            "fresh",
            {"address_registration": 9, "tax_id_request": 9, "health_insurance": 9, "bank_account": 9}
            | {"child_benefit": 22, "broadcast_fee": 21, "electricity_contract": 21},
        ),
    ],
)
def test_test_and_fresh_are_mostly_unseen_forms_balanced_within_each_form(split, sizes, splits):
    by_form = collections.defaultdict(list)
    for c in splits[split]:
        by_form[c["form_type"]].append(c)
    assert {form: len(cases) for form, cases in by_form.items()} == sizes
    for form, cases in by_form.items():
        for key, values in (("user_lang", LANGS), ("persona", profiles.EVAL_PERSONAS)):
            counts = collections.Counter(c[key] for c in cases)
            assert set(counts) <= set(values) and max(counts.values()) - min(counts.values()) <= 1, (form, counts)
            assert len(counts) == min(len(values), len(cases)), (form, counts)
        openings = collections.Counter(c["opening_level"] for c in cases)
        for level, weight in profiles.OPENING_LEVELS:
            assert abs(openings[level] - weight * len(cases)) < 1, (form, openings)


def test_dev_unseen_is_one_untrained_form_on_dev_pools(splits):
    cases, roles = profiles.build_split("dev_unseen"), load_roles()
    assert len(cases) == 50 and {c["form_type"] for c in cases} == set(roles["heldout_dev"])
    assert not set(roles["heldout_dev"]) & {c["form_type"] for split in splits.values() for c in split}
    assert {c["split"] for c in cases} == {"dev"}
    assert not {c["seed"] for c in cases} & {c["seed"] for split in splits.values() for c in split}
    assert {c["persona"] for c in cases} == set(profiles.EVAL_PERSONAS)
    assert min(collections.Counter(c["user_lang"] for c in cases).values()) >= 16
    for condition, dependent, opens in (
        ("employment_status", "employer_name", "angestellt"),
        ("has_pets", "pet_type", True),
        ("currently_renting", "current_landlord", True),
    ):
        assert len({c["truth"][condition] == opens for c in cases}) == 2, condition
        assert all((dependent in c["truth"]) == (c["truth"][condition] == opens) for c in cases), dependent
    assert {c["truth"]["pet_type"] for c in cases if c["truth"]["has_pets"]} == set(profiles.PET_CYCLE)
    for c in cases:
        (low, high), (first, last) = profiles.RENTAL_INCOME_AND_BIRTH_YEARS[c["truth"]["employment_status"]]
        assert low <= int(c["truth"]["monthly_net_income"]) <= high, c["case_id"]
        assert first <= int(c["truth"]["birth_date"][-4:]) <= last, c["case_id"]
    landlords = [c["truth"]["current_landlord"] for c in cases if "current_landlord" in c["truth"]]
    assert len(set(landlords)) >= len(landlords) // 2


def test_dev_unseen2_is_another_untrained_form_on_dev_pools(splits):
    cases, unseen, roles = profiles.build_split("dev_unseen2"), profiles.build_split("dev_unseen"), load_roles()
    assert len(cases) == 50 and {c["form_type"] for c in cases} == set(roles["heldout_dev2"])
    assert not set(roles["heldout_dev2"]) & set(roles["heldout_dev"])
    assert not set(roles["heldout_dev2"]) & {c["form_type"] for split in splits.values() for c in split}
    assert {c["split"] for c in cases} == {"dev"}
    assert [c["seed"] for c in cases] == [max(c["seed"] for c in unseen) + 1 + i for i in range(50)]
    assert {c["persona"] for c in cases} == set(profiles.EVAL_PERSONAS)
    assert min(collections.Counter(c["user_lang"] for c in cases).values()) >= 16
    assert dedup.exact_overlaps({"dev": cases, "train": splits["train"], "test": splits["test"]}) == {}
    for condition, dependent in (("parent_employed", "parent_employer"), ("sibling_in_kita", "sibling_given_names")):
        assert {c["truth"][condition] for c in cases} == {True, False}, condition
        assert all((dependent in c["truth"]) == c["truth"][condition] for c in cases), dependent
    by_name = {f["name"]: f for f in load_form("daycare_registration")["fields"]}
    for name in ("care_scope", "diet"):
        assert {c["truth"][name] for c in cases} == set(by_name[name]["options"]), name
    assert {c["truth"]["measles_protection"] for c in cases} == {True, False}
    first, last = profiles.DAYCARE_CHILD_BIRTH_DATES
    for c in cases:
        truth = c["truth"]
        names = [truth[n] for n in ("given_names", "child_given_names", "sibling_given_names") if n in truth]
        assert len(set(names)) == len(names), c["case_id"]
        day, month, year = map(int, truth["child_birth_date"].split("."))
        assert first <= date(year, month, day) <= last, c["case_id"]
        day, month, year = map(int, truth["care_start_date"].split("."))
        assert day == 1 and year == profiles.DAYCARE_START_YEAR, c["case_id"]
    families = [tuple(c["truth"][n] for n in ("family_name", "given_names", "child_given_names")) for c in cases]
    assert len(set(families)) == len(families)


def test_child_benefit_dates_fit_a_parent_and_a_minor_child():
    """Over many fresh seeds: the parent is 18 to 50 at the child's birth, the child under 18 on `TODAY`, and a
    foster placement lies between the birth and `TODAY`."""
    youngest, oldest = profiles.CHILD_BENEFIT_PARENT_AGES
    fresh = [c for seed in range(8) for c in profiles.build_split("fresh", 100, seed)]
    cases = [c for c in fresh if c["form_type"] == "child_benefit"]
    fostered = 0
    for c in cases:
        truth = c["truth"]
        parent, child = profiles._parse_date(truth["birth_date"]), profiles._parse_date(truth["child_birth_date"])
        assert profiles._years_before(child, oldest) <= parent <= profiles._years_before(child, youngest), c["case_id"]
        assert profiles._years_before(TODAY, profiles.CHILD_BENEFIT_MAX_CHILD_AGE) < child <= TODAY, c["case_id"]
        if "foster_since" in truth:
            fostered += 1
            assert child < profiles._parse_date(truth["foster_since"]) <= TODAY, c["case_id"]
    assert len(cases) > 150 and fostered > 5
    assert profiles._years_before(date(2028, 2, 29), 18) == date(2010, 2, 28)


def test_rental_profiles_cover_exactly_the_employment_options():
    field = next(f for f in load_form("rental_application")["fields"] if f["name"] == "employment_status")
    assert set(profiles.RENTAL_INCOME_AND_BIRTH_YEARS) == set(field["options"])


def test_any_20_consecutive_seeds_hold_every_pet_type():
    for start in range(0, 200, 7):
        pets = [profiles._pet(seed) for seed in range(start, start + 20)]
        assert {kind for has, kind in pets if has} == set(profiles.PET_CYCLE), start


@pytest.mark.parametrize("slice_", list(profiles.SLICES))
def test_training_refuses_a_held_out_form(slice_):
    unseen = profiles.build_split(slice_)[0]
    with pytest.raises(ValueError, match="held-out form"):
        profiles.build_case(load_form(unseen["form_type"]), "train", 0, "de", "precise", "none")
    with pytest.raises(ValueError, match="held-out form"):
        sft_data.run_conversation(unseen, teacher=None, citizen=None)


def test_every_case_is_valid_and_sized(splits):
    for split, cases in splits.items():
        forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
        assert all(validate_case(c, forms) == [] for c in cases), split
    assert [len(splits[s]) for s in ("dev", "test", "fresh", "train")] == [100, 150, 100, 300]
    assert len({c["seed"] for cases in splits.values() for c in cases}) == 650


def test_languages_balanced_and_elderly_only_in_eval(splits):
    for split, cases in splits.items():
        counts = collections.Counter(c["user_lang"] for c in cases)
        assert set(counts) == set(LANGS) and min(counts.values()) >= len(cases) // 3 - 2, (split, counts)
    assert not any(c["persona"] == "elderly" for c in splits["train"])
    assert any(c["persona"] == "elderly" for c in splits["dev"])


def test_form_roles_per_split(splits):
    seen = {"address_registration", "tax_id_request", "health_insurance", "bank_account"}
    assert {c["form_type"] for c in splits["dev"]} == seen
    assert {c["form_type"] for c in splits["train"]} == seen
    assert {c["form_type"] for c in splits["test"]} == seen | {"child_benefit", "broadcast_fee"}
    assert len({c["form_type"] for c in splits["fresh"]}) == 7


def test_pools_disjoint_and_every_split_served(splits):
    for pool, assignment in profiles.SPLIT_OF.items():
        assert set(assignment.values()) == set(profiles.SEED_BASES), pool
    assert dedup.exact_overlaps(splits) == {}


def test_train_draws_are_index_stable(splits):
    truths = json.dumps([c["truth"] for c in splits["train"]], ensure_ascii=False, sort_keys=True)
    assert hashlib.sha256(truths.encode()).hexdigest() == TRAIN_300_TRUTHS_SHA256


def test_birth_cities_and_insurers_are_held_out_of_train(splits):
    countries, insurers = phrasing.COUNTRIES, profiles.MISC
    for split, cases in splits.items():
        for c in cases:
            truth = c["truth"]
            entry = countries[truth["birth_country"]] if "birth_city" in truth else None
            own = entry and entry["cities" if split == "train" else "held_out_cities"]
            assert entry is None or truth["birth_city"] in own, (c["case_id"], truth["birth_city"])
            pool = insurers["insurers" if split == "train" else "held_out_insurers"]
            assert truth.get("previous_insurer", pool[0]) in pool, c["case_id"]
    seen = collections.defaultdict(set)
    for split, cases in splits.items():
        for c in cases:
            for name in ("birth_city", "previous_insurer"):
                if name in c["truth"]:
                    seen[c["truth"][name]].add(split)
    assert all(len(s) == 1 for s in seen.values())


@pytest.mark.parametrize("split", ["train", "dev", "test", "fresh"])
def test_every_birth_country_has_a_city_in_every_split(split):
    for country in phrasing.COUNTRIES:
        assert profiles.in_split(profiles.BIRTH_CITIES[country], "birth_city", split)
    assert profiles.in_split(profiles.INSURERS, "insurer", split)


def test_same_seed_same_case_and_fresh_seed_changes_cases():
    form = load_form("address_registration")
    assert profiles.build_case(form, "dev", 7, "pt", "vague", "none") == profiles.build_case(
        form, "dev", 7, "pt", "vague", "none"
    )
    first = profiles.build_split("fresh", 5, fresh_seed=0)
    other = profiles.build_split("fresh", 5, fresh_seed=1)
    assert [c["truth"] for c in first] != [c["truth"] for c in other]


def test_traps_vague_first_and_conditions(splits):
    cases = splits["train"]
    assert all(set(c["traps"]) <= set(profiles.TRAP_FIELDS) & set(c["truth"]) for c in cases)
    for c in cases:
        if c["persona"] == "vague":
            assert set(c["vague"]) - set(c["vague_first"]) <= set(), c["case_id"]
    abroad = [c for c in cases if c["form_type"] == "address_registration"]
    assert {c["truth"]["moved_from_abroad"] for c in abroad} == {True, False}
    assert all(("previous_country" in c["truth"]) == c["truth"]["moved_from_abroad"] for c in abroad)
    yearless = [c for c in cases if any(c["vague"][n].count(" ") <= 2 and n in c["vague_first"] for n in c["vague"])]
    assert 0.1 < len(yearless) / len(cases) < 0.5


def test_iban_check_digits_are_valid(splits):
    ibans = [c["truth"]["iban"] for cases in splits.values() for c in cases if "iban" in c["truth"]]
    assert ibans
    for iban in ibans:
        digits = iban[4:] + "1314" + iban[2:4]
        assert len(iban) == 22 and int(digits) % 97 == 1


def _trained_cases(seeds):
    roles = load_roles()
    for form_type in roles["seen"] + roles["train_only"]:
        form = load_form(form_type)
        yield from (profiles.build_case(form, "train", seed, "de", "precise", "none") for seed in range(seeds))


def test_case_dates_sit_on_the_right_side_of_the_prompts_today():
    """Events the person reports have happened by `TODAY`; starts they apply for lie after it (a hotel arrival may be
    today). Held-out forms are checked on their committed cases."""
    committed = [json.loads(line) for split in CASE_FILE_SHA256 for line in (DATA_DIR / f"{split}.jsonl").open()]
    forms = {}
    checked = collections.Counter()
    for case in [*committed, *_trained_cases(40)]:
        form = forms.setdefault(case["form_type"], load_form(case["form_type"]))
        for field in form["fields"]:
            name, value = field["name"], case["truth"].get(field["name"])
            if field["type"] != "date" or value is None:
                continue
            day = date(*reversed([int(p) for p in value.split(".")]))
            if name in DATES_AFTER_TODAY:
                assert day > TODAY, (case["case_id"], name, value)
            elif name == "arrival_date":
                assert day >= TODAY, (case["case_id"], name, value)
            else:
                assert day <= TODAY, (case["case_id"], name, value)
            checked[name] += 1
    assert set(DATES_AFTER_TODAY) <= set(checked) and {"move_in_date", "registration_date"} <= set(checked)


@pytest.mark.parametrize(
    "lang, full, no_year, month_year",
    [
        ("pt", "7 de maio de 1947", "7 de maio", "em maio de 47"),
        ("en", "May 7, 1947", "May 7", "May '47"),
        ("de", "7. Mai 1947", "7. Mai", "im Mai 47"),
    ],
)
def test_date_phrasing(lang, full, no_year, month_year):
    assert phrasing.say_date("07.05.1947", lang) == full
    assert phrasing.say_date_without_year("07.05.1947", lang) == no_year
    assert phrasing.say_month_year("07.05.1947", lang) == month_year


def test_value_phrasing():
    form = load_form("bank_account")
    by_name = {f["name"]: f for f in form["fields"]}
    assert phrasing.known_as(by_name["monthly_net_income"], "2400", "en") == "2,400"
    assert phrasing.known_as(by_name["monthly_net_income"], "2400", "pt") == "2.400"
    assert phrasing.known_as(by_name["monthly_net_income"], "900", "de") is None
    assert phrasing.known_as(by_name["phone"], "+49 151 23456789", "en") == "0151 23456789"
    assert phrasing.known_as(by_name["birth_country"], "Brasilien", "pt") == "Brasil"
    assert phrasing.known_as(by_name["birth_country"], "Portugal", "en") is None
    assert phrasing.known_as(by_name["nationalities"], ["Brasilien", "Portugal"], "de") == "Brasilien und Portugal"
    assert phrasing.known_as(by_name["tax_id"], "12345678901", "de") == "12 345 678 901"
    iban = next(f for f in load_form("child_benefit")["fields"] if f["name"] == "iban")
    assert phrasing.known_as(iban, "DE89370400440532013000", "en") == "DE89 3704 0044 0532 0130 00"
    assert phrasing.known_as(by_name["family_name"], "Ferreira da Silva", "pt") is None
    assert phrasing.vague(by_name["monthly_net_income"], "2450", "en") == "about 2,500"
    occupants = next(f for f in load_form("rental_application")["fields"] if f["name"] == "occupants")
    assert phrasing.vague(occupants, "2", "en") is None


def test_scoring_accepts_other_spellings(splits):
    case = next(c for c in splits["train"] if c["truth"].get("birth_country") == "Vereinigte Staaten")
    form = load_form(case["form_type"])
    values = dict(case["truth"], birth_country="USA")
    assert score_fields(form, case, values, set(case["truth"]))["fully_correct"]
    no_accept = copy.deepcopy(case)
    no_accept["accept"] = {}
    assert score_fields(form, no_accept, values, set(case["truth"]))["fields"]["birth_country"]["verdict"] == "wrong"


@pytest.mark.parametrize(
    "truth, written",
    [(["Kap Verde"], ["Cabo Verde"]), (["Kap Verde", "Kanada"], ["Kanada", "Cabo Verde"]), (["Türkei"], ["Türkiye"])],
)
def test_scoring_accepts_other_spellings_inside_a_country_list(splits, truth, written):
    case = next(
        c
        for cases in splits.values()
        for c in cases
        if c["truth"].get("nationalities") == truth and c["form_type"] == "address_registration"
    )
    form = load_form(case["form_type"])
    values = dict(case["truth"], nationalities=written)
    assert score_fields(form, case, values, set(case["truth"]))["fields"]["nationalities"]["verdict"] == "correct"
    wrong = dict(case["truth"], nationalities=[*written, "Japan"])
    assert score_fields(form, case, wrong, set(case["truth"]))["fields"]["nationalities"]["verdict"] == "wrong"


def test_dedup_flags_planted_leaks(splits):
    leaked = copy.deepcopy(splits["dev"][0])
    leaked["split"] = "train"
    rows = {"dev": splits["dev"][:5], "train": [leaked, *splits["train"][:5]]}
    assert dedup.exact_overlaps(rows)
    pairs, closest = dedup.near_duplicates(rows, dedup.variable_spans)
    assert any(p[1] == p[3] == leaked["case_id"] for p in pairs) and closest["dev-train"] == 1.0
