"""Hidden profiles: one person per case, drawn from split-disjoint pools with a seed
from the split's own range. `python -m gen.profiles --split dev --out eval/data/dev.jsonl`."""

import argparse
import hashlib
import itertools
import json
import random
import string
import sys
import unicodedata
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import yaml

from eval.forms import LANGS, load_form, load_roles, resolve_applicable
from gen.phrasing import COUNTRIES, POOLS_DIR, known_as, say_date_without_year, vague
from gen.prompt import TODAY

SEED_BASES = {"train": 0, "dev": 1_000_000, "test": 2_000_000, "fresh": 10_000_000}
FRESH_SEED_STRIDE = 100_000
DEFAULT_FRESH_SEED = 0
# Pool values, ordered by a hash, go to the splits in this cycle (12 train, 2 dev, 2 test, 4 fresh per 20), so every
# split gets a share of even a short list.
SPLIT_CYCLE = (
    "dev",
    "test",
    "fresh",
    "train",
    "train",
    "train",
    "fresh",
    "train",
    "train",
    "train",
    "dev",
    "test",
    "fresh",
    "train",
    "train",
    "train",
    "fresh",
    "train",
    "train",
    "train",
)
# Birth cities and insurers keep train's original lists, so its draws stay index-stable; their held-out values go
# to the other splits in this cycle.
HELD_OUT_CYCLE = ("dev", "test", "fresh")
TRAIN_PERSONAS = ("precise", "rambling", "vague", "terse", "typo", "non_native")
EVAL_PERSONAS = (*TRAIN_PERSONAS, "elderly")
OPENING_LEVELS = (("none", 0.35), ("some", 0.35), ("most", 0.30))
TRAP_FIELDS = ("sex", "nationalities", "birth_city", "birth_country", "marital_status")
YEARLESS_SHARE = 0.25
ORIGINS = {
    "pt": (("Brasilien", 6), ("Portugal", 2), ("Angola", 1), ("Mosambik", 1), ("Kap Verde", 1)),
    "en": (
        ("Vereinigte Staaten", 2),
        ("Vereinigtes Königreich", 2),
        ("Irland", 1),
        ("Indien", 2),
        ("Nigeria", 2),
        ("Ghana", 1),
        ("Kanada", 1),
        ("Australien", 1),
        ("Südafrika", 1),
        ("Philippinen", 1),
    ),
    "de": (
        ("Türkei", 2),
        ("Polen", 2),
        ("Syrien", 2),
        ("Rumänien", 1),
        ("Ukraine", 1),
        ("Kroatien", 1),
        ("Serbien", 1),
        ("Österreich", 1),
        ("Schweiz", 1),
        ("Deutschland", 1),
    ),
}
SPLIT_SIZES = {"dev": {"seen": 100}, "test": {"seen": 60, "heldout_test": 90}}
# Eval files beyond a split's own: drawn from that split's pools, seeded after its own cases and the slices of that
# split listed before them (append a slice, never insert one, or the earlier slices' seeds move). `dev_unseen` and
# `dev_unseen2` each hold a form no split trains on, so dev can tell generalization from memorized forms.
SLICES = {"dev_unseen": ("dev", {"heldout_dev": 50}), "dev_unseen2": ("dev", {"heldout_dev2": 50})}
FRESH_DEFAULT_SIZE = 100
# Share of `fresh` on seen forms; the rest is spread over its held-out forms (36 + 64 of the default 100).
FRESH_SEEN_SHARE = 0.36
# Splits whose slots are balanced within each form (language, persona, opening level), not only over the group.
PER_FORM_PLANNED_SPLITS = ("test", "fresh")
# Train cases from this index on also draw the `train_only` forms; earlier ones keep the seen-only cycle, so the
# stored batches (train/run_all.sh, up to index 24555) still map to their cases.
TRAIN_ONLY_FROM = 30_000
# The rental application's net income in euros a month and birth years, (lowest, highest), per employment status.
RENTAL_INCOME_AND_BIRTH_YEARS = {
    "angestellt": ((1800, 5500), (1960, 2004)),
    "selbständig": ((1200, 6000), (1960, 2000)),
    "studierend": ((450, 1200), (1996, 2007)),
    "arbeitssuchend": ((450, 1100), (1965, 2004)),
}
PET_OWNERS_PER_10_SEEDS = 3
PET_CYCLE = ("katze", "hund", "katze", "hund", "kleintier", "sonstiges")
# The daycare registration's child birth dates, (earliest, latest), and its desired start: the first of a month of
# DAYCARE_START_YEAR, months (first, last).
DAYCARE_CHILD_BIRTH_DATES = (date(2021, 9, 1), date(2026, 3, 31))
DAYCARE_START_YEAR, DAYCARE_START_MONTHS = 2027, (1, 9)
# The child benefit's parent age at the child's birth in whole years (youngest, oldest), the child's age it stays
# under on `TODAY`, and the child's latest birth date.
CHILD_BENEFIT_PARENT_AGES = (18, 50)
CHILD_BENEFIT_MAX_CHILD_AGE = 18
CHILD_BENEFIT_LATEST_BIRTH = date(2026, 10, 31)


def _load_pool(name):
    with open(POOLS_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


NAMES, PLACES, MISC = _load_pool("names"), _load_pool("places"), _load_pool("misc")
TRAIN_FORMS = _load_pool("train_forms")


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _assign(values):
    ordered = sorted(set(values), key=_hash)
    return {v: SPLIT_CYCLE[i % len(SPLIT_CYCLE)] for i, v in enumerate(ordered)}


def _assign_held_out(train_values, held_out):
    ordered = sorted(held_out, key=_hash)
    return dict.fromkeys(train_values, "train") | {
        v: HELD_OUT_CYCLE[i % len(HELD_OUT_CYCLE)] for i, v in enumerate(ordered)
    }


def _all_given(lang=None):
    langs = [lang] if lang else list(NAMES["given"])
    return [n for la in langs for names in NAMES["given"][la].values() for n in names]


BIRTH_CITIES = {c: entry["cities"] + entry["held_out_cities"] for c, entry in COUNTRIES.items()}
INSURERS = MISC["insurers"] + MISC["held_out_insurers"]
STREETS = sorted({stem + suffix for stem in PLACES["street_stems"] for suffix in PLACES["street_suffixes"]})
# One assignment per pool, over all its lists, so a value in two lists (a name in pt and de) has one split.
SPLIT_OF = {
    "given": _assign(_all_given()),
    "family": _assign(n for names in NAMES["family"].values() for n in names),
    "german_city": _assign(PLACES["german_cities"]),
    "street": _assign(STREETS),
    "employer": _assign(MISC["employers"]),
    "university": _assign(MISC["universities"]),
    # Per country, so every split has a city of each birth country.
    "birth_city": {
        city: split
        for entry in COUNTRIES.values()
        for city, split in _assign_held_out(entry["cities"], entry["held_out_cities"]).items()
    },
    "insurer": _assign_held_out(MISC["insurers"], MISC["held_out_insurers"]),
    "landlord": _assign(MISC["landlords"]),
    **{name: _assign(values) for name, values in TRAIN_FORMS["pools"].items()},
}


def in_split(values, pool, split):
    """The values of `values` that pool `pool` assigns to `split`; raises when there are none."""
    chosen = [v for v in values if SPLIT_OF[pool][v] == split]
    if not chosen:
        raise ValueError(f"pool {pool!r} has no value for split {split!r} among {values[:3]}...")
    return chosen


def _weighted(rng, pairs):
    return rng.choices([v for v, _ in pairs], weights=[w for _, w in pairs])[0]


def _date(rng, start, end):
    day = start + timedelta(days=rng.randrange((end - start).days + 1))
    return day.strftime("%d.%m.%Y")


def _parse_date(value):
    return date(*reversed([int(p) for p in value.split(".")]))


def _after(rng, value, max_days):
    start = _parse_date(value) + timedelta(days=1)
    return _date(rng, start, start + timedelta(days=max_days))


def _digits(rng, n, first_nonzero=True):
    head = str(rng.randrange(1, 10)) if first_nonzero else str(rng.randrange(10))
    return head + "".join(str(rng.randrange(10)) for _ in range(n - 1))


def _iban(rng):
    """A German IBAN with valid ISO 13616 check digits."""
    bban = _digits(rng, 18)
    check = 98 - int(bban + "131400") % 97
    return f"DE{check:02d}{bban}"


def _ascii(text):
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(c for c in folded.lower() if c.isalnum() or c == " ").split()


class Person:
    """The facts of one person, drawn once; each form takes the fields it needs."""

    def __init__(self, rng, split, user_lang):
        self.rng, self.split, self.lang = rng, split, user_lang
        self.origin = _weighted(rng, ORIGINS[user_lang])
        name_sex = rng.choices(["f", "m", "x"], weights=[45, 45, 10])[0]
        given = NAMES["given"][user_lang]
        if not any(SPLIT_OF["given"][n] == split for n in given[name_sex]):
            name_sex = rng.choice(["f", "m"])
        self.given = rng.choice(in_split(given[name_sex], "given", split))
        self.family = rng.choice(in_split(NAMES["family"][user_lang], "family", split))
        typical = {"f": "weiblich", "m": "männlich"}.get(name_sex)
        override = rng.random() < 0.08
        self.sex = (
            typical if typical and not override else rng.choice(["männlich", "weiblich", "divers", "ohne_angabe"])
        )
        others = [c for c in COUNTRIES if c not in (self.origin, "Deutschland")]
        self.birth_country = self.origin if rng.random() < 0.8 else rng.choice(others)
        self.birth_city = rng.choice(in_split(BIRTH_CITIES[self.birth_country], "birth_city", split))
        second = [rng.choice(others)] if rng.random() < 0.12 else []
        self.nationalities = [self.origin, *second] if self.origin != "Deutschland" else ["Deutschland"]
        self.city = rng.choice(in_split(sorted(PLACES["german_cities"]), "german_city", split))
        self.postcode = PLACES["german_cities"][self.city] + _digits(rng, 3, first_nonzero=False)
        self.street = rng.choice(in_split(STREETS, "street", split))
        self.house_number = str(rng.randrange(1, 151)) + (rng.choice("abc") if rng.random() < 0.15 else "")
        self.birth_date = _date(rng, date(1950, 1, 1), date(2005, 12, 31))
        self.move_in_date = _date(rng, date(2026, 8, 1), date(2026, 11, 20))
        user = ".".join(_ascii(self.given)[:1] + _ascii(self.family)[-1:])
        self.email = f"{user}{rng.randrange(10, 100)}@{rng.choice(MISC['email_domains'])}"
        self.phone = f"+49 15{rng.randrange(10)} {_digits(rng, 8)}"


def _employment(rng, split):
    status = _weighted(rng, (("angestellt", 5), ("selbständig", 2), ("studierend", 2), ("arbeitssuchend", 1)))
    return {
        "employment_status": status,
        "employer_name": rng.choice(in_split(MISC["employers"], "employer", split)),
        "employment_start": _date(rng, date(2025, 1, 1), date(2026, 12, 1)),
        "monthly_income": str(rng.randrange(1200, 6001, 50)),
        "university": rng.choice(in_split(MISC["universities"], "university", split)),
    }


def _draw_values(person, rng):
    """Every field any form may ask, for one person; a form keeps the names it has."""
    split = person.split
    us = person.origin == "Vereinigte Staaten"
    values = {
        "family_name": person.family,
        "given_names": person.given,
        "birth_date": person.birth_date,
        "birth_city": person.birth_city,
        "birth_country": person.birth_country,
        "sex": person.sex,
        "marital_status": _weighted(
            rng,
            (
                ("ledig", 5),
                ("verheiratet", 4),
                ("geschieden", 1),
                ("verwitwet", 0.3),
                ("eingetragene_lebenspartnerschaft", 0.5),
            ),
        ),
        "nationalities": person.nationalities,
        "street": person.street,
        "house_number": person.house_number,
        "postcode": person.postcode,
        "city": person.city,
        "move_in_date": person.move_in_date,
        "dwelling_type": _weighted(rng, (("alleinige_wohnung", 6), ("hauptwohnung", 3), ("nebenwohnung", 1))),
        "moved_from_abroad": rng.random() < 0.5,
        "previous_country": person.origin if person.origin != "Deutschland" else "Österreich",
        "previous_city": rng.choice(in_split(sorted(PLACES["german_cities"]), "german_city", split)),
        "birth_name_differs": rng.random() < 0.25,
        "birth_name": rng.choice(in_split(NAMES["family"][person.lang], "family", split)),
        "registration_date": _after(rng, person.move_in_date, 20),
        "delivery": rng.choice(["post", "email"]),
        "email": person.email,
        "phone": person.phone,
        "previously_insured_in_germany": rng.random() < 0.5,
        "previous_insurer": rng.choice(in_split(INSURERS, "insurer", split)),
        "monthly_net_income": str(rng.randrange(900, 7001, 50)),
        "has_tax_id": rng.random() < 0.7,
        "tax_id": _digits(rng, 11),
        "us_tax_liable": rng.random() < (0.8 if us else 0.05),
        "us_tin": f"{_digits(rng, 3)}-{_digits(rng, 2)}-{_digits(rng, 4)}",
        "iban": _iban(rng),
        "child_given_names": rng.choice(in_split(_all_given(person.lang), "given", split)),
        "child_birth_date": _date(rng, date(2010, 1, 1), date(2026, 10, 31)),
        "child_relationship": _weighted(
            rng, (("leibliches_kind", 8), ("adoptivkind", 1), ("pflegekind", 1), ("stiefkind", 1))
        ),
        "start_date": person.move_in_date,
        "payment_method": _weighted(rng, (("lastschrift", 6), ("überweisung", 4))),
        "account_holder": f"{person.given} {person.family}"
        if rng.random() < 0.7
        else f"{rng.choice(in_split(_all_given(person.lang), 'given', split))} {person.family}",
        "meter_number": f"1{''.join(rng.choice('ABCDEFGHKLMNPRSTXYZ') for _ in range(3))}{_digits(rng, 10)}",
        "move_in": rng.random() < 0.7,
        "meter_reading": str(rng.randrange(1000, 100000)),
        "annual_consumption": str(rng.randrange(1200, 4501, 50)),
        **_employment(rng, split),
    }
    values["foster_since"] = _after(rng, values["child_birth_date"], 3 * 365)
    return values


def _country_spellings(country):
    return [country, *COUNTRIES[country].get("accept", [])]


def _pet(seed):
    """(has pets, pet type): owners are the first seeds of every ten and take PET_CYCLE in turn, so any 20
    consecutive seeds hold every pet type."""
    tens, digit = divmod(seed, 10)
    owner_rank = tens * PET_OWNERS_PER_10_SEEDS + digit
    return digit < PET_OWNERS_PER_10_SEEDS, PET_CYCLE[owner_rank % len(PET_CYCLE)]


def _landlord(rng, split):
    """A housing company, a property manager or a private person, from the split's pools."""
    family = rng.choice(in_split([n for names in NAMES["family"].values() for n in names], "family", split))
    kind = _weighted(rng, (("company", 5), ("manager", 2), ("private", 3)))
    if kind == "company":
        return rng.choice(in_split(MISC["landlords"], "landlord", split))
    if kind == "manager":
        return f"Hausverwaltung {family}"
    return f"{rng.choice(in_split(_all_given(), 'given', split))} {family}"


def _rental_values(values, person, seed):
    """The rental application's own fields, plus a birth date and income that fit the employment status."""
    rng = random.Random(f"rental_application-{seed}")
    (low, high), (first, last) = RENTAL_INCOME_AND_BIRTH_YEARS[values["employment_status"]]
    has_pets, pet_type = _pet(seed)
    return {
        "birth_date": _date(rng, date(first, 1, 1), date(last, 12, 31)),
        "monthly_net_income": str(rng.randrange(low, high + 1, 50)),
        "occupants": str(_weighted(rng, ((1, 4), (2, 4), (3, 2), (4, 1), (5, 0.5)))),
        "has_pets": has_pets,
        "pet_type": pet_type,
        "smoker": rng.random() < 0.2,
        "currently_renting": rng.random() < 0.75,
        "current_landlord": _landlord(rng, person.split),
    }


def _daycare_values(values, person, seed):
    """The daycare registration's own fields: a child under school age, a start on the first of a month, the
    parent's employer, and the child's and a sibling's given names, other than the parent's and each other's. The
    child's name cycles with the seed through the split's names of every language, so consecutive seeds name
    different children and a parent rarely meets the same child name twice."""
    rng = random.Random(f"daycare_registration-{seed}")
    names = [n for n in sorted(set(in_split(_all_given(), "given", person.split))) if n != person.given]
    child = names[seed % len(names)]
    sibling = names[(seed + 1 + rng.randrange(len(names) - 1)) % len(names)]
    start = date(DAYCARE_START_YEAR, rng.randint(*DAYCARE_START_MONTHS), 1)
    return {
        "child_given_names": child,
        "child_birth_date": _date(rng, *DAYCARE_CHILD_BIRTH_DATES),
        "care_start_date": start.strftime("%d.%m.%Y"),
        "care_scope": _weighted(rng, (("halbtags", 2), ("teilzeit", 3), ("ganztags", 5))),
        "diet": _weighted(rng, (("keine_besonderheiten", 6), ("vegetarisch", 2), ("ohne_schweinefleisch", 2))),
        "measles_protection": rng.random() < 0.85,
        "sibling_in_kita": rng.random() < 0.3,
        "sibling_given_names": sibling,
        "parent_employed": rng.random() < 0.75,
        "parent_employer": values["employer_name"],
    }


def _broadcast_fee_values(values, person, seed):
    """Whether the flat is a secondary residence, and the people in its household (the person included)."""
    rng = random.Random(f"broadcast_fee-{seed}")
    return {
        "secondary_residence": rng.random() < 0.15,
        "household_members": str(_weighted(rng, ((1, 4), (2, 4), (3, 2), (4, 1.5), (5, 0.5)))),
    }


def _years_before(day, years):
    """The same calendar day `years` earlier; 29 February becomes the 28th in a common year."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def _child_benefit_values(values, person, seed):
    """Whether the child lives in the household, how many other children do, and dates that fit together: a child
    under CHILD_BENEFIT_MAX_CHILD_AGE on `TODAY`, born by the latest of CHILD_BENEFIT_LATEST_BIRTH, to a parent aged
    within CHILD_BENEFIT_PARENT_AGES at the birth, and a foster placement between the birth and `TODAY`."""
    rng = random.Random(f"child_benefit-{seed}")
    drawn = {
        "child_lives_in_household": rng.random() < 0.85,
        "other_children": str(_weighted(rng, ((0, 4), (1, 4), (2, 2), (3, 0.7), (4, 0.3)))),
    }
    earliest = _years_before(TODAY, CHILD_BENEFIT_MAX_CHILD_AGE) + timedelta(days=1)
    child = _parse_date(_date(rng, earliest, CHILD_BENEFIT_LATEST_BIRTH))
    youngest, oldest = CHILD_BENEFIT_PARENT_AGES
    drawn["birth_date"] = _date(rng, _years_before(child, oldest), _years_before(child, youngest))
    drawn["child_birth_date"] = child.strftime("%d.%m.%Y")
    drawn["foster_since"] = _date(rng, child + timedelta(days=1), TODAY)
    return drawn


def _pattern(rng, pattern):
    """`pattern` with each # a random digit and each @ a random capital letter."""
    return "".join(
        str(rng.randrange(10)) if c == "#" else rng.choice(string.ascii_uppercase) if c == "@" else c for c in pattern
    )


def _spec_value(rng, spec, values, person):
    """One field's value from its draw in `TRAIN_FORMS["draws"]` (the kinds are listed in that file)."""
    if "weights" in spec:
        years = spec.get("birth_years", {})
        born = _parse_date(values["birth_date"]).year if years else None
        fitting = [(v, w) for v, w in spec["weights"].items() if v not in years or years[v][0] <= born <= years[v][1]]
        return str(_weighted(rng, fitting))
    if "share_true" in spec:
        return rng.random() < spec["share_true"]
    if "range" in spec:
        low, high, *step = spec["range"]
        return str(rng.randrange(low, high + 1, *step))
    if "dates" in spec:
        return _date(rng, *spec["dates"])
    if "date_ranges" in spec:
        first, last = _weighted(rng, [((first, last), weight) for first, last, weight in spec["date_ranges"]])
        return _date(rng, first, last)
    if "until" in spec:
        start = _parse_date(values[spec["after"]]) + timedelta(days=spec["min_days"])
        return _date(rng, start, spec["until"])
    if "after" in spec:
        return _after(rng, values[spec["after"]], spec["max_days"])
    if "pool" in spec:
        chosen = in_split(sorted(SPLIT_OF[spec["pool"]]), spec["pool"], person.split)
        return rng.sample(chosen, rng.randint(*spec["count"])) if "count" in spec else rng.choice(chosen)
    if "pattern" in spec:
        return _pattern(rng, spec["pattern"])
    if "templates" in spec:
        handle = "-".join(_ascii(person.given)[:1] + _ascii(person.family))
        return rng.choice(spec["templates"]).format(handle=handle)
    if "origin_share" in spec:
        return person.origin if rng.random() < spec["origin_share"] else "Deutschland"
    other = Person(rng, person.split, person.lang)
    if spec.get("other_person"):
        return f"{other.given} {other.family}"
    if spec.get("other_address"):
        return f"{other.street} {other.house_number}, {other.postcode} {other.city}"
    raise ValueError(f"unknown draw {spec!r} in gen/pools/train_forms.yaml")


def _train_only_values(values, person, seed, form_type):
    """A train-only form's own fields, in file order, from the form's own stream."""
    rng = random.Random(f"{form_type}-{seed}")
    drawn = {}
    for name, spec in TRAIN_FORMS["draws"][form_type].items():
        drawn[name] = _spec_value(rng, spec, values | drawn, person)
    return drawn


# Forms that draw some fields themselves, from their own stream, so the shared draws and every other form's cases
# stay as they are.
FORM_DRAWS = {
    "rental_application": _rental_values,
    "broadcast_fee": _broadcast_fee_values,
    "child_benefit": _child_benefit_values,
    "daycare_registration": _daycare_values,
    **{form_type: partial(_train_only_values, form_type=form_type) for form_type in TRAIN_FORMS["draws"]},
}


def _accepted(field, value):
    """Other spellings scoring accepts for a value (a country's other German names, a phone without spaces). A
    list of countries takes every mix of its members' spellings, so ["Cabo Verde"] scores as ["Kap Verde"]."""
    if field.get("format", "").startswith("Staatsname"):
        if field["type"] == "list":
            return [list(mix) for mix in itertools.product(*map(_country_spellings, value)) if list(mix) != value]
        return COUNTRIES[value].get("accept", [])
    if field["type"] == "phone":
        return [value.replace(" ", "")]
    return []


def reject_untrained_form(form_type):
    """Raises unless `form_type` is a `seen` or `train_only` form: a held-out form never reaches training data."""
    roles = load_roles()
    if form_type not in roles["seen"] + roles["train_only"]:
        raise ValueError(
            f"{form_type!r} is a held-out form (forms/roles.yaml); training data takes only seen and train_only forms"
        )


def build_case(form, split, seed, user_lang, persona, opening_level):
    if split == "train":
        reject_untrained_form(form["form_type"])
    rng = random.Random(seed)
    person = Person(rng, split, user_lang)
    values = _draw_values(person, rng)
    if form["form_type"] in FORM_DRAWS:
        values |= FORM_DRAWS[form["form_type"]](values, person, seed)
    missing = [f["name"] for f in form["fields"] if f["name"] not in values]
    if missing:
        raise ValueError(f"no value generator for fields {missing} of {form['form_type']}; pass --cases instead")
    applicable = resolve_applicable(form, values)
    by_name = {f["name"]: f for f in form["fields"]}
    truth = {n: values[n] for n in applicable}
    said = {n: known_as(by_name[n], v, user_lang, rng.randrange(2)) for n, v in truth.items()}
    vagues = {n: vague(by_name[n], v, user_lang) for n, v in truth.items()}
    vague_first = [n for n, v in vagues.items() if v] if persona == "vague" else []
    dates = [n for n in applicable if by_name[n]["type"] == "date"]
    if dates and rng.random() < YEARLESS_SHARE:
        n = rng.choice(dates)
        vagues[n] = say_date_without_year(truth[n], user_lang)
        vague_first = sorted({*vague_first, n})
    accept = {n: a for n in applicable if (a := _accepted(by_name[n], truth[n]))}
    return {
        "case_id": f"{split}-{form['form_type']}-{seed}",
        "split": split,
        "seed": seed,
        "form_type": form["form_type"],
        "form_lang": "de",
        "user_lang": user_lang,
        "persona": persona,
        "opening_level": opening_level,
        "truth": truth,
        "known_as": {n: v for n, v in said.items() if v},
        "vague": {n: v for n, v in vagues.items() if v},
        "vague_first": vague_first,
        "accept": accept,
        "traps": [n for n in TRAP_FIELDS if n in truth],
        "applicable": applicable,
    }


def _plan_slots(form_types, n, personas, rng):
    """User language and form type balanced over `n` cases (each form gets every language), personas balanced
    independently, opening level drawn; then shuffled."""
    persona_order = [personas[i % len(personas)] for i in range(n)]
    rng.shuffle(persona_order)
    slots = [
        (
            form_types[(i // len(LANGS)) % len(form_types)],
            LANGS[i % len(LANGS)],
            persona_order[i],
            _weighted(rng, OPENING_LEVELS),
        )
        for i in range(n)
    ]
    rng.shuffle(slots)
    return slots


def _quota(pairs, n):
    """`n` values split by the weights of (value, weight) `pairs`, largest remainders rounded up."""
    total = sum(w for _, w in pairs)
    exact = [(v, n * w / total) for v, w in pairs]
    counts = {v: int(x) for v, x in exact}
    for v, _ in sorted(exact, key=lambda p: int(p[1]) - p[1])[: n - sum(counts.values())]:
        counts[v] += 1
    return [v for v, c in counts.items() for _ in range(c)]


def _plan_form_slots(form_types, n, personas, rng):
    """`n` cases spread evenly over `form_types`; within each form user language and persona cycle (jointly, so
    every block of languages x personas is balanced) and opening levels take their weighted quota; then
    shuffled."""
    slots, start = [], 0
    for k, form_type in enumerate(form_types):
        size = n // len(form_types) + (k < n % len(form_types))
        openings = _quota(OPENING_LEVELS, size)
        rng.shuffle(openings)
        slots += [
            (form_type, LANGS[j % len(LANGS)], personas[j % len(personas)], openings[j - start])
            for j in range(start, start + size)
        ]
        start += size
    rng.shuffle(slots)
    return slots


def _train_case(form_types, index):
    """Train case `index`, the same whatever the number of cases drawn, so data can grow in batches: form,
    language and persona cycle, so every block of forms x languages x personas is balanced."""
    form_type = form_types[index % len(form_types)]
    lang = LANGS[(index // len(form_types)) % len(LANGS)]
    persona = TRAIN_PERSONAS[(index // (len(form_types) * len(LANGS))) % len(TRAIN_PERSONAS)]
    seed = SEED_BASES["train"] + index
    opening = _weighted(random.Random(seed ^ 0x5EED), OPENING_LEVELS)
    return build_case(load_form(form_type), "train", seed, lang, persona, opening)


def build_split(split, n=None, fresh_seed=DEFAULT_FRESH_SEED):
    """The cases of a split or slice. `dev`, `test` and the slices have fixed sizes; `train` and `fresh` take
    `n`."""
    roles = load_roles()
    offset = 0
    if split in SLICES:
        earlier = list(SLICES)[: list(SLICES).index(split)]
        split, sizes = SLICES[split]
        offset = sum(SPLIT_SIZES[split].values())
        offset += sum(size for s in earlier if SLICES[s][0] == split for size in SLICES[s][1].values())
        groups = [(roles[role], size) for role, size in sizes.items()]
    elif split in SPLIT_SIZES:
        groups = [(roles[role], size) for role, size in SPLIT_SIZES[split].items()]
    elif split == "fresh":
        n = n or FRESH_DEFAULT_SIZE
        seen = round(n * FRESH_SEEN_SHARE)
        groups = [(roles["seen"], seen), (roles["heldout_test"] + roles["heldout_fresh"], n - seen)]
    elif split == "train":
        if not n:
            raise ValueError("--n is required for the train split")
        trained = roles["seen"] + roles["train_only"]
        return [_train_case(roles["seen"] if i < TRAIN_ONLY_FROM else trained, i) for i in range(n)]
    else:
        raise ValueError(f"unknown split {split!r}")
    base = SEED_BASES[split] + (fresh_seed * FRESH_SEED_STRIDE if split == "fresh" else 0)
    personas = TRAIN_PERSONAS if split == "train" else EVAL_PERSONAS
    plan = _plan_form_slots if split in PER_FORM_PLANNED_SPLITS else _plan_slots
    forms, cases = {}, []
    for form_types, size in groups:
        for i, (form_type, lang, persona, opening) in enumerate(
            plan(form_types, size, personas, random.Random(base + offset))
        ):
            form = forms.setdefault(form_type, load_form(form_type))
            cases.append(build_case(form, split, base + offset + i, lang, persona, opening))
        offset += size
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=[*SEED_BASES, *SLICES])
    parser.add_argument("--n", type=int, help="number of cases (train and fresh)")
    parser.add_argument("--fresh-seed", type=int, default=DEFAULT_FRESH_SEED)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cases = build_split(args.split, args.n, args.fresh_seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    sys.stdout.write(f"{len(cases)} cases -> {args.out}\n")


if __name__ == "__main__":
    main()
