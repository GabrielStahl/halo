"""Harder behaviours of the scripted citizen (`CitizenBehaviour`, presets in `CITIZEN_PRESETS`): free-form answers,
an unasked extra fact, a wrong value corrected in the next message, a question back, a language switch and an
ambiguous first answer. Each case draws its `CitizenPlan` from its own seed, so a dialog repeats exactly; the
default behaviour plans nothing and leaves the citizen as it was."""

import random
from dataclasses import dataclass, fields

from eval.forms import LANGS
from gen.phrasing import MONTHS

# Answered question turns (counted from 0) among which the extra facts and the question back fall.
EXTRA_FACT_WINDOW = 6
EXTRA_FACTS = 2
QUESTION_BACK_WINDOW = 3
# User messages (the opening is 0) among which the language switch falls.
SWITCH_FIRST_MESSAGE, SWITCH_LAST_MESSAGE = 2, 4
CORRECTABLE_TYPES = frozenset({"date", "postcode", "phone", "id", "number"})
CORRECTABLE_FIELDS = frozenset({"house_number"})
AMBIGUOUS_TYPES = frozenset({"date", "postcode", "phone"})
# Characters of the spoken value a partial postcode or phone number gives.
PREFIX_LENGTH = {"postcode": 2, "phone": 4}
# Personas that answer with the bare value ("Teixeira.", "nein"): such a message shows no language, so their
# silent switch waits for a message with words of their own, and a fact nobody asked for carries its label.
BARE_VALUE_PERSONAS = frozenset({"terse", "elderly"})

FREE_FORM_FIELDS = {
    "given_names": {
        "en": ("my first name is {value}", "I'm {value}"),
        "de": ("mein Vorname ist {value}", "ich heiße {value}"),
        "pt": ("meu nome é {value}", "me chamo {value}"),
    },
    "family_name": {
        "en": ("my surname is {value}", "my last name is {value}"),
        "de": ("mein Nachname ist {value}", "mit Nachnamen heiße ich {value}"),
        "pt": ("meu sobrenome é {value}", "de sobrenome é {value}"),
    },
    "birth_date": {
        "en": ("I was born on {value}",),
        "de": ("ich bin am {value} geboren",),
        "pt": ("nasci em {value}", "nasci no dia {value}"),
    },
    "birth_city": {
        "en": ("I was born in {value}",),
        "de": ("geboren bin ich in {value}",),
        "pt": ("nasci na cidade de {value}",),
    },
    "birth_country": {
        "en": ("the country I was born in is {value}",),
        "de": ("mein Geburtsland ist {value}",),
        "pt": ("o país onde nasci é {value}",),
    },
    "street": {
        "en": ("I live on {value}", "the street is {value}"),
        "de": ("die Straße heißt {value}",),
        "pt": ("moro na {value}", "a rua é {value}"),
    },
    "house_number": {
        "en": ("the house number is {value}", "it's number {value}"),
        "de": ("die Hausnummer ist {value}",),
        "pt": ("o número da casa é {value}",),
    },
    "postcode": {
        "en": ("the postcode is {value}",),
        "de": ("die Postleitzahl ist {value}",),
        "pt": ("o CEP é {value}",),
    },
    "city": {
        "en": ("I live in {value}",),
        "de": ("ich wohne in {value}",),
        "pt": ("moro em {value}",),
    },
    "phone": {
        "en": ("you can reach me on {value}", "my number is {value}"),
        "de": ("Sie erreichen mich unter {value}", "meine Nummer ist {value}"),
        "pt": ("meu telefone é {value}", "pode me ligar no {value}"),
    },
    "nationalities": {
        "en": ("I'm a citizen of {value}",),
        "de": ("als Staatsangehörigkeit bitte {value}",),
        "pt": ("pode colocar {value} como nacionalidade",),
    },
    "sex": {
        "en": ("please put {value} for my sex",),
        "de": ("beim Geschlecht bitte {value}",),
        "pt": ("no campo sexo, pode colocar {value}",),
    },
    "email": {
        "en": ("my email is {value}",),
        "de": ("meine E-Mail-Adresse ist {value}",),
        "pt": ("meu e-mail é {value}",),
    },
    "move_in_date": {
        "en": ("I moved in on {value}",),
        "de": ("eingezogen bin ich am {value}",),
        "pt": ("me mudei em {value}",),
    },
    # Counts are worded so that any number, 0 and 1 included, reads right.
    "household_members": {
        "en": ("counting me, we are {value} in the household", "the household is {value} in total, me included"),
        "de": ("mit mir sind wir {value} im Haushalt", "im Haushalt sind wir insgesamt {value}, mich mitgezählt"),
        "pt": ("contando comigo, somos {value} em casa", "ao todo somos {value} em casa, contando comigo"),
    },
    "other_children": {
        "en": ("the number of other children at home is {value}",),
        "de": ("die Zahl weiterer Kinder im Haushalt ist {value}",),
        "pt": ("o número de outros filhos em casa é {value}",),
    },
}
FREE_FORM_GENERIC = {
    "en": ("for the {label}, please put {value}", "you can put {value} for the {label}"),
    "de": ("als {label} bitte {value}", "bei {label} bitte {value} eintragen"),
    "pt": ("em {label}, pode colocar {value}", "para {label}, é {value}"),
}
# A yes/no field's label is a statement, not a noun, so it is quoted as the question it answers.
FREE_FORM_BOOL = {
    "en": 'the answer to "{label}" is {value}',
    "de": 'bei "{label}" ist die Antwort {value}',
    "pt": 'a resposta para "{label}" é {value}',
}
# A partial answer echoes the question, as people do: "Date of birth? In March '77, I don't remember exactly."
FREE_FORM_PARTIAL = "{label}? {value}"
CORRECTION = {
    "en": "Sorry, I got that wrong: the {label} is {value}, not {wrong}",
    "de": "Entschuldigung, ich habe mich vertan: bei {label} bitte {value}, nicht {wrong}",
    "pt": "Desculpe, me enganei: {label} é {value}, não {wrong}",
}
QUESTION_BACK = {"en": "Why do you need that?", "de": "Wofür brauchen Sie das?", "pt": "Por que você precisa disso?"}
SUMMARY_OBJECTION = {
    "en": "No, the {label} is {value}, not {wrong}",
    "de": "Nein, bei {label} bitte {value}, nicht {wrong}",
    "pt": "Não, {label} é {value}, não {wrong}",
}
QUESTION_BACK_RELEASE = {"en": "Ah, okay, I see", "de": "Ach so, verstehe", "pt": "Ah, entendi"}
LANGUAGE_NAMES = {
    "en": {"pt": "Portuguese", "en": "English", "de": "German"},
    "de": {"pt": "Portugiesisch", "en": "Englisch", "de": "Deutsch"},
    "pt": {"pt": "português", "en": "inglês", "de": "alemão"},
}
SWITCH_REQUEST = {
    "en": "Can you write in {language}, please? That's easier for me",
    "de": "Können Sie bitte auf {language} schreiben? Das ist einfacher für mich",
    "pt": "Você pode escrever em {language}, por favor? É mais fácil para mim",
}
AMBIGUOUS_DATE = {
    "en": (
        "the {label} was {hint}, I think",
        ("early in {month} {year}", "in mid-{month} {year}", "near the end of {month} {year}"),
    ),
    "de": ("{label} war {hint}, glaube ich", ("Anfang {month} {year}", "Mitte {month} {year}", "Ende {month} {year}")),
    "pt": (
        "{label} foi {hint}, acho",
        ("no começo de {month} de {year}", "em meados de {month} de {year}", "no fim de {month} de {year}"),
    ),
}
AMBIGUOUS_PREFIX = {
    "en": "the {label} starts with {prefix}, I'd have to check the rest",
    "de": "{label} fängt mit {prefix} an, den Rest müsste ich nachschauen",
    "pt": "{label} começa com {prefix}, o resto eu teria que ver",
}


@dataclass(frozen=True)
class CitizenBehaviour:
    """Per behaviour, the share of cases whose plan holds it. `free_form`: answers in sentences instead of
    "Label: value". `extra_fact`: on two answered question turns, one more fact nobody asked for, with its label.
    `correction`: one field is first stated with a wrong value and corrected in the next message. `question_back`:
    once, "why do you need that?" instead of an answer; the asked fields come with the next turn. `language_switch`:
    from one user message on (for a persona answering with bare values, the first that shows the language), the
    citizen writes in another language, silently or after asking the assistant to switch.
    `ambiguous`: one date, postcode or phone is first stated in part ("near the end of March 1977")."""

    free_form: float = 0.0
    extra_fact: float = 0.0
    correction: float = 0.0
    question_back: float = 0.0
    language_switch: float = 0.0
    ambiguous: float = 0.0

    def __post_init__(self):
        for f in fields(self):
            share = getattr(self, f.name)
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"CitizenBehaviour.{f.name} is a share of cases in [0, 1], got {share}")


DEFAULT_BEHAVIOUR = CitizenBehaviour()
HARD_BEHAVIOUR = CitizenBehaviour(
    free_form=1.0, extra_fact=0.5, correction=0.5, question_back=0.5, language_switch=0.3, ambiguous=0.5
)
CITIZEN_PRESETS = {"scripted": DEFAULT_BEHAVIOUR, "scripted_hard": HARD_BEHAVIOUR}


@dataclass(frozen=True)
class LanguageSwitch:
    message: int
    lang: str
    asks: bool


@dataclass(frozen=True)
class CitizenPlan:
    """What one case's citizen does beyond its persona: answered question turns that add an unasked fact, the
    corrected field with its wrong value, the answered question turn that asks back, the switch and the field
    answered ambiguously first."""

    free_form: bool = False
    extra_fact_answers: frozenset[int] = frozenset()
    correction: tuple[str, str] | None = None
    question_back_answer: int | None = None
    language_switch: LanguageSwitch | None = None
    ambiguous_field: str | None = None


def _wrong_value(rng, value):
    """`value` with its last digit replaced by another digit."""
    i = max(k for k, c in enumerate(value) if c.isdigit())
    digit = rng.choice([d for d in "0123456789" if d != value[i]])
    return value[:i] + digit + value[i + 1 :]


def draw_plan(behaviour, case, form, seed):
    """The plan of one case. Each behaviour draws whether it is planned and all its parameters from its own
    generator, seeded by the case seed and its name, whatever the shares; the ambiguous field avoids the field the
    correction draws even when no correction is planned. So a share changes only whether its own behaviour is
    planned. Choices made during the dialog (the extra fact's field, the wording) come from the citizen's phrasing
    generator."""
    by_name = {f["name"]: f for f in form["fields"]}
    traps, partial = set(case.get("traps", [])), set(case.get("vague_first", []))
    candidates = [n for n in case["applicable"] if n not in traps and n not in partial]
    drawn = {}
    for name in [f.name for f in fields(CitizenBehaviour)]:
        rng = random.Random(f"{seed}/{name}")
        planned = rng.random() < getattr(behaviour, name)
        if name == "free_form":
            value = True
        elif name == "extra_fact":
            value = frozenset(rng.sample(range(EXTRA_FACT_WINDOW), EXTRA_FACTS))
        elif name == "correction":
            names = [n for n in candidates if by_name[n]["type"] in CORRECTABLE_TYPES or n in CORRECTABLE_FIELDS]
            field = rng.choice(names) if names else None
            value = (field, _wrong_value(rng, str(case["truth"][field]))) if field else None
        elif name == "question_back":
            value = rng.randrange(QUESTION_BACK_WINDOW)
        elif name == "language_switch":
            target = rng.choice([lang for lang in LANGS if lang != case["user_lang"]])
            message = rng.randint(SWITCH_FIRST_MESSAGE, SWITCH_LAST_MESSAGE)
            value = LanguageSwitch(message, target, rng.random() < 0.5)
        elif name == "ambiguous":
            corrected = drawn["correction"][1][0] if drawn["correction"][1] else None
            names = [n for n in candidates if by_name[n]["type"] in AMBIGUOUS_TYPES and n != corrected]
            value = rng.choice(names) if names else None
        else:
            raise ValueError(f"no draw for the citizen behaviour {name!r}; add one to draw_plan")
        drawn[name] = (planned, value)
    keys = {
        "free_form": "free_form",
        "extra_fact": "extra_fact_answers",
        "correction": "correction",
        "question_back": "question_back_answer",
        "language_switch": "language_switch",
        "ambiguous": "ambiguous_field",
    }
    return CitizenPlan(
        **{keys[name]: value for name, (planned, value) in drawn.items() if planned and value is not None}
    )


def say_free_form(rng, name, field_type, label, value, lang):
    """`value` stated in a sentence of `lang` for field `name`; the value text stays exact."""
    if field_type == "bool":
        template = FREE_FORM_BOOL[lang]
    else:
        template = rng.choice(FREE_FORM_FIELDS.get(name, FREE_FORM_GENERIC)[lang])
    return _capitalize(template.format(label=label, value=value))


def say_partial_free_form(label, value):
    return _capitalize(FREE_FORM_PARTIAL.format(label=label, value=value))


def say_ambiguous(field, value, spoken, label, lang):
    """A first answer stating `value` only in part: a date's part of the month and year, or the first digits of
    a postcode or phone number (`spoken` is the value as the person says it)."""
    if field["type"] == "date":
        day, month, year = (int(p) for p in value.split("."))
        template, hints = AMBIGUOUS_DATE[lang]
        hint = hints[0 if day <= 10 else 1 if day <= 20 else 2].format(month=MONTHS[lang][month - 1], year=year)
        return _capitalize(template.format(label=label, hint=hint))
    prefix = spoken.replace(" ", "")[: PREFIX_LENGTH[field["type"]]]
    return _capitalize(AMBIGUOUS_PREFIX[lang].format(label=label, prefix=prefix))


def _capitalize(text):
    return text[0].upper() + text[1:]
