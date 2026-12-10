"""How a person states a value in pt, en or de (`known_as`), and a vaguer first answer (`vague`): pure-Python
templates per field type, never an LLM, so `fresh` cases need no token."""

from pathlib import Path

import yaml

POOLS_DIR = Path(__file__).resolve().parent / "pools"
MONTHS = {
    "pt": [
        "janeiro",
        "fevereiro",
        "março",
        "abril",
        "maio",
        "junho",
        "julho",
        "agosto",
        "setembro",
        "outubro",
        "novembro",
        "dezembro",
    ],
    "en": [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
    "de": [
        "Januar",
        "Februar",
        "März",
        "April",
        "Mai",
        "Juni",
        "Juli",
        "August",
        "September",
        "Oktober",
        "November",
        "Dezember",
    ],
}
AND = {"pt": " e ", "en": " and ", "de": " und "}
ABOUT = {"pt": "uns", "en": "about", "de": "ungefähr"}
YES_NO = {"pt": ("sim", "não"), "en": ("yes", "no"), "de": ("ja", "nein")}
# The counts 0 to 12 as words, a count's inflected forms split by spaces ("dois duas").
NUMBER_WORDS = {
    "pt": (
        "zero",
        "um uma",
        "dois duas",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
        "dez",
        "onze",
        "doze",
    ),
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"),
    "de": (
        "null",
        "eins ein eine einen einer",
        "zwei",
        "drei",
        "vier",
        "fünf",
        "sechs",
        "sieben",
        "acht",
        "neun",
        "zehn",
        "elf",
        "zwölf",
    ),
}
COUNTRY_FORMATS = ("Staatsname auf Deutsch", "Staatsnamen auf Deutsch")


def load_countries():
    with open(POOLS_DIR / "countries.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


COUNTRIES = load_countries()


def country_name(german, lang):
    return german if lang == "de" else COUNTRIES[german][lang]


def _date_parts(value):
    day, month, year = (int(p) for p in value.split("."))
    return day, month, year


def say_date(value, lang, variant=0):
    day, month, year = _date_parts(value)
    name = MONTHS[lang][month - 1]
    if lang == "pt":
        return f"{day} de {name} de {year}"
    if lang == "de":
        return f"{day}. {name} {year}" if variant % 2 == 0 else value
    return f"{name} {day}, {year}" if variant % 2 == 0 else f"{day} {name} {year}"


def say_date_without_year(value, lang):
    day, month, _ = _date_parts(value)
    name = MONTHS[lang][month - 1]
    return {"pt": f"{day} de {name}", "en": f"{name} {day}", "de": f"{day}. {name}"}[lang]


def say_month_year(value, lang):
    _, month, year = _date_parts(value)
    name, short = MONTHS[lang][month - 1], f"{year % 100:02d}"
    return {"pt": f"em {name} de {short}", "en": f"{name} '{short}", "de": f"im {name} {short}"}[lang]


def say_number(value, lang):
    """Thousands grouped the way the language writes them: 2,400 in English, 2.400 in pt and de."""
    grouped = f"{int(value):,}"
    return grouped if lang == "en" else grouped.replace(",", ".")


def say_about(value, lang):
    rounded = (int(value) + 50) // 100 * 100 or int(value)  # half up, not round()'s half to even
    return f"{ABOUT[lang]} {say_number(rounded, lang)}"


def say_phone(value):
    """National German form of `+49 151 23456789`."""
    return "0" + value.removeprefix("+49 ")


def say_grouped(value, size):
    return " ".join(value[i : i + size] for i in range(0, len(value), size))


def say_tax_id(value):
    return f"{value[:2]} {value[2:5]} {value[5:8]} {value[8:]}"


def known_as(field, value, lang, variant=0):
    """The value as the person would state it, or None when they would state it exactly as the form writes it."""
    ftype, fmt = field["type"], field.get("format", "")
    if ftype == "date":
        return say_date(value, lang, variant)
    if ftype == "enum":
        return field["option_labels"][value][lang]
    if ftype == "bool":
        return YES_NO[lang][0 if value else 1]
    if ftype == "number":
        text = say_number(value, lang)
        return None if text == value else text
    if ftype == "phone":
        return say_phone(value)
    if ftype == "list" and fmt in COUNTRY_FORMATS:
        return AND[lang].join(country_name(v, lang) for v in value)
    if fmt in COUNTRY_FORMATS:
        text = country_name(value, lang)
        return None if text == value else text
    if field["name"] == "iban" or field["name"].endswith("iban"):
        return say_grouped(value, 4)
    if field["name"] == "tax_id":
        return say_tax_id(value)
    return None


def vague(field, value, lang):
    """A first answer that states only part of the value, or None when the type has no vague form."""
    if field["type"] == "date":
        return say_month_year(value, lang)
    if field["type"] == "number":
        return say_about(value, lang)
    return None
