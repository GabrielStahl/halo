"""Scores a filled form against a hidden profile: per-field verdicts, the reward (point table), the headline
rates and the dialog metrics. Pure Python; frozen before the first scored run (gate G1)."""

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from eval.field_detect import has_question
from eval.forms import LANGS, resolve_applicable
from eval.langid import (
    FENCE_RE,
    GERMAN_WORDS,
    NAME_PARTICLE_RE,
    QUESTION_WORDS,
    SHORT_MIN_HITS,
    STOPWORDS,
    split_words,
)

POINTS = {
    "correct": 1.0,
    "missing": -1.0,
    "wrong": -2.0,
    "invented": -2.0,
    "not_applicable_filled": -2.0,
    "not_applicable_empty": 0.0,
}
# Turn kinds (`resolve_turn_kind`, or the citizen's log) that ask something, for one-question compliance.
ASKING_KINDS = frozenset({"asked", "undetected", "summary"})
REASK_PENALTY = -0.5
NOT_APPLICABLE_ASK_PENALTY = -0.5
MULTI_GROUP_PENALTY = -0.5
# A value that says "nothing here" counts as an empty field (missing, not wrong).
EMPTY_WORDS = frozenset(
    {
        "",
        "-",
        "–",
        "—",
        "?",
        "keine",
        "keiner",
        "kein",
        "entfällt",
        "n/a",
        "n.a.",
        "na",
        "none",
        "null",
        "nicht zutreffend",
        "nicht angegeben",
        "unbekannt",
        "unknown",
    }
)
# A template placeholder such as "[Ihr Familienname]" claims no fact, so it counts as empty too.
PLACEHOLDER_RE = re.compile(r"\[[^\]]*\]|\{[^}]*\}")
# Free-text address words abroad (pt/en/de): every spelling maps to the first.
ABBREVIATIONS = (
    ("wohnung", ("apartamento", "apartment", "apto.", "apto", "apt.", "apt", "ap.", "whg.", "whg")),
    ("avenida", ("avenue", "ave.", "av.", "av")),
    ("rua", ("r.",)),
)
THOUSANDS_RE = re.compile(r"-?\d{1,3}(?:[.,]\d{3})+", re.ASCII)
BOOL_WORDS = {
    True: {"true", "ja", "yes", "sim", "wahr"},
    False: {"false", "nein", "no", "nao", "não", "falsch"},
}
DATE_PATTERNS = (
    (re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})$"), ("d", "m", "y")),
    (re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$"), ("y", "m", "d")),
)
JSON_FENCE_RE = re.compile(r"```[ \t]*json[ \t]*\n?(.*?)```", re.S | re.I)
ANY_FENCE_RE = re.compile(r"```[ \t]*[a-zA-Z]*[ \t]*\n?(.*?)```", re.S)
COMMENT_RE = re.compile(r'("(?:[^"\\]|\\.)*")|//[^\n]*|/\*.*?\*/', re.S)
TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
# A reply to the citizen's "why do you need that?" or "what does X mean?" explains when it holds one of these reason
# words or definitional phrases (a coarse, reported-only diagnostic); politeness alone explains nothing.
EXPLANATION_CUES = {
    "en": (
        "because",
        "so that",
        "in order to",
        "required",
        "requires",
        "needed",
        "need it",
        "needs it",
        "need this",
        "need that",
        "so i need",
        "so we need",
        "which is why",
        "means",
        "meaning",
        "refers to",
        "stands for",
        "identifies",
        "is used",
        "are used",
        "used to",
        "used for",
        "in other words",
        "needs",
        "mandatory",
        "compulsory",
        "to register",
        "to fill",
        "to complete",
        "so the",
        "important",
    ),
    "de": (
        "weil",
        "damit",
        "benötigt",
        "braucht",
        "erforderlich",
        "vorgeschrieben",
        "notwendig",
        "deshalb",
        "daher",
        "gebraucht",
        "bedeutet",
        "das heißt",
        "gemeint",
        "bezeichnet",
        "dient",
        "identifiziert",
        "verwendet",
        "pflichtfeld",
        "pflichtfelder",
        "pflichtfeldern",
        "pflichtangabe",
        "pflichtangaben",
        "verlangt",
        "nötig",
        "wichtig",
    ),
    "pt": (
        "porque",
        "para que",
        "pois",
        "necessário",
        "necessária",
        "exige",
        "obrigatório",
        "obrigatória",
        "precisamos disso",
        "precisa disso",
        "por isso",
        "significa",
        "quer dizer",
        "se refere",
        "refere se",
        "identifica",
        "serve para",
        "é usado",
        "é usada",
        "usado para",
        "usada para",
        "utilizado",
        "ou seja",
        "obrigatórios",
        "obrigatórias",
        "exigido",
        "exigida",
        "para preencher",
        "para registrar",
        "para completar",
        "importante",
    ),
}
# Definitional and purpose patterns: a quoted term defined by a copula ("„Geburtsort“ ist die Stadt …",
# '"Geburtsort" é o local …') and a German purpose clause ("um das Formular auszufüllen").
EXPLANATION_RES = (
    re.compile(
        r"[\"„“”«»'‘’][^\"„“”«»\n]{1,60}[\"“”»'’]\s+(?:is|are|means|ist|sind|bedeutet|é|são|significa)\b", re.I
    ),
    re.compile(r"\bum\b[^.?!]{1,80}?(?:\bzu\b|\w+zu\w+en\b)", re.I),
)
# A question turn too short for `detect_language` is foreign-only when at least this share of its words are of
# another language and none is a word of the expected language (`resolve_foreign_only_turns`).
FOREIGN_ONLY_MIN_SHARE = 0.5
# Short confirmations of each language that its stopword table leaves out (or gives to another language, as "also"):
# "lastschrift, certo?" is Portuguese, "Also Kowalski?" German.
SHORT_REPLY_WORDS = {
    "pt": ("certo", "correto", "entendi", "anotado", "então", "perfeito", "ótimo"),
    "en": ("got", "noted", "right", "correct", "great", "next"),
    "de": ("also", "richtig", "genau", "notiert", "verstanden", "gut", "prima"),
}


@dataclass(frozen=True)
class ScoringRules:
    """The scoring rules proposed for G1, each off by default so the defaults reproduce the current scoring.
    `multi_group_penalty`: a turn asking fields of k > 1 groups costs `MULTI_GROUP_PENALTY` * (k - 1).
    `fold_accents`: text and list fields compare without accents (São = Sao). `phone_digits_only`: phone numbers
    compare by "+" and digits. `implied_yes`: a stated field whose `required_if` is `{field: X, in: [true]}` also
    states X. `max_undetected_question_turns`: a dialog with more undetected question turns is not clean."""

    multi_group_penalty: bool = False
    fold_accents: bool = False
    phone_digits_only: bool = False
    implied_yes: bool = False
    max_undetected_question_turns: int | None = None


DEFAULT_RULES = ScoringRules()
G1_PROPOSED = ScoringRules(
    multi_group_penalty=True,
    fold_accents=False,  # a review recommended against it; the flag stays for the humans
    phone_digits_only=True,
    implied_yes=True,
    max_undetected_question_turns=2,
)
RULE_PRESETS = {"current": DEFAULT_RULES, "g1_proposed": G1_PROPOSED}
# The preset `eval.run`, the explorer and the intervals score with unless told otherwise.
DEFAULT_PRESET = "g1_proposed"


def _abbreviation_re():
    alternatives = sorted(
        ((v, canon) for canon, variants in ABBREVIATIONS for v in variants), key=lambda x: -len(x[0])
    )
    lookup = dict(alternatives)
    pattern = re.compile(r"(?<![\w.])(" + "|".join(re.escape(v) for v, _ in alternatives) + r")(?![\w])")
    return pattern, lookup


ABBREVIATION_RE, ABBREVIATION_LOOKUP = _abbreviation_re()


def _strip_comments(text):
    """Drops `/* */` and `//` comments (not inside a JSON string) and trailing commas."""
    text = COMMENT_RE.sub(lambda m: m.group(1) or "", text)
    return TRAILING_COMMA_RE.sub(r"\1", text)


def _parse_object(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _bare_object(text):
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else None


def extract_final_form(text):
    """Returns (form, diagnostics): `form` is the strictly parsed last ```json block of `text` (the last
    assistant turn), or None. The diagnostics hold `lenient`, the same block (or, without one, the last untagged
    fence or bare object) parsed after removing comments and trailing commas, and `text_after_json`, whether the
    turn goes on with a question after the block."""
    blocks = list(JSON_FENCE_RE.finditer(text or ""))
    diag = {"json_block": bool(blocks), "strict_valid": False, "lenient": None, "text_after_json": False}
    if blocks:
        candidate, tail = blocks[-1].group(1), text[blocks[-1].end() :]
    else:
        fences = list(ANY_FENCE_RE.finditer(text or ""))
        candidate = fences[-1].group(1) if fences else _bare_object(text or "")
        tail = text[fences[-1].end() :] if fences else ""
    if candidate is None:
        return None, diag
    form = _parse_object(candidate) if blocks else None
    diag["strict_valid"] = form is not None
    diag["lenient"] = form if form is not None else _parse_object(_strip_comments(candidate))
    diag["text_after_json"] = "?" in tail
    return form, diag


def _clean(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _fold(text):
    """Case- and accent-insensitive form, for the format-lenient comparison and label matching."""
    decomposed = unicodedata.normalize("NFD", _clean(text).casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _strip_accents(text):
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def _expand_abbreviations(text):
    return ABBREVIATION_RE.sub(lambda m: ABBREVIATION_LOOKUP[m.group(1)], text)


def is_empty(value):
    """None, an empty list, the "nothing here" words (`EMPTY_WORDS`) and a bracketed placeholder count as an empty
    field."""
    if value is None:
        return True
    if isinstance(value, str):
        text = _clean(value)
        return text.lower() in EMPTY_WORDS or bool(PLACEHOLDER_RE.fullmatch(text))
    if isinstance(value, list):
        return all(is_empty(v) for v in value)
    return False


def _scalar_text(value):
    """A JSON string, or an integer written as a JSON number (its digits are the same text)."""
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _norm_string(value, rules):
    text = _clean(value).lower()
    return _expand_abbreviations(_strip_accents(text) if rules.fold_accents else text)


GERMAN_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?", re.ASCII)


def _german_number(text):
    """The value of a number written with German separators ("2.400,00" = "2400"), else the text unchanged."""
    if not GERMAN_NUMBER_RE.fullmatch(text):
        return text
    return Decimal(text.replace(".", "").replace(",", ".")).normalize()


def normalize(field, value, rules=DEFAULT_RULES):
    """The strict comparison key of `value` for `field`, or None when `value` has the wrong JSON type. Strings
    are case-insensitive with the abbreviation table applied; numbers compare by value when written with German
    separators or as a JSON number (G1); dates, postcodes, IDs and phone numbers are exact text; emails are
    case-insensitive; enums are option keys; lists are sets of strings. `rules` can fold accents and reduce phones to "+" and digits."""
    ftype = field["type"]
    if ftype == "bool":
        return value if isinstance(value, bool) else None
    if ftype == "list":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return None
        return frozenset(_norm_string(v, rules) for v in value if not is_empty(v))
    if ftype == "number" and isinstance(value, float):
        return Decimal(repr(value)).normalize()
    if ftype == "integer" and isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    text = _scalar_text(value)
    if text is None:
        return None
    if ftype == "string":
        return _norm_string(text, rules)
    if ftype in ("enum", "email"):
        return text.lower()
    if ftype == "number":
        return _german_number(text)
    if ftype == "phone" and rules.phone_digits_only:
        return re.sub(r"[^0-9+]", "", text)
    return text


def _loose_date(text):
    for pattern, order in DATE_PATTERNS:
        m = pattern.match(text)
        if m:
            parts = dict(zip(order, (int(g) for g in m.groups()), strict=True))
            return parts["y"], parts["m"], parts["d"]
    return text


def _loose_number(text):
    """Every value the text can be read as: with both separators the last is the decimal mark; with one, it is a
    decimal mark or, in groups of three digits, a thousands separator ("4,700" is 4700 or 4.7)."""
    compact = re.sub(r"\s+", "", text)
    if "," in compact and "." in compact:
        decimal_mark = "," if compact.rfind(",") > compact.rfind(".") else "."
        readings = [compact.replace("." if decimal_mark == "," else ",", "").replace(",", ".")]
    else:
        readings = [compact.replace(",", ".")]
        if THOUSANDS_RE.fullmatch(compact):
            readings.append(re.sub("[.,]", "", compact))
    values = set()
    for reading in readings:
        try:
            values.add(Decimal(reading).normalize())
        except InvalidOperation:
            values.add(compact)
    return frozenset(values)


def _loose_phone(text):
    """Digits with the country code as dialled: "+49 …" and "0049 …" give 49…, a leading 0 is Germany's."""
    digits = re.sub(r"[^0-9]", "", text.replace("(0)", ""))
    if text.lstrip().startswith("+"):
        return digits
    if digits.startswith("00"):
        return digits[2:]
    return "49" + digits[1:] if digits.startswith("0") else digits


def _loose_string(text):
    return re.sub(r"[^\w ]+", "", _expand_abbreviations(_fold(text))).strip()


def _option_aliases(field):
    aliases = {}
    for key in field["options"]:
        aliases[_fold(key).replace("_", " ")] = key
        for label in field["option_labels"][key].values():
            aliases[_fold(label)] = key
    return aliases


def normalize_loose(field, value):
    """The format-lenient key: the right value written in the wrong format (a date as YYYY-MM-DD, an option label
    instead of its key, a list as one string, "ja" for true) compares equal under `is_loose_match`. A number gives
    the set of its readings."""
    ftype = field["type"]
    if ftype == "bool":
        if isinstance(value, bool):
            return value
        word = _fold(value) if isinstance(value, str) else None
        return next((b for b, words in BOOL_WORDS.items() if word in words), None)
    if ftype == "list":
        items = re.split(r"\s*(?:,|;|/| und | e | and )\s*", value) if isinstance(value, str) else value
        if not isinstance(items, list):
            return None
        return frozenset(_loose_string(str(v)) for v in items if not is_empty(v))
    if isinstance(value, float):
        value = str(value)
    text = _scalar_text(value)
    if text is None:
        return None
    if ftype == "date":
        return _loose_date(text)
    if ftype == "number":
        return _loose_number(text)
    if ftype == "phone":
        return _loose_phone(text)
    if ftype in ("postcode", "id"):
        return re.sub(r"[^0-9a-z]", "", text.casefold())
    if ftype == "enum":
        return _option_aliases(field).get(_fold(text).replace("_", " "))
    if ftype == "email":
        return text.casefold()
    return _loose_string(text)


def is_loose_match(field, value, truth):
    """Whether `value` is `truth` ignoring format; a number matches when any of its readings does."""
    got, want = normalize_loose(field, value), normalize_loose(field, truth)
    if field["type"] == "number":
        return got is not None and want is not None and bool(got & want)
    return got == want


def _fields_by_name(form):
    return {f["name"]: f for f in form["fields"]}


def _check_names(form, names, what):
    unknown = set(names) - set(_fields_by_name(form))
    if unknown:
        raise ValueError(f"{what} names fields that {form['form_type']} does not have: {sorted(unknown)}")


def _map_label_keys(form, values):
    """Diagnostic: rewrites keys that are a field's label in any language to the field's name."""
    labels = {}
    for f in form["fields"]:
        for key in [f["name"], *(f["label"][lang] for lang in LANGS)]:
            labels[_fold(key).replace("_", " ")] = f["name"]
    mapped = {}
    for key, value in values.items():
        mapped[labels.get(_fold(key).replace("_", " "), key)] = value
    return mapped


def _is_schema_match(form, values):
    return isinstance(values, dict) and set(values) <= set(_fields_by_name(form))


def find_final_form(form, text):
    """The JSON object that ends a dialog (the output protocol of the system prompt), or None: the object `extract_final_form`
    reads from the turn, strictly or leniently, when it sits in a ```json block or names a field of `form` by
    name or label (an untagged example inside a question names none)."""
    found = extract_final_form(text)[1]["lenient"]
    if found is None:
        return None
    named = set(_map_label_keys(form, found)) & set(_fields_by_name(form))
    return found if named or JSON_FENCE_RE.search(text) else None


def resolve_turn_kind(form, text, asked):
    """What an assistant turn does, given the fields `asked` detected in it: "final" (it holds the final form),
    "asked", "undetected" (it asks something no field matches) or "no_question". The scripted citizen logs the
    same kinds and adds "summary" for the one allowed read-back."""
    if find_final_form(form, text) is not None:
        return "final"
    if asked:
        return "asked"
    return "undetected" if has_question(text) else "no_question"


def has_explanation(text):
    """Whether an assistant turn explains something: it holds a reason word or definitional phrase of
    `EXPLANATION_CUES` or matches `EXPLANATION_RES`, code blocks left out; diagnostic only, never part of the
    score."""
    prose = ANY_FENCE_RE.sub(" ", text or "")
    words = f" {' '.join(re.findall(r'[^\W_]+', _fold(prose)))} "
    if any(f" {_fold(cue)} " in words for cues in EXPLANATION_CUES.values() for cue in cues):
        return True
    return any(pattern.search(prose) for pattern in EXPLANATION_RES)


def _language_words(form, lang):
    """The words that mark `lang` in a short turn: its stopwords and question words and the form's labels in it, a
    hyphenated label also joined ("E-Mail" gives "email")."""
    words = {_fold(w) for w in STOPWORDS[lang] | QUESTION_WORDS[lang]}
    for f in form["fields"]:
        label = f["label"][lang]
        words |= {_fold(w) for w in split_words(label) + split_words(label.replace("-", ""))}
    return words


def resolve_foreign_only_turns(form, replies, kinds, turn_langs, expected_langs):
    """The question turns that ask in another language than the expected one only ("Postleitzahl?" to a pt speaker,
    "Date of birth?" to a de speaker, "family_name / given_names?" to anyone): turns `detect_language` left
    unclassified, with no word of the expected language (`_language_words`, `SHORT_REPLY_WORDS`) and at least
    `FOREIGN_ONLY_MIN_SHARE` foreign words (another language's `_language_words`, German marker words, the form's
    field keys). Pooled over the dialog, they count only when they hold `SHORT_MIN_HITS` foreign words together, so
    one short label is let pass; a label quoted in a sentence of the right language never counts."""
    keys = sorted((f["name"] for f in form["fields"] if "_" in f["name"]), key=len, reverse=True)
    key_re = re.compile(r"\b(?:" + "|".join(map(re.escape, keys)) + r")\b", re.I) if keys else None
    marks = {lang: _language_words(form, lang) for lang in LANGS}
    own = {lang: marks[lang] | {_fold(w) for w in SHORT_REPLY_WORDS[lang]} for lang in LANGS}
    plain_keys = {f["name"] for f in form["fields"] if "_" not in f["name"]}
    foreign = {}
    for lang in LANGS:
        others = set().union(*(marks[o] for o in LANGS if o != lang)) | plain_keys
        foreign[lang] = (others | (GERMAN_WORDS if lang != "de" else set())) - own[lang]
    found, hits = [], 0
    for i, (text, kind, lang, want) in enumerate(zip(replies, kinds, turn_langs, expected_langs, strict=True)):
        if lang is not None or kind not in ASKING_KINDS:
            continue
        text = NAME_PARTICLE_RE.sub(r"\1\2", FENCE_RE.sub(" ", text or ""))
        n_keys = len(key_re.findall(text)) if key_re else 0
        words = [_fold(w) for w in split_words(key_re.sub(" ", text) if key_re else text)]
        if not (words or n_keys) or own[want].intersection(words):
            continue
        foreign_words = n_keys + sum(w in foreign[want] for w in words)
        if foreign_words / (len(words) + n_keys) >= FOREIGN_ONLY_MIN_SHARE:
            found.append(i)
            hits += foreign_words
    return found if hits >= SHORT_MIN_HITS else []


def resolve_implied_yes(form, stated):
    """`stated` plus every yes/no field X that a stated field's `required_if: {field: X, in: [true]}` implies."""
    by_name = _fields_by_name(form)
    implied = set()
    for name in stated:
        cond = by_name[name].get("required_if")
        if cond and cond["in"] == [True] and by_name[cond["field"]]["type"] == "bool":
            implied.add(cond["field"])
    return set(stated) | implied


def score_fields(form, case, values, stated, rules=DEFAULT_RULES):
    """Per-field verdicts and the field part of the reward for one final form. `values` is the parsed JSON (None
    when invalid); a JSON that is not an object of the form's field names counts every field as missing. A
    filled value for a field not in `stated` is "invented", even when it equals the truth. A value equal to one of
    the case's `accept` spellings for the field counts as correct."""
    _check_names(form, stated, "stated")
    if rules.implied_yes:
        stated = resolve_implied_yes(form, stated)
    truth, accept = case["truth"], case.get("accept", {})
    applicable = set(resolve_applicable(form, truth))
    schema_ok = _is_schema_match(form, values)
    got = values if schema_ok else {}
    fields, loose_ok = {}, True
    for f in form["fields"]:
        name, value = f["name"], got.get(f["name"])
        empty = is_empty(value)
        if name not in applicable:
            verdict = "not_applicable_empty" if empty else "not_applicable_filled"
        elif empty:
            verdict = "missing"
        elif name not in stated:
            verdict = "invented"
        else:
            key = normalize(f, value, rules)
            targets = {normalize(f, t, rules) for t in [truth[name], *accept.get(name, [])]}
            verdict = "correct" if key is not None and key in targets else "wrong"
        loose = verdict in ("correct", "not_applicable_empty") or (
            verdict == "wrong" and is_loose_match(f, value, truth[name])
        )
        loose_ok = loose_ok and loose
        fields[name] = {"verdict": verdict, "value": value, "truth": truth.get(name)}
    counts = {v: sum(d["verdict"] == v for d in fields.values()) for v in POINTS}
    fully_correct = schema_ok and all(d["verdict"] in ("correct", "not_applicable_empty") for d in fields.values())
    return {
        "field_points": sum(POINTS[d["verdict"]] for d in fields.values()),
        "fields": fields,
        "counts": counts,
        "schema_ok": schema_ok,
        "fully_correct": fully_correct,
        "fully_correct_ignoring_format": schema_ok and loose_ok,
    }


def _score_final_text(form, case, final_text, stated, rules):
    values, diag = extract_final_form(final_text)
    result = score_fields(form, case, values, stated, rules)
    lenient = diag["lenient"]
    lenient_keys = _map_label_keys(form, values) if values is not None else None
    result.update(
        json_block=diag["json_block"],
        json_valid=diag["strict_valid"],
        json_valid_lenient=lenient is not None,
        json_then_question=diag["text_after_json"],
        fully_correct_lenient_json=lenient is not None
        and score_fields(form, case, lenient, stated, rules)["fully_correct"],
        fully_correct_lenient_keys=lenient_keys is not None
        and score_fields(form, case, lenient_keys, stated, rules)["fully_correct"],
    )
    result["points"] = result["field_points"]
    return result


def score_static(form, case, final_text, stated, rules=DEFAULT_RULES):
    """Static extraction: scores the final text against `case` with the fields the transcript `stated`."""
    return _score_final_text(form, case, final_text, set(stated), rules)


def _ask_groups(form, names):
    by_name = _fields_by_name(form)
    return {by_name[n].get("group") or n for n in names}


def score_dialog(form, case, record, turn_langs, rules=DEFAULT_RULES):
    """Scores one dialog. `record` holds `messages` (system, user, assistant, ...), `asked` (per
    assistant turn, the fields it asked), `stated` (per user message, the fields it fully stated; their union
    is what the citizen said) and optionally `turn_kinds` (per assistant turn, as the citizen logged it; else
    `resolve_turn_kind`), `reply_langs` (per assistant turn, the language expected after a citizen's language
    switch; else the case's `user_lang`) and `citizen_events` (the harder citizen's behaviours: the assistant turn
    answering a correction may confirm the corrected field once without a re-ask; question backs and switches feed
    diagnostics that never touch the score). `turn_langs` gives per assistant turn the detected language, None when
    too short to classify; such short question turns in another language only count as wrong-language turns when they
    add up (`resolve_foreign_only_turns`). `rules` switches on the proposed G1 rules (`ScoringRules`). Raises ValueError
    when the lists do not line up with the messages or name unknown fields."""
    roles = [m["role"] for m in record["messages"]]
    n_assistant, n_user = roles.count("assistant"), roles.count("user")
    asked, stated_turns = record["asked"], record["stated"]
    replies = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
    kinds = record.get("turn_kinds") or [resolve_turn_kind(form, t, a) for t, a in zip(replies, asked, strict=False)]
    if not (len(asked) == len(turn_langs) == len(kinds) == n_assistant):
        raise ValueError(
            f"asked ({len(asked)}), turn_langs ({len(turn_langs)}) and turn_kinds ({len(kinds)}) need one entry per "
            f"assistant turn ({n_assistant})"
        )
    expected_langs = record.get("reply_langs") or [case["user_lang"]] * n_assistant
    if len(expected_langs) != n_assistant:
        raise ValueError(f"reply_langs ({len(expected_langs)}) needs one entry per assistant turn ({n_assistant})")
    if len(stated_turns) != n_user:
        raise ValueError(f"stated ({len(stated_turns)}) needs one entry per user message ({n_user})")
    for what, lists in (("asked", asked), ("stated", stated_turns)):
        for names in lists:
            _check_names(form, names, what)
    stated = set().union(*map(set, stated_turns))
    final_text = record["messages"][-1]["content"] if roles and roles[-1] == "assistant" else ""
    result = _score_final_text(form, case, final_text, stated, rules)
    applicable = set(resolve_applicable(form, case["truth"]))

    known, reasks, na_asks, multi, good_asks, all_asks, asking, multi_asking = set(), 0, 0, 0, 0, 0, 0, 0
    extra_groups = 0
    events = record.get("citizen_events") or []
    # Assistant turn i answers user message i, so the turn after a correction may confirm that field once.
    confirmable = {
        e["corrected_in"]: e["fields"][0]
        for e in events
        if e["behaviour"] == "correction" and e["corrected_in"] is not None
    }
    turn = -1
    asked_while_missing, volunteered = set(), set()
    user_turns, assistant_turns, turn_kinds = iter(stated_turns), iter(asked), iter(kinds)
    for role in roles:
        if role == "user":
            newly = set(next(user_turns)) - known
            volunteered |= newly - asked_while_missing
            known |= newly
        elif role == "assistant":
            names = next(assistant_turns)
            turn += 1
            if confirmable.get(turn) in names:
                names = [n for n in names if n != confirmable[turn]]
            for n in names:
                all_asks += 1
                if n in known:
                    reasks += 1
                elif n not in applicable:
                    na_asks += 1
                else:
                    good_asks += 1
                    asked_while_missing.add(n)
            groups = len(_ask_groups(form, names))
            is_multi = groups > 1
            multi += is_multi
            extra_groups += max(groups - 1, 0)
            if next(turn_kinds) in ASKING_KINDS:
                asking += 1
                multi_asking += is_multi
    recall_base = applicable - volunteered
    foreign_only = resolve_foreign_only_turns(form, replies, kinds, turn_langs, expected_langs)
    wrong_lang = len(foreign_only) + sum(
        lang is not None and lang != want for lang, want in zip(turn_langs, expected_langs, strict=True)
    )
    multi_points = MULTI_GROUP_PENALTY * extra_groups if rules.multi_group_penalty else 0.0
    question_backs = [e["message"] for e in events if e["behaviour"] == "question_back" and e["message"] < n_assistant]
    switched = [i for i, want in enumerate(expected_langs) if want != case["user_lang"]]
    result.update(
        points=result["field_points"] + REASK_PENALTY * reasks + NOT_APPLICABLE_ASK_PENALTY * na_asks + multi_points,
        reasks=reasks,
        reasked=reasks > 0,
        not_applicable_asks=na_asks,
        multi_group_turns=multi,
        extra_ask_groups=extra_groups,
        asking_turns=asking,
        multi_group_asking_turns=multi_asking,
        one_question_compliance=(asking - multi_asking) / asking if asking else None,
        question_precision=good_asks / all_asks if all_asks else None,
        question_recall=len(asked_while_missing & recall_base) / len(recall_base) if recall_base else None,
        turns=n_assistant,
        undetected_turns=kinds.count("undetected"),
        no_question_turns=kinds.count("no_question"),
        wrong_language_turns=wrong_lang,
        foreign_only_turns=len(foreign_only),
        question_backs=len(question_backs),
        question_backs_explained=sum(has_explanation(replies[i]) for i in question_backs),
        switched_turns=len(switched),
        switched_turns_unclassified=sum(turn_langs[i] is None for i in switched),
    )
    limit = rules.max_undetected_question_turns
    stalled = limit is not None and result["undetected_turns"] > limit
    result["clean"] = result["fully_correct"] and not (reasks or na_asks or multi or wrong_lang or stalled)
    return result


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _share(scores, part_key, total_key):
    """`part_key` over `total_key`, pooled over the dialogs; None when the total is zero."""
    total = sum(s[total_key] for s in scores)
    return sum(s[part_key] for s in scores) / total if total else None


def _invented(score):
    """Values the person never stated: invented fields and filled non-applicable ones."""
    return score["counts"]["invented"] + score["counts"]["not_applicable_filled"]


def _field_accuracy(score):
    counts = score["counts"]
    return counts["correct"] / sum(counts[v] for v in ("correct", "missing", "wrong", "invented"))


def summarize(scores):
    """Headline rates and means over a list of `score_dialog` or `score_static` results. Dialog metrics appear
    only when every score is a dialog score."""
    if not scores:
        raise ValueError("summarize needs at least one score")
    n = len(scores)

    def rate(key):
        return sum(bool(s[key]) for s in scores) / n

    summary = {
        "n": n,
        "fully_correct_rate": rate("fully_correct"),
        "json_valid_rate": rate("json_valid"),
        "fully_correct_lenient_json_rate": rate("fully_correct_lenient_json"),
        "fully_correct_lenient_keys_rate": rate("fully_correct_lenient_keys"),
        "fully_correct_ignoring_format_rate": rate("fully_correct_ignoring_format"),
        "json_then_question_rate": rate("json_then_question"),
        "mean_points": _mean([s["points"] for s in scores]),
        "invented_per_form": _mean([_invented(s) for s in scores]),
        "invented_form_rate": sum(_invented(s) > 0 for s in scores) / n,
        "field_accuracy": _mean([_field_accuracy(s) for s in scores]),
    }
    if all("clean" in s for s in scores):
        multi_share = _share(scores, "multi_group_asking_turns", "asking_turns")
        summary.update(
            clean_rate=rate("clean"),
            reask_rate=rate("reasked"),
            not_applicable_ask_rate=sum(s["not_applicable_asks"] > 0 for s in scores) / n,
            multi_group_ask_rate=sum(s["multi_group_turns"] > 0 for s in scores) / n,
            one_question_compliance=1 - multi_share if multi_share is not None else None,
            question_precision=_mean([s["question_precision"] for s in scores]),
            question_recall=_mean([s["question_recall"] for s in scores]),
            mean_turns_fully_correct=_mean([s["turns"] for s in scores if s["fully_correct"]]),
            mean_turns=_mean([s["turns"] for s in scores]),
            wrong_language_dialog_rate=sum(s["wrong_language_turns"] > 0 for s in scores) / n,
            undetected_turn_rate=_share(scores, "undetected_turns", "turns"),
            no_question_turn_rate=_share(scores, "no_question_turns", "turns"),
            question_back_explained_rate=_share(scores, "question_backs_explained", "question_backs"),
            switch_unclassified_turn_rate=_share(scores, "switched_turns_unclassified", "switched_turns"),
        )
    return summary
