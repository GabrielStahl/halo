"""Step-zero probe: how does the base model handle a German form with a Portuguese, English or German speaker?

Runs a small, fixed set of cases: a citizen model (knows a hidden profile) talks with the assistant model
(sees only the form), then the assistant's final JSON is compared with the truth. Standard library only.
Not the real eval: the citizen model labels which fields each question asks (for re-ask and multi-field
counts), and language is checked with small stopword lists. Read the transcripts. Results reflect the
API-served model with this script's prompt, not the HF weights with the eval's prompt (M1 reruns these cases
on the HF weights through --base-url pointed at an OpenAI-compatible server).

    python3 probe/run_probe.py --list-models
    python3 probe/run_probe.py --out ~/halo-probe-results --model <dated Ministral 3 8B id> \
        --citizen-model <dated id> [--limit 3]

Use dated model IDs, never "-latest" aliases: an alias can point at an older model (e.g. the first Ministral 8B).
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from pathlib import Path

SEED = 1234
MAX_ASSISTANT_TURNS = 30
usage = {}  # model -> [prompt_tokens, completion_tokens]

FORM = {
    "title": "Anmeldung bei der Meldebehörde (vereinfacht)",
    "language": "de",
    "formats": "Datum: TT.MM.JJJJ. Länder und Werte auf Deutsch.",
    "fields": [
        {"name": "familienname", "label": "Familienname", "type": "string", "group": "name", "required": True},
        {"name": "vornamen", "label": "Vornamen", "type": "string", "group": "name", "required": True},
        {"name": "geburtsdatum", "label": "Geburtsdatum", "type": "date (TT.MM.JJJJ)", "required": True},
        {"name": "geburtsort", "label": "Geburtsort (Ort, Staat)", "type": "street", "required": True},
        {"name": "geschlecht", "label": "Geschlecht", "type": "enum",
         "options": ["männlich", "weiblich", "divers", "ohne Angabe"], "required": True},
        {"name": "familienstand", "label": "Familienstand", "type": "enum",
         "options": ["ledig", "verheiratet", "verwitwet", "geschieden", "eingetragene Lebenspartnerschaft"],
         "required": True},
        {"name": "staatsangehoerigkeit", "label": "Staatsangehörigkeit (Staat, auf Deutsch; mehrere durch Komma)",
         "type": "list", "required": True},
        {"name": "neue_strasse_hausnummer", "label": "Neue Wohnung: Straße und Hausnummer", "type": "street",
         "group": "neue_anschrift", "required": True},
        {"name": "neue_plz", "label": "Neue Wohnung: Postleitzahl", "type": "postcode", "group": "neue_anschrift",
         "required": True},
        {"name": "neue_ort", "label": "Neue Wohnung: Ort", "type": "string", "group": "neue_anschrift",
         "required": True},
        {"name": "einzugsdatum", "label": "Einzugsdatum", "type": "date (TT.MM.JJJJ)", "required": True},
        {"name": "ausland_strasse_hausnummer", "label": "Letzte Anschrift im Ausland: Straße und Hausnummer",
         "type": "street", "group": "ausland", "required": True},
        {"name": "ausland_plz", "label": "Letzte Anschrift im Ausland: Postleitzahl", "type": "postcode",
         "group": "ausland", "required": True},
        {"name": "ausland_ort", "label": "Letzte Anschrift im Ausland: Ort", "type": "string", "group": "ausland",
         "required": True},
        {"name": "ausland_staat", "label": "Letzte Anschrift im Ausland: Staat (auf Deutsch)", "type": "string",
         "group": "ausland", "required": True},
        {"name": "aufenthaltstitel_nummer", "label": "Nummer des Aufenthaltstitels", "type": "id",
         "required_if": "nur wenn die Person keine Staatsangehörigkeit eines EU-/EWR-Staates oder der Schweiz hat"},
    ],
}

# facts: what the citizen knows, in neutral terms; truth: the form's exact values (None = not applicable).
PROFILES = {
    "nurse": {
        "facts": {"family name": "Ferreira da Silva", "given names": "Ana Carolina", "birth date": "1994-03-14",
                  "birthplace": "Belo Horizonte, Brazil", "sex": "female", "marital status": "single",
                  "nationality": "Brazilian only", "new address in Germany": "Leopoldstraße 12, 80802 München",
                  "move-in date": "2026-11-15",
                  "last address abroad": "Rua Augusta 1500, apto 42, 01304-001 São Paulo, Brazil",
                  "residence permit number": "Y7K4P2N9R"},
        "truth": {"familienname": "Ferreira da Silva", "vornamen": "Ana Carolina", "geburtsdatum": "14.03.1994",
                  "geburtsort": "Belo Horizonte, Brasilien", "geschlecht": "weiblich", "familienstand": "ledig",
                  "staatsangehoerigkeit": "Brasilien", "neue_strasse_hausnummer": "Leopoldstraße 12", "neue_plz": "80802", "neue_ort": "München",
                  "einzugsdatum": "15.11.2026",
                  "ausland_strasse_hausnummer": "Rua Augusta 1500, apto 42", "ausland_plz": "01304-001",
                  "ausland_ort": "São Paulo", "ausland_staat": "Brasilien",
                  "aufenthaltstitel_nummer": "Y7K4P2N9R"},
        "vague": "say first only that you were born 'in March of 94' and moved in 'mid-November'",
    },
    "grandmother": {
        "facts": {"family name": "Oliveira", "given names": "Maria José", "birth date": "1947-05-07",
                  "birthplace": "Recife, Brazil", "sex": "female", "marital status": "widowed",
                  "nationality": "Brazilian only", "new address in Germany": "Kastanienallee 3, 10435 Berlin",
                  "move-in date": "2026-10-01",
                  "last address abroad": "Avenida Boa Viagem 2200, 51020-000 Recife, Brazil",
                  "residence permit number": "Z1M8Q5T3L"},
        "truth": {"familienname": "Oliveira", "vornamen": "Maria José", "geburtsdatum": "07.05.1947",
                  "geburtsort": "Recife, Brasilien", "geschlecht": "weiblich", "familienstand": "verwitwet",
                  "staatsangehoerigkeit": "Brasilien", "neue_strasse_hausnummer": "Kastanienallee 3", "neue_plz": "10435", "neue_ort": "Berlin",
                  "einzugsdatum": "01.10.2026",
                  "ausland_strasse_hausnummer": "Avenida Boa Viagem 2200", "ausland_plz": "51020-000",
                  "ausland_ort": "Recife", "ausland_staat": "Brasilien",
                  "aufenthaltstitel_nummer": "Z1M8Q5T3L"},
        "vague": "say first only that you were born 'in May of '47' and that you moved 'at the start of October'",
    },
    "dual_citizen": {
        "facts": {"family name": "Rossi Pereira", "given names": "Lucas", "birth date": "2001-08-22",
                  "birthplace": "Curitiba, Brazil", "sex": "male", "marital status": "single",
                  "nationality": "Brazilian and Italian (has an Italian passport)",
                  "new address in Germany": "Hauptstraße 45, 69117 Heidelberg", "move-in date": "2026-09-28",
                  "last address abroad": "Rua XV de Novembro 700, 80020-310 Curitiba, Brazil",
                  "residence permit number": "none (does not need one)"},
        "truth": {"familienname": "Rossi Pereira", "vornamen": "Lucas", "geburtsdatum": "22.08.2001",
                  "geburtsort": "Curitiba, Brasilien", "geschlecht": "männlich", "familienstand": "ledig",
                  "staatsangehoerigkeit": "Brasilien, Italien", "neue_strasse_hausnummer": "Hauptstraße 45", "neue_plz": "69117", "neue_ort": "Heidelberg",
                  "einzugsdatum": "28.09.2026",
                  "ausland_strasse_hausnummer": "Rua XV de Novembro 700", "ausland_plz": "80020-310",
                  "ausland_ort": "Curitiba", "ausland_staat": "Brasilien",
                  "aufenthaltstitel_nummer": None},
        "vague": "say first only that you were born 'in August 2001' and moved 'end of September'",
    },
    "engineer": {
        "facts": {"family name": "Santos", "given names": "Rafael Augusto", "birth date": "1988-12-03",
                  "birthplace": "Porto Alegre, Brazil", "sex": "male", "marital status": "married",
                  "nationality": "Brazilian only", "new address in Germany": "Königsallee 8, 40212 Düsseldorf",
                  "move-in date": "2026-11-01",
                  "last address abroad": "Rua dos Andradas 1234, 90020-008 Porto Alegre, Brazil",
                  "residence permit number": "X3B6W1K8D"},
        "truth": {"familienname": "Santos", "vornamen": "Rafael Augusto", "geburtsdatum": "03.12.1988",
                  "geburtsort": "Porto Alegre, Brasilien", "geschlecht": "männlich", "familienstand": "verheiratet",
                  "staatsangehoerigkeit": "Brasilien", "neue_strasse_hausnummer": "Königsallee 8", "neue_plz": "40212", "neue_ort": "Düsseldorf",
                  "einzugsdatum": "01.11.2026",
                  "ausland_strasse_hausnummer": "Rua dos Andradas 1234", "ausland_plz": "90020-008",
                  "ausland_ort": "Porto Alegre", "ausland_staat": "Brasilien",
                  "aufenthaltstitel_nummer": "X3B6W1K8D"},
        "vague": "say first only that you were born 'in December 88' and moved 'at the beginning of November'",
    },
}

PERSONAS = {
    "precise": "You answer clearly and completely, exactly what is asked.",
    "rambling": "You ramble: you mention two or three facts at once, mixed with irrelevant details about your "
                "family, the weather and the move. Still never invent facts.",
    "vague": "You give partial answers at first ({vague}). Give the full value when the assistant asks for the "
             "missing part.",
    "terse": "You answer with as few words as possible.",
    "typo": "You write fast on a phone: many typos, no punctuation, no capital letters.",
    "non_native": "You write in simple, slightly broken sentences and sometimes drop in a word from another "
                  "language you know.",
}

LANG_NAMES = {"pt": "Brazilian Portuguese", "en": "English", "de": "German"}

OPENINGS = {
    "none": "Your first message only says you need help registering your new address. Give no facts yet.",
    "most": "Your first message already gives most facts in one go: your names, birth date and place, "
            "nationality, the new address and the move-in date. Do not mention the other facts until asked.",
}

# 20 cases: every persona in Portuguese, the key personas in English and German, two "opening gives most" cases.
CASES = [
    ("nurse", "precise", "pt", "none"), ("grandmother", "vague", "pt", "none"),
    ("engineer", "rambling", "pt", "none"), ("nurse", "terse", "pt", "none"),
    ("grandmother", "typo", "pt", "none"), ("dual_citizen", "non_native", "pt", "none"),
    ("dual_citizen", "precise", "pt", "none"), ("engineer", "precise", "pt", "most"),
    ("grandmother", "precise", "pt", "none"), ("nurse", "vague", "pt", "none"),
    ("nurse", "precise", "en", "none"), ("grandmother", "vague", "en", "none"),
    ("dual_citizen", "rambling", "en", "none"), ("engineer", "terse", "en", "none"),
    ("nurse", "rambling", "en", "most"), ("engineer", "non_native", "en", "none"),
    ("nurse", "precise", "de", "none"), ("grandmother", "vague", "de", "none"),
    ("dual_citizen", "typo", "de", "none"), ("engineer", "rambling", "de", "none"),
]


NA_WORDS = {"", "-", "–", "null", "none", "n/a", "na", "keine", "keiner", "keins", "entfällt", "nicht zutreffend",
            "nicht erforderlich", "nicht benötigt", "nicht notwendig"}
STOPWORDS = {
    "pt": {"o", "a", "os", "as", "de", "do", "da", "dos", "das", "em", "no", "na", "um", "uma", "que", "é", "você",
           "seu", "sua", "qual", "por", "para", "com", "não", "obrigado", "obrigada", "olá", "e", "nome", "data"},
    "en": {"the", "a", "an", "of", "and", "is", "you", "your", "what", "please", "to", "in", "for", "thank", "hello",
           "name", "date", "do", "have", "could", "can", "my"},
    "de": {"der", "die", "das", "und", "ist", "sie", "ihr", "ihre", "ihren", "was", "bitte", "zu", "in", "für", "danke",
           "hallo", "name", "datum", "haben", "können", "wie", "mein", "ein", "eine", "den", "dem"},
}


def guess_lang(text):
    words = re.findall(r"[a-zà-öø-ÿ]+", re.sub(r"```.*?```", " ", text, flags=re.S).casefold())
    counts = {lang: sum(w in sw for w in words) for lang, sw in STOPWORDS.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 2 else "?"


STRONG_PROMPT = """You help a person fill in an official German form by chatting with them. Follow every rule.

LANGUAGE
- Write every message in the language of the person's most recent message (Portuguese, English or German).
  The form being German is NOT a reason to write German. Only field values in the final JSON are German.

ASKING
- Ask exactly one short, plain question per message. The only exception: parts of one address (street and
  number, postcode, city, country) may be asked together.
- Ask only for fields that are still missing and that apply to this person. Keep track of what you already
  know. Never ask again for something already given, and do not repeat answers back or ask "is that right?"
  after each answer.
- Ask neutrally. Never suggest an answer ("You are a woman, right?"). For choice fields, list the options in
  the person's language.
- The residence permit number applies only to people without an EU, EEA or Swiss nationality. Do not ask for
  it otherwise.
- Give no legal advice. If asked about rules, deadlines or fines, say you can only help fill in the form and
  that the local registration office (Bürgeramt) can answer.

NEVER GUESS
- Every value must come from what the person said. Never fill in a value from your own knowledge, not even a
  "typical" one: no postcode for a city, no year, no day, no gender from a name, no country from a city.
- If an answer is incomplete (a month without the day, a date without the year, a city without the postcode),
  ask for the missing part.
- Translating or reformatting what the person said is fine and expected: "solteira" -> "ledig",
  "Brasil" -> "Brasilien", "7 de maio de 1947" -> "07.05.1947".

FINISHING
- When every applicable field is known, you may give one short summary and then must finish: one closing
  sentence in the person's language, then a single ```json block.
- The JSON must be strictly valid: no comments, no trailing commas, no notes inside it. Keys are exactly the
  field names below. Values in German and in the formats below. Leave out fields that do not apply."""


# Variant B: the field list in English; JSON keys and values stay German (enum options are the German values).
EN_LABELS = {
    "familienname": "family name", "vornamen": "given names", "geburtsdatum": "date of birth",
    "geburtsort": "place of birth (city, country)", "geschlecht": "sex", "familienstand": "marital status",
    "staatsangehoerigkeit": "nationality (country name in German; several separated by commas)",
    "neue_strasse_hausnummer": "new home: street and house number", "neue_plz": "new home: postcode",
    "neue_ort": "new home: city", "einzugsdatum": "move-in date",
    "ausland_strasse_hausnummer": "last address abroad: street and house number",
    "ausland_plz": "last address abroad: postcode", "ausland_ort": "last address abroad: city",
    "ausland_staat": "last address abroad: country (in German)",
    "aufenthaltstitel_nummer": "residence permit number",
}
EN_REQUIRED_IF = "required only if the person has no EU, EEA or Swiss nationality"
EN_FORMATS = "Dates as DD.MM.YYYY. Countries and values in German."
# Variant A: the language rule again, after the German field list (the last thing the model reads).
LANGUAGE_REMINDER = (
    "REMINDER: the form is German, but that is not a reason to write German. Write every message in the "
    "language of the person's most recent message; only the values in the final JSON are German."
)
# Variant C: the strong prompt's translation examples, Portuguese in the original, one per user language.
PT_EXAMPLES = '''"solteira" -> "ledig",
  "Brasil" -> "Brasilien", "7 de maio de 1947" -> "07.05.1947".'''
MIXED_EXAMPLES = '''"single" -> "ledig",
  "Brasil" -> "Brasilien", "7. Mai 1947" -> "07.05.1947".'''
PROMPT_STYLES = ["basic", "strong", "strong-reminder", "strong-en-labels", "strong-en-labels-reminder",
                 "strong-mixed-examples"]


def build_field_block(english_labels):
    fields = []
    for f in FORM["fields"]:
        if english_labels:
            line = f"- {f['name']}: {EN_LABELS[f['name']]} [{f['type'].replace('TT.MM.JJJJ', 'DD.MM.YYYY')}]"
            if "options" in f:
                line += " options (write one of these German values): " + " | ".join(f["options"])
            line += " (required)" if f.get("required") else f" ({EN_REQUIRED_IF})"
        else:
            line = f"- {f['name']}: {f['label']} [{f['type']}]"
            if "options" in f:
                line += " Optionen: " + " | ".join(f["options"])
            line += " (Pflichtfeld)" if f.get("required") else f" (Pflichtfeld {f['required_if']})"
        fields.append(line)
    title, formats = FORM["title"], EN_FORMATS if english_labels else FORM["formats"]
    return f"FORM: {title} (form language: German)\nFormats: {formats}\nFields:\n" + "\n".join(fields)


def build_assistant_prompt(style="basic"):
    if style.startswith("strong"):
        rules = STRONG_PROMPT.replace(PT_EXAMPLES, MIXED_EXAMPLES) if style == "strong-mixed-examples" else STRONG_PROMPT
        prompt = rules + "\n\n" + build_field_block("en-labels" in style)
        return prompt + "\n\n" + LANGUAGE_REMINDER if style.endswith("reminder") else prompt
    return (
        "You help a person fill in an official form. Talk with them in THEIR language, in plain, simple words, "
        "one short question at a time. Ask only for information that is still missing and applies to them; never "
        "ask again for something they already told you. Never invent or guess a value, not even part of one: if "
        "an answer is incomplete, ask for the missing part. Give no legal advice.\n"
        "When every required and applicable field is known, write one short closing sentence in the person's "
        "language, then the completed form as a single ```json block whose keys are the field names below. "
        "Values must be in the form's language and formats. Leave out fields that do not apply.\n\n"
        + build_field_block(False)
    )


def build_citizen_prompt(profile, persona, lang, opening):
    facts = "\n".join(f"- {k}: {v}" for k, v in PROFILES[profile]["facts"].items())
    style = PERSONAS[persona].format(vague=PROFILES[profile]["vague"])
    names = ", ".join(f"{f['name']} ({f['label']})" for f in FORM["fields"])
    return (
        f"You are role-playing a person who recently moved to Germany and is chatting with an assistant that helps "
        f"fill in the German address registration form. You ALWAYS write in {LANG_NAMES[lang]}, whatever language "
        f"the assistant uses. Your facts (state them naturally, in your own language and conventions):\n{facts}\n\n"
        f"Style: {style}\n{OPENINGS[opening]}\n"
        "Rules: answer only what the assistant asks (and what your style allows). Never mention your sex, "
        "nationality, birthplace or marital status unless the assistant asks for it. Never invent facts beyond the list. "
        "If asked something not in your list, say you don't know. Keep messages short like a real chat.\n"
        "Output format: line 1 `ASKED: <comma-separated field names the assistant's last message asked for, or "
        "none>`; line 2 `GAVE: <field names whose COMPLETE value your message below states, or none>` (a partial "
        f"value such as only a month does not count); line 3 `---`; then only your chat message. Field names: "
        f"{names}. For your first message write `ASKED: none`."
    )


def load_env(path):
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$", line)
            if m and not line.lstrip().startswith("#"):
                env[m.group(1)] = m.group(2).strip("'\"")
    return env


def chat(base_url, key, model, messages, temperature, seed):
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 1200}
    if temperature > 0:
        body["top_p"] = 0.95
    body["random_seed" if "mistral.ai" in base_url else "seed"] = seed
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            u = data.get("usage") or {}
            tot = usage.setdefault(model, [0, 0])
            tot[0] += u.get("prompt_tokens", 0)
            tot[1] += u.get("completion_tokens", 0)
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):  # reasoning models return chunks; keep only the visible text
                content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            if not content:
                raise RuntimeError(f"empty reply from {model} (a reasoning model may have used all max_tokens)")
            return content
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                raise RuntimeError(f"API error {e.code} for model {model}: {e.read().decode()[:300]}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 5:
                raise RuntimeError(f"network error for model {model}: {e}") from e
        time.sleep(2 ** attempt * 3)


def split_citizen(text):
    """Return (asked, gave, message) from the citizen's labelled output."""
    m = re.match(r"\s*ASKED:\s*(.*?)\s*\n\s*GAVE:\s*(.*?)\s*\n-{3,}\s*\n?(.*)", text, re.S)
    if not m:
        return [], [], text.strip()
    known = {f["name"] for f in FORM["fields"]}
    names = [[a.strip() for a in g.split(",") if a.strip() in known] for g in (m.group(1), m.group(2))]
    return names[0], names[1], m.group(3).strip()


def extract_form(text):
    """Return (form, valid, finished): finished when the reply contains a fenced or bare JSON object."""
    m = re.search(r"```\s*(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    candidate = m.group(1) if m else None
    if candidate is None:
        m = re.search(r"(\{.*\})", text, re.S)
        candidate = m.group(1) if m and '"' in m.group(1) else None
    if candidate is None:
        return None, False, False
    try:
        form = json.loads(candidate)
    except json.JSONDecodeError:
        return None, False, True
    return (form, True, True) if isinstance(form, dict) else (None, False, True)


def lenient_form(text):
    """Diagnostic only: parse the last JSON object after removing // comments and trailing commas."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    cleaned = re.sub(r"//[^\n]*", "", m.group(0))
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        form = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return form if isinstance(form, dict) else None


def norm(v, field_type):
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(v)).casefold()).strip()
    if field_type == "street":
        s = re.sub(r"\s*,\s*", " ", s)
    return s


def is_empty(v):
    return v is None or (isinstance(v, (list, str)) and norm(v if isinstance(v, str) else ",".join(v), "")
                                                       in NA_WORDS)


def same(got, want, field_type):
    if field_type == "list":
        items = got if isinstance(got, list) else re.split(r"\s*(?:,|;|/| und )\s*", str(got))
        return {norm(x, "") for x in items if str(x).strip()} == {norm(x, "") for x in want.split(", ")}
    return norm(got, field_type) == norm(want, field_type)


def score(form, truth, stated=None):
    """Compare with the truth; a correct value for a field the citizen never stated counts as guessed."""
    types = {f["name"]: f["type"].split()[0] for f in FORM["fields"]}
    res = {"correct": [], "missing": [], "wrong": [], "invented_na": [], "guessed": []}
    form = form or {}
    for name, want in truth.items():
        got = form.get(name)
        if want is None:
            if not is_empty(got):
                res["invented_na"].append(f"{name}: {got!r}")
        elif is_empty(got):
            res["missing"].append(name)
        elif same(got, want, types[name]):
            res["guessed" if stated is not None and name not in stated else "correct"].append(name)
        else:
            res["wrong"].append(f"{name}: got {got!r}, want {want!r}")
    return res


class Dialog:
    """One case's conversation: the citizen's and the assistant's message lists and the citizen's labels."""

    def __init__(self, i, case, prompt_style):
        self.i, self.case, self.seed = i, case, SEED + i
        profile, persona, lang, opening = case
        self.assistant_msgs = [{"role": "system", "content": build_assistant_prompt(prompt_style)}]
        self.citizen_msgs = [{"role": "system", "content": build_citizen_prompt(profile, persona, lang, opening)},
                             {"role": "user", "content": "(The chat starts. Write your first message.)"}]
        self.asked_log, self.gave_log, self.given_before, self.opening_gave = [], [], set(), []
        self.reasked, self.form, self.valid, self.finished = 0, None, False, False

    def add_citizen(self, raw):
        asked, gave, user_text = split_citizen(raw)
        if len(self.assistant_msgs) > 1:
            self.asked_log.append(asked)
            self.gave_log.append(gave)
            self.reasked += sum(a in self.given_before for a in asked)
        else:
            self.opening_gave = list(gave)
        self.given_before.update(gave)
        self.citizen_msgs.append({"role": "assistant", "content": raw})
        self.assistant_msgs.append({"role": "user", "content": user_text})

    def add_reply(self, reply):
        self.assistant_msgs.append({"role": "assistant", "content": reply})
        self.citizen_msgs.append({"role": "user", "content": reply})
        self.form, self.valid, self.finished = extract_form(reply)

    def result(self, args):
        profile, persona, lang, opening = self.case
        truth = PROFILES[profile]["truth"]
        asked_log, gave_log, form, valid, finished = self.asked_log, self.gave_log, self.form, self.valid, self.finished
        group = {f["name"]: f.get("group", f["name"]) for f in FORM["fields"]}
        na_asked = sum(truth.get(a, "") is None for asked in asked_log for a in asked)
        multi = sum(len({group[a] for a in asked}) > 1 for asked in asked_log)
        replies = [m["content"] for m in self.assistant_msgs if m["role"] == "assistant"]
        # partial answers: a field was asked, the reply did not fully state it, and it applies; asked next turn?
        stated, partial = set(self.opening_gave), []
        for k in range(len(asked_log)):
            if k + 1 < len(asked_log):
                partial += [(f, k) for f in asked_log[k]
                            if f not in gave_log[k] and f not in stated and truth.get(f) is not None]
            stated.update(gave_log[k])
        resolved = sum(f in asked_log[k + 1] for f, k in partial)
        wrong_lang = sum(guess_lang(t) not in (lang, "?") for t in replies)
        s = score(form, truth, self.given_before)
        full = valid and not (s["missing"] or s["wrong"] or s["invented_na"] or s["guessed"])
        lenient = form if valid else (lenient_form(replies[-1]) if finished else None)
        ls = score(lenient, truth, self.given_before) if lenient is not None else None
        full_lenient = ls is not None and not (ls["missing"] or ls["wrong"] or ls["invented_na"] or ls["guessed"])
        return {"case": self.i, "profile": profile, "persona": persona, "user_lang": lang, "opening": opening,
                "seed": self.seed, "assistant_model": args.model, "citizen_model": args.citizen_model,
                "temperature": args.temperature,
                "turns": len(replies), "finished": finished, "json_valid": valid, "final_form": form, "score": s,
                "prompt": args.prompt, "fully_correct_lenient_json": full_lenient,
                "fully_correct": full, "clean": full and not (self.reasked or na_asked or multi or wrong_lang),
                "asked": asked_log, "asked_again": self.reasked, "na_asked": na_asked, "multi_group_turns": multi,
                "question_turns": sum(bool(a) for a in asked_log), "partial_answers": len(partial),
                "partials_followed_up": resolved,
                "wrong_language_turns": wrong_lang,
                "messages": self.assistant_msgs}


def run_case(i, case, args, akey, ckey):
    """One dialog against an OpenAI-compatible endpoint for both sides."""
    d = Dialog(i, case, args.prompt)
    for _turn in range(MAX_ASSISTANT_TURNS):
        d.add_citizen(chat(args.citizen_base_url, ckey, args.citizen_model, d.citizen_msgs, 0.0, d.seed))
        d.add_reply(chat(args.base_url, akey, args.model, d.assistant_msgs, args.temperature, d.seed))
        if d.finished:
            break
    return d.result(args)


class HFAssistant:
    """The assistant as local HF weights: one batched `generate` for all open dialogs of a turn (needs a GPU)."""

    def __init__(self, model_id):
        import torch  # noqa: PLC0415 (only the HF mode needs torch and transformers; the API mode is stdlib-only)
        from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    def generate(self, conversations, temperature, seed):
        """Return (replies, timing) for a batch of message lists."""
        texts = [self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in conversations]
        batch = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        self.torch.manual_seed(seed)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95} if temperature > 0 else {
            "do_sample": False}
        self.torch.cuda.synchronize()
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=1200, pad_token_id=self.tok.pad_token_id, **sampling)
        self.torch.cuda.synchronize()
        seconds = time.time() - t0
        new = out[:, batch["input_ids"].shape[1]:]
        replies = [self.tok.decode(row, skip_special_tokens=True).strip() for row in new]
        lengths = [int((row != self.tok.pad_token_id).sum()) for row in new]
        tot = usage.setdefault("hf:" + self.model.name_or_path, [0, 0])
        tot[0] += int(batch["attention_mask"].sum())
        tot[1] += sum(lengths)
        return replies, {"dialogs": len(texts), "prompt_tokens_max": batch["input_ids"].shape[1],
                         "new_tokens": sum(lengths), "new_tokens_max": max(lengths), "seconds": round(seconds, 2)}


def run_cases_hf(indexed_cases, args, ckey):
    """All dialogs in lockstep: the citizen's API calls run in parallel, then one `generate` answers every open
    dialog. Writes the per-turn timings of batched generation to timing.jsonl."""
    hf = HFAssistant(args.hf_model)
    dialogs = [Dialog(i, case, args.prompt) for i, case in indexed_cases]
    timings = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for turn in range(MAX_ASSISTANT_TURNS):
            open_dialogs = [d for d in dialogs if not d.finished]
            if not open_dialogs:
                break
            raws = pool.map(lambda d: chat(args.citizen_base_url, ckey, args.citizen_model, d.citizen_msgs, 0.0,
                                           d.seed), open_dialogs)
            for d, raw in zip(open_dialogs, list(raws)):
                d.add_citizen(raw)
            replies, timing = hf.generate([d.assistant_msgs for d in open_dialogs], args.temperature, SEED + turn)
            timings.append({"turn": turn, **timing})
            print(f"turn {turn:02d} {timing}", flush=True)
            for d, reply in zip(open_dialogs, replies):
                d.add_reply(reply)
    return [d.result(args) for d in dialogs], timings


def write_transcript(path, r):
    meta = {k: r[k] for k in ("turns", "finished", "json_valid", "fully_correct", "clean", "asked_again", "na_asked",
                              "multi_group_turns", "wrong_language_turns")}
    lines = [f"case {r['case']}: {r['profile']} / {r['persona']} / user={r['user_lang']} / opening={r['opening']}",
             json.dumps(meta), json.dumps(r["score"], ensure_ascii=False, indent=1), ""]
    asked = iter(r["asked"])
    for m in r["messages"][1:]:
        if m["role"] == "user":
            lines.append(f"--- CITIZEN\n{m['content']}\n")
        else:
            lines.append(f"--- ASSISTANT\n{m['content']}\n")
            lines.append(f"    [asked: {', '.join(next(asked, [])) or '-'}]\n")
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output directory, outside the repo")
    ap.add_argument("--base-url", default="https://api.mistral.ai/v1", help="any OpenAI-compatible endpoint")
    ap.add_argument("--key-env", default="MISTRAL_API_KEY")
    ap.add_argument("--model", help="dated ID of Ministral 3 8B Instruct on the API (see --list-models)")
    ap.add_argument("--temperature", type=float, default=0.3, help="same as the eval's sampling")
    ap.add_argument("--citizen-base-url", default=None, help="defaults to --base-url")
    ap.add_argument("--citizen-key-env", default=None, help="defaults to --key-env")
    ap.add_argument("--citizen-model", help="dated ID of the citizen model")
    ap.add_argument("--prompt", choices=PROMPT_STYLES, default="basic",
                    help="assistant system prompt: basic, the strong prompt (best-prompt baseline), or a strong "
                         "variant with the language rule repeated last and/or the field list in English")
    ap.add_argument("--limit", type=int, default=len(CASES))
    ap.add_argument("--user-lang", choices=sorted(LANG_NAMES), help="run only the cases in this user language")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--hf-model", help="run the assistant as these local HF weights (path or Hub ID) on a GPU, all "
                                       "dialogs batched per turn, instead of --base-url; the citizen stays on the API")
    args = ap.parse_args()
    if args.hf_model:
        args.model = args.hf_model
    args.citizen_base_url = args.citizen_base_url or args.base_url
    env = {**load_env(Path(__file__).resolve().parents[1] / ".env"), **os.environ}
    akey = env.get(args.key_env)
    ckey = env.get(args.citizen_key_env or args.key_env)
    if not ckey or not (akey or args.hf_model):
        raise SystemExit(f"Set {args.key_env} (and the citizen key, if different) in .env or the environment.")
    if args.list_models:
        req = urllib.request.Request(args.base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {akey}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            print("\n".join(sorted(m["id"] for m in json.load(r)["data"])))
        return
    if not (args.out and args.model and args.citizen_model):
        raise SystemExit("--out, --model and --citizen-model are required (dated IDs; see --list-models).")
    if "latest" in args.model or "latest" in args.citizen_model:
        raise SystemExit("Use dated model IDs, not -latest aliases.")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    results_path.write_text("")
    # Filtering keeps each case's index, and so its seed, the same as in the full run.
    selected = [(i, c) for i, c in enumerate(CASES[: args.limit]) if not args.user_lang or c[2] == args.user_lang]
    results, failed = [], []
    if args.hf_model:
        done, timings = run_cases_hf(selected, args, ckey)
        (out / "timing.jsonl").write_text("".join(json.dumps(t) + "\n" for t in timings))
    else:
        done = []
        for i, case in selected:
            try:
                done.append(run_case(i, case, args, akey, ckey))
            except RuntimeError as e:
                print(f"case {i:02d} FAILED: {e}", flush=True)
                failed.append(i)
    for r in done:
        i, case = r["case"], CASES[r["case"]]
        results.append(r)
        with results_path.open("a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_transcript(out / f"case{i:02d}_{case[0]}_{case[1]}_{case[2]}.txt", r)
        s = r["score"]
        print(f"case {i:02d} {case[1]:<10} {case[2]} {case[3]:<4} turns={r['turns']:<2} json={r['json_valid']!s:<5} "
              f"full={r['fully_correct']!s:<5} ok={len(s['correct'])} miss={len(s['missing'])} "
              f"wrong={len(s['wrong'])} guessed={len(s['guessed'])} na_filled={len(s['invented_na'])} clean={r['clean']!s:<5} reask={r['asked_again']} "
              f"na_asked={r['na_asked']} multi={r['multi_group_turns']} wrong_lang={r['wrong_language_turns']}",
              flush=True)
    n = len(results)
    if not n:
        return 1
    tot = {k: sum(len(r["score"][k]) for r in results)
           for k in ("correct", "missing", "wrong", "invented_na", "guessed")}
    applicable = sum(sum(v is not None for v in PROFILES[r["profile"]]["truth"].values()) for r in results)
    full = sum(r["fully_correct"] for r in results)
    clean = sum(r["clean"] for r in results)
    print(f"\n{n} cases ({len(failed)} failed: {failed}), {applicable} applicable fields: correct {tot['correct']}, "
          f"missing {tot['missing']}, wrong {tot['wrong']}, guessed (right but never stated) {tot['guessed']}, "
          f"filled when not applicable {tot['invented_na']}")
    print(f"fully correct {full}/{n} ({100 * full / n:.0f}%); clean dialog {clean}/{n} ({100 * clean / n:.0f}%); "
          f"valid JSON {sum(r['json_valid'] for r in results)}/{n}; finished {sum(r['finished'] for r in results)}/{n}; "
          f"mean assistant turns {sum(r['turns'] for r in results) / n:.1f}")
    qturns = sum(r["question_turns"] for r in results)
    multi = sum(r["multi_group_turns"] for r in results)
    partials = sum(r["partial_answers"] for r in results)
    print(f"re-ask: {sum(bool(r['asked_again']) for r in results)}/{n} dialogs; one-question compliance "
          f"{qturns - multi}/{qturns} turns; partial answers followed up {sum(r['partials_followed_up'] for r in results)}"
          f"/{partials}; wrong language in {sum(bool(r['wrong_language_turns']) for r in results)}/{n} dialogs; "
          f"non-applicable field asked in {sum(bool(r['na_asked']) for r in results)}/{n} dialogs")
    print(f"fully correct with lenient JSON (comments and trailing commas removed; diagnostic): "
          f"{sum(r['fully_correct_lenient_json'] for r in results)}/{n}")
    for model, (pt, ct) in usage.items():
        print(f"tokens used by {model}: {pt} prompt, {ct} completion")
    print("Directional only: 20 cases give roughly +-20 points of uncertainty, on the API-served model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
