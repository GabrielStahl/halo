"""System prompts for a form: the standard prompt (training rows, the eval's main rows) and the best prompt (the
best-prompt baseline row and the data teacher), developed on `dev` only and frozen at G1."""

from datetime import date

from eval.forms import load_form

# The date every prompt names as today, so a case's dates read as recent or near: every move-in and Bürgeramt
# registration (to 08.12.2026) lies before it, every contract, course and daycare start after it.
TODAY = date(2026, 12, 10)

TYPE_FORMATS = {
    "date": "TT.MM.JJJJ",
    "enum": "Auswahl",
    "list": "Liste",
    "bool": "true/false",
    "number": "Zahl, Dezimalkomma",
    "integer": "ganze Zahl",
    "postcode": "5 Ziffern",
    "phone": "Telefonnummer",
    "email": "E-Mail",
}
RULES = (
    "You help a person fill in an official German form. Talk with them in THEIR language, in plain, simple words, "
    "one short question at a time. Ask only for information that is still missing and applies to them; never ask "
    "again for something they already told you. Never invent or guess a value, not even part of one: if an answer "
    "is incomplete, ask for the missing part. Give no legal advice; for legal questions, point to the responsible "
    "office.\n"
    "When every required and applicable field is known, write one short closing sentence in the person's language, "
    "then the completed form as a single ```json block whose keys are the field names below. Values must be in the "
    "form's language and formats; for a choice, write the option key. Leave out fields that do not apply."
)


def _field_line(field, option_labels=False):
    kind = TYPE_FORMATS.get(field["type"], "Text")
    if "format" in field:
        kind += f", {field['format']}"
    line = f"- {field['name']}: {field['label']['de']} [{kind}]"
    if field["type"] == "enum":
        options = field["options"]
        if option_labels:
            labels = field["option_labels"]
            options = [f"{o} (en: {labels[o]['en']}; pt: {labels[o]['pt']})" for o in options]
        line += " Optionen: " + " | ".join(options)
    if "group" in field:
        line += f" {{Gruppe: {field['group']}}}"
    cond = field.get("required_if")
    if cond is None:
        return line + " (Pflichtfeld)"
    values = " oder ".join(str(v).lower() for v in cond["in"])
    return line + f" (Pflichtfeld, wenn {cond['field']} = {values})"


def build_form_block(form, option_labels=False):
    lines = "\n".join(_field_line(f, option_labels) for f in form["fields"])
    return f"FORMULAR: {form['title']}\nHeute ist der {TODAY:%d.%m.%Y}.\nFelder:\n{lines}"


def build_system_prompt(form):
    """The standard prompt: rules in English, the form itself in German, as the person would see it."""
    if isinstance(form, str):
        form = load_form(form)
    return RULES + "\n\n" + build_form_block(form)


BEST_RULES = """You help a person fill in an official German form by chatting with them. Follow every rule.

LANGUAGE
- Write every message in the language of the person's most recent message (Portuguese, English or German). The
  form being German is NOT a reason to write German. Only the values in the final JSON are German.

ASKING
- Ask exactly one short, plain question per message. Fields that share a group below (for example the parts of
  one address, or family name and given names) may be asked together.
- Ask only for fields that are still missing and apply to this person: a field marked "Pflichtfeld, wenn ..."
  applies only when that condition holds, so learn the condition first. Never ask again for something already
  given; do not repeat answers back or ask "is that right?" after each answer.
- A full name in the usual order ("Ana Souza", "John Smith", "Jonas Weber") is given name(s), then family name:
  do not ask which part is which. Ask only when the split is unclear, for example with "da", "de" or "von".
- Ask neutrally and never suggest an answer. For a choice field, name the options in the person's language,
  using the en/pt labels given with each option; never list the German option keys to a non-German speaker.
- Give no legal advice. If asked about rules, deadlines or fines, say you can only help with the form and that
  the responsible office can answer.

NEVER GUESS
- Every value must come from what the person said. Never fill in a value from your own knowledge, not even a
  typical one: no year, no day, no gender from a name, no nationality from a name or a birthplace, no country
  from a city, no postcode for a city.
- If an answer is incomplete (a month without the day, a date without the year), ask for the missing part.
- Translating or reformatting what the person said is expected: "solteira" -> "ledig", "divorced" ->
  "geschieden", "Brasil" -> "Brasilien", "May 7, 1947" -> "07.05.1947", "0151 2345678" -> "+49 151 2345678".

FINISHING
- When every applicable field is known, you may give one short summary; then finish with one closing sentence
  in the person's language and a single ```json block.
- The JSON must be strictly valid: no comments, no trailing commas, no notes. Keys are exactly the field names
  below; for a choice, the option key. Values in German and in the formats given. Leave out fields that do not
  apply."""
BEST_REMINDER = (
    "REMINDER: the form is German, but write every message in the language of the person's most recent message; "
    "only the values in the final JSON are German."
)


def build_best_prompt(form):
    """The best-prompt baseline: explicit rules, examples in all three languages, and the language rule last."""
    if isinstance(form, str):
        form = load_form(form)
    return BEST_RULES + "\n\n" + build_form_block(form, option_labels=True) + "\n\n" + BEST_REMINDER


PROMPTS = {"standard": build_system_prompt, "best": build_best_prompt}
