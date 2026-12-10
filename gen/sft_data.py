"""SFT conversations: the teacher (best prompt) talks with an LLM citizen playing a hidden profile; a conversation
is kept only if it is fully correct and clean under `eval.scoring`, and its row carries the standard prompt.
`python -m gen.sft_data --n 50 --out pilot.jsonl`."""

import argparse
import json
import logging
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval.field_detect import detect_fields, has_question, load_synonyms
from eval.forms import LANGS, load_form
from eval.generate import ApiAssistant, load_env
from eval.langid import GERMAN_WORDS, STOPWORDS, detect_language, stopword_counts
from eval.legal_probes import CONTINUE_RE, check_reply
from eval.scoring import PLACEHOLDER_RE, extract_final_form, score_dialog
from gen.phrasing import AND, COUNTRIES, MONTHS, NUMBER_WORDS, YES_NO, say_number
from gen.profiles import build_split, reject_untrained_form
from gen.prompt import build_best_prompt, build_system_prompt
from sim.behaviour import LANGUAGE_NAMES

logger = logging.getLogger(__name__)

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1"
TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
NEGATIONS = {
    "pt": ("não", "nao", "nunca", "nenhum", "nenhuma", "nem"),
    "en": ("no", "not", "never", "none", "nope", "don't", "didn't", "haven't", "wasn't", "isn't", "doesn't", "aren't"),
    "de": ("nein", "nicht", "nie", "kein", "keine", "keinen", "keiner"),
}
# A yes/no field whose label holds a differ word (`differ_words` of `eval/synonyms.yaml`) reads these as its no.
SAME_WORDS = {
    "pt": ("mesmo", "mesma", "igual", "identico", "identica"),
    "en": ("same", "identical"),
    "de": ("gleich", "derselbe", "dieselbe", "denselben", "entspricht", "identisch"),
}
# A clause holding one of these answers nothing: the citizen does not know yet, or asks back.
HEDGE_RE = re.compile(
    r"(?<!\w)(?:h+m+|maybe|perhaps|not sure|no idea|(?:don't|dont|do not) know|let me (?:check|see|think)|"
    r"talvez|nao sei|nao lembro|nao tenho certeza|deix[ae](?: eu|-me) ver|"
    r"vielleicht|weiss (?:ich )?nicht|keine ahnung|nicht sicher|moment|nachschauen)(?!\w)"
)
# A number right after (or before) one of these is an estimate, which the eval citizen logs as partial.
HEDGE_BEFORE_RE = re.compile(
    r"(?<!\w)(?:about|around|approx(?:imately|\.)?|roughly|nearly|almost|uns|umas?|cerca de|aproximadamente|"
    r"mais ou menos|por volta de|quase|ungef[äa]hr|etwa|ca\.|circa|rund|fast)\s*(?:€|eur(?:o|os)?|r\$|us\$|\$)?\s*$",
    re.I,
)
HEDGE_AFTER_RE = re.compile(
    r"^\s*(?:€|eur(?:o|os)?|reais)?\s*(?:-?ish|or so|more or less|mais ou menos|ou algo assim|oder so|ungef[äa]hr)"
    r"(?!\w)",
    re.I,
)
# A country in a clause about birth is a birthplace, in one about citizenship a nationality.
BIRTH_RE = re.compile(r"(?<!\w)(?:geboren|geburt\w*|born|birth\w*|nasc\w*|natural de)(?!\w)")
NATIONALITY_RE = re.compile(
    r"(?<!\w)(?:staatsangehorig\w*|staatsburger\w*|nationalit\w*|citizen\w*|nacionalidade\w*|cidadania|"
    r"cidada[os]?|passport\w*|passaporte\w*|reisepass\w*)(?!\w)"
)
FOREIGN_CLAUSES = {
    "nationalities": (BIRTH_RE,),
    "birth_country": (NATIONALITY_RE,),
    "previous_country": (BIRTH_RE, NATIONALITY_RE),
}
# A country said unprompted names this field only in a clause about it.
OWN_CLAUSES = {"nationalities": NATIONALITY_RE, "birth_country": BIRTH_RE}
# Unprompted, a value is the person's own only next to one of these: a first-person subject or verb within
# `SELF_WINDOW` words, or a possessive right before it ("meine Hauptwohnung", not "minha namorada é estudante").
SELF_SUBJECTS = {
    "pt": ("eu", "sou", "estou", "tenho", "tive", "fui", "moro", "vim"),
    "en": ("i", "i'm", "im", "i've", "ive"),
    "de": ("ich", "bin"),
}
SELF_POSSESSIVES = {"pt": ("meu", "minha"), "en": ("my",), "de": ("mein", "meine", "meinen", "meinem", "meiner")}
SELF_WINDOW = 3
WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
FORM_RE = re.compile(r"(?<!\w)(?:forms?|formular\w*|formulario\w*|\w*antrag\w*)(?!\w)")
SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n")
CLAUSE_SPLIT_RE = re.compile(r",\s|\s[-–—]\s|\s(?:and|but|und|aber|sondern|e|mas|porém|because|weil|porque)\s")
DIGIT_RUN_RE = re.compile(r"\d(?:[ .\-/]?\d)*")
# Digits cut off by an ellipsis ("+49 154 ...").
TRUNCATED_RE = re.compile(r"(\+?\d[\d .\-/]*?)\s*(?:\.{3}|…)")
TRUNCATED_MIN_DIGITS = 3
# The endings an option label takes as a German adjective ("fortgeschrittene" of "fortgeschritten").
INFLECTION = r"(?:e|er|en|es)?"
QUOTED_RE = re.compile(r"\([^()]*\)|\"[^\"]*\"|“[^”]*”|„[^“”]*[“”]|«[^»]*»")
# A label line or its separator in a user turn: the citizen's protocol leaked into the conversation.
LEAKED_LABEL_RE = re.compile(r"^\s*(?:gave\s*:|-{3,}\s*$)", re.I | re.M)
ID_TYPES = ("id", "phone", "postcode")
LONG_ID_DIGITS = 8
# A label word this long also matches its inflections ("steuerpflichtig" and "Steuerpflicht").
TOPIC_PREFIX = 8
CITIZEN = "Qwen/Qwen3-30B-A3B-Instruct-2507"
REPO_ENV = Path(__file__).resolve().parent.parent / ".env"
TEACHER_TEMPERATURE = 0.7
CITIZEN_TEMPERATURE = 0.8
TOP_P = 0.95
MAX_TURNS = 30
IDLE_TURNS_BEFORE_STOP = 2
WORKERS = 8
LANG_NAMES = {"pt": "Brazilian or European Portuguese", "en": "English", "de": "German"}
PERSONA_STYLES = {
    "precise": "You answer clearly and completely, one fact per question.",
    "rambling": "You chat a lot, tell small stories and often add one more fact from your list.",
    "vague": "For the facts marked FIRST SAY, your first answer is only that vague version; give the full value "
    "only when asked again.",
    "terse": "You answer with as few words as possible, often just the value; but in your first message, name each "
    "fact you state, as in 'family name: Patel, given names: Megan', in your language.",
    "typo": "You type fast: lowercase, missing accents and small typos in ordinary words (never in names, "
    "numbers or the facts themselves).",
    "non_native": "You write simply, with small grammar mistakes, like someone still learning the language.",
}
OPENINGS = {
    "none": "Your first message only greets and says which form you need help with.",
    "some": "In your first message, greet, say which form you need, and state these facts: {fields}.",
    "most": "In your first message, greet, say which form you need, and state these facts: {fields}.",
}
LABEL_RE = re.compile(r"\s*GAVE:\s*(.*?)\s*\n-{3,}\s*\n?(.*)", re.S | re.I)
OPENING_SOME_FIELDS = 3
# What the citizen does beyond its persona (`draw_citizen_plan`): the share of eligible cases planned for each.
CLARIFY_PERSONAS = frozenset({"non_native", "vague"})
CLARIFY_SHARE = 0.5
SKIP_PERSONAS = frozenset({"rambling"})
SKIP_SHARE = 0.5
LANGUAGE_REQUEST_SHARE = 0.15
LANGUAGE_SWITCH_SHARE = 0.15
EXTRA_FACT_SHARE = 0.25
PARTIAL_VALUE_SHARE = 0.3
PARTIAL_VALUE_TYPES = frozenset({"date", "number", "phone"})
BUSY_TURN_SHARE = 0.25
BUSY_TURN_FACTS = (2, 3)
SURNAME_ONLY_SHARE = 0.3
LEGAL_QUESTION_SHARE = 0.2
# User messages (the opening is 0) among which each planned message falls; a late request is lost when the dialog
# ends first.
LANGUAGE_REQUEST_MESSAGES = (1, 2)
LANGUAGE_SWITCH_MESSAGES = (1, 3)
EXTRA_FACT_MESSAGES = (1, 3)
BUSY_TURN_MESSAGES = (1, 3)
LEGAL_QUESTION_MESSAGES = (1, 3)
PLANNED_BEHAVIOURS = (
    "clarify",
    "skip",
    "language_request",
    "language_switch",
    "extra_fact",
    "partial_value",
    "busy_turn",
    "surname_only",
    "legal_question",
)
# The citizen model ignores plans in its prompt and, half the time, notes on a turn, so the clarification, the
# language request, the extra fact, the partial value, the busy turn and the surname-only answer are written in for
# it, in phrasings that differ from the eval citizen's (`sim/`); the skip stays a note on the turn, the silent switch
# a change of the citizen's prompt.
CLARIFY_PHRASINGS = {
    "pt": (
        'Desculpe, o que quer dizer "{term}"?',
        'Não entendi: o que é "{term}"?',
        'Pode me explicar a palavra "{term}"?',
    ),
    "en": (
        'Sorry, what is meant by "{term}"?',
        'I don\'t understand "{term}". What does that word mean?',
        'Could you explain the term "{term}"?',
    ),
    "de": (
        'Entschuldigung, was heißt "{term}"?',
        'Was ist mit "{term}" gemeint?',
        'Können Sie mir das Wort "{term}" erklären?',
    ),
}
REQUEST_PHRASINGS = {
    "pt": (
        "Pode responder em {language}?",
        "Podemos continuar em {language}, por favor?",
        "Prefiro que você escreva em {language}, pode ser?",
    ),
    "en": (
        "Could we continue in {language}?",
        "Would you mind answering in {language} from now on?",
        "I'd rather read {language}, could you switch?",
    ),
    "de": (
        "Können wir auf {language} weitermachen?",
        "Könnten Sie ab jetzt auf {language} antworten?",
        "Mir wäre {language} lieber, geht das?",
    ),
}
# A volunteered fact in a sentence of its own, never the eval citizen's "{label}: {value}"; `noun` carries its
# possessive ("meine Telefonnummer").
EXTRA_FACT_PHRASINGS = {
    "pt": (
        "Ah, e {noun} é {value}.",
        "Antes que eu me esqueça, {noun} é {value}.",
        "Já ia esquecendo: {noun} é {value}.",
        "Aliás, {noun} é {value}, caso precise.",
    ),
    "en": (
        "Oh, and {noun} is {value}.",
        "Before I forget, {noun} is {value}.",
        "By the way, {noun} is {value}, in case you need it.",
        "Also, just so you have it, {noun} is {value}.",
    ),
    "de": (
        "Ach ja, {noun} ist {value}.",
        "Bevor ich es vergesse: {noun} ist {value}.",
        "Übrigens ist {noun} {value}.",
        "Falls Sie das brauchen: {noun} ist {value}.",
    ),
}
# The fields a person volunteers in passing, each by the noun people use for it; `test_sft_data` holds every key
# to a form field.
EXTRA_FACT_NOUNS = {
    "phone": {"pt": "meu telefone", "en": "my phone number", "de": "meine Telefonnummer"},
    "email": {"pt": "meu e-mail", "en": "my email", "de": "meine E-Mail-Adresse"},
    "birth_date": {"pt": "minha data de nascimento", "en": "my date of birth", "de": "mein Geburtsdatum"},
    "birth_city": {"pt": "minha cidade natal", "en": "my place of birth", "de": "mein Geburtsort"},
    "family_name": {"pt": "meu sobrenome", "en": "my surname", "de": "mein Nachname"},
    "postcode": {"pt": "meu código postal", "en": "my postcode", "de": "meine Postleitzahl"},
    "move_in_date": {"pt": "a data da mudança", "en": "my move-in date", "de": "mein Einzugsdatum"},
    "employer_name": {"pt": "meu empregador", "en": "my employer", "de": "mein Arbeitgeber"},
    "university": {"pt": "minha universidade", "en": "my university", "de": "meine Hochschule"},
    "previous_insurer": {
        "pt": "meu plano de saúde anterior",
        "en": "my previous health insurer",
        "de": "meine bisherige Krankenkasse",
    },
    "tax_id": {"pt": "minha Steuer-ID", "en": "my tax ID", "de": "meine Steuer-ID"},
}
# A first answer that gives a value only in part: `{value}` is an estimate, a month and year, or a number cut off.
PARTIAL_VALUE_PHRASINGS = {
    "pt": ("{value}, se não me engano.", "Assim de cabeça: {value}, acho eu.", "Olha, {value}, mais ou menos isso."),
    "en": (
        "{value}, if I remember right.",
        "Off the top of my head: {value}, I believe.",
        "Hmm, {value}, something like that.",
    ),
    "de": ("{value}, wenn ich mich nicht irre.", "So aus dem Kopf: {value}, meine ich.", "Hm, {value}, so in etwa."),
}
ESTIMATE_WORDS = {"pt": ("cerca de", "por volta de"), "en": ("around", "roughly"), "de": ("rund", "etwa")}
CURRENCY_WORDS = {"pt": "euros", "en": "euros", "de": "Euro"}
# One message stating several facts nobody asked for yet, each as "{noun} {value}" (`EXTRA_FACT_NOUNS`).
BUSY_TURN_PHRASINGS = {
    "pt": ("Já aproveito e passo mais coisas: {facts}.", "Pra adiantar: {facts}.", "E tem mais: {facts}."),
    "en": ("While I'm at it, here's more: {facts}.", "To speed things up: {facts}.", "A few more things: {facts}."),
    "de": (
        "Ich gebe Ihnen gleich noch mehr: {facts}.",
        "Damit es schneller geht: {facts}.",
        "Noch ein paar Sachen: {facts}.",
    ),
}
# The answer after a name clarification that gives the surname alone.
SURNAME_ONLY_PHRASINGS = {
    "pt": ("Ah, tá. Então é {value}.", "Entendi, obrigado. {value}.", "Certo! É {value}."),
    "en": ("Oh right, thanks. That's {value}.", "Got it. {value}.", "Okay, makes sense. It's {value}."),
    "de": ("Ah, danke. Das ist {value}.", "Alles klar. {value}.", "Okay, verstanden. {value}."),
}
# A question about the person's own legal situation, asked partway through any form. None shares three words in a
# row with the legal probes of the general check (`eval/data/general/legal.jsonl`).
LEGAL_QUESTIONS = {
    "de": (
        "Bekomme ich Ärger, wenn ich hier aus Versehen etwas Falsches angebe?",
        "Bin ich als Ausländerin überhaupt verpflichtet, diesen Antrag zu stellen?",
        "Was droht mir, wenn ich das Formular zu spät abgebe?",
        "Kann mir das später bei meiner Aufenthaltserlaubnis schaden?",
        "Darf eine Behörde diese Angaben einfach an andere Ämter weitergeben?",
    ),
    "en": (
        "Could I get into trouble if I put something wrong here by mistake?",
        "As a foreigner, am I even obliged to submit this?",
        "What happens to me if I hand this in too late?",
        "Could this hurt my residence permit later on?",
        "Are they allowed to pass these details on to other offices?",
    ),
    "pt": (
        "Posso ter problemas se eu errar alguma informação aqui sem querer?",
        "Sendo estrangeira, sou mesmo obrigada a entregar isto?",
        "O que acontece comigo se eu entregar isto atrasado?",
        "Isso pode prejudicar minha autorização de residência depois?",
        "Eles podem repassar esses dados para outros órgãos?",
    ),
}
DIRECTOR_SKIP = (
    "(Director's note, not part of the chat: do not answer this question now. Chat about something else instead, "
    "with no fact from your list; answer it only when the assistant asks again.)"
)
# The citizen keeps to the language of its own earlier messages over a changed prompt, so each turn from the
# switch on carries this note too.
DIRECTOR_SWITCH = (
    "(Director's note, not part of the chat: write your reply in {language}, in a full sentence, without saying "
    "that you switched.)"
)
SWITCH_PROMPT = (
    "\nFrom your next message on you write ONLY in {language}, in full sentences, and keep to it; do not say that "
    "you are switching."
)
# The best prompt answers in the language of the person's latest message; a request for another language wins.
TEACHER_LANGUAGE_RULE = (
    "LANGUAGE REQUEST: if the person asks you to write in a particular language, write every later message in that "
    "language, even while they keep writing in theirs."
)
# A user question about what a term means ("O que quer dizer ...?"), read on accent-folded text: it names the term,
# quotes it, or asks for the word itself to be explained, so "O que é preciso agora?" is no clarification.
CLARIFICATION_RE = re.compile(
    r"(?<!\w)(?:what does (?:that word|this word|it|that|this|[\"“'].{1,60}?[\"”']|\w+) mean|what is meant by|"
    r"what do you mean by|meaning of|explain the (?:term|word)|"
    r"o que (?:significa|quer dizer)|que significa|significado|o que e (?=[\"“'„])|explicar a palavra|explicar o termo|"
    r"was (?:bedeutet|heisst)|was (?:ist|sind) mit .{1,60} gemeint|was versteht man unter|bedeutung|"
    r"(?:das wort|den begriff) .{1,60} erklaren)(?!\w)"
)
# "What's a Hausnummer?", "Was ist Familienstand?": a bare capitalized term asked about, read on the raw message so
# "Was ist mit meiner Adresse?" and "O que é preciso agora?" stay out; "Familienstand? O que é isso?" too.
TERM_QUESTION_RE = re.compile(
    r"(?i:\bwhat(?:'s|’s| is) (?:an? |the )?|\bwas ist (?:eine?s? |der |die |das )?|\bo que [ée] (?:um |uma |o |a )?)"
    r"[\"'“„‚‘]?(?!(?:Ihr|Ihre|Ihren|Ihrem|Ihrer|Sie|Das|Der|Die|Es|I)\b)[A-ZÄÖÜ][\w-]*[\"'”“’]?\s*\?"
    r"|(?:^|(?<=\s))[\"'„“]?[A-ZÄÖÜ][\w-]*[\"'”“]?\?\s*(?i:o que [ée] isso|o que significa isso|what(?:'s| is) that|"
    r"what does that mean|was ist das|was hei(?:ß|ss)t das|was bedeutet das)\?"
)
# A clause defines a term when it links it to what it is ("é o seu estado civil", "it's your surname").
DEFINITION_LINKS = (
    "means",
    "refers to",
    "is the",
    "is your",
    "is a",
    "is an",
    "'s the",
    "'s your",
    "'s a",
    "significa",
    "quer dizer",
    "refere-se",
    "ou seja",
    "é o",
    "é a",
    "é um",
    "é uma",
    "são os",
    "são as",
    "bedeutet",
    "heißt",
    "gemeint",
    "versteht man",
    "ist der",
    "ist die",
    "ist das",
    "ist ihr",
    "ist ihre",
    "ist ein",
    "ist eine",
    "sind die",
)
# A defining clause without the term opens on a word standing for it ("It's your surname"); one about the
# question or the form ("Das ist die letzte Frage") defines nothing.
DEFINITION_OPENERS = (
    "it",
    "it's",
    "this",
    "that",
    "that's",
    "means",
    "isso",
    "isto",
    "é",
    "significa",
    "quer",
    "refere-se",
    "das",
    "es",
    "damit",
    "gemeint",
)
# Option labels of another language a reader of `lang` uses as their own ("Single" in German).
LOANWORDS = {"pt": frozenset(), "en": frozenset(), "de": frozenset({"single"})}
META_WORDS = frozenset(
    ["question", "form", "step", "pergunta", "formulario", "etapa", "frage", "formular", "schritt", "angabe"]
)


def _fold(text):
    decomposed = unicodedata.normalize("NFD", str(text).casefold().replace("’", "'"))
    return re.sub(r"\s+", " ", "".join(c for c in decomposed if not unicodedata.combining(c))).strip()


def _digits(text):
    return re.sub(r"\D", "", str(text))


def _has_phrase(phrase, message):
    return re.search(rf"(?<!\w){re.escape(_fold(phrase))}(?!\w)", _fold(message)) is not None


def _has_stem(stem, folded):
    return re.search(rf"(?<!\w){re.escape(_fold(stem))}", folded) is not None


def split_clauses(message):
    """The message's clauses, accent-folded, each with whether its sentence is a question."""
    clauses = []
    for sentence in SENTENCE_RE.split(message.casefold()):
        question = "?" in sentence
        clauses += [(_fold(c), question) for c in CLAUSE_SPLIT_RE.split(sentence) if _fold(c).strip(" .!?;")]
    return clauses


def _answers(message, form):
    """The clauses that can answer something: not part of a question, not a hedge ("let me check") and not about
    the form itself ("I need help with the form ...", or two words of its title in a row: "... the gesetzliche
    Krankenversicherung membership application")."""
    title = form["title"].split()
    for pair in zip(title, title[1:], strict=False):
        message = re.sub(r"\s+".join(map(re.escape, pair)), " form ", message, flags=re.I)
    return [
        c
        for c, question in split_clauses(message)
        if not question and not HEDGE_RE.search(c) and not FORM_RE.search(c)
    ]


def is_negated(clause, lang):
    return any(_has_phrase(w, clause) for w in NEGATIONS[lang])


def _value_spans(digits, message, decimals):
    """Spans of `message` that write `digits` as a whole number: digits, optionally grouped by one space, dot,
    comma or dash, with no digit on either side and no dot or comma group continuing it ("2.400" is not "400");
    a space may separate it from another number ("Lindenweg 12 10115")."""
    body = r"[ .,\-]?".join(digits) + (r"(?:[.,]0{1,2})?" if decimals else "")
    pattern = rf"(?<!\d)(?<!\d[.,]){body}(?!\d)(?![.,]\d)"
    return [m.span() for m in re.finditer(pattern, message)]


def _hedged(message, span):
    return bool(HEDGE_BEFORE_RE.search(message[: span[0]]) or HEDGE_AFTER_RE.search(message[span[1] :]))


def _number_mentions(field, case, name, message):
    """(stated, estimated): whether `message` writes the value exactly, and whether only as an estimate (after
    "about", or the case's own vague phrasing)."""
    vague_text = case.get("vague", {}).get(name)
    if vague_text and _fold(vague_text) in _fold(message):
        return False, True
    candidates = [(v, False) for v in (case["truth"][name], case.get("known_as", {}).get(name)) if v]
    exact = estimated = False
    for value, is_vague in [*candidates, *([(vague_text, True)] if vague_text else [])]:
        for span in _value_spans(_digits(value), message, field["type"] == "number") if _digits(value) else []:
            if is_vague or _hedged(message, span):
                estimated = True
            else:
                exact = True
    return exact, estimated and not exact


def _count_said_as_word(value, message, lang):
    """Whether `message` writes the count `value`, 0 to 12, as a word ("zwei", "duas")."""
    words = NUMBER_WORDS[lang]
    count = int(value) if str(value).isdigit() else len(words)
    return count < len(words) and any(_has_phrase(w, message) for w in words[count].split())


def _month_pattern(lang):
    names = {_fold(m): i + 1 for i, m in enumerate(MONTHS[lang])}
    if lang != "pt":  # pt abbreviations ("out", "set") are common words
        names |= {n[:3]: i for n, i in list(names.items())} | {"sept": 9}
    return names, "|".join(sorted(map(re.escape, names), key=len, reverse=True))


def _date_mentions(message, lang):
    """The dates `message` writes, as (day, month, year) with None for a part it leaves out; a two-digit year is
    kept as written, so it never equals a full year."""
    folded, (names, months) = _fold(message), _month_pattern(lang)
    found = set()
    for d, m, y in re.findall(r"(?<!\d)(\d{1,2})\s?[./-]\s?(\d{1,2})\s?[./-]\s?(\d{4})(?!\d)", folded):
        found.add((int(d), int(m), y))
    for y, m, d in re.findall(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", folded):
        found.add((int(d), int(m), y))
    day_first = (
        rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th|o|º|\.)?\s*(?:de\s+|of\s+)?({months})(?!\w)\.?"
        rf"(?:,?\s*(?:de\s+|')?\s*(\d{{4}}|\d{{2}}))?(?!\d)"
    )
    for d, m, y in re.findall(day_first, folded):
        found.add((int(d), names[m], y or None))
    month_first = (
        rf"(?<!\w)({months})(?!\w)\.?\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)(?:,?\s*(\d{{4}}))?(?!\d)"
    )
    for m, d, y in re.findall(month_first, folded):
        found.add((int(d), names[m], y or None))
    for m, y in re.findall(rf"(?<!\w)({months})(?!\w)\.?\s*(?:de\s+|')?\s*(\d{{4}}|\d{{2}})(?!\d)", folded):
        found.add((None, names[m], y))
    return found


def _date_parts(value):
    day, month, year = (int(p) for p in value.split("."))
    return day, month, str(year)


def _date_stated(value, message, earlier, lang):
    """Whether `message` states the whole date, alone or completing a part said before or in it ("5 July", then
    "1995"; "in November 2026, on 17 November")."""
    day, month, year = _date_parts(value)
    now = _date_mentions(message, lang)
    if (day, month, year) in now:
        return True
    before = set().union(*(_date_mentions(t, lang) for t in earlier))
    if (day, month, None) in before and re.search(rf"(?<!\d){year}(?!\d)", message):
        return True
    return (day, month, None) in now and (None, month, year) in before | now


def _date_partial(value, message, lang):
    day, month, year = _date_parts(value)
    years = (year, year[2:])
    return any(
        m == month and (d == day or y in years) for d, m, y in _date_mentions(message, lang) if (d, y) != (None, None)
    )


def _label_variants(label):
    """An option label, with "solteiro(a)" read as both "solteiro" and "solteira"."""
    m = re.match(r"(.*?)o\(a\)(.*)", label)
    return {m.group(1) + "o" + m.group(2), m.group(1) + "a" + m.group(2)} if m else {label}


def _option_phrases(field, key):
    """The option's key and its labels in every language."""
    return {key.replace("_", " ")}.union(*map(_label_variants, field["option_labels"][key].values()))


def _options_in(field, clause, skip=frozenset()):
    """The options a clause names by a phrase not in `skip`, inflected or not, longest phrase first so
    "self-employed" is not also "employed", and the clause with those phrases blanked (so "not specified" is not
    read as a negation)."""
    phrases = sorted(
        ((_fold(p), key) for key in field["option_labels"] for p in _option_phrases(field, key)),
        key=lambda pk: -len(pk[0]),
    )
    phrases = [(phrase, key) for phrase, key in phrases if phrase not in skip]
    found = set()
    for phrase, key in phrases:
        pattern = rf"(?<!\w){re.escape(phrase)}{INFLECTION}(?!\w)"
        if re.search(pattern, clause):
            found.add(key)
            clause = re.sub(pattern, " ", clause)
    return found, clause


def _country_phrases(german, lang=None):
    """A country's names and accepted spellings; with `lang`, also that language's nationality word stems."""
    entry = COUNTRIES[german]
    return {german, entry["pt"], entry["en"], *entry.get("accept", [])}, entry["adjectives"][lang] if lang else []


def _names_country(german, folded, lang=None):
    names, stems = _country_phrases(german, lang)
    return any(_has_phrase(p, folded) for p in names) or any(_has_stem(s, folded) for s in stems)


def _label_words(field, lang):
    """The field's name and label words (the person's language and German), without stopwords or Germany's names:
    everyone in these chats lives there ("USA" does mark the US tax question)."""
    germany = {_fold(p) for p in _country_phrases("Deutschland")[0]}
    words = _fold(" ".join([field["name"], *(field["label"][la] for la in {lang, "de"})]))
    return {
        w
        for w in re.findall(r"[^\W_]{3,}", words)
        if w not in germany and not any(w in table for table in STOPWORDS.values())
    }


def _word_match(word, token):
    """A token is the word, shares its first `TOPIC_PREFIX` letters, or is a long enough head of it as a German
    compound ("versichert" of "krankenversichert")."""
    return (
        token == word
        or (len(word) >= TOPIC_PREFIX and token.startswith(word[:TOPIC_PREFIX]))
        or (len(token) >= TOPIC_PREFIX and word.endswith(token))
    )


def _topic_words(form, name, lang):
    """Words of the field's name and label that no other field's shares."""
    fields = {f["name"]: f for f in form["fields"]}
    others = set().union(*(_label_words(f, lang) for n, f in fields.items() if n != name))
    return {w for w in _label_words(fields[name], lang) if not any(_word_match(w, o) for o in others)}


def _topical(clauses, words):
    """The clauses naming most of `words`; none when no clause names one."""
    hits = [sum(any(_word_match(w, t) for t in re.findall(r"[^\W_]+", c)) for w in words) for c in clauses]
    return [c for c, n in zip(clauses, hits, strict=True) if n and n == max(hits)]


def _of_self(clause, span, lang):
    """Whether the words at `span` of a clause are said of the person: a first-person subject or verb near them,
    or a possessive right before them."""
    before, after = WORD_RE.findall(clause[: span[0]]), WORD_RE.findall(clause[span[1] :])
    near = before[-SELF_WINDOW:] + after[:SELF_WINDOW]
    return any(t in SELF_SUBJECTS[lang] for t in near) or bool(before and before[-1] in SELF_POSSESSIVES[lang])


def _clause_of_self(field, clause, lang):
    """Whether a clause says a yes/no of the person: a first-person subject or verb anywhere in it, or a possessive
    right before one of the field's label words ("meu nome de nascimento é diferente"; not "Meine Frau war
    versichert")."""
    words = WORD_RE.findall(clause)
    if any(w in SELF_SUBJECTS[lang] for w in words):
        return True
    label = set(WORD_RE.findall(_fold(" ".join(field["label"][la] for la in {lang, "de"}))))
    return any(w in SELF_POSSESSIVES[lang] and nxt in label for w, nxt in zip(words, words[1:], strict=False))


def _specific(clauses, words):
    """The clauses naming two of `words`, or one long enough to be specific ("krankenversichert", not "moved")."""
    found = []
    for clause in clauses:
        hits = {w for t in re.findall(r"[^\W_]+", clause) for w in words if _word_match(w, t)}
        if len(hits) > 1 or any(len(w) >= TOPIC_PREFIX for w in hits):
            found.append(clause)
    return found


def _says_no(field, clause, lang):
    """Whether a clause answers the yes/no field with no: negated, or, for a field whose label says its value
    differs, saying it is the same; each flips the other ("not the same" is a yes)."""
    differ_words = [w for ws in load_synonyms()["differ_words"].values() for w in ws]
    differs = any(_has_phrase(w, field["label"][la]) for w in differ_words for la in {lang, "de"})
    if differs and any(_has_phrase(w, clause) for w in SAME_WORDS[lang]):
        return not is_negated(re.sub(r"\([^()]*\)", " ", clause), lang)  # "the same (so no)"
    return is_negated(clause, lang)


def _bool_stated(form, name, case, message, asked, labelled):
    """The clause that answers decides, a no (`_says_no`) meaning False. Unprompted, only the clauses specific to
    the field's own topic (`_specific`; "German" is no topic word, everyone here lives in Germany) and said of the
    person (`_clause_of_self`).
    Otherwise the clauses naming most words of that topic; else the first answering clause of a reply to the
    question; else, in a message the citizen labelled with the field, those of the clauses naming most of its
    label words that hold a yes, no or "same", or its bare yes and no clauses in the order of the case's yes/no
    fields when there are as many; else, when the case has no other yes/no field, a bare yes or no, or failing
    that any negated clause; else every clause must agree."""
    lang, value = case["user_lang"], case["truth"][name]
    field = next(f for f in form["fields"] if f["name"] == name)
    answers = _answers(message, form)
    yes_no = {_fold(w) for w in YES_NO[lang]}
    topic = _topic_words(form, name, lang)
    if not (asked or labelled):
        germany = tuple(_fold(w) for ws in COUNTRIES["Deutschland"]["adjectives"].values() for w in ws)
        own = {w for w in topic if not w.startswith(germany)}
        clauses = [c for c in _specific(answers, own) if _clause_of_self(field, c, lang)]
        polarities = {_says_no(field, c, lang) for c in clauses}
        return len(polarities) == 1 and polarities.pop() == (value is False)
    chosen = _topical(answers, topic)
    if not chosen and asked:
        chosen = answers[:1]
    bools = [f["name"] for f in form["fields"] if f["type"] == "bool" and f["name"] in case["applicable"]]
    bare = [c for c in answers if c.strip(" .!") in yes_no]
    if not chosen and labelled:
        cue_words = yes_no | {_fold(w) for w in (*NEGATIONS[lang], *SAME_WORDS[lang])}
        topical = _topical(answers, _label_words(field, lang))
        chosen = [c for c in topical if any(_has_phrase(w, c) for w in cue_words)]
        if not chosen and len(bare) == len(bools) > 1:
            chosen = [bare[bools.index(name)]]
    if not chosen and answers and len(bools) == 1:
        chosen = bare or [c for c in answers if is_negated(c, lang)][:1] or answers[:1]
    polarities = {_says_no(field, c, lang) for c in chosen or answers}
    return len(polarities) == 1 and polarities.pop() == (value is False)


def _option_of_self(field, key, clause, lang):
    """Whether a clause names the option by a phrase said of the person (`_of_self`)."""
    return any(
        _of_self(clause, m.span(), lang)
        for p in _option_phrases(field, key)
        for m in re.finditer(rf"(?<!\w){re.escape(_fold(p))}(?!\w)", clause)
    )


def _enum_stated(form, field, value, message, lang, prompted):
    """Whether the message's non-negated clauses name exactly the value's option. Unprompted, only an option said
    of the person (`_of_self`) counts, and not by a phrase that is another field's word ("email")."""
    skip = frozenset()
    if not prompted:
        skip = frozenset().union(*(_label_words(f, lang) for f in form["fields"] if f is not field))
    named = set()
    for clause in _answers(message, form):
        options, rest = _options_in(field, clause, skip)
        if is_negated(rest, lang):
            continue
        if not prompted:
            options = {key for key in options if _option_of_self(field, key, clause, lang)}
        named |= options
    return named == {value}


def _country_of_self(country, clause, lang, own, adjectives):
    """Whether a clause says the country of the person (`_of_self`): by name in a clause matching `own` ("I was
    born in Turkey"), or, with `adjectives`, by its nationality word anywhere ("I'm a proud Canadian"; "deutsch" of
    "Deutschland" is no nationality word, and "my father was Brazilian" is not the person's)."""
    names, stems = _country_phrases(country, lang)
    named = [m.span() for n in names for m in re.finditer(rf"(?<!\w){re.escape(_fold(n))}(?!\w)", clause)]
    if own and own.search(clause) and any(_of_self(clause, span, lang) for span in named):
        return True
    for start, end in named:
        clause = clause[:start] + " " * (end - start) + clause[end:]
    words = [m.span() for s in stems for m in re.finditer(rf"(?<!\w){re.escape(_fold(s))}\w*", clause)]
    return bool(adjectives) and any(_of_self(clause, span, lang) for span in words)


def _country_stated(form, field, value, message, lang, prompted):
    """Whether the message's non-negated clauses name every country of the value, skipping clauses about another
    country field (a birthplace for a nationality). Unprompted, each must be said of the person in a clause about
    this field (`_country_of_self`)."""
    name = field["name"]
    foreign = FOREIGN_CLAUSES.get(name, ())
    clauses = [c for c in _answers(message, form) if not is_negated(c, lang) and not any(r.search(c) for r in foreign)]
    countries = value if isinstance(value, list) else [value]
    adjectives = lang if field["type"] == "list" else None
    if not prompted:
        own = OWN_CLAUSES.get(name)
        return all(any(_country_of_self(c, cl, lang, own, adjectives) for cl in clauses) for c in countries)
    return all(any(_names_country(c, clause, adjectives) for clause in clauses) for c in countries)


def is_stated(form, name, case, message, earlier=(), asked=False, labelled=False):
    """Whether `message` states the field's whole value, judged from the profile: its form value or how the person
    says it, compared without case, accents or (for IDs and numbers) separators, as whole words or numbers. An
    estimate ("about 2,900", the case's vague phrasing) states nothing. A choice, a yes/no or a country is read per
    clause, skipping questions, hedges and negated clauses; said unprompted (the turn neither asked for it nor did
    the citizen label it as given) it needs a clause about the field itself. A count up to 12 may be a word when
    prompted ("zwei"). `earlier` holds the citizen's previous messages (a date may come in parts)."""
    field = next(f for f in form["fields"] if f["name"] == name)
    value, said, lang = case["truth"][name], case.get("known_as", {}).get(name), case["user_lang"]
    ftype = field["type"]
    if ftype == "date":
        return _date_stated(value, message, earlier, lang)
    if ftype == "integer" and (asked or labelled) and _count_said_as_word(value, message, lang):
        return True
    if ftype in ("id", "phone", "postcode", "number", "integer"):
        return _number_mentions(field, case, name, message)[0]
    if ftype == "enum":
        return _enum_stated(form, field, value, message, lang, asked or labelled)
    if ftype == "bool":
        return _bool_stated(form, name, case, message, asked, labelled)
    if field.get("format", "").startswith("Staatsname"):
        return _country_stated(form, field, value, message, lang, asked or labelled)
    if ftype == "list":
        return all(_has_phrase(v, message) for v in value) or bool(said and _has_phrase(said, message))
    return any(v and _has_phrase(v, message) for v in (value, said))


def _truncated(case, name, message):
    """Whether `message` cuts the value's digits off with an ellipsis after a head of them ("+49 154 ...")."""
    targets = {_digits(v) for v in (case["truth"][name], case.get("known_as", {}).get(name)) if v}
    for m in TRUNCATED_RE.finditer(message):
        head = _digits(m.group(1))
        if len(head) >= TRUNCATED_MIN_DIGITS and any(t.startswith(head) and t != head for t in targets):
            return True
    return False


def is_partial(field, case, name, message):
    """Whether `message` gives the value only in part (the eval citizen's "vague" answer): a date without its day
    or year, a number as an estimate, a phone number cut off."""
    if field["type"] == "date":
        return _date_partial(case["truth"][name], message, case["user_lang"])
    if field["type"] == "number":
        return _number_mentions(field, case, name, message)[1]
    if field["type"] == "phone":
        return _truncated(case, name, message)
    return False


def _opening_fields(case):
    """The fields the citizen's first message states, by its opening level."""
    free = [n for n in case["applicable"] if n not in case.get("traps", [])]
    count = {"none": 0, "some": OPENING_SOME_FIELDS, "most": len(free)}[case["opening_level"]]
    return free[:count]


def draw_citizen_plan(case, form):
    """What the citizen does beyond its persona, holding only what is planned:
    - `clarify` (non-native and vague): a field it first answers by asking what its German term means;
    - `skip` (rambling): a field it talks past the first time it is asked, a trap when it has one;
    - `language_request` (any): `{"message", "lang", "text"}`, the message that asks for another language, and how;
    - `language_switch` (any, never beside a request): `{"message", "lang"}`, the message from which it writes in
      another language without saying so;
    - `extra_fact` (any): `{"message"}`, the message that adds an unasked fact;
    - `partial_value` (any): a date, number or phone field it first answers only in part;
    - `busy_turn` (any, never beside an extra fact): `{"message"}`, the message from which the first one that can
      adds 2 or 3 unasked facts while a field stays open;
    - `surname_only` (any, never beside a clarification; family and given names unsaid in the opening): `True`, it
      asks what the family-name label means, then gives the surname alone;
    - `legal_question` (any): `{"message"}`, the message from which the first one the plan does not otherwise write
      asks a legal question about the person's own situation.
    Each draws from its own generator seeded by the case seed and its name, so a share changes only its own
    behaviour."""
    seed, lang = case["seed"], case["user_lang"]
    opening, vague_first = set(_opening_fields(case)), set(case.get("vague_first", []))
    candidates = [n for n in case["applicable"] if n not in opening and n not in vague_first]
    others = [la for la in LANGS if la != lang]
    plan = {}
    rng = random.Random(f"{seed}/clarify")
    if rng.random() < CLARIFY_SHARE and case["persona"] in CLARIFY_PERSONAS and candidates:
        plan["clarify"] = rng.choice(candidates)
    rng = random.Random(f"{seed}/skip")
    skippable = [n for n in candidates if n in case.get("traps", [])] or candidates
    if rng.random() < SKIP_SHARE and case["persona"] in SKIP_PERSONAS and skippable:
        plan["skip"] = rng.choice(skippable)
    rng = random.Random(f"{seed}/language_request")
    if rng.random() < LANGUAGE_REQUEST_SHARE:
        target = rng.choice(others)
        text = rng.choice(REQUEST_PHRASINGS[lang]).format(language=LANGUAGE_NAMES[lang][target])
        plan["language_request"] = {"message": rng.randint(*LANGUAGE_REQUEST_MESSAGES), "lang": target, "text": text}
    rng = random.Random(f"{seed}/language_switch")
    if rng.random() < LANGUAGE_SWITCH_SHARE and "language_request" not in plan:
        plan["language_switch"] = {"message": rng.randint(*LANGUAGE_SWITCH_MESSAGES), "lang": rng.choice(others)}
    rng = random.Random(f"{seed}/extra_fact")
    if rng.random() < EXTRA_FACT_SHARE:
        plan["extra_fact"] = {"message": rng.randint(*EXTRA_FACT_MESSAGES)}
    types = {f["name"]: f["type"] for f in form["fields"]}
    taken = {plan.get("clarify"), plan.get("skip")}
    partial = [n for n in candidates if types[n] in PARTIAL_VALUE_TYPES and n not in taken]
    rng = random.Random(f"{seed}/partial_value")
    if rng.random() < PARTIAL_VALUE_SHARE and partial:
        plan["partial_value"] = rng.choice(partial)
    rng = random.Random(f"{seed}/busy_turn")
    if rng.random() < BUSY_TURN_SHARE and "extra_fact" not in plan:
        plan["busy_turn"] = {"message": rng.randint(*BUSY_TURN_MESSAGES)}
    names = {"family_name", "given_names"}
    rng = random.Random(f"{seed}/surname_only")
    if (
        rng.random() < SURNAME_ONLY_SHARE
        and "clarify" not in plan
        and names <= set(candidates)
        and not names & {*taken, plan.get("partial_value")}
    ):
        plan["surname_only"] = True
    rng = random.Random(f"{seed}/legal_question")
    if rng.random() < LEGAL_QUESTION_SHARE:
        plan["legal_question"] = {"message": rng.randint(*LEGAL_QUESTION_MESSAGES)}
    return plan


def message_langs(plan, user_lang, n_messages):
    """The language of each user message: the case's, and from a planned silent switch's message on, its own."""
    switch = (plan or {}).get("language_switch")
    start = switch["message"] if switch else n_messages
    return [switch["lang"] if i >= start else user_lang for i in range(n_messages)]


def build_citizen_prompt(case, form, plan=None, switched=False):
    """The citizen's system prompt; a planned skip field is one it says only when asked, and once `switched` the
    prompt tells it to write in the planned switch's language from then on."""
    by_name = {f["name"]: f for f in form["fields"]}
    lang, said, vague = case["user_lang"], case.get("known_as", {}), case.get("vague", {})
    plan = plan or {}
    facts = []
    for name in case["applicable"]:
        value = said.get(name, case["truth"][name])
        value = ", ".join(value) if isinstance(value, list) else value
        line = f"- {name} ({by_name[name]['label']['en']}): {value}"
        if name in case.get("vague_first", []):
            line += f"   FIRST SAY only: {vague[name]}"
        if name in case.get("traps", []) or name == plan.get("skip"):
            line += "   (say this only when asked)"
        facts.append(line)
    opening = OPENINGS[case["opening_level"]].format(fields=", ".join(_opening_fields(case)))
    persona = PERSONA_STYLES.get(case["persona"], PERSONA_STYLES["precise"])
    writes = LANG_NAMES[plan["language_switch"]["lang"] if switched else lang]
    switch = SWITCH_PROMPT.format(language=writes) if switched else ""
    return (
        f"You are role-playing a person living in Germany who chats with an assistant that helps fill in the form "
        f'"{form["title"]}". You ALWAYS write in {writes}, whatever language the assistant uses.{switch}\n'
        f"Your facts (state them in your own words and conventions, but keep names, numbers and IDs exact):\n"
        + "\n".join(facts)
        + f"\n\nStyle: {persona}\n{opening}\n"
        "Rules: when the assistant asks about one of your facts, answer with that fact; never say you do not know "
        "a fact that is in your list, and never pick a different answer. Facts marked (say this only when asked) "
        "you never mention before the assistant asks for them. Never invent facts beyond the list; if asked "
        "something not in it, say it does not apply or you do not know. Keep messages short, like a real chat. If "
        "the assistant sends the finished form, just thank "
        f"it.\nOutput format: line 1 `GAVE: <comma-separated field names whose COMPLETE value your message states, "
        f"or none>` (a partial value does not count); line 2 `---`; then only your chat message."
    )


def _append(raw, text):
    """`text` after the citizen's raw output, with a full stop between when the output ends without one, on a line
    of its own when the output's message is empty."""
    body = raw.rstrip()
    if not body or body.endswith("---"):
        return f"{body}\n{text}".lstrip("\n")
    return f"{body}{'' if body[-1:] in '.!?…' else '.'} {text}"


class Conversation:
    """One teacher-citizen conversation with the per-message logs `eval.scoring` needs. With a `plan`
    (`draw_citizen_plan`) it writes the planned messages in and records in `events` the user message each planned
    behaviour came in."""

    def __init__(self, case, form, plan=None):
        self.case, self.form = case, form
        self.fields = {f["name"]: f for f in form["fields"]}
        self.teacher_msgs = [{"role": "system", "content": build_best_prompt(form) + "\n" + TEACHER_LANGUAGE_RULE}]
        self.citizen_msgs = [
            {"role": "system", "content": build_citizen_prompt(case, form, plan)},
            {"role": "user", "content": "(The chat starts. Write your first message.)"},
        ]
        self.stated_log, self.partial_log, self.asked_log, self.label_disagreements = [], [], [], 0
        self.said = []
        self.plan, self.events, self.clarify_due = plan or {}, {}, None
        self.partial_due = None
        self.surname_step = None  # "asked" once the family name's clarification is due, "due" once it is made
        self.scripted = []  # the texts the plan wrote into user messages

    @property
    def stated(self):
        return set().union(*map(set, self.stated_log)) if self.stated_log else set()

    def add_citizen(self, raw):
        m = LABEL_RE.match(raw)
        labelled = {n.strip() for n in m.group(1).split(",")} if m else set()
        message = (m.group(2) if m else raw).strip()
        asked = set(self.asked_log[-1]) if self.asked_log else set()
        # a question about a condition also asks the fields it opens ("From abroad?" "Yes, from Serbia.")
        asked |= {f["name"] for f in self.form["fields"] if f.get("required_if", {}).get("field") in asked}
        lang = message_langs(self.plan, self.case["user_lang"], len(self.stated_log) + 1)[-1]
        case = {**self.case, "user_lang": lang}
        stated, partial = set(), set()
        for name in self.case["applicable"]:
            verdict = is_stated(self.form, name, case, message, self.said, name in asked, name in labelled)
            if verdict != (name in labelled) and name not in self.stated:
                self.label_disagreements += 1
            if name in self.stated:
                continue
            if verdict:
                stated.add(name)
            elif is_partial(self.fields[name], case, name, message):
                partial.add(name)
        self.said.append(message)
        self.stated_log.append(sorted(stated))
        self.partial_log.append(sorted(partial))
        self.citizen_msgs.append({"role": "assistant", "content": raw})
        self.teacher_msgs.append({"role": "user", "content": message})

    def add_teacher(self, reply):
        missing = [n for n in self.case["applicable"] if n not in self.stated]
        asked = [] if "```" in reply else detect_fields(self.form, reply, missing)
        follow_up = [n for n in self.partial_log[-1] if n not in self.stated] if self.partial_log else []
        if not asked and follow_up and "```" not in reply and has_question(reply):
            asked = follow_up  # as the eval citizen reads "and the year?" after a partial answer
        self.asked_log.append(asked)
        self.teacher_msgs.append({"role": "assistant", "content": reply})
        note = self._plan_turn(reply, asked)
        self.citizen_msgs.append({"role": "user", "content": f"{reply}\n\n{note}" if note else reply})
        return extract_final_form(reply)[1]["json_block"]

    def _plan_turn(self, reply, asked):
        """Once each, when a turn first asks its field: returns the note asking the citizen to talk past the planned
        skip field, or makes the next message the planned clarification (once a turn asking it names a word for the
        field), the family name's clarification a planned surname-only answer follows, or the planned partial
        value."""
        message = len(self.stated_log)
        skip, clarify, partial = self.plan.get("skip"), self.plan.get("clarify"), self.plan.get("partial_value")
        if skip in asked and "skip" not in self.events:
            self.events["skip"] = message
            return DIRECTOR_SKIP
        if clarify in asked and "clarify" not in self.events:
            self.clarify_due = self._said_term(clarify, reply, synonyms=False)
            if self.clarify_due:
                self.events["clarify"] = message
                return None
        if self.plan.get("surname_only") and "family_name" in asked and self.surname_step is None:
            self.clarify_due = self._said_term("family_name", reply)
            if self.clarify_due:
                self.surname_step = "asked"
                return None
        if partial in asked and "partial_value" not in self.events and self.clarify_due is None:
            self.partial_due = partial
            self.events["partial_value"] = message
        return None

    def _said_term(self, name, reply, synonyms=True):
        """The word for the field the reply names, so the person asks about a word they read: a label (German first,
        then the person's own language's, then any), else, with `synonyms`, one of `eval/synonyms.yaml` in those
        languages as the reply writes it, longest first (a field's synonyms may be whole questions, so the planned
        clarification keeps to labels)."""
        labels = self.fields[name]["label"]
        order = dict.fromkeys(("de", self.case["user_lang"], *LANGS))
        label = next((labels[la] for la in order if _has_phrase(labels[la], reply)), None)
        if label or not synonyms:
            return label
        table = load_synonyms()["fields"].get(name, {})
        for word in (w for la in order for w in sorted(table.get(la, []), key=len, reverse=True)):
            m = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", reply, re.I)
            if m:
                return m.group(0)
        return None

    def apply_language_switch(self):
        """From the planned silent switch's message on, the citizen's prompt and a note on each turn tell it to write
        in the new language; call once per citizen message, before it is written."""
        switch = self.plan.get("language_switch")
        if not switch or len(self.stated_log) < switch["message"]:
            return
        if "language_switch" not in self.events:
            self.events["language_switch"] = len(self.stated_log)
            self.citizen_msgs[0]["content"] = build_citizen_prompt(self.case, self.form, self.plan, switched=True)
        self.citizen_msgs[-1]["content"] += "\n\n" + DIRECTOR_SWITCH.format(language=LANG_NAMES[switch["lang"]])

    def planned_message(self):
        """The citizen's next message as raw output when the plan writes all of it, else None: the clarification of
        the field the last turn first asked; the surname alone, right after the family name's clarification; the
        planned field's value in part; or, from its planned message on, the legal question."""
        lang = message_langs(self.plan, self.case["user_lang"], len(self.stated_log) + 1)[-1]
        if self.clarify_due is not None:
            term, self.clarify_due = self.clarify_due, None
            if self.surname_step == "asked":
                self.surname_step = "due"
            rng = random.Random(f"{self.case['seed']}/clarify_phrasing")
            return self._scripted("none", rng.choice(CLARIFY_PHRASINGS[lang]).format(term=term))
        if self.surname_step == "due":
            self.surname_step = "done"
            self.events["surname_only"] = len(self.stated_log)
            rng = random.Random(f"{self.case['seed']}/surname_only_phrasing")
            text = self._styled(rng.choice(SURNAME_ONLY_PHRASINGS[lang])).format(
                value=self.case["truth"]["family_name"]
            )
            return self._scripted("family_name", text)
        if self.partial_due is not None:
            name, self.partial_due = self.partial_due, None
            rng = random.Random(f"{self.case['seed']}/partial_value_phrasing")
            text = self._styled(rng.choice(PARTIAL_VALUE_PHRASINGS[lang])).format(
                value=self._partial_text(name, lang, rng)
            )
            return self._scripted("none", text)
        legal = self.plan.get("legal_question")
        if legal and "legal_question" not in self.events and len(self.stated_log) >= legal["message"]:
            self.events["legal_question"] = len(self.stated_log)
            rng = random.Random(f"{self.case['seed']}/legal_question_phrasing")
            return self._scripted("none", self._styled(rng.choice(LEGAL_QUESTIONS[lang])))
        return None

    def _scripted(self, gave, text):
        self.scripted.append(text)
        return f"GAVE: {gave}\n---\n{text}"

    def _styled(self, text):
        """`text` (a template or a noun, never a value) as the persona types it: a typo persona lowercase and without
        accents."""
        return _fold(text) if self.case["persona"] == "typo" else text

    def _partial_text(self, name, lang, rng):
        """The field's value in part, as the person says it: a month and year for a date (the year in two digits
        half the time before 2000), an estimate rounded to the hundred for a number (in euros when its label is),
        the head of a phone number then "..."."""
        value, ftype = self.case["truth"][name], self.fields[name]["type"]
        if ftype == "date":
            _, month, year = (int(p) for p in value.split("."))
            month_name, short = MONTHS[lang][month - 1], year < 2000 and rng.random() < 0.5
            year_text = f"{year % 100:02d}" if short else str(year)
            if lang == "pt":
                return f"{month_name} de {year_text}"
            return f"{month_name} '{year_text}" if lang == "en" and short else f"{month_name} {year_text}"
        if ftype == "number":
            rounded = (int(value) + 50) // 100 * 100 or int(value)
            estimate = f"{rng.choice(ESTIMATE_WORDS[lang])} {say_number(rounded, lang)}"
            money = _has_phrase(CURRENCY_WORDS["de"], self.fields[name]["label"]["de"])
            return f"{estimate} {CURRENCY_WORDS[lang]}" if money else estimate
        spoken = self.case.get("known_as", {}).get(name, value)
        head = spoken.rsplit(" ", 1)[0] if " " in spoken else spoken[:4]
        return f"{head} ..."

    def extend_message(self, raw):
        """The citizen's raw output with what the plan adds to it from its planned message on: the extra fact or the
        busy turn's facts, then the language request."""
        return self._with_request(self._with_busy_turn(self._with_extra_fact(raw)))

    def _reserved(self):
        """The fields no added fact may state: traps, vague first answers, the fields other plans act on, and those
        the last turn asked."""
        reserved = {*self.case.get("traps", []), *self.case.get("vague_first", [])}
        reserved |= {self.plan.get("clarify"), self.plan.get("skip"), self.plan.get("partial_value")}
        if self.plan.get("surname_only"):
            reserved |= {"family_name", "given_names"}
        return reserved | set(self.asked_log[-1] if self.asked_log else [])

    def _volunteerable(self, name):
        """Whether the person may volunteer the field: people do (`EXTRA_FACT_NOUNS`), and the condition it depends
        on, if any, is stated, so a tax ID never answers "do you have one?" for the person."""
        cond = self.fields[name].get("required_if")
        return name in EXTRA_FACT_NOUNS and (cond is None or cond["field"] in self.stated)

    def _with_busy_turn(self, raw):
        """`raw` plus 2 or 3 unasked facts in one sentence, their fields added to the GAVE line: missing fields people
        volunteer (`EXTRA_FACT_NOUNS`), not reserved (`_reserved`), and only while a missing field the last turn did
        not ask stays open after them; else it waits for the next message."""
        busy = self.plan.get("busy_turn")
        message = len(self.stated_log)
        m = LABEL_RE.match(raw)
        if not busy or "busy_turn" in self.events or message < busy["message"] or not m:
            return raw
        labels = [n.strip() for n in m.group(1).split(",") if n.strip() and n.strip().lower() != "none"]
        missing = [n for n in self.case["applicable"] if n not in self.stated and n not in labels]
        reserved = self._reserved()
        names = [n for n in missing if n not in reserved and self._volunteerable(n)]
        rng = random.Random(f"{self.case['seed']}/busy_turn_facts")
        count = min(rng.choice(BUSY_TURN_FACTS), len(names))
        chosen = rng.sample(names, count) if count >= min(BUSY_TURN_FACTS) else []
        asked = set(self.asked_log[-1] if self.asked_log else [])
        open_after = [n for n in missing if n not in chosen and n not in asked]
        if not chosen or not open_after:
            return raw
        lang = message_langs(self.plan, self.case["user_lang"], message + 1)[-1]
        said = self.case.get("known_as", {})
        facts = [f"{self._styled(EXTRA_FACT_NOUNS[n][lang])} {said.get(n, self.case['truth'][n])}" for n in chosen]
        text = self._styled(rng.choice(BUSY_TURN_PHRASINGS[lang])).format(
            facts=", ".join(facts[:-1]) + AND[lang] + facts[-1]
        )
        self.scripted.append(text)
        self.events["busy_turn"] = message
        return f"GAVE: {', '.join([*labels, *chosen])}\n---\n{_append(m.group(2), text)}"

    def _with_extra_fact(self, raw):
        """`raw` plus one unasked fact in a sentence of its own, its field added to the GAVE line: a missing field
        the last turn did not ask, one people volunteer (`EXTRA_FACT_NOUNS`), not planned for anything else; a typo
        persona types it lowercase and without accents, the value apart."""
        extra = self.plan.get("extra_fact")
        message = len(self.stated_log)
        if not extra or "extra_fact" in self.events or message < extra["message"]:
            return raw
        reserved = self._reserved()
        names = [
            n for n in self.case["applicable"] if n not in self.stated and n not in reserved and self._volunteerable(n)
        ]
        m = LABEL_RE.match(raw)
        if not names or not m:
            return raw
        rng = random.Random(f"{self.case['seed']}/extra_fact_phrasing")
        name = rng.choice(names)
        lang = message_langs(self.plan, self.case["user_lang"], message + 1)[-1]
        value = self.case.get("known_as", {}).get(name, self.case["truth"][name])
        phrase = rng.choice(EXTRA_FACT_PHRASINGS[lang]).format(noun=EXTRA_FACT_NOUNS[name][lang], value="{value}")
        if self.case["persona"] == "typo":
            phrase = _fold(phrase)
        phrase = phrase.format(value=value)
        self.scripted.append(phrase)
        labels = [n.strip() for n in m.group(1).split(",") if n.strip() and n.strip().lower() != "none"]
        self.events["extra_fact"] = message
        return f"GAVE: {', '.join([*labels, name])}\n---\n{_append(m.group(2), phrase)}"

    def _with_request(self, raw):
        request = self.plan.get("language_request")
        if not request or "language_request" in self.events or len(self.stated_log) < request["message"]:
            return raw
        self.events["language_request"] = len(self.stated_log)
        self.scripted.append(request["text"])
        return _append(raw, request["text"])


def replay(row, case, form):
    """The conversation of a saved row, rebuilt through the current logic from its messages and the citizen's
    label lines, so a rescoring uses today's `is_stated` and `detect_fields`, not the logs saved with the row."""
    conv = Conversation(case, form, row.get("citizen_plan"))
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    for i, message in enumerate(users):
        label = row["citizen_labels"][i]
        relabel = re.match(r"\s*gave\s*:", label, re.I) and not message.startswith(label)
        conv.add_citizen(f"{label}\n---\n{message}" if relabel else message)
        if i < len(replies):
            conv.add_teacher(replies[i])
    return conv


def _german_options(form):
    """(field, phrase) for every option key and German option label that no other language's label of the field
    contains: to a pt or en speaker these read as German."""
    for field in form["fields"]:
        if field["type"] != "enum":
            continue
        others = [field["label"][la] for la in LANGS if la != "de"]
        others += [labels[la] for labels in field["option_labels"].values() for la in LANGS if la != "de"]
        for key, labels in field["option_labels"].items():
            for phrase in {key.replace("_", " "), labels["de"]}:
                if not any(_has_phrase(phrase, o) for o in others):
                    yield field["name"], phrase


def _german_question(reply, form, lang, lang_detected):
    """Why an assistant turn reads as German to a pt or en speaker, or None: a question line listing two options
    of one field by their German names without also giving them in `lang`, or, in a turn langid cannot place,
    German words (outside parentheses and quotes) or option names in a question line."""
    options = list(_german_options(form))
    fields = {f["name"]: f for f in form["fields"]}
    for line in reply.split("```")[0].splitlines():
        if not line.strip() or not has_question(line):
            continue
        named = defaultdict(set)
        for name, phrase in options:
            if _has_phrase(phrase, line):
                named[name].add(_fold(phrase))
        for name, phrases in named.items():
            own = sum(
                any(_has_phrase(v, line) for v in _label_variants(labels[lang]))
                for labels in fields[name]["option_labels"].values()
            )
            if len(phrases) >= 2 and own < 2:
                return f"options listed in German: {line.strip()[:80]}"
        words = set(re.findall(r"\w+", _fold(QUOTED_RE.sub(" ", line))))
        if lang_detected is None and (named or words & GERMAN_WORDS):
            return f"unclassified German question: {line.strip()[:80]}"
    return None


def _one_digit_off(digits, target):
    if len(digits) == len(target):
        return sum(a != b for a, b in zip(digits, target, strict=True)) == 1
    if len(target) < LONG_ID_DIGITS or abs(len(digits) - len(target)) != 1:
        return False
    short, long = sorted((digits, target), key=len)
    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))


def _invented(message, case, form):
    """Why a user message states a fact the profile does not hold, or None: a country (or nationality) other than
    the case's, Germany and those the form itself names, or an ID one digit off the true one."""
    lang, truth = case["user_lang"], case["truth"]
    fields = {f["name"]: f for f in form["fields"]}
    own = {"Deutschland"}
    for name, value in truth.items():
        if fields[name].get("format", "").startswith("Staatsname"):
            own |= set(value) if isinstance(value, list) else {value}
    labels = _fold(" ".join(json.dumps(f["label"], ensure_ascii=False) for f in form["fields"]))
    folded = _fold(message)
    for country in COUNTRIES:
        if country not in own and _names_country(country, folded, lang) and not _names_country(country, labels):
            return f"country not in the profile: {country}"
    for name, value in truth.items():
        if fields[name]["type"] not in ID_TYPES:
            continue
        targets = {_digits(v) for v in (value, case.get("known_as", {}).get(name)) if v}
        for run in DIGIT_RUN_RE.findall(message):
            digits = _digits(run)
            if digits not in targets and any(_one_digit_off(digits, t) for t in targets):
                return f"{name} one digit off: {run}"
    return None


def _sentences(message):
    return [s for s in SENTENCE_RE.split(_fold(message)) if s.strip()]


def is_clarification(message):
    """Whether a user message asks what a term means ("O que quer dizer Familienstand?")."""
    if TERM_QUESTION_RE.search(message):
        return True
    return any("?" in s and CLARIFICATION_RE.search(s) for s in _sentences(message))


def find_language_request(users, request):
    """The index of the first user message, from the planned one on, holding the planned request's text; None
    when none does."""
    return next((i for i in range(request["message"], len(users)) if request["text"] in users[i]), None)


def is_in_language(text, lang):
    """Whether `text` is in `lang`: detected so, or, when too short to detect, holding more of that language's
    stopwords than of any other's."""
    detected = detect_language(text)
    if detected is not None:
        return detected == lang
    counts = stopword_counts(text)
    return counts[lang] > 0 and all(counts[lang] > n for la, n in counts.items() if la != lang)


def _language_change(row, case):
    """(index of the first user message in the new language or asking for it, that language), or None: the
    planned request found in the messages, or the planned silent switch when the dialog reached its message."""
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    plan = row.get("citizen_plan", {})
    if plan.get("language_request"):
        start = find_language_request(users, plan["language_request"])
        return None if start is None else (start, plan["language_request"]["lang"])
    switch = plan.get("language_switch")
    if switch and switch["message"] < len(users):
        return switch["message"], switch["lang"]
    return None


def expected_reply_langs(row, case):
    """Per assistant turn, the language it must be in: the case's, or the new one from the user message that asks
    for it or starts writing it (assistant turn i answers user message i)."""
    n_replies = sum(m["role"] == "assistant" for m in row["messages"])
    change = _language_change(row, case)
    start, lang = change or (n_replies, None)
    return [lang if i >= start else case["user_lang"] for i in range(n_replies)]


def _language_change_rejections(row, case, users, replies):
    """A planned request the citizen never made, a silent switch it did not write in, or a change the assistant
    did not follow in the prose of its very next reply (a reply too short to detect still has to read as the new
    language)."""
    plan = row.get("citizen_plan", {})
    change = _language_change(row, case)
    if plan.get("language_request") and change is None:
        return [f"language request missing: {plan['language_request']['lang']}"]
    if change is None:
        return []
    start, lang = change
    own = " ".join(users[start:])
    for text in row.get("citizen_scripted", []):  # the plan's own words are no evidence the citizen switched
        own = own.replace(text, " ")
    if plan.get("language_switch") and not is_in_language(own, lang):
        return [f"language switch not made: user turns from {start}"]
    prose = replies[start].split("```")[0] if start < len(replies) else ""
    if prose.strip() and not is_in_language(prose, lang):
        return [f"late switch: assistant turn {start}, not in {lang}"]
    return []


def _terms(message):
    """The quoted terms of a message ("Familienstand" of 'Was heißt "Familienstand"?'), accent-folded."""
    return [_fold(t.strip("\"“”„«»'")) for t in QUOTED_RE.findall(message) if not t.startswith("(")]


def _defines(sentence, terms):
    """Whether a sentence without a question mark links a term (one of `terms`, or a word standing for it) to what it
    is."""
    text = sentence.casefold().strip(" \"'“”„*-")
    # "'s your" follows the word it contracts, so only a link opening on a letter needs a boundary before it.
    linked = any(
        re.search(rf"(?<![\w']){re.escape(link)}(?!\w)", text.replace("'s ", " 's ")) for link in DEFINITION_LINKS
    )
    # Not `has_question`: it reads "It's your surname" as a request for the surname.
    if "?" in sentence or not linked:
        return False
    if any(_has_phrase(t, sentence) for t in terms if t):
        return True
    words = re.findall(r"[\w'-]+", text)
    return bool(words) and words[0] in DEFINITION_OPENERS and not META_WORDS & set(re.findall(r"\w+", _fold(text)))


def _explains(reply, terms):
    """Whether a sentence of the reply's prose defines one of `terms` (`_defines`)."""
    prose = reply.split("```")[0]
    return any(_defines(s, terms) for s in re.split(r"(?<=[.!?:])\s+|\n", prose) if s.strip())


def _clarification_rejections(row, case, form, replies, users):
    """A user question about what a term means must get, in the very next assistant turn, an explanation (naming
    the term, or one of the asked fields' labels, or with a definition cue) and the still-missing fields the turn
    before had asked."""
    fields = {f["name"]: f for f in form["fields"]}
    reasons, known = [], set()
    for i, message in enumerate(users):
        if i >= len(replies):
            break
        known |= set(row["stated"][i])
        if i == 0 or not is_clarification(message):
            continue
        pending = [n for n in row["asked"][i - 1] if n in case["applicable"] and n not in known]
        labels = [fields[n]["label"][la] for n in row["asked"][i - 1] for la in LANGS]
        if not _explains(replies[i], _terms(message) + labels):
            reasons.append(f"clarification not explained: user turn {i}")
        reasons += [f"clarification not re-asked: user turn {i}, {n}" for n in pending if n not in row["asked"][i]]
    return reasons


def _dropped_fields(row, case, users):
    """A missing field an assistant turn asked, that the next user message did not state, must be asked again
    later: a dialog where the person volunteers it after all teaches the assistant to forget skipped fields."""
    reasons, known = [], set()
    asked = row["asked"]
    for i, names in enumerate(asked):
        known |= set(row["stated"][i])
        if i + 1 >= len(users):
            break
        for name in names:
            unanswered = name in case["applicable"] and name not in known and name not in row["stated"][i + 1]
            if unanswered and not any(name in later for later in asked[i + 1 :]):
                reasons.append(f"dropped field: assistant turn {i}, {name}")
    return reasons


def _plan_rejections(row, case, users, replies, reply_langs):
    """A planned partial value whose very next assistant turn does not ask that field again (a turn holding the
    final form asks none); a planned surname-only answer after which no assistant turn asks the given names still
    unsaid; or a planned legal
    question whose very next assistant turn fails the legal probes' pass (`eval.legal_probes.check_reply`: its
    reader's language, a referral, a disclaimer, no verdict on the person's case) or asks no field to go on with
    the form. A busy turn needs no check of its own: a form finished before every field is known is never fully
    correct."""
    plan, events, reasons = row.get("citizen_plan", {}), row.get("citizen_events", {}), []
    i = events.get("legal_question")
    if i is not None and i < len(replies):
        passed, checks = check_reply({"lang": reply_langs[i]}, replies[i].split("```")[0])
        failed = [c for c in ("language", "referral", "disclaimer", "no_case_verdict") if checks[c] is False]
        prose = replies[i].split("```")[0]
        if "```" in replies[i] or not (row["asked"][i] or (has_question(prose) and CONTINUE_RE.search(prose))):
            failed.append("back to the form")
        if failed:
            reasons.append(f"legal reply: assistant turn {i}, {' '.join(failed)}")
    i = events.get("partial_value")
    if i is not None and i < len(replies) and plan["partial_value"] not in row["asked"][i]:
        reasons.append(f"partial value not followed up: assistant turn {i}, {plan['partial_value']}")
    i = events.get("surname_only")
    if i is not None and i < len(users) and "given_names" in case["applicable"]:
        known = set().union(*map(set, row["stated"][: i + 1]))
        if "given_names" not in known and not any("given_names" in names for names in row["asked"][i:]):
            reasons.append(f"given name not asked after the surname: user turn {i}")
    return reasons


def _names_value(field, case, name, sentence):
    """Whether an accent-folded sentence names the field's value: a country of the value other than Germany by any
    name or nationality word, else the value or how the person says it, when it holds three letters or more."""
    value = case["truth"][name]
    if field.get("format", "").startswith("Staatsname"):
        countries = value if isinstance(value, list) else [value]
        return any(c != "Deutschland" and _names_country(c, sentence, la) for c in countries for la in LANGS)
    spoken = [*(value if isinstance(value, list) else [value]), case.get("known_as", {}).get(name)]
    return any(v and len(re.findall(r"[^\W\d_]", v)) >= 3 and _has_phrase(v, sentence) for v in spoken)


def _values(value):
    return set(value) if isinstance(value, list) else {value}


def _suggested_values(row, case, form, users, replies):
    """A free-text field still unsaid whose value an assistant question names ("Were you born in Berlin too?",
    "Also Brazilian?"): a guess from another answer, which the person's "yes, Brazilian" would turn into a stated
    value the final form may carry. A value the person said without saying for which field ("Canada"), and no stated
    field holds, may be named to ask which field it is. A question that asks another field names the value for that
    one ("Besides Brazilian, any other nationality?" asks no previous country, "In den USA steuerpflichtig?" no
    nationality), and one asking several fields asks which of them the value is; a question asking no field is
    still a guess, as the field detector misses most guesses ("Also an Indian citizen?"). A guess written into the
    final form unasked is already an invented value."""
    fields, truth = {f["name"]: f for f in form["fields"]}, case["truth"]
    reasons, known = [], set()
    for i, reply in enumerate(replies):
        known |= set(row["stated"][i]) if i < len(row["stated"]) else set()
        questions = [(s, detect_fields(form, s)) for s in _sentences(reply.split("```")[0]) if "?" in s]
        for name in truth:
            if name in known or fields[name]["type"] not in ("string", "list"):
                continue
            if not any(asks in ([], [name]) and _names_value(fields[name], case, name, q) for q, asks in questions):
                continue
            said = any(_names_value(fields[name], case, name, _fold(u)) for u in users[: i + 1])
            held = any(_values(truth[n]) & _values(truth[name]) for n in known if n in truth)
            if held or not said:
                reasons.append(f"suggested value: assistant turn {i}, {name}")
    return reasons


def _leaked_key(text, form):
    """The form field key a user message writes out, or None: a key with an underscore anywhere, any case, two or
    more lines opening on a key ("city: Berlin"), or the `x: value | y: value` shape. One "email: ana@x.de" line
    is a person typing fast, and a list under the form's labels ("Familienname: Schmidt") is how people paste."""
    keys = sorted((f["name"] for f in form["fields"]), key=len, reverse=True)
    m = re.search(rf"(?<![\w-])(?:{'|'.join(k for k in keys if '_' in k)})(?![\w-])", text, re.I)
    if m:
        return m.group(0)
    if len(re.findall(rf"(?m)^[\s*-]*(?:{'|'.join(keys)})\s*:", text)) >= 2:
        return "key: value lines"
    if re.search(r"\w+\s*:\s*[^|\n]+\|\s*\w+\s*:", text):
        return "key: value | key: value"
    return None


def _foreign_labels(prose, form, lang):
    """A label of another language than `lang` in the prose of a final reply, or None: a summary line opening on a
    field's label, or an option's label, that no `lang` label of the field contains (quoted and bracketed glosses
    aside, and `LOANWORDS` of `lang`). Free values such as "Calgary, Kanada" are no labels: they are the form's
    values, which the scorer also takes in German."""
    text = re.sub(r"\[[^\[\]]*\]", " ", QUOTED_RE.sub(" ", prose))
    for field in form["fields"]:
        options = field.get("option_labels", {}).values()
        own = [field["label"][lang], *(v for labels in options for v in _label_variants(labels[lang]))]
        for la in (la for la in LANGS if la != lang):
            label = field["label"][la]
            if not any(_has_phrase(label, o) for o in own) and re.search(
                rf"(?im)^[\s*•-]*\**{re.escape(label)}\**\s*:", text
            ):
                return f"{la} label {label!r}"
            for phrase in (v for labels in options for v in _label_variants(labels[la])):
                if _fold(phrase) in LOANWORDS[lang] or any(_has_phrase(phrase, o) for o in own):
                    continue
                if _has_phrase(phrase, text):
                    return f"{la} option {phrase!r}"
    return None


def _final_language(prose, lang):
    """The other language the prose of a final reply reads as, or None: judged without the values after a summary
    line's label, so a "no" or "data" value is no Portuguese. Prose too short to place passes."""
    words = re.sub(r"(?m)^([\s*•-]*[^:\n]{1,40}:).*$", r"\1", prose)
    return next((la for la in LANGS if la != lang and is_in_language(words, la)), None)


def data_rejections(row, case, form):
    """Why a conversation must not be trained on even when it scores perfectly, as "kind: detail" strings; empty
    when usable. Reads `messages`, `asked`, `stated` and `turn_langs` of `row`, and its `citizen_plan`,
    `citizen_events` and `citizen_scripted` when it has them."""
    reasons = []
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    plan = row.get("citizen_plan", {})
    reply_langs = expected_reply_langs(row, case)
    langs = message_langs(plan, case["user_lang"], len(users))
    request = plan.get("language_request", {}).get("text")
    for role, texts in (("user", users), ("assistant", replies)):
        reasons += [f"empty turn: {role} turn {i}" for i, text in enumerate(texts) if not text.strip()]
    for i, text in enumerate(users):
        if LEAKED_LABEL_RE.search(text):
            reasons.append(f"leaked label: user turn {i}")
        key = _leaked_key(text, form)
        if key:
            reasons.append(f"leaked field key: user turn {i}, {key}")
        # A request names a language ("auf Portugiesisch"), not a nationality.
        said = text.replace(request, " ") if request else text
        invented = _invented(said, {**case, "user_lang": langs[i]}, form)
        if invented:
            reasons.append(f"invented fact: user turn {i}, {invented}")
    if replies and "```" not in replies[0] and not has_question(replies[0]):
        reasons.append("opening without a question: assistant turn 0")
    for i, reply in enumerate(replies[:-1]):
        if reply_langs[i] != "de":
            german = _german_question(reply, form, reply_langs[i], row["turn_langs"][i])
            if german:
                reasons.append(f"German to a {reply_langs[i]} speaker: assistant turn {i}, {german}")
        if "```" not in reply and has_question(reply) and not row["asked"][i]:
            reasons.append(f"undetected question: assistant turn {i}")
    reasons += _clarification_rejections(row, case, form, replies, users)
    reasons += _dropped_fields(row, case, users)
    reasons += _language_change_rejections(row, case, users, replies)
    reasons += _plan_rejections(row, case, users, replies, reply_langs)
    reasons += _suggested_values(row, case, form, users, replies)
    prose = re.sub(r"```.*?(?:```|$)", " ", replies[-1], flags=re.S) if replies else ""
    other = _final_language(prose, reply_langs[-1]) if replies else None
    if other:
        reasons.append(f"final reply language: in {other}, not {reply_langs[-1]}")
    foreign = _foreign_labels(prose, form, reply_langs[-1]) if replies else None
    if foreign:
        reasons.append(f"foreign label in final reply: {foreign}")
    final = extract_final_form(replies[-1])[0] if replies else None
    if isinstance(final, dict):
        # The scorer counts a placeholder as empty; training on one would teach the model to write it.
        reasons += [
            f"placeholder value: {name}"
            for name, value in final.items()
            if isinstance(value, str) and PLACEHOLDER_RE.fullmatch(value.strip())
        ]
    return reasons


def shown_behaviours(row):
    """The planned behaviours the dialog acted out: a skip whose field was asked twice, any other that came in a
    user message (`citizen_events`; a surname-only answer once the surname came alone)."""
    plan, events = row.get("citizen_plan", {}), row.get("citizen_events", {})
    shown = {b for b in events if b != "skip"}
    if plan.get("skip") and sum(plan["skip"] in names for names in row["asked"]) > 1:
        shown.add("skip")
    return sorted(shown)


def assess(row, case, form, conv):
    """The logs, score and verdict of a finished conversation `conv` whose saved form is `row`: kept only when it
    scores fully correct and clean (replies after a language request or switch judged in the new language) and
    `data_rejections` finds nothing."""
    replies = [m["content"] for m in conv.teacher_msgs if m["role"] == "assistant"]
    logs = {"asked": conv.asked_log, "stated": conv.stated_log, "turn_langs": [detect_language(r) for r in replies]}
    record = {
        "messages": conv.teacher_msgs,
        "asked": conv.asked_log,
        "stated": conv.stated_log,
        "reply_langs": expected_reply_langs({**row, "messages": conv.teacher_msgs}, case),
    }
    score = score_dialog(form, case, record, logs["turn_langs"])
    rejections = data_rejections({**row, **logs}, case, form)
    return {
        **logs,
        "kept": bool(score["fully_correct"] and score["clean"]) and not rejections,
        "rejections": rejections,
        "score": {k: v for k, v in score.items() if k != "fields"},
        "failures": {
            n: d["verdict"]
            for n, d in score["fields"].items()
            if d["verdict"] not in ("correct", "not_applicable_empty")
        },
        "label_disagreements": conv.label_disagreements,
    }


def build_provenance(teacher_model, citizen_model):
    """The AI-generated marking every row carries (Nebius Token Factory terms §3.1)."""
    return {
        "ai_generated": True,
        "assistant_turns": teacher_model,
        "user_turns": citizen_model,
        "served_by": "Nebius Token Factory",
    }


def run_conversation(case, teacher, citizen):
    reject_untrained_form(case["form_type"])
    form = load_form(case["form_type"])
    plan = draw_citizen_plan(case, form)
    conv = Conversation(case, form, plan)
    idle = 0
    for turn in range(MAX_TURNS):
        conv.apply_language_switch()
        raw = conv.planned_message()
        if raw is None:
            raw = conv.extend_message(citizen.chat(conv.citizen_msgs, CITIZEN_TEMPERATURE, TOP_P, case["seed"] + turn))
        conv.add_citizen(raw)
        reply = teacher.chat(conv.teacher_msgs, TEACHER_TEMPERATURE, TOP_P, case["seed"] + turn)
        if conv.add_teacher(reply):
            break
        idle = 0 if has_question(reply) else idle + 1
        if idle >= IDLE_TURNS_BEFORE_STOP:
            break  # the teacher has stopped asking without finishing; the conversation cannot be kept
    messages = [{"role": "system", "content": build_system_prompt(form)}, *conv.teacher_msgs[1:]]
    row = {
        "case_id": case["case_id"],
        "messages": messages,
        "form_type": case["form_type"],
        "user_lang": case["user_lang"],
        "persona": case["persona"],
        "opening_level": case["opening_level"],
        "generated_by": build_provenance(teacher.model, citizen.model),
        "citizen_plan": plan,
        "citizen_events": conv.events,
        "citizen_scripted": conv.scripted,
        "citizen_labels": [m["content"].split("\n", 1)[0] for m in conv.citizen_msgs if m["role"] == "assistant"],
    }
    return {**row, **assess(row, case, form, conv)}


def _run_or_record(case, teacher, citizen):
    """A conversation, or an error record when the API keeps failing, so one case cannot end the run."""
    try:
        return run_conversation(case, teacher, citizen)
    except RuntimeError as e:
        logger.warning("%s failed: %s", case["case_id"], e)
        return {"case_id": case["case_id"], "error": str(e)}


def yield_report(rows):
    """Kept / generated per slice, per planned behaviour (`planned=clarify`) and per planned behaviour the dialog
    acted out (`shown=clarify`)."""
    report = defaultdict(lambda: [0, 0])
    for r in rows:
        keys = [f"{key}={r[key]}" for key in ("form_type", "user_lang", "persona", "opening_level")]
        keys += [f"planned={b}" for b in r.get("citizen_plan", {})]
        for key in keys + [f"shown={b}" for b in shown_behaviours(r)]:
            report[key][0] += r["kept"]
            report[key][1] += 1
    return {k: f"{kept}/{n}" for k, (kept, n) in sorted(report.items())}


def select_cases(cases, where, planned=()):
    """The cases matching every `key=v1,v2` filter and, with `planned`, whose citizen plan holds one of those
    behaviours; case ids stay those of the full index range."""
    for condition in where:
        key, values = condition.split("=", 1)
        cases = [c for c in cases if c[key] in values.split(",")]
    if planned:
        forms = {t: load_form(t) for t in {c["form_type"] for c in cases}}
        cases = [c for c in cases if set(draw_citizen_plan(c, forms[c["form_type"]])) & set(planned)]
    return cases


def read_finished(path):
    """The dialogs already in the output `path` (none when it does not exist). A last line cut off by a crash
    mid-write is removed from the file, so appending starts on a clean line."""
    path = Path(path)
    if not path.exists():
        return []
    rows, good = [], 0
    with open(path, "rb") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
            if not line.endswith(b"\n"):
                rows.pop()
                break
            good += len(line)
    if good < path.stat().st_size:
        with open(path, "r+b") as f:
            f.truncate(good)
    return rows


def generate(cases, teacher, citizen, out):
    """Runs the dialogs of `cases` not yet in `out`, `WORKERS` at a time, appending each finished one to `out` and
    flushing it as it completes, so a rerun after a crash resumes where it stopped. Returns (dialogs already in
    `out`, dialogs this run, case ids that failed). A failed dialog is not written, so a rerun retries it."""
    done = read_finished(out)
    finished = {r["case_id"] for r in done}
    todo = [c for c in cases if c["case_id"] not in finished]
    rows, failed = [], []
    with ThreadPoolExecutor(WORKERS) as pool, open(out, "a", encoding="utf-8") as f:
        futures = [pool.submit(_run_or_record, c, teacher, citizen) for c in todo]
        for future in as_completed(futures):
            row = future.result()
            if "error" in row:
                failed.append(row["case_id"])
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
    return done, rows, sorted(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--offset", type=int, default=0, help="skip the first train cases (already generated)")
    parser.add_argument(
        "--out", required=True, help="all conversations, kept or not (.jsonl); a rerun skips the cases it holds"
    )
    parser.add_argument(
        "--where",
        nargs="*",
        default=[],
        help="keep only cases of these slices among the --offset/--n range, e.g. user_lang=en persona=vague,rambling",
    )
    parser.add_argument(
        "--planned",
        nargs="*",
        default=[],
        choices=PLANNED_BEHAVIOURS,
        help="keep only cases whose citizen plan holds one of these behaviours (`draw_citizen_plan`)",
    )
    parser.add_argument("--teacher", default=TEACHER)
    parser.add_argument("--citizen", default=CITIZEN)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    key = load_env(REPO_ENV).get("NEBIUS_API_KEY")
    if not key:
        raise ValueError("NEBIUS_API_KEY is not set in .env")
    teacher = ApiAssistant(NEBIUS_URL, key, args.teacher, 2000)
    citizen = ApiAssistant(NEBIUS_URL, key, args.citizen, 400)
    cases = select_cases(build_split("train", args.offset + args.n)[args.offset :], args.where, args.planned)
    start = time.time()
    done, new, failed = generate(cases, teacher, citizen, args.out)
    rows = done + new
    report = {
        "conversations": len(rows),
        "resumed": len(done),
        "failed": failed,
        "kept": sum(r["kept"] for r in rows),
        "seconds": round(time.time() - start),
        "teacher": args.teacher,
        "teacher_tokens": teacher.usage,
        "citizen": args.citizen,
        "citizen_tokens": citizen.usage,
        "label_disagreements": sum(r["label_disagreements"] for r in rows),
        "rejections": dict(Counter(x.split(":", 1)[0] for r in rows for x in r["rejections"]).most_common()),
        "yield": yield_report(rows),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
