"""Language of an assistant turn (pt, en or de) from committed stopword tables and question words; None when the
turn is too short or too mixed to tell. Code blocks (the final JSON, German by design) are ignored."""

import re
import unicodedata

# Words that belong to one language only; shared words ("a", "in", "name") are left out on purpose.
STOPWORDS = {
    "pt": frozenset(
        [
            "o",
            "os",
            "as",
            "do",
            "da",
            "dos",
            "das",
            "em",
            "no",
            "na",
            "nos",
            "nas",
            "um",
            "uma",
            "uns",
            "umas",
            "que",
            "é",
            "são",
            "você",
            "vocês",
            "seu",
            "sua",
            "seus",
            "suas",
            "qual",
            "quais",
            "por",
            "para",
            "com",
            "não",
            "sim",
            "obrigado",
            "obrigada",
            "olá",
            "também",
            "mais",
            "muito",
            "pode",
            "poderia",
            "está",
            "estou",
            "tem",
            "ter",
            "isso",
            "esse",
            "essa",
            "este",
            "esta",
            "qualquer",
            "agora",
            "preciso",
            "precisa",
            "onde",
            "quando",
            "como",
            "nome",
            "data",
            "favor",
            "informar",
            "informe",
        ]
    ),
    "en": frozenset(
        [
            "the",
            "of",
            "and",
            "is",
            "are",
            "you",
            "your",
            "what",
            "which",
            "please",
            "to",
            "for",
            "thank",
            "thanks",
            "hello",
            "hi",
            "also",
            "more",
            "could",
            "can",
            "would",
            "will",
            "have",
            "has",
            "this",
            "that",
            "these",
            "any",
            "now",
            "need",
            "where",
            "when",
            "how",
            "my",
            "our",
            "we",
            "it's",
            "i'm",
            "let's",
            "just",
            "with",
            "from",
            "yes",
            "provide",
            "tell",
        ]
    ),
    "de": frozenset(
        [
            "der",
            "die",
            "das",
            "und",
            "ist",
            "sind",
            "sie",
            "ihr",
            "ihre",
            "ihren",
            "ihrem",
            "was",
            "welche",
            "welcher",
            "bitte",
            "zu",
            "für",
            "danke",
            "hallo",
            "auch",
            "mehr",
            "können",
            "könnten",
            "wird",
            "haben",
            "hat",
            "dies",
            "diese",
            "jetzt",
            "brauche",
            "wo",
            "wann",
            "wie",
            "mein",
            "unser",
            "wir",
            "ein",
            "eine",
            "einen",
            "den",
            "dem",
            "nicht",
            "ja",
            "mit",
            "von",
            "noch",
            "geben",
            "nennen",
        ]
    ),
}
# Question words of one language only ("was" is English too); one tells a short turn's language when no other
# language has a word in it ("Welches Land?").
QUESTION_WORDS = {
    "pt": frozenset(["qual", "quais", "como", "quando", "onde", "quanto", "quantos", "quantas"]),
    "en": frozenset(["what", "which", "how", "when", "where", "who"]),
    "de": frozenset(["wie", "welche", "welcher", "welches", "welchen", "welchem", "wann", "wo", "woher", "wohin"]),
}
# Accent-folded words that mark German, stopwords or not ("oder", "des", "bei"): `gen.sft_data` reads them too.
GERMAN_WORDS = frozenset(
    [
        "der",
        "dem",
        "den",
        "des",
        "ein",
        "eine",
        "einen",
        "einem",
        "eines",
        "und",
        "oder",
        "ist",
        "sind",
        "sie",
        "ihr",
        "ihre",
        "ihren",
        "ihrem",
        "ihrer",
        "ihres",
        "welche",
        "welcher",
        "welches",
        "welchen",
        "welchem",
        "wie",
        "wann",
        "bitte",
        "haben",
        "soll",
        "sollen",
        "werden",
        "wird",
        "wurde",
        "nicht",
        "noch",
        "auch",
        "mit",
        "fur",
        "bei",
        "von",
        "zu",
        "sich",
    ]
)
# A particle inside a name, after a capitalised or hyphenated word and before a capitalised word or a number
# ("Bau- und Wohnungsgenossenschaft von 1892", "Rio do Sul"): a short turn that echoes the name shows no language
# by it.
NAME_PARTICLE_RE = re.compile(
    r"(\b[A-ZÀ-ÖØ-Þ][\w.]*|\w-)(\s+)(?:von|und|zu|de|da|do|dos|das|com)(?=\s+[A-ZÀ-ÖØ-Þ0-9])"
)
MIN_HITS = 3
MIN_MARGIN = 2
# A turn whose stopwords and question words all belong to one language is that language from this many stopwords.
SHORT_MIN_HITS = 2
FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
WORD_RE = re.compile(r"[a-zà-öø-ÿ']+")


def split_words(text):
    """The casefolded words of `text`, code blocks and e-mail addresses left out."""
    return WORD_RE.findall(EMAIL_RE.sub(" ", FENCE_RE.sub(" ", text or "")).casefold())


def _fold(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def stopword_counts(text):
    words = split_words(text)
    return {lang: sum(w in table for w in words) for lang, table in STOPWORDS.items()}


def detect_language(text):
    """'pt', 'en' or 'de' when one language has at least MIN_HITS stopwords and leads the next by MIN_MARGIN, or,
    in a short turn where only one language has stopwords or question words (German also by `GERMAN_WORDS`; particles
    inside names left out), when that language has SHORT_MIN_HITS stopwords or a question word ("Haben Sie
    Haustiere?", "Welches Land?"); otherwise None (counted neither right nor wrong). E-mail addresses and code
    blocks are ignored."""
    counts = stopword_counts(text)
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    (best, top), (_, second) = ranked[0], ranked[1]
    if top >= MIN_HITS and top - second >= MIN_MARGIN:
        return best
    words = set(split_words(NAME_PARTICLE_RE.sub(r"\1\2", text)))
    counts = {lang: len(words & table) for lang, table in STOPWORDS.items()}
    asking = {lang for lang, table in QUESTION_WORDS.items() if words & table}
    present = {lang for lang, n in counts.items() if n} | asking
    if {_fold(w) for w in words} & GERMAN_WORDS:
        present.add("de")
    if len(present) != 1:
        return None
    (lang,) = present
    return lang if counts[lang] >= SHORT_MIN_HITS or lang in asking else None
