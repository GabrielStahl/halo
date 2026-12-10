"""Finds the form fields an assistant turn asks for (`asked` in the conversation record): field labels in three
languages, option labels and the hand-kept phrase table `eval/synonyms.yaml`, matched on accent-folded whole
tokens, longest phrase first, only in the turn's question lines and never inside a fenced code block."""

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

from eval.forms import FIELD_TYPES, FORMS_DIR, LANGS, get_form_types, load_form

SYNONYMS_PATH = Path(__file__).resolve().parent / "synonyms.yaml"
# Endings stripped from a token (longest first, twice) so "Vornamen" = "Vorname" and "nomes" = "nome".
INFLECTIONS = ("en", "es", "n", "s", "e")
MIN_STEM = 4
# A German compound ("Lieferadresse") asks the field of its last word only if that word and the part before it
# each have this many letters ("Confirma" is no compound of "Firma").
MIN_COMPOUND_WORD = 4
# Most tokens between a group phrase and its nearest phrase for a conjunction there to join them ("Wo und in welchem").
MAX_COORDINATION_GAP = 3
SYNONYM_SECTIONS = (
    "request_cues",
    "cue_negations",
    "example_cues",
    "followup_cues",
    "conjunctions",
    "alternatives",
    "copulas",
    "place_prepositions",
    "condition_cues",
    "differ_words",
    "premise_cues",
    "capitalized_pronouns",
    "demonstratives",
    "count_cues",
    "time_reference_cues",
    "possession_cues",
    "subjects",
    "types",
    "groups",
    "contextual",
    "fields",
    "inverted_fields",
    "bare_questions",
)

_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.S)
# "bzw." joins two parts of one sentence ("In welcher Stadt bzw. welchem Land?").
_SENTENCE_RE = re.compile(r"(?<=[.!?])(?<!\bbzw\.)\s+", re.I)
_CLAUSE_RE = re.compile(r"[,;:–—]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# A word as written, hyphenated parts kept together: "é" is no "e", and "e-mail" holds no conjunction "e".
_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_PAREN_RE = re.compile(r"\(([^()]*)\)")
_DECORATION = "*_#>`~ \t"
# German umlauts fold to their two-letter spelling so "Staatsangehörigkeit" = "Staatsangehoerigkeit".
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def _fold(text):
    text = unicodedata.normalize("NFC", text).casefold().translate(_UMLAUTS)
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _tokens(text):
    return _TOKEN_RE.findall(_fold(text))


def _words(text):
    return _WORD_RE.findall(unicodedata.normalize("NFC", text).casefold())


def _token_words(text):
    """(token, the casefolded word it comes from, that word as written) per token of `text`."""
    written = _WORD_RE.findall(unicodedata.normalize("NFC", text))
    return [(token, word.casefold(), word) for word in written for token in _tokens(word)]


def _stem(token):
    for _ in range(2):
        for suffix in INFLECTIONS:
            if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM:
                token = token[: -len(suffix)]
                break
        else:
            break
    return token


def _stems(text):
    return tuple(_stem(t) for t in _tokens(text))


def _label_phrases(label):
    """A label and, split at its parentheses, each part ("número fiscal (Steuer-ID)" -> both); parts shorter
    than three letters ("solteiro(a)") are dropped."""
    parts = [_PAREN_RE.sub(" ", label), *_PAREN_RE.findall(label)]
    phrases = [_stems(p) for p in parts]
    return [p for p in phrases if len("".join(p)) >= 3]


def _form_names(forms_dir):
    fields, groups, group_fields, bools = set(), set(), {}, set()
    for form_type in get_form_types(forms_dir):
        for f in load_form(form_type, forms_dir)["fields"]:
            fields.add(f["name"])
            if f["type"] == "bool":
                bools.add(f["name"])
            if f.get("group"):
                groups.add(f["group"])
                group_fields.setdefault(f["group"], set()).add(f["name"])
    return fields, groups, group_fields, bools


def _check_lang_table(table, where):
    if not isinstance(table, dict) or not set(table) <= set(LANGS):
        raise ValueError(f"synonyms {where}: expected a mapping keyed by languages {LANGS}, got {table!r}")
    for lang, phrases in table.items():
        if not isinstance(phrases, list) or not all(isinstance(p, str) and _tokens(p) for p in phrases):
            raise ValueError(f"synonyms {where}.{lang}: expected a list of non-empty phrases")


def validate_synonyms(table, forms_dir=FORMS_DIR):
    """Raises ValueError when a key of the synonyms table names no field, group or type of any form, an
    `inverted_fields` key names no yes/no field, a `subjects` key prefixes no field name, a contextual field is not in
    its group, or a contextual entry keyed by no group lists no field or has group words."""
    fields, groups, group_fields, bools = _form_names(forms_dir)
    unknown_sections = set(table) - set(SYNONYM_SECTIONS)
    if unknown_sections:
        raise ValueError(f"synonyms: unknown sections {sorted(unknown_sections)}; expected {SYNONYM_SECTIONS}")
    for section in (
        "request_cues",
        "cue_negations",
        "followup_cues",
        "conjunctions",
        "alternatives",
        "copulas",
        "place_prepositions",
        "condition_cues",
        "differ_words",
        "premise_cues",
        "capitalized_pronouns",
        "demonstratives",
        "count_cues",
        "time_reference_cues",
        "possession_cues",
    ):
        _check_lang_table(table[section], section)
    for prefix, langs in table["subjects"].items():
        if not any(name.startswith(f"{prefix}_") for name in fields):
            raise ValueError(f"synonyms subjects.{prefix}: no form has a field named {prefix}_<field>")
        _check_lang_table(langs, f"subjects.{prefix}")
    for name, langs in table["types"].items():
        if name not in FIELD_TYPES:
            raise ValueError(f"synonyms types.{name}: not a field type; expected one of {FIELD_TYPES}")
        _check_lang_table(langs, f"types.{name}")
    for name, langs in table["groups"].items():
        if name not in groups:
            raise ValueError(f"synonyms groups.{name}: no form has this group; known groups {sorted(groups)}")
        _check_lang_table(langs, f"groups.{name}")
    for section in ("fields", "bare_questions"):
        for name, langs in table[section].items():
            if name not in fields:
                raise ValueError(f"synonyms {section}.{name}: no form has this field")
            _check_lang_table(langs, f"{section}.{name}")
    for name, langs in table["inverted_fields"].items():
        if name not in bools:
            raise ValueError(f"synonyms inverted_fields.{name}: no form has this yes/no field")
        _check_lang_table(langs, f"inverted_fields.{name}")
    for context, spec in table["contextual"].items():
        if context not in groups and not spec["fields"]:
            raise ValueError(
                f"synonyms contextual.{context}: not a group (known groups {sorted(groups)}) and lists no fields"
            )
        _check_lang_table(spec["anchors"], f"contextual.{context}.anchors")
        if "group" in spec:
            if context not in groups:
                raise ValueError(f"synonyms contextual.{context}.group: {context} is not a group")
            _check_lang_table(spec["group"], f"contextual.{context}.group")
        members = group_fields.get(context, fields)
        for name, langs in spec["fields"].items():
            if name not in members:
                where = f"a field of group {context}" if context in groups else "a field of any form"
                raise ValueError(f"synonyms contextual.{context}.fields.{name}: not {where}")
            _check_lang_table(langs, f"contextual.{context}.fields.{name}")


@lru_cache(maxsize=1)
def load_synonyms(path=SYNONYMS_PATH, forms_dir=FORMS_DIR):
    with open(path, encoding="utf-8") as f:
        table = yaml.safe_load(f)
    validate_synonyms(table, forms_dir)
    return table


def _holds(phrase, part):
    return any(phrase[i : i + len(part)] == part for i in range(len(phrase) - len(part) + 1))


def _contains(tokens, phrases, max_len):
    return any(tuple(tokens[i : i + n]) in phrases for n in range(1, max_len + 1) for i in range(len(tokens)))


def _request_cues(table):
    """(cue phrases, negation words, longest cue) of the synonyms table."""
    cues = frozenset(tuple(_tokens(p)) for ps in table["request_cues"].values() for p in ps)
    negations = frozenset(_fold(w) for ws in table["cue_negations"].values() for w in ws)
    return cues, negations, max(map(len, cues))


def _lang_stems(table):
    return frozenset(_stems(p) for ps in table.values() for p in ps)


def _lang_words(table):
    return frozenset(w for ps in table.values() for p in ps for w in _words(p))


def _add(index, phrase, fields=(), groups=()):
    entry = index.setdefault(phrase, (set(), set()))
    entry[0].update(fields)
    entry[1].update(groups)


class _FormIndex:
    """The phrase tables of one form: strong (labels, field and group synonyms; specific ones before group ones of
    the same length), options, contextual, sentence-anchored group words, German compound words and generic type
    words, plus the conjunction and comparison-clause words."""

    def __init__(self, form, table):
        self.order = [f["name"] for f in form["fields"]]
        self.types = {f["name"]: f["type"] for f in form["fields"]}
        self.group_fields = {}
        for f in form["fields"]:
            if f.get("group"):
                self.group_fields.setdefault(f["group"], set()).add(f["name"])
        # A label that is only a generic type word ("número") is no stronger than that word.
        generic = {_stems(p) for langs in table["types"].values() for ps in langs.values() for p in ps}
        self.strong, self.options, self.compounds = {}, {}, {}
        for f in form["fields"]:
            name = f["name"]
            for lang in LANGS:
                for phrase in _label_phrases(f["label"][lang]):
                    if phrase in generic:
                        continue
                    _add(self.strong, phrase, fields=[name])
                    if lang == "de":
                        self._add_compound(phrase, fields=[name])
                for labels in f.get("option_labels", {}).values():
                    for phrase in _label_phrases(labels[lang]):
                        _add(self.options, phrase, fields=[name])
            for section in ("fields", "inverted_fields"):
                for lang, phrases in table[section].get(name, {}).items():
                    for phrase in map(_stems, phrases):
                        _add(self.strong, phrase, fields=[name])
                        if lang == "de":
                            self._add_compound(phrase, fields=[name])
        for group in self.group_fields:
            for lang, phrases in table["groups"].get(group, {}).items():
                for phrase in map(_stems, phrases):
                    _add(self.strong, phrase, groups=[group])
                    if lang == "de":
                        self._add_compound(phrase, groups=[group])
        for fields, groups in self.strong.values():
            fields -= {name for group in groups for name in self.group_fields[group]}
        self.strong_passes = (
            {p: e for p, e in self.strong.items() if not e[1]},
            {p: e for p, e in self.strong.items() if e[1]},
        )
        self.contextual, self.group_words = {}, {}
        for context, spec in table["contextual"].items():
            members = self.group_fields.get(context, set(spec["fields"]) & set(self.order))
            if not members:
                continue
            anchors = _lang_stems(spec["anchors"])
            phrases = {}
            for name, langs in spec["fields"].items():
                if name in members:
                    for phrase in _lang_stems(langs):
                        _add(phrases, phrase, fields=[name])
            self.contextual[context] = (anchors, phrases, members)
            if "group" in spec:
                self.group_words[context] = (anchors, _lang_stems(spec["group"]))
        self.bare_questions = {
            tuple(_tokens(p)): name
            for name, langs in table["bare_questions"].items()
            if name in self.order
            for ps in langs.values()
            for p in ps
        }
        self.type_words = {}
        for type_name, langs in table["types"].items():
            for phrase in (tuple(_tokens(p)) for ps in langs.values() for p in ps):
                self.type_words[phrase] = type_name
        # (phrase, fields) of every phrase naming fields, for the fields a generic word may stand for.
        self.field_phrases = [(p, fields) for p, (fields, _) in self.strong.items() if fields]
        self.field_phrases += [(p, e[0]) for _, phrases, _ in self.contextual.values() for p, e in phrases.items()]
        self.cues = _request_cues(table)
        self.followup_cues = _lang_stems(table["followup_cues"])
        self.conjunctions = _lang_words(table["conjunctions"])
        # Words that join two phrases for the narrowing of a multi-field phrase: conjunctions and alternatives.
        self.joiners = self.conjunctions | _lang_words(table["alternatives"])
        self.copulas = _lang_words(table["copulas"])
        self.place_prepositions = _lang_words(table["place_prepositions"])
        self.condition_cues = _lang_stems(table["condition_cues"])
        self.differ_words = frozenset(t for ps in table["differ_words"].values() for p in ps for t in _tokens(p))
        self.premise_cues = _lang_stems(table["premise_cues"])
        self.capitalized_pronouns = _lang_words(table["capitalized_pronouns"])
        self.demonstratives = frozenset(_fold(w) for w in _lang_words(table["demonstratives"]))
        self.count_cues, self.time_reference_cues, self.possession_cues = (
            frozenset(tuple(_tokens(p)) for ps in table[section].values() for p in ps)
            for section in ("count_cues", "time_reference_cues", "possession_cues")
        )
        self.number_fields = {name for name, kind in self.types.items() if kind in ("number", "integer")}
        # (nouns, {field: <prefix>_field}) per `subjects` prefix with such a field pair in the form.
        self.subjects = []
        for prefix, langs in table["subjects"].items():
            pairs = {name[len(prefix) + 1 :]: name for name in self.order if name.startswith(f"{prefix}_")}
            pairs = {base: name for base, name in pairs.items() if base in self.types}
            if pairs:
                self.subjects.append((_lang_stems(langs), pairs))
        contextual_phrases = [p for anchors, phrases, _ in self.contextual.values() for p in [*anchors, *phrases]]
        group_phrases = [p for _, words in self.group_words.values() for p in words]
        subject_nouns = [p for nouns, _ in self.subjects for p in nouns]
        self.max_len = max(
            map(
                len,
                [*self.strong, *self.options, *self.type_words, *contextual_phrases, *group_phrases, *subject_nouns],
            )
        )

    def _add_compound(self, phrase, fields=(), groups=()):
        if len(phrase) == 1 and len(phrase[0]) >= MIN_COMPOUND_WORD:
            _add(self.compounds, phrase[0], fields, groups)


def _is_asking(text, request_cues):
    """A "?", or a request cue not right after a negation ("não preciso" asks nothing)."""
    if "?" in text:
        return True
    cues, negations, max_len = request_cues
    tokens = _tokens(text)
    return any(
        tuple(tokens[i : i + n]) in cues and (i == 0 or tokens[i - 1] not in negations)
        for n in range(1, max_len + 1)
        for i in range(len(tokens))
    )


def _strip_examples(text, example_cues):
    """Removes example text: from a cue to the end of its parenthesis or line, and the bullet or quoted
    lines right below a line that is only a cue ("Exemplo:")."""
    cue_re = "|".join(re.escape(c) for c in sorted(example_cues, key=len, reverse=True))
    lines, in_example = [], False
    for line in text.splitlines():
        bare = line.strip()
        if in_example and bare[:1] in ("*", "-", "•", '"', "“"):
            continue
        in_example = re.fullmatch(rf"(?:{cue_re})\W*", bare.strip(_DECORATION), flags=re.I) is not None
        lines.append(re.sub(rf"(?<!\w)(?:{cue_re})[^)\n]*", " ", line, flags=re.I))
    return "\n".join(lines)


def _clean_turn(text, table):
    return _strip_examples(_FENCE_RE.sub("\n", text), table["example_cues"])


def _is_parenthetical(line):
    return line.strip(_DECORATION).startswith("(")


def _is_header(line):
    return line.startswith(("**", "#")) or line.rstrip(_DECORATION).endswith(":")


def _split_parentheses(sentences):
    """The sentences with inline parentheses removed, and the parenthesized texts."""
    outside = [_PAREN_RE.sub(" ", s) for s in sentences]
    inside = [p for s in sentences for p in _PAREN_RE.findall(s)]
    return outside, inside


def _blocks(text, idx):
    """Yields (primary, parenthesized, fallback) text lists per asking line: primary is the line from its first
    asking sentence on without inline parentheses, plus the lines below when it ends in ":" (a list of what to
    give); fallback is what precedes that sentence, a header line just above, and otherwise the non-asking lines
    below up to the next asking line or rule."""
    lines = [line.strip() for line in text.splitlines() if line.strip(_DECORATION)]
    asking = [not _is_parenthetical(line) and _is_asking(line, idx.cues) for line in lines]
    for i, line in enumerate(lines):
        if not asking[i]:
            continue
        sentences = _SENTENCE_RE.split(line)
        first = next((k for k, s in enumerate(sentences) if _is_asking(s, idx.cues)), 0)
        below = []
        for j in range(i + 1, len(lines)):
            if lines[j].startswith("---") or asking[j]:
                break
            below.append(lines[j])
        fallback = sentences[:first]
        if i > 0 and not asking[i - 1] and _is_header(lines[i - 1]):
            fallback.append(lines[i - 1])
        if line.rstrip(_DECORATION).endswith(":"):
            sentences = [*sentences, *below]
        else:
            fallback += below
        primary, parenthesized = _split_parentheses(sentences[first:])
        yield primary, parenthesized, fallback


def _claim(stems, idx, contextual, group_words=None):
    """(fields, groups, kind, start, end) per claimed token span, longest phrase first (at one length an active
    contextual phrase, then a contextual group word, then a specific strong phrase, then a group phrase: "seu nome
    próprio" is the given name). Only when nothing was claimed, a token whose stem ends in a German label word (a
    compound such as "Lieferadresse") asks that word's field."""
    claimed = [False] * len(stems)
    hits = []
    passes = (
        ("contextual", contextual),
        ("group_word", group_words or {}),
        *(("strong", table) for table in idx.strong_passes),
    )
    for n in range(min(idx.max_len, len(stems)), 0, -1):
        for kind, table in passes:
            for i in range(len(stems) - n + 1):
                entry = table.get(stems[i : i + n])
                if entry and not any(claimed[i : i + n]):
                    claimed[i : i + n] = [True] * n
                    hits.append((*entry, kind, i, i + n))
    if hits:
        return hits
    for i, stem in enumerate(stems):
        ends = [w for w in idx.compounds if len(stem) - len(w) >= MIN_COMPOUND_WORD and stem.endswith(w)]
        if ends:
            hits.append((*idx.compounds[max(ends, key=len)], "compound", i, i + 1))
    return hits


def _drop_reference_clauses(text, idx, contextual):
    """The text without its comparison clauses: a clause that starts with a condition cue and holds a differ word,
    after clauses that name a field ("Ihr Geburtsname, falls er von Ihrem Familiennamen abweicht"; "Hinweis: Falls
    Ihr Geburtsname abweicht, ..." names no field before the condition, so the condition is the request)."""
    first, *rest = _CLAUSE_RE.split(text)
    kept = [first]
    for clause in rest:
        stems = _stems(clause)
        starts_conditional = any(stems[: len(cue)] == cue for cue in idx.condition_cues)
        holds_differ_word = not idx.differ_words.isdisjoint(_tokens(clause))
        if not (starts_conditional and holds_differ_word and _claim(_stems(" ".join(kept)), idx, contextual)):
            kept.append(clause)
    return " ".join(kept)


def _drop_premise_clauses(text, idx, contextual):
    """The text without its premise clauses: a comma clause, not the last, that starts with a premise cue outside a
    phrase of its own ("since when" asks a date), when the rest of the text names a field and the clause after it
    starts with no conjunction ("Since you moved from abroad, which country ...?" asks only the country)."""
    clauses = text.split(",")
    for k in range(len(clauses) - 2, -1, -1):
        stems = _stems(clauses[k])
        if not any(stems[: len(cue)] == cue for cue in idx.premise_cues):
            continue
        if any(hit[3] == 0 for hit in _claim(stems, idx, contextual)):
            continue
        following = _words(clauses[k + 1])
        rest = ",".join([*clauses[:k], *clauses[k + 1 :]])
        if (not following or following[0] not in idx.joiners) and _claim(_stems(rest), idx, contextual):
            clauses = [*clauses[:k], *clauses[k + 1 :]]
    return ",".join(clauses)


def _drop_heading(text, idx, contextual):
    """The text after its first colon when the part before it holds no "?" and the part after names a field: the
    part before is a heading ("Vamos começar pelos dados de nascimento: em que cidade ...?")."""
    head, colon, rest = text.partition(":")
    if colon and "?" not in head and _claim(_stems(rest), idx, contextual):
        return rest
    return text


def _is_reference(hit, inside, tokens, written, idx, missing):
    """Whether a hit naming only known fields refers to them instead of asking: a value follows it (a word with a
    digit, or a capital that is no pronoun, outside every hit), a demonstrative precedes it ("nessa empresa"), or a
    differ word comes before it with at most MAX_COORDINATION_GAP words between ("differ from your current family name")."""
    start, end = hit[3], hit[4]
    if not hit[0] or hit[1] or hit[0] & missing:
        return False
    if end < len(written) and end not in inside:
        word = written[end]
        if any(c.isdigit() for c in word) or (word[:1].isupper() and word.casefold() not in idx.capitalized_pronouns):
            return True
    if start and tokens[start - 1] in idx.demonstratives:
        return True
    return not idx.differ_words.isdisjoint(tokens[max(start - MAX_COORDINATION_GAP - 1, 0) : start])


def _drop_references(claimed, tokens, written, idx, missing):
    """The hits without the references to known fields (`_is_reference`), when another hit is left: "Weicht Ihr
    Geburtsname von Ihrem Familiennamen Barbosa ab?" asks only whether the birth name differs."""
    inside = {i for hit in claimed for i in range(hit[3], hit[4])}
    kept = [hit for hit in claimed if not _is_reference(hit, inside, tokens, written, idx, missing)]
    return kept or claimed


def _drop_beside_count(claimed, tokens, words, idx):
    """The hits without those that follow a count cue ("how many") up to the next joiner, when a phrase of a number
    field follows it too and theirs names none: "How many other children live in your household?" asks the number."""
    dropped = set()
    for i in range(len(tokens)):
        cue = next((c for c in idx.count_cues if tuple(tokens[i : i + len(c)]) == c), None)
        if cue is None:
            continue
        end = next((j for j in range(i + len(cue), len(words)) if words[j] in idx.joiners), len(words))
        after = [k for k, hit in enumerate(claimed) if i <= hit[3] < end]
        if any(claimed[k][0] & idx.number_fields for k in after):
            dropped |= {k for k in after if not claimed[k][0] & idx.number_fields}
    return [hit for k, hit in enumerate(claimed) if k not in dropped]


def _is_time_reference(hit, claimed, tokens, words, idx):
    """Whether a hit naming only date fields sits in a time clause that dates another hit: it starts at or right
    after a time reference cue that is past the sentence start and follows no joiner, and another hit ends before the
    cue ("What was the meter reading when you moved in?"; "Qual é a rua e quando você se mudou?" asks both)."""
    if not hit[0] or hit[1] or any(idx.types[name] != "date" for name in hit[0]):
        return False
    for cue in idx.time_reference_cues:
        for p in (hit[3] - len(cue), hit[3]):
            if p <= 0 or tuple(tokens[p : p + len(cue)]) != cue or words[p - 1] in idx.joiners:
                continue
            if any(other is not hit and other[4] <= p for other in claimed):
                return True
    return False


def _drop_time_references(claimed, tokens, words, idx):
    """The hits without those a time clause holds as a reference (`_is_time_reference`)."""
    return [hit for hit in claimed if not _is_time_reference(hit, claimed, tokens, words, idx)]


def _asks_possession(tokens, words, idx):
    """Whether the sentence opens with a possession cue ("Haben Sie", "Do you have", "Você já tem"), after at most a
    joiner: it asks whether the thing exists, not its value."""
    start = 1 if words and words[0] in idx.joiners else 0
    return any(tuple(tokens[start : start + len(cue)]) == cue for cue in idx.possession_cues)


def _specialize(claimed, stems, idx):
    """The hits with each field X read as <prefix>_X in a sentence holding a noun of that `subjects` prefix: "Wie
    heißt Ihr Kind mit Vornamen?" asks the child's given names."""
    pairs = [p for nouns, p in idx.subjects if _contains(stems, nouns, idx.max_len)]
    if not pairs:
        return claimed
    return [({next((p[name] for p in pairs if name in p), name) for name in hit[0]}, *hit[1:]) for hit in claimed]


def _group_words(stems, idx):
    """The group words of each context one of whose anchors the segment holds."""
    table = {}
    for context, (anchors, words) in idx.group_words.items():
        if _contains(stems, anchors, idx.max_len):
            for phrase in words:
                _add(table, phrase, groups=[context])
    return table


def _governs_anchor(hit, stems, words, idx):
    """Whether a group word ("wo") asks about an anchor of its context in the segment: one after it, unless a
    place follows it ("Wo genau in Sunyani sind Sie geboren?" asks within that place), or one before it with no
    conjunction between ("Você nasceu onde?", not "Você nasceu em Lisboa e onde mora agora?")."""
    anchors = set().union(*(idx.group_words[context][0] for context in hit[1]))
    starts = [i for i in range(len(stems)) if any(stems[i : i + len(a)] == a for a in anchors)]
    after = hit[4]
    while after < len(stems) and (stems[after],) in idx.followup_cues:
        after += 1
    places_follow = after < len(words) and words[after] in idx.place_prepositions
    if not places_follow and any(i >= hit[4] for i in starts):
        return True
    return any(i < hit[3] and idx.conjunctions.isdisjoint(words[i : hit[3]]) for i in starts)


def _gap(hit, other, words):
    """The words between two claimed hits."""
    return words[other[4] : hit[3]] if other[4] <= hit[3] else words[hit[4] : other[3]]


def _is_coordinated(hit, hits, words, idx):
    """Whether a conjunction joins `hit` to its nearest other hit, at most MAX_COORDINATION_GAP tokens away, with
    no copula between (in "Seu sobrenome é Kowalski e seu nome é Marta?" the first phrase has its value)."""
    gaps = [_gap(hit, h, words) for h in hits if h is not hit]
    if not gaps:
        return False
    nearest = min(map(len, gaps))
    return nearest <= MAX_COORDINATION_GAP and any(
        len(gap) == nearest and not idx.conjunctions.isdisjoint(gap) and idx.copulas.isdisjoint(gap) for gap in gaps
    )


def _segment_fields(text, idx, contextual, missing):
    """(specific fields, {group: fields}, fields named by a phrase rather than a compound, fields named by a
    contextual phrase) one sentence or line asks for, comparison clauses left out. A field phrase naming several
    fields keeps the missing ones when any is missing; so does a group phrase joined to its nearest phrase by a
    conjunction ("sobrenome e o seu nome"); any other group phrase is dropped when another phrase of the same
    segment asks a field outside the group. A field phrase naming several fields keeps only those another phrase of
    the segment names with no conjunction or alternative ("bzw.", "or") between, when it names any ("De qual país
    vem a sua última moradia?" asks the country; "Wo haben Sie zuletzt gewohnt, und in welchem Land?" asks both);
    a phrase that is itself a list ("street and number") keeps all; in a sentence that opens with a possession cue
    it keeps its yes/no fields ("Haben Sie bereits eine Steuer-ID?"). Premise clauses, a heading before a colon, a
    known field's phrase that refers to it (`_is_reference`), other fields' phrases right after a count cue and a date
    a time clause refers to (`_is_time_reference`) ask nothing; a `subjects` noun turns X into <prefix>_X."""
    for drop in (_drop_heading, _drop_premise_clauses, _drop_reference_clauses):
        text = drop(text, idx, contextual)
    triples = _token_words(text)
    tokens, words, written = ([t[k] for t in triples] for k in range(3))
    stems = tuple(map(_stem, tokens))
    claimed = [
        hit
        for hit in _claim(stems, idx, contextual, _group_words(stems, idx))
        if hit[2] != "group_word" or _governs_anchor(hit, stems, words, idx)
    ]
    claimed = _drop_references(claimed, tokens, written, idx, missing)
    claimed = _drop_time_references(_drop_beside_count(claimed, tokens, words, idx), tokens, words, idx)
    claimed = _specialize(claimed, stems, idx)
    possession = _asks_possession(tokens, words, idx)
    hits = []
    for hit in claimed:
        fields, groups, kind = hit[:3]
        if groups and _is_coordinated(hit, claimed, words, idx):
            fields, groups = fields.union(*(idx.group_fields[g] for g in groups)), set()
        hits.append((fields, groups, kind))
    specific_per_hit = []
    for k, (fields, _, _) in enumerate(hits):
        if possession and len(fields) > 1:
            fields = {name for name in fields if idx.types[name] == "bool"} or fields
        narrowed = fields & missing if len(fields) > 1 and fields & missing else fields
        hit = claimed[k]
        if not hit[1] and idx.joiners.isdisjoint(words[hit[3] : hit[4]]):
            unjoined = [h[0] for h in claimed if h is not hit and idx.joiners.isdisjoint(_gap(hit, h, words))]
            narrowed = (narrowed & set().union(*unjoined)) or narrowed
        specific_per_hit.append(narrowed)
    specific = set().union(*specific_per_hit)
    named = set().union(*(s for s, hit in zip(specific_per_hit, hits, strict=True) if hit[2] != "compound"))
    by_context = set().union(*(s for s, hit in zip(specific_per_hit, hits, strict=True) if hit[2] == "contextual"))
    groups = {}
    for k, (_, hit_groups, _) in enumerate(hits):
        for group in hit_groups:
            members = idx.group_fields[group]
            others = set().union(*(s for j, s in enumerate(specific_per_hit) if j != k))
            if not others - members:
                groups[group] = members
    return specific, groups, named, by_context


def _option_fields(texts, idx):
    found = set()
    for text in texts:
        stems = _stems(text)
        for n in range(1, min(idx.max_len, len(stems)) + 1):
            for i in range(len(stems) - n + 1):
                entry = idx.options.get(stems[i : i + n])
                if entry:
                    found |= entry[0]
    return found


def _type_fields(texts, idx, missing):
    """The one missing field of a generic word's type, when no missing field of another type has a phrase holding
    the word ("Confirma esse número?" may mean the "número de telefone")."""
    found = set()
    for text in texts:
        tokens = _tokens(text)
        for n in range(1, min(idx.max_len, len(tokens)) + 1):
            for i in range(len(tokens) - n + 1):
                type_name = idx.type_words.get(tuple(tokens[i : i + n]))
                if type_name:
                    stems = tuple(map(_stem, tokens[i : i + n]))
                    holding = {name for p, fields in idx.field_phrases if _holds(p, stems) for name in fields}
                    candidates = [name for name in idx.order if idx.types[name] == type_name and name in missing]
                    others = {name for name in holding & missing if idx.types[name] != type_name}
                    if len(candidates) == 1 and not others:
                        found.add(candidates[0])
    return found


def _active_contextual(blocks, idx, missing):
    """Contextual phrases of the groups and contexts anchored in the turn's question blocks outside parentheses,
    which often list what is already known ("(Ich habe bisher: Geburtsort, ...)"). Text around a block's asking
    sentences that name a field anchors only a context with a missing field: one whose fields are all known is
    acknowledged there, not asked ("Thanks, I've noted your place of birth. Which city do you live in now?")."""
    active = {}
    stems = []
    for primary, _, fallback in blocks:
        asking = tuple(_stem(t) for t in _tokens(" ".join(primary)))
        around = " ".join(line for line in fallback if not _is_parenthetical(line))
        stems.append((asking, tuple(_stem(t) for t in _tokens(around)), bool(_claim(asking, idx, {}))))
    for context, (anchors, phrases, members) in idx.contextual.items():
        words = anchors | {p for p, (fields, groups) in idx.strong.items() if fields & members or context in groups}
        if any(
            _contains(asking, words, idx.max_len)
            or ((members & missing or not names_field) and _contains(around, words, idx.max_len))
            for asking, around, names_field in stems
        ):
            for phrase, entry in phrases.items():
                _add(active, phrase, *entry)
    return active


def _block_fields(block, tiers, turn_named, idx, missing):
    """The fields one question block asks: the first tier (primary, parenthesized, fallback) with a phrase
    match, else option labels, else generic type words. Fallback lines give context, so of the fields they name the
    missing ones count when there are any. A group phrase asks the group's fields its primary
    text names, else the missing ones a parenthesis holding a contextual phrase names ("Wo sind Sie geboren?
    (Stadt)"), else those the turn's other question lines name, else the missing ones its fallback lines name (a
    compound names none), else its fields still missing, else those its fallback lines name, else the whole
    group."""
    named = [set().union(*(n for _, _, n, _ in tier)) for tier in tiers]
    in_parentheses = set().union(*(n for _, _, n, c in tiers[1] if c))
    for k, tier in enumerate(tiers):
        if any(s or g for s, g, _, _ in tier):
            asked = set().union(*(s for s, _, _, _ in tier))
            if k == len(tiers) - 1:
                asked = (asked & missing) or asked
            for _, groups, _, _ in tier:
                for members in groups.values():
                    asked |= (
                        (members & named[0])
                        or (members & in_parentheses & missing)
                        or (members & turn_named)
                        or (members & named[2] & missing)
                        or (members & missing)
                        or (members & named[2])
                        or members
                    )
            return asked
    for texts in block:
        options = _option_fields(texts, idx)
        if options:
            return options
    return _type_fields(block[0], idx, missing)


def has_question(text: str) -> bool:
    """Whether the turn asks something: a "?" or a request cue outside fenced code blocks and examples."""
    table = load_synonyms()
    return _is_asking(_clean_turn(text, table), _request_cues(table))


def has_field_cue(form: dict, text: str, name: str) -> bool:
    """Whether the turn, outside fenced blocks and examples, holds a word for field `name` of `form`: a phrase of
    its label, synonyms or group, a generic word of its type, or a follow-up word (`followup_cues`: "exact",
    "genau", "exato"). It tells a follow-up on a partial answer ("and the year?") from an unrelated question."""
    table = load_synonyms()
    idx = _FormIndex(form, table)
    cleaned = _clean_turn(text, table)
    group = next((g for g, members in idx.group_fields.items() if name in members), None)
    phrases = {p for p, (fields, groups) in idx.strong.items() if name in fields or group in groups}
    phrases |= {_stems(p) for ps in table["followup_cues"].values() for p in ps}
    type_words = {p for p, type_name in idx.type_words.items() if type_name == idx.types[name]}
    longest = max(map(len, [*phrases, *type_words]))
    return _contains(_stems(cleaned), phrases, longest) or _contains(tuple(_tokens(cleaned)), type_words, longest)


def asks_inverted(form: dict, text: str, name: str) -> bool:
    """Whether the turn asks yes/no field `name` of `form` by its opposite ("Ist das Ihr Hauptwohnsitz?" for a
    secondary residence): outside fenced blocks and examples it holds an `inverted_fields` phrase of the field and
    no other phrase of it, so "ja" answers the opposite of the field."""
    table = load_synonyms()
    inverted = _lang_stems(table["inverted_fields"].get(name, {}))
    if not inverted:
        return False
    own = {p for p, (fields, _) in _FormIndex(form, table).strong.items() if name in fields} - inverted
    stems = _stems(_clean_turn(text, table))
    longest = max(map(len, [*inverted, *own]))
    return _contains(stems, inverted, longest) and not _contains(stems, own, longest)


def detect_fields(form: dict, text: str, missing: Iterable[str] | None = None) -> list[str]:
    """Names of the fields of `form` the assistant turn `text` asks for, in form order, de-duplicated.
    `missing` (fields still missing and applicable; None = all) narrows a phrase that names several fields or a
    whole group, and decides a generic type word, which counts when exactly one missing field has that type and no
    missing field of another type has a phrase holding the word ("número" may be the "número de telefone"). A
    turn that is only a `bare_questions` word and a question mark asks its field ("Gehalt?")."""
    table = load_synonyms()
    idx = _FormIndex(form, table)
    missing = set(idx.order if missing is None else missing)
    cleaned = _clean_turn(text, table)
    bare = idx.bare_questions.get(tuple(_tokens(cleaned)))
    if bare is not None and cleaned.strip(_DECORATION).endswith("?"):
        return [bare]
    blocks = list(_blocks(cleaned, idx))
    contextual = _active_contextual(blocks, idx, missing)
    tiers = [[[_segment_fields(t, idx, contextual, missing) for t in texts] for texts in b] for b in blocks]
    turn_named = {name for block_tiers in tiers for _, _, named, _ in block_tiers[0] for name in named}
    asked = set().union(*(_block_fields(b, t, turn_named, idx, missing) for b, t in zip(blocks, tiers, strict=True)))
    return [name for name in idx.order if name in asked]
