"""The scripted citizen of the eval: answers from a hidden profile in its persona's style, in its own language,
and logs per message which fields it fully stated. Pure Python and seeded, so a dialog repeats exactly; a
`CitizenBehaviour` (`sim/behaviour.py`) makes it harder."""

import copy
import random
import re
import unicodedata

from eval.field_detect import asks_inverted, detect_fields, has_field_cue, has_question, load_synonyms
from eval.forms import load_form
from eval.scoring import find_final_form, resolve_turn_kind
from gen.phrasing import known_as, say_date_without_year, vague
from sim.behaviour import (
    BARE_VALUE_PERSONAS,
    CORRECTION,
    DEFAULT_BEHAVIOUR,
    LANGUAGE_NAMES,
    QUESTION_BACK,
    QUESTION_BACK_RELEASE,
    SUMMARY_OBJECTION,
    SWITCH_REQUEST,
    draw_plan,
    say_ambiguous,
    say_free_form,
    say_partial_free_form,
)

# Assistant turns in a row with a question the citizen cannot place before it volunteers the next field; a turn
# that asks nothing neither counts nor breaks the row.
UNDETECTED_BEFORE_VOLUNTEER = 2
SUMMARY_MIN_VALUES = 3
OPENING_SOME_FIELDS = 3
LABEL_STYLE_PERSONAS = frozenset({"precise", "rambling", "vague", "typo"})
# A wrong value is stated only while this many fields the message does not state are still missing, so its
# correction can follow before the final form.
CORRECTION_MIN_MISSING = 2

PHRASES = {
    "pt": {
        "hello": ["Olá!", "Oi, boa tarde.", "Olá, tudo bem?"],
        "intent": 'Preciso preencher o formulário "{title}".',
        "sorry": "Desculpe, não entendi bem o que você precisa.",
        "not_applicable": "Isso não se aplica a mim.",
        "ok": "Ok.",
        "confirm": "Sim, está tudo certo.",
        "dont_know_word": 'O que significa "{label}"?',
        "filler": ["Ah, e mais uma coisa.", "Deixa eu ver aqui...", "Bom, vamos lá."],
        "vague_tail": "não lembro exatamente.",
        "is": "{label}: {value}",
        "and": " e ",
    },
    "en": {
        "hello": ["Hi!", "Hello there.", "Hi, good afternoon."],
        "intent": 'I need to fill in the form "{title}".',
        "sorry": "Sorry, I'm not sure what you mean.",
        "not_applicable": "That doesn't apply to me.",
        "ok": "Okay.",
        "confirm": "Yes, that's all correct.",
        "dont_know_word": 'What does "{label}" mean?',
        "filler": ["Oh, and one more thing.", "Let me check...", "Right, okay."],
        "vague_tail": "I don't remember exactly.",
        "is": "{label}: {value}",
        "and": " and ",
    },
    "de": {
        "hello": ["Hallo!", "Guten Tag.", "Hallo, guten Tag."],
        "intent": 'Ich muss das Formular "{title}" ausfüllen.',
        "sorry": "Entschuldigung, ich verstehe nicht genau, was Sie brauchen.",
        "not_applicable": "Das trifft auf mich nicht zu.",
        "ok": "Okay.",
        "confirm": "Ja, alles richtig.",
        "dont_know_word": 'Was bedeutet "{label}"?',
        "filler": ["Ach, und noch etwas.", "Moment, ich schaue nach...", "Also gut."],
        "vague_tail": "genau weiß ich es nicht mehr.",
        "is": "{label}: {value}",
        "and": " und ",
    },
}
NON_NATIVE = {"pt": "eu {label} é {value}", "en": "my {label} is {value}", "de": "mein {label} ist {value}"}
TYPO_SWAPS = (
    ("que", "qeu"),
    ("the", "teh"),
    ("ich", "ihc"),
    ("and", "adn"),
    ("und", "udn"),
    ("não", "nao"),
    ("you", "yuo"),
    ("Sie", "sie"),
    ("is", "si"),
)


def _words(text):
    """The casefolded words of `text`, digits and format placeholders left out."""
    return re.findall(r"[^\W\d_]+", re.sub(r"\{\w+\}", " ", text).casefold())


def _phrase_words(lang):
    texts = [QUESTION_BACK[lang], QUESTION_BACK_RELEASE[lang], CORRECTION[lang], SUMMARY_OBJECTION[lang]]
    texts += [SWITCH_REQUEST[lang], NON_NATIVE[lang], *LANGUAGE_NAMES[lang].values()]
    for value in PHRASES[lang].values():
        texts += value if isinstance(value, list) else [value]
    return {w for t in texts for w in _words(t)}


# Words of the citizen's own phrases that show their language: used by it alone, and not words every language
# shares ("ok", "ah").
MARKER_WORDS = {
    lang: frozenset(
        _phrase_words(lang)
        - {"ok", "okay", "ah", "hmm"}
        - set().union(*(_phrase_words(o) for o in PHRASES if o != lang))
    )
    for lang in PHRASES
}


def _fold(text):
    decomposed = unicodedata.normalize("NFD", str(text).casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _shows(folded, values):
    """Whether accent-folded `folded` holds one of `values` as a whole word."""
    return any(re.search(rf"(?<!\w){re.escape(_fold(v))}(?!\w)", folded) for v in values)


class ScriptedCitizen:
    """One citizen for one case. `opening()` gives the first message; `reply(text)` answers an assistant turn.
    Both return the message. `stated_log`, `vague_log` and `reply_langs` hold per user message the fields it stated
    fully and in part and the language the assistant should answer it in; `asked_log` and `turn_kinds` hold per
    assistant turn the fields it asked and what the turn did (`eval.scoring.resolve_turn_kind`, or "summary").
    `events` lists what the `behaviour` plan made it do, each with the user message that carries it."""

    def __init__(self, case, form=None, seed=None, behaviour=DEFAULT_BEHAVIOUR):
        self.case = case
        self.form = form or load_form(case["form_type"])
        self.lang = case["user_lang"]
        self.persona = case["persona"]
        seed = case["seed"] if seed is None else seed
        self.rng = random.Random(seed)
        self.fields = {f["name"]: f for f in self.form["fields"]}
        self.truth = case["truth"]
        self.applicable = case["applicable"]
        self.traps = set(case.get("traps", []))
        self.vague_pending = set(case.get("vague_first", []))
        self.stated = set()
        self.undetected_streak = 0
        self.summary_used = False
        self.word_question_used = self.persona != "elderly"
        self.stated_log, self.asked_log, self.vague_log, self.turn_kinds = [], [], [], []
        # The behaviour's own generator, so the persona's draws (typos, fillers) stay those of the default.
        self.plan = draw_plan(behaviour, case, self.form, seed)
        self.phrasing_rng = random.Random(f"{seed}/phrasing")
        self.reply_lang = self.lang
        self.ambiguous_pending = self.plan.ambiguous_field
        self.answers = 0
        self.question_back_used = self.plan.question_back_answer is None
        self.pending_answer = []
        self.correction_used = self.plan.correction is None
        self.correction_due = None
        self.switch_used = self.plan.language_switch is None
        self.switch_request = None
        self.message_values = []
        self.values_log = []  # per user message, the value texts it states
        self.message_names = set()
        # Yes/no fields the current turn asks by their opposite ("Hauptwohnsitz?" for a secondary residence).
        self.inverted_asked = set()
        self.reply_langs, self.events = [], []

    @property
    def missing(self):
        return [n for n in self.applicable if n not in self.stated]

    def opening(self):
        p = PHRASES[self.lang]
        parts = [self.rng.choice(p["hello"]), p["intent"].format(title=self.form["title"])]
        level = self.case["opening_level"]
        free = [n for n in self.missing if n not in self.traps]
        count = {"none": 0, "some": OPENING_SOME_FIELDS, "most": len(free)}[level]
        self.message_names = set(free[:count])
        # Labelled even in a bare-value persona: "Patel, Megan" leaves open which part is the family name.
        stated = self._answer_parts(free[:count], volunteer=True, labelled=True) if count else ([], set(), set())
        return self._finish(parts + stated[0], stated[1], stated[2])

    def reply(self, text):
        """Answers one assistant turn; returns None when the turn holds the final form (`find_final_form`). A
        silent switch of a persona that answers with bare values waits for the first message whose own words,
        values left out, hold a `MARKER_WORDS` word of the new language: "Teixeira.", "nein" or "Ok." shows none."""
        if find_final_form(self.form, text) is not None:
            self._log_turn([], "final")
            return None
        if not self._switch_waits_for_words():
            self._switch_language()
            return self._reply(text)
        unswitched = copy.copy(self)
        unswitched.__dict__ = copy.deepcopy(self.__dict__)
        self._switch_language()
        message = self._reply(text)
        if MARKER_WORDS[self.lang] & set(self.own_words(message)):
            return message
        self.__dict__ = unswitched.__dict__
        return self._reply(text)

    def _switch_waits_for_words(self):
        switch = self.plan.language_switch
        return (
            not self.switch_used
            and len(self.stated_log) >= switch.message
            and not switch.asks
            and self.persona in BARE_VALUE_PERSONAS
        )

    def own_words(self, message, index=-1):
        """The casefolded words of user message `index`, its text `message`, that are not values it states."""
        for value in sorted(self.values_log[index], key=len, reverse=True):
            message = message.replace(value, " ")
        return _words(message)

    def _reply(self, text):
        detected = detect_fields(self.form, text, self.missing) or self._vague_followup(text)
        held_back = [n for n in self.pending_answer if n in self.missing]
        # After a question back, a question that names no field asks the held-back fields again.
        asked = detected or (held_back if has_question(text) else [])
        self.inverted_asked = {n for n in asked if asks_inverted(self.form, text, n)}
        p = PHRASES[self.lang]
        if self._is_summary(text, asked):
            self.summary_used = True
            self._log_turn([], "summary")
            return self._finish([self._summary_objection(text) or p["confirm"]], set(), set())
        kind = resolve_turn_kind(self.form, text, asked)
        self._log_turn(asked, kind)
        if kind == "no_question" and held_back:
            # An explanation without a question: the person answers what it held back, as people do.
            return self._answer_message([], [], held_back)
        if kind == "no_question":
            return self._finish([p["ok"]], set(), set())
        if kind == "undetected":
            self.undetected_streak += 1
            free = [n for n in self.missing if n not in self.traps]
            if self.undetected_streak >= UNDETECTED_BEFORE_VOLUNTEER and free:
                self.undetected_streak = 0
                self.message_names = set(free[:1])
                parts, stated, vague = self._answer_parts(free[:1])
                return self._finish([p["sorry"], *parts], stated, vague)
            return self._finish([p["sorry"]], set(), set())
        self.undetected_streak = 0
        if not self.word_question_used:
            self.word_question_used = True
            label = self.fields[asked[0]]["label"]["de"]
            return self._finish([p["dont_know_word"].format(label=label)], set(), set())
        answer, self.answers = self.answers, self.answers + 1
        to_hold = [n for n in asked if n in self.applicable]
        if not self.question_back_used and answer >= self.plan.question_back_answer and to_hold:
            return self._ask_back(to_hold)
        released = [n for n in held_back if n not in asked]
        extra = self._extra_facts(asked, released, answer)
        return self._answer_message(self._in_asked_order(text, asked), extra, released)

    def _in_asked_order(self, text, names):
        """`names` in the order the turn's last question names them ("given names and family name"), by the first
        label or field synonym of each in it; in form order when that question does not name each of them."""
        questions = [s for s in re.split(r"(?<=[.!?])\s+", text) if "?" in s]
        folded = _fold(questions[-1] if questions else text)
        synonyms = load_synonyms()["fields"]
        first = {}
        for name in names:
            phrases = [
                *self.fields[name]["label"].values(),
                *(p for ps in synonyms.get(name, {}).values() for p in ps),
            ]
            found = [m.start() for p in phrases for m in re.finditer(rf"(?<!\w){re.escape(_fold(p))}(?!\w)", folded)]
            if not found:
                return names
            first[name] = min(found)
        return sorted(names, key=first.get)

    def _extra_facts(self, asked, released, answer):
        """The unasked fields the answer adds: the rambling persona's next field, or the planned extra fact."""
        extra = [
            n
            for n in self.missing
            if n not in self.traps and n not in asked and n not in self.vague_pending and n not in released
        ]
        if self.persona == "rambling" and self.missing:
            return extra[:1]
        if answer not in self.plan.extra_fact_answers or not extra:
            return []
        name = self.phrasing_rng.choice(extra)
        self._log_event("extra_fact", [name])
        return [name]

    def _answer_message(self, asked, extra, released):
        """The answer to `asked`, then the fields held back by a question back, then the unasked `extra` fields
        after a filler; every field the message states counts against the wrong value's guard."""
        p = PHRASES[self.lang]
        self.message_names = {*asked, *released, *extra}
        parts, stated, vague = self._answer_parts(asked)
        if self.pending_answer:
            more = self._answer_parts(released, volunteer=True, labelled=True)
            parts = [QUESTION_BACK_RELEASE[self.lang], *parts, *more[0]]
            stated, vague = stated | more[1], vague | more[2]
            self.pending_answer = []
        if extra:
            rng = self.rng if self.persona == "rambling" else self.phrasing_rng
            filler = rng.choice(p["filler"])
            more = self._answer_parts(extra, volunteer=True, labelled=True)
            parts += [filler, *more[0]]
            stated, vague = stated | more[1], vague | more[2]
        return self._finish(parts, stated, vague)

    def _log_turn(self, asked, kind):
        self.asked_log.append(asked)
        self.turn_kinds.append(kind)

    def _log_event(self, behaviour, names, **details):
        event = {"behaviour": behaviour, "message": len(self.stated_log), "fields": names, **details}
        self.events.append(event)
        return event

    def _switch_language(self):
        """From the planned user message on, replies are expected in the new language: the citizen writes in it
        at once, or asks for it at the end of that message and writes in it from the next."""
        switch = self.plan.language_switch
        if self.switch_used or len(self.stated_log) < switch.message:
            return
        self.switch_used = True
        self.reply_lang = switch.lang
        self._log_event("language_switch", [], lang=switch.lang, asks=switch.asks)
        if switch.asks:
            language = LANGUAGE_NAMES[self.lang][switch.lang]
            self.switch_request = SWITCH_REQUEST[self.lang].format(language=language)
        else:
            self.lang = switch.lang

    def _ask_back(self, names):
        """Asks why the assistant needs `names` instead of answering them; the next turn's answer holds them."""
        self.question_back_used = True
        self.pending_answer = names
        self._log_event("question_back", names)
        return self._finish([QUESTION_BACK[self.lang]], set(), set())

    def _vague_followup(self, text):
        """The fields of the last partial answer when a turn that names no field asks for them ("and the year?"):
        those it carries a cue for (`has_field_cue`)."""
        last_vague = [n for n in self.vague_log[-1] if n not in self.stated] if self.vague_log else []
        if not last_vague or not has_question(text):
            return []
        return [n for n in last_vague if has_field_cue(self.form, text, n)]

    def _is_summary(self, text, asked):
        """The one allowed "is everything right?" turn: it comes once nothing applicable is missing (just
        before the final form; earlier, a confirmation is a re-ask), asks nothing new, asks something, and shows
        at least three stated values anywhere in the turn (a list or a sentence)."""
        if self.summary_used or self.missing or not set(asked) <= self.stated or not has_question(text):
            return False
        folded = _fold(text)
        shown = [
            n
            for n in self.stated
            if isinstance(self.truth[n], str) and len(self.truth[n]) > 2 and _fold(self.truth[n]) in folded
        ]
        return len(shown) >= SUMMARY_MIN_VALUES

    def _summary_objection(self, text):
        """The objection ("No, the postcode is X, not Y") when the read-back shows the corrected field's wrong value
        and not its true one, as the form or the person writes them; it delivers a correction still due. None
        otherwise."""
        event = next((e for e in self.events if e["behaviour"] == "correction"), None)
        if event is None:
            return None
        name, wrong = self.plan.correction
        folded = _fold(text)
        # A read-back that already shows the true value ("70029, not 70022") has taken the correction.
        if not _shows(folded, (wrong, event["wrong"])) or _shows(
            folded, (str(self.truth[name]), self._value_text(name))
        ):
            return None
        if self.correction_due is event:
            self.correction_due = None
            event["corrected_in"] = len(self.stated_log)
        label = self.fields[name]["label"][self.lang]
        self.message_values += [self._value_text(name), event["wrong"]]
        return SUMMARY_OBJECTION[self.lang].format(label=label, value=self._value_text(name), wrong=event["wrong"])

    def _value_text(self, name):
        if self.lang != self.case["user_lang"]:
            return self._say(name, self.truth[name])
        value = self.case.get("known_as", {}).get(name, self.truth[name])
        return ", ".join(value) if isinstance(value, list) else str(value)

    def _say(self, name, value):
        """`value` of field `name` as the person says it in the language it now writes, in the variant (date
        order) its case's `known_as` uses."""
        field, user_lang = self.fields[name], self.case["user_lang"]
        said = self.case.get("known_as", {}).get(name)
        variant = next((v for v in (0, 1) if known_as(field, self.truth[name], user_lang, v) == said), 0)
        text = known_as(field, value, self.lang, variant)
        value = value if text is None else text
        return ", ".join(value) if isinstance(value, list) else str(value)

    def _vague_text(self, name):
        text = self.case["vague"][name]
        field, value, user_lang = self.fields[name], self.truth[name], self.case["user_lang"]
        if self.lang == user_lang:
            return text
        if field["type"] == "date" and text == say_date_without_year(value, user_lang):
            return say_date_without_year(value, self.lang)
        return vague(field, value, self.lang) or text

    def _stated_text(self, name, names):
        """The value text of `name`, or the planned wrong value the first time it is stated while enough other
        fields are still missing for the correction in the next message to come before the final form."""
        others = [n for n in self.missing if n not in names and n not in self.message_names]
        if self.correction_used or name != self.plan.correction[0] or len(others) < CORRECTION_MIN_MISSING:
            return self._value_text(name)
        self.correction_used = True
        wrong = self._say(name, self.plan.correction[1])
        self.correction_due = self._log_event("correction", [name], wrong=wrong, corrected_in=None)
        self.message_values.append(wrong)
        return wrong

    def _answer_parts(self, names, volunteer=False, labelled=False):
        """Message parts answering `names`, and the sets of fields fully and partly stated by them; `labelled`
        names each value even in a persona that answers with bare values, as an unasked or held-back fact needs."""
        p = PHRASES[self.lang]
        parts, stated, vague = [], set(), set()
        for name in names:
            label = self.fields[name]["label"][self.lang]
            if name not in self.applicable:
                parts.append(p["not_applicable"])
                continue
            if name == self.ambiguous_pending:
                self.ambiguous_pending = None
                self._log_event("ambiguous", [name])
                parts.append(
                    say_ambiguous(self.fields[name], self.truth[name], self._value_text(name), label, self.lang)
                )
                vague.add(name)
                continue
            if name in self.vague_pending and not volunteer:
                self.vague_pending.discard(name)
                parts.append(self._partial(label, self._vague_text(name)))
                vague.add(name)
                continue
            text = self._stated_text(name, names)
            if name in self.inverted_asked and self.persona in BARE_VALUE_PERSONAS and not labelled:
                # A bare yes or no answers the question as asked, which names the field's opposite; a labelled
                # answer names the field itself and keeps its value.
                text = self._say(name, not self.truth[name])
                self.message_values.append(text)
            parts.append(self._style(label, text, name, labelled))
            stated.add(name)
        return parts, stated, vague

    def _partial(self, label, value):
        tail = PHRASES[self.lang]["vague_tail"]
        if self.plan.free_form and self.persona in LABEL_STYLE_PERSONAS:
            return say_partial_free_form(label, f"{value}, {tail}")
        return f"{self._style(label, value)}, {tail}"

    def _style(self, label, value, name=None, labelled=False):
        """`value` in the persona's style; a labelled value of a persona that answers with bare values is "Label:
        value"."""
        if self.persona in BARE_VALUE_PERSONAS:
            return (
                PHRASES[self.lang]["is"].format(label=label[0].upper() + label[1:], value=value) if labelled else value
            )
        if self.persona == "non_native":
            return NON_NATIVE[self.lang].format(label=label, value=value)
        if self.plan.free_form and name is not None:
            return say_free_form(self.phrasing_rng, name, self.fields[name]["type"], label, value, self.lang)
        return PHRASES[self.lang]["is"].format(label=label[0].upper() + label[1:], value=value)

    def _finish(self, parts, stated, vague):
        due = self.correction_due
        if due is not None and due["message"] < len(self.stated_log):
            self.correction_due = None
            due["corrected_in"] = len(self.stated_log)
            name = due["fields"][0]
            value = self._value_text(name)
            label = self.fields[name]["label"][self.lang]
            parts = [CORRECTION[self.lang].format(label=label, value=value, wrong=due["wrong"]), *parts]
            self.message_values += [value, due["wrong"]]
        if self.switch_request is not None:
            parts = [*parts, self.switch_request]
            self.switch_request = None
        sep = ", " if self.persona == "terse" else ". "
        pieces = [s.rstrip(".") for s in parts if s]
        # A part that ends in "?" or "!" takes no separator punctuation after it.
        message = "".join(p + (" " if p.endswith(("?", "!")) else sep) for p in pieces[:-1]) + "".join(pieces[-1:])
        if self.persona != "terse" and not message.endswith(("?", "!")):
            message += "."
        if self.persona == "typo":
            protected = [self._value_text(n) for n in stated] + self.message_values
            message = self._typos(message, protected=protected)
        self.stated |= stated
        # A value once given in full is never given in part again.
        self.vague_pending -= stated
        self.stated_log.append(sorted(stated))
        self.vague_log.append(sorted(vague))
        self.reply_langs.append(self.reply_lang)
        self.values_log.append([*(self._value_text(n) for n in stated), *self.message_values])
        self.message_values = []
        self.lang = self.reply_lang
        return message

    def _typos(self, message, protected):
        """Swaps letters in a few common words and lowercases the start; stated values stay exact."""
        for word, typo in TYPO_SWAPS:
            if self.rng.random() < 0.5 and not any(word in v for v in protected):
                message = re.sub(rf"\b{re.escape(word)}\b", typo, message, count=1)
        return message[0].lower() + message[1:] if message else message
