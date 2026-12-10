"""The open-weight citizen of the eval (`--citizen llm`): a chat model plays the case's hidden profile with the data
citizen's prompt (`gen.sft_data.build_citizen_prompt`), while what each message states is judged from the profile
(`gen.sft_data.Conversation`); its label line only lets an unasked choice, or a yes/no it answers, count. A guard
refuses a draw that invents a fact, breaks role or leaves the person's language, and a dialog whose citizen keeps
breaking it is dropped."""

import hashlib
import re
from collections import Counter
from datetime import date
from types import MappingProxyType

from eval.field_detect import detect_fields, has_field_cue
from eval.langid import detect_language
from eval.scoring import find_final_form, resolve_turn_kind
from gen.phrasing import YES_NO
from gen.prompt import TODAY
from gen.sft_data import (
    CITIZEN_TEMPERATURE,
    DIGIT_RUN_RE,
    HEDGE_RE,
    LABEL_RE,
    NEGATIONS,
    SAME_WORDS,
    SENTENCE_RE,
    TOP_P,
    Conversation,
    data_rejections,
    is_negated,
    split_clauses,
)
from sim.citizen import ScriptedCitizen
from sim.dialog import MAX_ASSISTANT_TURNS, Dialog

CITIZEN_MODEL = "openai/gpt-oss-20b"
CITIZEN_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
REASONING_EFFORT = "low"
# The date the citizen's chat template states as today: the assistant's prompt date.
CITIZEN_DAY = TODAY
CITIZEN_MAX_NEW_TOKENS = 400
# Draws of one citizen message before its dialog is dropped; every refused draw counts as one citizen error.
CITIZEN_ATTEMPTS = 2
# A note the model adds beside its role ("(Note: full date: 29.05.1957)"), which no person writes.
OUT_OF_ROLE_NOTE_RE = re.compile(r"\((?:note|nota|hinweis|anmerkung)\s*:", re.I)
# Typographic spaces and hyphens a model writes inside numbers ("0156\u202f57348994") but a person types as plain
# ones; `is_stated` reads only the plain ones.
TYPED = MappingProxyType(
    str.maketrans(dict.fromkeys("\u00a0\u2007\u2009\u202f", " ") | dict.fromkeys("\u2010\u2011", "-"))
)
WORD_RE = re.compile(r"[\w']+")
# Words that answer a yes/no question beside `YES_NO`'s yes, accent-folded as `split_clauses` gives a clause.
YES_WORDS = MappingProxyType(
    {
        "pt": ("claro", "certo", "exato", "correto", "isso", "tenho", "sou", "fui"),
        "en": ("yeah", "yep", "yup", "sure", "correct", "right", "exactly", "indeed"),
        "de": ("stimmt", "genau", "doch", "richtig", "jawohl", "korrekt", "klar"),
    }
)
# A clause this short, or the message's first, holds a yes/no that answers the labelled field ("Tenho, sim."); a
# longer one later in the message may be about something else ("..., aber meine PLZ ist nicht 10115").
SHORT_CLAUSE_WORDS = 4
# Words a "not X but Y" correction may give X before its "but"; the clause from the negation to the "but" is skipped.
MAX_CORRECTED_WORDS = 3
# A word this short after a negation is a preposition or article ("nicht in", "not at"); the word after it is negated.
SHORT_WORD_LETTERS = 3
CONTRAST_WORDS = ("sondern", "but", "aber", "mas", "porém", "porem")
# A digit run of a date, as an ISO, German or US day writes it.
DATE_RUN_RE = re.compile(r"(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})")
# Digit runs shorter than this are left out of the not-in-profile log: one digit sits in almost any profile value.
MIN_LOGGED_DIGITS = 2
# What the result file says about how far the citizen's draws pair across the models of one seed.
PAIRING = MappingProxyType(
    {
        "citizen_paired": False,
        "citizen_seeds": "per dialog: run seed, case seed, message and attempt; the analysis and final passes apart",
        "reason": "a draw no longer depends on the other rows' random draws, but a batch of another shape can still "
        "flip a bf16 argmax on the GPU; not checked on a GPU (a tiny model on CPU, fp32 and bf16, changed no row in 8 "
        "batches)",
    }
)
SHARED_WITH_TRAINING = (
    "the citizen's prompt (gen.sft_data.build_citizen_prompt) and the parser of what it stated "
    "(gen.sft_data.Conversation, is_stated) are those of the citizen that made the SFT data; only the model differs"
)


def says_yes_or_no(message, lang, form, labelled):
    """Whether `message` answers a yes/no: a yes, no or "same" word in a clause outside questions and hedges ("weiß
    nicht") that is the message's first, or is short (`SHORT_CLAUSE_WORDS`) or names a `labelled` field, in a
    sentence with no word for another field of `form` ("Ich wohne in Berlin, nicht in Köln" answers no yes/no)."""
    cues = {YES_NO[lang][0], *YES_WORDS[lang], *SAME_WORDS[lang]}
    others = [f["name"] for f in form["fields"] if f["name"] not in labelled]
    for i, sentence in enumerate(s for s in SENTENCE_RE.split(message) if s.strip()):
        about_other = None
        for j, (clause, question) in enumerate(split_clauses(sentence)):
            words = WORD_RE.findall(clause)
            if question or HEDGE_RE.search(clause) or not (cues & set(words) or is_negated(clause, lang)):
                continue
            if i == j == 0:
                return True
            if about_other is None:
                about_other = any(has_field_cue(form, sentence, name) for name in others)
            on_label = len(words) <= SHORT_CLAUSE_WORDS or any(has_field_cue(form, clause, n) for n in labelled)
            if on_label and not about_other:
                return True
    return False


def affirmed(message, lang):
    """`message` without what it negates, i.e. what it says the person's facts are: in "nicht 70162, sondern 70161"
    the words between the negation and the "sondern" (up to `MAX_CORRECTED_WORDS`), elsewhere the word after a
    negation, after a short word before it ("nicht in 99999"), so "nein ich wohne in 99999" keeps "in 99999"."""
    negation = "|".join(map(re.escape, NEGATIONS[lang]))
    contrast = "|".join(CONTRAST_WORDS)
    corrected = rf"(?<!\w)(?:{negation})(?!\w)(?:\s+[^\s,.;!?]+){{1,{MAX_CORRECTED_WORDS}}}?(?=,?\s+(?:{contrast})\s)"
    message = re.sub(corrected, " ", message, flags=re.I)
    negated = rf"(?<!\w)(?:{negation})(?!\w)(?:[^\S\n]+[^\W\d_]{{1,{SHORT_WORD_LETTERS}}}(?=\s))?[^\S\n]*[^\s,.;:!?]*"
    return re.sub(negated, " ", message, flags=re.I)


def _date_readings(run):
    """The ISO digits (YYYYMMDD) a date written as `run` may mean, in ISO, German and US order."""
    m = DATE_RUN_RE.fullmatch(run)
    if m is None:
        return set()
    a, b, c = m.groups()
    readings = set()
    for year, month, day in ((a, b, c), (c, b, a), (c, a, b)):
        if len(year) != 4:
            continue
        try:
            readings.add(date(int(year), int(month), int(day)).strftime("%Y%m%d"))
        except ValueError:
            continue
    return readings


class LLMCitizen(ScriptedCitizen):
    """Reads assistant turns as the scripted citizen does (asked fields, partial follow-ups, the one summary) but
    leaves the writing to a model: `prompt` is the chat it answers next, `check` gives a draw's message and why
    the guard refuses it, and `accept` logs a draw that passed."""

    def __init__(self, case, form):
        super().__init__(case, form)
        self.conv = Conversation(case, form)
        self.stated_log, self.vague_log = self.conv.stated_log, self.conv.partial_log
        self.conv.asked_log = self.asked_log

    @property
    def prompt(self):
        return self.conv.citizen_msgs

    def read(self, text):
        """Logs what the assistant turn `text` asked; False when it holds the final form and the citizen is done."""
        if find_final_form(self.form, text) is not None:
            self._log_turn([], "final")
            return False
        asked = detect_fields(self.form, text, self.missing) or self._vague_followup(text)
        if self._is_summary(text, asked):
            self.summary_used = True
            self._log_turn([], "summary")
        else:
            self._log_turn(asked, resolve_turn_kind(self.form, text, asked))
        self.conv.citizen_msgs.append({"role": "user", "content": text})
        return True

    def check(self, raw, ending):
        """The chat message of a draw and the guard's reasons to refuse it; no reasons when it may be said. The
        reasons: `data_rejections` on this one message (an invented fact read only from its clauses that are not
        negated, so "nicht 70162, sondern 70161" corrects and invents nothing), a language other than the person's,
        a code block or a note beside the role, a draw cut at the token cap."""
        m = LABEL_RE.match(raw)
        message = (m.group(2) if m else raw).strip()
        reasons = [r for r in self._rejections(message) if not r.startswith("invented fact")]
        reasons += [r for r in self._rejections(affirmed(message, self.lang)) if r.startswith("invented fact")]
        lang = detect_language(message)
        if lang not in (None, self.lang):
            reasons.append(f"wrong language: {lang}")
        if "```" in message:
            reasons.append("role break: a code block")
        if OUT_OF_ROLE_NOTE_RE.search(message):
            reasons.append("role break: a note beside the role")
        if ending == "length":
            reasons.append("cut: no final message within the token cap")
        return message, reasons

    def accept(self, raw):
        """Logs a draw that passed `check`; returns its chat message. A yes/no field in the label line counts only
        when the message holds a yes, no or "same" word (`says_yes_or_no`): `is_stated` reads any labelled message
        without a negation as a yes."""
        m = LABEL_RE.match(raw)
        if m is None:
            self.conv.add_citizen(raw)
        else:
            message = m.group(2)
            labelled = {n.strip() for n in m.group(1).split(",")}
            kept = [
                n.strip()
                for n in m.group(1).split(",")
                if self.fields.get(n.strip(), {}).get("type") != "bool"
                or says_yes_or_no(message, self.lang, self.form, labelled)
            ]
            self.conv.add_citizen(f"GAVE: {', '.join(kept) or 'none'}\n---\n{message}")
            self.conv.citizen_msgs[-1]["content"] = raw  # the model reads back what it wrote
        self.stated |= set(self.stated_log[-1])
        self.reply_langs.append(self.lang)
        return self.conv.teacher_msgs[-1]["content"]

    def values_not_in_profile(self, message):
        """The numbers and dates of `message` (digit runs of at least `MIN_LOGGED_DIGITS` digits, outside what it
        negates) whose digits are in no value, spoken form or vague phrasing of the profile; a date counts as in the
        profile when one of its ISO, German or US readings is."""
        values = [
            str(v)
            for source in (self.truth, self.case.get("known_as", {}), self.case.get("vague", {}))
            for value in source.values()
            for v in (value if isinstance(value, list) else [value])
        ]
        known = [re.sub(r"\D", "", v) for v in values] + [r for v in values for r in _date_readings(v)]
        unknown = []
        for run in DIGIT_RUN_RE.findall(affirmed(message, self.lang)):
            digits = re.sub(r"\D", "", run)
            if len(digits) < MIN_LOGGED_DIGITS or any(r in k for r in {digits, *_date_readings(run)} for k in known):
                continue
            unknown.append(digits)
        return unknown

    def draw_seed(self, run_seed, attempt):
        """The seed of this citizen's next draw: its own, so a draw does not hang on the dialogs batched with it."""
        key = f"{run_seed}/{self.case['seed']}/{len(self.stated_log)}/{attempt}"
        return int(hashlib.sha256(key.encode()).hexdigest()[:15], 16)

    def _rejections(self, message):
        row = {"messages": [{"role": "user", "content": message}], "asked": [], "turn_langs": []}
        return data_rejections(row, self.case, self.form)


class LLMDialog(Dialog):
    """A dialog with the LLM citizen, stepped in two batched halves: `add_assistant` reads a turn, then
    `add_citizen` takes one draw of the citizen's answer. `errors` lists the refused draws; `dropped` marks a
    dialog ended because every draw of one message was refused."""

    def _build_citizen(self, behaviour):
        return LLMCitizen(self.case, self.form)

    def _start(self):
        self.awaiting_citizen = True
        self.errors = []
        self.not_in_profile = []
        self.dropped = False

    def add_assistant(self, text, ending=None):
        if self.done or self.awaiting_citizen:
            raise RuntimeError(f"dialog {self.case['case_id']} is not waiting for an assistant turn")
        self.messages.append({"role": "assistant", "content": text})
        self.turn_endings.append(ending)
        speaks = self.citizen.read(text)
        self.ended_with_form = not speaks
        self.done = not speaks or len(self.citizen.asked_log) >= MAX_ASSISTANT_TURNS
        self.awaiting_citizen = not self.done
        return self.done

    def add_citizen(self, raw, ending):
        """Takes one draw of the citizen's next message, as a person would type it (`TYPED`); False when the guard
        refuses it."""
        raw = raw.translate(TYPED)
        message, reasons = self.citizen.check(raw, ending)
        if reasons:
            self.errors.append({"message": len(self.citizen.stated_log), "reasons": reasons, "text": message})
            return False
        values = self.citizen.values_not_in_profile(message)
        if values:
            self.not_in_profile.append({"message": len(self.citizen.stated_log), "values": values})
        self.messages.append({"role": "user", "content": self.citizen.accept(raw)})
        self.awaiting_citizen = False
        return True

    def drop(self):
        self.dropped = self.done = True
        self.awaiting_citizen = False

    def record(self, models=None, sampling=None):
        return {
            **super().record(models, sampling),
            "citizen_errors": self.errors,
            "citizen_values_not_in_profile": self.not_in_profile,
            "dropped": self.dropped,
            "citizen_label_disagreements": self.citizen.conv.label_disagreements,
        }


def describe_citizen(model_id, revision, usage):
    """The LLM citizen's settings as a result file records them; `usage` is its backend's token counts."""
    return {
        "preset": "llm",
        "model": model_id,
        "revision": revision,
        "reasoning_effort": REASONING_EFFORT,
        "day": CITIZEN_DAY.isoformat(),
        "temperature": CITIZEN_TEMPERATURE,
        "top_p": TOP_P,
        "max_new_tokens": CITIZEN_MAX_NEW_TOKENS,
        "attempts": CITIZEN_ATTEMPTS,
        **PAIRING,
        "shared_with_training": SHARED_WITH_TRAINING,
        "usage_tokens": usage,
    }


def speak(model, dialogs, run_seed):
    """Batched: the next citizen message of every dialog in `dialogs`, each drawn from its own seed
    (`LLMCitizen.draw_seed`). A refused draw is drawn again with the next attempt's seed, up to `CITIZEN_ATTEMPTS`
    draws; a dialog left without a message is dropped. Returns the timing records."""
    timings, pending = [], list(dialogs)
    for attempt in range(CITIZEN_ATTEMPTS):
        if not pending:
            break
        seeds = [d.citizen.draw_seed(run_seed, attempt) for d in pending]
        raws, timing = model.generate([d.citizen.prompt for d in pending], CITIZEN_TEMPERATURE, TOP_P, seeds)
        timings.append({"attempt": attempt, **timing})
        endings = model.last_endings
        pending = [d for d, raw, end in zip(pending, raws, endings, strict=True) if not d.add_citizen(raw, end)]
    for dialog in pending:
        dialog.drop()
    return timings


def summarize_citizen(records):
    """The LLM citizen's own counts over dialog records: draws, refused draws, their rate and kinds, the dialogs
    dropped for them, and the logged numbers and dates found in no profile value."""
    errors = [e for r in records for e in r["citizen_errors"]]
    unknown = [e for r in records for e in r["citizen_values_not_in_profile"]]
    accepted = sum(m["role"] == "user" for r in records for m in r["messages"])
    draws = accepted + len(errors)
    return {
        "draws": draws,
        "errors": len(errors),
        "error_rate": len(errors) / draws if draws else None,
        "error_kinds": dict(Counter(reason.split(":")[0] for e in errors for reason in e["reasons"])),
        "dropped_dialogs": sum(r["dropped"] for r in records),
        "dropped_case_ids": [r["case_id"] for r in records if r["dropped"]],
        "scored_dialogs": sum(not r["dropped"] for r in records),
        "messages_with_values_not_in_profile": len(unknown),
        "values_not_in_profile": sum(len(e["values"]) for e in unknown),
        "citizen_paired": PAIRING["citizen_paired"],
        "label_disagreements": sum(r["citizen_label_disagreements"] for r in records),
    }
