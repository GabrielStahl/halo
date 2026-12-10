"""One dialog between an assistant and the scripted citizen, stepped one assistant turn at a time so the eval
can batch many dialogs; `record()` gives the conversation record (messages, asked and stated fields), plus the citizen's logs."""

from eval.forms import load_form
from gen.prompt import build_system_prompt
from sim.behaviour import DEFAULT_BEHAVIOUR
from sim.citizen import ScriptedCitizen

MAX_ASSISTANT_TURNS = 30


class Dialog:
    def __init__(self, case, system_prompt=None, form=None, behaviour=DEFAULT_BEHAVIOUR):
        self.case = case
        self.form = form or load_form(case["form_type"])
        self.citizen = self._build_citizen(behaviour)
        self.messages = [{"role": "system", "content": system_prompt or build_system_prompt(self.form)}]
        self.done = False
        self.ended_with_form = False
        self.turn_endings = []
        self._start()

    def _build_citizen(self, behaviour):
        return ScriptedCitizen(self.case, self.form, behaviour=behaviour)

    def _start(self):
        self.messages.append({"role": "user", "content": self.citizen.opening()})

    def add_assistant(self, text, ending=None):
        """Appends the assistant's turn and the citizen's answer; returns True when the dialog has ended (final
        form given, or the turn limit reached). `ending` is how the generated turn ended (`eval.endings`), None
        for a scripted turn."""
        if self.done:
            raise RuntimeError(f"dialog {self.case['case_id']} has already ended")
        self.messages.append({"role": "assistant", "content": text})
        self.turn_endings.append(ending)
        answer = self.citizen.reply(text)
        turns = len(self.citizen.asked_log)
        self.ended_with_form = answer is None
        if answer is None or turns >= MAX_ASSISTANT_TURNS:
            self.done = True
        else:
            self.messages.append({"role": "user", "content": answer})
        return self.done

    def partial_followups(self):
        """Per partial answer, whether the next assistant turn asked for that field again."""
        result = []
        for i, vague in enumerate(self.citizen.vague_log):
            # User message i is answered by assistant turn i (the opening by turn 0).
            nxt = self.citizen.asked_log[i] if i < len(self.citizen.asked_log) else None
            result += [{"field": n, "resolved": nxt is not None and n in nxt} for n in vague]
        return result

    def record(self, models=None, sampling=None):
        c = self.citizen
        stated = c.stated_log[: sum(m["role"] == "user" for m in self.messages)]
        # Assistant turn i answers user message i.
        reply_langs = c.reply_langs[: len(c.asked_log)]
        return {
            "case_id": self.case["case_id"],
            "messages": self.messages,
            "asked": c.asked_log,
            "turn_kinds": c.turn_kinds,
            "stated": stated,
            "vague": c.vague_log[: len(stated)],
            "partial_followups": self.partial_followups(),
            "reply_langs": reply_langs,
            "citizen_events": [e for e in c.events if e["message"] < len(stated)],
            "ended_with_form": self.ended_with_form,
            "turn_endings": self.turn_endings,
            "models": models or {},
            "sampling": sampling or {},
        }
