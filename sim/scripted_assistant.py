"""A rule-following assistant that asks each missing group by its label in the language the citizen expects
replies in: it builds the fixed transcripts of static extraction and checks the citizen end to end."""

import json

from sim.behaviour import DEFAULT_BEHAVIOUR
from sim.dialog import Dialog

ASK = {"pt": "Qual é {label}?", "en": "What is your {label}?", "de": "Wie lautet {label}?"}


def final_turn(case):
    return "Fertig.\n```json\n" + json.dumps(case["truth"], ensure_ascii=False) + "\n```"


def next_question(dialog):
    """The scripted question for the next missing group, or None when nothing is missing."""
    missing = dialog.citizen.missing
    if not missing:
        return None
    by_name = dialog.citizen.fields
    group = by_name[missing[0]].get("group")
    names = [n for n in missing if group and by_name[n].get("group") == group] or missing[:1]
    lang = dialog.citizen.reply_lang
    labels = " / ".join(by_name[n]["label"][lang] for n in names)
    return ASK[lang].format(label=labels)


def run_scripted_dialog(case, form=None, finish=True, behaviour=DEFAULT_BEHAVIOUR):
    """Runs the scripted assistant to the end; with `finish=False` it stops before the final form."""
    dialog = Dialog(case, form=form, behaviour=behaviour)
    while not dialog.done:
        question = next_question(dialog)
        if question is None:
            if not finish:
                break
            dialog.add_assistant(final_turn(case))
        else:
            dialog.add_assistant(question)
    return dialog
