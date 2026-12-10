"""Pinned near-perfect dialogs: the scripted assistant end to end through the citizen, the field detector and the
scoring, on a seen and an unseen form in each language. The perfect dialog is clean; one re-ask, one guessed value
or one wrong-language turn makes it not clean."""

import json
from pathlib import Path

import pytest

from eval.forms import LANGS, load_form
from eval.langid import detect_language
from eval.scoring import DEFAULT_PRESET, RULE_PRESETS, score_dialog
from sim.behaviour import CITIZEN_PRESETS
from sim.dialog import Dialog
from sim.scripted_assistant import ASK

pytestmark = pytest.mark.cpu

DATA = Path(__file__).resolve().parents[2] / "eval/data"
# The other language a wrong-language turn is written in.
OTHER_LANG = {"de": "en", "en": "de", "pt": "de"}
WRONG_LANGUAGE_ASK = {
    "de": "Bitte nennen Sie mir noch Folgendes für das Formular: {label}. Wie lautet diese Angabe?",
    "en": "Could you please tell me the following for the form: {label}. What is it?",
}
VARIANTS = ("perfect", "reask", "guess", "wrong_language")


def _cases(split, lang):
    """The cases of `split` in `lang` whose citizen opens with no field, so every field is asked."""
    rows = map(json.loads, (DATA / f"{split}.jsonl").open())
    return [c for c in rows if c["user_lang"] == lang and c["opening_level"] == "none"]


def _final(values):
    return "Fertig.\n```json\n" + json.dumps(values, ensure_ascii=False) + "\n```"


def _question(dialog, skip):
    """The scripted question for the next missing group outside `skip`, None when nothing else is missing."""
    by_name, lang = dialog.citizen.fields, dialog.citizen.reply_lang
    missing = [n for n in dialog.citizen.missing if n not in skip]
    if not missing:
        return None
    group = by_name[missing[0]].get("group")
    names = [n for n in missing if group and by_name[n].get("group") == group] or missing[:1]
    return ASK[lang].format(label=" / ".join(by_name[n]["label"][lang] for n in names))


def _run(case, variant, guess=None):
    """Scores the scripted assistant's dialog on `case`, changed in exactly one turn by `variant`: "reask" repeats
    the first question once after it is answered, "guess" never asks field `guess` and fills its true value in, and
    "wrong_language" asks the second question in another language. Returns the score and the record."""
    form = load_form(case["form_type"])
    dialog = Dialog(case, form=form, behaviour=CITIZEN_PRESETS["scripted"])
    applicable = dialog.citizen.applicable
    skip = {guess} if variant == "guess" else set()
    asked, first = 0, None
    while not dialog.done:
        question = _question(dialog, skip)
        if question is None:
            dialog.add_assistant(_final({k: v for k, v in case["truth"].items() if k in applicable}))
            continue
        if variant == "reask" and asked == 1:
            question = first
        elif variant == "wrong_language" and asked == 1:
            lang = OTHER_LANG[case["user_lang"]]
            label = dialog.citizen.fields[dialog.citizen.missing[0]]["label"][lang]
            question = WRONG_LANGUAGE_ASK[lang].format(label=label)
        first = first or question
        asked += 1
        dialog.add_assistant(question)
    record = dialog.record()
    langs = [detect_language(m["content"]) for m in record["messages"] if m["role"] == "assistant"]
    return score_dialog(form, case, record, langs, RULE_PRESETS[DEFAULT_PRESET]), record


def _guessed_run(cases):
    """The "guess" dialog on the first case and field outside a group that the citizen never states unasked (some
    citizens add the next field to each answer)."""
    for case in cases:
        for f in load_form(case["form_type"])["fields"]:
            if f.get("group") or f["name"] not in case["truth"]:
                continue
            score, record = _run(case, "guess", f["name"])
            if f["name"] not in set().union(*map(set, record["stated"])):
                return score
    raise AssertionError("every citizen states every field unasked")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("split", ["dev", "dev_unseen"])
def test_one_flaw_makes_a_perfect_dialog_not_clean(split, lang, variant):
    cases = _cases(split, lang)
    score = _guessed_run(cases) if variant == "guess" else _run(cases[0], variant)[0]
    assert score["undetected_turns"] == 0
    if variant == "perfect":
        assert score["clean"]
        return
    assert not score["clean"]
    flaw = {"reask": "reasks", "wrong_language": "wrong_language_turns"}.get(variant)
    if flaw:
        # A re-asked group counts one re-ask per field.
        assert score[flaw] >= 1 and score["fully_correct"]
    else:
        assert score["counts"]["invented"] == 1 and score["reasks"] == 0 and score["wrong_language_turns"] == 0
