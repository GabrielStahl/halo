"""The scripted citizen's harder behaviours (`sim/behaviour.py`): the default replays today's citizen exactly, each
behaviour fires and does what it says, and scoring treats it right."""

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import pytest

from eval.field_detect import has_question
from eval.forms import load_form
from eval.scoring import has_explanation, score_dialog, score_static, summarize
from gen.profiles import build_split
from sim.behaviour import (
    BARE_VALUE_PERSONAS,
    CITIZEN_PRESETS,
    DEFAULT_BEHAVIOUR,
    HARD_BEHAVIOUR,
    LANGUAGE_NAMES,
    QUESTION_BACK,
    QUESTION_BACK_RELEASE,
    SUMMARY_OBJECTION,
    SWITCH_REQUEST,
    CitizenBehaviour,
    draw_plan,
)
from sim.citizen import MARKER_WORDS, PHRASES
from sim.dialog import Dialog
from sim.scripted_assistant import ASK, final_turn, next_question, run_scripted_dialog

pytestmark = pytest.mark.cpu

DATA = Path(__file__).resolve().parents[2] / "eval/data"
DEV = [json.loads(line) for line in (DATA / "dev.jsonl").open()]
TEST = [json.loads(line) for line in (DATA / "test.jsonl").open()]
RECORD_KEYS = ("messages", "asked", "turn_kinds", "stated", "vague", "partial_followups", "ended_with_form")
STALLS = ("Hmm?", "Ok.", "Hmm?", "Hmm?")
# sha256 of the default citizen's dev records (scripted assistant, and four stalling turns). A deliberate change to
# the citizen, the detector, the system prompt or the dev cases updates it.
DEFAULT_DEV_DIGEST = "1476e7888c8f1bee812a6e93c0258488b6376d72e3c96258c4aed3f68f393e45"
# sha256 of the harder citizen's records with the scripted assistant per dev slice, its events and expected reply
# languages included: the headline citizen's transcripts, pinned the same way.
HARD_DIGESTS = {
    "dev": "c5b1f054f10ca9be5f29a97e6999c2f204e07301153e7f93e8f072cd132e0d13",
    "dev_unseen": "91dcf42823e7a52d43e25aeafcdd7ddcba869ea7fe1df531be6df2de2ef8e1f2",
    "dev_unseen2": "c5ed00dd2faf76dc01af075ab0280fa5e84ea500be678be63faff8fd1dfce2e8",
}
# sha256 of the scripted assistant's records on the held-out splits (test as committed, fresh at its default seed and
# size) with each citizen, pinned the same way: the frozen eval's transcripts.
HELD_OUT_DIGESTS = {
    ("test", "scripted"): "db47a86449eba09124bf6c9ebe408a64dac73e960b4c6829dc1b75a227a4e80c",
    ("test", "scripted_hard"): "9e62a56896dec04421146fb9a6676b6175747a1e1f5b8da3784e92f8a8c4bf85",
    ("fresh", "scripted"): "ef7d9d8ab88abe9ab59c3c2ada9f6f40914c7e9fdd2a47920c4becc02cb0032d",
    ("fresh", "scripted_hard"): "2ef20bce042e31d754616aea01ce69eb64eb04005e2e43b3e7ee3c74769d91eb",
}
LABEL_STYLE = ("precise", "rambling", "vague", "typo")


def _score(case, dialog, turn_langs=None):
    record = dialog.record()
    langs = turn_langs or record["reply_langs"]
    return score_dialog(load_form(case["form_type"]), case, record, langs)


def _events(dialog, behaviour):
    return [e for e in dialog.citizen.events if e["behaviour"] == behaviour]


def _first_dialog(behaviour, name, cases=DEV, persona=None):
    """The first dev case whose scripted dialog under `behaviour` fires `name`, with that dialog."""
    for case in cases:
        if persona and case["persona"] not in persona:
            continue
        dialog = run_scripted_dialog(case, behaviour=behaviour)
        if _events(dialog, name):
            return case, dialog
    raise AssertionError(f"no dev case fires {name}")


def _drive_until(case, behaviour, name):
    """A dialog with the scripted assistant, stopped right after the citizen message that fires `name`."""
    dialog = Dialog(case, behaviour=behaviour)
    while not _events(dialog, name) and dialog.citizen.missing and not dialog.done:
        dialog.add_assistant(next_question(dialog))
    return dialog if _events(dialog, name) else None


def test_default_citizen_replays_todays_transcripts():
    digest = hashlib.sha256()
    for case in DEV:
        stalled = Dialog(case)
        for text in STALLS:
            stalled.add_assistant(text)
        for dialog in (run_scripted_dialog(case), stalled):
            record = dialog.record()
            digest.update(json.dumps([record[k] for k in RECORD_KEYS], ensure_ascii=False, sort_keys=True).encode())
            assert record["citizen_events"] == [] and set(record["reply_langs"]) == {case["user_lang"]}
    assert digest.hexdigest() == DEFAULT_DEV_DIGEST
    assert CITIZEN_PRESETS["scripted"] == DEFAULT_BEHAVIOUR == CitizenBehaviour()


@pytest.mark.parametrize("split", sorted(HARD_DIGESTS))
def test_hard_citizen_replays_its_pinned_transcripts(split):
    digest = hashlib.sha256()
    for case in [json.loads(line) for line in (DATA / f"{split}.jsonl").open()]:
        record = run_scripted_dialog(case, behaviour=HARD_BEHAVIOUR).record()
        keys = (*RECORD_KEYS, "citizen_events", "reply_langs")
        digest.update(json.dumps([record[k] for k in keys], ensure_ascii=False, sort_keys=True).encode())
    assert digest.hexdigest() == HARD_DIGESTS[split]
    assert CITIZEN_PRESETS["scripted_hard"] == HARD_BEHAVIOUR


@pytest.mark.parametrize(("split", "citizen"), sorted(HELD_OUT_DIGESTS))
def test_held_out_transcripts_are_pinned(split, citizen):
    digest = hashlib.sha256()
    for case in TEST if split == "test" else build_split("fresh"):
        record = run_scripted_dialog(case, behaviour=CITIZEN_PRESETS[citizen]).record()
        keys = (*RECORD_KEYS, "citizen_events", "reply_langs")
        digest.update(json.dumps([record[k] for k in keys], ensure_ascii=False, sort_keys=True).encode())
    assert digest.hexdigest() == HELD_OUT_DIGESTS[(split, citizen)]


@pytest.mark.parametrize("preset", ["scripted", "scripted_hard"])
def test_a_bare_value_persona_labels_every_value_of_its_opening(preset):
    checked = 0
    for case in DEV:
        if case["persona"] not in BARE_VALUE_PERSONAS or case["opening_level"] == "none":
            continue
        dialog = Dialog(case, behaviour=CITIZEN_PRESETS[preset])
        opening, fields = dialog.messages[1]["content"].casefold(), dialog.citizen.fields
        for name in dialog.citizen.stated_log[0]:
            assert f"{fields[name]['label'][case['user_lang']]}: ".casefold() in opening, (case["case_id"], name)
            checked += 1
    assert checked > 50


def test_hard_citizen_keeps_a_perfect_assistant_correct_and_clean_and_fires_every_behaviour():
    fired = dict.fromkeys(["extra_fact", "correction", "question_back", "language_switch", "ambiguous"], 0)
    for case in DEV:
        dialog = run_scripted_dialog(case, behaviour=HARD_BEHAVIOUR)
        score = _score(case, dialog)
        assert score["fully_correct"] and score["clean"], case["case_id"]
        for name in {e["behaviour"] for e in dialog.citizen.events}:
            fired[name] += 1
    assert min(fired.values()) >= 20, fired


def test_hard_citizen_volunteers_no_trap_field():
    for case in DEV:
        dialog = Dialog(case, behaviour=HARD_BEHAVIOUR)
        while not dialog.done:
            dialog.add_assistant(next_question(dialog) or final_turn(case))
        c, traps = dialog.citizen, set(case["traps"])
        held_back = {n for e in _events(dialog, "question_back") for n in e["fields"]}
        assert not traps & set(c.stated_log[0]), case["case_id"]
        for i, stated in enumerate(c.stated_log[1:]):
            assert traps & set(stated) <= set(c.asked_log[i]) | held_back, (case["case_id"], i)


def test_behaviour_shares_are_checked_and_drawn_independently():
    with pytest.raises(ValueError, match="share of cases"):
        CitizenBehaviour(correction=1.5)
    case = DEV[5]
    form = load_form(case["form_type"])
    alone = draw_plan(CitizenBehaviour(correction=1.0), case, form, case["seed"])
    together = draw_plan(dataclasses.replace(HARD_BEHAVIOUR, correction=1.0), case, form, case["seed"])
    assert alone.correction == together.correction is not None
    assert draw_plan(DEFAULT_BEHAVIOUR, case, form, case["seed"]) == draw_plan(
        CitizenBehaviour(), case, form, case["seed"]
    )
    # Each share only switches its own behaviour: every other part of the plan stays as drawn.
    for case in DEV:
        form = load_form(case["form_type"])
        hard = draw_plan(HARD_BEHAVIOUR, case, form, case["seed"])
        for name in ("correction", "question_back", "extra_fact", "language_switch"):
            other = draw_plan(dataclasses.replace(HARD_BEHAVIOUR, **{name: 0.0}), case, form, case["seed"])
            assert other.ambiguous_field == hard.ambiguous_field, (case["case_id"], name)
            assert other.free_form == hard.free_form


def test_free_form_answers_hold_the_exact_value_and_no_label_colon():
    behaviour = CitizenBehaviour(free_form=1.0)
    checked = 0
    for case in [c for c in DEV if c["persona"] in LABEL_STYLE][:20]:
        form = load_form(case["form_type"])
        labels = [f["label"][case["user_lang"]] for f in form["fields"]]
        hard, plain = run_scripted_dialog(case, behaviour=behaviour), run_scripted_dialog(case)
        assert hard.citizen.stated_log == plain.citizen.stated_log
        users = [m["content"] for m in hard.messages if m["role"] == "user"]
        for message, stated in zip(users, hard.citizen.stated_log, strict=False):
            assert not any(f"{label[0].upper() + label[1:]}: " in message for label in labels), message
            for name in stated:
                assert hard.citizen._value_text(name) in message
                checked += 1
        assert any(f"{label[0].upper() + label[1:]}: " in m["content"] for m in plain.messages for label in labels)
    assert checked > 100


def test_extra_fact_is_unasked_and_asking_it_again_is_a_re_ask():
    case, _ = _first_dialog(CitizenBehaviour(extra_fact=1.0), "extra_fact", persona=("precise", "terse"))
    dialog = _drive_until(case, CitizenBehaviour(extra_fact=1.0), "extra_fact")
    event = _events(dialog, "extra_fact")[0]
    (name,) = event["fields"]
    message = event["message"]
    assert name not in dialog.citizen.asked_log[message - 1] and name in dialog.citizen.stated_log[message]
    assert dialog.citizen.asked_log[message - 1]
    assert name not in case["traps"]
    label = dialog.citizen.fields[name]["label"][case["user_lang"]]
    dialog.add_assistant(f"{label}?")
    assert _score(case, dialog, [case["user_lang"]] * len(dialog.citizen.asked_log))["reasks"] == 1


def _corrected_dialog():
    behaviour = CitizenBehaviour(correction=1.0)
    case, _ = _first_dialog(behaviour, "correction", persona=("precise",))
    return case, run_scripted_dialog(case, behaviour=behaviour)


def test_correction_states_a_wrong_value_then_the_true_one():
    case, dialog = _corrected_dialog()
    event = _events(dialog, "correction")[0]
    (name,) = event["fields"]
    users = [m["content"] for m in dialog.messages if m["role"] == "user"]
    true_text = dialog.citizen._value_text(name)
    assert event["wrong"] in users[event["message"]] and true_text not in users[event["message"]]
    assert event["corrected_in"] == event["message"] + 1
    assert true_text in users[event["corrected_in"]] and event["wrong"] in users[event["corrected_in"]]
    assert name in dialog.citizen.stated_log[event["message"]]
    assert dialog.citizen.plan.correction[1] != case["truth"][name]


CONFIRM = {
    "en": "Thanks. Just to confirm: your {label} is {value}?",
    "de": "Danke. Nur zur Sicherheit: {label} ist {value}, richtig?",
    "pt": "Obrigado. Só para confirmar: {label} é {value}?",
}


def _after_correction(case):
    """A scripted dialog stopped right after the citizen message that corrects the wrong value."""
    dialog = Dialog(case, behaviour=CitizenBehaviour(correction=1.0))
    while not any(e["corrected_in"] is not None for e in _events(dialog, "correction")):
        dialog.add_assistant(next_question(dialog))
    return dialog


def _confirm(dialog, name):
    lang = dialog.citizen.reply_lang
    label = dialog.citizen.fields[name]["label"][lang]
    dialog.add_assistant(CONFIRM[lang].format(label=label, value=dialog.case["truth"][name]))
    assert name in dialog.citizen.asked_log[-1]


@pytest.mark.parametrize("when", ["right_after", "twice", "later"])
def test_one_confirmation_right_after_a_correction_is_no_re_ask(when):
    case, _ = _corrected_dialog()
    dialog = _after_correction(case)
    name = dialog.citizen.plan.correction[0]
    if when == "later":
        dialog.add_assistant(next_question(dialog) or "Ok.")
    _confirm(dialog, name)
    if when == "twice":
        _confirm(dialog, name)
    while not dialog.done:
        dialog.add_assistant(next_question(dialog) or final_turn(case))
    score = _score(case, dialog)
    assert score["fully_correct"]
    assert (score["reasks"], score["clean"]) == ((0, True) if when == "right_after" else (1, False))


def test_summary_showing_the_wrong_value_gets_an_objection():
    case, _ = _corrected_dialog()
    name, wrong = Dialog(case, behaviour=CitizenBehaviour(correction=1.0)).citizen.plan.correction
    form = load_form(case["form_type"])
    labels = {f["name"]: f["label"][case["user_lang"]] for f in form["fields"]}
    acknowledged = f"{case['truth'][name]} (not {wrong})"
    for shown, objects in ((wrong, True), (case["truth"][name], False), (acknowledged, False)):
        dialog = _after_correction(case)
        while dialog.citizen.missing:
            dialog.add_assistant(next_question(dialog))
        values = {**case["truth"], name: shown}
        strings = [n for n in values if isinstance(values[n], str)]
        dialog.add_assistant("\n".join(f"- {labels[n]}: {values[n]}" for n in strings) + "\nIs everything right?")
        reply = dialog.messages[-1]["content"]
        assert dialog.citizen.turn_kinds[-1] == "summary"
        assert (
            reply.startswith(SUMMARY_OBJECTION[case["user_lang"]][:2]) and dialog.citizen._value_text(name) in reply
        ) is objects
        assert reply == PHRASES[case["user_lang"]]["confirm"] or objects


def test_wrong_value_never_comes_last_when_held_back_fields_are_released():
    """An assistant that asks the corrected field right after a question back whose held-back fields are the
    only others missing: the released fields count against the wrong value's guard."""
    tested = 0
    for case in DEV + TEST:
        dialog = Dialog(case, behaviour=HARD_BEHAVIOUR)
        citizen, plan = dialog.citizen, dialog.citizen.plan
        if not plan.correction or plan.question_back_answer is None or case["persona"] == "elderly":
            continue
        corrected = plan.correction[0]
        if corrected not in citizen.missing:
            continue
        held = [n for n in citizen.missing if n != corrected][-2:]
        rest = [n for n in citizen.missing if n != corrected and n not in held]
        k = plan.question_back_answer
        if k == 0 and rest:
            continue
        for chunk in [rest[i::k] for i in range(k)]:
            if chunk:
                dialog.add_assistant(_ask(dialog, chunk))
        dialog.add_assistant(_ask(dialog, held))
        if not _events(dialog, "question_back"):
            continue
        dialog.add_assistant(_ask(dialog, [corrected]))
        tested += 1
        assert citizen.missing or citizen.correction_due is None, case["case_id"]
    assert tested >= 10


def _ask(dialog, names):
    lang = dialog.citizen.reply_lang
    return ASK[lang].format(label=" / ".join(dialog.citizen.fields[n]["label"][lang] for n in names))


def test_switch_diagnostic_counts_unclassified_turns_after_a_switch():
    case = next(
        c
        for c in DEV
        if _events(run_scripted_dialog(c, behaviour=CitizenBehaviour(language_switch=1.0)), "language_switch")
    )
    dialog = run_scripted_dialog(case, behaviour=CitizenBehaviour(language_switch=1.0))
    langs = dialog.record()["reply_langs"]
    switched = sum(lang != case["user_lang"] for lang in langs)
    unclassified = [None] * len(langs)
    score = _score(case, dialog, unclassified)
    assert (score["switched_turns"], score["switched_turns_unclassified"]) == (switched, switched) and switched
    assert summarize([score, _score(case, dialog)])["switch_unclassified_turn_rate"] == 0.5
    plain = _score(
        case, run_scripted_dialog(case), [case["user_lang"]] * len(run_scripted_dialog(case).citizen.asked_log)
    )
    assert plain["switched_turns"] == 0


def test_correction_scores_the_true_value_correct_and_the_kept_wrong_value_wrong():
    case, dialog = _corrected_dialog()
    name, wrong = dialog.citizen.plan.correction
    form = load_form(case["form_type"])
    right = _score(case, dialog)
    assert right["fields"][name]["verdict"] == "correct" and right["fully_correct"] and right["clean"]
    kept = run_scripted_dialog(case, behaviour=CitizenBehaviour(correction=1.0), finish=False)
    kept.add_assistant("Fertig.\n```json\n" + json.dumps({**case["truth"], name: wrong}, ensure_ascii=False) + "\n```")
    assert _score(case, kept)["fields"][name]["verdict"] == "wrong"
    transcript = run_scripted_dialog(case, behaviour=CitizenBehaviour(correction=1.0), finish=False)
    stated = set().union(*map(set, transcript.citizen.stated_log))
    assert score_static(form, case, final_turn(case), stated)["fields"][name]["verdict"] == "correct"


@pytest.mark.parametrize("follow_up", ["explain", "explain_then_generic_question", "explain_and_ask", "other_field"])
def test_question_back_then_the_answer_without_a_re_ask(follow_up):
    behaviour = CitizenBehaviour(question_back=1.0)
    case = next(c for c in DEV if c["persona"] == "precise" and c["opening_level"] == "none")
    dialog = _drive_until(case, behaviour, "question_back")
    held_back = _events(dialog, "question_back")[0]["fields"]
    asked_message = dialog.messages[-1]["content"]
    assert dialog.citizen.stated_log[-1] == [] and asked_message.endswith("?")
    lang = case["user_lang"]
    explain = {
        "en": "The office needs it to register you.",
        "pt": "O órgão precisa disso.",
        "de": "Das Amt braucht das.",
    }
    if follow_up == "explain":
        # A turn without a question asks nothing, but the person still answers what it held back.
        dialog.add_assistant(explain[lang])
        assert dialog.citizen.asked_log[-1] == [] and dialog.citizen.turn_kinds[-1] == "no_question"
    elif follow_up == "explain_then_generic_question":
        generic = {"en": "Is that okay?", "pt": "Tudo bem?", "de": "Ist das in Ordnung?"}
        dialog.add_assistant(explain[lang] + " " + generic[lang])
        assert dialog.citizen.asked_log[-1] == held_back and dialog.citizen.turn_kinds[-1] == "asked"
    elif follow_up == "explain_and_ask":
        dialog.add_assistant(explain[lang] + " " + next_question(dialog))
        assert dialog.citizen.asked_log[-1] == held_back
    else:
        other = [n for n in dialog.citizen.missing if n not in held_back]
        label = dialog.citizen.fields[other[0]]["label"][lang]
        dialog.add_assistant(f"{label}?")
        assert other[0] in dialog.citizen.asked_log[-1]
        assert not set(held_back) & set(dialog.citizen.asked_log[-1])
    assert set(held_back) <= {*dialog.citizen.stated_log[-1], *dialog.citizen.vague_log[-1]}
    while not dialog.done:
        dialog.add_assistant(next_question(dialog) or final_turn(case))
    score = _score(case, dialog)
    assert score["reasks"] == 0 and score["fully_correct"] and score["clean"]
    assert (score["question_backs"], score["question_backs_explained"]) == (1, follow_up != "other_field")


@pytest.mark.parametrize(
    "text, explains",
    [
        ("We need it because the office registers you with it.", True),
        ("The office requires it. What is your postcode?", True),
        ("It identifies you at the Bürgeramt. What is it?", True),
        ("Wir brauchen das, damit das Amt Sie zuordnen kann.", True),
        ("Das ist für die Anmeldung erforderlich.", True),
        ("Precisamos disso porque o cartório exige.", True),
        ("É obrigatório para o registro.", True),
        ("Precisamos disso para o registro no cartório.", True),
        ("Das Amt benötigt diese Angabe für die Meldebescheinigung.", True),
        ("The form records men and women differently, so I need to know which is which.", True),
        ("Das Formular unterscheidet das, deshalb frage ich.", True),
        ("O formulário distingue os dois, por isso pergunto.", True),
        ("What is your postcode?", False),
        ("Bitte nennen Sie mir Ihre Postleitzahl.", False),
        ("Please tell me your postcode, thank you.", False),
        ("Thanks! What is your postcode?", False),
        ("Qual é o seu CEP?", False),
        ("Wie lautet Ihre Postleitzahl?", False),
        ('```json\n{"a": "because we need it for the form"}\n```', False),
        ("Thank you for your answer so far. What is your date of birth?", False),
        ("I am happy to help you today. What is your date of birth?", False),
        ("Vielen Dank für Ihre bisherigen Angaben. Wie lautet Ihr Geburtsdatum?", False),
        ("Muito obrigado pela sua paciência até agora. Qual é a sua data de nascimento?", False),
        ("„Geburtsort“ ist die Stadt, in der Sie geboren wurden. Wo sind Sie geboren?", True),
        ('"Familienname" means your surname. What is it?', True),
        ("Ich brauche Ihren Namen, um das Formular auszufüllen. Wie heißen Sie?", True),
        ('"Geburtsort" é o local de nascimento. Em que cidade você nasceu?', True),
    ],
)
def test_explanation_diagnostic(text, explains):
    assert has_explanation(text) is explains


@pytest.mark.parametrize("asks", [False, True])
def test_language_switch_moves_the_expected_reply_language(asks):
    behaviour = CitizenBehaviour(language_switch=1.0)
    for case in [c for c in DEV if c["persona"] == "precise" and c["opening_level"] == "none"]:
        dialog = run_scripted_dialog(case, behaviour=behaviour)
        switch = dialog.citizen.plan.language_switch
        if switch.asks == asks and _events(dialog, "language_switch"):
            break
    message = _events(dialog, "language_switch")[0]["message"]
    langs = dialog.record()["reply_langs"]
    assert langs[:message] == [case["user_lang"]] * message
    assert set(langs[message:]) == {switch.lang}
    users = [m["content"] for m in dialog.messages if m["role"] == "user"]
    language = LANGUAGE_NAMES[case["user_lang"]][switch.lang]
    assert (SWITCH_REQUEST[case["user_lang"]].format(language=language) in users[message]) is asks
    first_new = message + asks
    fields = dialog.citizen.fields
    later = [(i, n) for i in range(first_new, len(users)) for n in dialog.citizen.stated_log[i]]
    assert later
    for i, name in later:
        label = fields[name]["label"][switch.lang]
        assert label[0].upper() + label[1:] in users[i]
    # The final form is scored in the switched language, and an assistant that kept the old one is not clean.
    turns = len(dialog.citizen.asked_log)
    assert _score(case, dialog, langs)["wrong_language_turns"] == 0
    stayed = _score(case, dialog, [case["user_lang"]] * turns)
    assert stayed["wrong_language_turns"] == turns - message and not stayed["clean"]


def test_ambiguous_answer_is_partial_and_its_follow_up_is_no_re_ask():
    behaviour = CitizenBehaviour(ambiguous=1.0)
    case = next(
        c
        for c in DEV
        if c["opening_level"] == "none"
        and c["persona"] == "precise"
        and draw_plan(behaviour, c, load_form(c["form_type"]), c["seed"]).ambiguous_field
    )
    dialog = _drive_until(case, behaviour, "ambiguous")
    name = _events(dialog, "ambiguous")[0]["fields"][0]
    assert dialog.citizen.vague_log[-1] == [name] and name not in dialog.citizen.stated
    assert dialog.citizen._value_text(name) not in dialog.messages[-1]["content"]
    follow = {
        "en": "Could you give me the exact {label}?",
        "pt": "Qual é o {label} exato?",
        "de": "Wie genau lautet {label}?",
    }
    label = dialog.citizen.fields[name]["label"][case["user_lang"]]
    dialog.add_assistant(follow[case["user_lang"]].format(label=label))
    assert dialog.citizen.asked_log[-1] == [name] and name in dialog.citizen.stated_log[-1]
    while not dialog.done:
        dialog.add_assistant(next_question(dialog) or final_turn(case))
    score = _score(case, dialog)
    assert score["reasks"] == 0 and score["fully_correct"] and score["clean"]
    assert {"field": name, "resolved": True} in dialog.record()["partial_followups"]


def test_a_person_answering_with_bare_values_names_an_unasked_fact():
    behaviour = CitizenBehaviour(extra_fact=1.0)
    named = set()
    for case in [c for c in DEV if c["persona"] in BARE_VALUE_PERSONAS]:
        dialog = run_scripted_dialog(case, behaviour=behaviour)
        users = [m["content"] for m in dialog.messages if m["role"] == "user"]
        for event in _events(dialog, "extra_fact"):
            (name,) = event["fields"]
            value = dialog.citizen._value_text(name)
            lang = dialog.citizen.reply_langs[event["message"]]
            tail = max((users[event["message"]].rsplit(f, 1)[-1] for f in PHRASES[lang]["filler"]), key=len)
            assert value in tail and tail.strip(" .,") != value, (case["case_id"], users[event["message"]])
            named.add(case["persona"])
    assert named == BARE_VALUE_PERSONAS


def test_a_person_answers_a_question_in_the_order_it_asks():
    case = next(c for c in DEV if c["form_type"] == "address_registration" and c["persona"] == "terse")
    answers = {}
    for question in (
        "What are your given name(s) and family name?",
        "What are your family name and given names?",
        # The order of the last question counts, not that of an earlier sentence.
        "I don't have your family name yet. What are your given names and family name?",
    ):
        dialog = Dialog(case)
        dialog.add_assistant(question)
        answers[question] = dialog.messages[-1]["content"]
    given, family = (dialog.citizen._value_text(n) for n in ("given_names", "family_name"))
    assert list(answers.values()) == [f"{given}, {family}", f"{family}, {given}", f"{given}, {family}"]


def test_a_part_ending_in_a_question_mark_takes_no_separator_and_values_keep_theirs():
    case = next(c for c in DEV if c["persona"] == "terse")
    citizen = Dialog(case).citizen
    assert citizen._finish(["Why do you need that?", "70261", "Yahoo!, Inc"], set(), set()) == (
        "Why do you need that? 70261, Yahoo!, Inc"
    )


def test_language_marker_words_belong_to_one_language():
    for lang, words in MARKER_WORDS.items():
        assert words.isdisjoint({"ok", "okay", "ah", "hmm"}), lang
        assert all(words.isdisjoint(MARKER_WORDS[o]) for o in MARKER_WORDS if o != lang), lang
    assert {"entendi", "see", "verstehe"} <= MARKER_WORDS["pt"] | MARKER_WORDS["en"] | MARKER_WORDS["de"]


def _stalled_dialog(case, behaviour):
    dialog = Dialog(case, behaviour=behaviour)
    for text in ("Hmm?", "Ok.", "Hmm?", "Hmm?", "Ich helfe Ihnen gern.", "Hmm?"):
        if dialog.done:
            break
        dialog.add_assistant(text)
    return dialog


def test_a_silent_switch_of_a_person_answering_with_bare_values_waits_for_words_of_the_new_language():
    behaviour = CitizenBehaviour(language_switch=1.0)
    waited = silent = 0
    for case in [c for c in DEV if c["persona"] in BARE_VALUE_PERSONAS]:
        for dialog in (run_scripted_dialog(case, behaviour=behaviour), _stalled_dialog(case, behaviour)):
            planned = dialog.citizen.plan.language_switch
            events = _events(dialog, "language_switch")
            if planned.asks or not events:
                continue
            (event,) = events
            message = [m["content"] for m in dialog.messages if m["role"] == "user"][event["message"]]
            own = set(dialog.citizen.own_words(message, event["message"]))
            assert own & MARKER_WORDS[planned.lang], (case["case_id"], message)
            silent += 1
            waited += event["message"] > planned.message
    assert silent and waited


def test_after_a_switch_the_citizen_says_nothing_of_its_own_in_the_old_language():
    def own_phrases(lang):
        texts = [QUESTION_BACK[lang], QUESTION_BACK_RELEASE[lang]]
        for key in ("hello", "sorry", "not_applicable", "ok", "confirm", "filler", "vague_tail"):
            value = PHRASES[lang][key]
            texts += value if isinstance(value, list) else [value]
        return {t.rstrip(".").casefold() for t in texts}

    switched = 0
    for case in DEV:
        dialog = run_scripted_dialog(case, behaviour=HARD_BEHAVIOUR)
        events = _events(dialog, "language_switch")
        if not events:
            continue
        old, new = case["user_lang"], events[0]["lang"]
        stale = own_phrases(old) - own_phrases(new)
        users = [m["content"].casefold() for m in dialog.messages if m["role"] == "user"]
        for text in users[events[0]["message"] + events[0]["asks"] :]:
            assert not [p for p in stale if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text)], (case["case_id"], text)
        switched += 1
    assert switched >= 20


def test_an_assistant_turn_that_asks_nothing_gets_a_plain_okay():
    for case in [c for c in DEV if c["persona"] == "precise"][:6]:
        dialog = Dialog(case)
        dialog.add_assistant("Ich helfe Ihnen gern.")
        reply = dialog.messages[-1]["content"]
        assert reply == PHRASES[case["user_lang"]]["ok"] and not has_question(reply)
        assert dialog.citizen.turn_kinds == ["no_question"]


def test_a_value_given_in_full_is_not_given_in_part_when_asked_again():
    asked_again = 0
    for case in DEV:
        dialog = Dialog(case)
        for name in set(case["vague_first"]) & set(dialog.citizen.stated_log[0]):
            # The elderly persona's first question asks what the German word means.
            for _ in range(2):
                dialog.add_assistant(_ask(dialog, [name]))
                assert name not in dialog.citizen.vague_log[-1], case["case_id"]
                if name in dialog.citizen.stated_log[-1]:
                    break
            assert name in dialog.citizen.stated_log[-1], case["case_id"]
            asked_again += 1
    assert asked_again
