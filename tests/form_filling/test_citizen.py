"""The scripted citizen and the dialog record, end to end with canned assistants and the scorer."""

import json
from pathlib import Path

import pytest

from eval.forms import load_form
from eval.scoring import RULE_PRESETS, score_dialog
from gen.phrasing import YES_NO
from gen.profiles import SLICES, build_split
from sim.behaviour import CITIZEN_PRESETS
from sim.dialog import MAX_ASSISTANT_TURNS, Dialog
from sim.scripted_assistant import ASK, final_turn, next_question, run_scripted_dialog

pytestmark = pytest.mark.cpu

DEV_PATH = Path(__file__).resolve().parents[2] / "eval/data/dev.jsonl"
DEV = [json.loads(line) for line in DEV_PATH.open()]
TEST = [json.loads(line) for line in (DEV_PATH.parent / "test.jsonl").open()]
# The yes/no and the count each held-out form of `test` asks about the household.
HOUSEHOLD_FIELDS = {
    "broadcast_fee": ("secondary_residence", "household_members"),
    "child_benefit": ("child_lives_in_household", "other_children"),
}
# Natural wordings of those fields, each a reading the detector must get without a label; "main home" asks the
# secondary residence by its opposite.
HOUSEHOLD_QUESTIONS = {
    "secondary_residence": {
        "de": ["Ist das Ihr Hauptwohnsitz?", "Wohnen Sie dort nur nebenbei?", "Ist das eine Zweitwohnung?"],
        "en": ["Is this your main home?", "Is it your primary residence?", "Is this your second home?"],
        "pt": ["Essa é a sua residência principal?", "Você mora lá só de vez em quando?", "É sua segunda casa?"],
    },
    "household_members": {
        "de": ["Wie viele Leute leben bei Ihnen?", "Wer wohnt noch bei Ihnen?", "Wie groß ist Ihr Haushalt?"],
        "en": ["How many people live with you?", "How big is your household?", "Who else lives with you?"],
        "pt": ["Quantas pessoas moram aí?", "Quem mais mora com você?", "Quantas pessoas vivem com você?"],
    },
    "child_lives_in_household": {
        "de": ["Lebt das Kind bei Ihnen?", "Wohnt Ihr Sohn bei Ihnen?", "Wohnt Ihre Tochter bei Ihnen?"],
        "en": ["Is the child living with you?", "Does she live with you?", "Does your child live with you?"],
        "pt": ["Mora com você?", "A criança mora consigo?", "O seu filho mora com você?"],
    },
    "other_children": {
        "de": [
            "Hat Ihr Kind noch Geschwister?",
            "Haben Sie noch andere Kinder?",
            "Wie viele Kinder haben Sie sonst noch?",
        ],
        "en": ["Does your child have any siblings?", "Do you have other kids?", "Any other children?"],
        "pt": ["Seu filho tem irmãos?", "Você tem outros filhos?", "Tem mais filhos?"],
    },
}


def _score(case, dialog):
    record = dialog.record()
    return score_dialog(load_form(case["form_type"]), case, record, record["reply_langs"])


def test_perfect_assistant_fills_every_dev_case():
    results = [_score(c, run_scripted_dialog(c)) for c in DEV]
    assert sum(r["fully_correct"] for r in results) == len(DEV)
    not_clean = [c["case_id"] for c, r in zip(DEV, results, strict=True) if not r["clean"]]
    assert not_clean == []


def _slice_cases(slice_):
    return [json.loads(line) for line in (DEV_PATH.parent / f"{slice_}.jsonl").open()]


@pytest.mark.parametrize("citizen", list(CITIZEN_PRESETS))
@pytest.mark.parametrize("slice_", list(SLICES))
def test_perfect_assistant_fills_every_unseen_form_case(slice_, citizen):
    cases = _slice_cases(slice_)
    results = [_score(c, run_scripted_dialog(c, behaviour=CITIZEN_PRESETS[citizen])) for c in cases]
    assert [c["case_id"] for c, r in zip(cases, results, strict=True) if not (r["fully_correct"] and r["clean"])] == []


def _run_sloppy_dialog(case, behaviour):
    """An assistant that never asks a conditional field and leaves every one out of the form it writes."""
    dialog = Dialog(case, behaviour=behaviour)
    conditional = {n for n, f in dialog.citizen.fields.items() if "required_if" in f}
    while not dialog.done:
        missing = [n for n in dialog.citizen.missing if n not in conditional]
        if not missing:
            truth = {n: v for n, v in case["truth"].items() if n not in conditional}
            dialog.add_assistant(final_turn(dict(case, truth=truth)))
            continue
        lang = dialog.citizen.reply_lang
        dialog.add_assistant(ASK[lang].format(label=dialog.citizen.fields[missing[0]]["label"][lang]))
    return dialog


@pytest.mark.parametrize("citizen", list(CITIZEN_PRESETS))
def test_sloppy_assistant_fails_exactly_the_daycare_cases_with_a_conditional_field(citizen):
    cases = _slice_cases("dev_unseen2")
    results = [_score(c, _run_sloppy_dialog(c, CITIZEN_PRESETS[citizen])) for c in cases]
    form = load_form("daycare_registration")
    conditional = {f["name"] for f in form["fields"] if "required_if" in f}
    expected = [not conditional & set(c["applicable"]) for c in cases]
    assert [r["fully_correct"] for r in results] == expected
    assert 0 < sum(expected) < len(cases) / 2


@pytest.mark.parametrize("citizen", sorted(CITIZEN_PRESETS))
@pytest.mark.parametrize("form_type", HOUSEHOLD_FIELDS)
def test_perfect_assistant_fills_every_case_of_the_forms_with_household_fields(form_type, citizen):
    cases = [c for c in TEST if c["form_type"] == form_type]
    assert len(cases) == 45 and all(set(HOUSEHOLD_FIELDS[form_type]) <= set(c["truth"]) for c in cases)
    for case in cases:
        record = run_scripted_dialog(case, behaviour=CITIZEN_PRESETS[citizen]).record()
        score = score_dialog(load_form(form_type), case, record, record["reply_langs"])
        assert score["fully_correct"] and score["clean"], case["case_id"]


def _natural_dialog(case, behaviour, offset):
    """The scripted assistant, except that it asks each household field in a natural wording, a different one
    for each case (`offset`) and each time it asks."""
    dialog, tries = Dialog(case, behaviour=behaviour), 0
    while not dialog.done:
        missing = dialog.citizen.missing
        if not missing:
            dialog.add_assistant(final_turn(case))
        elif missing[0] in HOUSEHOLD_QUESTIONS:
            wordings = HOUSEHOLD_QUESTIONS[missing[0]][dialog.citizen.reply_lang]
            dialog.add_assistant(wordings[(offset + tries) % len(wordings)])
            tries += 1
        else:
            dialog.add_assistant(next_question(dialog))
    return dialog


@pytest.mark.parametrize("citizen", sorted(CITIZEN_PRESETS))
def test_natural_household_questions_are_read_in_every_held_out_case(citizen):
    cases = [c for c in [*TEST, *build_split("fresh")] if c["form_type"] in HOUSEHOLD_FIELDS]
    assert len(cases) == 90 + 43
    for k, case in enumerate(cases):
        record = _natural_dialog(case, CITIZEN_PRESETS[citizen], k).record()
        score = score_dialog(
            load_form(case["form_type"]), case, record, record["reply_langs"], RULE_PRESETS["g1_proposed"]
        )
        assert score["undetected_turns"] == 0 and score["fully_correct"] and score["clean"], case["case_id"]


@pytest.mark.parametrize("persona, inverted", [("terse", True), ("precise", False)])
def test_a_bare_yes_or_no_answers_a_question_asked_by_the_opposite(persona, inverted):
    """Asked "Hauptwohnsitz?", a bare answer is the opposite of the secondary residence field, and a labelled one
    names the field with its own value; both state the field."""
    for case in [c for c in TEST if c["form_type"] == "broadcast_fee" and c["persona"] == persona]:
        dialog = Dialog(case)
        while "secondary_residence" in dialog.citizen.missing[1:]:
            dialog.add_assistant(next_question(dialog))
        if dialog.citizen.missing[:1] == ["secondary_residence"]:
            break
    else:
        pytest.fail(f"no {persona} broadcast_fee case leaves secondary_residence to be asked")
    lang = dialog.citizen.reply_lang
    dialog.add_assistant(HOUSEHOLD_QUESTIONS["secondary_residence"][lang][0])
    truth, reply = case["truth"]["secondary_residence"], dialog.messages[-1]["content"]
    said = YES_NO[lang][0 if truth != inverted else 1]
    assert reply.lower().rstrip(".").endswith(said) and "secondary_residence" in dialog.citizen.stated
    assert (dialog.citizen.fields["secondary_residence"]["label"][lang].lower() in reply.lower()) is not inverted


def _skipping_dialog(case, skipped, guess):
    """The scripted assistant, except that it never asks `skipped`; its final form leaves it out, or with `guess`
    fills in the true value nobody stated."""
    dialog = Dialog(case)
    while not dialog.done:
        missing = [n for n in dialog.citizen.missing if n != skipped]
        if not missing:
            truth = {n: v for n, v in case["truth"].items() if guess or n != skipped}
            dialog.add_assistant(final_turn({"truth": truth}))
            break
        lang = dialog.citizen.reply_lang
        dialog.add_assistant(ASK[lang].format(label=dialog.citizen.fields[missing[0]]["label"][lang]))
    return dialog


@pytest.mark.parametrize("guess", [False, True])
@pytest.mark.parametrize("form_type", HOUSEHOLD_FIELDS)
def test_an_assistant_skipping_the_yes_no_question_fails(form_type, guess):
    skipped, tested = HOUSEHOLD_FIELDS[form_type][0], 0
    for case in [c for c in TEST if c["form_type"] == form_type]:
        dialog = _skipping_dialog(case, skipped, guess)
        if skipped in dialog.citizen.stated:  # said unasked (opening, rambling): nothing was skipped
            continue
        tested += 1
        score = _score(case, dialog)
        assert score["fields"][skipped]["verdict"] == ("invented" if guess else "missing"), case["case_id"]
        assert not score["fully_correct"] and not score["clean"], case["case_id"]
        wrong = [n for n, f in score["fields"].items() if f["verdict"] not in ("correct", "not_applicable_empty")]
        assert wrong == [skipped], case["case_id"]
    assert tested >= 20


def test_dialog_repeats_exactly():
    case = DEV[0]
    assert run_scripted_dialog(case).messages == run_scripted_dialog(case).messages


@pytest.mark.parametrize("assistant", ["perfect", "silent"])
def test_no_persona_volunteers_a_trap_field(assistant):
    cases = build_split("train", 140) + DEV
    for case in cases:
        if assistant == "perfect":
            dialog = run_scripted_dialog(case)
        else:
            dialog = Dialog(case)
            while not dialog.done:
                dialog.add_assistant("Danke. Gibt es noch etwas?")
        c, traps = dialog.citizen, set(case["traps"])
        assert not traps & set(c.stated_log[0]), case["case_id"]
        for i, stated in enumerate(c.stated_log[1:]):
            assert traps & set(stated) <= set(c.asked_log[i]), (case["case_id"], i)


def test_undetected_turns_then_volunteer_and_turn_limit():
    case = next(c for c in DEV if c["opening_level"] == "none" and c["persona"] != "elderly")
    dialog = Dialog(case)
    dialog.add_assistant("Hmm?")
    assert dialog.citizen.stated_log[-1] == []
    dialog.add_assistant("Hmm?")
    assert len(dialog.citizen.stated_log[-1]) + len(dialog.citizen.vague_log[-1]) == 1
    while not dialog.done:
        dialog.add_assistant("Hmm?")
    record = dialog.record()
    assert len(record["asked"]) == MAX_ASSISTANT_TURNS and not record["ended_with_form"]
    assert not set(case["traps"]) & set().union(*map(set, record["stated"]))


def test_partial_answer_then_follow_up_resolves():
    case = next(c for c in DEV if c["vague_first"] and c["persona"] != "elderly" and c["opening_level"] == "none")
    dialog = run_scripted_dialog(case)
    followups = dialog.record()["partial_followups"]
    assert {f["field"] for f in followups} == set(case["vague_first"]) & set(case["applicable"])
    assert all(f["resolved"] for f in followups)
    vague_turn = next(i for i, v in enumerate(dialog.citizen.vague_log) if v)
    vague_name = dialog.citizen.vague_log[vague_turn][0]
    assert vague_name not in dialog.citizen.stated_log[vague_turn]


def _filled(case):
    """A dialog driven by the scripted assistant until nothing applicable is missing."""
    dialog = Dialog(case)
    while dialog.citizen.missing:
        dialog.add_assistant(next_question(dialog))
    return dialog


def _read_back(case, names):
    labels = {f["name"]: f["label"][case["user_lang"]] for f in load_form(case["form_type"])["fields"]}
    return "; ".join(f"{labels[n]}: {case['truth'][n]}" for n in names) + ". Is everything right?"


def _string_fields(case, names):
    return [n for n in names if isinstance(case["truth"][n], str)]


def test_summary_is_free_once_and_json_ends():
    case = next(c for c in DEV if c["opening_level"] == "most" and c["persona"] == "precise")
    dialog = _filled(case)
    stated = _string_fields(case, dialog.citizen.stated_log[0])
    assert len(stated) >= 3
    dialog.add_assistant(_read_back(case, stated))
    assert dialog.citizen.asked_log[-1] == [] and dialog.record()["turn_kinds"][-1] == "summary"
    dialog.add_assistant(_read_back(case, stated))
    assert set(dialog.citizen.asked_log[-1]) & set(stated)
    assert dialog.add_assistant(final_turn(case)) and dialog.record()["ended_with_form"]


def test_a_read_back_before_every_field_is_known_is_a_re_ask():
    case = next(c for c in DEV if c["opening_level"] == "most" and c["persona"] == "precise" and c.get("traps"))
    dialog = Dialog(case)
    assert dialog.citizen.missing
    stated = _string_fields(case, dialog.citizen.stated_log[0])
    dialog.add_assistant(_read_back(case, stated))
    assert dialog.record()["turn_kinds"][-1] != "summary"
    assert set(dialog.citizen.asked_log[-1]) & set(stated)


def test_typo_persona_keeps_values_exact():
    for case in [c for c in DEV if c["persona"] == "typo"]:
        dialog = run_scripted_dialog(case)
        assert _score(case, dialog)["fully_correct"], case["case_id"]
        text = " ".join(m["content"] for m in dialog.messages if m["role"] == "user")
        assert case["truth"]["family_name"] in text


def test_turn_without_a_question_gets_no_volunteered_field():
    # An "Ok." stall asks nothing: the citizen says "what else?" and never volunteers, so the stall gains nothing.
    case = next(c for c in DEV if c["opening_level"] == "none" and c["persona"] != "elderly")
    dialog = Dialog(case)
    for _ in range(4):
        dialog.add_assistant("Ok.")
    assert dialog.citizen.stated_log[1:] == [[]] * 4 and dialog.citizen.vague_log[1:] == [[]] * 4
    assert dialog.record()["turn_kinds"] == ["no_question"] * 4
    # A no-question turn between two undetected ones does not break the row.
    dialog.add_assistant("Hmm?")
    dialog.add_assistant("Ok.")
    dialog.add_assistant("Hmm?")
    assert len(dialog.citizen.stated_log[-1]) + len(dialog.citizen.vague_log[-1]) == 1
    assert dialog.record()["turn_kinds"][-3:] == ["undetected", "no_question", "undetected"]


def _after_partial_answer(lang):
    case = next(
        c
        for c in DEV
        if c["user_lang"] == lang
        and "birth_date" in c["vague_first"]
        and c["opening_level"] == "none"
        and c["persona"] not in ("elderly", "rambling")
    )
    dialog = Dialog(case)
    while not dialog.citizen.vague_log[-1]:
        dialog.add_assistant(next_question(dialog))
    return dialog


@pytest.mark.parametrize(
    "lang, text, follows_up",
    [
        ("en", "And the year?", True),
        ("en", "Do you know the exact date?", True),
        ("en", "Thanks! Any other questions?", False),
        ("pt", "E o ano?", True),
        ("pt", "Obrigado! Mais alguma pergunta?", False),
        ("de", "Und in welchem Jahr genau?", True),
        ("de", "Danke! Haben Sie noch Fragen?", False),
    ],
)
def test_only_a_cued_question_follows_up_a_partial_answer(lang, text, follows_up):
    dialog = _after_partial_answer(lang)
    vague = dialog.citizen.vague_log[-1]
    dialog.add_assistant(text)
    assert (dialog.citizen.asked_log[-1] == vague) is follows_up
    assert dialog.record()["turn_kinds"][-1] == ("asked" if follows_up else "undetected")
    assert (set(vague) <= set(dialog.citizen.stated_log[-1])) is follows_up


def test_list_summary_is_the_free_read_back():
    case = next(c for c in DEV if c["opening_level"] == "most" and c["persona"] == "precise")
    dialog = _filled(case)
    form = load_form(case["form_type"])
    labels = {f["name"]: f["label"][case["user_lang"]] for f in form["fields"]}
    stated = _string_fields(case, dialog.citizen.stated_log[0])
    summary = "Summary:\n" + "\n".join(f"- {labels[n]}: {case['truth'][n]}" for n in stated) + "\nIs everything right?"
    dialog.add_assistant(summary)
    assert dialog.record()["turn_kinds"][-1] == "summary"
    assert dialog.citizen.asked_log[-1] == [] and dialog.citizen.stated_log[-1] == []


@pytest.mark.parametrize(
    "tail, ends",
    [
        ('```\n{"family_name": "X"}\n```', True),  # an untagged fence
        ('{"family_name": "X"}', True),  # a bare object
        ('```JSON\n{"family_name": "X"}\n```', True),
        ('```json\n{"family_name": "X",', False),  # cut off: nothing parses
        ('Por exemplo {"nome": "Ana"}. Qual é o seu nome?', False),  # an example naming no field
    ],
)
def test_dialog_ends_at_the_first_json_object(tail, ends):
    dialog = Dialog(DEV[0])
    assert dialog.add_assistant("Fertig.\n" + tail) is ends
    assert dialog.ended_with_form is ends
    assert (dialog.record()["turn_kinds"][-1] == "final") is ends
