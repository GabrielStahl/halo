"""The LLM citizen with a fake model (no GPU): what a message states comes from the profile, not the model's label
line; the guard refuses invented facts, a leaked label, the wrong language and a code block, retries once and drops
a dialog whose citizen keeps breaking it; the eval loop scores only the dialogs it kept and reports the rest."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from eval.forms import load_form
from eval.run import (
    markdown_table,
    resolve_rates_with_dropped,
    result_stem,
    run_dialogs,
    score_dialogs,
    summarize_rows,
)
from gen.phrasing import COUNTRIES
from gen.sft_data import build_citizen_prompt
from sim.llm_citizen import CITIZEN_ATTEMPTS, LLMDialog, says_yes_or_no, speak

pytestmark = pytest.mark.cpu

DEV = [json.loads(line) for line in (Path(__file__).resolve().parents[2] / "eval/data/dev.jsonl").open()]
EN_CASE = next(c for c in DEV if c["user_lang"] == "en" and c["opening_level"] == "none")
FAMILY_RE = re.compile(r"^- family_name \([^)]*\): (.*)$", re.M)


def _foreign_country(case):
    """The English name of a country the case's profile never names."""
    own = {v for value in case["truth"].values() for v in (value if isinstance(value, list) else [value])}
    return next(entry["en"] for name, entry in COUNTRIES.items() if name not in own and name != "Deutschland")


class FakeCitizenModel:
    """Answers each prompt with `draw(prompt, attempt)`, the attempt counted per prompt and message; records its
    batches and the seed each prompt was drawn with."""

    def __init__(self, draw):
        self.draw = draw
        self.batches = []
        self.seeds = []
        self.attempts = Counter()
        self.usage = [0, 0]

    def generate(self, conversations, temperature, top_p, seeds):
        self.batches.append(len(conversations))
        self.seeds.append(seeds)
        self.last_endings = ["eos"] * len(conversations)
        replies = []
        for c in conversations:
            replies.append(self.draw(c, self.attempts[(id(c), len(c))]))
            self.attempts[(id(c), len(c))] += 1
        return replies, {"dialogs": len(conversations)}


def _dialog(case=EN_CASE):
    form = load_form(case["form_type"])
    return LLMDialog(case, form=form)


def test_stated_comes_from_the_profile_not_the_label_line():
    dialog = _dialog()
    truth = EN_CASE["truth"]
    label = "GAVE: family_name, given_names, birth_date"
    raw = f"{label}\n---\nHi, I need help with this form. My surname is {truth['family_name']}."
    assert dialog.add_citizen(raw, "eos")
    assert dialog.citizen.stated_log == [["family_name"]]
    assert dialog.messages[-1] == {"role": "user", "content": raw.split("---\n", 1)[1]}
    assert dialog.citizen.conv.label_disagreements == 2
    dialog.add_assistant("What is your first name?")
    assert dialog.citizen.asked_log == [["given_names"]]
    assert dialog.add_citizen(f"GAVE: none\n---\nIt's {truth['given_names']}.", "eos")
    assert dialog.citizen.stated_log[-1] == ["given_names"]
    assert "given_names" not in dialog.citizen.missing and "birth_date" in dialog.citizen.missing


def test_typographic_spaces_in_a_number_are_typed_as_plain_ones():
    case = next(c for c in DEV if c["truth"].get("phone") and c["user_lang"] == "de")
    dialog = _dialog(case)
    phone = case.get("known_as", {}).get("phone", case["truth"]["phone"])
    assert " " in phone
    assert dialog.add_citizen(f"Meine Telefonnummer lautet {phone.replace(' ', '\u202f')}.", "eos")
    assert dialog.citizen.stated_log == [["phone"]]
    assert dialog.messages[-1]["content"] == f"Meine Telefonnummer lautet {phone}."


@pytest.mark.parametrize(
    "message, kinds",
    [
        ("I was born in {country}, by the way.", ["invented fact"]),
        # A form key written out is a leaked key as well.
        ("gave: family_name\nHi, I need some help with the form.", ["leaked label", "leaked field key"]),
        ("Hallo, ich brauche Hilfe mit dem Formular und ich bin nicht sicher, wie das geht.", ["wrong language"]),
        ('Here you go:\n```json\n{{"family_name": "X"}}\n```', ["leaked field key", "role break"]),
        ("   ", ["empty turn"]),
        ("May 29th.\n\n(Note: full date: 29.05.1957)", ["role break"]),
    ],
)
def test_guard_refuses_a_draw_and_logs_nothing_from_it(message, kinds):
    dialog = _dialog()
    raw = message.format(country=_foreign_country(EN_CASE))
    assert not dialog.add_citizen(raw, "eos")
    assert [r.split(":")[0] for r in dialog.errors[0]["reasons"]] == kinds
    assert dialog.citizen.stated_log == [] and dialog.awaiting_citizen and len(dialog.messages) == 1


def test_a_cut_draw_is_refused():
    dialog = _dialog()
    assert not dialog.add_citizen("Hi, I need help with the form.", "length")
    assert dialog.errors[0]["reasons"] == ["cut: no final message within the token cap"]


def test_speak_retries_a_refused_draw_and_drops_a_dialog_that_keeps_breaking():
    country = _foreign_country(EN_CASE)
    good, bad = _dialog(), _dialog()

    def draw(prompt, attempt):
        if prompt is bad.citizen.prompt or attempt == 0:
            return f"Hello, I am from {country}."
        return "Hello, I need help with the form."

    model = FakeCitizenModel(draw)
    speak(model, [good, bad], run_seed=7)
    assert model.batches == [2, 2]
    assert not good.dropped and len(good.errors) == 1 and good.messages[-1]["role"] == "user"
    assert bad.dropped and bad.done and len(bad.errors) == CITIZEN_ATTEMPTS and len(bad.messages) == 1


def test_eval_loop_scores_kept_dialogs_and_reports_the_citizen():
    cases = [c for c in DEV if c["user_lang"] == "en"][:4]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    liar = cases[2]
    liar_prompt = build_citizen_prompt(liar, forms[liar["form_type"]])

    def draw(prompt, attempt):
        name = FAMILY_RE.search(prompt[0]["content"]).group(1)
        if prompt[0]["content"] == liar_prompt:
            return f"I'm {name} from {_foreign_country(liar)}."
        return f"GAVE: family_name\n---\n{name}"

    class AskThenFinish:
        usage = [0, 0]

        def generate(self, conversations, temperature, top_p, seed):
            self.last_endings = ["eos"] * len(conversations)
            replies = [
                "What is your family name?" if len(c) == 2 else '```json\n{"family_name": "x"}\n```'
                for c in conversations
            ]
            return replies, {"dialogs": len(conversations)}

    args = argparse.Namespace(batch_size=4, temperature=0.3, top_p=0.95, seed=1, prompt="standard", citizen="llm")
    dialogs, timings = run_dialogs(AskThenFinish(), cases, forms, args, FakeCitizenModel(draw))
    assert [d.case["case_id"] for d in dialogs] == [c["case_id"] for c in cases]
    assert [d.dropped for d in dialogs] == [False, False, True, False]
    assert all(d.ended_with_form for d in dialogs if not d.dropped)
    assert any(t.get("citizen") for t in timings)
    rows = score_dialogs(dialogs, forms, {}, "m", citizen="gpt-oss@rev")
    for row, case in zip(rows, cases, strict=True):
        row["case"] = case
    assert rows[2]["score"] is None and rows[0]["record"]["models"]["citizen"] == "gpt-oss@rev"
    assert rows[0]["record"]["stated"] == [["family_name"], []]
    summary = summarize_rows(rows, "dialog")
    citizen = summary["llm_citizen"]
    # three kept dialogs say two messages each; the liar's two draws of its opening were both refused
    assert citizen["draws"] == 8 and citizen["errors"] == 2 and citizen["error_rate"] == 0.25
    assert citizen["dropped_dialogs"] == 1 and citizen["scored_dialogs"] == 3
    assert citizen["dropped_case_ids"] == [liar["case_id"]] and citizen["citizen_paired"] is False
    assert citizen["error_kinds"] == {"invented fact": 2}
    assert summary["n"] == 3 and summary["dropped"] == 1
    assert summary["fully_correct_rate"] == summary["fully_correct_rate_kept"] * 3 / 4
    assert "dialogs dropped for the citizen | 1" in markdown_table(summary, "t")
    stem_args = argparse.Namespace(
        model="m",
        split="dev",
        cases=None,
        task="dialog",
        prompt="standard",
        seed=1,
        n=None,
        limit=None,
        citizen="llm",
        citizen_model="openai/gpt-oss-20b",
        citizen_revision="6cee5e81ee83917806bbde320786a8fb61efebee",
    )
    assert result_stem(stem_args).endswith("_seed1_llm-gpt-oss-20b-6cee5e8")


def test_a_run_whose_citizen_breaks_every_dialog_fails_loud():
    dialog = _dialog()
    speak(FakeCitizenModel(lambda prompt, attempt: "```json\n{}\n```"), [dialog], run_seed=1)
    rows = score_dialogs([dialog], {EN_CASE["form_type"]: dialog.form}, {}, "m")
    rows[0]["case"] = EN_CASE
    with pytest.raises(ValueError, match="every dialog"):
        summarize_rows(rows, "dialog")


def _bool_case(lang, name="has_tax_id"):
    return next(c for c in DEV if c["user_lang"] == lang and c["truth"].get(name) is True)


@pytest.mark.parametrize(
    "lang, hello, yes",
    [
        ("de", "Hallo, ich brauche Hilfe mit dem Formular.", "Ja, die habe ich."),
        ("en", "Hi, I need help with the form.", "Yes, I have one."),
        ("pt", "Olá, preciso de ajuda com o formulário.", "Sim, tenho."),
    ],
)
def test_a_label_alone_does_not_state_a_yes_no_field(lang, hello, yes):
    case = _bool_case(lang)
    dialog = _dialog(case)
    assert dialog.add_citizen(f"GAVE: has_tax_id\n---\n{hello}", "eos")
    assert "has_tax_id" not in dialog.citizen.stated_log[-1]
    assert dialog.citizen.prompt[-1]["content"].startswith("GAVE: has_tax_id")
    dialog.add_assistant("Ok.")
    assert dialog.add_citizen(f"GAVE: has_tax_id\n---\n{yes}", "eos")
    assert "has_tax_id" in dialog.citizen.stated_log[-1]


def _postcode_case():
    return next(c for c in DEV if c["user_lang"] == "de" and c["truth"].get("postcode"))


def test_a_correction_of_a_wrong_read_back_is_no_invented_fact():
    case = _postcode_case()
    true = case["truth"]["postcode"]
    wrong = true[:-1] + str((int(true[-1]) + 1) % 10)
    dialog = _dialog(case)
    assert dialog.add_citizen("Hallo, ich brauche Hilfe mit dem Formular.", "eos")
    dialog.add_assistant(f"Danke. Ist Ihre Postleitzahl {wrong}?")
    assert dialog.add_citizen(f"Nein, nicht {wrong}, sondern {true}.", "eos")
    assert dialog.not_in_profile == []
    dialog.add_assistant("Und Ihre Telefonnummer?")
    assert not dialog.add_citizen(f"Meine Postleitzahl ist {wrong}.", "eos")
    assert dialog.errors[0]["reasons"][0].startswith("invented fact")


@pytest.mark.parametrize(
    "lang, message",
    [
        ("de", "nein ich wohne in 99999 berlin"),
        ("de", "Nicht verheiratet, meine PLZ ist 99999."),
        ("de", "Keine Kinder, PLZ 99999."),
        ("en", "no my zip is 99999"),
        ("pt", "não meu cep é 99999"),
    ],
)
def test_a_negation_hides_only_what_it_negates(lang, message):
    dialog = _dialog(next(c for c in DEV if c["user_lang"] == lang))
    assert dialog.citizen.values_not_in_profile(message) == ["99999"]


def test_a_number_after_a_bare_no_is_an_invented_fact():
    case = _postcode_case()
    true = case["truth"]["postcode"]
    wrong = true[:-1] + str((int(true[-1]) + 1) % 10)
    dialog = _dialog(case)
    assert not dialog.add_citizen(f"nein ich wohne in {wrong}", "eos")
    assert dialog.errors[0]["reasons"][0].startswith("invented fact")
    assert dialog.add_citizen(f"Nicht in {wrong}, sondern in {true}.", "eos")


@pytest.mark.parametrize(
    "lang, message, says",
    [
        ("de", "Stimmt.", True),
        ("de", "Genau, das stimmt.", True),
        ("de", "Doch, die habe ich.", True),
        ("de", "Meine Steuer-ID habe ich leider noch nicht bekommen.", True),
        ("de", "Ich weiß nicht, aber meine PLZ ist 10115.", False),
        ("de", "Ich wohne in Berlin, und meine Steuer-ID habe ich nicht.", False),
        ("de", "Ja?", False),
        ("en", "Yeah, I do.", True),
        ("en", "Correct.", True),
        ("en", "I don't know the date, my zip is 10115.", False),
        ("pt", "Claro!", True),
        ("pt", "Tenho, sim.", True),
        ("pt", "É idêntico.", True),
        ("pt", "Não sei, mas meu CEP é 01001-000.", False),
    ],
)
def test_a_yes_no_is_read_only_where_it_answers_the_labelled_field(lang, message, says):
    case = _bool_case(lang)
    assert says_yes_or_no(message, lang, load_form(case["form_type"]), {"has_tax_id"}) is says


def test_a_profile_date_in_another_order_is_in_the_profile():
    case = next(c for c in DEV if c["truth"].get("birth_date"))
    day, month, year = case["truth"]["birth_date"].split(".")
    citizen = _dialog(case).citizen
    for written in (f"{year}-{month}-{day}", f"{month}/{day}/{year}", f"{int(day)}.{int(month)}.{year}"):
        assert citizen.values_not_in_profile(f"Geboren {written}.") == []
    other = f"{int(year) + 1}-{month}-{day}"
    assert citizen.values_not_in_profile(f"Geboren {other}.") == [other.replace("-", "")]


def test_numbers_outside_the_profile_are_logged_not_refused():
    case = _postcode_case()
    dialog = _dialog(case)
    true = case["truth"]["postcode"]
    assert dialog.add_citizen(f"Hallo! Ich wohne seit 1888 in {true}, nicht in 99999.", "eos")
    assert dialog.not_in_profile == [{"message": 0, "values": ["1888"]}]
    rows = score_dialogs([dialog], {case["form_type"]: dialog.form}, {}, "m")
    rows[0]["case"] = case
    citizen = summarize_rows(rows, "dialog")["llm_citizen"]
    assert citizen["values_not_in_profile"] == 1 and citizen["messages_with_values_not_in_profile"] == 1


def test_a_citizen_draw_is_seeded_by_its_own_dialog_not_its_batch():
    alone, first, second = _dialog(), _dialog(), _dialog(_postcode_case())
    model = FakeCitizenModel(lambda prompt, attempt: "Hi, I need help with the form.")
    speak(model, [alone], run_seed=1)
    speak(model, [second, first], run_seed=1)
    assert model.seeds[0][0] == model.seeds[1][1] != model.seeds[1][0]
    seeds = {first.citizen.draw_seed(1, 0), first.citizen.draw_seed(1, 1), first.citizen.draw_seed(2, 0)}
    first.add_assistant("Ok.")
    first.add_citizen("Sure.", "eos")
    assert len(seeds | {first.citizen.draw_seed(1, 0)}) == 4


def test_dropped_dialogs_count_as_failures_in_the_headline():
    summary = {"n": 3, "fully_correct_rate": 2 / 3, "clean_rate": 1 / 3, "reask_rate": 0.5}
    resolved = resolve_rates_with_dropped(summary, 1)
    assert resolved["fully_correct_rate"] == pytest.approx(0.5) and resolved["clean_rate"] == pytest.approx(0.25)
    assert resolved["fully_correct_rate_kept"] == 2 / 3 and resolved["reask_rate"] == 0.5
