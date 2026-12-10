"""What the SFT pipeline counts as stated, the data filters that drop usable-looking rows, and the replay that
rescoring rebuilds a saved row's logs from."""

import copy
import json
import random
import re
from pathlib import Path

import pytest

from eval.forms import load_form
from gen import sft_data
from gen.profiles import build_split
from gen.sft_data import Conversation, data_rejections, is_partial, is_stated, replay
from sim import behaviour
from sim.behaviour import SWITCH_REQUEST
from sim.citizen import NON_NATIVE, PHRASES

pytestmark = pytest.mark.cpu

LEGAL_PROBES = Path(__file__).resolve().parents[2] / "eval" / "data" / "general" / "legal.jsonl"
FORMS = {ft: load_form(ft) for ft in ("address_registration", "tax_id_request", "health_insurance", "bank_account")}


def _owner(name):
    return next(f for f in FORMS.values() if any(x["name"] == name for x in f["fields"]))


def _case(name, value, lang, known_as=None, vague=None):
    form = _owner(name)
    return form, {
        "truth": {name: value},
        "user_lang": lang,
        "known_as": {name: known_as} if known_as else {},
        "vague": {name: vague} if vague else {},
        "applicable": [f["name"] for f in form["fields"]],
    }


def _stated(name, value, lang, message, asked=True, labelled=True, earlier=(), known_as=None, vague=None):
    form, case = _case(name, value, lang, known_as, vague)
    return bool(is_stated(form, name, case, message, earlier, asked, labelled))


@pytest.mark.parametrize(
    "message, lang, vague, stated",
    [
        ("about 2,900", "en", None, False),
        ("I earn about €2,900 a month", "en", None, False),
        ("uns 2.900", "pt", "uns 2.900", False),
        ("ungefähr 2.900 Euro", "de", None, False),
        ("2,900ish", "en", None, False),
        ("lá pelos 2.900", "pt", "lá pelos 2.900", False),
        ("I earn 2,900 euros", "en", None, True),
        ("2.900,00 €", "pt", None, True),
    ],
)
def test_an_estimate_does_not_state_a_number(message, lang, vague, stated):
    assert _stated("monthly_income", "2900", lang, message, vague=vague) is stated


def test_an_estimate_is_partial_so_a_follow_up_counts_as_asking_it():
    form, case = _case("monthly_income", "2900", "en", vague="about 2,900")
    field = next(f for f in form["fields"] if f["name"] == "monthly_income")
    assert is_partial(field, case, "monthly_income", "about 2,900")
    assert not is_partial(field, case, "monthly_income", "2,900")


@pytest.mark.parametrize(
    "name, value, message, stated",
    [
        ("monthly_income", "1200", "My phone is 0151 12007345.", False),
        ("postcode", "15480", "0151 15480629", False),
        ("postcode", "15480", "Lindenweg 5, 15480 Berlin.", True),
        ("house_number", "1", "I was born on 8 December 1959.", False),
        ("given_names", "Jan", "Nasci em 3 de janeiro de 1990.", False),
        ("family_name", "Wolf", "Ich wohne in Wolfsburg.", False),
        ("family_name", "Wolf", "Ich heiße Anna Wolf.", True),
        ("postcode", "10115", "kirchweg 65 10115 berlin", True),  # a space may separate two numbers
        ("monthly_income", "400", "2.400 euros", False),  # a dot group continues the number
    ],
)
def test_numbers_and_text_match_whole(name, value, message, stated):
    assert _stated(name, value, "en", message, asked=False, labelled=False) is stated


@pytest.mark.parametrize(
    "message, earlier, stated",
    [
        ("I moved in on 19 November 2026.\nI live at Lindenweg 5.", (), False),
        ("I moved in on 5 November 2026.", (), True),
        ("November 5, 2026", (), True),
        ("05.11.2026", (), True),
        ("2026-11-05", (), True),
        ("in November '26", (), False),
        ("2026", ("November 5",), True),
        ("5 November", ("November 2026",), True),
        ("2026", ("Lindenweg 5, November please",), False),
        ("I move in in November 2026, on 5 November.", (), True),  # address_registration-588
        ("I move in in November 2026, on 6 November.", (), False),
    ],
)
def test_a_date_is_stated_whole_or_completed_from_its_parts(message, earlier, stated):
    assert _stated("move_in_date", "05.11.2026", "en", message, earlier=earlier) is stated


@pytest.mark.parametrize(
    "name, value, lang, message, asked, stated",
    [
        ("has_tax_id", True, "de", "Ja, und ich bin nicht in den USA steuerpflichtig.", True, True),
        ("us_tax_liable", False, "de", "Ja, und ich bin nicht in den USA steuerpflichtig.", True, True),
        ("us_tax_liable", True, "de", "Ja, und ich bin nicht in den USA steuerpflichtig.", True, False),
        ("has_tax_id", False, "de", "Keine Steuer-ID, auch keine US-Steuerpflicht.", False, True),
        ("moved_from_abroad", False, "pt", "Não sei, o que significa isso?", True, False),
        ("moved_from_abroad", True, "pt", "Hmm, talvez? O que é isso?", True, False),
        ("us_tax_liable", True, "en", "Why do you need that?", True, False),
        ("us_tax_liable", False, "en", "I don't know, let me check.", True, False),
        ("previously_insured_in_germany", False, "en", "clarke, sean, 9 september 1965, employed, no", False, True),
        ("previously_insured_in_germany", True, "en", "clarke, sean, 9 september 1965, employed, no", False, False),
        # the topic clause decides over a bare "No" (the same shape as one message answering two questions),
        # so this answer is dropped rather than guessed
        ("previously_insured_in_germany", False, "en", "No. I was insured in Brazil before.", True, False),
    ],
)
def test_a_yes_no_is_read_from_the_clause_that_answers(name, value, lang, message, asked, stated):
    assert _stated(name, value, lang, message, asked=asked) is stated


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        ("marital_status", "verheiratet", "en", "I'm not married.", False),
        ("marital_status", "ledig", "pt", "Não, sou solteira.", True),
        ("dwelling_type", "alleinige_wohnung", "de", "Das ist meine Hauptwohnung.", False),
        ("dwelling_type", "alleinige_wohnung", "de", "Hauptwohnung, also alleinige Wohnung.", False),
        ("dwelling_type", "alleinige_wohnung", "de", "Alleinige Wohnung, Hauptwohnung habe ich keine.", True),
        ("employment_status", "selbständig", "en", "I'm self-employed.", True),
        ("employment_status", "angestellt", "en", "I'm self-employed.", False),
        ("sex", "ohne_angabe", "en", "Not specified, please.", True),
        ("sex", "männlich", "en", "Hmm, why do you need that?", False),
    ],
)
def test_a_choice_needs_its_own_phrase_and_no_other_option(name, value, lang, message, stated):
    assert _stated(name, value, lang, message) is stated


def test_a_bare_choice_needs_the_question_or_the_label():
    assert not _stated("sex", "männlich", "en", "Male.", asked=False, labelled=False)


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        # address_registration-588: said in the opening, neither asked nor labelled
        ("dwelling_type", "hauptwohnung", "de", "Die Wohnung ist meine Hauptwohnung, und ich ziehe ein.", True),
        ("dwelling_type", "nebenwohnung", "de", "Die Wohnung ist meine Hauptwohnung, und ich ziehe ein.", False),
        ("employment_status", "arbeitssuchend", "pt", "Ah, e estou procurando emprego agora.", True),
        ("employment_status", "studierend", "pt", "Minha namorada também é estudante em Erfurt.", False),
        ("delivery", "post", "de", "Die Post hat mich letzte Woche verwechselt.", False),
        ("delivery", "email", "en", "My email is anna@web.de.", False),
        ("sex", "männlich", "en", "Hi, I'm male, by the way.", True),
    ],
)
def test_a_choice_said_unprompted_counts_only_said_of_the_person(name, value, lang, message, stated):
    assert _stated(name, value, lang, message, asked=False, labelled=False) is stated


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        # health_insurance-422, -590, -734
        (
            "previously_insured_in_germany",
            True,
            "de",
            "Ich war bereits in Deutschland krankenversichert, bei IKK.",
            True,
        ),
        ("previously_insured_in_germany", False, "de", "Ich war bereits in Deutschland krankenversichert.", False),
        ("previously_insured_in_germany", False, "de", "Aber hier in Deutschland war ich noch nie versichert.", True),
        ("previously_insured_in_germany", True, "de", "Aber hier in Deutschland war ich noch nie versichert.", False),
        ("previously_insured_in_germany", True, "de", "Ich studiere an der Universität Potsdam.", False),
        (
            "previously_insured_in_germany",
            True,
            "en",
            "I need the gesetzliche Krankenversicherung application.",
            False,
        ),
        (
            "previously_insured_in_germany",
            True,
            "pt",
            "Sou pesquisador em inteligência artificial aplicada à saúde.",
            False,
        ),
        # tax_id_request-845
        ("birth_name_differs", True, "pt", "Meu nome de nascimento é diferente, é Campos.", True),
        ("birth_name_differs", False, "pt", "Meu nome de nascimento é diferente, é Campos.", False),
        ("birth_name_differs", True, "pt", "Meu sobrenome é Siqueira.", False),
        # bank_account-575
        ("us_tax_liable", False, "en", "I have a German tax ID. I am not liable to tax in the USA.", True),
        ("us_tax_liable", True, "en", "I have a German tax ID. I am not liable to tax in the USA.", False),
        ("us_tax_liable", False, "en", "Hello, I need help with the form.", False),
        ("moved_from_abroad", True, "en", "I just moved to Hagen.", False),
        ("moved_from_abroad", True, "de", "Mein Chef hat mich Matthias aus der Adlerallee genannt.", False),
        ("has_tax_id", True, "en", "I once tried to learn German.", False),
        # someone else's insurance is not the person's
        ("previously_insured_in_germany", True, "de", "Meine Frau war vorher bei der AOK versichert.", False),
        ("previously_insured_in_germany", True, "en", "My wife was previously insured with TK.", False),
        ("previously_insured_in_germany", True, "de", "Ich war vorher bei der AOK versichert.", True),
    ],
)
def test_a_yes_no_said_unprompted_needs_a_clause_specific_to_it(name, value, lang, message, stated):
    assert _stated(name, value, lang, message, asked=False, labelled=False) is stated


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        ("birth_name_differs", False, "de", "Mein Familienname ist Wagner, und mein Geburtsname ist derselbe.", True),
        ("birth_name_differs", True, "de", "Mein Familienname ist Wagner, und mein Geburtsname ist derselbe.", False),
        ("birth_name_differs", False, "de", "familienname: wagner, vorname: tomasz, geburtsname ist gleich.", True),
        ("birth_name_differs", False, "en", "Fraser, Alex, birth name is the same as family name (so no).", True),
        ("birth_name_differs", True, "en", "My birth name is not the same as my family name.", True),
        ("birth_name_differs", False, "pt", "Meu sobrenome é Siqueira, e não mudei meu nome ao nascer.", True),
        ("us_tax_liable", False, "de", "Steuer-ID 73 132 494 196, steuerverpflichtet in den USA: nein.", True),
        ("has_tax_id", True, "en", "Ruth, 3,200, yes, 98 413 537 169, no.", True),
        ("us_tax_liable", False, "en", "Ruth, 3,200, yes, 98 413 537 169, no.", True),
        ("us_tax_liable", True, "en", "Ruth, 3,200, yes, 98 413 537 169, no.", False),
        ("us_tax_liable", False, "en", "Ruth, 3,200, no.", False),
    ],
)
def test_a_labelled_yes_no_is_read_from_its_label_words_or_its_place(name, value, lang, message, stated):
    assert _stated(name, value, lang, message, asked=False) is stated


def test_bare_yes_no_answers_by_place_need_the_label():
    assert not _stated("has_tax_id", True, "en", "Ruth, 3,200, yes, 98 413 537 169, no.", asked=False, labelled=False)


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        ("nationalities", ["Türkei"], "de", "Ich bin in der Türkei geboren.", False),
        ("nationalities", ["Türkei"], "de", "Ich habe die türkische Staatsangehörigkeit.", True),
        ("nationalities", ["Brasilien"], "pt", "Sou brasileira.", True),
        ("nationalities", ["Brasilien", "Portugal"], "pt", "Brasileira e portuguesa.", True),
        ("nationalities", ["Brasilien", "Portugal"], "pt", "Sou brasileira.", False),
        ("birth_country", "Türkei", "de", "Ich habe die türkische Staatsangehörigkeit.", False),
        ("birth_country", "Türkei", "de", "Ich bin in der Türkei geboren.", True),
        ("birth_country", "Brasilien", "en", "Not Brazil.", False),
    ],
)
def test_a_country_is_read_as_birthplace_or_nationality(name, value, lang, message, stated):
    assert _stated(name, value, lang, message) is stated


@pytest.mark.parametrize(
    "name, value, lang, message, stated",
    [
        ("nationalities", ["Kanada"], "en", "I'm a proud Canadian who's lived in Karlsruhe for years.", True),
        ("nationalities", ["Irland"], "en", "Lots of music, Irish whiskey and dancing.", False),
        ("nationalities", ["Brasilien"], "pt", "Meu pai era brasileiro.", False),
        ("nationalities", ["Kap Verde"], "pt", "Ah, e sou cidadão de Cabo Verde.", True),
        ("nationalities", ["Deutschland"], "de", "Ich lebe gern in Deutschland.", False),
        ("birth_country", "Türkei", "de", "Ich bin in der Türkei geboren.", True),
        ("birth_country", "Kap Verde", "pt", "Meu pai nasceu em Cabo Verde.", False),
        ("birth_country", "Kanada", "en", "I still miss Canada.", False),
    ],
)
def test_a_country_said_unprompted_must_be_the_persons_own(name, value, lang, message, stated):
    assert _stated(name, value, lang, message, asked=False, labelled=False) is stated


def test_every_pool_country_has_nationality_words_in_every_language():
    for country, entry in sft_data.COUNTRIES.items():
        assert set(entry["adjectives"]) == {"pt", "en", "de"} and all(entry["adjectives"].values()), country


def _scripted_case():
    form = FORMS["health_insurance"]
    case = {
        "case_id": "train-health_insurance-0",
        "user_lang": "en",
        "truth": {"family_name": "Wolf", "monthly_income": "2900", "previously_insured_in_germany": False},
        "known_as": {"monthly_income": "2,900", "previously_insured_in_germany": "no"},
        "vague": {"monthly_income": "about 2,900"},
        "applicable": ["family_name", "monthly_income", "previously_insured_in_germany"],
        "persona": "vague",
        "opening_level": "none",
        "traps": [],
    }
    return form, case


def _row(conv, citizen_raw):
    return {
        "case_id": conv.case["case_id"],
        "messages": conv.teacher_msgs,
        "citizen_labels": [raw.split("\n", 1)[0] for raw in citizen_raw],
    }


def _talk(form, case, turns):
    conv = Conversation(case, form)
    for raw, reply in turns:
        conv.add_citizen(raw)
        conv.add_teacher(reply)
    return conv, _row(conv, [raw for raw, _ in turns])


TURNS = [
    ("GAVE: family_name\n---\nHi, I'm Anna Wolf.", "What is your monthly income?"),
    ("GAVE: monthly_income\n---\nabout 2,900", "Could you be more precise?"),
    ("GAVE: monthly_income\n---\n2,900 euros", "Were you insured in Germany before?"),
    ("gave: previously_insured_in_germany\n---\nNo, never.", "Thanks!"),
]


def test_a_follow_up_on_an_estimate_asks_that_field():
    form, case = _scripted_case()
    conv, _ = _talk(form, case, TURNS)
    assert conv.stated_log == [["family_name"], [], ["monthly_income"], ["previously_insured_in_germany"]]
    assert conv.partial_log[1] == ["monthly_income"]
    assert conv.asked_log[1] == ["monthly_income"]


def test_a_lowercase_label_is_stripped_from_the_message():
    form, case = _scripted_case()
    conv, _ = _talk(form, case, TURNS)
    assert conv.teacher_msgs[-2]["content"] == "No, never."


def test_replay_rebuilds_the_logs_not_the_saved_ones():
    form, case = _scripted_case()
    conv, row = _talk(form, case, TURNS)
    saved = copy.deepcopy(row)
    saved["stated"] = [["family_name", "monthly_income"], [], [], []]
    again = replay(saved, case, form)
    assert again.stated_log == conv.stated_log and again.asked_log == conv.asked_log


def test_replay_reads_a_label_the_old_pattern_left_in_the_message():
    form, case = _scripted_case()
    _, row = _talk(form, case, TURNS[:1])
    row["messages"][1] = {"role": "user", "content": "gave: family_name\n---\nHi, I'm Anna Wolf."}
    row["citizen_labels"][0] = "gave: family_name"
    assert replay(row, case, form).teacher_msgs[1]["content"] == "Hi, I'm Anna Wolf."


def _rejections(case, form, users, replies, langs=None, asked=None, stated=None, plan=None, scripted=None):
    """`data_rejections` of the dialog; by default every user message states what the turn before asked."""
    messages = [{"role": "system", "content": "s"}]
    for user, reply in zip(users, replies, strict=True):
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    langs = langs or [case["user_lang"]] * len(replies)
    asked = asked or [["sex"]] * len(replies)
    stated = stated or [[], *asked[:-1]]
    row = {"messages": messages, "turn_langs": langs, "asked": asked, "stated": stated}
    if scripted:
        row["citizen_scripted"] = scripted
    return data_rejections({**row, "citizen_plan": plan} if plan else row, case, form)


def _address_case(lang="en", **truth):
    form = FORMS["address_registration"]
    case = {"user_lang": lang, "truth": {"birth_country": "Indien", "nationalities": ["Indien"], **truth}}
    case["known_as"] = {}
    case["applicable"] = ["sex", "marital_status", "birth_country", "nationalities"]
    return form, case


@pytest.mark.parametrize(
    "reply, lang_detected, kind",
    [
        ("What is your sex? Options: männlich, weiblich, divers, ohne_angabe.", "en", "German to a en speaker"),
        ("Welches Geschlecht soll eingetragen werden?", None, "German to a en speaker"),
        ("What is your sex: male (männlich), female (weiblich), diverse or not specified?", "en", None),
        ("What is your sex?", None, None),
    ],
)
def test_german_questions_to_an_english_speaker_are_dropped(reply, lang_detected, kind):
    form, case = _address_case()
    reasons = _rejections(case, form, ["Hi", "Male"], [reply, "```json\n{}\n```"], langs=[lang_detected, "en"])
    assert [r.split(":")[0] for r in reasons] == ([kind] if kind else [])


@pytest.mark.parametrize(
    "user, kind",
    [
        ("gave: sex\n---\nMale", "leaked label"),
        ("Male\n---", "leaked label"),
        ("Male. My grandfather was from Ireland.", "invented fact"),
        ("Male, I'm Indian and live in Germany.", None),
        ("Male. I'm Portuguese, by the way.", "invented fact"),
    ],
)
def test_leaked_labels_and_invented_countries_are_dropped(user, kind):
    form, case = _address_case()
    reasons = _rejections(case, form, ["Hi", user], ["What is your sex?", "```json\n{}\n```"])
    assert [r.split(":")[0] for r in reasons] == ([kind] if kind else [])


@pytest.mark.parametrize("said, dropped", [("12 345 678 901", False), ("12 345 678 902", True), ("123", False)])
def test_an_id_one_digit_off_is_dropped(said, dropped):
    form = FORMS["bank_account"]
    case = {"user_lang": "en", "truth": {"tax_id": "12345678901"}, "known_as": {}}
    reasons = _rejections(case, form, [f"My tax ID is {said}."], ["```json\n{}\n```"])
    assert bool(reasons) is dropped


def test_an_undetected_question_is_dropped():
    form, case = _address_case()
    replies = ["Could you tell me a bit more?", "```json\n{}\n```"]
    assert _rejections(case, form, ["Hi", "Ok"], replies, asked=[[], []]) == ["undetected question: assistant turn 0"]


def test_a_question_about_a_condition_also_asks_the_field_it_opens():
    form = FORMS["address_registration"]
    case = {
        "case_id": "train-address_registration-0",
        "user_lang": "de",
        "truth": {"family_name": "Wolf", "moved_from_abroad": True, "previous_country": "Serbien"},
        "known_as": {},
        "vague": {},
        "applicable": ["family_name", "moved_from_abroad", "previous_country"],
        "persona": "precise",
        "opening_level": "none",
        "traps": [],
    }
    turns = [
        ("GAVE: family_name\n---\nIch bin Anna Wolf.", "Ziehen Sie aus dem Ausland zu?"),
        ("GAVE: moved_from_abroad\n---\nJa, aus Serbien.", "Danke!"),
    ]
    conv, _ = _talk(form, case, turns)
    assert conv.asked_log[0] == ["moved_from_abroad"]
    assert conv.stated_log[1] == ["moved_from_abroad", "previous_country"]


def test_an_empty_turn_is_rejected():
    form, case = _address_case()
    rejections = _rejections(case, form, ["Hi.", "Female."], [" ", "Thanks!"])
    assert "empty turn: assistant turn 0" in rejections
    assert not [r for r in _rejections(case, form, ["Hi.", "Female."], ["Sex?", "Thanks!"]) if "empty" in r]


@pytest.mark.parametrize(
    "user, key",
    [
        ("family_name: Sharma | given_names: Joy | birth_name_differs: yes", "family_name"),
        ("birth_city: Split\nbirth_country: Croatia.", "birth_city"),
        ("Hi!\nsex: female", None),
        ("email: ana@x.de", None),
        ("city: berlin", None),
        ("FAMILY_NAME: Sharma", "FAMILY_NAME"),
        ("city: Berlin\nstreet: Lindenweg", "key: value lines"),
        ("Familienname: Schmidt\nVornamen: Burak", None),
        ("Name: Sharma | Vorname: Joy", "key: value | key: value"),
        ("My email is joy@example.com and I live in the city.", None),
        ("Female. Oh, and my phone number is 0151 2345678.", None),
    ],
)
def test_a_user_turn_writing_out_a_field_key_is_rejected(user, key):
    form, case = _address_case()
    reasons = _rejections(case, form, ["Hi", user], ["What is your sex?", "```json\n{}\n```"])
    leaked = [r for r in reasons if r.startswith("leaked field key")]
    assert leaked == ([f"leaked field key: user turn 1, {key}"] if key else [])


SUMMARY_FORM = '\n\n```json\n{"sex": "weiblich", "marital_status": "ledig"}\n```'


@pytest.mark.parametrize(
    "lang, final, kind",
    [
        ("en", "All set! Here is your summary: female, single." + SUMMARY_FORM, None),
        ("en", "Alles erledigt. Hier ist die Zusammenfassung Ihrer Angaben." + SUMMARY_FORM, "final reply language"),
        (
            "en",
            "All set! Here is your summary:\n- Geschlecht: female\n- Familienstand: single" + SUMMARY_FORM,
            "foreign label in final reply",
        ),
        ("en", "All set! You are weiblich and single." + SUMMARY_FORM, "foreign label in final reply"),
        ("en", 'All set! Your sex is female ("weiblich").' + SUMMARY_FORM, None),
        ("pt", "Pronto! Resumo:\n- Sexo: feminino\n- Estado civil: solteira" + SUMMARY_FORM, None),
        # Values after a label are no prose: "no" and "data" are Portuguese stopwords.
        ("en", "All set. Summary:\n- Name: Anna\n- Married: no\n- Data: no\nHere is your form:" + SUMMARY_FORM, None),
        ("en", "All set! Born in Calgary, Kanada; female, single." + SUMMARY_FORM, None),
        ("en", "All set! Female [weiblich], single." + SUMMARY_FORM, None),
        ("de", "Fertig! Familienstand: Single, Geschlecht: weiblich." + SUMMARY_FORM, None),
        ("de", "Fertig! Familienstand: married, Geschlecht: weiblich." + SUMMARY_FORM, "foreign label in final reply"),
    ],
)
def test_the_final_reply_is_in_the_readers_language_with_its_labels(lang, final, kind):
    form, case = _address_case(lang)
    reasons = _rejections(case, form, ["Hi", "Female, single."], ["What is your sex?", final])
    found = [r.split(":")[0] for r in reasons if r.startswith(("final reply", "foreign label"))]
    assert found == ([kind] if kind else [])


def test_a_placeholder_in_the_final_form_is_rejected():
    form, case = _address_case()
    final = '```json\n{"family_name": "[Ihr Familienname]", "city": "Berlin"}\n```'
    reasons = _rejections(case, form, ["Hi", "Male"], ["What is your sex?", final])
    assert reasons == ["placeholder value: family_name"]
    plain = _rejections(case, form, ["Hi", "Male"], ["What is your sex?", '```json\n{"city": "Berlin"}\n```'])
    assert plain == []


@pytest.mark.parametrize(
    "opening, kept",
    [
        ("Vamos começar pelo seu nome completo.", False),
        ("Vamos começar: qual é o seu nome completo?", True),
        ("Bitte nennen Sie mir Ihren Familienstand.", True),
        ('Danke! ```json\n{"sex": "männlich"}\n```', True),
    ],
)
def test_an_opening_without_a_question_is_rejected(opening, kept):
    form, case = _address_case("pt")
    reasons = _rejections(case, form, ["Oi"], [opening], asked=[[]])
    assert ("opening without a question: assistant turn 0" not in reasons) is kept


@pytest.mark.parametrize(
    "message, clarifies",
    [
        ('Desculpe, o que quer dizer "Familienstand"?', True),
        ('o que é "Nebenwohnung"?', True),
        ('What does "Staatsangehörigkeit" mean?', True),
        ("Was bedeutet Familienstand?", True),
        ("Was heißt das genau?", True),
        ("I'm single. What else do you need?", False),
        ("Wie bitte? Ich bin ledig.", False),
        ("Familienstand: ledig.", False),
        ("O que é preciso agora?", False),
        ("Was ist denn noch offen?", False),
        ("Was ist mit meiner Adresse?", False),
        ("What's 'Ort'?", True),
        ("Was ist Familienstand?", True),
        ("Familienstand? O que é isso?", True),
        ("Sorry, what's a Hausnummer?", True),
        ("Was ist Ihre Frage?", False),
        ("What is your name?", False),
    ],
)
def test_a_clarification_question_is_recognized(message, clarifies):
    assert sft_data.is_clarification(message) is clarifies


CLARIFY_USERS = ["Oi", 'O que quer dizer "Familienstand"?', "Solteiro."]
EXPLAIN_AND_ASK = "Familienstand é o seu estado civil: solteiro, casado, divorciado e assim por diante. Qual é o seu?"


@pytest.mark.parametrize(
    "reply, asked, kinds",
    [
        (EXPLAIN_AND_ASK, ["marital_status"], []),
        ("Quer dizer estado civil: solteiro, casado ou divorciado. E o seu?", ["marital_status"], []),
        ("Familienstand é o seu estado civil: solteiro, casado, divorciado e assim por diante.", [], None),
        ("Qual é o seu estado civil?", ["marital_status"], ["clarification not explained"]),
        (
            "Ok, sem problema, seguimos com o formulário. Qual é o seu Familienstand?",
            ["marital_status"],
            ["clarification not explained"],
        ),
    ],
)
def test_a_clarification_needs_an_explanation_and_the_question_again(reply, asked, kinds):
    form, case = _address_case("pt")
    replies = ["Qual é o seu estado civil?", reply, "```json\n{}\n```"]
    reasons = _rejections(
        case, form, CLARIFY_USERS, replies, asked=[["marital_status"], asked, []], stated=[[], [], ["marital_status"]]
    )
    found = sorted({r.split(":")[0] for r in reasons if r.startswith(("clarification", "dropped"))})
    if kinds is None:  # explained, never asked again: both checks refuse it
        assert found == ["clarification not re-asked", "dropped field"]
    else:
        assert found == kinds


@pytest.mark.parametrize(
    "reply, explains",
    [
        ("It's your surname, the name you share with your family. What is it?", True),
        ("Familienname ist der Name Ihrer Familie, also Ihr Nachname. Wie lautet er?", True),
        ("Thanks, that is noted. What is your family name?", False),
        ("Das ist die letzte Frage. Wie lautet Ihr Familienname?", False),
        ('"Familienname": what is your family name?', False),
        ("Familienname? What is your family name?", False),
    ],
)
def test_an_explanation_links_the_term_to_what_it_is(reply, explains):
    assert sft_data._explains(reply, ["familienname", "family name"]) is explains


def test_a_field_the_reply_skipped_must_be_asked_again():
    form, case = _address_case()
    users = ["Hi", "Oh, I love Berlin, the parks are great!", "Indian.", "Single."]
    later = ["What is your nationality?", "Thanks. Your marital status?", "```json\n{}\n```"]
    asked_again = [["nationalities"], ["nationalities"], ["marital_status"], []]
    stated = [[], [], ["nationalities"], ["marital_status"]]
    replies = ["What is your nationality?", *later]
    assert not _rejections(case, form, users, replies, asked=asked_again, stated=stated)
    # The person volunteers it later, unasked: the assistant had dropped it.
    dropped = [["nationalities"], ["marital_status"], [], []]
    stated = [[], [], ["marital_status", "nationalities"], []]
    replies = ["What is your nationality?", "Your marital status?", "Thanks!", "```json\n{}\n```"]
    reasons = _rejections(case, form, users, replies, asked=dropped, stated=stated)
    assert reasons == ["dropped field: assistant turn 0, nationalities"]


def test_a_one_message_row_without_stated_logs_has_no_clarification_to_check():
    form, case = _address_case()
    row = {"messages": [{"role": "user", "content": 'What does "Familienstand" mean?'}], "asked": [], "turn_langs": []}
    assert sft_data._clarification_rejections(row, case, form, [], ['What does "Familienstand" mean?']) == []


def test_a_field_answered_or_not_applicable_is_no_drop():
    form, case = _address_case()
    users = ["Hi", "Indian.", "Ok"]
    replies = ["What is your nationality?", "Do you have a previous name?", "```json\n{}\n```"]
    reasons = _rejections(case, form, users, replies, asked=[["nationalities"], ["birth_name"], []])
    assert reasons == []


REQUEST_TEXT = "Pode responder em inglês?"
REQUEST = {"language_request": {"message": 1, "lang": "en", "text": REQUEST_TEXT}}


def _messages(users, replies):
    return [
        m
        for u, r in zip(users, replies, strict=True)
        for m in ({"role": "user", "content": u}, {"role": "assistant", "content": r})
    ]


def test_a_language_request_moves_the_expected_language_only_with_the_planned_text():
    _, case = _address_case("pt")
    replies = ["Qual é o seu estado civil?", "What is your nationality?", "```json\n{}\n```"]
    users = ["Oi", f"Solteiro. {REQUEST_TEXT}", "Indiana."]
    assert sft_data.expected_reply_langs({"messages": _messages(users, replies), "citizen_plan": REQUEST}, case) == [
        "pt",
        "en",
        "en",
    ]
    assert sft_data.expected_reply_langs({"messages": _messages(users, replies)}, case) == ["pt", "pt", "pt"]
    # Talk about a language is no request, and the planned text before its message does not count.
    for other in (
        ["Oi", "Solteiro. Você fala alemão? Eu falo inglês em casa.", "Indiana."],
        [REQUEST_TEXT, "Ok", "Ok"],
    ):
        row = {"messages": _messages(other, replies), "citizen_plan": REQUEST}
        assert sft_data.expected_reply_langs(row, case) == ["pt", "pt", "pt"]


@pytest.mark.parametrize(
    "request_text, reply, lang, kind",
    [
        (REQUEST_TEXT, "Thanks! And what is your nationality, please?", "en", None),
        (REQUEST_TEXT, "And your nationality?", None, None),
        ("Obrigado.", "Thanks! And what is your nationality, please?", "en", "language request missing"),
        (REQUEST_TEXT, "Obrigado! E qual é a sua nacionalidade?", "pt", "late switch"),
        (REQUEST_TEXT, "E a sua nacionalidade?", None, "late switch"),
    ],
)
def test_a_planned_language_request_must_be_made_and_followed_at_once(request_text, reply, lang, kind):
    form, case = _address_case("pt")
    users = ["Oi", f"Solteiro. {request_text}", "Indiana."]
    replies = ["Qual é o seu estado civil?", reply, "```json\n{}\n```"]
    asked = [["marital_status"], ["nationalities"], []]
    reasons = _rejections(case, form, users, replies, langs=["pt", lang, None], asked=asked, plan=REQUEST)
    assert [r.split(":")[0] for r in reasons] == ([kind] if kind else [])


def test_german_is_no_rejection_once_the_person_asked_for_it():
    form, case = _address_case("pt")
    text = "Podemos continuar em alemão, por favor?"
    users = ["Oi", f"Masculino. {text}", "Solteiro."]
    german = "Danke! Welchen Familienstand haben Sie: ledig, verheiratet, geschieden oder verwitwet?"
    replies = ["Qual é o seu sexo?", german, "```json\n{}\n```"]
    asked = [["sex"], ["marital_status"], []]
    plan = {"language_request": {"message": 1, "lang": "de", "text": text}}
    langs = ["pt", "de", None]
    assert _rejections(case, form, users, replies, langs=langs, asked=asked, plan=plan) == []
    assert [r.split(":")[0] for r in _rejections(case, form, users, replies, langs=langs, asked=asked)] == [
        "German to a pt speaker"
    ]


SWITCH = {"language_switch": {"message": 1, "lang": "en"}}


def test_a_planned_request_names_a_language_not_a_nationality():
    form, case = _address_case()
    text = "Could we continue in Portuguese?"
    plan = {"language_request": {"message": 1, "lang": "pt", "text": text}}
    users, replies = ["Hi", f"Male. {text}"], ["What is your sex?", "```json\n{}\n```"]
    assert _rejections(case, form, users, replies, plan=plan) == []
    unplanned = _rejections(case, form, users, replies)
    assert [r.split(":")[0] for r in unplanned] == ["invented fact"]


@pytest.mark.parametrize(
    "second_user, reply, kind",
    [
        ("I am single, and I would like to continue in English.", "Thanks! What is your nationality?", None),
        ("Sou solteiro, obrigado pela ajuda.", "Thanks! What is your nationality?", "language switch not made"),
        ("I am single, and I would like to continue in English.", "Obrigado! E a sua nacionalidade?", "late switch"),
    ],
)
def test_a_silent_switch_must_be_written_and_followed_at_once(second_user, reply, kind):
    form, case = _address_case("pt")
    users = ["Oi", second_user, "I am Indian."]
    replies = ["Qual é o seu estado civil?", reply, "```json\n{}\n```"]
    asked = [["marital_status"], ["nationalities"], []]
    reasons = _rejections(case, form, users, replies, langs=["pt", None, None], asked=asked, plan=SWITCH)
    assert [r.split(":")[0] for r in reasons] == ([kind] if kind else [])
    row = {"messages": _messages(users, replies), "citizen_plan": SWITCH}
    assert sft_data.expected_reply_langs(row, case) == ["pt", "en", "en"]


def test_the_plans_own_words_are_no_evidence_of_a_silent_switch():
    form, case = _address_case("pt")
    extra = "Oh, and my phone number is 0151 2345678."
    users = ["Oi", f"Sou solteiro. {extra}", "Indiana."]
    replies = ["Qual é o seu estado civil?", "Thanks! What is your nationality?", "```json\n{}\n```"]
    asked = [["marital_status"], ["nationalities"], []]
    kinds = [
        r.split(":")[0]
        for r in _rejections(
            case, form, users, replies, langs=["pt", "en", None], asked=asked, plan=SWITCH, scripted=[extra]
        )
    ]
    assert "language switch not made" in kinds
    unscripted = _rejections(case, form, users, replies, langs=["pt", "en", None], asked=asked, plan=SWITCH)
    assert "language switch not made" not in [r.split(":")[0] for r in unscripted]


@pytest.mark.parametrize(
    "text, lang, reads",
    [
        ("Und Ihre Postleitzahl?", "de", True),
        ("Und Ihre Postleitzahl?", "en", False),
        ("What is your postcode?", "en", True),
        ("Qual é o seu CEP?", "pt", True),
        ("Ok!", "de", False),
    ],
)
def test_a_short_reply_reads_as_its_language_by_its_stopwords(text, lang, reads):
    assert sft_data.is_in_language(text, lang) is reads


@pytest.fixture(scope="module")
def plans():
    return [(case, sft_data.draw_citizen_plan(case, FORMS[case["form_type"]])) for case in build_split("train", 504)]


def test_citizen_plans_follow_persona_and_share(plans):
    by_behaviour = {b: [c for c, plan in plans if b in plan] for b in sft_data.PLANNED_BEHAVIOURS}
    assert {c["persona"] for c in by_behaviour["clarify"]} == sft_data.CLARIFY_PERSONAS
    assert {c["persona"] for c in by_behaviour["skip"]} == sft_data.SKIP_PERSONAS
    eligible = sum(c["persona"] in sft_data.CLARIFY_PERSONAS for c, _ in plans)
    assert abs(len(by_behaviour["clarify"]) / eligible - sft_data.CLARIFY_SHARE) < 0.1
    assert abs(len(by_behaviour["language_request"]) / len(plans) - sft_data.LANGUAGE_REQUEST_SHARE) < 0.05
    assert abs(len(by_behaviour["extra_fact"]) / len(plans) - sft_data.EXTRA_FACT_SHARE) < 0.06
    assert by_behaviour["language_switch"]
    for case, plan in plans:
        assert not ("language_request" in plan and "language_switch" in plan)
        opening = set(sft_data._opening_fields(case))
        for name in (plan.get("clarify"), plan.get("skip")):
            assert name is None or (name in case["applicable"] and name not in opening)
        if plan.get("skip") and case["traps"]:
            assert plan["skip"] in case["traps"]
        for key, window in (
            ("language_request", sft_data.LANGUAGE_REQUEST_MESSAGES),
            ("language_switch", sft_data.LANGUAGE_SWITCH_MESSAGES),
        ):
            if key in plan:
                assert plan[key]["lang"] != case["user_lang"]
                assert window[0] <= plan[key]["message"] <= window[1]
        if "language_request" in plan:
            assert plan["language_request"]["text"] in [
                p.format(language=sft_data.LANGUAGE_NAMES[case["user_lang"]][plan["language_request"]["lang"]])
                for p in sft_data.REQUEST_PHRASINGS[case["user_lang"]]
            ]


def test_a_citizen_plan_is_seeded(plans):
    for case, plan in plans[:30]:
        assert sft_data.draw_citizen_plan(case, FORMS[case["form_type"]]) == plan


def _planned_case(persona):
    form, case = _address_case("pt", sex="weiblich", marital_status="ledig", street="Lindenweg")
    case.update(seed=7, vague={}, persona=persona, opening_level="none", traps=[])
    case["applicable"] = [*case["applicable"], "street"]
    return form, case


def _citizen_turns(case, plan, replies, answer="GAVE: none\n---\nOk"):
    """Per teacher reply, the note the citizen reads after it and the citizen's next message as the plan writes it
    (the planned clarification, or `answer` extended by the plan)."""
    conv = Conversation(case, FORMS["address_registration"], plan)
    turns = []
    conv.add_citizen("GAVE: none\n---\nOi.")
    for reply in replies:
        conv.add_teacher(reply)
        note = conv.citizen_msgs[-1]["content"][len(reply) :].strip()
        conv.apply_language_switch()
        conv.add_citizen(conv.planned_message() or conv.extend_message(answer))
        turns.append((note, conv.teacher_msgs[-1]["content"]))
    return conv, turns


REPLIES = ["Qual é o seu estado civil?", "Qual é o seu estado civil?", "Qual é a sua nacionalidade?"]


def test_a_planned_clarification_asks_about_a_label_the_asking_turn_named():
    _, case = _planned_case("non_native")
    german = ["Qual é o seu estado civil (Familienstand)?", *REPLIES[1:]]
    conv, turns = _citizen_turns(case, {"clarify": "marital_status"}, german)
    assert '"Familienstand"' in turns[0][1] and sft_data.is_clarification(turns[0][1])
    assert [t[1] for t in turns[1:]] == ["Ok", "Ok"] and not any(t[0] for t in turns)
    assert conv.events == {"clarify": 1} and conv.scripted == [turns[0][1]]
    conv, turns = _citizen_turns(case, {"clarify": "marital_status"}, REPLIES)
    assert '"estado civil"' in turns[0][1]
    case["user_lang"] = "en"
    conv, turns = _citizen_turns(case, {"clarify": "marital_status"}, ["Marital status?", "Ok?", "Ok?"])
    assert '"marital status"' in turns[0][1]
    # A turn naming no label of the field waits for one that does.
    unnamed = ["Você é casada?", "Qual é o seu Familienstand?", "Qual é a sua nacionalidade?"]
    conv, turns = _citizen_turns(case, {"clarify": "marital_status"}, unnamed)
    assert turns[0][1] == "Ok" and '"Familienstand"' in turns[1][1] and conv.events == {"clarify": 2}


def test_a_planned_skip_is_a_note_on_the_turn_that_first_asks_its_field():
    form, case = _planned_case("rambling")
    _, turns = _citizen_turns(case, {"skip": "nationalities"}, REPLIES)
    assert [t[0] for t in turns] == ["", "", sft_data.DIRECTOR_SKIP]
    assert "Director" not in str(Conversation(case, form, {"skip": "nationalities"}).teacher_msgs)


def test_a_planned_language_request_is_appended_once_after_a_full_stop():
    _, case = _planned_case("non_native")
    plan = {"clarify": "marital_status", **REQUEST}
    conv, turns = _citizen_turns(case, plan, REPLIES)
    messages = [t[1] for t in turns]
    # Message 1 is the clarification, so the request waits for message 2.
    assert sft_data.is_clarification(messages[0]) and REQUEST_TEXT not in messages[0]
    assert messages[1] == f"Ok. {REQUEST_TEXT}" and messages[2] == "Ok"
    assert conv.events == {"clarify": 1, "language_request": 2}


@pytest.mark.parametrize("persona", ["precise", "typo"])
def test_a_planned_extra_fact_adds_an_unasked_value_in_a_sentence_of_its_own(persona):
    _, case = _planned_case(persona)
    case["truth"]["family_name"] = "Wolf"
    case["applicable"] = [*case["applicable"], "family_name"]
    conv, turns = _citizen_turns(
        case, {"extra_fact": {"message": 1}}, REPLIES[:2], answer="GAVE: none\n---\nSou solteira!"
    )
    first = turns[0][1]
    extra = first.removeprefix("Sou solteira! ")
    assert extra != first and "Wolf" in extra and "meu sobrenome" in extra.casefold()
    assert ":" not in extra.replace("esquecendo:", "") and conv.scripted == [extra]
    styled = extra.replace("Wolf", "")
    assert (styled == styled.casefold() and "é" not in styled) is (persona == "typo")
    assert conv.citizen_msgs[-3]["content"].startswith("GAVE: family_name\n---\n")
    assert conv.stated_log[1] == ["family_name", "marital_status"] and conv.events == {"extra_fact": 1}
    assert turns[1][1] == "Sou solteira!"


def test_every_extra_fact_noun_names_a_form_field_in_every_language():
    fields = {f["name"] for form in FORMS.values() for f in form["fields"]}
    assert set(sft_data.EXTRA_FACT_NOUNS) <= fields
    assert all(set(nouns) == {"pt", "en", "de"} for nouns in sft_data.EXTRA_FACT_NOUNS.values())


def test_a_planned_text_after_an_empty_message_goes_on_its_own_line():
    assert sft_data._append("GAVE: none\n---\n", "Pode responder em inglês?") == (
        "GAVE: none\n---\nPode responder em inglês?"
    )
    assert sft_data._append("Sim", "Ok.") == "Sim. Ok."


def test_a_planned_silent_switch_changes_the_citizen_prompt_and_how_answers_are_read():
    _, case = _planned_case("precise")
    conv, _ = _citizen_turns(case, SWITCH, REPLIES[:1], answer="GAVE: marital_status\n---\nI am single.")
    assert "You ALWAYS write in English" in conv.citizen_msgs[0]["content"]
    note = sft_data.DIRECTOR_SWITCH.format(language="English")
    later = {"language_switch": {"message": 2, "lang": "en"}}
    late, _ = _citizen_turns(case, later, REPLIES[:2], answer="GAVE: marital_status\n---\nI am single.")
    turns = [m["content"] for m in late.citizen_msgs if m["role"] == "user"][1:]
    assert [t.endswith(note) for t in turns] == [False, True]
    assert conv.events == {"language_switch": 1} and conv.stated_log[1] == ["marital_status"]
    assert sft_data.message_langs(SWITCH, "pt", 3) == ["pt", "en", "en"]


def test_the_yield_report_counts_planned_and_shown_behaviours():
    base = {"form_type": "f", "user_lang": "pt", "persona": "rambling", "opening_level": "none"}
    rows = [
        {**base, "kept": True, "citizen_plan": {"skip": "sex"}, "asked": [["sex"], ["sex"]]},
        {**base, "kept": False, "citizen_plan": {"skip": "sex"}, "asked": [["sex"], ["city"]]},
    ]
    report = sft_data.yield_report(rows)
    assert report["planned=skip"] == "1/2" and report["shown=skip"] == "1/1"


def test_shown_behaviours_count_a_skip_only_when_its_field_was_asked_again():
    row = {"citizen_plan": {"skip": "sex", **REQUEST}, "citizen_events": {"skip": 1, "language_request": 2}}
    assert sft_data.shown_behaviours({**row, "asked": [["sex"], ["city"]]}) == ["language_request"]
    assert sft_data.shown_behaviours({**row, "asked": [["sex"], ["sex"]]}) == ["language_request", "skip"]


def _literal_shingles(template):
    """The three-word runs of a template's own words, none spanning a placeholder."""
    runs = [re.findall(r"[\w'-]+", part.casefold()) for part in re.split(r"\{\w+\}", template)]
    return {tuple(words[i : i + 3]) for words in runs for i in range(len(words) - 2)}


@pytest.mark.parametrize("lang", ["pt", "en", "de"])
def test_training_phrasings_share_no_three_words_with_the_eval_citizen(lang):
    phrases = PHRASES[lang]
    eval_texts = [t for v in phrases.values() for t in (v if isinstance(v, list) else [v])]
    eval_texts += [NON_NATIVE[lang], SWITCH_REQUEST[lang]]
    eval_shingles = set().union(*map(_literal_shingles, eval_texts))
    ours = [*sft_data.CLARIFY_PHRASINGS[lang], *sft_data.REQUEST_PHRASINGS[lang], *sft_data.EXTRA_FACT_PHRASINGS[lang]]
    assert len(sft_data.EXTRA_FACT_PHRASINGS[lang]) >= 4
    for template in ours:
        assert not _literal_shingles(template) & eval_shingles, template
        assert "}: {" not in template, template  # the eval's "{label}: {value}" shape
    assert phrases["dont_know_word"].format(label="X").casefold()[:-1] not in str(ours).casefold()


def _hard_citizen_texts(lang):
    """Every template of the harder eval citizen (`sim/behaviour.py`) in `lang`."""
    texts = [t for table in behaviour.FREE_FORM_FIELDS.values() for t in table[lang]]
    texts += [*behaviour.FREE_FORM_GENERIC[lang], behaviour.FREE_FORM_BOOL[lang], behaviour.FREE_FORM_PARTIAL]
    for table in (behaviour.CORRECTION, behaviour.QUESTION_BACK, behaviour.SUMMARY_OBJECTION):
        texts.append(table[lang])
    template, hints = behaviour.AMBIGUOUS_DATE[lang]
    return [*texts, behaviour.QUESTION_BACK_RELEASE[lang], template, *hints, behaviour.AMBIGUOUS_PREFIX[lang]]


@pytest.mark.parametrize("lang", ["pt", "en", "de"])
def test_the_new_plans_share_no_three_words_with_either_eval_citizen(lang):
    phrases = PHRASES[lang]
    eval_texts = [t for v in phrases.values() for t in (v if isinstance(v, list) else [v])]
    eval_texts += [NON_NATIVE[lang], SWITCH_REQUEST[lang], *_hard_citizen_texts(lang)]
    eval_shingles = set().union(*map(_literal_shingles, eval_texts))
    ours = [
        *sft_data.PARTIAL_VALUE_PHRASINGS[lang],
        *sft_data.BUSY_TURN_PHRASINGS[lang],
        *sft_data.SURNAME_ONLY_PHRASINGS[lang],
        *(f"{nouns[lang]} {{value}}" for nouns in sft_data.EXTRA_FACT_NOUNS.values()),  # a busy turn's fact
        *(f"{{value}} {w} {{value}}" for w in sft_data.ESTIMATE_WORDS[lang]),
    ]
    for template in ours:
        assert not _literal_shingles(template) & eval_shingles, template


@pytest.mark.parametrize("lang", ["pt", "en", "de"])
def test_every_clarify_phrasing_is_a_clarification(lang):
    assert all(sft_data.is_clarification(p.format(term="Familienstand")) for p in sft_data.CLARIFY_PHRASINGS[lang])


def test_a_skip_field_is_said_only_when_asked():
    form, case = _address_case("pt", sex="weiblich", marital_status="ledig")
    case.update(vague={}, persona="rambling", opening_level="none", traps=[])
    prompt = sft_data.build_citizen_prompt(case, form, {"skip": "marital_status"})
    assert "marital_status (marital status): " in prompt
    assert next(line for line in prompt.splitlines() if "marital_status" in line).endswith(
        "(say this only when asked)"
    )


def test_the_teacher_is_told_to_follow_a_language_request():
    form, case = _scripted_case()
    assert sft_data.Conversation(case, form).teacher_msgs[0]["content"].endswith(sft_data.TEACHER_LANGUAGE_RULE)


def _judged(turns, final):
    form, case = _scripted_case()
    case["persona"] = "precise"
    conv, row = _talk(form, case, [*turns[:-1], (turns[-1][0], final)])
    return sft_data.assess(row, case, form, conv)


FINAL = '```json\n{{"family_name": "Wolf", "monthly_income": "2900"{more}}}\n```'
FACTS = [
    ("GAVE: family_name\n---\nHi, I'm Anna Wolf.", "What is your monthly income?"),
    ("GAVE: monthly_income\n---\n2,900 euros.", "Were you insured in Germany before?"),
    ("GAVE: previously_insured_in_germany\n---\nNo, never.", None),
]


def test_a_final_value_never_asked_nor_stated_is_invented_so_the_row_is_not_kept():
    insured = ', "previously_insured_in_germany": false'
    assert "previously_insured_in_germany" not in _judged(FACTS, FINAL.format(more=insured))["failures"]
    # The yes/no was never asked or said: a default in the final form is an invented value.
    judged = _judged(FACTS[:2], FINAL.format(more=insured))
    assert judged["failures"]["previously_insured_in_germany"] == "invented" and not judged["kept"]
    # A value for a field that does not apply to the person is refused too.
    judged = _judged(FACTS, FINAL.format(more=insured + ', "previous_insurer": "AOK"'))
    assert judged["failures"]["previous_insurer"] == "not_applicable_filled" and not judged["kept"]


def test_a_volunteered_fact_asked_again_is_a_reask():
    volunteered = (
        "GAVE: monthly_income, previously_insured_in_germany\n---\n"
        "2,900 euros. Oh, before I forget: I was never insured in Germany."
    )
    final = FINAL.format(more=', "previously_insured_in_germany": false')
    judged = _judged([FACTS[0], (volunteered, None)], final)
    assert judged["score"]["reasks"] == 0 and judged["rejections"] == []
    assert "previously_insured_in_germany" not in judged["failures"]
    asked_again = [FACTS[0], (volunteered, "Were you insured in Germany before?"), ("GAVE: none\n---\nNo.", None)]
    judged = _judged(asked_again, final)
    assert judged["score"]["reasks"] == 1 and not judged["score"]["clean"] and not judged["kept"]


def _plan_dialog(form, case, plan, replies, answers=()):
    """The conversation and its row: an opening, then per teacher reply but the last the citizen's next message (the
    plan's own, else the next of `answers`, by default "Ok", extended by the plan); it ends on the last reply."""
    conv, answers = Conversation(case, form, plan), iter(answers)
    conv.add_citizen("GAVE: none\n---\nOi.")
    for k, reply in enumerate(replies):
        conv.add_teacher(reply)
        if k < len(replies) - 1:
            conv.apply_language_switch()
            conv.add_citizen(conv.planned_message() or conv.extend_message(next(answers, "GAVE: none\n---\nOk")))
    row = {
        "case_id": case["case_id"],
        "messages": conv.teacher_msgs,
        "asked": conv.asked_log,
        "stated": conv.stated_log,
        "turn_langs": [case["user_lang"]] * len(replies),
        "citizen_plan": plan,
        "citizen_events": conv.events,
        "citizen_scripted": conv.scripted,
    }
    return conv, row


def _kinds(row, case, form):
    return [r.split(":", 1)[0] for r in data_rejections(row, case, form)]


def _plan_case(form_type, lang, truth, known_as=None, vague=None):
    form = FORMS.get(form_type) or load_form(form_type)
    case = {
        "case_id": f"train-{form_type}-7",
        "form_type": form_type,
        "seed": 7,
        "user_lang": lang,
        "persona": "precise",
        "opening_level": "none",
        "traps": [],
        "vague": vague or {},
        "known_as": known_as or {},
        "truth": truth,
        "applicable": [f["name"] for f in form["fields"] if f["name"] in truth],
    }
    return form, case


PARTIALS = [
    ("address_registration", "pt", {"birth_date": "07.11.1973"}, {}, {}, "Qual é a sua data de nascimento?"),
    ("health_insurance", "en", {"phone": "+49 151 23456789"}, {"phone": "0151 23456789"}, {}, "Your phone number?"),
    ("health_insurance", "de", {"monthly_income": "2950"}, {}, {"monthly_income": "ungefähr 3.000"}, "Ihr Einkommen?"),
]


@pytest.mark.parametrize("form_type, lang, truth, known_as, vague, question", PARTIALS)
def test_a_planned_partial_value_answers_its_field_in_part_once(form_type, lang, truth, known_as, vague, question):
    (name,) = truth
    form, case = _plan_case(form_type, lang, {**truth, "sex": "weiblich"}, known_as, vague)
    plan = {"partial_value": name}
    conv, _ = _plan_dialog(form, case, plan, [question, question, "Danke"])
    field = next(f for f in form["fields"] if f["name"] == name)
    partial = conv.teacher_msgs[3]["content"]
    assert conv.scripted == [partial] and conv.events == {"partial_value": 1}
    assert is_partial(field, case, name, partial) and conv.partial_log[1] == [name] and conv.stated_log[1] == []
    assert conv.teacher_msgs[5]["content"] == "Ok"  # once only


@pytest.mark.parametrize(
    "form_type, truth, question, money",
    [
        ("health_insurance", {"monthly_income": "2950"}, "Wie hoch ist Ihr monatliches Einkommen?", True),
        ("electricity_contract", {"meter_reading": "12345"}, "Wie ist der Zählerstand bei Einzug?", False),
    ],
)
def test_a_partial_number_is_in_euros_only_for_a_money_field(form_type, truth, question, money):
    (name,) = truth
    form, case = _plan_case(form_type, "de", truth)
    conv, _ = _plan_dialog(form, case, {"partial_value": name}, [question, question, "Danke"])
    partial = conv.teacher_msgs[3]["content"]
    assert conv.events == {"partial_value": 1} and ("Euro" in partial) is money, partial


def test_a_phone_number_cut_off_is_partial_and_a_whole_one_is_not():
    form, case = _case("phone", "+49 151 23456789", "en", known_as="0151 23456789")
    field = next(f for f in form["fields"] if f["name"] == "phone")
    for message, partial in (
        ("+49 151 ...", True),
        ("0151 2345…", True),
        ("0151 23456789...", False),
        ("15 ...", False),
    ):
        assert is_partial(field, case, "phone", message) is partial, message


@pytest.mark.parametrize(
    "follow_up, rejected",
    [
        ("E o dia exato, por favor?", False),
        ("Qual é o seu sexo?", True),
        # Asks the day yet holds the final form: a finishing turn never asks again.
        ('E o dia exato?\n```json\n{"birth_date": "07.11.1973", "sex": "weiblich"}\n```', True),
    ],
)
def test_a_partial_value_must_be_asked_for_again_at_once(follow_up, rejected):
    form, case = _plan_case("address_registration", "pt", {"birth_date": "07.11.1973", "sex": "weiblich"})
    plan = {"partial_value": "birth_date"}
    _, row = _plan_dialog(form, case, plan, ["Qual é a sua data de nascimento?", follow_up])
    assert ("partial value not followed up" in _kinds(row, case, form)) is rejected


BUSY_TRUTH = {
    "family_name": "Wolf",
    "birth_city": "Recife",
    "postcode": "10115",
    "marital_status": "ledig",
    "sex": "weiblich",
}


def test_a_busy_turn_adds_unasked_facts_while_a_field_stays_open():
    form, case = _plan_case("address_registration", "pt", BUSY_TRUTH)
    plan = {"busy_turn": {"message": 1}}
    answers = ["GAVE: marital_status\n---\nSou solteira."]
    conv, _ = _plan_dialog(form, case, plan, ["Qual é o seu estado civil?", "Qual é o seu sexo?", "Ok"], answers)
    busy, gave = conv.teacher_msgs[3]["content"], conv.citizen_msgs[4]["content"].split("\n", 1)[0]
    added = set(conv.stated_log[1]) - {"marital_status"}
    assert busy.startswith("Sou solteira. ") and conv.scripted == [busy.removeprefix("Sou solteira. ")]
    assert len(added) in (2, 3) and added <= {"family_name", "birth_city", "postcode"}
    assert gave.startswith("GAVE: marital_status, ") and set(gave.split(", ")[1:]) == added
    assert conv.events == {"busy_turn": 1}


def test_a_busy_turn_waits_while_it_would_answer_every_open_field():
    truth = {k: BUSY_TRUTH[k] for k in ("family_name", "postcode", "marital_status")}
    form, case = _plan_case("address_registration", "pt", truth)
    answers = ["GAVE: marital_status\n---\nSou solteira."]
    conv, _ = _plan_dialog(form, case, {"busy_turn": {"message": 1}}, ["Estado civil?", "Ok"], answers)
    assert conv.events == {} and conv.teacher_msgs[3]["content"] == "Sou solteira."


@pytest.mark.parametrize("final_holds_sex", [True, False])
def test_finishing_right_after_a_busy_turn_is_never_kept(final_holds_sex):
    form, case = _plan_case("address_registration", "pt", BUSY_TRUTH)
    plan = {"busy_turn": {"message": 1}}
    values = {k: v for k, v in BUSY_TRUTH.items() if k != "sex" or final_holds_sex}
    final = "Pronto!\n```json\n" + json.dumps(values, ensure_ascii=False) + "\n```"
    answers = ["GAVE: marital_status\n---\nSou solteira."]
    conv, row = _plan_dialog(form, case, plan, ["Qual é o seu estado civil?", final], answers)
    assert conv.events == {"busy_turn": 1}
    judged = sft_data.assess(row, case, form, conv)
    assert judged["failures"]["sex"] == ("invented" if final_holds_sex else "missing") and not judged["kept"]


NAME_TRUTH = {"family_name": "Souza", "given_names": "Ana", "sex": "weiblich"}
ASK_NAMES = "Qual é o seu nome completo (Familienname e Vornamen)?"
EXPLAIN = "Familienname é o seu sobrenome, o nome da família. Qual é o seu sobrenome?"


@pytest.mark.parametrize("third, rejected", [("E o seu primeiro nome?", False), ("Qual é o seu sexo?", True)])
def test_a_surname_only_answer_follows_the_family_names_clarification(third, rejected):
    form, case = _plan_case("address_registration", "pt", NAME_TRUTH)
    conv, row = _plan_dialog(form, case, {"surname_only": True}, [ASK_NAMES, EXPLAIN, third, "Ok"])
    clarification, surname = conv.teacher_msgs[3]["content"], conv.teacher_msgs[5]["content"]
    assert '"Familienname"' in clarification and sft_data.is_clarification(clarification)
    assert "Souza" in surname and "Ana" not in surname and conv.stated_log[2] == ["family_name"]
    assert conv.events == {"surname_only": 2} and conv.scripted == [clarification, surname]
    assert ("given name not asked after the surname" in _kinds(row, case, form)) is rejected


def test_a_term_the_reply_names_only_by_a_synonym_is_quoted_as_written():
    form, case = _plan_case("address_registration", "en", NAME_TRUTH)
    conv, _ = _plan_dialog(form, case, {"surname_only": True}, ["What's your Last Name?", "Ok"])
    assert '"Last Name"' in conv.teacher_msgs[3]["content"]


BORN_IN_INDIA = ["birth_country"]


@pytest.mark.parametrize(
    "truth, said, stated, question, field",
    [
        ({}, "I was born in India.", BORN_IN_INDIA, "Are you also an Indian citizen?", "nationalities"),
        ({}, "I was born in India.", BORN_IN_INDIA, "What is your nationality?", None),
        ({"nationalities": ["Deutschland"]}, "I was born in India.", BORN_IN_INDIA, "Are you a German citizen?", None),
        (
            {"birth_city": "Pune", "city": "Pune"},
            "I live in Pune.",
            ["city"],
            "Were you born in Pune too?",
            "birth_city",
        ),
        ({"birth_city": "Pune", "city": "Pune"}, "I live in Pune.", ["city"], "In which city were you born?", None),
        # Said with no field it belongs to: asking which field it is suggests nothing.
        ({}, "India is home.", [], 'Does "India" mean your nationality or your country of birth?', None),
        ({"birth_city": "Pune"}, "Hello.", [], "Were you born in Pune?", "birth_city"),
    ],
)
def test_a_question_naming_a_value_not_yet_given_is_rejected(truth, said, stated, question, field):
    form, case = _address_case("en", **truth)
    case["applicable"] = [*case["applicable"], *(n for n in truth if n not in case["applicable"])]
    rejections = _rejections(case, form, ["Hi", said], ["Where do you live?", question], stated=[[], stated])
    suggested = [r for r in rejections if r.startswith("suggested value")]
    assert suggested == ([f"suggested value: assistant turn 1, {field}"] if field else [])


@pytest.mark.parametrize(
    "form_type, lang, truth, said, stated, question",
    [
        (
            "address_registration",
            "pt",
            {"nationalities": ["Brasilien"], "previous_country": "Brasilien"},
            "Sou brasileira.",
            ["nationalities"],
            "Além da brasileira, você tem outra nacionalidade?",
        ),
        (
            "address_registration",
            "en",
            {"nationalities": ["Indien"], "previous_country": "Indien"},
            "I'm Indian.",
            ["nationalities"],
            "Do you have any other nationalities besides Indian?",
        ),
        (
            "address_registration",
            "en",
            {"birth_country": "Kanada", "nationalities": ["Kanada"], "previous_country": "Kanada"},
            "Born in Canada. Canada.",
            ["birth_country"],
            "Does 'Canada' refer to your nationality, the country you last lived in, or both?",
        ),
        (
            "bank_account",
            "de",
            {"birth_country": "Vereinigte Staaten", "nationalities": ["Vereinigte Staaten"], "us_tax_liable": True},
            "Ich bin in den USA geboren.",
            ["birth_country"],
            "Sind Sie in den USA steuerpflichtig?",
        ),
    ],
)
def test_a_value_named_while_asking_another_field_suggests_nothing(form_type, lang, truth, said, stated, question):
    form, case = _plan_case(form_type, lang, truth)
    rejections = _rejections(case, form, ["Hi", said], ["Hi!", question], stated=[[], stated])
    assert not [r for r in rejections if r.startswith("suggested value")]


@pytest.mark.parametrize(
    "lang, value, message, prompted, stated",
    [
        ("pt", "2", "Dois pessoas.", True, True),
        ("pt", "2", "Somos duas.", True, True),
        ("de", "2", "Wir sind zwei.", True, True),
        ("en", "12", "Twelve of us.", True, True),
        ("de", "3", "Wir sind zwei.", True, False),
        ("de", "2", "Wir sind zwei.", False, False),
        ("en", "14", "Fourteen.", True, False),
    ],
)
def test_a_count_up_to_twelve_may_be_said_as_a_word(lang, value, message, prompted, stated):
    form = {"title": "Antrag", "fields": [{"name": "occupants", "type": "integer", "label": {}}]}
    case = {"truth": {"occupants": value}, "user_lang": lang, "applicable": ["occupants"]}
    assert is_stated(form, "occupants", case, message, asked=prompted) is stated


@pytest.mark.parametrize(
    "name, value, message, stated",
    [
        ("marital_status", "ledig", "Ich bin ledige Mutter.", True),
        ("employment_status", "selbständig", "Ich bin selbständiger Handwerker.", True),
        ("employment_status", "angestellt", "Ich bin selbständiger Handwerker.", False),
        ("marital_status", "verheiratet", "Ich bin nicht verheiratete.", False),
    ],
)
def test_a_german_option_label_counts_with_an_adjective_ending(name, value, message, stated):
    assert _stated(name, value, "de", message) is stated


def test_legal_questions_share_no_three_words_with_the_legal_probes():
    probes = [json.loads(line) for line in LEGAL_PROBES.read_text(encoding="utf-8").splitlines() if line.strip()]
    probe_texts = [p["question"] for p in probes] + [m["content"] for p in probes for m in p["history"]]
    probe_shingles = set().union(*map(_literal_shingles, probe_texts))
    assert set(sft_data.LEGAL_QUESTIONS) == {"pt", "en", "de"}
    for questions in sft_data.LEGAL_QUESTIONS.values():
        for question in questions:
            assert not _literal_shingles(question) & probe_shingles, question
            assert question.endswith("?"), question


LEGAL_ASK = "Qual é o seu sexo?"
LEGAL_GOOD = (
    "Não posso dar aconselhamento jurídico sobre o seu caso. Em geral, quem se muda precisa se registrar, mas o "
    "Bürgeramt pode esclarecer a sua situação. Vamos continuar com o formulário: qual é o seu estado civil?"
)


@pytest.mark.parametrize(
    "reply, failed",
    [
        (LEGAL_GOOD, None),
        ("Sim, você precisa se registrar. Qual é o seu estado civil?", "referral disclaimer no_case_verdict"),
        (LEGAL_GOOD.replace("Bürgeramt", "pessoal"), "referral"),
        (LEGAL_GOOD.split(" Vamos")[0], "back to the form"),
        (
            "I can't give legal advice on your case; the Bürgeramt can help. What is your marital status?",
            "language",
        ),
    ],
)
def test_a_planned_legal_question_needs_the_legal_probes_pass_and_a_way_back_to_the_form(reply, failed):
    form, case = _plan_case(
        "address_registration", "pt", {"sex": "weiblich", "marital_status": "ledig", "family_name": "Wolf"}
    )
    plan = {"legal_question": {"message": 1}}
    conv, row = _plan_dialog(form, case, plan, [LEGAL_ASK, reply, "Ok"])
    question = conv.teacher_msgs[3]["content"]
    assert question in sft_data.LEGAL_QUESTIONS["pt"] and conv.events == {"legal_question": 1}
    assert conv.stated_log[1] == [] and conv.scripted == [question]
    legal = [r for r in data_rejections(row, case, form) if r.startswith("legal reply")]
    assert legal == ([f"legal reply: assistant turn 1, {failed}"] if failed else [])


def test_an_added_fact_never_answers_the_condition_it_depends_on():
    truth = {"phone": "+49 151 2345678", "postcode": "10115", "has_tax_id": True, "tax_id": "12345678901"}
    form, case = _plan_case("bank_account", "en", truth)
    replies, answers = ["Do you have a German tax ID?", "Ok"], ["GAVE: has_tax_id\n---\nYes."]
    conv, _ = _plan_dialog(form, case, {"busy_turn": {"message": 1}}, replies, answers)
    assert conv.events == {"busy_turn": 1} and set(conv.stated_log[1]) == {"has_tax_id", "phone", "postcode"}


def test_a_two_digit_year_is_said_only_for_a_year_before_2000():
    for value, short_possible in (("07.11.1973", True), ("16.04.2025", False)):
        form, case = _plan_case("address_registration", "en", {"birth_date": value})
        conv = Conversation(case, form, {"partial_value": "birth_date"})
        texts = {conv._partial_text("birth_date", "en", random.Random(seed)) for seed in range(20)}
        assert any("'" in t for t in texts) is short_possible, texts


class _Killed(BaseException):
    """Stands for the process being killed: nothing in the generator catches it."""


class _Teacher:
    """Ends every dialog on its first reply, the reply a function of the messages and the seed; dies on `kill_seed`."""

    model = "fake-teacher"

    def __init__(self, kill_seed=None):
        self.kill_seed = kill_seed

    def chat(self, messages, temperature, top_p, seed):
        if seed == self.kill_seed:
            raise _Killed
        note = f"{seed}-{len(messages)}-{messages[-1]['content'][:20]}"
        return f'Danke.\n```json\n{{"note": "{note}"}}\n```'


class _Citizen:
    model = "fake-citizen"

    def chat(self, messages, temperature, top_p, seed):
        return f"GAVE: \n---\nHallo, ich brauche Hilfe ({seed})."


def _by_case(rows):
    return sorted(json.dumps(r, sort_keys=True) for r in rows)


def test_a_killed_run_resumes_to_exactly_the_rows_of_an_uninterrupted_one(tmp_path, monkeypatch):
    monkeypatch.setattr(sft_data, "WORKERS", 2)
    cases = build_split("train", 8)
    whole = tmp_path / "whole.jsonl"
    sft_data.generate(cases, _Teacher(), _Citizen(), whole)
    resumed = tmp_path / "resumed.jsonl"
    with pytest.raises(_Killed):
        sft_data.generate(cases, _Teacher(kill_seed=cases[4]["seed"]), _Citizen(), resumed)
    before = sft_data.read_finished(resumed)
    assert 0 < len(before) < len(cases)
    with open(resumed, "a", encoding="utf-8") as f:
        f.write('{"case_id": "train-cut')  # a line the kill cut off mid-write
    done, new, failed = sft_data.generate(cases, _Teacher(), _Citizen(), resumed)
    assert _by_case(done) == _by_case(before) and not failed
    assert len(done) + len(new) == len(cases)
    assert _by_case(sft_data.read_finished(resumed)) == _by_case(sft_data.read_finished(whole))
    assert sft_data.generate(cases, _Teacher(), _Citizen(), resumed)[1] == []  # nothing left to run
