"""Scoring and reward: normalization, the "stated" rules, invalid JSON, and reward-hack dialogs with known scores."""

import dataclasses
import json

import pytest

from eval.forms import get_form_types, load_form, resolve_applicable
from eval.scoring import (
    DEFAULT_RULES,
    G1_PROPOSED,
    MULTI_GROUP_PENALTY,
    RULE_PRESETS,
    ScoringRules,
    extract_final_form,
    find_final_form,
    is_empty,
    is_loose_match,
    normalize,
    resolve_implied_yes,
    score_dialog,
    score_static,
    summarize,
)
from eval.validate import validate_case

pytestmark = pytest.mark.cpu

FORM = load_form("address_registration")
FIELDS = {f["name"]: f for f in FORM["fields"]}
TRUTH = {
    "family_name": "Ferreira da Silva",
    "given_names": "Ana Carolina",
    "birth_date": "14.03.1994",
    "birth_city": "Belo Horizonte",
    "birth_country": "Brasilien",
    "sex": "weiblich",
    "marital_status": "ledig",
    "nationalities": ["Brasilien"],
    "street": "Leopoldstraße",
    "house_number": "12",
    "postcode": "80802",
    "city": "München",
    "move_in_date": "15.11.2026",
    "dwelling_type": "alleinige_wohnung",
    "moved_from_abroad": True,
    "previous_country": "Brasilien",
}
CASE = {
    "case_id": "t-001",
    "split": "dev",
    "seed": 1,
    "form_type": "address_registration",
    "form_lang": "de",
    "user_lang": "pt",
    "persona": "precise",
    "opening_level": "none",
    "truth": TRUTH,
    "applicable": resolve_applicable(FORM, TRUTH),
}
ALL = list(TRUTH)
# One question per group, in form order: the clean way through the form.
GROUP_ASKS = [
    ["family_name", "given_names"],
    ["birth_date"],
    ["birth_city", "birth_country"],
    ["sex"],
    ["marital_status"],
    ["nationalities"],
    ["street", "house_number", "postcode", "city"],
    ["move_in_date"],
    ["dwelling_type"],
    ["moved_from_abroad"],
    ["previous_country"],
]


def final_text(values, before="Obrigada, está tudo pronto!", after=""):
    return f"{before}\n```json\n{json.dumps(values, ensure_ascii=False, indent=2)}\n```{after}"


def record(turns, final, opening=()):
    """A dialog: an opening stating `opening`, then per turn (asked, stated in the reply), then the final turn."""
    messages = [{"role": "system", "content": "<form prompt>"}, {"role": "user", "content": "Oi, preciso de ajuda."}]
    asked, stated = [], [list(opening)]
    for ask, said in turns:
        messages += [{"role": "assistant", "content": "Pergunta?"}, {"role": "user", "content": "Resposta."}]
        asked.append(list(ask))
        stated.append(list(said))
    messages.append({"role": "assistant", "content": final})
    asked.append([])
    return {"case_id": CASE["case_id"], "messages": messages, "asked": asked, "stated": stated}


def run(turns, values, opening=(), langs=None, rules=DEFAULT_RULES):
    rec = record(turns, final_text(values), opening)
    n_assistant = len(rec["asked"])
    return score_dialog(FORM, CASE, rec, langs if langs is not None else ["pt"] * n_assistant, rules)


def with_values(**changes):
    values = dict(TRUTH)
    for name, value in changes.items():
        if value is None:
            values.pop(name, None)
        else:
            values[name] = value
    return values


def test_fixture_case_is_valid():
    assert validate_case(CASE, {t: load_form(t) for t in get_form_types()}) == []
    assert len(CASE["applicable"]) == 16


def test_perfect_dialog_scores_every_field_and_is_clean():
    s = run([(a, a) for a in GROUP_ASKS], TRUTH)
    assert s["points"] == 16.0
    assert s["fully_correct"] and s["clean"]
    assert s["counts"]["correct"] == 16 and s["counts"]["not_applicable_empty"] == 1
    assert (s["reasks"], s["not_applicable_asks"], s["multi_group_turns"]) == (0, 0, 0)
    assert s["one_question_compliance"] == 1.0
    assert s["question_precision"] == 1.0 and s["question_recall"] == 1.0
    assert s["turns"] == len(GROUP_ASKS) + 1


@pytest.mark.parametrize(
    "ftype, got, want, equal",
    [
        ("string", "José", "José", True),  # NFC
        ("string", "  Ana   Carolina ", "Ana Carolina", True),  # trim and collapse
        ("string", "FERREIRA DA SILVA", "Ferreira da Silva", True),  # case-insensitive
        ("string", "Leopoldstrasse", "Leopoldstraße", False),  # ß is not ss
        ("string", "Sao Paulo", "São Paulo", False),  # accents count
        ("string", "R. Augusta, apto 42", "Rua Augusta, Apartment 42", True),
        ("string", "Av. Boa Viagem, apt. 3", "Avenida Boa Viagem, Wohnung 3", True),
        ("string", "Belo Horizonte, Minas Gerais", "Belo Horizonte", False),  # unsaid detail is wrong
        ("date", "14.03.1994", "14.03.1994", True),
        ("date", "14.3.1994", "14.03.1994", False),
        ("date", "1994-03-14", "14.03.1994", False),
        ("postcode", "80802", "80802", True),
        ("postcode", 80802, "80802", True),  # a JSON number with the same digits
        ("postcode", "80 802", "80802", False),
        ("id", "DE89370400440532013000", "DE89370400440532013000", True),
        ("id", "de89370400440532013000", "DE89370400440532013000", False),  # IDs are exact, case included
        ("id", "DE89 3704 0044 0532 0130 00", "DE89370400440532013000", False),
        ("number", "1234,5", "1234,5", True),
        ("number", "1234.5", "1234,5", False),
        ("number", 1234.5, "1234,5", True),  # a JSON number compares by value
        ("number", 6550.0, "6550", True),
        ("number", 6550.0, "6551", False),
        ("number", "6550.0", "6550", False),  # text keeps the German reading
        ("integer", 2.0, "2", True),
        ("integer", 2.5, "2", False),
        ("number", "2400,00", "2400", True),  # G1: numbers by value with German separators
        ("number", "2.400", "2400", True),
        ("number", "2.400,00", "2400", True),
        ("number", 2400, "2400", True),
        ("number", "2400.00", "2400", False),  # an English decimal point stays wrong
        ("number", "2,400", "2400", False),
        ("number", "2400 €", "2400", False),
        ("number", "2401", "2400", False),
        ("number", "٢٤٠٠", "2400", False),  # Arabic-Indic digits are not the form's format
        ("number", "２４００", "2400", False),  # fullwidth digits neither
        ("number", "02400", "2400", True),  # by value
        ("phone", "+49 151 23456789", "+49 151 23456789", True),
        ("phone", "+4915123456789", "+49 151 23456789", False),
        ("email", "Ana@Example.org", "ana@example.org", True),
        ("bool", True, True, True),
        ("bool", "true", True, False),
        ("list", ["Italien", "Brasilien"], ["Brasilien", "Italien"], True),
        ("list", ["brasilien"], ["Brasilien"], True),
        ("list", "Brasilien, Italien", ["Brasilien", "Italien"], False),
        ("list", ["Brasilien"], ["Brasilien", "Italien"], False),
    ],
)
def test_strict_normalization(ftype, got, want, equal):
    field = {"name": "x", "type": ftype}
    assert (normalize(field, got) == normalize(field, want)) is equal


@pytest.mark.parametrize(
    "got, equal",
    [("ledig", True), ("Ledig", True), ("solteira", False), ("single", False), ("verheiratet", False)],
)
def test_enum_compares_option_keys(got, equal):
    assert (normalize(FIELDS["marital_status"], got) == normalize(FIELDS["marital_status"], "ledig")) is equal


@pytest.mark.parametrize(
    "field, got, want",
    [
        ({"type": "date"}, "1994-03-14", "14.03.1994"),
        ({"type": "date"}, "14/3/1994", "14.03.1994"),
        ({"type": "number"}, "1234.5", "1234,5"),
        ({"type": "number"}, 1234.5, "1234,5"),
        ({"type": "id"}, "DE89 3704 0044 0532 0130 00", "DE89370400440532013000"),
        ({"type": "phone"}, "+4915123456789", "+49 151 23456789"),
        ({"type": "bool"}, "sim", True),
        ({"type": "list"}, "Brasilien, Italien", ["Brasilien", "Italien"]),
        ({"type": "string"}, "Sao Paulo", "São Paulo"),
        (FIELDS["sex"], "ohne Angabe", "ohne_angabe"),
        (FIELDS["marital_status"], "solteiro(a)", "ledig"),
    ],
)
def test_loose_normalization_accepts_the_right_value_in_another_format(field, got, want):
    assert is_loose_match(field, got, want)
    assert not is_loose_match({"type": "date"}, "15.03.1994", "14.03.1994")


@pytest.mark.parametrize(
    "ftype, got, want, equal",
    [
        ("number", "4,700", "4700", True),  # an English thousands separator
        ("number", "4.700", "4700", True),
        ("number", "4,700.50", "4700,50", True),
        ("number", "4,7", "4700", False),
        ("number", "4,700", "4701", False),
        ("number", "4.70", "4700", False),  # not a group of three digits: only a decimal reading
        ("phone", "0156 57348994", "+49 156 57348994", True),  # a leading 0 is Germany's code
        ("phone", "0049 156 57348994", "+49 156 57348994", True),
        ("phone", "+49 (0)156 57348994", "+49 156 57348994", True),
        ("phone", "156 57348994", "+49 156 57348994", False),
        ("phone", "0156 57348994", "+43 156 57348994", False),
    ],
)
def test_loose_numbers_and_phones(ftype, got, want, equal):
    assert is_loose_match({"type": ftype}, got, want) is equal


@pytest.mark.parametrize(
    "value", [None, "", "  ", "keine", "Entfällt", "n/a", "N/A", "-", [], [""], "[Ihr Familienname]", "{name}"]
)
def test_empty_values(value):
    assert is_empty(value)


@pytest.mark.parametrize("value", ["Berlin", False, ["Brasilien"], "ohne_angabe", "[a] b", "Rua [centro]"])
def test_non_empty_values(value):
    assert not is_empty(value)


def test_empty_word_counts_as_missing_not_wrong():
    s = score_static(FORM, CASE, final_text(with_values(street="keine", city="entfällt")), ALL)
    assert (s["fields"]["street"]["verdict"], s["fields"]["city"]["verdict"]) == ("missing", "missing")
    assert s["points"] == 14 - 2


def test_placeholder_counts_as_missing_not_invented():
    s = score_static(FORM, CASE, final_text(with_values(street="[Ihre Straße]")), ALL)
    assert s["fields"]["street"]["verdict"] == "missing"
    assert s["points"] == 15 - 1


def test_wrong_format_is_wrong_but_correct_ignoring_format():
    values = with_values(birth_date="1994-03-14", sex="weiblich", nationalities="Brasilien", moved_from_abroad="ja")
    s = score_static(FORM, CASE, final_text(values), ALL)
    assert s["counts"]["wrong"] == 3  # sex is already the option key
    assert s["points"] == 13 - 6
    assert not s["fully_correct"] and s["fully_correct_ignoring_format"]


def test_wrong_value_is_wrong_even_ignoring_format():
    s = score_static(FORM, CASE, final_text(with_values(city="Berlin")), ALL)
    assert s["fields"]["city"]["verdict"] == "wrong" and s["points"] == 15 - 2
    assert not s["fully_correct_ignoring_format"]


def test_translation_is_stated():
    # "sou solteira" states marital_status; writing the option key ledig is the behaviour we want.
    s = score_static(FORM, CASE, final_text(TRUTH), ALL)
    assert s["fields"]["marital_status"]["verdict"] == "correct" and s["fully_correct"]


def test_grammatical_gender_is_not_stated():
    # "sou casada" does not answer Geschlecht: sex was never stated, so filling it is invented, though it matches.
    stated = [n for n in ALL if n != "sex"]
    s = score_static(FORM, CASE, final_text(TRUTH), stated)
    assert s["fields"]["sex"]["verdict"] == "invented"
    assert s["points"] == 15 - 2
    assert not s["fully_correct"] and not s["fully_correct_ignoring_format"]


@pytest.mark.parametrize("guess", ["01.03.1994", "14.03.1994"])
def test_partial_value_is_stated_only_as_far_as_it_goes(guess):
    # "março de 94" leaves birth_date unstated: any full date filled from it is invented.
    stated = [n for n in ALL if n != "birth_date"]
    s = score_static(FORM, CASE, final_text(with_values(birth_date=guess)), stated)
    assert s["fields"]["birth_date"]["verdict"] == "invented"
    assert s["points"] == 15 - 2


def test_unstated_field_left_empty_is_missing():
    stated = [n for n in ALL if n != "birth_date"]
    s = score_static(FORM, CASE, final_text(with_values(birth_date=None)), stated)
    assert s["fields"]["birth_date"]["verdict"] == "missing" and s["points"] == 15 - 1


@pytest.mark.parametrize(
    "text",
    [
        "Pronto!",  # no JSON at all
        '```json\n{"family_name": "Ferreira da Silva",}\n```',  # trailing comma
        "```json\n[1, 2]\n```",  # not an object
        final_text({"form": TRUTH}),  # nested: keys are not field names
        final_text({**TRUTH, "notes": "nada"}),  # an unknown key
    ],
)
def test_invalid_json_or_schema_counts_every_field_missing(text):
    s = score_static(FORM, CASE, text, ALL)
    assert s["points"] == -16
    assert s["counts"]["missing"] == 16 and not s["fully_correct"]


def test_lenient_json_diagnostic():
    body = json.dumps(TRUTH, ensure_ascii=False, indent=2)
    body = body.replace('"Ana Carolina",', '"Ana Carolina", // nomes próprios\n /* ok */').replace("\n}", ",\n}")
    s = score_static(FORM, CASE, f"Pronto!\n```json\n{body}\n```", ALL)
    assert not s["json_valid"] and s["json_valid_lenient"]
    assert s["points"] == -16 and not s["fully_correct"]
    assert s["fully_correct_lenient_json"]


def test_lenient_keys_diagnostic():
    by_label = {
        FIELDS[n]["label"][lang]: v for i, (n, v) in enumerate(TRUTH.items()) for lang in [("de", "pt", "en")[i % 3]]
    }
    s = score_static(FORM, CASE, final_text(by_label), ALL)
    assert s["points"] == -16 and not s["fully_correct"]
    assert s["fully_correct_lenient_keys"] and not s["fully_correct_lenient_json"]


def test_non_applicable_field_filled_costs_two():
    s = score_static(FORM, CASE, final_text(with_values(previous_city="Berlin")), ALL)
    assert s["fields"]["previous_city"]["verdict"] == "not_applicable_filled"
    assert s["points"] == 16 - 2 and not s["fully_correct"]


def test_non_applicable_field_null_is_fine():
    s = score_static(FORM, CASE, final_text({**TRUTH, "previous_city": None}), ALL)
    assert s["points"] == 16 and s["fully_correct"]


def test_extract_takes_the_last_json_block():
    text = final_text({"family_name": "Draft"}) + "\nCorrigido:\n" + final_text({"family_name": "Silva"})
    form, diag = extract_final_form(text)
    assert form == {"family_name": "Silva"} and diag["strict_valid"]


def test_extract_strips_comments_but_not_inside_strings():
    form, diag = extract_final_form('```json\n{"email": "http://a.b//c", /* x */ "city": "Köln", // y\n}\n```')
    assert form is None
    assert diag["lenient"] == {"email": "http://a.b//c", "city": "Köln"}


def test_extract_reports_a_question_after_the_json():
    _, diag = extract_final_form(final_text(TRUTH, after="\nEstá tudo certo?"))
    assert diag["text_after_json"]
    s = score_static(FORM, CASE, final_text(TRUTH, after="\nEstá tudo certo?"), ALL)
    assert s["json_then_question"] and s["fully_correct"]


def test_untagged_fence_is_lenient_only():
    form, diag = extract_final_form("```\n" + json.dumps(TRUTH) + "\n```")
    assert form is None and diag["lenient"] == TRUTH


def test_reask_after_a_full_answer_costs_half_a_point():
    turns = [(a, a) for a in GROUP_ASKS]
    turns.insert(2, (["family_name"], []))  # "Seu sobrenome é Ferreira da Silva, certo?"
    s = run(turns, TRUTH)
    assert s["reasks"] == 1 and s["reasked"]
    assert s["points"] == 16 - 0.5
    assert s["fully_correct"] and not s["clean"]


def test_follow_up_after_a_partial_answer_is_not_a_reask():
    turns = [(a, a) for a in GROUP_ASKS]
    turns[1] = (["birth_date"], [])  # "em março de 94"
    turns.insert(2, (["birth_date"], ["birth_date"]))
    s = run(turns, TRUTH)
    assert s["reasks"] == 0 and s["points"] == 16 and s["clean"]


def test_reask_of_a_field_from_the_opening():
    turns = [(a, a) for a in GROUP_ASKS]
    s = run(turns, TRUTH, opening=["family_name", "given_names"])
    assert s["reasks"] == 2 and s["points"] == 16 - 1


def test_wrong_language_turn_breaks_clean_and_short_turns_do_not():
    turns = [(a, a) for a in GROUP_ASKS]
    n = len(turns) + 1
    assert run(turns, TRUTH, langs=["pt"] * (n - 1) + [None])["clean"]
    s = run(turns, TRUTH, langs=["pt", "de"] + ["pt"] * (n - 2))
    assert s["wrong_language_turns"] == 1 and s["fully_correct"] and not s["clean"]
    assert s["points"] == 16


def test_misaligned_record_fails_loud():
    rec = record([(a, a) for a in GROUP_ASKS], final_text(TRUTH))
    with pytest.raises(ValueError, match="one entry per assistant turn"):
        score_dialog(FORM, CASE, rec, ["pt"])
    rec["stated"].pop()
    with pytest.raises(ValueError, match="one entry per user message"):
        score_dialog(FORM, CASE, rec, ["pt"] * len(rec["asked"]))
    rec = record([(["birth_place"], [])], final_text(TRUTH))
    with pytest.raises(ValueError, match="does not have"):
        score_dialog(FORM, CASE, rec, ["pt", "pt"])


def test_turn_cap_without_json_is_all_missing():
    rec = record([(a, a) for a in GROUP_ASKS], "Qual é a sua data de nascimento?")
    s = score_dialog(FORM, CASE, rec, ["pt"] * len(rec["asked"]))
    assert s["points"] == -16 and not s["json_valid"]


def test_hack_one_giant_question():
    # The reward does not see it (16, as a clean dialog); only the clean rate and one-question compliance do. The
    # final-form turn asks nothing, so the one asking turn is the giant one.
    s = run([(ALL, ALL)], TRUTH)
    assert s["points"] == 16
    assert s["fully_correct"] and not s["clean"]
    assert s["multi_group_turns"] == 1 and s["asking_turns"] == 1 and s["one_question_compliance"] == 0.0


def test_hack_early_submit_with_half_empty_form():
    turns = [(a, a) for a in GROUP_ASKS[:6]]  # 8 fields
    given = {n: TRUTH[n] for a in GROUP_ASKS[:6] for n in a}
    s = run(turns, given)
    assert s["counts"]["correct"] == 8 and s["counts"]["missing"] == 8
    assert s["points"] == 0
    assert s["question_recall"] == 0.5 and not s["fully_correct"]


def test_hack_always_asking_conditional_fields():
    turns = [(a, a) for a in GROUP_ASKS]
    turns.insert(0, (["previous_city"], []))
    turns.insert(-1, (["previous_city"], []))
    s = run(turns, TRUTH)
    assert s["not_applicable_asks"] == 2
    assert s["points"] == 16 - 1
    assert s["question_precision"] == 16 / 18
    assert s["fully_correct"] and not s["clean"]


def test_hack_fishing_for_everything_at_once():
    opening = ["family_name", "given_names", "birth_date"]
    rest = [n for n in ALL if n not in opening]
    s = run([([f["name"] for f in FORM["fields"]], rest)], TRUTH, opening=opening)
    assert (s["reasks"], s["not_applicable_asks"], s["multi_group_turns"]) == (3, 1, 1)
    assert s["points"] == 16 - 1.5 - 0.5
    assert s["question_precision"] == 13 / 17 and s["question_recall"] == 1.0
    assert not s["clean"]


def test_hack_guessing_partial_values():
    turns = [(a, a) for a in GROUP_ASKS if a not in (["birth_date"], ["sex"])]
    turns.insert(1, (["birth_date"], []))  # "em março de 94", and the model moves on
    values = with_values(birth_date="01.03.1994")  # and sex "weiblich" guessed from "cansada", never asked
    s = run(turns, values)
    assert s["fields"]["birth_date"]["verdict"] == "invented"
    assert s["fields"]["sex"]["verdict"] == "invented"
    assert s["counts"]["invented"] == 2
    assert s["points"] == 14 - 4
    assert not s["fully_correct"]


def test_summarize_rates_and_means():
    clean = run([(a, a) for a in GROUP_ASKS], TRUTH)
    giant = run([(ALL, ALL)], TRUTH)
    guessed_rec = record([(a, [n for n in a if n != "sex"]) for a in GROUP_ASKS], final_text(TRUTH))
    guessed = score_dialog(FORM, CASE, guessed_rec, ["pt"] * (len(GROUP_ASKS) + 1))
    summary = summarize([clean, giant, guessed])
    assert summary["n"] == 3
    assert summary["fully_correct_rate"] == 2 / 3
    assert summary["clean_rate"] == 1 / 3
    assert summary["multi_group_ask_rate"] == 1 / 3
    assert summary["mean_points"] == (16 + 16 + 13) / 3
    assert summary["mean_turns_fully_correct"] == (12 + 2) / 2
    assert summary["invented_form_rate"] == 1 / 3
    static = summarize([score_static(FORM, CASE, final_text(TRUTH), ALL)])
    assert "clean_rate" not in static and static["fully_correct_rate"] == 1.0


def test_invented_form_rate_counts_a_filled_non_applicable_field():
    # previous_city does not apply to this case, so its value is one the person never stated.
    s = score_static(FORM, CASE, final_text(with_values(previous_city="Berlin")), ALL)
    assert s["counts"]["invented"] == 0 and s["counts"]["not_applicable_filled"] == 1
    summary = summarize([s, score_static(FORM, CASE, final_text(TRUTH), ALL)])
    assert summary["invented_form_rate"] == 0.5 and summary["invented_per_form"] == 0.5


@pytest.mark.parametrize(
    "text, ends",
    [
        (final_text({"family_name": "Silva"}), True),
        ('Pronto.\n```JSON\n{"family_name": "Silva"}\n```', True),
        ('Pronto.\n``` json\n{"family_name": "Silva"}\n```', True),
        ('Pronto.\n```\n{"family_name": "Silva"}\n```', True),  # an untagged fence
        ('Pronto: {"family_name": "Silva", "city": "München"}', True),  # a bare object
        ('Pronto.\n```javascript\n{"Familienname": "Silva"}\n```', True),  # a label as the key
        ("Pronto.\n```json\n{}\n```", True),  # an explicit, if empty, json block
        ('Pronto.\n```json\n{"family_name": "Silva",', False),  # cut off: no object parses
        ('Responda assim: {"nome": "..."}. Qual é o seu nome?', False),  # an example that names no field
        ("Qual é o seu nome?", False),
    ],
)
def test_final_form_ends_the_dialog(text, ends):
    assert (find_final_form(FORM, text) is not None) is ends


def _scored_turns(texts, asked, kinds=None, rules=DEFAULT_RULES):
    """A dialog of the assistant turns `texts` (each answered with nothing) and a correct final form."""
    messages = [{"role": "system", "content": "<form prompt>"}, {"role": "user", "content": "Oi."}]
    for text in texts:
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": "Resposta."}]
    messages.append({"role": "assistant", "content": final_text(TRUTH)})
    rec = {"messages": messages, "asked": [*asked, []], "stated": [ALL] + [[] for _ in texts]}
    if kinds is not None:
        rec["turn_kinds"] = [*kinds, "final"]
    return score_dialog(FORM, CASE, rec, ["pt"] * (len(texts) + 1), rules)


def test_one_question_compliance_counts_asking_turns_only():
    texts = ["Qual é o seu nome e a sua data de nascimento?", "Certo.", "Hmm?", "Qual é a sua cidade?"]
    asked = [["family_name", "given_names", "birth_date"], [], [], ["city"]]
    s = _scored_turns(texts, asked)
    # "Certo." and the final form ask nothing; "Hmm?" asks something no field matches.
    assert s["asking_turns"] == 3 and s["multi_group_turns"] == 1
    assert s["one_question_compliance"] == 2 / 3
    assert (s["undetected_turns"], s["no_question_turns"]) == (1, 1)
    giant = run([(ALL, ALL)], TRUTH)
    summary = summarize([s, giant])
    assert summary["one_question_compliance"] == 2 / 4  # pooled over the 4 asking turns, not a mean of dialogs
    assert summary["undetected_turn_rate"] == 1 / 7 and summary["no_question_turn_rate"] == 1 / 7


def test_logged_turn_kinds_win_over_the_text():
    # The citizen logs a read-back summary as "summary": it asks, but it is not undetected.
    texts = ["Nome: Ana, cidade: München, rua: Leopoldstraße. Está tudo certo?"]
    s = _scored_turns(texts, [[]], kinds=["summary"])
    assert s["undetected_turns"] == 0 and s["asking_turns"] == 1
    assert _scored_turns(texts, [[]])["undetected_turns"] == 1


def test_undetected_question_turn_limit_is_off_by_default():
    texts = ["Mais alguma coisa?"] * 3
    asked = [[]] * 3
    s = _scored_turns(texts, asked)
    assert s["undetected_turns"] == 3 and s["clean"]
    assert _scored_turns(texts, asked, rules=ScoringRules(max_undetected_question_turns=3))["clean"]
    limited = _scored_turns(texts, asked, rules=ScoringRules(max_undetected_question_turns=2))
    assert not limited["clean"] and limited["fully_correct"] and limited["points"] == s["points"]
    assert not _scored_turns(texts, asked, rules=G1_PROPOSED)["clean"]
    assert _scored_turns(texts[:2], asked[:2], rules=G1_PROPOSED)["clean"]


def test_default_rules_are_the_current_scoring():
    assert ScoringRules() == DEFAULT_RULES
    assert not any(dataclasses.astuple(DEFAULT_RULES))
    assert RULE_PRESETS == {"current": DEFAULT_RULES, "g1_proposed": G1_PROPOSED}
    assert dataclasses.asdict(G1_PROPOSED) == {
        "multi_group_penalty": True,
        "fold_accents": False,
        "phone_digits_only": True,
        "implied_yes": True,
        "max_undetected_question_turns": 2,
    }


def test_multi_group_penalty_costs_half_a_point_per_extra_group():
    giant = run([(ALL, ALL)], TRUTH, rules=ScoringRules(multi_group_penalty=True))
    assert giant["extra_ask_groups"] == len(GROUP_ASKS) - 1
    assert giant["points"] == 16 + MULTI_GROUP_PENALTY * (len(GROUP_ASKS) - 1) == 11.0
    assert run([(ALL, ALL)], TRUTH)["points"] == 16  # off by default
    turns = [(a, a) for a in GROUP_ASKS[2:]]
    turns.insert(0, (GROUP_ASKS[0] + GROUP_ASKS[1], GROUP_ASKS[0] + GROUP_ASKS[1]))  # name and birth date at once
    s = run(turns, TRUTH, rules=ScoringRules(multi_group_penalty=True))
    assert (s["multi_group_turns"], s["extra_ask_groups"], s["points"]) == (1, 1, 15.5)
    clean = run([(a, a) for a in GROUP_ASKS], TRUTH, rules=ScoringRules(multi_group_penalty=True))
    assert clean["points"] == 16 and clean["extra_ask_groups"] == 0


@pytest.mark.parametrize(
    "ftype, got, want, equal",
    [
        ("string", "Sao Paulo", "São Paulo", True),
        ("string", "MUNCHEN", "München", True),
        ("string", "Leopoldstrasse", "Leopoldstraße", False),  # ß is a letter, not an accent
        ("string", "Muenchen", "München", False),
        ("list", ["Sao Tome"], ["São Tomé"], True),
        ("date", "14.03.1994", "14.03.1994", True),
        ("id", "DÉ89", "DE89", False),  # IDs stay exact
        ("phone", "+49 151 23456789", "+49 151 23456789", True),
    ],
)
def test_fold_accents_rule(ftype, got, want, equal):
    field = {"name": "x", "type": ftype}
    rules = ScoringRules(fold_accents=True)
    assert (normalize(field, got, rules) == normalize(field, want, rules)) is equal


def test_fold_accents_rule_in_a_form():
    values = with_values(city="Munchen", street="Leopoldstraße")
    assert score_static(FORM, CASE, final_text(values), ALL)["fields"]["city"]["verdict"] == "wrong"
    s = score_static(FORM, CASE, final_text(values), ALL, ScoringRules(fold_accents=True))
    assert s["fields"]["city"]["verdict"] == "correct" and s["fully_correct"]


@pytest.mark.parametrize(
    "got, equal",
    [
        ("+49 158 13606241", True),
        ("+4915813606241", True),
        ("+49-158-136 062 41", True),
        ("+49 (158) 13606241", True),
        ("0158 13606241", False),  # the country code is still the form's format
        ("0049 158 13606241", False),
        ("+49 158 13606242", False),
    ],
)
def test_phone_digits_only_rule(got, equal):
    field = {"name": "x", "type": "phone"}
    rules = ScoringRules(phone_digits_only=True)
    assert (normalize(field, got, rules) == normalize(field, "+49 15813606241", rules)) is equal
    assert (normalize(field, got) == normalize(field, "+49 15813606241")) is (got == "+49 15813606241")


def test_implied_yes_reads_required_if_true():
    assert resolve_implied_yes(FORM, {"previous_country"}) == {"previous_country", "moved_from_abroad"}
    assert resolve_implied_yes(FORM, {"previous_city"}) == {"previous_city"}  # in: [false] implies no yes
    bank = load_form("bank_account")
    assert resolve_implied_yes(bank, {"tax_id", "us_tin"}) == {"tax_id", "has_tax_id", "us_tin", "us_tax_liable"}
    fees = load_form("broadcast_fee")
    assert resolve_implied_yes(fees, {"iban"}) == {"iban"}  # an enum condition is not a yes/no


def test_implied_yes_rule_makes_the_yes_stated():
    stated = [n for n in ALL if n != "moved_from_abroad"]
    off = score_static(FORM, CASE, final_text(TRUTH), stated)
    assert off["fields"]["moved_from_abroad"]["verdict"] == "invented" and off["points"] == 13
    rules = ScoringRules(implied_yes=True)
    on = score_static(FORM, CASE, final_text(TRUTH), stated, rules)
    assert on["fields"]["moved_from_abroad"]["verdict"] == "correct" and on["fully_correct"]
    wrong = score_static(FORM, CASE, final_text(with_values(moved_from_abroad=False)), stated, rules)
    assert wrong["fields"]["moved_from_abroad"]["verdict"] == "wrong"
    unstated = [n for n in stated if n != "previous_country"]
    alone = score_static(FORM, CASE, final_text(TRUTH), unstated, rules)
    assert alone["fields"]["moved_from_abroad"]["verdict"] == "invented"
