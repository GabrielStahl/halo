"""General-chat rows: Aya rows are short, in their own language, never overlap a general-check item, and an added
length or format instruction is one the answer already meets."""

import re

import pytest

from eval.general import is_within_word_limit
from gen import general_rows
from gen.dedup import shingles
from gen.general_rows import build_aya_rows, build_limit, check_texts, overlapping_indices

pytestmark = pytest.mark.cpu


def _record(i, inputs, targets, language="German", annotation="original-annotations"):
    return i, {"inputs": inputs, "targets": targets, "language": language, "annotation_type": annotation}


def _grams(text, n=3):
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@pytest.mark.parametrize(
    "answer, limit",
    [
        ("Das London Eye ist 135 Meter hoch.", "Ein Satz genügt."),
        ("1953", None),
        ("Erst Mehl. Dann Milch und Eier. " * 3, "Bitte nicht mehr als 30 Wörter."),
        ("Wort. " * 81, None),
    ],
)
def test_a_limit_is_one_the_answer_meets(answer, limit):
    assert build_limit(answer, "de") == limit
    if limit and "Wörter" in limit:
        assert is_within_word_limit(answer, {"max_words": int(limit.split()[4])})


def test_no_instruction_shares_three_words_with_a_check_item():
    checks = set().union(*map(_grams, check_texts()))
    for text in [*general_rows.WORD_LIMIT.values(), *general_rows.ONE_SENTENCE.values()]:
        assert not _grams(text.format(n=30)) & checks, text


def test_a_near_copy_of_a_check_item_overlaps_and_an_unrelated_row_does_not():
    checks = [shingles(t) for t in check_texts()]
    assert overlapping_indices("Erkläre, warum der Himmel blau ist.", checks)
    assert overlapping_indices("Descreva a cidade de Lisboa.", checks)
    assert not overlapping_indices("Kannst Du mir ein schnelles Grundrezept für Pfannkuchen empfehlen?", checks)
    assert not overlapping_indices("O que é um alce?", checks)  # shares "o que é um" with an item, by chance


def test_aya_rows_keep_their_language_short_answers_and_no_check_overlap(monkeypatch):
    monkeypatch.setattr(general_rows, "LIMIT_SHARE", 1.0)
    records = [
        _record(0, "Wie hoch ist das London Eye?", "Das London Eye ist 135 Meter hoch."),
        _record(1, "Erkläre, warum der Himmel blau ist.", "Wegen der Rayleigh-Streuung."),
        _record(2, "Erzähl mir alles über Rom.", "Rom " * 200),
        _record(3, "Qual é a capital do Brasil?", "Brasília.", language="Portuguese"),
        _record(4, "Was ist ein Pfannkuchen?", "Ein flacher Teig aus Mehl, Milch und Eiern, in der Pfanne gebacken."),
    ]
    rows = build_aya_rows(records, "de", 2)
    assert sorted(r["case_id"] for r in rows) == ["aya-de-0", "aya-de-4"]
    for row in rows:
        assert row["lang"] == "de" and row["messages"][1]["content"].endswith(row["limit"])
    with pytest.raises(ValueError, match="2 usable German rows; 3 requested"):
        build_aya_rows(records, "de", 3)


def test_the_overlap_check_reads_the_user_turn_with_its_instruction(monkeypatch):
    monkeypatch.setattr(general_rows, "LIMIT_SHARE", 1.0)
    monkeypatch.setitem(general_rows.WORD_LIMIT, "de", "Erkläre in höchstens {n} Wörtern, warum der Himmel blau ist.")
    record = _record(0, "Was ist Regen?", "Regen ist Wasser. Es fällt aus Wolken. Das ist alles.")
    with pytest.raises(ValueError, match="0 usable German rows"):
        build_aya_rows([record], "de", 1)


@pytest.mark.parametrize(
    "annotation, limited, ai_generated",
    [("original-annotations", False, False), ("re-annotations", False, True), ("original-annotations", True, True)],
)
def test_aya_provenance_marks_model_drafts_and_our_instructions(annotation, limited, ai_generated):
    _, record = _record(0, "Was ist Regen?", "Wasser.", annotation=annotation)
    marking = general_rows.build_aya_provenance(record, "Ein Satz genügt." if limited else None)
    assert marking["ai_generated"] is ai_generated
    assert ("template" in marking["user_turns"]) is limited
    assert ("edit" in marking["assistant_turns"]) is (annotation == "re-annotations")
