"""The SFT export: rows are rescored by replay, one copy per case is kept, and rows hold only `{role, content}`
messages and always carry the AI-generated marking."""

import pytest

from eval.forms import load_form
from gen import export_sft, general_rows
from gen.export_sft import build_form_row, build_general_row, build_general_rows, rescore, sample_old, select_general
from gen.profiles import build_split
from gen.prompt import TODAY, build_system_prompt

pytestmark = pytest.mark.cpu

ROW = {
    "case_id": "train-bank_account-3",
    "messages": [{"role": "system", "content": "s", "extra": 1}, {"role": "user", "content": "u"}],
    "form_type": "bank_account",
    "user_lang": "pt",
    "persona": "terse",
    "opening_level": "none",
}


def test_form_row_messages_keep_only_role_and_content_under_the_current_prompt():
    assert build_form_row(ROW)["messages"] == [
        {"role": "system", "content": build_system_prompt("bank_account")},
        {"role": "user", "content": "u"},
    ]


def test_a_stored_row_exports_with_todays_date_line():
    system = build_form_row(ROW)["messages"][0]["content"]
    assert f"Heute ist der {TODAY:%d.%m.%Y}." in system


def test_a_row_opening_on_no_system_prompt_is_refused():
    with pytest.raises(ValueError, match="not the system prompt"):
        build_form_row({**ROW, "messages": ROW["messages"][1:]})


def test_form_row_without_provenance_is_marked_ai_generated():
    marking = build_form_row(ROW)["generated_by"]
    assert marking["ai_generated"] is True
    assert marking["assistant_turns"].startswith("deepseek-ai/")


def test_general_row_keeps_its_provenance_and_has_the_form_row_columns():
    marking = general_rows.build_aya_provenance({"annotation_type": "re-annotations"}, None)
    general = build_general_row({"case_id": "aya-de-1", "messages": [], "lang": "de", "generated_by": marking})
    assert general["generated_by"] == marking and general["user_lang"] == "de"
    assert sorted(general) == sorted(build_form_row(ROW))


def _general(lang, count):
    return [{"case_id": f"{lang}-{i}", "lang": lang} for i in range(count)]


def test_general_rows_are_mixed_by_language_share():
    rows = _general("en", 10) + _general("de", 5) + _general("pt", 5)
    chosen = select_general(rows, 8)
    assert [r["case_id"] for r in chosen] == ["de-0", "de-1", "pt-0", "pt-1", "en-0", "en-1", "en-2", "en-3"]
    with pytest.raises(ValueError, match="3 de rows; the mix needs 4"):
        select_general(_general("en", 20) + _general("de", 3) + _general("pt", 5), 14)


def _rows(lang, count, prefix):
    return [
        {"case_id": f"{prefix}-{lang}-{i}", "lang": lang, "messages": [], "generated_by": {}} for i in range(count)
    ]


def test_skill_rows_are_all_added_beyond_the_general_quota():
    general = _rows("en", 10, "g") + _rows("de", 5, "g") + _rows("pt", 5, "g")
    skills = _rows("en", 6, "s") + _rows("de", 2, "s") + _rows("pt", 2, "s")
    without = build_general_rows(general, 8)
    mixed = build_general_rows(general, 8, skills)
    assert mixed[: len(without)] == without
    assert [r["case_id"] for r in mixed[len(without) :]] == [r["case_id"] for r in skills]
    assert [r["case_id"] for r in without] == [r["case_id"] for r in select_general(general, 8)]


@pytest.fixture(scope="module")
def train_cases():
    return build_split("train", 3)


def test_rescore_rebuilds_the_logs_instead_of_reading_the_saved_ones(train_cases):
    case = train_cases[0]
    form = load_form(case["form_type"])
    name = case["truth"]["family_name"]
    row = {
        "case_id": case["case_id"],
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": f"Hi, my family name is {name}."},
            {"role": "assistant", "content": "```json\n{}\n```"},
        ],
        "citizen_labels": ["GAVE: family_name"],
        "stated": [sorted(case["applicable"])],
        "asked": [["sex"]],
        "turn_langs": ["de"],
    }
    judged = rescore(row, case, form)
    assert judged["stated"] == [["family_name"]] and judged["asked"] == [[]]
    assert not judged["kept"]


def test_select_kept_keeps_the_latest_copy_that_passes(train_cases, monkeypatch):
    monkeypatch.setattr(
        export_sft,
        "rescore",
        lambda row, case, form: {**row, "kept": row["passes"], "rejections": [] if row["passes"] else ["x: y"]},
    )
    first, second = train_cases[0]["case_id"], train_cases[1]["case_id"]
    rows = [
        {"case_id": first, "copy": 1, "passes": True},
        {"case_id": first, "copy": 2, "passes": True},
        {"case_id": first, "copy": 3, "passes": False},
        {"case_id": second, "copy": 1, "passes": False},
        {"case_id": second, "error": "timeout"},
    ]
    kept, total, rejections = export_sft.select_kept(rows)
    assert [(row["case_id"], row["copy"]) for row, _ in kept] == [(first, 2)]
    assert total == 2 and rejections == {"x": 2}


def _pairs(ids):
    return [({"case_id": i}, {"case_id": i}) for i in ids]


def test_sample_old_keeps_every_new_row_and_n_old_rows():
    new, old = _pairs(["n1", "n2"]), _pairs([f"o{i}" for i in range(10)])
    out = sample_old(old, new, 3)
    ids = [row["case_id"] for row, _ in out]
    assert ids[:2] == ["n1", "n2"]
    assert len(ids) == 5 and set(ids[2:]) < {f"o{i}" for i in range(10)}
    assert sample_old(old, new, 3) == out  # seeded


def test_sample_old_drops_old_copies_of_new_cases_and_keeps_all_when_short():
    out = sample_old(_pairs(["n1", "o1"]), _pairs(["n1"]), 5)
    assert [row["case_id"] for row, _ in out] == ["n1", "o1"]


def test_sample_old_refuses_a_negative_count():
    with pytest.raises(ValueError, match="at least 0"):
        sample_old([], [], -1)
