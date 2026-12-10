"""Skill rows: GSM8K train solutions read back as their gold number, problems that copy a check item are screened
out, teacher replies pass only when the general check's own checkers would pass them, and no instruction template
shares three words with a check item."""

import json
import re

import pytest

from eval.general import GENERAL_SYSTEM_PROMPT, build_user_message, load_items
from eval.run import BASE_MODEL
from gen import general_skills
from gen.general_rows import check_texts
from gen.general_skills import (
    CROSS_TEMPLATES,
    LIMIT_TEMPLATES,
    MATH_INSTRUCTIONS,
    build_math_row,
    fill_pools,
    plan_tasks,
    pool_needs,
    screen_math,
    task_groups,
    used_aya_indices,
    verify_reply,
)
from sim.behaviour import LANGUAGE_NAMES

pytestmark = pytest.mark.cpu


def _grams(text, n=3):
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _problem(index, question, answer):
    return {"index": index, "question": question, "answer": answer}


def test_no_template_shares_three_words_with_a_check_item():
    checks = set().union(*map(_grams, check_texts()))
    texts = [t for t in MATH_INSTRUCTIONS if t]
    texts += [t.format(n=n) for kind in LIMIT_TEMPLATES.values() for ts in kind.values() for t in ts for n in (3, 30)]
    for lang, templates in CROSS_TEMPLATES.items():
        texts += [t.format(language=name) for t in templates for name in LANGUAGE_NAMES[lang].values()]
    for text in texts:
        assert not _grams(text) & checks, text


def test_a_math_row_keeps_the_gold_solution_without_calculator_notes():
    problem = _problem(7, "Ana has 3 bags of 4 apples. How many apples?", "3 bags x 4 = <<3*4=12>>12 apples.\n#### 12")
    row = build_math_row(problem, None)
    assert row["messages"][1]["content"] == problem["question"]
    assert row["messages"][2]["content"] == "3 bags x 4 = 12 apples.\nThe answer is 12."
    assert row["gold"] == "12" and row["case_id"] == "gsm8k-train-7" and not row["generated_by"]["ai_generated"]
    instructed = build_math_row(problem, MATH_INSTRUCTIONS[1])
    assert instructed["messages"][1]["content"].startswith(MATH_INSTRUCTIONS[1])
    assert instructed["generated_by"]["ai_generated"]


def test_a_math_row_is_refused_when_too_long_or_not_a_number():
    assert build_math_row(_problem(0, "Q?", "step " * 200 + "\n#### 5"), None) is None
    assert build_math_row(_problem(0, "Q?", "It is five.\n#### five"), None) is None
    grouped = _problem(0, "Q?", "1,000 + 250 = <<1000+250=1250>>1,250\n#### 1,250")
    assert build_math_row(grouped, None)["gold"] == "1250"


def test_a_copied_or_reworded_check_problem_is_screened_out():
    item = load_items(tasks=("gsm8k",))["gsm8k"][0]["question"]
    rows = [
        _problem(0, item, "#### 1"),
        _problem(1, "  " + item.upper() + " ", "#### 1"),
        _problem(2, item.replace("week", "month"), "#### 1"),
        _problem(3, "A train leaves Lisbon at 9 and reaches Porto three hours later; when does it arrive?", "#### 12"),
    ]
    excluded, exact = screen_math(rows)
    assert exact == {0, 1}
    assert excluded == {0, 1, 2}


def test_a_distilled_row_is_kept_only_on_a_clean_stop_with_the_gold_number():
    problems = [_problem(i, f"Ana has {i} bags of 4 apples. How many apples?", f"...\n#### {4 * i}") for i in (1, 2)]
    problems.append(_problem(3, "Ben earns 1,000 a month. How much in two months?", "...\n#### 2,000"))
    good = "Each bag holds 4 apples, so 1 bag holds **4** apples.\n\nThe answer is 4."
    answers = [
        (good, "eos"),
        ("2 bags of 4 apples make 8 apples. The answer is 9.", "eos"),
        ("Two months: 1,000 + 1,000 = 2,000.\nThe answer is 2,000.", "eos"),
    ]
    rows, failures = general_skills.select_distilled(problems, answers, "rev")
    assert [r["case_id"] for r in rows] == ["gsm8k-train-1-self", "gsm8k-train-3-self"] and failures == {
        "wrong answer": 1
    }
    system, user, assistant = rows[0]["messages"]
    assert system == {"role": "system", "content": GENERAL_SYSTEM_PROMPT}
    assert user == {"role": "user", "content": build_user_message("gsm8k", problems[0])}
    assert assistant == {"role": "assistant", "content": good}
    assert rows[1]["gold"] == "2000" and rows[0]["skill"] == "arithmetic"
    provenance = rows[0]["generated_by"]
    assert provenance["ai_generated"] and f"{BASE_MODEL}@rev" in provenance["assistant_turns"]
    for ending in ("special", "length"):
        rows, failures = general_skills.select_distilled(problems[:1], [(good, ending)], "rev")
        assert rows == [] and failures == {ending: 1}


def test_a_distilled_row_that_copies_a_check_item_is_dropped():
    item = load_items(tasks=("gsm8k",))["gsm8k"][0]
    rows, _ = general_skills.select_distilled(
        [_problem(1, "Ana has 3 bags of 4 apples. How many apples?", "#### 12")] * 2,
        [("3 x 4 = 12.\nThe answer is 12.", "eos"), (f"{item['question']}\nThe answer is 12.", "eos")],
        "rev",
    )
    kept, dropped = general_skills.drop_check_overlaps([{**rows[0], "case_id": "a"}, {**rows[1], "case_id": "b"}])
    assert [r["case_id"] for r in kept] == ["a"] and dropped == ["b"]


def test_math_order_skips_screened_problems_and_merge_replaces_only_arithmetic():
    rows = [_problem(i, f"Q {i}?", "#### 1") for i in range(20)]
    order = general_skills.math_order(rows, {3, 7})
    assert sorted(order) == [k for k in range(20) if k not in (3, 7)]
    assert order == general_skills.math_order(rows, {3, 7}), "the order is fixed"
    skills = [{"case_id": "m", "skill": "arithmetic"}, {"case_id": "w", "skill": "word_limit"}]
    skills.append({"case_id": "c", "skill": "cross"})
    merged = general_skills.merge_math(skills, [{"case_id": "s", "skill": "arithmetic"}])
    assert [r["case_id"] for r in merged] == ["w", "c", "s"]


WORD_20 = {"kind": "word_limit", "lang": "en", "param": 20}
BULLETS_DE = {"kind": "bullets", "lang": "de", "param": 2}
CROSS_DE_PT = {"kind": "cross", "lang": "de", "target": "pt", "param": None}


@pytest.mark.parametrize(
    "task, reply, reason",
    [
        (WORD_20, "A passport proves who you are when you travel abroad.", None),
        ({**WORD_20, "param": 5}, "A passport proves who you are when you travel.", "word limit"),
        (WORD_20, "Identity.", "word limit"),
        ({**WORD_20, "param": 30}, "Ein Reisepass zeigt, wer man ist, wenn man reist.", "language"),
        (BULLETS_DE, "- Die Heizung im Winter etwas niedriger stellen\n- Das Licht ausschalten, wenn man geht", None),
        (BULLETS_DE, "Hier sind Tipps:\n- Weniger heizen\n- Licht aus", "bullet count"),
        ({**BULLETS_DE, "param": 3}, "- Weniger heizen im Winter\n- Licht ausschalten", "bullet count"),
        (
            CROSS_DE_PT,
            "O chá é uma bebida muito antiga. Ele é feito com folhas secas. Muitas pessoas bebem chá todos os dias.",
            None,
        ),
        (
            CROSS_DE_PT,
            "Tee ist ein sehr altes Getränk. Er wird aus getrockneten Blättern gemacht. Viele trinken ihn täglich.",
            "language",
        ),
    ],
)
def test_a_teacher_reply_passes_only_what_the_check_would_pass(task, reply, reason):
    assert verify_reply(task, reply, truncated=False) == reason
    assert verify_reply(task, reply, truncated=True) == "truncated"


def _pools(n):
    langs = {"en": "English", "de": "German", "pt": "Portuguese"}
    return {
        lang: [{"index": k * 1000 + i, "inputs": f"Q {lang} {i}?", "language": name} for i in range(n)]
        for k, (lang, name) in enumerate(langs.items())
    }


def test_tasks_spread_over_languages_and_pairs_and_never_reuse_a_question():
    wanted = task_groups(30, 30)
    assert sum(wanted.values()) == 60
    assert wanted[("word_limit", "de", "de")] == 7 and wanted[("bullets", "de", "de")] == 3
    assert {(s, t) for kind, s, t in wanted if kind == "cross"} == {
        (s, t) for s in ("en", "de", "pt") for t in ("en", "de", "pt") if s != t
    }
    assert pool_needs(wanted) == {"en": 32, "de": 32, "pt": 32}  # 7 + 3 limited, 5 + 5 cross: 11 + 5 + 8 + 8 asked
    tasks = plan_tasks(_pools(40), wanted)
    assert len(tasks) == 96 and len({t["record"]["index"] for t in tasks}) == len(tasks)
    for task in tasks:
        assert task["record"]["inputs"] in task["user"]
        if task["kind"] == "cross":
            assert LANGUAGE_NAMES[task["lang"]][task["target"]] in task["user"] and task["target"] != task["lang"]
        else:
            assert str(task["param"]) in task["user"] and task["target"] == task["lang"]
    with pytest.raises(ValueError, match="usable"):
        plan_tasks(_pools(5), wanted)


class _Translator:
    """Answers every translation request with a German question, or with an English one for "Q en 31?"."""

    def chat(self, messages, temperature, top_p, seed):
        text = messages[-1]["content"].rsplit("\n", 1)[1]
        return "What is this?" if text == "Q en 31?" else f"Was ist mit der Frage {text[2:-1]} gemeint?"


def test_a_short_pool_is_topped_up_with_translated_english_questions_from_the_far_end():
    pools = _pools(40)
    pools["de"] = pools["de"][:20]
    added = fill_pools(pools, {"en": 26, "de": 26, "pt": 26}, _Translator())
    assert added == {"de": 6}
    assert len(pools["de"]) == 26 and len(pools["en"]) == 40 - 9  # 6 short, over-asked to 9
    translated = pools["de"][20:]
    assert all(r["translated_from"] == "en" and r["language"] == "German" for r in translated)
    assert [r["index"] for r in translated] == [32, 33, 34, 35, 36, 37]  # "Q en 31?" stayed English: dropped
    with pytest.raises(ValueError, match="too few"):
        fill_pools(_pools(40), {"en": 40, "de": 45, "pt": 26}, _Translator())


def test_aya_rows_already_trained_on_are_found_by_case_id(tmp_path):
    path = tmp_path / "general.jsonl"
    path.write_text("\n".join(json.dumps({"case_id": c}) for c in ("aya-de-12", "ultrachat-x", "aya-pt-7")) + "\n")
    assert used_aya_indices([path]) == {12, 7}


def test_the_teacher_rows_keep_the_first_passing_replies_per_group():
    record = {"index": 1, "inputs": "What is a passport?", "annotation_type": "original-annotations"}
    task = {**WORD_20, "target": "en", "record": record, "user": "What is a passport? Limit yourself to 20 words."}
    good = ("A passport proves who you are when you travel abroad.", False)
    answers = [("No.", False), good, good]
    rows, failures = general_skills.select_verified([task] * 3, answers, {("word_limit", "en", "en"): 1})
    assert len(rows) == 1 and failures == {"word_limit: word limit": 1}
    assert rows[0]["messages"][2]["content"] == good[0] and rows[0]["generated_by"]["ai_generated"]
