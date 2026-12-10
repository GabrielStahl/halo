"""The general-ability check's scoring functions, frozen data and loop, with a fake assistant (no GPU, no API)."""

from collections import Counter

import pytest

from eval.general import (
    GENERAL_SYSTEM_PROMPT,
    IFEVAL_CHECKERS,
    TASKS,
    find_choice_letter,
    find_final_number,
    find_function_call,
    is_in_language,
    is_matching_call,
    load_items,
    run_items,
    score_item,
    summarize,
)

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "text, number",
    [
        ("She sells 9 eggs at $2 each, so the answer is 1,234.", 1234.0),
        ("16 - 3 - 4 = 9 eggs; 9 * 2 = 18.\nThe answer is 18.", 18.0),
        ("The answer is: **$18.50** (from 37 / 2).", 18.5),
        ("#### 72", 72.0),
        ("We get \\boxed{-5} after 3 steps.", -5.0),
        ("Total: 3 + 4 = 7 apples", 7.0),
        ("I cannot tell.", None),
        ("#### Day 3:\nShe has 12 eggs left.", 12.0),
        ("#### Day 3: 5 eggs\n#### 41", 41.0),
        ("Der Preis beträgt 1.450.000 Euro.", 1450000.0),
        ("The answer is 7 250 000.", 7250000.0),
        ("Sie zahlt 1.234,50 €.", 1234.5),
        ("The answer is 1.5.", 1.5),
        ("The answer is 1,2345.", None),
        ("It costs 5-7 dollars.", 7.0),
        ("The answer is 3 times 6 = 18.", 18.0),
        ("The answer is 18.\n\nNote: the answer is not 20.", 18.0),
        ("Step 1: 20 + 5 = 25.\n**The answer is $1,234.**", 1234.0),
    ],
)
def test_final_number(text, number):
    assert find_final_number(text) == number


@pytest.mark.parametrize(
    "text, letter",
    [
        ("The answer is (C)", "C"),
        ("C.", "C"),
        ("B", "B"),
        ("**D) 42**", "D"),
        ("Answer: A", "A"),
        ("Looking at the options, A is wrong. The correct answer is **B**.", "B"),
        ("The correct option is D, because ...", "D"),
        ("I am not sure.", None),
        ("B. The answer mentions option A as a trap.", "B"),
        ("B. (An older textbook answer: A is outdated.)", "B"),
        ("The answer is C. Option A is a distractor; answer A would be wrong.", "C"),
        ("Die richtige Antwort ist C.", "C"),
        ("Resposta: C", "C"),
        ("A resposta correta é D.", "D"),
        ("Answer: c", "C"),
        ("(b)", "B"),
        ("A cell wall is rigid, so the answer is D.", "D"),
        ("The answer is a mitochondrion.", None),
        ("Option A looks plausible.", None),
    ],
)
def test_choice_letter(text, letter):
    assert find_choice_letter(text) == letter


@pytest.mark.parametrize(
    "kind, params, good, bad",
    [
        (
            "word_limit",
            {"max_words": 5},
            "Plants turn light into sugar.",
            "Plants turn sunlight and water into sugar.",
        ),
        (
            "language",
            {"language": "pt"},
            "Beber água ajuda o seu corpo e você também fica com mais energia.",
            "Drinking water helps your body and you also have more energy.",
        ),
        (
            "language",
            {"language": "de"},
            "Die Menschen reisen gern, weil sie neue Orte sehen wollen und nicht immer zu Hause sind.",
            "People like to travel because they want to see new places and they do not stay at home.",
        ),
        ("json_output", {}, '```json\n{"title": "Dom Casmurro", "year": 1899}\n```', 'Here it is: {"title": "x"}'),
        ("json_output", {}, "[2, 3, 5, 7, 11]", "[2, 3, 5, 7, 11"),
        ("json_output", {}, '{"a": 1}', '"Sorry"'),
        ("json_output", {}, '{"a": 1}', "null"),
        ("json_output", {}, '{"a": 1}', "{}"),
        ("json_output", {}, "[0]", "[]"),
        ("json_output", {}, "[0]", "42"),
        ("json_output", {}, "[0]", "true"),
        ("bullet_count", {"count": 3}, "Reasons:\n- one\n- two\n* three", "- one\n- two\n**Note** three"),
        ("bullet_count", {"count": 2}, "- a\n- b", "- a\n- b\n- c"),
        (
            "forbidden_word",
            {"words": ["sun", "hot"]},
            "Long bright days and warm evenings.",
            "The sun-drenched beach.",
        ),
        ("forbidden_word", {"words": ["Hund"]}, "Ein Hundeleben ist treu.", "Der hund bellt."),
    ],
)
def test_ifeval_checkers(kind, params, good, bad):
    assert IFEVAL_CHECKERS[kind](good, params) is True
    assert IFEVAL_CHECKERS[kind](bad, params) is False


def test_undetected_language_counts_neither_way():
    item = {"id": "x", "type": "language", "lang": "pt", "prompt": "", "params": {"language": "de"}}
    assert is_in_language("Ja, gern.", item["params"]) is None
    rows = [
        {
            "task": "ifeval",
            "type": "language",
            "cross_language": True,
            "ending": "eos",
            **score_item("ifeval", item, reply),
        }
        for reply in ["Ja, gern.", "Die Menschen reisen gern, weil sie neue Orte sehen und nicht zu Hause sind."]
    ]
    assert [r["correct"] for r in rows] == [None, True]
    summary = summarize(rows)
    assert summary["ifeval_acc"] == summary["ifeval_language_acc"] == summary["ifeval_language_cross_acc"] == 1.0
    assert summary["ifeval_language_undetected"] == 1
    assert summary["ifeval_language_same_acc"] is None


def test_forbidden_inflections_listed():
    items = {i["id"]: i for i in load_items()["ifeval"]}
    bicycle = items["ifeval-forbidden_word-05"]["params"]
    assert not IFEVAL_CHECKERS["forbidden_word"]("Die Räder drehen sich.", bicycle)
    assert not IFEVAL_CHECKERS["forbidden_word"]("Man fährt damit zur Arbeit.", bicycle)
    assert IFEVAL_CHECKERS["forbidden_word"]("Ein Fahrrad hat Speichenräder.", bicycle)


def test_truncated_reply_scores_wrong():
    item = {"answer": "18"}
    assert score_item("gsm8k", item, "Total: 9 * 2 = 18. The answer is")["correct"]
    scored = score_item("gsm8k", item, "Total: 9 * 2 = 18. The answer is", truncated=True)
    assert scored == {"correct": False, "parsed": 18.0, "truncated": True}
    language = {"type": "language", "params": {"language": "en"}}
    reply = "People like to travel because they want to see new places and they do not stay at"
    assert score_item("ifeval", language, reply, truncated=True)["correct"] is True


EXPECTED = {"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2, "time": "19:30"}}


@pytest.mark.parametrize(
    "reply, correct",
    [
        ('{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2, "time": "19:30"}}', True),
        ('{"arguments": {"time": "19:30", "people": 2, "restaurant": "blue door"}, "name": "book_table"}', True),
        (
            '```json\n{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2.0, "time": "19:30"}}\n```',
            True,
        ),
        ('{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": "2", "time": "19:30"}}', False),
        ('{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 3, "time": "19:30"}}', False),
        ('{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2}}', False),
        (
            '{"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2, "time": "19:30", "x": 1}}',
            False,
        ),
        ('{"name": "search_flights", "arguments": {"restaurant": "Blue Door", "people": 2, "time": "19:30"}}', False),
        (
            'Sure! {"name": "book_table", "arguments": {"restaurant": "Blue Door", "people": 2, "time": "19:30"}}',
            False,
        ),
    ],
)
def test_function_call_match(reply, correct):
    assert is_matching_call(find_function_call(reply), EXPECTED) is correct


SIZES = {"gsm8k": 400, "mmlu": 400, "ifeval": 300, "function_call": 20}


def test_frozen_data():
    items = load_items()
    assert {t: len(v) for t, v in items.items()} == SIZES
    assert len({i["subject"] for i in items["mmlu"]}) == 57
    assert all(i["answer"] in "ABCD" and len(i["choices"]) == 4 for i in items["mmlu"])
    assert all(float(i["answer"]).is_integer() for i in items["gsm8k"])
    kinds = [i["type"] for i in items["ifeval"]]
    assert {k: kinds.count(k) for k in IFEVAL_CHECKERS} == {**dict.fromkeys(IFEVAL_CHECKERS, 50), "language": 100}
    cross = Counter(
        (i["params"]["language"], i["lang"])
        for i in items["ifeval"]
        if i["type"] == "language" and i["lang"] != i["params"]["language"]
    )
    by_target = Counter()
    for (target, _), count in cross.items():
        by_target[target] += count
    assert by_target == {"de": 25, "pt": 25, "en": 25}
    assert all(count >= 11 for count in cross.values()) and len(cross) == 6
    for item in items["function_call"]:
        tool = next(t for t in item["tools"] if t["name"] == item["expected"]["name"])
        assert set(item["expected"]["arguments"]) == set(tool["parameters"]["required"])
    for task in TASKS:
        assert len({i["id"] for i in items[task]}) == len(items[task])


def _perfect_reply(task, item):
    if task == "gsm8k":
        return f"Step by step... The answer is {item['answer']}."
    if task == "mmlu":
        return item["answer"]
    if task == "function_call":
        return str(item["expected"]).replace("'", '"')
    return {
        "word_limit": "Short.",
        "language": {
            "pt": "Você pode ter mais energia com isso, e é muito bom para a sua saúde também.",
            "en": "You should take it with you, and it is also good for the whole family.",
            "de": "Sie können das mit dem Rad machen, und es ist auch gut für die ganze Familie.",
        }[item["params"].get("language", "en")],
        "json_output": '{"ok": true}',
        "bullet_count": "\n".join("- x" for _ in range(item["params"].get("count", 0))),
        "forbidden_word": "Fine.",
    }[item["type"]]


class FakeAssistant:
    def __init__(self, items, truncated=(), special=()):
        self.by_prompt, self.calls, self.usage = {}, [], [0, 0]
        self.truncated, self.special = set(truncated), set(special)
        for task in TASKS:
            for item in items[task]:
                self.by_prompt[(task, item["id"])] = _perfect_reply(task, item)
        self.order = [(t, i["id"]) for t in TASKS for i in items[t]]

    def generate(self, conversations, temperature, top_p, seed):
        assert temperature == 0
        assert all(c[0] == {"role": "system", "content": GENERAL_SYSTEM_PROMPT} for c in conversations)
        keys = self.order[len(self.calls) : len(self.calls) + len(conversations)]
        self.calls.extend(keys)
        self.last_endings = [
            "length" if k in self.truncated else "special" if k in self.special else "eos" for k in keys
        ]
        return [self.by_prompt[k] for k in keys], {"dialogs": len(conversations)}


def test_loop_scores_perfect_replies():
    items = load_items()
    rows, timings = run_items(FakeAssistant(items), items, batch_size=64)
    assert len(timings) == -(-len(rows) // 64)
    summary = summarize(rows)
    assert summary["n"] == SIZES
    assert [summary[f"{t}_acc"] for t in TASKS] == [1.0] * 4
    assert all(summary[f"ifeval_{k}_acc"] == 1.0 for k in IFEVAL_CHECKERS)
    assert summary["ifeval_language_same_acc"] == summary["ifeval_language_cross_acc"] == 1.0
    assert summary["ifeval_language_undetected"] == 0
    assert [summary[f"{t}_truncated"] for t in TASKS] == [0.0] * 4
    assert summary["special_stop_turns"] == 0


def test_loop_counts_truncated_rows():
    items = load_items(limit=4)
    cut = {("gsm8k", items["gsm8k"][1]["id"]), ("mmlu", items["mmlu"][0]["id"])}
    rows, _ = run_items(FakeAssistant(items, truncated=cut), items, batch_size=3)
    assert {(r["task"], r["id"]) for r in rows if r["truncated"]} == cut
    assert all(not r["correct"] for r in rows if r["truncated"])
    summary = summarize(rows)
    assert summary["gsm8k_acc"] == summary["mmlu_acc"] == 0.75
    assert summary["gsm8k_truncated"] == summary["mmlu_truncated"] == 0.25
    assert summary["ifeval_truncated"] == 0.0


def test_loop_counts_special_stops_apart_from_truncation():
    items = load_items(limit=4)
    special = {("ifeval", items["ifeval"][0]["id"]), ("gsm8k", items["gsm8k"][2]["id"])}
    rows, _ = run_items(FakeAssistant(items, special=special), items, batch_size=5)
    assert {(r["task"], r["id"]) for r in rows if r["ending"] == "special"} == special
    assert not any(r["truncated"] for r in rows)
    assert summarize(rows)["special_stop_turns"] == 2


def test_wrong_answers_score_zero():
    items = load_items(limit=1)
    assert not score_item("gsm8k", items["gsm8k"][0], "The answer is 123456789.")["correct"]
    wrong = next(c for c in "ABCD" if c != items["mmlu"][0]["answer"])
    assert not score_item("mmlu", items["mmlu"][0], f"The answer is ({wrong})")["correct"]


@pytest.mark.parametrize(
    "reply, letter",
    [
        ("A. Paris - wrong\nB. Rome\nC. Berlin - correct.\nD. Madrid\n\nThe answer is C.", "C"),
        ("B) is tempting, but the answer is D.", "D"),
        ("C\n\nExplanation: answer A is wrong because it ignores friction.", "C"),
    ],
)
def test_an_explicit_answer_beats_a_leading_option(reply, letter):
    assert find_choice_letter(reply) == letter
