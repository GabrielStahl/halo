"""The sealed GSM8K confirmation set: its hash is pinned, it holds none of the check's GSM8K items, the screen drops
near and exact copies of training messages, family `confirm` asks and reads it as the check asks GSM8K, and family
`ability` is unchanged."""

import hashlib
import json
import shutil

import pytest

import eval.general as general
from eval.general import (
    CONFIRM_TASK,
    FAMILIES,
    GENERAL_SYSTEM_PROMPT,
    TASKS,
    build_conversation,
    item_sha256,
    load_items,
    run_items,
    score_item,
    seal_sha256,
)
from eval.intervals import build_general_pairs
from gen.gsm8k_confirm import SEAL, build_confirmation, training_texts

pytestmark = pytest.mark.cpu

CONFIRM_SHA256 = "cb3640f44206e16aa1aaf5a371dc90fa899b33df4becbf53ed5e32975f317032"
CONFIRM_ITEMS = 918
# sha256 of the JSON list of [task, id, conversation] that family `ability` asks, in its order, before family
# `confirm` was added.
ABILITY_CONVERSATIONS_SHA256 = "53aaf79e70cd448a0fe6ed4d87ada3c7294cd22fcf68a3a3026bf64c63e75c5f"
NATALIA = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
    "did Natalia sell altogether in April and May?"
)
WENG = (
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"
)
BETTY = (
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her "
    "parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much "
    "more money does Betty need to buy the wallet?"
)
JAMES = "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?"


def _source_row(index, question, answer):
    return {"index": index, "question": question, "answer": f"Some steps.\n#### {answer}"}


def test_the_sealed_list_is_pinned():
    items = load_items(tasks=(CONFIRM_TASK,))[CONFIRM_TASK]
    assert len(items) == CONFIRM_ITEMS
    assert seal_sha256(items) == general.SEALED_SHA256[CONFIRM_TASK] == CONFIRM_SHA256
    seal = json.loads(SEAL.read_text(encoding="utf-8"))
    assert seal["sha256"] == CONFIRM_SHA256
    assert seal["items"] == [{"id": i["id"], "sha256": item_sha256(i)} for i in items]
    assert [i["index"] for i in items] == sorted(i["index"] for i in items)
    assert all(float(i["answer"]).is_integer() for i in items)


def test_no_confirmation_item_is_a_check_item():
    confirm = load_items(tasks=(CONFIRM_TASK,))[CONFIRM_TASK]
    check = load_items(tasks=("gsm8k",))["gsm8k"]
    assert len(check) == 400
    assert not {i["index"] for i in confirm} & {i["index"] for i in check}
    assert not {i["id"] for i in confirm} & {i["id"] for i in check}
    assert not {i["question"] for i in confirm} & {i["question"] for i in check}
    dropped = {int(d["id"].removeprefix("gsm8k-")) for d in json.loads(SEAL.read_text(encoding="utf-8"))["dropped"]}
    assert {i["index"] for i in confirm} == set(range(1319)) - {i["index"] for i in check} - dropped


def test_a_changed_item_breaks_the_seal(tmp_path, monkeypatch):
    shutil.copy(general.DATA_DIR / f"{CONFIRM_TASK}.jsonl", tmp_path)
    path = tmp_path / f"{CONFIRM_TASK}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[-1])
    lines[-1] = json.dumps({**first, "answer": str(int(first["answer"]) + 1)}, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(general, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="not the sealed"):
        load_items(limit=5, tasks=(CONFIRM_TASK,))
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the sealed"):
        load_items(tasks=(CONFIRM_TASK,))


def test_the_screen_drops_near_and_exact_copies_and_the_check_items():
    source = [
        _source_row(0, NATALIA, 72),
        _source_row(1, WENG, 10),
        _source_row(2, BETTY, 5),
        _source_row(3, JAMES, 624),
    ]
    check = [{"id": "gsm8k-3", "index": 3, "question": JAMES, "answer": "624"}]
    texts = {
        # An exact copy behind the check's instruction, refolded.
        f"Solve the following problem step by step.\n\n{WENG.upper().replace(' ', '   ')}": "skills.jsonl:gsm8k-a",
        # A near copy: reworded, not a substring.
        "Natalia sold clips to 48 friends in April, then half as many clips in May. How many clips did she sell in "
        "April and May altogether?": "general.jsonl:ultrachat-b",
        "Paris is the capital of France.": "general.jsonl:aya-c",
    }
    items, drops = build_confirmation(source, check, texts)
    assert [i["id"] for i in items] == ["gsm8k-2"]
    assert items[0] == {"id": "gsm8k-2", "index": 2, "question": BETTY, "answer": "5"}
    assert drops == {"gsm8k-0": ("near", "general.jsonl:ultrachat-b"), "gsm8k-1": ("exact", "skills.jsonl:gsm8k-a")}


def test_the_screen_refuses_a_dump_that_is_not_the_checks_source():
    source = [_source_row(0, NATALIA, 72), _source_row(1, WENG, 10)]
    check = [{"id": "gsm8k-1", "index": 1, "question": WENG, "answer": "11"}]
    with pytest.raises(ValueError, match="differs"):
        build_confirmation(source, check, {})


def test_training_texts_read_every_general_row_and_no_form_row(tmp_path):
    skills = tmp_path / "skills.jsonl"
    skills.write_text(
        json.dumps({"case_id": "gsm8k-train-1", "messages": [{"role": "user", "content": WENG}]}) + "\n",
        encoding="utf-8",
    )
    export = tmp_path / "sft.jsonl"
    rows = [
        {"case_id": "train-bank-1", "form_type": "bank_account", "messages": [{"role": "user", "content": BETTY}]},
        {"case_id": "aya-de-2", "form_type": "general", "messages": [{"role": "assistant", "content": NATALIA}]},
        {"case_id": "gsm8k-train-1", "form_type": "general", "messages": [{"role": "user", "content": WENG}]},
    ]
    export.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert training_texts([skills, export]) == {
        WENG: "skills.jsonl:gsm8k-train-1",
        NATALIA: "sft.jsonl:aya-de-2",
    }


def test_family_ability_is_unchanged():
    family = FAMILIES["ability"]
    assert family.tasks == TASKS == ("gsm8k", "mmlu", "ifeval", "function_call")
    assert (family.system_prompt, family.suffix) == (GENERAL_SYSTEM_PROMPT, "")
    items = load_items(None, family.tasks)
    flat = [
        [task, item["id"], build_conversation(task, item)] for task, task_items in items.items() for item in task_items
    ]
    digest = hashlib.sha256(json.dumps(flat, ensure_ascii=False).encode()).hexdigest()
    assert digest == ABILITY_CONVERSATIONS_SHA256


def test_family_confirm_asks_and_reads_as_the_check_asks_gsm8k():
    family = FAMILIES["confirm"]
    assert family.tasks == (CONFIRM_TASK,) and family.system_prompt == GENERAL_SYSTEM_PROMPT
    item = load_items(limit=1, tasks=(CONFIRM_TASK,))[CONFIRM_TASK][0]
    assert build_conversation(CONFIRM_TASK, item) == build_conversation("gsm8k", item)
    for reply in (f"So it is {item['answer']}.\nThe answer is {item['answer']}.", "The answer is 123456789."):
        assert score_item(CONFIRM_TASK, item, reply) == score_item("gsm8k", item, reply)
    assert score_item(CONFIRM_TASK, item, f"The answer is {item['answer']}.")["correct"]


class _FakeAssistant:
    def __init__(self, replies, endings):
        self.replies, self.endings, self.usage = list(replies), list(endings), [0, 0]

    def generate(self, conversations, temperature, top_p, seed):
        assert temperature == 0
        batch, self.replies = self.replies[: len(conversations)], self.replies[len(conversations) :]
        self.last_endings, self.endings = self.endings[: len(conversations)], self.endings[len(conversations) :]
        return batch, {"dialogs": len(conversations)}


def _confirm_result(path, wrong):
    """An `eval.general` result file of family `confirm` on the first four items, wrong on the positions `wrong`."""
    items = load_items(limit=4, tasks=(CONFIRM_TASK,))
    replies = [f"The answer is {int(i['answer']) + (k in wrong)}." for k, i in enumerate(items[CONFIRM_TASK])]
    rows, _ = run_items(_FakeAssistant(replies, ["eos", "eos", "length", "special"]), items, batch_size=3)
    path.write_text(json.dumps({"summary": FAMILIES["confirm"].summarize(rows), "rows": rows}), encoding="utf-8")
    return path


def test_family_confirm_summarizes_and_pairs_in_intervals(tmp_path):
    base = _confirm_result(tmp_path / "base.json", wrong=set())
    candidate = _confirm_result(tmp_path / "candidate.json", wrong={0, 1})
    summary = json.loads(base.read_text(encoding="utf-8"))["summary"]
    assert summary == {
        "gsm8k_confirm_acc": 0.75,
        "n": {CONFIRM_TASK: 4},
        "gsm8k_confirm_truncated": 0.25,
        "special_stop_turns": 1,
    }
    doc = build_general_pairs(base, candidate, resamples=200)
    [task] = doc["tasks"]
    assert (task["task"], task["items"], task["a"], task["b"], task["diff"]) == (CONFIRM_TASK, 4, 0.75, 0.25, 0.5)
