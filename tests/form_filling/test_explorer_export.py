"""The results-explorer export on small fake result files: score table, sample selection and sample schema."""

import json
from pathlib import Path

import pytest

from eval.explorer_export import HELD_OUT_SPLITS, METRICS, Run, build_explorer, select_paired_samples, select_samples
from eval.forms import load_form
from eval.run import resolve_form_slice
from gen.prompt import PROMPTS
from sim.scripted_assistant import run_scripted_dialog

pytestmark = pytest.mark.cpu

DATA = Path(__file__).resolve().parents[2] / "eval/data"
DEV = [json.loads(line) for line in (DATA / "dev.jsonl").open()]
CASES = DEV[:9]
BROKEN = {c["case_id"] for c in CASES[1::2]}
SAMPLE_KEYS = {
    "id",
    "model",
    "citizen",
    "slice",
    "seed",
    "case_id",
    "user_lang",
    "form_type",
    "form_title",
    "persona",
    "opening_level",
    "flags",
    "turns",
    "fields",
}
FLAG_KEYS = {
    "clean",
    "fully_correct",
    "json_valid",
    "parsed",
    "reasks",
    "not_applicable_asks",
    "multi_group_turns",
    "wrong_language_turns",
    "undetected_turns",
    "invented_fields",
    "turns",
    "points",
}


def _record(case):
    """The scripted assistant's dialog; a case in `BROKEN` ends on a turn with no form."""
    form = load_form(case["form_type"])
    dialog = run_scripted_dialog(case, form=form)
    dialog.messages[0]["content"] = PROMPTS["standard"](form)
    if case["case_id"] in BROKEN:
        dialog.messages[-1]["content"] = "Danke, das war alles."
    return dialog.record(models={"assistant": "fake", "citizen": "scripted"})


def _write(folder, seed, split="dev", task="dialog", limit=None, name=None, cases=CASES):
    folder.mkdir(exist_ok=True)
    result = {
        "model": "/ckpt/fake-model",
        "split": split,
        "task": task,
        "cases": {"limit": limit},
        "sampling": {"seed": seed},
        "rows": [{"record": _record(c)} for c in cases],
    }
    path = folder / (name or f"fake_{split}_{task}_seed{seed}.json")
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("results")
    for seed in (1, 2):
        _write(folder, seed)
    _write(folder, 1, task="static")
    _write(folder, 3, limit=5)
    return folder


def test_score_table(results):
    explorer = build_explorer([results], {"fake-model": "Fake"})
    assert explorer["models"] == [{"id": "fake-model", "label": "Fake"}]
    assert explorer["citizens"] == ["scripted"] and explorer["slices"] == ["dev"]
    assert [s["seed"] for s in explorer["sources"]] == [1, 2]
    (entry,) = explorer["scores"]
    assert entry["seeds"] == [1, 2] and entry["seed_count"] == 2 and entry["dialogs"] == 2 * len(CASES)
    assert set(entry["metrics"]) == set(METRICS)
    assert entry["metrics"]["fully_correct_rate"]["mean"] == pytest.approx(1 - len(BROKEN) / len(CASES))
    assert entry["metrics"]["fully_correct_rate"]["min"] == entry["metrics"]["fully_correct_rate"]["max"]


def _item(run, case_id, lang, clean):
    return {"run": run, "case": {"case_id": case_id, "user_lang": lang}, "score": {"clean": clean}}


def test_samples_are_mixed_in_a_skewed_pool():
    easy, hard = (Run("f.json", "m", citizen, "dev", 1, []) for citizen in ("scripted", "scripted_hard"))
    rare = [
        _item(easy, "en", "en", True),
        _item(easy, "pt", "pt", True),
        _item(easy, "de-fail", "de", False),
        _item(hard, "de-hard", "de", True),
    ]
    pool = [_item(easy, f"de-{i}", "de", True) for i in range(40)] + rare
    picked = select_samples(pool, 5)
    assert {i["case"]["user_lang"] for i in picked} == {"de", "en", "pt"}
    assert any(i["run"] is hard for i in picked)


def test_samples_never_look_at_the_outcome():
    run = Run("f.json", "m", "scripted", "dev", 1, [])
    pool = [_item(run, f"c{i}", ["de", "en", "pt"][i % 3], i % 4 == 0) for i in range(30)]
    passing = [{**i, "score": {"clean": True}} for i in pool]
    ids = [i["case"]["case_id"] for i in select_samples(pool, 10)]
    assert ids == [i["case"]["case_id"] for i in select_samples(passing, 10)]


def _paired_pool(clean_of):
    """Three models on 24 test cases; model `c` lacks the last four, so only 20 keys are shared."""
    forms = ["bank_account", "child_benefit", "health_insurance", "broadcast_fee"]
    pool = []
    for model in ("a", "b", "c"):
        run = Run(f"{model}.json", model, "scripted", "test", 1, [])
        for i in range(24 if model != "c" else 20):
            case = {
                "case_id": f"c{i}",
                "user_lang": ["de", "en", "pt"][i % 3],
                "form_type": forms[i % 4],
                "persona": ["vague", "terse"][i % 2],
            }
            pool.append({"run": run, "case": case, "score": {"clean": clean_of(model, i)}})
    return pool


def test_paired_samples_show_every_model_on_shared_cases_only():
    picked = select_paired_samples(_paired_pool(lambda m, i: True), 8)
    keys = {}
    for item in picked:
        keys.setdefault(item["case"]["case_id"], set()).add(item["run"].model)
    assert len(keys) == 8 and all(models == {"a", "b", "c"} for models in keys.values())
    assert all(int(case_id[1:]) < 20 for case_id in keys)
    assert {i["case"]["user_lang"] for i in picked} == {"de", "en", "pt"}
    assert {i["case"]["form_type"] for i in picked} == {
        "bank_account",
        "child_benefit",
        "health_insurance",
        "broadcast_fee",
    }


def test_paired_samples_never_look_at_the_outcome():
    def ids(pool):
        return [(i["run"].model, i["case"]["case_id"]) for i in select_paired_samples(pool, 8)]

    assert ids(_paired_pool(lambda m, i: True)) == ids(_paired_pool(lambda m, i: (i + len(m)) % 3 == 0))


def test_samples_take_each_case_once_and_reproduce(results):
    samples = build_explorer([results])["samples"]
    assert sorted(s["case_id"] for s in samples) == sorted(c["case_id"] for c in CASES)
    assert [s["id"] for s in build_explorer([results])["samples"]] == [s["id"] for s in samples]


def test_sample_schema(results):
    by_case = {c["case_id"]: c for c in CASES}
    for sample in build_explorer([results])["samples"]:
        assert set(sample) == SAMPLE_KEYS and set(sample["flags"]) == FLAG_KEYS
        case, record = by_case[sample["case_id"]], _record(by_case[sample["case_id"]])
        user = [t for t in sample["turns"] if t["role"] == "user"]
        assistant = [t for t in sample["turns"] if t["role"] == "assistant"]
        assert [t["stated"] for t in user] == record["stated"]
        assert [t["asked"] for t in assistant] == record["asked"]
        assert [t["kind"] for t in assistant] == record["turn_kinds"]
        assert all(t["expected_lang"] == case["user_lang"] for t in assistant)
        fields = load_form(case["form_type"])["fields"]
        assert [f["name"] for f in sample["fields"]] == [f["name"] for f in fields]
        assert all(set(f) == {"name", "label", "truth", "final", "verdict"} for f in sample["fields"])
        if sample["case_id"] in BROKEN:
            assert not sample["flags"]["parsed"] and {f["verdict"] for f in sample["fields"]} <= {
                "missing",
                "not_applicable_empty",
            }


@pytest.mark.parametrize("split", ["test", "fresh"])
def test_refuses_held_out_slices(tmp_path, split):
    _write(tmp_path, 1, split=split)
    with pytest.raises(ValueError, match="reads only the"):
        build_explorer([tmp_path])


def test_held_out_reads_test_by_form_slice_and_refuses_dev(tmp_path):
    test = [json.loads(line) for line in (DATA / "test.jsonl").open()]
    seen = [c for c in test if resolve_form_slice(c["form_type"]) == "seen"][:3]
    unseen = [c for c in test if resolve_form_slice(c["form_type"]) == "unseen"][:2]
    _write(tmp_path, 1, split="test", cases=seen + unseen)
    explorer = build_explorer([tmp_path], splits=HELD_OUT_SPLITS)
    assert explorer["slices"] == ["test", "test:seen", "test:unseen"]
    dialogs = {e["slice"]: e["dialogs"] for e in explorer["scores"]}
    assert dialogs == {"test": 5, "test:seen": 3, "test:unseen": 2}
    _write(tmp_path, 1)
    with pytest.raises(ValueError, match="reads only the"):
        build_explorer([tmp_path], splits=HELD_OUT_SPLITS)


def test_refuses_two_files_for_one_run(tmp_path):
    _write(tmp_path, 1)
    _write(tmp_path, 1, name="copy.json")
    with pytest.raises(ValueError, match="are both"):
        build_explorer([tmp_path])


def test_refuses_a_label_for_an_unknown_model(results):
    with pytest.raises(ValueError, match="not among the models"):
        build_explorer([results], {"other-model": "Other"})


def test_a_dropped_dialog_counts_as_a_failure(tmp_path):
    path = _write(tmp_path, 1)
    data = json.loads(path.read_text(encoding="utf-8"))
    kept_case = next(c for c in CASES if c["case_id"] not in BROKEN)
    row = next(r for r in data["rows"] if r["record"]["case_id"] == kept_case["case_id"])
    row["record"]["dropped"] = True
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (entry,) = build_explorer([tmp_path])["scores"]
    good = len(CASES) - len(BROKEN) - 1
    assert entry["dialogs"] == len(CASES) and entry["dialogs_kept"] == len(CASES) - 1 and entry["dropped"] == 1
    for rate in ("fully_correct_rate", "clean_rate"):
        assert entry["metrics"][rate]["mean"] == pytest.approx(good / len(CASES))
        assert entry["metrics"][f"{rate}_kept"]["mean"] == pytest.approx(good / (len(CASES) - 1))
