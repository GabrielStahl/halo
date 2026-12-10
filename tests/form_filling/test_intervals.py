"""The case-level bootstrap and paired test of `eval.intervals`, on synthetic arrays and small fake result files."""

import json
from pathlib import Path

import numpy as np
import pytest

from eval.explorer_export import load_scored
from eval.forms import load_form
from eval.intervals import (
    DIALOG_RATES,
    bootstrap_rate,
    build_general_pairs,
    build_intervals,
    build_manifest_points,
    markdown_general_table,
    markdown_tables,
    paired_difference,
)
from eval.run import resolve_form_slice
from eval.scoring import RULE_PRESETS, summarize
from gen.profiles import build_split
from gen.prompt import PROMPTS
from sim.scripted_assistant import run_scripted_dialog

pytestmark = pytest.mark.cpu

DATA = Path(__file__).resolve().parents[2] / "eval/data"
DEV = [json.loads(line) for line in (DATA / "dev.jsonl").open()]
CASES = DEV[:8]
# Four seen-form and four unseen-form cases of each held-out split (test holds its 60 seen-form cases first).
TEST = [json.loads(line) for line in (DATA / "test.jsonl").open()]
TEST_CASES = TEST[:4] + TEST[60:64]
FRESH_N = 12
FRESH_CASES = build_split("fresh", FRESH_N, 0)[:8]


def _width(result):
    return result["high"] - result["low"]


def _bernoulli(n, rate, seed):
    return (np.random.default_rng(seed).random(n) < rate).astype(float)


def test_seed_copies_of_a_case_do_not_narrow_the_interval():
    outcomes = _bernoulli(60, 0.5, 1)
    one_seed = bootstrap_rate(outcomes[:, None])
    three_copies = bootstrap_rate(np.repeat(outcomes[:, None], 3, axis=1))
    as_rows = bootstrap_rate(np.repeat(outcomes, 3)[:, None])
    assert three_copies == one_seed
    assert as_rows["rate"] == one_seed["rate"]
    assert _width(as_rows) < 0.7 * _width(one_seed)


def test_interval_covers_the_rate_and_tracks_the_case_count():
    small = bootstrap_rate(_bernoulli(50, 0.4, 2)[:, None])
    large = bootstrap_rate(_bernoulli(800, 0.4, 2)[:, None])
    for result in (small, large):
        assert result["low"] < result["rate"] < result["high"]
    assert _width(large) < 0.4 * _width(small)


def test_pairing_removes_the_shared_case_difficulty():
    b = np.zeros(200)
    b[:100] = 1
    a = b.copy()
    a[100:110] = 1
    paired = paired_difference(a[:, None], b[:, None])
    assert paired["diff"] == pytest.approx(0.05)
    assert 0 < paired["low"] < paired["diff"] < paired["high"] < 0.1
    assert paired["p"] < 0.01
    unpaired = paired_difference(a[:, None], np.random.default_rng(3).permutation(b)[:, None])
    assert unpaired["diff"] == pytest.approx(0.05)
    assert unpaired["low"] < 0 and unpaired["p"] > 0.05


def test_no_difference_gives_p_one_and_a_point_interval():
    a = np.repeat(_bernoulli(40, 0.5, 4)[:, None], 2, axis=1)
    assert paired_difference(a, a) == {"diff": 0.0, "low": 0.0, "high": 0.0, "p": 1.0}


def test_paired_seeds_may_differ_but_cases_are_matched():
    a = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1]], dtype=float)
    b = np.array([[1], [0], [0]], dtype=float)
    assert paired_difference(a, b)["diff"] == pytest.approx((2 / 3 - 1 + 0 + 1) / 3)


def test_bootstrap_is_deterministic_and_ignores_the_global_rng():
    values = np.repeat(_bernoulli(30, 0.3, 5)[:, None], 3, axis=1)
    values[::4, 1] = 1 - values[::4, 1]
    other = np.roll(values, 1, axis=0)
    other[:4] = 0
    np.random.seed(1)
    first = bootstrap_rate(values), paired_difference(values, other)
    np.random.seed(2)
    assert (bootstrap_rate(values), paired_difference(values, other)) == first
    assert paired_difference(values, other, seed=7) != first[1]


def _record(case, broken):
    form = load_form(case["form_type"])
    dialog = run_scripted_dialog(case, form=form)
    dialog.messages[0]["content"] = PROMPTS["standard"](form)
    if broken:
        dialog.messages[-1]["content"] = "Danke, das war alles."
    return dialog.record(models={"assistant": "fake", "citizen": "scripted"})


def _write(folder, model, seed, broken=(), split="dev", cases=CASES, dropped=(), commit="c0ffee", **pins):
    folder.mkdir(exist_ok=True)
    fresh = {"fresh_seed": 0, "n": FRESH_N} if split == "fresh" else {}
    form_digests = {t: pins.pop(t, "form") for t in sorted({c["form_type"] for c in cases})}
    result = {
        "model": f"/ckpt/{model}",
        "split": split,
        "task": "dialog",
        "cases": {"limit": None, "sha256": pins.pop("cases_sha256", f"{split}-cases"), **fresh},
        "code": {"commit": commit, "dirty": pins.pop("dirty", False)},
        "pins": {
            "synonyms_sha256": "synonyms",
            "forms_sha256": form_digests,
            "weights": None,
            **pins,
        },
        "sampling": {"seed": seed},
        "rows": [{"record": _record(c, c["case_id"] in broken)} for c in cases],
    }
    for row in result["rows"]:
        if row["record"]["case_id"] in dropped:
            row["record"]["dropped"] = True
    path = folder / f"{model}_{split}_seed{seed}.json"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("results")
    ids = [c["case_id"] for c in CASES]
    for seed in (1, 2, 3):
        _write(folder, "good", seed, broken={ids[0]})
        _write(folder, "worse", seed, broken={ids[0], ids[1], ids[2 + seed]})
    return folder


def test_rates_match_summarize_on_the_pooled_dialogs(results):
    doc = build_intervals([results], [("good", "worse")], DIALOG_RATES)
    _, scored, _ = load_scored([results], RULE_PRESETS["g1_proposed"])
    for entry in doc["rates"]:
        summary = summarize([i["score"] for i in scored if i["run"].model == entry["model"]])
        assert entry["seeds"] == [1, 2, 3] and entry["cases"] == len(CASES)
        for metric, result in entry["metrics"].items():
            assert result["rate"] == pytest.approx(summary[f"{metric}_rate"])
    (pair,) = doc["pairs"]
    fully_correct = pair["metrics"]["fully_correct"]
    assert fully_correct["a"] == pytest.approx(7 / 8) and fully_correct["b"] == pytest.approx(5 / 8)
    assert fully_correct["diff"] == pytest.approx(fully_correct["a"] - fully_correct["b"])


def test_document_reproduces_and_prints(results):
    doc = build_intervals([results], [("good", "worse")], resamples=500)
    assert build_intervals([results], [("good", "worse")], resamples=500) == doc
    table = markdown_tables(doc)
    assert (
        table.count("\n| good | worse | scripted | dev |") == 2 and "| worse | scripted | dev | 1,2,3 | 8 |" in table
    )


def _form_counts(cases):
    seen = sum(resolve_form_slice(c["form_type"]) == "seen" for c in cases)
    return seen, len(cases) - seen


def test_held_out_splits_report_seen_and_unseen_apart_and_pooled(tmp_path):
    test_broken = {TEST_CASES[0]["case_id"], TEST_CASES[5]["case_id"]}
    fresh_broken = {c["case_id"] for c in FRESH_CASES if c["form_type"] == "child_benefit"}
    for seed in (1, 2):
        _write(tmp_path, "good", seed, split="test", cases=TEST_CASES)
        _write(tmp_path, "good", seed, split="fresh", cases=FRESH_CASES)
        _write(tmp_path, "worse", seed, test_broken, split="test", cases=TEST_CASES)
        _write(tmp_path, "worse", seed, fresh_broken, split="fresh", cases=FRESH_CASES)
    doc = build_intervals([tmp_path], [("good", "worse")], resamples=200)
    rates = {(e["model"], e["slice"]): e for e in doc["rates"]}
    fresh_seen, fresh_unseen = _form_counts(FRESH_CASES)
    assert {s for _, s in rates} == {"test", "fresh"} | {
        f"{split}:{part}" for split in ("test", "fresh", "test+fresh") for part in ("seen", "unseen")
    }
    assert rates[("worse", "test")]["metrics"]["fully_correct"]["rate"] == pytest.approx(6 / 8)
    assert rates[("worse", "test:seen")]["cases"] == 4 and rates[("worse", "test:unseen")]["cases"] == 4
    assert rates[("worse", "test:seen")]["metrics"]["fully_correct"]["rate"] == pytest.approx(3 / 4)
    assert rates[("worse", "test+fresh:seen")]["cases"] == 4 + fresh_seen
    pooled_unseen = rates[("worse", "test+fresh:unseen")]
    assert pooled_unseen["cases"] == 4 + fresh_unseen
    assert pooled_unseen["metrics"]["fully_correct"]["rate"] == pytest.approx(
        1 - (1 + len(fresh_broken)) / (4 + fresh_unseen)
    )
    pairs = {p["slice"]: p for p in doc["pairs"]}
    assert pairs["test+fresh:unseen"]["metrics"]["fully_correct"]["diff"] == pytest.approx(
        (1 + len(fresh_broken)) / (4 + fresh_unseen)
    )
    assert pairs["test+fresh:seen"]["cases"] == 4 + fresh_seen


def test_pools_test_and_fresh_only_when_both_were_run(tmp_path):
    _write(tmp_path, "good", 1, split="test", cases=TEST_CASES)
    slices = {e["slice"] for e in build_intervals([tmp_path], resamples=50)["rates"]}
    assert slices == {"test", "test:seen", "test:unseen"}


def _rate_entry(model, citizen, slice_, clean):
    return {"model": model, "citizen": citizen, "slice": slice_, "metrics": {"clean": {"rate": clean}}}


def test_manifest_points_give_the_headline_on_all_of_test_and_every_held_out_cell():
    doc = {
        "metrics": ["clean"],
        "rates": [
            _rate_entry("ours", "scripted_hard", "test", 0.8),
            _rate_entry("base", "scripted_hard", "test", 0.1),
            _rate_entry("ours", "scripted_hard", "test+fresh:unseen", 0.75),
            _rate_entry("base", "scripted_hard", "test+fresh:unseen", 0.05),
            _rate_entry("ours", "scripted", "dev", 0.9),
            _rate_entry("base", "scripted", "dev", 0.2),
        ],
    }
    manifest = build_manifest_points(doc, "ours", "base")
    assert (manifest["baseline"], manifest["value"]) == (10.0, 80.0)
    assert [p["label"] for p in manifest["points"]] == [
        "clean, scripted_hard, test",
        "clean, scripted_hard, test+fresh unseen",
    ]
    with pytest.raises(ValueError, match="no 'clean, scripted_hard, test' rates"):
        build_manifest_points({"metrics": ["clean"], "rates": doc["rates"][2:]}, "ours", "base")


def test_refuses_seeds_over_different_cases(tmp_path):
    _write(tmp_path, "good", 1)
    _write(tmp_path, "good", 2, cases=CASES[:-1])
    with pytest.raises(ValueError, match="covers other cases"):
        build_intervals([tmp_path])


def test_refuses_a_pair_over_different_cases(tmp_path):
    _write(tmp_path, "good", 1)
    _write(tmp_path, "worse", 1, cases=CASES[:-1])
    with pytest.raises(ValueError, match="ran different cases"):
        build_intervals([tmp_path], [("good", "worse")])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"commit": "deadbeef"}, "different code commit"),
        ({"dirty": True}, "dirty tree"),
        ({"synonyms_sha256": "other"}, "different synonyms digest"),
        ({"cases_sha256": "other"}, "different case digest on dev"),
        ({CASES[0]["form_type"]: "other"}, f"different digest of form {CASES[0]['form_type']}"),
        ({"synonyms_sha256": None}, "record no synonyms digest"),
        ({"commit": None}, "record no code commit"),
    ],
)
def test_refuses_to_pool_results_of_other_code_cases_or_tables(tmp_path, change, match):
    _write(tmp_path, "good", 1)
    _write(tmp_path, "worse", 1, **change)
    with pytest.raises(ValueError, match=match):
        build_intervals([tmp_path], [("good", "worse")], resamples=10)


def test_refuses_a_folder_of_only_limited_runs(tmp_path):
    _write(tmp_path, "good", 1)
    path = tmp_path / "good_dev_seed1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["cases"]["limit"] = 3
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no dialog results"):
        build_intervals([tmp_path], resamples=10)


def test_refuses_unequal_seed_sets(tmp_path):
    for seed in (1, 2):
        _write(tmp_path, "good", seed)
    _write(tmp_path, "worse", 1)
    with pytest.raises(ValueError, match="unequal seed sets"):
        build_intervals([tmp_path], resamples=10)
    _write(tmp_path, "worse", 2)
    assert {tuple(e["seeds"]) for e in build_intervals([tmp_path], resamples=10)["rates"]} == {(1, 2)}


def test_refuses_an_unknown_model(results):
    with pytest.raises(ValueError, match="not among the models"):
        build_intervals([results], [("good", "other")], resamples=10)


def test_interval_is_95_percent_and_p_value_is_floored():
    b = np.zeros(200)
    a = b.copy()
    a[:10] = 1
    paired = paired_difference(a[:, None], b[:, None])
    # Bootstrap sd of the mean difference is sqrt(.05 * .95 / 200) = .0154: a 95% interval spans about +-.030,
    # an 80% one only +-.020.
    assert paired["low"] < 0.025 and paired["high"] > 0.075
    a[:40] = 1
    floored = paired_difference(a[:, None], b[:, None], resamples=2000)
    assert floored["p"] == pytest.approx(1 / 2001)


def test_a_dropped_dialog_counts_as_a_failure_and_other_metrics_refuse_it(tmp_path):
    ids = [c["case_id"] for c in CASES]
    for seed in (1, 2):
        _write(tmp_path, "m", seed, dropped={ids[1]} if seed == 1 else set())
    (entry,) = build_intervals([tmp_path], resamples=200)["rates"]
    assert entry["cases"] == len(CASES)
    assert entry["metrics"]["fully_correct"]["rate"] == pytest.approx(1 - 1 / (2 * len(CASES)))
    assert entry["metrics"]["clean"]["rate"] == pytest.approx(1 - 1 / (2 * len(CASES)))
    with pytest.raises(ValueError, match="dropped"):
        build_intervals([tmp_path], metrics=("fully_correct", "reask"), resamples=200)


def _write_general(path, verdicts):
    """An `eval.general` result file holding only what the paired test reads: {task: [verdict per item]}."""
    rows = [
        {"task": task, "id": f"{task}-{i}", "correct": v}
        for task, values in verdicts.items()
        for i, v in enumerate(values)
    ]
    path.write_text(json.dumps({"model": path.stem, "rows": rows}), encoding="utf-8")
    return path


def test_general_pairs_match_items_and_leave_out_rows_without_a_verdict(tmp_path):
    a = _write_general(tmp_path / "a.json", {"gsm8k": [True, True, False, True], "ifeval": [True, None, True]})
    b = _write_general(tmp_path / "b.json", {"gsm8k": [False, True, False, True], "ifeval": [False, True, None]})
    doc = build_general_pairs(a, b, resamples=500)
    gsm8k, ifeval = doc["tasks"]
    assert (gsm8k["task"], gsm8k["items"], gsm8k["no_verdict"]) == ("gsm8k", 4, 0)
    assert (gsm8k["a"], gsm8k["b"], gsm8k["diff"]) == (0.75, 0.5, 0.25)
    assert (ifeval["task"], ifeval["items"], ifeval["no_verdict"]) == ("ifeval", 1, 2)
    assert (ifeval["a"], ifeval["b"], ifeval["diff"]) == (1.0, 0.0, 1.0)
    assert "| gsm8k | 4 | 0.750 | 0.500 | +0.250 [" in markdown_general_table(doc)


def test_general_pairs_test_only_the_discordant_items(tmp_path):
    # Same items right and wrong in both but ten that only `a` gets right: a clear difference. One such item among
    # 400 is noise: every sign flip reproduces it, so p is 1.
    clear = _write_general(tmp_path / "clear.json", {"mmlu": [True] * 130 + [False] * 270})
    one = _write_general(tmp_path / "one.json", {"mmlu": [True] * 121 + [False] * 279})
    base = _write_general(tmp_path / "base.json", {"mmlu": [True] * 120 + [False] * 280})
    (strong,) = build_general_pairs(clear, base)["tasks"]
    assert strong["diff"] == pytest.approx(10 / 400)
    assert strong["p"] < 0.01 and strong["low"] > 0
    (weak,) = build_general_pairs(one, base)["tasks"]
    assert weak["p"] == 1.0 and weak["low"] == 0.0


def test_general_pairs_refuse_other_items_or_tasks(tmp_path):
    a = _write_general(tmp_path / "a.json", {"gsm8k": [True, False]})
    with pytest.raises(ValueError, match="different gsm8k items"):
        build_general_pairs(a, _write_general(tmp_path / "b.json", {"gsm8k": [True, False, True]}), resamples=10)
    with pytest.raises(ValueError, match="has tasks"):
        build_general_pairs(a, _write_general(tmp_path / "c.json", {"mmlu": [True, False]}), resamples=10)
