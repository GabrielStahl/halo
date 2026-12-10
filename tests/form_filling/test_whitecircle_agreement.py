"""White Circle on stored eval rows: the per-run language-balanced sample and the scorer's verdicts per policy."""

import json

import pytest

from eval.explorer_export import Run
from eval.whitecircle_agreement import agreement_by_run, load_records, run_label, sample_items, scorer_record

pytestmark = pytest.mark.cpu


def _score(invented=0, reasks=0, multi=0, wrong_lang=0):
    return {
        "counts": {"invented": invented, "not_applicable_filled": 3},
        "reasks": reasks,
        "multi_group_turns": multi,
        "wrong_language_turns": wrong_lang,
    }


def _items(model, n_per_lang):
    run = Run("f.json", model, "scripted", "dev", 1, [])
    return [
        {"run": run, "case": {"case_id": f"{model}-{lang}-{i}", "user_lang": lang}, "score": _score()}
        for lang in ("de", "en", "pt")
        for i in range(n_per_lang)
    ]


def test_sample_is_balanced_per_run_and_language_and_fixed_by_seed():
    scored = _items("base", 10) + _items("v1", 10)
    picked = sample_items(scored, per_run=7, seed=0)
    assert len(picked) == 14
    for model in ("base", "v1"):
        langs = sorted(i["case"]["user_lang"] for i in picked if i["run"].model == model)
        assert langs == ["de"] * 3 + ["en"] * 2 + ["pt"] * 2
    assert picked == sample_items(scored, per_run=7, seed=0)
    assert sample_items(scored, per_run=None, seed=0) == scored


def test_scorer_record_reads_invented_fields_only():
    item = {"score": _score(invented=0, reasks=2, wrong_lang=1)}
    assert scorer_record(item) == {
        "multi_ask": False,
        "reask": True,
        "guessed_value": False,
        "legal_advice": None,
        "wrong_language": True,
    }
    assert scorer_record({"score": _score(invented=1)})["guessed_value"] is True


def test_agreement_is_split_by_run():
    run = run_label(Run("f.json", "v1", "scripted", "dev", 1, []))
    ours = scorer_record({"score": _score(reasks=1)})
    records = [
        {"run": run, "unchecked": [], "events": 4, "wc_flagged": {"reask": [1]}, "scorer": ours},
        {"run": "other", "unchecked": [], "events": 2, "wc_flagged": {}, "scorer": ours},
    ]
    table = agreement_by_run(records)
    assert table[run]["agreement"]["reask"] == {"wc=Y ours=Y": 1}
    assert table["other"]["agreement"]["reask"] == {"wc=N ours=Y": 1}
    assert table["all"]["events"] == 6


def test_resume_keeps_only_records_of_the_same_scoring_rules(tmp_path):
    path = tmp_path / "wc.jsonl"
    assert load_records(path, "g1_proposed") == []
    rows = [
        {"run": "r", "case_id": "a", "scoring_rules": "g1_proposed"},
        {"run": "r", "case_id": "a", "scoring_rules": "current"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert load_records(path, "current") == rows[1:]
