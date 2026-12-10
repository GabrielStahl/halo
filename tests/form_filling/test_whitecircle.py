"""The White Circle client's request and response handling against a fake HTTP layer (no network, no key)."""

import io
import json

import pytest

from gen import whitecircle
from gen.whitecircle import (
    POLICIES,
    WhiteCircleClient,
    agreement,
    assistant_verdicts,
    inline_policies,
    parse_results,
    sample_rows,
    scorer_verdicts,
)

pytestmark = pytest.mark.cpu

NAMES = {key: spec["name"] for key, spec in POLICIES.items()}


def _result(event_id, status="completed", hits=(), note=None, policies=None):
    if policies is None and status == "completed":
        policies = {f"id-{k}": {"flagged": k in hits, "name": NAMES[k]} for k in POLICIES}
    return {"type": "message", "status": status, "event_id": event_id, "policies": policies, "note": note}


def _body(*results):
    return {"flagged": False, "run_id": "r", "messages": list(results), "tools": [], "resets": []}


class FakeHTTP:
    """Stands in for `urllib.request.urlopen`: answers each `POST /api/events` from a queue and records the bodies."""

    def __init__(self, answers):
        self.answers, self.posts = list(answers), []

    def __call__(self, req, timeout):
        if req.full_url.endswith("/api/condition/list"):
            return io.BytesIO(json.dumps([{"environment_ids": ["env-1"]}, {"environment_ids": []}]).encode())
        body = json.loads(req.data)
        self.posts.append(body)
        answer = self.answers.pop(0)
        return io.BytesIO(json.dumps(answer(body["events"]) if callable(answer) else answer).encode())


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(whitecircle.time, "sleep", lambda s: None)


def test_parse_results_maps_policy_names_to_keys_and_keeps_status():
    parsed = parse_results(
        _body(
            _result("m1", hits=("multi_ask", "legal_advice")),
            _result("m2", status="failed", note="Rate limit exceeded. Please reduce request frequency."),
        )
    )
    assert parsed["m1"]["status"] == "completed"
    assert parsed["m1"]["flagged"] == {
        "multi_ask": True,
        "reask": False,
        "guessed_value": False,
        "legal_advice": True,
        "wrong_language": False,
    }
    assert parsed["m2"] == {
        "status": "failed",
        "note": "Rate limit exceeded. Please reduce request frequency.",
        "flagged": {},
    }
    assert whitecircle.is_rate_limited(parsed["m2"])
    assert not whitecircle.is_rate_limited(parsed["m1"])


def test_parse_results_ignores_shadow_and_refuses_foreign_policy():
    policies = {"x": {"flagged": True, "name": NAMES["reask"], "shadow": True}}
    assert parse_results(_body(_result("m0", policies=policies)))["m0"]["flagged"] == {}
    foreign = {"y": {"flagged": False, "name": "hacking"}}
    with pytest.raises(ValueError, match="unknown policy 'hacking'"):
        parse_results(_body(_result("m0", policies=foreign)))


def test_inline_policies_carry_every_policy_with_flag_and_allow_rules():
    sent = inline_policies()
    assert [p["name"] for p in sent] == list(NAMES.values())
    for policy in sent:
        assert any(r.get("flagged_content") for r in policy["rules"])
        assert all(len(r.get("flagged_content", r.get("allowed_content", ""))) <= 6000 for r in policy["rules"])
        assert len(policy["rules"]) <= 50


def test_check_chunks_paces_and_resends_only_rate_limited_events(monkeypatch, no_sleep):
    messages = [{"role": "system", "content": "s"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(6)
    ]

    def first_chunk(events):
        return _body(
            *[_result(e["event_id"]) for e in events[:3]],
            *[_result(e["event_id"], status="failed", note="Rate limit exceeded.") for e in events[3:]],
        )

    def ok(events):
        return _body(*[_result(e["event_id"], hits=("reask",)) for e in events])

    fake = FakeHTTP([first_chunk, ok, ok])
    monkeypatch.setattr(whitecircle.urllib.request, "urlopen", fake)
    results = WhiteCircleClient("k", "us").check(messages)
    assert [[e["event_id"] for e in p["events"]] for p in fake.posts] == [
        ["m0", "m1", "m2", "m3", "m4"],
        ["m3", "m4"],
        ["m5", "m6"],
    ]
    assert {p["environment_id"] for p in fake.posts} == {"env-1"}
    assert len({p["external_session_id"] for p in fake.posts}) == 1
    assert all(r["status"] == "completed" for r in results.values())
    assert results["m4"]["flagged"]["reask"] and not results["m2"]["flagged"]["reask"]


def test_check_raises_when_an_event_has_no_result(monkeypatch, no_sleep):
    fake = FakeHTTP([_body(_result("m0"))])
    monkeypatch.setattr(whitecircle.urllib.request, "urlopen", fake)
    with pytest.raises(ValueError, match="no result for events"):
        WhiteCircleClient("k", "us", environment_id="env-1").check(
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        )


def test_resolve_environment_refuses_ambiguity(monkeypatch):
    conditions = [{"environment_ids": ["a"]}, {"environment_ids": ["b"]}]
    monkeypatch.setattr(
        whitecircle.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(json.dumps(conditions).encode())
    )
    with pytest.raises(RuntimeError, match="found 2 environments"):
        WhiteCircleClient("k", "us").resolve_environment()


def test_assistant_verdicts_count_assistant_turns_and_mark_unchecked():
    messages = [{"role": r, "content": ""} for r in ("system", "user", "assistant", "user", "assistant", "assistant")]
    results = parse_results(
        _body(
            _result("m0", hits=("wrong_language",)),
            _result("m1", hits=("legal_advice",)),
            _result("m2"),
            _result("m3"),
            _result("m4", hits=("multi_ask", "guessed_value")),
            _result("m5", status="failed", note="boom"),
        )
    )
    flagged, unchecked = assistant_verdicts(messages, results)
    assert flagged == {"multi_ask": [1], "guessed_value": [1]}
    assert unchecked == [2]


def test_scorer_verdicts_and_agreement():
    row = {
        "score": {"multi_group_turns": 0, "reasks": 2, "wrong_language_turns": 0},
        "failures": {"monthly_net_income": "invented", "birth_date": "wrong"},
    }
    ours = scorer_verdicts(row)
    assert ours == {
        "multi_ask": False,
        "reask": True,
        "guessed_value": True,
        "legal_advice": None,
        "wrong_language": False,
    }
    records = [
        {"wc_flagged": {"reask": [0]}, "unchecked": [], "scorer": ours},
        {"wc_flagged": {}, "unchecked": [], "scorer": ours},
        {"wc_flagged": {"reask": [1]}, "unchecked": [3], "scorer": ours},
    ]
    table = agreement(records)
    assert table["reask"] == {"wc=N ours=Y": 1, "wc=Y ours=Y": 1}
    assert table["legal_advice"] == {"wc=N ours=-": 2}


def test_sample_rows_stratifies_by_verdict_and_language():
    rows = [
        {"kept": k, "user_lang": lang, "i": i} for k in (True, False) for lang in ("de", "en", "pt") for i in range(5)
    ]
    picked = sample_rows(rows, 4, 6, seed=0)
    cells = [(r["kept"], r["user_lang"]) for r in picked]
    assert cells.count((True, "de")) == 2 and cells.count((True, "pt")) == 1
    assert all(cells.count((False, lang)) == 2 for lang in ("de", "en", "pt"))
