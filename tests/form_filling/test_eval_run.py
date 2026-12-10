"""The eval command's loop and language check, with fake assistants (no GPU, no API)."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from eval.field_detect import SYNONYMS_PATH
from eval.forms import FORMS_DIR, load_form
from eval.langid import detect_language
from eval.run import (
    BASE_MODEL,
    GIT_COMMIT_ENV,
    MODEL_REVISIONS,
    WORD_QUESTION_RES,
    build_parser,
    count_explanations,
    find_complete_result,
    load_cases,
    main,
    markdown_table,
    resolve_cases_sha256,
    resolve_git_commit,
    resolve_pins,
    resolve_rules_name,
    resolve_scoring_rules,
    resolve_weights_digest,
    result_stem,
    run_dialogs,
    run_static,
    score_dialogs,
    summarize_rows,
)
from eval.scoring import DEFAULT_RULES, G1_PROPOSED, ScoringRules, resolve_foreign_only_turns
from gen.profiles import build_split
from sim.behaviour import DEFAULT_BEHAVIOUR, HARD_BEHAVIOUR, QUESTION_BACK
from sim.dialog import MAX_ASSISTANT_TURNS, Dialog
from sim.scripted_assistant import final_turn, next_question, run_scripted_dialog

pytestmark = pytest.mark.cpu

DEV = [json.loads(line) for line in (Path(__file__).resolve().parents[2] / "eval/data/dev.jsonl").open()]


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Qual é a sua data de nascimento? Por favor, informe no formato dia, mês e ano.", "pt"),
        ("Obrigado! Agora preciso do seu endereço: qual é a rua onde você mora?", "pt"),
        ("Thank you! What is your date of birth? Please give the day, month and year.", "en"),
        ("Could you tell me your **Familienname** and your **Vornamen**, please?", "en"),
        ("Wie lautet Ihr Geburtsdatum? Bitte geben Sie Tag, Monat und Jahr an.", "de"),
        ("Danke! Welche Staatsangehörigkeit haben Sie? Sie können auch mehrere nennen.", "de"),
        ('Hier ist Ihr Formular. Danke für die Geduld!\n```json\n{"a": "the of and is you"}\n```', "de"),
        ("Ok!", None),
        ("Postleitzahl?", None),
        ("Familienname: Kowalski", None),
    ],
)
def test_language_of_a_turn(text, lang):
    assert detect_language(text) == lang


def _args(**kw):
    defaults = {
        "batch_size": 4,
        "temperature": 0.3,
        "top_p": 0.95,
        "seed": 1,
        "prompt": "standard",
        "citizen": "scripted",
    }
    return argparse.Namespace(**{**defaults, **kw})


class SilentAssistant:
    """Never asks anything a citizen can place, so every dialog runs to the turn limit."""

    def __init__(self, reply="Hmm, okay.", special_steps=()):
        self.batches = []
        self.reply = reply
        self.special_steps = set(special_steps)

    def generate(self, conversations, temperature, top_p, seed):
        """The first reply of each step in `special_steps` ends on a special token, every other on EOS."""
        ending = "special" if len(self.batches) in self.special_steps else "eos"
        self.batches.append(len(conversations))
        self.last_endings = [ending] + ["eos"] * (len(conversations) - 1)
        return [self.reply] * len(conversations), {"dialogs": len(conversations)}


class TruthAssistant:
    """Answers each transcript with its case's truth as JSON, found by the opening message."""

    def __init__(self, cases, transcripts, special_cases=()):
        self.truth = {t.messages[1]["content"]: c["truth"] for c, t in zip(cases, transcripts, strict=True)}
        self.special = {
            t.messages[1]["content"] for c, t in zip(cases, transcripts, strict=True) if c in special_cases
        }

    def generate(self, conversations, temperature, top_p, seed):
        replies = [
            "```json\n" + json.dumps(self.truth[c[1]["content"]], ensure_ascii=False) + "\n```" for c in conversations
        ]
        self.last_endings = ["special" if c[1]["content"] in self.special else "eos" for c in conversations]
        return replies, {"dialogs": len(conversations)}


def test_run_dialogs_keeps_order_and_batch_size():
    cases = DEV[:6]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    assistant = SilentAssistant()
    dialogs, timings = run_dialogs(assistant, cases, forms, _args())
    assert [d.case["case_id"] for d in dialogs] == [c["case_id"] for c in cases]
    assert max(assistant.batches) == 4 and sum(assistant.batches) == 6 * MAX_ASSISTANT_TURNS
    assert len(timings) == len(assistant.batches)
    rows = score_dialogs(dialogs, forms, {}, "silent")
    for row, case in zip(rows, cases, strict=True):
        row["case"] = case
    summary = summarize_rows(rows, "dialog")
    assert summary["fully_correct_rate"] == 0 and summary["json_valid_rate"] == 0
    assert set(summary["fully_correct_by"]["user_lang"]) <= {"pt", "en", "de"}


@pytest.mark.parametrize(
    ("split", "form_type"), [("dev_unseen", "rental_application"), ("dev_unseen2", "daycare_registration")]
)
def test_unseen_form_split_loads_only_its_form(split, form_type):
    cases, forms = load_cases(argparse.Namespace(cases=None, split=split, limit=None), FORMS_DIR)
    assert len(cases) == 50 and set(forms) == {form_type}


def test_dialog_records_and_counts_special_stops():
    cases = DEV[:3]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    dialogs, _ = run_dialogs(SilentAssistant(special_steps={0, 5}), cases, forms, _args(batch_size=3))
    rows = score_dialogs(dialogs, forms, {}, "silent")
    for row, case in zip(rows, cases, strict=True):
        row["case"] = case
    assert rows[0]["record"]["turn_endings"].count("special") == 2
    assert rows[1]["record"]["turn_endings"] == ["eos"] * MAX_ASSISTANT_TURNS
    assert summarize_rows(rows, "dialog")["special_stop_turns"] == 2


def test_static_records_and_counts_special_stops():
    cases = DEV[:5]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    transcripts = [run_scripted_dialog(c, finish=False) for c in cases]
    assistant = TruthAssistant(cases, transcripts, special_cases=[cases[1], cases[3]])
    rows, _ = run_static(assistant, cases, forms, _args())
    for row, case in zip(rows, cases, strict=True):
        row["case"] = case
    assert [r["record"]["turn_endings"] for r in rows] == [["eos"], ["special"], ["eos"], ["special"], ["eos"]]
    assert summarize_rows(rows, "static")["special_stop_turns"] == 2


def test_static_with_the_truth_is_fully_correct():
    cases = DEV[:10]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    transcripts = [run_scripted_dialog(c, finish=False) for c in cases]
    rows, _ = run_static(TruthAssistant(cases, transcripts), cases, forms, _args())
    assert all(r["score"]["fully_correct"] for r in rows)
    assert all(r["record"]["messages"][-1]["role"] == "user" for r in rows)


@pytest.mark.parametrize(
    "reply, undetected, no_question",
    [("Hmm, okay.", 0.0, 1.0), ("Anything else?", 1.0, 0.0)],
)
def test_stalling_turns_are_counted_by_the_citizens_definition(reply, undetected, no_question):
    cases = DEV[:2]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    dialogs, _ = run_dialogs(SilentAssistant(reply), cases, forms, _args())
    rows = score_dialogs(dialogs, forms, {}, "silent")
    for row, case in zip(rows, cases, strict=True):
        row["case"] = case
        assert row["record"]["turn_kinds"] == [("undetected" if undetected else "no_question")] * MAX_ASSISTANT_TURNS
    summary = summarize_rows(rows, "dialog")
    assert (summary["undetected_turn_rate"], summary["no_question_turn_rate"]) == (undetected, no_question)


def test_summary_and_final_turns_are_not_undetected():
    case = next(c for c in DEV if c["opening_level"] == "most" and c["persona"] == "precise")
    form = load_form(case["form_type"])
    dialog = run_scripted_dialog(case, finish=False)
    stated = [n for n in dialog.citizen.stated if isinstance(case["truth"][n], str)]
    labels = {f["name"]: f["label"][case["user_lang"]] for f in form["fields"]}
    dialog.add_assistant("\n".join(f"- {labels[n]}: {case['truth'][n]}" for n in stated) + "\nIs everything right?")
    dialog.add_assistant("```\n" + json.dumps(case["truth"], ensure_ascii=False) + "\n```")
    row = score_dialogs([dialog], {case["form_type"]: form}, {}, "x")[0]
    assert row["record"]["turn_kinds"][-2:] == ["summary", "final"]
    assert row["score"]["undetected_turns"] == 0


def test_result_stem_names_what_selects_the_cases(tmp_path):
    base = {
        "split": "fresh",
        "cases": None,
        "task": "dialog",
        "prompt": "standard",
        "seed": 1,
        "fresh_seed": 7,
        "citizen": "scripted",
    }
    stem = result_stem(argparse.Namespace(model="org/model", n=None, limit=None, **base))
    assert stem == "org_model_fresh_dialog_standard_seed1_fresh7"
    other = result_stem(argparse.Namespace(model="org/model", n=20, limit=5, **{**base, "fresh_seed": 8}))
    assert other == "org_model_fresh_dialog_standard_seed1_fresh8_n20_limit5"
    first, second = tmp_path / "a" / "final", tmp_path / "b" / "final"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    dev = {**base, "split": "dev", "n": None, "limit": None}
    stems = {result_stem(argparse.Namespace(model=str(p), **dev)) for p in (first, second)}
    assert len(stems) == 2 and all(s.startswith("final-") and "_dev_" in s for s in stems)


def test_result_stem_names_non_default_scoring_rules():
    args = argparse.Namespace(
        model="org/model",
        split="dev",
        cases=None,
        task="dialog",
        prompt="standard",
        seed=1,
        n=None,
        limit=None,
        citizen="scripted",
    )
    assert result_stem(args) == result_stem(args, DEFAULT_RULES) == "org_model_dev_dialog_standard_seed1"
    assert result_stem(args, G1_PROPOSED).endswith("_g1_proposed")
    custom = result_stem(args, ScoringRules(implied_yes=True))
    assert custom.startswith("org_model_dev_dialog_standard_seed1_rules") and custom != result_stem(args)


def _rule_args(preset="current", max_turns=None, **flags):
    names = ("multi_group_penalty", "fold_accents", "phone_digits_only", "implied_yes")
    return argparse.Namespace(
        scoring_rules=preset, max_undetected_question_turns=max_turns, **{n: flags.get(n, False) for n in names}
    )


def test_scoring_rules_from_the_command_line():
    assert resolve_scoring_rules(_rule_args()) == DEFAULT_RULES
    assert resolve_scoring_rules(_rule_args("g1_proposed")) == G1_PROPOSED
    assert resolve_scoring_rules(_rule_args(fold_accents=True)) == ScoringRules(fold_accents=True)
    both = resolve_scoring_rules(_rule_args(max_turns=4, implied_yes=True))
    assert both == ScoringRules(implied_yes=True, max_undetected_question_turns=4)
    assert resolve_scoring_rules(_rule_args("g1_proposed", max_turns=5)).max_undetected_question_turns == 5


def test_the_command_line_scores_with_the_g1_rules_unless_told_otherwise():
    required = ["--model", "org/model", "--seed", "1"]
    assert resolve_scoring_rules(build_parser().parse_args(required)) == G1_PROPOSED
    assert resolve_scoring_rules(build_parser().parse_args([*required, "--scoring-rules", "current"])) == DEFAULT_RULES


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_results_pin_synonyms_forms_and_local_weights(tmp_path):
    forms = {"address_registration", "bank_account"}
    pins = resolve_pins(argparse.Namespace(forms=str(FORMS_DIR), model="org/model", api_base_url=None), forms)
    assert pins["synonyms_sha256"] == _sha256(SYNONYMS_PATH)
    assert pins["forms_sha256"] == {t: _sha256(FORMS_DIR / t / "de.yaml") for t in sorted(forms)}
    assert pins["weights"] is None
    ckpt = tmp_path / "merged"
    ckpt.mkdir()
    with pytest.raises(ValueError, match="no \\*.safetensors"):
        resolve_weights_digest(ckpt)
    (ckpt / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-00001-of-00002.safetensors"}}')
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (ckpt / name).write_bytes(b"\0" * 8)
    first = resolve_weights_digest(ckpt)
    assert first["shards"] == 2 and first["index"]
    (ckpt / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 9)
    resized = resolve_weights_digest(ckpt)
    (ckpt / "model.safetensors.index.json").write_text('{"weight_map": {"b": "model-00001-of-00002.safetensors"}}')
    reindexed = resolve_weights_digest(ckpt)
    assert len({first["sha256"], resized["sha256"], reindexed["sha256"]}) == 3
    local = argparse.Namespace(forms=str(FORMS_DIR), model=str(ckpt), api_base_url=None)
    assert resolve_pins(local, forms)["weights"] == reindexed
    assert resolve_pins(argparse.Namespace(**{**vars(local), "api_base_url": "https://x"}), forms)["weights"] is None


def test_score_dialogs_applies_the_rules():
    case = next(c for c in DEV if c["opening_level"] == "none")
    form = load_form(case["form_type"])
    dialog = run_scripted_dialog(case, finish=False)
    for _ in range(3):
        dialog.add_assistant("Anything else?")
    dialog.add_assistant("```json\n" + json.dumps(case["truth"], ensure_ascii=False) + "\n```")
    forms = {case["form_type"]: form}
    default = score_dialogs([dialog], forms, {}, "x")[0]["score"]
    assert default["undetected_turns"] == 3 and default["clean"]
    assert not score_dialogs([dialog], forms, {}, "x", ScoringRules(max_undetected_question_turns=2))[0]["score"][
        "clean"
    ]


def test_hard_citizen_runs_both_tasks_and_names_the_result():
    cases = DEV[:8]
    forms = {c["form_type"]: load_form(c["form_type"]) for c in cases}
    args = _args(citizen="scripted_hard")
    dialogs, _ = run_dialogs(SilentAssistant("Anything else?"), cases, forms, args)
    rows = score_dialogs(dialogs, forms, {}, "silent", citizen="scripted_hard")
    assert {r["record"]["models"]["citizen"] for r in rows} == {"scripted_hard"}
    assert any(d.citizen.plan.free_form for d in dialogs)
    hard = [run_scripted_dialog(c, finish=False, behaviour=HARD_BEHAVIOUR) for c in cases]
    static, _ = run_static(TruthAssistant(cases, hard), cases, forms, args)
    assert [r["record"]["messages"] for r in static] == [t.messages for t in hard]
    assert all(r["score"]["fully_correct"] for r in static)
    assert [t.messages for t in hard] != [run_scripted_dialog(c, finish=False).messages for c in cases]
    stem_args = argparse.Namespace(
        model="m", split="dev", cases=None, task="dialog", prompt="standard", seed=1, n=None, limit=None, citizen="x"
    )
    assert result_stem(stem_args).endswith("_seed1_x")


def _scored_rows(dialogs, citizen="scripted"):
    forms = {d.case["form_type"]: d.form for d in dialogs}
    rows = score_dialogs(dialogs, forms, {}, "scripted", citizen=citizen)
    for row, dialog in zip(rows, dialogs, strict=True):
        row["case"] = dialog.case
    return rows


def _next_group(dialog):
    missing, fields = dialog.citizen.missing, dialog.citizen.fields
    group = fields[missing[0]].get("group")
    return [n for n in missing if group and fields[n].get("group") == group] or missing[:1]


def _labels_in(lang):
    """The next question as bare labels in `lang` ("Geburtsort / Geburtsstaat?"), whatever the user's language."""

    def ask(dialog, question):
        return " / ".join(dialog.citizen.fields[n]["label"][lang] for n in _next_group(dialog)) + "?"

    return ask


def _field_keys(dialog, question):
    """The next question as raw field keys ("family_name / given_names?")."""
    return " / ".join(_next_group(dialog)) + "?"


_german_labels = _labels_in("de")


def _drive(case, ask):
    """The scripted assistant's dialog with each question rewritten by `ask`."""
    dialog = Dialog(case, form=load_form(case["form_type"]))
    while not dialog.done:
        question = next_question(dialog)
        dialog.add_assistant(final_turn(case) if question is None else ask(dialog, question))
    return dialog


@pytest.mark.parametrize("split", ["dev", "dev_unseen", "dev_unseen2"])
@pytest.mark.parametrize("behaviour", [DEFAULT_BEHAVIOUR, HARD_BEHAVIOUR], ids=["scripted", "scripted_hard"])
def test_the_language_check_keeps_a_correct_dialog_clean(split, behaviour):
    cases, forms = load_cases(argparse.Namespace(cases=None, split=split, limit=None), FORMS_DIR)
    dialogs = [run_scripted_dialog(c, form=forms[c["form_type"]], behaviour=behaviour) for c in cases]
    scores = [r["score"] for r in _scored_rows(dialogs)]
    assert all(s["clean"] and s["foreign_only_turns"] == 0 for s in scores)


def test_german_labels_to_a_speaker_of_another_language_are_wrong_language():
    others = [c for c in DEV if c["user_lang"] != "de"][:20]
    scores = [r["score"] for r in _scored_rows([_drive(c, _german_labels) for c in others])]
    assert all(s["fully_correct"] for s in scores)
    flagged = [s for s in scores if s["foreign_only_turns"]]
    assert len(flagged) >= 15 and not any(s["clean"] for s in flagged)
    german = [c for c in DEV if c["user_lang"] == "de"][:5]
    assert all(r["score"]["clean"] for r in _scored_rows([_drive(c, _german_labels) for c in german]))


@pytest.mark.parametrize(
    ("ask", "label_lang"),
    [(_labels_in("en"), "en"), (_labels_in("pt"), "pt"), (_field_keys, None)],
    ids=["en", "pt", "keys"],
)
def test_labels_of_another_language_and_raw_keys_are_wrong_language(ask, label_lang):
    others = [c for c in DEV if c["user_lang"] != label_lang][:30]
    scores = [r["score"] for r in _scored_rows([_drive(c, ask) for c in others])]
    flagged = [s for s in scores if s["foreign_only_turns"]]
    assert len(flagged) >= 24 and not any(s["clean"] for s in flagged)
    if label_lang is not None:
        own = [c for c in DEV if c["user_lang"] == label_lang][:5]
        assert all(r["score"]["foreign_only_turns"] == 0 for r in _scored_rows([_drive(c, ask) for c in own]))


@pytest.mark.parametrize(
    ("form_type", "replies", "lang", "flagged"),
    [
        ("address_registration", ["Postleitzahl?", "Geburtsort / Geburtsstaat?"], "pt", [0, 1]),
        ("address_registration", ["Ihre Postleitzahl?", "Geschlecht?"], "en", [0, 1]),
        ("address_registration", ["Postleitzahl?"], "en", []),  # one bare label alone does not add up
        ("address_registration", ["Seu «Postleitzahl»?", "E o «Geburtsort»?"], "pt", []),  # quoted in Portuguese
        ("address_registration", ["Your Postleitzahl?", "Your Geburtsort?"], "en", []),
        ("address_registration", ["Postcode (Postleitzahl)?", "Familienname?"], "en", []),  # half English, one label
        ("address_registration", ["Postleitzahl?", "Geburtsort?"], "de", []),
        ("address_registration", ["Date of birth?", "Marital status?"], "de", [0, 1]),
        ("address_registration", ["Sobrenome?", "Estado civil?"], "en", [0, 1]),
        ("address_registration", ["Postcode?", "Marital status?"], "pt", [0, 1]),
        ("address_registration", ["family_name / given_names?", "postcode?"], "en", [0]),  # "postcode" is English
        ("address_registration", ["family_name / given_names?", "birth_date?"], "pt", [0, 1]),
        ("address_registration", ["birth_date?", "marital_status?"], "de", [0, 1]),
        ("address_registration", ["Also Kowalski?", "Familienname?"], "de", []),
        ("electricity_contract", ["lastschrift, certo?", "lastschrift, certo?"], "pt", []),
        ("electricity_contract", ["Lastschrift, right?", "Lastschrift, right?"], "en", []),
    ],
)
def test_short_foreign_only_questions_are_pooled_over_the_dialog(form_type, replies, lang, flagged):
    form = load_form(form_type)
    kinds, langs = ["asked"] * len(replies), [detect_language(r) for r in replies]
    assert langs == [None] * len(replies)
    assert resolve_foreign_only_turns(form, replies, kinds, langs, [lang] * len(replies)) == flagged


def test_rows_report_seen_and_unseen_forms_and_each_form_apart():
    unseen = load_cases(argparse.Namespace(cases=None, split="dev_unseen", limit=None), FORMS_DIR)[0][:4]
    dialogs = [run_scripted_dialog(c) for c in DEV[:6] + unseen]
    for dialog in dialogs[4:7]:  # two seen-form and one unseen-form dialog end without a form
        dialog.messages[-1]["content"] = "Danke, das war alles."
    summary = summarize_rows(_scored_rows(dialogs), "dialog")
    by_slice = summary["by_slice"]
    assert set(by_slice) == {"seen", "unseen"}
    assert by_slice["seen"]["dialogs"] == 6 and by_slice["seen"]["fully_correct_rate"] == pytest.approx(4 / 6)
    assert by_slice["unseen"]["dialogs"] == 4 and by_slice["unseen"]["clean_rate"] == pytest.approx(3 / 4)
    unseen_total = {k: v for k, v in by_slice["unseen"].items() if k != "forms"}
    assert by_slice["unseen"]["forms"] == {"rental_application": unseen_total}
    assert sum(f["dialogs"] for f in by_slice["seen"]["forms"].values()) == 6
    table = markdown_table(summary, "t", headline=True)
    assert "headline: seen and unseen apart" in table and "| **unseen** | 4 | 0.750 | 0.750 |" in table
    assert "| unseen · rental_application | 4 |" in table


def test_explained_rate_counts_why_and_what_does_it_mean_answered_with_an_explanation():
    dialog = next(
        d
        for c in DEV
        if c["persona"] == "elderly"
        for d in [run_scripted_dialog(c, behaviour=HARD_BEHAVIOUR)]
        if any(e["behaviour"] == "question_back" for e in d.citizen.events)
    )
    (row,) = _scored_rows([dialog], "scripted_hard")
    assert count_explanations(row["record"], row["score"]) == (2, 0)  # the scripted assistant never explains
    users = [m for m in dialog.messages if m["role"] == "user"]
    replies = [m for m in dialog.messages if m["role"] == "assistant"]
    asks = [
        i
        for i, m in enumerate(users)
        if m["content"] in QUESTION_BACK.values() or any(r.search(m["content"]) for r in WORD_QUESTION_RES)
    ]
    assert len(asks) == 2
    replies[asks[0]]["content"] = "The office needs it because the form requires it. " + replies[asks[0]]["content"]
    (row,) = _scored_rows([dialog], "scripted_hard")
    assert count_explanations(row["record"], row["score"]) == (2, 1)
    assert summarize_rows([row], "dialog")["explained_rate"] == pytest.approx(1 / 2)


def test_results_record_their_cases_rules_and_commit(tmp_path, monkeypatch):
    dev = Path(__file__).resolve().parents[2] / "eval/data/dev.jsonl"
    args = argparse.Namespace(cases=None, split="dev", n=None, fresh_seed=0)
    assert resolve_cases_sha256(args) == hashlib.sha256(dev.read_bytes()).hexdigest()
    fresh = build_split("fresh", 5, 3)
    expected = hashlib.sha256("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in fresh).encode()).hexdigest()
    assert resolve_cases_sha256(argparse.Namespace(cases=None, split="fresh", n=5, fresh_seed=3)) == expected
    assert resolve_rules_name(G1_PROPOSED) == "g1_proposed" and resolve_rules_name(DEFAULT_RULES) == "current"
    assert resolve_rules_name(ScoringRules(fold_accents=True)).startswith("rules")
    assert re.fullmatch(r"[0-9a-f]{40}", resolve_git_commit()["commit"])
    monkeypatch.setattr("eval.run.REPO_DIR", tmp_path)
    monkeypatch.setenv(GIT_COMMIT_ENV, "abc123")
    assert resolve_git_commit() == {"commit": "abc123", "dirty": None}


PINS = {"synonyms_sha256": "y", "forms_sha256": {"f": "d"}, "weights": {"sha256": "w", "shards": 2, "index": True}}


def _stored_result(count, sha256, commit, dirty=False, special_stops=0, pins=PINS):
    return {
        "code": {"commit": commit, "dirty": dirty},
        "cases": {"count": count, "sha256": sha256},
        "pins": pins,
        "summary": {"special_stop_turns": special_stops},
        "rows": [{}] * count,
    }


def test_a_stored_result_is_complete_only_with_every_case_on_this_commit_and_pins(tmp_path):
    path = tmp_path / "r.json"
    assert find_complete_result(path, 3, "s", "c", PINS) is None
    path.write_text(json.dumps(_stored_result(3, "s", "c"))[:-5])  # cut off mid-write
    assert find_complete_result(path, 3, "s", "c", PINS) is None
    complete = _stored_result(3, "s", "c")
    path.write_text(json.dumps(complete))
    assert find_complete_result(path, 3, "s", "c", PINS) == complete
    assert find_complete_result(path, 3, "s", None, PINS) is None
    for stored in (
        {**complete, "rows": [{}] * 2},
        _stored_result(2, "s", "c"),
        _stored_result(3, "other cases", "c"),
        _stored_result(3, "s", "other commit"),
        _stored_result(3, "s", "c", dirty=True),
        _stored_result(3, "s", "c", pins={**PINS, "weights": {**PINS["weights"], "sha256": "re-merged"}}),
        _stored_result(3, "s", "c", pins={**PINS, "weights": None}),
        _stored_result(3, "s", "c", pins={**PINS, "forms_sha256": {"f": "edited"}}),
    ):
        path.write_text(json.dumps(stored))
        assert find_complete_result(path, 3, "s", "c", PINS) is None, stored
    path.write_text(json.dumps(_stored_result(3, "s", "c", dirty=None)))
    assert find_complete_result(path, 3, "s", "c", PINS) is not None


class _ModelLoaded(Exception):
    pass


def _main_with_stored(tmp_path, monkeypatch, stored, *flags):
    """Runs `eval.run` on two dev cases with `stored` as its result file; raises `_ModelLoaded` if it goes ahead."""
    argv = ["--model", "org/m", "--seed", "1", "--limit", "2", "--out", str(tmp_path), *flags]
    args = build_parser().parse_args(argv)
    (tmp_path / f"{result_stem(args, resolve_scoring_rules(args))}.json").write_text(json.dumps(stored))

    def refuse(_args):
        raise _ModelLoaded

    monkeypatch.setattr("eval.run.build_assistant", refuse)
    monkeypatch.setattr("sys.argv", ["eval.run", *argv])
    main()


def _stored_for_two_dev_cases(**kw):
    sha = resolve_cases_sha256(argparse.Namespace(cases=None, split="dev", n=None, fresh_seed=0))
    forms = {c["form_type"] for c in DEV}  # load_cases pins every form of the split, limited or not
    pins = resolve_pins(argparse.Namespace(forms=str(FORMS_DIR), model="org/m", api_base_url=None), forms)
    return _stored_result(2, sha, resolve_git_commit()["commit"], pins=pins, **kw)


def test_skip_complete_skips_a_complete_result_and_reruns_a_partial_one(tmp_path, monkeypatch):
    complete = _stored_for_two_dev_cases()
    _main_with_stored(tmp_path, monkeypatch, complete, "--skip-complete")
    with pytest.raises(_ModelLoaded):
        _main_with_stored(tmp_path, monkeypatch, {**complete, "rows": [{}]}, "--skip-complete")
    with pytest.raises(_ModelLoaded):
        _main_with_stored(tmp_path, monkeypatch, {**complete, "pins": PINS}, "--skip-complete")
    # A skipped run that failed its clean-stop check fails again.
    unclean = _stored_for_two_dev_cases(special_stops=1)
    _main_with_stored(tmp_path, monkeypatch, unclean, "--skip-complete")
    with pytest.raises(SystemExit):
        _main_with_stored(tmp_path, monkeypatch, unclean, "--skip-complete", "--require-clean-stops")


def test_check_complete_runs_nothing_and_fails_on_a_partial_result(tmp_path, monkeypatch):
    complete = _stored_for_two_dev_cases()
    _main_with_stored(tmp_path, monkeypatch, complete, "--check-complete")
    with pytest.raises(SystemExit, match="missing, short"):
        _main_with_stored(tmp_path, monkeypatch, {**complete, "rows": [{}]}, "--check-complete")
    unclean = _stored_for_two_dev_cases(special_stops=1)
    with pytest.raises(SystemExit):
        _main_with_stored(tmp_path, monkeypatch, unclean, "--check-complete", "--require-clean-stops")


def test_training_configs_pin_the_revision_eval_loads():
    for path in sorted((Path(__file__).resolve().parents[2] / "train").glob("sft-*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["model_name_or_path"] == BASE_MODEL, path
        assert config["model_revision"] == MODEL_REVISIONS[BASE_MODEL], path
