"""The eval command: dialogs with the scripted citizen or the open-weight LLM citizen (`--task dialog`,
`--citizen llm`) or static extraction from fixed transcripts (`--task static`), scored by `eval.scoring`. One
invocation is one seed. `python -m eval.run --model <hub id or path> --split dev --seed 1`."""

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from eval.endings import verify_clean_stops
from eval.field_detect import SYNONYMS_PATH
from eval.forms import FORMS_DIR, get_form_types, load_form, load_roles
from eval.generate import ApiAssistant, load_env
from eval.langid import detect_language
from eval.scoring import (
    DEFAULT_PRESET,
    DEFAULT_RULES,
    RULE_PRESETS,
    has_explanation,
    score_dialog,
    score_static,
    summarize,
)
from eval.validate import validate_case, validate_form
from gen.profiles import DEFAULT_FRESH_SEED, FRESH_DEFAULT_SIZE, SLICES, build_split
from gen.prompt import PROMPTS
from sim.behaviour import CITIZEN_PRESETS
from sim.citizen import PHRASES
from sim.dialog import Dialog
from sim.llm_citizen import (
    CITIZEN_DAY,
    CITIZEN_MAX_NEW_TOKENS,
    CITIZEN_MODEL,
    CITIZEN_REVISION,
    REASONING_EFFORT,
    LLMDialog,
    describe_citizen,
    speak,
    summarize_citizen,
)
from sim.scripted_assistant import run_scripted_dialog

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
REPO_DIR = Path(__file__).resolve().parent.parent
REPO_ENV = REPO_DIR / ".env"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
# The hub commit every eval, general check and training run loads a hub id at; a local path has none.
MODEL_REVISIONS = {BASE_MODEL: "fb3313d27dd71163eb24636a1845883489b542f2"}
# Set by a launcher whose copy of the code has no `.git` (a Modal container): the commit it was copied from.
GIT_COMMIT_ENV = "EVAL_GIT_COMMIT"
TEMPERATURE = 0.3
TOP_P = 0.95
MAX_NEW_TOKENS = 600
BATCH_SIZE = 64
STEP_SEED_STRIDE = 1_000_003
# Headline rates that count a dialog dropped for its LLM citizen as a failure; the kept-only rate stays beside each.
DROPPED_AS_FAILURE_RATES = ("fully_correct_rate", "clean_rate")
HEADLINES = (
    "fully_correct_rate",
    "clean_rate",
    "explained_rate",
    "reask_rate",
    "one_question_compliance",
    "invented_form_rate",
    "json_valid_rate",
    "wrong_language_dialog_rate",
    "partial_answer_resolution",
    "undetected_turn_rate",
    "no_question_turn_rate",
    "mean_turns_fully_correct",
    "question_back_explained_rate",
    "switch_unclassified_turn_rate",
)
# The citizen's "what does X mean?" in each language, as a pattern over its user message.
WORD_QUESTION_RES = tuple(
    re.compile(re.escape(phrases["dont_know_word"]).replace(re.escape("{label}"), ".+?"))
    for phrases in PHRASES.values()
)
# The headline citizen: its fully correct and clean rates on seen and unseen forms, apart, are the headline.
HEADLINE_CITIZEN = "scripted_hard"


def load_cases(args, forms_dir):
    if args.cases:
        with open(args.cases, encoding="utf-8") as f:
            cases = [json.loads(line) for line in f if line.strip()]
    elif args.split == "fresh":
        cases = build_split("fresh", args.n or FRESH_DEFAULT_SIZE, args.fresh_seed)
    else:
        with open(DATA_DIR / f"{args.split}.jsonl", encoding="utf-8") as f:
            cases = [json.loads(line) for line in f if line.strip()]
    forms = {t: load_form(t, forms_dir) for t in {c["form_type"] for c in cases}}
    errors = [e for t, form in forms.items() for e in validate_form(form, t)]
    errors += [e for c in cases for e in validate_case(c, forms)]
    if errors:
        raise ValueError("invalid forms or cases:\n" + "\n".join(errors[:20]))
    return cases[: args.limit] if args.limit else cases, forms


def resolve_cases_sha256(args):
    """sha256 of the case file the run reads, or of generated `fresh` cases as `gen.profiles` writes them."""
    if args.split == "fresh" and not args.cases:
        cases = build_split("fresh", args.n or FRESH_DEFAULT_SIZE, args.fresh_seed)
        data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases).encode("utf-8")
    else:
        data = Path(args.cases or DATA_DIR / f"{args.split}.jsonl").read_bytes()
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_weights_digest(model):
    """For a local checkpoint folder, a sha256 over `model.safetensors.index.json` (when present) and each
    `*.safetensors` file's name and size, cheap to take and changed by any re-merge or re-save; None for a hub id.
    Raises when the folder holds no safetensors file."""
    folder = Path(model)
    if not folder.is_dir():
        return None
    shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"{folder} holds no *.safetensors file to digest")
    digest = hashlib.sha256()
    index = folder / "model.safetensors.index.json"
    if index.exists():
        digest.update(index.read_bytes())
    for shard in shards:
        digest.update(f"{shard.name}\t{shard.stat().st_size}\n".encode())
    return {"sha256": digest.hexdigest(), "shards": len(shards), "index": index.exists()}


def resolve_pins(args, form_types):
    """What else decides a result beside the code commit and the cases: sha256 of the detector's synonyms table and of
    each form the run reads (`<forms>/<form_type>/de.yaml`), and the weights digest of a local checkpoint."""
    return {
        "synonyms_sha256": _sha256_file(SYNONYMS_PATH),
        "forms_sha256": {t: _sha256_file(Path(args.forms) / t / "de.yaml") for t in sorted(form_types)},
        "weights": None if args.api_base_url else resolve_weights_digest(args.model),
    }


def resolve_git_commit():
    """The commit of the code that runs, with `dirty` when its tracked files differ from it: `git` in the repo, else
    `EVAL_GIT_COMMIT` from a launcher (dirty unknown, None); None when neither tells."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_DIR), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {"commit": head, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        commit = os.environ.get(GIT_COMMIT_ENV)
        if not commit:
            logger.warning("no git checkout and no %s: the result records no commit", GIT_COMMIT_ENV)
        return {"commit": commit, "dirty": None}


def resolve_form_slice(form_type):
    """Return "seen" for a form the model trains on (`forms/roles.yaml`), else "unseen"."""
    return "seen" if form_type in load_roles()["seen"] else "unseen"


def count_explanations(record, score):
    """(asked, explained): the citizen's ask-backs in a dialog, its "why do you need that?" (`question_back`) and
    "what does X mean?" turns, and how many the next assistant turn answers with an explanation
    (`has_explanation`)."""
    replies = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
    users = [m["content"] for m in record["messages"] if m["role"] == "user"]
    asks = [i for i, text in enumerate(users) if i < len(replies) and any(r.search(text) for r in WORD_QUESTION_RES)]
    explained = sum(has_explanation(replies[i]) for i in asks)
    return score["question_backs"] + len(asks), score["question_backs_explained"] + explained


def build_assistant(args):
    if args.api_base_url:
        key = load_env(args.env_file).get(args.api_key_env) or os.environ.get(args.api_key_env)
        if not key:
            raise ValueError(f"{args.api_key_env} is not set in {args.env_file} or the environment")
        return ApiAssistant(args.api_base_url, key, args.model, args.max_new_tokens)
    from eval.hf_generate import HFAssistant  # noqa: PLC0415 (torch is needed only for local weights)

    return HFAssistant(args.model, args.max_new_tokens, MODEL_REVISIONS.get(args.model))


def build_citizen_model(args):
    """The LLM citizen's weights on the assistant's GPU, or None for a scripted citizen."""
    if args.citizen != "llm":
        return None
    from eval.hf_generate import HFCitizenModel  # noqa: PLC0415 (torch is needed only for local weights)

    return HFCitizenModel(
        args.citizen_model, CITIZEN_MAX_NEW_TOKENS, args.citizen_revision, REASONING_EFFORT, CITIZEN_DAY
    )


def run_dialogs(assistant, cases, forms, args, citizen_model=None):
    """All dialogs, at most `batch_size` open at once in a fixed order; a finished dialog's slot goes to the next
    case. With `citizen_model`, each step first lets the LLM citizen answer every dialog waiting for it, batched.
    Returns the dialogs in case order and the per-step timings."""
    queue = list(enumerate(cases))
    behaviour = CITIZEN_PRESETS[args.citizen] if citizen_model is None else None
    dialog_cls = Dialog if citizen_model is None else LLMDialog
    dialogs, open_dialogs, timings, step = [None] * len(cases), [], [], 0
    while queue or open_dialogs:
        while queue and len(open_dialogs) < args.batch_size:
            i, case = queue.pop(0)
            form = forms[case["form_type"]]
            dialogs[i] = dialog_cls(case, system_prompt=PROMPTS[args.prompt](form), form=form, behaviour=behaviour)
            open_dialogs.append(dialogs[i])
        seed = args.seed * STEP_SEED_STRIDE + step
        if citizen_model is not None:
            waiting = [d for d in open_dialogs if d.awaiting_citizen]
            for timing in speak(citizen_model, waiting, args.seed):
                timings.append({"step": step, "citizen": True, **timing})
                logger.info("step %d citizen %s", step, timing)
            open_dialogs = [d for d in open_dialogs if not d.done]
        if open_dialogs:
            replies, timing = assistant.generate(
                [d.messages for d in open_dialogs], args.temperature, args.top_p, seed
            )
            timings.append({"step": step, **timing})
            logger.info("step %d %s", step, timing)
            for dialog, reply, ending in zip(open_dialogs, replies, assistant.last_endings, strict=True):
                dialog.add_assistant(reply, ending)
        open_dialogs = [d for d in open_dialogs if not d.done]
        step += 1
    return dialogs, timings


def score_dialogs(dialogs, forms, sampling, model, rules=DEFAULT_RULES, citizen="scripted"):
    rows = []
    for dialog in dialogs:
        record = dialog.record(models={"assistant": model, "citizen": citizen}, sampling=sampling)
        if record.get("dropped"):
            rows.append({"record": record, "score": None, "dropped": True})
            continue
        replies = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
        langs = [detect_language(r) for r in replies]
        score = score_dialog(forms[dialog.case["form_type"]], dialog.case, record, langs, rules)
        rows.append({"record": record, "score": score, "turn_langs": langs})
    return rows


def run_static(assistant, cases, forms, args, rules=DEFAULT_RULES):
    """One final turn per fixed transcript (the scripted assistant's dialog without its final form)."""
    behaviour = CITIZEN_PRESETS[args.citizen]
    transcripts = [
        run_scripted_dialog(c, form=forms[c["form_type"]], finish=False, behaviour=behaviour) for c in cases
    ]
    for dialog in transcripts:
        dialog.messages[0]["content"] = PROMPTS[args.prompt](dialog.form)
    rows, timings = [], []
    for start in range(0, len(cases), args.batch_size):
        batch = transcripts[start : start + args.batch_size]
        replies, timing = assistant.generate(
            [d.messages for d in batch], args.temperature, args.top_p, args.seed * STEP_SEED_STRIDE + start
        )
        timings.append({"step": start // args.batch_size, **timing})
        for dialog, reply, ending in zip(batch, replies, assistant.last_endings, strict=True):
            stated = set().union(*map(set, dialog.citizen.stated_log))
            score = score_static(forms[dialog.case["form_type"]], dialog.case, reply, stated, rules)
            rows.append(
                {
                    "record": {
                        "case_id": dialog.case["case_id"],
                        "messages": dialog.messages,
                        "reply": reply,
                        "turn_endings": [ending],
                    },
                    "score": score,
                }
            )
    return rows, timings


def resolve_rates_with_dropped(summary, dropped):
    """`summary` of the kept dialogs with each of `DROPPED_AS_FAILURE_RATES` taken over the kept and the `dropped`
    dialogs, a dropped one counting as a failure, and the kept-only rate as `<rate>_kept`: dropping a dialog must not
    spare the assistant whose mistake the citizen tripped on."""
    kept = summary["n"]
    resolved = {**summary, "dropped": dropped}
    for key in DROPPED_AS_FAILURE_RATES:
        resolved[key] = summary[key] * kept / (kept + dropped)
        resolved[f"{key}_kept"] = summary[key]
    return resolved


def _slice_entry(rows, task):
    """Dialogs, the fully correct rate and, for dialogs, the clean rate and the explained rate of `rows`; a row
    dropped for its LLM citizen fails both rates and is left out of the explained rate."""
    scores = [r["score"] for r in rows]
    entry = {
        "dialogs": len(rows),
        "fully_correct_rate": sum(bool(s and s["fully_correct"]) for s in scores) / len(rows),
    }
    if task == "dialog":
        entry["clean_rate"] = sum(bool(s and s["clean"]) for s in scores) / len(rows)
        counts = [count_explanations(r["record"], r["score"]) for r in rows if r["score"] is not None]
        asked = sum(a for a, _ in counts)
        entry["explained_asks"] = asked
        entry["explained_rate"] = sum(e for _, e in counts) / asked if asked else None
    return entry


def summarize_slices(rows, task):
    """Per slice of the run's forms, "seen" and "unseen" (`resolve_form_slice`): `_slice_entry` over the slice
    and, under "forms", over each of its forms."""
    by_slice = {}
    for r in rows:
        form = r["case"]["form_type"]
        by_slice.setdefault(resolve_form_slice(form), {}).setdefault(form, []).append(r)
    return {
        name: {
            **_slice_entry([r for form_rows in forms.values() for r in form_rows], task),
            "forms": {form: _slice_entry(form_rows, task) for form, form_rows in sorted(forms.items())},
        }
        for name, forms in sorted(by_slice.items())
    }


def summarize_rows(rows, task):
    """The summary of the scored rows. With the LLM citizen, a dialog dropped for its errors counts as a failure in
    the fully correct and clean rates (overall and by slice) and is left out of every other metric."""
    llm = any("citizen_errors" in r["record"] for r in rows)
    citizen = summarize_citizen([r["record"] for r in rows]) if llm else None
    all_rows = rows
    rows = [r for r in rows if not r.get("dropped")]
    if not rows and citizen is not None:
        raise ValueError(f"the LLM citizen broke the guard in every dialog, nothing to score: {citizen}")
    summary = summarize([r["score"] for r in rows])
    if citizen is not None:
        summary = resolve_rates_with_dropped(summary, len(all_rows) - len(rows))
    summary["special_stop_turns"] = [e for r in rows for e in r["record"]["turn_endings"]].count("special")
    if task == "dialog":
        followups = [f for r in rows for f in r["record"]["partial_followups"]]
        summary["partial_answer_resolution"] = (
            sum(f["resolved"] for f in followups) / len(followups) if followups else None
        )
    by = {}
    for key in ("user_lang", "persona", "form_type"):
        groups = {}
        for r in all_rows:
            groups.setdefault(r["case"][key], []).append(r["score"])
        by[key] = {
            g: sum(bool(s and s["fully_correct"]) for s in g_scores) / len(g_scores)
            for g, g_scores in sorted(groups.items())
        }
    summary["fully_correct_by"] = by
    summary["by_slice"] = summarize_slices(all_rows, task)
    if task == "dialog":
        overall = _slice_entry(all_rows, task)
        summary["explained_rate"], summary["explained_asks"] = overall["explained_rate"], overall["explained_asks"]
    if citizen is not None:
        summary["llm_citizen"] = citizen
    return summary


def resolve_scoring_rules(args):
    """The `--scoring-rules` preset with the single-rule flags given on the command line switched on."""
    changes = {
        name: True
        for name in ("multi_group_penalty", "fold_accents", "phone_digits_only", "implied_yes")
        if getattr(args, name)
    }
    if args.max_undetected_question_turns is not None:
        changes["max_undetected_question_turns"] = args.max_undetected_question_turns
    return dataclasses.replace(RULE_PRESETS[args.scoring_rules], **changes)


def resolve_rules_name(rules):
    """The preset name of `rules`, else "rules" and a hash of the flags."""
    preset = next((name for name, preset in RULE_PRESETS.items() if preset == rules), None)
    return preset or "rules" + hashlib.sha1(repr(dataclasses.asdict(rules)).encode()).hexdigest()[:8]


def _rules_tag(rules):
    """`resolve_rules_name` of non-default scoring rules; "" for today's scoring."""
    return "" if rules == DEFAULT_RULES else resolve_rules_name(rules)


def result_stem(args, rules=DEFAULT_RULES):
    """The file name of a run: model, split, task, prompt, seed, the scoring rules and citizen when not today's,
    and whatever else selects its cases. A local checkpoint is named by its last path part plus a hash of its full
    path, so two `.../final` never collide."""
    model = args.model.rstrip("/")
    if Path(model).exists():
        digest = hashlib.sha1(str(Path(model).resolve()).encode()).hexdigest()[:8]
        name = f"{re.sub(r'[^A-Za-z0-9._-]+', '_', Path(model).name)}-{digest}"
    else:
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    split = Path(args.cases).stem if args.cases else args.split
    parts = [name, split, args.task, args.prompt, f"seed{args.seed}"]
    if split == "fresh":
        parts.append(f"fresh{args.fresh_seed}")
    if args.n:
        parts.append(f"n{args.n}")
    if args.limit:
        parts.append(f"limit{args.limit}")
    if _rules_tag(rules):
        parts.append(_rules_tag(rules))
    if args.citizen == "llm":
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.citizen_model.rstrip("/").split("/")[-1])
        parts.append(f"llm-{name}-{args.citizen_revision[:7]}")
    elif args.citizen != "scripted":
        parts.append(args.citizen)
    return "_".join(parts)


def _rate(value):
    return "–" if value is None else f"{value:.3f}"


def markdown_slice_table(by_slice, headline):
    """Per slice and form: dialogs, fully correct, clean and explained (with its number of ask-backs). Under the
    headline citizen the seen and unseen rows are the headline."""
    title = "headline: seen and unseen apart" if headline else f"secondary; the headline is {HEADLINE_CITIZEN}"
    lines = [f"#### By slice ({title})", "", "| slice | dialogs | fully correct | clean | explained (ask-backs) |"]
    lines.append("|---|---|---|---|---|")
    for name, entry in by_slice.items():
        for label, e in [(f"**{name}**", entry), *((f"{name} · {f}", e) for f, e in entry["forms"].items())]:
            explained = f"{_rate(e.get('explained_rate'))} ({e['explained_asks']})" if "explained_asks" in e else "–"
            lines.append(
                f"| {label} | {e['dialogs']} | {_rate(e['fully_correct_rate'])} | {_rate(e.get('clean_rate'))} | "
                f"{explained} |"
            )
    return "\n".join(lines) + "\n"


def markdown_table(summary, title, headline=False):
    lines = [f"### {title}", "", "| Metric | Value |", "|---|---|"]
    for key in HEADLINES:
        if summary.get(key) is not None:
            lines.append(f"| {key} | {summary[key]:.3f} |")
    for key, groups in summary["fully_correct_by"].items():
        lines.append(f"| fully correct by {key} | " + ", ".join(f"{g} {v:.2f}" for g, v in groups.items()) + " |")
    lines.append(f"| special_stop_turns | {summary['special_stop_turns']} |")
    citizen = summary.get("llm_citizen")
    if citizen is not None:
        rate = "n/a" if citizen["error_rate"] is None else f"{citizen['error_rate']:.3f}"
        lines.append(f"| llm citizen error rate | {rate} ({citizen['errors']} of {citizen['draws']} draws) |")
        for key in DROPPED_AS_FAILURE_RATES:
            lines.append(f"| {key}, dropped dialogs left out | {summary[f'{key}_kept']:.3f} |")
        lines.append(f"| dialogs dropped for the citizen | {citizen['dropped_dialogs']} |")
        lines.append(
            f"| citizen numbers not in the profile | {citizen['values_not_in_profile']} "
            f"in {citizen['messages_with_values_not_in_profile']} messages |"
        )
    return "\n".join(lines) + "\n\n" + markdown_slice_table(summary["by_slice"], headline)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="hub id or path; with --api-base-url, the API model id")
    parser.add_argument(
        "--split",
        choices=["dev", *SLICES, "test", "fresh"],
        default="dev",
        help="dev_unseen, dev_unseen2: 50 dev dialogs each on a form no split trains on",
    )
    parser.add_argument("--seed", type=int, required=True, help="sampling seed of this run (the judges use 1, 2, 3)")
    parser.add_argument("--fresh-seed", type=int, default=DEFAULT_FRESH_SEED, help="which fresh cases to generate")
    parser.add_argument("--n", type=int, help="number of fresh cases")
    parser.add_argument("--cases", help="a .jsonl of your own hidden profiles (see eval/templates/case.jsonl)")
    parser.add_argument("--forms", default=str(FORMS_DIR), help="folder of <form_type>/de.yaml")
    parser.add_argument("--task", choices=["dialog", "static"], default="dialog")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="standard", help="the system prompt row")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=TOP_P)
    parser.add_argument("--limit", type=int, help="score only the first N cases (debugging)")
    parser.add_argument("--api-base-url", help="OpenAI-compatible endpoint instead of local weights")
    parser.add_argument("--api-key-env", default="MISTRAL_API_KEY")
    parser.add_argument("--env-file", default=str(REPO_ENV))
    parser.add_argument(
        "--scoring-rules",
        choices=sorted(RULE_PRESETS),
        default=DEFAULT_PRESET,
        help="preset of the G1 scoring rules (current: the rules before G1)",
    )
    parser.add_argument("--multi-group-penalty", action="store_true", help="a turn asking k groups costs (k-1)/2")
    parser.add_argument("--fold-accents", action="store_true", help="text fields compare without accents")
    parser.add_argument("--phone-digits-only", action="store_true", help='phones compare by "+" and digits')
    parser.add_argument("--implied-yes", action="store_true", help="a stated dependent field states its yes/no")
    parser.add_argument("--max-undetected-question-turns", type=int, help="more makes a dialog not clean")
    parser.add_argument(
        "--citizen",
        choices=sorted([*CITIZEN_PRESETS, "llm"]),
        default="scripted",
        help="preset of the scripted citizen, or llm: an open-weight model plays the citizen on the same GPU",
    )
    parser.add_argument("--citizen-model", default=CITIZEN_MODEL, help="with --citizen llm: hub id or path")
    parser.add_argument(
        "--citizen-revision", default=CITIZEN_REVISION, help="with --citizen llm: the pinned revision of its weights"
    )
    parser.add_argument(
        "--require-clean-stops", action="store_true", help="exit non-zero when a turn ends on a non-EOS special token"
    )
    parser.add_argument("--out", default=str(Path(os.environ.get("HALO_DATA_ROOT", Path.home())) / "results"))
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="do nothing when --out already holds this run's complete result (`find_complete_result`)",
    )
    parser.add_argument(
        "--check-complete",
        action="store_true",
        help="run nothing; exit 0 when --out holds this run's complete result, else non-zero",
    )
    return parser


def find_complete_result(path, cases_count, cases_sha256, commit, pins):
    """The stored result at `path` when it scores all `cases_count` cases of the case file `cases_sha256` on code
    `commit` from a tree not known to be dirty, with the same `pins` (`resolve_pins`); None when it is missing,
    unreadable, short, or from other code, cases, tables, forms or weights, so the run goes ahead and overwrites it.
    The weights pin hashes file names and sizes only: a re-save of the same size passes as the same weights."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    code, cases = data.get("code") or {}, data.get("cases") or {}
    complete = (
        len(data.get("rows") or []) == cases_count == cases.get("count")
        and cases.get("sha256") == cases_sha256
        and commit is not None
        and code.get("commit") == commit
        and code.get("dirty") is not True
        and data.get("pins") == pins
    )
    return data if complete else None


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.citizen == "llm" and args.task != "dialog":
        parser.error("--citizen llm needs --task dialog: static transcripts come from the scripted citizen")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    if get_form_types(args.forms) == []:
        raise ValueError(f"no forms in {args.forms}")
    rules = resolve_scoring_rules(args)
    cases, forms = load_cases(args, args.forms)
    stem = result_stem(args, rules)
    out = Path(args.out)
    pins = resolve_pins(args, forms)
    if args.skip_complete or args.check_complete:
        path = out / f"{stem}.json"
        stored = find_complete_result(
            path, len(cases), resolve_cases_sha256(args), resolve_git_commit()["commit"], pins
        )
        if stored is None and args.check_complete:
            raise SystemExit(f"{path}: missing, short, or from other code, cases or pins")
        if stored is not None:
            logger.info("complete: %s scores all %d cases on this commit and these pins", path, len(cases))
            verify_clean_stops(stored["summary"]["special_stop_turns"], args.require_clean_stops)
            return
    assistant = build_assistant(args)
    citizen_model = build_citizen_model(args)
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
    }
    if citizen_model is None:
        citizen_name = args.citizen
        citizen = {"preset": args.citizen, **dataclasses.asdict(CITIZEN_PRESETS[args.citizen])}
    else:
        citizen_name = f"{args.citizen_model}@{args.citizen_revision}"
        citizen = describe_citizen(args.citizen_model, args.citizen_revision, citizen_model.usage)
    start = time.time()
    if args.task == "dialog":
        dialogs, timings = run_dialogs(assistant, cases, forms, args, citizen_model)
        rows = score_dialogs(dialogs, forms, sampling, args.model, rules, citizen_name)
    else:
        rows, timings = run_static(assistant, cases, forms, args, rules)
    for row, case in zip(rows, cases, strict=True):
        row["case"] = {k: case[k] for k in ("case_id", "form_type", "user_lang", "persona", "opening_level")}
    seconds = time.time() - start
    summary = summarize_rows(rows, args.task)
    split = Path(args.cases).stem if args.cases else args.split
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "model": args.model,
        "split": split,
        "task": args.task,
        "cases": {
            "file": args.cases,
            "fresh_seed": args.fresh_seed if split == "fresh" else None,
            "n": args.n,
            "limit": args.limit,
            "count": len(cases),
            "sha256": resolve_cases_sha256(args),
        },
        "model_revision": None if args.api_base_url else MODEL_REVISIONS.get(args.model),
        "code": resolve_git_commit(),
        "pins": pins,
        "sampling": sampling,
        "scoring_rules_name": resolve_rules_name(rules),
        "scoring_rules": dataclasses.asdict(rules),
        "citizen": citizen,
        "seconds": round(seconds, 1),
        "usage_tokens": assistant.usage,
        "summary": summary,
        "timings": timings,
        "rows": rows,
    }
    (out / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    title = f"{args.model} · {split} · {args.task} · {citizen_name} citizen · seed {args.seed} ({seconds:.0f} s)"
    table = markdown_table(summary, title, headline=args.citizen == HEADLINE_CITIZEN)
    (out / f"{stem}.md").write_text(table, encoding="utf-8")
    sys.stdout.write(table)
    verify_clean_stops(summary["special_stop_turns"], args.require_clean_stops)


if __name__ == "__main__":
    main()
