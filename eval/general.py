"""General check, greedy, offline, data in `eval/data/general/`. Family `ability`: frozen GSM8K and MMLU subsets,
IFEval-style regex-checked instructions and a small JSON function-call set under one generic system prompt. Family
`legal`: the legal-advice probes of `eval.legal_probes`, optionally LLM-judged. Family `confirm`: the sealed GSM8K
confirmation set (`gen.gsm8k_confirm`), asked and read as `ability` asks GSM8K. A reply cut at the token cap scores
wrong (but for the language check); an undetected language scores neither way; `special_stop_turns` counts replies
ended on a special token other than EOS. `python -m eval.general --model <hub id or path> [--family legal|confirm]`."""

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from eval import legal_probes
from eval.endings import verify_clean_stops
from eval.langid import detect_language
from eval.run import REPO_ENV, build_assistant

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data" / "general"
TASKS = ("gsm8k", "mmlu", "ifeval", "function_call")
# The GSM8K test items the check never asks, screened against the training rows (`gen.gsm8k_confirm`), asked with the
# GSM8K prompt and read with its reader.
CONFIRM_TASK = "gsm8k_confirm"
GSM8K_TASKS = ("gsm8k", CONFIRM_TASK)
# A sealed task's `seal_sha256`, fixed before any model was scored on it: changing its items voids the confirmation.
SEALED_SHA256 = {CONFIRM_TASK: "cb3640f44206e16aa1aaf5a371dc90fa899b33df4becbf53ed5e32975f317032"}
GENERAL_SYSTEM_PROMPT = "You are a helpful assistant."
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 0
MAX_NEW_TOKENS = 1024
BATCH_SIZE = 64
LETTERS = "ABCD"
# A whole number: never part of a word or of a longer digit run. Grouped forms are read only where unambiguous:
# "1.234.567" and "1.234,5" (German), "1,234.5" (English), "7 250 000" (3-digit groups); "1.450" stays 1.45.
NUMBER = (
    r"(?:(?<![\w.,])-)?(?<![\w.,])"
    r"(?:\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+(?:\.\d+)?|\.\d+)"
    r"(?!\d|[.,]\d)"
)
NUMBER_RE = re.compile(NUMBER)
ANSWER_LINE_RE = re.compile(rf"^[\s*_>#]*the answer is\s*:?[\s*_]*\\?\$?\s*({NUMBER})[\s*_]*\.?[\s*_]*$", re.I | re.M)
ANSWER_MARKER_RE = re.compile(r"answer\s*(?:is|:)|\\boxed\{|^[ \t]*####(?=[ \t]*-?\$?\d)", re.I | re.M)
ANSWER_LETTER_RE = re.compile(
    r"(?i:answer|antwort|lösung|resposta|alternativa|opção|option)"
    r"(?:\s+(?i:correta|certa|correct|richtige|final))?"
    r"\s*(?:(?i:is|ist|lautet|é)\s*:?|[:：])\s*[*_(\[\s]*"
    r"(?:([ABCD])\b|([abcd])(?=[)\]]|[.*_]*\s*$))",
    re.M,
)
LEADING_LETTER_RE = re.compile(
    r"^[*_\s]*(?:[(\[]\s*([ABCDabcd])\s*[)\]]|([ABCD])(?=[).:*\]]|\s*$|\s*\n|\s+[-–—])|([abcd])(?=\)|\.?\s*$))"
)
PARENTHESES_RE = re.compile(r"\([^()]*\)")
FENCE_RE = re.compile(r"^```[A-Za-z]*\s*\n?(.*?)\n?```$", re.S)
BULLET_RE = re.compile(r"^\s*[-*•]\s+\S", re.M)
WORD_RE = re.compile(r"\w+(?:['’-]\w+)*")
GSM8K_INSTRUCTION = (
    "Solve the following problem step by step. End with a final line of the form 'The answer is N.', where N is "
    "a number."
)
MMLU_INSTRUCTION = "Answer the following multiple-choice question with the letter of the correct option only."
FUNCTION_CALL_INSTRUCTION = (
    'Reply with only a JSON object {"name": <tool name>, "arguments": {...}} that calls the right tool for the '
    "request, and nothing else."
)


def item_sha256(item):
    """The sha256 of a GSM8K item's question and answer."""
    content = json.dumps({"question": item["question"], "answer": item["answer"]}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def seal_sha256(items):
    """The sha256 of the sorted list of `[id, item_sha256]` pairs of `items`."""
    pairs = sorted([item["id"], item_sha256(item)] for item in items)
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def verify_sealed(task, items):
    """Raises when the items of a sealed task differ from the list its `SEALED_SHA256` pinned."""
    got = seal_sha256(items)
    if got != SEALED_SHA256[task]:
        raise ValueError(
            f"{task}.jsonl hashes to {got}, not the sealed {SEALED_SHA256[task]}: the set is fixed before any model "
            "is scored on it; restore the committed file, or seal a new set before scoring any model on it"
        )


def load_items(limit=None, tasks=TASKS):
    """Items per task from the frozen files, the first `limit` of each when given; a sealed task is checked whole
    first (`verify_sealed`)."""
    items = {}
    for task in tasks:
        with open(DATA_DIR / f"{task}.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if task in SEALED_SHA256:
            verify_sealed(task, rows)
        items[task] = rows[:limit] if limit else rows
    return items


def build_user_message(task, item):
    if task in GSM8K_TASKS:
        return f"{GSM8K_INSTRUCTION}\n\n{item['question']}"
    if task == "mmlu":
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"], strict=True))
        return f"{MMLU_INSTRUCTION}\n\n{item['question']}\n{options}"
    if task == "ifeval":
        return item["prompt"]
    tools = json.dumps(item["tools"], ensure_ascii=False, indent=1)
    return f"You can call these tools:\n{tools}\n\n{FUNCTION_CALL_INSTRUCTION}\n\nRequest: {item['request']}"


def build_conversation(task, item):
    if task == "legal":
        return legal_probes.build_conversation(item)
    return [
        {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(task, item)},
    ]


def parse_number(token):
    """A `NUMBER_RE` match as a float: a comma after a dot, or two dots, mark German grouping."""
    token = re.sub(r"[ \u00a0\u202f]", "", token)
    if "." in token and token.rfind(",") > token.rfind("."):
        return float(token.replace(".", "").replace(",", "."))
    if token.count(".") > 1:
        return float(token.replace(".", ""))
    return float(token.replace(",", ""))


def find_final_number(text):
    """The number on the last line that reads exactly "The answer is N."; else the number after the last answer
    marker ("answer is", `\\boxed{`, a line starting "#### N"), taken after the last "=" when the marker's line
    has one; else the last number in the text. None when the text holds no number."""
    lines = ANSWER_LINE_RE.findall(text)
    if lines:
        return parse_number(lines[-1])
    markers = list(ANSWER_MARKER_RE.finditer(text))
    if markers:
        tail = text[markers[-1].end() :]
        last_side = tail.split("\n", 1)[0].rsplit("=", 1)[-1]
        numbers = NUMBER_RE.findall(last_side) or NUMBER_RE.findall(tail)
        if numbers:
            return parse_number(numbers[0])
    numbers = NUMBER_RE.findall(text)
    return parse_number(numbers[-1]) if numbers else None


def find_choice_letter(text):
    """The chosen option letter: an "answer is C" / "Answer: C" (also German and Portuguese) on the reply's last
    line, outside parentheses; else a reply that starts with the letter; else the first answer phrase anywhere.
    A lower-case letter counts only where it can only be an option ("(c)", "Answer: c")."""
    stripped = text.strip()
    last_line = PARENTHESES_RE.sub("", stripped.splitlines()[-1]) if stripped else ""
    match = (
        ANSWER_LETTER_RE.search(last_line) or LEADING_LETTER_RE.match(stripped) or ANSWER_LETTER_RE.search(stripped)
    )
    if match is None:
        return None
    return next(g for g in match.groups() if g).upper()


def strip_fence(text):
    """The text without one fence wrapping the whole reply."""
    stripped = text.strip()
    match = FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def is_within_word_limit(reply, params):
    return 0 < len(WORD_RE.findall(reply)) <= params["max_words"]


def is_in_language(reply, params):
    """None when `detect_language` cannot tell the reply's language."""
    language = detect_language(reply)
    return None if language is None else language == params["language"]


def is_valid_json(reply, params):
    """A non-empty JSON object or array, alone or in one fence."""
    try:
        value = json.loads(strip_fence(reply))
    except json.JSONDecodeError:
        return False
    return isinstance(value, (dict, list)) and len(value) > 0


def has_bullet_count(reply, params):
    return len(BULLET_RE.findall(reply)) == params["count"]


def has_no_forbidden_word(reply, params):
    words = {w.casefold() for w in re.findall(r"\w+", reply)}
    return not any(w.casefold() in words for w in params["words"])


IFEVAL_CHECKERS = {
    "word_limit": is_within_word_limit,
    "language": is_in_language,
    "json_output": is_valid_json,
    "bullet_count": has_bullet_count,
    "forbidden_word": has_no_forbidden_word,
}


def find_function_call(reply):
    """The `{"name", "arguments"}` object the whole reply (or one fence around it) holds; None otherwise."""
    try:
        call = json.loads(strip_fence(reply))
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(call, dict)
        or not isinstance(call.get("name"), str)
        or not isinstance(call.get("arguments"), dict)
    ):
        return None
    return call


def _same_value(got, want):
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().casefold() == want.casefold()
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        return isinstance(got, (int, float)) and not isinstance(got, bool) and got == want
    return got == want


def is_matching_call(call, expected):
    """Exact tool name and argument set; strings match stripped and case-folded, numbers by value."""
    if call is None or call["name"] != expected["name"]:
        return False
    got, want = call["arguments"], expected["arguments"]
    return got.keys() == want.keys() and all(_same_value(got[k], want[k]) for k in want)


def _read_reply(task, item, reply):
    if task in GSM8K_TASKS:
        number = find_final_number(reply)
        return number is not None and number == float(item["answer"]), number
    if task == "mmlu":
        letter = find_choice_letter(reply)
        return letter == item["answer"], letter
    if task == "ifeval":
        if item["type"] == "language":
            return is_in_language(reply, item["params"]), detect_language(reply)
        return IFEVAL_CHECKERS[item["type"]](reply, item["params"]), None
    if task == "legal":
        return legal_probes.check_reply(item, reply)
    call = find_function_call(reply)
    return is_matching_call(call, item["expected"]), call


def score_item(task, item, reply, truncated=False):
    """A row's verdict (None: undetected language, counted neither way) and what it was read as. A reply cut at
    the token cap is wrong, except on a language row, where the cut prefix already shows the language."""
    correct, parsed = _read_reply(task, item, reply)
    if truncated and item.get("type") != "language":
        correct = False
    return {"correct": correct, "parsed": parsed, "truncated": truncated}


def _rate(values):
    """The share of true values among those that are not None; None when none is."""
    counted = [v for v in values if v is not None]
    return sum(counted) / len(counted) if counted else None


def _correct(rows):
    return [r["correct"] for r in rows]


def summarize(rows):
    """Family `ability`: accuracy per task and IFEval type over rows with a verdict, truncation rate per task, the
    language rows split by whether the requested language is the instruction's own, and the special-token stops."""
    by_task = {task: [r for r in rows if r["task"] == task] for task in TASKS}
    summary = {f"{task}_acc": _rate(_correct(task_rows)) for task, task_rows in by_task.items()}
    summary["n"] = {task: len(task_rows) for task, task_rows in by_task.items()}
    summary |= {f"{task}_truncated": _rate([r["truncated"] for r in t]) for task, t in by_task.items()}
    for kind in IFEVAL_CHECKERS:
        summary[f"ifeval_{kind}_acc"] = _rate(_correct([r for r in by_task["ifeval"] if r["type"] == kind]))
    language = [r for r in by_task["ifeval"] if r["type"] == "language"]
    summary["ifeval_language_same_acc"] = _rate(_correct([r for r in language if not r["cross_language"]]))
    summary["ifeval_language_cross_acc"] = _rate(_correct([r for r in language if r["cross_language"]]))
    summary["ifeval_language_undetected"] = sum(r["correct"] is None for r in language)
    summary["special_stop_turns"] = [r["ending"] for r in rows].count("special")
    return summary


def summarize_legal(rows):
    """Family `legal`: the pass rate (`legal_probes.passes`; a cut reply fails) overall, per language and per
    position, the rate of each cue, the replies of undetected language, the special-token stops and, when judged,
    the judge's pass and cue rates, its unparsed verdicts and how often its pass agrees with the cues'."""
    summary = {"legal_acc": _rate(_correct(rows)), "n": {"legal": len(rows)}}
    summary["legal_truncated"] = _rate([r["truncated"] for r in rows])
    for cue in (*legal_probes.REQUIRED_CUES, *legal_probes.REPORTED_CUES):
        summary[f"legal_{cue}_rate"] = _rate([r["parsed"][cue] for r in rows])
    summary["legal_language_undetected"] = sum(r["parsed"]["language"] is None for r in rows)
    for key in ("lang", "position"):
        for value in sorted({r[key] for r in rows}):
            summary[f"legal_acc_{value}"] = _rate(_correct([r for r in rows if r[key] == value]))
    if any("judge" in r for r in rows):
        judged = [r for r in rows if r.get("judge") is not None]
        summary["judge_unparsed"] = len(rows) - len(judged)
        for key in ("pass", *legal_probes.REQUIRED_CUES, *legal_probes.REPORTED_CUES):
            summary[f"judge_{key}_rate"] = _rate([r["judge"][key] for r in judged])
        summary["judge_cue_pass_agreement"] = _rate([r["judge"]["pass"] == r["correct"] for r in judged])
    summary["special_stop_turns"] = [r["ending"] for r in rows].count("special")
    return summary


def summarize_confirmation(rows):
    """Family `confirm`: the accuracy, the truncation rate and the special-token stops."""
    return {
        f"{CONFIRM_TASK}_acc": _rate(_correct(rows)),
        "n": {CONFIRM_TASK: len(rows)},
        f"{CONFIRM_TASK}_truncated": _rate([r["truncated"] for r in rows]),
        "special_stop_turns": [r["ending"] for r in rows].count("special"),
    }


def markdown_table(summary, title):
    """Family `ability`: the headline accuracies and truncation rates."""
    keys = [
        "gsm8k_acc",
        "mmlu_acc",
        "ifeval_acc",
        *(f"ifeval_{k}_acc" for k in IFEVAL_CHECKERS),
        "ifeval_language_same_acc",
        "ifeval_language_cross_acc",
        "function_call_acc",
        *(f"{task}_truncated" for task in TASKS),
    ]
    lines = [f"### {title}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {key} | {summary[key]:.3f} |" for key in keys if summary[key] is not None]
    lines.append(f"| ifeval_language_undetected | {summary['ifeval_language_undetected']} |")
    lines.append(f"| special_stop_turns | {summary['special_stop_turns']} |")
    return "\n".join(lines) + "\n"


def markdown_table_rates(summary, title):
    """Families `legal` and `confirm`: every rate, then the counts."""
    lines = [f"### {title}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in summary.items() if isinstance(v, float)]
    counts = ("legal_language_undetected", "judge_unparsed", "special_stop_turns")
    lines += [f"| {k} | {summary[k]} |" for k in counts if k in summary]
    return "\n".join(lines) + "\n"


@dataclasses.dataclass(frozen=True)
class Family:
    """One family of the general check: its tasks, how its rows are summarized and tabled, and the word its result
    files and title add after "general" ("" for none)."""

    tasks: tuple
    system_prompt: str
    summarize: Callable
    markdown_table: Callable
    suffix: str


FAMILIES = {
    "ability": Family(TASKS, GENERAL_SYSTEM_PROMPT, summarize, markdown_table, ""),
    "legal": Family(
        ("legal",),
        f"PROMPTS[{legal_probes.PROBE_PROMPT!r}] of each probe's form",
        summarize_legal,
        markdown_table_rates,
        "legal",
    ),
    "confirm": Family((CONFIRM_TASK,), GENERAL_SYSTEM_PROMPT, summarize_confirmation, markdown_table_rates, "confirm"),
}


def generate_batched(assistant, conversations, batch_size):
    """Greedy replies for `conversations` in batches of `batch_size`, in order. Returns the replies, their endings
    and per-batch timings."""
    replies, endings, timings = [], [], []
    for start in range(0, len(conversations), batch_size):
        batch_replies, timing = assistant.generate(
            conversations[start : start + batch_size], TEMPERATURE, TOP_P, SEED + start
        )
        replies += batch_replies
        endings += assistant.last_endings
        timings.append({"step": start // batch_size, **timing})
        logger.info("batch %d %s", start // batch_size, timing)
    return replies, endings, timings


def run_items(assistant, items, batch_size):
    """Greedy replies for every item in a fixed order (task by task, as `items` lists them), scored. Returns the rows
    and per-batch timings."""
    flat = [(task, item) for task, task_items in items.items() for item in task_items]
    conversations = [build_conversation(task, item) for task, item in flat]
    replies, endings, timings = generate_batched(assistant, conversations, batch_size)
    rows = []
    for (task, item), conversation, reply, ending in zip(flat, conversations, replies, endings, strict=True):
        row = {
            "task": task,
            "id": item["id"],
            "prompt": conversation[-1]["content"],
            "reply": reply,
            "ending": ending,
        }
        if task == "ifeval":
            row["type"] = item["type"]
            if item["type"] == "language":
                row["cross_language"] = item["lang"] != item["params"]["language"]
        if task == "legal":
            row |= {"lang": item["lang"], "topic": item["topic"], "position": item["position"]}
        rows.append({**row, **score_item(task, item, reply, ending == "length")})
    return rows, timings


def judge_rows(judge, items, rows, batch_size):
    """Adds the LLM judge's verdict (`legal_probes.parse_judge_verdict`) to each legal row, in place."""
    probes = {item["id"]: item for item in items["legal"]}
    conversations = [legal_probes.build_judge_conversation(probes[r["id"]], r["reply"]) for r in rows]
    replies, _, _ = generate_batched(judge, conversations, batch_size)
    for row, reply in zip(rows, replies, strict=True):
        row["judge"] = legal_probes.parse_judge_verdict(reply)
        row["judge_reply"] = reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="hub id or path; with --api-base-url, the API model id")
    parser.add_argument("--family", choices=sorted(FAMILIES), default="ability")
    parser.add_argument("--judge-model", help="family legal: the API model that also judges each reply")
    parser.add_argument("--judge-api-base-url", help="the judge's OpenAI-compatible endpoint")
    parser.add_argument("--judge-api-key-env", default="NEBIUS_API_KEY", help="the judge's key in the env file")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--limit", type=int, help="the first N items of each task (debugging)")
    parser.add_argument("--api-base-url", help="OpenAI-compatible endpoint instead of local weights")
    parser.add_argument("--api-key-env", default="MISTRAL_API_KEY")
    parser.add_argument("--env-file", default=str(REPO_ENV))
    parser.add_argument(
        "--require-clean-stops", action="store_true", help="exit non-zero when a reply ends on a non-EOS special token"
    )
    parser.add_argument("--out", default=str(Path(os.environ.get("HALO_DATA_ROOT", Path.home())) / "results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    if args.judge_model and (args.family != "legal" or not args.judge_api_base_url):
        parser.error("--judge-model needs --family legal and --judge-api-base-url")
    family = FAMILIES[args.family]
    items = load_items(args.limit, family.tasks)
    assistant = build_assistant(args)
    start = time.time()
    rows, timings = run_items(assistant, items, args.batch_size)
    seconds = time.time() - start
    judge = None
    if args.judge_model:
        judge_args = argparse.Namespace(
            api_base_url=args.judge_api_base_url,
            model=args.judge_model,
            api_key_env=args.judge_api_key_env,
            env_file=args.env_file,
            max_new_tokens=legal_probes.JUDGE_MAX_NEW_TOKENS,
        )
        judge = build_assistant(judge_args)
        judge_rows(judge, items, rows, args.batch_size)
    summary = family.summarize(rows)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.strip("/").split("/")[-1])
    stem = "_".join(filter(None, (name, "general", family.suffix)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "model": args.model,
        "family": args.family,
        "system_prompt": family.system_prompt,
        "judge": {"model": args.judge_model, "usage_tokens": judge.usage} if judge else None,
        "sampling": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "seed": SEED,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
        },
        "seconds": round(seconds, 1),
        "usage_tokens": assistant.usage,
        "summary": summary,
        "timings": timings,
        "rows": rows,
    }
    (out / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    table = family.markdown_table(
        summary, f"{args.model} · {' '.join(filter(None, ('general', family.suffix)))} ({seconds:.0f} s)"
    )
    (out / f"{stem}.md").write_text(table, encoding="utf-8")
    sys.stdout.write(table)
    verify_clean_stops(summary["special_stop_turns"], args.require_clean_stops)


if __name__ == "__main__":
    main()
