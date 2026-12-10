"""General rows for the skills fine-tuning cost (worked arithmetic, word and bullet limits, answering in another
language): GSM8K train problems with their gold solutions or the base model's own, and teacher answers to Aya
questions under a limit or a language instruction, each read back by the general check's own checkers and dropped when
it fails; no row overlaps a general-check item. `download --out DIR` (Halo image); `build --sources DIR --exclude
general_v2.jsonl --out FILE`; `distill-math --sources DIR --out FILE` (GPU), then `merge-math --skills --math --out`."""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.general import (
    BATCH_SIZE,
    GENERAL_SYSTEM_PROMPT,
    MAX_NEW_TOKENS,
    WORD_RE,
    build_conversation,
    find_final_number,
    generate_batched,
    has_bullet_count,
    is_within_word_limit,
    load_items,
)
from eval.generate import ApiAssistant, load_env
from eval.langid import detect_language
from eval.run import BASE_MODEL, MODEL_REVISIONS, build_assistant
from gen.general_check import load_sources, screen
from gen.general_rows import AYA, AYA_ANSWERS, AYA_LANGUAGES, AYA_REVISION, SAMPLE_SEED, check_texts
from gen.sft_data import NEBIUS_URL, REPO_ENV, TEACHER, TEACHER_TEMPERATURE, TOP_P, WORKERS, is_in_language
from sim.behaviour import LANGUAGE_NAMES

GSM8K_TRAIN_FILE = "main/train-00000-of-00001.parquet"  # at the revision `sources.yaml` pins for the check
PROMPT_LANGUAGES = {"en": "English", **AYA_LANGUAGES}
# A calculator annotation of a GSM8K solution ("48/2 = <<48/2=24>>24").
CALC_RE = re.compile(r"<<[^<>]*>>")
MAX_SOLUTION_WORDS = 150
# None: the bare problem. None of these shares three words with a check item (`test_general_skills`).
MATH_INSTRUCTIONS = (
    None,
    "Work through this step by step and finish with a line that gives the result.",
    "Show your reasoning briefly, then state the final number.",
    "Walk me through how you get the result.",
)
# Problems the base model is asked per distilled row wanted, so the ones it gets wrong still leave enough.
DISTILL_MARGIN = 1.25
WORD_LIMITS = (20, 25, 30, 40, 50, 60)
BULLET_COUNTS = (2, 3, 4, 5)
# A reply of a word or two meets any limit and teaches nothing about writing to one.
MIN_LIMITED_WORDS = 5
LIMIT_TEMPLATES = {
    "word_limit": {
        "en": (
            "Keep it short: a maximum of {n} words.",
            "Your reply should not exceed {n} words.",
            "Limit yourself to {n} words.",
        ),
        "de": (
            "Fasse dich kurz: maximal {n} Wörter.",
            "Deine Antwort darf {n} Wörter nicht überschreiten.",
            "Bleib bitte unter {n} Wörtern.",
        ),
        "pt": (
            "Seja breve: limite-se a {n} palavras.",
            "A resposta não deve ultrapassar {n} palavras.",
            "Não passe de {n} palavras.",
        ),
    },
    "bullets": {
        "en": (
            "Give your answer as {n} lines that each begin with '- '; nothing before or after them.",
            "Reply with {n} short points, one per line, each starting with '- '.",
        ),
        "de": (
            "Gliedere die Antwort in {n} Punkte, jede Zeile mit '- ' am Anfang, sonst nichts.",
            "Antworte in {n} Zeilen, die alle mit '- ' beginnen.",
        ),
        "pt": (
            "Organize a resposta em {n} itens, cada linha começando com '- ', sem texto extra.",
            "Responda em {n} linhas, todas iniciadas por '- '.",
        ),
    },
}
CROSS_TEMPLATES = {
    "en": ("Write back in {language}.", "Respond to me using {language}, please."),
    "de": ("Bitte schreib die Antwort auf {language}.", "Ich hätte die Antwort gern auf {language}."),
    "pt": ("Escreva a resposta em {language}, por favor.", "Quero a resposta em {language}."),
}
LIMIT_KINDS = tuple(LIMIT_TEMPLATES)
# Of the limited rows, the share given a word limit: word limits are what fine-tuning lost on the general check.
WORD_LIMIT_SHARE = 2 / 3
MIN_PROMPT_WORDS = 4
MAX_PROMPT_WORDS = 40
# Questions asked of the teacher per row wanted, so the ones it fails still leave enough.
CANDIDATE_MARGIN = 1.5
TEACHER_MAX_TOKENS = 800
TEMPLATE_AUTHOR = "an instruction from a template in gen/general_skills.py (written with an AI agent)"
AYA_CASE_RE = re.compile(r"^aya-(\w+)-(\d+)$")
TRANSLATE_PROMPT = "Translate this question into {language}. Reply with the translation only.\n\n{text}"


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download(out):
    """Writes `gsm8k_train.jsonl` (GSM8K's train split at the check's pinned revision, each row with its `index`)
    and `aya.jsonl` (the English, German and Portuguese Aya train records, `index` in the full split)."""
    import pyarrow.parquet as pq  # noqa: PLC0415 (exists only in the image)
    from datasets import load_dataset  # noqa: PLC0415 (exists only in the image)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 (exists only in the image)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = load_sources()["gsm8k"]
    path = hf_hub_download(spec["repo"], GSM8K_TRAIN_FILE, revision=spec["revision"], repo_type="dataset")
    _write_jsonl(out / "gsm8k_train.jsonl", [{"index": i, **r} for i, r in enumerate(pq.read_table(path).to_pylist())])
    aya = load_dataset(AYA, revision=AYA_REVISION, split="train")
    wanted = set(PROMPT_LANGUAGES.values())
    keys = ("inputs", "targets", "language", "annotation_type")
    _write_jsonl(
        out / "aya.jsonl",
        [{"index": i, **{k: r[k] for k in keys}} for i, r in enumerate(aya) if r["language"] in wanted],
    )


def split_solution(row):
    """(steps, gold) of a GSM8K train row: the solution before "####" and the gold answer without grouping commas."""
    steps, gold = row["answer"].rsplit("####", 1)
    return steps, gold.strip().replace(",", "")


def _gold_value(gold):
    try:
        return float(gold)
    except ValueError:
        return None


def build_math_row(row, instruction):
    """The row of a GSM8K train problem: its gold solution without calculator annotations, ending "The answer is
    N."; None when the solution runs past `MAX_SOLUTION_WORDS` or its final line does not read back as the gold
    number (`find_final_number`)."""
    steps, gold = split_solution(row)
    lines = [line.strip() for line in CALC_RE.sub("", steps).splitlines() if line.strip()]
    answer = "\n".join([*lines, f"The answer is {gold}."])
    value = _gold_value(gold)
    if value is None or len(answer.split()) > MAX_SOLUTION_WORDS or find_final_number(answer) != value:
        return None
    question = row["question"].strip()
    spec = load_sources()["gsm8k"]
    problem_author = "GSM8K train problem (human annotators)"
    return {
        "case_id": f"gsm8k-train-{row['index']}",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"{instruction}\n\n{question}" if instruction else question},
            {"role": "assistant", "content": answer},
        ],
        "lang": "en",
        "skill": "arithmetic",
        "gold": gold,
        "source": f"{spec['repo']}@{spec['revision']}:{GSM8K_TRAIN_FILE}",
        "generated_by": {
            "ai_generated": instruction is not None,
            "assistant_turns": "GSM8K train solution (human annotators), calculator notes removed, final line from "
            "a template",
            "user_turns": f"{problem_author}, plus {TEMPLATE_AUTHOR}" if instruction else problem_author,
            "served_by": f"{spec['repo']}@{spec['revision']}",
        },
    }


def screen_math(rows):
    """(positions of `rows` whose question overlaps a check item, exact copies of a GSM8K check question among
    them): near copies by `screen`, exact ones by whitespace- and case-folded equality."""
    folded = {" ".join(i["question"].casefold().split()) for i in load_items(tasks=("gsm8k",))["gsm8k"]}
    hits = set(screen([r["question"] for r in rows], check_texts()))
    exact = {k for k, r in enumerate(rows) if " ".join(r["question"].casefold().split()) in folded}
    return hits | exact, exact


def math_order(rows, excluded):
    """The positions of GSM8K train `rows` in a fixed shuffled order, without the `excluded` ones (`screen_math`)."""
    order = list(range(len(rows)))
    random.Random(f"{SAMPLE_SEED}/math").shuffle(order)
    return [k for k in order if k not in excluded]


def build_math_rows(rows, n, excluded):
    """`n` math rows from GSM8K train `rows` in `math_order`, skipping the problems `build_math_row` turns down;
    raises when fewer than `n` qualify."""
    chosen = []
    for k in math_order(rows, excluded):
        if len(chosen) == n:
            break
        instruction = random.Random(f"{SAMPLE_SEED}/math/{rows[k]['index']}").choice(MATH_INSTRUCTIONS)
        row = build_math_row(rows[k], instruction)
        if row:
            chosen.append(row)
    if len(chosen) < n:
        raise ValueError(f"only {len(chosen)} GSM8K train problems qualify; {n} requested")
    return chosen


def is_prompt_question(text):
    """An Aya input usable as a question: one line, ending on "?", of `MIN_PROMPT_WORDS` to `MAX_PROMPT_WORDS`."""
    text = text.strip()
    return "\n" not in text and text.endswith("?") and MIN_PROMPT_WORDS <= len(text.split()) <= MAX_PROMPT_WORDS


def used_aya_indices(exclude_files):
    """The Aya indices the rows of `exclude_files` already train on, from their `aya-<lang>-<index>` case ids."""
    used = set()
    for path in exclude_files:
        for row in _read_jsonl(path):
            match = AYA_CASE_RE.match(row["case_id"])
            if match:
                used.add(int(match.group(2)))
    return used


def prompt_pool(records, lang, used):
    """The Aya records of `lang` usable as questions (`is_prompt_question`), not among `used` and not overlapping
    a check item, in a fixed shuffled order."""
    pool = [r for r in records if r["language"] == PROMPT_LANGUAGES[lang] and r["index"] not in used]
    pool = [r for r in pool if is_prompt_question(r["inputs"])]
    hits = screen([r["inputs"] for r in pool], check_texts())
    pool = [r for k, r in enumerate(pool) if k not in hits]
    random.Random(f"{SAMPLE_SEED}/skills/{lang}").shuffle(pool)
    return pool


def _quota(n, keys):
    """`n` split over `keys` as evenly as possible, the first keys taking the remainder."""
    return {key: n // len(keys) + (k < n % len(keys)) for k, key in enumerate(keys)}


def task_groups(n_limit, n_cross):
    """{(kind, asked language, answer language): rows wanted}: `n_limit` limited rows spread over the languages (a
    word limit for `WORD_LIMIT_SHARE`, else a bullet count) and `n_cross` cross-language rows spread over the (asked,
    answer) language pairs."""
    groups = {}
    for lang, count in _quota(n_limit, list(PROMPT_LANGUAGES)).items():
        words = round(count * WORD_LIMIT_SHARE)
        groups |= {("word_limit", lang, lang): words, ("bullets", lang, lang): count - words}
    pairs = [(s, t) for s in PROMPT_LANGUAGES for t in PROMPT_LANGUAGES if s != t]
    return groups | {("cross", s, t): count for (s, t), count in _quota(n_cross, pairs).items()}


def _asked(count):
    return math.ceil(count * CANDIDATE_MARGIN)


def pool_needs(groups):
    """{language: questions asked in it}, each group over-asked by `CANDIDATE_MARGIN`."""
    needs = Counter()
    for (_, lang, _), count in groups.items():
        needs[lang] += _asked(count)
    return needs


def translate_questions(records, lang, teacher):
    """`records` (English questions) as records of `lang`, translated by the teacher; one whose translation is no
    usable question in `lang` (`is_prompt_question`, `is_in_language`) or overlaps a check item is left out."""
    system = {"role": "system", "content": GENERAL_SYSTEM_PROMPT}
    asks = [TRANSLATE_PROMPT.format(language=PROMPT_LANGUAGES[lang], text=r["inputs"]) for r in records]
    prompts = [[system, {"role": "user", "content": ask}] for ask in asks]
    with ThreadPoolExecutor(WORKERS) as pool:
        replies = list(pool.map(lambda km: teacher.chat(km[1], 0.0, TOP_P, SAMPLE_SEED + km[0]), enumerate(prompts)))
    translated = [
        {**r, "inputs": text.strip(), "language": PROMPT_LANGUAGES[lang], "translated_from": "en"}
        for r, text in zip(records, replies, strict=True)
        if is_prompt_question(text) and is_in_language(text, lang)
    ]
    hits = screen([r["inputs"] for r in translated], check_texts())
    return [r for k, r in enumerate(translated) if k not in hits]


def fill_pools(pools, needs, teacher):
    """Tops up each language whose Aya questions fall short of `needs` (German: Aya holds about 240 records) with
    English questions from the far end of the English pool, translated (`translate_questions`); raises when the
    English pool cannot cover both. Returns how many translated questions each language took."""
    added = {}
    tail = len(pools["en"])
    for lang in PROMPT_LANGUAGES:
        short = needs[lang] - len(pools[lang])
        if lang == "en" or short <= 0:
            continue
        candidates = pools["en"][max(0, tail - _asked(short)) : tail]
        tail -= len(candidates)
        translated = translate_questions(candidates, lang, teacher)[:short]
        pools[lang] = pools[lang] + translated
        added[lang] = len(translated)
    if tail < needs["en"] or any(len(pools[lang]) < needs[lang] for lang in PROMPT_LANGUAGES):
        raise ValueError(f"too few usable Aya questions: { ({la: len(p) for la, p in pools.items()}) }, need {needs}")
    pools["en"] = pools["en"][:tail]
    return added


def plan_tasks(pools, groups):
    """The teacher tasks of `groups` (`task_groups`), each group over-asked by `CANDIDATE_MARGIN`, every question
    taken once: kind, lang, target, param, record and the user turn. Raises when a pool runs out."""
    tasks = []
    taken = dict.fromkeys(pools, 0)
    for (kind, lang, target), count in groups.items():
        for _ in range(_asked(count)):
            if taken[lang] >= len(pools[lang]):
                raise ValueError(f"only {len(pools[lang])} usable {PROMPT_LANGUAGES[lang]} Aya questions")
            record = pools[lang][taken[lang]]
            taken[lang] += 1
            rng = random.Random(f"{SAMPLE_SEED}/skills/{lang}/{record['index']}")
            if kind == "cross":
                param = None
                instruction = rng.choice(CROSS_TEMPLATES[lang]).format(language=LANGUAGE_NAMES[lang][target])
            else:
                param = rng.choice(WORD_LIMITS if kind == "word_limit" else BULLET_COUNTS)
                instruction = rng.choice(LIMIT_TEMPLATES[kind][lang]).format(n=param)
            question = record["inputs"].strip()
            user = f"{instruction} {question}" if rng.random() < 0.5 else f"{question} {instruction}"
            tasks.append(
                {"kind": kind, "lang": lang, "target": target, "param": param, "record": record, "user": user}
            )
    return tasks


def verify_reply(task, reply, truncated):
    """Why the teacher's reply to `task` fails, or None: cut at the token cap; outside its word limit (the check's
    own count) or under `MIN_LIMITED_WORDS`; not exactly its bullet count, or holding a line that is no bullet; not
    in the asked language (a cross-language reply must be detected as its target)."""
    if truncated:
        return "truncated"
    if task["kind"] == "word_limit":
        words = len(WORD_RE.findall(reply))
        if words < MIN_LIMITED_WORDS or not is_within_word_limit(reply, {"max_words": task["param"]}):
            return "word limit"
    if task["kind"] == "bullets":
        lines = [line for line in reply.splitlines() if line.strip()]
        if not has_bullet_count(reply, {"count": task["param"]}) or len(lines) != task["param"]:
            return "bullet count"
    if task["kind"] == "cross":
        return None if detect_language(reply) == task["target"] else "language"
    return None if is_in_language(reply, task["lang"]) else "language"


def build_teacher_row(task, reply):
    record = task["record"]
    author = AYA_ANSWERS[record["annotation_type"]]
    translated = f", translated from English by {TEACHER}" if record.get("translated_from") else ""
    suffix = f"-{task['target']}" if task["kind"] == "cross" else f"-{task['param']}"
    return {
        "case_id": f"skill-{task['kind']}{suffix}-{task['lang']}-{record['index']}{'-tr' if translated else ''}",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": task["user"]},
            {"role": "assistant", "content": reply.strip()},
        ],
        "lang": task["lang"],
        "answer_lang": task["target"],
        "skill": task["kind"],
        "limit": task["param"],
        "source": f"{AYA}@{AYA_REVISION}",
        "generated_by": {
            "ai_generated": True,
            "assistant_turns": TEACHER,
            "user_turns": f"{author} (question{translated}), plus {TEMPLATE_AUTHOR}",
            "served_by": "Nebius Token Factory",
        },
    }


def ask_teacher(tasks, teacher):
    """(reply, truncated) per task, `WORKERS` requests at a time."""
    system = {"role": "system", "content": GENERAL_SYSTEM_PROMPT}
    messages = [[system, {"role": "user", "content": t["user"]}] for t in tasks]
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(
            pool.map(
                lambda km: teacher.complete(km[1], TEACHER_TEMPERATURE, TOP_P, SAMPLE_SEED + km[0]),
                enumerate(messages),
            )
        )


def select_verified(tasks, answers, wanted):
    """(rows, failures): per task group the first `wanted` replies `verify_reply` passes, and the failure count
    per reason."""
    rows, failures, kept = [], Counter(), Counter()
    for task, (reply, truncated) in zip(tasks, answers, strict=True):
        group = (task["kind"], task["lang"], task["target"])
        reason = verify_reply(task, reply, truncated)
        if reason:
            failures[f"{task['kind']}: {reason}"] += 1
        elif kept[group] < wanted[group]:
            kept[group] += 1
            rows.append(build_teacher_row(task, reply))
    return rows, failures


def drop_check_overlaps(rows):
    """(rows, dropped case ids): rows none of whose user or assistant turns overlaps a check item."""
    texts = [(k, m["content"]) for k, r in enumerate(rows) for m in r["messages"][1:]]
    hits = screen([t for _, t in texts], check_texts())
    bad = {texts[i][0] for i in hits}
    return [r for k, r in enumerate(rows) if k not in bad], sorted(rows[k]["case_id"] for k in bad)


def build(sources, exclude_files, n_math, n_limit, n_cross):
    """The skill rows and a report. Teacher rows need `NEBIUS_API_KEY` in `.env`."""
    sources = Path(sources)
    report = {}
    rows = []
    if n_math:
        problems = _read_jsonl(sources / "gsm8k_train.jsonl")
        excluded, exact = screen_math(problems)
        rows += build_math_rows(problems, n_math, excluded)
        report["gsm8k_train"] = {"problems": len(problems), "check_overlap": len(excluded), "exact_gsm8k": len(exact)}
    if n_limit or n_cross:
        records = _read_jsonl(sources / "aya.jsonl")
        used = used_aya_indices(exclude_files)
        pools = {lang: prompt_pool(records, lang, used) for lang in PROMPT_LANGUAGES}
        key = load_env(REPO_ENV).get("NEBIUS_API_KEY")
        if not key:
            raise ValueError("NEBIUS_API_KEY is not set in .env")
        teacher = ApiAssistant(NEBIUS_URL, key, TEACHER, TEACHER_MAX_TOKENS)
        wanted = task_groups(n_limit, n_cross)
        report["translated_questions"] = fill_pools(pools, pool_needs(wanted), teacher)
        tasks = plan_tasks(pools, wanted)
        teacher_rows, failures = select_verified(tasks, ask_teacher(tasks, teacher), wanted)
        rows += teacher_rows
        got = Counter((r["skill"], r["lang"], r["answer_lang"]) for r in teacher_rows)
        report |= {
            "aya_pool": {lang: len(p) for lang, p in pools.items()},
            "asked": len(tasks),
            "failures": dict(failures.most_common()),
            "short": {"/".join(g): n - got[g] for g, n in wanted.items() if got[g] < n},
            "teacher_tokens": teacher.usage,
        }
    rows, dropped = drop_check_overlaps(rows)
    report |= {
        "rows": len(rows),
        "check_overlap_dropped": dropped,
        "skill": dict(Counter(r["skill"] for r in rows)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "answer_lang": dict(Counter(r.get("answer_lang", r["lang"]) for r in rows)),
    }
    return rows, report


def build_distilled_row(row, reply, revision):
    """The row of a GSM8K train problem with the base model's own reply, asked exactly as the general check asks a
    GSM8K item (its system prompt and instruction)."""
    spec = load_sources()["gsm8k"]
    return {
        "case_id": f"gsm8k-train-{row['index']}-self",
        "messages": [*build_conversation("gsm8k", row), {"role": "assistant", "content": reply}],
        "lang": "en",
        "skill": "arithmetic",
        "gold": split_solution(row)[1],
        "source": f"{spec['repo']}@{spec['revision']}:{GSM8K_TRAIN_FILE}",
        "generated_by": {
            "ai_generated": True,
            "assistant_turns": f"{BASE_MODEL}@{revision} (self-distilled: greedy, kept only when its final number "
            "equals the gold answer)",
            "user_turns": "GSM8K train problem (human annotators), plus the general check's GSM8K instruction",
            "served_by": "local weights (transformers generate, eval.hf_generate)",
        },
    }


def select_distilled(problems, answers, revision):
    """(rows, failures): the problems whose reply ended on EOS and whose final number (`find_final_number`, the
    check's own reader) equals the gold answer, and the failure count per reason; `answers` holds (reply, ending)
    per problem (`eval.endings`)."""
    rows, failures = [], Counter()
    for row, (reply, ending) in zip(problems, answers, strict=True):
        if ending != "eos":
            failures[ending] += 1
        elif find_final_number(reply) != _gold_value(split_solution(row)[1]):
            failures["wrong answer"] += 1
        else:
            rows.append(build_distilled_row(row, reply, revision))
    return rows, failures


def distill_math(sources, n, draw):
    """`n` math rows from the base model's own solutions to the first `draw` problems of `math_order`
    (`select_distilled`, then `drop_check_overlaps`), and a report; raises when fewer qualify. Decoding is the
    general check's own (greedy, its token cap and batch size), so the rows hold the style the base model answers the
    check in, and greedy adds no sampled slips for the gold filter to catch. Needs a GPU and the pinned base weights."""
    problems = _read_jsonl(Path(sources) / "gsm8k_train.jsonl")
    excluded, exact = screen_math(problems)
    asked = [problems[k] for k in math_order(problems, excluded)[:draw]]
    assistant = build_assistant(argparse.Namespace(api_base_url=None, model=BASE_MODEL, max_new_tokens=MAX_NEW_TOKENS))
    replies, endings, _ = generate_batched(assistant, [build_conversation("gsm8k", r) for r in asked], BATCH_SIZE)
    revision = MODEL_REVISIONS[BASE_MODEL]
    passed, failures = select_distilled(asked, list(zip(replies, endings, strict=True)), revision)
    passed, dropped = drop_check_overlaps(passed)
    if len(passed) < n:
        raise ValueError(f"only {len(passed)} of {len(asked)} base replies qualify; {n} requested (raise --draw)")
    rows = passed[:n]
    return rows, {
        "gsm8k_train": {"problems": len(problems), "check_overlap": len(excluded), "exact_gsm8k": len(exact)},
        "model": f"{BASE_MODEL}@{revision}",
        "asked": len(asked),
        "correct": len(asked) - sum(failures.values()),
        "failures": dict(failures.most_common()),
        "check_overlap_dropped": dropped,
        "rows": len(rows),
        "reply_words_median": sorted(len(r["messages"][-1]["content"].split()) for r in rows)[len(rows) // 2],
        "usage_tokens": assistant.usage,
    }


def merge_math(skill_rows, math_rows):
    """`skill_rows` with their arithmetic rows replaced by `math_rows`; every other row unchanged and in order."""
    return [r for r in skill_rows if r["skill"] != "arithmetic"] + list(math_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    down = sub.add_parser("download")
    down.add_argument("--out", required=True)
    make = sub.add_parser("build")
    make.add_argument("--sources", required=True, help="the download directory")
    make.add_argument("--exclude", nargs="*", default=[], help="general row files whose Aya rows are taken")
    make.add_argument("--n-math", type=int, default=300)
    make.add_argument("--n-limit", type=int, default=150)
    make.add_argument("--n-cross", type=int, default=150)
    make.add_argument("--out", required=True)
    distill = sub.add_parser("distill-math", help="math rows from the base model's own solutions (GPU)")
    distill.add_argument("--sources", required=True, help="the download directory")
    distill.add_argument("--n-math", type=int, default=300)
    distill.add_argument("--draw", type=int, help=f"problems asked (default: --n-math x {DISTILL_MARGIN})")
    distill.add_argument("--out", required=True)
    merge = sub.add_parser("merge-math", help="a skill file with its arithmetic rows replaced")
    merge.add_argument("--skills", required=True, help="a build output")
    merge.add_argument("--math", required=True, help="a distill-math output")
    merge.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "download":
        download(args.out)
        return
    if args.command == "merge-math":
        rows = merge_math(_read_jsonl(args.skills), _read_jsonl(args.math))
        report = {"rows": len(rows), "skill": dict(Counter(r["skill"] for r in rows))}
    elif args.command == "distill-math":
        draw = args.draw or math.ceil(args.n_math * DISTILL_MARGIN)
        rows, report = distill_math(args.sources, args.n_math, draw)
    else:
        rows, report = build(args.sources, args.exclude, args.n_math, args.n_limit, args.n_cross)
    _write_jsonl(args.out, rows)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
