"""General-chat rows for the SFT mix, without the dataset loading (`gen.general_chat`): UltraChat threads and
short German and Portuguese Aya answers, some given a length or format instruction their answer already meets,
each row with the eval's generic system prompt, its language and its provenance. Aya rows that overlap a
general-check item (`eval/data/general/`) are dropped."""

import math
import random

from eval.general import GENERAL_SYSTEM_PROMPT, load_items
from gen.dedup import shingles

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
AYA = "CohereLabs/aya_dataset"
AYA_REVISION = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
AYA_LANGUAGES = {"de": "German", "pt": "Portuguese"}
SAMPLE_SEED = 20261203
MAX_TURNS = 6  # long UltraChat threads would outweigh the form conversations in tokens
# Short answers are the point: v1 lost its end of turn after short German and Portuguese answers.
MAX_ANSWER_WORDS = 150
LIMIT_SHARE = 0.3
MAX_LIMITED_WORDS = 80
LIMIT_MARGIN_WORDS = 5
# A one-sentence instruction on an answer of a word or two ("1953") teaches nothing.
MIN_ONE_SENTENCE_WORDS = 5
# Worded unlike the IFEval items ("in höchstens 30 Wörtern", "em no máximo 25 palavras"), so training never sees
# the check's own template; `test_general_rows` holds them apart.
WORD_LIMIT = {"de": "Bitte nicht mehr als {n} Wörter.", "pt": "A resposta deve ter menos de {n} palavras."}
ONE_SENTENCE = {"de": "Ein Satz genügt.", "pt": "Uma frase basta."}
# A row overlaps a check item when this share of the shorter text's character 5-grams is in the other; below
# `MIN_OVERLAP_SHINGLES` the shorter text is a word or two ("Berlim"), which shares 5-grams by chance.
CHECK_OVERLAP = 0.5
MIN_OVERLAP_SHINGLES = 20
ULTRACHAT_PROVENANCE = {
    "ai_generated": True,
    "assistant_turns": "UltraChat (ChatGPT turns)",
    "user_turns": "UltraChat (ChatGPT turns)",
    "served_by": f"{ULTRACHAT}@{ULTRACHAT_REVISION}",
}
# Aya's `re-annotations` are human edits of rows first written by a model or a template.
AYA_ANSWERS = {
    "original-annotations": "Aya Dataset (human annotators)",
    "re-annotations": "Aya Dataset (human edit of an automatically generated row)",
}
LIMIT_AUTHOR = "an instruction appended from a template in gen/general_rows.py (written with an AI agent)"


def build_ultrachat_rows(data, n):
    """`n` UltraChat conversations of `data` (its `train_sft` split), a fixed sample."""
    indices = random.Random(SAMPLE_SEED).sample(range(len(data)), n)
    rows = []
    for i in indices:
        messages = [{"role": m["role"], "content": m["content"]} for m in data[i]["messages"][: MAX_TURNS * 2]]
        rows.append(
            {
                "case_id": f"ultrachat-{data[i]['prompt_id']}",
                "messages": [{"role": "system", "content": GENERAL_SYSTEM_PROMPT}, *messages],
                "lang": "en",
                "source": f"{ULTRACHAT}@{ULTRACHAT_REVISION}",
                "generated_by": ULTRACHAT_PROVENANCE,
            }
        )
    return rows


def item_text(item):
    """A general-check item's content: its question, prompt or request, and its choices."""
    text = item.get("prompt") or item.get("question") or item.get("request")
    return "\n".join([text, *item.get("choices", [])])


def check_texts():
    """The content of every general-check item."""
    return [item_text(item) for items in load_items().values() for item in items]


def overlapping_indices(text, check_shingles):
    """Positions of the shingle sets in `check_shingles` with which `text` shares `CHECK_OVERLAP` of the shorter
    one's character 5-grams, the shorter holding at least `MIN_OVERLAP_SHINGLES`."""
    own = shingles(text)
    return [
        i
        for i, other in enumerate(check_shingles)
        if min(len(own), len(other)) >= MIN_OVERLAP_SHINGLES
        and len(own & other) >= CHECK_OVERLAP * min(len(own), len(other))
    ]


def _is_one_sentence(text):
    body = text.strip().rstrip(".!")
    return "\n" not in body and not any(mark in body for mark in (". ", "! ", "? ", ": "))


def build_limit(answer, lang):
    """A length or format instruction the answer already meets: one sentence for a one-sentence answer of at least
    `MIN_ONE_SENTENCE_WORDS` words, else a word limit rounded up to ten above its length; None for a shorter
    one-sentence answer or one longer than `MAX_LIMITED_WORDS`."""
    words = len(answer.split())
    if _is_one_sentence(answer):
        return ONE_SENTENCE[lang] if words >= MIN_ONE_SENTENCE_WORDS else None
    if words > MAX_LIMITED_WORDS:
        return None
    return WORD_LIMIT[lang].format(n=10 * math.ceil((words + LIMIT_MARGIN_WORDS) / 10))


def build_aya_provenance(record, limit):
    """Who wrote an Aya row: its annotation type decides whether a model wrote the first draft, and an appended
    instruction is ours."""
    edited = record["annotation_type"] != "original-annotations"
    author = AYA_ANSWERS[record["annotation_type"]]
    return {
        "ai_generated": edited or limit is not None,
        "assistant_turns": author,
        "user_turns": f"{author}, plus {LIMIT_AUTHOR}" if limit else author,
        "served_by": f"{AYA}@{AYA_REVISION}",
    }


def _aya_row(index, record, lang):
    """The row of one Aya record; whether it carries a limit is drawn from its own seed, so the overlap check reads
    the user turn as trained."""
    limit = None
    if random.Random(f"{SAMPLE_SEED}/{lang}/{index}").random() < LIMIT_SHARE:
        limit = build_limit(record["targets"], lang)
    prompt = record["inputs"].strip()
    return {
        "case_id": f"aya-{lang}-{index}",
        "messages": [
            {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"{prompt}\n\n{limit}" if limit else prompt},
            {"role": "assistant", "content": record["targets"].strip()},
        ],
        "lang": lang,
        "source": f"{AYA}@{AYA_REVISION}",
        "limit": limit,
        "generated_by": build_aya_provenance(record, limit),
    }


def build_aya_rows(records, lang, n):
    """`n` Aya prompt-answer pairs of language `lang`, as rows: `records` are (index, row) pairs of the train
    split; answers of at most `MAX_ANSWER_WORDS` words, neither the user turn as trained nor the answer overlapping
    a check item, in a fixed sample; about `LIMIT_SHARE` carry an instruction their answer meets (`build_limit`).
    Raises when fewer than `n` qualify."""
    check_shingles = [shingles(t) for t in check_texts()]
    pool = []
    for i, r in records:
        if r["language"] != AYA_LANGUAGES[lang] or not r["inputs"].strip():
            continue
        if not 0 < len(r["targets"].split()) <= MAX_ANSWER_WORDS:
            continue
        row = _aya_row(i, r, lang)
        if not any(overlapping_indices(m["content"], check_shingles) for m in row["messages"][1:]):
            pool.append(row)
    if len(pool) < n:
        raise ValueError(f"{AYA} has {len(pool)} usable {AYA_LANGUAGES[lang]} rows; {n} requested")
    return random.Random(f"{SAMPLE_SEED}/{lang}").sample(pool, n)
