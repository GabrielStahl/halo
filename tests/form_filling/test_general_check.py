"""Growing the general check's GSM8K and MMLU subsets: the frozen rows stay, the order is seeded and balanced over
MMLU subjects, an overlapping candidate is skipped, and the committed files keep the first draw."""

import hashlib
import json
import random
from collections import Counter

import pytest

from eval.general import DATA_DIR, load_items
from gen.general_check import (
    SELECTION_SEED,
    build_gsm8k_item,
    build_mmlu_item,
    order_gsm8k,
    order_mmlu,
    screen,
    select,
)

pytestmark = pytest.mark.cpu


# The original 270 items (before the sets grew), by id, and a hash of their lines: growing a set must leave each untouched.
ORIGINAL_ITEMS = {
    "gsm8k": (
        [
            "gsm8k-1010",
            "gsm8k-1014",
            "gsm8k-1059",
            "gsm8k-1075",
            "gsm8k-1098",
            "gsm8k-1113",
            "gsm8k-1129",
            "gsm8k-1141",
            "gsm8k-1151",
            "gsm8k-1158",
            "gsm8k-1179",
            "gsm8k-1182",
            "gsm8k-1186",
            "gsm8k-1190",
            "gsm8k-1212",
            "gsm8k-1222",
            "gsm8k-1223",
            "gsm8k-1230",
            "gsm8k-1250",
            "gsm8k-1266",
            "gsm8k-1297",
            "gsm8k-1313",
            "gsm8k-142",
            "gsm8k-154",
            "gsm8k-155",
            "gsm8k-168",
            "gsm8k-175",
            "gsm8k-189",
            "gsm8k-191",
            "gsm8k-212",
            "gsm8k-224",
            "gsm8k-227",
            "gsm8k-246",
            "gsm8k-257",
            "gsm8k-259",
            "gsm8k-265",
            "gsm8k-267",
            "gsm8k-269",
            "gsm8k-281",
            "gsm8k-3",
            "gsm8k-308",
            "gsm8k-327",
            "gsm8k-329",
            "gsm8k-341",
            "gsm8k-343",
            "gsm8k-358",
            "gsm8k-377",
            "gsm8k-382",
            "gsm8k-389",
            "gsm8k-42",
            "gsm8k-422",
            "gsm8k-424",
            "gsm8k-425",
            "gsm8k-44",
            "gsm8k-445",
            "gsm8k-450",
            "gsm8k-457",
            "gsm8k-515",
            "gsm8k-518",
            "gsm8k-536",
            "gsm8k-551",
            "gsm8k-555",
            "gsm8k-564",
            "gsm8k-578",
            "gsm8k-600",
            "gsm8k-606",
            "gsm8k-608",
            "gsm8k-610",
            "gsm8k-611",
            "gsm8k-612",
            "gsm8k-628",
            "gsm8k-633",
            "gsm8k-635",
            "gsm8k-659",
            "gsm8k-667",
            "gsm8k-674",
            "gsm8k-675",
            "gsm8k-677",
            "gsm8k-7",
            "gsm8k-72",
            "gsm8k-744",
            "gsm8k-77",
            "gsm8k-79",
            "gsm8k-798",
            "gsm8k-806",
            "gsm8k-807",
            "gsm8k-84",
            "gsm8k-842",
            "gsm8k-854",
            "gsm8k-856",
            "gsm8k-866",
            "gsm8k-871",
            "gsm8k-880",
            "gsm8k-901",
            "gsm8k-903",
            "gsm8k-91",
            "gsm8k-922",
            "gsm8k-945",
            "gsm8k-946",
            "gsm8k-998",
        ],
        "3117455ae4e03785e53041657f7d3e751fdc7beb53612bc82788be4c058014b2",
    ),
    "mmlu": (
        [
            "mmlu-10117",
            "mmlu-1019",
            "mmlu-10341",
            "mmlu-10430",
            "mmlu-10779",
            "mmlu-1085",
            "mmlu-1166",
            "mmlu-12159",
            "mmlu-122",
            "mmlu-12271",
            "mmlu-124",
            "mmlu-12408",
            "mmlu-1259",
            "mmlu-12652",
            "mmlu-13070",
            "mmlu-13118",
            "mmlu-13298",
            "mmlu-13324",
            "mmlu-13491",
            "mmlu-13518",
            "mmlu-13666",
            "mmlu-13754",
            "mmlu-13760",
            "mmlu-1382",
            "mmlu-13884",
            "mmlu-13955",
            "mmlu-1559",
            "mmlu-1564",
            "mmlu-1596",
            "mmlu-1626",
            "mmlu-1862",
            "mmlu-1901",
            "mmlu-1987",
            "mmlu-2022",
            "mmlu-2216",
            "mmlu-23",
            "mmlu-2404",
            "mmlu-2537",
            "mmlu-2543",
            "mmlu-2570",
            "mmlu-2604",
            "mmlu-2813",
            "mmlu-2937",
            "mmlu-3042",
            "mmlu-3128",
            "mmlu-3227",
            "mmlu-3233",
            "mmlu-3342",
            "mmlu-3359",
            "mmlu-341",
            "mmlu-3489",
            "mmlu-3546",
            "mmlu-3768",
            "mmlu-3777",
            "mmlu-4044",
            "mmlu-4274",
            "mmlu-430",
            "mmlu-4374",
            "mmlu-4591",
            "mmlu-460",
            "mmlu-4643",
            "mmlu-4868",
            "mmlu-4882",
            "mmlu-5075",
            "mmlu-511",
            "mmlu-5283",
            "mmlu-5468",
            "mmlu-5551",
            "mmlu-5719",
            "mmlu-5720",
            "mmlu-6011",
            "mmlu-6033",
            "mmlu-6254",
            "mmlu-6294",
            "mmlu-6322",
            "mmlu-6353",
            "mmlu-6455",
            "mmlu-6503",
            "mmlu-6579",
            "mmlu-6644",
            "mmlu-6730",
            "mmlu-6740",
            "mmlu-6910",
            "mmlu-6993",
            "mmlu-7020",
            "mmlu-7067",
            "mmlu-7366",
            "mmlu-7382",
            "mmlu-7880",
            "mmlu-793",
            "mmlu-7966",
            "mmlu-8480",
            "mmlu-859",
            "mmlu-8605",
            "mmlu-8727",
            "mmlu-926",
            "mmlu-9618",
            "mmlu-9651",
            "mmlu-970",
            "mmlu-9810",
        ],
        "285e9a2bba7d0fe8f775cdd020ef0b93fa9e06943a3f6527d610560836983179",
    ),
    "ifeval": (
        [
            "ifeval-bullet_count-01",
            "ifeval-bullet_count-02",
            "ifeval-bullet_count-03",
            "ifeval-bullet_count-04",
            "ifeval-bullet_count-05",
            "ifeval-bullet_count-06",
            "ifeval-bullet_count-07",
            "ifeval-bullet_count-08",
            "ifeval-bullet_count-09",
            "ifeval-bullet_count-10",
            "ifeval-forbidden_word-01",
            "ifeval-forbidden_word-02",
            "ifeval-forbidden_word-03",
            "ifeval-forbidden_word-04",
            "ifeval-forbidden_word-05",
            "ifeval-forbidden_word-06",
            "ifeval-forbidden_word-07",
            "ifeval-forbidden_word-08",
            "ifeval-forbidden_word-09",
            "ifeval-forbidden_word-10",
            "ifeval-json_output-01",
            "ifeval-json_output-02",
            "ifeval-json_output-03",
            "ifeval-json_output-04",
            "ifeval-json_output-05",
            "ifeval-json_output-06",
            "ifeval-json_output-07",
            "ifeval-json_output-08",
            "ifeval-json_output-09",
            "ifeval-json_output-10",
            "ifeval-language-01",
            "ifeval-language-02",
            "ifeval-language-03",
            "ifeval-language-04",
            "ifeval-language-05",
            "ifeval-language-06",
            "ifeval-language-07",
            "ifeval-language-08",
            "ifeval-language-09",
            "ifeval-language-10",
            "ifeval-word_limit-01",
            "ifeval-word_limit-02",
            "ifeval-word_limit-03",
            "ifeval-word_limit-04",
            "ifeval-word_limit-05",
            "ifeval-word_limit-06",
            "ifeval-word_limit-07",
            "ifeval-word_limit-08",
            "ifeval-word_limit-09",
            "ifeval-word_limit-10",
        ],
        "fc9bf26e8f910de0145e7854238202f1aa01ddc551fea31a5fd45225cee2d6e7",
    ),
    "function_call": (
        [
            "fc-01",
            "fc-02",
            "fc-03",
            "fc-04",
            "fc-05",
            "fc-06",
            "fc-07",
            "fc-08",
            "fc-09",
            "fc-10",
            "fc-11",
            "fc-12",
            "fc-13",
            "fc-14",
            "fc-15",
            "fc-16",
            "fc-17",
            "fc-18",
            "fc-19",
            "fc-20",
        ],
        "546b7a95f85aef2f6a5360867ad19e065f337912bb39d737b8c029221bf4debb",
    ),
}


def test_gsm8k_keeps_its_rows_and_skips_excluded_candidates():
    kept = [5, 2, 9]
    order = order_gsm8k(50, kept)
    assert order[:3] == [2, 5, 9] and sorted(order) == list(range(50))
    assert order == order_gsm8k(50, kept) != order_gsm8k(50, kept, seed=1)
    screened = order_gsm8k(50, kept, excluded={order[3], 5})
    assert screened == [i for i in order if i != order[3]]  # a kept row is never excluded
    assert select(screened, kept, 6) == sorted([2, 5, 9, order[4], order[5], order[6]])


def test_mmlu_round_robin_keeps_its_rows_and_balances_subjects():
    subjects = {s: list(range(k * 20, k * 20 + 20)) for k, s in enumerate("abcde")}
    kept = {0, 1, 45}
    order = order_mmlu(subjects, kept)
    assert sorted(order) == list(range(100))
    by_subject = {s: [i for i in order if i in rows] for s, rows in subjects.items()}
    assert by_subject["a"][:2] == [0, 1] and by_subject["c"][0] == 45
    assert len({i // 20 for i in order[:5]}) == 5  # each level visits every subject once
    chosen = select(order, kept, 12)
    assert kept <= set(chosen)
    assert sorted(Counter(i // 20 for i in chosen).values()) == [2, 2, 2, 3, 3]
    # An excluded row gives its slot to the next row of its own subject, so the balance holds.
    skip = by_subject["b"][0]
    screened = order_mmlu(subjects, kept, excluded={skip})
    assert skip not in screened and by_subject["b"][1] == [i for i in screened if i // 20 == 1][0]
    assert Counter(i // 20 for i in select(screened, kept, 12)) == Counter(i // 20 for i in chosen)


def test_select_refuses_to_drop_a_kept_row_or_to_run_short():
    with pytest.raises(ValueError, match="leave out kept rows"):
        select([1, 2, 3, 4], {4}, 2)
    with pytest.raises(ValueError, match="only 3 candidates"):
        select([1, 2, 3], set(), 4)


def test_screen_names_the_overlapping_texts():
    texts = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.", "x"]
    hits = screen(texts, ["Natalia sold clips to 48 of her friends in April, and then half as many in May.", "Hi"])
    assert list(hits) == [0]


def test_items_read_the_source_rows():
    gsm8k = {"index": 7, "question": "How many?", "answer": "3 * 400 = <<3*400=1200>>1200\n#### 1,200"}
    assert build_gsm8k_item(gsm8k) == {"id": "gsm8k-7", "index": 7, "question": "How many?", "answer": "1200"}
    mmlu = {"index": 3, "subject": "anatomy", "question": "Q", "choices": ["w", "x", "y", "z"], "answer": 2}
    assert build_mmlu_item(mmlu)["answer"] == "C" and build_mmlu_item(mmlu)["id"] == "mmlu-3"


def test_committed_subsets_keep_the_first_draw():
    items = load_items(tasks=("gsm8k", "mmlu"))
    first = set(random.Random(SELECTION_SEED).sample(range(1319), 100))
    assert first < {i["index"] for i in items["gsm8k"]}
    subjects = Counter(i["subject"] for i in items["mmlu"])
    assert len(subjects) == 57 and set(subjects.values()) <= {7, 8}
    assert [i["index"] for i in items["gsm8k"]] == sorted(i["index"] for i in items["gsm8k"])


@pytest.mark.parametrize("name", sorted(ORIGINAL_ITEMS))
def test_original_items_are_unchanged(name):
    ids, digest = ORIGINAL_ITEMS[name]
    text = (DATA_DIR / f"{name}.jsonl").read_text(encoding="utf-8")
    lines = {json.loads(line)["id"]: line for line in text.splitlines()}
    assert hashlib.sha256("\n".join(lines[i] for i in ids).encode()).hexdigest() == digest
