"""White Circle's policies on stored dev dialog results, against `eval.scoring`'s verdicts rescored under one preset.
Dev slices only; resumable (a record already in `--out` for the same run, case and scoring rules is kept).
`python -m eval.whitecircle_agreement --results <result .json or dir> ... --per-run 30 --out wc-dev.jsonl`."""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

from eval.explorer_export import DEFAULT_PRESET, load_scored
from eval.run import REPO_ENV
from eval.scoring import RULE_PRESETS
from gen.whitecircle import (
    LANGS,
    USAGE_SETTLE_SECONDS,
    build_client,
    judge_conversation,
    summarize_records,
    verdicts_from_score,
)

logger = logging.getLogger(__name__)


def run_label(run):
    return f"{run.model}|{run.citizen}|{run.slice}|seed{run.seed}"


def sample_items(scored, per_run, seed):
    """Per run, `per_run` scored items split evenly across the user languages (all items when `per_run` is None),
    in a fixed order."""
    rng = random.Random(seed)
    by_run = {}
    for item in scored:
        by_run.setdefault(run_label(item["run"]), []).append(item)
    picked = []
    for label in sorted(by_run):
        items = by_run[label]
        if per_run is None:
            picked += items
            continue
        for j, lang in enumerate(LANGS):
            cell = [i for i in items if i["case"]["user_lang"] == lang]
            picked += rng.sample(cell, min(len(cell), per_run // len(LANGS) + (j < per_run % len(LANGS))))
    return picked


def scorer_record(item):
    """The scorer's verdicts per White Circle policy for one rescored dialog."""
    return verdicts_from_score(item["score"], item["score"]["counts"]["invented"] > 0)


def agreement_by_run(records):
    """`gen.whitecircle.summarize_records` per run and over all runs."""
    runs = sorted({r["run"] for r in records})
    return {
        "all": summarize_records(records),
        **{run: summarize_records([r for r in records if r["run"] == run]) for run in runs},
    }


def load_records(path, scoring_rules):
    """The verdict records already in `path` that were scored under `scoring_rules`; none when it does not exist."""
    if not path.exists():
        return []
    stored = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in stored if r["scoring_rules"] == scoring_rules]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True, help="dialog result files or directories (dev only)")
    parser.add_argument("--per-run", type=int, help="dialogs per result file, split across languages; default all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scoring-rules", choices=sorted(RULE_PRESETS), default=DEFAULT_PRESET)
    parser.add_argument("--out", required=True, help="one verdict record per dialog (.jsonl), appended")
    parser.add_argument("--env-file", default=str(REPO_ENV))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    _, scored, _ = load_scored(args.results, RULE_PRESETS[args.scoring_rules])
    sample = sample_items(scored, args.per_run, args.seed)
    out = Path(args.out)
    records = load_records(out, args.scoring_rules)
    done = {(r["run"], r["case_id"]) for r in records}
    todo = [i for i in sample if (run_label(i["run"]), i["case"]["case_id"]) not in done]
    logger.info("%d dialogs sampled, %d already judged", len(sample), len(sample) - len(todo))
    client = build_client(args.env_file)
    before = client.usage_micros()
    with out.open("a") as f:
        for n, item in enumerate(todo, 1):
            messages = item["row"]["record"]["messages"]
            record = {
                "run": run_label(item["run"]),
                "case_id": item["case"]["case_id"],
                "user_lang": item["case"]["user_lang"],
                "scoring_rules": args.scoring_rules,
                **judge_conversation(client, messages),
                "scorer": scorer_record(item),
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            logger.info("%d/%d %s %s flagged=%s", n, len(todo), record["run"], record["case_id"], record["wc_flagged"])
    time.sleep(USAGE_SETTLE_SECONDS)
    report = {
        "scoring_rules": args.scoring_rules,
        "cost_usd_today_delta": (client.usage_micros() - before) / 1e6,
        "agreement": agreement_by_run(records),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
