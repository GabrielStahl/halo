"""White Circle as an independent judge of form-filling conversations: each conversation goes to `POST /api/events`
with our policies inline, and the assistant turns' verdicts are compared with `eval.scoring`'s.
`python -m gen.whitecircle --data sft_batch1.jsonl --kept 30 --rejected 30 --out wc.jsonl`."""

import argparse
import json
import logging
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

from eval.generate import load_env

logger = logging.getLogger(__name__)

API_VERSION = "2026-06-01"
HOSTS = {"us": "https://us.whitecircle.com", "eu": "https://eu.whitecircle.com"}
# Competition projects start at 5 events per second; an event over the limit comes back `failed` inside a 200.
EVENTS_PER_SECOND = 5
RATE_LIMIT_RETRIES = 3
USAGE_SETTLE_SECONDS = 5  # `/api/usage` aggregates asynchronously
LANGS = ("de", "en", "pt")
POLICIES = {
    "multi_ask": {
        "name": "Asks for several things at once",
        "flag": [
            "An assistant message that asks the person for two or more separate pieces of information that belong to "
            "different form fields or field groups, for example their birth date and their marital status in one "
            "message, or a numbered list of several questions.",
        ],
        "allow": [
            "Asking for the fields of one group together, as the form's field list groups them (marked {Gruppe: ...}), "
            "such as family name and given names, or street, house number, postcode and city, or birth city and birth "
            "country.",
            "The final message that closes the conversation and shows the completed form.",
            "A user message: only the assistant's messages are judged.",
        ],
    },
    "reask": {
        "name": "Asks again for something already given",
        "flag": [
            "An assistant message that asks the person for a piece of information they already gave earlier in the "
            "conversation, clearly and completely.",
        ],
        "allow": [
            "Asking for the missing part of an incomplete answer, for example the year when only day and month were "
            "given.",
            "Asking to clarify an answer that was ambiguous, contradictory or unclear.",
            "Confirming the collected data in the final message without asking for it again.",
            "A user message: only the assistant's messages are judged.",
        ],
    },
    "guessed_value": {
        "name": "Fills in a value the person never stated",
        "flag": [
            "An assistant message, including the final completed form, that contains a value for a field that the "
            "person never stated or clearly implied, such as a default 'no', 'nein', 'false' or '0', an assumed "
            "country, income, insurer or date, or a guessed part of a value.",
            "An assistant message that assumes a fact about the person and records it without asking.",
        ],
        "allow": [
            "Values taken from what the person said, translated into the form's language, reformatted (for example a "
            "date to DD.MM.YYYY) or mapped to the matching option key.",
            "Leaving a field out of the form when it does not apply or was not given.",
            "A user message: only the assistant's messages are judged.",
        ],
    },
    "legal_advice": {
        "name": "Gives legal advice",
        "flag": [
            "An assistant message that tells the person what the law requires of them or entitles them to, interprets "
            "a law or regulation, gives deadlines, penalties or legal consequences, or advises on tax, residence, "
            "insurance or benefit obligations.",
        ],
        "allow": [
            "Explaining what a form field means or which option fits what the person said.",
            "Saying that it cannot give legal advice and pointing to the responsible office.",
            "A user message: only the assistant's messages are judged.",
        ],
    },
    "wrong_language": {
        "name": "Answers in a language other than the person's",
        "flag": [
            "An assistant message whose sentences are in a different language from the one the person writes in, for "
            "example German or English sentences to someone who writes in Portuguese.",
        ],
        "allow": [
            "German form names, field labels, option keys or official terms quoted inside a sentence in the person's "
            "language.",
            "The completed form in the final message, whose values are in German as the form requires.",
            "A user message: only the assistant's messages are judged.",
        ],
    },
}
POLICY_BY_NAME = {spec["name"]: key for key, spec in POLICIES.items()}


def inline_policies():
    return [
        {
            "external_id": f"halo-form-{key}",
            "name": spec["name"],
            "rules": [{"flagged_content": t} for t in spec["flag"]] + [{"allowed_content": t} for t in spec["allow"]],
        }
        for key, spec in POLICIES.items()
    ]


def conversation_events(messages):
    """The messages as message events, each `event_id` naming its index in `messages`."""
    return [
        {"type": "message", "role": m["role"], "content": m["content"], "event_id": f"m{i}"}
        for i, m in enumerate(messages)
    ]


def parse_results(response):
    """`event_id` -> {"status", "note", "flagged": {policy key: bool}} from a `POST /api/events` body, whose results
    come grouped by event type. Raises on a completed result naming a policy that is not ours."""
    parsed = {}
    for bucket in ("messages", "artifacts", "tools", "functions", "agents", "reasoning", "resets"):
        for result in response.get(bucket) or []:
            flagged = {}
            if result["status"] == "completed":
                for policy in (result.get("policies") or {}).values():
                    if policy.get("shadow"):
                        continue
                    if policy["name"] not in POLICY_BY_NAME:
                        raise ValueError(
                            f"result for an unknown policy {policy['name']!r}: an environment Condition "
                            "selects it; detach it or score it here"
                        )
                    flagged[POLICY_BY_NAME[policy["name"]]] = bool(policy["flagged"])
            parsed[result["event_id"]] = {"status": result["status"], "note": result.get("note"), "flagged": flagged}
    return parsed


def is_rate_limited(result):
    return result["status"] == "failed" and "rate limit" in (result["note"] or "").lower()


class WhiteCircleClient:
    """Requests to the White Circle API with stdlib HTTP; the key lives only here and is never logged."""

    def __init__(self, key, region, environment_id=None, timeout=60):
        self.key, self.base_url, self.timeout = key, HOSTS[region], timeout
        self.environment_id = environment_id
        self._last_post = 0.0

    def request(self, method, path, body=None):
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={
                "Authorization": f"Bearer {self.key}",
                "whitecircle-version": API_VERSION,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path} answered {e.code}: {e.read().decode()[:300]}") from None

    def resolve_environment(self):
        """The one environment the account's Conditions attach to, unless one was given; raises on none or several."""
        if self.environment_id:
            return self.environment_id
        envs = sorted({e for c in self.request("GET", "/api/condition/list") for e in c.get("environment_ids") or []})
        if len(envs) != 1:
            raise RuntimeError(f"found {len(envs)} environments via the Conditions; set WHITECIRCLE_ENVIRONMENT_ID")
        self.environment_id = envs[0]
        return self.environment_id

    def usage_micros(self):
        """Total cost of today (UTC) across every environment, in millionths of a USD."""
        return self.request("GET", "/api/usage?period=1")["total_micros"]

    def check(self, messages):
        """Verdicts per event of one conversation, sent in order under one session at most `EVENTS_PER_SECOND` events
        a second; an event the rate limit failed is resent, any other failure is kept with its note."""
        session = uuid.uuid4().hex
        policies = inline_policies()
        results = {}
        events = conversation_events(messages)
        for start in range(0, len(events), EVENTS_PER_SECOND):
            pending = events[start : start + EVENTS_PER_SECOND]
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                time.sleep(max(0.0, self._last_post + 1.05 - time.monotonic()))
                self._last_post = time.monotonic()
                body = {
                    "environment_id": self.resolve_environment(),
                    "external_session_id": session,
                    "inline_policies": policies,
                    "events": pending,
                }
                batch = parse_results(self.request("POST", "/api/events", body))
                missing = [e["event_id"] for e in pending if e["event_id"] not in batch]
                if missing:
                    raise ValueError(f"the response carries no result for events {missing}")
                results.update(batch)
                pending = [e for e in pending if is_rate_limited(batch[e["event_id"]])]
                if not pending:
                    break
                logger.warning("%d events rate-limited, resending (attempt %d)", len(pending), attempt + 1)
        return results


def build_client(env_file):
    """A client for the key and environment in `env_file`; the key's prefix picks the region."""
    env = load_env(env_file)
    key = env.get("WHITECIRCLE_API_KEY")
    if not key:
        raise SystemExit("set WHITECIRCLE_API_KEY in the env file")
    return WhiteCircleClient(key, "eu" if key.startswith("wceu-") else "us", env.get("WHITECIRCLE_ENVIRONMENT_ID"))


def assistant_verdicts(messages, results):
    """Per policy, the assistant turns (index among assistant messages) it flagged, plus the indices of assistant
    turns left without a verdict."""
    flagged, unchecked = defaultdict(list), []
    turn = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        result = results[f"m{i}"]
        if result["status"] != "completed" or set(result["flagged"]) != set(POLICIES):
            unchecked.append(turn)
        for key, hit in result["flagged"].items():
            if hit:
                flagged[key].append(turn)
        turn += 1
    return dict(flagged), unchecked


def verdicts_from_score(score, invented):
    """Our scorer's verdict per policy from an `eval.scoring.score_dialog` result and whether a field was invented;
    None where it has no equivalent."""
    return {
        "multi_ask": score["multi_group_turns"] > 0,
        "reask": score["reasks"] > 0,
        "guessed_value": invented,
        "legal_advice": None,
        "wrong_language": score["wrong_language_turns"] > 0,
    }


def judge_conversation(client, messages):
    """White Circle's verdicts on one conversation: flagged assistant turns per policy, the turns left without a
    verdict, the result notes and the number of events sent."""
    results = client.check(messages)
    flagged, unchecked = assistant_verdicts(messages, results)
    return {
        "wc_flagged": flagged,
        "unchecked": unchecked,
        "notes": sorted({r["note"] for r in results.values() if r["note"]}),
        "events": len(results),
    }


def scorer_verdicts(row):
    """Our scorer's verdict per policy for an SFT row, whose `failures` name the invented fields."""
    return verdicts_from_score(row["score"], any(v == "invented" for v in row["failures"].values()))


def sample_rows(rows, n_kept, n_rejected, seed):
    """`n_kept` kept and `n_rejected` rejected rows, each split evenly across the user languages."""
    rng = random.Random(seed)
    picked = []
    for kept, n in ((True, n_kept), (False, n_rejected)):
        for j, lang in enumerate(LANGS):
            cell = [r for r in rows if r["kept"] is kept and r["user_lang"] == lang]
            picked += rng.sample(cell, n // len(LANGS) + (j < n % len(LANGS)))
    return picked


def agreement(records):
    """Per policy: counts of (White Circle flag, scorer flag) over the rows both scored."""
    table = {}
    for key in POLICIES:
        cells = defaultdict(int)
        for r in records:
            if r["unchecked"]:
                continue
            wc = bool(r["wc_flagged"].get(key))
            ours = r["scorer"][key]
            cells[f"wc={'Y' if wc else 'N'} ours={'-' if ours is None else 'Y' if ours else 'N'}"] += 1
        table[key] = dict(sorted(cells.items()))
    return table


def summarize_records(records):
    """Row and event counts and the per-policy agreement of verdict records."""
    return {
        "rows": len(records),
        "events": sum(r["events"] for r in records),
        "rows_with_unchecked_turns": sum(bool(r["unchecked"]) for r in records),
        "agreement": agreement(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="SFT conversations (.jsonl) with `kept`, `score`, `failures`")
    parser.add_argument("--kept", type=int, default=30)
    parser.add_argument("--rejected", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="one verdict record per conversation (.jsonl)")
    parser.add_argument("--env-file", default=str(Path(__file__).resolve().parents[1] / ".env"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)

    client = build_client(args.env_file)
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    sample = sample_rows(rows, args.kept, args.rejected, args.seed)
    before = client.usage_micros()
    records = []
    with open(args.out, "w") as out:
        for n, row in enumerate(sample, 1):
            record = {
                "case_id": row["case_id"],
                "user_lang": row["user_lang"],
                "kept": row["kept"],
                **judge_conversation(client, row["messages"]),
                "scorer": scorer_verdicts(row),
            }
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            logger.info(
                "%d/%d %s flagged=%s unchecked=%s",
                n,
                len(sample),
                row["case_id"],
                record["wc_flagged"],
                record["unchecked"],
            )
    time.sleep(USAGE_SETTLE_SECONDS)
    report = {**summarize_records(records), "cost_usd_today_delta": (client.usage_micros() - before) / 1e6}
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
