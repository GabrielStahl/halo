"""Assistant backends for the eval that need no GPU: an OpenAI-compatible chat API (the frontier reference row,
and smoke tests). The batched HF backend lives in `eval.hf_generate`."""

import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Client errors worth retrying; every 5xx (a provider's or a proxy's, such as Cloudflare's 520) is retried too,
# except those a retry cannot fix.
RETRY_CODES = (408, 429)
PERMANENT_SERVER_CODES = (501, 505)
ATTEMPTS = 6
BACKOFF_SECONDS = 3
# Most seconds of random delay added to a backoff, so parallel requests do not retry in step.
MAX_JITTER_SECONDS = 1.0
API_WORKERS = 8
ENV_LINE_RE = re.compile(r"^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$")


def load_env(path):
    """Reads KEY=value lines; the eval reads its keys from `.env` itself and never prints them."""
    env = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            m = ENV_LINE_RE.match(line)
            if m and not line.lstrip().startswith("#"):
                env[m.group(1)] = m.group(2).strip("'\"")
    return env


def is_retryable(status):
    return status in RETRY_CODES or (500 <= status < 600 and status not in PERMANENT_SERVER_CODES)


def _retry_after(error):
    """Seconds a 429's `Retry-After` header asks to wait, or None (absent, another status, or an HTTP date)."""
    value = error.headers.get("Retry-After") if error.code == 429 and error.headers else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


class ApiAssistant:
    """Batched calls to `<base_url>/chat/completions`, one request per dialog, run in parallel. After `generate`,
    `last_endings` holds, per reply, "length" when it stopped at `max_new_tokens`, else "eos": the server stops on
    its own end tokens and hides which one, so "special" (`eval.endings`) is never reported here."""

    def __init__(self, base_url, key, model, max_new_tokens, urlopen=urllib.request.urlopen, sleep=time.sleep):
        self.base_url, self.key, self.model, self.max_new_tokens = base_url.rstrip("/"), key, model, max_new_tokens
        self.urlopen, self.sleep = urlopen, sleep
        self.usage = [0, 0, 0]  # prompt, completion, prompt tokens read from the provider's cache
        self.last_endings = []

    def chat(self, messages, temperature, top_p, seed):
        """One completion for one message list."""
        return self.complete(messages, temperature, top_p, seed)[0]

    def complete(self, messages, temperature, top_p, seed):
        """One completion for one message list and whether the provider cut it at `max_new_tokens`."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": self.max_new_tokens,
        }
        body["random_seed" if "mistral.ai" in self.base_url else "seed"] = seed
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        for attempt in range(ATTEMPTS):
            wait = None
            try:
                with self.urlopen(req, timeout=120) as r:
                    data = json.load(r)
                usage = data.get("usage") or {}
                self.usage[0] += usage.get("prompt_tokens", 0)
                self.usage[1] += usage.get("completion_tokens", 0)
                self.usage[2] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                choice = data["choices"][0]
                content = choice["message"]["content"]
                if isinstance(content, list):  # reasoning models return chunks; keep the visible text
                    content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
                return content or "", choice.get("finish_reason") == "length"
            except urllib.error.HTTPError as e:
                if not is_retryable(e.code) or attempt == ATTEMPTS - 1:
                    raise RuntimeError(f"API error {e.code} for {self.model}: {e.read().decode()[:300]}") from e
                wait = _retry_after(e)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == ATTEMPTS - 1:
                    raise RuntimeError(f"network error for {self.model}: {e}") from e
            if wait is None:
                wait = 2**attempt * BACKOFF_SECONDS
            self.sleep(wait + random.uniform(0, MAX_JITTER_SECONDS))
        raise AssertionError("unreachable")

    def generate(self, conversations, temperature, top_p, seed):
        """Replies for a batch of message lists, and a timing record; sets `last_endings`."""
        start = time.time()
        with ThreadPoolExecutor(API_WORKERS) as pool:
            results = list(
                pool.map(lambda ic: self.complete(ic[1], temperature, top_p, seed + ic[0]), enumerate(conversations))
            )
        self.last_endings = ["length" if truncated else "eos" for _, truncated in results]
        return [reply for reply, _ in results], {
            "dialogs": len(conversations),
            "truncated": self.last_endings.count("length"),
            "seconds": round(time.time() - start, 2),
        }
