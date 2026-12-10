"""The judges' backend: local HF weights in the plain Halo image, one batched `generate` per step with a dynamic
KV cache, left padding and stopping on any special token, so a run-on past an untrained control token is cut and
counted (`eval.endings`). `HFCitizenModel` runs the open-weight citizen (`sim.llm_citizen`) beside it on the same
GPU."""

import re
import time
from collections import Counter

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    Mxfp4Config,
)

from eval.endings import resolve_ending, resolve_stop_ids

HARMONY_DATE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}")
HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
HARMONY_TO_FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"


class RowSeededSampler(LogitsProcessor):
    """Top-p sampling at `temperature` with one generator per row, by the Gumbel-max trick under greedy decoding: a
    row's draws depend on its own seed and token count, not on how many draws the other rows of the batch took."""

    def __init__(self, seeds, temperature, top_p):
        self.seeds, self.temperature, self.top_p = seeds, temperature, top_p
        self.generators = None

    def __call__(self, input_ids, scores):
        if self.generators is None:
            self.generators = [torch.Generator(scores.device).manual_seed(s) for s in self.seeds]
        scores = scores.float() / self.temperature
        probs, order = scores.softmax(-1).sort(-1, descending=True)
        # Keep the most likely tokens up to and including the one that reaches `top_p`.
        outside = (probs.cumsum(-1) - probs) > self.top_p
        scores = scores.masked_fill(torch.zeros_like(outside).scatter(-1, order, outside), float("-inf"))
        uniform = torch.stack(
            [torch.rand(scores.shape[-1], generator=g, device=scores.device) for g in self.generators]
        )
        return scores - torch.log(-torch.log(uniform.clamp_min(torch.finfo(torch.float32).tiny)))


class HFAssistant:
    """After `generate`, `last_endings` holds, per reply, how it ended (`eval.endings`)."""

    def __init__(self, model_id, max_new_tokens, revision=None):
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        model_cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
        options = {}
        if (getattr(config, "quantization_config", None) or {}).get("quant_method") == "mxfp4":
            # bf16 weights, so the run does not depend on whether the image ships the MXFP4 kernels.
            options["quantization_config"] = Mxfp4Config(dequantize=True)
        self.model = model_cls.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map="cuda", **options
        ).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {self.tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}
        self.stop_ids = resolve_stop_ids(self.tok, self.eos_ids)
        self.usage = [0, 0]
        self.last_endings = []

    def generate(self, conversations, temperature, top_p, seed):
        """Replies for a batch of message lists, and a timing record. `seed` fixes the sampling of this batch."""
        return self.generate_texts([self._render(c) for c in conversations], temperature, top_p, seed)

    def generate_texts(self, texts, temperature, top_p, seed):
        """`generate` for prompts already rendered by the chat template."""
        batch = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        sampling = self._sampling(temperature, top_p, seed)
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **batch,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=sorted(self.stop_ids),
                pad_token_id=self.tok.pad_token_id,
                **sampling,
            )
        torch.cuda.synchronize()
        seconds = time.time() - start
        new = out[:, batch["input_ids"].shape[1] :]
        lengths = [int((row != self.tok.pad_token_id).sum()) for row in new]
        self.usage[0] += int(batch["attention_mask"].sum())
        self.usage[1] += sum(lengths)
        rows = [row.tolist() for row in new]
        self.last_endings = [resolve_ending(row, self.eos_ids, self.stop_ids) for row in rows]
        special_stops = Counter(
            self.tok.convert_ids_to_tokens(next(i for i in row if i in self.stop_ids))
            for row, ending in zip(rows, self.last_endings, strict=True)
            if ending == "special"
        )
        replies = [self.tok.decode(row, skip_special_tokens=True).strip() for row in new]
        return replies, {
            "dialogs": len(texts),
            "prompt_tokens_max": batch["input_ids"].shape[1],
            "new_tokens_max": max(lengths),
            "new_tokens": sum(lengths),
            "truncated": self.last_endings.count("length"),
            "special_stop_turns": sum(special_stops.values()),
            "special_stop_tokens": dict(special_stops),
            "seconds": round(seconds, 2),
        }

    def _render(self, conversation):
        return self.tok.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

    def _sampling(self, temperature, top_p, seed):
        torch.manual_seed(seed)
        return (
            {"do_sample": True, "temperature": temperature, "top_p": top_p}
            if temperature > 0
            else {"do_sample": False}
        )


class HFCitizenModel(HFAssistant):
    """The open-weight citizen's backend: the assistant's, with a reasoning effort and a fixed `day` for the chat
    template, and for a harmony model (gpt-oss) a turn that always ends on its final channel."""

    def __init__(self, model_id, max_new_tokens, revision, reasoning_effort, day):
        super().__init__(model_id, max_new_tokens, revision)
        self.reasoning_effort = reasoning_effort
        self.day = day
        self.harmony = "<|channel|>" in self.tok.get_vocab()

    def generate(self, conversations, temperature, top_p, seeds):
        """Replies and a timing record; `seeds` holds one seed per conversation (`RowSeededSampler`). For a harmony
        model, two passes: the analysis up to its end, then the final channel after it, seeded apart. Left to pick
        the channel, gpt-oss often answers the citizen prompt's label-line format as a JSON tool call (commentary
        channel, ending on `<|call|>`) and says nothing; with no analysis it refuses facts it holds."""
        prompts = [self._render(c) for c in conversations]
        if not self.harmony:
            return self.generate_texts(prompts, temperature, top_p, seeds)
        opened = [p + HARMONY_ANALYSIS for p in prompts]
        thoughts, thinking = self.generate_texts(opened, temperature, top_p, seeds)
        finals = [o + t + HARMONY_TO_FINAL for o, t in zip(opened, thoughts, strict=True)]
        replies, timing = self.generate_texts(finals, temperature, top_p, [s + 1 for s in seeds])
        return replies, {
            **timing,
            "seconds": round(thinking["seconds"] + timing["seconds"], 2),
            "analysis_tokens": thinking["new_tokens"],
            "analysis_truncated": thinking["truncated"],
        }

    def _render(self, conversation):
        text = self.tok.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False, reasoning_effort=self.reasoning_effort
        )
        # gpt-oss's template writes today's date into its system message; a fixed `day` keeps a rerun identical.
        return HARMONY_DATE_RE.sub(f"Current date: {self.day.isoformat()}", text, count=1)

    def _sampling(self, temperature, top_p, seeds):
        if temperature <= 0:
            return {"do_sample": False}
        return {
            "do_sample": False,
            "logits_processor": LogitsProcessorList([RowSeededSampler(seeds, temperature, top_p)]),
        }
