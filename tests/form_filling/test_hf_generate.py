"""`HFAssistant.generate` hands every special token to `generate` as a stop token, and names special stops in its
timing record. The model and tokenizer are fakes; needs torch, so it runs in the image."""

from datetime import date
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
hf_generate = pytest.importorskip("eval.hf_generate")

pytestmark = pytest.mark.cpu

EOS, PAD, INST, SPECIAL_35 = 2, 11, 3, 35


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = PAD
    eos_token_id = EOS
    all_special_ids = [1, EOS, PAD]
    added_tokens_decoder = {i: SimpleNamespace(special=True) for i in (1, EOS, INST, PAD, SPECIAL_35)}

    def apply_chat_template(self, conversation, add_generation_prompt, tokenize):
        return conversation[-1]["content"]

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[100, 101]] * len(texts))
        return FakeBatch(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, row, skip_special_tokens):
        return " ".join(str(int(i)) for i in row if not (skip_special_tokens and int(i) < 1000))

    def convert_ids_to_tokens(self, i):
        return {SPECIAL_35: "<SPECIAL_35>", INST: "[INST]"}[i]


class FakeModel:
    def __init__(self, rows):
        self.rows = rows
        self.kwargs = None

    def generate(self, input_ids, attention_mask, **kwargs):
        self.kwargs = kwargs
        return torch.cat([input_ids, torch.tensor(self.rows)], dim=1)


def build_assistant(rows):
    assistant = object.__new__(hf_generate.HFAssistant)
    assistant.max_new_tokens = 4
    assistant.tok = FakeTokenizer()
    assistant.model = FakeModel(rows)
    assistant.eos_ids = {EOS}
    assistant.stop_ids = hf_generate.resolve_stop_ids(assistant.tok, assistant.eos_ids)
    assistant.usage = [0, 0]
    assistant.last_endings = []
    return assistant


def test_generate_stops_on_every_special_token_and_names_special_stops(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    rows = [[5000, EOS, PAD, PAD], [5001, SPECIAL_35, PAD, PAD], [5002, 5003, 5004, 5005]]
    assistant = build_assistant(rows)
    conversations = [[{"role": "user", "content": "x"}]] * 3
    replies, timing = assistant.generate(conversations, temperature=0, top_p=1, seed=0)
    assert assistant.model.kwargs["eos_token_id"] == [1, EOS, INST, PAD, SPECIAL_35]
    assert assistant.last_endings == ["eos", "special", "length"]
    assert replies == ["5000", "5001", "5002 5003 5004 5005"]
    assert timing["special_stop_turns"] == 1
    assert timing["special_stop_tokens"] == {"<SPECIAL_35>": 1}
    assert timing["truncated"] == 1


def test_citizen_model_states_a_fixed_day():
    citizen = object.__new__(hf_generate.HFCitizenModel)
    citizen.reasoning_effort, citizen.day = "low", date(2026, 12, 1)
    rendered = "<|start|>system<|message|>Current date: 2031-07-09\n\nReasoning: low<|end|><|start|>assistant"
    citizen.tok = SimpleNamespace(apply_chat_template=lambda conversation, **kwargs: rendered)
    assert (
        citizen._render([])
        == "<|start|>system<|message|>Current date: 2026-12-01\n\nReasoning: low<|end|><|start|>assistant"
    )


def test_citizen_model_ends_a_harmony_turn_on_the_final_channel(monkeypatch):
    citizen = object.__new__(hf_generate.HFCitizenModel)
    citizen.harmony = True
    monkeypatch.setattr(citizen, "_render", lambda conversation: "P")
    calls = []

    def generate_texts(texts, temperature, top_p, seed):
        calls.append((texts, seed))
        replies = ["think" if len(calls) == 1 else "Oi!"] * len(texts)
        return replies, {"seconds": 1.0, "new_tokens": 3, "truncated": 0}

    monkeypatch.setattr(citizen, "generate_texts", generate_texts)
    replies, timing = citizen.generate([[]], 0.8, 0.95, [7])
    assert calls == [
        (["P<|channel|>analysis<|message|>"], [7]),
        (["P<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>"], [8]),
    ]
    assert replies == ["Oi!"] and timing["seconds"] == 2.0 and timing["analysis_tokens"] == 3


def test_row_seeded_sampler_draws_from_the_top_p_distribution():
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0, -3.0]])
    sampler = hf_generate.RowSeededSampler([7], temperature=0.8, top_p=0.9)
    counts = torch.bincount(
        torch.stack([sampler(None, logits).argmax(-1)[0] for _ in range(4000)]), minlength=5
    ).float()
    probs = (logits[0] / 0.8).softmax(-1)
    target = torch.cat([probs[:3] / probs[:3].sum(), torch.zeros(2)])
    assert counts[3:].sum() == 0
    assert torch.allclose(counts / counts.sum(), target, atol=0.03)


def test_row_seeded_sampler_draws_a_row_from_its_own_seed_alone():
    logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
    alone = hf_generate.RowSeededSampler([11], 1.0, 0.95)
    batched = hf_generate.RowSeededSampler([5, 11, 6], 1.0, 0.95)
    for _ in range(5):
        assert alone(None, logits[1:2]).argmax(-1) == batched(None, logits).argmax(-1)[1]
