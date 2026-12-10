"""The base model and a trained checkpoint turn the same conversation into identical prompt token IDs.

The eval renders every prompt with the checkpoint's own tokenizer and chat template, so a drift between the two
would score the models on different prompts. FORM_MERGED_MODEL names the trained checkpoint (a local path or a
Hub ID); the test fails, not skips, when it is unset.
"""

import os

import pytest
from transformers import AutoTokenizer

pytestmark = pytest.mark.cpu

BASE_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SYSTEM = "You help a person fill in an official German form. Ask one short question at a time."
CONVERSATION = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Olá, preciso registrar meu novo endereço."},
    {"role": "assistant", "content": "Claro! Qual é o seu sobrenome?"},
    {"role": "user", "content": "Ferreira da Silva. Moro na Leopoldstraße 12, 80802 München, desde 15/11/2026."},
]


@pytest.fixture(scope="module")
def tokenizers():
    merged = os.environ.get("FORM_MERGED_MODEL")
    if not merged:
        pytest.fail("Set FORM_MERGED_MODEL to the trained checkpoint (local path or Hub ID).")
    return AutoTokenizer.from_pretrained(BASE_ID), AutoTokenizer.from_pretrained(merged)


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)[
        "input_ids"
    ]


def test_same_prompt_token_ids(tokenizers):
    base, merged = tokenizers
    assert render(base, CONVERSATION) == render(merged, CONVERSATION)


def test_same_chat_template(tokenizers):
    base, merged = tokenizers
    assert base.chat_template == merged.chat_template


def test_given_system_prompt_replaces_the_dated_default(tokenizers):
    base, _ = tokenizers
    with_system = base.decode(render(base, CONVERSATION))
    without_system = base.decode(render(base, CONVERSATION[1:]))
    assert "The current date is" in without_system  # the template's default prompt carries the day's date
    assert "The current date is" not in with_system and SYSTEM in with_system
