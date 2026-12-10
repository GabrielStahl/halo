"""How a generated turn ended, from token ids and a fake tokenizer (no torch), and the loud check."""

import logging
from types import SimpleNamespace

import pytest

from eval.endings import resolve_ending, resolve_stop_ids, verify_clean_stops

pytestmark = pytest.mark.cpu

EOS, PAD = 2, 11


class FakeTokenizer:
    """Named specials bos 1, eos 2, pad 11; control tokens 3 ([INST]) and 35 (<SPECIAL_35>) added as special, 40
    added as a plain word."""

    all_special_ids = [1, EOS, PAD]
    added_tokens_decoder = {
        1: SimpleNamespace(special=True),
        EOS: SimpleNamespace(special=True),
        3: SimpleNamespace(special=True),
        35: SimpleNamespace(special=True),
        40: SimpleNamespace(special=False),
        PAD: SimpleNamespace(special=True),
    }


def test_stop_ids_are_every_special_token_and_no_plain_added_one():
    assert resolve_stop_ids(FakeTokenizer(), {EOS, 7}) == {1, EOS, 3, 7, PAD, 35}


@pytest.mark.parametrize(
    "ids, ending",
    [
        ([500, 501, EOS, PAD, PAD], "eos"),
        ([500, 7], "eos"),
        ([500, 35, EOS, PAD], "special"),
        ([500, 35, PAD, PAD], "special"),
        ([3, 500, EOS], "special"),
        ([500, 40, 501, 502], "length"),
    ],
)
def test_ending_is_the_kind_of_the_first_stop_token(ids, ending):
    stop_ids = resolve_stop_ids(FakeTokenizer(), {EOS, 7})
    assert resolve_ending(ids, {EOS, 7}, stop_ids) == ending


def test_clean_stops_pass_silently(caplog):
    with caplog.at_level(logging.WARNING):
        verify_clean_stops(0, required=True)
    assert not caplog.records


def test_special_stops_warn_and_fail_when_required(caplog):
    with caplog.at_level(logging.WARNING):
        verify_clean_stops(3, required=False)
    assert "3 generated turns" in caplog.text
    with pytest.raises(SystemExit, match="3 generated turns"):
        verify_clean_stops(3, required=True)
