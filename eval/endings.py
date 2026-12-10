"""How a generated turn ended: on an end-of-sequence token ("eos"), on any other special or control token of the
tokenizer ("special": a token the chat template never puts at a turn's end, such as an untrained `<SPECIAL_35>`)
or at the token cap ("length"); and the loud check on "special" endings."""

import logging

logger = logging.getLogger(__name__)


def resolve_stop_ids(tok, eos_ids):
    """Every token id generation stops on: `eos_ids`, the tokenizer's named special tokens and every added token
    it marks special (control tokens included)."""
    return set(eos_ids) | set(tok.all_special_ids) | {i for i, t in tok.added_tokens_decoder.items() if t.special}


def resolve_ending(ids, eos_ids, stop_ids):
    """The ending of one generated row of token ids: the kind of its first stop token, "length" without one."""
    stop = next((i for i in ids if i in stop_ids), None)
    if stop is None:
        return "length"
    return "eos" if stop in eos_ids else "special"


def verify_clean_stops(count, required):
    """Warns when `count` turns ended on a special token other than EOS; with `required`, exits non-zero."""
    if not count:
        return
    message = (
        f"{count} generated turns ended on a special token other than EOS (an untrained control token emitted "
        "instead of the end of turn, or a chat-template token such as [TOOL_CALLS]); special_stop_tokens in the "
        "result file's timings names them"
    )
    logger.warning(message)
    if required:
        raise SystemExit(message)
