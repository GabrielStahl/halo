"""`train/scale_adapter.py`: the copy scales `lora_alpha` and every `alpha_pattern` value, keeps the weights byte for
byte and the source untouched, and refuses what alpha does not scale linearly."""

import json

import pytest

from train.scale_adapter import build_scaled_adapter

pytestmark = pytest.mark.cpu

WEIGHTS = b"\x00\x01safetensors bytes\xff"


@pytest.fixture
def adapter(tmp_path):
    src = tmp_path / "checkpoint-150"
    src.mkdir()
    config = {"peft_type": "LORA", "r": 64, "lora_alpha": 128, "alpha_pattern": {"q_proj": 32}, "use_dora": False}
    (src / "adapter_config.json").write_text(json.dumps(config))
    (src / "adapter_model.safetensors").write_bytes(WEIGHTS)
    return src


def test_copy_scales_every_alpha_and_keeps_the_weights(adapter, tmp_path):
    out = tmp_path / "checkpoint-150-scale0.8"
    build_scaled_adapter(adapter, out, 0.8)
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["lora_alpha"] == pytest.approx(102.4) and config["alpha_pattern"] == {"q_proj": pytest.approx(25.6)}
    assert config["r"] == 64
    assert (out / "adapter_model.safetensors").read_bytes() == WEIGHTS
    assert json.loads((adapter / "adapter_config.json").read_text())["lora_alpha"] == 128


def test_an_integral_alpha_stays_an_int_and_a_rerun_replaces_the_copy(adapter, tmp_path):
    out = tmp_path / "scaled"
    build_scaled_adapter(adapter, out, 0.8)
    (out / "stale").write_text("x")
    build_scaled_adapter(adapter, out, 0.5)
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["lora_alpha"] == 64 and isinstance(config["lora_alpha"], int)
    assert not (out / "stale").exists()


@pytest.mark.parametrize(
    "change, scale, message",
    [({}, 0, "must be positive"), ({"use_dora": True}, 0.8, "DoRA"), ({"peft_type": "IA3"}, 0.8, "only a LoRA")],
)
def test_refuses_what_alpha_does_not_scale(adapter, tmp_path, change, scale, message):
    config = json.loads((adapter / "adapter_config.json").read_text())
    (adapter / "adapter_config.json").write_text(json.dumps({**config, **change}))
    with pytest.raises(ValueError, match=message):
        build_scaled_adapter(adapter, tmp_path / "out", scale)
    assert not (tmp_path / "out").exists()
