"""A copy of a LoRA checkpoint whose merge adds `scale` times the trained update: `lora_alpha` (and every
`alpha_pattern` value) multiplied by `scale` in the copy's `adapter_config.json`, the weights untouched. PEFT's
scaling is `lora_alpha / r` (or `/ sqrt(r)` under rsLoRA), so the merged delta scales linearly with it.

python train/scale_adapter.py --adapter CK/checkpoint-150 --scale 0.8 --out CK/checkpoint-150-scale0.8
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

CONFIG = "adapter_config.json"


def _scaled(alpha, scale):
    value = alpha * scale
    return int(value) if float(value).is_integer() else value


def build_scaled_adapter(adapter, out, scale):
    """Copies `adapter` to `out` (replacing it) with its LoRA alphas multiplied by `scale`; returns the new config.
    Raises on a non-positive scale, a non-LoRA adapter, and DoRA, whose magnitude vector does not scale with alpha."""
    if scale <= 0:
        raise ValueError(f"--scale must be positive, got {scale}")
    config = json.loads((Path(adapter) / CONFIG).read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError(f"{adapter}: peft_type is {config.get('peft_type')!r}; only a LoRA adapter scales by alpha")
    if config.get("use_dora"):
        raise ValueError(f"{adapter}: a DoRA adapter's merge is not linear in lora_alpha")
    config["lora_alpha"] = _scaled(config["lora_alpha"], scale)
    config["alpha_pattern"] = {k: _scaled(v, scale) for k, v in (config.get("alpha_pattern") or {}).items()}
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(adapter, out)
    (out / CONFIG).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True, help="a saved LoRA checkpoint directory")
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = build_scaled_adapter(args.adapter, args.out, args.scale)
    sys.stdout.write(f"{args.out}: lora_alpha {config['lora_alpha']} (scale {args.scale}), r {config.get('r')}\n")


if __name__ == "__main__":
    main()
