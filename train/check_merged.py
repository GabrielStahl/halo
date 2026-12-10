"""M1 check: a merged checkpoint loads like the base model (same class, same tensor names) and generates.

    python train/check_merged.py --merged /mnt/halo/checkpoints/smoke-sft-merged [--base-revision COMMIT]
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
PROMPTS = [
    "Hi, I need help registering my new address.",
    "Olá, preciso de ajuda para registrar meu novo endereço.",
    "Hallo, ich brauche Hilfe bei der Anmeldung meiner neuen Wohnung.",
]


def tensor_names(path):
    index = Path(path) / "model.safetensors.index.json"
    return set(json.loads(index.read_text())["weight_map"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--base-revision", help="the base's commit; offline, a cache holding only that commit needs it")
    args = ap.parse_args()
    base = snapshot_download(BASE_ID, revision=args.base_revision)
    base_names, merged_names = tensor_names(base), tensor_names(args.merged)
    print(f"tensor names: base {len(base_names)}, merged {len(merged_names)}, "
          f"only in base {len(base_names - merged_names)}, only in merged {len(merged_names - base_names)}")
    tok = AutoTokenizer.from_pretrained(args.merged)
    model = AutoModelForImageTextToText.from_pretrained(args.merged, dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"loaded {type(model).__name__}, {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")
    for text in PROMPTS:
        messages = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": text}]
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)[
            "input_ids"].to("cuda")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=50, do_sample=False)
        print(f"{text!r} -> {tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)!r}")


if __name__ == "__main__":
    main()
