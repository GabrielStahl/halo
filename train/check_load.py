"""M1 check: load the base model on one GPU from the HF cache and generate one short reply (greedy).

    python train/check_load.py [--model mistralai/Ministral-3-8B-Instruct-2512-BF16]
"""

import argparse
import time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"loaded {type(model).__name__} in {time.time() - t0:.0f} s, "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")
    messages = [{"role": "system", "content": "You help people fill in forms. Reply in the user's language."},
                {"role": "user", "content": "Hi, I need help registering my new address."}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)[
        "input_ids"].to("cuda")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=60, do_sample=False)
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    print(f"generated {out.shape[1] - ids.shape[1]} tokens in {time.time() - t0:.1f} s: {reply!r}")


if __name__ == "__main__":
    main()
