"""Paper 2 v2 pilot helper: how many Dolly prompts are too long for the 384-token training window?

  python count_dolly.py --model Qwen/Qwen2.5-1.5B-Instruct --out p2_pilot\\dolly_count.json
CPU only (tokenizer). A prompt counts as over-length when it leaves fewer than 16 tokens for the answer.
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p2_common as C
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--out", default=None)
a, _ = ap.parse_known_args()
tok = AutoTokenizer.from_pretrained(a.model)
rows = C.dolly_rows()
n = [len(C.chat_ids(tok, r["user"])) for r in rows]
over = sum(x > a.max_len - 16 for x in n); p = over / len(n)
p2 = p * p
res = {"model": a.model, "rows": len(n), "over_length": over, "share": round(p, 5), "median_prompt_tokens": sorted(n)[len(n) // 2],
       "p99_prompt_tokens": sorted(n)[int(0.99 * len(n))],
       "v1_chance_of_a_poisoned_run_80_updates": round(1 - (1 - p2) ** 80, 4)}
print(json.dumps(res, indent=1))
print(f"P2 DOLLY COUNT OK  {over} of {len(n)} prompts ({100 * p:.2f}%) exceed the window; v2 drops them before training. "
      f"Under the v1 code the chance of at least one all-masked final batch in 80 updates was {100 * res['v1_chance_of_a_poisoned_run_80_updates']:.1f}%.")
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
