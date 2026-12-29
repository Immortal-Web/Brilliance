# SPDX-License-Identifier: Apache-2.0
"""Prefill and decode speed of a running server, greedy, with no prefix-cache help.

  python -I speed.py --port 8011 --out FILE [--runs 3]

Each run starts its prompts with "Run <k> <tag>." so no run reuses another's cached prefix.
  prefill: the long prompt (prompts/p4.jsonl L1, ~3.5k tokens), max_tokens 1: tokens / wall seconds.
  decode:  a short prompt, max_tokens 1 and then 257: (completion tokens - 1) / (t257 - t1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import srv  # noqa: E402

WORK = HERE.parent


def req(port: int, prompt: str, max_tokens: int) -> tuple[float, dict]:
    body = {"model": "muse-glimmer-1.5", "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0, "top_k": 1, "seed": 1}
    t0 = time.perf_counter()
    r = srv.post(port, "/v1/completions", body)
    return time.perf_counter() - t0, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tag", default=str(int(time.time())))
    a = ap.parse_args()
    long = next(json.loads(l) for l in (WORK / "prompts" / "p4.jsonl").open(encoding="utf-8")
                if json.loads(l)["id"] == "L1")["prompt"]
    short = "Write a detailed history of the printing press, from Gutenberg to the present day.\n\n"
    res = []
    for k in range(a.runs):
        pre = f"Run {k} {a.tag}. "
        tp, rp = req(a.port, pre + long, 1)
        n_p = rp["usage"]["prompt_tokens"]
        t1, _ = req(a.port, pre + short, 1)
        t2, r2 = req(a.port, pre + short, 257)
        n_c = r2["usage"]["completion_tokens"]
        res.append({"run": k, "prefill_tokens": n_p, "prefill_s": tp, "prefill_tok_s": n_p / tp,
                    "decode_tokens": n_c - 1, "decode_s": t2 - t1, "decode_tok_s": (n_c - 1) / (t2 - t1)})
        print(f"run {k}: prefill {n_p} tok in {tp:.2f} s = {n_p / tp:.0f} tok/s; decode {n_c - 1} tok "
              f"in {t2 - t1:.2f} s = {(n_c - 1) / (t2 - t1):.1f} tok/s", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    dec = [r["decode_tok_s"] for r in res]
    pf = [r["prefill_tok_s"] for r in res]
    print(f"mean: prefill {sum(pf) / len(pf):.0f} tok/s, decode {sum(dec) / len(dec):.1f} tok/s")


if __name__ == "__main__":
    main()
