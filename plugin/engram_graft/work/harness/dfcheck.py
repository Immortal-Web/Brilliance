# SPDX-License-Identifier: Apache-2.0
"""Engram graft with DFlash-2 (chain verify): greedy outputs and decode speed, four setups in turn.

  stock      profiles/df0-stock.yaml   stock home, no drafting
  stock-df   profiles/df1-stock.yaml   stock home, DFlash-2 (num-speculative-tokens: auto)
  eg         profiles/df0-eg.yaml      graft home, alpha 1, no drafting
  eg-df      profiles/df1-eg.yaml      graft home, alpha 1, DFlash-2
(muse-p1 / muse-eg-a1 with gpu-headroom-mib 128 and max-num-batched-tokens 128, to fit DFlash-2 + graft.)

Each: start radiance (srv.py), run prompts/p4.jsonl greedily (--max-tokens), stop it by its pid.
Outputs out/df-<name>.jsonl, logs logs/df-<name>.log. Compare with harness/cmp.py; speed from the logs'
"done from" lines (tok/s is the engine's decode rate).

usage: python -I dfcheck.py [--max-tokens 256] [--only name,name]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import srv  # noqa: E402

GRAFT_HOME = WORK.parent / "Brilliance" / "app" / "share" / "radiance-engram"
CONFIGS = [   # all four: gpu-headroom 128 MiB, batch 128 (fits DFlash-2 + graft)
    ("stock", "df0-stock.yaml", False),
    ("stock-df", "df1-stock.yaml", False),
    ("eg", "df0-eg.yaml", True),
    ("eg-df", "df1-eg.yaml", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--only", default="")
    ap.add_argument("--prompts", default=str(WORK / "prompts" / "p4.jsonl"))
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    for name, prof, graft in CONFIGS:
        if only and name not in only:
            continue
        log = WORK / "logs" / f"df-{name}.log"
        if log.exists():
            log.unlink()
        p = srv.start(str(WORK / "profiles" / prof), [str(GRAFT_HOME)] if graft else [], 8011, str(log),
                      "engram_graft" if graft else "")
        try:
            res = srv.greedy(8011, prompts, a.max_tokens)
        finally:
            srv.stop(p.pid)
            p.wait(timeout=120)
        out = WORK / "out" / f"df-{name}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(res)} prompts, {sum(r['secs'] for r in res):.1f}s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
