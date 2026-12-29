# SPDX-License-Identifier: Apache-2.0
"""Decode speed per setup from the engine's request lines (logs/df-<name>.log, harness/dfcheck.py).

A request line: "... done from ... prompt=P (cache C) gen=G ... ttft=Xs R tok/s Ts". The decode rate of
a setup is all its generated tokens over all its decode time (G / R summed), so long answers count more.
Also prints any draft-acceptance lines the engine wrote.

usage: python -I dfspeed.py [name ...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
LINE = re.compile(r"done from .*?prompt=(\d+).*?gen=(\d+).*?ttft=([\d.]+)s ([\d.]+) tok/s")


def main() -> None:
    names = sys.argv[1:] or ["stock", "stock-df", "eg", "eg-df"]
    base = None
    for n in names:
        log = WORK / "logs" / f"df-{n}.log"
        if not log.is_file():
            print(f"{n:9s} no log")
            continue
        gen = secs = 0.0
        reqs = 0
        accept = []
        for l in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = LINE.search(l)
            if m:
                g, r = int(m[2]), float(m[4])
                if g and r:
                    gen += g
                    secs += g / r
                    reqs += 1
            elif re.search(r"accept", l, re.I) and "draft" in l.lower():
                accept.append(l.strip()[:200])
        rate = gen / secs if secs else 0.0
        if base is None:
            base = rate
        print(f"{n:9s} {reqs:3d} requests, {int(gen):6d} tokens, decode {rate:6.1f} tok/s"
              f"  ({rate / base:4.2f}x the first)")
        for a in accept[-2:]:
            print("          " + a)


if __name__ == "__main__":
    main()
