# SPDX-License-Identifier: Apache-2.0
"""Summarise --kld-ref runs against the graft-off reference (out/kld/ref), per source group.

usage: python -I kld_report.py out/kld/a1.json [out/kld/a05.json ...]

For each run and group: scored positions, mean KL(ref || run), top-1 agreement, mean NLL of the next
token for the run and for the reference, and dNLL = run - reference (negative: the run predicts the
corpus better) with a 95% paired bootstrap interval over documents (2000 resamples). QA groups also get
the answer-level view: per item, the change in log p(answer), and how many items gained or lost.
The engine's recorded token count of every document is checked against eval/kld-corpus.ntok.json (the
Muse tokenizer's), which is what placed each QA document's score_from on its answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REF = WORK / "out" / "kld" / "ref"


HARD = ("hcap", "hsub", "hyear", "hchem", "hlit", "hpeople", "hplace")   # eval/make_qa.py ITEMS_HARD


def group_of(src: str) -> str:
    if src.startswith("qa/"):
        return "qa-hard" if src[3:].startswith(HARD) else "qa"
    return src.split("/")[0]


def main() -> None:
    man = json.loads((REF / "kld.json").read_text(encoding="utf-8"))
    docs = man["docs"]
    ntok = json.loads((HERE / "kld-corpus.ntok.json").read_text(encoding="utf-8"))
    bad = [d["source"] for d in docs if ntok.get(d["source"]) != d["tokens"]]
    print(f"reference: {len(docs)} documents; engine token counts differ from the Muse tokenizer's "
          f"for {len(bad)}{': ' + ', '.join(bad[:5]) if bad else ''}")
    rng = np.random.default_rng(7)
    for run in sys.argv[1:]:
        rows = np.fromfile(run + ".rows", dtype=np.float32).reshape(-1, 4)
        print(f"\n== {run}")
        print(f"{'group':8} {'docs':>5} {'pos':>7} {'mean KL':>9} {'top-1':>7} {'NLL run':>8} {'NLL ref':>8} "
              f"{'dNLL':>9} {'95% CI':>21}")
        groups: dict[str, list] = {}
        for d in docs:
            r0 = d["row0"]
            n = d["tokens"] - 1 - d["score_from"]
            groups.setdefault(group_of(d["source"]), []).append((d["source"], rows[r0:r0 + n]))
        groups["all text"] = [x for g in ("docs", "readme", "code") for x in groups.get(g, [])]
        for g, items in groups.items():
            kl = np.concatenate([x[:, 0] for _, x in items])
            q = np.concatenate([x[:, 1] for _, x in items])
            p = np.concatenate([x[:, 2] for _, x in items])
            t1 = np.concatenate([x[:, 3] for _, x in items])
            sums = np.array([[x[:, 1].sum() - x[:, 2].sum(), len(x)] for _, x in items])
            boot = []
            for _ in range(2000):
                i = rng.integers(0, len(sums), len(sums))
                boot.append(sums[i, 0].sum() / sums[i, 1].sum())
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{g:8} {len(items):5d} {len(kl):7d} {kl.mean():9.5f} {100 * t1.mean():6.2f}% {q.mean():8.4f} "
                  f"{p.mean():8.4f} {q.mean() - p.mean():+9.5f} [{lo:+.5f}, {hi:+.5f}]")
            big = kl > 1.0
            if big.any():
                d = q[big] - p[big]
                print(f"         KL > 1 nat at {big.sum()} positions ({100 * big.mean():.2f}%): the true next token "
                      f"got likelier at {(d < 0).sum()}, less likely at {(d > 0).sum()}; their mean dNLL {d.mean():+.3f}")
            if g.startswith("qa"):
                dl = -(sums[:, 0])     # change in log p(answer) per item, nats
                print(f"         answers: log p(answer) up for {(dl > 1e-4).sum()}, down for {(dl < -1e-4).sum()}, "
                      f"same for {(np.abs(dl) <= 1e-4).sum()}; mean change {dl.mean():+.4f} nats, "
                      f"median {np.median(dl):+.4f}")


if __name__ == "__main__":
    main()
