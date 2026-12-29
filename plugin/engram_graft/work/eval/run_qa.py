# SPDX-License-Identifier: Apache-2.0
"""Run eval/qa.jsonl against a running server (greedy, few-shot, closed book) and score it.

  run   --port P --out FILE [--set qa-hard.jsonl] one condition: FILE gets one JSON line per item
  score FILE [FILE...]                            accuracy per file and per category
  pair  BASE CAND                                 paired comparison: wins, losses, exact McNemar p

Prompt: five fixed Q/A examples, then "Q: <question>\\nA:"; the answer is the text up to the first
newline. Correct when an accepted answer occurs in it as a whole word sequence after folding case,
accents and punctuation (eval/make_qa.py).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import srv  # noqa: E402


_LETTERS = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "đ": "d", "Đ": "D",
                          "ł": "l", "Ł": "L", "þ": "th", "ð": "d", "œ": "oe", "Œ": "OE"})


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(_LETTERS))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9.+\-/()_ ]+", " ", s.replace("'", "").replace("’", ""))
    return " " + re.sub(r"\s+", " ", s).strip() + " "


def correct(ans: str, accepted: list[str]) -> bool:
    a = fold(ans).replace(".", " ").replace(",", " ")
    a = " " + re.sub(r"\s+", " ", a).strip() + " "
    for x in accepted:
        t = fold(x).strip()
        t2 = re.sub(r"\s+", " ", t.replace(",", " ")).strip()
        if f" {t} " in fold(ans) or f" {t2} " in a or (t.replace(".", " ").strip() and f" {t.replace('.', ' ').strip()} " in a):
            return True
        # symbols such as O- and CH4 or answers glued to punctuation: compare the bare token too
        if re.search(r"(^|[^a-z0-9])" + re.escape(t) + r"($|[^a-z0-9])", fold(ans)):
            return True
    return False


def prompt(q: str) -> str:
    shots = json.loads((HERE / "shots.json").read_text(encoding="utf-8"))
    return "".join(f"Q: {sq}\nA: {sa}\n\n" for sq, sa in shots) + f"Q: {q}\nA:"


def run(port: int, out: Path, max_tokens: int, qset: str) -> None:
    items = [json.loads(l) for l in (HERE / qset).open(encoding="utf-8")]
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            body = {"model": "muse-glimmer-1.5", "prompt": prompt(it["q"]), "max_tokens": max_tokens,
                    "temperature": 0, "top_k": 1, "seed": 1, "stop": ["\n"]}
            r = srv.post(port, "/v1/completions", body)
            text = r["choices"][0]["text"]
            ans = text.split("\n")[0].strip()
            f.write(json.dumps({"id": it["id"], "cat": it["cat"], "ans": ans,
                                "ok": correct(ans, it["a"])}, ensure_ascii=False) + "\n")
    print(f"{len(items)} items -> {out} in {time.time() - t0:.1f}s")


def keys() -> dict:
    out = {}
    for name in ("qa.jsonl", "qa-hard.jsonl"):
        for l in (HERE / name).open(encoding="utf-8"):
            o = json.loads(l)
            out[o["id"]] = o
    return out


def load(p: str) -> dict:
    """A run's answers, re-scored against the current key (so a key fix applies to old runs)."""
    k = keys()
    d = {o["id"]: o for o in (json.loads(l) for l in open(p, encoding="utf-8"))}
    for i, o in d.items():
        if i in k:
            o["ok"] = correct(o["ans"], k[i]["a"])
    return d


def score(files: list[str]) -> None:
    for p in files:
        d = load(p)
        cats: dict[str, list[int]] = {}
        for o in d.values():
            c = cats.setdefault(o["cat"], [0, 0])
            c[0] += o["ok"]
            c[1] += 1
        tot = sum(c[0] for c in cats.values()), sum(c[1] for c in cats.values())
        per = "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in cats.items())
        print(f"{p}: {tot[0]}/{tot[1]} = {100 * tot[0] / tot[1]:.1f}%   {per}")


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar: binomial(b + c, 1/2) on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pair(base: str, cand: str) -> None:
    a, b = load(base), load(cand)
    ids = sorted(set(a) & set(b))
    win = [i for i in ids if b[i]["ok"] and not a[i]["ok"]]
    loss = [i for i in ids if a[i]["ok"] and not b[i]["ok"]]
    changed = [i for i in ids if a[i]["ans"] != b[i]["ans"]]
    acc_a = sum(a[i]["ok"] for i in ids) / len(ids)
    acc_b = sum(b[i]["ok"] for i in ids) / len(ids)
    print(f"{cand} vs {base}: {100 * acc_b:.1f}% vs {100 * acc_a:.1f}% ({100 * (acc_b - acc_a):+.1f} pts), "
          f"{len(changed)} answers changed, {len(win)} fixed, {len(loss)} broken, "
          f"McNemar exact p = {mcnemar_p(len(win), len(loss)):.3f}")
    for i in win:
        print(f"  + {i}: {a[i]['ans']!r} -> {b[i]['ans']!r}")
    for i in loss:
        print(f"  - {i}: {a[i]['ans']!r} -> {b[i]['ans']!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, default=8011)
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=16)
    r.add_argument("--set", default="qa.jsonl", help="qa.jsonl or qa-hard.jsonl")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    p = sub.add_parser("pair")
    p.add_argument("base")
    p.add_argument("cand")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.port, Path(a.out), a.max_tokens, a.set)
    elif a.cmd == "score":
        score(a.files)
    else:
        pair(a.base, a.cand)


if __name__ == "__main__":
    main()
