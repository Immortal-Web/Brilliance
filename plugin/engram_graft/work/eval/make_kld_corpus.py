# SPDX-License-Identifier: Apache-2.0
"""eval/kld-corpus.jsonl for radiance --kld-record / --kld-ref (core/kld.h): {"prompt", "score_from", "source"}.

Sources (all local; nothing downloaded):
  qa/<id>     the QA items (qa.jsonl, qa-hard.jsonl) as the run_qa prompt + " " + the key's first answer;
              only the answer's tokens are scored (score_from = the last prompt token), so the measure is
              log p(answer | question), the likelihood form of the QA eval, which is not at its ceiling.
  docs/<f>    Brilliance-src/docs/*.md, cut into ~6000-character pieces (technical English)
  readme/<p>  package descriptions from the venv's *.dist-info/METADATA (README prose)
  code/<m>    CPython standard-library modules from the toolchain (Python source)
Everything else is scored from position 0. Token positions are computed with the Muse tokenizer
(data/muse, add_special_tokens=False), which is how the engine tokenises a corpus prompt;
eval/kld_report.py checks the engine's recorded token counts against these.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0, str(HERE))
import run_qa  # noqa: E402

PIECE = 6000


def pieces(text: str, n: int) -> list[str]:
    out, i = [], 0
    while i < len(text) and len(out) < n:
        j = min(len(text), i + PIECE)
        k = text.rfind("\n", i + PIECE // 2, j)
        j = k + 1 if k > 0 and j < len(text) else j
        out.append(text[i:j])
        i = j
    return out


def main() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(WORK / "data" / "muse"))
    docs = []

    for name in ("qa.jsonl", "qa-hard.jsonl"):
        for l in (HERE / name).open(encoding="utf-8"):
            it = json.loads(l)
            pre = run_qa.prompt(it["q"])
            full = pre + " " + it["a"][0]
            a = tok.encode(pre, add_special_tokens=False)
            b = tok.encode(full, add_special_tokens=False)
            assert b[:len(a)] == a, it["id"]
            docs.append({"prompt": full, "score_from": len(a) - 1, "source": f"qa/{it['id']}",
                         "n_tok": len(b)})

    for f in sorted((ROOT / "Brilliance-src" / "docs").glob("*.md")):
        for k, p in enumerate(pieces(f.read_text(encoding="utf-8", errors="replace"), 1)):
            docs.append({"prompt": p, "score_from": 0, "source": f"docs/{f.stem}/{k}"})

    n = 0
    for f in sorted((WORK / ".venv" / "Lib" / "site-packages").glob("*.dist-info/METADATA")):
        body = f.read_text(encoding="utf-8", errors="replace").split("\n\n", 1)
        if len(body) < 2 or len(body[1]) < 3000:
            continue
        docs.append({"prompt": pieces(body[1], 1)[0], "score_from": 0, "source": f"readme/{f.parent.name}"})
        n += 1
        if n >= 12:
            break

    lib = ROOT / "Brilliance-src" / ".toolchain" / "python" / "Lib"
    for m in ("textwrap", "heapq", "bisect", "functools", "fractions", "calendar", "shlex", "difflib",
              "ipaddress", "statistics", "string", "json/decoder", "csv", "colorsys"):
        f = lib / f"{m}.py"
        if f.exists():
            docs.append({"prompt": pieces(f.read_text(encoding="utf-8"), 1)[0], "score_from": 0,
                         "source": f"code/{m}"})

    for d in docs:
        if "n_tok" not in d:
            d["n_tok"] = len(tok.encode(d["prompt"], add_special_tokens=False))
    out = HERE / "kld-corpus.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({k: d[k] for k in ("prompt", "score_from", "source")}, ensure_ascii=False) + "\n")
    with (HERE / "kld-corpus.ntok.json").open("w", encoding="utf-8") as f:
        json.dump({d["source"]: d["n_tok"] for d in docs}, f)
    kinds: dict[str, list[int]] = {}
    for d in docs:
        k = kinds.setdefault(d["source"].split("/")[0], [0, 0, 0])
        k[0] += 1
        k[1] += d["n_tok"]
        k[2] += d["n_tok"] - 1 - d["score_from"]
    for k, (nd, nt, ns) in kinds.items():
        print(f"{k}: {nd} documents, {nt} tokens, {ns} scored positions")
    print("->", out)


if __name__ == "__main__":
    main()
