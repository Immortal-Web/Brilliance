# SPDX-License-Identifier: Apache-2.0
"""Deterministic test text: prose, code, numbers, Unicode, and the donor's added-token spellings.

`texts()` yields whole documents; `windows()` yields random <=256-byte UTF-8 windows of them cut at
code-point boundaries the way CausalUtf8Bridge trims (start anywhere, never mid code point)."""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Brilliance-src"

UNICODE_BITS = [
    "na\u00efve caf\u00e9 r\u00e9sum\u00e9 \u00fcber stra\u00dfe", "\u4e2d\u6587\u6587\u672c\u6d4b\u8bd5\uff0c\u5305\u542b\u6807\u70b9\u3002",
    "\u65e5\u672c\u8a9e\u306e\u3072\u3089\u304c\u306a\u3068\u30ab\u30bf\u30ab\u30ca", "\ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8",
    "\u0420\u0443\u0441\u0441\u043a\u0438\u0439 \u0442\u0435\u043a\u0441\u0442", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\u05e2\u05d1\u05e8\u05d9\u05ea", "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e",
    "emoji \U0001F600\U0001F44D\U0001F3FD \U0001F468\u200d\U0001F469\u200d\U0001F467 flags \U0001F1E6\U0001F1FA",
    "math \u2211\u222b\u221a\u2248\u2260 \u03b1\u03b2\u03b3 \u00b2\u00b3 \u2153 \u2460\u2461", "a\u0301e\u0308o\u0302 combining",
    "fullwidth \uff21\uff22\uff23\uff11\uff12\uff13 \uff5c bar", "zero\u200bwidth\u00a0nbsp\u2003em\u3000ideo",
    "digits \u0661\u0662\u0663 \u0967\u0968 \u2167 12345678901234", "tabs\tand\r\nCRLF\r\n\n\nblank lines   ",
    "\u1f00\u1f01 polytonic, \u0e44\u0e17\u0e22 thai, \u1780\u17d2\u1798\u17c2\u179a khmer",
]

ADDED = ["<think>", "</think>", "<|EOT|>", "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>",
         "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>",
         "\uff5cDSML\uff5c", "<\uff5ctool\u2581calls\u2581begin\uff5c>", "<|im_start|>", "<|endoftext|>"]


def texts(max_files: int = 120) -> list[str]:
    out: list[str] = []
    cands = sorted(SRC.glob("docs/*.md")) + sorted(SRC.glob("win/*.md")) + \
        sorted(SRC.glob("plugin/ktq/plugins/museglimmer_ktq/*.cpp")) + sorted(SRC.glob("core/text/*.cpp"))[:6] + \
        sorted(SRC.glob("tools/*.py"))[:10] + sorted(SRC.glob("win/*.ps1"))[:6]
    for p in cands[:max_files]:
        try:
            out.append(p.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            continue
    rng = random.Random(7)
    mix = []
    for i in range(400):
        parts = [rng.choice(UNICODE_BITS) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.4:
            parts.insert(rng.randint(0, len(parts)), rng.choice(ADDED))
        if rng.random() < 0.3:
            parts.append(str(rng.randint(0, 10 ** rng.randint(1, 12))))
        mix.append(rng.choice(["", " ", "\n", "  "]).join(parts))
    out.append("\n".join(mix))
    return out


def windows(seed: int = 0, n: int = 1000, max_bytes: int = 256) -> list[str]:
    rng = random.Random(seed)
    docs = [t.encode("utf-8") for t in texts() if t]
    out = []
    while len(out) < n:
        d = rng.choice(docs)
        if not d:
            continue
        end = rng.randint(1, len(d))
        ln = rng.randint(1, max_bytes)
        start = max(0, end - ln)
        while start < end and (d[start] & 0xC0) == 0x80:
            start += 1
        while end < len(d) and (d[end] & 0xC0) == 0x80:
            end += 1
        s = d[start:end]
        if not s:
            continue
        out.append(s.decode("utf-8"))
    return out
