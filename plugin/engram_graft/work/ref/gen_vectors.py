# SPDX-License-Identifier: Apache-2.0
"""Test vectors for the engine's graft, from the reference's own code (run_engram_pytorch.py).

  vec/muse-id2b.bin       load_recipient_id_to_bytes over the Muse tokenizer, flat:
                          b"MID2B001", u32 n, u32 offsets[n + 1], bytes. Length 0 = absent (skipped).
  vec/pipeline.jsonl      Muse token streams through the hook's per-token loop (BOS skip, id2b,
                          CausalUtf8Bridge.step, Layer1EngramReader.hash_window): per position the
                          window (hex, or null) and the 24 row ids (or null).
  vec/donor_tok.jsonl     text -> donor ids (tokenizers, add_special_tokens=False)
  vec/gate.npz            h, e, valid + the hook's bf16 output and the f64 ideal, real adapter.
"""
from __future__ import annotations

import json
import random
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402
import engram_ref as ER  # noqa: E402
import oracle  # noqa: E402

OUT = oracle.WORK / "vec"


def write_id2b(id2b: dict[int, bytes], n: int) -> None:
    offs = [0]
    blob = bytearray()
    for i in range(n):
        blob += id2b.get(i, b"")
        offs.append(len(blob))
    with (OUT / "muse-id2b.bin").open("wb") as f:
        f.write(b"MID2B001")
        f.write(struct.pack("<I", n))
        f.write(struct.pack(f"<{n + 1}I", *offs))
        f.write(bytes(blob))


def pipeline(tokens: list[int], id2b, reader, bos_id: int) -> list[dict]:
    """The hook's loop (layer1_pre_hook), verbatim in logic, with the window and ids recorded."""
    R = oracle.rep()
    bridge = R.CausalUtf8Bridge(max_bytes=256)
    out = []
    for tid in tokens:
        rec = {"w": None, "r": None}
        if tid != bos_id:
            raw = id2b.get(int(tid))
            if raw:
                win = bridge.step(raw)
                if win:
                    hids = reader.hash_window(win)
                    rec["w"] = win.encode("utf-8").hex()
                    if hids:
                        rec["r"] = list(hids)
        out.append(rec)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tok = oracle.muse_tokenizer()
    id2b = oracle.muse_id2b()
    bos = 200000
    n_vocab = 202048
    write_id2b(id2b, n_vocab)
    reader = oracle.reader_no_table()
    rng = random.Random(11)

    cases = []
    docs = corpus.texts()
    for i, d in enumerate(docs):
        cut = d[: rng.randint(200, 6000)]
        cases.append((f"doc{i}", [bos] + tok.encode(cut, add_special_tokens=False)))
    # Chat-formatted text, with Muse's own special tokens interleaved (absent from id2b).
    chat = tok.apply_chat_template([{"role": "user", "content": "What CadQuery method chamfers edges?"},
                                    {"role": "assistant", "content": "Use `.chamfer(1.0)` on the selected edges."}],
                                   tokenize=False)
    cases.append(("chat", [bos] + tok.encode(chat, add_special_tokens=False)))
    # Random ids: arbitrary byte sequences, so partial / invalid UTF-8 and resets.
    for k in range(40):
        ln = rng.randint(1, 400)
        cases.append((f"rand{k}", [bos] + [rng.randrange(n_vocab) for _ in range(ln)]))
    # Byte-ish ids: tokens that are single high bytes (continuations, invalid leads).
    byte_ids = [i for i, b in id2b.items() if len(b) == 1 and b[0] >= 0x80]
    for k in range(20):
        cases.append((f"bytes{k}", [bos] + [rng.choice(byte_ids + list(range(300, 400))) for _ in range(300)]))
    # Long run of one text token to exercise the 256-byte trim.
    cases.append(("long", [bos] + tok.encode("abcdefghij " * 300, add_special_tokens=False)))

    n_pos = n_win = n_rows = 0
    with (OUT / "pipeline.jsonl").open("w", encoding="utf-8") as f:
        for name, toks in cases:
            recs = pipeline(toks, id2b, reader, bos)
            n_pos += len(recs)
            n_win += sum(1 for r in recs if r["w"] is not None)
            n_rows += sum(1 for r in recs if r["r"] is not None)
            f.write(json.dumps({"name": name, "bos": bos, "tokens": toks, "out": recs}) + "\n")
    print(f"pipeline: {len(cases)} cases, {n_pos} positions, {n_win} windows, {n_rows} with rows")

    n_t = 0
    with (OUT / "donor_tok.jsonl").open("w", encoding="utf-8") as f:
        for text in corpus.windows(seed=21, n=20000) + docs:
            ids = reader.donor_tok.encode(text, add_special_tokens=False).ids
            f.write(json.dumps({"t": text, "ids": ids}, ensure_ascii=False) + "\n")
            n_t += 1
    print(f"donor_tok: {n_t} texts")

    # Gate vectors with the real adapter.
    from safetensors.torch import load_file
    t = load_file(str(oracle.ADAPTER))
    g = lambda k: t["layer1.engram_graft." + k].float().numpy()
    a = dict(norm_e=g("norm_e.weight"), w_val=g("w_val.weight"), w_key=g("w_key.weight"),
             norm_h=g("norm_h.weight"), norm_k=g("norm_k.weight"),
             gate_bias=float(g("gate_bias")[0]), gamma=float(g("gamma")[0]))
    nprng = np.random.default_rng(3)
    T = 48
    h = (nprng.standard_normal((T, ER.D_MODEL)) * 0.8).astype(np.float32)
    # Make some rows fire: align h with the key direction of their own e.
    e = (nprng.standard_normal((T, ER.D_ENGRAM)) * nprng.choice([0.01, 0.1, 1.0], size=(T, 1))).astype(np.float32)
    valid = nprng.random(T) > 0.2
    valid[0] = False
    _, _, _, v0 = ER.graft_rows_f64(h, e, valid, a["norm_e"], a["w_val"], a["w_key"], a["norm_h"],
                                    a["norm_k"], a["gate_bias"], a["gamma"], 0.4, 1.0)
    en = ER.rms(e, a["norm_e"])
    k = en @ a["w_key"].T.astype(np.float64)
    kn = ER.rms(k, a["norm_k"])
    for i in range(0, T, 2):   # every other row: h pushed toward kn / norm_h so z is large
        h[i] = (0.5 * h[i] + 3.0 * (kn[i] / np.maximum(np.abs(a["norm_h"]), 0.05)) / np.sqrt((kn[i] ** 2).mean())).astype(np.float32)
    args = (h, e, valid, a["norm_e"], a["w_val"], a["w_key"], a["norm_h"], a["norm_k"], a["gate_bias"],
            a["gamma"], 0.4)
    out = {}
    for alpha in (1.0, 0.5):
        hb, gb, zb, vb = ER.graft_rows_torch_bf16(*args, alpha)
        hd, gd, zd, vd = ER.graft_rows_f64(*args, alpha)
        tag = f"a{int(alpha * 10)}"
        out.update({f"h_bf16_{tag}": hb, f"g_bf16_{tag}": gb, f"h_f64_{tag}": hd.astype(np.float64),
                    f"g_f64_{tag}": gd, f"z_f64_{tag}": zd})
    np.savez(OUT / "gate.npz", h=h, e=e, valid=valid.astype(np.int32), **out)
    gd = out["g_f64_a10"]
    print(f"gate: T={T}, fired {int((gd > 0).sum())}/{int(valid.sum())} valid rows, "
          f"g max {gd.max():.3f}")


if __name__ == "__main__":
    main()
