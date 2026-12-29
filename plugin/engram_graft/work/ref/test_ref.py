# SPDX-License-Identifier: Apache-2.0
"""engram_ref.py against run_engram_pytorch.py's own classes (pytest -q ref/test_ref.py)."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engram_ref as ER  # noqa: E402
import oracle  # noqa: E402
import corpus  # noqa: E402

SMALL_PRIMES = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
                181, 191, 193, 197, 199, 211, 223, 227]


@pytest.fixture(scope="module")
def fake_reader(tmp_path_factory):
    d, w, s = oracle.write_fake_tables(tmp_path_factory.mktemp("tables"), SMALL_PRIMES)
    r = oracle.rep().Layer1EngramReader(d, d / "tokenizer.json")
    yield r, w, s
    r.close()


@pytest.fixture(scope="module")
def cfg():
    return ER.HashCfg.from_manifest(oracle.manifest())


def test_luts_match_reference(fake_reader):
    r, _, _ = fake_reader
    assert np.array_equal(r.e4_lut, ER.E4)
    assert np.array_equal(r.e8_lut, ER.E8)
    assert ER.E4[0x7F] == 0.0 and ER.E4[0xFF] == 0.0 and ER.E8[255] == 0.0
    assert ER.E4[0x7E] == 448.0 and ER.E4[0x01] == 2.0 ** -9


def test_row_dequant_matches_reference(fake_reader):
    r, w, s = fake_reader
    rows = sum(SMALL_PRIMES)
    for rid in [0, 1, 2, 3, rows // 2, rows - 1] + random.Random(1).sample(range(rows), 200):
        ref = r._read_row(rid)
        mine = ER.dequant_row(w[rid], s[rid])
        assert np.array_equal(ref, mine), rid


def test_gather_order(fake_reader):
    r, w, s = fake_reader
    hids = tuple(random.Random(2).sample(range(sum(SMALL_PRIMES)), 24))
    ref = r.gather_6144(hids)
    mine = np.concatenate([ER.dequant_row(w[i], s[i]) for i in hids])
    assert ref.shape == (6144,) and np.array_equal(ref, mine)


def test_hash_matches_reference_on_corpus(cfg):
    r = oracle.reader_no_table()
    n = 0
    for text in corpus.windows(seed=3, n=3000):
        ids = r.donor_tok.encode(text, add_special_tokens=False).ids
        assert ER.hash_from_donor_ids(ids, cfg) == r.hash_window(text), repr(text)
        n += 1
    assert n == 3000


def test_hash_edges(cfg):
    r = oracle.reader_no_table()
    for text in ["a", "ab", " ", "\n", "x" * 300, "<think>", "1234567", "\u4e00\u4e8c\u4e09"]:
        ids = r.donor_tok.encode(text, add_special_tokens=False).ids
        assert ER.hash_from_donor_ids(ids, cfg) == r.hash_window(text)
    # Fewer than 4 tokens: the older slots are pad; every id in range of its head's table.
    h = ER.hash_from_donor_ids([5], cfg)
    offs = cfg.offsets
    for i, rid in enumerate(h):
        assert offs[i] <= rid < offs[i] + cfg.primes[i]
    assert ER.hash_from_donor_ids([], cfg) is None


def _hook_with(e_rows, valid, alpha, adapter=oracle.ADAPTER):
    """The real Layer1EngramGraftHook, fed given rows: its bridge says which positions are valid and
    its reader returns e_rows[i] for position i (token id i)."""
    R = oracle.rep()

    class Bridge:
        def __init__(self):
            self.i = 0

        def step(self, raw):
            i = self.i
            self.i += 1
            return "w" if valid[i] else None

    # The hook calls gather_6144 in position order, for valid positions only.
    order = iter([i for i in range(len(valid)) if valid[i]])

    class Reader:
        def hash_window(self, win):
            return (0,) * 24

        def gather_6144(self, hids):
            return e_rows[next(order)]

    hook = R.Layer1EngramGraftHook(adapter, Reader(), {i: b"x" for i in range(len(valid))},
                                   bos_id=-1, alpha=alpha)
    hook.bridge = Bridge()
    hook._last_ids = list(range(len(valid)))
    return hook


def _adapter_np():
    from safetensors.numpy import load_file
    import torch
    from safetensors.torch import load_file as lt
    t = lt(str(oracle.ADAPTER))
    g = lambda k: t["layer1.engram_graft." + k].float().numpy()
    return dict(norm_e=g("norm_e.weight"), w_val=g("w_val.weight"), w_key=g("w_key.weight"),
                norm_h=g("norm_h.weight"), norm_k=g("norm_k.weight"),
                gate_bias=float(g("gate_bias")[0]), gamma=float(g("gamma")[0]))


@pytest.fixture(scope="module")
def adapter():
    return _adapter_np()


def _inputs(T=12, seed=0):
    rng = np.random.default_rng(seed)
    h = (rng.standard_normal((T, ER.D_MODEL)) * 0.8).astype(np.float32)
    # rows like dequantized table rows: heavy-tailed small values
    e = (rng.standard_normal((T, ER.D_ENGRAM)) * rng.choice([0.01, 0.1, 1.0], size=(T, 1))).astype(np.float32)
    valid = rng.random(T) > 0.25
    valid[0] = False
    return h, e, valid


def test_gate_math_bf16_matches_reference_hook(adapter):
    import torch
    h, e, valid = _inputs()
    a = adapter
    hook = _hook_with(e, valid, alpha=1.0)
    ht = torch.as_tensor(h).to(torch.bfloat16).unsqueeze(0)
    args_out, _ = hook.layer1_pre_hook(None, (ht,), {})
    h_ref = args_out[0][0].float().numpy()
    h_mine, g, z, v = ER.graft_rows_torch_bf16(h, e, valid, a["norm_e"], a["w_val"], a["w_key"],
                                               a["norm_h"], a["norm_k"], a["gate_bias"], a["gamma"],
                                               0.4, 1.0)
    assert np.array_equal(h_ref, h_mine)


def test_gate_math_f64_close_to_bf16(adapter):
    h, e, valid = _inputs(T=32, seed=5)
    a = adapter
    args = (h, e, valid, a["norm_e"], a["w_val"], a["w_key"], a["norm_h"], a["norm_k"],
            a["gate_bias"], a["gamma"], 0.4, 1.0)
    hb, gb, zb, vb = ER.graft_rows_torch_bf16(*args)
    hd, gd, zd, vd = ER.graft_rows_f64(*args)
    assert np.all(gd[~valid] == 0) and np.all(gb[~valid] == 0)
    # bf16 has 8 bits of mantissa: z within a few % of its scale, v within bf16 rounding.
    assert np.max(np.abs(zb - zd)) < 0.05 * max(1.0, np.max(np.abs(zd)))
    assert np.max(np.abs(vb - vd)) <= 0.02 * np.max(np.abs(vd)) + 1e-3


def test_alpha_zero_is_identity(adapter):
    import torch
    h, e, valid = _inputs()
    hook = _hook_with(e, valid, alpha=0.0)
    ht = torch.as_tensor(h).to(torch.bfloat16).unsqueeze(0)
    out = hook.layer1_pre_hook(None, (ht,), {})
    assert out[0][0] is ht
