# SPDX-License-Identifier: Apache-2.0
"""Standalone reference of the Layer-1 Engram graft, restructured for test-vector generation.

Every function here is checked against run_engram_pytorch.py's own classes in test_ref.py; where a
step is a straight call into the reference (the bridge), it is not re-typed but re-used. What this
module adds is the plumbing the engine needs and the reference does not have:

  * `window_ids_from_donor(ids, ...)`  the hash on donor ids (the reference tokenizes inside)
  * `dequant_row(w256, s8)`            one row from raw bytes
  * `graft_rows_f32(...)`              the gate math on whole [T, d] tensors, f32 throughout
  * `graft_rows_torch_bf16(...)`       the same, in the reference's bf16 tensor semantics

Notation follows the brief: e [T, 6144] gathered rows, h [T, 6656] residual entering layer 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

D_ENGRAM = 6144
D_MODEL = 6656
N_HEADS = 8
N_ORDERS = 3      # 2-, 3-, 4-grams
N_ROWS = N_HEADS * N_ORDERS
ROW_W = 256
ROW_S = 8
EPS = 1e-5        # run_engram_pytorch.py _rms_norm default (config.json "eps": 1e-05 agrees)


# ------------------------------------------------------------------ the FP8 / UE8M0 tables
def e4m3_lut() -> np.ndarray:
    """Byte -> f32 exactly as Layer1EngramReader builds it (0x7F/0xFF, the NaN codes, read as 0)."""
    t = np.empty(256, dtype=np.float32)
    for i in range(256):
        s, e, m = (i >> 7) & 1, (i >> 3) & 0xF, i & 7
        d = 0.0 if (e == 15 and m == 7) else (
            float(m) * math.ldexp(1.0, -9) if e == 0 else (1.0 + m / 8.0) * math.ldexp(1.0, e - 7))
        t[i] = -d if s else d
    return t


def ue8m0_lut() -> np.ndarray:
    return np.array([0.0 if i == 255 else math.ldexp(1.0, i - 127) for i in range(256)], dtype=np.float32)


E4 = e4m3_lut()
E8 = ue8m0_lut()


def dequant_row(w: bytes | np.ndarray, s: bytes | np.ndarray) -> np.ndarray:
    w = np.frombuffer(bytes(w), dtype=np.uint8) if not isinstance(w, np.ndarray) else w
    s = np.frombuffer(bytes(s), dtype=np.uint8) if not isinstance(s, np.ndarray) else s
    assert w.size == ROW_W and s.size == ROW_S
    return (E4[w].reshape(8, 32) * E8[s][:, None]).reshape(ROW_W)


# ------------------------------------------------------------------ hashing
@dataclass
class HashCfg:
    primes: list[int]
    mult: list[int]
    pad: int
    token_map: list[int]

    @property
    def offsets(self) -> list[int]:
        out, run = [], 0
        for p in self.primes:
            out.append(run)
            run += p
        return out

    @classmethod
    def from_manifest(cls, m: dict) -> "HashCfg":
        return cls([int(p) for p in m["primes"][:24]], [int(x) for x in m["multipliers"][:4]],
                   int(m["pad_id"]), [int(x) for x in m["token_map"]])


def hash_from_donor_ids(ids: list[int], cfg: HashCfg) -> tuple[int, ...] | None:
    """The 24 row ids for the window whose donor encoding is `ids` (Layer1EngramReader.hash_window
    after its tokenizer call). Signed 64-bit wrap, Python floor-mod, cumulative prime offsets."""
    if not ids:
        return None
    tm = cfg.token_map
    comp = [tm[t] if 0 <= t < len(tm) else -1 for t in ids]
    pos = len(comp) - 1
    tok = [0, 0, 0, 0]
    blocked = False
    for s in range(4):
        src = comp[pos - s] if pos >= s else comp[0]
        blocked = blocked or (pos < s) or (src == -1)
        tok[s] = cfg.pad if blocked else src
    mask64 = (1 << 64) - 1
    rolling = (tok[0] * cfg.mult[0]) & mask64
    offs = cfg.offsets
    out = [0] * N_ROWS
    for i in range(1, 4):
        rolling ^= (tok[i] * cfg.mult[i]) & mask64
        sr = rolling - (1 << 64) if (rolling & (1 << 63)) else rolling
        b0 = (i - 1) * N_HEADS
        for h in range(N_HEADS):
            out[b0 + h] = (sr % cfg.primes[b0 + h]) + offs[b0 + h]
    return tuple(out)


# ------------------------------------------------------------------ the gate math
def rms(x: np.ndarray, w: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = x.astype(np.float64)
    return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)) * w.astype(np.float64)


def graft_rows_f64(h, e, valid, norm_e, w_val, w_key, norm_h, norm_k, gate_bias, gamma, tau, alpha,
                   eps: float = EPS):
    """f64 math, no intermediate rounding: the ideal the engine is checked against.
    Returns (h_out, g, z, v)."""
    d = w_val.shape[0]
    en = rms(e, norm_e, eps)
    v = en @ w_val.astype(np.float64).T
    k = en @ w_key.astype(np.float64).T
    hn = rms(h, norm_h, eps)
    kn = rms(k, norm_k, eps)
    z = (hn * kn).sum(-1) / math.sqrt(d) + float(gate_bias)
    sig = 1.0 / (1.0 + np.exp(-z))
    g = np.where(valid, np.maximum(sig - tau, 0.0), 0.0)
    h_out = h.astype(np.float64) + (alpha * float(gamma) * g)[:, None] * v
    return h_out, g, z, v


def graft_rows_torch_bf16(h, e, valid, norm_e, w_val, w_key, norm_h, norm_k, gate_bias, gamma, tau,
                          alpha, eps: float = EPS):
    """Layer1EngramGraftHook.layer1_pre_hook's arithmetic on given tensors, in bf16 like the
    reference run (dtype=bf16): weights cast to h.dtype in _to_device, gate in f32."""
    import torch
    import torch.nn.functional as F
    bf = torch.bfloat16
    R = __import__("oracle").rep()
    ht = torch.as_tensor(np.asarray(h, dtype=np.float32)).to(bf).unsqueeze(0)
    et = torch.as_tensor(np.asarray(e, dtype=np.float32)).unsqueeze(0).to(bf)
    vm = torch.as_tensor(np.asarray(valid, dtype=np.float32)).view(1, -1, 1)
    ne = torch.as_tensor(np.asarray(norm_e, dtype=np.float32)).to(bf)
    nh = torch.as_tensor(np.asarray(norm_h, dtype=np.float32)).to(bf)
    nk = torch.as_tensor(np.asarray(norm_k, dtype=np.float32)).to(bf)
    wv = torch.as_tensor(np.asarray(w_val, dtype=np.float32)).to(bf)
    wk = torch.as_tensor(np.asarray(w_key, dtype=np.float32)).to(bf)
    bg = torch.tensor([float(gate_bias)], dtype=torch.float32)
    gm = torch.tensor([float(gamma)], dtype=torch.float32)
    inv = 1.0 / math.sqrt(float(wv.shape[0]))
    e_n = R._rms_norm(et, ne, eps)
    v_t = F.linear(e_n, wv)
    k_t = F.linear(e_n, wk)
    hn = R._rms_norm(ht, nh, eps).float()
    kn = R._rms_norm(k_t, nk, eps).float()
    z_t = (hn * kn).sum(dim=-1, keepdim=True) * inv + bg
    g_t = vm * torch.clamp(torch.sigmoid(z_t) - tau, min=0.0)
    h_out = ht + (alpha * gm * g_t).to(bf) * v_t
    return (h_out[0].float().numpy(), g_t[0, :, 0].numpy(), z_t[0, :, 0].numpy(), v_t[0].float().numpy())
