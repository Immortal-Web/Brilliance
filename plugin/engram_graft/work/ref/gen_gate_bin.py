# SPDX-License-Identifier: Apache-2.0
"""Raw binaries for the device gate test (Brilliance-src/plugin/engram_graft/tests/eg_gate_test.cpp).

From vec/gate.npz's inputs (h, e, valid) and the real adapter, as the engine feeds the gate:
  x   bf16 [T, n]   h in bf16
  vk  bf16 [T, 2n]  F.linear(RMSNorm(e)*norm_e, w_val) | F.linear(.., w_key) in bf16, rows with no
                    window zeroed (the engine writes y = 0 there, so v = k = 0)
  w_h, w_k f32 [n]  norm_h, norm_k (the kernel rounds them to bf16 as the reference's _to_device)
  gp  f32 [4]       gate_bias, gamma, tau, 0
  out_aXX bf16 [T, n], g_aXX f32 [T]   Layer1EngramGraftHook's arithmetic (engram_ref.py) at alpha
  valid i32 [T]
Run: python -I ref/gen_gate_bin.py   (from engram-work, in the venv)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oracle  # noqa: E402
import engram_ref as ER  # noqa: E402

OUT = HERE.parent / "vec" / "gate"


def bf16_bits(t) -> np.ndarray:
    import torch
    return t.contiguous().view(torch.int16).numpy().astype(np.uint16)


def main() -> None:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(HERE.parent / "vec" / "gate.npz")
    h, e, valid = z["h"], z["e"], z["valid"].astype(bool)
    t = load_file(str(oracle.ADAPTER))
    g = lambda k: t["layer1.engram_graft." + k].float()
    bf = torch.bfloat16
    R = oracle.rep()
    T = h.shape[0]
    n = g("norm_h.weight").shape[0]
    et = torch.as_tensor(e * valid[:, None]).unsqueeze(0).to(bf)
    e_n = R._rms_norm(et, g("norm_e.weight").to(bf), ER.EPS)
    v = F.linear(e_n, g("w_val.weight").to(bf))[0]
    k = F.linear(e_n, g("w_key.weight").to(bf))[0]
    x = torch.as_tensor(h).to(bf)
    bits = lambda a: bf16_bits(a)
    bits(x).tofile(OUT / "x.bin")
    bits(torch.cat([v, k], dim=1)).tofile(OUT / "vk.bin")
    g("norm_h.weight").numpy().astype(np.float32).tofile(OUT / "w_h.bin")
    g("norm_k.weight").numpy().astype(np.float32).tofile(OUT / "w_k.bin")
    gb, gm = float(g("gate_bias")[0]), float(g("gamma")[0])
    np.array([gb, gm, 0.4, 0.0], np.float32).tofile(OUT / "gp.bin")
    valid.astype(np.int32).tofile(OUT / "valid.bin")
    a = dict(norm_e=g("norm_e.weight").numpy(), w_val=g("w_val.weight").numpy(),
             w_key=g("w_key.weight").numpy(), norm_h=g("norm_h.weight").numpy(),
             norm_k=g("norm_k.weight").numpy())
    for alpha in (1.0, 0.5):
        hb, gt, _, _ = ER.graft_rows_torch_bf16(h, e, valid, a["norm_e"], a["w_val"], a["w_key"],
                                                a["norm_h"], a["norm_k"], gb, gm, 0.4, alpha)
        tag = f"a{int(alpha * 10)}"
        bits(torch.as_tensor(hb).to(bf)).tofile(OUT / f"out_{tag}.bin")
        gt.astype(np.float32).tofile(OUT / f"g_{tag}.bin")
    (OUT / "meta.txt").write_text(f"T {T}\nn {n}\n")
    print(f"gate bins: T={T} n={n} -> {OUT}")


if __name__ == "__main__":
    main()
