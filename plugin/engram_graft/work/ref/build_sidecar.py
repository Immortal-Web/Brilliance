# SPDX-License-Identifier: Apache-2.0
"""The graft adapter as the tensors museglimmer_ktq's engram-graft declares (MUSE_ENGRAM_GRAFT build).

  engram_graft.l1.w_vk    BF16 [2*6656, 6144]  [w_val; w_key], the adapter's own bf16 bytes stacked
  engram_graft.l1.norm_e  F32  [6144]
  engram_graft.l1.norm_h  F32  [6656]
  engram_graft.l1.norm_k  F32  [6656]
  engram_graft.l1.gate    F32  [4]             gate_bias, gamma, calibrated_tau (config.json), 0

Writes bundle/engram_graft_l1.safetensors; rad-sidecar --add turns it into the weight sidecar.
Run from engram-work: .venv/Scripts/python.exe -I ref/build_sidecar.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "data" / "adapter" / "muse_engram_l1_graft_v3.safetensors"
CONFIG = ROOT / "data" / "adapter" / "config.json"
OUT = ROOT / "bundle" / "engram_graft_l1.safetensors"
ADAPTER_SHA = "4cd01739"   # prefix of the verified sha256 (SHA256SUMS of the adapter repo)


def main() -> None:
    import torch
    from safetensors.torch import load_file, save_file
    h = hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
    if not h.startswith(ADAPTER_SHA):
        raise SystemExit(f"{ADAPTER}: sha256 {h} is not the verified adapter")
    cfg = json.loads(CONFIG.read_text())
    t = load_file(str(ADAPTER))
    p = "layer1.engram_graft."
    wv, wk = t[p + "w_val.weight"], t[p + "w_key.weight"]
    assert wv.dtype == torch.bfloat16 and wk.dtype == torch.bfloat16
    assert wv.shape == (cfg["d_model"], cfg["d_engram"]) == wk.shape
    gate = torch.tensor([t[p + "gate_bias"].item(), t[p + "gamma"].item(), float(cfg["calibrated_tau"]), 0.0],
                        dtype=torch.float32)
    out = {
        "engram_graft.l1.w_vk": torch.cat([wv, wk], dim=0).contiguous(),
        "engram_graft.l1.norm_e": t[p + "norm_e.weight"].float().contiguous(),
        "engram_graft.l1.norm_h": t[p + "norm_h.weight"].float().contiguous(),
        "engram_graft.l1.norm_k": t[p + "norm_k.weight"].float().contiguous(),
        "engram_graft.l1.gate": gate,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(OUT), metadata={"source": ADAPTER.name, "source_sha256": h,
                                       "format": cfg["format"], "version": cfg["version"]})
    print(f"{OUT}: " + ", ".join(f"{k} {tuple(v.shape)} {str(v.dtype).replace('torch.', '')}"
                                 for k, v in out.items()))
    print(f"gate = {gate.tolist()}")


if __name__ == "__main__":
    main()
