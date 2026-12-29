# SPDX-License-Identifier: Apache-2.0
"""vec/rows.jsonl: the hook's normalised rows for given windows, over the real table.

For each window: the reference reader's hash_window + gather_6144 (the shard, os.pread), then the
hook's own ops (layer1_pre_hook): e -> bf16 (h's dtype), _rms_norm(e, norm_e) with norm_e cast to bf16
as _to_device does. Written as {"w": hex window, "y": [6144 bf16 bits]}; the first line is
{"norm_e": [...]} (the adapter's f32 values). eg_core_test --table checks bundle rows against it.

usage: python -I gen_rows.py [N windows, default 400]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

OUT = oracle.WORK / "vec" / "rows.jsonl"


def main() -> None:
    n_want = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    R = oracle.rep()
    reader = oracle.reader_full()
    with safe_open(str(oracle.ADAPTER), framework="pt", device="cpu") as f:
        norm_e32 = f.get_tensor("layer1.engram_graft.norm_e.weight").float()
    norm_e = norm_e32.to(torch.bfloat16)          # _to_device(dev, dtype=h.dtype)
    wins: list[str] = []
    for ln in (oracle.WORK / "vec" / "pipeline.jsonl").open(encoding="utf-8"):
        for o in json.loads(ln)["out"]:
            if o["w"] is not None and o["r"] is not None:
                wins.append(o["w"])
    wins = sorted(set(wins))
    random.Random(5).shuffle(wins)
    wins = wins[:n_want]
    with OUT.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"norm_e": [float(x) for x in norm_e32.tolist()]}) + "\n")
        for h in wins:
            text = bytes.fromhex(h).decode("utf-8")
            hids = reader.hash_window(text)
            e = torch.from_numpy(reader.gather_6144(hids).astype(np.float32)).unsqueeze(0)
            y = R._rms_norm(e.to(torch.bfloat16), norm_e)
            bits = y.view(torch.int16).numpy().astype(np.uint16).reshape(-1)
            f.write(json.dumps({"w": h, "y": [int(b) for b in bits]}) + "\n")
    reader.close()
    print(f"{len(wins)} windows -> {OUT}")


if __name__ == "__main__":
    main()
