# A sparse stand-in for the donor shard: the real Layer-1 table header (384,006,168 rows of
# 256 E4M3 codes + 8 UE8M0 scales), every row zero. For wiring tests before the real shard lands.
import json, struct, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = int(sys.argv[2])
s_len, w_len = rows * 8, rows * 256
hdr = {"layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [0, s_len]},
       "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [rows, 256], "data_offsets": [s_len, s_len + w_len]}}
raw = json.dumps(hdr, separators=(",", ":")).encode()
raw += b" " * (-len(raw) % 8)
out.write_bytes(b"")
subprocess.run(["fsutil", "sparse", "setflag", str(out)], check=True, capture_output=True)
with out.open("r+b") as f:
    f.write(struct.pack("<Q", len(raw)))
    f.write(raw)
# SetEndOfFile on a sparse file allocates nothing (Python's truncate writes zeros on Windows).
subprocess.run(["fsutil", "file", "seteof", str(out), str(8 + len(raw) + s_len + w_len)], check=True,
               capture_output=True)
print(out, out.stat().st_size)
