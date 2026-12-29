# SPDX-License-Identifier: Apache-2.0
"""Oracle access to the adapter author's reference code (engram-ref/), unchanged.

The reference scripts are imported as modules from engram-ref/ (sha256 checked against the adapter
repo's SHA256SUMS), so every expected value in our tests comes from their code, not from a re-typing
of it. Only construction is bypassed where the reference insists on the 94.6 GiB table being present
(Layer1EngramReader.__init__); the methods under test are the reference's own.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
REF_DIR = ROOT / "engram-ref"
DATA = WORK / "data"
DONOR_TOK = DATA / "donor" / "tokenizer.json"
MUSE_DIR = DATA / "muse"
ADAPTER = DATA / "adapter" / "muse_engram_l1_graft_v3.safetensors"
MANIFEST = DATA / "engram-L1.json"
SHARD = DATA / "donor" / "model-00047-of-00048.safetensors"

REF_SHA = {
    "run_engram_pytorch.py": "b7a03861a228ce8c08492e9dc446c1d63dda8aa263edde6eb1ab8393803a56c8",
    "make-engram-json.py": "a373458eb0c11ce11e391fc8e9c29bd17f51bd9d16d662edc168248dfc9cc3e7",
}


def _load(name: str, fname: str):
    p = REF_DIR / fname
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != REF_SHA[fname]:
        raise RuntimeError(f"{p} sha256 {got} != pinned {REF_SHA[fname]}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_rep = None
_mej = None


class _OsShim:
    """The reference reads its table with os.open(O_RDONLY) + os.pread, which Windows Python lacks
    (no os.pread) or gets wrong (os.open without O_BINARY is text mode, translating CR LF). The
    module's global `os` is replaced by this proxy: everything else falls through to `os`."""

    def __init__(self):
        import os as _os
        self._os = _os
        self.O_RDONLY = _os.O_RDONLY | getattr(_os, "O_BINARY", 0)

    def pread(self, fd, n, off):
        if hasattr(self._os, "pread"):
            return self._os.pread(fd, n, off)
        self._os.lseek(fd, off, 0)
        out = bytearray()
        while len(out) < n:
            b = self._os.read(fd, n - len(out))
            if not b:
                break
            out += b
        return bytes(out)

    def __getattr__(self, k):
        return getattr(self._os, k)


def rep():
    """run_engram_pytorch.py as a module (its `os` swapped for the Windows-safe shim)."""
    global _rep
    if _rep is None:
        _rep = _load("run_engram_pytorch", "run_engram_pytorch.py")
        _rep.os = _OsShim()
    return _rep


def mej():
    """make-engram-json.py as a module."""
    global _mej
    if _mej is None:
        _mej = _load("make_engram_json", "make-engram-json.py")
    return _mej


def manifest() -> dict:
    """engram-L1.json once built from the shard; until then the tokenizer-derived parts."""
    p = MANIFEST if MANIFEST.exists() else DATA / "engram-L1.parts.json"
    return json.loads(p.read_text(encoding="utf-8"))


def write_fake_tables(dirpath: Path, primes: list[int], rows_stored: int | None = None,
                      seed: int = 0, extra_cfg: dict | None = None) -> tuple[Path, "np.ndarray", "np.ndarray"]:
    """A tables dir the real Layer1EngramReader.__init__ accepts: engram-L1.json, tokenizer.json (a
    copy of the donor's) and model-00047-of-00048.safetensors holding random FP8 rows. The header
    declares sum(primes) rows; only `rows_stored` (default all) rows' bytes are written, so a header
    for the real 384M-row geometry costs nothing. Returns (dir, w_bytes, s_bytes)."""
    import numpy as np
    import shutil
    import struct
    dirpath.mkdir(parents=True, exist_ok=True)
    rows = sum(primes)
    n = rows if rows_stored is None else rows_stored
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, size=(n, 256), dtype=np.uint8)
    s = rng.integers(110, 135, size=(n, 8), dtype=np.uint8)   # 2^-17 .. 2^7, plus edge codes below
    if n > 3:
        s[1, 0] = 255   # UE8M0 NaN code -> 0.0 in the reference LUT
        w[2, :8] = [0x7F, 0xFF, 0x00, 0x80, 0x01, 0x81, 0x7E, 0xFE]   # NaNs, zeros, subnormals, max
    w_len, s_len = rows * 256, rows * 8
    hdr = {
        "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [0, s_len]},
        "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [rows, 256],
                                         "data_offsets": [s_len, s_len + w_len]},
    }
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    st = dirpath / "model-00047-of-00048.safetensors"
    with st.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        sb = np.zeros((rows, 8), np.uint8) if rows_stored is None else None
        if rows_stored is None:
            sb[:] = s
            f.write(sb.tobytes())
            f.write(w.tobytes())
        else:
            # Sparse: scales of the stored rows, then a seek to the weights' start.
            f.write(s.tobytes())
            f.seek(8 + len(raw) + s_len)
            f.write(w.tobytes())
    cfg = {"primes": primes, "multipliers": manifest()["multipliers"], "pad_id": 2,
           "token_map": manifest()["token_map"]}
    if extra_cfg:
        cfg.update(extra_cfg)
    (dirpath / "engram-L1.json").write_text(json.dumps(cfg), encoding="utf-8")
    shutil.copyfile(DONOR_TOK, dirpath / "tokenizer.json")
    return dirpath, w, s


def reader_no_table(cfg: dict | None = None):
    """A Layer1EngramReader with the reference's hashing state but no table file opened.

    Mirrors Layer1EngramReader.__init__ lines for primes/mult/pad/token_map/offsets/donor_tok and the
    LUTs exactly (copied by calling the real __init__ is impossible without the shard)."""
    R = rep()
    cfg = cfg or manifest()
    r = R.Layer1EngramReader.__new__(R.Layer1EngramReader)
    r.primes = [int(p) for p in cfg["primes"][:24]]
    r.mult = [int(m) for m in cfg["multipliers"][:4]]
    r.pad = int(cfg["pad_id"])
    r.token_map = [int(x) for x in cfg["token_map"]]
    r.offsets = []
    run = 0
    for p in r.primes:
        r.offsets.append(run)
        run += p
    from tokenizers import Tokenizer
    r.donor_tok = Tokenizer.from_file(str(DONOR_TOK))
    r.fd = -1
    return r


def reader_full():
    """The real Layer1EngramReader over the shard (needs the shard and engram-L1.json in data/)."""
    R = rep()
    return R.Layer1EngramReader(DATA, DONOR_TOK)


_id2b = None


def muse_id2b() -> dict[int, bytes]:
    """The reference's load_recipient_id_to_bytes over the Muse tokenizer."""
    global _id2b
    if _id2b is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(MUSE_DIR))
        _id2b = rep().load_recipient_id_to_bytes(tok)
    return _id2b


def muse_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MUSE_DIR))
