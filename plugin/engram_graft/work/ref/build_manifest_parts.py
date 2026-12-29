# SPDX-License-Identifier: Apache-2.0
"""Compute the manifest's tokenizer-derived parts with make-engram-json.py's own functions.

The full engram-L1.json needs the shard's header (make-engram-json.py validates offsets against the
file); this writes data/engram-L1.parts.json with token_map / compressed_vocab_size / primes /
multipliers / pad_id so the hashing reference can be tested before the shard arrives. The final
manifest is later built by running make-engram-json.py itself and compared with these parts.
"""
import json
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import oracle  # noqa: E402

M = oracle.mej()
t0 = time.time()
token_map, comp, raw = M.build_token_map_from_tokenizer(oracle.DONOR_TOK)
primes = M.compute_layer_primes(layer_id=1, bucket_base=M.DEFAULT_BUCKET_BASE)
mults = M.compute_layer_multipliers(comp, layer_id=1)
parts = {
    "compressed_vocab_size": comp,
    "raw_vocab_size": raw,
    "pad_id": M.DEFAULT_PAD_ID,
    "token_map": token_map,
    "primes": primes,
    "multipliers": mults,
    "rows_expected": sum(primes),
}
out = oracle.DATA / "engram-L1.parts.json"
out.write_text(json.dumps(parts), encoding="utf-8")
print(f"raw vocab {raw}, compressed {comp} (canonical {M.CANONICAL_DS41_L1_COMPRESSED_VOCAB}),"
      f" multipliers canonical={mults == M.CANONICAL_DS41_L1_MULTIPLIERS}")
print(f"primes[0..3] {primes[:3]} .. {primes[-1]}; rows {sum(primes):,} -> {sum(primes) * 264:,} bytes")
print(f"blocked ids (-1): {sum(1 for x in token_map if x == -1)}; {time.time() - t0:.1f}s -> {out}")
