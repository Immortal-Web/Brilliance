# SPDX-License-Identifier: Apache-2.0
"""Check the engine's row ids (EG_DUMP) against the reference hook's loop.

The dump has one line per row the rows op computed: `seq pos tok valid [24 row ids]`. With one
request at a time (max-num-seqs 1) a request's rows come in position order; a row whose position
is not the last one + 1 starts the next request. A request that starts past 0 had its prefix served
by the prefix cache: its earlier tokens are taken from the most recent request that reached that
far (a prefix-cache hit means those tokens are identical), and the check says how often it did so.

usage: python -I check_dump.py DUMP
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_vectors as GV  # noqa: E402
import oracle  # noqa: E402

BOS = 200000


def requests(lines):
    reqs, cur, last = [], None, None
    for ln in lines:
        p = ln.split()
        if len(p) < 4:
            continue
        seq, pos, tok, valid = (int(x) for x in p[:4])
        rids = [int(x) for x in p[4:]] if valid else None
        if cur is None or last is None or pos != last + 1:
            cur = {"start": pos, "rows": {}}
            reqs.append(cur)
        cur["rows"][pos] = (tok, rids)
        last = pos
    return reqs


def main() -> None:
    dump = Path(sys.argv[1])
    reqs = requests(dump.read_text().splitlines())
    id2b = oracle.muse_id2b()
    reader = oracle.reader_no_table()
    streams: list[list[int]] = []
    rows = windows = bad = borrowed = 0
    for n, rq in enumerate(reqs):
        s, rws = rq["start"], rq["rows"]
        prefix: list[int] = []
        if s > 0:
            src = next((t for t in reversed(streams) if len(t) >= s), None)
            if src is None:
                print(f"request {n}: starts at {s} and no earlier request reaches it; skipped")
                continue
            prefix = src[:s]
            borrowed += 1
        toks = prefix + [rws[p][0] for p in range(s, s + len(rws))]
        streams.append(toks)
        ref = GV.pipeline(toks, id2b, reader, BOS)
        for p in range(s, s + len(rws)):
            rows += 1
            got = rws[p][1]
            want = ref[p]["r"]
            windows += want is not None
            if got != (list(want) if want is not None else None):
                bad += 1
                if bad <= 5:
                    print(f"request {n} pos {p} tok {rws[p][0]}: engine {got and got[:4]} ref {want and list(want)[:4]}")
    print(f"{len(reqs)} requests ({borrowed} with a cached prefix), {rows} rows, {windows} with a "
          f"window; {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
