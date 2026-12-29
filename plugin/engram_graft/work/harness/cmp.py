# Compare two greedy output files prompt by prompt: identical, or where the first difference is.
import json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
a = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
b = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
same = 0
for x, y in zip(a, b):
    if x["text"] == y["text"]:
        same += 1
        print(f"{x['id']}: SAME ({x['secs']}s vs {y['secs']}s)")
    else:
        i = next(i for i, (p, q) in enumerate(zip(x["text"], y["text"] + "\0")) if p != q)
        print(f"{x['id']}: DIFF at char {i}: {x['text'][max(0, i - 30):i + 30]!r} | {y['text'][max(0, i - 30):i + 30]!r}")
print(f"{same}/{len(a)} identical")
