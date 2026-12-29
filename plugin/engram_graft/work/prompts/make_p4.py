# Phase 4 prompts: the phase 1 set, a long prompt (chunked prefill), the same again (a full prefix-cache
# hit), and the same with more text after it (a partial hit), plus mixed scripts and emoji (UTF-8
# characters split across tokens).
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "ref"))
import corpus  # noqa: E402
out = [json.loads(l) for l in (here / "phase1.jsonl").open(encoding="utf-8")]
docs = corpus.texts()
long_doc = "\n\n".join(d for d in docs if len(d) > 400)[:14000]
out.append({"id": "L1", "prompt": long_doc + "\n\nIn summary,"})
out.append({"id": "L2", "prompt": long_doc + "\n\nIn summary,"})
out.append({"id": "L3", "prompt": long_doc + "\n\nThe three most important points above are"})
out.append({"id": "u1", "prompt": "Café ☕ naïve — 東京 🚀🇯🇵 Привет, мир! 안녕하세요 👋🏽 then:"})
out.append({"id": "u2", "messages": [{"role": "user", "content": "Translate to French: 'The 🐉 dragon sleeps under the mountain.'"}]})
with (here / "p4.jsonl").open("w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(len(out), "prompts; long prompt", len(long_doc), "chars")
