# Profile variants of muse-p1.yaml (the user's profile, port 8011, 8k context) for the graft tests.
# muse-p1.yaml itself comes from profiles/make_p1.py.
import re
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
work = here.parent
base = (here / "muse-p1.yaml").read_text()
# The model entry's `model:` line (an absolute path to the .rad): the new keys go right after it.
_m = re.findall(r"^    model: .*\n", base, flags=re.M)
assert len(_m) == 1, "muse-p1.yaml needs exactly one model entry"
anchor = _m[0]
side = (work / "bundle" / "muse-engram-l1.sidecar.rad").as_posix()

def variant(name, bundle, alpha, note, stats=False):
    st = ", engram-stats: true" if stats else ""
    extra = (f"    weight-sidecar: \"{side}\"\n"
             f"    plugin-options:\n"
             f"      museglimmer_ktq: {{ engram-graft: \"{bundle}\", engram-alpha: {alpha}{st} }}\n")
    text = f"# engram-work test profile: {note}\n" + base.replace(anchor, anchor + extra)
    (here / name).write_text(text)
    print(name)

test = (work / "bundle-test").as_posix()
real = (work / "bundle").as_posix()
variant("muse-eg-zero-a0.yaml", test, "0.0", "graft on, alpha 0, test bundle (table from EG_TABLE)")
variant("muse-eg-zero-a1.yaml", test, "1.0", "graft on, alpha 1, test bundle (table from EG_TABLE)")
variant("muse-eg-a0.yaml", real, "0.0", "graft on, alpha 0, real bundle")
variant("muse-eg-a1.yaml", real, "1.0", "graft on, alpha 1, real bundle")
variant("muse-eg-a05.yaml", real, "0.5", "graft on, alpha 0.5, real bundle")
variant("muse-eg-zero-a1-stats.yaml", test, "1.0", "graft on, alpha 1, test bundle, gate statistics", True)
variant("muse-eg-a1-stats.yaml", real, "1.0", "graft on, alpha 1, real bundle, gate statistics", True)
variant("muse-eg-a05-stats.yaml", real, "0.5", "graft on, alpha 0.5, real bundle, gate statistics", True)


# KLD runs (radiance --kld-record / --kld-ref; core/kld.h): the same profiles with the kld keys in the
# model entry, which is the only place radiance takes them from.
def kld(name, base, keys, note):
    text = (here / base).read_text()
    lines = "".join(f"    {k}: \"{v}\"\n" if isinstance(v, str) else f"    {k}: {v}\n" for k, v in keys.items())
    assert anchor in text
    # KLD copies back every position's logits (1024 x 202048 f32 = 790 MiB at the profile's step size):
    # its activation arena was 1.81 GiB and did not fit beside the desktop's VRAM. 512 for every KLD
    # profile, reference and candidates alike, so their prefill chunks match.
    assert "    max-num-batched-tokens: 1024\n" in text
    text = text.replace("    max-num-batched-tokens: 1024\n", "    max-num-batched-tokens: 512\n")
    (here / name).write_text(f"# engram-work KLD profile: {note}\n" + text.replace(anchor, anchor + lines))
    print(name)


kdir = (work / "out" / "kld").as_posix()
corpus = (work / "eval" / "kld-corpus.jsonl").as_posix()
kld("kld-record.yaml", "muse-p1.yaml",
    {"kld-record": f"{kdir}/ref", "kld-corpus": corpus, "kld-top": 512}, "record the graft-off reference")
for tag, base in (("a0", "muse-eg-a0.yaml"), ("a1", "muse-eg-a1-stats.yaml"), ("a05", "muse-eg-a05-stats.yaml"),
                  ("a1-shuffle", "muse-eg-a1-stats.yaml"), ("stock", "muse-p1.yaml")):
    kld(f"kld-{tag}.yaml", base, {"kld-ref": f"{kdir}/ref", "kld-out": f"{kdir}/{tag}.json"},
        f"score {tag} against the graft-off reference")
