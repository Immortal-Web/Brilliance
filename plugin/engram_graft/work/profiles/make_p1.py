# SPDX-License-Identifier: Apache-2.0
"""profiles/muse-p1.yaml: the test copy of the user's profile that every test profile starts from.

Reads Brilliance/app/user/profiles/muse-uncensored-m335-256k.yaml (only reads it) and changes two lines:
port 8000 -> 8011 (so a test server never takes the user's port) and max-model-len 262144 -> 8192 (the
test context: the KV cache then fits beside the desktop's VRAM). profiles/make_variants.py builds the
graft and KLD variants from it.

usage: python -I make_p1.py
"""
from pathlib import Path

here = Path(__file__).resolve().parent
USER = here.parents[1] / "Brilliance" / "app" / "user" / "profiles" / "muse-uncensored-m335-256k.yaml"

text = USER.read_text(encoding="utf-8")
for old, new in (("  port: 8000\n", "  port: 8011\n"), ("    max-model-len: 262144\n", "    max-model-len: 8192\n")):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
head = "# engram-work test copy of the user profile: port 8011 and max-model-len 8192 (test only; the user OKed 8k)\n"
(here / "muse-p1.yaml").write_text(head + text, encoding="utf-8", newline="\n")
print(here / "muse-p1.yaml")
