#!/bin/bash
# Copy to engram-work\phantom\ to run. Its prompts.jsonl and ph-*.yaml profiles are not in the repository (the text is a novel chapter; the profiles hold local paths): see DEVLOG "Phantom typos".
# Strength sweep: the phantom-typo questions and the text-likelihood (KLD) run at alpha 0.6-0.9.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe; H=../Brilliance/app/share/radiance-engram
for t in 06 07 075 08 09; do
  echo "== $(date +%T) phantom a$t"
  P=$($PY -I harness/srv.py start --profile phantom/ph-a$t.yaml --log phantom/a$t.log --home "$H" --kernels engram_graft | sed -n 's/^READY pid=//p' | tr -d '\r')
  if [ -n "$P" ]; then
    $PY -I harness/srv.py greedy --prompts phantom/prompts.jsonl --out phantom/a$t.jsonl --max-tokens 1500
    $PY -I harness/srv.py stop --pid $P | tail -1
  else echo "a$t did not start"; tail -3 phantom/a$t.log; fi
  echo "== $(date +%T) kld a$t"
  $PY -I harness/srv.py once --profile profiles/kld-a$t.yaml --home "$H" --kernels engram_graft --log logs/sweep-kld-a$t.log | tail -1
  grep "kld: KLD mean\|kld: top-1\|^E " logs/sweep-kld-a$t.log | cut -c1-200
done
echo "== $(date +%T) done"
