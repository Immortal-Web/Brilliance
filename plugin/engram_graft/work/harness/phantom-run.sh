#!/bin/bash
# Copy to engram-work\phantom\ to run. Its prompts.jsonl and ph-*.yaml profiles are not in the repository (the text is a novel chapter; the profiles hold local paths): see DEVLOG "Phantom typos".
# Phantom-typo test: the same 8 questions under stock / Engram 1.0 / Engram 0.5 / Engram 1.0 with shuffled rows.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe; H=../Brilliance/app/share/radiance-engram
run() { # name profile [env]
  local name=$1 prof=$2; shift 2
  local extra=(); [ "$name" != stock ] && extra=(--home "$H" --kernels engram_graft)
  for e in "$@"; do extra+=(--env "$e"); done
  echo "== $(date +%T) $name"
  P=$($PY -I harness/srv.py start --profile phantom/$prof --log phantom/$name.log "${extra[@]}" | sed -n 's/^READY pid=//p' | tr -d '\r')
  [ -z "$P" ] && { echo "$name: did not start"; tail -5 phantom/$name.log; return; }
  $PY -I harness/srv.py greedy --prompts phantom/prompts.jsonl --out phantom/$name.jsonl --max-tokens 1500
  $PY -I harness/srv.py stop --pid $P | tail -1
}
run stock ph-stock.yaml
run a1 ph-eg.yaml
run a05 ph-eg05.yaml
run a1-shuffle ph-eg.yaml EG_SHUFFLE=1
echo "== $(date +%T) done"
