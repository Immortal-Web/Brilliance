#!/usr/bin/env bash
# Phase 5 A/B, every condition one after the other. Each server is started here and stopped by the pid
# its start printed. Logs in logs/p5-*.log, results in out/qa/ and out/kld/.
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I"
SHARD_ENV=()

qa_run() {   # name profile [env...]
  local name=$1 prof=$2; shift 2
  local envs=()
  for e in "$@"; do envs+=(--env "$e"); done
  rm -f "logs/p5-$name.log"
  local out pid
  out=$($PY harness/srv.py start --profile "profiles/$prof" --home homes/graft --kernels engram_graft --port 8011 \
        --log "logs/p5-$name.log" "${envs[@]}" 2>&1)
  pid=$(echo "$out" | grep -o "READY pid=[0-9]*" | cut -d= -f2)
  if [ -z "$pid" ]; then echo "$name: server did not start"; echo "$out" | tail -2; return 1; fi
  $PY eval/run_qa.py run --port 8011 --out "out/qa/$name.jsonl"
  $PY eval/run_qa.py run --port 8011 --set qa-hard.jsonl --out "out/qa/hard-$name.jsonl"
  $PY harness/srv.py stop --pid "$pid" | tail -1
  grep "engram_graft: closing: gate\|CONTROL RUN" "logs/p5-$name.log" | cut -c1-240
}

kld_run() {  # name profile [env...]
  local name=$1 prof=$2; shift 2
  local envs=()
  for e in "$@"; do envs+=(--env "$e"); done
  rm -f "logs/p5-kld-$name.log"
  $PY harness/srv.py once --profile "profiles/$prof" --home homes/graft --kernels engram_graft \
      --log "logs/p5-kld-$name.log" "${envs[@]}" | tail -1
  grep "kld: KLD mean\|kld: top-1\|engram_graft: closing: gate\|^E " "logs/p5-kld-$name.log" | cut -c1-240
}

echo "== $(date +%T) QA, stock (the hard set again: one question was reworded)"
rm -f logs/p5-stock.log
out=$($PY harness/srv.py start --profile profiles/muse-p1.yaml --port 8011 --log logs/p5-stock.log 2>&1)
pid=$(echo "$out" | grep -o "READY pid=[0-9]*" | cut -d= -f2)
if [ -n "$pid" ]; then
  $PY eval/run_qa.py run --port 8011 --set qa-hard.jsonl --out out/qa/hard-stock.jsonl
  $PY harness/srv.py stop --pid "$pid" | tail -1
fi
echo "== $(date +%T) QA, alpha 1";             qa_run a1 muse-eg-a1-stats.yaml
echo "== $(date +%T) QA, alpha 0.5";           qa_run a05 muse-eg-a05-stats.yaml
echo "== $(date +%T) QA, alpha 1 shuffled";    qa_run a1-shuffle muse-eg-a1-stats.yaml EG_SHUFFLE=1
echo "== $(date +%T) KLD, alpha 0";            kld_run a0 kld-a0.yaml
echo "== $(date +%T) KLD, alpha 1";            kld_run a1 kld-a1.yaml
echo "== $(date +%T) KLD, alpha 0.5";          kld_run a05 kld-a05.yaml
echo "== $(date +%T) KLD, alpha 1 shuffled";   kld_run a1-shuffle kld-a1-shuffle.yaml EG_SHUFFLE=1
echo "== $(date +%T) done"
