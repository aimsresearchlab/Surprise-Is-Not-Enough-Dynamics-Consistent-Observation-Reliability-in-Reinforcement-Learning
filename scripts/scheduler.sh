#!/usr/bin/env bash
cd "$(dirname "$0")/.."
while true; do
  par=1; grep -q "ALL POLICY RUNS FINISHED" runs_launcher.log 2>/dev/null && par=3
  PAR=$par CKPTS="150000 1000000" ./scripts/run_all_detection.sh >> runs/scheduler.log 2>&1
  ./scripts/post_process.sh >> runs/scheduler.log 2>&1
  if grep -q "ALL POLICY RUNS FINISHED" runs_launcher.log 2>/dev/null; then
    n=$(ls data/policies/*/actor_1000000.pt 2>/dev/null | wc -l | tr -d ' ')
    m=$(ls -d results/raw/*ckpt1000000 2>/dev/null | wc -l | tr -d ' ')
    [[ "$n" -ge 20 && "$m" -ge 20 ]] && { echo "scheduler: all done" >> runs/scheduler.log; break; }
  fi
  sleep 600
done
