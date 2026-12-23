#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export STEPS=${STEPS:-1000000}
mkdir -p runs/logs
for seed in 1 2 3 4 5; do
  for env in Hopper-v5 Walker2d-v5 HalfCheetah-v5 Ant-v5; do
    [[ -f data/policies/${env}__sac__s${seed}/actor_final.pt ]] || echo "$env $seed"
  done
done | xargs -r -P "${PAR:-5}" -L 1 bash -c '
  python scripts/train_sac.py --env-id "$0" --seed "$1" --total-timesteps "$STEPS" > "runs/logs/$0__s$1.log" 2>&1
  echo "done $0 seed $1 rc=$?"
'
echo "ALL POLICY RUNS FINISHED" | tee -a runs_launcher.log
