#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export EXTRA=${EXTRA:-}
mkdir -p runs/detlogs
for ck in ${CKPTS:-150000 1000000}; do
  for seed in 1 2 3 4 5; do
    for env in Hopper-v5 Walker2d-v5 HalfCheetah-v5 Ant-v5; do
      run="${env}__sac__s${seed}"
      [[ -f data/policies/$run/actor_${ck}.pt ]] || continue
      [[ -f results/raw/${run}__ckpt${ck}/metrics.csv ]] && continue
      echo "$env $seed $ck"
    done
  done
done | xargs -r -P "${PAR:-3}" -L 1 bash -c '
  lad="--ladder"; [[ "$1" != "1" ]] && lad="--no-ladder"
  python scripts/run_detection.py --env-id "$0" --seed "$1" --ckpt "$2" $lad $EXTRA > "runs/detlogs/$0__s$1__ckpt$2.log" 2>&1
  echo "done $0 s$1 ckpt$2 rc=$?"
'
