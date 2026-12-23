#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p runs/detlogs
step() {
  local log="runs/detlogs/post_$1.log"; shift
  "$@" > "$log" 2>&1 || echo "FAILED: $* (see $log)"
}
shopt -s nullglob
dirs=()
for m in results/raw/*__ckpt*/metrics.csv; do dirs+=("$(dirname "$m")"); done
(( ${#dirs[@]} )) || { echo "no detection results in results/raw"; exit 1; }

for d in "${dirs[@]}"; do
  grep -q "cusum_k05" "$d/metrics.csv" && continue
  b=$(basename "$d")
  step "pedm_$b" python scripts/add_windowed_pedm.py "$d"
  step "delays_$b" python scripts/recompute_delays.py "$d"
  step "classical_$b" python scripts/add_classical.py "$d"
done
for d in "${dirs[@]}"; do
  b=$(basename "$d"); run=${b%__ckpt*}; ck=${b##*ckpt}; env=${run%%__sac*}; seed=${run##*__s}
  [[ " ${SEEDS:-1 2 3 4 5} " == *" $seed "* ]] || continue
  a=(--env-id "$env" --seed "$seed" --ckpt "$ck")
  [[ -f results/control/$b.csv ]] || step "control_$b" python scripts/control_eval.py "${a[@]}"
  [[ -f results/drift/$b.csv ]] || step "drift_$b" python scripts/drift_sweep.py "${a[@]}"
  [[ -f results/stress/ablation_$b.csv ]] || step "stress_$b" python scripts/stress_eval.py "${a[@]}"
done
step supplementary python scripts/supplementary_checks.py "${dirs[@]}"
ant=(results/raw/Ant-v5__*); (( ${#ant[@]} )) && step ant_split python scripts/ant_split.py
step aggregate python scripts/aggregate.py
step tables python scripts/make_tables.py
step significance python scripts/significance.py
f=(results/drift/*ckpt1000000.csv);   (( ${#f[@]} )) && step fig_drift python scripts/fig_drift.py
f=(results/control/*ckpt1000000.csv); (( ${#f[@]} )) && step fig_control python scripts/fig_control.py
exit 0
