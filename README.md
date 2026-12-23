# Surprise Is Not Enough: Dynamics-Consistent Observation Reliability in RL

## Layout
- `dcr/rl/sac.py` – compact SAC (CleanRL hyperparameters) with policy checkpoints.
- `dcr/envs/logger.py` – logs the agent's own training stream (obs, action, true qpos/qvel) to parquet.
- `dcr/faults/` – nine fault families with per-step ground-truth masks; offline (`corrupt_episode`) and online (`FaultInjectionWrapper`) application share one implementation.
- `dcr/detectors/` – predictors (full and leave-channel-out), surprise-based baselines, the classical two-sided innovation test, PEDM- and DEXTER-style detectors, and the DCR estimator with its input ladder.
- `dcr/eval/` – metrics (AUROC, AUPRC, FAR@95TPR, detection delay) and closed-loop evaluation rollouts.
- `scripts/` – `launch_policies.sh`, `run_detection.py`, `run_all_detection.sh`, `aggregate.py`, `drift_sweep.py`, `control_eval.py`, `fig1.py`, `supplementary_checks.py` (calibration, separate-split thresholds, one- vs two-sided ablation, localization), `stress_eval.py` (intermittent, multi-channel and noisy sensors), `post_process.sh` (runs everything after detection).

## Reproduce
```
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch numpy pandas pyarrow scikit-learn scipy matplotlib "gymnasium[mujoco]" tyro pytest
uv pip install -e .
pytest -q                                  # fault semantics + detector causality tests
./scripts/launch_policies.sh               # 4 envs x 5 seeds x 1M steps (background)
CKPTS="150000 1000000" ./scripts/run_all_detection.sh
./scripts/post_process.sh                  # extra baselines, controller, drift, stress tests, tables, figures
python scripts/fig1.py results/raw/Hopper-v5__sac__s1__ckpt1000000
```

## Protocol
The reliability estimator is fit only on the RL agent's own training stream up to
the evaluated checkpoint. Heads are trained leave-one-family-out: the family used
for evaluation never appears in head training, and no hyperparameter is tuned on
it. Evaluation is closed loop: the policy acts on the corrupted observation.
