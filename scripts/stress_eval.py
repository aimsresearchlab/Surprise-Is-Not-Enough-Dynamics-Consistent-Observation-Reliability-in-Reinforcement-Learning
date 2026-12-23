from __future__ import annotations
import os, pickle
from dataclasses import dataclass, field
import numpy as np, pandas as pd, torch, tyro

from dcr.detectors.baselines import ProbabilisticEnsemble, _stack_windows
from dcr.detectors.predictor import DynamicsPredictor
from dcr.envs.logger import episode_arrays, load_trajectories
from dcr.eval.rollout import rollout_episodes
from dcr.faults.families import ALL_FAMILIES
from dcr.rl.sac import load_policy
from supplementary_checks import evaluate


@dataclass
class Args:
    env_id: str = "Hopper-v5"; seed: int = 1; ckpt: int = 1_000_000
    data_dir: str = "data"; res_dir: str = "results/raw"; out_dir: str = "results/stress"
    families: list[str] = field(default_factory=lambda: list(ALL_FAMILIES))
    n_clean: int = 40; n_eps: int = 30; noise: float = 0.05
    pred_epochs: int = 30; max_train_steps: int = 300_000; torch_threads: int = 2


def refit_with_noise(a: Args, M, run):
    df = load_trajectories(os.path.join(a.data_dir, "trajs", run))
    df = df[(df.global_step < a.ckpt) & (df.global_step >= a.ckpt - a.max_train_steps)]
    rng = np.random.default_rng(a.seed); k = M["full"].k
    eps = [((o + rng.normal(size=o.shape) * a.noise * M["scales"]).astype(np.float32), ac)
           for _, o, ac, *_ in episode_arrays(df) if len(o) >= k + 5]
    D, A = eps[0][0].shape[1], eps[0][1].shape[1]
    full = DynamicsPredictor(D, A, k=k, epochs=a.pred_epochs, seed=a.seed).fit(*_stack_windows(eps, k))
    ens = ProbabilisticEnsemble(D, A, k=k, epochs=a.pred_epochs, seed=a.seed).fit(eps)
    return M | {"full": full, "baselines": [ens]}


def main(a: Args):
    torch.set_num_threads(a.torch_threads)
    run = f"{a.env_id}__sac__s{a.seed}"
    with open(os.path.join(a.res_dir, f"{run}__ckpt{a.ckpt}", "models.pkl"), "rb") as f: M = pickle.load(f)
    actor = load_policy(os.path.join(a.data_dir, "policies", run, f"actor_{a.ckpt}.pt"))

    def rollouts(noise=0.0, skip=(), **kw):
        go = lambda n, seed, fam=None: rollout_episodes(actor, a.env_id, n, M["scales"], seed=seed + a.seed, family=fam,
                                                        sampler_kwargs=kw, obs_noise=noise)
        return {"clean": go(a.n_clean, 30_000)} | {f: go(a.n_eps, 40_000, f) for f in a.families if f not in skip}

    noisy = rollouts(noise=a.noise)
    conditions = {"persistent": (M, rollouts()), "intermittent": (M, rollouts(burst=(25, 100))),
                  "correlated": (M, rollouts(n_channels=3, skip=("swap",))),
                  "noise_mismatch": (M, noisy), "noise_refit": (refit_with_noise(a, M, run), noisy)}
    tables = {}
    for cond, (models, rolls) in conditions.items():
        for k, rows in evaluate(models, rolls, a.seed).items():
            tables.setdefault(k, []).extend({"env": a.env_id, "seed": a.seed, "ckpt": a.ckpt, "condition": cond, **r} for r in rows)
        print("done", cond, flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    for k, rows in tables.items():
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"{k}_{run}__ckpt{a.ckpt}.csv"), index=False)
    piv = pd.DataFrame(tables["ablation"]).pivot_table(index=["condition", "detector"], columns="family", values="auroc")
    piv["mean"] = piv.mean(axis=1)
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main(tyro.cli(Args))
