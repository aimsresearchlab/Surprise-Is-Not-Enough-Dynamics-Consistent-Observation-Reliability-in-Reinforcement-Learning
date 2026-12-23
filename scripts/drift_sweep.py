from __future__ import annotations
import os, json
from dataclasses import dataclass, field
import numpy as np, pandas as pd, torch, tyro
from scipy.stats import norm

from dcr.envs.logger import load_trajectories, episode_arrays
from dcr.rl.sac import load_policy
from dcr.detectors.predictor import DynamicsPredictor
from dcr.detectors.baselines import _stack_windows, InnovationGate
from dcr.detectors.base import rolling_sums
from dcr.eval.metrics import auroc
from dcr.eval.rollout import rollout_episodes
from dcr.faults.families import DEFAULT_PARAM_RANGES


@dataclass
class Args:
    env_id: str = "Hopper-v5"; seed: int = 1; ckpt: int = 150_000; data_dir: str = "data"; out_dir: str = "results/drift"
    rates: list[float] = field(default_factory=lambda: [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    windows: list[int] = field(default_factory=lambda: [8, 32, 128])
    n_eps: int = 20; pred_epochs: int = 30; k: int = 1; channel: int = -1


def main(a: Args):
    torch.set_num_threads(2)
    run = f"{a.env_id}__sac__s{a.seed}"
    df = load_trajectories(os.path.join(a.data_dir, "trajs", run)); df = df[df.global_step < a.ckpt]
    eps = [(o, ac) for _, o, ac, *_ in episode_arrays(df) if len(o) >= a.k + 5]
    D, A = eps[0][0].shape[1], eps[0][1].shape[1]
    scales = np.concatenate([o for o, _ in eps]).std(0) + 1e-6
    full = DynamicsPredictor(D, A, k=a.k, epochs=a.pred_epochs, seed=a.seed); X, Y = _stack_windows(eps, a.k); full.fit(X, Y)
    gate = InnovationGate(full, "residual").fit(eps)
    actor = load_policy(os.path.join(a.data_dir, "policies", run, f"actor_{a.ckpt}.pt"))
    clean = rollout_episodes(actor, a.env_id, a.n_eps, scales, seed=777 + a.seed)
    rows = []
    def zstats(r):
        e, s = gate.residuals(r["obs"], r["act"]); return e / s, e
    E = np.concatenate([zstats(r)[1] for r in clean]); sigma_r = E.std(0) + 1e-9
    for rate in a.rates:
        pr = dict(DEFAULT_PARAM_RANGES); pr["drift"] = {"rate": ("u", rate, rate), "sign": ("choice", (1.0,))}
        fault = rollout_episodes(actor, a.env_id, a.n_eps, scales, seed=888 + a.seed, family="drift",
                                 sampler_kwargs={"param_ranges": pr, "min_onset": 50, "max_onset": 100})
        from dcr.faults.families import FaultSpec, corrupt_episode
        rng = np.random.default_rng(999 + a.seed)
        open_loop = []
        for r in clean:
            ch = int(rng.integers(D)); onset = int(rng.integers(50, 101))
            if r["len"] <= onset + 10:
                continue
            co, mask = corrupt_episode(r["clean_obs"], FaultSpec("drift", (ch,), onset, params={"rate": rate, "sign": 1.0}), scales, rng)
            open_loop.append({"obs": co, "act": r["act"], "mask": mask, "channels": (ch,)})
        for W in a.windows:
            def stat(r, which):
                z, _ = zstats(r); S, _, n = rolling_sums(z, W); m = np.abs(S / np.sqrt(n))
                c = r["channels"][0] if r["channels"] else None
                if which == "all": return m.max(1)
                if which == "own": return m[:, c] if c is not None else m.max(1)
                other = [d for d in range(D) if d != c]
                return m[:, other].max(1)
            res = {}
            for which in ["all", "own", "other"]:
                ys = np.concatenate([r["mask"].any(1) for r in clean + fault]); ss = np.concatenate([stat(r, which) for r in clean + fault])
                res[f"auroc_{which}"] = auroc(ys, ss)
            ys = np.concatenate([r["mask"].any(1) for r in clean + open_loop]); ss = np.concatenate([stat(r, "all") for r in clean + open_loop])
            res["auroc_openloop"] = auroc(ys, ss)
            ss = np.concatenate([stat(r, "own") for r in clean + open_loop]); res["auroc_openloop_own"] = auroc(ys, ss)
            th = np.mean([norm.cdf(rate * scales[c] * np.sqrt(W) / (np.sqrt(2) * sigma_r[c])) for r in fault for c in r["channels"]])
            ps = np.array([norm.cdf(rate * scales[c] * np.sqrt(W) / (np.sqrt(2) * sigma_r[c])) for r in fault for c in r["channels"]])
            th_abs = np.mean(ps ** 2 + (1 - ps) ** 2)
            rows.append({"env": a.env_id, "seed": a.seed, "ckpt": a.ckpt, "rate": rate, "W": W, "auroc_theory": th, "auroc_theory_abs": th_abs, **res})
            print(f"rate={rate:<7} W={W:<4} theory={th:.3f} all={res['auroc_all']:.3f} own={res['auroc_own']:.3f} other={res['auroc_other']:.3f} openloop={res['auroc_openloop']:.3f} openloop_own={res['auroc_openloop_own']:.3f}", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"{run}__ckpt{a.ckpt}.csv"), index=False)


if __name__ == "__main__":
    main(tyro.cli(Args))
