from __future__ import annotations
import os, pickle
from dataclasses import dataclass, field
import numpy as np, pandas as pd, torch, tyro

from dcr.rl.sac import load_policy
from dcr.eval.rollout import rollout_episodes
from dcr.detectors.predictor import make_windows
from dcr.detectors.twosided import TwoSidedStat


@dataclass
class Args:
    env_id: str = "Hopper-v5"; seed: int = 1; ckpt: int = 150_000; data_dir: str = "data"; res_dir: str = "results/raw"
    families: list[str] = field(default_factory=lambda: ["freeze", "lag", "drift", "noise", "dropout", "gain", "spike", "swap", "saturation"])
    n_eps: int = 15; q: float = 0.9999; debounce: int = 3; out_dir: str = "results/control"


class DeadReckonGate:
    def __init__(self, full, stat: TwoSidedStat | None, thr: np.ndarray | None, mode: str, debounce: int = 3, W: int = 128, max_flags: int = 3,
                 thr_hidden: np.ndarray | None = None):
        self.full, self.stat, self.thr, self.mode, self.debounce, self.W, self.max_flags = full, stat, thr, mode, debounce, W, max_flags
        self.thr_hidden = thr_hidden if thr_hidden is not None else thr
        self.reset()

    def reset(self):
        self.flag = None; self.count = None; self.rep = []

    def __call__(self, obs_hist, act_hist, info):
        o = obs_hist[-1].copy(); D = len(o)
        if self.flag is None:
            self.flag = np.zeros(D, bool); self.count = np.zeros(D, int); self.rep = []
        k = self.full.k
        if len(act_hist) >= k + 1:
            if self.mode == "dcr":
                obs_al = obs_hist[1:]
                L = self.W + k + 2
                if not self.flag.any():
                    c = self.stat.channel_scores(obs_al[-L:], act_hist[-L:])[-1]
                else:
                    c = self.stat.channel_scores(obs_al[-L:], act_hist[-L:], hidden=self.flag)[-1]
                    c[self.flag] = 0.0
                thr = self.thr if not self.flag.any() else self.thr_hidden
                self.count = np.where(c > thr, self.count + 1, 0)
                cand = (self.count >= self.debounce) & ~self.flag
                if cand.any() and self.flag.sum() < self.max_flags:
                    d = int(np.argmax(np.where(cand, c / self.thr, -np.inf))); self.flag[d] = True; self.count[:] = 0
            else:
                self.flag = info["fault_mask"].astype(bool)
            if self.flag.any():
                if self.mode == "clean_oracle":
                    o[self.flag] = info["clean_obs"][self.flag]
                else:
                    rep = np.array(self.rep[-k:]); a = np.array(act_hist[-k:])
                    if len(rep) == k:
                        X = np.concatenate([np.concatenate([rep[j], a[j]]) for j in range(k)])[None].astype(np.float32)
                        mu, _ = self.full.predict(X)
                        o[self.flag] = mu[0, self.flag]
        self.rep.append(o.copy())
        return o


def main(a: Args):
    torch.set_num_threads(2)
    run = f"{a.env_id}__sac__s{a.seed}"; rd = os.path.join(a.res_dir, f"{run}__ckpt{a.ckpt}")
    M = pickle.load(open(os.path.join(rd, "models.pkl"), "rb")); rolls = pickle.load(open(os.path.join(rd, "rollouts.pkl"), "rb"))
    full = M["full"]; stat = TwoSidedStat(full, M["masked"], mode="multiscale", source="full")
    C = np.concatenate([stat.channel_scores(r["obs"], r["act"]) for r in rolls["clean"]])
    thr = np.quantile(C, a.q, axis=0)
    rng = np.random.default_rng(a.seed); D = C.shape[1]; Ch = []
    for r in rolls["clean"]:
        h = np.zeros(D, bool); h[rng.integers(D)] = True
        c = stat.channel_scores(r["obs"], r["act"], hidden=h); c[:, h] = np.nan; Ch.append(c)
    thr_hidden = np.nanquantile(np.concatenate(Ch), a.q, axis=0)
    print("thr", thr.round(1), "thr_hidden", thr_hidden.round(1), flush=True)
    actor = load_policy(os.path.join(a.data_dir, "policies", run, f"actor_{a.ckpt}.pt"))
    rows = []
    clean = rollout_episodes(actor, a.env_id, a.n_eps, M["scales"], seed=5000 + a.seed)
    rows += [{"family": "clean", "condition": "clean", "ret": r["ret"], "len": r["len"]} for r in clean]
    g = DeadReckonGate(full, stat, thr, "dcr", a.debounce, thr_hidden=thr_hidden)
    rs = rollout_episodes(actor, a.env_id, a.n_eps, M["scales"], seed=5000 + a.seed, substitute_fn=g)
    rows += [{"family": "clean", "condition": "gated_dcr", "ret": r["ret"], "len": r["len"]} for r in rs]
    print("clean", pd.DataFrame(rows).groupby("condition").ret.mean().round(1).to_dict(), flush=True)
    for fam in a.families:
        conds = [("fault", None), ("gated_dcr", DeadReckonGate(full, stat, thr, "dcr", a.debounce, thr_hidden=thr_hidden)),
                 ("gated_oracle", DeadReckonGate(full, None, None, "oracle")), ("clean_oracle", DeadReckonGate(full, None, None, "clean_oracle"))]
        for cond, fn in conds:
            rs = rollout_episodes(actor, a.env_id, a.n_eps, M["scales"], seed=6000 + a.seed, family=fam, substitute_fn=fn)
            rows += [{"family": fam, "condition": cond, "ret": r["ret"], "len": r["len"]} for r in rs]
        print(fam, pd.DataFrame(rows).query("family==@fam").groupby("condition").ret.mean().round(1).to_dict(), flush=True)
    df = pd.DataFrame(rows); df["env"], df["seed"], df["ckpt"] = a.env_id, a.seed, a.ckpt
    os.makedirs(a.out_dir, exist_ok=True); df.to_csv(os.path.join(a.out_dir, f"{run}__ckpt{a.ckpt}.csv"), index=False)
    print(df.groupby(["family", "condition"]).ret.agg(["mean", "std"]).round(1))


if __name__ == "__main__":
    main(tyro.cli(Args))
