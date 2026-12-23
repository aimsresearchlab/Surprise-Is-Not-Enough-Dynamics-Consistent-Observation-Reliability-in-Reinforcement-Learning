from __future__ import annotations

import os, json, time, pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import tyro

from dcr.envs.logger import load_trajectories, episode_arrays
from dcr.rl.sac import load_policy
from dcr.faults.families import ALL_FAMILIES, FaultSampler, corrupt_episode, lofo_splits
from dcr.detectors.predictor import DynamicsPredictor
from dcr.detectors.baselines import (TemporalJump, InnovationGate, TwoSidedInnovation, ReconstructionError,
                                     ProbabilisticEnsemble, DEXTER)
from dcr.detectors.dcr import FeatureExtractor, DCRDetector, LADDER, ALL_FEATURES
from dcr.eval.metrics import summarize, auroc
from dcr.eval.rollout import rollout_episodes


@dataclass
class Args:
    env_id: str = "Hopper-v5"
    seed: int = 1
    ckpt: int = 150_000
    data_dir: str = "data"
    out_dir: str = "results/raw"
    families: list[str] = field(default_factory=lambda: list(ALL_FAMILIES))
    n_eval_clean: int = 40
    n_eval_per_family: int = 30
    n_train_episodes: int = 80        
    rows_per_copy: int = 200          
    k: int = 1                        
    W: int = 32                       
    pred_epochs: int = 30
    head_epochs: int = 15
    ensemble_K: int = 5
    ladder: bool = True
    quick: bool = False               
    tag: str = ""
    torch_threads: int = 2
    max_train_steps: int = 300_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main(args: Args):
    torch.set_num_threads(args.torch_threads)
    if args.quick:
        args.n_eval_clean, args.n_eval_per_family, args.n_train_episodes = 6, 4, 20
        args.pred_epochs, args.head_epochs, args.ensemble_K, args.rows_per_copy = 3, 3, 2, 60
    run = f"{args.env_id}__sac__s{args.seed}"
    out = os.path.join(args.out_dir, f"{run}__ckpt{args.ckpt}{args.tag}")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

  
    df = load_trajectories(os.path.join(args.data_dir, "trajs", run))
    df = df[(df.global_step < args.ckpt) & (df.global_step >= args.ckpt - args.max_train_steps)]
    eps = [(o, a) for _, o, a, *_ in episode_arrays(df) if len(o) >= args.k + 5]
    D, A = eps[0][0].shape[1], eps[0][1].shape[1]
    all_obs = np.concatenate([o for o, _ in eps])
    scales = all_obs.std(0) + 1e-6
    log(f"stream: {len(df)} steps, {len(eps)} episodes, D={D}, A={A}")

    
    full = DynamicsPredictor(D, A, k=args.k, epochs=args.pred_epochs, seed=args.seed)
    masked = DynamicsPredictor(D, A, k=args.k, epochs=args.pred_epochs, seed=args.seed + 1, mask_channels=True)
    from dcr.detectors.baselines import _stack_windows
    X, Y = _stack_windows(eps, args.k)
    log("fit full predictor"); full.fit(X, Y, verbose=True)
    log("fit masked predictor"); masked.fit(X, Y, verbose=True)
    ens = ProbabilisticEnsemble(D, A, K=args.ensemble_K, k=args.k, epochs=args.pred_epochs, mode="nll", seed=args.seed)
    log("fit ensemble"); ens.fit(eps)
    ens_dis = ProbabilisticEnsemble(D, A, K=args.ensemble_K, k=args.k, mode="disagreement", members=ens.members)
    ens_dis.nll_m, ens_dis.nll_s, ens_dis.dis_s = ens.nll_m, ens.nll_s, ens.dis_s
    baselines = [TemporalJump().fit(eps), InnovationGate(full, "residual").fit(eps), InnovationGate(full, "obs").fit(eps),
                 InnovationGate(full, "static").fit(eps), TwoSidedInnovation(full, W=args.W).fit(eps),
                 ReconstructionError(epochs=args.pred_epochs).fit(eps), ens, ens_dis]
    log("fit DEXTER"); baselines.append(DEXTER(W=args.W, seed=args.seed).fit(eps[-args.n_train_episodes:]))
    from dcr.detectors.twosided import TwoSidedStat
    baselines += [TwoSidedStat(full, masked, mode="perstep", source="full", name="twosided_perstep"),
                  TwoSidedStat(full, masked, windows=(32,), mode="window", source="full", name="twosided_W32"),
                  TwoSidedStat(full, masked, mode="multiscale", source="full", name="dcr_multiscale"),
                  TwoSidedStat(full, masked, mode="multiscale", source="masked", name="dcr_multiscale_masked"),
                  TwoSidedStat(full, masked, mode="multiscale", source="both", name="dcr_multiscale_both")]
    ext = FeatureExtractor(full, masked, W=args.W).fit_scales(eps)

  
    train_eps = eps[-args.n_train_episodes:]
    log(f"building feature bank from {len(train_eps)} episodes x {len(args.families)} families")
    bank_X, bank_y, bank_fam = [], [], []

    def keep_rows(Fe, lab, n):
        T = len(Fe)
        idx = np.arange(T) if T <= n else np.sort(rng.choice(T, n, replace=False))
        return Fe[idx], lab[idx]

    for obs, act in train_eps:
        Fe = ext(obs, act); Fe, lab = keep_rows(Fe, np.zeros(obs.shape, bool), args.rows_per_copy)
        bank_X.append(Fe); bank_y.append(lab); bank_fam.append(np.array(["clean"] * len(Fe)))
        for fam in args.families:
            s = FaultSampler([fam], D, rng).sample(episode_len_hint=len(obs))
            if s.onset >= len(obs) - 5:
                s.onset = max(1, len(obs) // 3)
            co, mask = corrupt_episode(obs, s, scales, rng)
            Fe = ext(co, act); Fe, lab = keep_rows(Fe, mask, args.rows_per_copy)
            bank_X.append(Fe); bank_y.append(lab); bank_fam.append(np.array([fam] * len(Fe)))
    bank_X, bank_y, bank_fam = np.concatenate(bank_X), np.concatenate(bank_y), np.concatenate(bank_fam)
    log(f"bank: {bank_X.shape}, pos rate {bank_y.mean():.4f}")

    heads: dict[str, DCRDetector] = {}
    def make_head(name, groups, fams):
        sel = np.isin(bank_fam, list(fams) + ["clean"])
        h = DCRDetector(ext, groups=groups, name=name, epochs=args.head_epochs, seed=args.seed)
        h.fit_head(bank_X[sel], bank_y[sel]); return h
    log("training heads")
    heads["dcr_allfam"] = make_head("dcr_allfam", ("twosided", "window", "cross"), args.families)
    for h, tr in lofo_splits(args.families):
        heads[f"dcr_lofo__{h}"] = make_head(f"dcr_lofo__{h}", ("twosided", "window", "cross"), tr)
        if args.ladder:
            for rung, groups in LADDER.items():
                heads[f"{rung}_lofo__{h}"] = make_head(f"{rung}_lofo__{h}", tuple(groups), tr)
    log(f"{len(heads)} heads trained")
    pickle.dump({"full": full, "masked": masked, "ext": ext, "heads": heads, "scales": scales, "baselines": baselines},
                open(os.path.join(out, "models.pkl"), "wb"))

  
    actor = load_policy(os.path.join(args.data_dir, "policies", run, f"actor_{args.ckpt}.pt"))
    roll_path = os.path.join(out, "rollouts.pkl")
    if os.path.exists(roll_path):
        rolls = pickle.load(open(roll_path, "rb"))
    else:
        log("rolling out clean"); rolls = {"clean": rollout_episodes(actor, args.env_id, args.n_eval_clean, scales, seed=10_000 + args.seed)}
        for fam in args.families:
            log(f"rolling out {fam}"); rolls[fam] = rollout_episodes(actor, args.env_id, args.n_eval_per_family, scales, seed=20_000 + args.seed, family=fam)
        pickle.dump(rolls, open(roll_path, "wb"))
    log("clean return %.1f, len %.0f" % (np.mean([r["ret"] for r in rolls["clean"]]), np.mean([r["len"] for r in rolls["clean"]])))

   
    for fam, rs in rolls.items():
        for r in rs:
            r["feat"] = ext(r["obs"], r["act"])
    rows, raw = [], {}
    zi = ALL_FEATURES.index("z_masked")

    def record(det_name, fam, scorer):
        recs, chan_aucs = [], []
        for r in rolls["clean"] + rolls[fam]:
            s, c = scorer(r)
            y = r["mask"].any(1)
            recs.append({"y": y, "s": s, "onset": r["onset"]})
            if c is not None and r["onset"] is not None:
                chan_aucs.append(auroc(r["mask"].reshape(-1), c.reshape(-1)))
        m = summarize(recs)
        m["chan_auroc"] = float(np.nanmean(chan_aucs)) if chan_aucs else float("nan")
        rows.append({"env": args.env_id, "seed": args.seed, "ckpt": args.ckpt, "detector": det_name, "family": fam, **m})
        raw[(det_name, fam)] = [r["s"] for r in recs]

    for fam in args.families:
        for b in baselines:
            record(b.name, fam, lambda r, b=b: b.score(r["obs"], r["act"]))
        record("masked_innovation_onesided", fam, lambda r: (np.abs(r["feat"][..., zi]).max(1), np.abs(r["feat"][..., zi])))
        record("dcr_allfam", fam, lambda r: heads["dcr_allfam"].score_features(r["feat"]))
        record("dcr_lofo", fam, lambda r, fam=fam: heads[f"dcr_lofo__{fam}"].score_features(r["feat"]))
        if args.ladder:
            for rung in LADDER:
                record(f"{rung}_lofo", fam, lambda r, fam=fam, rung=rung: heads[f"{rung}_lofo__{fam}"].score_features(r["feat"]))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pickle.dump({"raw": raw, "rolls_meta": {f: [{k: r[k] for k in ("family", "onset", "channels", "params", "ret", "len")} for r in rs] for f, rs in rolls.items()}}, open(os.path.join(out, "scores.pkl"), "wb"))
    json.dump(vars(args), open(os.path.join(out, "args.json"), "w"), indent=1, default=str)
    piv = res.pivot(index="detector", columns="family", values="auroc").round(3)
    piv["mean"] = piv.mean(1).round(3)
    log("\n" + piv.to_string())
    return res


if __name__ == "__main__":
    main(tyro.cli(Args))
