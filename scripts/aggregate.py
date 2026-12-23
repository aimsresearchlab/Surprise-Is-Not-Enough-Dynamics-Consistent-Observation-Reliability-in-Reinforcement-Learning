from __future__ import annotations
import glob, os, sys
import numpy as np
import pandas as pd

PP = ["freeze", "lag", "drift"]; SV = ["spike", "noise", "dropout", "swap"]; MX = ["gain", "saturation"]
ORDER = PP + SV + MX
MAIN_DETS = ["temporal_jump", "reconstruction_ae", "dexter_W32", "innovation_obs", "innovation_residual", "pedm_disagreement", "pedm_nll",
             "twosided_W32", "dcr_multiscale", "dcr_lofo"]
LADDER = ["temporal_jump", "innovation_residual", "twosided_perstep", "twosided_W32", "dcr_multiscale", "dcr_multiscale_masked", "dcr_multiscale_both",
          "L1_jump_lofo", "L2_surprise_lofo", "L3_twosided_lofo", "L4_window_lofo", "L5_cross_lofo", "dcr_allfam"]


def load(root="results/raw"):
    fs = glob.glob(os.path.join(root, "*", "metrics.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def fmt(m, s):
    return "–" if np.isnan(m) else (f"{m:.3f}" if np.isnan(s) else f"{m:.3f}±{s:.3f}")


def table(df, metric="auroc", dets=MAIN_DETS, ckpt=None, env=None):
    d = df.copy()
    if ckpt is not None: d = d[d.ckpt == ckpt]
    if env is not None: d = d[d.env == env]
    d = d[d.detector.isin(dets)]
    g = d.groupby(["detector", "family"])[metric].agg(["mean", "std"]).reset_index()
    piv_m = g.pivot(index="detector", columns="family", values="mean").reindex(index=dets, columns=ORDER)
    piv_s = g.pivot(index="detector", columns="family", values="std").reindex(index=dets, columns=ORDER)
    out = piv_m.copy().astype(object)
    for i in out.index:
        for c in out.columns:
            out.loc[i, c] = fmt(piv_m.loc[i, c], piv_s.loc[i, c])
    out["PP-mean"] = piv_m[PP].mean(1).round(3); out["SV-mean"] = piv_m[SV].mean(1).round(3); out["all-mean"] = piv_m[ORDER].mean(1).round(3)
    return out


if __name__ == "__main__":
    df = load()
    if df.empty:
        print("no results yet"); sys.exit()
    os.makedirs("results/tables", exist_ok=True)
    print("runs:", df.groupby(["env", "ckpt"]).seed.nunique().to_dict())
    for ck in sorted(df.ckpt.unique()):
        for env in sorted(df.env.unique()):
            for metric in ["auroc", "median_delay"]:
                t = table(df, metric, ckpt=ck, env=env)
                t.to_csv(f"results/tables/{metric}_{env}_ckpt{ck}.csv")
            print(f"\n=== {env} ckpt {ck} AUROC (mean±std over seeds) ===")
            print(table(df, "auroc", ckpt=ck, env=env).to_string())
            print(f"--- ladder ---")
            print(table(df, "auroc", dets=LADDER, ckpt=ck, env=env).to_string())
