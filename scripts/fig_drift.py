import sys, glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

files = sys.argv[1:] or glob.glob("results/drift/*ckpt1000000.csv")
df = pd.concat([pd.read_csv(f) for f in files]); W0 = 32
g = df[df.W == W0].groupby(["env", "rate"]).mean(numeric_only=True).reset_index()
envs = [e for e in ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"] if e in set(g.env)]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8.5})
fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), sharex=True, sharey=True)
series = [("auroc_theory_abs", "single-channel prediction for |mean|", "#7a7a7a", ":", None),
          ("auroc_own", "faulty channel only", "#D55E00", "-", "o"),
          ("auroc_other", "other channels only", "#CC79A7", "--", "s"),
          ("auroc_all", "all channels, closed loop", "#0072B2", "-", "^"),
          ("auroc_openloop", "all channels, open loop", "#009E73", "-.", "v")]
for ax, env in zip(axes.ravel(), envs):
    d = g[g.env == env].sort_values("rate")
    for col, lab, c, ls, mk in series:
        ax.plot(d.rate, d[col], color=c, ls=ls, marker=mk, ms=4, lw=1.6 if col == "auroc_all" else 1.3, label=lab)
    ax.set_xscale("log"); ax.set_title(env.replace("-v5", ""), pad=4)
    ax.axhline(0.5, color="#bbbbbb", lw=0.6); ax.set_ylim(0.45, 1.03)
    ax.grid(True, which="major", color="#eeeeee", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
for ax in axes.ravel()[len(envs):]: ax.axis("off")
fig.supxlabel(r"drift rate $\rho$ ($\sigma_d$ per step)", y=0.045)
fig.supylabel(f"AUROC of the windowed mean statistic (W = {W0})", x=0.02)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handlelength=2.4)
fig.tight_layout(rect=(0.03, 0.05, 1, 0.9))
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig_drift.pdf", bbox_inches="tight"); fig.savefig("figures/fig_drift.png", bbox_inches="tight", dpi=200); print("saved figures/fig_drift.pdf")
