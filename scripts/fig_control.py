import glob, sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ORDER = ["freeze", "lag", "drift", "spike", "noise", "dropout", "swap", "gain", "saturation"]
files = sys.argv[1:] or glob.glob("results/control/*ckpt1000000.csv")
df = pd.concat([pd.read_csv(f) for f in files])
envs = sorted(df.env.unique())
fig, axes = plt.subplots(1, len(envs), figsize=(3.4 * len(envs), 2.7), sharey=False)
for ax, env in zip(np.atleast_1d(axes), envs):
    d = df[df.env == env]
    clean = d[(d.family == "clean") & (d.condition == "clean")].ret.mean()
    g = d[d.family != "clean"].groupby(["family", "condition"]).ret.agg(["mean", "sem"]).reset_index()
    x = np.arange(len(ORDER)); w = 0.27
    for i, (cond, lab, c) in enumerate([("fault", "fault, no gating", "#D55E00"), ("gated_dcr", "gated by DCR", "#0072B2"), ("gated_oracle", "gated by true mask", "#009E73")]):
        m = [g[(g.family == f) & (g.condition == cond)]["mean"].values[0] / clean if ((g.family == f) & (g.condition == cond)).any() else np.nan for f in ORDER]
        e = [g[(g.family == f) & (g.condition == cond)]["sem"].values[0] / clean if ((g.family == f) & (g.condition == cond)).any() else 0 for f in ORDER]
        ax.bar(x + (i - 1) * w, m, w, yerr=e, color=c, label=lab, error_kw={"lw": 0.8}, linewidth=0)
    ax.axhline(1.0, color="#7a7a7a", lw=0.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=45, ha="right", fontsize=8)
    ax.set_title(env, fontsize=9); ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(0, 1.15)
np.atleast_1d(axes)[0].set_ylabel("return / clean return"); np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5 * len(envs), -0.45), ncol=3)
os.makedirs("figures", exist_ok=True); fig.savefig("figures/fig_control.pdf", bbox_inches="tight"); fig.savefig("figures/fig_control.png", bbox_inches="tight", dpi=200); print("saved")
