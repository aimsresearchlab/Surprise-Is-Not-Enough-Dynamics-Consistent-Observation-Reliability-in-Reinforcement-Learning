from __future__ import annotations
import os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DETS = [("temporal_jump", "temporal jump (surprise)", "#D55E00", "-"),
        ("reconstruction_ae", "reconstruction error (surprise)", "#CC79A7", "--"),
        ("two_sided_innovation_W32", "two-sided innovation (classical)", "#009E73", "-."),
        ("dcr_multiscale", "DCR (ours)", "#0072B2", "-")]


def main(res_dir, out="figures/fig1_frozen.pdf", family="freeze", ep_rank=0, smooth=9):
    M = pickle.load(open(os.path.join(res_dir, "models.pkl"), "rb")); rolls = pickle.load(open(os.path.join(res_dir, "rollouts.pkl"), "rb"))
    base = {b.name: b for b in M["baselines"]}
    cands = [i for i, r in enumerate(rolls[family]) if r["len"] - r["onset"] > 200 and r["onset"] >= 100]
    i = (cands or list(range(len(rolls[family]))))[ep_rank]
    r = rolls[family][i]; ch = r["channels"][0]; onset = r["onset"]
    T = min(r["len"] - smooth, onset + 250); t0 = max(0, onset - 120)

    def chan_scores(det, rr):
        return base[det].score(rr["obs"], rr["act"])[1][:, ch]

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.1})
    ax = axes[0]
    ax.plot(np.arange(t0, T), r["clean_obs"][t0:T, ch], color="#7a7a7a", lw=1.3, label="true value")
    ax.plot(np.arange(t0, T), r["obs"][t0:T, ch], color="#111111", lw=1.3, ls="--", label="received")
    ax.axvline(onset, color="#999999", lw=0.8, ls=":"); ax.set_ylabel(f"observation\nchannel {ch}")
    ax.text(onset + 3, ax.get_ylim()[1], "sensor freezes", fontsize=8, color="#555555", va="top")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for det, lab, c, ls in DETS:
        clean = np.concatenate([chan_scores(det, rr) for rr in rolls["clean"]]); clean.sort()
        s = chan_scores(det, r)
        rel = 1.0 - np.searchsorted(clean, s, side="left") / len(clean)
        if smooth > 1:
            rel = np.convolve(rel, np.ones(smooth) / smooth, mode="same")
        ax.plot(np.arange(t0, T), rel[t0:T], color=c, lw=1.7, ls=ls, label=lab)
    ax.axvline(onset, color="#999999", lw=0.8, ls=":")
    ax.set_ylim(-0.03, 1.08); ax.set_ylabel("estimated reliability of channel\n(1 − clean-score percentile)"); ax.set_xlabel("environment step")
    ax.set_xlim(t0, T); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200); fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print("saved", out, "episode", i, "channel", ch, "onset", onset)


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:]))
