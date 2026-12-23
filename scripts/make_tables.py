import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from aggregate import load, ORDER, PP, SV, MX

NAMES = {"temporal_jump": "Temporal jump", "reconstruction_ae": "Reconstruction (AE)", "dexter_W32": "DEXTER-style (IF)",
         "innovation_obs": "Innovation / obs.\\ spread", "innovation_residual": "Innovation / own scale (1-sided)",
         "pedm_disagreement": "PEDM-style disagreement", "pedm_nll": "PEDM-style NLL", "pedm_nll_W32": "PEDM-style NLL, windowed", "cusum_k05": "CUSUM on residual ($k{=}0.5$, $h{=}5$)", "nis_W32": "$\\chi^2$ innovation test $W{=}32$", "twosided_perstep": "2-sided, per step",
         "twosided_W32": "2-sided, windowed $W{=}32$", "dcr_multiscale": "\\textbf{DCR} (2-sided, multi-scale)",
         "dcr_multiscale_masked": "DCR on leave-channel-out residual", "dcr_multiscale_both": "DCR, both residuals",
         "dcr_lofo": "Learned head (LOFO)", "dcr_allfam": "Learned head (all families)"}
MAIN = ["temporal_jump", "reconstruction_ae", "dexter_W32", "innovation_obs", "innovation_residual", "pedm_disagreement", "pedm_nll", "pedm_nll_W32", "cusum_k05", "nis_W32", "twosided_W32", "dcr_multiscale", "dcr_lofo"]
LADDER = ["temporal_jump", "innovation_residual", "twosided_perstep", "pedm_nll_W32", "twosided_W32", "dcr_multiscale", "dcr_multiscale_masked", "dcr_multiscale_both", "dcr_lofo", "dcr_allfam"]


def cell(m, s, bold=False, nd=3):
    if np.isnan(m): return "--"
    t = fmt_cell(m, s, nd)
    return f"\\textbf{{{t}}}" if bold else t


def ck_str(c):
    return "1M" if c == 1_000_000 else f"{c // 1000}k"


def fmt_cell(m, s, nd=3):
    return f"{m:.{nd}f}\\tiny{{$\\pm${0 if np.isnan(s) else s:.{nd}f}}}"


def family_table(df, env, ckpt, dets, metric="auroc", caption="", label="", lower_better=False):
    nd = 1 if "delay" in metric else 3
    d = df[(df.env == env) & (df.ckpt == ckpt) & df.detector.isin(dets)]
    g = d.groupby(["detector", "family"])[metric].agg(["mean", "std"])
    n_seeds = d.seed.nunique()
    lines = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
             f"\\caption{{{caption} {env}, {ck_str(ckpt)} steps, {n_seeds} seed{'s' if n_seeds > 1 else ''}. Held-out fault family in columns; PP = plausibility-preserving, SV = surprise-visible. Mean$\\pm$std over seeds.}}",
             f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "c" * len(ORDER) + "cc}\\toprule",
             "Detector & " + " & ".join(ORDER) + " & PP & all \\\\",
             " & " + " & ".join(["PP"] * len(PP) + ["SV"] * len(SV) + ["mix"] * len(MX)) + " & mean & mean \\\\\\midrule"]
    means = {det: g.loc[det]["mean"].reindex(ORDER) if det in g.index.get_level_values(0) else pd.Series(np.nan, index=ORDER) for det in dets}
    agg = min if lower_better else max
    best = {f: agg(means[det][f] for det in dets if not np.isnan(means[det][f])) for f in ORDER}
    for det in dets:
        if det not in g.index.get_level_values(0): continue
        row = [NAMES.get(det, det)]
        for f in ORDER:
            m, s = g.loc[(det, f)] if (det, f) in g.index else (np.nan, np.nan)
            row.append(cell(m, s, bold=(abs(m - best[f]) < 1e-9), nd=nd))
        row.append(f"{means[det][PP].mean():.{nd}f}"); row.append(f"{means[det][ORDER].mean():.{nd}f}")
        lines.append(" & ".join(row) + " \\\\")
        if det in ("pedm_nll_W32",): lines.append("\\midrule")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    return "\n".join(lines)


def summary_table(df, ckpt, dets, envs=("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"), label="tab:summary"):
    d = df[(df.ckpt == ckpt) & df.detector.isin(dets)]
    n_seeds = sorted({d[d.env == e].seed.nunique() for e in envs})
    seed_str = f"{n_seeds[0]} seeds" if len(n_seeds) == 1 else f"{n_seeds[0]}--{n_seeds[-1]} seeds"
    lines = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{Held-out AUROC at {ck_str(ckpt)} steps, {seed_str}: mean over the nine fault families (all) and over the three plausibility-preserving families (PP), averaged over seeds. Per-family tables, with two further weak baselines, in Appendix~\\ref{{app:more}}.}}",

             f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "cc" * len(envs) + "}\\toprule",
             "Detector & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{e.replace('-v5', '')}}}" for e in envs) + " \\\\",
             " & " + " & ".join(["PP & all"] * len(envs)) + " \\\\\\midrule"]
    per_seed = d.groupby(["env", "detector", "seed", "family"]).auroc.mean().unstack("family")
    vals = {}
    for det in dets:
        row = [NAMES.get(det, det)]
        for e in envs:
            try:
                x = per_seed.loc[(e, det)]
                pp, al = x[PP].mean(axis=1).mean(), x[ORDER].mean(axis=1).mean()
            except KeyError:
                pp, al = np.nan, np.nan
            vals[(det, e)] = (pp, al)
        lines.append("PLACEHOLDER_" + det)
    for e in envs:
        for j in range(2):
            best = max((vals[(det, e)][j] for det in dets if not np.isnan(vals[(det, e)][j])), default=np.nan)
            for det in dets:
                vals[(det, e, j)] = abs(vals[(det, e)][j] - best) < 1e-9
    out = []
    for ln in lines:
        if ln.startswith("PLACEHOLDER_"):
            det = ln[len("PLACEHOLDER_"):]; row = [NAMES.get(det, det)]
            for e in envs:
                for j in range(2):
                    v = vals[(det, e)][j]; row.append("--" if np.isnan(v) else (f"\\textbf{{{v:.3f}}}" if vals[(det, e, j)] else f"{v:.3f}"))
            out.append(" & ".join(row) + " \\\\" + ("\\midrule" if det == "pedm_nll_W32" else ""))
        else:
            out.append(ln)
    out += ["\\bottomrule\\end{tabular}\\end{table}"]
    return "\n".join(out)


def summary_table_metric(df, ckpt, dets, metric, title, label, envs=("Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"), lower_better=False):
    d = df[(df.ckpt == ckpt) & df.detector.isin(dets)]
    per = d.groupby(["env", "detector", "seed", "family"])[metric].mean().unstack("family")[ORDER].mean(axis=1).groupby(["env", "detector"]).mean()
    lines = ["\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{5pt}",
             f"\\caption{{{title}, averaged over the nine held-out fault families and five seeds, {ck_str(ckpt)} steps.}}", f"\\label{{{label}}}",
             "\\begin{tabular}{l" + "c" * len(envs) + "}\\toprule", "Detector & " + " & ".join(e.replace("-v5", "") for e in envs) + " \\\\\\midrule"]
    vals = {(det, e): per.get((e, det), np.nan) for det in dets for e in envs}
    for e in envs:
        col = [vals[(det, e)] for det in dets if not np.isnan(vals[(det, e)])]
        best = (min if lower_better else max)(col) if col else np.nan
        for det in dets: vals[(det, e, "b")] = abs(vals[(det, e)] - best) < 1e-9
    for det in dets:
        row = [NAMES.get(det, det)] + [("--" if np.isnan(vals[(det, e)]) else (f"\\textbf{{{vals[(det, e)]:.3f}}}" if vals[(det, e, "b")] else f"{vals[(det, e)]:.3f}")) for e in envs]
        lines.append(" & ".join(row) + " \\\\" + ("\\midrule" if det == "pedm_nll_W32" else ""))
    lines += ["\\bottomrule\\end{tabular}\\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    df = load(); os.makedirs("paper/tables", exist_ok=True)
    for ck in sorted(df.ckpt.unique()):
        for env in sorted(df.env.unique()):
            open(f"paper/tables/main_{env}_{ck}.tex", "w").write(family_table(df, env, ck, MAIN, "auroc", "Held-out AUROC.", f"tab:main_{env}_{ck}"))
            open(f"paper/tables/ladder_{env}_{ck}.tex", "w").write(family_table(df, env, ck, LADDER, "auroc", "Input ladder, held-out AUROC.", f"tab:ladder_{env}_{ck}"))
            open(f"paper/tables/delay_{env}_{ck}.tex", "w").write(family_table(df, env, ck, MAIN, "median_delay_far001", "Median detection delay in steps at 0.1\\% per-step FAR (lower is better; median within a seed, mean and std across seeds).", f"tab:delay_{env}_{ck}", lower_better=True))
    for ck in sorted(df.ckpt.unique()):
        open(f"paper/tables/summary_{ck}.tex", "w").write(summary_table(df, ck, [d for d in MAIN if d not in ("innovation_obs", "pedm_disagreement")], label=f"tab:summary_{ck}"))
        for env in sorted(df.env.unique()):
            open(f"paper/tables/chan_{env}_{ck}.tex", "w").write(family_table(df, env, ck, ["temporal_jump", "reconstruction_ae", "innovation_residual", "twosided_W32", "dcr_multiscale"], "chan_auroc", "Channel-level held-out AUROC (the faulted channel's own score vs.\\ its label).", f"tab:chan_{env}_{ck}"))
    for ck in sorted(df.ckpt.unique()):
        open(f"paper/tables/head_allfam_{ck}.tex", "w").write(summary_table(df, ck, ["dcr_multiscale", "dcr_lofo", "dcr_allfam"], label=f"tab:head_allfam_{ck}")
             .replace("Held-out AUROC at", "Learned head trained on all nine families (not held out) vs.\\ leave-one-family-out vs.\\ the fixed statistic. AUROC at"))
        open(f"paper/tables/auprc_{ck}.tex", "w").write(summary_table_metric(df, ck, MAIN, "auprc", "Held-out AUPRC (faulty steps positive)", f"tab:auprc_{ck}"))
        open(f"paper/tables/far95_{ck}.tex", "w").write(summary_table_metric(df, ck, MAIN, "far_at_95tpr", "False-alarm rate at 95\\% recall (lower is better)", f"tab:far95_{ck}", lower_better=True))
    if os.path.exists("results/ant_split.csv"):
        a = pd.read_csv("results/ant_split.csv")
        for ck in sorted(a.ckpt.unique()):
            g = a[a.ckpt == ck].groupby(["group", "family"]).auroc.agg(["mean", "std"])
            n = a[a.ckpt == ck].seed.nunique()
            lines = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
                     f"\\caption{{Ant-v5 at {ck_str(ck)} steps, {n} seed{'s' if n > 1 else ''}: held-out AUROC of the DCR statistic by the group of the faulted channel (27 kinematic channels vs.\\ 78 contact-force channels).}}",
                     f"\\label{{tab:ant_split_{ck}}}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "c" * len(ORDER) + "}\\toprule", "Channel group & " + " & ".join(ORDER) + " \\\\\\midrule"]
            for grp in ["kinematic", "contact"]:
                row = [grp.capitalize()] + [cell(*g.loc[(grp, f)]) if (grp, f) in g.index else "--" for f in ORDER]
                lines.append(" & ".join(row) + " \\\\")
            lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
            open(f"paper/tables/ant_split_{ck}.tex", "w").write("\n".join(lines))
    print("tables written:", len(os.listdir("paper/tables")))


def drift_table():
    fs = sorted(glob.glob("results/drift/*.csv"))
    if not fs: return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); d = d[d.W == 32]
    envs = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]; rates = sorted(d.rate.unique())
    lines = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Drift sweep, AUROC of the windowed-mean statistic ($W{=}32$) at both checkpoints, closed loop, mean over " + str(d.seed.nunique()) + " seed(s). For each task and drift rate $\\rho$ (in $\\sigma_d$ per step): the single-channel prediction for the absolute windowed mean, the faulty channel's own term, the remaining channels' term, and all channels.}",
             "\\label{tab:drift_sweep}", "\\begin{tabular}{ll" + "cccc" * 2 + "}\\toprule",
             " & & \\multicolumn{4}{c}{150k steps} & \\multicolumn{4}{c}{1M steps} \\\\",
             "Task & $\\rho$ & pred. & own & other & all & pred. & own & other & all \\\\\\midrule"]
    for e in envs:
        for i, r in enumerate(rates):
            row = [e.replace("-v5", "") if i == 0 else "", f"{r:g}"]
            for ck in [150000, 1000000]:
                x = d[(d.env == e) & (d.ckpt == ck) & (d.rate == r)]
                row += ["--"] * 4 if x.empty else [f"{x[c].mean():.3f}" for c in ["auroc_theory_abs", "auroc_own", "auroc_other", "auroc_all"]]
            lines.append(" & ".join(row) + " \\\\")
        if e != envs[-1]: lines.append("\\midrule")
    lines += ["\\bottomrule\\end{tabular}\\end{table}"]
    open("paper/tables/drift_sweep.tex", "w").write("\n".join(lines)); print("drift table written")


drift_table()
