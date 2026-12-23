import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "scripts"); from aggregate import load, ORDER
ENVS = ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]
BASE = [("pedm_nll", "per-step"), ("pedm_nll_W32", "windowed")]
df = load()
for ck in [1_000_000, 150_000]:
    d = df[df.ckpt == ck]; lines = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
        f"\\caption{{DCR minus the PEDM-style NLL baseline, per-step and windowed ($W{{=}}32$), in AUROC points at {'1M' if ck==1_000_000 else '150k'} steps: mean over five seeds with a 95\\% confidence interval from a paired $t$-test over seeds; $^*$ marks $p<0.05$ (two-sided). A positive value favours DCR.}}",
        f"\\label{{tab:sig_{ck}}}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "cc" * len(ENVS) + "}\\toprule",
        "Family & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{e.replace('-v5','')}}}" for e in ENVS) + " \\\\",
        " & " + " & ".join(["per-step & windowed"] * len(ENVS)) + " \\\\\\midrule"]
    sig = {b: 0 for b, _ in BASE}; pos = {b: 0 for b, _ in BASE}; cells = 0
    for fam in ORDER:
        row = [fam]
        for e in ENVS:
            for b, _ in BASE:
                a = d[(d.env == e) & (d.family == fam) & (d.detector == "dcr_multiscale")].set_index("seed").auroc
                c = d[(d.env == e) & (d.family == fam) & (d.detector == b)].set_index("seed").auroc
                s = a.index.intersection(c.index); diff = (a[s] - c[s]).values * 100
                m = diff.mean(); se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
                if len(diff) > 1 and se > 0:
                    t = stats.ttest_rel(a[s].values, c[s].values); p = t.pvalue; h = stats.t.ppf(0.975, len(diff) - 1) * se
                else: p, h = np.nan, 0.0
                star = "$^*$" if p < 0.05 else ""
                row.append(f"{m:+.1f}{star} \\tiny{{[{m-h:+.1f}, {m+h:+.1f}]}}")
                if e != "Ant-v5" or True: cells += 1
                sig[b] += int(p < 0.05); pos[b] += int(m > 0)
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    open(f"paper/tables/sig_{ck}.tex", "w").write("\n".join(lines))
    n = len(ORDER) * len(ENVS)
    print(ck, {b: f"positive {pos[b]}/{n}, significant {sig[b]}/{n}" for b in sig})
