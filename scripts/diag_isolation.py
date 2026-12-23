import pickle, sys, numpy as np, torch
from dcr.rl.sac import load_policy
from dcr.eval.rollout import rollout_episodes
from dcr.detectors.twosided import TwoSidedStat
torch.set_num_threads(2)
sys.argv = ["x"]; exec(open("scripts/control_eval.py").read().split("def main(")[0])
rd = "results/raw/Hopper-v5__sac__s1__ckpt150000"; M = pickle.load(open(rd + "/models.pkl", "rb")); rolls = pickle.load(open(rd + "/rollouts.pkl", "rb"))
full = M["full"]; stat = TwoSidedStat(full, M["masked"], mode="multiscale", source="full")
C = np.concatenate([stat.channel_scores(r["obs"], r["act"]) for r in rolls["clean"]]); thr = np.quantile(C, 0.9999, axis=0)
print("thr per channel", thr.round(1))
for fam in []:
    acc, first_over, first_over_any = [], [], []
    for r in rolls[fam]:
        c = stat.channel_scores(r["obs"], r["act"]); on = r["onset"]; ch = r["channels"][0]
        post = c[on:]
        acc.append((post.argmax(1) == ch).mean())
        over = np.where(post[:, ch] > thr[ch])[0]; first_over.append(over[0] if len(over) else -1)
        anyover = np.where((post > thr).any(1))[0]; first_over_any.append((anyover[0], int(post[anyover[0]].argmax())==ch) if len(anyover) else (-1, False))
    print(f"[{fam}] argmax==culprit frac after onset: {np.mean(acc):.2f} | culprit first over thr (steps): {np.median(first_over):.0f} | first any-alarm step: {np.median([a for a,_ in first_over_any]):.0f}, argmax at that alarm correct: {np.mean([b for _,b in first_over_any]):.2f}")
actor = load_policy("data/policies/Hopper-v5__sac__s1/actor_150000.pt")
for fam in ["freeze", "noise", "gain"]:
    for ep in range(4):
        g = DeadReckonGate(full, stat, thr, "dcr", 3)
        flags_t = []
        orig_call = g.__call__
        def wrapped(obs_hist, act_hist, info, g=g, flags_t=flags_t):
            o = orig_call(obs_hist, act_hist, info); flags_t.append(g.flag.copy()); return o
        rs = rollout_episodes(actor, "Hopper-v5", 1, M["scales"], seed=900 + ep, family=fam, substitute_fn=wrapped, max_steps=500)
        r = rs[0]; F = np.array(flags_t); first = [int(np.argmax(F[:, d])) if F[:, d].any() else None for d in range(F.shape[1])]
        print(f"[{fam}] ep{ep} culprit={r['channels']} onset={r['onset']} ret={r['ret']:.0f} len={r['len']} latched={[ (d, first[d]) for d in range(F.shape[1]) if first[d] is not None]}")
