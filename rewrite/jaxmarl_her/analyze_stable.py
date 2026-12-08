"""Code-stability screen (results/stable/*.json; M18). Per cell and listener rule:
  succ, use   final greedy success and message use (success minus success with shuffled messages)
  coded       seeds whose speaker code moves the listener: true gap > 0.1 at the end (of 32)
  gap         final true gap: P(listener reaches g | speaker's word for g) - mean over the other words
  dist        distinct words in the speaker's code at the end (from the logged sends of the last window)
  churn       fraction of evaluation windows in which the logged code (most sent word per goal) changed,
              windows 1-15 / 15-30 / 30-50
Reference rows: PS 0.1 (results/diag/K3_shared_ps0.1.json) and the earlier no-PS factorial cells.
"""
import json, os, sys
import numpy as np


def row(name, f, meths=("naive", "canon")):
    if not os.path.exists(f):
        return
    d = json.load(open(f))["methods"]
    for meth in meths:
        if meth not in d:
            continue
        m = d[meth]
        fin = np.array(m["final"])
        c = np.array(m["cooc"])
        c = c[:, :, 0] if c.ndim == 5 else c
        codes = c.argmax(-1)
        ch = (codes[:, 1:] != codes[:, :-1]).any(-1)
        seg = lambda x, y: ch[:, x:y].mean() if ch.shape[1] > x else np.nan
        dist = np.mean([len(set(x)) for x in codes[:, -1]])
        coded = gap = np.nan
        if "probe_q" in m:
            hit = np.array(m["probe_hit"])[:, -1]                       # seeds x landmark x word
            sc = codes[:, -1]
            K = sc.shape[-1]
            oh = np.eye(K)[sc]                                          # seeds x goal x word
            tg = ((hit * oh).sum(-1) - (hit * (1 - oh)).sum(-1) / (K - 1)).mean(-1)
            coded, gap = (tg > 0.1).sum(), tg.mean()
        print(f"{name:22s}{'std' if meth == 'naive' else 'CHR':5s}{fin[:, 1].mean():.3f}  {(fin[:, 1] - fin[:, 3]).mean():.3f}  "
              f"{coded:>4}  {gap:.3f}  {dist:.1f}   {seg(0, 15):.2f} / {seg(15, 30):.2f} / {seg(30, 50):.2f}")


print(f"{'cell':22s}{'rule':5s}succ   use    coded gap    dist  churn 1-15 / 15-30 / 30-50")
row("PS 0.1 shared (ref)", "results/diag/K3_shared_ps0.1.json")
row("noPS shared all", "results/diag/K3_shared_ps0.json")
for f in sorted(os.listdir("results/stable")) if len(sys.argv) < 2 else sys.argv[1:]:
    if f.endswith(".json"):
        row(os.path.basename(f)[:-5], f if os.path.exists(f) else os.path.join("results/stable", f))
