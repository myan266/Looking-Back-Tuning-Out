"""Loosened (equilibrium) criterion, no injectivity. Per seed, from the speaker's final code c (argmax of its values) and
the listener's probe (reach of landmark k when word m is held all episode):
  working word   a word in use whose goals the listener reaches: sum over k with c(k) = m of reach(k | m) > 0.5
  equilibrium    every word in use works (a signalling-game equilibrium, possibly pooled; no dead word)
  informative    equilibrium with >= 2 words (the message changes where the listener goes)
  ceiling        distinct words / K: what the code allows if every word works (pooled word: one of its goals)
  efficiency     success / ceiling
Columns: success, use, equilibrium seeds, informative-equilibrium seeds, dead-word seeds, mean ceiling, efficiency,
success of informative-equilibrium seeds."""
import json, os, sys
import numpy as np

for f in sys.argv[1:]:
    for meth, m in json.load(open(f))["methods"].items():
        if "probe_q" not in m or meth == "none": continue
        fin = np.array(m["final"]); Q = np.array(m["probe_q"])[:, -1]; H = np.array(m["probe_hit"])[:, -1]
        S, K = Q.shape[:2]; c = Q.argmax(-1)
        eq = np.zeros(S, bool); dead = np.zeros(S, bool); nw = np.zeros(S)
        for s in range(S):
            used = sorted(set(c[s])); nw[s] = len(used)
            works = [H[s, [k for k in range(K) if c[s, k] == w], w].sum() > 0.5 for w in used]
            eq[s] = all(works); dead[s] = not all(works)
        inf = eq & (nw >= 2); ceil = nw / K
        print(f"{f.split('/')[-1][:-5]:20s}{meth:11s}K={K} succ {fin[:, 1].mean():.3f} use {(fin[:, 1] - fin[:, 3]).mean():.3f} | "
              f"equil {eq.sum():2d} informative {inf.sum():2d} dead-word {dead.sum():2d} /{S} | ceiling {ceil.mean():.2f} "
              f"efficiency {(fin[:, 1] / ceil).mean():.2f} | succ|informative {fin[inf, 1].mean() if inf.any() else np.nan:.3f}")
