"""Pooling-escape screen (results/pool/*.json). Per cell and listener rule, from the speaker's greedy code (argmax of its
values at each probe) and the paired listener probe (P(reach landmark | word held all episode)):
  succ, use     final success and message use
  1w/2w/3w      seeds whose final code has 1 / 2 / 3 distinct words
  split         seeds with a 2-word code at window 25 that end with 3 words (of those with 2 words at window 25)
  unused        among seeds ending pooled (< 3 words): does a word the code does not use send the listener somewhere
                of its own? min over the code's words of the total-variation distance between the listener's landmark
                distributions under the unused word and under that word (0 = it acts like a used word)
  used          the same between the code's distinct words (how differently the used words act)
  succ|3w       success of the seeds ending with 3 words
"""
import json, os, sys, glob
import numpy as np


def tv(h, a, b):       # h: landmark x word; distributions over landmarks (plus "none")
    pa = np.append(h[:, a], max(0.0, 1 - h[:, a].sum())); pb = np.append(h[:, b], max(0.0, 1 - h[:, b].sum()))
    return 0.5 * np.abs(pa - pb).sum()


for f in sorted(glob.glob("results/pool/*.json")) if len(sys.argv) < 2 else sys.argv[1:]:
    d = json.load(open(f))["methods"]
    for meth, m in d.items():
        fin = np.array(m["final"]); q = np.array(m["probe_q"]); hit = np.array(m["probe_hit"])
        K = q.shape[-1]
        codes = q.argmax(-1)                                     # seeds x windows+1 x goals
        dist = np.array([[len(set(x)) for x in s] for s in codes])
        mid = min(25, dist.shape[1] - 1)
        two_mid = dist[:, mid] == 2
        split = (dist[two_mid, -1] == 3).sum()
        un, us = [], []
        for s in range(len(dist)):
            if dist[s, -1] < K:
                used = sorted(set(codes[s, -1])); h = hit[s, -1]
                un += [min(tv(h, w, u) for u in used) for w in range(K) if w not in used]
                us += [tv(h, u, v) for i, u in enumerate(used) for v in used[i + 1:]]
        s3 = dist[:, -1] == 3
        print(f"{os.path.basename(f)[:-5]:12s} {meth:11s} succ {fin[:, 1].mean():.3f} use {(fin[:, 1] - fin[:, 3]).mean():.3f} | "
              f"1w/2w/3w {(dist[:, -1] == 1).sum():2d}/{(dist[:, -1] == 2).sum():2d}/{s3.sum():2d} | split {split}/{two_mid.sum()} | "
              f"unused {np.mean(un) if un else np.nan:.3f} used {np.mean(us) if us else np.nan:.3f} | "
              f"succ|3w {fin[s3, 1].mean() if s3.any() else np.nan:.3f}")
