"""M22 fix screen (results/pool/*.json). Per cell and rule: success, message use, final code sizes (1w/2w/3w of 32),
splits (2 words at window 25 -> 3 at the end), success of 2-word and 3-word seeds, and for pooled words the listener's
reach of the pooled goals and the speaker's value of the shared word vs its other words (staleness)."""
import json, os, sys
import numpy as np

for f in sys.argv[1:]:
    for meth, m in json.load(open(f))["methods"].items():
        fin, Q, H = np.array(m["final"]), np.array(m["probe_q"]), np.array(m["probe_hit"])
        codes = Q.argmax(-1); dist = np.array([[len(set(x)) for x in s] for s in codes])
        two = dist[:, 25] == 2; split = (dist[two, -1] == 3).sum()
        pr = []
        for s in range(len(codes)):
            c = codes[s, -1]
            if len(set(c)) != 2: continue
            w = [x for x in set(c) if (c == x).sum() == 2][0]; pg = [k for k in range(3) if c[k] == w]; o = [x for x in range(3) if x != w]
            pr.append([H[s, -1, pg, w].sum(), Q[s, -1][pg][:, w].mean(), Q[s, -1][pg][:, o].mean()])
        pr = np.array(pr).mean(0) if pr else [np.nan] * 3
        sm = lambda k: fin[dist[:, -1] == k, 1].mean() if (dist[:, -1] == k).any() else np.nan
        print(f"{os.path.basename(f)[:-5]:14s}{meth:11s}succ {fin[:, 1].mean():.3f} use {(fin[:, 1] - fin[:, 3]).mean():.3f} | "
              f"1w/2w/3w {(dist[:, -1] == 1).sum():2d}/{(dist[:, -1] == 2).sum():2d}/{(dist[:, -1] == 3).sum():2d} split {split}/{two.sum()} | "
              f"succ|2w {sm(2):.3f} succ|3w {sm(3):.3f} | pooled reach {pr[0]:.2f} Q shared {pr[1]:.3f} other {pr[2]:.3f}")
