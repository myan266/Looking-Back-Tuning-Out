"""M22 diagnosis (results/pooled_fixed/*.json): listener under a fixed noiseless speaker. Per map and rule, from the
paired probe (word held all episode): under each goal's word, P(reach that goal) and P(reach any landmark), at windows
10 / 25 / 50. For the pooled map 0,1,1 the shared word is 1, pooled goals 1 and 2; 'nearest pooled' = P(the landmark
nearest at the end is a pooled goal | shared word)."""
import json, sys, glob, os
import numpy as np

for f in sorted(glob.glob("results/pooled_fixed/*.json")) if len(sys.argv) < 2 else sys.argv[1:]:
    d = json.load(open(f)); mp = [int(x.split("|")[0]) for x in d["args"]["fixed_map"].split(",")]   # first word per goal
    for meth, m in d["methods"].items():
        H, N, fin = np.array(m["probe_hit"]), np.array(m["probe_near"]), np.array(m["final"])
        cells = []
        for t in (10, 25, -1):
            h, n = H[:, t].mean(0), N[:, t].mean(0)          # landmark x word
            own = np.mean([h[k, mp[k]] for k in range(len(mp)) if mp.count(mp[k]) == 1])
            s = [w for w in set(mp) if mp.count(w) > 1]
            if s:
                pg = [k for k in range(len(mp)) if mp[k] == s[0]]
                cells.append(f"own {own:.2f} | shared: each {h[pg, s[0]].mean():.2f} any {h[:, s[0]].sum():.2f} near-pooled {n[pg, s[0]].sum():.2f}")
            else:
                cells.append(f"own {own:.2f}")
        print(f"{os.path.basename(f)[:-5]:10s} {meth:11s} succ {fin[:, 1].mean():.3f} || " + " || ".join(cells))
