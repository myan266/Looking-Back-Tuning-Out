"""Dead words: mapping problem or coverage collapse? For each seed and each goal k whose word c(k) is dead
(the listener under c(k) reaches k < 0.5), is landmark k reached under ANY word (max_m reach(k|m))?
covered = some word reaches k > 0.5 (mapping problem: the skill exists, the word is not tied to it)
uncovered = no word reaches k > 0.2 (coverage collapse: the listener never goes to k at all)
Fixed speakers use the true code (goal k -> word k), learned speakers the argmax of the speaker's values."""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f)); fixed = d["args"].get("fixed_speaker", -1) > 0
    for meth, m in d["methods"].items():
        if meth not in ("canon", "chr_csr", "csr_canon"): continue
        H = np.array(m["probe_hit"]); Q = np.array(m["probe_q"])
        S, W, K = H.shape[0], H.shape[1], H.shape[2]
        out = []
        for w in (W // 2, W - 1):
            dead = cov = unc = 0; landmarks_reached = []
            for s in range(S):
                c = np.arange(K) if fixed else Q[s, w].argmax(-1)
                h = H[s, w]                                    # landmark x word
                landmarks_reached.append((h.max(1) > 0.5).sum())
                for k in range(K):
                    if h[k, c[k]] < 0.5:
                        dead += 1; best = h[k].max()
                        cov += best > 0.5; unc += best < 0.2
            out.append(f"win {w}: dead goals {dead:3d} covered {cov:3d} uncovered {unc:3d} | landmarks reachable per seed {np.mean(landmarks_reached):.2f}/{K}")
        print(f"{f.split('/')[-1][:-5]:20s}{meth:10s}" + " || ".join(out))
