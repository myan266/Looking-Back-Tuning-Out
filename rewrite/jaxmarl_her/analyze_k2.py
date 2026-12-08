"""K = 2 / evidence-mask screen. Per file and rule: success, message use, seeds whose final speaker code (argmax of its
values) is injective, seeds that are 'signalling systems' (injective and the listener follows every word: reach of the
word's goal > 0.5 under it), mean reach of each goal under its own word, and success of the signalling seeds."""
import json, os, sys
import numpy as np

for f in sys.argv[1:]:
    for meth, m in json.load(open(f))["methods"].items():
        fin = np.array(m["final"])
        if "probe_q" not in m:
            print(f"{f:32s}{meth:11s}succ {fin[:, 1].mean():.3f} use {(fin[:, 1] - fin[:, 3]).mean():.3f}"); continue
        Q, H = np.array(m["probe_q"])[:, -1], np.array(m["probe_hit"])[:, -1]
        S, K = Q.shape[:2]
        c = Q.argmax(-1)
        inj = np.array([len(set(x)) == K for x in c])
        own = np.array([[H[s, k, c[s, k]] for k in range(K)] for s in range(S)])
        sig = inj & (own > 0.5).all(-1)
        print(f"{os.path.relpath(f, 'results'):28s}{meth:11s}succ {fin[:, 1].mean():.3f} use {(fin[:, 1] - fin[:, 3]).mean():.3f} | "
              f"injective {inj.sum():2d}/{S} signalling {sig.sum():2d}/{S} | own-word reach {own.mean():.2f} | "
              f"succ|signalling {fin[sig, 1].mean() if sig.any() else np.nan:.3f}")
