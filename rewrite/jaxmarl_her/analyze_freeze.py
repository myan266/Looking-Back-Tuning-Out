"""K = 2 freeze test (results/k2/freeze_*.json vs fixed references). Code per window = most sent word per goal in that
window's logged sends (after the freeze this is the frozen code). Per window: signalling seeds (injective code, listener
reaches each goal > 0.5 under its word), one-dead-word seeds, deaf seeds (both words act alike)."""
import json, sys
import numpy as np

for f in sys.argv[1:]:
    for meth, m in json.load(open(f))["methods"].items():
        if meth not in ("canon", "consistent"): continue
        H = np.array(m["probe_hit"]); fin = np.array(m["final"])
        c = np.array(m["cooc"]); c = c[:, :, 0] if c.ndim == 5 else c
        S, W = c.shape[:2]; K = c.shape[-1]
        row = []
        for w in (10, 20, 25, 30, 40, W - 1):
            code = c[:, w].argmax(-1); h = H[:, w + 1]           # probe index 0 is before learning
            own = np.array([[h[s, k, code[s, k]] for k in range(K)] for s in range(S)])
            inj = np.array([len(set(x)) == K for x in code])
            sig = inj & (own > 0.5).all(-1)
            deaf = ~sig & (np.abs(h[:, :, 0] - h[:, :, 1]).max(-1) < 0.2)
            row.append(f"w{w + 1}: {sig.sum():2d}/{(~sig & ~deaf).sum():2d}/{deaf.sum():2d}")
        print(f"{f.split('/')[-1]:20s}{meth:11s}succ {fin[:, 1].mean():.3f} | signalling/dead/deaf  " + "  ".join(row))
