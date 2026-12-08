"""Per-slot replay arrivals (results/diagcov). Per seed, slots are split at the end into learned (greedy listener reaches
the slot under some word > 0.5) and unlearned. Per window, averaged over seeds with both kinds: share of replay samples
that arrive at an unlearned / learned slot, and of those arrivals the share whose episode ends at that slot (the listener
stays) and whose original goal was that slot."""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f))
    for meth, m in d["methods"].items():
        A = np.array(m["arrivals"]); H = np.array(m["probe_hit"])      # S x W x 3 x K ; S x W+1 x K x K
        learned = H[:, -1].max(2) > 0.5                                  # S x K
        use = learned.any(1) & ~learned.all(1)
        print(f"{f.split('/')[-1][:-5]} {meth}: {use.sum()} seeds with learned and unlearned slots")
        for w in (2, 5, 10, 15, 20, 25, 30, 35, 40, 49):
            r = []
            for s in np.where(use)[0]:
                L, U = learned[s], ~learned[s]
                a = A[s, w]
                r.append([a[0, U].mean(), a[0, L].mean(), a[1, U].sum() / max(a[0, U].sum(), 1e-9),
                          a[1, L].sum() / max(a[0, L].sum(), 1e-9), a[2, U].sum() / max(a[0, U].sum(), 1e-9)])
            r = np.array(r).mean(0)
            print(f"  win {w+1:2d}: arrive unlearned {r[0]:.4f} learned {r[1]:.4f} | ends there: unlearned {r[2]:.2f} learned {r[3]:.2f} | unlearned arrivals under own goal {r[4]:.2f}")
