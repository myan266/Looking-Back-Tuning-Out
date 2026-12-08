"""Speaker-side factorial (results/diag/K3_{net}_ps0[_{rel}_{mask}].json), per cell and listener rule:
  succ, use      final greedy success and message use (success minus success with shuffled messages)
  coded          seeds whose speaker code moves the listener: true gap > 0.1 at the end (of 32)
  gap            final true gap: P(listener reaches g | speaker's word for g) - mean over the other words
  dist           distinct words in the speaker's greedy code at the end
  goal sd        how much Q_s varies with the goal at windows 10 / 30 / 50 (0 = goal input unused)
  shared err     share of the speaker's window-to-window value change that is the same for every goal
                 (word main effect of dQ vs goal x word interaction), mean over windows 5-50; higher = ties break
                 the same way for all goals
"""
import json, os
import numpy as np


def ws(x):
    main = x.mean(-2, keepdims=True) - x.mean((-2, -1), keepdims=True)
    inter = x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean((-2, -1), keepdims=True)
    vm, vi = (main ** 2).mean((-2, -1)), (inter ** 2).mean((-2, -1))
    return vm / np.maximum(vm + vi, 1e-12)


print(f"{'net':9s}{'spk hindsight':14s}{'mask':9s}{'rule':6s} succ   use  coded  gap   dist | goal sd w10/30/50     | shared err")
for net in ["shared", "separate"]:
    for rel in ["all", "own"]:
        for mask in ["none", "reached"]:
            f = f"results/diag/K3_{net}_ps0.json" if (rel, mask) == ("all", "none") else f"results/diag/K3_{net}_ps0_{rel}_{mask}.json"
            if not os.path.exists(f):
                continue
            d = json.load(open(f))["methods"]
            for meth in ["naive", "canon"]:
                m = d[meth]
                fin = np.array(m["final"]); q = np.array(m["probe_q"]); hit = np.array(m["probe_hit"])
                sc = q.argmax(-1); oh = np.eye(3)[sc]
                tg = ((hit * oh).sum(-1) - (hit * (1 - oh)).sum(-1) / 2).mean(-1)
                dist = np.mean([len(set(x)) for x in sc[:, -1]])
                gsd = q.std(-2).mean(-1).mean(0)
                dq = np.diff(q, axis=1)[:, 5:]
                se = np.nanmean(np.where(np.abs(dq).sum((-2, -1)) > 1e-9, ws(dq), np.nan))
                print(f"{net:9s}{rel:14s}{mask:9s}{'std' if meth == 'naive' else 'CHR':6s}{fin[:, 1].mean():.3f} "
                      f"{(fin[:, 1] - fin[:, 3]).mean():.3f}  {(tg[:, -1] > 0.1).sum():2d}  {tg[:, -1].mean():.3f}  {dist:.1f} | "
                      f"{gsd[10]:.3f} {gsd[30]:.3f} {gsd[50]:.3f}  | {se:.2f}")
