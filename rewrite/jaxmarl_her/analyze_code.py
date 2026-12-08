"""Does the speaker's code do what it should? Per run and rule, from the final speaker values Q_s(k,m) and the
listener's measured response R(k,m) = P(listener ends at k | it hears word m all episode), 32 seeds each.

  works      fraction of goals k whose word c(k) sends the listener to k more than to any other landmark
  regret     mean over goals of max_m R(k,m) - R(k,c(k)): reach rate lost by not sending the best existing word
  oracle     mean_k R(k,c*(k)) with c* the best word per goal from R itself (what the listener would allow), vs
  achieved   mean_k R(k,c(k))
  corr       correlation between the speaker's centred values (lift) and the listener's centred response
  churn      fraction of the last 10 evaluation windows whose logged code (most sent word per goal) differs from the previous
"""
import json, sys
import numpy as np


def centre(x):
    return x - x.mean(-2, keepdims=True) - x.mean(-1, keepdims=True) + x.mean((-2, -1), keepdims=True)


def analyse(path):
    d = json.load(open(path))
    rule = d["args"].get("code", "argmax")
    for meth, m in d["methods"].items():
        q, r = np.array(m["qtable"]), np.array(m["response"])           # S x goal x word
        qq = q - q.mean(1, keepdims=True) if rule in ("lift", "assign") else q
        c = qq.argmax(-1)                                                # S x goal (assign differs; approximated)
        S, K = c.shape
        rc = np.take_along_axis(r, c[..., None], -1)[..., 0]             # S x goal: R(k, c(k))
        dest = r.argmax(1)                                               # S x word: where each word sends the listener
        works = (np.take_along_axis(dest, c, -1) == np.arange(K)).mean()
        regret = (r.max(-1) - rc).mean()
        corr = np.nanmean([np.corrcoef(centre(q[i]).ravel(), centre(r[i]).ravel())[0, 1] for i in range(S)])
        cooc = np.array(m["cooc"])[:, :, 0]                              # S x window x goal x word (logged)
        codes = cooc.argmax(-1)[:, -11:]
        churn = (codes[:, 1:] != codes[:, :-1]).any(-1).mean()
        distinct = np.mean([len(set(ci)) for ci in c])
        print(f"{path.split('/')[-1]:28s} {meth:11s} distinct {distinct:.1f} works {works:.2f} achieved {rc.mean():.3f} "
              f"oracle {r.max(-1).mean():.3f} regret {regret:.3f} corr {corr:+.2f} churn {churn:.2f}")


for p in sys.argv[1:]:
    analyse(p)
