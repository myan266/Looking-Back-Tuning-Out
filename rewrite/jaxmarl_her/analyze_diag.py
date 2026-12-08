"""D1-D3 from the per-window paired probe (her_slk.py --probe 1). Window 0 is before any learning.
  D1 sens     fraction of start states whose end landmark changes with the word (listener word-sensitivity; 0 = deaf)
  D3 avail    mean_g max_m P(near g | m) - mean_g mean_m P(near g | m): reach gain a best-word-per-goal code would get
              from the CURRENT listener over a random word
     odist    distinct words in that best code (the code the current listener would allow)
  D2 corr     correlation of the speaker's centred Q_s with the listener's centred response, same window
     agree    fraction of goals whose greedy word equals the best word for the current listener
     sdist    distinct words in the speaker's greedy code
     sgain    gain of the speaker's actual greedy code over a random word (same scale as avail)
"""
import json, sys
import numpy as np


def centre(x):
    return x - x.mean(-2, keepdims=True) - x.mean(-1, keepdims=True) + x.mean((-2, -1), keepdims=True)


def corr(a, b):
    a, b = centre(a).reshape(*a.shape[:-2], -1), centre(b).reshape(*b.shape[:-2], -1)
    num = (a * b).sum(-1)
    den = np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)


def table(path, rows=(0, 1, 2, 3, 5, 10, 20, 50)):
    d = json.load(open(path))
    print(f"== {path.split('/')[-1]}")
    for meth, m in d["methods"].items():
        q, near, sens = (np.array(m[k]) for k in ("probe_q", "probe_near", "probe_sens"))   # S x W x K x K, S x W
        K = q.shape[-1]
        best = near.argmax(-1)                                         # S x W x goal: best word for the current listener
        sc = q.argmax(-1)                                              # speaker's greedy word
        rnd = near.mean(-1).mean(-1)
        avail = near.max(-1).mean(-1) - rnd
        sgain = np.take_along_axis(near, sc[..., None], -1)[..., 0].mean(-1) - rnd
        ndist = lambda c: np.array([[len(set(x)) for x in s] for s in c])
        c = corr(q, near)
        agree = (sc == best).mean(-1)
        print(f"  {meth}")
        print("   win   sens  avail odist |  corr  agree sdist  sgain")
        W = q.shape[1]
        for w in rows:
            if w >= W: continue
            print(f"   {w:3d}  {sens[:, w].mean():.2f}  {avail[:, w].mean():.3f}  {ndist(best)[:, w].mean():.1f}  | "
                  f"{np.nanmean(c[:, w]):+.2f}  {agree[:, w].mean():.2f}  {ndist(sc)[:, w].mean():.1f}  {sgain[:, w].mean():+.3f}")


for p in sys.argv[1:]:
    table(p)
