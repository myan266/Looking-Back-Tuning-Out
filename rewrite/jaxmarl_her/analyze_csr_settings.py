"""CHR vs CHR + CSR across the paper's discrete S-L settings (results/csr_settings/*.json, plus the MLP K = 3 PS run
results/habit/k3_ps_r08.json). Per file and rule:
  succ     final success (32 seeds), with the 95% bootstrap interval of the CHR+CSR minus CHR difference
  auc      success averaged over the evaluation windows (speed)
  use      success minus success with shuffled messages
  equil    seeds where every word in use works (listener reaches its goals > 0.5); fixed speakers use the true code
  dead     seeds with a dead word
"""
import json, os, sys, glob
import numpy as np

files = sys.argv[1:] or (["results/habit/k3_ps_r08.json"] + sorted(glob.glob("results/csr_settings/*.json")))
rng = np.random.default_rng(0)


def stats(m, fixed):
    fin = np.array(m["final"]); cur = np.array(m["curve"])
    H = np.array(m["probe_hit"])[:, -1]; S, K = H.shape[:2]
    c = np.tile(np.arange(K), (S, 1)) if fixed else np.array(m["probe_q"])[:, -1].argmax(-1)
    eq = np.array([all(H[s, [k for k in range(K) if c[s, k] == w], w].sum() > 0.5 for w in set(c[s])) for s in range(S)])
    return fin[:, 1], cur[:, :, 1].mean(1), (fin[:, 1] - fin[:, 3]).mean(), eq.sum(), K


if __name__ == "__main__":
    print(f"{'file':20s}{'rule':9s} succ   auc    use   equil dead | CSR-CHR succ [95% CI]")
    for f in files:
        if not os.path.exists(f): continue
        d = json.load(open(f)); fixed = d["args"].get("fixed_speaker", -1) > 0
        base = None
        for meth, m in d["methods"].items():
            s, auc, use, eq, K = stats(m, fixed)
            tag = "CHR" if meth == "canon" else meth.replace("chr_csr", "CHR+CSR")
            diff = ""
            if meth == "canon": base = s
            elif base is not None:
                b = [rng.choice(s - base, len(s)).mean() for _ in range(2000)]
                diff = f"{(s - base).mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
            print(f"{os.path.basename(f)[:-5]:20s}{tag:9s}{s.mean():.3f}  {auc.mean():.3f}  {use:.3f}  {eq:2d}  {len(s) - eq:2d}  | {diff}")
