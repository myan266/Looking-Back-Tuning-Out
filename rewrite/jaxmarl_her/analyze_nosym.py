"""Symmetry-free habit fixes (results/nosym) against same-configuration CHR / CHR+CSR runs (seed key 0, 32 seeds).
Columns as analyze_csr_settings.py; diff = rule minus CHR (paired by seed), 95% bootstrap interval."""
import json, os
import numpy as np
from analyze_csr_settings import stats

rng = np.random.default_rng(0)
cells = {
    "fixed_pool04": ["results/habit/fixed_pool04.json"],
    "ps_mlp_K3": ["results/habit/k3_ps_r08.json"],
    "ps_attn_K8": ["results/csr_settings/ps_attn_K8.json"],
    "nops_mlp_K2": ["results/habit/learned_k2.json", "results/habit/chrcsr_k2_r08_s1.json"],
    "nops_mlp_K3": ["results/csr_settings/nops_mlp_K3.json"],
}
names = {"canon": "CHR", "chr_csr": "CHR+CSR", "csr_canon": "CSR-canon", "chr_bal": "CHR-bal", "chr_sens": "CHR-sens"}
print(f"{'cell':14s}{'rule':10s} succ   auc    use   equil dead | minus CHR [95% CI]")
for cell, base in cells.items():
    rows = []
    for f in base + [f"results/nosym/{cell}.json"]:
        if not os.path.exists(f): continue
        d = json.load(open(f)); fixed = d["args"].get("fixed_speaker", -1) > 0
        for meth, m in d["methods"].items():
            if meth in names: rows.append((names[meth], stats(m, fixed)))
    chr_ = dict(rows).get("CHR")
    for n, (s, auc, use, eq, K) in rows:
        diff = ""
        if chr_ is not None and n != "CHR":
            dd = s - chr_[0]; b = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
            diff = f"{dd.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
        print(f"{cell:14s}{n:10s}{s.mean():.3f}  {auc.mean():.3f}  {use:.3f}  {eq:2d}  {len(s) - eq:2d}  | {diff}")
