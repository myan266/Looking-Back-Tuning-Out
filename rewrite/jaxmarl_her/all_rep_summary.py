"""Pool the all-message replay replicates (run_all_rep.sh): 3 runs x 32 seeds per setting.

For every setting and rule: final success (mean +- s.e. over the pooled seeds, and the range of the three run means),
success averaged over training (AUC), message use (success minus success with shuffled messages), and in how many runs
each all-message rule beats CHR and no relabeling. Writes results/all_rep/summary.json.
"""
import json, os
import numpy as np

O = "results/all_rep"
SL = ["attn_K8", "mlp_K3", "attn_q0.5_K3", "attn_overlap_K3", "mlp_softmax_K3"]
ALL = ["post_all", "post_all_log"]


def stats(runs):
    pooled = np.concatenate(runs)
    means = [r.mean() for r in runs]
    return dict(mean=float(pooled.mean()), se=float(pooled.std() / np.sqrt(len(pooled))),
                runs=[float(m) for m in means], n=int(len(pooled)))


def load(setting):
    out = {}
    for s in range(3):
        f = f"{O}/{setting}_s{s}.json"
        if not os.path.exists(f):
            continue
        for m, d in json.load(open(f))["methods"].items():
            fin, cur = np.array(d["final"]), np.array(d["curve"])
            if setting == "door":
                row = dict(success=fin[:, 0], auc=cur[..., 0].mean(1), use=fin[:, 0] - fin[:, 3])
            else:
                row = dict(success=fin[:, 1], auc=cur[..., 1].mean(1), use=fin[:, 1] - fin[:, 3])
            for k, v in row.items():
                out.setdefault(m, {}).setdefault(k, []).append(v)
    return out


summary = {}
for setting in SL + ["door"]:
    data = load(setting)
    if not data:
        continue
    summary[setting] = {m: {k: stats(v) for k, v in d.items()} for m, d in data.items()}
    print(f"== {setting} ({len(next(iter(data.values()))['success'])} runs)")
    for m, d in summary[setting].items():
        s, a, u = d["success"], d["auc"], d["use"]
        print(f"  {m:13s} success {s['mean']:.3f} ± {s['se']:.3f} (runs {', '.join(f'{x:.3f}' for x in s['runs'])}) "
              f"| AUC {a['mean']:.3f} | msg use {u['mean']:.3f}")
    for m in ALL + ["post"]:
        if m not in data:
            continue
        for ref in ["canon", "none", "consistent"]:
            if ref in data:
                wins = sum(x.mean() > y.mean() for x, y in zip(data[m]["success"], data[ref]["success"]))
                print(f"    {m} > {ref} in {wins}/{len(data[m]['success'])} runs")
json.dump(summary, open(f"{O}/summary.json", "w"), indent=1)
