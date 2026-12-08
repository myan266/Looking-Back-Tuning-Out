"""All-task comparison (sparse reward, rho=0.8): none, standard, TCHR, CHR, AMR (all-message replay) pooled over three independent runs of 32 seeds.
Writes ../paper/figures/tasks_table.tex and results/canon_rep/tasks_summary.json."""
import json
import numpy as np

R = "results/"
AMR = {lab: [R + f"all_rep/{n}_s{s}.json" for s in range(3)]
       for lab, n in (("Discrete \\SL{}", "mlp_K3"), ("Continuous \\SL{}", "cont_sl"), ("Reference", "ref"),
                      ("Hold the door", "door"))}
T = {  # label: (files for none/naive/consistent, files for canon, success column)
    "Discrete \\SL{}": ([R + "K3_sparse_mech.json", R + "rep/mlp_K3_s1.json", R + "rep/mlp_K3_s2.json"],
                        [R + f"canon_rep/mlp_K3_s{s}.json" for s in range(3)], 1),
    "Continuous \\SL{}": ([R + f"canon_rep/cont_sl_s{s}.json" for s in range(3)],
                          [R + f"canon_rep/cont_sl_s{s}.json" for s in range(3)], 1),
    "Reference": ([R + "S_ref_sparse_r0.8.json", R + "canon_rep/ref_s1.json", R + "canon_rep/ref_s2.json"],
                  [R + "canon_rep/ref_canon_s0.json", R + "canon_rep/ref_s1.json", R + "canon_rep/ref_s2.json"], 1),
    "Hold the door": ([R + "S_door_sparse.json", R + "rep/door_s1.json", R + "rep/door_s2.json"],
                      [R + f"canon_rep/door_canon_s{s}.json" for s in range(3)], 0),
}
out, rows = {}, []
for lab, (base, canon, col) in T.items():
    out[lab] = {}
    for m, fs in (("none", base), ("naive", base), ("consistent", base), ("canon", canon), ("post_all", AMR[lab])):
        rs = []
        for f in fs:
            d = json.load(open(f))
            assert d["args"].get("reward", "sparse") == "sparse", f
            rs.append(np.array(d["methods"][m]["final"])[:, col])
        p = np.concatenate(rs)
        out[lab][m] = dict(pooled=float(p.mean()), se=float(p.std(ddof=1) / np.sqrt(len(p))), runs=[float(x.mean()) for x in rs])
    best = max((k for k in out[lab] if k != "canon"), key=lambda k: out[lab][k]["pooled"])
    top = {k for k, v in out[lab].items() if k != "canon"   # bold: within two standard errors of the best
           if out[lab][best]["pooled"] - v["pooled"] <= 2 * max(v["se"], out[lab][best]["se"])}
    rows.append(lab + " & " + " & ".join((r"$\mathbf{%.3f}$" if k in top else "$%.3f$") % out[lab][k]["pooled"]
                                         + r"\,{\tiny$\pm$%.3f}" % out[lab][k]["se"]
                                         for k in ("none", "naive", "consistent", "post_all")) + r"\\")
    print(lab, {k: (round(v["pooled"], 3), [round(x, 3) for x in v["runs"]]) for k, v in out[lab].items()})
json.dump(out, open(R + "canon_rep/tasks_summary.json", "w"), indent=1)
open("../paper/figures/tasks_table.tex", "w").write("\n".join(rows) + "\n")
