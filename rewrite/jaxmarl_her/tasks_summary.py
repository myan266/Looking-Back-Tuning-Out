"""All-task comparison (sparse reward, rho=0.8) with matched agents: speaker and listener are separate networks of the
same architecture and exploration. Rules: none, standard HER, TCHR, CHR (relabeled samples only, the speaker's noiseless
message) and all-goal replay as an upper bound, pooled over three independent runs of 32 seeds (seed keys 0, 1, 2).
Writes ../paper/figures/tasks_table.tex and results/matched/tasks_summary.json."""
import json
import os

import numpy as np

R = "results/"
S = range(3)
# label: [(rule, files, method key in the file)], success column
T = {
    "Discrete \\SL{}": ([("none", [R + f"chr_t_sep/sep_K3_s{s}.json" for s in S], "none"),
                         ("naive", [R + f"chr_t_sep/her_K3_s{s}.json" for s in S], "naive"),
                         ("consistent", [R + f"chr_t_sep/sep_K3_s{s}.json" for s in S], "consistent"),
                         ("chr", [R + f"chr_t_sep/rel_K3_s{s}.json" for s in S], "canon_rel"),
                         ("all", [R + f"chr_t_sep/sep_K3_s{s}.json" for s in S], "post_all")], 1),
    "Continuous \\SL{}": ([(r, [R + f"matched/cont_s{s}.json" for s in S], m) for r, m in
                           (("none", "none"), ("naive", "naive"), ("consistent", "consistent"), ("chr", "canon_rel"),
                            ("all", "post_all"))], 1),
    "Reference": ([(r, [R + f"matched/ref_s{s}.json" for s in S], m) for r, m in
                   (("none", "none"), ("naive", "naive"), ("consistent", "consistent"), ("chr", "chr"),
                    ("all", "post_all"))], 1),
    "Hold the door": ([(r, [R + f"matched/door_s{s}.json" for s in S], m) for r, m in
                       (("none", "none"), ("naive", "naive"), ("consistent", "consistent"), ("chr", "chr"),
                        ("all", "post_all"))], 0),
}
MAIN = ("none", "naive", "consistent", "chr")
out, rows = {}, []
for lab, (rules, col) in T.items():
    out[lab] = {}
    for r, fs, m in rules:
        rs = [np.array(json.load(open(f))["methods"][m]["final"]) for f in fs if os.path.exists(f)]
        if not rs:
            continue
        p = np.concatenate([x[:, col] for x in rs])
        use = np.concatenate([x[:, col] - x[:, 3] for x in rs]) if rs[0].shape[1] > 3 else None
        out[lab][r] = dict(pooled=float(p.mean()), se=float(p.std(ddof=1) / np.sqrt(len(p))),
                           runs=[float(x[:, col].mean()) for x in rs], n_runs=len(rs),
                           use=None if use is None else float(use.mean()))
    if not all(k in out[lab] for k in MAIN):
        print(lab, "incomplete:", sorted(out[lab]))
        continue
    best = max(MAIN, key=lambda k: out[lab][k]["pooled"])
    top = {k for k in MAIN if out[lab][best]["pooled"] - out[lab][k]["pooled"]
           <= 2 * max(out[lab][k]["se"], out[lab][best]["se"])}
    cells = [(r"$\mathbf{%.3f}$" if k in top else "$%.3f$") % out[lab][k]["pooled"]
             + r"\,{\tiny$\pm$%.3f}" % out[lab][k]["se"] for k in MAIN]
    allg = out[lab].get("all")
    cells.append(r"\textcolor{black!55}{$%.3f$}" % allg["pooled"] if allg else "--")
    rows.append(lab + " & " + " & ".join(cells) + r"\\")
    print(lab, {k: (round(v["pooled"], 3), [round(x, 3) for x in v["runs"]], v["use"] and round(v["use"], 3))
                for k, v in out[lab].items()})
os.makedirs(R + "matched", exist_ok=True)
json.dump(out, open(R + "matched/tasks_summary.json", "w"), indent=1)
open("../paper/figures/tasks_table.tex", "w").write("\n".join(rows) + "\n")
use_rows = [lab + " & " + " & ".join("$%.3f$" % out[lab][k]["use"] if out[lab].get(k) and out[lab][k]["use"] is not None
                                     else "--" for k in MAIN + ("all",)) + r"\\" for lab in out if out[lab]]
open("../paper/figures/msguse_table.tex", "w").write("\n".join(use_rows) + "\n")

# Replicates (Table tab:replicates): pooled mean +- s.e. with the range of the three run means, and CHR - TCHR per run
rep = []
for lab in out:
    if not all(k in out[lab] for k in MAIN):
        continue
    cell = lambda k: "$%.3f \\pm %.3f$ {\\tiny(%.2f--%.2f)}" % (out[lab][k]["pooled"], out[lab][k]["se"],
                                                                min(out[lab][k]["runs"]), max(out[lab][k]["runs"]))
    gaps = [c - t for c, t in zip(out[lab]["chr"]["runs"], out[lab]["consistent"]["runs"])]
    rep.append(lab + " & " + " & ".join(cell(k) for k in MAIN) + " & $%+.2f$ to $%+.2f$" % (min(gaps), max(gaps)) + r"\\")
open("../paper/figures/rep_table.tex", "w").write("\n".join(rep) + "\n")
