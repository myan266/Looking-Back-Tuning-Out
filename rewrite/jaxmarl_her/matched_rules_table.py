"""Write ../paper/figures/canon_table_full.tex (Table tab:fixes_full) from matched-agent runs: discrete S-L, K=3
(run_matched_app.sh rules, 3 runs x 8 seeds) and continuous S-L (run_matched_tasks.sh / run_remaining8.sh, CHR-log from
results/matched_app/cont_log_s*). Cell: final success (success averaged over training); bold: best in the row."""
import json
import os

import numpy as np

R = "results/"
COLS = ["none", "naive", "consistent", "borrow_gate", "canon_rel", "smodel_rel"]


def pool(files, m, col):
    fin, auc = [], []
    for f in files:
        if not os.path.exists(f):
            continue
        d = json.load(open(f))["methods"]
        if m not in d:
            continue
        fin.append(np.array(d[m]["final"])[:, col])
        auc.append(np.array(d[m]["curve"])[..., col].mean(1))
    return (np.concatenate(fin), np.concatenate(auc)) if fin else None


rows = []
for name, srcs, col in (
        ("MLP, $K{=}3$", {m: [R + f"matched_app/rules_s{s}.json" for s in range(3)] for m in COLS}, 1),
        ("Continuous \\SL{}", dict({m: [R + f"matched/cont_s{s}.json" for s in range(3)] for m in COLS},
                                   smodel_rel=[R + f"matched_app/cont_log_s{s}.json" for s in range(3)]), 1)):
    cells = {m: pool(srcs[m], m, col) for m in COLS}
    best = max((m for m in COLS if cells[m] is not None), key=lambda m: cells[m][0].mean())
    out = []
    for m in COLS:
        if cells[m] is None:
            out.append("--")
            continue
        f, a = cells[m]
        out.append((r"\textbf{%.2f}" if m == best else "%.2f") % f.mean() + " (%.2f)" % a.mean())
    rows.append(name + " & " + " & ".join(out) + r"\\")
    print(name, {m: None if cells[m] is None else round(float(cells[m][0].mean()), 3) for m in COLS})
open("../paper/figures/canon_table_full.tex", "w").write("\n".join(rows) + "\n")
