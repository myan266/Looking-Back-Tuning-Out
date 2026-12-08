"""Write paper/figures/amr_table.tex (Table tab:fixes) from results/all_rep/summary.json (all_rep_summary.py).

Rows: settings; columns: none, TCHR, CHR, AMR, AMR-log. Cell: pooled final success with success averaged over training in
parentheses; the best final success in a row is bold, and so is every rule within two standard errors of it.
Settings whose replication is incomplete are marked with a dagger and the number of runs.
"""
import json

S = json.load(open("results/all_rep/summary.json"))
ROWS = [("attn_K8", "Learned, attention, $K{=}8$"), ("mlp_K3", "Learned, MLP, $K{=}3$"),
        ("attn_q0.5_K3", "Fixed, $q{=}0.5$"), ("attn_overlap_K3", "Fixed, shared word"),
        ("mlp_softmax_K3", "Learned, softmax"), ("door", "Hold the door")]
COLS = ["none", "consistent", "canon", "post_all", "post_all_log"]
lines = []
for key, name in ROWS:
    if key not in S:
        continue
    row = S[key]
    cols = COLS   # hold the door has no AMR-log arm (its door expectation needs the speaker's policy)
    best = max(row[c]["success"]["mean"] for c in cols if c in row)
    se_best = max(row[c]["success"]["se"] for c in cols if c in row and row[c]["success"]["mean"] == best)
    cells = []
    for c in cols:
        if c not in row:
            cells.append("--")
            continue
        m, se, auc = row[c]["success"]["mean"], row[c]["success"]["se"], row[c]["auc"]["mean"]
        txt = f"{m:.3f} ({auc:.2f})"
        if best - m <= 2 * max(se, se_best):
            txt = r"\textbf{" + txt + "}"
        cells.append(txt)
    runs = len(row["none"]["success"]["runs"])
    tag = "" if runs == 3 else rf"$^\dagger$\,{runs}"
    lines.append(f"{name}{tag} & " + " & ".join(cells) + r"\\")
open("../paper/figures/amr_table.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
