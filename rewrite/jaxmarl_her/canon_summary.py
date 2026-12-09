"""Pooled comparison of canonical-message replay with none, standard, TCHR and TCHR-log: 3 runs x 32 seeds.
Final success and success averaged over training (AUC); per-run gap of each canonical variant to TCHR.
Writes results/canon_rep/summary.json and ../paper/figures/canon_table.tex."""
import json, os
import numpy as np

R = "results/"
K = lambda f: [R + f.format(s) for s in range(3)]
CFG = {
    "MLP, learned, $K{=}3$": dict(base=[R + "K3_sparse_mech.json", R + "rep/mlp_K3_s1.json", R + "rep/mlp_K3_s2.json"],
                                  log=K("lead/bg_mlp_K3_s{}.json"), canon=K("canon_rep/mlp_K3_s{}.json")),
    "Attn., learned, $K{=}3$": dict(base=[R + "attn/attn_K3.json", R + "rep/attn_K3_s1.json", R + "rep/attn_K3_s2.json"],
                                    log=K("lead/bg_attn_K3_s{}.json"), canon=K("canon_rep/attn_K3_s{}.json")),
    "Attn., learned, $K{=}8$": dict(base=[R + "attn/attn_K8.json", R + "rep/attn_K8_s1.json", R + "rep/attn_K8_s2.json"],
                                    log=K("lead/bg_attn_K8_s{}.json"), canon=K("canon_rep/attn_K8_s{}.json")),
    "Attn., $q{=}0.5$": dict(base=K("canon_rep/attn_q0.5_K3_s{}.json"), log=K("canon_rep/attn_q0.5_K3_s{}.json"),
                             canon=K("canon_rep/attn_q0.5_K3_s{}.json")),
    "Attn., $q{=}0.75$": dict(base=[R + "rep/attn_q0.75_K3_s0.json", R + "lead/base_attn_q0.75_K3_s1.json",
                                    R + "lead/base_attn_q0.75_K3_s2.json"],
                              log=K("lead/bg_attn_q0.75_K3_s{}.json"), canon=K("canon_rep/attn_q0.75_K3_s{}.json")),
    "Attn., $q{=}0.9$": dict(base=K("canon_rep/attn_q0.9_K3_s{}.json"), log=K("canon_rep/attn_q0.9_K3_s{}.json"),
                             canon=K("canon_rep/attn_q0.9_K3_s{}.json")),
    "Continuous \\SL{}": dict(base=K("canon_rep/cont_sl_s{}.json"), log=[], canon=K("canon_rep/cont_sl_s{}.json")),
}
RULES = [("none", "base"), ("naive", "base"), ("consistent", "base"), ("borrow_gate", "log"), ("canon_rel", "canon"),
         ("canon", "canon"), ("canon_rho0", "rho0"), ("smodel", "smodel"), ("smodel_rel", "smodel")]
RHO0 = {"MLP, learned, $K{=}3$": "mlp_K3", "Attn., learned, $K{=}3$": "attn_K3", "Attn., learned, $K{=}8$": "attn_K8",
        "Attn., $q{=}0.5$": "attn_q0.5_K3", "Attn., $q{=}0.75$": "attn_q0.75_K3", "Attn., $q{=}0.9$": "attn_q0.9_K3"}


def runs(files, m):
    if m == "canon_rho0":   # CHR without relabeling, stored under the rule name canon
        m = "canon"
    out = []
    for f in files:
        if os.path.exists(f):
            d = json.load(open(f))["methods"]
            if m in d:
                out.append((np.array(d[m]["final"])[:, 1], float(np.array(d[m]["curve"])[..., 1].mean())))
    return out


summ, rows, rows_full = {}, [], []
for lab, c in CFG.items():
    c = dict(c, rho0=[R + f"canon_rep/rho0_{RHO0[lab]}_s{s}.json" for s in range(3)] if lab in RHO0 else [],
             smodel=[R + f"smodel/{RHO0.get(lab, 'cont_sl')}_s{s}.json" for s in range(3)])   # CHR-log (no speaker access)
    summ[lab] = {}
    for m, src in RULES:
        v = runs(c[src], m)
        if not v:
            continue
        pool = np.concatenate([x for x, _ in v])
        summ[lab][m] = dict(runs=[float(x.mean()) for x, _ in v], auc=[a for _, a in v], pooled=float(pool.mean()),
                            se=float(pool.std(ddof=1) / np.sqrt(len(pool))))
    t = summ[lab]["consistent"]["runs"]
    for m in ("canon_rel", "canon", "smodel"):
        if m in summ[lab] and len(summ[lab][m]["runs"]) == len(t):
            summ[lab][m]["gap_vs_tchr"] = [a - b for a, b in zip(summ[lab][m]["runs"], t)]
    main = ["none", "naive", "consistent", "canon_rho0", "canon", "smodel"]
    best = max([k for k in main if k in summ[lab]], key=lambda k: summ[lab][k]["pooled"])
    FULL = ["none", "naive", "consistent", "borrow_gate", "canon_rel", "smodel_rel"]   # relabeled-only CHR and CHR-log
    bestf = max([k for k in FULL if k in summ[lab]], key=lambda k: summ[lab][k]["pooled"])
    cellf = lambda k: "--" if k not in summ[lab] else ((r"\textbf{%.2f}" if k == bestf else "%.2f") % summ[lab][k]["pooled"]
                                                       + " (%.2f)%s" % (np.mean(summ[lab][k]["auc"]),
                                                                        "$^1$" if len(summ[lab][k]["runs"]) == 1 else ""))
    rows_full.append(lab + " & " + " & ".join(cellf(m) for m in FULL) + r"\\")
    cell = lambda k: "--" if k not in summ[lab] else ((r"\textbf{%.2f}" if k == best else "%.2f") % summ[lab][k]["pooled"]
                                                      + " (%.2f)%s" % (np.mean(summ[lab][k]["auc"]),
                                                                       "$^1$" if len(summ[lab][k]["runs"]) == 1 else ""))
    rows.append(lab + " & " + " & ".join(cell(m) for m in main) + r"\\")
    print(f"{lab:28s}", " | ".join(f"{m} {summ[lab][m]['pooled']:.3f}±{summ[lab][m]['se']:.3f} auc {np.mean(summ[lab][m]['auc']):.3f} n={len(summ[lab][m]['runs'])}"
                                    for m, _ in RULES if m in summ[lab]))
    for m in ("canon_rel", "canon", "smodel"):
        if "gap_vs_tchr" in summ[lab].get(m, {}):
            print(f"{'':28s} {m} - TCHR per run: {np.round(summ[lab][m]['gap_vs_tchr'], 3).tolist()}")
json.dump(summ, open(R + "canon_rep/summary.json", "w"), indent=1)
open("../paper/figures/canon_table.tex", "w").write("\n".join(rows) + "\n")
open("../paper/figures/canon_table_full.tex", "w").write("\n".join(rows_full) + "\n")
