"""Figures and tables for the communication-trap analysis (her_slk.py outputs). Usage: python make_trap_figures.py <outdir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "../paper/figures"
R = "results"
COL = {"none": "#2a78d6", "naive": "#eb6834", "consistent": "#1baf7a", "canon": "#7a4fc4", "canon_rel": "#7a4fc4", "regen": "#6b6a64", "naive_regen": "#eda100"}
LABEL = {"none": "No relabeling", "naive": "Standard HER", "consistent": "TCHR", "canon": "CHR (ours)", "canon_rel": "CHR (ours)",
         "regen": "Staleness correction (A&D)", "naive_regen": "Standard HER + A&D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})


def load(path):
    f = os.path.join(R, path)
    return json.load(open(f)) if os.path.exists(f) else None


def mse(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def band(ax, x, Y, m, label=True):
    mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(Y.shape[0])
    ax.plot(x, mu, color=COL[m], lw=1.8, label=LABEL[m] if label else None)
    ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)



def matched_k3():
    """Discrete S-L, K=3, seed key 0, separate MLP speaker and listener with the same eps-greedy exploration:
    no relabeling, standard HER and CHR (relabeled samples only; canon_rel)."""
    n, h, c = load("chr_t_sep/sep_K3_s0.json"), load("chr_t_sep/her_K3_s0.json"), load("chr_t_sep/rel_K3_s0.json")
    if not (n and h and c):
        return None
    return dict(methods=dict(none=n["methods"]["none"], naive=h["methods"]["naive"], canon=c["methods"]["canon_rel"]))



def pooled(prefix, m):
    """Matched appendix runs (run_matched_app.sh): pool final and mi over seed keys 0, 1, 2."""
    Fs, MIs = [], []
    for k in range(3):
        d = load(f"matched_app/{prefix}_s{k}.json")
        if d and m in d["methods"]:
            Fs.append(np.array(d["methods"][m]["final"])); MIs.append(np.array(d["methods"][m]["mi"]))
    if not Fs:
        return None, None
    return np.concatenate(Fs), np.concatenate(MIs)


def fig_mechanism():
    res = matched_k3()
    if not res:
        return
    ms = ["none", "naive", "canon"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75), gridspec_kw=dict(wspace=0.45))
    titles = [r"$I(G;M)$: speaker channel", r"$I(K;M)$: replay", r"$I(Z;M)$: listener grounding", "message use"]
    for m in ms:
        if m not in res["methods"]:
            continue
        d = res["methods"][m]
        MI = np.array(d["mi"])                      # [seeds, 20, 2 or 3]
        C = np.array(d["curve"])
        x = np.linspace(0.5, 10, MI.shape[1])
        for j in range(3):
            if j < MI.shape[2]:
                band(axes[j], x, MI[:, :, j], m, label=(j == 0))
        band(axes[3], x, C[:, :, 1] - C[:, :, 3], m, label=False)
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=7.5, color=INK)
        ax.set_xlabel("env steps (M)")
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    axes[0].set_ylabel("bits")
    axes[3].set_ylabel("success gap")
    for j in range(3):
        axes[j].set_ylim(-0.05, np.log2(3) + 0.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.32))
    fig.savefig(os.path.join(OUT, "mechanism.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_dictionary():
    """Replay co-occurrence p(K | M) the listener trains on, at 25% and at the end of training."""
    res = matched_k3()
    if not res or "cooc" not in res["methods"]["naive"]:
        return
    fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.6), gridspec_kw=dict(wspace=0.3))
    k = 0
    for m in ["naive", "canon"]:
        Cc = np.array(res["methods"][m]["cooc"])          # [seeds, 20, 2, K, K]; [:, :, 1] = (K, M) trained
        if Cc.ndim == 4:                                   # old files stored seed-summed matrices: cannot align
            return
        for w, wl in ((4, "25%"), (19, "end")):
            acc = np.zeros(Cc.shape[-2:])
            for s_ in range(Cc.shape[0]):
                G, Mx = Cc[s_, w, 0], Cc[s_, w, 1]          # rows goal, cols message
                order = np.argsort(np.argmax(G, 0))        # each seed's words, ordered by the goal they name
                Ps = Mx[:, order] / np.maximum(Mx[:, order].sum(0, keepdims=True), 1)
                acc += Ps
            P = acc / Cc.shape[0]                          # seed-averaged p(K | M), words aligned to goals
            ax = axes[k]
            ax.imshow(P, vmin=0, vmax=1, cmap="Blues")
            for i in range(P.shape[0]):
                for j in range(P.shape[1]):
                    ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if P[i, j] > 0.55 else INK)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{'Standard' if m == 'naive' else 'CHR'}, {wl}", fontsize=7, color=INK)
            if k == 0:
                ax.set_ylabel("reward goal $K$")
            ax.set_xlabel("message $M$")
            k += 1
    fig.savefig(os.path.join(OUT, "dictionary.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_ratio_fine():
    rs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.6), gridspec_kw=dict(wspace=0.55))
    base = load("matched_app/rules_s0.json")         # matched agents, seed key 0, 8 seeds
    for m in ["naive", "consistent", "canon_rel"]:
        xs, s_, u_ = [], [], []
        for r in rs:
            d = load(f"matched_trap/ratio_{r}.json")
            if not d:
                continue
            F = np.array(d["methods"][m]["final"])
            xs.append(r); s_.append(mse(F[:, 1])); u_.append(mse(F[:, 1] - F[:, 3]))
        if base:                                       # rho = 0 is no relabeling
            F = np.array(base["methods"]["none"]["final"])
            xs = [0.0] + xs; s_ = [mse(F[:, 1])] + s_; u_ = [mse(F[:, 1] - F[:, 3])] + u_
        if not xs:
            continue
        for ax, v in zip(axes, (s_, u_)):
            mu, se = map(np.array, zip(*v))
            ax.errorbar(xs, mu, yerr=se, color=COL[m], lw=1.6, marker="o", ms=3, capsize=1.5, label=LABEL[m])
    axes[0].set_ylabel("success"); axes[1].set_ylabel("message use")
    for ax in axes:
        ax.set_xlabel(r"relabel ratio $\rho$"); ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.36))
    fig.savefig(os.path.join(OUT, "ratio_fine.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_phase():
    qs, rs = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.2, 0.4, 0.6, 0.8]
    have = False
    grids = {}
    for m in ["naive", "consistent"]:
        G = np.full((len(qs), len(rs)), np.nan)
        for i, q in enumerate(qs):
            d0 = load(f"trap/phase_q{q}_none.json")
            if d0:
                F = np.array(d0["methods"]["none"]["final"]); G[i, 0] = (F[:, 1] - F[:, 3]).mean(); have = True
            for j, r in enumerate(rs[1:], 1):
                d = load(f"trap/phase_q{q}_r{r}.json")
                if d:
                    F = np.array(d["methods"][m]["final"]); G[i, j] = (F[:, 1] - F[:, 3]).mean()
        grids[m] = G
    if not have:
        return
    vmax = np.nanmax([np.nanmax(g) for g in grids.values()])
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), gridspec_kw=dict(wspace=0.15))
    for ax, m in zip(axes, ["naive", "consistent"]):
        G = grids[m]
        ax.imshow(G, origin="lower", cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(qs)):
            for j in range(len(rs)):
                if not np.isnan(G[i, j]):
                    ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if G[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"{r:g}" for r in rs])
        ax.set_yticks(range(len(qs))); ax.set_yticklabels([f"{q:g}" for q in qs] if m == "naive" else [])
        ax.set_xlabel(r"relabel ratio $\rho$")
        ax.set_title("Standard HER" if m == "naive" else "TCHR", fontsize=7.5, color=INK)
    axes[0].set_ylabel("speaker accuracy $q$")
    fig.savefig(os.path.join(OUT, "phase.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_switch():
    runs = [("switch_none_to_none.json", "none", "none → none"),
            ("switch_none_to_naive.json", "naive", "none → standard HER"),
            ("switch_none_to_consistent.json", "consistent", "none → TCHR")]
    load_ = lambda f: load("matched_trap/" + f)
    recs = [(load_("switch_naive_to_consistent.json"), "naive_regen", "standard → TCHR"),
            (load_("switch_naive_to_canon_rel.json"), "canon", "standard → CHR")]
    if not any(load_(f) for f, _, _ in runs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), gridspec_kw=dict(wspace=0.5))
    for f, m, lab in runs:
        d = load_(f)
        if not d:
            continue
        C = np.array(d["methods"]["none"]["curve"])
        x = np.linspace(1, 20, C.shape[1])
        for ax, Y in zip(axes, (C[:, :, 1], C[:, :, 1] - C[:, :, 3])):
            mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(Y.shape[0])
            ax.plot(x, mu, color=COL[m], lw=1.6, label=lab); ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)
    for rec, ck, lab in recs:
        if not rec:
            continue
        C = np.array(rec["methods"]["naive"]["curve"])
        x = np.linspace(1, 20, C.shape[1])
        for ax, Y in zip(axes, (C[:, :, 1], C[:, :, 1] - C[:, :, 3])):
            mu = Y.mean(0)
            ax.plot(x, mu, color=COL[ck], lw=1.6, ls="--", label=lab)
    for ax, yl in zip(axes, ("success", "message use")):
        ax.axvline(10, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel("env steps (M)"); ax.set_ylabel(yl); ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.38))
    fig.savefig(os.path.join(OUT, "switch.pdf"), bbox_inches="tight")
    plt.close(fig)


def lockin_ratio(q, r, m, K=3):
    """Gap ratio Delta_n/Delta_j above which ignoring the message is self-confirming (Proposition 2).
    Weights of the nearest landmark n and the named goal j in p_train(. | m_j, o) under a speaker that is right w.p. q."""
    wj = (1 - r) * (q + (1 - q) / K) / K
    wn = (r / K if m == "naive" else r * (1 - q) / K) + (1 - r) * (1 - q) / K ** 2
    return wj / wn if wn > 0 else np.inf


def fig_theory():
    """Parameter-free test of Prop. 2: predicted fraction of (state, word) pairs in which listening is not
    self-confirming (from step distances measured in MPE physics, prop2_geometry.py) against final message use."""
    g = load("prop2_geometry.json")
    if not g:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.45))
    gaps = np.array(g["gaps"])
    axes[0].hist(gaps, bins=np.arange(-0.5, 26.5, 1), color=MUTED, alpha=0.6)
    axes[0].set_xlabel("$d_j-d_n$ (steps)"); axes[0].set_ylabel("count"); axes[0].set_yticks([])
    ax = axes[1]
    for m, mk in (("naive", "o"), ("consistent", "s")):
        for c in g["cells"]:
            if c["rule"] != m or c["msg_use"] is None:
                continue
            ax.scatter(c["not_locked"], c["msg_use"], marker=mk, s=8 + 22 * c["q"], color=COL[m], alpha=0.3 + 0.7 * c["q"], lw=0)
        ax.scatter([], [], marker=mk, color=COL[m], s=18, label=LABEL[m])
    ax.axvline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("predicted fraction not locked in"); ax.set_ylabel("message use")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.savefig(os.path.join(OUT, "theory.pdf"), bbox_inches="tight")
    plt.close(fig)


def scaling_sources():
    """Matched scaling runs (8 seeds): MLP speaker and listener (separate nets), MLP listener with a perfect fixed speaker,
    attention listener with a perfect fixed speaker."""
    learned = lambda k: load("matched_app/rules_s0.json") if k == 3 else load(f"matched_trap/learned_mlp_K{k}.json")
    return [("MLP listener,\nlearned MLP speaker", learned),
            ("MLP listener,\nperfect speaker", lambda k: load(f"matched_trap/perfect_mlp_K{k}.json")),
            ("attention listener,\nperfect speaker", lambda k: load(f"matched_trap/perfect_attn_K{k}.json"))]


def fig_scaling():
    """Success and message use against K for three learners."""
    ks = [3, 5, 8, 12]
    panels = scaling_sources()
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.0), sharex=True, gridspec_kw=dict(wspace=0.35, hspace=0.15))
    kk = np.linspace(3, 12, 50)
    for j, (title, get) in enumerate(panels):
        for m in ["none", "naive", "consistent", "canon_rel"]:
            xs, s_, u_ = [], [], []
            for k in ks:
                d = get(k)
                if not d or m not in d["methods"]:
                    continue
                F = np.array(d["methods"][m]["final"])
                xs.append(k); s_.append(mse(F[:, 1])); u_.append(mse(F[:, 1] - F[:, 3]))
            if not xs:
                continue
            for ax, v in zip(axes[:, j], (s_, u_)):
                mu, se = map(np.array, zip(*v))
                ax.errorbar(xs, mu, yerr=se, color=COL[m], lw=1.6, marker="o", ms=3, capsize=1.5,
                            label=LABEL[m] if j == 0 else None)
        axes[0, j].plot(kk, 1 / kk, color=MUTED, lw=0.8, ls="--", label="$1/K$" if j == 0 else None)
        axes[0, j].set_title(title, fontsize=7.5)
        axes[0, j].set_ylim(-0.02, 1.0); axes[1, j].set_ylim(-0.05, 0.8)
        axes[1, j].set_xlabel("number of goals $K$"); axes[1, j].set_xticks(ks)
        for ax in axes[:, j]:
            ax.yaxis.grid(True, color=GRID, lw=0.5)
    axes[0, 0].set_ylabel("success"); axes[1, 0].set_ylabel("message use")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(os.path.join(OUT, "scaling.pdf"), bbox_inches="tight")
    plt.close(fig)


def intervention_table():
    """Counterfactual message (j != g, whole episode) and mid-episode swap (from T/2): fraction ending at j / at g.
    Matched runs (matched_k3): separate MLP speaker and listener, three goals, seed key 0."""
    rows = []
    SHORT = {"none": "None", "naive": "Standard", "canon": "CHR"}
    d = matched_k3()
    if not d:
        return
    for i, m in enumerate(["none", "naive", "canon"]):
        c = np.array(d["methods"][m]["final"]).mean(0)
        rows.append(f"{'MLP, $K{=}3$' if i == 0 else ''} & {SHORT[m]} & ${c[1]:.2f}$ & ${c[5]:.2f}$ / ${c[6]:.2f}$ & "
                    f"${c[7]:.2f}$ / ${c[8]:.2f}$ \\\\")
    open(os.path.join(OUT, "intervention_table.tex"), "w").write("\n".join(rows) + "\n")


def tables():
    out = []
    SHORT = {"none": "None", "regen": "A\\&D refresh", "naive": "Standard", "naive_regen": "Standard + A\\&D",
             "consistent": "TCHR", "canon_rel": "CHR"}
    for pre, rw, col in (("rules", "sparse", 1), ("dense", "dense", 0)):
        for m in ["none", "regen", "naive", "naive_regen", "consistent", "canon_rel"]:
            F, MI = pooled(pre, m)
            if F is None:
                continue
            mu, se = mse(F[:, col]); u = (F[:, col] - F[:, col + 2]).mean()
            fmt = (lambda x: f"{x:.3f}") if col == 1 else (lambda x: f"{x:.1f}")
            first = m == "none"
            out.append(f"{rw if first else ''} & {SHORT[m]} & ${fmt(mu)} \\pm {fmt(se)}$ & ${fmt(u)}$ & "
                       f"${MI[:, -1, 1].mean():.2f}$ \\\\")
        out.append("\\midrule")
    if out:
        open(os.path.join(OUT, "staleness_table.tex"), "w").write("\n".join(out[:-1]) + "\n")
    names = ["MLP, learned", "MLP, perfect", "Attn., perfect"]
    rows = []
    for nm, (_, get) in zip(names, scaling_sources()):
        block = []
        for k in [3, 5, 8, 12]:
            d = get(k)
            if not d:
                continue
            cs = []
            for m in ["none", "naive", "consistent", "canon_rel"]:
                mu, se = mse(np.array(d["methods"][m]["final"])[:, 1])
                cs.append(f"${mu:.3f} \\pm {se:.3f}$")
            block.append(f"{nm if not block else ''} & {k} & " + " & ".join(cs) + f" & ${1 / k:.3f}$ \\\\")
        if block:
            rows += block + ["\\midrule"]
    if rows:
        open(os.path.join(OUT, "scaling_table.tex"), "w").write("\n".join(rows[:-1]) + "\n")


def attn_macros():
    """LaTeX macros for the attention-listener scaling and intervention numbers, e.g. \\AttnLTwelveCons (success),
    \\MUAttnLTwelveCons (message use), \\IKMAttnPTwelveNaive (I(K;M) bits), \\CFAttnLTwelveCons (counterfactual follow)."""
    W = {3: "Three", 5: "Five", 8: "Eight", 12: "Twelve"}
    M = {"none": "None", "naive": "Naive", "consistent": "Cons", "canon_rel": "CHR"}
    out = []
    for tag, pat in (("P", "matched_trap/perfect_attn_K{}.json"),):
        for k, w in W.items():
            d = load(pat.format(k))
            if not d:
                continue
            for m, mm in M.items():
                F = np.array(d["methods"][m]["final"]); MI = np.array(d["methods"][m]["mi"]); C = np.array(d["methods"][m]["curve"])
                mu, se = mse(F[:, 1])
                name = f"Attn{tag}{w}{mm}"
                out += [f"\\newcommand{{\\{name}}}{{{mu:.3f}}}", f"\\newcommand{{\\SE{name}}}{{{se:.3f}}}",
                        f"\\newcommand{{\\MU{name}}}{{{(F[:, 1] - F[:, 3]).mean():.3f}}}",
                        f"\\newcommand{{\\IKM{name}}}{{{MI[:, -1, 1].mean():.2f}}}",
                        f"\\newcommand{{\\IGM{name}}}{{{MI[:, -1, 0].mean():.2f}}}",
                        f"\\newcommand{{\\AUC{name}}}{{{C[..., 1].mean():.3f}}}"]
                if F.shape[1] >= 9:
                    out += [f"\\newcommand{{\\CF{name}}}{{{F[:, 5].mean():.3f}}}",
                            f"\\newcommand{{\\SW{name}}}{{{F[:, 7].mean():.3f}}}"]
    if out:
        open(os.path.join(OUT, "attn_numbers.tex"), "w").write("\n".join(out) + "\n")


def main_compact():
    """Main table without the seeds column (the full version, from make_figures.py, stays in the appendix)."""
    f = os.path.join(OUT, "main_table.tex")
    if not os.path.exists(f):
        return
    rows = []
    for line in open(f).read().strip().split("\n"):
        cells = line.rstrip("\\ ").split(" & ")
        cells[0] = (cells[0].replace("Continuous S--L", "Cont.\\ S--L").replace(", original reward", ", dense")
                    .replace(", original", ", dense"))
        rows.append(" & ".join(cells[:4]) + " \\\\")
    open(os.path.join(OUT, "main_table_compact.tex"), "w").write("\n".join(rows) + "\n")


def controls_table():
    """Relabeling rules and controls on discrete S-L, K=3, sparse, matched agents: success, message use, I(K;M)."""
    rows = []
    spec = [("rules", "none", "None"), ("rules", "regen", "A\\&D refresh"), ("rules", "naive", "Standard"),
            ("rules", "naive_regen", "Standard + A\\&D"), ("pl0.01", "naive", "Standard + PL"),
            ("rules", "consistent", "TCHR"), ("pl0.01", "consistent", "TCHR + PL"), ("rules", "canon_rel", "CHR")]
    for pre, m, name in spec:
        F, MI = pooled(pre, m)
        if F is None:
            continue
        mu, se = mse(F[:, 1])
        rows.append(f"{name} & ${mu:.3f} \\pm {se:.3f}$ & ${(F[:, 1] - F[:, 3]).mean():.3f}$ & ${MI[:, -1, 1].mean():.2f}$ \\\\")
    if rows:
        open(os.path.join(OUT, "controls_table.tex"), "w").write("\n".join(rows) + "\n")


def baselines_table():
    """Appendix: masking variants, importance weighting and positive listening, matched agents (success, message use,
    counterfactual follow / stay)."""
    items = [("rules", "none", "None"), ("rules", "naive", "Standard"), ("rules", "consistent", "TCHR"),
             ("rules", "mask", "Mask (zeros)"), ("rules", "masknull", "Mask (null token)"),
             ("rules", "maskdiff", "Mask if $z\\neq g$"), ("rules", "reweight", "Importance weighting"),
             ("pl0.1", "naive", "Standard + PL 0.1"), ("pl0.1", "consistent", "TCHR + PL 0.1"),
             ("pl0.01", "naive", "Standard + PL 0.01"), ("pl0.01", "consistent", "TCHR + PL 0.01"),
             ("rules", "canon_rel", "CHR")]
    rows, first = [], True
    for pre, m, name in items:
        F, _ = pooled(pre, m)
        if F is None:
            continue
        mu, se = mse(F[:, 1])
        cf = f"${F[:, 5].mean():.2f}$ / ${F[:, 6].mean():.2f}$" if F.shape[1] >= 9 else "--"
        rows.append(f"{'MLP, $K{=}3$' if first else ''} & {name} & ${mu:.3f} \\pm {se:.3f}$ & ${(F[:, 1] - F[:, 3]).mean():.3f}$ & {cf} \\\\")
        first = False
    if rows:
        open(os.path.join(OUT, "baselines_table.tex"), "w").write("\n".join(rows) + "\n")


os.makedirs(OUT, exist_ok=True)
for fn in (fig_mechanism, fig_dictionary, fig_ratio_fine, fig_phase, fig_switch, fig_scaling, tables, intervention_table, fig_theory, attn_macros, main_compact, controls_table, baselines_table):
    fn()
print("trap figures:", sorted(f for f in os.listdir(OUT) if f.split(".")[0] in
      ("mechanism", "dictionary", "ratio_fine", "phase", "switch", "scaling", "staleness_table", "scaling_table", "intervention_table", "theory", "attn_numbers", "main_table_compact", "controls_table", "baselines_table")))
