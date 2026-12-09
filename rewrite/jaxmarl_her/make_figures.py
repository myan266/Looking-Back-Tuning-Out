"""Paper figures and LaTeX table rows from results/*.json. Usage: python make_figures.py <outdir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "../paper/figures"
os.makedirs(OUT, exist_ok=True)
R = "results"
M = ["none", "naive", "consistent"]
LABEL = {"none": "No relabeling", "naive": "Standard HER", "consistent": "TCHR"}
COL = {"none": "#2a78d6", "naive": "#eb6834", "consistent": "#1baf7a"}   # validated categorical slots 1-3
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.unicode_minus": True})


def load(name):
    for n in (name, name.replace("S_", "")):
        f = os.path.join(R, n)
        if os.path.exists(f):
            return json.load(open(f))
    return None


def finals(res, col):
    out = {}
    for m in M:
        d = res["methods"][m]
        F = np.array(d["final"])
        out[m] = F[:, col]
    return out


def msguse(res, col, shuf):
    return {m: np.array(res["methods"][m]["final"])[:, col] - np.array(res["methods"][m]["final"])[:, shuf] for m in M}


def mse(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


# (file, column index of metric, shuffled column, label, higher-is-better)
PANELS = [
    ("S_sl_sparse_r0.8.json", 1, 3, "S–L, sparse", "success"),
    ("S_cont_sparse.json", 1, 3, "Continuous S–L, sparse", "success"),
    ("S_ref_sparse_r0.8.json", 1, 3, "Reference, sparse", "both succeed"),
    ("S_door_sparse.json", 0, 3, "Hold the door", "joint-act success"),
    ("S_sl_dense_r0.8.json", 0, 2, "S–L, original reward", "return"),
    ("S_cont_dense.json", 0, 2, "Continuous S–L, original", "return"),
    ("S_ref_dense_r0.8.json", 0, 2, "Reference, original reward", "return"),
]


def bar_panel(ax, vals, title, fmt, ylabel, dots=False):
    for i, m in enumerate(M):
        mu, se = mse(vals[m])
        if dots:
            ax.errorbar(i, mu, yerr=se, color=COL[m], marker="o", ms=6, capsize=2, lw=1.2)
            ax.text(i + 0.18, mu, fmt.format(mu), ha="left", va="center", fontsize=6.5, color=INK)
        else:
            ax.bar(i, mu, width=0.72, color=COL[m], edgecolor="white", linewidth=2)
            ax.errorbar(i, mu, yerr=se, color=INK, capsize=2, lw=0.8)
            ax.text(i, mu + se, fmt.format(mu), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 2.9 if dots else 2.6)
    ax.set_title(title, fontsize=7.5, color=INK)
    ax.set_ylabel(ylabel)
    if not dots:
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def fig_main():
    avail = [p for p in PANELS if load(p[0])]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), gridspec_kw=dict(hspace=0.45, wspace=0.55))
    axes = axes.ravel()
    rows = []
    for j, (f, c, s_, t, yl) in enumerate(avail):
        res = load(f)
        v = finals(res, c)
        u = msguse(res, c, s_)
        dots = yl == "return"
        bar_panel(axes[j], v, t, "{:.1f}" if dots else "{:.2f}", yl, dots)
        rows.append((t, {m: mse(v[m]) for m in M}, {m: mse(u[m]) for m in M}, len(v["none"])))
    for k in range(len(avail), 8):
        axes[k].axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in M]
    axes[7].legend(handles, [LABEL[m] for m in M], loc="center", frameon=False, fontsize=7.5)
    fig.savefig(os.path.join(OUT, "main_results.pdf"), bbox_inches="tight")
    plt.close(fig)
    return rows


def fig_curves():
    sets = [("S_cont_sparse.json", 1, "Continuous S–L, sparse", "success"),
            ("S_sl_sparse_r0.8.json", 1, "Speaker–listener, sparse", "success"),
            ("S_ref_dense_r0.8.json", 0, "Reference, original reward", "return")]
    sets = [s for s in sets if load(s[0])]
    fig, axes = plt.subplots(1, len(sets), figsize=(7.0, 2.0), gridspec_kw=dict(wspace=0.35))
    for ax, (f, c, t, yl) in zip(np.atleast_1d(axes), sets):
        res = load(f)
        for m in M:
            C = np.array(res["methods"][m]["curve"])[:, :, c]          # [seeds, 20]
            x = np.linspace(0, 10, C.shape[1])
            mu, se = C.mean(0), C.std(0, ddof=1) / np.sqrt(C.shape[0])
            ax.plot(x, mu, color=COL[m], lw=2, label=LABEL[m])
            ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)
            ax.text(x[-1] + 0.15, mu[-1], {"none": "None", "naive": "Standard", "consistent": "TCHR"}[m],
                    color=INK, fontsize=6.5, va="center")
        ax.set_title(t, fontsize=7.5, color=INK)
        ax.set_xlabel("env steps (millions)")
        ax.set_ylabel(yl)
        ax.set_xlim(0, 12)
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    fig.savefig(os.path.join(OUT, "curves.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_ratio():
    sets = [("S_sl_sparse_r{}.json", 1, 3, "Speaker–listener, sparse", "success"),
            ("S_ref_dense_r{}.json", 0, 2, "Reference, original reward", "return")]
    ratios = [0.2, 0.5, 0.8]
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.0), gridspec_kw=dict(wspace=0.55, hspace=0.35), sharex=True)
    for j, (pat, c, sc, t, yl) in enumerate(sets):
        for m in M:
            pts = [(r, *mse(finals(load(pat.format(r)), c)[m]), *mse(msguse(load(pat.format(r)), c, sc)[m]))
                   for r in ratios if load(pat.format(r))]
            if not pts:
                continue
            r_, mu, se, mu2, se2 = map(np.array, zip(*pts))
            axes[0, j].errorbar(r_, mu, yerr=se, color=COL[m], lw=1.6, marker="o", ms=3.5, capsize=1.5, label=LABEL[m])
            axes[1, j].errorbar(r_, mu2, yerr=se2, color=COL[m], lw=1.6, marker="o", ms=3.5, capsize=1.5)
        axes[0, j].set_title(t, fontsize=7.5, color=INK)
        axes[0, j].set_ylabel(yl)
        axes[1, j].set_ylabel("message use")
        axes[1, j].set_xlabel(r"relabel ratio $\rho$")
        axes[1, j].set_xticks(ratios)
        for i in range(2):
            axes[i, j].yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=1, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(os.path.join(OUT, "ratio.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_msguse_curves():
    """Message use over training: performance with the true message minus with a shuffled message."""
    sets = [("S_sl_sparse_r0.8.json", 1, 3, "Speaker–listener, sparse", "success gap"),
            ("S_cont_sparse.json", 1, 3, "Continuous S–L, sparse", "success gap"),
            ("S_ref_dense_r0.8.json", 0, 2, "Reference, original reward", "return gap")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.8), gridspec_kw=dict(wspace=0.35))
    for ax, (f, c, sc, t, yl) in zip(axes, sets):
        res = load(f)
        for m in M:
            C = np.array(res["methods"][m]["curve"])
            U = C[:, :, c] - C[:, :, sc]
            x = np.linspace(0, 10, U.shape[1])
            mu, se = U.mean(0), U.std(0, ddof=1) / np.sqrt(U.shape[0])
            ax.plot(x, mu, color=COL[m], lw=2, label=LABEL[m])
            ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(t, fontsize=7.5, color=INK)
        ax.set_xlabel("env steps (millions)")
        ax.set_ylabel("message use (" + yl + ")")
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.3))
    fig.savefig(os.path.join(OUT, "msguse_curves.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_joint_act():
    res = load("S_door_sparse.json")
    if not res:
        return
    fig, ax = plt.subplots(figsize=(3.2, 1.8))
    for m in M:
        J = np.array(res["methods"][m]["joint_act_train"])[:, :, 1]      # [seeds, 20] true-key joint act
        x = np.linspace(0, 10, J.shape[1])
        mu, se = J.mean(0), J.std(0, ddof=1) / np.sqrt(J.shape[0])
        ax.plot(x, mu, color=COL[m], lw=2, label=LABEL[m])
        ax.fill_between(x, mu - se, mu + se, color=COL[m], alpha=0.18, lw=0)
    ax.set_xlabel("env steps (millions)")
    ax.set_ylabel("training episodes with\njoint act (true key)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(os.path.join(OUT, "joint_act.pdf"), bbox_inches="tight")
    plt.close(fig)


def tex_table(rows):
    lines = []
    for t, v, u, n in rows:
        best = max(M, key=lambda m: v[m][0])
        cells = []
        for m in M:
            mu, se = v[m]
            s = f"${mu:.3f} \\pm {se:.3f}$" if abs(mu) < 2 else f"${mu:.2f} \\pm {se:.2f}$"
            cells.append(f"{{\\boldmath{s}}}" if m == best else s)
        lines.append(f"{t.replace('–', '--')} & " + " & ".join(cells) + f" & {n} \\\\")
    open(os.path.join(OUT, "main_table.tex"), "w").write("\n".join(lines) + "\n")
    lines = []
    for t, v, u, n in rows:
        lines.append(f"{t.replace('–', '--')} & " + " & ".join(f"${u[m][0]:.3f}$" if abs(u[m][0]) < 2 else f"${u[m][0]:.2f}$" for m in M) + " \\\\")
    open(os.path.join(OUT, "msguse_table.tex"), "w").write("\n".join(lines) + "\n")


def ablation_table():
    """Speaker ablation with matched agents (separate MLPs, eps-greedy, K=3, 8 seeds): with and without positive
    signalling (results/matched_app/rules_s0.json, results/matched_trap/abl_nops.json)."""
    specs = [("matched_app/rules_s0.json", 1, 3, "grounded + PS"),
             ("matched_trap/abl_nops.json", 1, 3, "grounded, no PS")]
    lines = []
    for f, c, s, t in specs:
        res = load(f)
        if not res:
            continue
        v, u = finals(res, c), msguse(res, c, s)
        dist = {m: np.array(res["methods"][m]["final"])[:, 4].mean() for m in M}
        lines.append(f"{t} & " + " & ".join(f"${mse(v[m])[0]:.3f}$ (${u[m].mean():.3f}$)" for m in M)
                     + f" & {dist['consistent']:.2f} \\\\")
    open(os.path.join(OUT, "ablation_table.tex"), "w").write("\n".join(lines) + "\n")


KEYS = {"S–L, sparse": "SLsparse", "Continuous S–L, sparse": "CONTsparse", "Reference, sparse": "REFsparse",
        "Hold the door": "DOOR", "S–L, original reward": "SLdense", "Continuous S–L, original": "CONTdense",
        "Reference, original reward": "REFdense"}
MK = {"none": "None", "naive": "Naive", "consistent": "Cons"}


def numbers(rows):
    """LaTeX macros for every number quoted in the text, e.g. \\SLsparseCons, \\MUSLsparseNaive, \\NSLsparse."""
    out = []
    for t, v, u, n in rows:
        k = KEYS[t]
        for m in M:
            mu, se = v[m]
            f = (lambda x: f"{x:.3f}") if abs(mu) < 2 else (lambda x: f"{x:.1f}")
            out.append(f"\\newcommand{{\\{k}{MK[m]}}}{{{f(mu)}}}")
            out.append(f"\\newcommand{{\\SE{k}{MK[m]}}}{{{f(se)}}}")
            out.append(f"\\newcommand{{\\MU{k}{MK[m]}}}{{{u[m][0]:.3f}}}" if abs(u[m][0]) < 2 else
                       f"\\newcommand{{\\MU{k}{MK[m]}}}{{{u[m][0]:.1f}}}")
        out.append(f"\\newcommand{{\\N{k}}}{{{n}}}")
    open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(out) + "\n")


rows = fig_main()
numbers(rows)
tex_table(rows)
fig_curves()
fig_ratio()
fig_msguse_curves()
fig_joint_act()
ablation_table()
print("wrote", sorted(os.listdir(OUT)))
for t, v, u, n in rows:
    print(f"{t:45s} n={n} " + "  ".join(f"{m}:{v[m][0]:.3f}±{v[m][1]:.3f}" for m in M))
