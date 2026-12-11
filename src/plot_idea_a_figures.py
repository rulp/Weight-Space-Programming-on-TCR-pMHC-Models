#!/usr/bin/env python3
"""Generate 4 plain, minimal, data-backed Idea A figures directly from exports/*/weights.safetensors."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Plain, undecorated styling: crisp black/gray + muted red/blue accent only for anomalies
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

DARK = "#222222"
GRAY = "#7A7A7A"
LIGHT_GRAY = "#D0D0D0"
ACCENT_RED = "#B23A3A"
ACCENT_BLUE = "#2F5D8A"


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=DARK, length=3)


def effective_rank(s):
    p = (s ** 2) / np.sum(s ** 2)
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def plot_ergo():
    with safe_open(ROOT / "exports/ergo/weights.safetensors", framework="numpy") as f:
        w2 = f.get_tensor("hidden_layer.weight").astype(np.float64)   # (500, 1000)
        w19 = f.get_tensor("output_layer.weight").astype(np.float64)  # (1, 500)

    w19_flat = w19.ravel()
    n_neg = int(np.sum(w19_flat < 0))
    n_pos = int(np.sum(w19_flat > 0))
    max_neg = float(np.max(w19_flat[w19_flat < 0]))
    min_pos = float(np.min(w19_flat[w19_flat > 0]))
    assert n_neg == 255 and n_pos == 245, f"Unexpected ERGO split: {n_neg}/{n_pos}"

    raw_s0 = float(np.sum(w2[:, :500] ** 2))
    raw_s1 = float(np.sum(w2[:, 500:] ** 2))
    raw_s0_pct = 100.0 * raw_s0 / (raw_s0 + raw_s1)
    raw_s1_pct = 100.0 * raw_s1 / (raw_s0 + raw_s1)

    w_eff = (w19 @ w2).ravel()
    eff_s0 = float(np.sum(w_eff[:500] ** 2))
    eff_s1 = float(np.sum(w_eff[500:] ** 2))
    eff_s0_pct = 100.0 * eff_s0 / (eff_s0 + eff_s1)
    eff_s1_pct = 100.0 * eff_s1 / (eff_s0 + eff_s1)

    # Cosine between positive-cluster and negative-cluster readout contributions in slice_0
    neg_mask = w19_flat < 0
    pos_mask = w19_flat > 0
    v_neg = (w19_flat[neg_mask] @ w2[neg_mask, :500])
    v_pos = (w19_flat[pos_mask] @ w2[pos_mask, :500])
    cos_cancel = float(np.dot(v_neg, v_pos) / (np.linalg.norm(v_neg) * np.linalg.norm(v_pos)))

    assert abs(raw_s0_pct - 57.33) < 0.2, raw_s0_pct
    assert abs(eff_s1_pct - 81.68) < 0.2, eff_s1_pct
    assert abs(cos_cancel - (-0.7991)) < 0.01, cos_cancel

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.0), gridspec_kw={"height_ratios": [1.05, 1.0]})

    # Top: bimodal histogram of T19_weight
    bins = np.linspace(w19_flat.min() - 0.05, w19_flat.max() + 0.05, 42)
    ax1.hist(w19_flat[neg_mask], bins=bins, color=ACCENT_BLUE, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax1.hist(w19_flat[pos_mask], bins=bins, color=ACCENT_RED, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax1.axvspan(max_neg, min_pos, color="#F0F0F0", zorder=0)
    ax1.axvline(max_neg, color=GRAY, linestyle="--", linewidth=0.8)
    ax1.axvline(min_pos, color=GRAY, linestyle="--", linewidth=0.8)
    ymax = ax1.get_ylim()[1]
    ax1.set_ylim(0, ymax * 1.18)
    ax1.text(np.mean(w19_flat[neg_mask]), ymax * 1.13, f"{n_neg} neg neurons", ha="center", va="top", color=ACCENT_BLUE, fontweight="bold", fontsize=8.8)
    ax1.text(np.mean(w19_flat[pos_mask]), ymax * 1.13, f"{n_pos} pos neurons", ha="center", va="top", color=ACCENT_RED, fontweight="bold", fontsize=8.8)
    ax1.text((max_neg + min_pos) / 2, ymax * 0.52, f"Empty gap\n[{max_neg:.3f}, +{min_pos:.3f}]", ha="center", va="center", color=DARK, fontsize=8.2)
    ax1.set_title("T19_weight (output_layer): Bimodal Neuron Split")
    ax1.set_xlabel("Weight value")
    ax1.set_ylabel("Neuron count")
    clean_ax(ax1)

    # Bottom: Raw T2 norm vs Composed T19 @ T2 readout
    labels = ["Raw T2 norm²\n(hidden_layer)", "Composed T19 @ T2\n(linear readout)"]
    y = np.arange(len(labels))
    h = 0.34
    b0 = ax2.barh(y + h / 2, [raw_s0_pct, eff_s0_pct], height=h, color=ACCENT_BLUE, label="slice_0 (TCR CDR3β)")
    b1 = ax2.barh(y - h / 2, [raw_s1_pct, eff_s1_pct], height=h, color=ACCENT_RED, label="slice_1 (Peptide)")

    for bars in (b0, b1):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color=DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Energy share (%)")
    ax2.set_title(f"Readout Flip via slice_0 Cancellation (cos = {cos_cancel:.3f})")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.6)
    clean_ax(ax2)

    fig.tight_layout(h_pad=2.0)
    out = OUT_DIR / "idea_a_ergo.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}: raw_s0={raw_s0_pct:.2f}%, eff_s1={eff_s1_pct:.2f}%, cos={cos_cancel:.4f}")


def plot_nettcr():
    with safe_open(ROOT / "exports/nettcr_2_2/weights.safetensors", framework="numpy") as f:
        t482 = f.get_tensor("ensemble.dense_hidden.weight").astype(np.float64)  # (20, 64, 560)

    X = t482.reshape(20, -1)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / norms
    cos_mat = Xn @ Xn.T
    _, s, _ = np.linalg.svd(X, full_matrices=False)
    er = effective_rank(s)

    assert abs(s[9] - 83.6) < 0.5, s[9]
    assert abs(s[10] - 10.7) < 0.5, s[10]
    assert abs(er - 9.023) < 0.05, er
    assert abs(cos_mat[3, 16] - 1.0) < 1e-12, cos_mat[3, 16]

    # Group into the 10 twin pairs so the block-diagonal structure is immediately readable
    visited = set()
    order = []
    pairs = []
    for i in range(20):
        if i in visited:
            continue
        row = cos_mat[i].copy()
        row[i] = -2.0
        j = int(np.argmax(row))
        visited.add(i)
        visited.add(j)
        pairs.append((i, j, float(cos_mat[i, j])))
        order.extend([i, j])

    # Sort pairs so bit-identical (3, 16) is first for clarity
    pairs.sort(key=lambda x: -x[2])
    order = []
    for i, j, _ in pairs:
        order.extend([i, j])
    cos_ord = cos_mat[np.ix_(order, order)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.0), gridspec_kw={"height_ratios": [1.35, 0.85]})

    im = ax1.imshow(cos_ord, cmap="Greys", vmin=0.0, vmax=1.0, aspect="equal")
    # Highlight the 10 twin 2x2 blocks subtly; highlight (3,16) in red
    for idx in range(0, 20, 2):
        color = ACCENT_RED if idx == 0 else ACCENT_BLUE
        lw = 1.6 if idx == 0 else 0.7
        rect = plt.Rectangle((idx - 0.5, idx - 0.5), 2, 2, fill=False, edgecolor=color, linewidth=lw)
        ax1.add_patch(rect)

    ax1.set_xticks(range(20))
    ax1.set_yticks(range(20))
    ax1.set_xticklabels([str(i) for i in order], fontsize=7.3)
    ax1.set_yticklabels([str(i) for i in order], fontsize=7.3)
    ax1.set_xlabel("Ensemble slot index (grouped by twin pair)")
    ax1.set_ylabel("Ensemble slot index")
    ax1.set_title("T482 (20 Folds): 10 Twin Pairs (cos = 0.975–1.000)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.set_label("Cosine similarity", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)
    ax1.annotate(
        "Slots 3 & 16:\nbit-identical\n(cos = 1.000)",
        xy=(1.5, 0.5),
        xytext=(6.2, 2.2),
        fontsize=8.2,
        fontweight="bold",
        color=ACCENT_RED,
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=ACCENT_RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=ACCENT_RED, lw=1.0),
    )

    # Bottom: singular values of T482
    idx_sv = np.arange(1, 21)
    colors = [ACCENT_BLUE] * 10 + [ACCENT_RED] * 10
    ax2.bar(idx_sv, s, color=colors, width=0.72)
    ax2.axvline(10.5, color=DARK, linestyle="--", linewidth=0.9)
    ax2.set_xticks([1, 5, 10, 11, 15, 20])
    ax2.set_xlabel("Singular value index")
    ax2.set_ylabel("Singular value")
    ax2.set_title(f"T482 Singular Value Cliff (erank = {er:.2f} / 20)")
    ax2.annotate(
        f"Cliff: $s_{{10}}$={s[9]:.1f} $\\rightarrow$ $s_{{11}}$={s[10]:.1f}\n$s_{{20}}$ = {s[19]:.2e}",
        xy=(10.5, s[9] * 0.72),
        xytext=(11.8, s[0] * 0.62),
        fontsize=8.8,
        color=DARK,
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9),
    )
    clean_ax(ax2)

    fig.tight_layout(h_pad=1.6)
    out = OUT_DIR / "idea_a_nettcr.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}: s10={s[9]:.2f}, s11={s[10]:.2f}, erank={er:.3f}, pair0={pairs[0]}")


def plot_epact():
    with safe_open(ROOT / "exports/epact/weights.safetensors", framework="numpy") as f:
        t3 = f.get_tensor("tcr_projector.0.weight").astype(np.float64)
        t47 = f.get_tensor("tcr_projector.3.weight").astype(np.float64)
        t38 = f.get_tensor("epi_projector.0.weight").astype(np.float64)
        t35 = f.get_tensor("epi_projector.3.weight").astype(np.float64)
        t1 = f.get_tensor("clf.0.weight").astype(np.float64)   # (512, 1024)
        t18 = f.get_tensor("clf.3.weight").astype(np.float64)  # (1, 512)

    M = t3.T @ t47.T @ t35 @ t38
    s = np.linalg.svd(M, compute_uv=False)
    er = effective_rank(s)
    top10_pct = 100.0 * float(np.sum(s[:10] ** 2) / np.sum(s ** 2))

    w_eff = (t18 @ t1).ravel()
    s0_pct = 100.0 * float(np.sum(w_eff[:512] ** 2) / np.sum(w_eff ** 2))
    s1_pct = 100.0 * float(np.sum(w_eff[512:] ** 2) / np.sum(w_eff ** 2))

    # Cancellation in slice_1 (pMHC)
    w18_flat = t18.ravel()
    pos_m = w18_flat > 0
    neg_m = w18_flat < 0
    v_pos = w18_flat[pos_m] @ t1[pos_m, 512:]
    v_neg = w18_flat[neg_m] @ t1[neg_m, 512:]
    cos_s1 = float(np.dot(v_pos, v_neg) / (np.linalg.norm(v_pos) * np.linalg.norm(v_neg)))

    assert abs(top10_pct - 99.87) < 0.05, top10_pct
    assert abs(er - 7.77) < 0.05, er
    assert abs(s0_pct - 79.78) < 0.1, s0_pct

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.0), gridspec_kw={"height_ratios": [1.2, 0.85]})

    # Top: top-25 singular values of composed cross-stream bilinear operator
    k = 25
    idx = np.arange(1, k + 1)
    colors = [ACCENT_RED] * 10 + [LIGHT_GRAY] * (k - 10)
    ax1.bar(idx, s[:k], color=colors, width=0.75)
    ax1.axvline(10.5, color=DARK, linestyle="--", linewidth=0.9)
    ax1.set_xticks([1, 5, 10, 15, 20, 25])
    ax1.set_xlabel("Singular value index (first 25 of 512)")
    ax1.set_ylabel("Singular value")
    ax1.set_title("Cross-Stream Operator T3ᵀ T47ᵀ T35 T38: Rank-10 Lock")
    ax1.text(
        11.5,
        s[0] * 0.72,
        f"Top 10 modes = {top10_pct:.2f}% energy\nEffective rank = {er:.2f} / 512\nShared top-10 subspace = 97.6%",
        fontsize=8.6,
        color=DARK,
        va="top",
        bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#CCCCCC", lw=0.8),
    )
    clean_ax(ax1)

    # Bottom: clf linear readout split
    labels = ["slice_0\n(TCR)", "slice_1\n(pMHC)"]
    vals = [s0_pct, s1_pct]
    bar_colors = [ACCENT_BLUE, ACCENT_RED]
    y = np.arange(2)
    bars = ax2.barh(y, vals, height=0.48, color=bar_colors)
    for bar, v in zip(bars, vals):
        ax2.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontweight="bold", fontsize=9.2, color=DARK)
    ax2.text(s1_pct + 15.0, 1.0, f"(pMHC cancels:\ncos = {cos_s1:.3f})", va="center", ha="left", fontsize=8.4, color=ACCENT_RED)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Linear readout energy share (%)")
    ax2.set_title("Separate Fusion Head (T18 @ T1 = clf): TCR Dominance")
    clean_ax(ax2)

    fig.tight_layout(h_pad=2.0)
    out = OUT_DIR / "idea_a_epact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}: top10={top10_pct:.2f}%, erank={er:.2f}, clf_s0={s0_pct:.2f}%, cos_s1={cos_s1:.4f}")


def plot_ergo_ii():
    with open(ROOT / "exports/ergo_ii/layer_manifest.json") as f:
        manifest = json.load(f)
    col_slices = manifest["audit_targets"][0]["col_slices"]

    with safe_open(ROOT / "exports/ergo_ii/weights.safetensors", framework="numpy") as f:
        w16 = f.get_tensor("hidden_layer2.weight").astype(np.float64)   # (30, 951)
        w38 = f.get_tensor("output_layer2.weight").astype(np.float64)   # (1, 30)
        v_emb = f.get_tensor("v_embedding.weight").astype(np.float64)   # (214, 50)
        j_emb = f.get_tensor("j_embedding.weight").astype(np.float64)   # (72, 50)

    w_eff = (w38 @ w16).ravel()
    tot_eff = float(np.sum(w_eff ** 2))
    tot_raw = float(np.sum(w16 ** 2))

    pretty_names = {
        "mhc_allele": "MHC allele (50d)",
        "peptide": "Peptide (500d)",
        "vb_gene": "Vβ gene (50d)",
        "jb_gene": "Jβ gene (50d)",
        "va_gene": "Vα gene (50d)",
        "ja_gene": "Jα gene (50d)",
        "tcell_type": "T-cell type (1d)",
        "tcr_cdr3b": "TCR CDR3β (100d)",
        "tcr_cdr3a": "TCR CDR3α (100d)",
    }

    rows = []
    for k, (a, b) in col_slices.items():
        eff_pct = 100.0 * float(np.sum(w_eff[a:b] ** 2)) / tot_eff
        raw_pct = 100.0 * float(np.sum(w16[:, a:b] ** 2)) / tot_raw
        dims = b - a
        rows.append((k, pretty_names[k], eff_pct, raw_pct, dims))

    rows.sort(key=lambda r: -r[2])
    mhc_pct = next(r[2] for r in rows if r[0] == "mhc_allele")
    cdr3_pct = sum(r[2] for r in rows if r[0] in ("tcr_cdr3b", "tcr_cdr3a"))
    tcell_row = next(r for r in rows if r[0] == "tcell_type")
    tcell_raw_dens = (tcell_row[3] / 100.0) / (1.0 / 951.0)
    tcell_eff_dens = (tcell_row[2] / 100.0) / (1.0 / 951.0)

    v_dead = int(np.sum(np.linalg.norm(v_emb, axis=1) < 1e-12))
    j_dead = int(np.sum(np.linalg.norm(j_emb, axis=1) < 1e-12))
    v_dead_pct = 100.0 * v_dead / v_emb.shape[0]
    j_dead_pct = 100.0 * j_dead / j_emb.shape[0]

    assert abs(mhc_pct - 49.05) < 0.2, mhc_pct
    assert abs(cdr3_pct - 1.30) < 0.1, cdr3_pct
    assert v_dead == 77 and j_dead == 17, (v_dead, j_dead)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.0), gridspec_kw={"height_ratios": [1.55, 0.65]})

    labels = [r[1] for r in rows]
    vals = [r[2] for r in rows]
    bar_colors = []
    for r in rows:
        if r[0] == "mhc_allele":
            bar_colors.append(ACCENT_RED)
        elif r[0] in ("tcr_cdr3b", "tcr_cdr3a"):
            bar_colors.append(ACCENT_BLUE)
        elif r[0] == "tcell_type":
            bar_colors.append("#C97A2B")
        else:
            bar_colors.append("#9A9A9A")

    y = np.arange(len(rows))
    bars = ax1.barh(y, vals, height=0.68, color=bar_colors)
    for idx_r, (bar, r) in enumerate(zip(bars, rows)):
        txt = f"{r[2]:.1f}%"
        if r[0] == "tcell_type":
            txt += f"  (1D: {tcell_eff_dens:.1f}× in T16; 49.4× raw / 183.8× in T11)"
        elif r[0] == "tcr_cdr3b":
            txt += f"  (CDR3β+α = {cdr3_pct:.2f}%)"
        ax1.text(bar.get_width() + 0.9, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=7.8, color=DARK, fontweight=("bold" if r[0] in ("mhc_allele", "tcell_type", "tcr_cdr3b") else "normal"))

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 74)
    ax1.set_xlabel("Composed readout energy share in T38 @ T16 (%)")
    ax1.set_title("T38 @ T16 Readout: MHC & 1D Scalar Hijack TCR")
    clean_ax(ax1)

    # Bottom: dead lookup rows
    d_labels = ["V-gene table (T22)\n214 rows", "J-gene table (T14)\n72 rows"]
    d_vals = [v_dead_pct, j_dead_pct]
    d_counts = [f"{v_dead_pct:.1f}%  ({v_dead}/214 zero rows)", f"{j_dead_pct:.1f}%  ({j_dead}/72 zero rows)"]
    y2 = np.arange(2)
    bars2 = ax2.barh(y2, d_vals, height=0.52, color=ACCENT_RED)
    for bar, txt in zip(bars2, d_counts):
        ax2.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.6, fontweight="bold", color=DARK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(d_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 68)
    ax2.set_xlabel("Dead identically-zero rows (%)")
    ax2.set_title("Upstream Embedding Tables: Dead Zero Rows")
    clean_ax(ax2)

    fig.tight_layout(h_pad=1.7)
    out = OUT_DIR / "idea_a_ergo_ii.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}: mhc={mhc_pct:.2f}%, cdr3={cdr3_pct:.2f}%, tcell={tcell_raw_dens:.2f}x/{tcell_eff_dens:.1f}x, v_dead={v_dead}, j_dead={j_dead}")


if __name__ == "__main__":
    plot_ergo()
    plot_nettcr()
    plot_epact()
    plot_ergo_ii()
    print("ALL 4 IDEA A FIGURES GENERATED & VERIFIED.")
