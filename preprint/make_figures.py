#!/usr/bin/env python3
"""Generate clean publication-ready Figures 1-6 for the WSP TCR-pMHC preprint.

All outputs are written strictly inside preprint/figures/ without modifying
original experiment artifacts in results/ or results_idea_c/.
"""

import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "preprint" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_fig1():
    """Panel A: 3-Pillar WSP Framework & Verdict; Panel B: IMMREP23 Seen vs. Unseen Cliff."""
    scores = json.loads((ROOT / "baseline_scores" / "split_baseline_table.json").read_text())

    model_order = [
        ("sceptr", "SCEPTR (Sanity Check)"),
        ("epact", "EPACT (clf)"),
        ("ergo", "ERGO"),
        ("nettcr_2_2", "NetTCR-2.2"),
        ("ergo_ii", "ERGO-II"),
        ("titan", "TITAN"),
        ("panpep", "PanPep"),
    ]
    labels = [lbl for _, lbl in model_order]
    seen_vals = [scores[k]["full_20"]["seen"] for k, _ in model_order]
    unseen_vals = [scores[k]["full_20"]["unseen"] for k, _ in model_order]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.0, 4.8), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.34, left=0.018, right=0.982, top=0.88, bottom=0.13)

    # ---- Panel A: Three-Pillar WSP Stress Test ----
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 10)
    axA.axis("off")
    axA.text(0.05, 10.30, "A.  Three-Pillar Weight-Space Programming Evaluation",
             fontsize=10.6, fontweight="bold", color="#111827", va="bottom", ha="left")

    cards = [
        {
            "y": 6.75,
            "pillar": "1. WEIGHT-SPACE READING",
            "subtitle": "Strict-blind weight auditing (7 models, zero labels)",
            "detail": "7/7 author-adjudicated hits  |  0 verifier errors (tol ≤ 1e−3)\nFlaws in 5/7 checkpoints  |  NetTCR-2.2: 20→10 folds (2× faster)",
            "badge": "EFFECTIVE\nModel Diagnosis",
            "accent": "#0F766E",
            "bg": "#F0FDFA",
            "badge_bg": "#0F766E",
        },
        {
            "y": 3.55,
            "pillar": "2. AUDIT-GUIDED SPECTRAL EDITING",
            "subtitle": "Fixed linear-algebraic patches vs. matched controls",
            "detail": "0/6 epitope-conditioned models gain on Locked-14 (p ≥ 0.26)\nMatched controls catch TITAN & PanPep false positives",
            "badge": "NO GAIN\nAccuracy Flat",
            "accent": "#B91C1C",
            "bg": "#FEF2F2",
            "badge_bg": "#B91C1C",
        },
        {
            "y": 0.35,
            "pillar": "3. BIOPHYSICS-COMPILED PRIORS",
            "subtitle": "Hand-compiled 1D potentials + glass-box residual",
            "detail": "0-step: 0.5177 pure, 0.5211 Cal-3 (> 5/7 unmodified)\nAll 1D regimes plateau at 0.496–0.521 (clean weights)",
            "badge": "1D CEILING\nPlateau ≤ 0.521",
            "accent": "#B45309",
            "bg": "#FFFBEB",
            "badge_bg": "#B45309",
        },
    ]

    for c in cards:
        rect = patches.FancyBboxPatch(
            (0.15, c["y"]), 9.65, 2.75,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            linewidth=1.1, edgecolor=c["accent"], facecolor=c["bg"],
        )
        axA.add_patch(rect)
        strip = patches.FancyBboxPatch(
            (0.15, c["y"]), 0.20, 2.75,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            linewidth=0, facecolor=c["accent"],
        )
        axA.add_patch(strip)
        axA.text(0.56, c["y"] + 2.28, c["pillar"], fontsize=9.5, fontweight="bold",
                 color="#111827", va="center", ha="left")
        axA.text(0.56, c["y"] + 1.68, c["subtitle"], fontsize=7.9, style="italic",
                 color="#374151", va="center", ha="left")
        axA.text(0.56, c["y"] + 0.72, c["detail"], fontsize=7.45,
                 color="#1F2937", va="center", ha="left", linespacing=1.38)
        badge = patches.FancyBboxPatch(
            (7.32, c["y"] + 0.55), 2.32, 1.65,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            linewidth=0, facecolor=c["badge_bg"],
        )
        axA.add_patch(badge)
        axA.text(8.48, c["y"] + 1.375, c["badge"], fontsize=7.5, fontweight="bold",
                 color="white", va="center", ha="center", linespacing=1.32)

    for y_top in [6.68, 3.48]:
        axA.annotate(
            "", xy=(3.8, y_top - 0.30), xytext=(3.8, y_top),
            arrowprops=dict(arrowstyle="-|>", color="#6B7280", lw=1.2, mutation_scale=10),
        )

    # ---- Panel B: IMMREP23 Seen vs. Unseen Generalization Cliff ----
    axB = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(len(labels))[::-1]

    axB.axvline(0.50, color="#6B7280", linestyle="--", linewidth=1.1, zorder=1)
    axB.text(0.504, -0.58, "Chance (0.500)", fontsize=7.2, color="#4B5563", va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))

    for y, s_val, u_val in zip(y_pos, seen_vals, unseen_vals):
        axB.plot([u_val, s_val], [y, y], color="#CBD5E1", linewidth=3.2, solid_capstyle="round", zorder=2)

    axB.scatter(seen_vals, y_pos, s=76, color="#1D4ED8", edgecolor="white", linewidth=0.9,
                label="Seen epitopes (13)", zorder=4)
    axB.scatter(unseen_vals, y_pos, s=76, color="#DC2626", marker="D", edgecolor="white", linewidth=0.9,
                label="Unseen epitopes (7)", zorder=5)

    halo = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88)
    for y, s_val, u_val in zip(y_pos, seen_vals, unseen_vals):
        gap_disp = round(s_val, 3) - round(u_val, 3)
        axB.text(s_val + 0.008, y, f"{s_val:.3f}", fontsize=7.5, fontweight="bold",
                 color="#1E3A8A", va="center", ha="left", bbox=halo, zorder=6)
        axB.text(u_val - 0.009, y, f"{u_val:.3f}", fontsize=7.4,
                 color="#991B1B", va="center", ha="right", bbox=halo, zorder=6)
        if gap_disp >= 0.050:
            mid = 0.5 * (s_val + u_val)
            axB.text(mid, y + 0.22, f"−{gap_disp:.3f}", fontsize=6.7, color="#475569",
                     va="bottom", ha="center", zorder=6)

    axB.set_yticks(y_pos)
    axB.set_yticklabels(labels, fontsize=8.3, color="#111827")
    axB.set_xlim(0.440, 0.775)
    axB.set_ylim(-0.85, len(labels) - 0.35)
    axB.set_xlabel("Macro pAUC₀.₁ on IMMREP23 (Full-20 Baseline)", fontsize=8.8, fontweight="bold", color="#111827")
    axB.set_title("B.  Seen-to-Unseen Cliff (7 Pretrained Models)",
                  fontsize=10.4, fontweight="bold", color="#111827", loc="left", pad=10)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.spines["left"].set_color("#9CA3AF")
    axB.spines["bottom"].set_color("#9CA3AF")
    axB.tick_params(axis="x", labelsize=8.0, colors="#374151")
    axB.tick_params(axis="y", length=0)
    axB.grid(axis="x", linestyle=":", alpha=0.45, color="#9CA3AF", zorder=0)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=7.7)

    out_path = OUT_DIR / "fig1_framework_and_cliff.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def build_fig2():
    """2x2 composite of the four blind weight-auditing case study figures."""
    panels = [
        ("A.  ERGO (model_D): Hidden Cross-Layer Cancellation", "results/idea_a_ergo.png"),
        ("B.  NetTCR-2.2 (model_E): 10 Twin Folds & Bit-Identical Slots", "results/idea_a_nettcr.png"),
        ("C.  EPACT (model_A): 97.6% Rank-10 Two-Tower Lock", "results/idea_a_epact.png"),
        ("D.  ERGO-II (model_G): 1.30% CDR3 Readout & Scalar Hijack", "results/idea_a_ergo_ii.png"),
    ]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 11.9), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.965, bottom=0.012, wspace=0.04, hspace=0.08)

    for ax, (title, rel_path) in zip(axes.flat, panels):
        img = Image.open(ROOT / rel_path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#111827", loc="left", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D1D5DB")
            sp.set_linewidth(0.8)

    out_path = OUT_DIR / "fig2_reading_case_studies.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def build_fig3():
    """Audit-Guided Spectral Editing: Cal-6 Pareto Frontier & Locked-14 Matched Controls."""
    phase4 = json.loads((ROOT / "results" / "phase4_full_results.json").read_text())
    stats = json.loads((ROOT / "results" / "statistical_tests.json").read_text())
    patches_dir = ROOT / "patches"

    model_order = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "epact_sim", "panpep", "titan", "sceptr"]
    model_labels = {
        "ergo": "ERGO (T1)",
        "ergo_ii": "ERGO-II (T1)",
        "nettcr_2_2": "NetTCR-2.2 (T1)",
        "epact": "EPACT-clf (T2)",
        "epact_sim": "EPACT-sim (T2)",
        "panpep": "PanPep (T2)",
        "titan": "TITAN (T2)",
        "sceptr": "SCEPTR (T3 Sanity)",
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 7.0), gridspec_kw={"width_ratios": [1.05, 1.15]}, facecolor="white")

    # Panel A: Cal-6 Pareto Frontier
    ax = axes[0]
    palette = sns.color_palette("tab10", len(model_order))
    color_map = {m: palette[i] for i, m in enumerate(model_order)}

    for rid in model_order:
        if rid == "sceptr":
            continue
        sw = json.loads((patches_dir / f"{rid}_cal_sweep.json").read_text())
        sel_id = sw["selected_best"]["patch_id"]
        xs_pass, ys_pass, xs_rej, ys_rej = [], [], [], []
        sel_pt = None
        for c in sw["candidates"]:
            dx = c["deltas"]["cal_seen"]
            dy = c["deltas"]["cal_unseen"]
            if c["patch_id"] == sel_id:
                sel_pt = (dx, dy)
            if c["guardrails"]["passed"]:
                xs_pass.append(dx)
                ys_pass.append(dy)
            else:
                xs_rej.append(dx)
                ys_rej.append(dy)

        col = color_map[rid]
        if xs_pass:
            ax.scatter(xs_pass, ys_pass, color=col, alpha=0.62, s=38, edgecolors="none", label=model_labels[rid])
        if xs_rej:
            ax.scatter(xs_rej, ys_rej, color=col, alpha=0.75, s=46, marker="x", linewidths=1.4)
        if sel_pt is not None:
            ax.scatter([sel_pt[0]], [sel_pt[1]], color=col, s=115, marker="*", edgecolors="black", linewidths=0.8, zorder=6)

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axvline(-0.025, color="#c0392b", linestyle=":", linewidth=1.3, label="Seen Guardrail (-0.025)")
    ax.axvspan(-0.10, -0.025, color="#e74c3c", alpha=0.06)
    ax.set_xlim(-0.095, 0.025)
    ax.set_ylim(-0.055, 0.015)
    ax.set_xlabel("Calibration Δ Seen pAUC₀.₁ (Edited − Baseline)")
    ax.set_ylabel("Calibration Δ Unseen pAUC₀.₁ (Edited − Baseline)")
    ax.set_title("A. Calibration Sweep Pareto Frontier (Cal-6; ★ = Locked Best, × = Rejected)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)
    ax.text(
        -0.092, 0.0085,
        "Shortcut deletion collapses Seen\nwithout unlocking Unseen (> +0.005)",
        fontsize=8.5, color="#922b21", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#e6b0aa", alpha=0.9),
    )

    # Panel B: Locked-14 Unseen Deltas vs Matched Controls
    ax2 = axes[1]
    y_pos = np.arange(len(model_order))
    bar_h = 0.25
    wsp_d, wsp_lo, wsp_hi, rnd_d, rnd_sd, shk_d, dof_ann = [], [], [], [], [], [], []

    for rid in model_order:
        m = phase4["models"][rid]
        st = stats["models"][rid]["locked_unseen"]
        b_u = m["locked_14"]["baseline"]["unseen"]
        w_u = m["locked_14"]["wsp_edited"]["unseen"]
        r_u = m["locked_14"]["random_control"]["unseen_mean"]
        r_s = m["locked_14"]["random_control"]["unseen_std"]
        s_u = m["locked_14"]["shrinkage_control"]["unseen"]
        d_w = w_u - b_u
        wsp_d.append(d_w)
        wsp_lo.append(max(0.0, d_w - st["wsp_minus_base"]["ci95_low"]))
        wsp_hi.append(max(0.0, st["wsp_minus_base"]["ci95_high"] - d_w))
        rnd_d.append(r_u - b_u)
        rnd_sd.append(r_s)
        shk_d.append(s_u - b_u)
        dof_pct = 100.0 * m["budget"]["subspace_dof_frac"]
        dof_str = f"{dof_pct:.4f}%" if dof_pct < 0.001 else f"{dof_pct:.3f}%"
        dof_ann.append(f"DoF {dof_str} | relΔ {m['budget']['rel_frob_edited']:.2f}")

    ax2.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax2.barh(y_pos - bar_h, wsp_d, height=bar_h, color="#1f77b4", alpha=0.9, label="Audit-Guided Spectral Edit (95% Boot CI)")
    ax2.errorbar(wsp_d, y_pos - bar_h, xerr=[wsp_lo, wsp_hi], fmt="none", ecolor="#0b3c5d", elinewidth=1.3, capsize=3, zorder=5)
    ax2.barh(y_pos, rnd_d, height=bar_h, color="#ff7f0e", alpha=0.85, label="Random-Subspace Control (5-seed ± SD)")
    ax2.errorbar(rnd_d, y_pos, xerr=rnd_sd, fmt="none", ecolor="#8c4200", elinewidth=1.1, capsize=2.5, zorder=5)
    ax2.barh(y_pos + bar_h, shk_d, height=bar_h, color="#7f8c8d", alpha=0.82, label="Uniform L2 Shrinkage Control")

    dedup10 = next(x for x in phase4["nettcr_2_2_fold_dedup_locked"] if x["ablation_id"] == "ablation_dedup_10_unique_pairs")
    net_y = model_order.index("nettcr_2_2")
    ax2.scatter(
        [dedup10["locked_unseen_delta"]], [net_y - bar_h],
        marker="D", s=55, color="#2ecc71", edgecolors="black", zorder=7,
        label="NetTCR-2.2 10-Pair Fold-Dedup Ablation",
    )

    for yi, txt in zip(y_pos, dof_ann):
        ax2.text(0.0205, yi, txt, va="center", ha="left", fontsize=8.0, color="#333333")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([model_labels[m] for m in model_order])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.024, 0.041)
    ax2.set_xlabel("Locked-14 Test Δ Unseen pAUC₀.₁ (Edited − Baseline)")
    ax2.set_title("B. Locked-14 Unseen Deltas: Spectral Edit vs. Matched Frobenius Controls")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Audit-Guided Spectral Editing: Calibration Pareto Frontier & Locked-14 Matched Controls",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    out_path = OUT_DIR / "fig3_patching.png"
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def build_fig4():
    """Per-Epitope Locked-14 Delta Heatmaps: Locked Spectral Edit vs Baseline & Random Control."""
    phase4 = json.loads((ROOT / "results" / "phase4_full_results.json").read_text())
    split = json.loads((ROOT / "configs" / "immrep23_split.json").read_text())

    model_order = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "epact_sim", "panpep", "titan", "sceptr"]
    model_labels = {
        "ergo": "ERGO (T1)",
        "ergo_ii": "ERGO-II (T1)",
        "nettcr_2_2": "NetTCR-2.2 (T1)",
        "epact": "EPACT-clf (T2)",
        "epact_sim": "EPACT-sim (T2)",
        "panpep": "PanPep (T2)",
        "titan": "TITAN (T2)",
        "sceptr": "SCEPTR (T3 Sanity)",
    }

    seen_eps = sorted(split["locked_test"]["seen_epitopes"])
    unseen_eps = sorted(split["locked_test"]["unseen_epitopes"])
    ep_order = seen_eps + unseen_eps
    n_seen = len(seen_eps)

    mat_edit_vs_base = np.zeros((len(model_order), len(ep_order)), dtype=np.float64)
    mat_edit_vs_rand = np.zeros((len(model_order), len(ep_order)), dtype=np.float64)

    for mi, rid in enumerate(model_order):
        m = phase4["models"][rid]["locked_14"]
        b_ep = m["baseline"]["per_epitope"]
        w_ep = m["wsp_edited"]["per_epitope"]
        r_ep = m["random_control"]["per_epitope_mean"]
        for ei, ep in enumerate(ep_order):
            mat_edit_vs_base[mi, ei] = w_ep[ep] - b_ep[ep]
            mat_edit_vs_rand[mi, ei] = w_ep[ep] - r_ep[ep]

    vmax = max(0.035, float(np.max(np.abs(mat_edit_vs_base))), float(np.max(np.abs(mat_edit_vs_rand))))
    vmax = min(vmax, 0.06)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "figure.dpi": 200})
    fig, axes = plt.subplots(2, 1, figsize=(14.8, 10.6), sharex=True, facecolor="white")

    titles = [
        "A. Per-Epitope Δ pAUC₀.₁: Locked Spectral Edit − Baseline Pretrained (14 Locked IMMREP23 Epitopes)",
        "B. Per-Epitope Δ pAUC₀.₁: Locked Spectral Edit − Matched Random-Subspace Control (5-Seed Mean)",
    ]
    mats = [mat_edit_vs_base, mat_edit_vs_rand]

    for ax, mat, title in zip(axes, mats, titles):
        sns.heatmap(
            mat,
            ax=ax,
            cmap="RdBu_r",
            center=0.0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt="+.3f",
            annot_kws={"size": 7.8},
            linewidths=0.4,
            linecolor="#e0e0e0",
            cbar_kws={"label": "Δ pAUC₀.₁", "shrink": 0.88},
            xticklabels=ep_order,
            yticklabels=[model_labels[m] for m in model_order],
        )
        ax.axvline(n_seen, color="black", linewidth=2.4)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=26)
        ax.text(n_seen / 2.0, -0.18, "← 9 Locked SEEN Epitopes →", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1b4f72")
        ax.text(n_seen + (len(unseen_eps) / 2.0), -0.18, "← 5 Locked UNSEEN Epitopes →", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#922b21")

    axes[1].set_xticklabels(ep_order, rotation=32, ha="right", fontsize=9.5)
    plt.tight_layout(h_pad=2.4)
    out_path = OUT_DIR / "fig4_per_epitope.png"
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def build_fig5():
    """Biophysics-Compiled 1D Priors: Locked-14 Regimes 1-3 vs Controls & Pretrained Models."""
    row_map = json.loads((ROOT / "results_idea_c" / "idea_c_full_results.json").read_text())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })

    order_ids = [
        "Regime1_PureZeroShot",
        "Regime1_Cal3Scalar",
        "ControlA_RandomInit_zeroshot",
        "ControlB_ShuffledBiophys_zeroshot",
        "Regime2_std",
        "Regime3A_std",
        "ControlA_RandomInit_std",
        "ControlB_ShuffledBiophys_std",
        "ControlC_ConcatMLP_std",
        "Regime2_strict",
        "Regime3A_strict",
        "ControlA_RandomInit_strict",
        "ControlB_ShuffledBiophys_strict",
        "ControlC_ConcatMLP_strict",
        "legacy_ergo",
        "legacy_titan",
        "legacy_nettcr_2_2",
        "legacy_epact_sim",
        "legacy_epact",
        "legacy_ergo_ii",
        "legacy_panpep",
        "legacy_sceptr",
    ]
    ordered = [row_map[k] for k in order_ids if k in row_map]

    # Consistent display labels matching Table 4 and manuscript prose
    display_map = {
        "Regime1_PureZeroShot": "Regime 1: Compiled Prior (Zero-Shot)",
        "Regime1_Cal3Scalar": "Regime 1: Compiled Prior (Cal-3)",
        "ControlA_RandomInit_zeroshot": "Control A: Random-Init Bilinear (0 steps)",
        "ControlB_ShuffledBiophys_zeroshot": "Control B: Shuffled-Biophysics (0 steps)",
        "Regime2_std": "Regime 2: Compiled Warm-Start (std)",
        "Regime3A_std": "Regime 3: Frozen Prior + Residual (std)",
        "ControlA_RandomInit_std": "Control A: Random-Init Bilinear (std)",
        "ControlB_ShuffledBiophys_std": "Control B: Shuffled-Biophysics (std)",
        "ControlC_ConcatMLP_std": "Control C: Concat-MLP (std)",
        "Regime2_strict": "Regime 2: Compiled Warm-Start (strict20)",
        "Regime3A_strict": "Regime 3: Frozen Prior + Residual (strict20)",
        "ControlA_RandomInit_strict": "Control A: Random-Init Bilinear (strict20)",
        "ControlB_ShuffledBiophys_strict": "Control B: Shuffled-Biophysics (strict20)",
        "ControlC_ConcatMLP_strict": "Control C: Concat-MLP (strict20)",
        "legacy_sceptr": "Legacy: SCEPTR (T3 Sanity)",
    }
    labels = [display_map.get(r["system_id"], r["display_name"]) for r in ordered]
    seen_vals = [r["locked_seen_mean"] for r in ordered]
    unseen_vals = [r["locked_unseen_mean"] for r in ordered]
    seen_lo = [r["locked_seen_mean"] - r["locked_seen_ci95_lo"] for r in ordered]
    seen_hi = [r["locked_seen_ci95_hi"] - r["locked_seen_mean"] for r in ordered]
    unseen_lo = [r["locked_unseen_mean"] - r["locked_unseen_ci95_lo"] for r in ordered]
    unseen_hi = [r["locked_unseen_ci95_hi"] - r["locked_unseen_mean"] for r in ordered]

    cat_colors = {
        "Regime1": "#1F6F8B",
        "Regime2": "#B23A3A",
        "Regime3A": "#D47A2A",
        "Control": "#6E7F91",
        "Legacy": "#A0A0A0",
    }
    colors = [cat_colors[r["category"]] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.2), sharey=True)
    y = np.arange(len(ordered))
    seps = [3.5, 8.5, 13.5]

    for ax, vals, elo, ehi, title, ref_x, ref_lbl, leg_loc in [
        (
            ax1, unseen_vals, unseen_lo, unseen_hi,
            "A. Locked-14 UNSEEN Epitopes (5 eps, 760 pairs)",
            row_map["legacy_ergo"]["locked_unseen_mean"],
            f"Best Pretrained Unseen (ERGO {row_map['legacy_ergo']['locked_unseen_mean']:.4f})",
            "lower right",
        ),
        (
            ax2, seen_vals, seen_lo, seen_hi,
            "B. Locked-14 SEEN Epitopes (9 eps, 1,732 pairs)",
            row_map["legacy_epact"]["locked_seen_mean"],
            f"Best Paired Pretrained Seen (EPACT {row_map['legacy_epact']['locked_seen_mean']:.4f})",
            "upper right",
        ),
    ]:
        ax.barh(y, vals, color=colors, height=0.68, alpha=0.92, edgecolor="none")
        ax.errorbar(vals, y, xerr=[elo, ehi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2)
        ax.axvline(0.50, color="#666666", linestyle=":", linewidth=0.9, label="Chance (0.500)", zorder=1)
        ax.axvline(ref_x, color="#B23A3A", linestyle="--", linewidth=1.0, label=ref_lbl, zorder=1)
        for sp in seps:
            ax.axhline(sp, color="#DDDDDD", linestyle="-", linewidth=0.9)
        halo = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88)
        for yi, v in enumerate(vals):
            ax.text(v + max(ehi[yi], 0.003) + 0.004, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.8, color="#222222", bbox=halo, zorder=6)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Macro pAUC₀.₁ (95% Stratified Paired Bootstrap CI)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc=leg_loc, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.42, max(0.68, max(unseen_vals) + 0.08))
    ax2.set_xlim(0.42, max(0.84, max(seen_vals) + 0.08))

    handles = [
        Patch(facecolor=cat_colors["Regime1"], label="Regime 1: Compiled Prior (Zero-Shot / Cal-3)"),
        Patch(facecolor=cat_colors["Regime2"], label="Regime 2: Compiled Warm-Start (Fine-Tuned)"),
        Patch(facecolor=cat_colors["Regime3A"], label="Regime 3: Frozen Prior + Rank-4 Residual"),
        Patch(facecolor=cat_colors["Control"], label="Matched Controls (A: Rand-Init, B: Shuffled, C: Concat-MLP)"),
        Patch(facecolor=cat_colors["Legacy"], label="7 Published Pretrained Models"),
    ]
    fig.suptitle(
        "Biophysics-Compiled 1D Priors: Locked-14 Regimes vs. Controls & Pretrained Models",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.95])
    out_path = OUT_DIR / "fig5_writing_regimes.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def stage_clean_figures():
    copies = [
        ("results_idea_c/learned_biophysics_maps.png", "fig6_biophysics_maps.png"),
    ]
    for src_rel, dst_name in copies:
        src = ROOT / src_rel
        dst = OUT_DIR / dst_name
        shutil.copy2(src, dst)
        im = Image.open(dst)
        print(f"Staged {dst_name:32s} ({im.size[0]} x {im.size[1]})")

    # Remove old internal-named copies inside preprint/figures/
    stale = [
        "fig2_idea_a_case_studies.png",
        "fig3_idea_b_patching.png",
        "fig4_idea_b_per_epitope.png",
        "fig5_idea_c_regimes.png",
        "fig6_idea_c_biophysics.png",
    ]
    for fn in stale:
        p = OUT_DIR / fn
        if p.exists():
            p.unlink()
            print(f"Removed stale {fn}")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    stage_clean_figures()
