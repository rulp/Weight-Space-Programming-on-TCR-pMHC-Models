"""Generate Phase 4 Publication Figures:
  1. results/pareto_edit_budget.png
       - Panel A: Calibration Sweep Pareto Frontier (Rel. Frobenius Perturbation vs Delta Cal Seen & Unseen,
         marking guardrail-passing vs Seen-drop rejected candidates across all 7 models + epact_sim)
       - Panel B: Locked-14 Unseen Delta Comparison (WSP-Edited with 95% bootstrap CI vs 5-seed Random-Subspace
         Control vs Uniform L2 Shrinkage Control, annotated with Subspace DoF %)
  2. results/per_epitope_deltas.png
       - 14 Locked IMMREP23 Epitopes (9 Seen | 5 Unseen) x 8 Models:
         Left: WSP-Edited - Baseline Delta pAUC_0.1
         Right: WSP-Edited - Random Control (5-seed mean) Delta pAUC_0.1
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

BASE = Path(__file__).resolve().parent.parent
PATCHES_DIR = BASE / "patches"
RESULTS_DIR = BASE / "results"
SPLIT_JSON = BASE / "configs/immrep23_split.json"

MODEL_ORDER = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "epact_sim", "panpep", "titan", "sceptr"]
MODEL_LABELS = {
    "ergo": "ERGO (T1)",
    "ergo_ii": "ERGO-II (T1)",
    "nettcr_2_2": "NetTCR-2.2 (T1)",
    "epact": "EPACT-clf (T2)",
    "epact_sim": "EPACT-sim (T2)",
    "panpep": "PanPep (T2)",
    "titan": "TITAN (T2)",
    "sceptr": "SCEPTR (T3 Ctrl)",
}


def make_pareto_figure(phase4: dict, stats: dict) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 7.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # ------------------------------------------------------------------
    # Panel A: Calibration Sweep Seen vs. Unseen Pareto Frontier (All 7 Models)
    # ------------------------------------------------------------------
    ax = axes[0]
    palette = sns.color_palette("tab10", len(MODEL_ORDER))
    color_map = {m: palette[i] for i, m in enumerate(MODEL_ORDER)}

    for rid in MODEL_ORDER:
        if rid == "sceptr":
            continue  # SCEPTR unseen is identically 0.5000 (negative control)
        sw = json.loads((PATCHES_DIR / f"{rid}_cal_sweep.json").read_text())
        sel_id = sw["selected_best"]["patch_id"]
        xs_pass, ys_pass = [], []
        xs_rej, ys_rej = [], []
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
            ax.scatter(xs_pass, ys_pass, color=col, alpha=0.62, s=38, edgecolors="none", label=MODEL_LABELS[rid])
        if xs_rej:
            ax.scatter(xs_rej, ys_rej, color=col, alpha=0.75, s=46, marker="x", linewidths=1.4)
        if sel_pt is not None:
            ax.scatter([sel_pt[0]], [sel_pt[1]], color=col, s=115, marker="*", edgecolors="black", linewidths=0.8, zorder=6)

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axvline(-0.025, color="#c0392b", linestyle=":", linewidth=1.3, label="Seen Guardrail (-0.025)")
    ax.axvspan(-0.10, -0.025, color="#e74c3c", alpha=0.06)

    ax.set_xlim(-0.095, 0.025)
    ax.set_ylim(-0.048, 0.014)
    ax.set_xlabel("Calibration Δ Seen pAUC₀.₁ (Edited − Baseline)")
    ax.set_ylabel("Calibration Δ Unseen pAUC₀.₁ (Edited − Baseline)")
    ax.set_title("A. Calibration Sweep Pareto Frontier (Cal-6; ★ = Locked Best, × = Rejected)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92)

    # Annotate Case 3 collapse zone
    ax.text(
        -0.092, 0.0085,
        "Shortcut deletion collapses Seen\nwithout unlocking Unseen (> +0.005)",
        fontsize=8.5, color="#922b21", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#e6b0aa", alpha=0.9),
    )

    # ------------------------------------------------------------------
    # Panel B: Locked-14 Test Unseen Delta — WSP vs Random vs Shrinkage (95% CI)
    # ------------------------------------------------------------------
    ax2 = axes[1]
    y_pos = np.arange(len(MODEL_ORDER))
    bar_h = 0.25

    wsp_d, wsp_lo, wsp_hi = [], [], []
    rnd_d, rnd_sd = [], []
    shk_d = []
    dof_ann = []

    for rid in MODEL_ORDER:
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
        dof_ann.append(f"DoF {100.0 * m['budget']['subspace_dof_frac']:.3f}% | relΔ {m['budget']['rel_frob_edited']:.2f}")

    ax2.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax2.barh(y_pos - bar_h, wsp_d, height=bar_h, color="#1f77b4", alpha=0.9, label="WSP-Edited (95% Boot CI)")
    ax2.errorbar(
        wsp_d, y_pos - bar_h, xerr=[wsp_lo, wsp_hi],
        fmt="none", ecolor="#0b3c5d", elinewidth=1.3, capsize=3, zorder=5,
    )
    ax2.barh(y_pos, rnd_d, height=bar_h, color="#ff7f0e", alpha=0.85, label="Random-Subspace Control (5-seed ± SD)")
    ax2.errorbar(
        rnd_d, y_pos, xerr=rnd_sd,
        fmt="none", ecolor="#8c4200", elinewidth=1.1, capsize=2.5, zorder=5,
    )
    ax2.barh(y_pos + bar_h, shk_d, height=bar_h, color="#7f8c8d", alpha=0.82, label="Uniform L2 Shrinkage Control")

    # Add NetTCR-2.2 10-pair fold-dedup marker for visibility
    dedup10 = next(x for x in phase4["nettcr_2_2_fold_dedup_locked"] if x["ablation_id"] == "ablation_dedup_10_unique_pairs")
    net_y = MODEL_ORDER.index("nettcr_2_2")
    ax2.scatter(
        [dedup10["locked_unseen_delta"]], [net_y - bar_h],
        marker="D", s=55, color="#2ecc71", edgecolors="black", zorder=7,
        label="NetTCR-2.2 10-Pair Fold-Dedup Ablation",
    )

    for yi, txt in zip(y_pos, dof_ann):
        ax2.text(0.0205, yi, txt, va="center", ha="left", fontsize=8.0, color="#333333")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.024, 0.041)
    ax2.set_xlabel("Locked-14 Test Δ Unseen pAUC₀.₁ (Edited − Baseline)")
    ax2.set_title("B. Locked-14 Unseen Deltas: WSP vs. Matched Frobenius Controls")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Day 2 (Idea B): Surgical Weight-Space Patching — Edit Budget, Pareto Frontier & Matched Controls",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    out_path = RESULTS_DIR / "pareto_edit_budget.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def make_per_epitope_heatmap(phase4: dict) -> None:
    split = json.loads(SPLIT_JSON.read_text())
    seen_eps = sorted(split["locked_test"]["seen_epitopes"])
    unseen_eps = sorted(split["locked_test"]["unseen_epitopes"])
    ep_order = seen_eps + unseen_eps
    n_seen = len(seen_eps)

    mat_wsp_vs_base = np.zeros((len(MODEL_ORDER), len(ep_order)), dtype=np.float64)
    mat_wsp_vs_rand = np.zeros((len(MODEL_ORDER), len(ep_order)), dtype=np.float64)

    for mi, rid in enumerate(MODEL_ORDER):
        m = phase4["models"][rid]["locked_14"]
        b_ep = m["baseline"]["per_epitope"]
        w_ep = m["wsp_edited"]["per_epitope"]
        r_ep = m["random_control"]["per_epitope_mean"]
        for ei, ep in enumerate(ep_order):
            mat_wsp_vs_base[mi, ei] = w_ep[ep] - b_ep[ep]
            mat_wsp_vs_rand[mi, ei] = w_ep[ep] - r_ep[ep]

    vmax = max(0.035, float(np.max(np.abs(mat_wsp_vs_base))), float(np.max(np.abs(mat_wsp_vs_rand))))
    vmax = min(vmax, 0.06)

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 180})
    fig, axes = plt.subplots(2, 1, figsize=(14.8, 10.6), sharex=True)

    titles = [
        "A. Per-Epitope Δ pAUC₀.₁: WSP-Edited − Baseline Pretrained (14 Locked IMMREP23 Epitopes)",
        "B. Per-Epitope Δ pAUC₀.₁: WSP-Edited − Matched Random-Subspace Control (5-Seed Mean)",
    ]
    mats = [mat_wsp_vs_base, mat_wsp_vs_rand]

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
            yticklabels=[MODEL_LABELS[m] for m in MODEL_ORDER],
        )
        # Bold divider separating 9 Seen vs 5 Unseen epitopes
        ax.axvline(n_seen, color="black", linewidth=2.4)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=26)
        ax.text(n_seen / 2.0, -0.18, "← 9 Locked SEEN Epitopes →", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1b4f72")
        ax.text(n_seen + (len(unseen_eps) / 2.0), -0.18, "← 5 Locked UNSEEN Epitopes →", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#922b21")

    axes[1].set_xticklabels(ep_order, rotation=32, ha="right", fontsize=9.5)
    plt.tight_layout(h_pad=2.4)
    out_path = RESULTS_DIR / "per_epitope_deltas.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main() -> None:
    phase4 = json.loads((RESULTS_DIR / "phase4_full_results.json").read_text())
    stats = json.loads((RESULTS_DIR / "statistical_tests.json").read_text())
    make_pareto_figure(phase4, stats)
    make_per_epitope_heatmap(phase4)


if __name__ == "__main__":
    main()
