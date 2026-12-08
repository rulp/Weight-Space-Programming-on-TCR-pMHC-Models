#!/usr/bin/env python3
"""Phase 4 (Idea C): Single Locked-14 Unbiased Evaluation Pass, Matched Controls,
1,000-Resample Paired Bootstrap CIs (seed=20261202), Master Tables, and Plots."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from idea_c_compile import PRIOR_JSON, load_compiled_model
from idea_c_features import PHYS_CHANNEL_NAMES
from idea_c_model import (
    ConcatMLPBaseline,
    GlassBoxResidual3A,
    GlassBoxTCRpMHC,
    compute_wsp_audit_metrics,
)
from idea_c_train import CKPT_DIR, SEEDS, load_npz_tensors, predict_model
from run_phase4_eval import fast_pauc01, verify_fast_pauc01_parity


RESULTS_DIR = ROOT / "results_idea_c"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BOOT_SEED = 20261202
N_BOOT = 1000


def grouped_pauc_from_scores(scores: np.ndarray, df: pd.DataFrame) -> Dict[str, object]:
    per_ep = {}
    for ep, grp in df.groupby("epitope", sort=True):
        idx = grp.index.values
        y = grp["label"].values
        per_ep[ep] = {
            "group": str(grp["group"].iloc[0]),
            "n": int(len(idx)),
            "n_pos": int(y.sum()),
            "pauc01": float(fast_pauc01(y, scores[idx], max_fpr=0.1)),
        }
    seen_vals = [v["pauc01"] for v in per_ep.values() if v["group"] == "Seen"]
    unseen_vals = [v["pauc01"] for v in per_ep.values() if v["group"] == "Unseen"]
    return {
        "seen": float(np.mean(seen_vals)) if seen_vals else float("nan"),
        "unseen": float(np.mean(unseen_vals)) if unseen_vals else float("nan"),
        "all": float(np.mean(seen_vals + unseen_vals)),
        "per_epitope": per_ep,
    }


def make_stratified_bootstrap_indices(df_locked: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, np.ndarray]:
    """Generate identical class-stratified bootstrap resamples within each locked epitope."""
    rng = np.random.default_rng(seed)
    boot_map: Dict[str, np.ndarray] = {}
    for ep, grp in df_locked.groupby("epitope", sort=True):
        idx = grp.index.values
        y = grp["label"].values
        pos_idx = idx[y == 1]
        neg_idx = idx[y == 0]
        p_draws = rng.choice(pos_idx, size=(n_boot, len(pos_idx)), replace=True)
        n_draws = rng.choice(neg_idx, size=(n_boot, len(neg_idx)), replace=True)
        boot_map[ep] = np.concatenate([p_draws, n_draws], axis=1)
    return boot_map


def precompute_boot_distributions(
    scores_by_seed: List[np.ndarray],
    df_locked: pd.DataFrame,
    boot_map: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute (N_BOOT,) bootstrap distributions of seed-averaged Locked Seen and Locked Unseen pAUC_0.1.
    For a single-seed system, len(scores_by_seed) == 1.
    """
    y_all = df_locked["label"].values
    seen_eps = sorted(df_locked[df_locked["group"] == "Seen"]["epitope"].unique().tolist())
    unseen_eps = sorted(df_locked[df_locked["group"] == "Unseen"]["epitope"].unique().tolist())
    n_seeds = len(scores_by_seed)

    def _agg_group(eps: List[str]) -> np.ndarray:
        boot_sum = np.zeros(N_BOOT, dtype=np.float64)
        for ep in eps:
            b_idx = boot_map[ep]  # (N_BOOT, n_ep)
            y_b = y_all[b_idx]
            ep_acc = np.zeros(N_BOOT, dtype=np.float64)
            for s_vec in scores_by_seed:
                s_b = s_vec[b_idx]
                for b in range(N_BOOT):
                    ep_acc[b] += fast_pauc01(y_b[b], s_b[b], max_fpr=0.1)
            boot_sum += ep_acc / n_seeds
        return boot_sum / len(eps)

    return _agg_group(seen_eps), _agg_group(unseen_eps)


def summarize_paired_contrast(boot_a: np.ndarray, boot_b: np.ndarray, pt_a: float, pt_b: float) -> Dict[str, float]:
    diff = boot_a - boot_b
    delta = float(pt_a - pt_b)
    ci_lo, ci_hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    # Two-sided paired bootstrap p-value against H0: delta == 0
    p_ge = float(np.mean(diff >= 0.0))
    p_le = float(np.mean(diff <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return {
        "point_a": round(float(pt_a), 5),
        "point_b": round(float(pt_b), 5),
        "delta": round(delta, 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "p_value_two_sided": round(p_two, 4),
        "significant_p05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def plot_regime_comparison(summary_rows: List[Dict[str, object]], out_path: Path):
    """Side-by-side Locked-14 Seen & Unseen pAUC_0.1 comparison across Regimes 1-3A, Controls A-C, and 7 Legacy models."""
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

    # Clean display order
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
    row_map = {r["system_id"]: r for r in summary_rows}
    ordered = [row_map[k] for k in order_ids if k in row_map]

    labels = [r["display_name"] for r in ordered]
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

    # Horizontal section separators
    seps = [3.5, 8.5, 13.5]

    for ax, vals, elo, ehi, title, ref_x, ref_lbl, leg_loc in [
        (ax1, unseen_vals, unseen_lo, unseen_hi, "A. Locked-14 UNSEEN Epitopes (5 eps, 760 pairs)", row_map["legacy_ergo"]["locked_unseen_mean"], f"Best Legacy Unseen (ERGO {row_map['legacy_ergo']['locked_unseen_mean']:.4f})", "lower right"),
        (ax2, seen_vals, seen_lo, seen_hi, "B. Locked-14 SEEN Epitopes (9 eps, 1,732 pairs)", row_map["legacy_epact"]["locked_seen_mean"], f"Best Paired Legacy Seen (EPACT {row_map['legacy_epact']['locked_seen_mean']:.4f})", "upper right"),
    ]:
        ax.barh(y, vals, color=colors, height=0.68, alpha=0.92, edgecolor="none")
        ax.errorbar(vals, y, xerr=[elo, ehi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2)
        ax.axvline(0.50, color="#666666", linestyle=":", linewidth=0.9, label="Chance (0.500)")
        ax.axvline(ref_x, color="#B23A3A", linestyle="--", linewidth=1.0, label=ref_lbl)
        for sp in seps:
            ax.axhline(sp, color="#DDDDDD", linestyle="-", linewidth=0.9)
        for yi, v in enumerate(vals):
            ax.text(v + max(ehi[yi], 0.003) + 0.004, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.8, color="#222222")
        ax.set_title(title, pad=10)
        ax.set_xlabel("Grouped pAUC₀.₁ (95% Stratified Paired Bootstrap CI)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc=leg_loc, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.42, max(0.68, max(unseen_vals) + 0.08))
    ax2.set_xlim(0.42, max(0.84, max(seen_vals) + 0.08))

    # Color legend at bottom
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=cat_colors["Regime1"], label="Regime 1: Zero-Shot WSP"),
        Patch(facecolor=cat_colors["Regime2"], label="Regime 2: WSP Warm-Start Fine-Tuned"),
        Patch(facecolor=cat_colors["Regime3A"], label="Regime 3A: Frozen WSP + Bilinear Residual"),
        Patch(facecolor=cat_colors["Control"], label="Matched Controls (A: Rand-Init, B: Shuffled, C: Concat-MLP)"),
        Patch(facecolor=cat_colors["Legacy"], label="7 Legacy Pretrained Models (Idea A & B)"),
    ]
    fig.suptitle("Idea C — Locked-14 IMMREP23 Evaluation: WSP Regimes vs. Matched Controls & Legacy Baselines", fontsize=12.5, fontweight="bold", y=0.98)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_learned_biophysics_maps(wsp_model: GlassBoxTCRpMHC, r2_std_model: GlassBoxTCRpMHC, r2_strict_model: GlassBoxTCRpMHC, out_path: Path):
    """Visual glass-box inspection: compiled theta_WSP vs fine-tuned Regime 2 (G_cdr3_pep & C_cdr3)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.8,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })

    G_wsp = wsp_model.G_cdr3_pep.detach().cpu().numpy()
    G_std = r2_std_model.G_cdr3_pep.detach().cpu().numpy()
    G_str = r2_strict_model.G_cdr3_pep.detach().cpu().numpy()

    C_wsp = wsp_model.sym_C_cdr3().detach().cpu().numpy()
    C_std = r2_std_model.sym_C_cdr3().detach().cpu().numpy()
    C_str = r2_strict_model.sym_C_cdr3().detach().cpu().numpy()

    pep_labels = ["P1", "P2*", "P3", "B1", "B2", "B3", "B4", "B5", "PΩ*"]
    cdr3_labels = [f"3α{i+1}" for i in range(7)] + [f"3β{i+1}" for i in range(7)]
    ch_short = ["Chg", "Hyd", "Aro", "Vol", "HBD", "HBA", "Pol", "Flx"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))

    # Row 0: G_cdr3_pep (14x9)
    vmax_g = float(max(G_wsp.max(), G_std.max(), G_str.max()))
    for col_i, (mat, title) in enumerate([
        (G_wsp, "Compiled θ_WSP: G_cdr3_pep (0 grad steps)"),
        (G_std, "Regime 2 (std): Learned G_cdr3_pep (seed 101)"),
        (G_std - G_wsp, "ΔG = Regime 2 (std) − θ_WSP"),
    ]):
        ax = axes[0, col_i]
        if col_i < 2:
            im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=vmax_g, aspect="auto")
        else:
            lim = max(float(np.max(np.abs(mat))), 0.05)
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.axhline(6.5, color="#111111", linewidth=1.2)
        ax.set_xticks(range(9))
        ax.set_xticklabels(pep_labels, fontsize=8.0)
        ax.set_yticks(range(14))
        ax.set_yticklabels(cdr3_labels, fontsize=7.6)
        ax.set_title(title)
        ax.set_xlabel("Peptide Bulge Slot (* = MHC Anchor)")
        if col_i == 0:
            ax.set_ylabel("TCR CDR3α / CDR3β Apex Slot")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Row 1: C_cdr3 (8x8 symmetric chemistry)
    vlim_c = float(max(np.max(np.abs(C_wsp)), np.max(np.abs(C_std)), np.max(np.abs(C_str))))
    for col_i, (mat, title) in enumerate([
        (C_wsp, "Compiled θ_WSP: C_cdr3 (8×8 Chemistry)"),
        (C_std, "Regime 2 (std): Learned C_cdr3 (seed 101)"),
        (C_str, "Regime 2 (strict_all20): Learned C_cdr3"),
    ]):
        ax = axes[1, col_i]
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vlim_c, vmax=vlim_c, aspect="equal")
        ax.set_xticks(range(8))
        ax.set_xticklabels(ch_short, rotation=35, ha="right", fontsize=8.0)
        ax.set_yticks(range(8))
        ax.set_yticklabels(ch_short, fontsize=8.0)
        ax.set_title(title)
        for r in range(8):
            for c in range(8):
                val = mat[r, c]
                if abs(val) >= 0.15 or r == c or (r, c) in ((4, 5), (5, 4)):
                    tc = "white" if abs(val) > 0.65 * vlim_c else "#111111"
                    ax.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color=tc)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("Glass-Box Weight Inspection: Compiled Biophysical Prior (θ_WSP) vs. Fine-Tuned Regime 2", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    t0 = time.time()
    verify_fast_pauc01_parity()

    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    locked_mask = imm["split"].str.startswith("locked_").values
    df_locked = imm[locked_mask].reset_index(drop=True)
    assert len(df_locked) == 2492

    imm_full_tensors = load_npz_tensors(ROOT / "data_idea_c/features_immrep23.npz")
    locked_tensors = {k: v[locked_mask] for k, v in imm_full_tensors.items()}

    boot_map = make_stratified_bootstrap_indices(df_locked, n_boot=N_BOOT, seed=BOOT_SEED)
    train_audit = json.loads((RESULTS_DIR / "training_wsp_audit.json").read_text())
    cal3_cfg = json.loads((ROOT / "configs/idea_c_regime1_cal3.json").read_text())

    wsp_base = load_compiled_model(PRIOR_JSON)
    wsp_state = {k: v.detach().clone() for k, v in wsp_base.state_dict().items()}

    # Collect (locked_scores_list, full_scores_list, metadata, audit) for every system
    systems: Dict[str, Dict[str, object]] = {}

    def _register_system(sys_id: str, display_name: str, category: str, split_tag: str,
                         full_scores_list: List[np.ndarray], audit_info: Dict[str, object]):
        locked_scores_list = [s[locked_mask] for s in full_scores_list]
        seed_seen = [grouped_pauc_from_scores(s, df_locked)["seen"] for s in locked_scores_list]
        seed_unseen = [grouped_pauc_from_scores(s, df_locked)["unseen"] for s in locked_scores_list]
        full_unseen = [grouped_pauc_from_scores(s, imm)["unseen"] for s in full_scores_list]
        full_seen = [grouped_pauc_from_scores(s, imm)["seen"] for s in full_scores_list]

        b_seen, b_unseen = precompute_boot_distributions(locked_scores_list, df_locked, boot_map)
        systems[sys_id] = {
            "system_id": sys_id,
            "display_name": display_name,
            "category": category,
            "train_split": split_tag,
            "n_seeds": len(full_scores_list),
            "locked_seen_mean": float(np.mean(seed_seen)),
            "locked_seen_sd": float(np.std(seed_seen, ddof=0)),
            "locked_seen_ci95_lo": float(np.percentile(b_seen, 2.5)),
            "locked_seen_ci95_hi": float(np.percentile(b_seen, 97.5)),
            "locked_unseen_mean": float(np.mean(seed_unseen)),
            "locked_unseen_sd": float(np.std(seed_unseen, ddof=0)),
            "locked_unseen_ci95_lo": float(np.percentile(b_unseen, 2.5)),
            "locked_unseen_ci95_hi": float(np.percentile(b_unseen, 97.5)),
            "full20_seen_mean": float(np.mean(full_seen)),
            "full20_unseen_mean": float(np.mean(full_unseen)),
            "seed_locked_seen": [round(x, 5) for x in seed_seen],
            "seed_locked_unseen": [round(x, 5) for x in seed_unseen],
            "audit": audit_info,
            "_boot_seen": b_seen,
            "_boot_unseen": b_unseen,
        }
        print(
            f"  [LOCKED-14] {sys_id:34s} | Seen={np.mean(seed_seen):.4f}±{np.std(seed_seen):.4f} | "
            f"Unseen={np.mean(seed_unseen):.4f}±{np.std(seed_unseen):.4f} "
            f"[{np.percentile(b_unseen,2.5):.4f}, {np.percentile(b_unseen,97.5):.4f}]"
        )

    # 1. Regime 1 — Pure Zero-Shot & Cal3Scalar
    m_pure = load_compiled_model(PRIOR_JSON)
    _register_system(
        "Regime1_PureZeroShot", "Regime 1: Pure Zero-Shot WSP (0 steps)", "Regime1", "zeroshot",
        [predict_model(m_pure, imm_full_tensors)],
        compute_wsp_audit_metrics(m_pure, ref_wsp_state=wsp_state),
    )

    m_cal3 = load_compiled_model(PRIOR_JSON)
    sc = cal3_cfg["selected_scalars"]
    with torch.no_grad():
        m_cal3.w_cdr3.fill_(sc["w_cdr3"])
        m_cal3.w_mhc.fill_(sc["w_mhc"])
        m_cal3.eta_mj.fill_(sc["eta_mj"])
    _register_system(
        "Regime1_Cal3Scalar", "Regime 1: Cal-3 Scalar WSP (0 steps)", "Regime1", "zeroshot_cal3",
        [predict_model(m_cal3, imm_full_tensors)],
        compute_wsp_audit_metrics(m_cal3, ref_wsp_state=wsp_state),
    )

    # 2. Zero-Shot Controls A & B (5 seeds each)
    for cid, cname in [
        ("ControlA_RandomInit_zeroshot", "Control A: Random-Init Bilinear (0 steps)"),
        ("ControlB_ShuffledBiophys_zeroshot", "Control B: Shuffled-Biophysics (0 steps)"),
    ]:
        scores_list = []
        audits = []
        for seed in SEEDS:
            m = GlassBoxTCRpMHC()
            m.load_state_dict(torch.load(CKPT_DIR / f"{cid}_seed{seed}.pt", map_location="cpu"))
            scores_list.append(predict_model(m, imm_full_tensors))
            audits.append(compute_wsp_audit_metrics(m, ref_wsp_state=wsp_state))
        _register_system(cid, cname, "Control", "zeroshot", scores_list, audits[0])

    # 3. Trained Regimes 2 & 3A and Trained Controls A, B, C (both std & strict_all20)
    r2_std_seed101 = None
    r2_strict_seed101 = None
    for split_tag, split_lbl in [("std", "std"), ("strict", "strict20")]:
        hp = train_audit["cal6_hyperparameter_selection"][split_tag]
        eps = hp["selected_eps"]
        specs = [
            (f"Regime2_{split_tag}", f"Regime 2: WSP Warm-Start ({split_lbl})", "Regime2", "glassbox"),
            (f"Regime3A_{split_tag}", f"Regime 3A: Frozen WSP + Resid ({split_lbl})", "Regime3A", "resid3a"),
            (f"ControlA_RandomInit_{split_tag}", f"Control A: Rand-Init Bilinear ({split_lbl})", "Control", "glassbox"),
            (f"ControlB_ShuffledBiophys_{split_tag}", f"Control B: Shuffled-Biophys ({split_lbl})", "Control", "glassbox"),
            (f"ControlC_ConcatMLP_{split_tag}", f"Control C: Concat-MLP ({split_lbl})", "Control", "mlp"),
        ]
        for rid, disp, cat, mtype in specs:
            scores_list = []
            seed_audits = []
            for seed in SEEDS:
                if mtype == "glassbox":
                    m = GlassBoxTCRpMHC()
                elif mtype == "resid3a":
                    m = GlassBoxResidual3A(load_compiled_model(PRIOR_JSON), rank=4, eps=eps)
                elif mtype == "mlp":
                    m = ConcatMLPBaseline(hidden1=64, hidden2=32, dropout=0.1)
                else:
                    raise ValueError(mtype)
                m.load_state_dict(torch.load(CKPT_DIR / f"{rid}_seed{seed}.pt", map_location="cpu"))
                scores_list.append(predict_model(m, imm_full_tensors))
                seed_audits.append(compute_wsp_audit_metrics(m, ref_wsp_state=wsp_state if mtype != "mlp" else None))
                if rid == "Regime2_std" and seed == SEEDS[0]:
                    r2_std_seed101 = m
                if rid == "Regime2_strict" and seed == SEEDS[0]:
                    r2_strict_seed101 = m
            _register_system(rid, disp, cat, split_tag, scores_list, seed_audits[0])

    # 4. All 7 Legacy Pretrained Baselines (exact row-aligned predictions from Idea A & B)
    legacy_specs = [
        ("legacy_ergo", "Legacy: ERGO (T1)", "ergo", "score"),
        ("legacy_ergo_ii", "Legacy: ERGO-II (T1)", "ergo_ii", "score"),
        ("legacy_nettcr_2_2", "Legacy: NetTCR-2.2 (T1)", "nettcr_2_2", "score"),
        ("legacy_epact", "Legacy: EPACT-clf (T2)", "epact", "score"),
        ("legacy_epact_sim", "Legacy: EPACT-sim (T2)", "epact", "similarity"),
        ("legacy_panpep", "Legacy: PanPep (T2)", "panpep", "score"),
        ("legacy_titan", "Legacy: TITAN (T2)", "titan", "score"),
        ("legacy_sceptr", "Legacy: SCEPTR (T3 Ctrl)", "sceptr", "score"),
    ]
    for lid, disp, mid, col in legacy_specs:
        pdf = pd.read_parquet(ROOT / f"baseline_scores/{mid}_immrep23_preds.parquet")
        assert len(pdf) == len(imm)
        _register_system(lid, disp, "Legacy", "pretrained", [pdf[col].values.astype(np.float64)], {})

    # 5. Exact Paired Bootstrap Statistical Contrasts
    contrasts_to_run = [
        # Regime 1 vs Zero-Shot Controls & Best Legacy Unseen
        ("Regime1_PureZeroShot", "ControlA_RandomInit_zeroshot"),
        ("Regime1_PureZeroShot", "ControlB_ShuffledBiophys_zeroshot"),
        ("Regime1_PureZeroShot", "legacy_ergo"),
        ("Regime1_Cal3Scalar", "ControlA_RandomInit_zeroshot"),
        ("Regime1_Cal3Scalar", "ControlB_ShuffledBiophys_zeroshot"),
        ("Regime1_Cal3Scalar", "legacy_ergo"),
        # Regime 2 (std) vs Controls & Legacy
        ("Regime2_std", "ControlA_RandomInit_std"),
        ("Regime2_std", "ControlB_ShuffledBiophys_std"),
        ("Regime2_std", "ControlC_ConcatMLP_std"),
        ("Regime2_std", "legacy_ergo"),
        # Regime 2 (strict) vs Controls & Legacy
        ("Regime2_strict", "ControlA_RandomInit_strict"),
        ("Regime2_strict", "ControlB_ShuffledBiophys_strict"),
        ("Regime2_strict", "ControlC_ConcatMLP_strict"),
        ("Regime2_strict", "legacy_ergo"),
        # Regime 3A (std) vs Controls & Legacy
        ("Regime3A_std", "ControlA_RandomInit_std"),
        ("Regime3A_std", "ControlB_ShuffledBiophys_std"),
        ("Regime3A_std", "ControlC_ConcatMLP_std"),
        ("Regime3A_std", "legacy_ergo"),
        # Regime 3A (strict) vs Controls & Legacy
        ("Regime3A_strict", "ControlA_RandomInit_strict"),
        ("Regime3A_strict", "ControlB_ShuffledBiophys_strict"),
        ("Regime3A_strict", "ControlC_ConcatMLP_strict"),
        ("Regime3A_strict", "legacy_ergo"),
        # Bilinear Architecture (Control A) vs Concat-MLP (Control C)
        ("ControlA_RandomInit_std", "ControlC_ConcatMLP_std"),
        ("ControlA_RandomInit_strict", "ControlC_ConcatMLP_strict"),
    ]

    stat_tests = {}
    for a_id, b_id in contrasts_to_run:
        A, B = systems[a_id], systems[b_id]
        stat_tests[f"{a_id}__vs__{b_id}"] = {
            "locked_unseen": summarize_paired_contrast(A["_boot_unseen"], B["_boot_unseen"], A["locked_unseen_mean"], B["locked_unseen_mean"]),
            "locked_seen": summarize_paired_contrast(A["_boot_seen"], B["_boot_seen"], A["locked_seen_mean"], B["locked_seen_mean"]),
        }

    # Build clean serializable outputs
    summary_rows = []
    for sys_id, rec in systems.items():
        aud = rec["audit"]
        er_g3 = aud.get("erank", {}).get("G_cdr3_pep", aud.get("fc1_erank", ""))
        signs = aud.get("biophysical_signs_preserved", "")
        drift = aud.get("relative_frob_drift_from_wsp", "")
        row = {
            "system_id": sys_id,
            "display_name": rec["display_name"],
            "category": rec["category"],
            "train_split": rec["train_split"],
            "n_seeds": rec["n_seeds"],
            "locked_seen_mean": round(rec["locked_seen_mean"], 5),
            "locked_seen_sd": round(rec["locked_seen_sd"], 5),
            "locked_seen_ci95_lo": round(rec["locked_seen_ci95_lo"], 5),
            "locked_seen_ci95_hi": round(rec["locked_seen_ci95_hi"], 5),
            "locked_unseen_mean": round(rec["locked_unseen_mean"], 5),
            "locked_unseen_sd": round(rec["locked_unseen_sd"], 5),
            "locked_unseen_ci95_lo": round(rec["locked_unseen_ci95_lo"], 5),
            "locked_unseen_ci95_hi": round(rec["locked_unseen_ci95_hi"], 5),
            "full20_seen_mean": round(rec["full20_seen_mean"], 5),
            "full20_unseen_mean": round(rec["full20_unseen_mean"], 5),
            "delta_unseen_vs_best_legacy": round(rec["locked_unseen_mean"] - systems["legacy_ergo"]["locked_unseen_mean"], 5),
            "wsp_erank_G3_or_fc1": er_g3,
            "wsp_signs_preserved": signs,
            "wsp_rel_drift": drift,
        }
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "idea_c_master_table.csv", index=False)

    # Markdown Master Table
    md_lines = [
        "# Idea C — Master Comparison Table (Locked-14 IMMREP23 Evaluation)",
        "",
        "> **Primary Unbiased Metric:** Locked-14 IMMREP23 (`9 Seen` = 1,732 pairs, `5 Unseen` = 760 pairs; single evaluation pass, zero selection leakage).  ",
        "> **Uncertainty:** 1,000-resample class-stratified paired bootstrap 95% CIs (`seed = 20261202`), identical to Idea B Phase 4.  ",
        "> **Best Legacy Unseen Baseline:** `ERGO` (`0.5299`). Variant 3B skipped per plan instruction.",
        "",
        "| System | Split | Seeds | Locked Seen pAUC₀.₁ [95% CI] | Locked Unseen pAUC₀.₁ [95% CI] | Δ Unseen vs Best Legacy | Full-20 Unseen* | WSP Audit (`erank` / Signs / Drift) |",
        "|---|---|:---:|---|---|---:|---:|---|",
    ]
    for r in summary_rows:
        seen_str = f"`{r['locked_seen_mean']:.4f}` `[{r['locked_seen_ci95_lo']:.4f}, {r['locked_seen_ci95_hi']:.4f}]`"
        unseen_str = f"`{r['locked_unseen_mean']:.4f}` `[{r['locked_unseen_ci95_lo']:.4f}, {r['locked_unseen_ci95_hi']:.4f}]`"
        d_leg = f"`{r['delta_unseen_vs_best_legacy']:+.4f}`"
        if r["wsp_erank_G3_or_fc1"] != "":
            aud_str = f"er={r['wsp_erank_G3_or_fc1']}"
            if r["wsp_signs_preserved"]:
                aud_str += f", {r['wsp_signs_preserved']}"
            if r["wsp_rel_drift"] != "":
                aud_str += f", d={r['wsp_rel_drift']}"
        else:
            aud_str = "—"
        md_lines.append(
            f"| {r['display_name']} | `{r['train_split']}` | {r['n_seeds']} | {seen_str} | {unseen_str} | {d_leg} | `{r['full20_unseen_mean']:.4f}` | {aud_str} |"
        )

    md_lines += [
        "",
        "*\\*Full-20 Unseen includes the 2 calibration unseen epitopes used in `Cal-6` and is shown for reference only.*",
        "",
        "## Key Paired Bootstrap Contrasts (Locked-14 Unseen)",
        "",
        "| Contrast (A − B) | Δ Unseen | 95% Paired CI | Two-Sided p | Sig (p<0.05)? |",
        "|---|---:|---|---:|:---:|",
    ]
    for cname, res in stat_tests.items():
        u = res["locked_unseen"]
        a_n, b_n = cname.split("__vs__")
        md_lines.append(
            f"| `{a_n}` vs `{b_n}` | `{u['delta']:+.4f}` | `[{u['ci95_lo']:+.4f}, {u['ci95_hi']:+.4f}]` | `{u['p_value_two_sided']:.4f}` | {'**YES**' if u['significant_p05'] else 'No'} |"
        )

    (RESULTS_DIR / "idea_c_master_table.md").write_text("\n".join(md_lines) + "\n")
    (RESULTS_DIR / "statistical_tests.json").write_text(json.dumps(stat_tests, indent=2))

    # Strip numpy arrays before saving full json
    full_json = {}
    for k, v in systems.items():
        full_json[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
    (RESULTS_DIR / "idea_c_full_results.json").write_text(json.dumps(full_json, indent=2))

    # Plots
    plot_regime_comparison(summary_rows, RESULTS_DIR / "regime_comparison.png")
    plot_learned_biophysics_maps(wsp_base, r2_std_seed101, r2_strict_seed101, RESULTS_DIR / "learned_biophysics_maps.png")
    print(f"\nPhase 4 complete in {time.time() - t0:.1f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
