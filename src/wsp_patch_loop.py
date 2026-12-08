"""Phase 2 & 3 (Idea B): Leakage-Free Calibration Patching Loop for All 7 Pretrained Models.

Strictly evaluates candidate surgical weight-space patches ONLY on the 6-epitope IMMREP23
Calibration Split (`configs/immrep23_split.json["calibration"]["row_indices"]`).
The 14 locked test epitopes are NEVER touched or scored in this script.

For each model (Tier 1: ergo, ergo_ii, nettcr_2_2; Tier 2: epact [clf + similarity],
panpep, titan; Tier 3: sceptr negative control):
  1. Verifies calibration baseline against `baseline_scores/split_baseline_table.json`.
  2. Evaluates deterministic single-target surgical candidates from `audits/day2_patch_queue.json`,
     then forms up to 2 dynamic multi-target compositions (capped at <= 12 candidates per model/head).
  3. Enforces all guardrails (`configs/patch_guardrails.yaml`: effective-DoF ceiling + compact-model
     exemption, calibration Seen drop <= 0.025, logit/prediction health).
  4. Logs EVERY candidate (accepted & rejected) to `patches/<run_id>_cal_sweep.json` for Pareto plots.
  5. Locks the single best guardrail-passing patch via `save_patch_diff()` ->
     `patches/<run_id>_best.patch.safetensors` + `.patch.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from eval_metrics import evaluate_grouped_pauc01
from model_evaluators import get_evaluator
from wsp_patcher import (
    PATCHES_DIR,
    apply_patch_spec,
    check_guardrails,
    load_base_weights,
    save_patch_diff,
)

IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
SPLIT_JSON = BASE / "configs/immrep23_split.json"
SPLIT_BASELINES_JSON = BASE / "baseline_scores/split_baseline_table.json"


# ---------------------------------------------------------------------------
# Calibration Evaluation Helper (Strictly Cal-6 Only!)
# ---------------------------------------------------------------------------

def score_calibration(
    cal_df_template: pd.DataFrame,
    preds: np.ndarray,
) -> dict[str, Any]:
    df = cal_df_template.copy()
    df["score"] = np.asarray(preds, dtype=np.float64)
    res = evaluate_grouped_pauc01(df, score_col="score", label_col="label", epitope_col="epitope", group_col="group")
    seen = float(res["groups"]["Seen"]["macro_pauc01"])
    unseen = float(res["groups"]["Unseen"]["macro_pauc01"])
    per_ep = {row["epitope"]: float(row["pauc01"]) for row in res["per_epitope"]}
    return {
        "cal_seen": seen,
        "cal_unseen": unseen,
        "cal_overall": float(res["overall_macro_pauc01"]),
        "cal_gap": seen - unseen,
        "per_epitope_cal": per_ep,
        "pred_mean": float(np.mean(preds)),
        "pred_std": float(np.std(preds)),
    }


def _compute_subspace_dof(base_weights: dict[str, np.ndarray], patch_spec: dict[str, Any]) -> int:
    """Compute effective low-rank subspace DoF = sum min(m*n, k*(m+n-k)) for SVD ops or scalar count."""
    total = 0
    for op in patch_spec.get("operations", []):
        prim = str(op.get("primitive", "")).lower()
        mode = str(op.get("mode", "")).lower()
        if mode in ("fold_dedup", "read_temperature"):
            total += len(op.get("fold_weights", [1]))
            continue
        tname = op["tensor"]
        arr = base_weights[tname]
        if prim in ("orthogonal_projection", "spectral_whitening") or (prim == "component_prune_or_temp" and op.get("svd_components")):
            rows = op.get("rows")
            cols = op.get("cols")
            if arr.ndim == 2:
                m = (int(rows[1]) - int(rows[0])) if rows else arr.shape[0]
                n = (int(cols[1]) - int(cols[0])) if cols else arr.shape[1]
            elif arr.ndim == 3:
                r = (int(rows[1]) - int(rows[0])) if rows else arr.shape[1]
                m = arr.shape[0] * r
                n = (int(cols[1]) - int(cols[0])) if cols else arr.shape[2]
            else:
                m, n = arr.shape[0], int(np.prod(arr.shape[1:]))
            comps = op.get("svd_components")
            k = len(comps) if comps is not None else min(m, n)
            if str(op.get("projection_side", "right")).lower() == "left":
                total += min(m * n, k * m)
            else:
                total += min(m * n, k * (m + n - k))
        elif prim == "channel_rebalance":
            total += 2
        elif prim == "component_prune_or_temp":
            total += len(op.get("filters", [1]))
    return int(total)


# ---------------------------------------------------------------------------
# Per-Model Deterministic Single-Target Specs + Dynamic Multi-Target Combos
# ---------------------------------------------------------------------------

def _pick_best_group_candidate(
    records: list[dict[str, Any]],
    prefix: str,
    selection_key: str,
) -> dict[str, Any] | None:
    """Pick the best evaluated single-target spec for a prefix (preferring guardrail-passing)."""
    cands = [r for r in records if r["patch_id"].startswith(prefix)]
    if not cands:
        return None
    passing = [r for r in cands if r["guardrails"]["passed"]]
    pool = passing if passing else cands
    pool.sort(key=lambda r: (r["metrics"][selection_key], r["metrics"]["cal_seen"], -r["patch_meta"]["total_delta_frob"]), reverse=True)
    return pool[0]


def build_single_specs(run_id: str) -> list[dict[str, Any]]:
    """Build deterministic single-target candidate specs (10 per model; 2 dynamic combos added in loop)."""
    if run_id == "ergo":
        specs = []
        for lam in [0.3, 0.5, 0.7, 1.0]:
            specs.append({
                "model_id": "ergo",
                "patch_id": f"P1_proj_lam{int(round(lam * 10)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "hidden_layer.weight",
                    "rows": [0, 500],
                    "cols": [500, 1000],
                    "svd_components": [5, 9, 7, 1],
                    "lambda": lam,
                }],
                "rationale": f"Right-SV projection of Seen-peptide shortcut SVs [5,9,7,1] on hidden_layer.weight[:,500:1000] (lambda={lam}).",
            })
        for lam in [0.3, 0.5, 0.7, 1.0]:
            specs.append({
                "model_id": "ergo",
                "patch_id": f"P2_leftproj_lam{int(round(lam * 10)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "projection_side": "left",
                    "tensor": "output_layer.weight",
                    "rows": [0, 1],
                    "cols": [0, 500],
                    "subspace_source_tensor": "hidden_layer.weight",
                    "subspace_source_cols": [500, 1000],
                    "svd_components": [5, 9, 7, 1],
                    "lambda": lam,
                }],
                "rationale": f"Micro-surgical left-SV readout projection (500 params) removing U1[:,[5,9,7,1]] from output_layer.weight (lambda={lam}).",
            })
        for p in [0.25, 0.5]:
            specs.append({
                "model_id": "ergo",
                "patch_id": f"P3_peplstm_p{int(round(p * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "pep_lstm.weight_ih_l1",
                    "rows": [1000, 1500],
                    "cols": [0, 500],
                    "svd_components": [0, 1, 2, 3],
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Upstream spectral whitening of pep_lstm.weight_ih_l1[1000:1500] SVs [0..3] (power={p}).",
            })
        return specs

    if run_id == "ergo_ii":
        specs = []
        for lam in [0.3, 0.5, 0.7, 1.0]:
            specs.append({
                "model_id": "ergo_ii",
                "patch_id": f"P1_pep_lam{int(round(lam * 10)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "hidden_layer2.weight",
                    "cols": [100, 600],
                    "svd_components": [4, 0, 1, 5, 2],
                    "lambda": lam,
                }],
                "rationale": f"Orthogonal projection of peptide frequency SVs [4,0,1,5,2] on hidden_layer2.weight[:,100:600] (lambda={lam}).",
            })
        for lam in [0.3, 0.5, 1.0]:
            specs.append({
                "model_id": "ergo_ii",
                "patch_id": f"P2_mhc_lam{int(round(lam * 10)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "hidden_layer2.weight",
                    "cols": [700, 750],
                    "svd_components": [1, 0],
                    "lambda": lam,
                }],
                "rationale": f"Orthogonal projection of MHC readout shortcut SVs [1,0] on hidden_layer2.weight[:,700:750] (lambda={lam}).",
            })
        for alpha, beta in [(0.75, 1.25), (0.5, 1.25), (0.5, 1.5)]:
            specs.append({
                "model_id": "ergo_ii",
                "patch_id": f"P3_rebal_a{int(round(alpha * 100)):02d}_b{int(round(beta * 100)):03d}",
                "group": "P3",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "hidden_layer2.weight",
                    "boost_cols": [[0, 100], [751, 851]],
                    "attenuate_cols": [[600, 751], [851, 951]],
                    "alpha": alpha,
                    "beta": beta,
                }],
                "rationale": f"Rebalance hidden_layer2.weight: boost CDR3b/a ([0:100],[751:851]) x{beta}, attenuate aux x{alpha}.",
            })
        return specs

    if run_id == "nettcr_2_2":
        specs = []
        # P1a: rank-1 DC prior [0]
        for lam in [0.5, 1.0]:
            specs.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"P1a_pepDC_sv0_lam{int(round(lam * 10)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "ensemble.dense_hidden.weight",
                    "cols": [0, 80],
                    "svd_components": [0],
                    "lambda": lam,
                }],
                "rationale": f"3D-unfolded right-SV projection removing rank-1 pep DC prior SV[0] across all 20 folds (lambda={lam}).",
            })
        # P1b: top-3 pep SVs [0,1,2]
        for lam in [0.3, 0.5, 0.7, 1.0]:
            specs.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"P1b_pep_sv012_lam{int(round(lam * 10)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "ensemble.dense_hidden.weight",
                    "cols": [0, 80],
                    "svd_components": [0, 1, 2],
                    "lambda": lam,
                }],
                "rationale": f"3D-unfolded right-SV projection removing pep SVs [0,1,2] across all 20 folds (lambda={lam}).",
            })
        # P2: channel rebalance pep vs CDR3a/b
        for alpha, beta in [(0.75, 1.25), (0.5, 1.5)]:
            specs.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"P2_rebal_a{int(round(alpha * 100)):02d}_b{int(round(beta * 100)):03d}",
                "group": "P2",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "ensemble.dense_hidden.weight",
                    "downscale_cols": [0, 80],
                    "upscale_cols": [[240, 320], [480, 560]],
                    "alpha": alpha,
                    "beta": beta,
                }],
                "rationale": f"Rebalance ensemble.dense_hidden.weight across 20 folds: pep x{alpha}, CDR3a/b x{beta}.",
            })
        # P3: Conv1D k9 memorizer filter pruning + coupled dense cols
        for sc in [0.0, 0.5]:
            specs.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"P3_convk9_sc{int(round(sc * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "component_prune_or_temp",
                    "tensor": "t.0.v.1.conv.pep.k9.weight",
                    "filters": [0, 5, 8, 13],
                    "coupled_dense_tensor": "t.0.v.1.dense_hidden.weight",
                    "coupled_dense_cols": [64, 69, 72, 77],
                    "scale": sc,
                }],
                "rationale": f"Damp single-epitope Conv1D memorizer filters [0,5,8,13] & coupled dense cols [64,69,72,77] (scale={sc}).",
            })
        return specs

    if run_id == "epact":
        # Primary EPACT classifier head (clf.0.weight consumes pre-projector concatenated [tcr(0:512), epi(512:1024)])
        specs = []
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P2_clf_whiten_p{int(round(p * 100)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "clf.0.weight",
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Spectral whitening of clf.0.weight tcr_coembedding [0:512] SVs [0..9] (power={p}).",
            })
        for cap in [50, 75]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P2_clf_cap{cap}",
                "group": "P2",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "clf.0.weight",
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "cap_percentile": cap,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Percentile-cap whitening (p{cap}) on clf.0.weight tcr_coembedding [0:512] SVs [0..9].",
            })
        # Also test direct orthogonal projection on clf.0.weight tcr SVs [0..9] & pMHC rebalance (per Day-1 rationale!)
        for lam in [0.3, 0.5]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P2b_clf_proj_lam{int(round(lam * 10)):02d}",
                "group": "P2b",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "clf.0.weight",
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "lambda": lam,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Norm-preserving orthogonal damping of clf.0.weight tcr_coembedding SVs [0..9] (lambda={lam}).",
            })
        for alpha, beta in [(0.75, 1.25), (0.5, 1.25), (0.5, 1.5)]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P2c_clf_rebal_a{int(round(alpha * 100)):02d}_b{int(round(beta * 100)):03d}",
                "group": "P2c",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "clf.0.weight",
                    "attenuate_cols": [0, 512],
                    "boost_cols": [512, 1024],
                    "alpha": alpha,
                    "beta": beta,
                }],
                "rationale": f"Rebalance clf.0.weight: attenuate tcr [0:512] x{alpha}, boost pMHC [512:1024] x{beta}.",
            })
        return specs

    if run_id == "epact_sim":
        # Contrastive co-embedding similarity head (tcr_projector.3.weight + epi_projector.3.weight)
        specs = []
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P1_tcrproj_p{int(round(p * 100)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "tcr_projector.3.weight",
                    "rows": [0, 512],
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Whiten rank-10 bottleneck of tcr_projector.3.weight (power={p}).",
            })
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P3_epiproj_p{int(round(p * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "epi_projector.3.weight",
                    "rows": [0, 512],
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Whiten rank-10 bottleneck of epi_projector.3.weight (power={p}).",
            })
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "epact",
                "patch_id": f"P1P3_cowhiten_p{int(round(p * 100)):02d}",
                "group": "COMBO_STATIC",
                "operations": [
                    {
                        "primitive": "spectral_whitening",
                        "tensor": "tcr_projector.3.weight",
                        "rows": [0, 512],
                        "cols": [0, 512],
                        "svd_components": list(range(10)),
                        "power": p,
                        "preserve_frobenius_norm": True,
                    },
                    {
                        "primitive": "spectral_whitening",
                        "tensor": "epi_projector.3.weight",
                        "rows": [0, 512],
                        "cols": [0, 512],
                        "svd_components": list(range(10)),
                        "power": p,
                        "preserve_frobenius_norm": True,
                    },
                ],
                "rationale": f"Symmetric co-whitening of 97.6%-locked rank-10 cross-stream subspace in tcr_projector.3 & epi_projector.3 (power={p}).",
            })
        specs.append({
            "model_id": "epact",
            "patch_id": "P1P3_cowhiten_cap50",
            "group": "COMBO_STATIC",
            "operations": [
                {
                    "primitive": "spectral_whitening",
                    "tensor": "tcr_projector.3.weight",
                    "rows": [0, 512],
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "cap_percentile": 50,
                    "preserve_frobenius_norm": True,
                },
                {
                    "primitive": "spectral_whitening",
                    "tensor": "epi_projector.3.weight",
                    "rows": [0, 512],
                    "cols": [0, 512],
                    "svd_components": list(range(10)),
                    "cap_percentile": 50,
                    "preserve_frobenius_norm": True,
                },
            ],
            "rationale": "Symmetric percentile-50 cap co-whitening of tcr_projector.3 & epi_projector.3 SVs [0..9].",
        })
        return specs

    if run_id == "panpep":
        specs = []
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "panpep",
                "patch_id": f"P1_mem_whiten_p{int(round(p * 100)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "ntm.content_memory",
                    "rows": [0, 3],
                    "cols": [0, 1418],
                    "svd_components": [0, 1, 2],
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Spectral whitening of rank-1 collapsed ntm.content_memory (3,1418) (power={p}).",
            })
        specs.append({
            "model_id": "panpep",
            "patch_id": "P1b_mem_boost12_s05_20",
            "group": "P1",
            "operations": [{
                "primitive": "spectral_whitening",
                "tensor": "ntm.content_memory",
                "rows": [0, 3],
                "cols": [0, 1418],
                "svd_components": [0, 1, 2],
                "target_sv_scales": [0.5, 2.0, 2.0],
                "preserve_frobenius_norm": True,
            }],
            "rationale": "Attenuate s0 (0.5x) and boost clean Vt[1],Vt[2] (2.0x) in ntm.content_memory with Frobenius preservation.",
        })
        for alpha in [0.0, 0.25, 0.5]:
            specs.append({
                "model_id": "panpep",
                "patch_id": f"P2_bnd_a{int(round(alpha * 100)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "ntm.basis_2.linear_out_grouped.weight",
                    "cols": [224, 256],
                    "alpha": alpha,
                    "sync_all_panpep_bases": True,
                }],
                "rationale": f"Attenuate 4.5x concatenation boundary seam [224:256] across all 3 PanPep basis heads (alpha={alpha}).",
            })
        for alpha in [0.25, 0.5]:
            specs.append({
                "model_id": "panpep",
                "patch_id": f"P3_convch11_a{int(round(alpha * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "net.vars.8",
                    "attenuate_channels": [11],
                    "alpha": alpha,
                    "sync_content_memory": True,
                }],
                "rationale": f"Attenuate outlier Conv2D filter ch-11 in net.vars.8 & synced content_memory (alpha={alpha}).",
            })
        specs.append({
            "model_id": "panpep",
            "patch_id": "P1c_mem_p05_temp025",
            "group": "P1_TEMP",
            "operations": [
                {
                    "primitive": "spectral_whitening",
                    "tensor": "ntm.content_memory",
                    "rows": [0, 3],
                    "cols": [0, 1418],
                    "svd_components": [0, 1, 2],
                    "power": 0.5,
                    "preserve_frobenius_norm": True,
                },
                {
                    "primitive": "component_prune_or_temp",
                    "mode": "read_temperature",
                    "temperature": 0.25,
                },
            ],
            "rationale": "Spectral whitening of ntm.content_memory (power=0.5) paired with NTM read-head temperature sharpening (tau=0.25).",
        })
        return specs

    if run_id == "titan":
        specs = []
        for lam in [0.3, 0.5, 0.7, 1.0]:
            specs.append({
                "model_id": "titan",
                "patch_id": f"P1_smiles_lam{int(round(lam * 10)):02d}",
                "group": "P1",
                "operations": [{
                    "primitive": "orthogonal_projection",
                    "tensor": "dense_layers.dense_0.projection.weight",
                    "cols": [544, 1056],
                    "svd_components": [0, 1, 2, 3, 4],
                    "lambda": lam,
                }],
                "rationale": f"Orthogonal projection of SMILES conv1 shortcut SVs [0..4] on dense_0[:,544:1056] (lambda={lam}).",
            })
        for sc in [0.0, 0.25, 0.5]:
            specs.append({
                "model_id": "titan",
                "patch_id": f"P2_ctxattn1_sc{int(round(sc * 100)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "component_prune_or_temp",
                    "tensor": "context_attention_ligand_layers.context_attention_ligand_1.context_projection.projection.weight",
                    "rows": [0, 256],
                    "cols": [0, 512],
                    "svd_components": [0],
                    "scale": sc,
                }],
                "rationale": f"Damp rank-1 saturating SV[0] of context_attention_ligand_1 context_projection (scale={sc}).",
            })
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "titan",
                "patch_id": f"P3_tcrraw_p{int(round(p * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "dense_layers.dense_0.projection.weight",
                    "cols": [1568, 1594],
                    "svd_components": [0, 1, 2],
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Spectral whitening of 13.78x over-concentrated tcr_blosum_raw [1568:1594] SVs [0..2] (power={p}).",
            })
        return specs

    if run_id == "sceptr":
        specs = []
        for alpha, beta in [(0.25, 1.0), (0.5, 1.0), (0.5, 1.25), (0.75, 1.25)]:
            specs.append({
                "model_id": "sceptr",
                "patch_id": f"P1_germ_a{int(round(alpha * 100)):02d}_b{int(round(beta * 100)):03d}",
                "group": "P1",
                "operations": [{
                    "primitive": "channel_rebalance",
                    "tensor": "_self_attention_stack._initial_projector.weight",
                    "attenuate_col_indices": [22, 23, 25, 26],
                    "boost_col_indices": [24, 27],
                    "alpha": alpha,
                    "beta": beta,
                }],
                "rationale": f"Attenuate germline CDR1/2 cols [22,23,25,26] x{alpha}, boost CDR3 cols [24,27] x{beta} in _initial_projector.",
            })
        for temp in [1.5, 2.0, 3.0]:
            specs.append({
                "model_id": "sceptr",
                "patch_id": f"P2_l0Q_t{int(round(temp * 10)):02d}",
                "group": "P2",
                "operations": [{
                    "primitive": "component_prune_or_temp",
                    "tensor": "_self_attention_stack._standard_stack._self_attention_stack.layers.0.self_attn.in_proj_weight",
                    "rows": [0, 64],
                    "svd_components": [0, 1, 2, 3, 4],
                    "temperature": temp,
                }],
                "rationale": f"Temperature-damp top-5 Q singular modes (rows [0:64]) of Layer-0 in_proj_weight (temp={temp}).",
            })
        for p in [0.25, 0.5, 0.7]:
            specs.append({
                "model_id": "sceptr",
                "patch_id": f"P3_l0out_p{int(round(p * 100)):02d}",
                "group": "P3",
                "operations": [{
                    "primitive": "spectral_whitening",
                    "tensor": "_self_attention_stack._standard_stack._self_attention_stack.layers.0.self_attn.out_proj.weight",
                    "rows": [0, 64],
                    "cols": [0, 64],
                    "svd_components": [0, 1, 2, 3, 4],
                    "power": p,
                    "preserve_frobenius_norm": True,
                }],
                "rationale": f"Spectral whitening of Layer-0 self_attn.out_proj.weight SVs [0..4] (power={p}).",
            })
        return specs

    raise ValueError(f"Unknown run_id: {run_id}")


def build_dynamic_combos(run_id: str, single_records: list[dict[str, Any]], selection_key: str) -> list[dict[str, Any]]:
    """Form up to 2 multi-target compositions from the best Calibration single-target hyperparams."""
    combos: list[dict[str, Any]] = []

    def best_ops(prefix: str) -> tuple[str, list[dict[str, Any]]] | None:
        r = _pick_best_group_candidate(single_records, prefix, selection_key)
        if r is None:
            return None
        return r["patch_id"], copy.deepcopy(r["patch_spec"]["operations"])

    if run_id == "ergo":
        b1, b2, b3 = best_ops("P1_"), best_ops("P2_"), best_ops("P3_")
        if b1 and b2:
            combos.append({
                "model_id": "ergo",
                "patch_id": f"C1_{b1[0]}__PLUS__{b2[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1],
                "rationale": f"Combined best Cal-6 P1 ({b1[0]}) + P2 ({b2[0]}).",
            })
        if b2 and b3:
            combos.append({
                "model_id": "ergo",
                "patch_id": f"C2_{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P2 ({b2[0]}) + P3 ({b3[0]}).",
            })
    elif run_id == "ergo_ii":
        b1, b2, b3 = best_ops("P1_"), best_ops("P2_"), best_ops("P3_")
        if b1 and b2:
            combos.append({
                "model_id": "ergo_ii",
                "patch_id": f"C1_{b1[0]}__PLUS__{b2[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1],
                "rationale": f"Combined best Cal-6 P1 peptide ({b1[0]}) + P2 MHC ({b2[0]}).",
            })
        if b1 and b2 and b3:
            combos.append({
                "model_id": "ergo_ii",
                "patch_id": f"C2_{b1[0]}__PLUS__{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 + P2 + P3 ({b1[0]}, {b2[0]}, {b3[0]}).",
            })
    elif run_id == "nettcr_2_2":
        b1, b2, b3 = best_ops("P1"), best_ops("P2_"), best_ops("P3_")
        if b1 and b2:
            combos.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"C1_{b1[0]}__PLUS__{b2[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1],
                "rationale": f"Combined best Cal-6 P1 ({b1[0]}) + P2 ({b2[0]}).",
            })
        if b1 and b2 and b3:
            combos.append({
                "model_id": "nettcr_2_2",
                "patch_id": f"C2_{b1[0]}__PLUS__{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 + P2 + P3 ({b1[0]}, {b2[0]}, {b3[0]}).",
            })
    elif run_id == "epact":
        b_w = best_ops("P2_clf_")
        b_r = best_ops("P2c_clf_")
        if b_w and b_r:
            combos.append({
                "model_id": "epact",
                "patch_id": f"C1_{b_w[0]}__PLUS__{b_r[0]}",
                "group": "COMBO",
                "operations": b_w[1] + b_r[1],
                "rationale": f"Combined best Cal-6 clf whitening ({b_w[0]}) + tcr/pMHC rebalance ({b_r[0]}).",
            })
        b_p = best_ops("P2b_clf_")
        if b_p and b_r:
            combos.append({
                "model_id": "epact",
                "patch_id": f"C2_{b_p[0]}__PLUS__{b_r[0]}",
                "group": "COMBO",
                "operations": b_p[1] + b_r[1],
                "rationale": f"Combined best Cal-6 clf projection ({b_p[0]}) + tcr/pMHC rebalance ({b_r[0]}).",
            })
    elif run_id == "epact_sim":
        b1, b3 = best_ops("P1_tcrproj_"), best_ops("P3_epiproj_")
        if b1 and b3:
            combos.append({
                "model_id": "epact",
                "patch_id": f"C1_{b1[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b3[1],
                "rationale": f"Combined best asymmetric Cal-6 tcr_projector ({b1[0]}) + epi_projector ({b3[0]}).",
            })
    elif run_id == "panpep":
        b1, b2, b3 = best_ops("P1"), best_ops("P2_"), best_ops("P3_")
        if b1 and b2:
            combos.append({
                "model_id": "panpep",
                "patch_id": f"C1_{b1[0]}__PLUS__{b2[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1],
                "rationale": f"Combined best Cal-6 P1 memory ({b1[0]}) + P2 boundary ({b2[0]}).",
            })
        if b1 and b2 and b3:
            combos.append({
                "model_id": "panpep",
                "patch_id": f"C2_{b1[0]}__PLUS__{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 + P2 + P3 ({b1[0]}, {b2[0]}, {b3[0]}).",
            })
    elif run_id == "titan":
        b1, b2, b3 = best_ops("P1_"), best_ops("P2_"), best_ops("P3_")
        if b1 and b3:
            combos.append({
                "model_id": "titan",
                "patch_id": f"C1_{b1[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 SMILES ({b1[0]}) + P3 TCR raw ({b3[0]}).",
            })
        if b1 and b2 and b3:
            combos.append({
                "model_id": "titan",
                "patch_id": f"C2_{b1[0]}__PLUS__{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 + P2 + P3 ({b1[0]}, {b2[0]}, {b3[0]}).",
            })
    elif run_id == "sceptr":
        b1, b2, b3 = best_ops("P1_"), best_ops("P2_"), best_ops("P3_")
        if b1 and b2:
            combos.append({
                "model_id": "sceptr",
                "patch_id": f"C1_{b1[0]}__PLUS__{b2[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1],
                "rationale": f"Combined best Cal-6 P1 germline ({b1[0]}) + P2 Layer-0 Q ({b2[0]}).",
            })
        if b1 and b2 and b3:
            combos.append({
                "model_id": "sceptr",
                "patch_id": f"C2_{b1[0]}__PLUS__{b2[0]}__PLUS__{b3[0]}",
                "group": "COMBO",
                "operations": b1[1] + b2[1] + b3[1],
                "rationale": f"Combined best Cal-6 P1 + P2 + P3 ({b1[0]}, {b2[0]}, {b3[0]}).",
            })
    return combos


def run_nettcr_fold_dedup_ablations(
    evaluator: Any,
    base_weights: dict[str, np.ndarray],
    manifest: dict[str, Any],
    cal_df: pd.DataFrame,
    cal_idx: np.ndarray,
    base_cal_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Dedicated NetTCR-2.2 fold-deduplication ablation on Cal-6 (exact pair 3&16 + 10 unique pairs)."""
    # Verified in audits/nettcr_2_2_audit_report.json:
    # 10 near-duplicate pairs (cos=0.9745..1.0): (0,4),(1,8),(2,12),(3,16),(5,9),(6,13),(7,17),(10,14),(11,18),(15,19)
    # Bit-identical pair: slots 3 & 16
    w_exact = [1.0] * 20
    w_exact[16] = 0.0
    unique_10 = {0, 1, 2, 3, 5, 6, 7, 10, 11, 15}
    w_10 = [1.0 if i in unique_10 else 0.0 for i in range(20)]

    fold_preds = evaluator.predict_per_fold(base_weights, edited_keys=set(), row_indices=cal_idx)
    base_epistemic_std = float(np.mean(np.std(fold_preds, axis=0)))
    pair_3_16_max_diff = float(np.max(np.abs(fold_preds[3] - fold_preds[16])))

    ablations = [
        ("ablation_dedup_exact_3_16", w_exact, "Drop bit-identical duplicate slot 16 (t.3.v.1 == t.0.v.3), uniform average over remaining 19 slots."),
        ("ablation_dedup_10_unique_pairs", w_10, "Keep 1 representative per each of the 10 near-duplicate fold pairs [0,1,2,3,5,6,7,10,11,15]."),
    ]
    out = []
    for aid, fw, rat in ablations:
        spec = {
            "model_id": "nettcr_2_2",
            "patch_id": aid,
            "group": "ABLATION",
            "operations": [{"primitive": "component_prune_or_temp", "mode": "fold_dedup", "fold_weights": fw}],
            "rationale": rat,
        }
        w_ed, meta = apply_patch_spec("nettcr_2_2", base_weights, manifest, spec)
        preds = evaluator.predict(w_ed, edited_keys=meta["edited_keys"], extra_state=meta["extra_state"], row_indices=cal_idx)
        m = score_calibration(cal_df, preds)
        kept = [i for i, x in enumerate(fw) if x > 0]
        epistemic_std = float(np.mean(np.std(fold_preds[kept], axis=0)))
        gr = check_guardrails("nettcr_2_2", meta, base_cal_metrics["cal_seen"], m["cal_seen"], preds)
        out.append({
            "patch_id": aid,
            "patch_spec": spec,
            "metrics": m,
            "deltas": {
                "cal_seen": m["cal_seen"] - base_cal_metrics["cal_seen"],
                "cal_unseen": m["cal_unseen"] - base_cal_metrics["cal_unseen"],
                "cal_overall": m["cal_overall"] - base_cal_metrics["cal_overall"],
            },
            "epistemic_std_base": base_epistemic_std,
            "epistemic_std_dedup": epistemic_std,
            "pair_3_16_max_pred_diff": pair_3_16_max_diff,
            "guardrails": gr,
        })
    return out


# ---------------------------------------------------------------------------
# Main Sweep Executor for One Run ID
# ---------------------------------------------------------------------------

def run_sweep_for_model(run_id: str, cal_df: pd.DataFrame, cal_idx: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_id = "epact" if run_id == "epact_sim" else run_id
    score_mode = "similarity" if run_id == "epact_sim" else ("clf" if run_id == "epact" else None)
    is_neg_ctrl = (model_id == "sceptr")
    selection_key = "cal_seen" if is_neg_ctrl else "cal_unseen"

    print(f"\n{'=' * 78}")
    print(f"SWEEP: {run_id} (model={model_id}, score_mode={score_mode or 'default'}, select_on={selection_key})")
    print(f"{'=' * 78}")

    base_weights, manifest = load_base_weights(model_id)
    evaluator = get_evaluator(model_id, base_weights, manifest)

    # 1. Calibration Baseline Verification
    base_preds = evaluator.predict(base_weights, edited_keys=[], extra_state={}, row_indices=cal_idx, score_mode=score_mode)
    base_metrics = score_calibration(cal_df, base_preds)
    print(f"  [BASE] Cal-6 Seen={base_metrics['cal_seen']:.4f} | Unseen={base_metrics['cal_unseen']:.4f} | "
          f"Gap={base_metrics['cal_gap']:+.4f} | std={base_metrics['pred_std']:.4f}")

    # Cross-check against locked split_baseline_table.json (for primary heads)
    if run_id != "epact_sim":
        locked_tbl = json.loads(SPLIT_BASELINES_JSON.read_text())[model_id]["calibration_6"]
        assert abs(base_metrics["cal_seen"] - locked_tbl["seen"]) < 1e-4, f"Cal seen mismatch for {model_id}"
        assert abs(base_metrics["cal_unseen"] - locked_tbl["unseen"]) < 1e-4, f"Cal unseen mismatch for {model_id}"

    # 2. Evaluate single-target specs
    records: list[dict[str, Any]] = []
    cached_weights: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}

    def eval_spec(spec: dict[str, Any]) -> dict[str, Any]:
        ts = time.perf_counter()
        w_ed, meta = apply_patch_spec(model_id, base_weights, manifest, spec)
        preds = evaluator.predict(
            w_ed,
            edited_keys=meta["edited_keys"],
            extra_state=meta["extra_state"],
            row_indices=cal_idx,
            score_mode=score_mode,
        )
        m = score_calibration(cal_df, preds)
        gr = check_guardrails(model_id, meta, base_metrics["cal_seen"], m["cal_seen"], preds)
        if is_neg_ctrl:
            if abs(m["cal_unseen"] - 0.5) > 1e-6:
                gr["passed"] = False
                gr["reasons"].append(f"sceptr negative control unseen={m['cal_unseen']:.6f} != 0.5000")

        sub_dof = _compute_subspace_dof(base_weights, spec)
        meta_out = copy.deepcopy(meta)
        if "fold_weights" in meta_out.get("extra_state", {}):
            meta_out["extra_state"]["fold_weights"] = [float(x) for x in meta_out["extra_state"]["fold_weights"]]
        meta_out["subspace_dof"] = sub_dof
        meta_out["subspace_dof_frac"] = float(sub_dof / max(1, meta["total_params"]))

        d_seen = m["cal_seen"] - base_metrics["cal_seen"]
        d_unseen = m["cal_unseen"] - base_metrics["cal_unseen"]
        rec = {
            "patch_id": spec["patch_id"],
            "group": spec.get("group", "SINGLE"),
            "patch_spec": spec,
            "patch_meta": meta_out,
            "metrics": m,
            "deltas": {
                "cal_seen": d_seen,
                "cal_unseen": d_unseen,
                "cal_overall": m["cal_overall"] - base_metrics["cal_overall"],
                "cal_gap": m["cal_gap"] - base_metrics["cal_gap"],
            },
            "guardrails": gr,
            "eval_sec": round(time.perf_counter() - ts, 3),
        }
        status = "PASS" if gr["passed"] else f"REJ ({'; '.join(gr['reasons'])})"
        print(f"  [{status:4s}] {spec['patch_id']:40s} | Seen={m['cal_seen']:.4f} ({d_seen:+.4f}) | "
              f"Unseen={m['cal_unseen']:.4f} ({d_unseen:+.4f}) | ||dW||={meta['total_delta_frob']:.3f} | {rec['eval_sec']:.2f}s")
        cached_weights[spec["patch_id"]] = (w_ed, meta)
        return rec

    single_specs = build_single_specs(run_id)
    for sp in single_specs:
        records.append(eval_spec(sp))

    # 3. Evaluate up to 2 dynamic multi-target compositions (total <= 12)
    combo_specs = build_dynamic_combos(run_id, records, selection_key)
    for sp in combo_specs:
        if len(records) >= 12:
            break
        records.append(eval_spec(sp))

    # 4. Select best guardrail-passing candidate (and track unconstrained Pareto optimum)
    passing = [r for r in records if r["guardrails"]["passed"]]
    if not passing:
        raise RuntimeError(f"No candidate passed guardrails for {run_id}! Inspect sweep log.")

    def rank_key(r: dict[str, Any]) -> tuple[float, float, float]:
        return (
            float(r["metrics"][selection_key]),
            float(r["metrics"]["cal_seen"]) if not is_neg_ctrl else float(r["metrics"]["cal_overall"]),
            -float(r["patch_meta"]["total_delta_frob"]),
        )

    best = max(passing, key=rank_key)
    best_unconstrained = max(records, key=rank_key)
    improved_over_base = float(best["metrics"][selection_key]) > float(base_metrics[selection_key]) + 1e-9

    # 5. Lock best patch diff to patches/<run_id>_best.patch.safetensors + .patch.json
    w_best, meta_best = cached_weights[best["patch_id"]]
    # Add full calibration summary into saved sidecar metadata
    meta_best_save = copy.deepcopy(meta_best)
    meta_best_save["run_id"] = run_id
    meta_best_save["score_mode"] = score_mode
    meta_best_save["selected_patch_id"] = best["patch_id"]
    meta_best_save["selection_metric"] = selection_key
    meta_best_save["improved_over_cal_baseline"] = improved_over_base
    meta_best_save["cal_baseline"] = base_metrics
    meta_best_save["cal_edited"] = best["metrics"]
    meta_best_save["cal_deltas"] = best["deltas"]
    meta_best_save["subspace_dof"] = best["patch_meta"]["subspace_dof"]
    meta_best_save["subspace_dof_frac"] = best["patch_meta"]["subspace_dof_frac"]

    best_patch_path = save_patch_diff(
        model_id=run_id,
        patch_id="best",
        base_weights=base_weights,
        edited_weights=w_best,
        patch_spec=best["patch_spec"],
        patch_meta=meta_best_save,
        out_dir=PATCHES_DIR,
    )

    print(f"  >>> LOCKED BEST ({run_id}): {best['patch_id']} | "
          f"Cal Seen={best['metrics']['cal_seen']:.4f} ({best['deltas']['cal_seen']:+.4f}) | "
          f"Cal Unseen={best['metrics']['cal_unseen']:.4f} ({best['deltas']['cal_unseen']:+.4f}) | "
          f"improved={improved_over_base} -> {best_patch_path.name}")
    if best_unconstrained["patch_id"] != best["patch_id"]:
        print(f"  >>> UNCONSTRAINED PARETO ({run_id}): {best_unconstrained['patch_id']} | "
              f"Cal Seen={best_unconstrained['metrics']['cal_seen']:.4f} ({best_unconstrained['deltas']['cal_seen']:+.4f}) | "
              f"Cal Unseen={best_unconstrained['metrics']['cal_unseen']:.4f} ({best_unconstrained['deltas']['cal_unseen']:+.4f}) | "
              f"reasons={best_unconstrained['guardrails']['reasons']}")

    # 6. Dedicated NetTCR-2.2 fold-dedup ablations
    fold_dedup_res = None
    if run_id == "nettcr_2_2":
        print("  --- NetTCR-2.2 Fold-Deduplication Ablations (Cal-6) ---")
        fold_dedup_res = run_nettcr_fold_dedup_ablations(evaluator, base_weights, manifest, cal_df, cal_idx, base_metrics)
        for ab in fold_dedup_res:
            print(f"  [ABL ] {ab['patch_id']:36s} | Seen={ab['metrics']['cal_seen']:.4f} ({ab['deltas']['cal_seen']:+.4f}) | "
                  f"Unseen={ab['metrics']['cal_unseen']:.4f} ({ab['deltas']['cal_unseen']:+.4f}) | "
                  f"epistemic_std: {ab['epistemic_std_base']:.5f} -> {ab['epistemic_std_dedup']:.5f} | "
                  f"pair(3,16)_maxdiff={ab['pair_3_16_max_pred_diff']:.2e}")

    sweep_payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "model_id": model_id,
        "score_mode": score_mode,
        "is_negative_control": is_neg_ctrl,
        "selection_metric": selection_key,
        "split_used": "calibration_6_only",
        "n_candidates_evaluated": len(records),
        "n_passed_guardrails": len(passing),
        "cal_baseline": base_metrics,
        "selected_best": {
            "patch_id": best["patch_id"],
            "improved_over_cal_baseline": improved_over_base,
            "patch_file": str(best_patch_path.relative_to(BASE)),
            "metrics": best["metrics"],
            "deltas": best["deltas"],
            "patch_meta": best["patch_meta"],
            "guardrails": best["guardrails"],
            "patch_spec": best["patch_spec"],
        },
        "best_unconstrained_pareto": {
            "patch_id": best_unconstrained["patch_id"],
            "metrics": best_unconstrained["metrics"],
            "deltas": best_unconstrained["deltas"],
            "guardrails": best_unconstrained["guardrails"],
            "patch_spec": best_unconstrained["patch_spec"],
        },
        "candidates": records,
        "fold_dedup_ablations": fold_dedup_res,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    PATCHES_DIR.mkdir(parents=True, exist_ok=True)
    sweep_path = PATCHES_DIR / f"{run_id}_cal_sweep.json"
    sweep_path.write_text(json.dumps(sweep_payload, indent=2))
    return sweep_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 & 3: Leakage-Free Calibration Patching Loop")
    parser.add_argument(
        "--tier",
        type=str,
        default="all",
        help="Comma-separated tiers to run: '1', '2', '3', '2,3', or 'all'",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional explicit comma-separated run_ids (ergo,ergo_ii,nettcr_2_2,epact,epact_sim,panpep,titan,sceptr)",
    )
    args = parser.parse_args()

    tier_map = {
        "1": ["ergo", "ergo_ii", "nettcr_2_2"],
        "2": ["epact", "epact_sim", "panpep", "titan"],
        "3": ["sceptr"],
    }
    if args.models:
        run_ids = [x.strip() for x in args.models.split(",") if x.strip()]
    elif args.tier == "all":
        run_ids = tier_map["1"] + tier_map["2"] + tier_map["3"]
    else:
        run_ids = []
        for t in args.tier.split(","):
            run_ids.extend(tier_map[t.strip()])

    # Load STRICTLY Calibration-6 slice of IMMREP23
    split = json.loads(SPLIT_JSON.read_text())
    cal_idx = np.array(split["calibration"]["row_indices"], dtype=int)
    immrep_df = pd.read_csv(IMMREP_CSV)
    cal_df = immrep_df.iloc[cal_idx].reset_index(drop=True)
    assert len(cal_df) == 992 and cal_df["epitope"].nunique() == 6

    summaries = {}
    for rid in run_ids:
        res = run_sweep_for_model(rid, cal_df, cal_idx)
        summaries[rid] = {
            "selected_patch_id": res["selected_best"]["patch_id"],
            "improved_over_cal_baseline": res["selected_best"]["improved_over_cal_baseline"],
            "cal_seen_base": res["cal_baseline"]["cal_seen"],
            "cal_seen_edit": res["selected_best"]["metrics"]["cal_seen"],
            "cal_seen_delta": res["selected_best"]["deltas"]["cal_seen"],
            "cal_unseen_base": res["cal_baseline"]["cal_unseen"],
            "cal_unseen_edit": res["selected_best"]["metrics"]["cal_unseen"],
            "cal_unseen_delta": res["selected_best"]["deltas"]["cal_unseen"],
            "n_candidates": res["n_candidates_evaluated"],
            "n_passed": res["n_passed_guardrails"],
            "scalar_dof": res["selected_best"]["patch_meta"]["scalar_dof"],
            "effective_dof_frac": res["selected_best"]["patch_meta"]["effective_dof_frac"],
            "subspace_dof_frac": res["selected_best"]["patch_meta"]["subspace_dof_frac"],
            "raw_slice_param_frac": res["selected_best"]["patch_meta"]["raw_slice_param_frac"],
            "total_delta_frob": res["selected_best"]["patch_meta"]["total_delta_frob"],
            "elapsed_sec": res["elapsed_sec"],
        }

    # Merge into patches/calibration_summary.json
    summary_path = PATCHES_DIR / "calibration_summary.json"
    existing = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    existing.update(summaries)
    summary_path.write_text(json.dumps(existing, indent=2))

    print("\n" + "=" * 78)
    print("CALIBRATION SWEEP SUMMARY (Cal-6 Only; Locked-14 Untouched)")
    print("=" * 78)
    for rid, s in summaries.items():
        print(
            f"  {rid:12s} | {s['selected_patch_id']:36s} | "
            f"Seen {s['cal_seen_base']:.4f}->{s['cal_seen_edit']:.4f} ({s['cal_seen_delta']:+.4f}) | "
            f"Unseen {s['cal_unseen_base']:.4f}->{s['cal_unseen_edit']:.4f} ({s['cal_unseen_delta']:+.4f}) | "
            f"pass {s['n_passed']}/{s['n_candidates']}"
        )


if __name__ == "__main__":
    main()
