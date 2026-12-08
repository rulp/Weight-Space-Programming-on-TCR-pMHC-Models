"""Unified TCR-pMHC evaluation harness matching TCR_model_review.pdf (Liao et al., 2026).

Implements:
  - Standardized partial ROC-AUC up to 10% FPR (pAUC_0.1) per epitope and macro-averaged by group
    (TetTCR-SeqHD: Viral vs. T1D_Self; IMMREP23: Seen vs. Unseen; Fingerprinting: overall binary).
  - Fingerprinting quantitative metrics: global Spearman rho, per-TCR Spearman rho (with explicit
    TCR21 & R5-mutant tracking), and 9x20 per-TCR binding-fingerprint heatmap arrays (.npy).
  - Paired bootstrap 95% confidence intervals (for Day 2 Baseline vs. WSP-Edited deltas).
  - Locked baseline prediction & summary JSON persistence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}


def compute_pauc01(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.1) -> float:
    """Compute McClish-standardized partial ROC-AUC up to max_fpr (default 0.10).

    Returns NaN if y_true contains fewer than 2 unique classes or non-finite scores.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    valid = np.isfinite(y_score_arr)
    y_true_arr = y_true_arr[valid]
    y_score_arr = y_score_arr[valid]
    if y_true_arr.size == 0 or np.unique(y_true_arr).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true_arr, y_score_arr, max_fpr=max_fpr))


def evaluate_grouped_pauc01(
    df: pd.DataFrame,
    score_col: str = "score",
    label_col: str = "label",
    epitope_col: str = "epitope",
    group_col: str | None = "group",
    max_fpr: float = 0.1,
) -> dict[str, Any]:
    """Compute per-epitope pAUC_0.1 and macro-average across epitopes (overall and per group).

    Matches the evaluation protocol in TCR_model_review.pdf (Fig. 1a-b):
      - TetTCR-SeqHD groups: Viral vs. T1D_Self
      - IMMREP23 groups: Seen vs. Unseen
    """
    per_epitope_rows: list[dict[str, Any]] = []
    for epitope, sub in df.groupby(epitope_col, sort=True):
        pauc = compute_pauc01(sub[label_col].to_numpy(), sub[score_col].to_numpy(), max_fpr=max_fpr)
        group_val = str(sub[group_col].iloc[0]) if (group_col and group_col in sub.columns) else "all"
        per_epitope_rows.append(
            {
                "epitope": str(epitope),
                "group": group_val,
                "pauc01": pauc,
                "n_pos": int((sub[label_col] == 1).sum()),
                "n_neg": int((sub[label_col] == 0).sum()),
                "n_total": int(len(sub)),
            }
        )

    ep_df = pd.DataFrame(per_epitope_rows)
    valid_all = ep_df["pauc01"].dropna()

    summary: dict[str, Any] = {
        "overall_macro_pauc01": float(valid_all.mean()) if len(valid_all) else float("nan"),
        "overall_median_pauc01": float(valid_all.median()) if len(valid_all) else float("nan"),
        "n_epitopes_valid": int(len(valid_all)),
        "n_epitopes_total": int(len(ep_df)),
        "groups": {},
        "per_epitope": per_epitope_rows,
    }

    if group_col and group_col in df.columns:
        for grp, gsub in ep_df.groupby("group", sort=True):
            vals = gsub["pauc01"].dropna()
            if len(vals):
                q25, q75 = np.percentile(vals, [25, 75])
                summary["groups"][str(grp)] = {
                    "macro_pauc01": float(vals.mean()),
                    "median_pauc01": float(vals.median()),
                    "iqr_pauc01": [float(q25), float(q75)],
                    "n_epitopes_valid": int(len(vals)),
                    "n_epitopes_total": int(len(gsub)),
                }
            else:
                summary["groups"][str(grp)] = {
                    "macro_pauc01": float("nan"),
                    "median_pauc01": float("nan"),
                    "iqr_pauc01": [float("nan"), float("nan")],
                    "n_epitopes_valid": 0,
                    "n_epitopes_total": int(len(gsub)),
                }

    return summary


def build_fingerprinting_heatmaps(
    df: pd.DataFrame,
    value_col: str = "score",
    tcr_col: str = "tcr_id",
    pos_col: str = "position",
    mut_aa_col: str = "mut_aa",
    n_positions: int = 9,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Construct (n_tcrs, n_positions, 20) heatmap tensor for YLQPRTFLL positional mutants.

    Position values are expected to be 1-indexed (1..9). Missing cells are filled with NaN.
    """
    tcrs = sorted(df[tcr_col].astype(str).unique().tolist())
    tcr_to_idx = {t: i for i, t in enumerate(tcrs)}
    heatmaps = np.full((len(tcrs), n_positions, len(AA_ALPHABET)), np.nan, dtype=np.float32)

    for row in df[[tcr_col, pos_col, mut_aa_col, value_col]].itertuples(index=False):
        tcr_id, pos, aa, val = row
        ti = tcr_to_idx.get(str(tcr_id))
        pi = int(pos) - 1 if pd.notna(pos) else -1
        ai = AA_TO_IDX.get(str(aa).upper())
        if ti is not None and 0 <= pi < n_positions and ai is not None and pd.notna(val):
            heatmaps[ti, pi, ai] = float(val)

    return heatmaps, tcrs, list(AA_ALPHABET)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    if x_arr.size < 3 or np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return float("nan"), float("nan")
    res = spearmanr(x_arr, y_arr)
    return float(res.statistic), float(res.pvalue)


def evaluate_fingerprinting(
    df: pd.DataFrame,
    score_col: str = "score",
    fc_col: str = "log2_fc",
    label_col: str = "label",
    tcr_col: str = "tcr_id",
    pos_col: str = "position",
    mut_aa_col: str = "mut_aa",
    heatmap_out_prefix: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate YLQPRTFLL single-AA mutant Fingerprinting predictions (Fig. 1c-h).

    Computes:
      - Overall binary pAUC_0.1 (if label_col is present)
      - Global Spearman rho & p-value (predicted score vs. experimental log2_fc)
      - Per-TCR Spearman rho & p-value across all TCRs (highlighting TCR21 & R5 mutants)
      - Optional saved (n_tcrs, 9, 20) heatmap .npy + metadata JSON
    """
    overall_pauc01 = (
        compute_pauc01(df[label_col].to_numpy(), df[score_col].to_numpy())
        if label_col in df.columns
        else float("nan")
    )
    global_rho, global_p = _safe_spearman(df[score_col].to_numpy(), df[fc_col].to_numpy())

    per_tcr: dict[str, dict[str, Any]] = {}
    rhos: list[float] = []
    for tcr_id, sub in df.groupby(tcr_col, sort=True):
        rho, pval = _safe_spearman(sub[score_col].to_numpy(), sub[fc_col].to_numpy())
        tcr_pauc = (
            compute_pauc01(sub[label_col].to_numpy(), sub[score_col].to_numpy())
            if label_col in sub.columns
            else float("nan")
        )
        per_tcr[str(tcr_id)] = {
            "spearman_rho": rho,
            "spearman_p": pval,
            "pauc01": tcr_pauc,
            "n_variants": int(len(sub)),
        }
        if np.isfinite(rho):
            rhos.append(rho)

    r5_metrics: dict[str, Any] = {}
    if pos_col in df.columns:
        r5_df = df[df[pos_col] == 5]
        if len(r5_df):
            r5_rho, r5_p = _safe_spearman(r5_df[score_col].to_numpy(), r5_df[fc_col].to_numpy())
            r5_pauc = (
                compute_pauc01(r5_df[label_col].to_numpy(), r5_df[score_col].to_numpy())
                if label_col in r5_df.columns
                else float("nan")
            )
            r5_metrics = {
                "r5_pauc01": r5_pauc,
                "r5_global_spearman_rho": r5_rho,
                "r5_global_spearman_p": r5_p,
                "n_r5_pairs": int(len(r5_df)),
            }

    heatmap_info: dict[str, Any] = {}
    if heatmap_out_prefix is not None and pos_col in df.columns and mut_aa_col in df.columns:
        prefix = Path(heatmap_out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        pred_hm, tcrs, alphabet = build_fingerprinting_heatmaps(
            df, value_col=score_col, tcr_col=tcr_col, pos_col=pos_col, mut_aa_col=mut_aa_col
        )
        np.save(f"{prefix}_pred_heatmap.npy", pred_hm)
        meta = {"tcrs": tcrs, "positions": list(range(1, pred_hm.shape[1] + 1)), "alphabet": alphabet}
        Path(f"{prefix}_heatmap_meta.json").write_text(json.dumps(meta, indent=2))
        heatmap_info = {
            "pred_heatmap_npy": f"{prefix}_pred_heatmap.npy",
            "shape": list(pred_hm.shape),
        }

    tcr21_key = next((k for k in per_tcr if "21" in k), None)
    return {
        "pauc01": overall_pauc01,
        "global_spearman_rho": global_rho,
        "global_spearman_p": global_p,
        "mean_per_tcr_spearman_rho": float(np.mean(rhos)) if rhos else float("nan"),
        "median_per_tcr_spearman_rho": float(np.median(rhos)) if rhos else float("nan"),
        "n_tcrs": len(per_tcr),
        "tcr21_summary": per_tcr.get(tcr21_key) if tcr21_key else None,
        "r5_subset": r5_metrics,
        "per_tcr": per_tcr,
        "heatmap": heatmap_info,
    }


def paired_bootstrap_delta(
    values_baseline: np.ndarray,
    values_edited: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI over epitope groups or TCRs for (edited - baseline)."""
    b = np.asarray(values_baseline, dtype=float)
    e = np.asarray(values_edited, dtype=float)
    mask = np.isfinite(b) & np.isfinite(e)
    diffs = e[mask] - b[mask]
    if diffs.size == 0:
        return {"mean_delta": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "p_two_sided": float("nan")}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    return {
        "mean_delta": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_two_sided": float(min(1.0, 2.0 * min(p_pos, p_neg))),
    }


def save_baseline_predictions(
    model_id: str,
    dataset_name: str,
    df: pd.DataFrame,
    out_dir: str | Path = "baseline_scores",
) -> Path:
    """Persist per-pair predictions to Parquet (with CSV fallback if pyarrow is absent)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    parquet_file = out_path / f"{model_id}_{dataset_name}_preds.parquet"
    try:
        df.to_parquet(parquet_file, index=False)
        return parquet_file
    except ImportError:
        csv_file = out_path / f"{model_id}_{dataset_name}_preds.csv"
        df.to_csv(csv_file, index=False)
        return csv_file


def update_baseline_summary(
    model_id: str,
    dataset_name: str,
    metrics: dict[str, Any],
    summary_path: str | Path = "baseline_scores/summary.json",
) -> Path:
    """Merge a model/dataset metrics block into baseline_scores/summary.json."""
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(model_id, {})[dataset_name] = metrics
    path.write_text(json.dumps(data, indent=2, default=str))
    return path


def _run_self_test() -> None:
    """Synthetic end-to-end verification of all metrics, heatmaps, and persistence."""
    rng = np.random.default_rng(7)

    # 1. Synthetic grouped benchmark (TetTCR-SeqHD / IMMREP23 style)
    rows = []
    for ep_idx in range(6):
        grp = "Viral" if ep_idx < 3 else "T1D_Self"
        ep = f"PEP{ep_idx:02d}"
        labels = np.array([1] * 20 + [0] * 100)
        if grp == "Viral":
            scores = np.where(labels == 1, rng.normal(0.75, 0.15, len(labels)), rng.normal(0.35, 0.2, len(labels)))
        else:
            scores = rng.uniform(0.0, 1.0, len(labels))
        for y, s in zip(labels, scores):
            rows.append({"epitope": ep, "group": grp, "label": int(y), "score": float(np.clip(s, 0, 1))})
    grouped_res = evaluate_grouped_pauc01(pd.DataFrame(rows))
    assert grouped_res["groups"]["Viral"]["macro_pauc01"] > 0.70
    assert 0.35 <= grouped_res["groups"]["T1D_Self"]["macro_pauc01"] <= 0.65

    # 2. Synthetic Fingerprinting (21 TCRs x 172 mutants)
    fp_rows = []
    for t in range(1, 22):
        tcr_id = f"TCR{t}"
        for pos in range(1, 10):
            for aa in AA_ALPHABET[:19]:
                fc = float(rng.normal(0.0, 1.5))
                # Give TCR21 a mild positive signal to verify per-TCR correlation
                score = float(1.0 / (1.0 + np.exp(-(0.8 * fc + rng.normal(0, 0.5))))) if t == 21 else float(rng.uniform(0, 1))
                fp_rows.append(
                    {
                        "tcr_id": tcr_id,
                        "position": pos,
                        "mut_aa": aa,
                        "log2_fc": fc,
                        "label": int(fc > 1.0),
                        "score": score,
                    }
                )
    fp_df = pd.DataFrame(fp_rows)
    fp_res = evaluate_fingerprinting(fp_df)
    assert fp_res["n_tcrs"] == 21
    assert fp_res["tcr21_summary"]["spearman_rho"] > 0.5
    assert fp_res["r5_subset"]["n_r5_pairs"] == 21 * 19

    hm, tcrs, alpha = build_fingerprinting_heatmaps(fp_df)
    assert hm.shape == (21, 9, 20) and len(tcrs) == 21 and len(alpha) == 20

    # 3. Paired bootstrap check
    delta = paired_bootstrap_delta(np.array([0.50, 0.51, 0.49, 0.50]), np.array([0.62, 0.60, 0.59, 0.61]))
    assert delta["mean_delta"] > 0.08 and delta["ci95_low"] > 0.0

    print("eval_metrics.py self-test PASSED:")
    print(f"  Viral Macro pAUC_0.1    = {grouped_res['groups']['Viral']['macro_pauc01']:.3f}")
    print(f"  T1D_Self Macro pAUC_0.1 = {grouped_res['groups']['T1D_Self']['macro_pauc01']:.3f}")
    print(f"  Fingerprinting TCR21 rho = {fp_res['tcr21_summary']['spearman_rho']:.3f}")
    print(f"  Bootstrap delta 95% CI  = [{delta['ci95_low']:.3f}, {delta['ci95_high']:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="TCR-pMHC Unified Evaluation Harness")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic verification tests")
    parser.add_argument("--mode", choices=["grouped", "fingerprinting"], help="Evaluation mode")
    parser.add_argument("--input", type=str, help="Input CSV/Parquet with predictions")
    parser.add_argument("--model-id", type=str, help="Model ID for baseline summary logging")
    parser.add_argument("--dataset", type=str, help="Dataset name (tet_tcr_seqhd, immrep23, fingerprinting)")
    parser.add_argument("--heatmap-prefix", type=str, default=None, help="Output prefix for Fingerprinting heatmaps")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if not args.mode or not args.input:
        parser.error("Provide either --self-test or both --mode and --input")

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)
    if args.mode == "grouped":
        res = evaluate_grouped_pauc01(df)
    else:
        res = evaluate_fingerprinting(df, heatmap_out_prefix=args.heatmap_prefix)

    print(json.dumps({k: v for k, v in res.items() if k not in ("per_epitope", "per_tcr")}, indent=2))
    if args.model_id and args.dataset:
        update_baseline_summary(args.model_id, args.dataset, res)


if __name__ == "__main__":
    main()
