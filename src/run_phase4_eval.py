"""Phase 4 (Idea B): Matched Gradient-Free Controls, Single Locked-14 Test Pass & Bootstrap CIs.

Evaluates each locked surgical patch (`patches/<run_id>_best.patch.safetensors`) alongside:
  1. Baseline Pretrained
  2. WSP-Edited (locked from Cal-6 calibration sweep)
  3. Random-Subspace Control (5 seeds: 101, 202, 303, 404, 505; exact Frobenius norm matched <1e-4)
  4. Uniform L2 Shrinkage Control (exact Frobenius norm matched <1e-4)
  5. Dedicated NetTCR-2.2 fold-deduplication ablations (exact pair 3&16 + 10 unique pairs)

Reports:
  - Primary unbiased metric: Locked 14-Epitope IMMREP23 Test Split (9 Seen, 5 Unseen)
  - Reference metric: Full 20-Epitope IMMREP23 (flagged as including Cal-6)
  - 1,000-resample class-stratified paired bootstrap 95% CIs (seed=20261202) within each locked epitope

Writes:
  - results/phase4_full_results.json
  - results/statistical_tests.json
  - results/baseline_vs_edited_table.csv
  - results/baseline_vs_edited_table.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from eval_metrics import evaluate_grouped_pauc01
from model_evaluators import get_evaluator
from wsp_patcher import (
    PATCHES_DIR,
    apply_patch_diff,
    apply_patch_spec,
    generate_random_subspace_control,
    generate_uniform_shrinkage_control,
    load_base_weights,
)

IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
SPLIT_JSON = BASE / "configs/immrep23_split.json"
GUARDRAILS_YAML = BASE / "configs/patch_guardrails.yaml"
RESULTS_DIR = BASE / "results"


# ---------------------------------------------------------------------------
# Fast Exact McClish-Standardized pAUC_0.1 (Bit-Exact Parity with sklearn)
# ---------------------------------------------------------------------------

def fast_pauc01(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.1) -> float:
    """Exact McClish-standardized partial ROC-AUC up to max_fpr, matching sklearn.metrics.roc_auc_score."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Sort descending by score
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Group ties identically to sklearn._binary_clf_curve
    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    thresh_idx = np.concatenate([distinct_idx, [len(y_sorted) - 1]])

    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    fps = (1.0 + thresh_idx) - tps

    # Prepend origin (0, 0)
    fpr = np.empty(len(fps) + 1, dtype=np.float64)
    tpr = np.empty(len(tps) + 1, dtype=np.float64)
    fpr[0] = 0.0
    tpr[0] = 0.0
    fpr[1:] = fps / n_neg
    tpr[1:] = tps / n_pos

    # Interpolate at max_fpr exactly like sklearn.metrics.roc_auc_score
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    if stop >= len(fpr):
        fpr_p = fpr
        tpr_p = tpr
    else:
        x_pts = [fpr[stop - 1], fpr[stop]]
        y_pts = [tpr[stop - 1], tpr[stop]]
        tpr_at_max = float(np.interp(max_fpr, x_pts, y_pts))
        fpr_p = np.append(fpr[:stop], max_fpr)
        tpr_p = np.append(tpr[:stop], tpr_at_max)

    partial_auc = float(np.trapz(tpr_p, fpr_p))
    min_area = 0.5 * (max_fpr ** 2)
    max_area = max_fpr
    return float(0.5 * (1.0 + (partial_auc - min_area) / (max_area - min_area)))


def verify_fast_pauc01_parity() -> None:
    rng = np.random.default_rng(12345)
    for has_ties in (False, True):
        y = rng.integers(0, 2, size=200)
        s = rng.choice([0.0, 0.2, 0.5, 0.8, 1.0], size=200) if has_ties else rng.normal(size=200)
        ref = float(roc_auc_score(y, s, max_fpr=0.1))
        got = fast_pauc01(y, s, max_fpr=0.1)
        assert abs(ref - got) < 1e-12, f"fast_pauc01 mismatch: ref={ref} got={got} (ties={has_ties})"
    # Constant score edge case (SCEPTR unseen)
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.zeros(10)
    assert abs(fast_pauc01(y, s, 0.1) - float(roc_auc_score(y, s, max_fpr=0.1))) < 1e-12


# ---------------------------------------------------------------------------
# Stratified Paired Bootstrap over Locked-14 Epitopes
# ---------------------------------------------------------------------------

def run_stratified_paired_bootstrap(
    locked_df: pd.DataFrame,
    preds_base: np.ndarray,
    preds_wsp: np.ndarray,
    preds_rand_list: list[np.ndarray],
    preds_shrk: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Class-stratified paired bootstrap within each of the 14 locked epitopes.

    Every bootstrap replicate resamples positive and negative pairs independently within each
    epitope (preserving exact epitope sample sizes and class balance), then computes exact
    macro Seen (9 epitopes), Unseen (5 epitopes), and Overall (14 epitopes) pAUC_0.1 deltas.
    """
    rng = np.random.default_rng(seed)
    n_rand = len(preds_rand_list)

    ep_list = sorted(locked_df["epitope"].unique().tolist())
    ep_groups: dict[str, str] = {}
    ep_pos_idx: dict[str, np.ndarray] = {}
    ep_neg_idx: dict[str, np.ndarray] = {}

    for ep in ep_list:
        mask = (locked_df["epitope"].to_numpy() == ep)
        idx = np.where(mask)[0]
        lbl = locked_df["label"].to_numpy()[idx]
        ep_groups[ep] = str(locked_df["group"].to_numpy()[idx[0]])
        ep_pos_idx[ep] = idx[lbl == 1]
        ep_neg_idx[ep] = idx[lbl == 0]

    seen_eps = [ep for ep in ep_list if ep_groups[ep] == "Seen"]
    unseen_eps = [ep for ep in ep_list if ep_groups[ep] == "Unseen"]
    n_eps = len(ep_list)
    seen_pos = [ep_list.index(ep) for ep in seen_eps]
    unseen_pos = [ep_list.index(ep) for ep in unseen_eps]

    # Point estimates per epitope
    pt_base = np.zeros(n_eps)
    pt_wsp = np.zeros(n_eps)
    pt_rand = np.zeros(n_eps)
    pt_shrk = np.zeros(n_eps)
    y_all = locked_df["label"].to_numpy()
    for ei, ep in enumerate(ep_list):
        idx = np.concatenate([ep_pos_idx[ep], ep_neg_idx[ep]])
        y = y_all[idx]
        pt_base[ei] = fast_pauc01(y, preds_base[idx])
        pt_wsp[ei] = fast_pauc01(y, preds_wsp[idx])
        pt_rand[ei] = float(np.mean([fast_pauc01(y, pr[idx]) for pr in preds_rand_list]))
        pt_shrk[ei] = fast_pauc01(y, preds_shrk[idx])

    # Bootstrap arrays: (n_resamples, n_eps)
    b_base = np.zeros((n_resamples, n_eps), dtype=np.float64)
    b_wsp = np.zeros((n_resamples, n_eps), dtype=np.float64)
    b_rand = np.zeros((n_resamples, n_eps), dtype=np.float64)
    b_shrk = np.zeros((n_resamples, n_eps), dtype=np.float64)

    for ei, ep in enumerate(ep_list):
        p_idx = ep_pos_idx[ep]
        n_idx = ep_neg_idx[ep]
        np_c, nn_c = len(p_idx), len(n_idx)
        y_rep = np.empty(np_c + nn_c, dtype=np.int8)
        y_rep[:np_c] = 1
        y_rep[np_c:] = 0

        # Pre-sample all n_resamples indices for this epitope
        p_draws = p_idx[rng.integers(0, np_c, size=(n_resamples, np_c))]
        n_draws = n_idx[rng.integers(0, nn_c, size=(n_resamples, nn_c))]
        draws = np.concatenate([p_draws, n_draws], axis=1)

        for r in range(n_resamples):
            d = draws[r]
            b_base[r, ei] = fast_pauc01(y_rep, preds_base[d])
            b_wsp[r, ei] = fast_pauc01(y_rep, preds_wsp[d])
            b_shrk[r, ei] = fast_pauc01(y_rep, preds_shrk[d])
            rs = 0.0
            for pr in preds_rand_list:
                rs += fast_pauc01(y_rep, pr[d])
            b_rand[r, ei] = rs / n_rand

    def summarize_delta(pt_diff: float, boot_diffs: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
        p_le = float(np.mean(boot_diffs <= 0.0))
        p_ge = float(np.mean(boot_diffs >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
        return {
            "point_delta": float(pt_diff),
            "boot_mean": float(np.mean(boot_diffs)),
            "boot_std": float(np.std(boot_diffs)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "p_two_sided": p_two,
            "sig_positive_95": bool(lo > 0.0),
            "sig_negative_95": bool(hi < 0.0),
        }

    def group_block(col_idx: list[int]) -> dict[str, Any]:
        pb = float(pt_base[col_idx].mean())
        pw = float(pt_wsp[col_idx].mean())
        pr = float(pt_rand[col_idx].mean())
        ps = float(pt_shrk[col_idx].mean())

        bb = b_base[:, col_idx].mean(axis=1)
        bw = b_wsp[:, col_idx].mean(axis=1)
        br = b_rand[:, col_idx].mean(axis=1)
        bs = b_shrk[:, col_idx].mean(axis=1)
        return {
            "wsp_minus_base": summarize_delta(pw - pb, bw - bb),
            "wsp_minus_random": summarize_delta(pw - pr, bw - br),
            "wsp_minus_shrinkage": summarize_delta(pw - ps, bw - bs),
            "random_minus_base": summarize_delta(pr - pb, br - bb),
            "shrinkage_minus_base": summarize_delta(ps - pb, bs - bb),
        }

    per_ep_stats: dict[str, Any] = {}
    for ei, ep in enumerate(ep_list):
        per_ep_stats[ep] = {
            "group": ep_groups[ep],
            "base": float(pt_base[ei]),
            "wsp": float(pt_wsp[ei]),
            "random_mean": float(pt_rand[ei]),
            "shrinkage": float(pt_shrk[ei]),
            "wsp_minus_base": summarize_delta(pt_wsp[ei] - pt_base[ei], b_wsp[:, ei] - b_base[:, ei]),
            "wsp_minus_random": summarize_delta(pt_wsp[ei] - pt_rand[ei], b_wsp[:, ei] - b_rand[:, ei]),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "locked_seen": group_block(seen_pos),
        "locked_unseen": group_block(unseen_pos),
        "locked_overall": group_block(list(range(n_eps))),
        "per_epitope_locked": per_ep_stats,
    }


def score_split(df_sub: pd.DataFrame, preds_sub: np.ndarray) -> dict[str, Any]:
    d = df_sub.copy()
    d["score"] = np.asarray(preds_sub, dtype=np.float64)
    res = evaluate_grouped_pauc01(d, score_col="score", label_col="label", epitope_col="epitope", group_col="group")
    seen = float(res["groups"]["Seen"]["macro_pauc01"])
    unseen = float(res["groups"]["Unseen"]["macro_pauc01"])
    per_ep = {row["epitope"]: float(row["pauc01"]) for row in res["per_epitope"]}
    return {
        "seen": seen,
        "unseen": unseen,
        "overall": float(res["overall_macro_pauc01"]),
        "gap": seen - unseen,
        "per_epitope": per_ep,
        "pred_mean": float(np.mean(preds_sub)),
        "pred_std": float(np.std(preds_sub)),
    }


# ---------------------------------------------------------------------------
# Main Phase 4 Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    verify_fast_pauc01_parity()
    print("[OK] fast_pauc01 exact parity verified against sklearn.metrics.roc_auc_score (< 1e-12).")

    gr = yaml.safe_load(GUARDRAILS_YAML.read_text())
    rand_seeds = [int(s) for s in gr["matched_controls"]["random_subspace_seeds"]]
    n_boot = int(gr["bootstrap_stats"]["n_resamples"])
    boot_seed = int(gr["bootstrap_stats"]["seed"])

    split = json.loads(SPLIT_JSON.read_text())
    locked_idx = np.array(split["locked_test"]["row_indices"], dtype=int)
    cal_idx = np.array(split["calibration"]["row_indices"], dtype=int)
    assert len(set(locked_idx.tolist()) & set(cal_idx.tolist())) == 0, "Split leakage detected!"

    full_df = pd.read_csv(IMMREP_CSV)
    locked_df = full_df.iloc[locked_idx].reset_index(drop=True)
    assert len(locked_df) == 2492 and locked_df["epitope"].nunique() == 14

    # Check optional drop-in extensions
    optional_found = {}
    for opt_name, opt_dir in [("tet_tcr_seqhd", BASE / "data/tet_tcr_seqhd"), ("fingerprinting", BASE / "data/fingerprinting")]:
        csvs = sorted(p.name for p in opt_dir.glob("*.csv")) if opt_dir.exists() else []
        optional_found[opt_name] = csvs
    print(f"[INFO] Optional drop-in extension CSVs on disk: {optional_found}")

    run_plan = [
        ("ergo", "ergo", 1, None, False),
        ("ergo_ii", "ergo_ii", 1, None, False),
        ("nettcr_2_2", "nettcr_2_2", 1, None, False),
        ("epact", "epact", 2, "clf", False),
        ("epact_sim", "epact", 2, "similarity", False),
        ("panpep", "panpep", 2, None, False),
        ("titan", "titan", 2, None, False),
        ("sceptr", "sceptr", 3, None, True),
    ]

    full_results: dict[str, Any] = {
        "schema_version": "1.0",
        "primary_split": "locked_14_test",
        "reference_split": "full_20_immrep23_includes_cal6",
        "random_subspace_seeds": rand_seeds,
        "bootstrap_config": {"n_resamples": n_boot, "seed": boot_seed, "type": "class_stratified_paired_per_epitope"},
        "optional_extensions_present": optional_found,
        "models": {},
        "nettcr_2_2_fold_dedup_locked": [],
    }
    stat_tests: dict[str, Any] = {
        "schema_version": "1.0",
        "bootstrap_config": full_results["bootstrap_config"],
        "models": {},
    }
    table_rows: list[dict[str, Any]] = []

    for run_id, model_id, tier, score_mode, is_neg_ctrl in run_plan:
        t0 = time.perf_counter()
        print(f"\n{'=' * 78}")
        print(f"PHASE 4 LOCKED EVAL: {run_id} (Tier {tier}, model={model_id}, mode={score_mode or 'default'})")
        print(f"{'=' * 78}")

        base_weights, manifest = load_base_weights(model_id)
        patch_path = PATCHES_DIR / f"{run_id}_best.patch.safetensors"
        wsp_weights, sidecar = apply_patch_diff(base_weights, patch_path)
        patch_spec = sidecar["patch_spec"]
        patch_meta = sidecar["patch_meta"]
        delta_keys = sidecar["delta_keys"]
        extra_state = patch_meta.get("extra_state") or {}

        evaluator = get_evaluator(model_id, base_weights, manifest)

        # 1. Baseline & WSP-Edited (single pass over all 3,484 rows -> slice Locked-14 and Full-20)
        p_base_full = evaluator.predict(base_weights, edited_keys=[], extra_state={}, row_indices=None, score_mode=score_mode)
        p_wsp_full = evaluator.predict(wsp_weights, edited_keys=delta_keys, extra_state=extra_state, row_indices=None, score_mode=score_mode)

        base_locked = score_split(locked_df, p_base_full[locked_idx])
        wsp_locked = score_split(locked_df, p_wsp_full[locked_idx])
        base_full = score_split(full_df, p_base_full)
        wsp_full = score_split(full_df, p_wsp_full)

        # 2. Random-Subspace Control (5 seeds, exact Frobenius norm parity verified!)
        rand_locked_list: list[dict[str, Any]] = []
        rand_full_list: list[dict[str, Any]] = []
        rand_preds_locked: list[np.ndarray] = []
        max_rand_frob_err = 0.0

        for sd in rand_seeds:
            w_rand, r_meta = generate_random_subspace_control(model_id, base_weights, manifest, patch_spec, wsp_weights, seed=sd)
            for tk, fm in r_meta["frob_match"].items():
                err = abs(fm["ctrl_delta_frob"] - fm["wsp_delta_frob"])
                max_rand_frob_err = max(max_rand_frob_err, err)
                assert err < 1e-4, f"Random Frobenius mismatch {run_id} seed={sd} {tk}: {fm}"
            p_r_full = evaluator.predict(w_rand, edited_keys=r_meta["edited_keys"], extra_state={}, row_indices=None, score_mode=score_mode)
            rand_preds_locked.append(p_r_full[locked_idx])
            rand_locked_list.append(score_split(locked_df, p_r_full[locked_idx]))
            rand_full_list.append(score_split(full_df, p_r_full))

        rand_seen_vals = np.array([x["seen"] for x in rand_locked_list])
        rand_unseen_vals = np.array([x["unseen"] for x in rand_locked_list])
        rand_overall_vals = np.array([x["overall"] for x in rand_locked_list])
        rand_full_unseen_vals = np.array([x["unseen"] for x in rand_full_list])
        rand_per_ep_locked = {
            ep: float(np.mean([x["per_epitope"][ep] for x in rand_locked_list]))
            for ep in sorted(locked_df["epitope"].unique().tolist())
        }

        # 3. Uniform L2 Shrinkage Control (exact Frobenius norm parity verified!)
        w_shrk, s_meta = generate_uniform_shrinkage_control(model_id, base_weights, manifest, patch_spec, wsp_weights)
        max_shrk_frob_err = 0.0
        for tk, fm in s_meta["frob_match"].items():
            err = abs(fm["ctrl_delta_frob"] - fm["wsp_delta_frob"])
            max_shrk_frob_err = max(max_shrk_frob_err, err)
            assert err < 1e-4, f"Shrinkage Frobenius mismatch {run_id} {tk}: {fm}"
        p_shrk_full = evaluator.predict(w_shrk, edited_keys=s_meta["edited_keys"], extra_state={}, row_indices=None, score_mode=score_mode)
        shrk_locked = score_split(locked_df, p_shrk_full[locked_idx])
        shrk_full = score_split(full_df, p_shrk_full)

        # Negative control sanity assertion for SCEPTR
        if is_neg_ctrl:
            assert abs(base_locked["unseen"] - 0.5) < 1e-6
            assert abs(wsp_locked["unseen"] - 0.5) < 1e-6
            assert abs(float(rand_unseen_vals.mean()) - 0.5) < 1e-6
            assert abs(shrk_locked["unseen"] - 0.5) < 1e-6

        # 4. 1,000-resample class-stratified paired bootstrap on Locked-14
        boot = run_stratified_paired_bootstrap(
            locked_df=locked_df,
            preds_base=p_base_full[locked_idx],
            preds_wsp=p_wsp_full[locked_idx],
            preds_rand_list=rand_preds_locked,
            preds_shrk=p_shrk_full[locked_idx],
            n_resamples=n_boot,
            seed=boot_seed,
        )

        # Relative Frobenius perturbation across edited tensors
        base_frob_sq = sum(float(np.linalg.norm(base_weights[k].astype(np.float64))) ** 2 for k in delta_keys if k in base_weights)
        wsp_delta_sq = sum(
            float(np.linalg.norm(wsp_weights[k].astype(np.float64) - base_weights[k].astype(np.float64))) ** 2
            for k in delta_keys
            if k in base_weights
        )
        rel_frob_edited = float(np.sqrt(wsp_delta_sq) / max(np.sqrt(base_frob_sq), 1e-12))

        d_seen = wsp_locked["seen"] - base_locked["seen"]
        d_unseen = wsp_locked["unseen"] - base_locked["unseen"]
        rand_unseen_mean = float(rand_unseen_vals.mean())
        rand_unseen_std = float(rand_unseen_vals.std())
        d_rand_unseen = rand_unseen_mean - base_locked["unseen"]
        d_shrk_unseen = shrk_locked["unseen"] - base_locked["unseen"]

        # "Beats Random Control?" verdict using 95% bootstrap CI
        if is_neg_ctrl:
            b_vs_r = boot["locked_seen"]["wsp_minus_random"]
            beats_rand = "Neg.Ctrl (Unseen=0.500; Seen: " + ("Yes*" if b_vs_r["sig_positive_95"] else ("Margin+" if b_vs_r["point_delta"] > 0 else "No")) + ")"
        else:
            b_vs_r = boot["locked_unseen"]["wsp_minus_random"]
            b_vs_b = boot["locked_unseen"]["wsp_minus_base"]
            if b_vs_r["sig_positive_95"] and b_vs_b["sig_positive_95"]:
                beats_rand = "Yes (95% CI > 0)"
            elif b_vs_r["point_delta"] > 0.0 and b_vs_b["point_delta"] > 0.0:
                beats_rand = "Marginally (ns)"
            else:
                beats_rand = "No"

        print(f"  [FROB] max|rand_err|={max_rand_frob_err:.2e} | max|shrk_err|={max_shrk_frob_err:.2e} | rel_frob={rel_frob_edited:.4f}")
        print(f"  [LOCK] Seen  : Base={base_locked['seen']:.4f} -> WSP={wsp_locked['seen']:.4f} ({d_seen:+.4f}) | "
              f"Rand={rand_seen_vals.mean():.4f}±{rand_seen_vals.std():.4f} | Shrk={shrk_locked['seen']:.4f}")
        print(f"  [LOCK] Unseen: Base={base_locked['unseen']:.4f} -> WSP={wsp_locked['unseen']:.4f} ({d_unseen:+.4f}, "
              f"95%CI [{boot['locked_unseen']['wsp_minus_base']['ci95_low']:+.4f}, {boot['locked_unseen']['wsp_minus_base']['ci95_high']:+.4f}]) | "
              f"Rand={rand_unseen_mean:.4f}±{rand_unseen_std:.4f} ({d_rand_unseen:+.4f}) | Shrk={shrk_locked['unseen']:.4f} ({d_shrk_unseen:+.4f})")
        print(f"  [DIFF] WSP - Rand (Unseen): {boot['locked_unseen']['wsp_minus_random']['point_delta']:+.4f} "
              f"95%CI [{boot['locked_unseen']['wsp_minus_random']['ci95_low']:+.4f}, {boot['locked_unseen']['wsp_minus_random']['ci95_high']:+.4f}] "
              f"(p={boot['locked_unseen']['wsp_minus_random']['p_two_sided']:.3f}) -> {beats_rand}")
        print(f"  [FULL] Full-20 Unseen: Base={base_full['unseen']:.4f} -> WSP={wsp_full['unseen']:.4f} ({wsp_full['unseen'] - base_full['unseen']:+.4f}) | "
              f"elapsed={time.perf_counter() - t0:.2f}s")

        # Dedicated NetTCR-2.2 fold-dedup ablations on Locked-14
        if run_id == "nettcr_2_2":
            print("  --- NetTCR-2.2 Fold-Deduplication Ablations (Locked-14 & Full-20) ---")
            w_exact = [1.0] * 20
            w_exact[16] = 0.0
            unique_10 = {0, 1, 2, 3, 5, 6, 7, 10, 11, 15}
            w_10 = [1.0 if i in unique_10 else 0.0 for i in range(20)]
            fold_preds_locked = evaluator.predict_per_fold(base_weights, edited_keys=set(), row_indices=locked_idx)
            base_epistemic_locked = float(np.mean(np.std(fold_preds_locked, axis=0)))
            pair_3_16_locked_diff = float(np.max(np.abs(fold_preds_locked[3] - fold_preds_locked[16])))
            for aid, fw in [("ablation_dedup_exact_3_16", w_exact), ("ablation_dedup_10_unique_pairs", w_10)]:
                ab_spec = {"model_id": "nettcr_2_2", "patch_id": aid, "operations": [{"primitive": "component_prune_or_temp", "mode": "fold_dedup", "fold_weights": fw}]}
                w_ab, m_ab = apply_patch_spec("nettcr_2_2", base_weights, manifest, ab_spec)
                p_ab_full = evaluator.predict(w_ab, edited_keys=m_ab["edited_keys"], extra_state=m_ab["extra_state"], row_indices=None)
                ab_locked = score_split(locked_df, p_ab_full[locked_idx])
                ab_full = score_split(full_df, p_ab_full)
                kept = [i for i, x in enumerate(fw) if x > 0]
                epistemic_ab = float(np.mean(np.std(fold_preds_locked[kept], axis=0)))
                ab_rec = {
                    "ablation_id": aid,
                    "n_folds_kept": len(kept),
                    "locked_seen": ab_locked["seen"],
                    "locked_seen_delta": ab_locked["seen"] - base_locked["seen"],
                    "locked_unseen": ab_locked["unseen"],
                    "locked_unseen_delta": ab_locked["unseen"] - base_locked["unseen"],
                    "full20_seen": ab_full["seen"],
                    "full20_unseen": ab_full["unseen"],
                    "epistemic_std_base_locked": base_epistemic_locked,
                    "epistemic_std_dedup_locked": epistemic_ab,
                    "pair_3_16_max_pred_diff_locked": pair_3_16_locked_diff,
                }
                full_results["nettcr_2_2_fold_dedup_locked"].append(ab_rec)
                print(
                    f"  [ABL ] {aid:32s} | Lock Seen={ab_locked['seen']:.4f} ({ab_rec['locked_seen_delta']:+.4f}) | "
                    f"Lock Unseen={ab_locked['unseen']:.4f} ({ab_rec['locked_unseen_delta']:+.4f}) | "
                    f"epistemic_std: {base_epistemic_locked:.5f}->{epistemic_ab:.5f} | pair(3,16)_diff={pair_3_16_locked_diff:.2e}"
                )

        # Record full JSON & stats
        full_results["models"][run_id] = {
            "model_id": model_id,
            "tier": tier,
            "score_mode": score_mode,
            "is_negative_control": is_neg_ctrl,
            "selected_patch_id": patch_meta["selected_patch_id"],
            "patch_spec": patch_spec,
            "budget": {
                "scalar_dof": int(patch_meta["scalar_dof"]),
                "effective_dof_frac": float(patch_meta["effective_dof_frac"]),
                "subspace_dof": int(patch_meta["subspace_dof"]),
                "subspace_dof_frac": float(patch_meta["subspace_dof_frac"]),
                "raw_slice_param_frac": float(patch_meta["raw_slice_param_frac"]),
                "total_delta_frob": float(patch_meta["total_delta_frob"]),
                "rel_frob_edited": rel_frob_edited,
                "max_rand_frob_err": max_rand_frob_err,
                "max_shrk_frob_err": max_shrk_frob_err,
            },
            "locked_14": {
                "baseline": base_locked,
                "wsp_edited": wsp_locked,
                "random_control": {
                    "seen_mean": float(rand_seen_vals.mean()),
                    "seen_std": float(rand_seen_vals.std()),
                    "unseen_mean": rand_unseen_mean,
                    "unseen_std": rand_unseen_std,
                    "overall_mean": float(rand_overall_vals.mean()),
                    "overall_std": float(rand_overall_vals.std()),
                    "per_seed": rand_locked_list,
                    "per_epitope_mean": rand_per_ep_locked,
                },
                "shrinkage_control": shrk_locked,
            },
            "full_20": {
                "baseline": base_full,
                "wsp_edited": wsp_full,
                "random_unseen_mean": float(rand_full_unseen_vals.mean()),
                "random_unseen_std": float(rand_full_unseen_vals.std()),
                "shrinkage": shrk_full,
            },
            "beats_random_control": beats_rand,
        }
        stat_tests["models"][run_id] = boot

        table_rows.append({
            "model": run_id,
            "tier": tier,
            "patch_id": patch_meta["selected_patch_id"],
            "subspace_dof_pct": round(100.0 * float(patch_meta["subspace_dof_frac"]), 4),
            "scalar_dof": int(patch_meta["scalar_dof"]),
            "raw_slice_pct": round(100.0 * float(patch_meta["raw_slice_param_frac"]), 3),
            "rel_frob_delta": round(rel_frob_edited, 4),
            "locked_seen_base": round(base_locked["seen"], 4),
            "locked_seen_edit": round(wsp_locked["seen"], 4),
            "locked_seen_delta": round(d_seen, 4),
            "locked_unseen_base": round(base_locked["unseen"], 4),
            "locked_unseen_edit": round(wsp_locked["unseen"], 4),
            "locked_unseen_delta": round(d_unseen, 4),
            "locked_unseen_ci95_low": round(boot["locked_unseen"]["wsp_minus_base"]["ci95_low"], 4),
            "locked_unseen_ci95_high": round(boot["locked_unseen"]["wsp_minus_base"]["ci95_high"], 4),
            "random_unseen_mean": round(rand_unseen_mean, 4),
            "random_unseen_std": round(rand_unseen_std, 4),
            "random_unseen_delta": round(d_rand_unseen, 4),
            "wsp_minus_random_unseen": round(boot["locked_unseen"]["wsp_minus_random"]["point_delta"], 4),
            "wsp_minus_random_ci95_low": round(boot["locked_unseen"]["wsp_minus_random"]["ci95_low"], 4),
            "wsp_minus_random_ci95_high": round(boot["locked_unseen"]["wsp_minus_random"]["ci95_high"], 4),
            "shrinkage_unseen": round(shrk_locked["unseen"], 4),
            "shrinkage_unseen_delta": round(d_shrk_unseen, 4),
            "full20_unseen_base": round(base_full["unseen"], 4),
            "full20_unseen_edit": round(wsp_full["unseen"], 4),
            "full20_unseen_delta": round(wsp_full["unseen"] - base_full["unseen"], 4),
            "beats_random_control": beats_rand,
        })

    # Write JSON & CSV outputs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "phase4_full_results.json").write_text(json.dumps(full_results, indent=2))
    (RESULTS_DIR / "statistical_tests.json").write_text(json.dumps(stat_tests, indent=2))

    tbl_df = pd.DataFrame(table_rows)
    tbl_df.to_csv(RESULTS_DIR / "baseline_vs_edited_table.csv", index=False)

    # Write formatted Markdown table matching Plan Step 4.3
    md_lines = [
        "# Day 2 (Idea B) — Baseline Pretrained vs. WSP-Edited vs. Matched Controls",
        "",
        "> **Primary Evaluation:** Locked 14-Epitope IMMREP23 Test Split (`9 Seen` = 1,732 pairs, `5 Unseen` = 760 pairs; zero hyperparameter selection leakage).  ",
        "> **Controls:** 5-seed Random-Subspace Control (`seeds = [101, 202, 303, 404, 505]`) and Uniform L2 Shrinkage Control, both matched to exact Frobenius perturbation norm `||Delta W||_F` (`err < 1e-4`).  ",
        "> **Uncertainty:** 1,000-resample class-stratified paired bootstrap 95% CIs (`seed = 20261202`).",
        "",
        "| Model | Tier | Eff. Subspace DoF % (Raw Slice %) | Locked Seen pAUC (Base → Edit, Δ) | Locked Unseen pAUC (Base → Edit, Δ) [95% CI] | Random Control Unseen (Δ) | Shrinkage Control Unseen (Δ) | Full-20 Unseen* (Base → Edit) | Beats Random Control? |",
        "|---|:---:|---:|---|---|---|---|---|---|",
    ]
    for r in table_rows:
        seen_str = f"`{r['locked_seen_base']:.4f} → {r['locked_seen_edit']:.4f}` (`{r['locked_seen_delta']:+.4f}`)"
        unseen_str = (
            f"`{r['locked_unseen_base']:.4f} → {r['locked_unseen_edit']:.4f}` "
            f"(`{r['locked_unseen_delta']:+.4f}`) `[{r['locked_unseen_ci95_low']:+.4f}, {r['locked_unseen_ci95_high']:+.4f}]`"
        )
        rand_str = f"`{r['random_unseen_mean']:.4f}±{r['random_unseen_std']:.4f}` (`{r['random_unseen_delta']:+.4f}`)"
        shrk_str = f"`{r['shrinkage_unseen']:.4f}` (`{r['shrinkage_unseen_delta']:+.4f}`)"
        f20_str = f"`{r['full20_unseen_base']:.4f} → {r['full20_unseen_edit']:.4f}` (`{r['full20_unseen_delta']:+.4f}`)"
        dof_str = f"`{r['subspace_dof_pct']:.4f}%` (`{r['raw_slice_pct']:.2f}%`)"
        md_lines.append(
            f"| `{r['model']}` | {r['tier']} | {dof_str} | {seen_str} | {unseen_str} | {rand_str} | {shrk_str} | {f20_str} | {r['beats_random_control']} |"
        )

    md_lines.extend([
        "",
        "*\\*Full-20 IMMREP23 includes the 6 calibration epitopes used for hyperparameter selection and is reported solely for apples-to-apples comparison against Day-1 `baseline_scores/summary.json`.*",
        "",
        "## NetTCR-2.2 Dedicated Fold-Deduplication Ablation (Locked-14 Test)",
        "",
        "| Ablation | Folds Kept | Locked Seen (Δ) | Locked Unseen (Δ) | Across-Fold Epistemic Std (Base → Dedup) | Bit-Identical Pair (3,16) Max Diff |",
        "|---|:---:|---|---|---|---:|",
    ])
    for ab in full_results["nettcr_2_2_fold_dedup_locked"]:
        md_lines.append(
            f"| `{ab['ablation_id']}` | {ab['n_folds_kept']} / 20 | "
            f"`{ab['locked_seen']:.4f}` (`{ab['locked_seen_delta']:+.4f}`) | "
            f"`{ab['locked_unseen']:.4f}` (`{ab['locked_unseen_delta']:+.4f}`) | "
            f"`{ab['epistemic_std_base_locked']:.5f} → {ab['epistemic_std_dedup_locked']:.5f}` | "
            f"`{ab['pair_3_16_max_pred_diff_locked']:.2e}` |"
        )
    md_lines.append("")
    (RESULTS_DIR / "baseline_vs_edited_table.md").write_text("\n".join(md_lines))

    print(f"\n[DONE] Phase 4 evaluation finished in {time.perf_counter() - t_all:.1f}s.")
    print(f"  Wrote: results/phase4_full_results.json, results/statistical_tests.json, "
          f"results/baseline_vs_edited_table.csv, results/baseline_vs_edited_table.md")


if __name__ == "__main__":
    main()
