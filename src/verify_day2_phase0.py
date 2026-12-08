"""Phase 0 Verification (Idea B): Verify all 7 locked IMMREP23 baselines across Full-20, Cal-6, and Locked-14 splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from eval_metrics import evaluate_grouped_pauc01

MODELS = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "panpep", "titan", "sceptr"]


def main() -> None:
    split = json.loads((BASE / "configs/immrep23_split.json").read_text())
    guardrails = yaml.safe_load((BASE / "configs/patch_guardrails.yaml").read_text())
    hashes = json.loads((BASE / "configs/checkpoint_sha256.json").read_text())
    summary = json.loads((BASE / "baseline_scores/summary.json").read_text())
    df_meta = pd.read_csv(BASE / "data/immrep23/immrep23.csv")

    cal_idx = np.array(split["calibration"]["row_indices"], dtype=int)
    test_idx = np.array(split["locked_test"]["row_indices"], dtype=int)
    assert len(set(cal_idx) & set(test_idx)) == 0
    assert len(cal_idx) == 992 and len(test_idx) == 2492
    assert len(hashes["exports"]) == 7
    assert guardrails["parameter_budget"]["hard_ceiling_effective_dof_frac"] == 0.02

    # Check EPACT & TITAN caches exist
    for c in ["epact_immrep23_cache.npz", "titan_immrep23_cache.npz"]:
        cp = BASE / "baseline_scores/caches" / c
        assert cp.exists(), f"Missing cache {cp}"

    split_table = {}
    print(
        f"{'Model':11s} | {'Full-20 Seen':>12s} {'Unseen':>8s} {'Gap':>8s} | "
        f"{'Cal-6 Seen':>10s} {'Unseen':>8s} | {'Lock-14 Seen':>12s} {'Unseen':>8s} | {'Pred Std':>8s}"
    )
    print("-" * 108)

    for m in MODELS:
        assert m in summary, f"Missing {m} in baseline_scores/summary.json"
        pq_path = BASE / f"baseline_scores/{m}_immrep23_preds.parquet"
        assert pq_path.exists(), f"Missing {pq_path}"
        pdf = pd.read_parquet(pq_path)
        assert len(pdf) == len(df_meta), f"{m} parquet len {len(pdf)} != {len(df_meta)}"
        score_col = "score" if "score" in pdf.columns else "pred"
        scores = pdf[score_col].to_numpy(dtype=float)
        assert np.all(np.isfinite(scores)), f"Non-finite scores in {m}"

        eval_df = df_meta[["epitope", "group", "label"]].copy()
        eval_df["score"] = scores

        r_full = evaluate_grouped_pauc01(eval_df, score_col="score")
        r_cal = evaluate_grouped_pauc01(eval_df.iloc[cal_idx], score_col="score")
        r_lock = evaluate_grouped_pauc01(eval_df.iloc[test_idx], score_col="score")

        f_s = r_full["groups"]["Seen"]["macro_pauc01"]
        f_u = r_full["groups"]["Unseen"]["macro_pauc01"]
        c_s = r_cal["groups"]["Seen"]["macro_pauc01"]
        c_u = r_cal["groups"]["Unseen"]["macro_pauc01"]
        l_s = r_lock["groups"]["Seen"]["macro_pauc01"]
        l_u = r_lock["groups"]["Unseen"]["macro_pauc01"]

        split_table[m] = {
            "full_20": {"seen": f_s, "unseen": f_u, "gap": f_s - f_u, "overall": r_full["overall_macro_pauc01"]},
            "calibration_6": {"seen": c_s, "unseen": c_u, "gap": c_s - c_u, "overall": r_cal["overall_macro_pauc01"]},
            "locked_14": {"seen": l_s, "unseen": l_u, "gap": l_s - l_u, "overall": r_lock["overall_macro_pauc01"]},
            "pred_mean": float(np.mean(scores)),
            "pred_std": float(np.std(scores)),
        }
        print(
            f"{m:11s} | {f_s:12.4f} {f_u:8.4f} {f_s-f_u:+8.4f} | "
            f"{c_s:10.4f} {c_u:8.4f} | {l_s:12.4f} {l_u:8.4f} | {np.std(scores):8.4f}"
        )

    out_path = BASE / "baseline_scores/split_baseline_table.json"
    out_path.write_text(json.dumps(split_table, indent=2))
    print(f"\n[OK] All 7/7 pretrained IMMREP23 baselines verified and saved to {out_path}")


if __name__ == "__main__":
    main()
