#!/usr/bin/env python3
"""Reproducible branch ablation for Regime 1 (GlassBoxTCRpMHC) on IMMREP23 Locked-14 and Cal-6.

Evaluates:
  - Regime 1 Zero-Shot (w_cdr3=1.0, w_mhc=0.25, eta_mj=0.5)
  - Regime 1 Cal-3     (w_cdr3=0.5, w_mhc=0.25, eta_mj=0.0)
  - Zero-Shot w_mhc=0  (w_cdr3=1.0, w_mhc=0.0,  eta_mj=0.5)
  - Cal-3 w_mhc=0      (w_cdr3=0.5, w_mhc=0.0,  eta_mj=0.0)
  - Peptide-zeroed / TCRxMHC-only (w_cdr3=0.0, w_mhc=0.25, eta_mj=0.0; verified identical to phi_pep=0, mj=0)
  - E_MJ-only          (C_cdr3 zeroed, w_cdr3=1.0, w_mhc=0.0, eta_mj=1.0)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from idea_c_compile import PRIOR_JSON, load_compiled_model
from idea_c_eval import (
    BOOT_SEED,
    N_BOOT,
    grouped_pauc_from_scores,
    make_stratified_bootstrap_indices,
    precompute_boot_distributions,
)
from idea_c_train import load_npz_tensors, predict_model


def evaluate_variant(
    name: str,
    w_cdr3: float,
    w_mhc: float,
    eta_mj: float,
    tensors: dict,
    imm: pd.DataFrame,
    locked_mask: np.ndarray,
    cal_mask: np.ndarray,
    df_locked: pd.DataFrame,
    df_cal: pd.DataFrame,
    boot_map: dict,
    zero_pep: bool = False,
    zero_c_cdr3: bool = False,
) -> dict:
    model = load_compiled_model(PRIOR_JSON)
    with torch.no_grad():
        model.w_cdr3.fill_(w_cdr3)
        model.w_mhc.fill_(w_mhc)
        model.eta_mj.fill_(eta_mj)
        if zero_c_cdr3:
            model.C_cdr3.zero_()

    t_in = dict(tensors)
    if zero_pep:
        t_in["phi_pep"] = torch.zeros_like(t_in["phi_pep"])
        t_in["mj_cdr3_pep"] = torch.zeros_like(t_in["mj_cdr3_pep"])

    scores = predict_model(model, t_in)
    res_l = grouped_pauc_from_scores(scores[locked_mask], df_locked)
    res_c = grouped_pauc_from_scores(scores[cal_mask], df_cal)
    b_seen, b_unseen = precompute_boot_distributions([scores[locked_mask]], df_locked, boot_map)

    out = {
        "name": name,
        "scalars": {"w_cdr3": w_cdr3, "w_mhc": w_mhc, "eta_mj": eta_mj},
        "zero_pep": zero_pep,
        "zero_c_cdr3": zero_c_cdr3,
        "locked_seen": round(float(res_l["seen"]), 6),
        "locked_seen_ci95": [round(float(np.percentile(b_seen, 2.5)), 6), round(float(np.percentile(b_seen, 97.5)), 6)],
        "locked_unseen": round(float(res_l["unseen"]), 6),
        "locked_unseen_ci95": [round(float(np.percentile(b_unseen, 2.5)), 6), round(float(np.percentile(b_unseen, 97.5)), 6)],
        "cal6_seen": round(float(res_c["seen"]), 6),
        "cal6_unseen": round(float(res_c["unseen"]), 6),
    }
    print(
        f"{name:30s} | Locked Seen={out['locked_seen']:.4f} {out['locked_seen_ci95']} | "
        f"Locked Unseen={out['locked_unseen']:.4f} {out['locked_unseen_ci95']}"
    )
    return out


def main() -> None:
    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    locked_mask = imm["split"].str.startswith("locked_").values
    cal_mask = imm["split"].str.startswith("cal_").values
    df_locked = imm[locked_mask].reset_index(drop=True)
    df_cal = imm[cal_mask].reset_index(drop=True)
    tensors = load_npz_tensors(ROOT / "data_idea_c/features_immrep23.npz")
    boot_map = make_stratified_bootstrap_indices(df_locked, n_boot=N_BOOT, seed=BOOT_SEED)

    variants = [
        ("regime1_zeroshot_full", 1.0, 0.25, 0.5, False, False),
        ("regime1_cal3_full", 0.5, 0.25, 0.0, False, False),
        ("regime1_zeroshot_wmhc0", 1.0, 0.0, 0.5, False, False),
        ("regime1_cal3_wmhc0", 0.5, 0.0, 0.0, False, False),
        ("regime1_tcr_mhc_only_wcdr3_0", 0.0, 0.25, 0.0, False, False),
        ("regime1_peptide_zeroed", 0.5, 0.25, 0.0, True, False),
        ("regime1_mj_only", 1.0, 0.0, 1.0, False, True),
    ]

    results = {}
    for name, wc, wm, eta, zpep, zc3 in variants:
        results[name] = evaluate_variant(
            name, wc, wm, eta, tensors, imm, locked_mask, cal_mask, df_locked, df_cal, boot_map,
            zero_pep=zpep, zero_c_cdr3=zc3,
        )

    assert abs(results["regime1_tcr_mhc_only_wcdr3_0"]["locked_unseen"] - results["regime1_peptide_zeroed"]["locked_unseen"]) < 1e-12
    assert abs(results["regime1_tcr_mhc_only_wcdr3_0"]["locked_seen"] - results["regime1_peptide_zeroed"]["locked_seen"]) < 1e-12

    out_path = ROOT / "results_idea_c/regime1_branch_ablation.json"
    out_path.write_text(json.dumps({"boot_seed": BOOT_SEED, "n_boot": N_BOOT, "variants": results}, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
