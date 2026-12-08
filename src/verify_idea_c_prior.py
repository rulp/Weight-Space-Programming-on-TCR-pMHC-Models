#!/usr/bin/env python3
"""Phase 2 (Step 2.2): Deterministic Physical-Sanity Verifier & Cal-6 Zero-Shot Evaluation.
Strictly evaluates ONLY on Cal-6 (Locked-14 remains untouched until Phase 4!).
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
from idea_c_model import compute_wsp_audit_metrics, matrix_effective_rank
from run_phase4_eval import fast_pauc01


RESULTS_DIR = ROOT / "results_idea_c"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def verify_prior_physics(spec_path: Path = PRIOR_JSON) -> dict:
    spec = json.loads(spec_path.read_text())
    t = spec["tensors"]
    C3 = np.asarray(t["C_cdr3"], dtype=np.float64)
    Cm = np.asarray(t["C_mhc"], dtype=np.float64)
    Ca = np.asarray(t["C_anc"], dtype=np.float64)
    G3 = np.asarray(t["G_cdr3_pep"], dtype=np.float64)
    G12 = np.asarray(t["G_cdr12_mhc"], dtype=np.float64)
    Ga = np.asarray(t["G_anc"], dtype=np.float64)

    # 1. Exact symmetry & 5 physical sign rules on C_cdr3 and C_mhc
    for name, C in [("C_cdr3", C3), ("C_mhc", Cm), ("C_anc", Ca)]:
        assert C.shape == (8, 8)
        assert float(np.max(np.abs(C - C.T))) < 1e-6, f"{name} not symmetric"
        assert C[0, 0] < 0.0, f"{name}: salt bridge C[0,0] >= 0 ({C[0,0]})"
        assert C[1, 1] > 0.0, f"{name}: hydrophobic C[1,1] <= 0 ({C[1,1]})"
        assert C[2, 2] > 0.0, f"{name}: aromatic C[2,2] <= 0 ({C[2,2]})"
        assert C[3, 3] < 0.0, f"{name}: steric clash C[3,3] >= 0 ({C[3,3]})"
        assert C[4, 5] > 0.0 and C[5, 4] > 0.0, f"{name}: H-bond C[4,5] <= 0 ({C[4,5]})"

    # 2. Non-negativity of all docking maps
    assert float(G3.min()) >= 0.0 and float(G12.min()) >= 0.0 and float(Ga.min()) >= 0.0

    # 3. Central-bulge enrichment >= 2.5x anchor slots [1, 8]
    mean_central = float(G3[:, 3:7].mean())
    mean_anchors = float(G3[:, [1, 8]].mean())
    bulge_to_anchor = mean_central / max(mean_anchors, 1e-12)
    assert bulge_to_anchor >= 2.5, f"Insufficient central-bulge focus: {bulge_to_anchor:.2f}x < 2.5x"

    # 4. Canonical diagonal polarity: CDR3a -> N-term bulge, CDR3b -> C-term bulge
    cols = np.arange(9, dtype=np.float64)
    com_3a = float((G3[:7, :].sum(axis=0) * cols).sum() / G3[:7, :].sum())
    com_3b = float((G3[7:, :].sum(axis=0) * cols).sum() / G3[7:, :].sum())
    assert com_3b - com_3a >= 1.0, f"Diagonal docking polarity too weak: com_3a={com_3a:.2f}, com_3b={com_3b:.2f}"

    # 5. Anti-collapse effective rank >= 4.0
    er_g3, t1_g3 = matrix_effective_rank(G3)
    er_g12, t1_g12 = matrix_effective_rank(G12)
    er_c3, t1_c3 = matrix_effective_rank(C3)
    er_cm, t1_cm = matrix_effective_rank(Cm)
    assert er_g3 >= 4.0, f"G_cdr3_pep collapsed: erank={er_g3:.2f}"
    assert er_g12 >= 4.0, f"G_cdr12_mhc collapsed: erank={er_g12:.2f}"
    assert er_c3 >= 4.0, f"C_cdr3 collapsed: erank={er_c3:.2f}"

    report = {
        "all_physics_checks_passed": True,
        "bulge_to_anchor_ratio": round(bulge_to_anchor, 3),
        "cdr3a_peptide_com": round(com_3a, 3),
        "cdr3b_peptide_com": round(com_3b, 3),
        "erank": {
            "G_cdr3_pep": round(er_g3, 3),
            "G_cdr12_mhc": round(er_g12, 3),
            "C_cdr3": round(er_c3, 3),
            "C_mhc": round(er_cm, 3),
        },
        "top1_energy_frac": {
            "G_cdr3_pep": round(t1_g3, 4),
            "G_cdr12_mhc": round(t1_g12, 4),
            "C_cdr3": round(t1_c3, 4),
            "C_mhc": round(t1_cm, 4),
        },
    }
    print(
        f"[PHYSICS VERIFIER PASS] bulge/anchor={bulge_to_anchor:.2f}x, COM(3a)={com_3a:.2f} < COM(3b)={com_3b:.2f}, "
        f"erank(G3)={er_g3:.2f}, erank(G12)={er_g12:.2f}, erank(C3)={er_c3:.2f}"
    )
    return report


def eval_cal6_grouped_pauc(scores: np.ndarray, df_cal: pd.DataFrame) -> dict:
    per_ep = {}
    for ep, grp in df_cal.groupby("epitope"):
        idx = grp.index.values
        y = grp["label"].values
        per_ep[ep] = {
            "group": str(grp["group"].iloc[0]),
            "pauc01": float(fast_pauc01(y, scores[idx], max_fpr=0.1)),
        }
    seen_vals = [v["pauc01"] for v in per_ep.values() if v["group"] == "Seen"]
    unseen_vals = [v["pauc01"] for v in per_ep.values() if v["group"] == "Unseen"]
    return {
        "cal_seen_pauc01": float(np.mean(seen_vals)),
        "cal_unseen_pauc01": float(np.mean(unseen_vals)),
        "cal_all6_pauc01": float(np.mean(seen_vals + unseen_vals)),
        "per_epitope": per_ep,
    }


def main():
    phys_report = verify_prior_physics(PRIOR_JSON)

    # Load ONLY Cal-6 rows (Locked-14 strictly untouched!)
    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    cal_mask = imm["split"].str.startswith("cal_").values
    df_cal = imm[cal_mask].reset_index(drop=True)
    assert len(df_cal) == 992, f"Unexpected Cal-6 row count: {len(df_cal)}"

    d = np.load(ROOT / "data_idea_c/features_immrep23.npz")
    phi_tcr = torch.from_numpy(d["phi_tcr"][cal_mask])
    mask_tcr = torch.from_numpy(d["mask_tcr"][cal_mask])
    phi_pep = torch.from_numpy(d["phi_pep"][cal_mask])
    mask_pep = torch.from_numpy(d["mask_pep"][cal_mask])
    phi_mhc = torch.from_numpy(d["phi_mhc"][cal_mask])
    mask_mhc = torch.from_numpy(d["mask_mhc"][cal_mask])
    mj_3p = torch.from_numpy(d["mj_cdr3_pep"][cal_mask])

    model = load_compiled_model(PRIOR_JSON)
    model.eval()
    with torch.no_grad():
        # Precompute pure components (with eta_mj=0 and mj-only) for fast exact scalar grid search
        model.eta_mj.fill_(0.0)
        comp_nomj = model.forward_components(phi_tcr, mask_tcr, phi_pep, mask_pep, phi_mhc, mask_mhc, mj_cdr3_pep=None)
        E_phys3 = comp_nomj["E_cdr3_pep"].numpy()
        E_mhc = comp_nomj["E_cdr12_mhc"].numpy()
        g_anc = comp_nomj["g_anc"].numpy()

        model.eta_mj.fill_(1.0)
        comp_mj = model.forward_components(phi_tcr, mask_tcr, phi_pep, mask_pep, phi_mhc, mask_mhc, mj_cdr3_pep=mj_3p)
        E_mj_only = comp_mj["E_cdr3_pep"].numpy() - E_phys3

    # 1. Regime1_PureZeroShot (0 tuned params: w_cdr3=1.0, w_mhc=0.25, eta_mj=0.5)
    pure_scores = g_anc * (1.0 * (E_phys3 + 0.5 * E_mj_only) + 0.25 * E_mhc)
    pure_res = eval_cal6_grouped_pauc(pure_scores, df_cal)

    # 2. Regime1_Cal3Scalar (3 global scalars tuned strictly on Cal-6 only)
    # Selection objective: balanced mean of Cal-6 Unseen and Cal-6 Seen (avoiding overfitting to 2 unseen eps alone)
    best = None
    grid_logs = []
    for w_cdr3 in [0.5, 1.0, 2.0]:
        for w_mhc in [0.0, 0.1, 0.25, 0.5, 1.0]:
            for eta_mj in [0.0, 0.25, 0.5, 1.0, 2.0]:
                sc = g_anc * (w_cdr3 * (E_phys3 + eta_mj * E_mj_only) + w_mhc * E_mhc)
                res = eval_cal6_grouped_pauc(sc, df_cal)
                # Balanced Cal-6 objective prioritizing Unseen while keeping Seen healthy
                obj = 0.6 * res["cal_unseen_pauc01"] + 0.4 * res["cal_seen_pauc01"]
                entry = {
                    "w_cdr3": w_cdr3,
                    "w_mhc": w_mhc,
                    "eta_mj": eta_mj,
                    "cal_seen_pauc01": round(res["cal_seen_pauc01"], 5),
                    "cal_unseen_pauc01": round(res["cal_unseen_pauc01"], 5),
                    "cal_all6_pauc01": round(res["cal_all6_pauc01"], 5),
                    "obj": round(obj, 6),
                }
                grid_logs.append(entry)
                if best is None or obj > best["obj"]:
                    best = dict(entry, full_res=res)

    cal3_cfg = {
        "schema_version": "1.0",
        "tuned_exclusively_on": "Cal-6 (992 pairs; Locked-14 untouched)",
        "selected_scalars": {
            "w_cdr3": best["w_cdr3"],
            "w_mhc": best["w_mhc"],
            "eta_mj": best["eta_mj"],
        },
        "cal6_metrics": {
            "cal_seen_pauc01": best["cal_seen_pauc01"],
            "cal_unseen_pauc01": best["cal_unseen_pauc01"],
            "cal_all6_pauc01": best["cal_all6_pauc01"],
        },
    }
    (ROOT / "configs/idea_c_regime1_cal3.json").write_text(json.dumps(cal3_cfg, indent=2))

    summary = {
        "physics_verification": phys_report,
        "wsp_audit_zeroshot": compute_wsp_audit_metrics(load_compiled_model(PRIOR_JSON)),
        "Regime1_PureZeroShot_Cal6": pure_res,
        "Regime1_Cal3Scalar_Cal6": {
            "selected_scalars": cal3_cfg["selected_scalars"],
            "metrics": best["full_res"],
            "n_grid_candidates": len(grid_logs),
        },
    }
    (RESULTS_DIR / "phase2_zeroshot_cal6.json").write_text(json.dumps(summary, indent=2))

    print(
        f"[Cal-6] Regime1_PureZeroShot: Seen={pure_res['cal_seen_pauc01']:.4f}, "
        f"Unseen={pure_res['cal_unseen_pauc01']:.4f}, All6={pure_res['cal_all6_pauc01']:.4f}"
    )
    print(
        f"[Cal-6] Regime1_Cal3Scalar (w3={best['w_cdr3']}, wm={best['w_mhc']}, mj={best['eta_mj']}): "
        f"Seen={best['cal_seen_pauc01']:.4f}, Unseen={best['cal_unseen_pauc01']:.4f}, All6={best['cal_all6_pauc01']:.4f}"
    )


if __name__ == "__main__":
    main()
