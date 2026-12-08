#!/usr/bin/env python3
"""Phase 1 Mandatory Architecture Unit Tests:
  1. Zero-TCR invariance: s_biophys(0, P, M) == 0.0 identically (max|s| < 1e-12) for GlassBox & Residual3A
  2. Shuffled-TCR / peptide-only dummy invariance: constant (P, M) rank-invariance of g_anc + AUROC == 0.5000
  3. Drop-in 3D structural hook G_3d_override works seamlessly without rewriting chemistry
  4. WSP safetensors export + Day-1 audit metrics sanity
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from idea_c_model import (
    ConcatMLPBaseline,
    GlassBoxResidual3A,
    GlassBoxTCRpMHC,
    compute_wsp_audit_metrics,
    export_wsp_checkpoint,
)


def _load_immrep_tensors():
    d = np.load(ROOT / "data_idea_c/features_immrep23.npz")
    return {
        "phi_tcr": torch.from_numpy(d["phi_tcr"]),
        "mask_tcr": torch.from_numpy(d["mask_tcr"]),
        "phi_pep": torch.from_numpy(d["phi_pep"]),
        "mask_pep": torch.from_numpy(d["mask_pep"]),
        "phi_mhc": torch.from_numpy(d["phi_mhc"]),
        "mask_mhc": torch.from_numpy(d["mask_mhc"]),
        "mj_cdr3_pep": torch.from_numpy(d["mj_cdr3_pep"]),
        "labels": d["labels"],
    }


def _random_init_glassbox(seed: int = 7) -> GlassBoxTCRpMHC:
    torch.manual_seed(seed)
    m = GlassBoxTCRpMHC()
    with torch.no_grad():
        m.G_cdr3_pep.uniform_(0.1, 1.0)
        m.G_cdr12_mhc.uniform_(0.1, 1.0)
        m.G_anc.uniform_(0.1, 1.0)
        m.C_cdr3.normal_(0.0, 0.5)
        m.C_mhc.normal_(0.0, 0.5)
        m.C_anc.normal_(0.0, 0.5)
    return m


def test_zero_tcr_invariance():
    data = _load_immrep_tensors()
    m = _random_init_glassbox(11)
    m.eval()

    zero_tcr = torch.zeros_like(data["phi_tcr"])
    zero_mj = torch.zeros_like(data["mj_cdr3_pep"])
    with torch.no_grad():
        s = m(
            zero_tcr, data["mask_tcr"],
            data["phi_pep"], data["mask_pep"],
            data["phi_mhc"], data["mask_mhc"],
            mj_cdr3_pep=zero_mj,
        )
    max_abs = float(s.abs().max().item())
    assert max_abs < 1e-12, f"Zero-TCR violation in GlassBoxTCRpMHC: max|s|={max_abs}"

    # Verify same exact invariance on Regime 3A (Frozen GlassBox + Bilinear Residual)
    m3a = GlassBoxResidual3A(m, rank=4, eps=0.35)
    m3a.eval()
    assert m3a.residual_param_count() <= 5000, f"Too many residual params: {m3a.residual_param_count()}"
    with torch.no_grad():
        s3a = m3a(
            zero_tcr, data["mask_tcr"],
            data["phi_pep"], data["mask_pep"],
            data["phi_mhc"], data["mask_mhc"],
            mj_cdr3_pep=zero_mj,
        )
    max_abs_3a = float(s3a.abs().max().item())
    assert max_abs_3a < 1e-12, f"Zero-TCR violation in GlassBoxResidual3A: max|s|={max_abs_3a}"

    print(f"[PASS] Zero-TCR invariance: GlassBox max|s|={max_abs:.2e}, Residual3A max|s|={max_abs_3a:.2e} (resid params={m3a.residual_param_count()})")


def test_anchor_gate_and_peptide_only_auroc():
    data = _load_immrep_tensors()
    m = _random_init_glassbox(19)
    m.eval()

    # Peptide-only dummy (zero TCR features) -> constant 0.0 -> exact AUROC 0.5000
    zero_tcr = torch.zeros_like(data["phi_tcr"])
    zero_mj = torch.zeros_like(data["mj_cdr3_pep"])
    with torch.no_grad():
        s_dummy = m(
            zero_tcr, data["mask_tcr"],
            data["phi_pep"], data["mask_pep"],
            data["phi_mhc"], data["mask_mhc"],
            mj_cdr3_pep=zero_mj,
        ).numpy()
    auroc_dummy = float(roc_auc_score(data["labels"], s_dummy))
    assert abs(auroc_dummy - 0.5) < 1e-12, f"Peptide-only dummy AUROC={auroc_dummy}"

    # Verify g_anc strictly in (0.5, 1.5) and preserves within-epitope TCR ranking identically
    with torch.no_grad():
        comp = m.forward_components(
            data["phi_tcr"], data["mask_tcr"],
            data["phi_pep"], data["mask_pep"],
            data["phi_mhc"], data["mask_mhc"],
            mj_cdr3_pep=data["mj_cdr3_pep"],
        )
    g_anc = comp["g_anc"].numpy()
    assert float(g_anc.min()) > 0.5 and float(g_anc.max()) < 1.5
    raw_lin = (m.w_cdr3 * comp["E_cdr3_pep"] + m.w_mhc * comp["E_cdr12_mhc"]).detach().numpy()
    full_s = comp["score"].numpy()

    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    for ep, grp in imm.groupby("epitope"):
        idx = grp.index.values
        # Within fixed (epitope, hla), g_anc is strictly constant positive scalar -> AUROC identical!
        auc_raw = roc_auc_score(data["labels"][idx], raw_lin[idx])
        auc_full = roc_auc_score(data["labels"][idx], full_s[idx])
        assert abs(auc_raw - auc_full) < 1e-12, f"g_anc altered within-epitope ranking on {ep}: {auc_raw} vs {auc_full}"

    # Verify centered TCR gives zero mean under fixed (P, M)
    centered_tcr = data["phi_tcr"][:200] - data["phi_tcr"][:200].mean(dim=0, keepdim=True)
    ones_mask = torch.ones_like(data["mask_tcr"][:200])
    rep_pep = data["phi_pep"][:1].expand(200, -1, -1)
    rep_pmask = data["mask_pep"][:1].expand(200, -1)
    rep_mhc = data["phi_mhc"][:1].expand(200, -1, -1)
    rep_mmask = data["mask_mhc"][:1].expand(200, -1)
    with torch.no_grad():
        s_centered = m(centered_tcr, ones_mask, rep_pep, rep_pmask, rep_mhc, rep_mmask, mj_cdr3_pep=None)
    assert abs(float(s_centered.mean().item())) < 1e-6, f"Non-zero mean under centered TCR: {s_centered.mean().item()}"

    print(f"[PASS] Peptide-only AUROC={auroc_dummy:.4f}, g_anc in [{g_anc.min():.3f}, {g_anc.max():.3f}], exact within-epitope rank preservation")


def test_dropin_3d_hook_and_wsp_export():
    data = _load_immrep_tensors()
    m = _random_init_glassbox(23)
    m.eval()
    B = 32
    with torch.no_grad():
        s_canonical = m(
            data["phi_tcr"][:B], data["mask_tcr"][:B],
            data["phi_pep"][:B], data["mask_pep"][:B],
            data["phi_mhc"][:B], data["mask_mhc"][:B],
            mj_cdr3_pep=data["mj_cdr3_pep"][:B],
        )
        # Passing exact canonical G as G_3d_override gives bit-identical result
        G_same = m.G_cdr3_pep.unsqueeze(0).expand(B, -1, -1)
        s_same = m(
            data["phi_tcr"][:B], data["mask_tcr"][:B],
            data["phi_pep"][:B], data["mask_pep"][:B],
            data["phi_mhc"][:B], data["mask_mhc"][:B],
            mj_cdr3_pep=data["mj_cdr3_pep"][:B],
            G_3d_override=G_same,
        )
        assert float((s_canonical - s_same).abs().max().item()) < 1e-6

        # Passing custom per-complex 3D contact map cleanly overrides canonical G
        torch.manual_seed(99)
        G_custom = torch.rand(B, 14, 9)
        s_custom = m(
            data["phi_tcr"][:B], data["mask_tcr"][:B],
            data["phi_pep"][:B], data["mask_pep"][:B],
            data["phi_mhc"][:B], data["mask_mhc"][:B],
            mj_cdr3_pep=data["mj_cdr3_pep"][:B],
            G_3d_override=G_custom,
        )
        assert float((s_canonical - s_custom).abs().max().item()) > 1e-3

    # Export to temp dir and verify safetensors + manifest + audit metrics
    with tempfile.TemporaryDirectory() as td:
        st_path = export_wsp_checkpoint(m, Path(td), "idea_c_test")
        with safe_open(str(st_path), framework="numpy") as f:
            keys = set(f.keys())
        assert {"G_cdr3_pep", "G_cdr12_mhc", "C_cdr3", "C_mhc", "C_anc"}.issubset(keys)
        manifest = json.loads((Path(td) / "layer_manifest.json").read_text())
        assert manifest["total_params"] == m.count_params()
        audit = compute_wsp_audit_metrics(m)
        assert audit["erank"]["G_cdr3_pep"] > 1.0

    # Smoke test ConcatMLPBaseline forward & audit
    mlp = ConcatMLPBaseline()
    with torch.no_grad():
        s_mlp = mlp(
            data["phi_tcr"][:B], data["mask_tcr"][:B],
            data["phi_pep"][:B], data["mask_pep"][:B],
            data["phi_mhc"][:B], data["mask_mhc"][:B],
        )
    assert s_mlp.shape == (B,)
    mlp_audit = compute_wsp_audit_metrics(mlp)
    assert "linear_readout_mer" in mlp_audit

    print(f"[PASS] Drop-in G_3d_override hook, WSP safetensors export ({m.count_params()} core params), and ConcatMLP smoke test")


if __name__ == "__main__":
    test_zero_tcr_invariance()
    test_anchor_gate_and_peptide_only_auroc()
    test_dropin_3d_hook_and_wsp_export()
    print("\nALL PHASE 1 INVARIANCE TESTS PASSED.")
