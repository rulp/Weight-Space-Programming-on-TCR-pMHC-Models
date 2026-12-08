#!/usr/bin/env python3
"""Phase 2 (Step 2.1): Structured Biophysics Weight-Compiler for GlassBoxTCRpMHC (0 Gradient Steps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from idea_c_features import (
    MHC_BPOCKET_INDICES,
    MHC_FPOCKET_INDICES,
    NETMHCPAN_34_POSITIONS,
    N_MHC,
    N_PEP,
    N_PHYS,
    PHYS_CHANNEL_NAMES,
)
from idea_c_model import GlassBoxTCRpMHC, export_wsp_checkpoint


ROOT = Path(__file__).resolve().parent.parent
PRIOR_JSON = ROOT / "configs/idea_c_wsp_prior.json"
EXPORT_DIR = ROOT / "exports/idea_c_zeroshot"


def _make_symmetric_C(entries: Dict[tuple, float]) -> np.ndarray:
    C = np.zeros((N_PHYS, N_PHYS), dtype=np.float32)
    for (i, j), v in entries.items():
        C[i, j] = float(v)
        C[j, i] = float(v)
    return C


def compile_wsp_prior_spec() -> Dict[str, object]:
    """
    Compile biophysical TCR-pMHC compatibility matrices C and docking contact maps G
    purely from structural immunology first principles (0 training examples, 0 grad steps).

    Channels:
      0: net_charge_pH7.4
      1: kyte_doolittle_hydropathy
      2: aromaticity
      3: steric_volume
      4: hbond_donor
      5: hbond_acceptor
      6: grantham_polarity
      7: backbone_flexibility (Gly/Pro)
    """
    # 1. C_cdr3 (8x8 symmetric): CDR3 apex <-> Peptide bulge chemistry
    C_cdr3 = _make_symmetric_C({
        (0, 0): -1.00,  # electrostatic salt bridge (opposite charges attract)
        (1, 1): +0.85,  # hydrophobic core packing
        (2, 2): +0.75,  # aromatic pi-stacking (Tyr/Trp/Phe)
        (3, 3): -0.55,  # steric clash penalty (bulky-on-bulky)
        (4, 5): +0.80,  # H-bond donor <-> acceptor complementarity
        (6, 6): +0.35,  # polar-polar compatibility
        (7, 7): -0.15,  # mild dual-flexibility entropic cost
        (1, 2): +0.35,  # aromatic-hydrophobic packing
        (0, 2): +0.18,  # cation-pi interaction
        (3, 7): +0.35,  # small/flexible Gly accommodates bulky sidechain
        (1, 6): -0.30,  # hydrophobic-polar desolvation mismatch
        (4, 4): -0.20,  # donor-donor repulsion
        (5, 5): -0.20,  # acceptor-acceptor repulsion
    })

    # 2. C_mhc (8x8 symmetric): Germline CDR1/2 <-> MHC alpha1/alpha2 helices
    C_mhc = _make_symmetric_C({
        (0, 0): -0.95,  # salt bridges (conserved Arg/Lys <-> Asp/Glu on MHC helices)
        (1, 1): +0.65,  # hydrophobic helix ridge contacts
        (2, 2): +0.65,  # conserved germline Tyr/Trp aromatic contacts on MHC
        (3, 3): -0.50,  # steric clash penalty
        (4, 5): +0.85,  # germline H-bond network with MHC helices
        (6, 6): +0.35,  # polar complementarity
        (7, 7): -0.10,
        (1, 2): +0.40,  # Tyr/Trp hydrophobic packing
        (3, 7): +0.30,
        (1, 6): -0.25,
        (4, 4): -0.18,
        (5, 5): -0.18,
    })

    # 3. C_anc (8x8 symmetric): Peptide P2 / P_Omega <-> MHC B / F pockets
    C_anc = _make_symmetric_C({
        (0, 0): -0.80,  # B-pocket charged anchor salt bridge (e.g. B*27/B*08/A*11)
        (1, 1): +0.90,  # hydrophobic anchor burial (A*02 L/M/V, F-pocket L/V/I/F/Y)
        (2, 2): +0.60,  # aromatic F-pocket anchors (A*01 Y, B*35 Y/F)
        (3, 3): -0.65,  # pocket volume steric complementarity
        (4, 5): +0.55,  # pocket H-bonds
        (6, 6): +0.25,
        (1, 2): +0.35,
        (3, 7): +0.30,
        (1, 6): -0.35,
    })

    # 4. G_cdr3_pep (14x9 non-negative): Canonical diagonal CDR3a (N-bulge) / CDR3b (C-bulge) docking
    # Rows 0..6: CDR3a (7 apex slots); Rows 7..13: CDR3b (7 apex slots)
    # Cols 0..8: [P1, P2(anc), P3, P4(B1), P5(B2), P6(B3), P7(B4), P8(B5), P_Omega(anc)]
    G_cdr3_pep = np.zeros((14, N_PEP), dtype=np.float32)
    pep_grid = np.arange(N_PEP, dtype=np.float64)
    # Anchor exposure envelope: P2 (1) and P_Omega (8) buried in MHC pockets; central bulge (3..7) exposed
    pep_exposure = np.array([0.32, 0.08, 0.65, 1.00, 1.05, 1.05, 1.00, 0.80, 0.08], dtype=np.float64)

    for i in range(7):
        # CDR3a loop: sharp position-specific diagonal ridge across P2..P5.5 (slots 2..5)
        apex_a = np.exp(-0.5 * ((i - 3.0) / 2.8) ** 2)
        center_a = 1.8 + 0.58 * i  # 1.80 .. 5.28
        ridge_a = np.exp(-0.5 * ((pep_grid - center_a) / 0.48) ** 2)
        G_cdr3_pep[i, :] = (apex_a * ridge_a * pep_exposure).astype(np.float32)

        # CDR3b loop: sharp position-specific diagonal ridge across P4..P7.6 (slots 4..7)
        apex_b = np.exp(-0.5 * ((i - 3.0) / 2.8) ** 2)
        center_b = 3.9 + 0.58 * i  # 3.90 .. 7.38
        ridge_b = np.exp(-0.5 * ((pep_grid - center_b) / 0.48) ** 2)
        G_cdr3_pep[7 + i, :] = (apex_b * ridge_b * pep_exposure).astype(np.float32)

    # Normalize Frobenius norm to clean interpretable scale (~4.0)
    G_cdr3_pep = (G_cdr3_pep / np.linalg.norm(G_cdr3_pep) * 4.0).astype(np.float32)

    # 5. G_cdr12_mhc (24x34 non-negative): Canonical germline TCR docking on MHC alpha1/alpha2 helices
    # Rows: 0..5 CDR1a, 6..11 CDR2a, 12..17 CDR1b, 18..23 CDR2b
    G_cdr12_mhc = np.zeros((24, N_MHC), dtype=np.float32)
    pos_to_idx = {p: idx for idx, p in enumerate(NETMHCPAN_34_POSITIONS)}

    def _helix_ridge(row_start: int, target_positions: List[int], width: float = 0.65):
        idxs = [pos_to_idx[p] for p in target_positions]
        m = len(idxs)
        for r in range(6):
            apex = np.exp(-0.5 * ((r - 2.5) / 2.6) ** 2)
            c = (r / 5.0) * (m - 1)
            for k, col in enumerate(idxs):
                w = apex * np.exp(-0.5 * ((k - c) / width) ** 2)
                G_cdr12_mhc[row_start + r, col] += float(w)

    # Canonical TCR-pMHC docking orientation (Rudolph et al. 2006 / Rossjohn et al. 2015):
    # CDR1a -> N-term alpha1 + C-term alpha2 (peptide P1-P3 edge)
    _helix_ridge(0, [59, 62, 66, 159, 163, 167, 171], width=0.65)
    # CDR2a -> central/C-term alpha2 helix
    _helix_ridge(6, [147, 150, 152, 156, 158, 159, 163, 167], width=0.65)
    # CDR1b -> C-term alpha1 helix (peptide P7-P8 edge)
    _helix_ridge(12, [69, 70, 73, 76, 77, 80, 81, 84], width=0.65)
    # CDR2b -> central alpha1 helix
    _helix_ridge(18, [62, 63, 66, 67, 69, 70, 73, 76], width=0.65)

    # Mild floor baseline (0.03) on remaining groove residues so zero rows/cols never occur
    G_cdr12_mhc = np.maximum(G_cdr12_mhc, 0.02).astype(np.float32)
    G_cdr12_mhc = (G_cdr12_mhc / np.linalg.norm(G_cdr12_mhc) * 6.0).astype(np.float32)

    # 6. G_anc (2x34 non-negative): P2 -> B-pocket, P_Omega -> F-pocket
    G_anc = np.zeros((2, N_MHC), dtype=np.float32)
    G_anc[0, MHC_BPOCKET_INDICES] = 1.0 / len(MHC_BPOCKET_INDICES)
    G_anc[1, MHC_FPOCKET_INDICES] = 1.0 / len(MHC_FPOCKET_INDICES)

    spec = {
        "schema_version": "1.0",
        "compiler_source": "WSP_biophysics_compiler_v1",
        "phys_channels": PHYS_CHANNEL_NAMES,
        "physical_constraints": {
            "electrostatic_salt_bridge": "C[charge, charge] < 0 (opposite charges attract)",
            "hydrophobic_packing": "C[hydropathy, hydropathy] > 0 (hydrophobic core complementarity)",
            "aromatic_pi_stacking": "C[aromaticity, aromaticity] > 0",
            "steric_clash_penalty": "C[steric_volume, steric_volume] < 0 (bulky-on-bulky clash)",
            "hbond_complementarity": "C[hbond_donor, hbond_acceptor] > 0 and C[hbond_acceptor, hbond_donor] > 0",
        },
        "docking_geometry_priors": {
            "cdr3a_preferred_peptide_slots": [2, 3, 4],
            "cdr3b_preferred_peptide_slots": [4, 5, 6, 7],
            "anchor_suppression_slots": [1, 8],
            "cdr1a_2a_preferred_mhc_helix": "alpha2_and_nterm_alpha1",
            "cdr1b_2b_preferred_mhc_helix": "alpha1_and_cterm_alpha2",
        },
        "default_scalars": {
            "w_cdr3": 1.0,
            "w_mhc": 0.25,
            "eta_mj": 0.5,
            "gamma_0": 0.0,
        },
        "tensors": {
            "C_cdr3": np.round(C_cdr3, 6).tolist(),
            "C_mhc": np.round(C_mhc, 6).tolist(),
            "C_anc": np.round(C_anc, 6).tolist(),
            "G_cdr3_pep": np.round(G_cdr3_pep, 6).tolist(),
            "G_cdr12_mhc": np.round(G_cdr12_mhc, 6).tolist(),
            "G_anc": np.round(G_anc, 6).tolist(),
        },
    }
    return spec


def load_compiled_model(spec_path: Path = PRIOR_JSON) -> GlassBoxTCRpMHC:
    spec = json.loads(spec_path.read_text())
    sc = spec["default_scalars"]
    t = spec["tensors"]
    model = GlassBoxTCRpMHC(
        init_w_cdr3=sc["w_cdr3"],
        init_w_mhc=sc["w_mhc"],
        init_eta_mj=sc["eta_mj"],
    )
    with torch.no_grad():
        model.C_cdr3.copy_(torch.tensor(t["C_cdr3"], dtype=torch.float32))
        model.C_mhc.copy_(torch.tensor(t["C_mhc"], dtype=torch.float32))
        model.C_anc.copy_(torch.tensor(t["C_anc"], dtype=torch.float32))
        model.G_cdr3_pep.copy_(torch.tensor(t["G_cdr3_pep"], dtype=torch.float32))
        model.G_cdr12_mhc.copy_(torch.tensor(t["G_cdr12_mhc"], dtype=torch.float32))
        model.G_anc.copy_(torch.tensor(t["G_anc"], dtype=torch.float32))
        model.gamma_0.fill_(float(sc["gamma_0"]))
    return model


def main():
    spec = compile_wsp_prior_spec()
    PRIOR_JSON.parent.mkdir(parents=True, exist_ok=True)
    PRIOR_JSON.write_text(json.dumps(spec, indent=2))

    model = load_compiled_model(PRIOR_JSON)
    export_wsp_checkpoint(
        model,
        EXPORT_DIR,
        model_id="idea_c_zeroshot",
        extra_meta={"source": str(PRIOR_JSON.relative_to(ROOT)), "grad_steps": 0},
    )
    print(f"Compiled WSP prior -> {PRIOR_JSON}")
    print(f"Exported zero-shot checkpoint -> {EXPORT_DIR} ({model.count_params()} params)")


if __name__ == "__main__":
    main()
