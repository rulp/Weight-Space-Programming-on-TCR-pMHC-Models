#!/usr/bin/env python3
"""Phase 1: Pure Factorized Bilinear Glass-Box Architecture (GlassBoxTCRpMHC),
Frozen-Prior Bilinear Residual (GlassBoxResidual3A), Concat-MLP Control, and WSP Export/Audit helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

from idea_c_features import (
    CDR12_INDICES,
    CDR3_INDICES,
    MHC_BPOCKET_INDICES,
    MHC_FPOCKET_INDICES,
    N_MHC,
    N_PEP,
    N_PHYS,
    N_TCR,
)


def matrix_effective_rank(mat: np.ndarray) -> Tuple[float, float]:
    """Return (effective_rank, top1_energy_frac) via SVD."""
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim != 2:
        a = a.reshape(a.shape[0], -1)
    s = np.linalg.svd(a, compute_uv=False)
    e = s ** 2
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 0.0, 0.0
    p = e / tot
    p_pos = p[p > 1e-18]
    erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    top1 = float(p[0])
    return erank, top1


class GlassBoxTCRpMHC(nn.Module):
    """
    Strictly factorized bilinear residue-contact energy model (~1,206 core params).
    Zero standalone additive peptide/MHC terms -> marginal shortcuts impossible by construction.
    Supports drop-in 3D structural contact override `G_3d_override` of shape (B, 14, 9).
    """

    def __init__(self, init_w_cdr3: float = 1.0, init_w_mhc: float = 0.25, init_eta_mj: float = 0.5):
        super().__init__()
        # Spatial docking contact maps
        self.G_cdr3_pep = nn.Parameter(torch.zeros(14, N_PEP))
        self.G_cdr12_mhc = nn.Parameter(torch.zeros(24, N_MHC))
        self.G_anc = nn.Parameter(torch.zeros(2, N_MHC))

        # 8x8 symmetric physicochemical compatibility matrices (symmetrized in forward)
        self.C_cdr3 = nn.Parameter(torch.zeros(N_PHYS, N_PHYS))
        self.C_mhc = nn.Parameter(torch.zeros(N_PHYS, N_PHYS))
        self.C_anc = nn.Parameter(torch.zeros(N_PHYS, N_PHYS))

        # Global energy scale weights (zero additive bias on logit!)
        self.w_cdr3 = nn.Parameter(torch.tensor(float(init_w_cdr3)))
        self.w_mhc = nn.Parameter(torch.tensor(float(init_w_mhc)))
        self.eta_mj = nn.Parameter(torch.tensor(float(init_eta_mj)))
        self.gamma_0 = nn.Parameter(torch.tensor(0.0))

        # Index buffers for fast slicing and anchor pocket masking
        self.register_buffer("cdr3_idx", torch.tensor(CDR3_INDICES, dtype=torch.long))
        self.register_buffer("cdr12_idx", torch.tensor(CDR12_INDICES, dtype=torch.long))

        anc_mask = torch.zeros(2, N_MHC, dtype=torch.float32)
        anc_mask[0, MHC_BPOCKET_INDICES] = 1.0  # P2 -> B-pocket
        anc_mask[1, MHC_FPOCKET_INDICES] = 1.0  # P_Omega -> F-pocket
        self.register_buffer("anc_pocket_mask", anc_mask)

    def sym_C_cdr3(self) -> torch.Tensor:
        return 0.5 * (self.C_cdr3 + self.C_cdr3.t())

    def sym_C_mhc(self) -> torch.Tensor:
        return 0.5 * (self.C_mhc + self.C_mhc.t())

    def sym_C_anc(self) -> torch.Tensor:
        return 0.5 * (self.C_anc + self.C_anc.t())

    def forward_components(
        self,
        phi_tcr: torch.Tensor,
        mask_tcr: torch.Tensor,
        phi_pep: torch.Tensor,
        mask_pep: torch.Tensor,
        phi_mhc: torch.Tensor,
        mask_mhc: torch.Tensor,
        mj_cdr3_pep: Optional[torch.Tensor] = None,
        G_3d_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Slice canonical TCR regions
        phi_cdr3 = phi_tcr[:, self.cdr3_idx, :]   # (B, 14, 8)
        mask_cdr3 = mask_tcr[:, self.cdr3_idx]    # (B, 14)
        phi_cdr12 = phi_tcr[:, self.cdr12_idx, :] # (B, 24, 8)
        mask_cdr12 = mask_tcr[:, self.cdr12_idx]  # (B, 24)

        # 1. CDR3ab <-> Peptide bulge bilinear contact energy
        C3 = self.sym_C_cdr3()
        phys_3p = torch.einsum("bac,cd,bpd->bap", phi_cdr3, C3, phi_pep)  # (B, 14, 9)
        if mj_cdr3_pep is not None:
            pair_e_3p = phys_3p + self.eta_mj * mj_cdr3_pep
        else:
            pair_e_3p = phys_3p

        pair_mask_3p = mask_cdr3.unsqueeze(2) * mask_pep.unsqueeze(1)  # (B, 14, 9)
        if G_3d_override is not None:
            G_3p_raw = G_3d_override * pair_mask_3p
        else:
            G_3p_raw = self.G_cdr3_pep.unsqueeze(0) * pair_mask_3p
        denom_3p = G_3p_raw.abs().sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        G_3p_tilde = G_3p_raw / denom_3p
        E_cdr3_pep = (G_3p_tilde * pair_e_3p).sum(dim=(1, 2))

        # 2. Germline CDR1/2ab <-> MHC alpha1/alpha2 groove bilinear contact energy
        Cm = self.sym_C_mhc()
        phys_12m = torch.einsum("bgc,cd,bhd->bgh", phi_cdr12, Cm, phi_mhc)  # (B, 24, 34)
        pair_mask_12m = mask_cdr12.unsqueeze(2) * mask_mhc.unsqueeze(1)
        G_12m_raw = self.G_cdr12_mhc.unsqueeze(0) * pair_mask_12m
        denom_12m = G_12m_raw.abs().sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        G_12m_tilde = G_12m_raw / denom_12m
        E_cdr12_mhc = (G_12m_tilde * phys_12m).sum(dim=(1, 2))

        # 3. Multiplicative Anchor-Pocket gate g_anc(P, M) in (0.5, 1.5)
        phi_anc = phi_pep[:, [1, 8], :]   # (B, 2, 8): P2 and P_Omega
        mask_anc = mask_pep[:, [1, 8]]    # (B, 2)
        Ca = self.sym_C_anc()
        phys_anc = torch.einsum("bpc,cd,bhd->bph", phi_anc, Ca, phi_mhc)  # (B, 2, 34)
        pair_mask_anc = mask_anc.unsqueeze(2) * mask_mhc.unsqueeze(1) * self.anc_pocket_mask.unsqueeze(0)
        G_anc_raw = self.G_anc.unsqueeze(0) * pair_mask_anc
        denom_anc = G_anc_raw.abs().sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        G_anc_tilde = G_anc_raw / denom_anc
        E_anc = (G_anc_tilde * phys_anc).sum(dim=(1, 2))
        g_anc = 0.5 + torch.sigmoid(self.gamma_0 + E_anc)  # strictly in (0.5, 1.5)

        score = g_anc * (self.w_cdr3 * E_cdr3_pep + self.w_mhc * E_cdr12_mhc)
        return {
            "score": score,
            "E_cdr3_pep": E_cdr3_pep,
            "E_cdr12_mhc": E_cdr12_mhc,
            "g_anc": g_anc,
        }

    def forward(
        self,
        phi_tcr: torch.Tensor,
        mask_tcr: torch.Tensor,
        phi_pep: torch.Tensor,
        mask_pep: torch.Tensor,
        phi_mhc: torch.Tensor,
        mask_mhc: torch.Tensor,
        mj_cdr3_pep: Optional[torch.Tensor] = None,
        G_3d_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_components(
            phi_tcr, mask_tcr, phi_pep, mask_pep, phi_mhc, mask_mhc,
            mj_cdr3_pep=mj_cdr3_pep, G_3d_override=G_3d_override,
        )["score"]

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def spectral_penalty(self, tau_top1: float = 0.45) -> torch.Tensor:
        """Spectral anti-collapse penalty on G_cdr3_pep, G_cdr12_mhc, C_cdr3, C_mhc."""
        pen = torch.tensor(0.0, device=self.G_cdr3_pep.device)
        for mat in (self.G_cdr3_pep, self.G_cdr12_mhc, self.sym_C_cdr3(), self.sym_C_mhc()):
            s = torch.linalg.svdvals(mat)
            e = s ** 2
            top1 = e[0] / e.sum().clamp(min=1e-8)
            pen = pen + torch.relu(top1 - tau_top1) ** 2
        return pen


class GlassBoxResidual3A(nn.Module):
    """
    Regime 3A: Frozen WSP Glass-Box + Compact Low-Rank Bilinear Residual (<= 5,000 params).
    s(T, P, M) = s_WSP_frozen(T, P, M) + eps * s_resid(T, P, M)
    Zero biases and zero additive marginal terms -> s_resid(0, P, M) == 0.0 identically.
    """

    def __init__(self, frozen_base: GlassBoxTCRpMHC, rank: int = 4, eps: float = 0.2):
        super().__init__()
        self.base = frozen_base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.eps = float(eps)

        # TCR features: 38*8 = 304 + CDR3a/b local adjacent dipeptide diffs (6 + 6)*8 = 96 -> 400 dims
        self.d_tcr = N_TCR * N_PHYS + 12 * N_PHYS  # 400
        # pMHC features: 9*8 = 72 + peptide adjacent diffs 8*8 = 64 + 34*8 = 272 -> 408 dims
        self.d_pmhc = N_PEP * N_PHYS + (N_PEP - 1) * N_PHYS + N_MHC * N_PHYS  # 408

        self.U_tcr = nn.Linear(self.d_tcr, self.rank, bias=False)
        self.V_pmhc = nn.Linear(self.d_pmhc, self.rank, bias=False)
        # Small balanced init so residual starts near 0 without distorting frozen WSP prior
        nn.init.normal_(self.U_tcr.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.V_pmhc.weight, mean=0.0, std=0.02)

    def _build_tcr_feat(self, phi_tcr: torch.Tensor, mask_tcr: torch.Tensor) -> torch.Tensor:
        B = phi_tcr.shape[0]
        x = phi_tcr * mask_tcr.unsqueeze(-1)
        # Adjacent dipeptide differences in CDR3a (12..18) and CDR3b (31..37)
        c3a = x[:, 12:19, :]
        m3a = mask_tcr[:, 12:19]
        da = (c3a[:, 1:, :] - c3a[:, :-1, :]) * (m3a[:, 1:] * m3a[:, :-1]).unsqueeze(-1)

        c3b = x[:, 31:38, :]
        m3b = mask_tcr[:, 31:38]
        db = (c3b[:, 1:, :] - c3b[:, :-1, :]) * (m3b[:, 1:] * m3b[:, :-1]).unsqueeze(-1)

        return torch.cat([x.reshape(B, -1), da.reshape(B, -1), db.reshape(B, -1)], dim=1)

    def _build_pmhc_feat(
        self,
        phi_pep: torch.Tensor,
        mask_pep: torch.Tensor,
        phi_mhc: torch.Tensor,
        mask_mhc: torch.Tensor,
    ) -> torch.Tensor:
        B = phi_pep.shape[0]
        xp = phi_pep * mask_pep.unsqueeze(-1)
        dp = (xp[:, 1:, :] - xp[:, :-1, :]) * (mask_pep[:, 1:] * mask_pep[:, :-1]).unsqueeze(-1)
        xm = phi_mhc * mask_mhc.unsqueeze(-1)
        return torch.cat([xp.reshape(B, -1), dp.reshape(B, -1), xm.reshape(B, -1)], dim=1)

    def forward(
        self,
        phi_tcr: torch.Tensor,
        mask_tcr: torch.Tensor,
        phi_pep: torch.Tensor,
        mask_pep: torch.Tensor,
        phi_mhc: torch.Tensor,
        mask_mhc: torch.Tensor,
        mj_cdr3_pep: Optional[torch.Tensor] = None,
        G_3d_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            s_base = self.base(
                phi_tcr, mask_tcr, phi_pep, mask_pep, phi_mhc, mask_mhc,
                mj_cdr3_pep=mj_cdr3_pep, G_3d_override=G_3d_override,
            )
        ft = self._build_tcr_feat(phi_tcr, mask_tcr)
        fp = self._build_pmhc_feat(phi_pep, mask_pep, phi_mhc, mask_mhc)
        zt = self.U_tcr(ft)   # (B, r)
        zp = self.V_pmhc(fp)  # (B, r)
        s_resid = (zt * zp).sum(dim=-1) / math.sqrt(self.rank)
        return s_base + self.eps * s_resid

    def residual_param_count(self) -> int:
        return sum(p.numel() for p in (self.U_tcr.weight, self.V_pmhc.weight))

    def spectral_penalty(self, tau_top1: float = 0.55) -> torch.Tensor:
        """Prevent rank-1 collapse of the residual bilinear operator U^T V."""
        # Low-rank SVD via QR / Gram matrix (4x4) for speed
        UtU = self.U_tcr.weight @ self.U_tcr.weight.t()   # (r, r)
        VtV = self.V_pmhc.weight @ self.V_pmhc.weight.t() # (r, r)
        # Singular values squared of U^T V equal eigenvalues of (U U^T)(V V^T)
        eig = torch.linalg.eigvalsh(0.5 * (UtU @ VtV + VtV @ UtU)).clamp(min=0.0)
        top1 = eig.max() / eig.sum().clamp(min=1e-8)
        return torch.relu(top1 - tau_top1) ** 2


class ConcatMLPBaseline(nn.Module):
    """Control C: Standard Concatenation MLP on identical (phi_tcr, phi_pep, phi_mhc) features."""

    def __init__(self, hidden1: int = 64, hidden2: int = 32, dropout: float = 0.1):
        super().__init__()
        self.d_in = (N_TCR + N_PEP + N_MHC) * N_PHYS  # 648
        self.fc1 = nn.Linear(self.d_in, hidden1)
        self.act1 = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.act2 = nn.ReLU()
        self.out = nn.Linear(hidden2, 1)

    def forward(
        self,
        phi_tcr: torch.Tensor,
        mask_tcr: torch.Tensor,
        phi_pep: torch.Tensor,
        mask_pep: torch.Tensor,
        phi_mhc: torch.Tensor,
        mask_mhc: torch.Tensor,
        mj_cdr3_pep: Optional[torch.Tensor] = None,
        G_3d_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = phi_tcr.shape[0]
        x = torch.cat(
            [
                (phi_tcr * mask_tcr.unsqueeze(-1)).reshape(B, -1),
                (phi_pep * mask_pep.unsqueeze(-1)).reshape(B, -1),
                (phi_mhc * mask_mhc.unsqueeze(-1)).reshape(B, -1),
            ],
            dim=1,
        )
        h = self.drop(self.act1(self.fc1(x)))
        h = self.act2(self.fc2(h))
        return self.out(h).squeeze(-1)


def compute_wsp_audit_metrics(
    model: nn.Module,
    ref_wsp_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    """
    Day-1 compatible Weight-Space Audit Metrics for Idea C models:
      - erank & top1_energy_frac for G_cdr3_pep, G_cdr12_mhc, C_cdr3, C_mhc (and residual U^T V if Regime 3A)
      - MER and dim_normalized_MER across CDR3a, CDR3b, CDR1/2, Peptide, MHC
      - 5 biophysical sign checks on C_cdr3
      - Relative Frobenius drift ||theta - theta_WSP||_F / ||theta_WSP||_F
    """
    out: Dict[str, object] = {}

    if isinstance(model, GlassBoxResidual3A):
        base = model.base
        out["model_class"] = "GlassBoxResidual3A"
        U = model.U_tcr.weight.detach().cpu().numpy().astype(np.float64)   # (r, 400)
        V = model.V_pmhc.weight.detach().cpu().numpy().astype(np.float64)  # (r, 408)
        M_res = U.T @ V
        er_res, t1_res = matrix_effective_rank(M_res)
        out["residual_UV_erank"] = round(er_res, 4)
        out["residual_UV_top1_frac"] = round(t1_res, 4)
        out["residual_frob_norm"] = round(float(np.linalg.norm(M_res)), 5)
        # Residual TCR slice energy shares
        e_u = float(np.sum(U ** 2)) + 1e-12
        e_cdr12 = float(np.sum(U[:, 0:96] ** 2) + np.sum(U[:, 152:248] ** 2))
        e_cdr3a = float(np.sum(U[:, 96:152] ** 2) + np.sum(U[:, 304:352] ** 2))
        e_cdr3b = float(np.sum(U[:, 248:304] ** 2) + np.sum(U[:, 352:400] ** 2))
        e_v = float(np.sum(V ** 2)) + 1e-12
        e_pep = float(np.sum(V[:, :136] ** 2))
        e_mhc = float(np.sum(V[:, 136:] ** 2))
        out["residual_mer"] = {
            "cdr3a": round(e_cdr3a / e_u, 4),
            "cdr3b": round(e_cdr3b / e_u, 4),
            "cdr12": round(e_cdr12 / e_u, 4),
            "peptide": round(e_pep / e_v, 4),
            "mhc": round(e_mhc / e_v, 4),
        }
    elif isinstance(model, GlassBoxTCRpMHC):
        base = model
        out["model_class"] = "GlassBoxTCRpMHC"
    elif isinstance(model, ConcatMLPBaseline):
        out["model_class"] = "ConcatMLPBaseline"
        W1 = model.fc1.weight.detach().cpu().numpy().astype(np.float64)  # (64, 648)
        W2 = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        W3 = model.out.weight.detach().cpu().numpy().astype(np.float64)
        W_eff = (W3 @ W2 @ W1).ravel()
        tot_raw = float(np.sum(W1 ** 2)) + 1e-12
        tot_eff = float(np.sum(W_eff ** 2)) + 1e-12
        slices = {
            "cdr12": list(range(0, 96)) + list(range(152, 248)),
            "cdr3a": list(range(96, 152)),
            "cdr3b": list(range(248, 304)),
            "peptide": list(range(304, 376)),
            "mhc": list(range(376, 648)),
        }
        raw_mer, eff_mer, eff_dim_mer = {}, {}, {}
        for k, idxs in slices.items():
            raw_mer[k] = round(float(np.sum(W1[:, idxs] ** 2)) / tot_raw, 4)
            ef = float(np.sum(W_eff[idxs] ** 2)) / tot_eff
            eff_mer[k] = round(ef, 4)
            eff_dim_mer[k] = round(ef / (len(idxs) / 648.0), 4)
        er_w1, t1_w1 = matrix_effective_rank(W1)
        out["fc1_erank"] = round(er_w1, 4)
        out["fc1_top1_frac"] = round(t1_w1, 4)
        out["raw_mer"] = raw_mer
        out["linear_readout_mer"] = eff_mer
        out["linear_readout_dim_mer"] = eff_dim_mer
        return out
    else:
        raise TypeError(f"Unsupported model class: {type(model)}")

    # Audit core GlassBoxTCRpMHC parameters
    G3 = base.G_cdr3_pep.detach().cpu().numpy().astype(np.float64)
    G12 = base.G_cdr12_mhc.detach().cpu().numpy().astype(np.float64)
    C3 = base.sym_C_cdr3().detach().cpu().numpy().astype(np.float64)
    Cm = base.sym_C_mhc().detach().cpu().numpy().astype(np.float64)

    er_g3, t1_g3 = matrix_effective_rank(G3)
    er_g12, t1_g12 = matrix_effective_rank(G12)
    er_c3, t1_c3 = matrix_effective_rank(C3)
    er_cm, t1_cm = matrix_effective_rank(Cm)

    out["erank"] = {
        "G_cdr3_pep": round(er_g3, 4),
        "G_cdr12_mhc": round(er_g12, 4),
        "C_cdr3": round(er_c3, 4),
        "C_mhc": round(er_cm, 4),
    }
    out["top1_energy_frac"] = {
        "G_cdr3_pep": round(t1_g3, 4),
        "G_cdr12_mhc": round(t1_g12, 4),
        "C_cdr3": round(t1_c3, 4),
        "C_mhc": round(t1_cm, 4),
    }

    # Branch MER (CDR3a vs CDR3b inside G_cdr3_pep; CDR3-pep vs CDR12-mhc scaled energy)
    e_3a = float(np.sum(G3[:7, :] ** 2))
    e_3b = float(np.sum(G3[7:, :] ** 2))
    e_g3 = e_3a + e_3b + 1e-12
    e_g12 = float(np.sum(G12 ** 2)) + 1e-12
    w3 = float(base.w_cdr3.detach().cpu().item())
    wm = float(base.w_mhc.detach().cpu().item())
    e_br3 = (w3 ** 2) * float(np.sum(C3 ** 2))
    e_brm = (wm ** 2) * float(np.sum(Cm ** 2))
    e_br_tot = e_br3 + e_brm + 1e-12

    e_pep_bulge = float(np.sum(G3[:, 3:8] ** 2)) / e_g3
    e_pep_anc = float(np.sum(G3[:, [1, 8]] ** 2)) / e_g3

    out["branch_mer"] = {
        "cdr3a_in_G3": round(e_3a / e_g3, 4),
        "cdr3b_in_G3": round(e_3b / e_g3, 4),
        "pep_bulge_in_G3": round(e_pep_bulge, 4),
        "pep_anchors_in_G3": round(e_pep_anc, 4),
        "cdr3_pep_branch_share": round(e_br3 / e_br_tot, 4),
        "cdr12_mhc_branch_share": round(e_brm / e_br_tot, 4),
        "w_cdr3": round(w3, 4),
        "w_mhc": round(wm, 4),
        "eta_mj": round(float(base.eta_mj.detach().cpu().item()), 4),
    }

    # 5 Biophysical sign preservation checks on C_cdr3
    sign_checks = {
        "salt_bridge_C00_lt_0": bool(C3[0, 0] < 0.0),
        "hydrophobic_C11_gt_0": bool(C3[1, 1] > 0.0),
        "aromatic_C22_gt_0": bool(C3[2, 2] > 0.0),
        "steric_clash_C33_lt_0": bool(C3[3, 3] < 0.0),
        "hbond_C45_gt_0": bool(C3[4, 5] > 0.0 and C3[5, 4] > 0.0),
    }
    out["biophysical_sign_checks"] = sign_checks
    out["biophysical_signs_preserved"] = f"{sum(sign_checks.values())}/5"

    # Relative Frobenius drift from theta_WSP
    if ref_wsp_state is not None:
        sq_diff = 0.0
        sq_ref = 0.0
        cur_state = base.state_dict()
        for k, ref_t in ref_wsp_state.items():
            if k in cur_state and cur_state[k].is_floating_point() and k not in ("anc_pocket_mask",):
                diff = (cur_state[k].detach().cpu().float() - ref_t.detach().cpu().float())
                sq_diff += float(torch.sum(diff ** 2).item())
                sq_ref += float(torch.sum(ref_t.detach().cpu().float() ** 2).item())
        out["relative_frob_drift_from_wsp"] = round(math.sqrt(sq_diff) / max(math.sqrt(sq_ref), 1e-12), 5)

    return out


def export_wsp_checkpoint(
    model: nn.Module,
    out_dir: Path,
    model_id: str,
    extra_meta: Optional[Dict[str, object]] = None,
) -> Path:
    """Export model weights to Day-1 WSP format: weights.safetensors + layer_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            tensors[k] = v.detach().cpu().contiguous().float()
    st_path = out_dir / "weights.safetensors"
    save_file(tensors, str(st_path))

    manifest = {
        "model_id": model_id,
        "framework": "pytorch",
        "architecture_family": type(model).__name__,
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "tensors": {k: list(v.shape) for k, v in tensors.items()},
        "wsp_audit": compute_wsp_audit_metrics(model),
    }
    if extra_meta:
        manifest["metadata"] = extra_meta
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    return st_path
