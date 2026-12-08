#!/usr/bin/env python3
"""Phase 0 (Step 0.2): Canonical IMGT/Bulge/NetMHCpan-34 alignment & 8-channel biophysical featurizer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_idea_c"
HLA_LIB_PATH = ROOT / "checkpoints/epact/hla_library.json"

# Canonical 20 amino acids (alphabetical)
AA20_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA20_TO_IDX = {aa: i for i, aa in enumerate(AA20_LIST)}

# Canonical TCR slot structure (N_tcr = 38, zero concatenation seam)
N_CDR1A = 6
N_CDR2A = 6
N_CDR3A = 7
N_CDR1B = 6
N_CDR2B = 6
N_CDR3B = 7
N_TCR = N_CDR1A + N_CDR2A + N_CDR3A + N_CDR1B + N_CDR2B + N_CDR3B  # 38
N_PEP = 9
N_MHC = 34
N_PHYS = 8

TCR_SLICES = {
    "cdr1a": (0, 6),
    "cdr2a": (6, 12),
    "cdr3a": (12, 19),
    "cdr1b": (19, 25),
    "cdr2b": (25, 31),
    "cdr3b": (31, 38),
}
CDR3_INDICES = list(range(12, 19)) + list(range(31, 38))   # 14 slots: 7 CDR3a + 7 CDR3b
CDR12_INDICES = list(range(0, 12)) + list(range(19, 31))   # 24 slots: 6+6 a, 6+6 b

# NetMHCpan 34 canonical Class I groove contact positions (1-indexed in mature HLA starting at GSHSM...)
# alpha1 domain (18 residues, indices 0..17), alpha2 domain (16 residues, indices 18..33)
NETMHCPAN_34_POSITIONS = [
    7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
    95, 97, 99, 114, 116, 118, 143, 147, 150, 152, 156, 158, 159, 163, 167, 171,
]
MHC_ALPHA1_INDICES = list(range(0, 18))
MHC_ALPHA2_INDICES = list(range(18, 34))
# Anchor pocket indices within the 34-slot NetMHCpan pseudo-sequence
MHC_BPOCKET_POS = {7, 9, 24, 45, 63, 66, 67, 70, 99}
MHC_FPOCKET_POS = {77, 80, 81, 84, 95, 116, 118, 143, 147}
MHC_BPOCKET_INDICES = [i for i, p in enumerate(NETMHCPAN_34_POSITIONS) if p in MHC_BPOCKET_POS]
MHC_FPOCKET_INDICES = [i for i, p in enumerate(NETMHCPAN_34_POSITIONS) if p in MHC_FPOCKET_POS]
# TCR-exposed alpha1/alpha2 helix top residues within the 34-slot pseudo-sequence
MHC_TCR_ALPHA1_POS = {62, 66, 69, 70, 73, 76, 80}
MHC_TCR_ALPHA2_POS = {150, 152, 156, 158, 159, 163, 167, 171}
MHC_TCR_ALPHA1_INDICES = [i for i, p in enumerate(NETMHCPAN_34_POSITIONS) if p in MHC_TCR_ALPHA1_POS]
MHC_TCR_ALPHA2_INDICES = [i for i, p in enumerate(NETMHCPAN_34_POSITIONS) if p in MHC_TCR_ALPHA2_POS]

PHYS_CHANNEL_NAMES = [
    "net_charge_pH7.4",
    "kyte_doolittle_hydropathy",
    "aromaticity",
    "steric_volume",
    "hbond_donor",
    "hbond_acceptor",
    "grantham_polarity",
    "backbone_flexibility",
]

# Raw biophysical property tables over AA20_LIST
_RAW_PHYS: Dict[str, Dict[str, float]] = {
    "net_charge_pH7.4": {
        "A": 0.0, "C": 0.0, "D": -1.0, "E": -1.0, "F": 0.0,
        "G": 0.0, "H": 0.1, "I": 0.0, "K": 1.0, "L": 0.0,
        "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 1.0,
        "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
    },
    # Kyte & Doolittle (1982), J. Mol. Biol. 157:105-132
    "kyte_doolittle_hydropathy": {
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
        "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
        "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
        "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    },
    "aromaticity": {
        "A": 0.0, "C": 0.0, "D": 0.0, "E": 0.0, "F": 1.0,
        "G": 0.0, "H": 0.5, "I": 0.0, "K": 0.0, "L": 0.0,
        "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0, "R": 0.0,
        "S": 0.0, "T": 0.0, "V": 0.0, "W": 1.0, "Y": 1.0,
    },
    # Zamyatnin (1972) amino acid volumes (A^3)
    "steric_volume": {
        "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
        "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
        "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
        "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
    },
    # Side-chain H-bond donor capacity
    "hbond_donor": {
        "A": 0.0, "C": 0.5, "D": 0.0, "E": 0.0, "F": 0.0,
        "G": 0.0, "H": 1.0, "I": 0.0, "K": 3.0, "L": 0.0,
        "M": 0.0, "N": 2.0, "P": 0.0, "Q": 2.0, "R": 5.0,
        "S": 1.0, "T": 1.0, "V": 0.0, "W": 1.0, "Y": 1.0,
    },
    # Side-chain H-bond acceptor capacity
    "hbond_acceptor": {
        "A": 0.0, "C": 0.5, "D": 4.0, "E": 4.0, "F": 0.0,
        "G": 0.0, "H": 1.0, "I": 0.0, "K": 0.0, "L": 0.0,
        "M": 0.5, "N": 2.0, "P": 0.0, "Q": 2.0, "R": 0.0,
        "S": 2.0, "T": 2.0, "V": 0.0, "W": 0.0, "Y": 1.0,
    },
    # Grantham (1974), Science 185:862-864
    "grantham_polarity": {
        "A": 8.1, "C": 5.5, "D": 13.0, "E": 12.3, "F": 5.2,
        "G": 9.0, "H": 10.4, "I": 5.2, "K": 11.3, "L": 4.9,
        "M": 5.7, "N": 11.6, "P": 8.0, "Q": 10.5, "R": 10.5,
        "S": 9.2, "T": 8.6, "V": 5.9, "W": 5.4, "Y": 6.2,
    },
    # Backbone conformational flexibility (Gly highest flexibility, Pro strongest rigidity)
    "backbone_flexibility": {
        "A": 0.15, "C": -0.15, "D": 0.30, "E": 0.25, "F": -0.35,
        "G": 1.00, "H": -0.05, "I": -0.35, "K": 0.25, "L": -0.20,
        "M": -0.10, "N": 0.30, "P": -1.00, "Q": 0.20, "R": 0.15,
        "S": 0.40, "T": -0.10, "V": -0.35, "W": -0.45, "Y": -0.35,
    },
}


def build_phys_table() -> np.ndarray:
    """Return (20, 8) float32 standardized physicochemical table (zero-mean, unit-std per channel)."""
    raw = np.zeros((20, N_PHYS), dtype=np.float64)
    for c_idx, name in enumerate(PHYS_CHANNEL_NAMES):
        tbl = _RAW_PHYS[name]
        for a_idx, aa in enumerate(AA20_LIST):
            raw[a_idx, c_idx] = tbl[aa]
    mean = raw.mean(axis=0, keepdims=True)
    std = raw.std(axis=0, keepdims=True)
    assert np.all(std > 1e-8), f"Zero-variance channel: {std}"
    normed = (raw - mean) / std
    return normed.astype(np.float32)


# Miyazawa & Jernigan (1996) J. Mol. Biol. 256:623-644, Table 3 effective contact energies e_ij (in RT units).
# Standard Miyazawa-Jernigan order: C M F I L V W Y A G T S N Q D E H R K P
_MJ_ORDER = list("CMFILVWYAGTSNQDEHRKP")
_MJ_LOWER_TRI = [
    [-5.44],
    [-4.99, -5.46],
    [-5.80, -6.56, -7.26],
    [-5.50, -6.02, -6.84, -6.54],
    [-5.83, -6.41, -7.28, -7.04, -7.37],
    [-4.96, -5.32, -6.29, -6.05, -6.48, -5.52],
    [-4.95, -5.55, -6.16, -5.78, -6.14, -5.18, -5.06],
    [-4.16, -4.91, -5.66, -5.25, -5.67, -4.62, -4.66, -4.17],
    [-3.57, -3.94, -4.81, -4.58, -4.91, -4.04, -3.82, -3.36, -2.72],
    [-3.16, -3.39, -4.13, -3.78, -4.16, -3.38, -3.42, -3.01, -2.31, -2.24],
    [-3.11, -3.51, -4.28, -4.03, -4.34, -3.46, -3.22, -3.01, -2.32, -2.08, -2.12],
    [-2.86, -3.03, -4.02, -3.52, -3.92, -3.05, -2.99, -2.78, -2.01, -1.82, -1.96, -1.67],
    [-2.59, -2.95, -3.75, -3.24, -3.74, -2.83, -3.07, -2.76, -1.84, -1.74, -1.88, -1.58, -1.68],
    [-2.85, -3.30, -4.10, -3.67, -4.04, -3.07, -3.11, -2.97, -1.89, -1.66, -1.90, -1.49, -1.71, -1.54],
    [-2.41, -2.57, -3.48, -3.17, -3.40, -2.48, -2.84, -2.76, -1.70, -1.59, -1.80, -1.63, -1.68, -1.46, -1.21],
    [-2.27, -2.89, -3.56, -3.27, -3.59, -2.67, -2.99, -2.79, -1.51, -1.22, -1.74, -1.48, -1.51, -1.42, -1.02, -0.91],
    [-3.60, -3.98, -4.77, -4.14, -4.54, -3.58, -3.98, -3.52, -2.41, -2.15, -2.42, -2.11, -2.08, -1.98, -2.32, -2.15, -3.05],
    [-2.57, -3.12, -3.98, -3.63, -4.03, -3.07, -3.41, -3.16, -1.83, -1.72, -1.90, -1.62, -1.64, -1.80, -2.29, -2.27, -2.16, -1.55],
    [-1.95, -2.48, -3.36, -3.01, -3.37, -2.49, -2.69, -2.60, -1.31, -1.15, -1.31, -1.05, -1.21, -1.29, -1.68, -1.80, -1.35, -0.59, -0.12],
    [-3.07, -3.45, -4.25, -3.76, -4.20, -3.32, -3.73, -3.19, -2.03, -1.87, -1.90, -1.57, -1.53, -1.73, -1.33, -1.26, -2.25, -1.70, -0.97, -1.75],
]


def build_mj_tables() -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      mj_energy: (20, 20) raw Miyazawa-Jernigan e_ij in AA20_LIST alphabetical order (more negative = stronger contact)
      mj_affinity: (20, 20) standardized favorable-contact potential -(e_ij - mean) / std (positive = favorable)
    """
    raw = np.zeros((20, 20), dtype=np.float64)
    for i, row in enumerate(_MJ_LOWER_TRI):
        ai = AA20_TO_IDX[_MJ_ORDER[i]]
        for j, val in enumerate(row):
            aj = AA20_TO_IDX[_MJ_ORDER[j]]
            raw[ai, aj] = val
            raw[aj, ai] = val
    aff = -(raw - raw.mean()) / raw.std()
    return raw.astype(np.float32), aff.astype(np.float32)


PHYS_TABLE = build_phys_table()               # (20, 8)
MJ_RAW_ENERGY, MJ_AFFINITY = build_mj_tables()  # (20, 20)


class HLAGrooveExtractor:
    """Extracts canonical 34-residue NetMHCpan alpha1/alpha2 groove pseudo-sequences from hla_library.json."""

    def __init__(self, hla_lib_path: Path = HLA_LIB_PATH):
        raw_lib = json.loads(hla_lib_path.read_text())
        self._prefix_to_seq: Dict[str, str] = {}
        self._exact_to_seq: Dict[str, str] = raw_lib
        for k, seq in raw_lib.items():
            if not isinstance(seq, str) or len(seq) < 195:
                continue
            parts = k.split(":")
            if len(parts) >= 2:
                pref = f"{parts[0]}:{parts[1]}"
                if pref not in self._prefix_to_seq:
                    self._prefix_to_seq[pref] = seq
        self._cache: Dict[str, str] = {}

    @staticmethod
    def _mature_start(full_seq: str) -> int:
        idx = full_seq.find("GSHSM")
        if idx != -1:
            return idx
        idx = full_seq.find("SHSM")
        if idx != -1:
            return idx - 1
        return 24

    def get_pseudo34(self, allele: str) -> str:
        norm = str(allele).replace("HLA-", "").strip()
        if norm in self._cache:
            return self._cache[norm]
        seq = self._exact_to_seq.get(norm) or self._prefix_to_seq.get(norm)
        if seq is None:
            raise KeyError(f"HLA allele not found in hla_library.json: {allele} (norm={norm})")
        st = self._mature_start(seq)
        if st + 171 > len(seq):
            raise ValueError(f"Truncated HLA sequence for {allele}: len={len(seq)}, mature_start={st}")
        p34 = "".join(seq[st + pos - 1] for pos in NETMHCPAN_34_POSITIONS)
        self._cache[norm] = p34
        return p34


def align_center_slots(seq: str, n_slots: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Center-align a CDR loop onto `n_slots`:
      - If L <= n_slots: center-pad symmetrically with pad=0 (mask=0, phi=0, aa_idx=-1).
      - If L > n_slots: center-crop to the central `n_slots` apex residues (mask=1).
    Returns:
      phi: (n_slots, 8) float32
      mask: (n_slots,) float32 in {0.0, 1.0}
      aa_idx: (n_slots,) int32 in {-1, 0..19}
    """
    s = seq.strip().upper()
    L = len(s)
    phi = np.zeros((n_slots, N_PHYS), dtype=np.float32)
    mask = np.zeros((n_slots,), dtype=np.float32)
    aa_idx = np.full((n_slots,), -1, dtype=np.int32)

    if L == 0:
        return phi, mask, aa_idx

    if L >= n_slots:
        start = (L - n_slots) // 2
        sub = s[start : start + n_slots]
        for k, ch in enumerate(sub):
            idx = AA20_TO_IDX[ch]
            phi[k] = PHYS_TABLE[idx]
            mask[k] = 1.0
            aa_idx[k] = idx
    else:
        offset = (n_slots - L) // 2
        for i, ch in enumerate(s):
            k = offset + i
            idx = AA20_TO_IDX[ch]
            phi[k] = PHYS_TABLE[idx]
            mask[k] = 1.0
            aa_idx[k] = idx
    return phi, mask, aa_idx


def encode_tcr(
    cdr1a: str,
    cdr2a: str,
    cdr3a: str,
    cdr1b: str,
    cdr2b: str,
    cdr3b: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode paired TCR into canonical 38-slot coordinate grid:
      [CDR1a(6), CDR2a(6), CDR3a(7), CDR1b(6), CDR2b(6), CDR3b(7)]
    """
    # Strip conserved C / F|W anchors only if an extended CDR3 string was supplied
    def _clean_cdr3(s: str) -> str:
        s = s.strip().upper()
        if len(s) >= 9 and s.startswith("C") and (s.endswith("F") or s.endswith("W")):
            return s[1:-1]
        return s

    parts = [
        align_center_slots(cdr1a, N_CDR1A),
        align_center_slots(cdr2a, N_CDR2A),
        align_center_slots(_clean_cdr3(cdr3a), N_CDR3A),
        align_center_slots(cdr1b, N_CDR1B),
        align_center_slots(cdr2b, N_CDR2B),
        align_center_slots(_clean_cdr3(cdr3b), N_CDR3B),
    ]
    phi = np.concatenate([p[0] for p in parts], axis=0)
    mask = np.concatenate([p[1] for p in parts], axis=0)
    aa_idx = np.concatenate([p[2] for p in parts], axis=0)
    return phi, mask, aa_idx


def encode_peptide_bulge(peptide: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode Class I peptide (length >= 8) onto 9 canonical bulge coordinates:
      slot 0: P1 (N-term)
      slot 1: P2 (primary N-anchor)
      slot 2: P3 (secondary anchor / TCR edge)
      slots 3..7: central solvent-exposed bulge (P4..P_{L-1}, linearly resampled onto 5 fixed slots)
      slot 8: P_Omega (C-term anchor)
    Returns:
      phi: (9, 8) float32
      mask: (9,) float32 (all 1.0)
      aa_weights: (9, 20) float32 (exact one-hot for anchors & 9-mers; linear weights for non-9-mer bulge)
    """
    s = peptide.strip().upper()
    L = len(s)
    if L < 8:
        raise ValueError(f"Class I peptide length must be >= 8, got {L}: {s}")

    aa_weights = np.zeros((N_PEP, 20), dtype=np.float32)
    mask = np.ones((N_PEP,), dtype=np.float32)

    # Fixed anchor/edge slots: P1, P2, P3, P_Omega
    aa_weights[0, AA20_TO_IDX[s[0]]] = 1.0
    aa_weights[1, AA20_TO_IDX[s[1]]] = 1.0
    aa_weights[2, AA20_TO_IDX[s[2]]] = 1.0
    aa_weights[8, AA20_TO_IDX[s[-1]]] = 1.0

    # Central bulge: s[3 : L - 1] (length M = L - 4 >= 4; exact 5 for 9-mers)
    mid = s[3 : L - 1]
    M = len(mid)
    for k in range(5):
        pos = k * (M - 1) / 4.0
        lo = int(np.floor(pos))
        hi = min(M - 1, lo + 1)
        frac = float(pos - lo)
        if lo == hi or frac < 1e-7:
            aa_weights[3 + k, AA20_TO_IDX[mid[lo]]] = 1.0
        else:
            aa_weights[3 + k, AA20_TO_IDX[mid[lo]]] += (1.0 - frac)
            aa_weights[3 + k, AA20_TO_IDX[mid[hi]]] += frac

    phi = aa_weights @ PHYS_TABLE  # (9, 8), exact linear interpolation in physicochemical space
    return phi.astype(np.float32), mask, aa_weights


def encode_mhc_groove(allele: str, extractor: HLAGrooveExtractor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode 34-residue NetMHCpan MHC groove pseudo-sequence."""
    p34 = extractor.get_pseudo34(allele)
    phi = np.zeros((N_MHC, N_PHYS), dtype=np.float32)
    mask = np.zeros((N_MHC,), dtype=np.float32)
    aa_idx = np.full((N_MHC,), -1, dtype=np.int32)
    for k, ch in enumerate(p34):
        idx = AA20_TO_IDX.get(ch)
        if idx is not None:
            phi[k] = PHYS_TABLE[idx]
            mask[k] = 1.0
            aa_idx[k] = idx
    return phi, mask, aa_idx


def featurize_dataframe(
    df: pd.DataFrame,
    extractor: HLAGrooveExtractor | None = None,
) -> Dict[str, np.ndarray]:
    """
    Batch-featurize a standardized DataFrame with columns:
      epitope, hla, cdr1a, cdr2a, cdr3a, cdr1b, cdr2b, cdr3b, label
    Returns numpy dict ready for .npz caching and PyTorch TensorDataset loading.
    """
    if extractor is None:
        extractor = HLAGrooveExtractor()

    N = len(df)
    phi_tcr = np.zeros((N, N_TCR, N_PHYS), dtype=np.float32)
    mask_tcr = np.zeros((N, N_TCR), dtype=np.float32)
    tcr_aa_idx = np.full((N, N_TCR), -1, dtype=np.int32)

    phi_pep = np.zeros((N, N_PEP, N_PHYS), dtype=np.float32)
    mask_pep = np.zeros((N, N_PEP), dtype=np.float32)
    pep_aa_w = np.zeros((N, N_PEP, 20), dtype=np.float32)

    phi_mhc = np.zeros((N, N_MHC, N_PHYS), dtype=np.float32)
    mask_mhc = np.zeros((N, N_MHC), dtype=np.float32)

    # Memoize per-unique TCR, peptide, and HLA for speed
    tcr_cache: Dict[Tuple[str, ...], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pep_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    mhc_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for i, row in enumerate(df.itertuples(index=False)):
        tk = (row.cdr1a, row.cdr2a, row.cdr3a, row.cdr1b, row.cdr2b, row.cdr3b)
        if tk not in tcr_cache:
            tcr_cache[tk] = encode_tcr(*tk)
        pt, mt, it = tcr_cache[tk]
        phi_tcr[i] = pt
        mask_tcr[i] = mt
        tcr_aa_idx[i] = it

        ep = row.epitope
        if ep not in pep_cache:
            pep_cache[ep] = encode_peptide_bulge(ep)
        pp, mp, wp = pep_cache[ep]
        phi_pep[i] = pp
        mask_pep[i] = mp
        pep_aa_w[i] = wp

        h = row.hla
        if h not in mhc_cache:
            mhc_cache[h] = encode_mhc_groove(h, extractor)
        pm, mm, _ = mhc_cache[h]
        phi_mhc[i] = pm
        mask_mhc[i] = mm

    # Precompute CDR3 (14) x Pep (9) Miyazawa-Jernigan affinity tensor: (N, 14, 9)
    # Pad slots (aa_idx == -1) contribute identically 0.0
    mj_pad = np.vstack([MJ_AFFINITY, np.zeros((1, 20), dtype=np.float32)])  # (21, 20), row 20 = zeros
    cdr3_idx = tcr_aa_idx[:, CDR3_INDICES].copy()
    cdr3_idx[cdr3_idx < 0] = 20
    # mj_rows: (N, 14, 20), pep_aa_w: (N, 9, 20) -> einsum -> (N, 14, 9)
    mj_rows = mj_pad[cdr3_idx]
    mj_cdr3_pep = np.einsum("naj,npj->nap", mj_rows, pep_aa_w, optimize=True).astype(np.float32)

    out = {
        "phi_tcr": phi_tcr,
        "mask_tcr": mask_tcr,
        "phi_pep": phi_pep,
        "mask_pep": mask_pep,
        "phi_mhc": phi_mhc,
        "mask_mhc": mask_mhc,
        "mj_cdr3_pep": mj_cdr3_pep,
        "labels": df["label"].values.astype(np.float32),
    }
    if "inv_ep_weight" in df.columns:
        out["inv_ep_weight"] = df["inv_ep_weight"].values.astype(np.float32)
    return out


def main():
    t0 = time.time()
    extractor = HLAGrooveExtractor()

    # Quick sanity check on textbook HLA-A*02:01 NetMHCpan-34 pseudo-sequence
    a0201_p34 = extractor.get_pseudo34("HLA-A*02:01")
    assert a0201_p34 == "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY", f"Unexpected A*02:01 pseudo34: {a0201_p34}"

    targets = [
        ("immrep23", DATA_DIR / "immrep23_standardized.parquet", DATA_DIR / "features_immrep23.npz"),
        ("vdjdb_std_deleaked", DATA_DIR / "vdjdb_std_deleaked.parquet", DATA_DIR / "features_vdjdb_std_deleaked.npz"),
        ("vdjdb_strict_all20_deleaked", DATA_DIR / "vdjdb_strict_all20_deleaked.parquet", DATA_DIR / "features_vdjdb_strict_all20_deleaked.npz"),
    ]

    meta = {
        "schema_version": "1.0",
        "N_tcr": N_TCR,
        "N_pep": N_PEP,
        "N_mhc": N_MHC,
        "N_phys": N_PHYS,
        "phys_channels": PHYS_CHANNEL_NAMES,
        "tcr_slices": TCR_SLICES,
        "cdr3_indices": CDR3_INDICES,
        "cdr12_indices": CDR12_INDICES,
        "netmhcpan_34_positions": NETMHCPAN_34_POSITIONS,
        "mhc_alpha1_indices": MHC_ALPHA1_INDICES,
        "mhc_alpha2_indices": MHC_ALPHA2_INDICES,
        "mhc_bpocket_indices": MHC_BPOCKET_INDICES,
        "mhc_fpocket_indices": MHC_FPOCKET_INDICES,
        "datasets": {},
    }

    for name, pq_path, npz_path in targets:
        t1 = time.time()
        df = pd.read_parquet(pq_path)
        feats = featurize_dataframe(df, extractor=extractor)

        # Verify zero NaNs/Infs and exact pad=0 invariance
        for k, arr in feats.items():
            assert np.all(np.isfinite(arr)), f"Non-finite values in {name}.{k}"
        pad_tcr_max = float(np.max(np.abs(feats["phi_tcr"][feats["mask_tcr"] == 0.0]))) if np.any(feats["mask_tcr"] == 0.0) else 0.0
        assert pad_tcr_max == 0.0, f"Non-zero padded TCR features: {pad_tcr_max}"

        np.savez_compressed(npz_path, **feats)
        meta["datasets"][name] = {
            "n_rows": len(df),
            "npz_path": str(npz_path.relative_to(ROOT)),
            "phi_tcr_shape": list(feats["phi_tcr"].shape),
            "phi_pep_shape": list(feats["phi_pep"].shape),
            "phi_mhc_shape": list(feats["phi_mhc"].shape),
            "mj_cdr3_pep_shape": list(feats["mj_cdr3_pep"].shape),
            "tcr_valid_frac": round(float(feats["mask_tcr"].mean()), 4),
            "mhc_valid_frac": round(float(feats["mask_mhc"].mean()), 4),
            "elapsed_sec": round(time.time() - t1, 3),
        }
        print(
            f"Featurized {name:28s}: N={len(df):6d} | tcr={feats['phi_tcr'].shape} pep={feats['phi_pep'].shape} "
            f"mhc={feats['phi_mhc'].shape} mj={feats['mj_cdr3_pep'].shape} ({time.time() - t1:.2f}s)"
        )

    (DATA_DIR / "phase0_feature_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved feature metadata to {DATA_DIR / 'phase0_feature_meta.json'} (total {time.time() - t0:.2f}s).")


if __name__ == "__main__":
    main()
