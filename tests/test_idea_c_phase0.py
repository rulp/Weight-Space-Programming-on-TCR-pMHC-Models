#!/usr/bin/env python3
"""Independent verification suite for Idea C Phase 0 (data hygiene, hard negatives, & featurizer)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from idea_c_data import lev_bounded
from idea_c_features import (
    AA20_TO_IDX,
    CDR3_INDICES,
    HLAGrooveExtractor,
    MJ_AFFINITY,
    N_MHC,
    N_PEP,
    N_PHYS,
    N_TCR,
    PHYS_TABLE,
    encode_peptide_bulge,
    encode_tcr,
)


def test_split_and_checkpoint_immutability():
    split = json.loads((ROOT / "configs/immrep23_split.json").read_text())
    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    assert len(imm) == 3484
    counts = imm["split"].value_counts().to_dict()
    assert counts == {"cal_seen": 686, "cal_unseen": 306, "locked_seen": 1732, "locked_unseen": 760}, counts

    # Verify original pretrained exports remain untouched
    sha_cfg = json.loads((ROOT / "configs/checkpoint_sha256.json").read_text())
    for group in ("exports", "upstream_checkpoints"):
        for _, info in sha_cfg.get(group, {}).items():
            p = ROOT / info["path"]
            if p.is_file():
                assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], f"Modified: {p}"
    print("[PASS] IMMREP23 split & pretrained checkpoint immutability")


def test_deleaking_and_hard_negatives():
    split = json.loads((ROOT / "configs/immrep23_split.json").read_text())
    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    imm_pairs = list(set(zip(imm["cdr3a"], imm["cdr3b"])))

    unseen7 = set(split["calibration"]["unseen_epitopes"]) | set(split["locked_test"]["unseen_epitopes"])
    all20 = unseen7 | set(split["calibration"]["seen_epitopes"]) | set(split["locked_test"]["seen_epitopes"])

    for name, forbidden_eps in [
        ("vdjdb_std_deleaked", unseen7),
        ("vdjdb_strict_all20_deleaked", all20),
    ]:
        df = pd.read_parquet(ROOT / f"data_idea_c/{name}.parquet")
        assert len(set(df["epitope"]) & forbidden_eps) == 0, f"{name} contains forbidden epitopes!"

        # Every positive followed by exactly 5 negatives sharing identical (epitope, hla)
        pos_idx = np.where(df["label"].values == 1)[0]
        assert len(pos_idx) * 6 == len(df)
        assert np.all(pos_idx == np.arange(0, len(df), 6))

        # Check exact (epitope, hla) matching & Levenshtein > 3 on a deterministic 500-block audit + full exact set check
        ep_pos_map = {
            ep: set(zip(g["cdr3a"], g["cdr3b"]))
            for ep, g in df[df["label"] == 1].groupby("epitope")
        }
        rng = np.random.default_rng(42)
        sample_blocks = rng.choice(len(pos_idx), size=min(500, len(pos_idx)), replace=False)
        for b in sample_blocks:
            base = int(b) * 6
            pos_row = df.iloc[base]
            for off in range(1, 6):
                neg_row = df.iloc[base + off]
                assert neg_row["label"] == 0
                assert neg_row["epitope"] == pos_row["epitope"]
                assert neg_row["hla"] == pos_row["hla"]
                assert (neg_row["cdr3a"], neg_row["cdr3b"]) not in ep_pos_map[pos_row["epitope"]]
                assert lev_bounded(pos_row["cdr3b"], neg_row["cdr3b"], 3) > 3

        # Independent TCR leakage audit on 300 random unique training TCRs vs all 727 IMMREP23 TCRs
        tr_pairs = list(set(zip(df["cdr3a"], df["cdr3b"])))
        sample_tcrs = [tr_pairs[int(i)] for i in rng.choice(len(tr_pairs), size=min(300, len(tr_pairs)), replace=False)]
        for va, vb in sample_tcrs:
            for ta, tb in imm_pairs:
                if abs(len(vb) - len(tb)) <= 3 and abs(len(va) - len(ta)) <= 3:
                    assert not (lev_bounded(vb, tb, 3) <= 3 and lev_bounded(va, ta, 3) <= 3), f"Leak in {name}: {(va,vb)} vs {(ta,tb)}"

        # Independent peptide + HLA logistic regression anti-shortcut test
        enc = OneHotEncoder(sparse_output=True)
        X = enc.fit_transform(df[["epitope", "hla"]].values)
        y = df["label"].values
        clf = LogisticRegression(C=10.0, max_iter=1000).fit(X, y)
        auroc = roc_auc_score(y, clf.predict_proba(X)[:, 1])
        assert auroc <= 0.52, f"{name} pep+HLA AUROC={auroc:.4f} > 0.52"
        print(f"[PASS] {name}: n={len(df):,}, 0 forbidden eps, 0 TCR leaks, pep+HLA AUROC={auroc:.4f} <= 0.52")


def test_biophysical_basis_and_mj():
    assert PHYS_TABLE.shape == (20, N_PHYS)
    assert np.allclose(PHYS_TABLE.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(PHYS_TABLE.std(axis=0), 1.0, atol=1e-5)
    # Physical sign checks
    assert PHYS_TABLE[AA20_TO_IDX["D"], 0] < 0 < PHYS_TABLE[AA20_TO_IDX["K"], 0]  # charge
    assert PHYS_TABLE[AA20_TO_IDX["I"], 1] > 0 > PHYS_TABLE[AA20_TO_IDX["R"], 1]  # hydropathy
    assert PHYS_TABLE[AA20_TO_IDX["W"], 2] > PHYS_TABLE[AA20_TO_IDX["A"], 2]      # aromaticity
    assert PHYS_TABLE[AA20_TO_IDX["W"], 3] > PHYS_TABLE[AA20_TO_IDX["G"], 3]      # volume
    assert PHYS_TABLE[AA20_TO_IDX["R"], 4] > PHYS_TABLE[AA20_TO_IDX["A"], 4]      # hbond donor
    assert PHYS_TABLE[AA20_TO_IDX["D"], 5] > PHYS_TABLE[AA20_TO_IDX["A"], 5]      # hbond acceptor
    assert PHYS_TABLE[AA20_TO_IDX["D"], 6] > PHYS_TABLE[AA20_TO_IDX["L"], 6]      # polarity
    assert PHYS_TABLE[AA20_TO_IDX["G"], 7] > PHYS_TABLE[AA20_TO_IDX["P"], 7]      # flexibility

    assert MJ_AFFINITY.shape == (20, 20)
    assert np.allclose(MJ_AFFINITY, MJ_AFFINITY.T, atol=1e-7)
    assert abs(float(MJ_AFFINITY.mean())) < 1e-6
    assert abs(float(MJ_AFFINITY.std()) - 1.0) < 1e-5
    assert MJ_AFFINITY[AA20_TO_IDX["F"], AA20_TO_IDX["F"]] > MJ_AFFINITY[AA20_TO_IDX["K"], AA20_TO_IDX["K"]]
    assert MJ_AFFINITY[AA20_TO_IDX["D"], AA20_TO_IDX["K"]] > MJ_AFFINITY[AA20_TO_IDX["D"], AA20_TO_IDX["D"]]
    assert MJ_AFFINITY[AA20_TO_IDX["I"], AA20_TO_IDX["L"]] > MJ_AFFINITY[AA20_TO_IDX["E"], AA20_TO_IDX["E"]]
    print("[PASS] 8-channel biophysical basis & 20x20 Miyazawa-Jernigan table sanity")


def test_alignment_and_npz_caches():
    # Peptide bulge alignment across lengths 8, 9, 10, 11, 13
    for pep in ["RAKFKQLL", "GILGFVFTL", "SALPTNADLY", "RPHERNGFTVL", "ACDEFGHIKLMNP"]:
        phi, mask, w = encode_peptide_bulge(pep)
        assert phi.shape == (N_PEP, N_PHYS)
        assert np.all(mask == 1.0)
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
        assert w[0, AA20_TO_IDX[pep[0]]] == 1.0
        assert w[1, AA20_TO_IDX[pep[1]]] == 1.0
        assert w[2, AA20_TO_IDX[pep[2]]] == 1.0
        assert w[8, AA20_TO_IDX[pep[-1]]] == 1.0
        if len(pep) == 9:
            for k in range(9):
                assert w[k, AA20_TO_IDX[pep[k]]] == 1.0

    # Short CDR loop padding invariance
    phi_t, mask_t, idx_t = encode_tcr("KALY", "LLKG", "AVGDN", "MDHE", "SYDV", "ASAP")
    assert phi_t.shape == (N_TCR, N_PHYS)
    assert np.any(mask_t == 0.0)
    assert float(np.max(np.abs(phi_t[mask_t == 0.0]))) == 0.0
    assert np.all(idx_t[mask_t == 0.0] == -1)

    # HLA NetMHCpan-34 alignment
    ext = HLAGrooveExtractor()
    assert ext.get_pseudo34("A*02:01") == "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    for h in ["A*01:01", "A*02:01", "A*11:01", "B*07:02", "B*08:01", "B*35:01"]:
        p34 = ext.get_pseudo34(h)
        assert len(p34) == 34 and all(c in AA20_TO_IDX for c in p34)

    # Check cached .npz files
    expected = {
        "features_immrep23.npz": 3484,
        "features_vdjdb_std_deleaked.npz": 59694,
        "features_vdjdb_strict_all20_deleaked.npz": 38784,
    }
    for fname, n_rows in expected.items():
        d = np.load(ROOT / "data_idea_c" / fname)
        assert d["phi_tcr"].shape == (n_rows, N_TCR, N_PHYS)
        assert d["phi_pep"].shape == (n_rows, N_PEP, N_PHYS)
        assert d["phi_mhc"].shape == (n_rows, N_MHC, N_PHYS)
        assert d["mj_cdr3_pep"].shape == (n_rows, 14, N_PEP)
        assert d["labels"].shape == (n_rows,)
        for k in d.files:
            assert np.all(np.isfinite(d[k])), f"Non-finite in {fname}:{k}"
        # Zero dead channels across active slots
        for k, mk in [("phi_tcr", "mask_tcr"), ("phi_pep", "mask_pep"), ("phi_mhc", "mask_mhc")]:
            active = d[k][d[mk] > 0.5]
            stds = active.std(axis=0)
            assert np.all(stds > 0.1), f"Near-dead channel in {fname}:{k}: {stds}"
            if np.any(d[mk] == 0.0):
                assert float(np.max(np.abs(d[k][d[mk] == 0.0]))) == 0.0
        # Verify MJ pad invariance
        cdr3_pad = d["mask_tcr"][:, CDR3_INDICES] == 0.0
        if np.any(cdr3_pad):
            assert float(np.max(np.abs(d["mj_cdr3_pep"][cdr3_pad]))) == 0.0
        print(f"[PASS] {fname}: shapes, finiteness, 0 dead dims, exact pad=0 invariance")


if __name__ == "__main__":
    test_split_and_checkpoint_immutability()
    test_deleaking_and_hard_negatives()
    test_biophysical_basis_and_mj()
    test_alignment_and_npz_caches()
    print("\nALL PHASE 0 TESTS PASSED.")
