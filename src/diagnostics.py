"""Phase 2: Quantitative Weight-Space Diagnostic Suite (src/diagnostics.py).

Computes fast, deterministic, gradient-free weight-space metrics across all exported models
in exports/<model_id>/ and writes:
  - audits/<model_id>_quant.json   (structured quantitative diagnostics)
  - audits/<model_id>_svd_cache.npz (cached SVD bases U, S, Vt for Phase 3 LLM agent & Day 2 patching)
  - audits/phase2_summary_table.md (cross-model summary table)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from safetensors.numpy import load_file
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
EXPORTS = BASE / "exports"
AUDITS = BASE / "audits"
IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
VDJDB_CSV = BASE / "data/immrep23/repo/data/VDJdb_paired_chain.csv"

sys.path.insert(0, str(BASE / "src"))

# Standard 20 AA BLOSUM50 matrix for NetTCR-2.2 native kernel motif decoding
AA_ORDER = list("ARNDCQEGHILKMFPSTWYV")
BLOSUM50_MAT = np.array(
    [
        [5, -2, -1, -2, -1, -1, -1, 0, -2, -1, -2, -1, -1, -3, -1, 1, 0, -3, -2, 0],
        [-2, 7, -1, -2, -4, 1, 0, -3, 0, -4, -3, 3, -2, -3, -3, -1, -1, -3, -1, -3],
        [-1, -1, 7, 2, -2, 0, 0, 0, 1, -3, -4, 0, -2, -4, -2, 1, 0, -4, -2, -3],
        [-2, -2, 2, 8, -4, 0, 2, -1, -1, -4, -4, -1, -4, -5, -1, 0, -1, -5, -3, -4],
        [-1, -4, -2, -4, 13, -3, -3, -3, -3, -2, -2, -3, -2, -2, -4, -1, -1, -5, -3, -1],
        [-1, 1, 0, 0, -3, 7, 2, -2, 1, -3, -2, 2, 0, -4, -1, 0, -1, -1, -1, -3],
        [-1, 0, 0, 2, -3, 2, 6, -3, 0, -4, -3, 1, -2, -3, -1, -1, -1, -3, -2, -3],
        [0, -3, 0, -1, -3, -2, -3, 8, -2, -4, -4, -2, -3, -4, -2, 0, -2, -3, -3, -4],
        [-2, 0, 1, -1, -3, 1, 0, -2, 10, -4, -3, 0, -1, -1, -2, -1, -2, -3, 2, -4],
        [-1, -4, -3, -4, -2, -3, -4, -4, -4, 5, 2, -3, 2, 0, -3, -3, -1, -3, -1, 4],
        [-2, -3, -4, -4, -2, -2, -3, -4, -3, 2, 5, -3, 3, 1, -4, -3, -1, -2, -1, 1],
        [-1, 3, 0, -1, -3, 2, 1, -2, 0, -3, -3, 6, -2, -4, -1, 0, -1, -3, -2, -3],
        [-1, -2, -2, -4, -2, 0, -2, -3, -1, 2, 3, -2, 7, 0, -3, -2, -1, -1, 0, 1],
        [-3, -3, -4, -5, -2, -4, -3, -4, -1, 0, 1, -4, 0, 8, -4, -3, -2, 1, 4, -1],
        [-1, -3, -2, -1, -4, -1, -1, -2, -2, -3, -4, -1, -3, -4, 10, -1, -1, -4, -3, -3],
        [1, -1, 1, 0, -1, 0, -1, 0, -1, -3, -3, 0, -2, -3, -1, 5, 2, -4, -2, -2],
        [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 2, 5, -3, -2, 0],
        [-3, -3, -4, -5, -5, -1, -3, -3, -3, -3, -2, -3, -1, 1, -4, -4, -3, 15, 2, -3],
        [-2, -1, -2, -3, -3, -1, -2, -3, 2, -1, -1, -2, 0, 4, -3, -2, -2, 2, 8, -1],
        [0, -3, -3, -4, -1, -3, -3, -4, -4, 4, 1, -3, 1, -1, -3, -2, 0, -3, -1, 5],
    ],
    dtype=np.float32,
) / 5.0
BLOSUM50_NORM = BLOSUM50_MAT / (np.linalg.norm(BLOSUM50_MAT, axis=1, keepdims=True) + 1e-8)


def effective_rank(s: np.ndarray) -> float:
    """Roy-Vetterli entropy effective rank of singular values s."""
    e = np.asarray(s, dtype=np.float64) ** 2
    total = float(e.sum())
    if total <= 1e-18:
        return 0.0
    p = e / total
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def svd_summary(mat: np.ndarray, top_k: int = 10) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    e = s ** 2
    tot = float(e.sum()) + 1e-18
    r_eff = effective_rank(s)
    max_rank = min(mat.shape)
    info = {
        "shape": list(mat.shape),
        "frobenius_norm": float(np.sqrt(tot)),
        "effective_rank": r_eff,
        "normalized_effective_rank": r_eff / max(1, max_rank),
        "top1_energy_frac": float(e[:1].sum() / tot),
        "top3_energy_frac": float(e[: min(3, len(e))].sum() / tot),
        "top5_energy_frac": float(e[: min(5, len(e))].sum() / tot),
        "top10_energy_frac": float(e[: min(10, len(e))].sum() / tot),
        "top_singular_values": [float(x) for x in s[: min(top_k, len(s))]],
    }
    k_save = min(32, len(s))
    return info, (u[:, :k_save].astype(np.float32), s[:k_save].astype(np.float32), vt[:k_save, :].astype(np.float32))


def compute_mer(w: np.ndarray, col_slices: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    total_e = float(np.sum(w.astype(np.float64) ** 2)) + 1e-18
    d_in = w.shape[1]
    out: dict[str, dict[str, float]] = {}
    for name, (s, e) in col_slices.items():
        blk = w[:, s:e].astype(np.float64)
        e_blk = float(np.sum(blk ** 2))
        mer = e_blk / total_e
        dim_frac = (e - s) / d_in
        out[name] = {
            "dim": int(e - s),
            "frobenius_norm": float(np.sqrt(e_blk)),
            "mer": mer,
            "dim_normalized_mer": mer / max(1e-12, dim_frac),
        }
    return out


def compute_cmii(
    w1: np.ndarray,
    w2: np.ndarray | None,
    tcr_cols: list[int],
    epi_cols: list[int],
    aux_cols: list[int] | None = None,
) -> dict[str, Any]:
    """Compute Cross-Modality Interaction Index (CMII) across hidden neurons of a 2-layer fusion head."""
    n_hid = w1.shape[0]
    n_tcr = np.linalg.norm(w1[:, tcr_cols], axis=1)
    n_epi = np.linalg.norm(w1[:, epi_cols], axis=1)
    n_aux = np.linalg.norm(w1[:, aux_cols], axis=1) if aux_cols else np.zeros(n_hid)

    # Pairwise TCR x Epitope balance per neuron: 2*a*b / (a^2 + b^2) in [0, 1]
    bal = (2.0 * n_tcr * n_epi) / (n_tcr ** 2 + n_epi ** 2 + 1e-12)
    weights = np.linalg.norm(w2, axis=0) if w2 is not None else np.ones(n_hid)
    weights = weights / (weights.sum() + 1e-12)

    tot_n = n_tcr ** 2 + n_epi ** 2 + n_aux ** 2 + 1e-12
    frac_tcr = (n_tcr ** 2) / tot_n
    frac_epi = (n_epi ** 2) / tot_n
    frac_aux = (n_aux ** 2) / tot_n

    epi_only_mask = frac_epi >= 0.80
    tcr_only_mask = frac_tcr >= 0.80
    aux_dom_mask = frac_aux >= 0.50

    return {
        "n_hidden": int(n_hid),
        "cmii_unweighted": float(np.mean(bal)),
        "cmii_readout_weighted": float(np.sum(weights * bal)),
        "frac_neurons_epitope_dominated_ge80pct": float(np.mean(epi_only_mask)),
        "frac_neurons_tcr_dominated_ge80pct": float(np.mean(tcr_only_mask)),
        "frac_neurons_aux_dominated_ge50pct": float(np.mean(aux_dom_mask)),
        "readout_mass_epitope_dominated": float(np.sum(weights[epi_only_mask])),
        "readout_mass_tcr_dominated": float(np.sum(weights[tcr_only_mask])),
        "readout_mass_aux_dominated": float(np.sum(weights[aux_dom_mask])),
        "mean_neuron_frac_tcr": float(np.mean(frac_tcr)),
        "mean_neuron_frac_epi": float(np.mean(frac_epi)),
        "mean_neuron_frac_aux": float(np.mean(frac_aux)),
    }


def _vdjdb_epitope_counts() -> dict[str, int]:
    vdj = pd.read_csv(VDJDB_CSV)
    return vdj["Peptide"].astype(str).str.strip().value_counts().to_dict()


def _activation_shortcut_alignment(
    w_pep: np.ndarray,
    h_pep: np.ndarray,
    epitopes: list[str],
    groups: list[str],
    vdj_counts: dict[str, int],
    top_k: int = 10,
) -> dict[str, Any]:
    """Zero-retraining activation-weight shortcut alignment on IMMREP23 Seen vs. Unseen peptides."""
    _, s, vt = np.linalg.svd(w_pep.astype(np.float64), full_matrices=False)
    k = min(top_k, len(s))
    # Per-epitope unique representations (avoids TCR count imbalance)
    df_ep = pd.DataFrame({"epitope": epitopes, "group": groups})
    uniq_idx = df_ep.drop_duplicates("epitope").index.tolist()
    h_uniq = h_pep[uniq_idx].astype(np.float64)  # (N_ep, d_pep)
    ep_names = [epitopes[i] for i in uniq_idx]
    ep_groups = [groups[i] for i in uniq_idx]
    ep_counts = np.array([vdj_counts.get(e, 0) for e in ep_names], dtype=np.float64)
    seen_mask = np.array([g == "Seen" for g in ep_groups])
    unseen_mask = ~seen_mask

    # Projection coordinates onto top-k right singular vectors of W_pep, weighted by s_i
    proj = (h_uniq @ vt[:k].T) * s[:k][None, :]  # (N_ep, k)
    proj_energy = proj ** 2

    sv_rows = []
    for i in range(k):
        rho, pval = spearmanr(proj_energy[:, i], ep_counts)
        seen_e = float(proj_energy[seen_mask, i].mean()) if seen_mask.any() else float("nan")
        unseen_e = float(proj_energy[unseen_mask, i].mean()) if unseen_mask.any() else float("nan")
        sv_rows.append(
            {
                "sv_index": i,
                "singular_value": float(s[i]),
                "vdjdb_count_spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
                "vdjdb_count_spearman_p": float(pval) if np.isfinite(pval) else 1.0,
                "mean_energy_seen": seen_e,
                "mean_energy_unseen": unseen_e,
                "seen_to_unseen_energy_ratio": seen_e / max(1e-12, unseen_e),
            }
        )

    # Rank candidate shortcut singular directions by seen/unseen energy ratio & VDJdb correlation
    ranked = sorted(
        sv_rows,
        key=lambda r: (r["seen_to_unseen_energy_ratio"] * (1.0 + max(0.0, r["vdjdb_count_spearman_rho"]))),
        reverse=True,
    )
    return {
        "n_unique_epitopes": len(ep_names),
        "per_sv_alignment": sv_rows,
        "top_shortcut_sv_candidates": [r["sv_index"] for r in ranked[:5]],
    }


def diagnose_ergo() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import torch

    tensors = load_file(str(EXPORTS / "ergo/weights.safetensors"))
    manifest = json.loads((EXPORTS / "ergo/layer_manifest.json").read_text())
    svd_cache: dict[str, np.ndarray] = {}

    w1 = tensors["hidden_layer.weight"]  # (500, 1000)
    w2 = tensors["output_layer.weight"]  # (1, 500)
    slices = manifest["audit_targets"][0]["col_slices"]

    mer = compute_mer(w1, slices)
    cmii = compute_cmii(w1, w2, list(range(0, 500)), list(range(500, 1000)))

    svd_full, (uf, sf, vtf) = svd_summary(w1)
    svd_tcr, (ut, st, vtt) = svd_summary(w1[:, 0:500])
    svd_pep, (up, sp, vtp) = svd_summary(w1[:, 500:1000])
    svd_cache.update({"w1_U": uf, "w1_S": sf, "w1_Vt": vtf, "w_tcr_U": ut, "w_tcr_S": st, "w_tcr_Vt": vtt, "w_pep_U": up, "w_pep_S": sp, "w_pep_Vt": vtp})

    # Zero-retraining forward pass on IMMREP23 peptides for activation-weight alignment
    sys.path.insert(0, str(BASE / "repos/ERGO"))
    try:
        from ERGO_models import DoubleLSTMClassifier
    finally:
        sys.path.remove(str(BASE / "repos/ERGO"))

    ckpt = torch.load(BASE / "repos/ERGO/models/lstm_vdjdb1.pt", map_location="cpu", weights_only=False)
    params = ckpt["params"]
    model = DoubleLSTMClassifier(params["emb_dim"], params["lstm_dim"], params["dropout"], torch.device("cpu"))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    df = pd.read_csv(IMMREP_CSV)
    aa_to_ix = {a: i for i, a in enumerate(["PAD"] + list("ARNDCEQGHILKMFPSTWYV"))}
    uniq_df = df.drop_duplicates("epitope").reset_index(drop=True)
    peps = uniq_df["epitope"].astype(str).tolist()
    enc = [[aa_to_ix.get(ch, 0) for ch in p] for p in peps]
    lens = torch.tensor([len(e) for e in enc], dtype=torch.int64)
    arr = np.zeros((len(enc), int(lens.max())), dtype=np.int64)
    for i, e in enumerate(enc):
        arr[i, : len(e)] = e
    with torch.no_grad():
        pep_emb = model.pep_embedding(torch.from_numpy(arr))
        pep_out = model.lstm_pass(model.pep_lstm, pep_emb, lens)
        h_pep = torch.stack([pep_out[i, l - 1] for i, l in enumerate(lens)]).numpy()

    act_align = _activation_shortcut_alignment(
        w1[:, 500:1000], h_pep, peps, uniq_df["group"].tolist(), _vdjdb_epitope_counts()
    )

    quant = {
        "model_id": "ergo",
        "architecture_family": "concatenation_mlp",
        "fusion_tensor": "hidden_layer.weight",
        "mer": mer,
        "cmii": cmii,
        "svd": {"full": svd_full, "tcr_cdr3b": svd_tcr, "peptide": svd_pep},
        "activation_shortcut_alignment": act_align,
        "shortcut_dominance_score": float(1.0 - cmii["cmii_readout_weighted"]),
    }
    return quant, svd_cache


def diagnose_ergo_ii() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import os
    import pickle
    from argparse import Namespace
    import torch

    tensors = load_file(str(EXPORTS / "ergo_ii/weights.safetensors"))
    manifest = json.loads((EXPORTS / "ergo_ii/layer_manifest.json").read_text())
    svd_cache: dict[str, np.ndarray] = {}

    w2 = tensors["hidden_layer2.weight"]  # (30, 951)
    out2 = tensors["output_layer2.weight"]  # (1, 30)
    slices = manifest["audit_targets"][0]["col_slices"]

    mer = compute_mer(w2, slices)
    tcr_cols = list(range(0, 100)) + list(range(751, 851))
    epi_cols = list(range(100, 600))
    aux_cols = list(range(600, 751)) + list(range(851, 951))
    cmii = compute_cmii(w2, out2, tcr_cols, epi_cols, aux_cols)

    svd_full, (uf, sf, vtf) = svd_summary(w2)
    svd_pep, (up, sp, vtp) = svd_summary(w2[:, 100:600])
    svd_tcr, (ut, st, vtt) = svd_summary(w2[:, tcr_cols])
    svd_aux, (ua, sa, vta) = svd_summary(w2[:, aux_cols])
    svd_cache.update(
        {
            "w2_U": uf, "w2_S": sf, "w2_Vt": vtf,
            "w_pep_U": up, "w_pep_S": sp, "w_pep_Vt": vtp,
            "w_tcr_U": ut, "w_tcr_S": st, "w_tcr_Vt": vtt,
            "w_aux_U": ua, "w_aux_S": sa, "w_aux_Vt": vta,
        }
    )

    # Auxiliary embedding table diagnostics
    aux_table_stats = {}
    for tname in ("v_embedding.weight", "j_embedding.weight", "mhc_embedding.weight"):
        emb = tensors[tname]
        row_norms = np.linalg.norm(emb[1:], axis=1)  # skip PAD row 0
        s_info, _ = svd_summary(emb[1:])
        aux_table_stats[tname] = {
            "vocab_size": int(emb.shape[0]),
            "mean_row_norm": float(row_norms.mean()),
            "max_row_norm": float(row_norms.max()),
            "std_row_norm": float(row_norms.std()),
            "effective_rank": s_info["effective_rank"],
        }

    # Activation-weight shortcut alignment for peptide LSTM -> W_pep
    ergo2_dir = BASE / "repos/ERGO-II"
    old_cwd = os.getcwd()
    os.chdir(ergo2_dir)
    sys.path.insert(0, str(ergo2_dir))
    try:
        import Models

        meta_path = ergo2_dir / "Models/version_1veajht/meta_tags.csv"
        args_dict = {}
        for line in meta_path.read_text().splitlines()[1:]:
            k, v = line.strip().split(",")
            args_dict[k] = v if k in ("dataset", "tcr_encoding_model", "cat_encoding") else eval(v)
        hparams = Namespace(**args_dict)
        pep_enc = Models.LSTM_Encoder(hparams.aa_embedding_dim, hparams.lstm_dim, hparams.dropout)
        ckpt = torch.load(ergo2_dir / "Models/version_1veajht/checkpoints/_ckpt_epoch_10.ckpt", map_location="cpu", weights_only=False)
        pep_sd = {k.replace("pep_encoder.", "", 1): v for k, v in ckpt["state_dict"].items() if k.startswith("pep_encoder.")}
        pep_enc.load_state_dict(pep_sd, strict=True)
        pep_enc.eval()

        df = pd.read_csv(IMMREP_CSV)
        uniq_df = df.drop_duplicates("epitope").reset_index(drop=True)
        aa_to_ix = {a: i for i, a in enumerate(["PAD"] + list("ARNDCEQGHILKMFPSTWYV"))}
        peps = uniq_df["epitope"].astype(str).tolist()
        enc = [[aa_to_ix.get(ch, 0) for ch in p] for p in peps]
        lens = torch.tensor([len(e) for e in enc], dtype=torch.int64)
        arr = np.zeros((len(enc), int(lens.max())), dtype=np.int64)
        for i, e in enumerate(enc):
            arr[i, : len(e)] = e
        with torch.no_grad():
            h_pep = pep_enc(torch.from_numpy(arr), lens).numpy()
    finally:
        os.chdir(old_cwd)
        if str(ergo2_dir) in sys.path:
            sys.path.remove(str(ergo2_dir))

    act_align = _activation_shortcut_alignment(
        w2[:, 100:600], h_pep, peps, uniq_df["group"].tolist(), _vdjdb_epitope_counts()
    )

    quant = {
        "model_id": "ergo_ii",
        "architecture_family": "concatenation_mlp",
        "fusion_tensor": "hidden_layer2.weight (paired_ab)",
        "mer": mer,
        "cmii": cmii,
        "svd": {"full": svd_full, "peptide": svd_pep, "tcr_cdr3ab": svd_tcr, "auxiliary_vj_mhc_type": svd_aux},
        "aux_embedding_tables": aux_table_stats,
        "activation_shortcut_alignment": act_align,
        "shortcut_dominance_score": float(1.0 - cmii["cmii_readout_weighted"]),
    }
    return quant, svd_cache


def diagnose_nettcr22() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tensors = load_file(str(EXPORTS / "nettcr_2_2/weights.safetensors"))
    manifest = json.loads((EXPORTS / "nettcr_2_2/layer_manifest.json").read_text())
    svd_cache: dict[str, np.ndarray] = {}

    folds = manifest["ensemble_folds"]
    ens_w1 = tensors["ensemble.dense_hidden.weight"]  # (20, 64, 560)
    ens_w2 = tensors["ensemble.dense_out.weight"]  # (20, 1, 64)
    col_slices = manifest["audit_targets"][0]["col_slices"]

    # 1. Per-fold MER & CMII averaged across all 20 models
    mer_per_fold = [compute_mer(ens_w1[i], col_slices) for i in range(len(folds))]
    mer_avg: dict[str, dict[str, float]] = {}
    for br in col_slices:
        mer_avg[br] = {
            "dim": 80,
            "mean_mer": float(np.mean([m[br]["mer"] for m in mer_per_fold])),
            "std_mer": float(np.std([m[br]["mer"] for m in mer_per_fold])),
            "mean_dim_normalized_mer": float(np.mean([m[br]["dim_normalized_mer"] for m in mer_per_fold])),
        }

    # Aggregate CDR1/2 germline vs CDR3 vs Peptide energy
    mer_grouped = {
        "peptide": mer_avg["pep"]["mean_mer"],
        "cdr3_ab": mer_avg["a3"]["mean_mer"] + mer_avg["b3"]["mean_mer"],
        "cdr12_germline": mer_avg["a1"]["mean_mer"] + mer_avg["a2"]["mean_mer"] + mer_avg["b1"]["mean_mer"] + mer_avg["b2"]["mean_mer"],
    }

    cmii_folds = [
        compute_cmii(ens_w1[i], ens_w2[i], list(range(80, 560)), list(range(0, 80)))
        for i in range(len(folds))
    ]
    cmii_avg = {
        k: float(np.mean([c[k] for c in cmii_folds]))
        for k in cmii_folds[0]
        if isinstance(cmii_folds[0][k], (int, float))
    }

    # 2. Cross-ensemble peptide subspace consensus (top-5 right singular vectors of dense_hidden[:, 0:80])
    pep_vts = []
    pep_eff_ranks = []
    for i in range(len(folds)):
        info_i, (_, _, vti) = svd_summary(ens_w1[i, :, 0:80])
        pep_vts.append(vti[:5])  # (5, 80)
        pep_eff_ranks.append(info_i["effective_rank"])

    # Also compute mean-stacked SVD across all 20 folds concatenated vertically: (1280, 560)
    stacked_w1 = ens_w1.reshape(-1, 560)
    svd_full, (uf, sf, vtf) = svd_summary(stacked_w1)
    svd_pep, (up, sp, vtp) = svd_summary(stacked_w1[:, 0:80])
    svd_cdr3, (u3, s3, vt3) = svd_summary(np.concatenate([stacked_w1[:, 240:320], stacked_w1[:, 480:560]], axis=1))
    svd_germ, (ug, sg, vtg) = svd_summary(
        np.concatenate([stacked_w1[:, 80:240], stacked_w1[:, 320:480]], axis=1)
    )
    svd_cache.update(
        {
            "ens_w1_S": sf, "ens_w1_Vt": vtf,
            "ens_pep_S": sp, "ens_pep_Vt": vtp,
            "ens_cdr3_S": s3, "ens_cdr3_Vt": vt3,
            "ens_germ_S": sg, "ens_germ_Vt": vtg,
        }
    )

    # Mean pairwise Grassmannian subspace overlap (||V_i V_j^T||_F^2 / 5) across 20 folds
    overlaps = []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            ov = float(np.sum((pep_vts[i] @ pep_vts[j].T) ** 2) / 5.0)
            overlaps.append(ov)

    # 3. Native BLOSUM50 Motif Decoding for peptide Conv1D filters in fold 0 (t.0.v.1)
    f0 = folds[0]
    decoded_pep_filters = []
    df = pd.read_csv(IMMREP_CSV)
    uniq_df = df.drop_duplicates("epitope").reset_index(drop=True)
    # Encode unique peptides for filter selectivity check
    aa_map = {a: BLOSUM50_MAT[i] for i, a in enumerate(AA_ORDER)}
    pep_enc = np.full((len(uniq_df), 12, 20), -1.0, dtype=np.float32)
    for idx, seq in enumerate(uniq_df["epitope"]):
        for j, ch in enumerate(str(seq)[:12]):
            if ch in aa_map:
                pep_enc[idx, j] = aa_map[ch]

    for ki, k in enumerate([1, 3, 5, 7, 9]):
        w_conv = tensors[f"{f0}.conv.pep.k{k}.weight"]  # (16, k, 20)
        b_conv = tensors[f"{f0}.conv.pep.k{k}.bias"]  # (16,)
        # Compute max-pooled activation on the 20 unique IMMREP23 peptides
        pad_l = (k - 1) // 2
        pad_r = k - 1 - pad_l
        x_pad = np.pad(pep_enc, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0.0)
        win = np.transpose(np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=k, axis=1), (0, 1, 3, 2))
        acts = np.maximum(np.einsum("nlkc,fkc->nlf", win, w_conv) + b_conv[None, None, :], 0.0).max(axis=1)  # (20, 16)

        # Decode top-2 highest-norm / highest-selectivity filters per kernel size
        for filt_idx in range(16):
            filt_w = w_conv[filt_idx]  # (k, 20)
            fnorm = float(np.linalg.norm(filt_w))
            # Cosine similarity with BLOSUM50 rows at each kernel position
            filt_norm = filt_w / (np.linalg.norm(filt_w, axis=1, keepdims=True) + 1e-8)
            sims = filt_norm @ BLOSUM50_NORM.T  # (k, 20)
            motif = "".join(AA_ORDER[int(np.argmax(sims[p]))] for p in range(k))
            a_vec = acts[:, filt_idx]
            mean_a = float(a_vec.mean())
            max_idx = int(np.argmax(a_vec))
            selectivity = float(a_vec[max_idx] / (mean_a + 1e-6)) if a_vec[max_idx] > 0 else 0.0
            decoded_pep_filters.append(
                {
                    "kernel_size": k,
                    "filter_idx": filt_idx,
                    "dense_col_idx": ki * 16 + filt_idx,
                    "frobenius_norm": fnorm,
                    "blosum50_consensus_motif": motif,
                    "top_activating_epitope": str(uniq_df.at[max_idx, "epitope"]),
                    "top_epitope_group": str(uniq_df.at[max_idx, "group"]),
                    "selectivity_max_over_mean": selectivity,
                }
            )

    top_selective_filters = sorted(decoded_pep_filters, key=lambda r: r["selectivity_max_over_mean"], reverse=True)[:12]

    quant = {
        "model_id": "nettcr_2_2",
        "architecture_family": "multiscale_cnn_dense",
        "fusion_tensor": "ensemble.dense_hidden.weight (20 x 64 x 560)",
        "mer_7branch_ensemble_mean": mer_avg,
        "mer_grouped": mer_grouped,
        "cmii_ensemble_mean": cmii_avg,
        "svd": {
            "stacked_full": svd_full,
            "stacked_peptide": svd_pep,
            "stacked_cdr3_ab": svd_cdr3,
            "stacked_cdr12_germline": svd_germ,
            "per_fold_pep_effective_rank_mean": float(np.mean(pep_eff_ranks)),
            "cross_ensemble_top5_pep_subspace_overlap": float(np.mean(overlaps)),
        },
        "top_selective_peptide_conv_filters_fold0": top_selective_filters,
        "shortcut_dominance_score": float(1.0 - cmii_avg["cmii_readout_weighted"]),
    }
    return quant, svd_cache


def diagnose_titan() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tensors = load_file(str(EXPORTS / "titan/weights.safetensors"))
    manifest = json.loads((EXPORTS / "titan/layer_manifest.json").read_text())
    svd_cache: dict[str, np.ndarray] = {}

    w0 = tensors["dense_layers.dense_0.projection.weight"]  # (2048, 3130)
    slices = manifest["audit_targets"][0]["col_slices"]
    mer = compute_mer(w0, slices)
    mer_grouped = {
        "epitope_smiles_total": sum(mer[k]["mer"] for k in slices if k.startswith("epitope_")),
        "tcr_total": sum(mer[k]["mer"] for k in slices if k.startswith("tcr_")),
    }
    cmii = compute_cmii(w0, None, list(range(1568, 3130)), list(range(0, 1568)))

    svd_epi, (ue, se, vte) = svd_summary(w0[:, 0:1568])
    svd_tcr, (ut, st, vtt) = svd_summary(w0[:, 1568:3130])
    svd_cache.update({"w0_epi_S": se, "w0_epi_Vt": vte, "w0_tcr_S": st, "w0_tcr_Vt": vtt})

    # Audit bimodal context-attention blocks: Reference-only vs Cross-Context projection norms & effective rank
    attn_audit: dict[str, list[dict[str, Any]]] = {"ligand": [], "receptor": []}
    for side in ("ligand", "receptor"):
        for idx in range(4):
            prefix = f"context_attention_{side}_layers.context_attention_{side}_{idx}"
            w_ref = tensors[f"{prefix}.reference_projection.projection.weight"]
            w_ctx = tensors[f"{prefix}.context_projection.projection.weight"]
            w_alpha = tensors[f"{prefix}.alpha_projection.projection.weight"]
            ref_info, _ = svd_summary(w_ref)
            ctx_info, _ = svd_summary(w_ctx)
            ref_norm = ref_info["frobenius_norm"]
            ctx_norm = ctx_info["frobenius_norm"]
            attn_audit[side].append(
                {
                    "block": idx,
                    "ref_frobenius": ref_norm,
                    "ctx_frobenius": ctx_norm,
                    "ref_to_ctx_norm_ratio": ref_norm / max(1e-12, ctx_norm),
                    "ref_effective_rank": ref_info["effective_rank"],
                    "ctx_effective_rank": ctx_info["effective_rank"],
                    "alpha_norm": float(np.linalg.norm(w_alpha)),
                }
            )

    quant = {
        "model_id": "titan",
        "architecture_family": "bimodal_cross_attention",
        "fusion_tensor": "dense_layers.dense_0.projection.weight (2048 x 3130)",
        "mer": mer,
        "mer_grouped": mer_grouped,
        "cmii": cmii,
        "svd": {"dense0_epitope_smiles": svd_epi, "dense0_tcr": svd_tcr},
        "context_attention_audit": attn_audit,
        "shortcut_dominance_score": float(1.0 - cmii["cmii_unweighted"]),
    }
    return quant, svd_cache


def diagnose_panpep() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import joblib
    import torch
    import torch.nn.functional as F

    tensors = load_file(str(EXPORTS / "panpep/weights.safetensors"))
    svd_cache: dict[str, np.ndarray] = {}

    mem = tensors["ntm.content_memory"]  # (3, 1418)
    q_w = tensors["ntm.query.weight"]  # (3, 75)
    q_b = tensors["ntm.query.bias"]  # (3,)

    # 1. NTM memory bank SVD & pairwise cosine similarity between the 3 basis models
    mem_svd, (um, sm, vtm) = svd_summary(mem)
    mem_normed = mem / (np.linalg.norm(mem, axis=1, keepdims=True) + 1e-8)
    cos_mat = (mem_normed @ mem_normed.T).tolist()
    svd_cache.update({"ntm_mem_U": um, "ntm_mem_S": sm, "ntm_mem_Vt": vtm})

    # 2. Per-basis classifier modality split (peptide: 0..224, boundary: 224..256, tcr: 256..608)
    slices = {"peptide": [0, 224], "boundary": [224, 256], "tcr_cdr3b": [256, 608]}
    basis_mers = {}
    for m in range(mem.shape[0]):
        w_grp = tensors[f"ntm.basis_{m}.linear_out_grouped.weight"]
        basis_mers[f"basis_{m}"] = compute_mer(w_grp, slices)

    # 3. Read-head routing entropy across IMMREP23 Seen vs. Unseen peptides
    req_dir = BASE / "repos/PanPep/Requirements"
    aa_dict = joblib.load(req_dir / "dic_Atchley_factors.pkl")
    pos_enc = np.array([[pos / np.power(10000, 2.0 * (j // 2) / 5) for j in range(5)] for pos in range(40)])
    pos_enc[:, 0::2] = np.sin(pos_enc[:, 0::2])
    pos_enc[:, 1::2] = np.cos(pos_enc[:, 1::2])

    df = pd.read_csv(IMMREP_CSV).drop_duplicates("epitope").reset_index(drop=True)
    eye3 = torch.eye(3)
    qw_t, qb_t = torch.from_numpy(q_w), torch.from_numpy(q_b)

    routing_rows = []
    for row in df.itertuples(index=False):
        s = str(row.epitope)[:15]
        arr = np.zeros((15, 5), dtype=np.float32)
        for i, aa in enumerate(s):
            if aa in aa_dict:
                arr[i] = aa_dict[aa]
        pad_mask = np.abs(arr).sum(axis=-1) == 0
        n_non = int((~pad_mask).sum())
        if n_non > 0:
            arr[~pad_mask] += pos_enc[:n_non]
        q = F.linear(torch.from_numpy(arr.flatten()).unsqueeze(0), qw_t, qb_t).view(1, 1, 3)
        r = F.softmax(F.cosine_similarity(eye3 + 1e-16, q + 1e-16, dim=-1), dim=1)[0].numpy()
        ent = float(-np.sum(r * np.log(r + 1e-12)))
        routing_rows.append(
            {
                "epitope": str(row.epitope),
                "group": str(row.group),
                "weights": [float(x) for x in r],
                "entropy": ent,
                "max_slot": int(np.argmax(r)),
                "max_weight": float(np.max(r)),
            }
        )

    seen_ent = [r["entropy"] for r in routing_rows if r["group"] == "Seen"]
    unseen_ent = [r["entropy"] for r in routing_rows if r["group"] == "Unseen"]
    max_ent = float(np.log(3.0))

    quant = {
        "model_id": "panpep",
        "architecture_family": "meta_learning_ntm",
        "ntm_memory_svd": mem_svd,
        "ntm_basis_cosine_similarity": cos_mat,
        "basis_classifier_mer": basis_mers,
        "read_head_routing": {
            "max_possible_entropy_ln3": max_ent,
            "seen_mean_entropy": float(np.mean(seen_ent)),
            "unseen_mean_entropy": float(np.mean(unseen_ent)),
            "seen_mean_max_weight": float(np.mean([r["max_weight"] for r in routing_rows if r["group"] == "Seen"])),
            "unseen_mean_max_weight": float(np.mean([r["max_weight"] for r in routing_rows if r["group"] == "Unseen"])),
            "per_epitope": routing_rows,
        },
        "shortcut_dominance_score": float(np.mean([r["max_weight"] for r in routing_rows])),
    }
    return quant, svd_cache


def diagnose_sceptr() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tensors = load_file(str(EXPORTS / "sceptr/weights.safetensors"))
    svd_cache: dict[str, np.ndarray] = {}

    w_init = tensors["_self_attention_stack._initial_projector.weight"]  # (64, 29)
    slices = {"aa_token": [0, 22], "cdr_compartment": [22, 28], "position": [28, 29]}
    init_mer = compute_mer(w_init, slices)

    # Compartment embedding geometry (7 compartments: CLS/PAD + 6 CDR loops)
    comp_emb = tensors["_token_embedder._compartment_embedding._token_embeddings"]  # (7, 6)
    comp_norms = [float(np.linalg.norm(comp_emb[i])) for i in range(comp_emb.shape[0])]
    comp_svd, (uc, sc, vtc) = svd_summary(comp_emb)
    svd_cache.update({"comp_U": uc, "comp_S": sc, "comp_Vt": vtc})

    layer_stats = []
    for layer in range(3):
        base = f"_self_attention_stack._standard_stack._self_attention_stack.layers.{layer}"
        qkv = tensors[f"{base}.self_attn.in_proj_weight"]  # (192, 64)
        out_p = tensors[f"{base}.self_attn.out_proj.weight"]  # (64, 64)
        q_info, _ = svd_summary(qkv[0:64])
        k_info, _ = svd_summary(qkv[64:128])
        v_info, _ = svd_summary(qkv[128:192])
        o_info, (uo, so, vto) = svd_summary(out_p)
        svd_cache.update({f"L{layer}_out_U": uo, f"L{layer}_out_S": so, f"L{layer}_out_Vt": vto})
        layer_stats.append(
            {
                "layer": layer,
                "Q_eff_rank": q_info["effective_rank"],
                "K_eff_rank": k_info["effective_rank"],
                "V_eff_rank": v_info["effective_rank"],
                "out_proj_eff_rank": o_info["effective_rank"],
                "out_proj_top3_frac": o_info["top3_energy_frac"],
            }
        )

    quant = {
        "model_id": "sceptr",
        "architecture_family": "tcr_only_contrastive_transformer",
        "structural_note": "No epitope encoder; zero-shot unseen-epitope generalization is structurally bounded at 0.50.",
        "initial_projector_mer": init_mer,
        "compartment_embedding_norms": comp_norms,
        "compartment_embedding_svd": comp_svd,
        "transformer_layers_svd": layer_stats,
        "shortcut_dominance_score": 1.0,  # structurally 100% TCR-only
    }
    return quant, svd_cache


def diagnose_epact() -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    if not (EXPORTS / "epact/weights.safetensors").exists():
        return None
    tensors = load_file(str(EXPORTS / "epact/weights.safetensors"))
    manifest = json.loads((EXPORTS / "epact/layer_manifest.json").read_text())
    svd_cache: dict[str, np.ndarray] = {}

    proj_stats = {}
    for k in sorted(tensors):
        if (k.startswith("tcr_projector.") or k.startswith("epi_projector.")) and k.endswith(".weight") and tensors[k].ndim == 2:
            info, (u, s, vt) = svd_summary(tensors[k])
            proj_stats[k] = info
            safe_k = k.replace(".", "_")
            svd_cache.update({f"{safe_k}_U": u, f"{safe_k}_S": s, f"{safe_k}_Vt": vt})

    clf_mer = {}
    clf_cmii = {}
    if "clf.0.weight" in tensors:
        w0 = tensors["clf.0.weight"]
        half = w0.shape[1] // 2
        clf_mer = compute_mer(w0, {"tcr_coembedding": [0, half], "pmhc_coembedding": [half, w0.shape[1]]})
        w1 = tensors.get("clf.3.weight")
        clf_cmii = compute_cmii(w0, w1, list(range(0, half)), list(range(half, w0.shape[1])))

    quant = {
        "model_id": "epact",
        "architecture_family": "dual_plm_contrastive_coembedding",
        "projector_svd": proj_stats,
        "clf_mer": clf_mer,
        "clf_cmii": clf_cmii,
        "shortcut_dominance_score": float(1.0 - clf_cmii.get("cmii_readout_weighted", 0.5)),
    }
    return quant, svd_cache


def write_summary_markdown(all_quants: dict[str, dict[str, Any]]) -> None:
    baseline_path = BASE / "baseline_scores/summary.json"
    base_scores = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}

    lines = [
        "# Phase 2 Quantitative Weight-Space Diagnostics Summary",
        "",
        "| Model | Family | IMMREP23 Seen | IMMREP23 Unseen | Key Weight-Space Finding |",
        "|---|---|:---:|:---:|---|",
    ]
    for mid, q in all_quants.items():
        bm = base_scores.get(mid, {}).get("immrep23", {})
        seen = f"{bm['groups']['Seen']['macro_pauc01']:.4f}" if bm else "—"
        unseen = f"{bm['groups']['Unseen']['macro_pauc01']:.4f}" if bm else "—"
        fam = q["architecture_family"]

        if mid == "ergo":
            finding = (
                f"MER: Pep={q['mer']['peptide']['mer']:.2%}, TCR={q['mer']['tcr_cdr3b']['mer']:.2%}; "
                f"CMII={q['cmii']['cmii_readout_weighted']:.3f}; "
                f"Pep r_eff={q['svd']['peptide']['effective_rank']:.1f}/500"
            )
        elif mid == "ergo_ii":
            aux_mer = sum(q["mer"][k]["mer"] for k in ("vb_gene", "jb_gene", "mhc_allele", "tcell_type", "va_gene", "ja_gene"))
            tcr_mer = q["mer"]["tcr_cdr3b"]["mer"] + q["mer"]["tcr_cdr3a"]["mer"]
            finding = (
                f"MER: Pep={q['mer']['peptide']['mer']:.2%}, TCRab={tcr_mer:.2%}, Aux(VJ/MHC)={aux_mer:.2%}; "
                f"CMII={q['cmii']['cmii_readout_weighted']:.3f}; "
                f"Pep r_eff={q['svd']['peptide']['effective_rank']:.1f}/30"
            )
        elif mid == "nettcr_2_2":
            mg = q["mer_grouped"]
            finding = (
                f"MER: Pep={mg['peptide']:.2%}, CDR3ab={mg['cdr3_ab']:.2%}, CDR1/2={mg['cdr12_germline']:.2%}; "
                f"CMII={q['cmii_ensemble_mean']['cmii_readout_weighted']:.3f}; "
                f"20-fold Pep top-5 overlap={q['svd']['cross_ensemble_top5_pep_subspace_overlap']:.3f}"
            )
        elif mid == "titan":
            mg = q["mer_grouped"]
            ratios = [b["ref_to_ctx_norm_ratio"] for b in q["context_attention_audit"]["ligand"]]
            finding = (
                f"dense_0 MER: SMILES={mg['epitope_smiles_total']:.2%}, TCR={mg['tcr_total']:.2%}; "
                f"CMII={q['cmii']['cmii_unweighted']:.3f}; "
                f"Ligand Attn Ref/Ctx ratio={np.mean(ratios):.2f}x"
            )
        elif mid == "panpep":
            rt = q["read_head_routing"]
            finding = (
                f"NTM Mem r_eff={q['ntm_memory_svd']['effective_rank']:.2f}/3; "
                f"Routing H(Seen)={rt['seen_mean_entropy']:.3f}, H(Unseen)={rt['unseen_mean_entropy']:.3f} (max={rt['max_possible_entropy_ln3']:.3f}); "
                f"Basis0 Pep MER={q['basis_classifier_mer']['basis_0']['peptide']['mer']:.2%}"
            )
        elif mid == "sceptr":
            im = q["initial_projector_mer"]
            finding = (
                f"TCR-only (no epitope path); InitProj MER: AA={im['aa_token']['mer']:.2%}, "
                f"CDR_comp={im['cdr_compartment']['mer']:.2%}, Pos={im['position']['mer']:.2%}; "
                f"L2 out_proj r_eff={q['transformer_layers_svd'][2]['out_proj_eff_rank']:.1f}/64"
            )
        elif mid == "epact":
            tp3 = q["projector_svd"].get("tcr_projector.3.weight", {})
            ep3 = q["projector_svd"].get("epi_projector.3.weight", {})
            finding = (
                f"clf MER: TCR={q['clf_mer']['tcr_coembedding']['mer']:.2%}, pMHC={q['clf_mer']['pmhc_coembedding']['mer']:.2%}; "
                f"CMII={q['clf_cmii']['cmii_readout_weighted']:.3f}; "
                f"tcr_proj.3 r_eff={tp3.get('effective_rank', 0):.1f}/512 (top10={tp3.get('top10_energy_frac', 0):.1%}) vs epi_proj.3 r_eff={ep3.get('effective_rank', 0):.1f}/512"
            )
        else:
            finding = f"Shortcut score={q.get('shortcut_dominance_score', float('nan')):.3f}"

        lines.append(f"| `{mid}` | `{fam}` | {seen} | {unseen} | {finding} |")

    (AUDITS / "phase2_summary_table.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Quantitative Weight-Space Diagnostics")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ergo", "ergo_ii", "nettcr_2_2", "titan", "panpep", "sceptr", "epact"],
        choices=["ergo", "ergo_ii", "nettcr_2_2", "titan", "panpep", "sceptr", "epact"],
    )
    args = parser.parse_args()

    AUDITS.mkdir(parents=True, exist_ok=True)
    runners = {
        "ergo": diagnose_ergo,
        "ergo_ii": diagnose_ergo_ii,
        "nettcr_2_2": diagnose_nettcr22,
        "titan": diagnose_titan,
        "panpep": diagnose_panpep,
        "sceptr": diagnose_sceptr,
        "epact": diagnose_epact,
    }

    all_quants: dict[str, dict[str, Any]] = {}
    for mid in args.models:
        res = runners[mid]()
        if res is None:
            print(f"  [{mid:10s}] not exported yet — skipping.")
            continue
        quant, svd_cache = res
        all_quants[mid] = quant
        (AUDITS / f"{mid}_quant.json").write_text(json.dumps(quant, indent=2))
        np.savez_compressed(AUDITS / f"{mid}_svd_cache.npz", **svd_cache)
        print(f"  [{mid:10s}] wrote {mid}_quant.json + {mid}_svd_cache.npz ({len(svd_cache)} cached SVD arrays)")

    write_summary_markdown(all_quants)
    print(f"\nWrote {AUDITS / 'phase2_summary_table.md'}")


if __name__ == "__main__":
    main()
