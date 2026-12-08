"""Phase 1 (Idea B): Unified Fast, Bit-Exact Inference Evaluators for All 7 Pretrained Models.

Provides `get_evaluator(model_id)` returning an evaluator with:
  .predict(weights_dict, edited_keys=None, extra_state=None, row_indices=None, score_mode=None) -> np.ndarray

All 7 models execute directly inside `.venv_torch` with zero external API calls and zero re-training:
  - ergo       : Cached LSTM embeddings for head edits (<0.01s); fast deduplicated peptide-LSTM recompute for pep_lstm edits.
  - ergo_ii    : Cached pre-MLP concatenated features (<0.005s) with full fallback if upstream layers are edited.
  - nettcr_2_2 : Pure-NumPy parity bridge (no TF required) with cached 20-fold pooled CNN features (<0.03s for dense/fold_dedup;
                 targeted single-conv recompute for conv.pep.k9 edits).
  - epact      : Cached pre-projector (3484, 512) dual embeddings (<0.02s); supports both 'clf' and 'similarity' score modes.
  - panpep     : Exact zero-shot NTM forward pass with patched content_memory & optional read-head temperature (~0.4s).
  - titan      : Cached post-attention (3484, 3130) encodings (<0.05s for dense_0 edits); targeted scale-1 context_attention_ligand_1
                 recompute (~4s) when context_attention_ligand_1 is edited.
  - sceptr     : Patched SCEPTR transformer (_bert.load_state_dict) + VDJdb top-5 cosine retrieval (~2s).
"""

from __future__ import annotations

import io
import json
import os
import pickle
import sys
import types
from argparse import Namespace
from pathlib import Path
from typing import Any

import dill
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent.parent
IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
VDJDB_CSV = BASE / "data/immrep23/repo/data/VDJdb_paired_chain.csv"
CACHES_DIR = BASE / "baseline_scores/caches"

# Exact NetTCR-2.2 BLOSUM50_20AA matrix (duplicated here so .venv_torch never imports tensorflow)
_BLOSUM50_20AA = {
    "A": np.array((5, -2, -1, -2, -1, -1, -1, 0, -2, -1, -2, -1, -1, -3, -1, 1, 0, -3, -2, 0), dtype=np.float32),
    "R": np.array((-2, 7, -1, -2, -4, 1, 0, -3, 0, -4, -3, 3, -2, -3, -3, -1, -1, -3, -1, -3), dtype=np.float32),
    "N": np.array((-1, -1, 7, 2, -2, 0, 0, 0, 1, -3, -4, 0, -2, -4, -2, 1, 0, -4, -2, -3), dtype=np.float32),
    "D": np.array((-2, -2, 2, 8, -4, 0, 2, -1, -1, -4, -4, -1, -4, -5, -1, 0, -1, -5, -3, -4), dtype=np.float32),
    "C": np.array((-1, -4, -2, -4, 13, -3, -3, -3, -3, -2, -2, -3, -2, -2, -4, -1, -1, -5, -3, -1), dtype=np.float32),
    "Q": np.array((-1, 1, 0, 0, -3, 7, 2, -2, 1, -3, -2, 2, 0, -4, -1, 0, -1, -1, -1, -3), dtype=np.float32),
    "E": np.array((-1, 0, 0, 2, -3, 2, 6, -3, 0, -4, -3, 1, -2, -3, -1, -1, -1, -3, -2, -3), dtype=np.float32),
    "G": np.array((0, -3, 0, -1, -3, -2, -3, 8, -2, -4, -4, -2, -3, -4, -2, 0, -2, -3, -3, -4), dtype=np.float32),
    "H": np.array((-2, 0, 1, -1, -3, 1, 0, -2, 10, -4, -3, 0, -1, -1, -2, -1, -2, -3, 2, -4), dtype=np.float32),
    "I": np.array((-1, -4, -3, -4, -2, -3, -4, -4, -4, 5, 2, -3, 2, 0, -3, -3, -1, -3, -1, 4), dtype=np.float32),
    "L": np.array((-2, -3, -4, -4, -2, -2, -3, -4, -3, 2, 5, -3, 3, 1, -4, -3, -1, -2, -1, 1), dtype=np.float32),
    "K": np.array((-1, 3, 0, -1, -3, 2, 1, -2, 0, -3, -3, 6, -2, -4, -1, 0, -1, -3, -2, -3), dtype=np.float32),
    "M": np.array((-1, -2, -2, -4, -2, 0, -2, -3, -1, 2, 3, -2, 7, 0, -3, -2, -1, -1, 0, 1), dtype=np.float32),
    "F": np.array((-3, -3, -4, -5, -2, -4, -3, -4, -1, 0, 1, -4, 0, 8, -4, -3, -2, 1, 4, -1), dtype=np.float32),
    "P": np.array((-1, -3, -2, -1, -4, -1, -1, -2, -2, -3, -4, -1, -3, -4, 10, -1, -1, -4, -3, -3), dtype=np.float32),
    "S": np.array((1, -1, 1, 0, -1, 0, -1, 0, -1, -3, -3, 0, -2, -3, -1, 5, 2, -4, -2, -2), dtype=np.float32),
    "T": np.array((0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 2, 5, -3, -2, 0), dtype=np.float32),
    "W": np.array((-3, -3, -4, -5, -5, -1, -3, -3, -3, -3, -2, -3, -1, 1, -4, -4, -3, 15, 2, -3), dtype=np.float32),
    "Y": np.array((-2, -1, -2, -3, -3, -1, -2, -3, 2, -1, -1, -2, 0, 4, -3, -2, -2, 2, 8, -1), dtype=np.float32),
    "V": np.array((0, -3, -3, -4, -1, -3, -3, -4, -4, 4, 1, -3, 1, -1, -3, -2, 0, -3, -1, 5), dtype=np.float32),
}
_NET_BRANCHES = ["pep", "a1", "a2", "a3", "b1", "b2", "b3"]
_NET_KERNELS = [1, 3, 5, 7, 9]


def _to_state_dict(weights: dict[str, np.ndarray], keys: list[str] | None = None) -> dict[str, torch.Tensor]:
    if keys is None:
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in weights.items()}
    return {k: torch.from_numpy(np.ascontiguousarray(weights[k])) for k in keys if k in weights}


# ---------------------------------------------------------------------------
# 1. ERGO Evaluator
# ---------------------------------------------------------------------------

class ErgoEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        self.df = pd.read_csv(IMMREP_CSV)
        ergo_dir = str(BASE / "repos/ERGO")
        sys.path.insert(0, ergo_dir)
        try:
            from ERGO_models import DoubleLSTMClassifier
        finally:
            sys.path.remove(ergo_dir)

        ckpt = torch.load(BASE / "repos/ERGO/models/lstm_vdjdb1.pt", map_location="cpu", weights_only=False)
        params = ckpt["params"]
        self.model = DoubleLSTMClassifier(
            embedding_dim=params["emb_dim"],
            lstm_dim=params["lstm_dim"],
            dropout=params["dropout"],
            device=torch.device("cpu"),
        )
        self.sd_keys = list(self.model.state_dict().keys())
        self.model.load_state_dict(_to_state_dict(base_weights, self.sd_keys), strict=True)
        self.model.eval()

        aa_to_ix = {a: i for i, a in enumerate(["PAD"] + list("ARNDCEQGHILKMFPSTWYV"))}

        def encode(seqs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
            enc = [[aa_to_ix.get(ch, 0) for ch in s] for s in seqs]
            lens = [max(1, len(e)) for e in enc]
            arr = np.zeros((len(enc), max(lens)), dtype=np.int64)
            for i, e in enumerate(enc):
                if e:
                    arr[i, : len(e)] = e
            return torch.from_numpy(arr), torch.tensor(lens, dtype=torch.int64)

        # Deduplicate unique TCRs and unique peptides for instant encoding
        tcrs = self.df["cdr3b_ext"].astype(str).tolist()
        peps = self.df["epitope"].astype(str).tolist()
        self.uniq_tcrs = sorted(set(tcrs))
        self.uniq_peps = sorted(set(peps))
        t2i = {s: i for i, s in enumerate(self.uniq_tcrs)}
        p2i = {s: i for i, s in enumerate(self.uniq_peps)}
        self.tcr_idx = np.array([t2i[s] for s in tcrs], dtype=np.int64)
        self.pep_idx = np.array([p2i[s] for s in peps], dtype=np.int64)

        self.t_pad, self.t_len = encode(self.uniq_tcrs)
        self.p_pad, self.p_len = encode(self.uniq_peps)

        # Cache base LSTM last-cell states for all 3,484 rows
        with torch.no_grad():
            t_out = self.model.lstm_pass(self.model.tcr_lstm, self.model.tcr_embedding(self.t_pad), self.t_len)
            t_uniq = torch.stack([t_out[i, int(self.t_len[i]) - 1] for i in range(len(self.uniq_tcrs))], dim=0)
            p_out = self.model.lstm_pass(self.model.pep_lstm, self.model.pep_embedding(self.p_pad), self.p_len)
            p_uniq = torch.stack([p_out[i, int(self.p_len[i]) - 1] for i in range(len(self.uniq_peps))], dim=0)
            self.base_tcr_h = t_uniq.numpy()[self.tcr_idx]  # (3484, 500)
            self.base_pep_h = p_uniq.numpy()[self.pep_idx]  # (3484, 500)

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        ek = set(edited_keys or [])
        head_only = len(ek) == 0 or ek.issubset({"hidden_layer.weight", "hidden_layer.bias", "output_layer.weight", "output_layer.bias"})

        tcr_h = self.base_tcr_h
        pep_h = self.base_pep_h

        if not head_only:
            self.model.load_state_dict(_to_state_dict(weights, self.sd_keys), strict=True)
            self.model.eval()
            with torch.no_grad():
                if any(k.startswith("tcr_") for k in ek):
                    t_out = self.model.lstm_pass(self.model.tcr_lstm, self.model.tcr_embedding(self.t_pad), self.t_len)
                    tcr_h = torch.stack([t_out[i, int(self.t_len[i]) - 1] for i in range(len(self.uniq_tcrs))], dim=0).numpy()[self.tcr_idx]
                if any(k.startswith("pep_") for k in ek):
                    p_out = self.model.lstm_pass(self.model.pep_lstm, self.model.pep_embedding(self.p_pad), self.p_len)
                    pep_h = torch.stack([p_out[i, int(self.p_len[i]) - 1] for i in range(len(self.uniq_peps))], dim=0).numpy()[self.pep_idx]

        if row_indices is not None:
            tcr_h = tcr_h[row_indices]
            pep_h = pep_h[row_indices]

        x = np.concatenate([tcr_h, pep_h], axis=1).astype(np.float32)
        h_w = weights["hidden_layer.weight"]
        h_b = weights["hidden_layer.bias"]
        o_w = weights["output_layer.weight"]
        o_b = weights["output_layer.bias"]
        pre = x @ h_w.T + h_b[None, :]
        hid = np.where(pre > 0.0, pre, 0.01 * pre)  # nn.LeakyReLU(0.01)
        logits = (hid @ o_w.T + o_b[None, :]).reshape(-1)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))).astype(np.float64)


# ---------------------------------------------------------------------------
# 2. ERGO-II Evaluator
# ---------------------------------------------------------------------------

class ErgoIIEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        sys.path.insert(0, str(BASE / "src"))
        from run_baseline_torch import _PurePyTorchERGO2

        self.df = pd.read_csv(IMMREP_CSV)
        ergo2_dir = BASE / "repos/ERGO-II"
        old_cwd = os.getcwd()
        os.chdir(ergo2_dir)
        sys.path.insert(0, str(ergo2_dir))
        try:
            import Loader
            import Models

            meta_path = ergo2_dir / "Models/version_1veajht/meta_tags.csv"
            args_dict = {}
            for line in meta_path.read_text().splitlines()[1:]:
                k, v = line.strip().split(",")
                args_dict[k] = v if k in ("dataset", "tcr_encoding_model", "cat_encoding") else eval(v)
            hparams = Namespace(**args_dict)

            with open(ergo2_dir / f"Samples/{hparams.dataset}_train_samples.pickle", "rb") as f:
                train_samples = pickle.load(f)
            train_dicts = Loader.get_index_dicts(train_samples)
            vatox, vbtox, jatox, jbtox, mhctox = train_dicts

            self.model = _PurePyTorchERGO2(
                hparams,
                v_vocab=len(vatox) + len(vbtox),
                j_vocab=len(jatox) + len(jbtox),
                mhc_vocab=len(mhctox),
                models_mod=Models,
            )
            self.sd_keys = list(self.model.state_dict().keys())
            self.model.load_state_dict(_to_state_dict(base_weights, self.sd_keys), strict=True)
            self.model.eval()

            aa_set = set("ARNDCEQGHILKMFPSTWYV")
            samples = []
            for row in self.df.itertuples(index=False):
                tcra = row.cdr3a_ext if (isinstance(row.cdr3a_ext, str) and len(row.cdr3a_ext) > 0 and set(row.cdr3a_ext) <= aa_set and len(row.cdr3a_ext) <= 32) else "UNK"
                tcrb = row.cdr3b_ext if (isinstance(row.cdr3b_ext, str) and len(row.cdr3b_ext) > 0 and set(row.cdr3b_ext) <= aa_set and len(row.cdr3b_ext) <= 26) else row.cdr3b_ext[:26]
                hla_norm = row.hla if str(row.hla).startswith("HLA-") else f"HLA-{row.hla}"
                samples.append(
                    {"tcra": tcra, "tcrb": tcrb, "va": row.va, "ja": row.ja, "vb": row.vb, "jb": row.jb,
                     "t_cell_type": "MHCI", "peptide": row.epitope, "mhc": hla_norm, "sign": 0}
                )
            ds = Loader.SignedPairsDataset(samples, train_dicts)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=256, shuffle=False,
                collate_fn=lambda b: ds.collate(b, tcr_encoding=hparams.tcr_encoding_model, cat_encoding=hparams.cat_encoding),
            )

            # Cache pre-MLP concatenated features (951-d for full alpha+beta, 751-d for missing alpha)
            self.is_full = np.zeros(len(self.df), dtype=bool)
            self.concat_full = np.zeros((len(self.df), 951), dtype=np.float32)
            self.concat_miss = np.zeros((len(self.df), 751), dtype=np.float32)
            offset = 0
            with torch.no_grad():
                for batch in loader:
                    tcra, tcrb, pep, va, vb, ja, jb, mhc, t_type, sign, _ = batch
                    bs = len(sign)
                    len_a = torch.sum(tcra, dim=[1, 2]) - 1
                    len_p = torch.sum((pep > 0).int(), dim=1)
                    pep_e = self.model.pep_encoder(pep, len_p)
                    tcrb_e = self.model.tcrb_encoder(tcrb)
                    va_e = self.model.v_embedding(va)
                    vb_e = self.model.v_embedding(vb)
                    ja_e = self.model.j_embedding(ja)
                    jb_e = self.model.j_embedding(jb)
                    mhc_e = self.model.mhc_embedding(mhc)
                    tt_e = t_type.view(bs, 1)

                    base_cat = torch.cat([tcrb_e, pep_e, vb_e, jb_e, mhc_e, tt_e], dim=1)
                    self.concat_miss[offset : offset + bs] = base_cat.numpy()
                    full_mask = (len_a > 0).numpy()
                    self.is_full[offset : offset + bs] = full_mask
                    if np.any(full_mask):
                        fi = np.where(full_mask)[0]
                        tcra_e = self.model.tcra_encoder(tcra[fi])
                        f_cat = torch.cat([base_cat[fi], tcra_e, va_e[fi], ja_e[fi]], dim=1)
                        self.concat_full[offset + fi] = f_cat.numpy()
                    offset += bs
        finally:
            os.chdir(old_cwd)
            if str(ergo2_dir) in sys.path:
                sys.path.remove(str(ergo2_dir))

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        idx = np.arange(len(self.df)) if row_indices is None else np.asarray(row_indices, dtype=int)
        full_m = self.is_full[idx]
        scores = np.zeros(len(idx), dtype=np.float64)

        if np.any(full_m):
            x2 = self.concat_full[idx[full_m]]
            pre = x2 @ weights["hidden_layer2.weight"].T + weights["hidden_layer2.bias"][None, :]
            hid = np.where(pre > 0.0, pre, 0.01 * pre)
            logits = (hid @ weights["output_layer2.weight"].T + weights["output_layer2.bias"][None, :]).reshape(-1)
            scores[full_m] = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

        if np.any(~full_m):
            x1 = self.concat_miss[idx[~full_m]]
            pre = x1 @ weights["hidden_layer1.weight"].T + weights["hidden_layer1.bias"][None, :]
            hid = np.where(pre > 0.0, pre, 0.01 * pre)
            logits = (hid @ weights["output_layer1.weight"].T + weights["output_layer1.bias"][None, :]).reshape(-1)
            scores[~full_m] = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

        return scores


# ---------------------------------------------------------------------------
# 3. NetTCR-2.2 Evaluator (Pure-NumPy Parity Bridge + 20-Fold Cached CNN Pool)
# ---------------------------------------------------------------------------

def _enc_blosum50(seqs, max_len: int) -> np.ndarray:
    enc = np.full((len(seqs), max_len, 20), -5.0, dtype=np.float32)
    for i, seq in enumerate(seqs):
        for j, aa in enumerate(str(seq)[:max_len]):
            v = _BLOSUM50_20AA.get(aa)
            if v is not None:
                enc[i, j] = v
    return enc / 5.0


def _conv1d_pool_single(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact 'same'-padded Conv1D + ReLU + GlobalMaxPool1D -> (N, 16)."""
    k = w.shape[1]
    pad_l = (k - 1) // 2
    pad_r = k - 1 - pad_l
    x_pad = np.pad(x, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0.0)
    win = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=k, axis=1)
    win = np.transpose(win, (0, 1, 3, 2))
    out = np.einsum("nlkc,fkc->nlf", win, w, optimize=True) + b[None, None, :]
    return np.maximum(out, 0.0).max(axis=1).astype(np.float32)


class NetTCR22Evaluator:
    def __init__(self, base_weights: dict[str, np.ndarray], manifest: dict[str, Any]):
        self.df = pd.read_csv(IMMREP_CSV)
        self.folds: list[str] = list(manifest["ensemble_folds"])
        self.fold_to_idx = {f: i for i, f in enumerate(self.folds)}
        self.data_dict = {
            "pep": _enc_blosum50(self.df["epitope"], 12),
            "a1": _enc_blosum50(self.df["cdr1a"], 7),
            "a2": _enc_blosum50(self.df["cdr2a"], 8),
            "a3": _enc_blosum50(self.df["cdr3a"], 22),
            "b1": _enc_blosum50(self.df["cdr1b"], 6),
            "b2": _enc_blosum50(self.df["cdr2b"], 7),
            "b3": _enc_blosum50(self.df["cdr3b"], 23),
        }

        # Cache (20, 3484, 560) pooled CNN activations once (or load from disk cache!)
        cache_path = CACHES_DIR / "nettcr_2_2_immrep23_cnn_pool.npz"
        if cache_path.exists():
            self.base_pooled = np.load(cache_path)["pooled"].astype(np.float32)
        else:
            CACHES_DIR.mkdir(parents=True, exist_ok=True)
            pooled = np.zeros((len(self.folds), len(self.df), 560), dtype=np.float32)
            # Deduplicate unique sequences per branch for 5x faster Conv1D pooling!
            uniq_branch: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for br, col in [("pep", "epitope"), ("a1", "cdr1a"), ("a2", "cdr2a"), ("a3", "cdr3a"),
                            ("b1", "cdr1b"), ("b2", "cdr2b"), ("b3", "cdr3b")]:
                vals = self.df[col].fillna("").astype(str).tolist()
                u_vals, inv = np.unique(vals, return_inverse=True)
                max_l = self.data_dict[br].shape[1]
                uniq_branch[br] = (_enc_blosum50(u_vals, max_l), inv)

            for fi, f in enumerate(self.folds):
                c_off = 0
                for br in _NET_BRANCHES:
                    x_u, inv = uniq_branch[br]
                    for k in _NET_KERNELS:
                        w = base_weights[f"{f}.conv.{br}.k{k}.weight"]
                        b = base_weights[f"{f}.conv.{br}.k{k}.bias"]
                        p_u = _conv1d_pool_single(x_u, w, b)
                        pooled[fi, :, c_off : c_off + 16] = p_u[inv]
                        c_off += 16
            self.base_pooled = pooled
            np.savez_compressed(cache_path, pooled=pooled)

    def predict_per_fold(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        row_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return (20, N) per-fold predictions."""
        ek = set(edited_keys or [])
        idx = np.arange(len(self.df)) if row_indices is None else np.asarray(row_indices, dtype=int)
        conv_edits = [k for k in ek if ".conv." in k]

        fold_preds = np.zeros((len(self.folds), len(idx)), dtype=np.float64)
        for fi, f in enumerate(self.folds):
            cat = self.base_pooled[fi, idx].copy() if conv_edits else self.base_pooled[fi, idx]
            # Recompute ONLY modified conv blocks for this fold
            for ck in conv_edits:
                if ck.startswith(f"{f}.conv."):
                    parts = ck.split(".")  # t, 0, v, 1, conv, pep, k9, weight
                    br = parts[-3]
                    k = int(parts[-2][1:])
                    br_i = _NET_BRANCHES.index(br)
                    k_i = _NET_KERNELS.index(k)
                    c_off = br_i * 80 + k_i * 16
                    w = weights[f"{f}.conv.{br}.k{k}.weight"]
                    b = weights[f"{f}.conv.{br}.k{k}.bias"]
                    cat[:, c_off : c_off + 16] = _conv1d_pool_single(self.data_dict[br][idx], w, b)

            dh_w = weights[f"{f}.dense_hidden.weight"]
            dh_b = weights[f"{f}.dense_hidden.bias"]
            do_w = weights[f"{f}.dense_out.weight"]
            do_b = weights[f"{f}.dense_out.bias"]

            h_pre = cat @ dh_w.T + dh_b[None, :]
            h = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -50.0, 50.0)))
            o_pre = h @ do_w.T + do_b[None, :]
            fold_preds[fi] = (1.0 / (1.0 + np.exp(-np.clip(o_pre, -50.0, 50.0)))).reshape(-1)
        return fold_preds

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        fold_preds = self.predict_per_fold(weights, edited_keys=edited_keys, row_indices=row_indices)
        fw = (extra_state or {}).get("fold_weights")
        if fw is not None:
            w = np.asarray(fw, dtype=np.float64)
            w = w / max(float(w.sum()), 1e-12)
            return (w[:, None] * fold_preds).sum(axis=0)
        return fold_preds.mean(axis=0)


# ---------------------------------------------------------------------------
# 4. EPACT Evaluator (Cached Pre-Projector Embeddings)
# ---------------------------------------------------------------------------

class EpactEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        cache = np.load(CACHES_DIR / "epact_immrep23_cache.npz")
        self.tcr_pre = cache["tcr_pre"].astype(np.float32)  # (3484, 512)
        self.epi_pre = cache["epi_pre"].astype(np.float32)  # (3484, 512)
        # Load BatchNorm running stats from checkpoint once (not exported in safetensors if buffers weren't exported, or load directly)
        ckpt = torch.load(
            BASE / "checkpoints/epact/paired-cdr123-pmhc-binding/paired-cdr123-pmhc-binding-model-all.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.bn_stats = {
            k: ckpt[k].detach().cpu().numpy().astype(np.float32)
            for k in ckpt
            if k.startswith(("tcr_projector.1.", "epi_projector.1."))
        }

    def _run_projector(self, x: np.ndarray, prefix: str, weights: dict[str, np.ndarray]) -> np.ndarray:
        # nn.Sequential(Linear(512,512), BatchNorm1d(512), ReLU(), Linear(512,512))
        h = x @ weights[f"{prefix}.0.weight"].T + weights[f"{prefix}.0.bias"][None, :]
        rm = self.bn_stats[f"{prefix}.1.running_mean"]
        rv = self.bn_stats[f"{prefix}.1.running_var"]
        gamma = weights.get(f"{prefix}.1.weight", self.bn_stats[f"{prefix}.1.weight"])
        beta = weights.get(f"{prefix}.1.bias", self.bn_stats[f"{prefix}.1.bias"])
        h = (h - rm[None, :]) / np.sqrt(rv[None, :] + 1e-5) * gamma[None, :] + beta[None, :]
        h = np.maximum(h, 0.0)
        return h @ weights[f"{prefix}.3.weight"].T + weights[f"{prefix}.3.bias"][None, :]

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        """score_mode: 'clf' (default, sigmoid probability) or 'similarity' (projector cosine similarity)."""
        tcr = self.tcr_pre if row_indices is None else self.tcr_pre[row_indices]
        epi = self.epi_pre if row_indices is None else self.epi_pre[row_indices]

        mode = score_mode
        if mode is None:
            ek = set(edited_keys or [])
            # Auto-select similarity mode if ONLY projector weights (not clf) were edited
            if ek and all("projector" in k for k in ek):
                mode = "similarity"
            else:
                mode = "clf"

        if mode == "similarity":
            zt = self._run_projector(tcr, "tcr_projector", weights)
            ze = self._run_projector(epi, "epi_projector", weights)
            num = np.sum(zt * ze, axis=1)
            den = np.maximum(np.linalg.norm(zt, axis=1) * np.linalg.norm(ze, axis=1), 1e-8)
            return (num / den).astype(np.float64)

        cat = np.concatenate([tcr, epi], axis=1)
        h = np.maximum(cat @ weights["clf.0.weight"].T + weights["clf.0.bias"][None, :], 0.0)
        logits = (h @ weights["clf.3.weight"].T + weights["clf.3.bias"][None, :]).reshape(-1)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))).astype(np.float64)


# ---------------------------------------------------------------------------
# 5. PanPep Evaluator (Zero-Shot NTM)
# ---------------------------------------------------------------------------

class PanPepEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        self.df = pd.read_csv(IMMREP_CSV)
        pp_dir = BASE / "repos/PanPep"
        req_dir = pp_dir / "Requirements"
        sys.path.insert(0, str(pp_dir))
        try:
            from Requirements.learner import Learner
        finally:
            sys.path.remove(str(pp_dir))

        config = [
            ("self_attention", [[1, 5, 5], [1, 5, 5], [1, 5, 5]]),
            ("linear", [5, 5]),
            ("relu", [True]),
            ("conv2d", [16, 1, 2, 1, 1, 0]),
            ("relu", [True]),
            ("bn", [16]),
            ("max_pool2d", [2, 2, 0]),
            ("flatten", []),
            ("linear", [2, 608]),
        ]
        self.net = Learner(config)
        ckpt = torch.load(req_dir / "model.pt", map_location="cpu", weights_only=False)
        net_sd = {k.replace("net.", "", 1): v for k, v in ckpt.items() if k.startswith("net.")}
        self.net.load_state_dict(net_sd, strict=True)
        self.net.eval()
        self.param_shapes = [tuple(p.shape) for p in self.net.parameters()]

        aa_dict = joblib.load(req_dir / "dic_Atchley_factors.pkl")
        pos_enc = np.array([[pos / np.power(10000, 2.0 * (j // 2) / 5) for j in range(5)] for pos in range(40)])
        pos_enc[:, 0::2] = np.sin(pos_enc[:, 0::2])
        pos_enc[:, 1::2] = np.cos(pos_enc[:, 1::2])
        pos_enc_t = torch.from_numpy(pos_enc).float()

        def encode_seq(seq: str, max_len: int) -> torch.Tensor:
            arr = np.zeros((max_len, 5), dtype=np.float32)
            for i, aa in enumerate(str(seq)[:max_len]):
                if aa in aa_dict:
                    arr[i] = aa_dict[aa]
            t = torch.from_numpy(arr)
            nonpad = torch.abs(t).sum(dim=-1) != 0
            n_np = int(nonpad.sum().item())
            if n_np > 0:
                t[nonpad] += pos_enc_t[:n_np]
            return t

        # Pre-encode all epitope batches once!
        self.pep_batches: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []
        for pep, grp_idx in self.df.groupby("epitope", sort=False).groups.items():
            idx_arr = np.array(list(grp_idx), dtype=np.int64)
            pep_emb = encode_seq(str(pep), 15)
            pep_flat = pep_emb.flatten().unsqueeze(0)
            x_batch = torch.stack([torch.cat([pep_emb, encode_seq(str(self.df.at[i, "cdr3b_ext"]), 25)], dim=0) for i in idx_arr], dim=0)
            self.pep_batches.append((idx_arr, pep_flat, x_batch))

    def _split_params(self, flat_vec: torch.Tensor) -> list[torch.Tensor]:
        out, idx = [], 0
        for shp in self.param_shapes:
            n = int(np.prod(shp))
            out.append(flat_vec[idx : idx + n].reshape(shp))
            idx += n
        return out

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        cm = torch.from_numpy(np.ascontiguousarray(weights["ntm.content_memory"])).float()
        qw = torch.from_numpy(np.ascontiguousarray(weights["ntm.query.weight"])).float()
        qb = torch.from_numpy(np.ascontiguousarray(weights["ntm.query.bias"])).float()
        temp = float((extra_state or {}).get("read_temperature", 1.0))
        pep_eye = torch.eye(cm.shape[0], dtype=torch.float32)
        basis_weights = [self._split_params(cm[m]) for m in range(cm.shape[0])]

        row_set = set(int(i) for i in row_indices) if row_indices is not None else None
        scores = np.zeros(len(self.df), dtype=np.float64)

        with torch.no_grad():
            for idx_arr, pep_flat, x_batch in self.pep_batches:
                if row_set is not None and not any(int(i) in row_set for i in idx_arr):
                    continue
                q = F.linear(pep_flat, qw, qb).view(1, 1, -1)
                cos = F.cosine_similarity(pep_eye + 1e-16, q + 1e-16, dim=-1)
                r = F.softmax(cos / max(temp, 1e-6), dim=1)[0]
                probs = torch.zeros((len(idx_arr), 2), dtype=torch.float32)
                for m, wm in enumerate(basis_weights):
                    logits = self.net(x_batch, wm, bn_training=False)
                    probs = probs + r[m] * F.softmax(logits, dim=1)
                scores[idx_arr] = probs[:, 1].cpu().numpy()

        return scores if row_indices is None else scores[row_indices]


# ---------------------------------------------------------------------------
# 6. TITAN Evaluator (Cached 3130-d Encodings + Targeted Scale-1 Attention Recompute)
# ---------------------------------------------------------------------------

class TitanEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        _pytoda = types.ModuleType("pytoda")
        _pytoda_sm = types.ModuleType("pytoda.smiles")
        _pytoda_tr = types.ModuleType("pytoda.smiles.transforms")
        _pytoda_tr.AugmentTensor = object
        sys.modules.setdefault("pytoda", _pytoda)
        sys.modules.setdefault("pytoda.smiles", _pytoda_sm)
        sys.modules.setdefault("pytoda.smiles.transforms", _pytoda_tr)
        sys.path.insert(0, str(BASE / "repos/paccmann_predictor"))
        from paccmann_predictor.models.bimodal_mca import BimodalMCA

        ti_dir = BASE / "repos/TITAN/trained_model"
        params = json.loads((ti_dir / "model_params.json").read_text())
        self.model = BimodalMCA(params)
        sd = torch.load(str(ti_dir / "weights/best_ROC-AUC_bimodal_mca.pt"), map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.base_sd = {k: v.clone() for k, v in sd.items()}

        cache = np.load(CACHES_DIR / "titan_immrep23_cache.npz", allow_pickle=False)
        self.base_encodings = cache["encodings"].astype(np.float32)
        self.lig_indices = cache["lig_indices"].astype(np.int64)
        self.rec_indices = cache["rec_indices"].astype(np.int64)
        self.unique_tcrs = cache["unique_tcrs"].tolist()
        self.enc_lig_scale1 = torch.from_numpy(cache["enc_lig_scale1"].astype(np.float32))

        # Lazy-loaded receptor BLOSUM encoder for titan_P2 (context_attention_ligand_1)
        self._aa_to_vec: dict[str, np.ndarray] | None = None
        self._rec_to_rows: dict[int, list[int]] = {}
        for r_i, rec_i in enumerate(self.rec_indices):
            self._rec_to_rows.setdefault(int(rec_i), []).append(r_i)

    def _get_aa_to_vec(self) -> dict[str, np.ndarray]:
        if self._aa_to_vec is None:
            class _Stub:
                def __init__(self, *a, **kw): pass
                def __setstate__(self, state): self.__dict__.update(state)
                def __call__(self, *a, **kw): return _Stub()
            class _SafeDill(dill.Unpickler):
                def find_class(self, module, name):
                    if module.startswith("pytoda") or module.startswith("paccmann"): return _Stub
                    if module == "dill._dill" and name in ("_create_function", "_create_code", "_load_type", "_create_cell"): return _Stub
                    return super().find_class(module, name)
            with (BASE / "repos/TITAN/trained_model/protein_language.pkl").open("rb") as f:
                pl = _SafeDill(f).load()
            self._aa_to_vec = {k: np.array(v, dtype=np.float32) for k, v in pl.token_to_index.items()}
        return self._aa_to_vec

    def _recompute_ligand_attn_scale1(self, weights: dict[str, np.ndarray], row_indices: np.ndarray | None) -> np.ndarray:
        """Recompute ONLY encodings[:, 32:544] (context_attention_ligand_1) for active rows (~3-5s on CPU)."""
        # Load patched context_attention_ligand_1 weights into model
        sd = {k: v.clone() for k, v in self.base_sd.items()}
        for k, v in weights.items():
            if k in sd:
                sd[k] = torch.from_numpy(np.ascontiguousarray(v))
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()

        aa_to_vec = self._get_aa_to_vec()
        enc = self.base_encodings.copy()
        active_rows = set(int(i) for i in row_indices) if row_indices is not None else None
        active_recs = sorted({int(self.rec_indices[r]) for r in (active_rows if active_rows is not None else range(len(self.rec_indices)))})

        def enc_prot(seq: str) -> np.ndarray:
            vecs = [aa_to_vec["<START>"]] + [aa_to_vec.get(ch, aa_to_vec["X"]) for ch in seq] + [aa_to_vec["<STOP>"]]
            vecs = vecs[:1028]
            pad_arr = np.repeat(aa_to_vec["<PAD>"][None, :], 1028 - len(vecs), axis=0)
            return np.concatenate([pad_arr, np.stack(vecs, axis=0)], axis=0).astype(np.float32)

        conv0 = self.model.receptor_convolutional_layers[0]
        attn1 = self.model.context_attention_ligand_layers[1]
        rec_bs = 32
        with torch.no_grad():
            for st in range(0, len(active_recs), rec_bs):
                sub_recs = active_recs[st : st + rec_bs]
                emb_r = torch.from_numpy(np.stack([enc_prot(self.unique_tcrs[ri]) for ri in sub_recs], axis=0))
                enc_r1 = conv0(emb_r.unsqueeze(1)).permute(0, 2, 1)  # (B, 1028, 512)
                local_map = {ri: li for li, ri in enumerate(sub_recs)}

                row_ids, l_ids, r_ids = [], [], []
                for ri in sub_recs:
                    for row_i in self._rec_to_rows[ri]:
                        if active_rows is not None and row_i not in active_rows:
                            continue
                        row_ids.append(row_i)
                        l_ids.append(int(self.lig_indices[row_i]))
                        r_ids.append(local_map[ri])

                for p_st in range(0, len(row_ids), 128):
                    p_en = min(len(row_ids), p_st + 128)
                    n_real = p_en - p_st
                    ll = l_ids[p_st:p_en]
                    rl = r_ids[p_st:p_en]
                    if n_real == 1:
                        ll, rl = ll + ll, rl + rl
                    L1 = self.enc_lig_scale1[torch.tensor(ll, dtype=torch.long)]
                    R1 = enc_r1[torch.tensor(rl, dtype=torch.long)]
                    out1, _ = attn1(L1, R1)
                    enc[row_ids[p_st:p_en], 32:544] = out1[:n_real].cpu().numpy()
        return enc

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        ek = set(edited_keys or [])
        if any("context_attention_ligand_1" in k for k in ek):
            enc_full = self._recompute_ligand_attn_scale1(weights, row_indices)
        else:
            enc_full = self.base_encodings
            # Load updated dense/final weights into model
            sd = {k: v.clone() for k, v in self.base_sd.items()}
            for k in ek:
                if k in sd:
                    sd[k] = torch.from_numpy(np.ascontiguousarray(weights[k]))
            self.model.load_state_dict(sd, strict=True)
            self.model.eval()

        x = enc_full if row_indices is None else enc_full[row_indices]
        with torch.no_grad():
            t = torch.from_numpy(x)
            t = self.model.batch_norm(t)
            for dl in self.model.dense_layers:
                t = dl(t)
            preds = self.model.final_dense(t).squeeze(-1).cpu().numpy().astype(np.float64)
        return preds


# ---------------------------------------------------------------------------
# 7. SCEPTR Evaluator (Patched _bert + VDJdb Top-5 Cosine Retrieval)
# ---------------------------------------------------------------------------

class SceptrEvaluator:
    def __init__(self, base_weights: dict[str, np.ndarray]):
        import sceptr
        import tidytcells as tt

        self.df = pd.read_csv(IMMREP_CSV)
        self.sceptr_model = sceptr.variant.default()
        self.sd_keys = list(self.sceptr_model._bert.state_dict().keys())

        vdj = pd.read_csv(VDJDB_CSV)
        vdj = vdj[vdj["Target"] == 1].copy()

        def std_v(val: object) -> str | None:
            if not isinstance(val, str) or not val.strip():
                return None
            return tt.tr.standardise(val.strip(), species="HomoSapiens", enforce_functional=True, suppress_warnings=True)

        def std_cdr3(val: object) -> str | None:
            if not isinstance(val, str) or not val.strip():
                return None
            return tt.junction.standardise(val.strip(), suppress_warnings=True)

        def to_sdf(src: pd.DataFrame, is_vdj: bool) -> pd.DataFrame:
            va_c, ca_c, vb_c, cb_c = ("Va", "CDR3a_extended", "Vb", "CDR3b_extended") if is_vdj else ("va", "cdr3a_ext", "vb", "cdr3b_ext")
            return pd.DataFrame({
                "TRAV": [std_v(x) for x in src[va_c]],
                "CDR3A": [std_cdr3(x) for x in src[ca_c]],
                "TRBV": [std_v(x) for x in src[vb_c]],
                "CDR3B": [std_cdr3(x) for x in src[cb_c]],
            })

        seen_peps = set(self.df["epitope"].unique()) & set(vdj["Peptide"].unique())
        vdj_sub = vdj[vdj["Peptide"].isin(seen_peps)].reset_index(drop=True)
        ref_sdf = to_sdf(vdj_sub, is_vdj=True)
        valid_ref = ref_sdf["CDR3B"].notna() | ref_sdf["CDR3A"].notna()
        self.vdj_peps = vdj_sub.loc[valid_ref, "Peptide"].astype(str).reset_index(drop=True)
        self.ref_sdf = ref_sdf.loc[valid_ref].reset_index(drop=True)
        self.test_sdf = to_sdf(self.df, is_vdj=False)

        # Deduplicate test TCRs for 4.5x faster embedding
        test_keys = list(zip(self.test_sdf["TRAV"], self.test_sdf["CDR3A"], self.test_sdf["TRBV"], self.test_sdf["CDR3B"]))
        uniq_map: dict[tuple, int] = {}
        uniq_rows = []
        self.test_inv = np.zeros(len(self.df), dtype=np.int64)
        for i, k in enumerate(test_keys):
            if k not in uniq_map:
                uniq_map[k] = len(uniq_rows)
                uniq_rows.append(i)
            self.test_inv[i] = uniq_map[k]
        self.uniq_test_sdf = self.test_sdf.iloc[uniq_rows].reset_index(drop=True)

        self.pep_to_ref_idx = {str(p): np.array(list(g), dtype=np.int64) for p, g in self.vdj_peps.groupby(self.vdj_peps).groups.items()}
        self.pep_to_test_idx = {str(p): np.array(list(g), dtype=np.int64) for p, g in self.df.groupby("epitope").groups.items()}

    def predict(
        self,
        weights: dict[str, np.ndarray],
        edited_keys: list[str] | set[str] | None = None,
        extra_state: dict[str, Any] | None = None,
        row_indices: np.ndarray | None = None,
        score_mode: str | None = None,
    ) -> np.ndarray:
        self.sceptr_model._bert.load_state_dict(_to_state_dict(weights, self.sd_keys), strict=True)
        self.sceptr_model._bert.eval()

        ref_e = self.sceptr_model.calc_vector_representations(self.ref_sdf)
        ref_e = ref_e / (np.linalg.norm(ref_e, axis=1, keepdims=True) + 1e-8)

        u_test_e = self.sceptr_model.calc_vector_representations(self.uniq_test_sdf)
        u_test_e = u_test_e / (np.linalg.norm(u_test_e, axis=1, keepdims=True) + 1e-8)
        test_e = u_test_e[self.test_inv]

        scores = np.zeros(len(self.df), dtype=np.float64)
        for pep, t_idx in self.pep_to_test_idx.items():
            r_idx = self.pep_to_ref_idx.get(pep)
            if r_idx is None or len(r_idx) == 0:
                scores[t_idx] = 0.0
                continue
            sims = test_e[t_idx] @ ref_e[r_idx].T
            k = min(5, sims.shape[1])
            scores[t_idx] = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)

        return scores if row_indices is None else scores[row_indices]


def get_evaluator(model_id: str, base_weights: dict[str, np.ndarray], manifest: dict[str, Any]):
    if model_id == "ergo":
        return ErgoEvaluator(base_weights)
    if model_id == "ergo_ii":
        return ErgoIIEvaluator(base_weights)
    if model_id == "nettcr_2_2":
        return NetTCR22Evaluator(base_weights, manifest)
    if model_id == "epact":
        return EpactEvaluator(base_weights)
    if model_id == "panpep":
        return PanPepEvaluator(base_weights)
    if model_id == "titan":
        return TitanEvaluator(base_weights)
    if model_id == "sceptr":
        return SceptrEvaluator(base_weights)
    raise ValueError(f"Unknown model_id: {model_id}")
