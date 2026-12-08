"""Run locked Baseline Pretrained inference for PyTorch models on IMMREP23.

Models supported in Phase 0:
  - ergo      : repos/ERGO/models/lstm_vdjdb1.pt (DoubleLSTMClassifier, CDR3b + Peptide)
  - ergo_ae   : repos/ERGO/models/ae_vdjdb1.pt (AutoencoderLSTMClassifier, CDR3b + Peptide)
  - ergo_ii   : repos/ERGO-II/Models/version_1veajht/checkpoints/_ckpt_epoch_10.ckpt (VDJdb full multi-feature)
  - sceptr    : pip-installed SCEPTR (~153k-param TCR-only Transformer) + VDJdb nearest-centroid cosine scoring

All predictions are saved under baseline_scores/ and metrics logged to baseline_scores/summary.json.
"""

from __future__ import annotations

import os
import pickle
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from eval_metrics import evaluate_grouped_pauc01, save_baseline_predictions, update_baseline_summary

IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
VDJDB_CSV = BASE / "data/immrep23/repo/data/VDJdb_paired_chain.csv"


def run_ergo_lstm(df: pd.DataFrame) -> np.ndarray:
    """Run published ERGO DoubleLSTMClassifier (lstm_vdjdb1.pt) on CPU."""
    ergo_dir = str(BASE / "repos/ERGO")
    sys.path.insert(0, ergo_dir)
    try:
        from ERGO_models import DoubleLSTMClassifier
    finally:
        sys.path.remove(ergo_dir)

    ckpt_path = BASE / "repos/ERGO/models/lstm_vdjdb1.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    params = ckpt["params"]
    model = DoubleLSTMClassifier(
        embedding_dim=params["emb_dim"],
        lstm_dim=params["lstm_dim"],
        dropout=params["dropout"],
        device=torch.device("cpu"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    aa_list = list("ARNDCEQGHILKMFPSTWYV")
    aa_to_ix = {a: i for i, a in enumerate(["PAD"] + aa_list)}

    def encode_seqs(seqs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [[aa_to_ix.get(ch, 0) for ch in s] for s in seqs]
        lens = [max(1, len(e)) for e in encoded]
        max_l = max(lens)
        arr = np.zeros((len(encoded), max_l), dtype=np.int64)
        for i, e in enumerate(encoded):
            if e:
                arr[i, : len(e)] = e
        return torch.from_numpy(arr), torch.tensor(lens, dtype=torch.int64)

    tcrs = df["cdr3b_ext"].astype(str).tolist()
    peps = df["epitope"].astype(str).tolist()
    scores = []
    batch_size = 256
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            t_pad, t_len = encode_seqs(tcrs[start : start + batch_size])
            p_pad, p_len = encode_seqs(peps[start : start + batch_size])
            out = model(t_pad, t_len, p_pad, p_len).squeeze(-1).cpu().numpy()
            scores.append(np.atleast_1d(out))
    return np.concatenate(scores).astype(np.float32)


class _AEWrapper(nn.Module):
    """Exact replica of ERGO-II's AE_Encoder without hardcoded pre-load path."""

    def __init__(self, padding_ae_cls, encoding_dim: int, input_dim: int = 21, max_len: int = 28):
        super().__init__()
        self.encoding_dim = encoding_dim
        self.input_dim = input_dim
        self.max_len = max_len
        self.autoencoder = padding_ae_cls(max_len, input_dim, encoding_dim)

    def forward(self, padded_tcrs: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.encoder(padded_tcrs.view(-1, self.max_len * self.input_dim))


class _PurePyTorchERGO2(nn.Module):
    """Exact pure-PyTorch replica of ERGO-II's ERGOLightning module (no legacy PL 0.7 imports)."""

    def __init__(self, hparams: Namespace, v_vocab: int, j_vocab: int, mhc_vocab: int, models_mod):
        super().__init__()
        self.tcr_encoding_model = hparams.tcr_encoding_model
        self.use_alpha = hparams.use_alpha
        self.use_vj = hparams.use_vj
        self.use_mhc = hparams.use_mhc
        self.use_t_type = hparams.use_t_type
        self.cat_encoding = hparams.cat_encoding
        self.aa_embedding_dim = hparams.aa_embedding_dim
        self.cat_embedding_dim = hparams.cat_embedding_dim
        self.lstm_dim = hparams.lstm_dim
        self.encoding_dim = hparams.encoding_dim
        self.dropout_rate = hparams.dropout

        if self.tcr_encoding_model == "AE":
            if self.use_alpha:
                self.tcra_encoder = _AEWrapper(
                    models_mod.PaddingAutoencoder, encoding_dim=self.encoding_dim, max_len=34
                )
            self.tcrb_encoder = _AEWrapper(
                models_mod.PaddingAutoencoder, encoding_dim=self.encoding_dim, max_len=28
            )
        else:
            if self.use_alpha:
                self.tcra_encoder = models_mod.LSTM_Encoder(
                    self.aa_embedding_dim, self.lstm_dim, self.dropout_rate
                )
            self.tcrb_encoder = models_mod.LSTM_Encoder(
                self.aa_embedding_dim, self.lstm_dim, self.dropout_rate
            )
            self.encoding_dim = self.lstm_dim

        self.pep_encoder = models_mod.LSTM_Encoder(self.aa_embedding_dim, self.lstm_dim, self.dropout_rate)
        if self.cat_encoding == "embedding":
            if self.use_vj:
                self.v_embedding = nn.Embedding(v_vocab, self.cat_embedding_dim, padding_idx=0)
                self.j_embedding = nn.Embedding(j_vocab, self.cat_embedding_dim, padding_idx=0)
            if self.use_mhc:
                self.mhc_embedding = nn.Embedding(mhc_vocab, self.cat_embedding_dim, padding_idx=0)

        mlp_input_size = self.lstm_dim + self.encoding_dim
        if self.use_vj:
            mlp_input_size += 2 * self.cat_embedding_dim
        if self.use_mhc:
            mlp_input_size += self.cat_embedding_dim
        if self.use_t_type:
            mlp_input_size += 1

        self.hidden_layer1 = nn.Linear(mlp_input_size, int(np.sqrt(mlp_input_size)))
        self.relu = nn.LeakyReLU()
        self.output_layer1 = nn.Linear(int(np.sqrt(mlp_input_size)), 1)
        self.dropout = nn.Dropout(p=self.dropout_rate)

        if self.use_alpha:
            mlp_input_size2 = mlp_input_size + self.encoding_dim + (2 * self.cat_embedding_dim if self.use_vj else 0)
            self.hidden_layer2 = nn.Linear(mlp_input_size2, int(np.sqrt(mlp_input_size2)))
            self.output_layer2 = nn.Linear(int(np.sqrt(mlp_input_size2)), 1)

    def forward(self, tcr_batch, pep_batch, cat_batch, t_type_batch):
        pep_encoding = self.pep_encoder(*pep_batch)
        tcra, tcrb = tcr_batch
        tcrb_encoding = self.tcrb_encoder(*tcrb)
        va, vb, ja, jb, mhc = cat_batch
        t_type = t_type_batch.view(len(t_type_batch), 1)
        mlp_input = [tcrb_encoding, pep_encoding]
        if self.use_vj:
            va = self.v_embedding(va)
            vb = self.v_embedding(vb)
            ja = self.j_embedding(ja)
            jb = self.j_embedding(jb)
            mlp_input += [vb, jb]
        if self.use_mhc:
            mhc = self.mhc_embedding(mhc)
            mlp_input += [mhc]
        if self.use_t_type:
            mlp_input += [t_type]
        if tcra is not None:
            tcra_encoding = self.tcra_encoder(*tcra)
            mlp_input += [tcra_encoding]
            if self.use_vj:
                mlp_input += [va, ja]
            concat = torch.cat(mlp_input, 1)
            hidden = self.dropout(self.relu(self.hidden_layer2(concat)))
            out = self.output_layer2(hidden)
        else:
            concat = torch.cat(mlp_input, 1)
            hidden = self.dropout(self.relu(self.hidden_layer1(concat)))
            out = self.output_layer1(hidden)
        return torch.sigmoid(out)


def run_ergo_ii(df: pd.DataFrame) -> np.ndarray:
    """Run published ERGO-II VDJdb checkpoint on CPU with exact state_dict parity."""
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

        model = _PurePyTorchERGO2(
            hparams,
            v_vocab=len(vatox) + len(vbtox),
            j_vocab=len(jatox) + len(jbtox),
            mhc_vocab=len(mhctox),
            models_mod=Models,
        )
        ckpt_path = ergo2_dir / "Models/version_1veajht/checkpoints/_ckpt_epoch_10.ckpt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        aa_set = set("ARNDCEQGHILKMFPSTWYV")
        samples = []
        for row in df.itertuples(index=False):
            tcra = row.cdr3a_ext if (isinstance(row.cdr3a_ext, str) and len(row.cdr3a_ext) > 0 and set(row.cdr3a_ext) <= aa_set and len(row.cdr3a_ext) <= 32) else "UNK"
            tcrb = row.cdr3b_ext if (isinstance(row.cdr3b_ext, str) and len(row.cdr3b_ext) > 0 and set(row.cdr3b_ext) <= aa_set and len(row.cdr3b_ext) <= 26) else row.cdr3b_ext[:26]
            hla_norm = row.hla if str(row.hla).startswith("HLA-") else f"HLA-{row.hla}"
            samples.append(
                {
                    "tcra": tcra,
                    "tcrb": tcrb,
                    "va": row.va,
                    "ja": row.ja,
                    "vb": row.vb,
                    "jb": row.jb,
                    "t_cell_type": "MHCI",
                    "peptide": row.epitope,
                    "mhc": hla_norm,
                    "sign": 0,
                }
            )

        ds = Loader.SignedPairsDataset(samples, train_dicts)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=256,
            shuffle=False,
            collate_fn=lambda b: ds.collate(b, tcr_encoding=hparams.tcr_encoding_model, cat_encoding=hparams.cat_encoding),
        )

        preds = []
        with torch.no_grad():
            for batch in loader:
                tcra, tcrb, pep, va, vb, ja, jb, mhc, t_type, sign, _ = batch
                len_a = torch.sum(tcra, dim=[1, 2]) - 1
                len_p = torch.sum((pep > 0).int(), dim=1)
                missing = (len_a == 0).nonzero(as_tuple=True)
                full = len_a.nonzero(as_tuple=True)
                y_hat = torch.zeros(len(sign), dtype=torch.float32)
                if len(missing[0]):
                    y_hat[missing] = model(
                        (None, (tcrb[missing],)),
                        (pep[missing], len_p[missing]),
                        (va[missing], vb[missing], ja[missing], jb[missing], mhc[missing]),
                        t_type[missing],
                    ).squeeze(-1)
                if len(full[0]):
                    y_hat[full] = model(
                        ((tcra[full],), (tcrb[full],)),
                        (pep[full], len_p[full]),
                        (va[full], vb[full], ja[full], jb[full], mhc[full]),
                        t_type[full],
                    ).squeeze(-1)
                preds.append(y_hat.cpu().numpy())
        return np.concatenate(preds).astype(np.float32)
    finally:
        os.chdir(old_cwd)
        if str(ergo2_dir) in sys.path:
            sys.path.remove(str(ergo2_dir))


def run_sceptr_centroid(df: pd.DataFrame) -> np.ndarray:
    """Run SCEPTR TCR-only embedding + VDJdb nearest-centroid / top-k cosine retrieval baseline.

    Note: Unseen epitopes have no VDJdb reference TCRs, so they receive a neutral 0.0 score
    (highlighting SCEPTR's structural zero-shot ceiling).
    """
    import sceptr
    import tidytcells as tt

    vdj = pd.read_csv(VDJDB_CSV)
    vdj = vdj[vdj["Target"] == 1].copy()

    def std_v(val: object) -> str | None:
        if not isinstance(val, str) or not val.strip():
            return None
        res = tt.tr.standardise(val.strip(), species="HomoSapiens", enforce_functional=True, suppress_warnings=True)
        return res

    def std_cdr3(val: object) -> str | None:
        if not isinstance(val, str) or not val.strip():
            return None
        return tt.junction.standardise(val.strip(), suppress_warnings=True)

    def to_sceptr_df(src: pd.DataFrame, is_vdj: bool = False) -> pd.DataFrame:
        va_col, ca_col, vb_col, cb_col = ("Va", "CDR3a_extended", "Vb", "CDR3b_extended") if is_vdj else ("va", "cdr3a_ext", "vb", "cdr3b_ext")
        return pd.DataFrame(
            {
                "TRAV": [std_v(x) for x in src[va_col]],
                "CDR3A": [std_cdr3(x) for x in src[ca_col]],
                "TRBV": [std_v(x) for x in src[vb_col]],
                "CDR3B": [std_cdr3(x) for x in src[cb_col]],
            }
        )

    # Embed unique test TCRs and VDJdb reference TCRs for seen epitopes
    seen_peps = set(df["epitope"].unique()) & set(vdj["Peptide"].unique())
    vdj_sub = vdj[vdj["Peptide"].isin(seen_peps)].reset_index(drop=True)

    ref_sceptr_df = to_sceptr_df(vdj_sub, is_vdj=True)
    valid_ref = ref_sceptr_df["CDR3B"].notna() | ref_sceptr_df["CDR3A"].notna()
    vdj_sub = vdj_sub[valid_ref].reset_index(drop=True)
    ref_sceptr_df = ref_sceptr_df[valid_ref].reset_index(drop=True)

    ref_embs = sceptr.calc_vector_representations(ref_sceptr_df)
    ref_embs = ref_embs / (np.linalg.norm(ref_embs, axis=1, keepdims=True) + 1e-8)

    test_embs = sceptr.calc_vector_representations(to_sceptr_df(df, is_vdj=False))
    test_embs = test_embs / (np.linalg.norm(test_embs, axis=1, keepdims=True) + 1e-8)

    pep_to_refs: dict[str, np.ndarray] = {}
    for pep, grp_idx in vdj_sub.groupby("Peptide").groups.items():
        pep_to_refs[str(pep)] = ref_embs[list(grp_idx)]

    scores = np.zeros(len(df), dtype=np.float32)
    for pep, grp_idx in df.groupby("epitope").groups.items():
        refs = pep_to_refs.get(str(pep))
        if refs is None or len(refs) == 0:
            scores[list(grp_idx)] = 0.0
            continue
        q = test_embs[list(grp_idx)]
        sims = q @ refs.T  # cosine similarity to known binders
        k = min(5, sims.shape[1])
        topk = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
        scores[list(grp_idx)] = topk.astype(np.float32)
    return scores


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["ergo", "ergo_ii", "sceptr"], choices=["ergo", "ergo_ii", "sceptr"])
    args = parser.parse_args()

    df = pd.read_csv(IMMREP_CSV)
    runner_map = {
        "ergo": run_ergo_lstm,
        "ergo_ii": run_ergo_ii,
        "sceptr": run_sceptr_centroid,
    }
    for model_id in args.models:
        fn = runner_map[model_id]
        print(f"Running baseline inference: {model_id} on IMMREP23 ({len(df)} pairs)...")
        scores = fn(df)
        out_df = df[["id", "epitope", "group", "label"]].copy()
        out_df["score"] = scores
        pred_path = save_baseline_predictions(model_id, "immrep23", out_df, BASE / "baseline_scores")
        metrics = evaluate_grouped_pauc01(out_df)
        update_baseline_summary(model_id, "immrep23", metrics, BASE / "baseline_scores/summary.json")
        seen = metrics["groups"]["Seen"]["macro_pauc01"]
        unseen = metrics["groups"]["Unseen"]["macro_pauc01"]
        print(f"  [{model_id}] Seen Macro pAUC_0.1 = {seen:.4f} | Unseen Macro pAUC_0.1 = {unseen:.4f} | saved -> {pred_path.name}")


if __name__ == "__main__":
    main()
