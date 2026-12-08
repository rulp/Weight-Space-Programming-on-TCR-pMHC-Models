"""Phase 0 Step 0.3 (Idea B): Locked IMMREP23 baseline runner & activation cache for TITAN.

Loads the official pretrained checkpoint:
  repos/TITAN/trained_model/weights/best_ROC-AUC_bimodal_mca.pt
using exact upstream paccmann_predictor BimodalMCA (v0.0.4) with strict=True,
RDKit canonical peptide SMILES (15/15 exact match to repos/TITAN/datasets/epitopes.smi),
left-padding (matching pytoda default), and IMGT full TCR-beta reconstruction using
repos/TITAN/paccmann_tcr/utils/TCR_gene_segment_data/{V,J}_segment_sequences.fasta.

Caches:
  - data/immrep23/epitope_smiles.json
  - baseline_scores/titan_immrep23_preds.parquet
  - baseline_scores/caches/titan_immrep23_cache.npz  (post-attention 3130-d encodings + indices)
"""

from __future__ import annotations

import json
import re
import sys
import time
import types
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import torch
from rdkit import Chem

BASE = Path(__file__).resolve().parent.parent

# Lightweight mock for pytoda (only referenced inside BimodalMCA.confidence / _associate_language)
_pytoda = types.ModuleType("pytoda")
_pytoda_sm = types.ModuleType("pytoda.smiles")
_pytoda_tr = types.ModuleType("pytoda.smiles.transforms")
_pytoda_tr.AugmentTensor = object
sys.modules["pytoda"] = _pytoda
sys.modules["pytoda.smiles"] = _pytoda_sm
sys.modules["pytoda.smiles.transforms"] = _pytoda_tr

sys.path.insert(0, str(BASE / "repos/paccmann_predictor"))
sys.path.insert(0, str(BASE / "src"))

from eval_metrics import evaluate_grouped_pauc01
from paccmann_predictor.models.bimodal_mca import BimodalMCA

SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


class _Stub:
    def __init__(self, *a, **kw):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __call__(self, *a, **kw):
        return _Stub()


class _SafeDill(dill.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pytoda") or module.startswith("paccmann"):
            return _Stub
        if module == "dill._dill" and name in ("_create_function", "_create_code", "_load_type", "_create_cell"):
            return _Stub
        return super().find_class(module, name)


def parse_fasta(path: Path) -> dict[str, str]:
    recs: dict[str, str] = {}
    cur_id, cur_seq = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur_id is not None:
                recs[cur_id] = "".join(cur_seq)
            cur_id = line[1:].strip()
            cur_seq = []
        else:
            cur_seq.append(line.strip())
    if cur_id is not None:
        recs[cur_id] = "".join(cur_seq)
    return recs


def find_seg(name: str, fa_dict: dict[str, str]) -> str:
    for k, seq in fa_dict.items():
        if f"|{name}|" in k:
            return seq
    for k, seq in fa_dict.items():
        if name in k:
            return seq
    base = str(name).split("*")[0]
    for k, seq in fa_dict.items():
        if f"|{base}*" in k:
            return seq
    return ""


def reconstruct_full_tcrb(vb: str, jb: str, cdr3b_ext: str, v_fa: dict[str, str], j_fa: dict[str, str]) -> str:
    """Stitch IMGT V-region + CDR3b (with conserved C..F/W) + J-region tail matching TITAN tcr_full.csv."""
    vseq = find_seg(vb, v_fa)
    jseq = find_seg(jb, j_fa)
    cdr3 = str(cdr3b_ext).strip()

    # Trim V-region immediately before conserved C104 (last 'C' in V-REGION)
    if vseq:
        c_pos = vseq.rfind("C")
        v_prefix = vseq[:c_pos] if c_pos > 10 else vseq[:-4]
    else:
        v_prefix = ""

    # Append J-region tail strictly after conserved FGxGT / WGxGT motif anchor F/W
    j_suffix = ""
    if jseq:
        m = re.search(r"[FW]G.G", jseq)
        if m:
            j_suffix = jseq[m.start() + 1 :]
        elif len(jseq) > 5:
            j_suffix = jseq[5:]

    return f"{v_prefix}{cdr3}{j_suffix}"


def encode_smiles(smi: str, vocab: dict[str, int], max_len: int = 500) -> np.ndarray:
    toks = [vocab["<START>"]] + [vocab.get(t, vocab["<UNK>"]) for t in SMILES_REGEX.findall(smi)] + [vocab["<STOP>"]]
    toks = toks[:max_len]
    pad = [vocab["<PAD>"]] * (max_len - len(toks))
    return np.array(pad + toks, dtype=np.int64)


def encode_protein(seq: str, aa_to_vec: dict[str, np.ndarray], max_len: int = 1028) -> np.ndarray:
    vecs = [aa_to_vec["<START>"]] + [aa_to_vec.get(ch, aa_to_vec["X"]) for ch in seq] + [aa_to_vec["<STOP>"]]
    vecs = vecs[:max_len]
    n_pad = max_len - len(vecs)
    pad_arr = np.repeat(aa_to_vec["<PAD>"][None, :], n_pad, axis=0)
    return np.concatenate([pad_arr, np.stack(vecs, axis=0)], axis=0).astype(np.float32)


def main() -> None:
    t0 = time.time()
    ti_dir = BASE / "repos/TITAN/trained_model"
    params = json.loads((ti_dir / "model_params.json").read_text())
    model = BimodalMCA(params)
    sd = torch.load(str(ti_dir / "weights/best_ROC-AUC_bimodal_mca.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    print("Loaded TITAN BimodalMCA checkpoint with strict=True!")

    vocab = json.loads((ti_dir / "vocab.json").read_text())
    with (ti_dir / "protein_language.pkl").open("rb") as f:
        pl = _SafeDill(f).load()
    aa_to_vec = {k: np.array(v, dtype=np.float32) for k, v in pl.token_to_index.items()}

    df = pd.read_csv(BASE / "data/immrep23/immrep23.csv")

    # 1. Build & cache canonical SMILES for all 20 unique IMMREP23 epitopes
    unique_epis = sorted(df["epitope"].unique().tolist())
    epi_to_smi: dict[str, str] = {}
    for ep in unique_epis:
        mol = Chem.MolFromFASTA(ep)
        assert mol is not None, f"RDKit failed on peptide {ep}"
        epi_to_smi[ep] = Chem.MolToSmiles(mol, canonical=True)
    (BASE / "data/immrep23/epitope_smiles.json").write_text(json.dumps(epi_to_smi, indent=2))
    print(f"Saved data/immrep23/epitope_smiles.json ({len(epi_to_smi)} canonical SMILES)")

    # 2. Reconstruct full TCR-beta sequences using TITAN IMGT V/J FASTAs
    seg_dir = BASE / "repos/TITAN/paccmann_tcr/utils/TCR_gene_segment_data"
    v_fa = parse_fasta(seg_dir / "V_segment_sequences.fasta")
    j_fa = parse_fasta(seg_dir / "J_segment_sequences.fasta")

    full_tcr_list = [
        reconstruct_full_tcrb(str(r.vb), str(r.jb), str(r.cdr3b_ext), v_fa, j_fa) for r in df.itertuples()
    ]
    lens = [len(s) for s in full_tcr_list]
    print(f"Reconstructed {len(full_tcr_list)} full TCR-beta seqs | len min={min(lens)} median={int(np.median(lens))} max={max(lens)}")

    epi_to_idx = {ep: i for i, ep in enumerate(unique_epis)}
    unique_tcrs = sorted(set(full_tcr_list))
    tcr_to_idx = {s: i for i, s in enumerate(unique_tcrs)}
    lig_indices = np.array([epi_to_idx[ep] for ep in df["epitope"].tolist()], dtype=np.int64)
    rec_indices = np.array([tcr_to_idx[s] for s in full_tcr_list], dtype=np.int64)
    print(f"Unique epitopes={len(unique_epis)} | unique full TCRbs={len(unique_tcrs)}")

    # 3. Encode & run multi-scale CNNs once on the 20 unique ligands and 635 unique receptors
    lig_toks_uniq = torch.tensor(
        np.stack([encode_smiles(epi_to_smi[ep], vocab, 500) for ep in unique_epis], axis=0), dtype=torch.int64
    )
    with torch.no_grad():
        emb_lig_uniq = model.ligand_embedding(lig_toks_uniq)
        enc_lig_uniq = [emb_lig_uniq] + [
            layer(emb_lig_uniq.unsqueeze(1)).permute(0, 2, 1) for layer in model.ligand_convolutional_layers
        ]
    print(f"Computed ligand CNN scales in {time.time() - t0:.1f}s")

    # Precompute receptor_context_proj for context_attention_ligand_layers & receptor CNN scales in chunks
    # To avoid storing 635x1028x512x3 (~4GB) simultaneously, run per unique receptor batch and
    # compute all pair attention outputs for pairs referencing that receptor batch!
    encodings_all = np.zeros((len(df), 3130), dtype=np.float32)
    # Build inverse map: unique receptor idx -> list of df row indices
    rec_to_rows: dict[int, list[int]] = {}
    for row_i, r_idx in enumerate(rec_indices):
        rec_to_rows.setdefault(int(r_idx), []).append(row_i)

    rec_bs = 32
    t_cnn = time.time()
    with torch.no_grad():
        for start in range(0, len(unique_tcrs), rec_bs):
            end = min(len(unique_tcrs), start + rec_bs)
            rec_batch_np = np.stack(
                [encode_protein(unique_tcrs[i], aa_to_vec, 1028) for i in range(start, end)], axis=0
            )
            emb_rec = torch.from_numpy(rec_batch_np)
            enc_rec = [emb_rec] + [
                layer(emb_rec.unsqueeze(1)).permute(0, 2, 1) for layer in model.receptor_convolutional_layers
            ]

            # Gather all df rows belonging to receptors in [start, end)
            row_ids = []
            local_rec_ids = []
            pair_lig_ids = []
            for r_global in range(start, end):
                for row_i in rec_to_rows[r_global]:
                    row_ids.append(row_i)
                    local_rec_ids.append(r_global - start)
                    pair_lig_ids.append(int(lig_indices[row_i]))

            # Process pairs in mini-batches of 128 through cross-attention
            # (paccmann_predictor's Squeeze() drops dim 0 when batch_size==1, so pad singleton batches to 2)
            p_bs = 128
            for p_start in range(0, len(row_ids), p_bs):
                p_end = min(len(row_ids), p_start + p_bs)
                n_real = p_end - p_start
                l_list = pair_lig_ids[p_start:p_end]
                r_list = local_rec_ids[p_start:p_end]
                if n_real == 1:
                    l_list = l_list + l_list
                    r_list = r_list + r_list
                l_idx = torch.tensor(l_list, dtype=torch.long)
                r_idx = torch.tensor(r_list, dtype=torch.long)
                r_out_ids = row_ids[p_start:p_end]

                lig_encs = []
                rec_encs = []
                for scale in range(4):
                    L_s = enc_lig_uniq[scale][l_idx]
                    R_s = enc_rec[scale][r_idx]
                    l_out, _ = model.context_attention_ligand_layers[scale](L_s, R_s)
                    r_out, _ = model.context_attention_receptor_layers[scale](R_s, L_s)
                    lig_encs.append(l_out[:n_real])
                    rec_encs.append(r_out[:n_real])
                cat_enc = torch.cat([torch.cat(lig_encs, dim=1), torch.cat(rec_encs, dim=1)], dim=1)
                encodings_all[r_out_ids] = cat_enc.cpu().numpy()

            if (start // rec_bs) % 5 == 0 or end == len(unique_tcrs):
                print(f"  Processed receptors {end}/{len(unique_tcrs)} ({time.time() - t_cnn:.1f}s)")

    # 4. Run batch_norm + dense_layers + final_dense on all 3,484 encodings
    with torch.no_grad():
        x = torch.from_numpy(encodings_all)
        x = model.batch_norm(x)
        for dl in model.dense_layers:
            x = dl(x)
        preds = model.final_dense(x).squeeze(-1).cpu().numpy().astype(np.float64)

    # 5. Parity verification on first 16 rows using end-to-end model.forward
    lig16 = lig_toks_uniq[torch.tensor(lig_indices[:16], dtype=torch.long)]
    rec16 = torch.from_numpy(
        np.stack([encode_protein(full_tcr_list[i], aa_to_vec, 1028) for i in range(16)], axis=0)
    )
    with torch.no_grad():
        p16_full, _ = model(lig16, rec16)
        p16_full_np = p16_full.squeeze(-1).cpu().numpy()
    max_diff = float(np.max(np.abs(p16_full_np - preds[:16])))
    print(f"Cached-head parity (16 rows): max|pred_diff|={max_diff:.3e}")
    assert max_diff < 1e-5, f"TITAN cache parity failed: {max_diff}"

    # 6. Save cache & predictions parquet
    cache_dir = BASE / "baseline_scores/caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_dir / "titan_immrep23_cache.npz",
        encodings=encodings_all,
        lig_indices=lig_indices,
        rec_indices=rec_indices,
        unique_epis=np.array(unique_epis),
        unique_tcrs=np.array(unique_tcrs),
        enc_lig_scale1=enc_lig_uniq[1].cpu().numpy().astype(np.float32),
    )

    out_df = df[["id", "epitope", "group", "label"]].copy()
    out_df["score"] = preds
    out_df.to_parquet(BASE / "baseline_scores/titan_immrep23_preds.parquet", index=False)

    # 7. Evaluate & update baseline_scores/summary.json
    res = evaluate_grouped_pauc01(out_df, score_col="score")
    print(
        f"TITAN IMMREP23: Seen={res['groups']['Seen']['macro_pauc01']:.4f} | "
        f"Unseen={res['groups']['Unseen']['macro_pauc01']:.4f} | "
        f"Overall={res['overall_macro_pauc01']:.4f} | mean={preds.mean():.4f} std={preds.std():.4f}"
    )

    sum_path = BASE / "baseline_scores/summary.json"
    summary = json.loads(sum_path.read_text())
    summary["titan"] = {
        "immrep23": res,
        "notes": "Exact paccmann_predictor BimodalMCA (best_ROC-AUC_bimodal_mca.pt, strict=True), RDKit canonical peptide SMILES, left-padding, and IMGT full TCR-beta reconstruction.",
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - t0:.1f}s. Updated baseline_scores/summary.json.")


if __name__ == "__main__":
    main()
