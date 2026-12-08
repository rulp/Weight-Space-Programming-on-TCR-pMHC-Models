"""Phase 0 Step 0.3 (Idea B): Locked IMMREP23 baseline runner & embedding cache for EPACT.

Loads the official self-contained pretrained checkpoint:
  checkpoints/epact/paired-cdr123-pmhc-binding/paired-cdr123-pmhc-binding-model-all.pt
using repos/EPACT model & encoding classes + extracted checkpoints/epact/hla_library.json.

Caches pre-projector (3484, 512) TCR and pMHC embeddings so every Day-2 edit to
tcr_projector.3.weight, epi_projector.3.weight, or clf.0.weight scores in <0.1s on CPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "repos/EPACT"))
sys.path.insert(0, str(BASE / "src"))

from EPACT.model.coembedding import PairedCDR123pMHCCoembeddingModel
from EPACT.utils.encoding import (
    epitope_batch_encoding,
    hla_allele_to_seq,
    mhc_encoding,
    paired_cdr123_batch_encoding,
)
from EPACT.utils.misc import load_config
from EPACT.utils.tokenizer import IUPACTokenizer
from eval_metrics import evaluate_grouped_pauc01


def main() -> None:
    t0 = time.time()
    cfg_path = BASE / "repos/EPACT/configs/config-paired-cdr123-pmhc-binding.yml"
    ckpt_path = BASE / "checkpoints/epact/paired-cdr123-pmhc-binding/paired-cdr123-pmhc-binding-model-all.pt"
    hla_path = BASE / "checkpoints/epact/hla_library.json"

    cfg = load_config(str(cfg_path))
    model = PairedCDR123pMHCCoembeddingModel(**cfg.model)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded EPACT checkpoint | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing sample:", missing[:5])
    if unexpected:
        print("  unexpected sample:", unexpected[:5])
    model.eval()

    hla_lib = json.loads(hla_path.read_text())
    df = pd.read_csv(BASE / "data/immrep23/immrep23.csv")
    tok = IUPACTokenizer()

    # 1. Encode & embed unique (epitope, hla) pairs (only 20 in IMMREP23!)
    unique_pmhc = df[["epitope", "hla"]].drop_duplicates().reset_index(drop=True)
    pmhc_key_to_idx = {(r.epitope, r.hla): i for i, r in enumerate(unique_pmhc.itertuples())}
    print(f"Encoding {len(unique_pmhc)} unique pMHC pairs...")

    _, epi_tokens = epitope_batch_encoding(unique_pmhc["epitope"].tolist(), tok, len(unique_pmhc), max_epitope_len=15)
    mhc_seqs = []
    for a in unique_pmhc["hla"].tolist():
        s = hla_allele_to_seq(a, hla_lib)
        assert s is not None, f"Missing HLA allele {a} in hla_library.json"
        mhc_seqs.append(s)
    mhc_embs = torch.tensor(
        np.stack([mhc_encoding(s, cfg.model.mhc_seq_len) for s in mhc_seqs], axis=0),
        dtype=torch.float32,
    )

    with torch.no_grad():
        epi_feat, epi_pad = model.compute_pmhc_feat({"epitope_token": epi_tokens, "mhc_embedding": mhc_embs})
        epi_pre_uniq, epi_post_uniq = model.compute_pmhc_embedding(epi_feat, epi_pad)
    epi_pre_uniq_np = epi_pre_uniq.cpu().numpy().astype(np.float32)

    # 2. Encode & embed unique paired CDR123 TCRs in batches
    tcr_cols = ["cdr1a", "cdr2a", "cdr3a", "cdr1b", "cdr2b", "cdr3b"]
    # Clean any missing values just in case
    for c in tcr_cols:
        df[c] = df[c].fillna("").astype(str)
    unique_tcr = df[tcr_cols].drop_duplicates().reset_index(drop=True)
    tcr_key_to_idx = {tuple(getattr(r, c) for c in tcr_cols): i for i, r in enumerate(unique_tcr.itertuples())}
    print(f"Encoding {len(unique_tcr)} unique paired CDR123 TCRs (batch_size=128)...")

    tcr_pre_chunks = []
    bs = 128
    with torch.no_grad():
        for start in range(0, len(unique_tcr), bs):
            sub = unique_tcr.iloc[start : start + bs]
            batch_data = {
                "cdr1_alpha": sub["cdr1a"].tolist(),
                "cdr2_alpha": sub["cdr2a"].tolist(),
                "cdr3_alpha": sub["cdr3a"].tolist(),
                "cdr1_beta": sub["cdr1b"].tolist(),
                "cdr2_beta": sub["cdr2b"].tolist(),
                "cdr3_beta": sub["cdr3b"].tolist(),
            }
            tcr_tok, seg_mask = paired_cdr123_batch_encoding(batch_data, tok, len(sub), max_cdr3_len=25)
            tcr_feat, tcr_pad = model.compute_tcr_feat(tcr_tok, seg_mask)
            tcr_pre, _ = model.compute_tcr_embedding(tcr_feat, tcr_pad)
            tcr_pre_chunks.append(tcr_pre.cpu().numpy().astype(np.float32))
    tcr_pre_uniq_np = np.concatenate(tcr_pre_chunks, axis=0)

    # 3. Map back to all 3,484 IMMREP23 rows
    pmhc_indices = np.array([pmhc_key_to_idx[(r.epitope, r.hla)] for r in df.itertuples()], dtype=np.int64)
    tcr_indices = np.array([tcr_key_to_idx[tuple(getattr(r, c) for c in tcr_cols)] for r in df.itertuples()], dtype=np.int64)

    tcr_pre_all = tcr_pre_uniq_np[tcr_indices]
    epi_pre_all = epi_pre_uniq_np[pmhc_indices]

    # 4. Score head (both clf probability and projector cosine similarity)
    with torch.no_grad():
        t_tcr = torch.from_numpy(tcr_pre_all)
        t_epi = torch.from_numpy(epi_pre_all)
        preds = model.get_logits(t_tcr, t_epi).squeeze(-1).cpu().numpy().astype(np.float64)
        z_tcr = model.tcr_projector(t_tcr)
        z_epi = model.epi_projector(t_epi)
        sims = F.cosine_similarity(z_tcr, z_epi, dim=-1).cpu().numpy().astype(np.float64)

    # 5. Parity verification on first 32 rows using full end-to-end model.forward
    sub32 = df.iloc[:32]
    _, epi_tok32 = epitope_batch_encoding(sub32["epitope"].tolist(), tok, 32, max_epitope_len=15)
    mhc32 = torch.tensor(
        np.stack([mhc_encoding(hla_allele_to_seq(a, hla_lib), cfg.model.mhc_seq_len) for a in sub32["hla"].tolist()], axis=0),
        dtype=torch.float32,
    )
    tcr_b32 = {
        "cdr1_alpha": sub32["cdr1a"].tolist(),
        "cdr2_alpha": sub32["cdr2a"].tolist(),
        "cdr3_alpha": sub32["cdr3a"].tolist(),
        "cdr1_beta": sub32["cdr1b"].tolist(),
        "cdr2_beta": sub32["cdr2b"].tolist(),
        "cdr3_beta": sub32["cdr3b"].tolist(),
    }
    tcr_tok32, seg32 = paired_cdr123_batch_encoding(tcr_b32, tok, 32, max_cdr3_len=25)
    with torch.no_grad():
        ef32, ep32 = model.compute_pmhc_feat({"epitope_token": epi_tok32, "mhc_embedding": mhc32})
        tf32, tp32 = model.compute_tcr_feat(tcr_tok32, seg32)
        out32 = model.forward(ef32, tf32, epi_padding_mask=ep32, tcr_padding_mask=tp32)
        p32_full = out32["logits"].squeeze(-1).cpu().numpy()
        s32_full = out32["dist"].squeeze(-1).cpu().numpy()
    max_diff_pred = float(np.max(np.abs(p32_full - preds[:32])))
    max_diff_sim = float(np.max(np.abs(s32_full - sims[:32])))
    print(f"Cached-head parity (32 rows): max|pred_diff|={max_diff_pred:.3e}, max|sim_diff|={max_diff_sim:.3e}")
    assert max_diff_pred < 1e-5 and max_diff_sim < 1e-5, "EPACT cache parity failed!"

    # 6. Save cache & predictions parquet
    cache_dir = BASE / "baseline_scores/caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_dir / "epact_immrep23_cache.npz",
        tcr_pre=tcr_pre_all,
        epi_pre=epi_pre_all,
    )

    out_df = df[["id", "epitope", "group", "label"]].copy()
    out_df["score"] = preds
    out_df["similarity"] = sims
    out_df.to_parquet(BASE / "baseline_scores/epact_immrep23_preds.parquet", index=False)

    # 7. Evaluate & update baseline_scores/summary.json
    res_clf = evaluate_grouped_pauc01(out_df, score_col="score")
    res_sim = evaluate_grouped_pauc01(out_df, score_col="similarity")

    print(
        f"EPACT clf  IMMREP23: Seen={res_clf['groups']['Seen']['macro_pauc01']:.4f} | "
        f"Unseen={res_clf['groups']['Unseen']['macro_pauc01']:.4f} | "
        f"Overall={res_clf['overall_macro_pauc01']:.4f} | std={preds.std():.4f}"
    )
    print(
        f"EPACT sim  IMMREP23: Seen={res_sim['groups']['Seen']['macro_pauc01']:.4f} | "
        f"Unseen={res_sim['groups']['Unseen']['macro_pauc01']:.4f} | "
        f"Overall={res_sim['overall_macro_pauc01']:.4f} | std={sims.std():.4f}"
    )

    sum_path = BASE / "baseline_scores/summary.json"
    summary = json.loads(sum_path.read_text())
    summary["epact"] = {
        "immrep23": res_clf,
        "immrep23_similarity": res_sim,
        "notes": "Self-contained PyTorch PairedCDR123pMHCCoembeddingModel (paired-cdr123-pmhc-binding-model-all.pt); primary score=clf sigmoid prob, secondary=projector cosine similarity.",
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - t0:.1f}s. Updated baseline_scores/summary.json.")


if __name__ == "__main__":
    main()
