# Phase 2 Quantitative Weight-Space Diagnostics Summary

| Model | Family | IMMREP23 Seen | IMMREP23 Unseen | Key Weight-Space Finding |
|---|---|:---:|:---:|---|
| `ergo` | `concatenation_mlp` | 0.6548 | 0.5170 | MER: Pep=42.67%, TCR=57.33%; CMII=0.981; Pep r_eff=74.6/500 |
| `ergo_ii` | `concatenation_mlp` | 0.5949 | 0.4976 | MER: Pep=39.40%, TCRab=6.70%, Aux(VJ/MHC)=53.90%; CMII=0.691; Pep r_eff=8.5/30 |
| `nettcr_2_2` | `multiscale_cnn_dense` | 0.6229 | 0.5286 | MER: Pep=42.12%, CDR3ab=24.03%, CDR1/2=33.85%; CMII=0.907; 20-fold Pep top-5 overlap=0.367 |
| `titan` | `bimodal_cross_attention` | — | — | dense_0 MER: SMILES=63.98%, TCR=36.02%; CMII=0.473; Ligand Attn Ref/Ctx ratio=43921907.89x |
| `panpep` | `meta_learning_ntm` | 0.5148 | 0.5046 | NTM Mem r_eff=1.01/3; Routing H(Seen)=1.012, H(Unseen)=1.003 (max=1.099); Basis0 Pep MER=31.83% |
| `sceptr` | `tcr_only_contrastive_transformer` | 0.7162 | 0.5000 | TCR-only (no epitope path); InitProj MER: AA=48.23%, CDR_comp=49.27%, Pos=2.50%; L2 out_proj r_eff=56.8/64 |
| `epact` | `dual_plm_contrastive_coembedding` | — | — | clf MER: TCR=58.62%, pMHC=41.38%; CMII=0.979; tcr_proj.3 r_eff=125.0/512 (top10=44.6%) vs epi_proj.3 r_eff=244.3/512 |
