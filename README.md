# Weight-Space Programming on Biological Sequence Models: Strict-Blind Auditing Works, Audit-Guided Spectral Editing and Hand-Compiled 1D Priors Do Not

> **Preprint:** [Read the 22-page PDF](preprint/wsp_tcr_pmhc_preprint.pdf) | [LaTeX Source](preprint/main.tex) | [BibTeX References](preprint/references.bib)

This repository contains the code, strict-blind weight audit logs, deterministic verification outputs, Frobenius-matched patching results, biophysics-compiled bilinear models, figures, and manuscript sources for our three-pillar empirical evaluation of **Weight-Space Programming (WSP)** on T-cell receptor–peptide–MHC (**TCR–pMHC**) binding prediction.

![Three-pillar Weight-Space Programming evaluation and IMMREP23 Seen-to-Unseen generalization cliff](preprint/figures/fig1_framework_and_cliff.png)

## Key Findings

Published sequence-based TCR–pMHC predictors achieve moderate accuracy on familiar viral epitopes yet collapse near random chance (`~0.50` macro `pAUC₀.₁`) on unseen epitopes and single-amino-acid mutants. By evaluating three concrete weight-space paradigms (**strict-blind reading**, **audit-guided spectral editing**, and **biophysics-compiled 1D priors**) across all 7 publicly downloadable pretrained checkpoints (`ERGO`, `ERGO-II`, `NetTCR-2.2`, `EPACT`, `PanPep`, `TITAN`, and TCR-only sanity check `SCEPTR`) on `IMMREP23`, we establish a sharp operational boundary:

| WSP Primitive | Experiment | Key Verified Result | Practical Verdict |
|---|---|---|---|
| **1. Weight-Space Reading** | Strict-blind LLM weight auditing across 7 anonymized checkpoints (`0` model names, biological labels, or test scores) + deterministic Python verifier (`tol ≤ 1e-3`) | **7 out of 7** author-adjudicated blind shortcut diagnoses, **0** numerical verification errors across 76 Pass 1 anomalies and 21 Pass 2 targets, and previously unreported structural flaws in **5 of 7** checkpoints (including bit-identical folds `t.0.v.3 == t.3.v.1` in `NetTCR-2.2`, where pruning `20 → 10` folds halves inference cost at statistically indistinguishable accuracy, shifting `Cal-6` Unseen by `−0.0111` and `Locked-14` Unseen by `+0.0088`, `0.52036 → 0.52915`). | **Highly effective** for model auditing, bug discovery, and compression. |
| **2. Audit-Guided Spectral Editing** | Fixed-primitive, gradient-free surgical patching (`0.0002%–0.40%` subspace DoF) tuned on `Cal-6` and scored once on `Locked-14` vs. exact Frobenius-matched Random-Subspace and Uniform L2 Shrinkage controls (`err < 5e-8`) | **0 of 6** epitope-conditioned models achieve statistically significant Locked-14 Unseen gains (5 with rank-shifting edits; all `p ≥ 0.262`; `SCEPTR` is a constant-output TCR-only sanity check). Matched controls expose false positives in `TITAN` (`+0.0071` shrinkage vs. `+0.0038` edit) and `PanPep` (`+0.0067` random vs. `+0.0054` edit), while damping verified shortcuts collapses memorized viral epitopes (`ERGO-II` `GILGFVFTL −0.112`, `QIKVRVDMV −0.070`). | **Not effective** for improving generalization when no latent generalizer exists. |
| **3. Biophysics-Compiled Priors** | Hand-compiled 1D biophysical potentials (`GlassBoxTCRpMHC`, `1,206` core params, `s_biophys(0, P, M) = 0`) + fine-tuned warm starts (`Regime 2: Compiled Warm-Start`) and frozen-prior rank-4 residual (`Regime 3: Frozen Prior + Residual`) on strictly de-leaked `VDJdb` | Reaches **`0.5177`** Locked-14 Unseen with zero data (exceeding **4 of 7** published models) and **`0.5211`** with zero gradient steps after 3-scalar `Cal-6` calibration (`η_MJ = 0`, 8-channel chemistry alone; exceeding **5 of 7** unmodified checkpoints, i.e., published 20-fold `NetTCR-2.2` before fold deduplication), with nearly all signal surviving `w_mhc = 0` (`0.5166` / `0.5179` vs. `0.4904` peptide-zeroed), yet all 1D sequence-only regimes plateau inside **`0.496–0.521`** despite preserving `5/5` chemistry signs in `C_cdr3` (`erank = 4.09`). | **Hits a 1D sequence ceiling**; rules out weight collapse, consistent with missing per-complex 3D TCR–pMHC geometry. |

To support structural follow-up studies, `GlassBoxTCRpMHC.forward` in [src/idea_c_model.py](src/idea_c_model.py) includes a unit-tested drop-in structural contact-map hook (`G_3d_override` accepting per-complex `(B, 14, 9)` Cβ–Cβ inverse-distance contact matrices).

---

## Repository Layout

This repository uses a strict whitelist [`.gitignore`](.gitignore) (`202` tracked files, `~13.6 MB`). Large upstream pretrained checkpoints (`checkpoints/`, `~2.6 GB`), third-party model repositories (`repos/`, `~2.5 GB`), raw datasets (`data/`, `data_idea_c/`), exported `.safetensors` archives (`exports/`, `audits/blind_bundles/`, `patches/*.safetensors`), and intermediate inference caches (`baseline_scores/caches/`) are intentionally excluded.

```text
.
├── preprint/                   # 22-page PDF, bioRxiv/arXiv LaTeX, BibTeX, builders, and 6 300-DPI figures
│   ├── wsp_tcr_pmhc_preprint.pdf
│   ├── main.tex
│   ├── references.bib
│   ├── build_preprint.py
│   ├── make_figures.py
│   └── figures/                # fig1_framework_and_cliff.png .. fig6_biophysics_maps.png
├── src/                        # Auditing, verification, surgical patching, biophysics compilation, and evaluation code
├── tests/                      # Unit tests for zero-shortcut invariance and de-leaking checks
├── configs/                    # Locked Cal-6 / Locked-14 IMMREP23 split, SHA-256 manifest, guardrails, compiled prior
├── audits/                     # Strict-blind Pass 1 & Pass 2 JSON logs, verifier summary, and cross-model synthesis
├── baseline_scores/            # Per-pair IMMREP23 baseline predictions (.parquet) and split summary JSONs
├── patches/                    # Cal-6 hyperparameter sweep JSONs and locked surgical patch specs (.patch.json)
├── results/                    # Locked-14 patching results, paired bootstrap tests, tables, and original figures
├── results_idea_c/             # Biophysics-compiled Regimes 1–3 results, branch ablations, weight audits, tables, and figures
├── checkpoints_idea_c/         # Trained GlassBoxTCRpMHC and control checkpoints (.pt, ~2.3 MB total)
├── models_summary.yaml         # Structured registry of all 8 reviewed TCR–pMHC models
├── requirements_torch.txt      # Primary CPU PyTorch environment dependencies
└── requirements_keras.txt      # Optional TensorFlow CPU environment for Keras/TFLite models
```

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
python3 -m venv .venv_torch
source .venv_torch/bin/activate
pip install -r requirements_torch.txt
```

If you also intend to re-run upstream TensorFlow/TFLite inference for `NetTCR-2.2`, create a separate environment with `requirements_keras.txt`.

### 2. Run Zero-Shortcut Invariance & Structural Hook Unit Tests

```bash
python tests/test_idea_c_invariance.py
```

This verifies `s_biophys(0, P, M) = 0.00e+00`, peptide-only AUROC `= 0.5000`, within-epitope rank preservation, and the `G_3d_override` `(B, 14, 9)` 3D contact-map interface.

### 3. Regenerate Preprint Figures & Manuscript Sources

```bash
python preprint/make_figures.py
python preprint/build_preprint.py
```

Running `build_preprint.py` regenerates `preprint/main.tex`, `preprint/references.bib`, and `preprint/wsp_tcr_pmhc_preprint.fodt` from a single synchronized source. Compile the PDF via `pdflatex`/`bibtex` on `preprint/main.tex` (e.g., on Overleaf or any TeX installation) or via LibreOffice (`libreoffice --headless --convert-to pdf --outdir preprint preprint/wsp_tcr_pmhc_preprint.fodt`).

### 4. Inspect Key Verified Tables & Logs Directly

- **Strict-blind audit scorecard & verifier report:** [audits/verification_summary.json](audits/verification_summary.json), [audits/cross_model_table.csv](audits/cross_model_table.csv), and [audits/cross_model_synthesis.md](audits/cross_model_synthesis.md)
- **Locked-14 surgical patching results & bootstrap tests:** [results/baseline_vs_edited_table.md](results/baseline_vs_edited_table.md), [results/phase4_full_results.json](results/phase4_full_results.json), and [results/statistical_tests.json](results/statistical_tests.json)
- **Biophysics-compiled prior results (`Regime 1–3` vs. controls & branch ablations):** [results_idea_c/idea_c_master_table.md](results_idea_c/idea_c_master_table.md), [results_idea_c/regime1_branch_ablation.json](results_idea_c/regime1_branch_ablation.json), [results_idea_c/training_wsp_audit.json](results_idea_c/training_wsp_audit.json), and [results_idea_c/statistical_tests.json](results_idea_c/statistical_tests.json)
- **Locked `Cal-6` / `Locked-14` split & checkpoint checksums:** [configs/immrep23_split.json](configs/immrep23_split.json) and [configs/checkpoint_sha256.json](configs/checkpoint_sha256.json)

---

## Audited Pretrained Models & Upstream Sources

Pretrained checkpoints are not redistributed here; download them from their official repositories and verify file integrity against [configs/checkpoint_sha256.json](configs/checkpoint_sha256.json):

| Model | Architecture Family | Reference | Official Repository |
|---|---|---|---|
| **ERGO** | Concatenation MLP + LSTM | Springer et al., *Front. Immunol.* (2020) | https://github.com/louzounlab/ERGO |
| **ERGO-II** | Multi-feature MLP + AE/LSTM | Springer et al., *Front. Immunol.* (2021) | https://github.com/IdoSpringer/ERGO-II |
| **NetTCR-2.0**\* | Shallow 1D-CNN | Montemurro et al., *Commun. Biol.* (2021) | https://github.com/mnielLab/NetTCR-2.0 |
| **NetTCR-2.2** | 20-fold multi-scale 1D-CNN | Jensen & Nielsen, *eLife* (2024) | https://github.com/mnielLab/NetTCR-2.2 |
| **TITAN** | SMILES bimodal cross-attention | Weber et al., *Bioinformatics* (2021) | https://github.com/PaccMann/TITAN |
| **EPACT** | Dual-PLM contrastive co-embedding + MLP | Zhang et al., *Nat. Mach. Intell.* (2024) | https://github.com/zhangyumeng1sjtu/EPACT |
| **PanPep** | Meta-learning Neural Turing Machine | Gao et al., *Nat. Mach. Intell.* (2023) | https://github.com/bm2-lab/PanPep |
| **SCEPTR** *(TCR-only sanity check)* | TCR-only contrastive Transformer | Nagano et al., *Cell Systems* (2025) | https://github.com/yutanagano/sceptr |

*\*`NetTCR-2.0` provides pre-trained evaluation via the DTU web server but does not release downloadable weight checkpoint files for direct weight auditing and surgical patching.*

Evaluation and training benchmarks are sourced from **IMMREP23** (Nielsen et al., *ImmunoInformatics*, 2024) and **VDJdb** (Shugay et al., *Nucleic Acids Res.*, 2018), following the de-leaking protocol of Liao et al. (2026).

---

## Key References

- Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.* Research blog post (November 2, 2026). https://rikiyat.github.io/blog/weight-space-programming/
- Hu, J., Tang, C., Li, W., Zhu, H., Feng, C.-M., Zhang, Q., Chen, Y., & Hu, M. (2026). *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations.* arXiv:2611.09382v1.
- Liao, Y., Li, Y., Jiang, N., Li, B., & Chen, K. (2026). *New Benchmarking Shows Limited Generalization Power of TCR Antigenic Epitope Prediction Models.* arXiv:2606.04994v1.

## Citation

If you use this codebase, audit logs, or preprint in your work, please cite:

```bibtex
@misc{wsp_tcr_pmhc_2026,
  author = {Ralph Zhang and Yinglu Tang and Xiongbin Kang and Tao Wang},
  title  = {Weight-Space Programming on Biological Sequence Models: Strict-Blind Auditing Works, Audit-Guided Spectral Editing and Hand-Compiled 1D Priors Do Not},
  year   = {2026},
  note   = {Preprint and companion repository}
}
```
