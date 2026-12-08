# Idea C — Phase 5 Diagnostic Verdict & Next-Step Structural Hook

## 1. Executive Verdict: **Decisive Outcome C3**

> **Verdict:** Across all sequence-only glass-box regimes (**Regime 1 Zero-Shot**, **Regime 2 WSP Warm-Start Fine-Tuned**, and **Regime 3A Frozen WSP + Rank-4 Bilinear Residual**; Variant 3B skipped per scope) and all three matched controls (**Control A Random-Init Bilinear**, **Control B Shuffled-Biophysics**, **Control C Concatenation-MLP**), every sequence-only model plateaus inside **`0.496–0.521`** on **Locked-14 Unseen IMMREP23** (`5` unseen epitopes, `760` pairs) despite passing **100%** of zero-shortcut invariance and post-training WSP audits.
>
> This confirms **Outcome C3** from [plan_idea_c_wsp_writing.md](../plan_idea_c_wsp_writing.md): removing marginal shortcuts and compiling biophysical chemistry eliminates every Day-1 weight pathology—and even matches 5 of 7 published pretrained models at **0 gradient steps**—but **fixed 1D canonical contact maps $G_{a,p}$ cannot resolve complex-specific 3D TCR–pMHC loop conformations, docking angles, or peptide bulge register shifts across unseen epitopes.**

---

## 2. Three Key Quantitative Findings (Locked-14 Single Pass, 1,000-Resample Paired Bootstrap)

### Finding 1 — Zero-Shot Compiled Biophysics (`0` Gradient Steps) Matches 5 / 7 Published Pretrained Models on Unseen Epitopes
- **`Regime 1: Pure Zero-Shot WSP`** (`0` gradient steps, `0` tuned parameters): Locked-14 Unseen **`0.5177`** `[0.4918, 0.5567]`
- **`Regime 1: Cal-3 Scalar WSP`** (`0` gradient steps, `3` global scalars tuned only on `Cal-6`): Locked-14 Unseen **`0.5211`** `[0.4931, 0.5588]`
- With **zero training data and zero gradient updates**, compiled biophysical rules (`1,206` core parameters) match or exceed `PanPep` (`0.4972`), `SCEPTR` (`0.5000`), `ERGO-II` (`0.5021`), `EPACT-clf` (`0.5031`), `EPACT-sim` (`0.5114`), and `NetTCR-2.2` (`0.5204`), and tie `TITAN` (`0.5219`)—remaining within `−0.0088` (`p = 0.684`) of the best legacy pretrained model (`ERGO`, `0.5299`).
- Against matched zero-shot controls, `Regime 1 (Cal-3)` trends `+0.0191` above **Control B (Shuffled-Biophysics)** (`0.5020`, `95% CI [-0.0138, +0.0581]`, `p = 0.314`) and `+0.0106` above **Control A (Random-Init)** (`0.5105`, `p = 0.574`)—directionally consistent with real biophysical signal, though underpowered/non-significant at `p < 0.05`.

### Finding 2 — All Sequence-Only Trained Regimes Plateau at `~0.50–0.52` Despite Clean Post-Training WSP Audits
- **`Regime 2 (std)`** (`5` seeds on `vdjdb_std_deleaked`, `59,694` rows): Locked-14 Unseen **`0.5169`** `[0.4993, 0.5432]`, trending above all three trained controls—`+0.0145` vs Random-Init (`0.5024`, `p = 0.192`), `+0.0087` vs Shuffled-Biophysics (`0.5083`, `p = 0.398`), and `+0.0187` vs Concat-MLP (`0.4983`, `p = 0.074`)—but **no contrast reaches statistical significance (`p < 0.05`)** and it remains `−0.0129` (`p = 0.522`) below `ERGO`.
- **`Regime 2 (strict_all20)`** (`38,784` rows, zero overlap with any of the 20 IMMREP23 epitopes): Locked-14 Unseen **`0.5054`**, indistinguishable from controls (`0.5058–0.5108`, `p >= 0.72`).
- **`Regime 3A` (Frozen WSP + Rank-4 Bilinear Dipeptide Residual, `3,232` residual params):** Locked-14 Unseen **`0.4965`** (`std`, significantly below `ERGO` at `p = 0.026`) and **`0.5054`** (`strict20`). Adding 1D dipeptide sequence capacity on top of the frozen contact map overfits `Cal-6` slightly (`0.5131` Cal Unseen) without improving `Locked-14` Unseen.
- **Post-Training WSP Audit Health (`results_idea_c/training_wsp_audit.json` & `exports/idea_c_*/`):**
  - `Regime 2 (std)` and `Regime 2 (strict20)` preserved **`5 / 5` biophysical chemistry sign rules** in $C_{\text{cdr3}}$ (salt bridge `−0.84 / −0.91`, hydrophobic `+0.68 / +0.62`, aromatic `+0.68 / +0.68`, steric clash `−0.39 / −0.39`, H-bond donor–acceptor `+0.65 / +0.66`), kept healthy spatial rank (`erank(G_cdr3_pep) = 4.09 / 4.03`, zero rank collapse), and stayed close to $\theta_{\text{WSP}}$ (`relative_frob_drift = 0.40 / 0.44`).
  - By contrast, Random-Init (`Control A`) ended with `1 / 5` physical signs and `erank = 3.31`, and Shuffled-Biophysics (`Control B`) ended with `2–3 / 5` signs.

### Finding 3 — Strict De-Leaking & Matched-HLA Hard Negatives Collapse Seen-Epitope Memorization Across All 1D Models
- On **Locked-14 Seen** (`9` epitopes, `1,732` pairs), all legacy pretrained checkpoints score **`0.5720–0.7388`** (`SCEPTR = 0.7388` with **no epitope encoder at all**, `EPACT-clf = 0.6612`, `ERGO = 0.6510`).
- Once we enforce **strict paired-TCR de-leaking** (`Levenshtein > 3` on paired CDR3α/β against IMMREP23) AND **within-epitope / matched-HLA hard negatives** (`peptide+HLA AUROC = 0.5000`), **every single Idea C regime AND Control C (`Concat-MLP`, `0.5017` std / `0.4950` strict)** drops to **`0.4945–0.5087`** on Locked-14 Seen.
- **Implication:** Seen-epitope `pAUC_0.1` in existing 1D sequence benchmarks is overwhelmingly driven by near-neighbor TCR sequence memorization (`Levenshtein <= 3` to training TCRs) and epitope/HLA marginal priors—not generalizable 1D contact physics.

---

## 3. Direct Next Action: Activate the Drop-In 3D Structural Interface Hook

Outcome C3 directly points to the missing physical variable: **per-complex 3D TCR–pMHC interface geometry**.

`GlassBoxTCRpMHC.forward` in [idea_c_model.py](../src/idea_c_model.py) is already engineered with a zero-rewrite structural interface hook:

```python
scores = model(
    phi_tcr, mask_tcr,
    phi_pep, mask_pep,
    phi_mhc, mask_mhc,
    mj_cdr3_pep=mj_cdr3_pep,
    G_3d_override=G_cb_cb_3d,  # (B, 14, 9) per-complex inverse-distance Cβ–Cβ contact matrix
)
```

1. Generate per-complex predicted 3D TCR–pMHC structures on IMMREP23 & de-leaked VDJdb (e.g., via `TCRmodel2`, `Boltz-1`, or `AlphaFold3` when GPU resources are available).
2. Convert each complex's CDR3α/β–peptide Cβ–Cβ distance matrix $D_{a,p}$ into a smooth non-negative contact map $G^{\text{3D}}_{a,p} = \exp(-D_{a,p}^2 / (2\sigma^2)) \cdot \mathbb{1}[D_{a,p} < 10\,\text{Å}]$ (`shape (B, 14, 9)`).
3. Pass `G_3d_override=G_3d` directly into the **exact same verified zero-shortcut chemistry engine $C_{\text{cdr3}}$ & Miyazawa–Jernigan potential** (and optionally into `G_cdr12_mhc` for 3D germline docking), testing whether resolving complex-specific 3D contact geometry breaks the `~0.52` Locked-14 Unseen barrier where all 1D sequence-only architectures stall.

---

## 4. Final 48-Hour Verification Checklist (Idea C)

- [x] **Zero-Shortcut Invariance Verified:** `tests/test_idea_c_invariance.py` confirmed `s_biophys(0, P, M) == 0.00e+00` identically for both `GlassBoxTCRpMHC` and `GlassBoxResidual3A`; `tests/test_idea_c_phase0.py` confirmed peptide+HLA logistic regression `train_AUROC = 0.5000 <= 0.52` on both `vdjdb_std_deleaked` and `vdjdb_strict_all20_deleaked`.
- [x] **Strict Split Hygiene Verified:** Both `vdjdb_std_deleaked` (`59,694` rows) and `vdjdb_strict_all20_deleaked` (`38,784` rows) verified leak-free (`0` forbidden epitopes, `0` paired TCRs within Levenshtein `<= 3` of IMMREP23); `Cal-6` used solely for calibration/early stopping; `Locked-14` evaluated once in Phase 4.
- [x] **Biophysical Prior Sanity Verified:** `src/verify_idea_c_prior.py` confirmed `5/5` chemistry sign rules on `C_cdr3`, `C_mhc`, `C_anc`, `bulge/anchor = 153.4×` (`>= 2.5×`), `COM(3α)=3.72 < COM(3β)=5.46`, and `erank(G3)=4.47`, `erank(G12)=14.06`, `erank(C3)=5.39` (all `>= 4.0`).
- [x] **All Mandatory Matched Controls Included:** 5-seed Random-Init Bilinear (zero-shot & trained), 5-seed Frobenius-matched Shuffled-Biophysics (zero-shot & trained), 5-seed Concatenation-MLP on identical features/data, and all 7 legacy pretrained baselines (`8` heads) from Idea A & B. *(Variant 3B skipped per user instruction.)*
- [x] **Post-Training WSP Audit & Decision Gate Complete:** Checkpoints exported to `exports/idea_c_*/`, per-epoch audit logged in `results_idea_c/training_wsp_audit.json`, 1,000-resample paired bootstrap tests saved in `results_idea_c/statistical_tests.json`, visual figures verified in `results_idea_c/{regime_comparison.png, learned_biophysics_maps.png}`, and Outcome C3 verdict documented.
