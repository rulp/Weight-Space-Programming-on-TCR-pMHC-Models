# Phase 4 Cross-Model Weight-Space Synthesis & Strict-Blind Audit Evaluation

**Scope:** All **7 published pretrained TCR–pMHC checkpoints** audited under **Strict-Blind Pass 1** (zero model names, zero biological labels, zero metrics, identical generic prompt across 7 isolated subagents) followed by **Failure-Guided Pass 2** and **Zero-Trust Deterministic Verification (`tol <= 1e-3`)**.  
*(Note: `NetTCR-2.0` has no published pretrained checkpoint in its official GitHub repository and is excluded from weight inspection.)*

---

## 1. Executive Summary: Did Strict-Blind Weight-Space Reading Actually Work?

**Result: 7 / 7 (100%) Exact Blind Pathology Detection — Zero Numerical Hallucinations (`0` verifier failures across 76 Pass 1 anomalies and 21 Pass 2 targets at `tol <= 1e-3`).**

Every isolated subagent was restricted to `/tmp/wsp_blind/model_X/` containing only anonymized tensor names (`T0_weight..Tk_weight`), shapes, SVD caches, and anonymous slice indices (`slice_0..slice_k`) with **zero biological labels and zero benchmark scores**. Not only did all 7 sessions independently diagnose the primary failure mode of their assigned architecture purely from weight geometry, **5 of 7 sessions uncovered major previously unreported pretrained-checkpoint pathologies** that even our Phase 2 scripted diagnostics missed:

1. **`ERGO` (`model_D`) — Destructive TCR Readout Cancellation Missed by CMII (`0.981`):** Phase 2 neuron-level `CMII = 0.981` made `ERGO` look well-mixed. Blind reading composed `output_layer.weight @ hidden_layer.weight` (`T19@T2`) and proved bimodal polarization (`kurtosis = 1.29`, `corr(w_out, b_hidden) = 0.9418`) **destructively cancels `tcr_cdr3b` (`cos = -0.7991`)** while funneling **`81.68%`** of linearized readout (`95.49%` in top-10 SVs) onto `peptide`. In Pass 2, **`47.28%`** of the 500-parameter `output_layer.weight` mapped directly onto just 4 shortcut singular vectors `[5, 9, 7, 1]`.
2. **`NetTCR-2.2` (`model_E`) — Published 20-Fold Ensemble Half-Rank Collapse & Bit-Identical Folds:** Beyond spotting that `pep` (`slice_0`) hogs **`72.64%`** of composed linear readout via a single all-same-sign DC mode (`|cos(u1, w_out)| = 0.7105`, starving `CDR3α+β` to `7.53%`), the blind auditor discovered that the published 20-model TFLite ensemble collapses to **`erank = 9.023`** across **10 near-duplicate pairs (`cos = 0.9745–1.000`)**, including **one bit-identical model pair** at ensemble slots 3 & 16 (`t.0.v.3` == `t.3.v.1`).
3. **`PanPep` (`model_F`) — Clean Biophysical Features Buried Under `Vt[0]` Concatenation Artifact:** Blind reading caught rank-1 `ntm.content_memory` collapse (`erank = 1.0091`, cosines `0.9954–0.9986`) and a **`4.5x`** norm spike at the `[224:256]` peptide–TCR concatenation boundary. Pass 2 proved that **100% of the boundary artifact lives in `Vt[0]` (`s0 = 20.89`)**, while the suppressed orthogonal modes `Vt[1], Vt[2]` (`s1 = 0.67, s2 = 0.19`) carry clean peptide+TCR representations (`71–81%` energy, boundary density `0.72–0.85x`).
4. **`EPACT` (`model_A`) — 97.6% Cross-Stream Rank-10 Lock & Destructive pMHC Cancellation:** Blind reading found `tcr_projector.3.weight` (`erank = 125.0`, `top10 = 44.57%`) locks **`97.62%`** of its top-10 left subspace onto `epi_projector.3.weight`, collapsing the full cross-stream operator `tcr_proj.0^T @ tcr_proj.3^T @ epi_proj.3 @ epi_proj.0` to **`erank = 7.772` (`top10 = 99.87%`)**, while `clf.3 @ clf.0` sends **`79.78%`** readout energy to `tcr_coembedding` and destructively cancels `pmhc_coembedding` (`cos = -0.9072`).
5. **`ERGO-II` (`model_G`) — `1.30%` CDR3 Readout & `183.8x` 1D Scalar Hijacking:** Blind reading proved `CDR3β + CDR3α` (`21.0%` of input dims) carry only **`6.70%` Frobenius MER and `1.30%` linear readout energy**, while `mhc_allele` hijacks **`49.05%`** of linear readout (`SV0+SV1 = 82.05%`), the 1D `tcell_type` scalar spikes to **`49.38x`** MER density (`183.8x` readout-weighted in the beta-only head), and `36.0%` (`77/214`) of `V` + `23.6%` (`17/72`) of `J` embedding rows are identically zero.

### Pass 1 Strict-Blind Reading Scorecard

| Model | Blind ID | Blind Hit? | Locked Pass 1 Diagnosis (Zero Labels/Metrics) | Ground-Truth Failure Mode | Verifier (`tol <= 1e-3`) |
|---|---|:---:|---|---|:---:|
| **`ergo`** | `model_D` | **YES (Exact + Novel Discovery)** | Caught `slice_1` (peptide) dominating 81.68% of linearized readout (95.49% in top-10 SVs) while `slice_0` (CDR3b) destructively cancels (cos=-0.7991) across bimodal `T19_weight` clusters (`corr(T19, T13_bias)=0.9418`). | IMMREP23 Seen 0.6548 -> Unseen 0.5170 (+0.1378 cliff); peptide-dominated readout hidden behind high neuron CMII (0.981). | PASS (0 errs) |
| **`ergo_ii`** | `model_G` | **YES (Exact + Novel Discovery)** | Caught `slice_0+slice_6` (CDR3b+CDR3a) starved to 6.70% MER / 1.30% linear readout, `slice_4` (MHC) hijacking 49.05% linear readout, `slice_5` (1D tcell_type) at 49.38x density, and 36%/23.6% dead embedding rows. | IMMREP23 Seen 0.5949 -> Unseen 0.4976 (+0.0973 cliff); auxiliary V/J/MHC/T-cell slices hijack 53.9% MER and starve CDR3a/b (6.70% MER). | PASS (0 errs) |
| **`nettcr_2_2`** | `model_E` | **YES (Exact + Novel Discovery)** | Caught `slice_0` (pep) taking 42.16% MER and 72.64% of `T1166@T482` linear readout via a conserved rank-1 DC mode (`|cos(u1,w_out)|=0.7105`), starving `CDR3a/b` to 7.53% composed readout. | IMMREP23 Seen 0.6229 -> Unseen 0.5286 (+0.0943 cliff); peptide-dominant dense fusion & viral-motif CNN filters. | PASS (0 errs) |
| **`epact`** | `model_A` | **YES (Exact + Novel Discovery)** | Caught `T47_weight` (`tcr_projector.3`) 10-mode cliff (`erank=125.0`, `top10=44.57%`), 97.62% shared top-10 subspace with `T35_weight` (`epi_projector.3`), and `T18@T1` projecting 79.78% onto `tcr_coembedding` while canceling `pmhc_coembedding` (`cos=-0.9072`). | Review Fingerprinting pAUC_0.1=0.519 (2nd best) but single-AA mutant heatmaps mismatch; asymmetric `tcr_projector.3` spectral bottleneck. | PASS (0 errs) |
| **`panpep`** | `model_F` | **YES (Exact + Novel Discovery)** | Caught `T11_weight` (`ntm.content_memory`) rank-1 collapse (`erank=1.0091`, cosines `0.9954-0.9986`), `4.5x` concatenation-boundary spike (`[224:256]`), 5/16 dead Conv2D channels, and BN channel-11 outlier (`104.54`). | IMMREP23 Seen 0.5148 -> Unseen 0.5046 (+0.0102, near-random); zero-shot NTM 3-basis memory rank-1 collapse (`erank=1.01`). | PASS (0 errs) |
| **`titan`** | `model_B` | **YES (Exact + Novel Discovery)** | Caught `slice_7` (`tcr_conv2`) 100% dead (`2.9e-39`), `slice_6` (`tcr_conv1`) single-col rank-1 collapse (col 392), ALL 16 attention blocks dead or rank `1.00-1.74`, 82.1% dead cols / 50.8% dead rows in `dense_0`, and 80.2% (458/571) dead SMILES vocab rows. | Lowest Fingerprinting pAUC_0.1 (0.483); SMILES-dominated fusion (`63.98%` MER, `CMII=0.473`) and dead/rank-1 bimodal cross-attention. | PASS (0 errs) |
| **`sceptr`** | `model_C` | **YES (Exact Negative Control)** | Caught 6-col `slice_1` (`cdr_compartment`) absorbing 49.27% MER (`2.38x`), driving Layer-0 `Q^T K` rank-3.23 compartment routing (`12.5x` on `cdr x cdr`), plus negatively gated FFN outlier switches (`col 17 norm=43.45`). | IMMREP23 Seen 0.7162 -> Unseen 0.5000 (+0.2162 structural ceiling); TCR-only Transformer (no epitope encoder) with germline CDR1/2 dominance. | PASS (0 errs) |

---

## 2. Cross-Model Quantitative Comparison Table

| Tier | Model | Architecture Family | Params | IMMREP23 Seen | IMMREP23 Unseen | Seen−Unseen Gap | Review Fingerprinting `pAUC_0.1` | Phase 2 CMII | Shortcut Slice MER (%) | Readout Shortcut (%) | Pass 1 Dead Blocks |
|:---:|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **`ergo`** | `concatenation_mlp` | 6,557,421 | 0.6548 | 0.5170 | +0.1378 | 0.527 | 0.981 | 42.67% | 81.68% | 0 |
| 1 | **`ergo_ii`** | `concatenation_mlp` | 4,038,585 | 0.5949 | 0.4976 | +0.0973 | 0.491 | 0.691 | 93.30% | 98.70% | 4 |
| 1 | **`nettcr_2_2`** | `multiscale_cnn_dense` | 1,850,580 | 0.6229 | 0.5286 | +0.0943 | 0.501 | 0.907 | 75.97% | 72.64% | 1 |
| 2 | **`epact`** | `dual_plm_contrastive_coembedding` | 34,308,957 | — | — | — | 0.519 | 0.979 | 58.62% | 79.78% | 0 |
| 2 | **`panpep`** | `meta_learning_ntm` | 5,932 | 0.5148 | 0.5046 | +0.0102 | 0.515 | — | 68.17% | 99.78% | 6 |
| 2 | **`titan`** | `bimodal_cross_attention` | 15,506,089 | — | — | — | 0.483 | 0.473 | 63.98% | 63.98% | 23 |
| 3 | **`sceptr`** | `tcr_only_contrastive_transformer` | 153,656 | 0.7162 | 0.5000 | +0.2162 | 0.506 | — | 49.27% | 49.27% | 6 |

*(Full machine-readable table exported to [cross_model_table.csv](cross_model_table.csv).)*

---

## 3. Input-Value Matrix (Paired Architectural Comparisons)

One core goal of this audit is determining **which TCR–pMHC input modalities genuinely encode cross-modal binding physics vs. act as low-effort training-set shortcuts**:

### 3.1 `ERGO` (`CDR3β + Peptide`) vs. `ERGO-II` (`+ CDR3α + V/J + MHC + T-Cell Type`)
- **Empirical effect:** Adding 7 extra modalities *hurt* both `IMMREP23 Seen` (`0.6548 -> 0.5949`, `-0.0599`) and `Unseen` (`0.5170 -> 0.4976`, `-0.0194`) as well as review Fingerprinting `pAUC_0.1` (`0.527 -> 0.491`).
- **Weight-space explanation:** In `ERGO-II`'s fusion matrix `hidden_layer2.weight`, auxiliary categorical slices (`Vα, Vβ, Jα, Jβ, MHC, T-cell type`) absorb **`53.90%`** of Frobenius energy and `peptide` absorbs **`39.40%`**, squeezing `CDR3β + CDR3α` down to **`6.70%` Frobenius MER and `1.30%` linear readout energy** (CMII drops `0.981 -> 0.691`). Worse, **`mhc_allele` alone captures `49.05%` of linear readout** and the 1D `tcell_type` indicator hits **`49.38x`** per-dim density (`183.8x` readout-weighted). Because `36.0%` of `V` rows and `23.6%` of `J` rows are identically zero, rare alleles silently collapse to zero vectors against universally negative hidden biases (`30/30` negative).
- **Verdict:** Unregularized concatenation of low-cardinality categorical metadata (`MHC`, `V/J`, `T-cell type`) alongside high-dimensional `CDR3` sequences creates a catastrophic shortcut trap. Auxiliary features must be **gated, residualized, or normalized per modality**—never raw-concatenated into an unconstrained MLP.

### 3.2 `NetTCR-2.2` (`CDR1/2/3 αβ + Peptide`, 20-Fold CNN Ensemble)
- **Weight-space breakdown:** Even with full paired `CDR1/2/3 αβ` chains, `peptide` (`slice_0`) takes **`42.16%`** of dense projection energy and **`72.64%`** of composed `dense_out @ dense_hidden` linear readout via a single DC-like viral-prior mode (`|cos(u1, w_out)| = 0.7105`, conserved at `0.955` across folds). Germline `CDR1/2` takes `33.85%` MER while hypervariable `CDR3α+β` gets `24.03%` MER and only **`7.53%`** of composed linear readout.
- **Counterfactual weight-space proof:** Projecting out just **1 singular vector (`SV0`)** from `ensemble.dense_hidden.weight[:, 0:80]` slashes composed `pep` readout from `72.64% -> 15.25%` and **triples `CDR3α+β` linear readout (`7.53% -> 23.33%`)**.
- **Ensemble audit:** The published 20-fold pan ensemble suffers half-rank collapse (`erank = 9.023`), with 10 near-duplicate pairs (`cos = 0.9745–1.000`) and bit-identical weights at slots 3 & 16—halving true epistemic diversity.

### 3.3 `TITAN` (`SMILES + Bimodal Cross-Attention`) vs. AA-Sequence Models
- **Weight-space explanation of lowest Fingerprinting score (`0.483`):** Atomic SMILES tokenization expands the epitope vocabulary to 571 tokens—**`458/571` (`80.2%`) of which have identically zero embedding rows**! Downstream, `tcr_conv2` is **`100%` dead (`norm = 2.9e-39`)**, `tcr_conv1` collapses to a **single filter (#392, `erank = 1.0`)**, **all 16 context-attention projections are dead or rank `1.00–1.74`**, and `dense_0` has `82.1%` dead columns and `50.8%` dead rows. As a result, `SMILES` conv1 captures `35.71%` MER (`63.98%` total SMILES vs `36.02%` TCR, `CMII = 0.473`) while single-AA mutant sensitivity is structurally annihilated.
- **Verdict:** Character-level SMILES representation without massive pretraining causes catastrophic token sparsity and cross-attention collapse on peptide epitopes; amino-acid / PLM representations are strictly superior.

### 3.4 `EPACT` (`Dual-PLM Contrastive`) vs. `PanPep` (`NTM 3-Basis`) vs. `SCEPTR` (`TCR-Only Transformer`)
- **`EPACT`** (`Fingerprinting pAUC_0.1 = 0.519`, 2nd highest): Pretrained PLM backbones preserve rich fine-grained features (`erank = 244–309` in most projector layers), **but** the contrastive bottleneck `tcr_projector.3` (`erank = 125.0`) locks `97.62%` of its top-10 subspace onto `epi_projector.3`, collapsing the cross-stream bilinear map to **10 discrete viral-anchor modes (`erank = 7.77`, `top10 = 99.87%`)**, while `clf.3 @ clf.0` cancels `pMHC` (`cos = -0.9072`). Crucially, **this bottleneck sits entirely in lightweight linear heads (`~0.76%` params each)**—making `EPACT` an ideal Day-2 `spectral_whitening` target!
- **`PanPep`** (`Seen 0.5148 -> Unseen 0.5046`): Despite a clever zero-shot NTM meta-learning design, its `(3, 1418)` memory bank collapsed to rank `1.0091` dominated by a `4.5x` concatenation-boundary artifact in `Vt[0]`. Spectral whitening/re-weighting to unmask `Vt[1], Vt[2]` directly tests whether suppressed clean representations can be rescued without retraining.
- **`SCEPTR`** (`Seen 0.7162 -> Unseen 0.5000`, largest gap `+0.2162`): Serves as our **rigorous theoretical negative control**. Because it has zero epitope encoder, unseen-epitope retrieval is mathematically bounded at `0.5000` regardless of patching. Within its TCR encoder, `cdr_compartment` (`6` cols = `0.25%` params) absorbs `49.27%` of initial projection energy (`70.82%` in germline `CDR1/2`), making it a clean testbed for checking whether down-weighting germline dominance sharpens **seen-epitope / TCR-generalization** retrieval without expecting unseen-epitope magic.

---

## 4. Shortcut–Generalization Analysis & Design Principles for a New TCR–pMHC Model

Across all 7 audited checkpoints, **weight-space structure explains why the `Seen -> Unseen` cliff occurs universally—even when naive diagnostics look healthy**:

1. **Composed Readout Alignment (`W_out @ W_fusion`) Beats Single-Layer CMII:** Both `ERGO` (`CMII = 0.981`) and `EPACT` (`CMII = 0.979`) appear balanced at the hidden layer, yet composing `W_out @ W_fusion` exposes **`79.8%–81.7%` single-modality readout dominance** with **destructive cancellation (`cos = -0.80` to `-0.91`)** of the opposing modality. **Design rule:** Audit and regularize *end-to-end composed modality Jacobians*, not just first-layer norms.
2. **Modality-Balanced Bottlenecks Prevent Categorical Hijacking:** Whenever low-dimensional categorical inputs (`MHC`, `V/J`, `T-cell type`, `CDR compartment`) are concatenated directly with sequence embeddings (`ERGO-II`, `SCEPTR`), SGD routes gradient through the low-entropy shortcuts first, starving `CDR3α/β` (`1.30%` readout in `ERGO-II`). **Design rule:** Apply per-modality LayerNorm + explicit bilinear/cross-attention gating with modality dropout (e.g., drop `MHC`/`V/J` 50% of steps) so `CDR3α/β ↔ peptide` carries primary interaction capacity.
3. **Spectral Regularization of Contrastive Projectors:** Contrastive objectives trained on power-law viral epitope datasets (e.g., `GILGFVFTL`, `NLVPMVATV`, `GLCTLVAML`) collapse dual-PLM projectors into a `~10`-mode viral-anchor subspace (`EPACT` `erank = 7.77`). **Design rule:** Add spectral whitening / covariance decorrelation (VICReg / Barlow-style off-diagonal penalty) on projector heads to preserve smooth single-AA mutant geometry.
4. **Avoid Unpretrained High-Sparsity Tokenizers & Concatenation Boundaries:** `TITAN` (`80.2%` dead SMILES rows) and `PanPep` (`4.5x` concatenation-boundary spike in `Vt[0]`) show how input representation artifacts permanently hijack capacity in small-data TCR–pMHC regimes.

---

## 5. Ranked Day-2 Surgical Patching Queue (`audits/day2_patch_queue.json`)

All **21 verified shortcut targets** (3 per model, 100% canonical tensor names, verified bounds & metrics at `tol <= 1e-3`) are queued in strict Tier order for Day 2 ([plan_idea_b_wsp_patching.md](../plan_idea_b_wsp_patching.md)):

| Rank | Tier | Model | Target Tensor | Modality Slice | Primitive | Est. Param % | Confidence |
|:---:|:---:|---|---|---|---|---:|:---:|
| 1 | 1 | `ergo` | `hidden_layer.weight` | `peptide` | `orthogonal_projection` | 0.06% | high |
| 2 | 1 | `ergo` | `output_layer.weight` | *(full tensor)* | `orthogonal_projection` | 0.01% | high |
| 3 | 1 | `ergo` | `pep_lstm.weight_ih_l1` | `row_slice_2` | `spectral_whitening` | 3.81% | medium |
| 4 | 1 | `ergo_ii` | `hidden_layer2.weight` | `peptide` | `orthogonal_projection` | 0.37% | high |
| 5 | 1 | `ergo_ii` | `hidden_layer2.weight` | `mhc_allele` | `orthogonal_projection` | 0.04% | high |
| 6 | 1 | `ergo_ii` | `hidden_layer2.weight` | *(full tensor)* | `channel_rebalance` | 0.71% | high |
| 7 | 1 | `nettcr_2_2` | `ensemble.dense_hidden.weight` | `pep` | `orthogonal_projection` | 5.53% | high |
| 8 | 1 | `nettcr_2_2` | `ensemble.dense_hidden.weight` | *(full tensor)* | `channel_rebalance` | 16.60% | high |
| 9 | 1 | `nettcr_2_2` | `t.0.v.1.conv.pep.k9.weight` | *(full tensor)* | `component_prune_or_temp` | 0.05% | medium |
| 10 | 2 | `epact` | `tcr_projector.3.weight` | *(full tensor)* | `spectral_whitening` | 0.76% | high |
| 11 | 2 | `epact` | `clf.0.weight` | `tcr_coembedding` | `spectral_whitening` | 0.76% | high |
| 12 | 2 | `epact` | `epi_projector.3.weight` | *(full tensor)* | `spectral_whitening` | 0.76% | high |
| 13 | 2 | `panpep` | `ntm.content_memory` | *(full tensor)* | `spectral_whitening` | 71.71% | high |
| 14 | 2 | `panpep` | `ntm.basis_2.linear_out_grouped.weight` | `boundary` | `channel_rebalance` | 1.08% | high |
| 15 | 2 | `panpep` | `net.vars.8` | *(full tensor)* | `channel_rebalance` | 0.54% | medium |
| 16 | 2 | `titan` | `dense_layers.dense_0.projection.weight` | `epitope_smiles_conv1` | `orthogonal_projection` | 6.76% | high |
| 17 | 2 | `titan` | `context_attention_ligand_layers.context_attention_ligand_1.context_projection.projection.weight` | *(full tensor)* | `component_prune_or_temp` | 0.85% | high |
| 18 | 2 | `titan` | `dense_layers.dense_0.projection.weight` | `tcr_blosum_raw` | `spectral_whitening` | 0.34% | high |
| 19 | 3 | `sceptr` | `_self_attention_stack._initial_projector.weight` | `cdr_compartment` | `channel_rebalance` | 0.25% | high |
| 20 | 3 | `sceptr` | `_self_attention_stack._standard_stack._self_attention_stack.layers.0.self_attn.in_proj_weight` | `Q` | `component_prune_or_temp` | 2.67% | high |
| 21 | 3 | `sceptr` | `_self_attention_stack._standard_stack._self_attention_stack.layers.0.self_attn.out_proj.weight` | *(full tensor)* | `spectral_whitening` | 2.67% | medium |

See full machine-readable patch specifications (including exact `cols`/`rows`/`svd_components`/`filters` and hyperparameter sweep grids) in [day2_patch_queue.json](day2_patch_queue.json).
