# Day 2 (Idea B) — Baseline Pretrained vs. WSP-Edited vs. Matched Controls

> **Primary Evaluation:** Locked 14-Epitope IMMREP23 Test Split (`9 Seen` = 1,732 pairs, `5 Unseen` = 760 pairs; zero hyperparameter selection leakage).  
> **Controls:** 5-seed Random-Subspace Control (`seeds = [101, 202, 303, 404, 505]`) and Uniform L2 Shrinkage Control, both matched to exact Frobenius perturbation norm `||Delta W||_F` (`err < 1e-4`).  
> **Uncertainty:** 1,000-resample class-stratified paired bootstrap 95% CIs (`seed = 20261202`).

| Model | Tier | Eff. Subspace DoF % (Raw Slice %) | Locked Seen pAUC (Base → Edit, Δ) | Locked Unseen pAUC (Base → Edit, Δ) [95% CI] | Random Control Unseen (Δ) | Shrinkage Control Unseen (Δ) | Full-20 Unseen* (Base → Edit) | Beats Random Control? |
|---|:---:|---:|---|---|---|---|---|---|
| `ergo` | 1 | `0.0608%` (`3.82%`) | `0.6510 → 0.6487` (`-0.0023`) | `0.5299 → 0.5301` (`+0.0002`) `[-0.0156, +0.0178]` | `0.5337±0.0064` (`+0.0038`) | `0.5302` (`+0.0003`) | `0.5170 → 0.5180` (`+0.0010`) | No |
| `ergo_ii` | 1 | `0.0650%` (`0.37%`) | `0.5720 → 0.5474` (`-0.0246`) | `0.5021 → 0.4985` (`-0.0036`) `[-0.0197, +0.0052]` | `0.5028±0.0008` (`+0.0007`) | `0.5037` (`+0.0015`) | `0.4976 → 0.4951` (`-0.0025`) | No |
| `nettcr_2_2` | 1 | `0.0002%` (`0.05%`) | `0.6021 → 0.6021` (`+0.0000`) | `0.5204 → 0.5204` (`+0.0000`) `[+0.0000, +0.0000]` | `0.5207±0.0009` (`+0.0004`) | `0.5219` (`+0.0015`) | `0.5286 → 0.5286` (`+0.0000`) | No |
| `epact` | 2 | `0.0296%` (`0.76%`) | `0.6612 → 0.6615` (`+0.0003`) | `0.5031 → 0.5066` (`+0.0035`) `[-0.0069, +0.0098]` | `0.5037±0.0017` (`+0.0006`) | `0.5052` (`+0.0022`) | `0.5000 → 0.5028` (`+0.0028`) | Marginally (ns) |
| `epact_sim` | 2 | `0.0591%` (`1.53%`) | `0.6476 → 0.6487` (`+0.0011`) | `0.5114 → 0.5109` (`-0.0006`) `[-0.0195, +0.0166]` | `0.5138±0.0063` (`+0.0024`) | `0.5125` (`+0.0011`) | `0.5061 → 0.5067` (`+0.0006`) | No |
| `panpep` | 2 | `0.0337%` (`1.08%`) | `0.5078 → 0.5061` (`-0.0017`) | `0.4972 → 0.5026` (`+0.0054`) `[-0.0046, +0.0186]` | `0.5039±0.0083` (`+0.0067`) | `0.5026` (`+0.0054`) | `0.5046 → 0.5067` (`+0.0020`) | No |
| `titan` | 2 | `0.0401%` (`0.34%`) | `0.5826 → 0.5845` (`+0.0019`) | `0.5219 → 0.5257` (`+0.0038`) `[-0.0094, +0.0129]` | `0.5223±0.0016` (`+0.0004`) | `0.5290` (`+0.0071`) | `0.5197 → 0.5226` (`+0.0029`) | Marginally (ns) |
| `sceptr` | 3 | `0.4002%` (`2.67%`) | `0.7388 → 0.7392` (`+0.0005`) | `0.5000 → 0.5000` (`+0.0000`) `[+0.0000, +0.0000]` | `0.5000±0.0000` (`+0.0000`) | `0.5000` (`+0.0000`) | `0.5000 → 0.5000` (`+0.0000`) | Neg.Ctrl (Unseen=0.500; Seen: Margin+) |

*\*Full-20 IMMREP23 includes the 6 calibration epitopes used for hyperparameter selection and is reported solely for apples-to-apples comparison against Day-1 `baseline_scores/summary.json`.*

## NetTCR-2.2 Dedicated Fold-Deduplication Ablation (Locked-14 Test)

| Ablation | Folds Kept | Locked Seen (Δ) | Locked Unseen (Δ) | Across-Fold Epistemic Std (Base → Dedup) | Bit-Identical Pair (3,16) Max Diff |
|---|:---:|---|---|---|---:|
| `ablation_dedup_exact_3_16` | 19 / 20 | `0.6045` (`+0.0024`) | `0.5229` (`+0.0025`) | `0.08328 → 0.08327` | `0.00e+00` |
| `ablation_dedup_10_unique_pairs` | 10 / 20 | `0.6027` (`+0.0007`) | `0.5291` (`+0.0088`) | `0.08328 → 0.08297` | `0.00e+00` |
