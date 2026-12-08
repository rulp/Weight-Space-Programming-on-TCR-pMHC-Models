# Idea C — Master Comparison Table (Locked-14 IMMREP23 Evaluation)

> **Primary Unbiased Metric:** Locked-14 IMMREP23 (`9 Seen` = 1,732 pairs, `5 Unseen` = 760 pairs; single evaluation pass, zero selection leakage).  
> **Uncertainty:** 1,000-resample class-stratified paired bootstrap 95% CIs (`seed = 20261202`), identical to Idea B Phase 4.  
> **Best Legacy Unseen Baseline:** `ERGO` (`0.5299`). Variant 3B skipped per plan instruction.

| System | Split | Seeds | Locked Seen pAUC₀.₁ [95% CI] | Locked Unseen pAUC₀.₁ [95% CI] | Δ Unseen vs Best Legacy | Full-20 Unseen* | WSP Audit (`erank` / Signs / Drift) |
|---|---|:---:|---|---|---:|---:|---|
| Regime 1: Pure Zero-Shot WSP (0 steps) | `zeroshot` | 1 | `0.5027` `[0.4885, 0.5226]` | `0.5177` `[0.4918, 0.5567]` | `-0.0122` | `0.5064` | er=4.4679, 5/5, d=0.0 |
| Regime 1: Cal-3 Scalar WSP (0 steps) | `zeroshot_cal3` | 1 | `0.5024` `[0.4883, 0.5213]` | `0.5211` `[0.4931, 0.5588]` | `-0.0088` | `0.5088` | er=4.4679, 5/5, d=0.08691 |
| Control A: Random-Init Bilinear (0 steps) | `zeroshot` | 5 | `0.5066` `[0.4989, 0.5204]` | `0.5105` `[0.4989, 0.5284]` | `-0.0194` | `0.5078` | er=3.3145, 1/5, d=1.21492 |
| Control B: Shuffled-Biophysics (0 steps) | `zeroshot` | 5 | `0.5071` `[0.5012, 0.5175]` | `0.5020` `[0.4925, 0.5180]` | `-0.0279` | `0.5016` | er=5.9567, 4/5, d=1.33254 |
| Regime 2: WSP Warm-Start (std) | `std` | 5 | `0.4958` `[0.4890, 0.5088]` | `0.5169` `[0.4993, 0.5432]` | `-0.0129` | `0.5087` | er=4.0867, 5/5, d=0.40008 |
| Regime 3A: Frozen WSP + Resid (std) | `std` | 5 | `0.4975` `[0.4901, 0.5129]` | `0.4965` `[0.4871, 0.5153]` | `-0.0335` | `0.5012` | er=4.4679, 5/5, d=0.0 |
| Control A: Rand-Init Bilinear (std) | `std` | 5 | `0.5064` `[0.4994, 0.5188]` | `0.5024` `[0.4932, 0.5189]` | `-0.0274` | `0.5024` | er=3.3145, 1/5, d=1.21492 |
| Control B: Shuffled-Biophys (std) | `std` | 5 | `0.5087` `[0.5019, 0.5228]` | `0.5083` `[0.4964, 0.5262]` | `-0.0216` | `0.5105` | er=4.4671, 3/5, d=1.61251 |
| Control C: Concat-MLP (std) | `std` | 5 | `0.5017` `[0.4946, 0.5145]` | `0.4983` `[0.4891, 0.5135]` | `-0.0316` | `0.4985` | er=40.9151 |
| Regime 2: WSP Warm-Start (strict20) | `strict` | 5 | `0.4945` `[0.4871, 0.5096]` | `0.5054` `[0.4886, 0.5386]` | `-0.0245` | `0.5037` | er=4.0341, 5/5, d=0.43506 |
| Regime 3A: Frozen WSP + Resid (strict20) | `strict` | 5 | `0.4964` `[0.4903, 0.5092]` | `0.5054` `[0.4892, 0.5305]` | `-0.0245` | `0.5016` | er=4.4679, 5/5, d=0.0 |
| Control A: Rand-Init Bilinear (strict20) | `strict` | 5 | `0.5035` `[0.4983, 0.5146]` | `0.5104` `[0.4985, 0.5286]` | `-0.0195` | `0.5106` | er=3.3145, 1/5, d=1.21492 |
| Control B: Shuffled-Biophys (strict20) | `strict` | 5 | `0.5057` `[0.5005, 0.5172]` | `0.5058` `[0.4957, 0.5228]` | `-0.0241` | `0.5042` | er=5.2428, 2/5, d=1.64982 |
| Control C: Concat-MLP (strict20) | `strict` | 5 | `0.4950` `[0.4907, 0.5028]` | `0.5108` `[0.4994, 0.5282]` | `-0.0191` | `0.5101` | er=41.4609 |
| Legacy: ERGO (T1) | `pretrained` | 1 | `0.6510` `[0.6258, 0.6814]` | `0.5299` `[0.5018, 0.5632]` | `+0.0000` | `0.5170` | — |
| Legacy: ERGO-II (T1) | `pretrained` | 1 | `0.5720` `[0.5566, 0.5918]` | `0.5021` `[0.4824, 0.5353]` | `-0.0278` | `0.4976` | — |
| Legacy: NetTCR-2.2 (T1) | `pretrained` | 1 | `0.6021` `[0.5809, 0.6322]` | `0.5204` `[0.5025, 0.5624]` | `-0.0095` | `0.5286` | — |
| Legacy: EPACT-clf (T2) | `pretrained` | 1 | `0.6612` `[0.6316, 0.6973]` | `0.5031` `[0.4900, 0.5263]` | `-0.0268` | `0.5000` | — |
| Legacy: EPACT-sim (T2) | `pretrained` | 1 | `0.6476` `[0.6184, 0.6829]` | `0.5114` `[0.4956, 0.5409]` | `-0.0185` | `0.5061` | — |
| Legacy: PanPep (T2) | `pretrained` | 1 | `0.5078` `[0.4937, 0.5269]` | `0.4972` `[0.4801, 0.5276]` | `-0.0327` | `0.5046` | — |
| Legacy: TITAN (T2) | `pretrained` | 1 | `0.5826` `[0.5605, 0.6103]` | `0.5219` `[0.5013, 0.5532]` | `-0.0080` | `0.5197` | — |
| Legacy: SCEPTR (T3 Ctrl) | `pretrained` | 1 | `0.7388` `[0.7084, 0.7715]` | `0.5000` `[0.5000, 0.5000]` | `-0.0299` | `0.5000` | — |

*\*Full-20 Unseen includes the 2 calibration unseen epitopes used in `Cal-6` and is shown for reference only.*

## Key Paired Bootstrap Contrasts (Locked-14 Unseen)

| Contrast (A − B) | Δ Unseen | 95% Paired CI | Two-Sided p | Sig (p<0.05)? |
|---|---:|---|---:|:---:|
| `Regime1_PureZeroShot` vs `ControlA_RandomInit_zeroshot` | `+0.0072` | `[-0.0204, +0.0446]` | `0.6620` | No |
| `Regime1_PureZeroShot` vs `ControlB_ShuffledBiophys_zeroshot` | `+0.0157` | `[-0.0152, +0.0556]` | `0.3900` | No |
| `Regime1_PureZeroShot` vs `legacy_ergo` | `-0.0122` | `[-0.0559, +0.0381]` | `0.5940` | No |
| `Regime1_Cal3Scalar` vs `ControlA_RandomInit_zeroshot` | `+0.0106` | `[-0.0199, +0.0471]` | `0.5740` | No |
| `Regime1_Cal3Scalar` vs `ControlB_ShuffledBiophys_zeroshot` | `+0.0191` | `[-0.0138, +0.0581]` | `0.3140` | No |
| `Regime1_Cal3Scalar` vs `legacy_ergo` | `-0.0088` | `[-0.0539, +0.0374]` | `0.6840` | No |
| `Regime2_std` vs `ControlA_RandomInit_std` | `+0.0145` | `[-0.0065, +0.0387]` | `0.1920` | No |
| `Regime2_std` vs `ControlB_ShuffledBiophys_std` | `+0.0087` | `[-0.0113, +0.0326]` | `0.3980` | No |
| `Regime2_std` vs `ControlC_ConcatMLP_std` | `+0.0187` | `[-0.0016, +0.0423]` | `0.0740` | No |
| `Regime2_std` vs `legacy_ergo` | `-0.0129` | `[-0.0501, +0.0256]` | `0.5220` | No |
| `Regime2_strict` vs `ControlA_RandomInit_strict` | `-0.0050` | `[-0.0258, +0.0245]` | `0.7300` | No |
| `Regime2_strict` vs `ControlB_ShuffledBiophys_strict` | `-0.0003` | `[-0.0181, +0.0268]` | `0.9980` | No |
| `Regime2_strict` vs `ControlC_ConcatMLP_strict` | `-0.0054` | `[-0.0272, +0.0223]` | `0.7220` | No |
| `Regime2_strict` vs `legacy_ergo` | `-0.0245` | `[-0.0601, +0.0177]` | `0.2500` | No |
| `Regime3A_std` vs `ControlA_RandomInit_std` | `-0.0060` | `[-0.0223, +0.0112]` | `0.4320` | No |
| `Regime3A_std` vs `ControlB_ShuffledBiophys_std` | `-0.0118` | `[-0.0282, +0.0049]` | `0.1840` | No |
| `Regime3A_std` vs `ControlC_ConcatMLP_std` | `-0.0018` | `[-0.0171, +0.0145]` | `0.8740` | No |
| `Regime3A_std` vs `legacy_ergo` | `-0.0335` | `[-0.0658, -0.0038]` | `0.0260` | **YES** |
| `Regime3A_strict` vs `ControlA_RandomInit_strict` | `-0.0050` | `[-0.0257, +0.0181]` | `0.6160` | No |
| `Regime3A_strict` vs `ControlB_ShuffledBiophys_strict` | `-0.0004` | `[-0.0206, +0.0215]` | `0.9160` | No |
| `Regime3A_strict` vs `ControlC_ConcatMLP_strict` | `-0.0054` | `[-0.0278, +0.0170]` | `0.5920` | No |
| `Regime3A_strict` vs `legacy_ergo` | `-0.0245` | `[-0.0606, +0.0106]` | `0.1620` | No |
| `ControlA_RandomInit_std` vs `ControlC_ConcatMLP_std` | `+0.0042` | `[-0.0085, +0.0189]` | `0.4800` | No |
| `ControlA_RandomInit_strict` vs `ControlC_ConcatMLP_strict` | `-0.0004` | `[-0.0187, +0.0195]` | `0.9740` | No |
