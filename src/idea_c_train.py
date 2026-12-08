#!/usr/bin/env python3
"""Phase 3: Train Regimes 2 & 3A and Matched Controls A, B, C (5 seeds each; Variant 3B skipped).
- Strictly selects hyperparameters & early-stopping checkpoints ONLY on Cal-6 (Locked-14 untouched).
- Logs continuous per-epoch WSP audit monitor to results_idea_c/training_wsp_audit.json.
- Exports Day-1 compatible checkpoints to exports/idea_c_*/ and all seed weights to checkpoints_idea_c/.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from idea_c_compile import PRIOR_JSON, load_compiled_model
from idea_c_model import (
    ConcatMLPBaseline,
    GlassBoxResidual3A,
    GlassBoxTCRpMHC,
    compute_wsp_audit_metrics,
    export_wsp_checkpoint,
)
from verify_idea_c_prior import eval_cal6_grouped_pauc


CKPT_DIR = ROOT / "checkpoints_idea_c"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = ROOT / "results_idea_c"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = ROOT / "exports"

SEEDS = [101, 202, 303, 404, 505]
EPOCHS = 25
BATCH_BLOCKS = 256  # 256 positive blocks x 6 rows = 1,536 examples per step
LAMBDA_RANK = 1.0
MARGIN = 0.5
LAMBDA_SPEC = 0.05


def load_npz_tensors(path: Path) -> Dict[str, torch.Tensor]:
    d = np.load(path)
    out = {
        "phi_tcr": torch.from_numpy(d["phi_tcr"]),
        "mask_tcr": torch.from_numpy(d["mask_tcr"]),
        "phi_pep": torch.from_numpy(d["phi_pep"]),
        "mask_pep": torch.from_numpy(d["mask_pep"]),
        "phi_mhc": torch.from_numpy(d["phi_mhc"]),
        "mask_mhc": torch.from_numpy(d["mask_mhc"]),
        "mj_cdr3_pep": torch.from_numpy(d["mj_cdr3_pep"]),
        "labels": torch.from_numpy(d["labels"]),
    }
    if "inv_ep_weight" in d.files:
        out["inv_ep_weight"] = torch.from_numpy(d["inv_ep_weight"])
    return out


def make_random_init_bilinear(ref_wsp: GlassBoxTCRpMHC, seed: int) -> GlassBoxTCRpMHC:
    """Control A: Identical GlassBoxTCRpMHC with Frobenius-matched random Gaussian initialization."""
    g = torch.Generator().manual_seed(seed)
    m = GlassBoxTCRpMHC(
        init_w_cdr3=float(ref_wsp.w_cdr3.item()),
        init_w_mhc=float(ref_wsp.w_mhc.item()),
        init_eta_mj=float(ref_wsp.eta_mj.item()),
    )
    with torch.no_grad():
        for name in ("G_cdr3_pep", "G_cdr12_mhc", "G_anc", "C_cdr3", "C_mhc", "C_anc"):
            ref_t = getattr(ref_wsp, name).detach()
            r = torch.randn(ref_t.shape, generator=g, dtype=ref_t.dtype)
            if name.startswith("G_"):
                r = r.abs()  # non-negative spatial contact map matching scale
                if name == "G_anc":
                    r = r * m.anc_pocket_mask
            if name.startswith("C_"):
                r = 0.5 * (r + r.t())
            # Exact Frobenius norm match to ref_t
            ref_norm = float(torch.linalg.norm(ref_t).item())
            r_norm = float(torch.linalg.norm(r).item())
            if r_norm > 1e-12:
                r = r * (ref_norm / r_norm)
            getattr(m, name).copy_(r)
    return m


def make_shuffled_biophys_bilinear(ref_wsp: GlassBoxTCRpMHC, seed: int) -> GlassBoxTCRpMHC:
    """Control B: Exact Frobenius-matched shuffled-biophysics control (randomly permuted rows/cols of G & C)."""
    rng = np.random.default_rng(seed)
    m = copy.deepcopy(ref_wsp)
    with torch.no_grad():
        for name in ("G_cdr3_pep", "G_cdr12_mhc"):
            arr = getattr(m, name).cpu().numpy().copy()
            flat = arr.ravel()
            rng.shuffle(flat)
            getattr(m, name).copy_(torch.from_numpy(flat.reshape(arr.shape)))
        # Shuffle C_cdr3, C_mhc, C_anc symmetrically by permuting channels + random sign flips preserving Frobenius norm
        for name in ("C_cdr3", "C_mhc", "C_anc"):
            arr = getattr(m, name).cpu().numpy().copy()
            perm = rng.permutation(arr.shape[0])
            signs = rng.choice([-1.0, 1.0], size=arr.shape[0]).astype(np.float32)
            # Symmetric permutation + sign destruction (breaks physical sign rules while preserving spectrum & Frob norm)
            shuf = arr[np.ix_(perm, perm)] * np.outer(signs, signs)
            # Also flip global sign on half of channels randomly so diag signs are destroyed
            diag_flips = rng.choice([-1.0, 1.0], size=arr.shape[0]).astype(np.float32)
            np.fill_diagonal(shuf, np.diag(shuf) * diag_flips)
            shuf = 0.5 * (shuf + shuf.T)
            # Exact Frobenius norm match
            ref_norm = float(np.linalg.norm(arr))
            cur_norm = float(np.linalg.norm(shuf))
            if cur_norm > 1e-12:
                shuf *= ref_norm / cur_norm
            getattr(m, name).copy_(torch.from_numpy(shuf.astype(np.float32)))
    return m


@torch.no_grad()
def predict_model(model: nn.Module, tensors: Dict[str, torch.Tensor], batch_size: int = 2048) -> np.ndarray:
    model.eval()
    N = tensors["phi_tcr"].shape[0]
    preds = np.empty(N, dtype=np.float64)
    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        s = model(
            tensors["phi_tcr"][st:ed],
            tensors["mask_tcr"][st:ed],
            tensors["phi_pep"][st:ed],
            tensors["mask_pep"][st:ed],
            tensors["phi_mhc"][st:ed],
            tensors["mask_mhc"][st:ed],
            mj_cdr3_pep=tensors["mj_cdr3_pep"][st:ed],
        )
        preds[st:ed] = s.cpu().numpy()
    return preds


def train_one_model(
    model: nn.Module,
    train_data: Dict[str, torch.Tensor],
    cal_data: Dict[str, torch.Tensor],
    df_cal: pd.DataFrame,
    seed: int,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    lambda_prior: float = 0.0,
    prior_state: Optional[Dict[str, torch.Tensor]] = None,
    ref_wsp_state: Optional[Dict[str, torch.Tensor]] = None,
    use_spectral: bool = True,
    epochs: int = EPOCHS,
    log_every_epoch: bool = False,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Train with inverse-epitope-weighted BCE + within-epitope MarginRank + prior anchor + spectral anti-collapse."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    N = train_data["labels"].shape[0]
    assert N % 6 == 0
    n_blocks = N // 6

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    pos_weight = torch.tensor(5.0, dtype=torch.float32)  # 1:5 class ratio balanced to 1:1
    bce_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    best_obj = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_cal = None
    audit_traj = []

    # Epoch 0 baseline on Cal-6
    cal_preds0 = predict_model(model, cal_data)
    cal0 = eval_cal6_grouped_pauc(cal_preds0, df_cal)
    obj0 = 0.5 * cal0["cal_unseen_pauc01"] + 0.5 * cal0["cal_seen_pauc01"]
    best_obj = obj0
    best_cal = cal0
    if log_every_epoch:
        audit_traj.append({
            "epoch": 0,
            "cal_seen": round(cal0["cal_seen_pauc01"], 5),
            "cal_unseen": round(cal0["cal_unseen_pauc01"], 5),
            "cal_obj": round(obj0, 5),
            "wsp_audit": compute_wsp_audit_metrics(model, ref_wsp_state=ref_wsp_state),
        })

    for ep in range(1, epochs + 1):
        model.train()
        perm_blocks = rng.permutation(n_blocks)
        ep_loss = 0.0
        n_steps = 0

        for st in range(0, n_blocks, BATCH_BLOCKS):
            blk = perm_blocks[st : st + BATCH_BLOCKS]
            B_blk = len(blk)
            # Gather 6 consecutive rows per block: (B_blk * 6,)
            idx = (blk[:, None] * 6 + np.arange(6)[None, :]).ravel()
            idx_t = torch.from_numpy(idx)

            logits = model(
                train_data["phi_tcr"][idx_t],
                train_data["mask_tcr"][idx_t],
                train_data["phi_pep"][idx_t],
                train_data["mask_pep"][idx_t],
                train_data["phi_mhc"][idx_t],
                train_data["mask_mhc"][idx_t],
                mj_cdr3_pep=train_data["mj_cdr3_pep"][idx_t],
            )
            y = train_data["labels"][idx_t]
            w_inv = train_data["inv_ep_weight"][idx_t]

            # 1. Inverse-epitope-frequency weighted BCE
            loss_bce = (bce_fn(logits, y) * w_inv).sum() / w_inv.sum().clamp(min=1e-8)

            # 2. Within-epitope pairwise MarginRankingLoss
            lg_blk = logits.view(B_blk, 6)
            w_blk = w_inv.view(B_blk, 6)[:, 0]  # block weight
            s_pos = lg_blk[:, 0:1]
            s_neg = lg_blk[:, 1:]
            loss_rank_blk = torch.relu(MARGIN - (s_pos - s_neg)).mean(dim=1)
            loss_rank = (loss_rank_blk * w_blk).sum() / w_blk.sum().clamp(min=1e-8)

            loss = loss_bce + LAMBDA_RANK * loss_rank

            # 3. Prior-anchor L2 regularization ||theta - theta_prior||_2^2
            if lambda_prior > 0.0 and prior_state is not None:
                l_prior = torch.tensor(0.0)
                for name, p in model.named_parameters():
                    if p.requires_grad and name in prior_state:
                        l_prior = l_prior + torch.sum((p - prior_state[name]) ** 2)
                loss = loss + lambda_prior * l_prior

            # 4. Spectral anti-collapse penalty
            if use_spectral and hasattr(model, "spectral_penalty"):
                loss = loss + LAMBDA_SPEC * model.spectral_penalty()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            # Keep spatial contact maps G non-negative in GlassBoxTCRpMHC
            if isinstance(model, GlassBoxTCRpMHC):
                with torch.no_grad():
                    model.G_cdr3_pep.clamp_(min=0.0)
                    model.G_cdr12_mhc.clamp_(min=0.0)
                    model.G_anc.clamp_(min=0.0)

            ep_loss += float(loss.item())
            n_steps += 1

        # Evaluate strictly on Cal-6 ONLY
        cal_preds = predict_model(model, cal_data)
        cal_res = eval_cal6_grouped_pauc(cal_preds, df_cal)
        obj = 0.5 * cal_res["cal_unseen_pauc01"] + 0.5 * cal_res["cal_seen_pauc01"]
        if obj > best_obj:
            best_obj = obj
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            best_cal = cal_res

        if log_every_epoch:
            audit_traj.append({
                "epoch": ep,
                "train_loss": round(ep_loss / max(n_steps, 1), 5),
                "cal_seen": round(cal_res["cal_seen_pauc01"], 5),
                "cal_unseen": round(cal_res["cal_unseen_pauc01"], 5),
                "cal_obj": round(obj, 5),
                "wsp_audit": compute_wsp_audit_metrics(model, ref_wsp_state=ref_wsp_state),
            })

    model.load_state_dict(best_state)
    final_audit = compute_wsp_audit_metrics(model, ref_wsp_state=ref_wsp_state)
    info = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_cal_seen": round(best_cal["cal_seen_pauc01"], 5),
        "best_cal_unseen": round(best_cal["cal_unseen_pauc01"], 5),
        "best_cal_all6": round(best_cal["cal_all6_pauc01"], 5),
        "best_cal_obj": round(best_obj, 5),
        "final_wsp_audit": final_audit,
    }
    if log_every_epoch:
        info["epoch_trajectory"] = audit_traj
    return model, info


def main():
    t0 = time.time()
    torch.set_num_threads(4)

    # Load Cal-6 ONLY (Locked-14 is strictly never touched in Phase 3!)
    imm = pd.read_parquet(ROOT / "data_idea_c/immrep23_standardized.parquet")
    cal_mask = imm["split"].str.startswith("cal_").values
    df_cal = imm[cal_mask].reset_index(drop=True)
    assert len(df_cal) == 992

    imm_full = load_npz_tensors(ROOT / "data_idea_c/features_immrep23.npz")
    cal_data = {k: v[cal_mask] for k, v in imm_full.items()}

    train_splits = {
        "std": load_npz_tensors(ROOT / "data_idea_c/features_vdjdb_std_deleaked.npz"),
        "strict": load_npz_tensors(ROOT / "data_idea_c/features_vdjdb_strict_all20_deleaked.npz"),
    }

    wsp_base = load_compiled_model(PRIOR_JSON)
    wsp_state = {k: v.detach().clone() for k, v in wsp_base.state_dict().items()}

    # Save zero-shot Control A (5 random-init seeds) & Control B (5 shuffled-biophysics seeds)
    for seed in SEEDS:
        ca0 = make_random_init_bilinear(wsp_base, seed)
        torch.save(ca0.state_dict(), CKPT_DIR / f"ControlA_RandomInit_zeroshot_seed{seed}.pt")
        cb0 = make_shuffled_biophys_bilinear(wsp_base, seed)
        torch.save(cb0.state_dict(), CKPT_DIR / f"ControlB_ShuffledBiophys_zeroshot_seed{seed}.pt")

    # =========================================================================
    # 1. Cal-6 Hyperparameter Selection (Seed 101 ONLY, Locked-14 untouched)
    # =========================================================================
    cal_hp_selection = {}
    selected_lambda_prior = {}
    selected_eps = {}

    for split_name, tr_data in train_splits.items():
        # Regime 2: sweep lambda_prior in {0.0, 1e-3, 1e-2, 1e-1}
        r2_sweep = []
        best_lp, best_r2_obj = 0.0, -1.0
        for lp in [0.0, 1e-3, 1e-2, 1e-1]:
            m = load_compiled_model(PRIOR_JSON)
            _, inf = train_one_model(
                m, tr_data, cal_data, df_cal, seed=101, lr=1e-2,
                lambda_prior=lp, prior_state=wsp_state, ref_wsp_state=wsp_state,
                use_spectral=True, epochs=EPOCHS, log_every_epoch=False,
            )
            r2_sweep.append({"lambda_prior": lp, **{k: inf[k] for k in ("best_epoch", "best_cal_seen", "best_cal_unseen", "best_cal_obj")}})
            if inf["best_cal_obj"] > best_r2_obj:
                best_r2_obj = inf["best_cal_obj"]
                best_lp = lp
        selected_lambda_prior[split_name] = best_lp

        # Regime 3A: sweep eps in {0.05, 0.15, 0.30, 0.50}
        r3_sweep = []
        best_eps, best_r3_obj = 0.15, -1.0
        for eps in [0.05, 0.15, 0.30, 0.50]:
            m = GlassBoxResidual3A(load_compiled_model(PRIOR_JSON), rank=4, eps=eps)
            _, inf = train_one_model(
                m, tr_data, cal_data, df_cal, seed=101, lr=5e-3, weight_decay=1e-3,
                lambda_prior=0.0, prior_state=None, ref_wsp_state=wsp_state,
                use_spectral=True, epochs=EPOCHS, log_every_epoch=False,
            )
            r3_sweep.append({"eps": eps, **{k: inf[k] for k in ("best_epoch", "best_cal_seen", "best_cal_unseen", "best_cal_obj")}})
            if inf["best_cal_obj"] > best_r3_obj:
                best_r3_obj = inf["best_cal_obj"]
                best_eps = eps
        selected_eps[split_name] = best_eps

        cal_hp_selection[split_name] = {
            "Regime2_lambda_prior_sweep": r2_sweep,
            "selected_lambda_prior": best_lp,
            "Regime3A_eps_sweep": r3_sweep,
            "selected_eps": best_eps,
        }
        print(
            f"[Cal-6 HP Select | {split_name:6s}] Regime2 best lambda_prior={best_lp} (obj={best_r2_obj:.4f}) | "
            f"Regime3A best eps={best_eps} (obj={best_r3_obj:.4f})"
        )

    # =========================================================================
    # 2. Full 5-Seed Training Across Regimes 2, 3A, and Controls A, B, C
    # =========================================================================
    all_audit_logs = {
        "schema_version": "1.0",
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "cal6_hyperparameter_selection": cal_hp_selection,
        "runs": {},
    }

    for split_name, tr_data in train_splits.items():
        lp = selected_lambda_prior[split_name]
        eps = selected_eps[split_name]

        configs = [
            (f"Regime2_{split_name}", "regime2"),
            (f"Regime3A_{split_name}", "regime3a"),
            (f"ControlA_RandomInit_{split_name}", "control_a"),
            (f"ControlB_ShuffledBiophys_{split_name}", "control_b"),
            (f"ControlC_ConcatMLP_{split_name}", "control_c"),
        ]

        for run_id, kind in configs:
            t_run = time.time()
            seed_infos = []
            for seed in SEEDS:
                log_traj = (seed == SEEDS[0])
                if kind == "regime2":
                    model = load_compiled_model(PRIOR_JSON)
                    model, inf = train_one_model(
                        model, tr_data, cal_data, df_cal, seed=seed, lr=1e-2,
                        lambda_prior=lp, prior_state=wsp_state, ref_wsp_state=wsp_state,
                        use_spectral=True, epochs=EPOCHS, log_every_epoch=log_traj,
                    )
                elif kind == "regime3a":
                    model = GlassBoxResidual3A(load_compiled_model(PRIOR_JSON), rank=4, eps=eps)
                    model, inf = train_one_model(
                        model, tr_data, cal_data, df_cal, seed=seed, lr=5e-3, weight_decay=1e-3,
                        lambda_prior=0.0, prior_state=None, ref_wsp_state=wsp_state,
                        use_spectral=True, epochs=EPOCHS, log_every_epoch=log_traj,
                    )
                elif kind == "control_a":
                    model = make_random_init_bilinear(wsp_base, seed)
                    model, inf = train_one_model(
                        model, tr_data, cal_data, df_cal, seed=seed, lr=1e-2,
                        lambda_prior=0.0, prior_state=None, ref_wsp_state=wsp_state,
                        use_spectral=True, epochs=EPOCHS, log_every_epoch=log_traj,
                    )
                elif kind == "control_b":
                    model = make_shuffled_biophys_bilinear(wsp_base, seed)
                    shuf_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model, inf = train_one_model(
                        model, tr_data, cal_data, df_cal, seed=seed, lr=1e-2,
                        lambda_prior=lp, prior_state=shuf_state, ref_wsp_state=wsp_state,
                        use_spectral=True, epochs=EPOCHS, log_every_epoch=log_traj,
                    )
                elif kind == "control_c":
                    torch.manual_seed(seed)
                    model = ConcatMLPBaseline(hidden1=64, hidden2=32, dropout=0.1)
                    model, inf = train_one_model(
                        model, tr_data, cal_data, df_cal, seed=seed, lr=2e-3, weight_decay=1e-3,
                        lambda_prior=0.0, prior_state=None, ref_wsp_state=None,
                        use_spectral=False, epochs=EPOCHS, log_every_epoch=log_traj,
                    )
                else:
                    raise ValueError(kind)

                torch.save(model.state_dict(), CKPT_DIR / f"{run_id}_seed{seed}.pt")
                if seed == SEEDS[0]:
                    export_wsp_checkpoint(
                        model,
                        EXPORTS_DIR / f"idea_c_{run_id.lower()}",
                        model_id=f"idea_c_{run_id.lower()}",
                        extra_meta={"split": split_name, "seed": seed, "lambda_prior": lp if kind in ("regime2", "control_b") else 0.0, "eps": eps if kind == "regime3a" else None},
                    )
                seed_infos.append(inf)

            cal_seen_mean = float(np.mean([x["best_cal_seen"] for x in seed_infos]))
            cal_unseen_mean = float(np.mean([x["best_cal_unseen"] for x in seed_infos]))
            all_audit_logs["runs"][run_id] = {
                "split": split_name,
                "kind": kind,
                "selected_lambda_prior": lp if kind in ("regime2", "control_b") else 0.0,
                "selected_eps": eps if kind == "regime3a" else None,
                "cal_seen_mean": round(cal_seen_mean, 5),
                "cal_unseen_mean": round(cal_unseen_mean, 5),
                "seeds": seed_infos,
                "elapsed_sec": round(time.time() - t_run, 2),
            }
            print(
                f"  [DONE] {run_id:32s} | Cal-6 Seen={cal_seen_mean:.4f}, Unseen={cal_unseen_mean:.4f} "
                f"({time.time() - t_run:.1f}s)"
            )

    (RESULTS_DIR / "training_wsp_audit.json").write_text(json.dumps(all_audit_logs, indent=2))
    print(f"\nPhase 3 complete in {time.time() - t0:.1f}s -> {RESULTS_DIR / 'training_wsp_audit.json'}")


if __name__ == "__main__":
    main()
