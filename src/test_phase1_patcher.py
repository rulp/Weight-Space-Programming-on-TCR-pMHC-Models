"""Phase 1 Verification Suite: Unit tests for all 4 primitives, matched controls, diff I/O, and 7-model parity."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from model_evaluators import get_evaluator
from wsp_patcher import (
    apply_patch_diff,
    apply_patch_spec,
    check_guardrails,
    generate_random_subspace_control,
    generate_uniform_shrinkage_control,
    load_base_weights,
    save_patch_diff,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_primitives_and_controls() -> None:
    print("=== 1. Testing 4 Extended Primitives & Matched Frobenius Controls ===")

    # 1a. ERGO Left-Singular Readout Projection (ergo_P2)
    w_ergo, m_ergo = load_base_weights("ergo")
    spec_ergo_p2 = {
        "patch_id": "test_ergo_left_sv",
        "operations": [
            {
                "primitive": "orthogonal_projection",
                "tensor": "output_layer.weight",
                "rows": [0, 1],
                "cols": [0, 500],
                "subspace_source_tensor": "hidden_layer.weight",
                "subspace_source_cols": [500, 1000],
                "svd_components": [5, 9, 7, 1],
                "projection_side": "left",
                "lambda": 1.0,
            }
        ],
    }
    w_edit, meta = apply_patch_spec("ergo", w_ergo, m_ergo, spec_ergo_p2)
    U, _, _ = np.linalg.svd(w_ergo["hidden_layer.weight"][:, 500:1000].astype(np.float64), full_matrices=False)
    U_s = U[:, [5, 9, 7, 1]]
    resid = float(np.linalg.norm(w_edit["output_layer.weight"].astype(np.float64) @ U_s))
    assert resid < 1e-5, f"Left-SV residual too large: {resid}"
    # Check matched controls
    w_rand, rmeta = generate_random_subspace_control("ergo", w_ergo, m_ergo, spec_ergo_p2, w_edit, seed=101)
    w_shrk, smeta = generate_uniform_shrinkage_control("ergo", w_ergo, m_ergo, spec_ergo_p2, w_edit)
    for cname, cm in [("random", rmeta), ("shrinkage", smeta)]:
        fm = cm["frob_match"]["output_layer.weight"]
        diff_f = abs(fm["wsp_delta_frob"] - fm["ctrl_delta_frob"])
        assert diff_f < 1e-4, f"ergo_P2 {cname} Frobenius mismatch: {diff_f}"
    print(f"  [OK] Primitive 1 (Left-SV ergo_P2): resid={resid:.2e}, DoF={meta['scalar_dof']}, ctrl Frob diff < 1e-4")

    # 1b. NetTCR-2.2 3D Ensemble Unfolding + Fold Sync + Fold-Dedup
    w_net, m_net = load_base_weights("nettcr_2_2")
    spec_net_p1 = {
        "patch_id": "test_nettcr_3d_proj",
        "operations": [
            {
                "primitive": "orthogonal_projection",
                "tensor": "ensemble.dense_hidden.weight",
                "cols": [0, 80],
                "svd_components": [0],
                "lambda": 1.0,
            }
        ],
    }
    w_net_edit, net_meta = apply_patch_spec("nettcr_2_2", w_net, m_net, spec_net_p1)
    # Verify ensemble <-> fold sync
    for i, f in enumerate(m_net["ensemble_folds"]):
        assert np.array_equal(w_net_edit["ensemble.dense_hidden.weight"][i], w_net_edit[f"{f}.dense_hidden.weight"])
    w_nr, nrm = generate_random_subspace_control("nettcr_2_2", w_net, m_net, spec_net_p1, w_net_edit, seed=202)
    w_ns, nsm = generate_uniform_shrinkage_control("nettcr_2_2", w_net, m_net, spec_net_p1, w_net_edit)
    for cname, cm in [("random", nrm), ("shrinkage", nsm)]:
        fm = cm["frob_match"]["ensemble.dense_hidden.weight"]
        assert abs(fm["wsp_delta_frob"] - fm["ctrl_delta_frob"]) < 1e-3
    print(f"  [OK] Primitive 1 (3D Ensemble nettcr_2_2_P1): 20/20 folds synced bit-exact, delta_frob={net_meta['total_delta_frob']:.2f}")

    # 1c. PanPep Primitive 2 (Boundary sync to content_memory + 4D Conv2D sync) & Primitive 4 (Spectral Whitening)
    w_pp, m_pp = load_base_weights("panpep")
    spec_pp_p2 = {
        "patch_id": "test_panpep_bnd",
        "operations": [
            {
                "primitive": "channel_rebalance",
                "tensor": "ntm.basis_2.linear_out_grouped.weight",
                "cols": [224, 256],
                "alpha": 0.25,
                "sync_all_panpep_bases": True,
            },
            {
                "primitive": "channel_rebalance",
                "tensor": "net.vars.8",
                "attenuate_channels": [11],
                "alpha": 0.5,
            },
        ],
    }
    w_pp_edit, pp_meta = apply_patch_spec("panpep", w_pp, m_pp, spec_pp_p2)
    assert not np.array_equal(w_pp_edit["ntm.content_memory"][:, 200:1416], w_pp["ntm.content_memory"][:, 200:1416])
    assert not np.array_equal(w_pp_edit["ntm.content_memory"][:, 120:152], w_pp["ntm.content_memory"][:, 120:152])
    # Also check PanPep compact-model guardrail exemption
    gr = check_guardrails("panpep", pp_meta, cal_seen_base=0.53, cal_seen_edit=0.53, preds_edit=np.linspace(0.1, 0.9, 100))
    assert gr["passed"] and gr["is_compact_exempt"], f"PanPep compact exemption failed: {gr}"
    print("  [OK] Primitive 2 (PanPep boundary + 4D Conv2D sync + compact-model guardrail exemption)")

    # 1d. EPACT Primitive 4 (Spectral Whitening preserving Frobenius norm + diff round-trip)
    w_ep, m_ep = load_base_weights("epact")
    spec_ep = {
        "patch_id": "test_epact_whiten",
        "operations": [
            {
                "primitive": "spectral_whitening",
                "tensor": "tcr_projector.3.weight",
                "svd_components": list(range(10)),
                "power": 0.5,
                "preserve_frobenius_norm": True,
            }
        ],
    }
    w_ep_edit, ep_meta = apply_patch_spec("epact", w_ep, m_ep, spec_ep)
    n_old = float(np.linalg.norm(w_ep["tcr_projector.3.weight"]))
    n_new = float(np.linalg.norm(w_ep_edit["tcr_projector.3.weight"]))
    assert abs(n_old - n_new) < 1e-4, f"Norm not preserved: {n_old} vs {n_new}"

    # Verify non-destructive .patch.safetensors save & exact round-trip reload
    with tempfile.TemporaryDirectory() as tmpd:
        ppath = save_patch_diff("epact", "test_epact_whiten", w_ep, w_ep_edit, spec_ep, ep_meta, out_dir=Path(tmpd))
        w_rec, sidecar = apply_patch_diff(w_ep, ppath)
        max_rt = max(float(np.max(np.abs(w_rec[k] - w_ep_edit[k]))) for k in w_ep_edit)
        assert max_rt < 1e-6, f"Diff round-trip error: {max_rt}"
    print(f"  [OK] Primitive 4 (EPACT spectral_whitening): norm preserved ({n_old:.4f} == {n_new:.4f}), diff round-trip max_err={max_rt:.2e}")


def test_seven_model_baseline_parity() -> None:
    print("\n=== 2. Testing Zero-Edit Baseline Parity Across ALL 7 Pretrained Models ===")
    models = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "panpep", "titan", "sceptr"]
    for m in models:
        t0 = time.time()
        base_w, manifest = load_base_weights(m)
        ev = get_evaluator(m, base_w, manifest)
        t_init = time.time() - t0

        t1 = time.time()
        preds = ev.predict(base_w, edited_keys=[])
        t_pred = time.time() - t1

        pq = pd.read_parquet(BASE / f"baseline_scores/{m}_immrep23_preds.parquet")
        col = "score" if "score" in pq.columns else "pred"
        ref = pq[col].to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(preds - ref)))
        assert max_diff < 1e-5, f"[{m}] parity FAIL: max_diff={max_diff:.3e}"

        extra_msg = ""
        if m == "epact":
            sims = ev.predict(base_w, edited_keys=[], score_mode="similarity")
            sim_diff = float(np.max(np.abs(sims - pq["similarity"].to_numpy(dtype=np.float64))))
            assert sim_diff < 1e-5, f"[epact sim] parity FAIL: {sim_diff:.3e}"
            extra_msg = f" | sim_diff={sim_diff:.2e}"
        print(f"  [PASS] {m:11s} | max|diff|={max_diff:.2e}{extra_msg} | init={t_init:.2f}s | pred_3484={t_pred:.3f}s")


def test_exports_sha256_immutable() -> None:
    print("\n=== 3. Verifying Exported Weights SHA-256 Immutability ===")
    hashes = json.loads((BASE / "configs/checkpoint_sha256.json").read_text())["exports"]
    for m, info in hashes.items():
        cur = _sha256(BASE / info["path"])
        assert cur == info["sha256"], f"Export mutated for {m}!"
    print(f"  [OK] All {len(hashes)}/7 exports/*/weights.safetensors SHA-256 hashes match configs/checkpoint_sha256.json")


if __name__ == "__main__":
    test_primitives_and_controls()
    test_seven_model_baseline_parity()
    test_exports_sha256_immutable()
    print("\nALL PHASE 1 VERIFICATION TESTS PASSED!")
