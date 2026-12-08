"""Phase 1 (Idea B): Four Extended Gradient-Free Surgical Weight-Space Primitives & Matched Controls.

Supports all 7 pretrained TCR-pMHC models (zero re-training, non-destructive float32 edits):
  1. orthogonal_projection   : Right-SV input projection W(I - lam V V^T), Left-SV readout
                               projection W_out(I - lam U U^T) (ergo_P2), and 3D ensemble
                               feature-axis unfolding (20, 64, 560) -> (1280, 560) (nettcr_2_2).
  2. channel_rebalance       : Multi-interval boost/attenuate columns, germline/boundary scaling,
                               optional bias neutralization, 3D ensemble & 4D Conv2D out-channels.
  3. component_prune_or_temp : Conv1D filter + coupled dense-column damping, attention/SVD top-k
                               damping (titan_P2, sceptr_P2), read-head temperature metadata, and
                               NetTCR-2.2 fold-deduplication weight vector ablation.
  4. spectral_whitening      : Power-law or percentile-cap singular value flattening with optional
                               Frobenius-norm preservation across 2D/3D slices and NTM memory.

Also provides:
  - Automatic bidirectional view sync for nettcr_2_2 (ensemble <-> folds) & panpep (views <-> content_memory).
  - Exact Frobenius-matched Random-Subspace Control (seeded) and Uniform L2 Shrinkage Control.
  - Effective-DoF budget calculation & configs/patch_guardrails.yaml enforcement.
  - Non-destructive lightweight .patch.safetensors diff persistence & exact round-trip reload.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.numpy import load_file, save_file

BASE = Path(__file__).resolve().parent.parent
EXPORTS_DIR = BASE / "exports"
PATCHES_DIR = BASE / "patches"
GUARDRAILS_PATH = BASE / "configs/patch_guardrails.yaml"

# PanPep flat parameter layout inside ntm.content_memory (3, 1418)
_PANPEP_SHAPES = [
    (1, 5, 5), (1, 5), (1, 5, 5), (1, 5), (1, 5, 5), (1, 5),
    (5, 5), (5,), (16, 1, 2, 1), (16,), (16,), (16,), (2, 608), (2,),
]
_PANPEP_OFFSETS: list[tuple[int, int, tuple[int, ...]]] = []
_pos = 0
for _shp in _PANPEP_SHAPES:
    _n = int(np.prod(_shp))
    _PANPEP_OFFSETS.append((_pos, _pos + _n, _shp))
    _pos += _n
assert _pos == 1418


def load_base_weights(model_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load exported float32 weights and layer manifest without modifying disk files."""
    mdir = EXPORTS_DIR / model_id
    weights = load_file(str(mdir / "weights.safetensors"))
    manifest = json.loads((mdir / "layer_manifest.json").read_text())
    return {k: np.array(v, dtype=np.float32, copy=True) for k, v in weights.items()}, manifest


def _extract_view(arr: np.ndarray, op: dict[str, Any]) -> tuple[np.ndarray, tuple[Any, ...], tuple[int, ...], bool]:
    """Return (2D float64 matrix, index_tuple, orig_sub_shape, is_3d_unfolded)."""
    rows = op.get("rows")
    cols = op.get("cols")

    if arr.ndim == 2:
        r_sl = slice(int(rows[0]), int(rows[1])) if rows is not None else slice(None)
        c_sl = slice(int(cols[0]), int(cols[1])) if cols is not None else slice(None)
        idx = (r_sl, c_sl)
        sub = arr[idx]
        return sub.astype(np.float64), idx, sub.shape, False

    if arr.ndim == 3:
        # 3D ensemble weight e.g. (20, 64, 560): unfold along last axis -> (20*64, col_width)
        r_sl = slice(int(rows[0]), int(rows[1])) if rows is not None else slice(None)
        c_sl = slice(int(cols[0]), int(cols[1])) if cols is not None else slice(None)
        idx = (slice(None), r_sl, c_sl)
        sub = arr[idx]
        return sub.reshape(-1, sub.shape[-1]).astype(np.float64), idx, sub.shape, True

    raise ValueError(f"Unsupported tensor ndim={arr.ndim} for matrix view extraction")


def _write_view(arr: np.ndarray, mat2d: np.ndarray, idx: tuple[Any, ...], orig_shape: tuple[int, ...]) -> np.ndarray:
    out = arr.copy()
    out[idx] = mat2d.reshape(orig_shape).astype(np.float32)
    return np.ascontiguousarray(out)


def _panpep_grouped_to_raw(w_grouped: np.ndarray) -> np.ndarray:
    """Invert (2, 608) grouped [pep(224)|boundary(32)|tcr(352)] -> raw (2, 16, 19, 2) -> (2, 608)."""
    pep = w_grouped[:, :224].reshape(2, 16, 7, 2)
    bnd = w_grouped[:, 224:256].reshape(2, 16, 1, 2)
    tcr = w_grouped[:, 256:].reshape(2, 16, 11, 2)
    w_4d = np.concatenate([pep, bnd, tcr], axis=2)
    return np.ascontiguousarray(w_4d.reshape(2, 608).astype(np.float32))


def _panpep_raw_to_grouped(w_raw: np.ndarray) -> np.ndarray:
    w_4d = w_raw.reshape(2, 16, 19, 2)
    return np.ascontiguousarray(
        np.concatenate(
            [w_4d[:, :, :7, :].reshape(2, -1), w_4d[:, :, 7:8, :].reshape(2, -1), w_4d[:, :, 8:, :].reshape(2, -1)],
            axis=1,
        ).astype(np.float32)
    )


def _sync_model_views(
    model_id: str,
    weights: dict[str, np.ndarray],
    manifest: dict[str, Any],
    edited_keys: set[str],
    direct_targets: set[str] | None = None,
) -> None:
    """Synchronize convenience views with canonical execution tensors for nettcr_2_2 and panpep."""
    dt = direct_targets if direct_targets is not None else edited_keys
    if model_id == "nettcr_2_2":
        folds = manifest.get("ensemble_folds", [])
        if "ensemble.dense_hidden.weight" in dt:
            ens = weights["ensemble.dense_hidden.weight"]
            for i, f in enumerate(folds):
                weights[f"{f}.dense_hidden.weight"] = np.ascontiguousarray(ens[i])
        elif any(k.endswith(".dense_hidden.weight") and not k.startswith("ensemble.") for k in dt):
            weights["ensemble.dense_hidden.weight"] = np.ascontiguousarray(
                np.stack([weights[f"{f}.dense_hidden.weight"] for f in folds], axis=0)
            )

    elif model_id == "panpep":
        cm = weights["ntm.content_memory"]
        s_lin, e_lin, shp_lin = _PANPEP_OFFSETS[12]  # linear_out.weight (2, 608)

        # Propagate explicit content_memory edits -> basis views
        if "ntm.content_memory" in dt:
            for m in range(cm.shape[0]):
                w_raw = cm[m, s_lin:e_lin].reshape(shp_lin).copy()
                weights[f"ntm.basis_{m}.linear_out.weight"] = np.ascontiguousarray(w_raw)
                weights[f"ntm.basis_{m}.linear_out_grouped.weight"] = _panpep_raw_to_grouped(w_raw)

        # Always propagate any edited basis linear_out_grouped views -> content_memory[:, 200:1416]
        for m in range(cm.shape[0]):
            gk = f"ntm.basis_{m}.linear_out_grouped.weight"
            if gk in edited_keys:
                w_raw = _panpep_grouped_to_raw(weights[gk])
                weights[f"ntm.basis_{m}.linear_out.weight"] = w_raw
                cm[m, s_lin:e_lin] = w_raw.reshape(-1)
                edited_keys.add("ntm.content_memory")


# ---------------------------------------------------------------------------
# The Four Extended Surgical Primitives
# ---------------------------------------------------------------------------

def _op_orthogonal_projection(
    weights: dict[str, np.ndarray],
    op: dict[str, Any],
    base_weights: dict[str, np.ndarray],
) -> tuple[set[str], int, int]:
    """Primitive 1: Right-SV, Left-SV (ergo_P2), and 3D-unfolded (nettcr_2_2) orthogonal projection.

    Returns: (edited_keys, scalar_dof, raw_slice_params)
    """
    tname = op["tensor"]
    lam = float(op.get("lambda", 1.0))
    svd_idx = [int(i) for i in op["svd_components"]]
    side = str(op.get("projection_side", "right")).lower()

    if side == "left":
        # Left-singular hidden/readout projection: W_out' = W_out @ (I - lam * U_S @ U_S^T)
        src_t = op.get("subspace_source_tensor", tname)
        src_op = {"rows": op.get("subspace_source_rows"), "cols": op.get("subspace_source_cols")}
        src_mat, _, _, _ = _extract_view(base_weights[src_t], src_op)
        U, _, _ = np.linalg.svd(src_mat, full_matrices=False)
        U_s = U[:, svd_idx]  # (d_hid, k)

        mat, idx, orig_shape, _ = _extract_view(weights[tname], op)
        # mat is (out_dim, d_hid); project rows orthogonal to U_s
        proj = (mat @ U_s) @ U_s.T
        new_mat = mat - lam * proj
        if op.get("preserve_frobenius_norm", False):
            n_old = float(np.linalg.norm(mat))
            n_new = float(np.linalg.norm(new_mat))
            if n_new > 1e-12:
                new_mat = new_mat * (n_old / n_new)
        weights[tname] = _write_view(weights[tname], new_mat, idx, orig_shape)
        return {tname}, len(svd_idx), int(mat.size)

    # Standard right-singular input-space projection (also handles 3D ensemble unfolding!)
    mat, idx, orig_shape, _ = _extract_view(weights[tname], op)
    _, _, Vt = np.linalg.svd(mat, full_matrices=False)
    V_s = Vt[svd_idx, :].T  # (d_in, k)
    proj = (mat @ V_s) @ V_s.T
    new_mat = mat - lam * proj
    if op.get("preserve_frobenius_norm", False):
        n_old = float(np.linalg.norm(mat))
        n_new = float(np.linalg.norm(new_mat))
        if n_new > 1e-12:
            new_mat = new_mat * (n_old / n_new)
    weights[tname] = _write_view(weights[tname], new_mat, idx, orig_shape)
    return {tname}, len(svd_idx), int(mat.size)


def _op_channel_rebalance(
    weights: dict[str, np.ndarray],
    op: dict[str, Any],
) -> tuple[set[str], int, int]:
    """Primitive 2: Modality column/channel scaling & optional bias neutralization."""
    tname = op["tensor"]
    arr = weights[tname].copy()
    alpha = float(op.get("alpha", 1.0))  # attenuation multiplier
    beta = float(op.get("beta", 1.0))    # boost multiplier
    edited = {tname}
    n_groups = 0
    raw_touched = 0

    # Case A: 4D Conv2D out-channel rebalancing (e.g. PanPep net.vars.8 channel-11 outlier)
    if arr.ndim == 4 and ("attenuate_channels" in op or "boost_channels" in op or "out_channels" in op):
        att_ch = op.get("attenuate_channels", [])
        bst_ch = op.get("boost_channels", [])
        for ch in att_ch:
            arr[int(ch)] *= alpha
            raw_touched += int(arr[int(ch)].size)
        if att_ch:
            n_groups += 1
        for ch in bst_ch:
            arr[int(ch)] *= beta
            raw_touched += int(arr[int(ch)].size)
        if bst_ch:
            n_groups += 1
        weights[tname] = np.ascontiguousarray(arr.astype(np.float32))
        # If targeting PanPep net.vars.8, apply identical channel scaling to content_memory[:, 120:152]
        if tname == "net.vars.8" and "ntm.content_memory" in weights and op.get("sync_content_memory", True):
            s_c, e_c, shp_c = _PANPEP_OFFSETS[8]
            cm = weights["ntm.content_memory"].copy()
            for m in range(cm.shape[0]):
                w_c = cm[m, s_c:e_c].reshape(shp_c).copy()
                for ch in att_ch:
                    w_c[int(ch)] *= alpha
                for ch in bst_ch:
                    w_c[int(ch)] *= beta
                cm[m, s_c:e_c] = w_c.reshape(-1)
            weights["ntm.content_memory"] = np.ascontiguousarray(cm.astype(np.float32))
            edited.add("ntm.content_memory")
        return edited, max(1, n_groups), raw_touched

    # Case B: Specific discrete column index lists (e.g., SCEPTR germline_cols [22,23,25,26])
    if "attenuate_col_indices" in op or "boost_col_indices" in op:
        att_idx = [int(c) for c in op.get("attenuate_col_indices", [])]
        bst_idx = [int(c) for c in op.get("boost_col_indices", [])]
        if att_idx:
            arr[..., att_idx] *= alpha
            raw_touched += int(arr[..., att_idx].size)
            n_groups += 1
        if bst_idx:
            arr[..., bst_idx] *= beta
            raw_touched += int(arr[..., bst_idx].size)
            n_groups += 1
    else:
        # Case C: Interval-based attenuate_cols / downscale_cols and boost_cols / upscale_cols
        def _norm_intervals(spec: Any) -> list[tuple[int, int]]:
            if spec is None:
                return []
            if len(spec) == 2 and isinstance(spec[0], (int, np.integer)):
                return [(int(spec[0]), int(spec[1]))]
            return [(int(iv[0]), int(iv[1])) for iv in spec]

        att_ivs = _norm_intervals(op.get("attenuate_cols") or op.get("downscale_cols"))
        bst_ivs = _norm_intervals(op.get("boost_cols") or op.get("upscale_cols"))

        # Single slice attenuation fallback (e.g., panpep_P2 boundary cols=[224, 256])
        if not att_ivs and not bst_ivs and op.get("cols") is not None:
            att_ivs = _norm_intervals(op["cols"])

        for s, e in att_ivs:
            arr[..., s:e] *= alpha
            raw_touched += int(arr[..., s:e].size)
        if att_ivs:
            n_groups += 1
        for s, e in bst_ivs:
            arr[..., s:e] *= beta
            raw_touched += int(arr[..., s:e].size)
        if bst_ivs:
            n_groups += 1

    weights[tname] = np.ascontiguousarray(arr.astype(np.float32))

    # Optional symmetric sync across all 3 PanPep basis heads when editing boundary slice
    if op.get("sync_all_panpep_bases", False) and tname.startswith("ntm.basis_") and tname.endswith(".linear_out_grouped.weight"):
        for m in range(3):
            bk = f"ntm.basis_{m}.linear_out_grouped.weight"
            if bk == tname or bk not in weights:
                continue
            b_arr = weights[bk].copy()
            s, e = op["cols"]
            b_arr[..., int(s):int(e)] *= alpha
            weights[bk] = np.ascontiguousarray(b_arr.astype(np.float32))
            edited.add(bk)

    # Optional bias neutralization
    if "bias_tensor" in op and op["bias_tensor"] in weights:
        bname = op["bias_tensor"]
        gamma = float(op.get("bias_gamma", 0.0))
        b_arr = weights[bname].copy()
        if "bias_indices" in op:
            b_idx = [int(i) for i in op["bias_indices"]]
            b_arr[b_idx] *= (1.0 - gamma)
            raw_touched += len(b_idx)
        else:
            b_arr *= (1.0 - gamma)
            raw_touched += int(b_arr.size)
        weights[bname] = np.ascontiguousarray(b_arr.astype(np.float32))
        edited.add(bname)
        n_groups += 1

    return edited, max(1, n_groups), raw_touched


def _op_component_prune_or_temp(
    weights: dict[str, np.ndarray],
    op: dict[str, Any],
    extra_state: dict[str, Any],
) -> tuple[set[str], int, int]:
    """Primitive 3: Filter/dense-col pruning, SVD top-k temperature damping, and fold-dedup."""
    mode = str(op.get("mode", "auto")).lower()
    edited: set[str] = set()

    # Mode A: NetTCR-2.2 fold-deduplication ablation (adjusts ensemble averaging weights)
    if mode == "fold_dedup":
        extra_state["fold_weights"] = np.asarray(op["fold_weights"], dtype=np.float32)
        return edited, int(len(op["fold_weights"])), int(len(op["fold_weights"]))

    # Mode B: PanPep NTM read-head temperature scaling
    if mode == "read_temperature":
        extra_state["read_temperature"] = float(op.get("temperature", 1.0))
        return edited, 1, 1

    tname = op["tensor"]
    scale = float(op.get("scale", 1.0))
    if "temperature" in op and "scale" not in op:
        scale = 1.0 / max(1e-6, float(op["temperature"]))

    # Mode C: Conv1D filter pruning + optional coupled dense columns (nettcr_2_2_P3)
    if "filters" in op and op["filters"] is not None:
        arr = weights[tname].copy()
        f_idx = [int(i) for i in op["filters"]]
        arr[f_idx] *= scale
        weights[tname] = np.ascontiguousarray(arr.astype(np.float32))
        edited.add(tname)
        raw_touched = int(arr[f_idx].size)
        # Optional coupled dense_hidden columns
        if "coupled_dense_tensor" in op and "coupled_dense_cols" in op:
            dt = op["coupled_dense_tensor"]
            dc = [int(c) for c in op["coupled_dense_cols"]]
            darr = weights[dt].copy()
            darr[..., dc] *= scale
            weights[dt] = np.ascontiguousarray(darr.astype(np.float32))
            edited.add(dt)
            raw_touched += int(darr[..., dc].size)
        return edited, len(f_idx), raw_touched

    # Mode D: Attention projection SVD component damping (titan_P2, sceptr_P2)
    if "svd_components" in op and op["svd_components"] is not None:
        mat, idx, orig_shape, _ = _extract_view(weights[tname], op)
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)
        S_new = S.copy()
        comps = [int(c) for c in op["svd_components"]]
        for c in comps:
            S_new[c] *= scale
        new_mat = (U * S_new[None, :]) @ Vt
        weights[tname] = _write_view(weights[tname], new_mat, idx, orig_shape)
        edited.add(tname)
        return edited, len(comps), int(mat.size)

    # Mode E: Direct slice temperature scaling
    mat, idx, orig_shape, _ = _extract_view(weights[tname], op)
    weights[tname] = _write_view(weights[tname], mat * scale, idx, orig_shape)
    edited.add(tname)
    return edited, 1, int(mat.size)


def _op_spectral_whitening(
    weights: dict[str, np.ndarray],
    op: dict[str, Any],
) -> tuple[set[str], int, int]:
    """Primitive 4: Power-law or percentile-cap singular value flattening with norm preservation."""
    tname = op["tensor"]
    mat, idx, orig_shape, _ = _extract_view(weights[tname], op)
    U, S, Vt = np.linalg.svd(mat, full_matrices=False)
    S_new = S.copy()

    if "svd_components" in op and op["svd_components"] is not None:
        comps = [int(c) for c in op["svd_components"]]
    elif "top_k" in op and op["top_k"] is not None:
        comps = list(range(min(int(op["top_k"]), len(S))))
    else:
        comps = list(range(len(S)))

    if "power" in op and op["power"] is not None:
        p = float(op["power"])
        # Anchor power-law around the boundary singular value (first untouched SV, or median if full spectrum)
        if len(comps) < len(S):
            anchor = float(S[max(comps) + 1]) if (max(comps) + 1) < len(S) else float(np.median(S))
        else:
            anchor = float(np.exp(np.mean(np.log(np.maximum(S, 1e-12)))))
        anchor = max(anchor, 1e-8)
        for c in comps:
            S_new[c] = anchor * ((max(float(S[c]), 1e-12) / anchor) ** p)
    elif "cap_percentile" in op and op["cap_percentile"] is not None:
        cap = float(np.percentile(S, float(op["cap_percentile"])))
        for c in comps:
            S_new[c] = min(float(S[c]), cap)
    elif "target_sv_scales" in op:
        for c, sc in zip(comps, op["target_sv_scales"]):
            S_new[c] = float(S[c]) * float(sc)

    if op.get("preserve_frobenius_norm", True):
        old_n = float(np.linalg.norm(S))
        new_n = float(np.linalg.norm(S_new))
        if new_n > 1e-12:
            S_new = S_new * (old_n / new_n)

    new_mat = (U * S_new[None, :]) @ Vt
    weights[tname] = _write_view(weights[tname], new_mat, idx, orig_shape)
    return {tname}, len(comps), int(mat.size)


# ---------------------------------------------------------------------------
# Public Patch Application, Matched Controls, Guardrails & Diff I/O
# ---------------------------------------------------------------------------

def apply_patch_spec(
    model_id: str,
    base_weights: dict[str, np.ndarray],
    manifest: dict[str, Any],
    patch_spec: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Apply a structured JSON patch spec non-destructively to a copy of base_weights.

    Returns:
      edited_weights : dict[str, np.ndarray]
      meta           : dict with extra_state, edited_keys, scalar_dof, raw_slice_params, delta_frob_by_tensor
    """
    weights = {k: np.array(v, dtype=np.float32, copy=True) for k, v in base_weights.items()}
    extra_state: dict[str, Any] = {}
    all_edited: set[str] = set()
    direct_targets: set[str] = set()
    total_scalar_dof = 0
    total_raw_slice = 0

    for op in patch_spec.get("operations", []):
        if "tensor" in op and op["tensor"]:
            direct_targets.add(str(op["tensor"]))
        prim = str(op["primitive"]).lower()
        if prim == "orthogonal_projection":
            ek, dof, raw = _op_orthogonal_projection(weights, op, base_weights)
        elif prim == "channel_rebalance":
            ek, dof, raw = _op_channel_rebalance(weights, op)
        elif prim == "component_prune_or_temp":
            ek, dof, raw = _op_component_prune_or_temp(weights, op, extra_state)
        elif prim == "spectral_whitening":
            ek, dof, raw = _op_spectral_whitening(weights, op)
        else:
            raise ValueError(f"Unknown primitive: {prim}")
        all_edited |= ek
        total_scalar_dof += dof
        total_raw_slice += raw

    _sync_model_views(model_id, weights, manifest, all_edited, direct_targets=direct_targets)

    # Measure exact Frobenius perturbation per canonical edited tensor
    delta_frob: dict[str, float] = {}
    rel_frob: dict[str, float] = {}
    for k in sorted(all_edited):
        if k in base_weights and k in weights:
            diff = weights[k].astype(np.float64) - base_weights[k].astype(np.float64)
            dn = float(np.linalg.norm(diff))
            bn = float(np.linalg.norm(base_weights[k].astype(np.float64)))
            delta_frob[k] = dn
            rel_frob[k] = dn / max(bn, 1e-12)

    total_params = int(manifest["total_params"])
    meta = {
        "model_id": model_id,
        "patch_id": patch_spec.get("patch_id", "unnamed"),
        "edited_keys": sorted(all_edited),
        "scalar_dof": int(total_scalar_dof),
        "effective_dof_frac": float(total_scalar_dof / max(1, total_params)),
        "raw_slice_params": int(total_raw_slice),
        "raw_slice_param_frac": float(total_raw_slice / max(1, total_params)),
        "total_params": total_params,
        "delta_frob_by_tensor": delta_frob,
        "rel_frob_by_tensor": rel_frob,
        "total_delta_frob": float(np.sqrt(sum(v * v for v in delta_frob.values()))),
        "extra_state": extra_state,
    }
    return weights, meta


def generate_random_subspace_control(
    model_id: str,
    base_weights: dict[str, np.ndarray],
    manifest: dict[str, Any],
    patch_spec: dict[str, Any],
    wsp_weights: dict[str, np.ndarray],
    seed: int = 101,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Matched Random-Subspace Control: same tensor, same slice, same rank k, EXACT same ||Delta W||_F!"""
    rng = np.random.default_rng(seed)
    ctrl = {k: np.array(v, dtype=np.float32, copy=True) for k, v in base_weights.items()}
    edited_keys: set[str] = set()

    # Collect unique primary target operations per (tensor, slice)
    seen_targets: set[tuple[str, Any, Any]] = set()
    for op in patch_spec.get("operations", []):
        if op.get("mode") in ("fold_dedup", "read_temperature"):
            continue
        tname = op["tensor"]
        target_sig = (tname, tuple(op["rows"]) if op.get("rows") else None, tuple(op["cols"]) if op.get("cols") else None)
        if target_sig in seen_targets:
            continue
        seen_targets.add(target_sig)

        w_base = base_weights[tname]
        w_wsp = wsp_weights[tname]
        delta_wsp = w_wsp.astype(np.float64) - w_base.astype(np.float64)
        target_norm = float(np.linalg.norm(delta_wsp))
        if target_norm < 1e-12:
            continue

        # Build a rank-k random perturbation inside the exact same slice & scale to exact target_norm
        if w_base.ndim in (2, 3):
            mat_base, idx, orig_shape, _ = _extract_view(w_base, op)
            mat_wsp, _, _, _ = _extract_view(w_wsp, op)
            sub_target_norm = float(np.linalg.norm(mat_wsp - mat_base))
            if sub_target_norm < 1e-12:
                continue

            if op.get("svd_components"):
                k = len(op["svd_components"])
            elif op.get("filters"):
                k = len(op["filters"])
            else:
                k = int(op.get("top_k", 3))
            k = max(1, min(k, min(mat_base.shape)))
            m, n = mat_base.shape

            # Construct random orthonormal basis Q_rand of rank k matching the edit subspace dimension
            if m <= n:
                Q, _ = np.linalg.qr(rng.standard_normal((n, k)))
                raw_dir = -(mat_base @ Q) @ Q.T
            else:
                Q, _ = np.linalg.qr(rng.standard_normal((m, k)))
                raw_dir = -Q @ (Q.T @ mat_base)

            dn = float(np.linalg.norm(raw_dir))
            if dn < 1e-12:
                raw_dir = rng.standard_normal(mat_base.shape)
                dn = float(np.linalg.norm(raw_dir))
            mat_ctrl = mat_base + raw_dir * (sub_target_norm / dn)
            ctrl[tname] = _write_view(ctrl[tname], mat_ctrl, idx, orig_shape)
            edited_keys.add(tname)

            # Mirror PanPep multi-basis sync if applicable
            if op.get("sync_all_panpep_bases", False) and tname.startswith("ntm.basis_"):
                for bm in range(3):
                    bk = f"ntm.basis_{bm}.linear_out_grouped.weight"
                    if bk == tname or bk not in ctrl:
                        continue
                    mb, bidx, bshp, _ = _extract_view(base_weights[bk], op)
                    mw, _, _, _ = _extract_view(wsp_weights[bk], op)
                    bnorm = float(np.linalg.norm(mw - mb))
                    if bnorm > 1e-12:
                        Qb, _ = np.linalg.qr(rng.standard_normal((mb.shape[1], min(k, mb.shape[1]))))
                        rb = -(mb @ Qb) @ Qb.T
                        ctrl[bk] = _write_view(ctrl[bk], mb + rb * (bnorm / max(float(np.linalg.norm(rb)), 1e-12)), bidx, bshp)
                        edited_keys.add(bk)

            # Mirror coupled dense columns if applicable (e.g. nettcr_2_2_P3)
            if "coupled_dense_tensor" in op and "coupled_dense_cols" in op:
                dt = op["coupled_dense_tensor"]
                dc = [int(c) for c in op["coupled_dense_cols"]]
                db = base_weights[dt].astype(np.float64)
                dw = wsp_weights[dt].astype(np.float64)
                dnorm = float(np.linalg.norm(dw - db))
                if dnorm > 1e-12:
                    # Pick len(dc) random columns in the same dense tensor and apply Frobenius-matched perturbation
                    rand_cols = rng.choice(db.shape[-1], size=min(len(dc), db.shape[-1]), replace=False)
                    d_edit = ctrl[dt].astype(np.float64).copy()
                    sub_b = db[..., rand_cols]
                    noise_c = rng.standard_normal(sub_b.shape)
                    d_edit[..., rand_cols] = sub_b + noise_c * (dnorm / max(float(np.linalg.norm(noise_c)), 1e-12))
                    ctrl[dt] = np.ascontiguousarray(d_edit.astype(np.float32))
                    edited_keys.add(dt)
        else:
            # 1D or 4D (e.g. Conv2D net.vars.8) random direction scaled to exact ||Delta W||_F
            noise = rng.standard_normal(w_base.shape)
            ctrl[tname] = np.ascontiguousarray((w_base.astype(np.float64) + noise * (target_norm / np.linalg.norm(noise))).astype(np.float32))
            edited_keys.add(tname)

    _sync_model_views(model_id, ctrl, manifest, edited_keys)
    frob_check = {
        k: {
            "wsp_delta_frob": float(np.linalg.norm(wsp_weights[k].astype(np.float64) - base_weights[k].astype(np.float64))),
            "ctrl_delta_frob": float(np.linalg.norm(ctrl[k].astype(np.float64) - base_weights[k].astype(np.float64))),
        }
        for k in sorted(edited_keys)
    }
    return ctrl, {"control_type": "random_subspace", "seed": seed, "edited_keys": sorted(edited_keys), "frob_match": frob_check}


def generate_uniform_shrinkage_control(
    model_id: str,
    base_weights: dict[str, np.ndarray],
    manifest: dict[str, Any],
    patch_spec: dict[str, Any],
    wsp_weights: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Matched Uniform L2 Shrinkage Control: W' = c * W on edited slice so ||W' - W||_F == ||Delta W_WSP||_F."""
    ctrl = {k: np.array(v, dtype=np.float32, copy=True) for k, v in base_weights.items()}
    edited_keys: set[str] = set()
    seen_targets: set[tuple[str, Any, Any]] = set()

    for op in patch_spec.get("operations", []):
        if op.get("mode") in ("fold_dedup", "read_temperature"):
            continue
        tname = op["tensor"]
        target_sig = (tname, tuple(op["rows"]) if op.get("rows") else None, tuple(op["cols"]) if op.get("cols") else None)
        if target_sig in seen_targets:
            continue
        seen_targets.add(target_sig)

        w_base = base_weights[tname]
        w_wsp = wsp_weights[tname]
        if w_base.ndim in (2, 3):
            mat_base, idx, orig_shape, _ = _extract_view(w_base, op)
            mat_wsp, _, _, _ = _extract_view(w_wsp, op)
            d_norm = float(np.linalg.norm(mat_wsp - mat_base))
            b_norm = float(np.linalg.norm(mat_base))
            if d_norm < 1e-12 or b_norm < 1e-12:
                continue
            # c = 1 - d_norm / b_norm gives ||(c - 1) W||_F = d_norm identically
            c = 1.0 - (d_norm / b_norm)
            ctrl[tname] = _write_view(ctrl[tname], mat_base * c, idx, orig_shape)
            edited_keys.add(tname)

            if op.get("sync_all_panpep_bases", False) and tname.startswith("ntm.basis_"):
                for bm in range(3):
                    bk = f"ntm.basis_{bm}.linear_out_grouped.weight"
                    if bk == tname or bk not in ctrl:
                        continue
                    mb, bidx, bshp, _ = _extract_view(base_weights[bk], op)
                    mw, _, _, _ = _extract_view(wsp_weights[bk], op)
                    dn_b = float(np.linalg.norm(mw - mb))
                    bn_b = float(np.linalg.norm(mb))
                    if dn_b > 1e-12 and bn_b > 1e-12:
                        ctrl[bk] = _write_view(ctrl[bk], mb * (1.0 - dn_b / bn_b), bidx, bshp)
                        edited_keys.add(bk)

            if "coupled_dense_tensor" in op and "coupled_dense_cols" in op:
                dt = op["coupled_dense_tensor"]
                db = base_weights[dt].astype(np.float64)
                dw = wsp_weights[dt].astype(np.float64)
                dn_d = float(np.linalg.norm(dw - db))
                bn_d = float(np.linalg.norm(db))
                if dn_d > 1e-12 and bn_d > 1e-12:
                    ctrl[dt] = np.ascontiguousarray((db * (1.0 - dn_d / bn_d)).astype(np.float32))
                    edited_keys.add(dt)
        else:
            d_norm = float(np.linalg.norm(w_wsp.astype(np.float64) - w_base.astype(np.float64)))
            b_norm = float(np.linalg.norm(w_base.astype(np.float64)))
            if d_norm > 1e-12 and b_norm > 1e-12:
                c = 1.0 - (d_norm / b_norm)
                ctrl[tname] = np.ascontiguousarray((w_base.astype(np.float64) * c).astype(np.float32))
                edited_keys.add(tname)

    _sync_model_views(model_id, ctrl, manifest, edited_keys)
    frob_check = {
        k: {
            "wsp_delta_frob": float(np.linalg.norm(wsp_weights[k].astype(np.float64) - base_weights[k].astype(np.float64))),
            "ctrl_delta_frob": float(np.linalg.norm(ctrl[k].astype(np.float64) - base_weights[k].astype(np.float64))),
        }
        for k in sorted(edited_keys)
    }
    return ctrl, {"control_type": "uniform_l2_shrinkage", "edited_keys": sorted(edited_keys), "frob_match": frob_check}


def check_guardrails(
    model_id: str,
    patch_meta: dict[str, Any],
    cal_seen_base: float,
    cal_seen_edit: float,
    preds_edit: np.ndarray,
    guardrails_path: Path = GUARDRAILS_PATH,
) -> dict[str, Any]:
    """Check Effective-DoF budget, Seen-retention floor, and logit health against configs/patch_guardrails.yaml."""
    gr = yaml.safe_load(guardrails_path.read_text())
    reasons: list[str] = []

    # 1. Effective-DoF budget (with compact-model exemption for total_params < 50,000)
    pb = gr["parameter_budget"]
    exempt_cfg = pb["compact_model_exemption"]
    is_compact = (
        patch_meta["total_params"] < int(exempt_cfg["max_total_params"])
        or model_id in exempt_cfg["exempt_models"]
    )
    max_dof = float(exempt_cfg["max_scalar_dof_frac"] if is_compact else pb["hard_ceiling_effective_dof_frac"])
    if patch_meta["effective_dof_frac"] > max_dof:
        reasons.append(f"effective_dof_frac={patch_meta['effective_dof_frac']:.5f} > ceiling {max_dof:.5f}")

    # 2. Seen-retention floor on Calibration split
    max_drop = float(gr["calibration_retention"]["max_seen_pauc01_drop"])
    seen_delta = float(cal_seen_edit - cal_seen_base)
    if seen_delta < -max_drop:
        reasons.append(f"cal_seen_delta={seen_delta:+.4f} < -{max_drop:.4f}")

    # 3. Logit & distribution health
    lh = gr["logit_and_distribution_health"]
    arr = np.asarray(preds_edit, dtype=np.float64)
    if lh["disallow_nan_or_inf"] and not np.all(np.isfinite(arr)):
        reasons.append("non-finite predictions (NaN/Inf)")
    pred_std = float(np.std(arr)) if np.all(np.isfinite(arr)) else 0.0
    if pred_std < float(lh["min_pred_std"]):
        reasons.append(f"pred_std={pred_std:.4f} < min_pred_std={lh['min_pred_std']}")
    n_uniq = int(np.unique(np.round(arr, 6)).size) if np.all(np.isfinite(arr)) else 0
    if n_uniq < int(lh["min_unique_predictions"]):
        reasons.append(f"unique_preds={n_uniq} < {lh['min_unique_predictions']}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "is_compact_exempt": is_compact,
        "seen_delta_cal": seen_delta,
        "pred_std": pred_std,
        "n_unique_preds": n_uniq,
    }


def save_patch_diff(
    model_id: str,
    patch_id: str,
    base_weights: dict[str, np.ndarray],
    edited_weights: dict[str, np.ndarray],
    patch_spec: dict[str, Any],
    patch_meta: dict[str, Any],
    out_dir: Path = PATCHES_DIR,
) -> Path:
    """Save ONLY modified tensor deltas as lightweight .patch.safetensors + JSON sidecar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    deltas: dict[str, np.ndarray] = {}
    for k, w_edit in edited_weights.items():
        if k in base_weights:
            diff = (w_edit - base_weights[k]).astype(np.float32)
            if np.any(diff != 0.0):
                deltas[k] = np.ascontiguousarray(diff)

    patch_path = out_dir / f"{model_id}_{patch_id}.patch.safetensors"
    save_file(deltas, str(patch_path))

    # Serialize metadata (convert numpy arrays in extra_state to lists)
    safe_meta = copy.deepcopy(patch_meta)
    if "fold_weights" in safe_meta.get("extra_state", {}):
        safe_meta["extra_state"]["fold_weights"] = [float(x) for x in safe_meta["extra_state"]["fold_weights"]]
    sidecar = {"patch_spec": patch_spec, "patch_meta": safe_meta, "delta_keys": sorted(deltas.keys())}
    (out_dir / f"{model_id}_{patch_id}.patch.json").write_text(json.dumps(sidecar, indent=2))
    return patch_path


def apply_patch_diff(
    base_weights: dict[str, np.ndarray],
    patch_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Reconstruct edited weights exactly from base_weights + lightweight .patch.safetensors diff."""
    deltas = load_file(str(patch_path))
    reconstructed = {k: np.array(v, dtype=np.float32, copy=True) for k, v in base_weights.items()}
    for k, d in deltas.items():
        reconstructed[k] = np.ascontiguousarray((reconstructed[k] + d).astype(np.float32))
    sidecar_path = Path(str(patch_path).replace(".patch.safetensors", ".patch.json"))
    sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {}
    return reconstructed, sidecar
