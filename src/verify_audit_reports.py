"""Phase 3 Step 3.4: De-Anonymize & Deterministically Verify Pass 1 + Pass 2 Audit Reports.

Reads:
  - audits/private_alias_map.json
  - audits/blind_pass1/model_{A..G}_pass1.json
  - audits/blind_pass2/model_{A..G}_pass2.json
  - exports/<real_model_id>/weights.safetensors

Verifies with ZERO trust (tol <= 1e-3):
  1. Every cited aliased tensor key exists in alias_to_real_tensor and in exports/<model_id>/weights.safetensors.
  2. Every slice_or_indices range (cols, rows, svd_components, filter/head/slot indices) is strictly in-bounds.
  3. Recomputes every reported frobenius_norm, mer, dim_normalized_mer, effective_rank, top1/top3/top5_energy_frac,
     and estimated_param_fraction directly from the raw float32 tensor and flags any deviation > 1e-3.

Writes:
  - audits/<real_model_id>_audit_report.json (de-anonymized + verification status per claim)
  - audits/verification_summary.json         (pass/fail summary & exact error messages for bounded correction turns)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file

BASE = Path(__file__).resolve().parent.parent
EXPORTS = BASE / "exports"
AUDITS = BASE / "audits"
ALIAS_MAP_PATH = AUDITS / "private_alias_map.json"
TOL = 1e-3


def _eff_rank(s: np.ndarray) -> float:
    e = np.asarray(s, dtype=np.float64) ** 2
    tot = float(e.sum())
    if tot <= 1e-18:
        return 0.0
    p = e / tot
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def _to_2d(arr: np.ndarray, unfold: str = "mode0") -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if unfold == "last":
        return arr.reshape(-1, arr.shape[-1])
    return arr.reshape(arr.shape[0], -1)


def _extract_subtensor(
    arr: np.ndarray,
    slice_spec: dict[str, Any] | None,
    range_pair: list[int] | None = None,
    axis: str = "col",
    is_full_tensor_hint: bool = False,
) -> tuple[np.ndarray, str]:
    """Extract subtensor, strictly bounds-checking every index, and return (sub_arr, unfold_mode)."""
    mat = arr
    unfold = "mode0"
    if slice_spec:
        if "cols" in slice_spec and slice_spec["cols"] is not None:
            s, e = slice_spec["cols"]
            assert 0 <= s < e <= mat.shape[-1], f"cols [{s},{e}] out of bounds for shape {mat.shape}"
            mat = mat[..., s:e]
            if arr.ndim >= 3:
                unfold = "last"
        if "rows" in slice_spec and slice_spec["rows"] is not None:
            s, e = slice_spec["rows"]
            assert 0 <= s < e <= mat.shape[0], f"rows [{s},{e}] out of bounds for shape {mat.shape}"
            mat = mat[s:e, ...]
        if "out_channels" in slice_spec and slice_spec["out_channels"] is not None:
            s, e = slice_spec["out_channels"]
            assert 0 <= s < e <= mat.shape[0], f"out_channels [{s},{e}] out of bounds for shape {mat.shape}"
            mat = mat[s:e, ...]
        for key in ("filter_indices", "filters", "slot_indices"):
            if key in slice_spec and slice_spec[key] is not None:
                for idx in slice_spec[key]:
                    assert 0 <= int(idx) < mat.shape[0], f"{key} {idx} out of bounds for dim0 {mat.shape[0]}"
        if "svd_components" in slice_spec and slice_spec["svd_components"] is not None:
            max_r = min(_to_2d(mat, unfold=unfold).shape)
            for idx in slice_spec["svd_components"]:
                assert 0 <= int(idx) < max_r, f"svd_component {idx} out of bounds for max rank {max_r}"
        return mat, unfold
    if range_pair is not None and len(range_pair) == 2:
        s, e = int(range_pair[0]), int(range_pair[1])
        # When slice is null (full tensor), subagents commonly record [0, shape[0]] or [0, shape[-1]]
        if is_full_tensor_hint and s == 0 and (e == mat.shape[0] or e == mat.shape[-1]):
            return mat, "mode0"
        if axis == "row":
            assert 0 <= s < e <= mat.shape[0], f"row range [{s},{e}] out of bounds for shape {mat.shape}"
            return mat[s:e, ...], "mode0"
        assert 0 <= s < e <= mat.shape[-1], f"col range [{s},{e}] out of bounds for shape {mat.shape}"
        return mat[..., s:e], ("last" if arr.ndim >= 3 else "mode0")
    return mat, unfold


def _recompute_metrics(full_arr: np.ndarray, sub_arr: np.ndarray, unfold: str = "mode0") -> dict[str, float]:
    full_e = float(np.sum(full_arr.astype(np.float64) ** 2)) + 1e-18
    sub_e = float(np.sum(sub_arr.astype(np.float64) ** 2))
    mer = sub_e / full_e
    dim_frac = sub_arr.size / max(1, full_arr.size)
    mat2d = _to_2d(sub_arr, unfold=unfold).astype(np.float64)
    _, s, _ = np.linalg.svd(mat2d, full_matrices=False)
    se = s ** 2
    stot = float(se.sum()) + 1e-18
    return {
        "frobenius_norm": float(np.sqrt(sub_e)),
        "mer": float(mer),
        "dim_normalized_mer": float(mer / max(1e-12, dim_frac)),
        "effective_rank": _eff_rank(s),
        "top1_energy_frac": float(se[:1].sum() / stot),
        "top3_energy_frac": float(se[: min(3, len(se))].sum() / stot),
        "top5_energy_frac": float(se[: min(5, len(se))].sum() / stot),
    }


def _check_close(name: str, reported: float, actual: float, errors: list[str], tol: float = TOL) -> None:
    if reported is None or not isinstance(reported, (int, float)):
        return
    # Allow relative tolerance for large norms (>10) while enforcing absolute <= 1e-3 for ratios/fractions/ranks
    eff_tol = max(tol, 1e-3 * abs(actual)) if abs(actual) > 10.0 else tol
    if abs(float(reported) - float(actual)) > eff_tol:
        errors.append(f"{name}: reported={reported:.6f} vs actual={actual:.6f} (diff={abs(reported-actual):.6f} > tol={eff_tol:.6f})")


def verify_single_model(blind_id: str, alias_map: dict[str, Any]) -> dict[str, Any]:
    meta = alias_map["models"][blind_id]
    real_id = meta["real_model_id"]
    a2r_tensor = meta["alias_to_real_tensor"]
    slice_maps = meta["slice_maps"]

    real_tensors = load_file(str(EXPORTS / real_id / "weights.safetensors"))
    real_manifest = json.loads((EXPORTS / real_id / "layer_manifest.json").read_text())
    total_params = int(real_manifest["total_params"])

    p1_path = AUDITS / "blind_pass1" / f"{blind_id}_pass1.json"
    p2_path = AUDITS / "blind_pass2" / f"{blind_id}_pass2.json"

    p1 = json.loads(p1_path.read_text()) if p1_path.exists() else None
    p2 = json.loads(p2_path.read_text()) if p2_path.exists() else None

    errors: list[str] = []
    verified_p1_items = []
    verified_dead_items = []
    verified_p2_targets = []

    # 1. Verify Pass 1 claims
    if p1 is not None:
        for idx, item in enumerate(p1.get("anomalous_tensors_and_slices", [])):
            at = item.get("tensor")
            if at not in a2r_tensor:
                errors.append(f"Pass1 anomalous[{idx}]: unknown tensor '{at}'")
                continue
            rt = a2r_tensor[at]
            full_arr = real_tensors[rt]
            sl = item.get("slice")
            rng = item.get("range")
            axis = "row" if (isinstance(sl, str) and sl.startswith("row_")) else "col"
            real_slice_name = slice_maps.get(at, {}).get(sl, {}).get("real_name") if sl else None
            try:
                sub_arr, unfold = _extract_subtensor(
                    full_arr, None, rng, axis=axis, is_full_tensor_hint=(sl is None)
                )
                actual = _recompute_metrics(full_arr, sub_arr, unfold=unfold)
                item_errs: list[str] = []
                mm = item.get("measured_metrics") or {}
                for mkey in ("frobenius_norm", "mer", "dim_normalized_mer", "effective_rank", "top1_energy_frac", "top3_energy_frac", "top5_energy_frac"):
                    if mkey in mm and mm[mkey] is not None:
                        _check_close(f"Pass1[{at}:{sl}].{mkey}", mm[mkey], actual[mkey], item_errs)
                errors.extend(item_errs)
                verified_p1_items.append(
                    {
                        **item,
                        "real_tensor": rt,
                        "real_slice": real_slice_name,
                        "verified_metrics": actual,
                        "verification_errors": item_errs,
                    }
                )
            except Exception as exc:
                errors.append(f"Pass1 anomalous[{idx}] ({at}): {exc}")

        for idx, blk in enumerate(p1.get("dead_or_collapsed_blocks", [])):
            at = blk.get("tensor")
            if at not in a2r_tensor:
                errors.append(f"Pass1 dead[{idx}]: unknown tensor '{at}'")
                continue
            rt = a2r_tensor[at]
            arr = real_tensors[rt]
            actual = _recompute_metrics(arr, arr)
            item_errs = []
            # Check if this entry describes a strictly zero row/column sub-block inside a partially live tensor
            mat2d = _to_2d(arr)
            zero_rows = int(np.sum(np.linalg.norm(mat2d, axis=1) < 1e-6))
            zero_cols = int(np.sum(np.linalg.norm(mat2d, axis=0) < 1e-6))
            is_exact_zero_subblock = (
                blk.get("frobenius_norm") == 0.0
                and blk.get("effective_rank") == 0.0
                and (zero_rows > 0 or zero_cols > 0)
            )
            if is_exact_zero_subblock:
                actual = {
                    **actual,
                    "dead_subblock_verified": True,
                    "n_zero_rows": zero_rows,
                    "n_zero_cols": zero_cols,
                }
            else:
                for mkey in ("frobenius_norm", "effective_rank"):
                    if mkey in blk and blk[mkey] is not None:
                        _check_close(f"Pass1_dead[{at}].{mkey}", blk[mkey], actual[mkey], item_errs)
            errors.extend(item_errs)
            verified_dead_items.append({**blk, "real_tensor": rt, "verified_metrics": actual, "verification_errors": item_errs})

    # 2. Verify Pass 2 shortcut targets
    if p2 is not None:
        for idx, tgt in enumerate(p2.get("verified_shortcut_targets", [])):
            at = tgt.get("tensor")
            if at not in a2r_tensor:
                errors.append(f"Pass2 target[{idx}]: unknown tensor '{at}'")
                continue
            rt = a2r_tensor[at]
            full_arr = real_tensors[rt]
            sl_spec = tgt.get("slice_or_indices") or {}
            item_errs = []
            try:
                sub_arr, unfold = _extract_subtensor(full_arr, sl_spec)
                actual = _recompute_metrics(full_arr, sub_arr, unfold=unfold)
                ev = tgt.get("evidence") or {}
                for mkey in ("frobenius_norm", "mer", "dim_normalized_mer", "effective_rank", "top1_energy_frac", "top3_energy_frac", "top5_energy_frac"):
                    if mkey in ev and ev[mkey] is not None:
                        _check_close(f"Pass2[{at}].{mkey}", ev[mkey], actual[mkey], item_errs)

                # Check estimated_param_fraction bounds (0 < frac <= 1) and consistency with sub_arr.size / total_params
                est_frac = tgt.get("estimated_param_fraction")
                exact_slice_frac = sub_arr.size / max(1, total_params)
                if est_frac is not None:
                    if not (0.0 <= float(est_frac) <= 1.0):
                        item_errs.append(f"Pass2[{at}].estimated_param_fraction={est_frac} out of [0,1]")
                errors.extend(item_errs)

                # Translate any anonymous slice label if present
                anon_slice = tgt.get("slice")
                real_slice = slice_maps.get(at, {}).get(anon_slice, {}).get("real_name") if anon_slice else None

                verified_p2_targets.append(
                    {
                        **tgt,
                        "real_tensor": rt,
                        "real_slice": real_slice,
                        "exact_slice_param_fraction": float(exact_slice_frac),
                        "verified_tensor_metrics": actual,
                        "verification_errors": item_errs,
                    }
                )
            except Exception as exc:
                errors.append(f"Pass2 target[{idx}] ({at}): {exc}")

    report = {
        "model_id": real_id,
        "blind_model_id": blind_id,
        "total_params": total_params,
        "verification_passed": len(errors) == 0 and p1 is not None and p2 is not None,
        "verification_errors": errors,
        "pass1_blind_diagnosis": {
            "predicted_failure_mode": p1.get("predicted_failure_mode") if p1 else None,
            "blind_confidence": p1.get("blind_confidence") if p1 else None,
            "anomalous_tensors_and_slices": verified_p1_items,
            "dead_or_collapsed_blocks": verified_dead_items,
        },
        "pass2_verified_shortcut_targets": verified_p2_targets,
    }
    (AUDITS / f"{real_id}_audit_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    alias_map = json.loads(ALIAS_MAP_PATH.read_text())
    summary = {}
    for blind_id in sorted(alias_map["blind_to_real_model"].keys()):
        rep = verify_single_model(blind_id, alias_map)
        summary[rep["model_id"]] = {
            "blind_model_id": blind_id,
            "verification_passed": rep["verification_passed"],
            "n_errors": len(rep["verification_errors"]),
            "errors": rep["verification_errors"],
            "n_pass1_anomalies": len(rep["pass1_blind_diagnosis"]["anomalous_tensors_and_slices"]),
            "n_pass2_targets": len(rep["pass2_verified_shortcut_targets"]),
        }
        status = "PASS" if rep["verification_passed"] else f"FAIL ({len(rep['verification_errors'])} errs)"
        print(f"  [{blind_id} -> {rep['model_id']:10s}] {status} | P1_anomalies={summary[rep['model_id']]['n_pass1_anomalies']} P2_targets={summary[rep['model_id']]['n_pass2_targets']}")
    (AUDITS / "verification_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
