"""Phase 1: Keras/TFLite Weight-Space Bridge for NetTCR-2.2 (20-model pan CNN ensemble).

Extracts all 20 official .tflite pan models into exports/nettcr_2_2/weights.safetensors +
layer_manifest.json with exact 7-branch semantic slices (pep, a1, a2, a3, b1, b2, b3 x k={1,3,5,7,9})
and verifies exact (<1e-5) pure-NumPy forward-pass parity against tf.lite.Interpreter on IMMREP23!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from safetensors.numpy import load_file, save_file

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from run_baseline_keras import encode_nettcr22_inputs, predict_single_tflite

PAN_CKPT_DIR = BASE / "repos/NetTCR-2.2/models/nettcr_2_2_pan/checkpoint"
EXPORTS_DIR = BASE / "exports/nettcr_2_2"
IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"

# Exact Conv1D ordering from repos/NetTCR-2.2/src/nettcr_archs.py lines 27-67:
# conv1d..conv1d_4 = pep (k=1,3,5,7,9), conv1d_5..9 = a1, ..., conv1d_30..34 = b3
BRANCHES = ["pep", "a1", "a2", "a3", "b1", "b2", "b3"]
KERNELS = [1, 3, 5, 7, 9]


def _conv_layer_name(branch_idx: int, k_idx: int) -> str:
    idx = branch_idx * 5 + k_idx
    return "conv1d" if idx == 0 else f"conv1d_{idx}"


def extract_single_tflite_weights(model_path: Path) -> dict[str, np.ndarray]:
    interp = tf.lite.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    by_name = {t["name"]: t["index"] for t in interp.get_tensor_details()}

    out: dict[str, np.ndarray] = {}
    for bi, br in enumerate(BRANCHES):
        for ki, k in enumerate(KERNELS):
            cname = _conv_layer_name(bi, ki)
            w_idx = by_name[f"model/{cname}/Conv1D"]
            b_idx = by_name[f"model/{cname}/BiasAdd/ReadVariableOp"]
            # TFLite stores Conv1D kernel as (out_ch=16, 1, k, in_ch=20) -> squeeze to (16, k, 20)
            w = interp.get_tensor(w_idx).astype(np.float32).squeeze(1)
            b = interp.get_tensor(b_idx).astype(np.float32)
            assert w.shape == (16, k, 20), f"Unexpected shape {w.shape} for {br}_k{k}"
            out[f"conv.{br}.k{k}.weight"] = np.ascontiguousarray(w)
            out[f"conv.{br}.k{k}.bias"] = np.ascontiguousarray(b)

    out["dense_hidden.weight"] = np.ascontiguousarray(interp.get_tensor(by_name["model/dense/MatMul"]).astype(np.float32))
    out["dense_hidden.bias"] = np.ascontiguousarray(
        interp.get_tensor(by_name["model/dense/BiasAdd/ReadVariableOp"]).astype(np.float32)
    )
    out["dense_out.weight"] = np.ascontiguousarray(interp.get_tensor(by_name["model/dense_1/MatMul"]).astype(np.float32))
    out["dense_out.bias"] = np.ascontiguousarray(
        interp.get_tensor(by_name["model/dense_1/BiasAdd/ReadVariableOp"]).astype(np.float32)
    )
    return out


def numpy_forward_nettcr22(weights: dict[str, np.ndarray], data_dict: dict[str, np.ndarray]) -> np.ndarray:
    """Exact pure-NumPy forward pass of NetTCR-2.2 from exported safetensors (enables instant WSP editing!)."""
    pooled_parts = []
    for br in BRANCHES:
        x = data_dict[br]  # (N, L, 20)
        n, seq_len, _ = x.shape
        for k in KERNELS:
            w = weights[f"conv.{br}.k{k}.weight"]  # (16, k, 20)
            b = weights[f"conv.{br}.k{k}.bias"]  # (16,)
            # 'same' padding with stride 1: pad_left = (k - 1) // 2, pad_right = k - 1 - pad_left
            pad_l = (k - 1) // 2
            pad_r = k - 1 - pad_l
            x_pad = np.pad(x, ((0, 0), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0.0)
            # Sliding windows: (N, L, k, 20)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=k, axis=1)
            # windows shape from sliding_window_view on axis=1 is (N, L, 20, k) -> transpose to (N, L, k, 20)
            windows = np.transpose(windows, (0, 1, 3, 2))
            conv_out = np.einsum("nlkc,fkc->nlf", windows, w, optimize=True) + b[None, None, :]
            conv_out = np.maximum(conv_out, 0.0)  # ReLU
            pooled_parts.append(conv_out.max(axis=1))  # GlobalMaxPooling1D -> (N, 16)

    cat = np.concatenate(pooled_parts, axis=1)  # (N, 560)
    h_pre = cat @ weights["dense_hidden.weight"].T + weights["dense_hidden.bias"][None, :]
    h = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -50.0, 50.0)))  # Sigmoid
    out_pre = h @ weights["dense_out.weight"].T + weights["dense_out.bias"][None, :]
    y = 1.0 / (1.0 + np.exp(-np.clip(out_pre, -50.0, 50.0)))
    return y.reshape(-1).astype(np.float32)


def main() -> None:
    tflite_files = sorted(PAN_CKPT_DIR.glob("*.tflite"))
    assert len(tflite_files) == 20, f"Expected 20 pan checkpoints, got {len(tflite_files)}"

    all_tensors: dict[str, np.ndarray] = {}
    fold_names: list[str] = []
    per_model_params = 0

    for path in tflite_files:
        fold = path.stem  # e.g. t.0.v.1
        fold_names.append(fold)
        w = extract_single_tflite_weights(path)
        per_model_params = sum(arr.size for arr in w.values())
        for k, arr in w.items():
            all_tensors[f"{fold}.{k}"] = arr

    # Also store stacked dense_hidden (20, 64, 560) and dense_out (20, 1, 64) for cross-ensemble consensus analysis
    all_tensors["ensemble.dense_hidden.weight"] = np.ascontiguousarray(
        np.stack([all_tensors[f"{f}.dense_hidden.weight"] for f in fold_names], axis=0)
    )
    all_tensors["ensemble.dense_out.weight"] = np.ascontiguousarray(
        np.stack([all_tensors[f"{f}.dense_out.weight"] for f in fold_names], axis=0)
    )

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_file(all_tensors, str(EXPORTS_DIR / "weights.safetensors"))

    # Exact 7-branch col_slices in dense_hidden.weight (64, 560): 5 kernels x 16 filters = 80 per branch
    col_slices = {br: [i * 80, (i + 1) * 80] for i, br in enumerate(BRANCHES)}
    audit_targets = [
        {
            "tensor": "ensemble.dense_hidden.weight",
            "shape": [20, 64, 560],
            "role": "ensemble_fusion_input_projection",
            "col_slices": col_slices,
        },
        {
            "tensor": "t.0.v.1.dense_hidden.weight",
            "shape": [64, 560],
            "role": "fusion_input_projection",
            "col_slices": col_slices,
        },
        {
            "tensor": "t.0.v.1.dense_out.weight",
            "shape": [1, 64],
            "role": "logit_readout",
        },
    ]
    for br in BRANCHES:
        for k in KERNELS:
            audit_targets.append(
                {
                    "tensor": f"t.0.v.1.conv.{br}.k{k}.weight",
                    "shape": [16, k, 20],
                    "role": f"blosum50_conv_{br}_k{k}",
                }
            )

    manifest = {
        "model_id": "nettcr_2_2",
        "framework": "tensorflow_keras_tflite",
        "architecture_family": "multiscale_cnn_dense",
        "sprint_priority_tier": 1,
        "checkpoint": "repos/NetTCR-2.2/models/nettcr_2_2_pan/checkpoint/*.tflite (20 models, no TCRbase)",
        "ensemble_folds": fold_names,
        "per_model_params": int(per_model_params),
        "total_params": int(per_model_params * len(fold_names)),
        "exported_params": int(sum(arr.size for arr in all_tensors.values())),
        "audit_targets": audit_targets,
    }
    (EXPORTS_DIR / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Round-trip & exact numerical forward-pass parity check on first 128 IMMREP23 pairs!
    reloaded = load_file(str(EXPORTS_DIR / "weights.safetensors"))
    df_sub = pd.read_csv(IMMREP_CSV).iloc[:128]
    data_dict = encode_nettcr22_inputs(df_sub)
    y_tflite = predict_single_tflite(tflite_files[0], data_dict)
    w0 = {k.replace(f"{fold_names[0]}.", "", 1): v for k, v in reloaded.items() if k.startswith(f"{fold_names[0]}.")}
    y_numpy = numpy_forward_nettcr22(w0, data_dict)
    max_diff = float(np.max(np.abs(y_tflite - y_numpy)))
    assert max_diff < 1e-5, f"Parity mismatch {max_diff}!"
    print(
        f"  [nettcr_2_2] exported 20 folds ({per_model_params:,d} params/model, {manifest['total_params']:,d} total) | "
        f"TFLite vs pure-NumPy max|diff| = {max_diff:.2e} | verified OK"
    )


if __name__ == "__main__":
    main()
