"""Run locked Baseline Pretrained inference for NetTCR-2.2 (pan 20-model ensemble) on IMMREP23.

Executes inside .venv_keras using the official TFLite pan checkpoints in
repos/NetTCR-2.2/models/nettcr_2_2_pan/checkpoint/ (pure CNN ensemble, NO TCRbase blend).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from eval_metrics import evaluate_grouped_pauc01, save_baseline_predictions, update_baseline_summary

IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"
PAN_CKPT_DIR = BASE / "repos/NetTCR-2.2/models/nettcr_2_2_pan/checkpoint"

# Exact BLOSUM50_20aa matrix from NetTCR-2.2/src/keras_utils.py
BLOSUM50_20AA = {
    "A": np.array((5, -2, -1, -2, -1, -1, -1, 0, -2, -1, -2, -1, -1, -3, -1, 1, 0, -3, -2, 0), dtype=np.float32),
    "R": np.array((-2, 7, -1, -2, -4, 1, 0, -3, 0, -4, -3, 3, -2, -3, -3, -1, -1, -3, -1, -3), dtype=np.float32),
    "N": np.array((-1, -1, 7, 2, -2, 0, 0, 0, 1, -3, -4, 0, -2, -4, -2, 1, 0, -4, -2, -3), dtype=np.float32),
    "D": np.array((-2, -2, 2, 8, -4, 0, 2, -1, -1, -4, -4, -1, -4, -5, -1, 0, -1, -5, -3, -4), dtype=np.float32),
    "C": np.array((-1, -4, -2, -4, 13, -3, -3, -3, -3, -2, -2, -3, -2, -2, -4, -1, -1, -5, -3, -1), dtype=np.float32),
    "Q": np.array((-1, 1, 0, 0, -3, 7, 2, -2, 1, -3, -2, 2, 0, -4, -1, 0, -1, -1, -1, -3), dtype=np.float32),
    "E": np.array((-1, 0, 0, 2, -3, 2, 6, -3, 0, -4, -3, 1, -2, -3, -1, -1, -1, -3, -2, -3), dtype=np.float32),
    "G": np.array((0, -3, 0, -1, -3, -2, -3, 8, -2, -4, -4, -2, -3, -4, -2, 0, -2, -3, -3, -4), dtype=np.float32),
    "H": np.array((-2, 0, 1, -1, -3, 1, 0, -2, 10, -4, -3, 0, -1, -1, -2, -1, -2, -3, 2, -4), dtype=np.float32),
    "I": np.array((-1, -4, -3, -4, -2, -3, -4, -4, -4, 5, 2, -3, 2, 0, -3, -3, -1, -3, -1, 4), dtype=np.float32),
    "L": np.array((-2, -3, -4, -4, -2, -2, -3, -4, -3, 2, 5, -3, 3, 1, -4, -3, -1, -2, -1, 1), dtype=np.float32),
    "K": np.array((-1, 3, 0, -1, -3, 2, 1, -2, 0, -3, -3, 6, -2, -4, -1, 0, -1, -3, -2, -3), dtype=np.float32),
    "M": np.array((-1, -2, -2, -4, -2, 0, -2, -3, -1, 2, 3, -2, 7, 0, -3, -2, -1, -1, 0, 1), dtype=np.float32),
    "F": np.array((-3, -3, -4, -5, -2, -4, -3, -4, -1, 0, 1, -4, 0, 8, -4, -3, -2, 1, 4, -1), dtype=np.float32),
    "P": np.array((-1, -3, -2, -1, -4, -1, -1, -2, -2, -3, -4, -1, -3, -4, 10, -1, -1, -4, -3, -3), dtype=np.float32),
    "S": np.array((1, -1, 1, 0, -1, 0, -1, 0, -1, -3, -3, 0, -2, -3, -1, 5, 2, -4, -2, -2), dtype=np.float32),
    "T": np.array((0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 2, 5, -3, -2, 0), dtype=np.float32),
    "W": np.array((-3, -3, -4, -5, -5, -1, -3, -3, -3, -3, -2, -3, -1, 1, -4, -4, -3, 15, 2, -3), dtype=np.float32),
    "Y": np.array((-2, -1, -2, -3, -3, -1, -2, -3, 2, -1, -1, -2, 0, 4, -3, -2, -2, 2, 8, -1), dtype=np.float32),
    "V": np.array((0, -3, -3, -4, -1, -3, -3, -4, -4, 4, 1, -3, 1, -1, -3, -2, 0, -3, -1, 5), dtype=np.float32),
}


def enc_list_bl_max_len(aa_seqs, max_seq_len: int, pad_value: float = -5.0) -> np.ndarray:
    n_seqs = len(aa_seqs)
    enc = np.full((n_seqs, max_seq_len, 20), pad_value, dtype=np.float32)
    for i, seq in enumerate(aa_seqs):
        s = str(seq)[:max_seq_len]
        for j, aa in enumerate(s):
            vec = BLOSUM50_20AA.get(aa)
            if vec is not None:
                enc[i, j] = vec
    return enc


def encode_nettcr22_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Encode peptide + 6 CDR loops with BLOSUM50 / 5 exactly as in NetTCR-2.2/src/predict.py."""
    return {
        "pep": enc_list_bl_max_len(df["epitope"], 12) / 5.0,
        "a1": enc_list_bl_max_len(df["cdr1a"], 7) / 5.0,
        "a2": enc_list_bl_max_len(df["cdr2a"], 8) / 5.0,
        "a3": enc_list_bl_max_len(df["cdr3a"], 22) / 5.0,
        "b1": enc_list_bl_max_len(df["cdr1b"], 6) / 5.0,
        "b2": enc_list_bl_max_len(df["cdr2b"], 7) / 5.0,
        "b3": enc_list_bl_max_len(df["cdr3b"], 23) / 5.0,
    }


def predict_single_tflite(model_path: Path, data_dict: dict[str, np.ndarray]) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    n = data_dict["pep"].shape[0]

    for inp in input_details:
        interpreter.resize_tensor_input(inp["index"], [n, int(inp["shape"][1]), int(inp["shape"][2])])
    interpreter.allocate_tensors()

    for inp in input_details:
        key = inp["name"].split(":")[0].split("_")[-1]
        interpreter.set_tensor(inp["index"], data_dict[key])

    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]["index"]).reshape(-1).astype(np.float32)


def main() -> None:
    df = pd.read_csv(IMMREP_CSV)
    tflite_files = sorted(PAN_CKPT_DIR.glob("*.tflite"))
    assert len(tflite_files) > 0, f"No .tflite checkpoints found in {PAN_CKPT_DIR}"

    print(f"Running NetTCR-2.2 pan ensemble ({len(tflite_files)} models) on IMMREP23 ({len(df)} pairs)...")
    data_dict = encode_nettcr22_inputs(df)

    all_preds = np.stack([predict_single_tflite(p, data_dict) for p in tflite_files], axis=0)
    mean_preds = all_preds.mean(axis=0)

    out_df = df[["id", "epitope", "group", "label"]].copy()
    out_df["score"] = mean_preds
    pred_path = save_baseline_predictions("nettcr_2_2", "immrep23", out_df, BASE / "baseline_scores")
    metrics = evaluate_grouped_pauc01(out_df)
    metrics["n_ensemble_models"] = len(tflite_files)
    metrics["mode"] = "pan_cnn_only_no_tcrbase"
    update_baseline_summary("nettcr_2_2", "immrep23", metrics, BASE / "baseline_scores/summary.json")

    seen = metrics["groups"]["Seen"]["macro_pauc01"]
    unseen = metrics["groups"]["Unseen"]["macro_pauc01"]
    print(f"  [nettcr_2_2] Seen Macro pAUC_0.1 = {seen:.4f} | Unseen Macro pAUC_0.1 = {unseen:.4f} | saved -> {pred_path.name}")


if __name__ == "__main__":
    main()
