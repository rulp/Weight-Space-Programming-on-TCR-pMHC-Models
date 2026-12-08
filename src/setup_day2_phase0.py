"""Phase 0 (Idea B): Create immutable IMMREP23 calibration/locked split & checkpoint SHA-256 registry.

Writes:
  - configs/immrep23_split.json
  - configs/checkpoint_sha256.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
CONFIGS = BASE / "configs"
CONFIGS.mkdir(parents=True, exist_ok=True)

CAL_SEEN = ["RAKFKQLL", "GLCTLVAML", "IPSINVHHY", "IVTDFSVIK"]
CAL_UNSEEN = ["TDLGQNLLY", "SALPTNADLY"]
TEST_SEEN = [
    "GILGFVFTL",
    "EPLPQGQLTAY",
    "NLVPMVATV",
    "YVLDHLIVV",
    "RPHERNGFTVL",
    "QIKVRVDMV",
    "RPPIFIRRL",
    "TPRVTGGGAM",
    "YLQPRTFLL",
]
TEST_UNSEEN = [
    "VSDGGPNLY",
    "VTEHDTLLY",
    "VLEETSVML",
    "FTDALGIDEY",
    "TSDACMMTMY",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_split() -> dict:
    df = pd.read_csv(BASE / "data/immrep23/immrep23.csv")
    cal_set = set(CAL_SEEN + CAL_UNSEEN)
    test_set = set(TEST_SEEN + TEST_UNSEEN)
    all_epi = set(df["epitope"].unique())
    assert len(cal_set & test_set) == 0, "Calibration and test epitopes overlap!"
    assert cal_set | test_set == all_epi, f"Split mismatch: missing={all_epi - (cal_set | test_set)}"

    cal_mask = df["epitope"].isin(cal_set)
    test_mask = df["epitope"].isin(test_set)
    cal_idx = [int(i) for i in df.index[cal_mask].tolist()]
    test_idx = [int(i) for i in df.index[test_mask].tolist()]

    # Verify group alignment
    for ep in CAL_SEEN + TEST_SEEN:
        assert set(df.loc[df["epitope"] == ep, "group"]) == {"Seen"}, f"{ep} not Seen"
    for ep in CAL_UNSEEN + TEST_UNSEEN:
        assert set(df.loc[df["epitope"] == ep, "group"]) == {"Unseen"}, f"{ep} not Unseen"

    split = {
        "schema_version": "1.0",
        "dataset": "data/immrep23/immrep23.csv",
        "dataset_sha256": sha256_file(BASE / "data/immrep23/immrep23.csv"),
        "total_pairs": int(len(df)),
        "total_epitopes": int(len(all_epi)),
        "calibration": {
            "purpose": "Exclusive hyperparameter selection & guardrail checks inside Day-2 patching loop",
            "seen_epitopes": CAL_SEEN,
            "unseen_epitopes": CAL_UNSEEN,
            "n_epitopes": len(cal_set),
            "n_pairs": len(cal_idx),
            "n_seen_pairs": int(df.loc[df["epitope"].isin(CAL_SEEN)].shape[0]),
            "n_unseen_pairs": int(df.loc[df["epitope"].isin(CAL_UNSEEN)].shape[0]),
            "row_indices": cal_idx,
        },
        "locked_test": {
            "purpose": "Untouched final evaluation split — scored ONCE in Phase 4",
            "seen_epitopes": TEST_SEEN,
            "unseen_epitopes": TEST_UNSEEN,
            "n_epitopes": len(test_set),
            "n_pairs": len(test_idx),
            "n_seen_pairs": int(df.loc[df["epitope"].isin(TEST_SEEN)].shape[0]),
            "n_unseen_pairs": int(df.loc[df["epitope"].isin(TEST_UNSEEN)].shape[0]),
            "row_indices": test_idx,
        },
        "optional_extensions": {
            "tet_tcr_seqhd": "data/tet_tcr_seqhd/",
            "fingerprinting": "data/fingerprinting/",
        },
    }
    (CONFIGS / "immrep23_split.json").write_text(json.dumps(split, indent=2))
    return split


def build_checkpoint_hashes() -> dict:
    """Record SHA-256 of all exported float32 weights + upstream pretrained checkpoints."""
    records: dict[str, dict[str, str]] = {"exports": {}, "upstream_checkpoints": {}}
    models = ["ergo", "ergo_ii", "nettcr_2_2", "epact", "panpep", "titan", "sceptr"]
    for m in models:
        p = BASE / f"exports/{m}/weights.safetensors"
        records["exports"][m] = {
            "path": str(p.relative_to(BASE)),
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    upstream_candidates = {
        "ergo": BASE / "repos/ERGO/VDJDB_models/lstm_vdjdb1.pt",
        "ergo_ii": BASE / "repos/ERGO-II/Models/version_1veajht/_ckpt_epoch_10.ckpt",
        "epact": BASE / "checkpoints/epact/paired-cdr123-pmhc-binding/paired-cdr123-pmhc-binding-model-all.pt",
        "titan": BASE / "repos/TITAN/trained_model/weights/best_ROC-AUC_bimodal_mca.pt",
        "panpep_content_memory": BASE / "repos/PanPep/Requirements/Content_memory.pkl",
        "panpep_query": BASE / "repos/PanPep/Requirements/Query.pkl",
    }
    for name, p in upstream_candidates.items():
        if p.exists():
            records["upstream_checkpoints"][name] = {
                "path": str(p.relative_to(BASE)),
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

    # Also hash the 20 NetTCR-2.2 TFLite models collectively
    tflite_dir = BASE / "repos/NetTCR-2.2/models/nettcr_2_2_pan"
    if tflite_dir.exists():
        h = hashlib.sha256()
        tflites = sorted(tflite_dir.glob("*.tflite"))
        for tf_p in tflites:
            h.update(tf_p.name.encode())
            h.update(sha256_file(tf_p).encode())
        records["upstream_checkpoints"]["nettcr_2_2_pan_20_tflites"] = {
            "path": str(tflite_dir.relative_to(BASE)),
            "n_files": len(tflites),
            "combined_sha256": h.hexdigest(),
        }

    (CONFIGS / "checkpoint_sha256.json").write_text(json.dumps(records, indent=2))
    return records


def main() -> None:
    split = build_split()
    hashes = build_checkpoint_hashes()
    print(
        f"Saved configs/immrep23_split.json: cal={split['calibration']['n_epitopes']} epitopes "
        f"({split['calibration']['n_pairs']} pairs) | locked_test={split['locked_test']['n_epitopes']} "
        f"epitopes ({split['locked_test']['n_pairs']} pairs)"
    )
    print(
        f"Saved configs/checkpoint_sha256.json: {len(hashes['exports'])} exports + "
        f"{len(hashes['upstream_checkpoints'])} upstream checkpoints hashed"
    )


if __name__ == "__main__":
    main()
