"""Phase 3 Step 3.1: Build Strict-Blind Bundles + Private Alias Map.

Generates neutral, leakage-audited blind bundles (model_A .. model_G) from:
  - exports/<model_id>/{weights.safetensors,layer_manifest.json}
  - audits/<model_id>_svd_cache.npz

Outputs:
  - audits/blind_bundles/model_{A..G}/{weights.safetensors,svd_cache.npz,blind_manifest.json}
  - /tmp/wsp_blind/model_{A..G}/  (read-only mirror for strict subagent isolation)
  - audits/private_alias_map.json (STRICTLY outside blind folders; never copied to /tmp)

Runs an automated leakage scanner to guarantee ZERO model names, biological/modality terms,
or benchmark metrics appear anywhere inside any blind bundle.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import stat
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

BASE = Path(__file__).resolve().parent.parent
EXPORTS = BASE / "exports"
AUDITS = BASE / "audits"
BLIND_ARCHIVE = AUDITS / "blind_bundles"
BLIND_TMP = Path("/tmp/wsp_blind")
PRIVATE_ALIAS_MAP = AUDITS / "private_alias_map.json"

MODEL_IDS = ["ergo", "ergo_ii", "nettcr_2_2", "titan", "panpep", "sceptr", "epact"]
BLIND_LABELS = [f"model_{ch}" for ch in "ABCDEFG"]
SHUFFLE_SEED = 20261202

# Substrings that MUST NEVER appear in any blind bundle key, filename, or manifest string
FORBIDDEN_SUBSTRINGS = [
    "ergo", "nettcr", "titan", "panpep", "sceptr", "epact",
    "tcr", "pep", "mhc", "hla", "cdr", "blosum", "smiles", "ntm",
    "vdj", "immrep", "viral", "epitope", "ligand", "receptor",
    "alpha", "beta", "germline", "context_attn", "projector",
    "ensemble", "autoencoder", "lstm", "conv1d", "self_attn",
    "fingerprinting", "pauc", "spearman", "shortcut", "query",
    "memory", "basis", "compartment", "coembedding", "fusion", "logit",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _neutral_role(shape: list[int]) -> str:
    ndim = len(shape)
    if ndim == 0:
        return "tensor_0d"
    if ndim == 1:
        return "vector_1d"
    if ndim == 2:
        return "matrix_2d"
    return f"tensor_{ndim}d"


def _neutral_suffix(shape: list[int]) -> str:
    return "weight" if len(shape) >= 2 else "bias"


def _assert_no_leakage(blind_id: str, manifest: dict[str, Any], st_keys: list[str], npz_keys: list[str]) -> None:
    blob = "\n".join([json.dumps(manifest), *st_keys, *npz_keys]).lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in blob, f"LEAKAGE DETECTED in {blind_id}: forbidden token '{bad}' found!"


def _chmod_ro_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        Path(dirpath).chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _rmtree_force(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        Path(dirpath).chmod(0o755)
        for fn in filenames:
            (Path(dirpath) / fn).chmod(0o644)
    shutil.rmtree(root)


def build_all() -> dict[str, Any]:
    rng = random.Random(SHUFFLE_SEED)
    shuffled_models = list(MODEL_IDS)
    rng.shuffle(shuffled_models)

    _rmtree_force(BLIND_ARCHIVE)
    _rmtree_force(BLIND_TMP)
    BLIND_ARCHIVE.mkdir(parents=True, exist_ok=True)
    BLIND_TMP.mkdir(parents=True, exist_ok=True)
    (AUDITS / "blind_pass1").mkdir(parents=True, exist_ok=True)
    (AUDITS / "blind_pass2").mkdir(parents=True, exist_ok=True)

    alias_map: dict[str, Any] = {
        "shuffle_seed": SHUFFLE_SEED,
        "blind_to_real_model": {},
        "real_to_blind_model": {},
        "models": {},
    }

    for blind_id, real_id in zip(BLIND_LABELS, shuffled_models):
        exp_dir = EXPORTS / real_id
        raw_tensors = load_file(str(exp_dir / "weights.safetensors"))
        raw_manifest = json.loads((exp_dir / "layer_manifest.json").read_text())
        raw_svd = dict(np.load(AUDITS / f"{real_id}_svd_cache.npz"))

        # Deterministically shuffle tensor order per model so tensor index doesn't leak layer depth/order
        real_keys = list(raw_tensors.keys())
        rng.shuffle(real_keys)

        real_to_alias: dict[str, str] = {}
        alias_to_real: dict[str, str] = {}
        aliased_tensors: dict[str, np.ndarray] = {}

        for idx, rkey in enumerate(real_keys):
            arr = raw_tensors[rkey]
            akey = f"T{idx}_{_neutral_suffix(list(arr.shape))}"
            real_to_alias[rkey] = akey
            alias_to_real[akey] = rkey
            aliased_tensors[akey] = np.ascontiguousarray(arr)

        # Build strictly neutral audit_targets with anonymous slice_0..slice_k
        blind_targets: list[dict[str, Any]] = []
        slice_maps: dict[str, dict[str, dict[str, Any]]] = {}  # alias_tensor -> {slice_i -> {real_name, axis, range}}

        # Shuffle target order as well
        raw_targets = list(raw_manifest["audit_targets"])
        rng.shuffle(raw_targets)

        for tgt in raw_targets:
            rkey = tgt["tensor"]
            akey = real_to_alias[rkey]
            entry: dict[str, Any] = {
                "tensor": akey,
                "shape": list(tgt["shape"]),
                "kind": _neutral_role(list(tgt["shape"])),
            }
            if "col_slices" in tgt:
                col_items = list(tgt["col_slices"].items())
                # Keep slice ranges sorted by start index (purely geometric, neutral names slice_0..k)
                col_items.sort(key=lambda kv: kv[1][0])
                anon_cols: dict[str, list[int]] = {}
                slice_maps.setdefault(akey, {})
                for si, (real_sname, rng_pair) in enumerate(col_items):
                    aname = f"slice_{si}"
                    anon_cols[aname] = list(rng_pair)
                    slice_maps[akey][aname] = {"real_name": real_sname, "axis": "col", "range": list(rng_pair)}
                entry["col_slices"] = anon_cols
            if "row_slices" in tgt:
                row_items = list(tgt["row_slices"].items())
                row_items.sort(key=lambda kv: kv[1][0])
                anon_rows: dict[str, list[int]] = {}
                slice_maps.setdefault(akey, {})
                for si, (real_sname, rng_pair) in enumerate(row_items):
                    aname = f"row_slice_{si}"
                    anon_rows[aname] = list(rng_pair)
                    slice_maps[akey][aname] = {"real_name": real_sname, "axis": "row", "range": list(rng_pair)}
                entry["row_slices"] = anon_rows
            blind_targets.append(entry)

        # Neutralize SVD cache keys (group by prefix before _U/_S/_Vt)
        svd_prefixes: dict[str, list[str]] = {}
        for sk in raw_svd:
            for suf in ("_U", "_S", "_Vt"):
                if sk.endswith(suf):
                    pref = sk[: -len(suf)]
                    svd_prefixes.setdefault(pref, []).append(suf)
                    break

        pref_list = list(svd_prefixes.keys())
        rng.shuffle(pref_list)
        aliased_svd: dict[str, np.ndarray] = {}
        svd_alias_to_real: dict[str, str] = {}
        svd_manifest_entries: list[dict[str, Any]] = []

        for pi, rpref in enumerate(pref_list):
            apref = f"S{pi}"
            svd_alias_to_real[apref] = rpref
            parts = sorted(svd_prefixes[rpref])
            shapes_info = {}
            for suf in parts:
                arr = np.ascontiguousarray(raw_svd[f"{rpref}{suf}"])
                aliased_svd[f"{apref}{suf}"] = arr
                shapes_info[f"{apref}{suf}"] = list(arr.shape)
            svd_manifest_entries.append({"svd_prefix": apref, "arrays": shapes_info})

        blind_manifest: dict[str, Any] = {
            "blind_model_id": blind_id,
            "num_tensors": len(aliased_tensors),
            "exported_params": int(raw_manifest["exported_params"]),
            "total_params": int(raw_manifest["total_params"]),
            "primary_targets": blind_targets,
            "all_tensor_shapes": {k: list(v.shape) for k, v in aliased_tensors.items()},
            "cached_svd_blocks": svd_manifest_entries,
        }

        _assert_no_leakage(blind_id, blind_manifest, list(aliased_tensors.keys()), list(aliased_svd.keys()))

        # Write canonical archive bundle
        arch_dir = BLIND_ARCHIVE / blind_id
        arch_dir.mkdir(parents=True, exist_ok=True)
        save_file(aliased_tensors, str(arch_dir / "weights.safetensors"))
        np.savez_compressed(arch_dir / "svd_cache.npz", **aliased_svd)
        (arch_dir / "blind_manifest.json").write_text(json.dumps(blind_manifest, indent=2))

        # Mirror read-only copy to /tmp/wsp_blind/<blind_id>/
        tmp_dir = BLIND_TMP / blind_id
        shutil.copytree(arch_dir, tmp_dir)
        _chmod_ro_tree(tmp_dir)

        alias_map["blind_to_real_model"][blind_id] = real_id
        alias_map["real_to_blind_model"][real_id] = blind_id
        alias_map["models"][blind_id] = {
            "real_model_id": real_id,
            "alias_to_real_tensor": alias_to_real,
            "real_to_alias_tensor": real_to_alias,
            "slice_maps": slice_maps,
            "svd_alias_to_real": svd_alias_to_real,
            "bundle_sha256": {
                "weights.safetensors": _sha256(arch_dir / "weights.safetensors"),
                "svd_cache.npz": _sha256(arch_dir / "svd_cache.npz"),
                "blind_manifest.json": _sha256(arch_dir / "blind_manifest.json"),
            },
        }
        print(
            f"  [{blind_id}] built cleanly ({len(aliased_tensors):4d} tensors, "
            f"{len(blind_targets):2d} targets, {len(svd_manifest_entries):2d} SVD blocks) | leakage scan PASSED"
        )

    PRIVATE_ALIAS_MAP.write_text(json.dumps(alias_map, indent=2))
    print(f"\nSaved private de-anonymization key -> {PRIVATE_ALIAS_MAP}")
    print(f"Read-only subagent bundles ready at -> {BLIND_TMP}/model_{{A..G}}/")
    return alias_map


if __name__ == "__main__":
    build_all()
