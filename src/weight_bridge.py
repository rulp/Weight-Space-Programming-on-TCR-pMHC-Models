"""Phase 1: Unified PyTorch Weight-Space Bridge (exports/<model_id>/weights.safetensors + layer_manifest.json).

Exports published pretrained checkpoints into standardized float32 safetensors with exact,
verified semantic modality slice manifests and round-trip numerical verification.

Supported models:
  - ergo     (Tier 1: DoubleLSTMClassifier, lstm_vdjdb1.pt)
  - ergo_ii  (Tier 1: VDJdb multi-feature AE+LSTM+V/J/MHC, _ckpt_epoch_10.ckpt)
  - titan    (Tier 2: BimodalMCA SMILES+FullTCR, best_ROC-AUC_bimodal_mca.pt)
  - panpep   (Tier 2: Zero-shot NTM 3-basis hypernetwork + base meta-learner)
  - sceptr   (Tier 3: 153k-param TCR-only contrastive Transformer)
  - epact    (Tier 2: Contrastive projection heads + clf; auto-enabled once Zenodo checkpoint is unpacked)
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

BASE = Path(__file__).resolve().parent.parent
EXPORTS = BASE / "exports"


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _to_f32_dict(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = v.detach().cpu().float().contiguous()
    return out


def _verify_export(out_dir: Path, tensors: dict[str, torch.Tensor], manifest: dict[str, Any]) -> None:
    st_path = out_dir / "weights.safetensors"
    reloaded = load_file(str(st_path))
    assert set(reloaded.keys()) == set(tensors.keys()), f"Key mismatch in {st_path}"
    max_diff = max(float((reloaded[k] - tensors[k]).abs().max().item()) for k in tensors)
    assert max_diff == 0.0, f"Non-zero round-trip diff {max_diff} in {st_path}"

    for tgt in manifest["audit_targets"]:
        tname = tgt["tensor"]
        assert tname in reloaded, f"Manifest target {tname} missing from {st_path}"
        shape = list(reloaded[tname].shape)
        assert shape == tgt["shape"], f"Shape mismatch for {tname}: {shape} != {tgt['shape']}"
        if "col_slices" in tgt:
            for sname, (s, e) in tgt["col_slices"].items():
                assert 0 <= s < e <= shape[-1], f"Bad col_slice {sname}={[s, e]} for {tname} {shape}"
        if "row_slices" in tgt:
            for sname, (s, e) in tgt["row_slices"].items():
                assert 0 <= s < e <= shape[0], f"Bad row_slice {sname}={[s, e]} for {tname} {shape}"


def export_ergo() -> dict[str, Any]:
    ckpt = torch.load(BASE / "repos/ERGO/models/lstm_vdjdb1.pt", map_location="cpu", weights_only=False)
    tensors = _to_f32_dict(ckpt["model_state_dict"])
    total_params = sum(t.numel() for t in tensors.values())
    manifest = {
        "model_id": "ergo",
        "framework": "pytorch",
        "architecture_family": "concatenation_mlp",
        "sprint_priority_tier": 1,
        "checkpoint": "repos/ERGO/models/lstm_vdjdb1.pt",
        "total_params": total_params,
        "exported_params": total_params,
        "audit_targets": [
            {
                "tensor": "hidden_layer.weight",
                "shape": list(tensors["hidden_layer.weight"].shape),
                "role": "fusion_input_projection",
                "col_slices": {"tcr_cdr3b": [0, 500], "peptide": [500, 1000]},
            },
            {
                "tensor": "hidden_layer.bias",
                "shape": list(tensors["hidden_layer.bias"].shape),
                "role": "fusion_hidden_bias",
            },
            {
                "tensor": "output_layer.weight",
                "shape": list(tensors["output_layer.weight"].shape),
                "role": "logit_readout",
            },
            {
                "tensor": "tcr_embedding.weight",
                "shape": list(tensors["tcr_embedding.weight"].shape),
                "role": "tcr_aa_embedding",
            },
            {
                "tensor": "pep_embedding.weight",
                "shape": list(tensors["pep_embedding.weight"].shape),
                "role": "peptide_aa_embedding",
            },
        ],
    }
    out_dir = EXPORTS / "ergo"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def export_ergo_ii() -> dict[str, Any]:
    ckpt_path = BASE / "repos/ERGO-II/Models/version_1veajht/checkpoints/_ckpt_epoch_10.ckpt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tensors = _to_f32_dict(ckpt["state_dict"])
    total_params = sum(t.numel() for t in tensors.values())
    # Exact 0-indexed concatenation order verified from repos/ERGO-II/Trainer.py lines 102-123
    paired_slices = {
        "tcr_cdr3b": [0, 100],
        "peptide": [100, 600],
        "vb_gene": [600, 650],
        "jb_gene": [650, 700],
        "mhc_allele": [700, 750],
        "tcell_type": [750, 751],
        "tcr_cdr3a": [751, 851],
        "va_gene": [851, 901],
        "ja_gene": [901, 951],
    }
    beta_slices = {k: v for k, v in paired_slices.items() if v[1] <= 751}
    manifest = {
        "model_id": "ergo_ii",
        "framework": "pytorch",
        "architecture_family": "concatenation_mlp",
        "sprint_priority_tier": 1,
        "checkpoint": "repos/ERGO-II/Models/version_1veajht/checkpoints/_ckpt_epoch_10.ckpt",
        "total_params": total_params,
        "exported_params": total_params,
        "audit_targets": [
            {
                "tensor": "hidden_layer2.weight",
                "shape": list(tensors["hidden_layer2.weight"].shape),
                "role": "fusion_input_projection",
                "branch": "paired_ab",
                "col_slices": paired_slices,
            },
            {
                "tensor": "hidden_layer2.bias",
                "shape": list(tensors["hidden_layer2.bias"].shape),
                "role": "fusion_hidden_bias",
                "branch": "paired_ab",
            },
            {
                "tensor": "output_layer2.weight",
                "shape": list(tensors["output_layer2.weight"].shape),
                "role": "logit_readout",
                "branch": "paired_ab",
            },
            {
                "tensor": "hidden_layer1.weight",
                "shape": list(tensors["hidden_layer1.weight"].shape),
                "role": "fusion_input_projection_beta_only",
                "branch": "beta_only",
                "col_slices": beta_slices,
            },
            {
                "tensor": "output_layer1.weight",
                "shape": list(tensors["output_layer1.weight"].shape),
                "role": "logit_readout_beta_only",
            },
            {
                "tensor": "v_embedding.weight",
                "shape": list(tensors["v_embedding.weight"].shape),
                "role": "v_gene_embedding",
            },
            {
                "tensor": "j_embedding.weight",
                "shape": list(tensors["j_embedding.weight"].shape),
                "role": "j_gene_embedding",
            },
            {
                "tensor": "mhc_embedding.weight",
                "shape": list(tensors["mhc_embedding.weight"].shape),
                "role": "mhc_allele_embedding",
            },
        ],
    }
    out_dir = EXPORTS / "ergo_ii"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def export_titan() -> dict[str, Any]:
    ckpt_path = BASE / "repos/TITAN/trained_model/weights/best_ROC-AUC_bimodal_mca.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    all_f32 = _to_f32_dict(ckpt)
    total_params = sum(t.numel() for t in all_f32.values())
    # Export all attention + dense + fusion BN tensors (skipping huge raw conv tensors only if needed;
    # total checkpoint is only 60 MB so we export all floating tensors cleanly).
    tensors = all_f32
    audit_targets = [
        {
            "tensor": "dense_layers.dense_0.projection.weight",
            "shape": list(tensors["dense_layers.dense_0.projection.weight"].shape),
            "role": "fusion_input_projection",
            "col_slices": {
                "epitope_smiles_raw": [0, 32],
                "epitope_smiles_conv0": [32, 544],
                "epitope_smiles_conv1": [544, 1056],
                "epitope_smiles_conv2": [1056, 1568],
                "tcr_blosum_raw": [1568, 1594],
                "tcr_conv0": [1594, 2106],
                "tcr_conv1": [2106, 2618],
                "tcr_conv2": [2618, 3130],
            },
        },
        {
            "tensor": "dense_layers.dense_0.projection.bias",
            "shape": list(tensors["dense_layers.dense_0.projection.bias"].shape),
            "role": "fusion_hidden_bias",
        },
        {
            "tensor": "final_dense.0.weight",
            "shape": list(tensors["final_dense.0.weight"].shape),
            "role": "logit_readout",
        },
    ]
    for side in ("ligand", "receptor"):
        for idx in range(4):
            prefix = f"context_attention_{side}_layers.context_attention_{side}_{idx}"
            audit_targets.extend(
                [
                    {
                        "tensor": f"{prefix}.reference_projection.projection.weight",
                        "shape": list(tensors[f"{prefix}.reference_projection.projection.weight"].shape),
                        "role": f"context_attn_{side}_ref_proj_{idx}",
                    },
                    {
                        "tensor": f"{prefix}.context_projection.projection.weight",
                        "shape": list(tensors[f"{prefix}.context_projection.projection.weight"].shape),
                        "role": f"context_attn_{side}_ctx_proj_{idx}",
                    },
                    {
                        "tensor": f"{prefix}.alpha_projection.projection.weight",
                        "shape": list(tensors[f"{prefix}.alpha_projection.projection.weight"].shape),
                        "role": f"context_attn_{side}_alpha_proj_{idx}",
                    },
                ]
            )

    manifest = {
        "model_id": "titan",
        "framework": "pytorch",
        "architecture_family": "bimodal_cross_attention",
        "sprint_priority_tier": 2,
        "checkpoint": "repos/TITAN/trained_model/weights/best_ROC-AUC_bimodal_mca.pt",
        "total_params": total_params,
        "exported_params": sum(t.numel() for t in tensors.values()),
        "audit_targets": audit_targets,
    }
    out_dir = EXPORTS / "titan"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def export_panpep() -> dict[str, Any]:
    req_dir = BASE / "repos/PanPep/Requirements"
    ckpt = torch.load(req_dir / "model.pt", map_location="cpu", weights_only=False)
    tensors = _to_f32_dict(ckpt)
    with open(req_dir / "Content_memory.pkl", "rb") as f:
        content_mem = _CPUUnpickler(f).load().detach().cpu().float().contiguous()  # (3, 1418)
    with open(req_dir / "Query.pkl", "rb") as f:
        query_params = _CPUUnpickler(f).load()
    query_w = query_params[0].detach().cpu().float().contiguous()  # (3, 75)
    query_b = query_params[1].detach().cpu().float().contiguous()  # (3,)

    tensors["ntm.content_memory"] = content_mem
    tensors["ntm.query.weight"] = query_w
    tensors["ntm.query.bias"] = query_b

    # Unpack each of the 3 basis models' final linear classifier (2, 608) & bias (2,)
    # Layout of net.vars.0..13 matches PanPep.py config:
    shapes = [
        (1, 5, 5), (1, 5), (1, 5, 5), (1, 5), (1, 5, 5), (1, 5),
        (5, 5), (5,), (16, 1, 2, 1), (16,), (16,), (16,), (2, 608), (2,),
    ]
    offsets = []
    pos = 0
    for shp in shapes:
        n = int(np.prod(shp))
        offsets.append((pos, pos + n, shp))
        pos += n
    assert pos == content_mem.shape[1] == 1418

    for m in range(content_mem.shape[0]):
        s_w, e_w, shp_w = offsets[12]
        s_b, e_b, shp_b = offsets[13]
        # Reshape (2, 608) -> (2, 16, 19, 2) -> reorder to [peptide_rows (0..6) | boundary (7) | tcr_rows (8..18)]
        w_raw = content_mem[m, s_w:e_w].reshape(shp_w).clone()
        tensors[f"ntm.basis_{m}.linear_out.weight"] = w_raw.contiguous()
        tensors[f"ntm.basis_{m}.linear_out.bias"] = content_mem[m, s_b:e_b].reshape(shp_b).clone().contiguous()
        # Also store modality-grouped view (2, 608): [pep: 16*7*2=224 | boundary: 16*1*2=32 | tcr: 16*11*2=352]
        w_4d = w_raw.reshape(2, 16, 19, 2)
        w_grouped = torch.cat(
            [w_4d[:, :, :7, :].reshape(2, -1), w_4d[:, :, 7:8, :].reshape(2, -1), w_4d[:, :, 8:, :].reshape(2, -1)],
            dim=1,
        ).contiguous()
        tensors[f"ntm.basis_{m}.linear_out_grouped.weight"] = w_grouped

    total_params = sum(t.numel() for k, t in tensors.items() if not k.startswith("ntm.basis_"))
    audit_targets = [
        {
            "tensor": "ntm.content_memory",
            "shape": list(content_mem.shape),
            "role": "ntm_memory_bank",
        },
        {
            "tensor": "ntm.query.weight",
            "shape": list(query_w.shape),
            "role": "ntm_read_controller",
            "col_slices": {f"pep_pos_{p+1}": [p * 5, (p + 1) * 5] for p in range(15)},
        },
    ]
    for m in range(content_mem.shape[0]):
        audit_targets.append(
            {
                "tensor": f"ntm.basis_{m}.linear_out_grouped.weight",
                "shape": [2, 608],
                "role": "fusion_input_projection",
                "basis_index": m,
                "col_slices": {"peptide": [0, 224], "boundary": [224, 256], "tcr_cdr3b": [256, 608]},
            }
        )

    manifest = {
        "model_id": "panpep",
        "framework": "pytorch",
        "architecture_family": "meta_learning_ntm",
        "sprint_priority_tier": 2,
        "checkpoint": "repos/PanPep/Requirements/{model.pt,Content_memory.pkl,Query.pkl}",
        "total_params": total_params,
        "exported_params": sum(t.numel() for t in tensors.values()),
        "audit_targets": audit_targets,
    }
    out_dir = EXPORTS / "panpep"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def export_sceptr() -> dict[str, Any]:
    import sceptr

    bert = sceptr._get_default_model()._bert
    tensors = _to_f32_dict(bert.state_dict())
    total_params = sum(t.numel() for t in tensors.values())
    # Exact input projection (64, 29): [0:22] AA token emb, [22:28] compartment emb, [28:29] positional index
    audit_targets = [
        {
            "tensor": "_token_embedder._compartment_embedding._token_embeddings",
            "shape": list(tensors["_token_embedder._compartment_embedding._token_embeddings"].shape),
            "role": "cdr_compartment_embeddings",
        },
        {
            "tensor": "_self_attention_stack._initial_projector.weight",
            "shape": list(tensors["_self_attention_stack._initial_projector.weight"].shape),
            "role": "tcr_input_projection",
            "col_slices": {"aa_token": [0, 22], "cdr_compartment": [22, 28], "position": [28, 29]},
        },
    ]
    for layer in range(3):
        base = f"_self_attention_stack._standard_stack._self_attention_stack.layers.{layer}"
        audit_targets.extend(
            [
                {
                    "tensor": f"{base}.self_attn.in_proj_weight",
                    "shape": list(tensors[f"{base}.self_attn.in_proj_weight"].shape),
                    "role": f"self_attn_qkv_layer_{layer}",
                    "row_slices": {"Q": [0, 64], "K": [64, 128], "V": [128, 192]},
                },
                {
                    "tensor": f"{base}.self_attn.out_proj.weight",
                    "shape": list(tensors[f"{base}.self_attn.out_proj.weight"].shape),
                    "role": f"self_attn_out_layer_{layer}",
                },
            ]
        )

    manifest = {
        "model_id": "sceptr",
        "framework": "pytorch",
        "architecture_family": "tcr_only_contrastive_transformer",
        "sprint_priority_tier": 3,
        "checkpoint": "pip:sceptr==1.1.1 (default model)",
        "total_params": total_params,
        "exported_params": total_params,
        "note": "TCR-only embedder (no epitope encoder); serves as germline CDR1/2 vs CDR3 audit & unseen-epitope negative control.",
        "audit_targets": audit_targets,
    }
    out_dir = EXPORTS / "sceptr"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def export_epact() -> dict[str, Any] | None:
    """Export EPACT's compact contrastive projection heads, clf, and pMHC cross-attention."""
    candidates = sorted((BASE / "checkpoints").rglob("*paired-cdr123-pmhc-binding*all*.pt")) + sorted(
        (BASE / "checkpoints").rglob("*paired-cdr3-pmhc-binding*all*.pt")
    )
    if not candidates:
        candidates = sorted((BASE / "checkpoints").rglob("*pmhc-binding*.pt"))
    if not candidates:
        print("  [epact] checkpoint not yet unpacked in checkpoints/ — skipping for now.")
        return None

    ckpt_path = candidates[0]
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if (isinstance(raw, dict) and "state_dict" in raw) else raw
    all_f32 = _to_f32_dict(sd)
    total_params = sum(t.numel() for t in all_f32.values())

    # Freeze large PLM backbones; export compact co-embedding projectors, attention, and clf head
    keep_prefixes = ("tcr_projector", "epi_projector", "clf", "tcr_conv", "epi_conv", "tcr_self_attn", "epi_self_attn", "tcr_attn_pool", "epi_attn_pool", "pmhc_model.cross")
    tensors = {k: v for k, v in all_f32.items() if any(k.startswith(p) or "cross" in k for p in keep_prefixes)}
    if not tensors:
        tensors = all_f32

    audit_targets = []
    if "clf.0.weight" in tensors:
        shp = list(tensors["clf.0.weight"].shape)
        half = shp[1] // 2
        audit_targets.append(
            {
                "tensor": "clf.0.weight",
                "shape": shp,
                "role": "fusion_input_projection",
                "col_slices": {"tcr_coembedding": [0, half], "pmhc_coembedding": [half, shp[1]]},
            }
        )
    if "clf.3.weight" in tensors:
        audit_targets.append({"tensor": "clf.3.weight", "shape": list(tensors["clf.3.weight"].shape), "role": "logit_readout"})
    for key in sorted(tensors):
        if (key.startswith("tcr_projector.") or key.startswith("epi_projector.")) and key.endswith(".weight") and tensors[key].ndim == 2:
            audit_targets.append({"tensor": key, "shape": list(tensors[key].shape), "role": key.split(".")[0]})

    manifest = {
        "model_id": "epact",
        "framework": "pytorch",
        "architecture_family": "dual_plm_contrastive_coembedding",
        "sprint_priority_tier": 2,
        "checkpoint": str(ckpt_path.relative_to(BASE)),
        "total_params": total_params,
        "exported_params": sum(t.numel() for t in tensors.values()),
        "audit_targets": audit_targets,
    }
    out_dir = EXPORTS / "epact"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "weights.safetensors"))
    (out_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2))
    _verify_export(out_dir, tensors, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 PyTorch Weight-Space Bridge")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ergo", "ergo_ii", "titan", "panpep", "sceptr", "epact"],
        choices=["ergo", "ergo_ii", "titan", "panpep", "sceptr", "epact"],
    )
    args = parser.parse_args()

    exporters = {
        "ergo": export_ergo,
        "ergo_ii": export_ergo_ii,
        "titan": export_titan,
        "panpep": export_panpep,
        "sceptr": export_sceptr,
        "epact": export_epact,
    }
    for mid in args.models:
        manifest = exporters[mid]()
        if manifest is not None:
            print(
                f"  [{mid:10s}] exported {manifest['exported_params']:>10,d} / {manifest['total_params']:>10,d} params | "
                f"{len(manifest['audit_targets'])} targets | verified OK"
            )


if __name__ == "__main__":
    main()
