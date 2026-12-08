"""Helper to generate Turn 2 (Pass 2) diagnostic context payloads for each blind subagent.

Uses private_alias_map.json, baseline_scores/summary.json, and audits/<real_id>_quant.json
to produce a clean, structured Turn 2 briefing for model_A..model_G while keeping tensor names
in their aliased (T*_weight) namespace so subagent outputs verify cleanly against private_alias_map.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent.parent
AUDITS = BASE / "audits"


def build_pass2_payload(blind_id: str) -> dict[str, Any]:
    alias_map = json.loads((AUDITS / "private_alias_map.json").read_text())
    baseline_all = json.loads((BASE / "baseline_scores/summary.json").read_text())
    meta = alias_map["models"][blind_id]
    real_id = meta["real_model_id"]
    quant = json.loads((AUDITS / f"{real_id}_quant.json").read_text())

    # Map slice_maps to readable aliased tensor -> {slice_i: real_modality_name [start, end]}
    semantic_slice_map = {}
    for at, sm in meta["slice_maps"].items():
        semantic_slice_map[at] = {
            aname: {"modality": info["real_name"], "axis": info["axis"], "range": info["range"]}
            for aname, info in sm.items()
        }

    # Baseline IMMREP23 metrics (if run)
    bm = baseline_all.get(real_id, {}).get("immrep23")
    baseline_summary = None
    if bm:
        seen = bm["groups"]["Seen"]["macro_pauc01"]
        unseen = bm["groups"]["Unseen"]["macro_pauc01"]
        baseline_summary = {
            "immrep23_seen_macro_pauc01": round(seen, 4),
            "immrep23_unseen_macro_pauc01": round(unseen, 4),
            "seen_minus_unseen_cliff": round(seen - unseen, 4),
        }

    # Extract concise family-specific activation/alignment facts without leaking real filenames
    diagnostics_excerpt: dict[str, Any] = {
        "architecture_family": quant.get("architecture_family"),
        "shortcut_dominance_score": quant.get("shortcut_dominance_score"),
    }
    if "cmii" in quant:
        diagnostics_excerpt["cmii"] = quant["cmii"]
    if "cmii_ensemble_mean" in quant:
        diagnostics_excerpt["cmii_ensemble_mean"] = quant["cmii_ensemble_mean"]
    if "clf_cmii" in quant:
        diagnostics_excerpt["clf_cmii"] = quant["clf_cmii"]
    if "activation_shortcut_alignment" in quant:
        diagnostics_excerpt["activation_shortcut_alignment"] = quant["activation_shortcut_alignment"]
    if "top_selective_peptide_conv_filters_fold0" in quant:
        diagnostics_excerpt["top_selective_peptide_conv_filters_fold0"] = quant["top_selective_peptide_conv_filters_fold0"][:6]
    if "read_head_routing" in quant:
        rt = quant["read_head_routing"]
        diagnostics_excerpt["read_head_routing"] = {k: v for k, v in rt.items() if k != "per_epitope"}
    if "context_attention_audit" in quant:
        diagnostics_excerpt["context_attention_audit"] = quant["context_attention_audit"]
    if "structural_note" in quant:
        diagnostics_excerpt["structural_note"] = quant["structural_note"]

    # Provide aliased names for the model's primary targets alongside their semantic role
    real_manifest = json.loads((BASE / "exports" / real_id / "layer_manifest.json").read_text())
    r2a = meta["real_to_alias_tensor"]
    target_roles = [
        {"alias_tensor": r2a[t["tensor"]], "role": t["role"], "shape": t["shape"]}
        for t in real_manifest["audit_targets"]
    ]

    return {
        "blind_model_id": blind_id,
        "target_roles": target_roles,
        "semantic_slice_map": semantic_slice_map,
        "baseline_immrep23_metrics": baseline_summary,
        "phase2_diagnostics": diagnostics_excerpt,
    }


if __name__ == "__main__":
    alias_map = json.loads((AUDITS / "private_alias_map.json").read_text())
    out_dir = AUDITS / "pass2_payloads"
    out_dir.mkdir(parents=True, exist_ok=True)
    for bid in sorted(alias_map["blind_to_real_model"].keys()):
        payload = build_pass2_payload(bid)
        (out_dir / f"{bid}_payload.json").write_text(json.dumps(payload, indent=2))
        print(f"Prepared Pass 2 payload for {bid} ({len(payload['target_roles'])} roles)")
