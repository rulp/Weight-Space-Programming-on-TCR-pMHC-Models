"""Run locked Baseline Pretrained inference for Tier 2 PyTorch models on IMMREP23.

Currently runs:
  - panpep : PanPep zero-shot mode (Requirements/model.pt + Content_memory.pkl + Query.pkl) on CPU
"""

from __future__ import annotations

import io
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from eval_metrics import evaluate_grouped_pauc01, save_baseline_predictions, update_baseline_summary

IMMREP_CSV = BASE / "data/immrep23/immrep23.csv"


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _cpu_load_pkl(path: Path):
    with open(path, "rb") as f:
        return _CPUUnpickler(f).load()


def run_panpep_zeroshot(df: pd.DataFrame) -> np.ndarray:
    """Exact CPU replica of PanPep zero-shot inference (PanPep.py + Memory_meta.meta_forward_score)."""
    pp_dir = BASE / "repos/PanPep"
    req_dir = pp_dir / "Requirements"
    sys.path.insert(0, str(pp_dir))
    try:
        from Requirements.learner import Learner
    finally:
        sys.path.remove(str(pp_dir))

    config = [
        ("self_attention", [[1, 5, 5], [1, 5, 5], [1, 5, 5]]),
        ("linear", [5, 5]),
        ("relu", [True]),
        ("conv2d", [16, 1, 2, 1, 1, 0]),
        ("relu", [True]),
        ("bn", [16]),
        ("max_pool2d", [2, 2, 0]),
        ("flatten", []),
        ("linear", [2, 608]),
    ]
    net = Learner(config)
    ckpt = torch.load(req_dir / "model.pt", map_location="cpu", weights_only=False)
    net_sd = {k.replace("net.", "", 1): v for k, v in ckpt.items() if k.startswith("net.")}
    net.load_state_dict(net_sd, strict=True)
    net.eval()

    content_memory: torch.Tensor = _cpu_load_pkl(req_dir / "Content_memory.pkl").float()  # (3, 1418)
    query_params = _cpu_load_pkl(req_dir / "Query.pkl")
    query_w: torch.Tensor = query_params[0].detach().float()  # (3, 75)
    query_b: torch.Tensor = query_params[1].detach().float()  # (3,)
    peptide_index = torch.eye(content_memory.shape[0], dtype=torch.float32)

    aa_dict = joblib.load(req_dir / "dic_Atchley_factors.pkl")
    pos_enc = np.array([[pos / np.power(10000, 2.0 * (j // 2) / 5) for j in range(5)] for pos in range(40)])
    pos_enc[:, 0::2] = np.sin(pos_enc[:, 0::2])
    pos_enc[:, 1::2] = np.cos(pos_enc[:, 1::2])
    pos_enc_t = torch.from_numpy(pos_enc).float()

    def encode_seq(seq: str, max_len: int) -> torch.Tensor:
        s = str(seq)[:max_len]
        arr = np.zeros((max_len, 5), dtype=np.float32)
        for i, aa in enumerate(s):
            if aa in aa_dict:
                arr[i] = aa_dict[aa]
        t = torch.from_numpy(arr)
        pad_mask = torch.abs(t).sum(dim=-1) == 0
        n_nonpad = int((~pad_mask).sum().item())
        if n_nonpad > 0:
            t[~pad_mask] += pos_enc_t[:n_nonpad]
        return t

    base_params = list(net.parameters())

    def split_params(flat_vec: torch.Tensor) -> list[torch.Tensor]:
        out = []
        idx = 0
        for p in base_params:
            n = int(np.prod(p.shape))
            out.append(flat_vec[idx : idx + n].reshape(p.shape))
            idx += n
        return out

    basis_weights = [split_params(content_memory[m]) for m in range(content_memory.shape[0])]

    scores = np.zeros(len(df), dtype=np.float32)
    with torch.no_grad():
        for pep, grp_idx in df.groupby("epitope", sort=False).groups.items():
            idx_list = list(grp_idx)
            pep_emb = encode_seq(str(pep), 15)  # (15, 5)
            pep_flat = pep_emb.flatten().unsqueeze(0)  # (1, 75)
            q = F.linear(pep_flat, query_w, query_b).view(1, 1, -1)  # (1, 1, 3)
            r = F.softmax(F.cosine_similarity(peptide_index + 1e-16, q + 1e-16, dim=-1), dim=1)[0]  # (3,)

            x_list = [torch.cat([pep_emb, encode_seq(str(df.at[i, "cdr3b_ext"]), 25)], dim=0) for i in idx_list]
            x_batch = torch.stack(x_list, dim=0)  # (N, 40, 5)

            probs = torch.zeros((len(idx_list), 2), dtype=torch.float32)
            for m, wm in enumerate(basis_weights):
                logits = net(x_batch, wm, bn_training=False)
                probs = probs + r[m] * F.softmax(logits, dim=1)
            scores[idx_list] = probs[:, 1].cpu().numpy()

    return scores


def main() -> None:
    df = pd.read_csv(IMMREP_CSV)
    print(f"Running baseline inference: panpep (zero-shot) on IMMREP23 ({len(df)} pairs)...")
    scores = run_panpep_zeroshot(df)
    out_df = df[["id", "epitope", "group", "label"]].copy()
    out_df["score"] = scores
    pred_path = save_baseline_predictions("panpep", "immrep23", out_df, BASE / "baseline_scores")
    metrics = evaluate_grouped_pauc01(out_df)
    metrics["mode"] = "zero_shot_ntm_memory_only"
    update_baseline_summary("panpep", "immrep23", metrics, BASE / "baseline_scores/summary.json")
    seen = metrics["groups"]["Seen"]["macro_pauc01"]
    unseen = metrics["groups"]["Unseen"]["macro_pauc01"]
    print(f"  [panpep] Seen Macro pAUC_0.1 = {seen:.4f} | Unseen Macro pAUC_0.1 = {unseen:.4f} | saved -> {pred_path.name}")


if __name__ == "__main__":
    main()
