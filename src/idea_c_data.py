#!/usr/bin/env python3
"""Phase 0 (Step 0.1): De-leaked VDJdb training splits & anti-shortcut hard-negative generator."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data_idea_c"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
AA20_IDX = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
SEED = 20261203
K_NEG = 5
LEV_CUTOFF = 3


def valid_aa20(seq: object) -> bool:
    if not isinstance(seq, str):
        return False
    s = seq.strip().upper()
    return len(s) > 0 and set(s).issubset(AA20)


def normalize_hla(allele: object) -> str:
    return str(allele).replace("HLA-", "").strip()


def aa_histogram(seq: str) -> Tuple[int, ...]:
    c = [0] * 20
    for ch in seq:
        idx = AA20_IDX.get(ch)
        if idx is not None:
            c[idx] += 1
    return tuple(c)


def hist_l1_gt(h1: Tuple[int, ...], h2: Tuple[int, ...], limit: int) -> bool:
    """Exact lower bound: sum(|h1 - h2|) > 2 * max_d => lev(a, b) > max_d."""
    s = 0
    for x, y in zip(h1, h2):
        d = x - y
        s += d if d >= 0 else -d
        if s > limit:
            return True
    return False


def lev_bounded(a: str, b: str, max_d: int = 3) -> int:
    """Exact banded Levenshtein distance returning max_d + 1 if distance > max_d."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return max_d + 1
    if a == b:
        return 0
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    inf = max_d + 1
    for i, ca in enumerate(a, 1):
        curr = [i] + [inf] * lb
        lo = max(1, i - max_d)
        hi = min(lb, i + max_d)
        row_min = inf
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            v = prev[j] + 1
            v2 = curr[j - 1] + 1
            if v2 < v:
                v = v2
            v3 = prev[j - 1] + cost
            if v3 < v:
                v = v3
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_d:
            return inf
        prev = curr
    return prev[lb]


def build_valid_hla_set(hla_lib_path: Path) -> Set[str]:
    hla_lib = json.loads(hla_lib_path.read_text())
    valid: Set[str] = set()
    for k, seq in hla_lib.items():
        if not isinstance(seq, str) or len(seq) < 195:
            continue
        parts = k.split(":")
        if len(parts) >= 2:
            valid.add(f"{parts[0]}:{parts[1]}")
        valid.add(k)
    return valid


def find_leaked_paired_tcrs(
    vdj_pairs: List[Tuple[str, str]],
    imm_pairs: List[Tuple[str, str]],
    max_d: int = LEV_CUTOFF,
) -> Set[Tuple[str, str]]:
    """
    Returns VDJdb paired (CDR3a, CDR3b) within Levenshtein <= max_d on BOTH chains
    (strict superset of paired lev(a)+lev(b) <= max_d) of any IMMREP23 TCR.
    """
    by_lb: Dict[int, List[Tuple[str, str, int, Tuple[int, ...], Tuple[int, ...]]]] = {}
    for ta, tb in imm_pairs:
        by_lb.setdefault(len(tb), []).append((ta, tb, len(ta), aa_histogram(ta), aa_histogram(tb)))

    leaked: Set[Tuple[str, str]] = set()
    limit = 2 * max_d
    for va, vb in vdj_pairs:
        lva, lvb = len(va), len(vb)
        hva, hvb = aa_histogram(va), aa_histogram(vb)
        hit = False
        for dl in range(-max_d, max_d + 1):
            for ta, tb, lta, hta, htb in by_lb.get(lvb + dl, ()):
                if abs(lva - lta) > max_d:
                    continue
                if hist_l1_gt(hvb, htb, limit) or hist_l1_gt(hva, hta, limit):
                    continue
                if lev_bounded(vb, tb, max_d) <= max_d and lev_bounded(va, ta, max_d) <= max_d:
                    hit = True
                    break
            if hit:
                break
        if hit:
            leaked.add((va, vb))
    return leaked


def generate_hard_negatives(
    pos_df: pd.DataFrame,
    k_neg: int = K_NEG,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Within-epitope & matched-HLA hard negative generator:
      For each positive (TCR_i, Pep_e, HLA_h), sample k_neg negatives pairing (Pep_e, HLA_h)
      with TCRs from OTHER epitopes sharing the exact same HLA_h (falling back to same locus,
      then any Class I HLA only if < k_neg valid candidates exist), enforcing:
        - TCR does not positively bind Pep_e
        - Levenshtein(CDR3b_neg, CDR3b_pos) > 3
    """
    rng = np.random.default_rng(seed)

    tcr_cols = ["cdr1a", "cdr2a", "cdr3a", "cdr1b", "cdr2b", "cdr3b"]
    # Build deduplicated TCR pool per HLA, per locus, and globally
    tcr_records = pos_df[tcr_cols + ["epitope", "hla"]].copy()

    # Map epitope -> set of known positive (cdr3a, cdr3b) pairs to avoid false negatives
    ep_pos_tcrs: Dict[str, Set[Tuple[str, str]]] = {}
    for ep, grp in tcr_records.groupby("epitope"):
        ep_pos_tcrs[ep] = set(zip(grp["cdr3a"], grp["cdr3b"]))

    # Unique TCR rows with the set of epitopes they bind
    tcr_to_eps: Dict[Tuple[str, ...], Set[str]] = {}
    tcr_to_hlas: Dict[Tuple[str, ...], Set[str]] = {}
    for row in tcr_records.itertuples(index=False):
        key = (row.cdr1a, row.cdr2a, row.cdr3a, row.cdr1b, row.cdr2b, row.cdr3b)
        tcr_to_eps.setdefault(key, set()).add(row.epitope)
        tcr_to_hlas.setdefault(key, set()).add(row.hla)

    all_unique_tcrs = sorted(tcr_to_eps.keys())
    tcr_cdr3b_hist = {t: aa_histogram(t[5]) for t in all_unique_tcrs}

    # Index unique TCRs by HLA and by HLA locus ('A', 'B', 'C')
    hla_to_tcrs: Dict[str, List[Tuple[str, ...]]] = {}
    locus_to_tcrs: Dict[str, List[Tuple[str, ...]]] = {}
    for t in all_unique_tcrs:
        for h in tcr_to_hlas[t]:
            hla_to_tcrs.setdefault(h, []).append(t)
            locus_to_tcrs.setdefault(h.split("*")[0], []).append(t)

    # Pre-count epitopes per HLA to identify single-epitope HLAs
    hla_n_eps = {h: int(g["epitope"].nunique()) for h, g in pos_df.groupby("hla")}

    stats = {
        "n_positives": len(pos_df),
        "n_negatives": 0,
        "exact_hla_negs": 0,
        "locus_fallback_negs": 0,
        "global_fallback_negs": 0,
        "single_ep_hla_pos_rows": 0,
    }

    out_rows = []
    limit = 2 * LEV_CUTOFF

    for row in pos_df.itertuples(index=False):
        # Emit positive
        out_rows.append(
            {
                "epitope": row.epitope,
                "hla": row.hla,
                "cdr1a": row.cdr1a,
                "cdr2a": row.cdr2a,
                "cdr3a": row.cdr3a,
                "cdr1b": row.cdr1b,
                "cdr2b": row.cdr2b,
                "cdr3b": row.cdr3b,
                "label": 1,
                "neg_source": "positive",
            }
        )

        ep = row.epitope
        hla = row.hla
        pos_b = row.cdr3b
        pos_b_len = len(pos_b)
        pos_b_hist = aa_histogram(pos_b)
        forbidden_tcrs = ep_pos_tcrs[ep]

        if hla_n_eps.get(hla, 0) < 2:
            stats["single_ep_hla_pos_rows"] += 1

        chosen: List[Tuple[Tuple[str, ...], str]] = []
        chosen_keys: Set[Tuple[str, ...]] = set()

        pools = [
            ("exact_hla", hla_to_tcrs.get(hla, [])),
            ("locus_fallback", locus_to_tcrs.get(hla.split("*")[0], [])),
            ("global_fallback", all_unique_tcrs),
        ]

        for pool_name, pool in pools:
            if len(chosen) >= k_neg or not pool:
                continue
            n_pool = len(pool)
            # Sample candidate indices randomly without sorting entire pool
            need = k_neg - len(chosen)
            # Fast randomized probe; if pool is small, shuffle all indices
            if n_pool <= 200:
                cand_indices = rng.permutation(n_pool)
            else:
                # Draw a generous batch first, then fall back to full permutation if needed
                cand_indices = rng.choice(n_pool, size=min(n_pool, max(120, need * 40)), replace=False)

            for idx in cand_indices:
                cand = pool[int(idx)]
                if cand in chosen_keys:
                    continue
                if (cand[2], cand[5]) in forbidden_tcrs or ep in tcr_to_eps[cand]:
                    continue
                cb = cand[5]
                if abs(len(cb) - pos_b_len) <= LEV_CUTOFF:
                    if not hist_l1_gt(pos_b_hist, tcr_cdr3b_hist[cand], limit):
                        if lev_bounded(pos_b, cb, LEV_CUTOFF) <= LEV_CUTOFF:
                            continue
                chosen.append((cand, pool_name))
                chosen_keys.add(cand)
                if len(chosen) >= k_neg:
                    break

            # Exhaustive fallback within this pool if random batch wasn't enough
            if len(chosen) < k_neg and n_pool > 200:
                for idx in rng.permutation(n_pool):
                    cand = pool[int(idx)]
                    if cand in chosen_keys:
                        continue
                    if (cand[2], cand[5]) in forbidden_tcrs or ep in tcr_to_eps[cand]:
                        continue
                    cb = cand[5]
                    if abs(len(cb) - pos_b_len) <= LEV_CUTOFF:
                        if not hist_l1_gt(pos_b_hist, tcr_cdr3b_hist[cand], limit):
                            if lev_bounded(pos_b, cb, LEV_CUTOFF) <= LEV_CUTOFF:
                                continue
                    chosen.append((cand, pool_name))
                    chosen_keys.add(cand)
                    if len(chosen) >= k_neg:
                        break

        assert len(chosen) == k_neg, f"Could only find {len(chosen)}/{k_neg} negatives for {ep}/{hla}"
        for cand, src in chosen:
            out_rows.append(
                {
                    "epitope": ep,
                    "hla": hla,
                    "cdr1a": cand[0],
                    "cdr2a": cand[1],
                    "cdr3a": cand[2],
                    "cdr1b": cand[3],
                    "cdr2b": cand[4],
                    "cdr3b": cand[5],
                    "label": 0,
                    "neg_source": src,
                }
            )
            stats["n_negatives"] += 1
            stats[f"{src}_negs"] += 1

    df = pd.DataFrame(out_rows)
    # Add inverse-epitope-frequency sample weights (normalized to mean 1.0)
    ep_counts = df.groupby("epitope")["label"].transform("count").astype(np.float64)
    raw_w = 1.0 / ep_counts
    df["inv_ep_weight"] = (raw_w / raw_w.mean()).astype(np.float32)
    return df, stats


def run_peptide_hla_shortcut_test(df: pd.DataFrame) -> Dict[str, float]:
    """
    Mandatory Data Unit Test:
    Fit a peptide-only + HLA-only logistic regression on the generated training set
    and assert train_AUROC <= 0.52 (plus 5-fold CV AUROC check).
    """
    enc = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    X = enc.fit_transform(df[["epitope", "hla"]].values)
    y = df["label"].values.astype(int)

    clf = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs")
    clf.fit(X, y)
    train_probs = clf.predict_proba(X)[:, 1]
    train_auroc = float(roc_auc_score(y, train_probs))

    # Also check 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        c = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs")
        c.fit(X[tr], y[tr])
        oof[va] = c.predict_proba(X[va])[:, 1]
    cv_auroc = float(roc_auc_score(y, oof))

    # Verify exact per-(epitope, hla) positive rate invariance
    grp_rates = df.groupby(["epitope", "hla"])["label"].mean()
    max_rate_dev = float(np.max(np.abs(grp_rates - (1.0 / (1.0 + K_NEG)))))

    assert train_auroc <= 0.52, f"SHORTCUT LEAK DETECTED: peptide+HLA train AUROC = {train_auroc:.4f} > 0.52"
    assert cv_auroc <= 0.52, f"SHORTCUT LEAK DETECTED: peptide+HLA 5-fold CV AUROC = {cv_auroc:.4f} > 0.52"

    return {
        "pep_hla_train_auroc": train_auroc,
        "pep_hla_5fold_cv_auroc": cv_auroc,
        "max_pos_rate_deviation": max_rate_dev,
    }


def main():
    t0 = time.time()
    split_cfg = json.loads((ROOT / "configs/immrep23_split.json").read_text())
    imm_path = ROOT / split_cfg["dataset"]
    imm_sha = hashlib.sha256(imm_path.read_bytes()).hexdigest()
    assert imm_sha == split_cfg["dataset_sha256"], f"IMMREP23 SHA mismatch: {imm_sha}"

    imm = pd.read_csv(imm_path)
    assert len(imm) == split_cfg["total_pairs"] == 3484

    # Build standardized IMMREP23 table with explicit split labels
    cal_idx = set(split_cfg["calibration"]["row_indices"])
    locked_idx = set(split_cfg["locked_test"]["row_indices"])
    assert len(cal_idx & locked_idx) == 0 and len(cal_idx | locked_idx) == len(imm)

    imm_std = pd.DataFrame(
        {
            "row_id": np.arange(len(imm), dtype=np.int32),
            "epitope": imm["epitope"].str.strip().str.upper(),
            "hla": imm["hla"].map(normalize_hla),
            "cdr1a": imm["cdr1a"].str.strip().str.upper(),
            "cdr2a": imm["cdr2a"].str.strip().str.upper(),
            "cdr3a": imm["cdr3a"].str.strip().str.upper(),
            "cdr1b": imm["cdr1b"].str.strip().str.upper(),
            "cdr2b": imm["cdr2b"].str.strip().str.upper(),
            "cdr3b": imm["cdr3b"].str.strip().str.upper(),
            "label": imm["label"].astype(np.int64),
            "group": imm["group"].str.strip(),
            "split": [
                ("cal_" if i in cal_idx else "locked_") + g.lower()
                for i, g in enumerate(imm["group"].str.strip())
            ],
        }
    )

    valid_hlas = build_valid_hla_set(ROOT / "checkpoints/epact/hla_library.json")
    assert set(imm_std["hla"]).issubset(valid_hlas), f"Missing IMMREP23 HLAs: {set(imm_std['hla']) - valid_hlas}"
    imm_std.to_parquet(OUT_DIR / "immrep23_standardized.parquet", index=False)

    # Load and clean VDJdb paired-chain positives
    vdj_raw = pd.read_csv(ROOT / "data/immrep23/repo/data/VDJdb_paired_chain.csv")
    vdj = pd.DataFrame(
        {
            "epitope": vdj_raw["Peptide"].astype(str).str.strip().str.upper(),
            "hla": vdj_raw["HLA"].map(normalize_hla),
            "cdr1a": vdj_raw["CDR1a"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "cdr2a": vdj_raw["CDR2a"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "cdr3a": vdj_raw["CDR3a"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "cdr1b": vdj_raw["CDR1b"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "cdr2b": vdj_raw["CDR2b"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "cdr3b": vdj_raw["CDR3b"].map(lambda x: x.strip().upper() if isinstance(x, str) else ""),
            "label": vdj_raw["Target"].astype(np.int64),
        }
    )

    clean_mask = (
        (vdj["label"] == 1)
        & vdj["epitope"].map(valid_aa20)
        & vdj["epitope"].str.len().between(8, 13)
        & vdj["hla"].isin(valid_hlas)
        & vdj["cdr1a"].map(valid_aa20)
        & vdj["cdr2a"].map(valid_aa20)
        & vdj["cdr3a"].map(valid_aa20)
        & vdj["cdr1b"].map(valid_aa20)
        & vdj["cdr2b"].map(valid_aa20)
        & vdj["cdr3b"].map(valid_aa20)
    )
    vdj_clean = vdj[clean_mask].drop_duplicates(
        subset=["epitope", "hla", "cdr1a", "cdr2a", "cdr3a", "cdr1b", "cdr2b", "cdr3b"]
    ).reset_index(drop=True)

    # Strict paired TCR de-leaking against ALL IMMREP23 TCRs (Cal-6 + Locked-14)
    t_lev0 = time.time()
    imm_pairs = sorted(set(zip(imm_std["cdr3a"], imm_std["cdr3b"])))
    vdj_pairs = sorted(set(zip(vdj_clean["cdr3a"], vdj_clean["cdr3b"])))
    leaked_pairs = find_leaked_paired_tcrs(vdj_pairs, imm_pairs, max_d=LEV_CUTOFF)
    t_lev = time.time() - t_lev0

    is_leaked_tcr = [pair in leaked_pairs for pair in zip(vdj_clean["cdr3a"], vdj_clean["cdr3b"])]
    vdj_tcr_clean = vdj_clean[~np.array(is_leaked_tcr)].reset_index(drop=True)

    unseen_eps = set(split_cfg["calibration"]["unseen_epitopes"]) | set(split_cfg["locked_test"]["unseen_epitopes"])
    seen_eps = set(split_cfg["calibration"]["seen_epitopes"]) | set(split_cfg["locked_test"]["seen_epitopes"])
    all20_eps = unseen_eps | seen_eps

    pos_std = vdj_tcr_clean[~vdj_tcr_clean["epitope"].isin(unseen_eps)].reset_index(drop=True)
    pos_strict = vdj_tcr_clean[~vdj_tcr_clean["epitope"].isin(all20_eps)].reset_index(drop=True)

    print(
        f"VDJdb raw={len(vdj_raw)} -> clean_dedup={len(vdj_clean)} -> tcr_deleaked={len(vdj_tcr_clean)} "
        f"(removed {len(leaked_pairs)} unique leaked TCR pairs in {t_lev:.2f}s)"
    )
    print(f"  pos_std={len(pos_std)} ({pos_std['epitope'].nunique()} eps, {pos_std['hla'].nunique()} HLAs)")
    print(f"  pos_strict={len(pos_strict)} ({pos_strict['epitope'].nunique()} eps, {pos_strict['hla'].nunique()} HLAs)")

    # Generate within-epitope & matched-HLA hard negatives for both splits
    df_std, stats_std = generate_hard_negatives(pos_std, k_neg=K_NEG, seed=SEED)
    test_std = run_peptide_hla_shortcut_test(df_std)
    df_std.to_parquet(OUT_DIR / "vdjdb_std_deleaked.parquet", index=False)

    df_strict, stats_strict = generate_hard_negatives(pos_strict, k_neg=K_NEG, seed=SEED + 1)
    test_strict = run_peptide_hla_shortcut_test(df_strict)
    df_strict.to_parquet(OUT_DIR / "vdjdb_strict_all20_deleaked.parquet", index=False)

    summary = {
        "schema_version": "1.0",
        "seed": SEED,
        "k_neg_per_pos": K_NEG,
        "levenshtein_cutoff": LEV_CUTOFF,
        "tcr_deleak_rule": "remove if lev(CDR3a, imm_a) <= 3 AND lev(CDR3b, imm_b) <= 3 against ANY IMMREP23 TCR (strict superset of paired sum <= 3)",
        "immrep23": {
            "sha256": imm_sha,
            "total_pairs": len(imm_std),
            "split_counts": imm_std["split"].value_counts().to_dict(),
            "unique_paired_tcrs": len(imm_pairs),
            "unique_hlas": sorted(imm_std["hla"].unique().tolist()),
        },
        "vdjdb_cleaning": {
            "raw_rows": len(vdj_raw),
            "clean_dedup_rows": len(vdj_clean),
            "unique_vdj_tcr_pairs": len(vdj_pairs),
            "leaked_unique_tcr_pairs_removed": len(leaked_pairs),
            "tcr_deleaked_rows": len(vdj_tcr_clean),
            "deleak_elapsed_sec": round(t_lev, 3),
        },
        "vdjdb_std_deleaked": {
            "path": "data_idea_c/vdjdb_std_deleaked.parquet",
            "total_rows": len(df_std),
            "unique_epitopes": int(pos_std["epitope"].nunique()),
            "unique_hlas": int(pos_std["hla"].nunique()),
            "hard_negative_stats": stats_std,
            "shortcut_unit_test": test_std,
        },
        "vdjdb_strict_all20_deleaked": {
            "path": "data_idea_c/vdjdb_strict_all20_deleaked.parquet",
            "total_rows": len(df_strict),
            "unique_epitopes": int(pos_strict["epitope"].nunique()),
            "unique_hlas": int(pos_strict["hla"].nunique()),
            "hard_negative_stats": stats_strict,
            "shortcut_unit_test": test_strict,
        },
        "total_elapsed_sec": round(time.time() - t0, 3),
    }

    (OUT_DIR / "phase0_data_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MANDATORY DATA UNIT TEST RESULTS ===")
    print(f"  vdjdb_std_deleaked:          n={len(df_std):,}, pep+HLA train AUROC={test_std['pep_hla_train_auroc']:.4f}, 5-fold CV={test_std['pep_hla_5fold_cv_auroc']:.4f}")
    print(f"  vdjdb_strict_all20_deleaked: n={len(df_strict):,}, pep+HLA train AUROC={test_strict['pep_hla_train_auroc']:.4f}, 5-fold CV={test_strict['pep_hla_5fold_cv_auroc']:.4f}")
    print(f"Saved summary to {OUT_DIR / 'phase0_data_summary.json'} in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
