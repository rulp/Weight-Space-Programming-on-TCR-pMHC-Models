"""Standardize IMMREP23 benchmark dataset from data/immrep23/repo/data/solutions.csv.

Labels each epitope as 'Seen' (present in VDJdb_paired_chain.csv) or 'Unseen'
(absent from VDJdb_paired_chain.csv), matching TCR_model_review.pdf (Liao et al., 2026).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
REPO_DATA = BASE / "data/immrep23/repo/data"
OUT_CSV = BASE / "data/immrep23/immrep23.csv"
OUT_META = BASE / "data/immrep23/metadata.json"


def main() -> None:
    sol = pd.read_csv(REPO_DATA / "solutions.csv")
    vdj = pd.read_csv(REPO_DATA / "VDJdb_paired_chain.csv")
    vdj_peps = set(vdj["Peptide"].dropna().astype(str).str.strip())

    df = pd.DataFrame(
        {
            "id": sol["ID"],
            "epitope": sol["Peptide"].astype(str).str.strip(),
            "hla": sol["HLA"].astype(str).str.strip(),
            "va": sol["Va"].fillna("").astype(str).str.strip(),
            "ja": sol["Ja"].fillna("").astype(str).str.strip(),
            "cdr1a": sol["CDR1a"].fillna("").astype(str).str.strip(),
            "cdr2a": sol["CDR2a"].fillna("").astype(str).str.strip(),
            "cdr3a": sol["CDR3a"].fillna("").astype(str).str.strip(),
            "cdr3a_ext": sol["CDR3a_extended"].fillna("").astype(str).str.strip(),
            "vb": sol["Vb"].fillna("").astype(str).str.strip(),
            "jb": sol["Jb"].fillna("").astype(str).str.strip(),
            "cdr1b": sol["CDR1b"].fillna("").astype(str).str.strip(),
            "cdr2b": sol["CDR2b"].fillna("").astype(str).str.strip(),
            "cdr3b": sol["CDR3b"].fillna("").astype(str).str.strip(),
            "cdr3b_ext": sol["CDR3b_extended"].fillna("").astype(str).str.strip(),
            "label": sol["Label"].astype(int),
            "usage": sol["Usage"].astype(str).str.strip(),
        }
    )
    df["group"] = df["epitope"].map(lambda p: "Seen" if p in vdj_peps else "Unseen")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    meta = {
        "source": "https://github.com/justin-barton/IMMREP23 (data/solutions.csv + VDJdb_paired_chain.csv)",
        "n_pairs": int(len(df)),
        "n_pos": int((df["label"] == 1).sum()),
        "n_neg": int((df["label"] == 0).sum()),
        "seen_epitopes": sorted(df.loc[df["group"] == "Seen", "epitope"].unique().tolist()),
        "unseen_epitopes": sorted(df.loc[df["group"] == "Unseen", "epitope"].unique().tolist()),
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {OUT_CSV} ({len(df)} pairs: {len(meta['seen_epitopes'])} Seen, {len(meta['unseen_epitopes'])} Unseen epitopes)")


if __name__ == "__main__":
    main()
