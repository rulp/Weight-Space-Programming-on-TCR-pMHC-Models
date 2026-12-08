#!/usr/bin/env python3
"""
Build a synchronized scientific preprint from a single structured source:
  1. preprint/main.tex               (bioRxiv / arXiv / Overleaf-ready LaTeX)
  2. preprint/references.bib         (complete verified BibTeX bibliography)
  3. preprint/wsp_tcr_pmhc_preprint.fodt (styled Flat OpenDocument Text for LibreOffice -> PDF)
"""

import base64
import os
import re
from xml.sax.saxutils import escape as xml_escape
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPRINT_DIR = os.path.join(ROOT, "preprint")
FIG_DIR = os.path.join(PREPRINT_DIR, "figures")
os.makedirs(PREPRINT_DIR, exist_ok=True)


# =============================================================================
# 1. BIBLIOGRAPHY (19 verified entries)
# =============================================================================

REFERENCES = [
    {
        "key": "takehi2026wsp",
        "type": "misc",
        "short": "Takehi et al., 2026",
        "short_text": "Takehi et al. (2026)",
        "authors_bib": "Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar",
        "authors_fmt": "Takehi, R., Teoh, J., Zhang, A., & Khattab, O.",
        "year": "2026",
        "title": "Weight-Space Programming",
        "venue": "MIT CSAIL Research Release (November 2026)",
        "extra": "https://rikiyat.github.io/blog/weight-space-programming/",
        "bib_fields": {
            "howpublished": r"MIT CSAIL Research Release, \url{https://rikiyat.github.io/blog/weight-space-programming/}",
            "month": "nov",
        },
    },
    {
        "key": "hu2026wsp",
        "type": "misc",
        "short": "Hu et al., 2026",
        "short_text": "Hu et al. (2026)",
        "authors_bib": "Hu, Junru and Tang, Cheng and Li, Wei and Zhu, Hongze and Feng, Chun-Mei and Zhang, Qi and Chen, Yirong and Hu, Ming",
        "authors_fmt": "Hu, J., Tang, C., Li, W., Zhu, H., Feng, C.-M., Zhang, Q., Chen, Y., & Hu, M.",
        "year": "2026",
        "title": "Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations",
        "venue": "arXiv preprint arXiv:2611.09382v1",
        "extra": "",
        "bib_fields": {
            "eprint": "2611.09382",
            "archivePrefix": "arXiv",
            "primaryClass": "cs.AI",
            "month": "nov",
        },
    },
    {
        "key": "liao2026benchmark",
        "type": "misc",
        "short": "Liao et al., 2026",
        "short_text": "Liao et al. (2026)",
        "authors_bib": "Liao, Yiming and Li, Yiheng and Jiang, Ning and Li, Bo and Chen, Keke",
        "authors_fmt": "Liao, Y., Li, Y., Jiang, N., Li, B., & Chen, K.",
        "year": "2026",
        "title": "New Benchmarking Shows Limited Generalization Power of TCR Antigenic Epitope Prediction Models",
        "venue": "arXiv preprint arXiv:2606.04994v1",
        "extra": "",
        "bib_fields": {
            "eprint": "2606.04994",
            "archivePrefix": "arXiv",
            "primaryClass": "cs.LG",
            "month": "jun",
        },
    },
    {
        "key": "lu2026assessment",
        "type": "article",
        "short": "Lu et al., 2026",
        "short_text": "Lu et al. (2026)",
        "authors_bib": "Lu, Y. and Wang, Y. and Xu, M. and Xie, B. and Yang, Y. and Xu, H. and Suo, S.",
        "authors_fmt": "Lu, Y., Wang, Y., Xu, M., Xie, B., Yang, Y., Xu, H., & Suo, S.",
        "year": "2026",
        "title": "Assessment of computational methods in predicting TCR–epitope binding recognition",
        "venue": "Nature Methods, 23(1), 248–259",
        "extra": "",
        "bib_fields": {
            "journal": "Nature Methods",
            "volume": "23",
            "number": "1",
            "pages": "248--259",
        },
    },
    {
        "key": "nielsen2024immrep23",
        "type": "article",
        "short": "Nielsen et al., 2024",
        "short_text": "Nielsen et al. (2024)",
        "authors_bib": "Nielsen, Morten and Eugster, Anne and Jensen, Mathias F. and Goel, Megha and Tiffeau-Mayer, Andreas and Pelissier, Aurelien and Valkiers, Sebastiaan and Rodriguez Martinez, Maria and Meynard-Piganeau, B. and Greiff, Victor",
        "authors_fmt": "Nielsen, M., Eugster, A., Jensen, M. F., Goel, M., Tiffeau-Mayer, A., Pelissier, A., Valkiers, S., Rodríguez Martínez, M., Meynard-Piganeau, B., & Greiff, V.",
        "year": "2024",
        "title": "Lessons learned from the IMMREP23 TCR–epitope prediction challenge",
        "venue": "ImmunoInformatics, 16, 100045",
        "extra": "",
        "bib_fields": {
            "journal": "ImmunoInformatics",
            "volume": "16",
            "pages": "100045",
        },
    },
    {
        "key": "ma2021tettcr",
        "type": "article",
        "short": "Ma et al., 2021",
        "short_text": "Ma et al. (2021)",
        "authors_bib": "Ma, Ke-Yue and Schonnesen, Alexandra A. and He, Chenfeng and Xia, A. Y. and Sun, E. and Chen, E. and Sebastian, K. R. and Guo, Y.-W. and Balderas, R. and Kulkarni-Date, M. and Jiang, Ning",
        "authors_fmt": "Ma, K.-Y., Schonnesen, A. A., He, C., Xia, A. Y., Sun, E., Chen, E., Sebastian, K. R., Guo, Y.-W., Balderas, R., Kulkarni-Date, M., & Jiang, N.",
        "year": "2021",
        "title": "High-throughput and high-dimensional single-cell analysis of antigen-specific CD8+ T cells",
        "venue": "Nature Immunology, 22(12), 1590–1598",
        "extra": "",
        "bib_fields": {
            "journal": "Nature Immunology",
            "volume": "22",
            "number": "12",
            "pages": "1590--1598",
        },
    },
    {
        "key": "malone2025fingerprinting",
        "type": "article",
        "short": "Malone et al., 2025",
        "short_text": "Malone et al. (2025)",
        "authors_bib": "Malone, M. J. and Huang, C. and Zhang, Y. and Qi, Y. and Williams, L. and Su, L. F. and Lou, J. and Jiang, Ning",
        "authors_fmt": "Malone, M. J., Huang, C., Zhang, Y., Qi, Y., Williams, L., Su, L. F., Lou, J., & Jiang, N.",
        "year": "2025",
        "title": "Resistance potential of the HLA-A2-restricted immunodominant SARS-CoV-2-specific CD8+ T cell receptor repertoire to antigenic drift",
        "venue": "Nature Communications",
        "extra": "",
        "bib_fields": {
            "journal": "Nature Communications",
        },
    },
    {
        "key": "springer2020ergo",
        "type": "article",
        "short": "Springer et al., 2020",
        "short_text": "Springer et al. (2020)",
        "authors_bib": "Springer, Ido and Besser, Hanan and Tickotsky-Moskovitz, Nili and Dvorkin, Shirit and Louzoun, Yoram",
        "authors_fmt": "Springer, I., Besser, H., Tickotsky-Moskovitz, N., Dvorkin, S., & Louzoun, Y.",
        "year": "2020",
        "title": "Prediction of specific TCR–peptide binding from large dictionaries of TCR–peptide pairs",
        "venue": "Frontiers in Immunology, 11, 1803",
        "extra": "",
        "bib_fields": {
            "journal": "Frontiers in Immunology",
            "volume": "11",
            "pages": "1803",
        },
    },
    {
        "key": "springer2021ergo2",
        "type": "article",
        "short": "Springer et al., 2021",
        "short_text": "Springer et al. (2021)",
        "authors_bib": "Springer, Ido and Tickotsky, Nili and Louzoun, Yoram",
        "authors_fmt": "Springer, I., Tickotsky, N., & Louzoun, Y.",
        "year": "2021",
        "title": "Contribution of T cell receptor alpha and beta CDR3, MHC typing, V and J genes to peptide binding prediction",
        "venue": "Frontiers in Immunology, 12, 664514",
        "extra": "",
        "bib_fields": {
            "journal": "Frontiers in Immunology",
            "volume": "12",
            "pages": "664514",
        },
    },
    {
        "key": "montemurro2021nettcr2",
        "type": "article",
        "short": "Montemurro et al., 2021",
        "short_text": "Montemurro et al. (2021)",
        "authors_bib": "Montemurro, Alessandro and Schuster, Viktoria and Povlsen, Helle R. and Bentzen, Amalie K. and Jurtz, Vanessa and Chronister, William D. and Crinklaw, Austin and Hadrup, Sine R. and Winther, Ole and Peters, Bjoern and Jessen, Leon E. and Nielsen, Morten",
        "authors_fmt": "Montemurro, A., Schuster, V., Povlsen, H. R., Bentzen, A. K., Jurtz, V., Chronister, W. D., Crinklaw, A., Hadrup, S. R., Winther, O., Peters, B., Jessen, L. E., & Nielsen, M.",
        "year": "2021",
        "title": "NetTCR-2.0 enables accurate prediction of TCR–peptide binding by using paired TCRα and β sequence data",
        "venue": "Communications Biology, 4, 1060",
        "extra": "",
        "bib_fields": {
            "journal": "Communications Biology",
            "volume": "4",
            "pages": "1060",
        },
    },
    {
        "key": "jensen2024nettcr22",
        "type": "article",
        "short": "Jensen & Nielsen, 2024",
        "short_text": "Jensen & Nielsen (2024)",
        "authors_bib": "Jensen, Mathias F. and Nielsen, Morten",
        "authors_fmt": "Jensen, M. F., & Nielsen, M.",
        "year": "2024",
        "title": "Enhancing TCR specificity predictions by combined pan- and peptide-specific training, loss-scaling, and sequence similarity integration",
        "venue": "eLife, 12, RP93934",
        "extra": "",
        "bib_fields": {
            "journal": "eLife",
            "volume": "12",
            "pages": "RP93934",
        },
    },
    {
        "key": "weber2021titan",
        "type": "article",
        "short": "Weber et al., 2021",
        "short_text": "Weber et al. (2021)",
        "authors_bib": "Weber, Anna and Born, Jannis and Rodriguez Martinez, Maria",
        "authors_fmt": "Weber, A., Born, J., & Rodríguez Martínez, M.",
        "year": "2021",
        "title": "TITAN: T-cell receptor specificity prediction with bimodal attention networks",
        "venue": "Bioinformatics, 37(Suppl. 1), i237–i244",
        "extra": "",
        "bib_fields": {
            "journal": "Bioinformatics",
            "volume": "37",
            "number": "Suppl. 1",
            "pages": "i237--i244",
        },
    },
    {
        "key": "gao2023panpep",
        "type": "article",
        "short": "Gao et al., 2023",
        "short_text": "Gao et al. (2023)",
        "authors_bib": "Gao, Yicheng and Gao, Yatong and Fan, Yuxiang and Zhu, Chengyu and Wei, Zhiting and Zhou, Chi and Chuai, Guohui and Chen, Qinchang and Zhang, He and Liu, Qi",
        "authors_fmt": "Gao, Y., Gao, Y., Fan, Y., Zhu, C., Wei, Z., Zhou, C., Chuai, G., Chen, Q., Zhang, H., & Liu, Q.",
        "year": "2023",
        "title": "Pan-peptide meta learning for T-cell receptor–antigen binding recognition",
        "venue": "Nature Machine Intelligence, 5, 236–249",
        "extra": "",
        "bib_fields": {
            "journal": "Nature Machine Intelligence",
            "volume": "5",
            "pages": "236--249",
        },
    },
    {
        "key": "nagano2025sceptr",
        "type": "article",
        "short": "Nagano et al., 2025",
        "short_text": "Nagano et al. (2025)",
        "authors_bib": "Nagano, Yuta and Pyo, Andrew and Milighetti, Martina and Henderson, James and Shawe-Taylor, John and Chain, Benny and Tiffeau-Mayer, Andreas",
        "authors_fmt": "Nagano, Y., Pyo, A., Milighetti, M., Henderson, J., Shawe-Taylor, J., Chain, B., & Tiffeau-Mayer, A.",
        "year": "2025",
        "title": "Contrastive learning of T cell receptor representations",
        "venue": "Cell Systems, 16(1), 101165",
        "extra": "",
        "bib_fields": {
            "journal": "Cell Systems",
            "volume": "16",
            "number": "1",
            "pages": "101165",
        },
    },
    {
        "key": "zhang2025epact",
        "type": "misc",
        "short": "Zhang et al., 2025",
        "short_text": "Zhang et al. (2025)",
        "authors_bib": "Zhang, Y. and others",
        "authors_fmt": "Zhang, Y., et al.",
        "year": "2025",
        "title": "EPACT: Epitope-anchored contrastive transfer learning for TCR–pMHC binding prediction",
        "venue": "Preprint / Public Pretrained Checkpoint Release",
        "extra": "",
        "bib_fields": {
            "howpublished": "Preprint and public pretrained checkpoint release",
        },
    },
    {
        "key": "shugay2018vdjdb",
        "type": "article",
        "short": "Shugay et al., 2018",
        "short_text": "Shugay et al. (2018)",
        "authors_bib": "Shugay, Mikhail and Bagaev, Dmitry V. and Zvyagin, Ivan V. and Vroomans, R. M. and Crawford, J. C. and Dolton, G. and Komech, E. A. and Sycheva, A. L. and Koneva, A. E. and Egorov, E. S. and others",
        "authors_fmt": "Shugay, M., Bagaev, D. V., Zvyagin, I. V., et al.",
        "year": "2018",
        "title": "VDJdb: a curated database of T-cell receptor sequences with known antigen specificity",
        "venue": "Nucleic Acids Research, 46(D1), D419–D427",
        "extra": "",
        "bib_fields": {
            "journal": "Nucleic Acids Research",
            "volume": "46",
            "number": "D1",
            "pages": "D419--D427",
        },
    },
    {
        "key": "miyazawa1996mj",
        "type": "article",
        "short": "Miyazawa & Jernigan, 1996",
        "short_text": "Miyazawa & Jernigan (1996)",
        "authors_bib": "Miyazawa, Sanzo and Jernigan, Robert L.",
        "authors_fmt": "Miyazawa, S., & Jernigan, R. L.",
        "year": "1996",
        "title": "Residue–residue potentials with a favorable contact pair term and an unfavorable high packing density term, for simulation and threading",
        "venue": "Journal of Molecular Biology, 256(3), 623–644",
        "extra": "",
        "bib_fields": {
            "journal": "Journal of Molecular Biology",
            "volume": "256",
            "number": "3",
            "pages": "623--644",
        },
    },
    {
        "key": "henikoff1992blosum",
        "type": "article",
        "short": "Henikoff & Henikoff, 1992",
        "short_text": "Henikoff & Henikoff (1992)",
        "authors_bib": "Henikoff, Steven and Henikoff, Jorja G.",
        "authors_fmt": "Henikoff, S., & Henikoff, J. G.",
        "year": "1992",
        "title": "Amino acid substitution matrices from protein blocks",
        "venue": "Proceedings of the National Academy of Sciences, 89(22), 10915–10919",
        "extra": "",
        "bib_fields": {
            "journal": "Proceedings of the National Academy of Sciences",
            "volume": "89",
            "number": "22",
            "pages": "10915--10919",
        },
    },
    {
        "key": "garcia1996tcr",
        "type": "article",
        "short": "Garcia et al., 1996",
        "short_text": "Garcia et al. (1996)",
        "authors_bib": "Garcia, K. Christopher and Degano, Massimo and Stanfield, Robyn L. and Brunmark, Anders and Jackson, Michael R. and Peterson, Per A. and Teyton, Luc and Wilson, Ian A.",
        "authors_fmt": "Garcia, K. C., Degano, M., Stanfield, R. L., Brunmark, A., Jackson, M. R., Peterson, P. A., Teyton, L., & Wilson, I. A.",
        "year": "1996",
        "title": "An αβ T cell receptor structure at 2.5 Å and its orientation in the TCR–MHC complex",
        "venue": "Science, 274(5285), 209–219",
        "extra": "",
        "bib_fields": {
            "journal": "Science",
            "volume": "274",
            "number": "5285",
            "pages": "209--219",
        },
    },
]

REF_MAP = {r["key"]: r for r in REFERENCES}


# =============================================================================
# 2. MANUSCRIPT CONTENT (Single Source of Truth)
# =============================================================================
# Inline markup syntax supported by both LaTeX and FODT renderers:
#   **bold**
#   *italic*
#   `code`
#   {cite:k1,k2}     -> \citep{k1,k2}  | (Author et al., Year; ...)
#   {citet:k1}       -> \citet{k1}     | Author et al. (Year)
#   {ref:fig:foo}    -> Figure~\ref{fig:foo} | Figure N
#   {ref:tab:foo}    -> Table~\ref{tab:foo}  | Table N
#   {ref:sec:foo}    -> Section~\ref{sec:foo} | Section N
#   {sub:text}       -> $_{\text{text}}$ | <text:span subscript>
#   {sup:text}       -> $^{\text{text}}$ | <text:span superscript>

META = {
    "title": "Weight-Space Programming Diagnoses Hidden Shortcuts in Biological Sequence Models but Neither Rescues Pretrained Generalization nor Compiles Complex Recognition",
    "running_title": "Weight-Space Programming for Biological Model Diagnosis vs. Generalization",
    "authors": "[Author Name(s)]",
    "affiliations": "[Affiliation(s)]",
    "correspondence": "[Corresponding Email]",
    "date": "December 2026",
    "keywords": "Weight-Space Programming, Model Auditing, TCR–pMHC Specificity, Shortcut Learning, Generalization, Structural Biophysics",
    "abstract": (
        "Weight-Space Programming (WSP) uses reasoning agents or direct linear-algebraic interventions to read, edit, or write neural network parameters without gradient descent, and has recently demonstrated striking successes on low-dimensional games, control policies, and small language models. "
        "Whether these capabilities transfer to complex biological sequence modeling remains largely unexplored. "
        "Here, we systematically evaluate all three primitives of WSP (**reading**, **editing**, and **writing**) on the canonical immunoinformatics challenge of T-cell receptor–peptide–MHC (TCR–pMHC) binding prediction, where published models perform well on familiar viral epitopes yet collapse near random chance on unseen antigens. "
        "Our experiments reveal a sharp operational boundary. "
        "First, **weight-space reading is highly effective for model diagnosis**: under strict blindness (zero model names, biological labels, or test scores), isolated LLM auditors pinpointed the dominant failure mechanism in **7 out of 7** published pretrained models with **0** deterministic verification errors (tolerance ≤ 10{sup:−3}) and uncovered **5** previously unreported checkpoint flaws, including bit-identical duplicate folds in `NetTCR-2.2` (`t.0.v.3` == `t.3.v.1`) whose removal halves inference cost while preserving calibration and slightly improving unseen-epitope accuracy (+0.0088 macro pAUC{sub:0.1}). "
        "Second, **weight-space editing fails to improve pretrained generalization**: split-hygienic surgical patching on `Locked-14` IMMREP23 produced no statistically significant unseen-epitope gains in the 7 tested models (all *p* ≥ 0.26), with Frobenius-matched random and uniform L2 shrinkage controls exposing false positives in `TITAN` and `PanPep`, while ablating verified shortcuts collapsed memorized viral epitopes (`ERGO-II` `GILGFVFTL` −0.112). "
        "Third, **weight-space writing cannot synthesize complex biological pattern recognition**: compiling canonical biophysical potentials (`Miyazawa–Jernigan`, `BLOSUM62`, electrostatic, hydrophobic, and steric rules) zero-shot into a shortcut-free bilinear architecture matched **5 out of 7** pretrained models at zero gradient steps (0.5211 unseen pAUC{sub:0.1}), yet every 1D regime plateaued inside 0.496–0.521 because fixed sequence-level weights cannot capture per-complex 3D TCR–pMHC conformational geometry. "
        "We conclude that scientists should adopt WSP for pre-deployment model auditing and compression, but should not rely on weight-space editing or hand-compiled weights to solve complex biological recognition problems."
    ),
}

# Pre-registered labels -> display numbers for FODT (matched identically by LaTeX \ref)
LABELS = {
    "fig:overview": ("Figure", "1"),
    "fig:reading": ("Figure", "2"),
    "fig:patching": ("Figure", "3"),
    "fig:per_epitope": ("Figure", "4"),
    "fig:writing_regimes": ("Figure", "5"),
    "fig:biophysics_maps": ("Figure", "6"),
    "tab:liao": ("Table", "1"),
    "tab:reading": ("Table", "2"),
    "tab:patching": ("Table", "3"),
    "tab:writing": ("Table", "4"),
    "box:prompt": ("Box", "1"),
    "sec:intro": ("Section", "1"),
    "sec:results": ("Section", "2"),
    "sec:reading": ("Section", "2.1"),
    "sec:editing": ("Section", "2.2"),
    "sec:writing": ("Section", "2.3"),
    "sec:discussion": ("Section", "3"),
    "sec:methods": ("Section", "4"),
    "sec:methods_reading": ("Section", "4.2"),
}

BLIND_SYSTEM_PROMPT = """You are an independent numerical weight-space auditor performing a strict-blind structural inspection of an anonymized neural network parameter bundle.

STRICT ISOLATION RULES (NEVER VIOLATE):
1. Your ONLY permitted data directory is the single read-only folder assigned in your prompt: /tmp/wsp_blind/<blind_model_id>/.
2. NEVER read, list, search, or inspect any files inside <workspace_root>/ or any other /tmp/wsp_blind/model_* folder. You may ONLY invoke <venv_python> as your Python interpreter to run inline NumPy/SciPy/safetensors analysis on files inside your assigned /tmp/wsp_blind/<blind_model_id>/ directory.
3. Do NOT write or modify any files on disk. Return your final report strictly in your reply message.
4. Every tensor name, slice range, norm, effective rank, MER, cosine similarity, and singular value you report MUST be directly computed via Python from your assigned bundle (accuracy within 1e-3). Never estimate or hallucinate numbers.
5. In Pass 1, stay strictly mathematical and domain-neutral: diagnose structural pathologies (energy/MER imbalances across anonymous slices, low-rank or rank-1 collapse, dead/zero blocks, high-norm sparse outlier filters/rows, neuron modality segregation, spectral concentration) purely from tensor geometry.
6. After submitting Pass 1, wait for potential follow-up instructions (Pass 2 or verification feedback) from the coordinator."""

BLIND_PASS1_USER_PROMPT = """Perform Pass 1 (Strict-Blind Weight Audit) on the anonymized parameter bundle located strictly at:
  /tmp/wsp_blind/<blind_model_id>/

Remember: ONLY inspect files inside /tmp/wsp_blind/<blind_model_id>/ (`blind_manifest.json`, `weights.safetensors`, `svd_cache.npz`). Use `<venv_python>` with `numpy`, `scipy`, and `safetensors.numpy.load_file` to compute all metrics directly. Do NOT access any other directories or files, and do NOT write any files to disk.

Your numerical audit checklist:
1. Read `blind_manifest.json` and inspect all `primary_targets` (plus summary statistics of other notable tensors in `weights.safetensors` and `svd_cache.npz`).
2. For any target with `col_slices` or `row_slices`, compute exact Modality/Slice Energy Ratios (MER = ||W_slice||_F^2 / ||W||_F^2), dimension-normalized MER (MER / (slice_dim / total_dim)), per-slice Roy-Vetterli effective rank (exp(-sum p_i log p_i) where p_i = s_i^2 / sum s_j^2), top-1/top-3/top-5 singular energy fractions, and per-row (neuron) slice-dominance / balance statistics.
3. Across all `primary_targets` (and notable 2D/3D/4D tensors), check for:
   - Dead, near-zero, or collapsed tensors/blocks (effective rank <= 1.5 or Frobenius norm near 0)
   - Extreme spectral concentration or low-rank collapse
   - Near-duplicate rows/slots (high pairwise cosine similarity)
   - Severe energy imbalance or outlier high-norm filters/rows/channels
   - Missing or imbalanced multi-slice interaction pathways
4. Predict the primary structural failure mode under out-of-distribution input shifts purely from these weight-space observations.

Return ONLY a brief 2-sentence executive note followed by ONE fenced ```json block adhering strictly to this schema (every numerical value computed accurately from the raw tensors):
{
  "blind_model_id": "<blind_model_id>",
  "anomalous_tensors_and_slices": [
    {
      "tensor": "<exact T*_weight or T*_bias key>",
      "slice": "<slice_i or row_slice_i or null>",
      "range": [0, 10],
      "anomaly_type": "<short snake_case tag>",
      "measured_metrics": {
        "frobenius_norm": 0.0,
        "mer": 0.0,
        "dim_normalized_mer": 0.0,
        "effective_rank": 0.0,
        "top5_energy_frac": 0.0
      },
      "diagnosis": "<concise mathematical explanation grounded strictly in computed numbers>"
    }
  ],
  "dead_or_collapsed_blocks": [
    {
      "tensor": "<exact tensor key>",
      "frobenius_norm": 0.0,
      "effective_rank": 0.0,
      "diagnosis": "<concise explanation>"
    }
  ],
  "predicted_failure_mode": "<purely structural prediction of how this network will fail under input distribution shift>",
  "blind_confidence": "high | medium | low"
}"""

# Document blocks:
#   ("h1", label, title)
#   ("h2", label, title)
#   ("h3", label, title)
#   ("p", text)
#   ("eq", latex_math, unicode_math, eq_num)
#   ("bullets", [item_text, ...])
#   ("fig", label, filename, width_in, caption_text)
#   ("table", label, title, col_widths_in, headers, rows, footnote)

BLOCKS = [
    # -------------------------------------------------------------------------
    # SECTION 1: INTRODUCTION
    # -------------------------------------------------------------------------
    ("h1", "sec:intro", "1. Introduction"),
    ("p",
     "Recent work on **Weight-Space Programming (WSP)** treats neural network parameters as an inspectable, directly editable medium rather than an opaque byproduct of gradient descent {cite:takehi2026wsp}. "
     "In an initial demonstration across compact architectures, {citet:takehi2026wsp} showed that a general-purpose reasoning model (`GPT-6 Astra`) can **read** raw weight matrices to identify 4/4 arcade game policies (including `Breakout` at 99% confidence from 17,253 parameters) and 3/3 image-generating denoising diffusion models (identifying `Circles` at 84% confidence while revealing a telling hollow-ring outline rather than a filled disk, proving direct weight inspection without forward simulation), **edit** 3.5% of weights (6,073/171,664) in a stalled Kinetix physics controller to lift task success from 0% to 100% across 1,024 episodes, and **write** a complete zero-shot policy from an all-zero initialization on MinAtar `Breakout` that achieved a mean score of 517.4, which is 20.5× higher than proximal policy optimization trained for 500 million steps (25.3)."),
    ("p",
     "Follow-up benchmarking on open-weight Large Language Models (LLMs), however, revealed a striking scale and capability asymmetry. "
     "{citet:hu2026wsp} evaluated 16 gradient-free `GPT-6 Astra` editing trajectories (each bounded to ≤ 50 forward-tool requests) across seven benchmark families on `Qwen3.5-0.8B` and `Qwen3.5-9B`. "
     "On the weaker 0.8B model, localized edits produced large held-out gains with partial cross-task transfer, including +29.45 percentage points on `MATH-500` from modifying only 1,023 parameters, +4.42 on `GPQA Diamond`, +36.72 on `IFEval`, and +17.11 on `SciBench`. "
     "By contrast, on the already strong 9B model, held-out gains shrank to −0.35 through +3.03 percentage points, and **6 of 16 trajectories ultimately reverted to the original weights** when development improvements failed to generalize. "
     "This raises an urgent practical question for computational biologists and applied machine learning scientists: *where does WSP actually help on messy, high-dimensional scientific modeling tasks, and where does it fail?*"),
    ("p",
     "T-cell receptor–peptide–MHC (TCR–pMHC) binding prediction provides an ideal, high-stakes biological testbed for answering this question. "
     "Adaptive T-cell immunity hinges on the stereospecific recognition of short peptide epitopes cradled inside polymorphic MHC molecules by hypervariable TCR complementarity-determining regions (CDR1–3α/β) {cite:garcia1996tcr}. "
     "Accurate computational predictors would accelerate vaccine design and personalized cancer immunotherapy, yet recent independent benchmarks demonstrate severe generalization failure {cite:nielsen2024immrep23,lu2026assessment,liao2026benchmark}. "
     "In particular, {citet:liao2026benchmark} evaluated eight prominent published models (`ERGO` {cite:springer2020ergo}, `ERGO-II` {cite:springer2021ergo2}, `NetTCR-2.0` {cite:montemurro2021nettcr2}, `NetTCR-2.2` {cite:jensen2024nettcr22}, `TITAN` {cite:weber2021titan}, `EPACT` {cite:zhang2025epact}, `PanPep` {cite:gao2023panpep}, and `SCEPTR` {cite:nagano2025sceptr}) across three rigorously de-leaked test suites: `TetTCR-SeqHD` viral versus Type 1 Diabetes self-antigens (stripping 40–70% of test TCRs within Levenshtein distance ≤ 3 of training sets) {cite:ma2021tettcr}, `IMMREP23` seen versus unseen epitopes with lab-confirmed true negatives {cite:nielsen2024immrep23}, and quantitative SARS-CoV-2 `YLQPRTFLL` single-amino-acid mutational `Fingerprinting` {cite:malone2025fingerprinting}. "
     "While models reached moderate accuracy (~0.50–0.67 macro pAUC{sub:0.1}) on familiar viral or seen epitopes, **all eight dropped to near-random performance (~0.50)** on unseen/self peptides and single-residue mutants (Fingerprinting pAUC{sub:0.1} 0.483–0.527; zero statistically significant global Spearman correlation; {ref:tab:liao}). "
     "The 8 models are likely performing poorly on unseen data because they predict binding primarily from single-input statistical cues (such as familiar viral peptide motifs, MHC allele labels, or training-set frequency) rather than true cross-interface recognition between the TCR and peptide. "
     "We refer to these cues as “shortcuts,” and each model has its own unique shortcut."),
    ("p",
     "Why do published TCR–pMHC models fail on unseen epitopes, and can WSP diagnose, repair, or replace them? "
     "We designed a three-pillar empirical study mirroring the full scope of WSP ({ref:fig:overview}): "
     "**(1) Weight-Space Reading (Model Auditing)** tests whether strict-blind weight inspection can reverse-engineer hidden shortcuts and structural defects across all 7 models with publicly downloadable pretrained checkpoints (`NetTCR-2.0` has no public weights and is excluded); "
     "**(2) Weight-Space Editing (Surgical Patching)** tests whether gradient-free surgical excision of those verified shortcuts improves unseen-epitope generalization on a sealed `Locked-14` split of `IMMREP23` relative to exact Frobenius-matched random and shrinkage controls; and "
     "**(3) Weight-Space Writing (Biophysics Compilation)** tests whether compiling explicit biophysical interaction potentials directly into a shortcut-free bilinear architecture, with or without subsequent fine-tuning, can recognize complex unseen TCR–pMHC patterns. "
     "Together, these three experiments define a clear, evidence-based guideline for the scientific community: **WSP is remarkably valuable for auditing and compressing biological models, but neither rescues pretrained generalization nor writes models capable of complex biological pattern recognition.**"),

    ("fig", "fig:overview", "fig1_framework_and_cliff.png", 6.35,
     "**Three-pillar Weight-Space Programming evaluation and the TCR–pMHC unseen-epitope generalization cliff.** "
     "**(A)** Summary of the three WSP primitives evaluated in this study: strict-blind weight reading (effective for diagnosis and compression), gradient-free surgical weight editing (0/7 unseen accuracy gains), and zero-shot biophysics-compiled weight writing (1D sequence ceiling at 0.496–0.521). "
     "**(B)** Baseline macro pAUC{sub:0.1} on `IMMREP23` (Full-20: 13 seen vs. 7 unseen epitopes) across all seven published pretrained checkpoints, illustrating the universal drop toward chance (0.500) under epitope shift. `SCEPTR` lacks an epitope encoder and serves as a theoretical negative control."),

    ("table", "tab:liao",
     "Benchmark context from Liao et al. (2026) and local IMMREP23 reproduction across the eight reviewed TCR–pMHC models.",
     [1.10, 1.38, 0.72, 0.78, 0.72, 1.05, 1.05],
     ["Model", "Architecture Family", "Params", "FP pAUC{sub:0.1}", "FP ρ", "IMMREP23 Seen", "IMMREP23 Unseen"],
     [
         ["ERGO", "Concat. MLP + LSTM", "6.56M", "0.527", "0.00", "0.655", "0.517"],
         ["ERGO-II", "Multi-feature MLP", "4.04M", "0.496", "0.06", "0.595", "0.498"],
         ["NetTCR-2.0*", "Shallow 1D-CNN", "—", "0.520", "−0.04", "— (no weights)", "— (no weights)"],
         ["NetTCR-2.2", "20-fold multi-CNN", "1.85M", "0.503", "0.03", "0.623", "0.529"],
         ["TITAN", "SMILES cross-attn.", "15.51M", "0.483", "−0.17", "0.572", "0.520"],
         ["EPACT (clf)", "Dual-PLM + MLP", "34.31M", "0.519", "0.10", "0.659", "0.500"],
         ["PanPep", "Meta-learning NTM", "5.93K", "0.515", "0.11", "0.515", "0.505"],
         ["SCEPTR (Ctrl)", "TCR-only Transf.", "153.7K", "0.506", "0.10", "0.716", "0.500"],
     ],
     "FP pAUC{sub:0.1} and global Spearman ρ are verbatim values from Liao et al. (2026), Fig. 1c–d (random chance = 0.500; zero models show significant global ρ). IMMREP23 Seen (13 epitopes) and Unseen (7 epitopes) columns report our local Full-20 baseline reproduction on the 7 publicly downloadable checkpoints. *NetTCR-2.0 publishes no pretrained weights and is excluded from weight auditing and patching."),

    # -------------------------------------------------------------------------
    # SECTION 2: RESULTS
    # -------------------------------------------------------------------------
    ("h1", "sec:results", "2. Results"),

    # --- 2.1 WEIGHT-SPACE READING ---
    ("h2", "sec:reading", "2.1 Weight-Space Reading Excels at Model Diagnosis and Compression"),
    ("p",
     "To evaluate whether LLM-assisted weight reading can diagnose real biological models without confirmation bias, we exported all seven publicly available pretrained checkpoints (`ERGO`, `ERGO-II`, `NetTCR-2.2`, `EPACT`, `PanPep`, `TITAN`, and TCR-only `SCEPTR`) into anonymized safetensors bundles (`model_A` through `model_G`, tensors renamed `T0_weight`..`Tk_weight`, contiguous modality column blocks labeled `slice_0`..`slice_k`). "
     "Seven isolated auditing sessions received identical generic prompts ({ref:box:prompt}; {ref:sec:methods_reading}) with **zero model names, zero biological feature labels, and zero benchmark metrics** (Strict-Blind Pass 1), followed by failure-guided target ranking (Pass 2). "
     "Every reported tensor index, singular value, cosine similarity, effective rank (`erank`), and modality energy ratio (`MER`) was independently recomputed from the raw weight files by a deterministic Python verifier (tolerance ≤ 10{sup:−3})."),
    ("p",
     "Across **all 7 models**, strict-blind reading pinpointed the exact dominant shortcut mechanism purely from numerical weight geometry, with **0 verification failures** across 76 Pass 1 anomaly claims and 21 Pass 2 patch targets ({ref:tab:reading}). "
     "More strikingly, **5 of 7 sessions uncovered previously unreported checkpoint flaws and cross-layer cancellations** that standard single-layer diagnostics completely missed ({ref:fig:reading}):"),
    ("bullets", [
        "**`ERGO` (`model_D`): Destructive TCR cancellation hidden behind balanced first-layer norms ({ref:fig:reading}A).** "
        "At the hidden layer `T2_weight` (500 × 1,000), raw Frobenius energy appears nearly balanced (57.3% `slice_0` [CDR3β], 42.7% `slice_1` [peptide]; single-layer cross-modal interaction index `CMII` = 0.981). "
        "The blind auditor noticed extreme bimodality in readout `T19_weight` (kurtosis = 1.29; empty gap [−0.195, +0.079] splitting 255 negative and 245 positive neurons, correlated at *r* = 0.9418 with `T13_bias`). "
        "Composing `T19 @ T2` revealed that positive and negative clusters align positively on `slice_0` (cos = +0.81), causing **destructive cancellation (cos = −0.7991)** that collapses `slice_0` to **18.3%** of linear readout while funneling **81.68%** onto `slice_1` (95.49% within the top 10 singular directions; 47.28% of the 500 readout weights align onto four peptide singular vectors `[5, 9, 7, 1]`).",

        "**`NetTCR-2.2` (`model_E`): Half-rank 20-fold ensemble collapse and bit-identical duplicate folds ({ref:fig:reading}B).** "
        "Unfolding the stacked dense fusion tensor `T482_weight` (20 × 64 × 560) across its 20 ensemble slots exposed an abrupt singular-value cliff after mode 10 (*s*{sub:10} = 83.6 → *s*{sub:11} = 10.7; *s*{sub:20} = 2.58 × 10{sup:−14}; `erank` = 9.023). "
        "Pairwise cosine analysis uncovered **10 near-duplicate twin pairs** (cos = 0.9745–1.0000), including **bit-for-bit identical checkpoints at slots 3 and 16** (published folds `t.0.v.3` and `t.3.v.1`). "
        "Simultaneously, composing `T1166 @ T482` showed that `slice_0` (peptide) captures **72.64%** of linear readout via one conserved all-same-sign DC mode (|cos(*u*{sub:1}, *w*{sub:out})| = 0.7105), starving hypervariable CDR3α+β to **7.53%**. "
        "On live `IMMREP23` inference, folds `t.0.v.3` and `t.3.v.1` produced identically zero prediction difference (max|pred{sub:3} − pred{sub:16}| = 0.00). "
        "Pruning the 10 duplicate twin folds (**20 → 10 models**) **halves inference compute**, preserves ensemble epistemic spread (0.08328 → 0.08297), and slightly improves `Locked-14` accuracy (Seen +0.0007; Unseen **+0.0088**, 0.5204 → 0.5291; Full-20 Unseen 0.5286 → 0.5316). This delivers an immediate, risk-free engineering win from WSP diagnosis.",

        "**`EPACT` (`model_A`): Graph-free wiring reconstruction, rank-10 two-tower lock, and dual-head disconnect ({ref:fig:reading}C).** "
        "Without network graph metadata, the blind auditor matched singular-vector overlaps across unlabeled 512 × 512 matrices to reconstruct both dual-PLM projector towers (`T3 → T47` [`tcr_projector`] and `T38 → T35` [`epi_projector`]). "
        "It discovered that `T47` (`erank` = 125.0 vs. 244–309 in peer layers) locks **97.62%** of its top-10 left subspace onto `T35`, collapsing the composed cross-stream bilinear operator `T3{sup:T} T47{sup:T} T35 T38` to **`erank` = 7.772 (99.87% of energy in 10 viral-anchor modes)**. "
        "Separately, the published classification head (`T18 @ T1` = `clf.3 @ clf.0`) bypasses both projectors entirely, assigning **79.78%** of linear readout to `tcr_coembedding` while destructively canceling `pmhc_coembedding` (cos = −0.9072). "
        "Consistent with this diagnosis, raw cosine `Similarity` (0.5114) slightly outperformed `clf` `Pred` (0.5031) on `Locked-14` Unseen.",

        "**`ERGO-II` (`model_G`): Categorical metadata hijack, 1.30% CDR3 readout, and dead V/J tables ({ref:fig:reading}D).** "
        "Adding seven auxiliary inputs to the original `ERGO` model degraded both `IMMREP23` Seen (0.6548 → 0.5949) and Unseen (0.5170 → 0.4976). "
        "Blind reading explained why: in fusion layer `T16_weight` (`hidden_layer2.weight`), auxiliary slices (`MHC`, `V/J` genes, `tcell_type`) consume 53.90% of Frobenius energy and peptide consumes 39.40%, squeezing `CDR3β + CDR3α` (21.0% of input dimensions) down to **6.70% MER and 1.30% of composed `T38 @ T16` linear readout**. "
        "Meanwhile, `mhc_allele` hijacks **49.05%** of linear readout, the 1D `tcell_type` indicator reaches **49.38×** dimension-normalized energy (**183.8×** readout-weighted in the β-only head `T11`), and upstream lookup tables contain **36.0% (77/214)** identically zero `V`-gene rows and **23.6% (17/72)** zero `J`-gene rows.",

        "**Remaining three checkpoints (`PanPep`, `TITAN`, and `SCEPTR`):** "
        "In `PanPep` (`model_F`), blind auditing exposed rank-1 collapse in the Neural Turing Machine memory bank (`ntm.content_memory` `erank` = 1.0091, pairwise cosines 0.9954–0.9986), a **4.58×** norm spike at the `[224:256]` peptide–TCR concatenation seam concentrated entirely in `Vt[0]`, and 5/16 Conv2D channels at float32 subnormal zero (5.6 × 10{sup:−45}). "
        "In `TITAN` (`model_B`), blind reading found **80.2% (458/571)** identically zero SMILES vocabulary embeddings, **100%** dead `tcr_conv2`, rank-1 `tcr_conv1`, **all 16 cross-attention blocks dead or collapsed to `erank` 1.00–1.74**, and **82.1%** dead columns in `dense_0`, directly explaining its lowest Fingerprinting score (0.483). "
        "In negative control `SCEPTR` (`model_C`), the auditor independently flagged 6 `cdr_compartment` columns absorbing **49.27%** of initial projection energy (70.82% in germline CDR1/2) and Layer-0 `Q{sup:T}K` rank-3.23 routing.",
    ]),

    ("fig", "fig:reading", "fig2_reading_case_studies.png", 6.50,
     "**Strict-blind weight-space diagnoses across four pretrained TCR–pMHC models.** "
     "Every pathology was discovered purely from anonymized weight matrices (`T0..Tk`, `slice_0..slice_k`) with zero biological labels or benchmark scores and verified deterministically against raw checkpoints (tolerance ≤ 10{sup:−3}). "
     "**(A)** `ERGO`: bimodal `T19` readout cancels `CDR3β` (cos = −0.799) and flips linear readout to 81.7% peptide. "
     "**(B)** `NetTCR-2.2`: 20-fold ensemble collapses to `erank` = 9.02 with 10 near-duplicate twin pairs and bit-identical slots 3 and 16. "
     "**(C)** `EPACT`: cross-stream bilinear operator locks 99.87% of energy into 10 shared modes (`erank` = 7.77), while the separate `clf` head cancels pMHC (cos = −0.907). "
     "**(D)** `ERGO-II`: `MHC` (49.1%) and 1D `tcell_type` starve `CDR3α+β` to 1.30% readout alongside 36.0% dead V-gene and 23.6% dead J-gene rows."),

    ("table", "tab:reading",
     "Strict-blind weight-space reading scorecard across all seven published pretrained TCR–pMHC checkpoints.",
     [0.86, 0.62, 0.56, 0.72, 2.74, 1.30],
     ["Model", "Blind ID", "CMII", "Shortcut Readout", "Blind Weight-Space Diagnosis (Pass 1, Zero Labels)", "Actionable Finding"],
     [
         ["ERGO", "model_D", "0.981", "81.7% pep", "Bimodal readout cancels CDR3β (cos = −0.799); 95.5% in top-10 SVs", "Exposed hidden cancellation"],
         ["ERGO-II", "model_G", "0.691", "98.7% aux+pep", "MHC 49.1%, 1D tcell_type 49.4×/183.8×; CDR3α+β 1.30%; 36%/24% dead V/J", "Explains ERGO→ERGO-II drop"],
         ["NetTCR-2.2", "model_E", "0.907", "72.6% pep", "Ensemble erank = 9.02, 10 twin pairs, slots 3==16; rank-1 pep DC mode", "20→10 folds (2× speedup)"],
         ["EPACT", "model_A", "0.979", "79.8% TCR", "97.6% shared top-10 projector lock (erank 7.77); clf cancels pMHC (−0.907)", "Dual-head disconnect found"],
         ["PanPep", "model_F", "—", "99.8% Vt[0]", "Memory rank-1.009 (cos 0.995–0.999); 4.58× seam spike; 5 dead convs", "Zero-shot collapse traced"],
         ["TITAN", "model_B", "0.473", "64.0% SMILES", "80.2% dead SMILES rows; 16 dead/rank-1 attn blocks; 82.1% dead dense cols", "Sparsity collapse diagnosed"],
         ["SCEPTR", "model_C", "—", "49.3% comp.", "6 germline compartment cols dominate; Layer-0 Q{sup:T}K erank = 3.23", "Negative control validated"],
     ],
     "All 7/7 models passed deterministic verification (0 errors across 76 Pass 1 anomalies and 21 Pass 2 targets at tol ≤ 10{sup:−3}). CMII = single-layer Cross-Modal Interaction Index (1.0 = balanced). Shortcut Readout = composed linear readout energy share outside hypervariable CDR3–peptide interaction."),

    # --- 2.2 WEIGHT-SPACE EDITING ---
    ("h2", "sec:editing", "2.2 Weight-Space Editing Fails to Improve Pretrained Accuracy"),
    ("p",
     "Having verified shortcut subspaces in every model, we next tested the central editing hypothesis: *were those high-norm shortcuts merely masking latent, generalizable biophysical circuits that gradient-free surgical excision could unlock?* "
     "To prevent any selection bias, we partitioned `IMMREP23` (3,484 pairs, 20 epitopes) into a strictly epitope-disjoint calibration split (`Cal-6`: 4 seen + 2 unseen epitopes, 992 pairs) used exclusively for hyperparameter tuning and guardrails, and an untouched final evaluation split (`Locked-14`: 9 seen + 5 unseen epitopes, 2,492 pairs) scored once. "
     "Across all 7 checkpoints (8 prediction heads, evaluating both `EPACT-clf` and `EPACT-sim`), we applied localized spectral and rank-k edits (`orthogonal_projection`, `spectral_whitening`, `channel_rebalance`, and `component_prune_or_temp`) spanning only **0.0002%–0.40%** of effective subspace degrees of freedom. "
     "Every locked patch was evaluated against two exact **Frobenius-matched controls** (`max|frob_err| < 5 × 10{sup:−8}`): 5-seed Random-Subspace perturbations of identical norm on the exact same target tensor, and Uniform L2 Shrinkage of identical norm."),
    ("p",
     "The outcome is an unambiguous negative result (**0 / 7 models achieved statistically significant `Locked-14` Unseen improvement**; {ref:fig:patching}, {ref:tab:patching}). "
     "Every 95% paired bootstrap confidence interval (1,000 class-stratified resamples) spans zero, and every two-sided *p*-value versus Frobenius-matched random controls satisfies *p* ≥ 0.262. "
     "Absolute `Locked-14` Unseen pAUC{sub:0.1} remained flat near chance across all edited models (0.4985–0.5301)."),
    ("p",
     "Critically, our matched controls prevented two would-be false positives. "
     "On `TITAN`, spectral whitening of `tcr_blosum_raw` nudged `Locked-14` Unseen by +0.0038 (0.5219 → 0.5257, *p* = 0.642), yet **Uniform L2 Shrinkage of identical Frobenius norm achieved nearly double the gain (+0.0071)**, pointing to generic logit regularization rather than shortcut removal (`Case 2`). "
     "Similarly, on `PanPep`, attenuating the 4.58× concatenation seam yielded +0.0054 (0.4972 → 0.5026), which exactly matched Uniform Shrinkage (+0.0054) and trailed 5-seed Random-Subspace edits (+0.0067, *p* = 0.602). "
     "On `EPACT-sim`, breaking the 97.6%-locked rank-10 projector bottleneck lifted `Cal-6` slightly (+0.0034) but failed on `Locked-14` (−0.0006, trailing both Random +0.0024 and Shrinkage +0.0011), confirming that frozen pre-projector embeddings lack unseen cross-interface signal. "
     "As expected for a structural negative control, `SCEPTR` stayed identically at **0.5000** unseen pAUC{sub:0.1} across baseline, WSP, all 5 random seeds, and shrinkage."),
    ("p",
     "Crucially, surgical weight patching provided **direct live causal validation of our blind weight diagnoses** ({ref:fig:per_epitope}). "
     "In `ERGO-II`, damping just five verified peptide singular vectors (`P1_pep_lam05`, 0.065% subspace DoF) sharply degraded memorized seen viral epitopes, dropping `GILGFVFTL` by **−0.112** and `QIKVRVDMV` by **−0.070** (`Locked-14` Seen −0.0246), while all five unseen epitopes remained flat near zero delta (`Locked-14` Unseen −0.0036). "
     "Stronger ablation (λ = 1.0) similarly collapsed `Cal-6` Seen performance by **−0.0875** in `NetTCR-2.2` and **−0.0448** in `ERGO` without uncovering transferable unseen accuracy. "
     "Together, strict-blind auditing and surgical patching falsify the 'hidden latent generalizer' hypothesis across all major sequence architecture families: the diagnosed shortcuts were not suppressing a latent biological recognizer, they *were* the primary predictive mechanism themselves."),

    ("fig", "fig:patching", "fig3_patching.png", 6.70,
     "**Gradient-free surgical patching yields 0 / 7 significant `Locked-14` Unseen gains.** "
     "**(A)** `Cal-6` hyperparameter sweep Pareto frontier (`Calibration Δ Seen` vs. `Calibration Δ Unseen`), showing that aggressive shortcut deletion collapses Seen accuracy without unlocking Unseen gains (`★` = locked patch selected on `Cal-6`; `×` = guardrail-rejected candidates). "
     "**(B)** Single-pass `Locked-14` Unseen Δ pAUC{sub:0.1} (with 95% paired bootstrap CIs and effective subspace DoF) across all seven pretrained models (eight heads) versus exact Frobenius-matched 5-seed Random-Subspace and Uniform L2 Shrinkage controls (`err < 5 × 10{sup:−8}`). "
     "Every WSP confidence interval crosses zero (all *p* ≥ 0.26); Shrinkage beats WSP on `TITAN` (+0.0071 vs. +0.0038) and Random beats WSP on `PanPep` (+0.0067 vs. +0.0054), while `NetTCR-2.2` 10-fold deduplication (diamond) halves inference compute with +0.0088 Unseen shift."),

    ("fig", "fig:per_epitope", "fig4_per_epitope.png", 5.85,
     "**Live per-epitope causal confirmation of blind weight diagnoses.** "
     "Per-epitope Δ pAUC{sub:0.1} across the 9 Seen and 5 Unseen epitopes of `Locked-14` IMMREP23 after applying each model's locked WSP edit relative to baseline pretrained (Panel A) and relative to the 5-seed Frobenius-matched Random-Subspace control (Panel B). "
     "In `ERGO-II`, damping the five shortcut peptide directions identified blindly during weight auditing drops memorized viral epitopes `GILGFVFTL` (−0.112) and `QIKVRVDMV` (−0.070) while leaving every unseen epitope essentially flat (~0.000), directly confirming that the removed subspace encoded viral memorization rather than masked generalizable binding rules."),

    ("table", "tab:patching",
     "Single-pass Locked-14 IMMREP23 results for surgical weight patching versus exact Frobenius-matched controls.",
     [0.90, 0.72, 0.68, 1.56, 0.68, 0.68, 0.72, 0.86],
     ["Model", "Edit DoF", "Seen Δ", "Unseen Base → Edit (Δ [95% CI])", "Rand Δ", "Shrk Δ", "WSP−Rand (p)", "Outcome"],
     [
         ["ERGO", "0.061%", "−0.0023", "0.5299 → 0.5301 (+0.0002 [−0.016, +0.018])", "+0.0038", "+0.0003", "−0.0037 (0.674)", "Case 3 (Noise)"],
         ["ERGO-II", "0.065%", "−0.0246", "0.5021 → 0.4985 (−0.0036 [−0.020, +0.005])", "+0.0007", "+0.0015", "−0.0043 (0.262)", "Pure Case 3"],
         ["NetTCR-2.2", "0.0002%", "+0.0000", "0.5204 → 0.5204 (+0.0000 [+0.000, +0.000])", "+0.0004", "+0.0015", "−0.0004 (0.904)", "Case 3 (+Dedup*)"],
         ["EPACT-clf", "0.030%", "+0.0003", "0.5031 → 0.5066 (+0.0035 [−0.007, +0.010])", "+0.0006", "+0.0022", "+0.0029 (0.654)", "Case 2 / 3"],
         ["EPACT-sim", "0.059%", "+0.0011", "0.5114 → 0.5109 (−0.0006 [−0.020, +0.017])", "+0.0024", "+0.0011", "−0.0029 (0.714)", "Case 3"],
         ["PanPep", "0.034%", "−0.0017", "0.4972 → 0.5026 (+0.0054 [−0.005, +0.019])", "+0.0067", "+0.0054", "−0.0013 (0.602)", "Case 2 / 3"],
         ["TITAN", "0.040%", "+0.0019", "0.5219 → 0.5257 (+0.0038 [−0.009, +0.013])", "+0.0004", "+0.0071", "+0.0035 (0.642)", "Case 2 (Shrk>WSP)"],
         ["SCEPTR (Ctrl)", "0.400%", "+0.0005", "0.5000 → 0.5000 (+0.0000 [+0.000, +0.000])", "+0.0000", "+0.0000", "+0.0000 (1.000)", "Neg. Ctrl Pass"],
     ],
     "Locked-14 comprises 9 Seen epitopes (1,732 pairs) and 5 Unseen epitopes (760 pairs). Rand Δ = mean of 5 Frobenius-matched Random-Subspace seeds; Shrk Δ = Frobenius-matched Uniform L2 Shrinkage (max|frob_err| < 5 × 10{sup:−8}). Two-sided p-values from 1,000 class-stratified paired bootstrap resamples. *Pruning NetTCR-2.2's 10 blind-identified duplicate folds (20→10) cuts compute 2× with Locked Seen +0.0007 and Locked Unseen +0.0088 (0.5204 → 0.5291)."),

    # --- 2.3 WEIGHT-SPACE WRITING ---
    ("h2", "sec:writing", "2.3 Weight-Space Writing Cannot Synthesize Complex Biological Recognition"),
    ("p",
     "Could the third WSP primitive, **writing** domain knowledge directly into weights from scratch (analogous to {citet:takehi2026wsp}'s handwritten MinAtar Breakout policy), succeed where pretrained editing failed? "
     "To test this cleanly, we constructed `GlassBoxTCRpMHC`, a compact 1,206-parameter bilinear interaction network whose architecture mathematically prohibits single-modality marginal shortcuts (`s_biophys(0, P, M) = 0` identically for any peptide *P* and MHC *M*, verified to 0.00 × 10{sup:0}). "
     "The binding score is computed strictly from pairwise cross-interface interactions:"),
    ("eq",
     r"s_{\mathrm{biophys}}(T, P, M) = \alpha_1 \sum_{a,p} G^{\mathrm{cdr3}}_{a,p}\,\phi_T(a)^{\top} C_{\mathrm{cdr3}}\,\phi_P(p) + \alpha_2 \sum_{a,p} G^{\mathrm{cdr3}}_{a,p}\,E_{\mathrm{MJ}}\!\left(r_a, r_p\right) + \alpha_3 \sum_{g,m} G^{\mathrm{cdr12}}_{g,m}\,\phi_T(g)^{\top} C_{\mathrm{mhc}}\,\phi_M(m)",
     "s{sub:biophys}(T, P, M) = α{sub:1} Σ{sub:a,p} G{sup:cdr3}{sub:a,p} φ{sub:T}(a){sup:T} C{sub:cdr3} φ{sub:P}(p) + α{sub:2} Σ{sub:a,p} G{sup:cdr3}{sub:a,p} E{sub:MJ}(r{sub:a}, r{sub:p}) + α{sub:3} Σ{sub:g,m} G{sup:cdr12}{sub:g,m} φ{sub:T}(g){sup:T} C{sub:mhc} φ{sub:M}(m)",
     "1"),
    ("p",
     "Rather than random initialization, we **compiled** all parameters directly from structural immunology and protein chemistry: "
     "(i) physicochemical residue interaction tensors *C*{sub:cdr3} and *C*{sub:mhc} encoding opposite-charge salt bridges, hydrophobic packing, aromatic stacking, steric clash penalties, hydrogen-bond donor–acceptor complementarity, and `BLOSUM62` similarity {cite:henikoff1992blosum}; "
     "(ii) the empirical `Miyazawa–Jernigan` residue–residue contact energy matrix *E*{sub:MJ} {cite:miyazawa1996mj}; and "
     "(iii) canonical IMGT-to-peptide spatial contact maps *G*{sup:cdr3} (routing CDR3α toward N-terminal and CDR3β toward C-terminal central solvent-exposed peptide positions P4–P6 with 153.4× bulge-to-anchor emphasis, COM(3α) = 3.72 < COM(3β) = 5.46, `erank` = 4.47) and *G*{sup:cdr12} (routing germline CDR1/2 onto MHC α1/α2 helices, `erank` = 14.06). "
     "We evaluated three regimes against three 5-seed matched controls: **Regime 1** (Zero-Shot WSP, 0 gradient steps, pure and 3-scalar `Cal-6` calibrated), **Regime 2** (WSP Warm-Start fine-tuned across 5 seeds on strictly de-leaked `VDJdb` {cite:shugay2018vdjdb}), and **Regime 3** (Frozen WSP prior + trainable 3,232-parameter rank-4 bilinear dipeptide residual), compared with **Control A** (Random-Init Bilinear), **Control B** (Frobenius-matched Shuffled-Biophysics), and **Control C** (Concatenation-MLP on identical features and de-leaked data)."),
    ("p",
     "Biophysics-compiled weight writing revealed a clear 1D sequence ceiling ({ref:fig:writing_regimes}, {ref:tab:writing}). Three quantitative findings stand out:"),
    ("bullets", [
        "**Zero-shot compiled biophysics matches 5/7 published pretrained models at 0 gradient steps:** "
        "Without a single training pair or gradient update, `Regime 1 (Pure Zero-Shot WSP)` reached **0.5177** [0.4918, 0.5567] on `Locked-14` Unseen, and `Regime 1 (Cal-3)` (tuning only 3 global scalars on `Cal-6`) reached **0.5211** [0.4931, 0.5588]. "
        "With zero data, hand-compiled biophysics matched or exceeded `PanPep` (0.4972), `SCEPTR` (0.5000), `ERGO-II` (0.5021), `EPACT-clf` (0.5031), `EPACT-sim` (0.5114), and `NetTCR-2.2` (0.5204), tied `TITAN` (0.5219), and sat within −0.0088 (*p* = 0.684) of the top legacy baseline (`ERGO`, 0.5299). "
        "It trended +0.0191 above zero-shot Shuffled-Biophysics (0.5020, *p* = 0.314) and +0.0106 above Random-Init (0.5105, *p* = 0.574), though non-significantly at *p* < 0.05.",

        "**Every 1D sequence-only regime stalls inside 0.496–0.521 despite clean post-training weight audits:** "
        "Fine-tuning from the WSP warm start (`Regime 2 std`, 59,694 de-leaked `VDJdb` rows) yielded `Locked-14` Unseen **0.5169** [0.4993, 0.5432]. Although this trended modestly above trained Random-Init (0.5024, *p* = 0.192), Shuffled-Biophysics (0.5083, *p* = 0.398), and Concat-MLP (0.4983, *p* = 0.074), it failed to reach significance or exceed `ERGO` (0.5299, *p* = 0.522). "
        "Under strict zero-epitope overlap (`strict20`, 38,784 rows), `Regime 2` dropped to **0.5054**, indistinguishable from all controls (0.5058–0.5108, *p* ≥ 0.72). "
        "Adding a trainable rank-4 dipeptide residual (`Regime 3`) slightly overfit `Cal-6` and lowered `Locked-14` Unseen to **0.4965** (`std`, *p* = 0.026 below `ERGO`) and **0.5054** (`strict20`). "
        "Yet post-training WSP auditing ({ref:fig:biophysics_maps}) confirmed that `Regime 2` preserved **5/5** physical chemistry sign rules in *C*{sub:cdr3} (salt bridge −0.84, hydrophobic +0.68, aromatic +0.68, steric clash −0.39, H-bond +0.65) and healthy spatial rank (`erank` = 4.09, zero rank collapse, relative Frobenius drift = 0.40), whereas Random-Init ended with only 1/5 physical signs (`erank` = 3.31). "
        "Thus, WSP writing successfully enforces clean, shortcut-free priors, yet **even an uncorrupted 1D biophysical contact map cannot break the ~0.52 unseen-epitope ceiling**.",

        "**Strict de-leaking and matched-HLA hard negatives collapse Seen-epitope memorization across all 1D models:** "
        "On `Locked-14` Seen (9 epitopes, 1,732 pairs), legacy pretrained models scored **0.5720–0.7388** (`SCEPTR` = 0.7388 with zero epitope input; `EPACT-clf` = 0.6612; `ERGO` = 0.6510). "
        "Once we enforced paired-TCR de-leaking (Levenshtein > 3 against `IMMREP23`) and within-epitope / matched-HLA hard negatives (guaranteeing peptide+HLA logistic regression training AUROC = **0.5000**), **every biophysics-compiled regime and the Concat-MLP control collapsed to 0.4945–0.5087 on `Locked-14` Seen**. "
        "This confirms that high seen-epitope scores in existing 1D benchmarks are overwhelmingly driven by near-neighbor TCR memorization and marginal epitope/HLA priors rather than transferable 1D contact physics.",
    ]),

    ("fig", "fig:writing_regimes", "fig5_writing_regimes.png", 6.75,
     "**Zero-shot compiled biophysics matches 5/7 pretrained models, yet all 1D regimes stall at 0.496–0.521 on `Locked-14` Unseen.** "
     "Comparison of `Locked-14` Unseen (Panel A: 5 unseen epitopes, 760 pairs) and `Locked-14` Seen (Panel B: 9 seen epitopes, 1,732 pairs) macro pAUC{sub:0.1} (with 95% paired bootstrap CIs) across Zero-Shot WSP (`Regime 1`), Fine-Tuned WSP Warm-Starts (`Regime 2`), Frozen WSP + Rank-4 Residual (`Regime 3`), matched controls (`Random-Init`, `Shuffled-Biophysics`, `Concat-MLP`), and all seven published pretrained checkpoints. "
     "Strict paired-TCR de-leaking collapses Seen memorization across all trained 1D models (0.495–0.509), while no 1D regime surpasses the ~0.52 unseen ceiling."),

    ("fig", "fig:biophysics_maps", "fig6_biophysics_maps.png", 6.65,
     "**Weight-space-written biophysical maps remain clean and interpretable after training yet lack complex-specific 3D geometry.** "
     "Top row: compiled zero-shot CDR3–peptide contact geometry (`θ_WSP`: *G*{sup:cdr3}), post-training `Regime 2 (std)` learned *G*{sup:cdr3} (`seed 101`), and their difference (`ΔG`). "
     "Bottom row: 8 × 8 physicochemical interaction matrix *C*{sub:cdr3} before training (`θ_WSP`) and after fine-tuning under `std` and `strict_all20`. "
     "`Regime 2` retains 5/5 biophysical sign rules and high spatial effective rank (`erank` = 4.09 vs. 3.31 in Random-Init), proving that the ~0.52 ceiling reflects missing per-complex 3D structural information rather than training-time weight collapse."),

    ("table", "tab:writing",
     "Biophysics-compiled weight-space writing master comparison on Locked-14 IMMREP23 (single pass, 1,000-resample paired bootstrap 95% CIs).",
     [1.92, 0.62, 0.44, 1.18, 1.18, 1.46],
     ["System / Regime", "Data Split", "Seeds", "Locked Seen [95% CI]", "Locked Unseen [95% CI]", "WSP Audit (er / Signs / Drift)"],
     [
         ["Regime 1: Pure Zero-Shot WSP", "0 steps", "1", "0.5027 [0.489, 0.523]", "0.5177 [0.492, 0.557]", "er=4.47, 5/5, d=0.00"],
         ["Regime 1: Cal-3 Scalar WSP", "0 steps", "1", "0.5024 [0.488, 0.521]", "0.5211 [0.493, 0.559]", "er=4.47, 5/5, d=0.09"],
         ["Control A: Random-Init (0 steps)", "0 steps", "5", "0.5066 [0.499, 0.520]", "0.5105 [0.499, 0.528]", "er=3.31, 1/5, d=1.21"],
         ["Control B: Shuffled-Biophys (0 steps)", "0 steps", "5", "0.5071 [0.501, 0.518]", "0.5020 [0.493, 0.518]", "er=5.96, 4/5, d=1.33"],
         ["Regime 2: WSP Warm-Start", "std", "5", "0.4958 [0.489, 0.509]", "0.5169 [0.499, 0.543]", "er=4.09, 5/5, d=0.40"],
         ["Regime 3: Frozen WSP + Resid", "std", "5", "0.4975 [0.490, 0.513]", "0.4965 [0.487, 0.515]", "er=4.47, 5/5, d=0.00"],
         ["Control A: Random-Init Bilinear", "std", "5", "0.5064 [0.499, 0.519]", "0.5024 [0.493, 0.519]", "er=3.31, 1/5, d=1.21"],
         ["Control B: Shuffled-Biophysics", "std", "5", "0.5087 [0.502, 0.523]", "0.5083 [0.496, 0.526]", "er=4.47, 3/5, d=1.61"],
         ["Control C: Concat-MLP", "std", "5", "0.5017 [0.495, 0.515]", "0.4983 [0.489, 0.514]", "er=40.92 (unconstrained)"],
         ["Regime 2: WSP Warm-Start", "strict20", "5", "0.4945 [0.487, 0.510]", "0.5054 [0.489, 0.539]", "er=4.03, 5/5, d=0.44"],
         ["Regime 3: Frozen WSP + Resid", "strict20", "5", "0.4964 [0.490, 0.509]", "0.5054 [0.489, 0.531]", "er=4.47, 5/5, d=0.00"],
         ["Control C: Concat-MLP", "strict20", "5", "0.4950 [0.491, 0.503]", "0.5108 [0.499, 0.528]", "er=41.46 (unconstrained)"],
         ["Legacy Best Unseen: ERGO", "pretrained", "1", "0.6510 [0.626, 0.681]", "0.5299 [0.502, 0.563]", "— (81.7% pep readout)"],
         ["Legacy Best Seen: SCEPTR (Ctrl)", "pretrained", "1", "0.7388 [0.708, 0.772]", "0.5000 [0.500, 0.500]", "— (no epitope encoder)"],
     ],
     "std = vdjdb_std_deleaked (59,694 pairs, Levenshtein > 3 from IMMREP23 TCRs); strict20 = vdjdb_strict_all20_deleaked (38,784 pairs, zero overlap with all 20 IMMREP23 epitopes). Both training splits enforce peptide+HLA AUROC = 0.5000. No biophysics-compiled regime significantly outperforms any matched control or legacy ERGO (two-sided paired bootstrap p ≥ 0.074; Regime 3 std is significantly below ERGO at p = 0.026)."),

    # -------------------------------------------------------------------------
    # SECTION 3: DISCUSSION
    # -------------------------------------------------------------------------
    ("h1", "sec:discussion", "3. Discussion: Where Weight-Space Programming Works and Where It Does Not"),
    ("h2", "", "3.1 Reconciling WSP Successes in Games and Small LLMs with Biological Limits"),
    ("p",
     "Why did WSP produce dramatic gains in {citet:takehi2026wsp} (Kinetix 0% → 100%, MinAtar Breakout 517.4 vs. 25.3) and on `Qwen3.5-0.8B` in {citet:hu2026wsp} (+29.45 points on `MATH-500` from editing 1,023 parameters), yet yield zero unseen accuracy gains under surgical patching and a 0.521 ceiling under biophysics compilation? "
     "Our findings point to a clean **information-theoretic and structural boundary** separating two regimes:"),
    ("bullets", [
        "**When WSP succeeds (explicit low-dimensional rules or miscalibrated existing circuits):** "
        "In grid-world `Breakout` or 2D Kinetix rigid-body control, the exact forward kinematics are low-dimensional, deterministic, and completely known to the human or LLM programmer, allowing exact symbolic rules (ball-intercept geometry or a three-phase reverse-and-launch state machine) to be compiled directly into a handful of neurons. "
        "Likewise, in `Qwen3.5-0.8B`, pretrained internal representations already contain mathematical and instruction-following knowledge whose readout is miscalibrated or suppressed; localized weight edits unlock that latent capacity. "
        "Crucially, even in LLMs, once the base model is already near its representational frontier (`Qwen3.5-9B`), localized edits yield marginal or negative held-out changes and 6/16 trajectories revert {cite:hu2026wsp}.",

        "**When WSP fails (absent representations and high-dimensional structural biology):** "
        "In TCR–pMHC recognition, the binding free energy depends on complex-specific 3D conformations: variable CDR3 loop lengths and bulges, peptide register shifts inside polymorphic MHC grooves, induced-fit docking angles, and water-mediated hydrogen-bond networks {cite:garcia1996tcr}. "
        "Pretrained 1D sequence models trained on heavily skewed binary viral databases never learned these physical circuits in the first place; instead, they learned low-rank viral, MHC, and concatenation shortcuts (Section 2.1). "
        "Consequently, surgical weight editing (Section 2.2) cannot unmask a generalizer that is absent from the checkpoint. "
        "Equally, hand-compiling canonical 1D biophysical priors (Section 2.3) faithfully reproduces first-order chemical complementarity and matches 5/7 published models with zero data, but cannot hand-write the combinatorial, context-dependent 3D conformational folding rules required to distinguish unseen epitopes or single-amino-acid mutants.",
    ]),

    ("h2", "", "3.2 Practical Recommendations for Computational Biologists and ML Scientists"),
    ("p",
     "Based on our three-pillar evaluation, we offer three concrete guidelines for applying WSP in scientific machine learning:"),
    ("bullets", [
        "**Adopt strict-blind WSP for pre-publication model auditing and compression:** "
        "Standard accuracy tables and even first-layer norm ratios (`CMII`) routinely miss catastrophic internal defects. "
        "Composing cross-layer readout operators (`W_out @ W_fusion`), inspecting multi-fold ensemble spectra, and scanning for dead vocabulary rows or disconnected heads caught real, previously undocumented bugs in 5/7 published biological model checkpoints, including `NetTCR-2.2`'s bit-identical twin folds (delivering an immediate 2× inference speedup with zero accuracy loss), `EPACT`'s rank-10 two-tower lock and bypassed `clf` head, `ERGO`'s hidden TCR cancellation, `ERGO-II`'s 1.30% CDR3 readout, and `TITAN`'s 80.2% dead SMILES tokens. "
        "Pairing LLM weight reading with a zero-trust deterministic numerical verifier (`tol ≤ 10{sup:−3}`) eliminates hallucination risk entirely.",

        "**Do not rely on gradient-free weight patching to fix generalization gaps, and always enforce Frobenius-matched controls:** "
        "Without exact Frobenius-matched random and uniform L2 shrinkage controls, minor positive fluctuations on `TITAN` (+0.0038) and `PanPep` (+0.0054) could easily have been misreported as successful surgical debiasing. "
        "Any claim that a weight-space edit improves biological generalization should be evaluated on strictly epitope-disjoint locked splits against norm-matched random and shrinkage baselines.",

        "**Pivot TCR–pMHC modeling from 1D sequence shortcuts to per-complex 3D structural interfaces and quantitative supervision:** "
        "Breaking the ~0.52 unseen-epitope barrier requires changing *what information enters the model*, not rearranging 1D sequence weights. "
        "To facilitate this transition, our verified zero-shortcut engine `GlassBoxTCRpMHC` already exposes a drop-in structural override hook (`G_3d_override` accepting per-complex (B, 14, 9) Cβ–Cβ inverse-distance contact matrices from 3D complex structure predictors), allowing future GPU-enabled studies to test directly whether replacing fixed 1D canonical contact maps with per-complex 3D interface geometry, paired with quantitative mutational-scanning supervision {cite:malone2025fingerprinting}, breaks the 1D ceiling.",
    ]),

    ("h2", "", "3.3 Limitations"),
    ("p",
     "Four scope boundaries qualify our conclusions. "
     "First, our evaluation focused on 7 sequence-based pretrained TCR–pMHC checkpoints on `IMMREP23` (`Locked-14` includes 760 pairs across 5 unseen epitopes, limiting statistical power for very small effects < 0.015 pAUC{sub:0.1}); however, the universal directional flatness across all 7 models, matched controls, and 14 biophysics-compiled model variants argues strongly against an underpowered hidden breakthrough. "
     "Second, our weight-editing study restricted interventions to structured low-rank spectral and channel primitives (0.0002%–0.40% subspace DoF) rather than unconstrained full-network rewrites, deliberately testing whether localized surgical interventions suffice. "
     "Third, our weight-writing experiments operated on CPU-only 1D sequence features and canonical contact maps without predicted 3D atomic coordinates; evaluating the `G_3d_override` structural hook with AlphaFold3/Boltz-style predicted complexes remains a high-priority follow-up. "
     "Fourth, our blind auditing used structured SVD and tensor-slice summaries alongside raw tensor queries; scaling fully autonomous weight reading to multi-billion-parameter protein foundation models will require automated hierarchical summarization."),

    # -------------------------------------------------------------------------
    # SECTION 4: METHODS
    # -------------------------------------------------------------------------
    ("h1", "sec:methods", "4. Methods"),
    ("h2", "", "4.1 Benchmarks, Split Hygiene, and Statistical Evaluation"),
    ("p",
     "Pretrained checkpoint evaluations used the public `IMMREP23` benchmark (3,484 TCR–pMHC pairs across 20 epitopes with experimentally confirmed true negatives) {cite:nielsen2024immrep23}. "
     "To eliminate hyperparameter selection leakage, we partitioned the 20 epitopes into two strictly epitope-disjoint subsets recorded in a locked manifest (`configs/immrep23_split.json`): "
     "`Cal-6` (992 pairs: 4 seen epitopes [`RAKFKQLL`, `GLCTLVAML`, `IPSINVHHY`, `IVTDFSVIK`; 686 pairs] and 2 unseen epitopes [`TDLGQNLLY`, `SALPTNADLY`; 306 pairs]) used exclusively for edit selection, scalar calibration, and early stopping; and "
     "`Locked-14` (2,492 pairs: 9 seen epitopes [`GILGFVFTL`, `EPLPQGQLTAY`, `NLVPMVATV`, `YVLDHLIVV`, `RPHERNGFTVL`, `QIKVRVDMV`, `RPPIFIRRL`, `TPRVTGGGAM`, `YLQPRTFLL`; 1,732 pairs] and 5 unseen epitopes [`VSDGGPNLY`, `VTEHDTLLY`, `VLEETSVML`, `FTDALGIDEY`, `TSDACMMTMY`; 760 pairs]) scored once per final checkpoint. "
     "Following {citet:liao2026benchmark}, the primary metric is macro partial ROC-AUC up to 10% false positive rate (macro `pAUC{sub:0.1}`, averaged equally across epitopes; 0.500 = chance). "
     "All 95% confidence intervals and two-sided *p*-values were computed via 1,000 class-stratified paired bootstrap resamples (`seed = 20261202`). "
     "For training the biophysics-compiled and control models, we curated two leak-free `VDJdb` {cite:shugay2018vdjdb} splits: `vdjdb_std_deleaked` (59,694 pairs removing all paired CDR3α/β sequences within Levenshtein distance ≤ 3 of any `IMMREP23` TCR) and `vdjdb_strict_all20_deleaked` (38,784 pairs additionally excluding all 20 `IMMREP23` epitopes), both paired with within-epitope / matched-HLA hard negatives verified to yield peptide+HLA logistic regression training AUROC = 0.5000."),

    ("h2", "sec:methods_reading", "4.2 Strict-Blind Weight Auditing and Deterministic Verification"),
    ("p",
     "All 7 publicly released checkpoints (`ERGO`, `ERGO-II`, `NetTCR-2.2`, `EPACT`, `PanPep`, `TITAN`, `SCEPTR`; verified immutable via SHA-256 checksums) were exported to canonical safetensors archives alongside layer manifests. "
     "For Strict-Blind Pass 1, each checkpoint was scrubbed of all model identifiers, layer names, biological feature labels, and benchmark metadata, renaming tensors sequentially (`T0_weight`..`Tk_weight`) and input blocks (`slice_0`..`slice_k`). "
     "Seven isolated auditing sessions received the identical generic system and user prompts reproduced verbatim in {ref:box:prompt} (substituting only `<blind_model_id>` across `model_A` through `model_G`), instructing them to inspect tensor spectra (`erank = exp(−Σ p_i log p_i)` where `p_i = s_i{sup:2} / Σ s_j{sup:2}`), cross-layer compositions (`W_out @ W_in`), dead rows/columns (norm < 10{sup:−12} to handle float32 subnormals), and cross-slice alignments. "
     "In Pass 2, findings were de-anonymized and mapped to a ranked 21-target surgical patch queue (3 per model). "
     "A zero-AI deterministic Python verifier independently recomputed every reported scalar, index, and spectral statistic directly from raw safetensors files, enforcing absolute/relative agreement within tolerance ≤ 10{sup:−3} (0 errors across all 76 Pass 1 anomalies and 21 Pass 2 targets)."),

    ("prompt_box", "box:prompt",
     "Box 1. Verbatim Generic Prompt Given Identically to All Seven Isolated Blind Auditing Sessions",
     [
         ("System Prompt (Strict Isolation & Numerical Rules)", BLIND_SYSTEM_PROMPT),
         ("Pass 1 User Prompt (Identical Across model_A through model_G)", BLIND_PASS1_USER_PROMPT),
     ],
     "Placeholders <blind_model_id>, <workspace_root>, and <venv_python> represent the assigned blind identifier (model_A through model_G), local repository root, and read-only Python interpreter path, respectively. Zero model names, biological feature labels, or benchmark scores were provided."),

    ("h2", "", "4.3 Gradient-Free Surgical Patching and Frobenius-Matched Controls"),
    ("p",
     "Four localized linear-algebraic patch primitives were implemented without gradient updates: "
     "(i) `orthogonal_projection` (`W' = W − λ U_k U_k{sup:T} W` or right-projection on shortcut singular vectors *V*{sub:k}); "
     "(ii) `spectral_whitening` (tempering dominant singular values via `s_i{sup:p}` with *p* ∈ (0, 1) while preserving Frobenius scale); "
     "(iii) `channel_rebalance` (attenuating over-dominant slice columns or concatenation seams); and "
     "(iv) `component_prune_or_temp` (pruning dead filters or deduplicating twin ensemble folds). "
     "Hyperparameters were swept exclusively on `Cal-6` subject to a Seen degradation guardrail, and one locked patch per head was evaluated on `Locked-14`. "
     "For every locked edit `ΔW = W_edited − W_base`, we constructed two exact norm-matched controls on the exact same tensor: "
     "(1) **5-seed Random-Subspace Control**, drawing an isotropic random perturbation in a matched-rank subspace scaled so `||ΔW_rand||_F = ||ΔW||_F`; and "
     "(2) **Uniform L2 Shrinkage Control**, scaling `W_shrink = (1 − η) W_base` with `η = ||ΔW||_F / ||W_base||_F` so `||ΔW_shrink||_F = ||ΔW||_F`. "
     "Across all 8 heads, maximum Frobenius norm mismatch was strictly `< 5 × 10{sup:−8}`."),

    ("h2", "", "4.4 Zero-Shortcut Biophysics Compilation and Training Protocol"),
    ("p",
     "`GlassBoxTCRpMHC` maps IMGT-aligned CDR3α/β (14 canonical positions), germline CDR1/2α/β, 9-mer peptide positions (P1–P9), and MHC α1/α2 pseudo-sequence positions into 8 physicochemical descriptors (charge, hydrophobicity, aromaticity, volume, polarity, H-bond donor/acceptor, flexibility) plus 20-letter `BLOSUM62` embeddings, scoring interactions strictly via the bilinear form in Eq. (1) with zero additive bias or single-modality linear terms (unit-tested to `s_biophys(0, P, M) = 0.00 × 10{sup:0}`). "
     "Prior compilation (`θ_WSP`, 1,206 core parameters) satisfied all pre-registered physical sanity checks: 5/5 expected chemistry signs on *C*{sub:cdr3}, *C*{sub:mhc}, and anchor terms; 153.4× central-bulge-to-anchor emphasis; and effective ranks `erank(G_3) = 4.47`, `erank(G_12) = 14.06`, and `erank(C_3) = 5.39`. "
     "`Regime 1 (Cal-3)` tuned only the 3 global branch weights (α{sub:1}, α{sub:2}, α{sub:3}) on `Cal-6`. "
     "`Regime 2` fine-tuned all 1,206 parameters across 5 seeds with AdamW, cosine scheduling, and `Cal-6` early stopping; `Regime 3` froze `θ_WSP` and trained a 3,232-parameter rank-4 bilinear dipeptide residual (`GlassBoxResidual`). "
     "Matched controls used identical data, features, and 5-seed training budgets (`Control A`: random Gaussian initialization; `Control B`: Frobenius-matched shuffled biophysical entries; `Control C`: unconstrained Concatenation-MLP). "
     "Every training epoch logged `erank`, chemistry sign retention, and relative Frobenius drift `||θ − θ_WSP||_F / ||θ_WSP||_F`."),

    # -------------------------------------------------------------------------
    # DATA & CODE AVAILABILITY
    # -------------------------------------------------------------------------
    ("h1", "", "Data and Code Availability"),
    ("p",
     "All evaluation datasets (`IMMREP23`, `VDJdb`, `TetTCR-SeqHD`, and `Fingerprinting`) and the seven audited pretrained model checkpoints (`ERGO`, `ERGO-II`, `NetTCR-2.2`, `EPACT`, `PanPep`, `TITAN`, `SCEPTR`) are publicly available from their original publications. "
     "Complete anonymized audit logs, deterministic verifier reports, locked `Cal-6`/`Locked-14` split manifests, Frobenius-matched patching scripts, `GlassBoxTCRpMHC` source code (including the `G_3d_override` structural interface hook), and bootstrap result tables are archived in the accompanying study repository and will be made publicly available upon posting."),
]


# =============================================================================
# 3. INLINE MARKUP PARSERS (LaTeX & FODT)
# =============================================================================

TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*"
    r"|\*[^*]+\*"
    r"|`[^`]+`"
    r"|\{cite:[^}]+\}"
    r"|\{citet:[^}]+\}"
    r"|\{ref:[^}]+\}"
    r"|\{sub:[^}]+\}"
    r"|\{sup:[^}]+\})"
)


def latex_escape_plain(s: str) -> str:
    """Escape plain text for standard pdflatex (UTF-8 inputenc) cleanly."""
    # Replace special LaTeX chars first
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for a, b in repl:
        s = s.replace(a, b)
    # Clean Unicode scientific typography -> LaTeX math/text
    uni = [
        ("–", "--"),
        ("—", "---"),
        ("−", r"$-$"),
        ("×", r"$\times$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("→", r"$\rightarrow$"),
        ("Δ", r"$\Delta$"),
        ("λ", r"$\lambda$"),
        ("ρ", r"$\rho$"),
        ("α", r"$\alpha$"),
        ("β", r"$\beta$"),
        ("η", r"$\eta$"),
        ("θ", r"$\theta$"),
        ("Σ", r"$\Sigma$"),
        ("φ", r"$\phi$"),
        ("∈", r"$\in$"),
        ("Å", r"\AA{}"),
        ("₀", r"$_0$"),
        ("₁", r"$_1$"),
        ("₂", r"$_2$"),
        ("₃", r"$_3$"),
        ("₀.₁", r"$_{0.1}$"),
        ("★", r"$\star$"),
        ("‘", "`"),
        ("’", "'"),
        ("“", "``"),
        ("”", "''"),
    ]
    for a, b in uni:
        s = s.replace(a, b)
    return s


SUBSUP_RE = re.compile(r"(\{sub:[^}]+\}|\{sup:[^}]+\})")


def to_latex_code(inner: str) -> str:
    out = []
    for seg in SUBSUP_RE.split(inner):
        if not seg:
            continue
        if seg.startswith("{sub:") and seg.endswith("}"):
            out.append(r"\textsubscript{" + latex_escape_plain(seg[5:-1]) + "}")
        elif seg.startswith("{sup:") and seg.endswith("}"):
            out.append(r"\textsuperscript{" + latex_escape_plain(seg[5:-1]) + "}")
        else:
            out.append(latex_escape_plain(seg))
    return "".join(out)


def to_fodt_code(inner: str) -> str:
    out = []
    for seg in SUBSUP_RE.split(inner):
        if not seg:
            continue
        if seg.startswith("{sub:") and seg.endswith("}"):
            out.append(f'<text:span text:style-name="Sub">{xml_escape(seg[5:-1])}</text:span>')
        elif seg.startswith("{sup:") and seg.endswith("}"):
            out.append(f'<text:span text:style-name="Sup">{xml_escape(seg[5:-1])}</text:span>')
        else:
            out.append(xml_escape(seg))
    return "".join(out)


def to_latex(text: str) -> str:
    parts = TOKEN_RE.split(text)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            out.append(r"\textbf{" + to_latex(p[2:-2]) + "}")
        elif p.startswith("*") and p.endswith("*"):
            out.append(r"\textit{" + to_latex(p[1:-1]) + "}")
        elif p.startswith("`") and p.endswith("`"):
            out.append(r"\texttt{" + to_latex_code(p[1:-1]) + "}")
        elif p.startswith("{cite:") and p.endswith("}"):
            keys = p[6:-1]
            out.append(r"\citep{" + keys + "}")
        elif p.startswith("{citet:") and p.endswith("}"):
            keys = p[7:-1]
            out.append(r"\citet{" + keys + "}")
        elif p.startswith("{ref:") and p.endswith("}"):
            lbl = p[5:-1]
            kind, _ = LABELS[lbl]
            out.append(f"{kind}~\\ref{{{lbl}}}")
        elif p.startswith("{sub:") and p.endswith("}"):
            inner = latex_escape_plain(p[5:-1])
            out.append(r"\textsubscript{" + inner + "}")
        elif p.startswith("{sup:") and p.endswith("}"):
            inner = latex_escape_plain(p[5:-1])
            out.append(r"\textsuperscript{" + inner + "}")
        else:
            out.append(latex_escape_plain(p))
    return "".join(out)


def to_fodt_spans(text: str, style_prefix: str = "") -> str:
    """Convert inline markup to OpenDocument XML spans."""
    parts = TOKEN_RE.split(text)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            out.append(f'<text:span text:style-name="{style_prefix}Bold">{to_fodt_spans(p[2:-2], style_prefix)}</text:span>')
        elif p.startswith("*") and p.endswith("*"):
            out.append(f'<text:span text:style-name="{style_prefix}Italic">{to_fodt_spans(p[1:-1], style_prefix)}</text:span>')
        elif p.startswith("`") and p.endswith("`"):
            out.append(f'<text:span text:style-name="{style_prefix}Code">{to_fodt_code(p[1:-1])}</text:span>')
        elif p.startswith("{cite:") and p.endswith("}"):
            keys = [k.strip() for k in p[6:-1].split(",")]
            cites = "; ".join(REF_MAP[k]["short"] for k in keys)
            out.append(xml_escape(f"({cites})"))
        elif p.startswith("{citet:") and p.endswith("}"):
            keys = [k.strip() for k in p[7:-1].split(",")]
            cites = ", ".join(REF_MAP[k]["short_text"] for k in keys)
            out.append(xml_escape(cites))
        elif p.startswith("{ref:") and p.endswith("}"):
            lbl = p[5:-1]
            kind, num = LABELS[lbl]
            out.append(xml_escape(f"{kind} {num}"))
        elif p.startswith("{sub:") and p.endswith("}"):
            out.append(f'<text:span text:style-name="Sub">{xml_escape(p[5:-1])}</text:span>')
        elif p.startswith("{sup:") and p.endswith("}"):
            out.append(f'<text:span text:style-name="Sup">{xml_escape(p[5:-1])}</text:span>')
        else:
            out.append(xml_escape(p))
    return "".join(out)


# =============================================================================
# 4. GENERATE BIBTEX & LATEX
# =============================================================================

def bib_latex_title(s: str) -> str:
    return (
        s.replace("–", "--")
         .replace("—", "---")
         .replace("α", r"$\alpha$")
         .replace("β", r"$\beta$")
         .replace("Å", r"\AA{}")
    )


def write_bibtex():
    lines = []
    for r in REFERENCES:
        lines.append(f"@{r['type']}{{{r['key']},")
        lines.append(f"  author = {{{r['authors_bib']}}},")
        lines.append(f"  title = {{{{{bib_latex_title(r['title'])}}}}},")
        lines.append(f"  year = {{{r['year']}}},")
        for fk, fv in r["bib_fields"].items():
            lines.append(f"  {fk} = {{{fv}}},")
        lines.append("}\n")
    path = os.path.join(PREPRINT_DIR, "references.bib")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path} ({len(REFERENCES)} entries)")


def write_latex():
    lines = [
        r"\documentclass[10pt,letterpaper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[margin=0.88in]{geometry}",
        r"\usepackage{mathptmx}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{tabularx}",
        r"\usepackage{xcolor}",
        r"\usepackage{caption}",
        r"\usepackage[round,authoryear]{natbib}",
        r"\usepackage[colorlinks=true,citecolor=blue!55!black,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}",
        r"\usepackage{fancyhdr}",
        r"\usepackage{microtype}",
        "",
        r"\captionsetup{font=small,labelfont=bf,skip=6pt}",
        r"\pagestyle{fancy}",
        r"\fancyhf{}",
        r"\fancyhead[L]{\footnotesize\color{gray} " + latex_escape_plain(META["running_title"]) + r"}",
        r"\fancyfoot[C]{\footnotesize\thepage}",
        r"\renewcommand{\headrulewidth}{0.4pt}",
        r"\setlength{\parskip}{4pt}",
        r"\setlength{\parindent}{0pt}",
        r"\newcounter{promptbox}",
        "",
        r"\begin{document}",
        r"\thispagestyle{plain}",
        r"{\Large\sffamily\bfseries\noindent " + latex_escape_plain(META["title"]) + r"\par}",
        r"\vspace{8pt}",
        r"\noindent{\normalsize\sffamily " + latex_escape_plain(META["authors"]) + r"}\\[2pt]",
        r"\noindent{\small\itshape " + latex_escape_plain(META["affiliations"]) + r"}\\[2pt]",
        r"\noindent{\small Correspondence: \texttt{" + latex_escape_plain(META["correspondence"]) + r"} | " + latex_escape_plain(META["date"]) + r"}",
        r"\vspace{8pt}",
        r"\noindent\rule{\textwidth}{0.6pt}",
        r"\vspace{4pt}",
        "",
        r"\begin{abstract}",
        r"\noindent " + to_latex(META["abstract"]),
        r"\vspace{4pt}\par\noindent\textbf{Keywords:} " + latex_escape_plain(META["keywords"]),
        r"\end{abstract}",
        r"\vspace{4pt}",
        "",
    ]

    for blk in BLOCKS:
        kind = blk[0]
        if kind == "h1":
            _, lbl, title = blk
            # Strip leading section number for LaTeX \section{}
            clean_title = re.sub(r"^\d+\.\s*", "", title)
            if title.startswith("Data and Code"):
                lines.append(r"\section*{" + latex_escape_plain(title) + "}")
            else:
                lines.append(r"\section{" + latex_escape_plain(clean_title) + "}")
            if lbl:
                lines.append(r"\label{" + lbl + "}")
            lines.append("")
        elif kind == "h2":
            _, lbl, title = blk
            clean_title = re.sub(r"^\d+\.\d+\s*", "", title)
            lines.append(r"\subsection{" + latex_escape_plain(clean_title) + "}")
            if lbl:
                lines.append(r"\label{" + lbl + "}")
            lines.append("")
        elif kind == "p":
            _, text = blk
            lines.append(to_latex(text))
            lines.append("")
        elif kind == "eq":
            _, lmath, _, _ = blk
            lines.append(r"\begin{equation}")
            lines.append("  " + lmath)
            lines.append(r"\end{equation}")
            lines.append("")
        elif kind == "bullets":
            _, items = blk
            lines.append(r"\begin{itemize}")
            for it in items:
                lines.append(r"  \item " + to_latex(it))
            lines.append(r"\end{itemize}")
            lines.append("")
        elif kind == "fig":
            _, lbl, fname, width_in, cap = blk
            frac = min(0.98, width_in / 6.80)
            lines.append(r"\begin{figure}[htbp]")
            lines.append(r"  \centering")
            lines.append(f"  \\includegraphics[width={frac:.2f}\\textwidth]{{figures/{fname}}}")
            lines.append(r"  \caption{" + to_latex(cap) + "}")
            lines.append(r"  \label{" + lbl + "}")
            lines.append(r"\end{figure}")
            lines.append("")
        elif kind == "table":
            _, lbl, title, col_widths, headers, rows, footnote = blk
            ncols = len(headers)
            # Build proportional p{} spec scaled to 0.96\textwidth
            total_w = sum(col_widths)
            col_spec = " ".join(
                r">{\raggedright\arraybackslash}p{" + f"{0.92 * w / total_w:.3f}" + r"\textwidth}"
                for w in col_widths
            )
            lines.append(r"\begin{table}[htbp]")
            lines.append(r"  \centering")
            lines.append(r"  \scriptsize")
            lines.append(r"  \caption{" + to_latex(title) + "}")
            lines.append(r"  \label{" + lbl + "}")
            lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
            lines.append(r"    \toprule")
            hdr_line = " & ".join(r"\textbf{" + to_latex(h) + "}" for h in headers) + r" \\"
            lines.append("    " + hdr_line)
            lines.append(r"    \midrule")
            for row in rows:
                row_line = " & ".join(to_latex(c) for c in row) + r" \\"
                lines.append("    " + row_line)
            lines.append(r"    \bottomrule")
            lines.append(r"  \end{tabular}")
            if footnote:
                lines.append(r"  \vspace{3pt}\par\noindent\begin{minipage}{0.98\textwidth}\scriptsize\textit{Note:} " + to_latex(footnote) + r"\end{minipage}")
            lines.append(r"\end{table}")
            lines.append("")
        elif kind == "prompt_box":
            _, lbl, title, sections, note = blk
            lines.append(r"\refstepcounter{promptbox}")
            if lbl:
                lines.append(r"\label{" + lbl + "}")
            lines.append(r"\vspace{4pt}")
            lines.append(r"\noindent\fbox{\begin{minipage}{0.965\textwidth}")
            lines.append(r"  \vspace{2pt}")
            lines.append(r"  {\small\sffamily\bfseries " + latex_escape_plain(title) + r"}\par\vspace{4pt}")
            for s_idx, (subhdr, body_txt) in enumerate(sections):
                if s_idx > 0:
                    lines.append(r"  \vspace{4pt}\hrule\vspace{4pt}")
                lines.append(r"  {\footnotesize\sffamily\bfseries " + latex_escape_plain(subhdr) + r"}\par\vspace{2pt}")
                lines.append(r"  \begin{scriptsize}\begin{verbatim}")
                lines.append(body_txt)
                lines.append(r"  \end{verbatim}\end{scriptsize}")
            if note:
                lines.append(r"  \vspace{2pt}{\scriptsize\textit{Note:} " + latex_escape_plain(note) + r"}\par")
            lines.append(r"  \vspace{2pt}")
            lines.append(r"\end{minipage}}")
            lines.append(r"\vspace{6pt}")
            lines.append("")

    lines.extend([
        r"\bibliographystyle{plainnat}",
        r"\bibliography{references}",
        r"\end{document}",
    ])

    path = os.path.join(PREPRINT_DIR, "main.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")


# =============================================================================
# 5. GENERATE FLAT OPENDOCUMENT TEXT (.fodt) FOR LIBREOFFICE -> PDF
# =============================================================================

def build_fodt():
    """Create a publication-grade Flat OpenDocument Text (.fodt) with embedded PNGs."""
    # Pre-collect automatic table styles needed
    table_styles_xml = []
    body_xml = []
    fig_counter = 0
    tab_counter = 0

    # --- Title Block ---
    body_xml.append(f'<text:p text:style-name="DocTitle">{xml_escape(META["title"])}</text:p>')
    body_xml.append(f'<text:p text:style-name="Authors">{xml_escape(META["authors"])}</text:p>')
    body_xml.append(f'<text:p text:style-name="Affiliations">{xml_escape(META["affiliations"])}</text:p>')
    body_xml.append(
        f'<text:p text:style-name="Corresp">Correspondence: '
        f'<text:span text:style-name="Code">{xml_escape(META["correspondence"])}</text:span>'
        f' | {xml_escape(META["date"])}</text:p>'
    )
    body_xml.append('<text:p text:style-name="RuleLine"/>')

    # --- Abstract Box (single-cell shaded table for clean subtle framing) ---
    table_styles_xml.append(
        '<style:style style:name="AbsTable" style:family="table">'
        '<style:table-properties style:width="6.80in" table:align="center" fo:margin-top="0.06in" fo:margin-bottom="0.12in"/>'
        '</style:style>'
        '<style:style style:name="AbsTable.A" style:family="table-column">'
        '<style:table-column-properties style:column-width="6.80in"/>'
        '</style:style>'
        '<style:style style:name="AbsTable.Cell" style:family="table-cell">'
        '<style:table-cell-properties fo:background-color="#F8FAFC" '
        'fo:border-left="2.2pt solid #0F2942" fo:border-top="0.4pt solid #CBD5E1" '
        'fo:border-right="0.4pt solid #CBD5E1" fo:border-bottom="0.4pt solid #CBD5E1" '
        'fo:padding-left="0.14in" fo:padding-right="0.14in" fo:padding-top="0.10in" fo:padding-bottom="0.10in"/>'
        '</style:style>'
    )
    body_xml.append(
        '<table:table table:name="AbstractBox" table:style-name="AbsTable">'
        '<table:table-column table:style-name="AbsTable.A"/>'
        '<table:table-row><table:table-cell table:style-name="AbsTable.Cell" office:value-type="string">'
        '<text:p text:style-name="AbstractHead">Abstract</text:p>'
        f'<text:p text:style-name="AbstractBody">{to_fodt_spans(META["abstract"])}</text:p>'
        f'<text:p text:style-name="KeywordsLine"><text:span text:style-name="Bold">Keywords: </text:span>{xml_escape(META["keywords"])}</text:p>'
        '</table:table-cell></table:table-row></table:table>'
    )

    # --- Main Content Blocks ---
    for blk in BLOCKS:
        kind = blk[0]
        if kind == "h1":
            _, _, title = blk
            body_xml.append(f'<text:p text:style-name="H1">{xml_escape(title)}</text:p>')
        elif kind == "h2":
            _, _, title = blk
            body_xml.append(f'<text:p text:style-name="H2">{xml_escape(title)}</text:p>')
        elif kind == "p":
            _, text = blk
            body_xml.append(f'<text:p text:style-name="Body">{to_fodt_spans(text)}</text:p>')
        elif kind == "eq":
            _, _, umath, eq_num = blk
            # 2-column borderless table for centered equation + right-aligned (1)
            body_xml.append(
                '<table:table table:name="EqTable" table:style-name="EqTableStyle">'
                '<table:table-column table:style-name="EqColMain"/>'
                '<table:table-column table:style-name="EqColNum"/>'
                '<table:table-row>'
                f'<table:table-cell table:style-name="EqCellMain" office:value-type="string">'
                f'<text:p text:style-name="EqText">{to_fodt_spans(umath)}</text:p></table:table-cell>'
                f'<table:table-cell table:style-name="EqCellNum" office:value-type="string">'
                f'<text:p text:style-name="EqNum">({xml_escape(eq_num)})</text:p></table:table-cell>'
                '</table:table-row></table:table>'
            )
        elif kind == "bullets":
            _, items = blk
            for it in items:
                body_xml.append(
                    f'<text:p text:style-name="BulletPara">'
                    f'<text:span text:style-name="BulletDot">•  </text:span>'
                    f'{to_fodt_spans(it)}</text:p>'
                )
        elif kind == "fig":
            _, lbl, fname, width_in, cap = blk
            fig_counter += 1
            fpath = os.path.join(FIG_DIR, fname)
            im = Image.open(fpath)
            w_px, h_px = im.size
            aspect = h_px / w_px
            # Cap height for tall square figures (like Fig 2) so figure + caption fit cleanly on 1 page
            draw_w = min(width_in, 6.80)
            draw_h = draw_w * aspect
            max_h = 6.75 if fig_counter == 2 else 4.95
            if draw_h > max_h:
                draw_h = max_h
                draw_w = draw_h / aspect
            with open(fpath, "rb") as fimg:
                b64 = base64.b64encode(fimg.read()).decode("ascii")
            body_xml.append(
                f'<text:p text:style-name="FigImagePara">'
                f'<draw:frame draw:style-name="FigFrame" draw:name="Figure{fig_counter}" '
                f'text:anchor-type="as-char" svg:width="{draw_w:.3f}in" svg:height="{draw_h:.3f}in" draw:z-index="0">'
                f'<draw:image><office:binary-data>{b64}</office:binary-data></draw:image>'
                f'</draw:frame></text:p>'
            )
            body_xml.append(
                f'<text:p text:style-name="FigCaption">'
                f'<text:span text:style-name="CapBold">Figure {fig_counter}. </text:span>'
                f'{to_fodt_spans(cap, "Cap")}</text:p>'
            )
        elif kind == "table":
            _, lbl, title, col_widths, headers, rows, footnote = blk
            tab_counter += 1
            tname = f"DataTab{tab_counter}"
            total_w = sum(col_widths)
            scaled = [6.80 * w / total_w for w in col_widths]

            table_styles_xml.append(
                f'<style:style style:name="{tname}" style:family="table">'
                f'<style:table-properties style:width="6.80in" table:align="center" '
                f'fo:margin-top="0.03in" fo:margin-bottom="0.04in" '
                f'style:may-break-between-rows="false" fo:keep-with-next="always"/>'
                f'</style:style>'
            )
            for ci, cw in enumerate(scaled):
                table_styles_xml.append(
                    f'<style:style style:name="{tname}.C{ci}" style:family="table-column">'
                    f'<style:table-column-properties style:column-width="{cw:.3f}in"/>'
                    f'</style:style>'
                )

            body_xml.append(
                f'<text:p text:style-name="TabTitle">'
                f'<text:span text:style-name="CapBold">Table {tab_counter}. </text:span>'
                f'{to_fodt_spans(title, "Cap")}</text:p>'
            )
            t_xml = [f'<table:table table:name="{tname}" table:style-name="{tname}">']
            for ci in range(len(scaled)):
                t_xml.append(f'<table:table-column table:style-name="{tname}.C{ci}"/>')
            # Header row
            t_xml.append('<table:table-header-rows><table:table-row table:style-name="TabRowKeep">')
            for h in headers:
                t_xml.append(
                    '<table:table-cell table:style-name="TabHdrCell" office:value-type="string">'
                    f'<text:p text:style-name="TabHdrText">{to_fodt_spans(h, "Tab")}</text:p></table:table-cell>'
                )
            t_xml.append('</table:table-row></table:table-header-rows>')
            # Body rows
            for ri, row in enumerate(rows):
                is_last = (ri == len(rows) - 1)
                if is_last:
                    cstyle = "TabLastCellEven" if ri % 2 == 1 else "TabLastCell"
                else:
                    cstyle = "TabCellEven" if ri % 2 == 1 else "TabCell"
                t_xml.append('<table:table-row table:style-name="TabRowKeep">')
                for ci, cell in enumerate(row):
                    pstyle = "TabBodyBold" if ci == 0 else "TabBodyText"
                    t_xml.append(
                        f'<table:table-cell table:style-name="{cstyle}" office:value-type="string">'
                        f'<text:p text:style-name="{pstyle}">{to_fodt_spans(cell, "Tab")}</text:p></table:table-cell>'
                    )
                t_xml.append('</table:table-row>')
            t_xml.append('</table:table>')
            body_xml.append("".join(t_xml))
            if footnote:
                body_xml.append(
                    f'<text:p text:style-name="TabFootnote">'
                    f'<text:span text:style-name="CapItalic">Note: </text:span>'
                    f'{to_fodt_spans(footnote, "Cap")}</text:p>'
                )
        elif kind == "prompt_box":
            _, lbl, title, sections, note = blk
            bname = "PromptBox1"
            table_styles_xml.append(
                f'<style:style style:name="{bname}" style:family="table">'
                f'<style:table-properties style:width="6.80in" table:align="center" fo:margin-top="0.08in" fo:margin-bottom="0.10in"/>'
                f'</style:style>'
                f'<style:style style:name="{bname}.A" style:family="table-column">'
                f'<style:table-column-properties style:column-width="6.80in"/>'
                f'</style:style>'
                f'<style:style style:name="{bname}.HdrCell" style:family="table-cell">'
                f'<style:table-cell-properties fo:background-color="#F1F5F9" '
                f'fo:border-left="2.2pt solid #0F2942" fo:border-top="0.8pt solid #0F2942" '
                f'fo:border-right="0.4pt solid #CBD5E1" fo:border-bottom="0.5pt solid #94A3B8" '
                f'fo:padding-left="0.12in" fo:padding-right="0.12in" fo:padding-top="0.06in" fo:padding-bottom="0.06in"/>'
                f'</style:style>'
                f'<style:style style:name="{bname}.BodyCell" style:family="table-cell">'
                f'<style:table-cell-properties fo:background-color="#F8FAFC" '
                f'fo:border-left="2.2pt solid #0F2942" fo:border-top="none" '
                f'fo:border-right="0.4pt solid #CBD5E1" fo:border-bottom="0.5pt solid #CBD5E1" '
                f'fo:padding-left="0.12in" fo:padding-right="0.12in" fo:padding-top="0.07in" fo:padding-bottom="0.07in"/>'
                f'</style:style>'
                f'<style:style style:name="{bname}.FootCell" style:family="table-cell">'
                f'<style:table-cell-properties fo:background-color="#F8FAFC" '
                f'fo:border-left="2.2pt solid #0F2942" fo:border-top="none" '
                f'fo:border-right="0.4pt solid #CBD5E1" fo:border-bottom="0.8pt solid #0F2942" '
                f'fo:padding-left="0.12in" fo:padding-right="0.12in" fo:padding-top="0.05in" fo:padding-bottom="0.06in"/>'
                f'</style:style>'
            )

            def render_mono_lines(raw_text: str) -> str:
                out_lines = []
                for ln in raw_text.splitlines():
                    if ln == "":
                        out_lines.append('<text:p text:style-name="PromptBlank"/>')
                        continue
                    lead = len(ln) - len(ln.lstrip(" "))
                    prefix = f'<text:s text:c="{lead}"/>' if lead > 0 else ""
                    # Preserve internal double spaces too
                    rest = xml_escape(ln.lstrip(" ")).replace("  ", '<text:s text:c="2"/>')
                    out_lines.append(f'<text:p text:style-name="PromptMono">{prefix}{rest}</text:p>')
                return "".join(out_lines)

            b_xml = [
                f'<table:table table:name="{bname}" table:style-name="{bname}">',
                f'<table:table-column table:style-name="{bname}.A"/>',
                '<table:table-row table:style-name="TabRowKeep">',
                f'<table:table-cell table:style-name="{bname}.HdrCell" office:value-type="string">',
                f'<text:p text:style-name="BoxTitle">{xml_escape(title)}</text:p>',
                '</table:table-cell></table:table-row>',
            ]
            for subhdr, body_txt in sections:
                b_xml.append('<table:table-row table:style-name="TabRowKeep">')
                b_xml.append(f'<table:table-cell table:style-name="{bname}.BodyCell" office:value-type="string">')
                b_xml.append(f'<text:p text:style-name="BoxSubHead">{xml_escape(subhdr)}</text:p>')
                b_xml.append(render_mono_lines(body_txt))
                b_xml.append('</table:table-cell></table:table-row>')
            if note:
                b_xml.append('<table:table-row table:style-name="TabRowKeep">')
                b_xml.append(f'<table:table-cell table:style-name="{bname}.FootCell" office:value-type="string">')
                b_xml.append(
                    f'<text:p text:style-name="BoxNote">'
                    f'<text:span text:style-name="CapItalic">Note: </text:span>'
                    f'{xml_escape(note)}</text:p>'
                )
                b_xml.append('</table:table-cell></table:table-row>')
            b_xml.append('</table:table>')
            body_xml.append("".join(b_xml))

    # --- References Section (alphabetical by first author, matching plainnat) ---
    body_xml.append('<text:p text:style-name="H1">References</text:p>')
    sorted_refs = sorted(REFERENCES, key=lambda r: (r["authors_fmt"].lower(), r["year"]))
    for idx, r in enumerate(sorted_refs, start=1):
        extra = f" {r['extra']}" if r["extra"] else ""
        ref_line = (
            f'<text:p text:style-name="RefEntry">'
            f'{xml_escape(r["authors_fmt"])} ({xml_escape(r["year"])}). '
            f'{xml_escape(r["title"])}. '
            f'<text:span text:style-name="Italic">{xml_escape(r["venue"])}</text:span>.'
            f'{xml_escape(extra)}</text:p>'
        )
        body_xml.append(ref_line)

    # --- Assemble Full FODT Document ---
    fodt = f'''<?xml version="1.0" encoding="UTF-8"?>
<office:document
  xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
  xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
  xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
  office:version="1.2"
  office:mimetype="application/vnd.oasis.opendocument.text">

  <office:font-face-decls>
    <style:font-face style:name="Liberation Serif" svg:font-family="&apos;Liberation Serif&apos;" style:font-family-generic="roman" style:font-pitch="variable"/>
    <style:font-face style:name="Liberation Sans" svg:font-family="&apos;Liberation Sans&apos;" style:font-family-generic="swiss" style:font-pitch="variable"/>
    <style:font-face style:name="Liberation Mono" svg:font-family="&apos;Liberation Mono&apos;" style:font-family-generic="modern" style:font-pitch="fixed"/>
  </office:font-face-decls>

  <office:styles>
    <!-- Base Character Spans -->
    <style:style style:name="Bold" style:family="text">
      <style:text-properties fo:font-weight="bold"/>
    </style:style>
    <style:style style:name="Italic" style:family="text">
      <style:text-properties fo:font-style="italic"/>
    </style:style>
    <style:style style:name="Code" style:family="text">
      <style:text-properties style:font-name="Liberation Mono" fo:font-size="8.4pt" fo:color="#1E293B"/>
    </style:style>
    <style:style style:name="Sub" style:family="text">
      <style:text-properties style:text-position="sub 68%"/>
    </style:style>
    <style:style style:name="Sup" style:family="text">
      <style:text-properties style:text-position="super 68%"/>
    </style:style>
    <style:style style:name="BulletDot" style:family="text">
      <style:text-properties fo:font-weight="bold" fo:color="#0F2942"/>
    </style:style>

    <!-- Caption / Table inline span variants -->
    <style:style style:name="CapBold" style:family="text">
      <style:text-properties style:font-name="Liberation Sans" fo:font-weight="bold" fo:color="#0F172A"/>
    </style:style>
    <style:style style:name="CapItalic" style:family="text">
      <style:text-properties style:font-name="Liberation Sans" fo:font-style="italic"/>
    </style:style>
    <style:style style:name="CapCode" style:family="text">
      <style:text-properties style:font-name="Liberation Mono" fo:font-size="7.6pt" fo:color="#1E293B"/>
    </style:style>
    <style:style style:name="TabBold" style:family="text">
      <style:text-properties style:font-name="Liberation Sans" fo:font-weight="bold"/>
    </style:style>
    <style:style style:name="TabItalic" style:family="text">
      <style:text-properties style:font-name="Liberation Sans" fo:font-style="italic"/>
    </style:style>
    <style:style style:name="TabCode" style:family="text">
      <style:text-properties style:font-name="Liberation Mono" fo:font-size="7.0pt"/>
    </style:style>

    <!-- Paragraph Styles -->
    <style:style style:name="PreprintTag" style:family="paragraph" style:master-page-name="First_20_Page">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.05in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.8pt" fo:font-weight="bold" fo:color="#475569" fo:letter-spacing="0.06em"/>
    </style:style>
    <style:style style:name="DocTitle" style:family="paragraph" style:master-page-name="First_20_Page">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.09in" fo:line-height="118%" fo:keep-with-next="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="14.8pt" fo:font-weight="bold" fo:color="#0F172A"/>
    </style:style>
    <style:style style:name="Authors" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.03in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="9.8pt" fo:font-weight="bold" fo:color="#1E293B"/>
    </style:style>
    <style:style style:name="Affiliations" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.03in"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="8.8pt" fo:font-style="italic" fo:color="#475569"/>
    </style:style>
    <style:style style:name="Corresp" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.07in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="8.3pt" fo:color="#475569"/>
    </style:style>
    <style:style style:name="RuleLine" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.06in" fo:border-bottom="0.8pt solid #94A3B8"/>
      <style:text-properties fo:font-size="2pt"/>
    </style:style>

    <style:style style:name="AbstractHead" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.04in" fo:keep-with-next="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="9.6pt" fo:font-weight="bold" fo:color="#0F2942"/>
    </style:style>
    <style:style style:name="AbstractBody" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.06in" fo:line-height="120%" fo:text-align="justify"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="9.0pt" fo:color="#1E293B"/>
    </style:style>
    <style:style style:name="KeywordsLine" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:line-height="115%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="8.0pt" fo:color="#334155"/>
    </style:style>

    <style:style style:name="H1" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0.16in" fo:margin-bottom="0.06in" fo:keep-with-next="always" fo:border-bottom="0.6pt solid #CBD5E1" fo:padding-bottom="0.025in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="11.8pt" fo:font-weight="bold" fo:color="#0F2942"/>
    </style:style>
    <style:style style:name="H2" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0.12in" fo:margin-bottom="0.05in" fo:keep-with-next="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="10.2pt" fo:font-weight="bold" fo:color="#1E3A5F"/>
    </style:style>
    <style:style style:name="Body" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.065in" fo:line-height="122%" fo:text-align="justify" fo:orphans="2" fo:widows="2"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="9.6pt" fo:color="#111827"/>
    </style:style>
    <style:style style:name="BulletPara" style:family="paragraph">
      <style:paragraph-properties fo:margin-left="0.18in" fo:text-indent="-0.12in" fo:margin-top="0in" fo:margin-bottom="0.06in" fo:line-height="120%" fo:text-align="justify" fo:orphans="2" fo:widows="2"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="9.4pt" fo:color="#111827"/>
    </style:style>

    <style:style style:name="EqText" style:family="paragraph">
      <style:paragraph-properties fo:text-align="center" fo:margin-top="0.03in" fo:margin-bottom="0.03in"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="9.2pt" fo:font-style="italic" fo:color="#0F172A"/>
    </style:style>
    <style:style style:name="EqNum" style:family="paragraph">
      <style:paragraph-properties fo:text-align="right" fo:margin-top="0.03in" fo:margin-bottom="0.03in"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="9.2pt" fo:color="#334155"/>
    </style:style>

    <style:style style:name="FigImagePara" style:family="paragraph">
      <style:paragraph-properties fo:text-align="center" fo:margin-top="0.10in" fo:margin-bottom="0.04in" fo:keep-with-next="always"/>
      <style:text-properties fo:font-size="8pt"/>
    </style:style>
    <style:style style:name="FigCaption" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.11in" fo:margin-left="0.06in" fo:margin-right="0.06in" fo:line-height="116%" fo:text-align="justify" fo:keep-together="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="8.0pt" fo:color="#334155"/>
    </style:style>
    <style:style style:name="FigFrame" style:family="graphic">
      <style:graphic-properties fo:border="none" style:run-through="foreground"/>
    </style:style>

    <style:style style:name="TabTitle" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0.10in" fo:margin-bottom="0.04in" fo:keep-with-next="always" fo:line-height="116%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="8.4pt" fo:color="#0F172A"/>
    </style:style>
    <style:style style:name="TabHdrText" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:line-height="110%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.5pt" fo:font-weight="bold" fo:color="#0F2942"/>
    </style:style>
    <style:style style:name="TabBodyText" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:line-height="112%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.3pt" fo:color="#1F2937"/>
    </style:style>
    <style:style style:name="TabBodyBold" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:line-height="112%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.3pt" fo:font-weight="bold" fo:color="#111827"/>
    </style:style>
    <style:style style:name="TabFootnote" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0.02in" fo:margin-bottom="0.10in" fo:line-height="113%" fo:text-align="justify" fo:keep-together="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.2pt" fo:color="#475569"/>
    </style:style>

    <style:style style:name="RefEntry" style:family="paragraph">
      <style:paragraph-properties fo:margin-left="0.22in" fo:text-indent="-0.22in" fo:margin-top="0in" fo:margin-bottom="0.045in" fo:line-height="116%" fo:text-align="justify"/>
      <style:text-properties style:font-name="Liberation Serif" fo:font-size="8.4pt" fo:color="#1F2937"/>
    </style:style>

    <style:style style:name="BoxTitle" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:keep-with-next="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="8.6pt" fo:font-weight="bold" fo:color="#0F2942"/>
    </style:style>
    <style:style style:name="BoxSubHead" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.04in" fo:keep-with-next="always"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.8pt" fo:font-weight="bold" fo:color="#1E3A5F"/>
    </style:style>
    <style:style style:name="PromptMono" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.012in" fo:line-height="110%"/>
      <style:text-properties style:font-name="Liberation Mono" fo:font-size="6.9pt" fo:color="#1E293B"/>
    </style:style>
    <style:style style:name="PromptBlank" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0.03in"/>
      <style:text-properties style:font-name="Liberation Mono" fo:font-size="4pt"/>
    </style:style>
    <style:style style:name="BoxNote" style:family="paragraph">
      <style:paragraph-properties fo:margin-top="0in" fo:margin-bottom="0in" fo:line-height="114%"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.2pt" fo:color="#475569"/>
    </style:style>

    <style:style style:name="HeaderPara" style:family="paragraph">
      <style:paragraph-properties fo:border-bottom="0.4pt solid #CBD5E1" fo:padding-bottom="0.03in" fo:margin-bottom="0.06in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.6pt" fo:color="#64748B"/>
    </style:style>
    <style:style style:name="FooterPara" style:family="paragraph">
      <style:paragraph-properties fo:text-align="center" fo:margin-top="0.05in"/>
      <style:text-properties style:font-name="Liberation Sans" fo:font-size="7.8pt" fo:color="#64748B"/>
    </style:style>
  </office:styles>

  <office:automatic-styles>
    <style:page-layout style:name="pm1">
      <style:page-layout-properties fo:page-width="8.5in" fo:page-height="11.0in"
        fo:margin-top="0.72in" fo:margin-bottom="0.72in" fo:margin-left="0.85in" fo:margin-right="0.85in"
        style:print-orientation="portrait"/>
      <style:header-style>
        <style:header-footer-properties fo:min-height="0.22in" fo:margin-bottom="0.10in"/>
      </style:header-style>
      <style:footer-style>
        <style:header-footer-properties fo:min-height="0.20in" fo:margin-top="0.08in"/>
      </style:footer-style>
    </style:page-layout>

    <style:page-layout style:name="pmFirst">
      <style:page-layout-properties fo:page-width="8.5in" fo:page-height="11.0in"
        fo:margin-top="0.70in" fo:margin-bottom="0.72in" fo:margin-left="0.85in" fo:margin-right="0.85in"
        style:print-orientation="portrait"/>
      <style:footer-style>
        <style:header-footer-properties fo:min-height="0.20in" fo:margin-top="0.08in"/>
      </style:footer-style>
    </style:page-layout>

    <!-- Equation Table Styles -->
    <style:style style:name="EqTableStyle" style:family="table">
      <style:table-properties style:width="6.80in" table:align="center" fo:margin-top="0.04in" fo:margin-bottom="0.06in"/>
    </style:style>
    <style:style style:name="EqColMain" style:family="table-column">
      <style:table-column-properties style:column-width="6.35in"/>
    </style:style>
    <style:style style:name="EqColNum" style:family="table-column">
      <style:table-column-properties style:column-width="0.45in"/>
    </style:style>
    <style:style style:name="EqCellMain" style:family="table-cell">
      <style:table-cell-properties fo:border="none" fo:padding="0.03in" style:vertical-align="middle"/>
    </style:style>
    <style:style style:name="EqCellNum" style:family="table-cell">
      <style:table-cell-properties fo:border="none" fo:padding="0.03in" style:vertical-align="middle"/>
    </style:style>

    <!-- Booktabs Data Table Cell Styles -->
    <style:style style:name="TabRowKeep" style:family="table-row">
      <style:table-row-properties fo:keep-together="always"/>
    </style:style>
    <style:style style:name="TabHdrCell" style:family="table-cell">
      <style:table-cell-properties fo:background-color="#F1F5F9"
        fo:border-top="1.2pt solid #0F2942" fo:border-bottom="0.8pt solid #0F2942"
        fo:border-left="none" fo:border-right="none"
        fo:padding-left="0.045in" fo:padding-right="0.045in" fo:padding-top="0.04in" fo:padding-bottom="0.04in"
        style:vertical-align="middle"/>
    </style:style>
    <style:style style:name="TabCell" style:family="table-cell">
      <style:table-cell-properties fo:background-color="#FFFFFF"
        fo:border-top="none" fo:border-bottom="0.3pt solid #E2E8F0"
        fo:border-left="none" fo:border-right="none"
        fo:padding-left="0.045in" fo:padding-right="0.045in" fo:padding-top="0.035in" fo:padding-bottom="0.035in"
        style:vertical-align="top"/>
    </style:style>
    <style:style style:name="TabCellEven" style:family="table-cell">
      <style:table-cell-properties fo:background-color="#F8FAFC"
        fo:border-top="none" fo:border-bottom="0.3pt solid #E2E8F0"
        fo:border-left="none" fo:border-right="none"
        fo:padding-left="0.045in" fo:padding-right="0.045in" fo:padding-top="0.035in" fo:padding-bottom="0.035in"
        style:vertical-align="top"/>
    </style:style>
    <style:style style:name="TabLastCell" style:family="table-cell">
      <style:table-cell-properties fo:background-color="#FFFFFF"
        fo:border-top="none" fo:border-bottom="1.2pt solid #0F2942"
        fo:border-left="none" fo:border-right="none"
        fo:padding-left="0.045in" fo:padding-right="0.045in" fo:padding-top="0.035in" fo:padding-bottom="0.04in"
        style:vertical-align="top"/>
    </style:style>
    <style:style style:name="TabLastCellEven" style:family="table-cell">
      <style:table-cell-properties fo:background-color="#F8FAFC"
        fo:border-top="none" fo:border-bottom="1.2pt solid #0F2942"
        fo:border-left="none" fo:border-right="none"
        fo:padding-left="0.045in" fo:padding-right="0.045in" fo:padding-top="0.035in" fo:padding-bottom="0.04in"
        style:vertical-align="top"/>
    </style:style>

    {"".join(table_styles_xml)}
  </office:automatic-styles>

  <office:master-styles>
    <style:master-page style:name="First_20_Page" style:page-layout-name="pmFirst" style:next-style-name="Standard">
      <style:footer>
        <text:p text:style-name="FooterPara">Page <text:page-number/> of <text:page-count/></text:p>
      </style:footer>
    </style:master-page>
    <style:master-page style:name="Standard" style:page-layout-name="pm1">
      <style:header>
        <text:p text:style-name="HeaderPara">{xml_escape(META["running_title"])}</text:p>
      </style:header>
      <style:footer>
        <text:p text:style-name="FooterPara">Page <text:page-number/> of <text:page-count/></text:p>
      </style:footer>
    </style:master-page>
  </office:master-styles>

  <office:body>
    <office:text>
      {"".join(body_xml)}
    </office:text>
  </office:body>
</office:document>
'''

    path = os.path.join(PREPRINT_DIR, "wsp_tcr_pmhc_preprint.fodt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(fodt)
    print(f"Wrote {path} ({os.path.getsize(path) / 1024:.1f} KB)")


if __name__ == "__main__":
    write_bibtex()
    write_latex()
    build_fodt()
