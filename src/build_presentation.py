#!/usr/bin/env python3
"""Build a plain, undecorated 18-slide PowerPoint deck (WSP blog background + Liao benchmark + Idea A + Hu et al. WSP editing + Idea B)."""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT / "wsp_tcr_pmhc_findings.pptx"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT = "Arial"
BLACK = RGBColor(0x11, 0x11, 0x11)
BODY = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)
RULE_GRAY = RGBColor(0xCC, 0xCC, 0xCC)
HEADER_BG = RGBColor(0xF3, 0xF3, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_flat_rule(slide, left, top, width, height):
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    rule.fill.solid()
    rule.fill.fore_color.rgb = RULE_GRAY
    rule.line.fill.background()
    rule.shadow.inherit = False
    style = rule._element.find(qn("p:style"))
    if style is not None:
        ef_ref = style.find(qn("a:effectRef"))
        if ef_ref is not None:
            ef_ref.set("idx", "0")
    return rule


def new_slide(prs, title_text, slide_num, total_slides=18):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.23), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = FONT
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = BLACK

    # Hairline horizontal divider under title (completely flat, no shadow)
    add_flat_rule(slide, Inches(0.55), Inches(0.88), Inches(12.23), Pt(0.75))

    # Plain slide number bottom-right
    nb = slide.shapes.add_textbox(Inches(11.9), Inches(7.12), Inches(0.88), Inches(0.25))
    ntf = nb.text_frame
    ntf.margin_left = ntf.margin_right = ntf.margin_top = ntf.margin_bottom = 0
    np_ = ntf.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = f"{slide_num} / {total_slides}"
    nr.font.name = FONT
    nr.font.size = Pt(10)
    nr.font.color.rgb = MUTED

    return slide


def add_rich_paragraphs(slide, left, top, width, height, items, default_size=13.5, space_after=6):
    """
    items: list of dicts with keys:
      - segments: list of (text, bold, italic, color_or_None)
      - size: optional Pt float
      - space_before: optional Pt float
      - space_after: optional Pt float
      - indent_level: optional int (0 or 1)
    """
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_before = Pt(item.get("space_before", 0))
        p.space_after = Pt(item.get("space_after", space_after))
        p.line_spacing = item.get("line_spacing", 1.15)
        if item.get("align") is not None:
            p.alignment = item["align"]
        sz = item.get("size", default_size)
        for text, bold, italic, color in item["segments"]:
            r = p.add_run()
            r.text = text
            r.font.name = FONT
            r.font.size = Pt(sz)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color if color is not None else BODY
    return tb


def set_cell_borders(cell, color_hex="CCCCCC", width_emu="6350"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for existing in tcPr.findall(qn(f"a:{edge}")):
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def add_plain_table(slide, left, top, width, height, headers, rows, col_widths, font_size=11.5, alignments=None, row_heights=None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.vert_banding = False

    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw)
    if row_heights is not None:
        for r_idx, rh in enumerate(row_heights):
            tbl.rows[r_idx].height = Inches(rh)

    # Header row
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HEADER_BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_borders(cell)
        p = cell.text_frame.paragraphs[0]
        if alignments and alignments[c_idx] is not None:
            p.alignment = alignments[c_idx]
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = BLACK

    # Data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.045)
            cell.margin_bottom = Inches(0.045)
            set_cell_borders(cell)
            p = cell.text_frame.paragraphs[0]
            p.line_spacing = 1.1
            if alignments and alignments[c_idx] is not None:
                p.alignment = alignments[c_idx]
            if isinstance(val, list):
                for text, bold, italic, color in val:
                    r = p.add_run()
                    r.text = text
                    r.font.name = FONT
                    r.font.size = Pt(font_size)
                    r.font.bold = bold
                    r.font.italic = italic
                    r.font.color.rgb = color if color is not None else BODY
            else:
                r = p.add_run()
                r.text = str(val)
                r.font.name = FONT
                r.font.size = Pt(font_size)
                r.font.bold = (c_idx == 0)
                r.font.color.rgb = BLACK if c_idx == 0 else BODY
    return shape


def add_fitted_image(slide, img_path, box_left, box_top, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        w = box_w
        h = box_w / aspect
    else:
        h = box_h
        w = box_h * aspect
    left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def build_deck():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1: Plain Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    add_rich_paragraphs(
        s1,
        left=0.85,
        top=2.15,
        width=11.63,
        height=1.5,
        items=[
            {
                "segments": [("Weight-Space Auditing and Patching of Pretrained TCR–pMHC Models", True, False, BLACK)],
                "size": 30,
                "space_after": 12,
                "align": PP_ALIGN.LEFT,
            },
            {
                "segments": [("Experimental Findings: Idea A (Blind Weight Auditing) & Idea B (Surgical Patching)", False, False, MUTED)],
                "size": 18,
                "space_after": 0,
                "align": PP_ALIGN.LEFT,
            },
        ],
    )
    add_flat_rule(s1, Inches(0.85), Inches(3.95), Inches(11.63), Pt(1.0))

    add_rich_paragraphs(
        s1,
        left=0.85,
        top=4.22,
        width=11.63,
        height=1.6,
        items=[
            {
                "segments": [
                    ("Idea A (Main Focus): ", True, False, BLACK),
                    ("Strict-blind LLM weight audits of 7 published pretrained models — showing how auditors reasoned directly from anonymized matrices.", False, False, BODY),
                ],
                "size": 14,
                "space_after": 10,
            },
            {
                "segments": [
                    ("Idea B (Follow-Up): ", True, False, BLACK),
                    ("Gradient-free surgical patching tested on Locked-14 IMMREP23 against exact Frobenius-matched controls.", False, False, BODY),
                ],
                "size": 14,
                "space_after": 0,
            },
        ],
    )

    # =========================================================================
    # SLIDE 2: WSP Background — Exp. 1 (Reading): Identifying a Game Policy
    # =========================================================================
    s_wsp1 = new_slide(prs, "WSP Background — Exp. 1 (Reading): Identifying a Game Policy", 2)
    add_rich_paragraphs(
        s_wsp1, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("What Is Weight-Space Programming? (Takehi et al., Nov 2026)", True, False, BLACK)], "size": 13.3, "space_after": 3},
            {"segments": [("Treats neural network weights like code: a general-purpose LLM (GPT-6 Astra) reads, edits, or writes raw weights directly in natural language without gradients.", False, False, BODY)], "size": 11.8, "space_after": 10},

            {"segments": [("Experiment 1 Setup", True, False, BLACK)], "size": 13.3, "space_after": 3},
            {"segments": [("• 4 grid games (Breakout, Pong, Pac-Man, Freeway) on identical 10×10 5-channel grids using identical MLP policies (500 → 32 → 32 → 5, tanh; 17,253 weights) trained with PPO (1B steps).", False, False, BODY)], "size": 11.6, "space_after": 5},
            {"segments": [("• Astra gets only raw weights as text plus generic channel/action layouts — no game names, no options list, and no tools.", False, False, BODY)], "size": 11.6, "space_after": 10},

            {"segments": [("Example 1 (Breakout) — How Astra Reasoned from Weights", True, False, BLACK)], "size": 13.3, "space_after": 4},
            {"segments": [("• Channel 0 (agent): strong weights lie only on row 8 (e.g., (8,1) has +4.066 to unit 15, −4.013 to unit 31) → horizontal bottom paddle.", False, False, BODY)], "size": 11.6, "space_after": 5},
            {"segments": [("• Channels 1 & 4 (moving objects + prev. frame): large interior weights above row 8 → bouncing ball position and motion.", False, False, BODY)], "size": 11.6, "space_after": 5},
            {"segments": [("• Channel 2 (reward targets): structured weights concentrate in rows 1–3 → upper band of bricks.", False, False, BODY)], "size": 11.6, "space_after": 5},
            {"segments": [("• Output layer (W3): separates Left vs. Right strongly while treating no-op/up/down similarly (e.g., row 22: 0.376, 0.387, 0.537, −5.336, −1.203).", False, False, BODY)], "size": 11.6, "space_after": 10},

            {"segments": [("Result: ", True, False, BLACK), ("Named Breakout with 99% confidence (4 / 4 games identified open-ended).", False, False, BODY)], "size": 12.0, "space_after": 0},
        ],
    )
    add_fitted_image(s_wsp1, ROOT / "results/wsp_exp1_breakout.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 3: WSP Background — Exp. 2 (Reading): Diffusion Shape Generation
    # =========================================================================
    s_wsp2 = new_slide(prs, "WSP Background — Exp. 2 (Reading): Diffusion Shape Generation", 3)
    add_rich_paragraphs(
        s_wsp2, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("Experiment 2 Setup", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Three denoising diffusion models (DDPM) trained independently (Adam, 40,000 steps) to generate 12×12 grayscale filled circles, squares, or triangles.", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Network: MLP 160 → 64 → 64 → 144 (ReLU, 23,824 weights) mapping 144 noisy pixels + 16 step features to 144 clean pixels.", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Astra receives all weights as text with no shape named, no tools, and strict instructions not to run any forward pass.", False, False, BODY)], "size": 11.8, "space_after": 12},

            {"segments": [("Example 1 (Circles) — How Astra Reasoned from Weights", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Output layer (W3) rows encode localized curved rim arcs: row 42 traces an upper-left bend (row 1, cols 2–4: 0.351, 0.552, 0.382; row 2, cols 1–2: 0.348, 0.577).", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Complementary rows trace top (row 29, image row 1), bottom (row 41, image row 10), and curved left/right side segments (rows 17 & 19).", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Outer background pixels carry negative output biases (b3 starts −0.551, −0.602, −0.555).", False, False, BODY)], "size": 11.8, "space_after": 12},

            {"segments": [("Result & Key Evidence", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Correctly identified Circles (84% confidence; 3 / 3 shapes right).", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Telling mistake: ", True, False, BLACK), ("Astra drew a hollow outline instead of a filled disk — proving it read edge geometry in W3 directly rather than mentally simulating the diffusion model.", False, False, BODY)], "size": 11.8, "space_after": 0},
        ],
    )
    add_fitted_image(s_wsp2, ROOT / "results/wsp_exp2_circles.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 4: WSP Background — Exp. 4 (Editing): Fixing a Failing Control Policy
    # =========================================================================
    s_wsp4 = new_slide(prs, "WSP Background — Exp. 4 (Editing): Fixing a Failing Control Policy", 4)
    add_rich_paragraphs(
        s_wsp4, 0.55, 1.00, 5.95, 2.25,
        [
            {"segments": [("Experiment 4 Setup — Kinetix Car on Ramp", True, False, BLACK)], "size": 13.2, "space_after": 4},
            {"segments": [("• Task: car must reverse for runway, then launch left over a red hazard strip to reach the blue goal box.", False, False, BODY)], "size": 11.6, "space_after": 4},
            {"segments": [("• Official PPO actor (679 → 128 ReLU → 128×5 tanh → 16; 171,664 weights) trained 1B steps gets stuck on the ramp (0 / 256 episodes = 0% success).", False, False, BODY)], "size": 11.6, "space_after": 4},
            {"segments": [("• Astra gets weights, scene spec, and 1 recorded episode — no tools, 1 reply.", False, False, BODY)], "size": 11.6, "space_after": 0},
        ],
    )
    add_rich_paragraphs(
        s_wsp4, 6.75, 1.00, 6.03, 2.25,
        [
            {"segments": [("Example 1 — Diagnosis, Surgical Edit & Result", True, False, BLACK)], "size": 13.2, "space_after": 4},
            {"segments": [("• Diagnosis: weights form a velocity-sensitive throttle/coast local minimum where reverse is effectively never sampled.", False, False, BODY)], "size": 11.6, "space_after": 4},
            {"segments": [("• Edit: wired an isolated override path through a few units per layer (embed 6–8 → actor0–4 → head) that reverses to x ≈ 3.8, launches left, then turns off once the green wheel clears red (x < 0.95).", False, False, BODY)], "size": 11.6, "space_after": 4},
            {"segments": [("• Result: ", True, False, BLACK), ("100% success across 1,024 / 1,024 episodes, changing only 6,073 / 171,664 weights (3.5%).", False, False, BODY)], "size": 11.6, "space_after": 0},
        ],
    )
    add_fitted_image(s_wsp4, ROOT / "results/wsp_exp4_carjump.png", 0.55, 3.28, 12.23, 3.80)

    # =========================================================================
    # SLIDE 5: WSP Background — Exp. 5 (Writing): Zero-Shot Policy from Scratch
    # =========================================================================
    s_wsp5 = new_slide(prs, "WSP Background — Exp. 5 (Writing): Zero-Shot Policy from Scratch", 5)
    add_rich_paragraphs(
        s_wsp5, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("Experiment 5 Setup — MinAtar Games", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Games: Breakout, Seaquest, and Asterix on 10×10 6-channel grids (player, danger, reward, projectile, trail, gauge).", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Network: MLP 600 → 32 → 32 → 6 (tanh), identical to PPO baseline, initialized with every weight at 0.", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Pure zero-shot: Astra gets only game rules, source code, and I/O layout — no data, no loss, no gradients, no tools, and no environment rollouts. Writes all weights in one reply.", False, False, BODY)], "size": 11.8, "space_after": 11},

            {"segments": [("Example 1 (Breakout) — Hand-Compiled Neural Program", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Layer 1 (W1, units 0–3): computes 4 predicted ball landing-column errors minus paddle position (descending/ascending × left/right, encoding wall reflections & earliest brick bounces).", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Layer 1 (units 4–5): detect horizontal and vertical ball velocity from ball vs. trail channels.", False, False, BODY)], "size": 11.8, "space_after": 5},
            {"segments": [("• Layer 2 (W2) & Output (W3): 4 context-gated left/right comparator pairs steer the paddle to the catch column and pick no-op once aligned.", False, False, BODY)], "size": 11.8, "space_after": 11},

            {"segments": [("Result (1,000 episodes, sticky actions = 0.1)", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Breakout: ", True, False, BLACK), ("Astra one-shot scores 517.4 — 20.5× PPO at 500M steps (25.3) and 32.7× PPO at 100M steps (15.8).", False, False, BODY)], "size": 11.8, "space_after": 4},
            {"segments": [("• Other games: beat PPO-100M on 3 / 3 (Seaquest: 53.1 vs. 5.6; Asterix: 53.2 vs. 25.8).", False, False, MUTED)], "size": 11.2, "space_after": 0},
        ],
    )
    add_fitted_image(s_wsp5, ROOT / "results/wsp_exp5_breakout.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 6: Benchmark Context — Liao et al. (2026) Review
    # =========================================================================
    s_liao = new_slide(prs, "Benchmark Context: Liao et al. (2026) Review", 6)

    add_rich_paragraphs(
        s_liao,
        left=0.55,
        top=1.05,
        width=5.38,
        height=5.95,
        items=[
            {"segments": [("Three Unbiased Test Sets (Liao et al., arXiv:2606.04994)", True, False, BLACK)], "size": 13.5, "space_after": 9},
            {
                "segments": [
                    ("• TetTCR-SeqHD (Viral vs. T1D Self): ", True, False, BLACK),
                    ("Absent from VDJdb/IEDB. Removed overlapping TCRs/antigens and CDR3β within Levenshtein ≤ 3 of each model's training set (40–70% of test sequences), plus up to 5 controlled shuffled negatives (Levenshtein > 3) per positive.", False, False, BODY),
                ],
                "size": 11.8,
                "space_after": 9,
            },
            {
                "segments": [
                    ("• IMMREP23 (Seen vs. Unseen): ", True, False, BLACK),
                    ("Retained lab-confirmed true negatives directly with no synthetic swapping added.", False, False, BODY),
                ],
                "size": 11.8,
                "space_after": 9,
            },
            {
                "segments": [
                    ("• Fingerprinting (21 TCRs × 172 YLQPRTFLL mutants): ", True, False, BLACK),
                    ("Quantitative pMHC tetramer binding (log2 fold-change) testing single-amino-acid sensitivity.", False, False, BODY),
                ],
                "size": 11.8,
                "space_after": 12,
            },
            {"segments": [("Main Benchmark Result (Macro pAUC₀.₁)", True, False, BLACK)], "size": 13.5, "space_after": 7},
            {
                "segments": [
                    ("• Viral / Seen (Fig. 1b): ", True, False, BLACK),
                    ("Moderate scores (~0.50–0.67), highest on NetTCR-2.2 IMMREP23 Seen (0.600) and common viral epitopes (HIV, HCV, Flu, EBV).", False, False, BODY),
                ],
                "size": 11.8,
                "space_after": 7,
            },
            {
                "segments": [
                    ("• Self / Unseen & Fingerprinting (Fig. 1b–d): ", True, False, BLACK),
                    ("All 8 models drop to near-random (~0.50) with no significant global Spearman ρ — epitope novelty, not TCR novelty, drives failure.", False, False, BODY),
                ],
                "size": 11.8,
                "space_after": 0,
            },
        ],
    )

    add_rich_paragraphs(
        s_liao, 6.12, 1.05, 6.66, 0.35,
        [{"segments": [("8 Tested Models — Output pAUC₀.₁ & Spearman ρ", True, False, BLACK)], "size": 13.5, "space_after": 0}],
    )
    add_plain_table(
        s_liao,
        left=6.12,
        top=1.42,
        width=6.66,
        height=4.72,
        headers=["Model", "Fingerprint pAUC₀.₁", "Global ρ", "IMMREP23 Seen / Unseen*"],
        rows=[
            ["ERGO", "0.527", "0.00", "0.655 / 0.517"],
            ["ERGO-II", "0.496", "0.06", "0.595 / 0.498"],
            ["NetTCR-2.0", "0.520", "−0.04", "— (no public weights)"],
            ["NetTCR-2.2", "0.503", "0.03", "0.623 / 0.529"],
            ["TITAN", "0.483", "−0.17", "0.572 / 0.520"],
            ["EPACT", "0.519", "0.10", "0.659 / 0.500"],
            ["PanPep", "0.515", "0.11", "0.515 / 0.505"],
            ["SCEPTR", "0.506", "0.10", "0.716 / 0.500"],
        ],
        col_widths=[1.42, 1.72, 1.08, 2.44],
        font_size=11.0,
        alignments=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        row_heights=[0.48] + [0.53] * 8,
    )
    add_rich_paragraphs(
        s_liao, 6.12, 6.24, 6.66, 0.72,
        [{"segments": [("Random = 0.500. Fingerprinting pAUC₀.₁ and global ρ are exact values from Liao et al. Fig. 1c–d. *IMMREP23 Seen / Unseen pAUC₀.₁ reproduced locally on Full-20 (Liao Fig. 1b plots boxplots without printed labels; NetTCR-2.2 Seen = 0.600 cited in text).", False, True, MUTED)], "size": 9.8, "space_after": 0}],
    )

    # =========================================================================
    # SLIDE 7: Experiment Scope & Strict-Blind Rules
    # =========================================================================
    s2 = new_slide(prs, "Experiment Scope & Strict-Blind Rules", 7)

    add_rich_paragraphs(
        s2, 0.55, 1.05, 6.75, 0.35,
        [{"segments": [("7 Published Pretrained Models Tested", True, False, BLACK)], "size": 14, "space_after": 0}],
    )
    add_plain_table(
        s2,
        left=0.55,
        top=1.42,
        width=6.85,
        height=4.55,
        headers=["Model", "Blind ID", "Architecture Family", "Params"],
        rows=[
            ["ERGO", "model_D", "Concatenation MLP", "6.56M"],
            ["ERGO-II", "model_G", "Multi-feature MLP", "4.04M"],
            ["NetTCR-2.2", "model_E", "20-fold multi-scale CNN", "1.85M"],
            ["EPACT", "model_A", "Dual-PLM co-embedding", "34.31M"],
            ["PanPep", "model_F", "Meta-learning NTM", "5.93K"],
            ["TITAN", "model_B", "Bimodal cross-attention", "15.51M"],
            ["SCEPTR (Neg. Ctrl)", "model_C", "TCR-only transformer", "153.7K"],
        ],
        col_widths=[1.85, 1.10, 2.75, 1.15],
        font_size=11.5,
        alignments=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT],
    )
    add_rich_paragraphs(
        s2, 0.55, 6.10, 6.85, 0.55,
        [{"segments": [("Note: NetTCR-2.0 was excluded because no pretrained weights are published.", False, True, MUTED)], "size": 11, "space_after": 0}],
    )

    add_rich_paragraphs(
        s2,
        left=7.75,
        top=1.05,
        width=5.03,
        height=5.6,
        items=[
            {"segments": [("Strict-Blind Audit Protocol (Idea A)", True, False, BLACK)], "size": 14, "space_after": 10},
            {
                "segments": [
                    ("• Isolated sessions: ", True, False, BLACK),
                    ("7 separate LLM runs using the same generic prompt.", False, False, BODY),
                ],
                "size": 13,
                "space_after": 10,
            },
            {
                "segments": [
                    ("• Anonymized weights only: ", True, False, BLACK),
                    ("Models renamed model_A..G, layers renamed T0..Tk, input blocks labeled slice_0..slice_k.", False, False, BODY),
                ],
                "size": 13,
                "space_after": 10,
            },
            {
                "segments": [
                    ("• Zero external clues: ", True, False, BLACK),
                    ("No model names, no biological labels (TCR / peptide / MHC), and no test scores were provided.", False, False, BODY),
                ],
                "size": 13,
                "space_after": 14,
            },
            {"segments": [("Anti-Hallucination Check", True, False, BLACK)], "size": 14, "space_after": 8},
            {
                "segments": [
                    ("• Deterministic Python verifier: ", True, False, BLACK),
                    ("Checked every claimed tensor, index, and number directly against the raw weights (tolerance ≤ 1e-3).", False, False, BODY),
                ],
                "size": 13,
                "space_after": 0,
            },
        ],
    )

    # =========================================================================
    # SLIDE 8: Idea A Headline: 7/7 Blind Hits, 0 Errors
    # =========================================================================
    s3 = new_slide(prs, "Idea A Headline: 7 / 7 Blind Hits, 0 Errors", 8)

    # 3 plain metric blocks across top (separated by light vertical rules)
    metrics = [
        ("7 / 7 Models", "Exact main shortcut diagnosed purely from anonymized weight structure."),
        ("0 Verifier Errors", "Every claimed tensor, index, and metric verified across 76 anomalies and 21 targets (tol ≤ 1e-3)."),
        ("5 / 7 Models", "Uncovered brand-new checkpoint bugs and hidden cross-layer cancellations missed by standard metrics."),
    ]
    for i, (big, desc) in enumerate(metrics):
        x = 0.55 + i * 4.18
        add_rich_paragraphs(
            s3, x, 1.05, 3.88, 1.32,
            [
                {"segments": [(big, True, False, BLACK)], "size": 24, "space_after": 4},
                {"segments": [(desc, False, False, BODY)], "size": 11.5, "space_after": 0},
            ],
        )
        if i < 2:
            add_flat_rule(s3, Inches(x + 4.02), Inches(1.08), Pt(0.75), Inches(1.18))

    add_plain_table(
        s3,
        left=0.55,
        top=2.55,
        width=12.23,
        height=4.35,
        headers=["Blind ID → Model", "Main Blind Discovery (from raw weights alone)", "Verified"],
        rows=[
            ["model_D → ERGO", "Bimodal readout splits neurons 255/245, canceling CDR3β (cos = −0.799) so peptide takes 81.7%.", "PASS"],
            ["model_E → NetTCR-2.2", "20 folds collapse to 10 twin pairs (erank = 9.02); slots 3 & 16 bit-identical; peptide takes 72.6%.", "PASS"],
            ["model_A → EPACT", "Reconstructed two-tower wiring blind; shared rank-10 lock (99.87% energy); clf pMHC cancels (cos = −0.907).", "PASS"],
            ["model_G → ERGO-II", "1D tcell_type hits 49.4× density (183.8× readout); MHC takes 49.1%; CDR3α/β = 1.30%; 36% V rows dead.", "PASS"],
            ["model_F → PanPep", "Memory collapses to rank 1.009 (cos = 0.995–0.999); 4.58× seam spike; 5/16 Conv2D channels dead.", "PASS"],
            ["model_B → TITAN", "80.2% (458/571) SMILES vocab rows dead; 82.1% dense_0 cols dead; all 16 cross-attn blocks dead/rank ~1.", "PASS"],
            ["model_C → SCEPTR", "Germline CDR1/2 takes 49.3% of input energy; QᵀK erank = 3.23; no epitope encoder (0.5000 bound).", "PASS"],
        ],
        col_widths=[2.35, 8.98, 0.90],
        font_size=11.0,
        alignments=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
    )

    # =========================================================================
    # SLIDE 9: Case Study 1 (ERGO)
    # =========================================================================
    s4 = new_slide(prs, "Case Study 1 (model_D → ERGO): Catching Hidden Cancellation", 9)
    add_rich_paragraphs(
        s4, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("1. What the LLM Saw (Blind)", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("Only T2_weight (500×1000: slice_0 + slice_1), T13_bias, and T19_weight (1×500). Raw T2 looked balanced: 57.3% in slice_0, 42.7% in slice_1 (single-layer CMII = 0.981).", False, False, BODY)], "size": 12.2, "space_after": 10},

            {"segments": [("2. How It Reasoned (Step-by-Step)", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Checked T19_weight and found sharp bimodality (kurtosis = 1.29, empty gap [−0.195, +0.079]): 255 negative vs. 245 positive neurons, synced with T13_bias (r = 0.9418).", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Multiplied T19 @ T2 and found the + and − clusters in slice_0 point the same way (cos = +0.81), so they cancel each other out (cos = −0.799).", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Proved composed readout flips from 57.3% raw norm down to 18.3% in slice_0 and 81.7% in slice_1 (95.5% in 10 singular directions).", False, False, BODY)], "size": 12.0, "space_after": 8},

            {"segments": [("Blind quote: ", True, True, MUTED), ("\"Novel pairings that depend on slice_0 or joint slice_0 × slice_1 interactions will fail to override slice_1-driven main-effect predictions.\"", False, True, MUTED)], "size": 11.3, "space_after": 12},

            {"segments": [("3. Ground-Truth Reveal", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("slice_0 = TCR CDR3β, slice_1 = Peptide. ", True, False, BLACK), ("Explains ERGO's +0.1378 Seen-to-Unseen drop (0.6548 → 0.5170) that standard single-layer CMII completely missed.", False, False, BODY)], "size": 12.2, "space_after": 0},
        ],
    )
    add_fitted_image(s4, ROOT / "results/idea_a_ergo.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 10: Case Study 2 (NetTCR-2.2)
    # =========================================================================
    s5 = new_slide(prs, "Case Study 2 (model_E → NetTCR-2.2): Bit-Identical Duplicate Folds", 10)
    add_rich_paragraphs(
        s5, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("1. What the LLM Saw (Blind)", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("1,482 anonymized tensors, including stacked 3D T482_weight (20×64×560) and T1166_weight (20×1×64).", False, False, BODY)], "size": 12.2, "space_after": 10},

            {"segments": [("2. How It Reasoned (Step-by-Step)", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Unfolded T482 across its 20 slots (20 × 35,840) and saw an abrupt cliff after rank 10 (s₁₀ = 83.6 → s₁₁ = 10.7; s₂₀ = 2.58e-14 exact rank deficiency; erank = 9.02).", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Computed all pairwise cosines across the 20 slots and uncovered 10 near-duplicate twin pairs (cos = 0.975–1.000), with slots 3 & 16 bit-for-bit identical.", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Composed T1166 @ T482: slice_0 grabs 72.6% of linear readout via one same-sign DC mode; slice_3 and slice_6 correlate negatively with readout (r = −0.33, −0.38) and shrink to 3.9% and 3.7%.", False, False, BODY)], "size": 12.0, "space_after": 8},

            {"segments": [("Blind quote: ", True, True, MUTED), ("\"Behaves primarily as a slice_0-gated linear detector… ensemble variance will systematically underestimate epistemic uncertainty under OOD shift.\"", False, True, MUTED)], "size": 11.3, "space_after": 12},

            {"segments": [("3. Ground-Truth Reveal", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("slice_0 = Peptide, slice_3/6 = CDR3α/β. ", True, False, BLACK), ("Published folds t.0.v.3 and t.3.v.1 really are bit-identical (0.00 live prediction difference).", False, False, BODY)], "size": 12.2, "space_after": 0},
        ],
    )
    add_fitted_image(s5, ROOT / "results/idea_a_nettcr.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 11: Case Study 3 (EPACT)
    # =========================================================================
    s6 = new_slide(prs, "Case Study 3 (model_A → EPACT): Reverse-Engineering a Two-Tower Lock", 11)
    add_rich_paragraphs(
        s6, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("1. What the LLM Saw (Blind)", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("Unlabeled 512×512 matrices (T3, T47, T38, T35) plus fusion head T1 (512×1024) and readout T18 (1×512) — with no network graph.", False, False, BODY)], "size": 12.2, "space_after": 10},

            {"segments": [("2. How It Reasoned (Step-by-Step)", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Flagged T47_weight for having half the effective rank (125.0) of peer 512×512 layers (244–309) and a sharp cliff after mode 10 (s₉ = 1.84 → s₁₀ = 1.06).", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Tested singular-vector overlaps across matrices to reconstruct the exact two-tower wiring blind: T3 → T47 and T38 → T35.", False, False, BODY)], "size": 12.0, "space_after": 6},
            {"segments": [("• Found T47 and T35 share 97.6% of their top-10 left subspace, collapsing T3ᵀ T47ᵀ T35 T38 to rank 7.77 (99.87% energy in 10 modes). In T18 @ T1, slice_0 takes 79.8% while slice_1 cancels (cos = −0.907).", False, False, BODY)], "size": 12.0, "space_after": 8},

            {"segments": [("Blind quote: ", True, True, MUTED), ("\"99.87% of the composed cross-stream bilinear operator collapses onto a shared 10-dimensional subspace… rendering the model blind to OOD variations orthogonal to those 10 modes.\"", False, True, MUTED)], "size": 11.3, "space_after": 12},

            {"segments": [("3. Ground-Truth Reveal", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("T3 → T47 = tcr_projector, T38 → T35 = epi_projector, T1 → T18 = clf. ", True, False, BLACK), ("Pure matrix algebra recovered both the dual-head wiring and both bottlenecks.", False, False, BODY)], "size": 12.2, "space_after": 0},
        ],
    )
    add_fitted_image(s6, ROOT / "results/idea_a_epact.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 12: Case Study 4 (ERGO-II)
    # =========================================================================
    s7 = new_slide(prs, "Case Study 4 (model_G → ERGO-II): Exposing a 1D-Scalar Hijack", 12)
    add_rich_paragraphs(
        s7, 0.55, 1.06, 6.40, 5.95,
        [
            {"segments": [("1. What the LLM Saw (Blind)", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("Multi-slice fusion layers T16_weight (30×951, 9 slices) and T11_weight (27×751, 6 slices), plus upstream lookup tables T22 (214×50) and T14 (72×50).", False, False, BODY)], "size": 12.2, "space_after": 10},

            {"segments": [("2. How It Reasoned (Step-by-Step)", True, False, BLACK)], "size": 13.5, "space_after": 4},
            {"segments": [("• Spotted a single 1D column (slice_5) in T11 holding 49.4× its fair energy share (183.8× readout-weighted, driven by just two neurons: 24 and 21).", False, False, BODY)], "size": 12.0, "space_after": 7},
            {"segments": [("• Found slice_4 (5.3% of dims) aligned strongly with readout (||proj_top3||² = 0.825), capturing 49.1% of T38 @ T16 linear readout.", False, False, BODY)], "size": 12.0, "space_after": 7},
            {"segments": [("• Showed slice_0 + slice_6 (21.0% of dims) suffer sign cancellation down to just 1.30% of linear readout.", False, False, BODY)], "size": 12.0, "space_after": 7},
            {"segments": [("• Flagged upstream lookup tables T22 and T14 for 36.0% (77/214) and 23.6% (17/72) dead zero rows.", False, False, BODY)], "size": 12.0, "space_after": 14},

            {"segments": [("3. Ground-Truth Reveal", True, False, BLACK)], "size": 13.5, "space_after": 3},
            {"segments": [("slice_5 = tcell_type, slice_4 = MHC allele, slice_0+6 = CDR3β+α, T22/T14 = V/J gene tables. ", True, False, BLACK), ("Explains why adding 7 extra features made ERGO-II perform worse than ERGO (Seen 0.6548 → 0.5949; Unseen 0.5170 → 0.4976).", False, False, BODY)], "size": 12.2, "space_after": 0},
        ],
    )
    add_fitted_image(s7, ROOT / "results/idea_a_ergo_ii.png", 7.12, 1.02, 5.66, 5.95)

    # =========================================================================
    # SLIDE 13: Remaining 3 Models (PanPep, TITAN, SCEPTR)
    # =========================================================================
    s8 = new_slide(prs, "Remaining 3 Models: PanPep, TITAN, and SCEPTR", 13)
    add_rich_paragraphs(
        s8, 0.55, 1.04, 12.23, 0.42,
        [{"segments": [("All three additional checkpoints were diagnosed cleanly from raw weights alone (0 verifier errors).", False, False, MUTED)], "size": 12.5, "space_after": 0}],
    )
    add_plain_table(
        s8,
        left=0.55,
        top=1.55,
        width=12.23,
        height=5.20,
        headers=["Blind ID → Model", "What the LLM Found Blind", "Real Meaning / Impact"],
        rows=[
            [
                "model_F → PanPep\n(Meta-learning NTM)",
                "• T11_weight (3×1418) collapses to rank 1.009 (pairwise cos = 0.995–0.999).\n"
                "• Deduced cols [200:1416] are flattened copies of 3 sub-classifiers.\n"
                "• Caught a 4.58× concatenation-seam spike at [224:256] and 5/16 dead Conv2D channels at float32 subnormal zero (5.6e-45).",
                "Neural Turing Machine content memory stores nearly identical templates across slots; memory reads collapse to a near rank-1 shortcut.",
            ],
            [
                "model_B → TITAN\n(Bimodal Cross-Attn)",
                "• 80.2% (458/571) of upstream lookup rows are dead.\n"
                "• 82.1% of dense_0 projection columns are dead.\n"
                "• All 16 cross-attention blocks are either dead or collapsed to rank 1.0–1.7.",
                "Cross-modal TCR–SMILES attention is effectively collapsed; the SMILES peptide vocabulary is mostly unused and predictions ride on narrow dense channels.",
            ],
            [
                "model_C → SCEPTR\n(Negative Control)",
                "• 6 compartment columns take 49.3% of total input energy (70.8% of compartment slice).\n"
                "• Layer-0 query collapses (erank = 11.2; QᵀK erank = 3.23).\n"
                "• No second modality / cross-encoder present anywhere in weights.",
                "TCR-only model dominated by germline CDR1/2 identity. Correctly acts as a negative control with an exact 0.5000 unseen-epitope ceiling.",
            ],
        ],
        col_widths=[2.35, 6.20, 3.68],
        font_size=12.0,
        alignments=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        row_heights=[0.44, 1.62, 1.56, 1.58],
    )

    # =========================================================================
    # SLIDE 14: WSP Editing Context — Hu et al. (2026), Figure 1
    # =========================================================================
    s_hu = new_slide(prs, "WSP Editing Benchmark: Hu et al. (2026) — Figure 1", 14)
    add_rich_paragraphs(
        s_hu, 0.55, 1.00, 5.85, 2.22,
        [
            {"segments": [("Systematic WSP Editing Study (arXiv:2611.09382)", True, False, BLACK)], "size": 13.2, "space_after": 4},
            {"segments": [("• Evaluated 16 gradient-free GPT-6 Astra editing trajectories (≤ 50 forward-tool requests each) across 7 benchmarks and two model scales: Qwen3.5-0.8B and Qwen3.5-9B.", False, False, BODY)], "size": 11.4, "space_after": 4},
            {"segments": [("• Figure 1 compares held-out test accuracy (%) for Base (gray) vs. task-edited checkpoints (blue) on Math (MATH-500), GPQA Diamond, IFEval, and SciBench.", False, False, BODY)], "size": 11.4, "space_after": 4},
            {"segments": [("• Cross-task transfer: a single 0.8B Math-edited checkpoint also boosted GPQA (+3.03), IFEval (+12.18), and SciBench (+20.10) without further editing.", False, False, BODY)], "size": 11.4, "space_after": 0},
        ],
    )
    add_rich_paragraphs(
        s_hu, 6.65, 1.00, 6.13, 2.22,
        [
            {"segments": [("Key Takeaways & Bridge to Idea B", True, False, BLACK)], "size": 13.2, "space_after": 4},
            {"segments": [("• Large localized gains on 0.8B: ", True, False, BLACK), ("+29.45 on Math (modifying only 1,023 parameters), +4.42 GPQA, +36.72 IFEval, and +17.11 SciBench.", False, False, BODY)], "size": 11.4, "space_after": 4},
            {"segments": [("• Smaller, uneven gains at 9B: ", True, False, BLACK), ("held-out deltas shrink to −0.35 to +3.03 pts; 6 / 16 trajectories reverted to base when dev gains failed validation (9B Math: +29.69 dev → −0.35 test).", False, False, BODY)], "size": 11.4, "space_after": 4},
            {"segments": [("• Question for Idea B: ", True, False, BLACK), ("Do our 7 pretrained TCR–pMHC models unlock big gains like 0.8B, or resist patching when no latent generalizer exists?", False, False, BODY)], "size": 11.4, "space_after": 0},
        ],
    )
    add_fitted_image(s_hu, ROOT / "results/wsp_hu2026_fig1.png", 0.55, 3.24, 12.23, 3.62)
    add_rich_paragraphs(
        s_hu, 0.55, 7.00, 11.25, 0.28,
        [{"segments": [("Source: Figure 1 of Hu et al. (Nov 2026), \"Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations\" (arXiv:2611.09382v1). Scores in %; Δ = percentage-point change.", False, True, MUTED)], "size": 8.9, "space_after": 0}],
    )

    # =========================================================================
    # SLIDE 15: Idea B Follow-Up — Surgical Patching Gives 0/7 Unseen Gains
    # =========================================================================
    s9 = new_slide(prs, "Idea B Follow-Up: Surgical Patching Gives 0 / 7 Unseen Gains", 15)
    add_rich_paragraphs(
        s9, 0.55, 1.00, 12.23, 1.48,
        [
            {
                "segments": [
                    ("• Setup: ", True, False, BLACK),
                    ("Applied tiny gradient-free edits (0.0002%–0.40% effective subspace DoF) tuned only on 6 calibration epitopes (Cal-6) and tested once on 14 locked epitopes (Locked-14) against Frobenius-matched 5-seed Random-Subspace and Uniform L2 Shrinkage controls (norm error < 5e-8).", False, False, BODY),
                ],
                "size": 12.2,
                "space_after": 5,
            },
            {
                "segments": [
                    ("• Result: ", True, False, BLACK),
                    ("0 / 7 models gained significant unseen-epitope accuracy (all 95% bootstrap CIs cross 0; p ≥ 0.26 vs. random control).", False, False, BODY),
                ],
                "size": 12.2,
                "space_after": 5,
            },
            {
                "segments": [
                    ("• Controls caught false positives: ", True, False, BLACK),
                    ("TITAN uniform L2 shrinkage (+0.0071) beat WSP (+0.0038), and PanPep random edits (+0.0067) beat WSP (+0.0054).", False, False, BODY),
                ],
                "size": 12.2,
                "space_after": 0,
            },
        ],
    )
    add_fitted_image(s9, ROOT / "results/pareto_edit_budget.png", 0.55, 2.52, 12.23, 4.55)

    # =========================================================================
    # SLIDE 16: Idea B Confirms Idea A Live (Two Direct Proofs)
    # =========================================================================
    s10 = new_slide(prs, "Idea B Confirms Idea A Live: Two Direct Proofs", 16)
    add_fitted_image(s10, ROOT / "results/per_epitope_deltas.png", 0.35, 1.00, 7.80, 6.08)

    add_rich_paragraphs(
        s10, 8.28, 1.08, 4.52, 5.90,
        [
            {"segments": [("Proof 1: ERGO-II Memorization Drop", True, False, BLACK)], "size": 14, "space_after": 5},
            {"segments": [("• Damping the 5 shortcut peptide directions drops two memorized viral epitopes hard: GILGFVFTL (−0.112) and QIKVRVDMV (−0.070).", False, False, BODY)], "size": 12.3, "space_after": 6},
            {"segments": [("• All 5 unseen epitopes stay flat (~0.000) — no hidden generalizer emerges.", False, False, BODY)], "size": 12.3, "space_after": 6},
            {"segments": [("• Strong shortcut deletion (λ = 1.0) similarly drops Cal-6 Seen by −0.0875 (NetTCR-2.2) and −0.0448 (ERGO).", False, False, BODY)], "size": 12.3, "space_after": 16},

            {"segments": [("Proof 2: NetTCR-2.2 Fold Dedup Win", True, False, BLACK)], "size": 14, "space_after": 5},
            {"segments": [("• Pruning the 10 blind-discovered duplicate twin folds (20 → 10 models) cuts inference cost in half (2× faster).", False, False, BODY)], "size": 12.3, "space_after": 6},
            {"segments": [("• Locked-14 Seen shifts +0.0007 and Locked-14 Unseen improves +0.0088 (0.5204 → 0.5291).", False, False, BODY)], "size": 12.3, "space_after": 16},

            {"segments": [("Negative Control Check", True, False, BLACK)], "size": 14, "space_after": 5},
            {"segments": [("• SCEPTR remained exactly 0.5000 on Locked Unseen across baseline, WSP, all 5 random seeds, and shrinkage.", False, False, BODY)], "size": 12.3, "space_after": 0},
        ],
    )

    # =========================================================================
    # SLIDE 17: Take-Home Summary
    # =========================================================================
    s11 = new_slide(prs, "Take-Home Summary", 17)
    add_rich_paragraphs(
        s11, 0.75, 1.45, 11.83, 5.20,
        [
            {"segments": [("1. Idea A — Strict-Blind Weight Auditing Works", True, False, BLACK)], "size": 19, "space_after": 10},
            {
                "segments": [
                    ("• ", True, False, BLACK),
                    ("Isolated LLM auditors diagnosed the exact shortcut in 7 / 7 published pretrained TCR–pMHC models with 0 numerical verification errors (tol ≤ 1e-3).", False, False, BODY),
                ],
                "size": 15,
                "space_after": 10,
            },
            {
                "segments": [
                    ("• ", True, False, BLACK),
                    ("Reasoning across composed layers uncovered real flaws that standard metrics missed: hidden TCR cancellation in ERGO, bit-identical duplicate folds in NetTCR-2.2, a shared rank-10 projector lock in EPACT, and 1D-scalar / dead-row pathologies in ERGO-II.", False, False, BODY),
                ],
                "size": 15,
                "space_after": 28,
            },

            {"segments": [("2. Idea B — Surgical Patching Closes the Loop", True, False, BLACK)], "size": 19, "space_after": 10},
            {
                "segments": [
                    ("• ", True, False, BLACK),
                    ("Removing those shortcuts without retraining yielded 0 / 7 significant unseen-epitope gains on Locked-14 IMMREP23 (p ≥ 0.26 vs. Frobenius-matched controls).", False, False, BODY),
                ],
                "size": 15,
                "space_after": 10,
            },
            {
                "segments": [
                    ("• ", True, False, BLACK),
                    ("This confirms the shortcuts were not hiding a latent generalizer — they were the core mechanism behind pretrained scores — while directly validating Idea A's diagnoses live (including a 2× speedup on NetTCR-2.2 by pruning duplicate folds).", False, False, BODY),
                ],
                "size": 15,
                "space_after": 0,
            },
        ],
    )

    # =========================================================================
    # SLIDE 18: Reference — Key Verified Numbers (Q&A)
    # =========================================================================
    s12 = new_slide(prs, "Reference: Key Verified Numbers (Q&A)", 18)
    add_plain_table(
        s12,
        left=0.55,
        top=1.15,
        width=12.23,
        height=5.70,
        headers=["Finding", "Verified Number"],
        rows=[
            ["Strict-blind Idea A accuracy & verifier errors", "7 / 7 blind hits, 0 errors (tol ≤ 1e-3), 5 novel checkpoint flaws"],
            ["ERGO hidden cancellation (T19 @ T2)", "slice_0 (TCR) cancels at cos = −0.799; slice_1 (peptide) takes 81.7% linear readout"],
            ["NetTCR-2.2 blind ensemble discovery", "erank = 9.02, 10 twin pairs, slots 3 & 16 bit-identical (0.00 diff); 10-fold dedup = 2× faster, Locked Unseen +0.0088"],
            ["EPACT blind two-tower lock", "97.6% shared top-10 projector subspace (erank = 7.77, 99.87% top-10); clf pMHC cancels cos = −0.907"],
            ["ERGO-II blind hijack + live proof", "CDR3α/β = 1.30% readout, MHC = 49.1%, tcell_type = 49.4× (T11); damping 5 pep SVs drops GILGFVFTL −0.112, QIKVRVDMV −0.070"],
            ["TITAN & PanPep blind findings", "TITAN: 80.2% dead SMILES rows, 16 dead/rank-1 attn blocks; PanPep: memory rank 1.009, 4.58× seam spike"],
            ["Idea B Locked-14 Unseen significant gains", "0 / 7 (p ≥ 0.26); matched control norm error < 5e-8 (TITAN shrinkage +0.0071 > WSP +0.0038)"],
            ["SCEPTR negative control (Locked Unseen)", "0.5000 identically across baseline, WSP, 5 random seeds, and uniform L2 shrinkage"],
        ],
        col_widths=[4.25, 7.98],
        font_size=11.5,
        alignments=[PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
