#!/usr/bin/env python3
"""Generate publication-grade 600 DPI Figure 1 architecture schematic for ShiftGuard."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle, FancyArrowPatch

OUT_DIR = os.environ.get("FIG_OUT_DIR", "./figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.7,
})

# Color palette
NAVY = "#1B365D"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"
BLUE_BD = "#93C5FD"
TEAL = "#0D9488"
TEAL_BG = "#F0FDFA"
TEAL_BD = "#5EEAD4"
AMBER = "#D97706"
AMBER_BG = "#FFFBEB"
AMBER_BD = "#FCD34D"
PURPLE = "#7C3AED"
PURPLE_BG = "#F5F3FF"
PURPLE_BD = "#C4B5FD"
SLATE = "#334155"
SLATE_BG = "#F8FAFC"
SLATE_BD = "#CBD5E1"
RED = "#DC2626"
GREEN = "#15803D"
WHITE = "#FFFFFF"


def box(ax, x, y, w, h, fc=WHITE, ec=SLATE_BD, lw=1.1, r=0.8, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def panel_header(ax, x, y, w, h, title, badge, bg_col, text_col=WHITE, zorder=4):
    # Top header strip
    hdr = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor=bg_col, edgecolor="none", zorder=zorder
    )
    ax.add_patch(hdr)
    # Badge circle/pill on left
    ax.text(
        x + 1.05, y + h / 2, badge,
        color=bg_col, fontsize=7.5, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="circle,pad=0.18", facecolor=WHITE, edgecolor="none"),
        zorder=zorder + 1
    )
    ax.text(
        x + 2.35, y + h / 2, title,
        color=text_col, fontsize=7.4, fontweight="bold", ha="left", va="center",
        zorder=zorder + 1
    )


def arrow(ax, x1, y1, x2, y2, col=SLATE, lw=1.25, style="-|>", rad=0.0, ls="-", zorder=6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"{style},head_length=4.5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=col, linewidth=lw, linestyle=ls, zorder=zorder,
        shrinkA=0, shrinkB=0
    )
    ax.add_patch(arr)


def pill(ax, x, y, w, h, txt, fc, ec, tc, fs=6.1, bold=True, zorder=5):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.75, r=0.55, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, txt, color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", ha="center", va="center", zorder=zorder + 1)


def draw_benzene(ax, cx, cy, rad=1.35, col=NAVY, zorder=5):
    angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
    pts = np.column_stack([cx + rad * np.cos(angles), cy + rad * np.sin(angles)])
    poly = Polygon(pts, closed=True, facecolor="#DBEAFE", edgecolor=col, linewidth=1.05, zorder=zorder)
    ax.add_patch(poly)
    inner = Circle((cx, cy), rad * 0.48, facecolor="none", edgecolor=col, linewidth=0.7, linestyle="--", zorder=zorder + 1)
    ax.add_patch(inner)
    # Side substituent bond + heteroatom dot
    x0, y0 = pts[0]
    ax.plot([x0, x0 + 1.05], [y0, y0 + 0.55], color=col, lw=1.0, zorder=zorder)
    ax.scatter([x0 + 1.15], [y0 + 0.60], s=14, color=AMBER, edgecolor=col, linewidth=0.5, zorder=zorder + 2)
    x3, y3 = pts[3]
    ax.plot([x3, x3 - 0.85], [y3, y3 - 0.45], color=col, lw=1.0, zorder=zorder)
    ax.scatter([x3 - 0.92], [y3 - 0.48], s=12, color=TEAL, edgecolor=col, linewidth=0.5, zorder=zorder + 2)


def draw_cell_icon(ax, cx, cy, rad=1.55, zorder=5):
    outer = Circle((cx, cy), rad, facecolor="#E0F2FE", edgecolor=BLUE, linewidth=1.05, zorder=zorder)
    nuc = Circle((cx - 0.25, cy + 0.1), rad * 0.48, facecolor="#93C5FD", edgecolor=NAVY, linewidth=0.75, zorder=zorder + 1)
    ax.add_patch(outer)
    ax.add_patch(nuc)
    # mRNA / surface dots
    dots = [(0.7, 0.55), (0.85, -0.35), (0.25, -0.85), (-0.85, -0.55)]
    for dx, dy in dots:
        ax.scatter([cx + dx], [cy + dy], s=6, color=TEAL, zorder=zorder + 2)


def main():
    fig, ax = plt.subplots(figsize=(10.8, 4.22), dpi=600)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39.0)
    ax.axis("off")

    # =========================================================================
    # PANEL A: ZERO-SHOT INPUTS & BOUNDED OOD SHIFT (x = 0.8 .. 21.8)
    # =========================================================================
    box(ax, 0.8, 2.0, 21.0, 36.6, fc=SLATE_BG, ec=NAVY, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 0.8, 36.15, 21.0, 2.45, "Inputs & Bounded OOD Shifts", "A", NAVY)

    # A1: Cell control + ontology
    box(ax, 1.55, 27.6, 19.5, 7.8, fc=WHITE, ec=SLATE_BD, lw=0.85, r=0.6, zorder=2)
    ax.text(2.1, 34.4, "Unperturbed Cell Context", color=NAVY, fontsize=6.6, fontweight="bold", va="center", zorder=4)
    draw_cell_icon(ax, 3.8, 30.8, rad=1.45, zorder=4)
    # Mini expression vector heatmap bar
    expr_vals = [0.15, 0.85, 0.45, 0.95, 0.20, 0.70, 0.35, 0.88]
    cmap_b = plt.cm.Blues
    for idx, val in enumerate(expr_vals):
        ax.add_patch(Rectangle((6.2 + idx * 0.95, 31.35), 0.88, 1.45,
                               facecolor=cmap_b(0.2 + 0.75 * val), edgecolor=WHITE, lw=0.3, zorder=4))
    ax.text(14.3, 32.05, r"$\mathbf{x}_{\mathrm{ctrl}}\!\to\!\mathbf{z}_{\mathrm{ctrl}}$", color=SLATE, fontsize=6.1, va="center", zorder=4)
    ax.text(6.2, 29.8, r"Cell Ontology $\mathbf{e}_{\mathrm{sem}}\in\mathbb{R}^{384}$", color=SLATE, fontsize=5.8, va="center", zorder=4)
    ax.text(6.2, 28.45, r"$\mathbf{c}_i = [\mathbf{z}_{\mathrm{ctrl},i};\,\mathbf{e}_{\mathrm{sem},i}]$  (train PCA)", color=BLUE, fontsize=5.7, va="center", zorder=4)

    # A2: Query Compound + Dose
    box(ax, 1.55, 19.2, 19.5, 7.6, fc=WHITE, ec=SLATE_BD, lw=0.85, r=0.6, zorder=2)
    ax.text(2.1, 25.85, "Query Compound & Dose", color=NAVY, fontsize=6.6, fontweight="bold", va="center", zorder=4)
    draw_benzene(ax, 3.8, 22.3, rad=1.35, col=NAVY, zorder=4)
    # Mini fingerprint bit-barcode
    bits = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1]
    for idx, b in enumerate(bits):
        ax.add_patch(Rectangle((6.3 + idx * 0.52, 22.75), 0.44, 1.35,
                               facecolor=NAVY if b else "#E2E8F0", edgecolor="none", zorder=4))
    ax.text(14.1, 23.4, r"$\mathbf{d}_i\in\mathbb{R}^{686}$", color=SLATE, fontsize=6.1, va="center", zorder=4)
    ax.text(6.3, 21.3, "512 Morgan + 167 MACCS + RDKit", color=SLATE, fontsize=5.6, va="center", zorder=4)
    ax.text(6.3, 20.0, r"+ $\log_{10}(\mathrm{dose}+1)$  (unseen scaffold)", color=AMBER, fontsize=5.6, va="center", zorder=4)

    # A3: Bounded OOD Shift Encoders (k-NN scatter + tanh curve)
    box(ax, 1.55, 5.1, 19.5, 13.3, fc="#F0F7FF", ec=BLUE_BD, lw=0.95, r=0.6, zorder=2)
    ax.text(2.1, 17.4, "Bounded OOD Shift Quantification", color=BLUE, fontsize=6.5, fontweight="bold", va="center", zorder=4)

    # Left mini-plot: 2D k-NN support manifold
    box(ax, 2.05, 9.6, 8.7, 6.9, fc=WHITE, ec=SLATE_BD, lw=0.6, r=0.35, zorder=3)
    rng = np.random.default_rng(7)
    cx_pts = 4.6 + rng.normal(0, 0.85, 14)
    cy_pts = 12.4 + rng.normal(0, 0.85, 14)
    ax.scatter(cx_pts, cy_pts, s=7, color=BLUE, alpha=0.55, zorder=4)
    # Query OOD star
    qx, qy = 9.4, 14.9
    ax.scatter([qx], [qy], s=34, marker="*", color=RED, edgecolor=WHITE, lw=0.3, zorder=6)
    for k_idx in [0, 3, 7]:
        ax.plot([cx_pts[k_idx], qx], [cy_pts[k_idx], qy], color=RED, lw=0.55, ls=":", alpha=0.8, zorder=5)
    ax.text(2.35, 15.85, "Train support", color=BLUE, fontsize=5.1, fontweight="bold", va="center", zorder=5)
    ax.text(7.55, 11.30, r"$k=8$ NN", color=SLATE, fontsize=5.1, va="center", zorder=5)
    ax.text(6.65, 10.25, r"$d_{\mathrm{cell}},\,d_{\mathrm{drug}}$", color=RED, fontsize=5.4, fontweight="bold", va="center", zorder=5)

    # Right mini-plot: tanh(0.5 ln(1 + z+)) saturation curve
    box(ax, 11.25, 9.6, 9.3, 6.9, fc=WHITE, ec=SLATE_BD, lw=0.6, r=0.35, zorder=3)
    ax.plot([12.1, 19.9], [10.8, 10.8], color=SLATE, lw=0.6, zorder=4)
    ax.plot([12.1, 12.1], [10.8, 15.6], color=SLATE, lw=0.6, zorder=4)
    ax.plot([12.1, 19.9], [15.05, 15.05], color=AMBER, lw=0.6, ls="--", zorder=4)
    z_grid = np.linspace(0, 10, 60)
    s_grid = np.tanh(0.5 * np.log1p(z_grid))
    ax.plot(12.1 + (z_grid / 10.0) * 7.6, 10.8 + s_grid * 4.25, color=BLUE, lw=1.45, zorder=5)
    ax.text(19.9, 15.45, "1.0", color=AMBER, fontsize=5.0, ha="right", va="center", zorder=5)
    ax.text(16.0, 10.12, r"IQR-scaled $z_+$", color=SLATE, fontsize=5.0, ha="center", va="center", zorder=5)
    ax.text(16.3, 12.45, r"$s_a\!\in\![0,1)$", color=BLUE, fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(11.3, 7.65, r"$s_{a,i} = \tanh(\frac{1}{2}\ln(1 + [(d_{a,i}-m_a)/q_a]_+))$",
            color=NAVY, fontsize=6.1, ha="center", va="center", zorder=4)
    ax.text(11.3, 5.95, "Prevents exponential interval blow-up on OOD cells",
            color=SLATE, fontsize=5.3, style="italic", ha="center", va="center", zorder=4)

    # Zero-shot inductive lock badge
    pill(ax, 1.55, 2.65, 19.5, 1.9, "Zero target/test controls accessed in training",
         fc="#DCFCE7", ec="#86EFAC", tc=GREEN, fs=5.7, bold=True, zorder=4)

    # =========================================================================
    # PANEL B: MODULE 1 — SHIFT-GATED FACTORIZED PREDICTOR (x = 24.4 .. 53.0, y = 16.0 .. 38.6)
    # =========================================================================
    box(ax, 24.4, 16.0, 28.6, 22.6, fc=BLUE_BG, ec=BLUE, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 24.4, 36.15, 28.6, 2.45, "Module 1: Shift-Gated Factorized Predictor", "B", BLUE)

    # 5-member ensemble stacked slabs visual (top-left of B)
    for k in [2, 1, 0]:
        off = k * 0.42
        box(ax, 25.3 + off, 27.9 + off, 12.8, 6.7,
            fc="#DBEAFE" if k > 0 else WHITE, ec=BLUE if k == 0 else BLUE_BD, lw=0.85, r=0.5, zorder=2 + (2 - k))
    ax.text(31.7, 33.90, "5-Member Deep Ensemble", color=NAVY, fontsize=6.15, fontweight="bold", ha="center", va="center", zorder=5)
    pill(ax, 25.75, 31.45, 4.35, 1.65, r"Cell $\mathbf{h}_c$", fc="#EFF6FF", ec=BLUE_BD, tc=NAVY, fs=5.6, zorder=5)
    pill(ax, 25.75, 28.65, 4.35, 1.65, r"Drug $\mathbf{h}_d$", fc="#FFFBEB", ec=AMBER_BD, tc="#92400E", fs=5.6, zorder=5)
    # FiLM circular node (planar zero-crossing routing matching Eq. 2)
    film_c = Circle((32.10, 30.92), 0.96, facecolor="#E0E7FF", edgecolor=BLUE, lw=0.9, zorder=5)
    ax.add_patch(film_c)
    ax.text(32.10, 30.92, "FiLM", color=NAVY, fontsize=5.2, fontweight="bold", ha="center", va="center", zorder=6)
    # 3 factorized heads (top: cell, mid: FiLM ctx, bottom: shared drug)
    pill(ax, 34.05, 32.18, 3.55, 1.15, r"$\boldsymbol{\delta}_{\mathrm{cell}}$", fc="#EFF6FF", ec=BLUE_BD, tc=NAVY, fs=5.6, zorder=5)
    pill(ax, 34.05, 30.35, 3.55, 1.15, r"$\boldsymbol{\delta}_{\mathrm{ctx}}$", fc="#FEF2F2", ec="#FCA5A5", tc=RED, fs=5.6, zorder=5)
    pill(ax, 34.05, 28.52, 3.55, 1.15, r"$\boldsymbol{\delta}_{\mathrm{shared}}$", fc="#F0FDFA", ec=TEAL_BD, tc=TEAL, fs=5.35, zorder=5)
    arrow(ax, 30.10, 32.72, 34.00, 32.72, col=BLUE, lw=0.85, zorder=6)
    arrow(ax, 30.10, 31.80, 31.22, 31.32, col=BLUE, lw=0.80, zorder=6)
    arrow(ax, 30.10, 29.98, 31.22, 30.52, col=AMBER, lw=0.80, zorder=6)
    arrow(ax, 30.10, 29.10, 34.00, 29.10, col=TEAL, lw=0.85, zorder=6)
    arrow(ax, 33.06, 30.92, 34.00, 30.92, col=NAVY, lw=0.85, zorder=6)

    # Right of B: Mini Exponential Shift-Gate Decay Plot
    box(ax, 39.6, 27.6, 12.6, 7.8, fc=WHITE, ec=BLUE_BD, lw=0.8, r=0.5, zorder=3)
    ax.text(45.9, 34.55, "Learned Shift-Gate Decay", color=BLUE, fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.plot([40.6, 51.3], [29.0, 29.0], color=SLATE, lw=0.65, zorder=4)
    ax.plot([40.6, 40.6], [29.0, 33.5], color=SLATE, lw=0.65, zorder=4)
    sg_x = np.linspace(0, 1, 50)
    g_sh = np.exp(-0.45 * 2.2 * sg_x)
    g_ctx = np.exp(-2.8 * sg_x)
    ax.plot(40.6 + sg_x * 10.4, 29.0 + g_sh * 4.2, color=TEAL, lw=1.35, ls="--", zorder=5)
    ax.plot(40.6 + sg_x * 10.4, 29.0 + g_ctx * 4.2, color=BLUE, lw=1.45, zorder=5)
    ax.text(49.2, 32.15, r"$g_{\mathrm{sh}}$", color=TEAL, fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(43.0, 29.75, r"$g_{\mathrm{ctx}}$", color=BLUE, fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(46.0, 28.25, r"OOD shift $s_{\mathrm{cell}}, s_{\mathrm{drug}}\!\to\!1$", color=SLATE, fontsize=5.1, ha="center", va="center", zorder=5)
    arrow(ax, 38.4, 31.1, 39.55, 31.1, col=BLUE, lw=0.95, zorder=6)

    # Bottom row of B: Expression-support + Heteroscedastic + Conservative Fallback
    box(ax, 25.3, 21.3, 15.8, 5.4, fc=WHITE, ec=SLATE_BD, lw=0.8, r=0.5, zorder=3)
    ax.text(33.2, 25.7, "Expression-Support Modulation", color=NAVY, fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(33.2, 23.85, r"$\boldsymbol{\mu}^{(m)} = \tilde{\boldsymbol{\mu}}^{(m)}\!\odot\!\exp(\mathrm{clip}(\alpha_s\log\frac{\mathbf{x}_{\mathrm{ctrl}}+\epsilon}{\bar{\mathbf{x}}_{\mathrm{tr}}+\epsilon}))$",
            color=SLATE, fontsize=5.4, ha="center", va="center", zorder=5)
    ax.text(33.2, 22.15, r"+ Heteroscedastic $\log\mathbf{v}^{(m)} \Rightarrow (\hat{\boldsymbol{\mu}}_{\mathrm{nn}}, \hat{\boldsymbol{\sigma}}_{\mathrm{ens}})$",
            color=BLUE, fontsize=5.5, ha="center", va="center", zorder=5)

    # Conservative Fallback Mixer
    box(ax, 42.1, 17.0, 10.1, 9.7, fc="#EFF6FF", ec=BLUE, lw=0.95, r=0.55, zorder=3)
    ax.text(47.15, 25.65, "Val-Only Fallback", color=NAVY, fontsize=6.1, fontweight="bold", ha="center", va="center", zorder=5)
    mix_c = Circle((47.15, 22.65), 1.15, facecolor=WHITE, edgecolor=BLUE, lw=1.0, zorder=5)
    ax.add_patch(mix_c)
    ax.text(47.15, 22.65, r"$\oplus$", color=BLUE, fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(47.15, 20.15, r"$(1\!-\!w_i)\hat{\boldsymbol{\mu}}_{\mathrm{nn}} + w_i\mathbf{a}_i$", color=NAVY, fontsize=5.7, ha="center", va="center", zorder=5)
    ax.text(47.15, 18.2, r"$w_i=\gamma_{\mathrm{fb}}(0.2+0.8 s_{\mathrm{joint}})$", color=SLATE, fontsize=5.2, ha="center", va="center", zorder=5)

    # Composite Loss strip (bottom-left of B)
    pill(ax, 25.3, 17.0, 15.8, 3.3,
         r"Loss: $0.65\mathcal{L}_{\mathrm{MSE}} + 0.35\mathcal{L}_{\mathrm{NLL}} + 0.04\mathcal{L}_{\mathrm{rec}}$" + "\n(train shift jitter " + r"$\mathcal{U}[0,0.08]$)",
         fc=WHITE, ec=SLATE_BD, tc=SLATE, fs=5.4, bold=False, zorder=4)

    arrow(ax, 33.2, 27.6, 33.2, 26.75, col=BLUE, lw=0.95, zorder=6)
    arrow(ax, 41.1, 23.6, 42.05, 23.6, col=BLUE, lw=1.0, zorder=6)

    # =========================================================================
    # PANEL C: MODULE 2 — TRAIN-ONLY CROSS-FIT RELIABILITY (x = 24.4 .. 53.0, y = 2.0 .. 14.7)
    # =========================================================================
    box(ax, 24.4, 2.0, 28.6, 12.7, fc=TEAL_BG, ec=TEAL, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 24.4, 12.25, 28.6, 2.45, "Module 2: Train-Only Cross-Fit Reliability", "C", TEAL)

    # Visual 5-fold Drug CV + LOCO matrix block (left side of C)
    box(ax, 25.3, 2.9, 11.4, 8.6, fc=WHITE, ec=TEAL_BD, lw=0.8, r=0.5, zorder=3)
    ax.text(31.0, 10.65, "Train-Only OOF Matrix", color=TEAL, fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(31.0, 9.5, "5-Fold Drug + LOCO Cell", color=SLATE, fontsize=5.2, ha="center", va="center", zorder=5)
    for row in range(5):
        for col in range(5):
            is_oof = (row == col)
            ax.add_patch(Rectangle(
                (26.15 + col * 1.92, 7.65 - row * 0.92), 1.72, 0.72,
                facecolor=AMBER if is_oof else "#CCFBF1",
                edgecolor=WHITE, lw=0.35, zorder=4
            ))
    ax.text(28.5, 3.45, "■ Train", color=TEAL, fontsize=5.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(33.4, 3.45, "■ OOF Err", color=AMBER, fontsize=5.0, fontweight="bold", ha="center", va="center", zorder=5)

    # Right side of C: Anchor + Ridge Reliability Head
    box(ax, 37.8, 7.65, 14.3, 3.85, fc=WHITE, ec=TEAL_BD, lw=0.8, r=0.45, zorder=3)
    ax.text(44.95, 10.4, "Regularized Chemical Operator", color=NAVY, fontsize=5.9, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(44.95, 8.8, r"LOCO trust anchor $\hat{\boldsymbol{\mu}}_{\mathrm{anc}}\!\to\!\mathbf{a}_i$ (to Module 1)", color=TEAL, fontsize=5.3, ha="center", va="center", zorder=5)

    box(ax, 37.8, 2.9, 14.3, 4.1, fc=WHITE, ec=TEAL_BD, lw=0.8, r=0.45, zorder=3)
    ax.text(44.95, 5.9, "9 Operator Diagnostics + k-NN OOF", color=NAVY, fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(44.95, 4.15, r"Ridge ($\alpha\!=\!15$) $\Rightarrow \hat{r}_{\mathrm{cf},i}\approx\log\mathrm{RMSE}_i$", color=TEAL, fontsize=5.6, ha="center", va="center", zorder=5)

    arrow(ax, 36.7, 9.2, 37.75, 9.2, col=TEAL, lw=0.95, zorder=6)
    arrow(ax, 36.7, 5.2, 37.75, 5.2, col=TEAL, lw=0.95, zorder=6)

    # Clean upward arrow from Module 2 Anchor to Module 1 Fallback
    arrow(ax, 47.15, 11.5, 47.15, 16.95, col=TEAL, lw=1.25, zorder=7)
    ax.text(49.55, 15.32, r"$\hat{\boldsymbol{\mu}}_{\mathrm{anc}}$", color=TEAL, fontsize=6.4, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none"), zorder=8)

    # =========================================================================
    # PANEL D: MODULE 3 — CONVEX MONOTONE CALIBRATOR (x = 55.8 .. 78.6, y = 19.6 .. 38.6)
    # =========================================================================
    box(ax, 55.8, 19.6, 22.8, 19.0, fc=AMBER_BG, ec=AMBER, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 55.8, 36.15, 22.8, 2.45, "Module 3: Monotone Calibrator", "D", AMBER)

    # Top-left visual: Convex combination bar (1-λ) vs λ
    box(ax, 56.6, 29.0, 11.6, 6.4, fc=WHITE, ec=AMBER_BD, lw=0.8, r=0.45, zorder=3)
    ax.text(62.4, 34.4, r"Exact Convex Mix ($\lambda\in[0,1]$)", color=NAVY, fontsize=5.7, fontweight="bold", ha="center", va="center", zorder=5)
    # Stacked horizontal bar
    ax.add_patch(Rectangle((57.3, 31.35), 6.2, 1.85, facecolor="#93C5FD", edgecolor=WHITE, lw=0.5, zorder=4))
    ax.add_patch(Rectangle((63.5, 31.35), 4.0, 1.85, facecolor="#5EEAD4", edgecolor=WHITE, lw=0.5, zorder=4))
    ax.text(60.4, 32.27, r"$(1\!-\!\lambda)\log\bar{\sigma}_{\mathrm{ens}}$", color=NAVY, fontsize=5.3, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(65.5, 32.27, r"$\lambda \hat{r}_{\mathrm{cf}}$", color="#115E59", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(62.4, 30.05, r"Scale temp. $\tau \in [0.60, 1.05]$", color=SLATE, fontsize=5.3, ha="center", va="center", zorder=5)

    # Top-right visual: Monotone non-decreasing shift inflation curve
    box(ax, 68.8, 29.0, 9.0, 6.4, fc=WHITE, ec=AMBER_BD, lw=0.8, r=0.45, zorder=3)
    ax.text(73.3, 34.4, r"$b_{\mathrm{cell}}, b_{\mathrm{drug}} \geq 0$", color=AMBER, fontsize=5.55, fontweight="bold", ha="center", va="center", zorder=5)
    ax.plot([69.7, 76.9], [30.1, 30.1], color=SLATE, lw=0.6, zorder=4)
    ax.plot([69.7, 69.7], [30.1, 33.4], color=SLATE, lw=0.6, zorder=4)
    mx = np.linspace(0, 1, 30)
    ax.plot(69.7 + mx * 7.0, 30.5 + (0.6 * mx + 0.4 * mx**1.6) * 2.55, color=AMBER, lw=1.45, zorder=5)
    ax.fill_between(69.7 + mx * 7.0, 30.1, 30.5 + (0.6 * mx + 0.4 * mx**1.6) * 2.55, color="#FEF3C7", alpha=0.65, zorder=4)
    ax.text(73.3, 29.55, "Monotone shift", color=SLATE, fontsize=4.9, ha="center", va="center", zorder=5)

    # Formula box
    box(ax, 56.6, 23.6, 21.2, 4.7, fc=WHITE, ec=AMBER_BD, lw=0.8, r=0.45, zorder=3)
    ax.text(67.2, 26.85, r"$\log\tilde{\sigma}_i = b_0 + \tau[(1\!-\!\lambda)\log\bar{\sigma}_{\mathrm{ens},i} + \lambda\hat{r}_{\mathrm{cf},i}] + b_{\mathrm{cell}} s_{\mathrm{cell},i} + b_{\mathrm{drug}} s_{\mathrm{drug},i}$",
            color=NAVY, fontsize=4.85, ha="center", va="center", zorder=5)
    ax.text(67.2, 24.8, r"$\hat{\sigma}_{i,g} = (\hat{\sigma}_{\mathrm{ens},i,g}/\bar{\sigma}_{\mathrm{ens},i})\exp(\log\tilde{\sigma}_i)$",
            color=SLATE, fontsize=5.55, ha="center", va="center", zorder=5)

    # Optimization footer pill
    pill(ax, 56.6, 20.45, 21.2, 2.35,
         r"Val-only exact float64 L-BFGS-B  ($\mathrm{IS}_{90} + \mathrm{CRPS} + \mathrm{Guard}$)",
         fc="#FEF3C7", ec=AMBER_BD, tc="#92400E", fs=5.45, bold=True, zorder=4)

    # =========================================================================
    # PANEL E: VAL-ONLY LOW-RANK RESIDUAL COVARIANCE (x = 55.8 .. 78.6, y = 2.0 .. 17.5)
    # =========================================================================
    box(ax, 55.8, 2.0, 22.8, 15.5, fc=PURPLE_BG, ec=PURPLE, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 55.8, 15.05, 22.8, 2.45, "Val-Only Low-Rank Covariance", "E", PURPLE)

    # Matrix decomposition schematic: R_rho = D_rho + rho * L_K * L_K^T
    box(ax, 56.6, 7.6, 21.2, 6.75, fc=WHITE, ec=PURPLE_BD, lw=0.8, r=0.45, zorder=3)
    # 1) R_rho square (5x5 synthetic correlation heatmap)
    rx0, ry0, rsz = 57.35, 8.95, 3.85
    cell_s = rsz / 5.0
    corr_pat = np.array([
        [1.0, 0.55, 0.45, 0.15, 0.10],
        [0.55, 1.0, 0.50, 0.20, 0.12],
        [0.45, 0.50, 1.0, 0.22, 0.15],
        [0.15, 0.20, 0.22, 1.0, 0.60],
        [0.10, 0.12, 0.15, 0.60, 1.0],
    ])
    cmap_p = plt.cm.Purples
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((rx0 + c * cell_s, ry0 + (4 - r) * cell_s), cell_s, cell_s,
                                   facecolor=cmap_p(0.15 + 0.78 * corr_pat[r, c]), edgecolor=WHITE, lw=0.25, zorder=4))
    ax.add_patch(Rectangle((rx0, ry0), rsz, rsz, facecolor="none", edgecolor=PURPLE, lw=0.75, zorder=5))
    ax.text(rx0 + rsz / 2, 8.2, r"$\hat{\mathbf{R}}_\rho$ ($G\!\times\!G$)", color=PURPLE, fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(62.05, 10.9, "=", color=NAVY, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=5)

    # 2) D_rho diagonal square
    dx0, dy0 = 62.9, 8.95
    ax.add_patch(Rectangle((dx0, dy0), rsz, rsz, facecolor="#FAF5FF", edgecolor=PURPLE, lw=0.75, zorder=4))
    for d in range(5):
        ax.add_patch(Rectangle((dx0 + d * cell_s, dy0 + (4 - d) * cell_s), cell_s, cell_s,
                               facecolor=PURPLE, edgecolor=WHITE, lw=0.25, zorder=5))
    ax.text(dx0 + rsz / 2, 8.2, r"$\mathbf{D}_\rho$ (diag)", color=SLATE, fontsize=5.4, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(67.95, 10.9, r"$+\,\rho$", color=NAVY, fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=5)

    # 3) Tall slim L_K (G x 64)
    lx0, ly0 = 69.3, 8.95
    ax.add_patch(Rectangle((lx0, ly0), 1.35, rsz, facecolor="#A78BFA", edgecolor=PURPLE, lw=0.75, zorder=4))
    for k in range(4):
        ax.plot([lx0, lx0 + 1.35], [ly0 + (k + 1) * rsz / 5, ly0 + (k + 1) * rsz / 5], color=WHITE, lw=0.3, zorder=5)
    ax.text(lx0 + 0.68, 8.2, r"$\mathbf{L}_K$", color=PURPLE, fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=5)

    # 4) Wide slim L_K^T (64 x G)
    tx0, ty0 = 70.95, 11.45
    ax.add_patch(Rectangle((tx0, ty0), 3.65, 1.35, facecolor="#C4B5FD", edgecolor=PURPLE, lw=0.75, zorder=4))
    for k in range(4):
        ax.plot([tx0 + (k + 1) * 3.65 / 5, tx0 + (k + 1) * 3.65 / 5], [ty0, ty0 + 1.35], color=WHITE, lw=0.3, zorder=5)
    ax.text(tx0 + 1.82, 10.55, r"$\mathbf{L}_K^\top$ ($K\!=\!64$)", color=PURPLE, fontsize=5.3, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(76.15, 9.35, "5-fold\nval CV\n(256 w)", color=SLATE, fontsize=4.85, ha="center", va="center", zorder=5)
    ax.text(67.2, 13.65, r"Truncated SVD of validation residuals $\tilde{\mathbf{Z}}_{\mathrm{va}}$", color=NAVY, fontsize=5.6, fontweight="bold", ha="center", va="center", zorder=5)

    # Formula + Single-gene invariance badge
    ax.text(67.2, 6.2, r"$\hat{\sigma}_{S,\mathrm{cov},i} = \sqrt{(\mathbf{w}\odot\hat{\boldsymbol{\sigma}}_i)^\top \hat{\mathbf{R}}_\rho (\mathbf{w}\odot\hat{\boldsymbol{\sigma}}_i)}$   in $O(GK)$",
            color=NAVY, fontsize=5.55, ha="center", va="center", zorder=5)
    pill(ax, 56.6, 2.85, 21.2, 2.25,
         r"Exact single-gene invariance: $\mathrm{diag}(\hat{\mathbf{R}}_\rho)\equiv\mathbf{1}_G$",
         fc="#EDE9FE", ec=PURPLE_BD, tc=PURPLE, fs=5.55, bold=True, zorder=4)

    # =========================================================================
    # PANEL F: RISK-CONTROLLED OUTPUTS & LN SCREENING (x = 81.4 .. 99.2, y = 2.0 .. 38.6)
    # =========================================================================
    box(ax, 81.4, 2.0, 17.8, 36.6, fc=SLATE_BG, ec=NAVY, lw=1.15, r=0.9, zorder=1)
    panel_header(ax, 81.4, 36.15, 17.8, 2.45, "Risk-Controlled Outputs", "F", NAVY)

    # F1: Gene-level 90% calibrated intervals mini-plot
    box(ax, 82.15, 22.8, 16.3, 12.6, fc=WHITE, ec=SLATE_BD, lw=0.85, r=0.55, zorder=2)
    ax.text(90.3, 34.4, "1. Gene-Level Readouts", color=NAVY, fontsize=6.2, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(90.3, 33.0, r"$\hat{\boldsymbol{\mu}}_i \pm z_{0.90}\hat{\boldsymbol{\sigma}}_i$  (90% Intervals)", color=BLUE, fontsize=5.6, ha="center", va="center", zorder=4)
    # Mini interval plot
    ax.plot([83.3, 97.4], [25.6, 25.6], color=SLATE, lw=0.6, zorder=4)
    ax.plot([83.3, 97.4], [28.7, 28.7], color=SLATE_BD, lw=0.55, ls=":", zorder=3)
    gx = np.linspace(84.4, 96.2, 6)
    gmu = np.array([29.8, 27.2, 30.6, 28.0, 26.8, 30.2])
    gerr = np.array([1.2, 1.0, 1.5, 1.1, 1.3, 1.6])
    gtrue = np.array([30.2, 26.8, 31.1, 28.3, 27.2, 29.7])
    for xi, mi, ei, ti in zip(gx, gmu, gerr, gtrue):
        ax.plot([xi, xi], [mi - ei, mi + ei], color=BLUE, lw=1.35, zorder=5)
        ax.plot([xi - 0.35, xi + 0.35], [mi - ei, mi - ei], color=BLUE, lw=0.9, zorder=5)
        ax.plot([xi - 0.35, xi + 0.35], [mi + ei, mi + ei], color=BLUE, lw=0.9, zorder=5)
        ax.scatter([xi], [mi], s=12, color=BLUE, zorder=6)
        ax.scatter([xi], [ti], s=14, marker="D", facecolor=WHITE, edgecolor=AMBER, lw=0.8, zorder=7)
    ax.text(87.3, 24.15, "● Pred ± 90% CI", color=BLUE, fontsize=5.1, ha="center", va="center", zorder=5)
    ax.text(94.1, 24.15, "◇ True", color=AMBER, fontsize=5.1, fontweight="bold", ha="center", va="center", zorder=5)

    # F2: Pathway / LN Pre-Hoc Risk Tiers visual
    box(ax, 82.15, 5.2, 16.3, 16.6, fc=WHITE, ec=SLATE_BD, lw=0.85, r=0.55, zorder=2)
    ax.text(90.3, 20.8, "2. Pathway & LN Tiers", color=NAVY, fontsize=6.2, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(90.3, 19.3, r"$\hat{S}_i=-\mathbf{w}^\top\hat{\boldsymbol{\mu}}_i,\;\hat{\sigma}_{S,\mathrm{cov},i}$", color=PURPLE, fontsize=5.65, ha="center", va="center", zorder=4)

    # 3 colored tier bars (visual traffic-light hierarchy)
    # Tier 1
    box(ax, 82.9, 14.55, 14.8, 3.35, fc="#DCFCE7", ec="#86EFAC", lw=0.75, r=0.4, zorder=3)
    ax.text(83.5, 16.85, "Tier 1 (≤50%)  ACCEPT", color=GREEN, fontsize=5.55, fontweight="bold", va="center", zorder=5)
    ax.text(83.5, 15.35, "TPCA-1, PRT-062607, Tacalcitol", color=SLATE, fontsize=5.0, va="center", zorder=5)
    # Tier 2
    box(ax, 82.9, 10.65, 14.8, 3.25, fc="#FEF3C7", ec="#FCD34D", lw=0.75, r=0.4, zorder=3)
    ax.text(83.5, 12.9, "Tier 2 (50–70%)  CAUTIOUS", color="#B45309", fontsize=5.45, fontweight="bold", va="center", zorder=5)
    ax.text(83.5, 11.45, "IKK Inhib. VII, Dasatinib", color=SLATE, fontsize=5.0, va="center", zorder=5)
    # Threshold dashed divider
    ax.plot([82.9, 95.5], [10.0, 10.0], color=RED, lw=0.8, ls="--", zorder=5)
    ax.text(97.6, 10.0, r"$\tau_{70}$", color=RED, fontsize=5.2, fontweight="bold", ha="right", va="center", zorder=6)
    # Tier 3 Abstain
    box(ax, 82.9, 6.0, 14.8, 3.35, fc="#FEE2E2", ec="#FCA5A5", lw=0.75, r=0.4, zorder=3)
    ax.text(83.5, 8.3, "Tier 3 (>70%)  ABSTAIN", color=RED, fontsize=5.55, fontweight="bold", va="center", zorder=5)
    ax.text(83.5, 6.85, "Pan-HDAC / HSP90 (high risk)", color="#991B1B", fontsize=5.0, va="center", zorder=5)

    # Bottom LN validation badge
    pill(ax, 82.15, 2.65, 16.3, 1.9, "Non-circular GSE200306 + GSE294965",
         fc="#DCFCE7", ec="#86EFAC", tc=GREEN, fs=5.35, bold=True, zorder=4)

    # =========================================================================
    # INTER-PANEL ROUTING ARROWS (STRICTLY COLLISION-FREE CHANNELS)
    # =========================================================================
    # A -> B (Cell & Drug inputs into Module 1)
    arrow(ax, 21.8, 31.2, 24.35, 31.2, col=NAVY, lw=1.35)
    arrow(ax, 21.8, 22.8, 24.35, 22.8, col=NAVY, lw=1.35)
    # A -> C (Train inputs into Module 2)
    ax.plot([23.0, 23.0], [22.8, 8.5], color=TEAL, lw=1.15, zorder=5)
    arrow(ax, 23.0, 8.5, 24.35, 8.5, col=TEAL, lw=1.2)

    # Bottom Shift Bus: A3 (s_cell, s_drug) -> Module 1 & Module 3
    ax.plot([11.3, 11.3], [2.0, 0.7], color=BLUE, lw=1.25, zorder=5)
    ax.plot([11.3, 54.65], [0.7, 0.7], color=BLUE, lw=1.25, zorder=5)
    # Tap upward to Module 1 (via x=23.45)
    ax.plot([23.45, 23.45], [0.7, 19.0], color=BLUE, lw=1.05, ls="--", zorder=5)
    arrow(ax, 23.45, 19.0, 24.35, 19.0, col=BLUE, lw=1.05, ls="--")
    # Continue bus cleanly up channel x=54.65 into Module 3 (y=22.4)
    ax.plot([54.65, 54.65], [0.7, 22.4], color=BLUE, lw=1.25, zorder=5)
    arrow(ax, 54.65, 22.4, 55.75, 22.4, col=BLUE, lw=1.25)
    ax.text(35.0, 0.72, r"Bounded shifts $s_{\mathrm{cell}}, s_{\mathrm{drug}} \in [0,1)$  (gates & monotone calibrator)",
            color=BLUE, fontsize=5.8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none"), zorder=8)

    # Module 1 -> Module 3 (top channel: μ̂, σ_ens)
    arrow(ax, 53.0, 31.8, 55.75, 31.8, col=BLUE, lw=1.35)
    ax.text(54.38, 33.4, r"$\hat{\boldsymbol{\mu}}, \hat{\boldsymbol{\sigma}}_{\mathrm{ens}}$",
            color=BLUE, fontsize=6.0, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.1", fc=WHITE, ec="none"), zorder=8)

    # Module 2 -> Module 3 (mid channel: r̂_cf, routed cleanly at x=53.70 to y=26.6)
    ax.plot([53.0, 53.70], [5.0, 5.0], color=TEAL, lw=1.25, zorder=5)
    ax.plot([53.70, 53.70], [5.0, 26.6], color=TEAL, lw=1.25, zorder=5)
    arrow(ax, 53.70, 26.6, 55.75, 26.6, col=TEAL, lw=1.25)
    ax.text(53.70, 15.8, r"$\hat{r}_{\mathrm{cf}}$", color=TEAL, fontsize=6.2, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.10", fc=WHITE, ec="none"), zorder=8)

    # Module 3 -> Low-Rank Covariance (vertical arrow σ̂_i,g)
    arrow(ax, 67.2, 19.6, 67.2, 17.55, col=PURPLE, lw=1.35)
    ax.text(69.5, 18.58, r"$\hat{\sigma}_{i,g}$", color=PURPLE, fontsize=6.3, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.1", fc=WHITE, ec="none"), zorder=8)

    # Module 3 -> Output F1 (gene-level)
    arrow(ax, 78.6, 29.0, 81.35, 29.0, col=AMBER, lw=1.35)
    ax.text(79.98, 30.65, r"$\hat{\boldsymbol{\mu}},\hat{\boldsymbol{\sigma}}$", color=AMBER, fontsize=6.0, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.1", fc=WHITE, ec="none"), zorder=8)

    # Low-Rank Cov -> Output F2 (pathway-level)
    arrow(ax, 78.6, 11.2, 81.35, 11.2, col=PURPLE, lw=1.35)
    ax.text(79.98, 12.95, r"$\hat{S},\hat{\sigma}_{S,\mathrm{cov}}$", color=PURPLE, fontsize=5.8, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.1", fc=WHITE, ec="none"), zorder=8)

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    out_png = os.path.join(OUT_DIR, "fig1_architecture.png")
    fig.savefig(out_png, dpi=600, facecolor=WHITE, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    from PIL import Image
    with Image.open(out_png) as img:
        rgb = img.convert("RGB")
        rgb.save(out_png, format="PNG", dpi=(600, 600), optimize=True)
    print("Saved 600 DPI RGB PNG:", out_png)


if __name__ == "__main__":
    main()
