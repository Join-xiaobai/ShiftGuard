#!/usr/bin/env python3
"""Render Figure 4 (full-width 3-panel 600 DPI RGB PNG) from audited JSONs.

Panel A: Pre-hoc LN risk tier stratification of primary-immune proxy-Oracle MAE.
Panel B: Seed-deduplicated 25,000-bootstrap double_ood Pathway Winkler IS90
         (Diagonal vs Low-Rank Covariance K=64 across all 7 LN signatures).
Panel C: Progressive SLE glomerular-niche spatial shift stress test (alpha 0..2.0).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDITS = ROOT / "audits"
OUT_EN = ROOT / "paper_en" / "fig4_ln_case_study.png"
OUT_ZH = ROOT / "paper_zh" / "fig4_ln_case_study.png"
TEX_BIN = os.environ.get("TEX_BIN", "")


def main() -> None:
    ln_b = json.load((AUDITS / "stage3_ln_case_study" / "stage3_ln_case_study_bundle.json").open())
    a1 = json.load((AUDITS / "route_a_upgrade" / "a1_s7_dedup_bootstrap_25k.json").open())
    ln_str = json.load((AUDITS / "stage3_ln_case_study" / "stage3_ln_disease_shift_stress.json").open())

    # Panel A data
    ds_ln = ln_b["drug_screening_summary"]
    rows_4a = ["idx tier mye b"]
    for idx, (tk, lbl) in enumerate(
        [("Tier1_HighConf", "Tier1"), ("Tier2_Moderate", "Tier2"), ("Tier3_Abstained", "Tier3")], 1
    ):
        mt = ds_ln["Myeloid"]["tier_stats"][tk]["mean_oracle_comp_err"]
        bt = ds_ln["B_cells"]["tier_stats"][tk]["mean_oracle_comp_err"]
        rows_4a.append(f"{idx} {lbl} {mt:.4f} {bt:.4f}")

    # Panel B data (deduplicated double_ood from a1_s7_dedup_bootstrap_25k.json)
    sigs = [
        ("Spatial_Myeloid_SLE", "Sp-Mye"),
        ("Spatial_Myeloid_GlomNiche_SLE", "Sp-Glom"),
        ("Spatial_B_Plasma_SLE", "Sp-B"),
        ("Clinical_Glom_Active_LN", "Cl-GlmA"),
        ("Clinical_Glom_Refractory_NR2", "Cl-NR2"),
        ("Clinical_Glom_Remission_CR2_CR1", "Cl-Rem"),
        ("Clinical_TI_Active_LN", "Cl-TIA"),
    ]
    rows_4b = ["idx sig diag cov"]
    pct_mye = pct_tia = 0.0
    for idx, (sk, sl) in enumerate(sigs, 1):
        r = a1["per_eval"][f"double_ood::{sk}"]
        rows_4b.append(f"{idx} {sl} {r['diag_is90']:.4f} {r['lr_is90']:.4f}")
        if sl == "Sp-Mye":
            pct_mye = r["is90_pct_change"]
        elif sl == "Cl-TIA":
            pct_tia = r["is90_pct_change"]

    # Panel C data
    c_fg = ln_str["variants"]["full"]["curves"]["SLE_GlomerularNiche_LineageMatched"]
    c_fw = ln_str["variants"]["full"]["curves"]["SLE_WholeKidney_LineageMatched"]
    c_ng = ln_str["variants"]["no_shift_cal"]["curves"]["SLE_GlomerularNiche_LineageMatched"]
    rows_4c = ["alpha fg fw ng"]
    for fg, fw, ng in zip(c_fg, c_fw, c_ng):
        rows_4c.append(
            f"{fg['alpha']:.2f} {100.0 * fg['abstain_rate_at_healthy_tau70']:.2f} "
            f"{100.0 * fw['abstain_rate_at_healthy_tau70']:.2f} {100.0 * ng['abstain_rate_at_healthy_tau70']:.2f}"
        )

    tex_src = r"""
\documentclass[border=4pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{navy}{HTML}{1F3A68}
\definecolor{tealbar}{HTML}{1E8E72}
\definecolor{orangebar}{HTML}{DE7B2C}
\definecolor{crimson}{HTML}{B92B27}

\begin{document}
\begin{tikzpicture}
% Panel A
\begin{axis}[
    name=axA,
    width=6.0cm, height=5.0cm,
    ybar=3pt, bar width=11pt,
    ymin=0, ymax=0.72,
    ylabel={Proxy-Oracle LN Reversal MAE ($\downarrow$)},
    ylabel style={font=\small\bfseries},
    title={\textbf{(A)} Pre-Hoc LN Risk Tiers},
    title style={font=\small, yshift=1pt},
    xtick={1,2,3},
    xticklabels={Tier 1\\(High), Tier 2\\(Mod.), Tier 3\\(Abstain)},
    x tick label style={align=center, font=\footnotesize},
    ytick={0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7},
    y tick label style={font=\footnotesize},
    ymajorgrids=true, grid style={dashed, gray!35},
    enlarge x limits=0.24,
    nodes near coords,
    every node near coord/.append style={font=\scriptsize, /pgf/number format/fixed, /pgf/number format/fixed zerofill, /pgf/number format/precision=2, yshift=1pt},
    legend style={at={(0.05,0.96)}, anchor=north west, font=\footnotesize, draw=gray!50, fill=white, fill opacity=0.95},
]
\addplot[fill=navy, draw=navy!80!black] table[x=idx, y=mye] {fig4a.dat};
\addplot[fill=tealbar, draw=tealbar!80!black] table[x=idx, y=b] {fig4a.dat};
\legend{Myeloid ($4.08\times$), B cells ($2.28\times$)}
\node[navy, font=\scriptsize] at (axis cs:2.0,0.445) {$p=8.1\times 10^{-10}$};
\end{axis}

% Panel B
\begin{axis}[
    name=axB,
    at={(axA.east)}, anchor=west, xshift=1.45cm,
    width=6.9cm, height=5.0cm,
    ybar=1.6pt, bar width=5.6pt,
    ymin=0, ymax=7.15,
    ylabel={Pathway Winkler IS90 ($\downarrow$)},
    ylabel style={font=\small\bfseries},
    title={\textbf{(B)} Low-Rank Cov.\ (\texttt{double\_ood}, 7/7 Holm)},
    title style={font=\small, yshift=1pt},
    xtick=data,
    xticklabels={Sp-Mye, Sp-Glom, Sp-B, Cl-GlmA, Cl-NR2, Cl-Rem, Cl-TIA},
    x tick label style={rotate=32, anchor=east, font=\footnotesize},
    ytick={0, 1, 2, 3, 4, 5, 6},
    y tick label style={font=\footnotesize},
    ymajorgrids=true, grid style={dashed, gray!35},
    enlarge x limits=0.10,
    legend style={at={(0.48,0.98)}, anchor=north, font=\scriptsize\bfseries, draw=gray!50, fill=white, fill opacity=0.95},
]
\addplot[fill=orangebar, draw=orangebar!80!black] table[x=idx, y=diag] {fig4b.dat};
\addplot[fill=navy, draw=navy!80!black] table[x=idx, y=cov] {fig4b.dat};
\legend{Diagonal Prop., +Low-Rank Cov ($K{=}64$)}
\node[navy, font=\scriptsize\bfseries, anchor=south west, inner sep=1pt] at (axis cs:0.68,4.05) {$-24.5\%$};
\node[navy, font=\scriptsize\bfseries, anchor=south east, inner sep=1pt] at (axis cs:7.32,4.52) {$-33.8\%$};
\end{axis}

% Panel C
\begin{axis}[
    name=axC,
    at={(axB.east)}, anchor=west, xshift=1.45cm,
    width=6.0cm, height=5.0cm,
    ymin=23.5, ymax=59.5,
    xlabel={SLE Spatial Shift Severity $\alpha$},
    xlabel style={font=\small\bfseries},
    ylabel={Abstention Rate at $\tau_{70}$ (\%)},
    ylabel style={font=\small\bfseries},
    title={\textbf{(C)} Disease-Shift Stress Test},
    title style={font=\small, yshift=1pt},
    xtick={0, 0.5, 1, 1.5, 2},
    x tick label style={font=\footnotesize},
    ytick={25, 30, 35, 40, 45, 50, 55},
    y tick label style={font=\footnotesize},
    ymajorgrids=true, grid style={dashed, gray!35},
    enlarge x limits=0.06,
    legend style={at={(0.05,0.96)}, anchor=north west, font=\scriptsize\bfseries, draw=gray!50, fill=white, fill opacity=0.95},
]
\addplot[color=navy, line width=1.4pt, mark=*, mark size=2.1pt] table[x=alpha, y=fg] {fig4c.dat};
\addplot[color=tealbar, dashed, line width=1.3pt, mark=square*, mark size=1.8pt] table[x=alpha, y=fw] {fig4c.dat};
\addplot[color=crimson, densely dotted, line width=1.3pt, mark=triangle*, mark size=2.2pt] table[x=alpha, y=ng] {fig4c.dat};
\legend{ShiftGuard (Glom), ShiftGuard (Whole), No Shift Cal (Glom)}
\end{axis}
\end{tikzpicture}
\end{document}
"""
    assert abs(pct_mye - (-24.51)) < 0.1 and abs(pct_tia - (-33.83)) < 0.1

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "fig4a.dat").write_text("\n".join(rows_4a) + "\n")
        (tdp / "fig4b.dat").write_text("\n".join(rows_4b) + "\n")
        (tdp / "fig4c.dat").write_text("\n".join(rows_4c) + "\n")
        (tdp / "fig4.tex").write_text(tex_src)
        env = os.environ.copy()
        if TEX_BIN:
            env["PATH"] = f"{TEX_BIN}:{env.get('PATH', '')}"
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "fig4.tex"],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "gs", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                "-sDEVICE=png16m", "-r600",
                "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                "-sOutputFile=fig4.png", "fig4.pdf",
            ],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        shutil.copy2(tdp / "fig4.png", OUT_EN)
        shutil.copy2(tdp / "fig4.png", OUT_ZH)
    print(f"SAVED_FIG4_600DPI: {OUT_EN} & {OUT_ZH}")


if __name__ == "__main__":
    main()
