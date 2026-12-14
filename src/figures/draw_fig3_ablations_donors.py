#!/usr/bin/env python3
"""Render Figure 3 (stacked single-column 600 DPI RGB PNG) from audited JSONs.

Panel A: 18-seed modular ablation win counts (/18) across 2 datasets x 3 OOD splits x 3 seeds.
Panel B: OP3 biological donor-stratified RMSE across Donors 1-3 and all 3 OOD splits.
Uses local TeX Live PGFPlots to match Figure 2 typography identically.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDITS = ROOT / "audits" / "final_mvp_audit"
OUT_PNG = ROOT / "paper_en" / "fig3_ablations_donors.png"
TEX_BIN = os.environ.get("TEX_BIN", "")


def flat(d: dict) -> dict:
    out = {}
    out.update(d.get("prediction_metrics", {}))
    out.update(d.get("uncertainty_metrics", {}))
    return out


def main() -> None:
    bundle = json.load((AUDITS / "go_nogo_audit_bundle.json").open())["datasets"]
    fa_op3 = json.load((AUDITS / "full_audit_op3.json").open())
    fa_sci = json.load((AUDITS / "full_audit_sciplex3.json").open())

    abls = [
        ("routeA_final_no_shift_gate", "ShiftGate"),
        ("routeA_final_no_cf_fusion", "CrossFit"),
        ("routeA_final_no_shift_cal", "ShiftCal"),
    ]
    abl_metrics = [
        ("mrrmse", "MRRMSE", False),
        ("delta_pearson_top20_deg", "Top20r", True),
        ("error_uncertainty_spearman", "Rho", True),
        ("selective_prediction_aurc", "AURC", False),
        ("risk_at_cov_70", "R70", False),
        ("winkler_interval_score_90", "IS90", False),
        ("crps_gaussian", "CRPS", False),
    ]
    rows_3a = ["idx metric ShiftGate CrossFit ShiftCal"]
    for idx, (mkey, mlabel, higher) in enumerate(abl_metrics, 1):
        vals = []
        for akey, _ in abls:
            cnt = 0
            for fa in (fa_op3, fa_sci):
                ps = fa["per_seed"]
                for sp in ("drug_scaffold_split", "unseen_cell_context", "double_ood"):
                    for sd in ("42", "123", "2026"):
                        fm = flat(ps[sp][sd]["routeA_final_full"])
                        am = flat(ps[sp][sd][akey])
                        if (higher and fm[mkey] > am[mkey]) or ((not higher) and fm[mkey] < am[mkey]):
                            cnt += 1
            vals.append(str(cnt))
        rows_3a.append(f"{idx} {mlabel} " + " ".join(vals))

    pd_op3 = bundle["op3"]["per_donor_op3"]
    donor_keys = [
        ("drug_scaffold_split::Donor 1", "Drg-D1"),
        ("drug_scaffold_split::Donor 2", "Drg-D2"),
        ("drug_scaffold_split::Donor 3", "Drg-D3"),
        ("unseen_cell_context::Donor 1", "Cel-D1"),
        ("unseen_cell_context::Donor 2", "Cel-D2"),
        ("unseen_cell_context::Donor 3", "Cel-D3"),
        ("double_ood::Donor 1", "Dbl-D1"),
        ("double_ood::Donor 2", "Dbl-D2"),
        ("double_ood::Donor 3", "Dbl-D3"),
    ]
    rows_3b = ["idx cell ShiftGuard NoGate DeepEns Ridge CMonge"]
    for idx, (dk, lbl) in enumerate(donor_keys, 1):
        md = pd_op3[dk]
        rows_3b.append(
            f"{idx} {lbl} {md['routeA_final_full']['mean']:.4f} {md['routeA_final_no_shift_gate']['mean']:.4f} "
            f"{md['deep_ensemble']['mean']:.4f} {md['ridge']['mean']:.4f} {md['cmonge']['mean']:.4f}"
        )

    tex_src = r"""
\documentclass[border=4pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{navy}{HTML}{1F3A68}
\definecolor{tealbar}{HTML}{2D8B7B}
\definecolor{orangebar}{HTML}{D96B27}
\definecolor{crimson}{HTML}{B92B27}
\definecolor{purplec}{HTML}{6C4F9E}

\begin{document}
\begin{tikzpicture}
\begin{axis}[
    name=axA,
    width=8.4cm, height=3.8cm,
    ybar=1.2pt, bar width=4.6pt,
    ymin=0, ymax=23.5,
    ylabel={Per-Seed Wins / 18 ($\uparrow$)},
    ylabel style={font=\small\bfseries},
    title={\textbf{(A)} 18-Seed Modular Ablations (6 Splits $\times$ 3 Seeds)},
    title style={font=\small, yshift=1pt},
    xtick=data,
    xticklabels={MRRMSE, Top20r, Rho, AURC, R70, IS90, CRPS},
    x tick label style={rotate=28, anchor=east, font=\footnotesize},
    ytick={0, 6, 9, 12, 15, 18},
    y tick label style={font=\footnotesize},
    ymajorgrids=true, grid style={dashed, gray!35},
    enlarge x limits=0.10,
    legend style={at={(0.50,0.97)}, anchor=north, legend columns=3, font=\scriptsize, draw=gray!50, fill=white, fill opacity=0.95, column sep=4pt},
]
\addplot[fill=navy, draw=navy!80!black] table[x=idx, y=ShiftGate] {fig3a.dat};
\addplot[fill=tealbar, draw=tealbar!80!black] table[x=idx, y=CrossFit] {fig3a.dat};
\addplot[fill=orangebar, draw=orangebar!80!black] table[x=idx, y=ShiftCal] {fig3a.dat};
\legend{ShiftGate, CrossFit, ShiftCal}
\draw[crimson, dashed, line width=0.8pt] (axis cs:0.3,9) -- (axis cs:7.7,9);
\node[crimson, font=\scriptsize\bfseries, fill=white, fill opacity=0.90, text opacity=1.0, inner sep=1.2pt, anchor=south west] at (axis cs:0.95,9.3) {50\% parity (9/18)};
\end{axis}

\begin{axis}[
    name=axB,
    at={(axA.south west)}, anchor=north west, yshift=-1.55cm,
    width=8.4cm, height=4.0cm,
    ymin=0.068, ymax=0.156,
    ylabel={Donor RMSE ($\downarrow$)},
    ylabel style={font=\small\bfseries},
    title={\textbf{(B)} OP3 Per-Donor RMSE (9/9 vs.\ NoGate/Ridge/CMonge)},
    title style={font=\footnotesize, yshift=1pt},
    xtick=data,
    xticklabels={Drg-D1, Drg-D2, Drg-D3, Cel-D1, Cel-D2, Cel-D3, Dbl-D1, Dbl-D2, Dbl-D3},
    x tick label style={rotate=32, anchor=east, font=\footnotesize},
    ytick={0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14},
    y tick label style={font=\footnotesize, /pgf/number format/fixed, /pgf/number format/fixed zerofill, /pgf/number format/precision=2},
    ymajorgrids=true, grid style={dashed, gray!35},
    enlarge x limits=0.06,
    legend style={at={(0.02,0.98)}, anchor=north west, legend columns=3, font=\scriptsize, draw=gray!50, fill=white, fill opacity=0.95, column sep=3pt, row sep=-1pt},
]
\addplot[color=navy, line width=1.4pt, mark=*, mark size=1.8pt] table[x=idx, y=ShiftGuard] {fig3b.dat};
\addplot[color=tealbar, dashed, line width=1.0pt, mark=triangle*, mark size=1.9pt] table[x=idx, y=DeepEns] {fig3b.dat};
\addplot[color=crimson, densely dotted, line width=1.0pt, mark=square*, mark size=1.5pt] table[x=idx, y=NoGate] {fig3b.dat};
\addplot[color=orangebar, dashdotted, line width=1.0pt, mark=diamond*, mark size=1.9pt] table[x=idx, y=Ridge] {fig3b.dat};
\addplot[color=purplec, line width=0.9pt, mark=x, mark size=2.2pt] table[x=idx, y=CMonge] {fig3b.dat};
\legend{ShiftGuard, DeepEns, NoGate, Ridge, CMonge}
\draw[gray!65, dashed, line width=0.7pt] (axis cs:3.5,0.068) -- (axis cs:3.5,0.156);
\draw[gray!65, dashed, line width=0.7pt] (axis cs:6.5,0.068) -- (axis cs:6.5,0.156);
\node[font=\scriptsize, gray!70!black] at (axis cs:2.0,0.0725) {Drug};
\node[font=\scriptsize, gray!70!black] at (axis cs:5.0,0.0725) {Unseen Cell};
\node[font=\scriptsize, gray!70!black] at (axis cs:8.0,0.0725) {Double OOD};
\end{axis}
\end{tikzpicture}
\end{document}
"""

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "fig3a.dat").write_text("\n".join(rows_3a) + "\n")
        (tdp / "fig3b.dat").write_text("\n".join(rows_3b) + "\n")
        (tdp / "fig3.tex").write_text(tex_src)
        env = os.environ.copy()
        env["PATH"] = f"{TEX_BIN}:{env.get('PATH', '')}"
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "fig3.tex"],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "gs", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                "-sDEVICE=png16m", "-r600",
                "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                "-sOutputFile=fig3.png", "fig3.pdf",
            ],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        shutil.copy2(tdp / "fig3.png", OUT_PNG)
    print(f"RENDERED_FIG3_OK: {OUT_PNG}")


if __name__ == "__main__":
    main()
