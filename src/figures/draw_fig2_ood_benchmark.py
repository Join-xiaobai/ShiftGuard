#!/usr/bin/env python3
"""Render Figure 2 (600 DPI RGB PNG) from Stage 1 + Stage 4.0 audited JSONs.

Panel A: Joint double_ood selective risk AURC across OP3 & external SciPlex3.
Panel B: Deduplicated 25,000-bootstrap BH-FDR (q<0.05) win counts out of 10
competitors across all 6 OOD splits x 5 metrics (245/300; Global Holm 229/300).
Uses local TeX Live PGFPlots so typography matches Figures 3-4 identically.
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
AUDITS_S2 = ROOT / "audits" / "stage2_sota"
AUDITS_UNI = ROOT / "audits" / "unified_p0_audit"
OUT_PNG = ROOT / "paper_en" / "fig2_ood_benchmark.png"
TEX_BIN = os.environ.get("TEX_BIN", "")


def main() -> None:
    bundle = json.load((AUDITS / "go_nogo_audit_bundle.json").open())["datasets"]
    uni = json.load((AUDITS_UNI / "unified_p0_audit.json").open())
    st2 = json.load((AUDITS_S2 / "stage2_sota_audit.json").open())
    s2_tbl = st2["summary_table"]
    s2_cnt = uni["sota_180"]["summary_dedup"]["bh_global_q05"]["overall"]

    models_2a = [
        ("s1", "routeA_final_full", "ShiftGuard"),
        ("s1", "zo1_retrieval_relhead", "Zo-1"),
        ("s2", "state_official", "STATE*"),
        ("s1", "ridge", "Ridge"),
        ("s1", "deep_ensemble", "DeepEns"),
        ("s2", "pertdiff_official", "PertDiff*"),
        ("s2", "chemcpa_official", "chemCPA*"),
        ("s2", "map_official", "MAP*"),
        ("s2", "cmonge_official", "CMonge*"),
    ]
    rows_2a = ["idx label op3_aurc sci_aurc"]
    sg_op3 = sg_sci = 0.0
    for idx, (src, mkey, lbl) in enumerate(models_2a, 1):
        if src == "s1":
            oa = bundle["op3"]["aggregated"]["double_ood"][mkey]["selective_prediction_aurc"]["mean"]
            sa = bundle["sciplex3"]["aggregated"]["double_ood"][mkey]["selective_prediction_aurc"]["mean"]
        else:
            oa = s2_tbl["op3"]["double_ood"][mkey]["aurc"]["mean"]
            sa = s2_tbl["sciplex3"]["double_ood"][mkey]["aurc"]["mean"]
        if mkey == "routeA_final_full":
            sg_op3, sg_sci = oa, sa
        rows_2a.append(f"{idx} {lbl} {oa:.4f} {sa:.4f}")

    splits_order = [
        ("op3", "drug_scaffold_split", "OP3-Drug"),
        ("op3", "unseen_cell_context", "OP3-Cell"),
        ("op3", "double_ood", "OP3-Double"),
        ("sciplex3", "drug_scaffold_split", "Sci-Drug"),
        ("sciplex3", "unseen_cell_context", "Sci-Cell"),
        ("sciplex3", "double_ood", "Sci-Double"),
    ]
    metrics_order = ["rmse", "aurc", "risk_at_70", "is90", "crps"]

    counts = {(ds, sp, m): 0 for ds, sp, _ in splits_order for m in metrics_order}
    total_bh = 0
    total_holm = 0
    for r in uni["core_300"]["dedup_records"]:
        if r["diff"] < 0 and r["p_two_sided_bh_global"] < 0.05:
            counts[(r["dataset"], r["split"], r["metric"])] += 1
            total_bh += 1
        if r["diff"] < 0 and r["p_two_sided_holm_global"] < 0.05:
            total_holm += 1

    rows_2b = ["x y wins"]
    for yi, (ds, sp, _) in enumerate(splits_order):
        for xi, met in enumerate(metrics_order):
            rows_2b.append(f"{xi} {yi} {counts[(ds, sp, met)]}")

    tex_src = rf"""
\documentclass[border=4pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepackage{{helvet}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\definecolor{{navy}}{{HTML}}{{1F3A68}}
\definecolor{{orangebar}}{{HTML}}{{D96B27}}
\definecolor{{teal0}}{{HTML}}{{F2F8F6}}
\definecolor{{teal1}}{{HTML}}{{CBE9DF}}
\definecolor{{teal2}}{{HTML}}{{7BC5B0}}
\definecolor{{teal3}}{{HTML}}{{2D8B7B}}
\definecolor{{teal4}}{{HTML}}{{1C596E}}

\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
    name=axA,
    width=8.4cm, height=3.8cm,
    ybar=1.6pt, bar width=5.0pt,
    ymin=0.080, ymax=0.126,
    ylabel={{Selective Risk AURC ($\downarrow$)}},
    ylabel style={{font=\small\bfseries}},
    title={{\textbf{{(A)}} Joint \texttt{{double\_ood}} Selective Risk (OP3 \& SciPlex3)}},
    title style={{font=\small, yshift=1pt}},
    xtick=data,
    xticklabels={{ShiftGuard, Zo-1, STATE*, Ridge, DeepEns, PertDiff*, chemCPA*, MAP*, CMonge*}},
    x tick label style={{rotate=32, anchor=east, font=\footnotesize}},
    ytick={{0.085, 0.095, 0.105, 0.115, 0.125}},
    y tick label style={{font=\footnotesize, /pgf/number format/fixed, /pgf/number format/precision=3}},
    ymajorgrids=true, grid style={{dashed, gray!35}},
    enlarge x limits=0.08,
    legend style={{at={{(0.03,0.97)}}, anchor=north west, legend columns=2, font=\footnotesize, draw=gray!50, fill=white, fill opacity=0.92}},
]
\addplot[fill=navy, draw=navy!80!black] table[x=idx, y=op3_aurc] {{fig2a.dat}};
\addplot[fill=orangebar, draw=orangebar!80!black] table[x=idx, y=sci_aurc] {{fig2a.dat}};
\legend{{OP3 (PBMC), SciPlex3 (External)}}
\draw[navy, dashed, line width=0.6pt] (axis cs:0.3,{sg_op3:.4f}) -- (axis cs:9.7,{sg_op3:.4f});
\draw[orangebar, dashed, line width=0.6pt] (axis cs:0.3,{sg_sci:.4f}) -- (axis cs:9.7,{sg_sci:.4f});
\node[navy, font=\scriptsize\bfseries, above] at (axis cs:0.84,{sg_op3:.4f}) {{\#1}};
\node[orangebar, font=\scriptsize\bfseries, above] at (axis cs:1.18,{sg_sci:.4f}) {{\#1}};
\end{{axis}}

\begin{{axis}}[
    name=axB,
    at={{(axA.south west)}}, anchor=north west, yshift=-1.84cm,
    width=6.9cm, height=3.9cm,
    title={{\textbf{{(B)}} BH-FDR ({total_bh}/300; SOTA* {s2_cnt['wins']}/{s2_cnt['total']})}},
    title style={{font=\footnotesize, yshift=2pt}},
    xmin=-0.5, xmax=4.5, ymin=-0.5, ymax=5.5,
    y dir=reverse,
    xtick={{0,1,2,3,4}},
    xticklabels={{RMSE, AURC, R@70\%, IS90, CRPS}},
    x tick label style={{font=\scriptsize}},
    ytick={{0,1,2,3,4,5}},
    yticklabels={{OP3-Drug, OP3-Cell, OP3-Double, Sci-Drug, Sci-Cell, Sci-Double}},
    y tick label style={{font=\footnotesize}},
    tick style={{draw=none}},
    colormap={{tealmap}}{{color(0cm)=(teal0); color(2.5cm)=(teal1); color(5cm)=(teal2); color(7.5cm)=(teal3); color(10cm)=(teal4)}},
    point meta min=0, point meta max=10,
    colorbar,
    colorbar shift/.style={{xshift=0.30cm}},
    colorbar style={{
        width=0.26cm,
        title={{\scriptsize\bfseries Wins/10}},
        title style={{yshift=4pt}},
        ytick={{0,2,4,6,8,10}},
        yticklabel style={{font=\scriptsize}},
    }},
    nodes near coords,
    nodes near coords style={{font=\footnotesize, anchor=center, black}},
]
\addplot[
    matrix plot*,
    mesh/cols=5,
    point meta=explicit,
    draw=white,
    line width=0.9pt,
] table[x=x, y=y, meta=wins] {{fig2b.dat}};
\draw[navy!90!black, line width=1.4pt] (axis cs:-0.5,2.5) -- (axis cs:4.5,2.5);
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "fig2a.dat").write_text("\n".join(rows_2a) + "\n")
        (tdp / "fig2b.dat").write_text("\n".join(rows_2b) + "\n")
        (tdp / "fig2.tex").write_text(tex_src)
        env = os.environ.copy()
        env["PATH"] = f"{TEX_BIN}:{env.get('PATH', '')}"
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "fig2.tex"],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "gs", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                "-sDEVICE=png16m", "-r600",
                "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                "-sOutputFile=fig2.png", "fig2.pdf",
            ],
            cwd=tdp, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        shutil.copy2(tdp / "fig2.png", OUT_PNG)
    print(f"RENDERED_FIG2_OK: {OUT_PNG} (BH-FDR={total_bh}/300, GlobalHolm={total_holm}/300)")


if __name__ == "__main__":
    main()
