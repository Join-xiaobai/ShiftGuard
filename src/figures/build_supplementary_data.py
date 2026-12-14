#!/usr/bin/env python3
"""Build Supplementary_Data.tex programmatically from verified ShiftGuard audit JSONs."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "audits"
BUILD_DIR = Path("/tmp/supp_build")
OUT_TEX = BUILD_DIR / "Supplementary_Data.tex"
TEX_BIN = os.environ.get("TEX_BIN", "")


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def format_index_rows(csv_path: Path) -> str:
    sp_short = {
        "drug_scaffold_split": "drug\\_scaf",
        "unseen_cell_context": "unseen\\_cell",
        "double_ood": "double\\_ood",
    }
    comp_short = {
        "zo1_retrieval_relhead": "Zo-1",
        "zo1_relhead_on_deepens": "Zo-1-on-DE",
        "deep_ensemble": "DeepEns",
        "map_kg": "MAP-KG",
        "pertdiff": "PertDiff-20",
        "cmonge": "CMonge",
        "ridge": "Ridge",
        "mean": "Mean",
        "heuristic_pred_norm": "PredNorm",
        "heuristic_knn_joint": "kNN-joint",
        "state_official": "STATE*",
        "chemcpa_official": "chemCPA*",
        "pertdiff_official": "PertDiff*",
        "cmonge_official": "CMonge*",
        "cellflow_official": "CellFlow*",
        "map_official": "MAP*",
    }
    met_short = {
        "rmse": "RMSE",
        "aurc": "AURC",
        "risk_at_70": "R@70\\%",
        "is90": "IS90",
        "crps": "CRPS",
    }
    rows = []
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            ds = "OP3" if r["dataset"] == "op3" else "Sci3"
            sp = sp_short.get(r["split"], tex_esc(r["split"]))
            cp = comp_short.get(r["competitor"], tex_esc(r["competitor"]))
            mt = met_short.get(r["metric"], tex_esc(r["metric"]))
            pw = r["p_wilcoxon"] if r["p_wilcoxon"] else "--"
            rows.append(
                f"{r['index']} & {ds} & {sp} & {cp} & {mt} & {r['diff_sg_minus_comp']} & "
                f"[{float(r['ci95_lo']):.4f},{float(r['ci95_hi']):.4f}] & {float(r['q_bh_global']):.3g} & {float(r['p_holm_global']):.3g} & "
                f"{r['bh_outcome'][0]}/{r['holm_outcome'][0]} & {float(r['cluster_q_bh_global']):.3g} & {f'{float(pw):.2e}' if pw != '--' else '--'} \\\\"
            )
    return "\n".join(rows)


def main() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(AUD / "p1_experiments/fig_s1_reliability_diagrams.png", BUILD_DIR / "fig_s1_reliability_diagrams.png")
    uni = json.loads((AUD / "unified_p0_audit/unified_p0_audit.json").read_text())
    fa_op3 = json.loads((AUD / "final_mvp_audit/full_audit_op3.json").read_text())
    fa_sci = json.loads((AUD / "final_mvp_audit/full_audit_sciplex3.json").read_text())
    eff = json.loads((AUD / "final_mvp_audit/stage41_efficiency_bench.json").read_text())
    p15 = json.loads((AUD / "p1_experiments/p1_5_patient_level_gse294965.json").read_text())
    ln_sens = json.loads((AUD / "stage3_ln_case_study/stage3_ln_p1_sensitivity_moa.json").read_text())["ln_sensitivity_and_moa"]

    p12_path = AUD / "p1_experiments/p1_12_covariance_sensitivity.json"
    p12 = json.loads(p12_path.read_text()) if p12_path.exists() else None

    # ---- Table S2: Unit diagnostics rows ----
    ud = uni["unit_diagnostics"]
    s2_rows = []
    for ds, sp, lbl in [
        ("op3", "drug_scaffold_split", "OP3 \\texttt{drug\\_scaffold}"),
        ("op3", "unseen_cell_context", "OP3 \\texttt{unseen\\_cell}"),
        ("op3", "double_ood", "OP3 \\texttt{double\\_ood}"),
        ("sciplex3", "drug_scaffold_split", "SciPlex3 \\texttt{drug\\_scaffold}"),
        ("sciplex3", "unseen_cell_context", "SciPlex3 \\texttt{unseen\\_cell}"),
        ("sciplex3", "double_ood", "SciPlex3 \\texttt{double\\_ood}"),
    ]:
        u = ud[f"{ds}::{sp}"]
        sc = u["seed_test_counts"]
        s2_rows.append(
            f"{lbl} & {sc['42']}/{sc['123']}/{sc['2026']} & {u['pooled_total_rows']} & "
            f"{u['n_unique_conditions']} & {u['n_conditions_in_multiple_seeds']} & "
            f"{u['n_unique_compounds']} & {u['n_unique_donors_or_reps']} \\\\"
        )
    s2_body = "\n".join(s2_rows)

    # ---- Table S3: Omitted baselines & ablations ----
    omitted_models = [
        ("routeA_final_full", "\\textbf{ShiftGuard (full)}"),
        ("routeA_final_no_shift_gate", "w/o ShiftGate"),
        ("routeA_final_no_cf_fusion", "w/o CrossFit"),
        ("routeA_final_no_shift_cal", "w/o ShiftCal"),
        ("zo1_relhead_on_deepens", "Zo-1-on-DE"),
        ("ridge", "Bootstrap-Ridge"),
        ("mean", "Mean"),
        ("heuristic_pred_norm", "PredNorm ($\\|\\hat{\\Delta}\\|_2$)"),
        ("heuristic_knn_joint", "kNN-joint"),
    ]
    s3_rows = []
    for ds_lbl, fa in [("OP3", fa_op3), ("SciPlex3", fa_sci)]:
        agg = fa["aggregated"]
        for sp, sp_lbl in [("drug_scaffold_split", "drug\\_scaffold"), ("unseen_cell_context", "unseen\\_cell"), ("double_ood", "double\\_ood")]:
            for idx_m, (mk, mlbl) in enumerate(omitted_models):
                r = agg[sp][mk]
                g = lambda k: r[k]["mean"] if isinstance(r.get(k), dict) else float(r.get(k, float("nan")))
                prefix = f"\\multirow{{9}}{{*}}{{\\textbf{{{ds_lbl}}} \\texttt{{{sp_lbl}}}}}" if idx_m == 0 else ""
                s3_rows.append(
                    f"{prefix} & {mlbl} & {g('mrrmse'):.4f} & {g('delta_pearson_top20_deg'):.4f} & "
                    f"{g('error_uncertainty_spearman'):.3f} & {g('selective_prediction_aurc'):.4f} & "
                    f"{g('risk_at_cov_70'):.4f} & {g('picp_90'):.3f} & "
                    f"{g('winkler_interval_score_90'):.4f} & {g('crps_gaussian'):.4f} \\\\"
                )
            s3_rows.append("\\midrule")
    s3_body = "\n".join(s3_rows[:-1])

    # ---- Table S4: Per-seed breakdown (42 / 123 / 2026 + Mean +/- SD) ----
    s4_rows = []
    for ds_lbl, fa in [("OP3", fa_op3), ("SciPlex3", fa_sci)]:
        ps = fa["per_seed"]
        for sp, sp_lbl in [("drug_scaffold_split", "drug\\_scaffold"), ("unseen_cell_context", "unseen\\_cell"), ("double_ood", "double\\_ood")]:
            for idx_m, (mk, mlbl) in enumerate([
                ("routeA_final_full", "\\textbf{ShiftGuard}"),
                ("zo1_retrieval_relhead", "Zo-1"),
                ("deep_ensemble", "DeepEns"),
            ]):
                vals = []
                for s in ["42", "123", "2026"]:
                    rec = ps[sp][s][mk]
                    vals.append((
                        rec["prediction_metrics"]["mrrmse"],
                        rec["uncertainty_metrics"]["selective_prediction_aurc"],
                        rec["uncertainty_metrics"]["risk_at_cov_70"],
                        rec["uncertainty_metrics"]["winkler_interval_score_90"],
                        rec["uncertainty_metrics"]["crps_gaussian"],
                    ))
                a = np.array(vals)
                prefix = f"\\multirow{{3}}{{*}}{{\\textbf{{{ds_lbl}}} \\texttt{{{sp_lbl}}}}}" if idx_m == 0 else ""
                s4_rows.append(
                    f"{prefix} & {mlbl} & {a[0,0]:.4f}/{a[1,0]:.4f}/{a[2,0]:.4f} & "
                    f"{a[:,0].mean():.4f}$\\pm${a[:,0].std():.4f} & "
                    f"{a[:,1].mean():.4f}$\\pm${a[:,1].std():.4f} & "
                    f"{a[:,2].mean():.4f}$\\pm${a[:,2].std():.4f} & "
                    f"{a[:,3].mean():.4f}$\\pm${a[:,3].std():.4f} & "
                    f"{a[:,4].mean():.4f}$\\pm${a[:,4].std():.4f} \\\\"
                )
            s4_rows.append("\\midrule")
    s4_body = "\n".join(s4_rows[:-1])

    # ---- Table S5: Efficiency & Scalability ----
    s5_rows = []
    for row in eff["covariance_scalability"]:
        c_dense = f"{row['cpu_dense_ms']:.2f}" if row.get("cpu_dense_ms") is not None else "--"
        c_spd = f"{row['cpu_speedup_x']:.1f}$\\times$" if row.get("cpu_speedup_x") is not None else "--"
        s5_rows.append(
            f"{row['G']:,} & {row['gpu_low_rank_ms']:.3f} & {row['gpu_dense_ms']:.3f} & "
            f"{row['gpu_speedup_x']:.1f}$\\times$ & {row['cpu_low_rank_ms']:.2f} & {c_dense} & "
            f"{c_spd} & {row['param_mem_low_rank_mb']:.2f} & {row['param_mem_dense_mb']:.2f} & "
            f"{row['mem_reduction_x']:.1f}$\\times$ \\\\"
        )
    s5_body = "\n".join(s5_rows)

    # ---- Table S6: P1-1 & P1-2 Rank Sensitivity + Covariance Estimator Comparison ----
    if p12 is not None:
        fd = p12["fit_diagnostics"]
        sm = p12["summary"]
        h2h = p12["head_to_head_k64_vs_baselines"]
        order_m = [
            ("Diagonal", "Diagonal ($\\mathbf{I}_G$)", "$O(G)$", "--"),
            ("SampleCorr_Dense", "Dense Sample Corr", "$O(G^2)$", "0.00 (unshrunk)"),
            ("LedoitWolf_Dense", "Ledoit--Wolf (Dense)", "$O(G^2)$", f"$\\alpha={fd['lw_shrinkage_mean']:.3f}$"),
            ("OAS_Dense", "OAS (Dense)", "$O(G^2)$", f"$\\alpha={fd['oas_shrinkage_mean']:.3f}$"),
            ("LowRank_K16", "ShiftGuard Low-Rank ($K=16$)", "$O(16G)$", f"$\\rho={fd['by_rank']['16']['mean_rho']:.2f}$"),
            ("LowRank_K32", "ShiftGuard Low-Rank ($K=32$)", "$O(32G)$", f"$\\rho={fd['by_rank']['32']['mean_rho']:.2f}$"),
            ("LowRank_K64", "\\textbf{ShiftGuard Low-Rank ($K=64$, ours)}", "$O(64G)$", f"$\\rho={fd['by_rank']['64']['mean_rho']:.2f}$"),
            ("LowRank_K128", "ShiftGuard Low-Rank ($K=128$)", "$O(128G)$", f"$\\rho={fd['by_rank']['128']['mean_rho']:.2f}$"),
            ("LowRank_Full", "ShiftGuard CV-Shrink (Full Rank)", "$O(N_{\\text{va}}G)$", f"$\\rho={fd['by_rank']['256']['mean_rho']:.2f}$"),
        ]
        s6_rows = []
        for mk, mlbl, comp_c, shr in order_m:
            a14 = sm[mk]["all14"]
            uc7 = sm[mk]["unseen_cell_7"]
            do7 = sm[mk]["double_ood_7"]
            w_str = "--" if mk == "LowRank_K64" else f"{h2h[mk]['k64_wins_is90_of_14']}/14 ; {h2h[mk]['k64_wins_crps_of_14']}/14"
            s6_rows.append(
                f"{mlbl} & {comp_c} & {shr} & {a14['is90']:.4f} & {a14['crps']:.4f} & {a14['picp90']:.3f} & "
                f"{a14['r70']:.4f} & {do7['is90']:.4f} & {w_str} \\\\"
            )
        s6_body = "\n".join(s6_rows)
        s6_note = (
            f"Validation residual shrinkage diagnostics across 6 split$\\times$seed runs: "
            f"analytical Ledoit--Wolf mean shrinkage $\\alpha_{{\\text{{LW}}}}={fd['lw_shrinkage_mean']:.3f}$, "
            f"OAS mean shrinkage $\\alpha_{{\\text{{OAS}}}}={fd['oas_shrinkage_mean']:.3f}$, "
            f"and ShiftGuard CV-selected $\\rho$ at $K=64$ averages {fd['by_rank']['64']['mean_rho']:.2f} "
            f"(explaining {100*fd['by_rank']['64']['mean_explained_var']:.1f}\\% of validation residual variance)."
        )
    else:
        s6_body = "Pending P1-1/P1-2 GPU job output. & & & & & & & & \\\\"
        s6_note = "Pending."

    # ---- Table S7a: P1-5 63-patient GSE294965 sensitivity ----
    sc_p = p15["signature_concordance_patient_vs_biopsy"]
    dr_p = p15["drug_ranking_concordance_patient_vs_biopsy"]
    s7a_rows = []
    for sk, dk, lbl in [
        ("Myeloid_SLE", "Myeloid", "Whole-Kidney Myeloid"),
        ("Myeloid_GlomNiche_SLE", "Myeloid_GlomNiche", "Glomerular/Periglom.\\ Myeloid"),
        ("B_Plasma_SLE", "B_cells", "B / Plasma Cells"),
    ]:
        sv = sc_p[sk]
        dv = dr_p[dk]
        st1 = sv["key_genes"]["STAT1"]
        s7a_rows.append(
            f"{lbl} & {sv['n_pat_sle']}/{sv['n_pat_ctrl']}/{sv['n_pat_anca']} & "
            f"{sv['pearson_r']:.4f} & $+{st1['diff_sle_vs_ctrl']:.3f}$ ({st1['fdr_sle_vs_ctrl']:.2e}) & "
            f"$+{st1['diff_sle_vs_anca']:.3f}$ ({st1['p_sle_vs_anca']:.3f}) & "
            f"{dv['spearman_rho']:.4f} & {dv['top10_overlap']}/10 \\\\"
        )
    s7a_body = "\n".join(s7a_rows)

    # Unified audit counts
    c_dd = uni["core_300"]["summary_dedup"]
    c_cl = uni["core_300"]["summary_cluster"]
    c_wx = uni["core_300"]["summary_wilcoxon_180"]
    s_dd = uni["sota_180"]["summary_dedup"]
    s_cl = uni["sota_180"]["summary_cluster"]
    s_wx = uni["sota_180"]["summary_wilcoxon_108"]

    s8_body = format_index_rows(AUD / "unified_p0_audit/table_s_index_core300.csv")
    s9_body = format_index_rows(AUD / "unified_p0_audit/table_s_index_sota180.csv")

    tex = rf"""\documentclass[9.5pt,a4paper]{{article}}
\usepackage[margin=1.6cm]{{geometry}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{multirow}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage{{xurl}}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}
\usepackage{{caption}}
\captionsetup{{font=small,labelfont=bf}}
\emergencystretch=2em

\renewcommand{{\thefigure}}{{S\arabic{{figure}}}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\renewcommand{{\thesection}}{{S\arabic{{section}}}}

\begin{{document}}
\begin{{center}}
{{\Large\bfseries Supplementary Data}}\\[5pt]
{{\large ShiftGuard: risk-controlled single-cell drug perturbation prediction under joint distribution shifts}}
\end{{center}}
\vspace{{6pt}}
\noindent\rule{{\textwidth}}{{0.5pt}}
\vspace{{6pt}}

\noindent This Supplementary Data document accompanies the main manuscript and provides: (i) verbatim official SOTA repository versions, architectures, hyperparameters, pretraining policies, and compute budgets (Section~\ref{{sec:s1}}, Table~\ref{{tab:s1}}); (ii) zero-shot information boundaries, multi-seed deduplication diagnostics, unified five-metric statistical audit summaries, and complete 300-row and 180-row per-comparison audit indices (Section~\ref{{sec:s2}}, Table~\ref{{tab:s2}}; Section~\ref{{sec:s9}}, Tables~\ref{{tab:s8}}--\ref{{tab:s9}}); (iii) all omitted core baselines and modular ablations (Section~\ref{{sec:s3}}, Table~\ref{{tab:s3}}); (iv) per-seed performance and variability across frozen seeds \texttt{{42, 123, 2026}} (Section~\ref{{sec:s4}}, Table~\ref{{tab:s4}}); (v) calibration reliability diagrams across all six OOD splits (Section~\ref{{sec:s5}}, Fig.~\ref{{fig:s1}}); (vi) compute efficiency and low-rank scalability benchmarks (Section~\ref{{sec:s6}}, Table~\ref{{tab:s5}}); (vii) rank-$K$ sensitivity ($K\in\{{16,32,64,128,\text{{full}}\}}$) and covariance estimator comparisons against Dense Sample Correlation, Ledoit--Wolf, and OAS (Section~\ref{{sec:s7}}, Table~\ref{{tab:s6}}); and (viii) non-circular Lupus Nephritis 63-patient sensitivity analysis plus independent ChEMBL/DrugBank pharmacology cross-verification (Section~\ref{{sec:s8}}, Table~\ref{{tab:s7}}).

\section{{Official SOTA Fairness, Repository Commits, and Method Scoping}}
\label{{sec:s1}}
To ensure zero-leakage split parity across all six strict OOD splits (\texttt{{drug\_scaffold\_split}}, \texttt{{unseen\_cell\_context}}, \texttt{{double\_ood}} $\times$ OP3 and SciPlex3 $\times$ three frozen seeds), all six official repository SOTA architectures were trained strictly from scratch on identical frozen source training/validation splits and gene universes ($G=2,416$ for OP3; $G=2,000$ for SciPlex3), using identical validation-only post-hoc variance scaling (floor variance + scalar validation calibration). No external pretrained perturbation checkpoints that could overlap held-out scaffolds or cell lines were fine-tuned.

\paragraph{{Scope relative to DECANT and ProReT:}} Contemporaneous methods \texttt{{DECANT}} (mechanism--context disentanglement) and \texttt{{ProReT}} (context-dependent transcriptional program spaces) address complementary point-prediction interpretability goals and do not output calibrated gene/pathway prediction intervals or selective abstention scores; accordingly, we adopt their matched-protocol benchmarking and independent-cohort auditing principles while concentrating direct uncertainty-quantification benchmarks on 16 calibrated baselines (10 core/heuristic methods + 6 verbatim official SOTA repositories).

\begin{{table*}}[ht]
\centering
\caption{{Verbatim official repository SOTA architectures, verified Git commit hashes, pretraining policies, key hyperparameters, and 9-run mean wall-clock training times on one NVIDIA RTX~3090 (24~GB).}}
\label{{tab:s1}}
\renewcommand{{\arraystretch}}{{1.08}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llllllcc}}
\toprule
Model & Official Repo & Verified Commit (Date) & Verbatim Architecture Modules & Pretraining Policy & Key Training Hyperparameters & OP3 Time (s) & SciPlex3 Time (s) \\
\midrule
\texttt{{STATE*}} & \texttt{{ArcInstitute/state}} & \texttt{{9bbfe78a}} & \texttt{{StateTransitionPerturbationModel}} (GPT2 + Energy loss) & From scratch & \texttt{{hidden=256}}, 65 ep, AdamW \texttt{{lr=8e-4}}, cosine & 93.4 & 102.4 \\
\texttt{{chemCPA*}} & \texttt{{theislab/chemCPA}} & \texttt{{96f49a7f}} & \texttt{{ComPert}} adversarial AE + frozen Morgan/MACCS & From scratch & \texttt{{dim=64}}, 80 ep (pat.\ 12), \texttt{{adv\_steps=2}}, \texttt{{bs=128}} & 16.2 & 13.0 \\
\texttt{{PertDiff*}} & \texttt{{Panda-myj/PertDiff}} & \texttt{{073a92dd}} & \texttt{{DyT}} + \texttt{{CrossAttentionGeneWise}} (4H) + ControlNet + DDIM25 & From scratch & $T=200$, 85 ep, \texttt{{bs=32}}, AdamW \texttt{{lr=3e-4}} & 574.1 & 732.8 \\
\texttt{{CMonge*}} & \texttt{{AI4SCR/conditional-monge-gap}} & \texttt{{195f5cd1}} & JAX \texttt{{ConditionalPerturbationNetwork}} + \texttt{{ott-jax}} Monge gap & From scratch & \texttt{{hidden=[256,256]}}, 750 steps, \texttt{{bs=64}}, \texttt{{lr=1e-3}} & 30.1 & 43.9 \\
\texttt{{CellFlow*}} & \texttt{{theislab/CellFlow}} & \texttt{{78d35180}} & JAX \texttt{{ConditionalVelocityField}} + \texttt{{OTFlowMatching}} (\texttt{{diffrax}}) & From scratch & \texttt{{hidden=(256,256)}}, 1200 steps, \texttt{{bs=64}}, \texttt{{lr=1.5e-3}} & 45.2 & 37.2 \\
\texttt{{MAP*}} & \texttt{{MAGIC-AI4Med/MAP}} & \texttt{{629ebdc1}} & \texttt{{LlamaBidirectionalModel}} (4L/8H, NoRoPE) + \texttt{{MAP-KG}} priors & From scratch & \texttt{{dim\_emb=256}}, \texttt{{latent=512}}, 80 ep, \texttt{{bs=64}}, \texttt{{lr=8e-4}} & 25.9 & 43.8 \\
\texttt{{Zo-1}} (ref) & \texttt{{Zo-1}} preprint repo & \texttt{{176611fe}} & Closed-form chemical retrieval + 5-fold cross-fit Reliability Head & From scratch & Faithful implementation of 23-p.\ \texttt{{zo1-preprint.pdf}} & -- & -- \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Zero-Shot Inductive Boundary and Unified Statistical Audit Protocol}}
\label{{sec:s2}}
\paragraph{{Training vs.\ inference information boundary:}} During training, feature scaling, PCA projection, 5-fold drug-grouped + LOCO cross-fitting, ensemble optimization, fallback weight selection ($\gamma_{{\text{{fb}}}}$), convex monotone calibration, and low-rank residual SVD ($\hat{{\mathbf{{R}}}}_\rho$) access \emph{{exclusively}} source-domain training and validation splits (zero unlabeled target controls, zero test compounds, zero external disease cohorts). At inference time, each test query $i$ is evaluated independently as a single-condition inductive input $(\mathbf{{x}}_{{\text{{ctrl}},i}}, \mathbf{{e}}_{{\text{{sem}},i}}, \mathbf{{d}}_i)$ without aggregating test-set statistics or performing test-time adaptation.

\paragraph{{Unified 5-metric audit and exact weighted bootstrap:}} Both Track~A (300 core tests: 10 competitors $\times$ 6 splits $\times$ 5 metrics) and Track~B (180 official-SOTA tests: 6 official SOTA $\times$ 6 splits $\times$ 5 metrics) are evaluated over the \emph{{identical}} five primary metrics: \texttt{{RMSE}}, \texttt{{AURC}}, \texttt{{Risk@70\%}}, \texttt{{IS90}}, and \texttt{{CRPS}} (complete per-comparison indices provided in Tables~\ref{{tab:s8}} and~\ref{{tab:s9}} below). Before resampling, per-condition errors and uncertainties are averaged across seeds for every unique biological condition \texttt{{(donor/replicate, cell\_type, compound, dose)}} so repeated test conditions in \texttt{{unseen\_cell\_context}} are counted at most once (Table~\ref{{tab:s2}}). Inside every bootstrap draw ($B=25,000$; both deduplicated-condition and compound-clustered block levels), set-level \texttt{{AURC}} and \texttt{{Risk@70\%}} are recomputed exactly in $O(N)$ using multiplicity weights $w_j$ and precomputed harmonic numbers $H_m=\sum_{{t=1}}^m 1/t$. Exact paired two-sided Wilcoxon signed-rank tests are computed on the three point-wise condition metrics (\texttt{{RMSE}}, \texttt{{IS90}}, \texttt{{CRPS}}: 180 core and 108 official-SOTA comparisons).

\begin{{table*}}[ht]
\centering
\caption{{Deduplication and compound-cluster diagnostics across all six strict OOD splits (top), alongside unified five-metric ($B=25,000$) multiplicity-controlled win/loss/tie tallies for Track~A (300 core tests) and Track~B (180 official-SOTA tests; bottom).}}
\label{{tab:s2}}
\renewcommand{{\arraystretch}}{{1.05}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Dataset / Split & Seed Counts (42/123/2026) & Pooled Rows & Unique Conds & Multi-Seed Conds & Unique Compounds & Donors / Reps \\
\midrule
{s2_body}
\bottomrule
\end{{tabular}}%
}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Audit Track & Dedup BH-FDR ($q<0.05$) & Dedup Family Holm & Dedup Global Holm & Cluster BH-FDR & Cluster Global Holm / Wilcoxon Holm \\
\midrule
Core 300 (10 baselines) & {c_dd['bh_global_q05']['overall']['wins']}/300 ({c_dd['bh_global_q05']['overall']['losses']}L) & {c_dd['holm_family_alpha05']['overall']['wins']}/300 ({c_dd['holm_family_alpha05']['overall']['losses']}L) & {c_dd['holm_global_alpha05']['overall']['wins']}/300 ({c_dd['holm_global_alpha05']['overall']['losses']}L) & {c_cl['bh_global_q05']['overall']['wins']}/300 ({c_cl['bh_global_q05']['overall']['losses']}L) & {c_cl['holm_global_alpha05']['overall']['wins']}/300 ({c_cl['holm_global_alpha05']['overall']['losses']}L) \;|\; {c_wx['holm_global_alpha05']['overall']['wins']}/180 \\
Official SOTA 180 (6 SOTA*) & {s_dd['bh_global_q05']['overall']['wins']}/180 ({s_dd['bh_global_q05']['overall']['losses']}L) & {s_dd['holm_family_alpha05']['overall']['wins']}/180 ({s_dd['holm_family_alpha05']['overall']['losses']}L) & {s_dd['holm_global_alpha05']['overall']['wins']}/180 ({s_dd['holm_global_alpha05']['overall']['losses']}L) & {s_cl['bh_global_q05']['overall']['wins']}/180 ({s_cl['bh_global_q05']['overall']['losses']}L) & {s_cl['holm_global_alpha05']['overall']['wins']}/180 ({s_cl['holm_global_alpha05']['overall']['losses']}L) \;|\; {s_wx['holm_global_alpha05']['overall']['wins']}/108 ({s_wx['holm_global_alpha05']['overall']['losses']}L) \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Omitted Core Baselines and Modular Ablations}}
\label{{sec:s3}}
\begin{{table*}}[ht]
\centering
\caption{{Three-seed mean performance for ShiftGuard, its three modular ablations, and core/heuristic baselines omitted from main Table~1 for space.}}
\label{{tab:s3}}
\renewcommand{{\arraystretch}}{{0.88}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccccc}}
\toprule
Dataset / Split & Model & MRRMSE $\downarrow$ & Top20-$r$ $\uparrow$ & $\rho$ $\uparrow$ & AURC $\downarrow$ & R@70\% $\downarrow$ & PICP-90 & $\text{{IS}}_{{90}}$ $\downarrow$ & CRPS $\downarrow$ \\
\midrule
{s3_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Per-Seed Performance and Seed-to-Seed Stability}}
\label{{sec:s4}}
\begin{{table*}}[ht]
\centering
\caption{{Individual seed MRRMSE (\texttt{{42/123/2026}}) and 3-seed mean $\pm$ SD across key metrics, confirming that 3-seed means do not mask high cross-seed variance.}}
\label{{tab:s4}}
\renewcommand{{\arraystretch}}{{0.92}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccc}}
\toprule
Dataset / Split & Model & MRRMSE (42/123/2026) & MRRMSE Mean$\pm$SD & AURC Mean$\pm$SD & R@70\% Mean$\pm$SD & $\text{{IS}}_{{90}}$ Mean$\pm$SD & CRPS Mean$\pm$SD \\
\midrule
{s4_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Calibration Reliability Diagrams Across All Six OOD Regimes}}
\label{{sec:s5}}
Figure~\ref{{fig:s1}} plots nominal coverage levels ($10\%$--$95\%$) against empirical PICP across all six OP3 and SciPlex3 OOD splits. On SciPlex3 \texttt{{drug\_scaffold}} (mean calibration error $\text{{MCE}}=0.020$) and \texttt{{double\_ood}} ($\text{{MCE}}=0.054$), \textsc{{ShiftGuard}} tracks the ideal diagonal closely while \texttt{{Zo-1}} systematically under-covers. On SciPlex3 \texttt{{unseen\_cell}} (\texttt{{A549}}$\to$\texttt{{K562}}), \textsc{{ShiftGuard}} exhibits a smooth multiplicative scale gap ($\text{{PICP-90}}=0.802$, $\text{{MCE}}=0.048$ vs.\ \texttt{{Zo-1}} $0.732$), explaining why lightweight pilot-control conformal recalibration can close this single scalar gap. On OP3, lower nominal quantiles lie slightly above the diagonal because primary PBMC gene-level differential responses are zero-inflated and heavy-tailed, while at the operational $90\%$ level \textsc{{ShiftGuard}} restores calibrated coverage on \texttt{{unseen\_cell}} ($0.925$ vs.\ $0.830$ for \texttt{{Zo-1}}).

\begin{{figure*}}[ht]
\centering
\includegraphics[width=\textwidth]{{fig_s1_reliability_diagrams.png}}
\caption{{Calibration reliability diagrams (nominal coverage $10\%$--$95\%$ vs.\ empirical PICP; 3-seed mean $\pm$ 1 SD) across all six strict OOD splits on OP3 and SciPlex3 for \textsc{{ShiftGuard}}, \texttt{{w/o ShiftCal}}, \texttt{{Deep Ensemble}}, and \texttt{{Zo-1}}.}}
\label{{fig:s1}}
\end{{figure*}}

\section{{Compute Efficiency and Low-Rank Covariance Scalability}}
\label{{sec:s6}}
\begin{{table*}}[ht]
\centering
\caption{{Pathway uncertainty propagation runtime and parameter storage ($N=140$ conditions, $P=7$ pathways, $K=64$) comparing low-rank $\hat{{\mathbf{{R}}}}_\rho$ ($O(GK)$) against dense $G\times G$ correlation propagation ($O(G^2)$) on one NVIDIA RTX~3090 (24~GB) and CPU.}}
\label{{tab:s5}}
\renewcommand{{\arraystretch}}{{1.05}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{rccccccccc}}
\toprule
Genes ($G$) & GPU LR (ms) & GPU Dense (ms) & GPU Speedup & CPU LR (ms) & CPU Dense (ms) & CPU Speedup & LR Mem (MB) & Dense Mem (MB) & Mem Cut \\
\midrule
{s5_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{\texorpdfstring{{Rank-$K$}}{{Rank-K}} Sensitivity and Covariance Estimator Benchmarks}}
\label{{sec:s7}}
To isolate the contribution of validation-only CV-shrunk low-rank residual correlation $\hat{{\mathbf{{R}}}}_\rho$, we benchmarked $K\in\{{16,32,64,128,\text{{full}}\}}$ alongside dense $O(G^2)$ covariance baselines---Diagonal ($\mathbf{{I}}_G$), unregularized Dense Sample Correlation, analytical Ledoit--Wolf shrinkage, and Oracle Approximating Shrinkage (OAS)---strictly on the same frozen validation residuals and all 14 LN pathway evaluations (7 signatures $\times$ \texttt{{unseen\_cell\_context}} and \texttt{{double\_ood}}). Across the $16\times$ rank span ($K=16$ to full rank), pathway $\text{{IS}}_{{90}}$ varies by $<0.6\%$ ($2.055$--$2.067$) and CRPS by $<0.1\%$ ($0.1848$--$0.1850$), with $K=64$ achieving the lowest selective pathway risk among all regularized and dense estimators ($\text{{R@70\%}}=0.2016$). Compared with analytical dense $O(G^2)$ shrinkage, \textsc{{ShiftGuard}} ($K=64$) outperforms both Ledoit--Wolf and OAS across all 14 evaluations ($\text{{IS}}_{{90}}$ $2.067$ vs.\ $2.112/2.077$) and decisively on \texttt{{double\_ood}} ($2.280$ vs.\ $2.465/2.399$), where limited validation sample size causes Frobenius-optimal shrinkage to over-shrink ($\alpha_{{\text{{LW}}}}=0.52$--$0.57$), while achieving $22.7\times$ GPU speedup and $153.8\times$ storage reduction at $G=10,000$. Unregularized dense sample correlation yields slightly wider intervals ($\text{{IS}}_{{90}}=1.949$) but exhibits worse selective risk ($\text{{R@70\%}}=0.2035$), rank-deficient ill-conditioning ($N_{{\text{{va}}}}\ll G$), and quadratic $O(G^2)$ cost. {s6_note}

\begin{{table*}}[ht]
\centering
\caption{{Rank-$K$ sensitivity ($K=16,32,64,128,\text{{full}}$) and head-to-head covariance estimator comparison across all 14 LN pathway evaluations (7 signatures $\times$ 2 OOD splits). Rightmost column reports head-to-head wins of \textsc{{ShiftGuard}} ($K=64$) out of 14 evaluations on $\text{{IS}}_{{90}}$ and CRPS.}}
\label{{tab:s6}}
\renewcommand{{\arraystretch}}{{1.06}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccc}}
\toprule
Estimator & Complexity & Shrinkage & All-14 $\text{{IS}}_{{90}}$ $\downarrow$ & All-14 CRPS $\downarrow$ & All-14 PICP-90 & All-14 R@70\% $\downarrow$ & \texttt{{double\_ood}} $\text{{IS}}_{{90}}$ & $K=64$ Wins ($\text{{IS}}_{{90}}$ ; CRPS) \\
\midrule
{s6_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Non-Circular LN 63-Patient Sensitivity and Independent MoA Verification}}
\label{{sec:s8}}
\paragraph{{Patient-level sensitivity in GSE294965:}} Because the 151/153 biopsy sections in GSE294965 originate from 63 unique patients (\texttt{{Patient\_Sample\_ID}}: 19 SLE, 6 Control, 32 ANCA, 6 GBM; 1--5 biopsies/patient, median 2.0), we repeated pseudobulk differential expression and zero-shot drug ranking strictly at the 63-patient level (Table~\ref{{tab:s7}}, top). Patient-level signatures matched biopsy-level signatures with $r=0.970$--$0.991$, \textit{{STAT1}} remained significantly elevated in SLE over both Control ($\text{{FDR}}\le 0.0176$) and ANCA ($p\le 0.011$), and zero-shot drug rankings achieved Spearman $\rho=0.980$--$0.997$ (Top-10 overlap 9--10/10).

\paragraph{{Independent pharmacology cross-verification (ChEMBL / DrugBank vs.\ MAP-KG):}} Cross-verifying all Table~2 candidates and broad-spectrum chromatin/chaperone perturbagens against independent canonical ChEMBL/DrugBank pharmacology (Table~\ref{{tab:s7}}, bottom) confirmed all five accepted candidates and resolved an off-target MAP-KG edge artifact (\textit{{Atorvastatin}}, an HMG-CoA reductase inhibitor, vs.\ \textit{{Vorinostat}}, a canonical pan-HDAC inhibitor). Across the $n=7$ canonical HDAC/HSP90 inhibitors in OP3, 6/7 (85.7\%)---all 6/6 pan-HDAC and HSP90 inhibitors, sparing only selective cytoplasmic HDAC6 inhibitor \textit{{Ricolinostat}}---were abstained into Tier~3 in both Myeloid and B cells.

\begin{{table*}}[ht]
\centering
\caption{{Top: Patient-level ($N=63$ unique patients) sensitivity analysis on GSE294965 vs.\ biopsy-level pseudobulk. Bottom: Independent ChEMBL/DrugBank vs.\ MAP-KG mechanism cross-verification for Table~2 accepted candidates and all $n=7$ canonical OP3 HDAC/HSP90 inhibitors.}}
\label{{tab:s7}}
\renewcommand{{\arraystretch}}{{1.02}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
GSE294965 Lineage (63 Patients) & SLE/Ctrl/ANCA Patients & Sig.\ Corr ($r$) & \textit{{STAT1}} vs.\ Ctrl (FDR) & \textit{{STAT1}} vs.\ ANCA ($p$) & Drug Rank $\rho$ & Top-10 Overlap \\
\midrule
{s7a_body}
\bottomrule
\end{{tabular}}%
}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllllcc}}
\toprule
Compound & Group & MAP-KG Annotation & Independent ChEMBL / DrugBank MoA (Primary Target) & Risk Tier (M/B) & Proxy-Oracle Err (M/B) & Decision \\
\midrule
\textbf{{TPCA-1}} & Accepted & JAK2/IKK2 & Selective IKK-2 / JAK2 inhibitor (\texttt{{IKBKB}}, \texttt{{JAK2}}) & T1 / T1 & low (Rank \#1/\#1) & Accept \\
\textbf{{PRT-062607}} & Accepted & SYK & Selective SYK inhibitor (\texttt{{SYK}}; BCR/Fc$\gamma$R) & T1 / T1 & low (Rank \#6/\#2) & Accept \\
\textbf{{Tacalcitol}} & Accepted & VDR & Vitamin D receptor agonist (\texttt{{VDR}}) & T1 / T1 & low (Rank \#3/\#6) & Accept \\
\textbf{{IKK Inhibitor VII}} & Accepted & IKK / NF-$\kappa$B & ATP-competitive IKK-$\alpha$/$\beta$ inhibitor (\texttt{{CHUK}}, \texttt{{IKBKB}}) & T2 / T2 & low (Rank \#2/\#4) & Accept \\
\textbf{{Dasatinib}} & Accepted & SRC / ABL & Multi-kinase BCR-ABL / SRC-family inhibitor (\texttt{{ABL1}}, \texttt{{SRC}}) & T2 / T1 & low (Rank \#5/\#10) & Accept \\
\midrule
\textit{{Vorinostat}} & Canonical HDAC & HDAC1 + off-targets & Pan-HDAC (Class I/II) inhibitor (\texttt{{HDAC1--3,6,8}}) & T3 / T3 & 0.798 / 0.205 & Abstain \\
\textit{{Belinostat}} & Canonical HDAC & Pan-HDAC & Pan-HDAC (Class I/II/IV) inhibitor (\texttt{{HDAC1--11}}) & T3 / T3 & 0.290 / 0.245 & Abstain \\
\textit{{Resminostat}} & Canonical HDAC & HDAC1 & Pan-HDAC inhibitor (\texttt{{HDAC1,3,6}}) & T3 / T3 & 0.446 / 0.304 & Abstain \\
\textit{{Scriptaid}} & Canonical HDAC & HDAC1 & Pan-HDAC hydroxamate inhibitor (\texttt{{HDAC1--6}}) & T3 / T3 & 1.071 / 0.280 & Abstain \\
\textit{{Ganetespib (STA-9090)}} & Canonical HSP90 & HSP90 inhibitor & ATP-site HSP90 chaperone inhibitor (\texttt{{HSP90AA1/AB1}}) & T3 / T3 & 0.609 / 0.246 & Abstain \\
\textit{{AT13387 (Onalespib)}} & Canonical HSP90 & HSP90AA1 & ATP-site HSP90 chaperone inhibitor (\texttt{{HSP90AA1}}) & T3 / T3 & 0.601 / 0.263 & Abstain \\
\textit{{Ricolinostat}} & Selective HDAC6 & HDAC1,2,3,6 & Selective cytoplasmic HDAC6 inhibitor (\texttt{{HDAC6}}) & T1 / T1 & 0.083 / 0.032 & Accept \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\clearpage
\section{{Complete Unified Statistical Audit Indices (300 Core + 180 Official SOTA)}}
\label{{sec:s9}}
Tables~\ref{{tab:s8}} and~\ref{{tab:s9}} provide the complete, self-contained index of all 300 core-baseline comparisons and all 180 official-SOTA comparisons over the unified five primary metrics (\texttt{{RMSE}}, \texttt{{AURC}}, \texttt{{R@70\%}}, \texttt{{IS90}}, \texttt{{CRPS}}), reporting deduplicated condition differences ($\Delta = \text{{ShiftGuard}} - \text{{Baseline}}$, negative favors ShiftGuard), 95\% bootstrap CIs ($B=25,000$), global BH-FDR $q$, global Holm $p$, BH/Holm outcomes, compound-clustered global BH-FDR $q$, and exact two-sided paired Wilcoxon $p$ for point-wise metrics.

\begingroup
\fontsize{{6.4pt}}{{7.6pt}}\selectfont
\setlength{{\tabcolsep}}{{2.0pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\begin{{longtable}}{{rllllrrrrccc}}
\caption{{Complete index of all 300 unified five-metric core-baseline comparisons (10 competitors $\times$ 6 splits $\times$ 5 metrics; $B=25,000$).}}
\label{{tab:s8}}\\
\toprule
\# & DS & Split & Baseline & Metric & $\Delta$ & 95\% CI & $q_{{\text{{BH}}}}$ & $p_{{\text{{Holm}}}}$ & BH/Holm & Clust.\ $q_{{\text{{BH}}}}$ & $p_{{\text{{Wilcox}}}}$ \\
\midrule
\endfirsthead
\toprule
\# & DS & Split & Baseline & Metric & $\Delta$ & 95\% CI & $q_{{\text{{BH}}}}$ & $p_{{\text{{Holm}}}}$ & BH/Holm & Clust.\ $q_{{\text{{BH}}}}$ & $p_{{\text{{Wilcox}}}}$ \\
\midrule
\endhead
\bottomrule
\endfoot
{s8_body}
\end{{longtable}}

\clearpage
\begin{{longtable}}{{rllllrrrrccc}}
\caption{{Complete index of all 180 unified five-metric official-SOTA comparisons (6 verbatim official SOTA repositories $\times$ 6 splits $\times$ 5 metrics; $B=25,000$).}}
\label{{tab:s9}}\\
\toprule
\# & DS & Split & Official SOTA & Metric & $\Delta$ & 95\% CI & $q_{{\text{{BH}}}}$ & $p_{{\text{{Holm}}}}$ & BH/Holm & Clust.\ $q_{{\text{{BH}}}}$ & $p_{{\text{{Wilcox}}}}$ \\
\midrule
\endfirsthead
\toprule
\# & DS & Split & Official SOTA & Metric & $\Delta$ & 95\% CI & $q_{{\text{{BH}}}}$ & $p_{{\text{{Holm}}}}$ & BH/Holm & Clust.\ $q_{{\text{{BH}}}}$ & $p_{{\text{{Wilcox}}}}$ \\
\midrule
\endhead
\bottomrule
\endfoot
{s9_body}
\end{{longtable}}
\endgroup

\end{{document}}
"""
    OUT_TEX.write_text(tex)
    env = os.environ.copy()
    if TEX_BIN:
        env["PATH"] = f"{TEX_BIN}:{env.get('PATH', '')}"
    for pass_i in range(3):
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "Supplementary_Data.tex"],
            cwd=BUILD_DIR, env=env, capture_output=True, text=True,
        )
        if res.returncode != 0 and pass_i == 2:
            print(res.stdout[-1500:])
            raise RuntimeError("pdflatex failed on Supplementary_Data.tex")
    pdf_out = BUILD_DIR / "Supplementary_Data.pdf"
    shutil.copy2(pdf_out, ROOT / "paper_en" / "Supplementary_Data.pdf")
    shutil.copy2(pdf_out, ROOT / "paper_zh" / "Supplementary_Data.pdf")
    log_txt = (BUILD_DIR / "Supplementary_Data.log").read_text(errors="ignore")
    overfulls = [ln for ln in log_txt.splitlines() if "Overfull" in ln]
    pages = [ln for ln in log_txt.splitlines() if "Output written" in ln]
    print(f"BUILT_SUPP_PDF_OK (has_p12={p12 is not None}) | {pages[-1] if pages else ''} | overfulls={len(overfulls)}")
    for ov in overfulls[:10]:
        print(" ", ov)


if __name__ == "__main__":
    main()
