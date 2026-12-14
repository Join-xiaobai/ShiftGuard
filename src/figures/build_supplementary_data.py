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
    shutil.copy2(AUD / "route_a_upgrade/fig_s2_conformal_patient_stability.png", BUILD_DIR / "fig_s2_conformal_patient_stability.png")
    uni = json.loads((AUD / "unified_p0_audit/unified_p0_audit.json").read_text())
    fa_op3 = json.loads((AUD / "final_mvp_audit/full_audit_op3.json").read_text())
    fa_sci = json.loads((AUD / "final_mvp_audit/full_audit_sciplex3.json").read_text())
    eff = json.loads((AUD / "final_mvp_audit/stage41_efficiency_bench.json").read_text())
    p15 = json.loads((AUD / "p1_experiments/p1_5_patient_level_gse294965.json").read_text())
    ln_sens = json.loads((AUD / "stage3_ln_case_study/stage3_ln_p1_sensitivity_moa.json").read_text())["ln_sensitivity_and_moa"]

    p12_path = AUD / "p1_experiments/p1_12_covariance_sensitivity.json"
    p12 = json.loads(p12_path.read_text()) if p12_path.exists() else None
    cov14_dedup = json.loads((AUD / "route_a_upgrade/a1_s7_dedup_bootstrap_25k.json").read_text())
    pat_boot = json.loads((AUD / "route_a_upgrade/a2_patient_bootstrap_ranking.json").read_text())
    conf_recal = json.loads((AUD / "route_a_upgrade/a3_pilot_conformal_recalibration.json").read_text())
    pat_de = json.loads((AUD / "route_a_upgrade/a4_patient_level_de_full.json").read_text())
    neg_ctrl = json.loads((AUD / "route_a_upgrade/a5_ln_negative_control.json").read_text())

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
                def fmt_msd(col_idx: int) -> str:
                    m = float(a[:, col_idx].mean())
                    sd = float(a[:, col_idx].std())
                    if sd < 1e-12:
                        return f"{m:.4f}$\\pm$0$^*$"
                    if sd < 0.00005:
                        return f"{m:.4f}$\\pm${sd:.1e}"
                    return f"{m:.4f}$\\pm${sd:.4f}"
                prefix = f"\\multirow{{3}}{{*}}{{\\textbf{{{ds_lbl}}} \\texttt{{{sp_lbl}}}}}" if idx_m == 0 else ""
                s4_rows.append(
                    f"{prefix} & {mlbl} & {a[0,0]:.4f}/{a[1,0]:.4f}/{a[2,0]:.4f} & "
                    f"{fmt_msd(0)} & {fmt_msd(1)} & {fmt_msd(2)} & {fmt_msd(3)} & {fmt_msd(4)} \\\\"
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

    # ---- Table S8a: P1-5 / A4 63-patient GSE294965 full patient-level DE sensitivity ----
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
        nd_sc = pat_de["niches"][sk]["sle_vs_ctrl"]
        nd_sa = pat_de["niches"][sk]["sle_vs_anca"]
        st_c = nd_sc["key_genes"]["STAT1"]
        st_a = nd_sa["key_genes"]["STAT1"]
        s7a_rows.append(
            f"{lbl} & {sv['n_pat_sle']}/{sv['n_pat_ctrl']}/{sv['n_pat_anca']} & "
            f"{nd_sc['n_welch_fdr05']} / {nd_sc['n_mwu_fdr05']} & "
            f"$+{st_c['diff']:.3f}$ ({st_c['welch_fdr']:.2e} / {st_c['mwu_fdr']:.2e}) & "
            f"$+{st_a['diff']:.3f}$ ({st_a['welch_fdr']:.3f} / {st_a['mwu_fdr']:.3f}) & "
            f"{sv['pearson_r']:.4f} & {dv['spearman_rho']:.4f} ({dv['top10_overlap']}/10) \\\\"
        )
    s7a_body = "\n".join(s7a_rows)

    # ---- Table S7: Seed-deduplicated + compound-clustered B=25,000 14-item LN pathway covariance audit ----
    sig_short = {
        "Spatial_Myeloid_SLE": "Spatial Myeloid SLE",
        "Spatial_Myeloid_GlomNiche_SLE": "Spatial Myeloid GlomNiche",
        "Spatial_B_Plasma_SLE": "Spatial B/Plasma SLE",
        "Clinical_Glom_Active_LN": "Clinical Glom Active LN",
        "Clinical_Glom_Refractory_NR2": "Clinical Glom Refractory NR2",
        "Clinical_Glom_Remission_CR2_CR1": "Clinical Glom Remission",
        "Clinical_TI_Active_LN": "Clinical TI Active LN",
    }
    s8_cov_rows = []
    for sp, sp_lbl in [("unseen_cell_context", "\\texttt{unseen\\_cell}"), ("double_ood", "\\texttt{double\\_ood}")]:
        for idx_s, (sig_k, sig_lbl) in enumerate(sig_short.items()):
            ev = cov14_dedup["per_eval"][f"{sp}::{sig_k}"]
            db_is = ev["dedup_boot"]["is90"]
            cb_is = ev["cluster_boot"]["is90"]
            cb_cr = ev["cluster_boot"]["crps"]
            prefix = f"\\multirow{{7}}{{*}}{{{sp_lbl}}}" if idx_s == 0 else ""
            w_is = db_is["diff"] < 0 and cb_is["p_holm_28"] < 0.05
            w_cr = ev["dedup_boot"]["crps"]["diff"] < 0 and cb_cr["p_holm_28"] < 0.05
            sig_flag = "W/W" if (w_is and w_cr) else "T"
            s8_cov_rows.append(
                f"{prefix} & {sig_lbl} & {ev['n_dedup']} ({ev['n_compounds']}) & "
                f"{ev['diag_is90']:.3f}$\\to${ev['lr_is90']:.3f} ({ev['is90_pct_change']:+.1f}\\%) & "
                f"[{db_is['ci95_lo']:.3f}, {db_is['ci95_hi']:.3f}] & {cb_is['p_holm_14']:.4f} & "
                f"{ev['diag_crps']:.4f}$\\to${ev['lr_crps']:.4f} & {cb_cr['p_holm_14']:.4f} & "
                f"{ev['diag_picp90']:.3f}$\\to${ev['lr_picp90']:.3f} & "
                f"{ev['diag_r70']:.4f}$\\to${ev['lr_r70']:.4f} & {sig_flag} \\\\"
            )
        s8_cov_rows.append("\\midrule")
    s8_cov_body = "\n".join(s8_cov_rows[:-1])

    # ---- Table S9: Few-Shot Pilot-Perturbation Conformal Recalibration ----
    s9_conf_rows = []
    ln_s = conf_recal["ln_pathway_summary"]
    for mkey, gkey, lbl in [
        ("LowRank_K64", "all14", "LN All-14 (Low-Rank $K=64$)"),
        ("LowRank_K64", "unseen_cell_7", "LN \\texttt{unseen\\_cell} (7 sigs, LR)"),
        ("LowRank_K64", "double_ood_7", "LN \\texttt{double\\_ood} (7 sigs, LR; non-exch.)"),
        ("Diagonal", "all14", "LN All-14 (Diagonal baseline)"),
    ]:
        blk = ln_s[mkey][gkey]
        for idx_m, m in enumerate([0, 5, 10, 20, 40]):
            v = blk[str(m)]
            p_lbl = f"\\multirow{{5}}{{*}}{{{lbl}}}" if idx_m == 0 else ""
            m_lbl = "0 (ZS)" if m == 0 else ("5 (expl.)" if m == 5 else str(m))
            s9_conf_rows.append(
                f"{p_lbl} & {m_lbl} & {v['picp90']:.4f}$\\pm${v['picp90_sd']:.4f} & "
                f"{v['mpiw90']:.4f} & {v['is90']:.4f} & {v['crps']:.4f} & {v['q_hat']:.3f} \\\\"
            )
        s9_conf_rows.append("\\midrule")
    # Compound-level strictly exchangeable conformal sensitivity (m>=10 >= ceil(1/alpha)-1)
    ln_cs = conf_recal["ln_pathway_compound_level_summary"]["LowRank_K64"]["all14"]
    for idx_m, m in enumerate([0, 10, 20, 40]):
        v = ln_cs[str(m)]
        p_lbl = "\\multirow{4}{*}{LN All-14 Comp.-Level (LR, $m\\ge 10$)}" if idx_m == 0 else ""
        m_lbl = "0 (ZS)" if m == 0 else str(m)
        s9_conf_rows.append(
            f"{p_lbl} & {m_lbl} & {v['picp90']:.4f}$\\pm${v['picp90_sd']:.4f} & "
            f"{v['mpiw90']:.4f} & {v['is90']:.4f} & {v['crps']:.4f} & {v['q_hat']:.3f} \\\\"
        )
    s9_conf_rows.append("\\midrule")
    gs = conf_recal["gene_level_summary"]
    for gkey, lbl, ms_list in [
        ("sciplex3::unseen_cell_context", "Gene SciPlex3 \\texttt{unseen\\_cell}", [0, 5, 10, 20, 40]),
        ("sciplex3::double_ood", "Gene SciPlex3 \\texttt{double\\_ood} (non-exch.)", [0, 5, 10, 20]),
        ("op3::unseen_cell_context", "Gene OP3 \\texttt{unseen\\_cell}", [0, 5, 10, 20, 40]),
        ("op3::double_ood", "Gene OP3 \\texttt{double\\_ood} (non-exch.)", [0, 5, 10]),
    ]:
        blk = gs[gkey]
        for idx_m, m in enumerate(ms_list):
            v = blk[str(m)]
            p_lbl = f"\\multirow{{{len(ms_list)}}}{{*}}{{{lbl}}}" if idx_m == 0 else ""
            m_lbl = "0 (ZS)" if m == 0 else ("5 (expl.)" if m == 5 else str(m))
            s9_conf_rows.append(
                f"{p_lbl} & {m_lbl} & {v['picp90']:.4f}$\\pm${v['picp90_sd']:.4f} & "
                f"{v['mpiw90']:.4f} & {v['is90']:.4f} & {v['crps']:.4f} & {v['q_hat']:.3f} \\\\"
            )
        s9_conf_rows.append("\\midrule")
    s9_conf_body = "\n".join(s9_conf_rows[:-1])

    # ---- Table S10: 25-Patient Stratified Bootstrap (B=1,000) Candidate Stability, Target & Mechanistic Overlap ----
    mech_axis = {
        "TPCA-1": ("IKBKB, JAK2", "Axis~1: IKK/NF-$\\kappa$B + JAK2 (shares \\texttt{IKBKB} w/ IKK-VII) $\\to$ STAT1/IFN"),
        "IKK Inhibitor VII": ("CHUK, IKBKB", "Axis~1: IKK-$\\alpha$/$\\beta$/NF-$\\kappa$B (shares \\texttt{IKBKB} w/ TPCA-1) $\\to$ inflammatory"),
        "PRT-062607": ("SYK", "Axis~2: BCR/Fc$\\gamma$R proximal kinase (w/ Dasatinib) $\\to$ B/myeloid IFN"),
        "Dasatinib": ("ABL1, SRC", "Axis~2: SRC/ABL proximal kinase (w/ PRT-062607) $\\to$ Fc$\\gamma$R/BCR"),
        "Tacalcitol": ("VDR", "Axis~3: VDR nuclear receptor $\\to$ indirect IFN/STAT1 attenuation"),
    }
    s10_pat_rows = []
    for cname in ["TPCA-1", "IKK Inhibitor VII", "PRT-062607", "Dasatinib", "Tacalcitol"]:
        mc = pat_boot["lineages"]["Myeloid"]["candidates"][cname]
        bc = pat_boot["lineages"]["B_cells"]["candidates"][cname]
        m_co, b_co = mc["dual_cohort_composite"], bc["dual_cohort_composite"]
        m_sp, b_sp = mc["spatial_only"], bc["spatial_only"]
        dt, axis_txt = mech_axis[cname]
        s10_pat_rows.append(
            f"\\textbf{{{cname}}} & {mc['prehoc_tier']}/{bc['prehoc_tier']} (100\\%) & "
            f"\\#{m_co['median_rank']:.0f} [{m_co['ci95_rank'][0]},{m_co['ci95_rank'][1]}] & "
            f"{m_co['top5_freq_pct']:.1f}\\% / {m_co['top10_freq_pct']:.1f}\\% & "
            f"\\#{b_co['median_rank']:.0f} [{b_co['ci95_rank'][0]},{b_co['ci95_rank'][1]}] & "
            f"{b_co['top5_freq_pct']:.1f}\\% / {b_co['top10_freq_pct']:.1f}\\% & "
            f"{m_sp['top10_freq_pct']:.1f}\\% / {b_sp['top10_freq_pct']:.1f}\\% & "
            f"\\texttt{{{dt}}} & {axis_txt} \\\\"
        )
    s10_pat_body = "\n".join(s10_pat_rows)

    # ---- Table S11: Computational Negative-Control & Specificity Audit (B=1,000 + ANCA Comparator) ----
    nc_m = neg_ctrl["lineages"]["Myeloid"]
    nc_b = neg_ctrl["lineages"]["B_cells"]
    nc_dl = neg_ctrl["dual_lineage_consensus"]
    nc_ref_m = nc_m["nc1_expr_matched_random"]["joint_5cand"]
    nc_ref_b = nc_b["nc1_expr_matched_random"]["joint_5cand"]
    nc_ref_dl = nc_dl["nc1_expr_matched_random"]
    s11_nc_rows = [
        (
            f"\\textbf{{Real Dual-Cohort LN (709 genes)}} & "
            f"\\textbf{{{nc_ref_m['real_mean_rank']:.1f}}} & \\textbf{{{nc_ref_m['real_top10_count']}/5}} & "
            f"\\textbf{{{nc_ref_b['real_mean_rank']:.1f}}} & \\textbf{{{nc_ref_b['real_top10_count']}/5}} & "
            f"\\textbf{{{nc_ref_dl['real_dual_lineage_rho']:.3f}}} & \\textbf{{{nc_ref_dl['real_5cand_dual_top10']}/5}} \\\\"
        ),
        "\\midrule",
    ]
    for nc_key, nc_lbl in [
        ("nc1_expr_matched_random", "NC-1: Expr.-Matched Random (DMSO deciles)"),
        ("nc2a_gene_perm_universe", "NC-2a: Gene-Label Perm.\\ (All 2,416 OP3 genes)"),
        ("nc2b_gene_perm_panel", "NC-2b: Gene-Label Perm.\\ (709 active LN panel)"),
    ]:
        jm = nc_m[nc_key]["joint_5cand"]
        jb = nc_b[nc_key]["joint_5cand"]
        jd = nc_dl[nc_key]
        s11_nc_rows.append(
            f"{nc_lbl} & {jm['null_mean_rank_median']:.1f} ($p={jm['emp_p_joint_mean_rank']:.3f}$) & "
            f"{jm['null_top10_count_mean']:.2f} ($p={jm['emp_p_joint_top10']:.3f}$) & "
            f"{jb['null_mean_rank_median']:.1f} ($p={jb['emp_p_joint_mean_rank']:.3f}$) & "
            f"{jb['null_top10_count_mean']:.2f} ($p={jb['emp_p_joint_top10']:.3f}$) & "
            f"{jd['null_dual_lineage_rho_mean']:.3f} ($p={jd['emp_p_dual_rho']:.3f}$) & "
            f"{jd['null_5cand_dual_top10_mean']:.3f} [0.0\\%] ($p={jd['emp_p_5cand_dual_top10']:.3f}$) \\\\"
        )
    s11_nc_body = "\n".join(s11_nc_rows)

    # Unified audit counts
    c_dd = uni["core_300"]["summary_dedup"]
    c_cl = uni["core_300"]["summary_cluster"]
    c_wx = uni["core_300"]["summary_wilcoxon_180"]
    s_dd = uni["sota_180"]["summary_dedup"]
    s_cl = uni["sota_180"]["summary_cluster"]
    s_wx = uni["sota_180"]["summary_wilcoxon_108"]

    s9_body = format_index_rows(AUD / "unified_p0_audit/table_s_index_core300.csv")
    s10_body = format_index_rows(AUD / "unified_p0_audit/table_s_index_sota180.csv")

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
\usepackage{{placeins}}
\emergencystretch=2em
\raggedbottom
\makeatletter
\setlength{{\@fptop}}{{0pt}}
\setlength{{\@fpsep}}{{8pt plus 2pt minus 2pt}}
\setlength{{\@fpbot}}{{0pt plus 1fil}}
\makeatother
\renewcommand{{\topfraction}}{{0.95}}
\renewcommand{{\bottomfraction}}{{0.95}}
\renewcommand{{\textfraction}}{{0.05}}
\renewcommand{{\floatpagefraction}}{{0.85}}
\setlength{{\textfloatsep}}{{8pt plus 2pt minus 2pt}}
\setlength{{\intextsep}}{{8pt plus 2pt minus 2pt}}
\setlength{{\abovecaptionskip}}{{3pt}}
\setlength{{\belowcaptionskip}}{{2pt}}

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

\noindent This Supplementary Data document accompanies the main manuscript and provides: (i) verbatim official SOTA repository versions, architectures, hyperparameters, pretraining policies, and compute budgets (Section~\ref{{sec:s1}}, Table~\ref{{tab:s1}}); (ii) zero-shot information boundaries, formal evaluation metric equations, multi-seed deduplication diagnostics, unified five-metric statistical audit summaries, and complete 300-row and 180-row per-comparison audit indices (Section~\ref{{sec:s2}}, Table~\ref{{tab:s2}}; Section~\ref{{sec:s10}}, Tables~\ref{{tab:s11}}--\ref{{tab:s12}}); (iii) all omitted core baselines and modular ablations (Section~\ref{{sec:s3}}, Table~\ref{{tab:s3}}); (iv) per-seed performance and variability diagnostics across frozen seeds \texttt{{42, 123, 2026}} (Section~\ref{{sec:s4}}, Table~\ref{{tab:s4}}); (v) calibration reliability diagrams across all six OOD splits (Section~\ref{{sec:s5}}, Fig.~\ref{{fig:s1}}); (vi) compute efficiency and low-rank scalability benchmarks (Section~\ref{{sec:s6}}, Table~\ref{{tab:s5}}); (vii) rank-$K$ sensitivity ($K\in\{{16,32,64,128,\text{{full}}\}}$), covariance estimator comparisons against Dense Sample Correlation, Ledoit--Wolf, and OAS, and the seed-deduplicated, compound-clustered $B=25,000$ 14-item LN pathway covariance audit (Section~\ref{{sec:s7}}, Tables~\ref{{tab:s6}}--\ref{{tab:s7}}); (viii) risk-tier definitions, reproducible LN pseudobulk/DE protocols, SLE disease-state shift stress-test methods, 63-patient DE sensitivity (parametric Welch and non-parametric Mann--Whitney U with BH-FDR), candidate training/scaffold exposure, and independent ChEMBL/DrugBank accession verification (Section~\ref{{sec:s8}}, Table~\ref{{tab:s8}}); and (ix) post-hoc few-shot pilot-perturbation conformal recalibration ($m\in\{{0,5,10,20,40\}}$; exact order statistic plus compound-level sensitivity) and 25-patient SLE-vs-Control stratified bootstrap ($B=1,000$; 19~SLE + 6~Control unique patients from the 63-patient GSE294965 atlas) candidate ranking stability with direct-target vs.\ downstream STAT1-axis mapping (Section~\ref{{sec:s9}}, Fig.~\ref{{fig:s2}}, Tables~\ref{{tab:s9}}--\ref{{tab:s10}}).

\section{{Official SOTA Fairness, Repository Commits, and Method Scoping}}
\label{{sec:s1}}
To ensure zero-leakage split parity across all six strict OOD splits (\texttt{{drug\_scaffold\_split}}, \texttt{{unseen\_cell\_context}}, \texttt{{double\_ood}} $\times$ OP3 and SciPlex3 $\times$ three frozen seeds), all six official repository SOTA architectures (\texttt{{STATE*}}, \texttt{{chemCPA*}}, \texttt{{PertDiff*}}, \texttt{{CMonge*}}, \texttt{{CellFlow*}}, and \texttt{{MAP*}}) were trained strictly from scratch on identical frozen source training/validation splits and gene universes ($G=2,416$ for OP3; $G=2,000$ for SciPlex3), using identical validation-only post-hoc variance scaling (floor variance + scalar validation calibration). No external pretrained perturbation checkpoints (e.g., foundation-model weights trained on corpora that could overlap held-out scaffolds or cell lines) were fine-tuned; accordingly, Table~1 and Table~\ref{{tab:s1}} measure matched-data zero-leakage performance rather than the absolute ceiling of externally pretrained foundation models, to which \textsc{{ShiftGuard}}'s risk-control modules are complementary.

\paragraph{{Scope relative to DECANT and ProReT:}} Contemporaneous \textit{{Bioinformatics}} 2026 methods \texttt{{DECANT}} (mechanism--context disentanglement) and \texttt{{ProReT}} (context-dependent transcriptional program spaces) address complementary point-prediction interpretability goals and do not output calibrated gene/pathway prediction intervals or selective abstention scores; accordingly, we adopt their matched-protocol benchmarking and independent-cohort auditing principles while concentrating direct uncertainty-quantification benchmarks on 16 calibrated baselines (10 core/heuristic methods + 6 verbatim official SOTA repositories).

\begin{{table}}[!htbp]
\centering
\caption{{Verbatim official repository SOTA architectures, verified Git commit hashes, pretraining policies, key hyperparameters, and 9-run mean wall-clock training times on one NVIDIA RTX~3090 (24~GB).}}
\label{{tab:s1}}
\renewcommand{{\arraystretch}}{{1.08}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llllllcc}}
\toprule
Model & Official Repo & Verified Commit (Date) & Verbatim Architecture Modules & Pretraining Policy & Key Training Hyperparameters & OP3 Time (s) & SciPlex3 Time (s) \\
\midrule
\texttt{{STATE*}} & \texttt{{ArcInstitute/state}} & \texttt{{9bbfe78a}} (2026-07-23) & \texttt{{StateTransitionPerturbationModel}} (GPT2 + Energy loss) & From scratch & \texttt{{hidden=256}}, 65 ep, AdamW \texttt{{lr=8e-4}}, cosine & 93.4 & 102.4 \\
\texttt{{chemCPA*}} & \texttt{{theislab/chemCPA}} & \texttt{{96f49a7f}} (2026-11-29) & \texttt{{ComPert}} adversarial AE + frozen Morgan/MACCS & From scratch & \texttt{{dim=64}}, 80 ep (pat.\ 12), \texttt{{adv\_steps=2}}, \texttt{{bs=128}} & 16.2 & 13.0 \\
\texttt{{PertDiff*}} & \texttt{{Panda-myj/PertDiff}} & \texttt{{073a92dd}} (2026-05-19) & \texttt{{DyT}} + \texttt{{CrossAttentionGeneWise}} (4H) + ControlNet + DDIM25 & From scratch & $T=200$, 85 ep, \texttt{{bs=32}}, AdamW \texttt{{lr=3e-4}} & 574.1 & 732.8 \\
\texttt{{CMonge*}} & \texttt{{AI4SCR/conditional-monge-gap}} & \texttt{{195f5cd1}} (2026-08-10) & JAX \texttt{{ConditionalPerturbationNetwork}} + \texttt{{ott-jax}} Monge gap & From scratch & \texttt{{hidden=[256,256]}}, 750 steps, \texttt{{bs=64}}, \texttt{{lr=1e-3}} & 30.1 & 43.9 \\
\texttt{{CellFlow*}} & \texttt{{theislab/CellFlow}} & \texttt{{78d35180}} (2026-12-01) & JAX \texttt{{ConditionalVelocityField}} + \texttt{{OTFlowMatching}} (\texttt{{diffrax}}) & From scratch & \texttt{{hidden=(256,256)}}, 1200 steps, \texttt{{bs=64}}, \texttt{{lr=1.5e-3}} & 45.2 & 37.2 \\
\texttt{{MAP*}} & \texttt{{MAGIC-AI4Med/MAP}} & \texttt{{629ebdc1}} (2026-09-29) & \texttt{{LlamaBidirectionalModel}} (4L/8H, NoRoPE) + \texttt{{MAP-KG}} priors & From scratch & \texttt{{dim\_emb=256}}, \texttt{{latent=512}}, 80 ep, \texttt{{bs=64}}, \texttt{{lr=8e-4}} & 25.9 & 43.8 \\
\texttt{{Zo-1}} (ref) & \texttt{{Zo-1}} preprint repo & \texttt{{176611fe}} (2026-12-02) & Closed-form chemical retrieval + 5-fold cross-fit Reliability Head & From scratch & Faithful implementation of 23-p.\ \texttt{{zo1-preprint.pdf}} & -- & -- \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\section{{Zero-Shot Inductive Boundary and Unified Statistical Audit Protocol}}
\label{{sec:s2}}
\paragraph{{Unified zero-shot vs.\ few-shot deployment definitions:}} Throughout the manuscript we distinguish four regimes: (i) \emph{{pure zero-shot inductive training}}, where feature scaling, PCA projection, 5-fold drug-grouped + LOCO cross-fitting, ensemble optimization, fallback weight selection ($\gamma_{{\text{{fb}}}}$), convex monotone calibration, and low-rank residual SVD ($\hat{{\mathbf{{R}}}}_\rho$) access \emph{{exclusively}} source-domain training and validation splits (zero unlabeled target controls, zero test compounds, zero external disease cohorts), and each test query $i$ is evaluated independently as $(\mathbf{{x}}_{{\text{{ctrl}},i}}, \mathbf{{e}}_{{\text{{sem}},i}}, \mathbf{{d}}_i)$ with no test-time adaptation; (ii) \emph{{cell-OOD zero-shot transfer}} (\texttt{{unseen\_cell\_context}} and Table~2 primary LN screening), where target cell contexts are completely unseen during training while screened compounds were observed in source T/NK (or \texttt{{A549}}/\texttt{{MCF7}}) training; (iii) \emph{{joint zero-shot}} (\texttt{{double\_ood}}), where both chemical scaffolds and target cell contexts are simultaneously held out; and (iv) \emph{{post-hoc few-shot pilot-perturbation conformal recalibration}} (Section~\ref{{sec:s9}}), an optional secondary deployment mode that keeps all \textsc{{ShiftGuard}} weights frozen and uses $m\in\{{5,10,20,40\}}$ disjoint target-cell pilot compounds solely to calibrate one scalar interval multiplier $\hat{{q}}_{{0.90}}^{{(m)}}$.

\paragraph{{Formal evaluation metric definitions:}} Let $y_{{i,g}}, \hat{{\mu}}_{{i,g}}, \hat{{\sigma}}_{{i,g}}$ denote the ground-truth differential response, predicted mean, and clipped predictive standard deviation ($\max(\hat{{\sigma}}_{{i,g}}, 10^{{-6}})$) for condition $i\in\{{1,\dots,N\}}$ and gene $g\in\{{1,\dots,G\}}$. Per-condition error and uncertainty are $e_i = \sqrt{{\frac{{1}}{{G}}\sum_{{g=1}}^G (y_{{i,g}}-\hat{{\mu}}_{{i,g}})^2}}$ and $u_i = \sqrt{{\frac{{1}}{{G}}\sum_{{g=1}}^G \hat{{\sigma}}_{{i,g}}^2}}$. Point accuracy is measured by $\text{{MRRMSE}}=\frac{{1}}{{N}}\sum_{{i=1}}^N e_i$ and $\text{{Top20-}}r=\frac{{1}}{{N}}\sum_{{i=1}}^N \operatorname{{corr}}(y_{{i,\mathcal{{T}}_{{20}}(i)}},\hat{{\mu}}_{{i,\mathcal{{T}}_{{20}}(i)}})$, where $\mathcal{{T}}_{{20}}(i)$ indexes the 20 genes with largest $|y_{{i,g}}|$. Selective prediction orders conditions by ascending uncertainty $u_{{\pi(1)}}\le\dots\le u_{{\pi(N)}}$, defining cumulative risk $r(k)=\frac{{1}}{{k}}\sum_{{j=1}}^k e_{{\pi(j)}}$ at coverage $c_k=k/N$, selective risk at target coverage $q\%$ as $\text{{R@}}q\% = r(\max(1,\operatorname{{round}}(qN/100)))$, error--uncertainty rank correlation $\rho=\operatorname{{Spearman}}(\{{u_i\}},\{{e_i\}})$, and $\text{{AURC}} = r(1)c_1 + \sum_{{k=2}}^N \frac{{r(k-1)+r(k)}}{{2}}(c_k - c_{{k-1}})$. For $90\%$ predictive intervals ($\alpha=0.10$, $z_{{0.90}}=\Phi^{{-1}}(0.95)\approx 1.6449$, half-width $h_{{i,g}}=z_{{0.90}}\hat{{\sigma}}_{{i,g}}$), $\text{{PICP-90}}=\frac{{1}}{{NG}}\sum_{{i,g}}\mathbb{{I}}[|y_{{i,g}}-\hat{{\mu}}_{{i,g}}|\le h_{{i,g}}]$, $\text{{MPIW-90}}=\frac{{1}}{{NG}}\sum_{{i,g}} 2h_{{i,g}}$, Winkler $\text{{IS}}_{{90}}=\frac{{1}}{{NG}}\sum_{{i,g}}[2h_{{i,g}}+\frac{{2}}{{\alpha}}(\max(\hat{{\mu}}_{{i,g}}-h_{{i,g}}-y_{{i,g}},0)+\max(y_{{i,g}}-\hat{{\mu}}_{{i,g}}-h_{{i,g}},0))]$, Gaussian $\text{{CRPS}}=\frac{{1}}{{NG}}\sum_{{i,g}}\hat{{\sigma}}_{{i,g}}[\zeta_{{i,g}}(2\Phi(\zeta_{{i,g}})-1)+2\phi(\zeta_{{i,g}})-\pi^{{-1/2}}]$ ($\zeta_{{i,g}}=(y_{{i,g}}-\hat{{\mu}}_{{i,g}})/\hat{{\sigma}}_{{i,g}}$), and $\text{{ECE}}=\frac{{1}}{{9}}\sum_{{q\in\{{0.1,\dots,0.9\}}}}|\widehat{{\text{{PICP}}}}(q)-q|$ using $z_q=\Phi^{{-1}}(0.5+q/2)$.

\paragraph{{Unified 5-metric audit and exact weighted bootstrap:}} Both Track~A (300 core tests: 10 competitors $\times$ 6 splits $\times$ 5 metrics) and Track~B (180 official-SOTA tests: 6 official SOTA $\times$ 6 splits $\times$ 5 metrics) are evaluated over the \emph{{identical}} five primary metrics: \texttt{{RMSE}}, \texttt{{AURC}}, \texttt{{Risk@70\%}}, \texttt{{IS90}}, and \texttt{{CRPS}} (complete per-comparison indices provided in Tables~\ref{{tab:s11}} and~\ref{{tab:s12}} below). Before resampling, per-condition errors and uncertainties are averaged across seeds for every unique biological condition \texttt{{(donor/replicate, cell\_type, compound, dose)}} so repeated test conditions in \texttt{{unseen\_cell\_context}} are counted at most once (Table~\ref{{tab:s2}}). Inside every bootstrap draw ($B=25,000$; both deduplicated-condition and compound-clustered block levels), set-level \texttt{{AURC}} and \texttt{{Risk@70\%}} are recomputed exactly in $O(N)$ using multiplicity weights $w_j$ and precomputed harmonic numbers $H_m=\sum_{{t=1}}^m 1/t$. Exact paired two-sided Wilcoxon signed-rank tests are computed on the three point-wise condition metrics (\texttt{{RMSE}}, \texttt{{IS90}}, \texttt{{CRPS}}: 180 core and 108 official-SOTA comparisons).

\begin{{table}}[!htbp]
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
\end{{table}}

\FloatBarrier
\clearpage
\section{{Omitted Core Baselines and Modular Ablations}}
\label{{sec:s3}}
\begin{{table}}[!htbp]
\centering
\caption{{Three-seed mean performance for ShiftGuard, its three modular ablations, and core/heuristic baselines omitted from main Table~1 for space.}}
\label{{tab:s3}}
\renewcommand{{\arraystretch}}{{0.86}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccccc}}
\toprule
Dataset / Split & Model & MRRMSE $\downarrow$ & Top20-$r$ $\uparrow$ & $\rho$ $\uparrow$ & AURC $\downarrow$ & R@70\% $\downarrow$ & PICP-90 & $\text{{IS}}_{{90}}$ $\downarrow$ & CRPS $\downarrow$ \\
\midrule
{s3_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\FloatBarrier
\section{{Per-Seed Performance and Seed-to-Seed Stability}}
\label{{sec:s4}}
Table~\ref{{tab:s4}} reports individual-seed MRRMSE and 3-seed mean $\pm$ SD across all six OOD splits. Note that in \texttt{{unseen\_cell\_context}}, the held-out target cell test set (Myeloid/B cells in OP3; \texttt{{K562}} in SciPlex3) is fixed identically across all three seeds rather than resampled by drug scaffold, so cross-seed variance reflects solely training/validation split and model initialization noise. Consequently, \textsc{{ShiftGuard}}'s 5-member shift-gated ensemble exhibits genuinely independent but ultra-small cross-seed variability on OP3 \texttt{{unseen\_cell}} (raw MRRMSE $= 0.097130 / 0.097091 / 0.097130$, $\text{{SD}}=1.8\times 10^{{-5}}$; $\text{{IS}}_{{90}}$ $\text{{SD}}=2.5\times 10^{{-4}}$), whereas \texttt{{Zo-1}} yields mathematically exact zero variance ($\pm 0^*$) because its closed-form chemical kernel operator and 5-fold cross-fitted ridge reliability head contain no stochastic optimization on a fixed partition.

\begin{{table}}[!htbp]
\centering
\caption{{Individual seed MRRMSE (\texttt{{42/123/2026}}) and 3-seed mean $\pm$ SD across key metrics, confirming that 3-seed means do not mask high cross-seed variance. Scientific notation denotes genuine non-zero $\text{{SD}}<5\times 10^{{-5}}$ on fixed-test \texttt{{unseen\_cell}} splits; $0^*$ marks mathematically deterministic closed-form \texttt{{Zo-1}} runs.}}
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
\end{{table}}

\FloatBarrier
\section{{Calibration Reliability Diagrams Across All Six OOD Regimes}}
\label{{sec:s5}}
Figure~\ref{{fig:s1}} plots nominal coverage levels ($10\%$--$95\%$) against empirical PICP across all six OP3 and SciPlex3 OOD splits. On SciPlex3 \texttt{{drug\_scaffold}} (mean calibration error $\text{{MCE}}=0.020$) and \texttt{{double\_ood}} ($\text{{MCE}}=0.054$), \textsc{{ShiftGuard}} tracks the ideal diagonal closely while \texttt{{Zo-1}} systematically under-covers. On SciPlex3 \texttt{{unseen\_cell}} (\texttt{{A549}}$\to$\texttt{{K562}}), \textsc{{ShiftGuard}} exhibits a smooth multiplicative scale gap ($\text{{PICP-90}}=0.802$, $\text{{MCE}}=0.048$ vs.\ \texttt{{Zo-1}} $0.732$), explaining why lightweight few-shot pilot-perturbation conformal recalibration closes this single scalar gap (Section~\ref{{sec:s9}}, Fig.~\ref{{fig:s2}}B, Table~\ref{{tab:s9}}). On OP3, lower nominal quantiles lie slightly above the diagonal because primary PBMC gene-level differential responses are zero-inflated and heavy-tailed, while at the operational $90\%$ level \textsc{{ShiftGuard}} restores calibrated coverage on \texttt{{unseen\_cell}} ($0.925$ vs.\ $0.830$ for \texttt{{Zo-1}}).

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=\textwidth]{{fig_s1_reliability_diagrams.png}}
\caption{{Calibration reliability diagrams (nominal coverage $10\%$--$95\%$ vs.\ empirical PICP; 3-seed mean $\pm$ 1 SD) across all six strict OOD splits on OP3 and SciPlex3 for \textsc{{ShiftGuard}}, \texttt{{w/o ShiftCal}}, \texttt{{Deep Ensemble}}, and \texttt{{Zo-1}}.}}
\label{{fig:s1}}
\end{{figure}}

\FloatBarrier
\section{{Compute Efficiency and Low-Rank Covariance Scalability}}
\label{{sec:s6}}
\paragraph{{Timing and memory measurement protocol:}} All benchmarks were executed on a single NVIDIA GeForce RTX~3090 (24~GB VRAM; PyTorch~2.5.1+cu124) on the \texttt{{double\_ood}} seed~42 split. End-to-end single-seed training wall-clock time (PCA + 5-fold cross-fitting + 5-member ensemble + L-BFGS-B calibration; 90.6~s on OP3, 115.5~s on SciPlex3) was timed with \texttt{{time.perf\_counter()}} bracketed by \texttt{{torch.cuda.synchronize()}} after \texttt{{torch.cuda.empty\_cache()}} and \texttt{{torch.cuda.reset\_peak\_memory\_stats()}}, with peak training VRAM recorded via \texttt{{torch.cuda.max\_memory\_allocated()}} (118.7~MB OP3; 131.0~MB SciPlex3). Ensemble forward-inference latency averaged 50 synchronized GPU repeats following 5 warmups (both full-batch $N_{{\text{{test}}}}$ and single-condition batch~$=1$) and 10 CPU repeats following 1 warmup. For pathway covariance scalability ($N=140$ conditions, $P=7$ pathways, $K=64$; Table~\ref{{tab:s5}}), GPU timings (\texttt{{float32}}) averaged 30 synchronized repeats after 5 low-rank / 3 dense warmups, CPU timings (\texttt{{numpy float64}}) averaged 3 low-rank / 2 dense repeats (dense omitted at $G=10,000$), and parameter storage reports exact \texttt{{float64}} footprint ($8(GK+G)$ vs.\ $8G^2$ bytes), excluding disk I/O.

\begin{{table}}[!htbp]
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
\end{{table}}

\section{{\texorpdfstring{{Rank-$K$}}{{Rank-K}} Sensitivity, Covariance Estimator Benchmarks, and 14-Item LN Audit}}
\label{{sec:s7}}
To isolate the contribution of validation-only CV-shrunk low-rank residual correlation $\hat{{\mathbf{{R}}}}_\rho$, we benchmarked $K\in\{{16,32,64,128,\text{{full}}\}}$ alongside dense $O(G^2)$ covariance baselines---Diagonal ($\mathbf{{I}}_G$), unregularized Dense Sample Correlation, analytical Ledoit--Wolf shrinkage, and Oracle Approximating Shrinkage (OAS)---strictly on the same frozen validation residuals across all 14 LN pathway evaluations (7 signatures $\times$ \texttt{{unseen\_cell\_context}} and \texttt{{double\_ood}}; Table~\ref{{tab:s6}}). Across the $16\times$ rank span ($K=16$ to full rank), pathway $\text{{IS}}_{{90}}$ varies by $<0.6\%$ ($2.055$--$2.067$) and CRPS by $<0.1\%$ ($0.1848$--$0.1850$), while selective pathway risk saturates at $K=64$ ($\text{{R@70\%}}=0.2016$) and $K=128$ ($\text{{R@70\%}}=0.2011$, $\text{{IS}}_{{90}}=2.0624$; $K=64$ wins $2/14$ $\text{{IS}}_{{90}}$ and $1/14$ CRPS head-to-head vs.\ $K=128$). We therefore retain $K=64$ as a practical accuracy--memory/speed default that halves rank storage and runtime relative to $K=128$ with $<0.25\%$ difference in $\text{{IS}}_{{90}}$ and $\text{{R@70\%}}$.

\paragraph{{Transparent estimator trade-off and residual pathway under-coverage:}} Unregularized dense sample correlation ($\rho_{{\text{{shrink}}}}=0$) yields wider intervals and lower All-14 $\text{{IS}}_{{90}}$ ($1.9488$), CRPS ($0.1827$), and higher coverage ($\text{{PICP-90}}=0.733$; $K=64$ wins $0/14$ on $\text{{IS}}_{{90}}$/CRPS), but incurs three practical liabilities: rank-deficient singularity when $N_{{\text{{va}}}}\ll G$, worse selective risk ranking ($\text{{R@70\%}}=0.2035$ vs.\ $0.2016$ for $K=64$), and quadratic $O(G^2)$ storage/compute ($762.9$ vs.\ $4.96$~MB and $22.7\times$ slower GPU propagation at $G=10,000$). Among all well-conditioned, positive-definite shrinkage estimators, \textsc{{ShiftGuard}} ($K=64$) outperforms both analytical Ledoit--Wolf and OAS overall ($\text{{IS}}_{{90}}$ $2.0665$ vs.\ $2.1124/2.0768$; $\text{{R@70\%}}$ $0.2016$ vs.\ $0.2040/0.2046$) and decisively under \texttt{{double\_ood}} ($2.2796$ vs.\ $2.4652/2.3985$), where small validation sample sizes cause Frobenius-optimal shrinkage to over-shrink ($\alpha_{{\text{{LW}}}}=0.52$--$0.57$). Furthermore, Table~\ref{{tab:s6}} reports 3-seed pooled averages across the GPU estimator sweep (All-14 $\text{{PICP-90}}$: $0.534\to 0.682$; $\text{{IS}}_{{90}}=2.0665$), whereas Table~\ref{{tab:s7}} and Section~\ref{{sec:s9}} report seed-deduplicated condition-level means (All-14 $\text{{PICP-90}}$: $0.540\to 0.688$; $\text{{IS}}_{{90}}=2.0093$; B-cell drug-level $0.885$; \textbf{{28/28}} compound-clustered global Holm wins on $\text{{IS}}_{{90}}$ and CRPS). In both aggregations, \emph{{residual zero-shot under-coverage below nominal $0.90$ persists}} under cross-lineage and double OOD shifts, which is empirically closed by post-hoc few-shot pilot-perturbation conformal recalibration in Section~\ref{{sec:s9}} (Table~\ref{{tab:s9}}). {s6_note}

\begin{{table}}[!htbp]
\centering
\caption{{Rank-$K$ sensitivity ($K=16,32,64,128,\text{{full}}$) and head-to-head covariance estimator comparison across all 14 LN pathway evaluations (7 signatures $\times$ 2 OOD splits). Rightmost column reports head-to-head wins of \textsc{{ShiftGuard}} ($K=64$) out of 14 evaluations on $\text{{IS}}_{{90}}$ and CRPS.}}
\label{{tab:s6}}
\renewcommand{{\arraystretch}}{{1.04}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccc}}
\toprule
Estimator & Complexity & Shrinkage & All-14 $\text{{IS}}_{{90}}$ $\downarrow$ & All-14 CRPS $\downarrow$ & All-14 PICP-90 & All-14 R@70\% $\downarrow$ & \texttt{{double\_ood}} $\text{{IS}}_{{90}}$ & $K=64$ Wins ($\text{{IS}}_{{90}}$ ; CRPS) \\
\midrule
{s6_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{table}}[!htbp]
\centering
\caption{{Seed-deduplicated, compound-clustered ($B=25,000$) audit of all 14 LN pathway covariance evaluations (7 independent LN signatures $\times$ \texttt{{unseen\_cell}} and \texttt{{double\_ood}}), eliminating 3-seed pseudo-replication to match Tables~\ref{{tab:s2}}, \ref{{tab:s11}}, and \ref{{tab:s12}}. Reports unique condition count $n$ (unique compound clusters $C$), Diagonal ($\mathbf{{I}}_G$) $\to$ \textsc{{ShiftGuard}} Low-Rank ($K=64$) $\text{{IS}}_{{90}}$ and CRPS, deduplicated 95\% bootstrap CIs ($\Delta=\text{{LR}}-\text{{Diag}}$), compound-clustered 14-test Holm-adjusted $p$-values, deduplicated PICP-90 and R@70\%, and global 28-test compound-clustered Holm outcome (W/W: \textbf{{28/28, 100\%, 0 losses}} across both condition and compound-cluster levels).}}
\label{{tab:s7}}
\renewcommand{{\arraystretch}}{{1.00}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrcrrcrccc}}
\toprule
OOD Split & LN Pathway Signature & $n$ ($C$) & $\text{{IS}}_{{90}}$ (Diag$\to$LR, $\Delta\%$) & Dedup 95\% CI & Clust.\ $p_{{\text{{Holm}}}}$ & CRPS (Diag$\to$LR) & Clust.\ $p_{{\text{{Holm}}}}$ & PICP-90 & R@70\% & Holm-28 \\
\midrule
{s8_cov_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\FloatBarrier
\section{{Risk-Tier Protocol, LN Bioinformatics, SLE Shift Stress Test, 63-Patient DE, and MoA Audit}}
\label{{sec:s8}}
\paragraph{{Exact risk score $\hat{{u}}$ and pre-hoc Tier~1--3 thresholds:}} For each candidate compound $d$ evaluated in a held-out primary lineage (Myeloid or B cells across $\mathcal{{I}}_d$ donor$\times$seed conditions), we aggregate calibrated gene-level standard deviations via RMS, $\bar{{\sigma}}_{{d,g}}=\sqrt{{\frac{{1}}{{|\mathcal{{I}}_d|}}\sum_{{i\in\mathcal{{I}}_d}}\hat{{\sigma}}_{{i,g}}^2}}$, and define the compound risk score as the whole-transcriptome RMS uncertainty $\hat{{u}}_d=\sqrt{{\frac{{1}}{{G}}\sum_{{g=1}}^G \bar{{\sigma}}_{{d,g}}^2}}$ (while pathway-level selective risk uses $\hat{{\sigma}}_{{S,\text{{cov}},i}}$). Strictly pre-hoc---before inspecting any LN signature or OP3 ground truth---each lineage's candidate pool is partitioned by empirical quantiles $(q_{{50}}, q_{{70}})$ of $\{{\hat{{u}}_d\}}$ into Tier~1 ($\hat{{u}}_d\le q_{{50}}$, high-confidence accept), Tier~2 ($q_{{50}}<\hat{{u}}_d\le q_{{70}}$, moderate-confidence accept), and Tier~3 ($\hat{{u}}_d>q_{{70}}$, abstained). The $70\%$ acceptance boundary matches our primary \texttt{{R@70\%}} benchmark operating point, and coverage sensitivity across $50\%/60\%/70\%/80\%/100\%$ confirmed monotonic accepted-MAE progression. Accepted Tier~1/2 candidates are ranked by conservative $90\%$ lower confidence bound $\text{{LCB}}_{{90}}=\hat{{S}}_d - 1.645\,\hat{{\sigma}}_{{\text{{comp}},d}}$ on the $\ell_2$-normalized composite dual-cohort vector $\mathbf{{w}}_{{\text{{comp}}}}\propto \mathbf{{w}}_{{\text{{Spatial\_SLE}}}}+\mathbf{{w}}_{{\text{{Clin\_Glom\_Active}}}}+\mathbf{{w}}_{{\text{{Clin\_Glom\_Remiss}}}}$.

\paragraph{{Reproducible LN pseudobulk and differential expression workflow:}} For \textbf{{GSE294965}} (3,218,210 Xenium cells, 153 biopsies, 403 OP3-overlapping genes), immune lineages were grouped from \texttt{{celltype\_l1}} into Myeloid (\texttt{{MAC}}, \texttt{{MDC}}, \texttt{{Mono}}, \texttt{{cDC}}, \texttt{{pDC}}, \texttt{{cycMNP}}) and B/Plasma (\texttt{{B}}, \texttt{{PL}}), with glomerular/periglomerular niche defined by \texttt{{is\_in\_glom}} $\vee$ \texttt{{is\_in\_periglom}}. Raw CSR counts were streamed and summed per \texttt{{(lineage, niche, disease, Biopsy\_ID)}} slot, filtering to slots with $\ge 20$ cells and normalizing to $\log(1+\text{{CP10K}})$. Differential expression between SLE and Control (and SLE vs.\ ANCA specificity controls) used two-sided Welch's $t$-tests (\texttt{{equal\_var=False}}) with Benjamini--Hochberg FDR control; biopsy-level $\Delta\log(1+\text{{CP10K}})$ vectors were mapped onto the 2,416 OP3 HVGs and $\ell_2$-normalized ($\|\mathbf{{w}}\|_2=1$). For \textbf{{GSE200306}} (460 Glom / 444 TI overlapping genes), author-published linear-model contrast estimates (\texttt{{Active\_LN}} $=$ mean of \texttt{{CR1/PR1/NR1\_vs\_Normal}}; \texttt{{Refractory}} $=$ \texttt{{NR2\_vs\_Normal}}; \texttt{{Remission}} $=$ negated \texttt{{CR2\_vs\_CR1}} so $S=-\mathbf{{w}}^\top\boldsymbol{{\Delta}}$ measures therapeutic concordance) were identically mapped and $\ell_2$-normalized.

\paragraph{{SLE disease-state shift stress test (Fig.~4C):}} To evaluate risk-gating behavior under progressive autoimmune tissue shifts without retraining, we froze \textsc{{ShiftGuard}}, \texttt{{no\_shift\_cal}}, and \texttt{{no\_shift\_gate}} models trained strictly on OP3 T/NK cells (\texttt{{unseen\_cell\_context}}, seed~42). For every held-out healthy PBMC Myeloid and B-cell condition $i$, we injected lineage-matched GSE294965 biopsy-level spatial disease shifts $\boldsymbol{{\Delta}}_{{\text{{LN}},i}}^{{\text{{Xenium}}}}\in\mathbb{{R}}^{{2,416}}$ (non-zero on the 403 OP3-overlapping Xenium genes) across four regimes---SLE glomerular/periglomerular niche, SLE whole-kidney, ANCA glomerulonephritis, and a norm-matched random orthogonal 403-gene control (lineage-matched for SLE)---forming shifted baselines $\mathbf{{x}}_{{\text{{ctrl}},i}}(\alpha)=\max(\mathbf{{0}},\,\mathbf{{x}}_{{\text{{ctrl}},i}}^{{\text{{PBMC}}}}+\alpha\boldsymbol{{\Delta}}_{{\text{{LN}},i}}^{{\text{{Xenium}}}})$ for $\alpha\in\{{0,0.25,0.50,0.75,1.00,1.50,2.00\}}$. Each $\mathbf{{x}}_{{\text{{ctrl}},i}}(\alpha)$ was propagated strictly forward through the frozen training PCA, $k$-NN cell shift $d_{{\text{{cell}}}}$, bounded shift $s_{{\text{{cell}}}}$, expression-support ratio, and Module~2 cross-fit reliability head. Freezing the healthy abstention threshold $\tau_{{70}}$ at $\alpha=0$ (70th percentile of per-condition RMS $\hat{{\sigma}}_i$), we tracked abstention rate $\Pr(\hat{{u}}_i(\alpha)>\tau_{{70}})$ across $\alpha$.

\paragraph{{Complete 63-patient DE sensitivity (parametric Welch + non-parametric Mann--Whitney U):}} Across the 153 biopsy sections in GSE294965, 151 sections contained annotated immune cells and mapped to 63 unique patients (\texttt{{Patient\_Sample\_ID}}: 19~SLE, 6~Control, 32~ANCA, and 6~GBM; 1--5 biopsies/patient, median 2.0). The 6~GBM patients are excluded from SLE vs.\ Control (25 patients: 19~SLE + 6~Control) and SLE vs.\ ANCA (51/48 patients) contrasts, and 3~ANCA patients with $<20$ pooled glomerular/periglomerular myeloid cells were excluded solely by the pre-specified \texttt{{min\_cells=20}} QC filter (zero manual exclusions). Repeating pseudobulk DE strictly at the unique-patient level with both two-sided Welch's $t$-tests and non-parametric two-sided Mann--Whitney U tests (each with BH-FDR across all 480 Xenium genes; Table~\ref{{tab:s8}} top) confirmed broad patient-level DEGs (Welch/MWU $\text{{FDR}}<0.05$: 159/186 Whole-Kidney Myeloid, 95/128 Glomerular Myeloid, 43/90 B/Plasma for SLE vs.\ Ctrl; 151/173, 97/148, 95/143 for SLE vs.\ ANCA), strong signature concordance with biopsy-level vectors ($r=0.970$--$0.991$), preserved \textit{{STAT1}} significance over Control (Welch $\text{{FDR}}\le 0.0176$ in all three niches; MWU $\text{{FDR}}\le 0.0147$ in whole-kidney Myeloid and B/Plasma, $p=0.0252$ in GlomNiche) and over ANCA (\emph{{both}} Welch $\text{{FDR}}\le 0.0402$ and MWU $\text{{FDR}}\le 0.0367$ across all three niches), and near-identical drug rankings ($\rho=0.980$--$0.997$; Top-10 overlap 9--10/10).

\paragraph{{Candidate training exposure and ChEMBL/DrugBank accession verification:}} Primary LN candidate prioritization (Table~2; 140 Myeloid / 139 B-cell compounds) operates under OP3 \texttt{{unseen\_cell\_context}}---cell-OOD zero-shot transfer where target primary Myeloid and B cells are unseen during training while screened compounds were observed in source T/NK training. Table~\ref{{tab:s8}} (bottom) additionally records each compound's exact Bemis--Murcko scaffold holdout status across all three frozen \texttt{{double\_ood}} seeds (\texttt{{42/123/2026}}): two accepted candidates (\textit{{Dasatinib}} in seed~123; \textit{{PRT-062607}} in seed~2026) and four abstained pan-HDAC/HSP90 perturbagens (\textit{{Resminostat}} and \textit{{Ganetespib}} in seed~42; \textit{{AT13387}} in seed~123; \textit{{Belinostat}} in seed~2026) are further audited under joint zero-shot holdout (\texttt{{TE}}). Cross-verifying every compound against exact ChEMBL (matched via OP3 canonical SMILES/InChIKey) and DrugBank accessions confirmed all five accepted candidates and resolved an off-target MAP-KG edge artifact (\textit{{Atorvastatin}}, an HMG-CoA reductase inhibitor, vs.\ \textit{{Vorinostat}}, \texttt{{CHEMBL98 / DB02546}}). Across $n=7$ canonical HDAC/HSP90 inhibitors in OP3, 6/7 (85.7\%)---all 6/6 pan-HDAC and HSP90 inhibitors, sparing only selective cytoplasmic HDAC6 inhibitor \textit{{Ricolinostat}}---were abstained into Tier~3 in both Myeloid and B cells.

\begin{{table}}[!htbp]
\centering
\caption{{Top: Complete patient-level ($N=63$ unique patients across 151 immune-annotated biopsies; 6~GBM excluded from SLE contrasts; 3~ANCA patients $<20$ cells in glomerular myeloid niche) DE sensitivity on GSE294965 reporting both parametric Welch's $t$-test and non-parametric Mann--Whitney U (MWU) BH-FDR statistics alongside biopsy concordance. Bottom: Candidate training/scaffold exposure (\texttt{{unseen\_cell}}: cell-OOD zero-shot, T/NK train; \texttt{{double\_ood}} seeds \texttt{{42/123/2026}}: \texttt{{TR}}=train, \texttt{{VA}}=val, \texttt{{TE}}=held-out test scaffold) and verified ChEMBL/DrugBank accessions for Table~2 accepted candidates and all $n=7$ canonical OP3 HDAC/HSP90 inhibitors.}}
\label{{tab:s8}}
\renewcommand{{\arraystretch}}{{1.02}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
GSE294965 Niche (63-Patient Atlas) & SLE/Ctrl/ANCA & DEGs W/MWU & \textit{{STAT1}} vs.\ Ctrl (W / MWU FDR) & \textit{{STAT1}} vs.\ ANCA (W / MWU FDR) & Sig.\ $r$ & Rank $\rho$ (Top-10) \\
\midrule
{s7a_body}
\bottomrule
\end{{tabular}}%
}}

\vspace{{6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllllcccc}}
\toprule
Compound & Group & ChEMBL / DrugBank ID & Independent MoA (Primary Target) & MAP-KG & \texttt{{double\_ood}} (42/123/2026) & Tier (M/B) & Proxy-Oracle Err (M/B) & Decision \\
\midrule
\textbf{{TPCA-1}} & Accepted & \texttt{{CHEMBL257167}} / \texttt{{DB17058}} & Selective IKK-2 / JAK2 inhibitor (\texttt{{IKBKB}}, \texttt{{JAK2}}) & JAK2/IKK2 & TR / VA / TR & T1 / T1 & low (Rank \#1/\#1) & Accept \\
\textbf{{PRT-062607}} & Accepted & \texttt{{CHEMBL2177736}} / N/A & Selective SYK inhibitor (\texttt{{SYK}}; BCR/Fc$\gamma$R) & SYK & TR / TR / \textbf{{TE}} & T1 / T1 & low (Rank \#6/\#2) & Accept \\
\textbf{{Tacalcitol}} & Accepted & \texttt{{CHEMBL2105611}} / \texttt{{DB13689}} & Vitamin D receptor agonist (\texttt{{VDR}}) & VDR & VA / TR / TR & T1 / T1 & low (Rank \#3/\#6) & Accept \\
\textbf{{IKK Inhibitor VII}} & Accepted & \texttt{{CHEMBL200027}} / N/A & ATP-competitive IKK-$\alpha$/$\beta$ inhibitor (\texttt{{CHUK}}, \texttt{{IKBKB}}) & IKK/NF-$\kappa$B & VA / TR / TR & T2 / T2 & low (Rank \#2/\#4) & Accept \\
\textbf{{Dasatinib}} & Accepted & \texttt{{CHEMBL1421}} / \texttt{{DB01254}} & Multi-kinase BCR-ABL / SRC inhibitor (\texttt{{ABL1}}, \texttt{{SRC}}) & SRC/ABL & VA / \textbf{{TE}} / TR & T2 / T1 & low (Rank \#5/\#10) & Accept \\
\midrule
\textit{{Vorinostat}} & Pan-HDAC & \texttt{{CHEMBL98}} / \texttt{{DB02546}} & Pan-HDAC Class I/II inhibitor (\texttt{{HDAC1-3,6,8}}) & HDAC1+off & TR / TR / TR & T3 / T3 & 0.798 / 0.205 & Abstain \\
\textit{{Belinostat}} & Pan-HDAC & \texttt{{CHEMBL408513}} / \texttt{{DB05015}} & Pan-HDAC Class I/II/IV inhibitor (\texttt{{HDAC1-11}}) & Pan-HDAC & TR / VA / \textbf{{TE}} & T3 / T3 & 0.290 / 0.245 & Abstain \\
\textit{{Resminostat}} & Pan-HDAC & \texttt{{CHEMBL4296717}} / \texttt{{DB12392}} & Pan-HDAC inhibitor (\texttt{{HDAC1,3,6}}) & HDAC1 & \textbf{{TE}} / TR / TR & T3 / T3 & 0.446 / 0.304 & Abstain \\
\textit{{Scriptaid}} & Pan-HDAC & \texttt{{CHEMBL96051}} / \texttt{{DB17053}} & Pan-HDAC hydroxamate inhibitor (\texttt{{HDAC1-6}}) & HDAC1 & VA / TR / TR & T3 / T3 & 1.071 / 0.280 & Abstain \\
\textit{{Ganetespib (STA-9090)}} & HSP90 & \texttt{{CHEMBL2103879}} / \texttt{{DB12047}} & ATP-site HSP90 inhibitor (\texttt{{HSP90AA1/AB1}}) & HSP90 & \textbf{{TE}} / TR / TR & T3 / T3 & 0.609 / 0.246 & Abstain \\
\textit{{AT13387 (Onalespib)}} & HSP90 & \texttt{{CHEMBL1214827}} / \texttt{{DB06306}} & ATP-site HSP90 inhibitor (\texttt{{HSP90AA1}}) & HSP90AA1 & TR / \textbf{{TE}} / TR & T3 / T3 & 0.601 / 0.263 & Abstain \\
\textit{{Ricolinostat}} & Sel.\ HDAC6 & \texttt{{CHEMBL2364628}} / \texttt{{DB12376}} & Selective cytoplasmic HDAC6 inhibitor (\texttt{{HDAC6}}) & HDAC1,2,3,6 & TR / TR / TR & T1 / T1 & 0.083 / 0.032 & Accept \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\FloatBarrier
\section{{Few-Shot Conformal Recalibration, 25-Patient Stability, and Computational Negative Controls}}
\label{{sec:s9}}
\paragraph{{Simulated-deployment few-shot pilot-perturbation conformal recalibration (theoretical guarantee vs.\ empirical coverage):}} Whereas primary \textsc{{ShiftGuard}} operates strictly zero-shot ($m=0$, zero target perturbations), we also evaluate a \emph{{simulated-deployment}} few-shot recalibration regime in which $m\in\{{5,10,20,40\}}$ held-out reference compounds are profiled in the target cell context. Critically, all calibration ground-truth residuals here come from held-out OP3 primary Myeloid/B-cell (or SciPlex3 cancer cell-line) perturbation responses projected onto frozen LN signatures---this is simulated deployment rather than pilot drug calibration conducted in human LN kidney biopsies. Because unperturbed DMSO controls carry zero perturbation ($\boldsymbol{{\Delta}}\equiv \mathbf{{0}}$), conformal residuals require labeled pilot perturbations rather than controls alone. Strictly post-hoc on frozen \textsc{{ShiftGuard}} predictions across compound-disjoint splits ($R=200$ draws for LN pathways; $R=30$ draws $\times$ 3 seeds for gene-level OOD), we compute the exact finite-sample split-conformal order statistic $\hat{{q}}_{{0.90}}^{{(m)}}=r_{{(k)}}$ at $k=\min(n_{{\text{{cal}}}},\lceil(n_{{\text{{cal}}}}+1)(1-\alpha)\rceil)$ over sorted nonconformity scores $\{{|S_i-\hat{{S}}_i|/\hat{{\sigma}}_i\}}_{{i\in\mathcal{{C}}_m}}$, and evaluate $[\hat{{S}}_j\pm\hat{{q}}_{{0.90}}^{{(m)}}\hat{{\sigma}}_j]$ and rescaled Gaussian CRPS ($\tilde{{\sigma}}_j=(\hat{{q}}_{{0.90}}^{{(m)}}/z_{{0.90}})\hat{{\sigma}}_j$) on strictly disjoint held-out compounds $\mathcal{{T}}_m$ (Fig.~\ref{{fig:s2}}A--B, Table~\ref{{tab:s9}}). Three theoretical distinctions govern interpretation: (i)~at $m=5$ pilot compounds, the 90\% split-conformal rank is $k=\lceil 6\times 0.9\rceil=6>5$, so truncating at the maximum order statistic $r_{{(5)}}$ provides a distribution-free compound-level lower bound of only $5/6=83.3\%$ (not 90\%); hence $m=5$ rows in Table~\ref{{tab:s9}} are explicitly flagged as \emph{{exploratory}} empirical results; (ii)~at $m\in\{{10,20,40\}}$ ($m\ge\lceil 1/\alpha\rceil-1=9$), compound-level calibration satisfies finite-sample 90\% coverage requirements under exchangeability (\texttt{{unseen\_cell}}); and (iii)~under \texttt{{double\_ood}} novel-scaffold shifts, strict exchangeability does not hold, so reported \texttt{{double\_ood}} PICP-90 values represent \emph{{empirical coverage}} rather than distribution-free guarantees. Empirically, across all 14 LN pathway evaluations, $m=10$--$40$ pilot compounds close the residual zero-shot under-coverage gap to $0.900$--$0.904$ (vs.\ $0.688$ at $m=0$; exploratory $m=5$: $0.905$) while cutting All-14 $\text{{IS}}_{{90}}$ by $17.1\%$--$21.4\%$ ($2.008\to 1.665/1.593/1.578$) and improving CRPS ($0.1814\to 0.1795/0.1761/0.1759$); strictly compound-level recalibration at $m\in\{{10,20,40\}}$ confirms $\text{{PICP-90}}: 0.778\to 0.917/0.907/0.902$ ($\text{{IS}}_{{90}}: 1.561\to 1.450/1.390$ at $m=20/40$). Low-rank covariance dominates zero-shot ($m=0$: $\text{{IS}}_{{90}}$ $2.008$ vs.\ $2.563$) and small-pilot regimes ($m\le 20$: $\hat{{q}}=3.35$ vs.\ $5.07$, $\text{{IS}}_{{90}}$ $1.593$ vs.\ $1.605$), whereas at $m=40$ a per-pathway scalar largely absorbs the diagonal ratio ($1.578$ vs.\ $1.571$). At the gene level, $m=10$ closes \texttt{{SciPlex3 unseen\_cell}} ($\text{{PICP-90}}: 0.802\to 0.900\pm 0.009$, $\text{{IS}}_{{90}}: 0.580\to 0.564$) and tightens \texttt{{OP3 unseen\_cell}} ($\text{{MPIW-90}}$ $-20.8\%$, $\text{{PICP-90}}: 0.925\to 0.901$), whereas non-exchangeable \texttt{{OP3 double\_ood}} incurs a modest sharpness trade-off ($\text{{IS}}_{{90}}$ $0.505\to 0.516$).

\paragraph{{25-patient SLE-vs-Control bootstrap stability, mechanistic overlap, and four-layer interpretation boundary:}} To test whether Table~2 LN candidate rankings depend on patient cohort composition, we performed $B=1,000$ stratified patient-level bootstrap resamples of the 25~SLE and Control unique patients in GSE294965 (19~SLE + 6~Control with replacement from the 63-patient atlas, keeping biopsies per patient intact), recomputing spatial DE signatures and frozen \textsc{{ShiftGuard}} Tier~1/2 $\text{{LCB}}_{{90}}$ rankings in every replicate (Fig.~\ref{{fig:s2}}C, Table~\ref{{tab:s10}}). Rankings were highly stable (dual-cohort Spearman $\rho=0.9973$ [95\% CI $0.9908$--$0.9994$] in Myeloid and $0.9961$ [$0.9850$--$0.9993$] in B cells; spatial-only $\rho=0.9867$ [$0.9513$--$0.9970$] and $0.9682$ [$0.8487$--$0.9946$]), with \textit{{TPCA-1}} \#1 in $100.0\%$ of resamples ($[1,1]$), $90.9\%$--$100\%$ Top-10 inclusion across all five candidates, $100\%$ pre-hoc tier invariance, and $3/4/5/5$ (Myeloid) and $4/4/5/5$ (B cells) retained across $50\%/60\%/70\%/80\%$ coverage thresholds. Crucially, Table~\ref{{tab:s10}} separates direct pharmacological targets from downstream LN transcriptional associations and explicitly documents \emph{{mechanistic overlap}}: the five prioritized compounds do \emph{{not}} represent five independent pathways, instead converging onto three overlapping immune-signaling axes---Axis~1 (IKK/NF-$\kappa$B--JAK2: \textit{{TPCA-1}} and \textit{{IKK Inhibitor VII}} share direct target \texttt{{IKBKB}}), Axis~2 (BCR/Fc$\gamma$R proximal kinases: \textit{{PRT-062607}} [\texttt{{SYK}}] and \textit{{Dasatinib}} [\texttt{{SRC/ABL}}]), and Axis~3 (VDR nuclear receptor: \textit{{Tacalcitol}}, indirect IFN/\textit{{STAT1}} attenuation). Finally, our LN interpretation strictly separates four evidentiary layers: (1)~disease-associated gene expression (GSE294965 spatial atlas, GSE200306 serial clinical biopsies, and 63-patient Welch/MWU DE converging on \textit{{STAT1}}), (2)~model-predicted perturbation direction and primary-immune proxy-Oracle verification in OP3 Myeloid/B cells, (3)~ChEMBL/DrugBank-verified direct drug targets and pathway overlap, and (4)~in-vivo therapeutic efficacy in human LN, which \emph{{cannot}} be established from these datasets and requires dedicated experimental validation. To test whether the five candidates reflect generic high-amplitude or inflammation-panel artifacts rather than LN-signature specificity, we ran $B=1,000$ computational negative controls on frozen Tier~1/2 predictions (Table~\ref{{tab:s11}}): expression-decile-matched random gene sets from unperturbed OP3 DMSO baselines (\texttt{{op3\_donor\_ctrl.npy}}), genome-wide gene-label permutations (2,416 genes), and active-panel permutations (709 genes). Across all three nulls, zero of 1,000 random draws reproduced 5/5 dual-lineage Top-10 enrichment ($p=0.001$; null mean $0.050$--$0.074$), dual-lineage concordance collapsed ($\rho=0.297$--$0.368$ vs.\ real $0.880$, $p=0.001$), and every candidate achieved empirical $\text{{LCB}}_{{90}}$ $p\le 0.002$ (null median ranks \#41--\#84). Relative to ANCA glomerulonephritis spatial myeloid signatures (NC-3), broad myeloid inflammation yielded high overall concordance ($\rho=0.934$), yet all five candidates still ranked higher on SLE than ANCA (\textit{{TPCA-1}} \#6 vs.\ \#18, \textit{{Tacalcitol}} \#2 vs.\ \#8, \textit{{IKK-VII}} \#3 vs.\ \#5, \textit{{Dasatinib}} \#8 vs.\ \#14, \textit{{PRT-062607}} \#23 vs.\ \#30).

\begin{{figure}}[!htbp]
\centering
\vspace{{-2pt}}
\includegraphics[width=0.96\textwidth]{{fig_s2_conformal_patient_stability.png}}
\vspace{{-2pt}}
\caption{{Post-hoc few-shot pilot-perturbation conformal recalibration (exact order statistic $k=\lceil(n_{{\text{{cal}}}}+1)(1-\alpha)\rceil$) and 25-patient SLE-vs-Control bootstrap ranking stability. (A) LN pathway empirical coverage (PICP-90, mean $\pm$ 1 SD across $R=200$ compound-disjoint splits) vs.\ pilot compound budget $m\in\{{0,5,10,20,40\}}$ for Low-Rank ($K=64$) and Diagonal propagation under \texttt{{unseen\_cell}} and \texttt{{double\_ood}}. (B) Gene-level pilot conformal coverage across \texttt{{SciPlex3}} and \texttt{{OP3}} OOD splits ($R=30\times 3$ seeds). (C) 25-patient SLE-vs-Control stratified bootstrap ($B=1,000$; 19~SLE + 6~Control unique patients from GSE294965) dual-cohort median ranks, 95\% rank CIs, and Top-10 inclusion frequencies (M/B) for all five accepted LN candidates.}}
\label{{fig:s2}}
\end{{figure}}

\begin{{table}}[!htbp]
\centering
\caption{{Simulated-deployment post-hoc few-shot pilot-perturbation conformal recalibration ($m\in\{{0,5,10,20,40\}}$ strictly compound-disjoint pilot drugs calibrated on held-out OP3 primary Myeloid/B or SciPlex3 perturbations, not in-vivo LN kidney biopsies; exact order statistic $k=\min(n,\lceil(n+1)(1-\alpha)\rceil)$) across LN pathways ($R=200$ draws) and gene-level OOD regimes ($R=30\times 3$ seeds). \textbf{{Theoretical vs.\ empirical note:}} $m=5$ (\texttt{{5 (expl.)}}) is exploratory because compound-level $k=\lceil 5.4\rceil=6>5$ truncates at the max residual (distribution-free bound $5/6=83.3\%$, not 90\%); $m\in\{{10,20,40\}}$ satisfies 90\% finite-sample requirements under exchangeable \texttt{{unseen\_cell}}; \texttt{{double\_ood}} (\texttt{{non-exch.}}) reports empirical coverage without a distribution-free guarantee. \texttt{{OP3 double\_ood}} has $\sim 20$ test compounds/seed ($m\le 10$ preserves $\ge 5$ disjoint test compounds).}}
\label{{tab:s9}}
\renewcommand{{\arraystretch}}{{0.82}}
\small
\resizebox{{0.92\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Regime / Propagation & Pilot $m$ & PICP-90 (Mean$\pm$SD) & MPIW-90 & $\text{{IS}}_{{90}}$ $\downarrow$ & CRPS $\downarrow$ & $\hat{{q}}_{{0.90}}$ \\
\midrule
{s9_conf_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{table}}[!htbp]
\centering
\caption{{25-patient SLE-vs-Control stratified bootstrap ($B=1,000$; 19~SLE + 6~Control unique patients from GSE294965) Tier~1/2 candidate ranking stability with pre-hoc tier invariance, direct pharmacological target, and mechanistic overlap across three convergent immune axes (not five independent pathways; hypothesis generation only, not clinical efficacy proof).}}
\label{{tab:s10}}
\renewcommand{{\arraystretch}}{{0.98}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccclll}}
\toprule
Candidate & Tier M/B (Inv.) & Mye Med [95\% CI] & Mye Top-5 / 10 & B Med [95\% CI] & B Top-5 / 10 & Sp-Only Top-10 M/B & Direct Target & Convergent Axis / Overlap $\to$ Downstream LN Link \\
\midrule
{s10_pat_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{table}}[!htbp]
\centering
\caption{{Computational negative-control specificity audit ($B=1,000$ draws) on frozen \textsc{{ShiftGuard}} Tier~1/2 LN prioritization (Myeloid $n=98$, B cells $n=97$, shared $n=95$; 709 active dual-cohort LN genes). NC-1 matches gene count and OP3 unperturbed DMSO expression deciles (\texttt{{op3\_donor\_ctrl.npy}}); NC-2a/2b permute signed LN weights across all 2,416 OP3 genes or strictly within the 709-gene panel. Across all 3 nulls and both lineages, per-candidate empirical $\text{{LCB}}_{{90}}$ $p\le 0.002$ (null median ranks \#41--\#84). NC-3 (myeloid spatial SLE vs.\ ANCA nephritis) shows shared autoimmune inflammation ($\rho=0.934$) with consistently stronger SLE enrichment across all 5 candidates (\textit{{TPCA-1}} \#6 vs.\ \#18; \textit{{Tacalcitol}} \#2 vs.\ \#8; \textit{{IKK-VII}} \#3 vs.\ \#5; \textit{{Dasatinib}} \#8 vs.\ \#14; \textit{{PRT-062607}} \#23 vs.\ \#30).}}
\label{{tab:s11}}
\renewcommand{{\arraystretch}}{{0.96}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
Control Regime ($B=1,000$) & Mye Mean Rank (Null Med) & Mye Top-10 ($p$) & B Mean Rank (Null Med) & B Top-10 ($p$) & Dual-Lin.\ $\rho$ ($p$) & Dual 5-Cand Top-10 ($p$) \\
\midrule
{s11_nc_body}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\FloatBarrier
\clearpage
\section{{Complete Unified Statistical Audit Indices (300 Core + 180 Official SOTA)}}
\label{{sec:s10}}
Tables~\ref{{tab:s12}} and~\ref{{tab:s13}} provide the complete, self-contained index of all 300 core-baseline comparisons and all 180 official-SOTA comparisons over the unified five primary metrics (\texttt{{RMSE}}, \texttt{{AURC}}, \texttt{{R@70\%}}, \texttt{{IS90}}, \texttt{{CRPS}}), reporting deduplicated condition differences ($\Delta = \text{{ShiftGuard}} - \text{{Baseline}}$, negative favors ShiftGuard), 95\% bootstrap CIs ($B=25,000$), global BH-FDR $q$, global Holm $p$, BH/Holm outcomes, compound-clustered global BH-FDR $q$, and exact two-sided paired Wilcoxon $p$ for point-wise metrics.

\begingroup
\fontsize{{6.2pt}}{{7.2pt}}\selectfont
\setlength{{\tabcolsep}}{{2.0pt}}
\renewcommand{{\arraystretch}}{{0.90}}
\begin{{longtable}}{{rllllrrrrccc}}
\caption{{Complete index of all 300 unified five-metric core-baseline comparisons (10 competitors $\times$ 6 splits $\times$ 5 metrics; $B=25,000$).}}
\label{{tab:s12}}\\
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
{s9_body}
\end{{longtable}}

\clearpage
\begin{{longtable}}{{rllllrrrrccc}}
\caption{{Complete index of all 180 unified five-metric official-SOTA comparisons (6 verbatim official SOTA repositories $\times$ 6 splits $\times$ 5 metrics; $B=25,000$).}}
\label{{tab:s13}}\\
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
{s10_body}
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
