#!/usr/bin/env python3
"""Export exact verified metrics from local Stage 1 & Stage 3 audit bundles into PGFPlots .dat tables.

Zero hand-copied numbers: every coordinate in Figures 2-4 and Tables 1-2 is generated directly from:
  - audits/final_mvp_audit/go_nogo_audit_bundle.json
  - audits/final_mvp_audit/full_audit_{op3,sciplex3}.json
  - audits/stage3_ln_case_study/stage3_ln_case_study_bundle.json
  - audits/stage3_ln_case_study/stage3_ln_cov_calibration.json
  - audits/stage3_ln_case_study/stage3_ln_disease_shift_stress.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDITS = ROOT / "audits"
DATA_OUT = ROOT / "paper" / "figures" / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)


def flat(d: dict) -> dict:
    out = {}
    out.update(d.get("prediction_metrics", {}))
    out.update(d.get("uncertainty_metrics", {}))
    return out


def main() -> None:
    bundle = json.load((AUDITS / "final_mvp_audit" / "go_nogo_audit_bundle.json").open())["datasets"]
    fa_op3 = json.load((AUDITS / "final_mvp_audit" / "full_audit_op3.json").open())
    fa_sci = json.load((AUDITS / "final_mvp_audit" / "full_audit_sciplex3.json").open())
    ln_b = json.load((AUDITS / "stage3_ln_case_study" / "stage3_ln_case_study_bundle.json").open())
    ln_cov = json.load((AUDITS / "stage3_ln_case_study" / "stage3_ln_cov_calibration.json").open())
    ln_str = json.load((AUDITS / "stage3_ln_case_study" / "stage3_ln_disease_shift_stress.json").open())

    # 1. Fig 2A: double_ood AURC & IS90 across key models (OP3 & SciPlex3)
    models_2a = [
        ("routeA_final_full", "ShiftGuard"),
        ("zo1_retrieval_relhead", "Zo-1"),
        ("zo1_relhead_on_deepens", "Zo-1+DE"),
        ("deep_ensemble", "DeepEns"),
        ("map_kg", "MAP-KG"),
        ("heuristic_pred_norm", "PredNorm"),
        ("ridge", "Ridge"),
        ("cmonge", "CMonge"),
        ("pertdiff", "PertDiff"),
    ]
    lines = ["idx label op3_aurc op3_is90 sci_aurc sci_is90 op3_r70 sci_r70"]
    for idx, (mkey, label) in enumerate(models_2a, 1):
        om = bundle["op3"]["aggregated"]["double_ood"][mkey]
        sm = bundle["sciplex3"]["aggregated"]["double_ood"][mkey]
        lines.append(
            f"{idx} {label} {om['selective_prediction_aurc']['mean']:.4f} {om['winkler_interval_score_90']['mean']:.4f} "
            f"{sm['selective_prediction_aurc']['mean']:.4f} {sm['winkler_interval_score_90']['mean']:.4f} "
            f"{om['risk_at_cov_70']['mean']:.4f} {sm['risk_at_cov_70']['mean']:.4f}"
        )
    (DATA_OUT / "fig2a_double_ood.dat").write_text("\n".join(lines) + "\n")

    # 2. Fig 2B: 2,000-bootstrap win counts (/10 competitors) per split x metric
    splits_order = [
        ("op3", "drug_scaffold_split", "OP3-Drug"),
        ("op3", "unseen_cell_context", "OP3-Cell"),
        ("op3", "double_ood", "OP3-Double"),
        ("sciplex3", "drug_scaffold_split", "Sci-Drug"),
        ("sciplex3", "unseen_cell_context", "Sci-Cell"),
        ("sciplex3", "double_ood", "Sci-Double"),
    ]
    metrics_order = ["rmse", "risk_at_70", "risk_at_80", "is90", "crps"]
    lines = ["x y wins losses ties split metric"]
    for yi, (ds, sp, slabel) in enumerate(splits_order):
        comps = bundle[ds]["paired_bootstrap"][sp]["routeA_final_full"]
        for xi, met in enumerate(metrics_order):
            w = l = t = 0
            for comp, md in comps.items():
                if comp.startswith("routeA_"):
                    continue
                st = md[met]
                if st["ci95_hi"] < 0:
                    w += 1
                elif st["ci95_lo"] > 0:
                    l += 1
                else:
                    t += 1
            lines.append(f"{xi} {yi} {w} {l} {t} {slabel} {met}")
    (DATA_OUT / "fig2b_boot_heatmap.dat").write_text("\n".join(lines) + "\n")

    # 3. Fig 3A: 18-seed ablation win counts (/18)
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
    lines = ["idx metric ShiftGate CrossFit ShiftCal"]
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
        lines.append(f"{idx} {mlabel} " + " ".join(vals))
    (DATA_OUT / "fig3a_ablation_18seed.dat").write_text("\n".join(lines) + "\n")

    # 4. Fig 3B: OP3 donor x split RMSE (9 cells)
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
    lines = ["idx cell ShiftGuard NoGate DeepEns Ridge CMonge"]
    for idx, (dk, lbl) in enumerate(donor_keys, 1):
        md = pd_op3[dk]
        lines.append(
            f"{idx} {lbl} {md['routeA_final_full']['mean']:.4f} {md['routeA_final_no_shift_gate']['mean']:.4f} "
            f"{md['deep_ensemble']['mean']:.4f} {md['ridge']['mean']:.4f} {md['cmonge']['mean']:.4f}"
        )
    (DATA_OUT / "fig3b_op3_donors.dat").write_text("\n".join(lines) + "\n")

    # 5. Fig 4A: Stage 3 Risk Tier Stratification (Myeloid & B cells)
    ds_ln = ln_b["drug_screening_summary"]
    lines = ["idx tier mye_comp_err b_comp_err mye_rmse b_rmse"]
    for idx, (tk, tlbl) in enumerate(
        [("Tier1_HighConf", "Tier1"), ("Tier2_Moderate", "Tier2"), ("Tier3_Abstained", "Tier3")], 1
    ):
        mt = ds_ln["Myeloid"]["tier_stats"][tk]
        bt = ds_ln["B_cells"]["tier_stats"][tk]
        lines.append(
            f"{idx} {tlbl} {mt['mean_oracle_comp_err']:.4f} {bt['mean_oracle_comp_err']:.4f} "
            f"{mt['mean_oracle_gene_rmse']:.4f} {bt['mean_oracle_gene_rmse']:.4f}"
        )
    (DATA_OUT / "fig4a_ln_tiers.dat").write_text("\n".join(lines) + "\n")

    # 6. Fig 4B: Low-Rank Cov vs Diagonal IS90 & PICP90 on double_ood (7 LN signatures)
    sig_labels = [
        ("Spatial_Myeloid_SLE", "Sp-Mye"),
        ("Spatial_Myeloid_GlomNiche_SLE", "Sp-Glom"),
        ("Spatial_B_Plasma_SLE", "Sp-B"),
        ("Clinical_Glom_Active_LN", "Cl-GlmA"),
        ("Clinical_Glom_Refractory_NR2", "Cl-NR2"),
        ("Clinical_Glom_Remission_CR2_CR1", "Cl-Rem"),
        ("Clinical_TI_Active_LN", "Cl-TIA"),
    ]
    lines = ["idx sig diag_is90 cov_is90 diag_picp cov_picp diag_r70 cov_r70"]
    for idx, (sk, sl) in enumerate(sig_labels, 1):
        c_dbl = ln_cov["ln_signature_cov_comparison"]["double_ood"][sk]
        d0 = c_dbl["routeA_final_diag"]
        d1 = c_dbl["routeA_final_lowrank_cov"]
        lines.append(
            f"{idx} {sl} {d0['is90_s']:.4f} {d1['is90_s']:.4f} {d0['picp90_s']:.3f} {d1['picp90_s']:.3f} "
            f"{d0['risk_s_70']:.4f} {d1['risk_s_70']:.4f}"
        )
    (DATA_OUT / "fig4b_ln_cov_dbl.dat").write_text("\n".join(lines) + "\n")

    # 7. Fig 4C: Disease-state shift stress test (alpha 0..2.0)
    c_full_g = ln_str["variants"]["full"]["curves"]["SLE_GlomerularNiche_LineageMatched"]
    c_full_w = ln_str["variants"]["full"]["curves"]["SLE_WholeKidney_LineageMatched"]
    c_nocal_g = ln_str["variants"]["no_shift_cal"]["curves"]["SLE_GlomerularNiche_LineageMatched"]
    lines = ["alpha full_glom_abs full_whole_abs nocal_glom_abs full_glom_std nocal_glom_std"]
    for fg, fw, ng in zip(c_full_g, c_full_w, c_nocal_g):
        lines.append(
            f"{fg['alpha']:.2f} {100*fg['abstain_rate_at_healthy_tau70']:.2f} "
            f"{100*fw['abstain_rate_at_healthy_tau70']:.2f} {100*ng['abstain_rate_at_healthy_tau70']:.2f} "
            f"{fg['cal_std_rms_mean']:.5f} {ng['cal_std_rms_mean']:.5f}"
        )
    (DATA_OUT / "fig4c_ln_stress.dat").write_text("\n".join(lines) + "\n")

    print("EXPORTED_DAT_FILES:", sorted(p.name for p in DATA_OUT.glob("*.dat")))


if __name__ == "__main__":
    main()
