#!/usr/bin/env python3
"""Unified P1 Reviewer-Proofing Experiments (Zero Model Retraining of Core Architecture):
  - P1-1: Rank sensitivity K in {16, 32, 64, 128, full-rank} for low-rank residual covariance
  - P1-2: Covariance estimator comparison (Diagonal, Dense Sample Corr, Ledoit-Wolf, OAS, ShiftGuard Low-Rank K=64)
  - P1-3: Calibration reliability diagrams (nominal 10%..95% vs empirical PICP across all 6 OP3/SciPlex3 splits)
  - P1-5: Patient-level pseudobulk sensitivity check on GSE294965 (N=63 unique Patient_Sample_ID vs N=153 Biopsy_ID)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.covariance import LedoitWolf, OAS

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))
sys.path.insert(0, str(BASE / "scripts" / "ln_case_study"))

from common_features import encode_cell_descriptions, featurize_smiles, fit_ctrl_pca, get_split_masks  # noqa: E402
from run_ln_case_study import (  # noqa: E402
    eval_scalar_signature_metrics,
    extract_gse200306_signatures,
)
from run_ln_cov_calibration import (  # noqa: E402
    fit_frozen_final_and_get_val_test,
    fit_lowrank_residual_corr_val_only,
    propagate_pathway_std_lowrank,
)
from run_route_a_final import fit_crossfit_reliability_module, query_crossfit_module  # noqa: E402


OUT_DIR = BASE / "results" / "p1_experiments"


def propagate_dense_corr(gene_std: np.ndarray, w: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Exact dense O(G^2) pathway std: sqrt(v_i^T R v_i) where v_i = gene_std[i] * w."""
    v = np.maximum(gene_std, 1e-6) * w[None, :]  # (N, G)
    vr = v @ R  # (N, G)
    var = np.sum(vr * v, axis=1)
    return np.sqrt(np.maximum(var, 1e-12))


def fit_dense_baselines(va_true: np.ndarray, va_pred: np.ndarray, va_std: np.ndarray) -> dict[str, Any]:
    """Fit Diagonal, Dense Sample Corr, Ledoit-Wolf Corr, and OAS Corr strictly on validation residuals."""
    n_va, n_g = va_true.shape
    z_raw = (va_true - va_pred) / np.maximum(va_std, 1e-6)
    z_clip = np.clip(z_raw, -6.0, 6.0)
    col_rms = np.sqrt(np.mean(z_clip**2, axis=0, keepdims=True))
    z_u = z_clip / np.maximum(col_rms, 1e-4)  # unit RMS -> diag(R_sample) == 1

    # Unregularized sample correlation
    R_sample = (z_u.T @ z_u) / float(n_va)
    np.fill_diagonal(R_sample, 1.0)

    # Ledoit-Wolf analytical shrinkage on unit-RMS residuals (assume_centered=True keeps unit diagonal)
    lw = LedoitWolf(assume_centered=True).fit(z_u)
    lw_shrink = float(lw.shrinkage_)
    R_lw = (1.0 - lw_shrink) * R_sample + lw_shrink * np.eye(n_g, dtype=np.float64)
    np.fill_diagonal(R_lw, 1.0)

    # OAS analytical shrinkage
    oas = OAS(assume_centered=True).fit(z_u)
    oas_shrink = float(oas.shrinkage_)
    R_oas = (1.0 - oas_shrink) * R_sample + oas_shrink * np.eye(n_g, dtype=np.float64)
    np.fill_diagonal(R_oas, 1.0)

    return {
        "R_sample": R_sample,
        "R_lw": R_lw,
        "lw_shrinkage": round(lw_shrink, 5),
        "R_oas": R_oas,
        "oas_shrinkage": round(oas_shrink, 5),
    }


def run_p1_3_reliability_diagrams() -> dict[str, Any]:
    """Compute exact nominal vs empirical coverage curves (10%..95%) across all 6 OP3/SciPlex3 splits."""
    print("=== [P1-3] Computing Calibration Reliability Diagrams ===", flush=True)
    nominals = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    z_crit = [float(stats.norm.ppf(0.5 + 0.5 * q)) for q in nominals]
    models = ["routeA_final_full", "routeA_final_no_shift_cal", "deep_ensemble", "zo1_retrieval_relhead"]
    splits = ["drug_scaffold_split", "unseen_cell_context", "double_ood"]
    seeds = [42, 123, 2026]

    out: dict[str, Any] = {"nominal_levels": nominals, "splits": {}}
    for ds in ["op3", "sciplex3"]:
        search_dirs = [
            BASE / "results" / f"week3_{ds}" / "preds",
            BASE / "results" / f"week3_zo1_{ds}" / "preds",
            BASE / "results" / f"stage1_final_{ds}" / "preds",
        ]
        for sp in splits:
            key = f"{ds}::{sp}"
            out["splits"][key] = {}
            for m in models:
                per_seed_covs = []
                per_seed_ece = []
                for s in seeds:
                    prefix = f"{ds}_{sp}_seed{s}_"
                    npz_p = None
                    for sd in search_dirs:
                        cand_p = sd / f"{prefix}{m}.npz"
                        if cand_p.exists():
                            npz_p = cand_p
                            break
                    if npz_p is None:
                        raise FileNotFoundError(f"Missing {prefix}{m}.npz in {search_dirs}")
                    arr = np.load(npz_p)
                    yt = arr["y_true"].astype(np.float64)
                    yp = arr["y_pred_mean"].astype(np.float64)
                    ys = np.maximum(arr["y_pred_std"].astype(np.float64), 1e-6)
                    abs_z = np.abs(yt - yp) / ys
                    covs = [float(np.mean(abs_z <= zc)) for zc in z_crit]
                    per_seed_covs.append(covs)
                    per_seed_ece.append(float(np.mean([abs(c - q) for c, q in zip(covs, nominals)])))
                mat = np.array(per_seed_covs, dtype=np.float64)
                out["splits"][key][m] = {
                    "mean_cov": [round(float(x), 5) for x in mat.mean(axis=0)],
                    "sd_cov": [round(float(x), 5) for x in mat.std(axis=0, ddof=0)],
                    "mean_abs_cal_err": round(float(np.mean(per_seed_ece)), 5),
                }
    print("  P1-3 complete.", flush=True)
    return out


def run_p1_5_patient_level_gse294965() -> dict[str, Any]:
    """Aggregate GSE294965 strictly at Patient_Sample_ID level (N=63 unique patients) and test robustness."""
    print("=== [P1-5] Patient-Level Pseudobulk Sensitivity Check on GSE294965 ===", flush=True)
    t0 = time.time()
    h5_path = BASE / "data/ln_gse294965/GSE294965_processed_data.h5ad"
    op3_genes = pd.read_csv(BASE / "data/processed/op3/op3_genes.csv")["gene"].astype(str).tolist()
    op3_gene_idx = {g: i for i, g in enumerate(op3_genes)}

    with h5py.File(h5_path, "r") as f:
        def read_cat(name: str) -> tuple[np.ndarray, np.ndarray]:
            g = f["obs"][name]
            cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
            codes = g["codes"][:]
            return cats, codes

        pat_cats, pat_codes = read_cat("Patient_Sample_ID")
        biop_cats, biop_codes = read_cat("Biopsy_ID")
        dis_cats, dis_codes = read_cat("Disease")
        ct_cats, ct_codes = read_cat("celltype_l1")
        in_glom = f["obs"]["is_in_glom"][:].astype(bool)
        in_peri = f["obs"]["is_in_periglom"][:].astype(bool)
        glom_niche = in_glom | in_peri

        # Gene names in var
        var_g = f["var"]
        if "_index" in var_g:
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g["_index"][:]]
        else:
            k0 = [k for k in var_g.keys() if "gene" in k.lower() or "name" in k.lower()][0]
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g[k0][:]]

        # Patient-to-disease & biopsy-per-patient audit
        pat_dis = {}
        pat_biops = {}
        for p_i in range(len(pat_cats)):
            m = pat_codes == p_i
            if np.any(m):
                d_vals = np.unique(dis_codes[m])
                pat_dis[pat_cats[p_i]] = dis_cats[d_vals[0]]
                pat_biops[pat_cats[p_i]] = int(len(np.unique(biop_codes[m])))
        dis_patient_counts = pd.Series(list(pat_dis.values())).value_counts().to_dict()
        biops_per_pat = list(pat_biops.values())
        print(f"  Patients by disease: {dis_patient_counts}; biopsies/patient min={min(biops_per_pat)}, median={np.median(biops_per_pat):.1f}, max={max(biops_per_pat)}", flush=True)

        # Map Myeloid and B/Plasma celltype_l1 codes (exact match to run_ln_case_study.py)
        myeloid_set = {"MAC", "MDC", "Mono", "cDC", "pDC", "cycMNP"}
        b_set = {"B", "PL"}
        myeloid_codes = {i for i, c in enumerate(ct_cats) if c in myeloid_set}
        b_codes = {i for i, c in enumerate(ct_cats) if c in b_set}

        is_mye = np.isin(ct_codes, list(myeloid_codes))
        is_b = np.isin(ct_codes, list(b_codes))
        is_mye_glom = is_mye & glom_niche

        n_pat = len(pat_cats)
        n_xg = len(x_genes)
        sums_mye = np.zeros((n_pat, n_xg), dtype=np.float64)
        cnt_mye = np.zeros(n_pat, dtype=np.int64)
        sums_mye_g = np.zeros((n_pat, n_xg), dtype=np.float64)
        cnt_mye_g = np.zeros(n_pat, dtype=np.int64)
        sums_b = np.zeros((n_pat, n_xg), dtype=np.float64)
        cnt_b = np.zeros(n_pat, dtype=np.int64)

        # Stream X in chunks (CSR or dense)
        X_grp = f["X"]
        n_cells = len(pat_codes)
        chunk = 100000
        if isinstance(X_grp, h5py.Group) and "indptr" in X_grp:
            indptr = X_grp["indptr"][:]
            indices_ds = X_grp["indices"]
            data_ds = X_grp["data"]
            from scipy.sparse import csr_matrix
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                p0, p1 = int(indptr[s]), int(indptr[e])
                sub_ip = indptr[s : e + 1] - p0
                mat = csr_matrix((data_ds[p0:p1], indices_ds[p0:p1], sub_ip), shape=(e - s, n_xg))
                pc = pat_codes[s:e]
                for mask_sub, sums_arr, cnt_arr in [
                    (is_mye[s:e], sums_mye, cnt_mye),
                    (is_mye_glom[s:e], sums_mye_g, cnt_mye_g),
                    (is_b[s:e], sums_b, cnt_b),
                ]:
                    idx_loc = np.where(mask_sub)[0]
                    if len(idx_loc) == 0:
                        continue
                    sub_m = mat[idx_loc].toarray()
                    sub_p = pc[idx_loc]
                    np.add.at(sums_arr, sub_p, sub_m)
                    np.add.at(cnt_arr, sub_p, 1)
        else:
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                mat = np.asarray(X_grp[s:e], dtype=np.float64)
                pc = pat_codes[s:e]
                for mask_sub, sums_arr, cnt_arr in [
                    (is_mye[s:e], sums_mye, cnt_mye),
                    (is_mye_glom[s:e], sums_mye_g, cnt_mye_g),
                    (is_b[s:e], sums_b, cnt_b),
                ]:
                    idx_loc = np.where(mask_sub)[0]
                    if len(idx_loc) == 0:
                        continue
                    np.add.at(sums_arr, pc[idx_loc], mat[idx_loc])
                    np.add.at(cnt_arr, pc[idx_loc], 1)

    def to_log_cp10k(sums: np.ndarray, cnts: np.ndarray) -> np.ndarray:
        tot = np.maximum(sums.sum(axis=1, keepdims=True), 1.0)
        return np.log1p(sums / tot * 10000.0)

    # Compare patient-level vs saved biopsy-level spatial vectors on OP3 2416 genes
    sh = np.load(BASE / "results/stage3_ln_case_study/ln_spatial_shifts_op3_2416.npz", allow_pickle=True)
    pat_dis_arr = np.array([pat_dis.get(p, "UNK") for p in pat_cats])

    def pat_de_vec(sums: np.ndarray, cnts: np.ndarray, min_cells: int = 20) -> tuple[np.ndarray, dict[str, Any]]:
        mat = to_log_cp10k(sums, cnts)
        m_sle = (pat_dis_arr == "SLE") & (cnts >= min_cells)
        m_ctrl = (pat_dis_arr == "Cntrl") & (cnts >= min_cells)
        m_anca = (pat_dis_arr == "ANCA") & (cnts >= min_cells)
        diff_ctrl = mat[m_sle].mean(axis=0) - mat[m_ctrl].mean(axis=0)
        diff_anca = mat[m_sle].mean(axis=0) - mat[m_anca].mean(axis=0)
        pvals = []
        for g_i in range(n_xg):
            _, pv = stats.ttest_ind(mat[m_sle, g_i], mat[m_ctrl, g_i], equal_var=False)
            pvals.append(float(pv) if not np.isnan(pv) else 1.0)
        pvals_arr = np.array(pvals)
        # BH FDR
        order = np.argsort(pvals_arr)
        fdr = np.empty_like(pvals_arr)
        run_min = 1.0
        for rk in range(len(pvals_arr) - 1, -1, -1):
            idx = order[rk]
            run_min = min(run_min, pvals_arr[idx] * len(pvals_arr) / (rk + 1))
            fdr[idx] = min(1.0, run_min)

        vec_op3 = np.zeros(len(op3_genes), dtype=np.float64)
        for j, gn in enumerate(x_genes):
            if gn in op3_gene_idx:
                vec_op3[op3_gene_idx[gn]] = diff_ctrl[j]

        key_genes = {}
        for kg in ["STAT1", "C1QB", "C1QC", "OAS3", "CD38", "LYZ", "TIMP1", "CCR2"]:
            if kg in x_genes:
                j = x_genes.index(kg)
                _, pv_a = stats.ttest_ind(mat[m_sle, j], mat[m_anca, j], equal_var=False)
                key_genes[kg] = {
                    "diff_sle_vs_ctrl": round(float(diff_ctrl[j]), 4),
                    "p_sle_vs_ctrl": float(pvals_arr[j]),
                    "fdr_sle_vs_ctrl": float(fdr[j]),
                    "diff_sle_vs_anca": round(float(diff_anca[j]), 4),
                    "p_sle_vs_anca": float(pv_a) if not np.isnan(pv_a) else 1.0,
                }
        info = {
            "n_pat_sle": int(m_sle.sum()),
            "n_pat_ctrl": int(m_ctrl.sum()),
            "n_pat_anca": int(m_anca.sum()),
            "n_fdr05_genes": int(np.sum(fdr < 0.05)),
            "key_genes": key_genes,
        }
        return vec_op3, info

    v_mye_pat, info_mye = pat_de_vec(sums_mye, cnt_mye)
    v_mye_g_pat, info_mye_g = pat_de_vec(sums_mye_g, cnt_mye_g)
    v_b_pat, info_b = pat_de_vec(sums_b, cnt_b)

    def corr_nonzero(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        m = (a != 0) | (b != 0)
        r, _ = stats.pearsonr(a[m], b[m])
        rho, _ = stats.spearmanr(a[m], b[m])
        return round(float(r), 4), round(float(rho), 4)

    r_mye, rho_mye = corr_nonzero(v_mye_pat, sh["myeloid_sle_vs_ctrl"])
    r_mye_g, rho_mye_g = corr_nonzero(v_mye_g_pat, sh["myeloid_glom_sle_vs_ctrl"])
    r_b, rho_b = corr_nonzero(v_b_pat, sh["b_sle_vs_ctrl"])

    # Check zero-shot drug ranking concordance (patient-level vs biopsy-level spatial signature)
    # Using frozen ShiftGuard unseen_cell predictions across 3 seeds
    op3_meta = pd.read_csv(BASE / "data/processed/op3/op3_donor_meta.csv")
    drug_rank_conc = {}
    for lineage, ct_name, v_pat, v_bio in [
        ("Myeloid", "Myeloid cells", v_mye_pat, sh["myeloid_sle_vs_ctrl"]),
        ("Myeloid_GlomNiche", "Myeloid cells", v_mye_g_pat, sh["myeloid_glom_sle_vs_ctrl"]),
        ("B_cells", "B cells", v_b_pat, sh["b_sle_vs_ctrl"]),
    ]:
        w_pat = v_pat / max(np.linalg.norm(v_pat), 1e-12)
        w_bio = v_bio / max(np.linalg.norm(v_bio), 1e-12)
        drug_sc_pat: dict[str, list[float]] = {}
        drug_sc_bio: dict[str, list[float]] = {}
        for s in [42, 123, 2026]:
            split_cfg = json.loads((BASE / f"data/processed/op3/splits/op3_unseen_cell_context_seed{s}.json").read_text())
            _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", "cell_type_orig", "donor_id")
            sub_meta = op3_meta.loc[te_m].reset_index(drop=True)
            arr = np.load(BASE / f"results/stage1_final_op3/preds/op3_unseen_cell_context_seed{s}_routeA_final_full.npz")
            mu = arr["y_pred_mean"].astype(np.float64)
            cm = (sub_meta["cell_type_orig"].astype(str) == ct_name).to_numpy()
            sc_p = -(mu[cm] @ w_pat)
            sc_b = -(mu[cm] @ w_bio)
            for dr, vp, vb in zip(sub_meta.loc[cm, "sm_name"].astype(str), sc_p, sc_b):
                drug_sc_pat.setdefault(dr, []).append(float(vp))
                drug_sc_bio.setdefault(dr, []).append(float(vb))
        drugs = sorted(drug_sc_pat.keys())
        ap = np.array([np.mean(drug_sc_pat[d]) for d in drugs])
        ab = np.array([np.mean(drug_sc_bio[d]) for d in drugs])
        rho_d, p_d = stats.spearmanr(ap, ab)
        top10_p = [drugs[i] for i in np.argsort(-ap)[:10]]
        top10_b = [drugs[i] for i in np.argsort(-ab)[:10]]
        drug_rank_conc[lineage] = {
            "n_drugs": len(drugs),
            "spearman_rho": round(float(rho_d), 5),
            "p_value": float(p_d),
            "top10_overlap": len(set(top10_p) & set(top10_b)),
            "top5_patient_level": top10_p[:5],
            "top5_biopsy_level": top10_b[:5],
        }

    print(f"  P1-5 complete in {time.time()-t0:.1f}s | sig corr (r): Mye={r_mye}, Glom={r_mye_g}, B={r_b}", flush=True)
    return {
        "n_unique_patients": int(len(pat_cats)),
        "n_biopsies": int(len(biop_cats)),
        "patients_by_disease": dis_patient_counts,
        "biopsies_per_patient": {
            "min": int(min(biops_per_pat)),
            "median": float(np.median(biops_per_pat)),
            "max": int(max(biops_per_pat)),
        },
        "signature_concordance_patient_vs_biopsy": {
            "Myeloid_SLE": {"pearson_r": r_mye, "spearman_rho": rho_mye, **info_mye},
            "Myeloid_GlomNiche_SLE": {"pearson_r": r_mye_g, "spearman_rho": rho_mye_g, **info_mye_g},
            "B_Plasma_SLE": {"pearson_r": r_b, "spearman_rho": rho_b, **info_b},
        },
        "drug_ranking_concordance_patient_vs_biopsy": drug_rank_conc,
    }


def run_p1_1_and_p1_2_covariance_study(only_cache: tuple[str, int] | None = None) -> dict[str, Any]:
    """Run P1-1 (K in {16, 32, 64, 128, full}) and P1-2 (Diag, Sample, LW, OAS, LowRank-64) on frozen ShiftGuard val residuals."""
    print(f"=== [P1-1 & P1-2] Rank Sensitivity & Covariance Estimator Comparison (only_cache={only_cache}) ===", flush=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}", flush=True)

    cache_dir = OUT_DIR / "val_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    proc = BASE / "data/processed/op3"
    op3_genes = pd.read_csv(proc / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_meta = pd.read_csv(proc / "op3_donor_meta.csv")
    y_delta = np.load(proc / "op3_donor_delta.npy").astype(np.float32)
    ctrl_expr = np.load(proc / "op3_donor_ctrl.npy").astype(np.float32)
    cell_col, donor_col, dose_col = "cell_type_orig", "donor_id", "dose_uM"

    drugs_all = op3_meta["sm_name"].astype(str).to_numpy()
    drug_dose_keys = np.array([f"{d}@{float(ds):.4g}" for d, ds in zip(op3_meta["sm_name"].astype(str), op3_meta[dose_col].astype(float))], dtype=object)
    cells_all = op3_meta[cell_col].astype(str).to_numpy()
    drug_chem = featurize_smiles(op3_meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(op3_meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    splits = ["unseen_cell_context", "double_ood"]
    seeds = [42, 123, 2026]
    ranks = [16, 32, 64, 128, 256]

    def ensure_val_cache(sp: str, s: int, cell_sem_arr: np.ndarray) -> dict[str, np.ndarray]:
        cpath = cache_dir / f"val_{sp}_seed{s}.npz"
        if cpath.exists():
            d = np.load(cpath)
            return {"va_true": d["va_true"], "va_pred": d["va_pred"], "va_std": d["va_std"]}
        split_cfg = json.loads((proc / "splits" / f"op3_{sp}_seed{s}.json").read_text())
        tr_m, va_m, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
        pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=s)
        ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
        cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
        cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
        ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

        cf_mod = fit_crossfit_reliability_module(
            drug_dose_keys[tr_m], drugs_all[tr_m], cells_all[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m], seed=s
        )
        anchor_va, cf_va = query_crossfit_module(cf_mod, drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m])
        anchor_te, cf_te = query_crossfit_module(cf_mod, drug_dose_keys[te_m], cells_all[te_m], drug_all[te_m], ctrl_expr[te_m])
        res = fit_frozen_final_and_get_val_test(
            ctrl_z[tr_m], cell_sem_arr[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m],
            ctrl_z[va_m], cell_sem_arr[va_m], drug_all[va_m], ctrl_expr[va_m], y_delta[va_m],
            ctrl_z[te_m], cell_sem_arr[te_m], drug_all[te_m], ctrl_expr[te_m],
            cf_mod, anchor_va, cf_va, anchor_te, cf_te, seed=s, device=device,
        )
        np.savez_compressed(cpath, va_true=res["va_true"], va_pred=res["va_pred"], va_std=res["va_std"])
        return {"va_true": res["va_true"], "va_pred": res["va_pred"], "va_std": res["va_std"]}

    # Only load MiniLM if at least one cache file is missing
    need_list = [only_cache] if only_cache is not None else [(sp, s) for sp in splits for s in seeds]
    need_minilm = any(not (cache_dir / f"val_{sp}_seed{s}.npz").exists() for sp, s in need_list)
    cell_sem = None
    if need_minilm:
        minilm_dir = BASE / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
        cell_emb_map = encode_cell_descriptions(op3_meta[cell_col].astype(str).tolist(), minilm_dir)
        cell_sem = np.vstack([cell_emb_map[str(c)] for c in op3_meta[cell_col]]).astype(np.float32)

    if only_cache is not None:
        sp, s = only_cache
        ensure_val_cache(sp, s, cell_sem)
        print(f"  CACHED_OK {sp} seed={s} in {time.time()-t0:.1f}s", flush=True)
        return {}

    gse200306 = extract_gse200306_signatures(op3_genes)
    sh = np.load(BASE / "results/stage3_ln_case_study/ln_spatial_shifts_op3_2416.npz", allow_pickle=True)
    unit = lambda v: np.asarray(v, dtype=np.float64) / max(float(np.linalg.norm(v)), 1e-12)
    ln_signatures = {
        "Spatial_Myeloid_SLE": {"w": unit(sh["myeloid_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_Myeloid_GlomNiche_SLE": {"w": unit(sh["myeloid_glom_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_B_Plasma_SLE": {"w": unit(sh["b_sle_vs_ctrl"]), "cells": ["B cells"]},
        "Clinical_Glom_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_Glom_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Refractory_NR2": {"w": gse200306["unit_vectors"]["Clinical_Glom_Refractory_NR2"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Remission_CR2_CR1": {"w": gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_TI_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_TI_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
    }

    estimators_per_run: dict[tuple[str, int], dict[str, Any]] = {}
    te_packs: dict[tuple[str, int], dict[str, Any]] = {}

    for sp in splits:
        for s in seeds:
            t_run = time.time()
            split_cfg = json.loads((proc / "splits" / f"op3_{sp}_seed{s}.json").read_text())
            _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
            res = ensure_val_cache(sp, s, cell_sem)

            saved = np.load(BASE / f"results/stage1_final_op3/preds/op3_{sp}_seed{s}_routeA_final_full.npz")
            te_packs[(sp, s)] = {
                "y_true": saved["y_true"].astype(np.float64),
                "y_pred": saved["y_pred_mean"].astype(np.float64),
                "y_std": np.maximum(saved["y_pred_std"].astype(np.float64), 1e-6),
                "cells": op3_meta.loc[te_m, cell_col].astype(str).to_numpy(),
            }

            run_est: dict[str, Any] = {"lowrank": {}, "dense": {}}
            for K in ranks:
                t_k = time.time()
                cm = fit_lowrank_residual_corr_val_only(res["va_true"], res["va_pred"], res["va_std"], rank=K, seed=s)
                cm["fit_sec"] = round(time.time() - t_k, 3)
                run_est["lowrank"][K] = cm
            t_d = time.time()
            run_est["dense"] = fit_dense_baselines(res["va_true"], res["va_pred"], res["va_std"])
            run_est["dense"]["fit_sec"] = round(time.time() - t_d, 3)
            estimators_per_run[(sp, s)] = run_est
            print(f"  [{time.time()-t0:5.1f}s] Fitted {sp} seed={s} ({time.time()-t_run:.1f}s) | LW_shrink={run_est['dense']['lw_shrinkage']} OAS_shrink={run_est['dense']['oas_shrinkage']} K64_rho={run_est['lowrank'][64]['rho']}", flush=True)

    # Evaluate all methods across all 14 (split x signature) pairs
    method_names = [
        "Diagonal",
        "SampleCorr_Dense",
        "LedoitWolf_Dense",
        "OAS_Dense",
        "LowRank_K16",
        "LowRank_K32",
        "LowRank_K64",
        "LowRank_K128",
        "LowRank_Full",
    ]

    per_eval: dict[str, dict[str, Any]] = {}
    agg_rows: dict[str, list[dict[str, float]]] = {m: [] for m in method_names}

    for sp in splits:
        for sig_name, sig_cfg in ln_signatures.items():
            w = sig_cfg["w"]
            allowed_cells = set(sig_cfg["cells"])
            eval_key = f"{sp}::{sig_name}"
            per_eval[eval_key] = {}

            for mname in method_names:
                s_true_all, s_pred_all, s_std_all = [], [], []
                for s in seeds:
                    tp = te_packs[(sp, s)]
                    mask = np.isin(tp["cells"], list(allowed_cells))
                    yt_m, yp_m, ys_m = tp["y_true"][mask], tp["y_pred"][mask], tp["y_std"][mask]
                    s_true_all.append(-(yt_m @ w))
                    s_pred_all.append(-(yp_m @ w))

                    est = estimators_per_run[(sp, s)]
                    if mname == "Diagonal":
                        sd = np.sqrt(np.maximum(np.sum((ys_m * w[None, :]) ** 2, axis=1), 1e-12))
                    elif mname == "SampleCorr_Dense":
                        sd = propagate_dense_corr(ys_m, w, est["dense"]["R_sample"])
                    elif mname == "LedoitWolf_Dense":
                        sd = propagate_dense_corr(ys_m, w, est["dense"]["R_lw"])
                    elif mname == "OAS_Dense":
                        sd = propagate_dense_corr(ys_m, w, est["dense"]["R_oas"])
                    else:
                        k_map = {"LowRank_K16": 16, "LowRank_K32": 32, "LowRank_K64": 64, "LowRank_K128": 128, "LowRank_Full": 256}
                        sd = propagate_pathway_std_lowrank(ys_m, w, est["lowrank"][k_map[mname]])
                    s_std_all.append(sd)

                st = np.concatenate(s_true_all)
                sp_v = np.concatenate(s_pred_all)
                ss = np.concatenate(s_std_all)
                met = eval_scalar_signature_metrics(st, sp_v, ss)
                met.pop("_arrays", None)
                per_eval[eval_key][mname] = met
                agg_rows[mname].append(met)

    # Summarize across all 14 evaluations and per split (7 each)
    summary: dict[str, Any] = {}
    for mname in method_names:
        rows = agg_rows[mname]
        rows_uc = [per_eval[f"unseen_cell_context::{sn}"][mname] for sn in ln_signatures]
        rows_do = [per_eval[f"double_ood::{sn}"][mname] for sn in ln_signatures]

        def avg_block(rlist: list[dict[str, float]]) -> dict[str, float]:
            return {
                "is90": round(float(np.mean([r["is90_s"] for r in rlist])), 4),
                "crps": round(float(np.mean([r["crps_s"] for r in rlist])), 4),
                "picp90": round(float(np.mean([r["picp90_s"] for r in rlist])), 4),
                "mpiw90": round(float(np.mean([r["mpiw90_s"] for r in rlist])), 4),
                "r70": round(float(np.mean([r["risk_s_70"] for r in rlist])), 4),
            }

        summary[mname] = {
            "all14": avg_block(rows),
            "unseen_cell_7": avg_block(rows_uc),
            "double_ood_7": avg_block(rows_do),
        }

    # Head-to-head win counts of LowRank_K64 vs every baseline across 14 evaluations
    h2h: dict[str, Any] = {}
    for mname in method_names:
        if mname == "LowRank_K64":
            continue
        is90_w = sum(1 for ek in per_eval if per_eval[ek]["LowRank_K64"]["is90_s"] < per_eval[ek][mname]["is90_s"])
        crps_w = sum(1 for ek in per_eval if per_eval[ek]["LowRank_K64"]["crps_s"] < per_eval[ek][mname]["crps_s"])
        picp_gap_k64 = float(np.mean([abs(per_eval[ek]["LowRank_K64"]["picp90_s"] - 0.90) for ek in per_eval]))
        picp_gap_m = float(np.mean([abs(per_eval[ek][mname]["picp90_s"] - 0.90) for ek in per_eval]))
        h2h[mname] = {
            "k64_wins_is90_of_14": is90_w,
            "k64_wins_crps_of_14": crps_w,
            "mean_abs_picp90_gap_k64": round(picp_gap_k64, 4),
            "mean_abs_picp90_gap_comp": round(picp_gap_m, 4),
        }

    # Fit diagnostics (shrinkage & explained variance across 6 runs)
    fit_diag = {
        "lw_shrinkage_mean": round(float(np.mean([estimators_per_run[k]["dense"]["lw_shrinkage"] for k in estimators_per_run])), 4),
        "oas_shrinkage_mean": round(float(np.mean([estimators_per_run[k]["dense"]["oas_shrinkage"] for k in estimators_per_run])), 4),
        "by_rank": {
            str(K): {
                "mean_rho": round(float(np.mean([estimators_per_run[k]["lowrank"][K]["rho"] for k in estimators_per_run])), 4),
                "mean_explained_var": round(float(np.mean([estimators_per_run[k]["lowrank"][K]["svd_explained_var_frac"] for k in estimators_per_run])), 4),
                "mean_rank_used": round(float(np.mean([estimators_per_run[k]["lowrank"][K]["rank_used"] for k in estimators_per_run])), 1),
            }
            for K in ranks
        },
    }

    return {
        "summary": summary,
        "head_to_head_k64_vs_baselines": h2h,
        "fit_diagnostics": fit_diag,
        "per_eval": per_eval,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-split", type=str, default=None)
    parser.add_argument("--cache-seed", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.cache_split is not None and args.cache_seed is not None:
        run_p1_1_and_p1_2_covariance_study(only_cache=(args.cache_split, args.cache_seed))
        return

    if not (OUT_DIR / "p1_3_reliability_diagrams.json").exists():
        p1_3 = run_p1_3_reliability_diagrams()
        (OUT_DIR / "p1_3_reliability_diagrams.json").write_text(json.dumps(p1_3, indent=2))
    else:
        print("=== [P1-3] Already exists, skipping ===", flush=True)
    if not (OUT_DIR / "p1_5_patient_level_gse294965.json").exists():
        p1_5 = run_p1_5_patient_level_gse294965()
        (OUT_DIR / "p1_5_patient_level_gse294965.json").write_text(json.dumps(p1_5, indent=2))
    else:
        print("=== [P1-5] Already exists, skipping ===", flush=True)
    p1_12 = run_p1_1_and_p1_2_covariance_study()
    (OUT_DIR / "p1_12_covariance_sensitivity.json").write_text(json.dumps(p1_12, indent=2))

    print("\n=== P1-1 & P1-2 SUMMARY (All 14 LN Evals) ===", flush=True)
    for m, v in p1_12["summary"].items():
        a = v["all14"]
        print(f"  {m:18s} | IS90={a['is90']:.4f} CRPS={a['crps']:.4f} PICP90={a['picp90']:.4f} R70={a['r70']:.4f}", flush=True)
    print("Head-to-head K64 vs baselines:", json.dumps(p1_12["head_to_head_k64_vs_baselines"], indent=2), flush=True)
    print(f"P1_EXPERIMENTS_ALL_DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
