#!/usr/bin/env python3
"""Stage 3 Enhancement — Zero-Leakage Validation-Only Low-Rank Residual Covariance Propagation
for Multi-Gene Pathway / LN Disease Signature Uncertainty Calibration.

Mathematical Guarantee:
  For standardized validation residuals Z_va[i, g] = (y_va[i, g] - y_hat_va[i, g]) / sigma_va[i, g],
  normalize columns to unit RMS (Z_tilde) so diag(C_va) == I_G identically, compute rank-K truncated
  SVD factor L_K (G x K) of Z_tilde / sqrt(N_va), and form the guaranteed-PSD shrinkage correlation:
      R_rho = D_rho + rho * L_K L_K^T,   D_rho = diag(1 - rho * sum_k L_{g,k}^2)
  Properties:
    1. Exact single-gene invariance: for any 1-gene query w = e_g, v^T R_rho v == sigma_{i,g}^2.
    2. Strictly PSD & O(GK) deployment cost for ANY unseen downstream pathway signature w.
    3. 100% signature-agnostic & zero-leakage: rho in [0, 1] is selected via 5-fold CV strictly on
       Z_va using 256 synthetic random projections (zero access to LN cohorts or test cells/drugs).
"""

from __future__ import annotations
import os

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
MVP_DIR = SCRIPT_DIR.parent / "mvp"
for p in (SCRIPT_DIR, MVP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common_features import encode_cell_descriptions, featurize_smiles, fit_ctrl_pca, get_split_masks  # noqa: E402
from run_ln_case_study import (  # noqa: E402
    eval_scalar_signature_metrics,
    extract_gse200306_signatures,
    find_model_npz,
    paired_bootstrap_ln,
)
from run_route_a_final import (  # noqa: E402
    RiskControlledPerturbNetFinal,
    apply_monotone_convex_calibrator,
    bound_shift,
    compute_knn_shift_distances,
    fit_crossfit_reliability_module,
    fit_fallback_weight_val_only,
    fit_monotone_convex_calibrator,
    query_crossfit_module,
    set_seed,
)

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
PROC_OP3 = BASE / "data" / "processed" / "op3"
OUT_DIR = BASE / "results" / "stage3_ln_case_study"


def fit_frozen_final_and_get_val_test(
    ctrl_z_tr: np.ndarray,
    sem_tr: np.ndarray,
    drug_tr: np.ndarray,
    ctrl_expr_tr: np.ndarray,
    y_tr: np.ndarray,
    ctrl_z_va: np.ndarray,
    sem_va: np.ndarray,
    drug_va: np.ndarray,
    ctrl_expr_va: np.ndarray,
    y_va: np.ndarray,
    ctrl_z_te: np.ndarray,
    sem_te: np.ndarray,
    drug_te: np.ndarray,
    ctrl_expr_te: np.ndarray,
    cf_mod: dict[str, Any],
    anchor_va: np.ndarray,
    cf_va: np.ndarray,
    anchor_te: np.ndarray,
    cf_te: np.ndarray,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Exact replica of frozen Stage 1 `routeA_final_full` returning BOTH val & test calibrated outputs."""
    cell_tr_c = np.hstack([ctrl_z_tr, sem_tr])
    cell_va_c = np.hstack([ctrl_z_va, sem_va])
    cell_te_c = np.hstack([ctrl_z_te, sem_te])

    dc_tr_raw = compute_knn_shift_distances(cell_tr_c, cell_tr_c, k=8, metric="euclidean", exclude_self=True)
    dc_va_raw = compute_knn_shift_distances(cell_tr_c, cell_va_c, k=8, metric="euclidean")
    dc_te_raw = compute_knn_shift_distances(cell_tr_c, cell_te_c, k=8, metric="euclidean")
    dc_med = float(np.median(dc_tr_raw))
    dc_iqr = max(float(np.percentile(dc_tr_raw, 75) - np.percentile(dc_tr_raw, 25)), 1e-3)
    s_cell_tr = bound_shift(dc_tr_raw, dc_med, dc_iqr)
    s_cell_va = bound_shift(dc_va_raw, dc_med, dc_iqr)
    s_cell_te = bound_shift(dc_te_raw, dc_med, dc_iqr)

    dd_tr_raw = compute_knn_shift_distances(drug_tr, drug_tr, k=8, metric="cosine", exclude_self=True)
    dd_va_raw = compute_knn_shift_distances(drug_tr, drug_va, k=8, metric="cosine")
    dd_te_raw = compute_knn_shift_distances(drug_tr, drug_te, k=8, metric="cosine")
    dd_med = float(np.median(dd_tr_raw))
    dd_iqr = max(float(np.percentile(dd_tr_raw, 75) - np.percentile(dd_tr_raw, 25)), 1e-3)
    s_drug_tr = bound_shift(dd_tr_raw, dd_med, dd_iqr)
    s_drug_va = bound_shift(dd_va_raw, dd_med, dd_iqr)
    s_drug_te = bound_shift(dd_te_raw, dd_med, dd_iqr)

    eps_expr = 0.05
    tr_ctrl_bar = np.maximum(ctrl_expr_tr.mean(axis=0, keepdims=True), 0.0).astype(np.float32)
    lr_tr = np.clip(np.log((np.maximum(ctrl_expr_tr, 0.0) + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)
    lr_va = np.clip(np.log((np.maximum(ctrl_expr_va, 0.0) + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)
    lr_te = np.clip(np.log((np.maximum(ctrl_expr_te, 0.0) + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)

    y_scale = max(float(np.std(y_tr)), 1e-3)
    y_tr_s = (y_tr / y_scale).astype(np.float32)
    y_va_s = (y_va / y_scale).astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(ctrl_z_tr),
        torch.from_numpy(sem_tr),
        torch.from_numpy(drug_tr),
        torch.from_numpy(s_cell_tr),
        torch.from_numpy(s_drug_tr),
        torch.from_numpy(lr_tr),
        torch.from_numpy(y_tr_s),
    )

    cz_va_t, se_va_t, dr_va_t = torch.from_numpy(ctrl_z_va).to(device), torch.from_numpy(sem_va).to(device), torch.from_numpy(drug_va).to(device)
    sc_va_t, sd_va_t, lr_va_t, y_va_t = torch.from_numpy(s_cell_va).to(device), torch.from_numpy(s_drug_va).to(device), torch.from_numpy(lr_va).to(device), torch.from_numpy(y_va_s).to(device)
    cz_te_t, se_te_t, dr_te_t = torch.from_numpy(ctrl_z_te).to(device), torch.from_numpy(sem_te).to(device), torch.from_numpy(drug_te).to(device)
    sc_te_t, sd_te_t, lr_te_t = torch.from_numpy(s_cell_te).to(device), torch.from_numpy(s_drug_te).to(device), torch.from_numpy(lr_te).to(device)

    va_mus, va_vars, te_mus, te_vars = [], [], [], []
    n_members, epochs, batch_size = 5, 90, 64

    for m_idx in range(n_members):
        set_seed(seed * 100 + m_idx + 17)
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
        model = RiskControlledPerturbNetFinal(
            ctrl_dim=ctrl_z_tr.shape[1],
            sem_dim=sem_tr.shape[1],
            drug_dim=drug_tr.shape[1],
            gene_dim=y_tr.shape[1],
            use_shift_gate=True,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        bad = 0
        for ep in range(epochs):
            model.train()
            for cz_b, se_b, dr_b, sc_b, sd_b, lr_b, y_b in loader:
                cz_b, se_b, dr_b = cz_b.to(device), se_b.to(device), dr_b.to(device)
                sc_b, sd_b, lr_b, y_b = sc_b.to(device), sd_b.to(device), lr_b.to(device), y_b.to(device)
                sc_in = torch.clamp(sc_b + 0.08 * torch.rand_like(sc_b), 0.0, 1.0)
                sd_in = torch.clamp(sd_b + 0.08 * torch.rand_like(sd_b), 0.0, 1.0)
                mu, logvar, _, ctrl_rec = model(cz_b, se_b, dr_b, sc_in, sd_in, lr_b)
                sq = (y_b - mu) ** 2
                loss = 0.65 * sq.mean() + 0.35 * 0.5 * (logvar + sq * torch.exp(-logvar)).mean() + 0.04 * F.mse_loss(ctrl_rec, cz_b)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_mu, v_lv, _, _ = model(cz_va_t, se_va_t, dr_va_t, sc_va_t, sd_va_t, lr_va_t)
                v_sq = (y_va_t - v_mu) ** 2
                v_loss = float((0.7 * v_sq.mean() + 0.3 * 0.5 * (v_lv + v_sq * torch.exp(-v_lv)).mean()).item())
            if v_loss < best_val - 1e-5:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 18 and ep >= 25:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            v_mu, v_lv, _, _ = model(cz_va_t, se_va_t, dr_va_t, sc_va_t, sd_va_t, lr_va_t)
            t_mu, t_lv, _, _ = model(cz_te_t, se_te_t, dr_te_t, sc_te_t, sd_te_t, lr_te_t)
            va_mus.append((v_mu.cpu().numpy() * y_scale).astype(np.float32))
            va_vars.append((np.exp(v_lv.cpu().numpy()) * (y_scale**2)).astype(np.float32))
            te_mus.append((t_mu.cpu().numpy() * y_scale).astype(np.float32))
            te_vars.append((np.exp(t_lv.cpu().numpy()) * (y_scale**2)).astype(np.float32))

    va_mu_stack = np.stack(va_mus, axis=0)
    va_var_stack = np.stack(va_vars, axis=0)
    te_mu_stack = np.stack(te_mus, axis=0)
    te_var_stack = np.stack(te_vars, axis=0)

    va_pred_neural = va_mu_stack.mean(axis=0).astype(np.float32)
    te_pred_neural = te_mu_stack.mean(axis=0).astype(np.float32)
    va_ens_std = np.sqrt(np.maximum(va_mu_stack.var(axis=0) + va_var_stack.mean(axis=0), 1e-8)).astype(np.float32)
    te_ens_std = np.sqrt(np.maximum(te_mu_stack.var(axis=0) + te_var_stack.mean(axis=0), 1e-8)).astype(np.float32)

    s_joint_va = 0.5 * (s_cell_va + s_drug_va)
    s_joint_te = 0.5 * (s_cell_te + s_drug_te)
    trust = float(cf_mod.get("anchor_trust_cell", 0.0))
    g_mu = y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    safe_anchor_va = trust * anchor_va + (1.0 - trust) * g_mu
    safe_anchor_te = trust * anchor_te + (1.0 - trust) * g_mu
    gamma_fb = fit_fallback_weight_val_only(y_va, va_pred_neural, safe_anchor_va, s_joint_va)
    w_va = (gamma_fb * (0.20 + 0.80 * s_joint_va))[:, None].astype(np.float32)
    w_te = (gamma_fb * (0.20 + 0.80 * s_joint_te))[:, None].astype(np.float32)
    va_pred = ((1.0 - w_va) * va_pred_neural + w_va * safe_anchor_va).astype(np.float32)
    te_pred = ((1.0 - w_te) * te_pred_neural + w_te * safe_anchor_te).astype(np.float32)

    cal_info = fit_monotone_convex_calibrator(
        val_true=y_va,
        val_pred=va_pred,
        val_ens_std=va_ens_std,
        val_cf_log_rmse=cf_va,
        val_s_cell=s_cell_va,
        val_s_drug=s_drug_va,
        cell_shift_inflation=cf_mod["cell_shift_inflation"],
        drug_shift_inflation=cf_mod["drug_shift_inflation"],
        use_cf_fusion=True,
    )
    va_std = apply_monotone_convex_calibrator(va_ens_std, cf_va, s_cell_va, s_drug_va, cal_info)
    te_std = apply_monotone_convex_calibrator(te_ens_std, cf_te, s_cell_te, s_drug_te, cal_info)
    return {
        "va_true": y_va.astype(np.float64),
        "va_pred": va_pred.astype(np.float64),
        "va_std": va_std.astype(np.float64),
        "te_pred": te_pred.astype(np.float64),
        "te_std": te_std.astype(np.float64),
        "cal_info": cal_info,
    }


def fit_lowrank_residual_corr_val_only(
    va_true: np.ndarray,
    va_pred: np.ndarray,
    va_std: np.ndarray,
    rank: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit unit-diagonal low-rank shrinkage residual correlation strictly on validation residuals.

    Selects shrinkage rho in [0, 1] via 5-fold CV on synthetic random sparse & dense projections
    (100% signature-agnostic — never sees any LN signature or test data).
    """
    n_va, n_g = va_true.shape
    z_raw = (va_true - va_pred) / np.maximum(va_std, 1e-6)
    z_clip = np.clip(z_raw, -6.0, 6.0)

    # Synthetic signature-agnostic projections (half sparse ~400 genes like Xenium/NanoString, half dense)
    rng = np.random.default_rng(seed + 999)
    n_proj = 256
    W_syn = np.zeros((n_g, n_proj), dtype=np.float64)
    for j in range(n_proj):
        if j < n_proj // 2:
            active = rng.choice(n_g, size=min(400, n_g), replace=False)
            vals = rng.standard_normal(len(active))
            W_syn[active, j] = vals / max(np.linalg.norm(vals), 1e-12)
        else:
            vals = rng.standard_normal(n_g)
            W_syn[:, j] = vals / max(np.linalg.norm(vals), 1e-12)

    # 5-fold CV strictly inside validation set to pick optimal shrinkage rho in [0, 1]
    perm = rng.permutation(n_va)
    folds = np.array_split(perm, 5)
    rho_grid = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 0.92, 0.97, 1.0]
    cv_scores = {r: [] for r in rho_grid}
    z90 = 1.6448536269514722

    # True validation errors on synthetic projections: E_proj = (va_true - va_pred) @ W_syn
    err_va = va_true - va_pred

    for f_idx in range(5):
        ho = folds[f_idx]
        tr = np.concatenate([folds[k] for k in range(5) if k != f_idx])
        z_tr = z_clip[tr]
        col_rms = np.sqrt(np.mean(z_tr**2, axis=0, keepdims=True))
        z_tr_u = z_tr / np.maximum(col_rms, 1e-4)
        # Compact SVD of (N_tr, G) -> Vh[:k]
        _, svals, vt = np.linalg.svd(z_tr_u / math.sqrt(len(tr)), full_matrices=False)
        k_eff = min(rank, len(svals))
        L_k = (vt[:k_eff].T * svals[:k_eff][None, :])  # (G, k_eff)
        diag_lr = np.clip(np.sum(L_k**2, axis=1), 0.0, 1.0)  # (G,)

        # Evaluate on held-out validation fold across all 256 synthetic projections
        e_ho = err_va[ho] @ W_syn  # (n_ho, n_proj)
        sd_ho = np.maximum(va_std[ho], 1e-6)  # (n_ho, G)
        # Diagonal term: (sd_ho^2) @ (W_syn^2)
        W2 = W_syn * W_syn
        var_diag = (sd_ho * sd_ho) @ W2  # (n_ho, n_proj)
        # Low-rank term per sample: || L_k^T (sd_ho[i] * w) ||^2
        # Efficiently compute via 2D slices over projections:
        var_lr = np.zeros_like(var_diag)
        var_dcorr = np.zeros_like(var_diag)
        # (sd_ho^2 * diag_lr) @ W2
        var_dcorr = ((sd_ho * sd_ho) * diag_lr[None, :]) @ W2
        # For low-rank: for each sample i, M_i = (sd_ho[i][:,None] * L_k)^T @ W_syn -> (k_eff, n_proj)
        for i_loc in range(len(ho)):
            proj_lr = (L_k * sd_ho[i_loc][:, None]).T @ W_syn  # (k_eff, n_proj)
            var_lr[i_loc] = np.sum(proj_lr * proj_lr, axis=0)

        for rho in rho_grid:
            v_tot = np.maximum(var_diag - rho * var_dcorr + rho * var_lr, 1e-12)
            sig = np.sqrt(v_tot)
            ae = np.abs(e_ho)
            # Combine Gaussian NLL + Winkler IS90 (strictly proper scoring rule)
            nll = float(np.mean(np.log(sig) + 0.5 * (ae / sig) ** 2))
            is90 = float(np.mean(2.0 * z90 * sig + 20.0 * np.maximum(ae - z90 * sig, 0.0)))
            cv_scores[rho].append(0.5 * nll + 0.5 * is90)

    mean_cv = {r: float(np.mean(v)) for r, v in cv_scores.items()}
    best_rho = min(mean_cv, key=mean_cv.get)

    # Refit final L_K on full validation residuals
    col_rms_full = np.sqrt(np.mean(z_clip**2, axis=0, keepdims=True))
    z_full_u = z_clip / np.maximum(col_rms_full, 1e-4)
    _, svals, vt = np.linalg.svd(z_full_u / math.sqrt(n_va), full_matrices=False)
    k_eff = min(rank, len(svals))
    L_full = (vt[:k_eff].T * svals[:k_eff][None, :]).astype(np.float64)
    diag_lr_full = np.clip(np.sum(L_full**2, axis=1), 0.0, 1.0)
    explained_var_frac = float(np.sum(svals[:k_eff] ** 2) / max(float(np.sum(svals**2)), 1e-12))

    # Also compute an empirical validation-only scalar scale ratio on random projections as diagnostic
    return {
        "rho": float(best_rho),
        "rank_used": int(k_eff),
        "n_val": int(n_va),
        "svd_explained_var_frac": round(explained_var_frac, 4),
        "cv_scores": {str(k): round(v, 5) for k, v in mean_cv.items()},
        "L_k": L_full,
        "diag_lr": diag_lr_full,
    }


def propagate_pathway_std_lowrank(
    gene_std: np.ndarray,
    w: np.ndarray,
    cov_model: dict[str, Any],
) -> np.ndarray:
    """Compute covariance-aware pathway std sigma_{S,cov}(i) = sqrt(v_i^T R_rho v_i) in O(NGK)."""
    rho = float(cov_model["rho"])
    L_k = cov_model["L_k"]  # (G, K)
    diag_lr = cov_model["diag_lr"]  # (G,)
    d_rho = np.maximum(1.0 - rho * diag_lr, 0.0)  # (G,)

    v = np.maximum(gene_std, 1e-6) * w[None, :]  # (N, G)
    var_diag_part = (v * v) @ d_rho  # (N,)
    proj = v @ L_k  # (N, K)
    var_lr_part = rho * np.sum(proj * proj, axis=1)  # (N,)
    return np.sqrt(np.maximum(var_diag_part + var_lr_part, 1e-12))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Stage 3 Enhancement] Low-Rank Validation Residual Covariance Calibration on {device} ===", flush=True)

    op3_genes = pd.read_csv(PROC_OP3 / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_meta = pd.read_csv(PROC_OP3 / "op3_donor_meta.csv")
    y_delta = np.load(PROC_OP3 / "op3_donor_delta.npy").astype(np.float32)
    ctrl_expr = np.load(PROC_OP3 / "op3_donor_ctrl.npy").astype(np.float32)
    cell_col, donor_col, dose_col = "cell_type_orig", "donor_id", "dose_uM"

    drugs_all = op3_meta["sm_name"].astype(str).to_numpy()
    drug_dose_keys = np.array(
        [f"{d}@{float(ds):.4g}" for d, ds in zip(op3_meta["sm_name"].astype(str), op3_meta[dose_col].astype(float))],
        dtype=object,
    )
    cells_all = op3_meta[cell_col].astype(str).to_numpy()
    drug_chem = featurize_smiles(op3_meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(op3_meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    minilm_dir = BASE / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
    cell_emb_map = encode_cell_descriptions(op3_meta[cell_col].astype(str).tolist(), minilm_dir)
    cell_sem = np.vstack([cell_emb_map[str(c)] for c in op3_meta[cell_col]]).astype(np.float32)

    # Load independent dual-cohort LN signatures (from Part 1 saved spatial shifts + GSE200306)
    gse200306 = extract_gse200306_signatures(op3_genes)
    sh = np.load(OUT_DIR / "ln_spatial_shifts_op3_2416.npz", allow_pickle=True)

    def unit(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    ln_signatures: dict[str, dict[str, Any]] = {
        "Spatial_Myeloid_SLE": {"w": unit(sh["myeloid_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_Myeloid_GlomNiche_SLE": {"w": unit(sh["myeloid_glom_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_B_Plasma_SLE": {"w": unit(sh["b_sle_vs_ctrl"]), "cells": ["B cells"]},
        "Clinical_Glom_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_Glom_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Refractory_NR2": {"w": gse200306["unit_vectors"]["Clinical_Glom_Refractory_NR2"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Remission_CR2_CR1": {"w": gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_TI_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_TI_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
    }

    splits = ["unseen_cell_context", "double_ood"]
    seeds = [42, 123, 2026]
    competitors = [
        "deep_ensemble",
        "map_kg",
        "zo1_retrieval_relhead",
        "zo1_relhead_on_deepens",
        "pertdiff",
        "cmonge",
        "ridge",
        "routeA_final_no_shift_gate",
        "routeA_final_no_cf_fusion",
        "routeA_final_no_shift_cal",
    ]

    cov_fit_meta: dict[str, Any] = {}
    cov_models: dict[tuple[str, int], dict[str, Any]] = {}
    parity_checks: dict[str, float] = {}

    # Step 1: Fit frozen routeA_final_full per (split, seed) strictly on train/val & extract validation-only low-rank cov
    for split_name in splits:
        cov_fit_meta[split_name] = {}
        for seed in seeds:
            ts = time.time()
            split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_{split_name}_seed{seed}.json").read_text())
            tr_m, va_m, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)

            pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=seed)
            ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
            cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
            cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
            ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

            cf_mod = fit_crossfit_reliability_module(
                drug_dose_keys[tr_m], drugs_all[tr_m], cells_all[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m], seed=seed
            )
            anchor_va, cf_va = query_crossfit_module(cf_mod, drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m])
            anchor_te, cf_te = query_crossfit_module(cf_mod, drug_dose_keys[te_m], cells_all[te_m], drug_all[te_m], ctrl_expr[te_m])

            fit_out = fit_frozen_final_and_get_val_test(
                ctrl_z[tr_m], cell_sem[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m],
                ctrl_z[va_m], cell_sem[va_m], drug_all[va_m], ctrl_expr[va_m], y_delta[va_m],
                ctrl_z[te_m], cell_sem[te_m], drug_all[te_m], ctrl_expr[te_m],
                cf_mod=cf_mod, anchor_va=anchor_va, cf_va=cf_va, anchor_te=anchor_te, cf_te=cf_te,
                seed=seed, device=device,
            )

            # Verify parity against Stage 1 frozen .npz predictions (must be ~0 difference)
            s1_arr = np.load(find_model_npz(split_name, seed, "routeA_final_full"))
            max_diff_mu = float(np.max(np.abs(fit_out["te_pred"] - s1_arr["y_pred_mean"])))
            parity_checks[f"{split_name}_seed{seed}_max_abs_mu_diff"] = round(max_diff_mu, 6)

            cm = fit_lowrank_residual_corr_val_only(
                fit_out["va_true"], fit_out["va_pred"], fit_out["va_std"], rank=64, seed=seed
            )
            cov_models[(split_name, seed)] = cm
            cov_fit_meta[split_name][str(seed)] = {
                "rho": cm["rho"],
                "rank_used": cm["rank_used"],
                "n_val": cm["n_val"],
                "svd_explained_var_frac": cm["svd_explained_var_frac"],
                "max_abs_mu_diff_vs_stage1": round(max_diff_mu, 6),
                "elapsed_sec": round(time.time() - ts, 1),
            }
            print(
                f"  [CovFit {split_name:19s} seed={seed}] rho={cm['rho']:.2f}, rank={cm['rank_used']}, "
                f"expl_var={cm['svd_explained_var_frac']:.3f}, parity_diff={max_diff_mu:.2e} ({time.time()-ts:.1f}s)",
                flush=True,
            )

    # Step 2: Evaluate Diagonal vs Low-Rank Covariance Propagation across all 7 LN signatures + 2,000-bootstrap
    comparison: dict[str, Any] = {}
    bootstrap_vs_diag_and_comp: dict[str, Any] = {}

    for split_name in splits:
        comparison[split_name] = {}
        bootstrap_vs_diag_and_comp[split_name] = {}

        pooled_meta_list = []
        s1_yt, s1_yp, s1_ys = [], [], []
        s1_cov_std_by_sig: dict[str, list[np.ndarray]] = {k: [] for k in ln_signatures}
        comp_preds: dict[str, dict[str, list[np.ndarray]]] = {
            c: {"y_true": [], "y_pred_mean": [], "y_pred_std": []} for c in competitors
        }

        for seed in seeds:
            split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_{split_name}_seed{seed}.json").read_text())
            _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
            tm = op3_meta.loc[te_m].reset_index(drop=True).copy()
            tm["seed"] = seed
            pooled_meta_list.append(tm)

            # Use the exact Stage 1 frozen .npz for test predictions & stds
            arr_f = np.load(find_model_npz(split_name, seed, "routeA_final_full"))
            yt_f = np.asarray(arr_f["y_true"], dtype=np.float64)
            yp_f = np.asarray(arr_f["y_pred_mean"], dtype=np.float64)
            ys_f = np.maximum(np.asarray(arr_f["y_pred_std"], dtype=np.float64), 1e-6)
            s1_yt.append(yt_f)
            s1_yp.append(yp_f)
            s1_ys.append(ys_f)

            cm = cov_models[(split_name, seed)]
            for sig_name, sig_cfg in ln_signatures.items():
                s1_cov_std_by_sig[sig_name].append(propagate_pathway_std_lowrank(ys_f, sig_cfg["w"], cm))

            for c in competitors:
                ac = np.load(find_model_npz(split_name, seed, c))
                comp_preds[c]["y_true"].append(np.asarray(ac["y_true"], dtype=np.float64))
                comp_preds[c]["y_pred_mean"].append(np.asarray(ac["y_pred_mean"], dtype=np.float64))
                comp_preds[c]["y_pred_std"].append(np.maximum(np.asarray(ac["y_pred_std"], dtype=np.float64), 1e-6))

        pooled_meta = pd.concat(pooled_meta_list, ignore_index=True)
        yt_all = np.vstack(s1_yt)
        yp_all = np.vstack(s1_yp)
        ys_all = np.vstack(s1_ys)
        comp_cat = {c: {k: np.vstack(v) for k, v in d.items()} for c, d in comp_preds.items()}

        print(f"\n--- Results on {split_name} (Diagonal vs +LowRankCov) ---", flush=True)
        for sig_name, sig_cfg in ln_signatures.items():
            w = sig_cfg["w"]
            w2 = w * w
            cmask = pooled_meta[cell_col].isin(sig_cfg["cells"]).to_numpy()
            s_true = -(yt_all[cmask] @ w)
            s_pred = -(yp_all[cmask] @ w)
            s_std_diag = np.sqrt(np.maximum((ys_all[cmask] ** 2) @ w2, 1e-12))
            s_std_cov = np.concatenate(s1_cov_std_by_sig[sig_name])[cmask]

            res_diag = eval_scalar_signature_metrics(s_true, s_pred, s_std_diag)
            arr_diag = res_diag.pop("_arrays")
            res_cov = eval_scalar_signature_metrics(s_true, s_pred, s_std_cov)
            arr_cov = res_cov.pop("_arrays")

            comparison[split_name][sig_name] = {
                "routeA_final_diag": res_diag,
                "routeA_final_lowrank_cov": res_cov,
                "median_std_inflation_ratio": round(float(np.median(s_std_cov / np.maximum(s_std_diag, 1e-8))), 3),
            }
            bootstrap_vs_diag_and_comp[split_name][sig_name] = {
                "vs_routeA_final_diag": paired_bootstrap_ln(arr_cov, arr_diag, n_boot=2000, seed=42),
            }
            for c in competitors:
                yt_c = comp_cat[c]["y_true"][cmask]
                yp_c = comp_cat[c]["y_pred_mean"][cmask]
                ys_c = comp_cat[c]["y_pred_std"][cmask]
                sc_true = -(yt_c @ w)
                sc_pred = -(yp_c @ w)
                sc_std = np.sqrt(np.maximum((ys_c * ys_c) @ w2, 1e-12))
                rc = eval_scalar_signature_metrics(sc_true, sc_pred, sc_std)
                arr_c = rc.pop("_arrays")
                bootstrap_vs_diag_and_comp[split_name][sig_name][f"vs_{c}"] = paired_bootstrap_ln(
                    arr_cov, arr_c, n_boot=2000, seed=42
                )

            b_vs_d = bootstrap_vs_diag_and_comp[split_name][sig_name]["vs_routeA_final_diag"]
            print(
                f"  [{sig_name:31s}] "
                f"PICP90: {res_diag['picp90_s']:.3f}->{res_cov['picp90_s']:.3f} | "
                f"IS90: {res_diag['is90_s']:.4f}->{res_cov['is90_s']:.4f} (diff={b_vs_d['is90_s']['diff']:+.4f}, sig={b_vs_d['is90_s']['sig_win']}) | "
                f"CRPS: {res_diag['crps_s']:.4f}->{res_cov['crps_s']:.4f} (sig={b_vs_d['crps_s']['sig_win']}) | "
                f"R@70: {res_diag['risk_s_70']:.4f}->{res_cov['risk_s_70']:.4f} | ratio={comparison[split_name][sig_name]['median_std_inflation_ratio']:.2f}x",
                flush=True,
            )

    # Step 3: Re-check Drug-Level LCB90 Top-15 shortlist stability under Low-Rank Cov on unseen_cell_context
    uc_meta_list, uc_yt, uc_yp, uc_ys = [], [], [], []
    uc_cov_by_lin: dict[str, list[np.ndarray]] = {"Myeloid": [], "B_cells": []}
    w_comp_map: dict[str, np.ndarray] = {}
    for lin, sp_k in [("Myeloid", "Spatial_Myeloid_SLE"), ("B_cells", "Spatial_B_Plasma_SLE")]:
        wc = (
            ln_signatures[sp_k]["w"]
            + ln_signatures["Clinical_Glom_Active_LN"]["w"]
            + ln_signatures["Clinical_Glom_Remission_CR2_CR1"]["w"]
        )
        w_comp_map[lin] = unit(wc)

    for seed in seeds:
        split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_unseen_cell_context_seed{seed}.json").read_text())
        _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
        tm = op3_meta.loc[te_m].reset_index(drop=True).copy()
        tm["seed"] = seed
        uc_meta_list.append(tm)
        arr_f = np.load(find_model_npz("unseen_cell_context", seed, "routeA_final_full"))
        ys_f = np.maximum(np.asarray(arr_f["y_pred_std"], dtype=np.float64), 1e-6)
        uc_yt.append(np.asarray(arr_f["y_true"], dtype=np.float64))
        uc_yp.append(np.asarray(arr_f["y_pred_mean"], dtype=np.float64))
        uc_ys.append(ys_f)
        cm = cov_models[("unseen_cell_context", seed)]
        for lin in ["Myeloid", "B_cells"]:
            uc_cov_by_lin[lin].append(propagate_pathway_std_lowrank(ys_f, w_comp_map[lin], cm))

    uc_meta = pd.concat(uc_meta_list, ignore_index=True)
    uc_yt_all = np.vstack(uc_yt)
    uc_yp_all = np.vstack(uc_yp)
    uc_ys_all = np.vstack(uc_ys)

    shortlist_cov_check: dict[str, Any] = {}
    for lin, cell_name in [("Myeloid", "Myeloid cells"), ("B_cells", "B cells")]:
        cmask = (uc_meta[cell_col] == cell_name).to_numpy()
        sub = uc_meta.loc[cmask].reset_index(drop=True)
        yt_c, yp_c, ys_c = uc_yt_all[cmask], uc_yp_all[cmask], uc_ys_all[cmask]
        scov_c = np.concatenate(uc_cov_by_lin[lin])[cmask]
        wc = w_comp_map[lin]
        s_true_c = -(yt_c @ wc)
        s_pred_c = -(yp_c @ wc)
        s_diag_c = np.sqrt(np.maximum((ys_c * ys_c) @ (wc * wc), 1e-12))

        cond_diag = eval_scalar_signature_metrics(s_true_c, s_pred_c, s_diag_c)
        cond_diag.pop("_arrays")
        cond_cov = eval_scalar_signature_metrics(s_true_c, s_pred_c, scov_c)
        cond_cov.pop("_arrays")

        # Drug-level aggregation (RMS of covariance-propagated condition std)
        rows = []
        for drug, idxs in sub.groupby("sm_name").indices.items():
            ii = np.asarray(idxs)
            pm = yp_c[ii].mean(axis=0)
            tm_v = yt_c[ii].mean(axis=0)
            gu = float(np.sqrt(np.mean(ys_c[ii] ** 2)))
            sp_d = float(-(pm @ wc))
            st_d = float(-(tm_v @ wc))
            sig_cov_d = float(np.sqrt(np.mean(scov_c[ii] ** 2)))
            lcb90_cov = sp_d - 1.6448536269514722 * sig_cov_d
            z_cov = sp_d / max(sig_cov_d, 1e-8)
            rows.append(
                {
                    "drug": drug,
                    "global_u_hat": round(gu, 5),
                    "score_comp_pred": round(sp_d, 5),
                    "sigma_comp_cov": round(sig_cov_d, 5),
                    "lcb90_cov": round(lcb90_cov, 5),
                    "z_cov": round(z_cov, 3),
                    "oracle_true_comp": round(st_d, 5),
                    "covered_90_cov": bool(abs(st_d - sp_d) <= 1.6448536269514722 * sig_cov_d),
                }
            )
        df_d = pd.DataFrame(rows)
        q70 = float(np.percentile(df_d["global_u_hat"], 70))
        acc = df_d[df_d["global_u_hat"] <= q70].sort_values("z_cov", ascending=False)
        shortlist_cov_check[lin] = {
            "cond_composite_diag": cond_diag,
            "cond_composite_lowrank_cov": cond_cov,
            "drug_level_picp90_cov": round(float(df_d["covered_90_cov"].mean()), 4),
            "top10_accepted_by_z_cov": acc.head(10).to_dict("records"),
        }

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "parity_checks": parity_checks,
        "cov_fit_meta": cov_fit_meta,
        "ln_signature_cov_comparison": comparison,
        "paired_bootstrap_2000": bootstrap_vs_diag_and_comp,
        "composite_shortlist_cov_check": shortlist_cov_check,
    }
    out_path = OUT_DIR / "stage3_ln_cov_calibration.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSTAGE3_LN_COV_CAL_DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
