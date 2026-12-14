#!/usr/bin/env python3
"""Stage 1 Final Model — Risk-Controlled Single-Cell Perturbation Prediction under Joint Distribution Shifts.

Clean, pure-inductive 3-module architecture (KG permanently removed; DA pruned from core model so
training NEVER touches unlabeled target/test controls — 100% zero-shot inductive at deployment):

  Module 1 — Shift-Gated & Support-Modulated Perturbation Predictor + Validation-Only Conservative Fallback:
    Factorized cell-baseline + cell-invariant drug + FiLM context-interaction heads with smooth
    bounded shift attenuation, bounded expression-support modulation, and train-only LOCO-trust
    conservative fallback.

  Module 2 — Train-Only Cross-Fit Joint OOD Reliability Fusion:
    5-fold drug-grouped + leave-one-cell-out cross-fit residual risk model (zero test leakage).

  Module 3 — Convex Monotone Bounded Proper-Scoring Shift Calibrator:
    Fixes v3's unconstrained dispersion sum (w_ens + w_cf = 1.474 on cross-cancer shift) via an
    exact convex log-scale fusion + single bounded slope tau in [0.60, 1.05] + strictly non-negative
    monotone bounded shift expansions (b_drug >= 0, b_cell >= 0):
      log(sigma_i) = b0 + tau * ((1 - lam) * log_ens_i + lam * cf_log_rmse_i)
                        + b_cell * s_cell_i + b_drug * s_drug_i
    optimized in exact float64 L-BFGS-B strictly on validation for Winkler IS90 + Gaussian CRPS.

Clean unconfounded 4-way ablations (--variants):
  - full          : Complete 3-module final model
  - no_shift_gate : Removes Module 1 (shift-gated operator, expression support & conservative fallback)
  - no_cf_fusion  : Removes Module 2 (cross-fit reliability fusion; lam = 0)
  - no_shift_cal  : Removes Module 3 (monotone bounded shift calibration; raw ensemble std only)
"""

from __future__ import annotations
import os

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, TensorDataset

from common_features import (
    encode_cell_descriptions,
    featurize_smiles,
    fit_ctrl_pca,
    get_split_masks,
)
from evaluate import evaluate_npz
from run_zo1_and_heuristics import Zo1ChemicalOperator


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_knn_shift_distances(
    ref_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int = 8,
    metric: str = "euclidean",
    exclude_self: bool = False,
) -> np.ndarray:
    if metric == "cosine":
        ref_n = ref_emb / np.maximum(np.linalg.norm(ref_emb, axis=1, keepdims=True), 1e-8)
        qry_n = query_emb / np.maximum(np.linalg.norm(query_emb, axis=1, keepdims=True), 1e-8)
        dists = np.maximum(1.0 - (qry_n @ ref_n.T), 0.0)
    else:
        r2 = np.sum(ref_emb**2, axis=1, keepdims=True).T
        q2 = np.sum(query_emb**2, axis=1, keepdims=True)
        dists = np.sqrt(np.maximum(q2 + r2 - 2.0 * (query_emb @ ref_emb.T), 0.0))

    if exclude_self and ref_emb.shape[0] == query_emb.shape[0]:
        np.fill_diagonal(dists, np.inf)

    k_eff = min(k, max(ref_emb.shape[0] - (1 if exclude_self else 0), 1))
    part = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
    return part.mean(axis=1).astype(np.float32)


def bound_shift(d_raw: np.ndarray, med: float, iqr: float) -> np.ndarray:
    """Strictly bounded shift score in [0, 1): tanh(log1p(max((d - med)/iqr, 0)) / 2.0)."""
    z_pos = np.maximum((d_raw - med) / max(iqr, 1e-3), 0.0)
    return np.tanh(np.log1p(z_pos) / 2.0).astype(np.float32)


class RiskControlledPerturbNetFinal(nn.Module):
    """Pure-inductive KG-free, DA-free Shift-Gated Factorized Perturbation Network."""

    def __init__(
        self,
        ctrl_dim: int,
        sem_dim: int,
        drug_dim: int,
        gene_dim: int,
        latent_dim: int = 128,
        hidden: int = 384,
        use_shift_gate: bool = True,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.use_shift_gate = use_shift_gate

        self.ctrl_branch = nn.Sequential(
            nn.LayerNorm(ctrl_dim),
            nn.Linear(ctrl_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
        )
        self.sem_branch = nn.Sequential(
            nn.LayerNorm(sem_dim),
            nn.Linear(sem_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
        )
        self.cell_encoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.cell_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, ctrl_dim),
        )

        self.drug_encoder = nn.Sequential(
            nn.LayerNorm(drug_dim),
            nn.Linear(drug_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.cell_base_head = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, gene_dim),
        )
        self.shared_drug_head = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, gene_dim),
        )
        self.film_gamma = nn.Linear(latent_dim, latent_dim)
        self.film_beta = nn.Linear(latent_dim, latent_dim)
        self.context_head = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, gene_dim),
        )
        self.plain_head = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, gene_dim),
        )

        self.expr_support_alpha = nn.Parameter(torch.zeros(1))

        self.logvar_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + 2, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, gene_dim),
        )
        self.shift_decay_cell = nn.Parameter(torch.tensor(0.9))
        self.shift_decay_drug = nn.Parameter(torch.tensor(0.6))

    def encode_cell(self, ctrl_z: torch.Tensor, sem_e: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.ctrl_branch(ctrl_z), self.sem_branch(sem_e)], dim=-1)
        return self.cell_encoder(h)

    def forward(
        self,
        ctrl_z: torch.Tensor,
        sem_e: torch.Tensor,
        drug_x: torch.Tensor,
        s_cell: torch.Tensor,
        s_drug: torch.Tensor,
        ctrl_log_ratio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_cell = self.encode_cell(ctrl_z, sem_e)
        ctrl_recon = self.cell_decoder(z_cell)
        z_drug = self.drug_encoder(drug_x)

        if self.use_shift_gate:
            delta_cell = self.cell_base_head(z_cell)
            delta_shared = self.shared_drug_head(z_drug)
            gamma = 1.0 + 0.35 * torch.tanh(self.film_gamma(z_cell))
            beta = 0.35 * torch.tanh(self.film_beta(z_cell))
            z_mod = gamma * z_drug + beta
            delta_ctx = self.context_head(torch.cat([z_cell, z_mod], dim=-1))

            dc_rate = F.softplus(self.shift_decay_cell)
            dd_rate = F.softplus(self.shift_decay_drug)
            gate_shared = torch.exp(-0.45 * dd_rate * s_drug).unsqueeze(-1)
            gate_ctx = torch.exp(-dc_rate * s_cell - dd_rate * s_drug).unsqueeze(-1)
            raw_mu = delta_cell + gate_shared * delta_shared + gate_ctx * delta_ctx

            alpha_bounded = 0.6 * torch.sigmoid(self.expr_support_alpha)
            support_scale = torch.exp(torch.clamp(alpha_bounded * ctrl_log_ratio, -0.55, 0.55))
            mu = raw_mu * support_scale
        else:
            mu = self.plain_head(torch.cat([z_cell, z_drug], dim=-1))

        lv_in = torch.cat([z_cell, z_drug, s_cell.unsqueeze(-1), s_drug.unsqueeze(-1)], dim=-1)
        logvar = torch.clamp(self.logvar_head(lv_in), min=-7.0, max=2.0)
        return mu, logvar, z_cell, ctrl_recon


def fit_crossfit_reliability_module(
    drug_keys_tr: np.ndarray,
    drug_groups_tr: np.ndarray,
    cells_tr: np.ndarray,
    drug_feats_tr: np.ndarray,
    ctrl_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Strictly training-only 5-fold cross-fit reliability & safe anchor module (zero test leakage)."""
    n_tr = len(y_tr)
    oof_feats: list[np.ndarray] = []
    oof_log_rmse: list[np.ndarray] = []
    oof_df: list[np.ndarray] = []
    oof_is_cell_holdout: list[np.ndarray] = []
    oof_true_cell_hold: list[np.ndarray] = []
    oof_pred_cell_hold: list[np.ndarray] = []

    uniq_drugs = np.unique(drug_groups_tr)
    n_splits_drug = min(5, len(uniq_drugs))
    if n_splits_drug >= 2:
        gkf = GroupKFold(n_splits=n_splits_drug)
        for tr_i, va_i in gkf.split(np.arange(n_tr), groups=drug_groups_tr):
            op = Zo1ChemicalOperator().fit(
                drug_keys_tr[tr_i], cells_tr[tr_i], drug_feats_tr[tr_i], ctrl_tr[tr_i], y_tr[tr_i]
            )
            p_va, f_va = op.predict_with_diagnostics(
                drug_keys_tr[va_i], cells_tr[va_i], drug_feats_tr[va_i], ctrl_tr[va_i]
            )
            rmse_va = np.sqrt(np.mean((y_tr[va_i] - p_va) ** 2, axis=1))
            oof_feats.append(f_va)
            oof_log_rmse.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_df.append(drug_feats_tr[va_i])
            oof_is_cell_holdout.append(np.zeros(len(va_i), dtype=np.float32))

    uniq_cells = np.unique(cells_tr)
    if len(uniq_cells) >= 2:
        for c_hold in uniq_cells:
            va_i = np.where(cells_tr == c_hold)[0]
            tr_i = np.where(cells_tr != c_hold)[0]
            if len(va_i) == 0 or len(tr_i) < 10:
                continue
            op = Zo1ChemicalOperator().fit(
                drug_keys_tr[tr_i], cells_tr[tr_i], drug_feats_tr[tr_i], ctrl_tr[tr_i], y_tr[tr_i]
            )
            p_va, f_va = op.predict_with_diagnostics(
                drug_keys_tr[va_i], cells_tr[va_i], drug_feats_tr[va_i], ctrl_tr[va_i]
            )
            rmse_va = np.sqrt(np.mean((y_tr[va_i] - p_va) ** 2, axis=1))
            oof_feats.append(f_va)
            oof_log_rmse.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_df.append(drug_feats_tr[va_i])
            oof_is_cell_holdout.append(np.ones(len(va_i), dtype=np.float32))
            oof_true_cell_hold.append(y_tr[va_i])
            oof_pred_cell_hold.append(p_va)

    if not oof_feats:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in kf.split(np.arange(n_tr)):
            op = Zo1ChemicalOperator().fit(
                drug_keys_tr[tr_i], cells_tr[tr_i], drug_feats_tr[tr_i], ctrl_tr[tr_i], y_tr[tr_i]
            )
            p_va, f_va = op.predict_with_diagnostics(
                drug_keys_tr[va_i], cells_tr[va_i], drug_feats_tr[va_i], ctrl_tr[va_i]
            )
            rmse_va = np.sqrt(np.mean((y_tr[va_i] - p_va) ** 2, axis=1))
            oof_feats.append(f_va)
            oof_log_rmse.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_df.append(drug_feats_tr[va_i])
            oof_is_cell_holdout.append(np.zeros(len(va_i), dtype=np.float32))

    x_oof = np.vstack(oof_feats).astype(np.float32)
    y_oof = np.concatenate(oof_log_rmse).astype(np.float32)
    is_ch = np.concatenate(oof_is_cell_holdout).astype(np.float32)
    ref_df = np.vstack(oof_df).astype(np.float32)
    ref_df_n = ref_df / np.maximum(np.linalg.norm(ref_df, axis=1, keepdims=True), 1e-8)

    sims = ref_df_n @ ref_df_n.T
    np.fill_diagonal(sims, -1e9)
    k_nn = min(8, len(y_oof) - 1)
    nn_oof = np.zeros(len(y_oof), dtype=np.float32)
    for i in range(len(y_oof)):
        idx = np.argpartition(sims[i], -k_nn)[-k_nn:]
        nn_oof[i] = float(np.mean(y_oof[idx]))

    x_full = np.hstack([x_oof, nn_oof[:, None]]).astype(np.float32)
    f_mean = x_full.mean(axis=0, keepdims=True)
    f_std = np.maximum(x_full.std(axis=0, keepdims=True), 1e-4)
    x_std = np.clip((x_full - f_mean) / f_std, -6.0, 6.0)

    head = Ridge(alpha=15.0, random_state=seed)
    head.fit(x_std, y_oof)

    # Strictly train-only empirical OOF cell-shift & drug-shift inflation priors
    if np.any(is_ch > 0.5) and np.any(is_ch < 0.5):
        cell_shift_inflation = float(
            np.clip(np.mean(y_oof[is_ch > 0.5]) - np.mean(y_oof[is_ch < 0.5]), 0.0, 0.30)
        )
    else:
        cell_shift_inflation = 0.12

    full_op = Zo1ChemicalOperator().fit(drug_keys_tr, cells_tr, drug_feats_tr, ctrl_tr, y_tr)
    p_in, _ = full_op.predict_with_diagnostics(drug_keys_tr, cells_tr, drug_feats_tr, ctrl_tr)
    in_log_rmse = float(np.mean(np.log(np.maximum(np.sqrt(np.mean((y_tr - p_in) ** 2, axis=1)), 1e-5))))
    drug_oof_mask = is_ch < 0.5
    if np.any(drug_oof_mask):
        drug_shift_inflation = float(np.clip(np.mean(y_oof[drug_oof_mask]) - in_log_rmse, 0.0, 0.25))
    else:
        drug_shift_inflation = 0.06

    anchor_trust_cell = 0.0
    if oof_true_cell_hold:
        y_ch = np.vstack(oof_true_cell_hold)
        p_ch = np.vstack(oof_pred_cell_hold)
        g_mu = y_tr.mean(axis=0, keepdims=True)
        mse_eq11 = float(np.mean((y_ch - p_ch) ** 2))
        mse_mean = float(np.mean((y_ch - g_mu) ** 2))
        if mse_eq11 < mse_mean:
            rel_gain = (mse_mean - mse_eq11) / max(mse_mean, 1e-8)
            anchor_trust_cell = float(np.clip(rel_gain * 5.0, 0.0, 1.0))

    return {
        "op": full_op,
        "head": head,
        "f_mean": f_mean,
        "f_std": f_std,
        "ref_df_n": ref_df_n,
        "ref_oof_log_rmse": y_oof,
        "cell_shift_inflation": round(cell_shift_inflation, 4),
        "drug_shift_inflation": round(drug_shift_inflation, 4),
        "anchor_trust_cell": round(anchor_trust_cell, 4),
    }


def query_crossfit_module(
    cf: dict[str, Any],
    drug_keys: np.ndarray,
    cells: np.ndarray,
    drug_feats: np.ndarray,
    ctrl_expr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (anchor_pred, cf_log_rmse_score) at query time with zero test leakage."""
    anchor_pred, feats_9 = cf["op"].predict_with_diagnostics(drug_keys, cells, drug_feats, ctrl_expr)
    q_n = drug_feats / np.maximum(np.linalg.norm(drug_feats, axis=1, keepdims=True), 1e-8)
    sims = q_n @ cf["ref_df_n"].T
    k_nn = min(8, len(cf["ref_oof_log_rmse"]))
    nn_err = np.zeros(len(drug_feats), dtype=np.float32)
    for i in range(len(drug_feats)):
        idx = np.argpartition(sims[i], -k_nn)[-k_nn:]
        nn_err[i] = float(np.mean(cf["ref_oof_log_rmse"][idx]))

    x_full = np.hstack([feats_9, nn_err[:, None]]).astype(np.float32)
    x_std = np.clip((x_full - cf["f_mean"]) / cf["f_std"], -6.0, 6.0)
    cf_log_rmse = cf["head"].predict(x_std).astype(np.float32)
    return anchor_pred, cf_log_rmse


def fit_monotone_convex_calibrator(
    val_true: np.ndarray,
    val_pred: np.ndarray,
    val_ens_std: np.ndarray,
    val_cf_log_rmse: np.ndarray,
    val_s_cell: np.ndarray,
    val_s_drug: np.ndarray,
    cell_shift_inflation: float,
    drug_shift_inflation: float,
    use_cf_fusion: bool = True,
) -> dict[str, float]:
    """Convex Monotone Bounded Proper-Scoring Shift Calibrator (strictly validation-only, float64).

    Parametrization:
      fused_log_i = (1 - lam) * log_ens_i + lam * cf_log_rmse_i
      log_cond_i  = b0 + tau * fused_log_i + b_cell * s_cell_i + b_drug * s_drug_i
      sigma_{i,g} = unit_gene_std_{i,g} * exp(log_cond_i)

    Exact convex mixing guarantees (1 - lam) + lam == 1.0 identically, and tau in [0.60, 1.05]
    prevents runaway double-counting of negative log-RMSE scales under cross-lineage shift.
    Strict physical monotonicity (b_cell >= 0, b_drug >= 0) prevents interval contraction on OOD.
    """
    val_true_f64 = np.asarray(val_true, dtype=np.float64)
    val_pred_f64 = np.asarray(val_pred, dtype=np.float64)
    val_std_safe = np.maximum(np.asarray(val_ens_std, dtype=np.float64), 1e-6)
    val_ens_rms = np.sqrt(np.mean(val_std_safe**2, axis=1))
    unit_gene = val_std_safe / np.maximum(val_ens_rms[:, None], 1e-6)

    log_ens = np.log(np.maximum(val_ens_rms, 1e-5))
    cf_f64 = np.asarray(val_cf_log_rmse, dtype=np.float64)
    cond_rmse = np.sqrt(np.mean((val_true_f64 - val_pred_f64) ** 2, axis=1))
    target_log_rmse = np.log(np.maximum(cond_rmse, 1e-5))
    target_log_centered = target_log_rmse - float(np.mean(target_log_rmse))

    n_genes = val_true_f64.shape[1]
    if n_genes > 512:
        step = max(1, n_genes // 512)
        yt_s = val_true_f64[:, ::step]
        yp_s = val_pred_f64[:, ::step]
        ug_s = unit_gene[:, ::step]
    else:
        yt_s, yp_s, ug_s = val_true_f64, val_pred_f64, unit_gene

    z90 = 1.6448536269514722
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    sc_f64 = np.asarray(val_s_cell, dtype=np.float64)
    sd_f64 = np.asarray(val_s_drug, dtype=np.float64)

    prior_bc = float(np.clip(0.50 * cell_shift_inflation, 0.0, 0.25))
    prior_bd = float(np.clip(0.35 * drug_shift_inflation, 0.0, 0.20))

    def objective(params: np.ndarray) -> float:
        b0, tau, lam, b_cell, b_drug = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
        )
        if not use_cf_fusion:
            lam = 0.0
        fused_log = (1.0 - lam) * log_ens + lam * cf_f64
        log_cond = np.clip(b0 + tau * fused_log + b_cell * sc_f64 + b_drug * sd_f64, -4.2, 0.5)
        sig = np.maximum(ug_s * np.exp(log_cond)[:, None], 1e-5)

        # 1. Strictly proper Winkler Interval Score (alpha=0.10)
        hw = z90 * sig
        below = np.maximum((yp_s - hw) - yt_s, 0.0)
        above = np.maximum(yt_s - (yp_s + hw), 0.0)
        is90 = float(np.mean(2.0 * hw + 20.0 * (below + above)))

        # 2. Strictly proper Gaussian CRPS
        z = (yt_s - yp_s) / sig
        crps = float(np.mean(sig * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - inv_sqrt_pi)))

        # 3. Centered condition-level ranking alignment
        log_cond_c = log_cond - float(np.mean(log_cond))
        rank_mse = float(np.mean((log_cond_c - target_log_centered) ** 2))

        # 4. Gentle smooth validation coverage floor (prevents systematic under-coverage without blowing up width)
        emp_cov = float(np.mean(np.abs(yt_s - yp_s) <= hw))
        cov_pen = 0.8 * max(0.895 - emp_cov, 0.0) ** 2

        reg = (
            0.02 * ((tau - 0.90) ** 2)
            + (0.02 * ((lam - 0.45) ** 2) if use_cf_fusion else 0.0)
            + 0.025 * ((b_cell - prior_bc) ** 2 + (b_drug - prior_bd) ** 2)
        )
        return is90 + 4.0 * crps + 0.15 * rank_mse + cov_pen + reg

    if use_cf_fusion:
        x0 = np.array([-0.10, 0.90, 0.45, prior_bc, prior_bd], dtype=np.float64)
        bounds = [(-1.5, 1.5), (0.60, 1.05), (0.20, 0.80), (0.0, 0.28), (0.0, 0.28)]
    else:
        x0 = np.array([-0.10, 0.90, 0.0, prior_bc, prior_bd], dtype=np.float64)
        bounds = [(-1.5, 1.5), (0.60, 1.05), (0.0, 0.0), (0.0, 0.28), (0.0, 0.28)]

    res = minimize(
        objective,
        x0=x0,
        bounds=bounds,
        method="L-BFGS-B",
        options={"eps": 1e-4, "ftol": 1e-11, "gtol": 1e-7},
    )
    b0, tau, lam, b_cell, b_drug = [float(v) for v in res.x]
    if not use_cf_fusion:
        lam = 0.0
    # Monotone non-negative OOF safety floors (strictly training-only, bounded <= 0.28)
    b_cell_eff = float(np.clip(max(b_cell, prior_bc), 0.0, 0.28))
    b_drug_eff = float(np.clip(max(b_drug, 0.5 * prior_bd), 0.0, 0.28))
    return {
        "b0": round(b0, 4),
        "tau": round(tau, 4),
        "lam": round(lam, 4),
        "w_ens": round(tau * (1.0 - lam), 4),
        "w_cf": round(tau * lam, 4),
        "b_cell": round(b_cell_eff, 4),
        "b_drug": round(b_drug_eff, 4),
    }


def apply_monotone_convex_calibrator(
    ens_std: np.ndarray,
    cf_log_rmse: np.ndarray,
    s_cell: np.ndarray,
    s_drug: np.ndarray,
    cal: dict[str, float],
) -> np.ndarray:
    std_safe = np.maximum(np.asarray(ens_std, dtype=np.float64), 1e-6)
    ens_rms = np.sqrt(np.mean(std_safe**2, axis=1))
    unit_gene = std_safe / np.maximum(ens_rms[:, None], 1e-6)
    log_ens = np.log(np.maximum(ens_rms, 1e-5))
    fused_log = (1.0 - cal["lam"]) * log_ens + cal["lam"] * np.asarray(cf_log_rmse, dtype=np.float64)
    log_cond = np.clip(
        cal["b0"]
        + cal["tau"] * fused_log
        + cal["b_cell"] * np.asarray(s_cell, dtype=np.float64)
        + cal["b_drug"] * np.asarray(s_drug, dtype=np.float64),
        -4.2,
        0.5,
    )
    return np.maximum(unit_gene * np.exp(log_cond)[:, None], 1e-5).astype(np.float32)


def fit_fallback_weight_val_only(
    val_true: np.ndarray,
    val_neural_pred: np.ndarray,
    val_anchor_pred: np.ndarray,
    val_s_joint: np.ndarray,
) -> float:
    """Validation-only risk-gated conservative fallback weight gamma_fb in [0, 0.45]."""
    best_g = 0.0
    best_mse = float(np.mean((val_true - val_neural_pred) ** 2))
    gate_base = (0.25 + 0.75 * val_s_joint)[:, None]
    for g in np.linspace(0.0, 0.45, 19):
        w = float(g) * gate_base
        pred = (1.0 - w) * val_neural_pred + w * val_anchor_pred
        mse = float(np.mean((val_true - pred) ** 2))
        if mse < best_mse - 1e-7:
            best_mse = mse
            best_g = float(g)
    return round(best_g, 4)


def train_and_eval_final_variant(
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
    variant: str,
    seed: int,
    device: torch.device,
    n_members: int = 5,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    use_shift_gate = variant != "no_shift_gate"
    use_cf_fusion = variant != "no_cf_fusion"
    use_shift_cal = variant != "no_shift_cal"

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

    cz_va_t = torch.from_numpy(ctrl_z_va).to(device)
    se_va_t = torch.from_numpy(sem_va).to(device)
    dr_va_t = torch.from_numpy(drug_va).to(device)
    sc_va_t = torch.from_numpy(s_cell_va).to(device)
    sd_va_t = torch.from_numpy(s_drug_va).to(device)
    lr_va_t = torch.from_numpy(lr_va).to(device)
    y_va_t = torch.from_numpy(y_va_s).to(device)

    cz_te_t = torch.from_numpy(ctrl_z_te).to(device)
    se_te_t = torch.from_numpy(sem_te).to(device)
    dr_te_t = torch.from_numpy(drug_te).to(device)
    sc_te_t = torch.from_numpy(s_cell_te).to(device)
    sd_te_t = torch.from_numpy(s_drug_te).to(device)
    lr_te_t = torch.from_numpy(lr_te).to(device)

    va_mus, va_vars = [], []
    te_mus, te_vars = [], []

    for m_idx in range(n_members):
        set_seed(seed * 100 + m_idx + 17)
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
        model = RiskControlledPerturbNetFinal(
            ctrl_dim=ctrl_z_tr.shape[1],
            sem_dim=sem_tr.shape[1],
            drug_dim=drug_tr.shape[1],
            gene_dim=y_tr.shape[1],
            use_shift_gate=use_shift_gate,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience = 18
        bad = 0

        for ep in range(epochs):
            model.train()
            for cz_b, se_b, dr_b, sc_b, sd_b, lr_b, y_b in loader:
                cz_b = cz_b.to(device)
                se_b = se_b.to(device)
                dr_b = dr_b.to(device)
                sc_b = sc_b.to(device)
                sd_b = sd_b.to(device)
                lr_b = lr_b.to(device)
                y_b = y_b.to(device)

                if use_shift_gate:
                    sc_in = torch.clamp(sc_b + 0.08 * torch.rand_like(sc_b), 0.0, 1.0)
                    sd_in = torch.clamp(sd_b + 0.08 * torch.rand_like(sd_b), 0.0, 1.0)
                else:
                    sc_in, sd_in = sc_b, sd_b

                mu, logvar, _, ctrl_rec = model(cz_b, se_b, dr_b, sc_in, sd_in, lr_b)

                sq = (y_b - mu) ** 2
                mse_loss = sq.mean()
                nll_loss = 0.5 * (logvar + sq * torch.exp(-logvar)).mean()
                rec_loss = F.mse_loss(ctrl_rec, cz_b)
                loss = 0.65 * mse_loss + 0.35 * nll_loss + 0.04 * rec_loss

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
                if bad >= patience and ep >= 25:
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
    if use_shift_gate:
        trust = float(cf_mod.get("anchor_trust_cell", 0.0))
        g_mu = y_tr.mean(axis=0, keepdims=True).astype(np.float32)
        safe_anchor_va = trust * anchor_va + (1.0 - trust) * g_mu
        safe_anchor_te = trust * anchor_te + (1.0 - trust) * g_mu
        gamma_fb = fit_fallback_weight_val_only(y_va, va_pred_neural, safe_anchor_va, s_joint_va)
        w_va = (gamma_fb * (0.20 + 0.80 * s_joint_va))[:, None].astype(np.float32)
        w_te = (gamma_fb * (0.20 + 0.80 * s_joint_te))[:, None].astype(np.float32)
        va_pred = (1.0 - w_va) * va_pred_neural + w_va * safe_anchor_va
        te_pred = (1.0 - w_te) * te_pred_neural + w_te * safe_anchor_te
    else:
        gamma_fb = 0.0
        va_pred = va_pred_neural
        te_pred = te_pred_neural

    if use_shift_cal:
        cal_info = fit_monotone_convex_calibrator(
            val_true=y_va,
            val_pred=va_pred,
            val_ens_std=va_ens_std,
            val_cf_log_rmse=cf_va,
            val_s_cell=s_cell_va,
            val_s_drug=s_drug_va,
            cell_shift_inflation=cf_mod["cell_shift_inflation"],
            drug_shift_inflation=cf_mod["drug_shift_inflation"],
            use_cf_fusion=use_cf_fusion,
        )
        te_std = apply_monotone_convex_calibrator(te_ens_std, cf_te, s_cell_te, s_drug_te, cal_info)
    else:
        cal_info = {"b0": 0.0, "tau": 1.0, "lam": 0.0, "w_ens": 1.0, "w_cf": 0.0, "b_cell": 0.0, "b_drug": 0.0}
        te_std = te_ens_std

    cal_info["gamma_fb"] = gamma_fb
    return te_pred.astype(np.float32), te_std.astype(np.float32), cal_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 Final (clean 3-module inductive) model & 4-way ablations.")
    parser.add_argument("--dataset", choices=["op3", "sciplex3"], required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full", "no_shift_gate", "no_cf_fusion", "no_shift_cal"],
    )
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running Stage 1 Final (3-module pure-inductive) on {args.dataset} | device={device} | seeds={args.seeds} | variants={args.variants}",
        flush=True,
    )

    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    proc = base / "data" / "processed" / args.dataset
    out_dir = base / "results" / f"stage1_final_{args.dataset}"
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "op3":
        meta = pd.read_csv(proc / "op3_donor_meta.csv")
        y_delta = np.load(proc / "op3_donor_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "op3_donor_ctrl.npy").astype(np.float32)
        cell_col, donor_col, dose_col = "cell_type_orig", "donor_id", "dose_uM"
    else:
        meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
        y_delta = np.load(proc / "sciplex3_rep_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "sciplex3_rep_ctrl.npy").astype(np.float32)
        cell_col, donor_col, dose_col = "cell_type", "replicate", "dose_nM"

    drugs_all = meta["sm_name"].astype(str).to_numpy()
    drug_dose_keys = np.array(
        [f"{d}@{float(ds):.4g}" for d, ds in zip(meta["sm_name"].astype(str), meta[dose_col].astype(float))],
        dtype=object,
    )
    cells_all = meta[cell_col].astype(str).to_numpy()

    drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    minilm_dir = base / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
    cell_emb_map = encode_cell_descriptions(meta[cell_col].astype(str).tolist(), minilm_dir)
    cell_sem = np.vstack([cell_emb_map[str(c)] for c in meta[cell_col]]).astype(np.float32)

    cal_records: dict[str, Any] = {}
    for split_name in args.splits:
        cal_records[split_name] = {}
        for seed in args.seeds:
            cal_records[split_name][str(seed)] = {}
            split_path = proc / "splits" / f"{args.dataset}_{split_name}_seed{seed}.json"
            split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
            tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
            if va_m.sum() == 0:
                va_m = tr_m

            pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=seed)
            ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
            cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
            cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
            ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

            cf_mod = fit_crossfit_reliability_module(
                drug_dose_keys[tr_m],
                drugs_all[tr_m],
                cells_all[tr_m],
                drug_all[tr_m],
                ctrl_expr[tr_m],
                y_delta[tr_m],
                seed=seed,
            )
            anchor_va, cf_va = query_crossfit_module(
                cf_mod, drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m]
            )
            anchor_te, cf_te = query_crossfit_module(
                cf_mod, drug_dose_keys[te_m], cells_all[te_m], drug_all[te_m], ctrl_expr[te_m]
            )

            for variant in args.variants:
                t0 = time.time()
                pred_mu, pred_std, cal_info = train_and_eval_final_variant(
                    ctrl_z[tr_m], cell_sem[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m],
                    ctrl_z[va_m], cell_sem[va_m], drug_all[va_m], ctrl_expr[va_m], y_delta[va_m],
                    ctrl_z[te_m], cell_sem[te_m], drug_all[te_m], ctrl_expr[te_m],
                    cf_mod=cf_mod,
                    anchor_va=anchor_va,
                    cf_va=cf_va,
                    anchor_te=anchor_te,
                    cf_te=cf_te,
                    variant=variant,
                    seed=seed,
                    device=device,
                )
                npz_path = preds_dir / f"{args.dataset}_{split_name}_seed{seed}_routeA_final_{variant}.npz"
                np.savez_compressed(npz_path, y_true=y_delta[te_m], y_pred_mean=pred_mu, y_pred_std=pred_std)
                metrics = evaluate_npz(npz_path)
                cal_records[split_name][str(seed)][f"routeA_final_{variant}"] = cal_info
                pm = metrics["prediction_metrics"]
                um = metrics["uncertainty_metrics"]
                print(
                    f"[{args.dataset} | {split_name} | seed={seed} | routeA_final_{variant}] "
                    f"MRRMSE={pm['mrrmse']:.4f} Top20r={pm['delta_pearson_top20_deg']:.4f} | "
                    f"Rho={um['error_uncertainty_spearman']:.3f} AURC={um['selective_prediction_aurc']:.4f} "
                    f"R@70={um['risk_at_cov_70']:.4f} R@80={um['risk_at_cov_80']:.4f} | "
                    f"PICP90={um['picp_90']:.3f} MPIW={um['mpiw_90']:.4f} IS90={um['winkler_interval_score_90']:.4f} "
                    f"CRPS={um['crps_gaussian']:.4f} ECE={um['ece_gaussian']:.3f} cal={cal_info} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    seed_tag = "_".join(str(s) for s in args.seeds)
    (out_dir / f"{args.dataset}_final_cal_params_seeds_{seed_tag}.json").write_text(
        json.dumps(cal_records, indent=2), encoding="utf-8"
    )
    print(f"STAGE1_FINAL_DONE ({args.dataset} seeds={args.seeds}) in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
