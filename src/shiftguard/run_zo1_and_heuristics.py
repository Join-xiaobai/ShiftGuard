#!/usr/bin/env python3
"""CPU-only Zo-1 (Closed-Form Retrieval + Cross-Fit Reliability Head) & Simple Heuristic Uncertainty Controls.

Implements two critical reviewer controls strictly on the frozen 3-seed OP3 & SciPlex3 splits
with ZERO test-label leakage and ZERO GPU usage:

1. `zo1_retrieval_relhead`:
   Faithful adaptation of Zo-1 (Zo-1 preprint, Sections 4.1, 4.2.2, 4.2.6, 4.4):
     - Transport / seen-drug in seen-context: softmax donor-context weighting (T=0.1) +
       diagonal per-gene ridge (mu=0.1) + full residual ridge (lambda=0.1) (Eq. 7-9).
     - Zero-shot context (`unseen_cell_context`): Eq. (11) multiplicative control-profile
       transport r_g = ((phi_{c,g} + eps) / (phi_bar_g + eps))^gamma with gamma=1.0, eps=0.05.
     - Unseen perturbation (`drug_scaffold_split`): top-m=32 chemical similarity kernel (Axis P)
       + rank-128 SVD ridge (lambda=1.0) in target context.
     - Joint unseen (`double_ood`): top-m=32 cross-context chemical similarity retrieval + Eq. (11)
       multiplicative control-profile transport.
     - Cross-fit Reliability Head (Section 4.2.6): 5-fold cross-fit (combining drug-grouped and
       context-aware folds so donor-free queries are seen during cross-fit, per Section 5.7) using
       prediction-time features [n_donors, donor_agreement, log_kernel_mass, analogue_norm,
       pred_norm, pred_specificity, ctrl_shift_l2, ctrl_shift_cos, nn_oof_rmse], followed by
       validation-only scale calibration for fair interval & CRPS evaluation.

2. Direct Head-to-Head Uncertainty Controls attached to calibrated `deep_ensemble` predictions
   (identical y_pred_mean, isolating ONLY uncertainty/risk-ranking quality):
     - `zo1_relhead_on_deepens`: Zo-1 Section 4.2.6 reliability features trained via cross-fit
       surrogate + validation calibration on top of Deep Ensemble predictions.
     - `heuristic_pred_norm`: predicted response L2 norm ||Delta_pred||_2 (Zo-1 Section 5.7 claim).
     - `heuristic_knn_cell`: Euclidean kNN shift distance d_cell in standardized control+semantic space.
     - `heuristic_knn_drug`: Cosine kNN shift distance d_drug in Morgan+MACCS+dose chemical space.
     - `heuristic_knn_joint`: Equal-weight joint kNN shift distance (d_cell + d_drug).
"""

from __future__ import annotations
import os

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from common_features import (
    encode_cell_descriptions,
    featurize_smiles,
    fit_ctrl_pca,
    get_split_masks,
)
from evaluate import evaluate_npz


def compute_knn_shift_distances(
    ref_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int = 8,
    metric: str = "euclidean",
    exclude_self: bool = False,
) -> np.ndarray:
    """Mean distance to k nearest neighbors in ref_emb."""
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


class Zo1ChemicalOperator:
    """Faithful closed-form Zo-1 chemical perturbation operator (Sections 4.1, 4.2.2, 4.4)."""

    def __init__(
        self,
        mu_diag: float = 0.1,
        lam_transport: float = 0.1,
        lam_unseen: float = 1.0,
        top_m: int = 32,
        kernel_temp: float = 0.15,
        donor_temp: float = 0.10,
        eq11_gamma: float = 1.0,
        eq11_eps: float = 0.05,
        svd_rank: int = 128,
    ) -> None:
        self.mu_diag = mu_diag
        self.lam_transport = lam_transport
        self.lam_unseen = lam_unseen
        self.top_m = top_m
        self.kernel_temp = kernel_temp
        self.donor_temp = donor_temp
        self.eq11_gamma = eq11_gamma
        self.eq11_eps = eq11_eps
        self.svd_rank = svd_rank

    def fit(
        self,
        drugs: np.ndarray,
        cells: np.ndarray,
        drug_feats: np.ndarray,
        ctrl_expr: np.ndarray,
        y_delta: np.ndarray,
    ) -> "Zo1ChemicalOperator":
        self.n_genes = y_delta.shape[1]
        self.global_mean = y_delta.mean(axis=0).astype(np.float32)
        self.train_ctrl_mean = np.maximum(ctrl_expr.mean(axis=0), 0.0).astype(np.float32)

        # Normalize chemical vectors for similarity kernel
        norms = np.maximum(np.linalg.norm(drug_feats, axis=1, keepdims=True), 1e-8)
        df_norm = (drug_feats / norms).astype(np.float32)

        # Aggregate condition means per (cell, drug) in reference library R
        self.ref_by_drug: dict[str, dict[str, np.ndarray]] = {}
        self.ref_by_cell: dict[str, dict[str, np.ndarray]] = {}
        self.drug_vec_map: dict[str, np.ndarray] = {}
        self.cell_mean: dict[str, np.ndarray] = {}
        self.cell_ctrl_mean: dict[str, np.ndarray] = {}

        df_idx = pd.DataFrame({"cell": cells, "drug": drugs, "row": np.arange(len(drugs))})
        for (c, d), grp in df_idx.groupby(["cell", "drug"]):
            rows = grp["row"].to_numpy()
            mean_y = y_delta[rows].mean(axis=0).astype(np.float32)
            self.ref_by_drug.setdefault(str(d), {})[str(c)] = mean_y
            self.ref_by_cell.setdefault(str(c), {})[str(d)] = mean_y
            if str(d) not in self.drug_vec_map:
                self.drug_vec_map[str(d)] = df_norm[rows[0]]

        for c, grp in df_idx.groupby("cell"):
            rows = grp["row"].to_numpy()
            self.cell_mean[str(c)] = y_delta[rows].mean(axis=0).astype(np.float32)
            self.cell_ctrl_mean[str(c)] = np.maximum(ctrl_expr[rows].mean(axis=0), 0.0).astype(np.float32)

        # Build per-drug global library for double-OOD / cross-context chemical retrieval
        self.all_drugs = sorted(self.ref_by_drug.keys())
        self.all_drug_vecs = np.vstack([self.drug_vec_map[d] for d in self.all_drugs]).astype(np.float32)
        self.all_drug_means = np.vstack(
            [np.mean(list(self.ref_by_drug[d].values()), axis=0) for d in self.all_drugs]
        ).astype(np.float32)

        # Build per-cell chemical retrieval index + rank-128 SVD unseen-pert ridge (Section 4.2.2)
        self.cell_drugs: dict[str, list[str]] = {}
        self.cell_drug_vecs: dict[str, np.ndarray] = {}
        self.cell_drug_deltas: dict[str, np.ndarray] = {}
        self.cell_unseen_ops: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.cell_transport_ops: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.cell_donor_weights: dict[str, dict[str, float]] = {}

        seen_cells = sorted(self.ref_by_cell.keys())

        # Pairwise context response correlations on shared training drugs (Section 4.4, T=0.1)
        for c_tgt in seen_cells:
            corrs: dict[str, float] = {}
            tgt_map = self.ref_by_cell[c_tgt]
            for c_src in seen_cells:
                if c_src == c_tgt:
                    continue
                src_map = self.ref_by_cell[c_src]
                shared = sorted(set(tgt_map.keys()) & set(src_map.keys()))
                if len(shared) >= 5:
                    a = np.concatenate([tgt_map[d] for d in shared])
                    b = np.concatenate([src_map[d] for d in shared])
                    sa, sb = np.std(a), np.std(b)
                    r = float(np.corrcoef(a, b)[0, 1]) if (sa > 1e-8 and sb > 1e-8) else 0.0
                    corrs[c_src] = 0.0 if np.isnan(r) else r
                else:
                    corrs[c_src] = 0.0
            self.cell_donor_weights[c_tgt] = corrs

        # Fit per-cell operators strictly on training conditions
        for c in seen_cells:
            d_list = sorted(self.ref_by_cell[c].keys())
            self.cell_drugs[c] = d_list
            d_vecs = np.vstack([self.drug_vec_map[d] for d in d_list]).astype(np.float32)
            d_deltas = np.vstack([self.ref_by_cell[c][d] for d in d_list]).astype(np.float32)
            self.cell_drug_vecs[c] = d_vecs
            self.cell_drug_deltas[c] = d_deltas

            # 1) Unseen-perturbation single ridge (lambda=1.0) in rank-128 basis (Section 4.2.2)
            n_c = len(d_list)
            if n_c >= 6:
                sim = d_vecs @ d_vecs.T
                np.fill_diagonal(sim, -1e9)
                m_eff = min(self.top_m, n_c - 1)
                x_analog = np.zeros_like(d_deltas)
                for i in range(n_c):
                    top_idx = np.argpartition(sim[i], -m_eff)[-m_eff:]
                    s_top = sim[i, top_idx]
                    w = np.exp((s_top - s_top.max()) / self.kernel_temp)
                    w = w / np.maximum(w.sum(), 1e-8)
                    x_analog[i] = w @ d_deltas[top_idx]

                x_mu = x_analog.mean(axis=0, keepdims=True)
                y_mu = d_deltas.mean(axis=0, keepdims=True)
                xc = x_analog - x_mu
                yc = d_deltas - y_mu

                rank_eff = min(self.svd_rank, n_c - 1, self.n_genes - 1)
                if rank_eff >= 2:
                    svd = TruncatedSVD(n_components=rank_eff, random_state=42)
                    u_basis = svd.fit_transform(yc)  # (n_c, r)
                    v_basis = svd.components_.astype(np.float32)  # (r, G)
                    # Project xc and yc into basis V (r dims) and fit ridge lambda=1.0
                    xz = xc @ v_basis.T  # (n_c, r)
                    yz = yc @ v_basis.T  # (n_c, r)
                    gram = xz.T @ xz + self.lam_unseen * np.eye(rank_eff, dtype=np.float32)
                    w_z = np.linalg.solve(gram, xz.T @ yz).astype(np.float32)
                    self.cell_unseen_ops[c] = (x_mu[0], y_mu[0], v_basis, w_z)

            # 2) Transport operator (Eq. 7-9: diagonal rescale mu=0.1 + full residual ridge lambda=0.1)
            x_rows, y_rows = [], []
            for d in d_list:
                donors = [c2 for c2 in self.ref_by_drug[d].keys() if c2 != c]
                if not donors:
                    continue
                scores = np.array([self.cell_donor_weights[c].get(c2, 0.0) for c2 in donors], dtype=np.float32)
                w = np.exp((scores - scores.max()) / self.donor_temp)
                w = w / np.maximum(w.sum(), 1e-8)
                x_d = sum(float(wi) * self.ref_by_drug[d][c2] for wi, c2 in zip(w, donors))
                x_rows.append(x_d)
                y_rows.append(self.ref_by_cell[c][d])

            if len(x_rows) >= 6:
                xm = np.vstack(x_rows).astype(np.float32)
                ym = np.vstack(y_rows).astype(np.float32)
                x_bar = xm.mean(axis=0, keepdims=True)
                y_bar = ym.mean(axis=0, keepdims=True)
                xc = xm - x_bar
                yc = ym - y_bar
                # Diagonal per-gene ridge (mu=0.1)
                d_diag = np.sum(xc * yc, axis=0) / (np.sum(xc * xc, axis=0) + self.mu_diag)
                d_diag = np.clip(d_diag, -3.0, 3.0).astype(np.float32)
                resid = yc - xc * d_diag[None, :]
                # Dual ridge for fast closed-form full W* when n_samples << n_genes
                # W* = X^T (X X^T + lam I)^{-1} R
                k_mat = xc @ xc.T + self.lam_transport * np.eye(len(x_rows), dtype=np.float32)
                dual_alpha = np.linalg.solve(k_mat, resid).astype(np.float32)
                w_full = (xc.T @ dual_alpha).astype(np.float32)
                self.cell_transport_ops[c] = (x_bar[0], y_bar[0], d_diag, w_full)

        return self

    def predict_with_diagnostics(
        self,
        drugs: np.ndarray,
        cells: np.ndarray,
        drug_feats: np.ndarray,
        ctrl_expr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict delta expressions AND return Zo-1 Section 4.2.6 prediction-time reliability features.

        Feature columns returned (9 dims):
          0: n_donors (log1p of training contexts measuring query drug)
          1: donor_agreement (mean pairwise cosine across donor contexts; 0 if <2 donors)
          2: log_kernel_mass (log1p of top-m chemical similarity mass)
          3: max_chem_sim (nearest neighbor chemical similarity in reference library)
          4: analogue_norm (L2 norm of pooled analogue vector x)
          5: pred_norm (L2 norm of predicted response ||mu_hat||)
          6: pred_specificity (L2 distance from training/context mean ||mu_hat - b||)
          7: ctrl_shift_l2 (L2 distance of target control profile from training mean control)
          8: ctrl_shift_cos (cosine distance of target control profile from training mean control)
        """
        n = len(drugs)
        preds = np.zeros((n, self.n_genes), dtype=np.float32)
        feats = np.zeros((n, 9), dtype=np.float32)

        norms = np.maximum(np.linalg.norm(drug_feats, axis=1, keepdims=True), 1e-8)
        df_norm = (drug_feats / norms).astype(np.float32)
        train_ctrl_norm = max(float(np.linalg.norm(self.train_ctrl_mean)), 1e-8)

        for i in range(n):
            d = str(drugs[i])
            c = str(cells[i])
            q_vec = df_norm[i]
            phi_c = np.maximum(ctrl_expr[i], 0.0)

            ctrl_l2 = float(np.linalg.norm(phi_c - self.train_ctrl_mean))
            phi_norm = max(float(np.linalg.norm(phi_c)), 1e-8)
            ctrl_cos = max(0.0, 1.0 - float(np.dot(phi_c, self.train_ctrl_mean)) / (phi_norm * train_ctrl_norm))

            # Eq. (11) multiplicative control-profile ratio for unseen contexts
            r_eq11 = ((phi_c + self.eq11_eps) / (self.train_ctrl_mean + self.eq11_eps)) ** self.eq11_gamma
            r_eq11 = np.clip(r_eq11, 0.2, 3.0).astype(np.float32)

            seen_c = c in self.ref_by_cell
            donors_for_d = [c2 for c2 in self.ref_by_drug.get(d, {}).keys() if c2 != c]
            exact_in_c = seen_c and (d in self.ref_by_cell[c])

            # Donor agreement
            donor_agree = 0.0
            if len(donors_for_d) >= 2:
                dvecs = [self.ref_by_drug[d][c2] for c2 in donors_for_d]
                cos_vals = []
                for a_i in range(len(dvecs)):
                    for b_i in range(a_i + 1, len(dvecs)):
                        na = np.linalg.norm(dvecs[a_i])
                        nb = np.linalg.norm(dvecs[b_i])
                        if na > 1e-8 and nb > 1e-8:
                            cos_vals.append(float(np.dot(dvecs[a_i], dvecs[b_i]) / (na * nb)))
                if cos_vals:
                    donor_agree = float(np.mean(cos_vals))

            # Chemical similarity kernel mass (always computed for reliability diagnostics)
            sims_all = self.all_drug_vecs @ q_vec
            m_all = min(self.top_m, len(self.all_drugs))
            top_all = np.argpartition(sims_all, -m_all)[-m_all:]
            s_all = sims_all[top_all]
            max_sim = float(np.max(s_all))
            log_kmass = float(np.log1p(np.sum(np.maximum(s_all, 0.0))))

            if exact_in_c:
                # Seen (c, d) pair (e.g., validation / donor-level replicate)
                x_analog = self.ref_by_cell[c][d]
                y_hat = x_analog.copy()
                n_don = len(donors_for_d) + 1
            elif len(donors_for_d) > 0 and seen_c:
                # Case A1: Chemical transport to seen context c (Section 4.4, Eq. 7-9)
                scores = np.array([self.cell_donor_weights[c].get(c2, 0.0) for c2 in donors_for_d], dtype=np.float32)
                w = np.exp((scores - scores.max()) / self.donor_temp)
                w = w / np.maximum(w.sum(), 1e-8)
                x_analog = sum(float(wi) * self.ref_by_drug[d][c2] for wi, c2 in zip(w, donors_for_d))
                if c in self.cell_transport_ops:
                    x_bar, y_bar, d_diag, w_full = self.cell_transport_ops[c]
                    xc = x_analog - x_bar
                    y_hat = y_bar + xc * d_diag + xc @ w_full
                else:
                    y_hat = x_analog
                n_don = len(donors_for_d)
            elif len(donors_for_d) > 0 and (not seen_c):
                # Case A2: Zero-shot context (`unseen_cell_context`), Zo-1 Eq. (11)
                x_analog = np.mean([self.ref_by_drug[d][c2] for c2 in donors_for_d], axis=0).astype(np.float32)
                y_hat = (r_eq11 * x_analog).astype(np.float32)
                n_don = len(donors_for_d)
            elif seen_c:
                # Case B: Unseen drug in seen context (`drug_scaffold_split`, Axis P + rank-128 SVD ridge)
                c_vecs = self.cell_drug_vecs[c]
                c_deltas = self.cell_drug_deltas[c]
                sims_c = c_vecs @ q_vec
                m_c = min(self.top_m, len(c_vecs))
                top_c = np.argpartition(sims_c, -m_c)[-m_c:]
                s_c = sims_c[top_c]
                max_sim = float(np.max(s_c))
                log_kmass = float(np.log1p(np.sum(np.maximum(s_c, 0.0))))
                w = np.exp((s_c - s_c.max()) / self.kernel_temp)
                w = w / np.maximum(w.sum(), 1e-8)
                x_analog = (w @ c_deltas[top_c]).astype(np.float32)
                if c in self.cell_unseen_ops:
                    x_mu, y_mu, v_basis, w_z = self.cell_unseen_ops[c]
                    xz = (x_analog - x_mu) @ v_basis.T
                    y_hat = (y_mu + (xz @ w_z) @ v_basis).astype(np.float32)
                else:
                    y_hat = x_analog
                n_don = 0
            else:
                # Case C: Joint unseen (`double_ood`): Axis P cross-context retrieval + Eq. (11) transport
                w = np.exp((s_all - s_all.max()) / self.kernel_temp)
                w = w / np.maximum(w.sum(), 1e-8)
                x_analog = (w @ self.all_drug_means[top_all]).astype(np.float32)
                y_hat = (r_eq11 * x_analog).astype(np.float32)
                n_don = 0

            ctx_ref = self.cell_mean.get(c, self.global_mean)
            preds[i] = y_hat
            feats[i] = np.array(
                [
                    np.log1p(float(n_don)),
                    donor_agree,
                    log_kmass,
                    max_sim,
                    float(np.linalg.norm(x_analog)),
                    float(np.linalg.norm(y_hat)),
                    float(np.linalg.norm(y_hat - ctx_ref)),
                    ctrl_l2,
                    ctrl_cos,
                ],
                dtype=np.float32,
            )

        return preds, feats


def fit_crossfit_zo1_reliability_head(
    drug_keys_tr: np.ndarray,
    drug_groups_tr: np.ndarray,
    cells_tr: np.ndarray,
    drug_feats_tr: np.ndarray,
    ctrl_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = 42,
) -> tuple[Ridge, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """5-fold cross-fit Zo-1 Reliability Head (Section 4.2.6) strictly on training data.

    Combines drug-grouped 5-fold CV (grouped by sm_name so doses never leak across folds)
    and leave-one-cell-out CV (simulating unseen-context queries) so the head handles
    both seen-drug and donor-free queries (Zo-1 Section 5.7 caveat fix).
    """
    n_tr = len(y_tr)
    oof_feats_list: list[np.ndarray] = []
    oof_log_rmse_list: list[np.ndarray] = []
    oof_analog_vecs_list: list[np.ndarray] = []

    # Pass 1: 5-fold drug-grouped cross-fit (unseen-drug regime)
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
            oof_feats_list.append(f_va)
            oof_log_rmse_list.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_analog_vecs_list.append(drug_feats_tr[va_i])

    # Pass 2: Leave-one-cell-out cross-fit (zero-shot context regime) when >=2 training cell types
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
            oof_feats_list.append(f_va)
            oof_log_rmse_list.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_analog_vecs_list.append(drug_feats_tr[va_i])

    # Fallback if neither split produced data
    if not oof_feats_list:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_i, va_i in kf.split(np.arange(n_tr)):
            op = Zo1ChemicalOperator().fit(
                drug_keys_tr[tr_i], cells_tr[tr_i], drug_feats_tr[tr_i], ctrl_tr[tr_i], y_tr[tr_i]
            )
            p_va, f_va = op.predict_with_diagnostics(
                drug_keys_tr[va_i], cells_tr[va_i], drug_feats_tr[va_i], ctrl_tr[va_i]
            )
            rmse_va = np.sqrt(np.mean((y_tr[va_i] - p_va) ** 2, axis=1))
            oof_feats_list.append(f_va)
            oof_log_rmse_list.append(np.log(np.maximum(rmse_va, 1e-5)))
            oof_analog_vecs_list.append(drug_feats_tr[va_i])

    x_oof = np.vstack(oof_feats_list).astype(np.float32)
    y_oof = np.concatenate(oof_log_rmse_list).astype(np.float32)
    ref_df = np.vstack(oof_analog_vecs_list).astype(np.float32)
    ref_df_n = ref_df / np.maximum(np.linalg.norm(ref_df, axis=1, keepdims=True), 1e-8)

    # Feature #10 (Zo-1 Section 4.2.6): realized OOF accuracy of nearest fitted perturbations in analogue space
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

    head = Ridge(alpha=10.0, random_state=seed)
    head.fit(x_std, y_oof)
    return head, f_mean, f_std, ref_df_n, y_oof


def score_zo1_reliability_head(
    head: Ridge,
    f_mean: np.ndarray,
    f_std: np.ndarray,
    ref_df_n: np.ndarray,
    ref_oof_log_rmse: np.ndarray,
    feats_9: np.ndarray,
    drug_feats: np.ndarray,
) -> np.ndarray:
    """Predict condition-level log-RMSE score using the cross-fit Zo-1 Reliability Head."""
    q_n = drug_feats / np.maximum(np.linalg.norm(drug_feats, axis=1, keepdims=True), 1e-8)
    sims = q_n @ ref_df_n.T
    k_nn = min(8, len(ref_oof_log_rmse))
    nn_err = np.zeros(len(drug_feats), dtype=np.float32)
    for i in range(len(drug_feats)):
        idx = np.argpartition(sims[i], -k_nn)[-k_nn:]
        nn_err[i] = float(np.mean(ref_oof_log_rmse[idx]))
    x_full = np.hstack([feats_9, nn_err[:, None]]).astype(np.float32)
    x_std = np.clip((x_full - f_mean) / f_std, -6.0, 6.0)
    return head.predict(x_std).astype(np.float32)


def calibrate_scalar_score_to_gene_std(
    val_true: np.ndarray,
    val_pred: np.ndarray,
    val_score: np.ndarray,
    gene_rel_profile: np.ndarray,
    allow_negative_slope: bool = False,
) -> tuple[float, float]:
    """Validation-only calibration mapping a scalar risk score s_i to per-gene std:
       std_{i,g} = gene_rel_profile_g * exp(a0 + a1 * s_i)
    Optimizes Gaussian NLL + 90%/50% coverage strictly on validation set (zero test leakage).
    """
    sq_err = (val_true - val_pred) ** 2
    abs_err = np.abs(val_true - val_pred)
    base_var_g = np.maximum(gene_rel_profile**2, 1e-8)[None, :]
    cond_rmse = np.sqrt(np.mean(sq_err, axis=1))
    target_log_rmse = np.log(np.maximum(cond_rmse, 1e-5))

    def obj(params: np.ndarray) -> float:
        a0, a1 = float(params[0]), float(params[1])
        log_s = np.clip(a0 + a1 * val_score, -4.5, 1.5)
        var_mat = base_var_g * np.exp(2.0 * log_s[:, None])
        std_mat = np.sqrt(var_mat)
        nll = 0.5 * np.mean(np.log(var_mat) + sq_err / var_mat)
        rank_mse = 1.5 * np.mean((log_s - target_log_rmse) ** 2)
        cov90 = np.mean(abs_err <= 1.6448536 * std_mat)
        cov50 = np.mean(abs_err <= 0.6744898 * std_mat)
        cov_pen = 5.0 * ((cov90 - 0.90) ** 2) + 2.0 * ((cov50 - 0.50) ** 2)
        reg = 0.02 * (a1**2)
        return float(nll + rank_mse + cov_pen + reg)

    a1_lo = -1.5 if allow_negative_slope else 0.05
    x0 = np.array([float(np.median(target_log_rmse)), 0.25], dtype=np.float64)
    res = minimize(obj, x0=x0, bounds=[(-4.0, 1.0), (a1_lo, 2.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def calibrate_heuristic_slope_val_only(
    val_true: np.ndarray,
    val_pred_surr: np.ndarray,
    val_score_z: np.ndarray,
    allow_negative_slope: bool = False,
) -> float:
    """Fit slope a1 strictly on validation log-RMSE (zero test leakage) for a heuristic score."""
    cond_rmse = np.sqrt(np.mean((val_true - val_pred_surr) ** 2, axis=1))
    y_log = np.log(np.maximum(cond_rmse, 1e-5))
    if np.std(val_score_z) < 1e-6:
        return 0.15
    slope = float(np.cov(val_score_z, y_log)[0, 1] / (np.var(val_score_z) + 1e-4))
    if allow_negative_slope:
        # Ensure strictly non-zero slope so ranking isn't collapsed to ties
        if abs(slope) < 0.05:
            slope = 0.05 if slope >= 0 else -0.05
        return float(np.clip(slope, -1.0, 1.0))
    return float(np.clip(slope, 0.05, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CPU-only Zo-1 & Simple Heuristic Uncertainty Controls.")
    parser.add_argument("--dataset", choices=["op3", "sciplex3"], required=True)
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    t_start = time.time()
    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    proc = base / "data" / "processed" / args.dataset
    out_dir = base / "results" / f"week3_zo1_{args.dataset}"
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    de_preds_dir = base / "results" / f"week3_{args.dataset}" / "preds"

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

    all_models = [
        "zo1_retrieval_relhead",
        "zo1_relhead_on_deepens",
        "heuristic_pred_norm",
        "heuristic_knn_cell",
        "heuristic_knn_drug",
        "heuristic_knn_joint",
    ]
    summary: dict[str, Any] = {sp: {m: [] for m in all_models} for sp in args.splits}
    cal_log: dict[str, Any] = {}

    for split_name in args.splits:
        cal_log[split_name] = {}
        for seed in args.seeds:
            t0 = time.time()
            split_path = proc / "splits" / f"{args.dataset}_{split_name}_seed{seed}.json"
            split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
            tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
            if va_m.sum() == 0:
                va_m = tr_m

            # Standardized control PCA (fitted strictly on tr_m)
            pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=seed)
            ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
            cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
            cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
            ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

            # 1) Fit faithful Zo-1 Closed-Form Chemical Operator on tr_m (keyed by drug-dose per Section 4.4)
            zo1_op = Zo1ChemicalOperator().fit(
                drug_dose_keys[tr_m], cells_all[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m]
            )
            pred_va_zo1, feats_va_zo1 = zo1_op.predict_with_diagnostics(
                drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m]
            )
            pred_te_zo1, feats_te_zo1 = zo1_op.predict_with_diagnostics(
                drug_dose_keys[te_m], cells_all[te_m], drug_all[te_m], ctrl_expr[te_m]
            )

            # 2) Fit 5-fold cross-fit Zo-1 Reliability Head strictly on tr_m (grouped by sm_name)
            rel_head, f_mean, f_std, ref_df_n, ref_oof_log_rmse = fit_crossfit_zo1_reliability_head(
                drug_dose_keys[tr_m],
                drugs_all[tr_m],
                cells_all[tr_m],
                drug_all[tr_m],
                ctrl_expr[tr_m],
                y_delta[tr_m],
                seed=seed,
            )
            score_va_zo1 = score_zo1_reliability_head(
                rel_head, f_mean, f_std, ref_df_n, ref_oof_log_rmse, feats_va_zo1, drug_all[va_m]
            )
            score_te_zo1 = score_zo1_reliability_head(
                rel_head, f_mean, f_std, ref_df_n, ref_oof_log_rmse, feats_te_zo1, drug_all[te_m]
            )

            # Validation per-gene residual shape (unit RMS across genes)
            va_gene_rms = np.sqrt(np.mean((y_delta[va_m] - pred_va_zo1) ** 2, axis=0) + 1e-8)
            va_gene_rel = (va_gene_rms / max(float(np.sqrt(np.mean(va_gene_rms**2))), 1e-6)).astype(np.float32)

            a0_zo1, a1_zo1 = calibrate_scalar_score_to_gene_std(
                y_delta[va_m], pred_va_zo1, score_va_zo1, va_gene_rel, allow_negative_slope=False
            )
            std_te_zo1 = (va_gene_rel[None, :] * np.exp(np.clip(a0_zo1 + a1_zo1 * score_te_zo1, -4.5, 1.5))[:, None]).astype(
                np.float32
            )

            npz_zo1 = preds_dir / f"{args.dataset}_{split_name}_seed{seed}_zo1_retrieval_relhead.npz"
            np.savez_compressed(npz_zo1, y_true=y_delta[te_m], y_pred_mean=pred_te_zo1, y_pred_std=std_te_zo1)
            m_zo1 = evaluate_npz(npz_zo1)
            summary[split_name]["zo1_retrieval_relhead"].append(m_zo1)

            # 3) Simple kNN shift distances strictly relative to tr_m (zero leakage)
            cell_tr = np.hstack([ctrl_z[tr_m], cell_sem[tr_m]])
            cell_va = np.hstack([ctrl_z[va_m], cell_sem[va_m]])
            cell_te = np.hstack([ctrl_z[te_m], cell_sem[te_m]])

            d_cell_tr = compute_knn_shift_distances(cell_tr, cell_tr, k=8, metric="euclidean", exclude_self=True)
            d_cell_va = compute_knn_shift_distances(cell_tr, cell_va, k=8, metric="euclidean")
            d_cell_te = compute_knn_shift_distances(cell_tr, cell_te, k=8, metric="euclidean")
            dc_med = float(np.median(d_cell_tr))
            dc_iqr = max(float(np.percentile(d_cell_tr, 75) - np.percentile(d_cell_tr, 25)), 1e-3)
            d_cell_va_z = np.clip((d_cell_va - dc_med) / dc_iqr, -2.0, 8.0)
            d_cell_te_z = np.clip((d_cell_te - dc_med) / dc_iqr, -2.0, 8.0)

            d_drug_tr = compute_knn_shift_distances(drug_all[tr_m], drug_all[tr_m], k=8, metric="cosine", exclude_self=True)
            d_drug_va = compute_knn_shift_distances(drug_all[tr_m], drug_all[va_m], k=8, metric="cosine")
            d_drug_te = compute_knn_shift_distances(drug_all[tr_m], drug_all[te_m], k=8, metric="cosine")
            dd_med = float(np.median(d_drug_tr))
            dd_iqr = max(float(np.percentile(d_drug_tr, 75) - np.percentile(d_drug_tr, 25)), 1e-3)
            d_drug_va_z = np.clip((d_drug_va - dd_med) / dd_iqr, -2.0, 8.0)
            d_drug_te_z = np.clip((d_drug_te - dd_med) / dd_iqr, -2.0, 8.0)

            d_joint_va_z = 0.5 * (d_cell_va_z + d_drug_va_z)
            d_joint_te_z = 0.5 * (d_cell_te_z + d_drug_te_z)

            # 4) Attach Zo-1 Reliability Head & 4 Simple Heuristic Controls onto saved calibrated Deep Ensemble
            de_npz_path = de_preds_dir / f"{args.dataset}_{split_name}_seed{seed}_deep_ensemble.npz"
            de_arr = np.load(de_npz_path)
            de_yt = np.asarray(de_arr["y_true"], dtype=np.float32)
            de_yp = np.asarray(de_arr["y_pred_mean"], dtype=np.float32)
            de_std = np.maximum(np.asarray(de_arr["y_pred_std"], dtype=np.float32), 1e-6)
            assert de_yt.shape == y_delta[te_m].shape, f"Shape mismatch vs deep_ensemble: {de_yt.shape} vs {y_delta[te_m].shape}"

            # Preserve Deep Ensemble per-gene heteroscedasticity with unit condition RMS
            # so cond_unc = sqrt(mean(std^2, axis=1)) is 100% strictly monotone in the control score!
            de_cond_rms = np.sqrt(np.mean(de_std**2, axis=1, keepdims=True))
            de_unit_gene = de_std / np.maximum(de_cond_rms, 1e-6)
            # Median baseline scale from Deep Ensemble's already-validation-calibrated predictive std (zero y_true used!)
            de_base_scale = float(np.median(de_cond_rms))

            # Predicted response norm heuristic ||Delta_pred||_2 (standardized strictly via validation surrogate norm)
            va_pnorm = np.linalg.norm(pred_va_zo1, axis=1).astype(np.float32)
            te_pnorm = np.linalg.norm(de_yp, axis=1).astype(np.float32)
            pn_med = float(np.median(va_pnorm))
            pn_iqr = max(float(np.percentile(va_pnorm, 75) - np.percentile(va_pnorm, 25)), 1e-3)
            pnorm_va_z = np.clip((va_pnorm - pn_med) / pn_iqr, -2.0, 8.0)
            pnorm_te_z = np.clip((te_pnorm - pn_med) / pn_iqr, -2.0, 8.0)

            # Replace Zo-1's pred_norm & pred_specificity in features with Deep Ensemble's pred_norm & specificity
            feats_te_de = feats_te_zo1.copy()
            feats_te_de[:, 5] = te_pnorm
            de_ctx_ref = np.vstack([zo1_op.cell_mean.get(str(c), zo1_op.global_mean) for c in cells_all[te_m]])
            feats_te_de[:, 6] = np.linalg.norm(de_yp - de_ctx_ref, axis=1).astype(np.float32)
            score_te_rel_de = score_zo1_reliability_head(
                rel_head, f_mean, f_std, ref_df_n, ref_oof_log_rmse, feats_te_de, drug_all[te_m]
            )
            # Standardize Zo-1 score strictly using validation stats
            zs_med = float(np.median(score_va_zo1))
            zs_iqr = max(float(np.percentile(score_va_zo1, 75) - np.percentile(score_va_zo1, 25)), 1e-3)
            zo1_va_z = np.clip((score_va_zo1 - zs_med) / zs_iqr, -3.0, 6.0)
            zo1_te_z = np.clip((score_te_rel_de - zs_med) / zs_iqr, -3.0, 6.0)

            controls = [
                ("zo1_relhead_on_deepens", zo1_va_z, zo1_te_z, False),
                ("heuristic_pred_norm", pnorm_va_z, pnorm_te_z, True),
                ("heuristic_knn_cell", d_cell_va_z, d_cell_te_z, False),
                ("heuristic_knn_drug", d_drug_va_z, d_drug_te_z, False),
                ("heuristic_knn_joint", d_joint_va_z, d_joint_te_z, False),
            ]

            seed_cal: dict[str, Any] = {
                "zo1_retrieval_relhead": {"a0": round(a0_zo1, 4), "a1": round(a1_zo1, 4)},
            }

            for cname, s_va_z, s_te_z, allow_neg in controls:
                slope = calibrate_heuristic_slope_val_only(
                    y_delta[va_m], pred_va_zo1, s_va_z, allow_negative_slope=allow_neg
                )
                # Center multiplicative factor around validation median (=0) so baseline scale matches de_base_scale
                mult = np.exp(np.clip(slope * s_te_z, -1.5, 2.0)).astype(np.float32)
                std_ctrl = (de_unit_gene * (de_base_scale * mult)[:, None]).astype(np.float32)
                npz_c = preds_dir / f"{args.dataset}_{split_name}_seed{seed}_{cname}.npz"
                np.savez_compressed(npz_c, y_true=de_yt, y_pred_mean=de_yp, y_pred_std=std_ctrl)
                mc = evaluate_npz(npz_c)
                summary[split_name][cname].append(mc)
                seed_cal[cname] = {"base_scale": round(de_base_scale, 5), "slope_val_only": round(slope, 4)}

            cal_log[split_name][str(seed)] = seed_cal
            pm = m_zo1["prediction_metrics"]
            um = m_zo1["uncertainty_metrics"]
            print(
                f"[{args.dataset} | {split_name} | seed={seed}] "
                f"Zo1 MRRMSE={pm['mrrmse']:.4f} Top20r={pm['delta_pearson_top20_deg']:.4f} "
                f"Rho={um['error_uncertainty_spearman']:.3f} AURC={um['selective_prediction_aurc']:.4f} "
                f"PICP90={um['picp_90']:.3f} IS90={um['winkler_interval_score_90']:.4f} | "
                f"Controls Rho: zo1_on_DE={summary[split_name]['zo1_relhead_on_deepens'][-1]['uncertainty_metrics']['error_uncertainty_spearman']:.3f}, "
                f"pnorm={summary[split_name]['heuristic_pred_norm'][-1]['uncertainty_metrics']['error_uncertainty_spearman']:.3f}, "
                f"kCell={summary[split_name]['heuristic_knn_cell'][-1]['uncertainty_metrics']['error_uncertainty_spearman']:.3f}, "
                f"kDrug={summary[split_name]['heuristic_knn_drug'][-1]['uncertainty_metrics']['error_uncertainty_spearman']:.3f}, "
                f"kJoint={summary[split_name]['heuristic_knn_joint'][-1]['uncertainty_metrics']['error_uncertainty_spearman']:.3f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    agg: dict[str, Any] = {}
    for sp, mdict in summary.items():
        agg[sp] = {}
        for mname, runs in mdict.items():
            vals: dict[str, list[float]] = {}
            for r in runs:
                for sec in ("prediction_metrics", "uncertainty_metrics"):
                    if r.get(sec):
                        for k, v in r[sec].items():
                            if isinstance(v, (int, float)):
                                vals.setdefault(k, []).append(float(v))
            agg[sp][mname] = {
                k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
                for k, v in vals.items()
            }

    (out_dir / f"{args.dataset}_zo1_heuristics_table.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (out_dir / f"{args.dataset}_zo1_heuristics_cal_params.json").write_text(
        json.dumps(cal_log, indent=2), encoding="utf-8"
    )
    print(f"ZO1_AND_HEURISTICS_DONE ({args.dataset}) in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
