#!/usr/bin/env python3
"""Computational Negative Control & Specificity Audit for LN Candidate Prioritization (CPU-only).

Tests whether the five ShiftGuard Tier 1/2 dual-lineage LN candidates
(TPCA-1, PRT-062607, Tacalcitol, IKK Inhibitor VII, Dasatinib) reflect genuine
LN disease-signature specificity rather than generic inflammation/high-amplitude bias:

  NC-1 (expr_matched_random, B=1,000):
      Random gene sets matched to the real dual-cohort LN signature in gene count
      and OP3 unperturbed baseline expression deciles (same weight magnitude
      distribution, random Rademacher signs, unit L2 norm).
  NC-2a (gene_label_perm_universe, B=1,000):
      Exact signed weight vector of the real dual-cohort LN signature with gene
      identities randomly permuted across all 2,416 OP3 genes.
  NC-2b (gene_label_perm_panel, B=1,000):
      Exact signed weight vector permuted strictly within the measured LN
      immune-panel gene support (holding the immune gene set fixed while
      destroying gene-to-weight correspondence).
  NC-3 (anca_nephritis_comparator):
      Non-LN autoimmune kidney disease comparator (GSE294965 ANCA vs. Control
      myeloid spatial signature from ln_spatial_shifts_op3_2416.npz).

Outputs a lightweight audit JSON:
  $SHIFTGUARD_DATA_ROOT/results/route_a_upgrade/a5_ln_negative_control.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
SCRIPT_DIR = Path(__file__).resolve().parent
MVP_DIR = SCRIPT_DIR.parent / "mvp"
for p in (SCRIPT_DIR, MVP_DIR, BASE / "scripts" / "mvp", BASE / "scripts" / "ln_case_study"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common_features import get_split_masks  # noqa: E402
from run_ln_case_study import (  # noqa: E402
    extract_gse200306_signatures,
    extract_gse294965_spatial_pseudobulk,
    find_model_npz,
)

PROC_OP3 = BASE / "data" / "processed" / "op3"
STAGE3_DIR = BASE / "results" / "stage3_ln_case_study"
OUT_DIR = BASE / "results" / "route_a_upgrade"
CANDIDATES = ["TPCA-1", "IKK Inhibitor VII", "Tacalcitol", "PRT-062607", "Dasatinib"]
Z90 = 1.6448536269514722


def load_op3_baseline_expr(op3_meta: pd.DataFrame, cell_name: str) -> np.ndarray:
    """Compute unperturbed DMSO baseline mean expression per gene in held-out OP3 cell type."""
    ctrl_path = PROC_OP3 / "op3_ctrl_expr.npy"
    if ctrl_path.exists():
        ctrl = np.load(ctrl_path)
        mask = (op3_meta["cell_type_orig"] == cell_name).to_numpy()
        if len(ctrl) == len(op3_meta):
            return np.asarray(ctrl[mask].mean(axis=0), dtype=np.float64)
    for cand_fn in ["op3_x_ctrl.npy", "op3_ctrl_mean.npy", "op3_y_true.npy"]:
        p = PROC_OP3 / cand_fn
        if p.exists():
            arr = np.load(p)
            mask = (op3_meta["cell_type_orig"] == cell_name).to_numpy()
            if arr.ndim == 2 and len(arr) == len(op3_meta):
                return np.asarray(np.abs(arr[mask]).mean(axis=0), dtype=np.float64)
    return np.zeros(0, dtype=np.float64)


def score_lcb90_matrix(
    pred_mu: np.ndarray,
    pred_std: np.ndarray,
    w_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized scoring across B weight vectors: pred_mu (D, G), w_mat (B, G) -> (B, D)."""
    s_pred = -(w_mat @ pred_mu.T)
    sigma_comp = np.sqrt((w_mat ** 2) @ (pred_std ** 2).T)
    lcb90 = s_pred - Z90 * sigma_comp
    return s_pred, lcb90


def ranks_desc_2d(scores: np.ndarray) -> np.ndarray:
    """1-indexed descending ranks along axis=1 for array of shape (B, D_acc)."""
    order = np.argsort(-scores, axis=1, kind="mergesort")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)[None, :]
    return ranks


def sample_expr_matched_weights(
    w_real: np.ndarray,
    expr_vec: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    n_bins: int = 10,
) -> np.ndarray:
    """Draw B expression-decile-matched random gene sets with matched weight magnitudes and random signs."""
    n_genes = len(w_real)
    nz = np.where(np.abs(w_real) > 0)[0]
    mags = np.abs(w_real[nz])

    edges = np.quantile(expr_vec, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    gene_bins = np.clip(np.digitize(expr_vec, edges[1:-1]), 0, n_bins - 1)
    bin_pools = [np.where(gene_bins == b)[0] for b in range(n_bins)]
    sig_bins = gene_bins[nz]

    bin_mags: list[tuple[int, np.ndarray]] = []
    for b in range(n_bins):
        loc = np.where(sig_bins == b)[0]
        if len(loc) > 0:
            bin_mags.append((b, mags[loc]))

    w_out = np.zeros((n_draws, n_genes), dtype=np.float64)
    for i in range(n_draws):
        for b, bm in bin_mags:
            pool = bin_pools[b]
            k = len(bm)
            chosen = rng.choice(pool, size=k, replace=(k > len(pool)))
            signs = rng.choice([-1.0, 1.0], size=k)
            w_out[i, chosen] = rng.permutation(bm) * signs
        nrm = float(np.linalg.norm(w_out[i]))
        if nrm > 1e-12:
            w_out[i] /= nrm
    return w_out


def sample_permuted_weights(
    w_real: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    panel_only: bool = False,
) -> np.ndarray:
    """Permute gene labels of w_real across all OP3 genes or strictly within its active gene support."""
    n_genes = len(w_real)
    w_out = np.zeros((n_draws, n_genes), dtype=np.float64)
    if not panel_only:
        for i in range(n_draws):
            w_out[i] = rng.permutation(w_real)
    else:
        nz = np.where(np.abs(w_real) > 0)[0]
        vals = w_real[nz]
        for i in range(n_draws):
            w_out[i, nz] = rng.permutation(vals)
    return w_out


def summarize_null_control(
    real_s: np.ndarray,
    real_lcb: np.ndarray,
    null_s: np.ndarray,
    null_lcb: np.ndarray,
    acc_drugs: list[str],
) -> dict[str, Any]:
    """Summarize candidate-level and joint 5-candidate enrichment against a (B, D_acc) null."""
    real_ranks = ranks_desc_2d(real_lcb[None, :])[0]
    null_ranks = ranks_desc_2d(null_lcb)
    d2i = {d: i for i, d in enumerate(acc_drugs)}
    cand_idx = [d2i[c] for c in CANDIDATES if c in d2i]

    cand_summary: dict[str, Any] = {}
    for c in CANDIDATES:
        if c not in d2i:
            continue
        idx = d2i[c]
        r_obs = int(real_ranks[idx])
        r_null = null_ranks[:, idx]
        s_obs = float(real_s[idx])
        s_null = null_s[:, idx]
        l_obs = float(real_lcb[idx])
        l_null = null_lcb[:, idx]
        n_b = len(r_null)
        cand_summary[c] = {
            "real_rank": r_obs,
            "null_rank_median": float(np.median(r_null)),
            "null_rank_iqr": [float(np.percentile(r_null, 25)), float(np.percentile(r_null, 75))],
            "null_top5_pct": round(100.0 * float(np.mean(r_null <= 5)), 2),
            "null_top10_pct": round(100.0 * float(np.mean(r_null <= 10)), 2),
            "emp_p_rank": round(float((1 + np.sum(r_null <= r_obs)) / (n_b + 1)), 5),
            "real_score": round(s_obs, 5),
            "null_score_mean": round(float(np.mean(s_null)), 5),
            "null_score_p95": round(float(np.percentile(s_null, 95)), 5),
            "emp_p_score": round(float((1 + np.sum(s_null >= s_obs)) / (n_b + 1)), 5),
            "real_lcb90": round(l_obs, 5),
            "null_lcb90_p95": round(float(np.percentile(l_null, 95)), 5),
            "emp_p_lcb90": round(float((1 + np.sum(l_null >= l_obs)) / (n_b + 1)), 5),
        }

    # Joint 5-candidate enrichment metrics
    obs_top10_cnt = int(np.sum(real_ranks[cand_idx] <= 10))
    obs_mean_rank = float(np.mean(real_ranks[cand_idx]))
    null_top10_cnt = np.sum(null_ranks[:, cand_idx] <= 10, axis=1)
    null_mean_rank = np.mean(null_ranks[:, cand_idx], axis=1)
    n_b = null_ranks.shape[0]
    joint = {
        "n_candidates": len(cand_idx),
        "real_top10_count": obs_top10_cnt,
        "null_top10_count_mean": round(float(np.mean(null_top10_cnt)), 3),
        "null_top10_count_p95": float(np.percentile(null_top10_cnt, 95)),
        "emp_p_joint_top10": round(float((1 + np.sum(null_top10_cnt >= obs_top10_cnt)) / (n_b + 1)), 5),
        "real_mean_rank": round(obs_mean_rank, 2),
        "null_mean_rank_median": round(float(np.median(null_mean_rank)), 2),
        "null_mean_rank_p05": round(float(np.percentile(null_mean_rank, 5)), 2),
        "emp_p_joint_mean_rank": round(float((1 + np.sum(null_mean_rank <= obs_mean_rank)) / (n_b + 1)), 5),
    }
    return {"candidates": cand_summary, "joint_5cand": joint}


def main(n_draws: int = 1000, seed_rng: int = 2026) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_rng)

    op3_genes = pd.read_csv(PROC_OP3 / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_meta = pd.read_csv(PROC_OP3 / "op3_donor_meta.csv")
    cell_col, donor_col = "cell_type_orig", "donor_id"
    seeds = [42, 123, 2026]

    print("=== [1/4] Loading Real Dual-Cohort LN Signatures ===", flush=True)
    gse200306 = extract_gse200306_signatures(op3_genes)
    gse294965 = extract_gse294965_spatial_pseudobulk(op3_genes)

    w_cl_act = gse200306["unit_vectors"]["Clinical_Glom_Active_LN"]
    w_cl_rem = gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"]
    w_sp_mye = gse294965["de_results"]["Spatial_Myeloid_SLE_vs_Ctrl"]["unit_diff_op3"]
    w_sp_b = gse294965["de_results"]["Spatial_B_Plasma_SLE_vs_Ctrl"]["unit_diff_op3"]
    w_anca_mye = gse294965["de_results"]["Spatial_Myeloid_ANCA_vs_Ctrl"]["unit_diff_op3"]

    w_comp_map = {
        "Myeloid": (w_sp_mye + w_cl_act + w_cl_rem),
        "B_cells": (w_sp_b + w_cl_act + w_cl_rem),
    }
    for k in list(w_comp_map):
        w_comp_map[k] = w_comp_map[k] / max(float(np.linalg.norm(w_comp_map[k])), 1e-12)

    print("=== [2/4] Loading Frozen ShiftGuard OP3 unseen_cell Predictions ===", flush=True)
    uc_meta_list, uc_yp, uc_ys, uc_yt = [], [], [], []
    for sd in seeds:
        split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_unseen_cell_context_seed{sd}.json").read_text())
        _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
        tm = op3_meta.loc[te_m].reset_index(drop=True).copy()
        tm["seed"] = sd
        uc_meta_list.append(tm)
        arr = np.load(find_model_npz("unseen_cell_context", sd, "routeA_final_full"))
        uc_yp.append(np.asarray(arr["y_pred_mean"], dtype=np.float64))
        uc_ys.append(np.asarray(arr["y_pred_std"], dtype=np.float64))
        uc_yt.append(np.asarray(arr["y_true"], dtype=np.float64))

    uc_meta = pd.concat(uc_meta_list, ignore_index=True)
    uc_yp_all = np.vstack(uc_yp)
    uc_ys_all = np.vstack(uc_ys)
    uc_yt_all = np.vstack(uc_yt)

    lineage_state: dict[str, dict[str, Any]] = {}
    for lin_lbl, cell_name in [("Myeloid", "Myeloid cells"), ("B_cells", "B cells")]:
        cmask = (uc_meta[cell_col] == cell_name).to_numpy()
        sub_meta = uc_meta.loc[cmask].reset_index(drop=True)
        yp_c = uc_yp_all[cmask]
        ys_c = uc_ys_all[cmask]
        yt_c = uc_yt_all[cmask]

        drugs_sorted = sorted(sub_meta["sm_name"].unique().tolist())
        drug_groups = sub_meta.groupby("sm_name").indices
        pred_mu = np.zeros((len(drugs_sorted), yp_c.shape[1]), dtype=np.float64)
        pred_std = np.zeros_like(pred_mu)
        global_u = np.zeros(len(drugs_sorted), dtype=np.float64)
        for i, d in enumerate(drugs_sorted):
            idx = np.asarray(drug_groups[d])
            pred_mu[i] = yp_c[idx].mean(axis=0)
            pred_std[i] = np.sqrt(np.mean(ys_c[idx] ** 2, axis=0))
            global_u[i] = float(np.sqrt(np.mean(pred_std[i] ** 2)))

        q70 = float(np.percentile(global_u, 70))
        acc_mask = global_u <= q70
        acc_drugs = [d for d, keep in zip(drugs_sorted, acc_mask) if keep]

        expr_vec = load_op3_baseline_expr(op3_meta, cell_name)
        if len(expr_vec) != yp_c.shape[1]:
            # Fallback to empirical perturbation expression activity if DMSO baseline matrix is absent
            expr_vec = np.mean(np.abs(yt_c), axis=0)

        lineage_state[lin_lbl] = {
            "acc_drugs": acc_drugs,
            "pred_mu": pred_mu[acc_mask],
            "pred_std": pred_std[acc_mask],
            "expr_vec": expr_vec,
            "w_real": w_comp_map[lin_lbl],
            "w_spatial": w_sp_mye if lin_lbl == "Myeloid" else w_sp_b,
        }

    print(f"=== [3/4] Running B={n_draws} Negative-Control Nulls per Lineage ===", flush=True)
    results: dict[str, Any] = {
        "n_draws": n_draws,
        "rng_seed": seed_rng,
        "candidates": CANDIDATES,
        "lineages": {},
        "dual_lineage_consensus": {},
    }

    null_lcb_store: dict[str, dict[str, np.ndarray]] = {"Myeloid": {}, "B_cells": {}}
    real_lcb_store: dict[str, np.ndarray] = {}

    for lin_lbl in ["Myeloid", "B_cells"]:
        st = lineage_state[lin_lbl]
        w_real = st["w_real"]
        real_s, real_lcb = score_lcb90_matrix(st["pred_mu"], st["pred_std"], w_real[None, :])
        real_s = real_s[0]
        real_lcb = real_lcb[0]
        real_lcb_store[lin_lbl] = real_lcb

        w_nc1 = sample_expr_matched_weights(w_real, st["expr_vec"], n_draws, rng, n_bins=10)
        w_nc2a = sample_permuted_weights(w_real, n_draws, rng, panel_only=False)
        w_nc2b = sample_permuted_weights(w_real, n_draws, rng, panel_only=True)

        lin_out: dict[str, Any] = {
            "n_accepted_drugs": len(st["acc_drugs"]),
            "n_active_ln_genes": int(np.sum(np.abs(w_real) > 0)),
        }
        for nc_name, w_mat in [
            ("nc1_expr_matched_random", w_nc1),
            ("nc2a_gene_perm_universe", w_nc2a),
            ("nc2b_gene_perm_panel", w_nc2b),
        ]:
            ns, nl = score_lcb90_matrix(st["pred_mu"], st["pred_std"], w_mat)
            null_lcb_store[lin_lbl][nc_name] = nl
            lin_out[nc_name] = summarize_null_control(real_s, real_lcb, ns, nl, st["acc_drugs"])

        # NC-3: ANCA vs Control comparator (Myeloid spatial signature)
        if lin_lbl == "Myeloid":
            anca_s, anca_lcb = score_lcb90_matrix(st["pred_mu"], st["pred_std"], w_anca_mye[None, :])
            anca_ranks = ranks_desc_2d(anca_lcb)[0]
            sp_s, sp_lcb = score_lcb90_matrix(st["pred_mu"], st["pred_std"], st["w_spatial"][None, :])
            sp_ranks = ranks_desc_2d(sp_lcb)[0]
            d2i = {d: i for i, d in enumerate(st["acc_drugs"])}
            lin_out["nc3_anca_vs_sle_spatial"] = {
                "spearman_sle_vs_anca_lcb90": round(float(stats.spearmanr(sp_lcb[0], anca_lcb[0]).statistic), 4),
                "candidates": {
                    c: {
                        "sle_spatial_rank": int(sp_ranks[d2i[c]]),
                        "anca_spatial_rank": int(anca_ranks[d2i[c]]),
                        "sle_spatial_score": round(float(sp_s[0, d2i[c]]), 5),
                        "anca_spatial_score": round(float(anca_s[0, d2i[c]]), 5),
                    }
                    for c in CANDIDATES
                    if c in d2i
                },
            }
        results["lineages"][lin_lbl] = lin_out

    print("=== [4/4] Computing Dual-Lineage Concordance & Joint Top-10 Hit Rates ===", flush=True)
    shared_drugs = sorted(set(lineage_state["Myeloid"]["acc_drugs"]) & set(lineage_state["B_cells"]["acc_drugs"]))
    m_map = {d: i for i, d in enumerate(lineage_state["Myeloid"]["acc_drugs"])}
    b_map = {d: i for i, d in enumerate(lineage_state["B_cells"]["acc_drugs"])}
    m_sh = np.array([m_map[d] for d in shared_drugs])
    b_sh = np.array([b_map[d] for d in shared_drugs])

    real_rho_dual = float(
        stats.spearmanr(real_lcb_store["Myeloid"][m_sh], real_lcb_store["B_cells"][b_sh]).statistic
    )
    m_real_r = ranks_desc_2d(real_lcb_store["Myeloid"][None, :])[0]
    b_real_r = ranks_desc_2d(real_lcb_store["B_cells"][None, :])[0]
    real_dual_top10 = sum(
        1 for c in CANDIDATES if c in m_map and c in b_map and m_real_r[m_map[c]] <= 10 and b_real_r[b_map[c]] <= 10
    )

    for nc_name in ["nc1_expr_matched_random", "nc2a_gene_perm_universe", "nc2b_gene_perm_panel"]:
        ml = null_lcb_store["Myeloid"][nc_name]
        bl = null_lcb_store["B_cells"][nc_name]
        mr = ranks_desc_2d(ml)
        br = ranks_desc_2d(bl)
        rhos = np.array([float(stats.spearmanr(ml[i, m_sh], bl[i, b_sh]).statistic) for i in range(n_draws)])
        dual_hits = np.zeros(n_draws, dtype=np.int32)
        for c in CANDIDATES:
            if c in m_map and c in b_map:
                dual_hits += ((mr[:, m_map[c]] <= 10) & (br[:, b_map[c]] <= 10)).astype(np.int32)
        results["dual_lineage_consensus"][nc_name] = {
            "n_shared_tier12_drugs": len(shared_drugs),
            "real_dual_lineage_rho": round(real_rho_dual, 4),
            "null_dual_lineage_rho_mean": round(float(np.mean(rhos)), 4),
            "null_dual_lineage_rho_sd": round(float(np.std(rhos)), 4),
            "emp_p_dual_rho": round(float((1 + np.sum(rhos >= real_rho_dual)) / (n_draws + 1)), 5),
            "real_5cand_dual_top10": int(real_dual_top10),
            "null_5cand_dual_top10_mean": round(float(np.mean(dual_hits)), 4),
            "null_5cand_dual_top10_pct_ge_real": round(100.0 * float(np.mean(dual_hits >= real_dual_top10)), 2),
            "emp_p_5cand_dual_top10": round(float((1 + np.sum(dual_hits >= real_dual_top10)) / (n_draws + 1)), 5),
        }

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "a5_ln_negative_control.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"LN_NEGATIVE_CONTROL_DONE -> {out_path} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
