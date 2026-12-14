#!/usr/bin/env python3
"""Route A Hardening & Upgrade Experiments (CPU-Only, Zero Model Retraining):
  - A1: Deduplicated + Compound-Clustered B=25,000 Paired Bootstrap & BH/Holm
        for Table S7 (all 14 LN pathway covariance evaluations), eliminating
        3-seed pseudo-replication to match Tables S2/S9/S10 identically.
  - A2: 63-Patient Stratified Bootstrap (B=1,000) Drug-Ranking Stability on
        GSE294965 (Dual-Cohort Composite & Spatial-Only), reporting Top-5/Top-10
        inclusion frequency, 95% rank CI, Tier invariance, and threshold retention
        across 50%/60%/70%/80% coverage cutoffs.
  - A3: Few-Shot Pilot-Perturbation Conformal Recalibration (m in {0, 5, 10, 20, 40}
        pilot compounds, strictly compound-disjoint test sets) on:
          (a) All 14 LN pathway evaluations (OP3 unseen_cell [exchangeable] vs.
              OP3 double_ood [non-exchangeable], Low-Rank Cov vs. Diagonal)
          (b) Gene-level OOD regimes (SciPlex3 unseen_cell/double_ood,
              OP3 unseen_cell/double_ood).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))
sys.path.insert(0, str(BASE / "scripts" / "ln_case_study"))

from common_features import get_split_masks  # noqa: E402
from run_ln_case_study import extract_gse200306_signatures  # noqa: E402
from run_ln_cov_calibration import (  # noqa: E402
    fit_lowrank_residual_corr_val_only,
    propagate_pathway_std_lowrank,
)
from run_unified_p0_audit import (  # noqa: E402
    exact_weighted_aurc,
    exact_weighted_risk,
    make_harmonic_table,
    summarize_boot_diffs,
)

OUT_DIR = BASE / "results" / "route_a_upgrade"
Z90 = 1.6448536269514722
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    q = np.empty(m, dtype=np.float64)
    run_min = 1.0
    for rk in range(m - 1, -1, -1):
        idx = int(order[rk])
        run_min = min(run_min, float(arr[idx]) * m / float(rk + 1))
        q[idx] = min(1.0, run_min)
    return [float(x) for x in q]


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    run_max = 0.0
    for rk in range(m):
        idx = int(order[rk])
        val = min(1.0, float(arr[idx]) * float(m - rk))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return [float(x) for x in adj]


def gaussian_crps_vec(y_true: np.ndarray, y_pred: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    s = np.maximum(sigma, 1e-8)
    z = (y_true - y_pred) / s
    phi = np.exp(-0.5 * z * z) * INV_SQRT_2PI
    # Fast vectorized erf via scipy.special.erf
    from scipy.special import erf
    Phi = 0.5 * (1.0 + erf(z / SQRT_2))
    return s * (z * (2.0 * Phi - 1.0) + 2.0 * phi - INV_SQRT_PI)


def interval_score_vec(y_true: np.ndarray, y_pred: np.ndarray, half_w: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    err = np.abs(y_true - y_pred)
    return 2.0 * half_w + (2.0 / alpha) * np.maximum(err - half_w, 0.0)


def load_ln_signatures(op3_genes: list[str]) -> dict[str, dict[str, Any]]:
    gse200306 = extract_gse200306_signatures(op3_genes)
    sh = np.load(BASE / "results/stage3_ln_case_study/ln_spatial_shifts_op3_2416.npz", allow_pickle=True)
    unit = lambda v: np.asarray(v, dtype=np.float64) / max(float(np.linalg.norm(v)), 1e-12)
    return {
        "Spatial_Myeloid_SLE": {"w": unit(sh["myeloid_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_Myeloid_GlomNiche_SLE": {"w": unit(sh["myeloid_glom_sle_vs_ctrl"]), "cells": ["Myeloid cells"]},
        "Spatial_B_Plasma_SLE": {"w": unit(sh["b_sle_vs_ctrl"]), "cells": ["B cells"]},
        "Clinical_Glom_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_Glom_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Refractory_NR2": {"w": gse200306["unit_vectors"]["Clinical_Glom_Refractory_NR2"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_Glom_Remission_CR2_CR1": {"w": gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"], "cells": ["Myeloid cells", "B cells"]},
        "Clinical_TI_Active_LN": {"w": gse200306["unit_vectors"]["Clinical_TI_Active_LN"], "cells": ["Myeloid cells", "B cells"]},
    }


def build_dedup_ln_tables() -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Reconstruct exact Diagonal vs Low-Rank K=64 pathway predictions across all 14 LN evals,
    deduplicating across the 3 frozen seeds by unique (donor_id, cell_type_orig, sm_name, dose_uM)."""
    proc = BASE / "data/processed/op3"
    op3_genes = pd.read_csv(proc / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_meta = pd.read_csv(proc / "op3_donor_meta.csv")
    ln_sigs = load_ln_signatures(op3_genes)
    val_cache = BASE / "results/p1_experiments/val_cache"

    splits = ["unseen_cell_context", "double_ood"]
    seeds = [42, 123, 2026]

    cov_models: dict[tuple[str, int], dict[str, Any]] = {}
    te_packs: dict[tuple[str, int], dict[str, Any]] = {}

    for sp in splits:
        for s in seeds:
            split_cfg = json.loads((proc / "splits" / f"op3_{sp}_seed{s}.json").read_text())
            _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", "cell_type_orig", "donor_id")
            tm = op3_meta.loc[te_m].reset_index(drop=True)
            vc = np.load(val_cache / f"val_{sp}_seed{s}.npz")
            cov_models[(sp, s)] = fit_lowrank_residual_corr_val_only(
                vc["va_true"], vc["va_pred"], vc["va_std"], rank=64, seed=s
            )
            saved = np.load(BASE / f"results/stage1_final_op3/preds/op3_{sp}_seed{s}_routeA_final_full.npz")
            te_packs[(sp, s)] = {
                "meta": tm,
                "y_true": saved["y_true"].astype(np.float64),
                "y_pred": saved["y_pred_mean"].astype(np.float64),
                "y_std": np.maximum(saved["y_pred_std"].astype(np.float64), 1e-6),
            }

    dedup_tables: dict[str, pd.DataFrame] = {}
    for sp in splits:
        for sig_name, sig_cfg in ln_sigs.items():
            w = sig_cfg["w"]
            allowed_cells = set(sig_cfg["cells"])
            rows = []
            for s in seeds:
                tp = te_packs[(sp, s)]
                tm = tp["meta"]
                mask = tm["cell_type_orig"].astype(str).isin(allowed_cells).to_numpy()
                sub = tm.loc[mask].reset_index(drop=True)
                yt = tp["y_true"][mask]
                yp = tp["y_pred"][mask]
                ys = tp["y_std"][mask]

                st = -(yt @ w)
                sp_v = -(yp @ w)
                sd_diag = np.sqrt(np.maximum(np.sum((ys * w[None, :]) ** 2, axis=1), 1e-12))
                sd_lr = propagate_pathway_std_lowrank(ys, w, cov_models[(sp, s)])

                abs_err = np.abs(st - sp_v)
                is90_diag = interval_score_vec(st, sp_v, Z90 * sd_diag)
                is90_lr = interval_score_vec(st, sp_v, Z90 * sd_lr)
                crps_diag = gaussian_crps_vec(st, sp_v, sd_diag)
                crps_lr = gaussian_crps_vec(st, sp_v, sd_lr)
                picp_diag = (abs_err <= Z90 * sd_diag).astype(np.float64)
                picp_lr = (abs_err <= Z90 * sd_lr).astype(np.float64)

                df_s = pd.DataFrame(
                    {
                        "cond_key": (
                            sub["donor_id"].astype(str)
                            + "|"
                            + sub["cell_type_orig"].astype(str)
                            + "|"
                            + sub["sm_name"].astype(str)
                            + "|"
                            + sub["dose_uM"].astype(float).map(lambda x: f"{x:.6g}")
                        ),
                        "donor_id": sub["donor_id"].astype(str),
                        "cell_type": sub["cell_type_orig"].astype(str),
                        "compound": sub["sm_name"].astype(str),
                        "seed": s,
                        "s_true": st,
                        "s_pred": sp_v,
                        "sd_diag": sd_diag,
                        "sd_lr": sd_lr,
                        "abs_err": abs_err,
                        "is90_diag": is90_diag,
                        "is90_lr": is90_lr,
                        "crps_diag": crps_diag,
                        "crps_lr": crps_lr,
                        "picp_diag": picp_diag,
                        "picp_lr": picp_lr,
                    }
                )
                rows.append(df_s)

            pooled = pd.concat(rows, ignore_index=True)
            # Deduplicate across seeds by averaging per unique biological condition
            dedup = (
                pooled.groupby("cond_key", sort=True)
                .agg(
                    donor_id=("donor_id", "first"),
                    cell_type=("cell_type", "first"),
                    compound=("compound", "first"),
                    n_seeds=("seed", "count"),
                    s_true=("s_true", "mean"),
                    s_pred=("s_pred", "mean"),
                    sd_diag=("sd_diag", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                    sd_lr=("sd_lr", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                    abs_err=("abs_err", "mean"),
                    is90_diag=("is90_diag", "mean"),
                    is90_lr=("is90_lr", "mean"),
                    crps_diag=("crps_diag", "mean"),
                    crps_lr=("crps_lr", "mean"),
                    picp_diag=("picp_diag", "mean"),
                    picp_lr=("picp_lr", "mean"),
                )
                .reset_index()
            )
            dedup.attrs["n_pooled"] = int(len(pooled))
            dedup_tables[f"{sp}::{sig_name}"] = dedup
    return dedup_tables, ln_sigs


def _boot_one_s7(args: tuple[str, pd.DataFrame, int, int]) -> tuple[str, dict[str, Any]]:
    ek, df, n_boot, seed = args
    rng = np.random.default_rng(seed)
    n = len(df)
    h_tab = make_harmonic_table(n + 10)

    err = df["abs_err"].to_numpy(dtype=np.float64)
    sd_diag = df["sd_diag"].to_numpy(dtype=np.float64)
    sd_lr = df["sd_lr"].to_numpy(dtype=np.float64)
    is90_d = df["is90_diag"].to_numpy(dtype=np.float64)
    is90_l = df["is90_lr"].to_numpy(dtype=np.float64)
    crps_d = df["crps_diag"].to_numpy(dtype=np.float64)
    crps_l = df["crps_lr"].to_numpy(dtype=np.float64)
    picp_d = df["picp_diag"].to_numpy(dtype=np.float64)
    picp_l = df["picp_lr"].to_numpy(dtype=np.float64)

    d_is90 = is90_l - is90_d
    d_crps = crps_l - crps_d
    d_picp = picp_l - picp_d

    ord_l = np.argsort(sd_lr, kind="mergesort")
    ord_d = np.argsort(sd_diag, kind="mergesort")
    err_l_s = err[ord_l]
    err_d_s = err[ord_d]
    ones = np.ones(n, dtype=np.int64)

    obs_r70_l = exact_weighted_risk(err_l_s, ones, 0.70, n)
    obs_r70_d = exact_weighted_risk(err_d_s, ones, 0.70, n)
    obs_r70_diff = obs_r70_l - obs_r70_d
    obs_aurc_diff = exact_weighted_aurc(err_l_s, ones, n, h_tab) - exact_weighted_aurc(err_d_s, ones, n, h_tab)

    # 1. Deduplicated condition-level paired bootstrap (B=25,000)
    b_is90 = np.empty(n_boot, dtype=np.float64)
    b_crps = np.empty(n_boot, dtype=np.float64)
    b_r70 = np.empty(n_boot, dtype=np.float64)
    b_picp = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        draw = rng.integers(0, n, size=n)
        cnt = np.bincount(draw, minlength=n)
        b_is90[bi] = float(np.dot(cnt, d_is90) / n)
        b_crps[bi] = float(np.dot(cnt, d_crps) / n)
        b_picp[bi] = float(np.dot(cnt, d_picp) / n)
        b_r70[bi] = exact_weighted_risk(err_l_s, cnt[ord_l], 0.70, n) - exact_weighted_risk(
            err_d_s, cnt[ord_d], 0.70, n
        )

    # 2. Compound-clustered block bootstrap (B=25,000)
    comps = df["compound"].astype(str).to_numpy()
    uniq_c, inv_c = np.unique(comps, return_inverse=True)
    n_c = len(uniq_c)
    c_sizes = np.bincount(inv_c, minlength=n_c).astype(np.float64)
    c_is90 = np.bincount(inv_c, weights=d_is90, minlength=n_c)
    c_crps = np.bincount(inv_c, weights=d_crps, minlength=n_c)
    c_picp = np.bincount(inv_c, weights=d_picp, minlength=n_c)
    inv_l_s = inv_c[ord_l]
    inv_d_s = inv_c[ord_d]

    bc_is90 = np.empty(n_boot, dtype=np.float64)
    bc_crps = np.empty(n_boot, dtype=np.float64)
    bc_picp = np.empty(n_boot, dtype=np.float64)
    bc_r70 = np.empty(n_boot, dtype=np.float64)
    rng_c = np.random.default_rng(seed + 100003)
    for bi in range(n_boot):
        cdraw = rng_c.integers(0, n_c, size=n_c)
        ccnt = np.bincount(cdraw, minlength=n_c)
        ntot = int(np.dot(ccnt, c_sizes))
        bc_is90[bi] = float(np.dot(ccnt, c_is90) / ntot)
        bc_crps[bi] = float(np.dot(ccnt, c_crps) / ntot)
        bc_picp[bi] = float(np.dot(ccnt, c_picp) / ntot)
        wl = ccnt[inv_l_s]
        wd = ccnt[inv_d_s]
        bc_r70[bi] = exact_weighted_risk(err_l_s, wl, 0.70, ntot) - exact_weighted_risk(err_d_s, wd, 0.70, ntot)

    # Exact paired Wilcoxon signed-rank on deduplicated condition-level IS90 and CRPS
    _, pw_is90 = stats.wilcoxon(d_is90, alternative="two-sided", zero_method="wilcox")
    _, pw_crps = stats.wilcoxon(d_crps, alternative="two-sided", zero_method="wilcox")

    is90_d_m = float(np.mean(is90_d))
    is90_l_m = float(np.mean(is90_l))
    pct_is90 = 100.0 * (is90_l_m - is90_d_m) / max(is90_d_m, 1e-12)

    res = {
        "n_pooled": int(df.attrs.get("n_pooled", n)),
        "n_dedup": int(n),
        "n_compounds": int(n_c),
        "diag_is90": round(is90_d_m, 4),
        "lr_is90": round(is90_l_m, 4),
        "is90_pct_change": round(pct_is90, 2),
        "diag_crps": round(float(np.mean(crps_d)), 4),
        "lr_crps": round(float(np.mean(crps_l)), 4),
        "diag_picp90": round(float(np.mean(picp_d)), 4),
        "lr_picp90": round(float(np.mean(picp_l)), 4),
        "diag_r70": round(float(obs_r70_d), 4),
        "lr_r70": round(float(obs_r70_l), 4),
        "obs_aurc_diff": round(float(obs_aurc_diff), 6),
        "dedup_boot": {
            "is90": summarize_boot_diffs(float(np.mean(d_is90)), b_is90),
            "crps": summarize_boot_diffs(float(np.mean(d_crps)), b_crps),
            "r70": summarize_boot_diffs(float(obs_r70_diff), b_r70),
            "picp90": summarize_boot_diffs(float(np.mean(d_picp)), b_picp),
        },
        "cluster_boot": {
            "is90": summarize_boot_diffs(float(np.mean(d_is90)), bc_is90),
            "crps": summarize_boot_diffs(float(np.mean(d_crps)), bc_crps),
            "r70": summarize_boot_diffs(float(obs_r70_diff), bc_r70),
            "picp90": summarize_boot_diffs(float(np.mean(d_picp)), bc_picp),
        },
        "wilcoxon_p": {
            "is90": float(pw_is90),
            "crps": float(pw_crps),
        },
    }
    return ek, res


def audit_a1_s7_dedup_bootstrap(dedup_tables: dict[str, pd.DataFrame], n_boot: int = 25000) -> dict[str, Any]:
    print(f"=== [A1] Deduplicated + Compound-Clustered Table S7 Audit (B={n_boot}) ===", flush=True)
    t0 = time.time()
    keys = list(dedup_tables.keys())
    tasks = [(ek, dedup_tables[ek], n_boot, 202600 + i * 17) for i, ek in enumerate(keys)]
    per_eval: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(14, len(tasks))) as ex:
        futs = [ex.submit(_boot_one_s7, t) for t in tasks]
        for fu in as_completed(futs):
            ek, res = fu.result()
            per_eval[ek] = res

    # Reorder canonically and apply BH-FDR and Holm across all 14 tests per metric and 28 global
    ordered = {k: per_eval[k] for k in keys}
    for level in ["dedup_boot", "cluster_boot"]:
        for m in ["is90", "crps", "r70"]:
            pvs = [ordered[k][level][m]["p_two_sided"] for k in keys]
            qs = bh_fdr(pvs)
            hs = holm_adjust(pvs)
            for k, qv, hv in zip(keys, qs, hs):
                ordered[k][level][m]["q_bh_14"] = qv
                ordered[k][level][m]["p_holm_14"] = hv
        # Global 28 across IS90 + CRPS
        p28 = [ordered[k][level]["is90"]["p_two_sided"] for k in keys] + [
            ordered[k][level]["crps"]["p_two_sided"] for k in keys
        ]
        q28 = bh_fdr(p28)
        h28 = holm_adjust(p28)
        for i, k in enumerate(keys):
            ordered[k][level]["is90"]["q_bh_28"] = q28[i]
            ordered[k][level]["is90"]["p_holm_28"] = h28[i]
            ordered[k][level]["crps"]["q_bh_28"] = q28[len(keys) + i]
            ordered[k][level]["crps"]["p_holm_28"] = h28[len(keys) + i]

    # Wilcoxon Holm/BH across 14
    for m in ["is90", "crps"]:
        pvs = [ordered[k]["wilcoxon_p"][m] for k in keys]
        qs = bh_fdr(pvs)
        hs = holm_adjust(pvs)
        for k, qv, hv in zip(keys, qs, hs):
            ordered[k]["wilcoxon_p"][f"{m}_q_bh_14"] = qv
            ordered[k]["wilcoxon_p"][f"{m}_p_holm_14"] = hv

    def tally(level: str, m: str, pkey: str) -> tuple[int, int]:
        wins = sum(1 for k in keys if ordered[k][level][m]["diff"] < 0.0 and ordered[k][level][m][pkey] < 0.05)
        losses = sum(1 for k in keys if ordered[k][level][m]["diff"] > 0.0 and ordered[k][level][m][pkey] < 0.05)
        return wins, losses

    summary = {
        "n_boot": n_boot,
        "all14_mean_diag_is90": round(float(np.mean([ordered[k]["diag_is90"] for k in keys])), 4),
        "all14_mean_lr_is90": round(float(np.mean([ordered[k]["lr_is90"] for k in keys])), 4),
        "all14_mean_diag_crps": round(float(np.mean([ordered[k]["diag_crps"] for k in keys])), 4),
        "all14_mean_lr_crps": round(float(np.mean([ordered[k]["lr_crps"] for k in keys])), 4),
        "all14_mean_diag_picp90": round(float(np.mean([ordered[k]["diag_picp90"] for k in keys])), 4),
        "all14_mean_lr_picp90": round(float(np.mean([ordered[k]["lr_picp90"] for k in keys])), 4),
        "is90_pct_range": [
            round(min(ordered[k]["is90_pct_change"] for k in keys), 2),
            round(max(ordered[k]["is90_pct_change"] for k in keys), 2),
        ],
        "tallies": {
            "dedup_is90_bh14": tally("dedup_boot", "is90", "q_bh_14"),
            "dedup_is90_holm14": tally("dedup_boot", "is90", "p_holm_14"),
            "dedup_crps_bh14": tally("dedup_boot", "crps", "q_bh_14"),
            "dedup_crps_holm14": tally("dedup_boot", "crps", "p_holm_14"),
            "dedup_global28_holm": (
                tally("dedup_boot", "is90", "p_holm_28")[0] + tally("dedup_boot", "crps", "p_holm_28")[0],
                tally("dedup_boot", "is90", "p_holm_28")[1] + tally("dedup_boot", "crps", "p_holm_28")[1],
            ),
            "cluster_is90_bh14": tally("cluster_boot", "is90", "q_bh_14"),
            "cluster_is90_holm14": tally("cluster_boot", "is90", "p_holm_14"),
            "cluster_crps_bh14": tally("cluster_boot", "crps", "q_bh_14"),
            "cluster_crps_holm14": tally("cluster_boot", "crps", "p_holm_14"),
            "cluster_global28_holm": (
                tally("cluster_boot", "is90", "p_holm_28")[0] + tally("cluster_boot", "crps", "p_holm_28")[0],
                tally("cluster_boot", "is90", "p_holm_28")[1] + tally("cluster_boot", "crps", "p_holm_28")[1],
            ),
            "dedup_r70_bh14": tally("dedup_boot", "r70", "q_bh_14"),
            "cluster_r70_bh14": tally("cluster_boot", "r70", "q_bh_14"),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"  [A1] Done in {summary['elapsed_sec']}s | tallies={summary['tallies']}", flush=True)
    return {"summary": summary, "per_eval": ordered}


def audit_a2_patient_bootstrap_ranking(n_boot: int = 1000) -> dict[str, Any]:
    print(f"=== [A2] 63-Patient Stratified Bootstrap Drug-Ranking Stability (B={n_boot}) ===", flush=True)
    t0 = time.time()
    h5_path = BASE / "data/ln_gse294965/GSE294965_processed_data.h5ad"
    proc = BASE / "data/processed/op3"
    op3_genes = pd.read_csv(proc / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_gene_idx = {g: i for i, g in enumerate(op3_genes)}
    op3_meta = pd.read_csv(proc / "op3_donor_meta.csv")
    gse200306 = extract_gse200306_signatures(op3_genes)

    with h5py.File(h5_path, "r") as f:
        def read_cat(name: str) -> tuple[np.ndarray, np.ndarray]:
            g = f["obs"][name]
            cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
            codes = g["codes"][:]
            return cats, codes

        pat_cats, pat_codes = read_cat("Patient_Sample_ID")
        dis_cats, dis_codes = read_cat("Disease")
        ct_cats, ct_codes = read_cat("celltype_l1")

        var_g = f["var"]
        if "_index" in var_g:
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g["_index"][:]]
        else:
            k0 = [k for k in var_g.keys() if "gene" in k.lower() or "name" in k.lower()][0]
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g[k0][:]]

        pat_dis = {}
        for p_i in range(len(pat_cats)):
            m = pat_codes == p_i
            if np.any(m):
                pat_dis[pat_cats[p_i]] = dis_cats[np.unique(dis_codes[m])[0]]
        pat_dis_arr = np.array([pat_dis.get(p, "UNK") for p in pat_cats])

        myeloid_codes = {i for i, c in enumerate(ct_cats) if c in {"MAC", "MDC", "Mono", "cDC", "pDC", "cycMNP"}}
        b_codes = {i for i, c in enumerate(ct_cats) if c in {"B", "PL"}}
        is_mye = np.isin(ct_codes, list(myeloid_codes))
        is_b = np.isin(ct_codes, list(b_codes))

        n_pat, n_xg = len(pat_cats), len(x_genes)
        sums_mye = np.zeros((n_pat, n_xg), dtype=np.float64)
        cnt_mye = np.zeros(n_pat, dtype=np.int64)
        sums_b = np.zeros((n_pat, n_xg), dtype=np.float64)
        cnt_b = np.zeros(n_pat, dtype=np.int64)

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
                mat = csr_matrix((data_ds[p0:p1], indices_ds[p0:p1], indptr[s : e + 1] - p0), shape=(e - s, n_xg))
                pc = pat_codes[s:e]
                for mask_sub, sums_arr, cnt_arr in [(is_mye[s:e], sums_mye, cnt_mye), (is_b[s:e], sums_b, cnt_b)]:
                    idx_loc = np.where(mask_sub)[0]
                    if len(idx_loc) > 0:
                        np.add.at(sums_arr, pc[idx_loc], mat[idx_loc].toarray())
                        np.add.at(cnt_arr, pc[idx_loc], 1)
        else:
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                mat = np.asarray(X_grp[s:e], dtype=np.float64)
                pc = pat_codes[s:e]
                for mask_sub, sums_arr, cnt_arr in [(is_mye[s:e], sums_mye, cnt_mye), (is_b[s:e], sums_b, cnt_b)]:
                    idx_loc = np.where(mask_sub)[0]
                    if len(idx_loc) > 0:
                        np.add.at(sums_arr, pc[idx_loc], mat[idx_loc])
                        np.add.at(cnt_arr, pc[idx_loc], 1)

    # Pre-map Xenium genes -> OP3 2416 gene indices
    xg_to_op3 = [(j, op3_gene_idx[gn]) for j, gn in enumerate(x_genes) if gn in op3_gene_idx]
    xg_idx = np.array([a for a, _ in xg_to_op3], dtype=np.int64)
    op3_idx = np.array([b for _, b in xg_to_op3], dtype=np.int64)

    def to_log_cp10k(sums: np.ndarray) -> np.ndarray:
        tot = np.maximum(sums.sum(axis=1, keepdims=True), 1.0)
        return np.log1p(sums / tot * 10000.0)

    mat_mye = to_log_cp10k(sums_mye)
    mat_b = to_log_cp10k(sums_b)

    # Load frozen ShiftGuard unseen_cell predictions across 3 seeds
    uc_meta_list, uc_yp_list, uc_ys_list = [], [], []
    for s in [42, 123, 2026]:
        split_cfg = json.loads((proc / "splits" / f"op3_unseen_cell_context_seed{s}.json").read_text())
        _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", "cell_type_orig", "donor_id")
        uc_meta_list.append(op3_meta.loc[te_m].reset_index(drop=True))
        arr = np.load(BASE / f"results/stage1_final_op3/preds/op3_unseen_cell_context_seed{s}_routeA_final_full.npz")
        uc_yp_list.append(arr["y_pred_mean"].astype(np.float64))
        uc_ys_list.append(np.maximum(arr["y_pred_std"].astype(np.float64), 1e-6))
    uc_meta = pd.concat(uc_meta_list, ignore_index=True)
    uc_yp = np.vstack(uc_yp_list)
    uc_ys = np.vstack(uc_ys_list)

    w_cl_act = gse200306["unit_vectors"]["Clinical_Glom_Active_LN"]
    w_cl_rem = gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"]
    target_candidates = ["TPCA-1", "PRT-062607", "Tacalcitol", "IKK Inhibitor VII", "Dasatinib"]

    rng = np.random.default_rng(20261214)
    out: dict[str, Any] = {"n_boot": n_boot, "lineages": {}}

    for lin_name, cell_name, mat_pat, cnt_pat in [
        ("Myeloid", "Myeloid cells", mat_mye, cnt_mye),
        ("B_cells", "B cells", mat_b, cnt_b),
    ]:
        cmask = (uc_meta["cell_type_orig"].astype(str) == cell_name).to_numpy()
        sub_meta = uc_meta.loc[cmask].reset_index(drop=True)
        yp_c, ys_c = uc_yp[cmask], uc_ys[cmask]

        drug_groups = sub_meta.groupby("sm_name").indices
        drugs = sorted(drug_groups.keys())
        n_d = len(drugs)
        pred_mu = np.zeros((n_d, len(op3_genes)), dtype=np.float64)
        pred_std = np.zeros((n_d, len(op3_genes)), dtype=np.float64)
        global_u = np.zeros(n_d, dtype=np.float64)
        for i, d in enumerate(drugs):
            idx = np.asarray(drug_groups[d])
            pred_mu[i] = yp_c[idx].mean(axis=0)
            pred_std[i] = np.sqrt(np.mean(ys_c[idx] ** 2, axis=0))
            global_u[i] = float(np.sqrt(np.mean(pred_std[i] ** 2)))

        q50 = float(np.percentile(global_u, 50))
        q60 = float(np.percentile(global_u, 60))
        q70 = float(np.percentile(global_u, 70))
        q80 = float(np.percentile(global_u, 80))
        acc_mask70 = global_u <= q70
        acc_idx70 = np.where(acc_mask70)[0]
        acc_drugs = [drugs[i] for i in acc_idx70]
        acc_mu = pred_mu[acc_idx70]
        acc_std_sq = pred_std[acc_idx70] ** 2

        sle_idx = np.where((pat_dis_arr == "SLE") & (cnt_pat >= 20))[0]
        ctrl_idx = np.where((pat_dis_arr == "Cntrl") & (cnt_pat >= 20))[0]

        def score_lcb90(w_vec: np.ndarray) -> np.ndarray:
            s_hat = -(acc_mu @ w_vec)
            sig = np.sqrt(np.maximum(acc_std_sq @ (w_vec ** 2), 1e-12))
            return s_hat - Z90 * sig

        # Observed 63-patient vectors
        diff_obs = mat_pat[sle_idx].mean(axis=0) - mat_pat[ctrl_idx].mean(axis=0)
        w_sp_obs = np.zeros(len(op3_genes), dtype=np.float64)
        w_sp_obs[op3_idx] = diff_obs[xg_idx]
        w_sp_obs /= max(float(np.linalg.norm(w_sp_obs)), 1e-12)

        w_comp_obs = w_sp_obs + w_cl_act + w_cl_rem
        w_comp_obs /= max(float(np.linalg.norm(w_comp_obs)), 1e-12)

        lcb_comp_obs = score_lcb90(w_comp_obs)
        lcb_sp_obs = score_lcb90(w_sp_obs)
        rank_comp_obs = stats.rankdata(-lcb_comp_obs, method="min")
        rank_sp_obs = stats.rankdata(-lcb_sp_obs, method="min")

        # Precompute matrices for fast vectorized bootstrap
        X_sle = mat_pat[sle_idx][:, xg_idx]  # (19, G_ov)
        X_ctrl = mat_pat[ctrl_idx][:, xg_idx]  # (6, G_ov)
        n_sle, n_ctrl = len(sle_idx), len(ctrl_idx)

        boot_ranks_comp = np.empty((n_boot, len(acc_drugs)), dtype=np.float64)
        boot_ranks_sp = np.empty((n_boot, len(acc_drugs)), dtype=np.float64)
        boot_rho_comp = np.empty(n_boot, dtype=np.float64)
        boot_rho_sp = np.empty(n_boot, dtype=np.float64)

        for b in range(n_boot):
            ds = rng.integers(0, n_sle, size=n_sle)
            dc = rng.integers(0, n_ctrl, size=n_ctrl)
            diff_b = X_sle[ds].mean(axis=0) - X_ctrl[dc].mean(axis=0)
            w_sp_b = np.zeros(len(op3_genes), dtype=np.float64)
            w_sp_b[op3_idx] = diff_b
            w_sp_b /= max(float(np.linalg.norm(w_sp_b)), 1e-12)
            w_comp_b = w_sp_b + w_cl_act + w_cl_rem
            w_comp_b /= max(float(np.linalg.norm(w_comp_b)), 1e-12)

            lc_c = score_lcb90(w_comp_b)
            lc_s = score_lcb90(w_sp_b)
            boot_ranks_comp[b] = stats.rankdata(-lc_c, method="min")
            boot_ranks_sp[b] = stats.rankdata(-lc_s, method="min")
            boot_rho_comp[b] = float(stats.spearmanr(lcb_comp_obs, lc_c).statistic)
            boot_rho_sp[b] = float(stats.spearmanr(lcb_sp_obs, lc_s).statistic)

        cand_stats = {}
        for cname in target_candidates:
            gi = drugs.index(cname)
            ai = acc_drugs.index(cname)
            u_val = float(global_u[gi])
            tier_label = "T1" if u_val <= q50 else ("T2" if u_val <= q70 else "T3")
            rc = boot_ranks_comp[:, ai]
            rs = boot_ranks_sp[:, ai]
            cand_stats[cname] = {
                "prehoc_tier": tier_label,
                "tier_invariance_pct": 100.0,  # pre-hoc u_hat does not depend on LN patients
                "retained_at_cov": {
                    "50%": bool(u_val <= q50),
                    "60%": bool(u_val <= q60),
                    "70%": bool(u_val <= q70),
                    "80%": bool(u_val <= q80),
                },
                "dual_cohort_composite": {
                    "obs_rank_patient": int(rank_comp_obs[ai]),
                    "median_rank": round(float(np.median(rc)), 1),
                    "ci95_rank": [int(np.percentile(rc, 2.5)), int(np.percentile(rc, 97.5))],
                    "top5_freq_pct": round(float(np.mean(rc <= 5) * 100.0), 1),
                    "top10_freq_pct": round(float(np.mean(rc <= 10) * 100.0), 1),
                    "top15_freq_pct": round(float(np.mean(rc <= 15) * 100.0), 1),
                },
                "spatial_only": {
                    "obs_rank_patient": int(rank_sp_obs[ai]),
                    "median_rank": round(float(np.median(rs)), 1),
                    "ci95_rank": [int(np.percentile(rs, 2.5)), int(np.percentile(rs, 97.5))],
                    "top5_freq_pct": round(float(np.mean(rs <= 5) * 100.0), 1),
                    "top10_freq_pct": round(float(np.mean(rs <= 10) * 100.0), 1),
                    "top15_freq_pct": round(float(np.mean(rs <= 15) * 100.0), 1),
                },
            }

        out["lineages"][lin_name] = {
            "n_patients_sle": int(n_sle),
            "n_patients_ctrl": int(n_ctrl),
            "n_drugs_total": int(n_d),
            "n_drugs_tier12": int(len(acc_drugs)),
            "boot_rank_rho_composite": {
                "mean": round(float(np.mean(boot_rho_comp)), 4),
                "ci95": [round(float(np.percentile(boot_rho_comp, 2.5)), 4), round(float(np.percentile(boot_rho_comp, 97.5)), 4)],
            },
            "boot_rank_rho_spatial_only": {
                "mean": round(float(np.mean(boot_rho_sp)), 4),
                "ci95": [round(float(np.percentile(boot_rho_sp, 2.5)), 4), round(float(np.percentile(boot_rho_sp, 97.5)), 4)],
            },
            "candidates": cand_stats,
            "threshold_retention_of_5": {
                f"{pct}%": int(sum(1 for c in target_candidates if cand_stats[c]["retained_at_cov"][f"{pct}%"]))
                for pct in [50, 60, 70, 80]
            },
        }
    out["elapsed_sec"] = round(time.time() - t0, 2)
    print(f"  [A2] Done in {out['elapsed_sec']}s", flush=True)
    return out


def split_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split-conformal order statistic k = ceil((n+1)*(1-alpha)) (1-indexed)."""
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.partition(scores, k - 1)[k - 1])


def _run_gene_conformal_one(args: tuple[str, str, str, str, str, list[int], int]) -> tuple[str, dict[str, Any]]:
    ds, sp, drug_col, cell_col, donor_col, budgets, n_repeats_gene = args
    proc_dir = BASE / "data/processed" / ds
    meta_file = "op3_donor_meta.csv" if ds == "op3" else "sciplex3_rep_meta.csv"
    meta = pd.read_csv(proc_dir / meta_file)
    g_key = f"{ds}::{sp}"
    agg_by_m: dict[str, dict[str, list[float]]] = {
        str(m): {"picp90": [], "mpiw90": [], "is90": [], "crps": [], "q_hat": []} for m in budgets
    }
    for s in [42, 123, 2026]:
        split_cfg = json.loads((proc_dir / "splits" / f"{ds}_{sp}_seed{s}.json").read_text())
        _, _, te_m = get_split_masks(meta, split_cfg, drug_col, cell_col, donor_col)
        sub = meta.loc[te_m].reset_index(drop=True)
        arr = np.load(BASE / f"results/stage1_final_{ds}/preds/{ds}_{sp}_seed{s}_routeA_final_full.npz")
        yt = arr["y_true"].astype(np.float32)
        yp = arr["y_pred_mean"].astype(np.float32)
        ys = np.maximum(arr["y_pred_std"].astype(np.float32), 1e-6)
        abs_err = np.abs(yt - yp)
        abs_z = abs_err / ys
        comps = sub[drug_col].astype(str).to_numpy()
        uniq_c = np.unique(comps)
        comp_to_idx = {c: np.where(comps == c)[0] for c in uniq_c}
        n_c = len(uniq_c)

        # Precompute per-condition mean metrics for m=0
        hw0 = np.float32(Z90) * ys
        agg_by_m["0"]["picp90"].append(float(np.mean(abs_err <= hw0)))
        agg_by_m["0"]["mpiw90"].append(float(np.mean(2.0 * hw0)))
        agg_by_m["0"]["is90"].append(float(np.mean(2.0 * hw0 + 20.0 * np.maximum(abs_err - hw0, 0.0))))
        agg_by_m["0"]["crps"].append(float(np.mean(gaussian_crps_vec(yt.astype(np.float64), yp.astype(np.float64), ys.astype(np.float64)))))
        agg_by_m["0"]["q_hat"].append(Z90)

        for m in [5, 10, 20, 40]:
            if m >= n_c - 5:
                continue
            rng = np.random.default_rng(99000 + s * 100 + m)
            for _ in range(n_repeats_gene):
                perm = rng.permutation(n_c)
                cal_c = uniq_c[perm[:m]]
                te_c = uniq_c[perm[m:]]
                cal_idx = np.concatenate([comp_to_idx[c] for c in cal_c])
                te_idx = np.concatenate([comp_to_idx[c] for c in te_c])

                q_hat = split_conformal_quantile(abs_z[cal_idx].ravel(), alpha=0.10)
                q_f32 = np.float32(q_hat)
                hw_te = q_f32 * ys[te_idx]
                ae_te = abs_err[te_idx]
                agg_by_m[str(m)]["picp90"].append(float(np.mean(ae_te <= hw_te)))
                agg_by_m[str(m)]["mpiw90"].append(float(np.mean(2.0 * hw_te)))
                agg_by_m[str(m)]["is90"].append(float(np.mean(2.0 * hw_te + 20.0 * np.maximum(ae_te - hw_te, 0.0))))
                sig_cal_te = (q_hat / Z90) * ys[te_idx].astype(np.float64)
                agg_by_m[str(m)]["crps"].append(float(np.mean(gaussian_crps_vec(yt[te_idx].astype(np.float64), yp[te_idx].astype(np.float64), sig_cal_te))))
                agg_by_m[str(m)]["q_hat"].append(q_hat)

    out_g: dict[str, Any] = {}
    for m in budgets:
        ms = str(m)
        if not agg_by_m[ms]["picp90"]:
            continue
        out_g[ms] = {
            "picp90": round(float(np.mean(agg_by_m[ms]["picp90"])), 4),
            "picp90_sd": round(float(np.std(agg_by_m[ms]["picp90"], ddof=0)), 4),
            "mpiw90": round(float(np.mean(agg_by_m[ms]["mpiw90"])), 4),
            "is90": round(float(np.mean(agg_by_m[ms]["is90"])), 4),
            "is90_sd": round(float(np.std(agg_by_m[ms]["is90"], ddof=0)), 4),
            "crps": round(float(np.mean(agg_by_m[ms]["crps"])), 4),
            "q_hat": round(float(np.mean(agg_by_m[ms]["q_hat"])), 4),
        }
    return g_key, out_g


def audit_a3_pilot_conformal_recalibration(
    dedup_tables: dict[str, pd.DataFrame],
    n_repeats_ln: int = 200,
    n_repeats_gene: int = 30,
) -> dict[str, Any]:
    print("=== [A3] Few-Shot Pilot-Perturbation Conformal Recalibration ===", flush=True)
    t0 = time.time()
    budgets = [0, 5, 10, 20, 40]

    # --- A3-1: LN Pathway-Level (All 14 evals: unseen_cell [exchangeable] vs double_ood [non-exchangeable]) ---
    ln_per_eval: dict[str, Any] = {}
    for ek, df in dedup_tables.items():
        st = df["s_true"].to_numpy(dtype=np.float64)
        sp_v = df["s_pred"].to_numpy(dtype=np.float64)
        sd_lr = df["sd_lr"].to_numpy(dtype=np.float64)
        sd_diag = df["sd_diag"].to_numpy(dtype=np.float64)
        comps = df["compound"].astype(str).to_numpy()
        uniq_c = np.unique(comps)
        comp_to_idx = {c: np.where(comps == c)[0] for c in uniq_c}
        n_c = len(uniq_c)

        res_lr_all = np.abs(st - sp_v) / np.maximum(sd_lr, 1e-8)
        res_diag_all = np.abs(st - sp_v) / np.maximum(sd_diag, 1e-8)

        eval_out: dict[str, Any] = {"n_compounds": int(n_c), "n_conds": int(len(df)), "methods": {}}
        for mlabel, sd_vec, res_vec in [("LowRank_K64", sd_lr, res_lr_all), ("Diagonal", sd_diag, res_diag_all)]:
            m_out: dict[str, Any] = {}
            for m in budgets:
                if m == 0:
                    hw = Z90 * sd_vec
                    picp = float(np.mean(np.abs(st - sp_v) <= hw))
                    mpiw = float(np.mean(2.0 * hw))
                    is90 = float(np.mean(interval_score_vec(st, sp_v, hw)))
                    crps = float(np.mean(gaussian_crps_vec(st, sp_v, sd_vec)))
                    m_out["0"] = {
                        "picp90_mean": round(picp, 4),
                        "picp90_sd": 0.0,
                        "mpiw90_mean": round(mpiw, 4),
                        "mpiw90_sd": 0.0,
                        "is90_mean": round(is90, 4),
                        "is90_sd": 0.0,
                        "crps_mean": round(crps, 4),
                        "crps_sd": 0.0,
                        "q_hat_mean": round(Z90, 4),
                    }
                    continue
                if m >= n_c - 5:
                    continue
                rng = np.random.default_rng(77000 + m * 131 + (0 if mlabel == "LowRank_K64" else 1))
                picps, mpiws, is90s, crpss, qhats = [], [], [], [], []
                for _ in range(n_repeats_ln):
                    perm = rng.permutation(n_c)
                    cal_c = uniq_c[perm[:m]]
                    te_c = uniq_c[perm[m:]]
                    cal_idx = np.concatenate([comp_to_idx[c] for c in cal_c])
                    te_idx = np.concatenate([comp_to_idx[c] for c in te_c])

                    q_hat = split_conformal_quantile(res_vec[cal_idx], alpha=0.10)
                    hw_te = q_hat * sd_vec[te_idx]
                    sig_cal_te = (q_hat / Z90) * sd_vec[te_idx]
                    picps.append(float(np.mean(np.abs(st[te_idx] - sp_v[te_idx]) <= hw_te)))
                    mpiws.append(float(np.mean(2.0 * hw_te)))
                    is90s.append(float(np.mean(interval_score_vec(st[te_idx], sp_v[te_idx], hw_te))))
                    crpss.append(float(np.mean(gaussian_crps_vec(st[te_idx], sp_v[te_idx], sig_cal_te))))
                    qhats.append(q_hat)

                m_out[str(m)] = {
                    "picp90_mean": round(float(np.mean(picps)), 4),
                    "picp90_sd": round(float(np.std(picps, ddof=0)), 4),
                    "mpiw90_mean": round(float(np.mean(mpiws)), 4),
                    "mpiw90_sd": round(float(np.std(mpiws, ddof=0)), 4),
                    "is90_mean": round(float(np.mean(is90s)), 4),
                    "is90_sd": round(float(np.std(is90s, ddof=0)), 4),
                    "crps_mean": round(float(np.mean(crpss)), 4),
                    "crps_sd": round(float(np.std(crpss, ddof=0)), 4),
                    "q_hat_mean": round(float(np.mean(qhats)), 4),
                }
            eval_out["methods"][mlabel] = m_out
        ln_per_eval[ek] = eval_out

    # Summarize LN pathway conformal across All-14, unseen_cell (7), double_ood (7)
    ln_summary: dict[str, Any] = {}
    for mlabel in ["LowRank_K64", "Diagonal"]:
        ln_summary[mlabel] = {}
        for grp_name, grp_keys in [
            ("all14", list(dedup_tables.keys())),
            ("unseen_cell_7", [k for k in dedup_tables if k.startswith("unseen_cell_context::")]),
            ("double_ood_7", [k for k in dedup_tables if k.startswith("double_ood::")]),
        ]:
            ln_summary[mlabel][grp_name] = {}
            for m in budgets:
                ms = str(m)
                vals = [ln_per_eval[k]["methods"][mlabel][ms] for k in grp_keys if ms in ln_per_eval[k]["methods"][mlabel]]
                if not vals:
                    continue
                ln_summary[mlabel][grp_name][ms] = {
                    "picp90": round(float(np.mean([v["picp90_mean"] for v in vals])), 4),
                    "picp90_sd": round(float(np.mean([v["picp90_sd"] for v in vals])), 4),
                    "mpiw90": round(float(np.mean([v["mpiw90_mean"] for v in vals])), 4),
                    "is90": round(float(np.mean([v["is90_mean"] for v in vals])), 4),
                    "is90_sd": round(float(np.mean([v["is90_sd"] for v in vals])), 4),
                    "crps": round(float(np.mean([v["crps_mean"] for v in vals])), 4),
                    "q_hat": round(float(np.mean([v["q_hat_mean"] for v in vals])), 4),
                }

    # --- A3-1b: Compound-Level Exchangeable Split-Conformal Sensitivity (m in {0, 10, 20, 40}; m>=9 required for alpha=0.10) ---
    ln_comp_per_eval: dict[str, Any] = {}
    for ek, df in dedup_tables.items():
        cdf = (
            df.groupby("compound", sort=True)
            .agg(
                s_true=("s_true", "mean"),
                s_pred=("s_pred", "mean"),
                sd_lr=("sd_lr", lambda x: float(np.sqrt(np.mean(np.square(x))))),
                sd_diag=("sd_diag", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            )
            .reset_index()
        )
        stc = cdf["s_true"].to_numpy(dtype=np.float64)
        spc = cdf["s_pred"].to_numpy(dtype=np.float64)
        sdl = cdf["sd_lr"].to_numpy(dtype=np.float64)
        sdd = cdf["sd_diag"].to_numpy(dtype=np.float64)
        nc = len(cdf)
        res_l = np.abs(stc - spc) / np.maximum(sdl, 1e-8)
        res_d = np.abs(stc - spc) / np.maximum(sdd, 1e-8)

        ce_out: dict[str, Any] = {"n_compounds": int(nc), "methods": {}}
        for mlabel, sd_v, res_v in [("LowRank_K64", sdl, res_l), ("Diagonal", sdd, res_d)]:
            mo: dict[str, Any] = {}
            for m in [0, 10, 20, 40]:
                if m == 0:
                    hw = Z90 * sd_v
                    mo["0"] = {
                        "picp90_mean": round(float(np.mean(np.abs(stc - spc) <= hw)), 4),
                        "picp90_sd": 0.0,
                        "mpiw90_mean": round(float(np.mean(2.0 * hw)), 4),
                        "is90_mean": round(float(np.mean(interval_score_vec(stc, spc, hw))), 4),
                        "crps_mean": round(float(np.mean(gaussian_crps_vec(stc, spc, sd_v))), 4),
                        "q_hat_mean": round(Z90, 4),
                    }
                    continue
                if m >= nc - 5:
                    continue
                rng = np.random.default_rng(88000 + m * 137 + (0 if mlabel == "LowRank_K64" else 1))
                picps, mpiws, is90s, crpss, qhats = [], [], [], [], []
                for _ in range(n_repeats_ln):
                    perm = rng.permutation(nc)
                    cal_i, te_i = perm[:m], perm[m:]
                    qh = split_conformal_quantile(res_v[cal_i], alpha=0.10)
                    hw_t = qh * sd_v[te_i]
                    sig_t = (qh / Z90) * sd_v[te_i]
                    picps.append(float(np.mean(np.abs(stc[te_i] - spc[te_i]) <= hw_t)))
                    mpiws.append(float(np.mean(2.0 * hw_t)))
                    is90s.append(float(np.mean(interval_score_vec(stc[te_i], spc[te_i], hw_t))))
                    crpss.append(float(np.mean(gaussian_crps_vec(stc[te_i], spc[te_i], sig_t))))
                    qhats.append(qh)
                mo[str(m)] = {
                    "picp90_mean": round(float(np.mean(picps)), 4),
                    "picp90_sd": round(float(np.std(picps, ddof=0)), 4),
                    "mpiw90_mean": round(float(np.mean(mpiws)), 4),
                    "is90_mean": round(float(np.mean(is90s)), 4),
                    "crps_mean": round(float(np.mean(crpss)), 4),
                    "q_hat_mean": round(float(np.mean(qhats)), 4),
                }
            ce_out["methods"][mlabel] = mo
        ln_comp_per_eval[ek] = ce_out

    ln_comp_summary: dict[str, Any] = {}
    for mlabel in ["LowRank_K64", "Diagonal"]:
        ln_comp_summary[mlabel] = {}
        for grp_name, grp_keys in [
            ("all14", list(dedup_tables.keys())),
            ("unseen_cell_7", [k for k in dedup_tables if k.startswith("unseen_cell_context::")]),
            ("double_ood_7", [k for k in dedup_tables if k.startswith("double_ood::")]),
        ]:
            ln_comp_summary[mlabel][grp_name] = {}
            for m in [0, 10, 20, 40]:
                ms = str(m)
                vals = [ln_comp_per_eval[k]["methods"][mlabel][ms] for k in grp_keys if ms in ln_comp_per_eval[k]["methods"][mlabel]]
                if not vals:
                    continue
                ln_comp_summary[mlabel][grp_name][ms] = {
                    "picp90": round(float(np.mean([v["picp90_mean"] for v in vals])), 4),
                    "picp90_sd": round(float(np.mean([v["picp90_sd"] for v in vals])), 4),
                    "mpiw90": round(float(np.mean([v["mpiw90_mean"] for v in vals])), 4),
                    "is90": round(float(np.mean([v["is90_mean"] for v in vals])), 4),
                    "crps": round(float(np.mean([v["crps_mean"] for v in vals])), 4),
                    "q_hat": round(float(np.mean([v["q_hat_mean"] for v in vals])), 4),
                }

    # --- A3-2: Gene-Level Pilot Conformal on SciPlex3 & OP3 (parallel across 4 splits) ---
    gene_summary: dict[str, Any] = {}
    ds_cfgs = [
        ("sciplex3", "unseen_cell_context", "sm_name", "cell_type", "replicate", budgets, n_repeats_gene),
        ("sciplex3", "double_ood", "sm_name", "cell_type", "replicate", budgets, n_repeats_gene),
        ("op3", "unseen_cell_context", "sm_name", "cell_type_orig", "donor_id", budgets, n_repeats_gene),
        ("op3", "double_ood", "sm_name", "cell_type_orig", "donor_id", budgets, n_repeats_gene),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_gene_conformal_one, cfg) for cfg in ds_cfgs]
        for fu in as_completed(futs):
            gk, gv = fu.result()
            gene_summary[gk] = gv

    elapsed = round(time.time() - t0, 2)
    print(f"  [A3] Done in {elapsed}s", flush=True)
    return {
        "quantile_rule": "exact_order_statistic_ceil((n+1)*(1-alpha))",
        "budgets_pilot_compounds": budgets,
        "n_repeats_ln": n_repeats_ln,
        "n_repeats_gene_per_seed": n_repeats_gene,
        "ln_pathway_summary": ln_summary,
        "ln_pathway_compound_level_summary": ln_comp_summary,
        "ln_pathway_per_eval": ln_per_eval,
        "gene_level_summary": gene_summary,
        "elapsed_sec": elapsed,
    }


def audit_a4_patient_de_full() -> dict[str, Any]:
    """Complete patient-level DE on GSE294965: Welch t-test + BH-FDR and Mann-Whitney U + BH-FDR
    for both SLE vs Control (19 vs 6 = 25 patients) and SLE vs ANCA (19 vs 32/29 patients)."""
    print("=== [A4] Complete Patient-Level DE Audit (Welch + Mann-Whitney + BH-FDR) ===", flush=True)
    t0 = time.time()
    h5_path = BASE / "data/ln_gse294965/GSE294965_processed_data.h5ad"
    with h5py.File(h5_path, "r") as f:
        def read_cat(name: str) -> tuple[np.ndarray, np.ndarray]:
            g = f["obs"][name]
            cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
            codes = g["codes"][:]
            return cats, codes

        pat_cats, pat_codes = read_cat("Patient_Sample_ID")
        dis_cats, dis_codes = read_cat("Disease")
        ct_cats, ct_codes = read_cat("celltype_l1")

        # Glomerular / periglomerular flags
        obs_keys = set(f["obs"].keys())
        is_glom = np.zeros(len(pat_codes), dtype=bool)
        for col in ["is_in_glom", "is_in_periglom"]:
            if col in obs_keys:
                ds = f["obs"][col]
                if isinstance(ds, h5py.Group) and "categories" in ds:
                    c2, k2 = read_cat(col)
                    true_c = {i for i, v in enumerate(c2) if str(v).lower() in {"true", "1", "yes"}}
                    is_glom |= np.isin(k2, list(true_c))
                else:
                    arr = ds[:]
                    if arr.dtype.kind in {"b", "i", "u", "f"}:
                        is_glom |= arr.astype(bool)
                    else:
                        is_glom |= np.array([str(x).lower() in {"true", "1", "b'true'"} for x in arr])

        var_g = f["var"]
        if "_index" in var_g:
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g["_index"][:]]
        else:
            k0 = [k for k in var_g.keys() if "gene" in k.lower() or "name" in k.lower()][0]
            x_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in var_g[k0][:]]

        pat_dis = {}
        for p_i in range(len(pat_cats)):
            m = pat_codes == p_i
            if np.any(m):
                pat_dis[pat_cats[p_i]] = dis_cats[np.unique(dis_codes[m])[0]]
        pat_dis_arr = np.array([pat_dis.get(p, "UNK") for p in pat_cats])

        mye_codes = {i for i, c in enumerate(ct_cats) if c in {"MAC", "MDC", "Mono", "cDC", "pDC", "cycMNP"}}
        b_codes = {i for i, c in enumerate(ct_cats) if c in {"B", "PL"}}
        is_mye = np.isin(ct_codes, list(mye_codes))
        is_mye_glom = is_mye & is_glom
        is_b = np.isin(ct_codes, list(b_codes))

        n_pat, n_xg = len(pat_cats), len(x_genes)
        sums = {k: np.zeros((n_pat, n_xg), dtype=np.float64) for k in ["Myeloid_SLE", "Myeloid_GlomNiche_SLE", "B_Plasma_SLE"]}
        cnts = {k: np.zeros(n_pat, dtype=np.int64) for k in sums}
        masks = {"Myeloid_SLE": is_mye, "Myeloid_GlomNiche_SLE": is_mye_glom, "B_Plasma_SLE": is_b}

        X_grp = f["X"]
        n_cells = len(pat_codes)
        chunk = 100000
        from scipy.sparse import csr_matrix
        if isinstance(X_grp, h5py.Group) and "indptr" in X_grp:
            indptr = X_grp["indptr"][:]
            indices_ds = X_grp["indices"]
            data_ds = X_grp["data"]
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                p0, p1 = int(indptr[s]), int(indptr[e])
                mat = csr_matrix((data_ds[p0:p1], indices_ds[p0:p1], indptr[s : e + 1] - p0), shape=(e - s, n_xg))
                pc = pat_codes[s:e]
                for k, mk in masks.items():
                    idx_loc = np.where(mk[s:e])[0]
                    if len(idx_loc) > 0:
                        np.add.at(sums[k], pc[idx_loc], mat[idx_loc].toarray())
                        np.add.at(cnts[k], pc[idx_loc], 1)
        else:
            for s in range(0, n_cells, chunk):
                e = min(n_cells, s + chunk)
                mat = np.asarray(X_grp[s:e], dtype=np.float64)
                pc = pat_codes[s:e]
                for k, mk in masks.items():
                    idx_loc = np.where(mk[s:e])[0]
                    if len(idx_loc) > 0:
                        np.add.at(sums[k], pc[idx_loc], mat[idx_loc])
                        np.add.at(cnts[k], pc[idx_loc], 1)

    key_genes = ["STAT1", "C1QB", "C1QC", "OAS3", "CD38", "LYZ", "TIMP1", "CCR2"]
    g_to_i = {g: i for i, g in enumerate(x_genes)}
    out: dict[str, Any] = {"n_genes_xenium": n_xg, "niches": {}}

    for niche in ["Myeloid_SLE", "Myeloid_GlomNiche_SLE", "B_Plasma_SLE"]:
        tot = np.maximum(sums[niche].sum(axis=1, keepdims=True), 1.0)
        expr = np.log1p(sums[niche] / tot * 10000.0)
        c = cnts[niche]
        i_sle = np.where((pat_dis_arr == "SLE") & (c >= 20))[0]
        i_ctrl = np.where((pat_dis_arr == "Cntrl") & (c >= 20))[0]
        i_anca = np.where((pat_dis_arr == "ANCA") & (c >= 20))[0]

        def run_contrast(ia: np.ndarray, ib: np.ndarray) -> dict[str, Any]:
            xa, xb = expr[ia], expr[ib]
            diff = xa.mean(axis=0) - xb.mean(axis=0)
            p_w = np.ones(n_xg, dtype=np.float64)
            p_m = np.ones(n_xg, dtype=np.float64)
            for j in range(n_xg):
                _, pw = stats.ttest_ind(xa[:, j], xb[:, j], equal_var=False)
                p_w[j] = 1.0 if np.isnan(pw) else float(pw)
                _, pm = stats.mannwhitneyu(xa[:, j], xb[:, j], alternative="two-sided")
                p_m[j] = 1.0 if np.isnan(pm) else float(pm)
            fdr_w = np.array(bh_fdr(p_w.tolist()), dtype=np.float64)
            fdr_m = np.array(bh_fdr(p_m.tolist()), dtype=np.float64)
            kg = {}
            for g in key_genes:
                if g in g_to_i:
                    j = g_to_i[g]
                    kg[g] = {
                        "diff": round(float(diff[j]), 4),
                        "welch_p": float(p_w[j]),
                        "welch_fdr": float(fdr_w[j]),
                        "mwu_p": float(p_m[j]),
                        "mwu_fdr": float(fdr_m[j]),
                    }
            return {
                "n_a": int(len(ia)),
                "n_b": int(len(ib)),
                "n_welch_fdr05": int(np.sum(fdr_w < 0.05)),
                "n_mwu_fdr05": int(np.sum(fdr_m < 0.05)),
                "n_both_fdr05": int(np.sum((fdr_w < 0.05) & (fdr_m < 0.05))),
                "key_genes": kg,
            }

        out["niches"][niche] = {
            "sle_vs_ctrl": run_contrast(i_sle, i_ctrl),
            "sle_vs_anca": run_contrast(i_sle, i_anca),
        }
    out["elapsed_sec"] = round(time.time() - t0, 2)
    print(f"  [A4] Done in {out['elapsed_sec']}s", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dedup_tables, _ = build_dedup_ln_tables()

    a1_path = OUT_DIR / "a1_s7_dedup_bootstrap_25k.json"
    if a1_path.exists():
        print("=== [A1] Already exists, loading cached JSON ===", flush=True)
        a1 = json.loads(a1_path.read_text())
    else:
        a1 = audit_a1_s7_dedup_bootstrap(dedup_tables, n_boot=25000)
        a1_path.write_text(json.dumps(a1, indent=2))

    a2_path = OUT_DIR / "a2_patient_bootstrap_ranking.json"
    if a2_path.exists():
        print("=== [A2] Already exists, loading cached JSON ===", flush=True)
        a2 = json.loads(a2_path.read_text())
    else:
        a2 = audit_a2_patient_bootstrap_ranking(n_boot=1000)
        a2_path.write_text(json.dumps(a2, indent=2))

    a3 = audit_a3_pilot_conformal_recalibration(dedup_tables, n_repeats_ln=200, n_repeats_gene=30)
    (OUT_DIR / "a3_pilot_conformal_recalibration.json").write_text(json.dumps(a3, indent=2))

    a4 = audit_a4_patient_de_full()
    (OUT_DIR / "a4_patient_level_de_full.json").write_text(json.dumps(a4, indent=2))

    print("\n================ ROUTE A FIXED CONFORMAL & PATIENT DE SUMMARY ================", flush=True)
    print("A3 LN Pathway (LowRank_K64 all14):", json.dumps(a3["ln_pathway_summary"]["LowRank_K64"]["all14"], indent=2))
    print("A3 LN Pathway (LowRank_K64 unseen_cell_7):", json.dumps(a3["ln_pathway_summary"]["LowRank_K64"]["unseen_cell_7"], indent=2))
    print("A3 LN Pathway (LowRank_K64 double_ood_7):", json.dumps(a3["ln_pathway_summary"]["LowRank_K64"]["double_ood_7"], indent=2))
    print("A3 Compound-Level LN (LowRank_K64 all14):", json.dumps(a3["ln_pathway_compound_level_summary"]["LowRank_K64"]["all14"], indent=2))
    print("A3 Gene-level SciPlex3 unseen_cell:", json.dumps(a3["gene_level_summary"]["sciplex3::unseen_cell_context"], indent=2))
    print("A4 Patient DE:", json.dumps(a4["niches"], indent=2)[:1500])
    print(f"ROUTE_A_FIXES_ALL_DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
