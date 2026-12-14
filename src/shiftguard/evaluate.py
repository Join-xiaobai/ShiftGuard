#!/usr/bin/env python3
"""Unified prediction, interval-efficiency, and OOD selective-prediction evaluator.

All baselines (No-change, Mean, Ridge, Deep Ensemble, CMonge, PertDiff-20, MAP-KG, Zo-1)
and proposed Risk-Controlled models export predictions in a shared .npz schema:
  - y_true: float32 (N_cond, N_genes) — true delta expression (treated - control)
  - y_pred_mean: float32 (N_cond, N_genes) — predicted delta expression
  - y_pred_std: optional float32 (N_cond, N_genes) — predictive std per gene
  - is_ood: optional bool/int (N_cond,) — 1 for OOD, 0 for ID

Metrics computed:
  - Prediction: MRRMSE, median RMSE, MAE, Delta-Pearson (all, Top20 DEG, Top50 DEG), Top20 dir acc
  - Selective prediction: Error-Uncertainty Spearman rho, AURC, Risk@{50, 70, 80, 90, 100}% coverage
  - Interval calibration & efficiency (strictly proper rules preventing wide-interval gaming):
      PICP-90, PICP-95, MPIW-90, Winkler Interval Score (alpha=0.10), Gaussian CRPS, ECE, NLL
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def safe_pearson(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if np.std(vec_a) < 1e-12 or np.std(vec_b) < 1e-12:
        return 0.0
    val = float(np.corrcoef(vec_a, vec_b)[0, 1])
    return 0.0 if math.isnan(val) else val


def compute_prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    n_cond, n_genes = y_true.shape
    rmses = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=1))
    maes = np.mean(np.abs(y_true - y_pred), axis=1)

    pearson_all = []
    pearson_top20 = []
    pearson_top50 = []
    dir_acc_top20 = []

    k20 = min(20, n_genes)
    k50 = min(50, n_genes)

    for idx in range(n_cond):
        yt = y_true[idx]
        yp = y_pred[idx]
        pearson_all.append(safe_pearson(yt, yp))

        order = np.argsort(np.abs(yt))[::-1]
        top20 = order[:k20]
        top50 = order[:k50]
        pearson_top20.append(safe_pearson(yt[top20], yp[top20]))
        pearson_top50.append(safe_pearson(yt[top50], yp[top50]))
        dir_acc_top20.append(float(np.mean(np.sign(yt[top20]) == np.sign(yp[top20]))))

    return {
        "n_conditions": int(n_cond),
        "n_genes": int(n_genes),
        "mrrmse": float(np.mean(rmses)),
        "rmse_median": float(np.median(rmses)),
        "mae_mean": float(np.mean(maes)),
        "delta_pearson_all": float(np.mean(pearson_all)),
        "delta_pearson_top20_deg": float(np.mean(pearson_top20)),
        "delta_pearson_top50_deg": float(np.mean(pearson_top50)),
        "top20_deg_direction_acc": float(np.mean(dir_acc_top20)),
    }


def compute_selective_prediction_aurc(
    condition_errors: np.ndarray,
    condition_uncertainty: np.ndarray,
) -> dict[str, float]:
    """Compute Area Under Risk-Coverage Curve (AURC) and selective risk at fixed coverages."""
    order = np.argsort(condition_uncertainty)
    sorted_err = condition_errors[order]
    n_items = len(sorted_err)
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n_items + 1, dtype=np.float64)
    coverages = np.arange(1, n_items + 1, dtype=np.float64) / n_items
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aurc = float(trapz_fn(cum_risk, coverages) + cum_risk[0] * coverages[0])

    def risk_at(cov: float) -> float:
        k = max(1, int(round(cov * n_items)))
        return float(np.mean(sorted_err[:k]))

    return {
        "selective_prediction_aurc": aurc,
        "risk_at_cov_50": risk_at(0.50),
        "risk_at_cov_70": risk_at(0.70),
        "risk_at_cov_80": risk_at(0.80),
        "risk_at_cov_90": risk_at(0.90),
        "risk_at_cov_100": float(np.mean(sorted_err)),
    }


def compute_gaussian_crps(y_true: np.ndarray, y_pred: np.ndarray, std_safe: np.ndarray) -> float:
    """Closed-form strictly proper CRPS for Gaussian N(y_pred, std_safe^2) (lower is better)."""
    z = (y_true - y_pred) / std_safe
    pdf = stats.norm.pdf(z)
    cdf = stats.norm.cdf(z)
    crps = std_safe * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def compute_winkler_interval_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    std_safe: np.ndarray,
    alpha: float = 0.10,
) -> tuple[float, float]:
    """Compute Mean Prediction Interval Width (MPIW) & Winkler Interval Score at (1-alpha) level."""
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    half_w = z * std_safe
    lower = y_pred - half_w
    upper = y_pred + half_w
    width = 2.0 * half_w
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(width)), float(np.mean(score))


def compute_uncertainty_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    is_ood: np.ndarray | None = None,
) -> dict[str, float]:
    eps = 1e-6
    std_safe = np.maximum(y_std, eps)
    abs_err = np.abs(y_true - y_pred)

    cond_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=1))
    cond_unc = np.sqrt(np.mean(std_safe**2, axis=1))

    if np.std(cond_unc) < 1e-12 or np.std(cond_rmse) < 1e-12:
        rho, pval = 0.0, 1.0
    else:
        rho, pval = stats.spearmanr(cond_unc, cond_rmse)
        rho = 0.0 if math.isnan(float(rho)) else float(rho)
        pval = 1.0 if math.isnan(float(pval)) else float(pval)

    z90 = 1.6448536269514722
    z95 = 1.959963984540054
    picp_90 = float(np.mean(abs_err <= z90 * std_safe))
    picp_95 = float(np.mean(abs_err <= z95 * std_safe))

    mpiw_90, interval_score_90 = compute_winkler_interval_score(y_true, y_pred, std_safe, alpha=0.10)
    crps = compute_gaussian_crps(y_true, y_pred, std_safe)

    quantiles = np.linspace(0.1, 0.9, 9)
    cal_diffs = []
    for q in quantiles:
        z_q = float(stats.norm.ppf(0.5 + q / 2.0))
        emp = float(np.mean(abs_err <= z_q * std_safe))
        cal_diffs.append(abs(emp - q))
    ece_gaussian = float(np.mean(cal_diffs))

    nll = float(0.5 * np.mean(np.log(2.0 * np.pi * (std_safe**2)) + ((y_true - y_pred) ** 2) / (std_safe**2)))

    out: dict[str, float] = {
        "error_uncertainty_spearman": rho,
        "error_uncertainty_pvalue": pval,
        "picp_90": picp_90,
        "picp_95": picp_95,
        "mpiw_90": mpiw_90,
        "winkler_interval_score_90": interval_score_90,
        "crps_gaussian": crps,
        "ece_gaussian": ece_gaussian,
        "gaussian_nll": nll,
    }
    out.update(compute_selective_prediction_aurc(cond_rmse, cond_unc))

    if is_ood is not None:
        ood_bin = np.asarray(is_ood).astype(int)
        if len(np.unique(ood_bin)) == 2:
            out["ood_detection_auroc"] = float(roc_auc_score(ood_bin, cond_unc))

    return out


def evaluate_npz(npz_path: Path) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    y_true = np.asarray(data["y_true"], dtype=np.float64)
    y_pred = np.asarray(data["y_pred_mean"], dtype=np.float64)

    result: dict[str, Any] = {
        "prediction_file": str(npz_path),
        "prediction_metrics": compute_prediction_metrics(y_true, y_pred),
    }

    if "y_pred_std" in data and data["y_pred_std"].size > 0:
        y_std = np.asarray(data["y_pred_std"], dtype=np.float64)
        is_ood = data["is_ood"] if "is_ood" in data else None
        result["uncertainty_metrics"] = compute_uncertainty_metrics(y_true, y_pred, y_std, is_ood)
    else:
        result["uncertainty_metrics"] = None

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate standardized .npz perturbation predictions.")
    parser.add_argument("--pred-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    summary = evaluate_npz(args.pred_npz)
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
