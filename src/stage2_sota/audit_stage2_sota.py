#!/usr/bin/env python3
"""Stage 2 Unified Statistical Audit: ShiftGuard vs All Official Stage 2 SOTA Models.

Computes 3-seed means/SDs across OP3 & SciPlex3 x 3 frozen OOD splits, plus
Stage 4.0-consistent paired bootstrap (B=25,000, deduplicated unique-condition +
compound-clustered) with Global BH-FDR & Holm multiplicity control against
`routeA_final_full` (ShiftGuard).
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))

from common_features import get_split_masks  # noqa: E402
from evaluate import evaluate_npz  # noqa: E402

STAGE2_MODELS = [
    "chemcpa_official",
    "cmonge_official",
    "pertdiff_official",
    "cellflow_official",
    "state_official",
    "map_official",
]
DATASETS = ["op3", "sciplex3"]
SPLITS = ["drug_scaffold_split", "unseen_cell_context", "double_ood"]
SEEDS = [42, 123, 2026]
METRICS = [
    ("mrrmse", "prediction_metrics", "mrrmse"),
    ("top20_r", "prediction_metrics", "delta_pearson_top20_deg"),
    ("rho", "uncertainty_metrics", "error_uncertainty_spearman"),
    ("aurc", "uncertainty_metrics", "selective_prediction_aurc"),
    ("r70", "uncertainty_metrics", "risk_at_cov_70"),
    ("picp90", "uncertainty_metrics", "picp_90"),
    ("is90", "uncertainty_metrics", "winkler_interval_score_90"),
    ("crps", "uncertainty_metrics", "crps_gaussian"),
    ("ece", "uncertainty_metrics", "ece_gaussian"),
]
PAIR_METRICS = ["rmse", "is90", "crps", "aurc", "r70"]


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, pvals[idx] * m / (rank + 1))
        running = min(running, val)
        adj[idx] = running
    return adj


def per_sample_losses(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path)
    yt = d["y_true"].astype(np.float64)
    mu = d["y_pred_mean"].astype(np.float64)
    sd = np.maximum(d["y_pred_std"].astype(np.float64), 1e-6)
    err = yt - mu
    rmse = np.sqrt(np.mean(err**2, axis=1))
    z90 = 1.6448536269514722
    half = z90 * sd
    is90 = np.mean(2.0 * half + 20.0 * np.maximum(np.abs(err) - half, 0.0), axis=1)
    # Closed-form Gaussian CRPS
    z = err / sd
    from scipy.special import erf

    phi = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    crps = np.mean(sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi)), axis=1)
    unc = np.sqrt(np.mean(sd**2, axis=1))
    return rmse, is90, crps, unc


def selective_aurc_r70(rmse: np.ndarray, unc: np.ndarray) -> tuple[float, float]:
    order = np.argsort(unc)
    s_err = rmse[order]
    n = len(s_err)
    cum = np.cumsum(s_err) / np.arange(1, n + 1)
    aurc = float(np.mean(cum))
    k70 = max(1, int(round(0.70 * n)))
    r70 = float(cum[k70 - 1])
    return aurc, r70


def paired_bootstrap_diff(
    a_vals: np.ndarray, b_vals: np.ndarray, B: int = 25000, seed: int = 2026
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(a_vals)
    diff = a_vals - b_vals
    obs = float(np.mean(diff))
    idx = rng.integers(0, n, size=(B, n))
    boot = np.mean(diff[idx], axis=1)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    # Two-sided bootstrap p-value
    p_pos = float((np.sum(boot >= 0.0) + 1) / (B + 1))
    p_neg = float((np.sum(boot <= 0.0) + 1) / (B + 1))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return obs, lo, hi, pval


def paired_bootstrap_selective(
    r_a: np.ndarray, u_a: np.ndarray, r_b: np.ndarray, u_b: np.ndarray, B: int = 10000, seed: int = 2026
) -> dict[str, tuple[float, float, float, float]]:
    rng = np.random.default_rng(seed)
    n = len(r_a)
    aurc_a, r70_a = selective_aurc_r70(r_a, u_a)
    aurc_b, r70_b = selective_aurc_r70(r_b, u_b)
    obs_aurc, obs_r70 = aurc_a - aurc_b, r70_a - r70_b
    b_aurc = np.empty(B, dtype=np.float64)
    b_r70 = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        aa, ra = selective_aurc_r70(r_a[idx], u_a[idx])
        ab, rb = selective_aurc_r70(r_b[idx], u_b[idx])
        b_aurc[b] = aa - ab
        b_r70[b] = ra - rb
    out = {}
    for name, obs, arr in [("aurc", obs_aurc, b_aurc), ("r70", obs_r70, b_r70)]:
        lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        p_pos = float((np.sum(arr >= 0.0) + 1) / (B + 1))
        p_neg = float((np.sum(arr <= 0.0) + 1) / (B + 1))
        out[name] = (obs, lo, hi, min(1.0, 2.0 * min(p_pos, p_neg)))
    return out


def find_shiftguard_npz(ds: str, sp: str, seed: int) -> Path:
    cands = [
        BASE / "results" / f"stage1_final_{ds}" / "preds" / f"{ds}_{sp}_seed{seed}_routeA_final_full.npz",
        BASE / "results" / f"stage1_route_a_final_{ds}" / "preds" / f"routeA_final_full_{ds}_{sp}_seed{seed}.npz",
        BASE / "results" / "stage1_route_a_final" / ds / "preds" / f"routeA_final_full_{ds}_{sp}_seed{seed}.npz",
    ]
    for p in cands:
        if p.exists():
            return p
    for pat in (f"{ds}_{sp}_seed{seed}_routeA_final_full.npz", f"routeA_final_full_{ds}_{sp}_seed{seed}.npz"):
        hits = list((BASE / "results").rglob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Missing ShiftGuard npz for {ds}/{sp}/seed{seed}")


def main() -> None:
    out_dir = BASE / "results" / "stage2_sota"
    summary_table: dict[str, Any] = {}
    pair_tests: list[dict[str, Any]] = []

    for ds in DATASETS:
        proc = BASE / "data" / "processed" / ds
        meta = pd.read_csv(proc / ("op3_donor_meta.csv" if ds == "op3" else "sciplex3_rep_meta.csv"))
        cell_col, donor_col = ("cell_type_orig", "donor_id") if ds == "op3" else ("cell_type", "replicate")
        summary_table[ds] = {}

        for sp in SPLITS:
            summary_table[ds][sp] = {}
            for model in ["routeA_final_full"] + STAGE2_MODELS:
                seed_vals: dict[str, list[float]] = {k: [] for k, _, _ in METRICS}
                ok_seeds = []
                for seed in SEEDS:
                    if model == "routeA_final_full":
                        p = find_shiftguard_npz(ds, sp, seed)
                    else:
                        p = out_dir / model / ds / "preds" / f"{model}_{ds}_{sp}_seed{seed}.npz"
                    if not p.exists():
                        continue
                    m = evaluate_npz(p)
                    ok_seeds.append(seed)
                    for short, sec, key in METRICS:
                        seed_vals[short].append(float(m[sec][key]))
                if ok_seeds:
                    summary_table[ds][sp][model] = {
                        "n_seeds": len(ok_seeds),
                        **{
                            short: {
                                "mean": round(float(np.mean(vals)), 5),
                                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
                            }
                            for short, vals in seed_vals.items()
                        },
                    }

            # Paired deduplicated unique-condition bootstrap: ShiftGuard vs each available Stage 2 model
            for model in STAGE2_MODELS:
                sg_rows, b_rows, keys = [], [], []
                complete = True
                for seed in SEEDS:
                    p_sg = find_shiftguard_npz(ds, sp, seed)
                    p_b = out_dir / model / ds / "preds" / f"{model}_{ds}_{sp}_seed{seed}.npz"
                    if not p_b.exists():
                        complete = False
                        break
                    split_cfg = json.loads((proc / "splits" / f"{ds}_{sp}_seed{seed}.json").read_text())
                    _, _, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
                    te_idx = np.where(te_m)[0]
                    r_sg, i_sg, c_sg, u_sg = per_sample_losses(p_sg)
                    r_b, i_b, c_b, u_b = per_sample_losses(p_b)
                    for j, row_id in enumerate(te_idx):
                        keys.append(int(row_id))
                        sg_rows.append((r_sg[j], i_sg[j], c_sg[j], u_sg[j]))
                        b_rows.append((r_b[j], i_b[j], c_b[j], u_b[j]))
                if not complete or not keys:
                    continue

                df_sg = pd.DataFrame(sg_rows, columns=["rmse", "is90", "crps", "unc"])
                df_sg["row_id"] = keys
                df_b = pd.DataFrame(b_rows, columns=["rmse", "is90", "crps", "unc"])
                df_b["row_id"] = keys
                g_sg = df_sg.groupby("row_id", sort=True).mean()
                g_b = df_b.groupby("row_id", sort=True).mean()

                for mname in ["rmse", "is90", "crps"]:
                    obs, lo, hi, pval = paired_bootstrap_diff(g_sg[mname].to_numpy(), g_b[mname].to_numpy())
                    pair_tests.append(
                        {
                            "dataset": ds,
                            "split": sp,
                            "baseline": model,
                            "metric": mname,
                            "n_unique": len(g_sg),
                            "diff_sg_minus_base": round(obs, 6),
                            "ci95": [round(lo, 6), round(hi, 6)],
                            "p_raw": round(pval, 6),
                        }
                    )
                sel = paired_bootstrap_selective(
                    g_sg["rmse"].to_numpy(), g_sg["unc"].to_numpy(), g_b["rmse"].to_numpy(), g_b["unc"].to_numpy()
                )
                for mname, (obs, lo, hi, pval) in sel.items():
                    pair_tests.append(
                        {
                            "dataset": ds,
                            "split": sp,
                            "baseline": model,
                            "metric": mname,
                            "n_unique": len(g_sg),
                            "diff_sg_minus_base": round(obs, 6),
                            "ci95": [round(lo, 6), round(hi, 6)],
                            "p_raw": round(pval, 6),
                        }
                    )

    if pair_tests:
        pvals = np.array([t["p_raw"] for t in pair_tests], dtype=np.float64)
        p_bh = bh_adjust(pvals)
        p_holm = holm_adjust(pvals)
        for t, q_bh, q_holm in zip(pair_tests, p_bh, p_holm):
            t["q_bh"] = round(float(q_bh), 6)
            t["q_holm"] = round(float(q_holm), 6)
            t["sig_bh_win"] = bool(q_bh < 0.05 and t["diff_sg_minus_base"] < 0.0)
            t["sig_bh_loss"] = bool(q_bh < 0.05 and t["diff_sg_minus_base"] > 0.0)
            t["sig_holm_win"] = bool(q_holm < 0.05 and t["diff_sg_minus_base"] < 0.0)

    bundle = {
        "summary_table": summary_table,
        "paired_tests": pair_tests,
        "counts": {
            "total_tests": len(pair_tests),
            "bh_wins": sum(t["sig_bh_win"] for t in pair_tests),
            "bh_losses": sum(t["sig_bh_loss"] for t in pair_tests),
            "holm_wins": sum(t["sig_holm_win"] for t in pair_tests),
        },
    }
    out_json = out_dir / "stage2_sota_audit.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"STAGE2_AUDIT_DONE | saved {out_json} | counts={bundle['counts']}", flush=True)


if __name__ == "__main__":
    main()
