#!/usr/bin/env python3
"""Unified P0-2 / P0-3 Statistical Audit (CPU-only, zero model retraining).

Unifies BOTH:
  - Track A: 300 Core Baseline & Heuristic tests (10 competitors x 6 splits x 5 metrics)
  - Track B: 180 Official Stage 2 SOTA tests (6 official SOTA x 6 splits x 5 metrics)

under the exact same five primary metrics:
    ['rmse', 'aurc', 'risk_at_70', 'is90', 'crps']

using identical:
  1. Multi-seed deduplication (mean per unique biological condition row before resampling)
  2. Exact B=25,000 paired bootstrap (deduplicated condition-level AND compound-clustered)
     with exact O(N) weighted AURC and Risk@70% recomputed inside every bootstrap replicate
  3. Exact paired two-sided Wilcoxon signed-rank test on condition-level & cluster-mean
     point-wise metrics (rmse, is90, crps -> 180 core / 108 official SOTA tests)
  4. Multiplicity control: Raw 95% CI, Per-Family Holm, Global BH-FDR (q<0.05), Global Holm (alpha=0.05)

Exports JSON summary + complete 300-row and 180-row CSV audit index tables.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from common_features import get_split_masks


CORE_COMPETITORS = [
    "zo1_retrieval_relhead",
    "zo1_relhead_on_deepens",
    "deep_ensemble",
    "map_kg",
    "pertdiff",
    "cmonge",
    "ridge",
    "mean",
    "heuristic_pred_norm",
    "heuristic_knn_joint",
]

OFFICIAL_SOTA_COMPETITORS = [
    "state_official",
    "chemcpa_official",
    "pertdiff_official",
    "cmonge_official",
    "cellflow_official",
    "map_official",
]

UNIFIED_METRICS = ["rmse", "aurc", "risk_at_70", "is90", "crps"]
POINTWISE_METRICS = ["rmse", "is90", "crps"]


def per_condition_metrics(npz_path: Path) -> dict[str, np.ndarray]:
    arr = np.load(npz_path)
    yt = np.asarray(arr["y_true"], dtype=np.float64)
    yp = np.asarray(arr["y_pred_mean"], dtype=np.float64)
    ys = np.maximum(np.asarray(arr["y_pred_std"], dtype=np.float64), 1e-6)
    err = yt - yp
    cond_rmse = np.sqrt(np.mean(err**2, axis=1))
    z90 = 1.6448536269514722
    half_w = z90 * ys
    is90 = np.mean(2.0 * half_w + 20.0 * np.maximum(np.abs(err) - half_w, 0.0), axis=1)
    z = err / ys
    crps = np.mean(
        ys * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / math.sqrt(math.pi)),
        axis=1,
    )
    cond_unc = np.sqrt(np.mean(ys**2, axis=1))
    return {"rmse": cond_rmse, "is90": is90, "crps": crps, "unc": cond_unc}


def find_core_npz(search_dirs: list[Path], prefix: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for pdir in search_dirs:
        if not pdir.exists():
            continue
        for p in sorted(pdir.glob(f"{prefix}*.npz")):
            found[p.stem[len(prefix) :]] = p
    return found


def two_sided_mc_p(diffs: np.ndarray) -> float:
    b = len(diffs)
    k_pos = int(np.sum(diffs >= 0.0))
    k_neg = int(np.sum(diffs <= 0.0))
    return float(min(1.0, (2 * min(k_pos, k_neg) + 1) / (b + 1)))


def summarize_boot_diffs(obs: float, diffs: np.ndarray) -> dict[str, float]:
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": round(float(obs), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "p_two_sided": float(two_sided_mc_p(diffs)),
        "p_boot_better": round(float(np.mean(diffs < 0.0)), 6),
    }


def make_harmonic_table(max_n: int) -> np.ndarray:
    h = np.zeros(max_n + 1, dtype=np.float64)
    h[1:] = np.cumsum(1.0 / np.arange(1, max_n + 1, dtype=np.float64))
    return h


def exact_weighted_aurc(sorted_err: np.ndarray, w_sorted: np.ndarray, n_tot: int, h_tab: np.ndarray) -> float:
    """Exact O(N) AURC for a bootstrap replicate with integer multiplicity weights w_sorted."""
    c_cur = np.cumsum(w_sorted)
    c_prev = c_cur - w_sorted
    s_cur = np.cumsum(sorted_err * w_sorted)
    s_prev = s_cur - sorted_err * w_sorted
    nz = w_sorted > 0
    cp = c_prev[nz]
    cc = c_cur[nz]
    sp = s_prev[nz]
    ew = sorted_err[nz]
    ww = w_sorted[nz]
    val = np.sum((sp - cp * ew) * (h_tab[cc] - h_tab[cp]) + ww * ew)
    return float(val / n_tot)


def exact_weighted_risk(sorted_err: np.ndarray, w_sorted: np.ndarray, cov: float, n_tot: int) -> float:
    k = max(1, int(round(cov * n_tot)))
    csum = np.cumsum(w_sorted)
    idx_cut = int(np.searchsorted(csum, k, side="left"))
    prev_cnt = int(csum[idx_cut - 1]) if idx_cut > 0 else 0
    rem = k - prev_cnt
    total = float(np.dot(sorted_err[:idx_cut], w_sorted[:idx_cut]) + sorted_err[idx_cut] * rem)
    return total / k


def paired_boot_dedup_all5(
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Run paired bootstrap on all 5 unified metrics with shared RNG draw indices."""
    rng = np.random.default_rng(seed)
    n = len(a["rmse"])
    h_tab = make_harmonic_table(n + 10)

    d_rmse = a["rmse"] - b["rmse"]
    d_is90 = a["is90"] - b["is90"]
    d_crps = a["crps"] - b["crps"]
    obs_rmse = float(np.mean(d_rmse))
    obs_is90 = float(np.mean(d_is90))
    obs_crps = float(np.mean(d_crps))

    ord_a = np.argsort(a["unc"], kind="mergesort")
    ord_b = np.argsort(b["unc"], kind="mergesort")
    ra_s = a["rmse"][ord_a]
    rb_s = b["rmse"][ord_b]
    ones = np.ones(n, dtype=np.int64)
    obs_aurc = exact_weighted_aurc(ra_s, ones, n, h_tab) - exact_weighted_aurc(rb_s, ones, n, h_tab)
    obs_r70 = exact_weighted_risk(ra_s, ones, 0.70, n) - exact_weighted_risk(rb_s, ones, 0.70, n)

    b_rmse = np.empty(n_boot, dtype=np.float64)
    b_is90 = np.empty(n_boot, dtype=np.float64)
    b_crps = np.empty(n_boot, dtype=np.float64)
    b_aurc = np.empty(n_boot, dtype=np.float64)
    b_r70 = np.empty(n_boot, dtype=np.float64)

    for bi in range(n_boot):
        draw = rng.integers(0, n, size=n)
        cnt = np.bincount(draw, minlength=n)
        b_rmse[bi] = float(np.dot(cnt, d_rmse) / n)
        b_is90[bi] = float(np.dot(cnt, d_is90) / n)
        b_crps[bi] = float(np.dot(cnt, d_crps) / n)
        wa = cnt[ord_a]
        wb = cnt[ord_b]
        b_aurc[bi] = exact_weighted_aurc(ra_s, wa, n, h_tab) - exact_weighted_aurc(rb_s, wb, n, h_tab)
        b_r70[bi] = exact_weighted_risk(ra_s, wa, 0.70, n) - exact_weighted_risk(rb_s, wb, 0.70, n)

    out = {
        "rmse": summarize_boot_diffs(obs_rmse, b_rmse),
        "aurc": summarize_boot_diffs(obs_aurc, b_aurc),
        "risk_at_70": summarize_boot_diffs(obs_r70, b_r70),
        "is90": summarize_boot_diffs(obs_is90, b_is90),
        "crps": summarize_boot_diffs(obs_crps, b_crps),
    }
    for mname, delta in [("rmse", d_rmse), ("is90", d_is90), ("crps", d_crps)]:
        out[mname]["win_rate_unit"] = round(float(np.mean(delta < 0.0)), 4)
        try:
            if np.allclose(delta, 0.0):
                out[mname]["p_wilcoxon"] = 1.0
            else:
                _, pw = stats.wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
                out[mname]["p_wilcoxon"] = float(pw)
        except Exception:
            out[mname]["p_wilcoxon"] = float("nan")
    return out


def paired_boot_cluster_all5(
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    cluster_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Compound-clustered paired bootstrap for all 5 unified metrics."""
    rng = np.random.default_rng(seed)
    uniq_c, inv_c = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)
    n = len(a["rmse"])

    c_sizes = np.bincount(inv_c).astype(np.int64)
    max_possible_n = int(n_c * np.max(c_sizes)) + 16
    h_tab = make_harmonic_table(max_possible_n)

    d_rmse = np.bincount(inv_c, weights=(a["rmse"] - b["rmse"]))
    d_is90 = np.bincount(inv_c, weights=(a["is90"] - b["is90"]))
    d_crps = np.bincount(inv_c, weights=(a["crps"] - b["crps"]))

    obs_rmse = float(np.mean(a["rmse"] - b["rmse"]))
    obs_is90 = float(np.mean(a["is90"] - b["is90"]))
    obs_crps = float(np.mean(a["crps"] - b["crps"]))

    ord_a = np.argsort(a["unc"], kind="mergesort")
    ord_b = np.argsort(b["unc"], kind="mergesort")
    ra_s = a["rmse"][ord_a]
    rb_s = b["rmse"][ord_b]
    c_of_ord_a = inv_c[ord_a]
    c_of_ord_b = inv_c[ord_b]

    ones = np.ones(n, dtype=np.int64)
    obs_aurc = exact_weighted_aurc(ra_s, ones, n, h_tab) - exact_weighted_aurc(rb_s, ones, n, h_tab)
    obs_r70 = exact_weighted_risk(ra_s, ones, 0.70, n) - exact_weighted_risk(rb_s, ones, 0.70, n)

    b_rmse = np.empty(n_boot, dtype=np.float64)
    b_is90 = np.empty(n_boot, dtype=np.float64)
    b_crps = np.empty(n_boot, dtype=np.float64)
    b_aurc = np.empty(n_boot, dtype=np.float64)
    b_r70 = np.empty(n_boot, dtype=np.float64)

    for bi in range(n_boot):
        draw_c = rng.integers(0, n_c, size=n_c)
        cnt_c = np.bincount(draw_c, minlength=n_c)
        tot_n = int(np.dot(cnt_c, c_sizes))
        b_rmse[bi] = float(np.dot(cnt_c, d_rmse) / tot_n)
        b_is90[bi] = float(np.dot(cnt_c, d_is90) / tot_n)
        b_crps[bi] = float(np.dot(cnt_c, d_crps) / tot_n)
        wa = cnt_c[c_of_ord_a]
        wb = cnt_c[c_of_ord_b]
        b_aurc[bi] = exact_weighted_aurc(ra_s, wa, tot_n, h_tab) - exact_weighted_aurc(rb_s, wb, tot_n, h_tab)
        b_r70[bi] = exact_weighted_risk(ra_s, wa, 0.70, tot_n) - exact_weighted_risk(rb_s, wb, 0.70, tot_n)

    out = {
        "rmse": summarize_boot_diffs(obs_rmse, b_rmse),
        "aurc": summarize_boot_diffs(obs_aurc, b_aurc),
        "risk_at_70": summarize_boot_diffs(obs_r70, b_r70),
        "is90": summarize_boot_diffs(obs_is90, b_is90),
        "crps": summarize_boot_diffs(obs_crps, b_crps),
    }
    for mname, vec in [("rmse", d_rmse / c_sizes), ("is90", d_is90 / c_sizes), ("crps", d_crps / c_sizes)]:
        out[mname]["win_rate_cluster"] = round(float(np.mean(vec < 0.0)), 4)
        try:
            _, pw = stats.wilcoxon(vec, alternative="two-sided", zero_method="wilcox")
            out[mname]["p_wilcoxon_cluster"] = float(pw)
        except Exception:
            out[mname]["p_wilcoxon_cluster"] = float("nan")
    return out


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, float(pvals[idx]) * m / (rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def apply_mtc(records: list[dict[str, Any]], p_field: str = "p_two_sided") -> dict[str, Any]:
    n_total = len(records)
    p_all = np.array([r[p_field] for r in records], dtype=np.float64)
    p_holm_global = holm_adjust(p_all)
    p_bh_global = bh_adjust(p_all)

    fam_groups: dict[tuple[str, str, str], list[int]] = {}
    for i, r in enumerate(records):
        fam_groups.setdefault((r["dataset"], r["split"], r["metric"]), []).append(i)
    p_holm_fam = np.empty(n_total, dtype=np.float64)
    for idxs in fam_groups.values():
        sub_adj = holm_adjust(np.array([p_all[i] for i in idxs], dtype=np.float64))
        for idx, val in zip(idxs, sub_adj):
            p_holm_fam[idx] = val

    for i, r in enumerate(records):
        r[f"{p_field}_holm_family"] = float(p_holm_fam[i])
        r[f"{p_field}_holm_global"] = float(p_holm_global[i])
        r[f"{p_field}_bh_global"] = float(p_bh_global[i])

    def tally(mask_fn) -> dict[str, Any]:
        out: dict[str, Any] = {
            "overall": {"wins": 0, "losses": 0, "ties": 0, "total": 0},
            "by_dataset": {},
            "by_split": {},
            "by_competitor": {},
            "by_metric": {},
        }
        for i, r in enumerate(records):
            sig = mask_fn(i, r)
            win = sig and (r["diff"] < 0.0)
            loss = sig and (r["diff"] > 0.0)
            for bucket in [
                out["overall"],
                out["by_dataset"].setdefault(r["dataset"], {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
                out["by_split"].setdefault(f"{r['dataset']}::{r['split']}", {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
                out["by_competitor"].setdefault(r["competitor"], {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
                out["by_metric"].setdefault(r["metric"], {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
            ]:
                bucket["total"] += 1
                if win:
                    bucket["wins"] += 1
                elif loss:
                    bucket["losses"] += 1
                else:
                    bucket["ties"] += 1
        return out

    return {
        "raw_ci95": tally(lambda i, r: (r["ci95_hi"] < 0.0) or (r["ci95_lo"] > 0.0)),
        "holm_family_alpha05": tally(lambda i, r: p_holm_fam[i] < 0.05),
        "bh_global_q05": tally(lambda i, r: p_bh_global[i] < 0.05),
        "holm_global_alpha05": tally(lambda i, r: p_holm_global[i] < 0.05),
    }


def write_index_csv(path: Path, dedup_recs: list[dict[str, Any]], clust_recs: list[dict[str, Any]]) -> None:
    cmap = {(r["dataset"], r["split"], r["competitor"], r["metric"]): r for r in clust_recs}
    fieldnames = [
        "index", "dataset", "split", "competitor", "metric",
        "n_unique_conditions", "n_compound_clusters",
        "diff_sg_minus_comp", "ci95_lo", "ci95_hi",
        "p_boot_two_sided", "q_bh_global", "p_holm_family", "p_holm_global",
        "bh_outcome", "holm_outcome",
        "cluster_ci95_lo", "cluster_ci95_hi", "cluster_p_two_sided", "cluster_q_bh_global", "cluster_p_holm_global",
        "p_wilcoxon",
    ]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for idx, r in enumerate(dedup_recs, 1):
            cr = cmap[(r["dataset"], r["split"], r["competitor"], r["metric"])]
            bh_sig = r["p_two_sided_bh_global"] < 0.05
            hm_sig = r["p_two_sided_holm_global"] < 0.05
            w.writerow({
                "index": idx,
                "dataset": r["dataset"],
                "split": r["split"],
                "competitor": r["competitor"],
                "metric": r["metric"],
                "n_unique_conditions": r["n_units"],
                "n_compound_clusters": cr["n_clusters"],
                "diff_sg_minus_comp": f"{r['diff']:.6f}",
                "ci95_lo": f"{r['ci95_lo']:.6f}",
                "ci95_hi": f"{r['ci95_hi']:.6f}",
                "p_boot_two_sided": f"{r['p_two_sided']:.6g}",
                "q_bh_global": f"{r['p_two_sided_bh_global']:.6g}",
                "p_holm_family": f"{r['p_two_sided_holm_family']:.6g}",
                "p_holm_global": f"{r['p_two_sided_holm_global']:.6g}",
                "bh_outcome": "WIN" if (bh_sig and r["diff"] < 0) else ("LOSS" if (bh_sig and r["diff"] > 0) else "TIE"),
                "holm_outcome": "WIN" if (hm_sig and r["diff"] < 0) else ("LOSS" if (hm_sig and r["diff"] > 0) else "TIE"),
                "cluster_ci95_lo": f"{cr['ci95_lo']:.6f}",
                "cluster_ci95_hi": f"{cr['ci95_hi']:.6f}",
                "cluster_p_two_sided": f"{cr['p_two_sided']:.6g}",
                "cluster_q_bh_global": f"{cr['p_two_sided_bh_global']:.6g}",
                "cluster_p_holm_global": f"{cr['p_two_sided_holm_global']:.6g}",
                "p_wilcoxon": f"{r['p_wilcoxon']:.6g}" if "p_wilcoxon" in r and not math.isnan(r["p_wilcoxon"]) else "",
            })


def _eval_one_pair(
    task: tuple[str, str, str, str, int, int, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, int, int]
) -> tuple[str, str, str, str, int, int, dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    track, ds, sp, comp, n_units, n_clusters, cand_d, comp_d, uniq_drugs, n_boot, seed_base = task
    dd = paired_boot_dedup_all5(cand_d, comp_d, n_boot, seed_base)
    cc = paired_boot_cluster_all5(cand_d, comp_d, uniq_drugs, n_boot, seed_base + 50000)
    return track, ds, sp, comp, n_units, n_clusters, dd, cc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=25000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--base-dir", type=str, default=os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    parser.add_argument("--out-dir", type=str, default=str(Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data")) / "results/unified_p0_audit"))
    args = parser.parse_args()

    t0 = time.time()
    base = Path(args.base_dir)
    res_root = base / "results"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cand = "routeA_final_full"
    seeds = [42, 123, 2026]
    splits = ["drug_scaffold_split", "unseen_cell_context", "double_ood"]

    unit_diagnostics: dict[str, Any] = {}
    tasks: list[tuple[str, str, str, str, int, int, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, int, int]] = []

    for ds_i, ds in enumerate(["op3", "sciplex3"]):
        proc = base / "data" / "processed" / ds
        if ds == "op3":
            meta = pd.read_csv(proc / "op3_donor_meta.csv")
            cell_col, donor_col = "cell_type_orig", "donor_id"
        else:
            meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
            cell_col, donor_col = "cell_type", "replicate"

        core_dirs = [
            res_root / f"week2_{ds}" / "preds",
            res_root / f"week3_{ds}" / "preds",
            res_root / f"week3_zo1_{ds}" / "preds",
            res_root / f"stage1_final_{ds}" / "preds",
        ]

        for sp_i, sp in enumerate(splits):
            per_model_rows: dict[str, dict[int, list[dict[str, float]]]] = {}
            seed_counts: dict[str, int] = {}
            all_row_occ: dict[int, int] = {}

            for seed in seeds:
                split_cfg = json.loads((proc / "splits" / f"{ds}_{sp}_seed{seed}.json").read_text())
                _, _, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
                te_idx = np.where(te_m)[0]
                seed_counts[str(seed)] = int(len(te_idx))
                for ridx in te_idx:
                    all_row_occ[int(ridx)] = all_row_occ.get(int(ridx), 0) + 1

                prefix = f"{ds}_{sp}_seed{seed}_"
                core_found = find_core_npz(core_dirs, prefix)

                for mname in [cand] + CORE_COMPETITORS:
                    cm = per_condition_metrics(core_found[mname])
                    pm = per_model_rows.setdefault(mname, {})
                    for local_i, ridx in enumerate(te_idx):
                        pm.setdefault(int(ridx), []).append(
                            {k: float(cm[k][local_i]) for k in ("rmse", "is90", "crps", "unc")}
                        )

                for mname in OFFICIAL_SOTA_COMPETITORS:
                    p = res_root / "stage2_sota" / mname / ds / "preds" / f"{mname}_{ds}_{sp}_seed{seed}.npz"
                    cm = per_condition_metrics(p)
                    pm = per_model_rows.setdefault(mname, {})
                    for local_i, ridx in enumerate(te_idx):
                        pm.setdefault(int(ridx), []).append(
                            {k: float(cm[k][local_i]) for k in ("rmse", "is90", "crps", "unc")}
                        )

            uniq_rows = sorted(all_row_occ.keys())
            n_multi_seed = sum(1 for c in all_row_occ.values() if c > 1)
            uniq_drugs = meta.iloc[uniq_rows]["sm_name"].astype(str).to_numpy()
            uniq_donors = meta.iloc[uniq_rows][donor_col].astype(str).to_numpy()
            n_units = len(uniq_rows)
            n_clusters = int(len(np.unique(uniq_drugs)))

            unit_diagnostics[f"{ds}::{sp}"] = {
                "seed_test_counts": seed_counts,
                "pooled_total_rows": sum(seed_counts.values()),
                "n_unique_conditions": n_units,
                "n_conditions_in_multiple_seeds": n_multi_seed,
                "n_unique_compounds": n_clusters,
                "n_unique_donors_or_reps": int(len(np.unique(uniq_donors))),
            }

            dedup: dict[str, dict[str, np.ndarray]] = {}
            for mname in [cand] + CORE_COMPETITORS + OFFICIAL_SOTA_COMPETITORS:
                dedup[mname] = {
                    k: np.array([np.mean([d[k] for d in per_model_rows[mname][ridx]]) for ridx in uniq_rows], dtype=np.float64)
                    for k in ("rmse", "is90", "crps", "unc")
                }

            for ci, comp in enumerate(CORE_COMPETITORS):
                seed_base = 100000 + ds_i * 10000 + sp_i * 1000 + ci * 17
                tasks.append(("core", ds, sp, comp, n_units, n_clusters, dedup[cand], dedup[comp], uniq_drugs, args.n_boot, seed_base))
            for ci, comp in enumerate(OFFICIAL_SOTA_COMPETITORS):
                seed_base = 200000 + ds_i * 10000 + sp_i * 1000 + ci * 17
                tasks.append(("sota", ds, sp, comp, n_units, n_clusters, dedup[cand], dedup[comp], uniq_drugs, args.n_boot, seed_base))

    n_workers = max(1, min(args.workers, os.cpu_count() or 4, len(tasks)))
    print(f"[{time.time()-t0:5.1f}s] Dispatching {len(tasks)} independent B={args.n_boot} tasks across {n_workers} workers...", flush=True)

    results_map: dict[tuple[str, str, str, str], tuple[int, int, dict[str, dict[str, float]], dict[str, dict[str, float]]]] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_eval_one_pair, t) for t in tasks]
        for fut in as_completed(futs):
            track, ds, sp, comp, n_units, n_clusters, dd, cc = fut.result()
            results_map[(track, ds, sp, comp)] = (n_units, n_clusters, dd, cc)
            done_cnt += 1
            if done_cnt % 12 == 0 or done_cnt == len(tasks):
                print(f"[{time.time()-t0:5.1f}s] Completed {done_cnt}/{len(tasks)} tasks", flush=True)

    # Reassemble in deterministic canonical order
    core_dedup_recs: list[dict[str, Any]] = []
    core_clust_recs: list[dict[str, Any]] = []
    sota_dedup_recs: list[dict[str, Any]] = []
    sota_clust_recs: list[dict[str, Any]] = []
    for ds in ["op3", "sciplex3"]:
        for sp in splits:
            for comp in CORE_COMPETITORS:
                n_units, n_clusters, dd, cc = results_map[("core", ds, sp, comp)]
                for m in UNIFIED_METRICS:
                    core_dedup_recs.append({"dataset": ds, "split": sp, "competitor": comp, "metric": m, "n_units": n_units, **dd[m]})
                    core_clust_recs.append({"dataset": ds, "split": sp, "competitor": comp, "metric": m, "n_clusters": n_clusters, "n_units": n_units, **cc[m]})
            for comp in OFFICIAL_SOTA_COMPETITORS:
                n_units, n_clusters, dd, cc = results_map[("sota", ds, sp, comp)]
                for m in UNIFIED_METRICS:
                    sota_dedup_recs.append({"dataset": ds, "split": sp, "competitor": comp, "metric": m, "n_units": n_units, **dd[m]})
                    sota_clust_recs.append({"dataset": ds, "split": sp, "competitor": comp, "metric": m, "n_clusters": n_clusters, "n_units": n_units, **cc[m]})

    # Apply MTC separately to Track A (m=300) and Track B (m=180)
    core_dedup_sum = apply_mtc(core_dedup_recs, "p_two_sided")
    core_clust_sum = apply_mtc(core_clust_recs, "p_two_sided")
    core_wilcox_recs = [r for r in core_dedup_recs if r["metric"] in POINTWISE_METRICS]
    core_wilcox_sum = apply_mtc(core_wilcox_recs, "p_wilcoxon")

    sota_dedup_sum = apply_mtc(sota_dedup_recs, "p_two_sided")
    sota_clust_sum = apply_mtc(sota_clust_recs, "p_two_sided")
    sota_wilcox_recs = [r for r in sota_dedup_recs if r["metric"] in POINTWISE_METRICS]
    sota_wilcox_sum = apply_mtc(sota_wilcox_recs, "p_wilcoxon")

    payload = {
        "meta": {
            "n_boot": args.n_boot,
            "candidate": cand,
            "unified_metrics": UNIFIED_METRICS,
            "pointwise_metrics": POINTWISE_METRICS,
            "core_competitors": CORE_COMPETITORS,
            "official_sota_competitors": OFFICIAL_SOTA_COMPETITORS,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "unit_diagnostics": unit_diagnostics,
        "core_300": {
            "summary_dedup": core_dedup_sum,
            "summary_cluster": core_clust_sum,
            "summary_wilcoxon_180": core_wilcox_sum,
            "dedup_records": core_dedup_recs,
            "cluster_records": core_clust_recs,
        },
        "sota_180": {
            "summary_dedup": sota_dedup_sum,
            "summary_cluster": sota_clust_sum,
            "summary_wilcoxon_108": sota_wilcox_sum,
            "dedup_records": sota_dedup_recs,
            "cluster_records": sota_clust_recs,
        },
    }
    (out_dir / "unified_p0_audit.json").write_text(json.dumps(payload, indent=2))
    write_index_csv(out_dir / "table_s_index_core300.csv", core_dedup_recs, core_clust_recs)
    write_index_csv(out_dir / "table_s_index_sota180.csv", sota_dedup_recs, sota_clust_recs)

    print("=== UNIFIED P0 AUDIT SUMMARY ===", flush=True)
    print("CORE 300 dedup BH-FDR:", core_dedup_sum["bh_global_q05"]["overall"], "Holm:", core_dedup_sum["holm_global_alpha05"]["overall"], flush=True)
    print("CORE 300 clust BH-FDR:", core_clust_sum["bh_global_q05"]["overall"], "Holm:", core_clust_sum["holm_global_alpha05"]["overall"], flush=True)
    print("CORE 180 wilcoxon Holm:", core_wilcox_sum["holm_global_alpha05"]["overall"], flush=True)
    print("SOTA 180 dedup BH-FDR:", sota_dedup_sum["bh_global_q05"]["overall"], "Holm:", sota_dedup_sum["holm_global_alpha05"]["overall"], flush=True)
    print("SOTA 180 clust BH-FDR:", sota_clust_sum["bh_global_q05"]["overall"], "Holm:", sota_clust_sum["holm_global_alpha05"]["overall"], flush=True)
    print("SOTA 108 wilcoxon Holm:", sota_wilcox_sum["holm_global_alpha05"]["overall"], flush=True)
    print("UNIFIED_P0_AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
