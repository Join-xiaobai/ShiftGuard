#!/usr/bin/env python3
"""Stage 4.0 Rigorous Statistical Audit (CPU-only, zero model retraining).

Eliminates seed-pooling pseudo-replication and performs B=25,000 paired bootstrap
+ exact paired Wilcoxon + Holm-Bonferroni (per-family m=10 & global m=300) +
Benjamini-Hochberg FDR (m=300) across:
  1. Deduplicated unique biological conditions (each (donor/rep, cell, drug, dose) counted <= 1x)
  2. Compound-clustered block bootstrap (resampling entire compounds with all donors/replicates/cells)
  3. OP3 biological donor-stratified audit (Donors 0, 1, 2 treated explicitly as biological strata)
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
from scipy import stats

from common_features import get_split_masks


KEY_BASELINES = [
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

CORE_METRICS = ["rmse", "risk_at_70", "risk_at_80", "is90", "crps"]


def per_condition_metrics(npz_path: Path) -> dict[str, np.ndarray]:
    arr = np.load(npz_path)
    yt = np.asarray(arr["y_true"], dtype=np.float64)
    yp = np.asarray(arr["y_pred_mean"], dtype=np.float64)
    cond_rmse = np.sqrt(np.mean((yt - yp) ** 2, axis=1))
    ys = np.maximum(np.asarray(arr["y_pred_std"], dtype=np.float64), 1e-6)
    z90 = 1.6448536269514722
    half_w = z90 * ys
    below = np.maximum((yp - half_w) - yt, 0.0)
    above = np.maximum(yt - (yp + half_w), 0.0)
    is90 = np.mean(2.0 * half_w + 20.0 * (below + above), axis=1)
    z = (yt - yp) / ys
    crps = np.mean(
        ys * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / math.sqrt(math.pi)),
        axis=1,
    )
    cond_unc = np.sqrt(np.mean(ys**2, axis=1))
    return {"rmse": cond_rmse, "is90": is90, "crps": crps, "unc": cond_unc}


def find_model_npz(search_dirs: list[Path], prefix: str) -> dict[str, Path]:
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


def paired_boot_mean_fast(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int,
    seed: int,
    chunk: int = 5000,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    delta = a - b
    obs = float(np.mean(delta))
    diffs = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        m = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(m, n))
        diffs[pos : pos + m] = np.mean(delta[idx], axis=1)
        pos += m
    res = summarize_boot_diffs(obs, diffs)
    res["win_rate_unit"] = round(float(np.mean(delta < 0.0)), 4)
    try:
        if np.allclose(delta, 0.0):
            res["p_wilcoxon"] = 1.0
        else:
            _, pw = stats.wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
            res["p_wilcoxon"] = float(pw)
    except Exception:
        res["p_wilcoxon"] = float("nan")
    return res


def paired_boot_risk_fast(
    rmse_a: np.ndarray,
    unc_a: np.ndarray,
    rmse_b: np.ndarray,
    unc_b: np.ndarray,
    cov: float,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Exact paired bootstrap for Risk@cov using pre-sorted rank order (O(N) per draw via bincount weights)."""
    rng = np.random.default_rng(seed)
    n = len(rmse_a)
    k = max(1, int(round(cov * n)))

    ord_a = np.argsort(unc_a, kind="mergesort")
    ord_b = np.argsort(unc_b, kind="mergesort")
    ra_s = rmse_a[ord_a]
    rb_s = rmse_b[ord_b]
    obs = float(np.mean(ra_s[:k]) - np.mean(rb_s[:k]))

    # Pre-map original index -> sorted position
    inv_a = np.empty(n, dtype=np.int64)
    inv_a[ord_a] = np.arange(n)
    inv_b = np.empty(n, dtype=np.int64)
    inv_b[ord_b] = np.arange(n)

    def risk_from_counts(sorted_err: np.ndarray, counts_sorted: np.ndarray) -> float:
        csum = np.cumsum(counts_sorted)
        idx_cut = int(np.searchsorted(csum, k, side="left"))
        prev_cnt = int(csum[idx_cut - 1]) if idx_cut > 0 else 0
        rem = k - prev_cnt
        total = float(np.dot(sorted_err[:idx_cut], counts_sorted[:idx_cut]) + sorted_err[idx_cut] * rem)
        return total / k

    diffs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        draw = rng.integers(0, n, size=n)
        cnt_orig = np.bincount(draw, minlength=n)
        ca = cnt_orig[ord_a]
        cb = cnt_orig[ord_b]
        diffs[bi] = risk_from_counts(ra_s, ca) - risk_from_counts(rb_s, cb)
    return summarize_boot_diffs(obs, diffs)


def paired_boot_cluster_fast(
    rmse_a: np.ndarray,
    unc_a: np.ndarray,
    is90_a: np.ndarray,
    crps_a: np.ndarray,
    rmse_b: np.ndarray,
    unc_b: np.ndarray,
    is90_b: np.ndarray,
    crps_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Compound-clustered paired bootstrap resampling whole compounds (all donors/replicates/cells together)."""
    rng = np.random.default_rng(seed)
    uniq_c, inv_c = np.unique(cluster_ids, return_inverse=True)
    n_c = len(uniq_c)

    # Precompute cluster sums & sizes for mean metrics
    c_sizes = np.bincount(inv_c).astype(np.float64)
    d_rmse = np.bincount(inv_c, weights=(rmse_a - rmse_b))
    d_is90 = np.bincount(inv_c, weights=(is90_a - is90_b))
    d_crps = np.bincount(inv_c, weights=(crps_a - crps_b))

    obs_rmse = float(np.mean(rmse_a - rmse_b))
    obs_is90 = float(np.mean(is90_a - is90_b))
    obs_crps = float(np.mean(crps_a - crps_b))

    # Pre-sort for risk@70 / risk@80
    n = len(rmse_a)
    ord_a = np.argsort(unc_a, kind="mergesort")
    ord_b = np.argsort(unc_b, kind="mergesort")
    ra_s = rmse_a[ord_a]
    rb_s = rmse_b[ord_b]
    c_of_ord_a = inv_c[ord_a]
    c_of_ord_b = inv_c[ord_b]

    k70_obs = max(1, int(round(0.70 * n)))
    k80_obs = max(1, int(round(0.80 * n)))
    obs_r70 = float(np.mean(ra_s[:k70_obs]) - np.mean(rb_s[:k70_obs]))
    obs_r80 = float(np.mean(ra_s[:k80_obs]) - np.mean(rb_s[:k80_obs]))

    b_rmse = np.empty(n_boot, dtype=np.float64)
    b_is90 = np.empty(n_boot, dtype=np.float64)
    b_crps = np.empty(n_boot, dtype=np.float64)
    b_r70 = np.empty(n_boot, dtype=np.float64)
    b_r80 = np.empty(n_boot, dtype=np.float64)

    def risk_weighted(sorted_err: np.ndarray, w_sorted: np.ndarray, cov: float, n_tot: int) -> float:
        k = max(1, int(round(cov * n_tot)))
        csum = np.cumsum(w_sorted)
        idx_cut = int(np.searchsorted(csum, k, side="left"))
        prev_cnt = int(csum[idx_cut - 1]) if idx_cut > 0 else 0
        rem = k - prev_cnt
        total = float(np.dot(sorted_err[:idx_cut], w_sorted[:idx_cut]) + sorted_err[idx_cut] * rem)
        return total / k

    for bi in range(n_boot):
        draw_c = rng.integers(0, n_c, size=n_c)
        cnt_c = np.bincount(draw_c, minlength=n_c)
        tot_n = int(np.dot(cnt_c, c_sizes))
        b_rmse[bi] = float(np.dot(cnt_c, d_rmse) / tot_n)
        b_is90[bi] = float(np.dot(cnt_c, d_is90) / tot_n)
        b_crps[bi] = float(np.dot(cnt_c, d_crps) / tot_n)

        wa = cnt_c[c_of_ord_a]
        wb = cnt_c[c_of_ord_b]
        b_r70[bi] = risk_weighted(ra_s, wa, 0.70, tot_n) - risk_weighted(rb_s, wb, 0.70, tot_n)
        b_r80[bi] = risk_weighted(ra_s, wa, 0.80, tot_n) - risk_weighted(rb_s, wb, 0.80, tot_n)

    # Also cluster-level Wilcoxon on compound-mean diffs
    c_mean_rmse = d_rmse / c_sizes
    c_mean_is90 = d_is90 / c_sizes
    c_mean_crps = d_crps / c_sizes

    out = {
        "rmse": summarize_boot_diffs(obs_rmse, b_rmse),
        "is90": summarize_boot_diffs(obs_is90, b_is90),
        "crps": summarize_boot_diffs(obs_crps, b_crps),
        "risk_at_70": summarize_boot_diffs(obs_r70, b_r70),
        "risk_at_80": summarize_boot_diffs(obs_r80, b_r80),
    }
    for mname, vec in [("rmse", c_mean_rmse), ("is90", c_mean_is90), ("crps", c_mean_crps)]:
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


def apply_mtc_summary(records: list[dict[str, Any]], p_field: str = "p_two_sided") -> dict[str, Any]:
    """Apply raw CI, per-family Holm (m=10), global Holm (m=300), and global BH-FDR (m=300)."""
    n_total = len(records)
    p_all = np.array([r[p_field] for r in records], dtype=np.float64)
    p_holm_global = holm_adjust(p_all)
    p_bh_global = bh_adjust(p_all)

    # Family-level Holm: within each (dataset, split, metric) across m=10 competitors
    fam_groups: dict[tuple[str, str, str], list[int]] = {}
    for i, r in enumerate(records):
        fam_groups.setdefault((r["dataset"], r["split"], r["metric"]), []).append(i)
    p_holm_fam = np.empty(n_total, dtype=np.float64)
    for idxs in fam_groups.values():
        sub_p = np.array([p_all[i] for i in idxs], dtype=np.float64)
        sub_adj = holm_adjust(sub_p)
        for idx, val in zip(idxs, sub_adj):
            p_holm_fam[idx] = val

    for i, r in enumerate(records):
        r[f"{p_field}_holm_family10"] = float(p_holm_fam[i])
        r[f"{p_field}_holm_global300"] = float(p_holm_global[i])
        r[f"{p_field}_bh_global300"] = float(p_bh_global[i])

    def tally(mask_fn) -> dict[str, Any]:
        out = {"overall": {"wins": 0, "losses": 0, "ties": 0, "total": 0}, "by_dataset": {}, "by_split": {}}
        for i, r in enumerate(records):
            sig = mask_fn(i, r)
            win = sig and (r["diff"] < 0.0)
            loss = sig and (r["diff"] > 0.0)
            for bucket in [
                out["overall"],
                out["by_dataset"].setdefault(r["dataset"], {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
                out["by_split"].setdefault(f"{r['dataset']}::{r['split']}", {"wins": 0, "losses": 0, "ties": 0, "total": 0}),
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
        "holm_family10_alpha05": tally(lambda i, r: p_holm_fam[i] < 0.05),
        "bh_global300_q05": tally(lambda i, r: p_bh_global[i] < 0.05),
        "holm_global300_alpha05": tally(lambda i, r: p_holm_global[i] < 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=25000)
    parser.add_argument("--base-dir", type=str, default=os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    parser.add_argument("--out-json", type=str, default=str(Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data")) / "results/stage40_rigorous_stats.json"))
    args = parser.parse_args()

    t0 = time.time()
    base = Path(args.base_dir)
    res_root = base / "results"
    cand = "routeA_final_full"
    seeds = [42, 123, 2026]
    splits = ["drug_scaffold_split", "unseen_cell_context", "double_ood"]

    audit_out: dict[str, Any] = {
        "meta": {"n_boot": args.n_boot, "candidate": cand, "competitors": KEY_BASELINES, "metrics": CORE_METRICS},
        "unit_diagnostics": {},
        "dedup_condition_records": [],
        "compound_cluster_records": [],
        "per_seed_summary": {},
        "op3_donor_stratified": {},
    }

    for ds in ["op3", "sciplex3"]:
        proc = base / "data" / "processed" / ds
        if ds == "op3":
            meta = pd.read_csv(proc / "op3_donor_meta.csv")
            cell_col, donor_col = "cell_type_orig", "donor_id"
        else:
            meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
            cell_col, donor_col = "cell_type", "replicate"

        search_dirs = [
            res_root / f"week2_{ds}" / "preds",
            res_root / f"week3_{ds}" / "preds",
            res_root / f"week3_zo1_{ds}" / "preds",
            res_root / f"stage1_final_{ds}" / "preds",
        ]

        for sp in splits:
            # Map each model -> row_idx -> list of metric dicts across seeds
            per_model_rows: dict[str, dict[int, list[dict[str, float]]]] = {}
            per_seed_data: dict[int, dict[str, dict[str, np.ndarray]]] = {}
            seed_counts = {}
            all_row_occ: dict[int, int] = {}

            for seed in seeds:
                prefix = f"{ds}_{sp}_seed{seed}_"
                split_cfg = json.loads((proc / "splits" / f"{ds}_{sp}_seed{seed}.json").read_text())
                _, _, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
                te_idx = np.where(te_m)[0]
                seed_counts[str(seed)] = int(len(te_idx))
                for ridx in te_idx:
                    all_row_occ[int(ridx)] = all_row_occ.get(int(ridx), 0) + 1

                found = find_model_npz(search_dirs, prefix)
                per_seed_data[seed] = {}
                for mname in [cand] + KEY_BASELINES:
                    cm = per_condition_metrics(found[mname])
                    per_seed_data[seed][mname] = cm
                    pm = per_model_rows.setdefault(mname, {})
                    for local_i, ridx in enumerate(te_idx):
                        pm.setdefault(int(ridx), []).append(
                            {k: float(cm[k][local_i]) for k in ("rmse", "is90", "crps", "unc")}
                        )

            uniq_rows = sorted(all_row_occ.keys())
            n_multi_seed = sum(1 for c in all_row_occ.values() if c > 1)
            uniq_drugs = meta.iloc[uniq_rows]["sm_name"].astype(str).to_numpy()
            uniq_donors = meta.iloc[uniq_rows][donor_col].astype(str).to_numpy()

            audit_out["unit_diagnostics"][f"{ds}::{sp}"] = {
                "seed_test_counts": seed_counts,
                "pooled_total_rows": sum(seed_counts.values()),
                "n_unique_conditions": len(uniq_rows),
                "n_conditions_in_multiple_seeds": n_multi_seed,
                "n_unique_compounds": int(len(np.unique(uniq_drugs))),
                "n_unique_donors_or_reps": int(len(np.unique(uniq_donors))),
            }

            # Build deduplicated arrays (average across seeds per unique condition row)
            dedup: dict[str, dict[str, np.ndarray]] = {}
            for mname in [cand] + KEY_BASELINES:
                dedup[mname] = {
                    k: np.array([np.mean([d[k] for d in per_model_rows[mname][ridx]]) for ridx in uniq_rows], dtype=np.float64)
                    for k in ("rmse", "is90", "crps", "unc")
                }

            # 1) Deduplicated unique-condition paired bootstrap + Wilcoxon
            # 2) Compound-clustered paired bootstrap
            for ci, comp in enumerate(KEY_BASELINES):
                bseed = 10000 + hash((ds, sp, comp)) % 50000
                ca, cb = dedup[cand], dedup[comp]

                mean_res = {
                    "rmse": paired_boot_mean_fast(ca["rmse"], cb["rmse"], args.n_boot, bseed + 1),
                    "is90": paired_boot_mean_fast(ca["is90"], cb["is90"], args.n_boot, bseed + 2),
                    "crps": paired_boot_mean_fast(ca["crps"], cb["crps"], args.n_boot, bseed + 3),
                    "risk_at_70": paired_boot_risk_fast(ca["rmse"], ca["unc"], cb["rmse"], cb["unc"], 0.70, args.n_boot, bseed + 4),
                    "risk_at_80": paired_boot_risk_fast(ca["rmse"], ca["unc"], cb["rmse"], cb["unc"], 0.80, args.n_boot, bseed + 5),
                }
                for met in CORE_METRICS:
                    rec = {"dataset": ds, "split": sp, "competitor": comp, "metric": met, "n_units": len(uniq_rows)}
                    rec.update(mean_res[met])
                    audit_out["dedup_condition_records"].append(rec)

                clust_res = paired_boot_cluster_fast(
                    ca["rmse"], ca["unc"], ca["is90"], ca["crps"],
                    cb["rmse"], cb["unc"], cb["is90"], cb["crps"],
                    uniq_drugs, args.n_boot, bseed + 99,
                )
                for met in CORE_METRICS:
                    rec = {
                        "dataset": ds, "split": sp, "competitor": comp, "metric": met,
                        "n_clusters": int(len(np.unique(uniq_drugs))), "n_units": len(uniq_rows),
                    }
                    rec.update(clust_res[met])
                    audit_out["compound_cluster_records"].append(rec)

            # 3) Per-seed independent win tallies (no pooling across seeds)
            seed_wins = {}
            for seed in seeds:
                w_cnt = l_cnt = t_cnt = 0
                for comp in KEY_BASELINES:
                    sa, sb = per_seed_data[seed][cand], per_seed_data[seed][comp]
                    for met in ("rmse", "is90", "crps"):
                        r = paired_boot_mean_fast(sa[met], sb[met], 2000, 42 + seed)
                        if r["ci95_hi"] < 0: w_cnt += 1
                        elif r["ci95_lo"] > 0: l_cnt += 1
                        else: t_cnt += 1
                    for cov in (0.70, 0.80):
                        r = paired_boot_risk_fast(sa["rmse"], sa["unc"], sb["rmse"], sb["unc"], cov, 2000, 42 + seed)
                        if r["ci95_hi"] < 0: w_cnt += 1
                        elif r["ci95_lo"] > 0: l_cnt += 1
                        else: t_cnt += 1
                seed_wins[str(seed)] = {"wins_of_50": w_cnt, "losses": l_cnt, "ties": t_cnt}
            audit_out["per_seed_summary"][f"{ds}::{sp}"] = seed_wins

            # 4) OP3 donor-stratified check across 3 biological donors
            if ds == "op3":
                donor_summary = {}
                for d_id in sorted(np.unique(uniq_donors)):
                    mask_d = uniq_donors == d_id
                    d_entry = {"n_cond": int(mask_d.sum()), "wins_vs_10": {}}
                    for met in ("rmse", "is90", "crps"):
                        wins_d = sum(
                            1 for comp in KEY_BASELINES
                            if float(np.mean(dedup[cand][met][mask_d])) < float(np.mean(dedup[comp][met][mask_d]))
                        )
                        d_entry["wins_vs_10"][met] = wins_d
                    # Risk@70 per donor
                    k70_d = max(1, int(round(0.70 * int(mask_d.sum()))))
                    def r70_of(m):
                        e = dedup[m]["rmse"][mask_d]
                        u = dedup[m]["unc"][mask_d]
                        return float(np.mean(e[np.argsort(u)[:k70_d]]))
                    c_r70 = r70_of(cand)
                    d_entry["wins_vs_10"]["risk_at_70"] = sum(1 for comp in KEY_BASELINES if c_r70 < r70_of(comp))
                    donor_summary[str(d_id)] = d_entry
                audit_out["op3_donor_stratified"][sp] = donor_summary

    # Apply MTC summaries
    audit_out["summary_dedup_condition"] = apply_mtc_summary(audit_out["dedup_condition_records"], "p_two_sided")
    audit_out["summary_compound_cluster"] = apply_mtc_summary(audit_out["compound_cluster_records"], "p_two_sided")

    # Also Wilcoxon-based MTC on the 180 mean-metric tests (rmse, is90, crps)
    wilc_recs = [r for r in audit_out["dedup_condition_records"] if r["metric"] in ("rmse", "is90", "crps")]
    audit_out["summary_dedup_wilcoxon_180"] = apply_mtc_summary(wilc_recs, "p_wilcoxon")

    audit_out["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    print("=== STAGE 4.0 RIGOROUS STATISTICAL AUDIT COMPLETE ===")
    print(f"Elapsed: {audit_out['elapsed_sec']}s | B={args.n_boot}")
    print("\n--- Unit Diagnostics ---")
    for k, v in audit_out["unit_diagnostics"].items():
        print(f"  {k:32s}: pooled={v['pooled_total_rows']} -> uniq_cond={v['n_unique_conditions']} (multi_seed={v['n_conditions_in_multiple_seeds']}), uniq_drugs={v['n_unique_compounds']}")
    print("\n--- Deduplicated Condition-Level (300 tests, B=25,000) ---")
    for mode, d in audit_out["summary_dedup_condition"].items():
        ov = d["overall"]
        sc = d["by_dataset"]["sciplex3"]
        op = d["by_dataset"]["op3"]
        print(f"  {mode:24s}: Total {ov['wins']}/{ov['total']} wins ({ov['losses']} losses) | OP3 {op['wins']}/150 ({op['losses']}L) | SciPlex3 {sc['wins']}/150 ({sc['losses']}L)")
    print("\n--- Compound-Clustered Block Bootstrap (300 tests, B=25,000) ---")
    for mode, d in audit_out["summary_compound_cluster"].items():
        ov = d["overall"]
        sc = d["by_dataset"]["sciplex3"]
        op = d["by_dataset"]["op3"]
        print(f"  {mode:24s}: Total {ov['wins']}/{ov['total']} wins ({ov['losses']} losses) | OP3 {op['wins']}/150 ({op['losses']}L) | SciPlex3 {sc['wins']}/150 ({sc['losses']}L)")
    print("\n--- Exact Paired Wilcoxon (180 tests: RMSE/IS90/CRPS) ---")
    for mode, d in audit_out["summary_dedup_wilcoxon_180"].items():
        ov = d["overall"]
        print(f"  {mode:24s}: Total {ov['wins']}/{ov['total']} wins ({ov['losses']} losses)")
    print("\n--- OP3 Biological Donor Stratified (wins / 10 competitors per donor) ---")
    for sp, dd in audit_out["op3_donor_stratified"].items():
        print(f"  {sp}: {dd}")


if __name__ == "__main__":
    main()
