#!/usr/bin/env python3
"""Stage 3 — Non-Circular Lupus Nephritis (LN) Case Study:
Dual-Cohort Independent LN Signatures (GSE200306 Clinical Serial Biopsies + GSE294965 Xenium Spatial),
Risk-Controlled Zero-Shot Screening & Ground-Truth Reliability Proof across 11 Frozen Models,
and High-Confidence Candidate Drug Shortlist with Post-Hoc Mechanism & Spatial Biology.

Zero Circularity Guarantee:
  - Neither GSE200306 nor GSE294965 was EVER seen during OP3 training, hyperparameter selection,
    cross-fit reliability fitting, or monotone shift calibration.
  - Risk tiers (Tier 1 Accepted / Tier 2 Moderate / Tier 3 Abstained) are computed strictly
    from frozen calibrated predictive uncertainty before touching any LN signature or OP3 ground truth.
  - MAP-KG MoA/target annotations are used STRICTLY post-hoc for biological interpretation.
"""

from __future__ import annotations
import os

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
MVP_DIR = SCRIPT_DIR.parent / "mvp"
if str(MVP_DIR) not in sys.path:
    sys.path.insert(0, str(MVP_DIR))

from common_features import get_split_masks  # noqa: E402


BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
PROC_OP3 = BASE / "data" / "processed" / "op3"
OUT_DIR = BASE / "results" / "stage3_ln_case_study"


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out


def extract_gse200306_signatures(op3_genes: list[str]) -> dict[str, Any]:
    """Load author-published clinical DE statistics from GSE200306 Glom & TI tables."""
    g2i = {g: i for i, g in enumerate(op3_genes)}
    n_genes = len(op3_genes)
    sigs: dict[str, np.ndarray] = {}
    sig_meta: dict[str, Any] = {}
    gene_tables: dict[str, pd.DataFrame] = {}

    for comp, fn in [
        ("Glom", "GSE200306_normalized_Glom_expression_data.txt.gz"),
        ("TI", "GSE200306_normalized_TI_expression_Data.txt.gz"),
    ]:
        df = pd.read_csv(BASE / "data" / "ln_gse200306" / fn, sep="\t")
        df["Name"] = df["Name"].astype(str).str.strip()
        df = df.drop_duplicates(subset=["Name"]).copy()
        gene_tables[comp] = df

        active_est = (
            df["CR1_vs_Normal_est"].astype(float)
            + df["PR1_vs_Normal_est"].astype(float)
            + df["NR1_vs_Normal_est"].astype(float)
        ) / 3.0
        # Therapeutic direction convention: w represents DISEASE vector (to be REVERSED by drug, so S = -w^T delta)
        # For remission contrasts (CR2 - CR1, CR2_1 - NR2_1), higher drug concordance with remission means
        # w_disease = -remission_shift so S = -w^T delta = +remission_shift^T delta.
        contrast_specs = [
            (f"Clinical_{comp}_Active_LN", active_est.to_numpy(), "reverse_disease"),
            (f"Clinical_{comp}_Refractory_NR2", df["NR2_vs_Normal_est"].astype(float).to_numpy(), "reverse_disease"),
            (f"Clinical_{comp}_Remission_CR2_CR1", -df["CR2_vs_CR1_est"].astype(float).to_numpy(), "mimic_remission"),
            (f"Clinical_{comp}_CR_vs_NR_Recovery", -df["CR2_1_vs_NR2_1_est"].astype(float).to_numpy(), "mimic_remission"),
            (f"Clinical_{comp}_NR2_vs_NR1_NegCtrl", -df["NR2_vs_NR1_est"].astype(float).to_numpy(), "negative_ctrl"),
        ]
        overlap_mask = df["Name"].isin(g2i)
        n_ov = int(overlap_mask.sum())

        for sig_name, vals, mode in contrast_specs:
            vec = np.zeros(n_genes, dtype=np.float64)
            for gene, v in zip(df["Name"], vals):
                if gene in g2i and np.isfinite(v):
                    vec[g2i[gene]] = float(v)
            norm = float(np.linalg.norm(vec))
            vec_unit = vec / max(norm, 1e-12)
            sigs[sig_name] = vec_unit
            sig_meta[sig_name] = {
                "cohort": "GSE200306",
                "compartment": comp,
                "mode": mode,
                "n_overlap_genes": n_ov,
                "raw_l2_norm": round(norm, 4),
            }

    return {"unit_vectors": sigs, "meta": sig_meta, "tables": gene_tables}


def extract_gse294965_spatial_pseudobulk(op3_genes: list[str]) -> dict[str, Any]:
    """Stream 3.22M-cell GSE294965 Xenium raw counts into exact biopsy-level pseudobulk DE signatures."""
    t0 = time.time()
    h5_path = BASE / "data" / "ln_gse294965" / "GSE294965_processed_data.h5ad"
    g2i = {g: i for i, g in enumerate(op3_genes)}
    n_op3 = len(op3_genes)

    with h5py.File(h5_path, "r") as h:
        v_idx_key = h["var"].attrs.get("_index", "_index")
        xenium_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in h["var"][v_idx_key][:]]
        n_xen = len(xenium_genes)

        def read_obs(col: str) -> np.ndarray:
            g = h["obs"][col]
            if isinstance(g, h5py.Group) and "categories" in g:
                cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
                return cats[g["codes"][:]]
            arr = g[:]
            if arr.dtype.kind in ("S", "O"):
                return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr])
            return arr

        disease = read_obs("Disease")
        ct = read_obs("celltype_l1")
        biopsy = read_obs("Biopsy_ID")
        is_glom = read_obs("is_in_glom").astype(bool) | read_obs("is_in_periglom").astype(bool)
        n_cells = len(disease)

        myeloid_set = {"MAC", "MDC", "Mono", "cDC", "pDC", "cycMNP"}
        b_set = {"B", "PL"}
        is_myeloid = np.isin(ct, list(myeloid_set))
        is_b = np.isin(ct, list(b_set))
        keep_mask = is_myeloid | is_b

        # Assign group keys: (lineage, niche_tag, disease, biopsy_id)
        # We accumulate both 'All' and ('GlomNiche' / 'Interstitial') per biopsy
        lineage_arr = np.where(is_myeloid, "Myeloid", np.where(is_b, "B_Plasma", ""))
        niche_arr = np.where(is_glom, "GlomNiche", "Interst")

        # Map each unique (lineage, niche, disease, biopsy) to an integer slot for vectorized chunked sum
        keep_idx = np.where(keep_mask)[0]
        group_tuples = list(
            zip(lineage_arr[keep_idx], niche_arr[keep_idx], disease[keep_idx], biopsy[keep_idx])
        )
        uniq_groups = sorted(set(group_tuples))
        g_to_slot = {g: i for i, g in enumerate(uniq_groups)}
        slot_of_keep = np.array([g_to_slot[g] for g in group_tuples], dtype=np.int32)
        n_slots = len(uniq_groups)

        counts_sum = np.zeros((n_slots, n_xen), dtype=np.float64)
        cell_counts = np.bincount(slot_of_keep, minlength=n_slots).astype(np.int64)

        # Build fast lookup from global row index -> slot (-1 if not kept)
        row_to_slot = np.full(n_cells, -1, dtype=np.int32)
        row_to_slot[keep_idx] = slot_of_keep

        # Stream layers/counts CSR in chunks of 200,000 cells
        grp = h["layers"]["counts"]
        indptr = grp["indptr"][:]
        data_ds = grp["data"]
        idx_ds = grp["indices"]

        chunk = 200_000
        for start in range(0, n_cells, chunk):
            end = min(start + chunk, n_cells)
            slots_c = row_to_slot[start:end]
            active_local = np.where(slots_c >= 0)[0]
            if len(active_local) == 0:
                continue
            p0 = int(indptr[start])
            p1 = int(indptr[end])
            d_chunk = data_ds[p0:p1]
            i_chunk = idx_ds[p0:p1]
            ptr_rel = indptr[start : end + 1] - p0

            for loc in active_local:
                s_id = int(slots_c[loc])
                a = int(ptr_rel[loc])
                b = int(ptr_rel[loc + 1])
                if b > a:
                    np.add.at(counts_sum[s_id], i_chunk[a:b], d_chunk[a:b])

    print(
        f"[GSE294965] Aggregated {len(keep_idx):,} Myeloid/B cells across {n_slots} biopsy×niche slots in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Build biopsy-level DataFrames for (lineage, niche_mode)
    # niche_mode in {"All", "GlomNiche", "Interst"}
    pb_records: dict[tuple[str, str], dict[tuple[str, str], tuple[np.ndarray, int]]] = defaultdict(dict)
    for slot_id, (lin, niche, dis, biop) in enumerate(uniq_groups):
        c_vec = counts_sum[slot_id]
        n_c = int(cell_counts[slot_id])
        pb_records[(lin, niche)][(dis, biop)] = (c_vec.copy(), n_c)
        if (dis, biop) not in pb_records[(lin, "All")]:
            pb_records[(lin, "All")][(dis, biop)] = (c_vec.copy(), n_c)
        else:
            prev_v, prev_n = pb_records[(lin, "All")][(dis, biop)]
            pb_records[(lin, "All")][(dis, biop)] = (prev_v + c_vec, prev_n + n_c)

    def to_log1p_cp10k(vec: np.ndarray) -> np.ndarray:
        tot = float(vec.sum())
        if tot <= 0:
            return np.zeros_like(vec, dtype=np.float64)
        return np.log1p(vec * (1e4 / tot))

    def compute_biopsy_de(
        lin: str,
        niche_a: str,
        dis_a: str,
        niche_b: str,
        dis_b: str,
        min_cells: int = 20,
    ) -> dict[str, Any]:
        mat_a = [
            to_log1p_cp10k(v)
            for (d, b), (v, nc) in pb_records[(lin, niche_a)].items()
            if d == dis_a and nc >= min_cells
        ]
        mat_b = [
            to_log1p_cp10k(v)
            for (d, b), (v, nc) in pb_records[(lin, niche_b)].items()
            if d == dis_b and nc >= min_cells
        ]
        arr_a = np.vstack(mat_a)
        arr_b = np.vstack(mat_b)
        mean_a = arr_a.mean(axis=0)
        mean_b = arr_b.mean(axis=0)
        diff = mean_a - mean_b  # log1p(CP10K) shift: positive = upregulated in group A
        t_stat, p_val = stats.ttest_ind(arr_a, arr_b, axis=0, equal_var=False)
        t_stat = np.nan_to_num(t_stat, nan=0.0, posinf=0.0, neginf=0.0)
        p_val = np.nan_to_num(p_val, nan=1.0)
        fdr = benjamini_hochberg(p_val)

        # Map onto OP3 2,416 gene space (both raw log1p-shift vector for Part 3 stress test and unit t-stat/diff vector)
        raw_shift_op3 = np.zeros(n_op3, dtype=np.float64)
        t_op3 = np.zeros(n_op3, dtype=np.float64)
        n_ov = 0
        for g_idx, g_name in enumerate(xenium_genes):
            if g_name in g2i:
                raw_shift_op3[g2i[g_name]] = diff[g_idx]
                t_op3[g2i[g_name]] = t_stat[g_idx]
                n_ov += 1

        # Use log1p-diff weighted unit vector (more stable than raw t-stat when Ctrl n=7)
        diff_norm = float(np.linalg.norm(raw_shift_op3))
        unit_diff_op3 = raw_shift_op3 / max(diff_norm, 1e-12)
        t_norm = float(np.linalg.norm(t_op3))
        unit_t_op3 = t_op3 / max(t_norm, 1e-12)

        df_de = pd.DataFrame(
            {
                "gene": xenium_genes,
                "in_op3": [g in g2i for g in xenium_genes],
                "mean_a": mean_a,
                "mean_b": mean_b,
                "log1p_diff": diff,
                "welch_t": t_stat,
                "pval": p_val,
                "fdr": fdr,
            }
        )
        return {
            "n_biopsies_a": len(mat_a),
            "n_biopsies_b": len(mat_b),
            "n_overlap_genes": n_ov,
            "n_fdr05": int((fdr < 0.05).sum()),
            "raw_l2_norm": round(diff_norm, 4),
            "raw_shift_op3": raw_shift_op3,
            "unit_diff_op3": unit_diff_op3,
            "unit_t_op3": unit_t_op3,
            "de_table": df_de,
        }

    de_results = {
        "Spatial_Myeloid_SLE_vs_Ctrl": compute_biopsy_de("Myeloid", "All", "SLE", "All", "Cntrl", min_cells=20),
        "Spatial_Myeloid_GlomNiche_SLE_vs_Ctrl": compute_biopsy_de(
            "Myeloid", "GlomNiche", "SLE", "GlomNiche", "Cntrl", min_cells=10
        ),
        "Spatial_B_Plasma_SLE_vs_Ctrl": compute_biopsy_de("B_Plasma", "All", "SLE", "All", "Cntrl", min_cells=20),
        "Spatial_B_GlomNiche_SLE_vs_Ctrl": compute_biopsy_de(
            "B_Plasma", "GlomNiche", "SLE", "GlomNiche", "Cntrl", min_cells=10
        ),
        "Spatial_Myeloid_SLE_vs_ANCA": compute_biopsy_de("Myeloid", "All", "SLE", "All", "ANCA", min_cells=20),
        "Spatial_B_SLE_vs_ANCA": compute_biopsy_de("B_Plasma", "All", "SLE", "All", "ANCA", min_cells=20),
        "Spatial_Myeloid_SLE_vs_GBM": compute_biopsy_de("Myeloid", "All", "SLE", "All", "GBM", min_cells=20),
        "Spatial_Myeloid_SLE_Glom_vs_Interst": compute_biopsy_de(
            "Myeloid", "GlomNiche", "SLE", "Interst", "SLE", min_cells=15
        ),
        "Spatial_Myeloid_ANCA_vs_Ctrl": compute_biopsy_de("Myeloid", "All", "ANCA", "All", "Cntrl", min_cells=20),
    }
    return {"xenium_genes": xenium_genes, "de_results": de_results}


def eval_scalar_signature_metrics(
    s_true: np.ndarray,
    s_pred: np.ndarray,
    s_std: np.ndarray,
    u_rank: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate prediction accuracy, calibration, and selective risk on a scalar LN signature endpoint."""
    st = np.asarray(s_true, dtype=np.float64)
    sp = np.asarray(s_pred, dtype=np.float64)
    sd = np.maximum(np.asarray(s_std, dtype=np.float64), 1e-6)
    rank_score = sd if u_rank is None else np.asarray(u_rank, dtype=np.float64)

    abs_err = np.abs(st - sp)
    rmse = float(np.sqrt(np.mean((st - sp) ** 2)))
    mae = float(np.mean(abs_err))
    rho_pred = float(stats.spearmanr(st, sp).statistic) if np.std(sp) > 1e-12 else 0.0
    rho_u_err = float(stats.spearmanr(rank_score, abs_err).statistic) if np.std(rank_score) > 1e-12 else 0.0

    # Gaussian 90% interval calibration & Winkler IS90 & CRPS
    z90 = 1.6448536269514722
    alpha = 0.10
    lo = sp - z90 * sd
    hi = sp + z90 * sd
    picp90 = float(np.mean((st >= lo) & (st <= hi)))
    mpiw90 = float(np.mean(hi - lo))
    is90_vec = (hi - lo) + (2.0 / alpha) * np.maximum(lo - st, 0.0) + (2.0 / alpha) * np.maximum(st - hi, 0.0)
    is90 = float(np.mean(is90_vec))

    z = (st - sp) / sd
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    crps_vec = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    crps = float(np.mean(crps_vec))

    # Selective prediction risk-coverage (sorted ascending by rank_score)
    order = np.argsort(rank_score, kind="mergesort")
    err_sorted = abs_err[order]
    n = len(err_sorted)
    cum_risk = np.cumsum(err_sorted) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))
    r50 = float(cum_risk[max(int(round(0.50 * n)) - 1, 0)])
    r70 = float(cum_risk[max(int(round(0.70 * n)) - 1, 0)])
    r80 = float(cum_risk[max(int(round(0.80 * n)) - 1, 0)])

    # Tier 1 (lowest 70% risk) vs Tier 3 (highest 30% risk) error ratio
    cut70 = max(int(round(0.70 * n)), 1)
    tier1_idx = order[:cut70]
    tier3_idx = order[cut70:]
    tier1_mae = float(np.mean(abs_err[tier1_idx]))
    tier3_mae = float(np.mean(abs_err[tier3_idx])) if len(tier3_idx) > 0 else float("nan")
    tier1_rho = float(stats.spearmanr(st[tier1_idx], sp[tier1_idx]).statistic) if len(tier1_idx) > 5 else 0.0
    tier3_rho = float(stats.spearmanr(st[tier3_idx], sp[tier3_idx]).statistic) if len(tier3_idx) > 5 else 0.0

    # Top-K positive hit quality: compare LCB90 vs unfiltered point ranking
    k_top = min(15, max(5, n // 10))
    lcb90 = sp - z90 * sd
    top_point_idx = np.argsort(-sp)[:k_top]
    top_lcb_idx = np.argsort(-lcb90)[:k_top]
    top_tier1_idx = tier1_idx[np.argsort(-sp[tier1_idx])[:k_top]]

    # True top-20% LN reversers
    pos_thresh = float(np.percentile(st, 80))
    prec_point = float(np.mean(st[top_point_idx] >= pos_thresh))
    prec_lcb = float(np.mean(st[top_lcb_idx] >= pos_thresh))
    prec_tier1 = float(np.mean(st[top_tier1_idx] >= pos_thresh))
    true_mean_point = float(np.mean(st[top_point_idx]))
    true_mean_lcb = float(np.mean(st[top_lcb_idx]))
    true_mean_tier1 = float(np.mean(st[top_tier1_idx]))

    return {
        "n": n,
        "rmse_s": round(rmse, 5),
        "mae_s": round(mae, 5),
        "rho_pred_true": round(rho_pred, 4),
        "rho_u_err": round(rho_u_err, 4),
        "aurc_s": round(aurc, 5),
        "risk_s_50": round(r50, 5),
        "risk_s_70": round(r70, 5),
        "risk_s_80": round(r80, 5),
        "picp90_s": round(picp90, 4),
        "mpiw90_s": round(mpiw90, 5),
        "is90_s": round(is90, 5),
        "crps_s": round(crps, 5),
        "tier1_mae": round(tier1_mae, 5),
        "tier3_mae": round(tier3_mae, 5),
        "tier3_over_tier1_err": round(tier3_mae / max(tier1_mae, 1e-8), 3),
        "tier1_rho": round(tier1_rho, 4),
        "tier3_rho": round(tier3_rho, 4),
        "topK_prec_point": round(prec_point, 4),
        "topK_prec_lcb90": round(prec_lcb, 4),
        "topK_prec_tier1": round(prec_tier1, 4),
        "topK_true_rev_point": round(true_mean_point, 5),
        "topK_true_rev_lcb90": round(true_mean_lcb, 5),
        "topK_true_rev_tier1": round(true_mean_tier1, 5),
        "_arrays": {
            "abs_err": abs_err,
            "is90_vec": is90_vec,
            "crps_vec": crps_vec,
            "rank_score": rank_score,
        },
    }


def paired_bootstrap_ln(
    ref_arrs: dict[str, np.ndarray],
    opp_arrs: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Condition-level paired bootstrap (ref - opp; negative = ref better) for MAE, Risk@70, IS90, CRPS."""
    rng = np.random.default_rng(seed)
    n = len(ref_arrs["abs_err"])
    cut70 = max(int(round(0.70 * n)), 1)
    idx_mat = rng.integers(0, n, size=(n_boot, n))

    out: dict[str, dict[str, float]] = {}
    for metric_name, key in [("mae_s", "abs_err"), ("is90_s", "is90_vec"), ("crps_s", "crps_vec")]:
        delta = ref_arrs[key] - opp_arrs[key]
        obs = float(np.mean(delta))
        boots = delta[idx_mat].mean(axis=1)
        out[metric_name] = {
            "diff": round(obs, 5),
            "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
            "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
            "sig_win": bool(np.percentile(boots, 97.5) < 0.0),
        }

    # Risk@70% bootstrap
    def r70_of(err: np.ndarray, rank: np.ndarray) -> float:
        o = np.argsort(rank, kind="mergesort")[:cut70]
        return float(np.mean(err[o]))

    obs_r70 = r70_of(ref_arrs["abs_err"], ref_arrs["rank_score"]) - r70_of(
        opp_arrs["abs_err"], opp_arrs["rank_score"]
    )
    b_r70 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = idx_mat[b]
        b_r70[b] = r70_of(ref_arrs["abs_err"][ii], ref_arrs["rank_score"][ii]) - r70_of(
            opp_arrs["abs_err"][ii], opp_arrs["rank_score"][ii]
        )
    out["risk_s_70"] = {
        "diff": round(obs_r70, 5),
        "ci95_lo": round(float(np.percentile(b_r70, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(b_r70, 97.5)), 5),
        "sig_win": bool(np.percentile(b_r70, 97.5) < 0.0),
    }
    return out


def build_posthoc_moa_lookup(meta: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """STRICTLY POST-HOC MoA & target gene annotation from MAP-KG (never used by model)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    map_dir = BASE / "data" / "map_kg"

    # Ensembl -> Symbol
    ens_to_sym: dict[str, str] = {}
    with (map_dir / "GENE_tahoe_filtered.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            ens = row.get("Gene stable ID", "").strip()
            sym = row.get("Gene name", "").strip()
            if ens and sym:
                ens_to_sym[ens] = sym

    uniq_drugs = meta[["sm_name", "canonical_smiles"]].drop_duplicates(subset=["sm_name"])
    smi_to_op3 = {str(s).strip(): str(d) for d, s in zip(uniq_drugs["sm_name"], uniq_drugs["canonical_smiles"])}
    name_to_op3 = {str(d).strip().lower(): str(d) for d in uniq_drugs["sm_name"]}

    drug_info: dict[str, dict[str, Any]] = {
        str(d): {"moa": "", "kg_ids": set(), "targets": set()} for d in uniq_drugs["sm_name"]
    }
    kg_id_to_op3: dict[str, str] = {}

    with (map_dir / "DRUG_merged_drugs_with_residuals.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            did = row.get("PubChem ID", "").strip()
            dname = row.get("Drug Name", "").strip().lower()
            smi = row.get("smiles", "").strip()
            moa = row.get("moa", "").strip()
            matched: str | None = None
            if smi in smi_to_op3:
                matched = smi_to_op3[smi]
            elif dname in name_to_op3:
                matched = name_to_op3[dname]
            elif smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    csmi = Chem.MolToSmiles(mol, canonical=True)
                    if csmi in smi_to_op3:
                        matched = smi_to_op3[csmi]
            if matched:
                if did:
                    drug_info[matched]["kg_ids"].add(did)
                    kg_id_to_op3[did] = matched
                if moa and not drug_info[matched]["moa"]:
                    drug_info[matched]["moa"] = moa[:160].replace("\n", " ")

    with (map_dir / "DRUG-GENE_filtered_by_existing_drugs_and_genes.csv").open(
        "r", encoding="utf-8", errors="ignore"
    ) as f:
        reader = csv.reader(f)
        hdr = next(reader, [])
        d_col = 0
        g_col = 1
        for i, hname in enumerate(hdr):
            hl = hname.lower()
            if "drug" in hl or "pubchem" in hl:
                d_col = i
            elif "gene" in hl or "ensembl" in hl:
                g_col = i
        for row in reader:
            if len(row) <= max(d_col, g_col):
                continue
            did = row[d_col].strip()
            if did in kg_id_to_op3:
                gid = row[g_col].strip()
                sym = ens_to_sym.get(gid, gid)
                drug_info[kg_id_to_op3[did]]["targets"].add(sym)

    clean: dict[str, dict[str, Any]] = {}
    for d, v in drug_info.items():
        clean[d] = {
            "moa": v["moa"],
            "n_targets": len(v["targets"]),
            "top_targets": sorted(v["targets"])[:8],
        }
    return clean


def find_model_npz(split_name: str, seed: int, model_name: str) -> Path | None:
    res_root = BASE / "results"
    search_dirs = [
        res_root / "stage1_final_op3" / "preds",
        res_root / "week3_op3" / "preds",
        res_root / "week3_zo1_op3" / "preds",
        res_root / "week2_op3" / "preds",
    ]
    fname = f"op3_{split_name}_seed{seed}_{model_name}.npz"
    for d in search_dirs:
        p = d / fname
        if p.exists():
            return p
    return None


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    op3_genes = pd.read_csv(PROC_OP3 / "op3_genes.csv")["gene"].astype(str).tolist()
    op3_meta = pd.read_csv(PROC_OP3 / "op3_donor_meta.csv")
    cell_col, donor_col = "cell_type_orig", "donor_id"

    print("=== [Part 1/3] Extracting Independent Dual-Cohort LN Signatures ===", flush=True)
    gse200306 = extract_gse200306_signatures(op3_genes)
    gse294965 = extract_gse294965_spatial_pseudobulk(op3_genes)

    # Save raw spatial log1p shift vectors for Part 3 stress test
    np.savez_compressed(
        OUT_DIR / "ln_spatial_shifts_op3_2416.npz",
        op3_genes=np.array(op3_genes, dtype=object),
        myeloid_sle_vs_ctrl=gse294965["de_results"]["Spatial_Myeloid_SLE_vs_Ctrl"]["raw_shift_op3"].astype(np.float32),
        myeloid_glom_sle_vs_ctrl=gse294965["de_results"]["Spatial_Myeloid_GlomNiche_SLE_vs_Ctrl"][
            "raw_shift_op3"
        ].astype(np.float32),
        b_sle_vs_ctrl=gse294965["de_results"]["Spatial_B_Plasma_SLE_vs_Ctrl"]["raw_shift_op3"].astype(np.float32),
        b_glom_sle_vs_ctrl=gse294965["de_results"]["Spatial_B_GlomNiche_SLE_vs_Ctrl"]["raw_shift_op3"].astype(
            np.float32
        ),
        myeloid_anca_vs_ctrl=gse294965["de_results"]["Spatial_Myeloid_ANCA_vs_Ctrl"]["raw_shift_op3"].astype(
            np.float32
        ),
    )

    # Cross-cohort concordance check (GSE294965 spatial vs GSE200306 clinical on shared ~156 immune genes)
    g2i = {g: i for i, g in enumerate(op3_genes)}
    cross_cohort_checks: dict[str, Any] = {}
    for sp_key in ["Spatial_Myeloid_SLE_vs_Ctrl", "Spatial_Myeloid_GlomNiche_SLE_vs_Ctrl", "Spatial_B_Plasma_SLE_vs_Ctrl"]:
        sp_vec = gse294965["de_results"][sp_key]["unit_diff_op3"]
        for cl_key in [
            "Clinical_Glom_Active_LN",
            "Clinical_Glom_Refractory_NR2",
            "Clinical_Glom_Remission_CR2_CR1",
            "Clinical_TI_Active_LN",
        ]:
            cl_vec = gse200306["unit_vectors"][cl_key]
            both = (np.abs(sp_vec) > 0) & (np.abs(cl_vec) > 0)
            rho, pval = stats.spearmanr(sp_vec[both], cl_vec[both])
            r_p, p_p = stats.pearsonr(sp_vec[both], cl_vec[both])
            cross_cohort_checks[f"{sp_key}__vs__{cl_key}"] = {
                "n_shared_genes": int(both.sum()),
                "spearman_r": round(float(rho), 4),
                "spearman_p": float(f"{pval:.3e}"),
                "pearson_r": round(float(r_p), 4),
                "pearson_p": float(f"{p_p:.3e}"),
            }
    print("[Cross-Cohort Concordance]", json.dumps(cross_cohort_checks, indent=2), flush=True)

    # Build the 7 orthogonal downstream LN therapeutic signature definitions (sign-oriented: S = -w^T delta)
    # cell_filter specifies which OP3 held-out immune cell types each signature evaluates
    ln_signatures: dict[str, dict[str, Any]] = {
        "Spatial_Myeloid_SLE": {
            "w": gse294965["de_results"]["Spatial_Myeloid_SLE_vs_Ctrl"]["unit_diff_op3"],
            "cells": ["Myeloid cells"],
            "cohort": "GSE294965",
        },
        "Spatial_Myeloid_GlomNiche_SLE": {
            "w": gse294965["de_results"]["Spatial_Myeloid_GlomNiche_SLE_vs_Ctrl"]["unit_diff_op3"],
            "cells": ["Myeloid cells"],
            "cohort": "GSE294965",
        },
        "Spatial_B_Plasma_SLE": {
            "w": gse294965["de_results"]["Spatial_B_Plasma_SLE_vs_Ctrl"]["unit_diff_op3"],
            "cells": ["B cells"],
            "cohort": "GSE294965",
        },
        "Clinical_Glom_Active_LN": {
            "w": gse200306["unit_vectors"]["Clinical_Glom_Active_LN"],
            "cells": ["Myeloid cells", "B cells"],
            "cohort": "GSE200306",
        },
        "Clinical_Glom_Refractory_NR2": {
            "w": gse200306["unit_vectors"]["Clinical_Glom_Refractory_NR2"],
            "cells": ["Myeloid cells", "B cells"],
            "cohort": "GSE200306",
        },
        "Clinical_Glom_Remission_CR2_CR1": {
            "w": gse200306["unit_vectors"]["Clinical_Glom_Remission_CR2_CR1"],
            "cells": ["Myeloid cells", "B cells"],
            "cohort": "GSE200306",
        },
        "Clinical_TI_Active_LN": {
            "w": gse200306["unit_vectors"]["Clinical_TI_Active_LN"],
            "cells": ["Myeloid cells", "B cells"],
            "cohort": "GSE200306",
        },
    }

    print("\n=== [Part 2/3] Risk-Controlled Zero-Shot LN Screening Benchmark (11 Frozen Models) ===", flush=True)
    models = [
        "routeA_final_full",
        "routeA_final_no_shift_gate",
        "routeA_final_no_cf_fusion",
        "routeA_final_no_shift_cal",
        "deep_ensemble",
        "map_kg",
        "zo1_retrieval_relhead",
        "zo1_relhead_on_deepens",
        "pertdiff",
        "cmonge",
        "ridge",
    ]
    splits = ["unseen_cell_context", "double_ood"]
    seeds = [42, 123, 2026]

    benchmark_results: dict[str, Any] = {}
    bootstrap_results: dict[str, Any] = {}

    for split_name in splits:
        benchmark_results[split_name] = {}
        bootstrap_results[split_name] = {}

        # Pre-load pooled test metadata & model predictions across all 3 seeds
        pooled_meta_list = []
        pooled_preds: dict[str, dict[str, list[np.ndarray]]] = {
            m: {"y_true": [], "y_pred_mean": [], "y_pred_std": []} for m in models
        }
        for seed in seeds:
            split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_{split_name}_seed{seed}.json").read_text())
            _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
            tm = op3_meta.loc[te_m].reset_index(drop=True).copy()
            tm["seed"] = seed
            pooled_meta_list.append(tm)
            for m in models:
                p = find_model_npz(split_name, seed, m)
                if p is None:
                    raise FileNotFoundError(f"Missing frozen prediction file for {split_name} seed={seed} {m}")
                arr = np.load(p)
                pooled_preds[m]["y_true"].append(np.asarray(arr["y_true"], dtype=np.float64))
                pooled_preds[m]["y_pred_mean"].append(np.asarray(arr["y_pred_mean"], dtype=np.float64))
                pooled_preds[m]["y_pred_std"].append(np.asarray(arr["y_pred_std"], dtype=np.float64))

        pooled_meta = pd.concat(pooled_meta_list, ignore_index=True)
        cat_preds = {
            m: {k: np.vstack(v) for k, v in d.items()} for m, d in pooled_preds.items()
        }

        for sig_name, sig_cfg in ln_signatures.items():
            w = sig_cfg["w"]
            cmask = pooled_meta[cell_col].isin(sig_cfg["cells"]).to_numpy()
            if cmask.sum() < 20:
                continue
            w2 = w * w
            benchmark_results[split_name][sig_name] = {}
            arr_cache: dict[str, dict[str, np.ndarray]] = {}

            for m in models:
                yt = cat_preds[m]["y_true"][cmask]
                yp = cat_preds[m]["y_pred_mean"][cmask]
                ys = np.maximum(cat_preds[m]["y_pred_std"][cmask], 1e-6)
                s_true = -(yt @ w)
                s_pred = -(yp @ w)
                # Analytic calibrated uncertainty propagation from per-gene predictive std
                s_std = np.sqrt(np.maximum((ys * ys) @ w2, 1e-12))
                res = eval_scalar_signature_metrics(s_true, s_pred, s_std)
                arr_cache[m] = res.pop("_arrays")
                benchmark_results[split_name][sig_name][m] = res

            # Paired 2,000-bootstrap of routeA_final_full vs every other model
            bootstrap_results[split_name][sig_name] = {}
            for opp in models:
                if opp == "routeA_final_full":
                    continue
                bootstrap_results[split_name][sig_name][opp] = paired_bootstrap_ln(
                    arr_cache["routeA_final_full"], arr_cache[opp], n_boot=2000, seed=42
                )

            rf = benchmark_results[split_name][sig_name]["routeA_final_full"]
            de = benchmark_results[split_name][sig_name]["deep_ensemble"]
            z1 = benchmark_results[split_name][sig_name]["zo1_retrieval_relhead"]
            print(
                f"  [{split_name:19s} | {sig_name:31s} | n={rf['n']:4d}] "
                f"final(MAE={rf['mae_s']:.4f} R@70={rf['risk_s_70']:.4f} IS90={rf['is90_s']:.4f} PICP={rf['picp90_s']:.3f} T3/T1={rf['tier3_over_tier1_err']:.2f}x) "
                f"vs DE(MAE={de['mae_s']:.4f} R@70={de['risk_s_70']:.4f} IS90={de['is90_s']:.4f}) "
                f"| Zo1(MAE={z1['mae_s']:.4f} R@70={z1['risk_s_70']:.4f} IS90={z1['is90_s']:.4f})",
                flush=True,
            )

    print("\n=== [Part 3/3] Risk-Controlled Candidate LN Drug Shortlist & Post-Hoc Biology ===", flush=True)
    moa_lookup = build_posthoc_moa_lookup(op3_meta)

    # Use frozen OP3 unseen_cell_context predictions (3 seeds x 3 donors for unseen Myeloid & B cells)
    uc_meta_list = []
    uc_yt, uc_yp, uc_ys = [], [], []
    for seed in seeds:
        split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_unseen_cell_context_seed{seed}.json").read_text())
        _, _, te_m = get_split_masks(op3_meta, split_cfg, "sm_name", cell_col, donor_col)
        tm = op3_meta.loc[te_m].reset_index(drop=True).copy()
        tm["seed"] = seed
        uc_meta_list.append(tm)
        arr = np.load(find_model_npz("unseen_cell_context", seed, "routeA_final_full"))
        uc_yt.append(np.asarray(arr["y_true"], dtype=np.float64))
        uc_yp.append(np.asarray(arr["y_pred_mean"], dtype=np.float64))
        uc_ys.append(np.asarray(arr["y_pred_std"], dtype=np.float64))

    uc_meta = pd.concat(uc_meta_list, ignore_index=True)
    uc_yt_all = np.vstack(uc_yt)
    uc_yp_all = np.vstack(uc_yp)
    uc_ys_all = np.vstack(uc_ys)

    candidate_tables: dict[str, list[dict[str, Any]]] = {}
    top_reversed_genes: dict[str, list[dict[str, Any]]] = {}
    screening_summary: dict[str, Any] = {}

    for lineage_label, cell_name, sp_sig_key, sp_glom_key in [
        ("Myeloid", "Myeloid cells", "Spatial_Myeloid_SLE", "Spatial_Myeloid_GlomNiche_SLE"),
        ("B_cells", "B cells", "Spatial_B_Plasma_SLE", "Spatial_B_Plasma_SLE"),
    ]:
        cmask = (uc_meta[cell_col] == cell_name).to_numpy()
        sub_meta = uc_meta.loc[cmask].reset_index(drop=True)
        yt_c = uc_yt_all[cmask]
        yp_c = uc_yp_all[cmask]
        ys_c = uc_ys_all[cmask]

        # Build composite dual-cohort unit vector (equal weight: Spatial SLE + Clinical Glom Active + Clinical Glom Remission)
        w_sp = ln_signatures[sp_sig_key]["w"]
        w_sp_glom = ln_signatures[sp_glom_key]["w"]
        w_cl_act = ln_signatures["Clinical_Glom_Active_LN"]["w"]
        w_cl_nr2 = ln_signatures["Clinical_Glom_Refractory_NR2"]["w"]
        w_cl_rem = ln_signatures["Clinical_Glom_Remission_CR2_CR1"]["w"]
        w_comp = w_sp + w_cl_act + w_cl_rem
        w_comp = w_comp / max(float(np.linalg.norm(w_comp)), 1e-12)

        # Aggregate per drug across all 3 seeds x 3 donors (with total variance law for seed/donor mean)
        drug_rows = []
        drug_groups = sub_meta.groupby("sm_name").indices
        for drug, idxs in drug_groups.items():
            idx = np.asarray(idxs)
            pred_mu_d = yp_c[idx].mean(axis=0)
            true_mu_d = yt_c[idx].mean(axis=0)
            # RMS predictive std across conditions (conservative drug-level calibrated uncertainty)
            pred_std_d = np.sqrt(np.mean(ys_c[idx] ** 2, axis=0))
            global_u = float(np.sqrt(np.mean(pred_std_d ** 2)))

            s_sp = float(-(pred_mu_d @ w_sp))
            s_sp_glom = float(-(pred_mu_d @ w_sp_glom))
            s_cl_act = float(-(pred_mu_d @ w_cl_act))
            s_cl_nr2 = float(-(pred_mu_d @ w_cl_nr2))
            s_cl_rem = float(-(pred_mu_d @ w_cl_rem))
            s_comp = float(-(pred_mu_d @ w_comp))
            s_comp_true = float(-(true_mu_d @ w_comp))
            s_sp_true = float(-(true_mu_d @ w_sp))
            s_cl_act_true = float(-(true_mu_d @ w_cl_act))

            sigma_comp = float(np.sqrt(np.sum((w_comp * pred_std_d) ** 2)))
            z90 = 1.6448536269514722
            lcb90_comp = s_comp - z90 * sigma_comp
            z_comp = s_comp / max(sigma_comp, 1e-8)
            true_rmse_d = float(np.sqrt(np.mean((true_mu_d - pred_mu_d) ** 2)))

            moa_rec = moa_lookup.get(drug, {"moa": "", "n_targets": 0, "top_targets": []})
            drug_rows.append(
                {
                    "drug": drug,
                    "n_conds": int(len(idx)),
                    "global_u_hat": round(global_u, 5),
                    "sigma_comp": round(sigma_comp, 5),
                    "score_composite_pred": round(s_comp, 5),
                    "lcb90_composite": round(lcb90_comp, 5),
                    "z_composite": round(z_comp, 3),
                    "score_spatial_sle_pred": round(s_sp, 5),
                    "score_spatial_glom_pred": round(s_sp_glom, 5),
                    "score_clin_glom_active_pred": round(s_cl_act, 5),
                    "score_clin_glom_nr2_pred": round(s_cl_nr2, 5),
                    "score_clin_glom_remiss_pred": round(s_cl_rem, 5),
                    "oracle_true_composite": round(s_comp_true, 5),
                    "oracle_true_spatial_sle": round(s_sp_true, 5),
                    "oracle_true_clin_active": round(s_cl_act_true, 5),
                    "oracle_abs_err_composite": round(abs(s_comp - s_comp_true), 5),
                    "oracle_gene_rmse": round(true_rmse_d, 5),
                    "posthoc_moa": moa_rec["moa"],
                    "posthoc_n_targets": moa_rec["n_targets"],
                    "posthoc_targets": ", ".join(moa_rec["top_targets"]),
                }
            )

        df_cand = pd.DataFrame(drug_rows)
        # Assign strict pre-hoc risk tiers strictly by global_u_hat quantiles (50% / 70%)
        q50 = float(np.percentile(df_cand["global_u_hat"], 50))
        q70 = float(np.percentile(df_cand["global_u_hat"], 70))

        def assign_tier(u: float) -> str:
            if u <= q50:
                return "Tier1_HighConf"
            if u <= q70:
                return "Tier2_Moderate"
            return "Tier3_Abstained"

        df_cand["risk_tier"] = df_cand["global_u_hat"].apply(assign_tier)
        df_cand = df_cand.sort_values("lcb90_composite", ascending=False).reset_index(drop=True)
        df_cand.to_csv(OUT_DIR / f"ln_candidates_{lineage_label}.csv", index=False)

        # Tier-wise quantitative validation summary
        tier_stats = {}
        for tname in ["Tier1_HighConf", "Tier2_Moderate", "Tier3_Abstained"]:
            sub = df_cand[df_cand["risk_tier"] == tname]
            rho_t = float(stats.spearmanr(sub["score_composite_pred"], sub["oracle_true_composite"]).statistic)
            tier_stats[tname] = {
                "n_drugs": int(len(sub)),
                "mean_global_u": round(float(sub["global_u_hat"].mean()), 5),
                "mean_oracle_gene_rmse": round(float(sub["oracle_gene_rmse"].mean()), 5),
                "mean_oracle_comp_err": round(float(sub["oracle_abs_err_composite"].mean()), 5),
                "spearman_pred_vs_true_comp": round(rho_t, 4),
            }

        # Top-15 Tier1+2 (Accepted) ranked by LCB90 vs Top-15 Tier3 (Abstained) warning examples
        accepted = df_cand[df_cand["risk_tier"].isin(["Tier1_HighConf", "Tier2_Moderate"])].sort_values(
            "lcb90_composite", ascending=False
        )
        abstained = df_cand[df_cand["risk_tier"] == "Tier3_Abstained"].sort_values(
            "score_composite_pred", ascending=False
        )
        candidate_tables[f"{lineage_label}_top15_accepted_lcb90"] = accepted.head(15).to_dict("records")
        candidate_tables[f"{lineage_label}_top10_abstained_warnings"] = abstained.head(10).to_dict("records")

        # Identify top reversed LN genes driven by the Top-10 High-Confidence Accepted drugs
        top10_drugs = set(accepted.head(10)["drug"].tolist())
        top_mask = sub_meta["sm_name"].isin(top10_drugs).to_numpy()
        mean_top_pred = yp_c[top_mask].mean(axis=0)
        mean_top_true = yt_c[top_mask].mean(axis=0)

        # Cross-reference with GSE294965 spatial DE (SLE vs Ctrl, SLE vs ANCA, Glom vs Interst) & GSE200306 Glom DE
        sp_de = gse294965["de_results"][
            "Spatial_Myeloid_SLE_vs_Ctrl" if lineage_label == "Myeloid" else "Spatial_B_Plasma_SLE_vs_Ctrl"
        ]["de_table"].set_index("gene")
        sp_anca = gse294965["de_results"][
            "Spatial_Myeloid_SLE_vs_ANCA" if lineage_label == "Myeloid" else "Spatial_B_SLE_vs_ANCA"
        ]["de_table"].set_index("gene")
        sp_glom_enr = gse294965["de_results"]["Spatial_Myeloid_SLE_Glom_vs_Interst"]["de_table"].set_index("gene")
        cl_glom = gse200306["tables"]["Glom"].set_index("Name")

        gene_rows = []
        for idx_g, gname in enumerate(op3_genes):
            if abs(w_comp[idx_g]) <= 0:
                continue
            rev_contrib_pred = float(-w_comp[idx_g] * mean_top_pred[idx_g])
            rev_contrib_true = float(-w_comp[idx_g] * mean_top_true[idx_g])
            sp_lfc = float(sp_de.loc[gname, "log1p_diff"]) if gname in sp_de.index else float("nan")
            sp_fdr = float(sp_de.loc[gname, "fdr"]) if gname in sp_de.index else float("nan")
            anca_lfc = float(sp_anca.loc[gname, "log1p_diff"]) if gname in sp_anca.index else float("nan")
            glom_lfc = float(sp_glom_enr.loc[gname, "log1p_diff"]) if gname in sp_glom_enr.index else float("nan")
            cr21_est = float(cl_glom.loc[gname, "CR2_vs_CR1_est"]) if gname in cl_glom.index else float("nan")
            cr21_p = float(cl_glom.loc[gname, "p.CR2_vs_CR1_est"]) if gname in cl_glom.index else float("nan")
            nr2n_est = float(cl_glom.loc[gname, "NR2_vs_Normal_est"]) if gname in cl_glom.index else float("nan")
            gene_rows.append(
                {
                    "gene": gname,
                    "pred_delta_top10": round(float(mean_top_pred[idx_g]), 4),
                    "true_delta_top10": round(float(mean_top_true[idx_g]), 4),
                    "reversal_contrib_pred": round(rev_contrib_pred, 5),
                    "reversal_contrib_true": round(rev_contrib_true, 5),
                    "spatial_sle_vs_ctrl_diff": None if math.isnan(sp_lfc) else round(sp_lfc, 4),
                    "spatial_sle_fdr": None if math.isnan(sp_fdr) else float(f"{sp_fdr:.2e}"),
                    "spatial_sle_vs_anca_diff": None if math.isnan(anca_lfc) else round(anca_lfc, 4),
                    "spatial_glom_vs_interst_diff": None if math.isnan(glom_lfc) else round(glom_lfc, 4),
                    "clin_glom_cr2_vs_cr1": None if math.isnan(cr21_est) else round(cr21_est, 4),
                    "clin_glom_cr2_vs_cr1_p": None if math.isnan(cr21_p) else float(f"{cr21_p:.2e}"),
                    "clin_glom_nr2_vs_norm": None if math.isnan(nr2n_est) else round(nr2n_est, 4),
                }
            )
        df_g = pd.DataFrame(gene_rows).sort_values("reversal_contrib_pred", ascending=False)
        df_g.to_csv(OUT_DIR / f"ln_top_reversed_genes_{lineage_label}.csv", index=False)
        top_reversed_genes[lineage_label] = df_g.head(25).to_dict("records")

        # Overall drug-level screening correlation & Tier-1/2 vs Tier-3 Mann-Whitney test
        mw_u, mw_p = stats.mannwhitneyu(
            df_cand.loc[df_cand["risk_tier"] == "Tier1_HighConf", "oracle_gene_rmse"],
            df_cand.loc[df_cand["risk_tier"] == "Tier3_Abstained", "oracle_gene_rmse"],
            alternative="less",
        )
        screening_summary[lineage_label] = {
            "n_drugs": int(len(df_cand)),
            "u_q50": round(q50, 5),
            "u_q70": round(q70, 5),
            "tier_stats": tier_stats,
            "tier1_vs_tier3_rmse_mannwhitney_p": float(f"{mw_p:.3e}"),
            "all_drug_spearman_pred_vs_true": round(
                float(stats.spearmanr(df_cand["score_composite_pred"], df_cand["oracle_true_composite"]).statistic), 4
            ),
            "top15_accepted_mean_true_comp": round(float(accepted.head(15)["oracle_true_composite"].mean()), 5),
            "top15_unfiltered_point_mean_true_comp": round(
                float(df_cand.sort_values("score_composite_pred", ascending=False).head(15)["oracle_true_composite"].mean()),
                5,
            ),
            "top15_accepted_mean_oracle_rmse": round(float(accepted.head(15)["oracle_gene_rmse"].mean()), 5),
            "top15_unfiltered_point_mean_oracle_rmse": round(
                float(df_cand.sort_values("score_composite_pred", ascending=False).head(15)["oracle_gene_rmse"].mean()),
                5,
            ),
        }

    # Save spatial DE summary metadata (lightweight)
    spatial_summary = {
        k: {
            "n_biopsies_a": v["n_biopsies_a"],
            "n_biopsies_b": v["n_biopsies_b"],
            "n_overlap_genes": v["n_overlap_genes"],
            "n_fdr05": v["n_fdr05"],
            "raw_l2_norm": v["raw_l2_norm"],
            "top10_up": v["de_table"].sort_values("log1p_diff", ascending=False).head(10)[
                ["gene", "log1p_diff", "welch_t", "fdr"]
            ].to_dict("records"),
        }
        for k, v in gse294965["de_results"].items()
    }

    bundle = {
        "elapsed_sec": round(time.time() - t_start, 2),
        "gse200306_signatures": gse200306["meta"],
        "gse294965_spatial_de": spatial_summary,
        "cross_cohort_concordance": cross_cohort_checks,
        "ln_signature_benchmark": benchmark_results,
        "ln_signature_paired_bootstrap_2000": bootstrap_results,
        "drug_screening_summary": screening_summary,
        "candidate_shortlists": candidate_tables,
        "top_reversed_genes": top_reversed_genes,
    }
    (OUT_DIR / "stage3_ln_case_study_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nSTAGE3_LN_PART124_DONE in {time.time()-t_start:.1f}s -> {OUT_DIR / 'stage3_ln_case_study_bundle.json'}", flush=True)


if __name__ == "__main__":
    main()
