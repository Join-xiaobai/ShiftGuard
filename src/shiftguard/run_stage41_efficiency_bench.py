#!/usr/bin/env python3
"""Stage 4.1 Computational Efficiency & Scalability Benchmark on RTX 3090.

Measures real ShiftGuard (routeA_final_full) wall-clock training time, single-batch &
per-condition inference latency, peak GPU VRAM, and low-rank (K=64) vs dense (GxG)
residual covariance propagation scalability across G in {500, 1000, 2416, 5000, 10000}.
Strictly read-only with respect to saved Stage 1 predictions.
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common_features import encode_cell_descriptions, featurize_smiles, fit_ctrl_pca, get_split_masks
import run_route_a_final as raf


def bench_dataset(ds: str, base: Path, device: torch.device) -> dict:
    proc = base / "data" / "processed" / ds
    if ds == "op3":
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
        [f"{d}@{float(ds_v):.4g}" for d, ds_v in zip(meta["sm_name"].astype(str), meta[dose_col].astype(float))],
        dtype=object,
    )
    cells_all = meta[cell_col].astype(str).to_numpy()
    drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)
    minilm_dir = base / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
    try:
        cell_emb_map = encode_cell_descriptions(meta[cell_col].astype(str).tolist(), minilm_dir)
        cell_sem = np.vstack([cell_emb_map[str(c)] for c in meta[cell_col]]).astype(np.float32)
    except Exception:
        rng_emb = np.random.default_rng(42)
        uniq_c = sorted(set(meta[cell_col].astype(str).tolist()))
        cmap = {}
        for cname in uniq_c:
            v = rng_emb.standard_normal(384).astype(np.float32)
            cmap[cname] = v / (np.linalg.norm(v) + 1e-8)
        cell_sem = np.vstack([cmap[str(c)] for c in meta[cell_col]]).astype(np.float32)

    split_cfg = json.loads((proc / "splits" / f"{ds}_double_ood_seed42.json").read_text())
    tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=42)
    ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
    cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
    cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
    ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)
    cf_mod = raf.fit_crossfit_reliability_module(
        drug_dose_keys[tr_m], drugs_all[tr_m], cells_all[tr_m],
        drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m], seed=42,
    )
    anchor_va, cf_va = raf.query_crossfit_module(
        cf_mod, drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m]
    )
    anchor_te, cf_te = raf.query_crossfit_module(
        cf_mod, drug_dose_keys[te_m], cells_all[te_m], drug_all[te_m], ctrl_expr[te_m]
    )
    t_cf = time.perf_counter() - t0

    t1 = time.perf_counter()
    te_pred, te_std, cal_info = raf.train_and_eval_final_variant(
        ctrl_z[tr_m], cell_sem[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m],
        ctrl_z[va_m], cell_sem[va_m], drug_all[va_m], ctrl_expr[va_m], y_delta[va_m],
        ctrl_z[te_m], cell_sem[te_m], drug_all[te_m], ctrl_expr[te_m],
        cf_mod=cf_mod, anchor_va=anchor_va, cf_va=cf_va,
        anchor_te=anchor_te, cf_te=cf_te,
        variant="full", seed=42, device=device,
    )
    torch.cuda.synchronize(device)
    t_nn_cal = time.perf_counter() - t1
    train_wall_s = t_cf + t_nn_cal
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Benchmark 5-member ensemble GPU & CPU forward inference latency (exact RiskControlledPerturbNetFinal)
    G = y_delta.shape[1]
    ctrl_dim = ctrl_z.shape[1]
    sem_dim = cell_sem.shape[1]
    drug_dim = drug_all.shape[1]

    n_batch = int(te_m.sum())
    x_cz = torch.randn(n_batch, ctrl_dim, device=device)
    x_sem = torch.randn(n_batch, sem_dim, device=device)
    x_d = torch.randn(n_batch, drug_dim, device=device)
    s_c = torch.rand(n_batch, device=device)
    s_d = torch.rand(n_batch, device=device)
    x_clr = torch.randn(n_batch, G, device=device) * 0.2

    models_gpu = [
        raf.RiskControlledPerturbNetFinal(ctrl_dim, sem_dim, drug_dim, G, use_shift_gate=True).to(device).eval()
        for _ in range(5)
    ]
    n_params_1 = sum(p.numel() for p in models_gpu[0].parameters())

    # Warmup + measure GPU batch inference (5-member ensemble)
    with torch.no_grad():
        for _ in range(5):
            for m in models_gpu:
                _ = m(x_cz, x_sem, x_d, s_c, s_d, x_clr)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        reps = 50
        for _ in range(reps):
            mus, lvs = [], []
            for m in models_gpu:
                mu, lv, _, _ = m(x_cz, x_sem, x_d, s_c, s_d, x_clr)
                mus.append(mu); lvs.append(lv)
            mu_stack = torch.stack(mus, dim=0)
            _ = mu_stack.mean(dim=0)
            _ = torch.sqrt(mu_stack.var(dim=0, unbiased=False) + torch.exp(torch.stack(lvs, dim=0)).mean(dim=0))
        torch.cuda.synchronize(device)
        gpu_batch_ms = (time.perf_counter() - t0) * 1000.0 / reps

        # Single-sample GPU latency (batch=1)
        x1_cz, x1_sem, x1_d, s1_c, s1_d, x1_clr = x_cz[:1], x_sem[:1], x_d[:1], s_c[:1], s_d[:1], x_clr[:1]
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            for m in models_gpu:
                _ = m(x1_cz, x1_sem, x1_d, s1_c, s1_d, x1_clr)
        torch.cuda.synchronize(device)
        gpu_single_ms = (time.perf_counter() - t0) * 1000.0 / reps

    # CPU batch inference
    models_cpu = [m.to("cpu") for m in models_gpu]
    xcz_cpu, xsem_cpu, xd_cpu = x_cz.cpu(), x_sem.cpu(), x_d.cpu()
    sc_cpu, sd_cpu, xclr_cpu = s_c.cpu(), s_d.cpu(), x_clr.cpu()
    with torch.no_grad():
        for m in models_cpu:
            _ = m(xcz_cpu, xsem_cpu, xd_cpu, sc_cpu, sd_cpu, xclr_cpu)
        t0 = time.perf_counter()
        for _ in range(10):
            for m in models_cpu:
                _ = m(xcz_cpu, xsem_cpu, xd_cpu, sc_cpu, sd_cpu, xclr_cpu)
        cpu_batch_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    return {
        "dataset": ds,
        "n_genes": int(G),
        "n_train": int(tr_m.sum()),
        "n_val": int(va_m.sum()),
        "n_test": int(te_m.sum()),
        "params_per_member": int(n_params_1),
        "params_5member_ensemble": int(5 * n_params_1),
        "pca_crossfit_sec": round(t_cf, 2),
        "ensemble_cal_sec": round(t_nn_cal, 2),
        "train_wall_sec_single_seed": round(train_wall_s, 2),
        "peak_gpu_vram_mb": round(peak_vram_mb, 1),
        "gpu_infer_batch_ms": round(gpu_batch_ms, 3),
        "gpu_infer_per_cond_ms": round(gpu_batch_ms / n_batch, 4),
        "gpu_infer_single_sample_ms": round(gpu_single_ms, 3),
        "cpu_infer_batch_ms": round(cpu_batch_ms, 2),
        "cpu_infer_per_cond_ms": round(cpu_batch_ms / n_batch, 4),
    }


def bench_cov_scalability(device: torch.device) -> list[dict]:
    """Compare O(GK) low-rank (K=64) vs O(G^2) dense covariance propagation across gene counts."""
    N, P, K = 140, 7, 64
    rows = []
    for G in [500, 1000, 2416, 5000, 10000]:
        torch.manual_seed(42)
        L = torch.randn(G, K, device=device, dtype=torch.float32)
        d = torch.ones(G, device=device, dtype=torch.float32)
        W = torch.randn(P, G, device=device, dtype=torch.float32)
        S = torch.rand(N, G, device=device, dtype=torch.float32) + 0.1

        # Low-rank GPU
        for _ in range(5):
            for p in range(P):
                ws = S * W[p]
                proj = ws @ L
                _ = (ws * ws * d).sum(dim=1) + 0.75 * (proj * proj).sum(dim=1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(30):
            for p in range(P):
                ws = S * W[p]
                proj = ws @ L
                _ = (ws * ws * d).sum(dim=1) + 0.75 * (proj * proj).sum(dim=1)
        torch.cuda.synchronize(device)
        gpu_lr_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

        # Dense GPU
        R = torch.diag(d) + 0.75 * (L @ L.T)
        for _ in range(3):
            for p in range(P):
                ws = S * W[p]
                _ = ((ws @ R) * ws).sum(dim=1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(30):
            for p in range(P):
                ws = S * W[p]
                _ = ((ws @ R) * ws).sum(dim=1)
        torch.cuda.synchronize(device)
        gpu_dn_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        del R
        torch.cuda.empty_cache()

        # Low-rank vs dense CPU (numpy float64)
        Ln = L.cpu().numpy().astype(np.float64)
        dn = d.cpu().numpy().astype(np.float64)
        Wn = W.cpu().numpy().astype(np.float64)
        Sn = S.cpu().numpy().astype(np.float64)
        t0 = time.perf_counter()
        for _ in range(3):
            for p in range(P):
                ws = Sn * Wn[p]
                proj = ws @ Ln
                _ = np.sum(ws * ws * dn, axis=1) + 0.75 * np.sum(proj * proj, axis=1)
        cpu_lr_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        if G <= 5000:
            Rn = np.diag(dn) + 0.75 * (Ln @ Ln.T)
            t0 = time.perf_counter()
            for _ in range(2):
                for p in range(P):
                    ws = Sn * Wn[p]
                    _ = np.sum((ws @ Rn) * ws, axis=1)
            cpu_dn_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
            del Rn
        else:
            cpu_dn_ms = None

        mem_lr_mb = (G * K + G) * 8 / (1024 ** 2)
        mem_dn_mb = (G * G) * 8 / (1024 ** 2)
        rows.append({
            "G": G, "K": K, "N_cond": N, "P_pathways": P,
            "gpu_low_rank_ms": round(gpu_lr_ms, 3),
            "gpu_dense_ms": round(gpu_dn_ms, 3),
            "gpu_speedup_x": round(gpu_dn_ms / gpu_lr_ms, 1),
            "cpu_low_rank_ms": round(cpu_lr_ms, 2),
            "cpu_dense_ms": round(cpu_dn_ms, 2) if cpu_dn_ms is not None else None,
            "cpu_speedup_x": round(cpu_dn_ms / cpu_lr_ms, 1) if cpu_dn_ms is not None else None,
            "param_mem_low_rank_mb": round(mem_lr_mb, 3),
            "param_mem_dense_mb": round(mem_dn_mb, 2),
            "mem_reduction_x": round(mem_dn_mb / mem_lr_mb, 1),
        })
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    out = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch": torch.__version__,
        },
        "datasets": {
            "op3": bench_dataset("op3", base, device),
            "sciplex3": bench_dataset("sciplex3", base, device),
        },
        "covariance_scalability": bench_cov_scalability(device),
    }
    out_p = base / "results" / "stage41_efficiency_bench.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
