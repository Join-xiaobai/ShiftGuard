#!/usr/bin/env python3
"""Stage 3 Part 3 — Explicit Disease-State Shift Stress Test (Healthy PBMC -> Mild LN -> Glomerular LN).

Uses the EXACT frozen pure-inductive Stage 1 Final code (`run_route_a_final.py`, zero changes to
architecture, training, or calibration) trained strictly on OP3 T/NK cells (`unseen_cell_context`,
seed=42), then deploys it zero-shot onto progressively LN-shifted Myeloid and B-cell baseline
control profiles constructed from GSE294965 biopsy-level SLE vs Ctrl Xenium spatial shifts:
  x_ctrl(alpha) = max(0, x_ctrl_PBMC + alpha * Delta_LN_Xenium)
for alpha in [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00].

Compares:
  1. `routeA_final_full` (3-module pure inductive with monotone b_cell >= 0)
  2. `routeA_final_no_shift_cal` (raw ensemble std without monotone shift calibration)
  3. `routeA_final_no_shift_gate` (without shift-gated predictor attenuation)
Across authentic SLE Whole-Kidney, SLE Glomerular-Niche, ANCA Glomerulonephritis, and
norm-matched Random Orthogonal shift controls.
"""

from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
MVP_DIR = SCRIPT_DIR.parent / "mvp"
if str(MVP_DIR) not in sys.path:
    sys.path.insert(0, str(MVP_DIR))

from common_features import encode_cell_descriptions, featurize_smiles, fit_ctrl_pca, get_split_masks  # noqa: E402
from run_route_a_final import (  # noqa: E402
    RiskControlledPerturbNetFinal,
    apply_monotone_convex_calibrator,
    bound_shift,
    compute_knn_shift_distances,
    fit_crossfit_reliability_module,
    fit_fallback_weight_val_only,
    fit_monotone_convex_calibrator,
    query_crossfit_module,
    set_seed,
)

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
PROC_OP3 = BASE / "data" / "processed" / "op3"
OUT_DIR = BASE / "results" / "stage3_ln_case_study"


def fit_frozen_ensemble_and_stress_test(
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
    cf_mod: dict[str, Any],
    anchor_va: np.ndarray,
    cf_va: np.ndarray,
    pca: Any,
    cz_mean: np.ndarray,
    cz_std: np.ndarray,
    te_base_ctrl: np.ndarray,
    te_sem: np.ndarray,
    te_drug: np.ndarray,
    te_drug_keys: np.ndarray,
    te_cells: np.ndarray,
    shift_vectors: dict[str, np.ndarray],
    alphas: list[float],
    variant: str,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    use_shift_gate = variant != "no_shift_gate"
    use_shift_cal = variant != "no_shift_cal"

    cell_tr_c = np.hstack([ctrl_z_tr, sem_tr])
    cell_va_c = np.hstack([ctrl_z_va, sem_va])

    dc_tr_raw = compute_knn_shift_distances(cell_tr_c, cell_tr_c, k=8, metric="euclidean", exclude_self=True)
    dc_va_raw = compute_knn_shift_distances(cell_tr_c, cell_va_c, k=8, metric="euclidean")
    dc_med = float(np.median(dc_tr_raw))
    dc_iqr = max(float(np.percentile(dc_tr_raw, 75) - np.percentile(dc_tr_raw, 25)), 1e-3)
    s_cell_tr = bound_shift(dc_tr_raw, dc_med, dc_iqr)
    s_cell_va = bound_shift(dc_va_raw, dc_med, dc_iqr)

    dd_tr_raw = compute_knn_shift_distances(drug_tr, drug_tr, k=8, metric="cosine", exclude_self=True)
    dd_va_raw = compute_knn_shift_distances(drug_tr, drug_va, k=8, metric="cosine")
    dd_te_raw = compute_knn_shift_distances(drug_tr, te_drug, k=8, metric="cosine")
    dd_med = float(np.median(dd_tr_raw))
    dd_iqr = max(float(np.percentile(dd_tr_raw, 75) - np.percentile(dd_tr_raw, 25)), 1e-3)
    s_drug_tr = bound_shift(dd_tr_raw, dd_med, dd_iqr)
    s_drug_va = bound_shift(dd_va_raw, dd_med, dd_iqr)
    s_drug_te = bound_shift(dd_te_raw, dd_med, dd_iqr)

    eps_expr = 0.05
    tr_ctrl_bar = np.maximum(ctrl_expr_tr.mean(axis=0, keepdims=True), 0.0).astype(np.float32)
    lr_tr = np.clip(np.log((np.maximum(ctrl_expr_tr, 0.0) + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)
    lr_va = np.clip(np.log((np.maximum(ctrl_expr_va, 0.0) + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)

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

    models_trained = []
    va_mus, va_vars = [], []
    n_members = 5
    epochs = 90
    batch_size = 64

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
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = None
        bad = 0
        for ep in range(epochs):
            model.train()
            for cz_b, se_b, dr_b, sc_b, sd_b, lr_b, y_b in loader:
                cz_b, se_b, dr_b = cz_b.to(device), se_b.to(device), dr_b.to(device)
                sc_b, sd_b, lr_b, y_b = sc_b.to(device), sd_b.to(device), lr_b.to(device), y_b.to(device)
                if use_shift_gate:
                    sc_in = torch.clamp(sc_b + 0.08 * torch.rand_like(sc_b), 0.0, 1.0)
                    sd_in = torch.clamp(sd_b + 0.08 * torch.rand_like(sd_b), 0.0, 1.0)
                else:
                    sc_in, sd_in = sc_b, sd_b
                mu, logvar, _, ctrl_rec = model(cz_b, se_b, dr_b, sc_in, sd_in, lr_b)
                sq = (y_b - mu) ** 2
                loss = 0.65 * sq.mean() + 0.35 * 0.5 * (logvar + sq * torch.exp(-logvar)).mean() + 0.04 * F.mse_loss(ctrl_rec, cz_b)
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
                if bad >= 18 and ep >= 25:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            v_mu, v_lv, _, _ = model(cz_va_t, se_va_t, dr_va_t, sc_va_t, sd_va_t, lr_va_t)
            va_mus.append((v_mu.cpu().numpy() * y_scale).astype(np.float32))
            va_vars.append((np.exp(v_lv.cpu().numpy()) * (y_scale**2)).astype(np.float32))
        models_trained.append(model)

    va_mu_stack = np.stack(va_mus, axis=0)
    va_var_stack = np.stack(va_vars, axis=0)
    va_pred_neural = va_mu_stack.mean(axis=0).astype(np.float32)
    va_ens_std = np.sqrt(np.maximum(va_mu_stack.var(axis=0) + va_var_stack.mean(axis=0), 1e-8)).astype(np.float32)

    s_joint_va = 0.5 * (s_cell_va + s_drug_va)
    trust = float(cf_mod.get("anchor_trust_cell", 0.0))
    g_mu = y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    if use_shift_gate:
        safe_anchor_va = trust * anchor_va + (1.0 - trust) * g_mu
        gamma_fb = fit_fallback_weight_val_only(y_va, va_pred_neural, safe_anchor_va, s_joint_va)
        w_va = (gamma_fb * (0.20 + 0.80 * s_joint_va))[:, None].astype(np.float32)
        va_pred = (1.0 - w_va) * va_pred_neural + w_va * safe_anchor_va
    else:
        gamma_fb = 0.0
        va_pred = va_pred_neural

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
            use_cf_fusion=True,
        )
    else:
        cal_info = {"b0": 0.0, "tau": 1.0, "lam": 0.0, "w_ens": 1.0, "w_cf": 0.0, "b_cell": 0.0, "b_drug": 0.0}
    cal_info["gamma_fb"] = gamma_fb

    # Learned mean shift decay rates across the 5 frozen members
    mean_dc_rate = float(np.mean([float(F.softplus(m.shift_decay_cell).item()) for m in models_trained]))
    mean_dd_rate = float(np.mean([float(F.softplus(m.shift_decay_drug).item()) for m in models_trained]))

    # Forward-only stress test across all shift regimes and alpha severities
    se_te_t = torch.from_numpy(te_sem).to(device)
    dr_te_t = torch.from_numpy(te_drug).to(device)
    sd_te_t = torch.from_numpy(s_drug_te).to(device)

    curves: dict[str, list[dict[str, float]]] = {}
    tau70_ref: float | None = None

    for regime_name, shift_mat in shift_vectors.items():
        curves[regime_name] = []
        for alpha in alphas:
            ctrl_shifted = np.maximum(te_base_ctrl + float(alpha) * shift_mat, 0.0).astype(np.float32)
            cz_s = pca.transform(ctrl_shifted).astype(np.float32)
            cz_s = np.clip((cz_s - cz_mean) / cz_std, -6.0, 6.0)
            cell_s_c = np.hstack([cz_s, te_sem])
            dc_s_raw = compute_knn_shift_distances(cell_tr_c, cell_s_c, k=8, metric="euclidean")
            sc_s = bound_shift(dc_s_raw, dc_med, dc_iqr)
            lr_s = np.clip(np.log((ctrl_shifted + eps_expr) / (tr_ctrl_bar + eps_expr)), -1.5, 1.5).astype(np.float32)

            anchor_s, cf_s = query_crossfit_module(cf_mod, te_drug_keys, te_cells, te_drug, ctrl_shifted)

            cz_t = torch.from_numpy(cz_s).to(device)
            sc_t = torch.from_numpy(sc_s).to(device)
            lr_t = torch.from_numpy(lr_s).to(device)

            mus, vrs = [], []
            with torch.no_grad():
                for model in models_trained:
                    t_mu, t_lv, _, _ = model(cz_t, se_te_t, dr_te_t, sc_t, sd_te_t, lr_t)
                    mus.append((t_mu.cpu().numpy() * y_scale).astype(np.float32))
                    vrs.append((np.exp(t_lv.cpu().numpy()) * (y_scale**2)).astype(np.float32))
            mu_stack = np.stack(mus, axis=0)
            vr_stack = np.stack(vrs, axis=0)
            pred_neural = mu_stack.mean(axis=0)
            ens_std = np.sqrt(np.maximum(mu_stack.var(axis=0) + vr_stack.mean(axis=0), 1e-8)).astype(np.float32)

            s_joint = 0.5 * (sc_s + s_drug_te)
            if use_shift_gate:
                w_fb = (gamma_fb * (0.20 + 0.80 * s_joint)).astype(np.float32)
                gate_ctx = np.exp(-mean_dc_rate * sc_s - mean_dd_rate * s_drug_te)
                safe_anchor = trust * anchor_s + (1.0 - trust) * g_mu
                pred_final = (1.0 - w_fb[:, None]) * pred_neural + w_fb[:, None] * safe_anchor
            else:
                w_fb = np.zeros_like(sc_s)
                gate_ctx = np.ones_like(sc_s)
                pred_final = pred_neural

            if use_shift_cal:
                cal_std = apply_monotone_convex_calibrator(ens_std, cf_s, sc_s, s_drug_te, cal_info)
            else:
                cal_std = ens_std

            cond_u = np.sqrt(np.mean(cal_std**2, axis=1))
            if tau70_ref is None and alpha == 0.0:
                tau70_ref = float(np.percentile(cond_u, 70))

            abstain_rate = float(np.mean(cond_u > tau70_ref)) if tau70_ref is not None else 0.30
            pred_l2 = float(np.mean(np.sqrt(np.mean(pred_final**2, axis=1))))

            curves[regime_name].append(
                {
                    "alpha": float(alpha),
                    "d_cell_raw_mean": round(float(np.mean(dc_s_raw)), 4),
                    "s_cell_bounded_mean": round(float(np.mean(sc_s)), 4),
                    "gate_ctx_mean": round(float(np.mean(gate_ctx)), 4),
                    "fallback_w_mean": round(float(np.mean(w_fb)), 4),
                    "ens_std_rms_mean": round(float(np.mean(np.sqrt(np.mean(ens_std**2, axis=1)))), 5),
                    "cal_std_rms_mean": round(float(np.mean(cond_u)), 5),
                    "cal_std_p90": round(float(np.percentile(cond_u, 90)), 5),
                    "abstain_rate_at_healthy_tau70": round(abstain_rate, 4),
                    "pred_rms_norm": round(pred_l2, 5),
                }
            )

    return {
        "variant": variant,
        "cal_info": cal_info,
        "tau70_healthy_ref": round(float(tau70_ref or 0.0), 5),
        "mean_shift_decay_cell": round(mean_dc_rate, 4),
        "mean_shift_decay_drug": round(mean_dd_rate, 4),
        "curves": curves,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Stage 3 Part 3] Disease-State Shift Stress Test on {device} ===", flush=True)

    meta = pd.read_csv(PROC_OP3 / "op3_donor_meta.csv")
    y_delta = np.load(PROC_OP3 / "op3_donor_delta.npy").astype(np.float32)
    ctrl_expr = np.load(PROC_OP3 / "op3_donor_ctrl.npy").astype(np.float32)
    cell_col, donor_col, dose_col = "cell_type_orig", "donor_id", "dose_uM"

    drugs_all = meta["sm_name"].astype(str).to_numpy()
    drug_dose_keys = np.array(
        [f"{d}@{float(ds):.4g}" for d, ds in zip(meta["sm_name"].astype(str), meta[dose_col].astype(float))],
        dtype=object,
    )
    cells_all = meta[cell_col].astype(str).to_numpy()
    drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    minilm_dir = BASE / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
    cell_emb_map = encode_cell_descriptions(meta[cell_col].astype(str).tolist(), minilm_dir)
    cell_sem = np.vstack([cell_emb_map[str(c)] for c in meta[cell_col]]).astype(np.float32)

    seed = 42
    split_cfg = json.loads((PROC_OP3 / "splits" / f"op3_unseen_cell_context_seed{seed}.json").read_text())
    tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)

    pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=seed)
    ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
    cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
    cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
    ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

    cf_mod = fit_crossfit_reliability_module(
        drug_dose_keys[tr_m], drugs_all[tr_m], cells_all[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m], seed=seed
    )
    anchor_va, cf_va = query_crossfit_module(
        cf_mod, drug_dose_keys[va_m], cells_all[va_m], drug_all[va_m], ctrl_expr[va_m]
    )

    # Load GSE294965 biopsy-level spatial shifts computed in Part 1
    sh = np.load(OUT_DIR / "ln_spatial_shifts_op3_2416.npz", allow_pickle=True)
    te_cells = cells_all[te_m]
    n_te, n_g = ctrl_expr[te_m].shape
    is_mye = (te_cells == "Myeloid cells")[:, None]

    # Build lineage-matched spatial shift matrices for held-out Myeloid & B conditions
    sle_whole = np.where(is_mye, sh["myeloid_sle_vs_ctrl"][None, :], sh["b_sle_vs_ctrl"][None, :]).astype(np.float32)
    sle_glom = np.where(is_mye, sh["myeloid_glom_sle_vs_ctrl"][None, :], sh["b_glom_sle_vs_ctrl"][None, :]).astype(
        np.float32
    )
    anca_ctrl = np.repeat(sh["myeloid_anca_vs_ctrl"][None, :], n_te, axis=0).astype(np.float32)

    # Norm-matched random shift on the exact same 403 Xenium genes (negative direction control)
    rng = np.random.default_rng(2026)
    nz_mask = np.abs(sh["myeloid_sle_vs_ctrl"]) > 0
    rand_vec = np.zeros(n_g, dtype=np.float32)
    raw_r = rng.standard_normal(int(nz_mask.sum())).astype(np.float32)
    raw_r = raw_r * (np.linalg.norm(sh["myeloid_sle_vs_ctrl"]) / max(np.linalg.norm(raw_r), 1e-8))
    rand_vec[nz_mask] = raw_r
    rand_mat = np.repeat(rand_vec[None, :], n_te, axis=0)

    shift_vectors = {
        "SLE_WholeKidney_LineageMatched": sle_whole,
        "SLE_GlomerularNiche_LineageMatched": sle_glom,
        "ANCA_Glomerulonephritis_Ctrl": anca_ctrl,
        "Random_NormMatched_403Genes": rand_mat,
    }
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

    results: dict[str, Any] = {"alphas": alphas, "variants": {}}
    for variant in ["full", "no_shift_cal", "no_shift_gate"]:
        tv = time.time()
        res_v = fit_frozen_ensemble_and_stress_test(
            ctrl_z[tr_m], cell_sem[tr_m], drug_all[tr_m], ctrl_expr[tr_m], y_delta[tr_m],
            ctrl_z[va_m], cell_sem[va_m], drug_all[va_m], ctrl_expr[va_m], y_delta[va_m],
            cf_mod=cf_mod,
            anchor_va=anchor_va,
            cf_va=cf_va,
            pca=pca,
            cz_mean=cz_mean,
            cz_std=cz_std,
            te_base_ctrl=ctrl_expr[te_m],
            te_sem=cell_sem[te_m],
            te_drug=drug_all[te_m],
            te_drug_keys=drug_dose_keys[te_m],
            te_cells=te_cells,
            shift_vectors=shift_vectors,
            alphas=alphas,
            variant=variant,
            seed=seed,
            device=device,
        )
        results["variants"][variant] = res_v
        c0 = res_v["curves"]["SLE_GlomerularNiche_LineageMatched"][0]
        c1 = res_v["curves"]["SLE_GlomerularNiche_LineageMatched"][4]
        c2 = res_v["curves"]["SLE_GlomerularNiche_LineageMatched"][-1]
        print(
            f"  [variant={variant:13s}] ({time.time()-tv:.1f}s) GlomNiche SLE alpha=0->1->2: "
            f"s_cell={c0['s_cell_bounded_mean']:.3f}->{c1['s_cell_bounded_mean']:.3f}->{c2['s_cell_bounded_mean']:.3f} | "
            f"gate_ctx={c0['gate_ctx_mean']:.3f}->{c1['gate_ctx_mean']:.3f}->{c2['gate_ctx_mean']:.3f} | "
            f"cal_std={c0['cal_std_rms_mean']:.5f}->{c1['cal_std_rms_mean']:.5f}->{c2['cal_std_rms_mean']:.5f} | "
            f"abstain={c0['abstain_rate_at_healthy_tau70']:.3f}->{c1['abstain_rate_at_healthy_tau70']:.3f}->{c2['abstain_rate_at_healthy_tau70']:.3f}",
            flush=True,
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "stage3_ln_disease_shift_stress.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"STAGE3_LN_PART3_STRESS_DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
