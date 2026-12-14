#!/usr/bin/env python3
"""Stage 2 Wave 2 (PyTorch): Verbatim Official Arc STATE (StateTransitionPerturbationModel).

Runs inside python on identical frozen 3-seed splits (42, 123, 2026)
and identical OP3 (2,416 HVGs) / SciPlex3 (2,000 HVGs) gene universes, importing
`StateTransitionPerturbationModel` verbatim from repos/state/src/state/tx/models/state_transition.py
(bidirectional GPT2 cell-set transformer + geomloss Energy distributional loss).
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))
sys.path.insert(0, str(BASE / "repos" / "state" / "src"))

from common_features import featurize_smiles, get_split_masks  # noqa: E402
from evaluate import evaluate_npz  # noqa: E402
from state.tx.models.state_transition import StateTransitionPerturbationModel  # noqa: E402


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calibrate_std_val_only(
    y_val: np.ndarray,
    mu_val: np.ndarray,
    raw_std_val: np.ndarray,
    raw_std_te: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    err_sq = (y_val - mu_val) ** 2
    floor_var = float(np.mean(err_sq)) * 1e-4
    r_va = np.maximum(raw_std_val.astype(np.float64), 1e-5)
    r_te = np.maximum(raw_std_te.astype(np.float64), 1e-5)
    abs_err = np.abs(y_val.astype(np.float64) - mu_val.astype(np.float64))
    z90 = 1.6448536269514722

    def obj(log_scale: float) -> float:
        s = math.exp(log_scale)
        std = np.sqrt((s * r_va) ** 2 + floor_var)
        nll = float(np.mean(np.log(std) + 0.5 * err_sq / (std**2)))
        half = z90 * std
        is90 = float(np.mean(2.0 * half + (2.0 / 0.10) * np.maximum(abs_err - half, 0.0)))
        return nll + 0.5 * is90

    res = minimize_scalar(obj, bounds=(-2.5, 2.5), method="bounded")
    scale = float(math.exp(res.x))
    cal_std_te = np.sqrt((scale * r_te) ** 2 + floor_var).astype(np.float32)
    return cal_std_te, {"val_scale": round(scale, 5), "floor_var": round(floor_var, 8)}


def _enable_mc_dropout(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def run_state_official(
    ctrl_tr: np.ndarray,
    y_tr: np.ndarray,
    pert_tr: np.ndarray,
    ctrl_va: np.ndarray,
    y_va: np.ndarray,
    pert_va: np.ndarray,
    ctrl_te: np.ndarray,
    pert_te: np.ndarray,
    seed: int,
    device: torch.device,
    cell_set_len: int = 16,
    max_epochs: int = 65,
    batch_sets: int = 16,
    n_mc_draws: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    G = y_tr.shape[1]
    P = pert_tr.shape[1]

    # Standardize perturbation features strictly on train
    p_mean = pert_tr.mean(axis=0, keepdims=True)
    p_std = np.maximum(pert_tr.std(axis=0, keepdims=True), 1e-3)
    pert_tr_n = np.clip((pert_tr - p_mean) / p_std, -6.0, 6.0).astype(np.float32)
    pert_va_n = np.clip((pert_va - p_mean) / p_std, -6.0, 6.0).astype(np.float32)
    pert_te_n = np.clip((pert_te - p_mean) / p_std, -6.0, 6.0).astype(np.float32)

    # Zero-perturbation anchor vector (explicitly outside normalized drug support via indicator dim)
    z_flag_tr = np.ones((len(pert_tr_n), 1), dtype=np.float32)
    z_flag_va = np.ones((len(pert_va_n), 1), dtype=np.float32)
    z_flag_te = np.ones((len(pert_te_n), 1), dtype=np.float32)
    pert_tr_aug = np.hstack([pert_tr_n, z_flag_tr]).astype(np.float32)
    pert_va_aug = np.hstack([pert_va_n, z_flag_va]).astype(np.float32)
    pert_te_aug = np.hstack([pert_te_n, z_flag_te]).astype(np.float32)
    zero_pert_vec = np.zeros((1, P + 1), dtype=np.float32)

    model = StateTransitionPerturbationModel(
        input_dim=G,
        hidden_dim=256,
        output_dim=G,
        pert_dim=P + 1,
        gene_dim=G,
        predict_residual=True,
        distributional_loss="energy",
        loss="energy",
        blur=0.05,
        transformer_backbone_key="GPT2",
        transformer_backbone_kwargs={
            "n_embd": 256,
            "n_layer": 4,
            "n_head": 8,
            "n_inner": 1024,
            "resid_pdrop": 0.1,
            "embd_pdrop": 0.1,
            "attn_pdrop": 0.1,
        },
        output_space="gene",
        embed_key="X_hvg",
        cell_set_len=cell_set_len,
        n_encoder_layers=2,
        n_decoder_layers=2,
        dropout=0.1,
        activation="gelu",
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=2e-5)

    treated_tr = np.maximum(ctrl_tr + y_tr, 0.0).astype(np.float32)
    ctrl_noise_scale = np.maximum(ctrl_tr.std(axis=0, keepdims=True) * 0.025, 1e-4).astype(np.float32)

    n_tr = len(ctrl_tr)
    steps_per_epoch = max(12, math.ceil(n_tr / (batch_sets * 2)))

    def predict_counterfactual_delta(
        ctrl_arr: np.ndarray,
        pert_arr: np.ndarray,
        mc_dropout: bool = False,
        chunk_size: int = 128,
    ) -> np.ndarray:
        model.eval()
        if mc_dropout:
            _enable_mc_dropout(model)
        preds = np.zeros_like(ctrl_arr, dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for start in range(0, len(ctrl_arr), chunk_size):
                end = min(start + chunk_size, len(ctrl_arr))
                c_t = torch.tensor(ctrl_arr[start:end], dtype=torch.float32, device=device)
                p_t = torch.tensor(pert_arr[start:end], dtype=torch.float32, device=device)
                z_t = torch.zeros_like(p_t)
                # Replicate each condition into a cell_set_len sentence (with tiny noise if mc_dropout)
                c_rep = c_t.unsqueeze(1).expand(-1, cell_set_len, -1).reshape(-1, G)
                if mc_dropout:
                    c_rep = torch.clamp(c_rep + torch.randn_like(c_rep) * 0.015, min=0.0)
                p_rep = p_t.unsqueeze(1).expand(-1, cell_set_len, -1).reshape(-1, P + 1)
                z_rep = z_t.unsqueeze(1).expand(-1, cell_set_len, -1).reshape(-1, P + 1)

                out_p = model.forward({"ctrl_cell_emb": c_rep, "pert_emb": p_rep}, padded=True)
                out_z = model.forward({"ctrl_cell_emb": c_rep, "pert_emb": z_rep}, padded=True)
                out_p = out_p.reshape(end - start, cell_set_len, G).mean(dim=1)
                out_z = out_z.reshape(end - start, cell_set_len, G).mean(dim=1)
                preds[start:end] = (out_p - out_z).float().cpu().numpy()
        return preds

    best_val_mse = float("inf")
    best_state = None
    wait = 0

    for epoch in range(max_epochs):
        model.train()
        for _ in range(steps_per_epoch):
            # Sample batch_sets conditions, each expanded to a cell_set_len biological micro-cloud
            idx = rng.integers(0, n_tr, size=batch_sets)
            # Include 15% unperturbed control identity sets so zero_pert anchors basal state cleanly
            is_ctrl_anchor = rng.random(batch_sets) < 0.15

            c_base = ctrl_tr[idx][:, None, :]  # (B, 1, G)
            t_base = treated_tr[idx][:, None, :]
            p_base = pert_tr_aug[idx][:, None, :]
            if np.any(is_ctrl_anchor):
                t_base = t_base.copy()
                p_base = p_base.copy()
                t_base[is_ctrl_anchor] = c_base[is_ctrl_anchor]
                p_base[is_ctrl_anchor] = zero_pert_vec

            noise = rng.normal(0.0, 1.0, size=(batch_sets, cell_set_len, G)).astype(np.float32) * ctrl_noise_scale[None, :, :]
            c_cloud = np.maximum(c_base + noise, 0.0)
            t_cloud = np.maximum(t_base + noise, 0.0)
            p_cloud = np.broadcast_to(p_base, (batch_sets, cell_set_len, P + 1)).copy()

            batch = {
                "ctrl_cell_emb": torch.tensor(c_cloud.reshape(-1, G), dtype=torch.float32, device=device),
                "pert_emb": torch.tensor(p_cloud.reshape(-1, P + 1), dtype=torch.float32, device=device),
            }
            target_sets = torch.tensor(t_cloud, dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_flat = model.forward(batch, padded=True)
                pred_sets = pred_flat.reshape(batch_sets, cell_set_len, G)
                # Official STATE distributional energy loss + mean-shift MSE stabilization
                energy_loss = model._compute_distribution_loss(pred_sets.float(), target_sets.float()).nanmean()
                mse_loss = F.mse_loss(pred_sets.float().mean(dim=1), target_sets.float().mean(dim=1))
                loss = energy_loss + 0.5 * mse_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

        if (epoch + 1) % 3 == 0 or epoch == max_epochs - 1:
            va_pred = predict_counterfactual_delta(ctrl_va, pert_va_aug, mc_dropout=False)
            val_mse = float(np.mean((va_pred - y_va) ** 2))
            if val_mse < best_val_mse - 1e-6:
                best_val_mse = val_mse
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= 6:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    def mc_sample_delta(ctrl_arr: np.ndarray, pert_arr: np.ndarray, k_draws: int) -> tuple[np.ndarray, np.ndarray]:
        draws = np.zeros((k_draws, len(ctrl_arr), G), dtype=np.float32)
        for k in range(k_draws):
            draws[k] = predict_counterfactual_delta(ctrl_arr, pert_arr, mc_dropout=True)
        return draws.mean(axis=0), draws.std(axis=0, ddof=1)

    va_mu, va_raw_std = mc_sample_delta(ctrl_va, pert_va_aug, k_draws=8)
    te_mu, te_raw_std = mc_sample_delta(ctrl_te, pert_te_aug, k_draws=n_mc_draws)

    val_resid_var = np.mean((y_va - va_mu) ** 2, axis=0, keepdims=True)
    va_comb = np.sqrt(np.maximum(va_raw_std**2 + val_resid_var, 1e-8))
    te_comb = np.sqrt(np.maximum(te_raw_std**2 + val_resid_var, 1e-8))
    te_cal_std, cal_info = calibrate_std_val_only(y_va, va_mu, va_comb, te_comb)
    cal_info["best_val_mse"] = round(best_val_mse, 6)
    return te_mu.astype(np.float32), te_cal_std, cal_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["op3", "sciplex3"])
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage 2 Wave 2 Official STATE (PyTorch) | device={device} ===", flush=True)
    model_name = "state_official"

    for ds in args.datasets:
        proc = BASE / "data" / "processed" / ds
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

        drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
        dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
        pert_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

        out_dir = BASE / "results" / "stage2_sota" / model_name / ds
        preds_dir = out_dir / "preds"
        preds_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

        for sp in args.splits:
            summary.setdefault(sp, {})
            for seed in args.seeds:
                npz_p = preds_dir / f"{model_name}_{ds}_{sp}_seed{seed}.npz"
                if npz_p.exists() and str(seed) in summary[sp]:
                    print(f"[SKIP] {model_name} | {ds} | {sp} | seed={seed} already done", flush=True)
                    continue

                t0 = time.time()
                split_cfg = json.loads((proc / "splits" / f"{ds}_{sp}_seed{seed}.json").read_text())
                tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)

                te_mu, te_std, cal_info = run_state_official(
                    ctrl_expr[tr_m], y_delta[tr_m], pert_all[tr_m],
                    ctrl_expr[va_m], y_delta[va_m], pert_all[va_m],
                    ctrl_expr[te_m], pert_all[te_m],
                    seed=seed, device=device,
                )
                np.savez_compressed(
                    npz_p,
                    y_true=y_delta[te_m].astype(np.float32),
                    y_pred_mean=te_mu.astype(np.float32),
                    y_pred_std=te_std.astype(np.float32),
                    is_ood=np.ones(int(te_m.sum()), dtype=np.int32),
                )
                metrics = evaluate_npz(npz_p)
                metrics["cal_info"] = cal_info
                metrics["wall_sec"] = round(time.time() - t0, 2)
                summary[sp][str(seed)] = metrics
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

                pm = metrics["prediction_metrics"]
                um = metrics["uncertainty_metrics"]
                print(
                    f"[{model_name}] {ds} | {sp} | s={seed} | {metrics['wall_sec']}s | "
                    f"MRRMSE={pm['mrrmse']:.4f} Top20r={pm['delta_pearson_top20_deg']:.4f} "
                    f"AURC={um['selective_prediction_aurc']:.4f} R70={um['risk_at_cov_70']:.4f} "
                    f"PICP90={um['picp_90']:.3f} IS90={um['winkler_interval_score_90']:.4f} "
                    f"CRPS={um['crps_gaussian']:.4f}",
                    flush=True,
                )
    print("STAGE2_WAVE2_STATE_TORCH_DONE", flush=True)


if __name__ == "__main__":
    main()
