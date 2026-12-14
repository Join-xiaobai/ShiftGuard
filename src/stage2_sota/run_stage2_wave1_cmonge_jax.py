#!/usr/bin/env python3
"""Stage 2 Wave 1 (JAX): Verbatim Official CMonge (ConditionalPerturbationNetwork + ott-jax Monge Gap).

Runs inside python on identical frozen 3-seed splits
(42, 123, 2026) and identical OP3 / SciPlex3 gene universes, importing
`cmonge.models.nn.ConditionalPerturbationNetwork` verbatim from repos/cmonge.
"""

from __future__ import annotations
import os

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from ott.geometry import costs, pointcloud
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from scipy.optimize import minimize_scalar
from sklearn.decomposition import PCA

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))
sys.path.insert(0, str(BASE / "repos" / "cmonge"))

from cmonge.models.nn import ConditionalPerturbationNetwork  # noqa: E402
from evaluate import evaluate_npz  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def featurize_smiles_rdkit(smiles_list: list[str], n_morgan: int = 512) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_morgan)
    out = np.zeros((len(smiles_list), n_morgan + 167 + 6), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        out[i, :n_morgan] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        out[i, n_morgan : n_morgan + 167] = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        out[i, n_morgan + 167 :] = np.clip(
            [
                Descriptors.MolWt(mol) / 500.0,
                Descriptors.MolLogP(mol) / 5.0,
                Descriptors.TPSA(mol) / 150.0,
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 15.0,
                Descriptors.NumRotatableBonds(mol) / 10.0,
            ],
            -5.0,
            10.0,
        )
    return out


def get_split_masks(meta: pd.DataFrame, split_cfg: dict[str, Any], drug_col: str, cell_col: str, donor_col: str):
    def mask_for(split_key: str) -> np.ndarray:
        drugs = set(map(str, split_cfg[f"{split_key}_drugs"]))
        cells = set(map(str, split_cfg[f"{split_key}_cells"]))
        m = meta[drug_col].astype(str).isin(drugs) & meta[cell_col].astype(str).isin(cells)
        if f"{split_key}_donors" in split_cfg and split_cfg[f"{split_key}_donors"]:
            donors = set(map(str, split_cfg[f"{split_key}_donors"]))
            m = m & meta[donor_col].astype(str).isin(donors)
        return m.to_numpy()
    return mask_for("train"), mask_for("val"), mask_for("test")


def monge_gap_regularizer(x_src: jnp.ndarray, x_tgt: jnp.ndarray, epsilon: float = 0.1) -> jnp.ndarray:
    geom = pointcloud.PointCloud(x_src, x_tgt, cost_fn=costs.SqEuclidean(), epsilon=epsilon)
    sol = sinkhorn.Sinkhorn(max_iterations=40)(linear_problem.LinearProblem(geom))
    direct_cost = jnp.mean(jnp.sum((x_src - x_tgt) ** 2, axis=-1))
    return jnp.maximum(direct_cost - sol.reg_ot_cost, 0.0)


def sinkhorn_div_sq(x: jnp.ndarray, y: jnp.ndarray, epsilon: float = 0.5) -> jnp.ndarray:
    s = sinkhorn.Sinkhorn(max_iterations=40)
    c_xy = s(linear_problem.LinearProblem(pointcloud.PointCloud(x, y, cost_fn=costs.SqEuclidean(), epsilon=epsilon))).reg_ot_cost
    c_xx = s(linear_problem.LinearProblem(pointcloud.PointCloud(x, x, cost_fn=costs.SqEuclidean(), epsilon=epsilon))).reg_ot_cost
    c_yy = s(linear_problem.LinearProblem(pointcloud.PointCloud(y, y, cost_fn=costs.SqEuclidean(), epsilon=epsilon))).reg_ot_cost
    return c_xy - 0.5 * (c_xx + c_yy)


def calibrate_std_val_only(
    y_val: np.ndarray, mu_val: np.ndarray, raw_std_val: np.ndarray, raw_std_te: np.ndarray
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
        nll = float(np.mean(np.log(std) + 0.5 * err_sq / (std ** 2)))
        half = z90 * std
        is90 = float(np.mean(2.0 * half + (2.0 / 0.10) * np.maximum(abs_err - half, 0.0)))
        return nll + 0.5 * is90

    res = minimize_scalar(obj, bounds=(-2.5, 2.5), method="bounded")
    scale = float(math.exp(res.x))
    return np.sqrt((scale * r_te) ** 2 + floor_var).astype(np.float32), {"val_scale": round(scale, 5)}


def run_cmonge_official(
    ctrl_tr: np.ndarray,
    delta_tr: np.ndarray,
    cond_tr: np.ndarray,
    ctrl_va: np.ndarray,
    delta_va: np.ndarray,
    cond_va: np.ndarray,
    ctrl_te: np.ndarray,
    cond_te: np.ndarray,
    drug_dim: int,
    seed: int,
    n_steps: int = 750,
    batch_size: int = 64,
    n_transport_samples: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    np_rng = np.random.default_rng(seed)
    n_pcs = min(50, ctrl_tr.shape[0] - 1, ctrl_tr.shape[1])
    pca = PCA(n_components=n_pcs, random_state=seed)
    z_ctrl_tr = pca.fit_transform(ctrl_tr).astype(np.float32)
    z_ctrl_va = pca.transform(ctrl_va).astype(np.float32)
    z_ctrl_te = pca.transform(ctrl_te).astype(np.float32)

    z_tgt_tr = pca.transform(ctrl_tr + delta_tr).astype(np.float32)
    z_tgt_va = pca.transform(ctrl_va + delta_va).astype(np.float32)

    c_mean = cond_tr.mean(axis=0, keepdims=True)
    c_std = np.maximum(cond_tr.std(axis=0, keepdims=True), 1e-3)
    cond_tr_n = np.clip((cond_tr - c_mean) / c_std, -6.0, 6.0).astype(np.float32)
    cond_va_n = np.clip((cond_va - c_mean) / c_std, -6.0, 6.0).astype(np.float32)
    cond_te_n = np.clip((cond_te - c_mean) / c_std, -6.0, 6.0).astype(np.float32)

    model = ConditionalPerturbationNetwork(
        dim_hidden=[256, 256],
        dim_data=n_pcs,
        dim_cond=cond_tr_n.shape[1],
        dim_cond_map=(64, 16),
        context_entity_bonds=((0, drug_dim), (drug_dim, cond_tr_n.shape[1])),
        layer_norm=True,
        dropout_rate=0.0,
    )
    key = jax.random.PRNGKey(seed)
    params = model.init(key, jnp.zeros((2, n_pcs)), jnp.zeros((2, cond_tr_n.shape[1])), deterministic=True)
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(learning_rate=1e-3, weight_decay=1e-4))
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, os, x_c, x_t, cond):
        def loss_fn(pr):
            pred = model.apply(pr, x_c, cond, deterministic=True)
            mse = jnp.mean((pred - x_t) ** 2)
            sdiv = sinkhorn_div_sq(pred, x_t, epsilon=0.5)
            mgap = monge_gap_regularizer(x_c, pred, epsilon=0.1)
            return mse + 0.05 * sdiv + 0.02 * mgap
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, os_new = optimizer.update(grads, os, p)
        return optax.apply_updates(p, updates), os_new, loss

    @jax.jit
    def eval_pred(p, x_c, cond):
        return model.apply(p, x_c, cond, deterministic=True)

    z_va_j = jnp.asarray(z_ctrl_va)
    c_va_j = jnp.asarray(cond_va_n)
    zt_va_j = jnp.asarray(z_tgt_va)

    best_val = float("inf")
    best_params = params
    n_tr = len(z_ctrl_tr)
    ctrl_noise_std = np.maximum(z_ctrl_tr.std(axis=0, keepdims=True) * 0.05, 1e-4).astype(np.float32)

    for step in range(1, n_steps + 1):
        idx = np_rng.integers(0, n_tr, size=min(batch_size, n_tr))
        params, opt_state, _ = train_step(
            params, opt_state, jnp.asarray(z_ctrl_tr[idx]), jnp.asarray(z_tgt_tr[idx]), jnp.asarray(cond_tr_n[idx])
        )
        if step % 25 == 0 or step == n_steps:
            vp = eval_pred(params, z_va_j, c_va_j)
            vloss = float(jnp.mean((vp - zt_va_j) ** 2))
            if vloss < best_val:
                best_val = vloss
                best_params = params

    def sample_cloud(z_c: np.ndarray, cond_n: np.ndarray, k_draws: int) -> tuple[np.ndarray, np.ndarray]:
        cj = jnp.asarray(cond_n)
        draws = np.zeros((k_draws, len(z_c), ctrl_tr.shape[1]), dtype=np.float32)
        for k in range(k_draws):
            z_in = z_c + np_rng.normal(0.0, 1.0, size=z_c.shape).astype(np.float32) * ctrl_noise_std
            z_out = np.asarray(eval_pred(best_params, jnp.asarray(z_in), cj))
            draws[k] = ((z_out - z_in) @ pca.components_).astype(np.float32)
        return draws.mean(axis=0), draws.std(axis=0, ddof=1)

    va_mu, va_raw_std = sample_cloud(z_ctrl_va, cond_va_n, k_draws=10)
    te_mu, te_raw_std = sample_cloud(z_ctrl_te, cond_te_n, k_draws=n_transport_samples)
    # Combine transport spread with val residual floor via exact val-only calibration
    val_resid_var = np.mean((delta_va - va_mu) ** 2, axis=0, keepdims=True)
    va_comb = np.sqrt(np.maximum(va_raw_std ** 2 + val_resid_var, 1e-8))
    te_comb = np.sqrt(np.maximum(te_raw_std ** 2 + val_resid_var, 1e-8))
    te_cal_std, cal_info = calibrate_std_val_only(delta_va, va_mu, va_comb, te_comb)
    cal_info["best_val_pca_mse"] = round(best_val, 6)
    return te_mu.astype(np.float32), te_cal_std, cal_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["op3", "sciplex3"])
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    print(f"=== Stage 2 Wave 1 Official CMonge (JAX) | devices={jax.devices()} ===", flush=True)
    model_name = "cmonge_official"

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

        drug_chem = featurize_smiles_rdkit(meta["canonical_smiles"].astype(str).tolist())
        dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
        cond_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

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

                te_mu, te_std, cal_info = run_cmonge_official(
                    ctrl_expr[tr_m], y_delta[tr_m], cond_all[tr_m],
                    ctrl_expr[va_m], y_delta[va_m], cond_all[va_m],
                    ctrl_expr[te_m], cond_all[te_m],
                    drug_dim=drug_chem.shape[1], seed=seed,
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
    print("STAGE2_WAVE1_CMONGE_JAX_DONE", flush=True)


if __name__ == "__main__":
    main()
