#!/usr/bin/env python3
"""Week 3 CMonge (Nature Machine Intelligence 2026) Conditional Optimal Transport baseline.

Runs inside `env_cmonge` (JAX + Flax + ott-jax) on shared OP3 / SciPlex3 splits:
- Learns a conditional transport map T_theta(z_ctrl, e_drug) in 50-d PCA expression space
  using Sinkhorn divergence + Monge Gap regularizer (ott-jax), matching CMonge's core formulation.
- Transports K=20 empirical control perturbations per test condition back to gene space to obtain
  both predicted mean shift (`y_pred_mean`) and transport distribution spread (`y_pred_std`).
"""

from __future__ import annotations
import os

import argparse
import json
import time
from pathlib import Path
from typing import Any

import flax.linen as nn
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
from sklearn.decomposition import PCA

from evaluate import evaluate_npz

RDLogger.DisableLog("rdApp.*")


def featurize_smiles_rdkit(smiles_list: list[str], n_morgan: int = 256) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_morgan)
    out = np.zeros((len(smiles_list), n_morgan + 167 + 4), dtype=np.float32)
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
                Descriptors.NumRotatableBonds(mol) / 10.0,
            ],
            -5.0,
            10.0,
        )
    return out


class ConditionalTransportNet(nn.Module):
    dim_data: int
    dim_hidden: int = 256

    @nn.compact
    def __call__(self, z_ctrl: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        h_c = nn.silu(nn.Dense(self.dim_hidden)(cond))
        h_z = nn.silu(nn.Dense(self.dim_hidden)(z_ctrl))
        h = jnp.concatenate([h_z, h_c], axis=-1)
        h = nn.silu(nn.Dense(self.dim_hidden)(h))
        h = h + nn.silu(nn.Dense(self.dim_hidden)(h))
        delta_z = nn.Dense(self.dim_data)(h)
        return z_ctrl + delta_z


def monge_gap_regularizer(x_src: jnp.ndarray, x_tgt: jnp.ndarray, epsilon: float = 0.1) -> jnp.ndarray:
    """Empirical Monge Gap regularizer via Sinkhorn OT cost between source cloud and mapped cloud."""
    geom = pointcloud.PointCloud(x_src, x_tgt, cost_fn=costs.SqEuclidean(), epsilon=epsilon)
    prob = linear_problem.LinearProblem(geom)
    sol = sinkhorn.Sinkhorn(max_iterations=40)(prob)
    ot_cost = sol.reg_ot_cost
    direct_cost = jnp.mean(jnp.sum((x_src - x_tgt) ** 2, axis=-1))
    return jnp.maximum(direct_cost - ot_cost, 0.0)


def sinkhorn_divergence_sq(x: jnp.ndarray, y: jnp.ndarray, epsilon: float = 0.5) -> jnp.ndarray:
    g_xy = pointcloud.PointCloud(x, y, cost_fn=costs.SqEuclidean(), epsilon=epsilon)
    g_xx = pointcloud.PointCloud(x, x, cost_fn=costs.SqEuclidean(), epsilon=epsilon)
    g_yy = pointcloud.PointCloud(y, y, cost_fn=costs.SqEuclidean(), epsilon=epsilon)
    s = sinkhorn.Sinkhorn(max_iterations=40)
    return s(linear_problem.LinearProblem(g_xy)).reg_ot_cost - 0.5 * (
        s(linear_problem.LinearProblem(g_xx)).reg_ot_cost
        + s(linear_problem.LinearProblem(g_yy)).reg_ot_cost
    )


def get_split_masks(meta: pd.DataFrame, split_cfg: dict[str, Any], drug_col: str, cell_col: str):
    tr = (
        meta[drug_col].astype(str).isin(split_cfg["train_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["train_cells"])
    ).to_numpy()
    va = (
        meta[drug_col].astype(str).isin(split_cfg["val_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["val_cells"])
    ).to_numpy()
    te = (
        meta[drug_col].astype(str).isin(split_cfg["test_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["test_cells"])
    ).to_numpy()
    return tr, va, te


def train_and_predict_cmonge(
    ctrl_tr: np.ndarray,
    delta_tr: np.ndarray,
    cond_tr: np.ndarray,
    ctrl_va: np.ndarray,
    delta_va: np.ndarray,
    cond_va: np.ndarray,
    ctrl_te: np.ndarray,
    cond_te: np.ndarray,
    seed: int,
    latent_dim: int = 50,
    n_steps: int = 600,
    batch_size: int = 64,
    n_transport_samples: int = 20,
    monge_weight: float = 0.05,
    sinkhorn_weight: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    # Fit PCA strictly on train control & treated profiles (leakage-free)
    trt_tr = ctrl_tr + delta_tr
    pca = PCA(n_components=min(latent_dim, ctrl_tr.shape[0] - 1, ctrl_tr.shape[1]), random_state=seed)
    pca.fit(np.vstack([ctrl_tr, trt_tr]))

    z_ctrl_tr = pca.transform(ctrl_tr).astype(np.float32)
    z_trt_tr = pca.transform(trt_tr).astype(np.float32)
    z_ctrl_va = pca.transform(ctrl_va).astype(np.float32)
    z_trt_va = pca.transform(ctrl_va + delta_va).astype(np.float32)
    z_ctrl_te = pca.transform(ctrl_te).astype(np.float32)

    # Estimate empirical control-state jitter scale from train controls
    ctrl_noise_std = np.maximum(z_ctrl_tr.std(axis=0, keepdims=True) * 0.15, 1e-3).astype(np.float32)

    dim_z = z_ctrl_tr.shape[1]
    model = ConditionalTransportNet(dim_data=dim_z, dim_hidden=256)
    rng = jax.random.PRNGKey(seed)
    params = model.init(rng, jnp.zeros((2, dim_z)), jnp.zeros((2, cond_tr.shape[1])))

    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, bz_c, bz_t, bc, step_rng):
        # Jitter source slightly to form an empirical micro-cloud for Monge Gap / Sinkhorn
        noise = jax.random.normal(step_rng, bz_c.shape) * jnp.asarray(ctrl_noise_std) * 0.25
        bz_c_j = bz_c + noise

        def loss_fn(p):
            pred_t = model.apply(p, bz_c_j, bc)
            l_mse = jnp.mean((pred_t - bz_t) ** 2)
            l_sink = sinkhorn_divergence_sq(pred_t, bz_t, epsilon=1.0)
            l_mg = monge_gap_regularizer(bz_c_j, pred_t, epsilon=0.5)
            return l_mse + sinkhorn_weight * jnp.maximum(l_sink, 0.0) + monge_weight * l_mg

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    @jax.jit
    def eval_pred(params, bz_c, bc):
        return model.apply(params, bz_c, bc)

    np_rng = np.random.default_rng(seed)
    n_train = len(z_ctrl_tr)
    best_val = float("inf")
    best_params = params

    z_ctrl_va_j = jnp.asarray(z_ctrl_va)
    z_trt_va_j = jnp.asarray(z_trt_va)
    cond_va_j = jnp.asarray(cond_va)

    for step in range(1, n_steps + 1):
        idx = np_rng.integers(0, n_train, size=min(batch_size, n_train))
        rng, sub = jax.random.split(rng)
        params, opt_state, _ = train_step(
            params,
            opt_state,
            jnp.asarray(z_ctrl_tr[idx]),
            jnp.asarray(z_trt_tr[idx]),
            jnp.asarray(cond_tr[idx]),
            sub,
        )
        if step % 25 == 0:
            v_pred = eval_pred(params, z_ctrl_va_j, cond_va_j)
            v_loss = float(jnp.mean((v_pred - z_trt_va_j) ** 2))
            if v_loss < best_val:
                best_val = v_loss
                best_params = params

    # Estimate validation residual variance in gene space for calibrated total uncertainty
    val_delta_z = np.asarray(eval_pred(best_params, z_ctrl_va_j, cond_va_j)) - z_ctrl_va
    val_delta_g = val_delta_z @ pca.components_
    val_resid_var = np.mean((delta_va - val_delta_g) ** 2, axis=0, keepdims=True)

    # Transport K=20 perturbed control cloud points per test condition
    te_samples_g = np.zeros((n_transport_samples, len(z_ctrl_te), ctrl_tr.shape[1]), dtype=np.float32)
    cond_te_j = jnp.asarray(cond_te)
    for k in range(n_transport_samples):
        jitter = np_rng.normal(0.0, 1.0, size=z_ctrl_te.shape).astype(np.float32) * ctrl_noise_std
        z_in = z_ctrl_te + jitter
        z_out = np.asarray(eval_pred(best_params, jnp.asarray(z_in), cond_te_j))
        te_samples_g[k] = (z_out - z_in) @ pca.components_

    pred_mean = te_samples_g.mean(axis=0).astype(np.float32)
    transport_var = te_samples_g.var(axis=0, ddof=1)
    pred_std = np.sqrt(np.maximum(transport_var + val_resid_var, 1e-8)).astype(np.float32)
    return pred_mean, pred_std


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CMonge JAX/ott-jax baseline on shared splits.")
    parser.add_argument("--dataset", choices=["op3", "sciplex3"], required=True)
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    t_start = time.time()
    print(f"Running CMonge on {args.dataset} | JAX devices={jax.devices()}", flush=True)

    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    proc = base / "data" / "processed" / args.dataset
    out_dir = base / "results" / f"week3_{args.dataset}"
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "op3":
        meta = pd.read_csv(proc / "op3_donor_meta.csv")
        y_delta = np.load(proc / "op3_donor_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "op3_donor_ctrl.npy").astype(np.float32)
        cell_col, dose_col = "cell_type_orig", "dose_uM"
    else:
        meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
        y_delta = np.load(proc / "sciplex3_rep_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "sciplex3_rep_ctrl.npy").astype(np.float32)
        cell_col, dose_col = "cell_type", "dose_nM"

    drug_chem = featurize_smiles_rdkit(meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    cond_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    all_runs: dict[str, list[dict[str, Any]]] = {}
    for split_name in args.splits:
        all_runs[split_name] = []
        for seed in args.seeds:
            t0 = time.time()
            split_path = proc / "splits" / f"{args.dataset}_{split_name}_seed{seed}.json"
            split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
            tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col)
            if va_m.sum() == 0:
                va_m = tr_m

            pred_mu, pred_std = train_and_predict_cmonge(
                ctrl_expr[tr_m], y_delta[tr_m], cond_all[tr_m],
                ctrl_expr[va_m], y_delta[va_m], cond_all[va_m],
                ctrl_expr[te_m], cond_all[te_m],
                seed=seed,
            )
            npz_path = preds_dir / f"{args.dataset}_{split_name}_seed{seed}_cmonge.npz"
            np.savez_compressed(npz_path, y_true=y_delta[te_m], y_pred_mean=pred_mu, y_pred_std=pred_std)
            metrics = evaluate_npz(npz_path)
            all_runs[split_name].append(metrics)
            pm = metrics["prediction_metrics"]
            um = metrics["uncertainty_metrics"]
            print(
                f"[{args.dataset} | {split_name} | seed={seed} | cmonge] "
                f"MRRMSE={pm['mrrmse']:.4f} Top20-r={pm['delta_pearson_top20_deg']:.4f} "
                f"Rho={um['error_uncertainty_spearman']:.3f} AURC={um['selective_prediction_aurc']:.4f} "
                f"PICP90={um['picp_90']:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    agg: dict[str, Any] = {}
    for split_name, runs in all_runs.items():
        vals: dict[str, list[float]] = {}
        for r in runs:
            for sec in ("prediction_metrics", "uncertainty_metrics"):
                if r.get(sec):
                    for k, v in r[sec].items():
                        if isinstance(v, (int, float)):
                            vals.setdefault(k, []).append(float(v))
        agg[split_name] = {
            "cmonge": {
                k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
                for k, v in vals.items()
            }
        }
    out_json = out_dir / f"{args.dataset}_week3_cmonge_table.json"
    out_json.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"CMONGE DONE in {time.time()-t_start:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
