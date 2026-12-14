#!/usr/bin/env python3
"""Stage 2 Wave 2 (JAX): Verbatim Official CellFlow (ConditionalVelocityField + OTFlowMatching).

Runs inside python on identical frozen 3-seed splits
(42, 123, 2026) and identical OP3 / SciPlex3 gene universes, importing
`ConditionalVelocityField`, `ConstantNoiseFlow`, `OTFlowMatching`, and `ema_update`
verbatim from repos/cellflow.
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

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from scipy.optimize import minimize_scalar
from sklearn.decomposition import PCA

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))
sys.path.insert(0, str(BASE / "repos" / "cellflow" / "src"))

from cellflow._compat import ConstantNoiseFlow  # noqa: E402
from cellflow.networks import ConditionalVelocityField  # noqa: E402
from cellflow.solvers import OTFlowMatching  # noqa: E402
from cellflow.solvers.utils import ema_update  # noqa: E402
from cellflow.utils import match_linear  # noqa: E402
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
        nll = float(np.mean(np.log(std) + 0.5 * err_sq / (std**2)))
        half = z90 * std
        is90 = float(np.mean(2.0 * half + (2.0 / 0.10) * np.maximum(abs_err - half, 0.0)))
        return nll + 0.5 * is90

    res = minimize_scalar(obj, bounds=(-2.5, 2.5), method="bounded")
    scale = float(math.exp(res.x))
    return np.sqrt((scale * r_te) ** 2 + floor_var).astype(np.float32), {"val_scale": round(scale, 5)}


def run_cellflow_official(
    ctrl_tr: np.ndarray,
    delta_tr: np.ndarray,
    drug_tr: np.ndarray,
    dose_tr: np.ndarray,
    ctrl_va: np.ndarray,
    delta_va: np.ndarray,
    drug_va: np.ndarray,
    dose_va: np.ndarray,
    ctrl_te: np.ndarray,
    drug_te: np.ndarray,
    dose_te: np.ndarray,
    seed: int,
    n_steps: int = 1200,
    batch_size: int = 64,
    n_ode_draws: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    np_rng = np.random.default_rng(seed)
    n_pcs = min(50, ctrl_tr.shape[0] - 1, ctrl_tr.shape[1])
    pca = PCA(n_components=n_pcs, random_state=seed)
    z_ctrl_tr = pca.fit_transform(ctrl_tr).astype(np.float32)
    z_ctrl_va = pca.transform(ctrl_va).astype(np.float32)
    z_ctrl_te = pca.transform(ctrl_te).astype(np.float32)

    z_tgt_tr = pca.transform(ctrl_tr + delta_tr).astype(np.float32)
    z_tgt_va = pca.transform(ctrl_va + delta_va).astype(np.float32)

    d_mean = drug_tr.mean(axis=0, keepdims=True)
    d_std = np.maximum(drug_tr.std(axis=0, keepdims=True), 1e-3)
    drug_tr_n = np.clip((drug_tr - d_mean) / d_std, -6.0, 6.0).astype(np.float32)[:, None, :]
    drug_va_n = np.clip((drug_va - d_mean) / d_std, -6.0, 6.0).astype(np.float32)[:, None, :]
    drug_te_n = np.clip((drug_te - d_mean) / d_std, -6.0, 6.0).astype(np.float32)[:, None, :]

    do_mean = dose_tr.mean(axis=0, keepdims=True)
    do_std = np.maximum(dose_tr.std(axis=0, keepdims=True), 1e-3)
    dose_tr_n = np.clip((dose_tr - do_mean) / do_std, -6.0, 6.0).astype(np.float32)[:, None, :]
    dose_va_n = np.clip((dose_va - do_mean) / do_std, -6.0, 6.0).astype(np.float32)[:, None, :]
    dose_te_n = np.clip((dose_te - do_mean) / do_std, -6.0, 6.0).astype(np.float32)[:, None, :]

    vf = ConditionalVelocityField(
        output_dim=n_pcs,
        max_combination_length=1,
        condition_mode="stochastic",
        regularization=1e-3,
        condition_embedding_dim=64,
        pooling="mean",
        layers_before_pool={
            "drug": [{"layer_type": "mlp", "dims": [256, 128], "dropout_rate": 0.1}],
            "dose": [{"layer_type": "mlp", "dims": [32, 32], "dropout_rate": 0.0}],
        },
        layers_after_pool=[{"layer_type": "mlp", "dims": [128, 128], "dropout_rate": 0.1}],
        time_freqs=128,
        time_encoder_dims=(128, 128),
        hidden_dims=(256, 256),
        hidden_dropout=0.1,
        conditioning="film",
        decoder_dims=(256, 256),
        decoder_dropout=0.1,
    )

    lr_sched = optax.cosine_decay_schedule(init_value=1.5e-3, decay_steps=n_steps, alpha=0.05)
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(learning_rate=lr_sched, weight_decay=1e-4))
    sample_cond = {
        "drug": jnp.zeros((1, 1, drug_tr.shape[1]), dtype=jnp.float32),
        "dose": jnp.zeros((1, 1, dose_tr.shape[1]), dtype=jnp.float32),
    }

    rng = jax.random.PRNGKey(seed)
    rng, rng_init = jax.random.split(rng)
    solver = OTFlowMatching(
        vf=vf,
        probability_path=ConstantNoiseFlow(sigma=0.05),
        match_fn=match_linear,
        ema=0.99,
        rng=rng_init,
        optimizer=optimizer,
        conditions=sample_cond,
    )

    @jax.jit
    def integrate_ode_batched(params, x0, cond, enc_noise):
        def vf_fn(t, x, args):
            p, c, n = args
            t_vec = jnp.full((x.shape[0], 1), t, dtype=x.dtype)
            return solver.vf_state_inference.apply_fn(
                {"params": p}, t_vec, x, c, n, train=False, force_uncond=False
            )[0]

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(vf_fn),
            solver=diffrax.Heun(),
            t0=0.0,
            t1=1.0,
            dt0=0.05,
            y0=x0,
            args=(params, cond, enc_noise),
            stepsize_controller=diffrax.ConstantStepSize(),
        )
        return sol.ys[0]

    z_va_j = jnp.asarray(z_ctrl_va)
    c_va_j = {"drug": jnp.asarray(drug_va_n), "dose": jnp.asarray(dose_va_n)}
    zt_va_j = jnp.asarray(z_tgt_va)
    zero_noise_va = jnp.zeros((len(z_ctrl_va), vf.condition_embedding_dim), dtype=jnp.float32)

    n_tr = len(z_ctrl_tr)
    ctrl_noise_std = np.maximum(z_ctrl_tr.std(axis=0, keepdims=True) * 0.04, 1e-4).astype(np.float32)
    best_val = float("inf")
    best_params = solver.vf_state_inference.params

    for step in range(1, n_steps + 1):
        idx = np_rng.integers(0, n_tr, size=min(batch_size, n_tr))
        eps = np_rng.normal(0.0, 1.0, size=(len(idx), n_pcs)).astype(np.float32) * (ctrl_noise_std * 0.5)
        src_b = jnp.asarray(z_ctrl_tr[idx] + eps)
        tgt_b = jnp.asarray(z_tgt_tr[idx] + eps)
        cond_b = {
            "drug": jnp.asarray(drug_tr_n[idx]),
            "dose": jnp.asarray(dose_tr_n[idx]),
        }
        rng, r_t, r_n, r_s = jax.random.split(rng, 4)
        t_b = jax.random.uniform(r_t, (len(idx), 1), dtype=jnp.float32)
        enc_n = jax.random.normal(r_n, (len(idx), vf.condition_embedding_dim), dtype=jnp.float32)
        solver.vf_state, _ = solver.vf_step_fn(r_s, solver.vf_state, t_b, src_b, tgt_b, cond_b, enc_n)
        solver.vf_state_inference = solver.vf_state_inference.replace(
            params=ema_update(solver.vf_state_inference.params, solver.vf_state.params, solver.ema)
        )

        if step % 50 == 0 or step == n_steps:
            vp = integrate_ode_batched(solver.vf_state_inference.params, z_va_j, c_va_j, zero_noise_va)
            vloss = float(jnp.mean((vp - zt_va_j) ** 2))
            if vloss < best_val:
                best_val = vloss
                best_params = solver.vf_state_inference.params

    def sample_ode_cloud(z_c: np.ndarray, d_n: np.ndarray, do_n: np.ndarray, k_draws: int) -> tuple[np.ndarray, np.ndarray]:
        nonlocal rng
        cond_j = {"drug": jnp.asarray(d_n), "dose": jnp.asarray(do_n)}
        draws = np.zeros((k_draws, len(z_c), ctrl_tr.shape[1]), dtype=np.float32)
        for k in range(k_draws):
            rng, r_k = jax.random.split(rng)
            enc_n = jax.random.normal(r_k, (len(z_c), vf.condition_embedding_dim), dtype=jnp.float32)
            z_in = z_c + np_rng.normal(0.0, 1.0, size=z_c.shape).astype(np.float32) * ctrl_noise_std
            z_out = np.asarray(integrate_ode_batched(best_params, jnp.asarray(z_in), cond_j, enc_n))
            draws[k] = ((z_out - z_in) @ pca.components_).astype(np.float32)
        return draws.mean(axis=0), draws.std(axis=0, ddof=1)

    va_mu, va_raw_std = sample_ode_cloud(z_ctrl_va, drug_va_n, dose_va_n, k_draws=10)
    te_mu, te_raw_std = sample_ode_cloud(z_ctrl_te, drug_te_n, dose_te_n, k_draws=n_ode_draws)

    val_resid_var = np.mean((delta_va - va_mu) ** 2, axis=0, keepdims=True)
    va_comb = np.sqrt(np.maximum(va_raw_std**2 + val_resid_var, 1e-8))
    te_comb = np.sqrt(np.maximum(te_raw_std**2 + val_resid_var, 1e-8))
    te_cal_std, cal_info = calibrate_std_val_only(delta_va, va_mu, va_comb, te_comb)
    cal_info["best_val_pca_mse"] = round(best_val, 6)
    return te_mu.astype(np.float32), te_cal_std, cal_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["op3", "sciplex3"])
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    print(f"=== Stage 2 Wave 2 Official CellFlow (JAX) | devices={jax.devices()} ===", flush=True)
    model_name = "cellflow_official"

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

                te_mu, te_std, cal_info = run_cellflow_official(
                    ctrl_expr[tr_m], y_delta[tr_m], drug_chem[tr_m], dose_feat[tr_m],
                    ctrl_expr[va_m], y_delta[va_m], drug_chem[va_m], dose_feat[va_m],
                    ctrl_expr[te_m], drug_chem[te_m], dose_feat[te_m],
                    seed=seed,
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
    print("STAGE2_WAVE2_CELLFLOW_JAX_DONE", flush=True)


if __name__ == "__main__":
    main()
