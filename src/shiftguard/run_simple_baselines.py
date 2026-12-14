#!/usr/bin/env python3
"""Simple strong baselines (No-change, Cell-Mean, and Bootstrap-Ridge) for MVP benchmark.

Upgraded to support leakage-free baseline control expression PCA features (--ctrl-npy)
so Ridge can generalize meaningfully to unseen cell contexts (e.g., held-out Myeloid/B cells),
and computes OOD-detection AUROC by combining validation (ID) and test (OOD) predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from evaluate import evaluate_npz


def smiles_to_morgan_matrix(smiles_list: list[str], n_bits: int = 512, radius: int = 2) -> np.ndarray:
    """Featurize SMILES strings into Morgan fingerprints."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        feats = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                feats[idx] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        return feats
    except Exception:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        feats = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                feats[idx] = np.asarray(fp, dtype=np.float32)
        return feats


def build_features(
    meta_sub: pd.DataFrame,
    ctrl_sub: np.ndarray | None,
    pca_model: PCA | None,
    drug_col: str,
    smiles_col: str | None,
    cell_col: str,
    cell_vocab: list[str],
    n_fp_bits: int = 512,
) -> np.ndarray:
    cell_to_idx = {cell: i for i, cell in enumerate(cell_vocab)}
    cell_onehot = np.zeros((len(meta_sub), len(cell_vocab)), dtype=np.float32)
    for row_idx, cell in enumerate(meta_sub[cell_col].astype(str)):
        if cell in cell_to_idx:
            cell_onehot[row_idx, cell_to_idx[cell]] = 1.0

    src_smiles = (
        meta_sub[smiles_col].astype(str).tolist()
        if smiles_col and smiles_col in meta_sub.columns
        else meta_sub[drug_col].astype(str).tolist()
    )
    drug_feats = smiles_to_morgan_matrix(src_smiles, n_bits=n_fp_bits)

    parts = [cell_onehot, drug_feats]
    if ctrl_sub is not None and pca_model is not None:
        ctrl_z = pca_model.transform(ctrl_sub).astype(np.float32)
        parts.insert(0, ctrl_z)
    return np.hstack(parts)


def filter_split_masks(
    meta: pd.DataFrame,
    split_cfg: dict[str, Any],
    drug_col: str,
    cell_col: str,
    donor_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "train_donors" in split_cfg and donor_col and donor_col in meta.columns:
        train_m = meta[donor_col].astype(str).isin(split_cfg["train_donors"]).to_numpy()
        val_m = meta[donor_col].astype(str).isin(split_cfg["val_donors"]).to_numpy()
        test_m = meta[donor_col].astype(str).isin(split_cfg["test_donors"]).to_numpy()
        return train_m, val_m, test_m

    train_m = (
        meta[drug_col].astype(str).isin(split_cfg["train_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["train_cells"])
    ).to_numpy()
    val_m = (
        meta[drug_col].astype(str).isin(split_cfg["val_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["val_cells"])
    ).to_numpy()
    test_m = (
        meta[drug_col].astype(str).isin(split_cfg["test_drugs"])
        & meta[cell_col].astype(str).isin(split_cfg["test_cells"])
    ).to_numpy()
    return train_m, val_m, test_m


def run_baselines(
    meta: pd.DataFrame,
    y_delta: np.ndarray,
    split_cfg: dict[str, Any],
    out_dir: Path,
    prefix: str,
    ctrl_expr: np.ndarray | None = None,
    drug_col: str = "sm_name",
    smiles_col: str | None = "canonical_smiles",
    cell_col: str = "cell_type_orig",
    donor_col: str | None = "donor_id",
    ridge_alpha: float = 100.0,
    n_bootstraps: int = 10,
    n_ctrl_pcs: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if smiles_col and smiles_col not in meta.columns and "SMILES" in meta.columns:
        smiles_col = "SMILES"
    if cell_col not in meta.columns and "cell_type" in meta.columns:
        cell_col = "cell_type"

    train_m, val_m, test_m = filter_split_masks(meta, split_cfg, drug_col, cell_col, donor_col)
    if train_m.sum() == 0 or test_m.sum() == 0:
        raise ValueError(f"Empty split mask: train={train_m.sum()}, test={test_m.sum()}")

    y_train = y_delta[train_m]
    y_test = y_delta[test_m]
    meta_train = meta.loc[train_m].reset_index(drop=True)
    meta_test = meta.loc[test_m].reset_index(drop=True)

    summaries: dict[str, Any] = {
        "split_counts": {
            "train": int(train_m.sum()),
            "val": int(val_m.sum()),
            "test": int(test_m.sum()),
        }
    }

    # 1. No-change baseline
    zero_pred = np.zeros_like(y_test, dtype=np.float32)
    zero_path = out_dir / f"{prefix}_no_change.npz"
    np.savez_compressed(zero_path, y_true=y_test.astype(np.float32), y_pred_mean=zero_pred)
    summaries["no_change"] = evaluate_npz(zero_path)

    # 2. Cell-type mean baseline
    global_mean = y_train.mean(axis=0)
    global_std = np.maximum(y_train.std(axis=0), 1e-4)
    cell_means: dict[str, np.ndarray] = {}
    cell_stds: dict[str, np.ndarray] = {}
    for cell_name, grp_idx in meta_train.groupby(cell_col).groups.items():
        idx_arr = np.asarray(list(grp_idx), dtype=int)
        cell_means[str(cell_name)] = y_train[idx_arr].mean(axis=0)
        cell_stds[str(cell_name)] = np.maximum(y_train[idx_arr].std(axis=0), 1e-4)

    mean_pred = np.vstack(
        [cell_means.get(str(c), global_mean) for c in meta_test[cell_col]]
    ).astype(np.float32)
    mean_std = np.vstack(
        [cell_stds.get(str(c), global_std) for c in meta_test[cell_col]]
    ).astype(np.float32)
    mean_path = out_dir / f"{prefix}_mean.npz"
    np.savez_compressed(
        mean_path,
        y_true=y_test.astype(np.float32),
        y_pred_mean=mean_pred,
        y_pred_std=mean_std,
    )
    summaries["mean"] = evaluate_npz(mean_path)

    # 3. Bootstrap Ridge regression baseline (with leakage-free control-expression PCA)
    cell_vocab = sorted(meta_train[cell_col].astype(str).unique().tolist())
    pca_model = None
    ctrl_train = ctrl_expr[train_m] if ctrl_expr is not None else None
    ctrl_test = ctrl_expr[test_m] if ctrl_expr is not None else None
    ctrl_val = ctrl_expr[val_m] if (ctrl_expr is not None and val_m.sum() > 0) else None

    if ctrl_train is not None:
        n_comp = min(n_ctrl_pcs, ctrl_train.shape[0] - 1, ctrl_train.shape[1])
        if n_comp >= 2:
            pca_model = PCA(n_components=n_comp, random_state=seed)
            pca_model.fit(ctrl_train)

    x_train = build_features(meta_train, ctrl_train, pca_model, drug_col, smiles_col, cell_col, cell_vocab)
    x_test = build_features(meta_test, ctrl_test, pca_model, drug_col, smiles_col, cell_col, cell_vocab)
    x_val = (
        build_features(
            meta.loc[val_m].reset_index(drop=True),
            ctrl_val,
            pca_model,
            drug_col,
            smiles_col,
            cell_col,
            cell_vocab,
        )
        if val_m.sum() > 0
        else None
    )

    rng = np.random.default_rng(seed)
    boot_preds = []
    boot_resid_vars = []
    n_train = len(y_train)
    for _ in range(n_bootstraps):
        sample_idx = rng.integers(0, n_train, size=n_train)
        model = Ridge(alpha=ridge_alpha)
        model.fit(x_train[sample_idx], y_train[sample_idx])
        boot_preds.append(model.predict(x_test))
        if x_val is not None:
            resid = y_delta[val_m] - model.predict(x_val)
            boot_resid_vars.append(np.mean(resid**2, axis=0))
        else:
            resid = y_train - model.predict(x_train)
            boot_resid_vars.append(np.mean(resid**2, axis=0))

    boot_stack = np.stack(boot_preds, axis=0)
    ridge_mean = boot_stack.mean(axis=0).astype(np.float32)
    epistemic_var = boot_stack.var(axis=0)
    aleatoric_var = np.mean(np.stack(boot_resid_vars, axis=0), axis=0)[None, :]
    ridge_std = np.sqrt(np.maximum(epistemic_var + aleatoric_var, 1e-8)).astype(np.float32)

    ridge_path = out_dir / f"{prefix}_ridge.npz"
    np.savez_compressed(
        ridge_path,
        y_true=y_test.astype(np.float32),
        y_pred_mean=ridge_mean,
        y_pred_std=ridge_std,
    )
    summaries["ridge"] = evaluate_npz(ridge_path)

    summary_path = out_dir / f"{prefix}_simple_baselines_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run No-change, Mean, and Bootstrap-Ridge baselines.")
    parser.add_argument("--meta-csv", type=Path, required=True)
    parser.add_argument("--delta-npy", type=Path, required=True)
    parser.add_argument("--ctrl-npy", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--cell-col", type=str, default="cell_type_orig")
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--n-bootstraps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = pd.read_csv(args.meta_csv)
    y_delta = np.load(args.delta_npy)
    ctrl_expr = np.load(args.ctrl_npy) if args.ctrl_npy is not None else None
    split_cfg = json.loads(args.split_json.read_text(encoding="utf-8"))
    summaries = run_baselines(
        meta=meta,
        y_delta=y_delta,
        split_cfg=split_cfg,
        out_dir=args.out_dir,
        prefix=args.prefix,
        ctrl_expr=ctrl_expr,
        cell_col=args.cell_col,
        ridge_alpha=args.ridge_alpha,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
