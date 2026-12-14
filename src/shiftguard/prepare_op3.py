#!/usr/bin/env python3
"""Build standardized OP3 pseudobulk delta matrices (donor-level & condition-level) for MVP.

Features:
- Uses 6-class `cell_type_orig` (aligned with Kaggle OP3 & MAP paper) while retaining 4-class `cell_type`.
- Excludes negative vehicle `Dimethyl Sulfoxide` from treated rows and matches each treated group
  against `Dimethyl Sulfoxide` within the exact same (donor_id, plate_name, cell_type_orig).
- Selects union of OP3 2,000 HVGs + overlapping GSE200306 (NanoString) & GSE294965 (Xenium) genes
  so perturbation models run fast while preserving 100% of downstream LN validation genes.
- Streams the 14 GB .h5ad in chunks to stay well below container RAM limits.
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from rdkit import Chem


def _load_ln_panel_genes(data_root: Path) -> set[str]:
    genes: set[str] = set()
    for fname in [
        "ln_gse200306/GSE200306_normalized_Glom_expression_data.txt.gz",
        "ln_gse200306/GSE200306_normalized_TI_expression_Data.txt.gz",
    ]:
        df = pd.read_csv(data_root / fname, sep="\t", usecols=[0])
        genes.update(df.iloc[:, 0].dropna().astype(str).str.strip())

    xenium_path = data_root / "ln_gse294965/GSE294965_processed_data.h5ad"
    if xenium_path.exists():
        with h5py.File(xenium_path, "r") as hf:
            raw = hf["var"]["_index"][:]
            genes.update(
                x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, np.bytes_)) else str(x)
                for x in raw
            )
    return genes


def _canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles)
    return Chem.MolToSmiles(mol, canonical=True)


def main() -> None:
    t0 = time.time()
    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    data_root = base / "data"
    out_dir = data_root / "processed" / "op3"
    out_dir.mkdir(parents=True, exist_ok=True)

    op3_path = data_root / "op3" / "GSE279945_sc_counts_processed.h5ad"
    ln_genes = _load_ln_panel_genes(data_root)

    print("[1/4] Reading OP3 metadata & selecting HVG ∪ LN genes...", flush=True)
    adata = ad.read_h5ad(op3_path, backed="r")
    var = adata.var.copy()
    obs = adata.obs[
        [
            "donor_id",
            "plate_name",
            "cell_type",
            "cell_type_orig",
            "sm_name",
            "SMILES",
            "dose_uM",
            "timepoint_hr",
            "control",
            "split",
        ]
    ].copy()
    var_names = np.asarray(var.index.astype(str))
    hvg_mask_all = var["highly_variable"].to_numpy(dtype=bool)
    ln_mask_all = np.isin(var_names, list(ln_genes))
    keep_mask = hvg_mask_all | ln_mask_all
    keep_idx = np.where(keep_mask)[0]
    keep_genes = var_names[keep_idx]
    keep_is_hvg = hvg_mask_all[keep_idx]

    print(
        f"Selected {len(keep_genes)} genes "
        f"(HVG={int(hvg_mask_all.sum())}, LN_overlap={int(ln_mask_all.sum())}, "
        f"extra_LN_beyond_HVG={int((ln_mask_all & ~hvg_mask_all).sum())})",
        flush=True,
    )

    # Map every cell to an integer group ID: (donor_id, plate_name, cell_type_orig, sm_name)
    print("[2/4] Streaming OP3 expression matrix into exact (donor, plate, cell_type_orig, sm_name) sums...", flush=True)
    for col in ["donor_id", "plate_name", "cell_type", "cell_type_orig", "sm_name", "SMILES", "split"]:
        obs[col] = obs[col].astype(str)

    group_cols = ["donor_id", "plate_name", "cell_type_orig", "sm_name"]
    obs["group_key"] = (
        obs["donor_id"]
        + "||"
        + obs["plate_name"]
        + "||"
        + obs["cell_type_orig"]
        + "||"
        + obs["sm_name"]
    )
    unique_keys, inv_idx = np.unique(obs["group_key"].to_numpy(), return_inverse=True)
    n_groups = len(unique_keys)
    n_genes = len(keep_idx)

    group_sums = np.zeros((n_groups, n_genes), dtype=np.float64)
    group_counts = np.zeros(n_groups, dtype=np.int64)

    n_obs = adata.n_obs
    chunk_size = 20000
    for start in range(0, n_obs, chunk_size):
        end = min(start + chunk_size, n_obs)
        x_chunk = adata.X[start:end]
        if hasattr(x_chunk, "toarray"):
            x_chunk = x_chunk[:, keep_idx].toarray()
        else:
            x_chunk = np.asarray(x_chunk[:, keep_idx])
        g_chunk = inv_idx[start:end]
        np.add.at(group_sums, g_chunk, x_chunk)
        np.add.at(group_counts, g_chunk, 1)
        if (start // chunk_size) % 5 == 0:
            print(f"  processed {end}/{n_obs} cells ({time.time() - t0:.1f}s)", flush=True)

    adata.file.close()
    group_means = group_sums / np.maximum(group_counts[:, None], 1)

    # Attach metadata for each unique group
    first_meta = (
        obs.drop_duplicates(subset=["group_key"])
        .set_index("group_key")
        .loc[unique_keys]
        .reset_index()
    )
    first_meta["n_cells"] = group_counts
    first_meta["group_idx"] = np.arange(n_groups)

    print("[3/4] Matching each treated group to exact (donor, plate, cell_type_orig) Dimethyl Sulfoxide control...", flush=True)
    dmso_df = first_meta[first_meta["sm_name"] == "Dimethyl Sulfoxide"].copy()
    dmso_lookup: dict[tuple[str, str, str], tuple[np.ndarray, int]] = {}
    for _, row in dmso_df.iterrows():
        key = (row["donor_id"], row["plate_name"], row["cell_type_orig"])
        dmso_lookup[key] = (group_means[int(row["group_idx"])], int(row["n_cells"]))

    treated_df = first_meta[first_meta["sm_name"] != "Dimethyl Sulfoxide"].copy()

    # Aggregate across plates (weighted by n_cells) to donor-level (donor_id, cell_type_orig, sm_name)
    donor_rows = []
    donor_deltas = []
    donor_ctrls = []
    min_cells = 5
    dropped_low_cells = 0

    for (donor_id, cell_orig, sm_name), grp in treated_df.groupby(
        ["donor_id", "cell_type_orig", "sm_name"], sort=True
    ):
        total_cells = int(grp["n_cells"].sum())
        if total_cells < min_cells:
            dropped_low_cells += 1
            continue

        weighted_delta = np.zeros(n_genes, dtype=np.float64)
        weighted_ctrl = np.zeros(n_genes, dtype=np.float64)
        total_ctrl_cells = 0
        for _, row in grp.iterrows():
            c_key = (row["donor_id"], row["plate_name"], row["cell_type_orig"])
            ctrl_vec, n_ctrl = dmso_lookup[c_key]
            w = float(row["n_cells"]) / float(total_cells)
            trt_vec = group_means[int(row["group_idx"])]
            weighted_delta += w * (trt_vec - ctrl_vec)
            weighted_ctrl += w * ctrl_vec
            total_ctrl_cells += n_ctrl

        first = grp.iloc[0]
        smiles = first["SMILES"]
        donor_rows.append(
            {
                "donor_id": donor_id,
                "cell_type_orig": cell_orig,
                "cell_type": first["cell_type"],
                "sm_name": sm_name,
                "SMILES": smiles,
                "canonical_smiles": _canonicalize_smiles(smiles),
                "dose_uM": float(first["dose_uM"]),
                "timepoint_hr": float(first["timepoint_hr"]),
                "is_positive_control": bool(first["control"]),
                "official_split": first["split"],
                "n_plates": int(len(grp)),
                "n_treated_cells": total_cells,
                "n_ctrl_cells": total_ctrl_cells,
            }
        )
        donor_deltas.append(weighted_delta.astype(np.float32))
        donor_ctrls.append(weighted_ctrl.astype(np.float32))

    donor_meta = pd.DataFrame(donor_rows)
    donor_delta_arr = np.stack(donor_deltas, axis=0)
    donor_ctrl_arr = np.stack(donor_ctrls, axis=0)

    # Also build donor-averaged condition-level (cell_type_orig, sm_name) matrix
    cond_rows = []
    cond_deltas = []
    cond_ctrls = []
    cond_donor_stds = []
    for (cell_orig, sm_name), grp in donor_meta.groupby(["cell_type_orig", "sm_name"], sort=True):
        idxs = grp.index.to_numpy()
        first = grp.iloc[0]
        cond_rows.append(
            {
                "cell_type_orig": cell_orig,
                "cell_type": first["cell_type"],
                "sm_name": sm_name,
                "SMILES": first["SMILES"],
                "canonical_smiles": first["canonical_smiles"],
                "dose_uM": first["dose_uM"],
                "is_positive_control": first["is_positive_control"],
                "official_split": first["official_split"],
                "n_donors": int(len(idxs)),
                "n_treated_cells_total": int(grp["n_treated_cells"].sum()),
            }
        )
        cond_deltas.append(donor_delta_arr[idxs].mean(axis=0))
        cond_ctrls.append(donor_ctrl_arr[idxs].mean(axis=0))
        if len(idxs) > 1:
            cond_donor_stds.append(donor_delta_arr[idxs].std(axis=0, ddof=1))
        else:
            cond_donor_stds.append(np.zeros(n_genes, dtype=np.float32))

    cond_meta = pd.DataFrame(cond_rows)
    cond_delta_arr = np.stack(cond_deltas, axis=0)
    cond_ctrl_arr = np.stack(cond_ctrls, axis=0)
    cond_std_arr = np.stack(cond_donor_stds, axis=0)

    print("[4/4] Saving processed OP3 artifacts...", flush=True)
    pd.DataFrame({"gene": keep_genes, "is_hvg": keep_is_hvg}).to_csv(
        out_dir / "op3_genes.csv", index=False
    )
    donor_meta.to_csv(out_dir / "op3_donor_meta.csv", index=False)
    np.save(out_dir / "op3_donor_delta.npy", donor_delta_arr)
    np.save(out_dir / "op3_donor_ctrl.npy", donor_ctrl_arr)

    cond_meta.to_csv(out_dir / "op3_cond_meta.csv", index=False)
    np.save(out_dir / "op3_cond_delta.npy", cond_delta_arr)
    np.save(out_dir / "op3_cond_ctrl.npy", cond_ctrl_arr)
    np.save(out_dir / "op3_cond_donor_std.npy", cond_std_arr)

    summary = {
        "n_genes": int(n_genes),
        "n_hvg": int(keep_is_hvg.sum()),
        "n_donor_conditions": int(len(donor_meta)),
        "dropped_low_cell_conditions": int(dropped_low_cells),
        "min_cells_threshold": min_cells,
        "n_unique_drugs": int(donor_meta["sm_name"].nunique()),
        "n_unique_cell_types_orig": int(donor_meta["cell_type_orig"].nunique()),
        "n_cond_level": int(len(cond_meta)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "op3_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OP3 PREP COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
