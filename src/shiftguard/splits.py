#!/usr/bin/env python3
"""Leakage-free split generator for OP3 and SciPlex3 MVP benchmarks.

Generates deterministic JSON split files shared across all 5 baselines
(Mean/No-change, Ridge, CMonge, PertDiff, MAP) and proposed models.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_murcko_scaffold(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES, falling back to canonical SMILES."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError(
            "RDKit is required for Murcko scaffold splitting. Install rdkit in env_base."
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"INVALID::{smiles}"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaffold:
        return scaffold
    return Chem.MolToSmiles(mol, canonical=True)


def make_scaffold_split(
    drug_to_smiles: dict[str, str],
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, list[str]]:
    """Group drugs by Murcko scaffold and assign entire scaffold clusters to train/val/test."""
    scaffold_groups: dict[str, list[str]] = defaultdict(list)
    for drug, smiles in sorted(drug_to_smiles.items()):
        scaf = compute_murcko_scaffold(smiles)
        scaffold_groups[scaf].append(drug)

    groups = list(scaffold_groups.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    groups = [groups[idx] for idx in order]
    groups.sort(key=len, reverse=True)

    n_total = len(drug_to_smiles)
    target_train = int(round(n_total * train_ratio))
    target_val = int(round(n_total * val_ratio))

    train_drugs: list[str] = []
    val_drugs: list[str] = []
    test_drugs: list[str] = []

    for grp in groups:
        if len(train_drugs) + len(grp) <= target_train:
            train_drugs.extend(grp)
        elif len(val_drugs) + len(grp) <= target_val:
            val_drugs.extend(grp)
        else:
            test_drugs.extend(grp)

    if not val_drugs and len(test_drugs) >= 2:
        midpoint = len(test_drugs) // 2
        val_drugs, test_drugs = test_drugs[:midpoint], test_drugs[midpoint:]

    assert not (set(train_drugs) & set(val_drugs))
    assert not (set(train_drugs) & set(test_drugs))
    assert not (set(val_drugs) & set(test_drugs))
    return {
        "train": sorted(train_drugs),
        "val": sorted(val_drugs),
        "test": sorted(test_drugs),
    }


def make_condition_splits(
    meta: pd.DataFrame,
    drug_col: str,
    smiles_col: str,
    cell_col: str,
    donor_col: str | None,
    holdout_cells: list[str],
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, dict[str, Any]]:
    """Build condition-level split definitions with strict leakage assertions."""
    dedup = meta[[drug_col, smiles_col]].dropna().drop_duplicates(subset=[drug_col])
    drug_to_smiles = dict(zip(dedup[drug_col].astype(str), dedup[smiles_col].astype(str)))
    drug_split = make_scaffold_split(
        drug_to_smiles=drug_to_smiles,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    all_cells = sorted(meta[cell_col].dropna().astype(str).unique().tolist())
    valid_holdout_cells = [c for c in holdout_cells if c in all_cells]
    if not valid_holdout_cells and len(all_cells) >= 2:
        valid_holdout_cells = [all_cells[-1]]

    train_cells = [c for c in all_cells if c not in valid_holdout_cells]
    val_cell = train_cells[-1] if len(train_cells) >= 2 else train_cells[0]
    strict_train_cells = [c for c in train_cells if c != val_cell] or train_cells

    splits: dict[str, dict[str, Any]] = {
        "drug_scaffold_split": {
            "seed": seed,
            "split_type": "murcko_scaffold",
            "train_drugs": drug_split["train"],
            "val_drugs": drug_split["val"],
            "test_drugs": drug_split["test"],
            "train_cells": all_cells,
            "val_cells": all_cells,
            "test_cells": all_cells,
        },
        "unseen_cell_context": {
            "seed": seed,
            "split_type": "holdout_cell_context",
            "train_drugs": sorted(drug_to_smiles.keys()),
            "val_drugs": sorted(drug_to_smiles.keys()),
            "test_drugs": sorted(drug_to_smiles.keys()),
            "train_cells": strict_train_cells,
            "val_cells": [val_cell],
            "test_cells": valid_holdout_cells,
        },
        "double_ood": {
            "seed": seed,
            "split_type": "unseen_drug_x_unseen_cell",
            "train_drugs": drug_split["train"],
            "val_drugs": drug_split["val"],
            "test_drugs": drug_split["test"],
            "train_cells": train_cells,
            "val_cells": train_cells,
            "test_cells": valid_holdout_cells,
        },
    }

    if donor_col and donor_col in meta.columns:
        donors = sorted(meta[donor_col].dropna().astype(str).unique().tolist())
        if len(donors) >= 3:
            test_donor = donors[seed % len(donors)]
            rem = [d for d in donors if d != test_donor]
            splits["donor_lodo_exploratory"] = {
                "seed": seed,
                "split_type": "leave_one_donor_out_exploratory",
                "train_donors": rem[:-1] or rem,
                "val_donors": [rem[-1]],
                "test_donors": [test_donor],
                "note": "Exploratory only when n_donors is small (e.g., OP3 n=3).",
            }

    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leakage-free JSON splits for MVP.")
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, required=True)
    parser.add_argument("--drug-col", type=str, default="sm_name")
    parser.add_argument("--smiles-col", type=str, default="SMILES")
    parser.add_argument("--cell-col", type=str, default="cell_type")
    parser.add_argument("--donor-col", type=str, default="donor_id")
    parser.add_argument("--holdout-cells", nargs="+", default=["myeloid", "B cells"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    meta = pd.read_csv(args.metadata_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        split_bundle = make_condition_splits(
            meta=meta,
            drug_col=args.drug_col,
            smiles_col=args.smiles_col,
            cell_col=args.cell_col,
            donor_col=args.donor_col,
            holdout_cells=args.holdout_cells,
            seed=seed,
        )
        for split_name, payload in split_bundle.items():
            out_path = args.out_dir / f"{args.dataset_name}_{split_name}_seed{seed}.json"
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
