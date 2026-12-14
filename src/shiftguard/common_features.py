#!/usr/bin/env python3
"""Shared leakage-free feature builders for Week 3-4 MVP baselines and Route A models.

Provides:
- Chemical features: RDKit Morgan (512-bit) + MACCS (167-bit) + 6 scaled descriptors
- Objective biological cell-type semantic descriptions encoded via local all-MiniLM-L6-v2 (384-d)
- Real MAP-KG drug-target & 2-hop gene-gene graph propagation features over target gene vocabulary
- Split mask helpers aligned with splits.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.decomposition import PCA, TruncatedSVD

RDLogger.DisableLog("rdApp.*")

CELL_DESCRIPTIONS: dict[str, str] = {
    # OP3 human PBMC immune cell types (objective Cell Ontology definitions)
    "T cells CD4+": "Human peripheral blood CD4-positive alpha-beta helper T lymphocyte regulating adaptive immune responses and cytokine signaling.",
    "T cells CD8+": "Human peripheral blood CD8-positive alpha-beta cytotoxic T lymphocyte mediating antigen-specific target cell lysis.",
    "T regulatory cells": "Human peripheral blood FOXP3-positive CD4 regulatory T cell maintaining immune tolerance and suppressing inflammatory activation.",
    "NK cells": "Human peripheral blood natural killer innate lymphoid cell performing MHC-independent cytotoxicity and interferon-gamma secretion.",
    "B cells": "Human peripheral blood B lymphocyte responsible for antigen presentation and humoral antibody immunity.",
    "Myeloid cells": "Human peripheral blood myeloid monocyte and dendritic cell lineage mediating innate immunity, phagocytosis, and inflammatory cytokine production.",
    "T cells": "Human peripheral blood T lymphocyte population mediating adaptive cellular immunity.",
    # SciPlex3 cancer cell lines (objective ATCC/Cellosaurus definitions)
    "A549": "Human alveolar basal epithelial adenocarcinoma non-small cell lung cancer adherent cell line carrying KRAS mutation.",
    "MCF7": "Human luminal A estrogen-receptor positive breast adenocarcinoma adherent epithelial cell line.",
    "K562": "Human chronic myelogenous leukemia erythroleukemia suspension myeloid-lineage cell line harboring BCR-ABL fusion.",
}


def featurize_smiles(smiles_list: list[str], n_morgan: int = 512) -> np.ndarray:
    """Compute Morgan (512) + MACCS (167) + 6 physicochemical descriptors."""
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_morgan)
    out = np.zeros((len(smiles_list), n_morgan + 167 + 6), dtype=np.float32)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        fp = morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        desc = np.asarray(
            [
                Descriptors.MolWt(mol) / 500.0,
                Descriptors.MolLogP(mol) / 5.0,
                Descriptors.TPSA(mol) / 150.0,
                Descriptors.NumHDonors(mol) / 5.0,
                Descriptors.NumHAcceptors(mol) / 10.0,
                Descriptors.NumRotatableBonds(mol) / 10.0,
            ],
            dtype=np.float32,
        )
        out[idx, :n_morgan] = fp
        out[idx, n_morgan : n_morgan + 167] = maccs
        out[idx, n_morgan + 167 :] = np.clip(desc, -5.0, 10.0)
    return out


def encode_cell_descriptions(
    cell_names: list[str],
    minilm_dir: Path,
) -> dict[str, np.ndarray]:
    """Encode objective biological cell descriptions with local sentence-transformers/all-MiniLM-L6-v2."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(minilm_dir), device="cpu")
    uniq = sorted(set(cell_names))
    texts = [CELL_DESCRIPTIONS.get(c, f"Human cell population {c}.") for c in uniq]
    embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    return {name: embs[i] for i, name in enumerate(uniq)}


def build_map_kg_features(
    meta: pd.DataFrame,
    gene_names: list[str],
    map_kg_dir: Path,
    drug_col: str = "sm_name",
    smiles_col: str = "canonical_smiles",
    n_svd: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build real MAP-KG 1-hop + 2-hop target propagation vectors over gene_names and compact SVD embeddings.

    Returns:
      - drug_gene_prior: float32 (N_rows, len(gene_names)) — normalized 1-hop + 0.35*2-hop KG target scores
      - drug_kg_emb: float32 (N_rows, n_svd + 2) — compact SVD embedding + [has_kg_match, log1p(n_targets)]
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # 1. Ensembl ID -> gene symbol from GENE_tahoe_filtered.csv
    ens_to_sym: dict[str, str] = {}
    with (map_kg_dir / "GENE_tahoe_filtered.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            ens = row.get("Gene stable ID", "").strip()
            sym = row.get("Gene name", "").strip()
            if ens and sym:
                ens_to_sym[ens] = sym

    # 2. Match dataset drugs to MAP-KG PubChem Drug IDs by canonical SMILES or lowercase name
    uniq_drugs = meta[[drug_col, smiles_col]].drop_duplicates(subset=[drug_col])
    target_smiles = {
        str(s).strip(): str(d) for d, s in zip(uniq_drugs[drug_col], uniq_drugs[smiles_col]) if pd.notna(s)
    }
    target_names = {str(d).strip().lower(): str(d) for d in uniq_drugs[drug_col]}

    drug_to_kg_ids: dict[str, set[str]] = defaultdict(set)
    with (map_kg_dir / "DRUG_merged_drugs_with_residuals.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            did = row.get("PubChem ID", "").strip()
            dname = row.get("Drug Name", "").strip().lower()
            smi = row.get("smiles", "").strip()
            if not did:
                continue
            if smi and smi in target_smiles:
                drug_to_kg_ids[target_smiles[smi]].add(did)
            elif dname and dname in target_names:
                drug_to_kg_ids[target_names[dname]].add(did)

    all_needed_kg_ids = {did for s in drug_to_kg_ids.values() for did in s}

    # 3. Read 1-hop DRUG-GENE edges for matched drugs
    kg_id_to_genes: dict[str, set[str]] = defaultdict(set)
    with (map_kg_dir / "DRUG-GENE_filtered_by_existing_drugs_and_genes.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            did = row.get("Drug ID", "").strip()
            if did in all_needed_kg_ids:
                gid = row.get("Gene ID", "").strip()
                sym = ens_to_sym.get(gid, gid)
                kg_id_to_genes[did].add(sym)

    # 4. Read GENE-GENE adjacency restricted to symbols touching our 1-hop targets or gene_names
    one_hop_all_syms = {g for s in kg_id_to_genes.values() for g in s}
    gene_neighbors: dict[str, set[str]] = defaultdict(set)
    with (map_kg_dir / "GENE-GENE_filtered_by_existing_genes.csv").open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            g1 = ens_to_sym.get(row.get("Gene stable ID 1", "").strip(), "")
            g2 = ens_to_sym.get(row.get("Gene stable ID 2", "").strip(), "")
            if not g1 or not g2:
                continue
            if g1 in one_hop_all_syms and g2 in gene_to_idx:
                gene_neighbors[g1].add(g2)
            if g2 in one_hop_all_syms and g1 in gene_to_idx:
                gene_neighbors[g2].add(g1)

    # 5. Build per-unique-drug target propagation vector over gene_names
    drug_list = sorted(uniq_drugs[drug_col].astype(str).unique().tolist())
    n_genes = len(gene_names)
    uniq_prior = np.zeros((len(drug_list), n_genes), dtype=np.float32)
    uniq_stats = np.zeros((len(drug_list), 2), dtype=np.float32)

    for idx, drug in enumerate(drug_list):
        dids = drug_to_kg_ids.get(drug, set())
        t1_syms: set[str] = set()
        for did in dids:
            t1_syms |= kg_id_to_genes.get(did, set())
        if not t1_syms:
            continue
        uniq_stats[idx, 0] = 1.0
        uniq_stats[idx, 1] = np.log1p(len(t1_syms))
        vec = np.zeros(n_genes, dtype=np.float32)
        for sym in t1_syms:
            if sym in gene_to_idx:
                vec[gene_to_idx[sym]] += 1.0
            for nb in gene_neighbors.get(sym, set()):
                vec[gene_to_idx[nb]] += 0.35
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        uniq_prior[idx] = vec

    # Compact SVD representation of KG target profile
    k_svd = min(n_svd, max(2, len(drug_list) - 1), n_genes - 1)
    if np.count_nonzero(uniq_prior) > 0:
        svd = TruncatedSVD(n_components=k_svd, random_state=42)
        uniq_emb = svd.fit_transform(uniq_prior).astype(np.float32)
    else:
        uniq_emb = np.zeros((len(drug_list), k_svd), dtype=np.float32)

    drug_to_row = {d: i for i, d in enumerate(drug_list)}
    row_indices = np.asarray([drug_to_row[str(d)] for d in meta[drug_col]], dtype=int)
    prior_all = uniq_prior[row_indices]
    emb_all = np.hstack([uniq_emb[row_indices], uniq_stats[row_indices]]).astype(np.float32)
    return prior_all, emb_all


def get_split_masks(
    meta: pd.DataFrame,
    split_cfg: dict[str, Any],
    drug_col: str,
    cell_col: str,
    donor_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "train_donors" in split_cfg and donor_col and donor_col in meta.columns:
        tr = meta[donor_col].astype(str).isin(split_cfg["train_donors"]).to_numpy()
        va = meta[donor_col].astype(str).isin(split_cfg["val_donors"]).to_numpy()
        te = meta[donor_col].astype(str).isin(split_cfg["test_donors"]).to_numpy()
        return tr, va, te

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


def fit_ctrl_pca(ctrl_train: np.ndarray, n_components: int = 64, seed: int = 42) -> PCA:
    n_comp = min(n_components, ctrl_train.shape[0] - 1, ctrl_train.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    pca.fit(ctrl_train)
    return pca
