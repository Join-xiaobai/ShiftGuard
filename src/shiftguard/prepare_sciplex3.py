#!/usr/bin/env python3
"""Build standardized SciPlex3 (24h, A549/K562/MCF7) pseudobulk delta matrices + SMILES map.

Single-pass streaming over GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz:
- Keeps valid 24h cells (cell_type in {A549, K562, MCF7}, n.umi > 0).
- Normalizes each cell on-the-fly with log1p(count / n_umi * 1e4) directly into
  (cell_type, replicate, product_name, dose) pseudobulk means (low RAM, fast).
- Selects top 2,000 most variable expressed protein-coding/OP3-shared genes.
- Maps all 188 drugs to RDKit canonical SMILES using MAP-KG + PubChem PUG-REST fallback.
"""

from __future__ import annotations
import os

import csv
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _clean_drug_name(name: str) -> list[str]:
    raw = str(name).strip()
    cands = [raw]
    # Strip parenthetical synonyms e.g. "AG-490 (Tyrphostin B42)" -> "AG-490", "Tyrphostin B42"
    no_paren = re.sub(r"\s*\([^)]*\)", "", raw).strip()
    if no_paren and no_paren not in cands:
        cands.append(no_paren)
    for inside in re.findall(r"\(([^)]+)\)", raw):
        inside = inside.strip()
        if inside and inside not in cands:
            cands.append(inside)
    # Strip common salt suffixes
    for base in list(cands):
        stripped = re.sub(
            r"\s+(hydrochloride|hcl|mesylate|maleate|tartrate|sodium|dihydrate|monohydrate|sulfate|citrate|acetate|fumarate|tosylate|besylate|phosphate|disodium|calcium|potassium)\b.*$",
            "",
            base,
            flags=re.IGNORECASE,
        ).strip()
        if stripped and stripped not in cands:
            cands.append(stripped)
    return cands


def _canonicalize(smiles: str) -> str | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _fetch_pubchem_smiles(name: str, timeout: float = 6.0) -> str | None:
    encoded = urllib.parse.quote(name)
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{encoded}/property/CanonicalSMILES/TXT"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="ignore").strip().splitlines()
            if text:
                return _canonicalize(text[0])
    except Exception:
        return None
    return None


def resolve_sciplex3_smiles(drugs: list[str], map_kg_drug_csv: Path, cache_csv: Path) -> dict[str, str]:
    existing: dict[str, str] = {}
    if cache_csv.exists():
        df_c = pd.read_csv(cache_csv)
        for _, row in df_c.iterrows():
            if pd.notna(row.get("canonical_smiles")) and str(row["canonical_smiles"]).strip():
                existing[str(row["product_name"])] = str(row["canonical_smiles"]).strip()

    # Load MAP-KG drug name -> smiles index
    kg_lookup: dict[str, str] = {}
    if map_kg_drug_csv.exists():
        with map_kg_drug_csv.open("r", encoding="utf-8", errors="ignore") as handle:
            for row in csv.DictReader(handle):
                dn = row.get("Drug Name", "").strip().lower()
                sm = row.get("smiles", "").strip()
                if dn and sm and dn not in kg_lookup:
                    kg_lookup[dn] = sm

    resolved: dict[str, str] = {}
    sources: dict[str, str] = {}
    for drug in sorted(drugs):
        if drug in existing:
            resolved[drug] = existing[drug]
            sources[drug] = "cache"
            continue

        found_smi = None
        src = "unresolved"
        cands = _clean_drug_name(drug)
        for cand in cands:
            raw_sm = kg_lookup.get(cand.lower())
            if raw_sm:
                can = _canonicalize(raw_sm)
                if can:
                    found_smi = can
                    src = "map_kg"
                    break

        if not found_smi:
            for cand in cands:
                can = _fetch_pubchem_smiles(cand)
                if can:
                    found_smi = can
                    src = "pubchem"
                    break

        resolved[drug] = found_smi or ""
        sources[drug] = src

    rows = [
        {"product_name": d, "canonical_smiles": resolved[d], "source": sources[d]}
        for d in sorted(drugs)
    ]
    pd.DataFrame(rows).to_csv(cache_csv, index=False)
    n_ok = sum(1 for v in resolved.values() if v)
    print(f"SMILES resolved for SciPlex3: {n_ok}/{len(drugs)} (cached at {cache_csv})", flush=True)
    return resolved


def main() -> None:
    t0 = time.time()
    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    sci_dir = base / "data" / "sciplex3"
    out_dir = base / "data" / "processed" / "sciplex3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read gene annotations & restrict to OP3-shared + protein-coding gene symbols (fast & clean)
    print("[1/5] Loading SciPlex3 gene annotations & OP3 gene vocabulary...", flush=True)
    op3_genes_csv = base / "data" / "processed" / "op3" / "op3_genes.csv"
    op3_gene_set = set(pd.read_csv(op3_genes_csv)["gene"].astype(str)) if op3_genes_csv.exists() else set()

    gene_symbols: list[str] = []
    gene_ids: list[str] = []
    with gzip.open(
        sci_dir / "GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz",
        "rt",
        encoding="utf-8",
        errors="ignore",
    ) as handle:
        _ = handle.readline()
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                gene_ids.append(parts[0])
                gene_symbols.append(parts[1])
            elif len(parts) == 1:
                gene_ids.append(parts[0])
                gene_symbols.append(parts[0])

    # Keep unique gene symbols that appear in OP3's 21,265 protein/expressed gene set (or deduplicated symbols)
    # First get all unique OP3 21,265 genes from week1 audit or op3_genes; let's keep first occurrence of each
    # symbol that is in OP3's full 21,265 var_names so SciPlex3 matrix has ~20k candidate genes before HVG selection.
    import anndata as ad

    op3_a = ad.read_h5ad(base / "data/op3/GSE279945_sc_counts_processed.h5ad", backed="r")
    op3_all_genes = set(map(str, op3_a.var_names))
    op3_a.file.close()

    kept_gene_1based_to_col: dict[int, int] = {}
    kept_gene_names: list[str] = []
    seen_sym: set[str] = set()
    for idx0, sym in enumerate(gene_symbols):
        if sym in op3_all_genes and sym not in seen_sym:
            seen_sym.add(sym)
            kept_gene_1based_to_col[idx0 + 1] = len(kept_gene_names)
            kept_gene_names.append(sym)

    n_cand_genes = len(kept_gene_names)
    print(f"Mapped {n_cand_genes} unique expressed human genes (shared with OP3 transcriptome)", flush=True)

    # 2. Stream pData to build cell -> group mapping (24h, valid cell_type in A549/K562/MCF7)
    print("[2/5] Parsing SciPlex3 pData (24h A549/K562/MCF7)...", flush=True)
    valid_lines = {"A549", "K562", "MCF7"}
    cell_to_group = np.full(850000, -1, dtype=np.int32)
    cell_inv_umi = np.zeros(850000, dtype=np.float32)

    group_key_to_id: dict[tuple[str, str, str, str, str], int] = {}
    group_meta_rows: list[dict[str, str]] = []
    group_counts: list[int] = []
    n_pdata = 0
    n_kept_cells = 0

    with gzip.open(sci_dir / "GSM4150378_sciPlex3_pData.txt.gz", "rt", encoding="utf-8", errors="ignore") as handle:
        reader = csv.reader(handle, delimiter=" ", quotechar='"')
        cols = next(reader)
        first_row = next(reader)
        off = 1 if len(first_row) == len(cols) + 1 else 0

        i_ct = cols.index("cell_type") + off
        i_tp = cols.index("time_point") + off
        i_rep = cols.index("replicate") + off
        i_drug = cols.index("product_name") + off
        i_dose = cols.index("dose") + off
        i_veh = cols.index("vehicle") + off
        i_umi = cols.index("n.umi") + off
        i_tgt = cols.index("target") + off
        i_pw = cols.index("pathway") + off

        def handle_row(row_idx_1based: int, row: list[str]) -> None:
            nonlocal n_kept_cells
            if len(row) <= max(i_ct, i_tp, i_rep, i_drug, i_dose, i_veh, i_umi):
                return
            ct = row[i_ct]
            tp = row[i_tp]
            if ct not in valid_lines or tp != "24":
                return
            try:
                umi = float(row[i_umi])
            except ValueError:
                return
            if umi <= 0:
                return
            rep = row[i_rep]
            drug = row[i_drug]
            dose = row[i_dose]
            veh = row[i_veh]
            key = (ct, rep, drug, dose, veh)
            gid = group_key_to_id.get(key)
            if gid is None:
                gid = len(group_meta_rows)
                group_key_to_id[key] = gid
                group_meta_rows.append(
                    {
                        "cell_type": ct,
                        "replicate": rep,
                        "product_name": drug,
                        "dose_nM": dose,
                        "vehicle": veh,
                        "target": row[i_tgt] if i_tgt < len(row) else "",
                        "pathway": row[i_pw] if i_pw < len(row) else "",
                    }
                )
                group_counts.append(0)
            cell_to_group[row_idx_1based] = gid
            cell_inv_umi[row_idx_1based] = 10000.0 / umi
            group_counts[gid] += 1
            n_kept_cells += 1

        n_pdata = 1
        handle_row(1, first_row)
        for row in reader:
            n_pdata += 1
            handle_row(n_pdata, row)

    n_groups = len(group_meta_rows)
    print(f"Parsed {n_pdata} pData rows -> kept {n_kept_cells} 24h cells across {n_groups} groups ({time.time()-t0:.1f}s)", flush=True)

    # 3. Resolve canonical SMILES for all non-vehicle drugs
    print("[3/5] Resolving canonical SMILES for SciPlex3 drugs...", flush=True)
    unique_drugs = sorted({r["product_name"] for r in group_meta_rows if r["vehicle"].upper() != "TRUE"})
    smiles_map = resolve_sciplex3_smiles(
        drugs=unique_drugs,
        map_kg_drug_csv=base / "data/map_kg/DRUG_merged_drugs_with_residuals.csv",
        cache_csv=out_dir / "sciplex3_smiles_map.csv",
    )

    # 4. Single-pass streaming accumulation over UMI triplets
    print("[4/5] Streaming UMI triplet matrix into log1p pseudobulk means...", flush=True)
    # Build lookup array for 1-based gene idx -> compact column idx (-1 if skipped)
    max_gene_idx = len(gene_symbols) + 2
    gene_lut = np.full(max_gene_idx, -1, dtype=np.int32)
    for g1, col in kept_gene_1based_to_col.items():
        gene_lut[g1] = col

    group_sums = np.zeros((n_groups, n_cand_genes), dtype=np.float64)
    umi_path = sci_dir / "GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz"

    # Read in fast pandas chunks (C engine, ~5M rows/chunk) for vectorized accumulation
    chunk_iter = pd.read_csv(
        umi_path,
        sep="\t",
        header=None,
        names=["g", "c", "v"],
        dtype={"g": np.int32, "c": np.int32, "v": np.float32},
        chunksize=5_000_000,
    )
    total_nnz = 0
    for chunk_idx, chunk in enumerate(chunk_iter):
        g_arr = chunk["g"].to_numpy()
        c_arr = chunk["c"].to_numpy()
        v_arr = chunk["v"].to_numpy()
        total_nnz += len(g_arr)

        g_col = gene_lut[g_arr]
        grp_id = cell_to_group[c_arr]
        mask = (g_col >= 0) & (grp_id >= 0)
        if np.any(mask):
            g_m = g_col[mask]
            grp_m = grp_id[mask]
            val_m = np.log1p(v_arr[mask] * cell_inv_umi[c_arr[mask]])
            np.add.at(group_sums, (grp_m, g_m), val_m)

        if chunk_idx % 10 == 0:
            print(f"  streamed {total_nnz/1e6:.1f}M triplets ({time.time()-t0:.1f}s)", flush=True)

    counts_arr = np.asarray(group_counts, dtype=np.float64)
    group_means = group_sums / np.maximum(counts_arr[:, None], 1.0)

    # 5. Match Vehicle per (cell_type, replicate), compute deltas, select top 2,000 variable genes + OP3 overlap
    print("[5/5] Matching Vehicle controls, selecting 2,000 HVGs, and saving outputs...", flush=True)
    meta_df = pd.DataFrame(group_meta_rows)
    meta_df["n_cells"] = group_counts
    meta_df["group_idx"] = np.arange(n_groups)

    veh_df = meta_df[meta_df["vehicle"].str.upper() == "TRUE"]
    veh_lookup: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
    for _, row in veh_df.iterrows():
        key = (row["cell_type"], row["replicate"])
        veh_lookup[key] = (group_means[int(row["group_idx"])], int(row["n_cells"]))

    # Also compute fallback cell_type vehicle mean if a replicate lacks vehicle
    ct_veh_lookup: dict[str, tuple[np.ndarray, int]] = {}
    for ct, grp in veh_df.groupby("cell_type"):
        w = grp["n_cells"].to_numpy(dtype=np.float64)
        vec = np.average(group_means[grp["group_idx"].to_numpy()], axis=0, weights=w)
        ct_veh_lookup[str(ct)] = (vec, int(w.sum()))

    treated_df = meta_df[meta_df["vehicle"].str.upper() != "TRUE"].copy()
    min_cells = 10
    kept_rows = []
    deltas_full = []
    ctrls_full = []
    dropped_low = 0
    dropped_no_smiles = 0

    for _, row in treated_df.iterrows():
        if int(row["n_cells"]) < min_cells:
            dropped_low += 1
            continue
        smi = smiles_map.get(str(row["product_name"]), "")
        if not smi:
            dropped_no_smiles += 1
            continue
        key = (row["cell_type"], row["replicate"])
        ctrl_vec, n_ctrl = veh_lookup.get(key, ct_veh_lookup[row["cell_type"]])
        trt_vec = group_means[int(row["group_idx"])]
        kept_rows.append(
            {
                "cell_type": row["cell_type"],
                "replicate": row["replicate"],
                "sm_name": row["product_name"],
                "canonical_smiles": smi,
                "dose_nM": float(row["dose_nM"]),
                "target": row["target"],
                "pathway": row["pathway"],
                "n_treated_cells": int(row["n_cells"]),
                "n_ctrl_cells": int(n_ctrl),
            }
        )
        deltas_full.append((trt_vec - ctrl_vec).astype(np.float32))
        ctrls_full.append(ctrl_vec.astype(np.float32))

    delta_mat = np.stack(deltas_full, axis=0)
    ctrl_mat = np.stack(ctrls_full, axis=0)
    out_meta = pd.DataFrame(kept_rows)

    # Select top 2,000 most responsive/variable genes across conditions (by delta std + mean expr filter)
    expr_mean = ctrl_mat.mean(axis=0)
    delta_std = delta_mat.std(axis=0)
    score = delta_std * (expr_mean > 0.01)
    top_idx = np.argsort(score)[::-1][:2000]
    top_idx = np.sort(top_idx)

    sel_genes = [kept_gene_names[i] for i in top_idx]
    sel_delta = delta_mat[:, top_idx]
    sel_ctrl = ctrl_mat[:, top_idx]

    pd.DataFrame({"gene": sel_genes, "in_op3_2416": [g in op3_gene_set for g in sel_genes]}).to_csv(
        out_dir / "sciplex3_genes.csv", index=False
    )
    out_meta.to_csv(out_dir / "sciplex3_rep_meta.csv", index=False)
    np.save(out_dir / "sciplex3_rep_delta.npy", sel_delta)
    np.save(out_dir / "sciplex3_rep_ctrl.npy", sel_ctrl)

    summary = {
        "n_genes": len(sel_genes),
        "n_genes_in_op3_2416": int(sum(g in op3_gene_set for g in sel_genes)),
        "n_rep_conditions": int(len(out_meta)),
        "dropped_low_cell_conditions": int(dropped_low),
        "dropped_no_smiles_conditions": int(dropped_no_smiles),
        "min_cells_threshold": min_cells,
        "n_unique_drugs": int(out_meta["sm_name"].nunique()),
        "n_unique_cell_lines": int(out_meta["cell_type"].nunique()),
        "unique_doses_nM": sorted(out_meta["dose_nM"].unique().tolist()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "sciplex3_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SCIPLEX3 PREP COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
