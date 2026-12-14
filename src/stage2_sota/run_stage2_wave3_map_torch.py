#!/usr/bin/env python3
"""Stage 2 Wave 3 (PyTorch): Official MAP Architecture (MAP-KG + Bidirectional Llama Transformer).

Runs inside python on identical frozen 3-seed splits (42, 123, 2026)
and identical OP3 (2,416 HVGs) / SciPlex3 (2,000 HVGs) gene universes, importing
verbatim official MAP modules from repos/map/MAP/:
  - model.components: CellProjector, DrugProjector, ConcentrationEmbedding, ResidualProjector, ProjectOut
  - model.gene_decoders: LatentToGeneDecoder
  - model.transformer_encoder: get_transformer_backbone(key="llama", ...) (LlamaBidirectionalModel + NoRoPE)
paired with real RainGate/MAP-KG 1-hop + 2-hop pharmacological drug-gene priors from data/map_kg/.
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
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
sys.path.insert(0, str(BASE / "scripts" / "mvp"))

from common_features import build_map_kg_features, featurize_smiles, get_split_masks  # noqa: E402
from evaluate import evaluate_npz  # noqa: E402

sys.path.append(str(BASE / "repos" / "map" / "MAP"))
from model.components import (  # noqa: E402
    CellProjector,
    ConcentrationEmbedding,
    DrugProjector,
    ProjectOut,
    ResidualProjector,
)
from model.gene_decoders import LatentToGeneDecoder  # noqa: E402
from model.transformer_encoder import (  # noqa: E402
    ST_small_transformer_backbone_kwargs,
    get_transformer_backbone,
)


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


class OfficialMAPArchitecture(nn.Module):
    """Official MAP perturbation architecture using verbatim MAP modules + real MAP-KG priors."""

    def __init__(
        self,
        gene_dim: int,
        drug_dim: int,
        dim_emb: int = 256,
        latent_dim: int = 512,
        n_gene_tokens: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gene_dim = gene_dim
        self.dim_emb = dim_emb
        self.n_gene_tokens = n_gene_tokens
        self.chunk_dim = math.ceil(gene_dim / n_gene_tokens)
        self.padded_gene_dim = self.chunk_dim * n_gene_tokens

        # Verbatim MAP components
        self.cell_projector = CellProjector(
            n_layers=3, d_cell=gene_dim, d_out=dim_emb, hidden_dim=latent_dim, dropout=dropout
        )
        self.drug_projector = DrugProjector(d_in=drug_dim, d_out=dim_emb, dropout=dropout)
        self.conc_embed = ConcentrationEmbedding(d_model=dim_emb, dropout=dropout)
        # Gene module tokens combine basal expression slice + MAP-KG 1/2-hop target prior slice
        self.gene_token_projector = ResidualProjector(
            input_dim=self.chunk_dim * 2, output_dim=dim_emb, hidden_dim=dim_emb
        )
        self.gene_pos_emb = nn.Parameter(torch.randn(1, n_gene_tokens, dim_emb) * 0.02)

        backbone_kwargs = ST_small_transformer_backbone_kwargs.copy()
        backbone_kwargs["max_position_embeddings"] = n_gene_tokens + 4
        backbone_kwargs["hidden_size"] = dim_emb
        backbone_kwargs["intermediate_size"] = dim_emb * 4
        backbone_kwargs["num_hidden_layers"] = 4
        backbone_kwargs["num_attention_heads"] = 8
        backbone_kwargs["num_key_value_heads"] = 8
        backbone_kwargs["head_dim"] = dim_emb // 8
        self.transformer_backbone, _ = get_transformer_backbone(key="llama", kwargs=backbone_kwargs)

        self.project_out = ProjectOut(hidden_dim=dim_emb, output_dim=latent_dim, dropout=dropout)
        self.gene_decoder = LatentToGeneDecoder(
            latent_dim=latent_dim,
            gene_dim=gene_dim,
            hidden_dims=[512, 1024],
            dropout=dropout,
            residual_decoder=False,
        )

    def _pad_genes(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded_gene_dim == self.gene_dim:
            return x
        return F.pad(x, (0, self.padded_gene_dim - self.gene_dim), value=0.0)

    def forward(
        self,
        ctrl_expr: torch.Tensor,
        drug_feat: torch.Tensor,
        conc_uM: torch.Tensor,
        kg_prior: torch.Tensor,
        is_perturbed: torch.Tensor,
    ) -> torch.Tensor:
        bsz = ctrl_expr.size(0)
        cell_tokens = self.cell_projector(ctrl_expr)  # (B, D)
        drug_tokens = self.drug_projector(drug_feat) + self.conc_embed(conc_uM)
        drug_tokens = drug_tokens * is_perturbed.unsqueeze(-1)

        ctrl_chunks = self._pad_genes(ctrl_expr).reshape(bsz, self.n_gene_tokens, self.chunk_dim)
        kg_chunks = self._pad_genes(kg_prior * is_perturbed.unsqueeze(-1)).reshape(
            bsz, self.n_gene_tokens, self.chunk_dim
        )
        gene_tokens = self.gene_token_projector(torch.cat([ctrl_chunks, kg_chunks], dim=-1)) + self.gene_pos_emb

        # Official MAP token ordering: [CLS (cell) | Drug+KG+Conc | Gene tokens]
        seq = torch.cat([cell_tokens.unsqueeze(1), drug_tokens.unsqueeze(1), gene_tokens], dim=1)
        out = self.transformer_backbone(inputs_embeds=seq).last_hidden_state
        res_pred = out[:, 0, :]
        pred_latent = self.project_out(cell_tokens + res_pred)
        return self.gene_decoder(pred_latent)


def run_map_official(
    ctrl_tr: np.ndarray,
    y_tr: np.ndarray,
    drug_tr: np.ndarray,
    conc_tr: np.ndarray,
    kg_tr: np.ndarray,
    ctrl_va: np.ndarray,
    y_va: np.ndarray,
    drug_va: np.ndarray,
    conc_va: np.ndarray,
    kg_va: np.ndarray,
    ctrl_te: np.ndarray,
    drug_te: np.ndarray,
    conc_te: np.ndarray,
    kg_te: np.ndarray,
    seed: int,
    device: torch.device,
    max_epochs: int = 80,
    batch_size: int = 64,
    n_mc_draws: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    G = y_tr.shape[1]

    d_mean = drug_tr.mean(axis=0, keepdims=True)
    d_std = np.maximum(drug_tr.std(axis=0, keepdims=True), 1e-3)
    drug_tr_n = np.clip((drug_tr - d_mean) / d_std, -6.0, 6.0).astype(np.float32)
    drug_va_n = np.clip((drug_va - d_mean) / d_std, -6.0, 6.0).astype(np.float32)
    drug_te_n = np.clip((drug_te - d_mean) / d_std, -6.0, 6.0).astype(np.float32)

    model = OfficialMAPArchitecture(
        gene_dim=G,
        drug_dim=drug_tr_n.shape[1],
        dim_emb=256,
        latent_dim=512,
        n_gene_tokens=32,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=2e-5)

    treated_tr = np.maximum(ctrl_tr + y_tr, 0.0).astype(np.float32)
    ds_tr = TensorDataset(
        torch.tensor(ctrl_tr, dtype=torch.float32),
        torch.tensor(treated_tr, dtype=torch.float32),
        torch.tensor(drug_tr_n, dtype=torch.float32),
        torch.tensor(conc_tr, dtype=torch.float32),
        torch.tensor(kg_tr, dtype=torch.float32),
    )
    loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    def predict_counterfactual_delta(
        c_arr: np.ndarray,
        d_arr: np.ndarray,
        co_arr: np.ndarray,
        k_arr: np.ndarray,
        mc_dropout: bool = False,
        chunk: int = 256,
    ) -> np.ndarray:
        model.eval()
        if mc_dropout:
            _enable_mc_dropout(model)
        preds = np.zeros_like(c_arr, dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for start in range(0, len(c_arr), chunk):
                end = min(start + chunk, len(c_arr))
                bc = torch.tensor(c_arr[start:end], dtype=torch.float32, device=device)
                bd = torch.tensor(d_arr[start:end], dtype=torch.float32, device=device)
                bco = torch.tensor(co_arr[start:end], dtype=torch.float32, device=device)
                bk = torch.tensor(k_arr[start:end], dtype=torch.float32, device=device)
                ones = torch.ones(end - start, dtype=torch.float32, device=device)
                zeros = torch.zeros(end - start, dtype=torch.float32, device=device)
                out_p = model(bc, bd, bco, bk, ones)
                out_0 = model(bc, torch.zeros_like(bd), torch.full_like(bco, 1e-3), torch.zeros_like(bk), zeros)
                preds[start:end] = (out_p - out_0).float().cpu().numpy()
        return preds

    best_val_mse = float("inf")
    best_state = None
    wait = 0

    for epoch in range(max_epochs):
        model.train()
        for bc, bt, bd, bco, bk in loader:
            bc, bt, bd, bco, bk = (
                bc.to(device),
                bt.to(device),
                bd.to(device),
                bco.to(device),
                bk.to(device),
            )
            # Randomly turn 15% of rows into unperturbed control anchors so counterfactual zero-pert is exact
            mask_ctrl = torch.tensor(rng.random(bc.size(0)) < 0.15, device=device)
            is_pert = (~mask_ctrl).float()
            bt_use = torch.where(mask_ctrl.unsqueeze(-1), bc, bt)
            bd_use = torch.where(mask_ctrl.unsqueeze(-1), torch.zeros_like(bd), bd)
            bco_use = torch.where(mask_ctrl, torch.full_like(bco, 1e-3), bco)
            bk_use = torch.where(mask_ctrl.unsqueeze(-1), torch.zeros_like(bk), bk)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(bc, bd_use, bco_use, bk_use, is_pert)
                loss = F.mse_loss(pred.float(), bt_use.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 3 == 0 or epoch == max_epochs - 1:
            va_pred = predict_counterfactual_delta(ctrl_va, drug_va_n, conc_va, kg_va, mc_dropout=False)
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

    def mc_sample_delta(c_arr, d_arr, co_arr, k_arr, k_draws: int) -> tuple[np.ndarray, np.ndarray]:
        draws = np.zeros((k_draws, len(c_arr), G), dtype=np.float32)
        for k in range(k_draws):
            draws[k] = predict_counterfactual_delta(c_arr, d_arr, co_arr, k_arr, mc_dropout=True)
        return draws.mean(axis=0), draws.std(axis=0, ddof=1)

    va_mu, va_raw_std = mc_sample_delta(ctrl_va, drug_va_n, conc_va, kg_va, k_draws=8)
    te_mu, te_raw_std = mc_sample_delta(ctrl_te, drug_te_n, conc_te, kg_te, k_draws=n_mc_draws)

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
    print(f"=== Stage 2 Wave 3 Official MAP (MAP-KG + Bidirectional Llama) | device={device} ===", flush=True)
    model_name = "map_official"
    map_kg_dir = BASE / "data" / "map_kg"

    for ds in args.datasets:
        proc = BASE / "data" / "processed" / ds
        if ds == "op3":
            meta = pd.read_csv(proc / "op3_donor_meta.csv")
            y_delta = np.load(proc / "op3_donor_delta.npy").astype(np.float32)
            ctrl_expr = np.load(proc / "op3_donor_ctrl.npy").astype(np.float32)
            genes_df = pd.read_csv(proc / "op3_genes.csv")
            cell_col, donor_col, dose_col, dose_div = "cell_type_orig", "donor_id", "dose_uM", 1.0
        else:
            meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
            y_delta = np.load(proc / "sciplex3_rep_delta.npy").astype(np.float32)
            ctrl_expr = np.load(proc / "sciplex3_rep_ctrl.npy").astype(np.float32)
            genes_df = pd.read_csv(proc / "sciplex3_genes.csv")
            cell_col, donor_col, dose_col, dose_div = "cell_type", "replicate", "dose_nM", 1000.0

        gene_col = "gene_symbol" if "gene_symbol" in genes_df.columns else genes_df.columns[0]
        gene_names = genes_df[gene_col].astype(str).tolist()
        drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
        kg_prior, kg_emb = build_map_kg_features(meta, gene_names, map_kg_dir)
        drug_all = np.hstack([drug_chem, kg_emb]).astype(np.float32)
        conc_uM = np.clip(meta[dose_col].astype(float).to_numpy() / dose_div, 1e-3, 1e3).astype(np.float32)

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

                te_mu, te_std, cal_info = run_map_official(
                    ctrl_expr[tr_m], y_delta[tr_m], drug_all[tr_m], conc_uM[tr_m], kg_prior[tr_m],
                    ctrl_expr[va_m], y_delta[va_m], drug_all[va_m], conc_uM[va_m], kg_prior[va_m],
                    ctrl_expr[te_m], drug_all[te_m], conc_uM[te_m], kg_prior[te_m],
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
    print("STAGE2_WAVE3_MAP_TORCH_DONE", flush=True)


if __name__ == "__main__":
    main()
