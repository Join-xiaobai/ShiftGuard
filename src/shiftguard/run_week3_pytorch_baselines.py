#!/usr/bin/env python3
"""Week 3 PyTorch GPU SOTA Baselines on shared OP3 / SciPlex3 splits (strictly calibrated):
  1. deep_ensemble : 5-member Dual-Branch Heteroscedastic MLP Ensemble (separate LayerNorm
                     cell & drug encoders to prevent OOD PCA blow-up; Gaussian Beta-NLL)
  2. pertdiff      : Calibrated Multimodal Conditional Diffusion (multimodal diffusion:
                     separate LayerNorm branches for control expr, all-MiniLM-L6-v2 cell semantics,
                     and drug features; global scalar scaling; deterministic multi-timestep
                     validation; K=20 DDIM(eta=0.5) stochastic reverse samples -> mean & std)
  3. map_kg        : Knowledge-Graph Augmented Zero-Shot Predictor (NMI 2026 MAP-KG 1-hop/2-hop
                     DRUG-GENE & GENE-GENE propagation + KG SVD embedding + residual gene gate)

Exports standardized .npz files scored identically by evaluate.py and merges into the dataset table.
"""

from __future__ import annotations
import os

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common_features import (
    build_map_kg_features,
    encode_cell_descriptions,
    featurize_smiles,
    fit_ctrl_pca,
    get_split_masks,
)
from evaluate import evaluate_npz


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Calibrated Dual-Branch Heteroscedastic Deep Ensemble MLP
# ---------------------------------------------------------------------------
class DualBranchHeteroscedasticMLP(nn.Module):
    def __init__(self, cell_dim: int, drug_dim: int, out_dim: int, hidden: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.cell_enc = nn.Sequential(
            nn.LayerNorm(cell_dim),
            nn.Linear(cell_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.drug_enc = nn.Sequential(
            nn.LayerNorm(drug_dim),
            nn.Linear(drug_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)

    def forward(self, cell_x: torch.Tensor, drug_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hc = self.cell_enc(cell_x)
        hd = self.drug_enc(drug_x)
        h = self.fusion(torch.cat([hc, hd], dim=-1))
        mu = self.mu_head(h)
        logvar = torch.clamp(self.logvar_head(h), min=-10.0, max=2.0)
        return mu, logvar


def train_deep_ensemble(
    cell_tr: np.ndarray,
    drug_tr: np.ndarray,
    y_tr: np.ndarray,
    cell_va: np.ndarray,
    drug_va: np.ndarray,
    y_va: np.ndarray,
    cell_te: np.ndarray,
    drug_te: np.ndarray,
    seed: int,
    device: torch.device,
    n_members: int = 5,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    mus = []
    vars_aleatoric = []

    ds_tr = TensorDataset(
        torch.from_numpy(cell_tr).float(),
        torch.from_numpy(drug_tr).float(),
        torch.from_numpy(y_tr).float(),
    )
    c_va_t = torch.from_numpy(cell_va).float().to(device)
    d_va_t = torch.from_numpy(drug_va).float().to(device)
    y_va_t = torch.from_numpy(y_va).float().to(device)
    c_te_t = torch.from_numpy(cell_te).float().to(device)
    d_te_t = torch.from_numpy(drug_te).float().to(device)

    for m_idx in range(n_members):
        set_seed(seed * 100 + m_idx)
        model = DualBranchHeteroscedasticMLP(cell_tr.shape[1], drug_tr.shape[1], y_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

        best_val = float("inf")
        best_state = None
        bad = 0

        for _ in range(epochs):
            model.train()
            for bc, bd, by in loader:
                bc, bd, by = bc.to(device), bd.to(device), by.to(device)
                mu, logvar = model(bc, bd)
                inv_var = torch.exp(-logvar)
                sq = (by - mu) ** 2
                loss = 0.5 * (logvar + sq * inv_var).mean() + 0.5 * F.mse_loss(mu, by)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_mu, _ = model(c_va_t, d_va_t)
                v_loss = float(F.mse_loss(v_mu, y_va_t).item())
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 18:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_mu, te_lv = model(c_te_t, d_te_t)
            mus.append(te_mu.cpu().numpy())
            vars_aleatoric.append(torch.exp(te_lv).cpu().numpy())

    mu_stack = np.stack(mus, axis=0)
    mean_pred = mu_stack.mean(axis=0).astype(np.float32)
    epistemic_var = mu_stack.var(axis=0)
    aleatoric_var = np.mean(np.stack(vars_aleatoric, axis=0), axis=0)
    total_std = np.sqrt(np.maximum(epistemic_var + aleatoric_var, 1e-8)).astype(np.float32)
    return mean_pred, total_std


# ---------------------------------------------------------------------------
# 2. Calibrated PertDiff Multimodal Conditional Diffusion 
#    - Separate LayerNorm encoders for control expr, MiniLM cell semantics, and drug features
#    - Global scalar scaling (preserves true relative gene variances)
#    - Deterministic multi-timestep validation + full cosine schedule
#    - K=20 DDIM (eta=0.5, 25 steps) trajectories -> accurate mean & genuine diffusion std
# ---------------------------------------------------------------------------
class DyT(nn.Module):
    def __init__(self, dim: int, alpha_init: float = 0.5) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.alpha * x) * self.weight + self.bias


class PertDiffDenoiser(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        ctrl_dim: int,
        sem_dim: int,
        drug_dim: int,
        hidden: int = 512,
        time_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.ctrl_enc = nn.Sequential(nn.LayerNorm(ctrl_dim), nn.Linear(ctrl_dim, hidden), DyT(hidden), nn.SiLU())
        self.sem_enc = nn.Sequential(nn.LayerNorm(sem_dim), nn.Linear(sem_dim, hidden), DyT(hidden), nn.SiLU())
        self.drug_enc = nn.Sequential(nn.LayerNorm(drug_dim), nn.Linear(drug_dim, hidden), DyT(hidden), nn.SiLU())
        self.cond_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            DyT(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.x_in = nn.Linear(gene_dim, hidden)
        self.block1 = nn.Sequential(DyT(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(DyT(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.block3 = nn.Sequential(DyT(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.out_norm = DyT(hidden)
        self.out_proj = nn.Linear(hidden, gene_dim)

    def _sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        ctrl_z: torch.Tensor,
        cell_sem: torch.Tensor,
        drug_x: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cond_fuse(torch.cat([self.ctrl_enc(ctrl_z), self.sem_enc(cell_sem), self.drug_enc(drug_x)], dim=-1))
        h = self.x_in(x_t) + self.time_mlp(self._sinusoidal_t(t)) + c
        h = h + self.block1(h)
        h = h + self.block2(h)
        h = h + self.block3(h)
        return self.out_proj(self.out_norm(h))


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> np.ndarray:
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float64)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 1e-4, 0.999).astype(np.float32)


def train_and_sample_pertdiff(
    ctrl_tr: np.ndarray,
    sem_tr: np.ndarray,
    drug_tr: np.ndarray,
    y_tr: np.ndarray,
    ctrl_va: np.ndarray,
    sem_va: np.ndarray,
    drug_va: np.ndarray,
    y_va: np.ndarray,
    ctrl_te: np.ndarray,
    sem_te: np.ndarray,
    drug_te: np.ndarray,
    seed: int,
    device: torch.device,
    timesteps: int = 100,
    ddim_steps: int = 25,
    ddim_eta: float = 0.5,
    n_samples: int = 20,
    epochs: int = 260,
    batch_size: int = 64,
    lr: float = 5e-4,
) -> tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    # Global scalar scaling preserves true gene variance hierarchy without amplifying near-zero genes
    y_mean = y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    y_global_scale = max(float(np.std(y_tr - y_mean)), 1e-3)
    y_tr_n = ((y_tr - y_mean) / y_global_scale).astype(np.float32)
    y_va_n = ((y_va - y_mean) / y_global_scale).astype(np.float32)

    betas = torch.from_numpy(cosine_beta_schedule(timesteps)).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_ab = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alphas_cumprod)

    model = PertDiffDenoiser(
        gene_dim=y_tr.shape[1],
        ctrl_dim=ctrl_tr.shape[1],
        sem_dim=sem_tr.shape[1],
        drug_dim=drug_tr.shape[1],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(ctrl_tr).float(),
            torch.from_numpy(sem_tr).float(),
            torch.from_numpy(drug_tr).float(),
            torch.from_numpy(y_tr_n).float(),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    c_va_t = torch.from_numpy(ctrl_va).float().to(device)
    s_va_t = torch.from_numpy(sem_va).float().to(device)
    d_va_t = torch.from_numpy(drug_va).float().to(device)
    y_va_t = torch.from_numpy(y_va_n).float().to(device)

    # Fixed deterministic validation noise across 5 timesteps (eliminates noisy early-stopping)
    val_gen = torch.Generator(device=device).manual_seed(seed + 999)
    val_ts = [10, 30, 50, 70, 90]
    val_noises = [torch.randn(y_va_t.shape, generator=val_gen, device=device) for _ in val_ts]

    best_val = float("inf")
    best_state = None
    bad = 0

    for ep in range(epochs):
        model.train()
        for bc, bs, bd, by0 in loader:
            bc, bs, bd, by0 = bc.to(device), bs.to(device), bd.to(device), by0.to(device)
            t = torch.randint(0, timesteps, (bc.size(0),), device=device)
            noise = torch.randn_like(by0)
            x_t = sqrt_ab[t].unsqueeze(-1) * by0 + sqrt_one_minus_ab[t].unsqueeze(-1) * noise
            x0_hat = model(x_t, t, bc, bs, bd)
            loss = F.mse_loss(x0_hat, by0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                v_sum = 0.0
                for tv, eps_v in zip(val_ts, val_noises):
                    t_vec = torch.full((c_va_t.size(0),), tv, device=device, dtype=torch.long)
                    x_v = sqrt_ab[t_vec].unsqueeze(-1) * y_va_t + sqrt_one_minus_ab[t_vec].unsqueeze(-1) * eps_v
                    v_sum += float(F.mse_loss(model(x_v, t_vec, c_va_t, s_va_t, d_va_t), y_va_t).item())
                v_loss = v_sum / len(val_ts)
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # DDIM(eta=0.5) stochastic reverse sampling across K=20 independent trajectories
    c_te_t = torch.from_numpy(ctrl_te).float().to(device)
    s_te_t = torch.from_numpy(sem_te).float().to(device)
    d_te_t = torch.from_numpy(drug_te).float().to(device)
    n_test = c_te_t.size(0)
    gene_dim = y_tr.shape[1]

    step_seq = np.linspace(timesteps - 1, 0, ddim_steps, dtype=int).tolist()
    samples_all = np.zeros((n_samples, n_test, gene_dim), dtype=np.float32)

    with torch.no_grad():
        for s_idx in range(n_samples):
            x = torch.randn((n_test, gene_dim), device=device)
            for idx_s, t_cur in enumerate(step_seq):
                t_vec = torch.full((n_test,), t_cur, device=device, dtype=torch.long)
                x0_hat = torch.clamp(model(x, t_vec, c_te_t, s_te_t, d_te_t), -12.0, 12.0)
                if idx_s == len(step_seq) - 1:
                    x = x0_hat
                    break
                t_next = step_seq[idx_s + 1]
                ab_cur = alphas_cumprod[t_cur]
                ab_next = alphas_cumprod[t_next]
                eps_hat = (x - torch.sqrt(ab_cur) * x0_hat) / torch.clamp(torch.sqrt(1.0 - ab_cur), min=1e-5)
                sigma = ddim_eta * torch.sqrt(((1.0 - ab_next) / (1.0 - ab_cur)) * (1.0 - ab_cur / ab_next))
                dir_xt = torch.sqrt(torch.clamp(1.0 - ab_next - sigma**2, min=0.0)) * eps_hat
                x = torch.sqrt(ab_next) * x0_hat + dir_xt + sigma * torch.randn_like(x)
            samples_all[s_idx] = (x.cpu().numpy() * y_global_scale + y_mean).astype(np.float32)

    pred_mean = samples_all.mean(axis=0).astype(np.float32)
    pred_std = np.maximum(samples_all.std(axis=0, ddof=1), 1e-6).astype(np.float32)
    return pred_mean, pred_std


# ---------------------------------------------------------------------------
# 3. MAP-KG Knowledge-Graph Augmented Zero-Shot Predictor (11 GiB-compatible)
# ---------------------------------------------------------------------------
class MAPKGPredictor(nn.Module):
    def __init__(self, cell_dim: int, drug_dim: int, kg_emb_dim: int, gene_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.cell_enc = nn.Sequential(nn.LayerNorm(cell_dim), nn.Linear(cell_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.drug_enc = nn.Sequential(nn.LayerNorm(drug_dim), nn.Linear(drug_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.kg_enc = nn.Sequential(nn.Linear(kg_emb_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.delta_head = nn.Linear(hidden, gene_dim)
        self.kg_gate = nn.Linear(hidden, gene_dim)
        self.logvar_head = nn.Linear(hidden, gene_dim)

    def forward(
        self,
        cell_x: torch.Tensor,
        drug_x: torch.Tensor,
        kg_emb: torch.Tensor,
        kg_prior: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc = self.cell_enc(cell_x)
        hd = self.drug_enc(drug_x)
        hk = self.kg_enc(kg_emb)
        h = self.fusion(torch.cat([hc, hd, hk], dim=-1))
        mu = self.delta_head(h) + torch.tanh(self.kg_gate(h)) * kg_prior
        logvar = torch.clamp(self.logvar_head(h), min=-10.0, max=2.0)
        return mu, logvar


def train_map_kg(
    cell_tr: np.ndarray,
    drug_tr: np.ndarray,
    kg_emb_tr: np.ndarray,
    kg_pri_tr: np.ndarray,
    y_tr: np.ndarray,
    cell_va: np.ndarray,
    drug_va: np.ndarray,
    kg_emb_va: np.ndarray,
    kg_pri_va: np.ndarray,
    y_va: np.ndarray,
    cell_te: np.ndarray,
    drug_te: np.ndarray,
    kg_emb_te: np.ndarray,
    kg_pri_te: np.ndarray,
    seed: int,
    device: torch.device,
    n_members: int = 3,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    mus = []
    vars_al = []
    ds_tr = TensorDataset(
        torch.from_numpy(cell_tr).float(),
        torch.from_numpy(drug_tr).float(),
        torch.from_numpy(kg_emb_tr).float(),
        torch.from_numpy(kg_pri_tr).float(),
        torch.from_numpy(y_tr).float(),
    )
    va_t = [torch.from_numpy(a).float().to(device) for a in (cell_va, drug_va, kg_emb_va, kg_pri_va, y_va)]
    te_t = [torch.from_numpy(a).float().to(device) for a in (cell_te, drug_te, kg_emb_te, kg_pri_te)]

    for m_idx in range(n_members):
        set_seed(seed * 100 + 30 + m_idx)
        model = MAPKGPredictor(
            cell_dim=cell_tr.shape[1],
            drug_dim=drug_tr.shape[1],
            kg_emb_dim=kg_emb_tr.shape[1],
            gene_dim=y_tr.shape[1],
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

        best_val = float("inf")
        best_state = None
        bad = 0
        for _ in range(epochs):
            model.train()
            for bc, bd, bke, bkp, by in loader:
                bc, bd, bke, bkp, by = (
                    bc.to(device),
                    bd.to(device),
                    bke.to(device),
                    bkp.to(device),
                    by.to(device),
                )
                mu, lv = model(bc, bd, bke, bkp)
                loss = 0.5 * (lv + ((by - mu) ** 2) * torch.exp(-lv)).mean() + 0.5 * F.mse_loss(mu, by)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_mu, _ = model(va_t[0], va_t[1], va_t[2], va_t[3])
                v_loss = float(F.mse_loss(v_mu, va_t[4]).item())
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 15:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_mu, te_lv = model(te_t[0], te_t[1], te_t[2], te_t[3])
            mus.append(te_mu.cpu().numpy())
            vars_al.append(torch.exp(te_lv).cpu().numpy())

    mu_stack = np.stack(mus, axis=0)
    mean_pred = mu_stack.mean(axis=0).astype(np.float32)
    total_std = np.sqrt(np.maximum(mu_stack.var(axis=0) + np.mean(np.stack(vars_al, axis=0), axis=0), 1e-8)).astype(
        np.float32
    )
    return mean_pred, total_std


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calibrated Week 3 PyTorch GPU SOTA baselines.")
    parser.add_argument("--dataset", choices=["op3", "sciplex3"], required=True)
    parser.add_argument("--models", nargs="+", default=["deep_ensemble", "pertdiff", "map_kg"])
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running calibrated Week 3 PyTorch baselines on {args.dataset} | device={device} | models={args.models}", flush=True)

    base = Path(os.environ.get("SHIFTGUARD_DATA_ROOT", "./data"))
    proc = base / "data" / "processed" / args.dataset
    out_dir = base / "results" / f"week3_{args.dataset}"
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "op3":
        meta = pd.read_csv(proc / "op3_donor_meta.csv")
        y_delta = np.load(proc / "op3_donor_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "op3_donor_ctrl.npy").astype(np.float32)
        genes = pd.read_csv(proc / "op3_genes.csv")["gene"].astype(str).tolist()
        cell_col, donor_col, dose_col = "cell_type_orig", "donor_id", "dose_uM"
    else:
        meta = pd.read_csv(proc / "sciplex3_rep_meta.csv")
        y_delta = np.load(proc / "sciplex3_rep_delta.npy").astype(np.float32)
        ctrl_expr = np.load(proc / "sciplex3_rep_ctrl.npy").astype(np.float32)
        genes = pd.read_csv(proc / "sciplex3_genes.csv")["gene"].astype(str).tolist()
        cell_col, donor_col, dose_col = "cell_type", "replicate", "dose_nM"

    print("[Prep] Computing chemical features, MiniLM cell semantics, and MAP-KG target graph...", flush=True)
    drug_chem = featurize_smiles(meta["canonical_smiles"].astype(str).tolist())
    dose_feat = np.log10(np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3) + 1.0).astype(np.float32)[:, None]
    drug_with_dose = np.hstack([drug_chem, dose_feat]).astype(np.float32)

    minilm_dir = base / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"
    cell_emb_map = encode_cell_descriptions(meta[cell_col].astype(str).tolist(), minilm_dir)
    cell_sem = np.vstack([cell_emb_map[str(c)] for c in meta[cell_col]]).astype(np.float32)

    need_kg = "map_kg" in args.models
    if need_kg:
        kg_prior, kg_emb = build_map_kg_features(
            meta=meta,
            gene_names=genes,
            map_kg_dir=base / "data/map_kg",
            drug_col="sm_name",
            smiles_col="canonical_smiles",
        )
    else:
        kg_prior, kg_emb = None, None

    all_results: dict[str, Any] = {}
    for split_name in args.splits:
        all_results[split_name] = {m: [] for m in args.models}
        for seed in args.seeds:
            split_path = proc / "splits" / f"{args.dataset}_{split_name}_seed{seed}.json"
            split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
            tr_m, va_m, te_m = get_split_masks(meta, split_cfg, "sm_name", cell_col, donor_col)
            if va_m.sum() == 0:
                va_m = tr_m

            pca = fit_ctrl_pca(ctrl_expr[tr_m], n_components=64, seed=seed)
            ctrl_z = pca.transform(ctrl_expr).astype(np.float32)
            cz_mean = ctrl_z[tr_m].mean(axis=0, keepdims=True)
            cz_std = np.maximum(ctrl_z[tr_m].std(axis=0, keepdims=True), 1e-4)
            ctrl_z = np.clip((ctrl_z - cz_mean) / cz_std, -6.0, 6.0)

            y_tr, y_va, y_te = y_delta[tr_m], y_delta[va_m], y_delta[te_m]

            for model_name in args.models:
                t0 = time.time()
                if model_name == "deep_ensemble":
                    pred_mu, pred_std = train_deep_ensemble(
                        ctrl_z[tr_m], drug_with_dose[tr_m], y_tr,
                        ctrl_z[va_m], drug_with_dose[va_m], y_va,
                        ctrl_z[te_m], drug_with_dose[te_m],
                        seed=seed, device=device,
                    )
                elif model_name == "pertdiff":
                    pred_mu, pred_std = train_and_sample_pertdiff(
                        ctrl_z[tr_m], cell_sem[tr_m], drug_with_dose[tr_m], y_tr,
                        ctrl_z[va_m], cell_sem[va_m], drug_with_dose[va_m], y_va,
                        ctrl_z[te_m], cell_sem[te_m], drug_with_dose[te_m],
                        seed=seed, device=device,
                    )
                elif model_name == "map_kg":
                    pred_mu, pred_std = train_map_kg(
                        ctrl_z[tr_m], drug_with_dose[tr_m], kg_emb[tr_m], kg_prior[tr_m], y_tr,
                        ctrl_z[va_m], drug_with_dose[va_m], kg_emb[va_m], kg_prior[va_m], y_va,
                        ctrl_z[te_m], drug_with_dose[te_m], kg_emb[te_m], kg_prior[te_m],
                        seed=seed, device=device,
                    )
                else:
                    raise ValueError(f"Unknown model {model_name}")

                npz_path = preds_dir / f"{args.dataset}_{split_name}_seed{seed}_{model_name}.npz"
                np.savez_compressed(npz_path, y_true=y_te, y_pred_mean=pred_mu, y_pred_std=pred_std)
                metrics = evaluate_npz(npz_path)
                all_results[split_name][model_name].append(metrics)
                pm = metrics["prediction_metrics"]
                um = metrics["uncertainty_metrics"]
                print(
                    f"[{args.dataset} | {split_name} | seed={seed} | {model_name}] "
                    f"MRRMSE={pm['mrrmse']:.4f} Top20-r={pm['delta_pearson_top20_deg']:.4f} "
                    f"Rho={um['error_uncertainty_spearman']:.3f} AURC={um['selective_prediction_aurc']:.4f} "
                    f"PICP90={um['picp_90']:.3f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    out_json = out_dir / f"{args.dataset}_week3_pytorch_baselines_table.json"
    agg: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for split_name, mdict in all_results.items():
        agg.setdefault(split_name, {})
        for m_name, runs in mdict.items():
            vals: dict[str, list[float]] = {}
            for r in runs:
                for sec in ("prediction_metrics", "uncertainty_metrics"):
                    if r.get(sec):
                        for k, v in r[sec].items():
                            if isinstance(v, (int, float)):
                                vals.setdefault(k, []).append(float(v))
            agg[split_name][m_name] = {
                k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
                for k, v in vals.items()
            }

    out_json.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"CALIBRATED RUN DONE in {time.time()-t_start:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
