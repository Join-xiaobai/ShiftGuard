#!/usr/bin/env python3
"""Stage 2 Wave 1 (PyTorch): Verbatim Official chemCPA (ComPert) & Official PertDiff (ControlNet+GaussianDiffusion).

Runs on identical frozen 3-seed splits (42, 123, 2026) and identical OP3 (2,416 HVGs) /
SciPlex3 (2,000 HVGs) gene universes, with strictly validation-only early stopping and
validation-only post-hoc uncertainty calibration (zero test leakage).

Exports standardized .npz predictions + metrics JSON to:
  $SHIFTGUARD_DATA_ROOT/results/stage2_sota/{chemcpa_official,pertdiff_official}/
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
sys.path.insert(0, str(BASE / "repos" / "chemcpa"))
sys.path.insert(0, str(BASE / "repos" / "pertdiff" / "code"))

from common_features import encode_cell_descriptions, featurize_smiles, get_split_masks  # noqa: E402
from evaluate import evaluate_npz  # noqa: E402
from chemCPA.model import ComPert  # noqa: E402
from improved_diffusion.fnn import CrossAttentionGeneWise, DyT  # noqa: E402
from improved_diffusion.nn import timestep_embedding  # noqa: E402
from improved_diffusion.script_util import create_gaussian_diffusion  # noqa: E402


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
    """Strictly validation-only scale + additive floor calibration minimizing Gaussian NLL + IS90."""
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
    cal_std_te = np.sqrt((scale * r_te) ** 2 + floor_var).astype(np.float32)
    return cal_std_te, {"val_scale": round(scale, 5), "floor_var": round(floor_var, 8)}


# ---------------------------------------------------------------------------
# 1. Verbatim Official chemCPA (ComPert from repos/chemcpa/chemCPA/model.py)
# ---------------------------------------------------------------------------
def run_chemcpa_official(
    ctrl_tr: np.ndarray,
    y_tr: np.ndarray,
    didx_tr: np.ndarray,
    dose_tr: np.ndarray,
    ctrl_va: np.ndarray,
    y_va: np.ndarray,
    didx_va: np.ndarray,
    dose_va: np.ndarray,
    ctrl_te: np.ndarray,
    didx_te: np.ndarray,
    dose_te: np.ndarray,
    drug_emb_table: np.ndarray,
    seed: int,
    device: torch.device,
    max_epochs: int = 80,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    set_seed(seed)
    G = y_tr.shape[1]
    n_drugs = drug_emb_table.shape[0]
    drug_emb_layer = nn.Embedding.from_pretrained(
        torch.tensor(drug_emb_table, dtype=torch.float32), freeze=True
    )

    hparams = {
        "dim": 64,
        "dosers_width": 64,
        "dosers_depth": 2,
        "dosers_lr": 1e-3,
        "dosers_wd": 1e-6,
        "autoencoder_width": 512,
        "autoencoder_depth": 3,
        "adversary_width": 128,
        "adversary_depth": 2,
        "reg_adversary": 1.0,
        "penalty_adversary": 1.0,
        "autoencoder_lr": 1e-3,
        "adversary_lr": 3e-4,
        "autoencoder_wd": 1e-5,
        "adversary_wd": 1e-4,
        "adversary_steps": 2,
        "batch_size": 128,
        "step_size_lr": 30,
        "embedding_encoder_width": 256,
        "embedding_encoder_depth": 1,
    }
    model = ComPert(
        num_genes=G,
        num_drugs=n_drugs,
        num_covariates=[0],
        device=str(device),
        seed=0,  # deterministic official defaults + explicit hparams override
        patience=12,
        doser_type="amortized",
        decoder_activation="linear",
        hparams=hparams,
        drug_embeddings=drug_emb_layer,
        use_drugs_idx=True,
        enable_cpa_mode=False,
    ).to(device)

    ae_params = (
        list(model.encoder.parameters())
        + list(model.decoder.parameters())
        + list(model.drug_embedding_encoder.parameters())
    )
    opt_ae = torch.optim.AdamW(ae_params, lr=hparams["autoencoder_lr"], weight_decay=hparams["autoencoder_wd"])
    opt_doser = torch.optim.AdamW(model.dosers.parameters(), lr=hparams["dosers_lr"], weight_decay=hparams["dosers_wd"])
    opt_adv = torch.optim.AdamW(model.adversary_drugs.parameters(), lr=hparams["adversary_lr"], weight_decay=hparams["adversary_wd"])
    sched_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, T_max=max_epochs, eta_min=1e-5)

    # Target treated profile = ctrl + y_delta (official ComPert predicts treated genes from basal ctrl)
    x_tr_t = torch.tensor(ctrl_tr, dtype=torch.float32)
    y_tr_treated = torch.tensor(ctrl_tr + y_tr, dtype=torch.float32)
    di_tr_t = torch.tensor(didx_tr, dtype=torch.long)
    do_tr_t = torch.tensor(dose_tr, dtype=torch.float32)

    x_va_t = torch.tensor(ctrl_va, dtype=torch.float32, device=device)
    di_va_t = torch.tensor(didx_va, dtype=torch.long, device=device)
    do_va_t = torch.tensor(dose_va, dtype=torch.float32, device=device)
    x_te_t = torch.tensor(ctrl_te, dtype=torch.float32, device=device)
    di_te_t = torch.tensor(didx_te, dtype=torch.long, device=device)
    do_te_t = torch.tensor(dose_te, dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(x_tr_t, y_tr_treated, di_tr_t, do_tr_t), batch_size=128, shuffle=True)

    best_val_mse = float("inf")
    best_state = None
    wait = 0
    step_idx = 0

    for epoch in range(max_epochs):
        model.train()
        for bx_ctrl, by_treated, b_di, b_do in loader:
            bx_ctrl = bx_ctrl.to(device)
            by_treated = by_treated.to(device)
            b_di = b_di.to(device)
            b_do = b_do.to(device)
            step_idx += 1

            recons, _, (latent_basal, _, _) = model.predict(
                genes=bx_ctrl, drugs_idx=b_di, dosages=b_do, return_latent_basal=True
            )
            mean = recons[:, :G]
            var = torch.clamp(recons[:, G:], min=1e-4, max=25.0)

            # One-hot target for drug adversary
            drug_oh = F.one_hot(b_di, num_classes=n_drugs).float()

            if step_idx % hparams["adversary_steps"] == 0:
                opt_adv.zero_grad()
                lb_det = latent_basal.detach().requires_grad_(True)
                adv_logits = model.adversary_drugs(lb_det)
                loss_adv = model.loss_adversary_drugs(adv_logits, drug_oh)
                grad = torch.autograd.grad(adv_logits.sum(), lb_det, create_graph=True)[0]
                gp = (grad.pow(2).sum(dim=1)).mean()
                (loss_adv + hparams["penalty_adversary"] * gp).backward()
                torch.nn.utils.clip_grad_norm_(model.adversary_drugs.parameters(), 2.0)
                opt_adv.step()
            else:
                opt_ae.zero_grad()
                opt_doser.zero_grad()
                loss_rec = model.loss_autoencoder(mean, by_treated, var) + 0.5 * F.mse_loss(mean, by_treated)
                adv_logits = model.adversary_drugs(latent_basal)
                loss_adv = model.loss_adversary_drugs(adv_logits, drug_oh)
                loss_total = loss_rec - 0.1 * hparams["reg_adversary"] * loss_adv
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(ae_params, 2.0)
                torch.nn.utils.clip_grad_norm_(model.dosers.parameters(), 2.0)
                opt_ae.step()
                opt_doser.step()
        sched_ae.step()

        # Validation check (strictly val-only; counterfactual mu_treated - mu_basal cancels unseen-cell AE drift)
        model.eval()
        with torch.no_grad():
            va_rec, _, (va_lb, _, _) = model.predict(
                genes=x_va_t, drugs_idx=di_va_t, dosages=do_va_t, return_latent_basal=True
            )
            va_basal = model.decoder(va_lb)[:, :G]
            va_delta_pred = (va_rec[:, :G] - va_basal).cpu().numpy()
            val_mse = float(np.mean((va_delta_pred - y_va) ** 2))
        if val_mse < best_val_mse - 1e-6:
            best_val_mse = val_mse
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= 14:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_rec, _, (va_lb, _, _) = model.predict(
            genes=x_va_t, drugs_idx=di_va_t, dosages=do_va_t, return_latent_basal=True
        )
        va_basal = model.decoder(va_lb)[:, :G]
        va_mu = (va_rec[:, :G] - va_basal).cpu().numpy()
        va_raw_std = torch.sqrt(torch.clamp(va_rec[:, G:], min=1e-6)).cpu().numpy()

        te_rec, _, (te_lb, _, _) = model.predict(
            genes=x_te_t, drugs_idx=di_te_t, dosages=do_te_t, return_latent_basal=True
        )
        te_basal = model.decoder(te_lb)[:, :G]
        te_mu = (te_rec[:, :G] - te_basal).cpu().numpy().astype(np.float32)
        te_raw_std = torch.sqrt(torch.clamp(te_rec[:, G:], min=1e-6)).cpu().numpy()

    te_cal_std, cal_info = calibrate_std_val_only(y_va, va_mu, va_raw_std, te_raw_std)
    cal_info["best_val_mse"] = round(best_val_mse, 6)
    return te_mu, te_cal_std, cal_info


# ---------------------------------------------------------------------------
# 2. Official PertDiff ControlNet (verbatim DyT + CrossAttentionGeneWise + GaussianDiffusion)
# ---------------------------------------------------------------------------
class OfficialPertDiffControlNet(nn.Module):
    """Exact PertDiff ControlNet architecture (fnn.py) generalized from hardcoded G=978 to arbitrary G."""

    def __init__(self, gene_dim: int, drug_dim: int, cell_sem_dim: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.gene_dim = gene_dim
        self.profile = nn.Sequential(
            nn.Linear(gene_dim, 1024), DyT(1024), nn.SiLU(), nn.Dropout(dropout), nn.Linear(1024, gene_dim)
        )
        self.encoder1 = nn.Sequential(
            nn.Linear(gene_dim + 128, 1024), DyT(1024), nn.SiLU(), nn.Dropout(dropout), nn.Linear(1024, 512)
        )
        self.encoder2 = nn.Sequential(
            nn.Linear(512 + 128, 512), DyT(512), nn.SiLU(), nn.Dropout(dropout), nn.Linear(512, 256)
        )
        self.decoder1 = nn.Sequential(
            nn.Linear(256 + 128, 512), DyT(512), nn.SiLU(), nn.Dropout(dropout), nn.Linear(512, 512)
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(512 + 128, 1024), DyT(1024), nn.SiLU(), nn.Dropout(dropout), nn.Linear(1024, gene_dim)
        )
        self.linear_out = nn.Linear(gene_dim + 128, gene_dim)

        self.time_embed = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 128))

        # Control branch (exact PertDiff ControlNet zero-initialized skip connections)
        self.zero_condition = nn.Linear(gene_dim, gene_dim)
        self.zero_g = nn.Linear(gene_dim, gene_dim)
        self.zero_512 = nn.Linear(512, 512)
        self.zero_256 = nn.Linear(256, 256)
        for z in (self.zero_condition, self.zero_g, self.zero_512, self.zero_256):
            nn.init.zeros_(z.weight)
            nn.init.zeros_(z.bias)

        self.control_profile = nn.Sequential(
            nn.Linear(gene_dim, 1024), DyT(1024), nn.SiLU(), nn.Dropout(dropout), nn.Linear(1024, gene_dim)
        )
        self.control_encoder1 = nn.Sequential(
            nn.Linear(gene_dim + 128, 1024), DyT(1024), nn.SiLU(), nn.Dropout(dropout), nn.Linear(1024, 512)
        )
        self.control_encoder2 = nn.Sequential(
            nn.Linear(512 + 128, 512), DyT(512), nn.SiLU(), nn.Dropout(dropout), nn.Linear(512, 256)
        )
        self.com_embed = nn.Sequential(
            nn.Linear(drug_dim, 400), DyT(400), nn.ReLU(), nn.Dropout(dropout), nn.Linear(400, 400)
        )
        self.control_emb = nn.Sequential(
            nn.Linear(128 + 400, 400), DyT(400), nn.SiLU(), nn.Dropout(dropout), nn.Linear(400, 128)
        )
        self.cell_embed_128 = nn.Sequential(
            nn.Linear(cell_sem_dim, 400), DyT(400), nn.ReLU(), nn.Linear(400, 128)
        )
        # Official CrossAttentionGeneWise from improved_diffusion.fnn
        self.cross_attn = CrossAttentionGeneWise(dim_q=128, dim_kv=1, dim_hidden=128, n_heads=4, num_genes=gene_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        unpert_seq: torch.Tensor,
        com: torch.Tensor,
        cell: torch.Tensor,
    ) -> torch.Tensor:
        t_enc = self.time_embed(timestep_embedding(timesteps, 256))
        com_enc = self.com_embed(com)
        c_emb = self.control_emb(torch.cat([t_enc, com_enc], dim=-1))

        # Main branch
        p0 = self.profile(x_t)
        e1 = self.encoder1(torch.cat([p0, t_enc], dim=-1))
        e2 = self.encoder2(torch.cat([e1, t_enc], dim=-1))

        # Control branch conditioned on unperturbed profile + MiniLM cell vector + drug
        cell_q = self.cell_embed_128(cell)
        cell_mod = self.cross_attn(cell_q, unpert_seq)
        c_in = x_t + self.zero_condition(unpert_seq + cell_mod)
        cp0 = self.control_profile(c_in)
        ce1 = self.control_encoder1(torch.cat([cp0, c_emb], dim=-1))
        ce2 = self.control_encoder2(torch.cat([ce1, c_emb], dim=-1))

        d1 = self.decoder1(torch.cat([e2 + self.zero_256(ce2), c_emb], dim=-1))
        d2 = self.decoder2(torch.cat([d1 + e1 + self.zero_512(ce1), c_emb], dim=-1))
        out = self.linear_out(torch.cat([d2 + p0 + self.zero_g(cp0), c_emb], dim=-1))
        return out


def run_pertdiff_official(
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
    max_epochs: int = 85,
    n_samples: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    set_seed(seed)
    G = y_tr.shape[1]

    # Training-only global scale normalization for GaussianDiffusion numerical stability
    y_scale = float(max(np.std(y_tr), 1e-3))
    c_mean = ctrl_tr.mean(axis=0, keepdims=True)
    c_std = np.maximum(ctrl_tr.std(axis=0, keepdims=True), 1e-3)
    d_mean = drug_tr.mean(axis=0, keepdims=True)
    d_std = np.maximum(drug_tr.std(axis=0, keepdims=True), 1e-3)

    ctrl_tr_n = np.clip((ctrl_tr - c_mean) / c_std, -6.0, 6.0).astype(np.float32)
    ctrl_va_n = np.clip((ctrl_va - c_mean) / c_std, -6.0, 6.0).astype(np.float32)
    ctrl_te_n = np.clip((ctrl_te - c_mean) / c_std, -6.0, 6.0).astype(np.float32)
    drug_tr_n = np.clip((drug_tr - d_mean) / d_std, -6.0, 6.0).astype(np.float32)
    drug_va_n = np.clip((drug_va - d_mean) / d_std, -6.0, 6.0).astype(np.float32)
    drug_te_n = np.clip((drug_te - d_mean) / d_std, -6.0, 6.0).astype(np.float32)
    y_tr_n = (y_tr / y_scale).astype(np.float32)
    y_va_n = (y_va / y_scale).astype(np.float32)

    train_diff = create_gaussian_diffusion(
        steps=200,
        learn_sigma=False,
        sigma_small=False,
        noise_schedule="cosine",
        use_kl=False,
        predict_xstart=True,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        timestep_respacing="",
    )
    sample_diff = create_gaussian_diffusion(
        steps=200,
        learn_sigma=False,
        sigma_small=False,
        noise_schedule="cosine",
        use_kl=False,
        predict_xstart=True,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        timestep_respacing="ddim25",
    )

    model = OfficialPertDiffControlNet(G, drug_tr.shape[1], sem_tr.shape[1], dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(y_tr_n),
            torch.tensor(ctrl_tr_n),
            torch.tensor(drug_tr_n),
            torch.tensor(sem_tr, dtype=torch.float32),
        ),
        batch_size=32,
        shuffle=True,
    )
    va_y_t = torch.tensor(y_va_n, device=device)
    va_c_t = torch.tensor(ctrl_va_n, device=device)
    va_d_t = torch.tensor(drug_va_n, device=device)
    va_s_t = torch.tensor(sem_va, dtype=torch.float32, device=device)

    best_val = float("inf")
    best_state = None
    wait = 0
    val_ts = [20, 60, 120, 170]
    rng_val = torch.Generator(device=device).manual_seed(seed + 999)
    use_bf16 = device.type == "cuda"

    for epoch in range(max_epochs):
        model.train()
        for by, bc, bd, bs in loader:
            by, bc, bd, bs = by.to(device), bc.to(device), bd.to(device), bs.to(device)
            t = torch.randint(0, train_diff.num_timesteps, (by.size(0),), device=device)
            noise = torch.randn_like(by)
            x_t = train_diff.q_sample(by, t, noise=noise)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred_x0 = model(x_t, t, bc, bd, bs)
                loss = F.mse_loss(pred_x0, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (epoch + 1) % 3 == 0 or epoch == max_epochs - 1:
            model.eval()
            with torch.no_grad():
                vlosses = []
                for tv in val_ts:
                    bs_va = 32
                    se_sum = 0.0
                    for s0 in range(0, va_y_t.size(0), bs_va):
                        s1 = min(s0 + bs_va, va_y_t.size(0))
                        t_v = torch.full((s1 - s0,), tv, dtype=torch.long, device=device)
                        nz = torch.randn(va_y_t[s0:s1].shape, generator=rng_val, device=device)
                        xt_v = train_diff.q_sample(va_y_t[s0:s1], t_v, noise=nz)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pv = model(xt_v, t_v, va_c_t[s0:s1], va_d_t[s0:s1], va_s_t[s0:s1])
                        se_sum += float(F.mse_loss(pv.float(), va_y_t[s0:s1], reduction="sum").item())
                    vlosses.append(se_sum / va_y_t.numel())
                vloss = float(np.mean(vlosses))
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_state = copy.deepcopy(model.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= 6:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def sample_ddim_k(ctrl_n: np.ndarray, drug_n: np.ndarray, sem_a: np.ndarray, k_draws: int) -> tuple[np.ndarray, np.ndarray]:
        N = len(ctrl_n)
        draws = np.zeros((k_draws, N, G), dtype=np.float32)
        chunk = 32
        with torch.no_grad():
            for s0 in range(0, N, chunk):
                s1 = min(s0 + chunk, N)
                c_t = torch.tensor(ctrl_n[s0:s1], device=device)
                d_t = torch.tensor(drug_n[s0:s1], device=device)
                s_t = torch.tensor(sem_a[s0:s1], dtype=torch.float32, device=device)
                for k in range(k_draws):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        sample = sample_diff.ddim_sample_loop(
                            model,
                            (s1 - s0, G),
                            clip_denoised=False,
                            model_kwargs={"unpert_seq": c_t, "com": d_t, "cell": s_t},
                            eta=0.5,
                            device=device,
                        )
                    draws[k, s0:s1] = (sample.float().cpu().numpy() * y_scale).astype(np.float32)
        return draws.mean(axis=0), draws.std(axis=0, ddof=1)

    va_mu, va_raw_std = sample_ddim_k(ctrl_va_n, drug_va_n, sem_va, k_draws=8)
    te_mu, te_raw_std = sample_ddim_k(ctrl_te_n, drug_te_n, sem_te, k_draws=n_samples)
    te_cal_std, cal_info = calibrate_std_val_only(y_va, va_mu, va_raw_std, te_raw_std)
    cal_info["best_val_diff_mse"] = round(best_val, 6)
    return te_mu.astype(np.float32), te_cal_std, cal_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["chemcpa_official", "pertdiff_official"])
    parser.add_argument("--datasets", nargs="+", default=["op3", "sciplex3"])
    parser.add_argument("--splits", nargs="+", default=["drug_scaffold_split", "unseen_cell_context", "double_ood"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage 2 Wave 1 PyTorch Runner | device={device} | models={args.models} ===", flush=True)
    minilm_dir = BASE / "repos/pertdiff/sentence-transformers/all-MiniLM-L6-v2"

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

        # Pure chemical RDKit descriptors (zero expression leakage)
        smiles_list = meta["canonical_smiles"].astype(str).tolist()
        drug_chem = featurize_smiles(smiles_list)
        dose_raw = np.maximum(meta[dose_col].astype(float).to_numpy(), 1e-3).astype(np.float32)
        dose_feat = np.log10(dose_raw + 1.0).astype(np.float32)[:, None]
        drug_all = np.hstack([drug_chem, dose_feat]).astype(np.float32)

        # Unique drug lookup table for chemCPA ComPert (frozen chemical fingerprints)
        uniq_drugs = sorted(meta["sm_name"].astype(str).unique().tolist())
        drug2idx = {d: i for i, d in enumerate(uniq_drugs)}
        didx_all = np.array([drug2idx[str(d)] for d in meta["sm_name"]], dtype=np.int64)
        drug_emb_table = np.zeros((len(uniq_drugs), drug_chem.shape[1]), dtype=np.float32)
        for d, i in drug2idx.items():
            first_pos = int(np.where(meta["sm_name"].astype(str).to_numpy() == d)[0][0])
            drug_emb_table[i] = drug_chem[first_pos]

        cell_emb_map = encode_cell_descriptions(meta[cell_col].astype(str).tolist(), minilm_dir)
        cell_sem = np.vstack([cell_emb_map[str(c)] for c in meta[cell_col]]).astype(np.float32)

        for model_name in args.models:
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

                    if model_name == "chemcpa_official":
                        te_mu, te_std, cal_info = run_chemcpa_official(
                            ctrl_expr[tr_m], y_delta[tr_m], didx_all[tr_m], dose_raw[tr_m],
                            ctrl_expr[va_m], y_delta[va_m], didx_all[va_m], dose_raw[va_m],
                            ctrl_expr[te_m], didx_all[te_m], dose_raw[te_m],
                            drug_emb_table=drug_emb_table, seed=seed, device=device,
                        )
                    elif model_name == "pertdiff_official":
                        te_mu, te_std, cal_info = run_pertdiff_official(
                            ctrl_expr[tr_m], cell_sem[tr_m], drug_all[tr_m], y_delta[tr_m],
                            ctrl_expr[va_m], cell_sem[va_m], drug_all[va_m], y_delta[va_m],
                            ctrl_expr[te_m], cell_sem[te_m], drug_all[te_m],
                            seed=seed, device=device,
                        )
                    else:
                        raise ValueError(f"Unknown model: {model_name}")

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
    print("STAGE2_WAVE1_TORCH_DONE", flush=True)


if __name__ == "__main__":
    main()
