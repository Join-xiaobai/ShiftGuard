#!/usr/bin/env python3
"""Render Supplementary Figure S1 (600 DPI RGB PNG): Calibration Reliability Diagrams.

Nominal coverage (10%..95%) vs. empirical PICP across all 6 OOD splits on OP3 and SciPlex3
for ShiftGuard, no_shift_cal, Deep Ensemble, and Zo-1 (3-seed mean +/- 1 SD).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_JSON = ROOT / "audits" / "p1_experiments" / "p1_3_reliability_diagrams.json"
OUT_DIR = ROOT / "audits" / "p1_experiments"
OUT_PNG = OUT_DIR / "fig_s1_reliability_diagrams.png"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(DATA_JSON.read_text())
    nom = np.array(d["nominal_levels"], dtype=float)

    panels = [
        ("op3::drug_scaffold_split", "OP3: drug_scaffold"),
        ("op3::unseen_cell_context", "OP3: unseen_cell"),
        ("op3::double_ood", "OP3: double_ood"),
        ("sciplex3::drug_scaffold_split", "SciPlex3: drug_scaffold"),
        ("sciplex3::unseen_cell_context", "SciPlex3: unseen_cell"),
        ("sciplex3::double_ood", "SciPlex3: double_ood"),
    ]
    series = [
        ("routeA_final_full", "ShiftGuard (ours)", "#1F3A68", "-", "o", 2.0, 4.0),
        ("routeA_final_no_shift_cal", "w/o ShiftCal", "#D96B27", "--", "s", 1.5, 3.2),
        ("deep_ensemble", "Deep Ensemble", "#2D8B7B", "-.", "^", 1.5, 3.4),
        ("zo1_retrieval_relhead", "Zo-1", "#8C3B5B", ":", "D", 1.5, 3.0),
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.5), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot([0.08, 0.97], [0.08, 0.97], color="#888888", lw=0.9, ls="--", label="Ideal calibration", zorder=1)
        ax.axvline(0.90, color="#CCCCCC", lw=0.7, ls=":", zorder=1)
        sp_d = d["splits"][key]
        for mkey, lbl, col, ls, mk, lw, ms in series:
            mu = np.array(sp_d[mkey]["mean_cov"], dtype=float)
            sd = np.array(sp_d[mkey]["sd_cov"], dtype=float)
            ece = sp_d[mkey]["mean_abs_cal_err"]
            ax.plot(nom, mu, color=col, ls=ls, marker=mk, lw=lw, ms=ms, label=f"{lbl}", zorder=3)
            ax.fill_between(nom, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col, alpha=0.12, zorder=2)

        sg_p90 = sp_d["routeA_final_full"]["mean_cov"][-2]
        zo_p90 = sp_d["zo1_retrieval_relhead"]["mean_cov"][-2]
        sg_ece = sp_d["routeA_final_full"]["mean_abs_cal_err"]
        ax.text(
            0.05, 0.93,
            f"SG PICP90={sg_p90:.3f} (MCE={sg_ece:.3f})\nZo-1 PICP90={zo_p90:.3f}",
            transform=ax.transAxes,
            fontsize=6.8,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.9),
        )
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=4)
        ax.set_xlim(0.06, 0.98)
        ax.set_ylim(0.06, 1.00)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)

    for ax in axes[1, :]:
        ax.set_xlabel("Nominal Coverage Level", fontsize=8.8, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical Coverage (PICP)", fontsize=8.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, fontsize=8.0, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(OUT_PNG, dpi=600)
    plt.close(fig)
    print(f"RENDERED_FIG_S1_OK: {OUT_PNG}")


if __name__ == "__main__":
    main()
