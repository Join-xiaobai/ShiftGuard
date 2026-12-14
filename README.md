# ShiftGuard

**ShiftGuard: risk-controlled single-cell drug perturbation prediction under joint distribution shifts**

## Overview

**ShiftGuard** is a pure zero-shot inductive framework for risk-controlled single-cell drug perturbation prediction under simultaneous chemical-scaffold and cellular-context shifts (`double_ood`). During training, feature fitting, cross-fitting, fallback selection, and uncertainty calibration, ShiftGuard strictly accesses only source-domain training/validation splits (zero exposure to target/test controls, test compounds, or external disease cohorts). At inference time, each test query is evaluated independently from its own single-condition unperturbed baseline expression profile, Cell Ontology semantic embedding, and chemical-dose descriptors.

Core components:
1. **Shift-Gated, Expression-Support-Modulated Factorized Ensemble + Validation-Only Conservative Fallback** (`src/shiftguard/run_route_a_final.py`)
2. **Train-Only 5-Fold Drug-Grouped + LOCO Cross-Fit Joint OOD Reliability Head**
3. **Convex Monotone Bounded Proper-Scoring Calibrator** (exact `float64` L-BFGS-B)
4. **Zero-Leakage Low-Rank Validation Residual Covariance Propagator** ($\hat{\mathbf{R}}_\rho$, $K=64$, $O(GK)$ complexity, exact single-gene variance invariance)

## Repository Structure

```text
ShiftGuard/
├── configs/                  # Public GEO dataset registry & frozen OOD benchmark protocol
├── src/
│   ├── shiftguard/           # Preprocessing, frozen splits, ShiftGuard, core baselines & statistical audits
│   ├── stage2_sota/          # Matched-protocol adapters for 6 official SOTA repos (STATE, chemCPA, PertDiff, CMonge, CellFlow, MAP)
│   ├── ln_case_study/        # Non-circular Lupus Nephritis proxy-Oracle, low-rank covariance & SLE disease-shift scripts
│   └── figures/              # Publication 600 DPI figure generation scripts
├── audits/                   # Verified lightweight JSON/CSV statistical, covariance & efficiency audit summaries
├── requirements.txt
└── LICENSE
```

## Public Datasets (NCBI GEO)

All datasets are publicly available from NCBI GEO (not bundled here due to size). Set `SHIFTGUARD_DATA_ROOT` to your local data directory before running scripts:
- **OP3 (Primary Human PBMC)**: `GSE279945`
- **SciPlex3 (External Cancer Cell Lines, 24h)**: `GSE139944`
- **Lupus Nephritis Clinical Serial Kidney Biopsies**: `GSE200306`
- **Lupus Nephritis Spatial Transcriptomics (Xenium, 3.22M cells / 153 biopsies)**: `GSE294965`

## Quick Start

```bash
pip install -r requirements.txt
export SHIFTGUARD_DATA_ROOT=/path/to/shiftguard_data

# 1. Prepare OP3 / SciPlex3 pseudobulk matrices & frozen 3-seed OOD splits
python src/shiftguard/prepare_op3.py
python src/shiftguard/prepare_sciplex3.py

# 2. Train & evaluate ShiftGuard (all 3 OOD splits x 3 frozen seeds + 3 ablations)
python src/shiftguard/run_route_a_final.py --dataset op3
python src/shiftguard/run_route_a_final.py --dataset sciplex3

# 3. Run unified 5-metric B=25,000 deduplicated & compound-clustered statistical audit
python src/shiftguard/run_unified_p0_audit.py --n-boot 25000

# 4. Run non-circular LN proxy-Oracle, low-rank covariance, SLE shift stress-test & negative-control specificity study
python src/ln_case_study/run_ln_case_study.py
python src/ln_case_study/run_ln_cov_calibration.py
python src/ln_case_study/run_ln_disease_shift_stress.py
python src/ln_case_study/run_ln_negative_control.py

# 5. Run rank-K sensitivity (K=16,32,64,128,full), Ledoit-Wolf/OAS comparison,
#    calibration reliability diagrams, and 63-patient GSE294965 sensitivity audit
python src/shiftguard/run_p1_experiments.py

# 6. Run Route A hardening audits (deduplicated compound-clustered B=25,000 Table S7,
#    25-patient stratified bootstrap ranking stability, exact finite-sample pilot
#    conformal recalibration, and 63-patient Welch + Mann-Whitney U DE audit)
python src/shiftguard/run_route_a_upgrade.py
```

## Official SOTA Verification

All six verbatim official SOTA architectures (`STATE`, `chemCPA`, `PertDiff`, `CMonge`, `CellFlow`, `MAP`) are evaluated from scratch on identical frozen splits and gene universes via adapters in `src/stage2_sota/`. Exact verified Git commits, hyperparameters, compute budgets, and the complete 300-row core, 180-row official-SOTA, Route A hardening, and LN negative-control audit summaries are archived in `audits/` (`table_s_index_core300.csv`, `table_s_index_sota180.csv`, `unified_p0_audit.json`, `p1_12_covariance_sensitivity.json`, `a1_s7_dedup_bootstrap_25k.json`, `a2_patient_bootstrap_ranking.json`, `a3_pilot_conformal_recalibration.json`, `a4_patient_level_de_full.json`, `a5_ln_negative_control.json`).

## License

Released under the MIT License (see `LICENSE`).
