# Physical Laws, Hydration Kinetics, and Leakage-Aware Machine Learning for Concrete Compressive Strength

**Team:** bradyaqalar simpatyaqalar — Computer Science for Physics and Chemistry (UFAZ), Capstone Group Project (Written Evaluation 2 / MECC)  
**Repository:** https://github.com/yuskas2008-debug/Capstone-Group-Project

## Overview

This repository provides a fully reproducible computational physics, chemistry, and machine learning study of concrete compressive strength ($f_c$, MPa) using the UCI Concrete Compressive Strength dataset. Rather than treating concrete strength purely as a black-box regression problem, we combine four computational science methods covered in the course:

1. **Statistical Diagnostics & Hypothesis Testing (`src/analysis_stats.py`):** Shapiro–Wilk normality testing, Q–Q diagnostics, two-sample Mann–Whitney $U$ and Welch's $t$-tests for superplasticizer and supplementary cementitious material (SCM) effects at 28 days, and Spearman rank correlations.
2. **Nonlinear Curve Fitting (`src/analysis_physics.py`):** Comparing classical Abrams' Law ($f_c = A / B^{w/c}$) against a generalized water-to-binder formulation ($f_c = A / B^{w/b}$) that accounts for slag and fly ash.
3. **Numerical ODE Solving for Hydration Kinetics (`src/analysis_physics.py`):** Numerically integrating the reaction-order hydration ODE $\frac{d\alpha}{dt} = k(1 - \alpha)^n$ ($\alpha(0)=0$) via `scipy.integrate.solve_ivp` (RK45) and fitting it across all $N = 93$ longitudinal concrete mixes ($\ge 5$ curing ages) for 1st-order ($n=1$), 2nd-order Carino–Knudsen ($n=2$), and free-$n$ kinetics, with BIC and parameter-identifiability diagnostics.
4. **Leakage-Aware Machine Learning (`src/analysis_ml.py`):** Benchmarking an interpretable 4-parameter physical baseline (`Physics (Abrams+Age)`) against Ridge Regression, Random Forest, and Gradient Boosting under both mix-grouped 5-fold cross-validation (`GroupKFold` on integer-rounded mix groups) and standard random `KFold` to quantify data-leakage bias.

## Dataset

- **Name:** Concrete Compressive Strength (I-Cheng Yeh, 1998)
- **Download link (Kaggle mirror):** https://www.kaggle.com/datasets/nickwilliams/concrete-compressive-strength-uci
- **Original source (UCI):** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Local file:** `data/Concrete_Data.csv` (1,030 raw rows, 9 columns, 0 missing values)
- **Cleaning summary (`src/data_prep.py`):** Removing 25 exact duplicate rows and averaging 9 replicate feature groups yields **992 unique (mix, age) experimental points** across **427 unique mixes** (**355 integer-rounded mix groups** after accounting for 72 near-duplicate 0.1-precision vs. integer-rounded pairs).

## Repository Structure

```text
.
├── README.md                 # Project documentation, setup, reproduction, and contributions
├── LICENSE                   # MIT License
├── environment.yml           # Pinned Conda/pip environment specification
├── Snakefile                 # End-to-end Snakemake automation pipeline
├── .gitignore                # Git ignore rules
├── data/
│   └── Concrete_Data.csv     # Raw UCI Concrete Compressive Strength dataset
├── src/
│   ├── __init__.py
│   ├── data_prep.py          # Data cleaning, replicate stats, physical feature engineering
│   ├── analysis_stats.py     # Normality, hypothesis tests, Spearman correlations, Fig. 1
│   ├── analysis_physics.py   # Abrams' Law curve_fit, RK45 hydration ODE fits, Figs. 2 & 3
│   └── analysis_ml.py        # Physics vs. ML GroupKFold & KFold comparison, Fig. 4
├── tests/
│   └── test_pipeline.py      # 7 pytest unit and numerical verification tests
├── results/                  # Generated tables, JSON metrics, and PDF figures (reproduced by Snakemake)
└── paper/
    └── main.tex              # Short scientific paper (LaTeX source using official UFAZ template)
```

## Setup & Reproduction

### 1. Clone the repository
```bash
git clone https://github.com/yuskas2008-debug/Capstone-Group-Project.git
cd Capstone-Group-Project
```

### 2. Create and activate the pinned Conda environment
```bash
conda env create -f environment.yml
conda activate cspc-concrete
```

### 3. Reproduce all results and figures with a single command
```bash
snakemake --cores 1
```
*(To force a clean rebuild from scratch, run `snakemake --cores 1 --forceall`.)*

### 4. Run the `pytest` verification suite
```bash
pytest -v
```
The test suite (`tests/test_pipeline.py`) runs 7 tests verifying data-cleaning invariants and physical bounds, synthetic parameter recovery for Abrams' Law and the $n=2$ hydration ODE, numerical RK45 accuracy against exact analytical solutions for $n=1$ and $n=2$, statistical test bounds, and cross-validated ML/physics pipeline outputs.

## Generated Outputs (`results/`)

| Output File | Rule | Description |
| :--- | :--- | :--- |
| `results/cleaned_concrete.csv` | `prepare_data` | 992 deduplicated/aggregated points with physical ratios and mix IDs |
| `results/summary_stats.csv` | `prepare_data` | Descriptive statistics table (Table 1 in the paper) |
| `results/data_metadata.json` | `prepare_data` | Cleaning, replicate noise, and longitudinal mix counts |
| `results/stats_results.json` | `run_stats` | Shapiro–Wilk, Mann–Whitney $U$, Welch's $t$, and Spearman results |
| `results/fig1_eda_stats.pdf` | `run_stats` | 3-panel EDA & hypothesis-test figure (Figure 1) |
| `results/physics_results.json` | `run_physics` | Abrams' Law ($w/c$ vs. $w/b$) and hydration ODE metrics (Table 2) |
| `results/fig2_abrams_law.pdf` | `run_physics` | Classical vs. generalized Abrams' Law scatter & fits (Figure 2) |
| `results/fig3_hydration_ode.pdf` | `run_physics` | Representative ODE trajectories & per-mix RMSE boxplots (Figure 3) |
| `results/model_comparison.csv` | `run_ml` | 5-fold GroupKFold vs. Random KFold model comparison (Table 3) |
| `results/fig4_model_comparison.pdf` | `run_ml` | Model RMSE comparison & predicted-vs-observed scatter (Figure 4) |

## Headline Findings

- **Binder chemistry matters:** Generalizing Abrams' Law from water-to-cement ($w/c$) to water-to-binder ($w/b$) increases 28-day $R^2$ from **0.471** to **0.632** and lowers RMSE from **10.43** to **8.71 MPa** (Spearman $\rho$ improves from $-0.685$ to $-0.792$).
- **Second-order hydration kinetics ($n=2$):** Across 93 longitudinal mixes, 2nd-order Carino–Knudsen kinetics cuts median per-mix RMSE from **3.28 MPa** ($n=1$) to **2.07 MPa** ($n=2$), whereas freeing $n$ hits the upper bound ($n=5.0$) in **50.5%** (47/93) of mixes due to parameter non-identifiability on sparse curing curves.
- **Physics baseline vs. ML & data leakage:** Our 4-parameter physical baseline (`RMSE = 8.71 MPa`, $R^2 = 0.713$) beats 8-feature Ridge Regression (`10.32 MPa`, $R^2 = 0.597$) with zero CV leakage. Gradient Boosting achieves `6.01 MPa` ($R^2 = 0.863$) under leakage-free mix-grouped CV, whereas naive random `KFold` artificially deflates its error by **26.6%** to `4.41 MPa` ($R^2 = 0.926$).

## Team Contributions

**Team:** Bradyaqalar Simpatyaqalar

| Member | Email | Specialty | Contributions |
| :--- | :--- | :--- | :--- |
| Yusif Mammadli | y.mammadli@ufaz.az | Computer Science | Pipeline architecture, `Snakefile` automation, `.gitignore`, `src/analysis_ml.py` (`PhysicsAbramsAgeRegressor` vs. Ridge/RF/GB, `GroupKFold` vs. `KFold` leakage audit, Table 3, Fig. 4), `tests/test_pipeline.py` (7 `pytest` tests), Methods §4.4, Results §5.4, Reproducibility §8, final paper assembly |
| Vusal Ibrahimov | v.ibrahimov@ufaz.az | Computer Science | `src/data_prep.py` (deduplication, 9 replicate groups, `mix_group_rounded`, Table 1), `src/analysis_stats.py` (Shapiro–Wilk, Mann–Whitney $U$, Welch's $t$, Spearman $\rho$, Fig. 1), `environment.yml`, Methods §4.1, Results §5.1 |
| Eldar Taghiyev | e.taghiyev1@ufaz.az | Chemical Engineering | `src/analysis_physics.py` (28d Abrams' Law `curve_fit`, RK45 `solve_ivp` ODEs for $n=1,2,\text{free}$ across 93 mixes, BIC/bound-hit diagnostics, Figs. 2–3, Table 2), Methods §4.2–4.3, Results §5.2–5.3, chemical interpretation, LaTeX formatting & proofreading |
| Anvar Mikayilov | a.mikayilov1@ufaz.az | Chemical Engineering | Literature review & Section 2 (Related Work: Abrams, Knudsen, Yeh), Section 3 (Data & preprocessing write-up), cement & SCM pozzolanic chemistry review |
| Aghahuseyn Huseynov | a.huseynov@ufaz.az | Petroleum Engineering | Section 1 (Introduction) & Section 7 (Conclusion) drafting, `README.md` & `LICENSE`, JSON/CSV-to-paper metric cross-checking |
| Riad Sharifov | r.sharifov@ufaz.az | Petroleum Engineering | Exploratory data review, figure layout & visual verification (Figures 1–4), Section 5 (Results) & Section 6 (Discussion) drafting, porosity–strength review |

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
