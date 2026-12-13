"""Verification tests for the concrete data, ODE, statistics, and ML pipeline."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest

from src.analysis_ml import evaluate_models
from src.analysis_physics import (
    abrams_law,
    fit_abrams,
    fit_mix_hydration_ode,
    solve_hydration_ode,
)
from src.analysis_stats import run_statistical_tests
from src.data_prep import load_and_clean_data

RAW_CSV = ROOT_DIR / "data" / "Concrete_Data.csv"


def test_data_cleaning_and_invariants():
    assert RAW_CSV.exists(), "Raw dataset data/Concrete_Data.csv must be present."
    cleaned, meta = load_and_clean_data(RAW_CSV)

    assert meta["n_raw_rows"] == 1030
    assert meta["n_missing_values"] == 0
    assert meta["n_exact_duplicates_removed"] == 25
    assert meta["median_replicate_std_mpa"] < meta["mean_replicate_std_mpa"]
    assert meta["n_unique_rounded_mixes"] < meta["n_unique_mixes"]
    assert len(cleaned) == 992
    assert cleaned.isna().sum().sum() == 0

    assert (cleaned["cement"] > 0).all()
    assert (cleaned["water"] > 0).all()
    assert (cleaned["strength"] > 0).all()
    assert (cleaned["w_b_ratio"] <= cleaned["w_c_ratio"] + 1e-12).all()
    assert ((cleaned["scm_fraction"] >= 0.0) & (cleaned["scm_fraction"] < 1.0)).all()


def test_abrams_law_synthetic_recovery():
    ratios = np.linspace(0.3, 0.8, 40)
    fc_true = abrams_law(ratios, a=110.0, b=6.0)
    res = fit_abrams(ratios, fc_true)
    assert res["A"] == pytest.approx(110.0, rel=1e-3)
    assert res["B"] == pytest.approx(6.0, rel=1e-3)
    assert res["r2"] == pytest.approx(1.0, abs=1e-6)


def test_hydration_ode_matches_analytical_n1():
    days = np.array([1.0, 3.0, 7.0, 28.0, 90.0, 365.0])
    rate = 0.08
    rk45_vals = solve_hydration_ode(days, k=rate, n=1.0)
    exact_vals = 1.0 - np.exp(-rate * days)
    assert np.allclose(rk45_vals, exact_vals, atol=1e-5)


def test_hydration_ode_matches_analytical_n2():
    days = np.array([1.0, 3.0, 7.0, 28.0, 90.0, 365.0])
    rate = 0.15
    rk45_vals = solve_hydration_ode(days, k=rate, n=2.0)
    exact_vals = (rate * days) / (1.0 + rate * days)
    assert np.allclose(rk45_vals, exact_vals, atol=1e-5)
    assert np.all(np.diff(rk45_vals) > 0)
    assert np.all((rk45_vals > 0.0) & (rk45_vals < 1.0))


def test_fit_mix_hydration_ode_synthetic_recovery():
    days = np.array([1.0, 3.0, 7.0, 28.0, 90.0, 365.0])
    fc_true = 60.0 * solve_hydration_ode(days, k=0.12, n=2.0)
    res = fit_mix_hydration_ode(days, fc_true, fixed_n=2.0)
    assert res["f_inf"] == pytest.approx(60.0, rel=1e-2)
    assert res["k"] == pytest.approx(0.12, rel=1e-2)
    assert res["rmse_mpa"] < 1e-2
    assert "bic" in res
    assert not res["hit_n_upper_bound"]


def test_statistical_tests_structure_and_bounds():
    cleaned, _ = load_and_clean_data(RAW_CSV)
    stats_out = run_statistical_tests(cleaned)
    assert stats_out["n_age_28"] == 416
    assert 0.0 <= stats_out["shapiro_wilk_28d"]["p_value"] <= 1.0
    assert 0.0 <= stats_out["superplasticizer_28d"]["mann_whitney_p"] <= 1.0
    for entry in stats_out["spearman_28d"].values():
        assert -1.0 <= entry["rho"] <= 1.0
        assert 0.0 <= entry["p_value"] <= 1.0


def test_physics_regressor_and_cv_outputs():
    cleaned, _ = load_and_clean_data(RAW_CSV)
    scores_tbl, cv_preds = evaluate_models(cleaned)
    assert set(scores_tbl["model"]) == {
        "Physics (Abrams+Age)",
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert (scores_tbl["group_cv_rmse_mpa"] > 0).all()
    assert (scores_tbl["group_cv_r2"] > 0.5).all()
    for yhat in cv_preds.values():
        assert len(yhat) == len(cleaned)
        assert np.all(np.isfinite(yhat))