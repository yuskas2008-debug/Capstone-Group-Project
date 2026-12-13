"""Abrams' Law curve fitting and RK45 hydration kinetics ODE models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares


def abrams_law(ratio: np.ndarray, a: float, b: float) -> np.ndarray:
    """Classical Abrams relation: f_c = A / B^ratio."""
    return a / (b ** ratio)


def fit_abrams(ratio: np.ndarray, fc: np.ndarray) -> dict:
    """Fit two-parameter Abrams' law via bounded nonlinear least squares."""
    params, cov = curve_fit(
        abrams_law,
        ratio,
        fc,
        p0=[100.0, 5.0],
        bounds=([1.0, 1.01], [500.0, 100.0]),
        maxfev=10000,
    )
    param_err = np.sqrt(np.diag(cov))
    fitted = abrams_law(ratio, *params)
    err = fc - fitted
    resid_sq = float(np.sum(err ** 2))
    total_sq = float(np.sum((fc - np.mean(fc)) ** 2))
    r2_val = 1.0 - resid_sq / total_sq
    rmse_val = float(np.sqrt(np.mean(err ** 2)))
    return {
        "A": round(float(params[0]), 4),
        "A_err": round(float(param_err[0]), 4),
        "B": round(float(params[1]), 4),
        "B_err": round(float(param_err[1]), 4),
        "r2": round(float(r2_val), 4),
        "rmse_mpa": round(float(rmse_val), 4),
    }


def solve_hydration_ode(days: np.ndarray, k: float, n: float) -> np.ndarray:
    """Integrate d(alpha)/dt = k * (1 - alpha)^n from alpha(0) = 0 with RK45."""
    t_points = np.asarray(days, dtype=float)
    t_end = float(np.max(t_points))

    def rate_fn(_t: float, state: np.ndarray) -> np.ndarray:
        unreacted = np.maximum(1.0 - state[0], 0.0)
        return np.array([k * (unreacted ** n)])

    ivp = solve_ivp(
        rate_fn,
        t_span=(0.0, t_end),
        y0=[0.0],
        t_eval=t_points,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )
    if not ivp.success:
        raise RuntimeError(f"ODE integration failed: {ivp.message}")
    return ivp.y[0]


def fit_mix_hydration_ode(
    ages: np.ndarray, strengths: np.ndarray, fixed_n: float | None = None
) -> dict:
    """Fit hydration ODE parameters (f_inf, k, and optional n) to one mix curve."""
    idx = np.argsort(ages)
    days = ages[idx].astype(float)
    fc_vals = strengths[idx].astype(float)
    f0 = float(np.max(fc_vals) * 1.15)

    if fixed_n is not None:
        def loss_vec(theta: np.ndarray) -> np.ndarray:
            f_max, rate = theta
            return f_max * solve_hydration_ode(days, k=rate, n=fixed_n) - fc_vals

        opt = least_squares(
            loss_vec,
            x0=[f0, 0.12],
            bounds=([np.max(fc_vals) * 0.5, 1e-4], [200.0, 10.0]),
        )
        f_inf, k_hat = float(opt.x[0]), float(opt.x[1])
        order_hat = float(fixed_n)
    else:
        def loss_vec(theta: np.ndarray) -> np.ndarray:
            f_max, rate, order = theta
            return f_max * solve_hydration_ode(days, k=rate, n=order) - fc_vals

        opt = least_squares(
            loss_vec,
            x0=[f0, 0.15, 2.0],
            bounds=([np.max(fc_vals) * 0.5, 1e-4, 0.5], [200.0, 10.0, 5.0]),
        )
        f_inf, k_hat, order_hat = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])

    pred = f_inf * solve_hydration_ode(days, k=k_hat, n=order_hat)
    rss = float(np.sum((fc_vals - pred) ** 2))
    m_pts = len(fc_vals)
    p_count = 2 if fixed_n is not None else 3
    rmse_val = float(np.sqrt(rss / m_pts))
    bic_val = float(m_pts * np.log(max(rss / m_pts, 1e-12)) + p_count * np.log(m_pts))
    tss = float(np.sum((fc_vals - np.mean(fc_vals)) ** 2))
    r2_val = 1.0 - rss / tss if tss > 0 else 0.0
    return {
        "f_inf": round(f_inf, 3),
        "k": round(k_hat, 5),
        "n": round(order_hat, 3),
        "rmse_mpa": round(rmse_val, 3),
        "bic": round(bic_val, 3),
        "r2": round(r2_val, 4),
        "hit_n_upper_bound": bool(fixed_n is None and order_hat >= 4.99),
        "hit_finf_upper_bound": bool(f_inf >= 199.9),
    }


def run_physics_analysis(data: pd.DataFrame, abrams_fig: Path, ode_fig: Path) -> dict:
    """Run 28-day Abrams fits and longitudinal ODE fits, saving Figures 2 and 3."""
    day28 = data[data["age"] == 28].copy()
    wc_fit = fit_abrams(day28["w_c_ratio"].to_numpy(), day28["strength"].to_numpy())
    wb_fit = fit_abrams(day28["w_b_ratio"].to_numpy(), day28["strength"].to_numpy())

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)

    panel_specs = [
        (axs[0], "w_c_ratio", wc_fit, "Water-to-Cement Ratio ($w/c$)", "(a) Classical Abrams' Law ($w/c$)"),
        (axs[1], "w_b_ratio", wb_fit, "Water-to-Binder Ratio ($w/b$)", "(b) Generalized Abrams' Law ($w/b$)"),
    ]
    for ax, col_name, fit_res, x_lbl, panel_title in panel_specs:
        x_vals = day28[col_name].to_numpy()
        y_vals = day28["strength"].to_numpy()
        scm_vals = day28["scm_fraction"].to_numpy()
        pts = ax.scatter(x_vals, y_vals, c=scm_vals, cmap="viridis", s=18, alpha=0.75, edgecolors="none")
        grid = np.linspace(x_vals.min(), x_vals.max(), 200)
        ax.plot(
            grid,
            abrams_law(grid, fit_res["A"], fit_res["B"]),
            color="#d62728",
            lw=2.0,
            label=(
                f"$f_c = {fit_res['A']:.1f} / {fit_res['B']:.2f}^{{x}}$\n"
                f"$R^2={fit_res['r2']:.3f}$, RMSE={fit_res['rmse_mpa']:.2f} MPa"
            ),
        )
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("28-Day Strength (MPa)")
        ax.set_title(panel_title)
        ax.legend(frameon=True, fontsize=8)
        ax.grid(alpha=0.25)

    cb = fig.colorbar(pts, ax=axs, shrink=0.88, pad=0.02)
    cb.set_label("SCM Binder Fraction (Slag + Fly Ash)")
    abrams_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(abrams_fig, dpi=300)
    plt.close(fig)

    # Fit hydration ODEs on mixes measured at >= 5 curing ages
    age_counts = data.groupby("mix_id")["age"].nunique()
    long_ids = age_counts[age_counts >= 5].index.tolist()

    mix_fits = []
    for mix_num in long_ids:
        chunk = data[data["mix_id"] == mix_num]
        t_arr = chunk["age"].to_numpy()
        s_arr = chunk["strength"].to_numpy()
        res_n1 = fit_mix_hydration_ode(t_arr, s_arr, fixed_n=1.0)
        res_n2 = fit_mix_hydration_ode(t_arr, s_arr, fixed_n=2.0)
        res_free = fit_mix_hydration_ode(t_arr, s_arr, fixed_n=None)
        mix_fits.append(
            {
                "mix_id": int(mix_num),
                "n_ages": int(len(chunk)),
                "has_scm": bool(chunk["has_scm"].iloc[0]),
                "scm_fraction": float(chunk["scm_fraction"].iloc[0]),
                "w_b_ratio": float(chunk["w_b_ratio"].iloc[0]),
                "rmse_n1": res_n1["rmse_mpa"],
                "rmse_n2": res_n2["rmse_mpa"],
                "rmse_free": res_free["rmse_mpa"],
                "bic_n1": res_n1["bic"],
                "bic_n2": res_n2["bic"],
                "bic_free": res_free["bic"],
                "k_n2": res_n2["k"],
                "f_inf_n2": res_n2["f_inf"],
                "n_free": res_free["n"],
                "hit_n_upper": res_free["hit_n_upper_bound"],
                "hit_finf_upper": res_free["hit_finf_upper_bound"],
            }
        )

    fits_tbl = pd.DataFrame(mix_fits)
    opc_rates = fits_tbl.loc[~fits_tbl["has_scm"], "k_n2"].to_numpy()
    scm_rates = fits_tbl.loc[fits_tbl["has_scm"], "k_n2"].to_numpy()
    rate_u, rate_p = stats.mannwhitneyu(opc_rates, scm_rates, alternative="two-sided")

    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.8), constrained_layout=True)

    opc_id = int(
        fits_tbl[~fits_tbl["has_scm"]].sort_values(["n_ages", "mix_id"], ascending=[False, True])["mix_id"].iloc[0]
    )
    scm_id = int(
        fits_tbl[fits_tbl["has_scm"]].sort_values(["n_ages", "mix_id"], ascending=[False, True])["mix_id"].iloc[0]
    )

    t_grid = np.geomspace(0.5, 365.0, 300)
    examples = [
        (opc_id, "Pure Portland mix", "#1f77b4", "o"),
        (scm_id, "Slag/Fly-Ash blended mix", "#ff7f0e", "s"),
    ]
    for mix_num, desc, col_hex, sym in examples:
        chunk = data[data["mix_id"] == mix_num].sort_values("age")
        t_arr = chunk["age"].to_numpy()
        s_arr = chunk["strength"].to_numpy()
        f_ord1 = fit_mix_hydration_ode(t_arr, s_arr, fixed_n=1.0)
        f_ord2 = fit_mix_hydration_ode(t_arr, s_arr, fixed_n=2.0)

        axs[0].scatter(t_arr, s_arr, color=col_hex, marker=sym, s=36, zorder=4, label=f"{desc} (data)")
        curve1 = f_ord1["f_inf"] * solve_hydration_ode(t_grid, f_ord1["k"], 1.0)
        curve2 = f_ord2["f_inf"] * solve_hydration_ode(t_grid, f_ord2["k"], 2.0)
        axs[0].plot(t_grid, curve1, color=col_hex, ls="--", lw=1.2, alpha=0.75)
        axs[0].plot(t_grid, curve2, color=col_hex, ls="-", lw=2.0, label=f"{desc} ODE ($n=2, k={f_ord2['k']:.3f}$)")

    axs[0].set_xscale("log")
    axs[0].set_xlabel("Curing Age $t$ (days, log scale)")
    axs[0].set_ylabel("Compressive Strength $f_c(t)$ (MPa)")
    axs[0].set_title("(a) Hydration ODE Fits (dashed: $n=1$, solid: $n=2$)")
    axs[0].legend(fontsize=7.5, loc="lower right")
    axs[0].grid(True, which="both", alpha=0.25)

    box = axs[1].boxplot(
        [fits_tbl["rmse_n1"], fits_tbl["rmse_n2"], fits_tbl["rmse_free"]],
        labels=["1st-order\n($n=1$)", "2nd-order\n($n=2$)", "General\n(free $n$)"],
        patch_artist=True,
        widths=0.5,
    )
    for patch, fill_hex in zip(box["boxes"], ["#aec7e8", "#98df8a", "#ffbb78"]):
        patch.set_facecolor(fill_hex)
    axs[1].set_ylabel("Per-Mix Fit RMSE (MPa)")
    axs[1].set_title(f"(b) ODE Fit Error Across $N={len(fits_tbl)}$ Longitudinal Mixes")
    axs[1].grid(axis="y", alpha=0.25)

    ode_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ode_fig, dpi=300)
    plt.close(fig)

    return {
        "abrams_28d_wc": wc_fit,
        "abrams_28d_wb": wb_fit,
        "hydration_ode_summary": {
            "n_longitudinal_mixes": int(len(fits_tbl)),
            "median_rmse_n1_mpa": round(float(fits_tbl["rmse_n1"].median()), 3),
            "median_rmse_n2_mpa": round(float(fits_tbl["rmse_n2"].median()), 3),
            "median_rmse_free_mpa": round(float(fits_tbl["rmse_free"].median()), 3),
            "median_bic_n1": round(float(fits_tbl["bic_n1"].median()), 3),
            "median_bic_n2": round(float(fits_tbl["bic_n2"].median()), 3),
            "median_bic_free": round(float(fits_tbl["bic_free"].median()), 3),
            "median_n_free": round(float(fits_tbl["n_free"].median()), 3),
            "n_free_hit_upper_bound": int(fits_tbl["hit_n_upper"].sum()),
            "pct_free_hit_upper_bound": round(float(fits_tbl["hit_n_upper"].mean() * 100.0), 1),
            "n_free_hit_finf_bound": int(fits_tbl["hit_finf_upper"].sum()),
            "n_portland_mixes": int(len(opc_rates)),
            "median_k_portland": round(float(np.median(opc_rates)), 4),
            "n_scm_mixes": int(len(scm_rates)),
            "median_k_scm": round(float(np.median(scm_rates)), 4),
            "k_mann_whitney_U": float(rate_u),
            "k_mann_whitney_p": float(rate_p),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Abrams' Law and hydration ODEs.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-abrams-fig", type=Path, required=True)
    ap.add_argument("--out-ode-fig", type=Path, required=True)
    opts = ap.parse_args()

    data = pd.read_csv(opts.input)
    phys_out = run_physics_analysis(data, opts.out_abrams_fig, opts.out_ode_fig)
    opts.out_json.parent.mkdir(parents=True, exist_ok=True)
    opts.out_json.write_text(json.dumps(phys_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
