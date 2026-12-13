"""28-day normality checks, two-sample tests, and Spearman correlations."""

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


def run_statistical_tests(data: pd.DataFrame) -> dict:
    day28 = data[data["age"] == 28].copy()
    fc28 = day28["strength"].to_numpy()

    sw_stat, sw_p = stats.shapiro(fc28)

    with_sp = day28.loc[day28["has_superplasticizer"], "strength"].to_numpy()
    no_sp = day28.loc[~day28["has_superplasticizer"], "strength"].to_numpy()
    sp_u, sp_u_p = stats.mannwhitneyu(with_sp, no_sp, alternative="two-sided")
    sp_t, sp_t_p = stats.ttest_ind(with_sp, no_sp, equal_var=False)

    with_scm = day28.loc[day28["has_scm"], "strength"].to_numpy()
    no_scm = day28.loc[~day28["has_scm"], "strength"].to_numpy()
    scm_u, scm_u_p = stats.mannwhitneyu(with_scm, no_scm, alternative="two-sided")
    scm_t, scm_t_p = stats.ttest_ind(with_scm, no_scm, equal_var=False)

    checked_cols = [
        "cement",
        "slag",
        "fly_ash",
        "water",
        "superplasticizer",
        "w_c_ratio",
        "w_b_ratio",
    ]
    rho_table = {}
    for col_name in checked_cols:
        rho_val, p_val = stats.spearmanr(day28[col_name], day28["strength"])
        rho_table[col_name] = {"rho": round(float(rho_val), 4), "p_value": float(p_val)}

    return {
        "n_age_28": int(len(day28)),
        "shapiro_wilk_28d": {
            "W": round(float(sw_stat), 4),
            "p_value": float(sw_p),
        },
        "superplasticizer_28d": {
            "n_with": int(len(with_sp)),
            "mean_with_mpa": round(float(with_sp.mean()), 3),
            "std_with_mpa": round(float(with_sp.std(ddof=1)), 3),
            "median_with_mpa": round(float(np.median(with_sp)), 3),
            "n_without": int(len(no_sp)),
            "mean_without_mpa": round(float(no_sp.mean()), 3),
            "std_without_mpa": round(float(no_sp.std(ddof=1)), 3),
            "median_without_mpa": round(float(np.median(no_sp)), 3),
            "mann_whitney_U": float(sp_u),
            "mann_whitney_p": float(sp_u_p),
            "welch_t": round(float(sp_t), 4),
            "welch_p": float(sp_t_p),
        },
        "scm_28d": {
            "n_with": int(len(with_scm)),
            "mean_with_mpa": round(float(with_scm.mean()), 3),
            "std_with_mpa": round(float(with_scm.std(ddof=1)), 3),
            "n_without": int(len(no_scm)),
            "mean_without_mpa": round(float(no_scm.mean()), 3),
            "std_without_mpa": round(float(no_scm.std(ddof=1)), 3),
            "mann_whitney_U": float(scm_u),
            "mann_whitney_p": float(scm_u_p),
            "welch_t": round(float(scm_t), 4),
            "welch_p": float(scm_t_p),
        },
        "spearman_28d": rho_table,
    }


def _fmt_pval(pval: float) -> str:
    if pval < 1e-3:
        coeff, power = f"{pval:.2e}".split("e")
        return rf"{coeff} \times 10^{{{int(power)}}}"
    return f"{pval:.3f}"


def plot_stats_figure(data: pd.DataFrame, stats_out: dict, fig_path: Path) -> None:
    day28 = data[data["age"] == 28].copy()

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)

    (theo_q, sample_q), (m_line, b_line, _) = stats.probplot(day28["strength"], dist="norm")
    axs[0].scatter(theo_q, sample_q, s=14, alpha=0.65, color="#1f77b4", edgecolors="none")
    axs[0].plot(theo_q, m_line * theo_q + b_line, color="#d62728", lw=1.5)
    sw_info = stats_out["shapiro_wilk_28d"]
    axs[0].set_title(
        f"(a) Q-Q Plot (28-day $f_c$)\n"
        f"Shapiro-Wilk $W={sw_info['W']:.3f},\\; p={_fmt_pval(sw_info['p_value'])}$"
    )
    axs[0].set_xlabel("Theoretical Normal Quantiles")
    axs[0].set_ylabel("Observed Strength (MPa)")
    axs[0].grid(alpha=0.25)

    no_sp = day28.loc[~day28["has_superplasticizer"], "strength"]
    with_sp = day28.loc[day28["has_superplasticizer"], "strength"]
    box = axs[1].boxplot(
        [no_sp, with_sp],
        labels=[f"No SP\n(n={len(no_sp)})", f"With SP\n(n={len(with_sp)})"],
        patch_artist=True,
        widths=0.5,
    )
    box["boxes"][0].set_facecolor("#aec7e8")
    box["boxes"][1].set_facecolor("#ffbb78")
    sp_pval = stats_out["superplasticizer_28d"]["mann_whitney_p"]
    axs[1].set_title(
        f"(b) Superplasticizer Effect (28d)\n"
        f"Mann-Whitney $p={_fmt_pval(sp_pval)}$"
    )
    axs[1].set_ylabel("Compressive Strength (MPa)")
    axs[1].grid(axis="y", alpha=0.25)

    rho_map = stats_out["spearman_28d"]
    tick_names = ["Cement", "Slag", "Fly Ash", "Water", "Superplast.", "$w/c$", "$w/b$"]
    col_keys = ["cement", "slag", "fly_ash", "water", "superplasticizer", "w_c_ratio", "w_b_ratio"]
    rho_vals = [rho_map[k]["rho"] for k in col_keys]
    bar_cols = ["#2ca02c" if val >= 0 else "#d62728" for val in rho_vals]
    idx = np.arange(len(tick_names))
    axs[2].barh(idx, rho_vals, color=bar_cols, alpha=0.85)
    axs[2].axvline(0, color="black", lw=0.8)
    axs[2].set_yticks(idx)
    axs[2].set_yticklabels(tick_names)
    axs[2].set_xlim(-0.85, 0.85)
    axs[2].set_xlabel("Spearman Rank Correlation $\\rho$")
    axs[2].set_title("(c) 28-Day Strength Correlations")
    axs[2].grid(axis="x", alpha=0.25)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 28-day statistical tests and plot Figure 1.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-fig", type=Path, required=True)
    opts = ap.parse_args()

    data = pd.read_csv(opts.input)
    stats_out = run_statistical_tests(data)
    opts.out_json.parent.mkdir(parents=True, exist_ok=True)
    opts.out_json.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    plot_stats_figure(data, stats_out, opts.out_fig)


if __name__ == "__main__":
    main()
