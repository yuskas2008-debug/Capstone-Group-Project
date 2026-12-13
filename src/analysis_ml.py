"""Cross-validated comparison of the physical baseline against ML regressors."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INPUT_COLS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]


class PhysicsAbramsAgeRegressor(BaseEstimator, RegressorMixin):
    """Four-parameter log-linear baseline: log(f_c) ~ w/b + log(age) + scm_fraction."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PhysicsAbramsAgeRegressor":
        design = self._make_design(X)
        self.reg_ = LinearRegression()
        self.reg_.fit(design, np.log(np.clip(y, 1e-3, None)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        design = self._make_design(X)
        return np.exp(self.reg_.predict(design))

    @staticmethod
    def _make_design(X: pd.DataFrame) -> np.ndarray:
        binder_mass = X["cement"].to_numpy() + X["slag"].to_numpy() + X["fly_ash"].to_numpy()
        wb_ratio = X["water"].to_numpy() / binder_mass
        scm_share = (X["slag"].to_numpy() + X["fly_ash"].to_numpy()) / binder_mass
        ln_t = np.log(X["age"].to_numpy())
        return np.column_stack([wb_ratio, ln_t, scm_share])


def evaluate_models(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run 5-fold GroupKFold (mix-grouped) and random KFold across all models."""
    X_mat = data[INPUT_COLS].copy()
    target = data["strength"].to_numpy()
    grp_col = "mix_group_rounded" if "mix_group_rounded" in data.columns else "mix_id"
    mix_groups = data[grp_col].to_numpy()

    candidates = {
        "Physics (Abrams+Age)": PhysicsAbramsAgeRegressor(),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    grouped_cv = GroupKFold(n_splits=5)
    random_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    score_rows = []
    cv_preds: dict[str, np.ndarray] = {}

    for label, base_model in candidates.items():
        grp_pred = np.zeros_like(target, dtype=float)
        for tr_idx, te_idx in grouped_cv.split(X_mat, target, mix_groups):
            clf = clone(base_model)
            clf.fit(X_mat.iloc[tr_idx], target[tr_idx])
            grp_pred[te_idx] = clf.predict(X_mat.iloc[te_idx])
        cv_preds[label] = grp_pred

        grp_rmse = float(np.sqrt(mean_squared_error(target, grp_pred)))
        grp_mae = float(mean_absolute_error(target, grp_pred))
        grp_r2 = float(r2_score(target, grp_pred))

        rnd_pred = np.zeros_like(target, dtype=float)
        for tr_idx, te_idx in random_cv.split(X_mat, target):
            clf = clone(base_model)
            clf.fit(X_mat.iloc[tr_idx], target[tr_idx])
            rnd_pred[te_idx] = clf.predict(X_mat.iloc[te_idx])
        rnd_rmse = float(np.sqrt(mean_squared_error(target, rnd_pred)))
        rnd_r2 = float(r2_score(target, rnd_pred))

        score_rows.append(
            {
                "model": label,
                "group_cv_rmse_mpa": round(grp_rmse, 3),
                "group_cv_mae_mpa": round(grp_mae, 3),
                "group_cv_r2": round(grp_r2, 4),
                "random_cv_rmse_mpa": round(rnd_rmse, 3),
                "random_cv_r2": round(rnd_r2, 4),
            }
        )

    return pd.DataFrame(score_rows), cv_preds


def plot_model_comparison(
    data: pd.DataFrame, scores_tbl: pd.DataFrame, cv_preds: dict[str, np.ndarray], fig_path: Path
) -> None:
    """Save Figure 4: GroupKFold vs random KFold RMSE bars and parity scatter."""
    target = data["strength"].to_numpy()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10})
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.9), constrained_layout=True)

    pos = np.arange(len(scores_tbl))
    bar_w = 0.36
    axs[0].bar(pos - bar_w / 2, scores_tbl["group_cv_rmse_mpa"], bar_w, label="GroupKFold (by mix)", color="#1f77b4")
    axs[0].bar(pos + bar_w / 2, scores_tbl["random_cv_rmse_mpa"], bar_w, label="Random KFold", color="#ff7f0e")
    axs[0].set_xticks(pos)
    axs[0].set_xticklabels(scores_tbl["model"], rotation=15, ha="right")
    axs[0].set_ylabel("5-Fold CV RMSE (MPa)")
    axs[0].set_title("(a) Model Error: Mix-Grouped vs. Random CV")
    axs[0].legend(fontsize=8)
    axs[0].grid(axis="y", alpha=0.25)

    phys_yhat = cv_preds["Physics (Abrams+Age)"]
    gb_yhat = cv_preds["Gradient Boosting"]
    axs[1].scatter(target, phys_yhat, s=12, alpha=0.45, color="#7f7f7f", label="Physics (Abrams+Age)")
    axs[1].scatter(target, gb_yhat, s=14, alpha=0.6, color="#2ca02c", label="Gradient Boosting")
    hi_val = max(float(target.max()), float(gb_yhat.max()), float(phys_yhat.max()))
    axis_max = min(105.0, max(90.0, float(np.ceil(hi_val / 5.0) * 5.0)))
    bounds = [0, axis_max]
    axs[1].plot(bounds, bounds, "k--", lw=1.2)
    axs[1].set_xlim(bounds)
    axs[1].set_ylim(bounds)
    clipped_count = int(np.sum(phys_yhat > axis_max))
    if clipped_count > 0:
        axs[1].text(
            0.98,
            0.03,
            f"Note: {clipped_count} physics preds > {axis_max:.0f} MPa",
            transform=axs[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#555555",
        )
    axs[1].set_xlabel("Observed Strength (MPa)")
    axs[1].set_ylabel("Out-of-Fold Predicted Strength (MPa)")
    axs[1].set_title("(b) GroupKFold Predictions vs. Observations")
    axs[1].legend(fontsize=8, loc="upper left")
    axs[1].grid(alpha=0.25)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark physics baseline against ML models.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-fig", type=Path, required=True)
    opts = ap.parse_args()

    data = pd.read_csv(opts.input)
    scores_tbl, cv_preds = evaluate_models(data)
    opts.out_csv.parent.mkdir(parents=True, exist_ok=True)
    scores_tbl.to_csv(opts.out_csv, index=False)
    plot_model_comparison(data, scores_tbl, cv_preds, opts.out_fig)


if __name__ == "__main__":
    main()