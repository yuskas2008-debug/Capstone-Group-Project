"""Cleaning and feature preparation for the UCI Concrete_Data.csv table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COL_NAMES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
    "strength",
]

INGREDIENT_COLS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
]


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    raw_tbl = pd.read_csv(csv_path)
    if raw_tbl.shape[1] != len(COL_NAMES):
        raise ValueError(f"Expected {len(COL_NAMES)} columns, got {raw_tbl.shape[1]}")

    tbl = raw_tbl.copy()
    tbl.columns = COL_NAMES
    for name in COL_NAMES:
        tbl[name] = pd.to_numeric(tbl[name].astype(str).str.strip(), errors="raise")

    raw_count = len(tbl)
    missing_count = int(tbl.isna().sum().sum())

    deduped = tbl.drop_duplicates().reset_index(drop=True)
    exact_dups = raw_count - len(deduped)

    # Same mix + curing age with different reported strengths
    key_cols = INGREDIENT_COLS + ["age"]
    rep_sd = deduped.groupby(key_cols)["strength"].std().dropna()
    rep_group_count = int(len(rep_sd))
    mean_rep_sd = float(rep_sd.mean()) if rep_group_count > 0 else 0.0
    med_rep_sd = float(rep_sd.median()) if rep_group_count > 0 else 0.0
    max_rep_sd = float(rep_sd.max()) if rep_group_count > 0 else 0.0

    cleaned = deduped.groupby(key_cols, as_index=False)["strength"].mean()

    # Physical ratios used by Abrams' law and hydration fits
    cleaned["total_binder"] = cleaned["cement"] + cleaned["slag"] + cleaned["fly_ash"]
    cleaned["w_c_ratio"] = cleaned["water"] / cleaned["cement"]
    cleaned["w_b_ratio"] = cleaned["water"] / cleaned["total_binder"]
    cleaned["scm_fraction"] = (cleaned["slag"] + cleaned["fly_ash"]) / cleaned["total_binder"]
    cleaned["has_superplasticizer"] = cleaned["superplasticizer"] > 0.0
    cleaned["has_scm"] = (cleaned["slag"] + cleaned["fly_ash"]) > 0.0

    cleaned["mix_id"] = cleaned.groupby(INGREDIENT_COLS).ngroup()
    # Some mixes appear twice at 0.1 kg/m^3 vs integer rounding; group them for CV
    rounded_ing = cleaned[INGREDIENT_COLS].round(0)
    cleaned["mix_group_rounded"] = rounded_ing.groupby(INGREDIENT_COLS).ngroup()

    ages_per_mix = cleaned.groupby("mix_id")["age"].nunique()
    meta = {
        "n_raw_rows": raw_count,
        "n_missing_values": missing_count,
        "n_exact_duplicates_removed": exact_dups,
        "n_after_exact_dedup": len(deduped),
        "n_replicate_feature_groups": rep_group_count,
        "mean_replicate_std_mpa": round(mean_rep_sd, 4),
        "median_replicate_std_mpa": round(med_rep_sd, 4),
        "max_replicate_std_mpa": round(max_rep_sd, 4),
        "n_unique_points": len(cleaned),
        "n_unique_mixes": int(cleaned["mix_id"].nunique()),
        "n_unique_rounded_mixes": int(cleaned["mix_group_rounded"].nunique()),
        "n_samples_age_28": int((cleaned["age"] == 28).sum()),
        "n_mixes_ge_4_ages": int((ages_per_mix >= 4).sum()),
        "n_mixes_ge_5_ages": int((ages_per_mix >= 5).sum()),
    }
    return cleaned, meta


def build_summary_table(cleaned: pd.DataFrame) -> pd.DataFrame:
    selected = COL_NAMES + ["w_c_ratio", "w_b_ratio", "scm_fraction"]
    records = []
    for col_name in selected:
        vals = cleaned[col_name]
        records.append(
            {
                "variable": col_name,
                "mean": round(float(vals.mean()), 3),
                "std": round(float(vals.std()), 3),
                "min": round(float(vals.min()), 3),
                "median": round(float(vals.median()), 3),
                "max": round(float(vals.max()), 3),
                "pct_zero": round(float((vals == 0).mean() * 100.0), 1),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Concrete_Data.csv and write summaries.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-meta", type=Path, required=True)
    opts = ap.parse_args()

    opts.out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned, meta = load_and_clean_data(opts.input)
    summary_tbl = build_summary_table(cleaned)

    cleaned.to_csv(opts.out_csv, index=False)
    summary_tbl.to_csv(opts.out_summary, index=False)
    opts.out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
