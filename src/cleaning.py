"""Cleaning and training-only preparation helpers for Part A."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]

def _missing_count(df: pd.DataFrame)-> int:
    return int(df[MISSING_COLUMNS].isna().sum().sum())

def clean_orders(df: pd.DataFrame, audit: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    """Apply the four required cleaning steps in order and optionally log counts."""

    out = df.copy()
    log = audit if audit is not None else []

    out = df.drop_duplicates(keep="first").copy()
    log.append({"stage": "cleaning step 1: exact duplicates",
                "rows": len(out),
                "missing": _missing_count(out)})

    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    
    out["city"] = out["city"].str.title().replace({"Bangalore":"Bengaluru"})
    out["weather"] = out["weather"].replace("NA", np.nan)
    log.append({"stage": "cleaning step 2: standardize strings", "rows": len(out), "missing": _missing_count(out)})

    out["order_value_inr"] = pd.to_numeric(out["order_value_inr"].astype(str).str.replace(r"^INR\s","", regex=True).str.replace(",", "", regex=False),
                                           errors="raise",
                                           )
    ts = out["order_ts"].astype(str)
    year_first = ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = ts.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(ts.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise")
    parsed.loc[day_first] = pd.to_datetime(ts.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise")

    if not (year_first | day_first).all():
        raise ValueError("order_ts contain an unrecognised format")
    out["order_ts"] = parsed
    log.append({"stage": "cleaning step 3: correct types",
                "rows": len(out),
                "missing": _missing_count(out)})

    out = out.loc[(out["items"] != 0) & (out["distance_km"].isna() | (out["distance_km"] >= 0))].copy()
    log.append({"stage": "cleaning step 4: remove impossible values",
                "rows": len(out),
                "missing": _missing_count(out)})
    return out


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Flag IQR outliers using training-set fences and retain all records."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    a, b = train.copy(), test.copy()
    a["is_value_outlier"] = ((a["order_value_inr"] < lower) | (a["order_value_inr"] > upper)).astype("int64")
    b["is_value_outlier"] = ((b["order_value_inr"] < lower) | (b["order_value_inr"] > upper)).astype("int64")
    return a, b, {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": lower, "upper": upper, 
                  "train_flags": int(a["is_value_outlier"].sum()), "test_flags": int(a["is_value_outlier"].sum())}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Learn all fills from training data, then apply identical values to test."""
    a, b = train.copy(), test.copy()
    numeric = [c for c in ["distance_km", "prep_time_min", "rider_load"] if c in a.columns]
    fills: dict[str, Any] = {c: float(a[c].median()) for c in numeric}
    for c, value in fills.items():
        a[c] = a[c].fillna(value)
        b[c] = b[c].fillna(value)
    weather_mode = a["weather"].mode(dropna=True).iloc[0]
    fills["weather"] = str(weather_mode)
    a["weather"] = a["weather"].fillna(weather_mode)
    b["weather"] = b["weather"].fillna(weather_mode)
    assert int(a.isna().sum().sum()) == 0, "training imputation left missing values"

    return a, b, fills