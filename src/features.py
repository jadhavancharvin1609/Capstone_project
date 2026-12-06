"""Feature builder shared by the ETA and cancellation pipelines."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS = ROOT / "data" / "restaurants.csv"


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Join restaurants metadata and create point-in-time order features."""
    x = df.copy()

    # Support either "order_ts" or "order.ts" safely
    ts_col = "order_ts" if "order_ts" in x.columns else ("order.ts" if "order.ts" in x.columns else None)

    if ts_col is not None:
        # Part A's csv serialization may append seconds to the timestamp string.
        order_ts_clean = (x[ts_col].astype(str).str.strip().str.replace(r":\d{2}$", "", regex=True))
        yf = order_ts_clean.str.match(r"^\d{4}-\d{2}-\d{2} ")
        parsed = pd.Series(pd.NaT, index = x.index, dtype="datetime64[ns]")
        parsed.loc[yf] = pd.to_datetime(order_ts_clean.loc[yf], format="%Y-%m-%d %H:%M", errors="coerce")
        parsed.loc[~yf] = pd.to_datetime(order_ts_clean.loc[~yf], format="%d/%m/%Y %H:%M", errors="coerce")
        hour = parsed.dt.hour.astype(float)
        x["hour"] = hour
        x["peak_hour"] = hour.between(19, 21).astype(int)
        x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        x["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    restaurants = pd.read_csv(RESTAURANTS)
    x = x.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one")
    x["restaurant_order_frequency"] = x.restaurant_id.map(freq_counts).fillna(0).astype(float)
    rain = x.weather.isin(["rain", "heavy_rain"]).astype(float)
    x["distance_x_rain"] = x.distance_km * rain
    x["distance_band"] = pd.cut(x.distance_km, bins=[-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"])
    x["price_tier"] = x.price_tier.astype("string")
    return x


NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
    "rating", "avg_prep_min", "restaurant_order_frequency", "hour", "peak_hour", "hour_sin",
    "hour_cos", "distance_x_rain",
]

CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "price_tier", "distance_band"]

EXCLUDED_COLUMNS = {
    "order_id": "Unique row identifier; no reusable predictive signal.",
    "customer_id": "Raw customer identifier can memorize identities; no customer history is joined.",
    "restaurant_id": "Raw ID replaced with training order frequency and restaurant metadata.",
    "order_ts": "Raw timestamp replaced by hour, peak, and cyclical features.","cancelled": "Order outcome is not known when an ETA quote is shown; excluded to prevent leakage.",
    "refund_issued": "Post-order outcome; direct leakage and unavailable at quote time.",
    "delivery_time_min": "ETA target itself.",
    "is_value_outlier": "Audit-only training-derived flag; not a serving feature.",
}