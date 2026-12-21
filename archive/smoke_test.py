import time
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset_hourly.parquet"

df = pl.read_parquet(DATA_PATH)

print("=== 1. Lignes avec au moins une valeur manquante ===")
null_rows = df.filter(
    pl.any_horizontal(
        pl.col(["consommation", "prevision_j1", "temperature_nat", "radiation_nat"]).is_null()
    )
)
print(null_rows.select(["date_heure", "date_local", "hour_local", "consommation", "prevision_j1", "temperature_nat"]))

print("\n=== 2. Extrêmes par mois (post 2025-01-15 pour zéro leakage Chronos-3) ===")
summary = (
    df.filter(pl.col("date_local") >= pl.date(2025, 2, 1))
    .group_by(pl.col("date_local").dt.strftime("%Y-%m").alias("mois"))
    .agg([
        pl.col("temperature_nat").min().round(1).alias("t_min"),
        pl.col("temperature_nat").mean().round(1).alias("t_moy"),
        pl.col("temperature_nat").max().round(1).alias("t_max"),
        pl.col("consommation").max().round(0).alias("conso_max_mw"),
        pl.col("consommation").mean().round(0).alias("conso_moy_mw"),
    ])
    .sort("mois")
)
print(summary)

# Remplissage rapide uniquement pour le smoke test (interpolation temporelle linéaire)
df_clean = df.with_columns([
    pl.col("consommation").interpolate(),
    pl.col("prevision_j1").interpolate(),
    pl.col("temperature_nat").interpolate(),
    pl.col("radiation_nat").interpolate(),
])

# Test sur 1 jour : prédiction du 2026-02-10 à partir des 60 jours précédents
TARGET_DAY = pd.Timestamp("2026-02-10 00:00:00")
CTX_HOURS = 60 * 24
HORIZON = 24
COV_COLS = ["temperature_nat", "radiation_nat", "dow_local", "is_weekend", "is_holiday", "is_bridge_day"]

pdf = df_clean.to_pandas()
pdf["ts"] = pdf["date_heure"].dt.tz_convert("UTC").dt.tz_localize(None)
pdf = pdf.sort_values("ts").reset_index(drop=True)

end_idx = pdf.index[pdf["ts"] == TARGET_DAY][0]
start_idx = end_idx - CTX_HOURS

ctx_pdf = pdf.iloc[start_idx:end_idx].copy()
fut_pdf = pdf.iloc[end_idx:end_idx + HORIZON].copy()
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n=== 3. Smoke test 24h ({TARGET_DAY.date()}) | device={device} ===")

# --- Timestral-209M ---
from timestral import TimestralForecaster

t0 = time.perf_counter()
ts_model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=device)
y_ctx = ctx_pdf["consommation"].to_numpy(dtype=np.float32).reshape(1, 1, -1)
known_cov = np.stack(
    [pd.concat([ctx_pdf[c], fut_pdf[c]]).to_numpy(dtype=np.float32) for c in COV_COLS],
    axis=0,
).reshape(1, len(COV_COLS), -1)

with torch.inference_mode():
    ts_fc = ts_model.forecast(
        y_ctx,
        prediction_length=HORIZON,
        known_covariates=known_cov,
    )
ts_med = np.asarray(ts_fc.median).squeeze()
ts_q10 = np.asarray(ts_fc.quantile(0.1)).squeeze()
ts_q90 = np.asarray(ts_fc.quantile(0.9)).squeeze()
print(f"Timestral-209M OK ({time.perf_counter() - t0:.2f}s incluant chargement) | shape={ts_med.shape}")

# --- Chronos-3-small ---
from chronos import Chronos3Pipeline

t0 = time.perf_counter()
ch_pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=device)
ctx_ch = ctx_pdf[["ts", "consommation"] + COV_COLS].rename(columns={"ts": "timestamp"}).assign(id="FR")
fut_ch = fut_pdf[["ts"] + COV_COLS].rename(columns={"ts": "timestamp"}).assign(id="FR")

ch_pred = ch_pipe.predict_df(
    ctx_ch,
    future_df=fut_ch,
    prediction_length=HORIZON,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column="id",
    timestamp_column="timestamp",
    target="consommation",
)
print(f"Chronos-3-small OK ({time.perf_counter() - t0:.2f}s incluant chargement) | colonnes={list(ch_pred.columns)}")

# Comparaison express sur la journée test
y_true = fut_pdf["consommation"].to_numpy()
rte_j1 = fut_pdf["prevision_j1"].to_numpy()
print(f"\nMAE test 24h ({TARGET_DAY.date()}) :")
print(f"  - RTE J-1        : {np.mean(np.abs(y_true - rte_j1)):.0f} MW")
print(f"  - Timestral-209M : {np.mean(np.abs(y_true - ts_med)):.0f} MW")
print("\nAperçu Chronos-3 :")
print(ch_pred.head(3))
