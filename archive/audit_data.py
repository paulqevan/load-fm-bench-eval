from pathlib import Path
import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset_hourly.parquet"

df = (
    pl.read_parquet(DATA_PATH)
    .sort("date_heure")
    .with_columns([
        pl.col("consommation").interpolate(),
        pl.col("prevision_j1").interpolate(),
        pl.col("temperature_nat").interpolate(),
        pl.col("radiation_nat").interpolate(),
    ])
)

print("=== 1. Audit alignement RTE prevision_j1 vs consommation (dataset complet) ===")
for s in [-2, -1, 0, 1, 2]:
    err = pl.col("prevision_j1").shift(s) - pl.col("consommation")
    stats = df.select([
        err.abs().mean().alias("mae"),
        (err.pow(2).mean().sqrt()).alias("rmse"),
        (err.abs() / pl.col("consommation") * 100).mean().alias("mape"),
        pl.corr("consommation", pl.col("prevision_j1").shift(s)).alias("corr"),
    ]).row(0)
    print(f"  shift={s:+d}h | MAE={stats[0]:7.0f} MW | RMSE={stats[1]:7.0f} MW | MAPE={stats[2]:5.2f}% | corr={stats[3]:.5f}")

print("\n=== 2. Zoom 2026-02-10 (heure locale Europe/Paris) ===")
day = (
    df.filter(pl.col("date_local") == pl.date(2026, 2, 10))
    .with_columns((pl.col("prevision_j1") - pl.col("consommation")).round(0).alias("err_rte_mw"))
    .select(["hour_local", "consommation", "prevision_j1", "err_rte_mw", "temperature_nat"])
)
with pl.Config(tbl_rows=24, tbl_cols=10):
    print(day)

print("\n=== 3. Résumé complet par mois (post 2025-01-15) ===")
monthly = (
    df.filter(pl.col("date_local") >= pl.date(2025, 2, 1))
    .with_columns((pl.col("prevision_j1") - pl.col("consommation")).abs().alias("abs_err_rte"))
    .group_by(pl.col("date_local").dt.strftime("%Y-%m").alias("mois"))
    .agg([
        pl.col("temperature_nat").min().round(1).alias("t_min"),
        pl.col("temperature_nat").mean().round(1).alias("t_moy"),
        pl.col("temperature_nat").max().round(1).alias("t_max"),
        pl.col("consommation").max().round(0).alias("conso_max"),
        pl.col("consommation").mean().round(0).alias("conso_moy"),
        pl.col("abs_err_rte").mean().round(0).alias("mae_rte"),
    ])
    .sort("mois")
)
with pl.Config(tbl_rows=30, tbl_cols=10):
    print(monthly)

print("\n=== 4. Fenêtres candidates de 14 jours (post 2025-02-01) ===")
daily = (
    df.filter(pl.col("date_local") >= pl.date(2025, 2, 1))
    .with_columns((pl.col("prevision_j1") - pl.col("consommation")).abs().alias("abs_err_rte"))
    .group_by("date_local")
    .agg([
        pl.col("temperature_nat").mean().alias("t_moy"),
        pl.col("consommation").mean().alias("conso_moy"),
        pl.col("abs_err_rte").mean().alias("mae_rte"),
    ])
    .sort("date_local")
    .with_columns([
        pl.col("t_moy").rolling_mean(14).alias("t_14j"),
        pl.col("conso_moy").rolling_mean(14).alias("conso_14j"),
        pl.col("mae_rte").rolling_mean(14).alias("mae_rte_14j"),
        pl.col("date_local").shift(13).alias("debut_14j"),
    ])
    .drop_nulls(subset=["t_14j"])
)

def show_top(label: str, col: str, descending: bool) -> None:
    row = daily.sort(col, descending=descending).row(0, named=True)
    print(f"  {label:<28}: {row['debut_14j']} -> {row['date_local']} | t_moy={row['t_14j']:.1f}°C | conso={row['conso_14j']:.0f} MW | MAE RTE={row['mae_rte_14j']:.0f} MW")

show_top("Plus froide (14j)", "t_14j", descending=False)
show_top("Plus chargée en MW (14j)", "conso_14j", descending=True)
show_top("Plus chaude (14j)", "t_14j", descending=True)
show_top("Plus dure pour RTE (14j)", "mae_rte_14j", descending=True)
