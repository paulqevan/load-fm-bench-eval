from pathlib import Path
import pandas as pd
import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"

def load_raw_hourly(path: Path) -> pl.DataFrame:
    return (
        pl.read_parquet(path)
        .with_columns(pl.col("date_heure").dt.convert_time_zone("UTC").dt.truncate("1h"))
        .group_by("date_heure")
        .agg([
            pl.col("consommation").cast(pl.Float64).mean(),
            pl.col("prevision_j1").cast(pl.Float64).mean(),
            pl.col("prevision_j").cast(pl.Float64).mean(),
        ])
        .sort("date_heure")
    )

df_def = load_raw_hourly(RAW_DIR / "eco2mix_cons_def.parquet")
df_tr = load_raw_hourly(RAW_DIR / "eco2mix_tr.parquet")

print("=== 1. Plages brutes et chevauchement cons_def vs tr ===")
print(f"cons_def : {df_def['date_heure'].min()} -> {df_def['date_heure'].max()} ({df_def.height} h)")
print(f"tr       : {df_tr['date_heure'].min()} -> {df_tr['date_heure'].max()} ({df_tr.height} h)")

ov = df_def.join(df_tr, on="date_heure", how="inner", suffix="_tr")
print(f"Heures en commun : {ov.height}")
if ov.height > 0:
    diffs = ov.select([
        (pl.col("consommation") - pl.col("consommation_tr")).mean().alias("diff_conso_moy"),
        (pl.col("prevision_j1") - pl.col("prevision_j1_tr")).mean().alias("diff_prev_j1_moy"),
        (pl.col("prevision_j") - pl.col("prevision_j_tr")).mean().alias("diff_prev_j_moy"),
    ])
    print(diffs)
else:
    print("Derniers jours cons_def :")
    print(df_def.tail(72).with_columns((pl.col("prevision_j") - pl.col("consommation")).alias("biais_j"))
          .group_by(pl.col("date_heure").dt.date()).agg(pl.col("biais_j").mean().round(0)).sort("date_heure"))
    print("Premiers jours tr :")
    print(df_tr.head(72).with_columns((pl.col("prevision_j") - pl.col("consommation")).alias("biais_j"))
          .group_by(pl.col("date_heure").dt.date()).agg(pl.col("biais_j").mean().round(0)).sort("date_heure"))

print("\n=== 2. Profil horaire du biais RTE (heure locale Paris) ===")
ds = pd.read_parquet(PROC_DIR / "dataset_hourly.parquet")
ds["date_heure"] = pd.to_datetime(ds["date_heure"], utc=True)
ds["mois"] = ds["date_heure"].dt.tz_convert("Europe/Paris").dt.strftime("%Y-%m")
ds["biais_j1"] = ds["prevision_j1"] - ds["consommation"]
ds["biais_j"] = ds["prevision_j"] - ds["consommation"]

for m in ["2025-05", "2026-06", "2026-11"]:
    sub = ds[ds["mois"] == m].groupby("hour_local")[["biais_j1", "biais_j"]].mean().round(0)
    print(f"\n[{m}] biais_j1 min/max par heure : {sub['biais_j1'].min():.0f} / {sub['biais_j1'].max():.0f} MW")
    print(sub.T.to_string())

print("\n=== 3. Biais journalier sur automne_dst (bascule fin octobre) ===")
aut = ds[(ds["date_local"] >= pd.to_datetime("2026-10-19").date()) & (ds["date_local"] <= pd.to_datetime("2026-11-01").date())]
print(aut.groupby("date_local")[["consommation", "biais_j1", "biais_j"]].mean().round(0).to_string())

print("\n=== 4. Heure UTC du pic solaire (ete_canicule : ERA5 vs GFS J-1) ===")
wj1 = pd.read_parquet(RAW_DIR / "weather_france_j1.parquet")
wj1["date_heure"] = pd.to_datetime(wj1["date_heure"], utc=True)
rad = ds.merge(wj1, on="date_heure", how="inner")
rad = rad[(rad["date_local"] >= pd.to_datetime("2026-06-17").date()) & (rad["date_local"] <= pd.to_datetime("2026-06-30").date())]
rad["hour_utc"] = rad["date_heure"].dt.hour
by_h = rad.groupby("hour_utc")[["radiation_nat", "radiation_nat_j1"]].mean().round(1)
print(by_h.loc[5:19].to_string())
print(f"Pic ERA5 : {by_h['radiation_nat'].idxmax():02d}:00 UTC | Pic GFS J-1 : {by_h['radiation_nat_j1'].idxmax():02d}:00 UTC")

print("\n=== 5. MAE (MW) par tranche d'horizon après minuit (corrigé Pandas 4) ===")
res = pd.read_parquet(PROC_DIR / "benchmark_results.parquet")
res["abs_err"] = (res["p50"] - res["y_true"]).abs()
res["rte_abs_err"] = (res["rte_j1"] - res["y_true"]).abs()
res["h_bucket"] = pd.cut(res["horizon_h"], bins=[0, 6, 12, 18, 24], labels=["h01-06", "h07-12", "h13-18", "h19-24"])

pivot = res[res["model"] != "naive_j7"].pivot_table(
    index=["model", "mode"], columns="h_bucket", values="abs_err", aggfunc="mean", observed=False
)
rte_s = res[res["model"] == "naive_j7"].groupby("h_bucket", observed=False)["rte_abs_err"].mean()
rte_row = pd.DataFrame([rte_s.values], columns=rte_s.index, index=pd.MultiIndex.from_tuples([("rte_j1", "ref")], names=pivot.index.names))
print(pd.concat([pivot, rte_row]).round(0).to_string())
