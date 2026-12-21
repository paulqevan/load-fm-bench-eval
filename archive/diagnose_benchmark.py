from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_PATH = ROOT_DIR / "data" / "processed" / "benchmark_results.parquet"
DS_PATH = ROOT_DIR / "data" / "processed" / "dataset_hourly.parquet"
WJ1_PATH = ROOT_DIR / "data" / "raw" / "weather_france_j1.parquet"

res = pd.read_parquet(RES_PATH)
ds = pd.read_parquet(DS_PATH)
wj1 = pd.read_parquet(WJ1_PATH)

for frame in (res, ds, wj1):
    frame["date_heure"] = pd.to_datetime(frame["date_heure"], utc=True)

res["err"] = res["p50"] - res["y_true"]
res["abs_err"] = res["err"].abs()
res["in_80"] = (res["y_true"] >= res["p10"]) & (res["y_true"] <= res["p90"])
res["rte_err"] = res["rte_j1"] - res["y_true"]
res["rte_abs_err"] = res["rte_err"].abs()

print("=== 1. Détail par fenêtre (MAE | Biais=pred-réel | Cov80) ===")
for w in ["hiver_froid", "printemps_pont", "ete_canicule", "automne_dst"]:
    sub = res[res["window"] == w]
    ref = sub[sub["model"] == "naive_j7"]
    print(f"\n[{w}] (conso moy={ref['y_true'].mean():.0f} MW)")
    rte_bias = ref["rte_err"].mean()
    rte_mae = ref["rte_abs_err"].mean()
    rte_mae_deb = (ref["rte_err"] - rte_bias).abs().mean()
    print(f"  {'rte_j1':<16} {'ref':<8} | MAE={rte_mae:6.0f} | Biais={rte_bias:+6.0f} | MAE dé-biaisée={rte_mae_deb:6.0f}")
    for (m, mode), g in sub.groupby(["model", "mode"]):
        if m == "naive_j7":
            continue
        bias = g["err"].mean()
        mae = g["abs_err"].mean()
        mae_deb = (g["err"] - bias).abs().mean()
        cov = 100 * g["in_80"].mean()
        print(f"  {m:<16} {mode:<8} | MAE={mae:6.0f} | Biais={bias:+6.0f} | MAE dé-biaisée={mae_deb:6.0f} | Cov80={cov:5.1f}%")

print("\n=== 2. Audit biais mensuel RTE (eco2mix cons_def vs tr, 2025-02 -> 2026-12) ===")
ds_m = ds[ds["date_heure"] >= pd.Timestamp("2025-02-01", tz="UTC")].copy()
ds_m["rte_err"] = ds_m["prevision_j1"] - ds_m["consommation"]
ds_m["rte_abs"] = ds_m["rte_err"].abs()
ds_m["rte_j_abs"] = (ds_m["prevision_j"] - ds_m["consommation"]).abs()
ds_m["rte_j_err"] = ds_m["prevision_j"] - ds_m["consommation"]
ds_m["mois"] = ds_m["date_heure"].dt.tz_convert("Europe/Paris").dt.strftime("%Y-%m")
monthly = ds_m.groupby("mois").agg(
    conso_moy=("consommation", "mean"),
    mae_j1=("rte_abs", "mean"),
    biais_j1=("rte_err", "mean"),
    mae_j=("rte_j_abs", "mean"),
    biais_j=("rte_j_err", "mean"),
)
print(monthly.round(0).to_string())

print("\n=== 3. Audit météo : GFS J-1 (previous-runs) vs Archive ERA5 ===")
ref_w = (
    res[res["model"] == "naive_j7"][["date_heure", "window"]]
    .drop_duplicates()
    .merge(ds[["date_heure", "temperature_nat", "radiation_nat"]], on="date_heure", how="left")
    .merge(wj1, on="date_heure", how="left")
    .sort_values("date_heure")
)
for w, g in ref_w.groupby("window"):
    dt = g["temperature_nat_j1"] - g["temperature_nat"]
    dr = g["radiation_nat_j1"] - g["radiation_nat"]
    print(
        f"  {w:<16} | Temp: biais={dt.mean():+5.2f}°C, MAE={dt.abs().mean():4.2f}°C, corr={g['temperature_nat_j1'].corr(g['temperature_nat']):.3f}"
        f" | Rad: biais={dr.mean():+6.1f} W/m², MAE={dr.abs().mean():5.1f} W/m², corr={g['radiation_nat_j1'].corr(g['radiation_nat']):.3f}"
    )

print("\n  Check décalage horaire rayonnement (global 56j) :")
for s in [-1, 0, 1]:
    corr = ref_w["radiation_nat"].corr(ref_w["radiation_nat_j1"].shift(s))
    mae = (ref_w["radiation_nat"] - ref_w["radiation_nat_j1"].shift(s)).abs().mean()
    print(f"    shift={s:+d}h | corr={corr:.4f} | MAE={mae:.1f} W/m²")

print("\n=== 4. MAE (MW) par tranche d'horizon après minuit ===")
res["h_bucket"] = pd.cut(res["horizon_h"], bins=[0, 6, 12, 18, 24], labels=["h01-06", "h07-12", "h13-18", "h19-24"])
pivot = res[res["model"] != "naive_j7"].pivot_table(
    index=["model", "mode"], columns="h_bucket", values="abs_err", aggfunc="mean", observed=False
)
rte_h = res[res["model"] == "naive_j7"].groupby("h_bucket", observed=False)["rte_abs_err"].mean()
pivot.loc[("rte_j1", "ref")] = rte_h
print(pivot.round(0).to_string())
