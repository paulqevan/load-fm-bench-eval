from pathlib import Path
import time
import numpy as np
import pandas as pd
import polars as pl
import requests
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset_hourly.parquet"
WJ1_HIST_PATH = ROOT_DIR / "data" / "raw" / "weather_france_j1.parquet"
WJ1_DEC_PATH = ROOT_DIR / "data" / "raw" / "weather_dec2026_j1.parquet"
OUT_PATH = ROOT_DIR / "data" / "processed" / "benchmark_fair_tr.parquet"

WINDOW_START = "2026-12-05"
WINDOW_END = "2026-12-18"
CTX_HOURS = 33 * 24  # 33 jours = 792 h 100% eco2mix_tr (zéro mélange avec cons_def)
HORIZON = 36         # Cutoff J-1 12:00 CET -> on évalue uniquement h=13..36 (J 00:00..23:00)
QUANTILES = [0.1, 0.5, 0.9]
CAL_COLS = ["dow_local", "is_weekend", "is_holiday", "is_bridge_day"]
COV_COLS = ["temperature_nat", "radiation_nat"] + CAL_COLS

CITIES = {
    "paris": (48.8566, 2.3522),
    "lyon": (45.7640, 4.8357),
    "marseille": (43.2965, 5.3698),
    "lille": (50.6292, 3.0573),
    "bordeaux": (44.8378, -0.5792),
    "strasbourg": (48.5734, 7.7521),
    "nantes": (47.2184, -1.5536),
    "toulouse": (43.6047, 1.4442),
}


def check_era5_vs_gfs_shifts(ds: pl.DataFrame) -> None:
    """Vérifie le décalage horaire ERA5 vs GFS sur température et rayonnement."""
    if not WJ1_HIST_PATH.exists():
        return
    wj1 = pl.read_parquet(WJ1_HIST_PATH).sort("date_heure")
    m = ds.join(wj1, on="date_heure", how="inner").sort("date_heure").to_pandas()
    print("=== 1. Check décalage ERA5 vs GFS (température & rayonnement) ===")
    for col_e, col_g, label in [
        ("temperature_nat", "temperature_nat_j1", "Temp"),
        ("radiation_nat", "radiation_nat_j1", "Rad "),
    ]:
        parts = []
        for s in [-1, 0, 1]:
            c = m[col_e].corr(m[col_g].shift(s))
            parts.append(f"shift({s:+d})={c:.4f}")
        print(f"  {label} | " + " | ".join(parts))


def fetch_model_j1(session: requests.Session, model_name: str, start_s: str, end_s: str) -> pl.DataFrame:
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    params = {
        "latitude": ",".join(str(lat) for lat, _ in CITIES.values()),
        "longitude": ",".join(str(lon) for _, lon in CITIES.values()),
        "models": model_name,
        "start_date": start_s,
        "end_date": end_s,
        "hourly": "temperature_2m_previous_day1,shortwave_radiation_previous_day1",
        "timezone": "GMT",
    }
    last_err = None
    for attempt in range(1, 4):
        try:
            print(f"  Téléchargement {model_name} J-1 ({start_s} -> {end_s}, essai {attempt}/3)...")
            resp = session.get(url, params=params, timeout=(15, 60))
            if resp.status_code == 429:
                wait_s = 12 * attempt
                print(f"    -> HTTP 429, attente {wait_s}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.RequestException as err:
            last_err = err
            time.sleep(6 * attempt)
    else:
        raise RuntimeError(f"Échec {model_name}") from last_err

    items = payload if isinstance(payload, list) else [payload]
    city_dfs = []
    for city, item in zip(CITIES.keys(), items):
        hourly = item["hourly"]
        df_c = pl.DataFrame({
            "date_heure": hourly["time"],
            f"t_{city}": hourly["temperature_2m_previous_day1"],
            f"r_{city}": hourly["shortwave_radiation_previous_day1"],
        }).with_columns([
            pl.col("date_heure")
            .str.to_datetime("%Y-%m-%dT%H:%M")
            .dt.replace_time_zone("UTC")
            .dt.cast_time_unit("us"),
            pl.col(f"t_{city}").cast(pl.Float64, strict=False),
            pl.col(f"r_{city}").cast(pl.Float64, strict=False),
        ])
        city_dfs.append(df_c)

    df_all = city_dfs[0]
    for df_c in city_dfs[1:]:
        df_all = df_all.join(df_c, on="date_heure", how="inner")

    short = "gfs" if "gfs" in model_name else "ecmwf"
    return df_all.with_columns([
        pl.mean_horizontal([f"t_{c}" for c in CITIES]).alias(f"temp_{short}_j1"),
        pl.mean_horizontal([f"r_{c}" for c in CITIES]).alias(f"rad_{short}_j1"),
    ]).select(["date_heure", f"temp_{short}_j1", f"rad_{short}_j1"])


def get_dec_weather() -> pl.DataFrame:
    if WJ1_DEC_PATH.exists():
        print(f"Cache météo chargé : {WJ1_DEC_PATH}")
        return pl.read_parquet(WJ1_DEC_PATH)

    print("\n=== 2. Récupération météo J-1 pour déc. 2026 ===")
    with requests.Session() as session:
        df_gfs = fetch_model_j1(session, "gfs_seamless", "2026-12-03", "2026-12-19")
        time.sleep(5)
        try:
            df_ecmwf = fetch_model_j1(session, "ecmwf_ifs", "2026-12-03", "2026-12-19")
            df_out = df_gfs.join(df_ecmwf, on="date_heure", how="left")
        except Exception as err:
            print(f"  [WARN] ecmwf_ifs indisponible ({err}) -> on continue avec GFS J-1 seul.")
            df_out = df_gfs

    df_out = df_out.sort("date_heure")
    df_out.write_parquet(WJ1_DEC_PATH)
    print(f"  -> Sauvegardé : {WJ1_DEC_PATH} ({df_out.height} lignes)")
    return df_out


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x).squeeze()


def run() -> None:
    ds = (
        pl.read_parquet(DATA_PATH)
        .sort("date_heure")
        .with_columns([
            pl.col("consommation").interpolate(),
            pl.col("prevision_j1").interpolate(),
            pl.col("temperature_nat").interpolate(),
            pl.col("radiation_nat").interpolate(),
        ])
    )
    check_era5_vs_gfs_shifts(ds)

    # Réalignement ERA5 radiation (+1h) pour matcher GFS/ECMWF et le midi solaire UTC
    ds = ds.with_columns(pl.col("radiation_nat").shift(1).fill_null(0.0).alias("radiation_nat"))

    df_w = get_dec_weather()
    modes = ["univar", "gfs_j1", "oracle"]
    if "temp_ecmwf_j1" in df_w.columns and df_w["temp_ecmwf_j1"].null_count() < 10:
        modes.append("ecmwf_j1")

    ds = ds.join(df_w, on="date_heure", how="left").sort("date_heure")
    pdf = ds.to_pandas()
    pdf["ts"] = pdf["date_heure"].dt.tz_convert("UTC").dt.tz_localize(None)
    pdf = pdf.sort_values("ts").reset_index(drop=True)

    # Audit des écarts météo sur la fenêtre de déc. 2026
    dec_mask = (pdf["date_local"] >= pd.Timestamp(WINDOW_START)) & (
        pdf["date_local"] <= pd.Timestamp(WINDOW_END)
    )
    sub_w = pdf.loc[dec_mask]
    print("\n=== 3. Audit météo déc. 2026 (J-1 vs ERA5 réaligné) ===")
    for tag in ["gfs", "ecmwf"]:
        if f"temp_{tag}_j1" in sub_w.columns:
            dt = sub_w[f"temp_{tag}_j1"] - sub_w["temperature_nat"]
            dr = sub_w[f"rad_{tag}_j1"] - sub_w["radiation_nat"]
            print(
                f"  {tag.upper():<5} | Temp: biais={dt.mean():+5.2f}°C, MAE={dt.abs().mean():4.2f}°C"
                f" | Rad: biais={dr.mean():+5.1f} W/m², MAE={dr.abs().mean():4.1f} W/m², corr={sub_w[f'rad_{tag}_j1'].corr(sub_w['radiation_nat']):.3f}"
            )

    ts_to_idx = {ts: i for i, ts in enumerate(pdf["ts"])}
    jobs = []
    tr_start_utc = pd.Timestamp("2026-10-31 23:00:00")
    for d in pd.date_range(WINDOW_START, WINDOW_END, freq="D"):
        # Cutoff opérationnel J-1 à 12:00 CET
        cutoff_local = (d - pd.Timedelta(days=1)).replace(hour=12)
        origin_utc = cutoff_local.tz_localize("Europe/Paris").tz_convert("UTC").tz_localize(None)
        end_idx = ts_to_idx[origin_utc]
        start_idx = end_idx - CTX_HOURS
        assert pdf["ts"].iloc[start_idx] >= tr_start_utc, f"Contexte déborde sur cons_def pour {d.date()}!"
        jobs.append({"forecast_date": d.date(), "start_idx": start_idx, "end_idx": end_idx})

    # Combler d'éventuels nulls isolés météo J-1
    for tag in ["gfs", "ecmwf"]:
        if f"temp_{tag}_j1" in pdf.columns:
            pdf[f"temp_{tag}_j1"] = pdf[f"temp_{tag}_j1"].fillna(pdf["temperature_nat"])
            pdf[f"rad_{tag}_j1"] = pdf[f"rad_{tag}_j1"].fillna(pdf["radiation_nat"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== 4. Benchmark équitable 100% eco2mix_tr ({WINDOW_START} -> {WINDOW_END}) ===")
    print(f"  {len(jobs)} jours | cutoff=J-1 12:00 CET | eval=h13..36 | ctx={CTX_HOURS}h (100% tr) | modes={modes}")

    def make_cov(ctx_p: pd.DataFrame, fut_p: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        c_out = ctx_p[["ts"] + COV_COLS].copy()
        f_out = fut_p[["ts"] + CAL_COLS].copy()
        if mode == "oracle":
            f_out["temperature_nat"] = fut_p["temperature_nat"].to_numpy()
            f_out["radiation_nat"] = fut_p["radiation_nat"].to_numpy()
        elif mode == "gfs_j1":
            f_out["temperature_nat"] = fut_p["temp_gfs_j1"].to_numpy()
            f_out["radiation_nat"] = fut_p["rad_gfs_j1"].to_numpy()
        elif mode == "ecmwf_j1":
            f_out["temperature_nat"] = fut_p["temp_ecmwf_j1"].to_numpy()
            f_out["radiation_nat"] = fut_p["rad_ecmwf_j1"].to_numpy()
        return c_out, f_out[["ts"] + COV_COLS]

    records = []

    def add_recs(job, eval_p, model_name, mode, p10, p50, p90):
        for h in range(24):
            records.append({
                "forecast_date": job["forecast_date"],
                "date_heure": eval_p["date_heure"].iloc[h],
                "hour_local": int(eval_p["hour_local"].iloc[h]),
                "model": model_name,
                "mode": mode,
                "y_true": float(eval_p["consommation"].iloc[h]),
                "rte_j1": float(eval_p["prevision_j1"].iloc[h]),
                "rte_j": float(eval_p["prevision_j"].iloc[h]),
                "p10": float(p10[h]),
                "p50": float(p50[h]),
                "p90": float(p90[h]),
            })

    # Naive J-7
    for job in jobs:
        e = job["end_idx"]
        eval_p = pdf.iloc[e + 12 : e + 36]  # strictement J 00:00 -> J 23:00 CET
        y_j7 = pdf["consommation"].iloc[e + 12 - 168 : e + 36 - 168].to_numpy()
        nans = np.full(24, np.nan)
        add_recs(job, eval_p, "naive_j7", "baseline", nans, y_j7, nans)

    # Timestral-209M
    from timestral import TimestralForecaster
    t0 = time.perf_counter()
    ts_model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=device)
    for job in tqdm(jobs, desc="Timestral-209M (tr)"):
        s, e = job["start_idx"], job["end_idx"]
        ctx_p = pdf.iloc[s:e]
        fut_p = pdf.iloc[e : e + HORIZON]
        eval_p = fut_p.iloc[12:36]
        y_ctx = ctx_p["consommation"].to_numpy(dtype=np.float32).reshape(1, 1, -1)
        for mode in modes:
            with torch.inference_mode():
                if mode == "univar":
                    fc = ts_model.forecast(y_ctx, prediction_length=HORIZON)
                else:
                    cc, fc_df = make_cov(ctx_p, fut_p, mode)
                    known_cov = np.stack(
                        [
                            np.concatenate([cc[c].to_numpy(dtype=np.float32), fc_df[c].to_numpy(dtype=np.float32)])
                            for c in COV_COLS
                        ],
                        axis=0,
                    ).reshape(1, len(COV_COLS), -1)
                    fc = ts_model.forecast(y_ctx, prediction_length=HORIZON, known_covariates=known_cov)
            add_recs(
                job, eval_p, "timestral_209m", mode,
                to_numpy(fc.quantile(0.1))[12:36],
                to_numpy(fc.median)[12:36],
                to_numpy(fc.quantile(0.9))[12:36],
            )
    print(f"Timestral-209M terminé en {time.perf_counter() - t0:.1f}s")
    del ts_model

    # Chronos-3-small
    from chronos import Chronos3Pipeline
    t0 = time.perf_counter()
    ch_pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=device)
    for job in tqdm(jobs, desc="Chronos-3-small (tr)"):
        s, e = job["start_idx"], job["end_idx"]
        ctx_p = pdf.iloc[s:e]
        fut_p = pdf.iloc[e : e + HORIZON]
        eval_p = fut_p.iloc[12:36]
        for mode in modes:
                ctx_ch = ctx_p[["ts", "consommation"]].rename(columns={"ts": "timestamp"}).assign(id="FR")
                pred_df = ch_pipe.predict_df(
                    ctx_ch, prediction_length=HORIZON, quantile_levels=QUANTILES,
                    id_column="id", timestamp_column="timestamp", target="consommation",
                )
        else:
            cc, fc_df = make_cov(ctx_p, fut_p, mode)
            ctx_ch = cc.rename(columns={"ts": "timestamp"}).assign(id="FR", consommation=ctx_p["consommation"].to_numpy())
            fut_ch = fc_df.rename(columns={"ts": "timestamp"}).assign(id="FR")
            pred_df = ch_pipe.predict_df(
                ctx_ch, future_df=fut_ch, prediction_length=HORIZON, quantile_levels=QUANTILES,
                id_column="id", timestamp_column="timestamp", target="consommation",
            )
        pred_df = pred_df.sort_values("timestamp").iloc[12:36]
        add_recs(
            job, eval_p, "chronos3_small", mode,
            pred_df["0.1"].to_numpy(), pred_df["0.5"].to_numpy(), pred_df["0.9"].to_numpy(),
        )
    print(f"Chronos-3-small terminé en {time.perf_counter() - t0:.1f}s")

    res = pd.DataFrame(records)
    res.to_parquet(OUT_PATH, index=False)

    res["err"] = res["p50"] - res["y_true"]
    res["abs_err"] = res["err"].abs()
    res["sq_err"] = res["err"] ** 2
    res["ape"] = res["abs_err"] / res["y_true"] * 100
    res["in_80"] = (res["y_true"] >= res["p10"]) & (res["y_true"] <= res["p90"])

    print(f"\n=== RÉSULTAT FINAL ÉQUITABLE — 100% eco2mix_tr ({WINDOW_START} -> {WINDOW_END}, J-1 12:00) ===")
    ref = res[res["model"] == "naive_j7"].copy()
    for label, col in [("rte_j1 (ref)", "rte_j1"), ("rte_j (intraday)", "rte_j")]:
        e_r = ref[col] - ref["y_true"]
        print(
            f"  {label:<18} {'---':<10} | MAE={e_r.abs().mean():6.0f} MW | RMSE={np.sqrt((e_r**2).mean()):6.0f} MW"
            f" | MAPE={(e_r.abs()/ref['y_true']*100).mean():5.2f}% | Biais={e_r.mean():+6.0f} MW"
        )
    summary = (
        res.groupby(["model", "mode"], as_index=False)
        .agg(
            mae=("abs_err", "mean"),
            rmse=("sq_err", lambda x: np.sqrt(x.mean())),
            mape=("ape", "mean"),
            bias=("err", "mean"),
            cov80=("in_80", "mean"),
        )
        .sort_values("mae")
    )
    for row in summary.itertuples(index=False):
        cov_s = f"{100 * row.cov80:5.1f}%" if row.model != "naive_j7" else "   n/a"
        print(
            f"  {row.model:<18} {row.mode:<10} | MAE={row.mae:6.0f} MW | RMSE={row.rmse:6.0f} MW"
            f" | MAPE={row.mape:5.2f}% | Biais={row.bias:+6.0f} MW | Cov80={cov_s}"
        )


if __name__ == "__main__":
    run()
