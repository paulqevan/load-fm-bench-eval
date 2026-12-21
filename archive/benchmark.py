from pathlib import Path
import time
import numpy as np
import pandas as pd
import polars as pl
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset_hourly.parquet"
WEATHER_J1_PATH = ROOT_DIR / "data" / "raw" / "weather_france_j1.parquet"
OUT_PATH = ROOT_DIR / "data" / "processed" / "benchmark_results.parquet"

CTX_HOURS = 90 * 24  # 90 jours de contexte (2 160 h)
HORIZON = 24         # Prévision J-1 : 24 h
QUANTILES = [0.1, 0.5, 0.9]

WINDOWS = {
    "hiver_froid": ("2025-12-30", "2026-01-12"),
    "printemps_pont": ("2025-05-06", "2025-05-19"),
    "ete_canicule": ("2026-06-17", "2026-06-30"),
    "automne_dst": ("2026-10-19", "2026-11-01"),
    # Décommente pour un 5e contrôle post-sortie des deux modèles (données eco2mix_tr) :
    # "dec_2026_post_release": ("2026-12-05", "2026-12-18"),
}

CAL_COLS = ["dow_local", "is_weekend", "is_holiday", "is_bridge_day"]
COV_COLS = ["temperature_nat", "radiation_nat"] + CAL_COLS
MODES = ["univar", "j1", "oracle"]


def load_merged_data() -> pd.DataFrame:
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
    df_j1 = pl.read_parquet(WEATHER_J1_PATH).sort("date_heure")
    df = df.join(df_j1, on="date_heure", how="left").sort("date_heure")

    # Audit des éventuels nulls météo J-1 sur nos fenêtres avant interpolation
    for w_name, (start_s, end_s) in WINDOWS.items():
        sub = df.filter(
            (pl.col("date_local") >= pl.date(*map(int, start_s.split("-"))))
            & (pl.col("date_local") <= pl.date(*map(int, end_s.split("-"))))
        )
        nt = sub["temperature_nat_j1"].null_count()
        nr = sub["radiation_nat_j1"].null_count()
        if nt or nr:
            print(f"[WARN] {w_name}: nulls météo J-1 -> temp={nt}, rad={nr} (fallback interpolé/réalisé)")

    df = df.with_columns([
        pl.col("temperature_nat_j1").fill_null(pl.col("temperature_nat")),
        pl.col("radiation_nat_j1").fill_null(pl.col("radiation_nat")),
    ])

    pdf = df.to_pandas()
    pdf["ts"] = pdf["date_heure"].dt.tz_convert("UTC").dt.tz_localize(None)
    return pdf.sort_values("ts").reset_index(drop=True)


def build_jobs(pdf: pd.DataFrame) -> list[dict]:
    ts_to_idx = {ts: i for i, ts in enumerate(pdf["ts"])}
    jobs = []
    for w_name, (start_s, end_s) in WINDOWS.items():
        for d in pd.date_range(start_s, end_s, freq="D"):
            origin_utc = d.tz_localize("Europe/Paris").tz_convert("UTC").tz_localize(None)
            end_idx = ts_to_idx[origin_utc]
            start_idx = end_idx - CTX_HOURS
            if start_idx < 0 or end_idx + HORIZON > len(pdf):
                raise ValueError(f"Indices hors bornes pour {w_name} / {d.date()}")
            jobs.append({
                "window": w_name,
                "forecast_date": d.date(),
                "start_idx": start_idx,
                "end_idx": end_idx,
            })
    return jobs


def make_cov_frame(ctx_pdf: pd.DataFrame, fut_pdf: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (ctx_cov, fut_cov) avec les mêmes noms de colonnes."""
    ctx_out = ctx_pdf[["ts"] + COV_COLS].copy()
    fut_out = fut_pdf[["ts"] + CAL_COLS].copy()
    if mode == "j1":
        fut_out["temperature_nat"] = fut_pdf["temperature_nat_j1"].to_numpy()
        fut_out["radiation_nat"] = fut_pdf["radiation_nat_j1"].to_numpy()
    elif mode == "oracle":
        fut_out["temperature_nat"] = fut_pdf["temperature_nat"].to_numpy()
        fut_out["radiation_nat"] = fut_pdf["radiation_nat"].to_numpy()
    fut_out = fut_out[["ts"] + COV_COLS]
    return ctx_out, fut_out


def append_records(
    records: list[dict],
    job: dict,
    fut_pdf: pd.DataFrame,
    model_name: str,
    mode: str,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> None:
    ts_arr = fut_pdf["date_heure"].to_numpy()
    y_true = fut_pdf["consommation"].to_numpy()
    rte_j1 = fut_pdf["prevision_j1"].to_numpy()
    temp_real = fut_pdf["temperature_nat"].to_numpy()
    temp_j1 = fut_pdf["temperature_nat_j1"].to_numpy()
    hour_loc = fut_pdf["hour_local"].to_numpy()

    for h in range(HORIZON):
        records.append({
            "window": job["window"],
            "forecast_date": job["forecast_date"],
            "date_heure": ts_arr[h],
            "hour_local": int(hour_loc[h]),
            "horizon_h": h + 1,
            "model": model_name,
            "mode": mode,
            "y_true": float(y_true[h]),
            "rte_j1": float(rte_j1[h]),
            "temp_real": float(temp_real[h]),
            "temp_j1": float(temp_j1[h]),
            "p10": float(p10[h]),
            "p50": float(p50[h]),
            "p90": float(p90[h]),
        })


def to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x).squeeze()


def run_benchmark() -> None:
    pdf = load_merged_data()
    jobs = build_jobs(pdf)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Benchmark : {len(jobs)} jours ({len(WINDOWS)} fenêtres) | device={device} | contexte={CTX_HOURS}h")

    records: list[dict] = []

    # 1. Baseline Naïf saisonnier J-7 (t - 168 h)
    for job in jobs:
        e = job["end_idx"]
        fut_pdf = pdf.iloc[e : e + HORIZON]
        y_j7 = pdf["consommation"].iloc[e - 168 : e - 168 + HORIZON].to_numpy()
        nans = np.full(HORIZON, np.nan)
        append_records(records, job, fut_pdf, "naive_j7", "baseline", nans, y_j7, nans)

    # 2. Mistral Timestral-209M
    from timestral import TimestralForecaster

    t0 = time.perf_counter()
    print("\nChargement Timestral-209M...")
    ts_model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=device)

    for job in tqdm(jobs, desc="Timestral-209M"):
        s, e = job["start_idx"], job["end_idx"]
        ctx_pdf = pdf.iloc[s:e]
        fut_pdf = pdf.iloc[e : e + HORIZON]
        y_ctx = ctx_pdf["consommation"].to_numpy(dtype=np.float32).reshape(1, 1, -1)

        for mode in MODES:
            with torch.inference_mode():
                if mode == "univar":
                    fc = ts_model.forecast(y_ctx, prediction_length=HORIZON)
                else:
                    ctx_cov, fut_cov = make_cov_frame(ctx_pdf, fut_pdf, mode)
                    known_cov = np.stack(
                        [
                            np.concatenate([ctx_cov[c].to_numpy(dtype=np.float32), fut_cov[c].to_numpy(dtype=np.float32)])
                            for c in COV_COLS
                        ],
                        axis=0,
                    ).reshape(1, len(COV_COLS), -1)
                    fc = ts_model.forecast(y_ctx, prediction_length=HORIZON, known_covariates=known_cov)

            append_records(
                records,
                job,
                fut_pdf,
                "timestral_209m",
                mode,
                to_numpy(fc.quantile(0.1)),
                to_numpy(fc.median),
                to_numpy(fc.quantile(0.9)),
            )
    print(f"Timestral-209M terminé en {time.perf_counter() - t0:.1f}s")
    del ts_model

    # 3. Amazon Chronos-3-small
    from chronos import Chronos3Pipeline

    t0 = time.perf_counter()
    print("\nChargement Chronos-3-small...")
    ch_pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=device)

    for job in tqdm(jobs, desc="Chronos-3-small"):
        s, e = job["start_idx"], job["end_idx"]
        ctx_pdf = pdf.iloc[s:e]
        fut_pdf = pdf.iloc[e : e + HORIZON]

        for mode in MODES:
            if mode == "univar":
                ctx_ch = ctx_pdf[["ts", "consommation"]].rename(columns={"ts": "timestamp"}).assign(id="FR")
                pred_df = ch_pipe.predict_df(
                    ctx_ch,
                    prediction_length=HORIZON,
                    quantile_levels=QUANTILES,
                    id_column="id",
                    timestamp_column="timestamp",
                    target="consommation",
                )
            else:
                ctx_cov, fut_cov = make_cov_frame(ctx_pdf, fut_pdf, mode)
                ctx_ch = ctx_cov.rename(columns={"ts": "timestamp"}).assign(
                    id="FR", consommation=ctx_pdf["consommation"].to_numpy()
                )
                fut_ch = fut_cov.rename(columns={"ts": "timestamp"}).assign(id="FR")
                pred_df = ch_pipe.predict_df(
                    ctx_ch,
                    future_df=fut_ch,
                    prediction_length=HORIZON,
                    quantile_levels=QUANTILES,
                    id_column="id",
                    timestamp_column="timestamp",
                    target="consommation",
                )

            pred_df = pred_df.sort_values("timestamp")
            append_records(
                records,
                job,
                fut_pdf,
                "chronos3_small",
                mode,
                pred_df["0.1"].to_numpy(),
                pred_df["0.5"].to_numpy(),
                pred_df["0.9"].to_numpy(),
            )
    print(f"Chronos-3-small terminé en {time.perf_counter() - t0:.1f}s")

    # Sauvegarde et tableau récapitulatif
    res = pd.DataFrame(records)
    res.to_parquet(OUT_PATH, index=False)
    print(f"\nRésultats sauvegardés dans {OUT_PATH} ({len(res)} lignes)")

    res["abs_err"] = (res["p50"] - res["y_true"]).abs()
    res["sq_err"] = (res["p50"] - res["y_true"]) ** 2
    res["ape"] = res["abs_err"] / res["y_true"] * 100
    res["in_80"] = (res["y_true"] >= res["p10"]) & (res["y_true"] <= res["p90"])

    # Ligne référence RTE (calculée une seule fois sur les mêmes créneaux)
    ref = res[res["model"] == "naive_j7"].copy()
    rte_err = (ref["rte_j1"] - ref["y_true"]).abs()
    print("\n=== Résumé global (56 jours, 4 saisons) ===")
    print(
        f"  {'rte_j1':<16} {'reference':<10} | "
        f"MAE={rte_err.mean():6.0f} MW | "
        f"RMSE={np.sqrt(((ref['rte_j1'] - ref['y_true']) ** 2).mean()):6.0f} MW | "
        f"MAPE={(rte_err / ref['y_true'] * 100).mean():5.2f}%"
    )
    summary = (
        res.groupby(["model", "mode"], as_index=False)
        .agg(mae=("abs_err", "mean"), rmse=("sq_err", lambda x: np.sqrt(x.mean())), mape=("ape", "mean"), cov80=("in_80", "mean"))
        .sort_values("mae")
    )
    for row in summary.itertuples(index=False):
        cov_str = f"{100 * row.cov80:5.1f}%" if row.model != "naive_j7" else "   n/a"
        print(f"  {row.model:<16} {row.mode:<10} | MAE={row.mae:6.0f} MW | RMSE={row.rmse:6.0f} MW | MAPE={row.mape:5.2f}% | Cov80={cov_str}")


if __name__ == "__main__":
    run_benchmark()
