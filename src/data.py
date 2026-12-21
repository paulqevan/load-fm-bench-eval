"""Télécharge les données et construit data/processed/dataset.parquet (pas horaire, UTC).

Sources (open data) :
  - ODRÉ / éCO2mix : consommation France et prévision J-1 de RTE
  - Open-Meteo : météo ECMWF, moyenne de 8 grandes villes
      * passé  : météo ECMWF archivée (colonnes temp, rad)
      * futur  : run ECMWF de J-1 00h UTC, le dernier disponible à J-1 midi
                 (une prévision par jour testé, dans weather_forecast.parquet)
"""
import time
from pathlib import Path

import holidays
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
TZ = "Europe/Paris"
START = "2025-06-01"

# Les deux périodes testées (jours prévus, bornes incluses)
PERIODS = {
    "canicule": ("2026-06-17", "2026-06-30"),
    "decembre": ("2026-12-01", "2026-12-20"),
}

CITIES = {
    "paris": (48.8566, 2.3522), "lyon": (45.7640, 4.8357),
    "marseille": (43.2965, 5.3698), "lille": (50.6292, 3.0573),
    "bordeaux": (44.8378, -0.5792), "strasbourg": (48.5734, 7.7521),
    "nantes": (47.2184, -1.5536), "toulouse": (43.6047, 1.4442),
}


def get(url: str, params: dict) -> requests.Response:
    for attempt in range(5):
        resp = requests.get(url, params=params, timeout=120)
        if resp.status_code != 429:
            break
        time.sleep(15 * (attempt + 1))
    resp.raise_for_status()
    return resp


def fetch_consumption() -> pd.DataFrame:
    """Consolidé tant qu'il existe, temps réel ensuite (colonne `source`)."""
    parts = []
    for source, dataset in [("consolide", "eco2mix-national-cons-def"), ("temps_reel", "eco2mix-national-tr")]:
        path = RAW / f"{dataset}.parquet"
        path.write_bytes(get(
            f"https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{dataset}/exports/parquet",
            {"select": "date_heure,consommation,prevision_j1", "where": f"date_heure >= '{START}'"},
        ).content)
        df = pd.read_parquet(path).dropna(subset=["consommation"])
        df["ts"] = pd.to_datetime(df["date_heure"], utc=True).dt.floor("h")
        df = df.groupby("ts")[["consommation", "prevision_j1"]].mean().astype(float)
        parts.append(df.assign(source=source))
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="first")].sort_index()


def fetch_weather(url: str, **params) -> pd.DataFrame:
    """Température et rayonnement moyens sur les 8 villes, index UTC."""
    payload = get(url, {
        "latitude": ",".join(str(lat) for lat, _ in CITIES.values()),
        "longitude": ",".join(str(lon) for _, lon in CITIES.values()),
        "hourly": "temperature_2m,shortwave_radiation",
        "models": "ecmwf_ifs", "timezone": "GMT", **params,
    }).json()
    cities = [pd.DataFrame(c["hourly"]).set_index("time") for c in payload]
    mean = sum(cities) / len(cities)
    mean.index = pd.to_datetime(mean.index, utc=True).rename("ts")
    return mean.rename(columns={"temperature_2m": "temp", "shortwave_radiation": "rad"})


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    conso = fetch_consumption()
    last_day = conso.index.max().tz_convert(TZ).strftime("%Y-%m-%d")
    weather = fetch_weather("https://historical-forecast-api.open-meteo.com/v1/forecast",
                            start_date=START, end_date=last_day)

    grid = pd.date_range(conso.index.min(), conso.index.max(), freq="h", name="ts")
    df = conso.reindex(grid).join(weather)
    local = df.index.tz_convert(TZ)
    off = holidays.France(years=range(2025, 2028))
    df["jour_semaine"] = local.day_of_week
    df["ferie"] = [int(d in off) for d in local.date]
    print(f"{df.index.min()} -> {df.index.max()} | manquants :\n{df.isna().sum()}")
    df.to_parquet(PROCESSED / "dataset.parquet")

    runs = []
    for start, end in PERIODS.values():
        for day in pd.date_range(start, end):
            run = day - pd.Timedelta(days=1)
            fc = fetch_weather("https://single-runs-api.open-meteo.com/v1/forecast",
                               run=run.strftime("%Y-%m-%dT00:00"), forecast_days=3)
            runs.append(fc.assign(jour=day).reset_index())
            time.sleep(1)
    runs = pd.concat(runs)
    print(f"Prévisions météo : {runs['jour'].nunique()} jours, {int(runs.isna().sum().sum())} manquants")
    runs.to_parquet(PROCESSED / "weather_forecast.parquet")


if __name__ == "__main__":
    main()
