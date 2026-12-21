"""Télécharge les données et construit les jeux de data/processed/ (index UTC).

  dataset.parquet            France, pas horaire
  dataset_15min.parquet      France, pas 15 min (n'existe que depuis nov. 2026)
  dataset_<secteur>.parquet  agriculture, industrie, tertiaire, pas horaire

Sources (open data) :
  - ODRÉ / éCO2mix : consommation France et prévision J-1 de RTE
  - Enedis open data : consommation par secteur des sites > 36 kVA, France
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
PERIODS_SECTEURS = {"ete": ("2026-06-15", "2026-08-31")}  # canicule + fermetures d'août
SECTEURS = {"agriculture": "S1: Agriculture", "industrie": "S2: Industrie", "tertiaire": "S3: Tertiaire"}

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


def fetch_secteur(secteur: str) -> pd.DataFrame:
    """Puissance moyenne horaire (MW) d'un secteur : total 36-250 kVA + total > 250 kVA."""
    url = "https://opendata.enedis.fr/data-fair/api/v1/datasets/conso-sup36/lines"
    params = {
        "size": 10000, "sort": "horodate",
        "select": "horodate,total_energie_soutiree_wh",
        "qs": f'secteur_activite:"{SECTEURS[secteur]}" AND horodate:[{START} TO *] AND '
              '(plage_de_puissance_souscrite:"P3: Total ]36-250] kVA" OR plage_de_puissance_souscrite:"P7: Total > 250 kVA")',
    }
    rows = []
    while url:
        page = get(url, params).json()
        rows += page["results"]
        url, params = page.get("next"), None  # `next` contient déjà les paramètres
    df = pd.DataFrame(rows)
    ts = pd.to_datetime(df["horodate"], utc=True)
    demi_h = df["total_energie_soutiree_wh"].groupby(ts).sum() / 1e6 * 2  # Wh par demi-heure -> MW
    n = df.groupby(ts).size()
    assert n.nunique() == 1, f"{secteur} : segments manquants à certaines heures\n{n.value_counts()}"
    return demi_h.resample("h").mean().rename("consommation").rename_axis("ts").to_frame()


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    local, off = df.index.tz_convert(TZ), holidays.France(years=range(2025, 2028))
    return df.assign(jour_semaine=local.day_of_week, ferie=[int(d in off) for d in local.date])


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
    payload = payload if isinstance(payload, list) else [payload]  # un seul point = pas de liste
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
    df = add_calendar(conso.reindex(grid).join(weather))
    print(f"France : {df.index.min()} -> {df.index.max()} | manquants :\n{df.isna().sum()}")
    df.to_parquet(PROCESSED / "dataset.parquet")

    tr = pd.read_parquet(RAW / "eco2mix-national-tr.parquet").dropna(subset=["consommation"])
    tr = tr.set_index(pd.to_datetime(tr["date_heure"], utc=True).rename("ts"))[["consommation", "prevision_j1"]]
    tr = tr.sort_index().astype(float).asfreq("15min")
    fine = weather.resample("15min").interpolate()
    add_calendar(tr.join(fine)).to_parquet(PROCESSED / "dataset_15min.parquet")

    for secteur in SECTEURS:
        df = fetch_secteur(secteur)
        df = add_calendar(df.asfreq("h").join(weather))
        print(f"{secteur} : {df.index.min()} -> {df.index.max()} | {df['consommation'].isna().sum()} manquants")
        df.to_parquet(PROCESSED / f"dataset_{secteur}.parquet")

    path = PROCESSED / "weather_forecast.parquet"
    runs = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["jour"])  # déjà téléchargés
    days = {d for p in (PERIODS, PERIODS_SECTEURS) for start, end in p.values() for d in pd.date_range(start, end)}
    new = [runs] if len(runs) else []
    for day in sorted(days - set(runs["jour"])):
        run = day - pd.Timedelta(days=1)
        fc = fetch_weather("https://single-runs-api.open-meteo.com/v1/forecast",
                           run=run.strftime("%Y-%m-%dT00:00"), forecast_days=3)
        new.append(fc.assign(jour=day).reset_index())
        time.sleep(0.5)
    runs = pd.concat(new)
    print(f"Prévisions météo : {runs['jour'].nunique()} jours, {int(runs.isna().sum().sum())} manquants")
    runs.to_parquet(path)


if __name__ == "__main__":
    main()
