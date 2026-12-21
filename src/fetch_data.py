from datetime import date, timedelta
from pathlib import Path
import polars as pl
import requests

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2024-01-01"
# Open-Meteo archive a ~2 jours de latence sur les données consolidées
END_DATE = (date.today() - timedelta(days=2)).isoformat()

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


def fetch_odre_dataset(dataset_id: str, output_path: Path) -> None:
    """Télécharge un dataset ODRÉ éCO2mix filtré au format Parquet."""
    url = f"https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{dataset_id}/exports/parquet"
    params = {
        "select": "date_heure,consommation,prevision_j1,prevision_j",
        "where": f"date_heure >= '{START_DATE}'",
        "timezone": "Europe/Paris",
    }
    print(f"Téléchargement ODRÉ : {dataset_id}...")
    resp = requests.get(url, params=params, timeout=120)
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
    df = pl.read_parquet(output_path)
    print(f"  -> Sauvegardé dans {output_path} ({df.height} lignes)")


def fetch_weather(output_path: Path) -> None:
    """Récupère température et rayonnement solaire sur 8 villes et calcule la moyenne nationale."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    city_dfs = []

    print(f"Téléchargement Open-Meteo ({START_DATE} -> {END_DATE})...")
    for city, (lat, lon) in CITIES.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": "temperature_2m,shortwave_radiation",
            "timezone": "Europe/Paris",
        }
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]

        df_city = pl.DataFrame({
            "date_heure": hourly["time"],
            f"temp_{city}": hourly["temperature_2m"],
            f"rad_{city}": hourly["shortwave_radiation"],
        }).with_columns(pl.col("date_heure").str.to_datetime("%Y-%m-%dT%H:%M"))

        city_dfs.append(df_city)

    # Jointure de toutes les villes sur date_heure
    df_all = city_dfs[0]
    for df_city in city_dfs[1:]:
        df_all = df_all.join(df_city, on="date_heure", how="inner")

    temp_cols = [f"temp_{c}" for c in CITIES]
    rad_cols = [f"rad_{c}" for c in CITIES]

    df_national = df_all.with_columns([
        pl.mean_horizontal(temp_cols).alias("temperature_nat"),
        pl.mean_horizontal(rad_cols).alias("radiation_nat"),
    ]).select(["date_heure", "temperature_nat", "radiation_nat"])

    df_national.write_parquet(output_path)
    print(f"  -> Sauvegardé dans {output_path} ({df_national.height} lignes)")


if __name__ == "__main__":
    fetch_odre_dataset("eco2mix-national-cons-def", RAW_DIR / "eco2mix_cons_def.parquet")
    fetch_odre_dataset("eco2mix-national-tr", RAW_DIR / "eco2mix_tr.parquet")
    fetch_weather(RAW_DIR / "weather_france.parquet")
    print("Terminé.")
