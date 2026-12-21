from datetime import date, timedelta
from pathlib import Path
import time
import polars as pl
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "gfs_seamless"  # Alternative 9 km Europe : "ecmwf_ifs"
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

WINDOWS = {
    "hiver_froid": ("2025-12-30", "2026-01-12"),
    "printemps_pont": ("2025-05-06", "2025-05-19"),
    "ete_canicule": ("2026-06-17", "2026-06-30"),
    "automne_dst": ("2026-10-19", "2026-11-01"),
    # Décommente si tu actives la 5e fenêtre dans benchmark.py :
    # "dec_2026_post_release": ("2026-12-05", "2026-12-18"),
}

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


def fetch_window(session: requests.Session, name: str, start_s: str, end_s: str) -> pl.DataFrame:
    start_pad = (date.fromisoformat(start_s) - timedelta(days=1)).isoformat()
    end_pad = (date.fromisoformat(end_s) + timedelta(days=1)).isoformat()

    params = {
        "latitude": ",".join(str(lat) for lat, _ in CITIES.values()),
        "longitude": ",".join(str(lon) for _, lon in CITIES.values()),
        "models": MODEL,
        "start_date": start_pad,
        "end_date": end_pad,
        "hourly": "temperature_2m_previous_day1,shortwave_radiation_previous_day1",
        "timezone": "GMT",
    }

    last_err = None
    for attempt in range(1, 5):
        try:
            print(f"[{name}] {start_pad} -> {end_pad} ({MODEL}, essai {attempt}/4)...")
            resp = session.get(URL, params=params, timeout=(15, 60))
            if resp.status_code == 429:
                wait_s = 12 * attempt
                print(f"  -> HTTP 429 ({resp.text[:120]}), attente {wait_s}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.RequestException as err:
            last_err = err
            wait_s = 6 * attempt
            print(f"  -> Échec ({err}), attente {wait_s}s...")
            time.sleep(wait_s)
    else:
        raise RuntimeError(f"Impossible de récupérer {name} après 4 essais") from last_err

    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(CITIES):
        raise ValueError(f"Attendu {len(CITIES)} villes, reçu {len(items)}")

    city_dfs = []
    for city, item in zip(CITIES.keys(), items):
        hourly = item["hourly"]
        df_c = pl.DataFrame({
            "date_heure": hourly["time"],
            f"temp_j1_{city}": hourly["temperature_2m_previous_day1"],
            f"rad_j1_{city}": hourly["shortwave_radiation_previous_day1"],
        }).with_columns([
            pl.col("date_heure")
            .str.to_datetime("%Y-%m-%dT%H:%M")
            .dt.replace_time_zone("UTC")
            .dt.cast_time_unit("us"),
            pl.col(f"temp_j1_{city}").cast(pl.Float64, strict=False),
            pl.col(f"rad_j1_{city}").cast(pl.Float64, strict=False),
        ])
        city_dfs.append(df_c)

    df_all = city_dfs[0]
    for df_c in city_dfs[1:]:
        df_all = df_all.join(df_c, on="date_heure", how="inner")

    temp_cols = [f"temp_j1_{c}" for c in CITIES]
    rad_cols = [f"rad_j1_{c}" for c in CITIES]

    return df_all.with_columns([
        pl.mean_horizontal(temp_cols).alias("temperature_nat_j1"),
        pl.mean_horizontal(rad_cols).alias("radiation_nat_j1"),
    ]).select(["date_heure", "temperature_nat_j1", "radiation_nat_j1"])


def fetch_weather_j1(output_path: Path) -> None:
    dfs = []
    with requests.Session() as session:
        for i, (name, (start_s, end_s)) in enumerate(WINDOWS.items()):
            if i > 0:
                time.sleep(3)
            df_w = fetch_window(session, name, start_s, end_s)
            print(
                f"  -> {df_w.height} lignes | nulls temp={df_w['temperature_nat_j1'].null_count()}, "
                f"rad={df_w['radiation_nat_j1'].null_count()}"
            )
            dfs.append(df_w)

    df_nat = (
        pl.concat(dfs, how="vertical")
        .unique(subset=["date_heure"])
        .sort("date_heure")
    )
    df_nat.write_parquet(output_path)
    print(f"\nSauvegardé : {output_path} ({df_nat.height} lignes)")


if __name__ == "__main__":
    fetch_weather_j1(RAW_DIR / "weather_france_j1.parquet")