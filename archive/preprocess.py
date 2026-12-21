from datetime import timedelta
from pathlib import Path
import holidays
import polars as pl

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def to_utc(
    df: pl.DataFrame, col: str = "date_heure", naive_tz: str = "Europe/Paris"
) -> pl.DataFrame:
    """Normalise la colonne temporelle en Datetime[us, UTC] en gérant le DST."""
    dtype = df.schema[col]
    if not isinstance(dtype, pl.Datetime):
        raise TypeError(f"Colonne '{col}' attendue en Datetime, reçu : {dtype}")

    if dtype.time_zone is not None:
        return df.with_columns(
            pl.col(col).dt.convert_time_zone("UTC").dt.cast_time_unit("us")
        )

    # Cas naïf : le passage à l'heure d'hiver duplique 02:00 (CEST puis CET)
    return (
        df.with_columns(
            pl.when(pl.int_range(pl.len()).over(col) == 0)
            .then(pl.lit("earliest"))
            .otherwise(pl.lit("latest"))
            .alias("_ambig")
        )
        .with_columns(
            pl.col(col)
            .dt.replace_time_zone(
                naive_tz,
                ambiguous=pl.col("_ambig"),
                non_existent="null",
            )
            .dt.convert_time_zone("UTC")
            .dt.cast_time_unit("us")
        )
        .drop("_ambig")
        .drop_nulls(subset=[col])
    )


def load_eco2mix_hourly(path: Path, priority: int) -> pl.DataFrame:
    """Charge un fichier éCO2mix brut, normalise en UTC et agrège au pas horaire."""
    df = pl.read_parquet(path)
    print(f"[{path.name}] schéma date_heure={df.schema['date_heure']}, lignes={df.height}")

    df = to_utc(df, "date_heure")
    return (
        df.with_columns([
            pl.col("date_heure").dt.truncate("1h"),
            pl.col("consommation").cast(pl.Float64),
            pl.col("prevision_j1").cast(pl.Float64),
            pl.col("prevision_j").cast(pl.Float64),
        ])
        .group_by("date_heure")
        .agg([
            pl.col("consommation").mean(),
            pl.col("prevision_j1").mean(),
            pl.col("prevision_j").mean(),
        ])
        .with_columns(pl.lit(priority).alias("_priority"))
    )


def build_dataset() -> None:
    # 1. Consommation & prévisions RTE (priorité à cons_def sur le chevauchement)
    df_def = load_eco2mix_hourly(RAW_DIR / "eco2mix_cons_def.parquet", priority=0)
    df_tr = load_eco2mix_hourly(RAW_DIR / "eco2mix_tr.parquet", priority=1)

    df_elec = (
        pl.concat([df_def, df_tr], how="vertical")
        .sort(["date_heure", "_priority"])
        .group_by("date_heure", maintain_order=True)
        .agg([
            pl.col("consommation").drop_nulls().first().alias("consommation"),
            pl.col("prevision_j1").drop_nulls().first().alias("prevision_j1"),
            pl.col("prevision_j").drop_nulls().first().alias("prevision_j"),
        ])
    )

    # 2. Météo nationale
    df_weather_raw = pl.read_parquet(RAW_DIR / "weather_france.parquet")
    print(
        f"[weather_france.parquet] schéma date_heure={df_weather_raw.schema['date_heure']}, "
        f"lignes={df_weather_raw.height}"
    )
    df_weather = (
        to_utc(df_weather_raw, "date_heure")
        .group_by("date_heure")
        .agg([
            pl.col("temperature_nat").cast(pl.Float64).mean(),
            pl.col("radiation_nat").cast(pl.Float64).mean(),
        ])
    )

    # 3. Grille UTC continue sur la plage couverte à la fois par éCO2mix et Open-Meteo
    start_utc = max(df_elec["date_heure"].min(), df_weather["date_heure"].min())
    end_utc = min(df_elec["date_heure"].max(), df_weather["date_heure"].max())

    grid = pl.DataFrame({
        "date_heure": pl.datetime_range(
            start_utc, end_utc, interval="1h", time_zone="UTC", eager=True
        ).dt.cast_time_unit("us")
    })

    df = (
        grid.join(df_elec, on="date_heure", how="left")
        .join(df_weather, on="date_heure", how="left")
        .sort("date_heure")
    )

    # 4. Variables calendaires en heure locale Europe/Paris
    years = list(range(start_utc.year, end_utc.year + 1))
    fr_holidays = set(holidays.France(years=years).keys())
    bridge_days = (
        {d + timedelta(days=1) for d in fr_holidays if d.weekday() == 3}  # vendredi post-jeudi férié
        | {d - timedelta(days=1) for d in fr_holidays if d.weekday() == 1}  # lundi pré-mardi férié
    ) - fr_holidays

    df = df.with_columns(
        pl.col("date_heure").dt.convert_time_zone("Europe/Paris").alias("_local_dt")
    ).with_columns([
        pl.col("_local_dt").dt.date().alias("date_local"),
        pl.col("_local_dt").dt.hour().cast(pl.Int8).alias("hour_local"),
        pl.col("_local_dt").dt.weekday().cast(pl.Int8).alias("dow_local"),  # 1=lun .. 7=dim
        pl.col("_local_dt").dt.month().cast(pl.Int8).alias("month_local"),
    ]).with_columns([
        (pl.col("dow_local") >= 6).cast(pl.Int8).alias("is_weekend"),
        pl.col("date_local").is_in(list(fr_holidays)).cast(pl.Int8).alias("is_holiday"),
        pl.col("date_local").is_in(list(bridge_days)).cast(pl.Int8).alias("is_bridge_day"),
    ]).drop("_local_dt")

    # Interpolation linéaire uniquement sur d'éventuels trous isolés de météo/conso
    out_path = PROCESSED_DIR / "dataset_hourly.parquet"
    df.write_parquet(out_path)

    # Diagnostic qualité
    print(f"\nDataset écrit : {out_path}")
    print(f"Plage UTC     : {df['date_heure'].min()} -> {df['date_heure'].max()}")
    print(f"Lignes        : {df.height} (attendu grille continue : {grid.height})")
    print("Valeurs manquantes :")
    for col in ["consommation", "prevision_j1", "prevision_j", "temperature_nat", "radiation_nat"]:
        n_null = df[col].null_count()
        print(f"  - {col:<16}: {n_null} ({100 * n_null / df.height:.2f}%)")


if __name__ == "__main__":
    build_dataset()
