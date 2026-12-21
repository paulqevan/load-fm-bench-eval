"""Prévision J-1 : modèles de fondation (zero-shot) vs RTE et vs LightGBM (entraîné).

Protocole, identique pour tous les modèles :
  - on se place à J-1 midi et on prévoit 36 h ; seules les 24 h du jour J sont notées
  - modèles de fondation : 85 jours de contexte (28 au pas 15 min), aucun entraînement
  - LightGBM : entraîné sur tout l'historique disponible, réentraîné chaque semaine
  - "meteo" ajoute température, rayonnement (prévus par ECMWF à J-1), jour et férié

Usage : python src/benchmark.py chronos|timestral|timesfm|lightgbm [--cas industrie] [--contexte 672]
        python src/benchmark.py scores [--cas industrie]
"""
import argparse
import os

import numpy as np
import pandas as pd

import lgbm
from data import PERIODS, PERIODS_SECTEURS, PROCESSED, SECTEURS, TZ

# cas : (fichier, périodes, pas par heure, contexte en pas)
CAS = {
    "france": ("dataset", PERIODS, 1, 2048),
    "france_15min": ("dataset_15min", {"decembre": PERIODS["decembre"]}, 4, 28 * 96),
    **{s: (f"dataset_{s}", PERIODS_SECTEURS, 1, 2048) for s in SECTEURS},
}
COVS = ["temp", "rad", "jour_semaine", "ferie"]


def load(cas: str = "france") -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / f"{CAS[cas][0]}.parquet")
    cols = [c for c in ("consommation", "prevision_j1") if c in df]
    df[cols] = df[cols].interpolate(limit_area="inside")  # rares trous (passage à l'heure d'hiver)
    return df


def make_jobs(df: pd.DataFrame, cas: str, context: int) -> list[dict]:
    """Un job par jour : passé jusqu'à J-1 midi, futur avec la météo *prévue*."""
    _, periods, sph, _ = CAS[cas]
    horizon = 36 * sph
    runs = pd.read_parquet(PROCESSED / "weather_forecast.parquet").set_index("ts")
    jobs = []
    for period, (start, end) in periods.items():
        for day in pd.date_range(start, end):
            cutoff = (day - pd.Timedelta(hours=12)).tz_localize(TZ).tz_convert("UTC")
            i = df.index.get_loc(cutoff)
            past, future = df.iloc[max(0, i - context):i], df.iloc[i:i + horizon][COVS].copy()
            run = runs.loc[runs["jour"] == day, ["temp", "rad"]]
            future[["temp", "rad"]] = run.reindex(run.index.union(future.index)).interpolate().loc[future.index]
            assert not past[COVS + ["consommation"]].isna().any().any()
            assert len(future) == horizon and not future.isna().any().any()
            jobs.append({"periode": period, "jour": day, "past": past, "future": future})
    return jobs


# --- Chaque modèle renvoie un tableau (jours, pas de temps, [p10, p50, p90]) ---

def run_chronos(jobs, meteo):
    horizon = len(jobs[0]["future"])
    from chronos import Chronos3Pipeline
    pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")
    cols = COVS if meteo else []
    past = pd.concat([j["past"][["consommation", *cols]].reset_index().assign(id=i) for i, j in enumerate(jobs)])
    future = pd.concat([j["future"][cols].reset_index().assign(id=i) for i, j in enumerate(jobs)])
    for d in (past, future):
        d["ts"] = d["ts"].dt.tz_localize(None)
    out = pipe.predict_df(past, future_df=future if meteo else None, prediction_length=horizon,
                          quantile_levels=[0.1, 0.5, 0.9], id_column="id", timestamp_column="ts",
                          target="consommation", batch_size=8,
                          cross_learning=False)  # sinon un jour testé "voit" le réalisé des autres
    return out.sort_values(["id", "ts"])[["0.1", "0.5", "0.9"]].to_numpy().reshape(len(jobs), horizon, 3)


def run_timestral(jobs, meteo):
    from timestral import TimestralForecaster
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu")
    out = []
    for j in jobs:
        y = j["past"]["consommation"].to_numpy(np.float32)[None, None]
        cov = pd.concat([j["past"][COVS], j["future"]]).to_numpy(np.float32).T[None] if meteo else None
        fc = model.forecast(y, prediction_length=len(j["future"]), known_covariates=cov)
        out.append(np.stack([np.asarray(fc.quantile(q)).squeeze() for q in (0.1, 0.5, 0.9)], axis=-1))
    return np.stack(out)


def run_timesfm(jobs, meteo):
    import torch
    from transformers import TimesFm2_5ModelForPrediction
    model = TimesFm2_5ModelForPrediction.from_pretrained("google/timesfm-2.5-200m-transformers").float().eval()
    out = []
    for j in jobs:
        y = torch.tensor(j["past"]["consommation"].to_numpy(np.float32))
        with torch.no_grad():
            q = model(past_values=[y], forecast_context_len=len(y)).full_predictions[0, :len(j["future"])]
        out.append(q[:, [1, 5, 9]].numpy())  # colonne 0 = moyenne, puis déciles 1 à 9
    return np.stack(out)


MODELS = {  # clé : (fonction, nom, accepte la météo)
    "chronos": (run_chronos, "Chronos-3", True),
    "timestral": (run_timestral, "Timestral", True),
    "timesfm": (run_timesfm, "TimesFM 2.5", False),
    "lightgbm": (lgbm.run, "LightGBM", True),
}


def pred_path(cas, key, context):
    return PROCESSED / f"pred_{cas}_{key}_{context}.parquet"


def run(key: str, cas: str, context: int, avec_sans_meteo: bool) -> None:
    fn, name, accepts_meteo = MODELS[key]
    entraine = key == "lightgbm"
    if not entraine:
        import torch
        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() // 2)))
    sph = CAS[cas][2]
    jobs = make_jobs(load(cas), cas, 10**9 if entraine else context)
    modes = [True] if entraine or not avec_sans_meteo else [False, True]
    parts = []
    for meteo in (modes if accepts_meteo else [False]):
        for j, p in zip(jobs, fn(jobs, meteo)):
            parts.append(pd.DataFrame(p[12 * sph:], columns=["p10", "p50", "p90"], index=j["future"].index[12 * sph:])
                         .assign(periode=j["periode"], jour=j["jour"], modele=name + (" + météo" if meteo else "")))
        print(cas, name, "avec météo" if meteo else "sans météo", "ok", flush=True)
    pd.concat(parts).to_parquet(pred_path(cas, key, context))


# --- Références et scores ---

def references(df: pd.DataFrame, cas: str) -> pd.DataFrame:
    """RTE J-1, RTE biais corrigé et naïf J-7.

    "RTE biais corrigé" retire le biais moyen de RTE par heure sur J-29 à J-2. Le réalisé consolidé
    (avant nov. 2026) est ré-estimé après coup : même la prévision infra-journalière de RTE le
    sous-estime d'environ 1,4 GW. Les modèles apprennent ce niveau dans leur contexte, pas RTE.
    """
    _, periods, sph, _ = CAS[cas]
    ref = {"Naïf (J-7)": df["consommation"].shift(168 * sph)}
    if "prevision_j1" in df:
        err = df["prevision_j1"] - df["consommation"]
        lags = pd.concat([err.shift(24 * sph * d) for d in range(2, 30)], axis=1)
        ref |= {"RTE J-1": df["prevision_j1"], "RTE J-1 (biais corrigé)": df["prevision_j1"] - lags.mean(axis=1)}
    local_day = df.index.tz_convert(TZ).tz_localize(None).normalize()
    parts = []
    for period, (start, end) in periods.items():
        mask = (local_day >= start) & (local_day <= end)
        for name, s in ref.items():
            parts.append(pd.DataFrame({"p50": s[mask], "periode": period, "jour": local_day[mask], "modele": name}))
    return pd.concat(parts)


def results(cas: str = "france", context: int | None = None) -> pd.DataFrame:
    df = load(cas)
    paths = [pred_path(cas, k, context or CAS[cas][3]) for k in MODELS]
    res = pd.concat([references(df, cas), *(pd.read_parquet(p) for p in paths if p.exists())])
    res["reel"] = df["consommation"].reindex(res.index)
    res["err"] = res["p50"] - res["reel"]
    return res


def scores(res: pd.DataFrame) -> pd.DataFrame:
    res = res.assign(ae=res["err"].abs(), ape=100 * res["err"].abs() / res["reel"],
                     cov=((res["reel"] >= res["p10"]) & (res["reel"] <= res["p90"])).where(res["p10"].notna()).astype(float) * 100)
    out = res.groupby(["periode", "modele"]).agg(
        MAE_MW=("ae", "mean"), MAPE=("ape", "mean"), biais_MW=("err", "mean"), couverture_80=("cov", "mean"), n=("ae", "size"))
    return out.sort_values(["periode", "MAE_MW"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=[*MODELS, "scores"])
    ap.add_argument("--cas", choices=CAS, default="france")
    ap.add_argument("--contexte", type=int, help="en pas de temps (défaut : 85 jours, ou 28 au pas 15 min)")
    ap.add_argument("--meteo-seule", action="store_true", help="ne pas refaire la variante sans météo")
    a = ap.parse_args()
    context = a.contexte or CAS[a.cas][3]
    if a.action == "scores":
        table = scores(results(a.cas, context)).round({"MAE_MW": 0, "MAPE": 2, "biais_MW": 0, "couverture_80": 0})
        print(table.to_string())
        table.to_csv(PROCESSED / f"scores_{a.cas}_{context}.csv")
    else:
        run(a.action, a.cas, context, not a.meteo_seule)
