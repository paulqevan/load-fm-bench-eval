"""Alerte de dépassement de puissance pour n'importe quel site, à partir d'un CSV.

    python src/alerte.py site.csv --seuil 12 --lat 48.58 --lon 7.75 --jour 2026-06-24

CSV attendu : 2 colonnes (horodatage, puissance), pas régulier de 15, 30 ou 60 min, au moins
4 semaines jusqu'à la veille du jour prévu à midi. Sans fuseau horaire = heure de Paris.
Sortie : un message, et un CSV (p10, p50, p90, probabilité de dépassement à chaque pas).

    python src/alerte.py --evaluer industrie     # les probabilités sont-elles fiables ?
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import CAS, COVS, load, make_jobs
from data import PROCESSED, TZ, add_calendar, fetch_weather

ALERTE, VIGILANCE = 0.7, 0.3  # probabilité que le pic du jour dépasse le seuil
LEVELS = [0.01, *np.round(np.arange(0.05, 1, 0.05), 2).tolist(), 0.99]


def load_model():
    import torch
    from chronos import Chronos3Pipeline
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() // 2)))
    return Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")


def predict(model, jobs, **kwargs) -> np.ndarray:
    """Quantiles LEVELS, forme (jours, pas, niveaux) ; avec aggregation="max" : (jours, 1, niveaux)."""
    past = pd.concat([j["past"][["consommation", *COVS]].reset_index(names="ts").assign(id=i) for i, j in enumerate(jobs)])
    future = pd.concat([j["future"].reset_index(names="ts").assign(id=i) for i, j in enumerate(jobs)])
    for d in (past, future):
        d["ts"] = d["ts"].dt.tz_localize(None)
    out = model.predict_df(past, future_df=future, prediction_length=len(jobs[0]["future"]), quantile_levels=LEVELS,
                           id_column="id", timestamp_column="ts", target="consommation",
                           batch_size=8, cross_learning=False, **kwargs)
    return out.sort_values(["id", "ts"])[[str(q) for q in LEVELS]].to_numpy().reshape(len(jobs), -1, len(LEVELS))


def proba_above(quantiles: np.ndarray, seuil: float) -> np.ndarray:
    """P(valeur > seuil), par interpolation entre quantiles (bornée à 1 % - 99 %)."""
    flat = quantiles.reshape(-1, len(LEVELS))
    return np.array([1 - np.interp(seuil, q, LEVELS) for q in flat]).reshape(quantiles.shape[:-1])


def predict_max(model, jobs) -> np.ndarray:
    """Quantiles du maximum du jour J. Ce n'est pas le max des quantiles heure par heure."""
    n = len(jobs[0]["future"])
    return predict(model, jobs, aggregation="max", aggregation_indices=list(range(n // 3, n)))[:, 0]


def job_from_csv(path: str, lat: float, lon: float, jour: str | None) -> dict:
    raw = pd.read_csv(path, sep=None, engine="python")
    ts = pd.to_datetime(raw.iloc[:, 0])
    ts = ts.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT") if ts.dt.tz is None else ts
    y = pd.Series(raw.iloc[:, 1].to_numpy(float), index=pd.DatetimeIndex(ts.dt.tz_convert("UTC"))).sort_index()
    y = y[y.index.notna()]
    step = y.index.to_series().diff().mode()[0]
    y = y[~y.index.duplicated()].asfreq(step)
    if y.isna().mean() > 0.05:
        raise SystemExit(f"Trop de valeurs manquantes ({y.isna().mean():.0%}).")
    y = y.interpolate(limit_area="inside")

    day = pd.Timestamp(jour) if jour else y.index[-1].tz_convert(TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    cutoff = (day - pd.Timedelta(hours=12)).tz_localize(TZ).tz_convert("UTC")
    past = y[y.index < cutoff].iloc[-2048 * max(1, round(pd.Timedelta("1h") / step / 2)):]
    if len(past) == 0 or past.index[-1] < cutoff - step:
        raise SystemExit(f"Il manque des données avant {cutoff.tz_convert(TZ):%d/%m/%Y %H:%M}.")
    if past.index[-1] - past.index[0] < pd.Timedelta(days=27):
        raise SystemExit("Il faut au moins 4 semaines d'historique.")

    # Météo du site : archivée pour le passé, run ECMWF de la veille 00h UTC pour le futur
    where = {"latitude": lat, "longitude": lon}
    archive = fetch_weather("https://historical-forecast-api.open-meteo.com/v1/forecast", **where,
                            start_date=f"{past.index[0]:%Y-%m-%d}", end_date=f"{cutoff:%Y-%m-%d}")
    run = fetch_weather("https://single-runs-api.open-meteo.com/v1/forecast", **where,
                        run=f"{day - pd.Timedelta(days=1):%Y-%m-%dT00:00}", forecast_days=3)
    fin = (day + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    future_index = pd.date_range(cutoff, fin, freq=step, inclusive="left")

    def at(weather, index):
        return weather.reindex(weather.index.union(index)).interpolate().loc[index]

    past = add_calendar(past.to_frame("consommation").join(at(archive, past.index)))
    future = add_calendar(at(run, future_index))[COVS]
    return {"jour": day, "past": past, "future": future}


def alert(job: dict, seuil: float, sortie: Path) -> None:
    model = load_model()
    n = len(job["future"])
    q = predict(model, [job])[0]
    out = pd.DataFrame({f"p{int(p * 100)}": q[:, LEVELS.index(p)] for p in (0.1, 0.5, 0.9)},
                       index=job["future"].index.tz_convert(TZ).rename("horodatage"))
    out["proba_depassement"] = proba_above(q, seuil)
    out = out.iloc[-round(n * 2 / 3):]
    p_max = float(proba_above(predict_max(model, [job]), seuil)[0])
    out.round(3).to_csv(sortie)

    niveau = "ALERTE" if p_max >= ALERTE else "VIGILANCE" if p_max >= VIGILANCE else "OK"
    print(f"[{niveau}] {job['jour']:%d/%m/%Y} : probabilité de {p_max:.0%} de dépasser {seuil:g} au moins une fois.")
    pic = out["p50"].idxmax()
    d = 0 if out["p50"].max() >= 1000 else 2
    p50, p10, p90 = (f"{out.loc[pic, c]:,.{d}f}".replace(",", " ").replace(".", ",") for c in ("p50", "p10", "p90"))
    print(f"Pic attendu vers {pic:%H:%M} : {p50} (intervalle 80 % : {p10} à {p90}).")
    risque = out.index[out["proba_depassement"] >= 0.5]
    if len(risque):
        print(f"Créneaux où le dépassement est plus probable que non : entre {risque[0]:%H:%M} et {risque[-1] + (out.index[1] - out.index[0]):%H:%M}.")
    print(f"Détail : {sortie}")


def evaluate(cas: str) -> None:
    """Seuil = 80e centile des pics journaliers des 85 jours précédents ; compare proba et réalité."""
    df = load(cas)
    jobs = make_jobs(df, cas, CAS[cas][3])
    q = predict_max(load_model(), jobs)
    rows = []
    for j, qj in zip(jobs, q):
        pics = j["past"]["consommation"].groupby(j["past"].index.tz_convert(TZ).date).max()
        seuil = pics.quantile(0.8)
        reel = df["consommation"].reindex(j["future"].index[len(j["future"]) // 3:]).max()
        rows.append({"jour": j["jour"], "seuil": seuil, "pic_reel": reel, "pic_p50": qj[LEVELS.index(0.5)],
                     "proba": proba_above(qj[None], seuil)[0], "depasse": reel > seuil, "frequence_passee": (pics > seuil).mean()})
    r = pd.DataFrame(rows)
    r.to_parquet(PROCESSED / f"alertes_{cas}.parquet")
    print_evaluation(cas, r)


def print_evaluation(cas: str, r: pd.DataFrame) -> None:
    a = r["proba"] >= ALERTE
    print(f"{cas} : {len(r)} jours, {r['depasse'].sum()} dépassements réels")
    print(f"  alertes (proba >= {ALERTE:.0%}) : {(a & r['depasse']).sum()} justes, {(a & ~r['depasse']).sum()} fausses, {(~a & r['depasse']).sum()} manquées")
    brier, ref = ((r["proba"] - r["depasse"]) ** 2).mean(), ((r["frequence_passee"] - r["depasse"]) ** 2).mean()
    print(f"  score de Brier : {brier:.3f} (fréquence historique seule : {ref:.3f}, plus bas = mieux)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--seuil", type=float, help="puissance à ne pas dépasser, dans l'unité du CSV")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--jour", help="jour à prévoir (défaut : lendemain de la dernière mesure)")
    ap.add_argument("--sortie", type=Path, default=Path("alerte.csv"))
    ap.add_argument("--evaluer", choices=[c for c in CAS if c != "france_15min"])
    a = ap.parse_args()
    if a.evaluer:
        evaluate(a.evaluer)
    elif a.csv and None not in (a.seuil, a.lat, a.lon):
        alert(job_from_csv(a.csv, a.lat, a.lon, a.jour), a.seuil, a.sortie)
    else:
        ap.error("indiquer un CSV avec --seuil, --lat et --lon, ou --evaluer")
