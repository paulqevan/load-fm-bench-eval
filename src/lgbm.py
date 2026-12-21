"""Référence "métier" : LightGBM entraîné sur l'historique du site, réentraîné chaque semaine.

Toutes les variables sont connues à J-1 midi. La cible est l'écart au même créneau
7 jours avant ; cible, nombre d’arbres et de feuilles choisis sur mai 2026, avant les tests.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import TZ

ROUNDS = 1200
PARAMS = dict(learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, bagging_fraction=0.8, bagging_freq=1,
              feature_fraction=0.8, verbose=-1, num_threads=2, seed=0)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par pas de temps, avec ce qu'on savait la veille à midi."""
    sph = round(pd.Timedelta("1h") / (df.index[1] - df.index[0]))
    y, local = df["consommation"], df.index.tz_convert(TZ).tz_localize(None)
    heure = local.hour + local.minute / 60
    pos = np.arange(len(df)) - np.round((heure + 12) * sph).astype(int)  # position de J-1 midi
    past = y.shift(1)

    def known_at_cutoff(s):  # valeur de s à J-1 midi, recopiée sur tout le jour J
        return np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)

    x = pd.DataFrame(index=df.index)
    x["heure"], x["jour_semaine"], x["ferie"] = heure, df["jour_semaine"], df["ferie"]
    x["ferie_j7"] = df["ferie"].shift(168 * sph)
    x["temp"], x["rad"] = df["temp"], df["rad"]
    x["temp_24h"] = df["temp"].rolling(24 * sph).mean()
    x["delta_temp_j7"] = df["temp"] - df["temp"].shift(168 * sph)
    x["delta_rad_j7"] = df["rad"] - df["rad"].shift(168 * sph)
    x["lag_48h"], x["lag_7j"], x["lag_14j"] = (y.shift(d * 24 * sph) for d in (2, 7, 14))
    jour = past.rolling(24 * sph).mean()
    x["moy_24h"] = known_at_cutoff(jour)
    x["evol_7j"] = known_at_cutoff(jour - jour.shift(168 * sph))
    return x


def run(jobs, meteo=True):
    out, models, fitted = [], None, None
    for j in jobs:
        n, past = len(j["future"]), j["past"]
        if models is None or not 0 <= (j["jour"] - fitted).days < 7:
            x = features(past)
            target = past["consommation"] - x["lag_7j"]
            ok = target.notna() & x["lag_14j"].notna()
            models = [lgb.train(PARAMS | {"objective": "quantile", "alpha": q}, lgb.Dataset(x[ok], target[ok]), ROUNDS)
                      for q in (0.1, 0.5, 0.9)]
            fitted = j["jour"]
        recent = past[past.index >= past.index[-1] - pd.Timedelta(days=20)]
        x = features(pd.concat([recent, j["future"]])).iloc[-n:]  # la consommation future est absente (NaN)
        pred = np.stack([m.predict(x) for m in models], axis=-1) + x["lag_7j"].to_numpy()[:, None]
        out.append(np.sort(pred, axis=-1))
    return np.stack(out)
