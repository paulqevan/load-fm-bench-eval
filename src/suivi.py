"""Suivi de dérive : le modèle est-il encore fiable sur ce site ?

    python src/suivi.py industrie [--modele "Chronos-3 + météo"]

Sur 7 jours glissants, alerte si le biais dépasse 5 % de la consommation, ou si moins de
60 % des mesures tombent dans l'intervalle à 80 %. Seuils à ajuster à chaque site.
"""
import argparse

import pandas as pd

from benchmark import CAS, results

BIAIS_MAX, COUVERTURE_MIN, FENETRE = 5, 60, 7


def derive(cas: str, modele: str) -> pd.DataFrame:
    r = results(cas)
    r = r[r["modele"] == modele]
    r = r.assign(dedans=r["reel"].between(r["p10"], r["p90"]) * 100.0)
    jour = r.groupby("jour").agg(err=("err", "sum"), reel=("reel", "sum"), couverture=("dedans", "mean"))
    glissant = jour.rolling(FENETRE)
    out = pd.DataFrame({"biais_pct": 100 * glissant["err"].sum() / glissant["reel"].sum(),
                        "couverture_80": glissant["couverture"].mean()}).dropna()
    out["alerte"] = (out["biais_pct"].abs() > BIAIS_MAX) | (out["couverture_80"] < COUVERTURE_MIN)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cas", choices=[c for c in CAS if not c.startswith("france")])
    ap.add_argument("--modele", default="Chronos-3 + météo")
    a = ap.parse_args()
    d = derive(a.cas, a.modele)
    print(d.round(1).to_string())
    print(f"\n{d['alerte'].sum()} jours en alerte sur {len(d)}")
