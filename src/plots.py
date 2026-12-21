"""Cinq graphiques matplotlib simples -> reports/figures/."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from benchmark import load, results, scores
from data import ROOT, SECTEURS, TZ
from suivi import BIAIS_MAX, derive

FIG = ROOT / "reports" / "figures"
NOIR, BLEU, ORANGE, VERT, GRIS = "#191919", "#257de0", "#f47230", "#00b894", "#b5b5b5"
TITRES = {"canicule": "Canicule, 17-30 juin 2026", "decembre": "Décembre, 1er-20 déc. 2026"}
VEDETTE = "Chronos-3 + météo"   # modèle tracé sur les courbes
RTE = "RTE J-1 (biais corrigé)"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 11, "legend.frameon": False, "savefig.dpi": 200})


def serie(res, periode, modele):
    s = res[(res["periode"] == periode) & (res["modele"] == modele)].sort_index()
    return s.set_index(s.index.tz_convert(TZ).tz_localize(None))


def date_axis(ax, interval):
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.set_ylabel("Consommation (GW)")
    ax.margins(x=0.01)


def fig_principe(res):
    """Un jour de prévision : le modèle lit le passé et prolonge la courbe."""
    jour = pd.Timestamp("2026-06-24")  # jour le plus chaud de la période
    passe = load()["consommation"]
    passe.index = passe.index.tz_convert(TZ).tz_localize(None)
    coupure = jour - pd.Timedelta(hours=12)
    reel = passe[(passe.index >= coupure - pd.Timedelta(hours=1)) & (passe.index < jour + pd.Timedelta(days=1))]
    passe = passe[(passe.index >= jour - pd.Timedelta(days=6)) & (passe.index < coupure)]
    p = serie(res, "canicule", VEDETTE)
    p = p[p["jour"] == jour]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(passe / 1000, color=NOIR, lw=1.8, label="Passé lu par le modèle (fin des 85 jours)")
    ax.plot(reel / 1000, color=NOIR, lw=1.8, ls=":", label="Réel, inconnu du modèle")
    ax.plot(p["p50"] / 1000, color=ORANGE, lw=2, label=f"Prévision {VEDETTE}")
    ax.fill_between(p.index, p["p10"] / 1000, p["p90"] / 1000, color=ORANGE, alpha=0.25, lw=0, label="Intervalle à 80 %")
    ax.axvline(coupure, color="#666666", lw=1, ls="--")
    ax.annotate("prévision faite\nla veille à midi", (coupure, 1), xycoords=("data", "axes fraction"),
                xytext=(-6, 0), textcoords="offset points", ha="right", va="top", color="#666666", fontsize=9)
    ax.set_title("Prévoir le 24 juin 2026, jour le plus chaud, sans entraînement spécifique")
    date_axis(ax, 1)
    fig.legend(loc="outside lower center", ncol=2)
    fig.savefig(FIG / "1_principe.png")


def fig_courbes(res):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for ax, periode in zip(axes, TITRES):
        m, r = serie(res, periode, VEDETTE), serie(res, periode, RTE)
        ax.plot(m["reel"] / 1000, color=NOIR, lw=1.8, label="Réel")
        ax.plot(r["p50"] / 1000, color=BLEU, lw=1.4, label=RTE)
        ax.plot(m["p50"] / 1000, color=ORANGE, lw=1.4, label=VEDETTE)
        ax.set_title(TITRES[periode])
        date_axis(ax, 2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(FIG / "2_courbes.png")


def fig_erreurs(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", sharex=True)
    for ax, periode in zip(axes, TITRES):
        mape = table.loc[periode, "MAPE"].sort_values(ascending=False)
        couleurs = [BLEU if n.startswith("RTE") else GRIS if n.startswith("Naïf") else VERT if n.startswith("LightGBM") else ORANGE
                    for n in mape.index]
        bars = ax.barh(mape.index, mape, color=couleurs, height=0.65)
        ax.bar_label(bars, [f"{v:.1f} %".replace(".", ",") for v in mape], padding=4)
        ax.set_title(TITRES[periode])
        ax.set_xlabel("Erreur moyenne (MAPE, %)")
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLEU, ORANGE, VERT, GRIS)]
    fig.legend(handles, ["RTE", "Modèles de fondation", "Modèle entraîné (1 an ou plus)", "Même heure, 7 jours avant"],
               loc="outside lower center", ncol=4)
    fig.savefig(FIG / "3_erreurs.png")


def fig_secteurs():
    noms = {"Naïf (J-7)": ("Même heure, 7 jours avant", GRIS), "LightGBM + météo": ("LightGBM, entraîné sur 1 an", VERT),
            VEDETTE: (f"{VEDETTE}, sans entraînement", ORANGE)}
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for i, (modele, (nom, couleur)) in enumerate(noms.items()):
        mape = [scores(results(s)).loc[("ete", modele), "MAPE"] for s in SECTEURS]
        bars = ax.bar([x + (i - 1) * 0.27 for x in range(len(SECTEURS))], mape, width=0.25, color=couleur, label=nom)
        ax.bar_label(bars, [f"{v:.1f} %".replace(".", ",") for v in mape], padding=3)
    ax.set_xticks(range(len(SECTEURS)), [s.capitalize() for s in SECTEURS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Erreur moyenne (MAPE, %)")
    ax.margins(y=0.1)
    ax.set_title("Prévoir la veille pour le lendemain, par secteur, 15 juin-31 août 2026")
    fig.legend(loc="outside lower center", ncol=3)
    fig.savefig(FIG / "4_secteurs.png")


def fig_derive():
    """Industrie : le suivi signale la période où le modèle décroche."""
    m = serie(results("industrie"), "ete", VEDETTE)
    jour, d = m.groupby("jour")[["reel", "p50"]].mean() / 1000, derive("industrie", VEDETTE)
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.6), layout="constrained", sharex=True, height_ratios=[3, 2])
    a.plot(jour["reel"], color=NOIR, lw=1.8, label="Réel")
    a.plot(jour["p50"], color=ORANGE, lw=1.4, label=f"Prévision {VEDETTE}")
    a.set_title("Industrie : consommation moyenne par jour")
    b.plot(d["biais_pct"], color=ORANGE, lw=1.8)
    b.axhline(0, color="#666666", lw=0.8)
    b.axhline(BIAIS_MAX, color="#666666", lw=0.8, ls="--")
    b.set_title("Biais de la prévision sur 7 jours glissants")
    date_axis(a, 14)
    b.set_ylabel("Biais (%)")
    for i, ax in enumerate((a, b)):
        for j in d.index[d["alerte"]]:
            ax.axvspan(j - pd.Timedelta(hours=12), j + pd.Timedelta(hours=12), color="#ec4647", alpha=0.15, lw=0,
                       label="Alerte de dérive" if i == 0 and j == d.index[d["alerte"]][0] else None)
    fig.legend(loc="outside lower center", ncol=3)
    fig.savefig(FIG / "5_derive.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    res = results()
    fig_principe(res)
    fig_courbes(res)
    fig_erreurs(scores(res))
    fig_secteurs()
    fig_derive()
