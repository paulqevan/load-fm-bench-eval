from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_PATH = ROOT_DIR / "data" / "processed" / "benchmark_fair_tr.parquet"
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

df = pd.read_parquet(RES_PATH)
df["date_local_dt"] = pd.to_datetime(df["date_heure"], utc=True).dt.tz_convert("Europe/Paris")
df["abs_err"] = (df["p50"] - df["y_true"]).abs()

ref = df[df["model"] == "naive_j7"].sort_values("date_local_dt").copy()
ch_ec = df[(df["model"] == "chronos3_small") & (df["mode"] == "ecmwf_j1")].sort_values("date_local_dt").copy()
ts_ec = df[(df["model"] == "timestral_209m") & (df["mode"] == "ecmwf_j1")].sort_values("date_local_dt").copy()

# ------------------------------------------------------------------
# Figure 1 : Courbes Réel vs RTE J-1 vs Chronos-3 (P10-P90) vs Timestral
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)

ax.plot(ref["date_local_dt"], ref["y_true"] / 1000, color="#111827", lw=2.0, label="Réel (éCO2mix TR)")
ax.plot(ref["date_local_dt"], ref["rte_j1"] / 1000, color="#2563EB", lw=1.6, ls="--", label="RTE Prévision J-1 (1 182 MW)")
ax.plot(ch_ec["date_local_dt"], ch_ec["p50"] / 1000, color="#D97706", lw=1.6, label="Chronos-3-small + ECMWF J-1 (1 258 MW)")
ax.fill_between(
    ch_ec["date_local_dt"],
    ch_ec["p10"] / 1000,
    ch_ec["p90"] / 1000,
    color="#D97706",
    alpha=0.18,
    label="Chronos-3 intervalle 10%–90% (cov. 77,7 %)",
)
ax.plot(ts_ec["date_local_dt"], ts_ec["p50"] / 1000, color="#7C3AED", lw=1.2, alpha=0.85, label="Timestral-209M + ECMWF J-1 (2 020 MW)")

ax.set_title("Consommation électrique France : Réel vs RTE J-1 vs IA zero-shot", fontsize=13, fontweight="bold", pad=12)
ax.text(
    0.0, 1.01,
    "5–18 déc. 2026 | 100 % éCO2mix TR | Coupure J-1 à 12h CET | Météo prévue à J-1 (ECMWF IFS)",
    transform=ax.transAxes, fontsize=9.5, color="#4B5563",
)
ax.set_ylabel("Puissance (GW)", fontsize=10.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_courbe_dec2026.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 2 : Classement MAE (MW) & MAPE (%) sur le benchmark équitable
# ------------------------------------------------------------------
rows = [
    ("RTE Intraday (J-0)\n[repère]", (ref["rte_j"] - ref["y_true"]).abs().mean(),
     ((ref["rte_j"] - ref["y_true"]).abs() / ref["y_true"]).mean() * 100, "#93C5FD"),
    ("RTE Prévision J-1\n[référence]", (ref["rte_j1"] - ref["y_true"]).abs().mean(),
     ((ref["rte_j1"] - ref["y_true"]).abs() / ref["y_true"]).mean() * 100, "#1D4ED8"),
    ("Chronos-3-small\n(ECMWF J-1)", ch_ec["abs_err"].mean(),
     (ch_ec["abs_err"] / ch_ec["y_true"]).mean() * 100, "#D97706"),
    ("Timestral-209M\n(ECMWF J-1)", ts_ec["abs_err"].mean(),
     (ts_ec["abs_err"] / ts_ec["y_true"]).mean() * 100, "#7C3AED"),
]
ts_gfs = df[(df["model"] == "timestral_209m") & (df["mode"] == "gfs_j1")]
ts_uni = df[(df["model"] == "timestral_209m") & (df["mode"] == "univar")]
rows.append(("Timestral-209M\n(GFS J-1)", ts_gfs["abs_err"].mean(), (ts_gfs["abs_err"] / ts_gfs["y_true"]).mean() * 100, "#A78BFA"))
rows.append(("Timestral-209M\n(univarié)", ts_uni["abs_err"].mean(), (ts_uni["abs_err"] / ts_uni["y_true"]).mean() * 100, "#C4B5FD"))
rows.append(("Naïf saisonnier J-7\n[plancher]", ref["abs_err"].mean(), (ref["abs_err"] / ref["y_true"]).mean() * 100, "#9CA3AF"))

labels = [r[0] for r in rows][::-1]
maes = [r[1] for r in rows][::-1]
mapes = [r[2] for r in rows][::-1]
colors = [r[3] for r in rows][::-1]

fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=200)
bars = ax.barh(labels, maes, color=colors, height=0.62)
for bar, mae, mape in zip(bars, maes, mapes):
    ax.text(mae + 90, bar.get_y() + bar.get_height() / 2, f"{mae:.0f} MW  ({mape:.2f} %)",
            va="center", fontsize=9.5, fontweight="bold", color="#1F2937")

ax.set_xlim(0, max(maes) * 1.28)
ax.set_xlabel("Erreur absolue moyenne — MAE (MW)", fontsize=10.5)
ax.set_title("Benchmark J-1 équitable : MAE (MW) et MAPE (%)", fontsize=13, fontweight="bold", pad=12)
ax.text(
    0.0, 1.01,
    "5–18 déc. 2026 (14 j) | Contexte 33 j (100 % éCO2mix TR) | Coupure J-1 à 12h CET",
    transform=ax.transAxes, fontsize=9.5, color="#4B5563",
)
fig.tight_layout()
fig.savefig(FIG_DIR / "02_classement_equitable.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 3 : Profil d'erreur MAE (MW) heure par heure (0h–23h CET)
# ------------------------------------------------------------------
h_rte = ref.assign(e=(ref["rte_j1"] - ref["y_true"]).abs()).groupby("hour_local")["e"].mean()
h_ch = ch_ec.groupby("hour_local")["abs_err"].mean()
h_ts = ts_ec.groupby("hour_local")["abs_err"].mean()

fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=200)
ax.plot(h_rte.index, h_rte.values, marker="o", ms=4.5, lw=2.0, color="#1D4ED8", label="RTE Prévision J-1")
ax.plot(h_ch.index, h_ch.values, marker="s", ms=4.5, lw=2.0, color="#D97706", label="Chronos-3-small (ECMWF J-1)")
ax.plot(h_ts.index, h_ts.values, marker="^", ms=4.5, lw=1.8, color="#7C3AED", label="Timestral-209M (ECMWF J-1)")

ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)])
ax.set_ylabel("MAE moyenne (MW)", fontsize=10.5)
ax.set_xlabel("Heure locale (Europe/Paris)", fontsize=10.5)
ax.set_title("Quand les modèles se trompent-ils ? Erreur horaire moyenne", fontsize=13, fontweight="bold", pad=12)
ax.text(
    0.0, 1.01,
    "5–18 déc. 2026 | Prévisions à J-1 (12h CET) vs réalisé éCO2mix TR",
    transform=ax.transAxes, fontsize=9.5, color="#4B5563",
)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_erreur_horaire.png", bbox_inches="tight", dpi=300)
plt.close(fig)

print("Graphiques générés dans reports/figures/ :")
for p in sorted(FIG_DIR.glob("*.png")):
    print(f"  - {p.name}")
