# Prévoir la consommation électrique avec des modèles de fondation

Des modèles de séries temporelles pré-entraînés (zero-shot, sans aucun entraînement sur
la consommation française) face à la prévision J-1 de RTE, sur deux périodes difficiles :
la canicule du 17-30 juin 2026 et le 1er-20 décembre 2026. Puis la même méthode par secteur
(agriculture, industrie, tertiaire), avec une alerte de dépassement et un suivi de dérive.

## Essayer sur son propre site

```
uv run python src/alerte.py exemples/tertiaire_france.csv --seuil 14800 --lat 48.86 --lon 2.35
```

```
[ALERTE] 24/06/2026 : probabilité de 95% de dépasser 14800 au moins une fois.
Pic attendu vers 11:00 : 15 214 (intervalle 80 % : 14 886 à 15 592).
Créneaux où le dépassement est plus probable que non : entre 10:00 et 16:00.
```

Entrée : un CSV à deux colonnes (horodatage, puissance), au pas de 15, 30 ou 60 min, avec au moins
4 semaines d'historique. Sortie : ce message et un CSV (p10, p50, p90, probabilité de dépassement).

## Comprendre les alertes

Rien n'est envoyé automatiquement : ce sont des scripts à lancer, qui affichent un message.

**Dépassement (`src/alerte.py`) : demain, le site risque-t-il de dépasser X ?**

1. Chronos-3 prévoit le lendemain avec les données connues la veille à midi et la météo prévue.
2. Il donne les valeurs possibles du *pic de la journée*. On en tire la probabilité que ce pic dépasse le seuil.
3. Cette probabilité fixe le niveau :

| Niveau | Probabilité que le pic dépasse le seuil |
|---|---|
| ALERTE | 70 % ou plus |
| VIGILANCE | de 30 % à 70 % |
| OK | moins de 30 % |

Le message indique aussi l'heure du pic et la plage horaire à risque : du premier au dernier pas de temps où
le dépassement est plus probable que non. Le seuil est comparé à la puissance moyenne sur le pas du CSV :
avec des données horaires, une pointe de 10 minutes passe inaperçue.

**Dérive (`src/suivi.py`) : peut-on encore faire confiance au modèle ?**

Chaque jour, on regarde les 7 derniers jours. Il y a alerte dans l'un de ces deux cas :

- biais : la prévision est en moyenne trop haute ou trop basse de plus de 5 % ;
- couverture : moins de 60 % des mesures tombent dans l'intervalle prévu, qui devrait en contenir 80 %.

Ce suivi ne fonctionne pour l'instant que sur les secteurs du benchmark, pas sur un CSV.

Tous ces niveaux ont été choisis à la main et sont à ajuster à chaque site (constantes en haut des deux scripts).

## Lancer

```
uv sync
uv run python src/data.py                  # données ODRÉ + Open-Meteo
uv run python src/benchmark.py chronos     # puis timestral, timesfm (CPU, plusieurs minutes chacun)
uv run python src/benchmark.py lightgbm    # référence entraînée
uv run python src/benchmark.py scores      # tableau des scores

# Par secteur (idem tertiaire, agriculture) ou au pas 15 min (--cas france_15min)
uv run python src/benchmark.py chronos --cas industrie --meteo-seule
uv run python src/benchmark.py lightgbm --cas industrie
uv run python src/suivi.py industrie                # dérive : biais et couverture sur 7 jours
uv run python src/alerte.py --evaluer industrie     # fiabilité des alertes

uv run python src/plots.py                 # reports/figures/, une fois tout calculé
```

Ajouter `--contexte 672` pour refaire le test avec 4 semaines d'historique au lieu de 85 jours.

## Résultats (erreur moyenne, MAPE)

| Cas | Chronos-3 + météo | LightGBM + météo | Même heure J-7 |
|---|---|---|---|
| France, canicule | 1,2 % | 2,2 % | 7,4 % |
| France, décembre | 1,7 % | 2,5 % | 7,3 % |
| France, décembre, pas 15 min | 1,9 % | 3,7 % (30 à 50 jours d'historique) | 7,3 % |
| Tertiaire, 15 juin-31 août | 1,3 % | 2,3 % | 6,5 % |
| Industrie, 15 juin-31 août | 2,4 % | 4,3 % | 7,8 % |
| Agriculture, 15 juin-31 août | 2,7 % | 5,3 % | 12,9 % |

RTE J-1 : 1,6 % en juin (biais corrigé), 1,7 % en décembre.

- **Alertes** (tertiaire + industrie, 156 jours, seuil = 80e centile des pics des 85 jours précédents) :
  39 dépassements sur 43 annoncés la veille au niveau ALERTE, 2 fausses alertes. Les 4 autres étaient en VIGILANCE.
- **Dérive** : sur l'industrie, 5 jours d'alerte sur 72, entre le 1er et le 6 août, au moment du creux estival.
- **Pire journée** : le pont du 13 juillet, 22 % d'erreur dans l'industrie. Le modèle ne connaît que les jours
  fériés : il faut lui fournir les ponts et les arrêts planifiés.

## Protocole

- Prévision faite à J-1 midi, notée sur les 24 h du jour J, au pas horaire.
- Météo future : run ECMWF de J-1 00h UTC, donc réellement disponible à ce moment-là.
- Modèles : Chronos-3 small (Amazon), Timestral 209M (Mistral), TimesFM 2.5 (Google, sans météo).
  TimesFM 3 n'est pas inclus : sa licence est non commerciale.

## À savoir avant de citer les chiffres

- **RTE brut / biais corrigé.** Le réalisé de juin est la donnée *consolidée*, ré-estimée après coup.
  RTE est systématiquement en dessous (environ 1,2 GW sur la période). Les modèles voient ce niveau dans
  leur historique, pas RTE. « Biais corrigé » retire ce biais moyen (par heure, sur J-29 à J-2) ;
  c'est la comparaison à retenir en juin. En décembre (donnée temps réel) les deux se valent.
- En juin, les modèles lisent un historique consolidé qui n'existait pas encore ce jour-là.
- Chronos-3 n'a rien vu après le 15/01/2025. Timestral a été publié en octobre 2026 sans
  date de coupure trouvée : on ne peut pas exclure qu'il ait vu des données de juin.
- **Les secteurs sont des agrégats** (Enedis, sites > 36 kVA, France entière). Un site seul est bien plus
  irrégulier : attendre des erreurs plus élevées, et tester sur ses propres données avant de décider.
- LightGBM est une référence simple (réglages choisis sur mai 2026, 1 an d'historique ou plus), pas un modèle de
  spécialiste. Ses intervalles sont trop étroits (24 à 52 % de couverture au lieu de 80 %).
- Le pas 15 min n'existe dans éCO2mix que depuis novembre 2026 (30 min avant) : pas de test possible en juin.
- 14 et 20 jours : de petits écarts entre modèles ne sont pas significatifs.

`archive/` contient la première version du projet.
