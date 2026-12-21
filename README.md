# Prévoir la consommation électrique avec des modèles de fondation

Des modèles de séries temporelles pré-entraînés (zero-shot, sans aucun entraînement sur
la consommation française) face à la prévision J-1 de RTE, sur deux périodes difficiles :
la canicule du 17-30 juin 2026 et le 1er-20 décembre 2026.

## Lancer

```
uv sync
uv run python src/data.py                  # données ODRÉ + Open-Meteo
uv run python src/benchmark.py chronos     # puis timestral, timesfm (CPU, plusieurs minutes chacun)
uv run python src/benchmark.py scores      # tableau des scores
uv run python src/plots.py                 # reports/figures/
```

Ajouter `--contexte 672` pour refaire le test avec 4 semaines d'historique au lieu de 85 jours.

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
- 14 et 20 jours : de petits écarts entre modèles ne sont pas significatifs.

`archive/` contient la première version du projet.
