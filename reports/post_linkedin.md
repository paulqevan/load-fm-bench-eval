Et si on prévoyait la consommation électrique de la France avec un modèle qui n'a jamais été entraîné pour ça ?

C'est la promesse des modèles de fondation pour séries temporelles. Le principe rappelle celui des LLM : il s'agit de modèles pré-entraînés sur d'énormes volumes de séries temporelles (ventes, trafic, énergie etc.) qui apprend à prolonger une série. Le modèle prend en entrée l'historique et il prévoit la suite avec un intervalle d'incertitude. Pas d'entraînement, aucun réglage.

Trois modèles ont été testés : Chronos-3 (Amazon), Timestral (Mistral) et TimesFM 2.5 (Google).
Deux périodes particulières ont été retenues :
☀️ la canicule de juin 2026
❄️ décembre 2026, avec son coup de froid (pointe à 80 GW)

L'objectif est de prévoir chaque journée la veille à midi, avec 85 jours d'historique et la météo prévue à ce moment-là. Le gold standard est la prévision J-1 de RTE.

Erreur moyenne (canicule / décembre) :
• Même heure, 7 jours avant : 7,4 % / 7,3 %
• Chronos-3 sans météo : 1,9 % / 3,3 %
• Chronos-3 avec météo : 1,2 % / 1,7 %
• RTE J-1 : 1,6 %* / 1,7 %

Ce que l'on peut en tirer :

1️⃣ Sans entraînement spécifique, le meilleur modèle fait jeu égal avec RTE sur ces deux périodes avec un simple PC sans GPU.

2️⃣ La météo fait clairement la différence différence. Elle réduit l'erreur de Chronos-3 d'environ 40 % en juin et de moitié en décembre. Le modèle compte mais les données qu'on lui donne aussi.

3️⃣ Les ruptures restent difficiles pour tout le monde. Le lundi 7 décembre, à l'arrivée du froid, RTE s'est trompé de 2,8 GW en moyenne et Chronos-3 de 3,3 GW.

Est-ce que ça remplace les prévisions de RTE pour autant ? Non. Nous comparons 34 jours choisis après coup, sur une seule série. RTE prévoit tous les jours la consommation en conditions réelles. Mais pour une entité sans équipe de data science, avoir ce niveau de départ sans entraînement change la donne.

Données ouvertes : éCO2mix (RTE/ODRÉ) et Open-Meteo (ECMWF).

* En juin, la consommation consolidée par RTE est ré-estimée après coup, au-dessus du niveau que visait sa prévision. J'ai donc corrigé ce biais moyen pour comparer à armes égales (2,8 % sans correction).

#énergie #IA #seriestemporelles #opendata
