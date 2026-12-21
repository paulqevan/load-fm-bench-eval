Prévoir la consommation de la France, c'est bien. Et celle de l'industrie, du tertiaire ou de l'agriculture ?

Dans un précédent post, un modèle de fondation (Chronos-3, Amazon) faisait jeu égal avec RTE sans aucun entraînement. L'exercice est ici refait par secteur, avec les données ouvertes d'Enedis, sur l'été 2026.

Erreur moyenne de la prévision faite la veille à midi :
🏢 Tertiaire : 1,3 % (LightGBM entraîné sur un an : 2,3 %)
🏭 Industrie : 2,4 % (4,3 %)
🌾 Agriculture : 2,7 % (5,3 %)

Une courbe seule n'aide pas à décider. Trois usages plus concrets :

1️⃣ L'alerte. « Demain, 95 % de risque de dépasser le seuil, entre 10 h et 16 h. » Sur le tertiaire et l'industrie, 39 dépassements sur 43 étaient annoncés la veille, avec 2 fausses alertes.

2️⃣ Le suivi de dérive. Début août, l'activité industrielle chute : le suivi le signale dès le 1er août. Le modèle se recale ensuite de lui-même, sans réentraînement.

3️⃣ Le contexte métier. Le pire jour est le pont du 13 juillet : 22 % d'erreur dans l'industrie. Personne n'avait prévenu le modèle. Le calendrier des arrêts vaut autant que l'algorithme.

Les limites : ce sont des tests après coup, sur des consommations agrégées à l'échelle du pays. Un site seul est bien plus irrégulier, il faut tester sur ses propres données. Et le LightGBM utilisé est une référence simple, un modèle réglé par un spécialiste pourrait faire mieux.

Et vous, quelle courbe aimeriez-vous prévoir ?

Données ouvertes : Enedis (sites > 36 kVA) et Open-Meteo (ECMWF).

#énergie #IA #industrie #opendata
