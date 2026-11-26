Voici le parcours complet et chronologique pour mener une étude de prévision sur une série temporelle, illustré par un cas concret : la prévision des ventes mensuelles d'une chaîne de magasins sur les 12 prochains mois.

Étape 1 : Exploration et choix du schéma de décomposition

• Action : On trace le graphique des ventes brutes sur les 5 dernières années (60 mois) et on observe son allure générale.
• Diagnostic : On constate que les ventes augmentent chaque année (tendance à la hausse) et qu'il y a un pic tous les mois de décembre (saisonnalité annuelle de période 12).
• Choix du schéma : Si le pic de décembre augmente proportionnellement aux ventes globales, on choisit un schéma multiplicatif (\(Y_t = T_t \times S_t \times R_t\)). Sinon, on utilise un schéma additif (\(Y_t = T_t + S_t + R_t\)).

Étape 2 : Rendre la série stationnaire (Nettoyage)

Les modèles stochastiques ne fonctionnent que sur des séries stationnaires. On dispose de deux voies selon l'approche choisie :
• Voie A (Décomposition classique) : On utilise des moyennes mobiles sur 12 mois pour extraire la tendance (\(T_{t}\)), puis des indicatrices saisonnières pour mesurer et retirer l'effet de chaque mois (\(S_{t}\)). On obtient la série CVS et on isole le résidu (\(R_{t}\)).
• Voie B (Approche Box-Jenkins / SARIMA) : On applique une différenciation (soustraire à chaque mois sa valeur du mois précédent pour casser la tendance, puis sa valeur d'il y a 12 mois pour casser la saisonnalité).
• Vérification : On effectue un test statistique de stationnarité (comme le test de Dickey-Fuller augmenté) pour confirmer que la moyenne et la variance sont désormais stables.

Étape 3 : Diagnostic de la mémoire (Bruit blanc, ACF et PACF)

On examine maintenant le résidu stationnaire obtenu à l'étape précédente pour savoir s'il reste de l'information exploitable.
• Test de bruit blanc (Ljung-Box) : On vérifie si le résidu est purement aléatoire. Si le test indique qu'il ne s'agit pas d'un bruit blanc, cela signifie qu'il reste une mémoire à exploiter.
• Lecture des corrélogrammes (ACF et PACF) :
	• Si la PACF coupe net après le décalage 1 et que l'ACF décroît lentement, on identifie un processus AR(1) (les ventes d'un mois dépendent directement de celles du mois précédent).
	• Si l'ACF coupe net après le décalage 1, on identifie un processus MA(1).

Étape 4 : Modélisation et entraînement (Mise en concurrence)

On divise les données en deux parties : les 48 premiers mois pour entraîner les modèles, et les 12 derniers mois pour tester leur précision. On met alors en concurrence les deux grandes familles vues précédemment :
• Modèle 1 (Lissage exponentiel de Holt-Winters) : Il ajuste automatiquement ses paramètres de niveau, de tendance et de saisonnalité sans passer par l'étape de stationnarisation manuelle.
• Modèle 2 (SARIMA) : Il combine la différenciation (étape 2) et les paramètres AR / MA identifiés sur l'ACF et la PACF (étape 3).

Étape 5 : Validation des résidus et choix du champion

Avant d'utiliser un modèle, on vérifie sa qualité sur les 12 mois de test :
• Test de bruit blanc final : On applique à nouveau un test de Ljung-Box sur les erreurs de prévision des modèles. Cette fois, il faut que les erreurs soient un bruit blanc. Cela prouve que le modèle a aspiré toute l'information disponible et qu'il ne laisse que du pur hasard.
• Mesure de l'erreur (MAPE ou RMSE) : On compare les prévisions des deux modèles aux ventes réelles des 12 derniers mois. On retient celui qui affiche le pourcentage d'erreur moyen (MAPE) le plus faible (par exemple 3,5 % d'erreur pour SARIMA contre 4,2 % pour Holt-Winters).

Étape 6 : Prévision finale et reconstitution

• Projection : On ré-entraîne le modèle champion sur la totalité des 60 mois disponibles et on génère les prévisions pour les 12 prochains mois.
• Reconstitution : Le modèle réintègre automatiquement la tendance et la saisonnalité (le pic de décembre) ainsi qu'un intervalle de confiance (une fourchette haute et basse) pour guider les décisions de gestion des stocks.

Synthèse visuelle du pipeline


Phase	Outils mobilisés	Objectif précis
1. Cadrage	Graphique, schéma additif/multiplicatif	Comprendre la structure visuelle.
2. Stationnarisation	Moyennes mobiles, indicatrices, différenciation	Éliminer tendance et saisonnalité.
3. Identification	Test de bruit blanc, ACF, PACF	Choisir l'ordre des termes AR et MA.
4. Prévision	Holt-Winters vs SARIMA	Entraîner les algorithmes.
5. Audit	Test de bruit blanc sur erreurs, MAPE	Valider la précision et le nettoyage complet.
