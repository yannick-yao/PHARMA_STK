# Démarche Méthodologique de A à Z — Projet PharmaStock
**Optimisation des Stocks de Médicaments par la Data Science & le Machine Learning**  
*Cadre : Hôpital Général Universitaire de Cocody — Défi DataProjectLab*

---

## 1. Vision Stratégique & Compréhension Métier

Dans un contexte hospitalier comme celui de l'**Hôpital Général Universitaire de Cocody**, la gestion des stocks de médicaments ne relève pas simplement d'un enjeu logistique classique : c'est un **impératif vital de santé publique** soumis à une double contrainte antagoniste :
1. **Le risque de rupture de stock (Sous-stockage) :** Risque critique d'interruption des soins, report d'interventions chirurgicales d'urgence ou pronostic vital engagé pour les patients.
2. **Le risque de surstockage (Immobilisation & Rebuts) :** Coûts financiers élevés d'immobilisation, saturation des espaces de stockage sous température contrôlée (chaîne du froid) et pertes sèches consécutives aux dates de péremption des spécialités pharmaceutiques.

### Les Données du Problème (Audit Initial)
* **Périmètre temporel :** Historique journalier d'apprentissage du **01/01/2022 au 31/12/2023** (~52 012 enregistrements) pour prédire la consommation sur **juin 2024** (1 770 enregistrements).
* **Granularité :** Couple hiérarchique `(id_medicament, id_service)`.
* **Variables disponibles :** `id`, `date`, `id_medicament` (90 références), `id_service` (40 services), `target` (quantité consommée).
* **Contrainte stricte de soumission :** Prédictions strictement numériques, **positives ou nulles ($\ge 0$)**, aucun `NaN`, format exact à deux colonnes `id,prediction`.

---

## 2. Phase 1 : Exploration, Audit Qualité & Diagnostic des Données (EDA Pragmatique)

### Ce que je fais concrètement :
1. **Audit d'intégrité temporelle et de format :**
   * Correction des dates hybrides identifiées lors du diagnostic (`YYYY-MM-DD` coexistant avec `DD/MM/YYYY`).
   * Vérification de la régularité du calendrier pour chaque couple `(médicament, service)` : identifier les jours non enregistrés (absence d'enregistrement vs consommation nulle).
2. **Typologie de la demande (Segmentation Croston / Syntetos-Boylan) :**
   * Pour chaque série temporelle `(médicament, service)`, calculer l'intervalle moyen entre consommations ($ADI$) et le coefficient de variation au carré ($CV^2$) pour catégoriser la demande en 4 profils :
     * **Lisse / Régulière :** Consommation fréquente et volumes stables (ex: sérum physiologique, paracétamol injectable).
     * **Intermittente :** Consommation sporadique mais volumes constants (ex: antibiotiques de 2ᵉ ligne).
     * **Erratique :** Consommation régulière mais volumes très variables.
     * **"Lumpy" (Très irrégulière) :** Périodes calmes entrecoupées de pics massifs (médicaments d'urgence vitale rare).
3. **Analyse de la variable cible `target` :**
   * Analyse des 62 valeurs négatives détectées dans le jeu d'entraînement (min: -21.0).
   * Analyse des 104 valeurs manquantes (`NaN`) de `target` dans le train.
   * Analyse des valeurs extrêmes (max: 216.0 pour une médiane à 6.0).
4. **Analyse des entités croisées :**
   * Identifier les services à forte consommation (ex: Urgences, Réanimation, Maternité vs Consultations externes).
   * Vérifier l'apparition de nouvelles séries dans le jeu de test (1 couple `(id_medicament, id_service)` présent dans le test n'existe pas dans le train).

---

### Ce que je ferais SI / SI NON (Arbre de Décision Conditionnel)

| Situation rencontrée | Décision méthodologique (Ce que je fais SI) | Alternative (Ce que je fais SI NON) |
| :--- | :--- | :--- |
| **Valeurs négatives de `target`** | **SI** elles correspondent à des retours de médicaments non utilisés ou des annulations comptables : les ramener à 0 ou les isoler pour l'apprentissage, car la cible de prévision hospitalière future ne peut jamais être négative ($\ge 0$). | **SI NON** (si c'est du bruit de saisie aberrant) : imputer par la médiane historique du couple pour ce jour de la semaine. |
| **Valeurs manquantes de `target` (104 NaN en train)** | **SI** le couple a une consommation continue : imputer par interpolation temporelle linéaire locale. | **SI** la série est intermittente : remplacer par 0 (consommation nulle le jour concerné). |
| **Dates manquantes (8 en train, 4 en test)** | **SI** les identifiants `CONSOxxxxxx` sont strictement séquentiels et chronologiques : déduire la date exacte par encadrement chronologique immédiat (`id - 1` et `id + 1`). | **SI** l'ordonnancement n'est pas garanti : injecter la date par continuité d'activité du service. |
| **Nouveau couple `(médicament, service)` en test** | **SI** le médicament a été consommé dans d'autres services : imputer sa prévision par la médiane globale du médicament pondérée par la taille du service. | **SI** le médicament n'a aucun historique nulle part : prédire la valeur baseline du service. |
| **Demande fortement intermittente (>60% de zéros/absences)** | **SI** intermittence avérée : adopter une approche en 2 étapes (*Hurdle Model* : Classifieur probabilité de demande $\times$ Régresseur du volume non nul) ou régression Tweedie. | **SI** demande dense et continue : entraîner directement des modèles de Gradient Boosting (LightGBM/CatBoost) avec fonction de perte standard (MAE/RMSE). |

---

### Ce que je juge INUTILE ou NÉFASTE à cette étape :
* ❌ **Tracer des nuages de points (Scatter plots) bruts entre `id_medicament` et `target` :** Les identifiants sont des chaînes catégorielles sans ordre naturel ; ce type de graphique n'apporte aucune information métier.
* ❌ **Normaliser / Standardiser (StandardScaler, MinMaxScaler) les variables :** Totalement inutile et contre-productif si l'on s'oriente vers des algorithmes arborescents (LightGBM, XGBoost, CatBoost), qui sont invariants aux transformations monotones.
* ❌ **Supprimer aveuglément les outliers élevés (ex: consommation = 216) :** Dans un hôpital, un pic de consommation correspond à un événement réel (épidémie saisonnière, afflux de traumatisés aux urgences). Les supprimer empêcherait le modèle d'apprendre la variabilité extrême.
* ❌ **Remplacer les `target` manquantes par la moyenne globale du dataset (~7.3) :** Biais méthodologique majeur : assigner 7 unités à un médicament d'oncologie rare qui se consomme par 0.5 unité fausse totalement la série.

---

## 3. Phase 2 : Protocole d'Évaluation & Validation Temporelle (CV sans Data Leakage)

### Ce que je fais concrètement :
1. **Création d'un schéma de validation temporelle strictly forward (Backtesting) :**
   * Interdiction absolue du `K-Fold` aléatoire.
   * Mise en place d'une validation par fenêtres glissantes temporelles (*Rolling Window / TimeSeriesSplit*) avec un horizon de validation de 30 jours (pour simuler fidèlement le mois de test de juin 2024).
   * Exemple de split :
     * Pli 1 : Train [Janv 2022 – Oct 2023] $\rightarrow$ Validation [Nov 2023]
     * Pli 2 : Train [Janv 2022 – Nov 2023] $\rightarrow$ Validation [Déc 2023]
2. **Métriques d'évaluation multi-niveaux :**
   * **MAE (Mean Absolute Error) / WAPE (Weighted Absolute Percentage Error) :** Métriques stables sur des données à forte proportion de petites valeurs et insensibles aux divisions par zéro.
   * **RMSE (Root Mean Squared Error) :** Pour pénaliser sévèrement les très grands écarts sur les médicaments critiques.
   * **Métrique asymétrique de coût métier :** Pénaliser davantage la sous-estimation (risque vital de rupture) que la sur-estimation (coût d'entreposage).

---

### Ce que je ferais SI / SI NON

| Situation rencontrée | Décision méthodologique (Ce que je fais SI) | Alternative (Ce que je fais SI NON) |
| :--- | :--- | :--- |
| **Score Public instable / sur-ajusté** | **SI** la métrique sur le Leaderboard Public fluctue fortement d'une soumission à l'autre : ignorer le score public et baser 100% des choix de modèles sur la moyenne de la validation croisée locale (Out-of-Fold). | **SI** le score public est parfaitement corrélé à la CV locale : utiliser le feedback public comme confirmation de calibration. |
| **Horizon de test distant (Juin 2024 vs fin 2023)** | **SI** il y a un trou de 5 mois entre le train (fin 2023) et le test (juin 2024) : concevoir des features robustes aux horizons longs (saisonnalité annuelle, moyennes mobiles longues, tendances macro) plutôt que des lags récents courts $t-1$. | **SI** la prévision était au jour le jour immédiat : privilégier les autorégressions courtes à $t-1$ et $t-2$. |

---

### Ce que je juge INUTILE ou NÉFASTE à cette étape :
* ❌ **Utiliser un `train_test_split` aléatoire de `scikit-learn` :** L'erreur fatale classique en Data Science temporelle. Cela introduit une fuite de données massive du futur vers le passé (*Data Leakage*), produisant des scores locaux artificiellement parfaits mais une catastrophe sur le jeu de test réel.
* ❌ **Utiliser le MAPE (Mean Absolute Percentage Error) comme fonction objectif :** Dès que la valeur réelle $y_t = 0$ ou $y_t = 1$, le ratio $\frac{|y_t - \hat{y}_t|}{y_t}$ explose vers l'infini et ruine l'optimisation.

---

## 4. Phase 3 : Ingénierie des Variables (Feature Engineering Temporel & Hospitalier)

Le succès d'un projet de prévision de séries temporelles tabulaires repose à 80% sur la qualité des variables construites.

### Ce que je fais concrètement :
1. **Variables calendaires et temporelles :**
   * Jour de la semaine (`dayofweek`), jour du mois (`day`), mois (`month`), trimestre (`quarter`).
   * Indicateurs binaires : `is_weekend`, début de mois / fin de mois (cycles de commandes hospitalières).
   * Calendrier des jours fériés et événements nationaux en Côte d'Ivoire.
2. **Variables d'activité des services :**
   * Volume global consommé par le service sur les périodes antérieures (taille relative du service).
   * Nombre de médicaments distincts prescrits par le service (diversité thérapeutique).
3. **Agrégations historiques et Target Encoding lissé :**
   * Consommation moyenne et médiane par couple `(id_medicament, id_service)`.
   * Consommation moyenne du médicament sur tout l'hôpital.
   * Target Encoding out-of-fold avec lissage bayésien pour éviter le sur-apprentissage.
4. **Lags et Statistiques glissantes (Rolling Statistics) adaptées à l'horizon :**
   * Moyennes et écarts-types glissants sur 7 jours, 14 jours, 30 jours, 90 jours.
   * Précautions d'horizon : Pour prédire le mois de juin 2024 complet, les lags doivent être calculés à un pas supérieur ou égal à l'horizon ou combinés à une stratégie de fenêtres mensuelles.

---

### Ce que je ferais SI / SI NON

| Situation rencontrée | Décision méthodologique (Ce que je fais SI) | Alternative (Ce que je fais SI NON) |
| :--- | :--- | :--- |
| **Effet de jour de la semaine très marqué** | **SI** la consommation s'effondre le weekend (services de consultation fermés) : injecter des ratios d'activité weekend vs semaine par service. | **SI** la consommation est uniforme 7j/7 (Urgences, Réanimation) : laisser le modèle traiter le calendrier sans forçage. |
| **Saisonnalité annuelle des pathologies** | **SI** l'historique montre des pics récurrents (ex: saison des pluies à Abidjan corrélée aux poussées de paludisme / antipaludiques) : créer une composante harmonique sinusoïdale de saisonnalité annuelle $\sin(2\pi \cdot \text{dayofyear} / 365)$. | **SI** aucune périodicité annuelle nette : se concentrer sur les tendances moyennes récentes. |

---

### Ce que je juge INUTILE ou NÉFASTE à cette étape :
* ❌ **Calculer des Lags $t-1$ directs pour prédire un mois entier :** Si on utilise $y_{t-1}$ comme feature, on ne peut pas prédire le 15 juin sans avoir déjà prédit le 14 juin (ce qui oblige à une prédiction autorégressive en boucle qui accumule l'erreur).
* ❌ **Générer des centaines de polynômes de degré 3 ou des combinaisons mathématiques aveugles :** Multiplie le temps de calcul par 10 sans gain de généralisation et détruit l'explicabilité attendue par le corps médical.
* ❌ **Appliquer une ACP (Analyse en Composantes Principales) sur les features tabulaires :** L'ACP détruit la sémantique métier (on ne sait plus si une composante représente le paracétamol ou le service de chirurgie), ce qui rend le rapport de projet indéfendable devant un jury.

---

## 5. Phase 4 : Modélisation, Comparaison & Ensembling

### Ce que je fais concrètement :
1. **Établissement des modèles de référence (Baselines) :**
   * *Baseline 1 :* Moyenne historique du couple sur le mois correspondant de l'année précédente.
   * *Baseline 2 :* Médiane glissante par couple.
   * Tout modèle de Machine Learning devra prouver une réduction statistique significative de l'erreur par rapport à ces deux baselines.
2. **Entraînement de modèles spécialisés :**
   * **LightGBM Regressor :** Modèle de pointe pour les données tabulaires et temporelles, rapide, gérant nativement les variables catégorielles.
   * **CatBoost Regressor :** Performance exceptionnelle sur les identifiants catégoriels `id_medicament` et `id_service` grâce à ses algorithmes de permutation ordonnée.
   * **Tweedie Regressor / Poisson Regressor :** Modèle adapté si la cible a une forte masse de zéros et une variance proportionnelle à la moyenne.
3. **Optimisation bayésienne des hyperparamètres (Optuna) :**
   * Optimisation ciblée de la profondeur des arbres (`max_depth`, `num_leaves`), du taux d'apprentissage (`learning_rate`) et de la régularisation L1/L2.
4. **Post-Processing Rigoureux :**
   * **Clipping obligatoire :** `prediction = np.clip(prediction, 0, None)` pour respecter la contrainte stricte de positivité du concours.
   * Arrondi intelligent si les médicaments se dispensent par boîtes entières ou conservation de décimales si des moyennes de consommation sont attendues.
5. **Ensembling / Blending :**
   * Combinaison pondérée des prédictions (ex: $0.6 \times \text{LightGBM} + 0.4 \times \text{CatBoost}$) pour stabiliser la variance.

---

### Ce que je ferais SI / SI NON

| Situation rencontrée | Décision méthodologique (Ce que je fais SI) | Alternative (Ce que je fais SI NON) |
| :--- | :--- | :--- |
| **Un modèle Deep Learning (LSTM / GRU / TFT) est envisagé** | **SI** le modèle arborescent atteint un plafond de performance et que la séquence temporelle montre des dépendances longues complexes : tester un LSTM léger ou N-BEATS. | **SI NON** (cas le plus probable sur ce volume de 52k lignes) : **Écarter le Deep Learning**. Les Gradient Boosted Trees surpassent régulièrement les réseaux récurrents sur les compétitions de séries temporelles tabulaires hétérogènes. |
| **Sous-estimation chronique des pics de demande** | **SI** le modèle écrase les pics en prédisant la moyenne : changer la fonction de perte pour une quantile loss ($\tau = 0.7$ ou $\tau = 0.8$) ou une asymétrie favorable au surstock de sécurité. | **SI** l'erreur est centrée : conserver la fonction de perte MAE/L1. |

---

### Ce que je juge INUTILE ou NÉFASTE à cette étape :
* ❌ **Faire du Deep Learning lourd (Transformers pour séries temporelles / PatchTST) :** Très gourmand en calcul, difficile à régler, sujet au sur-apprentissage sur 52k lignes et sans apport prouvé face à un LightGBM bien calibré.
* ❌ **Utiliser des modèles ARIMA univariés indépendants pour chaque série :** Ajuster 427 modèles ARIMA individuels (un par couple) prendrait un temps infini, ne partagerait aucune information entre services, et s'effondrerait sur les séries intermittentes.

---

## 6. Phase 5 : Traduction Métier & Recommandations Hospitalières (Gestion des Stocks)

La valeur d'un Data Scientist en santé réside dans sa capacité à **transformer un vecteur de prédictions numériques en décisions opérationnelles sécurisantes**.

### Ce que je fais concrètement :
1. **Classification ABC / Criticité thérapeutique :**
   * **Classe A :** Les 20% des médicaments représentant 80% des volumes ou d'importance vitale immédiate (surveillance continue, seuils de sécurité renforcés).
   * **Classe B :** Médicaments intermédiaires (gestion automatisée).
   * **Classe C :** Médicaments à faible rotation mais indispensables en cas de pathologie rare.
2. **Calcul des Stocks de Sécurité ($SS$) et Points de Commande ($ROP$) :**
   * Détermination du stock de sécurité par la formule :
     $$SS = z \times \sqrt{L \cdot \sigma_D^2 + D^2 \cdot \sigma_L^2}$$
     *(où $z$ est le facteur de niveau de service ciblé, ex: $99\%$ pour les réanimations, $L$ le délai de livraison des grossistes répartiteurs abidjanais, et $\sigma_D$ l'incertitude résiduelle de notre modèle de prévision).*
   * Grâce à notre modèle, $\sigma_D$ diminue (réduction de l'erreur résiduelle), ce qui permet de **réduire le stock de sécurité sans augmenter le risque de rupture**.
3. **Tableau de bord décisionnel (KPIs) :**
   * Indice de rotation des stocks, taux de service estimé, économie potentielle sur les rebuts de péremption.

---

### Ce que je juge INUTILE ou NÉFASTE à cette étape :
* ❌ **Se limiter à livrer un fichier CSV de soumission sans volet décisionnel :** Le jury académique et l'équipe médicale de Cocody évaluent la pertinence hospitalière, pas seulement le score Kaggle/Zindi.
* ❌ **Proposer une politique de stock uniforme pour tous les médicaments :** Appliquer la même marge de sécurité à des seringues jetables et à un anticancéreux à conservation cryogénique est une faute professionnelle logistique.

---

## 7. Phase 6 : Conception des Livrables Académiques & Compétition

Conformément au cahier des charges, chaque livrable doit répondre à un standard industriel et universitaire :

```mermaid
flowchart LR
    A["Données Brutes (Train/Test)"] --> B["Notebook EDA & Nettoyage"]
    B --> C["Pipeline ML & Backtesting"]
    C --> D["Fichier Soumission CSV (Robuste)"]
    C --> E["Dashboard Streamlit (Pilotage)"]
    C --> F["Rapport Écrit & Recommandations"]
    F --> G["Diaporama de Soutenance"]
    C --> H["Note Réflexive Usage IA"]
```

1. **Notebook reproductible (`EDA.ipynb` & `Modeling.ipynb`) :**
   * Code modulaire, cellules documentées avec Markdown, graphiques explicatifs, temps d'exécution optimisé (`%%time`).
2. **Dépôt GitHub structuré :**
   * Architecture propre (`data/`, `notebooks/`, `src/`, `dashboard/`, `README.md`, `requirements.txt`).
3. **Dashboard Interactif (Streamlit) :**
   * Sélection dynamique par médicament / service.
   * Visualisation de l'historique et des prévisions avec intervalle de confiance.
   * Jauges d'alerte rupture / surstock.
4. **Note réflexive sur l'usage de l'IA (Obligation officielle) :**
   * Transparence totale : Outils utilisés (Claude, ChatGPT, GitHub Copilot).
   * Cas d'usage : Génération de templates, vérification de regex sur dates, exploration d'arbres de décision.
   * Arbitrages critiques : Propositions génériques de l'IA rejetées (ex: proposition d'ARIMA ou d'imputation globale par la moyenne) et corrections humaines validées.

---

## 8. Synthèse du Plan d'Exécution Calendaire Recommandé

| Étape | Actions prioritaires | Livrable intermédiaire produit |
| :---: | :--- | :--- |
| **Étape 1** | Nettoyage des dates hybrides, imputation fine des NaN, typologie Croston | `Code/01_EDA_et_Nettoyage.ipynb` |
| **Étape 2** | Mise en place de la validation croisée glissante temporelle (Time-Series CV) | Baseline MAE validée |
| **Étape 3** | Création des features temporelles, calendaires et d'activité hospitalière | Matrice de features d'entraînement |
| **Étape 4** | Entraînement LightGBM / CatBoost + Tuning Optuna + Clipping $\ge 0$ | Première soumission `submission_v1.csv` |
| **Étape 5** | Ensembling des modèles + Validation de non-dérive | Soumission finale stabilisée |
| **Étape 6** | Calcul des stocks de sécurité, ROP et rédaction du dashboard Streamlit | `dashboard/app.py` |
| **Étape 7** | Rédaction du rapport final, des slides et de la note sur l'IA | Rapport PDF & Diaporama |

