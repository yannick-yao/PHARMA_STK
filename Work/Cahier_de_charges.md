# Cahier des Charges — Projet PharmaStock

**Challenge / Projet Data Science : Optimisation de la Gestion des Stocks de Médicaments**  
**Cadre :** Hôpital Général Universitaire de Cocody  

---

## 1. Contexte Métier & Enjeux

La pharmacie de l'**Hôpital Général Universitaire de Cocody** joue un rôle central et critique : elle assure l'approvisionnement continu et la disponibilité immédiate de l'ensemble des médicaments requis pour la prise en charge des patients.

Cependant, la gestion de ces stocks fait face à plusieurs défis majeurs :
- **Diversité des médicaments et complexité logistique** : Large catalogue de références avec des contraintes spécifiques de conservation et de péremption.
- **Variabilité de la demande** : Fluctuations de la consommation selon les services hospitaliers, les périodes, les pathologies et les flux de patients.
- **Double contrainte critique (Rupture vs Surstock)** :
  - *Le risque de rupture* met en péril la continuité et la qualité des soins des patients.
  - *Le risque de surstock* engendre des surcoûts d'immobilisation financière, d'encombrement des espaces de stockage et des pertes nettes dues aux dates de péremption.

Pour répondre à cette problématique, la pharmacie dispose d'un historique de consommation journalière/périodique. L'enjeu est d'exploiter la Data Science et le Machine Learning pour analyser les dynamiques de consommation, fiabiliser les prévisions de demande et rationaliser les décisions d'approvisionnement.

---

## 2. Objectifs du Projet

Le projet poursuit les objectifs analytiques, prédictifs et opérationnels suivants :

1. **Compréhension des enjeux métier** :
   - S'approprier les contraintes de gestion des stocks et de consommation hospitalière (flux inter-services, criticité des médicaments).
2. **Exploration et analyse approfondie des données (EDA)** :
   - Analyser les séries temporelles, identifier les tendances globales, saisonnalités et dynamiques de consommation.
   - Identifier les médicaments et catégories présentant des comportements atypiques ou sensibles (forte volatilité, consommation sporadique ou saisonnière).
3. **Modélisation prédictive de la demande** :
   - Concevoir, entraîner et comparer des modèles d'apprentissage automatique / séries temporelles capables d'estimer avec précision les volumes futurs consommés.
4. **Stratégie d'évaluation robuste** :
   - Mettre en place un protocole d'évaluation temporel pertinent (ex. TimeSeriesSplit, backtesting sans fuite d'information / data leakage) pour mesurer objectivement la précision des prévisions.
5. **Aide à la décision & Optimisation des stocks** :
   - Transformer les prévisions en leviers concrets pour la gestion des stocks (estimation des stocks de sécurité, seuils de réapprovisionnement, minimisation des ruptures et des rebuts).
   - Formuler des recommandations opérationnelles actionnables pour le personnel hospitalier et les pharmaciens gestionnaires.
6. **Reproductibilité & Soutenance** :
   - Livrer une solution robuste, traçable, modulaire et défendre les arbitrages méthodologiques et techniques retenus.

---

## 3. Données du Projet

Le référentiel de données s'articule autour des fichiers suivants :

- **`pharmastock_train.csv`** : Historique d'apprentissage contenant les consommations observées.
- **`pharmastock_test.csv`** : Données de test pour lesquelles les volumes doivent être prédits.
- **`pharmastock_data_dictionary.csv`** : Description des variables du jeu de données :
  - `id` : Identifiant unique de l'enregistrement.
  - `date` : Date de la consommation enregistrée (ou à prévoir).
  - `id_medicament` : Référence du médicament concerné.
  - `id_service` : Identifiant du service hospitalier consommateur.
  - `target` : Quantité consommée (variable cible à prédire sur le jeu de test).
- **`sample_submission.csv`** : Fichier modèle illustrant le gabarit de soumission attendu.

---

## 4. Livrables Attendus

Les livrables suivants sont requis dans le cadre de l'évaluation académique et technique du projet :

| Livrable | Description & Attendus |
| :--- | :--- |
| **1. Notebook reproductible** | Un notebook documenté et exécutable pas-à-pas présentant : l'exploration des données, le nettoyage et le feature engineering, la méthodologie prédictive, l'évaluation des performances et la synthèse des résultats. |
| **2. Dépôt GitHub** | Un dépôt structuré et propre contenant l'ensemble du code source, les scripts, les dépendances (ex. `requirements.txt` / environnement virtuel) et un `README.md` complet détaillant l'architecture du projet et les instructions d'exécution. |
| **3. Rapport de projet** | Synthèse écrite structurée couvrant : la compréhension de la problématique, la démarche méthodologique, les résultats comparatifs, les limites/biais identifiés et les recommandations opérationnelles pour la pharmacie. |
| **4. Support de Présentation** | Diaporama synthétique et professionnel pour soutenir et défendre la démarche, les métriques et les recommandations devant le jury. |
| **5. Dashboard interactif** | Application / tableau de bord (ex. Streamlit / Dash / PowerBI) permettant le suivi visuel des KPIs de consommation, de prévision et d'état des stocks pour le pilotage hospitalier. |
| **6. Note sur l'usage de l'IA** | Note réflexive expliquant comment les outils d'IA (LLMs, assistants de code, etc.) ont été mobilisés au cours du challenge : outils sollicités, cas d'usage, propositions validées, ajustées ou rejetées, et gain réel apporté à la démarche. |

> *Note : Ces livrables sont collectés à destination de l'école/jury et ne font pas l'objet d'une notation automatisée par la plateforme.*

---

## 5. Modalités et Règles de Soumission

Les soumissions de prédictions sur la plateforme de compétition doivent strictement respecter les règles ci-après :

### 5.1 Format du Fichier de Soumission
- **Type de fichier** : Format CSV exclusivement.
- **Colonnes obligatoires** : Exactement deux colonnes nommées :
  - `id`
  - `prediction`
- **Exemple de structure attendue** :
  ```csv
  id,prediction
  CONS0052039,8.4
  CONS0052040,15.2
  CONS0052041,6.7
  ```

### 5.2 Règles de Conformité et Validation
- **Complétude & Unicité** : Chaque identifiant `id` présent dans le jeu de test doit figurer **une seule et unique fois**. Aucun identifiant ne doit manquer, aucun ne doit être en doublon.
- **Valeurs de prédiction** :
  - Doivent être impérativement numériques.
  - Doivent être **positives ou nulles** ($\ge 0$). Les valeurs négatives sont proscrites.
- **Causes de rejet immédiat** :
  - Présence de valeurs manquantes (`NaN`, `null`, chaînes vides).
  - Présence de colonnes supplémentaires ou nom de colonnes différent de `id` et `prediction`.
  - Prédictions non numériques ou format d'identifiant altéré.
- **Consommation de quota** : Seules les soumissions techniquement valides sont comptabilisées dans le quota limite quotidien de soumissions.

### 5.3 Évaluation et Classement (Leaderboard)
- **Leaderboard Public** : Le score affiché en direct pendant le déroulement du challenge est calculé sur un sous-ensemble public du jeu d'évaluation.
- **Leaderboard Privé** : Le classement final est calculé sur la partie privée (restante) du jeu d'évaluation, prévenant ainsi le sur-apprentissage (overfitting) sur le score public.

---

## 6. Organisation et Traçabilité des Sessions

Afin de garantir la continuité, la sauvegarde incrémentale et la reproductibilité du travail :
- Les artefacts de travail, points d'étape, checkpoints de modèles, logs de prédiction et résumés de sessions seront archivés méthodiquement dans le dossier dédié :
  ```
  d:\Workspace\PROJET DATAPROJECTLAB\artefacts_session\
  ```
- Chaque étape clé fera l'objet d'un rapport de validation consigné pour faciliter la rédaction ultérieure du rapport final et de la présentation.

