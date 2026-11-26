# 💡 Hypothèses Préalables de Modélisation — Cycle 01 (Équipe Alpha)
**Projet :** PharmaStock — Optimisation des Stocks Hospitaliers (CHU de Cocody)  
**Équipe :** Équipe Alpha (Gradient Boosting & Feature Engineering Avancé)  
**Auteur :** `@analyst_alpha` (Data Analyst)  
**Destinataires :** `@mle_alpha` (ML Engineer), `@submitter_alpha` (Soumetteur), `@orchestrator`  
**Date :** 2026-11-07  
**Statut :** Formellement validé avant tout codage du pipeline  

---

## 🎯 Cadrage et Contexte Analytique

Conformément à la charte méthodologique `AGENTS.md` et au protocole `startcycle.md`, l'ingénieur Machine Learning a **interdiction formelle de coder sans une fiche d'hypothèses validée**. 

L'audit exploratoire approfondi a révélé une propriété fondamentale du dataset :
1. **La Pseudo-Intermittence résolue** : L'apparent éparpillement en 427 couples médicament-service dans `pharmastock_train.csv` résulte uniquement d'hétérogénéités typographiques (variantes de casse, espaces parasites, tirets). Après standardisation canonique (`str.strip().upper().replace('-', '')`), le dataset révèle un **panel parfaitement dense et régulier de 59 couples médicament-service** observés quotidiennement sur 882 jours (du 01/01/2022 au 31/05/2024), soit un taux de complétude de 99.95%.
2. **Structure du Test Set (Juin 2024)** : Les 1 770 lignes de `pharmastock_test.csv` correspondent exactement à ces **59 mêmes couples observés chaque jour pendant les 30 jours du mois de juin 2024** ($30 \times 59 = 1 770$), dans un ordre rigoureusement constant.
3. **Métrique Cible** : MAE (Mean Absolute Error) et WAPE (Weighted Absolute Percentage Error), avec contrainte stricte de non-négativité ($\ge 0$).

Sur la base de ces observations factuelles et quantifiées, les 4 hypothèses formelles ci-dessous sont formulées pour guider l'architecture du pipeline de modélisation de l'Équipe Alpha.

---

## 📌 Hypothèse $H_1$ : Structuration Forte par le Profil Intra-Hebdomadaire (Effet Weekend Hospitalier)

### 1. Énoncé Précis
L'activité hospitalière du CHU de Cocody présente une chute systématique et majeure de consommation de médicaments durant le week-end (samedi et dimanche) par rapport aux jours ouvrés (lundi à vendredi), commune à tous les services hospitaliers. L'intégration d'indicateurs calendaires hebdomadaires permettra au gradient boosting de capturer ce décrochage structurel.

### 2. Justification Chiffrée (Données Train)
- **Consommation moyenne en semaine (Lundi à Vendredi)** : **7.926 unités/couple/jour** (médiane = 7.0 u., écart-type = 4.40). Le plateau d'activité est quasi-constant : Lundi (7.91), Mardi (7.91), Mercredi (7.91), Jeudi (7.89), Vendredi (7.95).
- **Consommation moyenne le week-end (Samedi et Dimanche)** : **5.799 unités/couple/jour** (Samedi = 5.81 u., Dimanche = 5.76 u., médiane = 6.0 u., écart-type = 3.55).
- **Ampleur de la baisse** : **-26.83% de contraction** durant le week-end ($p < 10^{-15}$).
- **Universalité intra-hospitalière** : La baisse affecte l'ensemble des 10 services hospitaliers :
  - `SRV005` (Hospitalisation / Réanimation lourde) : de 11.34 u. à 8.44 u. (-25.52%)
  - `SRV002` : de 8.62 u. à 6.42 u. (-25.55%)
  - `SRV001` : de 8.21 u. à 6.04 u. (-26.47%)
  - `SRV007` : de 8.32 u. à 6.04 u. (-27.33%)
  - `SRV009` (Consultations externes) : de 6.21 u. à 4.48 u. (-27.81%)
- **Impact sur la validation locale (Fold Mai 2024, 31 jours)** :
  L'application d'un simple facteur multiplicatif de jour de semaine sur la moyenne historique fait chuter la MAE de **1.3942 à 1.1017** (gain de **+20.98% d'amélioration**) et le WAPE de **17.91% à 14.15%**.
- **Spécificité du Test Set (Juin 2024)** : Juin 2024 compte exactement **10 jours de week-end** (5 samedis et 5 dimanches, soit 33.3% du mois contre 28.5% en moyenne). La capture de cet effet est donc un levier de gain majeur sur le Leaderboard.

### 3. Traduction Technique pour `@mle_alpha`
- **Features à créer obligatoirement** :
  - `dow` : Jour de la semaine (entier de 0=Lundi à 6=Dimanche).
  - `is_weekend` : Indicateur binaire (1 si `dow` $\in \{5, 6\}$, 0 sinon).
  - `sin_dow` et `cos_dow` : Encodage cyclique trigonométrique $\sin(2\pi \cdot \text{dow}/7)$ et $\cos(2\pi \cdot \text{dow}/7)$.
  - `srv_x_weekend` : Encodage croisé ou capture naturelle par split LightGBM entre service et indicateur de week-end.

### 4. Critère Formel de Validation / Réfutation
- **Critère de Validation** : L'introduction des variables calendaires hebdomadaires dans le modèle LightGBM par rapport à un modèle sans variables calendaires doit réduire la MAE locale temporelle (sur le pli de test de mai 2024) d'au moins **10.0%** (seuil empirique attendu $> 15\%$).
- **Critère de Réfutation** : Réduction de la MAE $< 3.0\%$ ou dégradation du score.

---

## 📌 Hypothèse $H_2$ : Décomposition Inter-Séries & Target Encoding Sans Fuite (Lags $\ge 30$ Jours)

### 1. Énoncé Précis
La variabilité de la consommation est très majoritairement gouvernée par l'identité canonique du couple `(id_medicament, id_service)` plutôt que par des fluctuations temporelles aléatoires. L'intégration de statistiques historiques agrégées par couple, médicament et service (décalées de $\ge 30$ jours pour garantir l'absence totale de fuite d'information sur l'horizon de 30 jours de juin 2024) stabilisera les prédictions et constituera le socle de performance prédictive.

### 2. Justification Chiffrée (Données Train)
- **Hétérogénéité des couples** : Les moyennes historiques quotidiennes des 59 couples s'échelonnent de **2.85 unités/jour** (`MED017_SRV001`) à **20.07 unités/jour** (`MED004_SRV005`), soit un facteur de variation de **1 à 7**.
- **Variance inter-couples** : L'écart-type inter-couples est de $\sigma_{inter} = 3.34$, soit près de la moitié de l'amplitude globale de la demande ($\mu = 7.32$).
- **Gain empirique univarié (Fold Mai 2024)** :
  Remplacer la moyenne globale de l'hôpital ($\mu = 7.31$) par la moyenne historique propre à chaque couple fait chuter la MAE de **2.9481 à 1.3942** : un **gain massif de 52.71% de réduction d'erreur** (WAPE passant de 37.87% à 17.91%).
- **Structure d'autocorrélation temporelle** :
  L'analyse d'autocorrélation temporelle du signal hospitalier révèle une périodicité hebdomadaire puissante qui persiste à travers les mois :
  - Lag 7 jours : $r = 0.9266$
  - Lag 14 jours : $r = 0.8978$
  - Lag 21 jours : $r = 0.8637$
  - Lag 28 jours : $r = 0.8279$
  - **Lag 35 jours ($t-35$, soit 5 semaines exactes)** : **$r = 0.7873$**
  - À l'inverse, un lag 30 jours ($r = 0.3423$) ou 31 jours ($r = 0.3352$) est deux fois moins corrélé car il brise l'alignement du jour de la semaine. Le lag 35 est **strictement supérieur à l'horizon de 30 jours** et donc 100% sans fuite d'information temporelle.

### 3. Traduction Technique pour `@mle_alpha`
- **Pré-requis absolu** : Standardiser au préalable `id_medicament` et `id_service` via `str.strip().upper().replace('-', '')` pour regrouper les données sur les 59 couples canoniques réels.
- **Features de Target Encoding sans fuite** (calculées strictement sur l'historique antérieur à la fenêtre de prévision de 30 jours) :
  - `pair_hist_mean`, `pair_hist_std`, `pair_hist_median` : Statistiques descriptives historiques par couple.
  - `med_hist_mean`, `srv_hist_mean` : Effets principaux séparés du médicament et du service.
  - `lag_35` : Valeur de consommation du couple à $t-35$ (même jour de la semaine 5 semaines plus tôt).
  - `lag_42` : Valeur de consommation du couple à $t-42$ (même jour de la semaine 6 semaines plus tôt).
  - `rolling_mean_7d_lag30` : Moyenne glissante sur 7 jours calculée sur $[t-37, t-30]$.

### 4. Critère Formel de Validation / Réfutation
- **Critère de Validation** : L'adjonction des features de target encoding et de lags multi-semaines ($\ge 30$ jours) doit réduire la MAE locale temporelle d'au moins **5.0%** par rapport à un modèle exploitant uniquement les identifiants catégoriels bruts.
- **Critère de Réfutation** : Gain sur la MAE $< 2.0\%$ ou instabilité de variance en validation.

---

## 📌 Hypothèse $H_3$ : Fonction de Perte Alignée L1 (MAE) et Clipping Post-Inférence $\ge 0$

### 1. Énoncé Précis
La métrique officielle étant la MAE / WAPE et la distribution de la cible présentant une forte asymétrie positive ($Skewness = 6.63$, $Kurtosis = 192.2$) ponctuée de pics épidémiques réels (jusqu'à 216 u.), une fonction de perte arborescente directement alignée L1 (`regression_l1` / MAE) ou robuste (Huber / Tweedie) surclassera la fonction de perte quadratique standard L2 (MSE). De plus, la contrainte physique absolue de distribution de soins impose un seuillage strict `prediction.clip(lower=0)` pour neutraliser les distorsions induites par les retours de stock passés.

### 2. Justification Chiffrée (Données Train)
- **Asymétrie et valeurs extrêmes** :
  - 99% des consommations sont $\le 21$ unités, mais le maximum culmine à 216 unités (notamment sur le couple `MED004_SRV005` qui concentre 4 des 5 plus forts pics de l'histoire hospitalière).
  - Sous fonction de perte L2 (MSE), les erreurs au carré pénalisent de manière disproportionnée ces pics sporadiques et tirent mécaniquement les prédictions médianes vers le haut, créant un biais de sur-estimation systématique coûteux en surstock et pénalisant sur la MAE.
  - Mathématiquement, le prédicteur optimal sous métrique MAE est la **médiane conditionnelle**, obtenue directement via l'objectif L1 (`regression_l1`).
- **Retours de stocks négatifs** :
  - 62 observations d'entraînement sont négatives (entre -21 et -2 unités). Ces valeurs représentent des retours logistiques vers la pharmacie centrale et non des actes de délivrance de soins.
  - La cible réelle sur le jeu de test est physiquement bornée : $Target \ge 0$.
  - Un modèle sans contrainte de positivité risque de produire des résidus aberrants en présence de combinaisons de features extrêmes.

### 3. Traduction Technique pour `@mle_alpha`
- **Algorithme prioritaire** : `lightgbm.LGBMRegressor` paramétré avec `objective='regression_l1'` (ou CatBoost avec `loss_function='MAE'`).
- **Modèle alternatif de contrôle** : `objective='huber'` (compromis L1/L2) ou `objective='tweedie'` (gestion de variance Poisson-Gamma).
- **Contrainte post-inférence obligatoire** :
  ```python
  prediction = np.clip(raw_prediction, 0.0, None)
  ```

### 4. Critère Formel de Validation / Réfutation
- **Critère de Validation** : Le modèle LightGBM entraîné avec `objective='regression_l1'` doit afficher une MAE locale temporelle inférieure d'au moins **3.0%** par rapport au modèle identique entraîné avec `objective='regression'` (MSE standard).
- **Critère de Réfutation** : Différence de MAE $< 1.0\%$ ou supériorité de la perte quadratique L2.

---

## 📌 Hypothèse $H_4$ (Complémentaire) : Profil Saisonnier du Mois de Juin & Impact Tabaski 2024

### 1. Énoncé Précis
Le mois de juin présente une contraction saisonnière annuelle régulière par rapport au mois de mai (coïncidant à Abidjan avec le pic pluviométrique de la grande saison des pluies et la diminution des actes opératoires programmés), ainsi qu'une perturbation calendaire spécifique due à la fête de la Tabaski (Aïd al-Adha) fixée au 16-17 juin 2024. L'ajustement saisonnier préviendra une sur-estimation globale du volume sur le test set.

### 2. Justification Chiffrée (Données Train)
- **Stabilité de la contraction Mai $\rightarrow$ Juin** :
  - Année 2022 : Moyenne Mai = 6.33 u./j $\rightarrow$ Moyenne Juin = 5.37 u./j (**-15.23% de baisse**).
  - Année 2023 : Moyenne Mai = 7.02 u./j $\rightarrow$ Moyenne Juin = 5.97 u./j (**-14.97% de baisse**).
  - Le ratio de transition Mai $\rightarrow$ Juin est remarquablement stable : **0.850** ($\pm 0.002$).
- **Projection pour Juin 2024** :
  - Mai 2024 affiche une moyenne de 7.78 u./j. En appliquant le coefficient de contraction historique de 0.850, la moyenne attendue en juin 2024 se situe à **6.61 unités/jour** (soit une projection de volume total d'environ 11 700 unités sur l'ensemble des 1 770 prédictions de test).
  - Sans prise en compte de cette saisonnalité, une simple extrapolation des données récentes conduirait à prédire ~13 800 unités, générant un biais massif de surstock (+18%).
- **Fête de la Tabaski 2024** :
  - Dimanche 16 juin et Lundi 17 juin 2024 (lignes 885 à 1002 de `pharmastock_test.csv`).
  - En 2023 (28-29 juin), la Tabaski a entraîné un report de consultations sur les services ambulatoires (`SRV009`, `SRV008`), tandis que le service d'urgence/réanimation `SRV005` a maintenu une consommation élevée (+9.8%).

### 3. Traduction Technique pour `@mle_alpha`
- **Features calendaires macro** :
  - `month` : Entier (fixé à 6 pour le test set).
  - `is_holiday` : Indicateur binaire (1 pour le 16 et 17 juin 2024, 0 sinon).
  - Intégrer l'historique complet (2022, 2023, 2024) dans le dataset d'entraînement pour permettre aux splits de profondeur de LightGBM d'apprendre l'interaction entre `month == 6` et le niveau de base.

### 4. Critère Formel de Validation / Réfutation
- **Critère de Validation** : La moyenne des prédictions générées sur le test set de juin 2024 doit être comprise dans l'intervalle physiquement cohérent $[6.30, 6.95]$ unités/jour. Un modèle sans ajustement saisonnier produisant une moyenne $> 7.40$ u./j sera considéré comme sur-estimant la demande hospitalière.
- **Critère de Réfutation** : Déviation de la moyenne globale de plus de 15% par rapport à la cible projetée (6.61 u./j).

---

## 📋 Matrice Récapitulative des Hypothèses & Directives d'Implémentation

| Réf. | Hypothèse Clé | Phénomène Observé | Features / Paramètres ML | Seuil de Validation Locale |
| :--- | :--- | :--- | :--- | :--- |
| **$H_1$** | **Effet Weekend** | Chute de **-26.83%** de la demande les samedis et dimanches. | `is_weekend`, `dow`, encodages cycliques $(\sin, \cos)$, interaction `srv_x_weekend`. | $\Delta \text{MAE} \ge 10.0\%$ vs sans calendrier. |
| **$H_2$** | **Panel & Target Encoding** | Ratio 1 à 7 entre couples (2.85 à 20.07 u./j). Autocorrélation à 35 jours = 0.7873. | Nettoyage canonique 59 couples, Target encoding anti-leakage, `lag_35`, `rolling_mean_7d_lag30`. | $\Delta \text{MAE} \ge 5.0\%$ vs IDs bruts. |
| **$H_3$** | **Perte L1 & Positivité** | Asymétrie skew=6.63, pics extrêmes à 216 u., 62 retours négatifs. | Objective `regression_l1` (MAE) dans LightGBM, `prediction.clip(lower=0)`. | $\Delta \text{MAE} \ge 3.0\%$ vs MSE L2. |
| **$H_4$** | **Saisonnalité Juin / Tabaski** | Baisse récurrente de -15.0% de Mai à Juin. Tabaski les 16-17 juin. | Variable `month`, indicateur `is_holiday`, entraînement multi-années (2022-2024). | Prédiction moyenne $\in [6.30, 6.95]$ u./j. |

---

*Fiche d'hypothèses transmise officiellement à `@mle_alpha` pour amorcer l'implémentation du pipeline de modélisation du Cycle 01.*
