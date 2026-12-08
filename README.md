# IFT3700 – GRP10 – Projet NHL (Étape 1)

## Installation

```bash
python -m pip install -r requirements.txt
```

## Tâche 1 — Acquisition des données

Le script `download_nhl_data.py` télécharge les données play-by-play de la LNH pour les saisons 2016–17 à 2023–24, incluant la saison régulière et les séries éliminatoires.

### Lancement

Depuis la racine du projet, exécuter :

```bash
python download_nhl_data.py
```

Le script récupère les identifiants des matchs à partir des calendriers des équipes, élimine les doublons, puis télécharge les données play-by-play de chaque match à partir de l’API de la LNH.

Les fichiers JSON sont enregistrés dans `data/raw/<saison>/`. Par exemple, les matchs de la saison 2016–17 sont enregistrés dans `data/raw/20162017/`.

Le script saute les fichiers déjà présents, ce qui permet de le relancer sans télécharger de nouveau les matchs déjà traités. Les identifiants des matchs dont le téléchargement échoue sont enregistrés dans `failed_ids.txt`, dans le dossier de la saison concernée.

Les données brutes sont exclues du dépôt Git avec `.gitignore`, car elles peuvent être recréées en exécutant le script.

IA: Pour la tâche 1, j’ai utilisé ChatGPT pour m’aider à concevoir le script de téléchargement et à organiser sa logique : récupérer les identifiants des matchs, éliminer les doublons, télécharger les fichiers JSON et reprendre le téléchargement sans retraiter les fichiers déjà présents. 


## Tâche 2 – Outil de débogage interactif

L'outil permet de parcourir les événements d'une partie (saison, type de partie, partie, événement) et de voir leurs coordonnées sur une patinoire.

### Prérequis

1. Télécharger les données avec le script de la tâche 1 (à la racine du projet) :
```bash
   python download_nhl_data.py
```
   Les fichiers JSON sont placés dans `data/raw/<saison>/` (ex. `data/raw/20162017/2016020001.json`).
2. L'image de la patinoire doit être dans `figures/nhl_rink.png` (si elle est absente, une patinoire simple est dessinée à la place).

### Lancement

1. Ouvrir `tache2_interactive_tool/jupyter_notebook.ipynb` (dans VS Code, avec l'extension Jupyter, ou avec `jupyter notebook`).
2. Choisir un noyau Python où les dépendances sont installées.
3. Exécuter la cellule :
```python
   import interactive_tool
   interactive_tool.start()
```
 IA : Pour la tache 2,demander de generer le code pour cette tache et fourni une capture de l'exemple de l'énoncé et demandé de reproduire ses dimensions et sa mise en page (patinoire de -100 à 100 pieds en x et de -42.5 à 42.5 en y, noms des équipes au-dessus, axes en « feet »). M'a egalement guide pour setup Jupyter sur VS Code

## Tâche 3 – TidyData

Transforme les JSON bruts en DataFrame pandas (une ligne par tir ou but, tirs de barrage exclus).

### Lancement

Après avoir téléchargé les données (`python download_nhl_data.py`), à la racine du projet :

```bash
python tache3_tidydata.py
```

Le script construit le DataFrame de la saison 20162017, affiche les 10 premières lignes, le nombre d'événements et le nombre de valeurs manquantes par colonne.

Dans un notebook ou un autre script :

```python
from tache3_tidydata import season_to_df
df = season_to_df("20162017")
```
IA : Pour la tâche 3,Claude a proposé un code qui vérifie d'abord les vrais noms de champs. Nous avons exécuté ce script sur un vrai fichier JSON et collé la sortie dans la conversation, puis Claude a écrit le code final d'après ces champs. 


## Tâche 4 — Visualisations simples

Le script `tache4_visualizations.py` produit trois figures pour analyser les tirs et les buts dans la LNH.

### Exécution

Depuis la racine du projet, exécuter :

```bash
python tache4_visualizations.py
```

Les figures sont enregistrées dans le dossier `Figures/` :

- `Figures/task4_q1_20182019.png` : compare le nombre de tirs, le nombre de buts et le pourcentage de buts par type de tir pendant la saison 2018–19.
- `Figures/task4_q2_goal_probability_by_distance.png` : compare le pourcentage de tirs qui se terminent par un but selon la distance, pour les saisons 2018–19, 2019–20 et 2020–21.
- `Figures/task4_q3_goal_percentage_distance_and_type.png` : présente le pourcentage de buts selon la distance et le type de tir pendant la saison 2018–19.

### Résultats

Pendant la saison 2018–19, le tir du poignet (*wrist shot*) est le type de tir le plus fréquent. Toutefois, le nombre de tirs et le pourcentage de buts mesurent des aspects différents : les tirs de type *tip-in* et *deflected* ont des pourcentages de buts plus élevés dans les données analysées.

Pour les trois saisons comparées, les tirs pris près du filet ont généralement un pourcentage de buts plus élevé. Ce pourcentage diminue avec la distance. Les variations observées pour certaines distances éloignées doivent être interprétées avec prudence, car elles peuvent dépendre du nombre de tirs dans ces catégories.

IA: j’ai utilisé ChatGPT pour m’aider à écrire et à corriger le script de visualisation, notamment pour créer les graphiques sur les types de tirs, la distance et le pourcentage de buts. 


## Tâche 5 — Visualisations avancées : cartes de tirs

### Objectif

Cette tâche consiste à créer **cinq cartes interactives des tirs offensifs**, une pour chaque saison de 2016-17 à 2020-21. Elles permettent de sélectionner une équipe et de comparer ses tirs à la moyenne de la LNH selon leur emplacement sur la patinoire.

Le code est regroupé dans `task5_shot_maps/`,Les cartes et les fichiers de validation sont générés dans `task5_outputs/html/`.

### Méthode

Les données proviennent de la tâche 3 avec `game_to_df`. Les coordonnées sont ajustées pour que toutes les équipes attaquent vers la droite, en utilisant les informations des événements et le sens d'attaque.

La zone offensive est divisée en **cases de 5 × 5 pieds**. Pour chaque case, on calcule :

```text
taux_ligue = tirs_ligue / (2 × matchs_ligue)
taux_équipe = tirs_équipe / matchs_équipe
excédent = taux_équipe - taux_ligue
```

Le rouge indique un surplus de tirs par rapport à la ligue et le bleu, un déficit. La même échelle est utilisée pour les cinq saisons.

Deux affichages sont disponibles :
- **Valeurs brutes** : résultats exacts pour chaque case.
- **Carte lissée** : version plus facile à lire, avec un filtre gaussien qui conserve le total des valeurs.

### Exécution

Depuis la racine du projet :

```bash
python -m pip install -r requirements.txt
python -m task5_shot_maps.download --workers 2
python -m task5_shot_maps.generate --data-dir data/raw --output-dir task5_outputs/html
python -m task5_shot_maps.validate --data-dir data/raw --output-dir task5_outputs/html
python -m pytest tests/task5 -q
```

Les cinq fichiers HTML générés sont interactifs et fonctionnent hors ligne. Les résultats des vérifications sont enregistrés dans `generation.json` et `validation_report.json`.

### Tests et validation

Les **21 tests ont réussi** et la validation des cinq saisons confirme que les cartes fonctionnent correctement.

Les vérifications portent notamment sur les coordonnées, les calculs, le lissage, les menus interactifs et la génération des fichiers.

Au total, seulement 13 coordonnées invalides ont été exclues. Les conflits de sens d'attaque ont été traités et documentés. Deux générations successives ont également produit des fichiers identiques.

### Limites

Les cartes montrent uniquement le **volume de tirs au but**, et non leur qualité ou leur probabilité de devenir un but. Les tirs manqués et bloqués ne sont pas inclus.

Les calculs utilisent une durée de 60 minutes par match, sans ajustement pour la prolongation. Les saisons écourtées de 2019-20 et 2020-21 peuvent aussi rendre certaines tendances moins représentatives.
### Utilisation de l'intelligence artificielle

L'intelligence artificielle a été utilisée comme outil d'assistance pour certaines parties de la tâche 5, notamment pour aider à la programmation et à la structuration du code des modules suivants :

- **`data.py`** : prépare et oriente les données.
- **`figure.py`** : construit les cartes interactives.
- **`generate.py`** : coordonne le pipeline et génère les fichiers.

L'IA a également été utilisée pour améliorer la mise en forme des fichiers README et corriger les fautes d'orthographe.

Le code a ensuite été compris et vérifié à l'aide des tests et des validations présentés précédemment afin de confirmer le bon fonctionnement des fonctionnalités.

## Étape 2 - Tâche 1 - Suivi des expériences avec Weights & Biases

### Configuration

- **Équipe W&B :** `IFT3700-2026-10` 
- **Projet :** `ift3700-milestone-2`.
- **Identifiants :** jamais dans le code. Chaque membre crée un fichier `.env` à la racine (exclu par `.gitignore`) :

  ```
  WANDB_API_KEY=<votre clé>
  WANDB_ENTITY=IFT3700-2026-10
  ```

### Ce qui est suivi

| Tâche | Expériences W&B | Contenu |
|---|---|---|
| 3 | `logreg_distance`, `logreg_angle`, `logreg_distance_angle` | métriques, modèle |
| 4 | `task4-wpg-v-wsh-2017021065` | artefact `wpg_v_wsh_2017021065` (DataFrame du match 2017021065) |
| 5 | `xgb_baseline`, `xgb_tuned_full`, `xgb_selected` | configuration, métriques, figures, modèle |
| 6 | `task6_<nom-du-modèle>` (tag `task-6`) | configuration, métriques, figures, modèle |
| 7 | `task7_test_evaluation` (tag `task-7`) | modèles utilisés, métriques, 8 figures, tableau |

### Registre de modèles (`wandb-registry-model`)

| Collection | Origine |
|---|---|
| `logreg_distance`, `logreg_angle`, `logreg_distance_angle` | Tâche 3 |
| `xgb_tuned_full`, `xgb_selected` | Tâche 5 |
| `task6_hgb_v2` | Tâche 6 (modèle final) |

### Reproduire les tâches 2 à 5 avec le suivi en ligne

```bash
python milestone2/Jalon2_tache2_features.py
python milestone2/Jalon2_tache3_baseline.py
python -m milestone2.generate_features --dataset --data-dir data/raw --output-dir milestone2_outputs --wandb-mode online --wandb-project ift3700-milestone-2
python -m milestone2.train_xgboost --dataset milestone2_outputs/task4_features_2016_2022.csv.gz --output-dir milestone2_outputs --tuning-iterations 8 --cv 3 --wandb-mode online --wandb-project ift3700-milestone-2
```

`generate_features` crée une nouvelle version de l'artefact `wpg_v_wsh_2017021065` à chaque exécution en ligne : ne le relancer en ligne qu'une seule fois.

---


## Étape 2 — Tâches 2 et 3

Le dossier `milestone2/` contient aussi `Jalon2_tache2_features.py` (caractéristiques de base et figures de la tâche 2) et `Jalon2_tache3_baseline.py` (modèles de base de la tâche 3). Les commandes se lancent depuis la racine du dépôt.

### Tâche 2 – Ingénierie des caractéristiques I

Le script construit le jeu de données des tirs (saisons régulières 2016-2017 à 2022-2023) avec la distance et l'angle par rapport au filet, le but (0/1) et le filet désert (0/1), puis produit les figures demandées. La saison 2023-2024 (jeu de test) n'est jamais lue.

Prérequis : avoir téléchargé les données (`python download_nhl_data.py`, fichiers dans `data/raw/<saison>/`) et avoir `tache3_tidydata.py` à la racine du projet.

```bash
python milestone2/Jalon2_tache2_features.py
```

Le script affiche le nombre d'événements sans `homeTeamDefendingSide`, le nombre de valeurs manquantes (distance, angle, filet désert) et les buts suspects (distance de plus de 100 pieds sur un filet non désert), à vérifier à la main sur la vidéo.

| Fichier | Contenu |
|---|---|
| `data/etape2_shots_train.csv` | Jeu de données des tirs (dossier `data/` non suivi par git) |
| `figures/etape2_t2_q1_distance_hist.png` | Histogramme de la distance (buts et non-buts) |
| `figures/etape2_t2_q1_angle_hist.png` | Histogramme de l'angle (buts et non-buts) |
| `figures/etape2_t2_q1_distance_angle_2d.png` | Histogramme 2D distance et angle |
| `figures/etape2_t2_q2_goal_rate_distance.png` | Taux de buts selon la distance |
| `figures/etape2_t2_q2_goal_rate_angle.png` | Taux de buts selon l'angle |
| `figures/etape2_t2_q3_goals_empty_net.png` | Buts selon la distance, filet désert ou non |

`homeTeamDefendingSide` est absent pour une partie des événements (anciennes saisons). Le sens d'attaque de chaque équipe est donc déduit, pour chaque partie et chaque période, du côté où elle prend la plupart de ses tirs.

### Tâche 3 – Modèles de base

Trois régressions logistiques (distance, angle, distance et angle) sont entraînées sur les saisons 2016-2017 à 2021-2022 et évaluées sur la saison 2022-2023 (validation). Elles sont comparées à un classificateur aléatoire.

Prérequis : avoir lancé la tâche 2 (le script lit `data/etape2_shots_train.csv`) et avoir accès à l'équipe W&B `IFT3700-2026-10`.

```bash
python milestone2/Jalon2_tache3_baseline.py
```

Pour tester sans envoyer de données à W&B : `WANDB_MODE=offline python milestone2/Jalon2_tache3_baseline.py`.

| Fichier | Contenu |
|---|---|
| `data/models/*.joblib` | Les 3 modèles (non suivis par git) |
| `figures/etape2_t3_roc.png` | Courbes ROC |
| `figures/etape2_t3_goal_rate.png` | Taux de buts selon le centile de probabilité |
| `figures/etape2_t3_cumulative_goals.png` | Proportion cumulée de buts |
| `figures/etape2_t3_reliability.png` | Diagramme de fiabilité (calibration) |

Chaque modèle est enregistré dans W&B comme une expérience (`logreg_distance`, `logreg_angle`, `logreg_distance_angle`) avec l'exactitude, l'AUC et le modèle en artefact.

## Déclaration d'utilisation de l'IA (tâches 2 et 3)

Le code des tâches 2 et 3 de l'étape 2 a été écrit avec l'aide de Claude (Anthropic), plus précisément avec le modèle Sonnet 5.5 :
- `milestone2/Jalon2_tache2_features.py` (distance, angle, filet désert, figures) ;
- `milestone2/Jalon2_tache3_baseline.py` (régressions logistiques, suivi W&B, figures) ;
- les sections « Tâches 2 et 3 » de ce `README.md`.

L'équipe a relu, réédité, exécuté et validé ce code et reste responsable de son contenu.

---

## Étape 2 — Tâches 4 et 5

Le dossier `milestone2/` ajoute les caractéristiques avancées et les expériences XGBoost demandées à l'étape 2, `milestone2.features` réutilise `tache3_tidydata.game_to_df` par l'adaptateur d'orientation existant, puis relit la liste complète `plays` afin d'associer à chaque tir l'événement immédiatement précédent.

Installation et génération de l'artefact local du match 2017021065 :

```bash
python -m pip install -r requirements.txt
python -m milestone2.generate_features --data-dir data/raw --output-dir milestone2_outputs
```

Après avoir téléchargé toutes les saisons 2016/17 à 2022/23, construire le jeu complet puis entraîner les modèles :

```bash
python -m milestone2.generate_features --dataset --data-dir data/raw --output-dir milestone2_outputs
python -m milestone2.train_xgboost --dataset milestone2_outputs/task4_features_2016_2022.csv.gz --output-dir milestone2_outputs --tuning-iterations 8 --cv 3 --wandb-mode offline
```

Pour W&B, définir `WANDB_API_KEY` et `WANDB_ENTITY`, puis ajouter `--wandb-mode online --wandb-project <projet>` aux deux commandes. Aucun secret n'est stocké dans le dépôt. Les modèles complet et sélectionné sont alors ajoutés au registre; le modèle de référence est seulement journalisé, conformément aux consignes.

Tests :

```bash
python -m pytest tests/milestone2 -q
```

L'exécution complète du 21 novembre 2026 a produit 520 564 observations. Sur la validation 2022/23 (81 990 observations), les AUC obtenues sont 0,7012 pour XGBoost distance-angle, 0,7488 pour le modèle complet réglé et 0,7428 après sélection de variables. Les quatre graphiques demandés et deux graphiques justificatifs sont sous `milestone2_outputs/figures/`. Les 9 tests propres à cette étape, ainsi que les 21 tests déjà présents, réussissent (30 tests au total). Le suivi W&B a été validé en mode hors ligne; l'authentification et la publication des liens restent à effectuer par l'équipe.

## Tâche 6 – Faites de votre mieux

### Fichiers

| Fichier | Rôle |
|---|---|
| `milestone2/evaluation.py` | Métriques (AUC, log loss, Brier, ECE, ratio xG/buts) et prédictions sauvegardées |
| `milestone2/task6_experiments.py` | Catalogue des tentatives (une fonction décorée par `@experiment`) |
| `milestone2/train_task6.py` | Programme principal (`list`, `build-dataset`, `run`, `figures`) |
| `milestone2/features.py` | Nouvelles caractéristiques (`NEW_FEATURE_COLUMNS`, `FEATURE_COLUMNS_V2`) |

### Tentatives

| Nom | Tentative | Description |
|---|---|---|
| `xgb_task5` | Référence | XGBoost réglé de la tâche 5, réutilisé tel quel (non envoyé à W&B) |
| `xgb_features_v2` | A | Hyperparamètres de la tâche 5, plus 7 nouvelles caractéristiques (filet désert, nombre de patineurs, domicile, équipe de l'événement précédent, écart au score avant le tir) |
| `xgb_tuned_v2` | B | Recherche aléatoire (log loss, validation croisée groupée par match, régularisation), valeurs manquantes gérées par XGBoost |
| `hgb_v2` | C | HistGradientBoosting (scikit-learn), catégories natives, arrêt précoce |
| `mlp_v2` | C | Réseau de neurones, normalisation par quantiles, arrêt précoce sur la log loss |
| `logreg_v2` | C | Régression logistique sur les 22 caractéristiques |
| `xgb_weighted_v2` | D | Pondération des buts (`scale_pos_weight`) |
| `xgb_isotonic_v2`, `xgb_sigmoid_v2` | D | Calibration isotonique ou sigmoïde, apprise sur 2021-22 |

### Commandes

```bash
# Lister les tentatives
python -m milestone2.train_task6 list

# Construire le jeu de données 2016-17 à 2022-23 avec les nouvelles caractéristiques (long)
python -m milestone2.train_task6 build-dataset

# Référence, puis les tentatives (une expérience W&B chacune)
python -m milestone2.train_task6 run --experiment xgb_task5
python -m milestone2.train_task6 run --experiment xgb_features_v2 xgb_tuned_v2 --wandb-mode online
python -m milestone2.train_task6 run --experiment logreg_v2 hgb_v2 mlp_v2 --wandb-mode online
python -m milestone2.train_task6 run --experiment xgb_weighted_v2 xgb_isotonic_v2 xgb_sigmoid_v2 --wandb-mode online

# Tableau récapitulatif de toutes les tentatives, puis les 4 figures du blogue
python -m milestone2.train_task6 figures
python -m milestone2.train_task6 figures --curves xgb_task5 xgb_features_v2 mlp_v2 xgb_isotonic_v2 --final hgb_v2
```

### Options de `run`

| Option | Effet |
|---|---|
| `--wandb-mode online` | Envoie l'expérience à W&B (`disabled` par défaut) |
| `--register` | Lie le modèle au registre (collection `task6_<nom>`) |
| `--param clé=valeur` | Option propre à la tentative, p. ex. `--param n_iter=20` (B) ou `--param base=xgb_tuned_v2` (D) |
| `--name <nom>` | Enregistre une variante sous un autre nom, p. ex. `--name xgb_weighted_isotonic` |

### Résultats

| Fichier | Contenu |
|---|---|
| `milestone2_outputs/task6/predictions/<nom-du-modèle>.csv.gz` | Probabilités de validation |
| `milestone2_outputs/task6/metrics/<nom-du-modèle>.json` | Métriques, paramètres, lien W&B |
| `milestone2_outputs/task6/figures/runs/` | Figures de chaque tentative (importance, réglage, courbe d'apprentissage, calibration) |
| `milestone2_outputs/task6/summary.md` | Tableau récapitulatif |
| `milestone2_outputs/figures/task6_*.png` | Les 4 figures du blogue |

### Ajouter une tentative

Ajouter une fonction dans `milestone2/task6_experiments.py` :

```python
@experiment("mon_essai", features=FEATURE_COLUMNS_V2, description="...", tags=("xgboost",))
def mon_essai(train, context):
    model = make_pipeline(context.features, {"n_estimators": 300})
    model.fit(train[context.features], train["is_goal"])
    return model, {"hyperparameters": {"n_estimators": 300}}
```

Elle est alors disponible avec `run --experiment mon_essai`.

---

## Tâche 7 – Évaluation sur l'ensemble de test

### Commande

```bash
python -m milestone2.evaluate_test
```

| Option | Effet |
|---|---|
| `--alias <version>` | Version prise dans le registre (`latest` par défaut) |
| `--registry <chemin>` | Préfixe du registre, si W&B demande le nom de l'organisation |
| `--bootstrap <n>` | Nombre de tirages pour les intervalles de confiance (500 par défaut, 0 pour désactiver) |
| `--source local --wandb-mode disabled` | Essai avec les modèles du disque, sans W&B |

### Résultats

| Fichier | Contenu |
|---|---|
| `milestone2_outputs/figures/task7_regular_*.png` | 4 figures, saison régulière (5 courbes chacune) |
| `milestone2_outputs/figures/task7_playoffs_*.png` | 4 figures, séries |
| `milestone2_outputs/task7/summary.md` | Données, métriques avec intervalles de confiance à 95 % (bootstrap sur les matchs), écarts avec le modèle final, comparaison validation / test |
| `milestone2_outputs/task7/metrics.csv` | Toutes les métriques |
| `milestone2_outputs/task7/predictions/` | Probabilités de chaque modèle (validation, saison régulière, séries) |
| `milestone2_outputs/task7/run.json` | Versions des modèles évalués et lien W&B |

---

## Fichiers exclus du dépôt

Ces fichiers sont volumineux ou recalculables (voir `.gitignore`) :

```
.env
milestone2_outputs/task6_features_*.csv.gz
milestone2_outputs/task6/models/
milestone2_outputs/task7/test_features_*.csv.gz
milestone2_outputs/task7/downloaded_models/
```

Les modèles eux-mêmes sont conservés dans W&B.

## Déclaration d'utilisation de l'IA

Une grande partie du code des tâches 6 et 7 et leurs tests ont été écrits avec l'aide de Claude (Anthropic), plus précisément avec le modèle Opus 5.5 :
- `milestone2/evaluation.py`, `milestone2/task6_experiments.py`, `milestone2/train_task6.py`, `milestone2/evaluate_test.py` ;
- `tests/milestone2/test_task6.py`, `tests/milestone2/test_evaluate_test.py` ;
- les modifications de `features.py`, `models.py`, `wandb_tracking.py` et `Jalon2_tache2_features.py` (séries, prolongations, nouvelles caractéristiques).

L'équipe a relu, réédité, exécuté et validé ce code et reste responsable de son contenu.


## Tâche 8 — Comparaison avec TabFM

Cette tâche compare TabFM aux modèles évalués à la tâche 7, notamment le modèle XGBoost réglé à la tâche 5 et le modèle HistGradientBoosting de la tâche 6. Les modèles sont évalués sur les tirs de la saison 2023-2024, séparément pour la saison régulière et les séries éliminatoires.
### Fichiers

| Fichier | Contenu |
|---|---|
| `milestone2_tache8.ipynb` | Préparation des données, prédictions et comparaison des modèles |
| `milestone2_outputs/task8/metrics.csv` | Métriques des modèles pour les deux ensembles de test |
| `milestone2_outputs/task8/figures/` | Huit figures comparant les modèles : quatre pour la saison régulière et quatre pour les séries |
| `milestone2_outputs/task8/*_xgb_predictions.csv` | Probabilités prédites par le modèle XGBoost réentraîné |
| `milestone2_outputs/task8/*_tabfm_predictions.csv` | Probabilités prédites par TabFM |
| `milestone2_outputs/task8/timings.json` | Temps mesurés et paramètres de l'expérience |

### Configuration de l'expérience

TabFM est utilisé avec les paramètres suivants :

- `max_num_rows = 1000`
- `n_estimators = 2`
- Taille des lots de prédiction : `64`
- Appareil utilisé : GPU NVIDIA GeForce RTX 3060 Laptop

Le modèle XGBoost a été réentraîné avec les meilleurs hyperparamètres de la tâche 5. Les autres prédictions de référence proviennent de la tâche 7.

### Résultats

| Ensemble | Modèle | AUC ↑ | Log loss ↓ | Brier ↓ |
|---|---|---:|---:|---:|
| Saison régulière | XGBoost | 0,7539 | 0,2896 | 0,0841 |
| Saison régulière | TabFM | 0,7080 | 0,3086 | 0,0877 |
| Séries éliminatoires | XGBoost | 0,7453 | 0,2929 | 0,0845 |
| Séries éliminatoires | TabFM | 0,6867 | 0,3149 | 0,0886 |

Dans cette configuration, XGBoost obtient une AUC plus élevée ainsi que des scores de log loss et de Brier plus faibles que TabFM sur les deux ensembles. Ces résultats décrivent l'expérience réalisée avec les paramètres indiqués ci-dessus.

La comparaison porte sur **79 483 tirs en saison régulière** et **4 949 tirs en séries**. Deux tirs présents dans le jeu de test de saison régulière sont absents du fichier de prédictions de référence utilisé pour aligner les modèles; ils sont donc exclus de cette comparaison.

### Suivi Weights & Biases

L'expérience `task8_tabfm_comparison` contient le tableau des métriques, les figures, les paramètres et les temps enregistrés.

[Lien vers l'expérience W&B](https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/y76326gr)

### Exécution

Ouvrir `milestone2_tache8.ipynb` depuis la racine du dépôt et sélectionner l'environnement Python du projet comme noyau Jupyter. Le notebook utilise les données brutes du projet et les prédictions de référence de la tâche 7.

L'exécution de TabFM nécessite son installation et une version de PyTorch adaptée à l'appareil utilisé. Les poids du modèle sont téléchargés lors de leur première utilisation. La prédiction complète peut prendre plusieurs dizaines de minutes selon le matériel.

## Déclaration d'utilisation de l'IA
Plusieurs parties du notebook `milestone2_tache8.ipynb` ont été écrites avec l’aide de ChatGPT 6.1Terra, notamment les sections suivantes :

- la configuration de TabFM avec PyTorch et CUDA et la génération des prédictions par lots de 64 tirs ;
- le réentraînement de XGBoost avec les hyperparamètres retenus à la tâche 5 ;
- l’alignement des prédictions par `game_id` et `event_id` pour comparer les modèles sur les mêmes tirs que ceux de la tâche 7 ;
- la vérification des métriques à partir des fichiers de prédictions, la génération des huit figures et l’enregistrement des résultats dans Weights & Biases.

L'équipe a relu, réédité, exécuté et validé ce code et reste responsable de son contenu.

---

## Étape 3 — Tâche 1 : client de jeu en direct

Le client `milestone3/tache1_game_client.py` interroge le play-by-play d'un match (`https://api-web.nhle.com/v1/gamecenter/<game_id>/play-by-play`) et ne traite que les tirs qu'il n'a pas encore vus.

### Fonctionnement

- **Tracker :** le client garde l'ensemble des `eventId` déjà traités (`client.seen`). À chaque ping, il télécharge le match complet, retire les tirs déjà vus et traite les nouveaux. Changer de `game_id` remet le tracker à zéro.
- **Caractéristiques de base** (mêmes formules que `add_features` dans `milestone2/Jalon2_tache2_features.py` et mêmes noms de colonnes que les régressions logistiques) :
  - `distance` et `angle` par rapport au filet visé par le tir ;
  - `is_goal` (0 ou 1) ;
  - `empty_net` (0 ou 1), calculé avec le `situationCode` et `eventOwnerTeamId` (les valeurs inconnues valent 0).
- **Sens d'attaque :** trouvé tir par tir : `zoneCode` du tir puis `homeTeamDefendingSide` puis, en dernier recours, la médiane des x de l'équipe dans la période, calculée sur tous les tirs reçus jusqu'ici.
- **Lot renvoyé :** `ping_game` renvoie le prochain lot de tirs à passer au modèle. Ces tirs sont ajoutés au tracker et ne seront plus renvoyés.
- **Erreurs :** un `game_id` invalide ou une erreur réseau n'interrompent pas l'application. Le message est écrit dans les logs (`logging`) et dans `client.last_error`, et le tracker ne change pas.
- `tache3_tidydata.py` a une nouvelle fonction `game_dict_to_df(game)`, qui fait la même chose que `game_to_df(path)` à partir du JSON déjà chargé ; `game_to_df` l'appelle et son résultat ne change pas.

### Tests

```bash
python -m pytest tests/milestone3 -q
```

Les tests n'appellent pas l'API : une fausse session renvoie des états successifs d'un match. Les tests vérifient la requête, le filtrage des tirs déjà traités , les caractéristiques (comparées à `add_features` de l'étape 2), le filet désert, le sens d'attaque, la compatibilité avec un modèle chargé par `tache2A_model_loader`, et la gestion des erreurs. Si `data/raw/20222023/2022030411.json` est présent, un test rejoue aussi ce vrai match par tranches de 25 événements.

### Déclaration d'utilisation de l'IA (étape 3, tâche 1)

Les tests (`tests/milestone3/test_game_client.py`) et fonction `_attack_direction` du fichier `tach1_game_client.py` ont été écrits avec l'aide de Claude, plus specifiquement le modèle Opus 5.5. Le modèle a également changé quelques lignes de code dans le fichier `tach1_game_client.py` mais 
la conception générale de ce fichier reste le travail de l'équipe.

L'équipe a relu, exécuté et validé ce code et reste responsable de son contenu.

---

## Étape 3 — Tâche 2A : chargement des modèles 

Le module `milestone3/tache2A_model_loader.py` charge localement les modèles de régression logistique enregistrés dans le registre de modèles W&B à l'étape 2. Il permet de changer de modèle pendant l'exécution de l'application, sans redémarrage, puis de produire la probabilité qu'un tir soit un but.

Conformément aux consignes de la tâche 2A, cette implémentation concerne les modèles de base suivants :

- `logreg_distance`, qui utilise uniquement la distance du tir;
- `logreg_angle`, qui utilise uniquement l'angle du tir;
- `logreg_distance_angle`, qui utilise la distance et l'angle.

### Fonctions disponibles

#### `download_registry_model(workspace, model, version)`

Cette fonction construit le nom W&B sous la forme `<workspace>/<model>:<version>`, puis :

1. vérifie si le modèle existe déjà dans le cache local `data/registry_models/`;
2. charge directement le fichier `.joblib` s'il est déjà téléchargé;
3. sinon, télécharge l'artefact depuis le registre W&B et le place dans le cache;
4. remplace le modèle actuellement chargé seulement si le nouveau modèle a été chargé avec succès.

La fonction retourne `True` lorsque le modèle est chargé et devient le modèle courant. En cas d'échec — modèle inexistant, problème d'authentification, erreur réseau ou artefact invalide — elle retourne `False` et conserve le modèle précédent. Chaque étape est écrite dans les logs avec le module standard `logging`.

#### `predict(X)`

Cette fonction reçoit les caractéristiques déjà préparées dans un format compatible avec scikit-learn. Elle appelle `predict_proba(X)` sur le modèle courant et retourne, pour chaque tir, la probabilité de la classe « but ».

Si aucun modèle n'a encore été chargé, elle écrit une erreur dans les logs et lève une `RuntimeError`. Le module ne contient aucun prétraitement propre à un modèle : les colonnes attendues doivent être sélectionnées avant l'appel à `predict`.

### Configuration

Installer les dépendances depuis la racine du dépôt :

```bash
python -m pip install -r requirements.txt
```

Créer ensuite un fichier `.env` à la racine du projet. Ce fichier est exclu de Git et ne doit jamais être publié :

```text
WANDB_API_KEY=<votre_clé_W&B>
WANDB_ENTITY=IFT3700-2026-10
```

Les modèles utilisés par le script se trouvent dans l'espace et le projet suivants :

```text
IFT3700-2026-10/ift3700-milestone-2
```

### Vérification manuelle

Le fichier `milestone3/tache2A_test_loader.py` fournit un exemple d'utilisation avec quelques tirs provenant de `data/etape2_shots_train.csv`. Depuis la racine du dépôt :

```bash
python milestone3/tache2A_test_loader.py
```

Le script effectue les vérifications suivantes :

1. chargement de `logreg_distance` et prédiction avec la distance;
2. remplacement par `logreg_distance_angle` sans redémarrer le programme;
3. tentative de chargement d'un modèle inexistant;
4. confirmation que le dernier modèle valide reste utilisable après cet échec.

Le fichier `data/etape2_shots_train.csv` doit avoir été produit à l'étape 2 et l'utilisateur doit avoir accès au registre W&B de l'équipe.

### Fichiers concernés

| Fichier | Rôle |
|---|---|
| `milestone3/tache2A_model_loader.py` | Téléchargement, cache, changement de modèle et prédictions. |
| `milestone3/tache2A_test_loader.py` | Exemple de vérification manuelle des cas principaux. |
| `data/registry_models/` | Cache local des modèles téléchargés; ce dossier est exclu de Git par la règle `data/`. |

## Étape 3 — Tâche 3 : application Streamlit

L’application `streamlit_app.py` affiche le score et les buts espérés (xG) des deux équipes pour un match de la LNH. Elle utilise le client de jeu de la tâche 1 pour récupérer les tirs et le chargeur de modèles de la tâche 2A pour estimer la probabilité de but de chaque tir.

### Fonctionnement

- **Choix du modèle.** Dans la barre latérale, saisir l’espace de travail W&B, le nom du modèle et sa version, puis cliquer sur **Télécharger le modèle**. Le nom du modèle actif apparaît sous le bouton.
- **Requête de match.** Saisir un identifiant de match et cliquer sur **Requête jeu**. Le tableau de bord affiche les deux équipes, la période, le temps restant et le score. Pour chaque équipe, il affiche aussi la somme des probabilités de but de ses tirs (xG) et l’écart `xG − buts marqués`.
- **Détail des tirs.** Le tableau **Tirs du match** présente les caractéristiques de chaque tir, sa probabilité de but et le modèle utilisé. Un tir dont les caractéristiques sont insuffisantes reste visible dans le tableau et est exclu du total des xG.
- **Mise à jour.** Une nouvelle requête pour le même match conserve les prédictions précédentes. Seuls les nouveaux tirs sont évalués avec le modèle actif. Si l’utilisateur change de match, le suivi reprend pour le nouvel identifiant.

### Configuration et lancement

Configurer l’accès à W&B comme indiqué à la tâche 2A. Depuis la racine du dépôt, installer les dépendances et lancer l’application :

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Ouvrir l’adresse locale affichée dans le terminal. Les valeurs proposées par défaut sont `IFT3700-2026-10/ift3700-milestone-2` pour l’espace de travail, `logreg_distance_angle` pour le modèle et `latest` pour la version.

### Vérification manuelle

Les vérifications suivantes ont été effectuées dans une même session :

1. Charger `logreg_distance_angle` et interroger le match `2021020329`. Le modèle évalue 57 tirs. Le tableau de bord affiche une victoire de Washington 4 à 2 contre la Caroline et des xG de 2,10 et 2,86 respectivement.
2. Cliquer de nouveau sur **Requête jeu** pour ce match terminé. Le terminal affiche `aucun nouveau tir (57 déjà traités)`. Le nombre de tirs et les totaux de xG restent identiques.
3. Charger `logreg_distance`, puis interroger le match `2022030411`. Le suivi du match précédent est remis à zéro et le nouveau modèle évalue les 69 tirs de la rencontre entre la Floride et Vegas.
4. Charger `logreg_angle` et revenir au match `2021020329`. Les 57 tirs sont évalués avec ce modèle. Le score reste de 4 à 2 et les xG passent à 2,27 pour Washington et à 3,19 pour la Caroline.

### Fichiers concernés

| Fichier | Rôle |
|---|---|
| `streamlit_app.py` | Interface Streamlit, suivi des prédictions et affichage du tableau de bord. |
| `requirements.txt` | Ajout de la dépendance `streamlit`. |
| `milestone3/tache1_game_client.py` | Client de la tâche 1 utilisé pour récupérer les données du match et repérer les nouveaux tirs. |
| `milestone3/tache2A_model_loader.py` | Module de la tâche 2A utilisé pour charger le modèle choisi et prédire les probabilités de but. |

### Déclaration d’utilisation de l’IA (étape 3, tâche 3)

ChatGPT a aidé à écrire `streamlit_app.py`, notamment pour intégrer le client de jeu et le chargeur de modèles à l’interface Streamlit, conserver les prédictions entre deux requêtes et afficher les xG par équipe. Le fonctionnement de l’application a été vérifié localement avec les trois modèles et les deux matchs décrits ci-dessus.

