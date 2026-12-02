## Tâche 2 — Ingénierie des caractéristiques I

À partir des données brutes des saisons régulières 2016-2017 à 2022-2023, nous avons créé un jeu de données avec un rang par tir au but ou but : distance au filet, angle par rapport au filet, but (0 ou 1) et filet désert (0 ou 1). La saison 2023-2024 est mise de côté pour le test final. Le filet est approximé par un point à 89 pieds du centre de la patinoire. Comme `homeTeamDefendingSide` manque pour une partie des événements, le sens d'attaque de chaque équipe est déduit, pour chaque partie et chaque période, du côté où elle prend la plupart de ses tirs. Le filet désert vient du `situationCode` ; les valeurs impossibles à déterminer restent manquantes (16 événements n'ont pas de coordonnées, donc ni distance ni angle ; aucun filet désert n'est manquant). Le champ `homeTeamDefendingSide` manque pour 235 554 des 520 564 tirs, et là où il existe, il est d'accord avec notre sens d'attaque déduit dans 99,9 % des cas.

### Question 1 — Distance et angle

<figure>
  <img src="{{ '/figures/etape2_t2_q1_distance_hist.png' | relative_url }}" alt="Histogramme du nombre de tirs selon la distance" style="max-width:100%;">
  <figcaption>Figure 1 — Nombre de tirs (buts et non-buts) selon la distance au filet.</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t2_q1_angle_hist.png' | relative_url }}" alt="Histogramme du nombre de tirs selon l'angle" style="max-width:100%;">
  <figcaption>Figure 2 — Nombre de tirs (buts et non-buts) selon l'angle.</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t2_q1_distance_angle_2d.png' | relative_url }}" alt="Histogramme 2D distance et angle" style="max-width:100%;">
  <figcaption>Figure 3 — Histogramme 2D distance et angle.</figcaption>
</figure>

La grande majorité des tirs viennent de la zone offensive, à moins de 50 pieds du filet, et les buts sont encore plus concentrés près du filet. Les tirs de loin sont nombreux mais rarement des buts. Pour l'angle, la plupart des tirs sont assez face au filet, et les angles très ouverts (depuis les côtés) sont plus rares. L'histogramme 2D montre que les tirs proches sont aussi ceux qui ont les plus grands angles possibles, car près du filet un petit déplacement en y change beaucoup l'angle.

### Question 2 — Taux de buts

<figure>
  <img src="{{ '/figures/etape2_t2_q2_goal_rate_distance.png' | relative_url }}" alt="Taux de buts selon la distance" style="max-width:100%;">
  <figcaption>Figure 4 — Taux de buts selon la distance.</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t2_q2_goal_rate_angle.png' | relative_url }}" alt="Taux de buts selon l'angle" style="max-width:100%;">
  <figcaption>Figure 5 — Taux de buts selon l'angle.</figcaption>
</figure>

Le taux de buts diminue quand la distance augmente : un tir près du filet a beaucoup plus de chances d'être un but qu'un tir de loin. Il diminue aussi quand l'angle s'ouvre, car il reste moins d'espace pour viser le filet. Aux grandes distances le taux remonte, ce qui s'explique par les buts dans un filet désert (voir la question suivante) : sur des tirs de loin, il y a peu de tirs et une partie est dans un filet vide.

### Question 3 — Filet désert et vérifications

<figure>
  <img src="{{ '/figures/etape2_t2_q3_goals_empty_net.png' | relative_url }}" alt="Buts selon la distance, filet désert ou non" style="max-width:100%;">
  <figcaption>Figure 6 — Buts selon la distance, filet désert ou non.</figcaption>
</figure>

Les buts dans un filet non désert se concentrent près du filet, alors que les buts dans un filet désert sont répartis sur de longues distances, ce qui est logique : une équipe qui a retiré son gardien peut se faire marquer depuis sa propre zone. Les buts à plus de 100 pieds sur un filet non désert sont donc suspects. Nous en avons trouvé 68 sur 520 564 tirs. Le cas le plus extrême est l'événement 297 de la partie 2016020510 (2e période, 10:27) : ses coordonnées sont x = -97 et y = 21, donc à 8 pieds derrière le filet de gauche, mais la distance calculée est de 187 pieds. Le sens d'attaque de l'équipe a été déduit de la médiane de ses tirs dans cette période et ne correspond pas à ce but : si l'équipe attaquait le filet de gauche, la distance réelle est d'environ 22 pieds. Les autres cas de la liste suivent le même schéma (x entre 76 et 97 pieds en valeur absolue, distance calculée d'environ 170 pieds). Il s'agit donc d'un sens d'attaque mal déduit pour une période, pas d'un vrai tir de plus de 100 pieds. Ces 68 événements (0,013 % des tirs) sont laissés tels quels.

## Tâche 3 — Modèles de base

Trois régressions logistiques (paramètres par défaut) ont été entraînées sur les saisons 2016-2017 à 2021-2022 et évaluées sur la saison 2022-2023 : une sur la distance, une sur l'angle, une sur les deux. Elles sont comparées à un classificateur aléatoire (probabilité tirée d'une loi uniforme).

### Question 1 — Exactitude

Le modèle sur la distance a une exactitude de 0,8994 sur la validation. Ce chiffre est trompeur : seulement 10,06 % des tirs sont des buts, donc le modèle ne prédit jamais « but » (0 % des tirs prédits comme des buts) et obtient une exactitude de 89,94 % sans rien apprendre d'utile. Les classes sont déséquilibrées, et l'exactitude n'est pas une bonne mesure ici. Ce qui nous intéresse est la probabilité de but (buts espérés), pas la classe prédite.

### Question 2 et 3 — Probabilités

<figure>
  <img src="{{ '/figures/etape2_t3_roc.png' | relative_url }}" alt="Courbes ROC" style="max-width:100%;">
  <figcaption>Figure 7 — Courbes ROC (AUC : distance 0,683, angle 0,547, distance et angle 0,699, aléatoire 0,5).</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t3_goal_rate.png' | relative_url }}" alt="Taux de buts selon le centile" style="max-width:100%;">
  <figcaption>Figure 8 — Taux de buts selon le centile de probabilité.</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t3_cumulative_goals.png' | relative_url }}" alt="Proportion cumulée de buts" style="max-width:100%;">
  <figcaption>Figure 9 — Proportion cumulée de buts selon le centile de probabilité.</figcaption>
</figure>

<figure>
  <img src="{{ '/figures/etape2_t3_reliability.png' | relative_url }}" alt="Diagramme de fiabilité" style="max-width:100%;">
  <figcaption>Figure 10 — Diagramme de fiabilité (calibration).</figcaption>
</figure>

Les modèles basés sur la distance sont clairement meilleurs que le hasard : leur courbe ROC est au-dessus de la diagonale et leur taux de buts augmente avec le centile, ce qui montre que les tirs jugés les plus probables sont bien ceux qui donnent le plus de buts. Le modèle avec la distance seule (AUC 0,683) et celui avec distance et angle (0,699) sont proches, et le modèle avec l'angle seul est le plus faible des trois (0,547, à peine au-dessus du hasard) ; la distance est donc la caractéristique la plus informative, et l'angle apporte un petit gain en plus. Le classificateur aléatoire suit la diagonale (AUC proche de 0,5) et donne un taux de buts plat. Pour la calibration, les régressions logistiques restent assez proches de la diagonale, mais elles ne prédisent presque jamais de probabilités élevées, ce qui est normal puisque même les meilleurs tirs ne sont des buts qu'une fraction du temps.

### Question 4 — Expériences Wandb

- Distance : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/4lxjvuvd
- Angle : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/nbagl1mk
- Distance et angle : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/cdu2rttg

Les trois modèles sont enregistrés comme artefacts dans le projet `ift3700-milestone-2`.

## Tâche 4 — Ingénierie des caractéristiques II

Nous avons conservé une ligne par tir au but ou but et réutilisé le pipeline ordonné des tâches précédentes. Pour obtenir le contexte du tir, le programme relit également la liste complète `plays` et sélectionne l'événement immédiatement précédent, quel que soit son type. Toutes les coordonnées sont orientées dans le même sens que le tir courant. Le bonus portant sur la reconstruction des pénalités n'a pas été réalisé.

### Caractéristiques créées

| Colonne | Description |
|---|---|
| `season` | Identifiant de la saison de la LNH. |
| `game_type` | Type de match; les modèles utilisent uniquement `2`, soit la saison régulière. |
| `game_id` | Identifiant unique du match. |
| `event_id` | Identifiant de l'événement dans le match. |
| `team` | Équipe ayant effectué le tir. |
| `game_seconds` | Secondes écoulées depuis le début du match. |
| `period` | Numéro de la période. |
| `x`, `y` | Coordonnées du tir, orientées vers le filet situé à droite. |
| `shot_distance` | Distance euclidienne entre le tir et le centre du filet `(89, 0)`, en pieds. |
| `shot_angle` | Angle absolu du tir par rapport à l'axe central du filet, en degrés. |
| `shot_type` | Type de tir fourni par le play-by-play. |
| `last_event_type` | Type de l'événement immédiatement précédent. |
| `last_event_x`, `last_event_y` | Coordonnées orientées de l'événement précédent. |
| `time_since_last_event` | Secondes écoulées depuis l'événement précédent. |
| `distance_from_last_event` | Distance euclidienne parcourue depuis l'événement précédent, en pieds. |
| `rebound` | Vrai lorsque l'événement précédent est `shot-on-goal`. |
| `change_in_shot_angle` | Changement absolu d'angle pour un rebond; zéro autrement. |
| `speed` | Distance depuis l'événement précédent divisée par le temps écoulé; valeur manquante lorsque le temps vaut zéro. |
| `empty_net` | Indicateur de filet désert dérivé de `situationCode`, conservé manquant s'il est indéterminable. |
| `is_goal` | Variable cible : 1 pour un but, 0 pour un tir arrêté. |

Le sous-ensemble du match Winnipeg–Washington `2017021065` est produit localement dans `milestone2_outputs/artifacts/wpg_v_wsh_2017021065.csv`. Il contient **71 événements** (66 tirs arrêtés et 5 buts), dont 11 rebonds selon la définition imposée. Les coordonnées du tir, la distance, l'angle, le type de tir et l'indicateur de filet désert sont complets. Trois événements précédents n'ont pas de coordonnées, quatre temps précédents sont indisponibles et cinq vitesses restent donc manquantes plutôt que d'être remplacées par zéro. L'artefact W&B porte exactement le nom `wpg_v_wsh_2017021065`.


## Tâche 5 — Modèles avancés avec XGBoost

La séparation est temporelle : les saisons régulières 2016-17 à 2021-22 forment l'ensemble d'entraînement et la saison 2022-23 sert exclusivement à la validation. Les données 2023-24 ne sont ni chargées ni utilisées à cette étape.

Une régression logistique distance-angle est réentraînée avec la même séparation temporelle afin de permettre une comparaison directe avec la tâche 3. Trois expériences XGBoost reproductibles sont ensuite définies :

1. **XGBoost de référence**, utilisant seulement `shot_distance` et `shot_angle` avec les paramètres par défaut pertinents de `XGBClassifier`.
2. **XGBoost complet réglé**, utilisant toutes les caractéristiques obligatoires de la tâche 4. Une recherche aléatoire avec validation croisée optimise le nombre d'arbres, la profondeur, le taux d'apprentissage, le sous-échantillonnage, le nombre minimal d'observations par feuille et la proportion de colonnes.
3. **XGBoost avec sélection de caractéristiques**. L'importance par permutation, calculée uniquement sur un échantillon des données d'entraînement, mesure la diminution d'AUC provoquée par la permutation de chaque colonne originale. Un modèle est réentraîné avec les caractéristiques dont l'importance est au moins médiane parmi les importances positives, en conservant toujours la distance et l'angle. La saison de validation 2022-23 n'intervient donc dans aucune décision de sélection.

### Comparaison quantitative

![Courbes ROC et AUC](milestone2_outputs/figures/task5_roc_auc.png)

![Taux de buts selon le centile de probabilité](milestone2_outputs/figures/task5_goal_rate_percentile.png)

![Proportion cumulative des buts](milestone2_outputs/figures/task5_cumulative_goals.png)

![Diagramme de fiabilité](milestone2_outputs/figures/task5_reliability.png)

Le jeu final contient **520 564 événements** : 438 574 observations d'entraînement et 81 990 observations de validation. Une recherche aléatoire de huit configurations, chacune évaluée par validation croisée à trois plis, a retenu 250 arbres, une profondeur maximale de 5, un taux d'apprentissage de 0,07, `min_child_weight=1`, `subsample=0.9` et `colsample_bytree=0.9`.

| Modèle | AUC | Perte logarithmique | Exactitude au seuil 0,5 |
|---|---:|---:|---:|
| Régression logistique distance-angle (comparaison avec la tâche 3) | 0,6987 | 0,3079 | 0,8994 |
| XGBoost distance-angle | 0,7012 | 0,3034 | 0,8992 |
| XGBoost complet réglé | **0,7488** | **0,2886** | **0,9005** |
| XGBoost après sélection | 0,7428 | 0,2912 | 0,8996 |

Le modèle complet obtient la meilleure discrimination et la plus faible perte logarithmique sur 2022-23. L'amélioration modeste de l'exactitude est attendue puisque les buts sont minoritaires; l'AUC, la perte logarithmique et les courbes sont donc plus informatives. La sélection a conservé `shot_distance`, `time_since_last_event`, `game_seconds`, `shot_type`, `shot_angle`, `last_event_type`, `x` et `y`. Elle réduit le nombre de caractéristiques, mais son AUC inférieure à celle du modèle complet ne justifie pas de la préférer uniquement pour la performance prédictive.

### Réglage et sélection des caractéristiques

![Résultats du réglage des hyperparamètres](milestone2_outputs/figures/task5_hyperparameter_tuning.png)

![Importance par permutation et sélection](milestone2_outputs/figures/task5_feature_selection.png)

### Expériences W&B

- [XGBoost de référence — distance et angle](https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/98sm4oh6)
- [XGBoost complet réglé](https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/6jqim7zj)
- [XGBoost avec sélection de caractéristiques](https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/gsqfsxh1)

Le modèle de référence est journalisé dans W&B. Les modèles complet et sélectionné sont aussi liés au registre des modèles afin de pouvoir être réutilisés lors de l'évaluation finale.

# Tâche 6 - Faites de votre mieux!

## Objectif et point de départ

L'objectif de cette tâche était de construire le meilleur modèle de espéres (expected goals) possibles avec toute liberté sur les modèles. 
Il était important de varier les approches plutôt que d'en pousser une seule. 

Le point de départ est le modèle XGBoost réglé de la tâche précédente. Ce modèle possède 15 caractéristiques avec les métriques suivantes : 
AUC = 0,7488, log loss = 0,2886.

Les données d'entrainement sont composées des données des saisons régulières des saisons 2016-17 à 2021-2022. L'ensemble de validation est composé
des données de la saison régulière 2022-2023. 

Un seul script (train_task6.py) contient le code pour les approches (tentatives). Chaque tentative a sa propre expéreince Wandb associée, chaque
expérience contient la configuration, les métriques, les figures et le modèle. 

## Métriques 

Les métriques utilisées pour évaluer le modèle sont les suivantes : 

- L'AUC de la courbe ROC : correspond à la capaciter à classer les tirs. C'est la probabilité qu'un but tiré au hasard reçoive une probabilité plus haute qu'un non-but tiré au hasard ; 0,5 correspond au hasard. On cherche a rapprocher la valeur de cette métrique le plus possible de 1 (la valeur maximale)
- Log loss (entropie croisée) : la moyenne de −log de la probabilité donnée à ce qui s'est réellement passé. Cette métrique est notre critère principal, on cherche a diminuer sa valeur le plus possible. 
- Score de Brier : l'écart quadratique moyen entre la probabilité et le résultat, on cherche à le minimiser. 
- L'erreur de calibration (ECE) : : les tirs sont répartis en 15 groupes de même taille selon leur probabilité. Dans chaque groupe, on mesure l'écart entre probabilité moyenne prédite et taux de buts réel, puis on fait la moyenne pondérée. On cherche a diminuer la valeur de cette métrique. 
- Ratio xG / buts : la somme des probabilités divisée par le nombre de buts réels. La valeur idéale pour cette métrique est 1. 

Pour choisir la meilleure tentative, on accorde la priorité suivante aux métriques : on vérifie le log loss en premier, puis l'ECE, le ratio et le score de Brier. On considère l'AUC comme une métrique secondaire. 

## Tentatives 

### Tentative A : xgb_features_v2

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/rt7717wm

Cette tentative se base sur le XGBoost de la tache 5 avec exactement les mêmes hyperparamètres, seulement les caractéristiques changent. 7 nouvelles caractéristiques ont été ajoutées pour un total de 22 caractéristiques. Voici les 7 nouvelles caractéristiques : 

- empty_net (float, vaut 1.0 ou 0.0) : filet visé désert. 
- shooter_skaters, opponent_skaters, skater_diff (int) : patineurs de chaque équipe et différence, tirés du situationCode.
- is_home (float, vaut 1.0 ou 0.0) : l'équipe qui tire joue à domicile
- last_event_same_team (float, vaut 1.0 ou 0.0) : l'événement précédent appartient à l'équipe qui tire
- score_diff (int) : écart au score du point de vue du tireur, calculé avant le tir

Illustration de l'importance de chaque caractéristique du modèle : 
![Img](milestone2_outputs/task6/figures/runs/xgb_features_v2_feature_importance.png)

### Tentative B : xgb_tuned_v2

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/smhk2uoh

Cette tentative a comme base les 22 caractéristiques de la tentative A (xgb_features_v2). Voici les changements apportés : 
- Les valeurs manquantes ne sont plus remplacées par la médiane : XGBoost les gère lui-même.
- Une recherche aléatoire de 30 configurations sur 9 hyperparamètres, dont 3 de régularisation : reg_lambda (L2), reg_alpha (L1), gamma (gain minimal pour séparer un nœud).
- L'optimisation de la log loss.
- Une validation croisée groupée par match.
- La recherche est faite sur 30 % des matchs d'entraînement, puis la meilleure configuration est réentraînée sur tout l'entraînement.

Log loss de chaque configuration essayée :
![Img](milestone2_outputs/task6/figures/runs/xgb_tuned_v2_tuning.png)

### Tentative C : autres familles de modèle

Cette tentative explore d'autres (3) familles de modèle. Les 22 caractéristiques servent toujours de base pour ces modèles. 

- hgb_v2 (HistGradientBoosting de scikit-learn) 

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/xo1hf7ql

Voici les changements que ce modèle apporte : valeurs manquantes et catégories gérées nativement (les catégories sont numérotées puis déclarées comme catégorielles), arrêt précoce sur la log loss avec 10 % de l'entraînement mis de côté, le nombre d'itérations utilisées est dans iterations_used. Paramètres : taux d'apprentissage 0,05, au plus 500 itérations, 31 feuilles par arbre, 50 tirs minimum par feuille, régularisation L2 de 1,0.

- mlp_v2 (réseau de neurones)

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/j39dgv3h

Deux couches cachées (64 et 32 neurones), régularisation alpha = 0,001, lots de 512 tirs.
Préparation : valeurs manquantes remplacées par la médiane, avec un indicateur « manquant » ; normalisation par quantiles,  (certaines variables comme la vitesse ont des valeurs extrêmes) ; one-hot pour les catégories.
Arrêt précoce maison, sur la log loss : 10 % des matchs d'entraînement sont mis de côté, et on garde les poids de la meilleure époque car l'arrêt précoce de scikit-learn surveille l'exactitude, qui bouge à peine avec 90 % de non-buts. 

![Img](milestone2_outputs/task6/figures/runs/mlp_v2_learning_curve.png)

- logreg_v2 (régression logistique sur toutes les caractéristiques)

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/c9kj174p

Même préparation que le réseau. Elle sert de référence linéaire.

### Tentative D : déséquilibre des classes et calibration

- xgb_weighted_v2 (pondération des buts)

Lien Wandb : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/az4ecav3

Identique à A, avec scale_pos_weight = non-buts / buts, environ 9

![Img](milestone2_outputs/task6/figures/runs/xgb_weighted_v2_reliability.png)

- xgb_isotonic_v2 et xgb_sigmoid_v2 (calibration)

Lien Wandb xgb_isotonic_v2 : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/dpltnn04
Lien Wandb xgb_sigmoid_v2 : https://forge.coreweave.com/wandb/IFT3700-2026-10/ift3700-milestone-2/runs/bjl5o87l

Le modèle de A est entraîné sur 2016-17 à 2020-21, et la calibration est apprise sur 2021-22, une saison que ce modèle n'a pas vue. La validation 2022-23 reste intacte.

Deux méthodes : isotonique (fonction croissante en escalier, très souple) et sigmoïde (régression logistique sur le logit de la probabilité, plus lisse et plus stable).

![Img](milestone2_outputs/task6/figures/runs/xgb_isotonic_v2_calibration_map.png)

## Résultats

| Modèle | AUC ↑ | Log loss ↓ | Brier ↓ | ECE ↓ | xG / buts |
|---|---:|---:|---:|---:|---:|
| hgb_v2 | 0.7640 | 0.2785 | 0.0801 | 0.0085 | 1.065 |
| xgb_tuned_v2 | 0.7633 | 0.2787 | 0.0802 | 0.0086 | 1.065 |
| xgb_features_v2 | 0.7630 | 0.2787 | 0.0802 | 0.0084 | 1.062 |
| xgb_sigmoid_v2 | 0.7612 | 0.2792 | 0.0803 | 0.0076 | 1.019 |
| xgb_isotonic_v2 | 0.7609 | 0.2793 | 0.0803 | 0.0062 | 1.017 |
| mlp_v2 | 0.7568 | 0.2812 | 0.0807 | 0.0095 | 1.018 |
| logreg_v2 | 0.7473 | 0.2885 | 0.0830 | 0.0220 | 1.077 |
| xgb_task5 (référence) | 0.7488 | 0.2886 | 0.0833 | 0.0087 | 1.055 |
| xgb_weighted_v2 | 0.7624 | 0.6047 | 0.2140 | 0.3275 | 4.256 |

![Image](milestone2_outputs/figures/task6_cumulative_goals.png)
![Image2](milestone2_outputs/figures/task6_goal_rate_percentile.png)
![Image3](milestone2_outputs/figures/task6_reliability.png)
![Image4](milestone2_outputs/figures/task6_roc_auc.png)

## Choix du modèle 

Nous retenons hgb_v2 (HistGradientBoosting) comme modèle final. Notre critère principal est la log loss sur la validation 2022-23, puisque ce sont les probabilités elles-mêmes qui constituent les buts espérés.
hgb_v2 obtient la meilleure log loss (0,2785) et la meilleure AUC (0,7640), contre 0,2886 et 0,7488 pour le XGBoost de référence de la tâche 5.
L'écart avec les deux XGBoost qui utilisent les mêmes caractéristiques (xgb_tuned_v2 et xgb_features_v2, 0,2787) est minime et se situe probablement dans le bruit : on peut considéré ces trois modèles à égalité. 
Ce qui les sépare, c'est donc surtout la simplicité. hgb_v2 gère nativement les valeurs manquantes et les variables catégorielles, et il n'a demandé aucune recherche d'hyperparamètres coûteuse : l'arrêt précoce choisit lui-même le nombre d'itérations.
Sa calibration est bonne (ECE de 0,0085), même s'il surestime légèrement le nombre total de buts (ratio xG/buts de 1,065), un biais que partagent tous les modèles non calibrés.
Les versions calibrées corrigent ce biais (ratio de 1,02, meilleure ECE), mais au prix d'une log loss un peu moins bonne, et nous avons privilégié la qualité globale des probabilités. 
Enfin, ce choix repose uniquement sur la validation 2022-23 : la saison 2023-24 n'a jamais été utilisée et servira à l'évaluation finale de la tâche 7.

<br>
<br>

# Tâches 7 - Évaluer sur l'ensemble de test 

## Description de la tâche 

Le principe de cette tâche est d'évaluer les modèles retenus sur les données de la saison 2023-2024, un ensemble de données qui n'a pas servi pendant l'entrainement. Les 5 modèles évalués sont les suivants : logreg_distance, logreg_angle, logreg_distance_angle, xgb_tuned_full et hgb_v2. 
Les modèles ont été évalués qu'une seule fois et n'ont pas été modifiés après l'évaluation. 

## Données de validation 

| Ensemble | Matchs | Tirs | Buts | Taux de buts | Filet désert | Distance moyenne | Tirs exclus |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation 2022-23 | 1312 | 81990 | 8248 | 10.06% | 0.54% | 35.1 pi | 0 |
| Test 2023-24, saison régulière | 1312 | 79483 | 8085 | 10.17% | 0.56% | 35.8 pi | 2 |
| Test 2023-24, séries | 88 | 4949 | 504 | 10.18% | 0.77% | 36.7 pi | 0 |

## Métriques 

Les métrqiues sont les mêmes qu'à la tâche 6 avec quelques ajouts :  
- Les intervalles de confiance à 95% par bootstrap sur les matchs, pour savoir si un écart dépasse le hasard ;
- L'écart de log loss avec le modèle final, pour comparer deux modèles évalués sur les mêmes tirs ;

## Question 1 

### Figures 

![Img](milestone2_outputs/figures/task7_regular_roc_auc.png)
![Img](milestone2_outputs/figures/task7_regular_reliability.png)
![Img](milestone2_outputs/figures/task7_regular_cumulative_goals.png)
![Img](milestone2_outputs/figures/task7_regular_goal_rate_percentile.png)

### Données test 2023-24, saison régulière

| Modèle | AUC [IC 95 %] | Log loss [IC 95 %] | Brier | ECE | xG / buts | Écart de log loss avec le final [IC 95 %] |
|---|---:|---:|---:|---:|---:|---:|
| logreg_distance | 0.6905 [0.6848, 0.6962] | 0.3124 [0.3081, 0.3171] | 0.0878 | 0.0167 | 0.949 | +0.0307 [+0.0284, +0.0330] |
| logreg_angle | 0.5610 [0.5547, 0.5686] | 0.3274 [0.3227, 0.3321] | 0.0911 | 0.0127 | 0.903 | +0.0457 [+0.0434, +0.0479] |
| logreg_distance_angle | 0.7159 [0.7105, 0.7211] | 0.3076 [0.3031, 0.3123] | 0.0869 | 0.0214 | 0.909 | +0.0258 [+0.0237, +0.0282] |
| xgb_tuned_full | 0.7480 [0.7432, 0.7529] | 0.2925 [0.2884, 0.2969] | 0.0851 | 0.0156 | 1.012 | +0.0108 [+0.0098, +0.0117] |
| **hgb_v2 (final)** | 0.7634 [0.7585, 0.7682] | 0.2818 [0.2777, 0.2859] | 0.0816 | 0.0142 | 1.025 | — |

### Analyse

Premièrement, on remarque que le modèle final (hgb_v2) généralise aussi bien qu'en validation. Nous avions une AUC de 0.7640 en validation et en test l'AUC est de  0.7634 [0.7585, 0.7682], on ne remarque pas de changement. Pour la log loss, on remarque une augmentation de 0,0033, mais cette hausse vient du taux de buts un peu plus élevé. 
On remarque que le classement original en AUC comme en log loss est le même qu'à la tâche 6 : hgb_v2 > xgb_tuned_full > logreg_distance_angle > logreg_distance > logreg_angle. Les écarts de log loss avec le modèle final sont tous positifs avec des intervalles qui n'incluent pas 0, on peut affirmer que le gain de la tâche 6 est significatif sur cet ensemble de données. 
Certains modèles semblent mieux performer qu'en validation, les régressions logistiques voient leur AUC augmenter (distance : 0,683 à 0,691, distance + angle : 0,699 à 0,716).
Les modèles à arbres surestimaient les buts en validation (ratio 1,055 et 1,065). Sur le test, la surestimation diminue : 1,012 pour xgb_tuned_full, 1,025 pour hgb_v2. Les modèles plus simples continuent à sous-estimer par rapport aux autres modèles. 
L'ECE est un peu moins bonne qu'en validation (0,0142 contre 0,0085 pour hgb_v2).
En analysant les 4 figures, on remarque la dominance du modèle hgb_v2, avec tous les résultats vus précédements, on peut affirmer qu'il s'agit du modèle le plus performant. 

## Question 2

### Figures 

![Img](milestone2_outputs/figures/task7_playoffs_roc_auc.png)
![Img](milestone2_outputs/figures/task7_playoffs_reliability.png)
![Img](milestone2_outputs/figures/task7_playoffs_cumulative_goals.png)
![Img](milestone2_outputs/figures/task7_playoffs_goal_rate_percentile.png)

### Données test 2023-24, séries éliminatoires

| Modèle | AUC [IC 95 %] | Log loss [IC 95 %] | Brier | ECE | xG / buts | Écart de log loss avec le final [IC 95 %] |
|---|---:|---:|---:|---:|---:|---:|
| logreg_distance | 0.6651 [0.6423, 0.6900] | 0.3218 [0.3032, 0.3405] | 0.0887 | 0.0165 | 0.939 | +0.0396 [+0.0286, +0.0507] |
| logreg_angle | 0.5772 [0.5507, 0.6021] | 0.3268 [0.3098, 0.3441] | 0.0911 | 0.0206 | 0.899 | +0.0446 [+0.0362, +0.0524] |
| logreg_distance_angle | 0.6935 [0.6689, 0.7162] | 0.3160 [0.2977, 0.3358] | 0.0877 | 0.0183 | 0.893 | +0.0338 [+0.0230, +0.0446] |
| xgb_tuned_full | 0.7382 [0.7183, 0.7557] | 0.2960 [0.2789, 0.3139] | 0.0854 | 0.0233 | 1.002 | +0.0138 [+0.0099, +0.0179] |
| **hgb_v2 (final)** | 0.7577 [0.7388, 0.7745] | 0.2822 [0.2662, 0.3001] | 0.0809 | 0.0177 | 1.021 | — |

### Analyse

Pour les figures, on remarque que les courbes sont beaucoup plus irrégulières. Pour les données, on remarque que les intervalles sont plus grandes. Ces deux observations ont la même cause : l'ensemeble de données est environ 16 fois plus petit que celui de la saison régulière. Cependant, les tendances semblent être les mêmes que pour la saison régulière : les courbes du modèle hgb_v2 domine celles des autres modèles dans chaque figure. 
Pour le modèle hgb_v2, on observe des valeurs similaires à celles obtenues avec l'ensemble de test de la saison régulière : AUC 0,7577 [0,7388, 0,7745] contre 0,7634, log loss 0,2822 contre 0,2818. Contrairement au modèle final, les modèles plus simples semblent perdre en efficacité : pour le modèle logreg_distance, son AUC passe de 0,6905 à 0,6651 et pour logreg_distance_angle, de 0,7159 à 0,6935. Il est important de noter que les intervalles (saison régulière et séries) pour les modèles simples se chevauchent, on ne peut pas vraiment conclure de différence, mais il est important de noter cette baisse d'AUC. 
Comme pour la saison régulière, on remarque que le classement original en AUC comme en log loss est le même qu'à la tâche 6 : hgb_v2 > xgb_tuned_full > logreg_distance_angle > logreg_distance > logreg_angle.
Les ratios restent bons : 1,021 pour hgb_v2, 1,002 pour xgb_tuned_full, de 0,893 à 0,939 pour les régressions logistiques, qui sous-estiment toujours. Par contre, pour le modèle final et xgb_tuned_full, on remarque une ECE plus élevée (0,0177 et 0,0233 respectivement).
La généralisation aux séries est comparable pour les deux modèles à arbres, en particulier hgb_v2. La légère baisse des régressions logistiques n'est pas vraiment démontrable avec 88 matchs.

# Tâche 8 - Comparaison de TabFM et de XGBoost

## Objectif et point de départ

Un modèle préentraîné sur des données tabulaires peut-il mieux estimer la probabilité de but que le XGBoost de la tâche 5 ? Pour répondre à cette question, nous avons comparé TabFM et XGBoost sur les tirs de la saison 2023-2024. Comme à la tâche 7, nous présentons séparément les résultats de la saison régulière et des séries éliminatoires.

## Modèles et données de test

Nous avons repris les caractéristiques de la tâche 4, dont la distance au filet, l’angle du tir et la présence d’un rebond. Nous avons réentraîné XGBoost avec les hyperparamètres retenus à la tâche 5. Les résultats de XGBoost présentés ci-dessous proviennent de ce nouvel entraînement, ce qui explique la différence avec les valeurs rapportées à la tâche 7.

Pour TabFM, nous avons limité le contexte à 1 000 observations et utilisé deux estimateurs. Nous avons produit les prédictions par lots de 64 tirs sur un GPU NVIDIA GeForce RTX 3060 Laptop. Les figures incluent aussi les trois régressions logistiques et le modèle `hgb_v2` de la tâche 7 pour situer les résultats de TabFM par rapport aux autres modèles du projet.

Nous avons aligné les prédictions par match et par événement (`game_id`, `event_id`) pour comparer tous les modèles sur les mêmes tirs. Deux des 79 485 tirs de saison régulière étaient absents du fichier de référence de la tâche 7. La comparaison porte donc sur **79 483 tirs en saison régulière** et sur **4 949 tirs en séries éliminatoires**.

## Métriques

Nous reprenons les métriques des tâches 6 et 7. La **log loss** et le **score de Brier** mesurent la qualité des probabilités prédites. L’**AUC** indique dans quelle mesure le modèle classe les tirs qui ont donné un but devant ceux qui n’en ont pas donné. L’**ECE** mesure l’écart de calibration par groupes de tirs. Enfin, le **ratio xG / buts** compare le total de buts attendus au total observé. Un ratio de 1 correspond au bon total.

## Saison régulière

### Figures

![Courbes ROC en saison régulière](milestone2_outputs/task8/figures/task8_regular_roc_auc.png)
![Calibration en saison régulière](milestone2_outputs/task8/figures/task8_regular_reliability.png)
![Buts cumulés en saison régulière](milestone2_outputs/task8/figures/task8_regular_cumulative_goals.png)
![Taux de buts par percentile en saison régulière](milestone2_outputs/task8/figures/task8_regular_goal_rate_percentile.png)

### Données de test 2023-2024, saison régulière

| Modèle | AUC ↑ | Log loss ↓ | Brier ↓ | ECE ↓ | xG / buts |
|---|---:|---:|---:|---:|---:|
| hgb_v2 (modèle final de la tâche 6) | 0.7634 | 0.2818 | 0.0816 | 0.0142 | 1.025 |
| XGBoost réentraîné | 0.7539 | 0.2895 | 0.0841 | 0.0119 | 0.989 |
| TabFM | 0.7080 | 0.3086 | 0.0877 | 0.0224 | 0.803 |

### Analyse

Sur les 79 483 tirs de saison régulière, XGBoost obtient une log loss de 0,2895, contre 0,3086 pour TabFM. Il classe aussi mieux les tirs. Si l’on prend au hasard un tir qui a donné un but et un tir qui n’en a pas donné, XGBoost attribue la probabilité la plus élevée au premier dans environ 75 % des cas, contre 71 % pour TabFM.

La différence se voit aussi sur les **8 085 buts observés**. La somme des probabilités de TabFM représente environ 80 % de ce total, contre 99 % pour XGBoost. TabFM sous-estime donc le nombre de buts d’environ un cinquième. Parmi les modèles du tableau, `hgb_v2` conserve la meilleure AUC et la plus faible log loss, tandis que XGBoost obtient la plus faible erreur de calibration.

## Séries éliminatoires

### Figures

![Courbes ROC en séries éliminatoires](milestone2_outputs/task8/figures/task8_playoffs_roc_auc.png)
![Calibration en séries éliminatoires](milestone2_outputs/task8/figures/task8_playoffs_reliability.png)
![Buts cumulés en séries éliminatoires](milestone2_outputs/task8/figures/task8_playoffs_cumulative_goals.png)
![Taux de buts par percentile en séries éliminatoires](milestone2_outputs/task8/figures/task8_playoffs_goal_rate_percentile.png)

### Données de test 2023-2024, séries éliminatoires

| Modèle | AUC ↑ | Log loss ↓ | Brier ↓ | ECE ↓ | xG / buts |
|---|---:|---:|---:|---:|---:|
| hgb_v2 (modèle final de la tâche 6) | 0.7577 | 0.2822 | 0.0809 | 0.0177 | 1.021 |
| XGBoost réentraîné | 0.7453 | 0.2929 | 0.0845 | 0.0238 | 0.979 |
| TabFM | 0.6867 | 0.3149 | 0.0886 | 0.0261 | 0.805 |

### Analyse

Sur les 4 949 tirs des séries, XGBoost conserve son avantage sur TabFM en AUC (0,7453 contre 0,6867) et en log loss (0,2929 contre 0,3149). Le total de buts donne une interprétation concrète de cet écart. Pour **504 buts marqués**, la somme des probabilités donne environ **493 buts attendus pour XGBoost** et **406 pour TabFM**. TabFM sous-estime ainsi le total de 98 buts, une sous-estimation proportionnellement très proche de celle observée en saison régulière. Le modèle `hgb_v2` conserve la plus faible log loss des trois modèles sur cet ensemble.

## Temps de calcul et conclusion

Sur notre RTX 3060 Laptop, TabFM a pris environ **29 min 40 s** pour produire les prédictions de saison régulière et **2 min 03 s** pour celles des séries. Ces durées correspondent à la prédiction par lots de 64 tirs. La préparation du contexte a pris environ 16 secondes supplémentaires.

Dans la configuration testée, **XGBoost a mieux classé les tirs que TabFM et a estimé plus fidèlement le nombre total de buts**, en saison régulière comme en séries. Le principal écart observé pour TabFM est la sous-estimation du total de buts, d’environ 20 % sur les deux ensembles. Une prochaine expérience pourrait reprendre les mêmes tirs avec un contexte plus grand pour vérifier si la qualité des probabilités s’améliore et mesurer le temps de calcul supplémentaire.
