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

