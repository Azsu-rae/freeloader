
#set heading(numbering: "1. ")

= Introduction et Problématic

Contexte, intérêt du problème, objectifs et difficulté clairement présentés.

= Dataset et préparation

Source et licence, description du dataset, classes, prétraitement et protocole de séparation train/validation/test sans fuite de données.

#table(
  columns: (auto, auto),
  inset: 8pt,
  align: horizon,
  table.header(
    [*Check*], [*Result*],
  ),

  [Split sizes],                              [train 320,000 / val 40,000 / test 40,000 (80/10/10)],
  [Duplicate paths, within or across splits], [none],
  [Missing files],                            [none of the 400,000; 48.5 GB on disk],
  [Image format (sample of 200 per class)],   [all 8-bit grayscale (L), 72 dpi],
  [Image size],                               [height is always 1000 px; width varies (611–1473, median 762), so some pages are wider than the readme's "largest side ≤ 1000"],
  [File size per class],                      [file_folder and email are the smallest (~40 KB median); scientific_publication, news_article and advertisement are  the largest (150–190 KB)],
)

= État de l'art et justification

Références pertinentes ; justification des descripteurs, représentations et méthodes choisies.

= Méthodologie et implémentation

Pipeline clairement décrit ; baseline ; au moins trois familles d'approches mobilisées et choix techniques explicités.

= Expérimentation et résultats

Protocole reproductible, paramètres et métriques adaptés, tableaux/figures lisibles, comparaison des méthodes.

= Analyse critique et rédaction

Analyse des erreurs, limites, conclusion, perspectives, bibliographie et qualité globale de rédaction/structuration.

