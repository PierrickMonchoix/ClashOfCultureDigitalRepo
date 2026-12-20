## Réseau d'évaluation : résultats

684176 lignes, 19943 parties, 2999 entrées, couches cachées [128, 64]. Mesures sur 10 % des parties, jamais vues à l'entraînement.

| Juge | Perte log (plus bas = mieux) | Brier | Bon gagnant prédit |
|---|---|---|---|
| Réseau | 0.4711 | 0.1487 | 76.9% |
| Évaluation actuelle (Très difficile) | 0.5121 | 0.1647 | 73.8% |

Erreur moyenne du réseau sur l'écart de points final : 3.19

| Âge | Réseau : bon gagnant | Actuelle : bon gagnant | Lignes |
|---|---|---|---|
| 1 | 65.9% | 60.1% | 10070 |
| 2 | 72.5% | 68.7% | 11128 |
| 3 | 75.8% | 73.0% | 12086 |
| 4 | 79.0% | 76.9% | 12554 |
| 5 | 82.2% | 80.9% | 12554 |
| 6 | 85.2% | 81.4% | 9884 |

Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire :

| Âge | Réseau | Évaluation actuelle |
|---|---|---|
| 1 | +0.8 | +8.9 |
| 2 | +0.4 | +8.1 |
| 3 | +0.0 | +6.5 |
| 4 | +0.2 | +5.3 |
| 5 | +0.4 | +4.7 |
| 6 | +0.4 | +4.8 |

```
684176 rows from 19943 games, 2999 features; train 548570, validation 67330, test 68276
epoch 1: train loss 0.4704, validation loss 0.4684 (9 s)
epoch 2: train loss 0.4300, validation loss 0.4686 (9 s)
epoch 3: train loss 0.4021, validation loss 0.4763 (11 s)
epoch 4: train loss 0.3738, validation loss 0.4886 (9 s)
```
Datasets: runs 50542203246
