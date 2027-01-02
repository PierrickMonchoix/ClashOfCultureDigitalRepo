## Réseau d'évaluation : résultats

658394 lignes, 18702 parties, 3095 entrées, couches cachées [128, 64]. Mesures sur 10 % des parties, jamais vues à l'entraînement.

| Juge | Perte log (plus bas = mieux) | Brier | Bon gagnant prédit |
|---|---|---|---|
| Réseau | 0.4816 | 0.153 | 76.0% |
| Évaluation actuelle (Très difficile) | 0.5523 | 0.1811 | 70.5% |

Erreur moyenne du réseau sur l'écart de points final : 3.44

| Âge | Réseau : bon gagnant | Actuelle : bon gagnant | Lignes |
|---|---|---|---|
| 1 | 61.0% | 52.7% | 9920 |
| 2 | 67.5% | 61.7% | 10726 |
| 3 | 73.5% | 68.3% | 12142 |
| 4 | 80.0% | 74.4% | 12680 |
| 5 | 84.1% | 78.9% | 11974 |
| 6 | 89.2% | 86.6% | 9360 |

Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire :

| Âge | Réseau | Évaluation actuelle |
|---|---|---|
| 1 | -0.6 | +2.5 |
| 2 | +0.2 | +3.5 |
| 3 | +0.5 | +4.0 |
| 4 | +0.8 | +4.1 |
| 5 | +1.2 | +4.1 |
| 6 | +1.5 | +4.0 |

```
658394 rows from 18702 games, 3095 features; train 526150, validation 65442, test 66802
epoch 1: train loss 0.5110, validation loss 0.4925 (11 s)
epoch 2: train loss 0.4537, validation loss 0.4930 (13 s)
epoch 3: train loss 0.4144, validation loss 0.5019 (10 s)
epoch 4: train loss 0.3790, validation loss 0.5189 (12 s)
```
Datasets: runs 53205312415
