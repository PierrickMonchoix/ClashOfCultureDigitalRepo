## Réseau d'évaluation : résultats

2085922 lignes, 59852 parties, 2999 entrées, couches cachées [128, 64]. Mesures sur 10 % des parties, jamais vues à l'entraînement.

| Juge | Perte log (plus bas = mieux) | Brier | Bon gagnant prédit |
|---|---|---|---|
| Réseau | 0.4652 | 0.1467 | 77.3% |
| Évaluation actuelle (Très difficile) | 0.5168 | 0.1662 | 73.7% |

Erreur moyenne du réseau sur l'écart de points final : 3.27

| Âge | Réseau : bon gagnant | Actuelle : bon gagnant | Lignes |
|---|---|---|---|
| 1 | 64.9% | 57.2% | 31188 |
| 2 | 72.4% | 67.4% | 34222 |
| 3 | 75.9% | 73.4% | 37284 |
| 4 | 79.7% | 77.0% | 38720 |
| 5 | 82.8% | 81.4% | 37788 |
| 6 | 87.4% | 84.5% | 29710 |

Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire :

| Âge | Réseau | Évaluation actuelle |
|---|---|---|
| 1 | +0.1 | +4.6 |
| 2 | +1.7 | +5.2 |
| 3 | +1.3 | +5.2 |
| 4 | +1.2 | +4.8 |
| 5 | +1.3 | +4.4 |
| 6 | +1.6 | +4.7 |

```
2085922 rows from 59852 games, 2999 features; train 1668180, validation 208830, test 208912
epoch 1: train loss 0.4735, validation loss 0.4712 (55 s)
epoch 2: train loss 0.4406, validation loss 0.4710 (85 s)
epoch 3: train loss 0.4179, validation loss 0.4772 (102 s)
epoch 4: train loss 0.3991, validation loss 0.4873 (107 s)
epoch 5: train loss 0.3842, validation loss 0.4950 (108 s)
```
Datasets: runs 50471445029,50504853710,50542203246
