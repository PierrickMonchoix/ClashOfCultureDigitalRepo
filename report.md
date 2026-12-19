## Réseau d'évaluation : résultats

1401746 lignes, 39909 parties, 2999 entrées, couches cachées [128, 64]. Mesures sur 10 % des parties, jamais vues à l'entraînement.

| Juge | Perte log (plus bas = mieux) | Brier | Bon gagnant prédit |
|---|---|---|---|
| Réseau | 0.4627 | 0.1455 | 77.5% |
| Évaluation actuelle (Très difficile) | 0.5188 | 0.1671 | 73.7% |

Erreur moyenne du réseau sur l'écart de points final : 3.32

| Âge | Réseau : bon gagnant | Actuelle : bon gagnant | Lignes |
|---|---|---|---|
| 1 | 64.7% | 55.9% | 21118 |
| 2 | 72.0% | 66.7% | 23094 |
| 3 | 75.5% | 73.6% | 25198 |
| 4 | 80.2% | 77.0% | 26166 |
| 5 | 84.0% | 81.7% | 25234 |
| 6 | 88.5% | 86.0% | 19826 |

Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire :

| Âge | Réseau | Évaluation actuelle |
|---|---|---|
| 1 | +2.1 | +2.8 |
| 2 | +2.5 | +4.1 |
| 3 | +2.2 | +4.6 |
| 4 | +1.8 | +4.5 |
| 5 | +1.6 | +4.3 |
| 6 | +1.6 | +4.6 |

```
1401746 rows from 39909 games, 2999 features; train 1119610, validation 141500, test 140636
epoch 1: train loss 0.4816, validation loss 0.4758 (33 s)
epoch 2: train loss 0.4387, validation loss 0.4770 (53 s)
epoch 3: train loss 0.4071, validation loss 0.4866 (63 s)
epoch 4: train loss 0.3808, validation loss 0.5006 (70 s)
```
Datasets: runs 50471445029,50504853710
