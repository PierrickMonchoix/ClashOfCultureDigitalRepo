## Réseau des coups : résultats

942443 décisions, 12.7 coups légaux en moyenne. Mesures sur 10 % des parties, jamais vues à l'entraînement : part des décisions où le coup choisi par la recherche est parmi les k premiers.

| k | Réseau des coups | Ordre actuel (réseau d'évaluation) |
|---|---|---|
| 1 | 36.1% | 33.9% |
| 3 | 66.4% | 63.2% |
| 12 | 93.0% | 91.0% |

```
epoch 1: validation {'loss': 1.8567, 'network': {1: 0.3501, 3: 0.653, 12: 0.9233}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (221 s)
epoch 2: validation {'loss': 1.8438, 'network': {1: 0.3534, 3: 0.6571, 12: 0.9257}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (219 s)
epoch 3: validation {'loss': 1.8369, 'network': {1: 0.3554, 3: 0.6599, 12: 0.9293}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (218 s)
epoch 4: validation {'loss': 1.8317, 'network': {1: 0.3571, 3: 0.6625, 12: 0.929}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (218 s)
epoch 5: validation {'loss': 1.8272, 'network': {1: 0.3586, 3: 0.6642, 12: 0.93}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (219 s)
epoch 6: validation {'loss': 1.8239, 'network': {1: 0.3598, 3: 0.6654, 12: 0.9305}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (218 s)
epoch 7: validation {'loss': 1.822, 'network': {1: 0.3603, 3: 0.6652, 12: 0.9309}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (218 s)
epoch 8: validation {'loss': 1.8202, 'network': {1: 0.3609, 3: 0.6658, 12: 0.9314}, 'value_order': {1: np.float64(0.3383), 3: np.float64(0.6326), 12: np.float64(0.9096)}} (219 s)
```
Datasets: runs 50606418946
