# Comment réfléchissent les IA

Ce document explique comment chaque niveau d'IA de la version hors ligne choisit ses coups.
Le code est dans `server/src/ai_offline.rs` (les quatre niveaux), qui réutilise la génération
de coups de l'IA d'origine : `server/src/ai_actions.rs` (actions possibles),
`server/src/ai_missions.rs` (déplacements des unités) et `server/src/ai.rs` (Monte Carlo).

| Niveau dans l'appli | Niveau moteur | Idée en une phrase | Temps par décision |
|---|---|---|---|
| Facile | `medium` | Essaie chaque coup et garde celui qui donne la meilleure position. | quasi instantané |
| Moyen | `hard` | Pour ses 4 meilleurs coups, joue la fin de son tour et garde le meilleur tour. | rapide |
| Difficile | `expert` | Simule des parties entières au hasard après chacun de ses meilleurs coups. | ~8 s |
| Très difficile | `neural` | Même recherche, avec des simulations de 20 coups choisis par des règles simples, dont la position finale est jugée par un réseau de neurones entraîné sur des parties d'IA, qui voit aussi la main de l'IA (voir `IA-DEEP-LEARNING.md`). Plus fort que l'ancien `master` (simulations de 100 coups, ~20 s), qui reste dans le moteur. | ~5 s |

La correspondance est faite dans `web-client/offline-app/ai-client.ts`. L'IA « coups au
hasard » (`easy`) existe encore dans le moteur mais n'est plus proposée.

## Ce qui est commun à tous les niveaux

### Où l'IA tourne

L'IA est compilée en WebAssembly et tourne dans un *worker* du navigateur
(`web-client/offline-app/ai.worker.ts`), pour que le plateau reste fluide pendant qu'elle
réfléchit. Le worker garde une IA par siège et par niveau pendant toute la partie, ce qui
lui permet de se souvenir des missions de ses unités d'un coup à l'autre.

Si le moteur plante pendant la réflexion, l'appli relance un worker neuf (avec un autre
hasard) et redemande le coup. Au troisième essai, elle demande le coup au niveau Facile, pour
que la partie ne reste jamais bloquée.

### Un coup n'est jamais illégal

Chaque coup envisagé est d'abord joué sur une **copie** de la partie par le moteur de règles.
Si le moteur le refuse, le coup est simplement écarté. L'IA ne peut donc pas tricher ni
proposer un coup interdit.

### D'où viennent les coups envisagés

L'IA ne parcourt pas tous les coups imaginables (il y en aurait beaucoup trop, surtout avec
les différentes façons de payer). Elle reprend la liste de coups « raisonnables » de l'IA du
projet d'origine, rangés par familles :

- **Actions du tour** : avancée, fonder une ville, construire, recruter, collecter, rendre
  des villes heureuses, tentative d'influence culturelle, carte action, carte merveille et
  actions spéciales des avancées ou des civilisations (sauf le Calendrier, qui ne fait que
  montrer des cartes, et l'Armée impériale, qui pose problème).
- **Recrutement** : quelques « recettes » seulement : un navire, une armée
  (éléphant, cavalerie, infanterie), de l'infanterie seule, un colon, ou un colon escorté
  d'infanterie.
- **Paiement** : l'IA paie toujours avec la première combinaison de ressources valable ; elle
  ne cherche pas la façon de payer la plus économe.
- **Réponses aux événements** (choisir une avancée, un joueur, des cartes, payer…) : toutes
  les réponses valables sont proposées, sauf quelques cas où il y en aurait trop (on prend
  alors la plus petite ou la plus grande sélection).
- **Déplacements d'unités** : voir « Missions » ci-dessous.

Pour un tour donné, l'IA tire au plus 80 coups dans cette liste (une famille au hasard, puis
un coup au hasard dans la famille, et ainsi de suite) et ajoute toujours « Fin du tour » et
« Arrêter le mouvement ». Elle choisit sa civilisation au hasard parmi celles encore libres.

### Missions des unités

Les unités ne sont pas déplacées case par case au hasard : chaque unité reçoit une
**mission** avec une cible, et à chaque déplacement l'IA l'envoie sur la case atteignable
ce tour-ci la plus proche de cette cible.

- **Unités de combat** : explorer une zone inconnue, défendre une de ses villes menacée
  (unités ou villes ennemies proches), prendre une ville d'un adversaire, prendre un camp
  barbare, attaquer des unités d'un adversaire, attaquer des barbares.
- **Colons** : aller fonder une ville sur la meilleure case libre, ou explorer. Une case est
  bonne si elle touche une montagne, une forêt, des terres fertiles (ou arides avec
  l'Irrigation, ou de l'eau avec la Pêche), et un peu mieux si elle est au bord de l'eau
  (surtout pour la deuxième ville). Elle perd beaucoup de valeur si des ennemis sont proches,
  et elle est divisée par la distance au colon.
- **Navires** : attaquer les pirates.
- **Exploration** : vers les cases inconnues proches de la capitale, en évitant d'envoyer
  deux unités au même endroit.

Quand une unité a plusieurs missions possibles, l'IA en choisit une **au hasard**. (Dans le
projet d'origine, ce choix peut être fait par simulation, mais cela demande plusieurs fils
d'exécution, ce que le WebAssembly du téléphone n'a pas.) Une mission terminée (cible atteinte,
ville prise, ennemi détruit…) libère l'unité, qui en reçoit une nouvelle.

### Comment l'IA juge une position

Facile et Moyen (et le tri des coups de Difficile et Très difficile) notent une position du
point de vue de l'IA avec la formule suivante (`evaluate_with`, poids `Weights::MEDIUM`) :

| Élément | Points |
|---|---|
| Chaque point de victoire de l'IA | +10 |
| Chaque point de victoire du meilleur adversaire | −3 |
| Chaque ville | +4 |
| Chaque niveau de taille de ville | +1,5 |
| Ville heureuse / en colère | +1 / −2 |
| Chaque unité (colon) | +1 (+1,5) |
| Chaque avancée | +1 |
| Chaque nourriture, bois, minerai ou idée | +0,4 |
| Chaque or | +0,5 |
| Chaque jeton d'humeur ou de culture | +0,6 |

Autrement dit : les points de victoire d'abord, puis ce qui permet d'en marquer plus tard.
Un déplacement d'unité change rarement la note à lui seul ; il reçoit donc un petit bonus
(+0,8) s'il fait avancer une mission. Enfin, un peu de hasard (entre 0 et 0,25, moins
qu'une ressource) départage les coups presque égaux, pour que l'IA ne joue pas toujours
exactement la même partie.

## Facile (`medium`) : un coup d'avance

1. Tirer jusqu'à 80 coups possibles.
2. Jouer chacun sur une copie de la partie.
3. Noter la position obtenue (tableau ci-dessus).
4. Jouer le coup le mieux noté.

C'est une IA **gloutonne** : elle prend toujours ce qui rapporte tout de suite. Elle ne voit
pas qu'un coup qui coûte maintenant (par exemple dépenser des ressources pour une
construction qui servira au tour suivant) peut être meilleur ensuite, et elle ne pense pas à
ce que fera l'adversaire.

## Moyen (`hard`) : jusqu'à la fin de son tour

1. Faire comme Facile et garder les **4 coups les mieux notés**.
2. Pour chacun, continuer son tour sur une copie de la partie en jouant comme Facile (avec
   au plus 20 coups envisagés à chaque étape), jusqu'à la fin de son tour ou au plus 6 coups.
3. Noter la position **à la fin du tour**.
4. Jouer le premier coup de la suite qui finit le mieux.

Elle voit donc les combinaisons d'actions d'un même tour (par exemple collecter puis
construire). Elle ne simule pas la réponse de l'adversaire : cela a été essayé et rendait
l'IA plus faible, car prévoir l'adversaire avec une IA aussi simple que Facile donnait des
prévisions trompeuses. Résultat mesuré : environ 2 victoires sur 3 contre Facile.

## Difficile (`expert`) : simulations Monte Carlo

C'est l'IA Monte Carlo du projet d'origine, adaptée pour tourner sur un seul fil d'exécution
et avec un temps limité.

1. **Liste des coups** : tous les coups de l'IA d'origine (missions comprises), plus « Fin du
   tour » et « Arrêter », sans doublons. S'il n'y a qu'un coup possible, il est joué tout de
   suite.
2. **Présélection** : les coups sont notés comme le ferait Facile et seuls les **40 meilleurs**
   sont gardés, pour qu'un téléphone lent puisse quand même simuler plusieurs parties pour
   chacun.
3. **Simulations** : pour chaque coup, l'IA joue la suite de la partie **jusqu'à la fin**, pour
   tous les joueurs, avec des coups tirés au hasard (une famille au hasard puis un coup au
   hasard, les unités suivant leurs missions). Une partie simulée finie vaut :
   points de victoire de l'IA − points du meilleur adversaire.
   Une simulation est arrêtée après 3 000 coups (dans de rares positions, celles de l'IA
   d'origine tournaient sans fin et l'IA ne répondait plus).
4. **Élimination en 3 manches** : le temps restant est partagé entre les coups encore en
   course. À la fin de chaque manche, chaque coup a une moyenne de ses simulations, et la
   **moitié la moins bonne est éliminée**. Les meilleurs coups reçoivent donc de plus en plus
   de simulations.
5. Le coup avec la **meilleure moyenne** est joué.

Le temps de réflexion est d'environ **8 secondes** de temps réel : un téléphone plus lent
joue moins de simulations dans ce temps, et l'IA y est donc un peu moins forte.

Pourquoi ça marche : un coup qui mène souvent à des fins de partie favorables, même avec
une suite jouée au hasard, est en général un bon coup. Limite : les parties simulées sont
jouées au hasard, donc très « bruitées » ; il faut beaucoup de simulations pour que la
moyenne veuille dire quelque chose, et une stratégie à long terme précise (préparer une
merveille, un objectif) est mal perçue.

Résultat mesuré : 4 victoires sur 4 contre Moyen, avec 11 points d'écart en moyenne.

## Très difficile (`master`) : simulations courtes et plus nombreuses

Même méthode que Difficile, avec deux changements :

- **~20 secondes** par décision au lieu de 8.
- Chaque simulation **s'arrête après 100 coups** (environ 4 tours à deux joueurs) au lieu
  d'aller jusqu'à la fin. La position atteinte est jugée par la « force » de chaque joueur :
  ses points de victoire plus ce qui en produit (la même formule que ci-dessus, divisée par
  10 pour être en points de victoire, sans le malus de l'adversaire). Le score est la force
  de l'IA moins celle du meilleur adversaire.

Une simulation courte coûte beaucoup moins cher qu'une partie complète : l'IA en fait bien
plus dans le même temps, et chacune est moins soumise au hasard des dizaines de tours
suivants. Les moyennes sont donc plus fiables.

Résultat mesuré (temps réduits dans le même rapport, 1 s contre 0,4 s) : 14 victoires,
1 nul et 1 défaite sur 16 parties contre Difficile, avec 7 points d'écart en moyenne.

## Ce que les IA ne font pas (bon à savoir pour les battre)

- Elles ne paient pas de la façon la plus économe.
- Leurs colons et éclaireurs n'évitent pas les troupes ennemies sur leur chemin.
- Elles ne choisissent pas les missions de leurs unités de façon réfléchie (tirage au
  hasard entre les missions possibles), et n'utilisent pas les navires pour transporter des
  troupes.
- Facile et Moyen ne regardent l'adversaire qu'à travers ses points de victoire.
- Elles n'utilisent pas le Calendrier ni l'Armée impériale.
- Difficile et Très difficile jugent leurs coups avec des suites jouées au hasard : elles
  sont fortes en tactique à court terme, moins pour les plans à long terme.

## Réglages

Les constantes sont en haut de `server/src/ai_offline.rs` :

| Constante | Valeur | Rôle |
|---|---|---|
| `MAX_CANDIDATES_MEDIUM` | 80 | Coups tirés par décision |
| `HARD_BRANCHES` | 4 | Moyen : coups explorés jusqu'à la fin du tour |
| `HARD_TURN_DEPTH` | 6 | Moyen : coups joués au plus dans cette exploration |
| `MAX_CANDIDATES_LOOKAHEAD` | 20 | Moyen : coups envisagés à chaque étape de l'exploration |
| `EXPERT_THINK_MS` | 8000 | Difficile : temps par décision (ms) |
| `EXPERT_MAX_MOVES` | 40 | Difficile et Très difficile : coups simulés au plus |
| `EXPERT_PRUNING_ROUNDS` | 3 | Manches d'élimination |
| `ROLLOUT_MAX_MOVES` | 3000 | Difficile : longueur maximale d'une partie simulée |
| `MASTER_THINK_MS` | 20000 | Très difficile : temps par décision (ms) |
| `MASTER_HORIZON` | 100 | Très difficile : coups par simulation |
| `Weights::MEDIUM` | voir tableau | Poids de l'évaluation d'une position |

Les matchs entre niveaux se lancent avec les tests Rust (voir `OFFLINE.md`).
