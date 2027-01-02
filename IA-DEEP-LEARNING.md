# Étude de faisabilité : une IA guidée par deep learning

Statut : étude, aucun code du jeu n'est modifié. Rédigée le 19/12/2026 à partir du code de
`main` (commit `a29f63f`) et de mesures faites sur ce code.

## En bref

- **C'est faisable, et ça vaut le coup.** Le niveau Très difficile manque surtout de
  temps de calcul : sur un téléphone, il ne joue que quelques dizaines de parties
  simulées par décision. Un petit réseau de neurones qui juge une position en environ 1 ms
  au lieu de 300 à 900 ms pour une simulation changerait la donne.
- **Première étape recommandée : un réseau d'évaluation de position** (un perceptron
  multicouche, environ 2 600 entrées, 1 sortie), entraîné sur des parties IA contre IA que
  le dépôt sait déjà générer. Il remplace la fonction `strength` du niveau Très difficile,
  et permet de raccourcir ou de supprimer les simulations.
- **Pas besoin de GPU pour cette étape.** La génération des parties tourne sur
  processeur (le moteur Rust est le goulot d'étranglement) et peut être faite dans GitHub
  Actions, gratuit pour un dépôt public. L'entraînement prend moins d'une heure sur un PC.
- **Sur Android :** un modèle de 0,5 à 1,5 Mo, exécuté par une vingtaine de lignes de Rust
  dans le WebAssembly existant, sans ONNX Runtime ni nouvelle bibliothèque. Objectif :
  une IA au moins aussi forte que Très difficile en **2 à 5 s** par décision au lieu de 20 s.
- **Effort estimé :** 7 à 12 jours de travail pour la première étape, mesures comprises.
  L'étape style AlphaZero viendrait ensuite, seulement si la première tient ses promesses :
  4 à 8 semaines, avec un gain incertain.
- **Code d'origine :** intact. Tout passe par de nouveaux fichiers et par
  `server/src/ai_offline.rs`, qui appartient déjà au fork. Seules 2 lignes de
  `server/src/lib.rs` changent (déclaration des modules).

## 1. Ce que j'ai mesuré

Parties à 2 joueurs (plus barbares et pirates), options par défaut, compilé en `--release`
sur une machine à 4 cœurs, avec un test Rust jetable (non commité) qui reprend
`server/tests/ai_offline_tests.rs`.

| Mesure | Valeur |
|---|---|
| Plateau | 40 cases, toujours dans la grille q ∈ [0, 6], r ∈ [−1, 6] (7 × 8 = 56 emplacements) ; les cases non explorées sont des cases `Unexplored` qui se révèlent par blocs |
| Durée d'une partie | 6 âges ; 175 à 270 coups au total, dont environ 100 à 130 pour un joueur |
| Partie complète, niveau `easy` des deux côtés | 0,23 à 0,43 s (un cœur) |
| Partie complète, niveau Facile (`medium`) des deux côtés | 2,2 à 2,6 s (un cœur) |
| Exécution d'un coup par le moteur | 0,37 à 0,48 ms |
| Copie complète d'une partie en fin de jeu (`from_data(cloned_data())`) | 0,9 à 1,1 ms |
| Taille de la partie en JSON | 6 Ko au début, 72 à 110 Ko à la fin (surtout l'historique) |
| Pièces par joueur, au plus | 12 unités, 3 à 7 villes |

Ce qu'on en déduit pour le niveau Très difficile (`master`) :

- Une simulation de 100 coups coûte de l'ordre de **100 à 150 ms en natif** (exécution du
  coup, choix au hasard, missions des unités), donc environ **300 à 900 ms dans le
  WebAssembly d'un téléphone**, 3 à 6 fois plus lent.
- Avec 20 s par décision, cela fait **20 à 60 simulations en tout**, à répartir entre au
  plus 40 coups candidats. La plupart des coups sont jugés sur une ou deux parties
  aléatoires, ce qui est très bruité. C'est ce qui limite le niveau aujourd'hui, et c'est
  exactement ce qu'un réseau d'évaluation corrige.

## 2. Pourquoi un réseau d'évaluation d'abord

Le Monte Carlo actuel sert à répondre à une seule question : « après ce coup, ma position
est-elle bonne ? ». Il y répond en jouant la suite au hasard, ce qui est lent et bruité.
Un réseau d'évaluation y répond directement, en une milliseconde, après avoir appris sur
des centaines de milliers de positions dont on connaît l'issue.

Comparé à AlphaZero, cette approche :

- **ne demande pas d'encoder les coups**, qui est la partie la plus difficile du jeu (voir
  § 4). Le moteur joue chaque coup candidat sur une copie et le réseau juge la position
  obtenue. La génération de coups de l'IA d'origine (`ai_actions.rs`, `ai_missions.rs`)
  reste la même ;
- **apprend à partir de parties qu'on sait déjà générer**, sans boucle d'auto-apprentissage ;
- **se mesure facilement** : même arène de tests qu'aujourd'hui (`master_ai_beats_expert_ai`) ;
- **garde toutes les protections actuelles** : chaque coup est vérifié par le moteur, et
  l'appli revient au niveau Facile si l'IA plante.

## 3. Encodage de l'état du jeu

Le réseau reçoit un vecteur de nombres, toujours **du point de vue du joueur IA** (« moi »
d'abord, puis l'adversaire). On reprend l'idée d'AlphaZero : des « plans » par case du
plateau, plus des valeurs globales.

### Plans par case (56 emplacements de la grille 7 × 8)

| Groupe | Valeurs par case | Détail |
|---|---|---|
| Terrain | 8 | Stérile, montagne, fertile, forêt, eau, non exploré, épuisé, hors plateau |
| Villes | 2 × 12 | Pour moi et pour l'adversaire : présence, taille (1 à 4), humeur (3), bâtiments (7) |
| Unités | 4 × 6 | Moi, adversaire, barbares, pirates : nombre de colons, infanterie, cavalerie, éléphants, navires, chefs |
| Divers | 4 | Camp barbare, merveille dans la ville, ville capitale, case dans ma zone de départ |

Soit environ 60 valeurs × 56 cases ≈ **3 400 nombres**, dont beaucoup restent à zéro.
Une version plus compacte, sans les cases hors plateau ni les combinaisons impossibles,
tient en **environ 2 200 nombres**.

### Valeurs par joueur (moi, puis l'adversaire)

| Groupe | Taille | Détail |
|---|---|---|
| Ressources et limites | 14 | Nourriture, bois, minerai, idées, or, humeur, culture, et leurs plafonds |
| Avancées | 52 | Une case par avancée (énumération `Advance`) |
| Avancées spéciales et civilisation | ~16 + ~40 | Civilisation (15 + aucune), avancées spéciales, chefs disponibles ou recrutés |
| Merveilles | 2 × ~10 | Construites et cartes en main |
| Points de victoire | ~6 | Total et détail (villes, avancées, objectifs, merveilles, chefs capturés…) |
| Cartes | ~4 | Nombre de cartes action et objectif en main, objectifs remplis, jetons d'événement |

Soit environ **180 nombres par joueur**.

### Valeurs globales

Âge, manche, phase (jeu, déplacement, phase de statut, événement en cours), qui joue,
combien d'actions restent dans le tour, nombre de joueurs : environ **20 nombres**.

**Total : environ 2 600 nombres**, calculés en Rust en environ 0,1 ms par un nouveau
module `ai_features.rs`, sans toucher au moteur (les champs utiles de `Game`, `Player`,
`City` et `Unit` sont déjà lisibles depuis le crate).

### Points de vigilance

- **Informations cachées.** L'IA actuelle reçoit la partie complète, cartes de
  l'adversaire comprises. Pour que le réseau ne « triche » pas en apprenant de ces cartes,
  on n'encode que le **nombre** de cartes de l'adversaire, pas leur contenu. Les cartes en
  main de l'IA peuvent être encodées (une case par carte connue) dans une seconde version.
- **Plus de 2 joueurs.** L'encodage décrit « moi » et le **meilleur adversaire** (celui
  qui a le plus de points), comme le fait déjà `evaluate_with`. Les autres sont résumés
  par quelques totaux. On peut entraîner d'abord à 2 joueurs, le cas le plus joué.
- **Mises à jour du projet d'origine.** Une nouvelle avancée, carte ou règle change
  l'encodage. Il faudra alors réentraîner (quelques heures de machine, voir § 6).
  L'encodage doit lister ses entrées par nom, et un test doit échouer si une
  énumération change de taille, pour qu'on ne charge jamais un modèle périmé.

## 4. Encodage des coups (seulement pour l'étape AlphaZero)

Un réseau « politique » à la AlphaZero donne une probabilité à chaque coup possible.
Dans Clash of Cultures, c'est difficile : les coups ont une structure riche (le coup
« recruter » contient la ville, les unités et le paiement ; le coup « déplacer » contient
les unités et le chemin), et il y en a des milliers de variantes. Une sortie fixe façon
échecs (un neurone par coup) n'est pas réaliste.

Trois options, de la plus simple à la plus ambitieuse :

1. **Pas de réseau politique** : la probabilité d'un coup vient de la valeur de la
   position qu'il produit (« après-état »). C'est ce que fait déjà le tri des coups de
   Difficile avec la formule de points. Recommandé pour commencer.
2. **Score par coup** : chaque coup candidat est décrit par une vingtaine de nombres
   (famille du coup, type d'unité, case de départ et d'arrivée, coût), et une petite tête
   du réseau donne un score à chacun. Les candidats restent ceux de `ai_actions.rs`.
3. **Politique complète** par famille de coups, avec une sortie par case pour les
   déplacements et les fondations de ville. C'est plus fidèle à AlphaZero, mais c'est
   beaucoup de travail, et les paiements restent gérés par la règle actuelle.

## 5. Approche recommandée, par étapes

### Étape 0 : encodage et données (2 à 3 jours)

- Nouveau module `server/src/ai_features.rs` : l'encodage du § 3 et ses tests.
- Nouveau test ignoré ou petit binaire, sur le modèle de `ai_offline_tests.rs`, qui joue
  des parties IA contre IA et écrit pour chaque partie une vingtaine de positions tirées au
  hasard, avec l'issue de la partie (victoire, nul ou défaite, et écart de points final).
- Mélange de niveaux pour que le réseau voie des parties variées : Facile, Moyen, et
  Difficile avec un temps réduit (0,4 s par décision), avec et sans les règles des
  civilisations.

### Étape 1 : réseau d'évaluation pour Très difficile (5 à 9 jours)

- **Entraînement** en Python (PyTorch, environ 200 lignes dans un dossier `training/`) :
  2 600 entrées → 256 → 128 → 1 sortie entre −1 et +1 (probabilité de gagner), avec une
  seconde sortie qui prédit l'écart de points final. Les poids sont exportés dans un petit
  fichier binaire.
- **Inférence en Rust** dans un nouveau module `server/src/ai_net.rs` : trois
  multiplications de matrices, environ 50 lignes, sans dépendance. Les poids sont inclus
  dans le WebAssembly avec `include_bytes!`. C'est plus simple et bien plus léger qu'ONNX
  Runtime Web, dont les fichiers WebAssembly pèsent plusieurs mégaoctets et qui
  demanderait de passer par JavaScript à chaque évaluation. Si le réseau devient plus
  gros, `tract` (lecteur ONNX en Rust pur, compilable en WebAssembly) reste une option.
- **Intégration** dans `ai_offline.rs`, avec deux variantes à comparer dans l'arène :
  - **A, sans simulation** : chaque coup candidat est joué, puis la fin du tour est
    jouée comme le fait le niveau Moyen, et le réseau juge la position obtenue. Quelques
    centaines d'évaluations, soit **1 à 3 s** sur un téléphone.
  - **B, simulations courtes jugées par le réseau** : la recherche actuelle de Très
    difficile, avec des simulations de 20 coups au lieu de 100, jugées par le réseau au
    lieu de `strength`. 5 fois plus de simulations dans le même temps, chacune mieux jugée.
- **Mesures** : la variante retenue doit battre le Très difficile actuel sur au moins
  16 parties (comme les mesures déjà faites), puis on règle son temps de réflexion pour
  qu'elle reste au moins à égalité en 2 à 5 s.
- **Option, si les résultats sont bons :** une 2e passe d'entraînement sur des parties
  jouées par la nouvelle IA (des données plus fortes donnent un réseau plus juste).

### Étape 2 : style AlphaZero (4 à 8 semaines, à décider plus tard)

- Remplacer l'élimination en manches par une vraie recherche arborescente (MCTS avec la
  formule PUCT), guidée par la valeur du réseau et par les probabilités de coups (option 1
  ou 2 du § 4).
- Le hasard (dés, cartes, tuiles révélées) est géré en tirant plusieurs fois les
  résultats possibles dans la recherche, comme le font les IA de jeux de société avec hasard.
- Boucle d'auto-apprentissage : l'IA joue contre elle-même, on réentraîne sur ces
  parties, on garde le nouveau réseau s'il bat l'ancien, et on recommence 5 à 20 fois.
- Gain attendu : une IA nettement plus forte en stratégie à long terme (merveilles,
  objectifs), mais c'est le poste le plus incertain. Le jeu est long, très aléatoire, et
  l'IA d'origine ne génère qu'une partie des coups (paiements, recrutements limités à
  quelques recettes), ce qui plafonne ce que la recherche peut trouver.

## 6. Besoins d'entraînement

| Poste | Étape 1 | Étape 2 (AlphaZero) |
|---|---|---|
| Parties à générer | 20 000 à 50 000 (environ 500 000 à 1 million de positions) | 100 000 et plus, sur 5 à 20 itérations |
| Coût d'une partie (un cœur) | Facile : 2,5 s (mesuré). Difficile à 0,4 s par décision : environ 80 s | Environ 200 s (400 positions explorées par décision, environ 2 ms chacune pour le moteur) |
| Temps machine | Facile : quelques heures. Difficile : environ 450 à 1 100 heures-cœur | Environ 5 000 heures-cœur et plus |
| Entraînement du réseau | Moins d'une heure sur le processeur d'un PC, aucun GPU nécessaire | Quelques heures par itération ; un GPU aide un peu, mais le moteur reste le goulot |
| Matériel | Un PC 8 cœurs : 3 à 6 jours en continu. Ou GitHub Actions : 1 à 3 lancements | Un PC 8 cœurs : 4 semaines et plus. Ou une machine louée avec beaucoup de cœurs (64 cœurs : 3 à 4 jours) |

**GitHub Actions pour l'étape 1.** Le dépôt est public, donc les machines standard de
GitHub sont gratuites. Un lancement peut faire tourner jusqu'à 20 tâches en parallèle,
6 h chacune, soit environ 480 heures-cœur. Un ou deux lancements suffisent pour générer
les données de l'étape 1. L'entraînement lui-même peut aussi y tourner. Pour l'étape 2,
plusieurs semaines de calcul dépassent ce qu'il est raisonnable de demander à Actions : il
faudrait un PC qui tourne la nuit ou une machine louée (de quelques dizaines à quelques
centaines d'euros selon la durée).

Le GPU n'est pas l'élément décisif ici, contrairement aux idées reçues sur AlphaZero : le
réseau est petit, et presque tout le temps passe dans le moteur de règles, qui tourne sur
processeur.

## 7. Intégration hors ligne sur Android

| Point | Estimation |
|---|---|
| Taille du modèle | 2 600 × 256 + 256 × 128 + 128 ≈ 700 000 poids : 2,8 Mo en 32 bits, **0,7 à 1,4 Mo** en 8 ou 16 bits. L'APK fait aujourd'hui 9,1 Mo |
| Bibliothèque | Aucune : inférence en Rust dans le WebAssembly déjà chargé par `ai.worker.ts` |
| Temps d'une évaluation | Environ 700 000 multiplications, de l'ordre de **1 ms** sur un téléphone (moins avec les instructions SIMD du WebAssembly), plus 0,1 ms pour l'encodage |
| Temps par décision | Variante A : 1 à 3 s. Variante B : réglable, objectif 3 à 5 s |
| Mode avion | Inchangé : les poids sont dans le fichier WebAssembly, déjà mis en cache par le service worker |
| Mémoire | Quelques Mo de plus, négligeable |
| Côté appli | Un niveau de plus dans `ai-client.ts` (par exemple « Expert ») ou remplacement du moteur de « Très difficile » ; le worker n'a pas besoin de changer |

Le niveau peut être ajouté à côté des quatre niveaux actuels pendant les essais, puis
remplacer Très difficile s'il est meilleur et plus rapide.

## 8. Impact sur le code d'origine

| Fichier | Changement |
|---|---|
| `server/src/ai_features.rs` | Nouveau : encodage de l'état |
| `server/src/ai_net.rs` | Nouveau : lecture des poids et inférence |
| `server/assets/ai-value.bin` (ou équivalent) | Nouveau : poids du réseau |
| `server/src/ai_offline.rs` | Fichier du fork : nouveau niveau ou nouvelle évaluation |
| `server/src/lib.rs` | 2 lignes : `pub mod ai_features;` et `pub mod ai_net;` |
| `server/tests/` | Nouveau générateur de données et nouvelles arènes |
| `training/` | Nouveau : script Python d'entraînement, hors du build du jeu |
| `web-client/offline-app/ai-client.ts` | Fichier du fork : nom du niveau dans l'appli |

Aucun fichier du moteur de règles n'est modifié, donc les mises à jour du projet
d'origine continuent à se fusionner comme aujourd'hui. Le seul effet d'une mise à jour est
un éventuel réentraînement si elle ajoute du contenu (voir § 3).

## 9. Risques

- **Données faibles.** Le réseau apprend à juger des positions de parties entre IA
  moyennes. Il peut mal juger des positions qu'un humain fort crée. La 2e passe
  d'entraînement de l'étape 1 et l'étape 2 réduisent ce risque.
- **Beaucoup de hasard.** L'issue d'une partie dépend beaucoup des dés et des cartes : il
  faut beaucoup de parties pour un signal fiable. C'est prévu dans les volumes du § 6.
- **Gain non garanti.** Si le réseau n'apporte rien face à `strength`, on l'aura su après
  l'étape 1 (7 à 12 jours) sans avoir touché au jeu en production : c'est l'intérêt de
  commencer petit.
- **Temps sur les vieux téléphones.** La variante A a un temps presque fixe ; la
  variante B est bornée en temps comme aujourd'hui.

## 10. Planning et effort

| Étape | Travail | Temps machine | Résultat vérifiable |
|---|---|---|---|
| 0. Encodage et données | 2 à 3 jours | Quelques heures (Actions) | Un jeu de données de 500 000 positions et plus, tests de l'encodage |
| 1a. Entraînement | 1 à 2 jours | Moins d'une heure | Précision du réseau sur des parties qu'il n'a pas vues, comparée à `strength` |
| 1b. Inférence Rust et intégration | 2 à 3 jours | — | Temps par évaluation mesuré dans le WebAssembly, tests Playwright en taille smartphone |
| 1c. Arène et réglages | 2 à 4 jours | 1 à 2 jours | Nouveau niveau contre Très difficile sur 16 parties et plus, temps par décision |
| **Total étape 1** | **7 à 12 jours** | | Une PR avec un nouveau niveau, l'APK et la version web à jour |
| 2. Style AlphaZero (option) | 3 à 5 semaines | 2 à 4 semaines | Nouvelle IA contre celle de l'étape 1 |

## Sources

- Limites de GitHub Actions (6 h par tâche, 20 tâches simultanées en offre gratuite,
  256 tâches par matrice) : <https://docs.github.com/en/actions/reference/limits>
- Déploiement d'ONNX Runtime Web (fichiers WebAssembly à embarquer, et leur poids) :
  <https://onnxruntime.ai/docs/tutorials/web/deploy.html>
- `tract`, lecteur ONNX en Rust : <https://docs.rs/crate/tract-onnx/latest>

## Avancement

### Étape 0 : encodage et données (faite)

- `server/src/ai_features.rs` : une position devient **2 999 nombres** entiers (0 à 255),
  vue par un joueur contre son meilleur adversaire : 47 valeurs par case de la grille 7 × 8
  (terrain, ville, bâtiments, unités de chaque camp), environ 220 par joueur (ressources,
  points de victoire détaillés, avancées, merveilles, civilisation, nombre de cartes) et
  14 valeurs globales. Chaque valeur a un nom (`features.txt`). Un test échoue si leur
  nombre change, pour ne jamais charger un réseau périmé. Les cartes de l'adversaire ne sont
  que comptées.
- `server/tests/ai_dataset.rs` : le test ignoré `generate_dataset` joue des parties à
  2 joueurs entre Facile, Moyen et Difficile (0,4 s par décision), un quart sans les règles
  des civilisations, et enregistre environ 15 positions par partie, des deux points de vue.
- **Cible d'entraînement : le résultat final de la partie** (victoire, nul, défaite, et
  écart de points final), pas le score du moment. C'est ce qui doit permettre au réseau de
  ne pas valoriser des points rapides qui ne mènent pas à la victoire (par exemple des
  avances achetées sans s'en servir). Chaque ligne garde aussi la note actuelle de Très
  difficile (`strength_diff`), pour comparer le réseau à la formule à l'étape 1.
- Workflow `AI dataset` (`.github/workflows/ai-dataset.yml`), lancé à la main depuis
  l'onglet Actions : 20 tâches de 4 cœurs, 5 h au plus chacune, soit de l'ordre de 20 000
  parties et 600 000 lignes. Résultat : un artefact `ai-dataset` d'environ 30 à 50 Mo
  compressé, gardé 30 jours, avec un résumé (taux de victoire par niveau). Sur une pull
  request, il ne joue que quelques parties pour vérifier que tout marche.

Mesuré en local (4 cœurs) : 6 parties en 64 s, aucune partie bloquée, environ
3 000 octets par ligne avant compression et 50 octets après (`gzip -9`).

### Étape 1a : entraînement (faite)

Données : 19 941 parties générées en 2 h sur 20 machines GitHub Actions, 704 210 lignes
(34 Mo compressées). Entraînement par le workflow `AI train` (numpy, quelques minutes).
Mesures sur 10 % des parties, jamais vues à l'entraînement. L'évaluation actuelle est la
note de Très difficile (`strength`), convertie en probabilité de victoire pour chaque âge.

| Juge | Perte log | Brier | Bon gagnant prédit |
|---|---|---|---|
| Réseau 2 999 → 128 → 64 → 2 | **0,496** | **0,161** | **74,6 %** |
| Évaluation actuelle | 0,550 | 0,181 | 70,9 % |

| Âge | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Réseau : bon gagnant | 60,3 % | 66,4 % | 70,9 % | 78,4 % | 82,7 % | 88,6 % |
| Actuelle : bon gagnant | 52,3 % | 61,2 % | 69,2 % | 74,4 % | 80,0 % | 87,6 % |

Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire : le
réseau lui donne **2 à 3 fois moins de valeur** que la formule à partir de l'âge 2
(+1,4 à +1,7 contre +3,3 à +4,3), ce qui va dans le sens de la remarque de Pierrick sur les
avances achetées trop vite.

Remarques :
- Un premier réseau plus gros (256 → 128) apprenait les parties par cœur dès la 2e passe
  (perte 0,555). Le réseau plus petit et plus régularisé est meilleur, mais atteint encore
  son meilleur score à la 1re passe : plus de parties l'amélioreraient sans doute.
- Le réseau juge mieux les positions, mais seule l'arène de l'étape 1c dira si l'IA qui
  l'utilise joue mieux.
- Modèle : `ai-value.bin` (environ 0,8 Mo), artefact `ai-model` du run `AI train`.

### Étapes 1b et 1c : intégration et arène (faites)

- `server/src/ai_net.rs` lit le réseau (`server/assets/ai-value.bin`, 0,8 Mo, inclus dans
  le WebAssembly) : environ 0,2 ms par position en natif, sans bibliothèque.
- Niveau `Neural` : la recherche de Très difficile, avec des simulations de 20 coups
  jugées par le réseau (probabilité de victoire), et le réseau choisit les 40 coups à
  simuler. 5 s par décision dans l'appli.
- Arène (workflow `AI arena`, temps de l'appli divisés par 10), contre l'ancien Très
  difficile (`master`) :

| Réglage | Parties | Victoires Neural | Nuls | Victoires master | Écart moyen |
|---|---|---|---|---|---|
| Neural 0,5 s contre master 2 s | 30 | 14 | 2 | 14 | −3,0 points |
| Neural 2 s contre master 2 s | 30 | 14 | 0 | 16 | −2,1 points |

- **Décision de Pierrick (19/12/2026) :** Très difficile utilise désormais `neural`
  (même force, 5 s au lieu de 20 s). `master` reste dans le moteur.
- Plus de temps n'aide pas `neural` : la recherche reste limitée par les simulations au
  hasard. Pistes si l'on veut une IA plus forte : réentraîner sur les parties de `neural`,
  plus de parties, ou une recherche sans simulation au hasard (variante A).

### Feuille de route, étape 2 : apprendre de ses propres parties (faite, sans gain)

Deux itérations, du 19 au 20/12/2026 (calculs dans GitHub Actions) :

| Itération | Nouvelles parties | Entraînement sur | Réseau : bon gagnant (formule) | Arène contre le réseau livré (32 parties, 0,5 s chacun) |
|---|---|---|---|---|
| 1 | 19 968, jouées par `neural` (surtout contre lui-même) | 40 000 parties | 77,5 % (73,7 %) | 19 victoires, 13 défaites, +0,8 point |
| 2 | 19 943, jouées par le réseau de l'itération 1 | 60 000 parties | 77,3 % (73,7 %) | 12 victoires, 20 défaites, −1,4 point |

- Valeur d'une avance achetée avec 2 ressources : le réseau de l'itération 2 lui donne
  +0,1 à +1,7 point de probabilité de victoire, contre +4,4 à +5,2 pour la formule. Les
  réseaux appris sur leurs propres parties valorisent de moins en moins les avances.
- Mais l'arène ne montre **aucun gain net** : 19/32 puis 12/32 restent dans le hasard
  d'une partie (sur 32 parties, l'écart typique dû au hasard est d'environ ±3 victoires).
  Le réseau livré n'est donc pas remplacé.
- Les réseaux sont gardés sur les branches `ai-model-gen1` et `ai-model-gen2`.
- Lecture : le réseau juge déjà bien les positions, mais la force de l'IA reste limitée
  par la recherche (simulations au hasard, coups candidats de l'IA d'origine). Les
  pistes suivantes de la feuille de route (apprendre quels coups essayer, recherche
  arborescente) visent ce point.

### Feuille de route, étape 3 : apprendre quels coups essayer (faite, sans gain)

Le 20/12/2026 (calculs dans GitHub Actions) :

- Un coup est décrit par ce qu'il change dans l'encodage de la position. Un petit
  réseau (2 999 entrées de position, 64 neurones) note chaque coup légal ; la recherche
  ne simule ensuite que les K mieux notés (`neuralpK` dans l'arène).
- Données : 942 443 décisions de `neural` contre lui-même (30 % des décisions de
  ~20 000 parties), 12,7 coups légaux en moyenne. Le réseau apprend le coup que la
  recherche a fini par choisir.
- Sur des parties jamais vues, le coup choisi est en tête du réseau dans 36,1 % des cas
  (33,9 % avec l'ordre actuel), dans ses 3 premiers dans 66,4 % des cas (63,2 %).
- Arène contre `neural` (32 parties, 0,5 s chacun) : K = 6 donne 16 victoires, 2 nuls,
  14 défaites (−0,5 point en moyenne) ; K = 4 donne 16 victoires, 1 nul, 15 défaites
  (−0,4 point). **Aucun gain net** : le jeu n'est pas modifié (`ai-policy.bin` reste
  vide et le niveau Neural n'utilise pas ce réseau).
- Le réseau est gardé sur la branche `ai-policy`, l'outillage reste en place
  (`policy_rate` d'ai-dataset, `policy` d'ai-train, `a_policy_ref` d'ai-arena).
- Lecture : l'ordre actuel des coups (par le réseau d'évaluation) est déjà presque aussi
  bon, et avec 12 à 13 coups légaux en moyenne la recherche les essaie déjà presque
  tous. La force reste limitée par la qualité des simulations, pas par le choix des
  coups à simuler.

Correction (01/01/2027) : dans ces deux arènes, l'IA A utilisait par défaut le réseau
d'évaluation de la branche `ai-model` (entrée `a_model_ref`), pas celui livré. Elles
sont rejouées ci-dessous avec le réseau livré des deux côtés : toujours aucun gain.

### Pistes 1 et 2 : planificateur sans hasard, coups élargis (faites, sans gain)

Le 01/01/2027, arènes de 160 parties contre `neural:500` (le Très difficile livré,
temps de l'app divisés par 10), même réseau d'évaluation des deux côtés :

| IA testée | Victoires | Nuls | Défaites | Écart moyen |
|---|---|---|---|---|
| `planner:200` : fins de tour par recherche en faisceau (largeur jusqu'à 16), jugées par le réseau | 58 | 8 | 94 | −0,3 |
| `plannerw1:2000` : une seule suite (la meilleure coup par coup) | 47 | 6 | 107 | −0,7 |
| `plannerw64:500` : faisceau jusqu'à 64, même temps que `neural` | 55 | 5 | 100 | −0,7 |
| `plannerow16:500` : joue aussi le tour suivant de l'adversaire avant de juger | 59 | 7 | 94 | +0,2 |
| `neuralp6:500` (étape 3, rejouée) : le réseau des coups garde 6 coups à simuler | 75 | 10 | 75 | −0,3 |
| `neuralw:500` : `neural` avec d'autres paiements (moins de chaque ressource, plus d'or) et des recrutements de 1 ou 2 unités | 78 | 7 | 74 | −0,5 |

- Le planificateur (`Level::Planner`) est rapide (moins d'une seconde par coup) mais
  nettement plus faible : sans simulations, les erreurs du réseau ne se moyennent pas,
  et la recherche choisit les positions qu'il surestime.
- Les coups élargis (`Search::wide`) n'apportent rien de mesurable : les paiements et
  recrutements de l'IA d'origine ne sont pas ce qui limite sa force.
- Rien ne change dans le jeu. L'arène accepte maintenant l'entrée `games` (4 parties
  par job) : 160 parties prennent environ 10 à 30 minutes dans GitHub Actions.

### Main de l'IA visible et simulations par règles (faites, intégrées)

Le 02/01/2027, arènes de 160 parties contre le Très difficile d'alors (`neural:500` :
simulations au hasard, réseau sans la main) :

| IA testée | Victoires | Nuls | Défaites | Écart moyen |
|---|---|---|---|---|
| Simulations par règles simples (`Rollout::Rules`) | 93 | 13 | 54 | +0,3 |
| Règles, puis le meilleur de 3 coups par `strength` (`Rollout::Greedy`) | 20 | 5 | 135 | −5,4 |
| Réseau qui voit la main de l'IA | 92 | 9 | 58 | +1,9 |
| Les deux (règles + main), 5 s | 98 | 7 | 55 | +1,9 |
| Les deux, 2 s seulement | 47 | 5 | 108 | −1,4 |

- **Main de l'IA** (`encode_with_hand`, 96 valeurs de plus, la main adverse reste
  seulement comptée) : pour chaque objectif, 0 s'il n'est pas en main, sinon 1 + son
  avancement en dixièmes (11 : réalisable) ; le nombre de chaque carte action ; les cartes
  merveille. Réseau entraîné sur 18 702 parties (mêmes niveaux que l'étape 1, entrée
  `hand=1` d'ai-dataset) : bon gagnant prédit 76,0 % (formule 70,5 %), contre 74,6 %
  (formule 70,9 %) pour le réseau précédent. Gardé sur la branche `ai-model-hand`.
- **Simulations par règles** : au lieu d'un type de coup tiré uniformément (l'IA
  d'origine), les types sont pondérés : fonder une ville et merveilles 4, avancées et
  bâtiments 3, récolte, recrutement, cartes action et déplacements 2, le reste 1. Même
  coût qu'avant. Comparer 3 coups à chaque pas rend les simulations trop lentes.
- Le niveau Neural (Très difficile de l'app) utilise maintenant les deux, à 5 s : avec
  2 s, il est nettement plus faible, le temps de réflexion reste donc inchangé.
