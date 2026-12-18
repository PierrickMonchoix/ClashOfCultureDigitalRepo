# Clash of Cultures — version hors ligne (web et Android)

Ce fork ajoute au projet [boardgamers/clash](https://github.com/boardgamers/clash) une
version jouable **sans serveur ni connexion**, contre une IA.

## Ce qui change par rapport au projet d'origine

- `web-client/offline.html` et `web-client/offline-app/` : un hôte local qui remplace le
  serveur boardgamers. Le moteur Rust (WebAssembly) tourne dans le navigateur, la partie est
  enregistrée dans le `localStorage`, et l'interface d'origine (`viewer.html`) est inchangée.
- `GameOptions::without_civilizations` (`server/src/game.rs`, `server/src/cache.rs`) : partie
  sans les règles des civilisations (jeu de base).
- `server/src/ai_offline.rs` : les IA hors ligne, monothread, utilisables en WebAssembly. Elles
  reprennent la génération de coups de l'IA Monte Carlo existante et vérifient chaque coup avec
  le moteur avant de le jouer. Dans l'appli :
  - « Facile » (niveau moteur `medium`) joue chaque coup possible sur une copie de la partie et
    garde celui qui mène à la meilleure position (points de victoire, villes, unités, avancées,
    ressources) ;
  - « Moyen » (`hard`) joue en plus la fin de son tour pour ses 4 meilleurs coups et garde celui
    qui finit le tour dans la meilleure position (environ 2 victoires sur 3 contre `medium`) ;
  - « Difficile » (`expert`) est l'IA Monte Carlo du projet d'origine, en version monothread et
    limitée en temps : ses coups (au plus 40, les plus prometteurs) sont joués jusqu'à la fin de la partie
    autant de fois que possible en ~8 s, en éliminant la moitié la moins bonne à chaque tour
    d'évaluation (4 victoires sur 4 contre `hard` avec 3 s de réflexion, +11 points en moyenne).
  - « Très difficile » (`master`) est la même recherche avec ~20 s par décision, dont les
    parties simulées s'arrêtent après 100 coups (environ 4 tours à 2 joueurs) et sont jugées
    sur la position (points de victoire et ce qui en produit) : plus de simulations, moins
    de hasard. 14 victoires, 1 nul et 1 défaite sur 16 parties contre `expert` (temps de
    réflexion réduits dans le même rapport : 1 s contre 0,4 s), +7 points en moyenne.
  - Les parties simulées de `expert` sont arrêtées après 3 000 coups : celles de l'IA
    d'origine pouvaient tourner sans fin dans de rares positions (l'IA ne répondait plus).
  - `easy` (coups au hasard) existe encore dans le moteur mais n'est plus proposé.
- `web-client/vite.offline.config.ts` : build statique (avec service worker pour le mode avion).
- `mobile/` et `android/` : l'appli Android (Capacitor) qui embarque `web-client/dist-offline`.
  Capacitor a son propre `package.json` pour que celui de `web-client` reste identique au
  projet d'origine.
- `.github/workflows/offline-pages.yml` : publication automatique sur GitHub Pages, avec
  l'APK à `clash-of-cultures.apk`.

Fonctionnement détaillé de chaque IA : [IA.md](IA.md).

## Développement

```sh
cd web-client
npm ci
npm run build:bridge      # compile le moteur Rust en WebAssembly
npm run dev:offline       # http://127.0.0.1:8650
npm run test:offline-ai   # parties complètes IA contre IA via le moteur WebAssembly
npm run build:offline     # build statique dans dist-offline/
```

APK (nécessite le SDK Android) : `cd mobile && npm ci && npx cap sync android && cd ../android && ./gradlew assembleRelease`

Tests Rust de l'IA : `cargo test -p server --release --test ai_offline_tests`
(les matchs entre niveaux sont marqués `#[ignore]` : `-- --ignored`)
(`AI_GAMES=40` pour plus de parties).
Match « Très difficile » contre « Difficile » en temps réduits :
`EXPERT_MS=400 MASTER_SEARCH=1000,40,3,100,0 AI_GAMES=4 cargo test -p server --release --test ai_offline_tests master_ai -- --ignored --nocapture`
(`AI_SEED=4` pour d'autres parties).
