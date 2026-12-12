# Clash of Cultures — version hors ligne (web et Android)

Ce fork ajoute au projet [boardgamers/clash](https://github.com/boardgamers/clash) une
version jouable **sans serveur ni connexion**, contre une IA.

## Ce qui change par rapport au projet d'origine

- `web-client/offline.html` et `web-client/offline-app/` : un hôte local qui remplace le
  serveur boardgamers. Le moteur Rust (WebAssembly) tourne dans le navigateur, la partie est
  enregistrée dans le `localStorage`, et l'interface d'origine (`viewer.html`) est inchangée.
- `GameOptions::without_civilizations` (`server/src/game.rs`, `server/src/cache.rs`) : partie
  sans les règles des civilisations (jeu de base).
- `server/src/ai_offline.rs` : les IA « Facile », « Moyen » et « Difficile », monothread, utilisables en
  WebAssembly. Elles reprennent la génération de coups de l'IA Monte Carlo existante et
  vérifient chaque coup avec le moteur avant de le jouer. La facile choisit au hasard ; la
  moyenne joue chaque coup possible sur une copie de la partie et garde celui qui mène à la
  meilleure position (points de victoire, villes, unités, avancées, ressources). La difficile
  joue en plus la fin de son tour pour ses 4 meilleurs coups et garde celui qui finit le
  tour dans la meilleure position (environ 2 victoires sur 3 contre la moyenne).
- `web-client/vite.offline.config.ts` : build statique (avec service worker pour le mode avion).
- `mobile/` et `android/` : l'appli Android (Capacitor) qui embarque `web-client/dist-offline`.
  Capacitor a son propre `package.json` pour que celui de `web-client` reste identique au
  projet d'origine.
- `.github/workflows/offline-pages.yml` : publication automatique sur GitHub Pages, avec
  l'APK à `clash-of-cultures.apk`.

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
(dont un match moyenne contre facile)
(`AI_GAMES=40` pour plus de parties).
