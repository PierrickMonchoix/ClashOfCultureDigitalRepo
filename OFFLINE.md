# Clash of Cultures — version hors ligne (web et Android)

Ce fork ajoute au projet [boardgamers/clash](https://github.com/boardgamers/clash) une
version jouable **sans serveur ni connexion**, contre une IA.

## Ce qui change par rapport au projet d'origine

- `web-client/offline.html` et `web-client/offline-app/` : un hôte local qui remplace le
  serveur boardgamers. Le moteur Rust (WebAssembly) tourne dans le navigateur, la partie est
  enregistrée dans le `localStorage`, et l'interface d'origine (`viewer.html`) est inchangée.
- `server/src/ai_easy.rs` : l'IA « Facile », monothread, utilisable en WebAssembly. Elle
  reprend la politique de jeu de l'IA Monte Carlo existante et vérifie chaque coup avec le
  moteur avant de le jouer.
- `web-client/vite.offline.config.ts` : build statique (avec service worker pour le mode avion).
- `.github/workflows/offline-pages.yml` : publication automatique sur GitHub Pages.

## Développement

```sh
cd web-client
npm ci
npm run build:bridge      # compile le moteur Rust en WebAssembly
npm run dev:offline       # http://127.0.0.1:8650
npm run test:offline-ai   # parties complètes IA contre IA via le moteur WebAssembly
npm run build:offline     # build statique dans dist-offline/
```

Tests Rust de l'IA : `cargo test -p server --release --test ai_easy_tests`
(`AI_GAMES=40` pour plus de parties).
