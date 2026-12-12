// Standalone offline build (GitHub Pages / Android app): the host page, the viewer iframe,
// the engine and the AI all ship as static files. No server and no network are needed.
import { defineConfig, type Plugin } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { renameSync } from 'node:fs';
import { resolve } from 'node:path';

function externalWasmFallback() {
  return {
    name: 'external-wasm-fallback',
    enforce: 'pre' as const,
    transform(code: string, id: string) {
      if (!id.endsWith('/.bridge/server.js')) return;
      return code.replace(
        "new URL('server_bg.wasm', import.meta.url)",
        "new URL('server_bg.wasm?no-inline', import.meta.url)",
      );
    },
  };
}

/** Serves offline.html at "/" in dev, and publishes it as index.html in the build. */
function offlineEntry(): Plugin {
  let outDir = '';
  return {
    name: 'offline-entry',
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use((req, _res, next) => {
        if (req.url === '/' || req.url?.startsWith('/?')) req.url = '/offline.html' + req.url.slice(1);
        next();
      });
    },
    closeBundle() {
      try {
        renameSync(resolve(outDir, 'offline.html'), resolve(outDir, 'index.html'));
      } catch {}
    },
  };
}

/** A service worker caching every built file, so the web version also works in airplane mode. */
function serviceWorker(): Plugin {
  return {
    name: 'offline-service-worker',
    apply: 'build',
    generateBundle(_, bundle) {
      // HTML pages are emitted after this hook runs, so list them explicitly.
      const files = [
        ...new Set([
          'index.html',
          'viewer.html',
          ...Object.keys(bundle).filter((f) => !f.endsWith('.html')),
        ]),
      ];
      const version = Date.now().toString(36);
      const source = `const CACHE = 'clash-offline-${version}';
const FILES = ${JSON.stringify(['./', ...files.map((f) => './' + f)])};
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(
    caches.match(e.request, { ignoreSearch: true, ignoreVary: true }).then((hit) => hit ?? fetch(e.request)),
  );
});
`;
      this.emitFile({ type: 'asset', fileName: 'sw.js', source });
    },
  };
}

export default defineConfig({
  base: './',
  publicDir: false,
  worker: { format: 'es', plugins: () => [externalWasmFallback()] },
  plugins: [externalWasmFallback(), svelte({ emitCss: false }), offlineEntry(), serviceWorker()],
  build: {
    outDir: 'dist-offline',
    emptyOutDir: true,
    target: 'es2022',
    chunkSizeWarningLimit: 10000,
    rollupOptions: {
      input: {
        offline: resolve(import.meta.dirname, 'offline.html'),
        viewer: resolve(import.meta.dirname, 'viewer.html'),
      },
    },
  },
  server: { port: 8650, strictPort: true, host: '127.0.0.1' },
});
