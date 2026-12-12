// Offline host: replaces the BGS server with the Rust engine running in the browser.
// The viewer iframe speaks the same postMessage protocol as on BGS (see local-host.ts);
// games are saved in localStorage and the AI opponents run in a Web Worker.
import initWasm, {
  init,
  tryMove,
  stripSecret,
  currentPlayer,
  canMoveOutOfTurn,
  setPlayerMetaData,
  playerSettings,
  setPlayerSettings,
  ended,
} from '../.bridge/server.js';
import wasmUrl from '../.bridge/server_bg.wasm?url&no-inline';
import { AiClient } from './ai-client';
import { loadSave, writeSave, type OfflineSave, type Difficulty } from './save';

const HUMAN = 0;
const AI_NAMES = ['Hannibal', 'Cléopâtre', 'Gengis'];
/** Pause between AI moves, so the player can follow them on the board. */
const AI_MOVE_DELAY_MS = 350;

const frame = document.querySelector('iframe')!;
const status = document.querySelector<HTMLElement>('#status')!;
const errorBox = document.querySelector<HTMLElement>('#error')!;
const setup = document.querySelector<HTMLDialogElement>('#setup')!;

let save: OfflineSave | null = null;
let viewerReady = false;
let engineReady = false;
let aiRunning = false;
let ai: AiClient | null = null;

const send = (event: string, payload?: unknown) =>
  frame.contentWindow?.postMessage({ source: 'clash-host', event, payload }, location.origin);

const preferences: Record<string, unknown> = {
  locale: new URLSearchParams(location.search).get('locale') ?? 'fr',
  sound: true,
  colorBlind: false,
  mapView: '3d',
  homeAtBottom: true,
  unitBadges: false,
  availableOnly: false,
  replayAutoplay: true,
};
const PREFERENCE_KEYS = ['sound', 'colorBlind', 'homeAtBottom', 'unitBadges', 'availableOnly', 'replayAutoplay'];
try {
  const saved = JSON.parse(localStorage.getItem('clash-offline-preferences') ?? '{}');
  for (const key of PREFERENCE_KEYS) if (typeof saved[key] === 'boolean') preferences[key] = saved[key];
  if (saved.mapView === '3d' || saved.mapView === 'strategy') preferences.mapView = saved.mapView;
} catch {}

function savePreference(name: string, value: unknown) {
  const valid =
    (PREFERENCE_KEYS.includes(name) && typeof value === 'boolean') ||
    (name === 'mapView' && (value === '3d' || value === 'strategy'));
  if (!valid) return;
  preferences[name] = value;
  try {
    localStorage.setItem('clash-offline-preferences', JSON.stringify(preferences));
  } catch {}
  send('preferences', preferences);
}

function showError(message: string) {
  errorBox.textContent = message;
}

function setStatus(text: string, thinking = false) {
  status.textContent = text;
  status.classList.toggle('thinking', thinking);
}

function activeSeats(state: string): number[] {
  const current = currentPlayer(state) as number | number[] | undefined;
  if (current === undefined || current === null) return [];
  return Array.isArray(current) ? current : [current];
}

function isFinished(state: string): boolean {
  try {
    return Boolean(ended(state));
  } catch {
    return false;
  }
}

function describeTurn() {
  if (!save) return;
  if (isFinished(save.state)) {
    setStatus('Partie terminée');
    return;
  }
  const seats = activeSeats(save.state);
  if (seats.includes(HUMAN)) setStatus('À toi de jouer');
  else setStatus(`${AI_NAMES[(seats[0] ?? 1) - 1] ?? 'IA'} réfléchit…`, true);
}

function pushState() {
  if (!save || !viewerReady) return;
  send('player', { index: HUMAN });
  send('state', stripSecret(save.state, HUMAN));
  send('settings', playerSettings(save.state, HUMAN));
  describeTurn();
}

function persist() {
  if (!save) return;
  save.revision++;
  try {
    writeSave(save);
  } catch (error) {
    showError(`Impossible d'enregistrer la partie : ${String(error)}`);
  }
}

async function newGame(players: number, difficulty: Difficulty, civilization: string, withoutCivilizations: boolean) {
  const seed = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => (b % 10).toString())
    .join('')
    .padEnd(32, '0');
  let state = await init(players, [], { civilization, without_civilizations: withoutCivilizations }, seed, {});
  state = setPlayerMetaData(state, HUMAN, { name: 'Toi' });
  for (let i = 1; i < players; i++) state = setPlayerMetaData(state, i, { name: AI_NAMES[i - 1] });
  save = { version: 1, state, revision: 0, players, difficulty, createdAt: new Date().toISOString() };
  persist();
  ai?.reset();
  showError('');
  // Reload the viewer so no state from the previous game lingers (journal, animations).
  viewerReady = false;
  frame.src = frame.src;
}

async function runAi() {
  if (aiRunning || !save || !ai) return;
  aiRunning = true;
  try {
    for (;;) {
      if (!save || isFinished(save.state)) break;
      const seat = activeSeats(save.state).find((s) => s !== HUMAN);
      if (seat === undefined) break;
      describeTurn();
      const started = performance.now();
      const move = await ai.nextMove(save.state, seat, save.difficulty);
      if (!move) break;
      const wait = AI_MOVE_DELAY_MS - (performance.now() - started);
      if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
      if (!save) break;
      save.state = tryMove(save.state, move, seat);
      persist();
      pushState();
    }
  } catch (error) {
    console.error(error);
    showError(`L'IA a rencontré une erreur : ${String(error)}`);
  } finally {
    aiRunning = false;
    describeTurn();
  }
}

function applyHumanMove(payload: unknown) {
  if (!save) throw Error('Aucune partie en cours.');
  const move = typeof payload === 'string' ? payload : JSON.stringify(payload);
  const active = activeSeats(save.state).includes(HUMAN);
  if (!active && !canMoveOutOfTurn(save.state, move, HUMAN)) throw Error("Ce n'est pas ton tour.");
  save.state = tryMove(save.state, move, HUMAN);
  persist();
}

addEventListener('message', async (event) => {
  if (
    event.source !== frame.contentWindow ||
    event.origin !== location.origin ||
    event.data?.source !== 'clash-viewer'
  )
    return;
  const { event: kind, payload } = event.data;
  if (kind === 'mounted') {
    viewerReady = true;
    send('preferences', preferences);
    send('theme', { dark: matchMedia('(prefers-color-scheme: dark)').matches });
    send('chat:state', { canSend: false, reason: 'not-a-player', mentions: [] });
    send('chat:messages', []);
    if (engineReady) {
      pushState();
      void runAi();
    }
  }
  if (!engineReady) return;
  if (kind === 'fetchState') pushState();
  if (kind === 'update:preference') savePreference(payload.name, payload.value);
  if (kind === 'update:setting' && save) {
    try {
      save.state = setPlayerSettings(save.state, HUMAN, { [payload.name]: payload.value });
      persist();
      send('settings', playerSettings(save.state, HUMAN));
    } catch (error) {
      send('error', String(error));
    }
  }
  if (kind === 'move') {
    try {
      showError('');
      applyHumanMove(payload);
      send('move:result', { move: payload, ok: true });
    } catch (error) {
      showError(String(error));
      send('move:result', { move: payload, ok: false, error: String(error) });
    }
    pushState();
    void runAi();
  }
  if (kind === 'chat:send')
    send('chat:result', { requestId: payload.requestId, ok: false, error: 'Pas de chat hors ligne.' });
});

document.querySelector('#new-game')!.addEventListener('click', () => setup.showModal());
const rules = document.querySelector<HTMLSelectElement>('#rules')!;
rules.addEventListener('change', () => {
  document.querySelector<HTMLElement>('#rules-hint')!.hidden = rules.value !== 'without';
});
setup.addEventListener('close', async () => {
  if (setup.returnValue !== 'start' || !engineReady) return;
  const players = Number(document.querySelector<HTMLSelectElement>('#players')!.value);
  const difficulty = document.querySelector<HTMLSelectElement>('#difficulty')!.value as Difficulty;
  const civilization = document.querySelector<HTMLSelectElement>('#civilization')!.value;
  const without = document.querySelector<HTMLSelectElement>('#rules')!.value === 'without';
  setStatus('Préparation de la partie…', true);
  try {
    await newGame(players, difficulty, civilization, without);
  } catch (error) {
    showError(String(error));
  }
});

async function start() {
  const response = await fetch(wasmUrl);
  if (!response.ok) throw Error(`Moteur introuvable (HTTP ${response.status}).`);
  await initWasm({ module_or_path: response });
  ai = new AiClient(new URL(wasmUrl, location.href).href);
  save = loadSave();
  engineReady = true;
  if (!save) {
    setStatus('Bienvenue !');
    setup.showModal();
    return;
  }
  pushState();
  void runAi();
}

start().catch((error) => {
  console.error(error);
  showError(`Le moteur n'a pas pu démarrer : ${String(error)}`);
});

// The Android app already ships every file inside the APK: no service worker there.
const insideAndroidApp = 'Capacitor' in window;
if ('serviceWorker' in navigator && import.meta.env.PROD && !insideAndroidApp) {
  navigator.serviceWorker.register('./sw.js').catch((error) => console.warn('Service worker', error));
}
