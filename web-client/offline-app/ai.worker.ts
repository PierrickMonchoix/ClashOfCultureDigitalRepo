// Runs the AI in its own WebAssembly instance, so thinking never freezes the board.
import init, { OfflineAi } from '../.bridge/server.js';

let ready: Promise<unknown> | undefined;
const players = new Map<string, OfflineAi>();

self.onmessage = async (event: MessageEvent) => {
  const { id, type, wasm, state, seat, level } = event.data;
  try {
    if (type === 'reset') {
      for (const ai of players.values()) ai.free();
      players.clear();
      return;
    }
    ready ??= init({ module_or_path: await fetch(wasm) });
    await ready;
    const key = `${seat}:${level}`;
    let ai = players.get(key);
    if (!ai) {
      ai = new OfflineAi(seat, level, Math.floor(Math.random() * Number.MAX_SAFE_INTEGER));
      players.set(key, ai);
    }
    const move = ai.nextMove(state) ?? null;
    self.postMessage({ id, move });
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
