// Runs the AI in its own WebAssembly instance, so thinking never freezes the board.
import init, { EasyAi } from '../../.bridge/server.js';

let ready: Promise<unknown> | undefined;
const players = new Map<number, EasyAi>();

self.onmessage = async (event: MessageEvent) => {
  const { id, type, wasm, state, seat } = event.data;
  try {
    if (type === 'reset') {
      for (const ai of players.values()) ai.free();
      players.clear();
      return;
    }
    ready ??= init({ module_or_path: await fetch(wasm) });
    await ready;
    let ai = players.get(seat);
    if (!ai) {
      ai = new EasyAi(seat, Math.floor(Math.random() * Number.MAX_SAFE_INTEGER));
      players.set(seat, ai);
    }
    const move = ai.nextMove(state) ?? null;
    self.postMessage({ id, move });
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
