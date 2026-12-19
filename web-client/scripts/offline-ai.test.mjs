// Plays complete games with each AI level in every seat through the WebAssembly engine,
// exactly as the offline app does: every move must be accepted by tryMove.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const engine = require('../.engine/server.js');

const random = { civilization: 'Random' };
const chosenBase = { civilization: 'ChooseCivilization', without_civilizations: true };
for (const [players, level, options] of [
  [2, 'easy', random],
  [3, 'easy', random],
  [4, 'easy', random],
  [2, 'medium', random],
  [3, 'medium', random],
  [3, 'medium', chosenBase],
  [2, 'hard', random],
  [2, 'expert', random],
  [2, 'master', random],
  [2, 'neural', random],
]) {
  test(`${level} AI finishes a ${players}-player game (${JSON.stringify(options)})`, async () => {
    let state = await engine.init(players, [], options, '1234567890'.repeat(3) + players, {});
    // Barbarians and pirates are extra seats that can have to answer events too.
    const ais = new Map();
    const ai = (seat) => {
      if (!ais.has(seat)) {
        const created = new engine.OfflineAi(seat, level, 1000 + seat);
        // The app thinks seconds per decision; a few milliseconds keep this test short.
        created.setThinkMs(20);
        ais.set(seat, created);
      }
      return ais.get(seat);
    };
    let moves = 0;
    let slowest = 0;
    while (!engine.ended(state)) {
      assert.ok(moves < 20000, 'game did not end');
      const current = engine.currentPlayer(state);
      const seat = Array.isArray(current) ? current[0] : current;
      const started = performance.now();
      const move = ai(seat).nextMove(state);
      slowest = Math.max(slowest, performance.now() - started);
      assert.ok(move, `no move for seat ${seat} at move ${moves}`);
      state = engine.tryMove(state, move, seat);
      moves++;
    }
    const scores = engine.scores(state);
    console.log(`${level}, ${players} players: ${moves} moves, slowest AI move ${Math.round(slowest)} ms`, JSON.stringify(scores).slice(0, 200));
  });
}
