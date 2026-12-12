// Plays complete games with the easy AI in every seat through the WebAssembly engine,
// exactly as the offline app does: every move must be accepted by tryMove.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const engine = require('../.engine/server.js');

for (const [players, level] of [[2, 'easy'], [3, 'easy'], [4, 'easy'], [2, 'medium'], [3, 'medium']]) {
  test(`${level} AI finishes a ${players}-player game`, async () => {
    let state = await engine.init(players, [], { civilization: 'Random' }, '1234567890'.repeat(3) + players, {});
    // Barbarians and pirates are extra seats that can have to answer events too.
    const ais = new Map();
    const ai = (seat) => {
      if (!ais.has(seat)) ais.set(seat, new engine.OfflineAi(seat, level, 1000 + seat));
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
