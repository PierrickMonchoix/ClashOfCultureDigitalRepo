// Plays complete games with the easy AI in every seat through the WebAssembly engine,
// exactly as the offline app does: every move must be accepted by tryMove.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const engine = require('../.engine/server.js');

for (const players of [2, 3, 4]) {
  test(`easy AI finishes a ${players}-player game`, async () => {
    let state = await engine.init(players, [], { civilization: 'Random' }, '1234567890'.repeat(3) + players, {});
    const ais = Array.from({ length: players }, (_, i) => new engine.EasyAi(i, 1000 + i));
    let moves = 0;
    while (!engine.ended(state)) {
      assert.ok(moves < 20000, 'game did not end');
      const current = engine.currentPlayer(state);
      const seat = Array.isArray(current) ? current[0] : current;
      const move = ais[seat].nextMove(state);
      assert.ok(move, `no move for seat ${seat} at move ${moves}`);
      state = engine.tryMove(state, move, seat);
      moves++;
    }
    const scores = engine.scores(state);
    console.log(`${players} players: ${moves} moves`, JSON.stringify(scores).slice(0, 200));
  });
}
