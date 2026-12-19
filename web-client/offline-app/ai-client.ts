import type { Difficulty } from './save';
import AiWorker from './ai.worker?worker';

/**
 * Engine AI behind each difficulty. The engine's random "easy" AI is no longer offered:
 * Facile is the one-move evaluation, Moyen looks to the end of its turn, Difficile is the
 * Monte Carlo AI (thinks a few seconds per decision), Très difficile is the same search with
 * short simulations judged by a neural network trained on AI games (about 5 seconds per
 * decision; as strong as the former 'master' AI, which needed 20 seconds).
 */
const ENGINE_LEVEL: Record<Difficulty, string> = {
  easy: 'medium',
  medium: 'hard',
  hard: 'expert',
  veryhard: 'neural',
};

/** Talks to the AI worker, restarting it if it crashes. */
export class AiClient {
  private worker: Worker | null = null;
  private nextId = 0;
  private pending = new Map<number, { resolve: (m: string | null) => void; reject: (e: Error) => void }>();

  constructor(private wasmUrl: string) {}

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new AiWorker();
    worker.onmessage = (event) => {
      const { id, move, error } = event.data;
      const request = this.pending.get(id);
      if (!request) return;
      this.pending.delete(id);
      if (error) request.reject(new Error(error));
      else request.resolve(move);
    };
    worker.onerror = (event) => {
      event.preventDefault();
      this.crash(new Error(event.message || 'AI worker crashed'));
    };
    this.worker = worker;
    return worker;
  }

  private crash(error: Error) {
    this.worker?.terminate();
    this.worker = null;
    for (const request of this.pending.values()) request.reject(error);
    this.pending.clear();
  }

  reset() {
    this.worker?.postMessage({ type: 'reset' });
  }

  private ask(state: string, seat: number, level: string): Promise<string | null> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ensureWorker().postMessage({ id, type: 'move', wasm: this.wasmUrl, state, seat, level });
    });
  }

  async nextMove(state: string, seat: number, difficulty: Difficulty): Promise<string | null> {
    // A Rust panic traps the worker's WebAssembly instance, which cannot be reused: start a
    // fresh worker (with a new random seed, so other candidate moves come first) and retry.
    // The last attempt falls back to a simpler AI, so the game never gets stuck.
    const level = ENGINE_LEVEL[difficulty] ?? 'medium';
    for (let attempt = 1; ; attempt++) {
      try {
        return await this.ask(state, seat, attempt < 3 ? level : 'medium');
      } catch (error) {
        console.warn(`AI error (attempt ${attempt})`, error);
        this.crash(error as Error);
        if (attempt >= 3) throw error;
      }
    }
  }
}
