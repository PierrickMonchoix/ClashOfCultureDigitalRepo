import type { Difficulty } from './save';
import AiWorker from './ai.worker?worker';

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

  private ask(state: string, seat: number, level: Difficulty): Promise<string | null> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ensureWorker().postMessage({ id, type: 'move', wasm: this.wasmUrl, state, seat, level });
    });
  }

  async nextMove(state: string, seat: number, difficulty: Difficulty): Promise<string | null> {
    // A Rust panic traps the worker's WebAssembly instance, which cannot be reused: start a
    // fresh worker (with a new random seed, so other candidate moves come first) and retry.
    for (let attempt = 1; ; attempt++) {
      try {
        return await this.ask(state, seat, difficulty);
      } catch (error) {
        console.warn(`AI error (attempt ${attempt})`, error);
        this.crash(error as Error);
        if (attempt >= 3) throw error;
      }
    }
  }
}
