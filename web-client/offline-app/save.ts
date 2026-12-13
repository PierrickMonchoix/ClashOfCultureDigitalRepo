export type Difficulty = 'easy' | 'medium' | 'hard' | 'veryhard';

export interface OfflineSave {
  version: 1;
  /** Full engine state (with secrets): only the AI and the engine read it, never the viewer. */
  state: string;
  revision: number;
  players: number;
  difficulty: Difficulty;
  createdAt: string;
}

const KEY = 'clash-offline-game';

export function loadSave(): OfflineSave | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const save = JSON.parse(raw);
    if (save?.version !== 1 || typeof save.state !== 'string') return null;
    return save;
  } catch {
    return null;
  }
}

export function writeSave(save: OfflineSave) {
  localStorage.setItem(KEY, JSON.stringify(save));
}
