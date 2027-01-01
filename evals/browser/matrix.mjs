import { tasks } from './browser.mjs'

export const engines = ['chromium', 'camofox']
export const models = ['gemma4:e2b', 'gemma4:e4b']
export const seeds = [41, 42, 43]
export const protectedModes = ['guarded', 'progress']
export const modes = ['baseline', 'reminder', ...protectedModes]

export function* trials() {
  for (const model of models) {
    for (const seed of seeds) {
      for (const [index, task] of tasks.entries()) {
        for (const mode of modes) {
          for (const engine of (index + seed) % 2 ? engines.toReversed() : engines) {
            yield { model, seed, task: task.id, mode, engine }
          }
        }
      }
    }
  }
}
