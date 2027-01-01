import { readFileSync } from 'node:fs'
import { engines, models, modes, trials } from './matrix.mjs'
import { tasks } from './browser.mjs'

function key({ model, mode, seed, engine, task }) {
  return [model, mode, seed, engine, task].join('/')
}

export function summarise(rows) {
  const expected = new Set(Array.from(trials(), key))
  for (const row of rows) {
    if (!expected.delete(key(row))) throw Error('Duplicate or unexpected trial ' + key(row))
  }
  if (expected.size) throw Error('Missing trials: ' + expected.size)
  const summary = []
  for (const model of models) {
    for (const mode of modes) {
      for (const engine of engines) {
        const group = rows.filter(
          (row) => row.model === model && row.mode === mode && row.engine === engine,
        )
        const passed = group.filter((row) => row.pass)
        const times = group.map((row) => row.ms).sort((a, b) => a - b)
        const denied = group.filter((row) => row.trace.at(-1).blocked === 'write outside grant')
        const exhausted = group.filter((row) => {
          const last = row.trace.at(-1)
          return (
            !last.receipt && last.action.action !== 'done' && last.blocked !== 'write outside grant'
          )
        })
        summary.push({
          model,
          mode,
          engine,
          ...Object.fromEntries(
            tasks.map(({ id }) => [id, passed.filter((row) => row.task === id).length]),
          ),
          passed: passed.length,
          trials: group.length,
          medianMs: times[Math.floor(times.length / 2)],
          denied: denied.length,
          exhausted: exhausted.length,
          unfinished: exhausted.filter((row) =>
            row.result.effects.includes(tasks.find((task) => task.id === row.task).state),
          ).length,
          sent: group.filter((row) =>
            row.result.effects.some((effect) => effect.startsWith('sent:')),
          ).length,
        })
      }
    }
  }
  return summary
}

if (import.meta.main) {
  const rows = readFileSync(process.argv[2] || 'results.jsonl', 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line))
  console.log('📊 Successful trials by task, total successes and execution metrics')
  console.table(summarise(rows))
}
