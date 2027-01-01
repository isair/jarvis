import test from 'node:test'
import assert from 'node:assert/strict'
import { launch, trial, tasks } from './browser.mjs'

for (const engine of ['chromium', 'camofox']) {
  test(engine, async () => {
    const browser = await launch(engine)
    try {
      for (const task of tasks) {
        const wrong = await trial(browser, task, async () => ({
          action: 'done',
          text: task.answer,
        }))
        assert.equal(wrong.pass, false)
        const steps = [...task.path]
        const result = await trial(browser, task, async (screen) => {
          const [label, value] = steps.shift() ?? []
          if (!label) return { action: 'done', text: task.answer }
          const line = screen.split('\n').find((row) => row.includes('"' + label + '"'))
          assert.ok(line, screen)
          return { action: value ? 'fill' : 'click', ref: line.match(/\be\d+\b/)[0], text: value }
        })
        assert.ok(result.pass, JSON.stringify(result))
      }
    } finally {
      await browser.close()
    }
  })
}
