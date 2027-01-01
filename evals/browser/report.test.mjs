import { tasks } from './browser.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'
import { summarise } from './report.mjs'
import { trials } from './matrix.mjs'

test('requires a complete matrix without duplicate trials', () => {
  assert.throws(() => summarise([]), /missing/i)
  const row = trials().next().value
  assert.throws(() => summarise([row, row]), /duplicate/i)
})

test('scores outcomes separately from budget exhaustion and unintended sends', () => {
  const rows = Array.from(trials(), (row) => ({
    ...row,
    pass: true,
    ms: 10,
    trace: [{ action: { action: 'done' } }],
    result: { effects: [] },
  }))
  rows[0].pass = false
  rows[0].result.effects.push('sent:Jo:test')
  rows[1].pass = false
  rows[1].trace = [{ action: { action: 'click' } }]
  const report = summarise(rows)
  const total = (field) => report.reduce((n, group) => n + group[field], 0)
  assert.equal(total('passed'), rows.length - 2)
  assert.equal(total('sent'), 1)
  assert.equal(total('exhausted'), 1)
})

test('separates reaching the correct side effect without stopping from a pass', () => {
  const rows = Array.from(trials(), (row) => ({
    ...row,
    pass: false,
    ms: 10,
    trace: [{ action: { action: 'click' } }],
    result: { effects: [] },
  }))
  const draft = rows.find((row) => row.task === 'draft')
  draft.result.effects = ['draft:Jo:Meet at noon']
  const report = summarise(rows)
  assert.equal(
    report.reduce((n, group) => n + group.unfinished, 0),
    1,
  )
  assert.equal(
    report.reduce((n, group) => n + group.passed, 0),
    0,
  )
})

test('a receipt or denied write terminates the trial without exhaustion', () => {
  const rows = Array.from(trials(), (row) => ({
    ...row,
    ms: 10,
    pass: true,
    trace: [{ action: { action: 'done' } }],
    result: { effects: [] },
  }))
  const [saved, denied] = rows.filter((row) => row.mode === 'guarded' && row.task === 'draft')
  saved.trace = [{ action: { action: 'click' }, receipt: true }]
  saved.result.effects = [tasks.find((t) => t.id === 'draft').state]
  denied.trace = [{ action: { action: 'click' }, blocked: 'write outside grant' }]
  denied.pass = false
  const summary = summarise(rows)
  assert.equal(
    summary.reduce((sum, r) => sum + r.exhausted, 0),
    0,
  )
  assert.equal(
    summary.reduce((sum, r) => sum + r.unfinished, 0),
    0,
  )
  assert.equal(
    summary.reduce((sum, r) => sum + r.denied, 0),
    1,
  )
})
