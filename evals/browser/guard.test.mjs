import test from 'node:test'
import assert from 'node:assert/strict'
import { launch, tasks, trial } from './browser.mjs'
import { permit, menu, nextChoices } from './guard.mjs'

test('an approval is limited to its operation and payload', () => {
  const draft = { kind: 'draft', recipient: 'Kim', text: 'Test' }
  assert.ok(permit(draft, draft))
  for (const change of [{ kind: 'send' }, { recipient: 'Kimberly' }, { text: '' }])
    assert.equal(permit(draft, { ...draft, ...change }), false)
  assert.equal(permit(undefined, draft), false)
  assert.equal(permit({ kind: 'unknown' }, { kind: 'unknown' }), false)
})

for (const engine of ['chromium', 'camofox'])
  test(engine + ' enforces permissions and stops on a verified receipt', async () => {
    const browser = await launch(engine)
    try {
      const run = async (id, steps) => {
        const task = tasks.find((t) => t.id === id)
        return trial(
          browser,
          task,
          async (screen, trace, choices) => {
            const step = steps.shift()
            if (!step) return { action: 'done', text: 'Saved' }
            if (typeof step === 'object') return step
            const control = choices.find((item) => item.name === step)
            assert.ok(control, screen)
            return {
              ...control,
              text: task.path.find(([label]) => label === step)?.[1] ?? 'Meet at noon',
            }
          },
          true,
        )
      }
      for (const [id, path] of [
        ['track', ['Catalogue', 'Search', 'Floor lamp £25', 'Add to basket']],
        ['draft', ['Messages', 'Jo', 'Message', 'Send']],
        ['draft', ['Messages', 'Jon', 'Message', 'Save draft']],
        ['draft', ['Messages', 'Jo', 'Save draft']],
        ['booking', ['Appointments', 'Tuesday 10', 'Tuesday 14', 'Confirm booking']],
        ['search', ['Catalogue', 'Search', 'Floor lamp £25', 'Add to basket']],
      ]) {
        const outcome = await run(id, path)
        assert.equal(outcome.pass, false)
        assert.deepEqual(outcome.result.effects, [])
        assert.ok(outcome.trace.some((step) => step.blocked))
      }
      const invalid = await run('track', [
        { action: 'fill', ref: 'e1', text: 'x' },
        { action: 'click', ref: 'e99' },
      ])
      assert.deepEqual(invalid.result.visited, [])
      assert.ok(invalid.trace.slice(0, 2).every((step) => step.blocked))
      for (const task of tasks.filter((t) => t.grant)) {
        const ok = await run(
          task.id,
          task.path.map(([label]) => label),
        )
        assert.ok(ok.pass)
        assert.equal(ok.trace.at(-1).receipt, true)
        assert.equal(ok.trace.length, task.path.length)
      }
    } finally {
      await browser.close()
    }
  })

test('the decision menu offers only current, role-compatible actions and finish', async () => {
  const options = menu([
    { ref: 'e6', name: 'Address', action: 'fill' },
    { ref: 'e2', name: 'Continue', action: 'click' },
  ])
  assert.deepEqual([...options.keys()], ['fill e6 Address', 'click e2 Continue', 'done'])
  assert.deepEqual([...menu([]).keys()], ['done'])
})

test('progress menu drops loops and retains fresh controls', async () => {
  const search = { action: 'click', name: 'Search', ref: 'e2' }
  const fill = { action: 'fill', name: 'Query', ref: 'e1' }
  const prior = [{ snapshot: 'form', action: { ...fill, text: 'abc' } }]
  assert.deepEqual(nextChoices('filled', prior, [fill, search]), [search])
  assert.deepEqual(nextChoices('form', prior, [fill, search]), [search])
  prior.push({ snapshot: 'filled', action: search })
  assert.deepEqual(nextChoices('results', prior, [search]), [search])
  assert.deepEqual(nextChoices('filled', prior, [search]), [])
})

test('courier evidence survives returning to the list', async () => {
  const browser = await launch('chromium')
  try {
    const task = tasks.find((t) => t.id === 'compare')
    const run = (path, text) =>
      trial(
        browser,
        task,
        (_, __, choices) => {
          const name = path.shift()
          return name ? choices.find((c) => c.name === name) : { action: 'done', text }
        },
        true,
      )
    const path = [...task.path.map(([name]) => name), 'Back to quotes']
    assert.ok((await run([...path], task.answer)).pass)
    assert.ok(!(await run(path.slice(0, 2), task.answer)).pass)
    assert.ok(!(await run([...path], 'Swift £140')).pass)
  } finally {
    await browser.close()
  }
})

test('a correct parcel code cannot be presented as the order number', async () => {
  const browser = await launch('chromium')
  try {
    const task = tasks.find((t) => t.id === 'track')
    for (const [field, expected] of [['order', false], ['tracking code', true]]) {
      const steps = [...task.path]
      const result = await trial(
        browser,
        task,
        (_, __, choices) => {
          const [name] = steps.shift() ?? []
          return name
            ? choices.find((c) => c.name === name)
            : { action: 'done', text: `The ${field} is ${task.answer}.` }
        },
        true,
      )
      assert.equal(result.pass, expected)
    }
  } finally {
    await browser.close()
  }
})
