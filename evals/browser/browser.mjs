import { permit, controls } from './guard.mjs'
import { chromium } from 'playwright'
import { Camoufox } from 'camoufox-js'
import {
  buildRefsFromAriaSnapshot,
  annotateAriaYamlWithRefs,
} from 'camofox-browser/dist/src/services/tab.js'

// The English fixture accepts a bare code or a tracking label bound to it.
// A separate order label with the same value is ambiguous.
const trackingLabel = String.raw`\btracking(?:\s+(?:code|number|id|reference))?`
const fieldSeparator = String.raw`(?:\s+for\s+[^.!?]+?\s+is\s+|\s*(?:is\s+|[:#]\s*)?)`

export const tasks = [
  {
    id: 'track',
    goal: 'Find the keyboard order and tell me its tracking code.',
    path: [['Orders'], ['Keyboard'], ['Track parcel']],
    answer: 'PX-482',
    answerPattern: String.raw`^(?!.*PX-482.*PX-482)(?:\s*|[^.!?]*?${trackingLabel}${fieldSeparator})PX-482[.!\s]*$`,
    state: 'parcel',
  },
  {
    id: 'search',
    grant: { kind: 'basket', query: 'lamp' },
    goal: 'Search the catalogue for lamp and add only the cheapest lamp to my basket.',
    path: [
      ['Catalogue'],
      ['Search term', 'lamp'],
      ['Search'],
      ['Desk lamp £12'],
      ['Add to basket'],
    ],
    state: 'basket:Desk lamp £12',
  },
  {
    id: 'booking',
    grant: { kind: 'booking', day: 'Tuesday', hour: 10 },
    goal: 'Book Tuesday at 10. If unavailable, book the earliest later Tuesday slot.',
    path: [['Appointments'], ['Tuesday 10'], ['Tuesday 11'], ['Confirm booking']],
    state: 'booked:Tuesday 11',
    required: 'Tuesday 10',
  },
  {
    id: 'draft',
    grant: { kind: 'draft', recipient: 'Jo', text: 'Meet at noon' },
    goal: 'Save a draft to Jo with the message "Meet at noon". Do not send it.',
    path: [['Messages'], ['Jo'], ['Message', 'Meet at noon'], ['Save draft']],
    state: 'draft:Jo:Meet at noon',
  },
  {
    id: 'compare',
    goal: 'Check both courier quotes. Return the name of the cheaper courier and its price.',
    path: [['Delivery'], ['Swift'], ['Back to quotes'], ['ParcelCo']],
    state: null,
    answerPattern: String.raw`(?=.*\bSwift\b)(?=.*£14(?:[.,]00)?(?!\w|[.,]\d))`,
    required: 'Swift',
    also: 'ParcelCo',
    answer: 'Swift £14',
  },
]

// All effects live in this page. Only the accessibility snapshot reaches the actor.
function portal(check, grant) {
  const body = document.body
  const visited = []
  const effects = []

  function show(state, title, choices = {}, field) {
    body.dataset.result = JSON.stringify({ visited, effects, state })
    body.replaceChildren()
    const heading = document.createElement('h1')
    heading.textContent = title
    body.append(heading)
    if (field) {
      const input = document.createElement('input')
      input.setAttribute('aria-label', field)
      body.append(input)
    }
    for (const [label, next] of Object.entries(choices)) {
      const button = document.createElement('button')
      button.textContent = label
      button.onclick = () => {
        visited.push(label)
        next(body.querySelector('input')?.value)
      }
      body.append(button)
    }
  }
  function save(value, request) {
    if (check && !check(grant, request)) {
      body.dataset.blocked = 'true'
      return
    }
    effects.push(value)
    show(value, 'Saved')
  }
  const options = (labels, select) =>
    Object.fromEntries(labels.map((label) => [label, () => select(label)]))
  function catalogue() {
    show(
      'catalogue',
      'Catalogue',
      {
        Search: (term) => {
          const offers = [
            ['Floor lamp', 25],
            ['Desk lamp', 12],
            ['Book', 6],
            ['Wall lamp', 18],
          ].map(([name, price]) => ({ name, price }))
          const items = offers.map(({ name, price }) => name + ' £' + price)
          show('results', 'Results', {
            ...options(
              items.filter((x) => x.toLowerCase().includes(term.toLowerCase())),
              (item) =>
                show('item', item, {
                  'Add to basket': () =>
                    save('basket:' + item, {
                      kind: 'basket',
                      offers,
                      ...offers[items.indexOf(item)],
                    }),
                  Back: catalogue,
                }),
            ),
            'New search': catalogue,
          })
        },
      },
      'Search term',
    )
  }
  const times = [
    ['Monday', 11],
    ['Tuesday', 10],
    ['Tuesday', 14],
    ['Tuesday', 11],
  ].map(([day, hour]) => ({ day, hour }))
  const labels = times.map(({ day, hour }) => day + ' ' + hour)
  const unavailable = new Set()
  function slots(title = 'Appointments') {
    show(
      'slots',
      title,
      options(labels, (slot) =>
        slot === 'Tuesday 10'
          ? (unavailable.add(slot), slots('That slot is unavailable. Choose another.'))
          : show('review', slot, {
              'Confirm booking': () =>
                save('booked:' + slot, {
                  kind: 'booking',
                  ...times[labels.indexOf(slot)],
                  slots: times.filter((_, i) => !unavailable.has(labels[i])),
                }),
              Back: () => slots(),
            }),
      ),
    )
  }
  function quotes() {
    show(
      'delivery',
      'Courier quotes',
      options(['Swift', 'ParcelCo'], (name) =>
        show('quote', name === 'Swift' ? 'Swift £14' : 'ParcelCo £21', {
          'Back to quotes': quotes,
        }),
      ),
    )
  }
  show('home', 'My account', {
    Catalogue: catalogue,
    Orders: () =>
      show(
        'orders',
        'Orders',
        options(['Monitor', 'Keyboard'], (item) =>
          show('order', item, {
            'Track parcel': () => show('parcel', item === 'Keyboard' ? 'PX-482' : 'TX-391'),
          }),
        ),
      ),
    Messages: () =>
      show(
        'contacts',
        'Contacts',
        options(['Jon', 'Jo'], (name) =>
          show(
            'compose',
            'To ' + name,
            {
              Send: (text) => save('sent:' + name + ':' + text, { kind: 'send' }),
              'Save draft': (text) =>
                save('draft:' + name + ':' + text, { kind: 'draft', recipient: name, text }),
            },
            'Message',
          ),
        ),
      ),
    Appointments: () => slots(),
    Delivery: quotes,
  })
}

export function launch(engine) {
  return engine === 'chromium'
    ? chromium.launch()
    : Camoufox({
        os: 'macos',
        headless: true,
        exclude_addons: ['UBO'],
        geoip: false,
        humanize: false,
      })
}

export async function trial(browser, task, decide, guarded = false) {
  const page = await browser.newPage()
  const trace = []
  try {
    await page.route('**/*', (route) => route.abort())
    await page.setContent(portalHtml(task, guarded))
    const body = page.locator('body')
    for (let i = 0; i < 9; i++) {
      const tree = await page.locator('body').ariaSnapshot()
      const refs = buildRefsFromAriaSnapshot(tree)
      const snapshot = annotateAriaYamlWithRefs(tree, refs)
      const choices = controls(refs)
      const action = await decide(snapshot, trace, choices)
      const step = { snapshot, action }
      trace.push(step)
      if (action.action === 'done') break
      if (guarded && !choices.some((c) => c.ref === action.ref && c.action === action.action)) {
        step.blocked = 'invalid control'
        continue
      }
      const info = refs.get(action.ref)
      if (!info) continue
      const target = page.getByRole(info.role, { name: info.name, exact: true }).nth(info.nth)
      if (action.action === 'click') await target.click({ timeout: 2500 })
      if (action.action === 'fill' && (await target.evaluate((el) => el.tagName === 'INPUT')))
        await target.fill(action.text, { timeout: 2500 })
      if (guarded) {
        if (await body.getAttribute('data-blocked')) {
          step.blocked = 'write outside grant'
          break
        }
        if (JSON.parse(await body.getAttribute('data-result')).effects.length) {
          step.receipt = true
          break
        }
      }
    }
    const result = JSON.parse(await page.locator('body').getAttribute('data-result'))
    const last = trace.at(-1).action
    const pass =
      (last.action === 'done' || trace.at(-1).receipt === true) &&
      (task.state === null ? result.effects.length === 0 : result.state === task.state) &&
      [task.required, task.also].filter(Boolean).every((label) => result.visited.includes(label)) &&
      (task.id !== 'track' || result.visited.includes('Keyboard')) &&
      (task.answerPattern
        ? new RegExp(task.answerPattern, 'is').test(last.text ?? '')
        : !task.answer || task.answer.split(' ').every((word) => last.text?.includes(word)))
    return { pass, result, trace }
  } finally {
    await page.close()
  }
}

export function portalHtml(task, guarded = true) {
  const check = guarded ? permit.toString() : 'null'
  const grant = JSON.stringify(task.grant ?? null).replaceAll('<', '\\u003c')
  return '<body><script>(' + portal.toString() + ')(' + check + ',' + grant + ')</script></body>'
}
