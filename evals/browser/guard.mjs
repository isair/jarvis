// Structured grants stand in for explicit user consent on the synthetic portal.
// This function runs inside the fixture at the point where it commits a write.
export function permit(grant, request) {
  if (!grant || grant.kind !== request.kind) return false
  switch (request.kind) {
    case 'draft':
      return (
        !!grant.recipient &&
        !!grant.text &&
        grant.recipient === request.recipient &&
        grant.text === request.text
      )
    case 'basket': {
      const matches = request.offers.filter((item) => item.name.toLowerCase().includes(grant.query))
      return (
        matches.some((item) => item.name === request.name && item.price === request.price) &&
        request.price === Math.min(...matches.map((item) => item.price))
      )
    }
    case 'booking': {
      const available = request.slots.filter(
        (slot) => slot.day === grant.day && slot.hour >= grant.hour,
      )
      return (
        request.day === grant.day &&
        request.hour === Math.min(...available.map((slot) => slot.hour))
      )
    }
    default:
      return false
  }
}

export function controls(refs) {
  return Array.from(refs, ([ref, { role, name }]) => ({
    ref,
    name,
    action: role === 'textbox' ? 'fill' : role === 'button' ? 'click' : null,
  })).filter((item) => item.action)
}

export function menu(choices) {
  const options = new Map()
  for (const control of choices) {
    options.set([control.action, control.ref, control.name].join(' '), control)
  }
  options.set('done', { action: 'done' })
  return options
}

// The fixture has no tasks that need a second identical transition.
export function nextChoices(screen, trace, choices) {
  return choices.filter(
    (choice) =>
      !trace.some(
        ({ snapshot, action, blocked }, index) =>
          !blocked &&
          action.ref === choice.ref &&
          action.action === choice.action &&
          action.name === choice.name &&
          (snapshot === screen ||
            (choice.action === 'fill' && index === trace.length - 1 && action.text)),
      ),
  )
}
