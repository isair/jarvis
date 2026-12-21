"""One fixed read operation outside general MCP discovery and dispatch."""

import json

from .mcp_client import MCPClient
from ...utils.redact import redact

_ROLES = frozenset({'button', 'checkbox', 'radio', 'switch', 'tab', 'menuitem',
                    'link', 'slider', 'combobox'})
_FLAGS = ('enabled', 'focused', 'checked', 'selected', 'expanded')
_STATE_BY_ROLE = {
    'tab': 'selected', 'checkbox': 'checked', 'radio': 'checked',
    'switch': 'checked', 'combobox': 'expanded',
}


def reports_state(controls: list[dict], flag: str) -> bool:
    """An unrelated role cannot establish the requested state."""
    return any(_STATE_BY_ROLE.get(c['role']) == flag and isinstance(c.get(flag), bool)
               for c in controls)


def visible_controls(executable: str) -> tuple[list[dict], bool]:
    """Project the front window onto a bounded list of visible control labels."""
    # Neither the executable nor the operation is selected by the model.
    client = MCPClient({'jarvis:localdive': {
        'command': executable, 'args': ['mcp'], 'timeout_sec': 8, 'idle_timeout_sec': 15,
    }})
    result = client.invoke_tool('jarvis:localdive', 'controls', {})
    if result.get('isError'):
        raise ValueError('Localdive cannot supply controls')
    data = result.get('structuredContent')
    if data is None:
        text = result.get('text')
        if not isinstance(text, str) or len(text.encode()) > 1_048_576:
            raise ValueError('Invalid Localdive response')
        data = json.loads(text)
    if not isinstance(data, dict) or data.get('ok') is not True or not isinstance(data.get('controls'), list):
        raise ValueError('Invalid Localdive snapshot')

    if len(data['controls']) > 4096:
        raise ValueError('Too many Localdive controls')
    controls = []
    remaining = 5_000
    partial = bool(data.get('note'))
    for item in data['controls']:
        if not isinstance(item, dict):
            continue
        role, name, state = item.get('role'), item.get('name'), item.get('state')
        if (not isinstance(role, str) or role not in _ROLES or not isinstance(name, str)
                or not name.strip() or not isinstance(state, dict) or state.get('visible') is not True):
            continue
        control = {'role': role, 'name': redact(name, max_len=120)}
        control.update({key: state[key] for key in _FLAGS if isinstance(state.get(key), bool)})
        # Accessibility backends can report focus without selection or a check mark.
        if flag := _STATE_BY_ROLE.get(role):
            control.setdefault(flag, 'unknown')
        remaining -= len(json.dumps(control, ensure_ascii=False).encode()) + 2
        if remaining < 0 or len(controls) >= 48:
            partial = True
            break
        controls.append(control)
    return controls, partial
