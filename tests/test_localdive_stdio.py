"""A Localdive connection runs only controls, without general MCP discovery."""
import json
import os
import sys

import pytest

from jarvis.tools.external.localdive import visible_controls
from jarvis.tools.external.mcp_runtime import shutdown_runtime

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_network")]


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable fixture')
def test_controls_over_stdio(tmp_path):
    from jarvis.tools.registry import get_cached_mcp_tools
    initial = get_cached_mcp_tools()
    trace = tmp_path / 'methods.jsonl'
    command = tmp_path / 'localdive'
    command.write_text(f'''#!{sys.executable}
import json
import sys
assert sys.argv[1:] == ['mcp']
for line in sys.stdin:
    request = json.loads(line)
    method = request['method']
    if method == 'initialize':
        result = {{'protocolVersion':request['params']['protocolVersion'],
                  'capabilities':{{'tools':{{}}}}, 'serverInfo':{{'name':'fixture','version':'1'}}}}
    elif method == 'tools/list':
        # The SDK requests schemas to validate structured responses.
        result = {{'tools': [{{'name': n, 'inputSchema': {{'type':'object'}}}}
                            for n in ('controls', 'click', 'type_text', 'screenshot')]}}
    elif method.startswith('notifications/'):
        continue
    else:
        with open({str(trace)!r}, 'a') as log:
            print(line.strip(), file=log)
        result = {{'content': [], 'structuredContent': {{'ok': True, 'controls': [
            {{'role':'button', 'name':'Print', 'state':{{'visible':True}}}}
        ]}}}}
    print(json.dumps({{'jsonrpc':'2.0','id':request['id'],'result':result}}), flush=True)
''')
    command.chmod(0o700)
    try:
        assert visible_controls(str(command)) == ([{'name': 'Print', 'role': 'button'}], False)
    finally:
        shutdown_runtime()
    assert get_cached_mcp_tools() == initial
    request, = [json.loads(line) for line in trace.read_text().splitlines()]
    assert request['method'] == 'tools/call'
    assert request['params']['name'] == 'controls' and request['params']['arguments'] == {}
