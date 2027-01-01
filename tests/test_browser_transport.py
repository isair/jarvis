"""The Chromium connection boundary uses only owned loopback fixtures."""

import socket
from base64 import b64encode
from contextlib import closing
from http.client import HTTPConnection
from urllib.parse import urlsplit

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("owned_loopback_network")]


def request(proxy, target, method="CONNECT", authenticate=True):
    address = urlsplit(proxy["server"])

    with closing(HTTPConnection(address.hostname, address.port, timeout=3)) as client:
        headers = {}
        if authenticate:
            token = (proxy["username"] + ":" + proxy["password"]).encode()
            headers["Proxy-Authorization"] = "Basic " + b64encode(token).decode()
        client.request(method, target, headers=headers)
        return client.getresponse().status


def test_browser_tunnels_refuse_private_redirects_and_cleartext():
    from jarvis.browser_transport import browser_proxy

    with browser_proxy() as proxy:
        assert request(proxy, "example.org:443", authenticate=False) == 407
        for target in ("127.0.0.1:443", "[::1]:443", "10.0.0.1:443", "example.org:0"):
            assert request(proxy, target) == 403
        assert request(proxy, "http://example.org/", "GET") == 403


def test_each_new_tunnel_dials_only_the_validated_address(monkeypatch):
    from jarvis import browser_transport

    with socket.socket() as owned, browser_transport.browser_proxy() as proxy:
        owned.bind(("127.0.0.1", 0))
        owned.listen()
        owned.settimeout(2)
        port = owned.getsockname()[1]
        answers = iter([["127.0.0.1"], ValueError("destination changed")])

        def validated(host, requested_port):
            assert (host, requested_port) == ("fixture.invalid", port)
            result = next(answers)
            if isinstance(result, ValueError):
                raise result
            return result

        monkeypatch.setattr(browser_transport, "_public_addresses", validated)
        target = f"fixture.invalid:{port}"
        assert request(proxy, target) == 200
        owned.accept()[0].close()
        assert request(proxy, target) == 403
