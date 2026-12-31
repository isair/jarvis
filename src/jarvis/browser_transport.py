"""Session-private Chromium transport. TLS stays between Chromium and the site.

Playwright routing sees only the first URL of a redirect chain. Enforce the
public address policy at socket creation as well, including redirected loads.
"""

import secrets
import select
import socket
import threading
from base64 import b64encode
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer
from urllib.parse import urlsplit

from .debug import debug_log
from .tools.public_http import _public_addresses


class _Tunnel(BaseHTTPRequestHandler):
    timeout = 8

    def log_message(self, *args):
        # Neither browser URLs nor authentication headers belong in logs.
        pass

    def send_error(self, *args, **kwargs):
        self._finish(403)

    def _finish(self, status):
        self.close_connection = True
        self.send_response_only(status)
        if status == 407:
            self.send_header("Proxy-Authenticate", 'Basic realm="Jarvis"')
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_CONNECT(self):
        auth = self.headers.get("Proxy-Authorization", "").encode("latin1")
        if not secrets.compare_digest(auth, self.server.authorization):
            self._finish(407)
            return
        try:
            target = urlsplit("//" + self.path)
            if (
                not target.hostname
                or not target.port
                or target.username is not None
                or target.netloc != self.path
                or "\\" in self.path
                or "%" in self.path
            ):
                raise ValueError
            addresses = _public_addresses(target.hostname, target.port)
        except (ValueError, OSError):
            debug_log("Chromium connection rejected by address policy", "tools")
            self._finish(403)
            return

        for address in addresses:
            if self.server.stopping.is_set():
                return
            try:
                remote = socket.create_connection((address, target.port), timeout=self.timeout)
            except OSError:
                continue
            with remote:
                if self.server.stopping.is_set():
                    return
                self.send_response_only(200, "Connection Established")
                self.end_headers()
                streams = {self.connection: remote, remote: self.connection}
                while not self.server.stopping.is_set():
                    ready, _, _ = select.select(list(streams), [], [], 0.5)
                    for source in ready:
                        data = source.recv(65536)
                        if not data:
                            return
                        streams[source].sendall(data)
                return
        self._finish(502)


class _Connections(ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, password):
        self.authorization = b"Basic " + b64encode(b"jarvis:" + password.encode())
        self.stopping = threading.Event()
        self.slots = threading.BoundedSemaphore(64)
        super().__init__(("127.0.0.1", 0), _Tunnel)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Chromium routinely abandons speculative connections.
        pass


@contextmanager
def browser_proxy():
    password = secrets.token_urlsafe(32)
    with _Connections(password) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        worker.start()
        try:
            yield {
                "server": f"http://127.0.0.1:{server.server_address[1]}",
                "username": "jarvis",
                "password": password,
                "bypass": "<-loopback>",
            }
        finally:
            server.stopping.set()
            server.shutdown()
            worker.join()
