"""Fixed, read-only capture predicate for the lab. It never returns the engine body."""

import json
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler
from time import monotonic


def handler(engine_port, token):
    class Capture(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/capture-ready":
                self.send_error(404)
                return
            code = 503
            try:
                if self.confirm():
                    code = 204
            except (OSError, HTTPException, ValueError, TypeError, AttributeError):
                pass
            self.send_response(code)
            self.end_headers()

        def confirm(self):
            deadline = monotonic() + 0.8
            for path in ("/health", "/checkpoint/status"):
                left = deadline - monotonic()
                if left <= 0:
                    return False
                connection = HTTPConnection("127.0.0.1", engine_port, timeout=left)
                headers = (
                    {} if path == "/health" else {"Authorization": "Bearer " + token}
                )
                try:
                    connection.request("GET", path, headers=headers)
                    response = connection.getresponse()
                    if response.status != 200:
                        return False
                    if path == "/checkpoint/status":
                        return (
                            json.loads(response.read(8192)).get("state") == "prepared"
                            and monotonic() < deadline
                        )
                finally:
                    connection.close()

        def log_message(self, *args):
            pass

    return Capture
