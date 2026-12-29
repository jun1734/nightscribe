import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture
def ollama():
    """실제 HTTP로 통신하는 가짜 Ollama. replies에 넣은 순서대로 답해요."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, body))
            if self.path == "/api/show":
                status, reply = self.server.show
            else:
                status, content, reason = self.server.replies.pop(0)
                reply = {"message": {"content": content}, "done_reason": reason}
            payload = json.dumps(reply).encode()
            self.send_response(status)
            # reason이 "cut"이면 답을 보내다가 연결을 끊어요.
            cut = self.path != "/api/show" and reason == "cut"
            self.send_header("Content-Length", str(len(payload) + 100 * cut))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies, server.show = [], [], (200, {})
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
