"""The REPL of repl_server.py behind one HTTP endpoint, for sandboxes that are reached over HTTP and give no
stdin to a running process. POST / with {"code": ..., "timeout": ...} returns {"output": ..., "error": ...}."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8811
repl = subprocess.Popen([sys.executable, "-u", str(HERE / "repl_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd="/tmp")
ready = json.loads(repl.stdout.readline())
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(ready)

    def do_POST(self):
        request = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        with lock:
            try:
                repl.stdin.write(request.strip() + b"\n")
                repl.stdin.flush()
                line = repl.stdout.readline()
                reply = json.loads(line) if line else {"output": "The REPL process died. Its state is lost.", "error": True}
            except (BrokenPipeError, OSError):
                reply = {"output": "The REPL process died. Its state is lost.", "error": True}
        self._send(reply)

    def log_message(self, *args):
        pass


HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
