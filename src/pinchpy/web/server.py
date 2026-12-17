"""Tiny stdlib HTTP server: static front end + JSON API (no extra dependencies).

Run:  python -m pinchpy.web.server [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import api

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 1_000_000


class Handler(BaseHTTPRequestHandler):
    server_version = "PinchPyWeb/1.0"

    def _send(self, code: int, body: bytes, mime: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/options":
            return self._json(200, api.options())
        rel = "index.html" if path in ("/", "") else path.lstrip("/").removeprefix("static/")
        target = (STATIC / rel).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            return self._json(404, {"error": "not found"})
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), mime)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            return self._json(413, {"error": "payload too large"})
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/analyze":
                return self._json(200, api.analyze(payload))
            if path == "/api/surrogate":
                return self._json(200, api.surrogate(payload))
            if path == "/api/report":
                body, mime, name = api.report(payload, payload.get("format", "html"))
                return self._send(200, body.encode(), mime,
                                  {"Content-Disposition": f'attachment; filename="{name}"'})
        except (ValueError, KeyError, TypeError) as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:  # engine failure: report, don't crash the server
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args) -> None:  # quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"PinchPy web UI: http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
