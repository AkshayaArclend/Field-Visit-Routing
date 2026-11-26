# -*- coding: utf-8 -*-
"""Tiny static server + reverse proxy for the Model 4 React demo.

Serves demo/web/index.html at / and forwards /api/* to the visit-plan-service on :8111. This lets
the browser talk to one origin (no CORS) WITHOUT changing the backend. Nothing here touches Model 4.

    python demo/web/serve.py            # then open http://localhost:5500
"""
import http.server
import json
import os
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("M4_DEMO_PORT", "5500"))
TARGET = os.environ.get("M4_API", "http://localhost:8111")
# Valhalla now runs on the geo-backend laptop; this proxy runs on the host, which CAN reach the LAN.
# Override with M4_VALHALLA if the DHCP address changes.
VALHALLA = os.environ.get("M4_VALHALLA", "http://192.168.0.25:8002")
# Public OSRM: ALWAYS-available road-geometry fallback for the map line when self-hosted Valhalla is
# unreachable (e.g. the geo laptop slept). Only coordinates are sent - never customer data. The
# self-hosted Valhalla stays the primary/production engine; this is demo-visualisation only.
OSRM = os.environ.get("M4_OSRM", "https://router.project-osrm.org")
HTML = os.path.join(HERE, "index.html")


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")   # always serve fresh demo code
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self, prefix="/api", target=None):
        target = target or TARGET
        url = target + self.path[len(prefix):]
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n) if n else None
        req = urllib.request.Request(url, data=data, method=self.command)
        if self.headers.get("Content-Type"):
            req.add_header("Content-Type", self.headers["Content-Type"])
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read(), "application/json")
        except Exception as e:
            self._send(502, json.dumps({"error": "API unreachable: %s" % e}).encode())

    def do_GET(self):
        if self.path.startswith("/api"):
            return self._proxy("/api", TARGET)
        if self.path.startswith("/valhalla"):
            return self._proxy("/valhalla", VALHALLA)
        if self.path.startswith("/osrm"):
            return self._proxy("/osrm", OSRM)
        try:
            with open(HTML, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        except FileNotFoundError:
            self._send(404, b"index.html not found")

    def do_POST(self):
        if self.path.startswith("/api"):
            return self._proxy("/api", TARGET)
        if self.path.startswith("/valhalla"):
            return self._proxy("/valhalla", VALHALLA)
        self._send(404, b"not found")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Model 4 demo  ->  http://localhost:%d   (proxying /api -> %s)" % (PORT, TARGET))
    http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
