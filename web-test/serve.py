#!/usr/bin/env python3
"""Serve the auth test page on http://localhost:8080.

`/callback` and any other unknown path falls back to index.html so the
SPA can read the OAuth response from window.location.
"""

from __future__ import annotations

import http.server
import os
import socketserver
import sys
from pathlib import Path

PORT = 8080
ROOT = Path(__file__).parent.resolve()


class SpaHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        # Strip query string, normalize path
        url_path = self.path.split("?", 1)[0]
        candidate = (ROOT / url_path.lstrip("/")).resolve()

        # If the path doesn't map to a real file under ROOT, fall back to /
        try:
            candidate.relative_to(ROOT)
        except ValueError:
            self.send_error(403)
            return

        if not candidate.exists() or candidate.is_dir():
            self.path = "/"
        super().do_GET()


def main() -> int:
    os.chdir(ROOT)
    with socketserver.TCPServer(("127.0.0.1", PORT), SpaHandler) as httpd:
        print(f"Serving {ROOT} at http://localhost:{PORT}/")
        print("Auth callback path: /callback")
        print("Ctrl+C to quit")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
