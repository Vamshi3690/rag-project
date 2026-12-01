"""
Vercel serverless adapter for the Quirk & Quanta storefront API.

Vercel's /api directory maps api/index.py to the route `/api` and hands every
request the *destination* path, not the original one. vercel.json therefore
rewrites each API endpoint to `/api` and lets Vercel forward the captured route
segment as a query parameter. This module rebuilds the endpoint path the
stdlib server in rag/server.py expects, then delegates to it unchanged.
"""

import os
import sys
from urllib.parse import parse_qsl, urlencode, urlparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag.server import QuirkHTTPRequestHandler  # noqa: E402

# Query parameter -> API path prefix it stands for.
# See the "rewrites" array in vercel.json.
ROUTE_PARAMS = {
    "op": "/api/rag/",
    "auth_action": "/api/rag/auth/",
    "chunk_action": "/api/rag/chunks/",
}

# api/index.py is also the destination for /health and /healthz.
FUNCTION_PATHS = ("/api", "/api/", "/api/index", "/api/index/")


def resolve_endpoint(request_path):
    """Turn `/api?op=ask&question=...` back into `/api/rag/ask?question=...`."""
    parsed = urlparse(request_path)

    route = None
    forwarded = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if route is None and key in ROUTE_PARAMS:
            route = ROUTE_PARAMS[key] + value
        else:
            forwarded.append((key, value))

    path = route or parsed.path
    if path in FUNCTION_PATHS:
        path = "/api/health"

    query = urlencode(forwarded)
    return path + (("?" + query) if query else "")


class handler(QuirkHTTPRequestHandler):
    def parse_request(self):
        parsed_ok = super().parse_request()
        if parsed_ok:
            self.path = resolve_endpoint(self.path)
        return parsed_ok
