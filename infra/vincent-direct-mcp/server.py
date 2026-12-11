"""Databricks Apps transport probe. No Databricks API or GPU access.

Databricks' reverse proxy authenticates callers and enforces the app ACL.
The forwarded identity check is defense in depth, not a standalone login.
Never expose this server outside the authenticated Databricks Apps ingress.
"""
import json
import os
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26")
MAX_BODY = 16384
MCP_PATHS = frozenset(('/mcp', '/api/mcp'))
TOOL = {"name": "vincent_direct_health",
        "description": "Check direct MCP connectivity only; no workspace or GPU operations.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}}

def rpc(message):
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
    method = message.get("method")
    rid = message.get("id")
    def error(code, text):
        return 200, {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": text}}
    if "id" not in message:
        return (202, None) if method == "notifications/initialized" else (400, None)
    if type(rid) not in (str, int):
        return error(-32600, "Invalid request ID")
    params = message.get("params", {})
    if not isinstance(params, dict):
        return error(-32602, "Invalid params")
    if method == "initialize":
        requested = params.get("protocolVersion")
        if not isinstance(requested, str):
            return error(-32602, "Protocol version required")
        result = {"protocolVersion": requested if requested in PROTOCOLS else PROTOCOLS[0],
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "vincent-direct-mcp", "version": "0.1.1"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call":
        if params.get("name") != TOOL["name"] or params.get("arguments", {}) != {} or set(params)-{"name", "arguments", "_meta"}:
            return error(-32602, "Only the parameterless health probe is available")
        result = {"content": [{"type": "text", "text": json.dumps(
            {"status": "healthy", "transport": "databricks-apps", "gpu_execution": False,
             "workspace_access": False})}], "isError": False}
    else:
        return error(-32601, "Method not found")
    return 200, {"jsonrpc": "2.0", "id": rid, "result": result}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log request contents or auth headers.

    def reply(self, code, body=None):
        path = urlsplit(self.path).path
        route = path if path in MCP_PATHS or path == "/" else "other"
        # Fixed fields only: never log token/header values, query strings, user identity or body.
        print(json.dumps({"event":"vincent_probe_http", "method":self.command if self.command in ("GET","POST","DELETE") else "other",
                          "route":route, "status":code,
                          "forwarded_identity_present":bool(self.headers.get("X-Forwarded-User", "").strip())}), flush=True)
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def trusted_request(self):
        # Only the platform ingress supplies authenticated identity.
        if not self.headers.get("X-Forwarded-User", "").strip():
            self.reply(403, {"error": "Authenticated Databricks ingress required"})
            return False
        origin = self.headers.get("Origin")
        host = self.headers.get("X-Forwarded-Host", "")
        if origin and origin not in {"https://chatgpt.com", "https://chat.openai.com", "https://" + host}:
            self.reply(403, {"error": "Origin denied"})
            return False
        return True

    def do_GET(self):
        if urlsplit(self.path).path == "/":
            return self.reply(200, {"service": "vincent-direct-mcp", "mode": "connectivity-only"})
        if self.path not in MCP_PATHS:
            return self.reply(404)
        if self.trusted_request():
            self.reply(405)  # No standalone SSE stream; stateless JSON responses.

    def do_DELETE(self):
        if self.path not in MCP_PATHS:
            return self.reply(404)
        if self.trusted_request():
            self.reply(405)  # Stateless transport has no session to terminate.

    def do_POST(self):
        if self.path not in MCP_PATHS:
            return self.reply(404)
        if not self.trusted_request():
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return self.reply(415)
        if self.headers.get("Transfer-Encoding"):
            return self.reply(400)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400)
        if not 0 < size <= MAX_BODY:
            return self.reply(413)
        try:
            body = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError):
            return self.reply(400)
        self.reply(*rpc(body))

if __name__ == "__main__":
    port = int(os.environ.get("DATABRICKS_APP_PORT", "8000"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
