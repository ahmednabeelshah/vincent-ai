"""Loopback-only Ollama relay for scoped Aider edits.

Preserves the Ollama API protocol, caps generation, and records only numeric
telemetry. No prompts, generated text, headers or transcripts are persisted.
"""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.error
import urllib.request


MODEL = "qwen2.5-coder:7b"


def bounded_payload(body, *, context_tokens=4096, output_tokens=600):
    if not isinstance(body, dict) or body.get("model") != MODEL:
        raise ValueError("unreviewed model")
    if len(json.dumps(body, ensure_ascii=False).encode()) > 24000:
        raise ValueError("request exceeds byte budget")
    body = dict(body)
    # Set these on the actual API request, not only environment defaults.
    body["options"] = {"num_ctx": context_tokens, "num_predict": output_tokens,
                       "num_gpu": 0, "temperature": 0}
    body["keep_alive"] = "5m"
    return body


@contextmanager
def budgeted_ollama(events, *, deadline, context_tokens=4096, output_tokens=600):
    """One loopback relay per edit turn; no external destinations are possible."""
    lock = threading.Lock()
    generation_lock = threading.Lock()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    allowed_get = {"/api/tags", "/api/version", "/api/ps"}
    allowed_post = {"/api/show", "/api/chat", "/api/generate"}
    metrics = ("prompt_eval_count", "eval_count", "prompt_eval_duration",
               "eval_duration", "load_duration", "total_duration")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reject(self, status, category):
            with lock:
                events.append({"status": category, "http_status": status})
            data = b'{"error":"Vincent local inference admission rejected request"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def relay(self):
            generate = self.path in {"/api/chat", "/api/generate"}
            if ((self.command == "GET" and self.path not in allowed_get)
                    or (self.command == "POST" and self.path not in allowed_post)):
                self.reject(403, "endpoint_rejected")
                return
            if time.monotonic() >= deadline:
                self.reject(408, "deadline_exhausted")
                return
            raw = None
            if self.command == "POST":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    if n <= 0 or n > 24000:
                        raise ValueError("body size")
                    value = json.loads(self.rfile.read(n))
                    if generate:
                        value = bounded_payload(value, context_tokens=context_tokens,
                                                output_tokens=output_tokens)
                    elif value.get("model", value.get("name")) != MODEL:
                        raise ValueError("unreviewed model")
                    raw = json.dumps(value).encode()
                except (ValueError, TypeError, AttributeError):
                    self.reject(400, "request_rejected")
                    return
            acquired = False
            if generate:
                acquired = generation_lock.acquire(blocking=False)
                if not acquired:
                    self.reject(429, "generation_busy")
                    return
            started = time.monotonic()
            item = {"endpoint": self.path, "request_bytes": len(raw or b""),
                    "status": "started", "response_bytes": 0}
            if generate:
                item.update(context_tokens=context_tokens, output_tokens=output_tokens)
            with lock:
                events.append(item)
            # A separate immutable snapshot is taken by the caller after the turn.
            began_response = False
            try:
                req = urllib.request.Request("http://127.0.0.1:11434" + self.path,
                    data=raw, method=self.command, headers={"Content-Type": "application/json"})
                with opener.open(req, timeout=max(1, deadline-time.monotonic())) as response:
                    item["http_status"] = response.status
                    self.send_response(response.status)
                    self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                    self.end_headers()
                    began_response = True
                    for chunk in response:
                        if time.monotonic() >= deadline:
                            item["status"] = "deadline_exhausted"
                            break
                        if item["response_bytes"] == 0:
                            item["first_response_seconds"] = round(time.monotonic()-started, 3)
                        item["response_bytes"] += len(chunk)
                        if generate:
                            try:
                                frame = json.loads(chunk)
                                for key in metrics:
                                    if isinstance(frame.get(key), (int, float)):
                                        item[key] = frame[key]
                                if frame.get("done") is True:
                                    item["done"] = True
                                    reason = frame.get("done_reason")
                                    if reason in {"stop", "length", "load", "unload"}:
                                        item["done_reason"] = reason
                            except (ValueError, TypeError, AttributeError):
                                pass
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    else:
                        item["status"] = "completed"
            except (BrokenPipeError, ConnectionResetError):
                item["status"] = "client_disconnected"
            except urllib.error.HTTPError as exc:
                item.update(status="upstream_http_error", http_status=exc.code)
                if not began_response:
                    self.reject(502, "upstream_http_error")
            except (OSError, urllib.error.URLError, TimeoutError):
                item["status"] = "upstream_transport_error"
                if not began_response:
                    self.reject(502, "upstream_transport_error")
            finally:
                item["elapsed_seconds"] = round(time.monotonic()-started, 3)
                if acquired:
                    generation_lock.release()

        do_GET = relay
        do_POST = relay

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(server.server_port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
