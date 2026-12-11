import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from server import Handler, rpc

class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, method, params=None, identity=True, extra=None, path="/mcp"):
        headers = {"Content-Type": "application/json"}
        if identity:
            headers["X-Forwarded-User"] = "mock-platform-identity"
        headers.update(extra or {})
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request("POST", path, json.dumps({"jsonrpc":"2.0","id":1,"method":method,"params":params or {}}), headers)
            response = conn.getresponse()
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
        finally:
            conn.close()

    def test_no_identity(self):
        self.assertEqual(self.post("tools/list", identity=False)[0], 403)

    def test_origin_denied(self):
        self.assertEqual(self.post("tools/list", extra={"Origin":"https://untrusted.example"})[0], 403)

    def test_initialize(self):
        status, data = self.post("initialize", {"protocolVersion":"2025-06-18"})
        self.assertEqual(status, 200)
        self.assertEqual(data["result"]["protocolVersion"], "2025-06-18")

    def test_single_read_only_tool(self):
        status, data = self.post("tools/list")
        self.assertEqual(status, 200)
        self.assertEqual([t["name"] for t in data["result"]["tools"]], ["vincent_direct_health"])

    def test_health(self):
        status, data = self.post("tools/call", {"name":"vincent_direct_health","arguments":{}})
        result = json.loads(data["result"]["content"][0]["text"])
        self.assertEqual(status, 200)
        self.assertFalse(result["gpu_execution"])
        self.assertFalse(result["workspace_access"])

    def test_mutation_rejected(self):
        for name in ("submit", "cancel", "get_run", "import_notebook", "vincent_gpu_status"):
            _, data = self.post("tools/call", {"name":name,"arguments":{}})
            self.assertEqual(data["error"]["code"], -32602)

    def test_arbitrary_arguments_rejected(self):
        _, data = self.post("tools/call", {"name":"vincent_direct_health","arguments":{"run_id":123}})
        self.assertEqual(data["error"]["code"], -32602)

    def test_unknown_route(self):
        self.assertEqual(self.post("ping",path="/api/2.2/jobs/runs/submit")[0],404)

    def test_api_route_same_authentication(self):
        self.assertEqual(self.post("tools/list", identity=False, path="/api/mcp")[0], 403)
        self.assertEqual(self.post("tools/list", path="/api/mcp", extra={"Origin":"https://untrusted.example"})[0], 403)
        status, data = self.post("tools/list", path="/api/mcp")
        self.assertEqual(status, 200)
        self.assertEqual([t["name"] for t in data["result"]["tools"]], ["vincent_direct_health"])

    def test_api_route_does_not_allow_gpu(self):
        _, data = self.post("tools/call", {"name":"vincent_gpu_status","arguments":{}}, path="/api/mcp")
        self.assertEqual(data["error"]["code"], -32602)

    def test_browser_tracking_query(self):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request("GET", "/?utm_source=chatgpt")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["mode"], "connectivity-only")
        finally:
            conn.close()

    def test_invalid_rpc(self):
        self.assertEqual(rpc([])[0],400)

    def test_initialized_notification(self):
        self.assertEqual(rpc({"jsonrpc":"2.0","method":"notifications/initialized"}),(202,None))

if __name__ == "__main__":
    unittest.main()
