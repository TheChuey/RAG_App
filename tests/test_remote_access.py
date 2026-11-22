"""Remote access module: off by default, token + scope on the remote port only, MCP filtered by scope."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_memory import api_ragMemory, logic_ragMemory, remote_access, runtime
from rag_memory.daemon import DaemonState, build_app

MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def fake_embed(model, input):
    texts = [input] if isinstance(input, str) else input
    return {"embeddings": [[1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0] for text in texts]}


class RemoteTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.folder = self.home / "docs"
        self.folder.mkdir()
        patcher = patch.object(logic_ragMemory.ollama, "embed", side_effect=fake_embed)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(api_ragMemory.bind_service, None)
        self.service = logic_ragMemory.create_rag_memory(self.home)
        self.state = DaemonState(home=self.home, port=8765, instance_id=runtime.instance_id(self.home), name="T")

    def start(self, enabled=True, tokens=(("laptop", "read"),)):
        (self.home / "remote_access.json").write_text(json.dumps({
            "enabled": enabled, "remote_port": 8775, "public_hostnames": ["pc.example.ts.net"],
        }), encoding="utf-8")
        store = remote_access.TokenStore(self.home)
        self.tokens = {name: store.create(name, scope) for name, scope in tokens}
        config = remote_access.load_config(self.home)
        app = build_app(self.service, self.state, remote_access.allowed_hosts(config))
        self.remote_server = remote_access.install(app, self.home, self.state, config)
        self.local = TestClient(app, base_url="http://127.0.0.1:8765")
        self.remote = TestClient(app, base_url="http://127.0.0.1:8775")
        self.local.__enter__()
        self.addCleanup(self.local.__exit__, None, None, None)
        return app

    def auth(self, name):
        return {"Authorization": f"Bearer {self.tokens[name]}"}


class TestRemoteAccess(RemoteTestCase):
    def test_disabled_by_default_and_without_tokens(self):
        self.assertFalse(remote_access.load_config(self.home)["enabled"])
        self.start(enabled=True, tokens=())
        self.assertIsNone(self.remote_server)
        self.assertEqual(self.state.remote, {"enabled": False, "reason": "no active tokens"})

    def test_local_port_needs_no_token_and_remote_port_always_does(self):
        self.start()
        self.assertIsNotNone(self.remote_server)
        self.assertEqual(self.local.get("/api/rag/bases").status_code, 200)
        self.assertEqual(self.remote.get("/api/rag/bases").status_code, 401)
        self.assertEqual(self.remote.get("/api/rag/bases", headers={"Authorization": "Bearer rmk_x_y"}).status_code, 401)
        self.assertEqual(self.remote.get("/api/rag/bases", headers=self.auth("laptop")).status_code, 200)
        health = self.remote.get("/health", headers=self.auth("laptop")).json()
        self.assertTrue(health["remote_access"]["enabled"])

    def test_scopes_and_always_blocked_routes(self):
        self.start(tokens=(("laptop", "read"), ("owner", "admin")))
        source = self.service.add_rag_base("Docs", str(self.folder))
        self.service.add_text_document("note", "alpha note", source["id"])
        search = self.remote.post("/api/rag/search", json={"query": "alpha", "top_k": 1}, headers=self.auth("laptop"))
        self.assertEqual(search.status_code, 200, search.text)
        add = self.remote.post("/api/rag/documents", json={"title": "t", "text": "x"}, headers=self.auth("laptop"))
        self.assertEqual(add.status_code, 403)
        self.assertEqual(self.remote.post("/api/rag/documents", json={"title": "t", "text": "x"},
                                          headers=self.auth("owner")).status_code, 200)
        for path in (f"/api/rag/bases/{source['id']}/open-folder", "/api/rag/shutdown"):
            self.assertEqual(self.remote.post(path, headers=self.auth("owner")).status_code, 403, path)
        self.assertEqual(self.local.get("/_remote/mcp/admin").status_code, 404)

    def test_revoked_token_is_refused_immediately(self):
        self.start()
        self.assertEqual(self.remote.get("/api/rag/scan", headers=self.auth("laptop")).status_code, 200)
        self.assertEqual(remote_access.TokenStore(self.home).revoke("laptop"), 1)
        self.assertEqual(self.remote.get("/api/rag/scan", headers=self.auth("laptop")).status_code, 401)

    def test_remote_mcp_lists_only_the_tools_the_scope_allows(self):
        self.start(tokens=(("laptop", "read"), ("owner", "admin")))

        def tool_names(name):
            headers = {**MCP_HEADERS, **self.auth(name), "Host": "pc.example.ts.net"}
            body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            response = self.remote.post("/mcp", json=body, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            return {tool["name"] for tool in response.json()["result"]["tools"]}

        read_tools = tool_names("laptop")
        self.assertIn("search_knowledge", read_tools)
        self.assertNotIn("add_text", read_tools)
        self.assertNotIn("add_source", read_tools)
        self.assertIn("add_source", tool_names("owner"))
        unauthenticated = self.remote.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                                           headers=MCP_HEADERS)
        self.assertEqual(unauthenticated.status_code, 401)

    def test_access_log_records_requests_without_query_text(self):
        self.start()
        self.remote.post("/api/rag/search", json={"query": "secret question"}, headers=self.auth("laptop"))
        log = (self.home / "data" / "logs" / "access.log").read_text(encoding="utf-8")
        self.assertIn("laptop POST /api/rag/search", log)
        self.assertNotIn("secret question", log)

    def test_tokens_are_stored_hashed(self):
        store = remote_access.TokenStore(self.home)
        token = store.create("phone", "read")
        stored = (self.home / "data" / "access_tokens.json").read_text(encoding="utf-8")
        self.assertNotIn(token.split("_", 2)[2], stored)
        self.assertEqual(store.verify(token)["name"], "phone")
        with self.assertRaisesRegex(ValueError, "exists"):
            store.create("phone", "read")


if __name__ == "__main__":
    unittest.main()
