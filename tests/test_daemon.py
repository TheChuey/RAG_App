"""Daemon, REST, MCP and runtime tests (no Ollama needed: embeddings are faked)."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_memory import api_ragMemory, launcher, logic_ragMemory, mcp_ragMemory, runtime
from rag_memory.client import RagApiError, RagClient
from rag_memory.daemon import DaemonState, build_app

ROOT = Path(__file__).resolve().parent.parent


def fake_embed(model, input):
    texts = [input] if isinstance(input, str) else input
    return {"embeddings": [[1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0] for text in texts]}


class DaemonAppTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.home = Path(self.temp_dir.name) / "home"
        self.folder = Path(self.temp_dir.name) / "docs"
        self.folder.mkdir()
        embed_patch = patch.object(logic_ragMemory.ollama, "embed", side_effect=fake_embed)
        embed_patch.start()
        self.addCleanup(embed_patch.stop)
        self.service = logic_ragMemory.create_rag_memory(self.home)
        self.state = DaemonState(home=self.home, port=8765, instance_id=runtime.instance_id(self.home), name="Test")
        self.app = build_app(self.service, self.state)
        self.addCleanup(api_ragMemory.bind_service, None)
        self.http = TestClient(self.app, base_url="http://127.0.0.1:8765")
        self.http.__enter__()
        self.addCleanup(self.http.__exit__, None, None, None)
        self.client = RagClient("http://127.0.0.1:8765", transport=self.http._transport)


class TestRestApi(DaemonAppTestCase):
    def test_health_reports_identity(self):
        health = self.client.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["instance_id"], self.state.instance_id)
        self.assertEqual(health["home"], str(self.home))
        self.assertEqual(health["api"], "rag-memory/1")
        self.assertFalse(health["remote_access"]["enabled"])

    def test_source_text_search_read_round_trip_keeps_shapes(self):
        source = self.client.add_base("Docs", str(self.folder))
        added = self.client.add_text("note", "alpha note", source["id"])
        self.assertEqual(added, {"path": "manual:note", "status": "indexed", "chunks": 1})

        found = self.client.search("alpha?", 3, source["id"])
        self.assertEqual(found["knowledge_base_id"], source["id"])
        self.assertEqual(found["results"][0]["path"], "manual:note")
        self.assertEqual(set(found["results"][0]), {"path", "chunk_index", "score", "content"})

        documents = self.client.documents(source["id"])
        self.assertEqual([item["path"] for item in documents], ["manual:note"])
        document = self.client.read_document("manual:note", source["id"], include_embeddings=True)
        self.assertEqual(document["chunks_data"][0]["content"], "alpha note")
        self.assertEqual(len(document["chunks_data"][0]["embedding"]), 3)
        slim = self.client.read_document("manual:note", source["id"])
        self.assertNotIn("embedding", slim["chunks_data"][0])
        self.assertEqual(self.http.get("/api/rag/selected").json()["base_id"], source["id"])

    def test_errors_carry_the_original_exception_type(self):
        source = self.client.add_base("Docs", str(self.folder))
        with self.assertRaises(RagApiError) as missing:
            self.client.read_document("manual:none", source["id"])
        self.assertEqual((missing.exception.status, missing.exception.error_type), (404, "FileNotFoundError"))
        with self.assertRaises(RagApiError) as bad:
            self.client.add_base("", str(self.folder))
        self.assertEqual((bad.exception.status, bad.exception.error_type), (400, "ValueError"))
        with self.assertRaises(RagApiError) as top_k:
            self.client.search("alpha", 99, source["id"])
        self.assertEqual(top_k.exception.error_type, "ValueError")

    def test_shutdown_is_refused_for_non_local_callers(self):
        remote = TestClient(self.app, base_url="http://127.0.0.1:8765", client=("203.0.113.9", 5000))
        response = remote.post("/api/rag/shutdown")
        self.assertEqual(response.status_code, 403)


class TestMcpOverHttp(DaemonAppTestCase):
    def _rpc(self, method, params=None, rpc_id=1):
        response = self.http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}},
            headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_tools_are_listed_and_callable_over_http(self):
        source = self.service.add_rag_base("Docs", str(self.folder))
        self.service.add_text_document("note", "alpha note", source["id"])
        self._rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        })
        tools = self._rpc("tools/list", rpc_id=2)["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, set(mcp_ragMemory.TOOLS))
        called = self._rpc("tools/call", {"name": "search_knowledge", "arguments": {"query": "alpha?", "top_k": 1}}, 3)
        payload = json.loads(called["result"]["content"][0]["text"])
        self.assertEqual(payload["results"][0]["content"], "alpha note")

    def test_foreign_host_header_is_rejected(self):
        response = self.http.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Host": "evil.example", "Accept": "application/json, text/event-stream"},
        )
        self.assertNotEqual(response.status_code, 200)


class TestRuntime(unittest.TestCase):
    def test_instance_id_is_stable_per_home(self):
        with tempfile.TemporaryDirectory() as home:
            first = runtime.instance_id(home)
            self.assertEqual(runtime.instance_id(home), first)
            with tempfile.TemporaryDirectory() as other:
                self.assertNotEqual(runtime.instance_id(other), first)

    def test_home_lock_is_exclusive_across_processes(self):
        with tempfile.TemporaryDirectory() as home:
            lock = runtime.HomeLock(home)
            self.assertTrue(lock.acquire())
            try:
                code = textwrap.dedent(f"""
                    import sys
                    sys.path.insert(0, {str(ROOT)!r})
                    from rag_memory import runtime
                    print(runtime.HomeLock({home!r}).acquire())
                """)
                result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
                self.assertEqual(result.stdout.strip(), "False", result.stderr)
            finally:
                lock.release()
            self.assertTrue(lock.acquire())
            lock.release()

    def test_validate_reports_a_folder_that_is_not_an_implementation(self):
        with tempfile.TemporaryDirectory() as folder:
            result = launcher.validate(folder)
        self.assertFalse(result["ok"])
        self.assertTrue(any("ragmemory.json" in problem for problem in result["problems"]))

    def test_validate_accepts_this_install(self):
        with tempfile.TemporaryDirectory() as home:
            result = launcher.validate(ROOT, home)
        self.assertTrue(result["ok"], result["problems"])
        self.assertTrue(result["instance_id"])


class TestBoundaries(unittest.TestCase):
    def test_package_imports_without_any_host_application(self):
        with tempfile.TemporaryDirectory() as fake_home:
            code = textwrap.dedent(f"""
                import sys
                for name in ('core_engine', 'tools', 'orchestration', 'scratchpadMemory', 'ragMemory', 'editor'):
                    sys.modules[name] = None
                sys.path.insert(0, {str(ROOT)!r})
                import rag_memory.daemon, rag_memory.launcher, rag_memory.mcp_ragMemory
                from rag_memory import logic_ragMemory
                print(logic_ragMemory.OllamaEmbedder().model)
            """)
            env = {**os.environ, "RAG_HOME": fake_home}
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            # Importing never builds a service, so nothing is written to the home.
            self.assertEqual(list(Path(fake_home).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
