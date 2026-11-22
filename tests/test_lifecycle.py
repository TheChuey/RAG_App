"""Daemon lifecycle: owner registration and watchdog, clean scan pause/resume across restarts."""

import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_memory import api_ragMemory, logic_ragMemory, runtime
from rag_memory.daemon import DaemonState, build_app, watch_owners


def fake_embed(model, input):
    texts = [input] if isinstance(input, str) else input
    return {"embeddings": [[1.0, 0.0, 0.0] for _ in texts]}


class TestOwnerWatchdog(unittest.TestCase):
    def state(self) -> DaemonState:
        state = DaemonState(home=Path("."), port=8765, instance_id="i", name="t")
        state.owner_grace = 0.3
        self.exits = []
        state.request_exit = lambda reason="": self.exits.append(reason)
        return state

    def run_watchdog(self, state, alive, seconds):
        stop = threading.Event()
        thread = threading.Thread(target=watch_owners, args=(state, stop, 0.05, alive))
        thread.start()
        time.sleep(seconds)
        stop.set()
        thread.join(2)

    def test_stops_after_the_owner_has_been_gone_for_the_grace_period(self):
        state = self.state()
        state.owners[111] = {"pid": 111, "name": "Novous"}
        self.run_watchdog(state, alive=lambda pid: False, seconds=0.8)
        self.assertEqual(self.exits, ["owner exited"])

    def test_a_new_owner_within_the_grace_period_keeps_it_running(self):
        state = self.state()
        state.owner_grace = 0.6
        state.owners[111] = {"pid": 111, "name": "Novous"}
        alive = {222}

        def reload_worker():  # Novous auto-reload: old worker exits, new one registers.
            time.sleep(0.2)
            with state.lock:
                state.owners[222] = {"pid": 222, "name": "Novous"}

        threading.Thread(target=reload_worker).start()
        self.run_watchdog(state, alive=lambda pid: pid in alive, seconds=1.2)
        self.assertEqual(self.exits, [])
        self.assertEqual(list(state.owners), [222])

    def test_never_owned_or_released_daemons_keep_running(self):
        state = self.state()
        self.run_watchdog(state, alive=lambda pid: False, seconds=0.5)
        self.assertEqual(self.exits, [])

    def test_pid_alive_tracks_a_real_process(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertTrue(runtime.pid_alive(process.pid))
        finally:
            process.kill()
            process.wait(10)
        self.assertFalse(runtime.pid_alive(process.pid))
        self.assertFalse(runtime.pid_alive(0))


class TestOwnerRoutes(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(api_ragMemory.bind_service, None)
        home = Path(self.temp.name)
        self.state = DaemonState(home=home, port=8765, instance_id=runtime.instance_id(home), name="t")
        self.app = build_app(logic_ragMemory.create_rag_memory(home), self.state)

    def test_register_list_and_release_an_owner_locally_only(self):
        import os

        local = TestClient(self.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
        registered = local.post("/api/rag/owner", json={"pid": os.getpid(), "name": "Novous", "grace_seconds": 30})
        self.assertEqual(registered.status_code, 200, registered.text)
        self.assertEqual(self.state.owner_grace, 30)
        self.assertEqual([owner["name"] for owner in local.get("/health").json()["owners"]], ["Novous"])
        self.assertEqual(local.post("/api/rag/owner", json={"pid": 999999999}).status_code, 400)
        self.assertTrue(local.delete(f"/api/rag/owner/{os.getpid()}").json()["released"])
        self.assertEqual(self.state.owners, {})
        remote = TestClient(self.app, base_url="http://127.0.0.1:8765", client=("203.0.113.9", 5000))
        self.assertEqual(remote.post("/api/rag/owner", json={"pid": os.getpid()}).status_code, 403)


class TestCleanShutdown(unittest.TestCase):
    def test_an_active_scan_is_paused_and_resumes_on_the_next_start(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            home, folder = Path(temp) / "home", Path(temp) / "docs"
            folder.mkdir()
            for index in range(40):
                (folder / f"note{index}.md").write_text(f"note {index}", encoding="utf-8")
            with patch.object(logic_ragMemory.ollama, "embed", side_effect=fake_embed), \
                    patch.dict("os.environ", {"RAG_SCAN_DELAY_SECONDS": "0.05"}):
                service = logic_ragMemory.create_rag_memory(home)
                source = service.add_rag_base("Docs", str(folder))
                service.start_rag_scan(source["id"])
                deadline = time.monotonic() + 10
                while service.get_rag_scan_job().get("completed", 0) < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
                job = service.scanner.prepare_for_shutdown(timeout=10)
                self.assertEqual(job["status"], "paused")
                self.assertTrue(job["resume_at"])
                self.assertLess(job["completed"], 40)

                restarted = logic_ragMemory.create_rag_memory(home)  # the next daemon start
                self.assertEqual(restarted.get_rag_scan_job()["status"], "paused")
                restarted.start_document_scanner()  # the scanner loop sees resume_at and resumes
                deadline = time.monotonic() + 30
                while restarted.get_rag_scan_job()["status"] != "completed" and time.monotonic() < deadline:
                    time.sleep(0.1)
                restarted.scanner.stop_scanner()
                self.assertEqual(restarted.get_rag_scan_job()["status"], "completed")
                self.assertEqual(len(restarted.list_documents(source["id"])), 40)

    def test_a_scan_paused_by_the_user_stays_paused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            service = logic_ragMemory.create_rag_memory(temp)
            service.scanner._update_job(status="paused", base_id="x", resume_at=None)
            job = service.scanner.prepare_for_shutdown(timeout=1)
            self.assertEqual((job["status"], job.get("resume_at")), ("paused", None))


if __name__ == "__main__":
    unittest.main()
