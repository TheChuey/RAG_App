"""The RAG-Memory daemon: one process per home serving REST, MCP and health.

    python -m rag_memory.launcher serve --home C:\\Rag-memory [--port 8765] [--no-scan]

* ``/api/rag/*``  REST routes (``api_ragMemory``), used by Novous and the manager GUI.
* ``/mcp``        MCP over streamable HTTP (``mcp_ragMemory``), for any MCP client.
* ``/health``     identity and status: name, version, instance_id, home, pid, port.
* ``POST /api/rag/shutdown``  stop the daemon (local callers on the main port only).

* ``POST /api/rag/owner``     an app (Novous) asks the daemon to stop when that app stops
  (``DELETE /api/rag/owner/{pid}`` releases it). When every registered owner process has
  been gone for its grace period (default 20 s, long enough to survive Novous's
  auto-reload), the daemon stops by itself. A daemon nobody registered for runs until it
  is stopped explicitly.

The main port is always bound to 127.0.0.1. The optional ``remote_access`` module may add
a second, token-protected port for a private tunnel; without it the daemon is local only.
Every way of stopping pauses an active scan between files and marks it to resume on the
next start.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request

from rag_memory import API_VERSION, __version__, runtime
from rag_memory import api_ragMemory
from rag_memory.logic_ragMemory import INSTALL_ROOT, RagMemoryService, create_rag_memory
from rag_memory.mcp_ragMemory import build_mcp

try:  # Optional: removing remote_access.py leaves the daemon strictly local.
    from rag_memory import remote_access
except ImportError:  # pragma: no cover
    remote_access = None

LOGGER = logging.getLogger("rag_memory.daemon")


@dataclass
class DaemonState:
    home: Path
    port: int
    instance_id: str
    name: str
    started_at: str = field(default_factory=runtime.now_iso)
    servers: list[uvicorn.Server] = field(default_factory=list)
    remote: dict[str, Any] = field(default_factory=lambda: {"enabled": False})
    owners: dict[int, dict[str, Any]] = field(default_factory=dict)
    owner_grace: float = 20.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    exit_reason: str = ""

    def request_exit(self, reason: str = "") -> None:
        self.exit_reason = self.exit_reason or reason
        for server in self.servers:
            server.should_exit = True


def watch_owners(state: DaemonState, stop: threading.Event, interval: float = 2.0, alive=None) -> None:
    """Stop the daemon once every registered owner process has been gone for the grace period.

    Owners that release themselves (DELETE) never start the countdown; only a registered
    process that disappears does. A new registration during the countdown cancels it, which
    is how Novous's auto-reload (old worker exits, new worker registers) keeps RAG running.
    """
    alive = alive or runtime.pid_alive
    lost_since: float | None = None
    while not stop.wait(interval):
        with state.lock:
            for pid in [pid for pid in state.owners if not alive(pid)]:
                LOGGER.info("Owner %s (pid %s) has exited.", state.owners[pid].get("name"), pid)
                state.owners.pop(pid)
                lost_since = lost_since or time.monotonic()
            has_owner = bool(state.owners)
            grace = state.owner_grace
        if has_owner:
            lost_since = None
        elif lost_since is not None and time.monotonic() - lost_since >= grace:
            LOGGER.info("No owner came back within %.0f s; stopping RAG-Memory.", grace)
            state.request_exit("owner exited")
            return


def _scanner_running(service: RagMemoryService) -> bool:
    thread = getattr(service.scanner, "_scanner_thread", None)
    return bool(thread and thread.is_alive())


def build_app(service: RagMemoryService, state: DaemonState, extra_allowed_hosts: list[str] | None = None) -> FastAPI:
    """The FastAPI app for one home: REST + MCP + health, all over ``service``."""
    api_ragMemory.bind_service(service)
    mcp_server = build_mcp(extra_allowed_hosts)
    mcp_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="RAG-Memory", version=__version__, lifespan=lifespan)
    app.state.rag = state
    app.state.service = service
    app.include_router(api_ragMemory.router)
    app.router.routes.extend(mcp_app.routes)

    @app.get("/health")
    def get_health() -> dict[str, Any]:
        with state.lock:
            owners = [dict(owner) for owner in state.owners.values()]
        return {
            "status": "ok",
            "name": state.name,
            "version": __version__,
            "api": API_VERSION,
            "instance_id": state.instance_id,
            "home": str(state.home),
            "pid": os.getpid(),
            "port": state.port,
            "started_at": state.started_at,
            "scanner_running": _scanner_running(service),
            "remote_access": state.remote,
            "owners": owners,
        }

    def require_local(request: Request, action: str) -> None:
        client_host = request.client.host if request.client else ""
        server_port = (request.scope.get("server") or ("", 0))[1]
        if client_host not in runtime.LOCAL_HOSTS or server_port != state.port:
            raise HTTPException(status_code=403, detail=f"{action} is only accepted from this computer.",
                                headers={"X-Rag-Error": "PermissionError"})

    @app.post("/api/rag/shutdown")
    def post_shutdown(request: Request) -> dict[str, Any]:
        require_local(request, "Shutdown")
        threading.Timer(0.3, state.request_exit, args=("shutdown requested",)).start()
        return {"stopping": True, "pid": os.getpid()}

    @app.post("/api/rag/owner")
    def post_owner(payload: dict, request: Request) -> dict[str, Any]:
        """Stop this daemon when process ``pid`` (an app such as Novous) has exited."""
        require_local(request, "Registering an owner")
        try:
            pid = int(payload.get("pid") or 0)
            grace = min(max(float(payload.get("grace_seconds") or 20), 5.0), 600.0)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="pid and grace_seconds must be numbers.",
                                headers={"X-Rag-Error": "ValueError"}) from exc
        if not runtime.pid_alive(pid):
            raise HTTPException(status_code=400, detail=f"Process {pid} is not running.",
                                headers={"X-Rag-Error": "ValueError"})
        with state.lock:
            state.owners[pid] = {"pid": pid, "name": str(payload.get("name") or "app")[:60],
                                 "since": runtime.now_iso()}
            state.owner_grace = grace
            owners = [dict(owner) for owner in state.owners.values()]
        LOGGER.info("RAG-Memory will stop %.0f s after %s (pid %s) exits.", grace, owners[-1]["name"], pid)
        return {"owners": owners, "grace_seconds": grace}

    @app.delete("/api/rag/owner/{pid}")
    def delete_owner(pid: int, request: Request) -> dict[str, Any]:
        """Release: the daemon keeps running after this process exits."""
        require_local(request, "Releasing an owner")
        with state.lock:
            removed = state.owners.pop(pid, None)
            owners = [dict(owner) for owner in state.owners.values()]
        return {"released": bool(removed), "owners": owners}

    return app


def _write_daemon_info(state: DaemonState) -> None:
    info = {
        "pid": os.getpid(),
        "port": state.port,
        "home": str(state.home),
        "instance_id": state.instance_id,
        "version": __version__,
        "started_at": state.started_at,
    }
    path = runtime.data_dir(state.home) / "daemon.json"
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def _clear_daemon_info(home: Path) -> None:
    path = runtime.data_dir(home) / "daemon.json"
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def run(home: str | Path, port: int | None = None, scan: bool = True, log_level: str = "info") -> int:
    """Serve one home until stopped. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    home = Path(home).expanduser().resolve()
    port = int(port or runtime.default_port(INSTALL_ROOT))
    home.mkdir(parents=True, exist_ok=True)

    lock = runtime.HomeLock(home)
    if not lock.acquire():
        existing = runtime.daemon_info(home)
        print(f"RAG-Memory is already running for {home} (pid {existing.get('pid', '?')}, "
              f"port {existing.get('port', '?')}).", flush=True)
        return 0
    try:
        if not runtime.port_free(port):
            print(f"Port {port} is already in use by another program; choose another with --port.", flush=True)
            return 2
        try:
            manifest = runtime.read_manifest(INSTALL_ROOT)
        except (FileNotFoundError, ValueError):
            manifest = {}
        state = DaemonState(
            home=home,
            port=port,
            instance_id=runtime.instance_id(home),
            name=str(manifest.get("name") or "RAG-Memory"),
        )
        service = create_rag_memory(home)
        remote_config = remote_access.load_config(home) if remote_access else None
        extra_hosts = remote_access.allowed_hosts(remote_config) if remote_access else []
        app = build_app(service, state, extra_hosts)

        servers = [uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level=log_level))]
        if remote_access:
            remote_server = remote_access.install(app, home, state, remote_config)
            if remote_server is not None:
                servers.append(remote_server)
        state.servers = servers
        _write_daemon_info(state)
        if scan:
            service.start_document_scanner()
        watchdog_stop = threading.Event()
        threading.Thread(target=watch_owners, args=(state, watchdog_stop), name="rag-owner-watchdog",
                         daemon=True).start()
        LOGGER.info("RAG-Memory %s serving %s on http://127.0.0.1:%d (instance %s)",
                    __version__, home, port, state.instance_id)
        try:
            asyncio.run(_serve_all(servers))
        finally:
            watchdog_stop.set()
            LOGGER.info("RAG-Memory stopping (%s).", state.exit_reason or "interrupted")
            try:
                job = service.scanner.prepare_for_shutdown()
                if job.get("resume_at") and job.get("status") == "paused":
                    LOGGER.info("Paused the scan of %s; it resumes on the next start.", job.get("base_name"))
            except Exception:  # Never block shutdown on the scan job.
                LOGGER.exception("Could not pause the running scan before stopping.")
            service.scanner.stop_scanner()
            _clear_daemon_info(home)
        return 0
    finally:
        lock.release()


async def _serve_all(servers: list[uvicorn.Server]) -> None:
    await asyncio.gather(*(server.serve() for server in servers))
