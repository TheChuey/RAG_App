"""The RAG-Memory daemon: one process per home serving REST, MCP and health.

    python -m rag_memory.launcher serve --home C:\\Rag-memory [--port 8765] [--no-scan]

* ``/api/rag/*``  REST routes (``api_ragMemory``), used by Novous and the manager GUI.
* ``/mcp``        MCP over streamable HTTP (``mcp_ragMemory``), for any MCP client.
* ``/health``     identity and status: name, version, instance_id, home, pid, port.
* ``POST /api/rag/shutdown``  stop the daemon (local callers on the main port only).

The main port is always bound to 127.0.0.1. The optional ``remote_access`` module may add
a second, token-protected port for a private tunnel; without it the daemon is local only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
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

    def request_exit(self) -> None:
        for server in self.servers:
            server.should_exit = True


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
        }

    @app.post("/api/rag/shutdown")
    def post_shutdown(request: Request) -> dict[str, Any]:
        client_host = request.client.host if request.client else ""
        server_port = (request.scope.get("server") or ("", 0))[1]
        if client_host not in runtime.LOCAL_HOSTS or server_port != state.port:
            raise HTTPException(status_code=403, detail="Shutdown is only accepted from this computer.",
                                headers={"X-Rag-Error": "PermissionError"})
        service.scanner.stop_scanner()
        threading.Timer(0.3, state.request_exit).start()
        return {"stopping": True, "pid": os.getpid()}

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
        LOGGER.info("RAG-Memory %s serving %s on http://127.0.0.1:%d (instance %s)",
                    __version__, home, port, state.instance_id)
        try:
            asyncio.run(_serve_all(servers))
        finally:
            service.scanner.stop_scanner()
            _clear_daemon_info(home)
        return 0
    finally:
        lock.release()


async def _serve_all(servers: list[uvicorn.Server]) -> None:
    await asyncio.gather(*(server.serve() for server in servers))
