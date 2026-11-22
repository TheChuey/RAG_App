"""Command line for RAG-Memory.

    python -m rag_memory.launcher serve  [--home H] [--port P] [--no-scan]   run in this console
    python -m rag_memory.launcher start  [--home H] [--port P]               start detached, wait for health
    python -m rag_memory.launcher stop   [--home H] [--port P]
    python -m rag_memory.launcher status [--home H] [--port P]
    python -m rag_memory.launcher check  [--home H]                          validate an implementation (JSON)
    python -m rag_memory.launcher mcp-stdio [--home H] [--scan]              MCP over stdio (no daemon running)
    python -m rag_memory.launcher token create|list|revoke ...               remote-access tokens (optional module)

``--home`` defaults to this install folder; ``--port`` to the manifest's default_port.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import httpx

from rag_memory import __version__, runtime
from rag_memory.logic_ragMemory import INSTALL_ROOT


def _home(args) -> Path:
    return Path(args.home or INSTALL_ROOT).expanduser().resolve()


def _port(args) -> int:
    return int(args.port or runtime.default_port(INSTALL_ROOT))


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def cmd_serve(args) -> int:
    from rag_memory import daemon

    return daemon.run(_home(args), _port(args), scan=not args.no_scan)


def cmd_start(args) -> int:
    home, port = _home(args), _port(args)
    url = runtime.local_url(port)
    expected = runtime.instance_id(home)
    info = runtime.health(url)
    if info:
        if info.get("instance_id") != expected:
            print(f"Port {port} is serving a different home ({info.get('home')}); not starting.", file=sys.stderr)
            return 2
        _print({"running": True, "already_running": True, **info})
        return 0
    if runtime.HomeLock(home).is_held_elsewhere():
        existing = runtime.daemon_info(home)
        print(f"Another process owns {home} (pid {existing.get('pid', '?')}, port {existing.get('port', '?')}).",
              file=sys.stderr)
        return 2
    extra = ["--no-scan"] if args.no_scan else []
    pid = runtime.spawn_detached(INSTALL_ROOT, home, port, extra_args=extra)
    info = runtime.wait_healthy(url, timeout=args.timeout, expect_instance=expected)
    if not info:
        print(f"Started pid {pid} but it did not become healthy; see {runtime.data_dir(home) / 'logs' / 'daemon.log'}",
              file=sys.stderr)
        return 1
    _print({"running": True, "started_pid": pid, **info})
    return 0


def cmd_stop(args) -> int:
    home, port = _home(args), _port(args)
    url = runtime.local_url(port)
    info = runtime.health(url)
    if not info:
        _print({"running": False})
        return 0
    if info.get("instance_id") != runtime.instance_id(home, create=False):
        print(f"Port {port} is serving a different home ({info.get('home')}); not stopping it.", file=sys.stderr)
        return 2
    httpx.post(f"{url}/api/rag/shutdown", timeout=5)
    _print({"stopping": True, "pid": info.get("pid")})
    return 0


def cmd_status(args) -> int:
    home, port = _home(args), _port(args)
    info = runtime.health(runtime.local_url(port))
    status = {
        "home": str(home),
        "port": port,
        "running": bool(info),
        "instance_id": runtime.instance_id(home, create=False),
        "health": info,
        "last_daemon": runtime.daemon_info(home),
    }
    if info and info.get("instance_id") != status["instance_id"]:
        status["warning"] = f"Port {port} is serving a different home: {info.get('home')}"
    try:
        from rag_memory import remote_access

        status["remote_access"] = remote_access.load_config(home)
        warnings = remote_access.tunnel_warnings(port)
        if warnings:
            status["tunnel_warnings"] = warnings
    except ImportError:
        pass
    _print(status)
    return 0


def validate(folder: str | Path, home: str | Path | None = None) -> dict:
    """Checks that an implementation folder can be started (used by ``check`` and the GUI)."""
    folder = Path(folder).expanduser()
    home = Path(home or folder).expanduser()
    result: dict = {"folder": str(folder), "home": str(home), "problems": [], "warnings": []}
    try:
        manifest = runtime.read_manifest(folder)
        result["manifest"] = manifest
    except (FileNotFoundError, ValueError) as exc:
        result["problems"].append(str(exc))
        manifest = {}
    module = str(manifest.get("launch_module") or "rag_memory.launcher")
    package_dir = folder / module.split(".")[0]
    if manifest and not package_dir.is_dir():
        result["problems"].append(f"Launch package {package_dir} is missing.")
    for dependency in ("chromadb", "ollama", "fastapi", "uvicorn", "mcp", "httpx"):
        if importlib.util.find_spec(dependency) is None:
            result["problems"].append(f"Python package '{dependency}' is not installed for {sys.executable}.")
    try:
        runtime.data_dir(home).mkdir(parents=True, exist_ok=True)
        probe = runtime.data_dir(home) / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        result["problems"].append(f"Home is not writable: {exc}")
    result["instance_id"] = runtime.instance_id(home, create=not result["problems"])
    result["config_present"] = (home / "rag_config.json").is_file()
    result["running"] = runtime.HomeLock(home).is_held_elsewhere()
    result["last_daemon"] = runtime.daemon_info(home)
    try:
        import ollama

        model = os.environ.get("RAG_EMBEDDING_MODEL", "nomic-embed-text:latest")
        names = {
            getattr(item, "model", None) or (item.get("model") if isinstance(item, dict) else None)
            for item in ollama.list().models
        }
        if model not in names:
            result["warnings"].append(f"Embedding model '{model}' is not pulled in Ollama (ollama pull {model}).")
    except Exception as exc:  # Ollama down is a warning, not a blocker.
        result["warnings"].append(f"Ollama is not reachable: {exc}")
    result["ok"] = not result["problems"]
    return result


def cmd_check(args) -> int:
    folder = Path(args.folder or INSTALL_ROOT)
    result = validate(folder, args.home or folder)
    _print(result)
    return 0 if result["ok"] else 1


def cmd_mcp_stdio(args) -> int:
    from rag_memory import api_ragMemory
    from rag_memory.logic_ragMemory import create_rag_memory
    from rag_memory.mcp_ragMemory import build_mcp

    home = _home(args)
    lock = runtime.HomeLock(home)
    if not lock.acquire():
        existing = runtime.daemon_info(home)
        print(
            f"A RAG-Memory daemon owns {home} (port {existing.get('port', '?')}). Connect your MCP client to "
            f"http://127.0.0.1:{existing.get('port', runtime.DEFAULT_PORT)}/mcp instead.",
            file=sys.stderr,
        )
        return 2
    try:
        service = create_rag_memory(home)
        api_ragMemory.bind_service(service)
        if args.scan:
            service.start_document_scanner()
        build_mcp().run()
        return 0
    finally:
        lock.release()


def cmd_token(args) -> int:
    try:
        from rag_memory import remote_access
    except ImportError:
        print("The remote_access module is not installed.", file=sys.stderr)
        return 2
    return remote_access.cli(args, _home(args))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_memory.launcher", description=f"RAG-Memory {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, port=True):
        p.add_argument("--home", help="Folder holding rag_config.json and data/ (default: this install folder).")
        if port:
            p.add_argument("--port", type=int, help="Local port (default: manifest default_port, 8765).")
        return p

    p = common(sub.add_parser("serve", help="Run the daemon in this console."))
    p.add_argument("--no-scan", action="store_true", help="Do not run the automatic background scanner.")
    p.set_defaults(func=cmd_serve)

    p = common(sub.add_parser("start", help="Start the daemon detached and wait until it is healthy."))
    p.add_argument("--no-scan", action="store_true")
    p.add_argument("--timeout", type=float, default=45.0)
    p.set_defaults(func=cmd_start)

    common(sub.add_parser("stop", help="Stop the daemon.")).set_defaults(func=cmd_stop)
    common(sub.add_parser("status", help="Show daemon status as JSON.")).set_defaults(func=cmd_status)

    p = common(sub.add_parser("check", help="Validate an implementation folder (JSON)."), port=False)
    p.add_argument("--folder", help="Implementation folder (default: this install folder).")
    p.set_defaults(func=cmd_check)

    p = common(sub.add_parser("mcp-stdio", help="Serve MCP over stdio (only when no daemon owns the home)."),
               port=False)
    p.add_argument("--scan", action="store_true", help="Also run the background scanner.")
    p.set_defaults(func=cmd_mcp_stdio)

    p = common(sub.add_parser("token", help="Manage remote-access tokens (optional module)."), port=False)
    p.add_argument("action", choices=["create", "list", "revoke"])
    p.add_argument("--name", default="")
    p.add_argument("--scope", choices=["read", "write", "admin"], default="read")
    p.set_defaults(func=cmd_token)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
