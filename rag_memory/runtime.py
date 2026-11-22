"""Process plumbing shared by the daemon, the launcher and the manager GUI.

* ``read_manifest``: an implementation folder's ``ragmemory.json``.
* ``instance_id``: the stable identity of a home (``data/instance.json``), used by every
  client to make sure it talks to the knowledge base it expects.
* ``HomeLock``: an OS-level exclusive lock on ``data/daemon.lock``; exactly one process
  (daemon or stdio MCP server) may own a home at a time.
* ``health`` / ``wait_healthy`` / ``spawn_detached``: connect to or launch a daemon
  without tying its lifetime to the caller.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_PORT = 8765
MANIFEST_NAME = "ragmemory.json"
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_manifest(folder: str | Path) -> dict[str, Any]:
    """The implementation manifest; raises ``FileNotFoundError`` / ``ValueError``."""
    path = Path(folder) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No {MANIFEST_NAME} in {folder}; this folder is not a RAG-Memory implementation.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} must hold a JSON object.")
    return manifest


def default_port(folder: str | Path) -> int:
    try:
        return int(read_manifest(folder).get("default_port") or DEFAULT_PORT)
    except (FileNotFoundError, ValueError, TypeError):
        return DEFAULT_PORT


def data_dir(home: str | Path) -> Path:
    return Path(home) / "data"


def instance_id(home: str | Path, create: bool = True) -> str:
    """The home's stable id, created on first use (``data/instance.json``)."""
    path = data_dir(home) / "instance.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("instance_id", "")
        if value:
            return str(value)
    except (OSError, ValueError, AttributeError):
        pass
    if not create:
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    value = uuid.uuid4().hex
    path.write_text(json.dumps({"instance_id": value, "created_at": now_iso()}, indent=2) + "\n", encoding="utf-8")
    return value


def daemon_info(home: str | Path) -> dict[str, Any]:
    """What the running (or last) daemon wrote about itself, or ``{}``."""
    try:
        return json.loads((data_dir(home) / "daemon.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class FileLock:
    """Exclusive, non-blocking OS lock on one file, held for the process lifetime.

    The OS releases it if the process dies, so a crash never leaves a stale lock.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def is_held_elsewhere(self) -> bool:
        """True when another process owns the lock (this process does not)."""
        if self._handle is not None:
            return False
        if self.acquire():
            self.release()
            return False
        return True

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._handle.seek(0)
                try:
                    msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            self._handle.close()
        finally:
            self._handle = None


class HomeLock(FileLock):
    """The lock on ``<home>/data/daemon.lock``: exactly one process may own a home."""

    def __init__(self, home: str | Path, name: str = "daemon.lock"):
        super().__init__(data_dir(home) / name)


def pid_alive(pid: int) -> bool:
    """Whether a process with this id is still running (no extra dependencies)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def local_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def health(base_url: str, timeout: float = 2.0, token: str = "") -> dict[str, Any] | None:
    """The daemon's ``/health`` document, or ``None`` when nothing healthy answers."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=timeout, headers=headers)
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("status") == "ok" else None


def wait_healthy(base_url: str, timeout: float = 45.0, expect_instance: str = "") -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = health(base_url, timeout=2.0)
        if info and (not expect_instance or info.get("instance_id") == expect_instance):
            return info
        time.sleep(0.5)
    return None


def spawn_detached(
    folder: str | Path,
    home: str | Path,
    port: int,
    python: str = "",
    extra_args: list[str] | None = None,
) -> int:
    """Start ``python -m <launch module> serve`` for an implementation, detached from the caller.

    The daemon keeps running when the caller (GUI, Novous, a terminal) exits. Output goes
    to ``<home>/data/logs/daemon.log``. Returns the child PID.
    """
    folder = Path(folder)
    manifest = read_manifest(folder)
    module = str(manifest.get("launch_module") or "rag_memory.launcher")
    interpreter = python or _console_python()
    command = [interpreter, "-m", module, "serve", "--home", str(home), "--port", str(port), *(extra_args or [])]
    log_dir = data_dir(home) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "daemon.log", "ab")
    log.write(f"\n=== {now_iso()} launching: {' '.join(command)}\n".encode("utf-8"))
    log.flush()
    kwargs: dict[str, Any] = {
        "cwd": str(folder),
        "stdin": subprocess.DEVNULL,
        "stdout": log,
        "stderr": subprocess.STDOUT,
        "close_fds": True,
    }
    env = dict(os.environ)
    env.pop("RAG_HOME", None)
    env["PYTHONUNBUFFERED"] = "1"
    kwargs["env"] = env
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:
            process = subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kwargs)
        except OSError:
            # The caller's job object forbids breakaway; still detach from its console.
            process = subprocess.Popen(command, creationflags=flags, **kwargs)
    else:
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
    log.close()
    return process.pid


def _console_python() -> str:
    """``python.exe`` next to the running interpreter (``pythonw.exe`` has no stdout to log)."""
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        candidate = executable.with_name("python.exe")
        if candidate.exists():
            return str(candidate)
    return str(executable)
