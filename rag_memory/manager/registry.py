"""Registry of RAG-Memory implementations: ``%APPDATA%\\RagMemory\\implementations.json``.

The registry lives outside every implementation, so no implementation owns it. It records
where each implementation lives and how to reach it, never knowledge data or tokens:

    {"active": "primary", "implementations": [
      {"id": "primary", "name": "Rag-memory", "kind": "local", "path": "C:\\\\Rag-memory",
       "port": 8765, "python": "", "instance_id": "..."},
      {"id": "home-pc", "name": "Home PC", "kind": "remote", "url": "https://...", "token_ref": "home-pc",
       "instance_id": "..."}]}

* ``kind: local``: started and stopped from here; its home (data + config) is ``path``.
* ``kind: remote``: only connected to (a daemon on another computer, reached through a
  private tunnel). Its token lives in Windows Credential Manager under ``token_ref``.

Novous reads this same file to find the active implementation, so the format is kept small.
Set ``RAG_MEMORY_REGISTRY`` to use another file (tests do).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from rag_memory import runtime

REGISTRY_ENV = "RAG_MEMORY_REGISTRY"
KEYRING_SERVICE = "RagMemory"
_LOCK = threading.RLock()


def registry_path() -> Path:
    override = os.environ.get(REGISTRY_ENV)
    if override:
        return Path(override)
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "RagMemory" / "implementations.json"


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "implementation"


def entry_url(entry: dict[str, Any]) -> str:
    if entry.get("kind") == "remote":
        return str(entry.get("url", "")).rstrip("/")
    return runtime.local_url(int(entry.get("port") or runtime.DEFAULT_PORT))


def entry_home(entry: dict[str, Any]) -> str:
    return str(entry.get("home") or entry.get("path") or "")


def get_token(entry: dict[str, Any]) -> str:
    ref = entry.get("token_ref")
    if not ref:
        return ""
    try:
        import keyring

        return keyring.get_password(KEYRING_SERVICE, ref) or ""
    except Exception:
        return ""


def set_token(ref: str, token: str) -> None:
    import keyring

    if token:
        keyring.set_password(KEYRING_SERVICE, ref, token)
    else:
        try:
            keyring.delete_password(KEYRING_SERVICE, ref)
        except Exception:
            pass


class Registry:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else registry_path()
        self.data: dict[str, Any] = {"active": "", "implementations": []}
        self.load()

    # --- persistence ------------------------------------------------------------------
    def load(self) -> None:
        with _LOCK:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            items = data.get("implementations")
            self.data = {
                "active": str(data.get("active") or ""),
                "implementations": [item for item in items if isinstance(item, dict)] if isinstance(items, list) else [],
            }

    def save(self) -> None:
        with _LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(self.data, handle, indent=2)
                    handle.write("\n")
                os.replace(temp, self.path)
            except Exception:
                Path(temp).unlink(missing_ok=True)
                raise

    # --- queries ----------------------------------------------------------------------
    @property
    def implementations(self) -> list[dict[str, Any]]:
        return self.data["implementations"]

    @property
    def active_id(self) -> str:
        return self.data["active"]

    def get(self, impl_id: str) -> dict[str, Any]:
        for entry in self.implementations:
            if entry.get("id") == impl_id:
                return entry
        raise KeyError(f"No implementation '{impl_id}' in the registry.")

    def active(self) -> dict[str, Any] | None:
        try:
            return self.get(self.active_id)
        except KeyError:
            return None

    # --- changes ----------------------------------------------------------------------
    def _check(self, entry: dict[str, Any], replacing: str = "") -> None:
        others = [item for item in self.implementations if item.get("id") != replacing]
        if not str(entry.get("name", "")).strip():
            raise ValueError("A name is required.")
        if entry.get("kind") == "remote":
            url = str(entry.get("url", "")).strip()
            if not url.startswith(("http://", "https://")):
                raise ValueError("A remote implementation needs an http(s):// URL.")
            return
        path = str(entry.get("path", "")).strip()
        if not path or not Path(path).is_absolute():
            raise ValueError("A local implementation needs an absolute folder path.")
        port = int(entry.get("port") or 0)
        if not 1024 <= port <= 65535:
            raise ValueError("Port must be between 1024 and 65535.")
        for item in others:
            if item.get("kind", "local") == "local":
                if int(item.get("port") or 0) == port:
                    raise ValueError(f"Port {port} is already used by '{item.get('name')}'.")
                if Path(entry_home(item)).resolve() == Path(entry.get("home") or path).resolve():
                    raise ValueError(f"'{item.get('name')}' already uses that folder as its home.")

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            entry = {key: value for key, value in entry.items() if value is not None}
            entry.setdefault("kind", "local")
            if entry["kind"] == "local":
                entry["path"] = str(Path(entry["path"]).expanduser())
                entry.setdefault("port", self.next_free_port(runtime.default_port(entry["path"])))
                entry["port"] = int(entry["port"])
                entry.setdefault("python", "")
            self._check(entry)
            base = _slug(entry.get("id") or entry["name"])
            taken = {item.get("id") for item in self.implementations}
            impl_id, number = base, 2
            while impl_id in taken:
                impl_id, number = f"{base}-{number}", number + 1
            entry["id"] = impl_id
            entry.setdefault("instance_id", "")
            self.implementations.append(entry)
            if not self.active_id:
                self.data["active"] = impl_id
            self.save()
            return entry

    def update(self, impl_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        with _LOCK:
            current = self.get(impl_id)
            merged = {**current, **changes, "id": impl_id}
            if merged.get("kind", "local") == "local":
                merged["port"] = int(merged.get("port") or 0)
            self._check(merged, replacing=impl_id)
            moved = (
                merged.get("kind", "local") == "local"
                and Path(entry_home(merged)).resolve() != Path(entry_home(current) or ".").resolve()
            ) or (merged.get("kind") == "remote" and merged.get("url") != current.get("url"))
            if moved:
                merged["instance_id"] = ""  # A different home is a different knowledge base.
            current.clear()
            current.update(merged)
            self.save()
            return current

    def remove(self, impl_id: str) -> dict[str, Any]:
        """Forget an implementation. Its folder and data are never touched."""
        with _LOCK:
            entry = self.get(impl_id)
            self.implementations.remove(entry)
            if self.active_id == impl_id:
                self.data["active"] = self.implementations[0]["id"] if self.implementations else ""
            self.save()
            return entry

    def set_active(self, impl_id: str) -> None:
        with _LOCK:
            self.get(impl_id)
            self.data["active"] = impl_id
            self.save()

    def remember_instance(self, impl_id: str, instance_id: str) -> None:
        with _LOCK:
            entry = self.get(impl_id)
            if instance_id and entry.get("instance_id") != instance_id:
                entry["instance_id"] = instance_id
                self.save()

    def next_free_port(self, start: int = runtime.DEFAULT_PORT) -> int:
        used = {int(item.get("port") or 0) for item in self.implementations if item.get("kind", "local") == "local"}
        port = start
        while port in used:
            port += 1
        return port

    def seed_default(self, install_root: Path) -> None:
        """First run: register the implementation this manager ships with."""
        if self.implementations:
            return
        try:
            manifest = runtime.read_manifest(install_root)
        except (FileNotFoundError, ValueError):
            manifest = {}
        self.add({
            "id": "primary",
            "name": str(manifest.get("name") or "Rag-memory"),
            "kind": "local",
            "path": str(install_root),
            "port": int(manifest.get("default_port") or runtime.DEFAULT_PORT),
            "python": "",
            "instance_id": runtime.instance_id(install_root, create=False),
        })


def check_identity(entry: dict[str, Any], health: dict[str, Any] | None) -> str:
    """Empty when ``health`` belongs to ``entry``; otherwise a human-readable mismatch."""
    if not health:
        return ""
    expected = entry.get("instance_id") or ""
    if expected and health.get("instance_id") != expected:
        return (f"identity mismatch: {entry_url(entry)} is serving instance {health.get('instance_id')} "
                f"({health.get('home')}), not {expected}")
    if not expected and entry.get("kind", "local") == "local":
        home = entry_home(entry)
        try:
            if Path(str(health.get("home", ""))).resolve() != Path(home).resolve():
                return f"home mismatch: port {entry.get('port')} is serving {health.get('home')}, not {home}"
        except OSError:
            return ""
    return ""
