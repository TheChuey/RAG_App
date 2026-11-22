"""Optional remote access: use this computer's RAG-Memory from another computer through a private tunnel.

Off by default. Deleting this file leaves RAG-Memory strictly local.

How it works
------------
When ``<home>/remote_access.json`` says ``"enabled": true`` and at least one token exists,
the daemon also serves the **same app** on a second port, ``remote_port`` (default 8775,
bound to 127.0.0.1). A private tunnel (Tailscale or Cloudflare) points at that port only.

* Requests on the main port (8765: Novous, the manager, local MCP clients) are unchanged
  and need no token.
* Every request on the remote port needs ``Authorization: Bearer <token>``. The guard
  decides by **the port a request arrived on**, never by client IP or forwarded headers,
  because tunnel traffic also arrives from localhost.
* Token scopes:
  - ``read``: health, list, read, search, scan status.
  - ``write``: everything in read, plus add text and scan controls.
  - ``admin``: everything allowed remotely, including sources and deletions.
* Never allowed remotely: ``shutdown`` and ``open-folder``.
* MCP on the remote port lists and runs only the tools the token's scope allows.
* ``data/logs/access.log`` records time, token name, method, path and status, but no
  query text.

Setup
-----
1. Create a token (it is shown once; only a salted hash is stored in data/access_tokens.json)::

       python -m rag_memory.launcher token create --name laptop --scope read

2. Write ``C:\\Rag-memory\\remote_access.json`` (gitignored)::

       {"enabled": true, "remote_port": 8775, "public_hostnames": ["home-pc.your-tailnet.ts.net"]}

3. Restart the daemon (``launcher stop`` then ``launcher start``).
4. Open the tunnel to port **8775**, never to 8765:

   * Tailscale (recommended)::

         tailscale serve --bg --https=443 http://127.0.0.1:8775

     This is private HTTPS, reachable only from your own Tailscale devices.
   * Cloudflare Tunnel: point the ``cloudflared`` ingress at ``http://127.0.0.1:8775`` and
     protect the hostname with Cloudflare Access.

5. On the remote computer:

   * In the RAG-Memory Manager: Add remote…, then the URL ``https://home-pc.your-tailnet.ts.net``
     and the token.
   * For Novous: set ``NOVOUS_RAG_URL`` and ``NOVOUS_RAG_TOKEN``, or mark the remote entry
     active in the manager. In ``mcp_servers.json`` use
     ``"headers": {"Authorization": "Bearer keyring:RagMemory:<entry token_ref>"}``.
   * For Claude Code::

         claude mcp add --transport http rag https://home-pc.your-tailnet.ts.net/mcp --header "Authorization: Bearer <token>"

Manage tokens with ``launcher token list`` and ``launcher token revoke --name laptop``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn

from rag_memory import runtime

CONFIG_NAME = "remote_access.json"
TOKENS_NAME = "access_tokens.json"
DEFAULT_REMOTE_PORT = 8775
SCOPES = {"read": 1, "write": 2, "admin": 3}
TOKEN_PREFIX = "rmk"
LOGGER = logging.getLogger("rag_memory.remote_access")

# Always refused on the remote port, whatever the token.
BLOCKED = (("POST", "/api/rag/shutdown"),)
BLOCKED_SUFFIXES = ("/open-folder",)


# --- configuration and tokens ---------------------------------------------------------

def load_config(home: str | Path) -> dict[str, Any]:
    try:
        data = json.loads((Path(home) / CONFIG_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    hostnames = data.get("public_hostnames") or []
    return {
        "enabled": bool(data.get("enabled", False)),
        "remote_port": int(data.get("remote_port") or DEFAULT_REMOTE_PORT),
        "public_hostnames": [str(item) for item in hostnames if str(item).strip()],
    }


def allowed_hosts(config: dict[str, Any] | None) -> list[str]:
    """Host headers MCP accepts besides localhost (the tunnel's public hostnames)."""
    if not config or not config.get("enabled"):
        return []
    hosts = []
    for name in config.get("public_hostnames", []):
        hosts += [name, f"{name}:*"]
    return hosts


class TokenStore:
    _lock = threading.Lock()

    def __init__(self, home: str | Path):
        self.path = runtime.data_dir(home) / TOKENS_NAME
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    def _load(self) -> list[dict[str, Any]]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return []
        if self._cache and self._cache[0] == mtime:
            return self._cache[1]
        try:
            tokens = json.loads(self.path.read_text(encoding="utf-8")).get("tokens", [])
        except (OSError, ValueError, AttributeError):
            tokens = []
        self._cache = (mtime, tokens)
        return tokens

    def _save(self, tokens: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"tokens": tokens}, handle, indent=2)
            handle.write("\n")
        os.replace(temp, self.path)
        self._cache = None

    @staticmethod
    def _hash(salt: str, secret: str) -> str:
        return hashlib.sha256(f"{salt}:{secret}".encode("utf-8")).hexdigest()

    def create(self, name: str, scope: str) -> str:
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {', '.join(SCOPES)}.")
        name = name.strip()
        if not name:
            raise ValueError("A token name is required (for example the remote computer's name).")
        with self._lock:
            tokens = self._load()
            if any(item["name"] == name and not item.get("revoked") for item in tokens):
                raise ValueError(f"An active token named '{name}' exists; revoke it first.")
            token_id, secret, salt = secrets.token_hex(4), secrets.token_urlsafe(32), secrets.token_hex(16)
            tokens = tokens + [{
                "id": token_id, "name": name, "scope": scope, "salt": salt,
                "hash": self._hash(salt, secret), "created_at": runtime.now_iso(), "revoked": False,
            }]
            self._save(tokens)
        return f"{TOKEN_PREFIX}_{token_id}_{secret}"

    def revoke(self, name_or_id: str) -> int:
        with self._lock:
            tokens = [dict(item) for item in self._load()]
            count = 0
            for item in tokens:
                if name_or_id in (item["name"], item["id"]) and not item.get("revoked"):
                    item["revoked"], item["revoked_at"] = True, runtime.now_iso()
                    count += 1
            if count:
                self._save(tokens)
            return count

    def listing(self) -> list[dict[str, Any]]:
        return [{key: item.get(key) for key in ("id", "name", "scope", "created_at", "revoked")}
                for item in self._load()]

    def active_count(self) -> int:
        return sum(1 for item in self._load() if not item.get("revoked"))

    def verify(self, presented: str) -> dict[str, Any] | None:
        """The token record for a presented token, or None (constant-time hash compare)."""
        parts = presented.split("_", 2)
        if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
            return None
        for item in self._load():
            if item["id"] == parts[1] and not item.get("revoked"):
                if hmac.compare_digest(item["hash"], self._hash(item["salt"], parts[2])):
                    return item
        return None


# --- request guard --------------------------------------------------------------------

def required_scope(method: str, path: str) -> str | None:
    """Minimum scope for a REST route on the remote port; None when it is never allowed."""
    method = method.upper()
    if (method, path) in BLOCKED or path.endswith(BLOCKED_SUFFIXES):
        return None
    if method == "GET" or (method == "POST" and path == "/api/rag/search"):
        return "read"
    if (method == "POST" and path in {"/api/rag/documents", "/api/rag/reindex"}) or path.startswith("/api/rag/scan/"):
        return "write"
    return "admin"


async def _respond(send, status: int, detail: str, extra_headers: list[tuple[bytes, bytes]] | None = None) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
               (b"x-rag-error", b"PermissionError"), *(extra_headers or [])]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class RemoteGuard:
    """ASGI middleware: leaves the main port alone; authenticates and scopes the remote port."""

    def __init__(self, app, port: int, tokens: TokenStore, access_log: logging.Logger):
        self.app = app
        self.port = port
        self.tokens = tokens
        self.access_log = access_log

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (scope.get("server") or ("", 0))[1] != self.port:
            if scope["type"] == "http" and scope.get("path", "").startswith("/_remote/"):
                await _respond(send, 404, "Not found.")
                return
            await self.app(scope, receive, send)
            return
        method, path = scope.get("method", "GET"), scope.get("path", "")
        status_holder = {"status": 0}

        async def logged_send(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
            await send(message)

        token = None
        headers = dict((key.lower(), value) for key, value in scope.get("headers", []))
        auth = headers.get(b"authorization", b"").decode("latin-1")
        if auth.lower().startswith("bearer "):
            token = self.tokens.verify(auth[7:].strip())
        try:
            if token is None:
                await _respond(logged_send, 401, "A valid access token is required.",
                               [(b"www-authenticate", b'Bearer realm="rag-memory"')])
                return
            level = SCOPES.get(token.get("scope", ""), 0)
            if path == "/mcp" or path.startswith("/mcp/"):
                target = f"/_remote/mcp/{token['scope']}"
                scoped = {**scope, "path": target, "raw_path": target.encode("ascii")}
                await self.app(scoped, receive, logged_send)
                return
            if path == "/health":
                await self.app(scope, receive, logged_send)
                return
            needed = required_scope(method, path)
            if needed is None:
                await _respond(logged_send, 403, "This action is not available remotely.")
                return
            if level < SCOPES[needed]:
                await _respond(logged_send, 403, f"This token's scope ({token['scope']}) cannot do that; needs {needed}.")
                return
            await self.app(scope, receive, logged_send)
        finally:
            self.access_log.info("%s %s %s %s", token["name"] if token else "-", method, path, status_holder["status"])


def _access_logger(home: Path) -> logging.Logger:
    logger = logging.getLogger(f"rag_memory.access.{runtime.instance_id(home)}")
    if not logger.handlers:
        log_dir = runtime.data_dir(home) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_dir / "access.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def install(app, home: str | Path, state, config: dict[str, Any] | None = None):
    """Called by the daemon. Returns the remote uvicorn server, or None when remote access is off."""
    from rag_memory.mcp_ragMemory import TOOL_SCOPES, build_mcp

    home = Path(home)
    config = config or load_config(home)
    tokens = TokenStore(home)
    if not config["enabled"]:
        state.remote = {"enabled": False}
        return None
    if tokens.active_count() == 0:
        LOGGER.warning("remote_access.json enables remote access but no token exists; the remote port stays closed. "
                       "Create one with: python -m rag_memory.launcher token create --name <device> --scope read")
        state.remote = {"enabled": False, "reason": "no active tokens"}
        return None
    port = config["remote_port"]
    if port == state.port:
        raise ValueError("remote_port must differ from the main port.")

    # One MCP endpoint per scope, listing only the tools that scope may call.
    hosts = allowed_hosts(config)
    scoped_servers = []
    for scope_name, level in SCOPES.items():
        names = {name for name, needed in TOOL_SCOPES.items() if SCOPES[needed] <= level}
        server = build_mcp(hosts, names, path=f"/_remote/mcp/{scope_name}")
        app.router.routes.extend(server.streamable_http_app().routes)
        scoped_servers.append(server)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app_):
        async with original_lifespan(app_):
            async with AsyncExitStack() as stack:
                for server in scoped_servers:
                    await stack.enter_async_context(server.session_manager.run())
                yield

    app.router.lifespan_context = lifespan
    app.add_middleware(RemoteGuard, port=port, tokens=tokens, access_log=_access_logger(home))
    state.remote = {"enabled": True, "port": port, "active_tokens": tokens.active_count(),
                    "public_hostnames": config["public_hostnames"]}
    LOGGER.info("Remote access on 127.0.0.1:%d (token required); point your private tunnel here.", port)
    return uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="info"))


def tunnel_warnings(main_port: int) -> list[str]:
    """Warn when a Tailscale serve/funnel rule exposes the token-free main port."""
    if not shutil.which("tailscale"):
        return []
    try:
        result = subprocess.run(["tailscale", "serve", "status", "--json"], capture_output=True, text=True, timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    if f":{main_port}" in (result.stdout or ""):
        return [f"A Tailscale serve rule points at port {main_port}, which has no token check. "
                f"Point the tunnel at the remote_access port instead."]
    return []


# --- CLI (python -m rag_memory.launcher token ...) ----------------------------------

def cli(args, home: Path) -> int:
    store = TokenStore(home)
    if args.action == "create":
        try:
            token = store.create(args.name, args.scope)
        except ValueError as exc:
            print(str(exc))
            return 2
        print(f"Token for '{args.name}' (scope {args.scope}). It is shown only once; store it in the remote "
              f"computer's RAG-Memory Manager or as NOVOUS_RAG_TOKEN:\n\n    {token}\n")
        if not load_config(home)["enabled"]:
            print(f"Remote access is still off: set \"enabled\": true in {home / CONFIG_NAME} and restart the daemon.")
        return 0
    if args.action == "revoke":
        if not args.name:
            print("Pass --name <token name or id>.")
            return 2
        count = store.revoke(args.name)
        print(f"Revoked {count} token(s)." + (" Takes effect immediately." if count else ""))
        return 0 if count else 1
    print(json.dumps(store.listing(), indent=2))
    return 0
