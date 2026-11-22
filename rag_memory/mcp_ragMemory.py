"""MCP doorway: the knowledge base as MCP tools.

The daemon serves these tools over streamable HTTP at ``http://127.0.0.1:<port>/mcp``
(preferred: one process owns the indexes). ``python -m rag_memory.launcher mcp-stdio``
serves them over stdio for clients that can only launch a command; it refuses to run
while a daemon owns the same home, so ChromaDB never has two writers.

Every tool calls the same RagMemoryService the REST routes use (``api_ragMemory``).
``build_mcp`` makes a fresh FastMCP server per app (its HTTP session manager can only
run once per instance).
"""

import json
from typing import Callable

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from rag_memory.api_ragMemory import get_service

INSTRUCTIONS = (
    "Personal knowledge base (RAG). Call list_knowledge_sources first to find a source ID, "
    "then search_knowledge for passages; read_document returns a whole indexed document."
)

# Tool name -> minimum scope a remote token needs (used by remote_access, if enabled).
TOOL_SCOPES = {
    "list_knowledge_sources": "read",
    "search_knowledge": "read",
    "list_documents": "read",
    "read_document": "read",
    "scan_status": "read",
    "add_text": "write",
    "reindex_source": "write",
    "add_source": "admin",
}


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def list_knowledge_sources() -> str:
    """List knowledge sources: exact names, IDs, status and indexed document/chunk counts. Call this first to find a source ID."""
    return _json([
        {
            "name": base["name"],
            "id": str(base["id"]),
            "status": "active" if base.get("active", True) else "archived",
            "selected": bool(base.get("selected")),
            "folder": base.get("path"),
            "folder_available": bool(base.get("exists")),
            "indexed_documents": int(base.get("documents", 0)),
            "chunks": int(base.get("chunks", 0)),
        }
        for base in get_service().list_rag_bases()
    ])


def search_knowledge(query: str, top_k: int = 5, source_id: str = "") -> str:
    """Find the passages most relevant to a question in one knowledge source (default: the selected one)."""
    return _json(get_service().search_knowledge_base(query, top_k, "", source_id or None))


def list_documents(source_id: str = "") -> str:
    """List indexed document paths and chunk counts in a source (metadata only)."""
    return _json(get_service().list_documents(source_id or None))


def read_document(path: str, source_id: str = "") -> str:
    """Read the full indexed text of one document; pass a path exactly as list_documents shows it."""
    document = get_service().get_document(path, source_id or None)
    return _json({
        "path": document["path"],
        "chunks": len(document["chunks_data"]),
        "content": "\n\n".join(chunk["content"] for chunk in document["chunks_data"]),
    })


def add_text(title: str, text: str, source_id: str = "") -> str:
    """Embed a piece of text into a source as the document 'manual:<title>' (replaces one with the same title)."""
    return _json(get_service().add_text_document(title, text, source_id or None))


def add_source(name: str, folder: str) -> str:
    """Register a named knowledge source for an absolute folder path; index it with reindex_source."""
    return _json(get_service().add_rag_base(name, folder))


def reindex_source(source_id: str = "", force: bool = False) -> str:
    """Start background indexing of a source's folder; follow progress with scan_status."""
    return _json(get_service().start_rag_scan(source_id or None, force=force))


def scan_status() -> str:
    """Report the current or last indexing job: status, progress and errors."""
    return _json(get_service().get_rag_scan_job())


TOOLS: dict[str, Callable[..., str]] = {
    func.__name__: func
    for func in (
        list_knowledge_sources,
        search_knowledge,
        list_documents,
        read_document,
        add_text,
        add_source,
        reindex_source,
        scan_status,
    )
}


def build_mcp(
    extra_allowed_hosts: list[str] | None = None,
    tool_names: set[str] | None = None,
    path: str = "/mcp",
) -> FastMCP:
    """A fresh FastMCP server with the RAG tools (all, or only ``tool_names``), served at ``path``.

    DNS-rebinding protection stays on: only localhost Host headers are accepted, plus
    ``extra_allowed_hosts`` (for example a private tunnel hostname from remote_access).
    """
    allowed_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", *(extra_allowed_hosts or [])]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=[
            "http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*",
            *(f"https://{host.split(':')[0]}" for host in extra_allowed_hosts or []),
        ],
    )
    server = FastMCP(
        "ragMemory",
        instructions=INSTRUCTIONS,
        stateless_http=True,
        json_response=True,
        transport_security=security,
        streamable_http_path=path,
    )
    for name, func in TOOLS.items():
        if tool_names is None or name in tool_names:
            server.add_tool(func, name=name)
    return server
