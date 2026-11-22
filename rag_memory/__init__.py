"""RAG-Memory: a standalone knowledge-base service.

Named knowledge sources (a name plus a folder) are scanned in the background, chunked,
embedded with Ollama and stored in ChromaDB. One daemon process per home serves the
same ``RagMemoryService`` over REST (``/api/rag/*``), MCP (``/mcp``) and ``/health``.

    python -m rag_memory.launcher serve --home C:\\Rag-memory
"""

__version__ = "1.0.0"
API_VERSION = "rag-memory/1"
