"""Shared service objects for the engine tests: one RagMemoryService on a throwaway home.

Tests patch its paths (``CONFIG_PATH``, ``DATA_DIR``, ``DATABASE_PATH``) per test, exactly
as they did when the module-level service lived inside ``logic_ragMemory``.
"""

import tempfile

from rag_memory import logic_ragMemory

HOME = tempfile.mkdtemp(prefix="rag-memory-tests-")
rag_memory = logic_ragMemory.create_rag_memory(HOME)
rag_database = rag_memory.database
rag_config = rag_memory.config
document_indexer = rag_memory.indexer
document_scanner = rag_memory.scanner
