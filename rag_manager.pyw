"""Double-click (or run ``pythonw rag_manager.pyw``) to open the RAG-Memory Manager window.

The manager does not need Novous. Closing it never stops a running RAG daemon.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_memory.manager.app import main  # noqa: E402

if __name__ == "__main__":
    main()
