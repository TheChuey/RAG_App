@echo off
rem Open the RAG-Memory Manager window (no console stays open).
cd /d "%~dp0"
start "" pythonw "%~dp0rag_manager.pyw"
