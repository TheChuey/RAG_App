@echo off
rem Start the RAG-Memory daemon for this folder in the background (REST + MCP on 127.0.0.1:8765).
cd /d "%~dp0"
python -m rag_memory.launcher start %*
