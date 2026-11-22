# RAG-Memory

RAG-Memory is a standalone knowledge base. You give each **knowledge source** a name and
a folder. RAG-Memory scans each folder in the background, splits documents into chunks,
embeds them with a local **Ollama** model (`nomic-embed-text` by default) and stores them
in **ChromaDB**. Apps and agents then retrieve the passages most relevant to a question.

It runs as its **own background service**, one per installation folder ("home"), and
serves:

| Endpoint | For |
|---|---|
| `http://127.0.0.1:8765/api/rag/*` | REST: Novous's compatibility layer, the manager window, scripts. |
| `http://127.0.0.1:8765/mcp` | MCP (streamable HTTP): any MCP client, such as Novous's MCP client or Claude Code. |
| `http://127.0.0.1:8765/health` | Identity and status: name, version, `instance_id`, home, pid, port. |

All three call the same service, so there's one scanner and one writer per knowledge base.

## Quick start

```bat
cd C:\Rag-memory
python -m rag_memory.launcher start      :: start detached; prints /health when ready
rag_manager.bat                          :: open the desktop manager (no Novous needed)
```

| Command | What it does |
|---|---|
| `python -m rag_memory.launcher serve [--home H] [--port P] [--no-scan]` | Run in this console. |
| `python -m rag_memory.launcher start / stop / status` | Start detached, stop, or show status as JSON. |
| `python -m rag_memory.launcher check [--folder F]` | Check that an implementation can be started (JSON). |
| `python -m rag_memory.launcher mcp-stdio [--home H]` | MCP over stdio, for clients that can only launch a command (only when no daemon owns the home). |
| `python -m rag_memory.launcher token create/list/revoke` | Manage remote-access tokens. Optional; see [Remote access](#remote-access-optional). |

**Only one process may own a home.** The daemon holds an OS lock on `data\daemon.lock`,
so a second `serve` or `start` reports "already running" instead of starting a copy.
Closing the manager window never stops the daemon.

**Stopping with an app:** an app can register as the daemon's owner with
`POST /api/rag/owner {"pid", "name", "grace_seconds"}`; Novous does this.

- **When every owner process has been gone for its grace period** (default 20 s), the
  daemon stops itself. A quick restart, such as Novous's auto-reload, re-registers in
  time.
- **Releasing:** `DELETE /api/rag/owner/{pid}` releases an owner.
- **A daemon nobody registered for** runs until it is stopped.
- **`/health` lists the owners**, and the manager's status bar shows "Stops when Novous
  stops".
- **Every way of stopping** (owner exit, `launcher stop`, the manager, Novous's Stop RAG)
  pauses a running scan between files, and that scan resumes on the next start.

Requirements:

- Python 3.10 or later.
- Ollama, with `ollama pull nomic-embed-text`.
- `pip install -e .[documents,manager]`, or the packages listed in `pyproject.toml`.

## The manager window (`rag_manager.pyw`)

A Tkinter desktop app with two panes. The registry it manages lives in
`%APPDATA%\RagMemory\implementations.json`, outside every implementation.

**Left pane: the implementation registry.** It can manage several RAG implementations,
for example this one plus an experimental copy at `D:\AI-Projects\Rag-memory-Experimental`:

- Add a folder, add a remote URL plus token, edit, or remove an entry. Removing only
  forgets the entry; its files stay.
- ★ Set active: the active entry is the one Novous uses.
- Validate, Start / Connect, and Stop.

**Right pane: the selected implementation.**

- Sources: add, select, open the folder, rename, archive, restore, delete.
- Indexing: index, pause, stop, resume, clear, resolve per-file errors (retry, skip, skip
  all), and schedule a resume.
- Documents: view text, delete, add text.
- Search.
- Health / Log.

**Each implementation keeps its own** folder, `rag_config.json`, `data\` (indexes), port
and stable `instance_id` (`data\instance.json`). Clients check `/health` against the
registered `instance_id` and refuse a server with a different identity. That way,
switching implementations never mixes or overwrites another implementation's knowledge
base.

An implementation folder needs a `ragmemory.json` manifest:

```json
{"name": "Rag-memory", "version": "1.0.0", "api": "rag-memory/1",
 "default_port": 8765, "launch_module": "rag_memory.launcher"}
```

The manager starts it with `python -m <launch_module> serve --home <folder> --port <port>`,
using `cwd=<folder>`. An entry may name its own `python.exe`, for example an experimental
implementation's virtual environment. Every implementation must serve the same contract:
`/health`, `/api/rag/*` and `/mcp`.

## Knowledge sources and indexing

- **Sources:** each source links a name to a folder and its own index. Sources can be
  renamed, archived (the index is kept) and restored. Deleting a source removes its
  index, never the files in its folder.
- **Background jobs:** indexing is a persistent background job. You can pause it, stop
  it, resume it, or schedule a resume.
- **Errors:** when one file fails, the job asks whether to retry, skip, or skip all.
- **Automatic rescans:** the automatic scanner cycles through active sources every
  60 seconds (`RAG_SCAN_DELAY_SECONDS` sets the delay between files). It reindexes only
  files whose modified time or size changed.
- **Supported files:**
  - As text: `.txt .md .markdown .rst .html .htm .csv .json .xml .yaml .yml .log .py .js .ts .css .toml .ini .sql .sh .ps1`.
  - Through Docling: `.pdf .docx .pptx .odt .xlsx`. PDFs with selectable text fall back to
    PyMuPDF; `RAG_PDF_OCR=auto` retries scanned PDFs with OCR.
  - Old Word files (`.doc`): converted to `.docx` by Microsoft Word, then parsed by Docling.
    This needs Word on the RAG-Memory computer (and `pywin32`); each conversion runs in its own
    process with a time limit (`RAG_WORD_TIMEOUT`, default 120 seconds). Without Word, `.doc`
    files are reported as not indexed.
  - Everything else is not indexed, but it is not hidden: see the folder report below.
  - Cloud placeholders: OneDrive and Google Drive files are downloaded with a timeout
    (`RAG_CLOUD_DOWNLOAD_TIMEOUT`).
  - Google-native files (`.gdoc` and similar) produce a warning.
- **Chunking:** 1,400 characters with a 200-character overlap, preferring paragraph breaks.
- **Folder report:** `GET /api/rag/coverage?base_id=` (client: `RagClient.coverage()`) lists
  every file in a source's folder with its subfolder and a status: `indexed`, `no_text`,
  `changed`, `pending`, `failed`, `skipped`, `unsupported`, `too_large`, `google_link`, `gone`
  (indexed but no longer in the folder) or `added_text`, each with a reason. It only reads file
  metadata, so cloud files are not downloaded. Failures and skips come from the source's last
  finished scan, which is saved with the source.

## Storage (per home)

```
<home>\
  ragmemory.json            implementation manifest (code; tracked in git)
  rag_config.json           sources: id, name, folder path, active, selected      (private, gitignored)
  remote_access.json        optional remote access settings                       (private, gitignored)
  data\                                                                           (private, gitignored)
    instance.json           stable identity of this knowledge base
    daemon.json, daemon.lock  running daemon's pid/port, single-instance lock
    rag_scan_job.json       current/last background index job
    rag_indexes\<id>.sqlite3  per-source manifest: documents + embedding model/size
    rag_indexes\chroma\     ChromaDB: one collection "kb_<id>" per source (cosine)
    logs\daemon.log, logs\access.log
```

A different embedding model or vector size is refused. After you change
`RAG_EMBEDDING_MODEL`, clear and reindex the affected sources. To move a knowledge base,
stop the daemon, then copy `rag_config.json` and the whole `data\` folder together.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `nomic-embed-text:latest` | Ollama embedding model. |
| `RAG_EMBEDDING_BATCH_SIZE` | `16` | Chunks per Ollama call. |
| `RAG_SCAN_DELAY_SECONDS` | `0.15` | Pause between files while scanning. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server. |

## Code layout (`rag_memory/`)

| Module | Responsibility |
|---|---|
| `logic_ragMemory.py` | The engine: Chroma + SQLite storage, Ollama embedder, config store, indexer, scanner, the `RagMemoryService` facade, and the `create_rag_memory(home)` factory. Importing it never touches a home. |
| `api_ragMemory.py` | The `/api/rag/*` REST routes. Errors carry `X-Rag-Error: <ExceptionClass>`. |
| `mcp_ragMemory.py` | The MCP tools (`list_knowledge_sources`, `search_knowledge`, `list_documents`, `read_document`, `add_text`, `add_source`, `reindex_source`, `scan_status`) and `build_mcp()`. |
| `daemon.py` | One process per home: REST + MCP + `/health`, the single-instance lock, and the scanner. |
| `launcher.py` | The command line. |
| `runtime.py` | Manifest, `instance_id`, `HomeLock`, health checks and detached spawn. |
| `client.py` | REST client, used by the manager and the tests. |
| `manager/` | The Tkinter manager and the implementation registry. |
| `remote_access.py` | Optional remote access (see below). |

## Using it from other applications

- **Novous:** Novous keeps `ragMemory/interface_ragMemory.py` as a compatibility layer
  with the same functions and return shapes. It connects to the active implementation
  and starts it once if it isn't running. Novous's MCP client also lists this server's
  tools as `ragmem_*`.
- **Any MCP client:** add `http://127.0.0.1:8765/mcp` as a streamable-HTTP server, for
  example `claude mcp add --transport http rag http://127.0.0.1:8765/mcp`.
- **Scripts:** use `rag_memory.client.RagClient("http://127.0.0.1:8765")`.

## Remote access (optional)

`rag_memory/remote_access.py` lets another computer use this one's knowledge base through
a private tunnel, such as Tailscale or Cloudflare Tunnel. All the data stays here.

- **Off by default.** Delete that file and the app stays strictly local.
- **A separate port.** When it's enabled, the same daemon also listens on a second port
  (default 8775, bound to 127.0.0.1). Every request on that port needs a token.
- **Token scopes:**
  - `read`: health, list, read, search, scan status.
  - `write`: also add text and scan controls.
  - `admin`: also sources and deletions.
- **Never allowed remotely:** `shutdown` and `open-folder`.
- **MCP:** remote MCP lists only the tools the token's scope allows.
- **Unaffected:** the main port 8765 and its local users don't change.

The setup steps and the Tailscale and Cloudflare commands are in the module's docstring.
In short:

```bat
python -m rag_memory.launcher token create --name laptop --scope read
:: remote_access.json: {"enabled": true, "remote_port": 8775, "public_hostnames": ["home-pc.<tailnet>.ts.net"]}
python -m rag_memory.launcher stop & python -m rag_memory.launcher start
tailscale serve --bg --https=443 http://127.0.0.1:8775
```

Never point a tunnel at port 8765. `launcher status` warns you if a Tailscale serve rule
does.

## Tests

```bat
python -m pytest tests
```

They use fake embeddings, so Ollama isn't needed.
