"""RAG-Memory Manager: a Tkinter desktop window for one or more RAG implementations.

Left: the implementation registry (add, edit, remove, set active, validate, start, stop).
Right: the selected implementation's knowledge sources, indexing, documents, search and
health. Everything on the right goes through the implementation's REST API, so the window
works with any implementation that follows the RAG-Memory contract, local or remote.

Closing the window never stops a daemon: daemons are started detached.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Callable

from rag_memory import __version__, runtime
from rag_memory.client import RagApiError, RagClient
from rag_memory.logic_ragMemory import INSTALL_ROOT
from rag_memory.manager.registry import (
    Registry,
    check_identity,
    entry_home,
    entry_url,
    get_token,
    set_token,
)

POLL_STATUS_MS = 3000
POLL_SCAN_MS = 1500
POLL_SOURCES_MS = 10000
ACTIVE_SCAN_STATES = {"queued", "running", "pausing", "stopping", "awaiting_decision"}


def _count(value: Any) -> int:
    if isinstance(value, (list, tuple, set, dict)):
        return len(value)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, RagApiError) and exc.status:
        return f"{exc} (HTTP {exc.status})"
    return str(exc) or type(exc).__name__


class ManagerApp(tk.Tk):
    def __init__(self, registry: Registry | None = None):
        super().__init__()
        self.title(f"RAG-Memory Manager {__version__}")
        self.geometry("1280x760")
        self.minsize(980, 600)
        self.registry = registry or Registry()
        self.registry.seed_default(INSTALL_ROOT)
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-manager")
        self.results: queue.Queue = queue.Queue()
        self.status: dict[str, dict[str, Any]] = {}
        self.selected_id = self.registry.active_id
        self.clients: dict[str, tuple[str, RagClient]] = {}
        self.bases: list[dict[str, Any]] = []
        self.scan_job: dict[str, Any] = {}
        self.search_hits: list[dict[str, Any]] = []
        self._busy_scan = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._drain_results)
        self.refresh_implementations()
        self.after(200, self._poll_status)
        self.after(600, self._poll_scan)
        self.after(POLL_SOURCES_MS, self._poll_sources)

    # ------------------------------------------------------------------ async plumbing
    def run_async(self, fn: Callable[[], Any], on_ok: Callable[[Any], None] | None = None,
                  on_error: Callable[[BaseException], None] | None = None) -> None:
        def done(future):
            try:
                result = future.result()
            except BaseException as exc:  # noqa: BLE001 - reported in the UI thread
                self.results.put((on_error or self._show_error, exc))
            else:
                if on_ok:
                    self.results.put((on_ok, result))

        self.pool.submit(fn).add_done_callback(done)

    def _drain_results(self) -> None:
        try:
            while True:
                callback, value = self.results.get_nowait()
                try:
                    callback(value)
                except Exception as exc:  # keep the loop alive
                    self.set_message(f"UI error: {exc}")
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(50, self._drain_results)

    def _show_error(self, exc: BaseException) -> None:
        self.set_message(_error_text(exc))
        messagebox.showerror("RAG-Memory", _error_text(exc), parent=self)

    def _on_close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        for _url, client in self.clients.values():
            client.close()
        self.destroy()

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=24)
        style.configure("Status.TLabel", padding=(8, 3))

        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))

        left = ttk.Labelframe(paned, text="Implementations", padding=6)
        paned.add(left, weight=1)
        self.after(150, lambda: paned.sashpos(0, 470))
        columns = ("active", "name", "status", "port", "version", "location")
        self.impl_tree = ttk.Treeview(left, columns=columns, show="headings", selectmode="browse", height=12)
        for column, title, width in (
            ("active", "", 24), ("name", "Name", 110), ("status", "Status", 110),
            ("port", "Port", 46), ("version", "Version", 52), ("location", "Path / URL", 150),
        ):
            self.impl_tree.heading(column, text=title)
            self.impl_tree.column(column, width=width, stretch=column in {"name", "location"})
        self.impl_tree.pack(fill=tk.BOTH, expand=True)
        self.impl_tree.bind("<<TreeviewSelect>>", self._on_impl_selected)
        self.impl_tree.bind("<Double-1>", lambda _e: self.edit_implementation())

        buttons = ttk.Frame(left)
        buttons.pack(fill=tk.X, pady=(6, 0))
        for column, (text, command) in enumerate((
            ("Add folder…", self.add_local), ("Add remote…", self.add_remote),
            ("Edit…", self.edit_implementation), ("Remove", self.remove_implementation),
        )):
            ttk.Button(buttons, text=text, command=command).grid(row=0, column=column, sticky="ew", padx=2, pady=2)
        for column, (text, command) in enumerate((
            ("★ Set active", self.set_active), ("Validate", self.validate_selected),
            ("Start / Connect", self.start_selected), ("Stop", self.stop_selected),
        )):
            ttk.Button(buttons, text=text, command=command).grid(row=1, column=column, sticky="ew", padx=2, pady=2)
        for column in range(4):
            buttons.columnconfigure(column, weight=1)
        ttk.Label(
            left, wraplength=420, foreground="#555",
            text="★ marks the active implementation (the one Novous and other apps connect to). "
                 "Removing an entry only forgets it; its folder and knowledge data are never touched.",
        ).pack(fill=tk.X, pady=(6, 0))

        self.notebook = ttk.Notebook(paned)
        paned.add(self.notebook, weight=3)
        self._build_sources_tab()
        self._build_indexing_tab()
        self._build_documents_tab()
        self._build_search_tab()
        self._build_health_tab()

        self.status_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status_var, style="Status.TLabel", anchor="w").pack(fill=tk.X)

    def _toolbar(self, parent, items) -> ttk.Frame:
        bar = ttk.Frame(parent)
        for text, command in items:
            ttk.Button(bar, text=text, command=command).pack(side=tk.LEFT, padx=2)
        return bar

    def _scrolled_tree(self, parent, columns, headings, widths, height=12) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse", height=height)
        for column, title, width in zip(columns, headings, widths):
            tree.heading(column, text=title)
            tree.column(column, width=width, stretch=width >= 150)
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        return tree

    def _build_sources_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Sources")
        self._toolbar(tab, (
            ("Add source…", self.add_source), ("Select", self.select_source), ("Open folder", self.open_source_folder),
            ("Rename…", self.rename_source), ("Archive / Restore", self.toggle_archive_source),
            ("Delete…", self.delete_source), ("Refresh", self.refresh_sources),
        )).pack(fill=tk.X, pady=(0, 6))
        self.sources_tree = self._scrolled_tree(
            tab,
            ("selected", "name", "state", "folder", "available", "cloud", "documents", "chunks", "warnings"),
            ("", "Name", "State", "Folder", "Found", "Cloud", "Docs", "Chunks", "Warnings"),
            (24, 150, 62, 250, 48, 74, 46, 54, 150),
        )
        self.sources_tree.bind("<<TreeviewSelect>>", lambda _e: self._update_source_label())
        ttk.Label(tab, foreground="#555",
                  text="● is the selected source (the default for searches and indexing). "
                       "Deleting a source removes its index, never the files in its folder.").pack(fill=tk.X, pady=(6, 0))

    def _build_indexing_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Indexing")
        self.index_source_var = tk.StringVar(value="Source: (select one on the Sources tab)")
        ttk.Label(tab, textvariable=self.index_source_var, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, pady=6)
        ttk.Button(actions, text="Index selected source", command=self.index_source).pack(side=tk.LEFT, padx=2)
        self.force_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(actions, text="Force full reindex", variable=self.force_var).pack(side=tk.LEFT, padx=6)
        for text, command in (("Pause", self.pause_scan), ("Stop", self.stop_scan), ("Resume", self.resume_scan),
                              ("Clear selected index…", self.clear_index)):
            ttk.Button(actions, text=text, command=command).pack(side=tk.LEFT, padx=2)

        self.progress = ttk.Progressbar(tab, mode="determinate", maximum=1)
        self.progress.pack(fill=tk.X, pady=(4, 6))
        grid = ttk.Frame(tab)
        grid.pack(fill=tk.X)
        self.scan_vars: dict[str, tk.StringVar] = {}
        fields = ("status", "base_name", "phase", "current", "discovered", "completed", "indexed",
                  "unchanged", "removed", "skipped", "errors", "started_at", "finished_at", "resume_at")
        for index, name in enumerate(fields):
            row, column = divmod(index, 2)
            ttk.Label(grid, text=name.replace("_", " ").capitalize() + ":").grid(row=row, column=column * 2, sticky="w", padx=(0, 6))
            var = tk.StringVar(value="")
            self.scan_vars[name] = var
            ttk.Label(grid, textvariable=var, width=48).grid(row=row, column=column * 2 + 1, sticky="w")

        self.decision_frame = ttk.Labelframe(tab, text="A file failed to index", padding=6)
        self.decision_var = tk.StringVar(value="No file is waiting for a decision.")
        ttk.Label(self.decision_frame, textvariable=self.decision_var, wraplength=760).pack(anchor="w")
        decision_buttons = ttk.Frame(self.decision_frame)
        decision_buttons.pack(anchor="w", pady=(4, 0))
        self.decision_buttons = []
        for text, decision in (("Retry", "retry"), ("Skip", "skip"), ("Skip all", "skip_all")):
            button = ttk.Button(decision_buttons, text=text, command=lambda d=decision: self.decide(d), state=tk.DISABLED)
            button.pack(side=tk.LEFT, padx=2)
            self.decision_buttons.append(button)
        self.decision_frame.pack(fill=tk.X, pady=8)

        schedule = ttk.Labelframe(tab, text="Schedule the paused scan to resume", padding=6)
        schedule.pack(fill=tk.X)
        self.schedule_var = tk.StringVar(value=(datetime.now() + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"))
        ttk.Entry(schedule, textvariable=self.schedule_var, width=20).pack(side=tk.LEFT)
        ttk.Label(schedule, text="local time (YYYY-MM-DD HH:MM)").pack(side=tk.LEFT, padx=6)
        ttk.Button(schedule, text="Schedule resume", command=self.schedule_resume).pack(side=tk.LEFT)

        self.errors_text = tk.Text(tab, height=6, wrap="word")
        self.errors_text.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.errors_text.configure(state=tk.DISABLED)

    def _build_documents_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Documents")
        top = ttk.Frame(tab)
        top.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(top, text="Source:").pack(side=tk.LEFT)
        self.doc_source = ttk.Combobox(top, state="readonly", width=40)
        self.doc_source.pack(side=tk.LEFT, padx=4)
        self.doc_source.bind("<<ComboboxSelected>>", lambda _e: self.refresh_documents())
        for text, command in (("Refresh", self.refresh_documents), ("View text", self.view_document),
                              ("Delete document…", self.delete_document)):
            ttk.Button(top, text=text, command=command).pack(side=tk.LEFT, padx=2)
        self.docs_tree = self._scrolled_tree(
            tab, ("path", "chunks", "size", "indexed"), ("Path", "Chunks", "Size", "Indexed at"),
            (520, 60, 90, 190), height=10,
        )
        self.docs_tree.bind("<Double-1>", lambda _e: self.view_document())
        add = ttk.Labelframe(tab, text="Add text to this source", padding=6)
        add.pack(fill=tk.X, pady=(8, 0))
        row = ttk.Frame(add)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Title:").pack(side=tk.LEFT)
        self.add_title = ttk.Entry(row, width=50)
        self.add_title.pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="Add text", command=self.add_text).pack(side=tk.LEFT, padx=4)
        self.add_body = tk.Text(add, height=6, wrap="word")
        self.add_body.pack(fill=tk.X, pady=(4, 0))

    def _build_search_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Search")
        top = ttk.Frame(tab)
        top.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(top, text="Source:").pack(side=tk.LEFT)
        self.search_source = ttk.Combobox(top, state="readonly", width=32)
        self.search_source.pack(side=tk.LEFT, padx=4)
        self.query_var = tk.StringVar()
        query = ttk.Entry(top, textvariable=self.query_var, width=50)
        query.pack(side=tk.LEFT, padx=4, fill=tk.X, expand=True)
        query.bind("<Return>", lambda _e: self.search())
        ttk.Label(top, text="Top k:").pack(side=tk.LEFT)
        self.top_k = tk.Spinbox(top, from_=1, to=20, width=4)
        self.top_k.delete(0, tk.END)
        self.top_k.insert(0, "5")
        self.top_k.pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Search", command=self.search).pack(side=tk.LEFT)
        self.hits_tree = self._scrolled_tree(tab, ("score", "path", "chunk"), ("Score", "Path", "Chunk"),
                                             (70, 560, 60), height=8)
        self.hits_tree.bind("<<TreeviewSelect>>", lambda _e: self._show_hit())
        self.hit_text = tk.Text(tab, height=12, wrap="word")
        self.hit_text.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def _build_health_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="Health / Log")
        self._toolbar(tab, (
            ("Refresh", self.refresh_health), ("Validate", self.validate_selected),
            ("Open log file", self.open_log), ("Copy MCP URL", self.copy_mcp_url),
        )).pack(fill=tk.X, pady=(0, 6))
        self.health_text = tk.Text(tab, wrap="none", font=("Consolas", 9))
        self.health_text.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ helpers
    def set_message(self, text: str) -> None:
        self.status_var.set(text)

    def _set_text(self, widget: tk.Text, text: str) -> None:
        state = widget.cget("state")
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.configure(state=state)

    def selected_entry(self) -> dict[str, Any] | None:
        try:
            return self.registry.get(self.selected_id)
        except KeyError:
            return None

    def _require_entry(self) -> dict[str, Any] | None:
        entry = self.selected_entry()
        if not entry:
            messagebox.showinfo("RAG-Memory", "Select an implementation first.", parent=self)
        return entry

    def client_for(self, entry: dict[str, Any]) -> RagClient:
        url = entry_url(entry)
        token = get_token(entry)
        key = f"{url}|{bool(token)}"
        cached = self.clients.get(entry["id"])
        if cached and cached[0] == key:
            return cached[1]
        if cached:
            cached[1].close()
        client = RagClient(url, token=token)
        self.clients[entry["id"]] = (key, client)
        return client

    def selected_client(self) -> RagClient | None:
        entry = self._require_entry()
        if not entry:
            return None
        state = self.status.get(entry["id"], {}).get("state")
        if state != "running":
            messagebox.showinfo("RAG-Memory", f"'{entry['name']}' is not connected ({state or 'unknown'}). "
                                "Use Start / Connect first.", parent=self)
            return None
        return self.client_for(entry)

    # ------------------------------------------------------------------ implementations
    def refresh_implementations(self) -> None:
        self.registry.load()
        if self.selected_id not in {item["id"] for item in self.registry.implementations}:
            self.selected_id = self.registry.active_id
        self.impl_tree.delete(*self.impl_tree.get_children())
        for entry in self.registry.implementations:
            status = self.status.get(entry["id"], {})
            location = entry.get("url") if entry.get("kind") == "remote" else entry.get("path")
            self.impl_tree.insert("", tk.END, iid=entry["id"], values=(
                "★" if entry["id"] == self.registry.active_id else "",
                entry.get("name", ""),
                status.get("label", "…"),
                entry.get("port", "") if entry.get("kind", "local") == "local" else "remote",
                (status.get("health") or {}).get("version", ""),
                location,
            ))
        if self.selected_id and self.impl_tree.exists(self.selected_id):
            self.impl_tree.selection_set(self.selected_id)
        self._update_status_bar()

    def _on_impl_selected(self, _event=None) -> None:
        selection = self.impl_tree.selection()
        if not selection or selection[0] == self.selected_id:
            return
        self.selected_id = selection[0]
        self.bases = []
        self.scan_job = {}
        self._render_sources()
        self.refresh_sources()
        self.refresh_health()
        self._update_status_bar()

    def _poll_status(self) -> None:
        entries = [dict(item) for item in self.registry.implementations]

        def probe():
            results = {}
            for entry in entries:
                token = get_token(entry)
                info = runtime.health(entry_url(entry), timeout=1.5, token=token)
                mismatch = check_identity(entry, info)
                if info and not mismatch:
                    state, label = "running", f"running (pid {info.get('pid')})" if entry.get("kind") != "remote" else "connected"
                elif mismatch:
                    state, label = "mismatch", "wrong identity"
                elif entry.get("kind") == "remote":
                    state, label = "unreachable", "unreachable"
                else:
                    home = entry_home(entry)
                    valid = (Path(entry.get("path", "")) / runtime.MANIFEST_NAME).is_file()
                    state, label = ("stopped", "stopped") if valid else ("invalid", "invalid folder")
                    if valid and runtime.HomeLock(home).is_held_elsewhere():
                        state, label = "busy", "starting / other port"
                results[entry["id"]] = {"state": state, "label": label, "health": info if not mismatch else None,
                                        "message": mismatch}
            return results

        def apply(results):
            previous = {key: value.get("state") for key, value in self.status.items()}
            self.status = results
            for impl_id, result in results.items():
                if result["state"] == "running" and result.get("health"):
                    try:
                        self.registry.remember_instance(impl_id, result["health"].get("instance_id", ""))
                    except KeyError:
                        pass
            self.refresh_implementations()
            if previous.get(self.selected_id) != results.get(self.selected_id, {}).get("state"):
                self.refresh_sources()
                self.refresh_health()

        self.run_async(probe, apply, lambda exc: self.set_message(_error_text(exc)))
        self.after(POLL_STATUS_MS, self._poll_status)

    def _update_status_bar(self) -> None:
        active = self.registry.active()
        entry = self.selected_entry()
        parts = [f"Active: {active['name'] if active else '(none)'}"]
        if entry:
            status = self.status.get(entry["id"], {})
            parts.append(f"Selected: {entry['name']} — {status.get('label', 'checking…')}")
            if status.get("message"):
                parts.append(status["message"])
            health = status.get("health") or {}
            owners = health.get("owners") or []
            if owners:
                names = ", ".join(sorted({str(owner.get("name", "app")) for owner in owners}))
                parts.append(f"Stops when {names} stops")
            remote = health.get("remote_access") or {}
            parts.append("Remote access: " + ("on" if remote.get("enabled") else "off"))
        self.set_message("   ·   ".join(parts))

    def _implementation_dialog(self, title: str, entry: dict[str, Any] | None, remote: bool) -> dict[str, Any] | None:
        dialog = ImplementationDialog(self, title, entry or {}, remote, self.registry)
        self.wait_window(dialog)
        return dialog.result

    def add_local(self) -> None:
        values = self._implementation_dialog("Add RAG implementation", None, remote=False)
        if not values:
            return
        try:
            entry = self.registry.add(values)
        except (ValueError, KeyError) as exc:
            messagebox.showerror("RAG-Memory", str(exc), parent=self)
            return
        self.selected_id = entry["id"]
        self.refresh_implementations()
        self.validate_selected()

    def add_remote(self) -> None:
        values = self._implementation_dialog("Add remote RAG implementation", None, remote=True)
        if not values:
            return
        token = values.pop("_token", "")
        try:
            entry = self.registry.add(values)
            if token:
                set_token(entry["token_ref"], token)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("RAG-Memory", str(exc), parent=self)
            return
        self.selected_id = entry["id"]
        self.refresh_implementations()

    def edit_implementation(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        remote = entry.get("kind") == "remote"
        values = self._implementation_dialog(f"Edit '{entry['name']}'", entry, remote=remote)
        if not values:
            return
        token = values.pop("_token", None)
        try:
            self.registry.update(entry["id"], values)
            if remote and token is not None:
                set_token(entry.get("token_ref") or entry["id"], token)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("RAG-Memory", str(exc), parent=self)
            return
        self.clients.pop(entry["id"], None)
        self.refresh_implementations()

    def remove_implementation(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        where = entry.get("url") if entry.get("kind") == "remote" else entry.get("path")
        if not messagebox.askyesno(
            "Remove implementation",
            f"Remove '{entry['name']}' from this list?\n\n{where}\n\n"
            "Its folder, configuration and knowledge data are NOT deleted, and a running daemon keeps running.",
            parent=self,
        ):
            return
        self.registry.remove(entry["id"])
        self.status.pop(entry["id"], None)
        self.selected_id = self.registry.active_id
        self.refresh_implementations()

    def set_active(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        self.registry.set_active(entry["id"])
        self.refresh_implementations()
        self.set_message(f"'{entry['name']}' is now active. Novous connects to it on its next RAG call.")

    def validate_selected(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        if entry.get("kind") == "remote":
            self.refresh_health()
            return

        def work():
            python = entry.get("python") or sys.executable
            command = [python, "-m", "rag_memory.launcher", "check", "--folder", entry["path"], "--home", entry_home(entry)]
            try:
                manifest = runtime.read_manifest(entry["path"])
                command[2] = str(manifest.get("launch_module") or "rag_memory.launcher")
            except (FileNotFoundError, ValueError):
                from rag_memory.launcher import validate

                return validate(entry["path"], entry_home(entry))
            result = subprocess.run(command, cwd=entry["path"], capture_output=True, text=True, timeout=90,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                return json.loads(result.stdout)
            except ValueError:
                return {"ok": False, "problems": [result.stderr.strip() or result.stdout.strip() or "check failed"]}

        def show(result):
            self.notebook.select(4)
            self._set_text(self.health_text, "Validation\n==========\n" + json.dumps(result, indent=2))
            if result.get("instance_id") and not entry.get("instance_id"):
                self.registry.remember_instance(entry["id"], result["instance_id"])
            verdict = "valid" if result.get("ok") else "NOT valid: " + "; ".join(result.get("problems", []))
            self.set_message(f"'{entry['name']}' is {verdict}")

        self.set_message(f"Validating '{entry['name']}'…")
        self.run_async(work, show)

    def start_selected(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        if entry.get("kind") == "remote":
            self.set_message(f"Connecting to {entry_url(entry)}…")
            self._poll_status_once()
            return
        entry = dict(entry)

        def work():
            url = entry_url(entry)
            info = runtime.health(url)
            mismatch = check_identity(entry, info)
            if mismatch:
                raise RuntimeError(mismatch)
            if info:
                return info
            home = entry_home(entry)
            if runtime.HomeLock(home).is_held_elsewhere():
                existing = runtime.daemon_info(home)
                raise RuntimeError(f"Another process already owns {home} (pid {existing.get('pid', '?')}, "
                                   f"port {existing.get('port', '?')}). Edit this entry's port to match it.")
            expected = entry.get("instance_id") or runtime.instance_id(home)
            runtime.spawn_detached(entry["path"], home, int(entry["port"]), entry.get("python", ""))
            info = runtime.wait_healthy(url, timeout=60, expect_instance=expected)
            if not info:
                raise RuntimeError(f"'{entry['name']}' did not start; see {Path(home) / 'data' / 'logs' / 'daemon.log'}")
            return info

        def done(info):
            self.registry.remember_instance(entry["id"], info.get("instance_id", ""))
            self.set_message(f"'{entry['name']}' is running (pid {info.get('pid')}).")
            self._poll_status_once()

        self.set_message(f"Starting '{entry['name']}'…")
        self.run_async(work, done)

    def stop_selected(self) -> None:
        entry = self._require_entry()
        if not entry:
            return
        if entry.get("kind") == "remote":
            messagebox.showinfo("RAG-Memory", "Remote implementations are stopped on their own computer.", parent=self)
            return
        if not messagebox.askyesno("Stop daemon", f"Stop '{entry['name']}'? Novous and other apps lose RAG "
                                   "until it is started again.", parent=self):
            return
        client = self.client_for(entry)
        self.run_async(client.shutdown, lambda _r: (self.set_message(f"Stopping '{entry['name']}'…"),
                                                    self.after(1500, self._poll_status_once)))

    def _poll_status_once(self) -> None:
        # Reuse the periodic probe without rescheduling a second loop.
        entries = list(self.registry.implementations)
        if not entries:
            return

        def probe():
            out = {}
            for entry in entries:
                info = runtime.health(entry_url(entry), timeout=1.5, token=get_token(entry))
                out[entry["id"]] = info
            return out

        def apply(results):
            for impl_id, info in results.items():
                entry = next((e for e in self.registry.implementations if e["id"] == impl_id), None)
                if not entry:
                    continue
                mismatch = check_identity(entry, info)
                if info and not mismatch:
                    self.status[impl_id] = {"state": "running", "health": info, "message": "",
                                            "label": f"running (pid {info.get('pid')})" if entry.get("kind") != "remote" else "connected"}
                else:
                    self.status[impl_id] = {"state": "mismatch" if mismatch else "stopped", "health": None,
                                            "message": mismatch, "label": "wrong identity" if mismatch else "stopped"}
            self.refresh_implementations()
            self.refresh_sources()
            self.refresh_health()

        self.run_async(probe, apply)

    # ------------------------------------------------------------------ sources
    def refresh_sources(self) -> None:
        entry = self.selected_entry()
        if not entry or self.status.get(entry["id"], {}).get("state") != "running":
            self.bases = []
            self._render_sources()
            return
        client = self.client_for(entry)
        self.run_async(client.bases, self._apply_bases, lambda exc: self.set_message(_error_text(exc)))

    def _poll_sources(self) -> None:
        if self.winfo_exists():
            self.refresh_sources()
            self.after(POLL_SOURCES_MS, self._poll_sources)

    def _apply_bases(self, bases: list[dict[str, Any]]) -> None:
        self.bases = bases
        self._render_sources()

    def _render_sources(self) -> None:
        keep = self.sources_tree.selection()
        self.sources_tree.delete(*self.sources_tree.get_children())
        for base in self.bases:
            warnings = base.get("warnings") or []
            warning_text = "; ".join(
                str(item.get("message") or item.get("warning") or item) if isinstance(item, dict) else str(item)
                for item in warnings
            ) if isinstance(warnings, list) else str(warnings)
            self.sources_tree.insert("", tk.END, iid=str(base["id"]), values=(
                "●" if base.get("selected") else "",
                base.get("name", ""),
                "active" if base.get("active", True) else "archived",
                base.get("path", ""),
                "yes" if base.get("exists") else "NO",
                base.get("cloud_provider") or "",
                base.get("documents", 0),
                base.get("chunks", 0),
                warning_text,
            ))
        for iid in keep:
            if self.sources_tree.exists(iid):
                self.sources_tree.selection_set(iid)
        labels = [f"{base.get('name')}  [{base['id'][:8]}]" for base in self.bases]
        for combo in (self.doc_source, self.search_source):
            current = combo.get()
            combo["values"] = labels
            if current not in labels:
                selected = next((label for label, base in zip(labels, self.bases) if base.get("selected")), "")
                combo.set(selected or (labels[0] if labels else ""))
        self._update_source_label()

    def _combo_base_id(self, combo: ttk.Combobox) -> str | None:
        labels = list(combo["values"])
        value = combo.get()
        if value in labels:
            return str(self.bases[labels.index(value)]["id"])
        return None

    def selected_base(self) -> dict[str, Any] | None:
        selection = self.sources_tree.selection()
        if selection:
            return next((base for base in self.bases if str(base["id"]) == selection[0]), None)
        return next((base for base in self.bases if base.get("selected")), None)

    def _update_source_label(self) -> None:
        base = self.selected_base()
        self.index_source_var.set(f"Source: {base['name']}  ({base['path']})" if base
                                  else "Source: (select one on the Sources tab)")

    def _source_action(self, call: Callable[[RagClient], Any], message: str) -> None:
        client = self.selected_client()
        if not client:
            return
        self.run_async(lambda: call(client), lambda _r: (self.set_message(message), self.refresh_sources()))

    def add_source(self) -> None:
        if not self.selected_client():
            return
        dialog = SourceDialog(self)
        self.wait_window(dialog)
        if dialog.result:
            name, folder = dialog.result
            self._source_action(lambda c: c.add_base(name, folder), f"Added source '{name}'. Index it on the Indexing tab.")

    def _require_base(self) -> dict[str, Any] | None:
        base = self.selected_base()
        if not base:
            messagebox.showinfo("RAG-Memory", "Select a source first.", parent=self)
        return base

    def select_source(self) -> None:
        base = self._require_base()
        if base:
            self._source_action(lambda c: c.select_base(str(base["id"])), f"'{base['name']}' is the selected source.")

    def open_source_folder(self) -> None:
        base = self._require_base()
        if base:
            self._source_action(lambda c: c.open_folder(str(base["id"])), f"Opened {base['path']}")

    def rename_source(self) -> None:
        base = self._require_base()
        if not base:
            return
        name = simpledialog.askstring("Rename source", "New name:", initialvalue=base.get("name", ""), parent=self)
        if name and name.strip() and name != base.get("name"):
            self._source_action(lambda c: c.rename_base(str(base["id"]), name.strip()), f"Renamed to '{name.strip()}'.")

    def toggle_archive_source(self) -> None:
        base = self._require_base()
        if not base:
            return
        if base.get("active", True):
            self._source_action(lambda c: c.archive_base(str(base["id"])), f"Archived '{base['name']}'.")
        else:
            self._source_action(lambda c: c.restore_base(str(base["id"])), f"Restored '{base['name']}'.")

    def delete_source(self) -> None:
        base = self._require_base()
        if not base:
            return
        if messagebox.askyesno("Delete source", f"Delete the source '{base['name']}' and its index?\n\n"
                               f"The files in {base['path']} are NOT deleted.", parent=self):
            self._source_action(lambda c: c.delete_base(str(base["id"])), f"Deleted source '{base['name']}'.")

    # ------------------------------------------------------------------ indexing
    def _poll_scan(self) -> None:
        if not self.winfo_exists():
            return
        entry = self.selected_entry()
        if entry and self.status.get(entry["id"], {}).get("state") == "running" and not self._busy_scan:
            self._busy_scan = True
            client = self.client_for(entry)

            def done(job):
                self._busy_scan = False
                was_active = self.scan_job.get("status") in ACTIVE_SCAN_STATES
                self._apply_scan(job)
                if was_active and job.get("status") not in ACTIVE_SCAN_STATES:
                    self.refresh_sources()

            def failed(_exc):
                self._busy_scan = False

            self.run_async(client.scan, done, failed)
        self.after(POLL_SCAN_MS, self._poll_scan)

    def _apply_scan(self, job: dict[str, Any]) -> None:
        self.scan_job = job or {}
        for name, var in self.scan_vars.items():
            value = self.scan_job.get(name, "")
            if name in {"errors", "skipped", "removed"}:
                value = _count(value)
            var.set("" if value is None else str(value))
        discovered = max(_count(self.scan_job.get("discovered")), 1)
        self.progress.configure(maximum=discovered, value=min(_count(self.scan_job.get("completed")), discovered))
        pending = self.scan_job.get("pending_error") if self.scan_job.get("status") == "awaiting_decision" else None
        if pending:
            self.decision_var.set(f"{pending.get('path', '')}\n{pending.get('error', '')}")
        else:
            self.decision_var.set("No file is waiting for a decision.")
        for button in self.decision_buttons:
            button.configure(state=tk.NORMAL if pending else tk.DISABLED)
        errors = self.scan_job.get("errors") or []
        lines = []
        if isinstance(errors, list):
            for item in errors[-50:]:
                if isinstance(item, dict):
                    lines.append(f"{item.get('path', '')}  {item.get('error', '')}".strip())
                else:
                    lines.append(str(item))
        self.errors_text.configure(state=tk.NORMAL)
        self.errors_text.delete("1.0", tk.END)
        self.errors_text.insert("1.0", "\n".join(lines) if lines else "No indexing errors.")
        self.errors_text.configure(state=tk.DISABLED)

    def _scan_action(self, call: Callable[[RagClient], Any], message: str) -> None:
        client = self.selected_client()
        if not client:
            return
        self.run_async(lambda: call(client), lambda job: (self._apply_scan(job if isinstance(job, dict) else {}),
                                                          self.set_message(message)))

    def index_source(self) -> None:
        base = self._require_base()
        if base:
            force = bool(self.force_var.get())
            self._scan_action(lambda c: c.reindex(str(base["id"]), force=force), f"Indexing '{base['name']}'…")

    def pause_scan(self) -> None:
        self._scan_action(lambda c: c.pause(), "Pausing…")

    def stop_scan(self) -> None:
        self._scan_action(lambda c: c.stop(), "Stopping the scan…")

    def resume_scan(self) -> None:
        self._scan_action(lambda c: c.resume(), "Resuming…")

    def decide(self, decision: str) -> None:
        self._scan_action(lambda c: c.decide(decision), f"Decision sent: {decision}")

    def schedule_resume(self) -> None:
        try:
            local = datetime.strptime(self.schedule_var.get().strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            messagebox.showerror("RAG-Memory", "Use the format YYYY-MM-DD HH:MM.", parent=self)
            return
        stamp = local.astimezone().isoformat()
        self._scan_action(lambda c: c.schedule(stamp), f"Resume scheduled for {local:%Y-%m-%d %H:%M}.")

    def clear_index(self) -> None:
        base = self._require_base()
        if base and messagebox.askyesno("Clear index", f"Remove every indexed document and vector of '{base['name']}'?\n"
                                        "The files stay; reindexing rebuilds it.", parent=self):
            self._source_action(lambda c: c.clear_index(str(base["id"])), f"Cleared the index of '{base['name']}'.")

    # ------------------------------------------------------------------ documents
    def refresh_documents(self) -> None:
        client = self.selected_client()
        base_id = self._combo_base_id(self.doc_source)
        if not client or not base_id:
            return

        def show(documents):
            self.docs_tree.delete(*self.docs_tree.get_children())
            for index, item in enumerate(documents):
                size = item.get("size_bytes") or 0
                self.docs_tree.insert("", tk.END, iid=str(index), values=(
                    item.get("path", ""), item.get("chunks", 0),
                    f"{size / 1024:.1f} KB" if size else "", item.get("indexed_at", ""),
                ))
            self.set_message(f"{len(documents)} documents.")

        self.run_async(lambda: client.documents(base_id), show)

    def _selected_document_path(self) -> str | None:
        selection = self.docs_tree.selection()
        if not selection:
            messagebox.showinfo("RAG-Memory", "Select a document first.", parent=self)
            return None
        return str(self.docs_tree.item(selection[0], "values")[0])

    def view_document(self) -> None:
        client = self.selected_client()
        base_id = self._combo_base_id(self.doc_source)
        path = self._selected_document_path() if client else None
        if not (client and path):
            return

        def show(document):
            window = tk.Toplevel(self)
            window.title(path)
            window.geometry("820x600")
            text = tk.Text(window, wrap="word")
            text.pack(fill=tk.BOTH, expand=True)
            text.insert("1.0", "\n\n".join(chunk.get("content", "") for chunk in document.get("chunks_data", [])))
            text.configure(state=tk.DISABLED)

        self.run_async(lambda: client.read_document(path, base_id), show)

    def delete_document(self) -> None:
        client = self.selected_client()
        base_id = self._combo_base_id(self.doc_source)
        path = self._selected_document_path() if client else None
        if not (client and path):
            return
        if messagebox.askyesno("Delete document", f"Remove '{path}' from the index?\n"
                               "The file itself is not deleted (a later scan re-adds it if it still exists).", parent=self):
            self.run_async(lambda: client.delete_document(path, base_id),
                           lambda _r: (self.refresh_documents(), self.refresh_sources()))

    def add_text(self) -> None:
        client = self.selected_client()
        base_id = self._combo_base_id(self.doc_source)
        if not client:
            return
        title = self.add_title.get().strip()
        body = self.add_body.get("1.0", tk.END).strip()
        if not title or not body:
            messagebox.showinfo("RAG-Memory", "Enter a title and some text.", parent=self)
            return

        def done(result):
            self.add_title.delete(0, tk.END)
            self.add_body.delete("1.0", tk.END)
            self.set_message(f"Added {result.get('path')} ({result.get('chunks')} chunks).")
            self.refresh_documents()
            self.refresh_sources()

        self.set_message("Embedding text…")
        self.run_async(lambda: client.add_text(title, body, base_id), done)

    # ------------------------------------------------------------------ search
    def search(self) -> None:
        client = self.selected_client()
        query = self.query_var.get().strip()
        if not client or not query:
            return
        base_id = self._combo_base_id(self.search_source)
        try:
            top_k = int(self.top_k.get())
        except ValueError:
            top_k = 5

        def show(result):
            self.search_hits = result.get("results", [])
            self.hits_tree.delete(*self.hits_tree.get_children())
            for index, hit in enumerate(self.search_hits):
                self.hits_tree.insert("", tk.END, iid=str(index), values=(
                    f"{float(hit.get('score', 0)):.3f}", hit.get("path", ""), hit.get("chunk_index", "")))
            message = result.get("message") or f"{len(self.search_hits)} results from '{result.get('knowledge_base', '')}'."
            self.set_message(message)
            self._set_text(self.hit_text, "")
            if self.search_hits:
                self.hits_tree.selection_set("0")

        self.set_message("Searching…")
        self.run_async(lambda: client.search(query, top_k, base_id), show)

    def _show_hit(self) -> None:
        selection = self.hits_tree.selection()
        if selection:
            hit = self.search_hits[int(selection[0])]
            self._set_text(self.hit_text, f"{hit.get('path')}  (chunk {hit.get('chunk_index')}, "
                                          f"score {float(hit.get('score', 0)):.4f})\n\n{hit.get('content', '')}")

    # ------------------------------------------------------------------ health
    def refresh_health(self) -> None:
        entry = self.selected_entry()
        if not entry:
            return
        entry = dict(entry)

        def work():
            info = runtime.health(entry_url(entry), timeout=2, token=get_token(entry))
            lines = [f"Implementation: {entry.get('name')}  ({entry.get('kind', 'local')})",
                     f"URL:            {entry_url(entry)}",
                     f"MCP endpoint:   {entry_url(entry)}/mcp"]
            if entry.get("kind", "local") == "local":
                lines += [f"Folder:         {entry.get('path')}", f"Home:           {entry_home(entry)}",
                          f"Python:         {entry.get('python') or sys.executable}"]
            lines.append(f"Instance id:    {entry.get('instance_id') or '(learned on first connect)'}")
            mismatch = check_identity(entry, info)
            if mismatch:
                lines.append(f"WARNING:        {mismatch}")
            lines += ["", "Health", "======", json.dumps(info, indent=2) if info else "not reachable"]
            if entry.get("kind", "local") == "local":
                log = Path(entry_home(entry)) / "data" / "logs" / "daemon.log"
                if log.is_file():
                    with open(log, "rb") as handle:
                        handle.seek(max(0, log.stat().st_size - 6000))
                        tail = handle.read().decode("utf-8", errors="replace")
                    lines += ["", f"Log tail ({log})", "========", tail]
            return "\n".join(lines)

        self.run_async(work, lambda text: self._set_text(self.health_text, text))

    def open_log(self) -> None:
        entry = self._require_entry()
        if not entry or entry.get("kind") == "remote":
            return
        log = Path(entry_home(entry)) / "data" / "logs" / "daemon.log"
        if log.is_file() and os.name == "nt":
            os.startfile(str(log))
        else:
            messagebox.showinfo("RAG-Memory", f"No log yet at {log}", parent=self)

    def copy_mcp_url(self) -> None:
        entry = self._require_entry()
        if entry:
            self.clipboard_clear()
            self.clipboard_append(f"{entry_url(entry)}/mcp")
            self.set_message(f"Copied {entry_url(entry)}/mcp")


class ImplementationDialog(tk.Toplevel):
    """Add or edit one registry entry (local folder or remote URL + token)."""

    def __init__(self, master: ManagerApp, title: str, entry: dict[str, Any], remote: bool, registry: Registry):
        super().__init__(master)
        self.title(title)
        self.transient(master)
        self.resizable(False, False)
        self.result: dict[str, Any] | None = None
        self.remote = remote
        self.entry = entry
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)
        self.vars: dict[str, tk.StringVar] = {}

        def row(label, key, value, browse=None, show=None):
            index = len(self.vars)
            ttk.Label(frame, text=label).grid(row=index, column=0, sticky="w", pady=3)
            var = tk.StringVar(value=str(value or ""))
            widget = ttk.Entry(frame, textvariable=var, width=56, show=show or "")
            widget.grid(row=index, column=1, sticky="ew", pady=3)
            if browse:
                ttk.Button(frame, text="Browse…", command=browse).grid(row=index, column=2, padx=(4, 0))
            self.vars[key] = var

        row("Name", "name", entry.get("name", ""))
        if remote:
            row("URL", "url", entry.get("url", "https://"))
            row("Access token", "_token", "", show="•")
            ttk.Label(frame, foreground="#555", wraplength=460,
                      text="The token is stored in Windows Credential Manager, never in the registry file. "
                           "Leave it empty when editing to keep the saved token.").grid(
                row=len(self.vars), column=0, columnspan=3, sticky="w", pady=(4, 0))
        else:
            row("Folder", "path", entry.get("path", ""), browse=self._browse_folder)
            row("Port", "port", entry.get("port") or registry.next_free_port())
            row("Python (optional)", "python", entry.get("python", ""), browse=self._browse_python)
            ttk.Label(frame, foreground="#555", wraplength=460,
                      text="The folder must contain ragmemory.json. Its rag_config.json and data\\ are this "
                           "implementation's own knowledge base; each implementation keeps its own.").grid(
                row=len(self.vars), column=0, columnspan=3, sticky="w", pady=(4, 0))
        buttons = ttk.Frame(frame)
        buttons.grid(row=len(self.vars) + 1, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=2)
        ttk.Button(buttons, text="OK", command=self._ok).pack(side=tk.RIGHT, padx=2)
        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="RAG-Memory implementation folder")
        if folder:
            self.vars["path"].set(str(Path(folder)))
            if not self.vars["name"].get().strip():
                try:
                    self.vars["name"].set(runtime.read_manifest(folder).get("name") or Path(folder).name)
                except (FileNotFoundError, ValueError):
                    self.vars["name"].set(Path(folder).name)
            port = runtime.default_port(folder)
            if not self.entry and port:
                registry = self.master.registry  # type: ignore[attr-defined]
                self.vars["port"].set(str(registry.next_free_port(port)))

    def _browse_python(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Python interpreter",
                                          filetypes=[("python.exe", "python.exe"), ("All files", "*.*")])
        if path:
            self.vars["python"].set(str(Path(path)))

    def _ok(self) -> None:
        values = {key: var.get().strip() for key, var in self.vars.items()}
        if not values.get("name"):
            messagebox.showerror("RAG-Memory", "A name is required.", parent=self)
            return
        if self.remote:
            values["kind"] = "remote"
            if not values.get("url", "").startswith(("http://", "https://")):
                messagebox.showerror("RAG-Memory", "Enter an http(s):// URL.", parent=self)
                return
            values["url"] = values["url"].rstrip("/")
            values["token_ref"] = self.entry.get("token_ref") or values["name"].lower().replace(" ", "-")
            if self.entry and not values.get("_token"):
                values.pop("_token", None)
        else:
            values["kind"] = "local"
            try:
                values["port"] = int(values.get("port") or 0)
            except ValueError:
                messagebox.showerror("RAG-Memory", "Port must be a number.", parent=self)
                return
            folder = Path(values.get("path", ""))
            if not (folder / runtime.MANIFEST_NAME).is_file() and not messagebox.askyesno(
                "Not an implementation yet",
                f"{folder} has no {runtime.MANIFEST_NAME}, so it cannot be started yet.\nAdd it anyway?",
                parent=self,
            ):
                return
        self.result = values
        self.destroy()


class SourceDialog(tk.Toplevel):
    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self.title("Add knowledge source")
        self.transient(master)
        self.resizable(False, False)
        self.result: tuple[str, str] | None = None
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)
        self.name = tk.StringVar()
        self.folder = tk.StringVar()
        ttk.Label(frame, text="Name").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=self.name, width=50).grid(row=0, column=1, pady=3)
        ttk.Label(frame, text="Folder").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=self.folder, width=50).grid(row=1, column=1, pady=3)
        ttk.Button(frame, text="Browse…", command=self._browse).grid(row=1, column=2, padx=(4, 0))
        buttons = ttk.Frame(frame)
        buttons.grid(row=2, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=2)
        ttk.Button(buttons, text="Add", command=self._ok).pack(side=tk.RIGHT, padx=2)
        self.bind("<Return>", lambda _e: self._ok())
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()

    def _browse(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="Folder to index")
        if folder:
            self.folder.set(str(Path(folder)))
            if not self.name.get().strip():
                self.name.set(Path(folder).name)

    def _ok(self) -> None:
        if self.name.get().strip() and self.folder.get().strip():
            self.result = (self.name.get().strip(), self.folder.get().strip())
            self.destroy()


def main() -> None:
    # One manager window per user: a second launch (double-click, Novous's button) just says so.
    from rag_memory.manager.registry import registry_path

    lock = runtime.FileLock(registry_path().parent / "manager.lock")
    if not lock.acquire():
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("RAG-Memory", "The RAG-Memory Manager is already open.", parent=root)
        root.destroy()
        return
    try:
        app = ManagerApp()
        app.mainloop()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
