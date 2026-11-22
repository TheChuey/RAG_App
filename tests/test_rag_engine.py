"""RAG engine tests (moved from Novous's tests/test_tools_and_components.py).

The module-level service objects the tests patch come from ``_shared`` (a service
built on a throwaway home), since importing ``logic_ragMemory`` no longer builds one.
"""

import json
import os
import sqlite3
import tempfile
import threading
import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import fitz

from rag_memory import logic_ragMemory
from _shared import document_indexer, document_scanner, rag_config, rag_database, rag_memory

indexer = document_indexer
scanner = document_scanner
_chunk_text = indexer._chunk_text


class TestRagService(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.temp_path = Path(self.temp_dir.name)
        self.database_patch = patch.object(
            rag_database, "DATABASE_PATH", self.temp_path / "knowledge.sqlite3"
        )
        self.rag_config_path_patch = patch.object(
            rag_config, "CONFIG_PATH", self.temp_path / "rag_config.json"
        )
        self.rag_data_dir_patch = patch.object(
            rag_config, "DATA_DIR", self.temp_path / "rag-data"
        )
        self.database_patch.start()
        self.rag_config_path_patch.start()
        self.rag_data_dir_patch.start()
        self.addCleanup(self.database_patch.stop)
        self.addCleanup(self.rag_config_path_patch.stop)
        self.addCleanup(self.rag_data_dir_patch.stop)
        rag_database.initialize()
        knowledge_folder = self.temp_path / "knowledge"
        knowledge_folder.mkdir()
        rag_config._write_config({
            "knowledge_bases": [{
                "id": "test",
                "name": "Test Knowledge",
                "path": str(knowledge_folder),
                "active": True,
                "legacy_index": True,
            }],
            "selected_knowledge_base": "test",
        })

    def test_document_crud_and_semantic_search(self):
        rag_database.replace_document(
            "workspace/Knowledge Base/guide.md",
            1,
            12,
            "2025-01-01T00:00:00+00:00",
            [
                ("cats and kittens", [1.0, 0.0]),
                ("space and planets", [0.0, 1.0]),
            ],
        )
        with patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.9, 0.1]]}):
            result = rag_memory.search_knowledge_base("cats", top_k=1)

        self.assertEqual(result["results"][0]["content"], "cats and kittens")
        self.assertEqual(rag_memory.list_documents()[0]["chunks"], 2)
        self.assertTrue(rag_memory.delete_document("workspace/Knowledge Base/guide.md")["deleted"])
        self.assertEqual(rag_memory.list_documents(), [])

    def test_stale_document_cleanup_normalizes_path_separators(self):
        rag_database.replace_document(
            "workspace\\Knowledge Base\\keep.md", 1, 1, "now", []
        )
        rag_database.replace_document(
            "workspace/Knowledge Base/remove.md", 1, 1, "now", []
        )

        removed = rag_database.delete_documents_under(
            "workspace/Knowledge Base",
            {"workspace/Knowledge Base/keep.md"},
        )

        self.assertEqual(removed, ["workspace/Knowledge Base/remove.md"])
        self.assertEqual(
            [item["path"] for item in rag_database.list_documents()],
            ["workspace\\Knowledge Base\\keep.md"],
        )

    def test_chunking_preserves_text_and_bounds_chunk_size(self):
        text = ("line of knowledge\n\n" * 120).strip()

        chunks = _chunk_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1400 for chunk in chunks))
        self.assertTrue(all(chunk in text for chunk in chunks))

    def test_configured_folder_is_scanned_and_root_change_purges_old_entries(self):

        first = self.temp_path / "first"
        second = self.temp_path / "second"
        first.mkdir()
        second.mkdir()
        (first / "a.md").write_text("alpha", encoding="utf-8")
        (second / "b.md").write_text("beta", encoding="utf-8")
        embed = {"embeddings": [[0.1, 0.2]]}
        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "rag_config.json"), \
                patch("rag_memory.logic_ragMemory.ollama.embed", return_value=embed):
            self.assertEqual(
                rag_memory.set_rag_folder(str(first))["path"], str(first.resolve())
            )
            result = indexer.scan_knowledge_base()
            self.assertEqual(result["indexed"], 1)
            self.assertEqual(
                [d["path"] for d in rag_memory.list_documents()],
                [(first / "a.md").resolve().as_posix()],
            )

            rag_memory.set_rag_folder(str(second))
            result = indexer.scan_knowledge_base()
            self.assertEqual(len(result["removed"]), 1)
            self.assertEqual(
                [d["path"] for d in rag_memory.list_documents()],
                [(second / "b.md").resolve().as_posix()],
            )

            cleared = rag_memory.clear_rag_index()
            self.assertEqual(cleared["removed"], 1)
            self.assertEqual(cleared["documents"], 0)

    def test_manual_text_is_added_listed_and_deleted(self):
        with patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.1, 0.2]]}):
            result = rag_memory.add_text_document("  My   note ", "some knowledge")
        self.assertEqual(result["path"], "manual:My note")
        overview = rag_memory.get_rag_overview()
        self.assertEqual(overview["types"], {"manual": 1})
        self.assertEqual(overview["files"][0]["chunks"], 1)
        with self.assertRaises(ValueError):
            rag_memory.add_text_document("", "text")
        with self.assertRaises(ValueError):
            rag_memory.add_text_document("title", "   ")
        rag_memory.delete_document("manual:My note")
        self.assertEqual(rag_memory.get_rag_overview()["documents"], 0)

    def test_invalid_rag_folder_is_rejected_without_default_folder(self):
        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "rag_config.json"):
            with self.assertRaises(ValueError):
                rag_memory.set_rag_folder(str(self.temp_path / "missing"))
            with self.assertRaises(ValueError):
                rag_memory.set_rag_folder("relative/path")
            with self.assertRaisesRegex(ValueError, "required"):
                rag_memory.set_rag_folder("")

    def test_scanner_warns_and_retries_when_configured_folder_is_missing(self):
        stop_event = Mock()
        stop_event.is_set.side_effect = [False, True]

        with patch.object(
            scanner, "get_scan_job", return_value={"status": "idle"},
        ), patch.object(
            scanner, "start_scan_job",
            side_effect=FileNotFoundError("The RAG folder does not exist: missing"),
        ), patch.object(indexer, "stop_event", stop_event), \
                patch.object(logic_ragMemory.LOGGER, "warning") as warning, \
                patch.object(logic_ragMemory.LOGGER, "exception") as exception:
            scanner._scanner_loop()

        warning.assert_called_once()
        self.assertIn("Check the configured path", warning.call_args.args[0])
        self.assertEqual(
            str(warning.call_args.args[1]),
            "The RAG folder does not exist: missing",
        )
        stop_event.wait.assert_called_once_with(scanner.SCAN_INTERVAL_SECONDS)
        exception.assert_not_called()

    def test_named_knowledge_bases_keep_indexes_and_archived_records_separate(self):
        first_folder = self.temp_path / "first"
        second_folder = self.temp_path / "second"
        first_folder.mkdir()
        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "rag_config.json"), \
                patch.object(rag_config, "DATA_DIR", self.temp_path / "rag-data"), \
                patch.object(scanner, "JOB_PATH", self.temp_path / "missing-folder-job.json"), \
                patch.object(scanner, "_job", {"status": "idle"}), \
                patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.1, 0.2]]}), \
                patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.1, 0.2]]}):
            first = rag_memory.add_rag_base("Business Decisions", str(first_folder))
            second = rag_memory.add_rag_base("Marketing", str(second_folder))
            rag_memory.add_text_document("Decision notes", "business knowledge", first["id"])
            rag_memory.add_text_document("Campaign notes", "marketing knowledge", second["id"])

            self.assertEqual(rag_memory.list_documents(first["id"])[0]["path"], "manual:Decision notes")
            self.assertEqual(rag_memory.list_documents(second["id"])[0]["path"], "manual:Campaign notes")
            self.assertEqual(rag_memory.get_rag_status(second["id"])["name"], "Marketing")
            self.assertFalse(second["exists"])
            self.assertEqual(
                rag_memory.search_knowledge_base("marketing", top_k=1)["results"][0]["content"],
                "marketing knowledge",
            )
            first_results = rag_memory.search_knowledge_base(
                "decision", top_k=1, base_id=first["id"]
            )["results"]
            self.assertEqual(first_results[0]["content"], "business knowledge")
            self.assertEqual(rag_memory.clear_rag_index(second["id"])["removed"], 1)
            self.assertEqual(len(rag_memory.list_documents(first["id"])), 1)
            self.assertEqual(rag_memory.list_documents(second["id"]), [])
            with self.assertRaises(FileNotFoundError):
                rag_memory.start_rag_scan(second["id"])
            self.assertEqual(rag_memory.get_rag_scan_job()["status"], "unavailable")

            rag_memory.archive_rag_base(first["id"])
            archived = next(
                item for item in rag_memory.list_rag_bases()
                if item["id"] == first["id"]
            )
            self.assertFalse(archived["active"])
            self.assertEqual(archived["path"], str(first_folder.resolve()))
            self.assertEqual(archived["documents"], 1)
            archived_results = rag_memory.search_knowledge_base(
                "decision", top_k=1, base_id=first["id"]
            )
            self.assertEqual(archived_results["knowledge_base_id"], first["id"])
            self.assertEqual(
                archived_results["results"][0]["content"],
                "business knowledge",
            )

    def test_default_configuration_migrates_to_a_named_legacy_branch(self):
        folder = self.temp_path / "OLC500"
        folder.mkdir()
        rag_config._write_config({
            "knowledge_base_path": str(folder),
            "knowledge_bases": [
                {
                    "id": "default",
                    "name": "Default Knowledge Base",
                    "path": str(folder),
                    "active": True,
                    "legacy_index": True,
                },
                {
                    "id": "named",
                    "name": "OLC500",
                    "path": str(folder),
                    "active": True,
                    "legacy_index": False,
                },
            ],
            "selected_knowledge_base": "named",
        })

        bases = rag_config.list_knowledge_bases()
        legacy = next(base for base in bases if base["id"] == "default")
        self.assertEqual(legacy["name"], "OLC500 (legacy index)")
        self.assertTrue(legacy["legacy_index"])
        self.assertNotIn("Default Knowledge Base", [base["name"] for base in bases])
        renamed = rag_config.rename_knowledge_base("default", "Historical OLC500")
        self.assertEqual(renamed["name"], "Historical OLC500")
        self.assertEqual(
            rag_config.get_knowledge_base("default")["name"],
            "Historical OLC500",
        )
        self.assertNotIn("knowledge_base_path", json.loads(
            rag_config.CONFIG_PATH.read_text(encoding="utf-8")
        ))

    def test_empty_configuration_has_no_implicit_default_branch(self):
        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "empty_config.json"):
            rag_config._write_config({"knowledge_bases": []})
            self.assertEqual(rag_config.list_knowledge_bases(), [])
            with self.assertRaisesRegex(ValueError, "No knowledge source"):
                rag_config.selected_knowledge_base_id()

    def test_deleting_legacy_branch_removes_its_index_not_folder(self):
        folder = self.temp_path / "legacy-branch"
        folder.mkdir()
        source_file = folder / "keep.txt"
        source_file.write_text("Keep this source file.", encoding="utf-8")
        legacy_database = self.temp_path / "legacy-index.sqlite3"
        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "legacy_config.json"), \
                patch.object(rag_database, "DATABASE_PATH", legacy_database), \
                patch.object(scanner, "_job", {"status": "idle"}):
            rag_config._write_config({
                "knowledge_bases": [{
                    "id": "legacy",
                    "name": "Legacy source",
                    "path": str(folder),
                    "active": True,
                    "legacy_index": True,
                }],
                "selected_knowledge_base": "legacy",
            })
            rag_database.initialize()
            rag_database.replace_document(
                "manual:notes", 0, 1, "now", [("saved", [0.1, 0.2])]
            )

            result = rag_memory.delete_rag_base("legacy")

        self.assertEqual(result["documents_removed"], 1)
        self.assertFalse(legacy_database.exists())
        self.assertTrue(source_file.exists())

    def test_named_branch_can_be_renamed_and_deleted_without_deleting_folder(self):
        folder = self.temp_path / "branch-files"
        folder.mkdir()
        source_file = folder / "keep.txt"
        source_file.write_text("Do not delete this file.", encoding="utf-8")
        with patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.1, 0.2]]}):
            base = rag_memory.add_rag_base("Course branch", str(folder))
            rag_memory.add_text_document("notes", "indexed knowledge", base["id"])

        database_file = rag_config.database_path(base["id"])
        self.assertTrue(database_file.is_file())
        renamed = rag_memory.rename_rag_base(base["id"], "Leadership course")
        self.assertEqual(renamed["name"], "Leadership course")
        self.assertEqual(renamed["path"], str(folder.resolve()))
        result = rag_memory.delete_rag_base(base["id"])

        self.assertEqual(result["name"], "Leadership course")
        self.assertEqual(result["documents_removed"], 1)
        self.assertFalse(result["folder_deleted"])
        self.assertEqual(source_file.read_text(encoding="utf-8"), "Do not delete this file.")
        self.assertFalse(database_file.exists())
        self.assertNotIn(base["id"], {entry["id"] for entry in rag_memory.list_rag_bases()})

    def test_deleting_paused_branch_cancels_scheduled_resume(self):
        folder = self.temp_path / "paused-branch"
        folder.mkdir()
        base = rag_memory.add_rag_base("Paused source", str(folder))
        job = {
            "status": "paused",
            "base_id": base["id"],
            "resume_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        }
        with patch.object(scanner, "JOB_PATH", self.temp_path / "paused_job.json"), \
                patch.object(scanner, "_job", job), \
                patch.object(scanner, "_job_thread", None), \
                patch.object(scanner, "_stop_requested", threading.Event()), \
                patch.object(scanner, "_pause_requested", threading.Event()), \
                patch.object(scanner, "_resume_event", threading.Event()), \
                patch.object(scanner, "_error_decision_event", threading.Event()):
            result = rag_memory.delete_rag_base(base["id"])

            self.assertTrue(result["deleted"])
            self.assertEqual(scanner.get_scan_job()["status"], "stopped")
            self.assertIsNone(scanner.get_scan_job()["resume_at"])
            self.assertNotIn(base["id"], scanner.get_scan_job()["stopped_base_ids"])

    def test_scan_error_choice_can_skip_one_file_or_skip_all(self):
        folder = self.temp_path / "error-policy"
        folder.mkdir()
        (folder / "first.md").write_text("first", encoding="utf-8")
        (folder / "second.md").write_text("second", encoding="utf-8")
        decisions = iter(["skip", "skip_all"])
        with patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(indexer, "index_file", side_effect=ValueError("parse failed")):
            result = indexer._scan_knowledge_base(
                False,
                "test",
                None,
                None,
                lambda path, error: next(decisions),
            )

        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["skipped"]), 2)
        self.assertTrue(all(item["status"] == "skipped" for item in result["skipped"]))

    def test_scan_error_can_retry_same_file(self):
        folder = self.temp_path / "retry-error"
        folder.mkdir()
        (folder / "retry.md").write_text("retry", encoding="utf-8")
        decisions = iter(["retry"])
        with patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(
                    indexer,
                    "index_file",
                    side_effect=[ValueError("temporary failure"), {"status": "indexed"}],
                ) as index_file:
            result = indexer._scan_knowledge_base(
                False,
                "test",
                None,
                None,
                lambda path, error: next(decisions),
            )

        self.assertEqual(index_file.call_count, 2)
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(result["errors"], [])

    def test_oversized_files_are_skipped_without_asking(self):
        folder = self.temp_path / "oversized"
        folder.mkdir()
        (folder / "big.md").write_text("x" * 20, encoding="utf-8")
        (folder / "small.md").write_text("small", encoding="utf-8")
        decider = Mock()
        with patch.object(indexer, "MAX_DOCUMENT_BYTES", 10), \
                patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(indexer, "index_file", return_value={"status": "indexed"}) as index_file:
            result = indexer._scan_knowledge_base(False, "test", None, None, decider)

        decider.assert_not_called()
        self.assertEqual(index_file.call_count, 1)
        self.assertEqual(result["discovered"], 1)
        self.assertEqual([Path(item["path"]).name for item in result["skipped"]], ["big.md"])
        self.assertIn("indexing limit", result["skipped"][0]["error"])

    def test_google_docs_links_produce_a_warning_not_an_error(self):
        folder = self.temp_path / "google"
        folder.mkdir()
        (folder / "About me.gdoc").write_text('{"doc_id": "abc"}', encoding="utf-8")
        (folder / "Budget.gsheet").write_text('{"doc_id": "def"}', encoding="utf-8")
        (folder / "notes.md").write_text("notes", encoding="utf-8")
        with patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(indexer, "index_file", return_value={"status": "indexed"}) as index_file:
            result = indexer._scan_knowledge_base(False, "test", None, None, None)

        self.assertEqual(index_file.call_count, 1)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["skipped"], [])
        [warning] = result["warnings"]
        self.assertIn("2 Google Docs/Sheets/Slides file(s) cannot be indexed", warning["message"])
        self.assertIn("File > Download", warning["message"])
        self.assertEqual(sorted(Path(path).name for path in warning["paths"]), ["About me.gdoc", "Budget.gsheet"])
        # Saved with the source, so its views show it after other sources are scanned.
        self.assertEqual(rag_memory.get_rag_status("test")["warnings"], result["warnings"])
        [base] = rag_memory.list_rag_bases()
        self.assertEqual(base["warnings"], result["warnings"])

    @unittest.skipUnless(os.name == "nt", "hidden file attributes are Windows-only")
    def test_hidden_system_files_are_not_indexed(self):
        import subprocess

        folder = self.temp_path / "hidden"
        folder.mkdir()
        (folder / "desktop.ini").write_text("[.ShellClassInfo]", encoding="utf-8")
        (folder / "notes.md").write_text("notes", encoding="utf-8")
        subprocess.run(["attrib", "+h", str(folder / "desktop.ini")], check=True)
        with patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(indexer, "index_file", return_value={"status": "indexed"}) as index_file:
            result = indexer._scan_knowledge_base(False, "test", None, None, None)

        self.assertEqual(result["discovered"], 1)
        self.assertEqual(index_file.call_args.args[0].name, "notes.md")

    def test_folder_coverage_shows_every_file_with_its_folder_and_status(self):
        folder = self.temp_path / "coverage"
        (folder / "week 1" / "deep").mkdir(parents=True)
        (folder / ".git").mkdir()
        (folder / ".git" / "config.md").write_text("not a document", encoding="utf-8")
        (folder / "top.md").write_text("top", encoding="utf-8")
        (folder / "week 1" / "kept.md").write_text("kept", encoding="utf-8")
        (folder / "week 1" / "edited.md").write_text("before", encoding="utf-8")
        (folder / "week 1" / "deep" / "gone.md").write_text("gone soon", encoding="utf-8")
        (folder / "week 1" / "Budget.gsheet").write_text("{}", encoding="utf-8")
        (folder / "week 1" / "photo.png").write_bytes(b"png")
        (folder / "week 1" / "big.txt").write_text("x" * 50, encoding="utf-8")
        embed = {"embeddings": [[0.1, 0.2]]}
        with patch("rag_memory.logic_ragMemory.ollama.embed", return_value=embed), \
                patch.object(indexer, "MAX_DOCUMENT_BYTES", 40), \
                patch.object(indexer, "SCAN_FILE_DELAY_SECONDS", 0):
            rag_memory.set_rag_folder(str(folder))
            indexer.scan_knowledge_base()
            rag_memory.add_text_document("Pasted note", "some knowledge")
        # After the scan: one file edited, one deleted and one added.
        (folder / "week 1" / "edited.md").write_text("after the edit", encoding="utf-8")
        (folder / "week 1" / "deep" / "gone.md").unlink()
        (folder / "week 1" / "deep" / "new.md").write_text("new", encoding="utf-8")

        with patch.object(indexer, "MAX_DOCUMENT_BYTES", 40):
            coverage = rag_memory.get_folder_coverage()

        by_name = {item["name"]: item for item in coverage["files"]}
        self.assertEqual({name: item["status"] for name, item in by_name.items()}, {
            "top.md": "indexed", "kept.md": "indexed", "edited.md": "changed", "gone.md": "gone",
            "new.md": "pending", "Budget.gsheet": "google_link", "photo.png": "unsupported",
            "big.txt": "too_large", "Pasted note": "added_text",
        })
        self.assertEqual(by_name["top.md"]["folder"], "")
        self.assertEqual(by_name["kept.md"]["folder"], "week 1")
        self.assertEqual((by_name["new.md"]["folder"], by_name["new.md"]["relative"]),
                         ("week 1/deep", "week 1/deep/new.md"))
        self.assertEqual(by_name["gone.md"]["folder"], "week 1/deep")
        self.assertEqual(by_name["kept.md"]["chunks"], 1)
        self.assertIn("Images", by_name["photo.png"]["reason"])
        self.assertIn("File > Download", by_name["Budget.gsheet"]["reason"])
        self.assertTrue(coverage["folder_checked"])
        self.assertFalse(coverage["truncated"])
        self.assertEqual(coverage["counts"]["indexed"], 2)
        self.assertIn(".xlsx", coverage["supported_types"])

    def test_folder_coverage_explains_files_that_failed_in_the_last_scan(self):
        folder = self.temp_path / "failing"
        folder.mkdir()
        (folder / "ok.md").write_text("fine", encoding="utf-8")
        (folder / "broken.md").write_text("bad", encoding="utf-8")
        real_index_file = indexer.index_file

        def index_file(path, *args, **kwargs):
            if path.name == "broken.md":
                raise RuntimeError("parser exploded")
            return real_index_file(path, *args, **kwargs)

        with patch("rag_memory.logic_ragMemory.ollama.embed", return_value={"embeddings": [[0.1, 0.2]]}), \
                patch.object(indexer, "SCAN_FILE_DELAY_SECONDS", 0), \
                patch.object(indexer, "index_file", side_effect=index_file):
            rag_memory.set_rag_folder(str(folder))
            result = indexer.scan_knowledge_base()

        self.assertEqual(len(result["errors"]), 1)
        by_name = {item["name"]: item for item in rag_memory.get_folder_coverage()["files"]}
        self.assertEqual(by_name["ok.md"]["status"], "indexed")
        self.assertEqual(by_name["broken.md"]["status"], "failed")
        self.assertIn("parser exploded", by_name["broken.md"]["reason"])

    def test_folder_coverage_without_the_folder_lists_indexed_documents_only(self):
        missing = self.temp_path / "unplugged"
        rag_config._write_config({
            "knowledge_bases": [{"id": "test", "name": "Test Knowledge", "path": str(missing),
                                 "active": True, "legacy_index": True}],
            "selected_knowledge_base": "test",
        })
        rag_database.replace_document((missing / "notes" / "a.md").as_posix(), 1, 5, "now", [])

        coverage = rag_memory.get_folder_coverage()

        self.assertFalse(coverage["folder_checked"])
        [item] = coverage["files"]
        self.assertEqual((item["status"], item["folder"], item["name"]), ("indexed", "notes", "a.md"))

    def test_xlsx_is_indexed_and_doc_needs_microsoft_word(self):
        folder = self.temp_path / "types"
        folder.mkdir()
        for name in ("sheet.xlsx", "old.doc", "old.xls"):
            (folder / name).write_bytes(b"x")

        with patch.object(logic_ragMemory, "word_available", return_value=True):
            categories = {path.name: category for path, category, _ in indexer.walk_source(folder)}
        self.assertEqual(categories, {"sheet.xlsx": "candidate", "old.doc": "candidate", "old.xls": "unsupported"})
        self.assertIn("save it as .xlsx", indexer.unsupported_reason(".xls"))

        with patch.object(logic_ragMemory, "word_available", return_value=False):
            categories = {path.name: category for path, category, _ in indexer.walk_source(folder)}
            self.assertEqual(categories["old.doc"], "unsupported")
            self.assertIn("Microsoft Word", indexer.unsupported_reason(".doc"))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                indexer._document_text(folder / "old.doc", b"x")

    def test_doc_conversion_through_word_reports_failures_clearly(self):
        import subprocess

        doc = self.temp_path / "old.doc"

        def converted(command, **kwargs):
            Path(command[-1]).write_bytes(b"DOCX")
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch.object(logic_ragMemory, "word_available", return_value=True):
            with patch("subprocess.run", side_effect=converted) as run:
                self.assertEqual(indexer._word_to_docx(doc, b"DOC"), b"DOCX")
            self.assertEqual(run.call_args.args[0][1:3], ["-m", "rag_memory.word_convert"])
            self.assertEqual(run.call_args.kwargs["timeout"], indexer.WORD_TIMEOUT_SECONDS)
            failed = subprocess.CompletedProcess([], 1, "", "com_error: The file appears to be corrupted.")
            with patch("subprocess.run", return_value=failed):
                with self.assertRaisesRegex(RuntimeError, "could not convert old.doc: com_error: The file appears"):
                    indexer._word_to_docx(doc, b"DOC")
            with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("word", 120)):
                with self.assertRaisesRegex(RuntimeError, "did not convert old.doc within"):
                    indexer._word_to_docx(doc, b"DOC")
        with patch.object(logic_ragMemory, "word_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Microsoft Word"):
                indexer._word_to_docx(doc, b"DOC")

    @unittest.skipUnless(os.environ.get("RAG_TEST_WORD") == "1", "set RAG_TEST_WORD=1 to run Microsoft Word")
    def test_doc_text_is_read_through_microsoft_word(self):
        import subprocess
        import sys

        doc = self.temp_path / "legacy.doc"
        # Word is driven from a separate process here too, like the indexer does.
        make_doc = (
            "import sys, pythoncom, win32com.client\n"
            "pythoncom.CoInitialize()\n"
            "word = win32com.client.DispatchEx('Word.Application')\n"
            "try:\n"
            "    document = word.Documents.Add()\n"
            "    document.Content.Text = 'Quarterly budget ratios for the legacy report.'\n"
            "    document.SaveAs2(sys.argv[1], FileFormat=0)  # wdFormatDocument97 (.doc)\n"
            "    document.Close(0)\n"
            "finally:\n"
            "    word.Quit(0)\n"
        )
        subprocess.run([sys.executable, "-c", make_doc, str(doc)], check=True, timeout=180)

        self.assertIn("Quarterly budget ratios", indexer._document_text(doc))

    def test_scan_progress_reports_each_file_phase(self):
        folder = self.temp_path / "phases"
        folder.mkdir()
        (folder / "notes.md").write_text("phase text", encoding="utf-8")
        updates = []
        with patch.object(indexer, "knowledge_base_folder", return_value=folder), \
                patch.object(rag_config, "database_context", return_value=nullcontext()), \
                patch.object(rag_database, "initialize"), \
                patch.object(indexer, "_purge_previous_folder", return_value=[]), \
                patch.object(rag_database, "delete_documents_under", return_value=[]), \
                patch.object(rag_database, "document_metadata", return_value=None), \
                patch.object(rag_database, "replace_document"), \
                patch.object(indexer, "_embed", return_value=[[0.1, 0.2]]):
            result = indexer._scan_knowledge_base(
                False, "test", lambda **changes: updates.append(changes), None, None
            )

        self.assertEqual(result["indexed"], 1)
        phases = [update["phase"] for update in updates if update.get("phase")]
        self.assertEqual(phases, ["embedding"])
        self.assertEqual(updates[-1]["phase"], "")

    def test_scan_error_decision_endpoint_state_can_skip_all(self):
        decision_event = threading.Event()
        job = {
            "status": "awaiting_decision",
            "error_mode": "ask",
            "pending_error": {"path": "problem.pdf", "error": "parser failed"},
        }
        with patch.object(scanner, "_job", job), \
                patch.object(scanner, "_error_decision_event", decision_event):
            updated = scanner.decide_scan_error("skip_all")

        self.assertEqual(updated["status"], "running")
        self.assertEqual(updated["error_mode"], "skip_all")
        self.assertTrue(decision_event.is_set())
        with patch.object(scanner, "_job", {"status": "running"}):
            with self.assertRaisesRegex(ValueError, "no indexing error"):
                scanner.decide_scan_error("skip")

    def test_source_names_are_unique_across_archived_branches(self):
        one = self.temp_path / "one"
        two = self.temp_path / "two"
        one.mkdir()
        two.mkdir()
        first = rag_config.add_knowledge_base("First", str(one))
        rag_config.archive_knowledge_base(first["id"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            rag_config.add_knowledge_base("First", str(two))
        with self.assertRaisesRegex(ValueError, "reserved"):
            rag_config.add_knowledge_base("Default Knowledge Base", str(two))

    def test_scan_job_can_pause_schedule_resume_and_persist_progress(self):

        folder = self.temp_path / "scheduled"
        folder.mkdir()
        entered_scan = threading.Event()
        pause_gate = threading.Event()
        finished_scan = threading.Event()
        resume_time = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()

        def controlled_scan(**kwargs):
            kwargs["progress"](discovered=2, completed=0, current="first.md")
            entered_scan.set()
            pause_gate.wait(2)
            kwargs["pause_point"]()
            kwargs["progress"](completed=1, indexed=1, current="")
            finished_scan.set()
            return {"errors": [], "removed": []}

        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "scan_config.json"), \
                patch.object(scanner, "JOB_PATH", self.temp_path / "rag_scan_job.json"), \
                patch.object(scanner, "_job", {"status": "idle"}), \
                patch.object(scanner, "_job_thread", None), \
                patch.object(indexer, "scan_knowledge_base", side_effect=controlled_scan), \
                patch.object(rag_config, "DATA_DIR", self.temp_path / "rag-data"):
            base = rag_config.add_knowledge_base("Scheduled", str(folder))
            base_id = base["id"]
            scanner.start_scan_job(base_id)
            self.assertTrue(entered_scan.wait(2))
            scanner.pause_scan_job()
            pause_gate.set()
            deadline = datetime.now() + timedelta(seconds=2)
            while scanner.get_scan_job()["status"] != "paused" and datetime.now() < deadline:
                threading.Event().wait(0.01)
            self.assertEqual(scanner.get_scan_job()["status"], "paused")

            scanner.schedule_scan_resume(resume_time)
            saved = json.loads((self.temp_path / "rag_scan_job.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["resume_at"], resume_time)
            scanner.resume_scan_job()
            self.assertTrue(finished_scan.wait(2))
            thread = scanner._job_thread
            if thread:
                thread.join(2)
            self.assertEqual(scanner.get_scan_job()["status"], "completed")
            self.assertIsNone(scanner.get_scan_job()["resume_at"])

    def test_stopping_scan_wakes_worker_and_blocks_automatic_restarts(self):
        folder = self.temp_path / "stopping"
        folder.mkdir()
        entered_scan = threading.Event()
        stop_gate = threading.Event()

        def controlled_scan(**kwargs):
            entered_scan.set()
            stop_gate.wait(2)
            kwargs["pause_point"]()
            self.fail("scan continued after it was stopped")

        with patch.object(rag_config, "CONFIG_PATH", self.temp_path / "stop_config.json"), \
                patch.object(scanner, "JOB_PATH", self.temp_path / "rag_scan_job.json"), \
                patch.object(scanner, "_job", {"status": "idle"}), \
                patch.object(scanner, "_job_thread", None), \
                patch.object(scanner, "_stop_requested", threading.Event()), \
                patch.object(scanner, "_pause_requested", threading.Event()), \
                patch.object(scanner, "_resume_event", threading.Event()), \
                patch.object(scanner, "_error_decision_event", threading.Event()), \
                patch.object(indexer, "scan_knowledge_base", side_effect=controlled_scan), \
                patch.object(rag_config, "DATA_DIR", self.temp_path / "rag-data"), \
                patch.object(rag_config, "list_knowledge_bases", return_value=[
                    {"id": "stopping", "active": True}
                ]):
            scanner._resume_event.set()
            base = rag_config.add_knowledge_base("Stopping", str(folder))
            scanner.start_scan_job(base["id"])
            self.assertTrue(entered_scan.wait(2))
            result = scanner.stop_scan_job()
            stop_gate.set()
            thread = scanner._job_thread
            if thread:
                thread.join(2)

            self.assertEqual(result["status"], "stopping")
            self.assertEqual(scanner.get_scan_job()["status"], "stopped")
            self.assertIn(base["id"], scanner.get_scan_job()["stopped_base_ids"])
            self.assertFalse(thread and thread.is_alive())
            deleted = rag_memory.delete_rag_base(base["id"])
            self.assertTrue(deleted["deleted"])
            self.assertNotIn(base["id"], scanner.get_scan_job()["stopped_base_ids"])

if __name__ == "__main__":
    unittest.main()


class TestEmbeddingSpace(unittest.TestCase):
    def test_vector_search_rejects_index_from_another_embedding_size(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            service = logic_ragMemory.create_rag_memory(temp_dir)
            branch = service.add_rag_base("Leadership", temp_dir)
            with patch.object(
                logic_ragMemory.ollama, "embed",
                return_value={"embeddings": [[1.0, 0.0, 0.0]]},
            ):
                service.add_text_document("notes", "Compatible evidence", branch["id"])
            with patch.object(
                logic_ragMemory.ollama, "embed",
                return_value={"embeddings": [[1.0, 0.0]]},
            ), self.assertRaisesRegex(RuntimeError, "reindex"):
                service.search_knowledge_base("leadership")


def fake_embed(model, input):
    """Deterministic 3-d vectors: 'alpha' texts point one way, everything else another."""
    texts = [input] if isinstance(input, str) else input
    return {"embeddings": [[1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0] for text in texts]}


class TestRagChromaStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp_dir.cleanup)
        self.home = Path(self.temp_dir.name) / "home"
        self.folder = Path(self.temp_dir.name) / "docs"
        self.folder.mkdir()
        embed_patch = patch.object(logic_ragMemory.ollama, "embed", side_effect=fake_embed)
        embed_patch.start()
        self.addCleanup(embed_patch.stop)
        self.service = logic_ragMemory.create_rag_memory(self.home)

    def test_index_search_and_delete_round_trip(self):
        source = self.service.add_rag_base("Docs", str(self.folder))
        (self.folder / "a.md").write_text("alpha facts", encoding="utf-8")
        (self.folder / "b.md").write_text("beta facts", encoding="utf-8")

        result = self.service.indexer.scan_knowledge_base(base_id=source["id"])
        self.assertEqual(result["indexed"], 2)
        self.assertEqual(
            [item["chunks"] for item in self.service.list_documents(source["id"])], [1, 1]
        )

        hits = self.service.search_knowledge_base("alpha question", top_k=2, base_id=source["id"])
        self.assertEqual(Path(hits["results"][0]["path"]).name, "a.md")
        self.assertAlmostEqual(hits["results"][0]["score"], 1.0, places=5)
        self.assertEqual(hits["skipped_incompatible_chunks"], 0)

        document = self.service.get_document(hits["results"][0]["path"], source["id"])
        self.assertEqual(document["chunks_data"][0]["content"], "alpha facts")
        self.assertEqual(len(document["chunks_data"][0]["embedding"]), 3)

        (self.folder / "a.md").unlink()
        rescan = self.service.indexer.scan_knowledge_base(base_id=source["id"])
        self.assertEqual(len(rescan["removed"]), 1)
        hits = self.service.search_knowledge_base("alpha question", top_k=5, base_id=source["id"])
        self.assertEqual([Path(hit["path"]).name for hit in hits["results"]], ["b.md"])

        cleared = self.service.clear_rag_index(source["id"])
        self.assertEqual(cleared["removed"], 1)
        self.assertEqual(cleared["chunks"], 0)

    def test_factory_keeps_all_state_under_its_home(self):
        source = self.service.add_rag_base("Docs", str(self.folder))
        self.service.add_text_document("note", "alpha note", source["id"])

        self.assertTrue((self.home / "rag_config.json").is_file())
        self.assertTrue((self.home / "data" / "rag_indexes" / f"{source['id']}.sqlite3").is_file())
        self.assertTrue((self.home / "data" / "rag_indexes" / "chroma").is_dir())
        self.assertNotEqual(self.service.config.CONFIG_PATH, rag_config.CONFIG_PATH)

    def test_deleting_a_source_removes_its_vectors(self):
        source = self.service.add_rag_base("Docs", str(self.folder))
        self.service.add_text_document("note", "alpha note", source["id"])
        self.service.delete_rag_base(source["id"])

        again = self.service.add_rag_base("Docs again", str(self.folder))
        with self.service.config.database_context(again["id"]):
            self.assertEqual(self.service.database.list_chunks(), [])
        self.assertFalse(
            (self.home / "data" / "rag_indexes" / f"{source['id']}.sqlite3").exists()
        )

    def test_legacy_json_chunks_migrate_into_chroma_without_embedding(self):
        source_id = "0123456789abcdef"
        self.home.mkdir(parents=True)
        (self.home / "rag_config.json").write_text(json.dumps({
            "knowledge_bases": [{
                "id": source_id, "name": "Old", "path": str(self.folder),
                "active": True, "legacy_index": False,
            }],
            "selected_knowledge_base": source_id,
        }), encoding="utf-8")
        manifest = self.home / "data" / "rag_indexes" / f"{source_id}.sqlite3"
        manifest.parent.mkdir(parents=True)
        connection = sqlite3.connect(manifest)
        connection.executescript(
            """
            CREATE TABLE documents (path TEXT PRIMARY KEY, modified_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL, indexed_at TEXT NOT NULL);
            CREATE TABLE chunks (path TEXT NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL, content TEXT NOT NULL, embedding TEXT NOT NULL,
                PRIMARY KEY (path, chunk_index));
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO documents VALUES ('old.md', 1, 10, '2025-01-01T00:00:00+00:00');
            INSERT INTO chunks VALUES ('old.md', 0, 'alpha legacy', '[1.0,0.0,0.0]');
            INSERT INTO chunks VALUES ('old.md', 1, 'beta legacy', '[0.0,1.0,0.0]');
            """
        )
        connection.commit()
        connection.close()

        with patch.object(logic_ragMemory.ollama, "embed", side_effect=fake_embed) as embed:
            documents = self.service.list_documents(source_id)
            embed.assert_not_called()
        self.assertEqual(documents[0]["chunks"], 2)
        self.assertTrue(manifest.with_name(f"{manifest.name}.pre-chroma.bak").is_file())
        with sqlite3.connect(manifest) as check:
            tables = {row[0] for row in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertNotIn("chunks", tables)

        hits = self.service.search_knowledge_base("alpha?", top_k=1)
        self.assertEqual(hits["results"][0]["content"], "alpha legacy")


class TestPdfIndexerFallback(unittest.TestCase):
    def test_uses_pymupdf_when_docling_pdf_backend_cannot_load(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "text.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "PDF text remains searchable")
            document.save(pdf_path)
            document.close()

            converter = Mock()
            converter.convert.side_effect = ImportError("native parser unavailable")
            with patch.object(indexer, "_doc_converter", converter):
                text = indexer._document_text(pdf_path)

        self.assertIn("PDF text remains searchable", text)

    def test_reports_when_fallback_cannot_extract_pdf_text(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "image-only.pdf"
            document = fitz.open()
            document.new_page()
            document.save(pdf_path)
            document.close()

            converter = Mock()
            converter.convert.side_effect = ImportError("native parser unavailable")
            with patch.object(indexer, "_doc_converter", converter):
                with self.assertRaisesRegex(RuntimeError, "scanned PDFs require"):
                    indexer._document_text(pdf_path)


class TestCloudPlaceholderSources(unittest.TestCase):
    def test_failed_cloud_download_reports_how_to_fix_it(self):
        error = OSError(22, "Invalid argument", "notes.docx", 362)
        with patch.object(indexer, "cloud_provider", return_value="OneDrive"), \
                patch.object(indexer, "_is_cloud_placeholder", return_value=True), \
                patch.object(Path, "read_bytes", side_effect=error):
            phases = []
            with self.assertRaisesRegex(
                RuntimeError, r"File not downloaded: OneDrive.*WinError 362.*Always keep on this device"
            ):
                indexer._document_text(Path("C:/OneDrive/notes.docx"), phase=phases.append)

        self.assertEqual(phases, ["downloading from OneDrive"])

    def test_stuck_cloud_download_times_out_with_a_clear_message(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with patch.object(indexer, "cloud_provider", return_value="Google Drive"), \
                patch.object(indexer, "_is_cloud_placeholder", return_value=False), \
                patch.object(indexer, "CLOUD_DOWNLOAD_TIMEOUT_SECONDS", 0.2), \
                patch.object(Path, "read_bytes", side_effect=lambda: release.wait(5) and b""):
            phases = []
            with self.assertRaisesRegex(
                RuntimeError, r"File not downloaded: Google Drive did not deliver it within 0.2 seconds.*Available offline"
            ):
                indexer._document_text(Path("G:/My Drive/notes.docx"), phase=phases.append)

        self.assertEqual(phases, ["reading from Google Drive"])

    def test_google_drive_volume_and_onedrive_folder_are_recognised(self):
        with patch.object(logic_ragMemory, "_volume_label", side_effect=lambda anchor: {
            "G:\\": "Google Drive"
        }.get(anchor, "Windows")), patch.dict(os.environ, {"OneDrive": r"C:\Users\me\OneDrive"}):
            self.assertEqual(indexer.cloud_provider(Path(r"G:\My Drive\Resume")), "Google Drive")
            self.assertEqual(indexer.cloud_provider(Path(r"C:\Users\me\OneDrive\Docs")), "OneDrive")
            self.assertIsNone(indexer.cloud_provider(Path(r"C:\Users\me\Desktop\missing")))

    def test_docling_receives_a_stream_of_the_downloaded_bytes(self):
        from docling.datamodel.base_models import DocumentStream

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.docx"
            path.write_bytes(b"docx bytes")
            converter = Mock()
            converter.convert.return_value.document.export_to_markdown.return_value = "# Notes"
            with patch.object(indexer, "_doc_converter", converter):
                text = indexer._document_text(path)

        source = converter.convert.call_args.args[0]
        self.assertIsInstance(source, DocumentStream)
        self.assertEqual(source.name, "notes.docx")
        self.assertEqual(source.stream.read(), b"docx bytes")
        self.assertEqual(text, "# Notes")

    def test_pdf_without_text_is_parsed_again_with_ocr(self):
        plain = Mock()
        plain.convert.return_value.document.export_to_markdown.return_value = "<!-- image -->"
        ocr = Mock()
        ocr.convert.return_value.document.export_to_markdown.return_value = "Scanned words"
        phases = []
        with patch.object(indexer, "PDF_OCR", "auto"), \
                patch.object(indexer, "_doc_converter", plain), \
                patch.object(indexer, "_ocr_converter", ocr):
            text = indexer._document_text(Path("scan.pdf"), b"%PDF", phases.append)

        self.assertEqual(text, "Scanned words")
        self.assertEqual(phases, ["parsing", "parsing with OCR"])


if __name__ == "__main__":
    unittest.main()
