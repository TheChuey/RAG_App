"""Implementation registry: add/edit/remove/active, isolation rules and identity checks."""

import json
import tempfile
import unittest
from pathlib import Path

from rag_memory.manager.registry import Registry, check_identity, entry_url

ROOT = Path(__file__).resolve().parent.parent


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.registry = Registry(self.base / "implementations.json")

    def _impl_folder(self, name: str) -> Path:
        folder = self.base / name
        folder.mkdir()
        (folder / "ragmemory.json").write_text(json.dumps({"name": name, "default_port": 8765}), encoding="utf-8")
        return folder

    def test_seed_registers_this_install_as_active(self):
        self.registry.seed_default(ROOT)
        entry = self.registry.active()
        self.assertEqual(entry["id"], "primary")
        self.assertEqual(Path(entry["path"]), ROOT)
        self.registry.seed_default(ROOT)  # idempotent
        self.assertEqual(len(self.registry.implementations), 1)

    def test_second_implementation_gets_its_own_port_and_home(self):
        first = self.registry.add({"name": "Primary", "path": str(self._impl_folder("a"))})
        second = self.registry.add({"name": "Experimental", "path": str(self._impl_folder("b"))})
        self.assertEqual((first["port"], second["port"]), (8765, 8766))
        self.assertEqual(self.registry.active_id, first["id"])
        with self.assertRaisesRegex(ValueError, "already used"):
            self.registry.add({"name": "Clash", "path": str(self._impl_folder("c")), "port": 8765})
        with self.assertRaisesRegex(ValueError, "home"):
            self.registry.add({"name": "Same home", "path": first["path"], "port": 8790})

    def test_remove_forgets_entry_without_touching_files(self):
        folder = self._impl_folder("keep")
        (folder / "rag_config.json").write_text("{}", encoding="utf-8")
        entry = self.registry.add({"name": "Keep", "path": str(folder)})
        self.registry.remove(entry["id"])
        self.assertEqual(self.registry.implementations, [])
        self.assertTrue((folder / "rag_config.json").is_file())

    def test_changing_the_home_forgets_the_old_identity(self):
        entry = self.registry.add({"name": "One", "path": str(self._impl_folder("one")), "instance_id": "abc"})
        updated = self.registry.update(entry["id"], {"path": str(self._impl_folder("two"))})
        self.assertEqual(updated["instance_id"], "")
        renamed = self.registry.update(entry["id"], {"name": "Renamed"})
        self.assertEqual(renamed["path"], updated["path"])

    def test_remote_entry_has_url_and_no_port(self):
        entry = self.registry.add({"name": "Home PC", "kind": "remote", "url": "https://pc.example.ts.net/",
                                   "token_ref": "home-pc"})
        self.assertEqual(entry_url(entry), "https://pc.example.ts.net")
        with self.assertRaisesRegex(ValueError, "URL"):
            self.registry.add({"name": "Bad", "kind": "remote", "url": "pc.example"})

    def test_registry_is_persisted_and_reloaded(self):
        entry = self.registry.add({"name": "Persisted", "path": str(self._impl_folder("p"))})
        reloaded = Registry(self.registry.path)
        self.assertEqual(reloaded.get(entry["id"])["name"], "Persisted")

    def test_identity_check_blocks_a_different_knowledge_base(self):
        entry = {"kind": "local", "path": str(self.base / "x"), "port": 8765, "instance_id": "expected"}
        self.assertEqual(check_identity(entry, None), "")
        self.assertEqual(check_identity(entry, {"instance_id": "expected", "home": "whatever"}), "")
        self.assertIn("mismatch", check_identity(entry, {"instance_id": "other", "home": "D:\\other"}))
        unknown = {**entry, "instance_id": ""}
        self.assertIn("home mismatch", check_identity(unknown, {"instance_id": "z", "home": str(self.base / "y")}))
        self.assertEqual(check_identity(unknown, {"instance_id": "z", "home": str(self.base / "x")}), "")


if __name__ == "__main__":
    unittest.main()
