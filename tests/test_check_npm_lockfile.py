import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from scripts.check_npm_lockfile import find_unpinned, main

PINNED = {
    "version": "1.0.0",
    "resolved": "https://registry.npmjs.org/a/-/a-1.0.0.tgz",
    "integrity": "sha512-abc",
}


class CheckNpmLockfileTests(unittest.TestCase):
    def test_pinned_root_link_and_bundled_entries_pass(self):
        lock = {
            "packages": {
                "": {"name": "app", "version": "0.0.0"},
                "node_modules/a": PINNED,
                "node_modules/local": {"resolved": "packages/local", "link": True},
                "node_modules/a/node_modules/b": {"version": "2.0.0", "inBundle": True},
            }
        }
        self.assertEqual(find_unpinned(lock), [])

    def test_missing_resolved_or_integrity_is_reported(self):
        lock = {
            "packages": {
                "": {"name": "app"},
                "node_modules/react": {"version": "19.2.5"},
                "node_modules/zustand": {**PINNED, "integrity": ""},
            }
        }
        self.assertEqual(
            find_unpinned(lock),
            [
                "node_modules/react@19.2.5: missing resolved, integrity",
                "node_modules/zustand@1.0.0: missing integrity",
            ],
        )

    def test_lockfile_without_packages_map_fails(self):
        self.assertEqual(len(find_unpinned({"lockfileVersion": 1, "dependencies": {}})), 1)

    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            good = Path(tmp_dir) / "good.json"
            bad = Path(tmp_dir) / "bad.json"
            good.write_text(json.dumps({"packages": {"": {}, "node_modules/a": PINNED}}), encoding="utf-8")
            bad.write_text(json.dumps({"packages": {"": {}, "node_modules/a": {"version": "1"}}}), encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(good)]), 0)
                self.assertEqual(main([str(good), str(bad)]), 1)

    def test_repository_frontend_lockfile_is_pinned(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(main([]), 0)


if __name__ == "__main__":
    unittest.main()
