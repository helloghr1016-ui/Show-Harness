"""set-table / --write: edit hand.floor.<side>.table_z_m in place, keeping comments."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.linker.rig_check import update_table_z

SAMPLE = """# header comment
linker:
  preset_path: /x/preset.json
hand:
  floor_clearance_m: 0.005
  floor:
    right:
      urdf: /x/right.urdf
      mount_xyz: [0.0, 0.0, -0.076]
      mount_rpy: [0.0, 0.0, 0.0]
      table_z_m: null              # to calibrate
    left:
      urdf: /x/left.urdf
      table_z_m: -0.41338          # open touch
"""


class TableWriteTests(unittest.TestCase):
    def _write(self, text: str = SAMPLE) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "linker.yaml"
        path.write_text(text)
        return path

    def test_updates_only_the_requested_side_and_keeps_comments(self) -> None:
        path = self._write()
        old, new = update_table_z(path, "right", -0.41547)
        self.assertIsNone(old)  # was null
        self.assertAlmostEqual(new, -0.41547)
        loaded = yaml.safe_load(path.read_text())
        self.assertAlmostEqual(loaded["hand"]["floor"]["right"]["table_z_m"], -0.41547)
        self.assertAlmostEqual(loaded["hand"]["floor"]["left"]["table_z_m"], -0.41338)
        text = path.read_text()
        for comment in ("# header comment", "# to calibrate", "# open touch"):
            self.assertIn(comment, text)

    def test_replaces_an_existing_value(self) -> None:
        path = self._write()
        old, new = update_table_z(path, "left", -0.4140)
        self.assertAlmostEqual(old, -0.41338)
        self.assertAlmostEqual(new, -0.4140)
        loaded = yaml.safe_load(path.read_text())
        self.assertAlmostEqual(loaded["hand"]["floor"]["left"]["table_z_m"], -0.4140)

    def test_dry_run_does_not_write(self) -> None:
        path = self._write()
        before = path.read_text()
        update_table_z(path, "right", 1.0, dry_run=True)
        self.assertEqual(path.read_text(), before)

    def test_missing_side_raises(self) -> None:
        path = self._write(SAMPLE.replace("    left:\n", "    # left:\n"))
        with self.assertRaises(ValueError):
            update_table_z(path, "left", 0.0)
        update_table_z(path, "right", -0.1)  # the other side still works

    def test_missing_hand_block_raises(self) -> None:
        path = self._write("linker:\n  preset_path: /x\n")
        with self.assertRaises(ValueError):
            update_table_z(path, "right", 0.0)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            update_table_z("/nonexistent/linker.yaml", "right", 0.0)


if __name__ == "__main__":
    unittest.main()
