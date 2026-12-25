"""A media root spelled with '..' after a linked folder (P2R-18 and P2R-40, round-1 review R1-1).

``media.dir`` and ``output.dir`` are kept as written when absolute, e.g. ``/srv/lnk/../media`` with
``/srv/lnk`` linking to ``/disk/sub``: the kernel opens ``/disk/media``, while ``os.path.abspath``
turns the text into ``/srv/media``. The checks and folder creation of ``make_parent`` must run on
the folders the writers really open:

* the start tree wrote such media, but gave 0755 to the new media root and channel folder (P2R-40)
  and wrote through a linked channel folder of the real root (P2R-18);
* the first fix normalised the text: every write failed (FileNotFoundError), stray folders were made
  at the text location outside the real root, and a linked channel folder in the real root was
  written through, unchecked.
"""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import INDEX_NAME, MediaIndex, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-000000000000"


def files_below(path: Path) -> list[str]:
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() or p.is_symlink())


class RootSpelledThroughALinkTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        (self.base / "real" / "sub").mkdir(parents=True)
        (self.base / "lnk").symlink_to(self.base / "real" / "sub")
        self.root = Path(str(self.base / "lnk") + "/../media")  # the kernel: base/real/media
        self.real_root = self.base / "real" / "media"
        self.text_root = self.base / "media"  # what abspath makes of the text; must never appear
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def mode(self, p: Path) -> str:
        return oct(stat.S_IMODE(os.lstat(p).st_mode))

    def test_snapshot_lands_in_the_real_root_with_0750_folders(self):
        store = MediaStore(self.root, fsync=True)
        rel = f"cam01/20261126/{EID}_snapshot.jpg"
        store.write_atomic(store.resolve(rel), b"\xff\xd8 person")
        # the product made the root, so its empty legal hold file is there too (P2D-11), in the real root
        self.assertEqual(files_below(self.real_root), sorted(["legal_hold.json", rel]))
        self.assertFalse(os.path.lexists(self.text_root), "folders made at the text location, outside the root")
        for d in (self.real_root, self.real_root / "cam01", self.real_root / "cam01/20261126"):
            self.assertEqual(self.mode(d), oct(0o750), d.relative_to(self.base))

    def test_clip_folders_of_the_worker_path(self):
        store = MediaStore(self.root, fsync=False)
        target = store.resolve(f"cam02/20261126/{EID}_clip.mp4")
        store.make_parent(target)  # the worker's call before ClipWriter opens the file
        with open(target, "wb") as fh:  # what ClipWriter then opens
            fh.write(b"clip")
        self.assertEqual(files_below(self.real_root), [f"cam02/20261126/{EID}_clip.mp4", "legal_hold.json"])
        self.assertFalse(os.path.lexists(self.text_root))
        self.assertEqual(self.mode(self.real_root / "cam02"), oct(0o750))

    def test_linked_channel_folder_of_the_real_root_is_refused(self):
        self.real_root.mkdir()
        disk2 = self.base / "disk2"
        (disk2 / "20261126").mkdir(parents=True)
        (self.real_root / "cam01").symlink_to(disk2)
        store = MediaStore(self.root, fsync=False)
        with self.assertRaises(ValueError):
            store.write_atomic(store.resolve(f"cam01/20261126/{EID}_snapshot.jpg"), b"x")
        with self.assertRaises(ValueError):
            store.make_parent(store.resolve(f"cam01/20261126/{EID}_clip.mp4"))
        self.assertEqual(files_below(disk2), [], "media written behind the link")
        self.assertFalse(os.path.lexists(self.text_root))

    def test_index_and_sweep_with_the_same_spelling(self):
        index = MediaIndex(self.root)  # its lock makes the missing root first
        rel = f"cam03/20261001/{EID}_clip.mp4"
        index.append({"path": rel, "kind": "clip", "event_id": EID, "created_ns": NOW - 40 * DAY_NS})
        self.assertTrue((self.real_root / INDEX_NAME).is_file())
        self.assertFalse(os.path.lexists(self.text_root))
        self.assertEqual(self.mode(self.real_root), oct(0o750))
        f = self.real_root / rel
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        report = RetentionSweeper(self.root).sweep(NOW)
        self.assertEqual((report.deleted, report.errors, report.index_error), (1, 0, None))
        records = [json.loads(x) for x in (self.real_root / "destruction_log.jsonl").read_text().splitlines()]
        self.assertEqual([r["path"] for r in records], [rel])

    def test_dot_dot_below_the_root_is_refused(self):
        store = MediaStore(self.base / "real" / "media", fsync=False)
        with self.assertRaises(ValueError):
            store.make_parent(self.real_root / "cam01" / ".." / ".." / "elsewhere" / "x.jpg")
        self.assertFalse(os.path.lexists(self.base / "real" / "elsewhere"))


if __name__ == "__main__":
    unittest.main()
