"""Acceptance tests for GridStore export delivery and interrupted resumption."""

import json
import os
import random
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

_PROJECT_DIRECTORY = str(Path(__file__).resolve().parent)
if _PROJECT_DIRECTORY not in sys.path:
    sys.path.insert(0, _PROJECT_DIRECTORY)

from array_view import Array, ArrayError, ExportError, GridStore

MIB = 1024 * 1024


def write_npy(path, values, descr=">i8", fortran=False):
    rows = len(values)
    columns = len(values[0])
    order = descr[0]
    kind = descr[1]
    itemsize = int(descr[-1])
    character = {1: "b", 2: "h", 4: "i", 8: "q"}[itemsize]
    if kind == "u":
        character = character.upper()
    sample_format = order + character
    flat = (
        (values[row][column] for column in range(columns) for row in range(rows))
        if fortran
        else (values[row][column] for row in range(rows) for column in range(columns))
    )
    specification = repr(
        {"descr": descr, "fortran_order": fortran, "shape": (rows, columns)}
    )
    header = (
        specification.encode("ascii")
        + b" " * (-(8 + 2 + len(specification) + 1) % 64)
        + b"\n"
    )
    payload = b"".join(struct.pack(sample_format, value) for value in flat)
    Path(path).write_bytes(
        b"\x93NUMPY"
        + b"\x01\x00"
        + len(header).to_bytes(2, "little")
        + header
        + payload
    )


def write_large_fortran(path, rows, columns):
    """Stream a big-endian Fortran baseline without holding it all."""
    specification = repr(
        {"descr": ">i8", "fortran_order": True, "shape": (rows, columns)}
    )
    header = (
        specification.encode("ascii")
        + b" " * (-(8 + 2 + len(specification) + 1) % 64)
        + b"\n"
    )
    with open(path, "wb") as stream:
        stream.write(
            b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header
        )
        block = bytearray()
        for column in range(columns):
            for row in range(rows):
                block.extend(struct.pack(">q", row * columns + column))
            if len(block) > MIB:
                stream.write(block)
                block.clear()
        stream.write(block)


def read_grid(path):
    with open(path, "rb") as stream:
        array = Array(stream)
        rows = tuple(
            array.read(top, 0, min(16, array.rows - top), array.columns)
            for top in range(0, array.rows, 16)
        )
        return array, rows


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.base = self.directory / "base.npy"
        write_npy(self.base, [[row * 10 + column for column in range(6)] for row in range(8)])
        self.store = GridStore(self.base, self.directory / "state")
        self.target = self.directory / "delivered.npy"

    def tearDown(self):
        self._temporary.cleanup()

    def test_identifier_target_and_registration_limits(self):
        for bad in ("", "a" * 65, "with space", "é", None, 7, "a.b"):
            with self.assertRaises(ArrayError):
                self.store.export_npy(bad, self.target)

        with self.assertRaises(ArrayError):
            self.store.export_npy("ok", "relative.npy")

        (self.directory / "directory").mkdir()
        with self.assertRaises(ArrayError):
            self.store.export_npy("ok", self.directory / "directory")

        with self.assertRaises(ArrayError):
            self.store.export_npy("ok", self.target, checkpoint=3)

        for index in range(8):
            self.store.export_npy(f"id{index}", self.directory / f"o{index}.npy")
        with self.assertRaises(ArrayError):
            self.store.export_npy("id8", self.directory / "o8.npy")

        with self.assertRaises(ArrayError):
            self.store.export_npy("id0", self.directory / "other.npy")

    def test_export_shape_dtype_and_exact_values(self):
        self.store.commit([(1, 1, -5), (3, 2, 99)])
        self.store.commit([(4, 0, -100)])
        self.store.commit([(1, 1, 7)])
        revision = self.store.export_npy("one", self.target)
        self.assertEqual(revision, 3)

        array, rows = read_grid(self.target)
        self.assertEqual((array.rows, array.columns), (8, 6))
        self.assertFalse(array.fortran)
        self.assertEqual(array.fmt, "<q")
        self.assertEqual(
            rows[0][0],
            (0, 1, 2, 3, 4, 5),
        )
        self.assertEqual(rows[0][1][1], 7)
        self.assertEqual(rows[0][3][2], 99)
        self.assertEqual(rows[0][4][0], -100)

        with self.base.open("rb") as before:
            baseline = before.read()
        with self.base.open("rb") as after:
            self.assertEqual(after.read(), baseline)

        with self.store.open_view() as view:
            self.assertEqual(view.revision, 3)
            self.assertEqual(view.read(1, 0, 1, 3), ((10, 7, 12),))

    def test_smaller_grid_checkpoint_reports_all_rows(self):
        small = self.directory / "small.npy"
        write_npy(small, [[1, 2], [3, 4]])
        store = GridStore(small, self.directory / "small-state")
        calls = []
        revision = store.export_npy(
            "small",
            self.directory / "small-out.npy",
            checkpoint=lambda value, rows: calls.append((value, rows)),
        )
        self.assertEqual(revision, 0)
        self.assertEqual(calls, [(0, 2)])

    def test_corrupt_journal_is_rejected(self):
        target = self.directory / "j.npy"
        self.store.export_npy("j", target)
        journal = self.directory / "state" / "exports" / "j" / "journal.json"
        journal.write_text("[]")
        with self.assertRaises(ArrayError):
            self.store.export_npy("j", target)

    def test_retry_of_success_ignores_replaced_destination(self):
        calls = []
        revision = self.store.export_npy(
            "r", self.target, checkpoint=lambda value, rows: calls.append(1)
        )
        self.target.write_bytes(b"receiver-owned-version")
        replaced = self.target.read_bytes()
        self.assertEqual(
            self.store.export_npy(
                "r", self.target, checkpoint=lambda value, rows: calls.append(2)
            ),
            revision,
        )
        self.assertEqual(calls, [1])
        self.assertEqual(self.target.read_bytes(), replaced)

    def test_concurrent_export_is_refused(self):
        lock = self.directory / "state" / "export.lock"
        lock.write_text(json.dumps({"pid": os.getpid(), "start": None}))
        with self.assertRaises(ArrayError):
            self.store.export_npy("busy", self.target)
        lock.unlink()
        self.assertIsInstance(self.store.export_npy("busy", self.target), int)


class InterruptionTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.base = self.directory / "base.npy"
        write_npy(
            self.base,
            [[row * 8 + column for column in range(8)] for row in range(320)],
            descr=">i8",
            fortran=True,
        )
        self.store = GridStore(self.base, self.directory / "state")
        self.store.commit([(3, 3, -1)])
        self.target = self.directory / "out.npy"
        self.target.write_bytes(b"previous-delivery")
        self.calls = []

    def tearDown(self):
        self._temporary.cleanup()

    def test_checkpoint_exception_propagates_and_keeps_state(self):
        def explode(revision, rows):
            self.calls.append((revision, rows))
            raise RuntimeError("checkpoint failed")

        with self.assertRaises(RuntimeError) as context:
            self.store.export_npy("resume", self.target, checkpoint=explode)
        self.assertEqual(str(context.exception), "checkpoint failed")
        self.assertEqual(self.target.read_bytes(), b"previous-delivery")
        self.assertEqual(self.calls, [(1, 256)])

        # A factory reset of the corrections leaves the pinned revision intact.
        self.store.commit([(5, 5, 555), (3, 3, 42)])
        revision = self.store.export_npy("resume", self.target)
        self.assertEqual(revision, 1)
        with open(self.target, "rb") as stream:
            array = Array(stream)
            self.assertEqual(array.read(3, 3, 1, 1), ((-1,),))
            self.assertEqual(array.read(5, 5, 1, 1), ((45,),))

        with self.store.open_view() as view:
            self.assertEqual(view.read(3, 3, 1, 1), ((42,),))
            self.assertEqual(view.read(5, 5, 1, 1), ((555,),))

    def test_checkpoint_callback_replacement_is_rejected(self):
        replacement = self.directory / "replacement.npy"

        def swap(revision, rows):
            self.calls.append((revision, rows))
            replacement.write_bytes(self.target.read_bytes())
            os.replace(replacement, self.target)

        with self.assertRaises(ExportError) as context:
            self.store.export_npy("swap", self.target, checkpoint=swap)
        self.assertEqual(context.exception.code, "destination_changed")
        self.assertEqual(self.calls, [(1, 256)])
        # The receiver's file survives even though it is byte-identical.
        self.assertEqual(self.target.read_bytes(), b"previous-delivery")

        with self.assertRaises(ExportError) as repeat:
            self.store.export_npy(
                "swap", self.target, checkpoint=lambda value, rows: self.calls.append(0)
            )
        self.assertEqual(repeat.exception.code, "destination_changed")
        self.assertEqual(self.calls, [(1, 256)])

    def test_new_export_still_succeeds_after_blocked_id(self):
        with self.assertRaises(ExportError):
            self.store.export_npy(
                "blocked",
                self.target,
                checkpoint=lambda revision, rows: self.target.write_bytes(
                    b"other"
                ),
            )
        fresh = self.directory / "fresh.npy"
        self.assertEqual(self.store.export_npy("fresh", fresh), 1)
        with open(fresh, "rb") as stream:
            array = Array(stream)
            self.assertEqual(array.read(3, 3, 1, 1), ((-1,),))


class ResourceTests(unittest.TestCase):
    """The 2048 x 2048 acceptance workload, resumed after a checkpoint kill."""

    @classmethod
    def setUpClass(cls):
        cls._temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._temporary.name)
        cls.base = cls.directory / "base.npy"
        write_large_fortran(cls.base, 2048, 2048)
        store = GridStore(cls.base, cls.directory / "state")
        random.seed(2026)
        coordinates = random.sample(range(2048 * 2048), 80_000)
        values = [index % 2001 - 1000 for index in range(80_000)]
        for start in range(0, 80_000, 64):
            store.commit(
                [
                    (coordinate // 2048, coordinate % 2048, values[index])
                    for index, coordinate in enumerate(
                        coordinates[start:start + 64]
                    )
                ]
            )

    @classmethod
    def tearDownClass(cls):
        cls._temporary.cleanup()

    def _script(self, source, **values):
        path = self.directory / "script.py"
        path.write_text(textwrap.dedent(source).format(**values))
        return path

    def _wchar(self, pid):
        with open(f"/proc/{pid}/io") as stream:
            for line in stream:
                if line.startswith("wchar:"):
                    return int(line.split()[1])
        return 0

    def test_heap_and_resumed_write_budget(self):
        pause = self._script(
            """
            import sys
            sys.path.insert(0, {project!r})
            from array_view import GridStore
            store = GridStore({base!r}, {state!r})
            def checkpoint(revision, rows):
                with open({marker!r}, "w") as stream:
                    stream.write(f"{{revision}} {{rows}}")
                while True:
                    import time
                    time.sleep(0.01)
            store.export_npy("big", {target!r}, checkpoint=checkpoint)
            """,
            project=_PROJECT_DIRECTORY,
            base=str(self.base),
            state=str(self.directory / "state"),
            marker=str(self.directory / "paused"),
            target=str(self.directory / "big-out.npy"),
        )
        marker = self.directory / "paused"
        process = subprocess.Popen([sys.executable, str(pause)])
        try:
            for _ in range(600):
                if marker.exists():
                    break
                time.sleep(0.05)
            self.assertTrue(marker.exists())
            revision, rows = marker.read_text().split()
            self.assertEqual(int(rows), 256)

            # Commits, a fresh view, and reclaim all still work while paused.
            extra_store = GridStore(self.base, self.directory / "state")
            extra_revision = extra_store.commit([(10, 10, 4242)])
            self.assertEqual(int(revision) + 1, extra_revision)
            with extra_store.open_view() as view:
                self.assertEqual(view.revision, extra_revision)
                self.assertEqual(view.read(10, 10, 1, 1), ((4242,),))
            extra_store.reclaim()
        finally:
            process.send_signal(signal.SIGKILL)
            process.wait()

        resume = self._script(
            """
            import os, sys, tracemalloc
            sys.path.insert(0, {project!r})
            from array_view import GridStore
            def wchar():
                with open(f"/proc/{{os.getpid()}}/io") as stream:
                    for line in stream:
                        if line.startswith("wchar:"):
                            return int(line.split()[1])
            store = GridStore({base!r}, {state!r})
            tracemalloc.start()
            start_current = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            before = wchar()
            revision = store.export_npy("big", {target!r})
            after = wchar()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(revision, peak - start_current, after - before)
            """,
            project=_PROJECT_DIRECTORY,
            base=str(self.base),
            state=str(self.directory / "state"),
            target=str(self.directory / "big-out.npy"),
        )
        output = subprocess.run(
            [sys.executable, str(resume)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        revision, peak, written = (int(item) for item in output)

        self.assertEqual(revision, 1250)
        self.assertLess(peak, 2 * MIB)
        self.assertLessEqual(written, 30 * MIB)

        with open(self.directory / "big-out.npy", "rb") as stream:
            array = Array(stream)
            self.assertEqual((array.rows, array.columns), (2048, 2048))
            self.assertFalse(array.fortran)
            self.assertEqual(array.fmt, "<q")
            self.assertEqual(array.read(10, 10, 1, 1), ((10 * 2048 + 10,),))
            self.assertEqual(array.read(0, 0, 1, 1), ((0,),))
            self.assertEqual(array.read(5, 7, 1, 1), ((5 * 2048 + 7,),))


if __name__ == "__main__":
    unittest.main(verbosity=2)
