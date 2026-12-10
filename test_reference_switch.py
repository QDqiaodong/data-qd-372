"""Acceptance tests for online reference review and switching.

Covers the 2048 x 2048 / 80,000-correction workload: stale credentials after
change-away-and-back plus reclaim, a killed switch leaving the old reference
live, reuse of the same credential after reopening, non-conflicting writes
surviving every pause, pinned views and in-flight exports keeping their own
reference, released corrections following later references, and both the
tracemalloc heap and /proc rchar budgets.
"""

import os
import pickle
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

from array_view import Array, ArrayError, GridStore, ReferenceError

MIB = 1024 * 1024
ROWS = COLUMNS = 2048
CORRECTION_COUNT = 80_000
CHANGED_CELLS = 1000


def write_large_npy(path, rows, columns, value_fn, descr=">i8", fortran=True):
    """Stream a large NPY without materializing the whole grid."""
    order, kind, itemsize = descr[0], descr[1], int(descr[-1])
    character = {1: "b", 2: "h", 4: "i", 8: "q"}[itemsize]
    if kind == "u":
        character = character.upper()
    fmt = order + character
    specification = repr(
        {"descr": descr, "fortran_order": fortran, "shape": (rows, columns)}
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
        if fortran:
            for column in range(columns):
                for row in range(rows):
                    block.extend(struct.pack(fmt, value_fn(row, column)))
                if len(block) > MIB:
                    stream.write(block)
                    block.clear()
        else:
            for row in range(rows):
                for column in range(columns):
                    block.extend(struct.pack(fmt, value_fn(row, column)))
                if len(block) > MIB:
                    stream.write(block)
                    block.clear()
        stream.write(block)


def write_small_npy(path, values, descr="<i8", fortran=False):
    rows, columns = len(values), len(values[0])
    order, kind, itemsize = descr[0], descr[1], int(descr[-1])
    character = {1: "b", 2: "h", 4: "i", 8: "q"}[itemsize]
    if kind == "u":
        character = character.upper()
    fmt = order + character
    flat = (
        (values[r][c] for c in range(columns) for r in range(rows))
        if fortran
        else (values[r][c] for r in range(rows) for c in range(columns))
    )
    specification = repr(
        {"descr": descr, "fortran_order": fortran, "shape": (rows, columns)}
    )
    header = (
        specification.encode("ascii")
        + b" " * (-(8 + 2 + len(specification) + 1) % 64)
        + b"\n"
    )
    Path(path).write_bytes(
        b"\x93NUMPY\x01\x00"
        + len(header).to_bytes(2, "little")
        + header
        + b"".join(struct.pack(fmt, value) for value in flat)
    )


SWITCH_WORKER = textwrap.dedent(
    """
    import pickle, sys, time
    sys.path.insert(0, {project!r})
    from array_view import GridStore, ReferenceError
    store = GridStore({base!r}, {state!r})
    credential = pickle.load(open({credential!r}, "rb"))
    choices = pickle.load(open({choices!r}, "rb"))

    def checkpoint():
        open({paused!r}, "w").write("paused")
        deadline = time.monotonic() + 120
        while not os_path_exists({continue_marker!r}):
            if time.monotonic() > deadline:
                raise RuntimeError("switch worker timed out waiting")
            time.sleep(0.02)

    def os_path_exists(path):
        import os
        return os.path.exists(path)

    try:
        revision = store.switch_reference(
            credential["candidate_path"], credential, choices,
            checkpoint=checkpoint,
        )
        open({done!r}, "w").write(str(revision))
    except ReferenceError as exc:
        open({stale!r}, "w").write(exc.code)
    except BaseException as exc:
        open({error!r}, "w").write(repr(exc))
    """
)

EXPORT_WORKER = textwrap.dedent(
    """
    import os, sys, time
    sys.path.insert(0, {project!r})
    from array_view import GridStore

    def checkpoint(revision, rows):
        open({paused!r}, "w").write(f"{{revision}} {{rows}}")
        deadline = time.monotonic() + 180
        while not os.path.exists({continue_marker!r}):
            if time.monotonic() > deadline:
                raise RuntimeError("export worker timed out waiting")
            time.sleep(0.02)

    store = GridStore({base!r}, {state!r})
    revision = store.export_npy({export_id!r}, {target!r}, checkpoint=checkpoint)
    open({done!r}, "w").write(str(revision))
    """
)

HEAP_WORKER = textwrap.dedent(
    """
    import pickle, sys, tracemalloc
    sys.path.insert(0, {project!r})
    from array_view import GridStore
    store = GridStore({base!r}, {state!r})
    tracemalloc.start()
    start = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    credential = store.review_reference({candidate!r})
    choices = {{key: "release" for key in credential["conflicts"]}}
    revision = store.switch_reference(
        credential["candidate_path"], credential, choices
    )
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(revision, peak - start)
    """
)

RCHAR_WORKER = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {project!r})
    from array_view import GridStore

    def rchar():
        with open(f"/proc/{{os_getpid()}}/io") as stream:
            for line in stream:
                if line.startswith("rchar:"):
                    return int(line.split()[1])
        return 0

    def os_getpid():
        import os
        return os.getpid()

    before = rchar()
    store = GridStore({base!r}, {state!r})
    view = store.open_view()
    window = view.read({top!r}, {left!r}, 8, 8)
    after = rchar()
    flat = [value for row in window for value in row]
    print(after - before, *flat)
    """
)


class SmallGridTests(unittest.TestCase):
    """Fast behavioural and validation checks on a tiny grid."""

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        rows, columns = 10, 8
        self.old = [[r * columns + c for c in range(columns)] for r in range(rows)]
        self.new = [[(r * columns + c) * 3 + 1 for c in range(columns)]
                    for r in range(rows)]
        # One identical cell so a non-conflict type-B correction exists.
        self.new[6][6] = self.old[6][6]
        write_small_npy(self.directory / "old.npy", self.old)
        write_small_npy(
            self.directory / "new.npy", self.new, descr=">i8", fortran=True
        )
        self.store = GridStore(self.directory / "old.npy",
                               self.directory / "state")

    def tearDown(self):
        self._temporary.cleanup()

    def test_validation_failures(self):
        # Bad candidate path.
        with self.assertRaises(ArrayError):
            self.store.review_reference("relative/path.npy")
        with self.assertRaises(ArrayError):
            self.store.review_reference(self.directory / "missing.npy")
        # Same path as the active reference.
        with self.assertRaises(ArrayError):
            self.store.review_reference(self.directory / "old.npy")
        # Shape / width / signedness mismatch.
        mismatched = [[0, 0], [0, 0]]
        write_small_npy(self.directory / "other-shape.npy", mismatched)
        with self.assertRaises(ArrayError):
            self.store.review_reference(self.directory / "other-shape.npy")
        unsigned = [[1 for _ in range(8)] for _ in range(10)]
        write_small_npy(
            self.directory / "unsigned.npy", unsigned, descr="<u8"
        )
        with self.assertRaises(ArrayError):
            self.store.review_reference(self.directory / "unsigned.npy")
        # Garbage file.
        garbage = self.directory / "garbage.npy"
        garbage.write_bytes(b"not an npy")
        with self.assertRaises(ArrayError):
            self.store.review_reference(garbage)

    def test_conflict_classification_and_choices(self):
        self.store.commit([
            (1, 1, self.old[1][1]),          # explicit, equals old -> conflict
            (2, 2, -999),                    # differs from both -> conflict
            (3, 3, self.new[3][3]),          # equals candidate -> no conflict
            (6, 6, 42),                      # refs equal there -> no conflict
        ])
        review = self.store.review_reference(self.directory / "new.npy")
        self.assertEqual(set(review["conflicts"]), {(1, 1), (2, 2)})
        self.assertEqual(
            review["conflicts"][(2, 2)],
            (self.old[2][2], self.new[2][2], -999),
        )

        with self.assertRaises(ArrayError):
            self.store.switch_reference(
                self.directory / "new.npy", review, {}
            )
        with self.assertRaises(ArrayError):
            self.store.switch_reference(
                self.directory / "new.npy",
                review,
                {(1, 1): "keep", (2, 2): "keep", (3, 3): "release"},
            )
        with self.assertRaises(ArrayError):
            self.store.switch_reference(
                self.directory / "new.npy",
                review,
                {(1, 1): "keep", (2, 2): "discard"},
            )
        with self.assertRaises(ArrayError):
            self.store.switch_reference(
                self.directory / "new.npy",
                {"version": 99},
                {(1, 1): "keep", (2, 2): "keep"},
            )
        # Refusal consumes no revision.
        self.assertEqual(self.store._read_current()["revision"], 1)

    def test_checkpoint_exception_leaves_old_reference(self):
        self.store.commit([(2, 2, -999)])
        review = self.store.review_reference(self.directory / "new.npy")
        choices = {key: "keep" for key in review["conflicts"]}

        def explode():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            self.store.switch_reference(
                self.directory / "new.npy", review, choices,
                checkpoint=explode,
            )
        reopened = GridStore(
            self.directory / "old.npy", self.directory / "state"
        )
        with reopened.open_view() as view:
            self.assertEqual(view.read(4, 1, 1, 1),
                             ((self.old[4][1],),))
        # No revision was consumed.
        self.assertEqual(reopened._read_current()["revision"], 1)

    def test_release_follows_reference_on_next_switch(self):
        self.store.commit([
            (2, 2, -999),
            (4, 4, self.old[4][4]),
        ])
        review = self.store.review_reference(self.directory / "new.npy")
        released = next(iter(review["conflicts"]))
        choices = {key: ("release" if key == released else "keep")
                   for key in review["conflicts"]}
        first = self.store.switch_reference(
            self.directory / "new.npy", review, choices
        )
        self.assertEqual(first, 2)

        third = [[v * 7 + 5 for v in row] for row in self.old]
        write_small_npy(
            self.directory / "third.npy", third, descr=">i8", fortran=True
        )
        review2 = self.store.review_reference(self.directory / "third.npy")
        choices2 = {key: "keep" for key in review2["conflicts"]}
        self.store.switch_reference(
            self.directory / "third.npy", review2, choices2
        )
        with self.store.open_view() as view:
            row, column = released
            # The released correction is gone and tracks the newest reference.
            self.assertEqual(
                view.read(row, column, 1, 1), ((third[row][column],),)
            )
            # A kept correction is still overriding.
            self.assertEqual(view.read(4, 4, 1, 1),
                             ((self.old[4][4],),))

    def test_change_away_and_back_invalidates_credential(self):
        self.store.commit([(2, 2, -999), (1, 1, 7)])
        review = self.store.review_reference(self.directory / "new.npy")
        key = next(iter(review["conflicts"]))
        row, column = key
        corrected = review["conflicts"][key][2]
        choices = {point: "keep" for point in review["conflicts"]}
        self.store.commit([(row, column, corrected + 1)])
        self.store.commit([(row, column, corrected)])
        with self.assertRaises(ReferenceError) as context:
            self.store.switch_reference(
                self.directory / "new.npy", review, choices
            )
        self.assertEqual(context.exception.code, "stale")
        # Reclaim alone never invalidates an otherwise fresh credential.
        review = self.store.review_reference(self.directory / "new.npy")
        self.store.reclaim()
        revision = self.store.switch_reference(
            self.directory / "new.npy",
            review,
            {point: "keep" for point in review["conflicts"]},
        )
        self.assertEqual(revision, 4)


class BigGridSwitchTests(unittest.TestCase):
    """The full multi-process acceptance workflow on the large grid."""

    @classmethod
    def setUpClass(cls):
        cls._temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._temporary.name)
        cls.work = cls.directory / "work"
        cls.work.mkdir()
        cls.old_path = cls.directory / "old.npy"
        cls.new_path = cls.directory / "new.npy"
        cls.third_path = cls.directory / "third.npy"
        cls.state = cls.directory / "state"
        cls.export_target = cls.directory / "delivered.npy"

        def old_value(row, column):
            return row * COLUMNS + column

        write_large_npy(cls.old_path, ROWS, COLUMNS, old_value,
                        descr=">i8", fortran=True)

        random.seed(372)
        cls.coordinates = random.sample(range(ROWS * COLUMNS), CORRECTION_COUNT)
        cls.correction_values = {
            coordinate: index % 2001 - 1000
            for index, coordinate in enumerate(cls.coordinates)
        }
        # The candidate differs from the old reference at exactly this many
        # corrected cells, so the conflict count stays well below 4096.
        changed = set(cls.coordinates[:CHANGED_CELLS])
        cls.changed = changed
        cls.delta_new = 5_000_000

        def new_value(row, column):
            coordinate = row * COLUMNS + column
            value = old_value(row, column)
            if coordinate in changed:
                return value + cls.delta_new
            return value

        write_large_npy(cls.new_path, ROWS, COLUMNS, new_value,
                        descr="<i8", fortran=False)

        changed_two = set(cls.coordinates[CHANGED_CELLS:CHANGED_CELLS + 500])
        cls.changed_two = changed_two

        def third_value(row, column):
            coordinate = row * COLUMNS + column
            value = new_value(row, column)
            if coordinate in changed_two:
                return value + 9_000_000
            return value

        write_large_npy(cls.third_path, ROWS, COLUMNS, third_value,
                        descr="<i8", fortran=True)

        store = GridStore(cls.old_path, cls.state)
        for start in range(0, CORRECTION_COUNT, 64):
            batch = []
            for coordinate in cls.coordinates[start:start + 64]:
                batch.append(
                    (coordinate // COLUMNS, coordinate % COLUMNS,
                     cls.correction_values[coordinate])
                )
            store.commit(batch)
        cls.initial_revision = store._read_current()["revision"]
        cls.old_bytes = cls.old_path.read_bytes()
        cls.new_bytes = cls.new_path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls._temporary.cleanup()

    def _marker(self, name):
        return self.work / name

    def _wait_for(self, path, timeout=120):
        deadline = time.monotonic() + timeout
        while not path.exists():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for {path}")
            time.sleep(0.02)

    def _start_worker(self, source):
        script = self.work / f"worker-{os.getpid()}-{next(self._counter)}.py"
        script.write_text(source)
        return subprocess.Popen([sys.executable, str(script)])

    def setUp(self):
        self._counter = iter(range(1000))
        self._extra_cells = set()

    def _switch_worker(self, credential_name, choices_name, prefix):
        credential = self._marker(credential_name)
        choices = self._marker(choices_name)
        source = SWITCH_WORKER.format(
            project=_PROJECT_DIRECTORY,
            base=str(self.old_path),
            state=str(self.state),
            credential=str(credential),
            choices=str(choices),
            paused=str(self._marker(f"{prefix}-paused")),
            continue_marker=str(self._marker(f"{prefix}-continue")),
            done=str(self._marker(f"{prefix}-done")),
            stale=str(self._marker(f"{prefix}-stale")),
            error=str(self._marker(f"{prefix}-error")),
        )
        return self._start_worker(source)

    def _export_worker(self, prefix):
        source = EXPORT_WORKER.format(
            project=_PROJECT_DIRECTORY,
            base=str(self.old_path),
            state=str(self.state),
            export_id="inflight",
            target=str(self.export_target),
            paused=str(self._marker(f"{prefix}-paused")),
            continue_marker=str(self._marker(f"{prefix}-continue")),
            done=str(self._marker(f"{prefix}-done")),
        )
        return self._start_worker(source)

    def test_full_switch_workflow_and_resource_budgets(self):
        store = GridStore(self.old_path, self.state)

        # An export pinned to the old revision stays in flight across the
        # whole switch sequence.
        exporter = self._export_worker("export")
        self._wait_for(self._marker("export-paused"))
        pinned_revision, pinned_rows = (
            self._marker("export-paused").read_text().split()
        )
        self.assertEqual(int(pinned_rows), 256)
        self.assertEqual(int(pinned_revision), self.initial_revision)

        # A view pinned before any switch must keep the old reference.
        old_view = store.open_view()
        conflict_coordinate = next(iter(self.changed))
        conflict_row, conflict_column = divmod(conflict_coordinate, COLUMNS)
        self.assertEqual(
            old_view.read(conflict_row, conflict_column, 1, 1),
            ((self.correction_values[conflict_coordinate],),),
        )

        # --- First review; conflict count is bounded. ---
        credential = store.review_reference(self.new_path)
        self.assertLessEqual(len(credential["conflicts"]), 4096)
        self.assertTrue(credential["conflicts"])
        for (row, column), (old_value, candidate_value, corrected) in (
            credential["conflicts"].items()
        ):
            coordinate = row * COLUMNS + column
            self.assertIn(coordinate, self.changed)
            self.assertEqual(old_value, coordinate)
            self.assertEqual(candidate_value, coordinate + self.delta_new)
            self.assertEqual(corrected, self.correction_values[coordinate])
            self.assertNotEqual(old_value, candidate_value)
            self.assertNotEqual(corrected, candidate_value)

        released_point = next(iter(credential["conflicts"]))
        choices = {}
        for index, point in enumerate(credential["conflicts"]):
            choices[point] = "release" if point == released_point else "keep"
        with open(self._marker("cred-1.pkl"), "wb") as stream:
            pickle.dump(credential, stream)
        with open(self._marker("choices-1.pkl"), "wb") as stream:
            pickle.dump(choices, stream)

        # --- Pause 1: change a conflict point away and back, then reclaim. ---
        worker_a = self._switch_worker("cred-1.pkl", "choices-1.pkl", "switch-a")
        self._wait_for(self._marker("switch-a-paused"))
        row, column = conflict_row, conflict_column
        corrected = credential["conflicts"][(row, column)][2]
        store.commit([(row, column, corrected + 1)])
        store.commit([(row, column, corrected)])
        store.reclaim()
        self._marker("switch-a-continue").write_text("go")
        worker_a.wait(timeout=120)
        self.assertTrue(self._marker("switch-a-stale").exists())
        self.assertEqual(
            self._marker("switch-a-stale").read_text(), "stale"
        )
        self.assertFalse(self._marker("switch-a-error").exists())

        # The old reference is still live after the stale refusal.
        with store.open_view() as view:
            untouched = self.coordinates[-1]
            ur, uc = divmod(untouched, COLUMNS)
            self.assertEqual(
                view.read(ur, uc, 1, 1),
                ((self.correction_values[untouched],),),
            )
            self.assertEqual(
                view.read(10, 10, 1, 1), ((10 * COLUMNS + 10,),)
            )

        # --- Re-review; pause 2 ends with the worker being killed. ---
        credential_two = store.review_reference(self.new_path)
        choices_two = dict(choices)
        with open(self._marker("cred-2.pkl"), "wb") as stream:
            pickle.dump(credential_two, stream)
        with open(self._marker("choices-2.pkl"), "wb") as stream:
            pickle.dump(choices_two, stream)
        worker_b = self._switch_worker("cred-2.pkl", "choices-2.pkl", "switch-b")
        self._wait_for(self._marker("switch-b-paused"))

        # A non-conflicting write: pick an untouched cell where old == new.
        p1_coordinate = self._free_unchanged_cell(store)
        p1_row, p1_column = divmod(p1_coordinate, COLUMNS)
        store.commit([(p1_row, p1_column, 12321)])
        worker_b.send_signal(signal.SIGKILL)
        worker_b.wait()

        # Reopen: the reference is still old and every correction survives.
        del store
        store = GridStore(self.old_path, self.state)
        with store.open_view() as view:
            self.assertEqual(
                view.read(p1_row, p1_column, 1, 1), ((12321,),)
            )
            self.assertEqual(
                view.read(conflict_row, conflict_column, 1, 1),
                ((corrected,),),
            )

        # --- Reuse the same credential after reopening; pause 3. ---
        worker_c = self._switch_worker("cred-2.pkl", "choices-2.pkl", "switch-c")
        self._wait_for(self._marker("switch-c-paused"))
        p2_coordinate = self._free_unchanged_cell(store)
        p2_row, p2_column = divmod(p2_coordinate, COLUMNS)
        store.commit([(p2_row, p2_column, -45654)])
        self._marker("switch-c-continue").write_text("go")
        self._wait_for(self._marker("switch-c-done"))
        worker_c.wait(timeout=120)
        self.assertFalse(self._marker("switch-c-error").exists())
        new_revision = int(self._marker("switch-c-done").read_text())
        self.assertGreater(new_revision, self.initial_revision)

        # Both pause-time writes survived the switch.
        with store.open_view() as view:
            self.assertEqual(
                view.read(p1_row, p1_column, 1, 1), ((12321,),)
            )
            self.assertEqual(
                view.read(p2_row, p2_column, 1, 1), ((-45654,),)
            )
            # An untouched cell now reads the new reference.
            self.assertEqual(
                view.read(10, 10, 1, 1), ((10 * COLUMNS + 10,),)
            )
            # A changed cell follows the new reference where no override wins.
            sample_changed = next(iter(self.changed))
            sr, sc = divmod(sample_changed, COLUMNS)
            kept = choices[(sr, sc)] == "keep"
            observed = view.read(sr, sc, 1, 1)[0][0]
            if kept:
                self.assertEqual(
                    observed, self.correction_values[sample_changed]
                )
            else:
                self.assertEqual(
                    observed, sample_changed + self.delta_new
                )

        # The old pinned view still reads the old reference.
        self.assertEqual(
            old_view.read(10, 10, 1, 1), ((10 * COLUMNS + 10,),)
        )
        old_view.close()

        # Resume the in-flight export: it must deliver the pinned old
        # revision even though the active reference has moved on.
        self._marker("export-continue").write_text("go")
        self._wait_for(self._marker("export-done"))
        exporter.wait(timeout=180)
        self.assertEqual(
            int(self._marker("export-done").read_text()),
            int(pinned_revision),
        )
        with open(self.export_target, "rb") as stream:
            delivered = Array(stream)
            self.assertFalse(delivered.fortran)
            # New-reference value must not appear in the old-revision export.
            self.assertEqual(
                delivered.read(10, 10, 1, 1), ((10 * COLUMNS + 10,),)
            )
            self.assertEqual(
                delivered.read(conflict_row, conflict_column, 1, 1),
                ((corrected,),),
            )
            # The P1 correction arrived after the pin and must be absent.
            self.assertEqual(
                delivered.read(p1_row, p1_column, 1, 1),
                ((p1_coordinate,),),
            )

        # Reference NPY files keep their exact bytes.
        self.assertEqual(self.old_path.read_bytes(), self.old_bytes)
        self.assertEqual(self.new_path.read_bytes(), self.new_bytes)

        store.reclaim()

        # --- Resource budget 1: review + switch heap peak. ---
        heap_script = self.work / "heap-worker.py"
        heap_script.write_text(
            HEAP_WORKER.format(
                project=_PROJECT_DIRECTORY,
                base=str(self.old_path),
                state=str(self.state),
                candidate=str(self.third_path),
            )
        )
        heap_output = subprocess.run(
            [sys.executable, str(heap_script)],
            check=True, capture_output=True, text=True,
        ).stdout.split()
        heap_revision, heap_peak = int(heap_output[0]), int(heap_output[1])
        self.assertGreater(heap_revision, new_revision)
        self.assertLessEqual(heap_peak, 3 * MIB)

        # The released point now tracks the newest reference with no override.
        store = GridStore(self.old_path, self.state)
        store.reclaim()
        rr, rc = released_point
        with store.open_view() as view:
            coordinate = rr * COLUMNS + rc
            expected = coordinate
            if coordinate in self.changed:
                expected += self.delta_new
            if coordinate in self.changed_two:
                expected += 9_000_000
            self.assertEqual(view.read(rr, rc, 1, 1), ((expected,),))

        # Correct reads across corrected and uncorrected cells.
        probe = self.coordinates[100]
        pr, pc = divmod(probe, COLUMNS)
        top, left = max(0, pr - 2), max(0, pc - 2)
        with store.open_view() as view:
            window = view.read(top, left, 8, 8)
        for dr in range(8):
            for dc in range(8):
                coordinate = (top + dr) * COLUMNS + left + dc
                if coordinate in self.correction_values:
                    expected = self.correction_values[coordinate]
                else:
                    expected = coordinate
                    if coordinate in self.changed:
                        expected += self.delta_new
                    if coordinate in self.changed_two:
                        expected += 9_000_000
                self.assertEqual(window[dr][dc], expected)

        # --- Resource budget 2: fresh-process construct/read rchar. ---
        rchar_script = self.work / "rchar-worker.py"
        rchar_script.write_text(
            RCHAR_WORKER.format(
                project=_PROJECT_DIRECTORY,
                base=str(self.old_path),
                state=str(self.state),
                top=top,
                left=left,
            )
        )
        rchar_output = subprocess.run(
            [sys.executable, "-I", str(rchar_script)],
            check=True, capture_output=True, text=True,
        ).stdout.split()
        rchar_delta = int(rchar_output[0])
        self.assertLessEqual(rchar_delta, 256 * 1024)
        window_values = [int(value) for value in rchar_output[1:]]
        self.assertEqual(len(window_values), 64)
        for index, value in enumerate(window_values):
            dr, dc = divmod(index, 8)
            coordinate = (top + dr) * COLUMNS + left + dc
            if coordinate in self.correction_values:
                expected = self.correction_values[coordinate]
            else:
                expected = coordinate
                if coordinate in self.changed:
                    expected += self.delta_new
                if coordinate in self.changed_two:
                    expected += 9_000_000
            self.assertEqual(value, expected)

    def _free_unchanged_cell(self, store):
        taken = set(self.coordinates) | set(self._extra_cells)
        for coordinate in range(ROWS * COLUMNS):
            if coordinate in taken or coordinate in self.changed:
                continue
            self._extra_cells.add(coordinate)
            return coordinate
        raise AssertionError("no free cell available")


if __name__ == "__main__":
    unittest.main(verbosity=2)
