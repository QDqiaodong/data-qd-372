"""Acceptance tests for SurveyPair missing-tail review and issuance."""

import io
import struct
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

_PROJECT_DIRECTORY = str(Path(__file__).resolve().parent)
if _PROJECT_DIRECTORY not in sys.path:
    sys.path.insert(0, _PROJECT_DIRECTORY)

from array_view import Array, ArrayError, ExportError
from survey_pair import SurveyPair

UINT64_MAX = (1 << 64) - 1
MAX_WINDOW_VALUES = 65536


def npy_bytes(values, descr="<i8", fortran=False, version=1, cut_tail=0):
    """Build a small stdlib-only NPY image with optional missing tail."""
    rows = len(values)
    columns = len(values[0])
    specification = repr(
        {
            "descr": descr,
            "fortran_order": fortran,
            "shape": (rows, columns),
        }
    )
    header_length_size = 2 if version == 1 else 4
    header = (
        specification.encode("ascii")
        + b" "
        * (
            -(
                8
                + header_length_size
                + len(specification)
                + 1
            )
            % 64
        )
        + b"\n"
    )

    byte_order = descr[0]
    integer_kind = descr[1]
    itemsize = int(descr[-1])
    format_character = {1: "b", 2: "h", 4: "i", 8: "q"}[itemsize]
    if integer_kind == "u":
        format_character = format_character.upper()
    sample_format = byte_order + format_character

    if fortran:
        samples = (
            values[row][column]
            for column in range(columns)
            for row in range(rows)
        )
    else:
        samples = (
            values[row][column]
            for row in range(rows)
            for column in range(columns)
        )

    payload = b"".join(struct.pack(sample_format, value) for value in samples)
    data = (
        b"\x93NUMPY"
        + bytes((version, 0))
        + len(header).to_bytes(header_length_size, "little")
        + header
        + payload
    )
    if cut_tail:
        data = data[:-cut_tail]
    return data


class CountingBytesIO(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.read_bytes = 0
        self.seek_calls = 0

    def read(self, size=-1):
        chunk = super().read(size)
        self.read_bytes += len(chunk)
        return chunk

    def seek(self, offset, whence=io.SEEK_SET):
        self.seek_calls += 1
        return super().seek(offset, whence)


def truncated_mixed_pair():
    rows, columns = 8, 6
    primary = [
        [row * 10 + column for column in range(columns)]
        for row in range(rows)
    ]
    reference = [
        [row * 10 + column for column in range(columns)]
        for row in range(rows)
    ]

    # Identical all-one bit pattern, but different exact integer readings.
    primary[1][1] = -1
    reference[1][1] = UINT64_MAX

    # C order: retain 46 complete int64 samples plus five bytes of sample 46.
    primary_stream = CountingBytesIO(
        npy_bytes(primary, descr="<i8", fortran=False, cut_tail=11)
    )
    # Fortran order, big-endian unsigned: retain 45 complete samples plus
    # seven bytes of the next column's sixth row.
    reference_stream = CountingBytesIO(
        npy_bytes(
            reference,
            descr=">u8",
            fortran=True,
            cut_tail=17,
        )
    )

    pair = SurveyPair(primary_stream, reference_stream)
    primary_stream.read_bytes = 0
    reference_stream.read_bytes = 0
    primary_stream.seek_calls = 0
    reference_stream.seek_calls = 0
    return pair, primary_stream, reference_stream


class InspectTests(unittest.TestCase):
    def test_mixed_layout_missing_positions_and_raw_bits(self):
        pair, primary_stream, reference_stream = truncated_mixed_pair()
        review = pair.inspect(0, 0, 8, 6)

        self.assertEqual(review[1][1], (-1, UINT64_MAX))

        primary_missing = [
            (row, column)
            for row in range(8)
            for column in range(6)
            if review[row][column][0] is None
        ]
        reference_missing = [
            (row, column)
            for row in range(8)
            for column in range(6)
            if review[row][column][1] is None
        ]
        self.assertEqual(primary_missing, [(7, 4), (7, 5)])
        self.assertEqual(
            reference_missing, [(5, 5), (6, 5), (7, 5)]
        )

        # One read per contiguous physical segment; only complete samples are
        # read, so the payload total is exactly 46*8 + 45*8 bytes.
        self.assertEqual(
            primary_stream.read_bytes + reference_stream.read_bytes,
            46 * 8 + 45 * 8,
        )
        self.assertLessEqual(
            primary_stream.read_bytes + reference_stream.read_bytes,
            46 * 8 + 45 * 8,
        )
        self.assertEqual(
            primary_stream.seek_calls + reference_stream.seek_calls,
            8 + 6,
        )

        self.assertEqual(review[7][4], (None, 74))
        self.assertEqual(review[7][5], (None, None))
        self.assertEqual(review[5][5], (55, None))

    def test_empty_windows_follow_array_shape(self):
        pair, _, _ = truncated_mixed_pair()
        self.assertEqual(pair.inspect(0, 0, 0, 6), ())
        self.assertEqual(pair.inspect(0, 0, 2, 0), ((), ()))

    def test_window_bounds_and_value_limit(self):
        pair, _, _ = truncated_mixed_pair()
        with self.assertRaises(ArrayError):
            pair.inspect(0, 0, 9, 1)

        grid = [[0] * 300 for _ in range(300)]
        data = npy_bytes(grid, descr="<i1")
        large_pair = SurveyPair(
            CountingBytesIO(data), CountingBytesIO(data)
        )
        with self.assertRaises(ArrayError):
            large_pair.inspect(0, 0, 257, 256)
        with self.assertRaises(ArrayError):
            large_pair.inspect(0, 0, 300, 300)


class PublishTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.pair, _, _ = truncated_mixed_pair()

    def tearDown(self):
        self._temporary.cleanup()

    def test_single_side_fill_and_approval_side_choices(self):
        single_side_target = self.directory / "single-side.npy"
        self.assertIsNone(
            self.pair.publish((4, 3, 3, 3), {}, single_side_target)
        )
        with single_side_target.open("rb") as stream:
            array = Array(stream)
            self.assertEqual(array.fmt, "<Q")
            self.assertEqual(
                array.read(0, 0, 3, 3),
                (
                    (43, 44, 45),
                    (53, 54, 55),
                    (63, 64, 65),
                ),
            )

        approval = {(1, 1): (-1, UINT64_MAX, "primary")}
        primary_target = self.directory / "approved-primary.npy"
        self.assertIsNone(
            self.pair.publish((1, 0, 1, 3), approval, primary_target)
        )
        with primary_target.open("rb") as stream:
            array = Array(stream)
            self.assertEqual(array.fmt, "<q")
            self.assertEqual(array.read(0, 0, 1, 3), ((10, -1, 12),))

        approval = {(1, 1): (-1, UINT64_MAX, "reference")}
        reference_target = self.directory / "approved-reference.npy"
        self.assertIsNone(
            self.pair.publish((1, 0, 1, 3), approval, reference_target)
        )
        with reference_target.open("rb") as stream:
            array = Array(stream)
            self.assertEqual(array.fmt, "<Q")
            self.assertEqual(
                array.read(0, 0, 1, 3),
                ((10, UINT64_MAX, 12),),
            )

        self.assertEqual(
            list(self.directory.glob(".survey-publish-*.npy.tmp")),
            [],
        )

    def test_failed_publish_preserves_previous_target(self):
        previous_bytes = b"previous-final-version-bytes"
        target = self.directory / "previous.npy"
        target.write_bytes(previous_bytes)

        with self.assertRaises(ExportError) as context:
            self.pair.publish(
                (1, 0, 1, 3),
                {(1, 1): (0, 0, "primary")},
                target,
            )
        self.assertEqual(context.exception.code, "approval")
        self.assertEqual(target.read_bytes(), previous_bytes)

        with self.assertRaises(ExportError) as context:
            self.pair.publish((7, 4, 1, 2), {}, target)
        self.assertEqual(context.exception.code, "missing")
        self.assertEqual(target.read_bytes(), previous_bytes)

    def test_common_64_bit_range_conflict_preserves_target(self):
        primary = npy_bytes([[-1, 100]], descr="<i8")
        reference = npy_bytes([[0, UINT64_MAX]], descr="<u8")
        pair = SurveyPair(io.BytesIO(primary), io.BytesIO(reference))

        target = self.directory / "range-conflict.npy"
        previous_bytes = b"old-range-target"
        target.write_bytes(previous_bytes)

        approvals = {
            (0, 0): (-1, 0, "primary"),
            (0, 1): (100, UINT64_MAX, "reference"),
        }
        with self.assertRaises(ExportError) as context:
            pair.publish((0, 0, 1, 2), approvals, target)
        self.assertEqual(context.exception.code, "range")
        self.assertEqual(target.read_bytes(), previous_bytes)

        # Choosing only the signed-side values leaves one common int64 type.
        ok_target = self.directory / "range-ok.npy"
        ok_approvals = {
            (0, 0): (-1, 0, "primary"),
            (0, 1): (100, UINT64_MAX, "primary"),
        }
        pair.publish((0, 0, 1, 2), ok_approvals, ok_target)
        with ok_target.open("rb") as stream:
            array = Array(stream)
            self.assertEqual(array.fmt, "<q")
            self.assertEqual(array.read(0, 0, 1, 2), ((-1, 100),))

    def test_extra_approval_for_equal_cell_is_ignored(self):
        grid = [[1, 2], [3, 4]]
        data = npy_bytes(grid, descr="<i4")
        pair = SurveyPair(io.BytesIO(data), io.BytesIO(data))
        target = self.directory / "extra-approval.npy"

        pair.publish(
            (0, 0, 2, 2),
            {(0, 0): (999, 999, "primary")},
            target,
        )
        with target.open("rb") as stream:
            self.assertEqual(Array(stream).read(0, 0, 2, 2), ((1, 2), (3, 4)))


class ValidationTests(unittest.TestCase):
    def test_header_shape_and_payload_errors(self):
        good = npy_bytes([[1]], descr="<i8")
        with self.assertRaises(ArrayError):
            SurveyPair(io.BytesIO(b"not an NPY file"), io.BytesIO(good))
        with self.assertRaises(ArrayError):
            SurveyPair(io.BytesIO(good + b"x"), io.BytesIO(good))

        two_by_two = npy_bytes([[1, 2], [3, 4]], descr="<i2")
        two_by_three = npy_bytes(
            [[1, 2, 3], [4, 5, 6]], descr="<i2"
        )
        with self.assertRaises(ArrayError):
            SurveyPair(
                io.BytesIO(two_by_two), io.BytesIO(two_by_three)
            )

    def test_publish_rect_and_approval_structure(self):
        grid = [[0] for _ in range(65)]
        data = npy_bytes(grid, descr="<i1")
        pair = SurveyPair(io.BytesIO(data), io.BytesIO(data))
        target = Path(tempfile.mkdtemp()) / "out.npy"

        with self.assertRaises(ArrayError):
            pair.publish([0, 0, 1, 1], {}, target)
        with self.assertRaises(ArrayError):
            pair.publish((0, 0, 0, 1), {}, target)
        with self.assertRaises(ArrayError):
            pair.publish((0, 0, 1, 2), {}, target)

        too_many = {(row, 0): (0, 0, "primary") for row in range(65)}
        with self.assertRaises(ArrayError):
            pair.publish((0, 0, 65, 1), too_many, target)

        one_cell = SurveyPair(
            io.BytesIO(npy_bytes([[1]])),
            io.BytesIO(npy_bytes([[1]])),
        )
        with self.assertRaises(ArrayError):
            one_cell.publish((0, 0, 1, 1), {(0, 0): (1, 2)}, target)
        with self.assertRaises(ArrayError):
            one_cell.publish(
                (0, 0, 1, 1),
                {(0, 0): (1, 2, "sideways")},
                target,
            )
        with self.assertRaises(ArrayError):
            one_cell.publish((0, 0, 1, 1), None, target)


class SourceFileTests(unittest.TestCase):
    def test_files_are_unchanged_and_old_array_still_rejects_tails(self):
        pair, primary_stream, reference_stream = truncated_mixed_pair()
        primary_data = primary_stream.getvalue()
        reference_data = reference_stream.getvalue()

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            primary_path = directory / "primary.npy"
            reference_path = directory / "reference.npy"
            primary_path.write_bytes(primary_data)
            reference_path.write_bytes(reference_data)
            target = directory / "reviewed.npy"

            with primary_path.open("rb") as primary_file, reference_path.open(
                "rb"
            ) as reference_file:
                file_pair = SurveyPair(primary_file, reference_file)
                self.assertEqual(
                    file_pair.inspect(0, 0, 2, 3)[0],
                    ((0, 0), (1, 1), (2, 2)),
                )
                file_pair.publish((5, 3, 1, 3), {}, target)

            self.assertEqual(primary_path.read_bytes(), primary_data)
            self.assertEqual(reference_path.read_bytes(), reference_data)

            for path in (primary_path, reference_path):
                with path.open("rb") as stream:
                    with self.assertRaises(ArrayError):
                        Array(stream)

        # The in-memory pair's streams were also consumed only by reading.
        self.assertIsNotNone(pair)


class MetricFileStream:
    def __init__(self, path):
        self._file = open(path, "rb")
        self.seek_calls = 0
        self.payload_bytes = 0

    def reset_metrics(self):
        self.seek_calls = 0
        self.payload_bytes = 0

    def seek(self, offset, whence=io.SEEK_SET):
        self.seek_calls += 1
        return self._file.seek(offset, whence)

    def read(self, size=-1):
        chunk = self._file.read(size)
        self.payload_bytes += len(chunk or b"")
        return chunk

    def tell(self):
        return self._file.tell()

    def close(self):
        self._file.close()


def write_full_grid(path, size=1536):
    specification = repr(
        {
            "descr": "<i8",
            "fortran_order": False,
            "shape": (size, size),
        }
    )
    header = (
        specification.encode("ascii")
        + b" "
        * (-(8 + 2 + len(specification) + 1) % 64)
        + b"\n"
    )
    with path.open("wb") as stream:
        stream.write(
            b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header
        )
        for row in range(size):
            values = [
                ((row * size + column) % 2000) - 1000
                for column in range(size)
            ]
            stream.write(struct.pack(f"<{size}q", *values))


class FullGridResourceTests(unittest.TestCase):
    def test_1536_full_publish_and_resource_limits(self):
        size = 1536
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            primary_path = directory / "primary-1536.npy"
            reference_path = directory / "reference-1536.npy"
            target_path = directory / "final-1536.npy"
            write_full_grid(primary_path, size)
            write_full_grid(reference_path, size)

            primary = MetricFileStream(primary_path)
            reference = MetricFileStream(reference_path)
            try:
                pair = SurveyPair(primary, reference)
                primary.reset_metrics()
                reference.reset_metrics()

                tracemalloc.start()
                try:
                    tracemalloc.reset_peak()
                    base_current = tracemalloc.get_traced_memory()[0]
                    self.assertIsNone(
                        pair.publish(
                            (0, 0, size, size), {}, target_path
                        )
                    )
                    _, peak_memory = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                total_seeks = primary.seek_calls + reference.seek_calls
                total_payload = (
                    primary.payload_bytes + reference.payload_bytes
                )
                self.assertLessEqual(total_seeks, 70_000)
                self.assertLessEqual(total_payload, 64 * 1024 * 1024)
                self.assertLess(
                    peak_memory - base_current,
                    6 * 1024 * 1024,
                )

                with target_path.open("rb") as stream:
                    array = Array(stream)
                    self.assertEqual(
                        (array.rows, array.columns), (size, size)
                    )
                    self.assertFalse(array.fortran)
                    self.assertEqual(array.fmt, "<q")

                    for top in range(0, size, 32):
                        height = min(32, size - top)
                        rows = array.read(top, 0, height, size)
                        for local_row, row_values in enumerate(rows):
                            row = top + local_row
                            expected = tuple(
                                ((row * size + column) % 2000) - 1000
                                for column in range(size)
                            )
                            self.assertEqual(row_values, expected)
            finally:
                primary.close()
                reference.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
