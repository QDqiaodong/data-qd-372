"""Joint review and atomic issuance for paired NPY engineering grids.

The reader follows the header, dtype, endianness and layout rules used by
:mod:`array_view.Array`, but it permits a missing tail.  Only complete fixed
width samples are decoded; a sample cut by the end of the payload is reported
as ``None``.

``publish`` streams its window in small row blocks.  Fortran-ordered sources
are read by contiguous logical columns and C-ordered sources by contiguous
logical rows, keeping both seek count and Python heap use bounded even for
2048 by 2048 grids.
"""

from __future__ import annotations

import ast
import array
import os
import re
import struct
import sys
import tempfile
from collections.abc import Sequence

# Allow this module to be loaded by file path or in an isolated interpreter
# where the containing project directory has not been added to sys.path.
_PROJECT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_DIRECTORY not in sys.path:
    sys.path.insert(0, _PROJECT_DIRECTORY)

from array_view import MAX_HEADER, MAX_VALUES, ArrayError, ExportError, exact

MAX_GRID_DIMENSION = 2048
MAX_APPROVALS = 64
PUBLISH_BLOCK_ROWS = 128

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1
UINT64_MASK = UINT64_MAX

_NPY_PREFIX = b"\x93NUMPY"
_DTYPE_RE = re.compile(r"(?:[<>][iu][1248]|\|[iu]1)")
_SINGLE_VALUE_FORMATS = {1: "b", 2: "h", 4: "i", 8: "q"}
_APPROVAL_CHOICES = ("primary", "reference")


class _Profile:
    """Parsed NPY metadata and the addressable source stream."""

    __slots__ = (
        "stream",
        "rows",
        "columns",
        "fortran",
        "itemsize",
        "byteorder",
        "array_type",
        "payload_offset",
        "complete_samples",
    )

    def __init__(
        self,
        stream,
        rows,
        columns,
        fortran,
        itemsize,
        byteorder,
        array_type,
        payload_offset,
        complete_samples,
    ):
        self.stream = stream
        self.rows = rows
        self.columns = columns
        self.fortran = fortran
        self.itemsize = itemsize
        self.byteorder = byteorder
        self.array_type = array_type
        self.payload_offset = payload_offset
        self.complete_samples = complete_samples


class _Block:
    """A small window block stored as compact decoded segment arrays.

    For C layout ``chunks`` is indexed by local row and each array contains
    the complete prefix of that row's requested columns.  For Fortran
    layout ``chunks`` is indexed by local column and each array contains the
    complete prefix of that column's requested rows.
    """

    __slots__ = ("fortran", "chunks", "counts")

    def __init__(self, fortran, chunks, counts):
        self.fortran = fortran
        self.chunks = chunks
        self.counts = counts

    def value(self, row, column):
        if self.fortran:
            complete_count = self.counts[column]
            if row >= complete_count:
                return None
            return self.chunks[column][row]

        complete_count = self.counts[row]
        if column >= complete_count:
            return None
        return self.chunks[row][column]


def _parse_profile(stream):
    """Parse one source using the same NPY rules as ``array_view.Array``.

    Unlike ``Array``, a payload shorter than the declared size is accepted.
    A payload longer than declared is still rejected.
    """
    try:
        stream.seek(0)
        prefix = exact(stream, 8)
        if prefix[:6] != _NPY_PREFIX or prefix[6:] not in (
            b"\x01\x00",
            b"\x02\x00",
        ):
            raise ArrayError("expected NPY version 1.0 or 2.0")

        header_length_size = 2 if prefix[6] == 1 else 4
        header_length = int.from_bytes(
            exact(stream, header_length_size), "little"
        )
        if not 1 <= header_length <= MAX_HEADER:
            raise ArrayError("header exceeds limit")
        header = exact(stream, header_length)

        try:
            if not header.endswith(b"\n"):
                raise ValueError
            syntax = ast.parse(header.decode("ascii").strip(), mode="eval").body
            if not isinstance(syntax, ast.Dict) or len(syntax.keys) != 3:
                raise ValueError
            spec = ast.literal_eval(syntax)
        except (SyntaxError, ValueError, RecursionError, TypeError) as exc:
            raise ArrayError("invalid array header") from exc

        if set(spec) != {"shape", "descr", "fortran_order"}:
            raise ArrayError("invalid header fields")

        dtype = spec["descr"]
        shape = spec["shape"]
        layout = spec["fortran_order"]
        if type(dtype) is not str or not _DTYPE_RE.fullmatch(dtype):
            raise ArrayError("unsupported integer dtype")
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or any(type(dimension) is not int for dimension in shape)
            or any(dimension < 0 for dimension in shape)
            or type(layout) is not bool
        ):
            raise ArrayError("expected a two-dimensional array")

        rows, columns = shape
        if not (1 <= rows <= MAX_GRID_DIMENSION
                and 1 <= columns <= MAX_GRID_DIMENSION):
            raise ArrayError("grid dimensions must be between 1 and 2048")

        itemsize = int(dtype[-1])
        payload_offset = stream.tell()
        declared_payload = rows * columns * itemsize

        try:
            stream.seek(0, os.SEEK_END)
            end_position = stream.tell()
        except (AttributeError, OSError) as exc:
            raise ArrayError("source stream must be seekable") from exc

        payload_length = end_position - payload_offset
        if payload_length < 0 or payload_length > declared_payload:
            raise ArrayError("payload length does not match shape")

        byte_order = ">" if dtype[0] == ">" else "<"
        array_type = _SINGLE_VALUE_FORMATS[itemsize]
        if dtype[1] == "u":
            array_type = array_type.upper()

        return _Profile(
            stream=stream,
            rows=rows,
            columns=columns,
            fortran=layout,
            itemsize=itemsize,
            byteorder=byte_order,
            array_type=array_type,
            payload_offset=payload_offset,
            complete_samples=payload_length // itemsize,
        )
    except ArrayError:
        raise
    except (OSError, struct.error) as exc:
        raise ArrayError("cannot read NPY source header") from exc


def _read_segment_array(profile, first_sample_index, sample_count):
    """Seek once and decode a sample-aligned physical segment compactly."""
    values = array.array(profile.array_type)
    if sample_count <= 0:
        return values

    offset = (
        profile.payload_offset
        + first_sample_index * profile.itemsize
    )
    profile.stream.seek(offset)
    raw = exact(profile.stream, sample_count * profile.itemsize)
    values.frombytes(raw)
    native_byteorder = "<" if sys.byteorder == "little" else ">"
    if profile.byteorder != native_byteorder:
        values.byteswap()
    return values


def _read_block(profile, top, block_height, left, width):
    """Read one row block using each layout's contiguous physical segments."""
    chunks = []
    counts = []

    if not profile.fortran:
        # C order: every requested row is one contiguous sample run.
        for local_row in range(block_height):
            row = top + local_row
            first_index = row * profile.columns + left
            remaining = profile.complete_samples - first_index
            complete_count = (
                width if remaining >= width else max(0, remaining)
            )
            chunks.append(
                _read_segment_array(profile, first_index, complete_count)
            )
            counts.append(complete_count)
    else:
        # Fortran order: every requested logical column is contiguous along
        # its rows.  The block covers the same row range in every column.
        for local_column in range(width):
            column = left + local_column
            first_index = column * profile.rows + top
            remaining = profile.complete_samples - first_index
            complete_count = (
                block_height
                if remaining >= block_height
                else max(0, remaining)
            )
            chunks.append(
                _read_segment_array(
                    profile, first_index, complete_count
                )
            )
            counts.append(complete_count)

    return _Block(profile.fortran, chunks, counts)


def _validate_inspect_window(top, left, height, width, rows, columns):
    if (
        any(type(value) is not int for value in (top, left, height, width))
        or any(value < 0 for value in (top, left, height, width))
        or top + height > rows
        or left + width > columns
        or height > MAX_VALUES
        or width > MAX_VALUES
        or height * width > MAX_VALUES
    ):
        raise ArrayError("window out of bounds or exceeds value limit")


def _validate_publish_rect(rect, rows, columns):
    if not isinstance(rect, tuple) or len(rect) != 4:
        raise ArrayError("rect must be a tuple of (top, left, height, width)")
    top, left, height, width = rect
    if (
        any(type(value) is not int for value in rect)
        or any(value < 0 for value in rect)
        or height == 0
        or width == 0
        or top + height > rows
        or left + width > columns
    ):
        raise ArrayError("publish rectangle is out of bounds or empty")
    return top, left, height, width


def _validate_approvals(approvals, rows, columns):
    if not isinstance(approvals, dict):
        raise ArrayError("approvals must be a dictionary")
    if len(approvals) > MAX_APPROVALS:
        raise ArrayError("at most 64 approvals are allowed")

    for coordinate, approval in approvals.items():
        if not isinstance(coordinate, tuple) or len(coordinate) != 2:
            raise ArrayError("approval key must be an (row, column) tuple")
        row, column = coordinate
        if (
            type(row) is not int
            or type(column) is not int
            or row < 0
            or column < 0
            or row >= rows
            or column >= columns
        ):
            raise ArrayError("approval coordinate is outside the grid")

        if (
            not isinstance(approval, Sequence)
            or isinstance(approval, (str, bytes, bytearray, memoryview))
            or len(approval) != 3
        ):
            raise ArrayError(
                "approval value must be "
                "(primary_value, reference_value, choice)"
            )
        primary_value, reference_value, choice = approval
        if (
            type(primary_value) is not int
            or type(reference_value) is not int
        ):
            raise ArrayError("approval review readings must be integers")
        if type(choice) is not str or choice not in _APPROVAL_CHOICES:
            raise ArrayError("approval choice must be 'primary' or 'reference'")

    return approvals


def _build_npy_header(dtype, height, width):
    specification = repr(
        {"descr": dtype, "fortran_order": False, "shape": (height, width)}
    )
    specification_bytes = specification.encode("ascii")
    header_length_size = 2  # NPY 1.0 header length field
    padding = b" " * (
        -(
            8
            + header_length_size
            + len(specification_bytes)
            + 1  # terminating newline
        )
        % 64
    )
    header_block = specification_bytes + padding + b"\n"
    return (
        _NPY_PREFIX
        + b"\x01\x00"
        + len(header_block).to_bytes(header_length_size, "little")
        + header_block
    )


class SurveyPair:
    """A pair of independently addressable primary/reference NPY streams."""

    def __init__(self, primary, reference):
        self._primary = _parse_profile(primary)
        self._reference = _parse_profile(reference)
        if (self._primary.rows, self._primary.columns) != (
            self._reference.rows,
            self._reference.columns,
        ):
            raise ArrayError("primary and reference grids have different shapes")
        self.primary = primary
        self.reference = reference
        self.rows = self._primary.rows
        self.columns = self._primary.columns

    def inspect(self, top, left, height, width):
        """Return row-major ``((primary_value, reference_value), ...)``."""
        _validate_inspect_window(
            top, left, height, width, self.rows, self.columns
        )
        if height == 0 or width == 0:
            return tuple(() for _ in range(height))

        primary_block = _read_block(
            self._primary, top, height, left, width
        )
        reference_block = _read_block(
            self._reference, top, height, left, width
        )

        result = []
        for row in range(height):
            result.append(
                tuple(
                    (
                        primary_block.value(row, column),
                        reference_block.value(row, column),
                    )
                    for column in range(width)
                )
            )
        return tuple(result)

    def publish(self, rect, approvals, target):
        """Validate and atomically write the reviewed C-order little-endian NPY."""
        top, left, height, width = _validate_publish_rect(
            rect, self.rows, self.columns
        )
        approval_map = _validate_approvals(
            approvals, self.rows, self.columns
        )

        target_path = os.fspath(target)
        target_directory = os.path.dirname(os.path.abspath(target_path))
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".survey-publish-",
            suffix=".npy.tmp",
            dir=target_directory,
        )
        output = None
        try:
            output = os.fdopen(descriptor, "wb")

            # Both candidate 64-bit encodings use the same eight two's-
            # complement bytes.  The header character is patched after the
            # selected values reveal whether any negative integer exists.
            provisional_header = _build_npy_header("<u8", height, width)
            unsigned_character_offset = provisional_header.index(b"<u8") + 1
            output.write(provisional_header)

            has_negative = False
            has_high_unsigned = False
            row_pack_format = f"<{width}Q"

            for block_top in range(top, top + height, PUBLISH_BLOCK_ROWS):
                block_height = min(
                    PUBLISH_BLOCK_ROWS, top + height - block_top
                )
                primary_block = _read_block(
                    self._primary,
                    block_top,
                    block_height,
                    left,
                    width,
                )
                reference_block = _read_block(
                    self._reference,
                    block_top,
                    block_height,
                    left,
                    width,
                )

                for local_row in range(block_height):
                    global_row = block_top + local_row
                    encoded_row = []
                    for local_column in range(width):
                        global_column = left + local_column
                        primary_value = primary_block.value(
                            local_row, local_column
                        )
                        reference_value = reference_block.value(
                            local_row, local_column
                        )
                        selected = self._select_value(
                            global_row,
                            global_column,
                            primary_value,
                            reference_value,
                            approval_map,
                        )

                        if selected < 0:
                            has_negative = True
                            if has_high_unsigned:
                                raise ExportError(
                                    "range",
                                    "selected values do not share one "
                                    "64-bit output integer representation",
                                )
                            encoded_row.append(selected & UINT64_MASK)
                        elif selected > INT64_MAX:
                            has_high_unsigned = True
                            if has_negative:
                                raise ExportError(
                                    "range",
                                    "selected values do not share one "
                                    "64-bit output integer representation",
                                )
                            encoded_row.append(selected)
                        else:
                            encoded_row.append(selected)

                    output.write(struct.pack(row_pack_format, *encoded_row))

                # Release the compact block before reading the next block so
                # the traced heap never holds two generations of blocks.
                del primary_block, reference_block
                del encoded_row

            output.flush()
            output.seek(unsigned_character_offset)
            output.write(b"i" if has_negative else b"u")
            output.flush()
            output.close()
            output = None

            os.replace(temporary_path, target_path)
            return None
        except BaseException:
            if output is not None:
                try:
                    output.close()
                except OSError:
                    pass
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            except OSError:
                pass
            raise

    @staticmethod
    def _select_value(
        row, column, primary_value, reference_value, approvals
    ):
        coordinate = (row, column)

        if primary_value is None and reference_value is None:
            raise ExportError(
                "missing", f"both readings are missing at {coordinate}"
            )

        if primary_value is None:
            return reference_value
        if reference_value is None:
            return primary_value

        if primary_value == reference_value:
            return primary_value

        approval = approvals.get(coordinate)
        if approval is None:
            raise ExportError(
                "approval", f"different readings at {coordinate} need approval"
            )

        approved_primary, approved_reference, choice = approval
        if approved_primary != primary_value or (
            approved_reference != reference_value
        ):
            raise ExportError(
                "approval",
                f"approval at {coordinate} does not match current readings",
            )

        if choice == "primary":
            selected = primary_value
        else:
            selected = reference_value

        if selected < INT64_MIN or selected > UINT64_MAX:
            raise ExportError(
                "range", f"selected integer at {coordinate} is outside 64-bit range"
            )
        return selected
