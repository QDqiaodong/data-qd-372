"""Read rectangular windows of fixed-width integers from a seekable NPY file."""
import array
import ast
import contextlib
import heapq
import io
import json
import mmap
import os
import re
import stat
import struct
import sys
import tempfile
import threading
import time
import zlib

MAX_HEADER = 4096
MAX_VALUES = 65536

# Tiled archives split the grid into 32 by 32 blocks; each block is an
# independent NPY and its directory entry points at a bounded byte run.
TILE_SIZE = 32
MAX_TILE_BYTES = 12300
MAX_GRID_DIMENSION = 512
FORMATS = {1: 'b', 2: 'h', 4: 'i', 8: 'q'}

GRID_STORE_SCHEMA = 1
MAX_COMMIT_CHANGES = 64
BATCH_DIRECTORY = "batches"
SNAPSHOT_DIRECTORY = "snapshots"
VIEW_DIRECTORY = "views"
CURRENT_FILENAME = "current.json"
META_FILENAME = "grid-store.json"
OPERATION_LOCK_FILENAME = "op.lock"

# Reference switching keeps its external-merge scratch work in its own
# directory so reclaim never disturbs a switch paused at its checkpoint.
SWITCH_DIRECTORY = "switchwork"
REFERENCES_FILENAME = "references.json"
MAX_REVIEW_CONFLICTS = 4096
_SORT_RUN_RECORDS = 1024

EXPORT_DIRECTORY = "exports"
MAX_EXPORTS = 8
# Rows are generated in small C-order chunks; corrections are pre-grouped so
# only one chunk's notes need to be decoded at a time.
EXPORT_CHUNK_ROWS = 16
# The first delivery checkpoint covers exactly this many rows (or all rows in
# a smaller grid) and is taken before the output becomes public.
EXPORT_CHECKPOINT_ROWS = 256
_EXPORT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

_BATCH_MAGIC = b"GVB1"
_BATCH_HEADER = struct.Struct("<4sBBBI")
_EXPORT_LOCK_FILENAME = "export.lock"
# Corrections are merged externally so no revision's full override set is
# ever held in memory: one sorted run per commit, and 64-way fan-in merges.
_SORT_INPUT_RECORDS = 1024
_MERGE_FAN_IN = 64
_EXPORT_TYPECODES = {1: "b", 2: "h", 4: "i", 8: "q"}
_SNAPSHOT_MAGIC = b"GSS1"
# Version 2 snapshots are coordinate-sorted and every record also carries the
# origin revision of the latest explicit write at that coordinate.  They
# support external merge compaction and binary-search window lookups.
_SNAPSHOT_V2_MAGIC = b"GSS2"
_SNAPSHOT_HEADER = struct.Struct("<4sBBQQ")
_COORDINATE_STRUCT = struct.Struct("<I")
# V2 record: coordinate, origin revision, value.
_SNAPSHOT_V2_RECORD_EXTRA = 4
_ORIGIN_STRUCT = struct.Struct("<I")
# Layout of the packed ``<4sBBQQ`` snapshot header.
_SNAPSHOT_REVISION_OFFSET = 6
_SNAPSHOT_COUNT_OFFSET = 14


class ArrayError(ValueError):
    pass


class ReferenceError(ValueError):
    """A reference review credential no longer matches the live state.

    ``code == "stale"`` means the candidate path or active reference changed,
    or the conflict set, one of its value triples or a conflict point's write
    identity changed since :meth:`GridStore.review_reference` returned.  A
    stale refusal never consumes a revision and changes nothing on disk.
    """

    def __init__(self, code="stale", message=None):
        self.code = code
        super().__init__(message if message is not None else code)


class ExportError(ValueError):
    """A reviewed window could not be issued, or an export was refused.

    ``code`` is one of ``missing``, ``approval``, ``range`` for reviewed
    windows, or ``destination_changed`` when a delivery destination no longer
    matches the file pinned when the export began.
    """

    def __init__(self, code, message=None):
        self.code = code
        super().__init__(message if message is not None else code)


def exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ArrayError('truncated array')
        data.extend(chunk)
    return data


class Array:
    def __init__(self, stream):
        self.stream = stream
        stream.seek(0)
        prefix = exact(stream, 8)
        if prefix[:6] != b'\x93NUMPY' or prefix[6:] not in (b'\x01\x00', b'\x02\x00'):
            raise ArrayError('expected NPY version 1.0 or 2.0')
        width = 2 if prefix[6] == 1 else 4
        length = int.from_bytes(exact(stream, width), 'little')
        if not 1 <= length <= MAX_HEADER:
            raise ArrayError('header exceeds limit')
        header = exact(stream, length)
        try:
            if not header.endswith(b'\n'):
                raise ValueError
            syntax = ast.parse(header.decode('ascii').strip(), mode='eval').body
            if not isinstance(syntax, ast.Dict) or len(syntax.keys) != 3:
                raise ValueError
            spec = ast.literal_eval(syntax)
        except (SyntaxError, ValueError, RecursionError, TypeError) as exc:
            raise ArrayError('invalid array header') from exc
        if set(spec) != {'shape', 'descr', 'fortran_order'}:
            raise ArrayError('invalid header fields')
        dtype, shape, layout = spec['descr'], spec['shape'], spec['fortran_order']
        if type(dtype) is not str or not re.fullmatch(r'(?:[<>][iu][1248]|\|[iu]1)', dtype):
            raise ArrayError('unsupported integer dtype')
        if (type(shape) is not tuple or len(shape) != 2
                or any(type(x) is not int or not 0 <= x <= (1 << 31) for x in shape)
                or type(layout) is not bool):
            raise ArrayError('expected a two-dimensional array')
        self.rows, self.columns = shape
        self.dtype = dtype
        self.fortran = layout
        self.size = int(dtype[-1])
        char = FORMATS[self.size]
        self.fmt = ('>' if dtype[0] == '>' else '<') + (char if dtype[1] == 'i' else char.upper())
        self.offset = stream.tell()
        stream.seek(0, 2)
        if stream.tell() != self.offset + self.rows * self.columns * self.size:
            raise ArrayError('payload length does not match shape')

    def read(self, top, left, height, width):
        if (any(type(x) is not int or x < 0 for x in (top, left, height, width))
                or top + height > self.rows or left + width > self.columns
                or height > MAX_VALUES or width > MAX_VALUES or height * width > MAX_VALUES):
            raise ArrayError('window out of bounds or exceeds value limit')
        if not width or not height:
            return tuple(() for _ in range(height))
        if self.fortran:
            columns = [self._line(col * self.rows + top, height) for col in range(left, left + width)]
            return tuple(zip(*columns))
        return tuple(self._line(row * self.columns + left, width) for row in range(top, top + height))

    def _line(self, start, count):
        self.stream.seek(self.offset + start * self.size)
        return tuple(value for value, in struct.iter_unpack(self.fmt, exact(self.stream, count * self.size)))


_TILE_HEADER = struct.Struct("<4sHH")
_TILE_ENTRY = struct.Struct("<III")
# One byte per cell: 0 unknown, 1 trusted and inside the ceiling, 2 trusted
# but above the ceiling.  Translation yields the cells a route may use.
_TRUSTED_CELLS = bytes([1 if x == 1 else 0 for x in range(256)])
_UNKNOWN_PASSABLE = bytes([1 if x < 2 else 0 for x in range(256)])
# Padding cells are marked 3 so neither map admits them.


class TileGrid:
    """Window reads and passage checks over a tiled ``TGA1`` NPY archive.

    Construction reads only the fixed header and the directory.  Tile
    payloads stay on the source until a window actually touches them, and a
    tile that is short, fails its CRC-32 or is not a valid NPY with the
    expected shape simply contributes ``None`` cells.
    """

    def __init__(self, stream):
        self.stream = stream
        stream.seek(0)
        try:
            prefix = exact(stream, _TILE_HEADER.size)
        except ArrayError:
            raise ArrayError('truncated tile archive header') from None
        magic, rows, columns = _TILE_HEADER.unpack(bytes(prefix))
        if magic != b'TGA1':
            raise ArrayError('expected a TGA1 archive')
        if not (1 <= rows <= MAX_GRID_DIMENSION
                and 1 <= columns <= MAX_GRID_DIMENSION):
            raise ArrayError('tile archive dimensions are out of range')
        self.rows = rows
        self.columns = columns
        self.tile_rows = (rows + TILE_SIZE - 1) // TILE_SIZE
        self.tile_columns = (columns + TILE_SIZE - 1) // TILE_SIZE
        count = self.tile_rows * self.tile_columns
        directory_end = _TILE_HEADER.size + count * _TILE_ENTRY.size
        try:
            raw = exact(stream, count * _TILE_ENTRY.size)
        except ArrayError:
            raise ArrayError('truncated tile directory') from None

        entries = []
        expected = directory_end
        for offset, length, crc in _TILE_ENTRY.iter_unpack(bytes(raw)):
            if not 1 <= length <= MAX_TILE_BYTES:
                raise ArrayError('invalid tile length')
            if offset != expected:
                raise ArrayError('invalid tile directory layout')
            entries.append((offset, length, crc))
            expected += length
        self.entries = entries
        self.declared_end = expected

        stream.seek(0, 2)
        self.file_length = stream.tell()
        if self.file_length < directory_end:
            raise ArrayError('truncated tile directory')
        if self.file_length > self.declared_end:
            raise ArrayError('bytes follow the last declared tile')

    # -- tiled payload access ---------------------------------------------

    def _tile_shape(self, tile_row, tile_column):
        top = tile_row * TILE_SIZE
        left = tile_column * TILE_SIZE
        return min(TILE_SIZE, self.rows - top), min(TILE_SIZE, self.columns - left)

    def _tile_values(self, tile_row, tile_column):
        """Decode one tile, or return ``None`` when it must be unknown."""
        entry = self.entries[tile_row * self.tile_columns + tile_column]
        offset, length, crc = entry
        if self.file_length < offset + length:
            return None
        try:
            self.stream.seek(offset)
            data = exact(self.stream, length)
        except ArrayError:
            return None
        if zlib.crc32(data) != crc:
            return None
        expected = self._tile_shape(tile_row, tile_column)
        try:
            tile = Array(io.BytesIO(bytes(data)))
            if (tile.rows, tile.columns) != expected:
                return None
            return tile.read(0, 0, expected[0], expected[1])
        except ArrayError:
            return None

    def _window(self, top, left, height, width):
        values = [[None] * width for _ in range(height)]
        first_row = top // TILE_SIZE
        last_row = (top + height - 1) // TILE_SIZE
        first_column = left // TILE_SIZE
        last_column = (left + width - 1) // TILE_SIZE
        for tile_row in range(first_row, last_row + 1):
            tile_top = tile_row * TILE_SIZE
            tile_height, _ = self._tile_shape(tile_row, 0)
            for tile_column in range(first_column, last_column + 1):
                tile_left = tile_column * TILE_SIZE
                _, tile_width = self._tile_shape(0, tile_column)
                tile = self._tile_values(tile_row, tile_column)
                if tile is None:
                    continue
                row_start = max(top, tile_top)
                row_stop = min(top + height, tile_top + tile_height)
                column_start = max(left, tile_left)
                column_stop = min(left + width, tile_left + tile_width)
                for row in range(row_start, row_stop):
                    source = tile[row - tile_top]
                    target = values[row - top]
                    for column in range(column_start, column_stop):
                        target[column - left] = source[column - tile_left]
        return tuple(tuple(row) for row in values)

    def read(self, top, left, height, width):
        if (any(type(x) is not int or x < 0 for x in (top, left, height, width))
                or top + height > self.rows or left + width > self.columns
                or height > MAX_VALUES or width > MAX_VALUES or height * width > MAX_VALUES):
            raise ArrayError('window out of bounds or exceeds value limit')
        if not width or not height:
            return tuple(() for _ in range(height))
        return self._window(top, left, height, width)

    # -- passage checks ----------------------------------------------------

    @staticmethod
    def _cell(point, name):
        try:
            row, column = point
        except (TypeError, ValueError):
            raise ArrayError(f'{name} must be a pair of cell coordinates') from None
        if type(row) is not int or type(column) is not int:
            raise ArrayError(f'{name} must be a pair of cell coordinates')
        return row, column

    def _state(self, ceiling):
        """Scan every tile once into a per-cell byte map."""
        columns = self.columns
        state = bytearray(self.rows * columns)
        for tile_row in range(self.tile_rows):
            tile_top = tile_row * TILE_SIZE
            for tile_column in range(self.tile_columns):
                tile_left = tile_column * TILE_SIZE
                tile_height, tile_width = self._tile_shape(tile_row, tile_column)
                tile = self._tile_values(tile_row, tile_column)
                if tile is None:
                    continue
                base = tile_top * columns + tile_left
                for row in range(tile_height):
                    values = tile[row]
                    start = base + row * columns
                    for column in range(tile_width):
                        state[start + column] = 1 if values[column] <= ceiling else 2
        return state

    def _two_paths(self, allowed, start, end):
        """Return whether two internally cell-disjoint routes exist.

        ``allowed`` is ``state`` over the grid padded with one impassable
        row and column on every side, so neighbour walks need no bounds
        checks.  Each real cell has unit capacity except the two endpoints,
        which may be shared by both routes.  For an outgoing arc from a cell,
        ``flow`` records which neighbouring arcs are saturated; ``used``
        records the spent internal arc from a cell's in-node to its out-node.
        """
        stride = self.columns + 2
        width = stride * (self.rows + 2)
        source = 2 * start + 1  # out-node of the start cell
        sink = 2 * end          # in-node of the end cell
        flow = bytearray(width)
        used = bytearray(width)
        parent = array.array('i', [-1]) * (2 * width)
        queue = array.array('i')
        seen = bytearray(2 * width)
        for _ in range(2):
            seen[:] = bytes(2 * width)
            del queue[:]
            seen[source] = 1
            parent[source] = source
            queue.append(source)
            index = 0
            found = False
            while index < len(queue):
                node = queue[index]
                index += 1
                if node == sink:
                    found = True
                    break
                cell = node >> 1
                if node & 1:
                    # Leave the cell for a neighbour, or retrace the cell's
                    # own spent internal arc back to its in-node.
                    flags = flow[cell]
                    for neighbour, bit in ((cell - stride, 1), (cell + stride, 2),
                                           (cell - 1, 4), (cell + 1, 8)):
                        if (neighbour < width and not flags & bit
                                and allowed[neighbour]):
                            other = 2 * neighbour
                            if not seen[other]:
                                seen[other] = 1
                                parent[other] = node
                                queue.append(other)
                    if used[cell]:
                        other = node - 1
                        if not seen[other]:
                            seen[other] = 1
                            parent[other] = node
                            queue.append(other)
                else:
                    # Enter the cell: spend its internal arc (unless it is an
                    # endpoint), or retrace an inbound neighbouring arc.
                    if (allowed[cell]
                            and (cell == start or cell == end or not used[cell])):
                        other = node + 1
                        if not seen[other]:
                            seen[other] = 1
                            parent[other] = node
                            queue.append(other)
                    for neighbour, flag in ((cell - 1, 8), (cell + 1, 4),
                                            (cell - stride, 2),
                                            (cell + stride, 1)):
                        if 0 <= neighbour < width and flow[neighbour] & flag:
                            other = 2 * neighbour + 1
                            if not seen[other]:
                                seen[other] = 1
                                parent[other] = node
                                queue.append(other)
            if not found:
                return False
            node = sink
            while node != source:
                previous = parent[node]
                if previous & 1:
                    origin = previous >> 1
                    destination = node >> 1
                    if origin == destination:
                        used[origin] = 0
                    else:
                        flow[origin] ^= self._arc_flag(origin, destination, stride)
                else:
                    destination = previous >> 1
                    origin = node >> 1
                    if origin == destination:
                        used[origin] = 1
                    else:
                        flow[origin] ^= self._arc_flag(origin, destination, stride)
                node = previous
        return True

    @staticmethod
    def _arc_flag(origin, destination, stride):
        difference = origin - destination
        if difference == stride:
            return 1
        if difference == -stride:
            return 2
        if difference == 1:
            return 4
        return 8

    def passage(self, start, end, ceiling):
        start_row, start_column = self._cell(start, 'start')
        end_row, end_column = self._cell(end, 'end')
        for row, column, name in ((start_row, start_column, 'start'),
                                  (end_row, end_column, 'end')):
            if not (0 <= row < self.rows and 0 <= column < self.columns):
                raise ArrayError(f'{name} is outside the grid')
        if (start_row, start_column) == (end_row, end_column):
            raise ArrayError('start and end must differ')
        if abs(start_row - end_row) + abs(start_column - end_column) == 1:
            raise ArrayError('start and end must not be adjacent')
        if type(ceiling) is not int or not -(1 << 63) <= ceiling <= (1 << 64) - 1:
            raise ArrayError('ceiling is not an integer a native type can hold')
        state = self._state(ceiling)
        stride = self.columns + 2
        start = (start_row + 1) * stride + start_column + 1
        end = (end_row + 1) * stride + end_column + 1
        # State is mapped into a padded copy so the solver can walk past the
        # border without bounds checks; padding cells remain not allowed.
        padded = bytearray([3]) * (stride * (self.rows + 2))
        for row in range(self.rows):
            begin = row * self.columns
            target = (row + 1) * stride + 1
            padded[target:target + self.columns] = state[begin:begin + self.columns]
        trusted = padded.translate(_TRUSTED_CELLS)
        if trusted[start] and trusted[end]:
            # Only build the looser passability map when distrust matters;
            # that keeps the peak small for a clear verdict.
            if self._two_paths(trusted, start, end):
                return 'clear'
        passable = padded.translate(_UNKNOWN_PASSABLE)
        if passable[start] and passable[end] and self._two_paths(passable, start, end):
            return 'unknown'
        return 'blocked'


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _fsync_directory(path):
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Directory fsync is a durability optimization; the atomic rename
        # protocol remains correct on filesystems which do not support it.
        pass


def _write_json_atomic(path, value, prefix=".tmp-", suffix=".json"):
    directory = os.path.dirname(os.path.abspath(path))
    fd, temporary = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("ascii")
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(directory)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _read_json_file(path, default):
    try:
        with open(path, "rb") as stream:
            return json.loads(stream.read().decode("utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArrayError(f"invalid GridStore metadata: {path}") from exc


def _read_lock_owner(path):
    try:
        with open(path, "rb") as stream:
            owner = json.loads(stream.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return owner if isinstance(owner, dict) else None


def _process_start_time(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as stream:
            stat = stream.read()
    except OSError:
        return None
    right = stat.rfind(b")")
    if right < 0:
        return None
    fields = stat[right + 2:].split()
    # Field 22 is starttime; the first token after ')' is field 3.
    try:
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def _pid_is_alive(pid, expected_start=None):
    if type(pid) is not int or pid <= 0:
        return False
    start = _process_start_time(pid)
    if start is None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True
    if start == 0:
        return False
    # The state token is field 3 and is the first parsed token.
    try:
        with open(f"/proc/{pid}/stat", "rb") as stream:
            stat = stream.read()
        right = stat.rfind(b")")
        state = stat[right + 2:].split()[0]
        if state == b"Z":
            return False
    except (OSError, IndexError):
        pass
    if expected_start is not None and type(expected_start) is int:
        return expected_start == start
    return True


@contextlib.contextmanager
def _operation_lock(state_dir):
    """Serialize short metadata operations across processes.

    ``O_EXCL`` creation works even on mounts where ``flock`` is not enforced.
    A lock left by a killed process is recovered using the owner PID and its
    process start time.  Slow input iteration happens before this lock is taken.
    """
    lock_path = os.path.join(state_dir, OPERATION_LOCK_FILENAME)
    deadline = time.monotonic() + 30.0
    fd = None

    while True:
        try:
            fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            owner = _read_lock_owner(lock_path)
            active = isinstance(owner, dict) and _pid_is_alive(
                owner.get("pid"), owner.get("start")
            )
            if not active:
                # Do not steal a lock whose owner file is still being written.
                if owner is None:
                    try:
                        age = time.time() - os.stat(lock_path).st_mtime
                    except OSError:
                        age = 10**9
                    if age < 0.5:
                        if time.monotonic() >= deadline:
                            raise ArrayError("GridStore operation lock is busy")
                        time.sleep(0.01)
                        continue
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(lock_path)
                continue
            if time.monotonic() >= deadline:
                raise ArrayError("GridStore operation lock is busy")
            time.sleep(0.01)

    try:
        owner = {
            "pid": os.getpid(),
            "start": _process_start_time(os.getpid()),
        }
        _write_all(fd, json.dumps(owner, separators=(",", ":")).encode("ascii"))
        with contextlib.suppress(OSError):
            os.fsync(fd)
        yield
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        with contextlib.suppress(FileNotFoundError):
            os.unlink(lock_path)


def _state_path(state_dir, relative_path):
    if type(relative_path) is not str or not relative_path or os.path.isabs(relative_path):
        return None
    root = os.path.abspath(state_dir)
    path = os.path.abspath(os.path.join(root, relative_path))
    if path != root and not path.startswith(root + os.sep):
        return None
    return path


def _canonical(path):
    return os.path.realpath(os.path.abspath(path))


def _valid_snapshot_descriptor(descriptor, current_revision, state_dir):
    if not isinstance(descriptor, dict):
        return None
    path = _state_path(state_dir, descriptor.get("path"))
    revision = descriptor.get("revision")
    if path is None or type(revision) is not int:
        return None
    if revision < 0 or revision > current_revision or not os.path.isfile(path):
        return None
    return {"path": os.path.relpath(path, os.path.abspath(state_dir)), "revision": revision}


def _apply_batch(path, value_format, itemsize, overrides):
    with open(path, "rb") as stream:
        data = stream.read()
    if len(data) < _BATCH_HEADER.size:
        raise ArrayError("invalid committed correction batch")

    magic, version, count, header_itemsize, record_bytes = _BATCH_HEADER.unpack_from(data)
    record_size = 4 + itemsize
    expected_record_bytes = count * record_size
    if (
        magic != _BATCH_MAGIC
        or version != 1
        or not 1 <= count <= MAX_COMMIT_CHANGES
        or header_itemsize != itemsize
        or record_bytes != expected_record_bytes
        or len(data) != _BATCH_HEADER.size + expected_record_bytes
    ):
        raise ArrayError("invalid committed correction batch")

    offset = _BATCH_HEADER.size
    for _ in range(count):
        coordinate = _COORDINATE_STRUCT.unpack_from(data, offset)[0]
        value = struct.unpack_from(value_format, data, offset + 4)[0]
        overrides[coordinate] = value
        offset += record_size


def _apply_snapshot(path, value_format, itemsize, overrides, expected_revision=None):
    with open(path, "rb") as stream:
        data = stream.read()
    if len(data) < _SNAPSHOT_HEADER.size:
        raise ArrayError("invalid correction snapshot")

    magic, version, header_itemsize, revision, count = _SNAPSHOT_HEADER.unpack_from(data)
    if magic not in (_SNAPSHOT_MAGIC, _SNAPSHOT_V2_MAGIC) or version != 1:
        raise ArrayError("invalid correction snapshot")
    record_size = 4 + itemsize + (
        _SNAPSHOT_V2_RECORD_EXTRA if magic == _SNAPSHOT_V2_MAGIC else 0
    )
    if (
        header_itemsize != itemsize
        or (expected_revision is not None and revision != expected_revision)
        or len(data) != _SNAPSHOT_HEADER.size + count * record_size
    ):
        raise ArrayError("invalid correction snapshot")

    offset = _SNAPSHOT_HEADER.size
    record_value_format = (
        _little_value_format(value_format)
        if magic == _SNAPSHOT_V2_MAGIC
        else value_format
    )
    value_field_offset = (
        4 + _SNAPSHOT_V2_RECORD_EXTRA
        if magic == _SNAPSHOT_V2_MAGIC
        else 4
    )
    for _ in range(count):
        coordinate = _COORDINATE_STRUCT.unpack_from(data, offset)[0]
        value = struct.unpack_from(
            record_value_format, data, offset + value_field_offset
        )[0]
        overrides[coordinate] = value
        offset += record_size


def _load_corrections(
    state_dir,
    value_format,
    itemsize,
    revision,
    snapshot_path=None,
    snapshot_revision=0,
):
    overrides = {}
    if snapshot_path is not None:
        _apply_snapshot(
            snapshot_path,
            value_format,
            itemsize,
            overrides,
            expected_revision=snapshot_revision,
        )
    for batch_revision in range(snapshot_revision + 1, revision + 1):
        batch_path = os.path.join(
            state_dir,
            BATCH_DIRECTORY,
            f"{batch_revision:08d}.bin",
        )
        _apply_batch(batch_path, value_format, itemsize, overrides)
    return overrides


# ---------------------------------------------------------------------------
# Streaming correction compaction
#
# Reference switches and reclaim never hold a revision's whole override set
# in memory.  Every artifact is read in bounded chunks, spilled into sorted
# fixed-width runs, and merged with a 64-way heap so the latest explicit
# write (highest origin revision) wins.  The merged output is a coordinate
# sorted GSS2 snapshot whose records also carry the write identity.
# ---------------------------------------------------------------------------

def _compact_record_size(itemsize):
    return 4 + _SNAPSHOT_V2_RECORD_EXTRA + itemsize


def _little_value_format(value_format):
    """The fixed little-endian format used inside GSS2 and compact runs.

    Coordinates and origin revisions are always little-endian; values follow
    suit so compact artifacts never depend on the active reference's byte
    order (which may change when the reference is switched).
    """
    return "<" + value_format[1:]


def _pack_compact_record(itemsize, value_format, coordinate, origin, value):
    return (
        _COORDINATE_STRUCT.pack(coordinate)
        + _ORIGIN_STRUCT.pack(origin)
        + struct.pack(_little_value_format(value_format), value)
    )


def _unpack_compact_record(data, offset, itemsize, value_format):
    coordinate = _COORDINATE_STRUCT.unpack_from(data, offset)[0]
    origin = _ORIGIN_STRUCT.unpack_from(
        data, offset + 4
    )[0]
    value = struct.unpack_from(
        _little_value_format(value_format),
        data,
        offset + 4 + _SNAPSHOT_V2_RECORD_EXTRA,
    )[0]
    return coordinate, origin, value


def _iter_snapshot_origin(path, itemsize, value_format):
    """Yield ``(coordinate, origin, value)`` notes from a GSS1/GSS2 file."""
    record_size = 4 + itemsize
    with open(path, "rb") as stream:
        header = exact(stream, _SNAPSHOT_HEADER.size)
        magic, version, header_itemsize, revision, count = _SNAPSHOT_HEADER.unpack(header)
        if magic not in (_SNAPSHOT_MAGIC, _SNAPSHOT_V2_MAGIC) or version != 1:
            raise ArrayError("invalid correction snapshot")
        if header_itemsize != itemsize:
            raise ArrayError("invalid correction snapshot")
        if magic == _SNAPSHOT_V2_MAGIC:
            record_size += _SNAPSHOT_V2_RECORD_EXTRA
            # GSS2 fixes values to little-endian independently of the
            # reference's own byte order.
            record_value_format = _little_value_format(value_format)
        else:
            record_value_format = value_format
        chunk_size = record_size * 1024
        buffered = b""
        seen = 0
        while seen < count:
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ArrayError("truncated correction snapshot")
            buffered += chunk
            usable = len(buffered) - len(buffered) % record_size
            for offset in range(0, usable, record_size):
                coordinate = _COORDINATE_STRUCT.unpack_from(buffered, offset)[0]
                if magic == _SNAPSHOT_V2_MAGIC:
                    origin = _ORIGIN_STRUCT.unpack_from(buffered, offset + 4)[0]
                    value = struct.unpack_from(
                        record_value_format,
                        buffered,
                        offset + 4 + _SNAPSHOT_V2_RECORD_EXTRA,
                    )[0]
                else:
                    # Legacy GSS1 snapshots predate write identities: the
                    # snapshot's own revision is the only known origin.
                    origin = revision
                    value = struct.unpack_from(
                        record_value_format, buffered, offset + 4
                    )[0]
                yield coordinate, origin, value
                seen += 1
            buffered = buffered[usable:]


def _iter_batch_origin(path, itemsize, value_format, revision):
    """Yield ``(coordinate, revision, value)`` notes from one batch file."""
    record_size = 4 + itemsize
    with open(path, "rb") as stream:
        header = exact(stream, _BATCH_HEADER.size)
        magic, version, count, header_itemsize, record_bytes = _BATCH_HEADER.unpack(header)
        if (
            magic != _BATCH_MAGIC
            or version != 1
            or not 1 <= count <= MAX_COMMIT_CHANGES
            or header_itemsize != itemsize
            or record_bytes != count * record_size
        ):
            raise ArrayError("invalid committed correction batch")
        chunk_size = record_size * 1024
        buffered = b""
        seen = 0
        while seen < count:
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ArrayError("truncated correction batch")
            buffered += chunk
            usable = len(buffered) - len(buffered) % record_size
            for offset in range(0, usable, record_size):
                coordinate = _COORDINATE_STRUCT.unpack_from(buffered, offset)[0]
                value = struct.unpack_from(value_format, buffered, offset + 4)[0]
                yield coordinate, revision, value
                seen += 1
            buffered = buffered[usable:]


def _spill_compact_run(records, path, itemsize, value_format):
    """Sort one bounded batch of notes and spill it to a run file."""
    records.sort(key=lambda note: (note[0], note[1]))
    payload = bytearray()
    with open(path, "wb") as stream:
        for coordinate, origin, value in records:
            payload.extend(
                _pack_compact_record(
                    itemsize, value_format, coordinate, origin, value
                )
            )
            if len(payload) >= 65536:
                stream.write(payload)
                payload.clear()
        if payload:
            stream.write(payload)


class _CompactRunReader:
    """Buffered reader over one sorted compact run."""

    __slots__ = ("_stream", "_record_size", "_itemsize", "_value_format",
                 "_buffer", "_offset", "_pending")

    def __init__(self, path, itemsize, value_format):
        self._stream = open(path, "rb")
        self._record_size = _compact_record_size(itemsize)
        self._itemsize = itemsize
        self._value_format = value_format
        self._buffer = b""
        self._offset = 0
        self._pending = None

    def _advance(self):
        while True:
            if self._offset < len(self._buffer):
                record = _unpack_compact_record(
                    self._buffer,
                    self._offset,
                    self._itemsize,
                    self._value_format,
                )
                self._offset += self._record_size
                return record
            self._buffer = self._stream.read(self._record_size * 256)
            self._offset = 0
            if not self._buffer:
                return None

    def peek(self):
        if self._pending is None:
            self._pending = self._advance()
        return self._pending

    def pop(self):
        record = self.peek()
        self._pending = None
        return record

    def close(self):
        with contextlib.suppress(OSError):
            self._stream.close()


_MERGE_FAN_IN = 64


def _iter_merged_group(run_paths, itemsize, value_format):
    """Stream the latest-write-per-point merge of one bounded run group.

    At most ``len(run_paths)`` (≤ fan-in) readers are open, and the heap only
    holds one head record per reader.
    """
    readers = [
        _CompactRunReader(path, itemsize, value_format) for path in run_paths
    ]
    heap = []
    try:
        for index, reader in enumerate(readers):
            record = reader.peek()
            if record is not None:
                coordinate, origin, value = record
                heapq.heappush(heap, (coordinate, -origin, -index, value))

        previous = None
        while heap:
            coordinate, negative_origin, negative_index, value = heapq.heappop(heap)
            index = -negative_index
            reader = readers[index]
            reader.pop()
            record = reader.peek()
            if record is not None:
                next_coordinate, next_origin, next_value = record
                heapq.heappush(
                    heap,
                    (next_coordinate, -next_origin, -index, next_value),
                )
            if coordinate == previous:
                continue
            previous = coordinate
            yield coordinate, -negative_origin, value
    finally:
        for reader in readers:
            reader.close()


def _spill_merged_group(run_paths, destination, itemsize, value_format):
    """Stream one group's merge into a sorted compact run file."""
    payload = bytearray()
    with open(destination, "wb") as stream:
        for coordinate, origin, value in _iter_merged_group(
            run_paths, itemsize, value_format
        ):
            payload.extend(
                _pack_compact_record(
                    itemsize, value_format, coordinate, origin, value
                )
            )
            if len(payload) >= 65536:
                stream.write(payload)
                payload.clear()
        if payload:
            stream.write(payload)


def _iter_merged_notes(run_paths, itemsize, value_format, scratch_directory,
                       tag):
    """Yield the latest write per point via a bounded-fan-in tiered merge.

    Each merge tier opens at most :data:`_MERGE_FAN_IN` readers and streams
    its output to a scratch file, so peak resident memory stays small however
    many input runs exist.
    """
    tier = list(run_paths)
    generation = 0
    temporary_files = []
    try:
        while len(tier) > _MERGE_FAN_IN:
            next_tier = []
            for start in range(0, len(tier), _MERGE_FAN_IN):
                group = tier[start:start + _MERGE_FAN_IN]
                path = os.path.join(
                    scratch_directory, f"tier-{tag}-{generation:06d}.tmp"
                )
                _spill_merged_group(group, path, itemsize, value_format)
                temporary_files.append(path)
                next_tier.append(path)
                generation += 1
            tier = next_tier
        for note in _iter_merged_group(tier, itemsize, value_format):
            yield note
    finally:
        for path in temporary_files:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)


def _merge_compact_runs(run_paths, destination, itemsize, value_format,
                        release=None, scratch_directory=None, tag="merge"):
    """Merge sorted runs, latest write wins, skipping released coordinates.

    Writes a GSS2 snapshot (with a placeholder header patched at the end) and
    returns the number of records it contains.
    """
    if scratch_directory is None:
        scratch_directory = os.path.dirname(destination)
    count = 0
    with open(destination, "wb") as stream:
        stream.write(
            _SNAPSHOT_HEADER.pack(_SNAPSHOT_V2_MAGIC, 1, itemsize, 0, 0)
        )
        payload = bytearray()
        for coordinate, origin, value in _iter_merged_notes(
            run_paths, itemsize, value_format, scratch_directory, tag
        ):
            if release is not None and coordinate in release:
                continue
            payload.extend(
                _pack_compact_record(
                    itemsize, value_format, coordinate, origin, value
                )
            )
            count += 1
            if len(payload) >= 65536:
                stream.write(payload)
                payload.clear()
        if payload:
            stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(0)
        stream.write(
            _SNAPSHOT_HEADER.pack(_SNAPSHOT_V2_MAGIC, 1, itemsize, 0, count)
        )
    return count


def _valid_export_id(export_id):
    return type(export_id) is str and _EXPORT_ID_RE.fullmatch(export_id) is not None


def _capture_identity(path):
    """Return a comparable identity for ``path``'s regular-file version.

    The identity covers a regular file's device, inode, size and modification
    time.  A missing path, a directory, or any other non-regular entry is
    represented as absent, so a receiver who replaces the destination with a
    directory is detected as a change.
    """
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return {"kind": "absent"}
    except OSError:
        return {"kind": "absent"}
    except TypeError:
        return {"kind": "absent"}
    if not stat.S_ISREG(info.st_mode):
        return {"kind": "absent"}
    return {
        "kind": "file",
        "dev": info.st_dev,
        "ino": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
    }


def _npy_header(dtype, rows, columns):
    """Build an NPY 1.0 header for a C-order array using ``dtype``."""
    specification = repr(
        {
            "descr": dtype,
            "fortran_order": False,
            "shape": (rows, columns),
        }
    )
    specification_bytes = specification.encode("ascii")
    padding = b" " * (-(8 + 2 + len(specification_bytes) + 1) % 64)
    return (
        b"\x93NUMPY"
        + b"\x01\x00"
        + len(specification_bytes + padding + b"\n").to_bytes(2, "little")
        + specification_bytes
        + padding
        + b"\n"
    )


def _read_export_owner(path):
    try:
        with open(path, "rb") as stream:
            owner = json.loads(stream.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return owner if isinstance(owner, dict) else None


def _try_export_lock(state_dir):
    """Acquire the single in-flight export lock, or return ``None``.

    A lock whose owner is still alive (or whose inode lock is still held on
    platforms without ``/proc``) blocks another export.  A lock left by a
    killed process is stale and is reclaimed.  The function never waits;
    callers report a busy lock immediately.
    """
    path = os.path.join(state_dir, _EXPORT_LOCK_FILENAME)
    for _ in range(3):
        try:
            descriptor = os.open(
                path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:
            if _export_lock_is_active(path):
                return None
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
            continue

        try:
            owner = {
                "pid": os.getpid(),
                "start": _process_start_time(os.getpid()),
            }
            _write_all(
                descriptor,
                json.dumps(owner, separators=(",", ":")).encode("ascii"),
            )
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(descriptor)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
            raise
        return descriptor
    return None


def _export_lock_is_active(path):
    owner = _read_export_owner(path)
    if owner is not None and _pid_is_alive(owner.get("pid"), owner.get("start")):
        return True
    # On systems where the declared owner cannot be inspected, an inode level
    # lock tells us that some live process still holds the lock.
    try:
        descriptor = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        with contextlib.suppress(OSError):
            os.close(descriptor)


def _release_export_lock(descriptor, state_dir):
    path = os.path.join(state_dir, _EXPORT_LOCK_FILENAME)
    with contextlib.suppress(OSError):
        os.close(descriptor)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _export_value_character(itemsize, signed):
    character = _EXPORT_TYPECODES[itemsize]
    return character if signed else character.upper()


def _export_little_format(itemsize, signed):
    """Return the NPY dtype for a ``<``-ordered integer of ``itemsize``."""
    if itemsize == 1:
        return "|" + ("i" if signed else "u") + "1"
    return "<" + ("i" if signed else "u") + str(itemsize)


def _read_export_json(path, default=None):
    try:
        with open(path, "rb") as stream:
            return json.loads(stream.read().decode("utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArrayError("invalid export journal") from exc


def _write_export_json(path, value):
    """Atomically replace a journal without temporary names reclaim scrubs."""
    directory = os.path.dirname(os.path.abspath(path))
    temporary = path + ".next"
    with open(temporary, "wb") as stream:
        payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("ascii")
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(directory)


def _iter_source_records(path, snapshot, itemsize, value_format):
    """Stream ``(coordinate, value)`` notes from one committed artifact.

    The source format stores coordinates little-endian and values in the
    baseline's own byte order and width; values are decoded to exact Python
    integers without materializing the whole artifact.
    """
    try:
        stream = open(path, "rb")
    except OSError as exc:
        raise ArrayError(f"missing correction artifact: {path}") from exc
    try:
        is_v2_snapshot = False
        if snapshot:
            header = exact(stream, _SNAPSHOT_HEADER.size)
            magic, version, header_itemsize, revision, count = _SNAPSHOT_HEADER.unpack(header)
            if (
                magic not in (_SNAPSHOT_MAGIC, _SNAPSHOT_V2_MAGIC)
                or version != 1
                or header_itemsize != itemsize
            ):
                raise ArrayError(f"invalid correction snapshot: {path}")
            is_v2_snapshot = magic == _SNAPSHOT_V2_MAGIC
            record_size = (
                4 + itemsize
                + (_SNAPSHOT_V2_RECORD_EXTRA if is_v2_snapshot else 0)
            )
        else:
            header = exact(stream, _BATCH_HEADER.size)
            magic, version, count, header_itemsize, record_bytes = _BATCH_HEADER.unpack(header)
            if (
                magic != _BATCH_MAGIC
                or version != 1
                or header_itemsize != itemsize
                or record_bytes != count * (4 + itemsize)
            ):
                raise ArrayError(f"invalid correction batch: {path}")
            record_size = 4 + itemsize

        # GSS2 values are always little-endian; batches and GSS1 snapshots
        # keep the baseline's own byte order.
        record_value_format = (
            _little_value_format(value_format)
            if is_v2_snapshot
            else value_format
        )
        for _ in range(count):
            record = stream.read(record_size)
            if len(record) != record_size:
                raise ArrayError(f"truncated correction artifact: {path}")
            coordinate = _COORDINATE_STRUCT.unpack_from(record)[0]
            value_offset = (
                4 + _SNAPSHOT_V2_RECORD_EXTRA
                if is_v2_snapshot
                else 4
            )
            value = struct.unpack_from(
                record_value_format, record, value_offset
            )[0]
            yield coordinate, value
    finally:
        stream.close()


class _CorrectionStream:
    """Sequential reader over the consolidated, coordinate-sorted notes.

    The file stores ``<I`` coordinate, a source rank used only during merging,
    and the value in the baseline's byte order and width.
    """

    __slots__ = ("_stream", "_record", "_buffer", "_offset", "_pending")

    def __init__(self, path, itemsize, signed):
        self._stream = open(path, "rb")
        self._record = struct.Struct(
            "<IQ" + _export_value_character(itemsize, signed)
        )
        self._buffer = b""
        self._offset = 0
        self._pending = None

    def _advance(self):
        while True:
            if self._offset < len(self._buffer):
                coordinate, _source, value = self._record.unpack_from(
                    self._buffer, self._offset
                )
                self._offset += self._record.size
                return (coordinate, value)
            self._buffer = self._stream.read(self._record.size * 1024)
            self._offset = 0
            if not self._buffer:
                return None

    def peek(self):
        if self._pending is None:
            self._pending = self._advance()
        return self._pending

    def pop(self):
        record = self.peek()
        self._pending = None
        return record

    def close(self):
        with contextlib.suppress(OSError):
            self._stream.close()


def _iter_run(path, record_struct):
    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(record_struct.size * 512)
            if not chunk:
                return
            if len(chunk) % record_struct.size:
                raise ArrayError("invalid intermediate correction run")
            for offset in range(0, len(chunk), record_struct.size):
                yield record_struct.unpack_from(chunk, offset)


def _write_run(path, records, record_struct):
    with open(path, "wb") as stream:
        payload = bytearray()
        for record in records:
            payload.extend(record_struct.pack(*record))
            if len(payload) >= 65536:
                stream.write(payload)
                payload.clear()
        if payload:
            stream.write(payload)


def _merge_runs(paths, destination, record_struct):
    """Merge sorted runs, preferring higher source order on equal coordinates."""
    iterators = [_iter_run(path, record_struct) for path in paths]
    heap = []
    for index, iterator in enumerate(iterators):
        record = next(iterator, None)
        if record is not None:
            coordinate, source, value = record
            heapq.heappush(heap, (coordinate, -source, index, value))
    with open(destination, "wb") as stream:
        payload = bytearray()
        previous = None
        while heap:
            coordinate, negative_source, index, value = heapq.heappop(heap)
            following = next(iterators[index], None)
            if following is not None:
                following_coordinate, following_source, following_value = following
                heapq.heappush(
                    heap,
                    (
                        following_coordinate,
                        -following_source,
                        index,
                        following_value,
                    ),
                )
            if coordinate == previous:
                continue
            previous = coordinate
            payload.extend(
                record_struct.pack(coordinate, -negative_source, value)
            )
            if len(payload) >= 65536:
                stream.write(payload)
                payload.clear()
        if payload:
            stream.write(payload)


class GridView:
    """A fixed-revision read view over the reference NPY active at open time."""

    def __init__(
        self,
        *,
        state_dir,
        base_path,
        rows,
        columns,
        value_format,
        itemsize,
        revision,
        snapshot_path,
        snapshot_revision,
        snapshot_version,
        registry_path,
        registry_fd,
    ):
        self.revision = revision
        self._state_dir = state_dir
        self._base_path = base_path
        self.rows = rows
        self.columns = columns
        self._value_format = value_format
        self._itemsize = itemsize
        self._snapshot_path = snapshot_path
        self._snapshot_revision = snapshot_revision
        # GSS2 snapshots are coordinate sorted, so a window resolves its
        # overrides with a binary search and a bounded byte range instead of
        # loading the whole correction state.
        self._snapshot_v2 = snapshot_version == 2
        self._registry_path = registry_path
        self._registry_fd = registry_fd
        self._base_file = None
        self._array = None
        self._overrides = None
        self._batch_cache = {}
        self._load_lock = threading.Lock()
        self._read_lock = threading.RLock()
        self._closed = False

    def _ensure_array(self):
        if self._array is None:
            self._base_file = open(self._base_path, "rb")
            self._array = Array(self._base_file)
        return self._array

    def _ensure_overrides(self):
        if self._overrides is None:
            with self._load_lock:
                if self._overrides is None:
                    self._overrides = _load_corrections(
                        self._state_dir,
                        self._value_format,
                        self._itemsize,
                        self.revision,
                        self._snapshot_path,
                        self._snapshot_revision,
                    )
        return self._overrides

    def _snapshot_window_overrides(
        self,
        first_coordinate,
        end_coordinate,
        left,
        width,
    ):
        """Read just the snapshot records inside one window's cell span.

        The binary search narrows to the row band's coordinate range; the
        column test then keeps only records belonging to the window itself.
        """
        record_size = _compact_record_size(self._itemsize)
        result = {}
        if self._snapshot_path is None:
            return result
        right = left + width
        with open(self._snapshot_path, "rb") as stream:
            header = exact(stream, _SNAPSHOT_HEADER.size)
            magic, _version, _itemsize, _revision, count = _SNAPSHOT_HEADER.unpack(header)
            if magic != _SNAPSHOT_V2_MAGIC:
                # The legacy fallback materializes the full state once.
                return self._ensure_overrides()
            data_start = _SNAPSHOT_HEADER.size
            lower, upper = 0, count

            def coordinate_at(index):
                stream.seek(data_start + index * record_size)
                return _COORDINATE_STRUCT.unpack(
                    exact(stream, 4)
                )[0]

            # Narrow the lower bound to the first record at or after the span.
            while lower < upper:
                middle = (lower + upper) // 2
                if coordinate_at(middle) < first_coordinate:
                    lower = middle + 1
                else:
                    upper = middle
            index = lower
            while index < count:
                stream.seek(data_start + index * record_size)
                record = exact(stream, record_size)
                coordinate = _COORDINATE_STRUCT.unpack_from(record)[0]
                if coordinate >= end_coordinate:
                    break
                if left <= coordinate % self.columns < right:
                    value = struct.unpack_from(
                        _little_value_format(self._value_format),
                        record,
                        4 + _SNAPSHOT_V2_RECORD_EXTRA,
                    )[0]
                    result[coordinate] = value
                index += 1
        return result

    def _batch_window_overrides(
        self,
        first_coordinate,
        end_coordinate,
        left,
        width,
    ):
        """Resolve the trailing batches for a window, at most 64 notes each."""
        result = {}
        right = left + width
        with self._load_lock:
            for batch_revision in range(
                self._snapshot_revision + 1, self.revision + 1
            ):
                overrides = self._batch_cache.get(batch_revision)
                if overrides is None:
                    overrides = {}
                    batch_path = os.path.join(
                        self._state_dir,
                        BATCH_DIRECTORY,
                        f"{batch_revision:08d}.bin",
                    )
                    _apply_batch(
                        batch_path,
                        self._value_format,
                        self._itemsize,
                        overrides,
                    )
                    self._batch_cache[batch_revision] = overrides
                for coordinate, value in overrides.items():
                    if (
                        first_coordinate <= coordinate < end_coordinate
                        and left <= coordinate % self.columns < right
                    ):
                        result[coordinate] = value
        return result

    def _window_overrides(self, first_coordinate, end_coordinate, left, width):
        if self._snapshot_v2:
            overrides = self._snapshot_window_overrides(
                first_coordinate, end_coordinate, left, width
            )
            overrides.update(
                self._batch_window_overrides(
                    first_coordinate, end_coordinate, left, width
                )
            )
            return overrides
        right = left + width
        return {
            coordinate: value
            for coordinate, value in self._ensure_overrides().items()
            if first_coordinate <= coordinate < end_coordinate
            and left <= coordinate % self.columns < right
        }

    def read(self, top, left, height, width):
        """Read a window using the same rules as :class:`Array.read`."""
        if self._closed:
            raise ArrayError("GridStore view is closed")
        with self._read_lock:
            array = self._ensure_array()
            baseline = array.read(top, left, height, width)
            if height == 0 or width == 0:
                return baseline

            first_coordinate = top * self.columns + left
            end_coordinate = (top + height - 1) * self.columns + left + width
            overrides = self._window_overrides(
                first_coordinate, end_coordinate, left, width
            )
            if not overrides:
                return baseline

            result = []
            for local_row, row_values in enumerate(baseline):
                global_row = top + local_row
                replaced = []
                append = replaced.append
                for column_offset, value in enumerate(row_values):
                    coordinate = global_row * self.columns + left + column_offset
                    corrected = overrides.get(coordinate)
                    append(value if corrected is None else corrected)
                result.append(tuple(replaced))
            return tuple(result)

    def close(self):
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            if self._base_file is not None:
                self._base_file.close()
        with contextlib.suppress(OSError):
            os.close(self._registry_fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._registry_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class GridStore:
    """Persistent, multi-process-safe online corrections for one NPY grid.

    The baseline NPY is only opened read-only and is never modified.  Each
    successful :meth:`commit` is one atomic revision containing one batch of
    at most 64 coordinate/value changes.
    """

    def __init__(self, base_path, state_dir):
        # The constructor argument always names the original reference; once
        # a switch has been published the active reference lives elsewhere and
        # is resolved from the state directory.
        self._original_base_path = os.path.abspath(os.fspath(base_path))
        self._base_path = self._original_base_path
        self._state_dir = os.path.abspath(os.fspath(state_dir))
        self._current_path = os.path.join(self._state_dir, CURRENT_FILENAME)
        self._meta_path = os.path.join(self._state_dir, META_FILENAME)
        self._references_path = os.path.join(
            self._state_dir, REFERENCES_FILENAME
        )
        self._batch_directory = os.path.join(self._state_dir, BATCH_DIRECTORY)
        self._snapshot_directory = os.path.join(self._state_dir, SNAPSHOT_DIRECTORY)
        self._view_directory = os.path.join(self._state_dir, VIEW_DIRECTORY)
        self._export_directory = os.path.join(self._state_dir, EXPORT_DIRECTORY)
        self._switch_directory = os.path.join(self._state_dir, SWITCH_DIRECTORY)

        os.makedirs(self._state_dir, exist_ok=True)
        os.makedirs(self._batch_directory, exist_ok=True)
        os.makedirs(self._snapshot_directory, exist_ok=True)
        os.makedirs(self._view_directory, exist_ok=True)
        os.makedirs(self._export_directory, exist_ok=True)
        os.makedirs(self._switch_directory, exist_ok=True)

        with open(self._base_path, "rb") as base_stream:
            base_array = Array(base_stream)

        self.rows = base_array.rows
        self.columns = base_array.columns
        self._dtype = base_array.dtype
        self._fortran = base_array.fortran
        self._value_format = base_array.fmt
        self._itemsize = base_array.size
        self._payload_offset = base_array.offset
        self._signed_integer = self._dtype[1] == "i"
        value_bits = self._itemsize * 8
        if self._signed_integer:
            self._minimum_value = -(1 << (value_bits - 1))
            self._maximum_value = (1 << (value_bits - 1)) - 1
        else:
            self._minimum_value = 0
            self._maximum_value = (1 << value_bits) - 1

        self._initialize_metadata()
        self._reference_history = self._load_reference_history()
        self._active_reference = self._resolve_active_reference()
        self._base_path = self._active_reference["path"]
        self._fortran = self._active_reference["fortran_order"]
        self._payload_offset = self._active_reference["payload_offset"]

    @staticmethod
    def _reference_descriptor(path, array=None):
        """Capture the durable identity and layout of a reference NPY."""
        try:
            info = os.stat(path)
        except OSError as exc:
            raise ArrayError("reference NPY cannot be inspected") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ArrayError("reference must be a regular NPY file")
        if array is None:
            with open(path, "rb") as stream:
                array = Array(stream)
        return {
            "path": os.path.abspath(path),
            "dev": info.st_dev,
            "ino": info.st_ino,
            "size": info.st_size,
            "mtime_ns": info.st_mtime_ns,
            "dtype": array.dtype,
            "fortran_order": array.fortran,
            "itemsize": array.size,
            "format": array.fmt,
            "payload_offset": array.offset,
            "shape": [array.rows, array.columns],
        }

    @staticmethod
    def _reference_identity(descriptor):
        """The portion of a descriptor that must stay byte-stable."""
        return {
            key: descriptor[key]
            for key in ("dev", "ino", "size", "mtime_ns")
        }

    def _load_reference_history(self):
        history = _read_json_file(self._references_path, [])
        if not isinstance(history, list):
            raise ArrayError("invalid reference history")
        for entry in history:
            if (
                not isinstance(entry, dict)
                or type(entry.get("since_revision")) is not int
                or not isinstance(entry.get("reference"), dict)
            ):
                raise ArrayError("invalid reference history")
        return history

    def _resolve_active_reference(self):
        current = self._read_current()
        descriptor = current.get("reference")
        if not isinstance(descriptor, dict) or "path" not in descriptor:
            descriptor = self._reference_descriptor(self._original_base_path)
        path = descriptor["path"]
        try:
            with open(path, "rb") as stream:
                active_array = Array(stream)
                actual = self._reference_descriptor(path, active_array)
        except FileNotFoundError as exc:
            raise ArrayError("active reference NPY is missing") from exc
        except OSError as exc:
            raise ArrayError("active reference NPY cannot be opened") from exc
        if (
            actual["shape"] != [self.rows, self.columns]
            or actual["itemsize"] != self._itemsize
            or actual["dtype"][1] != self._dtype[1]
        ):
            raise ArrayError("active reference no longer matches the grid profile")
        if self._reference_identity(actual) != self._reference_identity(descriptor):
            raise ArrayError("active reference NPY changed since it was registered")
        return actual

    def _initialize_metadata(self):
        try:
            base_stat = os.stat(self._base_path)
        except OSError as exc:
            raise ArrayError("cannot stat baseline NPY") from exc

        metadata = {
            "schema": GRID_STORE_SCHEMA,
            "base": {
                "path": self._base_path,
                "dev": base_stat.st_dev,
                "ino": base_stat.st_ino,
                "size": base_stat.st_size,
                "mtime_ns": base_stat.st_mtime_ns,
            },
            "shape": [self.rows, self.columns],
            "dtype": self._dtype,
            "fortran_order": self._fortran,
            "itemsize": self._itemsize,
            "format": self._value_format,
        }

        if os.path.exists(self._meta_path):
            stored = _read_json_file(self._meta_path, None)
            if not isinstance(stored, dict):
                raise ArrayError("invalid GridStore state metadata")
            if (
                stored.get("schema") != GRID_STORE_SCHEMA
                or stored.get("shape") != metadata["shape"]
                or stored.get("dtype") != metadata["dtype"]
                or stored.get("itemsize") != metadata["itemsize"]
                or stored.get("fortran_order") != metadata["fortran_order"]
            ):
                raise ArrayError("state directory belongs to a different NPY baseline")
            stored_base = stored.get("base")
            if isinstance(stored_base, dict) and stored_base.get("ino") is not None:
                if (
                    stored_base.get("dev") != metadata["base"]["dev"]
                    or stored_base.get("ino") != metadata["base"]["ino"]
                    or stored_base.get("size") != metadata["base"]["size"]
                ):
                    raise ArrayError("state directory belongs to a different NPY baseline")
            return

        _write_json_atomic(self._meta_path, metadata)

    def _read_current(self):
        current = _read_json_file(
            self._current_path,
            {"schema": GRID_STORE_SCHEMA, "revision": 0, "snapshot": None},
        )
        if not isinstance(current, dict):
            raise ArrayError("invalid current revision pointer")
        revision = current.get("revision", 0)
        if type(revision) is not int or revision < 0:
            raise ArrayError("invalid current revision pointer")
        return current

    @staticmethod
    def _revision(current):
        revision = current.get("revision", 0)
        if type(revision) is not int or revision < 0:
            raise ArrayError("invalid current revision pointer")
        return revision

    def commit(self, changes):
        """Validate and atomically commit one batch, returning its revision."""
        packed = bytearray()
        seen_coordinates = set()
        count = 0

        try:
            iterator = iter(changes)
        except TypeError as exc:
            raise ArrayError("commit changes must be an iterable of (row, column, value)") from exc

        # Do not catch exceptions raised by the caller's one-shot iterator:
        # they must propagate unchanged.
        for change in iterator:
            count += 1
            if count > MAX_COMMIT_CHANGES:
                raise ArrayError("a commit batch may contain at most 64 changes")
            if not isinstance(change, tuple) or len(change) != 3:
                raise ArrayError("each change must be a (row, column, value) tuple")

            row, column, value = change
            if type(row) is not int or type(column) is not int:
                raise ArrayError("correction coordinates must be integers")
            if row < 0 or row >= self.rows or column < 0 or column >= self.columns:
                raise ArrayError("correction coordinate is outside the baseline grid")

            coordinate = row * self.columns + column
            if coordinate in seen_coordinates:
                raise ArrayError("coordinates in one commit batch must be distinct")
            seen_coordinates.add(coordinate)

            if type(value) is not int:
                raise ArrayError("correction value must be an integer")
            if value < self._minimum_value or value > self._maximum_value:
                raise ArrayError(
                    "correction value is not exactly representable by the "
                    "baseline integer dtype"
                )

            packed.extend(_COORDINATE_STRUCT.pack(coordinate))
            packed.extend(struct.pack(self._value_format, value))

        if count == 0:
            raise ArrayError("a commit batch must contain between 1 and 64 changes")

        return self._publish_batch(count, bytes(packed))

    def _publish_batch(self, count, packed):
        with _operation_lock(self._state_dir):
            current = self._read_current()
            current_revision = self._revision(current)
            revision = current_revision + 1
            batch_relative = f"{BATCH_DIRECTORY}/{revision:08d}.bin"
            batch_path = os.path.join(self._state_dir, batch_relative)

            header = _BATCH_HEADER.pack(
                _BATCH_MAGIC,
                1,
                count,
                self._itemsize,
                len(packed),
            )
            fd, temporary = tempfile.mkstemp(
                prefix=f".{revision:08d}.",
                suffix=".tmp",
                dir=self._batch_directory,
            )
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(header)
                    stream.write(packed)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, batch_path)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary)
                raise
            _fsync_directory(self._batch_directory)

            snapshot = _valid_snapshot_descriptor(
                current.get("snapshot"), current_revision, self._state_dir
            )
            new_current = {
                "schema": GRID_STORE_SCHEMA,
                "revision": revision,
                "snapshot": snapshot,
                "latest_batch": batch_relative,
                "reference": current.get("reference"),
            }
            _write_json_atomic(self._current_path, new_current)
            return revision

    def open_view(self):
        """Open a read view pinned to the currently committed revision."""
        with _operation_lock(self._state_dir):
            current = self._read_current()
            revision = self._revision(current)

            snapshot_relative = None
            snapshot_path = None
            snapshot_revision = 0
            snapshot_version = 1
            snapshot = _valid_snapshot_descriptor(
                current.get("snapshot"), revision, self._state_dir
            )
            if snapshot is not None:
                snapshot_relative = snapshot["path"]
                snapshot_revision = snapshot["revision"]
                snapshot_path = os.path.join(self._state_dir, snapshot_relative)
                snapshot_version = self._snapshot_file_version(snapshot_path)

            view_id = os.urandom(16).hex()
            registry_name = f"{view_id}.view"
            registry_path = os.path.join(self._view_directory, registry_name)
            registry = {
                "id": view_id,
                "revision": revision,
                "pid": os.getpid(),
                "pid_start": _process_start_time(os.getpid()),
                "snapshot_path": snapshot_relative,
                "snapshot_revision": snapshot_revision,
                "reference_path": self._base_path,
            }
            registry_fd = os.open(
                registry_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            try:
                _write_all(
                    registry_fd,
                    json.dumps(registry, separators=(",", ":")).encode("ascii"),
                )
                with contextlib.suppress(OSError):
                    os.fsync(registry_fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(registry_fd)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(registry_path)
                raise

            return GridView(
                state_dir=self._state_dir,
                base_path=self._base_path,
                rows=self.rows,
                columns=self.columns,
                value_format=self._value_format,
                itemsize=self._itemsize,
                revision=revision,
                snapshot_path=snapshot_path,
                snapshot_revision=snapshot_revision,
                snapshot_version=snapshot_version,
                registry_path=registry_path,
                registry_fd=registry_fd,
            )

    @staticmethod
    def _snapshot_file_version(path):
        try:
            with open(path, "rb") as stream:
                magic = exact(stream, 4)
        except OSError as exc:
            raise ArrayError("invalid correction snapshot") from exc
        if magic == _SNAPSHOT_V2_MAGIC:
            return 2
        if magic == _SNAPSHOT_MAGIC:
            return 1
        raise ArrayError("invalid correction snapshot")

    def _export_protected_paths(self, protected):
        """Protect the correction artifacts every registered export needs."""
        for export_id in self._export_ids():
            record = self._export_record_or_empty(export_id)
            if record is None or record.get("state") != "pinned":
                continue
            for path, _snapshot in self._export_sources(record):
                protected.add(_canonical(path))

    def _export_record_or_empty(self, export_id):
        try:
            return self._export_record(export_id)
        except ArrayError:
            return None

    def _registry_protected_paths(self, registry, protected):
        revision = registry.get("revision")
        if type(revision) is not int or revision < 0:
            return
        snapshot_revision = registry.get("snapshot_revision", 0)
        if type(snapshot_revision) is not int or snapshot_revision < 0:
            snapshot_revision = 0

        snapshot_relative = registry.get("snapshot_path")
        if isinstance(snapshot_relative, str) and snapshot_relative:
            path = _state_path(self._state_dir, snapshot_relative)
            if path is not None:
                protected.add(_canonical(path))

        for batch_revision in range(snapshot_revision + 1, revision + 1):
            path = os.path.join(
                self._batch_directory, f"{batch_revision:08d}.bin"
            )
            protected.add(_canonical(path))

    @staticmethod
    def _remove_obsolete_files(directory, suffix, protected):
        try:
            names = os.listdir(directory)
        except FileNotFoundError:
            return
        for name in names:
            if not name.endswith(suffix):
                continue
            path = os.path.join(directory, name)
            try:
                if not os.path.isfile(path):
                    continue
                if _canonical(path) in protected:
                    continue
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                # A concurrent external user is outside the supported contract;
                # leaving an occasional file is safer than failing reclaim.
                pass

    def _remove_temporary_files(self):
        export_root = os.path.abspath(self._export_directory)
        switch_root = os.path.abspath(self._switch_directory)
        for root, directory_names, file_names in os.walk(self._state_dir):
            # Export scratch files belong to a delivery which may be paused at
            # a checkpoint and resumed after this maintenance pass; reference
            # switch runs belong to a paused switch.  Reclaim never removes
            # either.
            absolute_root = os.path.abspath(root)
            if absolute_root == export_root or absolute_root.startswith(
                export_root + os.sep
            ) or absolute_root == switch_root or absolute_root.startswith(
                switch_root + os.sep
            ):
                continue
            for name in file_names:
                if name.endswith(".tmp") or (
                    name.startswith(".") and name != OPERATION_LOCK_FILENAME
                ):
                    path = os.path.join(root, name)
                    with contextlib.suppress(FileNotFoundError, OSError):
                        os.unlink(path)

    def reclaim(self):
        """Compact state and remove artifacts unused by current/active views."""
        with _operation_lock(self._state_dir):
            current = self._read_current()
            current_revision = self._revision(current)

            if current_revision > 0:
                snapshot = _valid_snapshot_descriptor(
                    current.get("snapshot"), current_revision, self._state_dir
                )
                if snapshot is None or snapshot["revision"] != current_revision:
                    snapshot_path = None
                    snapshot_revision = 0
                    if snapshot is not None:
                        snapshot_path = os.path.join(
                            self._state_dir, snapshot["path"]
                        )
                        snapshot_revision = snapshot["revision"]

                    snapshot_relative = (
                        f"{SNAPSHOT_DIRECTORY}/snap-{current_revision:08d}.bin"
                    )
                    new_snapshot_path = os.path.join(
                        self._state_dir, snapshot_relative
                    )
                    self._build_current_snapshot(
                        current_revision,
                        snapshot_path,
                        snapshot_revision,
                        new_snapshot_path,
                    )
                    snapshot = {
                        "path": snapshot_relative,
                        "revision": current_revision,
                    }
                    current = {
                        "schema": GRID_STORE_SCHEMA,
                        "revision": current_revision,
                        "snapshot": snapshot,
                        "latest_batch": current.get("latest_batch")
                        or f"{BATCH_DIRECTORY}/{current_revision:08d}.bin",
                        "reference": current.get("reference"),
                    }
                    _write_json_atomic(self._current_path, current)

            protected = {_canonical(self._current_path)}
            self._export_protected_paths(protected)
            current_snapshot = _valid_snapshot_descriptor(
                current.get("snapshot"), current_revision, self._state_dir
            )
            if current_snapshot is not None:
                protected.add(
                    _canonical(
                        os.path.join(self._state_dir, current_snapshot["path"])
                    )
                )

            try:
                registry_names = os.listdir(self._view_directory)
            except FileNotFoundError:
                registry_names = []

            for name in registry_names:
                if not name.endswith(".view"):
                    continue
                registry_path = os.path.join(self._view_directory, name)
                registry = _read_json_file(registry_path, None)
                if not isinstance(registry, dict) or not _pid_is_alive(
                    registry.get("pid"), registry.get("pid_start")
                ):
                    with contextlib.suppress(FileNotFoundError, OSError):
                        os.unlink(registry_path)
                    continue
                self._registry_protected_paths(registry, protected)

            self._remove_obsolete_files(
                self._batch_directory, ".bin", protected
            )
            self._remove_obsolete_files(
                self._snapshot_directory, ".bin", protected
            )
            self._remove_temporary_files()

            _fsync_directory(self._state_dir)
            _fsync_directory(self._batch_directory)
            _fsync_directory(self._snapshot_directory)
            _fsync_directory(self._view_directory)

        return None

    def export_npy(self, export_id, target, *, checkpoint=None):
        """Publish one pinned, complete, committed revision as an NPY file.

        The first call for ``export_id`` pins the current committed revision
        and its destination identity.  The call returns the pinned revision
        after the finished NPY has atomically replaced ``target``.

        Work is recorded under the export's own directory, so a later call
        with the same ``export_id`` and the same ``target`` continues an
        interrupted delivery.  An interrupted delivery never leaves a partial
        destination: the finished NPY is published in one ``os.replace``
        only after every row has been written, and only if the destination
        still matches the identity captured when the revision was pinned.

        When ``checkpoint`` is provided it is invoked once per actual delivery
        attempt, after exactly ``min(256, rows)`` finished rows are durable and
        before anything is made public.  It receives ``(revision, rows)``.  A
        callback exception propagates unchanged, the delivery remains
        resumable, and the destination is not touched.  A delivery which
        discovers the destination changed, or which only replays an
        already-successful export, does not invoke the callback.
        """
        if not _valid_export_id(export_id):
            raise ArrayError(
                "export_id must be 1-64 ASCII letters, digits, '_' or '-'"
            )
        try:
            target_path = os.fspath(target)
        except TypeError as exc:
            raise ArrayError("target must be a filesystem path") from exc
        if type(target_path) is not str or not target_path:
            raise ArrayError("target must be an absolute path")
        if not os.path.isabs(target_path):
            raise ArrayError("target must be an absolute path")
        target_path = os.path.abspath(target_path)
        try:
            os.lstat(target_path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ArrayError("target path cannot be inspected") from exc
        else:
            try:
                if not stat.S_ISREG(os.stat(target_path).st_mode):
                    raise ArrayError("target must be a regular file or absent")
            except FileNotFoundError:
                pass
        if checkpoint is not None and not callable(checkpoint):
            raise ArrayError("checkpoint must be callable")

        lock_descriptor = _try_export_lock(self._state_dir)
        if lock_descriptor is None:
            raise ArrayError("another export is still in progress")
        try:
            record = self._export_record(export_id)
            if record is not None:
                if record.get("target") != target_path:
                    raise ArrayError(
                        "this export_id is already registered for another target"
                    )
                if record.get("state") == "done":
                    return record.get("revision")
            return self._deliver_export(
                export_id, target_path, record, checkpoint
            )
        finally:
            _release_export_lock(lock_descriptor, self._state_dir)

    # ------------------------------------------------------------------
    # Export journal
    # ------------------------------------------------------------------

    def _export_dir(self, export_id):
        return os.path.join(self._export_directory, export_id)

    def _export_journal_path(self, export_id):
        return os.path.join(self._export_dir(export_id), "journal.json")

    def _export_record(self, export_id):
        record = _read_export_json(self._export_journal_path(export_id))
        if record is None:
            return None
        if (
            not isinstance(record, dict)
            or record.get("id") != export_id
            or record.get("state")
            not in ("pinned", "publishing", "done", "blocked")
            or type(record.get("revision")) is not int
            or type(record.get("target")) is not str
            or not isinstance(record.get("destination"), dict)
            or type(record.get("bytes")) is not int
        ):
            raise ArrayError("invalid export journal")
        return record

    def _export_ids(self):
        try:
            names = os.listdir(self._export_directory)
        except FileNotFoundError:
            return []
        identifiers = []
        for name in names:
            path = os.path.join(self._export_directory, name)
            if not os.path.isdir(path):
                continue
            if not _valid_export_id(name):
                continue
            identifiers.append(name)
        return sorted(identifiers)

    def _write_export_journal(self, export_id, record):
        _write_export_json(self._export_journal_path(export_id), record)

    # ------------------------------------------------------------------
    # Pinning and consolidation
    # ------------------------------------------------------------------

    def _pin_export(self, export_id, target_path):
        """Fix the current revision and destination identity for an export."""
        with _operation_lock(self._state_dir):
            identifiers = self._export_ids()
            if export_id not in identifiers and len(identifiers) >= MAX_EXPORTS:
                raise ArrayError("at most 8 exports may be registered")

            current = self._read_current()
            revision = self._revision(current)
            snapshot = _valid_snapshot_descriptor(
                current.get("snapshot"), revision, self._state_dir
            )
            destination = _capture_identity(target_path)

            directory = self._export_dir(export_id)
            os.makedirs(directory, exist_ok=True)

            value_bits = self._itemsize * 8
            if self._signed_integer:
                minimum = -(1 << (value_bits - 1))
                maximum = (1 << (value_bits - 1)) - 1
            else:
                minimum = 0
                maximum = (1 << value_bits) - 1

            record = {
                "id": export_id,
                "state": "pinned",
                "revision": revision,
                "target": target_path,
                "destination": destination,
                "bytes": self.rows * self.columns * self._itemsize,
                "rows": self.rows,
                "columns": self.columns,
                "itemsize": self._itemsize,
                "signed": bool(self._signed_integer),
                "format": self._value_format,
                "payload_offset": self._payload_offset,
                "fortran_order": self._fortran,
                "reference_path": self._base_path,
                "reference_format": self._active_reference["format"],
                "reference_payload_offset": self._active_reference["payload_offset"],
                "reference_fortran_order": self._active_reference["fortran_order"],
                "minimum": minimum,
                "maximum": maximum,
                "snapshot_path": snapshot["path"] if snapshot else None,
                "snapshot_revision": snapshot["revision"] if snapshot else 0,
            }
            self._write_export_journal(export_id, record)
            return record

    def _export_sources(self, record):
        """List ``(path, is_snapshot)`` correction artifacts of the revision."""
        paths = []
        snapshot_relative = record.get("snapshot_path")
        if isinstance(snapshot_relative, str) and snapshot_relative:
            path = _state_path(self._state_dir, snapshot_relative)
            if path is None:
                raise ArrayError("invalid export journal")
            paths.append((path, True))
        snapshot_revision = record.get("snapshot_revision", 0)
        if type(snapshot_revision) is not int or snapshot_revision < 0:
            raise ArrayError("invalid export journal")
        for batch_revision in range(snapshot_revision + 1, record["revision"] + 1):
            path = os.path.join(
                self._batch_directory, f"{batch_revision:08d}.bin"
            )
            paths.append((path, False))
        return paths

    def _consolidate_corrections(self, export_id, record):
        """Merge every correction of the pinned revision into sorted runs."""
        directory = self._export_dir(export_id)
        final_path = os.path.join(directory, "corrections.ndr")
        if os.path.isfile(final_path):
            return final_path

        itemsize = record["itemsize"]
        signed = bool(record["signed"])
        value_format = record["format"]
        started_struct = struct.Struct(
            "<IQ" + _export_value_character(itemsize, signed)
        )

        temporary_paths = []
        generation = 0
        for index, (source_path, snapshot) in enumerate(
            self._export_sources(record)
        ):
            batch = []
            for coordinate, value in _iter_source_records(
                source_path, snapshot, itemsize, value_format
            ):
                batch.append((coordinate, index, value))
                if len(batch) >= _SORT_INPUT_RECORDS:
                    path = os.path.join(
                        directory, f"run-{generation:04d}.tmp"
                    )
                    batch.sort()
                    _write_run(path, batch, started_struct)
                    temporary_paths.append(path)
                    generation += 1
                    batch = []
            if batch:
                path = os.path.join(directory, f"run-{generation:04d}.tmp")
                batch.sort()
                _write_run(path, batch, started_struct)
                temporary_paths.append(path)
                generation += 1

        while len(temporary_paths) > 1:
            merged = []
            for start in range(0, len(temporary_paths), _MERGE_FAN_IN):
                group = temporary_paths[start:start + _MERGE_FAN_IN]
                if len(group) == 1:
                    merged.append(group[0])
                    continue
                path = os.path.join(directory, f"run-{generation:04d}.tmp")
                _merge_runs(group, path, started_struct)
                for member in group:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(member)
                merged.append(path)
                generation += 1
            temporary_paths = merged

        if not temporary_paths:
            _write_run(final_path + ".tmp", (), started_struct)
            os.replace(final_path + ".tmp", final_path)
        elif temporary_paths[0] == final_path:
            return final_path
        else:
            os.replace(temporary_paths[0], final_path)
        return final_path

    # ------------------------------------------------------------------
    # Delivery
    # ------------------------------------------------------------------

    def _block_export(self, export_id, record):
        blocked = dict(record)
        blocked["state"] = "blocked"
        self._write_export_journal(export_id, blocked)
        raise ExportError(
            "destination_changed",
            "the export destination no longer matches the pinned file",
        )

    def _destination_unchanged(self, record):
        return _capture_identity(record["target"]) == record["destination"]

    def _resolve_publishing(self, export_id, record, checkpoint):
        """Resolve a crash between publishing the output and its receipt."""
        output_path = os.path.join(self._export_dir(export_id), "output.part")
        if not os.path.exists(output_path):
            # ``os.replace`` renames the finished file away, so its absence
            # is durable proof that publication already happened.  The new
            # receipt is written without rewinding or touching the target,
            # even if the receiver has since replaced it.
            completed = dict(record)
            completed["state"] = "done"
            completed.pop("digest", None)
            self._write_export_journal(export_id, completed)
            return completed["revision"]
        if self._destination_unchanged(record):
            # The output was never published: finish and publish it.  The
            # journal only reaches ``publishing`` after the checkpoint has
            # already run, so the retry must not invoke it again.
            resumed = dict(record)
            resumed["state"] = "pinned"
            resumed.pop("digest", None)
            self._write_export_journal(export_id, resumed)
            return self._deliver_pinned(export_id, resumed, None)
        self._block_export(export_id, record)

    def _deliver_export(self, export_id, target_path, record, checkpoint):
        if record is None:
            record = self._pin_export(export_id, target_path)
        elif record["target"] != target_path:
            raise ArrayError(
                "this export_id is already registered for another target"
            )

        state = record["state"]
        if state == "blocked":
            raise ExportError(
                "destination_changed",
                "the export destination no longer matches the pinned file",
            )
        if state == "publishing":
            return self._resolve_publishing(export_id, record, checkpoint)
        if state == "done":
            return record["revision"]
        if not self._destination_unchanged(record):
            self._block_export(export_id, record)
        return self._deliver_pinned(export_id, record, checkpoint)

    def _deliver_pinned(self, export_id, record, checkpoint):
        directory = self._export_dir(export_id)
        corrections_path = self._consolidate_corrections(export_id, record)
        output_path = os.path.join(directory, "output.part")

        rows = record["rows"]
        columns = record["columns"]
        itemsize = record["itemsize"]
        signed = bool(record["signed"])
        revision = record["revision"]
        total_rows = rows
        first_rows = min(EXPORT_CHECKPOINT_ROWS, total_rows)
        header = _npy_header(
            _export_little_format(itemsize, signed), rows, columns
        )
        header_size = len(header)

        written_rows = record.get("written_rows", 0)
        if type(written_rows) is not int or not 0 <= written_rows <= total_rows:
            written_rows = 0
        if written_rows:
            # The progress receipt is only meaningful if the part file still
            # holds the durable prefix it describes.
            try:
                if os.path.getsize(output_path) < (
                    header_size + written_rows * columns * itemsize
                ):
                    written_rows = 0
            except OSError:
                written_rows = 0

        output = open(output_path, "r+b" if os.path.exists(output_path) else "w+b")
        try:
            output.seek(0)
            output.write(header)
            output.truncate(header_size + total_rows * columns * itemsize)
            output.seek(header_size + written_rows * columns * itemsize)

            # ``mmap`` lets each chunk slice just its own bytes; the file's
            # read-only mode keeps the archived reference untouched.  An
            # in-flight export always reads the reference pinned with it.
            reference_path = record.get("reference_path") or self._base_path
            source = open(reference_path, "rb")
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)

            stream = _CorrectionStream(corrections_path, itemsize, signed)
            try:
                # Discard notes already reflected in the durable prefix.
                start_coordinate = written_rows * columns
                while True:
                    pending = stream.peek()
                    if pending is None or pending[0] >= start_coordinate:
                        break
                    stream.pop()

                checkpoint_done = False
                while written_rows < total_rows:
                    stop = min(written_rows + EXPORT_CHUNK_ROWS, total_rows)
                    chunk_rows = stop - written_rows
                    payload = self._export_chunk(
                        record,
                        mapping,
                        written_rows,
                        chunk_rows,
                        stream,
                    )
                    output.write(payload)
                    written_rows = stop
                    if not checkpoint_done and written_rows >= first_rows:
                        output.flush()
                        os.fsync(output.fileno())
                        self._record_progress(export_id, record, written_rows)
                        checkpoint_done = True
                        if checkpoint is not None:
                            checkpoint(revision, first_rows)

                if not checkpoint_done:
                    # Every row was already durable from an earlier attempt.
                    # The checkpoint still fires once for this delivery.
                    output.flush()
                    os.fsync(output.fileno())
                    self._record_progress(export_id, record, total_rows)
                    checkpoint_done = True
                    if checkpoint is not None:
                        checkpoint(revision, first_rows)

                output.flush()
                os.fsync(output.fileno())
            finally:
                stream.close()
                mapping.close()
                source.close()

            self._record_progress(export_id, record, total_rows)

            if not self._destination_unchanged(record):
                self._block_export(export_id, record)

            publishing = dict(record)
            publishing["state"] = "publishing"
            publishing["written_rows"] = total_rows
            self._write_export_journal(export_id, publishing)

            output.close()
            os.replace(output_path, record["target"])
            _fsync_directory(os.path.dirname(record["target"]))
        except BaseException:
            if not output.closed:
                with contextlib.suppress(OSError):
                    output.close()
            raise

        completed = dict(record)
        completed["state"] = "done"
        completed["written_rows"] = total_rows
        completed.pop("digest", None)
        self._write_export_journal(export_id, completed)
        return revision

    def _record_progress(self, export_id, record, written_rows):
        progress = dict(record)
        progress["written_rows"] = written_rows
        self._write_export_journal(export_id, progress)

    def _export_chunk(self, record, mapping, row_start, row_count, stream):
        """Translate one C-order chunk and patch its corrections."""
        columns = record["columns"]
        itemsize = record["itemsize"]
        rows = record["rows"]
        signed = bool(record["signed"])
        # The reference may differ in byte order and layout from the original
        # baseline; correction values are consolidated as native ints.
        reference_format = record.get("reference_format", record["format"])
        big_endian = reference_format.startswith(">")
        payload_offset = record.get(
            "reference_payload_offset", record["payload_offset"]
        )
        fortran_order = record.get(
            "reference_fortran_order",
            record.get("fortran_order", self._fortran),
        )

        typecode = _EXPORT_TYPECODES[itemsize]
        if not signed:
            typecode = typecode.upper()

        values = array.array(typecode)
        row_bytes = columns * itemsize

        if not fortran_order:
            start = payload_offset + row_start * row_bytes
            values.frombytes(mapping[start:start + row_count * row_bytes])
            if big_endian:
                values.byteswap()
        else:
            values = array.array(typecode, [0]) * (row_count * columns)
            column_stride = rows * itemsize
            for column in range(columns):
                start = (
                    payload_offset
                    + column * column_stride
                    + row_start * itemsize
                )
                block = array.array(typecode)
                block.frombytes(mapping[start:start + row_count * itemsize])
                if big_endian:
                    block.byteswap()
                values[column::columns] = block

        first_coordinate = row_start * columns
        end_coordinate = (row_start + row_count) * columns
        while True:
            pending = stream.peek()
            if pending is None or pending[0] >= end_coordinate:
                break
            coordinate, value = stream.pop()
            if coordinate < first_coordinate:
                continue
            values[coordinate - first_coordinate] = value

        if sys.byteorder != "little":
            values.byteswap()
        return values.tobytes()

    # ------------------------------------------------------------------
    # Reference review and switching
    # ------------------------------------------------------------------

    def _current_artifacts(self, current):
        """Return ``(revision, snapshot_path, snapshot_revision)`` inputs."""
        revision = self._revision(current)
        snapshot = _valid_snapshot_descriptor(
            current.get("snapshot"), revision, self._state_dir
        )
        if snapshot is None:
            return revision, None, 0
        return (
            revision,
            os.path.join(self._state_dir, snapshot["path"]),
            snapshot["revision"],
        )

    @staticmethod
    def _switch_token(prefix):
        """A scratch-file prefix unique across processes and retries."""
        return f"{prefix}-{os.getpid()}-{os.urandom(6).hex()}"

    def _spill_live_runs(self, current, tag):
        """Spill the current state's notes into bounded sorted run files."""
        run_paths = []
        generation = 0
        for source in self._live_sources(current):
            batch = []
            for note in source:
                batch.append(note)
                if len(batch) >= _SORT_RUN_RECORDS:
                    run_path = os.path.join(
                        self._switch_directory,
                        f"run-{tag}-{generation:06d}.tmp",
                    )
                    _spill_compact_run(
                        batch, run_path, self._itemsize, self._value_format
                    )
                    run_paths.append(run_path)
                    generation += 1
                    batch = []
            if batch:
                run_path = os.path.join(
                    self._switch_directory,
                    f"run-{tag}-{generation:06d}.tmp",
                )
                _spill_compact_run(
                    batch, run_path, self._itemsize, self._value_format
                )
                run_paths.append(run_path)
                generation += 1
        return run_paths

    def _live_sources(self, current):
        """Yield the ordered streaming note sources of the current state."""
        _revision, snapshot_path, snapshot_revision = self._current_artifacts(
            current
        )
        if snapshot_path is not None:
            yield _iter_snapshot_origin(
                snapshot_path, self._itemsize, self._value_format
            )
        revision = self._revision(current)
        for batch_revision in range(snapshot_revision + 1, revision + 1):
            batch_path = os.path.join(
                self._batch_directory, f"{batch_revision:08d}.bin"
            )
            yield _iter_batch_origin(
                batch_path,
                self._itemsize,
                self._value_format,
                batch_revision,
            )

    def _build_current_snapshot(
        self,
        revision,
        snapshot_path,
        snapshot_revision,
        destination,
        release=None,
    ):
        """External-merge the live state into a coordinate-sorted GSS2 file."""
        current = self._read_current()
        token = self._switch_token("merge")
        run_paths = self._spill_live_runs(current, token)

        temporary = destination + ".tmp"
        try:
            if not run_paths:
                with open(temporary, "wb") as stream:
                    stream.write(
                        _SNAPSHOT_HEADER.pack(
                            _SNAPSHOT_V2_MAGIC, 1, self._itemsize, 0, 0
                        )
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
            else:
                _merge_compact_runs(
                    run_paths,
                    temporary,
                    self._itemsize,
                    self._value_format,
                    release=release,
                    scratch_directory=self._switch_directory,
                    tag=token,
                )
            os.replace(temporary, destination)
        finally:
            for run_path in run_paths:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(run_path)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
        # The merge leaves the header revision at zero; name the state the
        # snapshot actually covers.  A switch re-stamps it at publication.
        self._stamp_snapshot_revision(destination, revision)
        _fsync_directory(os.path.dirname(destination))

    @staticmethod
    def _stamp_snapshot_revision(path, revision):
        with open(path, "r+b") as stream:
            stream.seek(_SNAPSHOT_REVISION_OFFSET)
            stream.write(struct.pack("<Q", revision))
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _read_cell(stream, descriptor, row, column):
        """Read one integer cell from a reference without building an Array."""
        offset = descriptor["payload_offset"]
        size = descriptor["itemsize"]
        if descriptor["fortran_order"]:
            position = offset + (column * descriptor["shape"][0] + row) * size
        else:
            position = offset + (row * descriptor["shape"][1] + column) * size
        stream.seek(position)
        (value,) = struct.unpack(descriptor["format"], exact(stream, size))
        return value

    def _open_candidate(self, path):
        try:
            path = os.fspath(path)
        except TypeError as exc:
            raise ArrayError("reference path must be a filesystem path") from exc
        if type(path) is not str or not path:
            raise ArrayError("reference path must be a non-empty string")
        if not os.path.isabs(path):
            raise ArrayError("reference path must be absolute")
        try:
            with open(path, "rb") as stream:
                array = Array(stream)
                descriptor = self._reference_descriptor(path, array)
        except FileNotFoundError as exc:
            raise ArrayError("reference NPY does not exist") from exc
        except ArrayError:
            raise
        except OSError as exc:
            raise ArrayError("reference NPY cannot be opened") from exc
        if (
            descriptor["shape"] != [self.rows, self.columns]
            or descriptor["itemsize"] != self._itemsize
            or descriptor["dtype"][1] != self._dtype[1]
        ):
            raise ArrayError(
                "candidate reference must match the grid shape, integer "
                "width and signedness"
            )
        if descriptor["path"] == self._active_reference["path"]:
            raise ArrayError(
                "candidate reference must be a different stable NPY path "
                "from the active reference"
            )
        return descriptor

    def review_reference(self, path):
        """Review a candidate reference and return a cross-process credential.

        The credential's ``conflicts`` mapping contains exactly the points
        with an explicit correction where both the old reference value and
        the correction differ from the candidate value.
        """
        candidate = self._open_candidate(path)
        with _operation_lock(self._state_dir):
            current = self._read_current()
            revision = self._revision(current)
            active_descriptor = current.get("reference")
            if not isinstance(active_descriptor, dict):
                active_descriptor = self._reference_descriptor(
                    self._original_base_path
                )
            active_identity = self._reference_identity(active_descriptor)
            if (
                self._reference_identity(self._active_reference)
                != active_identity
            ):
                raise ArrayError("active reference identity is inconsistent")

            conflicts, origins = self._stream_conflicts(
                current,
                active_descriptor,
                candidate,
                self._switch_token("review"),
            )

            return {
                "version": 1,
                "revision": revision,
                "candidate_path": candidate["path"],
                "candidate_identity": self._reference_identity(candidate),
                "active_path": active_descriptor["path"],
                "active_identity": active_identity,
                "conflicts": conflicts,
                "origins": origins,
            }

    def _stream_conflicts(self, current, active_descriptor, candidate, tag):
        """Compute conflict triples with bounded heap use.

        The live corrections are spilled to sorted runs and merged one record
        at a time, so only the merge heads and the (at most 4096) conflicts
        stay resident.
        """
        run_paths = self._spill_live_runs(current, tag)
        conflicts = {}
        origins = {}
        active_stream = open(active_descriptor["path"], "rb")
        candidate_stream = open(candidate["path"], "rb")
        try:
            for coordinate, origin, corrected in _iter_merged_notes(
                run_paths,
                self._itemsize,
                self._value_format,
                self._switch_directory,
                tag,
            ):
                row, column = divmod(coordinate, self.columns)
                old_value = self._read_cell(
                    active_stream, active_descriptor, row, column
                )
                candidate_value = self._read_cell(
                    candidate_stream, candidate, row, column
                )
                if old_value != candidate_value and corrected != candidate_value:
                    if len(conflicts) >= MAX_REVIEW_CONFLICTS:
                        raise ArrayError(
                            "reference review found more than 4096 conflicts"
                        )
                    conflicts[(row, column)] = (
                        old_value,
                        candidate_value,
                        corrected,
                    )
                    origins[(row, column)] = origin
        finally:
            active_stream.close()
            candidate_stream.close()
            for run_path in run_paths:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(run_path)
        return conflicts, origins

    def _recompute_conflicts(self, current, candidate):
        """Rebuild the conflict triple and origin maps for the live state."""
        active_descriptor = current.get("reference")
        if not isinstance(active_descriptor, dict):
            active_descriptor = self._reference_descriptor(
                self._original_base_path
            )
        return self._stream_conflicts(
            current,
            active_descriptor,
            candidate,
            self._switch_token("recheck"),
        )

    @staticmethod
    def _stale():
        return ReferenceError(
            "stale",
            "reference review credential no longer matches the live state",
        )

    def _validate_credential(self, review):
        if not isinstance(review, dict) or review.get("version") != 1:
            raise ArrayError("invalid reference review credential")
        conflicts = review.get("conflicts")
        origins = review.get("origins")
        if not isinstance(conflicts, dict) or not isinstance(origins, dict):
            raise ArrayError("invalid reference review credential")
        for key, triple in conflicts.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or type(key[0]) is not int
                or type(key[1]) is not int
            ):
                raise ArrayError("invalid reference review credential")
            if (
                not isinstance(triple, tuple)
                or len(triple) != 3
                or any(type(part) is not int for part in triple)
            ):
                raise ArrayError("invalid reference review credential")
            if type(origins.get(key)) is not int:
                raise ArrayError("invalid reference review credential")
        if type(review.get("candidate_path")) is not str:
            raise ArrayError("invalid reference review credential")
        return review

    def _validate_choices(self, choices, conflicts):
        if not isinstance(choices, dict):
            raise ArrayError("choices must be a mapping of conflict points")
        if set(choices) != set(conflicts):
            raise ArrayError(
                "choices must cover exactly the credential's conflict points"
            )
        for key, decision in choices.items():
            if decision not in ("keep", "release"):
                raise ArrayError("each choice must be 'keep' or 'release'")

    def _check_credential_freshness(self, review, current):
        active_descriptor = current.get("reference")
        if not isinstance(active_descriptor, dict):
            active_descriptor = self._reference_descriptor(
                self._original_base_path
            )
        if review.get("active_path") != active_descriptor["path"]:
            raise self._stale()
        if (
            review.get("active_identity")
            != self._reference_identity(active_descriptor)
        ):
            raise self._stale()
        candidate_path = review["candidate_path"]
        try:
            with open(candidate_path, "rb") as stream:
                candidate_array = Array(stream)
                candidate = self._reference_descriptor(
                    candidate_path, candidate_array
                )
        except (OSError, ArrayError):
            raise self._stale() from None
        if (
            candidate["path"] != review.get("candidate_path")
            or self._reference_identity(candidate)
            != review.get("candidate_identity")
        ):
            raise self._stale()
        if (
            candidate["shape"] != [self.rows, self.columns]
            or candidate["itemsize"] != self._itemsize
            or candidate["dtype"][1] != self._dtype[1]
        ):
            raise self._stale()
        return candidate

    def _append_reference_history(self, revision, descriptor):
        history = list(self._reference_history)
        history.append(
            {"since_revision": revision, "reference": descriptor}
        )
        _write_json_atomic(self._references_path, history)
        self._reference_history = history

    def switch_reference(self, path, review, choices, *, checkpoint=None):
        """Adopt a new reference while keeping still-valid corrections.

        Returns the new revision number.  ``release`` choices remove the
        explicit correction at a conflict point so it follows the reference
        from now on; ``keep`` preserves every other correction unchanged.
        A stale credential raises :class:`ReferenceError` and consumes no
        revision.
        """
        if checkpoint is not None and not callable(checkpoint):
            raise ArrayError("checkpoint must be callable")
        review = self._validate_credential(review)
        self._validate_choices(choices, review["conflicts"])
        # The candidate path argument must agree with the credential.
        try:
            switch_path = os.path.abspath(os.fspath(path))
        except TypeError as exc:
            raise ArrayError("reference path must be a filesystem path") from exc
        if switch_path != review["candidate_path"]:
            raise ArrayError(
                "switch path must match the credential's candidate path"
            )

        candidate = self._check_credential_freshness(
            review, self._read_current()
        )

        release = {
            row * self.columns + column
            for (row, column), decision in choices.items()
            if decision == "release"
        }

        # Phase 1: validate and prepare while holding the operation lock.
        stage_token = self._switch_token("stage")
        stage_relative = f"{SWITCH_DIRECTORY}/pending-{stage_token}.bin"
        stage_path = os.path.join(self._state_dir, stage_relative)
        with _operation_lock(self._state_dir):
            current = self._read_current()
            candidate = self._check_credential_freshness(review, current)
            conflicts, origins = self._recompute_conflicts(current, candidate)
            if conflicts != review["conflicts"] or origins != review["origins"]:
                raise self._stale()

            revision = self._revision(current)
            _base, snapshot_path, snapshot_revision = self._current_artifacts(current)
            self._build_current_snapshot(
                revision,
                snapshot_path,
                snapshot_revision,
                stage_path,
                release=release,
            )
            prepared = {
                "revision": revision,
                "stage_path": stage_path,
                "candidate": candidate,
            }

        # The checkpoint runs while the new revision is not yet visible:
        # other processes may commit, open views and reclaim in the meantime.
        if checkpoint is not None:
            checkpoint()

        # Phase 2: re-validate against everything that happened meanwhile and
        # publish atomically.  Preparation is rebuilt when commits advanced.
        published = False
        try:
            with _operation_lock(self._state_dir):
                current = self._read_current()
                candidate = self._check_credential_freshness(review, current)
                conflicts, origins = self._recompute_conflicts(current, candidate)
                if conflicts != review["conflicts"] or origins != review["origins"]:
                    raise self._stale()

                live_revision = self._revision(current)
                if live_revision != prepared["revision"]:
                    _base2, live_snapshot_path, live_snapshot_revision = (
                        self._current_artifacts(current)
                    )
                    self._build_current_snapshot(
                        live_revision,
                        live_snapshot_path,
                        live_snapshot_revision,
                        stage_path,
                        release=release,
                    )
                new_revision = live_revision + 1
                snapshot_relative = (
                    f"{SNAPSHOT_DIRECTORY}/snap-{new_revision:08d}.bin"
                )
                final_snapshot_path = os.path.join(
                    self._state_dir, snapshot_relative
                )
                self._stamp_snapshot_revision(stage_path, new_revision)
                os.replace(stage_path, final_snapshot_path)
                _fsync_directory(self._snapshot_directory)

                new_current = {
                    "schema": GRID_STORE_SCHEMA,
                    "revision": new_revision,
                    "snapshot": {
                        "path": snapshot_relative,
                        "revision": new_revision,
                    },
                    "latest_batch": current.get("latest_batch"),
                    "reference": candidate,
                }
                _write_json_atomic(self._current_path, new_current)
                self._append_reference_history(new_revision, candidate)
                self._active_reference = candidate
                self._base_path = candidate["path"]
                self._fortran = candidate["fortran_order"]
                self._payload_offset = candidate["payload_offset"]
                published = True
                return new_revision
        finally:
            if not published:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(stage_path)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(stage_path + ".tmp")

    def close(self):
        """Release resources owned by the store object (there are none long-lived)."""
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def __getattr__(name):
    # Compatibility entry point for callers that import the survey API from
    # the original NPY reader module.  The lazy import also avoids a cycle.
    if name == "SurveyPair":
        import sys
        from pathlib import Path

        project_directory = str(Path(__file__).resolve().parent)
        if project_directory not in sys.path:
            sys.path.insert(0, project_directory)
        from survey_pair import SurveyPair

        return SurveyPair
    if name == "LevelSurvey":
        import sys
        from pathlib import Path

        project_directory = str(Path(__file__).resolve().parent)
        if project_directory not in sys.path:
            sys.path.insert(0, project_directory)
        from level_survey import LevelSurvey

        return LevelSurvey
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
