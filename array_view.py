"""Read rectangular windows of fixed-width integers from a seekable NPY file."""
import ast
import contextlib
import json
import os
import re
import struct
import tempfile
import threading
import time

MAX_HEADER = 4096
MAX_VALUES = 65536
FORMATS = {1: 'b', 2: 'h', 4: 'i', 8: 'q'}

GRID_STORE_SCHEMA = 1
MAX_COMMIT_CHANGES = 64
BATCH_DIRECTORY = "batches"
SNAPSHOT_DIRECTORY = "snapshots"
VIEW_DIRECTORY = "views"
CURRENT_FILENAME = "current.json"
META_FILENAME = "grid-store.json"
OPERATION_LOCK_FILENAME = "op.lock"

_BATCH_MAGIC = b"GVB1"
_BATCH_HEADER = struct.Struct("<4sBBBI")
_SNAPSHOT_MAGIC = b"GSS1"
_SNAPSHOT_HEADER = struct.Struct("<4sBBQQ")
_COORDINATE_STRUCT = struct.Struct("<I")


class ArrayError(ValueError):
    pass


class ExportError(ValueError):
    """A reviewed window could not be issued.

    ``code`` is one of ``missing``, ``approval`` and ``range``.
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


def _write_json_atomic(path, value):
    directory = os.path.dirname(os.path.abspath(path))
    fd, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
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
    record_size = 4 + itemsize
    if (
        magic != _SNAPSHOT_MAGIC
        or version != 1
        or header_itemsize != itemsize
        or (expected_revision is not None and revision != expected_revision)
        or len(data) != _SNAPSHOT_HEADER.size + count * record_size
    ):
        raise ArrayError("invalid correction snapshot")

    offset = _SNAPSHOT_HEADER.size
    for _ in range(count):
        coordinate = _COORDINATE_STRUCT.unpack_from(data, offset)[0]
        value = struct.unpack_from(value_format, data, offset + 4)[0]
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


class GridView:
    """A fixed-revision read view over the immutable NPY baseline."""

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
        self._registry_path = registry_path
        self._registry_fd = registry_fd
        self._base_file = None
        self._array = None
        self._overrides = None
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

    def read(self, top, left, height, width):
        """Read a window using the same rules as :class:`Array.read`."""
        if self._closed:
            raise ArrayError("GridStore view is closed")
        with self._read_lock:
            array = self._ensure_array()
            baseline = array.read(top, left, height, width)
            if height == 0 or width == 0:
                return baseline

            overrides = self._ensure_overrides()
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
        self._base_path = os.path.abspath(os.fspath(base_path))
        self._state_dir = os.path.abspath(os.fspath(state_dir))
        self._current_path = os.path.join(self._state_dir, CURRENT_FILENAME)
        self._meta_path = os.path.join(self._state_dir, META_FILENAME)
        self._batch_directory = os.path.join(self._state_dir, BATCH_DIRECTORY)
        self._snapshot_directory = os.path.join(self._state_dir, SNAPSHOT_DIRECTORY)
        self._view_directory = os.path.join(self._state_dir, VIEW_DIRECTORY)

        os.makedirs(self._state_dir, exist_ok=True)
        os.makedirs(self._batch_directory, exist_ok=True)
        os.makedirs(self._snapshot_directory, exist_ok=True)
        os.makedirs(self._view_directory, exist_ok=True)

        with open(self._base_path, "rb") as base_stream:
            base_array = Array(base_stream)

        self.rows = base_array.rows
        self.columns = base_array.columns
        self._dtype = base_array.dtype
        self._fortran = base_array.fortran
        self._value_format = base_array.fmt
        self._itemsize = base_array.size
        self._signed_integer = self._dtype[1] == "i"
        value_bits = self._itemsize * 8
        if self._signed_integer:
            self._minimum_value = -(1 << (value_bits - 1))
            self._maximum_value = (1 << (value_bits - 1)) - 1
        else:
            self._minimum_value = 0
            self._maximum_value = (1 << value_bits) - 1

        self._initialize_metadata()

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
            snapshot = _valid_snapshot_descriptor(
                current.get("snapshot"), revision, self._state_dir
            )
            if snapshot is not None:
                snapshot_relative = snapshot["path"]
                snapshot_revision = snapshot["revision"]
                snapshot_path = os.path.join(self._state_dir, snapshot_relative)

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
                registry_path=registry_path,
                registry_fd=registry_fd,
            )

    def _write_snapshot(self, path, revision, overrides):
        directory = os.path.dirname(path)
        record_size = 4 + self._itemsize
        payload = bytearray(len(overrides) * record_size)
        for index, (coordinate, value) in enumerate(overrides.items()):
            offset = index * record_size
            _COORDINATE_STRUCT.pack_into(payload, offset, coordinate)
            struct.pack_into(self._value_format, payload, offset + 4, value)

        fd, temporary = tempfile.mkstemp(
            prefix=f".snap-{revision:08d}.",
            suffix=".tmp",
            dir=directory,
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(
                    _SNAPSHOT_HEADER.pack(
                        _SNAPSHOT_MAGIC,
                        1,
                        self._itemsize,
                        revision,
                        len(overrides),
                    )
                )
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
            raise
        _fsync_directory(directory)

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
        for root, directory_names, file_names in os.walk(self._state_dir):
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

                    overrides = _load_corrections(
                        self._state_dir,
                        self._value_format,
                        self._itemsize,
                        current_revision,
                        snapshot_path,
                        snapshot_revision,
                    )
                    snapshot_relative = (
                        f"{SNAPSHOT_DIRECTORY}/snap-{current_revision:08d}.bin"
                    )
                    snapshot_path = os.path.join(
                        self._state_dir, snapshot_relative
                    )
                    self._write_snapshot(
                        snapshot_path, current_revision, overrides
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
                    }
                    _write_json_atomic(self._current_path, current)

            protected = {_canonical(self._current_path)}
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
