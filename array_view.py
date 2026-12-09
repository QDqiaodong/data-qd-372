"""Read rectangular windows of fixed-width integers from a seekable NPY file."""
import ast
import re
import struct

MAX_HEADER = 4096
MAX_VALUES = 65536
FORMATS = {1: 'b', 2: 'h', 4: 'i', 8: 'q'}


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
