"""Build synthetic TGA1 tiled NPY archives for the acceptance tests."""

import struct
import zlib

_TMEMBERS = {1: "b", 2: "h", 4: "i", 8: "q"}


def npy_bytes(values, *, dtype="<i8", fortran=False, version=1):
    """Encode row-major ``values`` (a tuple of equal-length rows) as one NPY."""
    rows = len(values)
    columns = len(values[0]) if rows else 0
    order = ">" if dtype[0] == ">" else "<"
    size = int(dtype[-1])
    kind = _TMEMBERS[size].upper() if dtype[1] == "u" else _TMEMBERS[size]
    spec = repr({"descr": dtype, "fortran_order": fortran,
                 "shape": (rows, columns)})
    field = 2 if version == 1 else 4
    header = spec.encode() + b" " * (-(8 + field + len(spec) + 1) % 64) + b"\n"
    if fortran:
        lines = zip(*values)
    else:
        lines = values
    payload = b"".join(struct.pack(order + kind, value)
                      for line in lines for value in line)
    return (b"\x93NUMPY" + bytes((version, 0))
            + len(header).to_bytes(field, "little") + header + payload)


def tile_archive(rows, columns, tiles):
    """Assemble a TGA1 archive from ``{(tile_row, tile_column): tile bytes}``.

    Missing tiles are replaced by a correctly shaped all-zero tile so the
    directory always describes the whole grid.
    """
    tile_rows = (rows + 31) // 32
    tile_columns = (columns + 31) // 32
    names = sorted(
        (r, c) for r in range(tile_rows) for c in range(tile_columns))
    payloads = []
    for r, c in names:
        height = min(32, rows - 32 * r)
        width = min(32, columns - 32 * c)
        payloads.append(
            tiles.get((r, c))
            or npy_bytes(tuple((0,) * width for _ in range(height))))
    directory_end = 8 + 12 * len(names)
    offsets = []
    cursor = directory_end
    for payload in payloads:
        offsets.append(cursor)
        cursor += len(payload)
    directory = b"".join(
        struct.pack("<III", offset, len(payload), zlib.crc32(payload))
        for offset, payload in zip(offsets, payloads))
    return (b"TGA1" + struct.pack("<HH", rows, columns) + directory
            + b"".join(payloads))



def open_band_archive(rows, columns, band_rows, gaps, dtype="<i8",
                      band_value=1000):
    """A full size archive with a high band crossed by exactly two gaps."""
    tiles = {}
    for tile_row in range((rows + 31) // 32):
        for tile_column in range((columns + 31) // 32):
            height = min(32, rows - 32 * tile_row)
            width = min(32, columns - 32 * tile_column)
            top = 32 * tile_row
            left = 32 * tile_column
            tile = []
            for row in range(top, top + height):
                line = []
                for column in range(left, left + width):
                    if band_rows[0] <= row < band_rows[1] and not any(
                            lo <= column < hi for lo, hi in gaps):
                        line.append(band_value)
                    else:
                        line.append(0)
                tile.append(tuple(line))
            tiles[(tile_row, tile_column)] = npy_bytes(tuple(tile), dtype=dtype)
    return tile_archive(rows, columns, tiles)
