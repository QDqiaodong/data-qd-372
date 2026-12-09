"""Synthetic engineering grid written according to the NPY v1/v2 specification."""
import struct

GRID = ((10, 11, 12), (20, -21, 22), (30, 31, 32), (40, 41, 42))


def image(*, fortran=False, big=False, version=1, description=None):
    order = '>' if big else '<'
    spec = description or repr({'descr': order + 'i2', 'fortran_order': fortran, 'shape': (4, 3)})
    field_size = 2 if version == 1 else 4
    header = spec.encode() + b' ' * (-(8 + field_size + len(spec) + 1) % 64) + b'\n'
    values = zip(*GRID) if fortran else GRID
    payload = b''.join(struct.pack(order + 'h', value) for row in values for value in row)
    return b'\x93NUMPY' + bytes((version, 0)) + len(header).to_bytes(field_size, 'little') + header + payload
