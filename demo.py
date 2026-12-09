from pathlib import Path
from tempfile import TemporaryDirectory
from array_view import Array, ArrayError
from sample import image

with TemporaryDirectory() as tmp:
    file = Path(tmp) / 'grid.npy'
    file.write_bytes(image(fortran=True, big=True, version=2))
    with file.open('rb') as stream:
        result = Array(stream).read(1, 1, 2, 2)
        assert result == ((-21, 22), (31, 32))
        print(f'Big-endian Fortran array window: {result}')
    file.write_bytes(file.read_bytes()[:-1])
    with file.open('rb') as stream:
        try:
            Array(stream)
        except ArrayError as exc:
            print(f'Short payload rejected: {exc}')
        else:
            raise AssertionError('accepted a short payload')
