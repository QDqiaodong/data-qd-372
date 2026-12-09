# NPY rectangular array reader

Inspect a window of an archived engineering grid without loading its full data. `Array(seekable_binary_stream).read(top, left, height, width)` returns row-major tuples of signed or unsigned integer samples. Coordinates are zero-based. It accepts two-dimensional NPY 1.0/2.0 scalar integer data, with row-major or Fortran layout, little or big endian. Window reads seek only to the requested samples. Header parsing and output size are bounded. The input size must match the declared shape. Keep the stream stable and use a separate stream per concurrent reader.

Python 3.11 standard library. The synthetic fixture follows the NPY specification and contains known integer values. Run `python3 -B -m unittest -v` and `python3 -B demo.py`. The demo reads `((-21, 22), (31, 32))` from a big-endian Fortran fixture and rejects a shortened payload.
