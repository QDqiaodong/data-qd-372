# NPY rectangular array reader

Inspect a window of an archived engineering grid without loading its full data. `Array(seekable_binary_stream).read(top, left, height, width)` returns row-major tuples of signed or unsigned integer samples. Coordinates are zero-based. It accepts two-dimensional NPY 1.0/2.0 scalar integer data, with row-major or Fortran layout, little or big endian. Window reads seek only to the requested samples. Header parsing and output size are bounded. The input size must match the declared shape. Keep the stream stable and use a separate stream per concurrent reader.

Python 3.11 standard library. The synthetic fixture follows the NPY specification and contains known integer values. Run `python3 -B -m unittest -v` and `python3 -B demo.py`. The demo reads `((-21, 22), (31, 32))` from a big-endian Fortran fixture and rejects a shortened payload.

## Paired missing-tail review

`survey_pair.py` provides `SurveyPair(primary, reference)` and `ExportError`. Each source uses the same NPY header, integer dtype, endianness and C/Fortran rules as `Array`, but a missing payload tail is allowed; a sample cut in the middle is reported as `None`.

```python
pair = SurveyPair(primary_stream, reference_stream)
review = pair.inspect(top, left, height, width)  # row-major ((p, r), ...)
pair.publish(
    (top, left, height, width),
    {(row, column): (primary_value, reference_value, "primary" | "reference")},
    target_path,
)
```

`publish` writes an atomic, independent little-endian C-order NPY using `<i8>` when any selected value is negative and `<u8>` otherwise. `ExportError.code` is `missing`, `approval`, or `range`. The acceptance tests in `test_survey_pair.py` cover mixed C/Fortran truncated grids, identical raw bits decoded as `-1` and `2**64-1`, approval selection, atomic failure preservation, old `Array` readback, and a 1536×1536 publish with seek/read/tracemalloc limits.
