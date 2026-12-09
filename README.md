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

## Online Grid corrections and reclamation

`array_view.GridStore(base_path, state_dir)` keeps an immutable archived NPY baseline and a separate, process-safe correction state directory. The baseline is opened read-only and its bytes are never changed.

```python
store = GridStore("archive/grid.npy", "state/grid")
revision = store.commit([(row, column, value), ...])  # 1..64 distinct points
view = store.open_view()                              # pinned to current revision
view.revision
view.read(top, left, height, width)                  # same window rules as Array
view.close()
store.reclaim()                                      # remove unused history
```

Failed validation or an exception from a one-shot input iterator leaves the current revision and numbering unchanged. Each successful batch is published atomically with a durable revision pointer; earlier views keep their pinned revision while later views see the new revision. `reclaim()` compacts the current correction state and retains artifacts required by still-open view registries. The compact binary format uses fixed-width coordinates and the baseline integer representation, so the 2048×2048 int64 acceptance workload remains well below the 3 MiB live-state limit.

## Delivery export of a pinned revision

`GridStore.export_npy(export_id, target, *, checkpoint=None)` delivers one complete committed revision as an independent NPY file in a receiving directory, and returns the pinned revision number.

```python
revision = store.export_npy(
    "audit-1", "/deliver/grid.npy",
    checkpoint=lambda revision, rows: pause(),
)
```

The first call pins the then-current revision and the destination's file identity. The product is the whole grid of that revision, written as a C-order little-endian NPY with the baseline's integer width, signedness and exact values. Subsequent commits and views move on independently; the baseline and corrections are never changed by the export.

`export_id` is 1–64 ASCII letters, digits, `_` or `-`; up to eight identifiers are registered per state directory and only one export runs at a time. A second identifier while another export is in flight, a reused identifier with another target, an invalid argument or an eighth-and-beyond registration raises `ArrayError`.

If delivery is interrupted, calling again with the same identifier and target resumes the same pinned revision; the corrections are consolidated once into an externally merged, coordinate-sorted stream so no revision's whole override set is held in memory. With `checkpoint` supplied, the callback runs once per actual delivery attempt after the first `min(256, rows)` rows are durable and before publication, with `(revision, rows)`. Commits, new views and `reclaim()` remain fully usable while it is paused. A callback exception propagates unchanged, keeps the delivery resumable and leaves `target` untouched.

The completed NPY replaces `target` in one atomic rename. If the receiver replaced the path (including with a byte-identical file, or by creating a file where there was none) after the identity was pinned, the publish raises `ExportError` with `code == "destination_changed"`, preserves the receiver's file, and reports the same error on every later call for that identifier. Replaying an already-successful identifier only returns its revision — even if the target has since been replaced — and never rewrites the file or invokes the callback. A crash between publication and the durable receipt is recognised by the absence of the staged part file and reported as success on retry.

The acceptance tests in `test_export_npy.py` interrupt a 2048×2048 big-endian Fortran export of 80,000 corrections at the 256-row checkpoint, kill the process, commit corrections before and after the checkpoint, reclaim, and resume. The resumed delivery reproduces the first pinned full grid while later views read the newer corrections, with each entry's incremental Python heap peak under 2 MiB (`tracemalloc`) and the resumed write volume under 30 MiB (`/proc` `wchar`). They also cover the identity-change refusal under a byte-identical replacement, identifier validation, registration and concurrency limits, and a successful identifier's retry over a newly replaced destination.
