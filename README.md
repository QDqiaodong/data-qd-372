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

## Tiled archives and two-route passage checks

`TileGrid(seekable_binary_stream)` reads a `TGA1` archive: four magic bytes, the grid rows and columns as little-endian `u16` (1–512), then a directory and the tiled NPY payloads. The grid is split into 32×32 blocks, with partial blocks on the right and bottom edges. Directory entries are little-endian `u32` absolute file offsets, byte lengths and CRC-32 (IEEE) values, listed block by block from top to bottom and left to right. Blocks never overlap, payloads start immediately after the directory and each declares 1–12,300 bytes. The directory must be readable on its own and the file may be missing its tail after the directory.

`read(top, left, height, width)` follows `Array` coordinates, empty-window rules and the window value limit; every cell is returned exactly or as `None` when its block is unknown. Each block is an independent NPY with its own endianness, integer type and layout, but its shape must match its region. A block whose bytes are short, whose CRC-32 differs, or whose NPY header is invalid or has the wrong shape makes all of its cells unknown; other blocks still read normally.

`passage(start, end, ceiling)` returns `clear`, `unknown` or `blocked`. `start` and `end` are distinct, non-adjacent cell coordinates inside the grid, and `ceiling` is an exact integer representable by a native NPY integer type. Routes move between four-neighbour cells without repeating any cell; two routes may share only the start and end cells, which must also respect the ceiling. `clear` means two routes exist using only trusted cells at or below the ceiling. `unknown` means that is impossible, but two routes exist if unknown cells are treated as passable. `blocked` means even that fails. Calls are independent, so reads and passage checks can alternate after a block is found corrupt.

A 512×512 eight-byte archive can be opened and have one non-empty window on one block read while the stream returns at most 16 KiB in total, directory included. For the same size archive with one full-width high band crossed by two qualifying gaps, building the grid and returning the first `passage` verdict adds at most 8 MiB to the Python heap peak, measured with `tracemalloc`.

The acceptance tests in `test_tile_grid.py` use two corridors crossing block boundaries with a central shortcut; the shortcut would occupy one end of each corridor, yet the two independent channels are still confirmed. After corrupting one block, healthy windows keep their values, the broken window is unknown and passage becomes `unknown`. Restricting a healthy endpoint to a single neighbour makes it `blocked`. Full-size band archives confirm both gaps release and independently check the local read volume and the whole-grid passage heap peak.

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

## Reference review and online switching

A new reference NPY can be adopted online without discarding the still-valid human corrections. The constructor always takes the original reference path; once a switch has been published, reopening the same state directory follows the reference recorded in `current.json`, so uncorrected cells read the new values while earlier views and in-flight exports stay pinned to their own revision and reference.

```python
review = store.review_reference("/archives/grid-v2.npy")
review["conflicts"]          # {(row, column): (old, candidate, corrected), ...}
revision = store.switch_reference(
    "/archives/grid-v2.npy",
    review,
    {point: "keep" if keep else "release" for point in review["conflicts"]},
    checkpoint=lambda: wait_for_a_reviewer(),
)
```

A candidate must use a different stable NPY path and match the active reference's shape, integer width and signedness; byte order and C/Fortran layout may differ, and the file's bytes are never modified. `review_reference` returns a plain cross-process credential. Its `conflicts` map contains exactly the points with an explicit correction where the old reference value and the correction both differ from the candidate value; a point written explicitly even though it equals the old reference still counts. A review that would surface more than 4096 conflicts raises `ArrayError`.

`choices` must cover exactly the credential's conflict points with `"keep"` or `"release"`. `release` removes that point's explicit correction so it follows the reference from then on (and on the next switch tracks it again); every other correction is preserved. The credential is checked against the state published at switch time: a different candidate path or active reference, a changed conflict set or value triple, or a changed write identity at any conflict point raises `ReferenceError` with `code == "stale"`, consumes no revision and changes nothing. Re-writing a conflict point to another value and back counts as a change; compaction or reopening does not. Writes that do not form a new conflict do not block a switch and are preserved. Invalid files, arguments or choices raise `ArrayError`.

A successful switch consumes exactly one revision and returns its number. With `checkpoint` supplied, the callback runs once, after the new revision is fully prepared but before it is visible; meanwhile other processes may still commit corrections, open views and call `reclaim()`. A callback exception propagates unchanged and leaves the old reference live, as does killing the switch process while paused. After the switch, new views read the new reference, older views and already-started `export_npy` calls keep their pinned revision and its reference, and every reference NPY keeps its original bytes.

Corrections are compacted into a coordinate-sorted `GSS2` snapshot whose little-endian records also carry the origin revision of each latest write, built entirely with bounded-memory sorted runs and a 64-way external merge. On the 2048×2048 grid with 80,000 corrections, the incremental Python heap peak from the start of `review_reference` through the return of `switch_reference` stays under 3 MiB (`tracemalloc`); after a switch and `reclaim()`, a fresh process that constructs a `GridStore` and reads one 8×8 window containing corrected and uncorrected cells adds under 256 KiB to `/proc` `rchar`. The acceptance tests in `test_reference_switch.py` cover stale credentials after change-away-and-back plus reclaim, a killed paused switch, credential reuse after reopening, non-conflicting writes during every pause, pinned views and in-flight exports reading their own reference, released corrections tracking a later reference, both resource budgets, and validation failures.

## `LGD1` relative-height archive and make-up dispatch

`level_survey.py` provides `LevelSurvey(stream)`, also reachable as `array_view.LevelSurvey` through the module's import entry. The input is read strictly sequentially with short-read tolerance; an empty read marks EOF. The file starts with `LGD1` and little-endian `u16` rows and columns (each 1–512), followed by at most 8192 frames (invalid and residual tail frames count). Each frame is a little-endian `u16` payload length, a little-endian `u32` CRC-32 (IEEE), and the payload. A bad header or an over-limit frame count raises `ArrayError`. A complete frame whose length is outside 1–8192, whose CRC mismatches, or whose records are not all well formed is discarded as a whole; later complete frames still apply. A missing tail frame is discarded too. The whole stream is consumed by the constructor, so the caller may close it afterwards.

Each payload is one or more concatenated records: zero-based little-endian `u16` row and column, one kind byte, then a signed 64-bit integer as canonical (shortest) ZigZag unsigned LEB128. Kind `0` is `h[row][col+1] - h[row][col]`, kind `1` is `h[row+1][col] - h[row][col]`, and kind `2` is the point's measured absolute elevation. Other kinds and out-of-grid or out-of-neighbour coordinates invalidate the whole frame; identical repeated observations are idempotent. Observations build the grid's connected partitions with a compact DSU and fixed-width edge tables. A partition is contradictory when its valid observations cannot all hold together with every elevation in signed 64-bit range — including benchmark-less partitions whose cycle constraints clash or whose relative-potential spread exceeds `2**64-1` (no translation can fit). Points without observations are singleton partitions.

`read(top, left, height, width)` follows the `Array` window and value-limit rules and returns row-major tuples of exact Python ints for every cell of a compatible benchmarked partition, and `None` for cells in contradictory or benchmark-less partitions. `plan(targets, limits, offers)` validates at most 64 target coordinates, at most 32 stations (`[A-Za-z0-9]{1,16}` names, capacities 0–64) and at most 256 offers keyed by `(station, row, column)` with prices 0–1,000,000; offer stations must exist in `limits` and all coordinates must be inside the grid, otherwise `ArrayError`. A target in a contradictory partition yields `('inconsistent', ())`. Benchmarked partitions need no work; every target-bearing benchmark-less partition chooses exactly one offer inside its own partition (the quoted point may be any cell), with per-station counts under capacity. The minimum-total-price feasible assignment is found with a small min-cost flow and ties are arbitrary: `('ready', (offer-key, ...))`, `('unassigned', ())` when capacity cannot cover every required partition, or `('ready', ())` when nothing needs dispatch.

`test_level_survey.py` covers framing isolation and short reads, ZigZag/LEB128 extremes and non-canonical/truncated integers, cycle/range contradictions and component isolation, the contended-station greedy trap (global optimum 4 versus the greedy 102), the bad connecting frame versus its valid replacement merging two regions into one task, exhaustive optimization checks on random instances, and a 512×512 archive containing the int64 min and max with both neighbour directions observed: exact window readings and a `tracemalloc` construction-to-first-read peak below 20 MiB (measured about 9.4 MiB with the compact arrays).

