"""Acceptance tests for the ``LGD1`` relative-height archive and dispatch."""

import io
import random
import struct
import sys
import tempfile
import tracemalloc
import unittest
import zlib
from pathlib import Path

_PROJECT_DIRECTORY = str(Path(__file__).resolve().parent)
if _PROJECT_DIRECTORY not in sys.path:
    sys.path.insert(0, _PROJECT_DIRECTORY)

from array_view import ArrayError, LevelSurvey  # noqa: E402

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Archive builders
# ---------------------------------------------------------------------------

def zigzag_encode(value):
    return (value << 1) ^ (value >> 63)


def leb_encode(unsigned):
    out = bytearray()
    while True:
        byte = unsigned & 0x7F
        unsigned >>= 7
        if unsigned:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def record(row, column, kind, value):
    return struct.pack("<HHB", row, column, kind) + leb_encode(
        zigzag_encode(value)
    )


def frame(payload, *, crc=None, crc_bad=False, declared_length=None):
    if crc is None:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_bad:
        crc ^= 0x01234567
    length = len(payload) if declared_length is None else declared_length
    return struct.pack("<HI", length, crc) + payload


def archive(rows, columns, frames):
    return b"LGD1" + struct.pack("<HH", rows, columns) + b"".join(frames)


class ShortReadStream(io.BytesIO):
    """A stream that returns at most ``chunk`` bytes per ``read`` call."""

    def __init__(self, data, chunk=1):
        super().__init__(data)
        self.chunk = chunk

    def read(self, size=-1):
        if size is None or size < 0:
            size = len(self.getvalue()) - self.tell()
        return super().read(min(size, self.chunk))


def small_survey(records_by_frame, rows=4, columns=4, *, slow=False,
                 chunk=1):
    frames = [frame(payload) for payload in records_by_frame]
    data = archive(rows, columns, frames)
    stream = ShortReadStream(data, chunk) if slow else io.BytesIO(data)
    return LevelSurvey(stream)


# ---------------------------------------------------------------------------
# Format and framing
# ---------------------------------------------------------------------------

class HeaderAndFrameTests(unittest.TestCase):
    def test_header_magic_dimensions_and_truncation(self):
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(b"XXXX" + struct.pack("<HH", 4, 4)))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(b"LGD1" + b"\x01\x00"))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(archive(0, 4, [])))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(archive(4, 0, [])))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(archive(513, 4, [])))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(archive(4, 513, [])))

    def test_empty_archive_is_valid_all_singletons(self):
        survey = LevelSurvey(io.BytesIO(archive(3, 3, [])))
        self.assertEqual(survey.rows, 3)
        self.assertEqual(survey.columns, 3)
        self.assertEqual(survey.read(0, 0, 3, 3), tuple(
            (None, None, None) for _ in range(3)
        ))
        self.assertEqual(survey.plan([(1, 1)], {"S": 1}, {}),
                         ("unassigned", ()))

    def test_frame_limit_includes_invalid_and_residual(self):
        good = frame(record(0, 0, 2, 1))
        LevelSurvey(io.BytesIO(archive(2, 2, [good] * 8192)))
        with self.assertRaises(ArrayError):
            LevelSurvey(io.BytesIO(archive(2, 2, [good] * 8193)))

    def test_invalid_length_crc_and_records_void_only_that_frame(self):
        good = frame(record(1, 1, 2, 7))
        zero_length = struct.pack("<HI", 0, zlib.crc32(b"") & 0xFFFFFFFF)
        too_long = frame(b"\x00" * 8193)
        bad_crc = frame(record(0, 0, 2, 1), crc_bad=True)
        bad_kind = frame(struct.pack("<HHB", 0, 0, 9) + leb_encode(0))
        bad_coord = frame(record(2, 0, 2, 1))  # rows=2
        edge_out = frame(record(1, 1, 0, 1))   # right edge on last column
        truncated_int = frame(struct.pack("<HHB", 0, 0, 2) + b"\x80")
        noncanonical = frame(
            struct.pack("<HHB", 0, 0, 2) + b"\x80\x00"
        )
        trailing_garbage = frame(record(0, 0, 2, 1) + b"\x00")

        for bad in (zero_length, too_long, bad_crc, bad_kind, bad_coord,
                    edge_out, truncated_int, noncanonical, trailing_garbage):
            survey = LevelSurvey(io.BytesIO(archive(2, 2, [bad, good])))
            self.assertEqual(
                survey.read(1, 1, 1, 1), ((7,),),
                msg=f"bad frame {bad[:10]!r} must be voided",
            )
            self.assertIsNone(survey.read(0, 0, 1, 1)[0][0])

    def test_residual_tail_frames_are_voided(self):
        good = frame(record(1, 1, 2, 7))
        # Partial frame header.
        data = archive(2, 2, [good]) + b"\x01\x02"
        survey = LevelSurvey(io.BytesIO(data))
        self.assertEqual(survey.read(1, 1, 1, 1), ((7,),))

        # Full header declaring 100 payload bytes but only 50 present.
        residual = struct.pack("<HI", 100, 0) + b"\x00" * 50
        data = archive(2, 2, [residual, good])
        survey = LevelSurvey(io.BytesIO(data))
        self.assertIsNone(survey.read(1, 1, 1, 1)[0][0])

    def test_short_read_stream_is_supported(self):
        payload = b"".join([
            record(0, 0, 2, 10),
            record(0, 0, 0, 2),
            record(0, 1, 0, 100),
        ])
        data = archive(2, 3, [frame(payload)])
        for chunk in (1, 2, 3, 7, 64):
            survey = LevelSurvey(ShortReadStream(data, chunk))
            self.assertEqual(
                survey.read(0, 0, 1, 3), ((10, 12, 112),),
                msg=f"chunk={chunk}",
            )

    def test_stream_is_not_retained_and_may_close_after_construction(self):
        data = archive(2, 2, [frame(record(0, 0, 2, -5))])
        stream = io.BytesIO(data)
        survey = LevelSurvey(stream)
        stream.close()
        self.assertEqual(survey.read(0, 0, 1, 1), ((-5,),))


# ---------------------------------------------------------------------------
# Decoding and elevation solving
# ---------------------------------------------------------------------------

class DecodeAndSolveTests(unittest.TestCase):
    def test_zigzag_extremes_and_leb_round_trip(self):
        for value in (INT64_MIN, INT64_MAX, -1, 0, 1, 2, -2, 127, 128,
                     16383, 16384, 2 ** 40):
            encoded = leb_encode(zigzag_encode(value))
            # The parser accepts these inside a valid anchor record.
            survey = small_survey([record(0, 0, 2, value)], rows=1, columns=1)
            self.assertEqual(survey.read(0, 0, 1, 1), ((value,),))
            # Shortest encoding property for the extremes.
            if value == INT64_MIN:
                self.assertEqual(encoded, b"\xff" * 9 + b"\x01")
            if value == INT64_MAX:
                self.assertEqual(encoded, b"\xfe" + b"\xff" * 8 + b"\x01")

    def test_duplicate_identical_observations_are_valid(self):
        payload = b"".join([
            record(0, 0, 2, 42),
            record(0, 0, 2, 42),
            record(0, 0, 0, 3),
            record(0, 0, 0, 3),
            record(0, 1, 1, -1),
            record(0, 1, 1, -1),
        ])
        survey = small_survey([payload], rows=2, columns=2)
        self.assertEqual(survey.read(0, 0, 2, 2), (
            (42, 45),
            (None, 44),
        ))

    def test_conflicting_duplicate_edge_makes_partition_bad(self):
        survey = small_survey([
            record(0, 0, 0, 1),
            record(0, 0, 0, 2),
        ])
        self.assertIsNone(survey.read(0, 0, 1, 2)[0][0])
        self.assertEqual(
            survey.plan([(0, 0)], {"S": 1}, {("S", 0, 0): 1}),
            ("inconsistent", ()),
        )

    def test_conflicting_anchors_make_partition_bad(self):
        survey = small_survey([
            record(0, 0, 2, 1),
            record(0, 0, 2, 2),
        ])
        self.assertEqual(survey.read(0, 0, 1, 1), ((None,),))

    def test_cycle_contradiction_is_detected(self):
        # Square 2x2 with edges whose summed deltas around the cycle differ.
        payload = b"".join([
            record(0, 0, 0, 1),   # h(0,1)-h(0,0)=1
            record(0, 1, 1, 2),   # h(1,1)-h(0,1)=2
            record(1, 0, 0, 1),   # h(1,1)-h(1,0)=1
            record(0, 0, 1, 0),   # h(1,0)-h(0,0)=0
        ])
        survey = small_survey([payload], rows=2, columns=2)
        # Cycle: 1 + 2 should equal 0 + 1 -> 3 != 1.
        self.assertTrue(all(
            value is None
            for row in survey.read(0, 0, 2, 2) for value in row
        ))
        self.assertEqual(
            survey.plan([(1, 1)], {"S": 1}, {("S", 1, 1): 1}),
            ("inconsistent", ()),
        )

    def test_range_overflow_from_anchor_is_contradiction(self):
        survey = small_survey([
            record(0, 0, 2, INT64_MAX),
            record(0, 0, 1, 1),
        ], rows=2, columns=1)
        self.assertEqual(survey.read(0, 0, 2, 1), ((None,), (None,)))
        self.assertEqual(
            survey.plan([(1, 0)], {"S": 1}, {("S", 1, 0): 1}),
            ("inconsistent", ()),
        )

    def test_free_partition_spread_beyond_int64_span_is_bad(self):
        # Chain of deltas +2^63-1 four times: relative spread far exceeds
        # the 2**64-1 translation window.
        payload = b"".join(
            [record(r, 0, 1, INT64_MAX) for r in range(4)]
        )
        survey = small_survey([payload], rows=5, columns=1)
        self.assertEqual(
            survey.plan([(4, 0)], {"S": 1}, {("S", 4, 0): 1}),
            ("inconsistent", ()),
        )

    def test_free_partition_within_span_is_plannable_but_unread(self):
        payload = b"".join([
            record(0, 0, 0, 100),
            record(0, 1, 1, -50),
        ])
        survey = small_survey([payload], rows=2, columns=2)
        self.assertTrue(all(
            value is None
            for row in survey.read(0, 0, 2, 2) for value in row
        ))
        result = survey.plan(
            [(0, 0)], {"S": 1}, {("S", 0, 0): 5}
        )
        self.assertEqual(result[0], "ready")
        self.assertEqual(len(result[1]), 1)

    def test_independent_components_are_isolated(self):
        # Bad region at top-left; healthy benchmarked region far away in a
        # later frame (matching the acceptance narrative).
        bad_frame = frame(b"".join([
            record(0, 0, 0, 1),
            record(0, 0, 0, 99),
        ]))
        healthy_frame = frame(b"".join([
            record(4, 4, 2, 4242),
            record(4, 4, 0, 7),
            record(4, 5, 1, -3),
        ]))
        survey = LevelSurvey(io.BytesIO(
            archive(6, 6, [bad_frame, healthy_frame])
        ))
        self.assertEqual(survey.read(0, 0, 1, 2), ((None, None),))
        self.assertEqual(survey.read(4, 4, 2, 2), (
            (4242, 4249),
            (None, 4246),
        ))
        self.assertEqual(
            survey.plan([(0, 0)], {"S": 1}, {("S", 0, 0): 10}),
            ("inconsistent", ()),
        )
        self.assertEqual(
            survey.plan([(4, 4)], {"S": 1}, {("S", 4, 4): 10}),
            ("ready", ()),
        )

    def test_window_rules_follow_array(self):
        survey = small_survey([record(0, 0, 2, 1)], rows=4, columns=4)
        self.assertEqual(survey.read(0, 0, 0, 4), ())
        self.assertEqual(survey.read(0, 0, 2, 0), ((), ()))
        with self.assertRaises(ArrayError):
            survey.read(0, 0, 5, 1)
        with self.assertRaises(ArrayError):
            survey.read(0, 0, 1, 5)
        with self.assertRaises(ArrayError):
            survey.read(-1, 0, 1, 1)
        with self.assertRaises(ArrayError):
            survey.read(0, 0, 257, 256)
        with self.assertRaises(ArrayError):
            survey.read(0, 0, 300, 300)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

class PlanValidationTests(unittest.TestCase):
    def setUp(self):
        self.survey = small_survey(
            [record(0, 0, 0, 1), record(3, 0, 0, 1)],
            rows=4, columns=4,
        )
        self.limits = {"S": 1, "T": 2}
        self.offers = {("S", 0, 0): 1, ("T", 3, 0): 2}

    def assert_raises(self, targets, limits, offers):
        with self.assertRaises(ArrayError):
            self.survey.plan(targets, limits, offers)

    def test_valid_empty_and_anchored_short_circuit(self):
        anchored = small_survey([record(0, 0, 2, 1)], rows=2, columns=2)
        self.assertEqual(anchored.plan([], {}, {}), ("ready", ()))
        self.assertEqual(
            anchored.plan([(0, 0)], {"S": 1}, {("S", 0, 0): 5}),
            ("ready", ()),
        )

    def test_targets_must_be_bounded_coordinates(self):
        self.assert_raises([(0, 0)] * 65, self.limits, self.offers)
        self.assert_raises([(4, 0)], self.limits, self.offers)
        self.assert_raises([(0, 4)], self.limits, self.offers)
        self.assert_raises([(-1, 0)], self.limits, self.offers)
        self.assert_raises([(0, 0.5)], self.limits, self.offers)
        self.assert_raises("not-a-sequence", self.limits, self.offers)

    def test_limits_shape_and_names(self):
        self.assert_raises([(0, 0)], [], self.offers)
        self.assert_raises([(0, 0)], {f"S{i:02d}": 1 for i in range(33)}, {})
        for name in ("", "a-b", "a_b", "station with space", "A" * 17,
                     "station.x"):
            self.assert_raises([(0, 0)], {name: 1}, {})
        for capacity in (-1, 65, 1.0, True, "1"):
            self.assert_raises([(0, 0)], {"S": capacity}, {})

    def test_offers_shape_and_values(self):
        self.assert_raises([(0, 0)], self.limits, [])
        self.assert_raises([(0, 0)], self.limits, {("S", 0): 1})
        self.assert_raises([(0, 0)], self.limits, {("S", 0, 0, 1): 1})
        self.assert_raises([(0, 0)], self.limits, {("X", 0, 0): 1})
        self.assert_raises([(0, 0)], self.limits, {("bad-name", 0, 0): 1})
        self.assert_raises([(0, 0)], self.limits, {("S", 4, 0): 1})
        self.assert_raises([(0, 0)], self.limits, {("S", 0, 4): 1})
        self.assert_raises([(0, 0)], self.limits, {("S", 0, 0): -1})
        self.assert_raises(
            [(0, 0)], self.limits, {("S", 0, 0): 1_000_001}
        )
        self.assert_raises([(0, 0)], self.limits, {("S", 0, 0): "1"})
        self.assert_raises([(0, 0)], self.limits, {("S", 0, 0): True})

    def test_at_most_256_offers(self):
        survey = small_survey([], rows=16, columns=16)
        offers = {
            ("S", r // 16, r % 16): r for r in range(257)
        }
        with self.assertRaises(ArrayError):
            survey.plan([(0, 0)], {"S": 64}, offers)
        offers256 = {
            ("S", r // 16, r % 16): r for r in range(256)
        }
        self.assertEqual(
            survey.plan([], {"S": 64}, offers256), ("ready", ())
        )


class PlanOptimizationTests(unittest.TestCase):
    def _two_regions(self, *, connect_frame=None):
        frames = [
            frame(record(0, 0, 0, 1)),    # region A: (0,0)-(0,1)
            frame(record(2, 0, 0, 2)),    # region B: (2,0)-(2,1)
            frame(record(1, 0, 1, 3)),     # (1,0)-(2,0), joins B chain
        ]
        if connect_frame is not None:
            frames.insert(2, connect_frame)
        return LevelSurvey(io.BytesIO(archive(3, 4, frames)))

    def test_contended_station_greedy_trap_returns_global_optimum(self):
        # Dict order deliberately puts B's cheap contested quote first; a
        # local-greedy dispatch would commit S1 to B and force A's expensive
        # alternative (total 102).  The optimum is A@S1=1 + B@S2=3 = 4.
        survey = self._two_regions(connect_frame=frame(
            struct.pack("<HHB", 0, 0, 1) + b"\x80"  # incomplete integer
        ))
        limits = {"S1": 1, "S2": 1}
        offers = {
            ("S1", 2, 0): 2,
            ("S2", 2, 1): 3,
            ("S1", 0, 0): 1,
            ("S2", 0, 1): 100,
        }
        status, keys = survey.plan([(0, 0), (2, 0)], limits, offers)
        self.assertEqual(status, "ready")
        self.assertEqual(len(keys), 2)
        price = {k: v for k, v in offers.items()}
        total = sum(price[k] for k in keys)
        self.assertEqual(total, 4)
        self.assertEqual(set(keys), {("S1", 0, 0), ("S2", 2, 1)})
        # Capacity respected.
        counts = {}
        for station, _r, _c in keys:
            counts[station] = counts.get(station, 0) + 1
        self.assertTrue(all(counts.get(s, 0) <= cap
                            for s, cap in limits.items()))

    def test_valid_connecting_observation_merges_regions_once(self):
        connect = frame(record(0, 0, 1, 0))  # (0,0)-(1,0)
        survey = self._two_regions(connect_frame=connect)
        limits = {"S1": 1, "S2": 1}
        offers = {
            ("S1", 2, 0): 2,
            ("S2", 2, 1): 3,
            ("S1", 0, 0): 1,
            ("S2", 0, 1): 100,
        }
        status, keys = survey.plan([(0, 0), (2, 0)], limits, offers)
        self.assertEqual(status, "ready")
        self.assertEqual(len(keys), 1)
        self.assertEqual(keys, (("S1", 0, 0),))

    def test_unassigned_when_capacity_cannot_cover_components(self):
        survey = small_survey([
            record(0, 0, 0, 1),
            record(3, 0, 0, 1),
        ], rows=4, columns=4)
        result = survey.plan(
            [(0, 0), (3, 0)],
            {"S": 1},
            {("S", 0, 0): 1, ("S", 3, 0): 2},
        )
        self.assertEqual(result, ("unassigned", ()))

        result = survey.plan(
            [(0, 0), (3, 0)],
            {"S": 1, "T": 1},
            {("S", 0, 0): 1, ("S", 3, 0): 2, ("T", 3, 0): 3},
        )
        self.assertEqual(result[0], "ready")
        self.assertEqual(len(result[1]), 2)

    def test_zero_capacity_station_is_unusable(self):
        survey = small_survey([record(0, 0, 0, 1)], rows=2, columns=2)
        result = survey.plan(
            [(0, 0)], {"S": 0}, {("S", 0, 0): 1}
        )
        self.assertEqual(result, ("unassigned", ()))

    def test_offer_may_target_non_target_point_in_component(self):
        # Target is (0,0); the only quote sits at (0,1), linked by an edge.
        survey = small_survey([record(0, 0, 0, 5)], rows=1, columns=2)
        result = survey.plan(
            [(0, 0)], {"S": 1}, {("S", 0, 1): 9}
        )
        self.assertEqual(result, ("ready", (("S", 0, 1),)))

    def test_random_instances_match_exhaustive_optimum(self):
        rng = random.Random(20261210)
        for trial in range(40):
            rows = cols = 6
            # Build a random set of valid neighbour observations; the survey
            # itself builds the components from the records.
            edge_records = []

            for r in range(rows):
                for c in range(cols - 1):
                    if rng.random() < 0.25:
                        edge_records.append(record(r, c, 0, rng.randint(-9, 9)))
            for r in range(rows - 1):
                for c in range(cols):
                    if rng.random() < 0.25:
                        edge_records.append(record(r, c, 1, rng.randint(-9, 9)))

            survey = small_survey(edge_records, rows=rows, columns=cols)
            # Pick a fixed 1-4 target cells from distinct free roots.
            all_cells = [(r, c) for r in range(rows) for c in range(cols)]
            rng.shuffle(all_cells)
            target_count = rng.randint(1, 4)
            targets = []
            chosen_roots = set()
            for cell in all_cells:
                root = survey._find(cell[0] * cols + cell[1])
                if survey._component_status[root] == 2 and root not in chosen_roots:
                    chosen_roots.add(root)
                    targets.append(cell)
                if len(targets) == target_count:
                    break
            if not targets:
                continue

            station_names = ["S1", "S2", "S3"]
            limits = {s: rng.randint(0, 2) for s in station_names}
            offers = {}
            # Each required component gets 1-4 random quotes somewhere in it.
            required_roots = [
                survey._find(r * cols + c) for r, c in targets
            ]
            for root in required_roots:
                members = [
                    v for v in range(rows * cols)
                    if survey._find(v) == root
                ]
                for _ in range(rng.randint(1, 4)):
                    v = rng.choice(members)
                    r, c = divmod(v, cols)
                    station = rng.choice(station_names)
                    key = (station, r, c)
                    offers[key] = rng.randint(0, 50)

            status, keys = survey.plan(targets, limits, offers)

            # Exhaustive enumeration over one offer per required component.
            root_to_keys = {root: [] for root in required_roots}
            for key in offers:
                station, r, c = key
                root = survey._find(r * cols + c)
                if root in root_to_keys:
                    root_to_keys[root].append(key)
            options = [root_to_keys[root] for root in required_roots]
            best = None
            best_plan = None

            def enumerate_choices(index, chosen, usage):
                nonlocal best, best_plan
                if index == len(options):
                    if all(usage[s] <= limits[s] for s in station_names):
                        cost = sum(offers[k] for k in chosen)
                        if best is None or cost < best:
                            best = cost
                            best_plan = tuple(chosen)
                    return
                for key in options[index]:
                    station = key[0]
                    usage[station] += 1
                    chosen.append(key)
                    enumerate_choices(index + 1, chosen, usage)
                    chosen.pop()
                    usage[station] -= 1

            enumerate_choices(0, [], {s: 0 for s in station_names})
            if best is None:
                self.assertEqual(status, "unassigned", msg=f"trial {trial}")
            else:
                self.assertEqual(status, "ready", msg=f"trial {trial}")
                self.assertEqual(len(keys), len(required_roots))
                actual_cost = sum(offers[k] for k in keys)
                self.assertEqual(actual_cost, best,
                                 msg=f"trial {trial}: {actual_cost} != {best}")
                usage = {}
                for station, _r, _c in keys:
                    usage[station] = usage.get(station, 0) + 1
                self.assertTrue(all(usage.get(s, 0) <= limits[s]
                                    for s in station_names))


# ---------------------------------------------------------------------------
# Full-size 512x512 archive and the 20 MiB heap budget
# ---------------------------------------------------------------------------

def build_full_size_archive(path):
    size = 512
    span = UINT64_MAX

    def elevation(row, column):
        index = row * size + column
        if index == 0:
            return INT64_MIN
        if index == size * size - 1:
            return INT64_MAX
        return INT64_MIN + (span * index) // (size * size - 1)

    frames_bytes = []
    buffer = bytearray()

    def flush():
        if buffer:
            frames_bytes.append(frame(bytes(buffer)))
            buffer.clear()

    def add(payload_record):
        if len(buffer) + len(payload_record) > 8192:
            flush()
        buffer.extend(payload_record)

    add(record(0, 0, 2, INT64_MIN))
    add(record(size - 1, size - 1, 2, INT64_MAX))
    for row in range(size):
        for column in range(size - 1):
            delta = elevation(row, column + 1) - elevation(row, column)
            add(record(row, column, 0, delta))
    for row in range(size - 1):
        for column in range(size):
            delta = elevation(row + 1, column) - elevation(row, column)
            add(record(row, column, 1, delta))
    flush()
    data = archive(size, size, frames_bytes)
    path.write_bytes(data)
    return elevation, len(frames_bytes)


class FullSizeAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temporary = tempfile.TemporaryDirectory()
        cls.path = Path(cls._temporary.name) / "full512.lgd"
        cls.elevation, cls.frame_count = build_full_size_archive(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls._temporary.cleanup()

    def test_archive_shape_and_frame_count(self):
        self.assertLessEqual(self.frame_count, 8192)
        self.assertGreater(self.path.stat().st_size, 6_000_000)

    def test_min_and_max_and_both_directions_read_exact(self):
        elevation = FullSizeAcceptanceTests.elevation
        with self.path.open("rb") as stream:
            survey = LevelSurvey(stream)
        self.assertEqual(survey.read(0, 0, 1, 1), ((INT64_MIN,),))
        corner = survey.read(511, 511, 1, 1)
        self.assertEqual(corner, ((INT64_MAX,),))

        window = survey.read(0, 0, 256, 256)
        for row in (0, 1, 7, 128, 255):
            for column in (0, 1, 7, 128, 255):
                self.assertEqual(
                    window[row][column],
                    elevation(row, column),
                    msg=f"({row},{column})",
                )

        band = survey.read(511, 384, 1, 128)
        for offset in range(128):
            self.assertEqual(
                band[0][offset], elevation(511, 384 + offset)
            )

        # A vertical-direction sample deep in the grid.
        deep = survey.read(300, 200, 1, 1)
        self.assertEqual(deep[0][0], elevation(300, 200))

    def test_heap_peak_from_construction_to_first_read_under_20_mib(self):
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            baseline = tracemalloc.get_traced_memory()[0]
            with self.path.open("rb") as stream:
                survey = LevelSurvey(stream)
            window = survey.read(0, 0, 256, 256)
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(window[0][0], INT64_MIN)
        self.assertLess(peak - baseline, 20 * 1024 * 1024,
                        msg=f"peak increment {peak - baseline} bytes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
