from io import BytesIO
import struct
import tracemalloc
import unittest
import zlib

from array_view import Array, ArrayError, TileGrid
from tile_fixtures import npy_bytes, open_band_archive, tile_archive


class Counting(BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        result = super().read(size)
        self.bytes_read += len(result)
        return result


def grid_archive(rows, columns, value_at, dtype="<i8"):
    tiles = {}
    for tile_row in range((rows + 31) // 32):
        for tile_column in range((columns + 31) // 32):
            top = 32 * tile_row
            left = 32 * tile_column
            height = min(32, rows - top)
            width = min(32, columns - left)
            tiles[(tile_row, tile_column)] = npy_bytes(tuple(
                tuple(value_at(top + r, left + c) for c in range(width))
                for r in range(height)), dtype=dtype)
    return tile_archive(rows, columns, tiles)


def corridor_grid():
    """Two full-height corridors joined at the top and bottom.

    A horizontal shortcut crosses the middle, so a two-route layout exists
    both through the shortcut and around it.
    """
    return lambda row, column: 10 if (
        column in (0, 1, 62, 63)
        or row in (0, 191)
        or (row == 100 and 2 <= column < 62)) else 1000


class TileGridReadTests(unittest.TestCase):
    def setUp(self):
        self.tiles = {}
        for tile_row in range(2):
            for tile_column in range(2):
                self.tiles[(tile_row, tile_column)] = npy_bytes(tuple(
                    tuple(row * 64 + column for column in range(32))
                    for row in range(32)))
        self.tiles[(0, 3)] = npy_bytes(tuple(
            tuple(100 + row * 32 + column for column in range(32))
            for row in range(32)), dtype=">i2")
        self.stream = Counting(tile_archive(64, 64, self.tiles))

    def test_window_spanning_tiles_returns_every_value(self):
        for tile_row in range(2):
            for tile_column in range(2):
                self.tiles[(tile_row, tile_column)] = npy_bytes(tuple(
                    tuple((tile_row * 32 + row) * 64 + tile_column * 32 + column
                          for column in range(32))
                    for row in range(32)))
        self.stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(self.stream)
        values = grid.read(10, 10, 40, 40)
        self.assertEqual(len(values), 40)
        for r, line in enumerate(values):
            self.assertEqual(line,
                             tuple((r + 10) * 64 + column
                                   for column in range(10, 50)))
        self.assertEqual(grid.read(62, 62, 2, 2),
                         ((62 * 64 + 62, 62 * 64 + 63),
                          (63 * 64 + 62, 63 * 64 + 63)))
        self.assertEqual(grid.read(0, 0, 1, 0), ((),))

    def test_window_cost_and_bound_checks(self):
        stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(stream)
        before = stream.bytes_read
        self.assertEqual(grid.read(1, 33, 2, 2), ((65, 66), (129, 130)))
        self.assertEqual(stream.bytes_read - before, len(self.tiles[(0, 1)]))
        for args in ((60, 0, 5, 1), (0, 60, 1, 5), (-1, 0, 1, 1),
                     (0, 0, 66, 1), (0, 0, 100, 100), (0, 0, 65537, 1)):
            with self.assertRaises(ArrayError):
                grid.read(*args)

    def test_corrupt_tile_is_unknown_only_where_it_lies(self):
        fill = tuple(tuple(7 for _ in range(32)) for _ in range(32))
        for tile_row in range(2):
            for tile_column in range(2):
                self.tiles[(tile_row, tile_column)] = npy_bytes(fill)
        raw = bytearray(tile_archive(64, 64, self.tiles))
        # Same length, one flipped payload byte inside tile (1, 1).
        start = 8 + 12 * 4 + 3 * len(npy_bytes(fill))
        raw[start + 100] ^= 0x40
        stream = Counting(bytes(raw))
        grid = TileGrid(stream)
        self.assertEqual(grid.read(0, 0, 2, 2), ((7, 7), (7, 7)))
        self.assertEqual(grid.read(33, 33, 2, 2), ((None, None), (None, None)))
        self.assertEqual(grid.read(30, 30, 4, 4), (
            (7, 7, 7, 7),
            (7, 7, 7, 7),
            (7, 7, None, None),
            (7, 7, None, None)))
        # A later healthy window still decodes through the same reader.
        self.assertEqual(grid.read(0, 0, 2, 2), ((7, 7), (7, 7)))

    def test_bad_shape_or_bad_npy_is_unknown(self):
        correct = npy_bytes(tuple(tuple(9 for _ in range(32))
                                  for _ in range(32)))
        self.tiles[(0, 0)] = npy_bytes(tuple(tuple(9 for _ in range(31))
                                             for _ in range(32)))
        for key in ((0, 1), (1, 0), (1, 1)):
            self.tiles[key] = correct
        self.stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(self.stream)
        values = grid.read(0, 0, 33, 33)
        self.assertTrue(all(v is None for v in values[0][:32]))
        self.assertEqual(values[32][32], 9)

        self.tiles[(0, 0)] = correct[:-7]
        self.stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(self.stream)
        self.assertTrue(all(v is None for v in grid.read(0, 0, 32, 32)[0]))

        self.tiles[(0, 0)] = b"\x93NUMPY\x01\x00not a header"
        self.stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(self.stream)
        self.assertTrue(all(v is None for v in grid.read(0, 0, 32, 32)[0]))
        self.assertEqual(grid.read(0, 32, 1, 1), ((9,),))

    def test_missing_tail_marks_only_incomplete_tiles(self):
        self.tiles = {(r, c): npy_bytes(tuple(tuple(3 for _ in range(32))
                                              for _ in range(32)))
                      for r in range(2) for c in range(2)}
        raw = tile_archive(64, 64, self.tiles)
        complete = 8 + 12 * 4 + sum(len(self.tiles[key])
                                    for key in ((0, 0), (0, 1), (1, 0)))
        stream = Counting(raw[:complete + 4000])
        grid = TileGrid(stream)
        self.assertEqual(grid.read(0, 0, 1, 1), ((3,),))
        self.assertEqual(grid.read(32, 0, 1, 1), ((3,),))
        self.assertEqual(grid.read(32, 32, 1, 1), ((None,),))

    def test_partial_block_shapes_and_short_tails(self):
        tile = npy_bytes((tuple(range(32)),))
        grid = TileGrid(Counting(tile_archive(1, 32, {(0, 0): tile})))
        self.assertEqual(grid.read(0, 0, 1, 32), (tuple(range(32)),))
        self.assertEqual(grid.read(0, 31, 1, 1), ((31,),))

        four = tile_archive(64, 64, {
            key: npy_bytes(tuple(tuple(5 + key[0] * 2 + key[1]
                                       for _ in range(32)) for _ in range(32)))
            for key in ((0, 0), (0, 1), (1, 0), (1, 1))})
        entries = [
            struct.unpack("<III", four[8 + 12 * i:20 + 12 * i])
            for i in range(4)]
        # Cut inside the second tile; only the first tile remains complete.
        grid = TileGrid(Counting(four[:entries[1][0] + 100]))
        self.assertEqual(grid.read(0, 0, 1, 1), ((5,),))
        self.assertEqual(grid.read(0, 32, 1, 1), ((None,),))
        self.assertEqual(grid.read(32, 0, 1, 1), ((None,),))
        self.assertEqual(grid.read(32, 32, 1, 1), ((None,),))
        # Reading again keeps the same verdict; nothing was cached as valid.
        self.assertEqual(grid.read(0, 32, 1, 1), ((None,),))

    def test_rejects_bad_archive_levels(self):
        self.assertRaises(ArrayError, TileGrid, Counting(b""))
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"XGA1" + b"\x01\x00\x01\x00"))
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"TGA1" + struct.pack("<HH", 0, 1)))
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"TGA1" + struct.pack("<HH", 513, 1)))

        tile = npy_bytes(tuple(tuple(0 for _ in range(32))
                               for _ in range(32)))
        one = (b"TGA1" + struct.pack("<HH", 32, 32)
               + struct.pack("<III", 20, len(tile), zlib.crc32(tile)) + tile)
        self.assertEqual(TileGrid(Counting(one)).read(0, 0, 1, 1), ((0,),))
        # Directory cut short of a whole entry.
        self.assertRaises(ArrayError, TileGrid, Counting(one[:14]))
        self.assertRaises(ArrayError, TileGrid, Counting(one[:4]))
        self.assertRaises(ArrayError, TileGrid, Counting(one + b"x"))
        # Missing tail after the directory is legal; an incomplete tile
        # simply reads as unknown.
        short = TileGrid(Counting(one[:24]))
        self.assertEqual(short.read(0, 0, 1, 1), ((None,),))
        # A gap between the directory and the first tile.
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"TGA1" + struct.pack("<HH", 32, 32)
                                   + struct.pack("<III", 21, len(tile),
                                                 zlib.crc32(tile)) + tile))
        # Declared byte length outside the allowed range.
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"TGA1" + struct.pack("<HH", 32, 32)
                                   + struct.pack("<III", 20, 0, 0)))
        # Overlapping tiles: the second entry starts inside the first.
        self.assertRaises(ArrayError, TileGrid,
                          Counting(b"TGA1" + struct.pack("<HH", 64, 32)
                                   + struct.pack("<III", 32, 6000, 0)
                                   + struct.pack("<III", 33, 1, 0)
                                   + bytes(6000) + b"z"))

    def test_large_int_types_and_negative_values_survive(self):
        self.tiles[(0, 0)] = npy_bytes(tuple(
            tuple(-1 if (r + c) % 2 else (1 << 63) - 1 for c in range(32))
            for r in range(32)), dtype=">i8")
        self.tiles[(0, 1)] = npy_bytes(tuple(
            tuple((1 << 64) - 1 if (r + c) % 2 else 0 for c in range(32))
            for r in range(32)), dtype="<u8")
        self.tiles[(1, 0)] = npy_bytes(tuple(
            tuple(-(1 << 31) for _ in range(32)) for _ in range(32)),
            dtype=">i4", version=2)
        self.stream = Counting(tile_archive(64, 64, self.tiles))
        grid = TileGrid(self.stream)
        self.assertEqual(grid.read(1, 1, 1, 1), (((1 << 63) - 1,),))
        self.assertEqual(grid.read(1, 32, 1, 1), (((1 << 64) - 1,),))
        self.assertEqual(grid.read(32, 0, 1, 1), ((-(1 << 31),),))
        self.assertEqual(grid.read(0, 0, 33, 33)[1][1], (1 << 63) - 1)


class TileGridBudgetTests(unittest.TestCase):
    def test_first_window_including_directory_stays_under_16k(self):
        archive = open_band_archive(512, 512, (200, 260),
                                    ((150, 151), (400, 401)))
        stream = Counting(archive)
        grid = TileGrid(stream)
        self.assertEqual(grid.read(220, 120, 3, 5), ((1000,) * 5,) * 3)
        self.assertLessEqual(stream.bytes_read, 16 * 1024)


class TileGridPassageTests(unittest.TestCase):
    def test_two_neck_gaps_need_two_routes(self):
        for gaps in (((50, 51),), ((50, 51), (150, 151))):
            stream = Counting(open_band_archive(200, 200, (60, 140), gaps))
            grid = TileGrid(stream)
            expected = 'blocked' if len(gaps) == 1 else 'clear'
            self.assertEqual(grid.passage((0, 50), (199, 50), 10), expected)
            self.assertEqual(grid.passage((0, 50), (199, 150), 10), expected)

    def test_wide_single_gap_can_carry_two_routes(self):
        one = open_band_archive(200, 200, (60, 140), ((50, 54),))
        grid = TileGrid(Counting(one))
        self.assertEqual(grid.passage((0, 50), (199, 50), 10), 'clear')

    def test_band_without_gaps_blocks_every_crossing(self):
        closed = open_band_archive(200, 200, (60, 140), ())
        grid = TileGrid(Counting(closed))
        self.assertEqual(grid.passage((0, 0), (199, 199), 10), 'blocked')
        self.assertEqual(grid.passage((0, 0), (150, 0), 10), 'blocked')

    def test_unknown_tiles_become_passable_only_for_the_verdict(self):
        two = bytearray(open_band_archive(200, 200, (60, 140),
                                          ((50, 51), (150, 151))))
        tile_start = 8 + 12 * ((200 + 31) // 32) ** 2
        two[tile_start + 200] ^= 0xFF
        grid = TileGrid(Counting(bytes(two)))
        self.assertEqual(grid.passage((0, 50), (199, 150), 10), 'clear')
        self.assertEqual(grid.passage((5, 5), (199, 5), 10), 'unknown')
        # Only one trusted channel exists on the far side, so a start on the
        # unknown tile cannot get a verdict other than unknown.
        self.assertEqual(grid.passage((0, 0), (5, 199), 10), 'unknown')

    def test_validation(self):
        grid = TileGrid(Counting(open_band_archive(
            64, 64, (20, 40), ((10, 11), (50, 51)))))
        for start, end, ceiling in (((0, 0), (0, 0), 5),
                                    ((0, 0), (0, 1), 5),
                                    ((0, 0), (64, 0), 5),
                                    ((0, 0), (1, 0), 5),
                                    ((0, 0), (10, 10), "5"),
                                    ((0, 0), (10, 10), 1.5),
                                    ((0, 0), (10, 10), 1 << 64),
                                    ((0, 0), (10, 10), -(1 << 63) - 1)):
            with self.assertRaises(ArrayError):
                grid.passage(start, end, ceiling)
        self.assertEqual(grid.passage((0, 0), (10, 10), 5), 'clear')


class TileGridAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = grid_archive(192, 64, corridor_grid())

    def test_corridors_shortcut_and_broken_tile(self):
        archive = bytearray(self.archive)
        grid = TileGrid(Counting(bytes(archive)))
        # One route may take the shortcut, but two independent channels
        # exist around it: top edge down the right corridor, bottom edge up
        # the left corridor.
        self.assertEqual(grid.passage((0, 0), (191, 63), 20), 'clear')
        self.assertEqual(grid.read(0, 0, 1, 3), ((10, 10, 10),))
        self.assertEqual(grid.read(100, 40, 1, 3), ((10, 10, 10),))
        self.assertEqual(grid.read(50, 40, 1, 3), ((1000, 1000, 1000),))

        # Corrupt the tile holding the start (rows 0..31, columns 0..31);
        # it is the first directory entry.
        archive[8 + 12 * 12 + 300] ^= 0x80
        bad = TileGrid(Counting(bytes(archive)))
        self.assertEqual(bad.read(0, 0, 1, 3), ((None, None, None),))
        self.assertEqual(bad.read(100, 40, 1, 3), ((10, 10, 10),))
        self.assertEqual(bad.read(50, 40, 1, 3), ((1000, 1000, 1000),))
        self.assertEqual(bad.passage((0, 0), (191, 63), 20), 'unknown')

    def test_single_neighbour_entry_blocks(self):
        # Drop the bottom-left corner so the finish cell (191, 63) can only
        # be entered from (190, 63): no two routes fit.
        def single(row, column):
            if row == 191 and column != 63:
                return 1000
            return corridor_grid()(row, column)
        archive = grid_archive(192, 64, single)
        grid = TileGrid(Counting(archive))
        self.assertEqual(grid.read(191, 62, 1, 2), ((1000, 10),))
        self.assertEqual(grid.passage((0, 0), (191, 63), 20), 'blocked')

    def test_full_size_band_and_heap_peak(self):
        archive = open_band_archive(512, 512, (200, 260),
                                    ((150, 151), (400, 401)))
        stream = Counting(archive)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        grid = TileGrid(stream)
        self.assertEqual(grid.passage((0, 150), (511, 400), 10), 'clear')
        self.assertLessEqual(stream.bytes_read, 4 * 1024 * 1024)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLessEqual(peak - before, 8 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
