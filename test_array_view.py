from io import BytesIO
import unittest
from array_view import Array, ArrayError
from sample import GRID, image


class Counting(BytesIO):
    bytes_read = 0

    def read(self, size=-1):
        result = super().read(size)
        self.bytes_read += len(result)
        return result


class ArrayTests(unittest.TestCase):
    def test_row_and_column_order_in_both_byte_orders(self):
        for fortran in (False, True):
            for big in (False, True):
                with self.subTest(fortran=fortran, big=big):
                    arr = Array(BytesIO(image(fortran=fortran, big=big, version=2 if big else 1)))
                    self.assertEqual(arr.read(0, 0, 4, 3), GRID)
                    self.assertEqual(arr.read(1, 1, 2, 2), ((-21, 22), (31, 32)))

    def test_window_reads_only_its_payload(self):
        source = Counting(image(fortran=True))
        arr = Array(source)
        before = source.bytes_read
        self.assertEqual(arr.read(1, 1, 2, 1), ((-21,), (31,)))
        self.assertEqual(source.bytes_read - before, 4)
        self.assertEqual(arr.read(1, 3, 2, 0), ((), ()))

    def test_rejects_bad_profile_and_bounds(self):
        with self.assertRaisesRegex(ArrayError, 'unsupported integer dtype'):
            Array(BytesIO(image(description="{'descr':'|O','fortran_order':False,'shape':(4,3)}")))
        with self.assertRaisesRegex(ArrayError, 'out of bounds'):
            Array(BytesIO(image())).read(3, 0, 2, 1)
        for raw in (image()[:-1], image() + b'x', image()[:20]):
            with self.assertRaises(ArrayError):
                Array(BytesIO(raw))
