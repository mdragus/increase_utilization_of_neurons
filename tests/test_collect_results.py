import unittest

from scripts.collect_results import crossing


class CrossingTests(unittest.TestCase):
    def test_first_crossing_in_log_space(self):
        points = [(0, 36, 20), (100, 4, 80), (200, 14, 100), (300, 6, 500)]
        status, step, english = crossing(points, 12)
        self.assertEqual(status, "reached")
        self.assertAlmostEqual(step, 50)
        self.assertAlmostEqual(english, 40)

    def test_no_extrapolation(self):
        points = [(0, 159, 28), (5982, 12.14, 54)]
        self.assertEqual(crossing(points, 12), ("never", None, None))
        self.assertEqual(crossing(points, 160), ("already met", 0, 28))
