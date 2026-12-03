import unittest

from mtmct.debug.score_teams import parse_times, tracking


class Tracking(unittest.TestCase):
    def test_clean_tracks_score_zero(self):
        rows = [(0, "1111", 1), (5, "1111", 1), (0, "2222", 2), (5, "2222", 2)]
        self.assertEqual(tracking(rows), (0, 0))

    def test_track_jumping_to_another_robot_is_a_swap(self):
        # Track 1 follows 1111, then sits on 2222 while 2222's own track is lost.
        rows = [(0, "1111", 1), (0, "2222", 2), (5, "1111", 3), (5, "2222", 1)]
        swaps, breaks = tracking(rows)
        self.assertEqual(swaps, 1)
        self.assertEqual(breaks, 2)  # both robots changed id

    def test_restarted_track_is_a_break_not_a_swap(self):
        rows = [(0, "1111", 1), (5, "1111", 4), (10, "1111", 4)]
        self.assertEqual(tracking(rows), (0, 1))

    def test_rows_out_of_order_are_sorted_by_time(self):
        rows = [(10, "1111", 1), (0, "1111", 1), (5, "1111", 2)]
        self.assertEqual(tracking(rows), (0, 2))


class Times(unittest.TestCase):
    def test_list_and_ranges(self):
        self.assertEqual(parse_times(["20", "0:10:5", "1.5"]), [20.0, 0.0, 5.0, 10.0, 1.5])


if __name__ == "__main__":
    unittest.main()
