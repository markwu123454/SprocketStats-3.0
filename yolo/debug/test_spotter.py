import unittest

from yolo.run.spotter import box_dots, fuse

T = 0.35  # HRNet threshold alone


class Fuse(unittest.TestCase):
    def test_dot_inside_box_is_one_robot_at_the_dot(self):
        out = fuse([(105, 98, "red", 0.9)], [(80, 60, 140, 160, "red", 0.8)], T)
        self.assertEqual(len(out), 1)
        x, y, a, p = out[0]
        self.assertEqual((x, y, a), (105, 98, "red"))  # HRNet's position
        self.assertAlmostEqual(p, 1 - 0.1 * 0.2)

    def test_two_weak_maybes_make_a_yes(self):
        # Neither passes alone (dot 0.25 < 0.35, box 0.3 < YOLO_ALONE) but they agree.
        out = fuse([(110, 110, "blue", 0.25)], [(80, 60, 140, 160, "blue", 0.3)], T)
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0][3], T)

    def test_robot_hrnet_missed_comes_from_a_sure_box(self):
        out = fuse([], [(0, 0, 40, 60, "blue", 0.8), (100, 0, 140, 60, "red", 0.3)], T)
        self.assertEqual(out, [(20, 30, "blue", 0.8)])  # the unsure box alone is dropped

    def test_robot_yolo_missed_comes_from_a_sure_dot(self):
        out = fuse([(500, 500, "red", 0.7), (900, 500, "red", 0.2)], [], T)
        self.assertEqual(out, [(500, 500, "red", 0.7)])

    def test_alliance_from_the_more_confident_model(self):
        out = fuse([(110, 110, "blue", 0.4)], [(80, 60, 140, 160, "red", 0.9)], T)
        self.assertEqual(out[0][2], "red")

    def test_two_robots_in_one_box_stay_two(self):
        # YOLO merged two touching robots into one box; HRNet sees both.
        out = fuse([(90, 100, "red", 0.9), (130, 100, "blue", 0.8)], [(70, 60, 150, 140, "red", 0.7)], T)
        self.assertEqual(sorted(a for _, _, a, _ in out), ["blue", "red"])

    def test_each_box_takes_the_dot_nearest_its_centre(self):
        dots = [(60, 50, "red", 0.9), (160, 50, "blue", 0.9)]
        boxes = [(130, 0, 190, 100, "blue", 0.9), (30, 0, 90, 100, "red", 0.9)]
        out = fuse(dots, boxes, T)
        self.assertEqual(len(out), 2)
        self.assertEqual(sorted((x, a) for x, _, a, _ in out), [(60, "red"), (160, "blue")])

    def test_box_dots_are_centres(self):
        self.assertEqual(box_dots([(0, 10, 20, 50, "red", 0.5)]), [(10, 30, "red", 0.5)])


if __name__ == "__main__":
    unittest.main()
