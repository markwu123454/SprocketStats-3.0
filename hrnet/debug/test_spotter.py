"""Tests for the spotter's heatmap decoding (CPU, synthetic heatmaps; no checkpoint needed).

Run from the repo root:
    .venv\\Scripts\\python -m unittest hrnet.debug.test_spotter
"""

import unittest

import numpy as np
import torch

from hrnet.debug.eval_spotter import match
from hrnet.run.spotter import decode, flip_back

SIGMA = 2.5  # hrnet/config.yaml heatmap.sigma: the peak shape the model was trained on


def heatmap(peaks, h=64, w=96):
    """[2, h, w] probabilities with a training-style Gaussian at each (x, y, channel, height)."""
    hm = np.zeros((2, h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for x, y, c, a in peaks:
        hm[c] = np.maximum(hm[c], a * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * SIGMA ** 2)))
    return torch.from_numpy(hm)


class Decode(unittest.TestCase):
    def test_sub_pixel_position(self):
        for x, y in [(50.3, 40.7), (20.5, 10.0), (70.9, 30.45)]:
            (dx, dy, c, _), = decode(heatmap([(x, y, 1, 0.9)]), 0.35, 5, 20)
            self.assertAlmostEqual(dx, x, delta=0.05)
            self.assertAlmostEqual(dy, y, delta=0.05)

    def test_one_dot_per_robot_across_alliances(self):
        # Same robot, both channels fire: keep the stronger only.
        dets = decode(heatmap([(50, 40, 0, 0.9), (51, 41, 1, 0.5)]), 0.35, 5, 20)
        self.assertEqual([d[2] for d in dets], [0])

    def test_neighbouring_robots_of_both_alliances_survive(self):
        # Bumpers touching across alliances: 6 heatmap px apart is ~60 frame px.
        dets = decode(heatmap([(50, 40, 0, 0.9), (56, 40, 1, 0.5)]), 0.35, 5, 20)
        self.assertEqual(sorted(d[2] for d in dets), [0, 1])

    def test_threshold_and_cap(self):
        peaks = [(10 + 10 * k, 30, k % 2, 0.4 + 0.05 * k) for k in range(8)]
        dets = decode(heatmap(peaks), 0.5, 5, 3)
        self.assertEqual(len(dets), 3)
        self.assertTrue(all(d[3] >= 0.5 for d in dets))
        self.assertEqual([round(d[3], 2) for d in dets], [0.75, 0.7, 0.65])

    def test_flip_back_lines_up_with_the_unflipped_view(self):
        # A robot at input pixel x_in=301 of a 768-wide input (stride 4 -> 192 wide heatmap).
        in_w, stride, w = 768, 4, 192
        x_in = 301.0
        direct = heatmap([(x_in / stride, 20, 0, 0.9)], w=w)
        mirrored = heatmap([((in_w - 1 - x_in) / stride, 20, 0, 0.9)], w=w)
        (x0, _, _, _), = decode(direct, 0.35, 5, 20)
        (x1, _, _, _), = decode(flip_back(mirrored[None], in_w, stride)[0], 0.35, 5, 20)
        self.assertAlmostEqual(x1, x0, delta=0.1)


class EvalMatching(unittest.TestCase):
    def test_one_to_one_within_tolerance(self):
        gts = [(100, 100, 0), (300, 100, 1)]
        dets = [(105, 100, 0), (110, 100, 0), (300, 100, 0), (900, 900, 1)]
        tp, fp, fn, d = match(dets, gts, [], tol=40)
        # (105,100) hits blue; its twin is a false positive; the blue dot on the red robot
        # and the stray red dot are false positives; the red robot is missed.
        self.assertEqual((tp, fp, fn), (1, 3, 1))
        self.assertAlmostEqual(d[0], 5.0)

    def test_dots_on_unlabelled_robots_are_ignored(self):
        tp, fp, fn, _ = match([(500, 500, 1)], [], [(510, 500)], tol=40)
        self.assertEqual((tp, fp, fn), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
