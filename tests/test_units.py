"""Small tests of the parts of the pipeline: camera, reading, calibration and the odds."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locator import calibrate, pipeline, read, textures  # noqa: E402
from locator.camera import Camera  # noqa: E402
from test_pipeline import CAMERA, FAKE_TEXTURE, fake_top, render  # noqa: E402


def reading_with(penalties):
    n = len(penalties)
    return pipeline.Reading(CAMERA, 1.0, np.zeros((n, 3), int), np.array(penalties),
                            ["grass"] * n, np.zeros(2, int))


class CameraTest(unittest.TestCase):
    def test_basis_is_orthonormal(self):
        for yaw, pitch in itertools.product((-170, -45, 0, 33, 90), (5, 40, 89)):
            camera = Camera(np.zeros(3), yaw, pitch, 70, 640, 480)
            basis = np.array(camera.basis())
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)

    def test_a_point_straight_ahead_is_in_the_middle(self):
        camera = Camera(np.array([3.0, 5.0, -2.0]), 40, 30, 70, 641, 481)
        pixel, depth = camera.project(camera.position + 7 * camera.basis()[2])
        np.testing.assert_allclose(pixel, (320, 240), atol=1e-9)
        self.assertAlmostEqual(float(depth), 7)

    def test_the_vertical_fov_reaches_the_edge_of_the_picture(self):
        camera = Camera(np.zeros(3), 0, 0, 90, 800, 600)
        _, up, forward = camera.basis()
        pixel, _ = camera.project(forward + up)  # 45 degrees above the axis
        self.assertAlmostEqual(float(pixel[1]), -0.5)

    def test_points_behind_the_camera_have_no_pixel(self):
        camera = Camera(np.zeros(3), 0, 0, 70, 640, 480)
        pixel, depth = camera.project(np.array([0.0, 0.0, -5.0]))
        self.assertLess(depth, 0)
        self.assertTrue(np.isnan(pixel).all())


class ReadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = textures.top
        textures.top = fake_top
        cls.gray = render()[..., 1].astype(np.float32)  # the green channel holds the pattern
        cls.camera = Camera.from_params(CAMERA, cls.gray.shape[1], cls.gray.shape[0])

    @classmethod
    def tearDownClass(cls):
        textures.top = cls.original

    def test_visible_blocks_are_inside_the_picture(self):
        cells = read.visible_cells(self.camera, 0.0, 12, 200.0)
        self.assertGreater(len(cells), 10)
        for x, z in cells:
            pixels, depth = self.camera.project(
                np.array([(x, 0, z), (x + 1, 0, z), (x + 1, 0, z + 1), (x, 0, z + 1)], float))
            self.assertTrue((depth > 0).all())
            self.assertTrue((pixels >= 0).all())
            self.assertTrue((pixels[:, 0] < self.camera.width).all())
            self.assertTrue((pixels[:, 1] < self.camera.height).all())

    def test_every_block_matches_one_rotation_well(self):
        templates = textures.calibration_templates("ground", "1.21.1")
        _, corr = read.read_blocks(self.gray, self.camera, 0.0, templates, max_distance=6)
        self.assertGreater(float(np.median(corr.max(axis=1))), 0.9)

    def test_a_lighting_gradient_does_not_change_the_match(self):
        shade = np.tile(np.linspace(0, 60, 16, dtype=np.float32), (16, 1))
        a = read._normalize(FAKE_TEXTURE[None])
        b = read._normalize((FAKE_TEXTURE + shade)[None])
        self.assertGreater(float((a @ b.T).item()), 0.999)

    def test_blocks_cut_by_the_border_are_partial(self):
        templates = textures.calibration_templates("ground", "1.21.1")
        cut, corr = read.read_cut_blocks(self.gray, self.camera, 0.0, templates)
        whole = {tuple(c) for c in read.visible_cells(self.camera, 0.0, 16, 0.0)}
        self.assertEqual(len(cut), len(corr))
        self.assertFalse(whole & {tuple(c) for c in cut})


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = textures.top
        textures.top = fake_top
        cls.gray = render()[..., 1].astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        textures.top = cls.original

    def test_true_tilt_lines_up_the_edges_best(self):
        pixels, gradients = calibrate.edge_samples(self.gray)
        height, width = self.gray.shape
        pitch, fov = CAMERA[0], CAMERA[2]
        right = calibrate.alignment(pixels, gradients, pitch, fov, width, height)[0]
        for wrong in ((pitch + 8, fov), (pitch - 8, fov), (pitch, fov + 15)):
            score = calibrate.alignment(pixels, gradients, *wrong, width, height)[0]
            self.assertGreater(right, score, wrong)

    def test_impossible_cameras_score_nothing(self):
        pixels, gradients = calibrate.edge_samples(self.gray)
        for pitch, fov in ((0, 70), (95, 70), (40, 20), (40, 130)):
            self.assertEqual(calibrate.alignment(pixels, gradients, pitch, fov, 960, 540)[0], 0.0)

    def test_a_flat_picture_is_refused(self):
        with self.assertRaisesRegex(ValueError, "texture detail"):
            calibrate.edge_samples(np.full((200, 300), 128, np.uint8))

    def test_quality_counts_missing_blocks_as_zero(self):
        corr = np.array([[0.2, 0.9], [0.9, 0.1]])
        self.assertAlmostEqual(calibrate.quality_of(corr, 4), 0.45)
        self.assertEqual(calibrate.quality_of(corr[:0]), 0.0)


class OddsTest(unittest.TestCase):
    def test_exact_odds_match_brute_force(self):
        rng = np.random.default_rng(3)
        penalties = rng.integers(0, 6, (5, 4, 4))
        for limit in (0, 4, 11, 100):
            expected = np.mean([
                sum(penalties[i, turn, k] for i, k in enumerate(choice)) <= limit
                for turn in range(4) for choice in itertools.product(range(4), repeat=5)])
            got = pipeline.chance_by_luck(reading_with(penalties), limit)
            self.assertAlmostEqual(got, float(expected), places=12)

    def test_each_clear_block_divides_the_odds_by_four(self):
        clear = np.tile([0, 20, 20, 20], (4, 1))
        for n in (1, 5, 30):
            got = pipeline.chance_by_luck(reading_with([clear] * n), 0)
            self.assertAlmostEqual(got / 0.25 ** n, 1.0)

    def test_two_equally_good_positions_are_refused(self):
        reading = reading_with([np.tile([0, 20, 20, 20], (40, 1))[:4]] * 40)
        self.assertTrue(pipeline.confident(reading, [{"penalty": 0}, {"penalty": 400}]))
        self.assertFalse(pipeline.confident(reading, [{"penalty": 0}, {"penalty": 0}]))
        self.assertFalse(pipeline.confident(reading, []))


if __name__ == "__main__":
    unittest.main()
