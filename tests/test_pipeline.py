"""Tests that need neither Minecraft nor its textures: the ground is rendered here.

    python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locator import gpu, pipeline, textures  # noqa: E402
from locator.camera import Camera  # noqa: E402
from locator.rotation import rotation  # noqa: E402

# (x, y, z, turns) as drawn by Minecraft 1.21.1, recorded with the capture mod.
FROM_THE_GAME = [
    (76792, 97, -77358, 2), (76820, 97, -77331, 3), (92072, 53, 23043, 3), (92076, 53, 23027, 3),
    (-55821, 114, -40500, 2), (-55810, 114, -40527, 0), (-9890, 123, -7396, 3),
    (-9881, 123, -7398, 3), (94107, 115, -66127, 2), (94104, 115, -66095, 2), (45341, 75, 32323, 0),
    (45354, 75, 32325, 2), (60541, 92, 20096, 0), (60539, 92, 20097, 2), (44471, 82, -91512, 0),
    (44438, 82, -91495, 3)]

ORIGIN = (1234, 70, -567)  # block column under the rendered camera
# pitch, yaw, fov, eye height, x, z (x and z inside the block under the camera)
CAMERA = np.array([48.0, 25.0, 70.0, 2.6, 0.3, 0.6])
FAKE_TEXTURE = np.random.default_rng(7).integers(60, 200, (16, 16)).astype(np.float32)


def fake_rotations(surface="grass", version="1.21.1"):
    # Other surfaces get unrelated noise, so they never match the rendered grass.
    seed = list(textures.SURFACES).index(surface)
    base = FAKE_TEXTURE if not seed else np.random.default_rng(seed).integers(
        60, 200, (16, 16)).astype(np.float32)
    return np.stack([np.rot90(base, -turns) for turns in range(4)])


def render(width=960, height=540):
    """Ray-cast a flat grass ground whose rotations follow the game's algorithm."""
    camera = Camera.from_params(CAMERA, width, height)
    right, up, forward = camera.basis()
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    ray = (forward + ((u + 0.5 - width / 2) / camera.focal)[..., None] * right
           - ((v + 0.5 - height / 2) / camera.focal)[..., None] * up)
    distance = np.where(ray[..., 1] < -1e-3, -camera.position[1] / ray[..., 1], np.nan)
    ground = camera.position + ray * distance[..., None]
    visible = np.isfinite(distance) & (np.linalg.norm(ground - camera.position, axis=-1) < 40)
    x = np.where(visible, ground[..., 0], 0.0)
    z = np.where(visible, ground[..., 2], 0.0)
    cell_x, cell_z = np.floor(x).astype(int), np.floor(z).astype(int)
    turns = {cell: rotation(ORIGIN[0] + cell[0], ORIGIN[1], ORIGIN[2] + cell[1])
             for cell in set(zip(cell_x.ravel().tolist(), cell_z.ravel().tolist()))}
    turn = np.vectorize(lambda a, b: turns[(a, b)])(cell_x, cell_z)
    templates = fake_rotations()
    colour = templates[turn, ((z - cell_z) * 16).astype(int), ((x - cell_x) * 16).astype(int)]
    gray = np.where(visible, colour, 230).astype(np.uint8)
    # a green picture, so that the grass mask accepts it
    return cv2.merge([(gray * 0.3).astype(np.uint8), gray, (gray * 0.5).astype(np.uint8)])


class RotationTest(unittest.TestCase):
    def test_matches_the_game(self):
        for x, y, z, turns in FROM_THE_GAME:
            self.assertEqual(rotation(x, y, z), turns, (x, y, z))


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = textures.rotations
        textures.rotations = fake_rotations
        cls.picture = render()

    @classmethod
    def tearDownClass(cls):
        textures.rotations = cls.original

    def check_position(self, reading, hit):
        position, _, _ = pipeline.camera_in_world(reading, hit)
        expected = (ORIGIN[0] + CAMERA[4], ORIGIN[1] + 1 + CAMERA[3], ORIGIN[2] + CAMERA[5])
        np.testing.assert_allclose(position, expected, atol=0.2)

    def test_automatic_calibration_and_search(self):
        reading = pipeline.read_image(self.picture)
        self.assertGreater(reading.quality, 0.9)
        self.assertAlmostEqual(reading.params[2], CAMERA[2], delta=1.0)
        self.assertGreater(len(reading.offsets), 24)
        x, y, z = ORIGIN
        if pipeline.CORE.exists():
            hits, _ = pipeline.search_cpu(reading, (x - 40, x + 40), (y - 3, y + 3),
                                          (z - 40, z + 40))
            self.check_position(reading, hits[0])
        if gpu.available():
            hits, *_ = gpu.search(reading.offsets, reading.penalties, [2000], [(62, 90)], exact=12,
                                  slack=20, rate=0.2)
            self.check_position(reading, hits[0])
        self.assertTrue(pipeline.CORE.exists() or gpu.available(), "no search backend")

    def test_manual_corners(self):
        camera = Camera.from_params(CAMERA, self.picture.shape[1], self.picture.shape[0])
        corners, _ = camera.project(np.array([(0, 0, 1), (1, 0, 1), (1, 0, 2), (0, 0, 2)], float))
        reading = pipeline.read_image(self.picture, corners=corners + 0.5)
        self.assertGreater(reading.quality, 0.9)


if __name__ == "__main__":
    unittest.main()
