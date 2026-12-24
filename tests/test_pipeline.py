"""Tests that need neither Minecraft nor its textures: the ground is rendered here.

    python -m unittest discover tests
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locator import cli, gpu, pipeline, textures  # noqa: E402
from locator.camera import Camera  # noqa: E402
from locator.rotation import rotation, variant  # noqa: E402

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


def fake_top(surface="grass", version="1.21.1"):
    # Every other surface gets unrelated noise, so it never matches the rendered ground.
    seed = list(textures.SURFACES).index(surface)
    return FAKE_TEXTURE if not seed else np.random.default_rng(seed).integers(
        60, 200, (16, 16)).astype(np.float32)


def render(surface="grass", colour_of=(0.3, 1.0, 0.5), width=960, height=540,
           version="1.21.1"):
    """Ray-cast a flat ground of one block following the game's algorithm."""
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
    spec = textures.SURFACES[surface]
    shown = {cell: textures.lut(surface, version)[variant(
                 ORIGIN[0] + cell[0], ORIGIN[1], ORIGIN[2] + cell[1],
                 textures.is_modern(version))]
             for cell in set(zip(cell_x.ravel().tolist(), cell_z.ravel().tolist()))}
    k = np.vectorize(lambda a, b: shown[(a, b)])(cell_x, cell_z)
    pictures = np.stack([textures.oriented(fake_top(surface), code) for code in spec.orientations])
    colour = pictures[k, ((z - cell_z) * 16).astype(int), ((x - cell_x) * 16).astype(int)]
    gray = np.where(visible, colour, 230).astype(np.uint8)
    # tinted so that the colour masks accept it (green grass, grey stone, red netherrack)
    return cv2.merge([(gray * share).astype(np.uint8) for share in colour_of])


class RotationTest(unittest.TestCase):
    def test_matches_the_game(self):
        for x, y, z, turns in FROM_THE_GAME:
            self.assertEqual(rotation(x, y, z), turns, (x, y, z))


@unittest.skipUnless(os.environ.get("GRASS_OPENCL_ANY"), "set by the OpenCL job in CI")
class OpenCLTest(unittest.TestCase):
    def test_kernels_build(self):
        for modern in (False, True):
            device = gpu._device(modern)[0]  # raises with the compiler's message
        print(f"\nOpenCL device: {device.name} on {device.platform.name}", file=sys.stderr)


class VersionTest(unittest.TestCase):
    def test_version_names(self):
        self.assertEqual(textures.version_key("1.21.1"), (1, 21, 1))
        self.assertEqual(textures.version_key("1.20.1-forge-47.4.28"), ())
        self.assertLess(textures.version_key("1.9"), textures.version_key("1.13"))

    def test_bedrock_looks_at_the_floor_first(self):
        self.assertEqual(cli.height_bands("stone", "1.21.1", ["bedrock"] * 20)[0], (-64, -60))
        self.assertEqual(cli.height_bands("stone", "1.16.5", ["bedrock"] * 20)[0], (0, 4))


class InputTest(unittest.TestCase):
    def test_nonsense_values_are_refused(self):
        for extra in (["--y", "80", "62"], ["--radius", "-5"], ["--radius", "0"],
                      ["--corners", "1,2", "3,4", "5,6", "7"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    cli.parse(["shot.png", *extra])
                self.assertEqual(caught.exception.code, 2)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = textures.top
        textures.top = fake_top
        cls.picture = render()

    @classmethod
    def tearDownClass(cls):
        textures.top = cls.original

    def check_search(self, reading):
        x, y, z = ORIGIN
        if pipeline.CORE.exists():
            hits, _ = pipeline.search_cpu(reading, (x - 40, x + 40), (y - 3, y + 3),
                                          (z - 40, z + 40))
            self.check_position(reading, hits[0])
        if gpu.available():
            hits, *_ = gpu.search(reading.offsets, reading.penalties, [2000], [(62, 90)], exact=12,
                                  slack=20, rate=0.2, luts=reading.luts,
                                  modern=reading.modern)
            self.check_position(reading, hits[0])
        self.assertTrue(pipeline.CORE.exists() or gpu.available(), "no search backend")

    def check_position(self, reading, hit):
        position, _, _ = pipeline.camera_in_world(reading, hit)
        expected = (ORIGIN[0] + CAMERA[4], ORIGIN[1] + 1 + CAMERA[3], ORIGIN[2] + CAMERA[5])
        # The block has to be right; the estimate inside it moves a little with the library
        # versions (0.21 of a block was seen on Linux with newer ones).
        np.testing.assert_allclose(position, expected, atol=0.25)
        self.assertGreater(pipeline.agreement(reading, hit), 0.95)
        # a position one block off must not pass for an exact answer
        self.assertLess(pipeline.agreement(reading, dict(hit, x=hit["x"] + 1)), 0.6)

    def test_automatic_calibration_and_search(self):
        reading = pipeline.read_image(self.picture)
        self.assertGreater(reading.quality, 0.9)
        self.assertAlmostEqual(reading.params[2], CAMERA[2], delta=1.0)
        self.assertGreater(len(reading.offsets), 24)
        self.check_search(reading)

    def test_mirrored_blocks(self):
        reading = pipeline.read_image(render("stone", (0.95, 0.97, 1.0)))
        self.assertEqual(set(reading.surfaces), {"stone"})
        self.check_search(reading)

    def test_netherrack(self):
        reading = pipeline.read_image(render("netherrack", (0.35, 0.35, 1.0)))
        self.assertEqual(set(reading.surfaces), {"netherrack"})
        self.check_search(reading)

    def test_1_21_2_variant_pick(self):
        for surface, colour in (("grass", (0.3, 1.0, 0.5)), ("netherrack", (0.35, 0.35, 1.0))):
            picture = render(surface, colour, version="1.21.4")
            reading = pipeline.read_image(picture, "1.21.4")
            self.assertTrue(reading.modern)
            self.check_search(reading)

    def test_a_wrong_version_is_found_with_the_other_algorithm(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.png"
            cv2.imwrite(str(path), render(version="1.21.4"))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                cli.main([str(path), "--version", "1.21.1", "--radius", "1500",
                          "--y", str(ORIGIN[1]), str(ORIGIN[1])])
        self.assertIn("trying the block algorithm", output.getvalue())
        self.assertIn(f"block under the camera: {ORIGIN[0]} {ORIGIN[1]} {ORIGIN[2]}",
                      output.getvalue())

    def test_manual_corners(self):
        camera = Camera.from_params(CAMERA, self.picture.shape[1], self.picture.shape[0])
        corners, _ = camera.project(np.array([(0, 0, 1), (1, 0, 1), (1, 0, 2), (0, 0, 2)], float))
        reading = pipeline.read_image(self.picture, corners=corners + 0.5)
        self.assertGreater(reading.quality, 0.9)


if __name__ == "__main__":
    unittest.main()
