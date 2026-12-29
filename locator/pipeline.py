"""Picture -> block observations -> world search."""
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import calibrate, read, textures
from .camera import Camera
from .rotation import variant

ROOT = Path(__file__).resolve().parent.parent
# the CPU search: built inside a clone, or pointed to by GRASS_CORE for an installed package
CORE = Path(os.environ.get("GRASS_CORE") or ROOT / "core" / "target" / "release" / "grass-core.exe")
if not CORE.exists():
    CORE = CORE.with_suffix("")

PENALTY_SCALE = 20     # penalty points per unit of correlation
MIN_CORRELATION = 0.3  # below this the block is covered, is something else or is unreadable
MIN_MARGIN = 0.2       # lead of the best appearance over the second best
MAX_BLOCKS = 64
LEVELS = (-2, -1, 0, 1, 2)  # block heights read, relative to the calibration plane

@dataclass
class Reading:
    params: np.ndarray      # camera: pitch, yaw, fov, eye height, x, z (reader frame)
    quality: float          # block match of the calibration
    offsets: np.ndarray     # (n, 3): x, z, level relative to the reference block, best first
    penalties: np.ndarray   # (n, 4, 4): block, turns from reader frame to world, appearance
    surfaces: list          # surface name of each observation
    reference: np.ndarray   # block column under the camera; the search returns its position
    version: str = "1.21.1"

    @property
    def modern(self):
        return textures.is_modern(self.version)

    @property
    def luts(self):
        return np.array([textures.packed_lut(s, self.version) for s in self.surfaces], np.uint32)


def grass_mask(bgr):
    """Pixels with a grass-like hue in any biome (yellowish savanna to bluish forest)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 0] >= 18) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 20))
    return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def block_mask(bgr, group):
    """Pixels whose colour could belong to a block of the group."""
    if group == "ground":
        return grass_mask(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if group == "netherrack":
        mask = ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 8)
    else:
        mask = (hsv[..., 1] <= 60) & (hsv[..., 2] >= 8)
    return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def guess_group(bgr):
    """Which group of blocks fills most of the lower half, judging by colour."""
    lower = bgr[len(bgr) // 2:]
    share = {group: block_mask(lower, group).mean() for group in textures.GROUPS}
    if share["ground"] >= 0.25:
        return "ground"
    return max(share, key=share.get)


def window_crop(bgr):
    """(top, bottom) rows of the game viewport in a desktop screenshot of a windowed game.

    A title bar or task bar is a mostly one-coloured strip separated from the game by an edge
    across the whole width. A bare game screenshot comes back unchanged.
    """
    height = len(bgr)
    pixels = bgr.astype(np.int16)

    def is_bar(strip):
        median = np.median(strip.reshape(-1, 3), axis=0)
        return (np.abs(strip - median).sum(axis=-1) < 30).mean() > 0.6

    def is_edge(row):  # between row - 1 and row
        return (np.abs(pixels[row] - pixels[row - 1]).sum(axis=-1) > 25).mean() > 0.85

    top, bottom = 0, height
    for row in range(int(height * 0.06), 7, -1):
        if is_edge(row) and is_bar(pixels[:row - 1]):
            top = row
            break
    for row in range(int(height * 0.92), height - 12):
        if is_edge(row) and is_bar(pixels[row + 1:]):
            bottom = row
            break
    return top, bottom


def observe(gray, params, version="1.21.1", group="ground"):
    """All legible block tops: list of (cell x, cell z, level, penalties (4, 4), surface)."""
    height, width = gray.shape
    camera = Camera.from_params(params, width, height)
    gray = read.as_float(gray)
    planes = {}  # surfaces drawn at the same height are read together
    for surface in textures.present(group, version):
        planes.setdefault(textures.SURFACES[surface].drop, []).append(surface)
    best = {}
    for drop, surfaces in planes.items():
        pictures = [textures.appearances(s, version) for s in surfaces]
        templates = np.concatenate([p[0] for p in pictures])
        ends = np.cumsum([len(p[0]) for p in pictures])
        for level in LEVELS:
            plane = level - drop
            if plane >= camera.position[1] - 0.2:
                continue
            for reader in (read.read_blocks, read.read_cut_blocks):
                cells, corr = reader(gray, camera, plane, templates, max_distance=24)
                for cell, row in zip(cells, corr):
                    for surface, (_, index), end in zip(surfaces, pictures, ends):
                        part = row[end - (index.max() + 1):end]
                        ordered = np.sort(part)
                        margin = ordered[-1] - ordered[-2]
                        if ordered[-1] < MIN_CORRELATION or margin < MIN_MARGIN:
                            continue
                        key = (int(cell[0]), int(cell[1]), level)
                        if key not in best or margin > best[key][0]:
                            penalties = np.rint(PENALTY_SCALE * (ordered[-1] - part[index]))
                            best[key] = (margin, penalties.astype(int), surface)
    ranked = sorted(best.items(), key=lambda item: -item[1][0])[:MAX_BLOCKS]
    return [(x, z, level, penalties, surface) for (x, z, level), (_, penalties, surface) in ranked]


def read_image(bgr, version="1.21.1", params=None, corners=None, log=lambda *_: None,
               group=None):
    """Calibrate the camera (unless given) and read every legible block.

    group is one of textures.GROUPS; by default it is guessed from the colours.
    """
    group = group or guess_group(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    templates = textures.calibration_templates(group, version)
    if corners is not None:
        params, quality = calibrate.camera_from_corners(gray, corners, templates)
    elif params is None:
        mask = block_mask(bgr, group)
        if mask[mask.shape[0] // 2:].mean() < 0.1:
            raise ValueError(f"almost no {group} blocks in the lower half of the picture")
        params, quality = calibrate.estimate_camera(gray, templates, mask, log)
    else:
        quality = 1.0
    blocks = observe(gray, params, version, group)
    reference = np.floor(params[[4, 5]]).astype(int)
    offsets = np.array([(x - reference[0], z - reference[1], level)
                        for x, z, level, _, _ in blocks], int).reshape(-1, 3)
    penalties = np.array([p for _, _, _, p, _ in blocks], int).reshape(-1, 4, 4)
    return Reading(np.asarray(params), quality, offsets, penalties,
                   [surface for *_, surface in blocks], reference, version)


def search_cpu(reading, x, y, z, core=CORE, top=3):
    """CPU search over inclusive ranges. Returns (hits, how many positions were under the limit)."""
    if not Path(core).exists():
        configured = os.environ.get("GRASS_CORE")
        where = (f"GRASS_CORE is {configured}, but there is no program there." if configured
                 else "The CPU search program is not built.")
        raise SystemExit(f"FAILED: {where} From a clone of the repository run: cargo build "
                         "--release --manifest-path core/Cargo.toml, then set GRASS_CORE to "
                         "core/target/release/grass-core (.exe on Windows) if grass-locator is "
                         "installed elsewhere.")
    lines = [f"{dx} {dy} {dz} {lut} " + " ".join(map(str, p.ravel()))
             for (dx, dz, dy), lut, p in zip(reading.offsets, reading.luts, reading.penalties)]
    limit = int(0.35 * reading.penalties.mean(axis=2).min(axis=1).sum())
    with tempfile.TemporaryDirectory() as folder:
        observations = Path(folder) / "obs.txt"
        observations.write_text("\n".join(lines))
        output = subprocess.run(
            [str(core), "search", str(observations), "--x", str(x[0]), str(x[1]),
             "--y", str(y[0]), str(y[1]), "--z", str(z[0]), str(z[1]),
             "--limit", str(limit), "--top", str(top)] + (["--modern"] if reading.modern else []),
            capture_output=True, text=True, check=True).stdout.split("\n")
    hits, count = [], 0
    for line in output:
        parts = line.split()
        if parts and parts[0] == "hit":
            hits.append(dict(zip(("penalty", "x", "y", "z", "turns"), map(int, parts[1:]))))
        elif parts and parts[0] == "under_limit":
            count = int(parts[1])
    return hits, count

def candidates(radius, heights):
    """Number of position + orientation combinations in a radius and a number of heights."""
    return (2 * radius + 1) ** 2 * heights * 4


DEFAULT_SPACE = candidates(100_000, 111)


def chance_by_luck(reading, penalty):
    """Probability that a wrong position (random rotations) scores a penalty <= penalty."""
    total = 0.0
    for turn in range(4):
        distribution = np.ones(1)
        for row in reading.penalties[:, turn]:
            step = np.zeros(int(row.max()) + 1)
            for value in row:
                step[value] += 0.25
            # only the tail up to `penalty` matters, so the distribution can be truncated
            distribution = np.convolve(distribution, step)[:penalty + 1]
        total += float(distribution.sum())
    return total / 4


def expected_false(reading, penalty, space=DEFAULT_SPACE):
    """How many wrong positions would look this good by pure chance."""
    return chance_by_luck(reading, penalty) * space


def confident(reading, hits, space=DEFAULT_SPACE):
    """Answer only if another position explaining the blocks this well by chance is unlikely."""
    if not hits or expected_false(reading, hits[0]["penalty"], space) > 0.01:
        return False
    return len(hits) < 2 or expected_false(reading, hits[1]["penalty"], space) > 0.01


def rotate(x, z, turns):
    for _ in range(turns % 4):
        x, z = -z, x
    return x, z


def agreement(reading, hit):
    """Share of the read blocks that look exactly as they should at this position.

    A slightly wrong camera can still lead the search to the right neighbourhood while many
    blocks disagree; this tells such an answer apart from an exact one.
    """
    agree = 0
    for (dx, dz, level), penalties, surface in zip(reading.offsets, reading.penalties,
                                                   reading.surfaces):
        wx, wz = rotate(int(dx), int(dz), hit["turns"])
        number = variant(hit["x"] + wx, hit["y"] + int(level), hit["z"] + wz, reading.modern)
        agree += penalties[hit["turns"], textures.lut(surface, reading.version)[number]] == 0
    return float(agree / max(len(reading.offsets), 1))


def camera_in_world(reading, hit):
    """Eye position, yaw and pitch in the world for a search hit."""
    pitch, yaw, _, altitude, cx, cz = reading.params
    center = reading.reference + 0.5
    dx, dz = rotate(cx - center[0], cz - center[1], hit["turns"])
    position = (hit["x"] + 0.5 + dx, hit["y"] + 1 + altitude, hit["z"] + 0.5 + dz)
    return position, (yaw + 90 * hit["turns"] + 180) % 360 - 180, pitch
