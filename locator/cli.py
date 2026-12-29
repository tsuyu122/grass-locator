"""Find where a Minecraft screenshot was taken (Java Edition 1.13 onwards).

    grass-locator screenshot.png
    grass-locator screenshot.png --version 1.20.1 --radius 30000 --y 60 90
    grass-locator screenshot.png --corners 1062,821 1238,701 1437,776 1298,980

`python locate.py` does the same from a clone of the repository.
"""
import argparse
import dataclasses
import sys

import cv2
import numpy as np

from . import gpu, pipeline, textures

RINGS = (2_000, 10_000, 30_000, 100_000)
AGREEMENT = 0.75        # share of the read blocks a position must explain to be called exact
EXIT_APPROXIMATE = 2


def say(message=""):
    print(message, flush=True)


def height_bands(group, version, surfaces=()):
    """Ranges of the block's height, most likely first. 1.18 lowered the world floor to -64."""
    deep = textures.version_key(version) >= (1, 18)
    if group == "ground":
        return [(64, 95), (32, 63), (96, 140)]
    if group == "netherrack":
        return [(32, 63), (64, 95), (0, 31), (96, 127)]
    bands = [(32, 63), (64, 95), (0, 31), (96, 140)]
    if deep:
        bands += [(-32, -1), (-64, -33)]
    if surfaces and list(surfaces).count("bedrock") > 0.8 * len(surfaces):
        # bedrock is only natural in the few layers at the bottom of the world
        bands = [(-64, -60) if deep else (0, 4)] + bands
    return bands


def search_gpu(reading, rings, bands, space, center=(0, 0)):
    """Exact pass first (fastest), then passes that tolerate more reading mistakes."""
    def stop(hit):
        return pipeline.expected_false(reading, hit["penalty"], space) < 1e-3

    def progress(radius, band, tested, seconds):
        say(f"   radius {radius}, y {band[0]}..{band[1]}: {tested / 1e9:.0f} billion positions "
            f"in {seconds:.0f} s")

    near = [r for r in rings if r <= 10_000] or rings[:1]
    passes = [("exact", dict(slack=20, rate=0.2, exact=12), rings),
              ("tolerant", dict(slack=40, rate=0.25), near),
              ("very tolerant", dict(slack=80, rate=0.35), near)]
    hits = []
    for name, settings, radii in passes:
        say(f"{name} search on {gpu.device_name()}...")
        hits, under, tested, seconds = gpu.search(reading.offsets, reading.penalties, radii, bands,
                                                  stop=stop, progress=progress, **settings,
                                                  luts=reading.luts, modern=reading.modern,
                                                  center=center,
                                                  enough=lambda found: pipeline.confident(
                                                      reading, found, space))
        say(f"   {tested / 1e9:.1f} billion positions in {seconds:.1f} s, {under} candidates")
        if pipeline.confident(reading, hits, space):
            break
    return hits


def search_cpu(reading, radius, bands):
    say("searching on the CPU (much slower than a GPU)...")
    hits = []
    for low, high in bands:
        found, _ = pipeline.search_cpu(reading, (-radius, radius), (low, high), (-radius, radius))
        hits = sorted(hits + found, key=lambda h: h["penalty"])[:3]
    return hits


def other_algorithm(reading):
    """The same reading under the variant pick on the other side of 1.21.2."""
    return dataclasses.replace(reading, version="1.21.1" if reading.modern else "1.21.2")


def locate(reading, args, group):
    """(hits, space) under the reading's version."""
    rings = [r for r in RINGS if r < args.radius] + [args.radius]
    bands = [tuple(args.y)] if args.y else height_bands(group, reading.version, reading.surfaces)
    space = pipeline.candidates(args.radius, sum(b - a + 1 for a, b in bands))
    if pipeline.expected_false(reading, 0, space) > 0.01:
        sys.exit(f"FAILED: {too_few_blocks(reading)}")
    problem = None if args.cpu else gpu.problem()
    if problem:
        say(problem)
    if args.cpu or problem:
        return search_cpu(reading, args.radius, bands), space
    return search_gpu(reading, rings, bands, space), space


def check(parser, args):
    """Reject values that would make the search meaningless."""
    if args.radius < 1 or args.radius > 30_000_000:
        parser.error("--radius must be between 1 and 30000000")
    if args.y and not -64 <= args.y[0] <= args.y[1] <= 319:
        parser.error("--y needs MIN <= MAX, both between -64 and 319")
    if args.corners:
        try:
            args.corners = [tuple(float(v) for v in c.split(",")) for c in args.corners]
        except ValueError:
            args.corners = [()]
        if any(len(c) != 2 for c in args.corners):
            parser.error("--corners needs four points written as X,Y")


def too_few_blocks(reading):
    """Why a reading cannot single out a position, in words the user can act on."""
    lines = [f"only {len(reading.offsets)} blocks could be read, not enough to single out one "
             "position."]
    if reading.quality < 0.6:
        lines.append(f"The block grid did not line up (match {reading.quality:.2f}). Common "
                     "causes: plants or mobs covering the ground, ground too far away, a tiny or "
                     "blurry picture, shaders, a resource pack, or the wrong --version.")
    else:
        lines.append("The camera was found, so the picture just shows too little clean ground.")
    lines.append("Try a picture that looks down at more uncovered blocks, or narrow the search "
                 "with --radius and --y.")
    return " ".join(lines)


def load_image(path):
    try:
        data = np.fromfile(path, np.uint8)
    except OSError as error:
        sys.exit(f"FAILED: cannot read {path} ({error.strerror or error}). Check the path to the "
                 "screenshot.")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        sys.exit(f"FAILED: {path} is not a picture I can open (use PNG, JPEG or WebP)")
    return image


def parse(argv):
    parser = argparse.ArgumentParser(prog="grass-locator", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--version",
                        help="installed game version the screenshot is from (default: 1.21.1, or "
                             "the newest supported one you have)")
    parser.add_argument("--radius", type=int, default=100_000, help="search |x|,|z| <= radius")
    parser.add_argument("--y", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="height of the ground block, if you know it")
    parser.add_argument("--corners", nargs=4, metavar="X,Y",
                        help="skip auto calibration: the four image corners of one grass block "
                             "top, in order around it")
    parser.add_argument("--blocks", choices=textures.GROUPS,
                        help="what the ground is made of (default: guessed from the colours); "
                             "netherrack coordinates are Nether coordinates")
    parser.add_argument("--cpu", action="store_true", help="search on the CPU")
    parser.add_argument("--verbose", action="store_true", help="show each calibration attempt")
    args = parser.parse_args(argv)
    check(parser, args)
    return args


def main(argv=None):
    args = parse(argv)
    image = load_image(args.image)
    corners = args.corners
    top, bottom = pipeline.window_crop(image)
    if (top, bottom) != (0, len(image)):
        say(f"cropped window borders: rows {top}..{bottom}")
        image = image[top:bottom]
        if corners:
            corners = [(x, y - top) for x, y in corners]
    try:
        version = args.version or textures.default_version()
        say(f"picture {image.shape[1]}x{image.shape[0]}, textures from {version}; "
            "calibrating the camera...")
        group = args.blocks or pipeline.guess_group(image)
        reading = pipeline.read_image(image, version, corners=corners, group=group,
                                      log=say if args.verbose else lambda *_: None)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"FAILED: {error}")
    pitch, _, fov, altitude, _, _ = reading.params
    say(f"camera: pitch {pitch:.1f}, FOV {fov:.1f}, eyes {altitude:.2f} blocks above the ground "
        f"(block match {reading.quality:.2f})")
    kinds = {name: reading.surfaces.count(name) for name in dict.fromkeys(reading.surfaces)}
    say(f"legible blocks: {len(reading.offsets)} "
        f"({', '.join(f'{n} {name}' for name, n in kinds.items())})")

    hits, space = locate(reading, args, group)
    if not pipeline.confident(reading, hits, space):
        # a wrong --version looks exactly like a position that is not there
        swapped = other_algorithm(reading)
        side = "1.21.2 or newer" if swapped.modern else "older than 1.21.2"
        say(f"nothing with {version}; trying the block algorithm of versions {side}...")
        hits, space = locate(swapped, args, group)
        if not pipeline.confident(swapped, hits, space):
            sys.exit("FAILED: no position explains the blocks well enough, with either block "
                     "algorithm. Either it is outside the searched area (|x|, |z| <= "
                     f"{args.radius}, see --radius and --y), a resource pack is in use, or the "
                     "picture was misread.")
        say(f"the screenshot is from a version {side}, not from {version}")
        reading = swapped
    best = hits[0]
    position, yaw, pitch = pipeline.camera_in_world(reading, best)
    share = pipeline.agreement(reading, best)
    exact = share >= AGREEMENT
    say()
    # F3 shows the feet. They are known if the eyes are a player's height above some block level.
    stances = [(name, height) for name, height in (("standing", 1.62), ("sneaking", 1.27))
               if abs(altitude - height - round(altitude - height)) < 0.05]
    say(f"{'FOUND' if exact else 'APPROXIMATE'}: x = {position[0]:.1f}  z = {position[2]:.1f}, "
        f"yaw {yaw:.1f}, pitch {pitch:.1f}")
    if stances:
        name, height = stances[0]
        say(f"       y = {position[1] - height:.1f} as F3 shows it ({name})")
    else:
        say(f"       eye height y = {position[1]:.1f} (not a standing player: flying or spectator)")
    say(f"block under the camera: {best['x']} {best['y']} {best['z']}")
    say(f"blocks that agree with this position: {share:.0%}; wrong positions expected to fit this "
        f"well: {pipeline.expected_false(reading, best['penalty'], space):.1e}")
    if not exact:
        say("The camera estimate is rough, so the coordinates may be off by a few blocks. "
            "A sharper picture with more ground, or --corners, will fix it.")
        sys.exit(EXIT_APPROXIMATE)


if __name__ == "__main__":
    main()
