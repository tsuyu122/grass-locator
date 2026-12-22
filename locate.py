"""Find where a Minecraft screenshot was taken (Java Edition 1.13 to 1.21.1).

    python locate.py screenshot.png
    python locate.py screenshot.png --version 1.20.1 --radius 30000 --y 60 90
    python locate.py screenshot.png --corners 1062,821 1238,701 1437,776 1298,980
"""
import argparse
import sys

import cv2
import numpy as np

from locator import gpu, pipeline, textures

RINGS = (2_000, 10_000, 30_000, 100_000)



def height_bands(group, version):
    """Ranges of the block's height, most common first. 1.18 lowered the world floor to -64."""
    deep = tuple(int(n) for n in version.split(".")[:2]) >= (1, 18)
    if group == "ground":
        return [(64, 95), (32, 63), (96, 140)]
    if group == "netherrack":
        return [(32, 63), (64, 95), (0, 31), (96, 127)]
    bands = [(32, 63), (64, 95), (0, 31), (96, 140)]
    return bands + [(-32, -1), (-64, -33)] if deep else bands


def say(message=""):
    print(message, flush=True)


def search_gpu(reading, rings, bands, space):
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
                                                  luts=reading.luts,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--version", default="1.21.1",
                        help="installed version to take textures from (default 1.21.1)")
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
    args = parser.parse_args()

    image = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        sys.exit(f"cannot open {args.image}")
    corners = None
    if args.corners:
        corners = [tuple(float(v) for v in c.split(",")) for c in args.corners]
    top, bottom = pipeline.window_crop(image)
    if (top, bottom) != (0, len(image)):
        say(f"cropped window borders: rows {top}..{bottom}")
        image = image[top:bottom]
        if corners:
            corners = [(x, y - top) for x, y in corners]
    say(f"picture {image.shape[1]}x{image.shape[0]}; calibrating the camera...")
    try:
        group = args.blocks or pipeline.guess_group(image)
        reading = pipeline.read_image(image, args.version, corners=corners, group=group,
                                      log=say if args.verbose else lambda *_: None)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"FAILED: {error}")
    pitch, _, fov, altitude, _, _ = reading.params
    say(f"camera: pitch {pitch:.1f}, FOV {fov:.1f}, eyes {altitude:.2f} blocks above the ground "
        f"(block match {reading.quality:.2f})")
    kinds = {name: reading.surfaces.count(name) for name in dict.fromkeys(reading.surfaces)}
    say(f"legible blocks: {len(reading.offsets)} "
        f"({', '.join(f'{n} {name}' for name, n in kinds.items())})")

    rings = [r for r in RINGS if r < args.radius] + [args.radius]
    bands = [tuple(args.y)] if args.y else height_bands(group, args.version)
    space = pipeline.candidates(args.radius, sum(b - a + 1 for a, b in bands))
    if pipeline.expected_false(reading, 0, space) > 0.01:
        sys.exit(f"FAILED: {len(reading.offsets)} blocks cannot single out one position in that "
                 "area. Use a picture with more clean ground, or narrow --radius and --y.")

    if args.cpu or not gpu.available():
        hits = search_cpu(reading, args.radius, bands)
    else:
        hits = search_gpu(reading, rings, bands, space)
    if not pipeline.confident(reading, hits, space):
        sys.exit("FAILED: no position explains the blocks well enough. It may be outside the "
                 "searched area, the game version may differ, or the picture was misread.")
    best = hits[0]
    position, yaw, pitch = pipeline.camera_in_world(reading, best)
    say()
    # F3 shows the feet. They are known if the eyes are a player's height above some block level.
    stances = [(name, height) for name, height in (("standing", 1.62), ("sneaking", 1.27))
               if abs(altitude - height - round(altitude - height)) < 0.05]
    say(f"FOUND: x = {position[0]:.1f}  z = {position[2]:.1f}, yaw {yaw:.1f}, pitch {pitch:.1f}")
    if stances:
        name, height = stances[0]
        say(f"       y = {position[1] - height:.1f} as F3 shows it ({name})")
    else:
        say(f"       eye height y = {position[1]:.1f} (not a standing player: flying or spectator)")
    say(f"block under the camera: {best['x']} {best['y']} {best['z']}")
    say(f"wrong positions expected to fit this well: "
        f"{pipeline.expected_false(reading, best['penalty'], space):.1e}")


if __name__ == "__main__":
    main()
