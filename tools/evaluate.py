"""Run the whole pipeline on a folder of screenshots with ground truth.

    python tools/evaluate.py data/test [--window 5000] [--jpeg 85] [--workers 4] [--only player]

Calibration and reading run in parallel on the CPU; each search then covers the full default
area (+-100 000 blocks) on the GPU, exactly as locate.py does.

--window N is much faster: it only searches +-N blocks around a point drawn at random near the
true position. The bar for calling a position unique stays that of the full area.
"""
import argparse
import contextlib
import io
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator import cli, pipeline, textures, truth  # noqa: E402


def block_accuracy(reading, data):
    """(correct, total) observations, after aligning the reader frame with the world."""
    _, yaw, _, altitude, cx, cz = reading.params
    turns = round((data["yaw"] - yaw) / 90) % 4
    rx, rz = pipeline.rotate(cx, cz, turns)
    tx, tz = data["camera"][0] - rx, data["camera"][2] - rz
    ground = int(round(data["camera"][1] - altitude)) - 1
    right = total = 0
    for (dx, dz, level), penalties, surface in zip(reading.offsets, reading.penalties,
                                                   reading.surfaces):
        x, z = reading.reference + (dx, dz)
        wx, wz = pipeline.rotate(x + 0.5, z + 0.5, turns)
        key = (int(np.floor(wx + tx)), ground + int(level), int(np.floor(wz + tz)))
        total += 1
        k = int(np.argmin(penalties[turns]))
        right += (data["rotations"].get(key) == textures.SURFACES[surface].orientations[k]
                  and data["surfaces"][key] == surface)
    return right, total


def read_one(task):
    path, jpeg = task
    cv2.setNumThreads(1)
    image = cv2.imread(str(Path(path).with_suffix(".png")))
    if jpeg:
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], 1)
    data = truth.load(path)
    start = time.time()
    try:
        reading = pipeline.read_image(image, data["version"])
    except ValueError as error:
        reading = str(error)
    return reading, time.time() - start


def locate_one(path, reading, window=None):
    data = truth.load(path)
    result = {"name": Path(path).stem, "outcome": "refused", "blocks": 0, "right": 0}
    if isinstance(reading, str):
        return dict(result, why=reading)
    pitch, _, fov, _, _, _ = reading.params
    result.update(blocks=len(reading.offsets), quality=reading.quality,
                  pitch_error=abs(pitch - data["pitch"]), fov_error=abs(fov - data["fov"]))
    result["right"], _ = block_accuracy(reading, data)
    group = next(g for g, names in textures.GROUPS.items() if reading.surfaces[:1] == [] or
                 reading.surfaces[0] in names)
    bands = cli.height_bands(group, data["version"], reading.surfaces)
    space = pipeline.candidates(100_000, sum(b - a + 1 for a, b in bands))
    if pipeline.expected_false(reading, 0, space) > 0.01:
        return dict(result, why="too few blocks for a unique answer")
    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        rings, center = list(cli.RINGS), (0, 0)
        if window:
            offset = random.Random(Path(path).stem)
            rings = [window]
            center = tuple(int(data["camera"][axis]) + offset.randint(-window // 2, window // 2)
                           for axis in (0, 2))
        hits = cli.search_gpu(reading, rings, bands, space, center)
    result["search_seconds"] = time.time() - start
    if not pipeline.confident(reading, hits, space):
        return dict(result, why="no confident position")
    position, _, _ = pipeline.camera_in_world(reading, hits[0])
    error = float(np.max(np.abs(np.subtract(position, data["camera"]))))
    result["agreement"] = pipeline.agreement(reading, hits[0])
    if result["agreement"] < cli.AGREEMENT:
        return dict(result, outcome="approx", error=error)
    return dict(result, outcome="correct" if error < 0.6 else "WRONG", error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--window", type=int, help="search only +-N blocks around the answer")
    parser.add_argument("--jpeg", type=int, help="recompress each picture as JPEG first")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="", help="only pictures whose name starts with this")
    args = parser.parse_args()

    paths = sorted(str(p) for p in Path(args.folder).glob("*.json") if p.stem.startswith(args.only))
    suffix = (f"-jpeg{args.jpeg}" if args.jpeg else "") + (f"-{args.only}" if args.only else "")
    suffix += f"-window" if args.window else ""
    output = ROOT / "data" / f"result-{Path(args.folder).name}{suffix}.json"
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for path, (reading, seconds) in zip(paths, pool.map(read_one, [(p, args.jpeg) for p in paths])):
            r = dict(locate_one(path, reading, args.window), read_seconds=seconds)
            results.append(r)
            output.write_text(json.dumps(results))
            print(f"{r['name']:20} {r['outcome']:8} blocks {r['blocks']:3} right {r['right']:3}  "
                  f"calibrate {seconds:4.0f} s  search {r.get('search_seconds', 0):4.0f} s  "
                  f"{r.get('why', '')}", flush=True)

    groups = defaultdict(list)
    for r in results:
        groups[r["name"].rsplit("-", 1)[0]].append(r)
    print("\ncondition           correct  refused  approx  WRONG")
    for name, rows in list(groups.items()) + [("TOTAL", results)]:
        counts = [sum(r["outcome"] == o for r in rows) for o in ("correct", "refused", "approx", "WRONG")]
        print(f"{name:19} {counts[0]:4}/{len(rows):<3} {counts[1]:6} {counts[2]:7} {counts[3]:6}")


if __name__ == "__main__":
    main()