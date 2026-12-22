"""Search speed on a perfect 64-block pattern, table pass against exact pass, with a check that
both find it at every orientation and across height bands.

    python tools/bench.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator import gpu  # noqa: E402
from locator.rotation import rotation  # noqa: E402


def pattern(origin, turns, levels=False):
    """What a reader turned `turns` x 90 degrees from the world would report at `origin`."""
    offsets, penalties = [], []
    for n in range(64):
        x, z = n % 8 - 4, n // 8 - 4
        level = -1 if levels and n % 3 == 0 else 0
        wx, wz = x, z
        for _ in range(turns):
            wx, wz = -wz, wx
        seen = (rotation(origin[0] + wx, origin[1] + level, origin[2] + wz) - turns) % 4
        offsets.append((x, z, level))
        penalties.append([[0 if (k - t) % 4 == seen else 20 for k in range(4)] for t in range(4)])
    return np.array(offsets), np.array(penalties)


def run(offsets, penalties, table, radius, band, center):
    gpu.FILTER_MINIMUM = 12 if table else 10 ** 6
    return gpu.search(offsets, penalties, [radius], [band], slack=20, rate=0.2, exact=12,
                      center=center)


def main():
    print("GPU:", gpu.device_name())
    for turns, y, levels in [(0, 64, False), (1, -37, False), (2, 95, True), (3, 201, True)]:
        origin = (-48213, y, 7719)
        offsets, penalties = pattern(origin, turns, levels)
        for table in (False, True):
            hits, under, _, _ = run(offsets, penalties, table, 700, (y - 40, y + 25),
                                    (origin[0] + 311, origin[2] - 202))
            best = hits[0] if hits else {}
            ok = under == 1 and (best.get("x"), best.get("y"), best.get("z"),
                                 best.get("turns")) == (*origin, turns)
            print(f"  turns {turns} y {y:4} table={table!s:5}: {'ok' if ok else 'FAILED'}")
    offsets, penalties = pattern((5, 70, 5), 0)
    for table, radius in ((False, 6_000), (True, 30_000)):
        for band in [(62, 90), (64, 95), (-64, 319)]:
            _, _, tested, seconds = run(offsets, penalties, table, radius, band, (500_000, 500_000))
            print(f"table={table!s:5} y {band[0]:4}..{band[1]:3}: {tested / seconds / 1e9:7.1f} "
                  "billion candidates/s")


if __name__ == "__main__":
    main()