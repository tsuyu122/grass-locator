"""OpenCL search, spiralling out from the origin in rings, with early stop."""
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyopencl as cl

CAPACITY = 4096
FILTER_BLOCKS = 16    # most blocks the table pass requires to have the right parity
FILTER_MINIMUM = 12   # with fewer blocks on one level the exact pass is used instead


@lru_cache(maxsize=1)
def _device():
    devices = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
    if not devices:
        raise RuntimeError("no OpenCL GPU")
    device = max(devices, key=lambda d: d.max_compute_units)
    context = cl.Context([device])
    source = (Path(__file__).parent / "search.cl").read_text(encoding="utf-8")
    program = cl.Program(context, source).build()
    kernels = {name: cl.Kernel(program, name) for name in ("search", "exact", "parity", "match")}
    return device, context, cl.CommandQueue(context), kernels


def available():
    try:
        _device()
        return True
    except Exception:  # no driver, no GPU or a kernel that does not build
        return False


def device_name():
    return _device()[0].name


def _tables(offsets, penalties, slack, rate):
    """Offsets (n, 3: x, z, level) and penalties (n, 4) -> tables for the four orientations."""
    count = len(offsets)
    rotated = np.zeros((4, count, 4), np.int32)
    packed = np.zeros((4, count), np.uint32)
    current = offsets[:, :2].copy()
    rotated[:, :, 2] = offsets[:, 2]
    for turn in range(4):
        rotated[turn, :, :2] = current
        current = np.stack([-current[:, 1], current[:, 0]], axis=1)
        for r in range(4):
            packed[turn] |= (np.minimum(penalties[:, r], 255).astype(np.uint32)
                             << (8 * ((r + turn) % 4)))
    mean = penalties.mean(axis=1)
    bounds = np.minimum(int(0.35 * mean.sum()), slack + rate * np.cumsum(mean)).astype(np.int32)
    return rotated.reshape(-1, 4), packed.reshape(-1), bounds


class Searcher:
    """One set of observations loaded on the GPU.

    slack and rate set how early a candidate is dropped: after i blocks its penalty must stay
    under slack + rate * (average penalty of those i blocks). With exact > 0 the first `exact`
    blocks must match without any error, which is far faster: if at least FILTER_MINIMUM blocks
    lie on one level the table pass is used (no parity error allowed on them), otherwise the
    exact pass.
    """

    def __init__(self, offsets, penalties, slack=80, rate=0.35, exact=0):
        _, self.context, self.queue, kernels = _device()
        offsets = np.array(offsets, np.int32)
        self.count = len(offsets)
        self.exact = min(exact, self.count)
        levels, per_level = np.unique(offsets[:, 2], return_counts=True)
        level = levels[np.argmax(per_level)]
        self.table = bool(self.exact) and per_level.max() >= FILTER_MINIMUM
        # The exact and table kernels need a block at (0, 0, 0); hits are moved back afterwards.
        anchor = int(np.argmax(offsets[:, 2] == level)) if self.table else 0
        self.shift = offsets[anchor].copy() if self.exact else np.zeros(3, np.int32)
        tables = list(_tables(offsets - self.shift, penalties, slack, rate))
        read_only = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
        self.kernels = kernels
        if self.table:
            flat = np.nonzero(offsets[:, 2] == level)[0][:FILTER_BLOCKS]
            rotated = tables[0].reshape(4, self.count, 4)[:, flat]
            seen = np.argmin(penalties[flat], axis=1)
            chosen = np.zeros_like(rotated)
            chosen[..., :2] = rotated[..., :2]
            for turn in range(4):
                chosen[turn, :, 2] = (seen + turn) & 1
            self.filter_count = len(flat)
            self.pad = int(np.abs(chosen[..., :2]).max())
            self.filter = cl.Buffer(self.context, read_only, hostbuf=chosen.reshape(-1, 4))
            self.words, self.words_size = None, 0
        elif self.exact:
            tables.append(np.argmin(penalties, axis=1).astype(np.uint32))
        self.kernel = None if self.table else kernels["exact" if self.exact else "search"]
        self.inputs = [cl.Buffer(self.context, read_only, hostbuf=t) for t in tables]
        self.hits = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, CAPACITY * 16)
        self.hit_penalty = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, CAPACITY * 4)
        self.found = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, 4)

    def _origin(self, x, y, z, turns):
        dx, dz, level = (int(v) for v in self.shift)
        for _ in range(turns):
            dx, dz = -dz, dx
        return x - dx, y - level, z - dz

    def _table_tile(self, x0, z0, width, depth, y0, y1):
        stride, rows = width + 2 * self.pad, depth + 2 * self.pad
        if stride * rows > self.words_size:
            self.words_size = stride * rows
            self.words = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, self.words_size * 4)
        for base in range(y0 // 32 * 32, y1 + 1, 32):
            parity = self.kernels["parity"]
            parity.set_args(self.words, *map(np.int32, (stride, x0 - self.pad, z0 - self.pad, base)))
            cl.enqueue_nd_range_kernel(self.queue, parity, (stride, rows), None)
            match = self.kernels["match"]
            match.set_args(self.words, np.int32(stride), np.int32(self.pad), self.filter,
                           np.int32(self.filter_count), *self.inputs,
                           *map(np.int32, (self.count, x0, z0, base, y0, y1)), self.hits,
                           self.hit_penalty, self.found, np.int32(CAPACITY))
            cl.enqueue_nd_range_kernel(self.queue, match, (width, depth), None)

    def tile(self, x0, z0, width, depth, y0, y1):
        """Search [x0, x0+width) x [y0, y1] x [z0, z0+depth). Returns (hits, total found)."""
        cl.enqueue_fill_buffer(self.queue, self.found, np.int32(0), 0, 4)
        if self.table:
            self._table_tile(x0, z0, width, depth, y0, y1)
        else:
            sizes = [self.count] + ([self.exact] if self.exact else []) + [x0, z0, y0, y1]
            self.kernel.set_args(*self.inputs, *map(np.int32, sizes), self.hits, self.hit_penalty,
                                 self.found, np.int32(CAPACITY))
            cl.enqueue_nd_range_kernel(self.queue, self.kernel, (width, depth), None)
        total = np.zeros(1, np.int32)
        cl.enqueue_copy(self.queue, total, self.found)
        stored = min(int(total[0]), CAPACITY)
        if not stored:
            return [], 0
        positions = np.zeros((stored, 4), np.int32)
        penalty = np.zeros(stored, np.int32)
        cl.enqueue_copy(self.queue, positions, self.hits)
        cl.enqueue_copy(self.queue, penalty, self.hit_penalty)
        hits = []
        for (x, y, z, t), p in zip(positions.tolist(), penalty.tolist()):
            ox, oy, oz = self._origin(x, y, z, t)
            hits.append(dict(penalty=p, x=ox, y=oy, z=oz, turns=t))
        return hits, int(total[0])


def tiles(radius, inner, side, center=(0, 0)):
    """Squares covering the ring inner < max(|x|,|z|) <= radius, nearest first."""
    def split(x0, x1, z0, z1):
        for x in range(x0, x1, side):
            for z in range(z0, z1, side):
                yield x, z, min(side, x1 - x), min(side, z1 - z)

    r, i = radius + 1, inner + 1 if inner else 0
    parts = [(-r, r, -r, r)] if not inner else [
        (-r, r, -r, -i), (-r, r, i, r), (-r, -i, -i, i), (i, r, -i, i)]
    found = [t for part in parts if part[0] < part[1] and part[2] < part[3] for t in split(*part)]
    found.sort(key=lambda t: max(abs(t[0] + t[2] / 2), abs(t[1] + t[3] / 2)))
    cx, cz = center
    return [(x + cx, z + cz, w, d) for x, z, w, d in found]


def search(offsets, penalties, rings, y_bands, slack=80, rate=0.35, exact=0, stop=None,
           progress=None, center=(0, 0), top=8, enough=None):
    """Sweep the rings of radius `rings` over each height band.

    `stop(best_hit)` ends the search when it returns True (checked after each tile), and
    `enough(best_hits)` when it returns True after a whole ring has been swept.
    Returns (best hits, total under the limit, candidates tested, seconds).
    """
    searcher = Searcher(offsets, penalties, slack, rate, exact)
    best, under, tested, inner = [], 0, 0, 0
    start = last = time.time()
    speed = 2e11 if searcher.table else 2e10  # candidates/s, corrected after the first tile
    for radius in rings:
        for y0, y1 in y_bands:
            # Tiny tiles leave the GPU idle waiting for Python. Aim at ~50 ms per tile, far below
            # the 2 s after which Windows resets the driver.
            side = int(np.sqrt(speed * 0.05 / (4 * (y1 - y0 + 1))))
            side = min(max(side // 512 * 512, 512), 4096 if searcher.table else 8192)
            for x0, z0, width, depth in tiles(radius, inner, side, center):
                before = time.time()
                hits, total = searcher.tile(x0, z0, width, depth, y0, y1)
                under += total
                size = width * depth * (y1 - y0 + 1) * 4
                tested += size
                if width == side and depth == side:
                    speed = size / max(time.time() - before, 1e-4)
                if hits:
                    best = sorted(best + hits, key=lambda h: h["penalty"])[:top]
                    if stop and stop(best[0]):
                        return best, under, tested, time.time() - start
                if progress and time.time() - last > 10:
                    last = time.time()
                    progress(radius, (y0, y1), tested, last - start)
        if enough and enough(best):
            break
        inner = radius
    return best, under, tested, time.time() - start
