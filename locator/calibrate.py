"""Recover the camera from the picture alone, using the texel grid of grass block tops.

The ground is the plane y = 0 and the camera sits at (x, eye height, z). The whole-block part of
the position and multiples of 90 degrees of yaw are unknown here; the world search solves them.

1. tilt and FOV: texel edges, projected to the ground, must fall on two perpendicular axes;
2. yaw: the direction of those axes;
3. eye height: the period of the grid (one texel = 1/16 block), plus the usual player heights;
4. where blocks start: the texel offset (out of 256) that best matches the texture;
5. refinement of all six parameters by how well blocks match the four rotations.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, minimize

from . import read
from .camera import Camera

FOVS = (70, 90, 110, 80, 100, 60, 50, 30)
# standing, sneaking, standing on a dirt path, one block above the ground that is read
PLAYER_HEIGHTS = (1.62, 1.27, 1.5575, 2.62)
GOOD_ENOUGH = 0.9  # a slightly wrong camera can score 0.85, so keep looking below this
LOST = 0.6         # a best match below this means the grid was not found
BROAD = 0.5        # summed margins per visible block that settle the choice at once
EXTRA_TRIES = 3    # other tilts still tried after a good but narrow camera
EDGE_SPREAD = 3.0  # degrees


def edge_samples(gray, mask=None, count=30_000, seed=0, declutter=False):
    """Edge pixels of the lower half: coordinates (n, 2) and gradients (n, 2).

    The light blur removes the bias of pixel staircases towards the image axes. Far grass is
    mipmapped noise with no visible grid, which is why only the lower half is used.

    declutter leaves out what confuses a picture full of plants: the area of the hand and the
    hotbar, and edges running straight along the image axes (grass blades, HUD boxes and text).
    """
    image = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Scharr(image, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(image, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    valid = np.zeros(image.shape, bool)
    valid[image.shape[0] // 2:-2, 2:-2] = True
    if mask is not None:
        valid &= mask
    if declutter:
        valid[int(image.shape[0] * 0.88):] = False
        valid[:, int(image.shape[1] * 0.72):] = False
        angle = np.degrees(np.arctan2(gy, gx)) % 90
        valid &= np.minimum(angle, 90 - angle) > 8
    if not valid.any():
        raise ValueError("no block-coloured pixels in the lower half of the picture")
    threshold = np.percentile(magnitude[valid], 80)
    v, u = np.nonzero(valid & (magnitude > max(threshold, 1.0)))
    if len(u) < 500:
        raise ValueError("not enough texture detail in the lower half of the picture")
    if len(u) > count:
        keep = np.random.default_rng(seed).choice(len(u), count, replace=False)
        u, v = u[keep], v[keep]
    return np.stack([u, v], 1).astype(float), np.stack([gx[v, u], gy[v, u]], 1).astype(float)


def _ground_edges(pixels, gradients, pitch, fov, width, height):
    """Ground position and ground-plane direction of every edge.

    For a camera at height 1, yaw 0, at the origin.
    """
    camera = Camera(np.array([0.0, 1.0, 0.0]), 0.0, pitch, fov, width, height)
    right, up, forward = camera.basis()
    a = (pixels[:, 0] + 0.5 - width / 2) / camera.focal
    b = -(pixels[:, 1] + 0.5 - height / 2) / camera.focal
    rx = forward[0] + a * right[0] + b * up[0]
    ry = forward[1] + a * right[1] + b * up[1]
    rz = forward[2] + a * right[2] + b * up[2]
    t = np.where(-ry > 0.02, 1 / np.maximum(-ry, 0.02), np.nan)
    origin = np.stack([rx * t, rz * t], axis=1)
    # derivatives of the ground point with respect to the pixel (u to the right, v downwards)
    scale = t * t / camera.focal
    du_x = scale * (rx * right[1] - ry * right[0])
    du_z = scale * (rz * right[1] - ry * right[2])
    dv_x = -scale * (rx * up[1] - ry * up[0])
    dv_z = -scale * (rz * up[1] - ry * up[2])
    # With J = [du dv] = d ground / d pixel, the ground gradient g satisfies J^T g = g_pixel.
    gx = dv_z * gradients[:, 0] - du_z * gradients[:, 1]
    gz = -dv_x * gradients[:, 0] + du_x * gradients[:, 1]
    sign = np.sign(du_x * dv_z - du_z * dv_x)
    return origin, np.arctan2(gz * sign, gx * sign)

def alignment(pixels, gradients, pitch, fov, width, height):
    """(score, axis in degrees): share of edges lying on two perpendicular ground axes.

    Only edges near the two peaks count, so plants, mobs and block sides do not pull the answer.
    The geometric mean rejects wrong cameras that squash every edge onto a single direction.
    """
    if not (1 <= pitch <= 90 and 28 <= fov <= 112):
        return 0.0, 0.0
    _, angle = _ground_edges(pixels, gradients, pitch, fov, width, height)
    finite = np.isfinite(angle)
    weight = np.linalg.norm(gradients, axis=1)
    half_degrees = (np.degrees(angle[finite]) % 180 * 2).astype(int) % 360
    histogram = np.bincount(half_degrees, weights=weight[finite], minlength=360)
    spread = EDGE_SPREAD * 2
    histogram = gaussian_filter1d(histogram, spread, mode="wrap") * spread * np.sqrt(2 * np.pi)
    both = np.sqrt(histogram[:180] * histogram[180:]) / weight.sum()
    peak = int(both.argmax())
    around = both[[(peak - 1) % 180, peak, (peak + 1) % 180]]
    bend = around[0] - 2 * around[1] + around[2]
    shift = 0.5 * (around[0] - around[2]) / bend if bend else 0.0
    return float(both[peak]), (peak + shift) / 2


def tilt_candidates(pixels, gradients, width, height):
    """For each usual FOV the best pitch: list of (score, pitch, fov, axis), best first."""
    few = slice(None, None, 4)
    found = []
    for fov in FOVS:
        pitch = max(np.arange(4.0, 90.0, 1.5),
                    key=lambda p: alignment(pixels[few], gradients[few], p, fov, width, height)[0])
        result = minimize(lambda x: -alignment(pixels, gradients, x[0], x[1], width, height)[0],
                          [pitch, fov], method="Nelder-Mead",
                          options={"initial_simplex": [[pitch, fov], [pitch + 1.0, fov],
                                                       [pitch, fov - 1.5]],
                                   "xatol": 0.05, "maxiter": 120})
        for tilt, angle in ((result.x[0], result.x[1]), (pitch, fov)):
            if abs(angle - fov) <= 6:
                score, axis = alignment(pixels, gradients, tilt, angle, width, height)
                found.append((score, float(tilt), float(angle), axis))
                break
    # Common settings first when scores are close.
    return sorted(found, key=lambda c: -c[0] * (1.0 if round(c[2]) in (70, 90, 110) else 0.93))


def _grid_phases(pixels, gradients, pitch, fov, axis, width, height):
    """Candidate (eye height, grid anchor in eye-height units) pairs."""
    origin, angle = _ground_edges(pixels, gradients, pitch, fov, width, height)
    axis = np.radians(axis)
    spin = np.array([[np.cos(axis), np.sin(axis)], [-np.sin(axis), np.cos(axis)]])
    points = origin @ spin.T
    near = np.isfinite(angle) & (np.linalg.norm(np.nan_to_num(origin), axis=1) < 5)
    relative = angle - axis
    groups = [points[near & (np.abs(part) > 0.97), dim][:8000]
              for dim, part in enumerate((np.cos(relative), np.sin(relative)))]
    if min(len(g) for g in groups) < 20:
        return []

    def spectra(frequencies):
        return [np.concatenate([np.exp(2j * np.pi * np.outer(chunk, group)).mean(axis=1)
                                for chunk in np.array_split(frequencies, 16)])
                for group in groups]

    # frequency = texels per eye height = 16 * eye height (in blocks)
    frequencies = np.arange(16 * 1.1, 16 * 25, 0.08)
    a, b = spectra(frequencies)
    power = np.abs(a) + np.abs(b)
    strong = np.nonzero(power > 0.55 * power.max())[0]
    # the fundamental is the lowest strong frequency; the others are harmonics
    cluster = strong[frequencies[strong] < frequencies[strong[0]] * 1.15]
    guesses = [frequencies[cluster[np.argmax(power[cluster])]] / 16, *PLAYER_HEIGHTS]

    result = []
    for guess in guesses:
        if any(abs(guess - h) < 0.02 * h for h, _ in result):
            continue
        window = 16 * guess * np.linspace(0.985, 1.015, 25)
        a, b = spectra(window)
        best = int(np.argmax(np.abs(a) + np.abs(b)))
        phases = [-np.angle(s[best]) / (2 * np.pi) / window[best] for s in (a, b)]
        line = spin.T @ np.array([-phases[0], -phases[1]])
        result.append((window[best] / 16, line))
    return result


def _correlations(gray, params, templates, max_distance):
    height, width = gray.shape
    camera = Camera.from_params(params, width, height)
    return read.read_blocks(gray, camera, 0.0, templates, max_distance=max_distance,
                            min_area=200.0)[1]


def quality_of(corr, count=6):
    """Mean of the best `count` block matches (missing blocks count as zero)."""
    if not len(corr):
        return 0.0
    return float(np.sort(corr.max(axis=1))[-count:].sum() / count)


def _margin_sum(corr):
    if not len(corr):
        return 0.0
    ordered = np.sort(corr, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return float(margin[(ordered[:, -1] >= 0.3) & (margin >= 0.2)].sum())


def _refine(gray, params, templates, max_distance, objective, scale):
    steps = np.array([0.5, 0.5, 0.8, params[3] * 0.01, 0.03, 0.03]) * scale
    result = minimize(lambda p: -objective(_correlations(gray, p, templates, max_distance)),
                      params, method="Nelder-Mead",
                      options={"initial_simplex": np.vstack([params, params + np.diag(steps)]),
                               "xatol": 1e-4, "fatol": 1e-5, "maxiter": 450})
    return result.x


def polish(gray, params, templates):
    """Final refinement on as many legible blocks as possible."""
    for max_distance, scale in ((6, 0.6), (10, 0.4), (14, 0.2)):
        params = _refine(gray, params, templates, max_distance, _margin_sum, scale)
    return params


def _solve(gray, pixels, gradients, tilt, templates, log):
    height, width = gray.shape
    score, pitch, fov, axis = tilt
    log(f"  pitch {pitch:.1f}, fov {fov:.1f}, edge score {score:.3f}")
    yaw = -axis  # the camera keeps the ground axes: rotating them is rotating the camera
    spin = np.radians(yaw)
    rotation = np.array([[np.cos(spin), -np.sin(spin)], [np.sin(spin), np.cos(spin)]])

    starts = []
    for altitude, line in _grid_phases(pixels, gradients, pitch, fov, axis, width, height):
        anchor = rotation @ line * altitude
        offsets = []
        for i in range(16):
            for k in range(16):
                params = np.array([pitch, yaw, fov, altitude,
                                   -anchor[0] + i / 16, -anchor[1] + k / 16])
                corr = _correlations(gray, params, templates, 5)
                offsets.append((quality_of(corr, 4), i, k, params))
        starts += sorted(offsets, key=lambda o: -o[0])[:2]
    if not starts:
        return None, 0.0

    best, best_quality = None, -1.0
    for _, _, _, params in sorted(starts, key=lambda s: -s[0])[:4]:
        params = _refine(gray, params, templates, 3, lambda c: quality_of(c, 4), 1.0)
        params = _refine(gray, params, templates, 5, lambda c: quality_of(c, 4), 0.5)
        quality = quality_of(_correlations(gray, params, templates, 8))
        if quality > best_quality:
            best, best_quality = params, quality
        if best_quality >= GOOD_ENOUGH:
            break
    best = polish(gray, best, templates)
    best_quality = quality_of(_correlations(gray, best, templates, 14))
    log(f"  eye height {best[3]:.3f}, block match {best_quality:.3f}")
    return best, best_quality


def estimate_camera(gray, templates, mask=None, log=lambda *_: None):
    """(params, quality 0..1), params = (pitch, yaw, fov, eye height, x, z)."""
    height, width = gray.shape
    gray = read.as_float(gray)
    # A wrong FOV or height can still match a handful of blocks almost perfectly (steep views are
    # the worst), so good cameras are ranked by the margins summed over every visible block.
    best, best_quality, best_rank = None, 0.0, (False, 0.0)
    for declutter in (False, True):
        if declutter:
            if best_quality >= LOST:
                break
            log("  the grid did not line up; trying again without plant and HUD edges")
        pixels, gradients = edge_samples(gray, mask, declutter=declutter)
        extra = 0
        for tilt in tilt_candidates(pixels, gradients, width, height):
            params, quality = _solve(gray, pixels, gradients, tilt, templates, log)
            if params is None:
                continue
            corr = _correlations(gray, params, templates, 14)
            margins = _margin_sum(corr)
            good = quality >= GOOD_ENOUGH
            rank = (good, margins if good else quality)
            if rank > best_rank:
                best, best_quality, best_rank = params, quality, rank
            if best_rank[0]:
                if best_rank[1] >= BROAD * len(corr):
                    break
                extra += 1
                if extra > EXTRA_TRIES:
                    break
    if best is None:
        raise ValueError("could not find the texel grid")
    return best, best_quality


def camera_from_corners(gray, corners, templates):
    """Manual fallback: the four image corners of one block top, in order around it.

    The black outline of the block under the crosshair is ideal for this.
    """
    height, width = gray.shape
    gray = read.as_float(gray)
    corners = np.array(corners, float)
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    points = np.stack([square[:, 0], np.zeros(4), square[:, 1]], 1)

    def residual(params):
        projected, _ = Camera.from_params(params, width, height).project(points)
        return np.nan_to_num(projected - corners, nan=1e4).ravel()

    fits = [least_squares(residual, [pitch, yaw, 70, 2.0, 0.5, 0.5],
                          bounds=([0, -720, 30, 0.3, -30, -30], [90, 720, 112, 20, 30, 30]))
            for yaw in range(0, 360, 30) for pitch in (20, 35, 50, 70)]
    # Either winding and several starting corners give equivalent fits; keep those that reproject.
    good = [f for f in fits if f.cost <= min(g.cost for g in fits) * 1.5 + 1.0]
    best = max(good, key=lambda f: quality_of(_correlations(gray, f.x, templates, 3), 1))
    params = _refine(gray, best.x, templates, 2, lambda c: quality_of(c, 2), 0.5)
    params = polish(gray, params, templates)
    return params, quality_of(_correlations(gray, params, templates, 14))
