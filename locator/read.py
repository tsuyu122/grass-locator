"""Un-project block tops on a horizontal plane and compare them with the four rotations."""
import cv2
import numpy as np

from . import textures

SUB = 2  # samples per texel along each axis

# Every block is compared without its mean and its linear gradient: the game's smooth lighting
# darkens one side of a block (next to walls and steps), which says nothing about its rotation.
_ROW, _COL = np.mgrid[0:16, 0:16]
_TREND = np.stack([np.ones(256), _COL.ravel(), _ROW.ravel()], axis=1)
_FLATTEN = (np.eye(256) - _TREND @ np.linalg.pinv(_TREND)).astype(np.float32)


def _normalize(patches):
    flat = patches.reshape(len(patches), -1).astype(np.float32) @ _FLATTEN
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norm, 1e-6)


def _block_points(cells, plane_y):
    steps = (np.arange(16 * SUB) + 0.5) / (16 * SUB)
    lx, lz = np.meshgrid(steps, steps)  # indexed [z, x]
    points = np.empty((len(cells), 16 * SUB, 16 * SUB, 3))
    points[..., 0] = cells[:, 0, None, None] + lx
    points[..., 1] = plane_y
    points[..., 2] = cells[:, 1, None, None] + lz
    return points


def _grid_around(camera, distance):
    cx, cz = np.floor(camera.position[[0, 2]]).astype(int)
    xs, zs = np.meshgrid(np.arange(cx - distance, cx + distance + 1),
                         np.arange(cz - distance, cz + distance + 1))
    return np.stack([xs.ravel(), zs.ravel()], axis=1)


def _quad_area(quads):
    x, y = quads[..., 0], quads[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1), axis=1))


def visible_cells(camera, plane_y, max_distance, min_area):
    """Blocks fully inside the image whose projection covers at least min_area pixels."""
    cells = _grid_around(camera, max_distance)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    points = np.empty((len(cells), 4, 3))
    points[..., 0] = cells[:, None, 0] + corners[:, 0]
    points[..., 1] = plane_y
    points[..., 2] = cells[:, None, 1] + corners[:, 1]
    pixels, depth = camera.project(points)
    inside = ((depth > 0.1) & (pixels[..., 0] >= 0) & (pixels[..., 0] <= camera.width - 1)
              & (pixels[..., 1] >= 0) & (pixels[..., 1] <= camera.height - 1)).all(axis=1)
    cells, pixels = cells[inside], pixels[inside]
    keep = _quad_area(pixels) >= min_area
    return cells[keep]


def as_float(gray):
    """Convert once; callers that read many times pass float32 in."""
    return gray if gray.dtype == np.float32 else gray.astype(np.float32)


def _sample(image, camera, plane_y, cells):
    """(n, 16, 16) texel patches of the blocks at `cells`.

    The ground is a plane, so one perspective warp rectifies the whole square that holds the
    blocks, which is far cheaper than projecting every sample point.
    """
    size = 16 * SUB
    low = cells.min(axis=0)
    span_x, span_z = cells.max(axis=0) - low + 1
    right, up, forward = camera.basis()
    # homogeneous pixel = to_pixel @ (point - eye)
    to_pixel = np.stack([camera.focal * right + (camera.width / 2 - 0.5) * forward,
                         -camera.focal * up + (camera.height / 2 - 0.5) * forward, forward])
    # point - eye = grid @ (column, row, 1) of the rectified square
    first = np.array([low[0] + 0.5 / size, plane_y, low[1] + 0.5 / size]) - camera.position
    grid = np.stack([[1 / size, 0, 0], [0, 0, 1 / size], first], axis=1)
    flat = cv2.warpPerspective(image, to_pixel @ grid, (int(span_x) * size, int(span_z) * size),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    small = cv2.resize(flat, (int(span_x) * 16, int(span_z) * 16), interpolation=cv2.INTER_AREA)
    blocks = small.reshape(span_z, 16, span_x, 16)
    return blocks[cells[:, 1] - low[1], :, cells[:, 0] - low[0], :]


def read_blocks(gray, camera, plane_y, templates, max_distance=40, min_area=200.0):
    """(cells, correlations[n, k]) for the whole blocks on the plane y = plane_y.

    templates is a (k, 16, 16) stack, see textures.rotations.
    """
    cells = visible_cells(camera, plane_y, max_distance, min_area)
    if not len(cells):
        return cells, np.zeros((0, len(templates)))
    patches = _sample(as_float(gray), camera, plane_y, cells)
    return cells, _normalize(patches) @ _normalize(templates).T


def read_cut_blocks(gray, camera, plane_y, templates, max_distance=16, min_area=200.0,
                    min_fraction=0.3):
    """Like read_blocks, for blocks cut by the image border: only visible texels count."""
    cells = _grid_around(camera, min(max_distance, 16))
    pixels, depth = camera.project(_block_points(cells, plane_y))
    inside = ((depth > 0.1) & (pixels[..., 0] >= 0) & (pixels[..., 0] <= camera.width - 1)
              & (pixels[..., 1] >= 0) & (pixels[..., 1] <= camera.height - 1))
    visible = inside.reshape(len(cells), 16, SUB, 16, SUB).all(axis=(2, 4)).reshape(len(cells), 256)
    fraction = visible.mean(axis=1)
    partial = (fraction >= min_fraction) & (fraction < 1)
    if not partial.any():
        return cells[:0], np.zeros((0, len(templates)))
    cells, visible, pixels, fraction = (cells[partial], visible[partial], pixels[partial],
                                        fraction[partial])
    corners = np.nan_to_num(pixels[:, [0, 0, -1, -1], [0, -1, -1, 0]])
    keep = _quad_area(corners) * fraction >= min_area
    cells, visible, pixels = cells[keep], visible[keep], pixels[keep]
    if not len(cells):
        return cells, np.zeros((0, len(templates)))
    patches = _sample(as_float(gray), camera, plane_y, cells).reshape(-1, 256)

    weight = visible.astype(np.float64)
    systems = np.einsum("nk,ki,kj->nij", weight, _TREND, _TREND)

    def flattened(values):
        """Remove the gradient fitted to the visible texels of each block."""
        values = np.broadcast_to(values, weight.shape).astype(np.float64)
        slopes = np.linalg.solve(systems, ((values * weight) @ _TREND)[..., None])[..., 0]
        values = (values - slopes @ _TREND.T) * weight
        return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)

    observed = flattened(patches)
    corr = np.stack([(observed * flattened(t)).sum(axis=1) for t in templates.reshape(len(templates), 256)],
                    axis=1)
    return cells, corr
