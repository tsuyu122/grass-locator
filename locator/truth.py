"""Ground truth written by the capture mod."""
import json
from pathlib import Path

# Texture corners shown at the top face's (x=0, z=0) and (x=1, z=0) vertices -> orientation.
# 0..3: the texture turned that many times 90 degrees clockwise; 4..7: the same after mirroring.
CORNERS_TO_ORIENTATION = {
    ((0, 0), (1, 0)): 0, ((0, 1), (0, 0)): 1, ((1, 1), (0, 1)): 2, ((1, 0), (1, 1)): 3,
    ((1, 0), (0, 0)): 4, ((1, 1), (1, 0)): 5, ((0, 1), (1, 1)): 6, ((0, 0), (0, 1)): 7}


def orientation_from_uv(uv):
    corners = {}
    for i in range(0, 16, 4):
        x, z, u, v = uv[i:i + 4]
        corners[(round(x), round(z))] = (round(u), round(v))
    return CORNERS_TO_ORIENTATION[(corners[(0, 0)], corners[(1, 0)])]


def load(path):
    data = json.loads(Path(path).read_text())
    blocks = data.pop("blocks")
    data["rotations"] = {tuple(b["p"]): orientation_from_uv(b["uv"]) for b in blocks}
    data["surfaces"] = {tuple(b["p"]): b.get("id", "grass") for b in blocks}
    return data