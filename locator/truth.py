"""Ground truth written by the capture mod."""
import json
from pathlib import Path

# Texture corner shown at the top face's (x=0, z=0) vertex -> number of 90 degree turns.
CORNER_TO_ROTATION = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}


def rotation_from_uv(uv):
    for i in range(0, 16, 4):
        x, z, u, v = uv[i:i + 4]
        if round(x) == 0 and round(z) == 0:
            return CORNER_TO_ROTATION[(round(u), round(v))]
    raise ValueError("top face without a vertex at the origin")


def load(path):
    data = json.loads(Path(path).read_text())
    blocks = data.pop("blocks")
    data["rotations"] = {tuple(b["p"]): rotation_from_uv(b["uv"]) for b in blocks}
    data["surfaces"] = {tuple(b["p"]): b.get("id", "grass") for b in blocks}
    return data