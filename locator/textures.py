"""Block-top textures, extracted at run time from your own Minecraft jar.

Mojang's textures are never stored in this repository.
"""
import os
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FOLDER = "assets/minecraft/textures/block/"

# Full or near-full blocks whose top face gets one of four rotations from the block position.
# name -> (texture file names by version, how far below the block grid the top face sits)
SURFACES = {
    "grass": (("grass_block_top",), 0.0),
    "path": (("dirt_path_top", "grass_path_top"), 1 / 16),  # renamed in 1.17
    "dirt": (("dirt",), 0.0),
    "sand": (("sand",), 0.0),
}


def minecraft_dir():
    if os.environ.get("MINECRAFT_DIR"):
        return Path(os.environ["MINECRAFT_DIR"])
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / ".minecraft"
    mac = Path.home() / "Library" / "Application Support" / "minecraft"
    return mac if mac.exists() else Path.home() / ".minecraft"


def jar_path(version):
    jar = minecraft_dir() / "versions" / version / f"{version}.jar"
    if not jar.exists():
        raise FileNotFoundError(
            f"{jar} not found. Run Minecraft {version} once, or set MINECRAFT_DIR.")
    return jar


@lru_cache(maxsize=None)
def top(surface="grass", version="1.21.1"):
    """16x16 grayscale texture (float32)."""
    with zipfile.ZipFile(jar_path(version)) as archive:
        names = set(archive.namelist())
        for name in SURFACES[surface][0]:
            member = f"{FOLDER}{name}.png"
            if member in names:
                raw = np.frombuffer(archive.read(member), np.uint8)
                return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    raise FileNotFoundError(f"no texture for {surface} in {version}")


@lru_cache(maxsize=None)
def rotations(surface="grass", version="1.21.1"):
    """The four variants as the game draws them, indexed [z, x] inside the block."""
    base = top(surface, version)
    return np.stack([np.rot90(base, -turns) for turns in range(4)])
