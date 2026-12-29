"""Blocks whose top face depends on the block position, and their textures.

Textures are extracted at run time from your own Minecraft jar: Mojang's art is never stored here.

The game picks a model variant with a number derived from x, y, z (0..15, see rotation.py; how it
is derived changed in 1.21.2). For a given block the top face then shows one of four appearances, k. `orientation` codes describe how
the texture is drawn: 0..3 turned that many times 90 degrees clockwise, 4..7 the same after
mirroring it left to right.
"""
import os
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FOLDER = "assets/minecraft/textures/block/"
MODERN = (1, 21, 2)  # first version with the new variant pick

TURNED = (0, 1, 2, 3)    # grass and friends: four rotations
MIRRORED = (0, 4, 2, 6)  # stone: normal, mirrored, half turn, mirrored half turn
EVERY_FOURTH = tuple(v % 4 for v in range(16))
# Netherrack has sixteen variants (turned around two axes); measured in the game, 1.21.1.
NETHERRACK = (0, 0, 0, 2, 1, 1, 1, 3, 2, 2, 2, 0, 3, 3, 3, 1)


@dataclass(frozen=True)
class Surface:
    files: tuple                  # texture names, newest first
    drop: float = 0.0             # how far below the block grid the top face sits
    orientations: tuple = TURNED  # appearance k -> orientation code
    lut: tuple = EVERY_FOURTH     # game number 0..15 -> appearance k, before 1.21.2
    since: tuple = (1, 13)        # first version that turns it


SURFACES = {
    "grass": Surface(("grass_block_top",)),
    # renamed in 1.17; before 1.14 the game did not turn it
    "path": Surface(("dirt_path_top", "grass_path_top"), drop=1 / 16, since=(1, 14)),
    "dirt": Surface(("dirt",)),
    "sand": Surface(("sand",)),
    "stone": Surface(("stone",), orientations=MIRRORED),
    "deepslate": Surface(("deepslate_top",), orientations=MIRRORED),
    "bedrock": Surface(("bedrock",), orientations=MIRRORED),
    "netherrack": Surface(("netherrack",), lut=NETHERRACK),
}

# Blocks that are looked for together.
GROUPS = {
    "ground": ("grass", "path", "dirt", "sand"),
    "stone": ("stone", "deepslate", "bedrock"),
    "netherrack": ("netherrack",),
}


def minecraft_dir():
    if os.environ.get("MINECRAFT_DIR"):
        return Path(os.environ["MINECRAFT_DIR"])
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / ".minecraft"
    mac = Path.home() / "Library" / "Application Support" / "minecraft"
    return mac if mac.exists() else Path.home() / ".minecraft"


def version_key(version):
    """(1, 21, 1) for "1.21.1"; () for snapshots, mod loaders and other names."""
    parts = version.split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else ()


def is_modern(version):
    """True from 1.21.2 on. Names such as "26.4-rc-1" count by their leading numbers."""
    match = re.match(r"\d+(\.\d+)+", version)
    return bool(match) and version_key(match.group()) >= MODERN


def installed_versions():
    """Names of the versions whose jar is in the game folder."""
    folder = minecraft_dir() / "versions"
    return [p.name for p in folder.glob("*") if (p / f"{p.name}.jar").exists()]


def folder_hint():
    """Where the game is looked for, and how to point somewhere else."""
    origin = "from MINECRAFT_DIR" if os.environ.get("MINECRAFT_DIR") else "the default folder"
    return (f"The game folder is {minecraft_dir()} ({origin}). If yours is elsewhere, set "
            "MINECRAFT_DIR to the folder that contains \"versions\".")


def default_version():
    """1.21.1 if installed, else the newest supported version that is."""
    installed = installed_versions()
    supported = [v for v in installed if version_key(v) >= (1, 13)]
    if "1.21.1" in supported:
        return "1.21.1"
    if not supported:
        raise FileNotFoundError(
            "no Minecraft 1.13 or newer found. Start one once from the launcher so that it is "
            f"downloaded. {folder_hint()}")
    return max(supported, key=version_key)


def jar_path(version):
    jar = minecraft_dir() / "versions" / version / f"{version}.jar"
    if not jar.exists():
        found = ", ".join(sorted(installed_versions(), key=version_key)) or "none"
        raise FileNotFoundError(
            f"{jar} not found. Start Minecraft {version} once from the launcher, or choose an "
            f"installed version with --version (installed: {found}). {folder_hint()}")
    return jar


@lru_cache(maxsize=None)
def top(surface="grass", version="1.21.1"):
    """16x16 grayscale top texture (float32), or None if the version does not have the block."""
    key = version_key(version)
    if key and key < (1, 13):
        raise ValueError(f"Minecraft {version} is not supported: only 1.13 and newer. Give the "
                         "version the screenshot is from with --version.")
    jar = jar_path(version)
    try:
        with zipfile.ZipFile(jar) as archive:
            names = set(archive.namelist())
            for name in SURFACES[surface].files:
                member = f"{FOLDER}{name}.png"
                if member in names:
                    raw = np.frombuffer(archive.read(member), np.uint8)
                    return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    except zipfile.BadZipFile:
        raise ValueError(f"{jar} is damaged. Delete it and start Minecraft {version} from the "
                         "launcher to download it again.") from None
    return None


def no_textures(what, version):
    """The error for a jar without the block textures, usually that of a mod loader."""
    return ValueError(f"no {what} texture in {jar_path(version)}. Use --version with an unmodified "
                      "game version, 1.13 or newer (not a mod loader profile).")


def present(group, version="1.21.1"):
    """The surfaces of a group that exist, and are turned by position, in this version."""
    key = version_key(version)
    return [name for name in GROUPS[group]
            if (not key or key >= SURFACES[name].since) and top(name, version) is not None]


def oriented(texture, code):
    if code >= 4:
        texture = np.fliplr(texture)
    return np.rot90(texture, -(code % 4))


def appearances(surface="grass", version="1.21.1"):
    """(templates (u, 16, 16), index (4, 4)).

    templates[index[t, k]] is what a reader whose frame is turned t x 90 degrees from the world sees
    on a block showing appearance k. Identical pictures are listed once.
    """
    texture = top(surface, version)
    if texture is None:
        raise no_textures(surface, version)
    templates, index = [], np.zeros((4, 4), int)
    for turn in range(4):
        for k, code in enumerate(SURFACES[surface].orientations):
            picture = np.rot90(oriented(texture, code), turn)
            for n, other in enumerate(templates):
                if np.array_equal(picture, other):
                    break
            else:
                n = len(templates)
                templates.append(picture)
            index[turn, k] = n
    return np.stack(templates), index


def calibration_templates(group="ground", version="1.21.1"):
    """Pictures the camera calibration matches blocks against."""
    names = ["grass"] if group == "ground" else present(group, version)
    if not names:
        raise no_textures(group, version)
    return np.concatenate([appearances(name, version)[0] for name in names])


def lut(surface, version="1.21.1"):
    """Appearance for each of the game's numbers 0..15 in that version."""
    table = SURFACES[surface].lut
    if is_modern(version) and table == EVERY_FOURTH:
        return tuple(number >> 2 for number in range(16))  # nextInt(4) keeps the top two bits
    return table  # netherrack has 16 variants: its number is the variant itself


def packed_lut(surface, version="1.21.1"):
    """The lut as 16 two-bit fields of one 32-bit word."""
    return sum(k << (2 * number) for number, k in enumerate(lut(surface, version)))
