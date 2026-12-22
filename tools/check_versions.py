"""Check, in the official jar of each game version, what the locator relies on.

    python tools/check_versions.py                 # downloads the jars from Mojang into data/jars
    python tools/check_versions.py 1.16.5 1.20.1

For every version: the constants of the block position hash are in the game code, each block's
variant list is the one the locator assumes, and the top textures exist. This is a static check;
it does not replace screenshots taken in that version.
"""
import argparse
import hashlib
import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator import textures  # noqa: E402

MANIFEST = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
VERSIONS = ["1.13", "1.13.2", "1.14.4", "1.15.2", "1.16.5", "1.17.1", "1.18.2", "1.19.4",
            "1.20.1", "1.20.6", "1.21", "1.21.1",
            "1.21.2", "1.21.4", "1.21.5", "1.21.8", "1.21.11", "26.3", "26.4.1"]
# x * 3129871 ^ z * 116129781L, then l * l * 42317861L + l * 11L
HASH_CONSTANTS = {(3, 3129871), (5, 116129781), (5, 42317861)}
BLOCK_FILES = {"grass": ("grass_block",), "path": ("dirt_path", "grass_path"), "dirt": ("dirt",),
               "sand": ("sand",), "stone": ("stone",), "deepslate": ("deepslate",),
               "bedrock": ("bedrock",), "netherrack": ("netherrack",)}
DEFAULT_STATES = ("", "snowy=false", "axis=y")


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "grass-locator"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(version, folder, manifest):
    path = folder / f"{version}.jar"
    if path.exists():
        return path
    entry = next(v for v in manifest["versions"] if v["id"] == version)
    client = json.loads(fetch(entry["url"]))["downloads"]["client"]
    data = fetch(client["url"])
    if hashlib.sha1(data).hexdigest() != client["sha1"]:
        raise OSError(f"{version}: the download is corrupt")
    path.write_bytes(data)
    return path


def constants(data):
    """(tag, value) of the integer and long constants in a class file."""
    found, offset, index = set(), 10, 1
    count = struct.unpack_from(">H", data, 8)[0]
    while index < count:
        tag = data[offset]
        offset += 1
        if tag == 1:
            offset += 2 + struct.unpack_from(">H", data, offset)[0]
        elif tag == 3:
            found.add((3, struct.unpack_from(">i", data, offset)[0]))
            offset += 4
        elif tag == 5:
            found.add((5, struct.unpack_from(">q", data, offset)[0]))
            offset += 8
            index += 1
        elif tag == 6:
            offset += 8
            index += 1
        elif tag in (7, 8, 16, 19, 20):
            offset += 2
        elif tag == 15:
            offset += 3
        else:
            offset += 4
        index += 1
    return found


def variants(jar, surface):
    """[(model, x, y)] of the default state, or None if the version does not have the block."""
    for name in BLOCK_FILES[surface]:
        member = f"assets/minecraft/blockstates/{name}.json"
        if member not in jar.namelist():
            continue
        states = json.loads(jar.read(member))["variants"]
        choice = next(states[s] for s in DEFAULT_STATES if s in states)
        choice = choice if isinstance(choice, list) else [choice]
        # "grass_path" became "dirt_path": the same block
        return [(c["model"].split("/")[-1].replace("grass_path", "dirt_path"),
                 c.get("x", 0), c.get("y", 0)) for c in choice]
    return None


def inspect(path):
    with zipfile.ZipFile(path) as jar:
        hashed = any(HASH_CONSTANTS <= constants(jar.read(name))
                     for name in jar.namelist() if name.endswith(".class"))
        names = set(jar.namelist())
        blocks = {surface: variants(jar, surface) for surface in textures.SURFACES}
        missing = [s for s, spec in textures.SURFACES.items() if blocks[s] and not any(
            f"{textures.FOLDER}{f}.png" in names for f in spec.files)]
    return hashed, blocks, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("versions", nargs="*", default=VERSIONS)
    parser.add_argument("--folder", type=Path, default=ROOT / "data" / "jars")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(fetch(MANIFEST))
    reference = inspect(download("1.21.1", args.folder, manifest))[1]
    failed = False
    for version in args.versions:
        hashed, blocks, missing = inspect(download(version, args.folder, manifest))
        # blocks the locator ignores in this version are not expected to match
        used = {s: v for s, v in blocks.items()
                if v and textures.version_key(version) >= textures.SURFACES[s].since}
        same = [s for s, v in used.items() if v == reference[s]]
        different = {s: v for s, v in used.items() if v != reference[s]}
        ok = hashed and not different and not missing
        failed |= not ok
        print(f"{version:7} {'ok ' if ok else 'BAD'} position hash "
              f"{'found' if hashed else 'NOT FOUND'}; same variants as 1.21.1: {', '.join(same)}")
        for surface, found in different.items():
            print(f"        {surface} differs: {found}")
        for surface in missing:
            print(f"        {surface}: top texture not found")
    sys.exit(failed)


if __name__ == "__main__":
    main()
