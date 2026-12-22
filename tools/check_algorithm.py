"""Check the Rust core's rotation algorithm against what the game actually drew.

    python tools/check_algorithm.py data/dev
"""
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from locator import pipeline, textures, truth  # noqa: E402


def main():
    expected, surfaces = {}, {}
    for path in Path(sys.argv[1]).glob("*.json"):
        data = truth.load(path)
        for position, rotation in data["rotations"].items():
            expected[(data["version"], position)] = rotation
            surfaces[(data["version"], position)] = data["surfaces"][position]
    keys, output = [], []
    for version in sorted({version for version, _ in expected}):
        part = [key for key in expected if key[0] == version]
        text = "".join("%d %d %d\n" % position for _, position in part)
        command = [str(pipeline.CORE), "predict"]
        if textures.is_modern(version):
            command.append("--modern")
        output += subprocess.run(command, input=text, capture_output=True, text=True,
                                 check=True).stdout.split()
        keys += part

    def drawn(key, number):
        surface = surfaces[key]
        return textures.SURFACES[surface].orientations[textures.lut(surface, key[0])[number]]

    wrong = Counter(surfaces[k] for k, got in zip(keys, output)
                    if expected[k] != drawn(k, int(got)))
    totals = Counter(surfaces.values())
    versions = ", ".join(sorted({version for version, _ in keys}))
    for name, total in totals.items():
        print(f"{name:10} {total:7} faces ({versions}): {wrong[name]} mismatches")
    sys.exit(1 if wrong or not keys else 0)


if __name__ == "__main__":
    main()