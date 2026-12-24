"""Write the list of screenshots the capture mod has to take.

    python tools/make_jobs.py dev --seed 1
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def job(rng, name, **overrides):
    """A random scene: a platform at random coordinates and a camera above it."""
    base = {
        "name": name,
        "x": rng.randint(-100_000, 100_000),
        "y": rng.randint(50, 138),
        "z": rng.randint(-100_000, 100_000),
        "sceneSeed": rng.getrandbits(31),
        "camX": round(rng.uniform(-2, 2), 3),
        "camZ": round(rng.uniform(-2, 2), 3),
        "camHeight": round(rng.uniform(1.6, 4.0), 3),
        "yaw": round(rng.uniform(-180, 180), 2),
        "pitch": round(rng.uniform(35, 65), 2),
        "fov": 70,
        "width": 1280,
        "height": 720,
    }
    base.update(overrides)
    return base


def smoke(rng):
    first = job(rng, "f3", f3=True, pitch=50.0, mix=0.4)
    return [first, dict(first, name="clean", f3=False)]


CONDITIONS = {
    # name: (how many, fixed parameters)
    "clean": (8, {}),
    "1080p": (4, {"width": 1920, "height": 1017}),
    "480p": (4, {"width": 854, "height": 480}),
    "fov90": (3, {"fov": 90}),
    "low": (4, {"pitch": 25.0}),
    "plants10": (4, {"plants": 0.10}),
    "plants30": (4, {"plants": 0.30}),
    "bumps": (4, {"relief": 0.06}),
}


def mixed(rng):
    jobs = []
    for condition, (count, params) in CONDITIONS.items():
        jobs += [job(rng, f"{condition}-{n}", **params) for n in range(count)]
    # What a player's own screenshot looks like: standing or sneaking, village ground.
    for n in range(12):
        jobs.append(job(rng, f"player-{n}",
                        camHeight=rng.choice([1.62, 1.62, 1.27]),
                        pitch=round(rng.uniform(25, 50), 2),
                        fov=rng.choice([70, 90, 110]),
                        plants=0.08, mix=0.3, terrace=True,
                        width=1920, height=1017))
    return jobs


def underground(rng):
    """Scenes made of one rotating block each, at heights where that block is found."""
    heights = {"stone": (-30, 130), "deepslate": (-59, 0), "bedrock": (-60, -60),
               "netherrack": (30, 110)}
    jobs = []
    for surface, (low, high) in heights.items():
        for n in range(6):
            jobs.append(job(rng, f"{surface}-{n}", surface=surface, y=rng.randint(low, high),
                            width=1920, height=1017))
        for n in range(6):
            jobs.append(job(rng, f"{surface}player-{n}", surface=surface,
                            y=rng.randint(low, high), camHeight=rng.choice([1.62, 1.62, 1.27]),
                            pitch=round(rng.uniform(25, 50), 2), fov=rng.choice([70, 90, 110]),
                            terrace=True, width=1920, height=1017))
    return jobs


def versions(rng):
    """A shorter set for checking another game version (tools/capture.ps1 v1201 -Mc 1.20.1)."""
    return [j for j in mixed(rng) if j["name"].startswith(("player", "clean", "1080p"))]


def modern(rng):
    """Every supported block, for a version with another way of picking variants."""
    jobs = [j for j in versions(rng) if j["name"].startswith(("player", "clean"))]
    return jobs + [j for j in underground(rng) if j["name"].endswith(("player-0", "player-1"))]


def everyday(rng):
    """Screenshots as players share them: HUD, something in hand, animals around."""
    items = ["grass_block", "diamond_sword", "torch", "oak_log", "iron_pickaxe", None]
    jobs = []
    for condition, mobs, plants in (("hud", 0, 0.05), ("mobs", 8, 0.05), ("busy", 16, 0.15)):
        for n in range(12):
            jobs.append(job(rng, f"{condition}-{n}", hud=True, item=rng.choice(items), mobs=mobs,
                            camHeight=rng.choice([1.62, 1.62, 1.27]),
                            pitch=round(rng.uniform(25, 50), 2), fov=rng.choice([70, 90, 110]),
                            plants=plants, mix=0.3, terrace=True, width=1920, height=1017))
    return jobs


SETS = {"everyday": everyday, "smoke": smoke,"dev": mixed, "test": mixed, "blocks": underground,
        "blockstest": underground, "v1201": versions,
        "v1212": modern, "v1214": modern, "v1144": versions, "v1152": versions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set", choices=SETS)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    out = ROOT / "data" / args.set
    plan = {"out": out.as_posix(), "jobs": SETS[args.set](random.Random(args.seed))}
    path = ROOT / "data" / f"{args.set}.jobs.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(plan, indent=1))
    print(path)


if __name__ == "__main__":
    main()
