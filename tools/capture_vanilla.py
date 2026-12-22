"""Take screenshots with known positions from the unmodified game (made for 1.13.2, Windows).

    python tools/capture_vanilla.py v1132 --seed 63 --accept-eula

There is no official mod loader for 1.13, so nothing is modded: a local server builds each scene
from console commands and teleports the player, the normal client connects to it, and F2 takes the
picture. Everything is downloaded from Mojang's servers into --cache. --accept-eula states that you
accept https://aka.ms/MinecraftEULA for the local server.

The ground truth holds the camera only (no per-block record): the check is whether the locator
finds the position.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import random
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from ctypes import wintypes
from pathlib import Path

import make_jobs

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
PORT = 25599
PLAYER = "capture"
JAVA = Path(os.environ.get("APPDATA", "")) / (
    ".minecraft/runtime/java-runtime-delta/windows/java-runtime-delta/bin/java.exe")


def fetch(url, path, sha1=None):
    if not path.exists() or (sha1 and hashlib.sha1(path.read_bytes()).hexdigest() != sha1):
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if sha1 and hashlib.sha1(data).hexdigest() != sha1:
            raise RuntimeError(f"checksum mismatch: {url}")
        path.write_bytes(data)
    return path


def install(version, cache):
    """Client, server, libraries, natives and assets of one version. Returns what launching needs."""
    manifest = json.loads(urllib.request.urlopen(MANIFEST, timeout=60).read())
    entry = next(v for v in manifest["versions"] if v["id"] == version)
    meta = json.loads(urllib.request.urlopen(entry["url"], timeout=60).read())
    client = fetch(meta["downloads"]["client"]["url"], cache / "client.jar",
                   meta["downloads"]["client"]["sha1"])
    server = fetch(meta["downloads"]["server"]["url"], cache / "server.jar",
                   meta["downloads"]["server"]["sha1"])
    classpath, natives = [], cache / "natives"
    for library in meta["libraries"]:
        rules = library.get("rules", [])
        allowed = not rules
        for rule in rules:
            if rule.get("os", {}).get("name", "windows") == "windows":
                allowed = rule["action"] == "allow"
        if not allowed:
            continue
        downloads = library["downloads"]
        if "artifact" in downloads:
            item = downloads["artifact"]
            classpath.append(fetch(item["url"], cache / "libraries" / item["path"], item["sha1"]))
        native = library.get("natives", {}).get("windows")
        if native:
            item = downloads["classifiers"][native.replace("${arch}", "64")]
            jar = fetch(item["url"], cache / "libraries" / item["path"], item["sha1"])
            with zipfile.ZipFile(jar) as archive:
                for name in archive.namelist():
                    if name.endswith(".dll"):
                        archive.extract(name, natives)
    assets = cache / "assets"
    index = meta["assetIndex"]
    listing = json.loads(fetch(index["url"], assets / "indexes" / f"{index['id']}.json",
                               index["sha1"]).read_text())
    for item in listing["objects"].values():
        digest = item["hash"]
        fetch(f"https://resources.download.minecraft.net/{digest[:2]}/{digest}",
              assets / "objects" / digest[:2] / digest, digest)
    return client, server, classpath + [client], natives, assets, index["id"]


class Server:
    def __init__(self, jar, folder):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "eula.txt").write_text("eula=true\n")
        (folder / "server.properties").write_text(
            f"online-mode=false\nserver-ip=127.0.0.1\nserver-port={PORT}\nlevel-type=flat\n"
            "generate-structures=false\nspawn-protection=0\nview-distance=8\nmax-tick-time=-1\n"
            "spawn-monsters=false\nspawn-animals=false\ndifficulty=peaceful\n")
        self.process = subprocess.Popen(
            [str(JAVA), "-Xmx2G", "-jar", str(jar), "nogui"], cwd=folder, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.lines = queue.Queue()
        threading.Thread(target=lambda: [self.lines.put(x) for x in self.process.stdout],
                         daemon=True).start()
        self.marks = 0

    def wait_for(self, text, seconds=180):
        deadline = time.time() + seconds
        while time.time() < deadline:
            try:
                line = self.lines.get(timeout=1)
            except queue.Empty:
                if self.process.poll() is not None:
                    break
                continue
            if text in line:
                return line
        raise RuntimeError(f"the server never printed {text!r}")

    def run(self, commands):
        """Send the commands and wait until they have all been carried out."""
        self.marks += 1
        for command in list(commands) + [f"say mark{self.marks}."]:
            self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        self.wait_for(f"mark{self.marks}.")


def scene(job):
    """Commands that build the platform of one job (same kinds of ground as the capture mod)."""
    rng = random.Random(job["sceneSeed"])
    x, y, z, radius = job["x"], job["y"], job["z"], job.get("radius", 24)
    low, high = (x - radius, z - radius), (x + radius, z + radius)

    def fill(y0, y1, block):
        return f"fill {low[0]} {y0} {low[1]} {high[0]} {y1} {high[1]} minecraft:{block}"

    commands = [fill(y - 3, y - 1, "dirt"), fill(y, y, "grass_block"), fill(y + 1, y + 2, "air")]
    angle = rng.random() * 6.283
    others = ["grass_path", "dirt", "sand"]
    patches = {}
    for dx in range(-radius, radius + 1):
        for dz in range(-radius, radius + 1):
            raised = rng.random() < job.get("relief", 0)
            plant = rng.random() < job.get("plants", 0)
            key = (dx >> 1, dz >> 1)
            if key not in patches:
                patch = random.Random(f"{job['sceneSeed']} {key}")
                patches[key] = (others[patch.randrange(3)]
                                if patch.random() < job.get("mix", 0) else "grass_block")
            surface, top = patches[key], y + raised
            if job.get("terrace"):
                side = dx * math.cos(angle) + dz * math.sin(angle)
                top = y + 1 if side > 4 else y - 1 if side < -4 else top
            column = f"{x + dx} %d {z + dz} minecraft:%s"
            if top > y:
                commands.append("setblock " + column % (y, "dirt"))
            if top < y:
                commands.append("setblock " + column % (y, "air"))
            if top != y or surface != "grass_block":
                commands.append("setblock " + column % (top, surface))
            if plant and surface == "grass_block":
                commands.append("setblock " + column % (top + 1, "grass"))
    return commands


def window_of(pid):
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(handle, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(handle):
            title = ctypes.create_unicode_buffer(200)
            user32.GetWindowTextW(handle, title, 200)
            if "Minecraft" in title.value:
                found.append(handle)
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def press(window, key, scancode):
    """Send one key to the window without needing it to have the focus."""
    down = 1 | (scancode << 16)
    ctypes.windll.user32.PostMessageW(window, 0x100, key, down)
    time.sleep(0.15)
    ctypes.windll.user32.PostMessageW(window, 0x101, key, down | 0xC0000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mc", default="1.13.2")
    parser.add_argument("--cache", default=str(ROOT / "data" / "vanilla"))
    parser.add_argument("--accept-eula", action="store_true", required=True)
    args = parser.parse_args()

    cache = Path(args.cache) / args.mc
    client, server_jar, classpath, natives, assets, asset_index = install(args.mc, cache)
    jobs = make_jobs.versions(random.Random(args.seed))
    out = ROOT / "data" / args.set
    out.mkdir(parents=True, exist_ok=True)

    game = cache / "game"
    shutil.rmtree(game, ignore_errors=True)
    game.mkdir(parents=True)
    # fov:0.0 is the default 70 degrees
    (game / "options.txt").write_text(
        "pauseOnLostFocus:false\nsoundCategory_master:0.0\ntutorialStep:none\nbobView:false\n"
        "renderDistance:8\ngamma:0.5\nfov:0.0\n")

    server = Server(server_jar, cache / "server")
    player = None
    try:
        server.wait_for("Done (")
        server.run(["gamerule doDaylightCycle false", "gamerule doWeatherCycle false",
                    "gamerule randomTickSpeed 0", "gamerule doMobSpawning false",
                    "gamerule sendCommandFeedback false", "weather clear", "time set 6000"])
        player = subprocess.Popen(
            [str(JAVA), "-Xmx2G", f"-Djava.library.path={natives}", "-cp",
             os.pathsep.join(map(str, classpath)), "net.minecraft.client.main.Main",
             "--username", PLAYER, "--version", args.mc, "--gameDir", str(game),
             "--assetsDir", str(assets), "--assetIndex", asset_index, "--uuid", "0",
             "--accessToken", "0", "--userType", "legacy", "--width", "1920", "--height", "1017",
             "--server", "127.0.0.1", "--port", str(PORT)],
            cwd=game, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        server.wait_for("joined the game")
        time.sleep(8)
        window = window_of(player.pid)
        if not window:
            raise RuntimeError("the game window was not found")
        server.run([f"gamemode spectator {PLAYER}"])
        press(window, 0x70, 0x3B)  # F1: hide the HUD

        for number, job in enumerate(jobs):
            feet = job["y"] + 1 + job["camHeight"] - 1.62
            x, z = job["x"] + job["camX"], job["z"] + job["camZ"]
            teleport = (f"tp {PLAYER} {x:.3f} {feet:.3f} {z:.3f} {job['yaw']} {job['pitch']}")
            server.run([teleport])
            time.sleep(2)  # the chunks have to exist before they can be filled
            server.run(scene(job))
            server.run([teleport])
            time.sleep(7)
            shots = game / "screenshots"
            before = set(shots.glob("*.png"))
            press(window, 0x71, 0x3C)  # F2
            for _ in range(100):
                time.sleep(0.2)
                new = set(shots.glob("*.png")) - before
                if new:
                    break
            else:
                raise RuntimeError("F2 produced no screenshot")
            time.sleep(0.5)
            shutil.copy(new.pop(), out / f"{job['name']}.png")
            truth = {"version": args.mc, "camera": [round(x, 3), round(feet, 3) + 1.62, round(z, 3)],
                     "yaw": job["yaw"], "pitch": job["pitch"],
                     "fov": 70 * 1.1,  # the view widens while flying
                     "ground": job["y"], "blocks": []}
            (out / f"{job['name']}.json").write_text(json.dumps(truth))
            print(f"{number + 1}/{len(jobs)} {job['name']}", flush=True)
    finally:
        if player:
            player.kill()
        try:
            server.process.stdin.write("stop\n")
            server.process.stdin.flush()
            server.process.wait(60)
        except Exception:
            server.process.kill()


if __name__ == "__main__":
    main()
