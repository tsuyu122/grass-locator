# grass-locator

Give it a Minecraft screenshot with some ground in it, get back the world coordinates where it was
taken. Java Edition **1.13 to 1.21.1**.

```
> python locate.py screenshot.png
picture 2559x1439; calibrating the camera...
camera: pitch 33.3, FOV 110.1, eyes 2.27 blocks above the ground (block match 0.99)
legible blocks: 64 (41 grass, 18 path, 5 sand)
exact search on gfx1031...

FOUND: x = <x>  z = <z>, yaw -34.9, pitch 33.3
       y = 64.0 as F3 shows it (sneaking)
```

No world seed, no F3, no manual labelling.

## Why it works

The game draws some blocks in one of four ways, chosen by a pure function of the block's
`x, y, z`. It is the same in every world and every seed, and for blocks a player placed too.
Each block you can read gives 2 bits, so a few dozen of them single out one position among
trillions.

| `--blocks` | Blocks read | What varies on the top face |
|---|---|---|
| `ground` | grass, dirt path, dirt, sand | quarter turns |
| `stone` | stone, deepslate, bedrock | mirrored or not, half turn or not |
| `netherrack` | netherrack | quarter turns (16 model variants) |

The group is guessed from the colours. Netherrack coordinates are Nether coordinates. Deepslate
placed sideways by a player shows another face and is not recognised.

1. **Calibrate**: find pitch, yaw, FOV and eye height from the texel grid of the ground.
2. **Read**: un-project every block top and compare it with the four rotations, on several heights.
3. **Search**: try every position and orientation on the GPU, nearest to 0,0 first.
4. **Decide**: answer only if it is very unlikely that another position fits as well by chance.

There is no machine learning in it: the textures and the algorithm are known exactly.

## Install

Python 3.11+, an OpenCL GPU driver, and the Minecraft version of the screenshot installed (the
textures are read from your own jar; none are included here).

```
pip install -r requirements.txt
python locate.py screenshot.png
```

Without a GPU, build the CPU fallback (Rust) and use `--cpu` with a small `--radius`:

```
cargo build --release --manifest-path core/Cargo.toml
python locate.py screenshot.png --cpu --radius 5000 --y 62 80
```

## Options

| Option | Meaning |
|---|---|
| `--version 1.20.1` | which installed jar to take textures from (default 1.21.1) |
| `--blocks stone` | `ground`, `stone` or `netherrack` (default: guessed) |
| `--radius 30000` | search `\|x\|, \|z\| <= radius` (default 100 000) |
| `--y 60 90` | height of the ground block, if you know it |
| `--corners x,y x,y x,y x,y` | manual calibration: the image corners of one grass block, e.g. the black outline of the block under the crosshair |
| `--verbose` | show each calibration attempt |

Set `MINECRAFT_DIR` if your game is not in the default folder.

## What makes a good screenshot

- Ground close to the camera, looking down somewhat, F1 to hide the HUD if possible.
- The more uncovered blocks the better: plants and mobs hide information.
- Full resolution, no shaders, default textures.

It does **not** work on distant landscapes where grass covers the ground and the camera looks at
the horizon: there is no readable texel grid.

## Limits

- Java Edition 1.13 to 1.21.1 only. 1.21.2 changed how the rotation is derived, and Bedrock and
  older Sodium versions use other algorithms.
- Validated against the real game on 1.21.1 only.
- Coordinates within 100 000 blocks of 0,0 by default. Larger areas need more legible blocks and
  take longer.
- Resource packs, shaders and snow break the reading.

## Measured results

Every block the game drew in the captured data matches the algorithm: 247,770 top faces of the eight
blocks on 1.21.1, with no mismatch. An end-to-end accuracy table for the current
code is still being measured.

On an RX 6750 XT a GPU search tests 200 to 400 billion positions per second.

## Development

```
python -m unittest discover tests          # no Minecraft needed: the ground is rendered in the test
cargo test --release --manifest-path core/Cargo.toml
```

`capture-mod/` is a small Fabric mod that takes screenshots with ground truth by itself:
it builds scenes at random coordinates in a throwaway world and records the rotations the game
actually drew. It needs a Java 21 JDK and runs on Windows with:

```
tools\capture.ps1 dev -Seed 1
python tools/check_algorithm.py data/dev
python tools/evaluate.py data/dev
```

## Credits and notes

- The rotation algorithm was checked against [CoordsFinder](https://github.com/earmarks/CoordsFinder)
  (MIT) and verified against the game.
- Not affiliated with Mojang or Microsoft. Minecraft textures are not distributed here.
- A screenshot can reveal where you are on a server. Keep that in mind before posting one.
