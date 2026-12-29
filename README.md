# grass-locator

[![tests](https://github.com/tsuyu122/grass-locator/actions/workflows/tests.yml/badge.svg)](https://github.com/tsuyu122/grass-locator/actions/workflows/tests.yml)

Give it a Minecraft screenshot with some ground in it, get back the world coordinates where it was
taken. Java Edition **1.13 and newer**. No world seed, no F3, no manual labelling.

![A screenshot of grass, sand and dirt path](docs/example.jpg)

```
> grass-locator docs/example.jpg
picture 1920x1017, textures from 1.21.1; calibrating the camera...
camera: pitch 27.2, FOV 89.9, eyes 1.62 blocks above the ground (block match 1.00)
legible blocks: 64 (5 dirt, 55 grass, 2 path, 2 sand)
exact search on gfx1031...

FOUND: x = -76279.6  z = 50562.9, yaw -165.2, pitch 27.2
       y = 134.0 as F3 shows it (standing)
block under the camera: -76280 133 50562
blocks that agree with this position: 100%; wrong positions expected to fit this well: 5.1e-26
```

The game reported `-76279.6 / 134 / 50562.9`, yaw -165.2, for that picture.

It works because the game draws some blocks in one of four ways, chosen by a pure function of the
block's `x, y, z`, the same in every world. Each block read from the picture narrows the positions
about four times, and a GPU tries them all. There is no machine learning in it. The blocks used, the
camera maths and the odds of a false answer are in [docs/how-it-works.md](docs/how-it-works.md).

## Status

Beta (see the [changelog](CHANGELOG.md)). It works on Java Edition 1.13 and newer, and refuses to
answer when the picture does not single out one position. Most of the measurements below come from
staged screenshots; pictures taken in normal play have been checked far less.

## Results

Screenshots taken at known positions, by the capture mod or, for 1.13.2, by the unmodified game.
The program never sees the position.

| Set | Screenshots | Correct | Refused | Wrong |
|---|---|---|---|---|
| Held-out test, 1.21.1 (never used for tuning) | 71 | 69 | 2 | 0 |
| Stone, deepslate, bedrock, netherrack, 1.21.1 | 48 | 46 | 2 | 0 |
| 1.13.2 (unmodified game) | 24 | 23 | 1 | 0 |
| 1.14.4 | 24 | 22 | 2 | 0 |
| 1.15.2 | 24 | 23 | 1 | 0 |
| 1.20.1 | 24 | 24 | 0 | 0 |
| 1.21.2 | 28 | 28 | 0 | 0 |
| 1.21.4 | 28 | 28 | 0 | 0 |
| **Total** | **271** | **263** | **8** | **0** |
| Harder, 1.21.1: HUD on, mobs in view, item in hand | 36 | 33 | 3 | 0 |
| Harder, 1.21.1: The held-out test saved as JPEG, quality 60 | 71 | 68 | 3 | 0 |
| Harder, 1.21.1: 12 of the held-out test, searching the whole +-100 000 area | 12 | 12 | 0 | 0 |

- The rows up to the total are clean scenes. The "Harder" rows reuse or vary 1.21.1 scenes and are
  not part of the total. All scenes are staged by the capture mod or, for 1.13.2, by a script.
- Every refusal is for the same reason: too few blocks could be read for a unique answer.
- To keep the run short, the evaluation searches +-5000 blocks around a point drawn at random near
  the answer (`--window 5000`). The bar for accepting an answer stays that of the full +-100 000
  search. Only the row that says so searches everything.

Charts, search speed, supported versions and tested systems: [docs/results.md](docs/results.md).

## Install

On Windows, the [latest release](https://github.com/tsuyu122/grass-locator/releases/latest) has
`grass-locator-gui.exe` (a window) and `grass-locator.exe` (the command line), with no Python to
install. Everywhere else, install from the source.

You need Python 3.10+, an OpenCL GPU driver (it comes with the normal AMD, Nvidia and Intel
drivers), and the Minecraft version of the screenshot installed: the textures are read from your
own game, none are included here.

```
git clone https://github.com/tsuyu122/grass-locator
cd grass-locator
pip install .
grass-locator screenshot.png
```

`python locate.py screenshot.png` does the same without installing.

### A window instead of the terminal

```
pip install ".[gui]"
grass-locator-gui
```

Open a file, paste with Ctrl+V, or drop a picture on the window.

### Without a GPU

Build the CPU search (needs [Rust](https://rustup.rs)) from a clone and limit the area:

```
cargo build --release --manifest-path core/Cargo.toml
python locate.py screenshot.png --cpu --radius 5000 --y 62 80
```

For an installed package, point `GRASS_CORE` to the built `grass-core` program. The command says
why the GPU cannot be used before it falls back to the CPU. The Windows programs include the CPU
search.

## Usage

```
grass-locator screenshot.png [options]
```

| Option | Meaning |
|---|---|
| `--version 1.20.1` | the version the screenshot is from (default: 1.21.1 or your newest) |
| `--blocks stone` | `ground`, `stone` or `netherrack` (default: guessed) |
| `--radius 30000` | search `\|x\|, \|z\| <= radius` (default 100 000) |
| `--y 60 90` | height of the ground block, if you know it |
| `--corners x,y x,y x,y x,y` | manual calibration: the image corners of one block top, e.g. the black outline of the block under the crosshair |
| `--verbose` | show each calibration attempt |

Set `MINECRAFT_DIR` if your game is not in the default folder.

`--version` matters in one way above all: **1.21.2 changed how the variant is picked**, so a
screenshot read with the other side of that line is not found at first. The command then tries
the other algorithm on its own, which makes such a search take about twice as long.

The exit code is 0 for a `FOUND` answer, 2 for an `APPROXIMATE` one (the position explains too few
of the blocks to be trusted to the block) and 1 when there is no answer.

When there is no answer, the line starting with `FAILED:` says why and what to try.

### What makes a good screenshot

- Ground close to the camera, looking down somewhat. F1 to hide the HUD if you can.
- The more uncovered blocks the better: plants and mobs hide information.
- Full resolution, no shaders, default textures.

It does **not** work on distant landscapes where the camera looks at the horizon: there is no
readable texel grid.

## Limitations

- Java Edition only. Bedrock Edition and Sodium before 0.5 pick variants differently.
- Coordinates within 100 000 blocks of 0,0 by default. Larger areas need more legible blocks and
  take longer.
- Resource packs, shaders and snow break the reading.
- It needs ground close to the camera: a view of the horizon has no readable texel grid.
- Intel GPUs are untested, and so is the GPU search on Apple silicon.

## Development

```
cargo build --release --manifest-path core/Cargo.toml
python -m unittest discover tests          # no Minecraft needed: the ground is rendered in the test
cargo test --release --manifest-path core/Cargo.toml
python tools/bench.py                      # GPU search speed
python tools/make_charts.py                # redraw the pictures in docs/
python tools/check_versions.py             # downloads jars from Mojang into data/
```

`capture-mod/` is a small Fabric mod that takes screenshots with ground truth by itself: it builds
scenes at random coordinates in a throwaway world and records how the game actually drew each
block. It covers 1.14.4 onwards, needs a Java 21 JDK and runs on Windows with:

```
tools\capture.ps1 dev -Seed 1
tools\capture.ps1 v1214 -Seed 55 -Mc 1.21.4
python tools/check_algorithm.py data/dev
python tools/evaluate.py data/dev
```

1.13 has no official mod loader, so `tools/capture_vanilla.py` drives the unmodified game through
a local server instead.

## Credits and notes

- The rotation algorithm was checked against [CoordsFinder](https://github.com/earmarks/CoordsFinder)
  (MIT) and verified against the game.
- Not affiliated with Mojang or Microsoft. Minecraft textures are not distributed here.
- A screenshot can reveal where you are on a server. Keep that in mind before posting one.

## License

[MIT](LICENSE)
