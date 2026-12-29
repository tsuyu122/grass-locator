# Results and tested systems

The table of screenshots located, and how it was measured, is in the
[README](../README.md#results). The counts per clean test set are also in
[results.json](results.json).

![Share of screenshots located correctly or refused, per test set](results.png)

## Search speed

Search speed decides how long a full search takes.

![Positions tested per second on CPU and GPU](speed.png)

A full +-100 000 search of one height band takes well under a minute on the GPU, and stops early
once the answer is clear.

## Supported versions

| Versions | How they were checked |
|---|---|
| 1.14.4, 1.15.2, 1.20.1, 1.21.1, 1.21.2, 1.21.4 | screenshots with ground truth from the game: every recorded block face matches |
| 1.13.2 | screenshots from the unmodified game, taken at known positions |
| 1.16.5 | real player screenshots located correctly |
| 1.13 to 1.21.11, 26.3, 26.4.1 (see `tools/check_versions.py`) | static check of the official jar: variant lists, textures, position hash |

## Where the search runs

| System | GPU (OpenCL) search | CPU search |
|---|---|---|
| Windows, AMD RX 6750 XT | used daily | tested in CI |
| Linux | kernels tested in CI with PoCL (OpenCL on the CPU) | tested in CI |
| macOS, Intel | kernels tested in CI with Apple's OpenCL on the CPU | tested in CI |
| macOS, Apple silicon | untested | tested in CI |
| Linux, Nvidia Tesla T4 | unit tests and 3 test-player screenshots (full area) found the right block | |
| Intel GPUs | **untested** | |

To check yours, run `python tools/bench.py` from a clone: every line must say `ok`.
