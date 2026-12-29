# Changelog

## 0.1.1 - 2026-12-29

### Fixed

- A missing or unreadable picture, a version older than 1.13, a damaged game jar or a jar without
  block textures (a mod loader profile) now end with a message that says what to do, instead of a
  Python traceback or an internal NumPy error.
- When the GPU cannot be used, the command says why before falling back to the CPU search.
- The messages about a missing version or game folder list what is installed and how to set
  `MINECRAFT_DIR`; the one about a missing CPU search explains `GRASS_CORE`.

### Changed

- The camera position estimate may be 0.25 block off in the tests (seen on an Nvidia Tesla T4, where
  the search was also tried for the first time).
- The release workflow uses actions that run on Node 24.
- Package metadata: project links and classifiers.

## 0.1.0 - 2026-12-24

First release.

- Finds where a Minecraft Java Edition 1.13+ screenshot was taken from the block textures on the
  ground: grass, dirt path, dirt, sand, stone, deepslate, bedrock and netherrack.
- Both block variant algorithms (before and from 1.21.2).
- OpenCL search on the GPU, Rust search on the CPU.
- Command line and window programs, packaged for Windows.
