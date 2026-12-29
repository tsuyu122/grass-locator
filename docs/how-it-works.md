# How it works

## 1. The signal

Minecraft draws grass, dirt, sand, stone, netherrack and a few other blocks in one of several
orientations, so that large surfaces do not look like wallpaper. The choice is not random: it is a
function of the block position alone. With Java `int` and `long` arithmetic:

```
l    = (long)(x * 3129871) ^ (long)z * 116129781 ^ y
l    = l * l * 42317861 + l * 11
seed = l >> 16
```

`java.util.Random(seed)` then gives a number from 0 to 15: `abs((int) nextLong()) % 16` up to
1.21.1, `nextInt(16)` from 1.21.2 on. Each block model maps that number to a quarter turn or a
mirroring of its top face.

The world seed does not appear anywhere. One block read from a picture is worth at most 2 bits, so
`n` blocks cut the candidates by about `4^n`. A square of ±100 000 blocks, over about a hundred
heights and four camera directions, is about 1.8 × 10^13 candidates, or 44 bits. Some thirty
clean blocks are enough.

## Blocks that are read

| `--blocks` | Blocks read | What varies on the top face |
|---|---|---|
| `ground` | grass, dirt path (1.14+), dirt, sand | quarter turns |
| `stone` | stone, deepslate, bedrock | mirrored or not, half turn or not |
| `netherrack` | netherrack | quarter turns (16 model variants) |

The group is guessed from the colours. Netherrack coordinates are Nether coordinates. Deepslate
placed sideways by a player shows another face and is not recognised.

This is what it read in the example screenshot of the README: every outlined block, and which way
its texture was found to point.

![The same screenshot with each block that was read outlined and marked with an arrow](reading.jpg)

A few dozen blocks are far more than enough:

![Chance of a wrong position fitting, falling with the number of blocks read](blocks-needed.png)

## 2. Finding the camera

To read a block we must know where each of its 16 × 16 texels lands on the screen. The camera is a
pinhole with no roll, described by pitch, yaw, vertical field of view `f`, eye height `h` above the
ground, and the position `(x, z)` inside a block. A pixel `(u, v)` of a `W × H` picture looks along

```
r = forward + a · right + b · up,   a = (u + ½ − W/2) / F,   b = −(v + ½ − H/2) / F,
F = (H/2) / tan(f/2)
```

and meets the ground at `t = h / (−r_y)`. The parameters are recovered one group at a time.

**Tilt and field of view.** Texel borders are lines of a square grid on the ground. For a guess of
pitch and FOV, every image edge is carried to the ground plane: with `J = ∂(ground)/∂(pixel)`, the
gradient on the ground `g` solves `Jᵀ g = g_pixel`. When the guess is right the edge directions
fall on two perpendicular axes. The score is the geometric mean of the two peaks of the angle
histogram, which also rejects guesses that squash every edge onto one direction.

**Yaw** is the direction of those axes, up to the quarter turn that the search solves later.

**Eye height.** The grid has a period of 1/16 block. A Fourier transform of the edge positions
along each axis gives that period in units of the eye height, hence the height itself. Its phase
gives the grid offset.

**Block borders.** The grid fixes texels but not which texel starts a block: there are 16 × 16
choices. Each is scored by how well the blocks it defines match the texture.

**Refinement.** Nelder-Mead over all six parameters, maximising the margin by which each visible
block matches its best rotation.

A wrong camera can match a handful of blocks very well, mostly in steep views, so candidates are
ranked by the margin summed over all visible blocks, not by the best few.

## 3. Reading

The ground is a plane, so one perspective warp rectifies all blocks at a height at once. Each block
is reduced to 16 × 16 texels, its mean and linear gradient are removed (the game's smooth lighting
shades one side of a block next to walls), and it is correlated with each possible appearance.
A block is kept if its best correlation is at least 0.3 and leads the second by 0.2. Instead of a
single answer, each appearance gets a penalty `20 · (best − own)`, so that a doubtful block counts
for less than a clear one.

## 4. Search

For every position and orientation the penalties of the observed blocks are summed, and a candidate
is dropped as soon as its sum passes the best found so far. A wrong candidate fails after a few
blocks, so the cost per candidate is nearly constant however many blocks were read. The same loop
runs as an OpenCL kernel and, in Rust, on the CPU.

## 5. Deciding whether to answer

A wrong position sees rotations that are, for this purpose, uniform and independent. The penalty of
block `i` is then one of its four values with probability ¼ each, and the distribution of the total
is the convolution of those four-point distributions:

```
P(penalty ≤ p) = (1/4) Σ_turns [ d_1 * d_2 * … * d_n ](0 … p)
```

The expected number of wrong positions at least as good is `E = P(penalty ≤ p) · N`, with `N` the
number of candidates searched. An answer is given only if `E ≤ 0.01` for the best hit, and the
second hit is not equally convincing. This is exact for the random model (a test compares it with
brute force); it does not cover a systematically wrong reading, such as a resource pack or a wrong
camera. The share of blocks that match exactly is therefore checked too: below 75% the result is
reported as `APPROXIMATE`.

`E` is taken over the whole search area even when only a window of it was actually searched, so
the bar for accepting an answer does not get easier in a restricted run.

## Limits of the method

- Only the ground near the camera has a readable texel grid. A view of the horizon has too few
  pixels per block.
- Each covered block (plants, mobs, the player's hand) is lost information, not wrong information,
  as long as its correlation stays low.
- The method depends on the textures being the vanilla ones.
