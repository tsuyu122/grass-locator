"""Reference implementation of the block-top rotation (Java Edition 1.13 to 1.21.1).

The fast versions live in core/src/main.rs (CPU) and locator/search.cl (GPU); the tests keep the
three in agreement. Algorithm reference: CoordsFinder (MIT), https://github.com/earmarks/CoordsFinder
"""

MASK64 = (1 << 64) - 1


def rotation(x, y, z):
    """Number of 90 degree turns (0..3) of the top face of the block at x, y, z."""
    low = (x * 3129871) & 0xFFFFFFFF
    low = low - (1 << 32) if low >= 1 << 31 else low  # Java int overflow
    value = ((low ^ (z * 116129781) ^ y) & MASK64)
    value = (value * value * 42317861 + value * 11) & MASK64
    signed = value - (1 << 64) if value >= 1 << 63 else value
    seed = (signed >> 16) & MASK64
    state = ((seed ^ 0x5DEECE66D) * 0xBB20B4600A69 + 0x40942DE6BA) & MASK64
    number = (state >> 16) & 0xFFFFFFFF
    number = number - (1 << 32) if number >= 1 << 31 else number
    return abs(number) % 4
