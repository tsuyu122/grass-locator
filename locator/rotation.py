"""Reference implementation of the block variant pick (Java Edition 1.13 onwards).

The fast versions live in core/src/main.rs (CPU) and locator/search.cl (GPU); the tests keep the
three in agreement. Algorithm reference: CoordsFinder (MIT), https://github.com/earmarks/CoordsFinder
"""

MASK64 = (1 << 64) - 1


def variant(x, y, z, modern=False):
    """The number the game picks a model variant with, modulo 16."""
    low = (x * 3129871) & 0xFFFFFFFF
    low = low - (1 << 32) if low >= 1 << 31 else low  # Java int overflow
    value = ((low ^ (z * 116129781) ^ y) & MASK64)
    value = (value * value * 42317861 + value * 11) & MASK64
    signed = value - (1 << 64) if value >= 1 << 63 else value
    seed = (signed >> 16) & MASK64
    if modern:  # 1.21.2 on: nextInt, the top bits of the first step
        return (((seed ^ 0x5DEECE66D) * 0x5DEECE66D + 0xB) >> 44) & 15
    # before: nextLong truncated to int, then abs and modulo
    state = ((seed ^ 0x5DEECE66D) * 0xBB20B4600A69 + 0x40942DE6BA) & MASK64
    number = (state >> 16) & 0xFFFFFFFF
    number = number - (1 << 32) if number >= 1 << 31 else number
    return abs(number) % 16


def rotation(x, y, z, modern=False):
    """Which of 4 variants the block at x, y, z uses (for most blocks: 90 degree turns)."""
    number = variant(x, y, z, modern)
    return number >> 2 if modern else number % 4
