// Each work-item owns one (x, z) column and walks every y and the four orientations in one flat
// loop: one block evaluation per iteration, moving to the next candidate as soon as the penalty
// is too high. No GPU lane sits waiting for a neighbour to finish a long candidate.

// Offsets are (x, z, level, lut): the lut turns the game's number 0..15 into the appearance 0..3.
inline uint appearance(uint number, int lut) { return (as_uint(lut) >> (2u * number)) & 3u; }

inline uint number_of(int x, int y, int z) {
    const ulong l = (ulong)(long)as_int((uint)x * 3129871u) ^ (ulong)((long)z * 116129781L) ^ (ulong)(long)y;
    const ulong hash = l * (l * 42317861UL + 11UL);  // l*l*42317861 + l*11
    const ulong seed = (ulong)((long)hash >> 16);
    // Only bits 16..47 of (seed ^ 0x5DEECE66D) * 0xBB20B4600A69 + 0x40942DE6BA matter, so the
    // cross products need just 16 bits (mul24 is much faster on GPUs).
    const uint lo = (uint)seed ^ 0xDEECE66Du;
    const uint hi = (uint)(seed >> 32) ^ 0x5u;
    const uint low = lo * 0xB4600A69u;
    const uint sum = low + 0x942DE6BAu;
    const uint high = mul_hi(lo, 0xB4600A69u) + mul24(lo & 0xFFFFu, 0xBB20u)
                    + mul24(hi & 0xFFFFu, 0x0A69u) + 0x40u + (sum < low);
    return abs(as_int((sum >> 16) | (high << 16))) & 15u;
}

// Exact pass: the first `exact_count` blocks (the most reliable ones) must match. The first of
// them sits at offset zero, so a single evaluation tells which orientations are still possible at
// each position; only those are tested further.
__kernel void exact(__constant int4 *offsets,    // [4 * count]: x, z, level, lut per orientation
                    __constant uint *penalties,  // [4 * count]: four 8-bit penalties packed
                    __constant int *bounds,      // [count]: highest penalty after i + 1 blocks
                    __constant uint *expected,   // [4 * count]: appearance read, per orientation
                    const int count, const int exact_count, const int x0, const int z0,
                    const int y0, const int y1, __global int4 *hits, __global int *hit_penalty,
                    volatile __global int *found, const int capacity) {
    const int x = x0 + (int)get_global_id(0);
    const int z = z0 + (int)get_global_id(1);
    int y = y0, turn = 0, i = 0, penalty = 0;
    uint mask = 0, first = 0;  // orientations left to test at this height, first block there
    while (y <= y1) {
        if (!mask) {
            first = appearance(number_of(x, y, z), offsets[0].w);
            mask = (uint)(expected[0] == first) | ((uint)(expected[count] == first) << 1)
                   | ((uint)(expected[2 * count] == first) << 2)
                   | ((uint)(expected[3 * count] == first) << 3);
            if (!mask) {
                y++;
                continue;
            }
            turn = 31 - clz(mask);
            penalty = (penalties[turn * count] >> (8 * first)) & 255u;
            i = 1;
        }
        bool failed = penalty > bounds[i - 1];
        if (!failed && i < count) {
            const int index = turn * count + i;
            const int4 o = offsets[index];
            const uint r = appearance(number_of(x + o.x, y + o.z, z + o.y), o.w);
            penalty += (penalties[index] >> (8 * r)) & 255u;
            failed = (i < exact_count && r != expected[index]) || penalty > bounds[i];
            i++;
        }
        if (failed || i == count) {
            if (!failed) {
                const int slot = atomic_inc(found);
                if (slot < capacity) {
                    hits[slot] = (int4)(x, y, z, turn);
                    hit_penalty[slot] = penalty;
                }
            }
            mask &= ~(1u << turn);
            if (mask) {
                turn = 31 - clz(mask);
                penalty = (penalties[turn * count] >> (8 * first)) & 255u;
                i = 1;
            } else {
                y++;
            }
        }
    }
}

// Tolerant pass: every orientation, any block may be wrong as long as the total stays low.
__kernel void search(__constant int4 *offsets, __constant uint *penalties, __constant int *bounds,
                     const int count, const int x0, const int z0, const int y0, const int y1,
                     __global int4 *hits, __global int *hit_penalty, volatile __global int *found,
                     const int capacity) {
    const int x = x0 + (int)get_global_id(0);
    const int z = z0 + (int)get_global_id(1);
    int y = y0, turn = 0, i = 0, penalty = 0;
    while (y <= y1) {
        const int index = turn * count + i;
        const int4 o = offsets[index];
        const uint r = appearance(number_of(x + o.x, y + o.z, z + o.y), o.w);
        penalty += (penalties[index] >> (8 * r)) & 255u;
        const bool failed = penalty > bounds[i];
        i++;
        if (failed || i == count) {
            if (!failed) {
                const int slot = atomic_inc(found);
                if (slot < capacity) {
                    hits[slot] = (int4)(x, y, z, turn);
                    hit_penalty[slot] = penalty;
                }
            }
            i = 0;
            penalty = 0;
            turn = (turn + 1) & 3;
            y += (turn == 0);
        }
    }
}

// Table pass. The parity of a rotation (odd or even turns) only needs a few low bits of the hash,
// and along 32 aligned heights the hash of a column can be advanced with additions alone. So one
// 32-bit word per column holds the parity of 32 blocks, computed once and then shared by every
// candidate that looks at that column, whatever its offset or orientation.
__kernel void parity(__global uint *table, const int stride, const int x0, const int z0,
                     const int base_y) {
    const int i = get_global_id(0), j = get_global_id(1);
    const ulong column = (ulong)(long)as_int((uint)(x0 + i) * 3129871u)
                         ^ (ulong)((long)(z0 + j) * 116129781L);
    const ulong l = (column ^ (ulong)(long)base_y) & ~31UL;  // base_y is a multiple of 32
    ulong hash = l * (l * 42317861UL + 11UL);
    ulong delta = (2UL * l + 1UL) * 42317861UL + 11UL;
    const uint low = (uint)column & 31u;  // height base_y + t has hash number t ^ low
    uint word = 0;
    for (uint d = 0; d < 32; d++) {
        const uint seed = (uint)(hash >> 16) & 0x1FFFFu;
        // bit 16 of (seed ^ 0x5DEECE66D) * 0xBB20B4600A69 + 0x40942DE6BA
        word |= ((mul24(seed ^ 0xE66Du, 0x0A69u) + 0x1E6BAu) >> 16 & 1u) << (d ^ low);
        hash += delta;
        delta += 2UL * 42317861UL;
    }
    table[j * stride + i] = word;
}

// Netherrack's parity depends on the third bit of |number|, which needs the whole number.
__kernel void parity_netherrack(__global uint *table, const int stride, const int x0, const int z0,
                                const int base_y) {
    const int i = get_global_id(0), j = get_global_id(1);
    const ulong column = (ulong)(long)as_int((uint)(x0 + i) * 3129871u)
                         ^ (ulong)((long)(z0 + j) * 116129781L);
    const ulong l = (column ^ (ulong)(long)base_y) & ~31UL;
    ulong hash = l * (l * 42317861UL + 11UL);
    ulong delta = (2UL * l + 1UL) * 42317861UL + 11UL;
    const uint low = (uint)column & 31u;
    uint word = 0;
    for (uint d = 0; d < 32; d++) {
        const ulong seed = (ulong)((long)hash >> 16);
        const uint lo = (uint)seed ^ 0xDEECE66Du;
        const uint hi = (uint)(seed >> 32) ^ 0x5u;
        const uint sum = lo * 0xB4600A69u + 0x942DE6BAu;
        const uint high = mul_hi(lo, 0xB4600A69u) + mul24(lo & 0xFFFFu, 0xBB20u)
                        + mul24(hi & 0xFFFFu, 0x0A69u) + 0x40u + (sum < 0x942DE6BAu);
        word |= (abs(as_int((sum >> 16) | (high << 16))) >> 2 & 1u) << (d ^ low);
        hash += delta;
        delta += 2UL * 42317861UL;
    }
    table[j * stride + i] = word;
}

// Keeps the (position, orientation) pairs whose `filter_count` blocks on the reference level have
// the parity that was read, then checks the survivors in full.
__kernel void match(__global const uint *table, const int stride, const int pad,
                    __constant int4 *filter,   // [4 * filter_count]: x, z, parity, 0 per orientation
                    const int filter_count, __constant int4 *offsets, __constant uint *penalties,
                    __constant int *bounds, const int count, const int x0, const int z0,
                    const int base_y, const int y0, const int y1, __global int4 *hits,
                    __global int *hit_penalty, volatile __global int *found, const int capacity) {
    const int i = get_global_id(0), j = get_global_id(1);
    const int x = x0 + i, z = z0 + j;
    const int centre = (j + pad) * stride + (i + pad);
    uint heights = 0xFFFFFFFFu;  // which of base_y .. base_y + 31 lie in [y0, y1]
    if (y0 > base_y) heights &= 0xFFFFFFFFu << (y0 - base_y);
    if (y1 < base_y + 31) heights &= 0xFFFFFFFFu >> (base_y + 31 - y1);
    for (int turn = 0; turn < 4; turn++) {
        uint alive = heights;
        for (int b = 0; alive && b < filter_count; b++) {
            const int4 f = filter[turn * filter_count + b];
            alive &= table[centre + f.y * stride + f.x] ^ (f.z ? 0u : 0xFFFFFFFFu);
        }
        while (alive) {
            const int t = 31 - clz(alive);
            alive ^= 1u << t;
            const int y = base_y + t;
            int penalty = 0, k = 0;
            for (; k < count; k++) {
                const int4 o = offsets[turn * count + k];
                const uint r = appearance(number_of(x + o.x, y + o.z, z + o.y), o.w);
                penalty += (penalties[turn * count + k] >> (8 * r)) & 255u;
                if (penalty > bounds[k]) break;
            }
            if (k == count) {
                const int slot = atomic_inc(found);
                if (slot < capacity) {
                    hits[slot] = (int4)(x, y, z, turn);
                    hit_penalty[slot] = penalty;
                }
            }
        }
    }
}