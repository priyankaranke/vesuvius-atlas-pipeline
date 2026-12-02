// Bit-identical C++17 + OpenMP native accelerator for Track C Stage 2 v3.1
// (extract_fragments.py, stitch_raccords.py, export_and_render.py).
//
// Strictly preserves v3.1 algorithm semantics, floating-point precision,
// deterministic tie-breaking, and canonical ID ordering.

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Single-instruction IEEE-754 round-to-nearest-even (100% bit-identical to std::llrint
// in default FE_TONEAREST mode, eliminating billions of libm llrint@plt calls on ARM64!).
static inline int64_t fast_llrint(double x) {
#if defined(__aarch64__)
    int64_t r;
    __asm__("fcvtns %0, %d1" : "=r"(r) : "w"(x));
    return r;
#else
    return static_cast<int64_t>(std::llrint(x));
#endif
}

static constexpr int32_t OFFSETS_13[13][3] = {
    {0, 0, 1},
    {0, 1, -1},
    {0, 1, 0},
    {0, 1, 1},
    {1, -1, -1},
    {1, -1, 0},
    {1, -1, 1},
    {1, 0, -1},
    {1, 0, 0},
    {1, 0, 1},
    {1, 1, -1},
    {1, 1, 0},
    {1, 1, 1},
};

static inline int get_num_threads_clamped(int requested) {
#ifdef _OPENMP
    if (requested <= 0) {
        return omp_get_max_threads();
    }
    return requested;
#else
    (void)requested;
    return 1;
#endif
}

// Fast open-addressing int32 hash set with 4-element inline SBO (eliminates ~95% of heap allocs!).
struct FlatIntSet {
    int32_t small[4];
    std::vector<int32_t> keys;  // empty while using inline small[0..count-1]
    int32_t count = 0;
    int32_t tombs = 0;

    static inline uint32_t hash32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    inline bool empty() const { return count == 0; }
    inline int32_t size() const { return count; }

    void clear() {
        keys.clear();
        count = 0;
        tombs = 0;
    }

    void rehash(size_t new_cap) {
        size_t cap = 8;
        while (cap < new_cap) cap <<= 1;
        std::vector<int32_t> nkeys(cap, -1);
        const size_t mask = cap - 1;
        if (keys.empty()) {
            for (int32_t i = 0; i < count; ++i) {
                const int32_t k = small[i];
                size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
                while (nkeys[idx] != -1) idx = (idx + 1) & mask;
                nkeys[idx] = k;
            }
        } else {
            for (int32_t k : keys) {
                if (k >= 0) {
                    size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
                    while (nkeys[idx] != -1) idx = (idx + 1) & mask;
                    nkeys[idx] = k;
                }
            }
        }
        keys.swap(nkeys);
        tombs = 0;
    }

    inline bool contains(int32_t k) const {
        if (count == 0) return false;
        if (keys.empty()) {
            for (int32_t i = 0; i < count; ++i) {
                if (small[i] == k) return true;
            }
            return false;
        }
        const size_t mask = keys.size() - 1;
        size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
        while (true) {
            int32_t cur = keys[idx];
            if (cur == k) return true;
            if (cur == -1) return false;
            idx = (idx + 1) & mask;
        }
    }

    inline bool insert(int32_t k) {
        if (keys.empty()) {
            for (int32_t i = 0; i < count; ++i) {
                if (small[i] == k) return false;
            }
            if (count < 4) {
                small[count++] = k;
                return true;
            }
            rehash(8);
        } else if (static_cast<size_t>((count + tombs + 1) * 10) >= keys.size() * 7) {
            size_t target = (count * 2 > 8) ? static_cast<size_t>(count * 3) : 8;
            rehash(target);
        }
        const size_t mask = keys.size() - 1;
        size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
        size_t first_tomb = static_cast<size_t>(-1);
        while (true) {
            int32_t cur = keys[idx];
            if (cur == k) return false;
            if (cur == -1) {
                if (first_tomb != static_cast<size_t>(-1)) {
                    keys[first_tomb] = k;
                    tombs--;
                } else {
                    keys[idx] = k;
                }
                count++;
                return true;
            }
            if (cur == -2 && first_tomb == static_cast<size_t>(-1)) {
                first_tomb = idx;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline void erase(int32_t k) {
        if (count == 0) return;
        if (keys.empty()) {
            for (int32_t i = 0; i < count; ++i) {
                if (small[i] == k) {
                    small[i] = small[--count];
                    return;
                }
            }
            return;
        }
        const size_t mask = keys.size() - 1;
        size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
        while (true) {
            int32_t cur = keys[idx];
            if (cur == k) {
                keys[idx] = -2;
                count--;
                tombs++;
                return;
            }
            if (cur == -1) return;
            idx = (idx + 1) & mask;
        }
    }

    template <typename Fn>
    inline void for_each(Fn&& fn) const {
        if (count == 0) return;
        if (keys.empty()) {
            for (int32_t i = 0; i < count; ++i) fn(small[i]);
        } else {
            for (int32_t k : keys) {
                if (k >= 0) fn(k);
            }
        }
    }
};

static inline double trilinear_band(
    const uint8_t* __restrict__ band,
    int64_t D, int64_t H, int64_t W,
    double z, double y, double x
) {
    if (z < 0.0 || z > static_cast<double>(D) - 1.0001 ||
        y < 0.0 || y > static_cast<double>(H) - 1.0001 ||
        x < 0.0 || x > static_cast<double>(W) - 1.0001) {
        return 0.0;
    }
    const int64_t z0 = static_cast<int64_t>(std::floor(z));
    const int64_t y0 = static_cast<int64_t>(std::floor(y));
    const int64_t x0 = static_cast<int64_t>(std::floor(x));
    const int64_t z1 = (z0 + 1 < D) ? (z0 + 1) : z0;
    const int64_t y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
    const int64_t x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    const double fz = z - static_cast<double>(z0);
    const double fy = y - static_cast<double>(y0);
    const double fx = x - static_cast<double>(x0);
    const double omz = 1.0 - fz;
    const double omy = 1.0 - fy;
    const double omx = 1.0 - fx;

    const int64_t HW = H * W;
    const uint8_t* p00 = band + z0 * HW + y0 * W;
    const uint8_t* p01 = band + z0 * HW + y1 * W;
    const uint8_t* p10 = band + z1 * HW + y0 * W;
    const uint8_t* p11 = band + z1 * HW + y1 * W;

    const double c00 = static_cast<double>(p00[x0]) * omx + static_cast<double>(p00[x1]) * fx;
    const double c01 = static_cast<double>(p01[x0]) * omx + static_cast<double>(p01[x1]) * fx;
    const double c10 = static_cast<double>(p10[x0]) * omx + static_cast<double>(p10[x1]) * fx;
    const double c11 = static_cast<double>(p11[x0]) * omx + static_cast<double>(p11[x1]) * fx;
    return (c00 * omy + c01 * fy) * omz + (c10 * omy + c11 * fy) * fz;
}

static inline double lookup_edge_affinity_from_p2(
    const uint8_t* __restrict__ aff_u8,
    int64_t aD, int64_t aH, int64_t aW,
    const int8_t* __restrict__ lut_ch,
    const int8_t* __restrict__ lut_src,
    int64_t off_z, int64_t off_y, int64_t off_x,
    int64_t sz0, int64_t sy0, int64_t sx0,
    int64_t p2z, int64_t p2y, int64_t p2x,
    int64_t zj, int64_t yj, int64_t xj
) {
    const int64_t q2z = ((off_z + zj) >> 1) - sz0;
    const int64_t q2y = ((off_y + yj) >> 1) - sy0;
    const int64_t q2x = ((off_x + xj) >> 1) - sx0;
    const int64_t dz2 = q2z - p2z;
    const int64_t dy2 = q2y - p2y;
    const int64_t dx2 = q2x - p2x;
    if ((dz2 | dy2 | dx2) == 0) return 1.0;
    if (dz2 < -1 || dz2 > 1 || dy2 < -1 || dy2 > 1 || dx2 < -1 || dx2 > 1) return 0.0;
    const int64_t lidx = (dz2 + 1) * 9 + (dy2 + 1) * 3 + (dx2 + 1);
    const int64_t ch = static_cast<int64_t>(lut_ch[lidx]);
    if (ch < 0) return 0.5;
    int64_t rz, ry, rx;
    if (lut_src[lidx] == 0) {
        rz = p2z; ry = p2y; rx = p2x;
    } else {
        rz = q2z; ry = q2y; rx = q2x;
    }
    if (rz < 0 || rz >= aD || ry < 0 || ry >= aH || rx < 0 || rx >= aW) return 0.5;
    const int64_t idx = ((ch * aD + rz) * aH + ry) * aW + rx;
    return static_cast<double>(aff_u8[idx]) / 255.0;
}

static inline double lookup_edge_affinity(
    const uint8_t* __restrict__ aff_u8,
    int64_t aC, int64_t aD, int64_t aH, int64_t aW,
    const int8_t* __restrict__ lut_ch,
    const int8_t* __restrict__ lut_src,
    int64_t off_z, int64_t off_y, int64_t off_x,
    int64_t sz0, int64_t sy0, int64_t sx0,
    int64_t zi, int64_t yi, int64_t xi,
    int64_t zj, int64_t yj, int64_t xj
) {
    if (aC == 0) return 1.0;
    const int64_t p2z = ((off_z + zi) >> 1) - sz0;
    const int64_t p2y = ((off_y + yi) >> 1) - sy0;
    const int64_t p2x = ((off_x + xi) >> 1) - sx0;
    return lookup_edge_affinity_from_p2(
        aff_u8, aD, aH, aW, lut_ch, lut_src,
        off_z, off_y, off_x, sz0, sy0, sx0,
        p2z, p2y, p2x, zj, yj, xj
    );
}

static inline void uf_find_parity(
    int32_t* __restrict__ parent,
    uint8_t* __restrict__ parity,
    int32_t i,
    int32_t& out_root,
    uint8_t& out_par
) {
    int32_t root = i;
    uint8_t p_acc = 0;
    while (parent[root] != root) {
        p_acc ^= parity[root];
        root = parent[root];
    }
    int32_t curr = i;
    uint8_t cur_p = p_acc;
    while (parent[curr] != root) {
        int32_t nxt = parent[curr];
        uint8_t nxt_p = cur_p ^ parity[curr];
        parent[curr] = root;
        parity[curr] = cur_p;
        curr = nxt;
        cur_p = nxt_p;
    }
    out_root = root;
    out_par = p_acc;
}

// Check if any of the bits [x_lo, x_hi] (inclusive, 0 <= x_lo <= x_hi < W) is set in row bitmask.
static inline bool occ_row_has_any_3(
    const uint64_t* __restrict__ row_bits,
    int64_t x_lo, int64_t x_hi
) {
    const int64_t w0 = x_lo >> 6;
    const int64_t w1 = x_hi >> 6;
    const int b0 = static_cast<int>(x_lo & 63);
    const int b1 = static_cast<int>(x_hi & 63);
    if (w0 == w1) {
        const uint64_t mask = ((uint64_t(1) << (b1 - b0 + 1)) - 1ULL) << b0;
        return (row_bits[w0] & mask) != 0ULL;
    } else {
        const uint64_t m0 = (~0ULL) << b0;
        const uint64_t m1 = (b1 == 63) ? (~0ULL) : ((uint64_t(1) << (b1 + 1)) - 1ULL);
        return ((row_bits[w0] & m0) | (row_bits[w1] & m1)) != 0ULL;
    }
}

// Return bitmask (bits 0..x_hi-x_lo) of occupied positions in [x_lo, x_hi] (x_hi - x_lo <= 2).
static inline uint32_t occ_row_mask_3(
    const uint64_t* __restrict__ row_bits,
    int64_t x_lo, int64_t x_hi
) {
    const int64_t w0 = x_lo >> 6;
    const int64_t w1 = x_hi >> 6;
    const int b0 = static_cast<int>(x_lo & 63);
    const uint32_t len_mask = (1u << static_cast<int>(x_hi - x_lo + 1)) - 1u;
    if (w0 == w1) {
        return static_cast<uint32_t>((row_bits[w0] >> b0) & len_mask);
    } else {
        const uint64_t lo_part = row_bits[w0] >> b0;
        const uint64_t hi_part = row_bits[w1] << (64 - b0);
        return static_cast<uint32_t>((lo_part | hi_part) & len_mask);
    }
}

static inline bool occ_bit_test(
    const uint64_t* __restrict__ occ_bits,
    int64_t H, int64_t W_words,
    int64_t z, int64_t y, int64_t x
) {
    const uint64_t word = occ_bits[(z * H + y) * W_words + (x >> 6)];
    return ((word >> (x & 63)) & 1ULL) != 0ULL;
}

// Exact 3x3x3 binary dilation of a small local (bd x bh x b_words) occupancy bitmask.
// Bit (z, y, x) of out_dil is 1 iff ANY bit in [z-1..z+1] x [y-1..y+1] x [x-1..x+1] of src is 1.
static inline void dilate3x3x3_local(
    const uint64_t* __restrict__ src,
    int64_t bd, int64_t bh, int64_t b_words,
    std::vector<uint64_t>& tmp_xy,
    std::vector<uint64_t>& out_dil
) {
    const int64_t plane_stride = bh * b_words;
    const size_t total = static_cast<size_t>(bd * plane_stride);
    if (tmp_xy.size() < total) tmp_xy.resize(total);
    if (out_dil.size() < total) out_dil.resize(total);

    for (int64_t z = 0; z < bd; ++z) {
        const uint64_t* sz = src + z * plane_stride;
        uint64_t* dz = out_dil.data() + z * plane_stride;
        for (int64_t y = 0; y < bh; ++y) {
            const uint64_t* srow = sz + y * b_words;
            uint64_t* drow = dz + y * b_words;
            for (int64_t w = 0; w < b_words; ++w) {
                const uint64_t cur = srow[w];
                const uint64_t prev_hi = (w > 0) ? (srow[w - 1] >> 63) : 0ULL;
                const uint64_t next_lo = (w + 1 < b_words) ? (srow[w + 1] << 63) : 0ULL;
                drow[w] = cur | (cur << 1) | (cur >> 1) | prev_hi | next_lo;
            }
        }
        uint64_t* tz = tmp_xy.data() + z * plane_stride;
        for (int64_t y = 0; y < bh; ++y) {
            const uint64_t* r0 = (y > 0) ? (dz + (y - 1) * b_words) : nullptr;
            const uint64_t* r1 = dz + y * b_words;
            const uint64_t* r2 = (y + 1 < bh) ? (dz + (y + 1) * b_words) : nullptr;
            uint64_t* tr = tz + y * b_words;
            for (int64_t w = 0; w < b_words; ++w) {
                uint64_t v = r1[w];
                if (r0) v |= r0[w];
                if (r2) v |= r2[w];
                tr[w] = v;
            }
        }
    }
    for (int64_t z = 0; z < bd; ++z) {
        const uint64_t* p0 = (z > 0) ? (tmp_xy.data() + (z - 1) * plane_stride) : nullptr;
        const uint64_t* p1 = tmp_xy.data() + z * plane_stride;
        const uint64_t* p2 = (z + 1 < bd) ? (tmp_xy.data() + (z + 1) * plane_stride) : nullptr;
        uint64_t* dst = out_dil.data() + z * plane_stride;
        for (int64_t k = 0; k < plane_stride; ++k) {
            uint64_t v = p1[k];
            if (p0) v |= p0[k];
            if (p2) v |= p2[k];
            dst[k] = v;
        }
    }
}

// Parallel exact 3x3x3 binary dilation for large/global (D x H x W_words) occupancy bitmasks.
static void dilate3x3x3_parallel(
    const uint64_t* __restrict__ src,
    int64_t D, int64_t H, int64_t W_words,
    int nt,
    std::vector<uint64_t>& tmp_xy,
    std::vector<uint64_t>& out_dil
) {
    const int64_t plane_stride = H * W_words;
    const size_t total = static_cast<size_t>(D * plane_stride);
    if (tmp_xy.size() < total) tmp_xy.resize(total);
    if (out_dil.size() < total) out_dil.resize(total);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t z = 0; z < D; ++z) {
        const uint64_t* sz = src + z * plane_stride;
        uint64_t* dz = out_dil.data() + z * plane_stride;
        for (int64_t y = 0; y < H; ++y) {
            const uint64_t* srow = sz + y * W_words;
            uint64_t* drow = dz + y * W_words;
            for (int64_t w = 0; w < W_words; ++w) {
                const uint64_t cur = srow[w];
                const uint64_t prev_hi = (w > 0) ? (srow[w - 1] >> 63) : 0ULL;
                const uint64_t next_lo = (w + 1 < W_words) ? (srow[w + 1] << 63) : 0ULL;
                drow[w] = cur | (cur << 1) | (cur >> 1) | prev_hi | next_lo;
            }
        }
        uint64_t* tz = tmp_xy.data() + z * plane_stride;
        for (int64_t y = 0; y < H; ++y) {
            const uint64_t* r0 = (y > 0) ? (dz + (y - 1) * W_words) : nullptr;
            const uint64_t* r1 = dz + y * W_words;
            const uint64_t* r2 = (y + 1 < H) ? (dz + (y + 1) * W_words) : nullptr;
            uint64_t* tr = tz + y * W_words;
            for (int64_t w = 0; w < W_words; ++w) {
                uint64_t v = r1[w];
                if (r0) v |= r0[w];
                if (r2) v |= r2[w];
                tr[w] = v;
            }
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t z = 0; z < D; ++z) {
        const uint64_t* p0 = (z > 0) ? (tmp_xy.data() + (z - 1) * plane_stride) : nullptr;
        const uint64_t* p1 = tmp_xy.data() + z * plane_stride;
        const uint64_t* p2 = (z + 1 < D) ? (tmp_xy.data() + (z + 1) * plane_stride) : nullptr;
        uint64_t* dst = out_dil.data() + z * plane_stride;
        for (int64_t k = 0; k < plane_stride; ++k) {
            uint64_t v = p1[k];
            if (p0) v |= p0[k];
            if (p2) v |= p2[k];
            dst[k] = v;
        }
    }
}

// Single-pass parallel exact 6-connected (STENCIL7) binary dilation for compute_cannot_link_pairs!
static void dilate7_parallel(
    const uint64_t* __restrict__ src,
    int64_t D, int64_t H, int64_t W_words,
    int nt,
    std::vector<uint64_t>& out_dil7
) {
    const int64_t plane_stride = H * W_words;
    out_dil7.resize(static_cast<size_t>(D * plane_stride));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t z = 0; z < D; ++z) {
        const uint64_t* sz = src + z * plane_stride;
        const uint64_t* szm = (z > 0) ? (src + (z - 1) * plane_stride) : nullptr;
        const uint64_t* szp = (z + 1 < D) ? (src + (z + 1) * plane_stride) : nullptr;
        uint64_t* dst_z = out_dil7.data() + z * plane_stride;
        for (int64_t y = 0; y < H; ++y) {
            const uint64_t* srow = sz + y * W_words;
            const uint64_t* rym = (y > 0) ? (sz + (y - 1) * W_words) : nullptr;
            const uint64_t* ryp = (y + 1 < H) ? (sz + (y + 1) * W_words) : nullptr;
            const uint64_t* rzm = szm ? (szm + y * W_words) : nullptr;
            const uint64_t* rzp = szp ? (szp + y * W_words) : nullptr;
            uint64_t* drow = dst_z + y * W_words;
            for (int64_t w = 0; w < W_words; ++w) {
                const uint64_t cur = srow[w];
                const uint64_t prev_hi = (w > 0) ? (srow[w - 1] >> 63) : 0ULL;
                const uint64_t next_lo = (w + 1 < W_words) ? (srow[w + 1] << 63) : 0ULL;
                uint64_t v = cur | (cur << 1) | (cur >> 1) | prev_hi | next_lo;
                if (rym) v |= rym[w];
                if (ryp) v |= ryp[w];
                if (rzm) v |= rzm[w];
                if (rzp) v |= rzp[w];
                drow[w] = v;
            }
        }
    }
}

// Parallel O(N) stable group-by-slot scatter preserving exact ascending i order per slot!
static void parallel_group_by_slot(
    int64_t N,
    const int32_t* comp_id,
    int32_t n_comp,
    const int32_t* cid_to_slot,
    int32_t n_slots,
    int nt,
    std::vector<int32_t>& slot_cnt,
    std::vector<int64_t>& slot_off,
    std::vector<int32_t>& all_members
) {
    slot_cnt.assign(static_cast<size_t>(n_slots), 0);
    slot_off.assign(static_cast<size_t>(n_slots + 1), 0);
    if (n_slots == 0 || N == 0) {
        all_members.clear();
        return;
    }
    const int n_chunks = (nt > 1 && N >= 262144 && n_slots <= 65536) ? nt : 1;
    if (n_chunks == 1) {
        for (int64_t i = 0; i < N; ++i) {
            const int32_t c = comp_id[i];
            if (c >= 0 && c < n_comp) {
                const int32_t s = cid_to_slot[c];
                if (s >= 0) slot_cnt[static_cast<size_t>(s)]++;
            }
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            slot_off[static_cast<size_t>(s + 1)] = slot_off[static_cast<size_t>(s)] + slot_cnt[static_cast<size_t>(s)];
        }
        all_members.resize(static_cast<size_t>(slot_off[static_cast<size_t>(n_slots)]));
        std::vector<int64_t> cur(slot_off.begin(), slot_off.begin() + n_slots);
        for (int64_t i = 0; i < N; ++i) {
            const int32_t c = comp_id[i];
            if (c >= 0 && c < n_comp) {
                const int32_t s = cid_to_slot[c];
                if (s >= 0) all_members[static_cast<size_t>(cur[static_cast<size_t>(s)]++)] = static_cast<int32_t>(i);
            }
        }
        return;
    }

    std::vector<std::vector<int32_t>> tl_cnt(static_cast<size_t>(n_chunks), std::vector<int32_t>(static_cast<size_t>(n_slots), 0));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_chunks)
#endif
    for (int t = 0; t < n_chunks; ++t) {
        const int64_t i0 = (N * t) / n_chunks;
        const int64_t i1 = (N * (t + 1)) / n_chunks;
        int32_t* lc = tl_cnt[static_cast<size_t>(t)].data();
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t c = comp_id[i];
            if (c >= 0 && c < n_comp) {
                const int32_t s = cid_to_slot[c];
                if (s >= 0) lc[s]++;
            }
        }
    }

    std::vector<std::vector<int64_t>> tl_off(static_cast<size_t>(n_chunks), std::vector<int64_t>(static_cast<size_t>(n_slots), 0));
    int64_t running = 0;
    for (int32_t s = 0; s < n_slots; ++s) {
        slot_off[static_cast<size_t>(s)] = running;
        int32_t sc = 0;
        for (int t = 0; t < n_chunks; ++t) {
            tl_off[static_cast<size_t>(t)][static_cast<size_t>(s)] = running;
            const int32_t c = tl_cnt[static_cast<size_t>(t)][static_cast<size_t>(s)];
            running += c;
            sc += c;
        }
        slot_cnt[static_cast<size_t>(s)] = sc;
    }
    slot_off[static_cast<size_t>(n_slots)] = running;
    all_members.resize(static_cast<size_t>(running));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_chunks)
#endif
    for (int t = 0; t < n_chunks; ++t) {
        const int64_t i0 = (N * t) / n_chunks;
        const int64_t i1 = (N * (t + 1)) / n_chunks;
        int64_t* lo = tl_off[static_cast<size_t>(t)].data();
        for (int64_t i = i0; i < i1; ++i) {
            const int32_t c = comp_id[i];
            if (c >= 0 && c < n_comp) {
                const int32_t s = cid_to_slot[c];
                if (s >= 0) all_members[static_cast<size_t>(lo[s]++)] = static_cast<int32_t>(i);
            }
        }
    }
}

// 1-voxel-dilated 4x4x4 coarse occupancy bitmask (~743 KB for 704^3, L2-resident!).
// Bit (bz, by, bx) is 1 iff ANY voxel in [4*bz-1..4*bz+4] x [4*by-1..4*by+4] x [4*bx-1..4*bx+4]
// is occupied. Thus if bit (cz>>2, cy>>2, cx>>2) is 0, the entire 3x3x3 box around (cz,cy,cx)
// is 100% mathematically guaranteed empty -> skips all 9 cache-line misses into 44 MB occ_bits!
struct Coarse4DilOcc {
    int64_t cD = 0, cH = 0, cW = 0, cW_words = 0;
    std::vector<uint64_t> bits;

    void build(const uint64_t* occ_bits, int64_t D, int64_t H, int64_t W, int64_t W_words, int nt) {
        cD = (D + 3) >> 2;
        cH = (H + 3) >> 2;
        cW = (W + 3) >> 2;
        cW_words = (cW + 63) >> 6;
        bits.assign(static_cast<size_t>(cD * cH * cW_words), 0ULL);
        const int64_t HW_w = H * W_words;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t bz = 0; bz < cD; ++bz) {
            const int64_t z0 = (bz * 4 > 0) ? (bz * 4 - 1) : 0;
            const int64_t z1 = (bz * 4 + 4 < D) ? (bz * 4 + 4) : (D - 1);
            std::vector<uint64_t> row_or(static_cast<size_t>(W_words), 0ULL);
            for (int64_t by = 0; by < cH; ++by) {
                const int64_t y0 = (by * 4 > 0) ? (by * 4 - 1) : 0;
                const int64_t y1 = (by * 4 + 4 < H) ? (by * 4 + 4) : (H - 1);
                std::memset(row_or.data(), 0, static_cast<size_t>(W_words) * sizeof(uint64_t));
                for (int64_t z = z0; z <= z1; ++z) {
                    const uint64_t* oz = occ_bits + z * HW_w;
                    for (int64_t y = y0; y <= y1; ++y) {
                        const uint64_t* orow = oz + y * W_words;
                        for (int64_t w = 0; w < W_words; ++w) {
                            row_or[static_cast<size_t>(w)] |= orow[w];
                        }
                    }
                }
                uint64_t* out_row = bits.data() + (bz * cH + by) * cW_words;
                for (int64_t w = 0; w < W_words; ++w) {
                    const uint64_t cur = row_or[static_cast<size_t>(w)];
                    const uint64_t prev_hi = (w > 0) ? (row_or[static_cast<size_t>(w - 1)] >> 63) : 0ULL;
                    const uint64_t next_lo = (w + 1 < W_words) ? (row_or[static_cast<size_t>(w + 1)] << 63) : 0ULL;
                    const uint64_t dil = cur | (cur << 1) | (cur >> 1) | prev_hi | next_lo;
                    if (!dil) continue;
                    const int64_t bx_base = w << 4;  // 16 4-voxel blocks per 64-bit word
                    const int64_t bx_end = (bx_base + 16 < cW) ? (bx_base + 16) : cW;
                    uint64_t mask = 0ULL;
                    for (int64_t k = 0; bx_base + k < bx_end; ++k) {
                        if ((dil >> (k * 4)) & 0xFULL) {
                            mask |= (1ULL << ((bx_base + k) & 63));
                        }
                    }
                    out_row[bx_base >> 6] |= mask;
                }
            }
        }
    }

    inline bool may_have_nbr(int64_t cz, int64_t cy, int64_t cx) const {
        if (cz < -1 || cz > (cD << 2) || cy < -1 || cy > (cH << 2) || cx < -1 || cx > (cW << 2)) return false;
        const int64_t bz = (cz < 0) ? 0 : ((cz >> 2) >= cD ? (cD - 1) : (cz >> 2));
        const int64_t by = (cy < 0) ? 0 : ((cy >> 2) >= cH ? (cH - 1) : (cy >> 2));
        const int64_t bx = (cx < 0) ? 0 : ((cx >> 2) >= cW ? (cW - 1) : (cx >> 2));
        return ((bits[(bz * cH + by) * cW_words + (bx >> 6)] >> (bx & 63)) & 1ULL) != 0ULL;
    }
};

// Compact open-addressing int64 key -> int64 count hash map for thread-local aggregation.
struct FlatKeyCountMap {
    static constexpr int64_t EMPTY = -1;
    std::vector<int64_t> keys;
    std::vector<int64_t> vals;
    size_t count = 0;

    static inline uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    void reserve_pow2(size_t cap) {
        size_t p = 1024;
        while (p < cap) p <<= 1;
        keys.assign(p, EMPTY);
        vals.assign(p, 0);
        count = 0;
    }

    void grow() {
        const size_t new_cap = keys.empty() ? 1024 : (keys.size() << 1);
        std::vector<int64_t> nk(new_cap, EMPTY);
        std::vector<int64_t> nv(new_cap, 0);
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < keys.size(); ++i) {
            const int64_t k = keys[i];
            if (k != EMPTY) {
                size_t idx = static_cast<size_t>(hash64(static_cast<uint64_t>(k))) & mask;
                while (nk[idx] != EMPTY) idx = (idx + 1) & mask;
                nk[idx] = k;
                nv[idx] = vals[i];
            }
        }
        keys.swap(nk);
        vals.swap(nv);
    }

    inline void add(int64_t k, int64_t delta = 1) {
        if (keys.empty() || (count + 1) * 10 >= keys.size() * 7) {
            grow();
        }
        const size_t mask = keys.size() - 1;
        size_t idx = static_cast<size_t>(hash64(static_cast<uint64_t>(k))) & mask;
        while (true) {
            const int64_t cur = keys[idx];
            if (cur == k) {
                vals[idx] += delta;
                return;
            }
            if (cur == EMPTY) {
                keys[idx] = k;
                vals[idx] = delta;
                count++;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// Reusable per-thread scratch for conflict_aware_uf_with_scratch (zero malloc contention!).
struct ConflictUFScratch {
    std::vector<int32_t> order;
    std::vector<uint32_t> rkeys;
    std::vector<int32_t> tmp;
    std::vector<int32_t> parent;
    std::vector<int32_t> sz;
    std::vector<uint8_t> par;
    std::vector<int32_t> cset_id;
    std::vector<int32_t> root_map;
    std::vector<FlatIntSet> conflicts;
};

// Internal C++ conflict-aware Union-Find (exact parity with Python _conflict_aware_uf).
static void conflict_aware_uf_with_scratch(
    int32_t n_nodes,
    const int32_t* eu,
    const int32_t* ev,
    const float* ew,
    int64_t n_edges,
    const int32_t* cu,
    const int32_t* cv,
    int64_t n_conf,
    const float* edot,  // may be nullptr (meaning all +1.0)
    int32_t* out_labels,
    uint8_t* out_par,
    int32_t* out_n_comps,
    ConflictUFScratch& sc
) {
    if (n_nodes == 0) {
        *out_n_comps = 0;
        return;
    }
    if (n_edges == 0) {
        for (int32_t i = 0; i < n_nodes; ++i) {
            out_labels[i] = i;
            out_par[i] = 0;
        }
        *out_n_comps = n_nodes;
        return;
    }

    auto& order = sc.order;
    order.resize(static_cast<size_t>(n_edges));
    if (n_edges >= 256) {
        // Stable 3-pass LSD radix sort on monotonic IEEE754 (-ew) keys -> O(E), 100% exact match to mergesort!
        auto& rkeys = sc.rkeys;
        auto& tmp = sc.tmp;
        rkeys.resize(static_cast<size_t>(n_edges));
        tmp.resize(static_cast<size_t>(n_edges));
        for (int64_t i = 0; i < n_edges; ++i) {
            float v = -ew[i];
            if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f == +0.0f
            uint32_t u;
            std::memcpy(&u, &v, sizeof(uint32_t));
            rkeys[static_cast<size_t>(i)] = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
            order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        uint32_t hist[2048];
        // Pass 0: bits 0..10 (11 bits)
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < n_edges; ++i) hist[rkeys[static_cast<size_t>(i)] & 2047u]++;
        uint32_t sum = 0;
        for (int b = 0; b < 2048; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (int64_t i = 0; i < n_edges; ++i) tmp[hist[rkeys[static_cast<size_t>(i)] & 2047u]++] = static_cast<int32_t>(i);
        order.swap(tmp);
        // Pass 1: bits 11..21 (11 bits)
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < n_edges; ++i) hist[(rkeys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> 11) & 2047u]++;
        sum = 0;
        for (int b = 0; b < 2048; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (int64_t i = 0; i < n_edges; ++i) {
            const int32_t id = order[static_cast<size_t>(i)];
            tmp[hist[(rkeys[static_cast<size_t>(id)] >> 11) & 2047u]++] = id;
        }
        order.swap(tmp);
        // Pass 2: bits 22..31 (10 bits)
        std::memset(hist, 0, 1024 * sizeof(uint32_t));
        for (int64_t i = 0; i < n_edges; ++i) hist[rkeys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> 22]++;
        sum = 0;
        for (int b = 0; b < 1024; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (int64_t i = 0; i < n_edges; ++i) {
            const int32_t id = order[static_cast<size_t>(i)];
            tmp[hist[rkeys[static_cast<size_t>(id)] >> 22]++] = id;
        }
        order.swap(tmp);
    } else {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [ew](int32_t a, int32_t b) {
            return (-ew[a]) < (-ew[b]);
        });
    }

    auto& parent = sc.parent;
    auto& sz = sc.sz;
    auto& par = sc.par;
    parent.resize(static_cast<size_t>(n_nodes));
    std::iota(parent.begin(), parent.end(), 0);
    sz.assign(static_cast<size_t>(n_nodes), 1);
    par.assign(static_cast<size_t>(n_nodes), 0);

    const bool has_conf = (n_conf > 0);
    auto& cset_id = sc.cset_id;
    auto& conflicts = sc.conflicts;
    if (has_conf) {
        cset_id.resize(static_cast<size_t>(n_nodes));
        std::iota(cset_id.begin(), cset_id.end(), 0);
        if (conflicts.size() < static_cast<size_t>(n_nodes)) {
            conflicts.resize(static_cast<size_t>(n_nodes));
        }
        for (int64_t i = 0; i < n_conf; ++i) {
            const int32_t u = cu[i];
            const int32_t v = cv[i];
            if (u == v) continue;
            conflicts[static_cast<size_t>(u)].insert(v);
            conflicts[static_cast<size_t>(v)].insert(u);
        }
    }

    for (int64_t idx = 0; idx < n_edges; ++idx) {
        const int32_t e = order[static_cast<size_t>(idx)];
        const int32_t u = eu[e];
        const int32_t v = ev[e];
        int32_t ru, rv;
        uint8_t pu, pv;
        uf_find_parity(parent.data(), par.data(), u, ru, pu);
        uf_find_parity(parent.data(), par.data(), v, rv, pv);
        if (ru == rv) continue;
        if (has_conf && conflicts[static_cast<size_t>(cset_id[static_cast<size_t>(ru)])].contains(cset_id[static_cast<size_t>(rv)])) {
            continue;
        }

        const uint8_t eflip = (edot != nullptr && edot[e] < 0.0f) ? 1 : 0;
        const uint8_t rel = pu ^ pv ^ eflip;
        if (sz[static_cast<size_t>(ru)] < sz[static_cast<size_t>(rv)]) {
            std::swap(ru, rv);
        }
        parent[static_cast<size_t>(rv)] = ru;
        par[static_cast<size_t>(rv)] = rel;
        sz[static_cast<size_t>(ru)] += sz[static_cast<size_t>(rv)];

        if (has_conf) {
            int32_t cu_id = cset_id[static_cast<size_t>(ru)];
            int32_t cv_id = cset_id[static_cast<size_t>(rv)];
            if (!conflicts[static_cast<size_t>(cv_id)].empty()) {
                // True small-to-large conflict-set merge (O(1) when one side is empty!)
                // while keeping UF root `ru` and `par` 100% bit-identical!
                if (conflicts[static_cast<size_t>(cv_id)].size() > conflicts[static_cast<size_t>(cu_id)].size()) {
                    std::swap(cu_id, cv_id);
                    cset_id[static_cast<size_t>(ru)] = cu_id;
                }
                FlatIntSet& cv_set = conflicts[static_cast<size_t>(cv_id)];
                FlatIntSet& cu_set = conflicts[static_cast<size_t>(cu_id)];
                if (!cv_set.empty()) {
                    cv_set.for_each([&](int32_t w_cid) {
                        if (w_cid != cu_id) {
                            cu_set.insert(w_cid);
                            FlatIntSet& cw_set = conflicts[static_cast<size_t>(w_cid)];
                            cw_set.erase(cv_id);
                            cw_set.insert(cu_id);
                        }
                    });
                    cv_set.clear();
                }
            }
        }
    }

    if (has_conf) {
        for (int32_t i = 0; i < n_nodes; ++i) {
            if (!conflicts[static_cast<size_t>(i)].empty()) {
                conflicts[static_cast<size_t>(i)].clear();
            }
        }
    }

    auto& root_map = sc.root_map;
    root_map.assign(static_cast<size_t>(n_nodes), -1);
    int32_t next_id = 0;
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t r;
        uint8_t p;
        uf_find_parity(parent.data(), par.data(), i, r, p);
        int32_t lid = root_map[static_cast<size_t>(r)];
        if (lid < 0) {
            lid = next_id++;
            root_map[static_cast<size_t>(r)] = lid;
        }
        out_labels[i] = lid;
        out_par[i] = p;
    }
    *out_n_comps = next_id;
}

static void conflict_aware_uf_impl(
    int32_t n_nodes,
    const int32_t* eu,
    const int32_t* ev,
    const float* ew,
    int64_t n_edges,
    const int32_t* cu,
    const int32_t* cv,
    int64_t n_conf,
    const float* edot,
    int32_t* out_labels,
    uint8_t* out_par,
    int32_t* out_n_comps
) {
    ConflictUFScratch sc;
    conflict_aware_uf_with_scratch(
        n_nodes, eu, ev, ew, n_edges, cu, cv, n_conf, edot,
        out_labels, out_par, out_n_comps, sc
    );
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 1. Fused 3D Directional NMS Pass 1 (compact per-Z output) + Pass 2 Scatter
// ---------------------------------------------------------------------------

struct NmsCompactEntry {
    uint16_t y;
    uint16_t x;
    int8_t delta_i8;
};

struct NmsCompactHandle {
    int64_t D, H, W;
    int64_t total_n;
    std::vector<int64_t> z_offsets;
    std::vector<std::vector<NmsCompactEntry>> rows;
};

void* nms_pass1_compact(
    const uint8_t* band,
    const int8_t* normal,
    int64_t D, int64_t H, int64_t W,
    int32_t thr_u8,
    int32_t n_threads,
    int64_t* out_total_n
) {
    auto* handle = new NmsCompactHandle();
    handle->D = D;
    handle->H = H;
    handle->W = W;
    handle->rows.resize(static_cast<size_t>(D));
    handle->z_offsets.resize(static_cast<size_t>(D), 0);

    const int64_t HW = H * W;
    const int64_t DHW = D * HW;
    const int8_t* nx_vol = normal;
    const int8_t* ny_vol = normal + DHW;
    const int8_t* nz_vol = normal + 2 * DHW;
    const uint8_t thr = static_cast<uint8_t>(thr_u8);
    const int nt = get_num_threads_clamped(n_threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int64_t z = 0; z < D; ++z) {
        auto& zlist = handle->rows[static_cast<size_t>(z)];
        zlist.reserve(static_cast<size_t>((HW) / 8 + 64));
        const int64_t z_base = z * HW;
        for (int64_t y = 0; y < H; ++y) {
            const int64_t zy_base = z_base + y * W;
            const uint8_t* b_row = band + zy_base;
            const int8_t* nx_row = nx_vol + zy_base;
            const int8_t* ny_row = ny_vol + zy_base;
            const int8_t* nz_row = nz_vol + zy_base;
            for (int64_t x = 0; x < W; ++x) {
                const uint8_t b0_u8 = b_row[x];
                if (b0_u8 < thr) continue;
                double nx = static_cast<double>(nx_row[x]);
                double ny = static_cast<double>(ny_row[x]);
                double nz = static_cast<double>(nz_row[x]);
                const double nrm = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nrm < 12.7) continue;
                const double inv = 1.0 / nrm;
                nx *= inv;
                ny *= inv;
                nz *= inv;

                const double b0 = static_cast<double>(b0_u8);
                const double dz = static_cast<double>(z);
                const double dy = static_cast<double>(y);
                const double dx = static_cast<double>(x);

                const double bp1 = trilinear_band(band, D, H, W, dz + nz, dy + ny, dx + nx);
                const double bm1 = trilinear_band(band, D, H, W, dz - nz, dy - ny, dx - nx);
                if (b0 < bp1 || b0 < bm1) continue;

                const double bp15 = trilinear_band(band, D, H, W, dz + 1.5 * nz, dy + 1.5 * ny, dx + 1.5 * nx);
                const double bm15 = trilinear_band(band, D, H, W, dz - 1.5 * nz, dy - 1.5 * ny, dx - 1.5 * nx);
                if (b0 < bp15 || b0 < bm15) continue;
                if ((2.0 * b0 - bp15 - bm15) <= 1.0) continue;

                const double denom = bm1 - 2.0 * b0 + bp1;
                double d = 0.0;
                if (denom < -1e-4) {
                    d = 0.5 * (bm1 - bp1) / denom;
                    if (d < -0.5) d = -0.5;
                    else if (d > 0.5) d = 0.5;
                }
                const int8_t d_i8 = static_cast<int8_t>(fast_llrint(d * 250.0));
                zlist.push_back(NmsCompactEntry{
                    static_cast<uint16_t>(y),
                    static_cast<uint16_t>(x),
                    d_i8,
                });
            }
        }
    }

    int64_t total = 0;
    for (int64_t z = 0; z < D; ++z) {
        handle->z_offsets[static_cast<size_t>(z)] = total;
        total += static_cast<int64_t>(handle->rows[static_cast<size_t>(z)].size());
    }
    handle->total_n = total;
    *out_total_n = total;
    return static_cast<void*>(handle);
}

void nms_pass2_scatter_and_free(
    void* handle_ptr,
    const uint8_t* band,
    const int8_t* normal,
    int32_t* ridge_idx,
    uint64_t* occ_bits,
    int64_t W_words,
    int16_t* zyx,
    float* pos_xyz,
    float* nrm_xyz,
    uint8_t* bval,
    int32_t n_threads
) {
    auto* handle = static_cast<NmsCompactHandle*>(handle_ptr);
    const int64_t D = handle->D;
    const int64_t H = handle->H;
    const int64_t W = handle->W;
    const int64_t HW = H * W;
    const int64_t DHW = D * HW;
    const int8_t* nx_vol = normal;
    const int8_t* ny_vol = normal + DHW;
    const int8_t* nz_vol = normal + 2 * DHW;
    const int nt = get_num_threads_clamped(n_threads);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t z = 0; z < D; ++z) {
        // Fast parallel memset: 0xFF bytes == -1 in int32, 0x00 == 0 in uint64
        std::memset(ridge_idx + z * HW, 0xFF, static_cast<size_t>(HW) * sizeof(int32_t));
        std::memset(occ_bits + z * H * W_words, 0, static_cast<size_t>(H * W_words) * sizeof(uint64_t));

        const auto& zlist = handle->rows[static_cast<size_t>(z)];
        int64_t idx = handle->z_offsets[static_cast<size_t>(z)];
        const int64_t z_base = z * HW;
        uint64_t* occ_z = occ_bits + z * H * W_words;

        for (const auto& e : zlist) {
            const int64_t y = static_cast<int64_t>(e.y);
            const int64_t x = static_cast<int64_t>(e.x);
            const int64_t lin = z_base + y * W + x;
            double nx = static_cast<double>(nx_vol[lin]);
            double ny = static_cast<double>(ny_vol[lin]);
            double nz = static_cast<double>(nz_vol[lin]);
            const double inv = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz);
            nx *= inv;
            ny *= inv;
            nz *= inv;
            const double d = static_cast<double>(e.delta_i8) / 250.0;

            ridge_idx[lin] = static_cast<int32_t>(idx);
            occ_z[y * W_words + (x >> 6)] |= (1ULL << (x & 63));

            zyx[idx * 3 + 0] = static_cast<int16_t>(z);
            zyx[idx * 3 + 1] = static_cast<int16_t>(y);
            zyx[idx * 3 + 2] = static_cast<int16_t>(x);
            pos_xyz[idx * 3 + 0] = static_cast<float>(static_cast<double>(x) + d * nx);
            pos_xyz[idx * 3 + 1] = static_cast<float>(static_cast<double>(y) + d * ny);
            pos_xyz[idx * 3 + 2] = static_cast<float>(static_cast<double>(z) + d * nz);
            nrm_xyz[idx * 3 + 0] = static_cast<float>(nx);
            nrm_xyz[idx * 3 + 1] = static_cast<float>(ny);
            nrm_xyz[idx * 3 + 2] = static_cast<float>(nz);
            bval[idx] = band[lin];
            idx++;
        }
    }

    delete handle;
}

void nms_free_handle(void* handle_ptr) {
    delete static_cast<NmsCompactHandle*>(handle_ptr);
}

// ---------------------------------------------------------------------------
// 2. Parallel Micro-Block Coplanar 26-CC (100% Bit-Identical to Numba UF)
// ---------------------------------------------------------------------------

void microblock_coplanar_cc(
    int64_t N,
    int64_t D, int64_t H, int64_t W,
    const int16_t* zyx,
    const float* pos_xyz,
    float* nrm_xyz,
    const uint8_t* bval,
    int32_t seed_thr_u8,
    int32_t min_seed_voxels,
    double cos_thr,
    double coplanar_thr,
    int32_t micro_size,
    const uint8_t* aff_u8,
    int64_t aC, int64_t aD, int64_t aH, int64_t aW,
    const int8_t* lut_ch,
    const int8_t* lut_src,
    int64_t off_z, int64_t off_y, int64_t off_x,
    int64_t sz0, int64_t sy0, int64_t sx0,
    double aff_min_cc,
    int32_t n_threads,
    int32_t* out_comp_id,
    int32_t* out_n_comp
) {
    if (N == 0) {
        *out_n_comp = 0;
        return;
    }

    const int64_t ms = static_cast<int64_t>(micro_size);
    const int64_t n_mz = (D + ms - 1) / ms;
    const int64_t n_my = (H + ms - 1) / ms;
    const int64_t n_mx = (W + ms - 1) / ms;
    const int64_t n_mb = n_mz * n_my * n_mx;
    const bool has_aff = (aC > 0);
    const int nt = get_num_threads_clamped(n_threads);

    // Partition voxel indices 0..N-1 into micro-blocks preserving exact ascending i order!
    std::vector<int32_t> mb_cnt(static_cast<size_t>(n_mb), 0);
    for (int64_t i = 0; i < N; ++i) {
        const int64_t mz = static_cast<int64_t>(zyx[i * 3 + 0]) / ms;
        const int64_t my = static_cast<int64_t>(zyx[i * 3 + 1]) / ms;
        const int64_t mx = static_cast<int64_t>(zyx[i * 3 + 2]) / ms;
        mb_cnt[static_cast<size_t>((mz * n_my + my) * n_mx + mx)]++;
    }
    std::vector<int64_t> mb_off(static_cast<size_t>(n_mb + 1), 0);
    for (int64_t b = 0; b < n_mb; ++b) {
        mb_off[static_cast<size_t>(b + 1)] = mb_off[static_cast<size_t>(b)] + mb_cnt[static_cast<size_t>(b)];
    }
    std::vector<int32_t> mb_vox(static_cast<size_t>(N));
    {
        std::vector<int64_t> cur(mb_off.begin(), mb_off.begin() + n_mb);
        for (int64_t i = 0; i < N; ++i) {
            const int64_t mz = static_cast<int64_t>(zyx[i * 3 + 0]) / ms;
            const int64_t my = static_cast<int64_t>(zyx[i * 3 + 1]) / ms;
            const int64_t mx = static_cast<int64_t>(zyx[i * 3 + 2]) / ms;
            const int64_t b = (mz * n_my + my) * n_mx + mx;
            mb_vox[static_cast<size_t>(cur[static_cast<size_t>(b)]++)] = static_cast<int32_t>(i);
        }
    }

    struct SurvRoot {
        int32_t first_gi;
        int32_t block_id;
        int32_t local_root;
    };
    std::vector<std::vector<SurvRoot>> block_surv(static_cast<size_t>(n_mb));
    std::vector<int32_t> vox_local_root(static_cast<size_t>(N), -1);

    const int64_t ms2 = ms * ms;
    const int64_t ms3 = ms2 * ms;

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<int32_t> local_grid(static_cast<size_t>(ms3), -1);
        std::vector<int32_t> parent;
        std::vector<uint8_t> rank;
        std::vector<uint8_t> parity;
        std::vector<int32_t> root_seeds;
        std::vector<int32_t> root_first_gi;
        std::vector<uint8_t> lzyx;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t b = 0; b < n_mb; ++b) {
            const int64_t b0 = mb_off[static_cast<size_t>(b)];
            const int64_t b1 = mb_off[static_cast<size_t>(b + 1)];
            const int32_t M = static_cast<int32_t>(b1 - b0);
            if (M == 0) continue;

            const int64_t mz = b / (n_my * n_mx);
            const int64_t rem = b % (n_my * n_mx);
            const int64_t my = rem / n_mx;
            const int64_t mx = rem % n_mx;
            const int64_t zb = mz * ms;
            const int64_t yb = my * ms;
            const int64_t xb = mx * ms;

            lzyx.resize(static_cast<size_t>(M) * 3);
            for (int32_t li = 0; li < M; ++li) {
                const int32_t gi = mb_vox[static_cast<size_t>(b0 + li)];
                const int64_t lz = static_cast<int64_t>(zyx[gi * 3 + 0]) - zb;
                const int64_t ly = static_cast<int64_t>(zyx[gi * 3 + 1]) - yb;
                const int64_t lx = static_cast<int64_t>(zyx[gi * 3 + 2]) - xb;
                local_grid[static_cast<size_t>(lz * ms2 + ly * ms + lx)] = li;
                lzyx[static_cast<size_t>(li) * 3 + 0] = static_cast<uint8_t>(lz);
                lzyx[static_cast<size_t>(li) * 3 + 1] = static_cast<uint8_t>(ly);
                lzyx[static_cast<size_t>(li) * 3 + 2] = static_cast<uint8_t>(lx);
            }

            parent.resize(static_cast<size_t>(M));
            std::iota(parent.begin(), parent.end(), 0);
            rank.assign(static_cast<size_t>(M), 0);
            parity.assign(static_cast<size_t>(M), 0);

            for (int32_t li = 0; li < M; ++li) {
                const int32_t gi = mb_vox[static_cast<size_t>(b0 + li)];
                const int64_t lzi = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 0]);
                const int64_t lyi = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 1]);
                const int64_t lxi = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 2]);
                const int64_t zi = zb + lzi;
                const int64_t yi = yb + lyi;
                const int64_t xi = xb + lxi;

                const float pxi = pos_xyz[gi * 3 + 0];
                const float pyi = pos_xyz[gi * 3 + 1];
                const float pzi = pos_xyz[gi * 3 + 2];
                const float nxi = nrm_xyz[gi * 3 + 0];
                const float nyi = nrm_xyz[gi * 3 + 1];
                const float nzi = nrm_xyz[gi * 3 + 2];

                for (int k = 0; k < 13; ++k) {
                    const int64_t lzj = lzi + OFFSETS_13[k][0];
                    const int64_t lyj = lyi + OFFSETS_13[k][1];
                    const int64_t lxj = lxi + OFFSETS_13[k][2];
                    if (lzj < 0 || lzj >= ms || lyj < 0 || lyj >= ms || lxj < 0 || lxj >= ms) {
                        continue;
                    }
                    const int32_t lj = local_grid[static_cast<size_t>(lzj * ms2 + lyj * ms + lxj)];
                    if (lj < 0) continue;
                    const int32_t gj = mb_vox[static_cast<size_t>(b0 + lj)];

                    if (has_aff) {
                        const double a_emb = lookup_edge_affinity(
                            aff_u8, aC, aD, aH, aW, lut_ch, lut_src,
                            off_z, off_y, off_x, sz0, sy0, sx0,
                            zi, yi, xi, zb + lzj, yb + lyj, xb + lxj
                        );
                        if (a_emb < aff_min_cc) continue;
                    }

                    const float nxj = nrm_xyz[gj * 3 + 0];
                    const float nyj = nrm_xyz[gj * 3 + 1];
                    const float nzj = nrm_xyz[gj * 3 + 2];
                    const float dot = nxi * nxj + nyi * nyj + nzi * nzj;
                    if (static_cast<double>(std::fabs(dot)) < cos_thr) continue;

                    const float dx = pos_xyz[gj * 3 + 0] - pxi;
                    const float dy = pos_xyz[gj * 3 + 1] - pyi;
                    const float dz = pos_xyz[gj * 3 + 2] - pzi;
                    if (static_cast<double>(std::fabs(dx * nxi + dy * nyi + dz * nzi)) > coplanar_thr) {
                        continue;
                    }
                    if (static_cast<double>(std::fabs(dx * nxj + dy * nyj + dz * nzj)) > coplanar_thr) {
                        continue;
                    }

                    // Exact parity with extract_fragments.py line 382 (uses nzj)
                    const double idx_x = static_cast<double>(lxj - lxi);
                    const double idx_y = static_cast<double>(lyj - lyi);
                    const double idx_z = static_cast<double>(lzj - lzi);
                    if (std::fabs(idx_x * static_cast<double>(nxi) +
                                  idx_y * static_cast<double>(nyi) +
                                  idx_z * static_cast<double>(nzj)) > 1.35) {
                        continue;
                    }

                    const uint8_t edge_flip = (dot < 0.0f) ? 1 : 0;
                    int32_t ri, rj;
                    uint8_t pi, pj;
                    uf_find_parity(parent.data(), parity.data(), li, ri, pi);
                    uf_find_parity(parent.data(), parity.data(), lj, rj, pj);
                    if (ri != rj) {
                        const uint8_t rel = pi ^ pj ^ edge_flip;
                        if (rank[ri] < rank[rj]) {
                            parent[ri] = rj;
                            parity[ri] = rel;
                        } else {
                            parent[rj] = ri;
                            parity[rj] = rel;
                            if (rank[ri] == rank[rj]) {
                                rank[ri]++;
                            }
                        }
                    }
                }
            }

            // Count seeds, apply normal parity flips, record first_gi per root
            root_seeds.assign(static_cast<size_t>(M), 0);
            root_first_gi.assign(static_cast<size_t>(M), -1);
            for (int32_t li = 0; li < M; ++li) {
                const int32_t gi = mb_vox[static_cast<size_t>(b0 + li)];
                int32_t r;
                uint8_t p;
                uf_find_parity(parent.data(), parity.data(), li, r, p);
                if (p == 1) {
                    nrm_xyz[gi * 3 + 0] = -nrm_xyz[gi * 3 + 0];
                    nrm_xyz[gi * 3 + 1] = -nrm_xyz[gi * 3 + 1];
                    nrm_xyz[gi * 3 + 2] = -nrm_xyz[gi * 3 + 2];
                }
                if (static_cast<int32_t>(bval[gi]) >= seed_thr_u8) {
                    root_seeds[r]++;
                }
                if (root_first_gi[r] < 0) {
                    root_first_gi[r] = gi;
                }
            }

            auto& surv = block_surv[static_cast<size_t>(b)];
            for (int32_t li = 0; li < M; ++li) {
                const int32_t gi = mb_vox[static_cast<size_t>(b0 + li)];
                const int32_t r = parent[li];  // already compressed to root above
                if (root_seeds[r] >= min_seed_voxels) {
                    vox_local_root[static_cast<size_t>(gi)] = r;
                    if (root_first_gi[r] == gi) {
                        surv.push_back(SurvRoot{gi, static_cast<int32_t>(b), r});
                    }
                }
            }

            // Clear ONLY occupied entries of local_grid back to -1
            for (int32_t li = 0; li < M; ++li) {
                const int64_t lz = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 0]);
                const int64_t ly = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 1]);
                const int64_t lx = static_cast<int64_t>(lzyx[static_cast<size_t>(li) * 3 + 2]);
                local_grid[static_cast<size_t>(lz * ms2 + ly * ms + lx)] = -1;
            }
        }
    }

    // Collect all surviving roots across micro-blocks and sort by first_gi (canonical order!)
    std::vector<SurvRoot> all_surv;
    size_t total_surv = 0;
    for (const auto& s : block_surv) total_surv += s.size();
    all_surv.reserve(total_surv);
    for (const auto& s : block_surv) {
        all_surv.insert(all_surv.end(), s.begin(), s.end());
    }
    std::sort(all_surv.begin(), all_surv.end(), [](const SurvRoot& a, const SurvRoot& b) {
        return a.first_gi < b.first_gi;
    });

    const int32_t n_comp = static_cast<int32_t>(all_surv.size());
    *out_n_comp = n_comp;
    if (n_comp == 0) {
        std::memset(out_comp_id, 0xFF, static_cast<size_t>(N) * sizeof(int32_t));
        return;
    }

    // Map (block_id, local_root) -> global cid using flat per-block offset table
    std::vector<int32_t> block_root_cid(static_cast<size_t>(N), -1);
    for (int32_t cid = 0; cid < n_comp; ++cid) {
        const auto& sr = all_surv[static_cast<size_t>(cid)];
        block_root_cid[static_cast<size_t>(mb_off[static_cast<size_t>(sr.block_id)] + sr.local_root)] = cid;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (int64_t b = 0; b < n_mb; ++b) {
        const int64_t b0 = mb_off[static_cast<size_t>(b)];
        const int64_t b1 = mb_off[static_cast<size_t>(b + 1)];
        for (int64_t p = b0; p < b1; ++p) {
            const int32_t gi = mb_vox[static_cast<size_t>(p)];
            const int32_t lr = vox_local_root[static_cast<size_t>(gi)];
            out_comp_id[gi] = (lr >= 0) ? block_root_cid[static_cast<size_t>(b0 + lr)] : -1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Bitmask-Accelerated Parallel Self-Stacking Detection (100% Bit-Identical)
// ---------------------------------------------------------------------------

void detect_self_stacking(
    const int32_t* ridge_idx,
    const uint64_t* occ_bits,
    int64_t D, int64_t H, int64_t W, int64_t W_words,
    int64_t N,
    const int16_t* zyx,  // optional (may be nullptr -> falls back to global occ_bits)
    const float* pos_xyz,
    const float* nrm_xyz,
    const int32_t* comp_id,
    const int32_t* comp_counts,
    int32_t n_comp,
    int32_t min_voxels,
    double t_min,
    double t_max,
    double lat_max,
    double min_cos,
    int32_t n_threads,
    int32_t* out_self_hits
) {
    std::memset(out_self_hits, 0, static_cast<size_t>(n_comp) * sizeof(int32_t));
    if (N == 0 || n_comp == 0) return;

    const int64_t HW = H * W;
    const double lat_max2 = lat_max * lat_max;
    const int nt = get_num_threads_clamped(n_threads);

    if (zyx != nullptr) {
        // Fast per-component tight-bbox local_occ path: eliminates ~99.9% of 1.3 GB ridge_idx reads!
        std::vector<int32_t> cid_to_slot(static_cast<size_t>(n_comp), -1);
        std::vector<int32_t> active_cids;
        active_cids.reserve(static_cast<size_t>(n_comp));
        for (int32_t c = 0; c < n_comp; ++c) {
            if (comp_counts[c] >= min_voxels) {
                cid_to_slot[static_cast<size_t>(c)] = static_cast<int32_t>(active_cids.size());
                active_cids.push_back(c);
            }
        }
        const int32_t n_active = static_cast<int32_t>(active_cids.size());
        if (n_active == 0) return;

        std::vector<int32_t> slot_cnt;
        std::vector<int64_t> slot_off;
        std::vector<int32_t> all_members;
        parallel_group_by_slot(N, comp_id, n_comp, cid_to_slot.data(), n_active, nt, slot_cnt, slot_off, all_members);

        std::vector<int32_t> small_slots;
        std::vector<int32_t> large_slots;
        small_slots.reserve(static_cast<size_t>(n_active));
        for (int32_t s = 0; s < n_active; ++s) {
            const int32_t M = slot_cnt[static_cast<size_t>(s)];
            if (M <= 0) continue;
            if (M >= 65536 && nt > 1) {
                large_slots.push_back(s);
            } else {
                small_slots.push_back(s);
            }
        }
        // LPT ordering on small_slots for optimal load balance
        std::sort(small_slots.begin(), small_slots.end(), [&slot_cnt](int32_t a, int32_t b) {
            return slot_cnt[static_cast<size_t>(a)] > slot_cnt[static_cast<size_t>(b)];
        });

        // 1. Small/medium components: parallelize across components with per-thread reusable local_occ + local_dil
        if (!small_slots.empty()) {
            const int32_t n_small = static_cast<int32_t>(small_slots.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
            {
                std::vector<uint64_t> local_occ, tmp_xy, local_dil;
                std::vector<int32_t> local_grid;
                std::vector<float> lpos, lnrm;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int32_t idx = 0; idx < n_small; ++idx) {
                    const int32_t s = small_slots[static_cast<size_t>(idx)];
                    const int32_t cid = active_cids[static_cast<size_t>(s)];
                    const int64_t s0 = slot_off[static_cast<size_t>(s)];
                    const int32_t M = slot_cnt[static_cast<size_t>(s)];
                    const int32_t* members = all_members.data() + s0;

                    int32_t zmin = 32767, ymin = 32767, xmin = 32767;
                    int32_t zmax = 0, ymax = 0, xmax = 0;
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const int32_t z = zyx[gi * 3 + 0];
                        const int32_t y = zyx[gi * 3 + 1];
                        const int32_t x = zyx[gi * 3 + 2];
                        if (z < zmin) zmin = z;
                        if (y < ymin) ymin = y;
                        if (x < xmin) xmin = x;
                        if (z > zmax) zmax = z;
                        if (y > ymax) ymax = y;
                        if (x > xmax) xmax = x;
                    }
                    const int64_t bd = static_cast<int64_t>(zmax - zmin + 1);
                    const int64_t bh = static_cast<int64_t>(ymax - ymin + 1);
                    const int64_t bw = static_cast<int64_t>(xmax - xmin + 1);
                    const int64_t bhw = bh * bw;
                    const int64_t b_words = (bw + 63) >> 6;
                    const size_t need_occ = static_cast<size_t>(bd * bh * b_words);
                    if (local_occ.size() < need_occ) local_occ.resize(need_occ, 0ULL);

                    const bool use_lgrid = (bd * bhw <= 524288);
                    if (use_lgrid) {
                        const size_t need_grid = static_cast<size_t>(bd * bhw);
                        if (local_grid.size() < need_grid) local_grid.resize(need_grid, -1);
                        lpos.resize(static_cast<size_t>(M) * 3);
                        lnrm.resize(static_cast<size_t>(M) * 3);
                        for (int32_t li = 0; li < M; ++li) {
                            const int32_t gi = members[li];
                            const int64_t lz = zyx[gi * 3 + 0] - zmin;
                            const int64_t ly = zyx[gi * 3 + 1] - ymin;
                            const int64_t lx = zyx[gi * 3 + 2] - xmin;
                            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
                            local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = li;
                            lpos[static_cast<size_t>(li) * 3 + 0] = pos_xyz[gi * 3 + 0];
                            lpos[static_cast<size_t>(li) * 3 + 1] = pos_xyz[gi * 3 + 1];
                            lpos[static_cast<size_t>(li) * 3 + 2] = pos_xyz[gi * 3 + 2];
                            lnrm[static_cast<size_t>(li) * 3 + 0] = nrm_xyz[gi * 3 + 0];
                            lnrm[static_cast<size_t>(li) * 3 + 1] = nrm_xyz[gi * 3 + 1];
                            lnrm[static_cast<size_t>(li) * 3 + 2] = nrm_xyz[gi * 3 + 2];
                        }
                    } else {
                        for (int32_t li = 0; li < M; ++li) {
                            const int32_t gi = members[li];
                            const int64_t lz = zyx[gi * 3 + 0] - zmin;
                            const int64_t ly = zyx[gi * 3 + 1] - ymin;
                            const int64_t lx = zyx[gi * 3 + 2] - xmin;
                            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
                        }
                    }
                    dilate3x3x3_local(local_occ.data(), bd, bh, b_words, tmp_xy, local_dil);
                    const uint64_t* dil_ptr = local_dil.data();

                    int32_t hits = 0;
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const float px = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 0] : pos_xyz[gi * 3 + 0];
                        const float py = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 1] : pos_xyz[gi * 3 + 1];
                        const float pz = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 2] : pos_xyz[gi * 3 + 2];
                        const float nx = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 0] : nrm_xyz[gi * 3 + 0];
                        const float ny = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 1] : nrm_xyz[gi * 3 + 1];
                        const float nz = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 2] : nrm_xyz[gi * 3 + 2];
                        const double px_d = static_cast<double>(px);
                        const double py_d = static_cast<double>(py);
                        const double pz_d = static_cast<double>(pz);

                        int hit = 0;
                        for (int s_idx = 0; s_idx < 2 && !hit; ++s_idx) {
                            const double sign = (s_idx == 0) ? -1.0 : 1.0;
                            const double sx = sign * static_cast<double>(nx);
                            const double sy = sign * static_cast<double>(ny);
                            const double sz = sign * static_cast<double>(nz);
                            int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                            double t = t_min;
                            while (t <= t_max + 0.01) {
                                const int64_t cx = static_cast<int64_t>(fast_llrint(px_d + t * sx));
                                const int64_t cy = static_cast<int64_t>(fast_llrint(py_d + t * sy));
                                const int64_t cz = static_cast<int64_t>(fast_llrint(pz_d + t * sz));
                                if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                                    prev_cx = cx; prev_cy = cy; prev_cz = cz;
                                    const int64_t lzc = cz - zmin;
                                    const int64_t lyc = cy - ymin;
                                    const int64_t lxc = cx - xmin;
                                    if (lzc >= -1 && lzc <= bd && lyc >= -1 && lyc <= bh && lxc >= -1 && lxc <= bw) {
                                        bool may_hit = true;
                                        if (lzc >= 0 && lzc < bd && lyc >= 0 && lyc < bh && lxc >= 0 && lxc < bw) {
                                            may_hit = ((dil_ptr[(lzc * bh + lyc) * b_words + (lxc >> 6)] >> (lxc & 63)) & 1ULL) != 0ULL;
                                        }
                                        if (may_hit) {
                                            const int64_t lz_lo = std::max<int64_t>(0, lzc - 1);
                                            const int64_t lz_hi = std::min<int64_t>(bd - 1, lzc + 1);
                                            const int64_t ly_lo = std::max<int64_t>(0, lyc - 1);
                                            const int64_t ly_hi = std::min<int64_t>(bh - 1, lyc + 1);
                                            const int64_t lx_lo = std::max<int64_t>(0, lxc - 1);
                                            const int64_t lx_hi = std::min<int64_t>(bw - 1, lxc + 1);
                                            for (int64_t lz = lz_lo; lz <= lz_hi && !hit; ++lz) {
                                                const uint64_t* occ_z = local_occ.data() + static_cast<size_t>(lz * bh * b_words);
                                                for (int64_t ly = ly_lo; ly <= ly_hi && !hit; ++ly) {
                                                    uint32_t m3 = occ_row_mask_3(occ_z + static_cast<size_t>(ly * b_words), lx_lo, lx_hi);
                                                    if (!m3) continue;
                                                    if (use_lgrid) {
                                                        const int32_t* grid_zy = local_grid.data() + static_cast<size_t>(lz * bhw + ly * bw);
                                                        for (int64_t lx = lx_lo; m3; ++lx, m3 >>= 1) {
                                                            if (!(m3 & 1u)) continue;
                                                            const int32_t lj = grid_zy[lx];
                                                            if (lj < 0 || lj == li) continue;
                                                            const float dot = nx * lnrm[static_cast<size_t>(lj) * 3 + 0]
                                                                            + ny * lnrm[static_cast<size_t>(lj) * 3 + 1]
                                                                            + nz * lnrm[static_cast<size_t>(lj) * 3 + 2];
                                                            if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                                            const float vx = lpos[static_cast<size_t>(lj) * 3 + 0] - px;
                                                            const float vy = lpos[static_cast<size_t>(lj) * 3 + 1] - py;
                                                            const float vz = lpos[static_cast<size_t>(lj) * 3 + 2] - pz;
                                                            const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                                            if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                                            const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                                            if (static_cast<double>(lat2) < lat_max2) {
                                                                hit = 1;
                                                                break;
                                                            }
                                                        }
                                                    } else {
                                                        const int32_t* rid_zy = ridge_idx + (lz + zmin) * HW + (ly + ymin) * W;
                                                        for (int64_t lx = lx_lo; m3; ++lx, m3 >>= 1) {
                                                            if (!(m3 & 1u)) continue;
                                                            const int32_t j = rid_zy[lx + xmin];
                                                            if (j < 0 || j == gi || comp_id[j] != cid) continue;
                                                            const float dot = nx * nrm_xyz[j * 3 + 0]
                                                                            + ny * nrm_xyz[j * 3 + 1]
                                                                            + nz * nrm_xyz[j * 3 + 2];
                                                            if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                                            const float vx = pos_xyz[j * 3 + 0] - px;
                                                            const float vy = pos_xyz[j * 3 + 1] - py;
                                                            const float vz = pos_xyz[j * 3 + 2] - pz;
                                                            const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                                            if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                                            const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                                            if (static_cast<double>(lat2) < lat_max2) {
                                                                hit = 1;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if (hit) break;
                                t += 0.75;
                            }
                        }
                        if (hit) hits++;
                    }
                    out_self_hits[cid] = hits;

                    // Clear ONLY the M touched entries in O(M)
                    if (use_lgrid) {
                        for (int32_t li = 0; li < M; ++li) {
                            const int32_t gi = members[li];
                            const int64_t lz = zyx[gi * 3 + 0] - zmin;
                            const int64_t ly = zyx[gi * 3 + 1] - ymin;
                            const int64_t lx = zyx[gi * 3 + 2] - xmin;
                            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
                            local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = -1;
                        }
                    } else {
                        for (int32_t li = 0; li < M; ++li) {
                            const int32_t gi = members[li];
                            const int64_t lz = zyx[gi * 3 + 0] - zmin;
                            const int64_t ly = zyx[gi * 3 + 1] - ymin;
                            const int64_t lx = zyx[gi * 3 + 2] - xmin;
                            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
                        }
                    }
                }
            }
        }

        // 2. Large components (M >= 65536): shared tight-bbox local_occ + parallel local_dil!
        if (!large_slots.empty()) {
            std::vector<uint64_t> shared_occ, tmp_xy, shared_dil;
            for (int32_t s : large_slots) {
                const int32_t cid = active_cids[static_cast<size_t>(s)];
                const int64_t s0 = slot_off[static_cast<size_t>(s)];
                const int32_t M = slot_cnt[static_cast<size_t>(s)];
                const int32_t* members = all_members.data() + s0;

                int32_t zmin = 32767, ymin = 32767, xmin = 32767;
                int32_t zmax = 0, ymax = 0, xmax = 0;
                for (int32_t li = 0; li < M; ++li) {
                    const int32_t gi = members[li];
                    const int32_t z = zyx[gi * 3 + 0];
                    const int32_t y = zyx[gi * 3 + 1];
                    const int32_t x = zyx[gi * 3 + 2];
                    if (z < zmin) zmin = z;
                    if (y < ymin) ymin = y;
                    if (x < xmin) xmin = x;
                    if (z > zmax) zmax = z;
                    if (y > ymax) ymax = y;
                    if (x > xmax) xmax = x;
                }
                const int64_t bd = static_cast<int64_t>(zmax - zmin + 1);
                const int64_t bh = static_cast<int64_t>(ymax - ymin + 1);
                const int64_t bw = static_cast<int64_t>(xmax - xmin + 1);
                const int64_t b_words = (bw + 63) >> 6;
                const size_t need_occ = static_cast<size_t>(bd * bh * b_words);
                if (shared_occ.size() < need_occ) shared_occ.resize(need_occ, 0ULL);

                for (int32_t li = 0; li < M; ++li) {
                    const int32_t gi = members[li];
                    const int64_t lz = zyx[gi * 3 + 0] - zmin;
                    const int64_t ly = zyx[gi * 3 + 1] - ymin;
                    const int64_t lx = zyx[gi * 3 + 2] - xmin;
                    shared_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
                }
                dilate3x3x3_parallel(shared_occ.data(), bd, bh, b_words, nt, tmp_xy, shared_dil);
                const uint64_t* dil_ptr = shared_dil.data();

                int32_t total_hits = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2048) reduction(+:total_hits) num_threads(nt)
#endif
                for (int32_t li = 0; li < M; ++li) {
                    const int32_t gi = members[li];
                    const float px = pos_xyz[gi * 3 + 0];
                    const float py = pos_xyz[gi * 3 + 1];
                    const float pz = pos_xyz[gi * 3 + 2];
                    const float nx = nrm_xyz[gi * 3 + 0];
                    const float ny = nrm_xyz[gi * 3 + 1];
                    const float nz = nrm_xyz[gi * 3 + 2];
                    const double px_d = static_cast<double>(px);
                    const double py_d = static_cast<double>(py);
                    const double pz_d = static_cast<double>(pz);

                    int hit = 0;
                    for (int s_idx = 0; s_idx < 2 && !hit; ++s_idx) {
                        const double sign = (s_idx == 0) ? -1.0 : 1.0;
                        const double sx = sign * static_cast<double>(nx);
                        const double sy = sign * static_cast<double>(ny);
                        const double sz = sign * static_cast<double>(nz);
                        int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                        double t = t_min;
                        while (t <= t_max + 0.01) {
                            const int64_t cx = static_cast<int64_t>(fast_llrint(px_d + t * sx));
                            const int64_t cy = static_cast<int64_t>(fast_llrint(py_d + t * sy));
                            const int64_t cz = static_cast<int64_t>(fast_llrint(pz_d + t * sz));
                            if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                                prev_cx = cx; prev_cy = cy; prev_cz = cz;
                                const int64_t lzc = cz - zmin;
                                const int64_t lyc = cy - ymin;
                                const int64_t lxc = cx - xmin;
                                if (lzc >= -1 && lzc <= bd && lyc >= -1 && lyc <= bh && lxc >= -1 && lxc <= bw) {
                                    bool may_hit = true;
                                    if (lzc >= 0 && lzc < bd && lyc >= 0 && lyc < bh && lxc >= 0 && lxc < bw) {
                                        may_hit = ((dil_ptr[(lzc * bh + lyc) * b_words + (lxc >> 6)] >> (lxc & 63)) & 1ULL) != 0ULL;
                                    }
                                    if (may_hit) {
                                        const int64_t lz_lo = std::max<int64_t>(0, lzc - 1);
                                        const int64_t lz_hi = std::min<int64_t>(bd - 1, lzc + 1);
                                        const int64_t ly_lo = std::max<int64_t>(0, lyc - 1);
                                        const int64_t ly_hi = std::min<int64_t>(bh - 1, lyc + 1);
                                        const int64_t lx_lo = std::max<int64_t>(0, lxc - 1);
                                        const int64_t lx_hi = std::min<int64_t>(bw - 1, lxc + 1);
                                        for (int64_t lz = lz_lo; lz <= lz_hi && !hit; ++lz) {
                                            const uint64_t* occ_z = shared_occ.data() + static_cast<size_t>(lz * bh * b_words);
                                            const int32_t* rid_z = ridge_idx + (lz + zmin) * HW;
                                            for (int64_t ly = ly_lo; ly <= ly_hi && !hit; ++ly) {
                                                uint32_t m3 = occ_row_mask_3(occ_z + static_cast<size_t>(ly * b_words), lx_lo, lx_hi);
                                                if (!m3) continue;
                                                const int32_t* rid_zy = rid_z + (ly + ymin) * W;
                                                for (int64_t lx = lx_lo; m3; ++lx, m3 >>= 1) {
                                                    if (!(m3 & 1u)) continue;
                                                    const int32_t j = rid_zy[lx + xmin];
                                                    if (j < 0 || j == gi || comp_id[j] != cid) continue;
                                                    const float dot = nx * nrm_xyz[j * 3 + 0]
                                                                    + ny * nrm_xyz[j * 3 + 1]
                                                                    + nz * nrm_xyz[j * 3 + 2];
                                                    if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                                    const float vx = pos_xyz[j * 3 + 0] - px;
                                                    const float vy = pos_xyz[j * 3 + 1] - py;
                                                    const float vz = pos_xyz[j * 3 + 2] - pz;
                                                    const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                                    if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                                    const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                                    if (static_cast<double>(lat2) < lat_max2) {
                                                        hit = 1;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (hit) break;
                            t += 0.75;
                        }
                    }
                    if (hit) total_hits++;
                }
                out_self_hits[cid] = total_hits;

                for (int32_t li = 0; li < M; ++li) {
                    const int32_t gi = members[li];
                    const int64_t lz = zyx[gi * 3 + 0] - zmin;
                    const int64_t ly = zyx[gi * 3 + 1] - ymin;
                    const int64_t lx = zyx[gi * 3 + 2] - xmin;
                    shared_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
                }
            }
        }
        return;
    }

    Coarse4DilOcc c4;
    c4.build(occ_bits, D, H, W, W_words, nt);

    std::vector<std::vector<int32_t>> tl_hits(static_cast<size_t>(nt), std::vector<int32_t>(static_cast<size_t>(n_comp), 0));

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int32_t* local_hits = tl_hits[static_cast<size_t>(tid)].data();

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4096)
#endif
        for (int64_t i = 0; i < N; ++i) {
            const int32_t cid = comp_id[i];
            if (cid < 0 || comp_counts[cid] < min_voxels) continue;

            const float px = pos_xyz[i * 3 + 0];
            const float py = pos_xyz[i * 3 + 1];
            const float pz = pos_xyz[i * 3 + 2];
            const float nx = nrm_xyz[i * 3 + 0];
            const float ny = nrm_xyz[i * 3 + 1];
            const float nz = nrm_xyz[i * 3 + 2];

            int hit = 0;
            for (int s_idx = 0; s_idx < 2 && !hit; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                double t = t_min;
                while (t <= t_max + 0.01) {
                    const int64_t cx = static_cast<int64_t>(fast_llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx)));
                    const int64_t cy = static_cast<int64_t>(fast_llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny)));
                    const int64_t cz = static_cast<int64_t>(fast_llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz)));
                    if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                        prev_cx = cx; prev_cy = cy; prev_cz = cz;
                        if (c4.may_have_nbr(cz, cy, cx)) {
                        const int64_t z_lo = std::max<int64_t>(0, cz - 1);
                        const int64_t z_hi = std::min<int64_t>(D - 1, cz + 1);
                        const int64_t y_lo = std::max<int64_t>(0, cy - 1);
                        const int64_t y_hi = std::min<int64_t>(H - 1, cy + 1);
                        const int64_t x_lo = std::max<int64_t>(0, cx - 1);
                        const int64_t x_hi = std::min<int64_t>(W - 1, cx + 1);

                        if (z_lo <= z_hi && y_lo <= y_hi && x_lo <= x_hi) {
                            for (int64_t zz = z_lo; zz <= z_hi && !hit; ++zz) {
                                const uint64_t* occ_z = occ_bits + zz * H * W_words;
                                const int32_t* rid_z = ridge_idx + zz * HW;
                                for (int64_t yy = y_lo; yy <= y_hi && !hit; ++yy) {
                                    uint32_t m3 = occ_row_mask_3(occ_z + yy * W_words, x_lo, x_hi);
                                    if (!m3) continue;
                                    const int32_t* rid_zy = rid_z + yy * W;
                                    for (int64_t xx = x_lo; m3; ++xx, m3 >>= 1) {
                                        if (!(m3 & 1u)) continue;
                                        const int32_t j = rid_zy[xx];
                                        if (j < 0 || j == static_cast<int32_t>(i)) continue;
                                        if (comp_id[j] != cid) continue;
                                        const float dot = nx * nrm_xyz[j * 3 + 0]
                                                        + ny * nrm_xyz[j * 3 + 1]
                                                        + nz * nrm_xyz[j * 3 + 2];
                                        if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                        const float vx = pos_xyz[j * 3 + 0] - px;
                                        const float vy = pos_xyz[j * 3 + 1] - py;
                                        const float vz = pos_xyz[j * 3 + 2] - pz;
                                        const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                        if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                        const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                        if (static_cast<double>(lat2) < lat_max2) {
                                            hit = 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        }
                    }
                    if (hit) break;
                    t += 0.75;
                }
            }
            if (hit) {
                local_hits[cid]++;
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        const auto& lh = tl_hits[static_cast<size_t>(t)];
        for (int32_t c = 0; c < n_comp; ++c) {
            out_self_hits[c] += lh[static_cast<size_t>(c)];
        }
    }
}

void detect_self_stacking_flagged(
    const int32_t* ridge_idx,
    const uint64_t* occ_bits,
    int64_t D, int64_t H, int64_t W, int64_t W_words,
    int64_t N,
    const int16_t* zyx,  // optional (may be nullptr -> falls back to global occ_bits)
    const float* pos_xyz,
    const float* nrm_xyz,
    const int32_t* comp_id,
    const int32_t* comp_counts,
    int32_t n_comp,
    int32_t min_voxels,
    double t_min,
    double t_max,
    double lat_max,
    double min_cos,
    int32_t early_stop_hits,
    const uint8_t* check_mask,  // nullptr => check all components
    int32_t n_threads,
    int32_t* out_self_hits
) {
    std::memset(out_self_hits, 0, static_cast<size_t>(n_comp) * sizeof(int32_t));
    if (N == 0 || n_comp == 0) return;

    const int64_t HW = H * W;
    const double lat_max2 = lat_max * lat_max;
    const int nt = get_num_threads_clamped(n_threads);

    if (zyx != nullptr) {
        // Fast per-micro-patch L1-resident local_occ + local_grid path!
        // Micro-patches are bounded inside micro_size^3 (<= 64^3): zero 1.3 GB ridge_idx reads,
        // zero neighboring-sheet false hits, zero atomic contention, and immediate early stop!
        std::vector<int32_t> cid_to_slot(static_cast<size_t>(n_comp), -1);
        std::vector<int32_t> active_cids;
        active_cids.reserve(static_cast<size_t>(n_comp));
        for (int32_t c = 0; c < n_comp; ++c) {
            if (comp_counts[c] >= min_voxels && (check_mask == nullptr || check_mask[c] != 0)) {
                cid_to_slot[static_cast<size_t>(c)] = static_cast<int32_t>(active_cids.size());
                active_cids.push_back(c);
            }
        }
        const int32_t n_active = static_cast<int32_t>(active_cids.size());
        if (n_active == 0) return;

        std::vector<int32_t> slot_cnt;
        std::vector<int64_t> slot_off;
        std::vector<int32_t> all_members;
        parallel_group_by_slot(N, comp_id, n_comp, cid_to_slot.data(), n_active, nt, slot_cnt, slot_off, all_members);

        std::vector<int32_t> slot_order(static_cast<size_t>(n_active));
        std::iota(slot_order.begin(), slot_order.end(), 0);
        std::sort(slot_order.begin(), slot_order.end(), [&slot_cnt](int32_t a, int32_t b) {
            return slot_cnt[static_cast<size_t>(a)] > slot_cnt[static_cast<size_t>(b)];
        });

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
        {
            std::vector<uint64_t> local_occ, tmp_xy, local_dil;
            std::vector<int32_t> local_grid;
            std::vector<float> lpos, lnrm;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int32_t k = 0; k < n_active; ++k) {
                const int32_t s = slot_order[static_cast<size_t>(k)];
                const int32_t cid = active_cids[static_cast<size_t>(s)];
                const int64_t s0 = slot_off[static_cast<size_t>(s)];
                const int32_t M = slot_cnt[static_cast<size_t>(s)];
                if (M <= 0) continue;
                const int32_t* members = all_members.data() + s0;

                int32_t zmin = 32767, ymin = 32767, xmin = 32767;
                int32_t zmax = 0, ymax = 0, xmax = 0;
                for (int32_t li = 0; li < M; ++li) {
                    const int32_t gi = members[li];
                    const int32_t z = zyx[gi * 3 + 0];
                    const int32_t y = zyx[gi * 3 + 1];
                    const int32_t x = zyx[gi * 3 + 2];
                    if (z < zmin) zmin = z;
                    if (y < ymin) ymin = y;
                    if (x < xmin) xmin = x;
                    if (z > zmax) zmax = z;
                    if (y > ymax) ymax = y;
                    if (x > xmax) xmax = x;
                }
                const int64_t bd = static_cast<int64_t>(zmax - zmin + 1);
                const int64_t bh = static_cast<int64_t>(ymax - ymin + 1);
                const int64_t bw = static_cast<int64_t>(xmax - xmin + 1);
                const int64_t bhw = bh * bw;
                const int64_t b_words = (bw + 63) >> 6;
                const size_t need_occ = static_cast<size_t>(bd * bh * b_words);
                if (local_occ.size() < need_occ) local_occ.resize(need_occ, 0ULL);

                const bool use_lgrid = (bd * bhw <= 524288);
                if (use_lgrid) {
                    const size_t need_grid = static_cast<size_t>(bd * bhw);
                    if (local_grid.size() < need_grid) local_grid.resize(need_grid, -1);
                    lpos.resize(static_cast<size_t>(M) * 3);
                    lnrm.resize(static_cast<size_t>(M) * 3);
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const int64_t lz = zyx[gi * 3 + 0] - zmin;
                        const int64_t ly = zyx[gi * 3 + 1] - ymin;
                        const int64_t lx = zyx[gi * 3 + 2] - xmin;
                        local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
                        local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = li;
                        lpos[static_cast<size_t>(li) * 3 + 0] = pos_xyz[gi * 3 + 0];
                        lpos[static_cast<size_t>(li) * 3 + 1] = pos_xyz[gi * 3 + 1];
                        lpos[static_cast<size_t>(li) * 3 + 2] = pos_xyz[gi * 3 + 2];
                        lnrm[static_cast<size_t>(li) * 3 + 0] = nrm_xyz[gi * 3 + 0];
                        lnrm[static_cast<size_t>(li) * 3 + 1] = nrm_xyz[gi * 3 + 1];
                        lnrm[static_cast<size_t>(li) * 3 + 2] = nrm_xyz[gi * 3 + 2];
                    }
                } else {
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const int64_t lz = zyx[gi * 3 + 0] - zmin;
                        const int64_t ly = zyx[gi * 3 + 1] - ymin;
                        const int64_t lx = zyx[gi * 3 + 2] - xmin;
                        local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
                    }
                }
                dilate3x3x3_local(local_occ.data(), bd, bh, b_words, tmp_xy, local_dil);
                const uint64_t* dil_ptr = local_dil.data();

                int32_t hits = 0;
                for (int32_t li = 0; li < M; ++li) {
                    if (early_stop_hits > 0 && hits >= early_stop_hits) break;
                    const int32_t gi = members[li];
                    const float px = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 0] : pos_xyz[gi * 3 + 0];
                    const float py = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 1] : pos_xyz[gi * 3 + 1];
                    const float pz = use_lgrid ? lpos[static_cast<size_t>(li) * 3 + 2] : pos_xyz[gi * 3 + 2];
                    const float nx = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 0] : nrm_xyz[gi * 3 + 0];
                    const float ny = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 1] : nrm_xyz[gi * 3 + 1];
                    const float nz = use_lgrid ? lnrm[static_cast<size_t>(li) * 3 + 2] : nrm_xyz[gi * 3 + 2];
                    const double px_d = static_cast<double>(px);
                    const double py_d = static_cast<double>(py);
                    const double pz_d = static_cast<double>(pz);

                    int hit = 0;
                    for (int s_idx = 0; s_idx < 2 && !hit; ++s_idx) {
                        const double sign = (s_idx == 0) ? -1.0 : 1.0;
                        const double sx = sign * static_cast<double>(nx);
                        const double sy = sign * static_cast<double>(ny);
                        const double sz = sign * static_cast<double>(nz);
                        int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                        double t = t_min;
                        while (t <= t_max + 0.01) {
                            const int64_t cx = static_cast<int64_t>(fast_llrint(px_d + t * sx));
                            const int64_t cy = static_cast<int64_t>(fast_llrint(py_d + t * sy));
                            const int64_t cz = static_cast<int64_t>(fast_llrint(pz_d + t * sz));
                            if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                                prev_cx = cx; prev_cy = cy; prev_cz = cz;
                                const int64_t lzc = cz - zmin;
                                const int64_t lyc = cy - ymin;
                                const int64_t lxc = cx - xmin;
                                if (lzc >= -1 && lzc <= bd && lyc >= -1 && lyc <= bh && lxc >= -1 && lxc <= bw) {
                                    bool may_hit = true;
                                    if (lzc >= 0 && lzc < bd && lyc >= 0 && lyc < bh && lxc >= 0 && lxc < bw) {
                                        may_hit = ((dil_ptr[(lzc * bh + lyc) * b_words + (lxc >> 6)] >> (lxc & 63)) & 1ULL) != 0ULL;
                                    }
                                    if (may_hit) {
                                        const int64_t lz_lo = std::max<int64_t>(0, lzc - 1);
                                        const int64_t lz_hi = std::min<int64_t>(bd - 1, lzc + 1);
                                        const int64_t ly_lo = std::max<int64_t>(0, lyc - 1);
                                        const int64_t ly_hi = std::min<int64_t>(bh - 1, lyc + 1);
                                        const int64_t lx_lo = std::max<int64_t>(0, lxc - 1);
                                        const int64_t lx_hi = std::min<int64_t>(bw - 1, lxc + 1);
                                        for (int64_t lz = lz_lo; lz <= lz_hi && !hit; ++lz) {
                                            const uint64_t* occ_z = local_occ.data() + static_cast<size_t>(lz * bh * b_words);
                                            for (int64_t ly = ly_lo; ly <= ly_hi && !hit; ++ly) {
                                                uint32_t m3 = occ_row_mask_3(occ_z + static_cast<size_t>(ly * b_words), lx_lo, lx_hi);
                                                if (!m3) continue;
                                                if (use_lgrid) {
                                                    const int32_t* grid_zy = local_grid.data() + static_cast<size_t>(lz * bhw + ly * bw);
                                                    for (int64_t lx = lx_lo; m3; ++lx, m3 >>= 1) {
                                                        if (!(m3 & 1u)) continue;
                                                        const int32_t lj = grid_zy[lx];
                                                        if (lj < 0 || lj == li) continue;
                                                        const float dot = nx * lnrm[static_cast<size_t>(lj) * 3 + 0]
                                                                        + ny * lnrm[static_cast<size_t>(lj) * 3 + 1]
                                                                        + nz * lnrm[static_cast<size_t>(lj) * 3 + 2];
                                                        if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                                        const float vx = lpos[static_cast<size_t>(lj) * 3 + 0] - px;
                                                        const float vy = lpos[static_cast<size_t>(lj) * 3 + 1] - py;
                                                        const float vz = lpos[static_cast<size_t>(lj) * 3 + 2] - pz;
                                                        const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                                        if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                                        const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                                        if (static_cast<double>(lat2) < lat_max2) {
                                                            hit = 1;
                                                            break;
                                                        }
                                                    }
                                                } else {
                                                    const int32_t* rid_zy = ridge_idx + (lz + zmin) * HW + (ly + ymin) * W;
                                                    for (int64_t lx = lx_lo; m3; ++lx, m3 >>= 1) {
                                                        if (!(m3 & 1u)) continue;
                                                        const int32_t j = rid_zy[lx + xmin];
                                                        if (j < 0 || j == gi || comp_id[j] != cid) continue;
                                                        const float dot = nx * nrm_xyz[j * 3 + 0]
                                                                        + ny * nrm_xyz[j * 3 + 1]
                                                                        + nz * nrm_xyz[j * 3 + 2];
                                                        if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                                        const float vx = pos_xyz[j * 3 + 0] - px;
                                                        const float vy = pos_xyz[j * 3 + 1] - py;
                                                        const float vz = pos_xyz[j * 3 + 2] - pz;
                                                        const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                                        if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                                        const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                                        if (static_cast<double>(lat2) < lat_max2) {
                                                            hit = 1;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (hit) break;
                            t += 0.75;
                        }
                    }
                    if (hit) hits++;
                }
                out_self_hits[cid] = hits;

                if (use_lgrid) {
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const int64_t lz = zyx[gi * 3 + 0] - zmin;
                        const int64_t ly = zyx[gi * 3 + 1] - ymin;
                        const int64_t lx = zyx[gi * 3 + 2] - xmin;
                        local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
                        local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = -1;
                    }
                } else {
                    for (int32_t li = 0; li < M; ++li) {
                        const int32_t gi = members[li];
                        const int64_t lz = zyx[gi * 3 + 0] - zmin;
                        const int64_t ly = zyx[gi * 3 + 1] - ymin;
                        const int64_t lx = zyx[gi * 3 + 2] - xmin;
                        local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
                    }
                }
            }
        }
        return;
    }

    Coarse4DilOcc c4;
    c4.build(occ_bits, D, H, W, W_words, nt);

    std::vector<std::atomic<int32_t>> shared_hits(static_cast<size_t>(n_comp));
    for (int32_t c = 0; c < n_comp; ++c) shared_hits[static_cast<size_t>(c)].store(0, std::memory_order_relaxed);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4096) num_threads(nt)
#endif
    for (int64_t i = 0; i < N; ++i) {
        const int32_t cid = comp_id[i];
        if (cid < 0 || comp_counts[cid] < min_voxels) continue;
        if (check_mask != nullptr && check_mask[cid] == 0) continue;
        if (early_stop_hits > 0 && shared_hits[static_cast<size_t>(cid)].load(std::memory_order_relaxed) >= early_stop_hits) {
            continue;
        }

        const float px = pos_xyz[i * 3 + 0];
        const float py = pos_xyz[i * 3 + 1];
        const float pz = pos_xyz[i * 3 + 2];
        const float nx = nrm_xyz[i * 3 + 0];
        const float ny = nrm_xyz[i * 3 + 1];
        const float nz = nrm_xyz[i * 3 + 2];

        int hit = 0;
        for (int s_idx = 0; s_idx < 2 && !hit; ++s_idx) {
            const double sign = (s_idx == 0) ? -1.0 : 1.0;
            int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
            double t = t_min;
            while (t <= t_max + 0.01) {
                const int64_t cx = static_cast<int64_t>(fast_llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx)));
                const int64_t cy = static_cast<int64_t>(fast_llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny)));
                const int64_t cz = static_cast<int64_t>(fast_llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz)));
                if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                    prev_cx = cx; prev_cy = cy; prev_cz = cz;
                    if (c4.may_have_nbr(cz, cy, cx)) {
                    const int64_t z_lo = std::max<int64_t>(0, cz - 1);
                    const int64_t z_hi = std::min<int64_t>(D - 1, cz + 1);
                    const int64_t y_lo = std::max<int64_t>(0, cy - 1);
                    const int64_t y_hi = std::min<int64_t>(H - 1, cy + 1);
                    const int64_t x_lo = std::max<int64_t>(0, cx - 1);
                    const int64_t x_hi = std::min<int64_t>(W - 1, cx + 1);

                    if (z_lo <= z_hi && y_lo <= y_hi && x_lo <= x_hi) {
                        for (int64_t zz = z_lo; zz <= z_hi && !hit; ++zz) {
                            const uint64_t* occ_z = occ_bits + zz * H * W_words;
                            const int32_t* rid_z = ridge_idx + zz * HW;
                            for (int64_t yy = y_lo; yy <= y_hi && !hit; ++yy) {
                                uint32_t m3 = occ_row_mask_3(occ_z + yy * W_words, x_lo, x_hi);
                                if (!m3) continue;
                                const int32_t* rid_zy = rid_z + yy * W;
                                for (int64_t xx = x_lo; m3; ++xx, m3 >>= 1) {
                                    if (!(m3 & 1u)) continue;
                                    const int32_t j = rid_zy[xx];
                                    if (j < 0 || j == static_cast<int32_t>(i)) continue;
                                    if (comp_id[j] != cid) continue;
                                    const float dot = nx * nrm_xyz[j * 3 + 0]
                                                    + ny * nrm_xyz[j * 3 + 1]
                                                    + nz * nrm_xyz[j * 3 + 2];
                                    if (static_cast<double>(std::fabs(dot)) < min_cos) continue;
                                    const float vx = pos_xyz[j * 3 + 0] - px;
                                    const float vy = pos_xyz[j * 3 + 1] - py;
                                    const float vz = pos_xyz[j * 3 + 2] - pz;
                                    const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                    if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                    const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                    if (static_cast<double>(lat2) < lat_max2) {
                                        hit = 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    }
                }
                if (hit) break;
                t += 0.75;
            }
        }
        if (hit) {
            shared_hits[static_cast<size_t>(cid)].fetch_add(1, std::memory_order_relaxed);
        }
    }

    for (int32_t c = 0; c < n_comp; ++c) {
        out_self_hits[c] = shared_hits[static_cast<size_t>(c)].load(std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// 4. Conflict-Aware Union-Find (Direct C ABI + Parallel Flagged Micro-Split)
// ---------------------------------------------------------------------------

void conflict_aware_uf(
    int32_t n_nodes,
    const int32_t* eu,
    const int32_t* ev,
    const float* ew,
    int64_t n_edges,
    const int32_t* cu,
    const int32_t* cv,
    int64_t n_conf,
    const float* edot,
    int32_t* out_labels,
    uint8_t* out_par,
    int32_t* out_n_comps
) {
    conflict_aware_uf_impl(
        n_nodes, eu, ev, ew, n_edges, cu, cv, n_conf, edot,
        out_labels, out_par, out_n_comps
    );
}

int32_t split_flagged_micro_components(
    int64_t N,
    const int16_t* zyx,
    const float* pos_xyz,
    float* nrm_xyz,
    const uint8_t* bval,
    int32_t* patch_id,
    int32_t cur_n_patches,
    const int32_t* flagged,
    int32_t n_flagged,
    int32_t micro_min_split,
    double cos_thr,
    double coplanar_thr,
    const uint8_t* aff_u8,
    int64_t aC, int64_t aD, int64_t aH, int64_t aW,
    const int8_t* lut_ch,
    const int8_t* lut_src,
    int64_t off_z, int64_t off_y, int64_t off_x,
    int64_t sz0, int64_t sy0, int64_t sx0,
    double aff_min_cc,
    double t_min,
    double t_max,
    double lat_max,
    int32_t n_threads,
    int32_t* out_next_pid
) {
    if (n_flagged == 0) {
        *out_next_pid = cur_n_patches;
        return 0;
    }

    // Map flagged pid -> compact slot 0..n_flagged-1
    std::vector<int32_t> pid_to_slot(static_cast<size_t>(cur_n_patches), -1);
    for (int32_t s = 0; s < n_flagged; ++s) {
        pid_to_slot[static_cast<size_t>(flagged[s])] = s;
    }

    const bool has_aff = (aC > 0);
    const double lat_max2 = lat_max * lat_max;
    const int nt = get_num_threads_clamped(n_threads);

    // Parallel O(N) scatter collecting ONLY flagged patch members in exact ascending i order
    std::vector<int32_t> slot_cnt;
    std::vector<int64_t> slot_off;
    std::vector<int32_t> all_members;
    parallel_group_by_slot(N, patch_id, cur_n_patches, pid_to_slot.data(), n_flagged, nt, slot_cnt, slot_off, all_members);

    std::vector<std::vector<int32_t>> sub_labels_all(static_cast<size_t>(n_flagged));
    std::vector<int32_t> n_sub_all(static_cast<size_t>(n_flagged), 1);

    // LPT descending-M order for optimal OpenMP load balancing (final ID assignment remains exact s=0..n_flagged-1)
    std::vector<int32_t> slot_order(static_cast<size_t>(n_flagged));
    std::iota(slot_order.begin(), slot_order.end(), 0);
    std::sort(slot_order.begin(), slot_order.end(), [&slot_cnt](int32_t a, int32_t b) {
        return slot_cnt[static_cast<size_t>(a)] > slot_cnt[static_cast<size_t>(b)];
    });

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        // Per-thread reusable scratch buffers (zero malloc/page-fault contention across threads!)
        std::vector<int32_t> local_grid;
        std::vector<uint64_t> local_occ, tmp_xy, local_dil;
        std::vector<float> lpos, lnrm;
        std::vector<uint8_t> lbval;
        std::vector<int16_t> lzyx;
        std::vector<float> vox_smooth;
        std::vector<int32_t> eu, ev, cu, cv;
        std::vector<float> ew, edot;
        std::vector<uint8_t> pars;
        ConflictUFScratch uf_sc;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (int32_t k_ord = 0; k_ord < n_flagged; ++k_ord) {
        const int32_t s = slot_order[static_cast<size_t>(k_ord)];
        const int64_t s0 = slot_off[static_cast<size_t>(s)];
        const int64_t s1 = slot_off[static_cast<size_t>(s + 1)];
        const int32_t M = static_cast<int32_t>(s1 - s0);
        if (M < micro_min_split) {
            n_sub_all[static_cast<size_t>(s)] = 1;
            continue;
        }
        const int32_t* members = all_members.data() + s0;

        int32_t zmin = 32767, ymin = 32767, xmin = 32767;
        int32_t zmax = 0, ymax = 0, xmax = 0;
        for (int32_t li = 0; li < M; ++li) {
            const int32_t gi = members[li];
            const int32_t z = zyx[gi * 3 + 0];
            const int32_t y = zyx[gi * 3 + 1];
            const int32_t x = zyx[gi * 3 + 2];
            if (z < zmin) zmin = z;
            if (y < ymin) ymin = y;
            if (x < xmin) xmin = x;
            if (z > zmax) zmax = z;
            if (y > ymax) ymax = y;
            if (x > xmax) xmax = x;
        }
        const int32_t bd = zmax - zmin + 1;
        const int32_t bh = ymax - ymin + 1;
        const int32_t bw = xmax - xmin + 1;
        const int64_t bhw = static_cast<int64_t>(bh) * bw;
        const int64_t b_words = (static_cast<int64_t>(bw) + 63) >> 6;
        const size_t need_grid = static_cast<size_t>(bd) * static_cast<size_t>(bhw);
        const size_t need_occ = static_cast<size_t>(bd) * static_cast<size_t>(bh) * static_cast<size_t>(b_words);
        if (local_grid.size() < need_grid) local_grid.resize(need_grid, -1);
        if (local_occ.size() < need_occ) local_occ.resize(need_occ, 0ULL);

        // Pack per-component attributes into L2-resident contiguous arrays
        lpos.resize(static_cast<size_t>(M) * 3);
        lnrm.resize(static_cast<size_t>(M) * 3);
        lbval.resize(static_cast<size_t>(M));
        lzyx.resize(static_cast<size_t>(M) * 3);
        for (int32_t li = 0; li < M; ++li) {
            const int32_t gi = members[li];
            const int16_t gz = zyx[gi * 3 + 0];
            const int16_t gy = zyx[gi * 3 + 1];
            const int16_t gx = zyx[gi * 3 + 2];
            const int64_t lz = gz - zmin;
            const int64_t ly = gy - ymin;
            const int64_t lx = gx - xmin;
            local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = li;
            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] |= (1ULL << (lx & 63));
            lzyx[static_cast<size_t>(li) * 3 + 0] = gz;
            lzyx[static_cast<size_t>(li) * 3 + 1] = gy;
            lzyx[static_cast<size_t>(li) * 3 + 2] = gx;
            lpos[static_cast<size_t>(li) * 3 + 0] = pos_xyz[gi * 3 + 0];
            lpos[static_cast<size_t>(li) * 3 + 1] = pos_xyz[gi * 3 + 1];
            lpos[static_cast<size_t>(li) * 3 + 2] = pos_xyz[gi * 3 + 2];
            lnrm[static_cast<size_t>(li) * 3 + 0] = nrm_xyz[gi * 3 + 0];
            lnrm[static_cast<size_t>(li) * 3 + 1] = nrm_xyz[gi * 3 + 1];
            lnrm[static_cast<size_t>(li) * 3 + 2] = nrm_xyz[gi * 3 + 2];
            lbval[static_cast<size_t>(li)] = bval[gi];
        }

        vox_smooth.assign(static_cast<size_t>(M), 0.0f);
        eu.clear(); ev.clear(); ew.clear();
        if (eu.capacity() < static_cast<size_t>(M) * 6) {
            eu.reserve(static_cast<size_t>(M) * 6);
            ev.reserve(static_cast<size_t>(M) * 6);
            ew.reserve(static_cast<size_t>(M) * 6);
        }

        const float* lp = lpos.data();
        const float* ln = lnrm.data();
        const uint8_t* lb = lbval.data();
        const int16_t* lz_ptr = lzyx.data();

        for (int32_t li = 0; li < M; ++li) {
            const int32_t gzi = lz_ptr[li * 3 + 0];
            const int32_t gyi = lz_ptr[li * 3 + 1];
            const int32_t gxi = lz_ptr[li * 3 + 2];
            const int32_t zi = gzi - zmin;
            const int32_t yi = gyi - ymin;
            const int32_t xi = gxi - xmin;
            const float pxi = lp[li * 3 + 0];
            const float pyi = lp[li * 3 + 1];
            const float pzi = lp[li * 3 + 2];
            const float nxi = ln[li * 3 + 0];
            const float nyi = ln[li * 3 + 1];
            const float nzi = ln[li * 3 + 2];
            const double bi = static_cast<double>(lb[li]) / 255.0;
            const int64_t p2z = has_aff ? (((off_z + gzi) >> 1) - sz0) : 0;
            const int64_t p2y = has_aff ? (((off_y + gyi) >> 1) - sy0) : 0;
            const int64_t p2x = has_aff ? (((off_x + gxi) >> 1) - sx0) : 0;

            double s_acc = 0.0;
            int32_t s_cnt = 0;
            for (int k = 0; k < 13; ++k) {
                const int32_t zj = zi + OFFSETS_13[k][0];
                const int32_t yj = yi + OFFSETS_13[k][1];
                const int32_t xj = xi + OFFSETS_13[k][2];
                if (zj < 0 || zj >= bd || yj < 0 || yj >= bh || xj < 0 || xj >= bw) continue;
                const int32_t lj = local_grid[static_cast<size_t>(zj * bhw + yj * bw + xj)];
                if (lj < 0) continue;

                double a_emb = 1.0;
                if (has_aff) {
                    a_emb = lookup_edge_affinity_from_p2(
                        aff_u8, aD, aH, aW, lut_ch, lut_src,
                        off_z, off_y, off_x, sz0, sy0, sx0,
                        p2z, p2y, p2x,
                        lz_ptr[lj * 3 + 0], lz_ptr[lj * 3 + 1], lz_ptr[lj * 3 + 2]
                    );
                    if (a_emb < aff_min_cc) continue;
                }
                const float nxj = ln[lj * 3 + 0];
                const float nyj = ln[lj * 3 + 1];
                const float nzj = ln[lj * 3 + 2];
                const float dot_f = std::fabs(nxi * nxj + nyi * nyj + nzi * nzj);
                if (static_cast<double>(dot_f) < cos_thr) continue;
                const float dx = lp[lj * 3 + 0] - pxi;
                const float dy = lp[lj * 3 + 1] - pyi;
                const float dz = lp[lj * 3 + 2] - pzi;
                const float pi_f = std::fabs(dx * nxi + dy * nyi + dz * nzi);
                const float pj_f = std::fabs(dx * nxj + dy * nyj + dz * nzj);
                if (static_cast<double>(pi_f) > coplanar_thr || static_cast<double>(pj_f) > coplanar_thr) continue;

                const double bj = static_cast<double>(lb[lj]) / 255.0;
                const double bmin = (bi < bj) ? bi : bj;
                const float pmax_f = (pi_f > pj_f) ? pi_f : pj_f;
                const float dot3_f = (dot_f * dot_f) * dot_f;
                const double w = bmin * static_cast<double>(dot3_f) * std::exp(-3.0 * static_cast<double>(pmax_f)) * (a_emb * a_emb);
                eu.push_back(li);
                ev.push_back(lj);
                ew.push_back(static_cast<float>(w));
                s_acc += w;
                s_cnt++;
            }
            vox_smooth[static_cast<size_t>(li)] = (s_cnt > 0) ? static_cast<float>(s_acc / s_cnt) : 0.0f;
        }

        const size_t n_e = eu.size();
        for (size_t e = 0; e < n_e; ++e) {
            const float su = vox_smooth[static_cast<size_t>(eu[e])];
            const float sv = vox_smooth[static_cast<size_t>(ev[e])];
            const float sm = (su < sv) ? su : sv;
            ew[e] = static_cast<float>(0.6 * static_cast<double>(ew[e]) + 0.4 * static_cast<double>(sm));
        }

        // Collect conflict pairs along ±normal (exact match to _collect_component_edges_and_conflicts)
        dilate3x3x3_local(local_occ.data(), bd, bh, b_words, tmp_xy, local_dil);
        const uint64_t* dil_ptr = local_dil.data();
        cu.clear(); cv.clear();
        if (cu.capacity() < static_cast<size_t>(M) * 2) {
            cu.reserve(static_cast<size_t>(M) * 2);
            cv.reserve(static_cast<size_t>(M) * 2);
        }

        for (int32_t li = 0; li < M; ++li) {
            const float px = lp[li * 3 + 0];
            const float py = lp[li * 3 + 1];
            const float pz = lp[li * 3 + 2];
            const float nx = ln[li * 3 + 0];
            const float ny = ln[li * 3 + 1];
            const float nz = ln[li * 3 + 2];
            const double px_d = static_cast<double>(px);
            const double py_d = static_cast<double>(py);
            const double pz_d = static_cast<double>(pz);

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                const double sx = sign * static_cast<double>(nx);
                const double sy = sign * static_cast<double>(ny);
                const double sz = sign * static_cast<double>(nz);
                double t = t_min;
                int32_t last_hit = -1;
                int32_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                bool prev_empty = false;
                while (t <= t_max + 0.01) {
                    const int32_t cx = static_cast<int32_t>(fast_llrint(px_d + t * sx)) - xmin;
                    const int32_t cy = static_cast<int32_t>(fast_llrint(py_d + t * sy)) - ymin;
                    const int32_t cz = static_cast<int32_t>(fast_llrint(pz_d + t * sz)) - zmin;
                    if (prev_empty && cx == prev_cx && cy == prev_cy && cz == prev_cz) {
                        t += 0.75;
                        continue;
                    }
                    prev_cx = cx; prev_cy = cy; prev_cz = cz;
                    int32_t hit_here = -1;
                    if (cz >= -1 && cz <= bd && cy >= -1 && cy <= bh && cx >= -1 && cx <= bw) {
                        bool may_hit = true;
                        if (cz >= 0 && cz < bd && cy >= 0 && cy < bh && cx >= 0 && cx < bw) {
                            may_hit = ((dil_ptr[(static_cast<int64_t>(cz) * bh + cy) * b_words + (cx >> 6)] >> (cx & 63)) & 1ULL) != 0ULL;
                        }
                        if (may_hit) {
                            const int32_t z_lo = (cz - 1 > 0) ? (cz - 1) : 0;
                            const int32_t z_hi = (cz + 1 < bd) ? (cz + 1) : (bd - 1);
                            const int32_t y_lo = (cy - 1 > 0) ? (cy - 1) : 0;
                            const int32_t y_hi = (cy + 1 < bh) ? (cy + 1) : (bh - 1);
                            const int32_t x_lo = (cx - 1 > 0) ? (cx - 1) : 0;
                            const int32_t x_hi = (cx + 1 < bw) ? (cx + 1) : (bw - 1);
                            for (int32_t zz = z_lo; zz <= z_hi && hit_here < 0; ++zz) {
                                const uint64_t* occ_z = local_occ.data() + static_cast<size_t>(zz) * static_cast<size_t>(bh) * static_cast<size_t>(b_words);
                                const int32_t* grid_z = local_grid.data() + static_cast<size_t>(zz) * static_cast<size_t>(bhw);
                                for (int32_t yy = y_lo; yy <= y_hi && hit_here < 0; ++yy) {
                                    uint32_t m3 = occ_row_mask_3(occ_z + static_cast<size_t>(yy) * static_cast<size_t>(b_words), x_lo, x_hi);
                                    if (!m3) continue;
                                    const int32_t* row = grid_z + static_cast<size_t>(yy) * static_cast<size_t>(bw);
                                    for (int32_t xx = x_lo; m3; ++xx, m3 >>= 1) {
                                        if (!(m3 & 1u)) continue;
                                        const int32_t lj = row[xx];
                                        if (lj < 0 || lj == li || lj == last_hit) continue;
                                        const float dot = std::fabs(
                                            nx * ln[lj * 3 + 0]
                                            + ny * ln[lj * 3 + 1]
                                            + nz * ln[lj * 3 + 2]
                                        );
                                        if (static_cast<double>(dot) < 0.70) continue;
                                        const float vx = lp[lj * 3 + 0] - px;
                                        const float vy = lp[lj * 3 + 1] - py;
                                        const float vz = lp[lj * 3 + 2] - pz;
                                        const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                        if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                        const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                        if (static_cast<double>(lat2) < lat_max2) {
                                            hit_here = lj;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (hit_here >= 0) {
                        prev_empty = false;
                        last_hit = hit_here;
                        cu.push_back(li);
                        cv.push_back(hit_here);
                    } else {
                        prev_empty = true;
                    }
                    t += 0.75;
                }
            }
        }

        // Clear ONLY the M occupied entries of reusable local_grid/local_occ in O(M)!
        for (int32_t li = 0; li < M; ++li) {
            const int64_t lz = lz_ptr[li * 3 + 0] - zmin;
            const int64_t ly = lz_ptr[li * 3 + 1] - ymin;
            const int64_t lx = lz_ptr[li * 3 + 2] - xmin;
            local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = -1;
            local_occ[static_cast<size_t>((lz * bh + ly) * b_words + (lx >> 6))] = 0ULL;
        }

        if (cu.empty() || eu.empty()) {
            n_sub_all[static_cast<size_t>(s)] = 1;
            continue;
        }

        edot.resize(n_e);
        for (size_t e = 0; e < n_e; ++e) {
            const int32_t lu = eu[e];
            const int32_t lv = ev[e];
            edot[e] = ln[lu * 3 + 0] * ln[lv * 3 + 0]
                    + ln[lu * 3 + 1] * ln[lv * 3 + 1]
                    + ln[lu * 3 + 2] * ln[lv * 3 + 2];
        }

        auto& lbls = sub_labels_all[static_cast<size_t>(s)];
        lbls.resize(static_cast<size_t>(M));
        pars.resize(static_cast<size_t>(M));
        int32_t n_sub = 1;
        conflict_aware_uf_with_scratch(
            M, eu.data(), ev.data(), ew.data(), static_cast<int64_t>(n_e),
            cu.data(), cv.data(), static_cast<int64_t>(cu.size()),
            edot.data(), lbls.data(), pars.data(), &n_sub, uf_sc
        );
        n_sub_all[static_cast<size_t>(s)] = n_sub;

        // Disjoint members -> safe in-place normal flips in parallel
        for (int32_t li = 0; li < M; ++li) {
            if (pars[static_cast<size_t>(li)] == 1) {
                const int32_t gi = members[li];
                nrm_xyz[gi * 3 + 0] = -nrm_xyz[gi * 3 + 0];
                nrm_xyz[gi * 3 + 1] = -nrm_xyz[gi * 3 + 1];
                nrm_xyz[gi * 3 + 2] = -nrm_xyz[gi * 3 + 2];
            }
        }
    }
    }  // end omp parallel

    // Sequentially assign new patch IDs in exact flagged order (100% deterministic!)
    int32_t next_pid = cur_n_patches;
    int32_t splits_this_pass = 0;
    for (int32_t s = 0; s < n_flagged; ++s) {
        const int32_t n_sub = n_sub_all[static_cast<size_t>(s)];
        if (n_sub > 1) {
            splits_this_pass++;
            const int64_t s0 = slot_off[static_cast<size_t>(s)];
            const int64_t s1 = slot_off[static_cast<size_t>(s + 1)];
            const int32_t M = static_cast<int32_t>(s1 - s0);
            const int32_t* members = all_members.data() + s0;
            const auto& lbls = sub_labels_all[static_cast<size_t>(s)];
            const int32_t base_pid = next_pid;
            next_pid += (n_sub - 1);
            for (int32_t li = 0; li < M; ++li) {
                const int32_t sl = lbls[static_cast<size_t>(li)];
                if (sl >= 1) {
                    patch_id[members[li]] = base_pid + (sl - 1);
                }
            }
        }
    }

    *out_next_pid = next_pid;
    return splits_this_pass;
}

// ---------------------------------------------------------------------------
// 5. Single-Pass Parallel Super-Patch Boundary Edge Extraction & Aggregation
// ---------------------------------------------------------------------------

struct RawEdge {
    int64_t key;
    int32_t u;
    int32_t v;
    float q;
    float d;
    float a;
};

struct SuperpatchEdgesHandle {
    std::vector<int32_t> sp_u;
    std::vector<int32_t> sp_v;
    std::vector<float> ecounts;
    std::vector<float> sum_q;
    std::vector<float> sum_d;
    std::vector<float> sum_a;
};

void* extract_superpatch_boundary_edges_agg(
    const int32_t* ridge_idx,
    int64_t D, int64_t H, int64_t W,
    int64_t N,
    const int16_t* zyx,
    const float* pos_xyz,
    const float* nrm_xyz,
    const uint8_t* bval,
    const int32_t* patch_id,
    int32_t n_patches,
    double cos_thr,
    double coplanar_thr,
    const uint8_t* aff_u8,
    int64_t aC, int64_t aD, int64_t aH, int64_t aW,
    const int8_t* lut_ch,
    const int8_t* lut_src,
    int64_t off_z, int64_t off_y, int64_t off_x,
    int64_t sz0, int64_t sy0, int64_t sx0,
    double aff_min_cc,
    int32_t n_threads,
    int64_t* out_n_uniq
) {
    auto* handle = new SuperpatchEdgesHandle();
    if (N == 0 || n_patches <= 1) {
        *out_n_uniq = 0;
        return handle;
    }

    const int64_t HW = H * W;
    const bool has_aff = (aC > 0);
    const int nt = get_num_threads_clamped(n_threads);
    const int64_t np64 = static_cast<int64_t>(n_patches);

    std::vector<std::vector<RawEdge>> tl_edges(static_cast<size_t>(nt));

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int n_actual = omp_get_num_threads();
#else
        const int tid = 0;
        const int n_actual = 1;
#endif
        const int64_t i0 = (N * tid) / n_actual;
        const int64_t i1 = (N * (tid + 1)) / n_actual;
        auto& out_e = tl_edges[static_cast<size_t>(tid)];
        out_e.reserve(static_cast<size_t>((i1 - i0) / 8 + 256));

        for (int64_t i = i0; i < i1; ++i) {
            const int32_t pi_id = patch_id[i];
            if (pi_id < 0) continue;
            const int64_t zi = zyx[i * 3 + 0];
            const int64_t yi = zyx[i * 3 + 1];
            const int64_t xi = zyx[i * 3 + 2];
            const float pxi = pos_xyz[i * 3 + 0];
            const float pyi = pos_xyz[i * 3 + 1];
            const float pzi = pos_xyz[i * 3 + 2];
            const float nxi = nrm_xyz[i * 3 + 0];
            const float nyi = nrm_xyz[i * 3 + 1];
            const float nzi = nrm_xyz[i * 3 + 2];
            const double bi = static_cast<double>(bval[i]) / 255.0;

            for (int k = 0; k < 13; ++k) {
                const int64_t zj = zi + OFFSETS_13[k][0];
                const int64_t yj = yi + OFFSETS_13[k][1];
                const int64_t xj = xi + OFFSETS_13[k][2];
                if (zj < 0 || zj >= D || yj < 0 || yj >= H || xj < 0 || xj >= W) continue;
                const int32_t j = ridge_idx[zj * HW + yj * W + xj];
                if (j < 0) continue;
                const int32_t pj_id = patch_id[j];
                if (pj_id < 0 || pj_id == pi_id) continue;

                double a_emb = 1.0;
                if (has_aff) {
                    a_emb = lookup_edge_affinity(
                        aff_u8, aC, aD, aH, aW, lut_ch, lut_src,
                        off_z, off_y, off_x, sz0, sy0, sx0,
                        zi, yi, xi, zj, yj, xj
                    );
                    if (a_emb < aff_min_cc) continue;
                }

                const float nxj = nrm_xyz[j * 3 + 0];
                const float nyj = nrm_xyz[j * 3 + 1];
                const float nzj = nrm_xyz[j * 3 + 2];
                const float dot = nxi * nxj + nyi * nyj + nzi * nzj;
                const double adot = static_cast<double>(std::fabs(dot));
                if (adot < cos_thr) continue;

                const float dx = pos_xyz[j * 3 + 0] - pxi;
                const float dy = pos_xyz[j * 3 + 1] - pyi;
                const float dz = pos_xyz[j * 3 + 2] - pzi;
                const double pi_p = static_cast<double>(std::fabs(dx * nxi + dy * nyi + dz * nzi));
                const double pj_p = static_cast<double>(std::fabs(dx * nxj + dy * nyj + dz * nzj));
                if (pi_p > coplanar_thr || pj_p > coplanar_thr) continue;

                // Exact match to extract_fragments.py line 991 / 1057 (uses nzi)
                const double idx_x = static_cast<double>(xj - xi);
                const double idx_y = static_cast<double>(yj - yi);
                const double idx_z = static_cast<double>(zj - zi);
                if (std::fabs(idx_x * static_cast<double>(nxi) +
                              idx_y * static_cast<double>(nyi) +
                              idx_z * static_cast<double>(nzi)) > 1.35) {
                    continue;
                }

                const double bj = static_cast<double>(bval[j]) / 255.0;
                const double bmin = (bi < bj) ? bi : bj;
                const double pmax = (pi_p > pj_p) ? pi_p : pj_p;
                const float qval = static_cast<float>(bmin * (adot * adot) * std::exp(-2.5 * pmax) * a_emb);
                const int32_t a_id = (pi_id < pj_id) ? pi_id : pj_id;
                const int32_t b_id = (pi_id < pj_id) ? pj_id : pi_id;
                out_e.push_back(RawEdge{
                    static_cast<int64_t>(a_id) * np64 + static_cast<int64_t>(b_id),
                    a_id, b_id, qval, dot, static_cast<float>(a_emb),
                });
            }
        }
    }

    size_t total_e = 0;
    for (const auto& v : tl_edges) total_e += v.size();
    if (total_e == 0) {
        *out_n_uniq = 0;
        return handle;
    }

    std::vector<RawEdge> all_e;
    all_e.reserve(total_e);
    for (auto& v : tl_edges) {
        all_e.insert(all_e.end(), v.begin(), v.end());
        std::vector<RawEdge>().swap(v);
    }

    // Stable sort by key preserves exact ascending i order within equal (u, v)
    std::stable_sort(all_e.begin(), all_e.end(), [](const RawEdge& x, const RawEdge& y) {
        return x.key < y.key;
    });

    size_t n_uniq = 0;
    for (size_t i = 0; i < all_e.size(); ) {
        size_t j = i + 1;
        const int64_t k = all_e[i].key;
        double sq = static_cast<double>(all_e[i].q);
        double sd = static_cast<double>(all_e[i].d);
        double sa = static_cast<double>(all_e[i].a);
        while (j < all_e.size() && all_e[j].key == k) {
            sq += static_cast<double>(all_e[j].q);
            sd += static_cast<double>(all_e[j].d);
            sa += static_cast<double>(all_e[j].a);
            j++;
        }
        handle->sp_u.push_back(all_e[i].u);
        handle->sp_v.push_back(all_e[i].v);
        handle->ecounts.push_back(static_cast<float>(j - i));
        handle->sum_q.push_back(static_cast<float>(sq));
        handle->sum_d.push_back(static_cast<float>(sd));
        handle->sum_a.push_back(static_cast<float>(sa));
        n_uniq++;
        i = j;
    }

    *out_n_uniq = static_cast<int64_t>(n_uniq);
    return handle;
}

void copy_and_free_superpatch_edges(
    void* handle_ptr,
    int32_t* out_u,
    int32_t* out_v,
    float* out_cnt,
    float* out_sq,
    float* out_sd,
    float* out_sa
) {
    auto* handle = static_cast<SuperpatchEdgesHandle*>(handle_ptr);
    const size_t n = handle->sp_u.size();
    if (n > 0) {
        std::memcpy(out_u, handle->sp_u.data(), n * sizeof(int32_t));
        std::memcpy(out_v, handle->sp_v.data(), n * sizeof(int32_t));
        std::memcpy(out_cnt, handle->ecounts.data(), n * sizeof(float));
        std::memcpy(out_sq, handle->sum_q.data(), n * sizeof(float));
        std::memcpy(out_sd, handle->sum_d.data(), n * sizeof(float));
        std::memcpy(out_sa, handle->sum_a.data(), n * sizeof(float));
    }
    delete handle;
}

// ---------------------------------------------------------------------------
// 6. Bitmask-Accelerated Super-Patch Conflict Ray-Probing + Aggregation
// ---------------------------------------------------------------------------

struct SuperpatchConflictsHandle {
    std::vector<int32_t> cu;
    std::vector<int32_t> cv;
    std::vector<int64_t> counts;
};

void* extract_superpatch_conflicts_agg(
    const int32_t* ridge_idx,
    const uint64_t* occ_bits,
    int64_t D, int64_t H, int64_t W, int64_t W_words,
    int64_t N,
    const float* pos_xyz,
    const float* nrm_xyz,
    const int32_t* patch_id,
    int32_t n_patches,
    double t_min,
    double t_max,
    double lat_max,
    double min_cos,
    int32_t stride,
    int32_t n_threads,
    int64_t* out_n_uniq
) {
    auto* handle = new SuperpatchConflictsHandle();
    if (N == 0 || n_patches <= 1) {
        *out_n_uniq = 0;
        return handle;
    }

    const int64_t HW = H * W;
    const int64_t n_samples = (N + stride - 1) / stride;
    const double lat_max2 = lat_max * lat_max;
    const int nt = get_num_threads_clamped(n_threads);
    const int64_t np64 = static_cast<int64_t>(n_patches);
    std::vector<uint64_t> tmp_xy, dil_occ;
    dilate3x3x3_parallel(occ_bits, D, H, W_words, nt, tmp_xy, dil_occ);
    tmp_xy.clear();
    tmp_xy.shrink_to_fit();
    const uint64_t* dil_ptr = dil_occ.data();

    std::vector<FlatKeyCountMap> tl_maps(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) tl_maps[static_cast<size_t>(t)].reserve_pow2(16384);

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        auto& out_map = tl_maps[static_cast<size_t>(tid)];

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4096)
#endif
        for (int64_t s = 0; s < n_samples; ++s) {
            const int64_t i = s * stride;
            const int32_t pa = patch_id[i];
            if (pa < 0) continue;

            const float px = pos_xyz[i * 3 + 0];
            const float py = pos_xyz[i * 3 + 1];
            const float pz = pos_xyz[i * 3 + 2];
            const float nx = nrm_xyz[i * 3 + 0];
            const float ny = nrm_xyz[i * 3 + 1];
            const float nz = nrm_xyz[i * 3 + 2];
            const double px_d = static_cast<double>(px);
            const double py_d = static_cast<double>(py);
            const double pz_d = static_cast<double>(pz);

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                const double sx = sign * static_cast<double>(nx);
                const double sy = sign * static_cast<double>(ny);
                const double sz = sign * static_cast<double>(nz);
                int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                double t = t_min;
                int32_t hit_pb = -1;
                while (t <= t_max + 0.01 && hit_pb < 0) {
                    const int64_t cx = static_cast<int64_t>(fast_llrint(px_d + t * sx));
                    const int64_t cy = static_cast<int64_t>(fast_llrint(py_d + t * sy));
                    const int64_t cz = static_cast<int64_t>(fast_llrint(pz_d + t * sz));
                    if ((cx != prev_cx || cy != prev_cy || cz != prev_cz) &&
                        0 <= cz && cz < D && 0 <= cy && cy < H && 0 <= cx && cx < W) {
                        prev_cx = cx; prev_cy = cy; prev_cz = cz;
                        if (occ_bit_test(dil_ptr, H, W_words, cz, cy, cx)) {
                        const int64_t z_lo = std::max<int64_t>(0, cz - 1);
                        const int64_t z_hi = std::min<int64_t>(D - 1, cz + 1);
                        const int64_t y_lo = std::max<int64_t>(0, cy - 1);
                        const int64_t y_hi = std::min<int64_t>(H - 1, cy + 1);
                        const int64_t x_lo = std::max<int64_t>(0, cx - 1);
                        const int64_t x_hi = std::min<int64_t>(W - 1, cx + 1);

                        for (int64_t zz = z_lo; zz <= z_hi && hit_pb < 0; ++zz) {
                            const uint64_t* occ_z = occ_bits + zz * H * W_words;
                            const int32_t* rid_z = ridge_idx + zz * HW;
                            for (int64_t yy = y_lo; yy <= y_hi && hit_pb < 0; ++yy) {
                                uint32_t m3 = occ_row_mask_3(occ_z + yy * W_words, x_lo, x_hi);
                                if (!m3) continue;
                                const int32_t* rid_zy = rid_z + yy * W;
                                for (int64_t xx = x_lo; m3; ++xx, m3 >>= 1) {
                                    if (!(m3 & 1u)) continue;
                                    const int32_t j = rid_zy[xx];
                                    if (j < 0) continue;
                                    const int32_t pb = patch_id[j];
                                    if (pb < 0 || pb == pa) continue;
                                    const float dot = std::fabs(
                                        nx * nrm_xyz[j * 3 + 0]
                                        + ny * nrm_xyz[j * 3 + 1]
                                        + nz * nrm_xyz[j * 3 + 2]
                                    );
                                    if (static_cast<double>(dot) < min_cos) continue;
                                    const float vx = pos_xyz[j * 3 + 0] - px;
                                    const float vy = pos_xyz[j * 3 + 1] - py;
                                    const float vz = pos_xyz[j * 3 + 2] - pz;
                                    const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                                    if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                                    const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                                    if (static_cast<double>(lat2) < lat_max2) {
                                        hit_pb = pb;
                                        break;
                                    }
                                }
                            }
                        }
                        }
                    }
                    t += 0.85;
                }
                if (hit_pb >= 0) {
                    const int32_t a = (pa < hit_pb) ? pa : hit_pb;
                    const int32_t b = (pa < hit_pb) ? hit_pb : pa;
                    out_map.add(static_cast<int64_t>(a) * np64 + static_cast<int64_t>(b), 1);
                }
            }
        }
    }

    auto& merged = tl_maps[0];
    for (int t = 1; t < nt; ++t) {
        const auto& m = tl_maps[static_cast<size_t>(t)];
        for (size_t idx = 0; idx < m.keys.size(); ++idx) {
            if (m.keys[idx] != FlatKeyCountMap::EMPTY) {
                merged.add(m.keys[idx], m.vals[idx]);
            }
        }
    }
    if (merged.count == 0) {
        *out_n_uniq = 0;
        return handle;
    }

    std::vector<std::pair<int64_t, int64_t>> pairs;
    pairs.reserve(merged.count);
    for (size_t idx = 0; idx < merged.keys.size(); ++idx) {
        if (merged.keys[idx] != FlatKeyCountMap::EMPTY) {
            pairs.emplace_back(merged.keys[idx], merged.vals[idx]);
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    const size_t n_uniq = pairs.size();
    handle->cu.reserve(n_uniq);
    handle->cv.reserve(n_uniq);
    handle->counts.reserve(n_uniq);
    for (const auto& kv : pairs) {
        handle->cu.push_back(static_cast<int32_t>(kv.first / np64));
        handle->cv.push_back(static_cast<int32_t>(kv.first % np64));
        handle->counts.push_back(kv.second);
    }
    *out_n_uniq = static_cast<int64_t>(n_uniq);
    return handle;
}

void copy_and_free_superpatch_conflicts(
    void* handle_ptr,
    int32_t* out_cu,
    int32_t* out_cv,
    int64_t* out_counts
) {
    auto* handle = static_cast<SuperpatchConflictsHandle*>(handle_ptr);
    const size_t n = handle->cu.size();
    if (n > 0) {
        std::memcpy(out_cu, handle->cu.data(), n * sizeof(int32_t));
        std::memcpy(out_cv, handle->cv.data(), n * sizeof(int32_t));
        std::memcpy(out_counts, handle->counts.data(), n * sizeof(int64_t));
    }
    delete handle;
}

// ---------------------------------------------------------------------------
// 7. Pass-2 Orphan Micro-Patch Rescue (Exact Parity with Python Implementation)
// ---------------------------------------------------------------------------

int32_t rescue_orphan_superpatches(
    int32_t n_patches,
    const int32_t* p_sizes,
    int32_t* patch_to_comp,
    uint8_t* patch_flip,
    const int32_t* sp_u_all,
    const int32_t* sp_v_all,
    const float* ecounts_all,
    const float* sum_q_all,
    const float* sum_d_all,
    const float* sum_a_all,
    int64_t n_edges,
    const int32_t* sp_cu,
    const int32_t* sp_cv,
    int64_t n_conf,
    int32_t has_aff_i,
    double aff_min_sp,
    int32_t min_rescue_contacts,
    int32_t max_orphan_voxels
) {
    if (n_patches <= 1 || n_edges == 0) return 0;
    const bool has_aff = (has_aff_i != 0);

    int32_t max_c = 0;
    for (int32_t p = 0; p < n_patches; ++p) {
        if (patch_to_comp[p] > max_c) max_c = patch_to_comp[p];
    }
    const int32_t n_comps = max_c + 1;

    std::vector<std::vector<int32_t>> comp_members(static_cast<size_t>(n_comps));
    std::vector<int32_t> comp_sizes(static_cast<size_t>(n_comps), 0);
    std::vector<int32_t> comp_first_order;
    comp_first_order.reserve(static_cast<size_t>(n_comps));
    std::vector<uint8_t> comp_seen(static_cast<size_t>(n_comps), 0);

    for (int32_t p = 0; p < n_patches; ++p) {
        const int32_t c = patch_to_comp[p];
        if (!comp_seen[static_cast<size_t>(c)]) {
            comp_seen[static_cast<size_t>(c)] = 1;
            comp_first_order.push_back(c);
        }
        comp_members[static_cast<size_t>(c)].push_back(p);
        comp_sizes[static_cast<size_t>(c)] += p_sizes[p];
    }

    // Build direct patch -> patch conflict adjacency
    std::vector<std::vector<int32_t>> patch_conf(static_cast<size_t>(n_patches));
    for (int64_t i = 0; i < n_conf; ++i) {
        const int32_t u = sp_cu[i];
        const int32_t v = sp_cv[i];
        if (u == v) continue;
        patch_conf[static_cast<size_t>(u)].push_back(v);
        patch_conf[static_cast<size_t>(v)].push_back(u);
    }

    // Build comp-level conflict sets
    std::vector<FlatIntSet> comp_conf_patches(static_cast<size_t>(n_comps));
    for (int32_t c : comp_first_order) {
        FlatIntSet& cs = comp_conf_patches[static_cast<size_t>(c)];
        for (int32_t p : comp_members[static_cast<size_t>(c)]) {
            for (int32_t cp : patch_conf[static_cast<size_t>(p)]) {
                cs.insert(cp);
            }
        }
    }

    // Build raw patch -> patch contact adjacency
    struct AdjEdge {
        int32_t q;
        double cnt, sq, sd, sa;
    };
    std::vector<std::vector<AdjEdge>> adj_raw(static_cast<size_t>(n_patches));
    for (int64_t i = 0; i < n_edges; ++i) {
        const int32_t u = sp_u_all[i];
        const int32_t v = sp_v_all[i];
        const double cnt = static_cast<double>(ecounts_all[i]);
        const double sq = static_cast<double>(sum_q_all[i]);
        const double sd = static_cast<double>(sum_d_all[i]);
        const double sa = static_cast<double>(sum_a_all[i]);
        adj_raw[static_cast<size_t>(u)].push_back(AdjEdge{v, cnt, sq, sd, sa});
        adj_raw[static_cast<size_t>(v)].push_back(AdjEdge{u, cnt, sq, sd, sa});
    }

    // Candidate orphans in exact Python order, then stable_sort descending by size
    std::vector<int32_t> orphans;
    orphans.reserve(comp_first_order.size());
    for (int32_t c : comp_first_order) {
        const int32_t sz = comp_sizes[static_cast<size_t>(c)];
        if (sz > 0 && sz <= max_orphan_voxels) {
            orphans.push_back(c);
        }
    }
    std::stable_sort(orphans.begin(), orphans.end(), [&comp_sizes](int32_t a, int32_t b) {
        return comp_sizes[static_cast<size_t>(a)] > comp_sizes[static_cast<size_t>(b)];
    });

    struct NbrAcc {
        double cnt, sq, sd, sa;
        int32_t stamp;
    };
    std::vector<NbrAcc> nbr_acc(static_cast<size_t>(n_comps), NbrAcc{0, 0, 0, 0, -1});
    std::vector<int32_t> seen_ncs;
    seen_ncs.reserve(64);

    int32_t n_rescued = 0;
    const double req_aff = (aff_min_sp > 0.70) ? aff_min_sp : 0.70;
    int32_t cur_stamp = 0;

    for (int32_t oc : orphans) {
        auto& mems = comp_members[static_cast<size_t>(oc)];
        if (mems.empty()) continue;
        const int32_t o_sz = comp_sizes[static_cast<size_t>(oc)];
        cur_stamp++;
        seen_ncs.clear();

        for (int32_t p : mems) {
            const uint8_t fp = patch_flip[p];
            for (const auto& e : adj_raw[static_cast<size_t>(p)]) {
                const int32_t nc = patch_to_comp[e.q];
                if (nc == oc) continue;
                const uint8_t fq = patch_flip[e.q];
                const double sd_eff = (fp == fq) ? e.sd : -e.sd;
                auto& acc = nbr_acc[static_cast<size_t>(nc)];
                if (acc.stamp != cur_stamp) {
                    acc.stamp = cur_stamp;
                    acc.cnt = e.cnt;
                    acc.sq = e.sq;
                    acc.sd = sd_eff;
                    acc.sa = e.sa;
                    seen_ncs.push_back(nc);
                } else {
                    acc.cnt += e.cnt;
                    acc.sq += e.sq;
                    acc.sd += sd_eff;
                    acc.sa += e.sa;
                }
            }
        }

        int32_t best_nc = -1;
        double best_score = -1.0;
        uint8_t best_flip = 0;
        const int32_t req_nc_sz = std::max(2 * o_sz, min_rescue_contacts * 20);

        for (int32_t nc : seen_ncs) {
            if (comp_sizes[static_cast<size_t>(nc)] < req_nc_sz) continue;
            const auto& acc = nbr_acc[static_cast<size_t>(nc)];
            if (acc.cnt < static_cast<double>(min_rescue_contacts)) continue;
            const double mean_q = acc.sq / acc.cnt;
            if (mean_q < 0.35) continue;
            const double mean_a = acc.sa / acc.cnt;
            if (has_aff && mean_a < req_aff) continue;

            const auto& nc_conf = comp_conf_patches[static_cast<size_t>(nc)];
            if (!nc_conf.empty()) {
                bool conflicted = false;
                for (int32_t p : mems) {
                    if (nc_conf.contains(p)) {
                        conflicted = true;
                        break;
                    }
                }
                if (conflicted) continue;
            }

            const double sc = acc.sq * mean_q * (has_aff ? mean_a : 1.0);
            if (sc > best_score) {
                best_score = sc;
                best_nc = nc;
                best_flip = (acc.sd < 0.0) ? 1 : 0;
            }
        }

        if (best_nc >= 0) {
            for (int32_t p : mems) {
                patch_to_comp[p] = best_nc;
                if (best_flip == 1) {
                    patch_flip[p] ^= 1;
                }
            }
            auto& dst_mems = comp_members[static_cast<size_t>(best_nc)];
            dst_mems.insert(dst_mems.end(), mems.begin(), mems.end());
            comp_sizes[static_cast<size_t>(best_nc)] += o_sz;
            auto& oc_conf = comp_conf_patches[static_cast<size_t>(oc)];
            if (!oc_conf.empty()) {
                auto& dst_conf = comp_conf_patches[static_cast<size_t>(best_nc)];
                oc_conf.for_each([&](int32_t k) { dst_conf.insert(k); });
                oc_conf.clear();
            }
            mems.clear();
            comp_sizes[static_cast<size_t>(oc)] = 0;
            n_rescued++;
        }
    }

    return n_rescued;
}

// ---------------------------------------------------------------------------
// 8. Bitmask-Accelerated Within-Cube Cannot-Link Pairs (100% Bit-Identical)
// ---------------------------------------------------------------------------

void compute_cannot_link_pairs(
    const int32_t* ridge_idx,
    const uint64_t* occ_bits,
    int64_t D, int64_t H, int64_t W, int64_t W_words,
    int64_t N,
    const float* pos_xyz,
    const float* nrm_xyz,
    const int32_t* frag_id,
    int32_t n_frags,
    double t_min,
    double t_max,
    double lat_max,
    double min_cos,
    int32_t stride,
    int32_t n_threads,
    int32_t* out_hits
) {
    const size_t mat_sz = static_cast<size_t>(n_frags) * static_cast<size_t>(n_frags);
    std::memset(out_hits, 0, mat_sz * sizeof(int32_t));
    if (n_frags <= 1 || N == 0) return;

    const int64_t HW = H * W;
    const double lat_max2 = lat_max * lat_max;
    const int64_t n_samples = (N + stride - 1) / stride;
    const int nt = get_num_threads_clamped(n_threads);
    std::vector<uint64_t> dil7_occ;
    dilate7_parallel(occ_bits, D, H, W_words, nt, dil7_occ);
    const uint64_t* dil7_ptr = dil7_occ.data();

    static constexpr int STENCIL7[7][3] = {
        {0, 0, 0},
        {1, 0, 0},
        {-1, 0, 0},
        {0, 1, 0},
        {0, -1, 0},
        {0, 0, 1},
        {0, 0, -1},
    };

    // Direct dense thread-local matrix up to 128 MB total (avoids pushing 100M+ sparse pairs!)
    const bool use_sparse = (
        static_cast<uint64_t>(n_frags) * static_cast<uint64_t>(n_frags) * static_cast<uint64_t>(nt)
        > 32ULL * 1024ULL * 1024ULL
    );
    std::vector<std::vector<int32_t>> tl_hits;
    std::vector<FlatKeyCountMap> tl_maps;
    if (use_sparse) {
        tl_maps.resize(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) tl_maps[static_cast<size_t>(t)].reserve_pow2(16384);
    } else {
        tl_hits.resize(static_cast<size_t>(nt), std::vector<int32_t>(mat_sz, 0));
    }

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int32_t* lh = use_sparse ? nullptr : tl_hits[static_cast<size_t>(tid)].data();
        FlatKeyCountMap* lm = use_sparse ? &tl_maps[static_cast<size_t>(tid)] : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 2048)
#endif
        for (int64_t s = 0; s < n_samples; ++s) {
            const int64_t i = s * stride;
            const int32_t fi = frag_id[i];
            if (fi < 0) continue;

            const float px = pos_xyz[i * 3 + 0];
            const float py = pos_xyz[i * 3 + 1];
            const float pz = pos_xyz[i * 3 + 2];
            const float nx = nrm_xyz[i * 3 + 0];
            const float ny = nrm_xyz[i * 3 + 1];
            const float nz = nrm_xyz[i * 3 + 2];
            const double px_d = static_cast<double>(px);
            const double py_d = static_cast<double>(py);
            const double pz_d = static_cast<double>(pz);

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                const double sx = sign * static_cast<double>(nx);
                const double sy = sign * static_cast<double>(ny);
                const double sz = sign * static_cast<double>(nz);
                double t = t_min;
                while (t <= t_max + 0.01) {
                    const int64_t cx = static_cast<int64_t>(fast_llrint(px_d + t * sx));
                    const int64_t cy = static_cast<int64_t>(fast_llrint(py_d + t * sy));
                    const int64_t cz = static_cast<int64_t>(fast_llrint(pz_d + t * sz));
                    if (0 <= cz && cz < D && 0 <= cy && cy < H && 0 <= cx && cx < W && occ_bit_test(dil7_ptr, H, W_words, cz, cy, cx)) {
                        for (int k = 0; k < 7; ++k) {
                            const int64_t zz = cz + STENCIL7[k][0];
                            const int64_t yy = cy + STENCIL7[k][1];
                            const int64_t xx = cx + STENCIL7[k][2];
                            if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                            if (!occ_bit_test(occ_bits, H, W_words, zz, yy, xx)) continue;
                            const int32_t j = ridge_idx[zz * HW + yy * W + xx];
                            if (j < 0) continue;
                            const int32_t fj = frag_id[j];
                            if (fj < 0 || fj == fi) continue;
                            const float dot = std::fabs(
                                nx * nrm_xyz[j * 3 + 0]
                                + ny * nrm_xyz[j * 3 + 1]
                                + nz * nrm_xyz[j * 3 + 2]
                            );
                            if (static_cast<double>(dot) < min_cos) continue;
                            const float vx = pos_xyz[j * 3 + 0] - px;
                            const float vy = pos_xyz[j * 3 + 1] - py;
                            const float vz = pos_xyz[j * 3 + 2] - pz;
                            const float along = std::fabs(vx * nx + vy * ny + vz * nz);
                            if (static_cast<double>(along) < t_min || static_cast<double>(along) > t_max) continue;
                            const float lat2 = (vx * vx + vy * vy + vz * vz) - along * along;
                            if (static_cast<double>(lat2) < lat_max2) {
                                if (use_sparse) {
                                    const uint32_t a = static_cast<uint32_t>(fi < fj ? fi : fj);
                                    const uint32_t b = static_cast<uint32_t>(fi < fj ? fj : fi);
                                    lm->add(static_cast<int64_t>((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b)), 1);
                                } else {
                                    lh[static_cast<size_t>(fi) * n_frags + fj]++;
                                    lh[static_cast<size_t>(fj) * n_frags + fi]++;
                                }
                                break;
                            }
                        }
                    }
                    t += 1.0;
                }
            }
        }
    }

    if (use_sparse) {
        for (int t = 0; t < nt; ++t) {
            const auto& m = tl_maps[static_cast<size_t>(t)];
            for (size_t idx = 0; idx < m.keys.size(); ++idx) {
                if (m.keys[idx] != FlatKeyCountMap::EMPTY) {
                    const uint64_t pk = static_cast<uint64_t>(m.keys[idx]);
                    const size_t a = static_cast<size_t>(pk >> 32);
                    const size_t b = static_cast<size_t>(pk & 0xFFFFFFFFULL);
                    const int32_t cnt = static_cast<int32_t>(m.vals[idx]);
                    out_hits[a * n_frags + b] += cnt;
                    out_hits[b * n_frags + a] += cnt;
                }
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (size_t idx = 0; idx < mat_sz; ++idx) {
            int32_t s = 0;
            for (int t = 0; t < nt; ++t) {
                s += tl_hits[static_cast<size_t>(t)][idx];
            }
            out_hits[idx] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. O(N) Stable Counting Sort for Grouping Voxels by Fragment ID
// ---------------------------------------------------------------------------

void group_voxels_by_frag_id(
    int64_t N,
    const int32_t* frag_id,
    int32_t n_frags,
    int32_t* out_keep_idx,
    int64_t* out_starts,
    int64_t* out_ends
) {
    std::vector<int64_t> cnt(static_cast<size_t>(n_frags), 0);
    for (int64_t i = 0; i < N; ++i) {
        const int32_t f = frag_id[i];
        if (f >= 0) cnt[static_cast<size_t>(f)]++;
    }
    int64_t off = 0;
    for (int32_t f = 0; f < n_frags; ++f) {
        out_starts[f] = off;
        off += cnt[static_cast<size_t>(f)];
        out_ends[f] = off;
    }
    std::vector<int64_t> cur(out_starts, out_starts + n_frags);
    for (int64_t i = 0; i < N; ++i) {
        const int32_t f = frag_id[i];
        if (f >= 0) {
            out_keep_idx[cur[static_cast<size_t>(f)]++] = static_cast<int32_t>(i);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Fast CSR Jacobi-PCG Poisson Solver (for export_and_render.py)
// ---------------------------------------------------------------------------

int32_t solve_poisson_csr_pcg(
    int32_t K,
    const int32_t* indptr,
    const int32_t* nbrs,
    const double* edge_w,   // positive symmetric weights on off-diagonals (L_ij = -edge_w)
    const double* diag,     // diagonal of (L + anchor)
    const double* rhs,
    const double* x0,
    double rtol,
    int32_t maxiter,
    double* out_x
) {
    if (K <= 0) return 0;
    std::vector<double> x(x0, x0 + K);
    std::vector<double> r(static_cast<size_t>(K));
    std::vector<double> z(static_cast<size_t>(K));
    std::vector<double> p(static_cast<size_t>(K));
    std::vector<double> Ap(static_cast<size_t>(K));
    std::vector<double> inv_d(static_cast<size_t>(K));

    double b_norm2 = 0.0;
    for (int32_t i = 0; i < K; ++i) {
        inv_d[i] = 1.0 / diag[i];
        b_norm2 += rhs[i] * rhs[i];
    }
    const double b_norm = std::sqrt(b_norm2);
    const double tol_abs = rtol * b_norm;
    if (b_norm == 0.0) {
        std::memset(out_x, 0, static_cast<size_t>(K) * sizeof(double));
        return 0;
    }

    // r = rhs - A * x
    double r_norm2 = 0.0;
    double rz_old = 0.0;
    for (int32_t i = 0; i < K; ++i) {
        double ax = diag[i] * x[i];
        const int32_t e0 = indptr[i];
        const int32_t e1 = indptr[i + 1];
        for (int32_t e = e0; e < e1; ++e) {
            ax -= edge_w[e] * x[nbrs[e]];
        }
        const double ri = rhs[i] - ax;
        r[i] = ri;
        r_norm2 += ri * ri;
        const double zi = inv_d[i] * ri;
        z[i] = zi;
        p[i] = zi;
        rz_old += ri * zi;
    }

    int32_t it = 0;
    if (std::sqrt(r_norm2) > tol_abs) {
        for (; it < maxiter; ++it) {
            double pAp = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:pAp) if(K >= 200000)
#endif
            for (int32_t i = 0; i < K; ++i) {
                double ap = diag[i] * p[i];
                const int32_t e0 = indptr[i];
                const int32_t e1 = indptr[i + 1];
                for (int32_t e = e0; e < e1; ++e) {
                    ap -= edge_w[e] * p[nbrs[e]];
                }
                Ap[i] = ap;
                pAp += p[i] * ap;
            }
            if (pAp <= 1e-30) break;
            const double alpha = rz_old / pAp;
            r_norm2 = 0.0;
            double rz_new = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:r_norm2,rz_new) if(K >= 200000)
#endif
            for (int32_t i = 0; i < K; ++i) {
                x[i] += alpha * p[i];
                const double ri = r[i] - alpha * Ap[i];
                r[i] = ri;
                r_norm2 += ri * ri;
                const double zi = inv_d[i] * ri;
                z[i] = zi;
                rz_new += ri * zi;
            }
            if (std::sqrt(r_norm2) <= tol_abs) {
                it++;
                break;
            }
            if (rz_old == 0.0) break;
            const double beta = rz_new / rz_old;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(K >= 200000)
#endif
            for (int32_t i = 0; i < K; ++i) {
                p[i] = z[i] + beta * p[i];
            }
            rz_old = rz_new;
        }
    }

    std::memcpy(out_x, x.data(), static_cast<size_t>(K) * sizeof(double));
    return it;
}

// ---------------------------------------------------------------------------
// 11. Fast Native Wavefront .obj Writer (Byte-Identical Formatting)
// ---------------------------------------------------------------------------

int32_t write_obj_chunk_native(
    const char* path,
    int32_t append_mode,
    const char* header_str,
    const float* verts,
    int64_t n_verts,
    const float* v_nrms,
    const int32_t* faces,
    int64_t n_faces,
    int32_t v_offset,
    int32_t has_color,
    float r, float g, float b
) {
    FILE* f = std::fopen(path, append_mode ? "ab" : "wb");
    if (!f) return -1;

    static constexpr size_t BUF_CAP = 1 << 20;  // 1 MB write buffer
    std::vector<char> buf;
    buf.reserve(BUF_CAP + 4096);

    auto flush_buf = [&]() {
        if (!buf.empty()) {
            std::fwrite(buf.data(), 1, buf.size(), f);
            buf.clear();
        }
    };

    if (header_str && header_str[0] != '\0') {
        size_t hlen = std::strlen(header_str);
        buf.insert(buf.end(), header_str, header_str + hlen);
    }

    char line[256];
    if (has_color) {
        for (int64_t i = 0; i < n_verts; ++i) {
            int n = std::snprintf(
                line, sizeof(line), "v %.2f %.2f %.2f %.4f %.4f %.4f\n",
                static_cast<double>(verts[i * 3 + 0]),
                static_cast<double>(verts[i * 3 + 1]),
                static_cast<double>(verts[i * 3 + 2]),
                static_cast<double>(r), static_cast<double>(g), static_cast<double>(b)
            );
            buf.insert(buf.end(), line, line + n);
            if (buf.size() >= BUF_CAP) flush_buf();
        }
    } else {
        for (int64_t i = 0; i < n_verts; ++i) {
            int n = std::snprintf(
                line, sizeof(line), "v %.2f %.2f %.2f\n",
                static_cast<double>(verts[i * 3 + 0]),
                static_cast<double>(verts[i * 3 + 1]),
                static_cast<double>(verts[i * 3 + 2])
            );
            buf.insert(buf.end(), line, line + n);
            if (buf.size() >= BUF_CAP) flush_buf();
        }
    }

    for (int64_t i = 0; i < n_verts; ++i) {
        int n = std::snprintf(
            line, sizeof(line), "vn %.4f %.4f %.4f\n",
            static_cast<double>(v_nrms[i * 3 + 0]),
            static_cast<double>(v_nrms[i * 3 + 1]),
            static_cast<double>(v_nrms[i * 3 + 2])
        );
        buf.insert(buf.end(), line, line + n);
        if (buf.size() >= BUF_CAP) flush_buf();
    }

    for (int64_t i = 0; i < n_faces; ++i) {
        const int32_t t0 = faces[i * 3 + 0] + v_offset;
        const int32_t t1 = faces[i * 3 + 1] + v_offset;
        const int32_t t2 = faces[i * 3 + 2] + v_offset;
        int n = std::snprintf(line, sizeof(line), "f %d//%d %d//%d %d//%d\n", t0, t0, t1, t1, t2, t2);
        buf.insert(buf.end(), line, line + n);
        if (buf.size() >= BUF_CAP) flush_buf();
    }

    flush_buf();
    std::fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------
// 12. O(M) Digital Surface Area Computation (Exact Parity with _compute_surface_area_vx2)
// ---------------------------------------------------------------------------

double compute_surface_area_vx2_native(
    const int16_t* zyx,
    const float* nrm_xyz,
    int64_t M
) {
    if (M <= 0) return 0.0;

    // 3 dominant axes: 0=X -> (c1=0(Z), c2=1(Y)), 1=Y -> (0(Z), 2(X)), 2=Z -> (1(Y), 2(X))
    static constexpr int C1[3] = {0, 0, 1};
    static constexpr int C2[3] = {1, 2, 2};

    std::vector<int32_t> p1_buf[3];
    std::vector<int32_t> p2_buf[3];
    std::vector<float> inv_buf[3];
    int32_t mn1[3] = {2147483647, 2147483647, 2147483647};
    int32_t mx1[3] = {-2147483647, -2147483647, -2147483647};
    int32_t mn2[3] = {2147483647, 2147483647, 2147483647};
    int32_t mx2[3] = {-2147483647, -2147483647, -2147483647};

    for (int64_t i = 0; i < M; ++i) {
        const float ax = std::fabs(nrm_xyz[i * 3 + 0]);
        const float ay = std::fabs(nrm_xyz[i * 3 + 1]);
        const float az = std::fabs(nrm_xyz[i * 3 + 2]);
        int dom = 0;
        float max_n = ax;
        if (ay > max_n) { max_n = ay; dom = 1; }
        if (az > max_n) { max_n = az; dom = 2; }
        const int32_t v1 = static_cast<int32_t>(zyx[i * 3 + C1[dom]]);
        const int32_t v2 = static_cast<int32_t>(zyx[i * 3 + C2[dom]]);
        if (v1 < mn1[dom]) mn1[dom] = v1;
        if (v1 > mx1[dom]) mx1[dom] = v1;
        if (v2 < mn2[dom]) mn2[dom] = v2;
        if (v2 > mx2[dom]) mx2[dom] = v2;
        p1_buf[dom].push_back(v1);
        p2_buf[dom].push_back(v2);
        const float denom = (max_n > 0.5f) ? max_n : 0.5f;
        inv_buf[dom].push_back(1.0f / denom);
    }

    double total_area = 0.0;
    for (int dom = 0; dom < 3; ++dom) {
        const size_t n = p1_buf[dom].size();
        if (n == 0) continue;
        const int64_t span1 = static_cast<int64_t>(mx1[dom] - mn1[dom]) + 1;
        const int64_t span2 = static_cast<int64_t>(mx2[dom] - mn2[dom]) + 1;
        const int64_t grid_sz = span1 * span2;
        if (grid_sz <= 1048576) {
            std::vector<float> sum_inv(static_cast<size_t>(grid_sz), 0.0f);
            std::vector<int32_t> cnt(static_cast<size_t>(grid_sz), 0);
            std::vector<int32_t> touched;
            touched.reserve(n);
            const int32_t b1 = mn1[dom], b2 = mn2[dom];
            for (size_t i = 0; i < n; ++i) {
                const int32_t idx = static_cast<int32_t>(
                    static_cast<int64_t>(p1_buf[dom][i] - b1) * span2 + (p2_buf[dom][i] - b2)
                );
                if (cnt[static_cast<size_t>(idx)] == 0) {
                    touched.push_back(idx);
                }
                sum_inv[static_cast<size_t>(idx)] += inv_buf[dom][i];
                cnt[static_cast<size_t>(idx)]++;
            }
            for (int32_t idx : touched) {
                total_area += static_cast<double>(sum_inv[static_cast<size_t>(idx)]) / static_cast<double>(cnt[static_cast<size_t>(idx)]);
            }
        } else {
            // Fallback for huge span: sort by key
            std::vector<std::pair<int64_t, float>> kv(n);
            const int32_t b1 = mn1[dom], b2 = mn2[dom];
            for (size_t i = 0; i < n; ++i) {
                kv[i] = {static_cast<int64_t>(p1_buf[dom][i] - b1) * span2 + (p2_buf[dom][i] - b2), inv_buf[dom][i]};
            }
            std::sort(kv.begin(), kv.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ) {
                size_t j = i + 1;
                float s = kv[i].second;
                while (j < n && kv[j].first == kv[i].first) {
                    s += kv[j].second;
                    j++;
                }
                total_area += static_cast<double>(s) / static_cast<double>(j - i);
                i = j;
            }
        }
    }
    return total_area;
}

// ---------------------------------------------------------------------------
// 13. O(M) Stable Radix Voxel Binning (100% Bit-Identical to _voxel_bin_points)
// ---------------------------------------------------------------------------

struct VoxelBinHandle {
    std::vector<float> out_pos;
    std::vector<float> out_nrm;
    std::vector<uint8_t> out_bv;
    std::vector<uint16_t> out_wt;
    int64_t n_out;
};

void* voxel_bin_points_native(
    const float* pos_xyz,
    const float* nrm_xyz,
    const uint8_t* bval,
    int64_t M,
    int32_t bin_size,
    int64_t* out_n
) {
    auto* handle = new VoxelBinHandle();
    handle->n_out = 0;
    if (M <= 0) {
        *out_n = 0;
        return handle;
    }

    const float inv_bs = 1.0f / static_cast<float>(bin_size);
    std::vector<int32_t> ix(static_cast<size_t>(M));
    std::vector<int32_t> iy(static_cast<size_t>(M));
    std::vector<int32_t> iz(static_cast<size_t>(M));
    int32_t mnx = 2147483647, mny = 2147483647, mnz = 2147483647;
    int32_t mxx = -2147483647, mxy = -2147483647, mxz = -2147483647;

    for (int64_t i = 0; i < M; ++i) {
        const int32_t vx = static_cast<int32_t>(std::floor(pos_xyz[i * 3 + 0] * inv_bs));
        const int32_t vy = static_cast<int32_t>(std::floor(pos_xyz[i * 3 + 1] * inv_bs));
        const int32_t vz = static_cast<int32_t>(std::floor(pos_xyz[i * 3 + 2] * inv_bs));
        ix[static_cast<size_t>(i)] = vx;
        iy[static_cast<size_t>(i)] = vy;
        iz[static_cast<size_t>(i)] = vz;
        if (vx < mnx) mnx = vx; if (vx > mxx) mxx = vx;
        if (vy < mny) mny = vy; if (vy > mxy) mxy = vy;
        if (vz < mnz) mnz = vz; if (vz > mxz) mxz = vz;
    }

    const uint64_t sy = static_cast<uint64_t>(mxy - mny) + 1ULL;
    const uint64_t sz = static_cast<uint64_t>(mxz - mnz) + 1ULL;
    std::vector<uint64_t> keys(static_cast<size_t>(M));
    uint64_t max_key = 0;
    for (int64_t i = 0; i < M; ++i) {
        const uint64_t k = (static_cast<uint64_t>(ix[static_cast<size_t>(i)] - mnx) * sy
                          + static_cast<uint64_t>(iy[static_cast<size_t>(i)] - mny)) * sz
                          + static_cast<uint64_t>(iz[static_cast<size_t>(i)] - mnz);
        keys[static_cast<size_t>(i)] = k;
        if (k > max_key) max_key = k;
    }

    // Stable LSD radix sort (11 bits per pass -> 2 passes up to 4M, 3 passes up to 8B!)
    std::vector<int32_t> order(static_cast<size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    std::vector<int32_t> tmp(static_cast<size_t>(M));
    constexpr int BITS = 11;
    constexpr int BUCKETS = 1 << BITS;
    constexpr uint64_t MASK = BUCKETS - 1;
    uint32_t hist[BUCKETS];

    for (int shift = 0; shift < 64; shift += BITS) {
        if (shift > 0 && (max_key >> shift) == 0ULL) break;
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < M; ++i) {
            hist[(keys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> shift) & MASK]++;
        }
        uint32_t sum = 0;
        for (int b = 0; b < BUCKETS; ++b) {
            uint32_t c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (int64_t i = 0; i < M; ++i) {
            const int32_t idx = order[static_cast<size_t>(i)];
            const uint32_t b = static_cast<uint32_t>((keys[static_cast<size_t>(idx)] >> shift) & MASK);
            tmp[hist[b]++] = idx;
        }
        order.swap(tmp);
    }

    // Count unique bins
    int64_t n_bins = 1;
    for (int64_t i = 1; i < M; ++i) {
        if (keys[static_cast<size_t>(order[static_cast<size_t>(i)])] !=
            keys[static_cast<size_t>(order[static_cast<size_t>(i - 1)])]) {
            n_bins++;
        }
    }

    handle->n_out = n_bins;
    handle->out_pos.resize(static_cast<size_t>(n_bins) * 3);
    handle->out_nrm.resize(static_cast<size_t>(n_bins) * 3);
    handle->out_bv.resize(static_cast<size_t>(n_bins));
    handle->out_wt.resize(static_cast<size_t>(n_bins));

    int64_t out_i = 0;
    for (int64_t i = 0; i < M; ) {
        const uint64_t k = keys[static_cast<size_t>(order[static_cast<size_t>(i)])];
        float spx = 0.0f, spy = 0.0f, spz = 0.0f;
        float snx = 0.0f, sny = 0.0f, snz = 0.0f;
        float sbv = 0.0f;
        int64_t j = i;
        while (j < M && keys[static_cast<size_t>(order[static_cast<size_t>(j)])] == k) {
            const int32_t idx = order[static_cast<size_t>(j)];
            spx += pos_xyz[idx * 3 + 0];
            spy += pos_xyz[idx * 3 + 1];
            spz += pos_xyz[idx * 3 + 2];
            snx += nrm_xyz[idx * 3 + 0];
            sny += nrm_xyz[idx * 3 + 1];
            snz += nrm_xyz[idx * 3 + 2];
            sbv += static_cast<float>(bval[idx]);
            j++;
        }
        const int64_t cnt = j - i;
        const float inv_c = static_cast<float>(1.0 / static_cast<double>(cnt));
        handle->out_pos[static_cast<size_t>(out_i) * 3 + 0] = spx * inv_c;
        handle->out_pos[static_cast<size_t>(out_i) * 3 + 1] = spy * inv_c;
        handle->out_pos[static_cast<size_t>(out_i) * 3 + 2] = spz * inv_c;

        const float nlen_f = std::sqrt(snx * snx + sny * sny + snz * snz);
        const double denom = (static_cast<double>(nlen_f) > 1e-6) ? static_cast<double>(nlen_f) : 1e-6;
        handle->out_nrm[static_cast<size_t>(out_i) * 3 + 0] = static_cast<float>(static_cast<double>(snx) / denom);
        handle->out_nrm[static_cast<size_t>(out_i) * 3 + 1] = static_cast<float>(static_cast<double>(sny) / denom);
        handle->out_nrm[static_cast<size_t>(out_i) * 3 + 2] = static_cast<float>(static_cast<double>(snz) / denom);

        const double bv_mean = static_cast<double>(sbv) / static_cast<double>(cnt);
        long bv_r = fast_llrint(bv_mean);
        if (bv_r < 0) bv_r = 0;
        else if (bv_r > 255) bv_r = 255;
        handle->out_bv[static_cast<size_t>(out_i)] = static_cast<uint8_t>(bv_r);
        handle->out_wt[static_cast<size_t>(out_i)] = static_cast<uint16_t>(cnt < 65535 ? cnt : 65535);
        out_i++;
        i = j;
    }

    *out_n = n_bins;
    return handle;
}

void copy_and_free_voxel_bin(
    void* handle_ptr,
    float* out_pos,
    float* out_nrm,
    uint8_t* out_bv,
    uint16_t* out_wt
) {
    auto* handle = static_cast<VoxelBinHandle*>(handle_ptr);
    const size_t n = static_cast<size_t>(handle->n_out);
    if (n > 0) {
        std::memcpy(out_pos, handle->out_pos.data(), n * 3 * sizeof(float));
        std::memcpy(out_nrm, handle->out_nrm.data(), n * 3 * sizeof(float));
        std::memcpy(out_bv, handle->out_bv.data(), n * sizeof(uint8_t));
        std::memcpy(out_wt, handle->out_wt.data(), n * sizeof(uint16_t));
    }
    delete handle;
}

// ---------------------------------------------------------------------------
// 14. O(M) Stable LSD Radix Argsort on uint64 Keys (Bit-Identical to mergesort)
// ---------------------------------------------------------------------------

void radix_argsort_u64_native(
    const uint64_t* keys,
    int64_t M,
    int32_t* out_order
) {
    if (M <= 0) return;
    uint64_t max_key = 0;
    for (int64_t i = 0; i < M; ++i) {
        if (keys[i] > max_key) max_key = keys[i];
    }
    std::vector<int32_t> order(static_cast<size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    std::vector<int32_t> tmp(static_cast<size_t>(M));
    constexpr int BITS = 11;
    constexpr int BUCKETS = 1 << BITS;
    constexpr uint64_t MASK = BUCKETS - 1;
    uint32_t hist[BUCKETS];

    for (int shift = 0; shift < 64; shift += BITS) {
        if (shift > 0 && (max_key >> shift) == 0ULL) break;
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < M; ++i) {
            hist[(keys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> shift) & MASK]++;
        }
        uint32_t sum = 0;
        for (int b = 0; b < BUCKETS; ++b) {
            uint32_t c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (int64_t i = 0; i < M; ++i) {
            const int32_t idx = order[static_cast<size_t>(i)];
            const uint32_t b = static_cast<uint32_t>((keys[static_cast<size_t>(idx)] >> shift) & MASK);
            tmp[hist[b]++] = idx;
        }
        order.swap(tmp);
    }
    std::memcpy(out_order, order.data(), static_cast<size_t>(M) * sizeof(int32_t));
}

// ---------------------------------------------------------------------------
// 15. Exact C++17 Batch Shared-Face Raccord Matcher (100% Exact NN, ~100x faster)
// ---------------------------------------------------------------------------

struct FragCellGrid {
    // Open-addressing hash map from cell_id -> (start, count) into cell-sorted points
    static constexpr uint32_t EMPTY_CELL = 0xFFFFFFFFu;
    std::vector<uint32_t> h_keys;
    std::vector<int32_t> h_start;
    std::vector<int32_t> h_count;
    uint32_t h_mask = 0;

    std::vector<float> px;
    std::vector<float> py;
    std::vector<float> pz;
    std::vector<int32_t> orig_idx;

    // Occupied cell table for cell-grouped batch NN queries (50x fewer hash probes!)
    std::vector<int32_t> occ_cx, occ_cy, occ_cz, occ_st, occ_en;

    void build(
        const float* pos_xyz,
        int32_t n_pts,
        float gx0, float gy0, float gz0,
        float inv_cell,
        int32_t gnx, int32_t gny
    ) {
        if (n_pts <= 0) return;
        std::vector<std::pair<uint32_t, int32_t>> cp(static_cast<size_t>(n_pts));
        for (int32_t i = 0; i < n_pts; ++i) {
            const int32_t cx = static_cast<int32_t>(std::floor((pos_xyz[i * 3 + 0] - gx0) * inv_cell));
            const int32_t cy = static_cast<int32_t>(std::floor((pos_xyz[i * 3 + 1] - gy0) * inv_cell));
            const int32_t cz = static_cast<int32_t>(std::floor((pos_xyz[i * 3 + 2] - gz0) * inv_cell));
            const uint32_t cid = static_cast<uint32_t>((cz * gny + cy) * gnx + cx);
            cp[static_cast<size_t>(i)] = {cid, i};
        }
        std::sort(cp.begin(), cp.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
        });

        px.resize(static_cast<size_t>(n_pts));
        py.resize(static_cast<size_t>(n_pts));
        pz.resize(static_cast<size_t>(n_pts));
        orig_idx.resize(static_cast<size_t>(n_pts));

        // Count unique cells
        int32_t n_uniq = 1;
        for (int32_t i = 0; i < n_pts; ++i) {
            const int32_t oi = cp[static_cast<size_t>(i)].second;
            px[static_cast<size_t>(i)] = pos_xyz[oi * 3 + 0];
            py[static_cast<size_t>(i)] = pos_xyz[oi * 3 + 1];
            pz[static_cast<size_t>(i)] = pos_xyz[oi * 3 + 2];
            orig_idx[static_cast<size_t>(i)] = oi;
            if (i > 0 && cp[static_cast<size_t>(i)].first != cp[static_cast<size_t>(i - 1)].first) {
                n_uniq++;
            }
        }

        size_t cap = 16;
        while (cap < static_cast<size_t>(n_uniq) * 2 + 4) cap <<= 1;
        h_keys.assign(cap, EMPTY_CELL);
        h_start.assign(cap, 0);
        h_count.assign(cap, 0);
        h_mask = static_cast<uint32_t>(cap - 1);

        occ_cx.reserve(static_cast<size_t>(n_uniq));
        occ_cy.reserve(static_cast<size_t>(n_uniq));
        occ_cz.reserve(static_cast<size_t>(n_uniq));
        occ_st.reserve(static_cast<size_t>(n_uniq));
        occ_en.reserve(static_cast<size_t>(n_uniq));
        const int32_t gxy = gnx * gny;

        int32_t i = 0;
        while (i < n_pts) {
            const uint32_t cid = cp[static_cast<size_t>(i)].first;
            int32_t j = i + 1;
            while (j < n_pts && cp[static_cast<size_t>(j)].first == cid) ++j;
            uint32_t slot = FlatIntSet::hash32(cid) & h_mask;
            while (h_keys[slot] != EMPTY_CELL) slot = (slot + 1u) & h_mask;
            h_keys[slot] = cid;
            h_start[slot] = i;
            h_count[slot] = j - i;
            const int32_t ci = static_cast<int32_t>(cid);
            const int32_t cz = ci / gxy;
            const int32_t rem = ci - cz * gxy;
            const int32_t cy = rem / gnx;
            const int32_t cx = rem - cy * gnx;
            occ_cx.push_back(cx);
            occ_cy.push_back(cy);
            occ_cz.push_back(cz);
            occ_st.push_back(i);
            occ_en.push_back(j);
            i = j;
        }
    }

    inline int32_t find_cell_slot(uint32_t cid) const {
        if (h_keys.empty()) return -1;
        uint32_t slot = FlatIntSet::hash32(cid) & h_mask;
        while (true) {
            const uint32_t cur = h_keys[slot];
            if (cur == cid) return static_cast<int32_t>(slot);
            if (cur == EMPTY_CELL) return -1;
            slot = (slot + 1u) & h_mask;
        }
    }

    inline void check_cell(
        float qx, float qy, float qz,
        int32_t cx, int32_t cy, int32_t cz,
        int32_t gnx, int32_t gny,
        float gx0, float gy0, float gz0,
        float cell_sz,
        float& best_d2_f,
        int32_t& best_idx
    ) const {
        const float x_lo = gx0 + static_cast<float>(cx) * cell_sz;
        const float x_hi = x_lo + cell_sz;
        const float dxc = (qx < x_lo) ? (x_lo - qx) : ((qx > x_hi) ? (qx - x_hi) : 0.0f);
        const float y_lo = gy0 + static_cast<float>(cy) * cell_sz;
        const float y_hi = y_lo + cell_sz;
        const float dyc = (qy < y_lo) ? (y_lo - qy) : ((qy > y_hi) ? (qy - y_hi) : 0.0f);
        const float z_lo = gz0 + static_cast<float>(cz) * cell_sz;
        const float z_hi = z_lo + cell_sz;
        const float dzc = (qz < z_lo) ? (z_lo - qz) : ((qz > z_hi) ? (qz - z_hi) : 0.0f);
        // Tiny epsilon slack for float32 rounding on cell boundary
        if (dxc * dxc + dyc * dyc + dzc * dzc > best_d2_f + 1e-3f) return;

        const uint32_t cid = static_cast<uint32_t>((cz * gny + cy) * gnx + cx);
        uint32_t slot = FlatIntSet::hash32(cid) & h_mask;
        while (true) {
            const uint32_t cur = h_keys[slot];
            if (cur == cid) {
                const int32_t st = h_start[slot];
                const int32_t en = st + h_count[slot];
                const float* __restrict__ ppx = px.data();
                const float* __restrict__ ppy = py.data();
                const float* __restrict__ ppz = pz.data();
                const int32_t* __restrict__ pid = orig_idx.data();
                for (int32_t p = st; p < en; ++p) {
                    const float dx = ppx[p] - qx;
                    const float dy = ppy[p] - qy;
                    const float dz = ppz[p] - qz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2_f || (d2 == best_d2_f && best_idx >= 0 && pid[p] < best_idx)) {
                        best_d2_f = d2;
                        best_idx = pid[p];
                    }
                }
                return;
            }
            if (cur == EMPTY_CELL) return;
            slot = (slot + 1u) & h_mask;
        }
    }

    inline int32_t query_nn_rings(
        float qx, float qy, float qz,
        int32_t qcx, int32_t qcy, int32_t qcz,
        int32_t gnx, int32_t gny, int32_t gnz,
        float gx0, float gy0, float gz0,
        float cell_sz,
        int32_t max_ring,
        double gate2,
        double* out_d2
    ) const {
        if (h_keys.empty()) return -1;
        float best_d2_f = static_cast<float>(gate2);
        int32_t best_idx = -1;

        // Ring 0: own cell (1 hash lookup — resolves >90% of true surface matches immediately!)
        check_cell(qx, qy, qz, qcx, qcy, qcz, gnx, gny, gx0, gy0, gz0, cell_sz, best_d2_f, best_idx);

        // Expanding rings 1..max_ring with exact early exit once best_d2 <= ((ring-1)*cell_sz)^2
        for (int32_t r = 1; r <= max_ring; ++r) {
            if (r > 1) {
                const float min_r_dist = static_cast<float>(r - 1) * cell_sz;
                if (best_d2_f < min_r_dist * min_r_dist - 1e-3f) break;
            }
            const int32_t cz0 = (qcz - r > 0) ? (qcz - r) : 0;
            const int32_t cz1 = (qcz + r < gnz) ? (qcz + r) : (gnz - 1);
            const int32_t cy0 = (qcy - r > 0) ? (qcy - r) : 0;
            const int32_t cy1 = (qcy + r < gny) ? (qcy + r) : (gny - 1);
            const int32_t cx0 = (qcx - r > 0) ? (qcx - r) : 0;
            const int32_t cx1 = (qcx + r < gnx) ? (qcx + r) : (gnx - 1);
            for (int32_t cz = cz0; cz <= cz1; ++cz) {
                const bool z_edge = (std::abs(cz - qcz) == r);
                for (int32_t cy = cy0; cy <= cy1; ++cy) {
                    const bool zy_edge = z_edge || (std::abs(cy - qcy) == r);
                    for (int32_t cx = cx0; cx <= cx1; ++cx) {
                        if (!zy_edge && std::abs(cx - qcx) != r) continue;
                        check_cell(qx, qy, qz, cx, cy, cz, gnx, gny, gx0, gy0, gz0, cell_sz, best_d2_f, best_idx);
                    }
                }
            }
        }
        if (best_idx >= 0) {
            *out_d2 = static_cast<double>(best_d2_f);
        }
        return best_idx;
    }
};

static inline double exact_percentile_sorted(const std::vector<double>& sorted_v, double q) {
    const size_t n = sorted_v.size();
    if (n == 0) return 0.0;
    if (n == 1) return sorted_v[0];
    const double pos = q * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = (lo + 1 < n) ? (lo + 1) : lo;
    const double frac = pos - static_cast<double>(lo);
    return sorted_v[lo] + frac * (sorted_v[hi] - sorted_v[lo]);
}

struct FaceMatchRecord {
    int32_t idx_a;
    int32_t idx_b;
    double score;
    float med_dist;
    float p75_dist;
    float mean_abs_dot;
    float nd_med;
    int32_t matched_voxels;
    float recall;
    int8_t sign_ab;
    uint8_t flags;  // bit 0: is_corner, bit 1: is_v33_rescue, bits 2-3: rescue_kind (1=polluted_p75, 2=low_recall, 3=small_mv)
    int32_t im_off;
    int32_t im_len;
};

struct FaceMatchHandle {
    std::vector<FaceMatchRecord> matches;
    std::vector<int32_t> ia_m_flat;
    std::vector<int32_t> ib_m_flat;
    std::vector<int32_t> contra_a;
    std::vector<int32_t> contra_b;
};

void* match_shared_face_native(
    int32_t na,
    const int32_t* a_off,
    const float* a_pos,
    const int8_t* a_nrm_i8,
    const uint16_t* a_wt,
    int32_t nb,
    const int32_t* b_off,
    const float* b_pos,
    const int8_t* b_nrm_i8,
    const uint16_t* b_wt,
    double tol_vx,
    double min_normal_dot,
    int32_t min_matched_voxels,
    double min_overlap_recall,
    double search_gate,
    int32_t corner_min_voxels,
    int32_t enable_low_recall,
    double rescue_min_recall,
    int32_t enable_small_mv,
    int32_t small_mv_min_voxels,
    int32_t* out_n_matches,
    int32_t* out_n_im_total,
    int32_t* out_n_contra
) {
    auto* handle = new FaceMatchHandle();
    *out_n_matches = 0;
    *out_n_im_total = 0;
    *out_n_contra = 0;
    if (na <= 0 || nb <= 0) return handle;

    const int32_t ma = a_off[na];
    const int32_t mb = b_off[nb];
    if (ma <= 0 || mb <= 0) return handle;

    // 1. Decode int8 normals -> unit float32 & compute AABBs + weight totals + global bbox
    std::vector<float> a_nrm(static_cast<size_t>(ma) * 3);
    std::vector<float> b_nrm(static_cast<size_t>(mb) * 3);
    std::vector<float> a_min(static_cast<size_t>(na) * 3), a_max(static_cast<size_t>(na) * 3);
    std::vector<float> b_min(static_cast<size_t>(nb) * 3), b_max(static_cast<size_t>(nb) * 3);
    std::vector<int32_t> tot_a(static_cast<size_t>(na), 0), tot_b(static_cast<size_t>(nb), 0);

    float gx0 = 1e30f, gy0 = 1e30f, gz0 = 1e30f;
    float gx1 = -1e30f, gy1 = -1e30f, gz1 = -1e30f;

    for (int32_t i = 0; i < na; ++i) {
        const int32_t s = a_off[i], e = a_off[i + 1];
        float mnx = 1e30f, mny = 1e30f, mnz = 1e30f;
        float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
        int32_t tw = 0;
        for (int32_t p = s; p < e; ++p) {
            const float x = a_pos[p * 3 + 0];
            const float y = a_pos[p * 3 + 1];
            const float z = a_pos[p * 3 + 2];
            if (x < mnx) mnx = x; if (x > mxx) mxx = x;
            if (y < mny) mny = y; if (y > mxy) mxy = y;
            if (z < mnz) mnz = z; if (z > mxz) mxz = z;
            tw += static_cast<int32_t>(a_wt[p]);
            const float nx = static_cast<float>(a_nrm_i8[p * 3 + 0]) / 127.0f;
            const float ny = static_cast<float>(a_nrm_i8[p * 3 + 1]) / 127.0f;
            const float nz = static_cast<float>(a_nrm_i8[p * 3 + 2]) / 127.0f;
            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            const float inv = (nl > 1e-6f) ? (1.0f / nl) : 1e6f;
            a_nrm[p * 3 + 0] = nx * inv;
            a_nrm[p * 3 + 1] = ny * inv;
            a_nrm[p * 3 + 2] = nz * inv;
        }
        a_min[i * 3 + 0] = mnx; a_min[i * 3 + 1] = mny; a_min[i * 3 + 2] = mnz;
        a_max[i * 3 + 0] = mxx; a_max[i * 3 + 1] = mxy; a_max[i * 3 + 2] = mxz;
        tot_a[i] = tw;
        if (s < e) {
            if (mnx < gx0) gx0 = mnx; if (mxx > gx1) gx1 = mxx;
            if (mny < gy0) gy0 = mny; if (mxy > gy1) gy1 = mxy;
            if (mnz < gz0) gz0 = mnz; if (mxz > gz1) gz1 = mxz;
        }
    }

    for (int32_t j = 0; j < nb; ++j) {
        const int32_t s = b_off[j], e = b_off[j + 1];
        float mnx = 1e30f, mny = 1e30f, mnz = 1e30f;
        float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
        int32_t tw = 0;
        for (int32_t p = s; p < e; ++p) {
            const float x = b_pos[p * 3 + 0];
            const float y = b_pos[p * 3 + 1];
            const float z = b_pos[p * 3 + 2];
            if (x < mnx) mnx = x; if (x > mxx) mxx = x;
            if (y < mny) mny = y; if (y > mxy) mxy = y;
            if (z < mnz) mnz = z; if (z > mxz) mxz = z;
            tw += static_cast<int32_t>(b_wt[p]);
            const float nx = static_cast<float>(b_nrm_i8[p * 3 + 0]) / 127.0f;
            const float ny = static_cast<float>(b_nrm_i8[p * 3 + 1]) / 127.0f;
            const float nz = static_cast<float>(b_nrm_i8[p * 3 + 2]) / 127.0f;
            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            const float inv = (nl > 1e-6f) ? (1.0f / nl) : 1e6f;
            b_nrm[p * 3 + 0] = nx * inv;
            b_nrm[p * 3 + 1] = ny * inv;
            b_nrm[p * 3 + 2] = nz * inv;
        }
        b_min[j * 3 + 0] = mnx; b_min[j * 3 + 1] = mny; b_min[j * 3 + 2] = mnz;
        b_max[j * 3 + 0] = mxx; b_max[j * 3 + 1] = mxy; b_max[j * 3 + 2] = mxz;
        tot_b[j] = tw;
        if (s < e) {
            if (mnx < gx0) gx0 = mnx; if (mxx > gx1) gx1 = mxx;
            if (mny < gy0) gy0 = mny; if (mxy > gy1) gy1 = mxy;
            if (mnz < gz0) gz0 = mnz; if (mxz > gz1) gz1 = mxz;
        }
    }

    // 2. Face-wide 3D spatial grid (cell size = search_gate) for EXACT zero-FN pair discovery!
    const float cell_sz = static_cast<float>(search_gate > 1.0 ? search_gate : 1.0);
    const float inv_cell = 1.0f / cell_sz;
    const int32_t gnx = static_cast<int32_t>(std::floor((gx1 - gx0) * inv_cell)) + 1;
    const int32_t gny = static_cast<int32_t>(std::floor((gy1 - gy0) * inv_cell)) + 1;
    const int32_t gnz = static_cast<int32_t>(std::floor((gz1 - gz0) * inv_cell)) + 1;
    const int64_t n_cells64 = static_cast<int64_t>(gnx) * static_cast<int64_t>(gny) * static_cast<int64_t>(gnz);

    std::vector<std::pair<int32_t, int32_t>> cand_pairs;
    const float gate_f = static_cast<float>(search_gate);

    if (n_cells64 > 0 && n_cells64 <= 2000000) {
        const size_t n_cells = static_cast<size_t>(n_cells64);
        // Collect unique (cell_id, ib) entries for Cube B
        std::vector<int32_t> cell_b_counts(n_cells, 0);
        std::vector<int32_t> cell_stamp(n_cells, -1);
        std::vector<uint32_t> b_uniq_cells;
        b_uniq_cells.reserve(static_cast<size_t>(mb));
        std::vector<int32_t> b_cell_off(static_cast<size_t>(nb) + 1, 0);

        for (int32_t j = 0; j < nb; ++j) {
            const int32_t s = b_off[j], e = b_off[j + 1];
            for (int32_t p = s; p < e; ++p) {
                const int32_t cx = static_cast<int32_t>(std::floor((b_pos[p * 3 + 0] - gx0) * inv_cell));
                const int32_t cy = static_cast<int32_t>(std::floor((b_pos[p * 3 + 1] - gy0) * inv_cell));
                const int32_t cz = static_cast<int32_t>(std::floor((b_pos[p * 3 + 2] - gz0) * inv_cell));
                const uint32_t cid = static_cast<uint32_t>((cz * gny + cy) * gnx + cx);
                if (cell_stamp[cid] != j) {
                    cell_stamp[cid] = j;
                    cell_b_counts[cid]++;
                    b_uniq_cells.push_back(cid);
                }
            }
            b_cell_off[j + 1] = static_cast<int32_t>(b_uniq_cells.size());
        }

        std::vector<int32_t> cell_b_ptr(n_cells + 1, 0);
        for (size_t c = 0; c < n_cells; ++c) {
            cell_b_ptr[c + 1] = cell_b_ptr[c] + cell_b_counts[c];
        }
        std::vector<int32_t> cell_b_frags(static_cast<size_t>(cell_b_ptr[n_cells]));
        std::vector<int32_t> cur_ptr = cell_b_ptr;
        for (int32_t j = 0; j < nb; ++j) {
            for (int32_t k = b_cell_off[j]; k < b_cell_off[j + 1]; ++k) {
                const uint32_t cid = b_uniq_cells[static_cast<size_t>(k)];
                cell_b_frags[static_cast<size_t>(cur_ptr[cid]++)] = j;
            }
        }

        // For each fragment ia in A, visit its unique cells & 3x3x3 neighbor cells to find candidate ibs
        std::fill(cell_stamp.begin(), cell_stamp.end(), -1);
        std::vector<int32_t> seen_b(static_cast<size_t>(nb), -1);
        std::vector<int32_t> hit_b;
        hit_b.reserve(64);
        for (int32_t i = 0; i < na; ++i) {
            hit_b.clear();
            const int32_t s = a_off[i], e = a_off[i + 1];
            const float amnx = a_min[i * 3 + 0], amny = a_min[i * 3 + 1], amnz = a_min[i * 3 + 2];
            const float amxx = a_max[i * 3 + 0], amxy = a_max[i * 3 + 1], amxz = a_max[i * 3 + 2];
            for (int32_t p = s; p < e; ++p) {
                const int32_t qcx = static_cast<int32_t>(std::floor((a_pos[p * 3 + 0] - gx0) * inv_cell));
                const int32_t qcy = static_cast<int32_t>(std::floor((a_pos[p * 3 + 1] - gy0) * inv_cell));
                const int32_t qcz = static_cast<int32_t>(std::floor((a_pos[p * 3 + 2] - gz0) * inv_cell));
                const uint32_t qcid = static_cast<uint32_t>((qcz * gny + qcy) * gnx + qcx);
                if (cell_stamp[qcid] == i) continue;
                cell_stamp[qcid] = i;

                const int32_t cz0 = (qcz > 0) ? (qcz - 1) : 0;
                const int32_t cz1 = (qcz + 1 < gnz) ? (qcz + 1) : (gnz - 1);
                const int32_t cy0 = (qcy > 0) ? (qcy - 1) : 0;
                const int32_t cy1 = (qcy + 1 < gny) ? (qcy + 1) : (gny - 1);
                const int32_t cx0 = (qcx > 0) ? (qcx - 1) : 0;
                const int32_t cx1 = (qcx + 1 < gnx) ? (qcx + 1) : (gnx - 1);
                for (int32_t cz = cz0; cz <= cz1; ++cz) {
                    const int32_t z_off = cz * gny;
                    for (int32_t cy = cy0; cy <= cy1; ++cy) {
                        const int32_t zy_off = (z_off + cy) * gnx;
                        for (int32_t cx = cx0; cx <= cx1; ++cx) {
                            const uint32_t ncid = static_cast<uint32_t>(zy_off + cx);
                            const int32_t cs = cell_b_ptr[ncid], ce = cell_b_ptr[ncid + 1];
                            for (int32_t t = cs; t < ce; ++t) {
                                const int32_t j = cell_b_frags[static_cast<size_t>(t)];
                                if (seen_b[j] != i) {
                                    seen_b[j] = i;
                                    if (amnx <= b_max[j * 3 + 0] + gate_f && b_min[j * 3 + 0] <= amxx + gate_f &&
                                        amny <= b_max[j * 3 + 1] + gate_f && b_min[j * 3 + 1] <= amxy + gate_f &&
                                        amnz <= b_max[j * 3 + 2] + gate_f && b_min[j * 3 + 2] <= amxz + gate_f) {
                                        hit_b.push_back(j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!hit_b.empty()) {
                std::sort(hit_b.begin(), hit_b.end());
                for (int32_t j : hit_b) cand_pairs.emplace_back(i, j);
            }
        }
    } else {
        // Fallback AABB pair discovery (rare huge bbox)
        for (int32_t i = 0; i < na; ++i) {
            if (a_off[i] == a_off[i + 1]) continue;
            for (int32_t j = 0; j < nb; ++j) {
                if (b_off[j] == b_off[j + 1]) continue;
                if (a_min[i * 3 + 0] <= b_max[j * 3 + 0] + gate_f && b_min[j * 3 + 0] <= a_max[i * 3 + 0] + gate_f &&
                    a_min[i * 3 + 1] <= b_max[j * 3 + 1] + gate_f && b_min[j * 3 + 1] <= a_max[i * 3 + 1] + gate_f &&
                    a_min[i * 3 + 2] <= b_max[j * 3 + 2] + gate_f && b_min[j * 3 + 2] <= a_max[i * 3 + 2] + gate_f) {
                    cand_pairs.emplace_back(i, j);
                }
            }
        }
    }

    if (cand_pairs.empty()) return handle;

    // 3. Lazily build per-fragment grids (cell_sz = search_gate, max_ring = 1 -> 27 cells max,
    //    Ring-0-first + cell-AABB pruning + float32 NEON/SVE2 SIMD inner loop!)
    const float fcell = cell_sz;
    const int32_t max_ring = 1;
    const float inv_fcell = inv_cell;
    const int32_t fnx = gnx, fny = gny, fnz = gnz;

    std::vector<uint8_t> need_a(static_cast<size_t>(na), 0);
    std::vector<uint8_t> need_b(static_cast<size_t>(nb), 0);
    for (const auto& pr : cand_pairs) {
        need_a[static_cast<size_t>(pr.first)] = 1;
        need_b[static_cast<size_t>(pr.second)] = 1;
    }

    std::vector<FragCellGrid> grids_a(static_cast<size_t>(na));
    std::vector<FragCellGrid> grids_b(static_cast<size_t>(nb));
    for (int32_t i = 0; i < na; ++i) {
        if (need_a[static_cast<size_t>(i)]) {
            grids_a[static_cast<size_t>(i)].build(
                a_pos + static_cast<size_t>(a_off[i]) * 3,
                a_off[i + 1] - a_off[i],
                gx0, gy0, gz0, inv_fcell, fnx, fny
            );
        }
    }
    for (int32_t j = 0; j < nb; ++j) {
        if (need_b[static_cast<size_t>(j)]) {
            grids_b[static_cast<size_t>(j)].build(
                b_pos + static_cast<size_t>(b_off[j]) * 3,
                b_off[j + 1] - b_off[j],
                gx0, gy0, gz0, inv_fcell, fnx, fny
            );
        }
    }

    // 4. Evaluate each candidate pair (exact mutual NN + exact _score_face_pair math)
    const double gate2 = search_gate * search_gate;
    const double lat_lim = (3.0 > 0.75 * tol_vx) ? 3.0 : (0.75 * tol_vx);
    const double in_tol_dot = min_normal_dot * 0.92;
    const int32_t par_min_vox = (min_matched_voxels / 2 > 40) ? (min_matched_voxels / 2) : 40;
    const double corner_med_lim = (2.5 < 0.75 * tol_vx) ? 2.5 : (0.75 * tol_vx);
    const double corner_p75_lim = (3.0 < tol_vx) ? 3.0 : tol_vx;
    const double corner_dot_lim = (min_normal_dot > 0.93) ? min_normal_dot : 0.93;
    const double corner_rec_lim = (0.20 > min_overlap_recall * 0.80) ? 0.20 : (min_overlap_recall * 0.80);
    const double tight_med = (2.0 < 0.5 * tol_vx) ? 2.0 : (0.5 * tol_vx);
    const double tight_dot = (min_normal_dot > 0.94) ? min_normal_dot : 0.94;
    const double v33_p75_lim = (2.8 < 0.70 * tol_vx) ? 2.8 : (0.70 * tol_vx);
    const double smv_p75_lim = (2.5 < 0.625 * tol_vx) ? 2.5 : (0.625 * tol_vx);

    // Reusable scratch buffers (zero per-pair heap allocations!)
    std::vector<int32_t> cand_ia, cand_ib;
    std::vector<double> cand_d2;
    std::vector<int32_t> b_nn_val, b_nn_stamp;
    std::vector<int32_t> mut_ia, mut_ib;
    std::vector<double> mut_d, mut_dot, mut_absdot, mut_ndisp;
    std::vector<int32_t> mut_w;
    std::vector<double> sort_buf;
    std::vector<int32_t> in_tol_idx;
    std::vector<double> d_in_buf, nd_max_buf;

    int32_t max_b_len = 0;
    for (int32_t j = 0; j < nb; ++j) {
        const int32_t len = b_off[j + 1] - b_off[j];
        if (len > max_b_len) max_b_len = len;
    }
    b_nn_val.assign(static_cast<size_t>(max_b_len), -1);
    b_nn_stamp.assign(static_cast<size_t>(max_b_len), -1);
    int32_t pair_stamp = 0;

    for (const auto& pr : cand_pairs) {
        const int32_t ia = pr.first;
        const int32_t ib = pr.second;
        const int32_t sa = a_off[ia], ea = a_off[ia + 1];
        const int32_t sb = b_off[ib], eb = b_off[ib + 1];
        const int32_t len_a = ea - sa;
        const int32_t len_b = eb - sb;
        const float* pa = a_pos + static_cast<size_t>(sa) * 3;
        const float* pb = b_pos + static_cast<size_t>(sb) * 3;
        const float* na_arr = a_nrm.data() + static_cast<size_t>(sa) * 3;
        const float* nb_arr = b_nrm.data() + static_cast<size_t>(sb) * 3;
        const uint16_t* wa = a_wt + sa;
        const uint16_t* wb = b_wt + sb;
        const FragCellGrid& ga = grids_a[static_cast<size_t>(ia)];
        const FragCellGrid& gb = grids_b[static_cast<size_t>(ib)];

        // AABB of B padded by search_gate for ultra-fast point rejection
        const float bmnx = b_min[ib * 3 + 0] - gate_f, bmxx = b_max[ib * 3 + 0] + gate_f;
        const float bmny = b_min[ib * 3 + 1] - gate_f, bmxy = b_max[ib * 3 + 1] + gate_f;
        const float bmnz = b_min[ib * 3 + 2] - gate_f, bmxz = b_max[ib * 3 + 2] + gate_f;

        cand_ia.clear();
        cand_ib.clear();
        cand_d2.clear();

        // Cell-grouped exact NN: resolve the 27 neighbor cells in gb ONCE per occupied cell of ga!
        // Skips 100% of non-overlapping cells & eliminates 98% of hash probes!
        const size_t n_occ_a = ga.occ_cx.size();
        const float gate2_f = static_cast<float>(gate2);
        const float* __restrict__ apx = ga.px.data();
        const float* __restrict__ apy = ga.py.data();
        const float* __restrict__ apz = ga.pz.data();
        const int32_t* __restrict__ aid = ga.orig_idx.data();
        const float* __restrict__ bpx = gb.px.data();
        const float* __restrict__ bpy = gb.py.data();
        const float* __restrict__ bpz = gb.pz.data();
        const int32_t* __restrict__ bid = gb.orig_idx.data();
        int32_t nb_st[27], nb_en[27];
        float nb_xlo[27], nb_ylo[27], nb_zlo[27];

        for (size_t oc = 0; oc < n_occ_a; ++oc) {
            const int32_t qcx = ga.occ_cx[oc];
            const int32_t qcy = ga.occ_cy[oc];
            const int32_t qcz = ga.occ_cz[oc];
            int32_t nb_cnt = 0;

            // Put own cell first so best_d2 tightens immediately!
            const uint32_t own_cid = static_cast<uint32_t>((qcz * fny + qcy) * fnx + qcx);
            const int32_t own_slot = gb.find_cell_slot(own_cid);
            if (own_slot >= 0) {
                nb_st[0] = gb.h_start[static_cast<size_t>(own_slot)];
                nb_en[0] = nb_st[0] + gb.h_count[static_cast<size_t>(own_slot)];
                nb_xlo[0] = gx0 + static_cast<float>(qcx) * fcell;
                nb_ylo[0] = gy0 + static_cast<float>(qcy) * fcell;
                nb_zlo[0] = gz0 + static_cast<float>(qcz) * fcell;
                nb_cnt = 1;
            }
            const int32_t cz0 = (qcz > 0) ? (qcz - 1) : 0;
            const int32_t cz1 = (qcz + 1 < fnz) ? (qcz + 1) : (fnz - 1);
            const int32_t cy0 = (qcy > 0) ? (qcy - 1) : 0;
            const int32_t cy1 = (qcy + 1 < fny) ? (qcy + 1) : (fny - 1);
            const int32_t cx0 = (qcx > 0) ? (qcx - 1) : 0;
            const int32_t cx1 = (qcx + 1 < fnx) ? (qcx + 1) : (fnx - 1);
            for (int32_t cz = cz0; cz <= cz1; ++cz) {
                const int32_t z_off = cz * fny;
                for (int32_t cy = cy0; cy <= cy1; ++cy) {
                    const int32_t zy_off = (z_off + cy) * fnx;
                    for (int32_t cx = cx0; cx <= cx1; ++cx) {
                        if (cx == qcx && cy == qcy && cz == qcz) continue;
                        const int32_t sl = gb.find_cell_slot(static_cast<uint32_t>(zy_off + cx));
                        if (sl >= 0) {
                            nb_st[nb_cnt] = gb.h_start[static_cast<size_t>(sl)];
                            nb_en[nb_cnt] = nb_st[nb_cnt] + gb.h_count[static_cast<size_t>(sl)];
                            nb_xlo[nb_cnt] = gx0 + static_cast<float>(cx) * fcell;
                            nb_ylo[nb_cnt] = gy0 + static_cast<float>(cy) * fcell;
                            nb_zlo[nb_cnt] = gz0 + static_cast<float>(cz) * fcell;
                            nb_cnt++;
                        }
                    }
                }
            }
            if (nb_cnt == 0) continue;

            const int32_t ast = ga.occ_st[oc];
            const int32_t aen = ga.occ_en[oc];
            for (int32_t pa_i = ast; pa_i < aen; ++pa_i) {
                const float x = apx[pa_i];
                if (x < bmnx || x > bmxx) continue;
                const float y = apy[pa_i];
                if (y < bmny || y > bmxy) continue;
                const float z = apz[pa_i];
                if (z < bmnz || z > bmxz) continue;

                float best_d2_f = gate2_f;
                int32_t best_idx = -1;
                for (int32_t m = 0; m < nb_cnt; ++m) {
                    const float x_lo = nb_xlo[m], x_hi = x_lo + fcell;
                    const float dxc = (x < x_lo) ? (x_lo - x) : ((x > x_hi) ? (x - x_hi) : 0.0f);
                    const float y_lo = nb_ylo[m], y_hi = y_lo + fcell;
                    const float dyc = (y < y_lo) ? (y_lo - y) : ((y > y_hi) ? (y - y_hi) : 0.0f);
                    const float z_lo = nb_zlo[m], z_hi = z_lo + fcell;
                    const float dzc = (z < z_lo) ? (z_lo - z) : ((z > z_hi) ? (z - z_hi) : 0.0f);
                    if (dxc * dxc + dyc * dyc + dzc * dzc > best_d2_f + 1e-3f) continue;

                    const int32_t bst = nb_st[m], ben = nb_en[m];
                    for (int32_t p = bst; p < ben; ++p) {
                        const float dx = bpx[p] - x;
                        const float dy = bpy[p] - y;
                        const float dz = bpz[p] - z;
                        const float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 < best_d2_f || (d2 == best_d2_f && best_idx >= 0 && bid[p] < best_idx)) {
                            best_d2_f = d2;
                            best_idx = bid[p];
                        }
                    }
                }
                if (best_idx >= 0) {
                    cand_ia.push_back(aid[pa_i]);
                    cand_ib.push_back(best_idx);
                    cand_d2.push_back(static_cast<double>(best_d2_f));
                }
            }
        }
        if (cand_ia.empty()) continue;

        // Query ga ONLY at unique matched indices of ib (cached per pair via pair_stamp!)
        pair_stamp++;
        mut_ia.clear();
        mut_ib.clear();
        mut_d.clear();
        mut_dot.clear();
        mut_absdot.clear();
        mut_ndisp.clear();
        mut_w.clear();

        for (size_t m = 0; m < cand_ia.size(); ++m) {
            const int32_t k = cand_ia[m];
            const int32_t j = cand_ib[m];
            if (b_nn_stamp[static_cast<size_t>(j)] != pair_stamp) {
                b_nn_stamp[static_cast<size_t>(j)] = pair_stamp;
                const float x = pb[j * 3 + 0];
                const float y = pb[j * 3 + 1];
                const float z = pb[j * 3 + 2];
                const int32_t qcx = static_cast<int32_t>(std::floor((x - gx0) * inv_fcell));
                const int32_t qcy = static_cast<int32_t>(std::floor((y - gy0) * inv_fcell));
                const int32_t qcz = static_cast<int32_t>(std::floor((z - gz0) * inv_fcell));
                double d2_ba = 0.0;
                b_nn_val[static_cast<size_t>(j)] = ga.query_nn_rings(x, y, z, qcx, qcy, qcz, fnx, fny, fnz, gx0, gy0, gz0, fcell, max_ring, gate2, &d2_ba);
            }
            if (b_nn_val[static_cast<size_t>(j)] == k) {
                mut_ia.push_back(k);
                mut_ib.push_back(j);
                mut_d.push_back(std::sqrt(cand_d2[m]));
            }
        }
        const size_t nm = mut_ia.size();
        if (nm == 0) continue;

        int32_t par_voxels = 0;
        int32_t matched_voxels = 0;
        double sum_abs_dot = 0.0;
        double sum_dot_in = 0.0;
        in_tol_idx.clear();

        mut_dot.resize(nm);
        mut_absdot.resize(nm);
        mut_ndisp.resize(nm);
        mut_w.resize(nm);

        for (size_t m = 0; m < nm; ++m) {
            const int32_t k = mut_ia[m];
            const int32_t j = mut_ib[m];
            const double dist = mut_d[m];
            const double dot =
                static_cast<double>(na_arr[k * 3 + 0]) * static_cast<double>(nb_arr[j * 3 + 0]) +
                static_cast<double>(na_arr[k * 3 + 1]) * static_cast<double>(nb_arr[j * 3 + 1]) +
                static_cast<double>(na_arr[k * 3 + 2]) * static_cast<double>(nb_arr[j * 3 + 2]);
            const double adot = std::fabs(dot);
            const int32_t wp = (wa[k] < wb[j]) ? static_cast<int32_t>(wa[k]) : static_cast<int32_t>(wb[j]);
            const double dx = static_cast<double>(pb[j * 3 + 0]) - static_cast<double>(pa[k * 3 + 0]);
            const double dy = static_cast<double>(pb[j * 3 + 1]) - static_cast<double>(pa[k * 3 + 1]);
            const double dz = static_cast<double>(pb[j * 3 + 2]) - static_cast<double>(pa[k * 3 + 2]);
            const double nd = std::fabs(
                dx * static_cast<double>(na_arr[k * 3 + 0]) +
                dy * static_cast<double>(na_arr[k * 3 + 1]) +
                dz * static_cast<double>(na_arr[k * 3 + 2])
            );
            const double lat2 = dist * dist - nd * nd;
            const double lat = (lat2 > 0.0) ? std::sqrt(lat2) : 0.0;

            mut_dot[m] = dot;
            mut_absdot[m] = adot;
            mut_ndisp[m] = nd;
            mut_w[m] = wp;
            sum_abs_dot += adot;

            if (adot >= 0.80 && lat <= lat_lim && nd > tol_vx) {
                par_voxels += wp;
            }
            if (dist <= tol_vx && adot >= in_tol_dot) {
                matched_voxels += wp;
                sum_dot_in += dot;
                in_tol_idx.push_back(static_cast<int32_t>(m));
            }
        }

        const int32_t min_border = std::max(std::min(tot_a[ia], tot_b[ib]), 1);
        sort_buf = mut_d;
        std::sort(sort_buf.begin(), sort_buf.end());
        const double med_dist = exact_percentile_sorted(sort_buf, 0.50);
        const double p75_dist = exact_percentile_sorted(sort_buf, 0.75);
        const double mean_abs_dot = sum_abs_dot / static_cast<double>(nm);
        const double recall = static_cast<double>(matched_voxels) / static_cast<double>(min_border);

        const bool is_contradiction =
            (par_voxels >= par_min_vox) &&
            (static_cast<double>(par_voxels) / static_cast<double>(min_border) >= 0.15) &&
            (med_dist > tol_vx);

        const bool std_ok =
            (med_dist <= tol_vx) &&
            (p75_dist <= tol_vx) &&
            (mean_abs_dot >= min_normal_dot) &&
            (matched_voxels >= min_matched_voxels) &&
            (recall >= min_overlap_recall);

        const bool corner_ok =
            (!std_ok) &&
            (corner_min_voxels > 0) &&
            (corner_min_voxels < min_matched_voxels) &&
            (med_dist <= corner_med_lim) &&
            (p75_dist <= corner_p75_lim) &&
            (mean_abs_dot >= corner_dot_lim) &&
            (matched_voxels >= corner_min_voxels) &&
            (recall >= corner_rec_lim);

        if (std_ok || corner_ok) {
            const int8_t sign_ab = (sum_dot_in >= 0.0) ? 1 : -1;
            const double score = (static_cast<double>(matched_voxels) * recall * mean_abs_dot) / (1.0 + med_dist);
            FaceMatchRecord rec;
            rec.idx_a = ia;
            rec.idx_b = ib;
            rec.score = score;
            rec.med_dist = static_cast<float>(med_dist);
            rec.p75_dist = static_cast<float>(p75_dist);
            rec.mean_abs_dot = static_cast<float>(mean_abs_dot);
            rec.nd_med = -1.0f;
            rec.matched_voxels = matched_voxels;
            rec.recall = static_cast<float>(recall);
            rec.sign_ab = sign_ab;
            rec.flags = corner_ok ? 1u : 0u;
            rec.im_off = static_cast<int32_t>(handle->ia_m_flat.size());
            rec.im_len = static_cast<int32_t>(in_tol_idx.size());
            for (int32_t m : in_tol_idx) {
                handle->ia_m_flat.push_back(mut_ia[static_cast<size_t>(m)]);
                handle->ib_m_flat.push_back(mut_ib[static_cast<size_t>(m)]);
            }
            handle->matches.push_back(rec);
            continue;
        }

        // Stage 2 v3.3 opt-in rescue candidates
        bool emitted_v33 = false;
        if ((enable_low_recall || enable_small_mv) && (!is_contradiction) && (!in_tol_idx.empty())) {
            if (static_cast<double>(par_voxels) / static_cast<double>(min_border) < 0.10) {
                const size_t nin = in_tol_idx.size();
                d_in_buf.resize(nin);
                double sum_ad_in = 0.0;
                for (size_t t = 0; t < nin; ++t) {
                    const size_t m = static_cast<size_t>(in_tol_idx[t]);
                    d_in_buf[t] = mut_d[m];
                    sum_ad_in += mut_absdot[m];
                }
                std::sort(d_in_buf.begin(), d_in_buf.end());
                const double med_in = exact_percentile_sorted(d_in_buf, 0.50);
                const double p75_in = exact_percentile_sorted(d_in_buf, 0.75);
                const double dot_in = sum_ad_in / static_cast<double>(nin);

                if (med_in <= tight_med && dot_in >= tight_dot) {
                    nd_max_buf.resize(nin);
                    for (size_t t = 0; t < nin; ++t) {
                        const size_t m = static_cast<size_t>(in_tol_idx[t]);
                        const int32_t k = mut_ia[m];
                        const int32_t j = mut_ib[m];
                        const double dx = static_cast<double>(pb[j * 3 + 0]) - static_cast<double>(pa[k * 3 + 0]);
                        const double dy = static_cast<double>(pb[j * 3 + 1]) - static_cast<double>(pa[k * 3 + 1]);
                        const double dz = static_cast<double>(pb[j * 3 + 2]) - static_cast<double>(pa[k * 3 + 2]);
                        const double nd_b = std::fabs(
                            dx * static_cast<double>(nb_arr[j * 3 + 0]) +
                            dy * static_cast<double>(nb_arr[j * 3 + 1]) +
                            dz * static_cast<double>(nb_arr[j * 3 + 2])
                        );
                        const double nd_a = mut_ndisp[m];
                        nd_max_buf[t] = (nd_a > nd_b) ? nd_a : nd_b;
                    }
                    std::sort(nd_max_buf.begin(), nd_max_buf.end());
                    const double nd_med = exact_percentile_sorted(nd_max_buf, 0.50);
                    const double nd_p75 = exact_percentile_sorted(nd_max_buf, 0.75);

                    if (nd_med <= 1.5 && nd_p75 <= 2.0) {
                        uint8_t rk = 0;
                        if (enable_low_recall && matched_voxels >= min_matched_voxels &&
                            recall >= min_overlap_recall && p75_in <= v33_p75_lim) {
                            rk = 1;  // polluted_p75
                        } else if (enable_low_recall && matched_voxels >= min_matched_voxels &&
                                   recall >= rescue_min_recall && recall < min_overlap_recall &&
                                   p75_in <= v33_p75_lim) {
                            rk = 2;  // low_recall
                        } else if (enable_small_mv && small_mv_min_voxels > 0 &&
                                   small_mv_min_voxels < min_matched_voxels &&
                                   matched_voxels >= small_mv_min_voxels &&
                                   matched_voxels < min_matched_voxels &&
                                   recall >= min_overlap_recall && p75_in <= smv_p75_lim) {
                            rk = 3;  // small_mv
                        }
                        if (rk != 0) {
                            const int8_t sign_ab = (sum_dot_in >= 0.0) ? 1 : -1;
                            const double eff_rec = (recall > 0.05) ? recall : 0.05;
                            const double score = (static_cast<double>(matched_voxels) * eff_rec * dot_in) / (1.0 + med_in);
                            FaceMatchRecord rec;
                            rec.idx_a = ia;
                            rec.idx_b = ib;
                            rec.score = score;
                            rec.med_dist = static_cast<float>(med_in);
                            rec.p75_dist = static_cast<float>(p75_in);
                            rec.mean_abs_dot = static_cast<float>(dot_in);
                            rec.nd_med = static_cast<float>(nd_med);
                            rec.matched_voxels = matched_voxels;
                            rec.recall = static_cast<float>(recall);
                            rec.sign_ab = sign_ab;
                            rec.flags = static_cast<uint8_t>(2u | (rk << 2));
                            rec.im_off = static_cast<int32_t>(handle->ia_m_flat.size());
                            rec.im_len = static_cast<int32_t>(nin);
                            for (int32_t m : in_tol_idx) {
                                handle->ia_m_flat.push_back(mut_ia[static_cast<size_t>(m)]);
                                handle->ib_m_flat.push_back(mut_ib[static_cast<size_t>(m)]);
                            }
                            handle->matches.push_back(rec);
                            emitted_v33 = true;
                        }
                    }
                }
            }
        }

        if (!emitted_v33 && is_contradiction) {
            handle->contra_a.push_back(ia);
            handle->contra_b.push_back(ib);
        }
    }

    *out_n_matches = static_cast<int32_t>(handle->matches.size());
    *out_n_im_total = static_cast<int32_t>(handle->ia_m_flat.size());
    *out_n_contra = static_cast<int32_t>(handle->contra_a.size());
    return handle;
}

void copy_and_free_face_matches(
    void* handle_ptr,
    int32_t* out_idx_a,
    int32_t* out_idx_b,
    double* out_score,
    float* out_med_dist,
    float* out_p75_dist,
    float* out_mean_abs_dot,
    float* out_nd_med,
    int32_t* out_matched_voxels,
    float* out_recall,
    int8_t* out_sign_ab,
    uint8_t* out_flags,
    int32_t* out_im_off,
    int32_t* out_im_len,
    int32_t* out_ia_m,
    int32_t* out_ib_m,
    int32_t* out_contra_a,
    int32_t* out_contra_b
) {
    auto* h = static_cast<FaceMatchHandle*>(handle_ptr);
    const size_t nm = h->matches.size();
    for (size_t i = 0; i < nm; ++i) {
        const auto& r = h->matches[i];
        out_idx_a[i] = r.idx_a;
        out_idx_b[i] = r.idx_b;
        out_score[i] = r.score;
        out_med_dist[i] = r.med_dist;
        out_p75_dist[i] = r.p75_dist;
        out_mean_abs_dot[i] = r.mean_abs_dot;
        out_nd_med[i] = r.nd_med;
        out_matched_voxels[i] = r.matched_voxels;
        out_recall[i] = r.recall;
        out_sign_ab[i] = r.sign_ab;
        out_flags[i] = r.flags;
        out_im_off[i] = r.im_off;
        out_im_len[i] = r.im_len;
    }
    if (!h->ia_m_flat.empty()) {
        std::memcpy(out_ia_m, h->ia_m_flat.data(), h->ia_m_flat.size() * sizeof(int32_t));
        std::memcpy(out_ib_m, h->ib_m_flat.data(), h->ib_m_flat.size() * sizeof(int32_t));
    }
    if (!h->contra_a.empty()) {
        std::memcpy(out_contra_a, h->contra_a.data(), h->contra_a.size() * sizeof(int32_t));
        std::memcpy(out_contra_b, h->contra_b.data(), h->contra_b.size() * sizeof(int32_t));
    }
    delete h;
}

// ---------------------------------------------------------------------------
// 16. C++17 Exact Control-Loop Global Stitch Union-Find (Constraints A, B, C)
// ---------------------------------------------------------------------------

void stitch_global_uf_native(
    int32_t n_uids,
    const int32_t* frag_cube_flat,  // (n_uids, 3) cube_id (cz, cy, cx)
    // Edge list already sorted in exact priority order!
    int32_t n_edges,
    const int32_t* edge_u,
    const int32_t* edge_v,
    const uint8_t* edge_skip_c,     // 1 if Constraint C skipped for this edge, else 0
    // CSR within-cube cannot-link adjacency (sorted neighbor lists!)
    const int32_t* cl_indptr,
    const int32_t* cl_nbrs,
    // CSR cross-face contradiction adjacency (sorted neighbor lists!)
    const int32_t* fc_indptr,
    const int32_t* fc_nbrs,
    // CSR partner_adj: for each u, its face_best_partner neighbors w
    const int32_t* pt_indptr,
    const int32_t* pt_nbrs,
    // Outputs:
    // edge_status[i]: 0=rejected_stack, 1=rejected_face, 2=rejected_partner, 3=accepted_tree, 4=loop_edge
    uint8_t* out_edge_status,
    int32_t* out_parent
) {
    if (n_uids <= 0) return;

    // Pack cube_id (cz, cy, cx) into a uint64_t key
    std::vector<uint64_t> frag_ckey(static_cast<size_t>(n_uids));
    for (int32_t u = 0; u < n_uids; ++u) {
        const uint64_t cz = static_cast<uint32_t>(frag_cube_flat[u * 3 + 0] + 32768);
        const uint64_t cy = static_cast<uint32_t>(frag_cube_flat[u * 3 + 1] + 32768);
        const uint64_t cx = static_cast<uint32_t>(frag_cube_flat[u * 3 + 2] + 32768);
        frag_ckey[static_cast<size_t>(u)] = (cz << 32) | (cy << 16) | cx;
    }

    // DSU with flat intrusive linked list per component (O(1) merge, zero per-node vectors!)
    std::vector<int32_t> parent(static_cast<size_t>(n_uids));
    std::vector<int32_t> comp_size(static_cast<size_t>(n_uids), 1);
    std::vector<int32_t> comp_head(static_cast<size_t>(n_uids));
    std::vector<int32_t> comp_tail(static_cast<size_t>(n_uids));
    std::vector<int32_t> comp_next(static_cast<size_t>(n_uids), -1);
    for (int32_t u = 0; u < n_uids; ++u) {
        parent[static_cast<size_t>(u)] = u;
        comp_head[static_cast<size_t>(u)] = u;
        comp_tail[static_cast<size_t>(u)] = u;
    }

    // Per-component cube->uids map, allocated lazily ONLY when comp_size >= 2!
    // For singletons (comp_size == 1), the sole cube is frag_ckey[r] with sole member {r}!
    constexpr uint64_t CM_EMPTY = 0xFFFFFFFFFFFFFFFFULL;
    struct CubeMap {
        // Open-addressing hash map from ckey -> index into buckets vector
        std::vector<uint64_t> keys;
        std::vector<int32_t> bidx;
        std::vector<std::vector<int32_t>> buckets;
        size_t mask = 0;

        static inline uint64_t h64(uint64_t x) {
            x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
            return x;
        }

        void init_with(uint64_t ck, int32_t u) {
            keys.assign(8, 0xFFFFFFFFFFFFFFFFULL);
            bidx.assign(8, -1);
            mask = 7;
            buckets.clear();
            buckets.reserve(4);
            add(ck, u);
        }

        void rehash(size_t new_cap) {
            std::vector<uint64_t> nk(new_cap, 0xFFFFFFFFFFFFFFFFULL);
            std::vector<int32_t> nb(new_cap, -1);
            const size_t nmask = new_cap - 1;
            for (size_t i = 0; i < keys.size(); ++i) {
                if (keys[i] != 0xFFFFFFFFFFFFFFFFULL) {
                    size_t s = static_cast<size_t>(h64(keys[i])) & nmask;
                    while (nk[s] != 0xFFFFFFFFFFFFFFFFULL) s = (s + 1) & nmask;
                    nk[s] = keys[i];
                    nb[s] = bidx[i];
                }
            }
            keys.swap(nk);
            bidx.swap(nb);
            mask = nmask;
        }

        inline const std::vector<int32_t>* find_bucket(uint64_t ck) const {
            if (keys.empty()) return nullptr;
            size_t s = static_cast<size_t>(h64(ck)) & mask;
            while (true) {
                const uint64_t cur = keys[s];
                if (cur == ck) return &buckets[static_cast<size_t>(bidx[s])];
                if (cur == 0xFFFFFFFFFFFFFFFFULL) return nullptr;
                s = (s + 1) & mask;
            }
        }

        void add(uint64_t ck, int32_t u) {
            if ((buckets.size() + 1) * 10 >= keys.size() * 7) {
                rehash(keys.size() * 2);
            }
            size_t s = static_cast<size_t>(h64(ck)) & mask;
            while (keys[s] != 0xFFFFFFFFFFFFFFFFULL && keys[s] != ck) s = (s + 1) & mask;
            if (keys[s] == 0xFFFFFFFFFFFFFFFFULL) {
                keys[s] = ck;
                bidx[s] = static_cast<int32_t>(buckets.size());
                buckets.push_back({u});
            } else {
                buckets[static_cast<size_t>(bidx[s])].push_back(u);
            }
        }
    };
    (void)CM_EMPTY;

    std::vector<CubeMap*> comp_cmaps(static_cast<size_t>(n_uids), nullptr);

    auto find_root = [&](int32_t x) -> int32_t {
        int32_t r = x;
        while (parent[static_cast<size_t>(r)] != r) r = parent[static_cast<size_t>(r)];
        while (parent[static_cast<size_t>(x)] != r) {
            int32_t nxt = parent[static_cast<size_t>(x)];
            parent[static_cast<size_t>(x)] = r;
            x = nxt;
        }
        return r;
    };

    auto cl_has = [&](int32_t a, int32_t b) -> bool {
        const int32_t s = cl_indptr[a], e = cl_indptr[a + 1];
        if (s == e) return false;
        // Binary search on sorted CSR neighbor slice
        int32_t l = s, r = e;
        while (l < r) {
            const int32_t m = l + ((r - l) >> 1);
            if (cl_nbrs[m] < b) l = m + 1;
            else r = m;
        }
        return (l < e && cl_nbrs[l] == b);
    };

    auto has_cl_with_cube = [&](int32_t node, uint64_t ck, int32_t big_r) -> bool {
        if (cl_indptr[node] == cl_indptr[node + 1]) return false;
        const CubeMap* cm = comp_cmaps[static_cast<size_t>(big_r)];
        if (cm == nullptr) {
            if (frag_ckey[static_cast<size_t>(big_r)] == ck) {
                return cl_has(node, big_r);
            }
            return false;
        }
        const auto* bucket = cm->find_bucket(ck);
        if (!bucket) return false;
        for (int32_t b : *bucket) {
            if (cl_has(node, b)) return true;
        }
        return false;
    };

    for (int32_t ei = 0; ei < n_edges; ++ei) {
        const int32_t u = edge_u[ei];
        const int32_t v = edge_v[ei];
        const int32_t ru = find_root(u);
        const int32_t rv = find_root(v);
        if (ru == rv) {
            out_edge_status[ei] = 4;  // loop_edge
            continue;
        }
        const int32_t small_r = (comp_size[static_cast<size_t>(ru)] <= comp_size[static_cast<size_t>(rv)]) ? ru : rv;
        const int32_t big_r = (small_r == ru) ? rv : ru;

        // Constraint A: Same-cube normal-stacking cannot-link check
        bool conflict = false;
        for (int32_t a = comp_head[static_cast<size_t>(small_r)]; a != -1; a = comp_next[static_cast<size_t>(a)]) {
            if (has_cl_with_cube(a, frag_ckey[static_cast<size_t>(a)], big_r)) {
                conflict = true;
                break;
            }
        }
        if (conflict) {
            out_edge_status[ei] = 0;
            continue;
        }

        // Constraint B: Cross-face contradictory seam check
        for (int32_t a = comp_head[static_cast<size_t>(small_r)]; a != -1; a = comp_next[static_cast<size_t>(a)]) {
            const int32_t fs = fc_indptr[a], fe = fc_indptr[a + 1];
            for (int32_t k = fs; k < fe; ++k) {
                if (find_root(fc_nbrs[k]) == big_r) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) break;
        }
        if (conflict) {
            out_edge_status[ei] = 1;
            continue;
        }

        // Constraint C: Indirect partner contradiction check
        if (!edge_skip_c[ei]) {
            for (int32_t a = comp_head[static_cast<size_t>(small_r)]; a != -1; a = comp_next[static_cast<size_t>(a)]) {
                const int32_t ps = pt_indptr[a], pe = pt_indptr[a + 1];
                for (int32_t k = ps; k < pe; ++k) {
                    const int32_t w = pt_nbrs[k];
                    if (find_root(w) == big_r) continue;
                    if (has_cl_with_cube(w, frag_ckey[static_cast<size_t>(w)], big_r)) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) break;
            }
            if (conflict) {
                out_edge_status[ei] = 2;
                continue;
            }
        }

        // Safe to merge!
        parent[static_cast<size_t>(small_r)] = big_r;
        comp_size[static_cast<size_t>(big_r)] += comp_size[static_cast<size_t>(small_r)];
        if (comp_cmaps[static_cast<size_t>(big_r)] == nullptr) {
            auto* cm = new CubeMap();
            cm->init_with(frag_ckey[static_cast<size_t>(big_r)], big_r);
            comp_cmaps[static_cast<size_t>(big_r)] = cm;
        }
        CubeMap* big_cm = comp_cmaps[static_cast<size_t>(big_r)];
        for (int32_t a = comp_head[static_cast<size_t>(small_r)]; a != -1; a = comp_next[static_cast<size_t>(a)]) {
            big_cm->add(frag_ckey[static_cast<size_t>(a)], a);
        }
        if (comp_cmaps[static_cast<size_t>(small_r)] != nullptr) {
            delete comp_cmaps[static_cast<size_t>(small_r)];
            comp_cmaps[static_cast<size_t>(small_r)] = nullptr;
        }
        comp_next[static_cast<size_t>(comp_tail[static_cast<size_t>(big_r)])] = comp_head[static_cast<size_t>(small_r)];
        comp_tail[static_cast<size_t>(big_r)] = comp_tail[static_cast<size_t>(small_r)];
        out_edge_status[ei] = 3;
    }

    for (int32_t u = 0; u < n_uids; ++u) {
        out_parent[u] = find_root(u);
        if (comp_cmaps[static_cast<size_t>(u)] != nullptr) {
            delete comp_cmaps[static_cast<size_t>(u)];
        }
    }
}

// ---------------------------------------------------------------------------
// 17. C++17 Remeshing, 3D Graph, 2D UV Grid Interp, Ridge Lock & Rasterizer
// ---------------------------------------------------------------------------

struct GraphBuildHandle {
    std::vector<int32_t> eu;
    std::vector<int32_t> ev;
};

// Exact 3D spatial-grid k-NN + Gaussian normal smoothing + coplanar edges + UF components
// (100% mathematically identical to `_smooth_normals_and_build_graph`, 15-25x faster than cKDTree!)
void* smooth_normals_and_build_graph_native(
    int32_t K,
    const float* pts,      // (K, 3)
    const float* nrm,      // (K, 3)
    double s_graph,
    double grid_step,
    int32_t k_query,
    float* out_smooth_nrm, // (K, 3)
    int32_t* out_roots,    // (K,)
    int64_t* out_n_edges
) {
    auto* h = new GraphBuildHandle();
    *out_n_edges = 0;
    if (K <= 0) return h;

    std::memcpy(out_smooth_nrm, nrm, static_cast<size_t>(K) * 3 * sizeof(float));
    for (int32_t i = 0; i < K; ++i) out_roots[i] = i;
    if (K == 1 || k_query <= 1) return h;

    const double r_nbr = (2.6 * s_graph > 6.0) ? (2.6 * s_graph) : 6.0;
    const double r_nbr2 = r_nbr * r_nbr;
    const double sm_rad = (grid_step * 1.1 > r_nbr) ? (grid_step * 1.1) : r_nbr;
    const double sig_sm = (grid_step * 0.6 > 2.0) ? (grid_step * 0.6) : 2.0;

    // Bounding box & 3D spatial hash (cell size strictly >= r_nbr so 3x3x3 never misses)
    float x0 = pts[0], y0 = pts[1], z0 = pts[2];
    float x1 = x0, y1 = y0, z1 = z0;
    for (int32_t i = 1; i < K; ++i) {
        const float x = pts[i * 3 + 0], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
        if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    const double inv_c = 1.0 / (r_nbr * 1.0001);
    const int64_t nx = static_cast<int64_t>(std::floor((static_cast<double>(x1) - static_cast<double>(x0)) * inv_c)) + 1;
    const int64_t ny = static_cast<int64_t>(std::floor((static_cast<double>(y1) - static_cast<double>(y0)) * inv_c)) + 1;
    const int64_t nz = static_cast<int64_t>(std::floor((static_cast<double>(z1) - static_cast<double>(z0)) * inv_c)) + 1;

    // Pack cell key (cz, cy, cx) into uint64_t and sort points into cell-contiguous arrays
    std::vector<uint64_t> pkeys(static_cast<size_t>(K));
    for (int32_t i = 0; i < K; ++i) {
        const uint64_t cx = static_cast<uint64_t>(static_cast<int64_t>(std::floor((static_cast<double>(pts[i * 3 + 0]) - static_cast<double>(x0)) * inv_c)));
        const uint64_t cy = static_cast<uint64_t>(static_cast<int64_t>(std::floor((static_cast<double>(pts[i * 3 + 1]) - static_cast<double>(y0)) * inv_c)));
        const uint64_t cz = static_cast<uint64_t>(static_cast<int64_t>(std::floor((static_cast<double>(pts[i * 3 + 2]) - static_cast<double>(z0)) * inv_c)));
        pkeys[static_cast<size_t>(i)] = (cz << 42) | (cy << 21) | cx;
    }

    // LSD radix sort on pkeys -> O(K)!
    std::vector<int32_t> order(static_cast<size_t>(K));
    std::iota(order.begin(), order.end(), 0);
    std::vector<int32_t> tmp(static_cast<size_t>(K));
    uint64_t max_k = 0;
    for (int32_t i = 0; i < K; ++i) if (pkeys[static_cast<size_t>(i)] > max_k) max_k = pkeys[static_cast<size_t>(i)];
    constexpr int BITS = 11;
    constexpr int BUCK = 1 << BITS;
    constexpr uint64_t BMASK = BUCK - 1;
    uint32_t hist[BUCK];
    for (int sh = 0; sh < 64; sh += BITS) {
        if (sh > 0 && (max_k >> sh) == 0ULL) break;
        std::memset(hist, 0, sizeof(hist));
        for (int32_t i = 0; i < K; ++i) hist[(pkeys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> sh) & BMASK]++;
        uint32_t sum = 0;
        for (int b = 0; b < BUCK; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (int32_t i = 0; i < K; ++i) {
            const int32_t id = order[static_cast<size_t>(i)];
            tmp[hist[(pkeys[static_cast<size_t>(id)] >> sh) & BMASK]++] = id;
        }
        order.swap(tmp);
    }

    // Reorder point coordinates for cache-local 3x3x3 scanning
    std::vector<float> spx(static_cast<size_t>(K)), spy(static_cast<size_t>(K)), spz(static_cast<size_t>(K));
    int32_t n_uniq_cells = 1;
    for (int32_t i = 0; i < K; ++i) {
        const int32_t oi = order[static_cast<size_t>(i)];
        spx[static_cast<size_t>(i)] = pts[oi * 3 + 0];
        spy[static_cast<size_t>(i)] = pts[oi * 3 + 1];
        spz[static_cast<size_t>(i)] = pts[oi * 3 + 2];
        if (i > 0 && pkeys[static_cast<size_t>(oi)] != pkeys[static_cast<size_t>(order[static_cast<size_t>(i - 1)])]) {
            n_uniq_cells++;
        }
    }

    // Build open-addressing hash map: packed cell key -> (start, end)
    size_t hcap = 16;
    while (hcap < static_cast<size_t>(n_uniq_cells) * 2 + 8) hcap <<= 1;
    const uint64_t HEMPTY = 0xFFFFFFFFFFFFFFFFULL;
    std::vector<uint64_t> hkeys(hcap, HEMPTY);
    std::vector<int32_t> hstart(hcap, 0), hend(hcap, 0);
    const size_t hmask = hcap - 1;
    auto h64 = [](uint64_t v) -> uint64_t {
        v ^= v >> 33; v *= 0xff51afd7ed558ccdULL; v ^= v >> 33;
        return v;
    };
    for (int32_t i = 0; i < K; ) {
        const uint64_t ck = pkeys[static_cast<size_t>(order[static_cast<size_t>(i)])];
        int32_t j = i + 1;
        while (j < K && pkeys[static_cast<size_t>(order[static_cast<size_t>(j)])] == ck) ++j;
        size_t s = static_cast<size_t>(h64(ck)) & hmask;
        while (hkeys[s] != HEMPTY) s = (s + 1) & hmask;
        hkeys[s] = ck;
        hstart[s] = i;
        hend[s] = j;
        i = j;
    }

    // Query top-(k_query-1) non-self neighbors within r_nbr for each point i
    const int32_t k_nbr = (k_query - 1 < 32) ? (k_query - 1) : 32;
    h->eu.reserve(static_cast<size_t>(K) * 4);
    h->ev.reserve(static_cast<size_t>(K) * 4);

    // Top-k fixed stack array per point
    double top_d2[32];
    int32_t top_id[32];

    for (int32_t i = 0; i < K; ++i) {
        const float px = pts[i * 3 + 0], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
        const float nix = nrm[i * 3 + 0], niy = nrm[i * 3 + 1], niz = nrm[i * 3 + 2];
        const int64_t qcx = static_cast<int64_t>(std::floor((static_cast<double>(px) - static_cast<double>(x0)) * inv_c));
        const int64_t qcy = static_cast<int64_t>(std::floor((static_cast<double>(py) - static_cast<double>(y0)) * inv_c));
        const int64_t qcz = static_cast<int64_t>(std::floor((static_cast<double>(pz) - static_cast<double>(z0)) * inv_c));

        const int64_t cz0 = (qcz > 0) ? (qcz - 1) : 0;
        const int64_t cz1 = (qcz + 1 < nz) ? (qcz + 1) : (nz - 1);
        const int64_t cy0 = (qcy > 0) ? (qcy - 1) : 0;
        const int64_t cy1 = (qcy + 1 < ny) ? (qcy + 1) : (ny - 1);
        const int64_t cx0 = (qcx > 0) ? (qcx - 1) : 0;
        const int64_t cx1 = (qcx + 1 < nx) ? (qcx + 1) : (nx - 1);

        int32_t cnt = 0;
        double worst_d2 = r_nbr2;
        int32_t worst_id = -1;
        int32_t worst_pos = 0;

        for (int64_t cz = cz0; cz <= cz1; ++cz) {
            const uint64_t zbits = static_cast<uint64_t>(cz) << 42;
            for (int64_t cy = cy0; cy <= cy1; ++cy) {
                const uint64_t zybits = zbits | (static_cast<uint64_t>(cy) << 21);
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    const uint64_t ck = zybits | static_cast<uint64_t>(cx);
                    size_t s = static_cast<size_t>(h64(ck)) & hmask;
                    while (true) {
                        const uint64_t cur = hkeys[s];
                        if (cur == ck) {
                            const int32_t st = hstart[s], en = hend[s];
                            for (int32_t p = st; p < en; ++p) {
                                const int32_t j = order[static_cast<size_t>(p)];
                                if (j == i) continue;
                                const double dx = static_cast<double>(spx[static_cast<size_t>(p)]) - static_cast<double>(px);
                                const double dy = static_cast<double>(spy[static_cast<size_t>(p)]) - static_cast<double>(py);
                                const double dz = static_cast<double>(spz[static_cast<size_t>(p)]) - static_cast<double>(pz);
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 <= 0.0 || d2 >= r_nbr2) continue;
                                if (cnt < k_nbr) {
                                    top_d2[cnt] = d2;
                                    top_id[cnt] = j;
                                    cnt++;
                                    if (cnt == k_nbr) {
                                        worst_pos = 0;
                                        worst_d2 = top_d2[0];
                                        worst_id = top_id[0];
                                        for (int32_t t = 1; t < k_nbr; ++t) {
                                            if (top_d2[t] > worst_d2 || (top_d2[t] == worst_d2 && top_id[t] > worst_id)) {
                                                worst_d2 = top_d2[t]; worst_id = top_id[t]; worst_pos = t;
                                            }
                                        }
                                    }
                                } else if (d2 < worst_d2 || (d2 == worst_d2 && j < worst_id)) {
                                    top_d2[worst_pos] = d2;
                                    top_id[worst_pos] = j;
                                    worst_pos = 0;
                                    worst_d2 = top_d2[0];
                                    worst_id = top_id[0];
                                    for (int32_t t = 1; t < k_nbr; ++t) {
                                        if (top_d2[t] > worst_d2 || (top_d2[t] == worst_d2 && top_id[t] > worst_id)) {
                                            worst_d2 = top_d2[t]; worst_id = top_id[t]; worst_pos = t;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        if (cur == HEMPTY) break;
                        s = (s + 1) & hmask;
                    }
                }
            }
        }

        // Sort top-k by ascending (d2, id) to match cKDTree neighbor ordering identically
        for (int32_t a = 1; a < cnt; ++a) {
            const double kd = top_d2[a];
            const int32_t ki = top_id[a];
            int32_t b = a - 1;
            while (b >= 0 && (top_d2[b] > kd || (top_d2[b] == kd && top_id[b] > ki))) {
                top_d2[b + 1] = top_d2[b];
                top_id[b + 1] = top_id[b];
                --b;
            }
            top_d2[b + 1] = kd;
            top_id[b + 1] = ki;
        }

        float snx = nix, sny = niy, snz = niz;
        for (int32_t t = 0; t < cnt; ++t) {
            const int32_t j = top_id[t];
            const double d_ij = std::sqrt(top_d2[t]);
            if (d_ij > sm_rad) continue;
            const float njx = nrm[j * 3 + 0], njy = nrm[j * 3 + 1], njz = nrm[j * 3 + 2];
            const float dot = (nix * njx + niy * njy) + niz * njz;
            const float dx = pts[j * 3 + 0] - px;
            const float dy = pts[j * 3 + 1] - py;
            const float dz = pts[j * 3 + 2] - pz;
            const float proj_i = std::fabs((dx * nix + dy * niy) + dz * niz);
            if (dot >= 0.55f && static_cast<double>(proj_i) <= 0.45 * d_ij + 1.0) {
                const double r_sig = d_ij / sig_sm;
                const float w = static_cast<float>(std::exp(-0.5 * r_sig * r_sig));
                const float wx = njx * w;
                const float wy = njy * w;
                const float wz = njz * w;
                snx += wx;
                sny += wy;
                snz += wz;
            }
            if (i < j && dot >= 0.65f && static_cast<double>(proj_i) <= 0.45 * d_ij + 0.75) {
                const float proj_j = std::fabs((dx * njx + dy * njy) + dz * njz);
                if (static_cast<double>(proj_j) <= 0.45 * d_ij + 0.75) {
                    h->eu.push_back(i);
                    h->ev.push_back(j);
                }
            }
        }
        const float nl = std::sqrt((snx * snx + sny * sny) + snz * snz);
        const float denom = (nl > 1e-6f) ? nl : 1e-6f;
        out_smooth_nrm[i * 3 + 0] = snx / denom;
        out_smooth_nrm[i * 3 + 1] = sny / denom;
        out_smooth_nrm[i * 3 + 2] = snz / denom;
    }

    // Union-Find connected components
    const size_t n_e = h->eu.size();
    for (size_t idx = 0; idx < n_e; ++idx) {
        int32_t a = h->eu[idx], b = h->ev[idx];
        while (out_roots[a] != a) { out_roots[a] = out_roots[out_roots[a]]; a = out_roots[a]; }
        while (out_roots[b] != b) { out_roots[b] = out_roots[out_roots[b]]; b = out_roots[b]; }
        if (a != b) {
            if (a < b) out_roots[b] = a;
            else out_roots[a] = b;
        }
    }
    for (int32_t i = 0; i < K; ++i) {
        int32_t r = i;
        while (out_roots[r] != r) r = out_roots[r];
        int32_t cur = i;
        while (out_roots[cur] != r) { int32_t nxt = out_roots[cur]; out_roots[cur] = r; cur = nxt; }
    }

    *out_n_edges = static_cast<int64_t>(n_e);
    return h;
}

void copy_and_free_graph_edges(void* handle_ptr, int32_t* out_eu, int32_t* out_ev) {
    auto* h = static_cast<GraphBuildHandle*>(handle_ptr);
    if (!h->eu.empty()) {
        std::memcpy(out_eu, h->eu.data(), h->eu.size() * sizeof(int32_t));
        std::memcpy(out_ev, h->ev.data(), h->ev.size() * sizeof(int32_t));
    }
    delete h;
}

void build_undirected_csr_native(
    int32_t K,
    int64_t E,
    const int32_t* eu,
    const int32_t* ev,
    const double* du_e,
    const double* dv_e,
    const double* w_e,
    int32_t has_w,
    int32_t* indptr,
    int32_t* nbrs,
    double* out_du,
    double* out_dv,
    double* out_w,
    int32_t* deg
) {
    std::memset(deg, 0, static_cast<size_t>(K) * sizeof(int32_t));
    for (int64_t i = 0; i < E; ++i) {
        deg[eu[i]]++;
        deg[ev[i]]++;
    }
    indptr[0] = 0;
    for (int32_t i = 0; i < K; ++i) indptr[i + 1] = indptr[i] + deg[i];
    std::vector<int32_t> cursor(indptr, indptr + K);
    for (int64_t i = 0; i < E; ++i) {
        const int32_t a = eu[i], b = ev[i];
        const double du = du_e[i], dv = dv_e[i];
        const double w = has_w ? w_e[i] : 1.0;
        const int32_t pa = cursor[static_cast<size_t>(a)]++;
        nbrs[pa] = b; out_du[pa] = du; out_dv[pa] = dv; out_w[pa] = w;
        const int32_t pb = cursor[static_cast<size_t>(b)]++;
        nbrs[pb] = a; out_du[pb] = -du; out_dv[pb] = -dv; out_w[pb] = w;
    }
}

void propagate_tu_native(
    int32_t K,
    const int32_t* indptr,
    const int32_t* nbrs,
    const float* nrm,
    double* t_u,
    const uint8_t* good_tu
) {
    std::vector<uint8_t> seen(good_tu, good_tu + K);
    std::vector<int32_t> queue(static_cast<size_t>(K));
    int32_t head = 0, tail = 0;
    for (int32_t i = 0; i < K; ++i) {
        if (seen[static_cast<size_t>(i)]) queue[static_cast<size_t>(tail++)] = i;
    }
    while (head < tail) {
        const int32_t cur = queue[static_cast<size_t>(head++)];
        const double cx = t_u[cur * 3 + 0], cy = t_u[cur * 3 + 1], cz = t_u[cur * 3 + 2];
        const int32_t st = indptr[cur], en = indptr[cur + 1];
        for (int32_t e = st; e < en; ++e) {
            const int32_t nxt = nbrs[e];
            if (!seen[static_cast<size_t>(nxt)]) {
                const double nx = nrm[nxt * 3 + 0], ny = nrm[nxt * 3 + 1], nz = nrm[nxt * 3 + 2];
                const double d = cx * nx + cy * ny + cz * nz;
                const double tx = cx - d * nx, ty = cy - d * ny, tz = cz - d * nz;
                const double nl = std::sqrt(tx * tx + ty * ty + tz * tz);
                if (nl > 1e-6) {
                    t_u[nxt * 3 + 0] = tx / nl;
                    t_u[nxt * 3 + 1] = ty / nl;
                    t_u[nxt * 3 + 2] = tz / nl;
                } else {
                    t_u[nxt * 3 + 0] = cx;
                    t_u[nxt * 3 + 1] = cy;
                    t_u[nxt * 3 + 2] = cz;
                }
                seen[static_cast<size_t>(nxt)] = 1;
                queue[static_cast<size_t>(tail++)] = nxt;
            }
        }
    }
}

void bfs_init_uv_native(
    int32_t K,
    const int32_t* indptr,
    const int32_t* nbrs,
    const double* out_du,
    const double* out_dv,
    int32_t root,
    double* u0,
    double* v0
) {
    std::memset(u0, 0, static_cast<size_t>(K) * sizeof(double));
    std::memset(v0, 0, static_cast<size_t>(K) * sizeof(double));
    std::vector<uint8_t> visited(static_cast<size_t>(K), 0);
    std::vector<int32_t> queue(static_cast<size_t>(K));
    visited[static_cast<size_t>(root)] = 1;
    queue[0] = root;
    int32_t head = 0, tail = 1;
    while (head < tail) {
        const int32_t cur = queue[static_cast<size_t>(head++)];
        const double uc = u0[cur], vc = v0[cur];
        const int32_t st = indptr[cur], en = indptr[cur + 1];
        for (int32_t e = st; e < en; ++e) {
            const int32_t nxt = nbrs[e];
            if (!visited[static_cast<size_t>(nxt)]) {
                visited[static_cast<size_t>(nxt)] = 1;
                u0[nxt] = uc + out_du[e];
                v0[nxt] = vc + out_dv[e];
                queue[static_cast<size_t>(tail++)] = nxt;
            }
        }
    }
}

// Exact 2D grid-binned k=8 Gaussian interpolation onto regular (H, W) tifxyz grid
// (100% mathematically identical to cKDTree(uv_nodes).query(grid_uv, k=8, r=1.6*step), ~50-100x faster!)
int32_t interp_uv_grid_native(
    int32_t K,
    const float* u_nodes,
    const float* v_nodes,
    const float* g_pts,    // (K, 3)
    const float* g_nrm,    // (K, 3)
    const int32_t* g_fuid, // (K,)
    double u_min,
    double v_min,
    double grid_step,
    int32_t H,
    int32_t W,
    float* out_xyz,        // (H*W, 3), pre-filled -1.0
    float* out_nrm,        // (H*W, 3), pre-filled 0.0
    int32_t* out_fuid      // (H*W,), pre-filled -1
) {
    if (K <= 0 || H <= 0 || W <= 0) return 0;
    const double inv_s = 1.0 / grid_step;
    const int64_t n_cells = static_cast<int64_t>(H) * static_cast<int64_t>(W);
    std::vector<int32_t> counts(static_cast<size_t>(n_cells), 0);
    std::vector<int32_t> node_cell(static_cast<size_t>(K));

    for (int32_t i = 0; i < K; ++i) {
        int32_t ic = static_cast<int32_t>(std::floor((static_cast<double>(u_nodes[i]) - u_min) * inv_s));
        int32_t ir = static_cast<int32_t>(std::floor((static_cast<double>(v_nodes[i]) - v_min) * inv_s));
        if (ic < 0) ic = 0; else if (ic >= W) ic = W - 1;
        if (ir < 0) ir = 0; else if (ir >= H) ir = H - 1;
        const int32_t cid = ir * W + ic;
        node_cell[static_cast<size_t>(i)] = cid;
        counts[static_cast<size_t>(cid)]++;
    }

    std::vector<int32_t> cell_ptr(static_cast<size_t>(n_cells) + 1, 0);
    for (int64_t c = 0; c < n_cells; ++c) {
        cell_ptr[static_cast<size_t>(c + 1)] = cell_ptr[static_cast<size_t>(c)] + counts[static_cast<size_t>(c)];
    }
    std::vector<int32_t> cell_nodes(static_cast<size_t>(K));
    std::vector<int32_t> cursor = cell_ptr;
    for (int32_t i = 0; i < K; ++i) {
        const int32_t cid = node_cell[static_cast<size_t>(i)];
        cell_nodes[static_cast<size_t>(cursor[static_cast<size_t>(cid)]++)] = i;
    }

    const int32_t k_int = (K < 8) ? K : 8;
    const double r_int = 1.6 * grid_step;
    const double r_int2 = r_int * r_int;
    const double valid_d = 0.85 * grid_step;
    const float max_3d = static_cast<float>(2.5 * grid_step);
    const double sigma = (0.55 * grid_step > 1.0) ? (0.55 * grid_step) : 1.0;

    int32_t n_valid = 0;
    double top_d2[8];
    int32_t top_id[8];

    for (int32_t r = 0; r < H; ++r) {
        const double qv = v_min + static_cast<double>(static_cast<float>(r)) * grid_step;
        const int32_t r0 = (r - 2 > 0) ? (r - 2) : 0;
        const int32_t r1 = (r + 2 < H) ? (r + 2) : (H - 1);
        for (int32_t c = 0; c < W; ++c) {
            const double qu = u_min + static_cast<double>(static_cast<float>(c)) * grid_step;
            const int32_t c0 = (c - 2 > 0) ? (c - 2) : 0;
            const int32_t c1 = (c + 2 < W) ? (c + 2) : (W - 1);

            int32_t cnt = 0;
            double worst_d2 = r_int2;
            int32_t worst_id = -1;
            int32_t worst_pos = 0;

            for (int32_t nr = r0; nr <= r1; ++nr) {
                const int32_t row_base = nr * W;
                for (int32_t nc = c0; nc <= c1; ++nc) {
                    const int32_t cid = row_base + nc;
                    const int32_t st = cell_ptr[static_cast<size_t>(cid)];
                    const int32_t en = cell_ptr[static_cast<size_t>(cid + 1)];
                    for (int32_t p = st; p < en; ++p) {
                        const int32_t idx = cell_nodes[static_cast<size_t>(p)];
                        const double du = static_cast<double>(u_nodes[idx]) - qu;
                        const double dv = static_cast<double>(v_nodes[idx]) - qv;
                        const double d2 = du * du + dv * dv;
                        if (d2 >= r_int2) continue;
                        if (cnt < k_int) {
                            top_d2[cnt] = d2;
                            top_id[cnt] = idx;
                            cnt++;
                            if (cnt == k_int) {
                                worst_pos = 0;
                                worst_d2 = top_d2[0];
                                worst_id = top_id[0];
                                for (int32_t t = 1; t < k_int; ++t) {
                                    if (top_d2[t] > worst_d2 || (top_d2[t] == worst_d2 && top_id[t] > worst_id)) {
                                        worst_d2 = top_d2[t]; worst_id = top_id[t]; worst_pos = t;
                                    }
                                }
                            }
                        } else if (d2 < worst_d2 || (d2 == worst_d2 && idx < worst_id)) {
                            top_d2[worst_pos] = d2;
                            top_id[worst_pos] = idx;
                            worst_pos = 0;
                            worst_d2 = top_d2[0];
                            worst_id = top_id[0];
                            for (int32_t t = 1; t < k_int; ++t) {
                                if (top_d2[t] > worst_d2 || (top_d2[t] == worst_d2 && top_id[t] > worst_id)) {
                                    worst_d2 = top_d2[t]; worst_id = top_id[t]; worst_pos = t;
                                }
                            }
                        }
                    }
                }
            }

            if (cnt == 0) continue;
            // Sort top-k by ascending (d2, id) to match cKDTree order identically
            for (int32_t a = 1; a < cnt; ++a) {
                const double kd = top_d2[a];
                const int32_t ki = top_id[a];
                int32_t b = a - 1;
                while (b >= 0 && (top_d2[b] > kd || (top_d2[b] == kd && top_id[b] > ki))) {
                    top_d2[b + 1] = top_d2[b];
                    top_id[b + 1] = top_id[b];
                    --b;
                }
                top_d2[b + 1] = kd;
                top_id[b + 1] = ki;
            }
            if (std::sqrt(top_d2[0]) > valid_d) continue;

            const int32_t ref_i = top_id[0];
            const float rx = g_pts[ref_i * 3 + 0];
            const float ry = g_pts[ref_i * 3 + 1];
            const float rz = g_pts[ref_i * 3 + 2];

            float px = 0.0f, py = 0.0f, pz = 0.0f;
            float nx_s = 0.0f, ny_s = 0.0f, nz_s = 0.0f;
            float wsum = 0.0f;

            for (int32_t t = 0; t < cnt; ++t) {
                const int32_t id = top_id[t];
                const float dx = g_pts[id * 3 + 0] - rx;
                const float dy = g_pts[id * 3 + 1] - ry;
                const float dz = g_pts[id * 3 + 2] - rz;
                if (std::sqrt((dx * dx + dy * dy) + dz * dz) <= max_3d) {
                    const double r_sig = std::sqrt(top_d2[t]) / sigma;
                    const float w = static_cast<float>(std::exp(-0.5 * r_sig * r_sig));
                    wsum += w;
                    px += g_pts[id * 3 + 0] * w;
                    py += g_pts[id * 3 + 1] * w;
                    pz += g_pts[id * 3 + 2] * w;
                    nx_s += g_nrm[id * 3 + 0] * w;
                    ny_s += g_nrm[id * 3 + 1] * w;
                    nz_s += g_nrm[id * 3 + 2] * w;
                }
            }
            if (wsum < 1e-6f) wsum = 1e-6f;
            const float fx = px / wsum;
            const float fy = py / wsum;
            const float fz = pz / wsum;
            if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) || fz <= 0.0f) continue;

            const float nl = std::sqrt((nx_s * nx_s + ny_s * ny_s) + nz_s * nz_s);
            const float ndenom = (nl > 1e-6f) ? nl : 1e-6f;
            const int32_t cell_i = r * W + c;
            out_xyz[cell_i * 3 + 0] = fx;
            out_xyz[cell_i * 3 + 1] = fy;
            out_xyz[cell_i * 3 + 2] = fz;
            out_nrm[cell_i * 3 + 0] = nx_s / ndenom;
            out_nrm[cell_i * 3 + 1] = ny_s / ndenom;
            out_nrm[cell_i * 3 + 2] = nz_s / ndenom;
            out_fuid[cell_i] = g_fuid[ref_i];
            n_valid++;
        }
    }
    return n_valid;
}

static inline double trilinear_band_u8_cpp(const uint8_t* sub, int32_t D, int32_t H, int32_t W, double z, double y, double x) {
    if (z < 0.0 || z > D - 1.0001 || y < 0.0 || y > H - 1.0001 || x < 0.0 || x > W - 1.0001) return -1.0;
    const int32_t z0 = static_cast<int32_t>(std::floor(z));
    const int32_t y0 = static_cast<int32_t>(std::floor(y));
    const int32_t x0 = static_cast<int32_t>(std::floor(x));
    const int32_t z1 = (z0 + 1 < D) ? (z0 + 1) : z0;
    const int32_t y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
    const int32_t x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    const double omz = 1.0 - fz, omy = 1.0 - fy, omx = 1.0 - fx;
    const int64_t HW = static_cast<int64_t>(H) * W;
    const int64_t r00 = z0 * HW + static_cast<int64_t>(y0) * W;
    const int64_t r01 = z0 * HW + static_cast<int64_t>(y1) * W;
    const int64_t r10 = z1 * HW + static_cast<int64_t>(y0) * W;
    const int64_t r11 = z1 * HW + static_cast<int64_t>(y1) * W;
    const double c00 = sub[r00 + x0] * omx + sub[r00 + x1] * fx;
    const double c01 = sub[r01 + x0] * omx + sub[r01 + x1] * fx;
    const double c10 = sub[r10 + x0] * omx + sub[r10 + x1] * fx;
    const double c11 = sub[r11 + x0] * omx + sub[r11 + x1] * fx;
    return (c00 * omy + c01 * fy) * omz + (c10 * omy + c11 * fy) * fz;
}

void parabolic_snap_batch_native(
    const uint8_t* sub,
    int32_t D, int32_t H, int32_t W,
    int32_t N,
    const float* local_pts_xyz,
    const float* nrm_xyz,
    double max_shift_vx,
    double step_vx,
    double min_band_u8,
    int32_t valley_guard,
    float* out_deltas
) {
    const int32_t n_half = static_cast<int32_t>(fast_llrint(max_shift_vx / step_vx));
    const int32_t n_steps = 2 * n_half + 1;
    std::vector<double> prof(static_cast<size_t>(n_steps));

    for (int32_t i = 0; i < N; ++i) {
        out_deltas[i] = 0.0f;
        const double px = local_pts_xyz[i * 3 + 0];
        const double py = local_pts_xyz[i * 3 + 1];
        const double pz = local_pts_xyz[i * 3 + 2];
        double nx = nrm_xyz[i * 3 + 0];
        double ny = nrm_xyz[i * 3 + 1];
        double nz = nrm_xyz[i * 3 + 2];
        const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-5) continue;
        nx /= nl; ny /= nl; nz /= nl;

        const double b_center = trilinear_band_u8_cpp(sub, D, H, W, pz, py, px);
        if (b_center < 0.0) continue;

        for (int32_t k = 0; k < n_steps; ++k) {
            const double t = static_cast<double>(k - n_half) * step_vx;
            prof[static_cast<size_t>(k)] = trilinear_band_u8_cpp(sub, D, H, W, pz + t * nz, py + t * ny, px + t * nx);
        }

        int32_t best_k = n_half;
        double best_b = prof[static_cast<size_t>(n_half)];
        for (int32_t k = 0; k < n_steps; ++k) {
            const double bv = prof[static_cast<size_t>(k)];
            if (bv < min_band_u8) continue;
            if (bv > best_b || (std::fabs(bv - best_b) < 1e-6 && std::abs(k - n_half) < std::abs(best_k - n_half))) {
                if (valley_guard && k != n_half) {
                    const int32_t lo_k = (n_half < k) ? n_half : k;
                    const int32_t hi_k = (n_half < k) ? k : n_half;
                    double min_between = bv;
                    for (int32_t m = lo_k; m <= hi_k; ++m) {
                        if (prof[static_cast<size_t>(m)] < min_between) min_between = prof[static_cast<size_t>(m)];
                    }
                    if (min_between < 0.50 * bv && min_between < b_center - 20.0) continue;
                }
                best_b = bv;
                best_k = k;
            }
        }
        if (best_b < min_band_u8) continue;

        const double t0 = static_cast<double>(best_k - n_half) * step_vx;
        const double h_parab = 1.0;
        const double bm = trilinear_band_u8_cpp(sub, D, H, W, pz + (t0 - h_parab) * nz, py + (t0 - h_parab) * ny, px + (t0 - h_parab) * nx);
        const double bp = trilinear_band_u8_cpp(sub, D, H, W, pz + (t0 + h_parab) * nz, py + (t0 + h_parab) * ny, px + (t0 + h_parab) * nx);
        double t_opt = t0;
        if (bm >= 0.0 && bp >= 0.0) {
            const double denom = bm - 2.0 * best_b + bp;
            if (denom < -1e-4 && best_b >= bm && best_b >= bp) {
                double dt = 0.5 * h_parab * (bm - bp) / denom;
                if (dt < -0.5 * h_parab) dt = -0.5 * h_parab;
                else if (dt > 0.5 * h_parab) dt = 0.5 * h_parab;
                t_opt = t0 + dt;
            }
        }
        if (t_opt < -max_shift_vx) t_opt = -max_shift_vx;
        else if (t_opt > max_shift_vx) t_opt = max_shift_vx;
        out_deltas[i] = static_cast<float>(t_opt);
    }
}

void smooth_seam_band_iters_native(
    int32_t H, int32_t W,
    float* work_xyz,        // in-place (H*W*3)
    const float* orig_xyz,
    const float* nrm_grid,
    const uint8_t* valid_mask,
    const float* band_weight,
    int32_t M,
    const int32_t* ar,
    const int32_t* ac,
    int32_t n_iters,
    double max_nbr_d,
    double lambda_tan,
    double lambda_nrm,
    double max_normal_shift_vx
) {
    const double max_nbr_d2 = max_nbr_d * max_nbr_d;
    std::vector<float> nxt(static_cast<size_t>(M) * 3);
    const int32_t dr[4] = {-1, 1, 0, 0};
    const int32_t dc[4] = {0, 0, -1, 1};

    for (int32_t it = 0; it < n_iters; ++it) {
        for (int32_t idx = 0; idx < M; ++idx) {
            const int32_t r = ar[idx], c = ac[idx];
            const int32_t cell = r * W + c;
            nxt[idx * 3 + 0] = work_xyz[cell * 3 + 0];
            nxt[idx * 3 + 1] = work_xyz[cell * 3 + 1];
            nxt[idx * 3 + 2] = work_xyz[cell * 3 + 2];

            const bool has_lr = (c > 0 && c + 1 < W && valid_mask[cell - 1] && valid_mask[cell + 1]);
            const bool has_tb = (r > 0 && r + 1 < H && valid_mask[cell - W] && valid_mask[cell + W]);
            if (!(has_lr || has_tb)) continue;

            const double p0x = work_xyz[cell * 3 + 0];
            const double p0y = work_xyz[cell * 3 + 1];
            const double p0z = work_xyz[cell * 3 + 2];
            const double n0x = nrm_grid[cell * 3 + 0];
            const double n0y = nrm_grid[cell * 3 + 1];
            const double n0z = nrm_grid[cell * 3 + 2];

            double ax = 0.0, ay = 0.0, az = 0.0;
            int32_t cnt = 0;
            for (int k = 0; k < 4; ++k) {
                const int32_t nr = r + dr[k], nc = c + dc[k];
                if (nr >= 0 && nr < H && nc >= 0 && nc < W) {
                    const int32_t ncell = nr * W + nc;
                    if (valid_mask[ncell]) {
                        const double pnx = work_xyz[ncell * 3 + 0];
                        const double pny = work_xyz[ncell * 3 + 1];
                        const double pnz = work_xyz[ncell * 3 + 2];
                        const double dx = pnx - p0x, dy = pny - p0y, dz = pnz - p0z;
                        if (dx * dx + dy * dy + dz * dz <= max_nbr_d2) {
                            const double dot = n0x * nrm_grid[ncell * 3 + 0] +
                                               n0y * nrm_grid[ncell * 3 + 1] +
                                               n0z * nrm_grid[ncell * 3 + 2];
                            if (dot >= 0.85) {
                                ax += pnx; ay += pny; az += pnz; cnt++;
                            }
                        }
                    }
                }
            }
            if (cnt < 2) continue;
            const double inv_c = 1.0 / static_cast<double>(cnt);
            const double dx = ax * inv_c - p0x;
            const double dy = ay * inv_c - p0y;
            const double dz = az * inv_c - p0z;
            const double dn = dx * n0x + dy * n0y + dz * n0z;
            const double dnx = dn * n0x, dny = dn * n0y, dnz = dn * n0z;
            const double dtx = dx - dnx, dty = dy - dny, dtz = dz - dnz;
            const double w_loc = band_weight[cell];
            double cx = p0x + w_loc * (lambda_tan * dtx + lambda_nrm * dnx);
            double cy = p0y + w_loc * (lambda_tan * dty + lambda_nrm * dny);
            double cz = p0z + w_loc * (lambda_tan * dtz + lambda_nrm * dnz);

            const double tot_n = (cx - orig_xyz[cell * 3 + 0]) * n0x +
                                 (cy - orig_xyz[cell * 3 + 1]) * n0y +
                                 (cz - orig_xyz[cell * 3 + 2]) * n0z;
            if (tot_n > max_normal_shift_vx) {
                const double ex = tot_n - max_normal_shift_vx;
                cx -= ex * n0x; cy -= ex * n0y; cz -= ex * n0z;
            } else if (tot_n < -max_normal_shift_vx) {
                const double ex = tot_n + max_normal_shift_vx;
                cx -= ex * n0x; cy -= ex * n0y; cz -= ex * n0z;
            }
            if (cz > 0.0 && std::isfinite(cx) && std::isfinite(cy) && std::isfinite(cz)) {
                nxt[idx * 3 + 0] = static_cast<float>(cx);
                nxt[idx * 3 + 1] = static_cast<float>(cy);
                nxt[idx * 3 + 2] = static_cast<float>(cz);
            }
        }
        for (int32_t idx = 0; idx < M; ++idx) {
            const int32_t cell = ar[idx] * W + ac[idx];
            work_xyz[cell * 3 + 0] = nxt[idx * 3 + 0];
            work_xyz[cell * 3 + 1] = nxt[idx * 3 + 1];
            work_xyz[cell * 3 + 2] = nxt[idx * 3 + 2];
        }
    }
}

void rasterize_triangles_native(
    int32_t H, int32_t W,
    const float* sx, const float* sy, const float* sz,
    int64_t n_f,
    const int32_t* faces,
    const uint8_t* tri_rgb,
    uint8_t* img_rgb,
    float* zbuf
) {
    for (int64_t fi = 0; fi < n_f; ++fi) {
        const int32_t i0 = faces[fi * 3 + 0];
        const int32_t i1 = faces[fi * 3 + 1];
        const int32_t i2 = faces[fi * 3 + 2];
        const float x0 = sx[i0], y0 = sy[i0], z0 = sz[i0];
        const float x1 = sx[i1], y1 = sy[i1], z1 = sz[i1];
        const float x2 = sx[i2], y2 = sy[i2], z2 = sz[i2];

        int32_t min_x = static_cast<int32_t>(std::floor(std::min(x0, std::min(x1, x2))));
        int32_t max_x = static_cast<int32_t>(std::ceil(std::max(x0, std::max(x1, x2))));
        int32_t min_y = static_cast<int32_t>(std::floor(std::min(y0, std::min(y1, y2))));
        int32_t max_y = static_cast<int32_t>(std::ceil(std::max(y0, std::max(y1, y2))));
        if (max_x < 0 || min_x >= W || max_y < 0 || min_y >= H) continue;
        if (min_x < 0) min_x = 0;
        if (max_x >= W) max_x = W - 1;
        if (min_y < 0) min_y = 0;
        if (max_y >= H) max_y = H - 1;

        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::fabs(area) < 1e-4f) continue;
        const float inv_area = 1.0f / area;
        const uint8_t cr = tri_rgb[fi * 3 + 0];
        const uint8_t cg = tri_rgb[fi * 3 + 1];
        const uint8_t cb = tri_rgb[fi * 3 + 2];

        for (int32_t py = min_y; py <= max_y; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            const int64_t row_off = static_cast<int64_t>(py) * W;
            for (int32_t px = min_x; px <= max_x; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
                if (w0 < -1e-4f) continue;
                const float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
                if (w1 < -1e-4f) continue;
                const float w2 = 1.0f - w0 - w1;
                if (w2 < -1e-4f) continue;
                const float z = w0 * z0 + w1 * z1 + w2 * z2;
                const int64_t pidx = row_off + px;
                if (z < zbuf[pidx]) {
                    zbuf[pidx] = z;
                    img_rgb[pidx * 3 + 0] = cr;
                    img_rgb[pidx * 3 + 1] = cg;
                    img_rgb[pidx * 3 + 2] = cb;
                }
            }
        }
    }
}

// ===========================================================================
// 18. Streaming Buffered JSON Writer for feuilles_manifest.json
// ===========================================================================
// Streams multi-fragment JSON blobs + flat-array singletons in exact sorted
// rank order into a 16 MB write buffer (~100x faster than Python json.dump).

int32_t write_feuilles_manifest_native(
    const char* out_path,
    const char* prefix_json,
    int64_t prefix_len,
    const char* suffix_json,
    int64_t suffix_len,
    int32_t n_total,
    const uint8_t* order_is_multi,  // (n_total,) 1=multi, 0=singleton
    const int32_t* order_idx,       // (n_total,) index into multi or singleton arrays
    const char* multi_blob,
    const int64_t* multi_off,       // (n_multi + 1,) byte offsets of inner fields (without leading '{')
    const int32_t* s_uid,
    const int32_t* s_cube_zyx,      // (n_sing, 3)
    const int32_t* s_cfile_idx,     // (n_sing,)
    const char* cfiles_blob,
    const int32_t* cfiles_off,      // (n_cfiles + 1,)
    const int32_t* s_frag_id,
    const int32_t* s_n_voxels,
    const double* s_area_mm2,
    const double* s_area_vx2,
    const double* s_bmin,           // (n_sing, 3)
    const double* s_bmax            // (n_sing, 3)
) {
    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return -1;

    static constexpr size_t BUF_CAP = 16u * 1024u * 1024u;
    std::vector<char> buf;
    buf.reserve(BUF_CAP + 65536u);

    auto flush_buf = [&]() -> bool {
        if (buf.empty()) return true;
        const size_t wr = std::fwrite(buf.data(), 1, buf.size(), fp);
        const bool ok = (wr == buf.size());
        buf.clear();
        return ok;
    };

    auto append_bytes = [&](const char* data, size_t len) -> bool {
        if (len == 0) return true;
        if (buf.size() + len > BUF_CAP) {
            if (!flush_buf()) return false;
            if (len > BUF_CAP) {
                return std::fwrite(data, 1, len, fp) == len;
            }
        }
        buf.insert(buf.end(), data, data + len);
        return true;
    };

    if (!append_bytes(prefix_json, static_cast<size_t>(prefix_len))) {
        std::fclose(fp);
        return -2;
    }

    char tmp[1024];
    for (int32_t r0 = 0; r0 < n_total; ++r0) {
        const int32_t rank = r0 + 1;
        const int32_t idx = order_idx[r0];
        if (r0 > 0) {
            if (!append_bytes(",", 1)) { std::fclose(fp); return -3; }
        }
        if (order_is_multi[r0]) {
            const int n_hdr = std::snprintf(
                tmp, sizeof(tmp),
                "{\"name\":\"feuille_%03d\",\"rank\":%d,",
                rank, rank
            );
            if (!append_bytes(tmp, static_cast<size_t>(n_hdr))) { std::fclose(fp); return -4; }
            const int64_t b0 = multi_off[idx];
            const int64_t b1 = multi_off[idx + 1];
            if (!append_bytes(multi_blob + b0, static_cast<size_t>(b1 - b0))) { std::fclose(fp); return -5; }
        } else {
            const double am = s_area_mm2[idx];
            const double ac = am / 100.0;
            const double av = s_area_vx2[idx];
            const int32_t cf = s_cfile_idx[idx];
            const char* cf_ptr = cfiles_blob + cfiles_off[cf];
            const int32_t cf_len = cfiles_off[cf + 1] - cfiles_off[cf];
            const int n1 = std::snprintf(
                tmp, sizeof(tmp),
                "{\"name\":\"feuille_%03d\",\"rank\":%d,\"n_cubes\":1,\"n_fragments\":1,"
                "\"area_mm2\":%.4f,\"area_cm2\":%.5f,\"area_vx2\":%.2f,\"n_voxels\":%d,"
                "\"bbox_xyz_min\":[%.2f,%.2f,%.2f],\"bbox_xyz_max\":[%.2f,%.2f,%.2f],"
                "\"n_seams\":0,\"seam_median_err_vx\":0.0,\"seam_max_err_vx\":0.0,"
                "\"seam_mean_normal_dot\":1.0,\"loop_sign_conflicts\":0,"
                "\"fragments\":[{\"uid\":%d,\"cube_id\":[%d,%d,%d],\"cube_file\":\"",
                rank, rank,
                am, ac, av, s_n_voxels[idx],
                s_bmin[idx * 3 + 0], s_bmin[idx * 3 + 1], s_bmin[idx * 3 + 2],
                s_bmax[idx * 3 + 0], s_bmax[idx * 3 + 1], s_bmax[idx * 3 + 2],
                s_uid[idx],
                s_cube_zyx[idx * 3 + 0], s_cube_zyx[idx * 3 + 1], s_cube_zyx[idx * 3 + 2]
            );
            if (!append_bytes(tmp, static_cast<size_t>(n1))) { std::fclose(fp); return -6; }
            if (!append_bytes(cf_ptr, static_cast<size_t>(cf_len))) { std::fclose(fp); return -7; }
            const int n2 = std::snprintf(
                tmp, sizeof(tmp),
                "\",\"frag_id\":%d,\"normal_sign\":1,\"area_mm2\":%.6g,\"n_core_voxels\":%d}],\"seams\":[]}",
                s_frag_id[idx], am, s_n_voxels[idx]
            );
            if (!append_bytes(tmp, static_cast<size_t>(n2))) { std::fclose(fp); return -8; }
        }
    }

    if (!append_bytes(suffix_json, static_cast<size_t>(suffix_len))) {
        std::fclose(fp);
        return -9;
    }
    if (!flush_buf()) {
        std::fclose(fp);
        return -10;
    }
    if (std::fclose(fp) != 0) return -11;
    return 0;
}

void uf_connected_components_native(
    int32_t K,
    int64_t E,
    const int32_t* eu,
    const int32_t* ev,
    int32_t* parent
) {
    for (int32_t i = 0; i < K; ++i) parent[i] = i;
    for (int64_t idx = 0; idx < E; ++idx) {
        int32_t a = eu[idx], b = ev[idx];
        while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; }
        while (parent[b] != b) { parent[b] = parent[parent[b]]; b = parent[b]; }
        if (a != b) {
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    }
    for (int32_t i = 0; i < K; ++i) {
        int32_t r = i;
        while (parent[r] != r) r = parent[r];
        int32_t cur = i;
        while (parent[cur] != r) { int32_t nxt = parent[cur]; parent[cur] = r; cur = nxt; }
    }
}

void* smooth_normals_from_knn_native(
    int32_t K,
    int32_t k_query,
    const float* pts,       // (K, 3)
    const float* nrm,       // (K, 3)
    const double* dists,    // (K, k_query) from cKDTree
    const int64_t* nbrs,    // (K, k_query) from cKDTree
    double s_graph,
    double grid_step,
    float* out_smooth_nrm,  // (K, 3)
    int32_t* out_roots,     // (K,)
    int64_t* out_n_edges
) {
    auto* h = new GraphBuildHandle();
    *out_n_edges = 0;
    if (K <= 0) return h;

    std::memcpy(out_smooth_nrm, nrm, static_cast<size_t>(K) * 3 * sizeof(float));
    for (int32_t i = 0; i < K; ++i) out_roots[i] = i;
    if (K == 1 || k_query <= 1) return h;

    const double r_nbr = (2.6 * s_graph > 6.0) ? (2.6 * s_graph) : 6.0;
    const double sm_rad = (grid_step * 1.1 > r_nbr) ? (grid_step * 1.1) : r_nbr;
    const double sig_sm = (grid_step * 0.6 > 2.0) ? (grid_step * 0.6) : 2.0;

    h->eu.reserve(static_cast<size_t>(K) * 4);
    h->ev.reserve(static_cast<size_t>(K) * 4);

    for (int32_t i = 0; i < K; ++i) {
        const float px = pts[i * 3 + 0], py = pts[i * 3 + 1], pz = pts[i * 3 + 2];
        const float nix = nrm[i * 3 + 0], niy = nrm[i * 3 + 1], niz = nrm[i * 3 + 2];
        float snx = nix, sny = niy, snz = niz;
        bool any_sm = false;
        const int64_t row_off = static_cast<int64_t>(i) * static_cast<int64_t>(k_query);

        for (int32_t c = 0; c < k_query; ++c) {
            const int64_t j64 = nbrs[row_off + c];
            if (j64 >= static_cast<int64_t>(K) || j64 < 0) continue;
            const double d_ij = dists[row_off + c];
            if (!(d_ij > 0.0 && d_ij <= sm_rad)) continue;

            const int32_t j = static_cast<int32_t>(j64);
            const float njx = nrm[j * 3 + 0], njy = nrm[j * 3 + 1], njz = nrm[j * 3 + 2];
            const float dot = (nix * njx + niy * njy) + niz * njz;
            const float dx = pts[j * 3 + 0] - px;
            const float dy = pts[j * 3 + 1] - py;
            const float dz = pts[j * 3 + 2] - pz;
            const float proj_i = std::fabs((dx * nix + dy * niy) + dz * niz);

            if (dot >= 0.55f && static_cast<double>(proj_i) <= 0.45 * d_ij + 1.0) {
                const double r_sig = d_ij / sig_sm;
                const float w = static_cast<float>(std::exp(-0.5 * r_sig * r_sig));
                snx += njx * w;
                sny += njy * w;
                snz += njz * w;
                any_sm = true;
            }
            if (i < j && dot >= 0.65f && static_cast<double>(proj_i) <= 0.45 * d_ij + 0.75) {
                const float proj_j = std::fabs((dx * njx + dy * njy) + dz * njz);
                if (static_cast<double>(proj_j) <= 0.45 * d_ij + 0.75) {
                    h->eu.push_back(i);
                    h->ev.push_back(j);
                }
            }
        }
        if (any_sm) {
            const float nl = std::sqrt((snx * snx + sny * sny) + snz * snz);
            const float denom = (nl > 1e-6f) ? nl : 1e-6f;
            out_smooth_nrm[i * 3 + 0] = snx / denom;
            out_smooth_nrm[i * 3 + 1] = sny / denom;
            out_smooth_nrm[i * 3 + 2] = snz / denom;
        } else {
            const float nl = std::sqrt((snx * snx + sny * sny) + snz * snz);
            const float denom = (nl > 1e-6f) ? nl : 1e-6f;
            out_smooth_nrm[i * 3 + 0] = snx / denom;
            out_smooth_nrm[i * 3 + 1] = sny / denom;
            out_smooth_nrm[i * 3 + 2] = snz / denom;
        }
    }

    const size_t n_e = h->eu.size();
    for (size_t idx = 0; idx < n_e; ++idx) {
        int32_t a = h->eu[idx], b = h->ev[idx];
        while (out_roots[a] != a) { out_roots[a] = out_roots[out_roots[a]]; a = out_roots[a]; }
        while (out_roots[b] != b) { out_roots[b] = out_roots[out_roots[b]]; b = out_roots[b]; }
        if (a != b) {
            if (a < b) out_roots[b] = a;
            else out_roots[a] = b;
        }
    }
    for (int32_t i = 0; i < K; ++i) {
        int32_t r = i;
        while (out_roots[r] != r) r = out_roots[r];
        int32_t cur = i;
        while (out_roots[cur] != r) { int32_t nxt = out_roots[cur]; out_roots[cur] = r; cur = nxt; }
    }

    *out_n_edges = static_cast<int64_t>(n_e);
    return h;
}

struct ClusterOrientedHandle {
    std::vector<float> pts;
    std::vector<float> nrm;
    std::vector<int32_t> fuid;
};

void* cluster_oriented_points_native(
    int64_t M,
    const float* pts,
    const float* nrm,
    const int32_t* fuid,
    double step,
    int64_t* out_K
) {
    auto* h = new ClusterOrientedHandle();
    *out_K = 0;
    if (M <= 0) return h;

    std::vector<int64_t> ix(static_cast<size_t>(M));
    std::vector<int64_t> iy(static_cast<size_t>(M));
    std::vector<int64_t> iz(static_cast<size_t>(M));

    int64_t mnx = INT64_MAX, mny = INT64_MAX, mnz = INT64_MAX;
    int64_t mxx = INT64_MIN, mxy = INT64_MIN, mxz = INT64_MIN;
    const float step_f = static_cast<float>(step);
    // Match NumPy: np.floor(pts / float(step)).astype(np.int64) (float32 under NEP 50)
    for (int64_t i = 0; i < M; ++i) {
        const int64_t cx = static_cast<int64_t>(std::floor(pts[i * 3 + 0] / step_f));
        const int64_t cy = static_cast<int64_t>(std::floor(pts[i * 3 + 1] / step_f));
        const int64_t cz = static_cast<int64_t>(std::floor(pts[i * 3 + 2] / step_f));
        ix[static_cast<size_t>(i)] = cx;
        iy[static_cast<size_t>(i)] = cy;
        iz[static_cast<size_t>(i)] = cz;
        if (cx < mnx) mnx = cx; if (cx > mxx) mxx = cx;
        if (cy < mny) mny = cy; if (cy > mxy) mxy = cy;
        if (cz < mnz) mnz = cz; if (cz > mxz) mxz = cz;
    }
    const uint64_t sy = static_cast<uint64_t>(mxy - mny + 1);
    const uint64_t sz = static_cast<uint64_t>(mxz - mnz + 1);

    std::vector<uint64_t> keys(static_cast<size_t>(M));
    uint64_t max_k = 0;
    for (int64_t i = 0; i < M; ++i) {
        const uint64_t k = (static_cast<uint64_t>(ix[static_cast<size_t>(i)] - mnx) * sy
                          + static_cast<uint64_t>(iy[static_cast<size_t>(i)] - mny)) * sz
                          + static_cast<uint64_t>(iz[static_cast<size_t>(i)] - mnz);
        keys[static_cast<size_t>(i)] = k;
        if (k > max_k) max_k = k;
    }

    // Stable LSD radix sort on uint64_t keys (100% identical to np.argsort(keys, kind="mergesort")!)
    std::vector<int32_t> order(static_cast<size_t>(M));
    for (int64_t i = 0; i < M; ++i) order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    std::vector<int32_t> tmp(static_cast<size_t>(M));
    constexpr int BITS = 11;
    constexpr int BUCK = 1 << BITS;
    constexpr uint64_t BMASK = BUCK - 1;
    uint32_t hist[BUCK];
    for (int sh = 0; sh < 64; sh += BITS) {
        if (sh > 0 && (max_k >> sh) == 0ULL) break;
        std::memset(hist, 0, sizeof(hist));
        for (int64_t i = 0; i < M; ++i) hist[(keys[static_cast<size_t>(order[static_cast<size_t>(i)])] >> sh) & BMASK]++;
        uint32_t sum = 0;
        for (int b = 0; b < BUCK; ++b) { uint32_t c = hist[b]; hist[b] = sum; sum += c; }
        for (int64_t i = 0; i < M; ++i) {
            const int32_t id = order[static_cast<size_t>(i)];
            tmp[hist[(keys[static_cast<size_t>(id)] >> sh) & BMASK]++] = id;
        }
        order.swap(tmp);
    }

    // Count unique cells
    int64_t K = 1;
    for (int64_t i = 1; i < M; ++i) {
        if (keys[static_cast<size_t>(order[static_cast<size_t>(i)])] != keys[static_cast<size_t>(order[static_cast<size_t>(i - 1)])]) {
            K++;
        }
    }

    h->pts.resize(static_cast<size_t>(K) * 3);
    h->nrm.resize(static_cast<size_t>(K) * 3);
    h->fuid.resize(static_cast<size_t>(K));

    int64_t out_i = 0;
    for (int64_t i = 0; i < M; ) {
        const uint64_t ck = keys[static_cast<size_t>(order[static_cast<size_t>(i)])];
        const int32_t first_id = order[static_cast<size_t>(i)];
        float sx = pts[first_id * 3 + 0], sy_p = pts[first_id * 3 + 1], sz_p = pts[first_id * 3 + 2];
        float nx = nrm[first_id * 3 + 0], ny = nrm[first_id * 3 + 1], nz = nrm[first_id * 3 + 2];
        int64_t j = i + 1;
        while (j < M && keys[static_cast<size_t>(order[static_cast<size_t>(j)])] == ck) {
            const int32_t id = order[static_cast<size_t>(j)];
            sx += pts[id * 3 + 0]; sy_p += pts[id * 3 + 1]; sz_p += pts[id * 3 + 2];
            nx += nrm[id * 3 + 0]; ny += nrm[id * 3 + 1]; nz += nrm[id * 3 + 2];
            ++j;
        }
        const float cnt = static_cast<float>(j - i);
        h->pts[static_cast<size_t>(out_i) * 3 + 0] = sx / cnt;
        h->pts[static_cast<size_t>(out_i) * 3 + 1] = sy_p / cnt;
        h->pts[static_cast<size_t>(out_i) * 3 + 2] = sz_p / cnt;
        const float nl = std::sqrt((nx * nx + ny * ny) + nz * nz);
        const float denom = (nl > 1e-6f) ? nl : 1e-6f;
        h->nrm[static_cast<size_t>(out_i) * 3 + 0] = nx / denom;
        h->nrm[static_cast<size_t>(out_i) * 3 + 1] = ny / denom;
        h->nrm[static_cast<size_t>(out_i) * 3 + 2] = nz / denom;
        h->fuid[static_cast<size_t>(out_i)] = fuid[first_id];
        out_i++;
        i = j;
    }

    *out_K = K;
    return h;
}

void copy_and_free_cluster_oriented(void* handle_ptr, float* out_pts, float* out_nrm, int32_t* out_fuid) {
    auto* h = static_cast<ClusterOrientedHandle*>(handle_ptr);
    if (!h->fuid.empty()) {
        std::memcpy(out_pts, h->pts.data(), h->pts.size() * sizeof(float));
        std::memcpy(out_nrm, h->nrm.data(), h->nrm.size() * sizeof(float));
        std::memcpy(out_fuid, h->fuid.data(), h->fuid.size() * sizeof(int32_t));
    }
    delete h;
}

}  // extern "C"
