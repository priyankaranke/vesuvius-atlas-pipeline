// Bit-identical C++17 + OpenMP native accelerator for Track C Stage 2 v3.1
// (extract_fragments.py, stitch_raccords.py, export_and_render.py).
//
// Strictly preserves v3.1 algorithm semantics, floating-point precision,
// deterministic tie-breaking, and canonical ID ordering.

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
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

// Fast open-addressing int32 hash set (empty sentinel = -1, tombstone = -2).
// Exact mathematical set semantics with zero per-node heap allocations.
struct FlatIntSet {
    std::vector<int32_t> keys;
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
        for (int32_t k : keys) {
            if (k >= 0) {
                size_t idx = hash32(static_cast<uint32_t>(k)) & mask;
                while (nkeys[idx] != -1) {
                    idx = (idx + 1) & mask;
                }
                nkeys[idx] = k;
            }
        }
        keys.swap(nkeys);
        tombs = 0;
    }

    inline bool contains(int32_t k) const {
        if (count == 0) return false;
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
    const int64_t q2z = ((off_z + zj) >> 1) - sz0;
    const int64_t q2y = ((off_y + yj) >> 1) - sy0;
    const int64_t q2x = ((off_x + xj) >> 1) - sx0;
    const int64_t dz2 = q2z - p2z;
    const int64_t dy2 = q2y - p2y;
    const int64_t dx2 = q2x - p2x;
    if (dz2 == 0 && dy2 == 0 && dx2 == 0) return 1.0;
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

static inline bool occ_bit_test(
    const uint64_t* __restrict__ occ_bits,
    int64_t H, int64_t W_words,
    int64_t z, int64_t y, int64_t x
) {
    const uint64_t word = occ_bits[(z * H + y) * W_words + (x >> 6)];
    return ((word >> (x & 63)) & 1ULL) != 0ULL;
}

// Internal C++ conflict-aware Union-Find (exact parity with Python _conflict_aware_uf).
static void conflict_aware_uf_impl(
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
    int32_t* out_n_comps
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

    std::vector<int32_t> order(static_cast<size_t>(n_edges));
    std::iota(order.begin(), order.end(), 0);
    // Exact match to np.argsort(-ew, kind="mergesort")
    std::stable_sort(order.begin(), order.end(), [ew](int32_t a, int32_t b) {
        return (-ew[a]) < (-ew[b]);
    });

    std::vector<int32_t> parent(static_cast<size_t>(n_nodes));
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int32_t> sz(static_cast<size_t>(n_nodes), 1);
    std::vector<uint8_t> par(static_cast<size_t>(n_nodes), 0);

    std::vector<FlatIntSet> conflicts;
    if (n_conf > 0) {
        conflicts.resize(static_cast<size_t>(n_nodes));
        for (int64_t i = 0; i < n_conf; ++i) {
            int32_t u = cu[i];
            int32_t v = cv[i];
            if (u == v) continue;
            conflicts[u].insert(v);
            conflicts[v].insert(u);
        }
    }

    const bool has_conf = (n_conf > 0);
    for (int64_t idx = 0; idx < n_edges; ++idx) {
        const int32_t e = order[idx];
        const int32_t u = eu[e];
        const int32_t v = ev[e];
        int32_t ru, rv;
        uint8_t pu, pv;
        uf_find_parity(parent.data(), par.data(), u, ru, pu);
        uf_find_parity(parent.data(), par.data(), v, rv, pv);
        if (ru == rv) continue;
        if (has_conf && conflicts[ru].contains(rv)) continue;

        const uint8_t eflip = (edot != nullptr && edot[e] < 0.0f) ? 1 : 0;
        const uint8_t rel = pu ^ pv ^ eflip;
        if (sz[ru] < sz[rv]) {
            std::swap(ru, rv);
        }
        parent[rv] = ru;
        par[rv] = rel;
        sz[ru] += sz[rv];

        if (has_conf && !conflicts[rv].empty()) {
            FlatIntSet& cv_set = conflicts[rv];
            FlatIntSet& cu_set = conflicts[ru];
            for (int32_t w : cv_set.keys) {
                if (w < 0) continue;
                int32_t rw;
                uint8_t pw;
                uf_find_parity(parent.data(), par.data(), w, rw, pw);
                if (rw != ru) {
                    cu_set.insert(rw);
                    FlatIntSet& cw_set = conflicts[rw];
                    if (!cw_set.empty()) {
                        cw_set.erase(rv);
                        cw_set.insert(ru);
                    }
                }
            }
            cv_set.clear();
        }
    }

    std::vector<int32_t> root_map(static_cast<size_t>(n_nodes), -1);
    int32_t next_id = 0;
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t r;
        uint8_t p;
        uf_find_parity(parent.data(), par.data(), i, r, p);
        int32_t lid = root_map[r];
        if (lid < 0) {
            lid = next_id++;
            root_map[r] = lid;
        }
        out_labels[i] = lid;
        out_par[i] = p;
    }
    *out_n_comps = next_id;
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
                const int8_t d_i8 = static_cast<int8_t>(std::llrint(d * 250.0));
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
                    const int64_t cx = static_cast<int64_t>(std::llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx)));
                    const int64_t cy = static_cast<int64_t>(std::llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny)));
                    const int64_t cz = static_cast<int64_t>(std::llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz)));
                    if (cx != prev_cx || cy != prev_cy || cz != prev_cz) {
                        prev_cx = cx; prev_cy = cy; prev_cz = cz;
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
                                    if (!occ_row_has_any_3(occ_z + yy * W_words, x_lo, x_hi)) {
                                        continue;
                                    }
                                    const int32_t* rid_zy = rid_z + yy * W;
                                    for (int64_t xx = x_lo; xx <= x_hi; ++xx) {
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

    // Single O(N) pass collecting ONLY flagged patch members in ascending i order
    std::vector<int32_t> slot_cnt(static_cast<size_t>(n_flagged), 0);
    for (int64_t i = 0; i < N; ++i) {
        const int32_t p = patch_id[i];
        if (p >= 0 && p < cur_n_patches) {
            const int32_t s = pid_to_slot[static_cast<size_t>(p)];
            if (s >= 0) slot_cnt[static_cast<size_t>(s)]++;
        }
    }
    std::vector<int64_t> slot_off(static_cast<size_t>(n_flagged + 1), 0);
    for (int32_t s = 0; s < n_flagged; ++s) {
        slot_off[static_cast<size_t>(s + 1)] = slot_off[static_cast<size_t>(s)] + slot_cnt[static_cast<size_t>(s)];
    }
    std::vector<int32_t> all_members(static_cast<size_t>(slot_off[static_cast<size_t>(n_flagged)]));
    {
        std::vector<int64_t> cur(slot_off.begin(), slot_off.begin() + n_flagged);
        for (int64_t i = 0; i < N; ++i) {
            const int32_t p = patch_id[i];
            if (p >= 0 && p < cur_n_patches) {
                const int32_t s = pid_to_slot[static_cast<size_t>(p)];
                if (s >= 0) {
                    all_members[static_cast<size_t>(cur[static_cast<size_t>(s)]++)] = static_cast<int32_t>(i);
                }
            }
        }
    }

    const bool has_aff = (aC > 0);
    const double lat_max2 = lat_max * lat_max;
    const int nt = get_num_threads_clamped(n_threads);

    std::vector<std::vector<int32_t>> sub_labels_all(static_cast<size_t>(n_flagged));
    std::vector<int32_t> n_sub_all(static_cast<size_t>(n_flagged), 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int32_t s = 0; s < n_flagged; ++s) {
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
        std::vector<int32_t> local_grid(static_cast<size_t>(bd) * static_cast<size_t>(bhw), -1);
        for (int32_t li = 0; li < M; ++li) {
            const int32_t gi = members[li];
            const int64_t lz = zyx[gi * 3 + 0] - zmin;
            const int64_t ly = zyx[gi * 3 + 1] - ymin;
            const int64_t lx = zyx[gi * 3 + 2] - xmin;
            local_grid[static_cast<size_t>(lz * bhw + ly * bw + lx)] = li;
        }

        std::vector<float> vox_smooth(static_cast<size_t>(M), 0.0f);
        std::vector<int32_t> eu;
        std::vector<int32_t> ev;
        std::vector<float> ew;
        eu.reserve(static_cast<size_t>(M) * 6);
        ev.reserve(static_cast<size_t>(M) * 6);
        ew.reserve(static_cast<size_t>(M) * 6);

        for (int32_t li = 0; li < M; ++li) {
            const int32_t gi = members[li];
            const int32_t zi = zyx[gi * 3 + 0] - zmin;
            const int32_t yi = zyx[gi * 3 + 1] - ymin;
            const int32_t xi = zyx[gi * 3 + 2] - xmin;
            const float pxi = pos_xyz[gi * 3 + 0];
            const float pyi = pos_xyz[gi * 3 + 1];
            const float pzi = pos_xyz[gi * 3 + 2];
            const float nxi = nrm_xyz[gi * 3 + 0];
            const float nyi = nrm_xyz[gi * 3 + 1];
            const float nzi = nrm_xyz[gi * 3 + 2];
            const double bi = static_cast<double>(bval[gi]) / 255.0;

            double s_acc = 0.0;
            int32_t s_cnt = 0;
            for (int k = 0; k < 13; ++k) {
                const int32_t zj = zi + OFFSETS_13[k][0];
                const int32_t yj = yi + OFFSETS_13[k][1];
                const int32_t xj = xi + OFFSETS_13[k][2];
                if (zj < 0 || zj >= bd || yj < 0 || yj >= bh || xj < 0 || xj >= bw) continue;
                const int32_t lj = local_grid[static_cast<size_t>(zj * bhw + yj * bw + xj)];
                if (lj < 0) continue;
                const int32_t gj = members[lj];

                double a_emb = 1.0;
                if (has_aff) {
                    a_emb = lookup_edge_affinity(
                        aff_u8, aC, aD, aH, aW, lut_ch, lut_src,
                        off_z, off_y, off_x, sz0, sy0, sx0,
                        zyx[gi * 3 + 0], zyx[gi * 3 + 1], zyx[gi * 3 + 2],
                        zyx[gj * 3 + 0], zyx[gj * 3 + 1], zyx[gj * 3 + 2]
                    );
                    if (a_emb < aff_min_cc) continue;
                }
                const float nxj = nrm_xyz[gj * 3 + 0];
                const float nyj = nrm_xyz[gj * 3 + 1];
                const float nzj = nrm_xyz[gj * 3 + 2];
                const float dot_f = std::fabs(nxi * nxj + nyi * nyj + nzi * nzj);
                if (static_cast<double>(dot_f) < cos_thr) continue;
                const float dx = pos_xyz[gj * 3 + 0] - pxi;
                const float dy = pos_xyz[gj * 3 + 1] - pyi;
                const float dz = pos_xyz[gj * 3 + 2] - pzi;
                const float pi_f = std::fabs(dx * nxi + dy * nyi + dz * nzi);
                const float pj_f = std::fabs(dx * nxj + dy * nyj + dz * nzj);
                if (static_cast<double>(pi_f) > coplanar_thr || static_cast<double>(pj_f) > coplanar_thr) continue;

                const double bj = static_cast<double>(bval[gj]) / 255.0;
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
        std::vector<int32_t> cu;
        std::vector<int32_t> cv;
        cu.reserve(static_cast<size_t>(M) * 2);
        cv.reserve(static_cast<size_t>(M) * 2);

        for (int32_t li = 0; li < M; ++li) {
            const int32_t gi = members[li];
            const float px = pos_xyz[gi * 3 + 0];
            const float py = pos_xyz[gi * 3 + 1];
            const float pz = pos_xyz[gi * 3 + 2];
            const float nx = nrm_xyz[gi * 3 + 0];
            const float ny = nrm_xyz[gi * 3 + 1];
            const float nz = nrm_xyz[gi * 3 + 2];

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                double t = t_min;
                int32_t last_hit = -1;
                while (t <= t_max + 0.01) {
                    const int32_t cx = static_cast<int32_t>(std::llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx))) - xmin;
                    const int32_t cy = static_cast<int32_t>(std::llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny))) - ymin;
                    const int32_t cz = static_cast<int32_t>(std::llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz))) - zmin;
                    int32_t hit_here = -1;
                    for (int dz = -1; dz <= 1 && hit_here < 0; ++dz) {
                        const int32_t zz = cz + dz;
                        if (zz < 0 || zz >= bd) continue;
                        for (int dy = -1; dy <= 1 && hit_here < 0; ++dy) {
                            const int32_t yy = cy + dy;
                            if (yy < 0 || yy >= bh) continue;
                            const int32_t* row = local_grid.data() + zz * bhw + yy * bw;
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int32_t xx = cx + dx;
                                if (xx < 0 || xx >= bw) continue;
                                const int32_t lj = row[xx];
                                if (lj < 0 || lj == li || lj == last_hit) continue;
                                const int32_t gj = members[lj];
                                const float dot = std::fabs(
                                    nx * nrm_xyz[gj * 3 + 0]
                                    + ny * nrm_xyz[gj * 3 + 1]
                                    + nz * nrm_xyz[gj * 3 + 2]
                                );
                                if (static_cast<double>(dot) < 0.70) continue;
                                const float vx = pos_xyz[gj * 3 + 0] - px;
                                const float vy = pos_xyz[gj * 3 + 1] - py;
                                const float vz = pos_xyz[gj * 3 + 2] - pz;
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
                    if (hit_here >= 0) {
                        last_hit = hit_here;
                        cu.push_back(li);
                        cv.push_back(hit_here);
                    }
                    t += 0.75;
                }
            }
        }

        if (cu.empty() || eu.empty()) {
            n_sub_all[static_cast<size_t>(s)] = 1;
            continue;
        }

        std::vector<float> edot(n_e);
        for (size_t e = 0; e < n_e; ++e) {
            const int32_t gu = members[eu[e]];
            const int32_t gv = members[ev[e]];
            edot[e] = nrm_xyz[gu * 3 + 0] * nrm_xyz[gv * 3 + 0]
                    + nrm_xyz[gu * 3 + 1] * nrm_xyz[gv * 3 + 1]
                    + nrm_xyz[gu * 3 + 2] * nrm_xyz[gv * 3 + 2];
        }

        auto& lbls = sub_labels_all[static_cast<size_t>(s)];
        lbls.resize(static_cast<size_t>(M));
        std::vector<uint8_t> pars(static_cast<size_t>(M));
        int32_t n_sub = 1;
        conflict_aware_uf_impl(
            M, eu.data(), ev.data(), ew.data(), static_cast<int64_t>(n_e),
            cu.data(), cv.data(), static_cast<int64_t>(cu.size()),
            edot.data(), lbls.data(), pars.data(), &n_sub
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

    std::vector<std::vector<int64_t>> tl_keys(static_cast<size_t>(nt));

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        auto& out_k = tl_keys[static_cast<size_t>(tid)];
        out_k.reserve(static_cast<size_t>(n_samples / nt + 256));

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

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                int64_t prev_cx = -999999, prev_cy = -999999, prev_cz = -999999;
                double t = t_min;
                int32_t hit_pb = -1;
                while (t <= t_max + 0.01 && hit_pb < 0) {
                    const int64_t cx = static_cast<int64_t>(std::llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx)));
                    const int64_t cy = static_cast<int64_t>(std::llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny)));
                    const int64_t cz = static_cast<int64_t>(std::llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz)));
                    if ((cx != prev_cx || cy != prev_cy || cz != prev_cz) &&
                        0 <= cz && cz < D && 0 <= cy && cy < H && 0 <= cx && cx < W) {
                        prev_cx = cx; prev_cy = cy; prev_cz = cz;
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
                                if (!occ_row_has_any_3(occ_z + yy * W_words, x_lo, x_hi)) {
                                    continue;
                                }
                                const int32_t* rid_zy = rid_z + yy * W;
                                for (int64_t xx = x_lo; xx <= x_hi; ++xx) {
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
                    t += 0.85;
                }
                if (hit_pb >= 0) {
                    const int32_t a = (pa < hit_pb) ? pa : hit_pb;
                    const int32_t b = (pa < hit_pb) ? hit_pb : pa;
                    out_k.push_back(static_cast<int64_t>(a) * np64 + static_cast<int64_t>(b));
                }
            }
        }
    }

    size_t total_k = 0;
    for (const auto& v : tl_keys) total_k += v.size();
    if (total_k == 0) {
        *out_n_uniq = 0;
        return handle;
    }

    std::vector<int64_t> all_k;
    all_k.reserve(total_k);
    for (auto& v : tl_keys) {
        all_k.insert(all_k.end(), v.begin(), v.end());
        std::vector<int64_t>().swap(v);
    }
    std::sort(all_k.begin(), all_k.end());

    size_t n_uniq = 0;
    for (size_t i = 0; i < all_k.size(); ) {
        size_t j = i + 1;
        const int64_t k = all_k[i];
        while (j < all_k.size() && all_k[j] == k) j++;
        handle->cu.push_back(static_cast<int32_t>(k / np64));
        handle->cv.push_back(static_cast<int32_t>(k % np64));
        handle->counts.push_back(static_cast<int64_t>(j - i));
        n_uniq++;
        i = j;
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
                for (int32_t k : oc_conf.keys) {
                    if (k >= 0) dst_conf.insert(k);
                }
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

    static constexpr int STENCIL7[7][3] = {
        {0, 0, 0},
        {1, 0, 0},
        {-1, 0, 0},
        {0, 1, 0},
        {0, -1, 0},
        {0, 0, 1},
        {0, 0, -1},
    };

    const bool use_sparse = (n_frags > 256);
    std::vector<std::vector<int32_t>> tl_hits;
    std::vector<std::vector<uint64_t>> tl_pairs;
    if (use_sparse) {
        tl_pairs.resize(static_cast<size_t>(nt));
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
        auto* lp = use_sparse ? &tl_pairs[static_cast<size_t>(tid)] : nullptr;
        if (lp) lp->reserve(32768);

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

            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const double sign = (s_idx == 0) ? -1.0 : 1.0;
                double t = t_min;
                while (t <= t_max + 0.01) {
                    const int64_t cx = static_cast<int64_t>(std::llrint(static_cast<double>(px) + sign * t * static_cast<double>(nx)));
                    const int64_t cy = static_cast<int64_t>(std::llrint(static_cast<double>(py) + sign * t * static_cast<double>(ny)));
                    const int64_t cz = static_cast<int64_t>(std::llrint(static_cast<double>(pz) + sign * t * static_cast<double>(nz)));
                    if (0 <= cz && cz < D && 0 <= cy && cy < H && 0 <= cx && cx < W) {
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
                                    lp->push_back((static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b));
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
            for (uint64_t pk : tl_pairs[static_cast<size_t>(t)]) {
                const size_t a = static_cast<size_t>(pk >> 32);
                const size_t b = static_cast<size_t>(pk & 0xFFFFFFFFULL);
                out_hits[a * n_frags + b]++;
                out_hits[b * n_frags + a]++;
            }
        }
    } else {
        for (int t = 0; t < nt; ++t) {
            const auto& lh = tl_hits[static_cast<size_t>(t)];
            for (size_t idx = 0; idx < mat_sz; ++idx) {
                out_hits[idx] += lh[idx];
            }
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
        long bv_r = std::llrint(bv_mean);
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

}  // extern "C"
