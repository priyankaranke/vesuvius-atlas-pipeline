// C++17 + OpenMP native accelerator for Stage 1B Seam Embedding Scoring
// (`score_seams_embed.py` + zero-copy `.femb` shard scoring + fast JSON writer).
//
// Strictly preserves O(16)-invariant single-tile scoring semantics while adding:
//   1. Zero-copy FEMB0002 record indexing into flat open-addressing hash map.
//   2. Parallel OpenMP seam scoring per shard with stack-allocated unique-2vx buffers.
//   3. Tangential stride-neighbor tile recovery inside the same shard when the
//      primary canonical tile has < min_valid_pts on either side.
//   4. Fast C++ JSON writer for legacy `seam_embed_scores.json` compatibility.

#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr int32_t HALF_2VX = 64;
static constexpr int32_t HALF_2VX_SQ = HALF_2VX * HALF_2VX;

struct TileView {
    int32_t tz;
    int32_t ty;
    int32_t tx;
    int32_t n_pts;
    uint8_t emb_dim;
    uint8_t dtype_code;  // 0=fp16, 1=int8
    float scale;
    const uint32_t* lin;
    const uint8_t* emb_raw;
};

static inline uint64_t pack_tile_key(int32_t tz, int32_t ty, int32_t tx) {
    // Coords are non-negative integers < 1<<20
    return (static_cast<uint64_t>(static_cast<uint32_t>(tz) & 0x1FFFFFu) << 42) |
           (static_cast<uint64_t>(static_cast<uint32_t>(ty) & 0x1FFFFFu) << 21) |
           static_cast<uint64_t>(static_cast<uint32_t>(tx) & 0x1FFFFFu);
}

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct TileHashMap {
    static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> keys;
    std::vector<int32_t> vals;
    size_t mask = 0;

    void build(const std::vector<TileView>& tiles) {
        size_t cap = 16;
        while (cap < tiles.size() * 2 + 8) cap <<= 1;
        keys.assign(cap, EMPTY);
        vals.assign(cap, -1);
        mask = cap - 1;
        for (int32_t i = 0; i < static_cast<int32_t>(tiles.size()); ++i) {
            const uint64_t k = pack_tile_key(tiles[i].tz, tiles[i].ty, tiles[i].tx);
            size_t slot = static_cast<size_t>(hash64(k)) & mask;
            while (keys[slot] != EMPTY && keys[slot] != k) {
                slot = (slot + 1) & mask;
            }
            keys[slot] = k;
            vals[slot] = i;  // last write wins (matches Python dict overwrite on resume)
        }
    }

    inline int32_t find(int32_t tz, int32_t ty, int32_t tx) const {
        if (tz < 0 || ty < 0 || tx < 0 || keys.empty()) return -1;
        const uint64_t k = pack_tile_key(tz, ty, tx);
        size_t slot = static_cast<size_t>(hash64(k)) & mask;
        while (true) {
            const uint64_t cur = keys[slot];
            if (cur == k) return vals[slot];
            if (cur == EMPTY) return -1;
            slot = (slot + 1) & mask;
        }
    }
};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
}

static inline int32_t canonical_face_origin_cpp(int32_t face_coord, int32_t stride, int32_t tile_size) {
    const double half = static_cast<double>(tile_size / 2);
    const int32_t r = static_cast<int32_t>(std::llrint((static_cast<double>(face_coord) - half) / static_cast<double>(stride)));
    const int32_t o = r * stride;
    return o > 0 ? o : 0;
}

// Gather unique 2-vx linear indices and match against sorted `tile.lin`.
// Returns matched count, fills `matched_pos` (indices into tile arrays) up to `max_out`.
static inline int32_t lookup_tile_matches(
    const TileView& tile,
    const float* pts_xyz,
    int32_t n_pts,
    int32_t* matched_pos,
    int32_t max_out
) {
    if (n_pts <= 0 || tile.n_pts <= 0) return 0;
    const float lx = static_cast<float>(tile.tx);
    const float ly = static_cast<float>(tile.ty);
    const float lz = static_cast<float>(tile.tz);

    // Stack buffer for up to 256 points (typical max is 64)
    uint32_t q_buf[256];
    std::vector<uint32_t> q_vec;
    uint32_t* q = q_buf;
    int32_t q_cap = 256;
    if (n_pts > q_cap) {
        q_vec.resize(static_cast<size_t>(n_pts));
        q = q_vec.data();
    }
    int32_t qn = 0;
    for (int32_t i = 0; i < n_pts; ++i) {
        const int32_t ix = static_cast<int32_t>(std::floor((pts_xyz[i * 3 + 0] - lx) * 0.5f));
        const int32_t iy = static_cast<int32_t>(std::floor((pts_xyz[i * 3 + 1] - ly) * 0.5f));
        const int32_t iz = static_cast<int32_t>(std::floor((pts_xyz[i * 3 + 2] - lz) * 0.5f));
        if (ix >= 0 && ix < HALF_2VX && iy >= 0 && iy < HALF_2VX && iz >= 0 && iz < HALF_2VX) {
            q[qn++] = static_cast<uint32_t>(iz * HALF_2VX_SQ + iy * HALF_2VX + ix);
        }
    }
    if (qn == 0) return 0;
    std::sort(q, q + qn);
    int32_t uniq_n = 0;
    for (int32_t i = 0; i < qn; ++i) {
        if (i == 0 || q[i] != q[i - 1]) {
            q[uniq_n++] = q[i];
        }
    }

    const uint32_t* lin = tile.lin;
    const int32_t K = tile.n_pts;
    int32_t out_n = 0;
    // Galloping/binary search: since q is ascending, advance lo monotonically!
    int32_t lo = 0;
    for (int32_t i = 0; i < uniq_n; ++i) {
        const uint32_t target = q[i];
        if (lo >= K) break;
        if (lin[K - 1] < target) break;
        // Binary search in [lo, K)
        int32_t l = lo, r = K;
        while (l < r) {
            const int32_t m = l + ((r - l) >> 1);
            if (lin[m] < target) l = m + 1;
            else r = m;
        }
        lo = l;
        if (l < K && lin[l] == target) {
            if (out_n < max_out) {
                matched_pos[out_n++] = l;
            }
            lo = l + 1;
        }
    }
    return out_n;
}

static inline void compute_stats_from_tile(
    const TileView& tile,
    const int32_t* pos_a, int32_t na,
    const int32_t* pos_b, int32_t nb,
    double inv_2sig2,
    float* out_dist,
    float* out_prob,
    float* out_sig_a,
    float* out_sig_b
) {
    const int32_t D = static_cast<int32_t>(tile.emb_dim);
    float mu_a[64];
    float mu_b[64];
    for (int32_t d = 0; d < D; ++d) {
        mu_a[d] = 0.0f;
        mu_b[d] = 0.0f;
    }

    const float scale = (tile.dtype_code == 1) ? tile.scale : 1.0f;
    if (tile.dtype_code == 1) {
        const int8_t* emb = reinterpret_cast<const int8_t*>(tile.emb_raw);
        for (int32_t i = 0; i < na; ++i) {
            const int8_t* row = emb + static_cast<size_t>(pos_a[i]) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) mu_a[d] += static_cast<float>(row[d]) * scale;
        }
        for (int32_t i = 0; i < nb; ++i) {
            const int8_t* row = emb + static_cast<size_t>(pos_b[i]) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) mu_b[d] += static_cast<float>(row[d]) * scale;
        }
    } else {
        const uint16_t* emb = reinterpret_cast<const uint16_t*>(tile.emb_raw);
        for (int32_t i = 0; i < na; ++i) {
            const uint16_t* row = emb + static_cast<size_t>(pos_a[i]) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) mu_a[d] += fp16_to_f32(row[d]);
        }
        for (int32_t i = 0; i < nb; ++i) {
            const uint16_t* row = emb + static_cast<size_t>(pos_b[i]) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) mu_b[d] += fp16_to_f32(row[d]);
        }
    }

    const float inv_na = 1.0f / static_cast<float>(na);
    const float inv_nb = 1.0f / static_cast<float>(nb);
    float d2 = 0.0f;
    for (int32_t d = 0; d < D; ++d) {
        mu_a[d] *= inv_na;
        mu_b[d] *= inv_nb;
        const float diff = mu_a[d] - mu_b[d];
        d2 += diff * diff;
    }
    const float dist = std::sqrt(d2);
    const float prob = static_cast<float>(std::exp(-static_cast<double>(dist) * static_cast<double>(dist) * inv_2sig2));

    float sum_sa = 0.0f;
    float sum_sb = 0.0f;
    if (tile.dtype_code == 1) {
        const int8_t* emb = reinterpret_cast<const int8_t*>(tile.emb_raw);
        for (int32_t i = 0; i < na; ++i) {
            const int8_t* row = emb + static_cast<size_t>(pos_a[i]) * static_cast<size_t>(D);
            float s2 = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float df = static_cast<float>(row[d]) * scale - mu_a[d];
                s2 += df * df;
            }
            sum_sa += std::sqrt(s2);
        }
        for (int32_t i = 0; i < nb; ++i) {
            const int8_t* row = emb + static_cast<size_t>(pos_b[i]) * static_cast<size_t>(D);
            float s2 = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float df = static_cast<float>(row[d]) * scale - mu_b[d];
                s2 += df * df;
            }
            sum_sb += std::sqrt(s2);
        }
    } else {
        const uint16_t* emb = reinterpret_cast<const uint16_t*>(tile.emb_raw);
        for (int32_t i = 0; i < na; ++i) {
            const uint16_t* row = emb + static_cast<size_t>(pos_a[i]) * static_cast<size_t>(D);
            float s2 = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float df = fp16_to_f32(row[d]) - mu_a[d];
                s2 += df * df;
            }
            sum_sa += std::sqrt(s2);
        }
        for (int32_t i = 0; i < nb; ++i) {
            const uint16_t* row = emb + static_cast<size_t>(pos_b[i]) * static_cast<size_t>(D);
            float s2 = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                const float df = fp16_to_f32(row[d]) - mu_b[d];
                s2 += df * df;
            }
            sum_sb += std::sqrt(s2);
        }
    }
    *out_dist = dist;
    *out_prob = prob;
    *out_sig_a = sum_sa * inv_na;
    *out_sig_b = sum_sb * inv_nb;
}

}  // namespace

extern "C" {

// Score all seams belonging to one face shard `(axis_zyx, face_coord)` from zero-copy
// decompressed FEMB0002 raw block buffers.
int32_t score_femb_shard_native(
    int32_t n_blocks,
    const uint8_t* const* block_ptrs,
    const uint64_t* block_lens,
    const uint32_t* block_nrecs,
    int32_t axis_zyx,
    int32_t face_coord,
    int32_t stride,
    int32_t tile_size,
    double sigma,
    int32_t min_valid_pts,
    int32_t try_tangential_neighbors,
    int32_t n_seams,
    const int32_t* seam_indices,
    const float* midpoint_xyz,
    const int32_t* pts_a_off,
    const float* pts_a_xyz,
    const int32_t* pts_b_off,
    const float* pts_b_xyz,
    float* out_dist,
    float* out_prob,
    float* out_sig_a,
    float* out_sig_b,
    uint16_t* out_na,
    uint16_t* out_nb,
    uint8_t* out_hit,
    int32_t n_threads
) {
    // 1. Parse all FEMB0002 records across blocks (zero-copy pointers!)
    size_t total_recs = 0;
    for (int32_t b = 0; b < n_blocks; ++b) total_recs += block_nrecs[b];
    std::vector<TileView> tiles;
    tiles.reserve(total_recs);

    // Record header layout: <iiiiiiBBf (30 bytes)
    static constexpr size_t REC_HDR_SIZE = 30;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* raw = block_ptrs[b];
        const uint64_t blen = block_lens[b];
        const uint32_t nrec = block_nrecs[b];
        uint64_t pos = 0;
        for (uint32_t r = 0; r < nrec; ++r) {
            if (pos + REC_HDR_SIZE > blen) break;
            int32_t tz, ty, tx, s0, s1, n_pts;
            uint8_t emb_dim, dtype_code;
            float scale;
            std::memcpy(&tz, raw + pos + 0, 4);
            std::memcpy(&ty, raw + pos + 4, 4);
            std::memcpy(&tx, raw + pos + 8, 4);
            std::memcpy(&s0, raw + pos + 12, 4);
            std::memcpy(&s1, raw + pos + 16, 4);
            std::memcpy(&n_pts, raw + pos + 20, 4);
            emb_dim = raw[pos + 24];
            dtype_code = raw[pos + 25];
            std::memcpy(&scale, raw + pos + 26, 4);
            pos += REC_HDR_SIZE;

            const uint64_t lin_bytes = static_cast<uint64_t>(n_pts) * 4ULL;
            const uint64_t emb_bytes = static_cast<uint64_t>(n_pts) * static_cast<uint64_t>(emb_dim) *
                                       (dtype_code == 1 ? 1ULL : 2ULL);
            if (pos + lin_bytes + emb_bytes > blen) break;

            TileView tv;
            tv.tz = tz;
            tv.ty = ty;
            tv.tx = tx;
            tv.n_pts = n_pts;
            tv.emb_dim = emb_dim;
            tv.dtype_code = dtype_code;
            tv.scale = scale;
            tv.lin = reinterpret_cast<const uint32_t*>(raw + pos);
            tv.emb_raw = raw + pos + lin_bytes;
            tiles.push_back(tv);
            pos += lin_bytes + emb_bytes;
        }
    }

    if (tiles.empty() || n_seams <= 0) return 0;

    TileHashMap tmap;
    tmap.build(tiles);

    const int32_t t_face = canonical_face_origin_cpp(face_coord, stride, tile_size);
    const int32_t tax0 = (axis_zyx == 0) ? 1 : 0;
    const int32_t tax1 = (axis_zyx == 2) ? 1 : 2;
    const double inv_2sig2 = 1.0 / (2.0 * sigma * sigma);
    const float half_tile = static_cast<float>(tile_size) * 0.5f;

    int32_t n_hits = 0;

#ifdef _OPENMP
    const int use_threads = (n_threads > 0) ? n_threads : 1;
#pragma omp parallel for schedule(static) reduction(+:n_hits) num_threads(use_threads) if(use_threads > 1 && n_seams >= 256)
#endif
    for (int32_t idx = 0; idx < n_seams; ++idx) {
        const int32_t si = seam_indices[idx];
        const float mx = midpoint_xyz[si * 3 + 0];
        const float my = midpoint_xyz[si * 3 + 1];
        const float mz = midpoint_xyz[si * 3 + 2];
        const float mid_zyx[3] = {mz, my, mx};

        int32_t t_zyx[3];
        for (int a = 0; a < 3; ++a) {
            if (a == axis_zyx) {
                t_zyx[a] = t_face;
            } else {
                t_zyx[a] = canonical_face_origin_cpp(
                    static_cast<int32_t>(std::llrint(static_cast<double>(mid_zyx[a]))),
                    stride, tile_size
                );
            }
        }

        const int32_t a0 = pts_a_off[si];
        const int32_t a1 = pts_a_off[si + 1];
        const int32_t b0 = pts_b_off[si];
        const int32_t b1 = pts_b_off[si + 1];
        const float* pa = pts_a_xyz + static_cast<size_t>(a0) * 3;
        const float* pb = pts_b_xyz + static_cast<size_t>(b0) * 3;
        const int32_t raw_na = a1 - a0;
        const int32_t raw_nb = b1 - b0;

        int32_t pos_a[256];
        int32_t pos_b[256];
        int32_t best_tid = -1;
        int32_t best_na = 0, best_nb = 0;

        // 1) Try primary canonical tile first (exact match to original FaceEmbedCacheReader!)
        const int32_t primary_tid = tmap.find(t_zyx[0], t_zyx[1], t_zyx[2]);
        if (primary_tid >= 0) {
            const int32_t na = lookup_tile_matches(tiles[primary_tid], pa, raw_na, pos_a, 256);
            const int32_t nb = lookup_tile_matches(tiles[primary_tid], pb, raw_nb, pos_b, 256);
            if (na >= min_valid_pts && nb >= min_valid_pts) {
                best_tid = primary_tid;
                best_na = na;
                best_nb = nb;
            }
        }

        // 2) If primary tile missed (absent or < min_valid_pts on either side), try overlapping
        //    tangential stride neighbors in the SAME shard (same O(16) single-tile guarantee!).
        if (best_tid < 0 && try_tangential_neighbors) {
            struct CandTile {
                float d2;
                int32_t tid;
            };
            CandTile nbrs[8];
            int32_t n_nbrs = 0;
            for (int32_t d0 = -stride; d0 <= stride; d0 += stride) {
                for (int32_t d1 = -stride; d1 <= stride; d1 += stride) {
                    if (d0 == 0 && d1 == 0) continue;
                    int32_t tz = t_zyx[0], ty = t_zyx[1], tx = t_zyx[2];
                    if (tax0 == 0) tz += d0; else if (tax0 == 1) ty += d0; else tx += d0;
                    if (tax1 == 0) tz += d1; else if (tax1 == 1) ty += d1; else tx += d1;
                    const int32_t tid = tmap.find(tz, ty, tx);
                    if (tid >= 0) {
                        const float dz = (static_cast<float>(tz) + half_tile) - mid_zyx[0];
                        const float dy = (static_cast<float>(ty) + half_tile) - mid_zyx[1];
                        const float dx = (static_cast<float>(tx) + half_tile) - mid_zyx[2];
                        nbrs[n_nbrs++] = {dz * dz + dy * dy + dx * dx, tid};
                    }
                }
            }
            // Sort by proximity to midpoint (insertion sort for <=8 items)
            for (int32_t i = 1; i < n_nbrs; ++i) {
                const CandTile key = nbrs[i];
                int32_t j = i - 1;
                while (j >= 0 && nbrs[j].d2 > key.d2) {
                    nbrs[j + 1] = nbrs[j];
                    --j;
                }
                nbrs[j + 1] = key;
            }
            for (int32_t i = 0; i < n_nbrs; ++i) {
                const int32_t tid = nbrs[i].tid;
                const int32_t na = lookup_tile_matches(tiles[tid], pa, raw_na, pos_a, 256);
                if (na < min_valid_pts) continue;
                const int32_t nb = lookup_tile_matches(tiles[tid], pb, raw_nb, pos_b, 256);
                if (nb >= min_valid_pts) {
                    best_tid = tid;
                    best_na = na;
                    best_nb = nb;
                    break;
                }
            }
        }

        if (best_tid >= 0) {
            float dist, prob, sa, sb;
            compute_stats_from_tile(
                tiles[best_tid], pos_a, best_na, pos_b, best_nb, inv_2sig2,
                &dist, &prob, &sa, &sb
            );
            out_dist[si] = dist;
            out_prob[si] = prob;
            out_sig_a[si] = sa;
            out_sig_b[si] = sb;
            out_na[si] = static_cast<uint16_t>(best_na);
            out_nb[si] = static_cast<uint16_t>(best_nb);
            out_hit[si] = 1;
            n_hits += 1;
        }
    }
    return n_hits;
}

// Fast buffered C++ writer for legacy `seam_embed_scores.json` (~30x faster than Python json.dumps).
int32_t write_scores_json_native(
    const char* path,
    const char* header_prefix_json,
    int32_t n,
    const int32_t* u,
    const int32_t* v,
    const int16_t* cube_a,
    const int16_t* cube_b,
    const int32_t* frag_a,
    const int32_t* frag_b,
    const float* embed_dist,
    const float* embed_prob,
    const float* sigma_a,
    const float* sigma_b,
    const uint16_t* n_valid_a,
    const uint16_t* n_valid_b,
    const uint8_t* status_code,
    const uint8_t* source_code
) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return -1;
    std::vector<char> buf(4 * 1024 * 1024);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());

    std::fputs(header_prefix_json, fp);
    char line[512];
    for (int32_t i = 0; i < n; ++i) {
        const int16_t* ca = cube_a + static_cast<size_t>(i) * 3;
        const int16_t* cb = cube_b + static_cast<size_t>(i) * 3;
        const bool is_ok = (status_code[i] == 0) && std::isfinite(embed_dist[i]);
        const char* comma = (i == 0) ? "" : ",";
        const char* src_part = (source_code[i] == 1) ? ",\"source\":\"face_cache\"" : "";
        int len;
        if (is_ok) {
            len = std::snprintf(
                line, sizeof(line),
                "%s\"%d_%d_%d:%d__%d_%d_%d:%d\":{\"embed_dist\":%.6g,\"embed_prob\":%.6g,"
                "\"sigma_a\":%.6g,\"sigma_b\":%.6g,\"n_valid_a\":%u,\"n_valid_b\":%u,"
                "\"status\":\"ok\"%s,\"u\":%d,\"v\":%d}",
                comma,
                ca[0], ca[1], ca[2], frag_a[i],
                cb[0], cb[1], cb[2], frag_b[i],
                static_cast<double>(embed_dist[i]),
                static_cast<double>(embed_prob[i]),
                static_cast<double>(sigma_a[i]),
                static_cast<double>(sigma_b[i]),
                static_cast<unsigned>(n_valid_a[i]),
                static_cast<unsigned>(n_valid_b[i]),
                src_part,
                u[i], v[i]
            );
        } else {
            len = std::snprintf(
                line, sizeof(line),
                "%s\"%d_%d_%d:%d__%d_%d_%d:%d\":{\"embed_dist\":NaN,\"embed_prob\":0.5,"
                "\"sigma_a\":NaN,\"sigma_b\":NaN,\"n_valid_a\":%u,\"n_valid_b\":%u,"
                "\"status\":\"insufficient_points\",\"u\":%d,\"v\":%d}",
                comma,
                ca[0], ca[1], ca[2], frag_a[i],
                cb[0], cb[1], cb[2], frag_b[i],
                static_cast<unsigned>(n_valid_a[i]),
                static_cast<unsigned>(n_valid_b[i]),
                u[i], v[i]
            );
        }
        if (len > 0) {
            std::fwrite(line, 1, static_cast<size_t>(len), fp);
        }
    }
    std::fputs("}}", fp);
    const int rc = std::fclose(fp);
    return (rc == 0) ? 0 : -1;
}

}  // extern "C"
