// main+0x2183410 (1.9.0) in host code: the score of one step of a road against every road of the course.
//
// Why: between two races of a Grand Prix one job (main+0xce0c0) scores the course's roads against each other on one
// worker while the main thread and the others wait: 155 of the 168 ms the main thread waited in a 175.7 ms frame on the
// PS5 (27/12/2026). For each road, cut in up to ~24 pieces, the game takes the distance from the step to the piece, and
// for one within 4000 units  +-dot(directions) * powf(1 - d / 4000, 1.5) - max(0, 1 - expf(4000 - d)),  keeping the
// largest of each sign. It calls powf and expf twice with the same arguments.
//
// What is left out changes no bit of the result (tests/runtime/test_road_score.py compares it with the lifted code):
// - expf: d <= 4000 there, so its argument is >= +-0, its value >= 1, and the term is always the -0.0 the game selects.
// - A road or piece whose bounding box is farther than the test's limit: rounding can only move the game's own
//   distance by a few ulps of the coordinates, and ROAD_SLACK is more than ten times that. Only for coordinates under
//   ROAD_BIG, where nothing overflows; any other (NaN and infinity too) takes the plain path.
// - The distance and powf of a piece that cannot raise its sign's largest once a sign is positive: the result is then
//   that sign's largest, or the difference of two positive ones, and a value <= 0 of the other sign is never read.
//
// Each operation is the game's (fmadd as one rounding), so the compiler may not contract any other.
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <string.h>

#include "road_score.h"

#define ROAD_NODE_POS 0xc      // node: x, y, z
#define ROAD_NODE_REV 0x14a    // node 0: 1 when the road runs from its last node to its first
#define ROAD_BIG 1e6f
#define ROAD_SLACK(big) (1.0f + 1e-5f * (big))

#define MADD(a, b, c) __builtin_fmaf(a, b, c)   // fmadd: a * b + c, rounded once

static inline uint64_t rd64(uint64_t a) { return *(const uint64_t *)(uintptr_t)a; }
static inline uint32_t rd32(uint64_t a) { return *(const uint32_t *)(uintptr_t)a; }
static inline uint8_t rd8(uint64_t a) { return *(const uint8_t *)(uintptr_t)a; }

// fcmp x, 1; fcsel gt; fcmp x, 0; fcsel mi
static inline float clamp01(float x) {
    float t = x > 1.0f ? 1.0f : x;
    return x < 0.0f ? 0.0f : t;
}

// main+0x762ab0: the square of the distance between segments a and b (x2 and x3 are 0 at both calls)
static float segment_dist2(const float a[6], const float b[6]) {
    const float eps = 0x1p-23f;
    float ux = a[3] - a[0], uy = a[4] - a[1], uz = a[5] - a[2];
    float vx = b[3] - b[0], vy = b[4] - b[1], vz = b[5] - b[2];
    float rx = a[0] - b[0], ry = a[1] - b[1], rz = a[2] - b[2];
    float uu = uy * uy, vr = ry * vy, vv;
    uu = MADD(ux, ux, uu);
    vr = MADD(vx, rx, vr);
    uu = MADD(uz, uz, uu);
    vv = vy * vy;
    vr = MADD(vz, rz, vr);
    vv = MADD(vx, vx, vv);
    vv = MADD(vz, vz, vv);
    float s, t, dx, dy, dz;
    if (fabsf(uu) <= eps) {
        if (fabsf(vv) <= eps) {
            dx = rx, dy = ry, dz = rz;
            goto done;
        }
        s = 0.0f, t = clamp01(vr / vv);
    } else {
        float ur = ry * uy;
        ur = MADD(ux, rx, ur);
        ur = MADD(uz, rz, ur);
        int first = fabsf(vv) <= eps;   // v is a point, or its nearest point is its start
        s = t = 0.0f;
        if (!first) {
            float uv = uy * vy;
            uv = MADD(ux, vx, uv);
            uv = MADD(uz, vz, uv);
            float den = MADD(uu, vv, -(uv * uv)), p = 0.0f;
            if (!(fabsf(den) <= eps)) p = clamp01(MADD(uv, vr, -(ur * vv)) / den);
            float q = MADD(uv, p, vr);
            if (q < 0.0f) first = 1;
            else if (q > vv) s = clamp01((uv - ur) / uu), t = 1.0f;
            else s = p, t = q / vv;
        }
        if (first) s = clamp01(-ur / uu), t = 0.0f;
    }
    dx = (a[0] + ux * s) - (b[0] + vx * t);
    dy = (a[1] + uy * s) - (b[1] + vy * t);
    dz = (a[2] + uz * s) - (b[2] + vz * t);
done:;
    float d = dy * dy;
    d = MADD(dx, dx, d);
    return MADD(dz, dz, d);
}

// main+0x7eeaa0: v to length 1; its length
static float normalize(float v[3]) {
    float x = v[0], y = v[1], z = v[2];
    float n = sqrtf(MADD(z, z, MADD(x, x, y * y)));
    if (n <= 0x1.99999ap-44f) {
        v[0] = v[1] = v[2] = 0.0f;
        return 0.0f;
    }
    float back = 1.0f;
    int inf = n == INFINITY;
    if (inf) {
        x *= 0x1.279a76p-65f, y *= 0x1.279a76p-65f, z *= 0x1.279a76p-65f;
        n = sqrtf(MADD(z, z, MADD(x, x, y * y)));
        back = 0x1.bb67acp+64f;
    }
    float inv = 1.0f / n;
    v[0] = x * inv, v[1] = y * inv, v[2] = z * inv;
    return inf ? n * back : n;
}

typedef struct { float lo[3], hi[3], big; } Box;

static inline float minf(float a, float b) { return a < b ? a : b; }
static inline float maxf(float a, float b) { return a > b ? a : b; }

static inline Box box_of(const float s[6]) {
    Box b;
    b.big = 0.0f;
    for (int k = 0; k < 3; k++) {
        b.lo[k] = minf(s[k], s[k + 3]), b.hi[k] = maxf(s[k], s[k + 3]);
        b.big = maxf(b.big, maxf(fabsf(s[k]), fabsf(s[k + 3])));
    }
    return b;
}

static inline int bounded(const float s[6]) {   // false for NaN
    int ok = 1;
    for (int k = 0; k < 6; k++) ok &= fabsf(s[k]) < ROAD_BIG;
    return ok;
}

static inline float box_dist2(const Box *a, const Box *b) {
    float d = 0.0f;
    for (int k = 0; k < 3; k++) {
        float g = maxf(maxf(a->lo[k] - b->hi[k], b->lo[k] - a->hi[k]), 0.0f);
        d += g * g;
    }
    return d;
}

static inline int farther(const Box *a, const Box *b, float d2, float limit) {
    float l = limit + ROAD_SLACK(maxf(a->big, b->big));
    return d2 > l * l;
}

static inline void node_pos(uint64_t node, float p[3]) { memcpy(p, (const void *)(uintptr_t)(node + ROAD_NODE_POS), 12); }

// Once a sign's largest is positive, the other's values <= 0 are never read: only a rise of dot's own sign matters.
// p is at least the game's powf for this piece.
static inline int cannot_raise(float dot, float p, float along, float against) {
    if (!(along > 0.0f || against > 0.0f)) return 0;
    if (dot > 0.0f) return dot * p <= along;
    if (dot < 0.0f) return -dot * p <= against;
    return dot == 0.0f;
}

float road_score(const float a[6], uint64_t list, float (*pow15)(void *ctx, float t), void *ctx, int mode) {
    float dir[3] = {a[3] - a[0], a[4] - a[1], a[5] - a[2]};
    float length = normalize(dir);
    float along = -0x1.bc16d6p+59f, against = along;   // the largest with and against the road
    int cut = mode && bounded(a);
    Box step = box_of(a);
    int32_t roads = (int32_t)rd32(list + 0x10);
    uint64_t table = roads ? rd64(list + 0x18) : 0;
    for (int64_t r = 0; r < roads; r++) {
        uint64_t road = rd64(table + 8 * (uint64_t)r);
        int32_t n = (int32_t)rd32(road + 0x10);
        if (rd8(road + 0x2a) != 1 || n < 2) continue;
        uint64_t nodes = rd64(road + 0x18), head = rd64(nodes);
        uint8_t rev = rd8(head + ROAD_NODE_REV);
        uint32_t end = (uint32_t)n - 1;
        float b[6];
        node_pos(rd64(nodes + 8 * (uint64_t)(rev ? end : 0)), b);
        node_pos(rd64(nodes + 8 * (uint64_t)(rev ? 0 : end)), b + 3);
        if (cut && bounded(b)) {
            Box chord = box_of(b);
            if (farther(&step, &chord, box_dist2(&step, &chord), 5000.0f)) continue;
        }
        if (segment_dist2(a, b) > 25e6f) continue;
        uint32_t by = (uint32_t)n / 24;
        if (by < 1) by = 1;
        for (uint64_t i = 0; i < end; i += by) {
            int32_t j = (int32_t)(by + (uint32_t)i);
            if (j >= (int32_t)end) j = (int32_t)end;
            uint64_t from = rd64(nodes + 8 * i), to = rd64(nodes + 8 * (uint64_t)(int64_t)j);
            node_pos(rev == 1 ? to : from, b);
            node_pos(rev == 1 ? from : to, b + 3);
            int near = cut && bounded(b);
            float low = 0.0f;   // no more than the distance
            if (near) {
                Box piece = box_of(b);
                low = box_dist2(&step, &piece);
                if (farther(&step, &piece, low, 4000.0f)) continue;
                low = maxf(sqrtf(low) - ROAD_SLACK(maxf(step.big, piece.big)), 0.0f);
            }
            float v[3] = {b[3] - b[0], b[4] - b[1], b[5] - b[2]};
            normalize(v);
            float dot = MADD(dir[2], v[2], MADD(dir[0], v[0], v[1] * dir[1]));
            if (near) {
                float t = maxf(1.0f - low / 4000.0f, 0.0f) + 1e-6f;
                if (cannot_raise(dot, t * sqrtf(t) * (1.0f + 1e-5f), along, against)) continue;
            }
            float d2 = segment_dist2(a, b);
            if (d2 > 16e6f) continue;
            float t = sqrtf(d2) / -4000.0f + 1.0f;
            if (t != t) continue;   // the game's comparisons with NaN keep both
            if (near && cannot_raise(dot, t * sqrtf(t) * (1.0f + 1e-5f) + 1e-30f, along, against)) continue;
            float p = pow15(ctx, t);
            float x = MADD(p, dot + 0.0f, -0.0f), y = MADD(p, 0.0f - dot, -0.0f);
            if (along < x) along = x;
            if (against < y) against = y;
        }
    }
    float x = along, y = against;
    if (along > 0.0f && against > 0.0f) {
        float m = along < against ? along : against;
        x = along - m, y = against - m;
    }
    return length * (y > x && y >= 0.0f ? -y : x);
}
