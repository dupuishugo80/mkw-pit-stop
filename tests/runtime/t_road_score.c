// road_score.c against the game's own function: test_road_score.py. Built with -DLIFTED it links the copied lifted
// functions (never committed) and checks: every float the powf and expf arguments can be, then random courses.
// Without it, only that the shortcuts change nothing (mode 1 against mode 0).
// ./t FIRST_SEED COURSES [exhaustive PART PARTS]
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "road_score.h"

static uint64_t rng;
static uint64_t next(void) {
    rng += 0x9e3779b97f4a7c15ull;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static unsigned below(unsigned n) { return (unsigned)(next() % n); }
static float uni(float lo, float hi) { return lo + (hi - lo) * (float)(next() >> 40) * 0x1p-24f; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float flt(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

#ifdef LIFTED
#include "cpu.h"
#include "lifted.h"   // made by the test: SCORE, POWF, EXPF (functions), LIST_GOT, IMPORTS, PAGES
volatile int g_fnprof __attribute__((visibility("hidden"))) = 0;
uint8_t rt_patch_on[65536] __attribute__((visibility("hidden")));
void fnprof_hit(uint64_t a, uint64_t lr, uint64_t x0) { (void)a; (void)lr; (void)x0; }
static void die(const char *what, uint64_t pc) { fprintf(stderr, "%s at %#llx\n", what, (unsigned long long)pc); exit(3); }
static const struct { uint64_t slot, fn; void (*run)(Cpu *); } imports[] = {IMPORTS};
enum { NIMPORTS = sizeof imports / sizeof *imports };
void rt_dispatch(Cpu *c) {
    for (int i = 0; i < NIMPORTS; i++)
        if (c->pc == imports[i].fn) { imports[i].run(c); return; }
    die("dispatch", c->pc);
}
void rt_udf(Cpu *c, uint64_t pc) { (void)c; die("udf", pc); }
static Cpu cpu;
static char stack[1 << 16] __attribute__((aligned(16)));
static uint64_t scene[32], scene_at = (uint64_t)(uintptr_t)scene;
static void ready(void) {
    static const struct { uint64_t at; const char *file; } pages[] = {PAGES};
    for (size_t i = 0; i < sizeof pages / sizeof *pages; i++) {
        void *p = mmap((void *)(uintptr_t)pages[i].at, 4096, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != (void *)(uintptr_t)pages[i].at) die("cannot map", pages[i].at);
        FILE *f = fopen(pages[i].file, "rb");
        if (!f || fread(p, 1, 4096, f) != 4096) die("cannot read the page", pages[i].at);
        fclose(f);
    }
    *(uint64_t *)LIST_GOT = (uint64_t)(uintptr_t)&scene_at;
    for (int i = 0; i < NIMPORTS; i++) *(uint64_t *)(uintptr_t)imports[i].slot = imports[i].fn;
    cpu.sp = (uint64_t)(uintptr_t)(stack + sizeof stack - 256);
}
static float pow_guest(void *ctx, float t) {
    (void)ctx;
    cpu.v[0] = bits(t), cpu.v[1] = bits(1.5f);
    POWF(&cpu);
    return flt((uint32_t)cpu.v[0]);
}
static float original(const float a[6], uint64_t list) {
    for (int i = 0; i < 6; i++) cpu.v[i] = bits(a[i]);
    scene[(0x70 + 16) / 8] = list;
    SCORE(&cpu);
    return flt((uint32_t)cpu.v[0]);
}
// Every float the two calls can get: expf(4000 - d) for d in [0, 4000] never moves the result, and powf(t, 1.5) for
// t in [0, 1] is never above the bound cannot_raise uses.
static int exhaustive(unsigned part, unsigned parts) {
    for (uint32_t u = part; u <= bits(4000.0f); u += parts) {
        cpu.v[0] = bits(-(flt(u) + -4000.0f));
        EXPF(&cpu);
        float e = 1.0f - flt((uint32_t)cpu.v[0]);
        if (bits(e < 0.0f ? -0.0f : -e) != 0x80000000u) return printf("expf: d = %a\n", flt(u)), 1;
    }
    for (uint32_t u = part; u <= bits(1.0f); u += parts) {
        float t = flt(u), p = pow_guest(NULL, t);
        if (!(p >= 0.0f && p <= t * sqrtf(t) * (1.0f + 1e-5f) + 1e-30f)) return printf("powf: t = %a\n", t), 1;
    }
    printf("exhaustive part %u of %u: ok\n", part, parts);
    return 0;
}
#else
static void ready(void) {}
static float pow_guest(void *ctx, float t) { (void)ctx; return powf(t, 1.5f); }
static float original(const float a[6], uint64_t list) { return road_score(a, list, pow_guest, NULL, 0); }
static int exhaustive(unsigned part, unsigned parts) { (void)part, (void)parts; return 0; }
#endif

typedef struct { char pad[0xc]; float pos[3]; char pad2[0x14a - 0x18]; uint8_t rev; char end[5]; } Node;
typedef struct { char pad[0x10]; int32_t n, pad1; uint64_t nodes; char pad2[10]; uint8_t on; char end[5]; } Road;
typedef struct { char pad[0x10]; int32_t n, pad1; uint64_t roads; } List;
_Static_assert(__builtin_offsetof(Node, rev) == 0x14a && __builtin_offsetof(Road, on) == 0x2a, "layout");

enum { ROADS = 60, NODES = 220 };
static Node node[ROADS][NODES];
static uint64_t node_at[ROADS][NODES], road_at[ROADS];
static Road road[ROADS];
static List list;

static float odd_value(void) {
    static const uint32_t v[] = {0x7fc00000, 0x7f800000, 0xff800000, 0x7f7fffff, 0x00000001, 0x80000000, 0x5f000000, 0x49742400};
    return below(3) ? flt(v[below(8)]) : flt((uint32_t)next());
}

// kind 0-3: a course (random walks, some on a grid, some sharing nodes or lying at one height); 4: tiny; 5: wild values
static void course(int kind) {
    int grid = kind == 1, flat = kind == 2;
    float size = kind == 4 ? 3.0f : kind == 3 ? 9000.0f : 60000.0f, hop = kind == 4 ? 0.2f : 700.0f;
    list.n = kind > 3 ? (int)below(8) : 1 + (int)below(ROADS), list.roads = (uint64_t)(uintptr_t)road_at;
    for (int r = 0; r < list.n; r++) {
        Road *q = &road[r];
        road_at[r] = (uint64_t)(uintptr_t)q;
        q->n = below(12) ? 2 + (int)below(NODES - 1) : 1;   // with 0 the game reads node -1
        q->on = below(10) ? 1 : (uint8_t)below(3), q->nodes = (uint64_t)(uintptr_t)node_at[r];
        float p[3] = {uni(-size, size), flat ? 100.0f : uni(-size, size) / 8, uni(-size, size)}, way = uni(0, 6.28f);
        for (int i = 0; i < NODES; i++) {
            Node *k = &node[r][i];
            node_at[r][i] = (uint64_t)(uintptr_t)k;
            k->rev = 0;
            way += uni(-0.4f, 0.4f);
            p[0] += hop * cosf(way), p[2] += hop * sinf(way);
            if (!flat) p[1] += uni(-hop, hop) / 6;
            for (int a = 0; a < 3; a++) {
                k->pos[a] = grid ? rintf(p[a] / 1000.0f) * 1000.0f : p[a];
                if (kind == 5 && !below(40)) k->pos[a] = odd_value();
            }
            if (r && !below(30)) memcpy(k->pos, node[below((unsigned)r)][below(NODES)].pos, 12);   // roads meet
            if (i && !below(50)) memcpy(k->pos, k[-1].pos, 12);   // a piece of no length
        }
        node[r][0].rev = below(3) ? 0 : below(8) ? 1 : 2;
    }
}

static void step_of(int kind, float a[6]) {
    int r = list.n ? (int)below((unsigned)list.n) : 0, i = (int)below(NODES - 1);
    memcpy(a, node[r][i].pos, 12), memcpy(a + 3, node[r][i + 1].pos, 12);
    unsigned how = below(6);
    if (how == 0) for (int k = 0; k < 6; k++) a[k] += uni(-300, 300);
    if (how == 1) {   // at the limits, 4000 and 5000, give or take a rounding
        int k = (int)below(3);
        float by = below(2) ? 4000.0f : 5000.0f;
        a[k] += by, a[k + 3] += by;
        for (int e = 0; e < 2; e++) {
            float *v = &a[k + 3 * e];
            if (*v == *v && fabsf(*v) < 1e30f && *v != 0.0f) *v = flt(bits(*v) + below(9) - 4);
        }
    }
    if (how == 2) memcpy(a + 3, a, 12);
    if (kind == 5 && !below(4)) a[below(6)] = odd_value();
}

int main(int argc, char **argv) {
    unsigned long first = strtoul(argv[1], NULL, 0), n = strtoul(argv[2], NULL, 0);
    ready();
    if (argc > 5 && exhaustive((unsigned)atoi(argv[4]), (unsigned)atoi(argv[5]))) return 1;
    uint64_t was = 0, is = 0, steps = 0, scored = 0, bad = 0;
    for (unsigned long s = first; s < first + n; s++) {
        rng = s * 0x123456789abcdefull;
        int kind = (int)(s % 6);
        course(kind);
        for (int i = 0; i < 200; i++, steps++) {
            float a[6];
            step_of(kind, a);
            uint64_t t0 = now();
            float want = original(a, (uint64_t)(uintptr_t)&list);
            uint64_t t1 = now();
            float got = road_score(a, (uint64_t)(uintptr_t)&list, pow_guest, NULL, 1);
            uint64_t t2 = now();
            float plain = road_score(a, (uint64_t)(uintptr_t)&list, pow_guest, NULL, 0);
            if (kind < 4) was += t1 - t0, is += t2 - t1;
            scored += fabsf(want) > 0.0f && fabsf(want) < 1e6f;
            int nan = want != want;   // which NaN is not the game's to choose: x86 and AArch64 differ
            if (nan ? got == got || plain == plain : bits(want) != bits(got) || bits(want) != bits(plain))
                if (bad++ < 5) printf("course %lu step %d: %a, not %a (no shortcuts: %a)\n", s, i, got, want, plain);
        }
    }
    printf("%llu steps, %llu with a road near, %llu wrong; %.2f us each, was %.2f\n", (unsigned long long)steps,
           (unsigned long long)scored, (unsigned long long)bad, (double)is / 1e3 / (double)steps, (double)was / 1e3 / (double)steps);
    return bad || !scored;
}
