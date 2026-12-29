// MKW_SUBMIT_INDEX (runtime/gfx/nvn/api/nvn_api_cmd.c): a submit reads only the records its recording's list names. Random
// recordings of every record kind the submit looks at, and of others, go through flatten_recording; each submission of
// one to three of them is then resolved twice, by the whole walk and by the list, from the same start. Everything the
// submit makes must be equal: the deferred count, the patched bytes, the counters, the signalled events and every
// watched destination with its waits. Also: the list of event records, and a copy's list surviving its clone.
// Driven by test_submit_index.py; "drop" as the argument unlists one record kind (the negative control: must fail).
#define main burst_main   // the stubs and helpers of the recording path's harness
#include "t_nvn_burst.c"
#undef main

static uint32_t rng = 88172645u;
static uint32_t rnd(uint32_t n) { return rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, rng % n; }

static uint64_t guest[4096];   // what the game's pointers point at: handle arrays, indirect arguments, report targets
static uint8_t buf[1 << 21];
static size_t at;
static void *op(uint32_t o, size_t pl) {
    uint32_t size = (uint32_t)(8 + ((pl + 7) & ~(size_t)7));
    assert(at + size <= sizeof buf);
    put_hdr(buf + at, o, size);
    void *p = memset(buf + at + 8, 0, size - 8);
    at += size;
    return p;
}
static uint64_t mem(void) { return rnd(8) ? (uintptr_t)&guest[rnd(4000)] : 0; }

static void random_op(void) {
    switch (rnd(18)) {
    case 0: case 1: {
        p_bind_buf *b = op(OP_BIND_SSBO, sizeof *b);
        *b = (p_bind_buf){(int)rnd(9), (int)rnd(17), mem(), rnd(3) ? 64 + rnd(200000) : 0};
        break;
    }
    case 2: { p_wait_event *w = op(OP_WAIT_EVENT, sizeof *w); w->val = (volatile uint32_t *)&guest[rnd(64)]; break; }
    case 3: { p_signal_event *w = op(OP_SIGNAL_EVENT, sizeof *w); w->val = (volatile uint32_t *)&guest[rnd(64)]; break; }
    case 4: {
        p_report_counter *r = op(OP_REPORT_COUNTER, sizeof *r);
        r->type = rnd(2) ? NVN_COUNTER_TYPE_SAMPLES_PASSED : NVN_COUNTER_TYPE_TIMESTAMP;
        r->addr = (uintptr_t)&guest[rnd(4000)];   // (the submit writes it)
        break;
    }
    case 5: { p_copy_b2b *c = op(OP_COPY_B2B, sizeof *c); *c = (p_copy_b2b){mem(), mem(), rnd(4096)}; break; }
    case 6: {
        p_copy_b2t *c = op(OP_COPY_T2B, sizeof *c);
        c->src = mem(), c->r.width = (int)rnd(512), c->r.height = (int)rnd(512), c->r.depth = (int)rnd(3);
        break;
    }
    case 7: { p_clear_buf *c = op(OP_CLEAR_BUF, sizeof *c); c->addr = mem(), c->size = rnd(4096); break; }
    case 8: { uint32_t n = rnd(256); p_update_ub *u = op(OP_UPDATE_UB, sizeof *u + n); u->dst = mem(), u->size = n; break; }
    case 9: {
        p_draw_idx_ind *d = op(OP_DRAW_IDX_IND, sizeof *d);
        d->itype = (int)rnd(3) - 1, d->ind = mem(), d->count = rnd(3) ? 0 : mem();
        if (d->ind && !rnd(5)) d->ind += 2;   // (misaligned: not snapped)
        break;
    }
    case 10: case 11: {
        static const uint32_t k[] = {OP_BIND_TEX, OP_BIND_IMG, OP_BIND_SAMP};
        p_bind_handles *b = op(k[rnd(3)], sizeof *b);
        b->n = (int)rnd(35), b->src = rnd(2) ? mem() : 0;
        break;
    }
    case 12: case 13: case 14: {
        static const uint32_t k[] = {OP_DRAW, OP_DRAW_IDX, OP_DRAW_MESH, OP_DISPATCH, OP_DISPATCH_IND};
        op(k[rnd(5)], 40);
        break;
    }
    default: {
        static const uint32_t k[] = {OP_BARRIER, OP_BIND_UBO, OP_BIND_VBUF, OP_SCISSOR, OP_PUSH_CONST, OP_COPY_B2T};
        op(k[rnd(6)], 8 * rnd(40));
    }
    }
}

typedef struct {
    int nd, ndst;
    uint32_t sp, rep, ev, wait;
    volatile uint32_t *val[64];
    NvnEarlyDst dst[NVN_EARLY_MAX];
} Result;

// One way of resolving a submission: the state nvn_submit_prepare_async starts it from, then each recording.
static void run(uint64_t *h, int n, int listed, Result *r) {
    nvn_sub_sp_reports = nvn_sub_reports = nvn_sub_events = nvn_sub_waits = 0;
    nvn_sub_ndst = 0, early_watch = 1;
    memset(ssbo_dst, 0, sizeof ssbo_dst), nssbo_set = 0;
    memset(r, 0, sizeof *r);
    for (int i = 0; i < n; i++)
        r->nd += listed ? resolve_handle(h[i]) : resolve_deferred((const uint8_t *)(uintptr_t)h[i], 0);
    r->ndst = nvn_sub_ndst, r->sp = nvn_sub_sp_reports, r->rep = nvn_sub_reports;
    r->ev = nvn_sub_events, r->wait = nvn_sub_waits;
    for (uint32_t i = 0; i < r->ev && i < 64; i++) r->val[i] = nvn_sub_event_val[i];
    memcpy(r->dst, nvn_sub_dst, sizeof *r->dst * (size_t)r->ndst);
}

int main(int argc, char **argv) {
    int drop = argc > 1 && !strcmp(argv[1], "drop");
    static Result a, b;
    static uint64_t before[4096], after[4096];
    uint64_t records = 0, listed = 0, nds = 0, dsts = 0;
    for (int f = 0; f < 3000; f++) {
        uint64_t h[3], c[3];
        int n = 1 + (int)rnd(3);
        for (int i = 0; i < 4096; i++) guest[i] = rnd(1u << 30);
        for (int i = 0; i < n; i++) {
            at = 0;
            op(OP_BEGIN, 0);
            int k = (int)rnd(f % 50 ? 60 : 3000);
            for (int j = 0; j < k; j++) random_op();
            op(OP_END, 0);
            h[i] = (uintptr_t)(flatten_recording(buf, at));
            copy_prefix *pf = (copy_prefix *)(uintptr_t)h[i] - 1;
            assert(pf->bytes == at && !memcmp((void *)(uintptr_t)h[i], buf, at));
            records += (uint64_t)k, listed += pf->nsub;
            uint32_t ne, seen = 0;   // the events' list: exactly them, in order
            const uint32_t *e = nvn_handle_events(h[i], &ne);
            assert(e);
            for (size_t o = 0; o < at; o += ((op_hdr *)(void *)(buf + o))->size) {
                uint32_t kind = ((op_hdr *)(void *)(buf + o))->op;
                if (kind == OP_SIGNAL_EVENT || kind == OP_WAIT_EVENT) assert(seen < ne && e[seen] == o), seen++;
            }
            assert(seen == ne);
            size_t sz = copy_size(pf);   // the clone of a recording still queued
            copy_prefix *cl = malloc(sz);
            memcpy(cl, pf, sz);
            c[i] = (uintptr_t)(cl + 1);
            if (drop)   // (a list with one record kind missing: the runs must differ)
                for (uint32_t *v = (uint32_t *)(uintptr_t)copy_index(cl), j = 0; j < cl->nsub; j++)
                    if (((op_hdr *)(uintptr_t)(c[i] + v[j]))->op == OP_BIND_SSBO) v[j] = 0;   // (OP_BEGIN: no work)
        }
        memcpy(before, guest, sizeof guest);
        run(h, n, 0, &a);
        memcpy(after, guest, sizeof guest), memcpy(guest, before, sizeof guest);
        run(c, n, 1, &b);
        int same = !memcmp(&a, &b, sizeof a) && !memcmp(after, guest, sizeof guest);
        for (int i = 0; i < n; i++) {
            same &= !memcmp((void *)(uintptr_t)h[i], (void *)(uintptr_t)c[i], ((copy_prefix *)(uintptr_t)h[i] - 1)->bytes);
            free((copy_prefix *)(uintptr_t)h[i] - 1), free((copy_prefix *)(uintptr_t)c[i] - 1);
        }
        if (!same) return printf("differ at %d\n", f), 1;
        nds += (uint64_t)a.nd, dsts += (uint64_t)a.ndst;
    }
    assert(nds > 1000 && dsts > 1000 && listed < records);
    printf("ok: %llu records, %llu listed, %llu deferred, %llu destinations\n", (unsigned long long)records,
           (unsigned long long)listed, (unsigned long long)nds, (unsigned long long)dsts);
    return 0;
}
