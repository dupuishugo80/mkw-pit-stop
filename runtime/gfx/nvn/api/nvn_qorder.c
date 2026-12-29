// The game's queues ordered by their events (MKW_QUEUE_WAITS, default 1; 0 off, "ab": in the B blocks). MKW's two worker
// queues pass stages back and forth with nvnCommandBufferWaitEvent; replayed in submit order on our one Vulkan queue,
// a wait the signals submitted before it do not meet ran its work before what it waits for (wc1: 50-65 % of the waits,
// each met by the other queue's next submit; Hookshot's finding in another MKW recomp, an idea only: GPL-3.0).
//
// Here, at submit (game thread, under the front end's submit lock), each event's value is followed in the order the
// console's GPU would reach the signals. A submission that reaches a wait not met is held: its place in the replay
// queue is kept (gfx submit_held, so its fence value, captures and what follows it stay where they were), and the ops
// up to the wait go into the episode's stream. Every later submission while one is held is held too; each queue runs
// as far as its waits allow, in turns, and its ops follow in the stream behind an OP_QUEUE mark (the back end keeps a
// replay state per queue, vk_exec.c queue_switch). A signal that meets another queue's wait hands the turn to that
// queue (the oldest held first), as the console's GPU lets the waiting queue on at the signal while the signalling one
// goes on beside it. Each held submission gets the part of the stream from the end of the part before to where its
// own last op is (or nothing when an earlier part already holds it), as soon as that is known and the parts before
// are given: its fence value is signalled once its ops and those of every submission before it are done, never
// earlier than on the console. Before, the first held submission got the whole stream when the episode ended: in a
// race the compute queue's small submission waits for the main queue's, so its fence came only after the whole frame's
// draws, and the job threads' early-read waits on it (MKW_EARLY_READ=3, the page's previous writer) went from ~2.5 to
// ~19 ms each on the PS5 (base60 against qw-ab, 17/11/2026). A part after the first starts with an OP_QUEUE mark
// whose cont asks the back end to keep the queues' states from the part before. A CPU signal (nvnEventSignal) can let
// a queue on too.
//
// MKW_QORDER_PARTS (default 1; 0: the first held submission gets the whole stream, as before; "ab": parts in the B
// blocks), read once and applied per episode (decided when one opens, so a block boundary never splits one): the PS5
// A/B of MKW_QUEUE_WAITS (qw-ab-20261117-105911) measured 25.15 ms of work a frame with it off against 31.18 on
// (+6.0 ms), the early-read waits ~2.3 -> ~20 ms a frame, because slot 5k+3's fence covered the whole frame's draws.
//
// MKW_QORDER_PRE (default 1; 0 off; "ab": in the B blocks; with parts only, decided per episode as they are): the ops
// of the submission that opens an episode up to its first wait not met go to the replay at once, as a submission of
// their own (nvn_qorder_submit's *pre) before the held one, and what they write is watched with that fence
// (nvn_api_core.c early_watch_submit): on the console the queue runs them as soon as they are submitted and stops only
// at the wait. With parts alone the race frame was still ~5 ms over MKW_QUEUE_WAITS=0 (qp-ab2-20261117-140208: A 35.03,
// B 30.07 ms busy, against ~25): the compute queue's wait is met ~2/3 into the main queue's draws (its part 1,450-1,700
// draws, the main one's rest 600-950), and every early-read wait of the race (main+0x154e14, +0x3d4f80, +0x2c9e0, ~23 ms
// a frame summed) was a sibling 4 KiB page of a page the compute submission watches, waiting for that part.
//
// Let go as it stands, as before (gfx_held_force): when the replay reaches a held submission still empty and waits
// MKW_QUEUE_HOLD_MS (vk_backend.c), the oldest waiting queue goes past its wait, the others as far as theirs allow.
// MKW_QUEUE_WAITS=0 only counts the waits the submit order breaks (the census of wc1), one line every 1,500 submits.
// On by default since #430: in a split-screen race both views' culling blocks run on the compute queue and write the
// same buffers, each followed on the console by its own view; in submit order the second block ran before the first
// view, so every view drew with the last view's culling (a parked player 1 lost the crowd the far player 2 no longer
// saw: i430-def against i430-qw, GTX 1050 Ti, 13.8 against 14.8 fps). Off before for +3.1 ms a frame on a Radeon 660M
// (qw2j); the black cacti it seemed to add were a translator atomic, fixed in 9129803.
// MKW_QORDER_FAST (default 0, on in the PS5 profile; "ab": in the B blocks): the same stream, made with less work on
// the submitting thread. A recording's ops end where its copy's prefix says (nvn_handle_span_bytes, checked against its
// OP_END) instead of a walk to OP_END at every handle_ops, which ran up to three times per handle; its event waits and
// signals come from its list (nvn_handle_events) instead of a walk of every op. Why: T-060 (10/12/2026, 1.9.0, 2P): the
// render thread's one submit a frame spent 1.11 of its 2.23 ms in nvn_qorder_submit, on the frame's critical path
// (780 MiB of ops ordered per 1,500 submits).
// tests/runtime/test_qorder_fast.py checks that both ways make byte-identical streams, parts and held fills.
//
// The stream is a list of spans of the recordings, which are held until the episode closes: their ops are copied once,
// into the part that gets them. They were copied into a held piece, into a stream buffer and into the part
// (27/12/2026, 1.9.0, 3-4 players: 0.46-0.55 ms a submit with MKW_QORDER_FAST, 4 submits and ~5 MiB a frame, before
// the frame's replay can start).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"

#define EV_MAX 512
#define RUNS_MAX 4
#define SLOTS_MAX 64

// ev: the offsets from base of the event ops, up from the start; NULL: not known, the ops are walked
typedef struct { const uint8_t *p, *end, *base; const uint32_t *ev; uint32_t nev; } Span;
// One recording's ops a held submission still has to run; last: the submission's last one.
typedef struct Piece { struct Piece *next; Span s; int slot, last; } Piece;
// at: head's wait not met, or (ready) the op to go on from: the queue gave the turn at a signal
typedef struct { const void *queue; Piece *head, *tail; const uint8_t *at; int ready; } Run;
typedef struct { void *slot; int attached, decided; uint64_t h; } FeSlot;       // h 0: empty

static PlatMutex qo = PLAT_MUTEX_INIT;
static struct { volatile uint32_t *val; uint32_t v; } ev[EV_MAX];
static Run runs[RUNS_MAX];
static int nruns;
static FeSlot *slots[SLOTS_MAX];
static int nslots, ngiven;   // the episode's held submissions; those whose part is decided
// Per held submission of the episode (its index in slots): where in the stream its last op ends and the queue there.
static struct { size_t end; const void *queue; int ended; } ends[SLOTS_MAX];
static size_t cut;             // the stream up to here is in the parts given
static int ep_parts;           // the open episode hands out parts (MKW_QORDER_PARTS when it opened)
static int ep_pre;             // and its first submission's ops before its wait went ahead (MKW_QORDER_PRE)
static const void *cut_queue;  // the queue whose ops are at cut
// The episode's stream: n bytes in segments, each at its offset, all of them in the recordings (p NULL: an OP_QUEUE
// mark). waits: event waits among the ops.
typedef struct { const uint8_t *p; const void *queue; size_t at, n; } Seg;
typedef struct { op_hdr h; p_queue q; } Mark;
static struct { Seg *s; int ns, cs; size_t n; const void *queue; int waits; } out;
static int cut_seg;            // the first segment past cut
// The recordings of the episode's held submissions: held (nvn_handle_hold) until it closes, since the segments and
// pieces point into them and the game may release them, or submit them again with new handles, as soon as its call returns.
static uint64_t *kept;
static int nkept, ckept;
static int followed_waits;     // the event waits follow passed in its last call
static uint64_t st_waits, st_unmet, st_episodes, st_held, st_forced, st_cpu, st_bytes;
// ops walked to find a recording's end; MKW_QORDER_FAST prefixes that did not match
static uint64_t st_walked, st_fallback;
static uint64_t st_ns[2], st_n[2];       // time in nvn_qorder_submit and its calls, MKW_QORDER_FAST off and on
static int q_fast;                        // MKW_QORDER_FAST for the submission being ordered (qo held)

// MKW_QUEUE_WAITS=auto (the default stays 1): the order only while more than one view is drawn, a census otherwise. The
// order is there for split screen (above); with one player it costs the frame on a 4-core CPU: Steam Deck, 24-kart
// race, MKW_QUEUE_WAITS=ab in one run and its inverted twin (q15-ab, q15-abi, 24/11/2026): +1.84 ms a frame with the
// order on (means, scene balanced; +2.10 medians), with the GPU clocks held, so not #496's clock. The views are the
// shadow-map runs MKW_SHADOW_DRAWS counts (vk_exec_draw.c: one per player's view), published by the replay thread:
// unknown starts ordered, a frame without a run keeps the last choice, 60 frames in a row with one run leave the
// order and a second run in a frame brings it back at once. The choice never changes while an episode is open.
static int player_views = 2;
void nvn_qorder_views(int views) { __atomic_store_n(&player_views, views, __ATOMIC_RELAXED); }

static int mode(void) {
    static int m = -1;
    if (m < 0) {
        const char *e = cfg_get("MKW_QUEUE_WAITS");
        m = e && !strcmp(e, "auto") ? 3 : rt_knob("QUEUE_WAITS", "1");
        rt_log("nvn: the queues' work ordered by their event waits%s (MKW_QUEUE_WAITS)",
               !m ? ": off, a census only" : m == 3 ? " with multiple views (auto)" : m == 2 ? " in the B blocks" : "");
    }
    return m;
}

static int parts_mode(void) {
    static int m = -1;
    if (m < 0) {
        m = rt_knob("QORDER_PARTS", "1");
        rt_log("nvn: each held submission gets its part of the queue order stream%s (MKW_QORDER_PARTS)",
               !m ? ": off, the first one gets it whole" : m == 2 ? " in the B blocks" : "");
    }
    return m;
}

static int fast_mode(void) {
    static int m = -1;
    if (m < 0) {
        m = rt_knob("QORDER_FAST", "0");
        if (m)
            rt_log("nvn: queue order with recording ends from their prefixes and parts without a copy%s "
                   "(MKW_QORDER_FAST)", m == 2 ? " in the B blocks" : "");
    }
    return m;
}

static int pre_mode(void) {
    static int m = -1;
    if (m < 0) {
        m = rt_knob("QORDER_PRE", "1");
        rt_log("nvn: a held submission's ops before its wait go ahead with their own fence%s (MKW_QORDER_PRE)",
               !m ? ": off" : m == 2 ? " in the B blocks" : "");
    }
    return m;
}

static int ev_slot(volatile uint32_t *val) {   // the event's slot (taken if new); -1: the table is full
    uint32_t k = (uint32_t)(((uintptr_t)val >> 2) * 0x9E3779B1u) % EV_MAX;
    for (int n = 0; n < EV_MAX; n++, k = (k + 1) % EV_MAX) {
        if (ev[k].val == val) return (int)k;
        if (!ev[k].val) return ev[k].val = val, ev[k].v = *val, (int)k;
    }
    return -1;
}

static int wait_met(const p_wait_event *w) {   // (an event the table has no room for: as before, not waited for)
    int k = ev_slot(w->val);
    if (k < 0) return 1;
    return w->mode == NVN_EVENT_WAIT_MODE_EQUAL ? ev[k].v == w->value : (int32_t)(ev[k].v - w->value) >= 0;
}

static void signal(const p_signal_event *e) {
    int k = ev_slot(e->val);
    if (k >= 0) ev[k].v = e->mode == NVN_EVENT_SIGNAL_MODE_ADD ? ev[k].v + e->value : e->value;
}

static const op_hdr *op_at(const uint8_t *p) { return (const op_hdr *)(const void *)p; }

static int run_unblocked(const void *self) {   // a queue other than self waits and its wait is met now
    for (int i = 0; i < nruns; i++)
        if (runs[i].queue != self && !runs[i].ready && wait_met(nvn_op_payload(op_at(runs[i].at))))
            return 1;
    return 0;
}

// Follows the ops of [p, end) (no BEGIN or END among them): their signals reach the events; returns the first wait not
// met (stop), or end. stop 0: past every wait (the census), counting those not met. paused (stop 1): set, with the
// position after it returned, at a signal that meets the wait of a queue other than self (the turn goes there).
static const uint8_t *follow(Span s, int stop, const void *self, int *paused) {
    const uint8_t *p = s.p;
    uint32_t i = 0;
    followed_waits = 0;
    while (s.ev && i < s.nev && s.base + s.ev[i] < p) i++;
    for (;; p += op_at(p)->size) {
        if (s.ev) p = i < s.nev ? s.base + s.ev[i++] : s.end;   // straight to the next event op
        if (p >= s.end) return s.end;
        const op_hdr *h = op_at(p);
        if (h->op == OP_SIGNAL_EVENT) {
            signal(nvn_op_payload(h));
            if (paused && ep_parts && nruns && run_unblocked(self)) return *paused = 1, p + h->size;
        } else if (h->op == OP_WAIT_EVENT) {
            if (!wait_met(nvn_op_payload(h))) {
                if (stop) return p;
                st_unmet++;
            }
            st_waits++, followed_waits++;
        }
    }
}

static Span handle_ops(uint64_t handle) {   // a recording's ops between its OP_BEGIN and OP_END
    const uint8_t *p = (const uint8_t *)nvn_op_next(nvn_op_first(handle)), *e = p;
    if (q_fast) {   // (MKW_QORDER_FAST: where its copy's prefix puts the OP_END, if one is there)
        uint64_t bytes = nvn_handle_span_bytes(handle);
        const uint8_t *last = (const uint8_t *)(uintptr_t)handle + bytes - 8;
        if (bytes >= 16 && last >= p && op_at(last)->op == OP_END && op_at(last)->size == 8) {
            Span s = {p, last, (const uint8_t *)(uintptr_t)handle, NULL, 0};
            s.ev = nvn_handle_events(handle, &s.nev);
            return s;
        }
        st_fallback++;
    }
    while (op_at(e)->op != OP_END) e += op_at(e)->size, st_walked++;
    return (Span){p, e, p, NULL, 0};
}

static void seg_add(const uint8_t *p, const void *queue, size_t n) {
    if (out.ns == out.cs && !(out.s = realloc(out.s, sizeof *out.s * (size_t)(out.cs = out.cs ? out.cs * 2 : 64))))
        rt_fatal("nvn: out of memory (queue order stream)");
    out.s[out.ns++] = (Seg){p, queue, out.n, n};
    out.n += n, st_bytes += n;
}

static void out_reset(void) { out.ns = 0, out.n = 0, out.queue = NULL, out.waits = 0, cut_seg = 0; }

// The queue's ops [p, end), which follow just passed.
static void out_ops(const void *queue, const uint8_t *p, const uint8_t *end) {
    if (p == end) return;
    if (queue != out.queue) seg_add(NULL, queue, sizeof(Mark)), out.queue = queue;
    seg_add(p, queue, (size_t)(end - p));
    out.waits += followed_waits;
}

// The stream's bytes [cut, end) as one recording, behind first (NULL: none): the only copy of the ops made for it.
static uint64_t stream_handle(const Mark *first, size_t end) {
    uint8_t *w;
    uint64_t h = nvn_stream_handle_open((first ? sizeof *first : 0) + end - cut, &w);
    if (first) memcpy(w, first, sizeof *first), w += sizeof *first;
    while (cut_seg < out.ns && out.s[cut_seg].at < end) {
        const Seg *s = &out.s[cut_seg++];
        if (s->p) memcpy(w, s->p, s->n);
        else {
            Mark m = {{OP_QUEUE, sizeof m}, {(uintptr_t)s->queue, 0}};
            memcpy(w, &m, sizeof m);
        }
        w += s->n;
    }
    cut = end;
    nvn_stream_handle_close(h);
    return h;
}

static void keep(const uint64_t *handles, int n) {   // a held submission's recordings
    if (nkept + n > ckept && !(kept = realloc(kept, sizeof *kept * (size_t)(ckept = 2 * (nkept + n)))))
        rt_fatal("nvn: out of memory (held submission)");
    for (int i = 0; i < n; i++) nvn_handle_hold(kept[nkept++] = handles[i], 1);
}

static void slot_ended(int slot) {   // the held submission's ops are all in the stream
    ends[slot].end = out.n, ends[slot].queue = out.queue, ends[slot].ended = 1;
}

static void run_push(Run *r, Span s, int slot, int last) {
    Piece *pc = malloc(sizeof *pc);
    if (!pc) rt_fatal("nvn: out of memory (held submission)");
    *pc = (Piece){NULL, s, slot, last};
    if (r->tail) r->tail->next = pc;
    else r->head = pc;
    r->tail = pc;
}

static Run *run_of(const void *queue) {
    for (int i = 0; i < nruns; i++)
        if (runs[i].queue == queue) return &runs[i];
    return NULL;
}

// A submission (index slot among the episode's held ones) of a queue that has no held work: its ops go into the stream
// as far as its waits allow, or until it gives the turn; the rest is held in a new run. Only signals reach the events
// (follow), so handles before the stop are complete.
static void run_new_submission(const void *queue, const uint64_t *handles, int n, int slot) {
    for (int i = 0; i < n; i++) {
        Span s = handle_ops(handles[i]);
        int paused = 0;
        const uint8_t *stop = follow(s, 1, queue, &paused);
        out_ops(queue, s.p, stop);
        if (stop == s.end && (!paused || i + 1 == n)) continue;
        Run *r = &runs[nruns++];
        *r = (Run){.queue = queue, .at = stop, .ready = paused};
        s.p = stop;
        run_push(r, s, slot, i + 1 == n);
        for (int j = i + 1; j < n; j++) run_push(r, handle_ops(handles[j]), slot, j + 1 == n);
        return;
    }
    slot_ended(slot);
}

// A run goes on from its wait (past it: met now, or forced), or from where it gave the turn, as far as its waits allow
// or until it gives the turn again; 0 when it has no work left.
static int run_resume(Run *r) {
    Piece *pc = r->head;
    const uint8_t *p = r->at;
    if (!r->ready) p += op_at(p)->size, st_waits++;
    r->ready = 0;
    for (;;) {
        int paused = 0;
        Span s = pc->s;
        s.p = p;
        const uint8_t *stop = follow(s, 1, r->queue, &paused);
        out_ops(r->queue, p, stop);
        if (stop != s.end) return r->at = stop, r->ready = paused, 1;
        if (pc->last) slot_ended(pc->slot);
        r->head = pc->next;
        free(pc);
        if (!(pc = r->head)) return r->tail = NULL, 0;
        p = pc->s.p;
        if (paused) return r->at = p, r->ready = 1, 1;   // (the turn given at its last op)
    }
}

static void run_drop(int i) {
    for (; i + 1 < nruns; i++) runs[i] = runs[i + 1];   // (in the order they were held: the oldest first)
    nruns--;
}

static void fill(FeSlot *s) {   // its content decided and its back-end slot known
    gfx_backend()->held_fill(s->slot, &s->h, s->h ? 1 : 0);
    free(s);
}

// The stream [cut, end) as one recording: after the first part, behind a mark that keeps the queues' replay states
// (cont) and names the queue whose ops are at cut.
static uint64_t part_handle(size_t end) {
    Mark m = {{OP_QUEUE, sizeof m}, {(uintptr_t)cut_queue, 1}};
    return stream_handle(cut ? &m : NULL, end);
}

// The held submissions whose ops are all in the stream, in their order: each gets the stream from cut to its last op
// (nothing when an earlier one's part holds it: fence values only grow).
static void give_parts(void) {
    while (ep_parts && ngiven < nslots && ends[ngiven].ended) {
        FeSlot *s = slots[ngiven];
        size_t e = ends[ngiven].end;
        const void *q = ends[ngiven].queue;
        ngiven++;
        s->decided = 1, s->h = 0;
        if (e > cut) s->h = part_handle(e), cut_queue = q;
        if (s->attached) fill(s);
    }
}

// Every queue as far as its waits allow, in turns: one whose wait is met first (the oldest held), else one that gave
// the turn at a signal.
static void schedule(void) {
    for (;;) {
        int k = -1;
        for (int i = 0; i < nruns && k < 0; i++)
            if (!runs[i].ready && wait_met(nvn_op_payload(op_at(runs[i].at)))) k = i;
        for (int i = 0; i < nruns && k < 0; i++)
            if (runs[i].ready) k = i;
        if (k < 0) break;
        if (!run_resume(&runs[k])) run_drop(k);
    }
    give_parts();
}

// No queue waits: every held submission's ops are in the stream; those left get their parts.
static void close_episode(void) {
    if (!ep_parts) {   // (MKW_QORDER_PARTS=0: the first gets the stream, the others nothing)
        uint64_t h = out.n ? stream_handle(NULL, out.n) : 0;
        for (int i = 0; i < nslots; i++) {
            FeSlot *s = slots[i];
            s->decided = 1, s->h = i ? 0 : h;
            if (s->attached) fill(s);
        }
        ngiven = nslots;
    }
    give_parts();
    if (ngiven != nslots) rt_fatal("nvn: queue order episode closed with %d of %d submissions unplaced", nslots - ngiven, nslots);
    nslots = ngiven = 0, cut = 0, cut_queue = NULL;
    out_reset();
    while (nkept) nvn_handle_hold(kept[--nkept], 0);
}

static int force(void) {   // qo held: every queue on, the oldest waiting one past its wait whenever all of them wait
    int n = 0;
    while (nruns) {
        schedule();
        if (!nruns) break;
        st_forced++, n++;
        if (!run_resume(&runs[0])) run_drop(0);
    }
    if (nslots) close_episode();
    return n;
}

int gfx_held_force(void) {
    plat_mutex_lock(&qo);
    int n = force();
    plat_mutex_unlock(&qo);
    return n;
}

// The submit numbers (nvn_submit_count) of the latest submissions with a wait the submit order does not meet (the
// census) or that were held for one: vk_texture_astc_copy's zero-block line asks about the submission it is replaying
// (task G: the 8192x8192 terrain staging texture decoded as all error blocks at loading, as if read before the CPU
// wrote it, which on the console a wait on a CPU-signalled event would prevent). Written under qo, read without it.
#define UNMET_RING 1024
static uint64_t unmet_ring[UNMET_RING];
static uint64_t unmet_n;

static void unmet_note(void) {
    uint64_t sub = nvn_submit_count(), n = __atomic_load_n(&unmet_n, __ATOMIC_RELAXED);
    if (n && __atomic_load_n(&unmet_ring[(n - 1) % UNMET_RING], __ATOMIC_RELAXED) == sub) return;
    __atomic_store_n(&unmet_ring[n % UNMET_RING], sub, __ATOMIC_RELAXED);
    __atomic_store_n(&unmet_n, n + 1, __ATOMIC_RELEASE);
}

int nvn_qorder_unmet(uint64_t sub) {
    uint64_t n = __atomic_load_n(&unmet_n, __ATOMIC_ACQUIRE);
    uint64_t k = n < UNMET_RING ? n : UNMET_RING;
    for (uint64_t i = 0; i < k; i++)
        if (__atomic_load_n(&unmet_ring[(n - 1 - i) % UNMET_RING], __ATOMIC_RELAXED) == sub) return 1;
    // older than the oldest one kept: not known
    if (n > UNMET_RING && sub < __atomic_load_n(&unmet_ring[n % UNMET_RING], __ATOMIC_RELAXED)) return -1;
    return 0;
}

static void log_line(void) {
    static uint64_t subs;
    if (++subs % 1500) return;
    rt_log("nvn: queue order in the last 1500 submits: %llu event waits, %llu not met in submit order (the census, "
           "MKW_QUEUE_WAITS=0); %llu episodes, %llu submissions held, %llu waits let go, %llu queues let on by the CPU, "
           "%.1f MiB of ops ordered; %llu ops walked to find recording ends (%llu prefixes not matching); ordering "
           "%.3f ms a submit over %llu with MKW_QORDER_FAST off, %.3f ms over %llu on",
           (unsigned long long)st_waits, (unsigned long long)st_unmet,
           (unsigned long long)st_episodes, (unsigned long long)st_held, (unsigned long long)st_forced,
           (unsigned long long)st_cpu, st_bytes / 1048576.0, (unsigned long long)st_walked,
           (unsigned long long)st_fallback, st_n[0] ? st_ns[0] / 1e6 / (double)st_n[0] : 0.0,
           (unsigned long long)st_n[0],
           st_n[1] ? st_ns[1] / 1e6 / (double)st_n[1] : 0.0, (unsigned long long)st_n[1]);
    st_waits = st_unmet = st_episodes = st_held = st_forced = st_cpu = st_bytes = 0;
    st_walked = st_fallback = st_ns[0] = st_ns[1] = st_n[0] = st_n[1] = 0;
}

int nvn_qorder_submit(const void *queue, const uint64_t *handles, int n, void **fe, uint64_t *pre, int *pre_waits) {
    int m = mode(), held = 0, fm = fast_mode();
    *pre = 0, *pre_waits = 0;
    plat_mutex_lock(&qo);
    uint64_t t0 = plat_now_ns();
    q_fast = RT_KNOB_ON(fm);
    log_line();
    // Never change auto's choice during an open episode: finish its held work in order first.
    static int auto_order = 1;
    if (m == 3 && !nslots) auto_order = __atomic_load_n(&player_views, __ATOMIC_RELAXED) > 1;
    int order = m == 3 ? auto_order : RT_KNOB_ON(m);
    if (!order) {
        if (nslots) force();   // (the B block ended)
        if (nvn_sub_events || nvn_sub_waits) {
            uint64_t unmet0 = st_unmet;
            for (int i = 0; i < n; i++) {
                Span s = handle_ops(handles[i]);
                follow(s, 0, queue, NULL);
            }
            if (st_unmet != unmet0) unmet_note();
        }
    } else if (!nslots && !nvn_sub_waits) {   // (nothing held and no wait: as it is; its signals are followed)
        if (nvn_sub_events)
            for (int i = 0; i < n; i++) {
                Span s = handle_ops(handles[i]);
                follow(s, 1, queue, NULL);
            }
    } else {
        if (nslots == SLOTS_MAX || (!run_of(queue) && nruns == RUNS_MAX)) force();
        int was_open = nslots > 0, slot = nslots;
        if (!was_open) ep_parts = RT_KNOB_ON(parts_mode()), ep_pre = ep_parts && RT_KNOB_ON(pre_mode());
        ends[slot].ended = 0;
        Run *r = run_of(queue);
        if (r) {   // (behind its queue's held work)
            for (int i = 0; i < n; i++) run_push(r, handle_ops(handles[i]), slot, i + 1 == n);
            if (!n) run_push(r, (Span){0}, slot, 1);
        } else {
            size_t at = out.n;
            run_new_submission(queue, handles, n, slot);
            schedule();
            if (!was_open && !nruns) st_bytes -= out.n - at, out_reset();   // (nothing waited: as it is)
        }
        held = was_open || nruns;
        if (held) {
            unmet_note();
            if (!was_open) st_episodes++;
            st_held++;
            FeSlot *s = calloc(1, sizeof *s);
            if (!s) rt_fatal("nvn: out of memory (held submission)");
            slots[nslots++] = s;
            *fe = s;
            keep(handles, n);
            // (an episode just opened: the stream holds this submission's ops before its wait and nothing else)
            if (!was_open && ep_pre && out.n) {
                *pre_waits = out.waits;
                *pre = stream_handle(NULL, out.n);
                cut_queue = out.queue;   // (the parts go on from it, the queues' states too: cont)
            }
            give_parts();
            if (!nruns) close_episode();
        }
    }
    st_ns[q_fast] += plat_now_ns() - t0, st_n[q_fast]++;
    plat_mutex_unlock(&qo);
    return held;
}

void nvn_qorder_attach(void *fe, void *slot) {
    FeSlot *s = fe;
    plat_mutex_lock(&qo);
    s->slot = slot, s->attached = 1;
    if (s->decided) fill(s);
    plat_mutex_unlock(&qo);
}

void nvn_event_cpu_signal(volatile uint32_t *val) {   // the event's memory is its value again
    plat_mutex_lock(&qo);
    for (int k = 0; k < EV_MAX; k++)
        if (ev[k].val == val) ev[k].v = *val;
    if (nruns) {
        int before = nruns;
        schedule();
        st_cpu += (uint64_t)(before - nruns);
        if (!nruns) close_episode();
    }
    plat_mutex_unlock(&qo);
}
