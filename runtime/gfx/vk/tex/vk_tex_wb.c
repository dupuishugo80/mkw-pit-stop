// CPU reads of GPU-written storage: mirrored textures the GPU rendered into, written back to their storage when the
// CPU reads it (an invalidate, a memcpy, ReadTexels) or waits for their fence (the small ones), and the readback of
// compute-written pitch textures that serves them. From vk_tex_texel.c.
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_tex.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_tex_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- readback of compute-written pitch textures
// MKW's water collision height maps (two 256x256 pitch R16G16B16A16_SNORM textures, 512 KiB, #410) are written by a
// dispatch every frame and go back to their storage at the fence, on the game thread (vk_texture_write_back_small).
// write_back read the image with its own submission and waited for it there; on the PS5 that was most of what the
// write-back cost 2-player split, which is bound by the game thread (roadmap, 18/11/2026). Instead the copy into a
// host-visible buffer of the entry is recorded right after the dispatch, in the replay's command buffer, and the fence
// only copies bytes. The buffer serves a write-back while rb_fence is the submission of the image's last GPU write and
// no other kind of write (render, copy, clear) was recorded in it: chunks of one submission are recorded in parallel,
// so the order their marks take the lock in is not the GPU's. Copies from two dispatches of one submission land in GPU
// order, the later last. The game thread holds the texture lock while it reads the buffer, and the next copy into it is
// recorded under the same lock, so it cannot run before the read is done.
// MKW_TEX_READBACK (default 1; 0: the image read at the fence, as before; "ab").
static int rb_mode = -1;
static int wa_mode = -1;   // MKW_TEX_WB_ASYNC, below
static int wa_on(void) {
    if (wa_mode < 0) wa_mode = rt_knob("TEX_WB_ASYNC", "0");
    return RT_KNOB_ON(wa_mode);
}

// The region write_back copies for a pitch texture: its one level and layer (nl: the NVN level of image level 0).
static int rb_region(const Tex *e, Region *g, NVNcopyRegion *r) {
    const nvn_texdesc *d = &e->t.d;
    uint32_t nl = e->pub.drop;
    view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)nl, .min_layer = 0};
    *r = (NVNcopyRegion){.width = (int)mip(d->width, nl), .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, nl),
                         .depth = 1};
    return region_of(&e->t, &v, r, 0, 0, g);
}

void readback_record_locked(Tex *e, VkCommandBuffer cb) {
    if (rb_mode < 0) rb_mode = rt_knob("TEX_READBACK", "1");
    uint64_t f = e->gpu_fence;
    e->rb_fence = 0;
    if (!cb || !RT_KNOB_ON(rb_mode) || !e->pub.mirrored || !e->gpu_dirty || !f || e->rb_other == f) return;
    const nvn_texdesc *d = &e->t.d;
    if (!nvn_tex_is_linear(d) || d->target == NVN_TEXTURE_TARGET_3D || e->pub.drop || e->f.expand_rgb || e->f.astc_bw ||
        e->f.depth || e->f.stencil)
        return;
    Region g;
    NVNcopyRegion r;
    if (!rb_region(e, &g, &r) || g.nz != 1 || g.bw != 1 || g.bh != 1) return;
    size_t size = g.wb * g.hb;
    if (!size || size > (16u << 20)) return;
    VkCtx *c = vk_ctx();
    if (!e->rb || e->rb_size < size) {
        if (e->rb) vk_defer_buffer(e->rb, e->rba), e->rb = VK_NULL_HANDLE, e->rbp = NULL, e->rb_size = 0;
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &e->rb, &e->rba, &info) != VK_SUCCESS) {
            e->rb = VK_NULL_HANDLE;   // the write-back reads the image at the fence instead
            return;
        }
        e->rbp = info.pMappedData, e->rb_size = size;
    }
    VkBufferImageCopy rg = {.bufferOffset = 0, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, g.level, 0, 1},
                            .imageOffset = {0, 0, 0}, .imageExtent = {(uint32_t)r.width, (uint32_t)r.height, 1}};
    barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, e->rb, 1, &rg);
    // The host reads the buffer after the fence; later commands may write the image again once the copy is done.
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    e->rb_fence = f;
    if (wa_on()) vk_sync_readback_note(f);
}

// write_back from the recorded copy: 1 done, 0 not possible (the image is read instead).
static int rb_ready(const Tex *e, Region *g, NVNcopyRegion *r) {
    if (!e->rb || !e->rb_fence || e->rb_fence != e->gpu_fence || e->rb_other == e->rb_fence) return 0;
    return rb_region(e, g, r) && g->wb * g->hb <= e->rb_size;
}
static int write_back_rb(Tex *e) {
    Region g;
    NVNcopyRegion r;
    if (!rb_ready(e, &g, &r)) return 0;
    vmaInvalidateAllocation(vk_ctx()->vma, e->rba, 0, VK_WHOLE_SIZE);
    uint8_t *buf = e->rbp;
    if (g.row != g.wb) {   // storage_texels takes rows g.row apart
        buf = malloc(g.img);
        if (!buf) return 0;
        for (size_t y = 0; y < g.hb; y++) memcpy(buf + y * g.row, e->rbp + y * g.wb, g.wb);
    }
    int ok = storage_texels(&e->t, &g, &r, buf, 1);
    if (buf != e->rbp) free(buf);
    static volatile int32_t n_rb;
    if (ok) log_limited(&n_rb, "pitch texture %#llx %ux%u written back from the copy recorded after its dispatch (fence %llu)",
                        (unsigned long long)e->pub.addr, e->t.d.width, e->t.d.height, (unsigned long long)e->rb_fence);
    return ok;
}

// ---------------------------------------------------------------- CPU reads of GPU-written storage
// A mirrored texture the GPU rendered into holds its texels in its image only; its storage keeps what the CPU last put
// there. The game may still read that storage with the CPU: TotK moves its generated grass maps between pools with
// memcpy once the GPU is done, and the copy then carried zeros. Such a read writes the image back first.
static void write_back(Tex *e) {
    int ok = 1;
    const nvn_texdesc *d = &e->t.d;
    // The storage is held writable for the whole write-back (plat_mem_back_hold: one protection call for each run of
    // armed pages, prot_watch_hold) instead of taking a write-watch fault on each page the copy reaches. MKW's water
    // collision height maps (two 256x256 pitch textures, 512 KiB, #410) go back at every fence on the game thread, and
    // the watch arms their pages again in between: on the PS5 ~70 page faults or unprotects a frame at ~34-40 us each,
    // while 2-player split is bound by the game thread (COMPUTE_WRITTEN=ab in split: 1.9 ms a frame, 0.8 with this
    // and the runs, ab-split-batch, 18/11/2026). The pages end up marked written either way; gpu_baseline below makes
    // them the image's own bytes.
    int held = plat_mem_back_hold(e->pub.addr, e->t.L.size);
    if (write_back_rb(e)) {
        if (held) plat_mem_back_release(e->pub.addr, e->t.L.size);
        e->gpu_dirty = 0;
        gpu_baseline(e);
        return;
    }
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            uint32_t nl = lv + e->pub.drop;   // the NVN level of image level lv
            view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)nl, .min_layer = (uint16_t)ly};
            NVNcopyRegion r = {.width = (int)mip(d->width, nl),
                               .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, nl),
                               .depth = is3d ? (int)mip(d->depth, nl) : 1};
            Region g;
            if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
            uint8_t *buf = malloc(g.img * (size_t)g.nz);
            if (!buf) rt_fatal("vk: out of memory for a texture write-back");
            if (image_texels(e, &g, &r, buf, 0)) storage_texels(&e->t, &g, &r, buf, 1);
            else ok = 0;
            free(buf);
        }
    if (held) plat_mem_back_release(e->pub.addr, e->t.L.size);
    if (!ok) return;   // a level not read back (no staging): still dirty, written back at the next read
    e->gpu_dirty = 0;
    gpu_baseline(e);   // these storage writes are the image's own bytes, not a CPU write after the render
}

// Mirrored textures overlapping [addr, addr+size) that the GPU wrote since their last write-back.
static int owned_dirty(uint64_t addr, uint64_t size, Tex **hit) {
    int n = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        Tex *e = owned[i];
        if (__atomic_load_n(&e->gpu_dirty, __ATOMIC_RELAXED) && e->pub.addr + e->t.L.size > addr) {
            if (!hit) return 1;
            hit[n++] = e;
        }
    }
    return n;
}

// A storage image may be written by the shaders of the submission being recorded (texture lock held, vk_exec_bind.c
// tex_info). Its storage is not marked GPU-owned: only the write fence for ReadTexels.
void vk_texture_storage_bound_locked(const VkTexImage *img) {
    Tex *e = (Tex *)img;   // pub is the first member
    uint64_t f = vk_exec_recording_fence();
    if (f > e->wr_fence) e->wr_fence = f;
}

uint64_t vk_texture_last_write(const tex_t *t) {
    lock();
    Tex *e = entry_of(t);
    uint64_t f = e ? e->wr_fence : 0;
    unlock();
    return f;
}

size_t vk_texture_texel_span(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img) {
    Region g;
    if (!region_of(t, v, r, row, img, &g)) return 0;
    return (size_t)(g.nz - 1) * g.img + (g.hb - 1) * g.row + g.wb;
}

int vk_texture_cpu_stale(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    plat_mutex_lock_shared(&owned_lock);
    int dirty = owned_dirty(addr, size, NULL);
    plat_mutex_unlock_shared(&owned_lock);
    return dirty;
}

// The newest submission recorded to write a GPU-written mirrored texture overlapping [addr, addr+size); 0: none.
uint64_t vk_texture_dirty_fence(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    lock();
    uint64_t f = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        const Tex *e = owned[i];
        if (!e->gpu_dirty || e->pub.addr + e->t.L.size <= addr) continue;
        if (e->gpu_fence > f) f = e->gpu_fence;
        if (e->wr_fence > f) f = e->wr_fence;
    }
    unlock();
    return f;
}

// The image is the newest content only while nothing wrote the storage since the GPU render: TotK finalizes grass maps,
// reuses their storage for new data and memcpys that data on, and writing the old image back first handed the copy
// a stale map or stale resource bytes (wrong textures in the distance). Every hit is checked before any is written
// back, since a write-back is itself a CPU write to storage another hit may share; the hits then go back oldest render
// first, so where two descriptors share storage the newer render wins.
void vk_texture_write_back(uint64_t addr, uint64_t size) {
    lock();
    Tex **hit = malloc(sizeof *hit * (size_t)(nowned + 1));
    if (!hit) rt_fatal("vk: out of memory for a texture write-back");
    int n = owned_dirty(addr, size, hit), k = 0;   // owned[] cannot change while tex_lock is held
    for (int i = 0; i < n; i++) {
        if (rewritten_since_gpu(hit[i])) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    for (int i = 0; i < k; i++) write_back(hit[i]);
    for (int i = 0; i < k; i++) perf_count(PERF_CNT_WB);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    free(hit);
    unlock();
}

// TotK's grass system renders a 128x128 RGBA8 map of cut and trampled grass into a CPU-cached pool every frame and its
// CPU code reads the pool bytes without nvnMemoryPoolInvalidateMappedRange (cut reactions: blades, insects, the cut
// itself). On the Switch the bytes are there once the frame's fence has passed. So when the
// CPU waits for a fence, mirrored targets up to WB_SMALL bytes rendered by work up to that fence go back to their
// storage, unless the CPU rewrote it since. Larger targets still go back on an invalidate, memcpy or ReadTexels.
// Pitch textures go back at the fence whatever their size (wb_at_fence). MKW fills, on the GPU, three pitch RGBA16F
// textures for each animation of its instanced characters (scale, rotation, translation: 8x1218 texels, 0x80 bytes a
// row, 152 KiB each) and its CPU code reads the pool bytes with plain loads, every frame, for each bone (1.8.0:
// main+0x42bea0). Left on the GPU, the storage stayed as the heap had it: zeros gave the bones scale 0 and stale bytes
// gave huge matrices, the giant triangles over Shy Guy Bazaar (#72; free roam there, the same drive: 17 of 600 frames
// wrong, then 0).
int vk_texture_small_dirty(uint64_t fence) {
    if (!__atomic_load_n(&small_pending, __ATOMIC_ACQUIRE)) return 0;
    // The helper's write-backs are complete when it raises small_oldest: nothing up to fence is left, and the caller
    // does not take the texture lock (which the replay's checks hold) to find that out.
    return !wa_on() || __atomic_load_n(&small_oldest, __ATOMIC_ACQUIRE) <= fence;
}

static void small_oldest_locked(void) {
    uint64_t f = UINT64_MAX;
    for (int i = 0; i < nowned; i++)
        if (owned[i]->gpu_dirty && owned[i]->gpu_fence < f && wb_at_fence(&owned[i]->t.d, owned[i]->t.L.size)) f = owned[i]->gpu_fence;
    __atomic_store_n(&small_oldest, f, __ATOMIC_RELEASE);
}

int vk_texture_write_back_small(uint64_t fence, int read_images) {
    lock();
    __atomic_store_n(&small_pending, 0, __ATOMIC_RELAXED);
    plat_mutex_lock_shared(&owned_lock);
    int n = 0, later = 0;
    for (int i = 0; i < nowned; i++) n += owned[i]->gpu_dirty && wb_at_fence(&owned[i]->t.d, owned[i]->t.L.size);
    Tex **hit = n ? malloc(sizeof *hit * (size_t)n) : NULL;
    if (n && !hit) rt_fatal("vk: out of memory for a texture write-back");
    n = 0;
    for (int i = 0; i < nowned; i++) {
        Tex *e = owned[i];
        if (!e->gpu_dirty || !wb_at_fence(&e->t.d, e->t.L.size)) continue;
        if (e->gpu_fence > fence) later = 1;
        else hit[n++] = e;
    }
    plat_mutex_unlock_shared(&owned_lock);
    if (later) __atomic_store_n(&small_pending, 1, __ATOMIC_RELEASE);
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (rewritten_since_gpu(hit[i])) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 0; i < k && !read_images; i++) {
        Region g;
        NVNcopyRegion r;
        if (rb_ready(hit[i], &g, &r)) continue;
        __atomic_store_n(&small_pending, 1, __ATOMIC_RELEASE);   // (still dirty)
        free(hit);
        unlock();
        return 0;
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    for (int i = 0; i < k; i++) write_back(hit[i]);
    for (int i = 0; i < k; i++) perf_count(PERF_CNT_WB);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    static volatile int32_t n_pitch;
    for (int i = 0; i < k; i++)
        if (hit[i]->t.L.size > WB_SMALL)
            log_limited(&n_pitch, "pitch texture %#llx %ux%u format %#x (%llu bytes) written back to its storage at fence %llu",
                        (unsigned long long)hit[i]->pub.addr, hit[i]->t.d.width, hit[i]->t.d.height, hit[i]->t.d.format,
                        (unsigned long long)hit[i]->t.L.size, (unsigned long long)fence);
    free(hit);
    small_oldest_locked();
    unlock();
    return 1;
}

// ---------------------------------------------------------------- the helper (MKW_TEX_WB_ASYNC)
// MKW_TEX_WB_ASYNC (default 0, 1 in the PS5 profile; "ab"): the copies recorded after a dispatch
// (readback_record_locked) go back to their storage on a thread of their own once the part of the submission that holds
// them is done, not on the game's main thread at its fence wait. In 4-player split the wait's write-back is ~1.5 ms of
// a ~35 ms frame, all of it with the GPU idle and nothing sent (PS5, 28-29/12/2026): MKW 1.9.0's main submission m
// writes four such maps (one is 512 KiB) and it waits for m+1, which ends only 1.2 ms after m, while m's first part
// ends ~23 ms before m does. On the console the GPU stores the texels in the pool as the dispatch runs, so storage that
// has them before the fence is what the game sees there; it must not have them late, so the fence wait still writes
// back whatever is left (vk_be_cpu_synced), waiting for the texture lock while the helper is at it.
// The helper takes only what cannot come out differently from the fence's order:
// - it waits until the submission is recorded and sent whole: no later write of the texture in it is unknown;
// - the readback must follow the image's last write (rb_ready) of that submission, not a newer one;
// - no other texture with a write-back to come shares the bytes (vk_texture_write_back's order, oldest render first);
// - no GPU buffer write not copied back yet touches its watch pages (vk_mem_gpu_may_write): its bytes would go over
//   these at the fence, and the hold would lift the early-read watch (mem_early_resolve_hold) before they are there.
//   Those textures are taken once the fence is done instead, as the fence wait would.
enum { WA_JOBS = 16, WA_TEX = 16 };
typedef struct { uint64_t fence, part; } WaJob;
static PlatMutex wa_lock = PLAT_MUTEX_INIT;   // innermost: taken under the texture lock, never held while taking it
static PlatCond wa_cv = PLAT_COND_INIT;
static WaJob wa_job[WA_JOBS];                 // wa_lock: by submission, oldest first
static int wa_n, wa_stop;
static PlatThread *wa_thread;
enum { WA_EARLY, WA_FENCE, WA_OVERLAP, WA_REWRITTEN, WA_DROPPED, WA_CNT };   // the helper thread's; WA_DROPPED wa_lock's
static uint64_t wa_cnt[WA_CNT], wa_ns, wa_jobs;

typedef struct { uint64_t addr, size; } WaTex;

// The next texture from *at on that submission f's copy can bring up to date (texture lock held).
static Tex *wa_next(uint64_t f, int *at) {
    Region g;
    NVNcopyRegion r;
    while (*at < nowned) {
        Tex *e = owned[(*at)++];
        if (e->gpu_dirty && e->gpu_fence == f && wb_at_fence(&e->t.d, e->t.L.size) && rb_ready(e, &g, &r)) return e;
    }
    return NULL;
}

static int wa_shared(const Tex *t) {   // another dirty texture over t's bytes
    uint64_t lo = t->pub.addr, hi = lo + t->t.L.size;
    for (int i = owned_lower(lo > max_owned ? lo - max_owned : 0); i < nowned && owned[i]->pub.addr < hi; i++)
        if (owned[i] != t && owned[i]->gpu_dirty && owned[i]->pub.addr + owned[i]->t.L.size > lo) return 1;
    return 0;
}

// Writes back what submission f's copies hold; synced: f's side effects ran (vk_sync_fence_done). Returns how many are
// left for then because of GPU buffer writes on their pages.
static int wa_write(uint64_t f, int synced) {
    WaTex c[WA_TEX];
    int n = 0, at = 0, left = 0;
    Tex *e;
    lock();
    while (n < WA_TEX && (e = wa_next(f, &at))) c[n++] = (WaTex){e->pub.addr, e->t.L.size};
    unlock();
    // Outside the texture lock: vk_mem_gpu_may_write takes the shadow lock. Every write of f and before was noted when
    // it was recorded; one of a later submission noted from here on is as at the fence wait.
    uint64_t pg = plat_mem_watch_page();
    for (int i = 0; i < n && !synced && vk_mem_shadow_on(); i++) {
        uint64_t lo = c[i].addr & ~(pg - 1), hi = (c[i].addr + c[i].size + pg - 1) & ~(pg - 1);
        if (vk_mem_gpu_may_write(lo, hi - lo)) c[i].size = 0, left++;
    }
    if (n == left) return left;
    lock();
    at = 0;
    while ((e = wa_next(f, &at))) {
        int k = 0;
        while (k < n && (c[k].addr != e->pub.addr || c[k].size != e->t.L.size)) k++;
        if (k == n) continue;
        if (wa_shared(e)) { wa_cnt[WA_OVERLAP]++; continue; }
        if (rewritten_since_gpu(e)) { wa_cnt[WA_REWRITTEN]++; continue; }   // the fence wait drops the render
        write_back(e);
        perf_count(PERF_CNT_WB);
        wa_cnt[synced ? WA_FENCE : WA_EARLY]++;
    }
    small_oldest_locked();
    unlock();
    return left;
}

static void wa_log(void) {
    rt_log("vk: write-back helper over %llu submissions: %llu textures back once their part was done, %llu once the fence "
           "was; left to the fence wait: %llu sharing bytes, %llu rewritten by the CPU, %llu submissions in a full queue; "
           "%.2f ms a submission (MKW_TEX_WB_ASYNC)", (unsigned long long)wa_jobs, (unsigned long long)wa_cnt[WA_EARLY],
           (unsigned long long)wa_cnt[WA_FENCE], (unsigned long long)wa_cnt[WA_OVERLAP],
           (unsigned long long)wa_cnt[WA_REWRITTEN], (unsigned long long)__atomic_load_n(&wa_cnt[WA_DROPPED], __ATOMIC_RELAXED),
           wa_jobs ? (double)wa_ns / 1e6 / (double)wa_jobs : 0.0);
    wa_jobs = wa_ns = 0;
    for (int i = 0; i < WA_DROPPED; i++) wa_cnt[i] = 0;
}

static void wa_main(void *arg) {
    (void)arg;
    plat_mutex_lock(&wa_lock);
    for (;;) {
        while (!wa_stop && !wa_n) plat_cond_wait(&wa_cv, &wa_lock);
        if (wa_stop) break;
        uint64_t f = wa_job[0].fence;
        plat_mutex_unlock(&wa_lock);
        int sent = vk_sync_issued_wait(f, 100000000ull);   // 100 ms: the stop is seen between waits
        plat_mutex_lock(&wa_lock);
        if (!sent || !wa_n || wa_job[0].fence != f) continue;
        uint64_t part = wa_job[0].part;   // the last one: nothing of f is recorded any more
        memmove(wa_job, wa_job + 1, sizeof *wa_job * (size_t)--wa_n);
        plat_mutex_unlock(&wa_lock);
        vk_sync_part_wait(part);
        uint64_t t0 = plat_now_ns(), t1;
        int left = wa_write(f, 0);
        t1 = plat_now_ns(), wa_ns += t1 - t0;
        if (left && vk_sync_done_wait(f, 1000000000ull)) t0 = plat_now_ns(), wa_write(f, 1), wa_ns += plat_now_ns() - t0;
        if (++wa_jobs >= 600) wa_log();
        plat_mutex_lock(&wa_lock);
    }
    plat_mutex_unlock(&wa_lock);
}

void vk_texture_readbacks_sent(uint64_t fence, uint64_t part) {
    plat_mutex_lock(&wa_lock);
    if (!wa_thread && !wa_stop) {
        wa_thread = plat_thread_new(wa_main, NULL, "vk writeback");
        if (!wa_thread) wa_stop = 1;   // the fence wait does it all
        rt_log("vk: copies recorded after a dispatch go back to storage on a thread of their own%s (MKW_TEX_WB_ASYNC)",
               wa_stop ? ": the thread did not start" : wa_mode == 2 ? " in the B blocks" : "");
    }
    if (!wa_stop) {
        int i = 0;
        while (i < wa_n && wa_job[i].fence != fence) i++;
        if (i == wa_n) {
            if (wa_n == WA_JOBS) {
                memmove(wa_job, wa_job + 1, sizeof *wa_job * (size_t)--wa_n), i--;
                __atomic_add_fetch(&wa_cnt[WA_DROPPED], 1, __ATOMIC_RELAXED);
            }
            wa_job[wa_n++] = (WaJob){fence, part};
        } else if (part > wa_job[i].part) {
            wa_job[i].part = part;
        }
        plat_cond_broadcast(&wa_cv);
    }
    plat_mutex_unlock(&wa_lock);
}

void vk_texture_wb_async_stop(void) {   // every submission is done
    plat_mutex_lock(&wa_lock);
    PlatThread *t = wa_thread;
    wa_thread = NULL, wa_stop = 1, wa_n = 0;
    plat_cond_broadcast(&wa_cv);
    plat_mutex_unlock(&wa_lock);
    if (!t) return;
    plat_thread_join(t);
    if (wa_jobs) wa_log();
}
