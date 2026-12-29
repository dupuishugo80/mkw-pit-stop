// The rules of MKW_BARRIER_LEAN (runtime/gfx/vk/device/vk_lean.h) on random recordings: see test_barrier_lean.py.
// The model keeps, for two command buffers recorded in turns on one thread (the replay's and an upload batch), whether
// anything but shaders and render backends wrote since the last barrier. "bad" leaves one copy unmarked: must fail.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_lean.h"

#define FAIL(...) return printf("seed %u step %d: ", seed, i), printf(__VA_ARGS__), puts(""), 1

int main(int argc, char **argv) {
    int bad = argc > 1 && !strcmp(argv[1], "bad");
    VkCommandBuffer ex = (VkCommandBuffer)(uintptr_t)16, up = (VkCommandBuffer)(uintptr_t)32;
    long kept = 0, whole_n = 0, ends = 0, owed = 0;
    for (unsigned seed = 1; seed <= 4000; seed++) {
        srand(seed);
        VkLean l;
        memset(&l, 0xff, sizeof l);   // what an earlier command buffer with the same handle left
        vk_lean_reset(&l);
        int first = 1, wrote = 0, last_lean = 0, after = 1, dropped = 0;   // after: something recorded since the barrier
        for (int i = 0; i < 200; i++) {
            int what = rand() % 100, end = what >= 97;
            if (what < 45) { after = 1; continue; }                      // draws, dispatches
            if (what < 55) {                                             // a copy, a clear, a fill, a layout change
                wrote = after = 1;
                if (bad && !dropped && !first) dropped = 1;
                else vk_lean_mark(&l, ex);
                continue;
            }
            if (what < 62) { vk_lean_mark(&l, up); continue; }           // an upload batch's copy
            int layout = what < 66;
            if (!after && !layout && !(end && vk_lean_owes(&l, ex))) {   // left out: nothing to order
                if (end && last_lean) FAIL("a recording ends behind a barrier that kept L2");
                if (!end) continue;
            } else {
                owed += !after && end;
                int lean = vk_lean_may(&l, ex, end || layout);
                if (lean && (first || wrote || end || layout))
                    FAIL("L2 kept: first %d wrote %d end %d layout %d", first, wrote, end, layout);
                if (!lean && !(first || wrote || end || layout)) FAIL("L2 emptied for nothing");
                if (vk_lean_src(lean) != (lean ? 0 : VK_ACCESS_2_MEMORY_WRITE_BIT)) FAIL("source access");
                vk_lean_done(&l, ex, lean);
                kept += lean, whole_n += !lean, last_lean = lean, first = wrote = after = 0;
            }
            if (end) {   // the next command buffer has the same handle
                ends++, vk_lean_reset(&l), first = after = 1, wrote = last_lean = 0;
                if (vk_lean_owes(&l, ex)) FAIL("a new recording owes a barrier");
            }
        }
    }
    if (!kept || !whole_n || !ends || !owed) return puts("a case never came up"), 1;
    printf("ok: %ld kept L2, %ld whole, %ld ends, %ld of them right after a lean barrier\n", kept, whole_n, ends, owed);
    return 0;
}
