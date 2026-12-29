"""Check MKW_BARRIER_LEAN: which of the replay's barriers may leave the GPU's L2 cache alone.

Why: a barrier that keeps L2 where it must not gives stale textures or buffers, on one console, now and then. The rules
(runtime/gfx/vk/device/vk_lean.h) run on random recordings under ASan+UBSan, with a negative control. The rest reads the
source: every command that writes other than through shaders or render backends must note it, and the last barrier of
every recording must be a whole one. What the console's driver does with such a barrier is not tested here.
Run: uv run pytest tests/runtime/test_barrier_lean.py
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GFX = ROOT / "runtime/gfx/vk"
WRITES = [
    "BlitImage", "ClearColorImage", "ClearDepthStencilImage", "CopyBuffer", "CopyBufferToImage", "CopyImage",
    "CopyImageToBuffer", "FillBuffer", "ResolveImage", "PipelineBarrier2",
]  # fmt: skip
SHADERS = r"(Draw\w*|Dispatch\w*|Begin\w+|End\w+|Bind\w+|Push\w+|Set\w+|ClearAttachments)"
CPU_ONLY = r"(WriteTimestamp2?|ResetQueryPool)"  # query memory, read by the CPU


def test_rules(tmp_path):
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("no C compiler")
    exe = tmp_path / "t"
    src = Path(__file__).with_name("t_barrier_lean.c")
    flags = ["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined"]
    # the build's sysroot (this checkout's, or the main one's above build/<worktree>) or the system's headers
    roots = [d / "build/sysroot/usr/include" for d in (ROOT, *ROOT.parents[:3])]
    inc = tmp_path / "inc"
    inc.mkdir()
    for d in roots:
        if (d / "vulkan/vulkan.h").exists():  # those alone: the sysroot's libc stays out
            for sub in ("vulkan", "vk_video"):
                if (d / sub).exists():
                    (inc / sub).symlink_to(d / sub)
            break
    incs = [f"-I{GFX / 'device'}", f"-I{inc}"]
    r = subprocess.run([cc, *flags, *incs, str(src), "-o", str(exe)], capture_output=True, text=True)
    if "vulkan/vulkan.h" in r.stderr:
        pytest.skip("no Vulkan headers")
    assert r.returncode == 0, r.stderr
    good = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    assert good.returncode == 0 and good.stdout.startswith("ok"), good.stdout + good.stderr
    bad = subprocess.run([exe, "bad"], capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1 and "L2 kept" in bad.stdout, bad.stdout + bad.stderr


def _body(text: str, name: str) -> str:
    """The wrapper's source: its own function, or the macro that makes it."""
    m = re.search(rf"^void rc_vkCmd{name}\(.*?^}}", text, re.S | re.M)
    if m:
        return m[0]
    m = re.search(rf"^(\w+)\({name},", text, re.M)
    assert m, f"no wrapper of vkCmd{name}"
    return re.search(rf"^#define {m[1]}\(.*?[^\\]\n", text, re.S | re.M)[0]


def test_every_write_is_noted():
    rec = (GFX / "device/vk_rec.c").read_text() + (GFX / "device/vk_rec_cmds.c").read_text()
    for name in WRITES:
        assert "vk_lean_mark(&vk_lean, cb)" in _body(rec, name), f"vkCmd{name} is not noted for the next barrier"
    listed = set(re.findall(r"^    X\((\w+),", (GFX / "device/vk_rec.h").read_text(), re.M))
    rest = {n for n in listed if n not in WRITES and not re.fullmatch(SHADERS, n) and not re.fullmatch(CPU_ONLY, n)}
    assert not rest, f"new commands: do they write past the shaders? {rest}"
    used = set()
    for p in [*GFX.rglob("*.c"), *GFX.rglob("*.cpp"), *GFX.rglob("*.h")]:
        used |= set(re.findall(r"\bvkCmd(\w+)\(", p.read_text()))
    unknown = {n for n in used - listed if not re.fullmatch(SHADERS, n)}
    assert not unknown, f"commands with no wrapper in vk_rec.h: {unknown}"


def test_recordings_end_whole():
    text = (GFX / "exec/vk_exec.c").read_text()
    assert "    if (ex->recorded) vk_exec_barrier(ex);" not in text
    assert text.count("if (ex->recorded) vk_exec_barrier_whole(ex);") == 2  # a submission, a chunk
