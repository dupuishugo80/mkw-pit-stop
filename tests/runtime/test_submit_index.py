"""Check MKW_SUBMIT_INDEX (runtime/gfx/nvn/api/nvn_api_cmd.c): a submit that reads only the records its recording's
list names does exactly what the walk of every record does.

Why: in 3-4 player races a submit walked ~10 MiB of records a frame before the frame's replay could start
(27/12/2026). A record missing from the list would leave a texture handle or a watched buffer of the frame before.
t_submit_index.c compares both ways on random recordings under ASan/UBSan; its negative control drops one record kind
from the lists and must fail.
Run: uv run pytest tests/runtime/test_submit_index.py (skipped as test_nvn_burst.py, whose stubs it uses)
"""

from test_nvn_burst import HERE, _cc, _flags, _need_vma, _run, subprocess


def test_submit_index(tmp_path):
    cc = _cc()
    _need_vma()
    exe = tmp_path / "t_submit_index"
    r = subprocess.run(
        [cc, *_flags(tmp_path), str(HERE / "t_submit_index.c"), "-o", str(exe)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr[-4000:]
    out = _run(exe)
    assert out.returncode == 0 and out.stdout.startswith("ok"), out.stdout + out.stderr[-4000:]
    bad = _run(exe, "drop")
    assert bad.returncode == 1 and "differ" in bad.stdout, bad.stdout + bad.stderr[-4000:]
