#!/usr/bin/env python3
"""Unit tests for `/dev/shm` RAM-streaming backpressure guard in `infer_fused.py`."""
from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from infer_fused import _wait_for_ram_stream_headroom

GIB = 1024 ** 3


def _du(total_gib: float, used_gib: float) -> shutil._ntuple_diskusage:
    total = int(total_gib * GIB)
    used = int(used_gib * GIB)
    free = max(0, total - used)
    return shutil._ntuple_diskusage(total, used, free)


class _FakeThread:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    def is_alive(self) -> bool:
        return self.alive


class TestRamBackpressure(unittest.TestCase):
    def test_no_wait_when_headroom_sufficient(self) -> None:
        sleeps = []
        waited = _wait_for_ram_stream_headroom(
            Path("/dev/shm/test"),
            streamer_thread=_FakeThread(True),
            streamer_result={},
            disk_usage_fn=lambda _: _du(216.0, 120.0),  # 96 GiB free, 55.6% used
            sleep_fn=lambda s: sleeps.append(s),
            time_fn=lambda: 0.0,
        )
        self.assertEqual(waited, 0.0)
        self.assertEqual(sleeps, [])

    def test_waits_until_free_and_used_recover(self) -> None:
        # Simulate 216 GiB /dev/shm: starts at 185 GiB used (31 GiB free, 85.6%),
        # then drops to 176 GiB used (40 GiB free, 81.5% -> still > 80%),
        # then drops to 160 GiB used (56 GiB free, 74.1% -> cleared).
        seq = [_du(216.0, 185.0), _du(216.0, 176.0), _du(216.0, 160.0)]
        idx = {"i": 0}
        clock = {"t": 100.0}
        sleeps = []

        def fake_du(_):
            i = min(idx["i"], len(seq) - 1)
            idx["i"] += 1
            return seq[i]

        def fake_sleep(s: float) -> None:
            sleeps.append(s)
            clock["t"] += s

        waited = _wait_for_ram_stream_headroom(
            Path("/dev/shm/test"),
            streamer_thread=_FakeThread(True),
            streamer_result={},
            streamer=SimpleNamespace(in_flight={"c1": 1}, completed_records={}, n_chunks_unlinked=0),
            min_free_gib=36.0,
            max_used_frac=0.80,
            poll_sec=2.0,
            disk_usage_fn=fake_du,
            sleep_fn=fake_sleep,
            time_fn=lambda: clock["t"],
        )
        self.assertEqual(sleeps, [2.0, 2.0])
        self.assertAlmostEqual(waited, 4.0)

    def test_breaks_when_streamer_thread_exits(self) -> None:
        thr = _FakeThread(True)
        clock = {"t": 0.0}
        sleeps = []

        def fake_sleep(s: float) -> None:
            sleeps.append(s)
            clock["t"] += s
            if len(sleeps) >= 2:
                thr.alive = False

        waited = _wait_for_ram_stream_headroom(
            Path("/dev/shm/test"),
            streamer_thread=thr,
            streamer_result={},
            poll_sec=2.0,
            disk_usage_fn=lambda _: _du(216.0, 195.0),
            sleep_fn=fake_sleep,
            time_fn=lambda: clock["t"],
        )
        self.assertEqual(len(sleeps), 2)
        self.assertAlmostEqual(waited, 4.0)

    def test_breaks_when_streamer_errors(self) -> None:
        res = {}
        clock = {"t": 0.0}
        sleeps = []

        def fake_sleep(s: float) -> None:
            sleeps.append(s)
            clock["t"] += s
            res["error"] = RuntimeError("boom")

        waited = _wait_for_ram_stream_headroom(
            Path("/dev/shm/test"),
            streamer_thread=_FakeThread(True),
            streamer_result=res,
            poll_sec=2.0,
            disk_usage_fn=lambda _: _du(216.0, 195.0),
            sleep_fn=fake_sleep,
            time_fn=lambda: clock["t"],
        )
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(waited, 2.0)

    def test_deadlock_guard_breaks_when_streamer_idle_without_progress(self) -> None:
        # Streamer has 0 in-flight cubes and frees nothing -> must break after idle_timeout_s
        # so the GPU can complete the macro-tile needed to unlock the next slab wave.
        clock = {"t": 0.0}
        sleeps = []
        streamer = SimpleNamespace(in_flight={}, completed_records={}, n_chunks_unlinked=0)

        def fake_sleep(s: float) -> None:
            sleeps.append(s)
            clock["t"] += s

        waited = _wait_for_ram_stream_headroom(
            Path("/dev/shm/test"),
            streamer_thread=_FakeThread(True),
            streamer_result={},
            streamer=streamer,
            poll_sec=2.0,
            idle_timeout_s=6.0,
            disk_usage_fn=lambda _: _du(216.0, 190.0),
            sleep_fn=fake_sleep,
            time_fn=lambda: clock["t"],
        )
        self.assertEqual(sleeps, [2.0, 2.0, 2.0])
        self.assertAlmostEqual(waited, 6.0)


if __name__ == "__main__":
    unittest.main()
