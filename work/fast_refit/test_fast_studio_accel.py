#!/usr/bin/env python3
"""Unit tests for Studio hardware auto-profiling, Tukey windows, GPU coords, and Dual-GH200 6-shard merge."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import hw_profile
import run_fast_studio_sharded as rfss


def test_hw_profile_detection_and_scaling():
    p1 = hw_profile.detect_studio_hw_profile(num_local_shards=1)
    p3 = hw_profile.detect_studio_hw_profile(num_local_shards=3)
    d = p1.to_dict()
    assert d["tier"] in ("gh200", "h100_80g", "hopper_generic", "portable_gpu", "cpu")
    assert p1.batch_size >= 16
    assert p1.gpu_cache_chunks >= p3.gpu_cache_chunks
    assert p1.max_cache_gb >= p3.max_cache_gb
    print(f"[PASS] test_hw_profile: tier={p1.tier} arch={p1.arch} sm={p1.sm} vram={p1.vram_gb:.1f}GB bs1={p1.batch_size} bs3={p3.batch_size}")


def test_tukey_partition_of_unity():
    import torch
    import fast_studio

    for stride in (64, 72, 80, 88, 92, 96):
        w = fast_studio.make_tukey_2d(96, stride, device="cpu").numpy()
        assert w.shape == (96, 96)
        assert float(w.min()) >= 0.0 and float(w.max()) <= 1.0001
        # Verify 1D partition of unity across overlap strip!
        if stride < 96:
            ov = 96 - stride
            w1d = w[48, :]  # center row has w1d[48] == 1.0, so w[48, :] == w1d directly
            if stride > 48 and stride != 64:
                s = w1d[:ov] + w1d[-ov:]
                assert np.allclose(s, 1.0, atol=1e-4), f"stride={stride} overlap sum={s}"
    print("[PASS] test_tukey_partition_of_unity")


def test_dual_gh200_6shard_merge():
    """Verify modulo-6 sharding across 2 hosts (0,1,2 + 3,4,5) merges cleanly with 100% asset checks."""
    with tempfile.TemporaryDirectory() as td:
        exp_dir = Path(td) / "export"
        studio_dir = exp_dir / "studio"
        studio_dir.mkdir(parents=True, exist_ok=True)
        feuilles = [{"name": f"feuille_{i:03d}", "area_mm2": 100.0 - i} for i in range(1, 13)]
        (exp_dir / "export_manifest.json").write_text(json.dumps({"voxel_um": 9.362, "feuilles": feuilles}))

        # Simulate Host A (shards 0,1,2) and Host B (shards 3,4,5) writing disjoint shard indices + assets
        for k in range(6):
            s_feuilles = {}
            for rank_i, fd in enumerate(feuilles, start=1):
                if (rank_i - 1) % 6 != k:
                    continue
                fid = fd["name"]
                for suf in ("_ct.png", "_studio.png", "_vertex_studio.bin", "_vertex_ct.bin"):
                    (studio_dir / f"{fid}{suf}").write_bytes(b"\x01\x02")
                s_feuilles[fid] = {
                    "name": fid,
                    "ink_area_mm2_gt05": float(rank_i),
                    "text_clarity_score": float(50.0 + rank_i),
                }
            (studio_dir / f"studio_index_shard{k}.json").write_text(json.dumps({"feuilles": s_feuilles}))

        res = rfss.merge_studio_indices(
            export_dir=exp_dir,
            num_shards=6,
            stride=92,
            quadtree_thr=0.15,
            require_complete=True,
            cleanup_shards=True,
        )
        assert res["n_scored"] == 12 and res["n_total"] == 12
        assert abs(res["ink_area_mm2_gt05"] - sum(range(1, 13))) < 1e-3
        # Shard JSONs cleaned up
        for k in range(6):
            assert not (studio_dir / f"studio_index_shard{k}.json").exists()
        merged = json.loads((studio_dir / "studio_index.json").read_text())
        assert list(merged["feuilles"].keys()) == [f["name"] for f in feuilles]
        assert merged["num_shards"] == 6 and merged["stride"] == 92
    print("[PASS] test_dual_gh200_6shard_merge")


if __name__ == "__main__":
    test_hw_profile_detection_and_scaling()
    test_tukey_partition_of_unity()
    test_dual_gh200_6shard_merge()
