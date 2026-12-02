#!/usr/bin/env python3
"""Unit tests for hardware auto-detection profiles (GH200 vs H100 vs generic vs CPU fallback)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import hw_profile as hp


class TestHardwareProfile(unittest.TestCase):
    def test_gh200_auto_detection(self):
        hw = hp.HardwareInfo(
            arch="aarch64",
            cpu_cores=64,
            ram_gib=525.0,
            shm_gib=256.0,
            n_gpus=1,
            gpu_name="NVIDIA GH200 480GB",
            sm_major=9,
            sm_minor=0,
            vram_gib=97.9,
        )
        self.assertTrue(hw.is_gh200)
        self.assertTrue(hw.is_hopper_or_newer)
        prof = hp.select_machine_profile(hw)
        self.assertEqual(prof.name, "gh200")
        self.assertTrue(prof.use_hopper_sm90)
        self.assertTrue(prof.use_fp8_capable)
        self.assertTrue(prof.use_shm_streaming)
        self.assertFalse(prof.train_grad_ckpt)
        self.assertEqual(prof.infer_batch_size, 16)
        self.assertEqual(prof.studio_batch_size, 80)
        self.assertEqual(prof.studio_shards_per_gpu, 3)
        self.assertEqual(prof.stream_jobs, 8)
        self.assertEqual(prof.stream_max_cpu_threads, 64)
        self.assertEqual(prof.mine_workers, 56)

    def test_h100_x86_80gb_fallback(self):
        hw = hp.HardwareInfo(
            arch="x86_64",
            cpu_cores=32,
            ram_gib=256.0,
            shm_gib=64.0,
            n_gpus=1,
            gpu_name="NVIDIA H100 80GB HBM3",
            sm_major=9,
            sm_minor=0,
            vram_gib=79.6,
        )
        self.assertFalse(hw.is_gh200)
        self.assertTrue(hw.is_hopper_or_newer)
        prof = hp.select_machine_profile(hw)
        self.assertEqual(prof.name, "h100")
        self.assertTrue(prof.use_hopper_sm90)
        self.assertTrue(prof.use_fp8_capable)
        self.assertTrue(prof.train_grad_ckpt)
        self.assertEqual(prof.infer_batch_size, 16)
        self.assertEqual(prof.studio_shards_per_gpu, 2)

    def test_ampere_and_small_gpu_portable_fallback(self):
        hw_a100_40 = hp.HardwareInfo(
            arch="x86_64",
            cpu_cores=16,
            ram_gib=64.0,
            shm_gib=8.0,
            n_gpus=1,
            gpu_name="NVIDIA A100-PCIE-40GB",
            sm_major=8,
            sm_minor=0,
            vram_gib=39.5,
        )
        prof40 = hp.select_machine_profile(hw_a100_40)
        self.assertEqual(prof40.name, "generic")
        self.assertFalse(prof40.use_hopper_sm90)
        self.assertFalse(prof40.use_fp8_capable)
        self.assertFalse(prof40.use_shm_streaming)
        self.assertEqual(prof40.cpp_march_flag, "-O3")
        self.assertTrue(prof40.train_grad_ckpt)
        self.assertEqual(prof40.infer_batch_size, 8)
        self.assertEqual(prof40.studio_shards_per_gpu, 1)

        hw_24 = hp.HardwareInfo(
            arch="x86_64",
            cpu_cores=8,
            ram_gib=32.0,
            shm_gib=4.0,
            n_gpus=1,
            gpu_name="NVIDIA GeForce RTX 4090",
            sm_major=8,
            sm_minor=9,
            vram_gib=24.0,
        )
        prof24 = hp.select_machine_profile(hw_24)
        self.assertEqual(prof24.name, "generic")
        self.assertEqual(prof24.infer_batch_size, 4)
        self.assertEqual(prof24.train_batch_size, 2)
        self.assertEqual(prof24.studio_batch_size, 16)

    def test_cpu_only_and_explicit_override(self):
        hw_cpu = hp.HardwareInfo(
            arch="arm64",
            cpu_cores=12,
            ram_gib=32.0,
            shm_gib=0.0,
            n_gpus=0,
            gpu_name="none",
            sm_major=0,
            sm_minor=0,
            vram_gib=0.0,
        )
        prof_cpu = hp.select_machine_profile(hw_cpu)
        self.assertEqual(prof_cpu.name, "cpu")
        self.assertFalse(prof_cpu.use_hopper_sm90)
        self.assertFalse(prof_cpu.use_shm_streaming)

        # Force portable generic fallback even on GH200 hardware
        hw_gh = hp.HardwareInfo("aarch64", 64, 525.0, 256.0, 1, "NVIDIA GH200 480GB", 9, 0, 97.9)
        prof_forced = hp.select_machine_profile(hw_gh, override="generic")
        self.assertEqual(prof_forced.name, "generic")
        self.assertFalse(prof_forced.use_hopper_sm90)
        self.assertFalse(prof_forced.use_fp8_capable)
        self.assertFalse(prof_forced.use_shm_streaming)


if __name__ == "__main__":
    unittest.main()
