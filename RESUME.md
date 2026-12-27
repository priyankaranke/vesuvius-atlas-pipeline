# PHerc0257 Full-Scroll & Stage 2 v3 — Resume State

**Paused cleanly on:** `2026-11-28 11:05 PST` (`19:05 UTC`)
**GH200 Host:** `ubuntu@<HOST_A_PUBLIC_IP>` (`~/.ssh/<your-ssh-key.pem>`, `IdentitiesOnly=yes`)

---

## 1. GH200 Machine State at Pause

- **GPU (`nvidia-smi`)**: **0% utilization**, **0 of our GPU processes** (`21,311 / 97,871 MiB` total used solely by user's pre-existing `PID 2828423` `msrv.py` at 0% util; **`~76.6 GiB` VRAM free**).
- **CPU**: Load average `1.67` on 64 cores; **0 heavy CPU jobs**.
- **Disk (`/dev/vda1`)**: **`1.2 TB` free** (`2.8T / 3.9T` used, `71%`).
- **Active `tmux` sessions**: Only `dashboard` (`PID 3174553`, `0` GPU VRAM, `0.2%` CPU, `892 MB` RAM = `0.1%` of 525 GiB) serving `http://localhost:8910` (all 6 tracks live, including **150 Studio-scored Track C sheets** + **11 Studio-scored Track B sheets**).
- **Swarm timers**: All cancelled (`0` active timers).

---

## 2. Preserved Checkpoints on GH200 (`/home/ubuntu/qual-reverse-eng/runs/`)

### Completed & Verified (`demo_slab`: `Z=[9600,15360), Y=[1280,7680), X=[1664,7040)`)
- `pherc0257_demo_slab_stage1.zarr` (`190 GB`) — 100% done.
- `pherc0257_demo_slab_embed_aff.zarr` (`102 GB`) — 100% done.
- `runs/embed2vx_model/embed2vx_best.pt` (`5.8 MB`) — 16/16 epochs, held-out `PHerc0257` ROC-AUC `0.9002`, `sep = 2.33x`.
- Track A (`pherc0257_demo_slab_stage2_base`, `48 GB`): `600/600` `verify_tifxyz` PASS.
- Track B (`pherc0257_demo_slab_stage2_base_oracle`, `7.8 GB`): `600/600` `verify_tifxyz` PASS, **11 top feuilles Studio-scored**.
- Track C Flagship (`pherc0257_demo_slab_stage2_embed`, `47 GB`): `600/600` `verify_tifxyz` PASS, **150/150 top feuilles Studio-scored** (live at `http://localhost:8910`).

### Checkpointed Full-Scroll Expansion (`Z=[640,18872), Y=[0,8192), X=[0,8388)`)
- `pherc0257_full_stage1.zarr`: **`1,089 / 1,421` macro-tiles completed** in `.completed_macro_tiles.json`:
  - `441` reused via `os.link()` hardlinks from `demo_slab` (`0` extra disk, `0` partial overlaps),
  - `576` L4 empty air macro-tiles skipped,
  - **`72 / 404` active new macro-tiles completed** (`25.2 blk/s`, `44.6 GB` peak VRAM),
  - **`332` active macro-tiles remaining** (~`120 min` / `~2.0 hrs` on GH200).
- `pherc0257_full_embed_aff.zarr`: **`441 / 1,421` macro-tiles seeded** via `os.link()` hardlinks from `demo_slab` (`0` extra disk; ready for `--resume` right after Stage 1 finishes, ~`3.5–4.0 hrs`).

---

## 3. Exact Resume Commands on GH200

### A. Resume Full-Scroll Stage 1 → Stage 1B (GPU)
The exact auto-chained launcher script is already saved on GH200 at `/home/ubuntu/qual-reverse-eng/runs/run_full_stage1_and_1b.sh`:

```bash
ssh -i ~/.ssh/<your-ssh-key.pem> -o IdentitiesOnly=yes ubuntu@<HOST_A_PUBLIC_IP> \
  'tmux new-session -d -s full_stage1_1b "bash /home/ubuntu/qual-reverse-eng/runs/run_full_stage1_and_1b.sh 2>&1 | tee -a /home/ubuntu/qual-reverse-eng/runs/full_stage1_1b.log"'
```

This resumes `pherc0257_full_stage1.zarr` at `[60/404]` (`--resume` automatically skips all `1,076` completed macro-tiles) and auto-chains into `infer_embed_affinity.py --resume` on `pherc0257_full_embed_aff.zarr`.

### B. Next Pending Engineering Track: Stage 2 v3 ("Qual-Parity Solid & Continuous Sheets")
Before running full-scroll Stage 2, resume the `#162`/`#163` diagnostic & v3 upgrade:
1. Run the 60s CPU forensic script on `pherc0257_demo_slab_stage2_embed` (`extract_manifest.json` uses key `cube_id` `[cz,cy,cx]`) to measure within-cube NMS area vs extracted area (`band_thr 0.55` vs `0.40/0.30/0.25`) and cross-cube termination causes on Track C's top 15 feuilles.
2. `@stitcher-builder` implements Stage 2 v3 (`work/stage2_stitch/`: hysteresis NMS growing, orphan `64³` tile rescue, non-conflicting 1-to-many stitching + adaptive corner seams, band-snapped enclosed interior hole fill) and A/B-validates on `demo_slab` CPU against Track C v2 (`target ~28–36 mm²/cube` solid fill, zero sheet-skip regressions).
3. Run Stage 2 v3 across the full `PHerc0257` scroll:
   - Seed interior Track C cubes + remapped seam scores (`reuse_demo_cubes.py --out-seam-scores .../seam_embed_scores.json`, then `score_seams_embed.py --output .../seam_embed_scores.json --resume` per `#159` to reuse ~60k+ interior seam scores at 0 GPU cost — note: only reuse interior cubes if extraction params match; if v3 changes intra-cube extraction, run fresh `--phase-zyx 0,0,384 --jobs 16`!).
   - Export (`--jobs 16`) + `verify_tifxyz.py` + Studio ink inference (`run_studio_on_feuilles.py --sign-mode both --max-cache-gb 24`) — automatically appears in `http://localhost:8910` under **`Full PHerc0257: Complete Scroll (Embed + Oracle)`**!

### C. Check / Restart Dashboard (`http://localhost:8910`)
```bash
# Already running in tmux: dashboard (PID 3174553). If ever restarted:
ssh -i ~/.ssh/<your-ssh-key.pem> -o IdentitiesOnly=yes ubuntu@<HOST_A_PUBLIC_IP> \
  'tmux new-session -d -s dashboard "bash /home/ubuntu/qual-reverse-eng/runs/run_dashboard.sh 2>&1 | tee /home/ubuntu/qual-reverse-eng/runs/dashboard.log"'
```
