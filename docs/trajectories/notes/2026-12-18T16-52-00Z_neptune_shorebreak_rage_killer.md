# 2026-12-18T16-52-00Z_neptune_shorebreak_rage_killer

- **Timestamp:** `2026-12-18T16:52:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-ocean-shorebreak`
- **Verifier:** `PASS` via `cargo test --no-default-features --features ocean --lib shorebreak && cargo test --features full --lib shorebreak && cargo run --release --example shorebreak_showcase` (repaired=True)

## Task
Upgrade Neptune shorebreak.rs and shorebreak_showcase.rs to match Hero & Barrel Anatomy concept art at 60+ FPS (<=16ms at 1440x810) on Apple M5 Metal without modifying other modules or breaking public APIs.

## Context
Repo: deluxeSoftware/neptune, files: src/shorebreak.rs, examples/shorebreak_showcase.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compare concept art against baseline captures and inspect ocean.rs, swe_exact.rs, particles.rs, vapor.rs, and world.rs callers to keep 100% API compatibility.
**Action:**
```
read_file(concepts, baseline PNGs, fluid_flux_v2.rs, oxide_mst_view/water.rs) && rg callers in world.rs
```
**Observation:**
```
Identified black sausage barrel outline (hard sea_y-0.04 discard, halved Fresnel, dark neon palette), diagonal zebra streaks, cracked-mud Voronoi caustics, flat swash foam, smoky rollers, washed-out sky/sand, and heavy wave-line loops. Also caught FluxCausticsGpu spheremap+alpha encoding mismatch vs IfftOceanGpu raw normal_foam.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Wire all 6 breakthroughs inside ShorebreakSceneRenderer while preserving ShorebreakRibbonGpu @group(0) layout for world.rs: live IFFT Size128, WaveLine 256x36 Rgba32Float LUT, Sky 256x128 LUT, Foam 512x512 LUT, Sand 256x256 LUT, FluxCausticsGpu + cs_ifft_nf_to_sphere adapter, FluidParticlesGpu + COPY_SRC lip_count_buf + FluidSprayVolume, 1024x1024 palm shadows, reflect_bank wet-sand & ocean SSR, Bloom+RCAS+AgX, cached readback/ping-pong bind groups, and 32 warmup ticks.
**Action:**
```
edit src/shorebreak.rs && edit examples/shorebreak_showcase.rs && cargo run --release --example shorebreak_showcase
```
**Observation:**
```
Clean first compile, zero validation errors, 1440x810 GPU frame times 7.22-11.36 ms (88-138 FPS), VRAM 60.06 MiB.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Visually inspect all 4 PNGs and fix artifacts: Voronoi spiderweb cutouts on IMPACT_ROLLER_SCENE_WGSL billboards, milky AgX contrast, rough concrete-like sand bump, polka-dot foam specks on barrel faces, and 4 dead_code warnings.
**Action:**
```
edit src/shorebreak.rs (cumulus FBM cauliflower rollers, 268-deg barrel arch & capillary chop, silky sand 0.068 bump, AgX Punchy pow 1.24/vibrance 1.32/exp 1.12, crisp sky/sand/palm palette, dead_code cleanup) && re-capture
```
**Observation:**
```
0 warnings in release; 8.73/9.78/8.84 ms; spiderwebs gone, mirror-wet beach reflects palms cleanly via reflect_bank.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Final sniper polish from visual inspection: switch caustics to 1 crisp layer (focal_depth=0.85) to eliminate doubled bokeh dots, narrow sunset azimuth glow for pastel blue upper-right sky, sharpen spindrift droplet falloff (exp * 9.5) and lower foam splats, boost close-up barrel capillary normal detail, and guard ocean-only feature warnings.
**Action:**
```
edit src/shorebreak.rs && cargo test --no-default-features --features ocean --lib shorebreak && cargo test --features full --lib shorebreak && cargo run --release --example shorebreak_showcase
```
**Observation:**
```
8/8 ocean tests passed (0 warnings), 8/8 full tests passed (0 warnings). Uncontended 1440x810 GPU timings: warmup 9.91 ms/tick, hero 8.50 ms (117.7 FPS), barrel anatomy 9.24 ms (108.2 FPS), swash mirror sand 8.00 ms (124.9 FPS), VRAM 60.06 MiB.
```

## Verifier Notes
0 warnings across both ocean-only and full feature sets; all 4 captures visually verified against Hero & Barrel Anatomy concept art.
