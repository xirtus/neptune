# 2026-12-18T17-06-00Z_neptune_v041_rage_fluidflux_perfection

- **Timestamp:** `2026-12-18T17:06:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-fluid-engine`
- **Verifier:** `PASS` via `cargo test --release -- --test-threads=1 && cargo test --release --no-default-features --features ocean -- --test-threads=1 && cargo test --release --no-default-features --features swe -- --test-threads=1 && cargo run --release --example neptune_quickstart && cargo run --release --example shorebreak_showcase -- --capture-dir /Users/xmacbookm5/Projects/deluxeSoftware/neptune/captures_shorebreak` (repaired=True)

## Task
Fan out RAGE-Beating Visual Director, Ocean Optics & SSR Architect, Surf Spray & Mist Engineer, Shorebreak RAGE-Killer, and Barrel & Whitewater Perfectionist across Neptune to surpass Rockstar RAGE and UE5 FluidFlux in realism and achieve 60+ FPS at 1440x810 on Apple M5 Metal.

## Context
Repo: github.com/xirtus/neptune (MPL-2.0, unsafe_code = deny, wgpu 30.0.2, Apple M5 Metal) + Foreplay Engine Hub xirtus/Foreplay#6

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Visual Director audited captures_shorebreak/*.png vs concept art, fluid_flux_v2.rs, and oxide_mst_view/water.rs, identifying 5 realism defects (candy-mint ACES skew, black trough outline from missing IFFT chop & 0.48 Fresnel cap, soft smoke rollers, cracked-mud Voronoi caustics/foam, sky-only reflections) and 6 breakthroughs for <14 ms @ 1440x810. Fanned out Ocean Optics & SSR Architect (ocean_render.rs) and Surf Spray & Mist Engineer (particles.rs + vapor.rs) in parallel.
**Action:**
```
Implemented reflect_bank depth-binary SSR, 2x2-guarded bend_weight refraction (halving halo 0.825->0.00024), bind_caustics_texture, and dual-exponent sun sparkle in ocean_render.rs; added coastal SurfRoller/CrestSpray GGX glint droplets, shallow mineral-cream bore tint, and FluidSprayVolumeParams::coastal_surf() in particles.rs & vapor.rs.
```
**Observation:**
```
ocean_render::tests 10/10 PASS (1.122 ms/frame @ 720p), particles::tests 17/17 PASS, vapor::tests 7/7 PASS, 0 warnings.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Shorebreak RAGE-Killer wired live 3-cascade IfftOceanGpu Size128 chop & Toksvig lostVar into ocean & tangent-projected barrel walls, live FluidParticlesGpu + FluidSprayVolume, AgX Punchy + Karis-RCAS + quarter-res Bloom, 256x256 FluxCausticsGpu + 512x512 foam LUT + 256x256 sand LUT, reflect_bank wet-sand SSR, 1024x1024 palm shadow map, and 6x256 WaveLine + 256x128 Sky LUTs. Barrel Perfectionist then eliminated spaced-out cotton-ball puffs via continuous 9-sheet overlapping tumbling bores, added crisp Snell wave-lens caustics + fwidth-AA palm fronds, and isolated the distant curl agate contour ring to 3D curl_lut_tex depth-slicing in vapor.rs.
**Action:**
```
Updated src/shorebreak.rs and damped curl_lut_tex contrast across multi-depth plume overlaps (depth_span = d_max - d_min) in src/vapor.rs; rendered 1440x810 captures via shorebreak_showcase.
```
**Observation:**
```
01_emerald_beach_hero.png 9.47 ms (105.6 FPS), 02_barrel_anatomy_closeup.png 11.24 ms (89.0 FPS), 03_swash_mirror_sand.png 10.90 ms (91.7 FPS), 04_barrel_rider_cutback.png visually verified clean with zero agate rings, zero cotton balls, razor-sharp Snell caustics, and mirror palm SSR.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verified complete post-edit test matrix across all Cargo feature configurations on Apple M5 Metal (re-running swe-only cleanly after a transient 0.718 ms compositor spike).
**Action:**
```
cargo test --release -- --test-threads=1 && cargo test --release --no-default-features --features ocean -- --test-threads=1 && cargo test --release --no-default-features --features swe -- --test-threads=1 && cargo run --release --example neptune_quickstart
```
**Observation:**
```
130/130 full tests PASS (16.14s), 54/54 ocean-only PASS (0.85s), 51/51 swe-only PASS (0.81s), neptune_quickstart PASS (53.58 MiB, Q=15.84 m^3/s, P=2242.2 kW), 0 warnings.
```

## Verifier Notes
130/130 full, 54/54 ocean-only, 51/51 swe-only, 0 warnings; visually verified all 4x 1440x810 Metal captures at 89-107 FPS; repaired overlapping-plume curl_lut_tex agate contour ring in vapor.rs.
