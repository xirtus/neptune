# Neptune (`v0.3.0`)

**Pure-Rust real-time GPU liquid, waterfall, and infinite ocean simulation engine built on `wgpu 30` (`MPL-2.0`, `#![deny(unsafe_code)]`).**

Neptune is a standalone, engine-agnostic Rust fluid physics and rendering crate designed to plug directly into any `wgpu` renderer (Metal, Vulkan, DirectX 12, WebGPU) with zero game-engine lock-in. It unifies:

- **Infinite CDLOD / Geometry-Clipmap Ocean (`ocean`, `ocean_render`):** 3-cascade GPU Stockham IFFT ocean spectrum (`<= 8 KB` shared-memory tiled FFT split from mip pyramid, `-52%` VRAM) + frustum-culled `16 m → 50 km` CDLOD ocean renderer with **HPG 2024 hexagonal aperiodic tiling** (adaptive 21→5 fetch downshift), CCW backface culling, Toksvig roughness, Jerlov 1C crest subsurface scattering, Rayleigh/Mie horizon blend, optional shallow Beer-Lambert scene optics, and decoupled `surf_mask` coastal SWE transition.
- **Photorealistic 3D Shorebreak Barrels, Eikonal Refraction & Mirror-Wet Swash (`shorebreak`):** GPU dispersive Eikonal wavefront phase field (`φ(x,z)`) with automatic Snell refraction and headland/sandbar focusing, zero-readback 48-byte `GpuBreakerSegment` + `GpuLipSegment` bridge, multi-valued 3D overhanging parametric barrels with area-conserving thinning & Weber-shredded falling lip curtains, backlit Jerlov 1C jade SSS, curved interior mouth reflections, sand-churned 3D impact rollers, 4D velocity-stretched Gaussian offshore spindrift, hysteretic mirror-wet swash sand (`.r=foam, .g=wetness`), dual-phase Voronoi spiderweb lace, RGB seabed caustics, and multi-valued `TubeQueryResult` + tick-aligned `sample_water_over_bed` (`WorldQuery::water`) CPU queries.
- **2.5D Shallow Water Equations & Multi-Bounce Caustics (`swe`, `swe_exact`):** Real-time rivers, plunge pools, coastlines, swash, `12×12` separable shared-memory normal maps, inverse SDF cutouts, FluidFlux distance-scaled 8-neighbor Sobel coastline JFA SDF + dispersive multi-line 21-frame curling surf waves (`curl_lip_buffer`), hysteretic wet-sand retention, and **dual-pass multi-bounce chromatic underwater caustics**.
- **Two-Way Multiphase Poured-Glass Waterfalls (`lip_extractor`, `waterfall`):** Sub-0.09 ms GPU SWE cliff-lip extractor with **multi-hop `> 48°` cliff-ledge cascade relaunch**, **live zero-CPU-readback GPU two-way plunge-pool mass/momentum/foam coupling** (`0.028 ms`), frustum & distance-LOD culled curved 3D poured-glass lens nappes (`IOR = 1.333`), `262,144` stateless `1/120 s` sparkling streaks, read-only TBDR depth, and `Rg16Float` TAA/TSR motion vectors.
- **Subgroup-Accelerated Ballistic Particles & Atmospheric Mist Optics (`particles`, `vapor`):** Up to `65,536` Weber-breakup + rock-ledge ricochet + `32×32` 2D entrained-air downdraft packets with hardware `SUBGROUP` compaction (plus automatic portable WebGPU fallback), feeding a 1-thread/particle compute-prepped volumetric mist renderer with a **`32³` tileable 3D curl-noise LUT (`128 KB`)**, **physical 42°/52° spectral mist rainbows**, **Mie backscatter glory**, **4-tap crepuscular sun shafts**, and `Rg16Float` motion vectors.
- **Morton-Sorted 3D APIC/FLIP & Indirect Anisotropic SSFR (`flip`, `ssfr`):** Single-ComputePass 3D APIC/FLIP solver with 3D Morton Z-order spatial sorting (`5.9×` tighter locality), `<= 8 KB` workgroup P2G atomic reduction & bit-packed 2-level Multigrid RB-SOR (`-33.8%` VRAM), paired with liquid-only `draw_indirect` velocity-aligned anisotropic SSFR (`-23.8%` VRAM) and `Rg16Float` velocity motion vectors.
- **64-Byte Non-Blocking Hydrodynamic Acoustics & Plug-and-Play Facade (`acoustics`, `world`):** Zero-stall 3-frame GPU-to-CPU acoustic telemetry ring (`560 B` VRAM, `0.016 ms/dispatch` — discharge `m³/s`, plunge impact power `kW`, breaking energy, whitecaps, dominant Minnaert frequency `Hz`, 3D spatial centroid, plus bit-packed `f16x2` coastal audio bands `swell_rumble`, `lip_thunder_impact`, `whitewater_hiss`, `swash_pebble_recede`, and `tube_enclosure`) and one-line `NeptuneWorld` presets (`waterfall_and_plunge_pool`, `open_ocean_and_coast`, `full_convergence`).

---

## Verified Apple M5 Metal Benchmarks (`v0.1.0` → `v0.2.0`)

Measured directly via `cargo test --release -- --nocapture --test-threads=1` on Apple M5 Metal (`104 / 104` live GPU + CPU tests passing, `0` warnings):

| Subsystem | Workload | `v0.1.0` (Wave 0) | `v0.2.0` (Final) | Speedup / Savings |
|---|---|---:|---:|---:|
| **`IfftOceanGpu`** (`ocean.rs`) | `3×128²` cascades (`49,152` freqs) | `0.275 ms` / `7.19 MiB` | **`0.088 ms`** / **`3.44 MiB`** | **`3.13×` faster**, **`-52.2%` VRAM** |
| **`InfiniteOceanRenderer`** (`ocean_render.rs`) | `1280×720`, `16 m → 50 km` CDLOD + Hex + MVs | — *(new)* | **`0.895 ms`** / **`48.9 KiB`** | `corr: 0.888 → -0.062`, `-50.8%` culled |
| **`FluidFluxExactGpu`** (`swe_exact.rs`) | `1024×256` SWE waterfall | `0.304 ms` / `18.00 MiB` | **`0.188 ms`** / **`13.00 MiB`** | **`1.62×` faster**, **`-27.8%` VRAM** |
| **`FluxCausticsGpu`** (`swe_exact.rs`) | `256²` single / dual-pass multi-bounce | `0.278 ms` | **`0.148 ms`** / **`0.252 ms`** | **`1.88×` faster** + multi-bounce |
| **`FluidFluxGpu`** (`swe.rs`) | `512²` / `1024×256` / `128²` SWE | `0.429 ms` (`512²`) | **`0.299 ms`** / **`0.308 ms`** / **`0.083 ms`** | **`1.43×` faster**, `1.6e-10` mass err |
| **`FluidLipExtractorGpu`** (`lip_extractor.rs`) | `128²` 2-hop multi-tier cliff lips | `0.134 ms` | **`0.078 ms`** (`48 KiB`) | **`1.72×` faster** + 2-hop ledges |
| **GPU Two-Way Plunge Couple** (`swe`/`swe_exact`) | Zero-readback mass + momentum + foam | — *(new)* | **`0.028 ms`** (`80 B`) | Real-time 2-way waterfall ↔ pool |
| **`FluidParticlesGpu`** (`particles.rs`) | `24,576` / `65,536` Weber + air + `SUBGROUP` | `0.185` / `0.209 ms` | **`0.047 ms`** / **`0.152 ms`** | **`3.94×`** / **`1.38×` faster** |
| **`FluidFlipGpu`** (`flip.rs`) | `64×48×64`, `8,192` Morton + 1-pass MG | `4.352 ms` / `22.06 MiB` | **`0.658 ms`** / **`14.61 MiB`** | **`6.61×` faster**, **`-33.8%` VRAM** |
| **`FluidSsfrGpu`** (`ssfr.rs`) | `1280×720` indirect liquid + MVs | `1.423 / 0.986 ms` / `14.50 MiB` | **`0.609 / 0.631 ms`** / **`11.05 MiB`** | **`2.34×` faster**, **`-23.8%` VRAM** |
| **`FluidWaterfallStreaksGpu`** (`waterfall.rs`) | `1280×720`, 64 lips + `262k` streaks + cull + MVs | `1.689 ms` | **`1.353 ms`** (`55 KiB`) | **`1.25×` faster**, `0` when culled |
| **`FluidSprayVolume`** (`vapor.rs`) | `1280×720`, `32³` curl LUT + 42°/52° bow + shafts | — *(new optics)* | **`1.969 ms`** (`4.13 MiB`) | `226×` spectral 42° bow peak |
| **`NeptuneAcousticRing`** (`acoustics.rs`) | 64-byte 3-frame async audio telemetry | — *(new)* | **`0.016 ms`** (`528 B`) | Zero GPU stall |
| **`NeptuneWorld` Presets** (`world.rs`, `720p`) | `OpenOcean` / `Waterfall` / `FullConvergence` | — *(new)* | **`2.23`** / **`4.58`** / **`11.30 ms`** | `16.7` / `19.2` / `48.4 MiB` total |

---

## 5-Line Plug-and-Play Quickstart

Add `neptune` to your `Cargo.toml` (or pick individual modules with `default-features = false`):

```toml
[dependencies]
# Full engine (all presets, ocean, waterfalls, FLIP, SSFR, vapor, acoustics)
neptune = { git = "https://github.com/xirtus/neptune" }

# Or lightweight ocean-only build (~3.5 MiB VRAM, zero SWE/FLIP/vapor code):
# neptune = { git = "https://github.com/xirtus/neptune", default-features = false, features = ["ocean"] }
```

```rust
use bevy_math::Vec3;
use neptune::{NeptuneCameraView, NeptuneDevice, NeptuneRenderTargets, NeptuneWorld};

let gpu = NeptuneDevice::new_headless_blocking()?;
let mut world = NeptuneWorld::full_convergence(gpu.device(), gpu.queue(), 1280, 720)?;
let camera = NeptuneCameraView::look_at(
    Vec3::new(0.0, 12.0, 34.0), Vec3::new(0.0, 4.0, 0.0), Vec3::Y,
    55.0_f32.to_radians(), 1280, 720, 0.1, 50_000.0,
);
// Inside your frame loop:
world.step(gpu.device(), gpu.queue(), &mut encoder, dt, &camera);
world.render(gpu.device(), gpu.queue(), &mut encoder, &camera, &targets);
let audio = world.latest_acoustics(gpu.device()); // non-blocking 64-byte audio telemetry
```

### Granular Cargo Features

| Feature | Enables |
|---|---|
| `default` / `full` | All modules + `NeptuneWorld` facade |
| `ocean` | `IfftOceanGpu` + `InfiniteOceanRenderer` (zero SWE/FLIP/vapor dependencies) |
| `swe` | `FluidFluxGpu`, `CoastlineCurlGpu`, `FluidFluxExactGpu`, `FluxNormalMapGpu`, `FluxCausticsGpu` |
| `waterfall` | `swe` + `FluidLipExtractorGpu` (2-hop) + `FluidWaterfallStreaksGpu` |
| `particles` | `waterfall` + `FluidParticlesGpu` (`SUBGROUP` compaction + Weber/air) |
| `vapor` | `particles` + `FluidSprayVolume` (`32³` curl LUT + 42°/52° rainbow + shafts) |
| `flip` | `swe` + `FluidFlipGpu` (Morton 3D APIC/FLIP + 2-level Multigrid) |
| `ssfr` | `flip` + `FluidSsfrGpu` (indirect liquid anisotropic SSFR + MVs) |
| `acoustics` | `ocean` + `waterfall` + `NeptuneAcousticRing` (64-byte async telemetry) |
| `world` | All modules + `NeptuneWorld` presets |

### Ray-Traced Ocean Shadows & Reflections (optional, `wgpu_ray_query`)

On GPUs with hardware ray queries (RTX via Vulkan/DX12, and any adapter that reports
`EXPERIMENTAL_RAY_QUERY`), the host can hand `InfiniteOceanRenderer` its opaque scene TLAS:

- **Scene shadows on the water:** cliffs, piers and rocks shade the sun glint, glitter, crest SSS and diffuse sun (soft penumbra from the sun's angular radius, fixed sample pattern so it never crawls). The raster path has no scene shadows.
- **Hybrid reflections:** where `reflect_bank` SSR misses (off-screen, disoccluded, past 140 m), a reflection ray finds the real geometry. On-screen hits reuse the scene colour; off-screen hits use a per-instance albedo palette (`TlasInstance::custom_data`), sky ambient, a second sun ray and aerial haze.

```rust
use neptune::{InfiniteOceanRenderer, OceanRayTracedScene, OceanRayTracingConfig};

// Device opened by the host with Features::EXPERIMENTAL_RAY_QUERY (+ ExperimentalFeatures::enabled()).
if InfiniteOceanRenderer::supports_ray_tracing(&device) {
    ocean_renderer.bind_ray_traced_scene(
        &device, &queue,
        Some(OceanRayTracedScene { tlas: &scene_tlas, instance_albedo: &palette }),
        OceanRayTracingConfig::default(),
    )?;
}
```

Without a bound TLAS the renderer uses the unchanged raster pipelines. Idea credit: Gelatin-native's portable `wgpu_ray_query` hybrid SSR + RT passes (MIT); the implementation is Neptune's own.

### Nonblocking GPU ocean probes

`OceanQueryRing` samples the GPU ocean displacement for a small set of gameplay points. Queue a
batch after submitting the matching IFFT step. The ring has three staging slots and reports
backpressure if all are occupied. Poll on later frames, and retain your previous sample or use a
CPU fallback until a batch is ready.

```rust
use neptune::{OceanQueryRing, OceanQueryStamp};

let mut probes = OceanQueryRing::new(device, 32)?;

// After ocean.step_gpu(device, queue, frame_time_s, dt_s), or the host submits encode_step:
let stamp = OceanQueryStamp { frame_index, time_s: frame_time_s };
let accepted = probes.try_submit(device, queue, &ocean, stamp, &[[x_m, z_m]])?;

// On later frames:
if let Some(batch) = probes.poll_nonblocking(device)? {
    let surface_y = sea_level_y + batch.displacements_m[0][1];
    // Use batch.stamp to associate the sample with the original probe position.
}
```

Input coordinates are on the undisplaced world plane. Results sum the three mip-zero
repeat-filtered cascades in `[dx, dy, dz]` order. The query samples the underlying displacement
field independently of the camera, shore effects, and renderer-specific tiling.

### Running Examples & Tests

```bash
cargo run --release --example neptune_quickstart
cargo run --release --example shorebreak_showcase -- --capture-dir captures_shorebreak
cargo test --release -- --test-threads=1
cargo test --release --no-default-features --features ocean -- --test-threads=1
cargo test --release --no-default-features --features swe -- --test-threads=1
```

---

## The whole stack

Each of these does one thing well. They were made to work together, and they meet in Foreplay.

| | What it makes | |
| --- | --- | --- |
| **[Foreplay](https://github.com/xirtus/Foreplay)** | The game engine where all of these meet | **Start here** for a whole game |
| **[Genny](https://github.com/xirtus/genny)** | People, from bones to skin | The people in your world |
| **[Fauna](https://github.com/xirtus/fauna)** | Animals, from bones to fur and feathers | The animals around them |
| **[Uvea](https://github.com/xirtus/uvea)** | Eyes for people and animals, grown and lit by real optics | Looks back at you |
| **[Flora](https://github.com/xirtus/flora)** | Trees, plants and forests | Where both can hide |
| **[Instinct](https://github.com/xirtus/instinct)** | How bodies move: walking, swimming, flying, faces | Moves people and animals |
| **[Eris](https://github.com/xirtus/eris)** | What people and animals want, and what they decide to do | Makes a lion hunt |
| **[MapSynth](https://github.com/xirtus/mapsynth)** | Materials grown from math, no photo textures | Bark, soil, rock |
| **[Tessera](https://github.com/xirtus/Tessera)** | A million small things, each at the detail you can see | Moss, leaves, stones |
| **[Iguazu](https://github.com/xirtus/iguazu)** | Particles that touch the world and stay where they land | Dust, spray, sparks |
| **[Neptune](https://github.com/xirtus/neptune)** | Water: oceans, rivers and waterfalls | You are here |
| **[RockForge](https://github.com/xirtus/rockforge)** | Rocks that split, weather and crack | Something to climb |
| **[Miss Daisy](https://github.com/xirtus/missdaisy)** | Cars, suspension and driving | Something to drive |

If you want water, you are in the right place. If you want dolphins, boats and swimmers in it, start with [Foreplay](https://github.com/xirtus/Foreplay).

## License

Licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)** — see [LICENSE](LICENSE). You can link Neptune into open-source or closed-source commercial engines and games while keeping modifications to Neptune's own source files copyleft.
