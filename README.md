# Neptune

**Pure-Rust real-time GPU liquid, waterfall, and ocean simulation engine built on `wgpu 30` (`MPL-2.0`).**

Neptune is a standalone, engine-agnostic Rust fluid physics and rendering crate designed to plug directly into any `wgpu` renderer (Metal, Vulkan, DirectX 12, WebGPU) with zero game-engine lock-in. It unifies 2.5D Shallow Water Equations, 3-cascade GPU IFFT ocean spectra, narrow-band 3D APIC/FLIP, anisotropic Screen-Space Fluid Rendering, detached poured-glass multiphase waterfalls, stateless micro-droplet streaks, volumetric curl-swirled elemental vapor, and rigid-body buoyancy.

---

## Key Capabilities

| Module | What It Does | Verified Apple Silicon Metal Cost |
|---|---|---:|
| `neptune::swe` & `neptune::swe_exact` | 2.5D GPU Shallow Water Equations (rivers, plunge pools, coastlines, swash), Jacobian chromatic caustics, normal maps, inverse SDF masks, interaction ripples, coastline curl | `~0.21–0.35 ms/step` |
| `neptune::ocean` | 3-cascade GPU IFFT spectral ocean (quartic chop, analytic Jacobian foam, Toksvig roughness, Jerlov 1C crest subsurface scattering) | `< 0.5 ms/frame` |
| `neptune::lip_extractor` | Live GPU SWE cliff-lip outflow & parabolic rock-impact extractor emitting 48-byte `GpuLipSegment` records | `0.088 ms/dispatch` |
| `neptune::waterfall` | Detached curved 3D poured-glass liquid lens nappe (`IOR = 1.333`, depth-validated refraction, speed-invariant advected octaves, collision-curated whitewater) + `262,144` stateless `1/120 s` silky motion-blurred droplet streaks | `0.32 ms` nappe + `1.26 ms` (`262k` streaks) |
| `neptune::particles` | Up to `65,536` GPU ballistic fluid packets with physical Weber-number breakup, 3D rock-ledge outward ricochet fans, and a `32×32` 2D entrained-air downdraft velocity field | `0.215 ms/step` (`65,536` packets) |
| `neptune::vapor` | 3-pass sun-view self-shadowing (`512²`) + half-res optical-depth thickness + 3D curl-swirled elemental vapor composite with pool-bounce lighting | `0.82–0.92 ms/frame` |
| `neptune::flip` | Narrow-band 3D GPU APIC/FLIP solver with 2-level Multigrid Red-Black SOR pressure projection, smooth 3D SDF boulder collision, Ihmsen whitewater (`Spray`/`Foam`/`Bubble`), and Drucker-Prager granular wet sand | `< 1.0 ms/step` |
| `neptune::ssfr` | Truong & Yuksel narrow-range bilateral + velocity-aligned anisotropic ellipsoid Screen-Space Fluid Rendering (`IOR = 1.333` Snell refraction, Beer-Lambert absorption) | `0.93 ms/frame` (`1280×720`) |
| `neptune::water`, `surface`, `buoyancy` | Multi-cascade JONSWAP/Gerstner waves, unified `SampleFluidSurface` trait, and rigid-body Archimedes + drag + wave-torque buoyancy | CPU `< 0.05 ms` |

---

## Quickstart

Add `neptune` to your `Cargo.toml`:

```toml
[dependencies]
neptune = { git = "https://github.com/xirtus/neptune" }
```

Run the standalone GPU quickstart example (initializes `IfftOceanGpu`, `FluidLipExtractorGpu`, `FluidParticlesGpu`, and `FluidWaterfallStreaksGpu` on live hardware):

```bash
cargo run --release --example neptune_quickstart
```

Run the full hardware GPU + CPU test suite:

```bash
cargo test --release -- --test-threads=1
```

---

## Architecture: 5-Phase Real-World Multiphase Waterfalls

Unlike 2.5D heightfield-only water systems that shrink-wrap onto steep cliffs and suffer from corrugated stair-stepping when viewed from underneath, Neptune decouples every fluid phase into its optimal GPU representation:

1. **Upper River & Plunge Basin (`neptune::swe_exact`):** 2.5D Shallow Water Equations run strictly on the river shelf and plunge pool; `neptune::lip_extractor` detects live brink cells (`q = h₀ |v₀|`, parabolic `impact_tau`) in `< 0.1 ms`.
2. **Detached Poured-Glass Core (`neptune::waterfall` — Nappe):** Fused variable-width parabolic ribbons arc freely into 3D air with cylindrical/multi-scale curved lens normals, depth-validated `IOR = 1.333` refraction, subtle chromatic edge dispersion, and collision-curated whitewater that ignites specifically at rock impacts, boulder grazes, and the plunge boil.
3. **Stateless Sparkling Droplet Curtain (`neptune::waterfall` — Streaks):** `262,144` zero-compute-cost ballistic droplets evaluated closed-form in the vertex shader with tumbling dash-length variance, perspective sub-pixel softening, GGX diamond glints, and analytical 3D rock-ledge bounce fans.
4. **3D Core Splashes (`neptune::flip` + `neptune::ssfr`):** Narrow-band 3D APIC/FLIP splashes rendered via velocity-aligned anisotropic ellipsoids and Truong–Yuksel narrow-range bilateral depth smoothing.
5. **Swirling Elemental Vapor (`neptune::particles` + `neptune::vapor`):** Physical Weber-number breakup and a `32×32` 2D entrained-air downdraft flaring radially over the plunge pool feed a 3-pass self-shadowed, curl-swirled translucent vapor volume.

---

## License

Licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)** — see [LICENSE](LICENSE). You can link Neptune into open-source or closed-source commercial engines and games while keeping modifications to Neptune's own source files copyleft.
