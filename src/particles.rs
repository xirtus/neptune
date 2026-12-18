// SPDX-License-Identifier: MPL-2.0
//! GPU Particle-Physics Fluid Solver (`FluidParticlesGpu`, `MPL-2.0`).
//!
//! Hardware `wgpu 30` Apple Silicon Metal / Vulkan / WebGPU compute simulation of up to
//! `24,576+` ballistic water droplets, aerated waterfall sheet streams, rock-ledge shatter spray,
//! billowing volumetric waterfall mist plumes, lacy coastal surf foam, and player wading splash:
//!
//! - **64-Byte GPU-Aligned [`FluidParticle`]**: `pos_age`, `vel_size`, `color_alpha`,
//!   `kind_seed` (`WaterfallMist`, `PlungeSpray`, `SurfFoam`, `WadeSplash`, `WaterfallStream`).
//! - **Pure-ALU 3D Divergence-Free Curl-Noise Turbulence (`∇ · (∇ × Ψ) ≡ 0`)**: two-octave
//!   analytic vector-potential curl makes waterfall mist plumes and surf spindrift billow
//!   organically with zero 3D texture lookups.
//! - **Mid-Fall Rock-Ledge Capsule Collision + Shatter/Mist Burst**: up to `3` rock-ledge
//!   colliders along the waterfall drop deflect fast-falling parcels outward, shatter them into
//!   finer high-velocity droplets, and spawn billowing mist turbulence.
//! - **Ballistic Gravity + Analytic Exponential Aerodynamic Drag**: `-9.81 m/s²` gravity for
//!   streams/droplets, gentle buoyant updraft for billowing mist, wind advection, and
//!   unconditionally stable exponential drag.
//! - **Plunge-Pool / Sea-Level Slam Eruption & Radial Mist Expansion**: high-speed waterfall
//!   parcels slamming into `water_level_y` erupt into billowing `WaterfallMist` clouds and radial
//!   whitewater crown spray.
//! - **Deterministic Weighted Emitter Respawn + Workgroup Compaction**: expired particles recycle
//!   deterministically across configured emitters ([`FluidEmitterKind::WaterfallCrest`],
//!   [`FluidEmitterKind::WaterfallSheetStream`], [`FluidEmitterKind::LedgeImpact`],
//!   [`FluidEmitterKind::PlungePoolBoil`], [`FluidEmitterKind::SurfRoller`],
//!   [`FluidEmitterKind::WadeSplash`], [`FluidEmitterKind::FloodRapids`]) and compact alive indices
//!   via shared-memory workgroup atomics into [`GpuFluidIndirectArgs`].
//! - **Zero-Readback GPU Indirect Billboard Draw Pass** ([`FluidParticlesRenderPass`]):
//!   renders all living compacted GPU particles directly via `draw_indirect` (`6` quad
//!   vertices × `alive_count` instances) into `Rgba16Float` HDR + `Depth32Float` with
//!   volumetric daylight `WaterfallMist`, velocity-stretched aerodynamic `WaterfallStream` /
//!   `PlungeSpray` / `WadeSplash` foam filaments, and lacy cellular `SurfFoam`.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::lip_extractor::GpuLipSegment;
use crate::error::NeptuneError as RenderHardwareError;

/// Default particle count simulated per dispatch (`24,576`).
pub const DEFAULT_FLUID_PARTICLE_COUNT: u32 = 24_576;

/// Recommended high-density waterfall particle count (`65,536`) supported smoothly on Metal.
pub const DEFAULT_HIGH_DENSITY_FLUID_PARTICLE_COUNT: u32 = 65_536;

/// Exact byte stride of [`FluidParticle`] (`64` bytes = 1 GPU cache line).
pub const FLUID_PARTICLE_STRIDE_BYTES: usize = 64;

/// Maximum number of configured fluid particle emitters bound in the emitter storage buffer.
pub const MAX_FLUID_EMITTERS: usize = 64;

/// Maximum internal lip segment buffer capacity (`1024` segments).
pub const MAX_FLUID_LIP_SEGMENTS: usize = 1024;

/// Coarse 2D entrained-air downdraft grid resolution (`32 × 32`).
pub const AIR_FIELD_GRID_DIM: u32 = 32;

/// Maximum number of mid-fall waterfall rock-ledge colliders bound in [`GpuFluidParticlesUniforms`].
pub const MAX_FLUID_ROCK_LEDGES: usize = 3;

/// Compute workgroup size along X (`64` threads per workgroup).
pub const FLUID_PARTICLE_WORKGROUP_SIZE: u32 = 64;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating water-surface impact has occurred.
pub const FLUID_PARTICLE_FLAG_IMPACTED_WATER: u32 = 1 << 16;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating the particle is currently alive.
pub const FLUID_PARTICLE_FLAG_ALIVE: u32 = 1 << 17;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating rock-ledge impact shatter occurred.
pub const FLUID_PARTICLE_FLAG_IMPACTED_LEDGE: u32 = 1 << 18;

/// Bit flag in [`FluidParticle::kind_seed`]`[3]` indicating aerodynamic Weber-number breakup occurred.
pub const FLUID_PARTICLE_FLAG_WEBER_BROKEN: u32 = 1 << 19;

/// Bit shift for quantized 8-bit aeration factor `α_air ∈ [0, 1]` inside `kind_seed[3]` (`bits 24..31`).
pub const FLUID_PARTICLE_AERATION_SHIFT: u32 = 24;

/// Bitmask for extracting the 16-bit lifetime (in milliseconds) from `kind_seed[3]`.
const LIFE_MS_MASK: u32 = 0xFFFF;

// ============================================================================
// 1. Enums, 64-Byte GPU Particle, Emitters & Configuration
// ============================================================================

/// Physical fluid particle behavior classification.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FluidParticleKind {
    /// Buoyant billowing waterfall mist cloud particle with strong curl turbulence and growth.
    #[default]
    WaterfallMist = 0,
    /// High-speed ballistic waterfall droplet / plunge spray rebounding off rock & water.
    PlungeSpray = 1,
    /// Wind-whipped breaking wave spindrift and lacy coastal surf foam aerosol (`M_SplashFlipbook`).
    SurfFoam = 2,
    /// Crisp ballistic wading/swimming splash droplets around the player (`M_SplashDrop`).
    WadeSplash = 3,
    /// Dense, velocity-stretched aerated waterfall stream filament pouring off a cliff spillway (`M_SplashDrop`).
    WaterfallStream = 4,
    /// Animated 4x2 crest / impact splash flipbook burst (`M_SplashFlipbook` + `Splash_0`).
    CrestSpray = 5,
}

impl FluidParticleKind {
    /// Decode a raw `u32` tag into [`FluidParticleKind`], defaulting unknown tags to `WaterfallMist`.
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::WaterfallMist,
            1 => Self::PlungeSpray,
            2 => Self::SurfFoam,
            3 => Self::WadeSplash,
            4 => Self::WaterfallStream,
            5 => Self::CrestSpray,
            _ => Self::WaterfallMist,
        }
    }
}

/// Emitter geometry & emission profile kind for deterministic GPU respawn.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FluidEmitterKind {
    /// Waterfall crest line emitter spilling falling spray and crest mist over a cliff lip.
    #[default]
    WaterfallCrest = 0,
    /// Intermediate cliff rock ledge impact emitter shattering sheets into spray and mist.
    LedgeImpact = 1,
    /// Plunge-pool circular boil emitter churning radial mist plumes & upward spray.
    PlungePoolBoil = 2,
    /// Coastal breaking wave roller line emitter whipping surf spray & foam wisps.
    SurfRoller = 3,
    /// Localized character wading/swimming splash ring emitter.
    WadeSplash = 4,
    /// Steep mountain flood rapids / spillway bore emitter churning directional spray & mist.
    FloodRapids = 5,
    /// Dense continuous multi-stream waterfall sheet emitter pouring aerated water curtains.
    WaterfallSheetStream = 6,
}

/// 64-byte GPU-aligned fluid particle record (`bytemuck::Pod`, zero padding).
///
/// Layout matches `FluidParticle` in [`FLUID_PARTICLES_GPU_WGSL`]:
/// - `pos_age`: `xyz` = world position (m), `w` = age (s)
/// - `vel_size`: `xyz` = velocity (m/s), `w` = billboard radius/size (m)
/// - `color_alpha`: `rgb` = linear RGB tint, `a` = opacity in `[0.0, 1.0]`
/// - `kind_seed`: `[kind, emitter_index, rng_seed, flags_and_life_ms]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FluidParticle {
    /// `xyz` = world-space position (m), `w` = elapsed age (s).
    pub pos_age: [f32; 4],
    /// `xyz` = world-space linear velocity (m/s), `w` = radius/size (m).
    pub vel_size: [f32; 4],
    /// `rgb` = linear RGB albedo/tint, `a` = opacity / mist density alpha.
    pub color_alpha: [f32; 4],
    /// `[kind, emitter_index, rng_seed, flags_and_life_ms]`.
    pub kind_seed: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<FluidParticle>() == FLUID_PARTICLE_STRIDE_BYTES);

impl FluidParticle {
    /// Pack 16-bit millisecond lifetime and state flags into `kind_seed[3]`.
    #[inline]
    #[must_use]
    pub const fn pack_flags_life(life_ms: u32, impacted_water: bool, alive: bool) -> u32 {
        let clamped_ms = if life_ms > LIFE_MS_MASK {
            LIFE_MS_MASK
        } else if life_ms == 0 {
            1
        } else {
            life_ms
        };
        let mut word = clamped_ms;
        if impacted_water {
            word |= FLUID_PARTICLE_FLAG_IMPACTED_WATER;
        }
        if alive {
            word |= FLUID_PARTICLE_FLAG_ALIVE;
        }
        word
    }

    /// Construct a live [`FluidParticle`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        position: [f32; 3],
        velocity: [f32; 3],
        size_m: f32,
        color_alpha: [f32; 4],
        kind: FluidParticleKind,
        emitter_index: u32,
        seed: u32,
        lifetime_s: f32,
    ) -> Self {
        let life_ms = (lifetime_s.clamp(0.05, 65.0) * 1000.0).round() as u32;
        Self {
            pos_age: [position[0], position[1], position[2], 0.0],
            vel_size: [velocity[0], velocity[1], velocity[2], size_m.max(0.005)],
            color_alpha,
            kind_seed: [
                kind as u32,
                emitter_index,
                seed,
                Self::pack_flags_life(life_ms, false, true),
            ],
        }
    }

    /// Particle behavior classification.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> FluidParticleKind {
        FluidParticleKind::from_u32(self.kind_seed[0])
    }

    /// Index of the emitter that spawned this particle.
    #[inline]
    #[must_use]
    pub const fn emitter_index(&self) -> u32 {
        self.kind_seed[1]
    }

    /// Deterministic per-particle PRNG seed.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u32 {
        self.kind_seed[2]
    }

    /// World-space position `[x, y, z]` in meters.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        [self.pos_age[0], self.pos_age[1], self.pos_age[2]]
    }

    /// World-space velocity `[vx, vy, vz]` in `m/s`.
    #[inline]
    #[must_use]
    pub const fn velocity(&self) -> [f32; 3] {
        [self.vel_size[0], self.vel_size[1], self.vel_size[2]]
    }

    /// Elapsed age in seconds.
    #[inline]
    #[must_use]
    pub const fn age(&self) -> f32 {
        self.pos_age[3]
    }

    /// Particle radius/size in meters.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> f32 {
        self.vel_size[3]
    }

    /// Particle opacity alpha in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.color_alpha[3]
    }

    /// Configured maximum lifetime in seconds.
    #[inline]
    #[must_use]
    pub fn max_lifetime_s(&self) -> f32 {
        f32::from((self.kind_seed[3] & LIFE_MS_MASK) as u16) * 0.001
    }

    /// Returns `true` if the particle has collided with and expanded on the water surface.
    #[inline]
    #[must_use]
    pub const fn has_impacted_water(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_IMPACTED_WATER) != 0
    }

    /// Returns `true` if the particle has collided with a mid-fall waterfall rock ledge.
    #[inline]
    #[must_use]
    pub const fn has_impacted_ledge(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_IMPACTED_LEDGE) != 0
    }

    /// Returns `true` if aerodynamic Weber-number breakup (`We > 12`) shattered this parcel.
    #[inline]
    #[must_use]
    pub const fn has_weber_broken(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_WEBER_BROKEN) != 0
    }

    /// Continuous air entrainment / aeration fraction `α_air ∈ [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn aeration(&self) -> f32 {
        f32::from(((self.kind_seed[3] >> FLUID_PARTICLE_AERATION_SHIFT) & 0xFF) as u8) / 255.0
    }

    /// Returns `true` if the particle is marked alive on the GPU.
    #[inline]
    #[must_use]
    pub const fn is_alive(&self) -> bool {
        (self.kind_seed[3] & FLUID_PARTICLE_FLAG_ALIVE) != 0
    }

    /// Returns `true` if all floating-point position, velocity, size, and color components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.pos_age.iter().all(|v| v.is_finite())
            && self.vel_size.iter().all(|v| v.is_finite())
            && self.color_alpha.iter().all(|v| v.is_finite())
    }
}

/// 80-byte GPU emitter descriptor uploaded to the compute shader (`var<storage, read>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FluidParticleEmitter {
    /// `xyz` = world-space emitter center (m), `w` = radial scatter radius (m).
    pub origin_radius: [f32; 4],
    /// `xyz` = normalized primary emission direction, `w` = base ejection speed (m/s).
    pub dir_speed: [f32; 4],
    /// `xyz` = half-extent vector along cliff lip / surf line (m), `w` = speed spread (m/s).
    pub extent_spread: [f32; 4],
    /// `x` = base particle size (m), `y` = min lifetime (s), `z` = max lifetime (s),
    /// `w` = primary-vs-secondary particle kind blend probability in `[0.0, 1.0]`.
    pub size_life_bias: [f32; 4],
    /// `[emitter_kind, primary_particle_kind, secondary_particle_kind, enabled (0/1)]`.
    pub flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<FluidParticleEmitter>() == 80);

fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1e-8 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

impl FluidParticleEmitter {
    /// Create a waterfall crest emitter spilling falling plunge spray + crest mist over a cliff lip.
    #[must_use]
    pub fn waterfall_crest(
        origin: [f32; 3],
        lip_half_extent: [f32; 3],
        flow_dir: [f32; 3],
        speed_mps: f32,
        scatter_radius_m: f32,
        mist_fraction: f32,
    ) -> Self {
        let dir = normalize_or(flow_dir, [1.0, -0.35, 0.0]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.05)],
            dir_speed: [dir[0], dir[1], dir[2], speed_mps.max(0.1)],
            extent_spread: [
                lip_half_extent[0],
                lip_half_extent[1],
                lip_half_extent[2],
                (speed_mps * 0.65).max(2.2),
            ],
            size_life_bias: [0.22, 2.4, 4.0, 1.0 - mist_fraction.clamp(0.0, 1.0)],
            flags: [
                FluidEmitterKind::WaterfallCrest as u32,
                FluidParticleKind::PlungeSpray as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Create a high-density continuous multi-stream waterfall curtain emitter pouring aerated
    /// water filaments & droplets (`min_speed_mps..max_speed_mps`, e.g. `2.0..12.0 m/s`) from a
    /// river spillway lip.
    #[must_use]
    pub fn waterfall_sheet_stream(
        origin: [f32; 3],
        lip_half_extent: [f32; 3],
        flow_dir: [f32; 3],
        min_speed_mps: f32,
        max_speed_mps: f32,
        scatter_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(flow_dir, [0.42, -0.90, 0.0]);
        let min_s = min_speed_mps.max(0.5);
        let max_s = max_speed_mps.max(min_s + 0.5);
        let mean_s = 0.5 * (min_s + max_s);
        let half_span = 0.5 * (max_s - min_s);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.08)],
            dir_speed: [dir[0], dir[1], dir[2], mean_s],
            extent_spread: [
                lip_half_extent[0],
                lip_half_extent[1],
                lip_half_extent[2],
                half_span.max(1.5),
            ],
            size_life_bias: [0.24, 2.6, 4.4, 0.84],
            flags: [
                FluidEmitterKind::WaterfallSheetStream as u32,
                FluidParticleKind::WaterfallStream as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Create an intermediate cliff rock ledge impact emitter shattering sheets into spray and mist.
    #[must_use]
    pub fn ledge_impact(
        origin: [f32; 3],
        ledge_half_extent: [f32; 3],
        outward_normal: [f32; 3],
        rebound_speed_mps: f32,
        scatter_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(outward_normal, [0.75, 0.55, 0.1]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.05)],
            dir_speed: [dir[0], dir[1], dir[2], rebound_speed_mps.max(0.1)],
            extent_spread: [
                ledge_half_extent[0],
                ledge_half_extent[1],
                ledge_half_extent[2],
                (rebound_speed_mps * 0.48).max(0.6),
            ],
            size_life_bias: [0.34, 1.8, 3.4, 0.48],
            flags: [
                FluidEmitterKind::LedgeImpact as u32,
                FluidParticleKind::WaterfallMist as u32,
                FluidParticleKind::PlungeSpray as u32,
                1,
            ],
        }
    }

    /// Create a plunge-pool boil emitter churning radial mist plumes & upward rebound spray.
    #[must_use]
    pub fn plunge_pool_boil(
        origin: [f32; 3],
        boil_radius_m: f32,
        updraft_speed_mps: f32,
        mist_fraction: f32,
    ) -> Self {
        Self {
            origin_radius: [origin[0], origin[1], origin[2], boil_radius_m.max(0.25)],
            dir_speed: [0.0, 1.0, 0.0, updraft_speed_mps.max(0.2)],
            extent_spread: [0.0, 0.0, 0.0, (updraft_speed_mps * 0.72).max(1.25)],
            size_life_bias: [0.56, 1.8, 4.6, mist_fraction.clamp(0.0, 1.0)],
            flags: [
                FluidEmitterKind::PlungePoolBoil as u32,
                FluidParticleKind::WaterfallMist as u32,
                FluidParticleKind::PlungeSpray as u32,
                1,
            ],
        }
    }

    /// Create a coastal breaking-wave surf roller emitter whipping frothy crest spray & foam wisps.
    #[must_use]
    pub fn surf_roller(
        origin: [f32; 3],
        shore_half_extent: [f32; 3],
        shoreward_curl_dir: [f32; 3],
        spray_speed_mps: f32,
        band_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(shoreward_curl_dir, [-0.6, 0.72, 0.35]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], band_radius_m.max(0.1)],
            dir_speed: [dir[0], dir[1], dir[2], spray_speed_mps.max(0.1)],
            extent_spread: [
                shore_half_extent[0],
                shore_half_extent[1],
                shore_half_extent[2],
                (spray_speed_mps * 0.45).max(0.6),
            ],
            size_life_bias: [0.16, 0.9, 2.1, 0.80],
            flags: [
                FluidEmitterKind::SurfRoller as u32,
                FluidParticleKind::SurfFoam as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Create a localized wading/swimming splash emitter around the player's water contact point.
    #[must_use]
    pub fn wade_splash(
        origin: [f32; 3],
        hero_velocity_xz: [f32; 2],
        splash_speed_mps: f32,
        ring_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(
            [hero_velocity_xz[0] * 0.35, 1.0, hero_velocity_xz[1] * 0.35],
            [0.0, 1.0, 0.0],
        );
        Self {
            origin_radius: [origin[0], origin[1], origin[2], ring_radius_m.max(0.12)],
            dir_speed: [dir[0], dir[1], dir[2], splash_speed_mps.max(0.2)],
            extent_spread: [0.0, 0.0, 0.0, (splash_speed_mps * 0.4).max(0.5)],
            size_life_bias: [0.045, 0.45, 1.15, 0.85],
            flags: [
                FluidEmitterKind::WadeSplash as u32,
                FluidParticleKind::WadeSplash as u32,
                FluidParticleKind::SurfFoam as u32,
                1,
            ],
        }
    }

    /// Create a churning mountain flood-rapids spray & mist emitter along a sloped channel axis.
    #[must_use]
    pub fn flood_rapids(
        origin: [f32; 3],
        channel_half_extent: [f32; 3],
        flow_dir: [f32; 3],
        surge_speed_mps: f32,
        scatter_radius_m: f32,
    ) -> Self {
        let dir = normalize_or(flow_dir, [1.0, -0.15, 0.0]);
        Self {
            origin_radius: [origin[0], origin[1], origin[2], scatter_radius_m.max(0.15)],
            dir_speed: [dir[0], dir[1], dir[2], surge_speed_mps.max(0.3)],
            extent_spread: [
                channel_half_extent[0],
                channel_half_extent[1],
                channel_half_extent[2],
                (surge_speed_mps * 0.48).max(0.6),
            ],
            size_life_bias: [0.18, 0.85, 2.0, 0.65],
            flags: [
                FluidEmitterKind::FloodRapids as u32,
                FluidParticleKind::PlungeSpray as u32,
                FluidParticleKind::WaterfallMist as u32,
                1,
            ],
        }
    }

    /// Return `true` if this emitter is enabled.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.flags[3] != 0
    }
}

/// Physical simulation parameters for [`FluidParticlesGpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParticlesConfig {
    /// Total number of simulated GPU particles (default `24_576`).
    pub particle_count: u32,
    /// Vertical gravitational acceleration in `m/s²` (default `-9.81`).
    pub gravity: f32,
    /// World-space plunge-pool / sea surface elevation `Y` in meters (default `0.0`).
    pub water_level_y: f32,
    /// Ambient wind velocity `[vx, vy, vz]` in `m/s` carrying mist & surf spindrift.
    pub wind_velocity: [f32; 3],
    /// Spatial wavenumber frequency of the 3D curl-noise field in `rad/m` (default `0.38`).
    pub curl_frequency: f32,
    /// Turbulence acceleration amplitude in `m/s²` (default `4.6`).
    pub curl_amplitude: f32,
    /// Aerodynamic drag coefficient for buoyant `WaterfallMist` in `1/s` (default `2.1`).
    pub mist_drag: f32,
    /// Aerodynamic drag coefficient for heavy droplets (`PlungeSpray`/`WadeSplash`) in `1/s` (default `0.42`).
    pub droplet_drag: f32,
    /// Vertical restitution coefficient on water surface impact in `[0.0, 0.95]` (default `0.32`).
    pub water_restitution: f32,
    /// Radial outward expansion impulse in `m/s` applied when particles impact `water_level_y` (default `3.6`).
    pub impact_radial_expand: f32,
    /// Mist cloud radius growth rate in `m/s` as mist billows & impacts water (default `0.95`).
    pub mist_growth_rate: f32,
    /// Buoyant upward acceleration in `m/s²` lifting fresh plunge-pool mist plumes (default `2.2`).
    pub mist_updraft: f32,
    /// Whether expired particles deterministically respawn at configured emitters (default `true`).
    pub respawn_enabled: bool,
}

impl Default for FluidParticlesConfig {
    fn default() -> Self {
        Self {
            particle_count: DEFAULT_FLUID_PARTICLE_COUNT,
            gravity: -9.81,
            water_level_y: 0.0,
            wind_velocity: [1.6, 0.15, 0.45],
            curl_frequency: 0.38,
            curl_amplitude: 4.6,
            mist_drag: 3.0,
            droplet_drag: 1.5,
            water_restitution: 0.32,
            impact_radial_expand: 3.6,
            mist_growth_rate: 0.95,
            mist_updraft: 2.2,
            respawn_enabled: true,
        }
    }
}

/// Niagara mist/foam lifecycle & bounding parameters aligned with FluidFlux `NS_FluxDust` and
/// `NS_FluxFoam`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParticlesNiagaraParams {
    /// Maximum expanding waterfall mist billboard radius in meters (default `3.6`).
    pub mist_max_radius_m: f32,
}

impl Default for FluidParticlesNiagaraParams {
    fn default() -> Self {
        Self {
            mist_max_radius_m: 3.6,
        }
    }
}

/// Descriptor for coupling [`FluidParticlesGpu`] spawning and rock-bed collision to a live
/// UE 5.9 FluidFlux shallow-water (`SWE`) simulation grid (`NS_FluxSplashArea` parity).
///
/// `origin_xz` is ALWAYS the world-space domain center `[cx, cz]` in meters, and `size_xz` is
/// `[size_x, size_z]` in meters:
/// - `u_along_neg_z == false`: `fp_x = cx + (u - 0.5) * size_x`, `fp_z = cz + (v - 0.5) * size_z`.
/// - `u_along_neg_z == true` (UE 5.9 `FluxWaterfallMap` orientation):
///   `fp_x = cx + (v - 0.5) * size_x`, `fp_z = cz + (0.5 - u) * size_z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweSplashFieldDesc {
    /// SWE grid width in cells (along `u`).
    pub width: u32,
    /// SWE grid height in cells (along `v`).
    pub height: u32,
    /// World-space domain center `[cx, cz]` in meters.
    pub origin_xz: [f32; 2],
    /// World-space domain extents `[size_x, size_z]` in meters.
    pub size_xz: [f32; 2],
    /// Reference ceiling elevation `Y` in meters corresponding to `ground_cm == 0.0`.
    pub top_y_m: f32,
    /// When `true`, maps SWE `u` along `-Z` and `v` along `+X` (UE 5.9 `FluxWaterfallMap` convention).
    pub u_along_neg_z: bool,
    /// Minimum dimensionless bedrock slope (`|∇y|`) required to trigger cliff-lip splash respawn.
    pub slope_threshold: f32,
    /// Minimum SWE flow speed (`length(vel_xy)`) required to trigger rapids/plunge splash respawn.
    pub speed_threshold: f32,
}

impl Default for SweSplashFieldDesc {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            origin_xz: [0.0, 0.0],
            size_xz: [1.0, 1.0],
            top_y_m: 0.0,
            u_along_neg_z: false,
            slope_threshold: 0.35,
            speed_threshold: 2.0,
        }
    }
}

/// 48-byte GPU uniform block bound at `@group(1) @binding(0)` by `cs_step_fluid_particles`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuSweSplashUniforms {
    /// `[width, height, swe_enabled (0/1), u_along_neg_z (0/1)]`
    dims_flags: [u32; 4],
    /// `[origin_x, origin_z, size_x, size_z]`
    origin_size: [f32; 4],
    /// `[top_y_m, slope_threshold, speed_threshold, 0.0]`
    params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSweSplashUniforms>() == 48);

impl GpuSweSplashUniforms {
    #[inline]
    fn disabled() -> Self {
        Self {
            dims_flags: [1, 1, 0, 0],
            origin_size: [0.0, 0.0, 1.0, 1.0],
            params: [0.0, 0.35, 2.0, 0.0],
        }
    }

    #[inline]
    fn from_desc(desc: SweSplashFieldDesc) -> Self {
        let enabled = u32::from(desc.width > 0 && desc.height > 0);
        Self {
            dims_flags: [
                desc.width.max(1),
                desc.height.max(1),
                enabled,
                u32::from(desc.u_along_neg_z),
            ],
            origin_size: [
                desc.origin_xz[0],
                desc.origin_xz[1],
                desc.size_xz[0].abs().max(0.01),
                desc.size_xz[1].abs().max(0.01),
            ],
            params: [
                desc.top_y_m,
                desc.slope_threshold.max(0.0),
                desc.speed_threshold.max(0.0),
                0.0,
            ],
        }
    }
}

/// World-space rock-ledge collision shelf along a waterfall drop.
///
/// Evaluated in `cs_step_fluid_particles` as a horizontal capsule shelf centered at `center`
/// extending `[-half_width_m, +half_width_m]` laterally perpendicular to `outward_normal` with
/// collision radius `radius_m` (`<= 0.0` disables the slot).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidRockLedgeCollider {
    /// World-space center `[x, y, z]` of the protruding cliff ledge (m).
    pub center: [f32; 3],
    /// Capsule cross-section radius in meters (`<= 0.0` disables this collider).
    pub radius_m: f32,
    /// Normalized outward deflection direction `[nx, ny, nz]`.
    pub outward_normal: [f32; 3],
    /// Lateral half-width along the cliff face in meters.
    pub half_width_m: f32,
}

impl FluidRockLedgeCollider {
    /// Construct an active rock-ledge capsule collider.
    #[must_use]
    pub fn new(
        center: [f32; 3],
        radius_m: f32,
        outward_normal: [f32; 3],
        half_width_m: f32,
    ) -> Self {
        let normal = normalize_or(outward_normal, [0.0, 0.45, 0.89]);
        Self {
            center,
            radius_m: radius_m.max(0.05),
            outward_normal: normal,
            half_width_m: half_width_m.max(0.25),
        }
    }

    #[inline]
    fn to_gpu_pair(self) -> ([f32; 4], [f32; 4]) {
        let normal = normalize_or(self.outward_normal, [0.0, 0.45, 0.89]);
        (
            [self.center[0], self.center[1], self.center[2], self.radius_m.max(0.0)],
            [normal[0], normal[1], normal[2], self.half_width_m.max(0.0)],
        )
    }
}

/// Automatically derive up to `3` rock-ledge collision shelves from configured emitters.
///
/// Uses explicit enabled [`FluidEmitterKind::LedgeImpact`] emitters first; if none are present
/// and a waterfall lip emitter (`WaterfallCrest` or `WaterfallSheetStream`) sits `> 3.5 m` above
/// `water_level_y`, generates two analytical ballistic ledges at `38%` and `71%` of the drop.
#[must_use]
pub fn derive_rock_ledges_from_emitters(
    emitters: &[FluidParticleEmitter],
    water_level_y: f32,
) -> [FluidRockLedgeCollider; MAX_FLUID_ROCK_LEDGES] {
    let mut out = [FluidRockLedgeCollider::default(); MAX_FLUID_ROCK_LEDGES];
    let mut count = 0usize;

    for em in emitters {
        if !em.is_enabled() || em.flags[0] != FluidEmitterKind::LedgeImpact as u32 {
            continue;
        }
        let ext = em.extent_spread;
        let ext_len = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
        let half_w = ext_len.max(em.origin_radius[3]).max(1.4);
        let radius = (em.origin_radius[3] * 1.15).clamp(0.75, 1.85);
        let normal = normalize_or(
            [em.dir_speed[0], em.dir_speed[1].max(0.28), em.dir_speed[2]],
            [0.0, 0.45, 0.89],
        );
        out[count] = FluidRockLedgeCollider::new(
            [em.origin_radius[0], em.origin_radius[1], em.origin_radius[2]],
            radius,
            normal,
            half_w,
        );
        count += 1;
        if count >= MAX_FLUID_ROCK_LEDGES {
            return out;
        }
    }

    if count == 0 {
        for em in emitters {
            if !em.is_enabled() {
                continue;
            }
            let ek = em.flags[0];
            if ek != FluidEmitterKind::WaterfallCrest as u32
                && ek != FluidEmitterKind::WaterfallSheetStream as u32
            {
                continue;
            }
            let lip_y = em.origin_radius[1];
            let drop_h = lip_y - water_level_y;
            if drop_h <= 3.5 {
                continue;
            }
            let fall_t = (2.0 * drop_h / 9.81).sqrt();
            let dir = normalize_or(
                [em.dir_speed[0], em.dir_speed[1], em.dir_speed[2]],
                [0.42, -0.90, 0.0],
            );
            let horiz_dir = normalize_or([dir[0], 0.0, dir[2]], [1.0, 0.0, 0.0]);
            let v_lip = em.dir_speed[3].max(1.5);
            let v_horiz = (horiz_dir[0] * dir[0] + horiz_dir[2] * dir[2]) * v_lip;
            let v_vert0 = -dir[1] * v_lip;
            let ext = em.extent_spread;
            let half_w = (ext[0] * ext[0] + ext[2] * ext[2]).sqrt().max(1.6);

            for (tier, frac) in [(0usize, 0.38_f32), (1usize, 0.71_f32)] {
                let t = frac * fall_t;
                let y = (lip_y - v_vert0 * t - 0.5 * 9.81 * t * t).max(water_level_y + 0.9);
                let horiz_dist = (v_horiz * t).max(0.2);
                let cx = em.origin_radius[0] + horiz_dir[0] * horiz_dist;
                let cz = em.origin_radius[2] + horiz_dir[2] * horiz_dist;
                let out_n = normalize_or(
                    [horiz_dir[0] * 0.85, 0.45, horiz_dir[2] * 0.85],
                    [0.0, 0.45, 0.89],
                );
                out[tier] = FluidRockLedgeCollider::new(
                    [cx, y, cz],
                    0.85 + 0.18 * (tier as f32),
                    out_n,
                    half_w * (0.62 + 0.14 * (tier as f32)),
                );
            }
            break;
        }
    }

    out
}

impl FluidParticlesConfig {
    /// Pack config, Niagara mist parameters, step delta, and explicit rock-ledge colliders into
    /// 176-byte [`GpuFluidParticlesUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms_with_ledges(
        &self,
        emitter_count: u32,
        step_counter: u32,
        dt: f32,
        elapsed_time_s: f32,
        niagara: &FluidParticlesNiagaraParams,
        ledges: &[FluidRockLedgeCollider; MAX_FLUID_ROCK_LEDGES],
    ) -> GpuFluidParticlesUniforms {
        let count = self.particle_count.max(1);
        let flags = u32::from(self.respawn_enabled);
        let mut ledge_centers_radius = [[0.0_f32; 4]; MAX_FLUID_ROCK_LEDGES];
        let mut ledge_normals_half_w = [[0.0_f32; 4]; MAX_FLUID_ROCK_LEDGES];
        for i in 0..MAX_FLUID_ROCK_LEDGES {
            let (cr, nh) = ledges[i].to_gpu_pair();
            ledge_centers_radius[i] = cr;
            ledge_normals_half_w[i] = nh;
        }
        GpuFluidParticlesUniforms {
            counts: [count, emitter_count.min(MAX_FLUID_EMITTERS as u32), step_counter, flags],
            sim_params: [
                dt.clamp(1e-5, 0.1),
                elapsed_time_s.max(0.0),
                self.gravity,
                self.water_level_y,
            ],
            wind_curl: [
                self.wind_velocity[0],
                self.wind_velocity[1],
                self.wind_velocity[2],
                self.curl_frequency.max(0.01),
            ],
            physics_params: [
                self.curl_amplitude.max(0.0),
                self.mist_drag.max(0.0),
                self.droplet_drag.max(0.0),
                self.water_restitution.clamp(0.0, 0.95),
            ],
            mist_params: [
                self.impact_radial_expand.max(0.0),
                self.mist_growth_rate.max(0.0),
                self.mist_updraft.max(0.0),
                niagara.mist_max_radius_m.max(0.5),
            ],
            ledge_centers_radius,
            ledge_normals_half_w,
        }
    }

    /// Pack config, Niagara mist parameters, and step delta into 176-byte
    /// [`GpuFluidParticlesUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms_with(
        &self,
        emitter_count: u32,
        step_counter: u32,
        dt: f32,
        elapsed_time_s: f32,
        niagara: &FluidParticlesNiagaraParams,
    ) -> GpuFluidParticlesUniforms {
        self.to_gpu_uniforms_with_ledges(
            emitter_count,
            step_counter,
            dt,
            elapsed_time_s,
            niagara,
            &[FluidRockLedgeCollider::default(); MAX_FLUID_ROCK_LEDGES],
        )
    }

    /// Pack config and step delta into 176-byte [`GpuFluidParticlesUniforms`].
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        emitter_count: u32,
        step_counter: u32,
        dt: f32,
        elapsed_time_s: f32,
    ) -> GpuFluidParticlesUniforms {
        self.to_gpu_uniforms_with(
            emitter_count,
            step_counter,
            dt,
            elapsed_time_s,
            &FluidParticlesNiagaraParams::default(),
        )
    }
}

/// 176-byte GPU uniform block bound at `@group(0) @binding(0)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluidParticlesUniforms {
    /// `[particle_count, emitter_count, step_counter, flags_bitmask]`
    pub counts: [u32; 4],
    /// `[dt, elapsed_time_s, gravity, water_level_y]`
    pub sim_params: [f32; 4],
    /// `[wind_x, wind_y, wind_z, curl_frequency]`
    pub wind_curl: [f32; 4],
    /// `[curl_amplitude, mist_drag, droplet_drag, water_restitution]`
    pub physics_params: [f32; 4],
    /// `[impact_radial_expand, mist_growth_rate, mist_updraft, mist_max_radius_m]`
    pub mist_params: [f32; 4],
    /// Mid-fall rock-ledge capsule centers & radii `[cx, cy, cz, radius_m]` (`radius_m <= 0` inactive).
    pub ledge_centers_radius: [[f32; 4]; MAX_FLUID_ROCK_LEDGES],
    /// Mid-fall rock-ledge outward normals & lateral half-widths `[nx, ny, nz, half_width_m]`.
    pub ledge_normals_half_w: [[f32; 4]; MAX_FLUID_ROCK_LEDGES],
}

const _: () = assert!(std::mem::size_of::<GpuFluidParticlesUniforms>() == 176);

/// 16-byte GPU `DrawIndirectArgs` ABI buffer populated atomically by `cs_step_fluid_particles`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct GpuFluidIndirectArgs {
    /// Vertices per particle billboard (`6` for two-triangle quad).
    pub vertex_count: u32,
    /// Atomically incremented alive particle count written by compute pass.
    pub instance_count: u32,
    /// First vertex (`0`).
    pub first_vertex: u32,
    /// First instance (`0`).
    pub first_instance: u32,
}

impl GpuFluidIndirectArgs {
    /// Zeroed indirect draw arguments ready to be copied before a compute step.
    #[must_use]
    pub const fn cleared(vertex_count: u32) -> Self {
        Self {
            vertex_count,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        }
    }
}

/// Readback diagnostics summary for verifying GPU fluid particle physics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidParticlesStats {
    /// Total buffer capacity.
    pub total_count: usize,
    /// Active living particle count.
    pub alive_count: usize,
    /// Count of `WaterfallMist` particles.
    pub waterfall_mist_count: usize,
    /// Count of `PlungeSpray` particles.
    pub plunge_spray_count: usize,
    /// Count of `SurfFoam` particles.
    pub surf_foam_count: usize,
    /// Count of `WadeSplash` particles.
    pub wade_splash_count: usize,
    /// Count of `WaterfallStream` particles.
    pub waterfall_stream_count: usize,
    /// Count of particles that have impacted the water surface during their current lifetime.
    pub impacted_water_count: usize,
    /// Count of particles that have collided with a mid-fall rock ledge.
    pub impacted_ledge_count: usize,
    /// True iff every particle position, velocity, size, and color is finite.
    pub all_finite: bool,
    /// Mean particle size of `WaterfallMist` particles in meters.
    pub mean_mist_size_m: f32,
    /// Maximum particle size among `WaterfallMist` particles in meters.
    pub max_mist_size_m: f32,
    /// Root-mean-square horizontal radial spread of `WaterfallMist` particles around their XZ centroid (m).
    pub mist_radial_spread_m: f32,
    /// Mean speed across all living particles in `m/s`.
    pub mean_speed_mps: f32,
}

impl FluidParticlesStats {
    /// Compute aggregate statistics across a slice of read-back [`FluidParticle`]s.
    #[must_use]
    pub fn from_particles(particles: &[FluidParticle]) -> Self {
        let mut stats = Self {
            total_count: particles.len(),
            all_finite: true,
            ..Self::default()
        };

        let mut mist_size_sum = 0.0_f64;
        let mut speed_sum = 0.0_f64;
        let mut emitter_mist_sum_xz = [(0.0_f64, 0.0_f64, 0_usize); MAX_FLUID_EMITTERS];

        for p in particles {
            if !p.is_finite() {
                stats.all_finite = false;
            }
            if !p.is_alive() {
                continue;
            }
            stats.alive_count += 1;
            if p.has_impacted_water() {
                stats.impacted_water_count += 1;
            }
            if p.has_impacted_ledge() {
                stats.impacted_ledge_count += 1;
            }
            let v = p.velocity();
            let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if spd.is_finite() {
                speed_sum += f64::from(spd);
            }

            match p.kind() {
                FluidParticleKind::WaterfallMist => {
                    stats.waterfall_mist_count += 1;
                    let sz = p.size();
                    mist_size_sum += f64::from(sz);
                    stats.max_mist_size_m = stats.max_mist_size_m.max(sz);
                    let e_slot = (p.emitter_index() as usize).min(MAX_FLUID_EMITTERS - 1);
                    emitter_mist_sum_xz[e_slot].0 += f64::from(p.pos_age[0]);
                    emitter_mist_sum_xz[e_slot].1 += f64::from(p.pos_age[2]);
                    emitter_mist_sum_xz[e_slot].2 += 1;
                }
                FluidParticleKind::PlungeSpray => stats.plunge_spray_count += 1,
                FluidParticleKind::SurfFoam | FluidParticleKind::CrestSpray => {
                    stats.surf_foam_count += 1;
                }
                FluidParticleKind::WadeSplash => stats.wade_splash_count += 1,
                FluidParticleKind::WaterfallStream => stats.waterfall_stream_count += 1,
            }
        }

        if stats.alive_count > 0 {
            stats.mean_speed_mps = (speed_sum / stats.alive_count as f64) as f32;
        }
        if stats.waterfall_mist_count > 0 {
            let n = stats.waterfall_mist_count as f64;
            stats.mean_mist_size_m = (mist_size_sum / n) as f32;
            let mut r2_sum = 0.0_f64;
            for p in particles {
                if p.is_alive() && p.kind() == FluidParticleKind::WaterfallMist {
                    let e_slot = (p.emitter_index() as usize).min(MAX_FLUID_EMITTERS - 1);
                    let (sx, sz, count) = emitter_mist_sum_xz[e_slot];
                    if count > 0 {
                        let cx = sx / (count as f64);
                        let cz = sz / (count as f64);
                        let dx = f64::from(p.pos_age[0]) - cx;
                        let dz = f64::from(p.pos_age[2]) - cz;
                        r2_sum += dx * dx + dz * dz;
                    }
                }
            }
            stats.mist_radial_spread_m = (r2_sum / n).sqrt() as f32;
        }
        stats
    }
}

// ============================================================================
// 2. Deterministic CPU Seeder & Preset Builders
// ============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_unit(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn emitter_spawn_weight(emitter_kind: u32) -> u32 {
    match emitter_kind {
        6 | 0 => 5, // WaterfallSheetStream | WaterfallCrest
        2 | 5 => 3, // PlungePoolBoil | FloodRapids
        1 | 3 => 2, // LedgeImpact | SurfRoller
        _ => 1,     // WadeSplash
    }
}

/// Default multi-domain waterfall + coastal surf + wading splash emitter preset.
///
/// Configures 7 complementary emitters matching FluidFlux waterfall & coastal surf dynamics:
/// 1. High-density continuous waterfall sheet curtain (`WaterfallSheetStream`, `2.0..12.0 m/s`)
/// 2. Waterfall crest spillway (`WaterfallCrest`)
/// 3. Upper & lower intermediate basalt cliff ledge impacts (`LedgeImpact`)
/// 4. Plunge pool boil & radial mist plume (`PlungePoolBoil`)
/// 5. Coastal shoaling surf roller spray (`SurfRoller`)
/// 6. Player wading/swimming splash ring (`WadeSplash`)
#[must_use]
pub fn default_waterfall_and_surf_emitters(water_level_y: f32) -> Vec<FluidParticleEmitter> {
    vec![
        FluidParticleEmitter::waterfall_sheet_stream(
            [-12.0, water_level_y + 14.0, -8.0],
            [0.0, 0.0, 3.2],
            [0.42, -0.90, 0.0],
            2.0,
            12.0,
            0.58,
        ),
        FluidParticleEmitter::waterfall_crest(
            [-12.0, water_level_y + 14.0, -8.0],
            [0.0, 0.0, 3.2],
            [0.42, -0.90, 0.0],
            5.4,
            0.60,
            0.35,
        ),
        FluidParticleEmitter::ledge_impact(
            [-9.6, water_level_y + 8.6, -8.0],
            [0.0, 0.0, 2.4],
            [0.82, 0.46, 0.05],
            5.6,
            0.70,
        ),
        FluidParticleEmitter::ledge_impact(
            [-7.6, water_level_y + 4.1, -8.0],
            [0.0, 0.0, 2.8],
            [0.84, 0.42, -0.05],
            6.0,
            0.78,
        ),
        FluidParticleEmitter::plunge_pool_boil(
            [-5.2, water_level_y + 0.12, -8.0],
            2.8,
            4.2,
            0.72,
        ),
        FluidParticleEmitter::surf_roller(
            [18.0, water_level_y + 0.45, 6.0],
            [0.0, 0.0, 12.0],
            [-0.58, 0.76, 0.28],
            4.4,
            0.85,
        ),
        FluidParticleEmitter::wade_splash(
            [6.5, water_level_y + 0.08, 2.0],
            [1.8, -0.6],
            3.4,
            0.42,
        ),
    ]
}

fn spawn_particle_at_emitter_cpu(
    idx: u32,
    emitter_idx: u32,
    emitter: &FluidParticleEmitter,
    water_level_y: f32,
) -> FluidParticle {
    let s0 = hash_u32(idx.wrapping_mul(747_796_405).wrapping_add(2_891_336_453));
    let s1 = hash_u32(s0 ^ 0x9E37_79B9);
    let s2 = hash_u32(s1 ^ 0x85EB_CA6B);
    let s3 = hash_u32(s2 ^ 0xC2B2_AE35);
    let s4 = hash_u32(s3 ^ 0x27D4_EB2F);

    let u0 = hash_unit(s0);
    let u1 = hash_unit(s1);
    let u2 = hash_unit(s2);
    let u3 = hash_unit(s3);
    let u4 = hash_unit(s4);
    let u_tier = hash_unit(s4 ^ 0xA511_E9B3);
    let u_rad = hash_unit(s4 ^ 0x63D8_3595);

    let u_split = hash_unit(s0 ^ 0x9E37_79B9);
    let is_surf_roller = emitter.flags[0] == FluidEmitterKind::SurfRoller as u32;
    let use_primary = u0 <= emitter.size_life_bias[3].clamp(0.0, 1.0);
    let raw_kind = if is_surf_roller {
        if u_split < 0.30 {
            FluidParticleKind::SurfFoam as u32
        } else if u_split < 0.45 {
            FluidParticleKind::WaterfallMist as u32
        } else if u_split < 0.70 {
            FluidParticleKind::CrestSpray as u32
        } else if u_split < 0.85 {
            FluidParticleKind::PlungeSpray as u32
        } else if u_split < 0.94 {
            FluidParticleKind::SurfFoam as u32
        } else {
            FluidParticleKind::WaterfallMist as u32
        }
    } else if use_primary {
        emitter.flags[1]
    } else {
        emitter.flags[2]
    };
    let kind = FluidParticleKind::from_u32(raw_kind);

    let angle = u1 * std::f32::consts::TAU;
    let (sin_a, cos_a) = angle.sin_cos();
    let is_plunge_boil = emitter.flags[0] == FluidEmitterKind::PlungePoolBoil as u32;
    let rad = if is_plunge_boil {
        emitter.origin_radius[3] * u_rad.powf(0.45) * (0.45 + 0.95 * u2)
    } else {
        emitter.origin_radius[3] * u2.sqrt()
    };
    let raw_line = u3 * 2.0 - 1.0;
    let is_waterfall_lip = emitter.flags[0] == FluidEmitterKind::WaterfallCrest as u32
        || emitter.flags[0] == FluidEmitterKind::WaterfallSheetStream as u32;
    let line_t = if is_waterfall_lip {
        (raw_line + 0.12 * (raw_line * 5.0 * std::f32::consts::PI).sin()).clamp(-1.0, 1.0)
    } else {
        raw_line
    };
    let chute_factor = 0.5 + 0.5 * (line_t * 5.0 * std::f32::consts::PI).cos();
    let along_offset = if is_waterfall_lip { u4 * 0.65 } else { 0.0 };
    let y_jitter = if is_plunge_boil && kind == FluidParticleKind::WaterfallMist {
        0.18 + 2.2 * u_tier * u_tier
    } else if is_plunge_boil {
        0.05 + 0.45 * u4
    } else {
        (u4 - 0.5) * 0.25
    };

    let pos_y_raw = if is_surf_roller && u_split >= 0.85 {
        water_level_y + 0.04 + 0.42 * u4
    } else {
        (emitter.origin_radius[1]
            + emitter.extent_spread[1] * line_t
            + y_jitter
            + emitter.dir_speed[1] * along_offset)
            .max(water_level_y + 0.02)
    };
    let pos = [
        emitter.origin_radius[0]
            + emitter.extent_spread[0] * line_t
            + cos_a * rad
            + emitter.dir_speed[0] * along_offset,
        pos_y_raw,
        emitter.origin_radius[2]
            + emitter.extent_spread[2] * line_t
            + sin_a * rad
            + emitter.dir_speed[2] * along_offset,
    ];

    let base_speed = if emitter.flags[0] == FluidEmitterKind::WaterfallSheetStream as u32 {
        let min_s = (emitter.dir_speed[3] - emitter.extent_spread[3]).max(0.5);
        let max_s = (emitter.dir_speed[3] + emitter.extent_spread[3]).max(min_s + 0.5);
        let t = (0.28 * u4 + 0.44 * chute_factor + 0.28 * u2).clamp(0.0, 1.0);
        min_s + (max_s - min_s) * t
    } else if emitter.flags[0] == FluidEmitterKind::WaterfallCrest as u32 {
        let t = (0.45 + 0.85 * u4 + 0.25 * chute_factor).clamp(0.35, 1.65);
        emitter.dir_speed[3] * t
    } else {
        emitter.dir_speed[3] + (u4 - 0.5) * 2.0 * emitter.extent_spread[3]
    };

    let vel = match emitter.flags[0] {
        2 => {
            // PlungePoolBoil: staggered radial spread & multi-tier buoyant mist vs crisp crown spray
            if kind == FluidParticleKind::WaterfallMist {
                let radial_mult = 0.55 + 1.15 * u_rad;
                let up_vel = base_speed.abs() * (0.38 + 1.15 * u_tier) + 0.95 * u_tier;
                [
                    cos_a * base_speed * radial_mult,
                    up_vel,
                    sin_a * base_speed * radial_mult,
                ]
            } else {
                let radial_mult = 0.52 + 0.65 * u_rad;
                [
                    cos_a * base_speed * radial_mult,
                    base_speed.abs() * (0.65 + 0.78 * u2),
                    sin_a * base_speed * radial_mult,
                ]
            }
        }
        3 => {
            // SurfRoller: deterministic split into offshore-sheared spindrift, ballistic droplet arcs, & shallow bore plumes
            let len_xz = emitter.dir_speed[0].hypot(emitter.dir_speed[2]);
            let (shore_x, shore_z) = if len_xz > 1e-4 {
                (emitter.dir_speed[0] / len_xz, emitter.dir_speed[2] / len_xz)
            } else {
                (-1.0, 0.0)
            };
            if u_split < 0.45 {
                let sea_spd = 1.35 + 2.15 * u4;
                [
                    -shore_x * sea_spd + cos_a * 0.65,
                    0.85 + 1.55 * u2,
                    -shore_z * sea_spd + sin_a * 0.65,
                ]
            } else if u_split < 0.85 {
                let arc_spd = base_speed.max(3.4) * (1.10 + 0.55 * u4);
                [
                    shore_x * arc_spd + cos_a * 0.95,
                    (emitter.dir_speed[1] * arc_spd).max(1.8) + 1.8 * u2,
                    shore_z * arc_spd + sin_a * 0.95,
                ]
            } else {
                [
                    shore_x * (base_speed * 0.65) + cos_a * 0.90,
                    0.45 + 1.15 * u2,
                    shore_z * (base_speed * 0.65) + sin_a * 0.90,
                ]
            }
        }
        4 => {
            // WadeSplash: cone spray around character contact ring
            [
                cos_a * base_speed * 0.52 + emitter.dir_speed[0] * 0.4,
                base_speed.abs() * (0.68 + 0.38 * u3),
                sin_a * base_speed * 0.52 + emitter.dir_speed[2] * 0.4,
            ]
        }
        5 => {
            // FloodRapids: directional channel bore surge with upward spray boil
            [
                emitter.dir_speed[0] * base_speed + cos_a * emitter.extent_spread[3] * 0.45,
                (emitter.dir_speed[1] * base_speed).max(0.35) + u2 * emitter.extent_spread[3] * 0.55,
                emitter.dir_speed[2] * base_speed + sin_a * emitter.extent_spread[3] * 0.45,
            ]
        }
        0 | 6 => {
            // WaterfallCrest / WaterfallSheetStream: dense forward+downward spillway arc
            let jitter = emitter.extent_spread[3] * 0.24;
            [
                emitter.dir_speed[0] * base_speed + cos_a * jitter,
                emitter.dir_speed[1] * base_speed + (u2 - 0.35) * jitter * 0.65,
                emitter.dir_speed[2] * base_speed + sin_a * jitter,
            ]
        }
        _ => [
            emitter.dir_speed[0] * base_speed + cos_a * emitter.extent_spread[3] * 0.38,
            emitter.dir_speed[1] * base_speed + (u2 - 0.3) * emitter.extent_spread[3] * 0.35,
            emitter.dir_speed[2] * base_speed + sin_a * emitter.extent_spread[3] * 0.38,
        ],
    };

    let min_life = emitter.size_life_bias[1].max(0.1);
    let max_life = emitter.size_life_bias[2].max(min_life + 0.05);
    let life = if is_plunge_boil && kind == FluidParticleKind::WaterfallMist {
        let low_l = min_life * 0.72;
        let high_l = max_life * 2.15;
        (low_l + (high_l - low_l) * (0.35 * u3 + 0.65 * u_tier)).clamp(0.15, 65.0)
    } else {
        min_life + (max_life - min_life) * u3
    };

    let (base_size, mut color_alpha) = match kind {
        FluidParticleKind::WaterfallMist => (
            (emitter.size_life_bias[0] * (1.15 + 1.15 * u2)).clamp(0.42, 1.25),
            [0.91, 0.94, 0.98, 0.25],
        ),
        FluidParticleKind::PlungeSpray => (
            (emitter.size_life_bias[0] * 0.68 * (0.75 + 0.65 * u2)).max(0.08),
            [0.95, 0.98, 1.0, 0.36],
        ),
        FluidParticleKind::SurfFoam => (
            emitter.size_life_bias[0] * (0.85 + 0.65 * u2),
            [0.92, 0.98, 1.0, 0.42],
        ),
        FluidParticleKind::CrestSpray => (
            (emitter.size_life_bias[0] * 0.68 * (0.65 + 0.55 * u2)).max(0.045),
            [0.92, 0.98, 1.0, 0.28],
        ),
        FluidParticleKind::WadeSplash => (
            (emitter.size_life_bias[0] * (0.85 + 0.55 * u2)).max(0.035),
            [0.93, 0.97, 1.0, 0.42],
        ),
        FluidParticleKind::WaterfallStream => (
            (emitter.size_life_bias[0] * (0.85 + 0.65 * u2)).max(0.16),
            [0.95, 0.98, 1.0, 0.36],
        ),
    };

    if is_surf_roller {
        let h_surf = (pos[1] - water_level_y).max(0.0);
        let raw_low = 1.0 - ((h_surf - 0.35) / 0.90).clamp(0.0, 1.0);
        let smooth_low = raw_low * raw_low * (3.0 - 2.0 * raw_low);
        let shallow_t = if u_split >= 0.85 {
            smooth_low.max(0.82)
        } else {
            smooth_low
        };
        color_alpha[0] = 0.92 + (0.95 - 0.92) * shallow_t;
        color_alpha[1] = 0.98 + (0.90 - 0.98) * shallow_t;
        color_alpha[2] = 1.0 + (0.80 - 1.0) * shallow_t;
    }

    FluidParticle::new(pos, vel, base_size, color_alpha, kind, emitter_idx, s4, life)
}

/// Build an initial deterministic particle pool distributed across enabled emitters by spawn weight.
#[must_use]
pub fn build_initial_fluid_particles(
    particle_count: u32,
    emitters: &[FluidParticleEmitter],
    water_level_y: f32,
) -> Vec<FluidParticle> {
    let count = particle_count.max(1);
    let mut weighted_indices = Vec::with_capacity(emitters.len() * 4);
    for (i, e) in emitters.iter().enumerate() {
        if e.is_enabled() {
            let w = emitter_spawn_weight(e.flags[0]);
            for _ in 0..w {
                weighted_indices.push(i as u32);
            }
        }
    }

    let mut out = Vec::with_capacity(count as usize);
    if weighted_indices.is_empty() {
        // Scenes with zero enabled emitters (e.g. calm/storm open-ocean, buoyancy tanks, cutaway
        // sections, or SWE-only splash fields) seed dormant unspawned slots rather than a phantom
        // plunge-pool waterfall boil at world origin (0, water_level_y, 0).
        for i in 0..count {
            let seed = hash_u32(i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453));
            out.push(FluidParticle {
                pos_age: [0.0, water_level_y, 0.0, 0.0],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, seed, 0],
            });
        }
        return out;
    }

    for i in 0..count {
        let e_idx = weighted_indices[(i as usize) % weighted_indices.len()];
        out.push(spawn_particle_at_emitter_cpu(
            i,
            e_idx,
            &emitters[e_idx as usize],
            water_level_y,
        ));
    }
    out
}

// ============================================================================
// 3. WGSL Compute Shader (`cs_step_fluid_particles`)
// ============================================================================

/// 48-byte GPU uniform block bound at `@group(2) @binding(0)` by `cs_step_fluid_particles`,
/// `cs_prepare_air_field`, and `cs_update_air_field`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuLipAirUniforms {
    /// `[lip_enabled (0/1), max_lip_count, air_grid_dim (32), prefer_lip_pct (0..100)]`
    dims: [u32; 4],
    /// `[weber_crit (12.0), air_flare_height_m (2.8), rt_pulse_strength (1.0), air_drag_coupling (1.0)]`
    params: [f32; 4],
    /// `[reserved0, reserved1, reserved2, reserved3]`
    reserved: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuLipAirUniforms>() == 48);

impl GpuLipAirUniforms {
    #[inline]
    fn new(lip_enabled: bool, max_lip_count: u32, prefer_lip_pct: u32) -> Self {
        Self {
            dims: [
                u32::from(lip_enabled),
                max_lip_count,
                AIR_FIELD_GRID_DIM,
                prefer_lip_pct.min(100),
            ],
            params: [12.0, 2.8, 1.0, 1.0],
            reserved: [0.0; 4],
        }
    }
}

const AIR_STORAGE_VEC4_LEN: usize =
    2 + (AIR_FIELD_GRID_DIM as usize) * (AIR_FIELD_GRID_DIM as usize) + 128;
const SWE_SPAWN_TABLE_CAP: usize = 256;
// 16-byte atomic header + 256 steep candidates (32 B each) + 256 rapids candidates (32 B each) = 16,400 B.
const SWE_SPAWN_TABLE_BYTES: u64 = 16 + 2 * (SWE_SPAWN_TABLE_CAP as u64) * 32;

/// Standalone Metal-safe WGSL compute shader populating the `32×32` 2D entrained-air downdraft
/// and plunge-pool radial flare field (`cs_prepare_air_field` + `cs_update_air_field`).
pub const FLUID_AIR_FIELD_WGSL: &str = r#"
struct FluidParticlesUniforms {
    counts: vec4<u32>,
    sim_params: vec4<f32>,
    wind_curl: vec4<f32>,
    physics_params: vec4<f32>,
    mist_params: vec4<f32>,
    ledge_centers_radius: array<vec4<f32>, 3>,
    ledge_normals_half_w: array<vec4<f32>, 3>,
};

struct FluidEmitter {
    origin_radius: vec4<f32>,
    dir_speed: vec4<f32>,
    extent_spread: vec4<f32>,
    size_life_bias: vec4<f32>,
    flags: vec4<u32>,
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

struct LipAirUniforms {
    dims: vec4<u32>,
    params: vec4<f32>,
    reserved: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FluidParticlesUniforms;
@group(0) @binding(1) var<storage, read> emitters: array<FluidEmitter>;
@group(0) @binding(2) var<uniform> lip_air_u: LipAirUniforms;
@group(0) @binding(3) var<storage, read> lip_segments: array<GpuLipSegment>;
@group(0) @binding(4) var<storage, read> lip_count_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> air_rw: array<vec4<f32>>;

const EMIT_WATERFALL_CREST: u32 = 0u;
const EMIT_WATERFALL_SHEET_STREAM: u32 = 6u;

fn safe_normalize_2d_air(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn active_lip_count_air() -> u32 {
    if (lip_air_u.dims.x == 0u) {
        return 0u;
    }
    let buf_cap = arrayLength(&lip_segments);
    let gpu_cnt = select(0u, lip_count_buf[0], arrayLength(&lip_count_buf) > 0u);
    return min(gpu_cnt, min(lip_air_u.dims.y, buf_cap));
}

var<workgroup> wg_em_valid: array<u32, 64>;
var<workgroup> wg_em_prefix: array<u32, 64>;
var<workgroup> wg_pair_scan: array<u32, 32>;
var<workgroup> wg_min_x: array<f32, 32>;
var<workgroup> wg_min_z: array<f32, 32>;
var<workgroup> wg_max_x: array<f32, 32>;
var<workgroup> wg_max_z: array<f32, 32>;
var<workgroup> wg_max_q: array<f32, 32>;
var<workgroup> wg_total_valid_em: u32;

@compute @workgroup_size(32, 1, 1)
fn cs_prepare_air_field(@builtin(local_invocation_index) tid: u32) {
    if (arrayLength(&air_rw) < 1122u) {
        return;
    }
    let water_y = u.sim_params.w;
    let g = max(abs(u.sim_params.z), 0.1);
    let n_lips = active_lip_count_air();
    let lip_sample_n = min(n_lips, 32u);

    var local_min = vec2<f32>(1e9, 1e9);
    var local_max = vec2<f32>(-1e9, -1e9);
    var local_max_q = 0.0;

    if (tid < lip_sample_n) {
        let si = (tid * n_lips) / lip_sample_n;
        let seg = lip_segments[si];
        let lip_xz = seg.pos_q.xz;
        let tau = clamp(seg.vel_tau.w, 0.15, 4.0);
        let imp_xz = lip_xz + seg.vel_tau.xz * tau;
        let out_xz = safe_normalize_2d_air(seg.outward_meta.xy, vec2<f32>(1.0, 0.0));
        let q = max(seg.pos_q.w, 0.01);
        local_max_q = max(local_max_q, q);
        local_min = min(local_min, min(lip_xz, imp_xz));
        local_max = max(local_max, max(lip_xz, imp_xz));
        air_rw[1026u + tid * 2u] = vec4<f32>(lip_xz.x, lip_xz.y, imp_xz.x, imp_xz.y);
        air_rw[1027u + tid * 2u] = vec4<f32>(out_xz.x, out_xz.y, q, max(seg.outward_meta.z, 1.0));
    }

    let e_count = min(u.counts.y, 64u);
    let ei0 = tid * 2u;
    let ei1 = ei0 + 1u;
    var v0 = 0u;
    if (ei0 < e_count) {
        let em0 = emitters[ei0];
        let ek0 = em0.flags.x;
        if (em0.flags.w != 0u && (ek0 == EMIT_WATERFALL_CREST || ek0 == EMIT_WATERFALL_SHEET_STREAM)) {
            v0 = 1u;
        }
    }
    var v1 = 0u;
    if (ei1 < e_count) {
        let em1 = emitters[ei1];
        let ek1 = em1.flags.x;
        if (em1.flags.w != 0u && (ek1 == EMIT_WATERFALL_CREST || ek1 == EMIT_WATERFALL_SHEET_STREAM)) {
            v1 = 1u;
        }
    }
    wg_em_valid[ei0] = v0;
    wg_em_valid[ei1] = v1;
    wg_pair_scan[tid] = v0 + v1;
    workgroupBarrier();

    for (var offset = 1u; offset < 32u; offset = offset * 2u) {
        var add_val = 0u;
        if (tid >= offset) {
            add_val = wg_pair_scan[tid - offset];
        }
        workgroupBarrier();
        wg_pair_scan[tid] = wg_pair_scan[tid] + add_val;
        workgroupBarrier();
    }

    let base_pair = select(0u, wg_pair_scan[tid - 1u], tid > 0u);
    wg_em_prefix[ei0] = base_pair;
    wg_em_prefix[ei1] = base_pair + v0;
    if (tid == 31u) {
        wg_total_valid_em = wg_pair_scan[31u];
    }
    workgroupBarrier();

    for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        let ei = ei0 + pass_i;
        if (ei < e_count && wg_em_valid[ei] != 0u) {
            let slot_base = lip_sample_n + wg_em_prefix[ei] * 5u;
            if (slot_base < 48u) {
                let em = emitters[ei];
                let drop_h = max(em.origin_radius.y - water_y, 0.5);
                let spd = max(em.dir_speed.w, 1.0);
                let v_down0 = max(-em.dir_speed.y * spd, 0.0);
                let tau = (-v_down0 + sqrt(v_down0 * v_down0 + 2.0 * g * drop_h)) / g;
                let out_xz = safe_normalize_2d_air(em.dir_speed.xz, vec2<f32>(1.0, 0.0));
                let q_est = clamp(spd * 0.14, 0.25, 2.2);
                let max_k = min(5u, 48u - slot_base);
                local_max_q = max(local_max_q, q_est);
                for (var k = 0u; k < max_k; k = k + 1u) {
                    let lt = f32(k) * 0.5 - 1.0;
                    let lip_xz = em.origin_radius.xz + em.extent_spread.xz * lt;
                    let imp_xz = lip_xz + em.dir_speed.xz * spd * tau;
                    local_min = min(local_min, min(lip_xz, imp_xz));
                    local_max = max(local_max, max(lip_xz, imp_xz));
                    let s_idx = slot_base + k;
                    air_rw[1026u + s_idx * 2u] = vec4<f32>(lip_xz.x, lip_xz.y, imp_xz.x, imp_xz.y);
                    air_rw[1027u + s_idx * 2u] = vec4<f32>(out_xz.x, out_xz.y, q_est, 1.8);
                }
            }
        }
    }

    wg_min_x[tid] = local_min.x;
    wg_min_z[tid] = local_min.y;
    wg_max_x[tid] = local_max.x;
    wg_max_z[tid] = local_max.y;
    wg_max_q[tid] = local_max_q;
    workgroupBarrier();

    for (var stride = 16u; stride >= 1u; stride = stride >> 1u) {
        if (tid < stride) {
            let other = tid + stride;
            wg_min_x[tid] = min(wg_min_x[tid], wg_min_x[other]);
            wg_min_z[tid] = min(wg_min_z[tid], wg_min_z[other]);
            wg_max_x[tid] = max(wg_max_x[tid], wg_max_x[other]);
            wg_max_z[tid] = max(wg_max_z[tid], wg_max_z[other]);
            wg_max_q[tid] = max(wg_max_q[tid], wg_max_q[other]);
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let src_count = min(lip_sample_n + wg_total_valid_em * 5u, 48u);
        if (src_count == 0u) {
            air_rw[0u] = vec4<f32>(-16.0, -16.0, 32.0, 32.0);
            air_rw[1u] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            let min_xz = vec2<f32>(wg_min_x[0u], wg_min_z[0u]);
            let max_xz = vec2<f32>(wg_max_x[0u], wg_max_z[0u]);
            let center = 0.5 * (min_xz + max_xz);
            let span = max((max_xz - min_xz) + vec2<f32>(26.0, 26.0), vec2<f32>(32.0, 32.0));
            let origin = center - 0.5 * span;
            air_rw[0u] = vec4<f32>(origin.x, origin.y, span.x, span.y);
            air_rw[1u] = vec4<f32>(1.0, f32(src_count), max(wg_max_q[0u], 0.25), 0.0);
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_update_air_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 32u || gid.y >= 32u || arrayLength(&air_rw) < 1122u) {
        return;
    }
    let cell_idx = 2u + gid.y * 32u + gid.x;
    if (air_rw[1u].x < 0.5) {
        air_rw[cell_idx] = vec4<f32>(0.0);
        return;
    }

    let origin = air_rw[0u].xy;
    let size = max(air_rw[0u].zw, vec2<f32>(1.0));
    let src_count = min(u32(air_rw[1u].y), 48u);
    let max_q = max(air_rw[1u].z, 0.25);
    let cell_xz = origin + ((vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / 32.0) * size;

    var peak_down_w = 0.0;
    var peak_flux_down = 0.0;
    var peak_flare_env = 0.0;
    var peak_flux_flare = 0.0;
    var flare_dir_acc = vec2<f32>(0.0);

    for (var i = 0u; i < src_count; i = i + 1u) {
        let p0 = air_rw[1026u + i * 2u];
        let p1 = air_rw[1027u + i * 2u];
        let lip_xz = p0.xy;
        let imp_xz = p0.zw;
        let out_xz = p1.xy;
        let flux_norm = clamp(p1.z / max(max_q, 1.0), 0.15, 1.0);
        let col_r = max(p1.w * 1.15, 2.0);

        let seg_v = imp_xz - lip_xz;
        let t_proj = clamp(dot(cell_xz - lip_xz, seg_v) / max(dot(seg_v, seg_v), 1e-4), 0.0, 1.0);
        let closest_col = lip_xz + seg_v * t_proj;
        let d_col = length(cell_xz - closest_col);
        let w_down = exp(-(d_col * d_col) / (col_r * col_r));
        peak_down_w = max(peak_down_w, w_down);
        peak_flux_down = max(peak_flux_down, flux_norm * w_down);

        let away = cell_xz - imp_xz;
        let r = length(away);
        let away_dir = select(out_xz, away / max(r, 1e-4), r > 0.25);
        let flare_env = smoothstep(0.10, 0.85, r) * exp(-max(r - 2.2, 0.0) / 8.5);
        let w_flare = flare_env * (0.4 + 0.6 * flux_norm);
        flare_dir_acc = flare_dir_acc + away_dir * w_flare;
        peak_flare_env = max(peak_flare_env, flare_env);
        peak_flux_flare = max(peak_flux_flare, flux_norm * flare_env);
    }

    let v_down = -mix(4.6, 6.9, clamp(peak_flux_down, 0.0, 1.0)) * peak_down_w;
    let flare_dir = safe_normalize_2d_air(flare_dir_acc, vec2<f32>(1.0, 0.0));
    let flare_speed = mix(2.75, 4.95, clamp(peak_flux_flare, 0.0, 1.0)) * peak_flare_env;
    let col_mask = clamp(max(peak_down_w, peak_flare_env * 0.85), 0.0, 1.0);
    air_rw[cell_idx] = vec4<f32>(flare_dir.x * flare_speed, v_down, flare_dir.y * flare_speed, col_mask);
}
"#;

/// Standalone Metal-safe WGSL compute shader populating a compact 256-entry SWE spawn candidate
/// table over a `64×16` stratified importance grid (`cs_build_swe_spawn_table`) so dead particles
/// respawn in O(1) without scanning `128` strata per particle.
pub const FLUID_SWE_SPAWN_TABLE_WGSL: &str = r#"
struct SweSplashUniforms {
    dims_flags: vec4<u32>,  // [width, height, swe_enabled, u_along_neg_z]
    origin_size: vec4<f32>, // [origin_x, origin_z, size_x, size_z]
    params: vec4<f32>,      // [top_y_m, slope_threshold, speed_threshold, 0.0]
};

struct FluidParticlesUniforms {
    counts: vec4<u32>,
    sim_params: vec4<f32>,
    wind_curl: vec4<f32>,
    physics_params: vec4<f32>,
    mist_params: vec4<f32>,
    ledge_centers_radius: array<vec4<f32>, 3>,
    ledge_normals_half_w: array<vec4<f32>, 3>,
};

struct SweSpawnCandidate {
    coords_flags: vec4<u32>, // [ix, iy, ic, is_steep_chute]
    grad_slope: vec4<f32>,   // [grad_u, grad_v, slope, jump_mag]
};

struct SweSpawnTableRw {
    steep_count: atomic<u32>,
    rapids_count: atomic<u32>,
    pad0: u32,
    pad1: u32,
    steep: array<SweSpawnCandidate, 256>,
    rapids: array<SweSpawnCandidate, 256>,
};

@group(0) @binding(0) var<uniform> swe_u: SweSplashUniforms;
@group(0) @binding(1) var<storage, read> swe_vel_state: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> swe_ground_cm: array<f32>;
@group(0) @binding(3) var<storage, read_write> swe_spawn_table: SweSpawnTableRw;
@group(0) @binding(4) var<uniform> u: FluidParticlesUniforms;

fn wang_hash_tbl(seed_in: u32) -> u32 {
    var s = (seed_in ^ 61u) ^ (seed_in >> 16u);
    s = s * 9u;
    s = s ^ (s >> 4u);
    s = s * 668265261u;
    s = s ^ (s >> 15u);
    return s;
}

fn swe_cell_idx_tbl(ix: i32, iy: i32, w: u32, h: u32) -> u32 {
    let cx = u32(clamp(ix, 0, i32(w) - 1));
    let cy = u32(clamp(iy, 0, i32(h) - 1));
    let safe_max = max(min(arrayLength(&swe_vel_state), arrayLength(&swe_ground_cm)), 1u) - 1u;
    return min(cy * w + cx, safe_max);
}

@compute @workgroup_size(16, 16, 1)
fn cs_build_swe_spawn_table(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.y * 64u + gid.x;
    if (tid >= 1024u || swe_u.dims_flags.z == 0u || swe_u.dims_flags.x == 0u || swe_u.dims_flags.y == 0u) {
        return;
    }

    let swe_w = max(swe_u.dims_flags.x, 1u);
    let swe_h = max(swe_u.dims_flags.y, 1u);
    let u_along_neg_z = swe_u.dims_flags.w != 0u;
    let size_x = max(swe_u.origin_size.z, 0.01);
    let size_z = max(swe_u.origin_size.w, 0.01);
    let slope_thresh = swe_u.params.y;
    let speed_thresh = swe_u.params.z;
    let chute_slope_min = min(slope_thresh, 0.25);
    let chute_speed_min = min(speed_thresh, 1.8);

    let du_m = select(size_x / f32(swe_w), size_z / f32(swe_w), u_along_neg_z);
    let dv_m = select(size_z / f32(swe_h), size_x / f32(swe_h), u_along_neg_z);
    let inv_2du = 0.01 / max(2.0 * du_m, 1e-4);
    let inv_2dv = 0.01 / max(2.0 * dv_m, 1e-4);

    // Bijective coprime permutation (gcd(397, 1024) == 1) over the 64x16 importance grid
    // ensures spatially uniform coverage even when >256 strata match.
    let stratum = (tid * 397u + u.counts.z * 73u) & 1023u;
    let sx = stratum & 63u;
    let sy = stratum >> 6u;
    let h = wang_hash_tbl(stratum ^ (u.counts.z * 2654435761u + 374761393u));
    let u_r = f32(h & 4095u) * (1.0 / 4096.0);
    let v_r = f32((h >> 12u) & 4095u) * (1.0 / 4096.0);

    let ix = i32(min(u32((f32(sx) + u_r) * (f32(swe_w) * (1.0 / 64.0))), swe_w - 1u));
    let iy = i32(min(u32((f32(sy) + v_r) * (f32(swe_h) * (1.0 / 16.0))), swe_h - 1u));
    let ic = swe_cell_idx_tbl(ix, iy, swe_w, swe_h);
    let st = swe_vel_state[ic];
    if (st.z <= 0.8) {
        return;
    }

    let g_c = swe_ground_cm[ic];
    let il = swe_cell_idx_tbl(ix - 1, iy, swe_w, swe_h);
    let ir = swe_cell_idx_tbl(ix + 1, iy, swe_w, swe_h);
    let it = swe_cell_idx_tbl(ix, iy - 1, swe_w, swe_h);
    let ib = swe_cell_idx_tbl(ix, iy + 1, swe_w, swe_h);
    let hl = swe_vel_state[il].z;
    let hr = swe_vel_state[ir].z;
    let ht = swe_vel_state[it].z;
    let hb = swe_vel_state[ib].z;
    let s_c = st.z - g_c;
    let s_l = select(s_c, hl - swe_ground_cm[il], hl > 0.8);
    let s_r = select(s_c, hr - swe_ground_cm[ir], hr > 0.8);
    let s_t = select(s_c, ht - swe_ground_cm[it], ht > 0.8);
    let s_b = select(s_c, hb - swe_ground_cm[ib], hb > 0.8);
    let grad_u = (s_l - s_r) * inv_2du;
    let grad_v = (s_t - s_b) * inv_2dv;
    let slope = length(vec2<f32>(grad_u, grad_v));
    let jump_mag = length(vec2<f32>((hl - hr) * inv_2du, (ht - hb) * inv_2dv));
    let speed = length(st.xy);

    let is_steep_chute = (slope > chute_slope_min && speed > chute_speed_min) || (slope > slope_thresh);
    let is_hydraulic_jump = (speed > speed_thresh) && (st.w > 0.55) && (jump_mag > 0.18);
    if (is_steep_chute || is_hydraulic_jump) {
        let slot = atomicAdd(&swe_spawn_table.steep_count, 1u);
        if (slot < 256u) {
            swe_spawn_table.steep[slot] = SweSpawnCandidate(
                vec4<u32>(u32(ix), u32(iy), ic, 1u),
                vec4<f32>(grad_u, grad_v, slope, jump_mag),
            );
        }
        return;
    }

    let is_fast_rapids = (speed > speed_thresh)
        || (speed > min(speed_thresh, 2.2) && slope > 0.08 && st.w > 0.22);
    if (is_fast_rapids) {
        let slot = atomicAdd(&swe_spawn_table.rapids_count, 1u);
        if (slot < 256u) {
            swe_spawn_table.rapids[slot] = SweSpawnCandidate(
                vec4<u32>(u32(ix), u32(iy), ic, 0u),
                vec4<f32>(grad_u, grad_v, slope, jump_mag),
            );
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn cs_reset_swe_table() {
    atomicStore(&swe_spawn_table.steep_count, 0u);
    atomicStore(&swe_spawn_table.rapids_count, 0u);
    swe_spawn_table.pad0 = 0u;
    swe_spawn_table.pad1 = 0u;
}
"#;

macro_rules! fluid_particles_core_wgsl {
    () => {
        r#"
struct FluidParticlesUniforms {
    counts: vec4<u32>,         // [particle_count, emitter_count, step_counter, flags]
    sim_params: vec4<f32>,     // [dt, elapsed_time_s, gravity, water_level_y]
    wind_curl: vec4<f32>,      // [wind_x, wind_y, wind_z, curl_frequency]
    physics_params: vec4<f32>, // [curl_amplitude, mist_drag, droplet_drag, water_restitution]
    mist_params: vec4<f32>,    // [impact_radial_expand, mist_growth_rate, mist_updraft, mist_max_radius_m]
    ledge_centers_radius: array<vec4<f32>, 3>, // [cx, cy, cz, radius_m]
    ledge_normals_half_w: array<vec4<f32>, 3>, // [nx, ny, nz, half_width_m]
};

struct FluidParticle {
    pos_age: vec4<f32>,     // xyz = position (m), w = age (s)
    vel_size: vec4<f32>,    // xyz = velocity (m/s), w = size/radius (m)
    color_alpha: vec4<f32>, // rgb = linear color, a = alpha
    kind_seed: vec4<u32>,   // [kind, emitter_index, rng_seed, flags_and_life_ms]
};

struct FluidEmitter {
    origin_radius: vec4<f32>,
    dir_speed: vec4<f32>,
    extent_spread: vec4<f32>,
    size_life_bias: vec4<f32>,
    flags: vec4<u32>, // [emitter_kind, primary_kind, secondary_kind, enabled]
};

struct FluidIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct SweSplashUniforms {
    dims_flags: vec4<u32>,  // [width, height, swe_enabled, u_along_neg_z]
    origin_size: vec4<f32>, // [origin_x, origin_z, size_x, size_z]
    params: vec4<f32>,      // [top_y_m, slope_threshold, speed_threshold, 0.0]
};

struct SweSpawnCandidate {
    coords_flags: vec4<u32>, // [ix, iy, ic, is_steep_chute]
    grad_slope: vec4<f32>,   // [grad_u, grad_v, slope, jump_mag]
};

struct SweSpawnTable {
    steep_count: u32,
    rapids_count: u32,
    pad0: u32,
    pad1: u32,
    steep: array<SweSpawnCandidate, 256>,
    rapids: array<SweSpawnCandidate, 256>,
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

struct LipAirUniforms {
    dims: vec4<u32>,     // [lip_enabled, max_lip_count, air_grid_dim, prefer_lip_pct]
    params: vec4<f32>,   // [weber_crit, air_flare_height_m, rt_pulse_strength, air_drag_coupling]
    reserved: vec4<f32>,
};

struct AirFieldUniforms {
    bounds: vec4<f32>,
    air_info: vec4<f32>,
    cells: array<vec4<f32>, 1024>,
};

@group(0) @binding(0) var<uniform> u: FluidParticlesUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> emitters: array<FluidEmitter>;
@group(0) @binding(3) var<storage, read_write> indirect: FluidIndirectArgs;
@group(0) @binding(4) var<storage, read_write> alive_indices: array<u32>;
@group(1) @binding(0) var<uniform> swe_u: SweSplashUniforms;
@group(1) @binding(1) var<storage, read> swe_vel_state: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> swe_ground_cm: array<f32>;
@group(1) @binding(3) var<storage, read> swe_spawn_table: SweSpawnTable;
@group(2) @binding(0) var<uniform> lip_air_u: LipAirUniforms;
@group(2) @binding(1) var<storage, read> lip_segments: array<GpuLipSegment>;
@group(2) @binding(2) var<storage, read> lip_count_buf: array<u32>;
@group(2) @binding(3) var<storage, read> air_u: AirFieldUniforms;

const KIND_MIST: u32 = 0u;
const KIND_PLUNGE_SPRAY: u32 = 1u;
const KIND_SURF_FOAM: u32 = 2u;
const KIND_WADE_SPLASH: u32 = 3u;
const KIND_WATERFALL_STREAM: u32 = 4u;
const KIND_CREST_SPRAY: u32 = 5u;

const EMIT_WATERFALL_CREST: u32 = 0u;
const EMIT_LEDGE_IMPACT: u32 = 1u;
const EMIT_PLUNGE_BOIL: u32 = 2u;
const EMIT_SURF_ROLLER: u32 = 3u;
const EMIT_WADE_SPLASH: u32 = 4u;
const EMIT_FLOOD_RAPIDS: u32 = 5u;
const EMIT_WATERFALL_SHEET_STREAM: u32 = 6u;

const FLAG_IMPACTED_WATER: u32 = 65536u;   // 1 << 16
const FLAG_ALIVE: u32 = 131072u;           // 1 << 17
const FLAG_IMPACTED_LEDGE: u32 = 262144u;  // 1 << 18
const FLAG_WEBER_BROKEN: u32 = 524288u;    // 1 << 19
const FLAG_SHALLOW_BORE: u32 = 1048576u;   // 1 << 20
const AERATION_SHIFT: u32 = 24u;
const AERATION_KEEP_MASK: u32 = 16777215u; // 0x00FFFFFF
const LIFE_MS_MASK: u32 = 65535u;          // 0xFFFF
const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;

fn wang_hash(seed_in: u32) -> u32 {
    var x = seed_in * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rand01(seed: u32) -> f32 {
    return f32(seed & 16777215u) / 16777216.0;
}

fn mist_alpha_curve(age_norm: f32) -> f32 {
    let fade_in = smoothstep(0.0, 0.16, age_norm);
    let mid_dip = mix(1.0, 0.95, smoothstep(0.16, 0.50, age_norm));
    let fade_out = 1.0 - smoothstep(0.50, 1.0, age_norm);
    return fade_in * mid_dip * fade_out;
}

fn safe_normalize_wgsl(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-8) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

// Two-octave pure-ALU divergence-free 3D curl noise: div(curl(Psi)) == 0 identically.
fn curl_noise_octave(pos: vec3<f32>, freq: f32, t: f32) -> vec3<f32> {
    let qx = pos.x * freq + 0.37 * t;
    let qy = pos.y * freq - 0.29 * t;
    let qz = pos.z * freq + 0.43 * t;

    let sx = sin(qx);
    let cx = cos(qx);
    let sy = sin(qy);
    let cy = cos(qy);
    let sz = sin(qz);
    let cz = cos(qz);

    let s_xy = sin(1.7 * qx - 0.8 * qy);
    let s_yz = sin(1.7 * qy - 0.8 * qz);
    let s_zx = sin(1.7 * qz - 0.8 * qx);

    let d_psi_z_dy = -sx * sy + 0.40 * s_xy;
    let d_psi_y_dz = cz * cx - 0.85 * s_zx;

    let d_psi_x_dz = -sy * sz + 0.40 * s_yz;
    let d_psi_z_dx = cx * cy - 0.85 * s_xy;

    let d_psi_y_dx = -sz * sx + 0.40 * s_zx;
    let d_psi_x_dy = cy * cz - 0.85 * s_yz;

    return vec3<f32>(
        d_psi_z_dy - d_psi_y_dz,
        d_psi_x_dz - d_psi_z_dx,
        d_psi_y_dx - d_psi_x_dy
    );
}

fn curl_noise_3d(pos: vec3<f32>, freq: f32, t: f32) -> vec3<f32> {
    let macro_curl = curl_noise_octave(pos, freq, t);
    let micro_curl = curl_noise_octave(pos + vec3<f32>(11.3, 5.7, 19.1), freq * 2.35, t * 1.45);
    return macro_curl + micro_curl * 0.42;
}

fn emitter_weight(emitter_kind: u32) -> u32 {
    if (emitter_kind == EMIT_WATERFALL_CREST || emitter_kind == EMIT_WATERFALL_SHEET_STREAM) {
        return 5u;
    }
    if (emitter_kind == EMIT_PLUNGE_BOIL || emitter_kind == EMIT_FLOOD_RAPIDS) {
        return 3u;
    }
    if (emitter_kind == EMIT_LEDGE_IMPACT || emitter_kind == EMIT_SURF_ROLLER) {
        return 2u;
    }
    return 1u;
}

fn select_enabled_emitter(start_hint: u32, e_count: u32) -> u32 {
    if (e_count == 0u) {
        return 0u;
    }
    var total_w = 0u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        if (i >= e_count) {
            break;
        }
        if (emitters[i].flags.w != 0u) {
            total_w = total_w + emitter_weight(emitters[i].flags.x);
        }
    }
    if (total_w == 0u) {
        return 0u;
    }
    let pick = start_hint % total_w;
    var accum = 0u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        if (i >= e_count) {
            break;
        }
        if (emitters[i].flags.w != 0u) {
            accum = accum + emitter_weight(emitters[i].flags.x);
            if (pick < accum) {
                return i;
            }
        }
    }
    return 0u;
}

fn respawn_particle(idx: u32, old_seed: u32) -> FluidParticle {
    let e_count = u.counts.y;
    let water_y = u.sim_params.w;

    let s0 = wang_hash(old_seed ^ (idx * 747796405u + u.counts.z * 1013904223u + 2891336453u));
    let s_emit = wang_hash(s0 ^ 1357913579u);
    let s1 = wang_hash(s0 ^ 2654435761u);
    let s2 = wang_hash(s1 ^ 2246822519u);
    let s3 = wang_hash(s2 ^ 3266489917u);
    let s4 = wang_hash(s3 ^ 668265263u);

    let e_idx = select_enabled_emitter(s_emit, e_count);
    let em = emitters[e_idx];

    let u0 = rand01(s0);
    let u1 = rand01(s1);
    let u2 = rand01(s2);
    let u3 = rand01(s3);
    let u4 = rand01(s4);
    let u_tier = rand01(wang_hash(s4 ^ 2769398195u));
    let u_rad = rand01(wang_hash(s4 ^ 1675113877u));

    let u_split = rand01(wang_hash(s0 ^ 2654435761u));
    let is_surf_roller = em.flags.x == EMIT_SURF_ROLLER;
    let use_primary = u0 <= clamp(em.size_life_bias.w, 0.0, 1.0);
    var kind = select(em.flags.z, em.flags.y, use_primary);
    if (is_surf_roller) {
        if (u_split < 0.30) {
            kind = KIND_SURF_FOAM;
        } else if (u_split < 0.45) {
            kind = KIND_MIST;
        } else if (u_split < 0.70) {
            kind = KIND_CREST_SPRAY;
        } else if (u_split < 0.85) {
            kind = KIND_PLUNGE_SPRAY;
        } else if (u_split < 0.94) {
            kind = KIND_SURF_FOAM;
        } else {
            kind = KIND_MIST;
        }
    }

    let angle = u1 * TAU;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let is_plunge_boil = em.flags.x == EMIT_PLUNGE_BOIL;
    let rad = select(
        em.origin_radius.w * sqrt(u2),
        em.origin_radius.w * pow(max(u_rad, 1e-4), 0.45) * (0.45 + 0.95 * u2),
        is_plunge_boil
    );
    let raw_line = u3 * 2.0 - 1.0;
    let is_waterfall_lip = em.flags.x == EMIT_WATERFALL_CREST
        || em.flags.x == EMIT_WATERFALL_SHEET_STREAM;
    let line_t = select(
        raw_line,
        clamp(raw_line + 0.12 * sin(raw_line * 5.0 * PI), -1.0, 1.0),
        is_waterfall_lip
    );
    let chute_factor = 0.5 + 0.5 * cos(line_t * 5.0 * PI);
    let along_offset = select(0.0, u4 * 0.65, is_waterfall_lip);
    let y_jitter = select(
        select((u4 - 0.5) * 0.25, 0.05 + 0.45 * u4, is_plunge_boil),
        0.18 + 2.2 * u_tier * u_tier,
        is_plunge_boil && kind == KIND_MIST
    );

    var spawn_pos = vec3<f32>(
        em.origin_radius.x + em.extent_spread.x * line_t + cos_a * rad + em.dir_speed.x * along_offset,
        max(
            em.origin_radius.y + em.extent_spread.y * line_t + y_jitter + em.dir_speed.y * along_offset,
            water_y + 0.02
        ),
        em.origin_radius.z + em.extent_spread.z * line_t + sin_a * rad + em.dir_speed.z * along_offset
    );
    if (is_surf_roller && u_split >= 0.85) {
        spawn_pos.y = water_y + 0.04 + 0.42 * u4;
    }

    var base_speed = em.dir_speed.w + (u4 - 0.5) * 2.0 * em.extent_spread.w;
    if (em.flags.x == EMIT_WATERFALL_SHEET_STREAM) {
        let min_s = max(em.dir_speed.w - em.extent_spread.w, 0.5);
        let max_s = max(em.dir_speed.w + em.extent_spread.w, min_s + 0.5);
        let t_spd = clamp(0.28 * u4 + 0.44 * chute_factor + 0.28 * u2, 0.0, 1.0);
        base_speed = mix(min_s, max_s, t_spd);
    } else if (em.flags.x == EMIT_WATERFALL_CREST) {
        let t_crest = clamp(0.45 + 0.85 * u4 + 0.25 * chute_factor, 0.35, 1.65);
        base_speed = em.dir_speed.w * t_crest;
    }

    var spawn_vel = vec3<f32>(0.0);
    if (is_plunge_boil) {
        if (kind == KIND_MIST) {
            let radial_mult = 0.55 + 1.15 * u_rad;
            let up_vel = abs(base_speed) * (0.38 + 1.15 * u_tier) + 0.95 * u_tier;
            spawn_vel = vec3<f32>(
                cos_a * base_speed * radial_mult,
                up_vel,
                sin_a * base_speed * radial_mult
            );
        } else {
            let radial_mult = 0.52 + 0.65 * u_rad;
            spawn_vel = vec3<f32>(
                cos_a * base_speed * radial_mult,
                abs(base_speed) * (0.65 + 0.78 * u2),
                sin_a * base_speed * radial_mult
            );
        }
    } else if (is_surf_roller) {
        let shore_xz = safe_normalize_2d(em.dir_speed.xz, vec2<f32>(-1.0, 0.0));
        let seaward_xz = -shore_xz;
        let surf_tan = vec2<f32>(-shore_xz.y, shore_xz.x);
        let wind = u.wind_curl.xyz;
        if (u_split < 0.45) {
            // 1. Offshore-wind sheared crest spindrift blown seaward along -lip_normal + wind
            let sea_spd = 1.35 + 2.15 * u4;
            let tan_spd = (u2 - 0.5) * 1.15;
            spawn_vel = vec3<f32>(
                seaward_xz.x * sea_spd + wind.x * 0.85 + surf_tan.x * tan_spd,
                0.85 + 1.55 * u2 + max(wind.y, 0.0) * 0.40,
                seaward_xz.y * sea_spd + wind.z * 0.85 + surf_tan.y * tan_spd,
            );
        } else if (u_split < 0.85) {
            // 2. Crisp ballistic droplet arcs ahead of pitching lip
            let arc_spd = max(base_speed, 3.4) * (1.10 + 0.55 * u4);
            spawn_vel = vec3<f32>(
                shore_xz.x * arc_spd + cos_a * 0.95,
                max(em.dir_speed.y * arc_spd, 1.8) + 1.8 * u2,
                shore_xz.y * arc_spd + sin_a * 0.95,
            );
        } else {
            // 3. Shallow sand-churned bore plumes
            spawn_vel = vec3<f32>(
                shore_xz.x * (base_speed * 0.65) + cos_a * 0.90,
                0.45 + 1.15 * u2,
                shore_xz.y * (base_speed * 0.65) + sin_a * 0.90,
            );
        }
    } else if (em.flags.x == EMIT_WADE_SPLASH) {
        spawn_vel = vec3<f32>(
            cos_a * base_speed * 0.52 + em.dir_speed.x * 0.4,
            abs(base_speed) * (0.68 + 0.38 * u3),
            sin_a * base_speed * 0.52 + em.dir_speed.z * 0.4
        );
    } else if (em.flags.x == EMIT_FLOOD_RAPIDS) {
        spawn_vel = vec3<f32>(
            em.dir_speed.x * base_speed + cos_a * em.extent_spread.w * 0.45,
            max(em.dir_speed.y * base_speed, 0.35) + u2 * em.extent_spread.w * 0.55,
            em.dir_speed.z * base_speed + sin_a * em.extent_spread.w * 0.45
        );
    } else if (is_waterfall_lip) {
        let jitter = em.extent_spread.w * 0.24;
        spawn_vel = vec3<f32>(
            em.dir_speed.x * base_speed + cos_a * jitter,
            em.dir_speed.y * base_speed + (u2 - 0.35) * jitter * 0.65,
            em.dir_speed.z * base_speed + sin_a * jitter
        );
    } else {
        spawn_vel = vec3<f32>(
            em.dir_speed.x * base_speed + cos_a * em.extent_spread.w * 0.38,
            em.dir_speed.y * base_speed + (u2 - 0.3) * em.extent_spread.w * 0.35,
            em.dir_speed.z * base_speed + sin_a * em.extent_spread.w * 0.38
        );
    }

    let min_life = max(em.size_life_bias.y, 0.1);
    let max_life = max(em.size_life_bias.z, min_life + 0.05);
    var life_s = min_life + (max_life - min_life) * u3;
    if (is_plunge_boil && kind == KIND_MIST) {
        let low_l = min_life * 0.72;
        let high_l = max_life * 2.15;
        life_s = clamp(low_l + (high_l - low_l) * (0.35 * u3 + 0.65 * u_tier), 0.15, 65.0);
    }
    let life_ms = clamp(u32(round(life_s * 1000.0)), 50u, 65000u);

    var size_m = max(em.size_life_bias.x, 0.02);
    var col = vec4<f32>(0.95, 0.98, 1.0, 0.36);
    if (kind == KIND_MIST) {
        size_m = clamp(em.size_life_bias.x * (1.15 + 1.15 * u2), 0.42, 1.25);
        col = vec4<f32>(0.91, 0.94, 0.98, 0.25);
    } else if (kind == KIND_PLUNGE_SPRAY) {
        size_m = max(em.size_life_bias.x * 0.68 * (0.75 + 0.65 * u2), 0.08);
        col = vec4<f32>(0.95, 0.98, 1.0, 0.36);
    } else if (kind == KIND_SURF_FOAM) {
        size_m = em.size_life_bias.x * (0.85 + 0.65 * u2);
        col = vec4<f32>(0.95, 0.98, 1.0, 0.40);
    } else if (kind == KIND_CREST_SPRAY) {
        size_m = max(em.size_life_bias.x * 0.68 * (0.65 + 0.55 * u2), 0.045);
        col = vec4<f32>(0.92, 0.96, 1.0, 0.28);
    } else if (kind == KIND_WATERFALL_STREAM) {
        size_m = max(em.size_life_bias.x * (0.85 + 0.65 * u2), 0.16);
        col = vec4<f32>(0.95, 0.98, 1.0, 0.36);
    } else {
        size_m = max(em.size_life_bias.x * (0.85 + 0.55 * u2), 0.035);
        col = vec4<f32>(0.93, 0.97, 1.0, 0.42);
    }

    var flags_word = life_ms | FLAG_ALIVE;
    if (is_surf_roller) {
        let h_surf = max(spawn_pos.y - water_y, 0.0);
        let low_t = 1.0 - smoothstep(0.35, 1.25, h_surf);
        let shallow_t = select(low_t, max(0.82, low_t), u_split >= 0.85);
        col = vec4<f32>(
            mix(vec3<f32>(0.92, 0.98, 1.0), vec3<f32>(0.95, 0.90, 0.80), shallow_t),
            col.w,
        );
        if (shallow_t > 0.35) {
            flags_word = flags_word | FLAG_SHALLOW_BORE;
        }
    }

    return FluidParticle(
        vec4<f32>(spawn_pos, 0.0),
        vec4<f32>(spawn_vel, size_m),
        col,
        vec4<u32>(kind, e_idx, s4, flags_word)
    );
}

struct SweRespawnResult {
    particle: FluidParticle,
    spawned: u32,
    next_seed: u32,
};

fn swe_cell_idx(ix: i32, iy: i32, w: u32, h: u32) -> u32 {
    let cx = u32(clamp(ix, 0, i32(w) - 1));
    let cy = u32(clamp(iy, 0, i32(h) - 1));
    let safe_max = max(min(arrayLength(&swe_vel_state), arrayLength(&swe_ground_cm)), 1u) - 1u;
    return min(cy * w + cx, safe_max);
}

fn spawn_swe_cell_particle(
    ix: i32,
    iy: i32,
    ic: u32,
    seed_in: u32,
    grad_u: f32,
    grad_v: f32,
    slope: f32,
    is_steep_chute: bool,
) -> SweRespawnResult {
    let swe_w = max(swe_u.dims_flags.x, 1u);
    let swe_h = max(swe_u.dims_flags.y, 1u);
    let u_along_neg_z = swe_u.dims_flags.w != 0u;
    let origin_x = swe_u.origin_size.x;
    let origin_z = swe_u.origin_size.y;
    let size_x = max(swe_u.origin_size.z, 0.01);
    let size_z = max(swe_u.origin_size.w, 0.01);
    let top_y_m = swe_u.params.x;

    let st = swe_vel_state[ic];
    let h_cm = st.z;
    let g_c = swe_ground_cm[ic];

    let s1 = wang_hash(seed_in ^ 2654435761u);
    let s2 = wang_hash(s1 ^ 2246822519u);
    let s3 = wang_hash(s2 ^ 3266489917u);
    let s4 = wang_hash(s3 ^ 668265263u);
    let s5 = wang_hash(s4 ^ 2769398195u);

    let u1 = rand01(s1);
    let u2 = rand01(s2);
    let u3 = rand01(s3);
    let u4 = rand01(s4);
    let u5 = rand01(s5);

    let u_coord = (f32(ix) + u1) / f32(swe_w);
    let v_coord = (f32(iy) + u2) / f32(swe_h);
    let fp_x = select(
        origin_x + (u_coord - 0.5) * size_x,
        origin_x + (v_coord - 0.5) * size_x,
        u_along_neg_z,
    );
    let fp_z = select(
        origin_z + (v_coord - 0.5) * size_z,
        origin_z + (0.5 - u_coord) * size_z,
        u_along_neg_z,
    );
    let world_y = top_y_m - g_c * 0.01 + max(h_cm, 0.0) * 0.01;
    let spawn_pos = vec3<f32>(fp_x, world_y + 0.04 + 0.14 * u3, fp_z);

    let raw_flow_xz = select(vec2<f32>(st.x, st.y), vec2<f32>(st.y, -st.x), u_along_neg_z);
    let raw_down_xz = select(vec2<f32>(grad_u, grad_v), vec2<f32>(grad_v, -grad_u), u_along_neg_z);
    let flow_len = length(raw_flow_xz);
    let flow_xz = select(
        vec2<f32>(0.0),
        raw_flow_xz * (min(flow_len, 16.0) / max(flow_len, 1e-4)),
        flow_len > 1e-4,
    );
    let down_len = length(raw_down_xz);
    let down_dir = select(
        vec2<f32>(0.0),
        raw_down_xz / max(down_len, 1e-4),
        down_len > 1e-4,
    );

    let s_kind = wang_hash(s5 ^ 3735928559u);
    let u_kind = rand01(s_kind);
    let angle = u4 * TAU;
    let curl_kick = curl_noise_octave(spawn_pos, u.wind_curl.w, u.sim_params.y) * 0.45;

    var kind = KIND_PLUNGE_SPRAY;
    var size_m = 0.14 + 0.18 * u4;
    var col = vec4<f32>(0.95, 0.98, 1.0, 0.40);
    var life_s = 0.55 + 0.60 * u5;
    var spawn_vel = vec3<f32>(0.0);

    if (is_steep_chute) {
        // Steep waterfall chute: 70% high-speed falling PlungeSpray threads (M_SplashDrop,
        // 8..18 m/s downward + 1.5..3.2 m/s outward kick, radius 0.14..0.32 m, life 0.55..1.15 s)
        // and 30% airy backlit WaterfallMist plumes (M_WaterSplash, radius 0.45..1.10 m,
        // life 1.0..1.8 s).
        let out_kick = 1.5 + 1.7 * u4;
        if (u_kind < 0.70) {
            kind = KIND_PLUNGE_SPRAY;
            let down_spd = 8.0 + 10.0 * u3;
            spawn_vel = vec3<f32>(
                flow_xz.x * 0.35 + down_dir.x * out_kick + cos(angle) * 0.65,
                -down_spd,
                flow_xz.y * 0.35 + down_dir.y * out_kick + sin(angle) * 0.65,
            ) + curl_kick;
            size_m = 0.14 + 0.18 * u4;
            col = vec4<f32>(0.95, 0.98, 1.0, 0.40);
            life_s = 0.55 + 0.60 * u5;
        } else {
            kind = KIND_MIST;
            spawn_vel = vec3<f32>(
                flow_xz.x * 0.35 + down_dir.x * out_kick + cos(angle) * 0.85,
                -1.35 + 2.25 * u3,
                flow_xz.y * 0.35 + down_dir.y * out_kick + sin(angle) * 0.85,
            ) + curl_kick * 1.3;
            size_m = 0.45 + 0.65 * u4;
            col = vec4<f32>(0.91, 0.94, 0.98, 0.24);
            life_s = 1.0 + 0.8 * u5;
        }
    } else {
        // Fast river drops & rapids: frothy aerated SurfFoam spray wisps + directional PlungeSpray streaks.
        let spread_r = 0.55 + 1.10 * u5;
        let up_vel = 0.55 + 1.65 * u3 + 0.20 * min(flow_len, 10.0);
        spawn_vel = vec3<f32>(
            flow_xz.x * 0.75 + cos(angle) * spread_r,
            up_vel,
            flow_xz.y * 0.75 + sin(angle) * spread_r,
        ) + curl_kick;
        if (u_kind < 0.74) {
            let use_surf = (st.w > 0.22) || (slope > 0.14) || (u_kind >= 0.34);
            kind = select(KIND_PLUNGE_SPRAY, KIND_SURF_FOAM, use_surf);
            size_m = select(0.14 + 0.14 * u4, 0.16 + 0.16 * u4, kind == KIND_SURF_FOAM);
            col = vec4<f32>(0.95, 0.98, 1.0, select(0.38, 0.42, kind == KIND_SURF_FOAM));
            life_s = 0.50 + 0.55 * u5;
        } else {
            kind = KIND_MIST;
            size_m = 0.40 + 0.48 * u4;
            col = vec4<f32>(0.91, 0.94, 0.98, 0.22);
            life_s = 0.95 + 0.75 * u5;
        }
    }
    let sv_len = length(spawn_vel);
    if (sv_len > 30.0) {
        spawn_vel = spawn_vel * (30.0 / sv_len);
    }
    let life_ms = clamp(u32(round(life_s * 1000.0)), 100u, 65000u);

    return SweRespawnResult(
        FluidParticle(
            vec4<f32>(spawn_pos, 0.0),
            vec4<f32>(spawn_vel, size_m),
            col,
            vec4<u32>(kind, 0u, s5, life_ms | FLAG_ALIVE),
        ),
        1u,
        s5,
    );
}

fn try_respawn_from_swe(idx: u32, old_seed: u32) -> SweRespawnResult {
    var s = wang_hash(old_seed ^ (idx * 747796405u + u.counts.z * 1013904223u + 2891336453u));
    let n_steep = min(swe_spawn_table.steep_count, 256u);
    if (n_steep > 0u) {
        let slot = s % n_steep;
        let cand = swe_spawn_table.steep[slot];
        let ic = cand.coords_flags.z;
        return spawn_swe_cell_particle(
            i32(cand.coords_flags.x),
            i32(cand.coords_flags.y),
            ic,
            wang_hash(s ^ (ic + slot * 2654435761u)),
            cand.grad_slope.x,
            cand.grad_slope.y,
            cand.grad_slope.z,
            true,
        );
    }

    let n_rapids = min(swe_spawn_table.rapids_count, 256u);
    if (n_rapids > 0u) {
        let slot = s % n_rapids;
        let cand = swe_spawn_table.rapids[slot];
        let ic = cand.coords_flags.z;
        return spawn_swe_cell_particle(
            i32(cand.coords_flags.x),
            i32(cand.coords_flags.y),
            ic,
            wang_hash(s ^ (ic + slot * 2654435761u)),
            cand.grad_slope.x,
            cand.grad_slope.y,
            cand.grad_slope.z,
            false,
        );
    }

    return SweRespawnResult(
        FluidParticle(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u, 0u, s, 0u)),
        0u,
        s,
    );
}

fn safe_normalize_2d(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn active_lip_count() -> u32 {
    if (lip_air_u.dims.x == 0u) {
        return 0u;
    }
    let buf_cap = arrayLength(&lip_segments);
    let gpu_cnt = select(0u, lip_count_buf[0], arrayLength(&lip_count_buf) > 0u);
    return min(gpu_cnt, min(lip_air_u.dims.y, buf_cap));
}

fn lip_rayleigh_taylor_pulse(seg_idx: u32, pos_xz: vec2<f32>, q_flux: f32, elapsed_t: f32) -> f32 {
    // 0.8 - 2.5 Hz Rayleigh-Taylor lip instability pulsing proportional to q_flux.
    let q_t = clamp(q_flux / 1.5, 0.0, 1.0);
    let freq_hz = mix(0.8, 2.5, q_t);
    let phase = f32(seg_idx) * 0.618034 * TAU + pos_xz.x * 0.37 + pos_xz.y * 0.53;
    let w1 = 0.5 + 0.5 * sin(TAU * freq_hz * elapsed_t + phase);
    let w2 = 0.5 + 0.5 * sin(TAU * (freq_hz * 1.4142) * elapsed_t + phase * 1.73);
    let env = pow(0.66 * w1 + 0.34 * w2, 1.55);
    return mix(1.0, 0.22 + 0.78 * env, clamp(lip_air_u.params.z, 0.0, 1.0));
}

fn respawn_from_lip_segments(idx: u32, old_seed: u32, n_lips: u32) -> FluidParticle {
    let elapsed_t = u.sim_params.y;
    let water_y = u.sim_params.w;

    var s = wang_hash(old_seed ^ (idx * 747796405u + u.counts.z * 1013904223u + 2891336453u));
    var best_idx = 0u;
    var best_pulse = 1.0;
    var w_sum = 0.0;

    let probes = min(16u, n_lips);
    for (var k = 0u; k < probes; k = k + 1u) {
        s = wang_hash(s ^ (k * 2654435761u + 374761393u));
        let cand_idx = s % n_lips;
        let cand = lip_segments[cand_idx];
        let q = max(cand.pos_q.w, 0.002);
        let pulse = lip_rayleigh_taylor_pulse(cand_idx, cand.pos_q.xz, q, elapsed_t);
        let cand_w = q * pulse;
        w_sum = w_sum + cand_w;
        s = wang_hash(s ^ 2246822519u);
        if (k == 0u || rand01(s) * w_sum < cand_w) {
            best_idx = cand_idx;
            best_pulse = pulse;
        }
    }

    let seg = lip_segments[best_idx];
    let s1 = wang_hash(s ^ 2654435761u);
    let s2 = wang_hash(s1 ^ 2246822519u);
    let s3 = wang_hash(s2 ^ 3266489917u);
    let s4 = wang_hash(s3 ^ 668265263u);
    let s5 = wang_hash(s4 ^ 2769398195u);

    let u1 = rand01(s1);
    let u2 = rand01(s2);
    let u3 = rand01(s3);
    let u4 = rand01(s4);
    let u5 = rand01(s5);

    let out_xz = safe_normalize_2d(seg.outward_meta.xy, vec2<f32>(1.0, 0.0));
    let tan_xz = vec2<f32>(-out_xz.y, out_xz.x);
    let seg_w = max(seg.outward_meta.z, 0.15);
    let crest_h = max(seg.outward_meta.w, 0.02);

    let lat_off = (u1 - 0.5) * seg_w;
    let v0 = seg.vel_tau.xyz;
    let v0_dir = safe_normalize_wgsl(v0, vec3<f32>(out_xz.x, -0.2, out_xz.y));
    let burst_along = (u2 * 0.45 + 0.15 * best_pulse) * max(crest_h, 0.25);

    let spawn_pos_base = vec3<f32>(
        seg.pos_q.x + tan_xz.x * lat_off + v0_dir.x * burst_along,
        max(seg.pos_q.y + (u3 - 0.5) * crest_h * 0.55 + v0_dir.y * burst_along, water_y + 0.03),
        seg.pos_q.z + tan_xz.y * lat_off + v0_dir.z * burst_along,
    );
    let h_above_water = seg.pos_q.y - water_y;
    let is_wave_lip = (seg.vel_tau.y > 0.02 && h_above_water < 8.0)
        || (h_above_water < 4.2 && seg.vel_tau.y >= -0.005 && crest_h < 0.85);

    if (is_wave_lip) {
        let wind = u.wind_curl.xyz;
        let seaward_xz = -out_xz;
        let u_split = rand01(wang_hash(s5 ^ 2654435761u));
        let lat_vel = (u5 - 0.5) * (0.65 + 0.85 * best_pulse);

        var spawn_pos = spawn_pos_base;
        var spawn_vel = v0;
        var kind = KIND_SURF_FOAM;
        var size_m = 0.18;
        var alpha_v = 0.40;
        var life_s = clamp(1.1 + 1.2 * u3, 0.75, 3.2);

        if (u_split < 0.45) {
            // 1. Offshore-wind sheared crest spindrift blown seaward along -lip_normal + wind
            let shear_spd = 1.45 + 2.25 * u4 + 0.35 * length(v0.xz);
            spawn_vel = vec3<f32>(
                seaward_xz.x * shear_spd + wind.x * 0.90 + tan_xz.x * lat_vel,
                0.75 + 1.55 * u3 + max(wind.y, 0.0) * 0.40,
                seaward_xz.y * shear_spd + wind.z * 0.90 + tan_xz.y * lat_vel,
            );
            if (u_split < 0.30) {
                kind = KIND_SURF_FOAM;
                size_m = clamp(0.14 + 0.16 * u4, 0.12, 0.34);
                alpha_v = 0.42;
                life_s = clamp(1.1 + 1.2 * u3, 0.75, 3.0);
            } else {
                kind = KIND_MIST;
                size_m = clamp(0.38 + 0.48 * u4, 0.34, 0.95);
                alpha_v = 0.24;
                life_s = clamp(1.4 + 1.5 * u3, 1.0, 4.2);
            }
        } else if (u_split < 0.85) {
            // 2. Crisp ballistic droplet arcs undergoing Weber breakup
            let out_spd = max(length(v0.xz), 3.6) * (1.20 + 0.65 * u4 + 0.25 * best_pulse);
            let up_spd = max(v0.y, 1.4) + 1.85 * u3 + 0.65 * best_pulse;
            spawn_vel = vec3<f32>(
                out_xz.x * out_spd + tan_xz.x * lat_vel * 1.3,
                up_spd,
                out_xz.y * out_spd + tan_xz.y * lat_vel * 1.3,
            );
            if (u_split < 0.70) {
                kind = KIND_CREST_SPRAY;
                size_m = clamp(0.085 + 0.11 * u4, 0.075, 0.21);
                alpha_v = 0.32;
            } else {
                kind = KIND_PLUNGE_SPRAY;
                size_m = clamp(0.095 + 0.12 * u4, 0.085, 0.23);
                alpha_v = 0.36;
            }
            life_s = clamp(max(seg.vel_tau.w, 0.45) * (1.10 + 0.45 * u3), 0.55, 2.8);
        } else {
            // 3. Shallow sand-churned bore plumes
            spawn_pos.y = water_y + 0.05 + 0.38 * u3;
            let bore_spd = max(length(v0.xz), 2.2) * (0.55 + 0.45 * u4);
            spawn_vel = vec3<f32>(
                out_xz.x * bore_spd + tan_xz.x * lat_vel,
                0.42 + 1.10 * u3,
                out_xz.y * bore_spd + tan_xz.y * lat_vel,
            );
            if (u_split < 0.94) {
                kind = KIND_SURF_FOAM;
                size_m = clamp(0.16 + 0.18 * u4, 0.14, 0.38);
                alpha_v = 0.44;
                life_s = clamp(1.0 + 1.1 * u3, 0.7, 2.8);
            } else {
                kind = KIND_MIST;
                size_m = clamp(0.36 + 0.45 * u4, 0.32, 0.92);
                alpha_v = 0.23;
                life_s = clamp(1.3 + 1.4 * u3, 0.9, 3.8);
            }
        }

        let thin_t = 1.0 - smoothstep(0.14, 0.36, crest_h);
        let low_t = 1.0 - smoothstep(0.55, 1.65, h_above_water);
        var shallow_sand_t = clamp(max(thin_t * 0.85, low_t), 0.0, 1.0);
        if (u_split >= 0.85) {
            shallow_sand_t = max(shallow_sand_t, 0.82);
        }
        let wave_rgb = mix(vec3<f32>(0.92, 0.98, 1.0), vec3<f32>(0.95, 0.90, 0.80), shallow_sand_t);
        var wave_flags = clamp(u32(round(life_s * 1000.0)), 100u, 65000u) | FLAG_ALIVE;
        if (shallow_sand_t > 0.35) {
            wave_flags = wave_flags | FLAG_SHALLOW_BORE;
        }
        return FluidParticle(
            vec4<f32>(spawn_pos, 0.0),
            vec4<f32>(spawn_vel, size_m),
            vec4<f32>(wave_rgb, alpha_v),
            vec4<u32>(kind, 0u, s5, wave_flags),
        );
    }

    let spawn_pos = spawn_pos_base;

    let speed_mod = 0.85 + 0.36 * best_pulse + (u4 - 0.5) * 0.26;
    let lat_vel = (u5 - 0.5) * (0.45 + 0.70 * best_pulse);
    let spawn_vel = v0 * speed_mod + vec3<f32>(tan_xz.x * lat_vel, (u3 - 0.4) * 0.45, tan_xz.y * lat_vel);

    let tau = clamp(seg.vel_tau.w, 0.25, 4.5);
    var kind = KIND_WATERFALL_STREAM;
    var size_m = clamp(0.16 + 0.14 * u4 + 0.06 * best_pulse, 0.14, 0.34);
    var col = vec4<f32>(0.95, 0.98, 1.0, 0.36);
    var life_s = clamp(tau * (1.20 + 0.55 * u3), 0.75, 7.5);

    if (u1 >= 0.82) {
        kind = KIND_MIST;
        size_m = clamp(0.45 + 0.55 * u4, 0.42, 1.15);
        col = vec4<f32>(0.91, 0.94, 0.98, 0.24);
        life_s = clamp(1.3 + 1.6 * u3, 0.9, 4.8);
    } else if (u1 >= 0.72) {
        kind = KIND_PLUNGE_SPRAY;
        size_m = clamp(0.10 + 0.14 * u4, 0.08, 0.28);
        col = vec4<f32>(0.94, 0.97, 1.0, 0.35);
    }

    let life_ms = clamp(u32(round(life_s * 1000.0)), 100u, 65000u);
    return FluidParticle(
        vec4<f32>(spawn_pos, 0.0),
        vec4<f32>(spawn_vel, size_m),
        col,
        vec4<u32>(kind, 0u, s5, life_ms | FLAG_ALIVE),
    );
}

fn sample_air_field_bilinear(pos_xz: vec2<f32>) -> vec4<f32> {
    if (air_u.air_info.x < 0.5) {
        return vec4<f32>(0.0);
    }
    let origin = air_u.bounds.xy;
    let size = max(air_u.bounds.zw, vec2<f32>(1.0));
    let u_box = (pos_xz - origin) / size;
    if (u_box.x <= 0.0 || u_box.x >= 1.0 || u_box.y <= 0.0 || u_box.y >= 1.0) {
        return vec4<f32>(0.0);
    }
    let edge_fade = smoothstep(0.0, 0.06, u_box.x)
        * (1.0 - smoothstep(0.94, 1.0, u_box.x))
        * smoothstep(0.0, 0.06, u_box.y)
        * (1.0 - smoothstep(0.94, 1.0, u_box.y));

    let fx = clamp(u_box.x, 0.0, 1.0) * 32.0 - 0.5;
    let fz = clamp(u_box.y, 0.0, 1.0) * 32.0 - 0.5;
    let x0 = i32(floor(fx));
    let z0 = i32(floor(fz));
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let tz = clamp(fz - f32(z0), 0.0, 1.0);

    let cx0 = u32(clamp(x0, 0, 31));
    let cx1 = u32(clamp(x0 + 1, 0, 31));
    let cz0 = u32(clamp(z0, 0, 31));
    let cz1 = u32(clamp(z0 + 1, 0, 31));

    let a00 = air_u.cells[cz0 * 32u + cx0];
    let a10 = air_u.cells[cz0 * 32u + cx1];
    let a01 = air_u.cells[cz1 * 32u + cx0];
    let a11 = air_u.cells[cz1 * 32u + cx1];
    return mix(mix(a00, a10, tx), mix(a01, a11, tx), tz) * edge_fade;
}

fn step_fluid_particle_cell(idx: u32, allow_swe: bool) -> bool {
    var alive_out = false;
    {
        var p = particles[idx];
        let dt = u.sim_params.x;
        let elapsed_t = u.sim_params.y;
        let gravity = u.sim_params.z;
        let water_y = u.sim_params.w;

        let wind = u.wind_curl.xyz;
        let curl_freq = u.wind_curl.w;
        let curl_amp = u.physics_params.x;
        let mist_drag = u.physics_params.y;
        let droplet_drag = u.physics_params.z;
        let restitution = u.physics_params.w;

        let impact_radial_expand = u.mist_params.x;
        let mist_growth_rate = u.mist_params.y;
        let mist_updraft = u.mist_params.z;
        let mist_max_radius = max(u.mist_params.w, 0.5);
        let respawn_enabled = (u.counts.w & 1u) != 0u;
        let swe_enabled = allow_swe && (swe_u.dims_flags.z != 0u && swe_u.dims_flags.x > 0u && swe_u.dims_flags.y > 0u);

        var flags_life = p.kind_seed.w;
        let is_alive = (flags_life & FLAG_ALIVE) != 0u;
        let max_life_s = max(f32(flags_life & LIFE_MS_MASK) * 0.001, 0.05);
        var new_age = p.pos_age.w + dt;

        if (!is_alive || new_age >= max_life_s) {
            let n_lips = active_lip_count();
            let has_lips = n_lips > 0u;
            if (respawn_enabled && (swe_enabled || has_lips || u.counts.y > 0u)) {
                let s_pick = wang_hash(p.kind_seed.z ^ (idx * 747796405u + u.counts.z * 2654435761u));
                let use_lip_roll = (s_pick % 100u) < lip_air_u.dims.w;
                if (has_lips && (!swe_enabled && u.counts.y == 0u || use_lip_roll)) {
                    p = respawn_from_lip_segments(idx, p.kind_seed.z, n_lips);
                    particles[idx] = p;
                    alive_out = true;
                } else if (swe_enabled) {
                    let swe_res = try_respawn_from_swe(idx, p.kind_seed.z);
                    if (swe_res.spawned != 0u) {
                        p = swe_res.particle;
                        particles[idx] = p;
                        alive_out = true;
                    } else if (has_lips) {
                        p = respawn_from_lip_segments(idx, swe_res.next_seed, n_lips);
                        particles[idx] = p;
                        alive_out = true;
                    } else if (u.counts.y > 0u) {
                        p = respawn_particle(idx, swe_res.next_seed);
                        particles[idx] = p;
                        alive_out = true;
                    } else {
                        p.kind_seed.z = swe_res.next_seed;
                        p.kind_seed.w = flags_life & (~FLAG_ALIVE);
                        p.color_alpha.w = 0.0;
                        particles[idx] = p;
                    }
                } else if (u.counts.y > 0u) {
                    p = respawn_particle(idx, p.kind_seed.z);
                    particles[idx] = p;
                    alive_out = true;
                } else if (has_lips) {
                    p = respawn_from_lip_segments(idx, p.kind_seed.z, n_lips);
                    particles[idx] = p;
                    alive_out = true;
                } else {
                    p.kind_seed.w = flags_life & (~FLAG_ALIVE);
                    p.color_alpha.w = 0.0;
                    particles[idx] = p;
                }
            } else {
                p.kind_seed.w = flags_life & (~FLAG_ALIVE);
                p.color_alpha.w = 0.0;
                particles[idx] = p;
            }
        } else {
            var kind = p.kind_seed.x;
            let e_idx = min(p.kind_seed.y, max(u.counts.y, 1u) - 1u);
            let particle_seed = p.kind_seed.z;
            var mist_tier = 0.0;
            if (kind == KIND_MIST || p.pos_age.y <= water_y + 1.5) {
                mist_tier = rand01(wang_hash(particle_seed ^ 2769398195u));
            }
            var seed = wang_hash(particle_seed ^ (u.counts.z * 747796405u + idx) ^ u32(max(new_age, 0.0) * 1000.0));
            let age_norm = clamp(new_age / max_life_s, 0.0, 1.0);
            var aeration = f32((flags_life >> AERATION_SHIFT) & 255u) / 255.0;

            var pos = p.pos_age.xyz;
            var vel = p.vel_size.xyz;
            var size_m = p.vel_size.w;

            // 1. Divergence-free 3D curl turbulence (2-octave on mist/foam, 1-octave on droplets/streams) + buoyancy.
            var curl_raw = vec3<f32>(0.0);
            if (curl_amp > 1e-5) {
                if (kind == KIND_MIST || kind == KIND_SURF_FOAM || kind == KIND_CREST_SPRAY) {
                    curl_raw = curl_noise_3d(pos, curl_freq, elapsed_t);
                } else {
                    curl_raw = curl_noise_octave(pos, curl_freq, elapsed_t);
                }
            }

            // Coarse 32x32 2D entrained-air downdraft + <= 2.8m plunge-pool radial flare field.
            let h_above_pool = max(pos.y - water_y, 0.0);
            let air_sample = sample_air_field_bilinear(pos.xz);
            let flare_height = max(lip_air_u.params.y, 0.5);
            let flare_band = 1.0 - smoothstep(0.0, flare_height, h_above_pool);
            let col_vert_band = smoothstep(0.35, flare_height, h_above_pool);
            let curtain_air = vec3<f32>(
                air_sample.x * flare_band,
                mix(air_sample.y * 0.25, air_sample.y, col_vert_band),
                air_sample.z * flare_band,
            );
            let curtain_infl = clamp(air_sample.w * 1.35, 0.0, 1.0);

            var acc = vec3<f32>(0.0, gravity, 0.0);
            var drag_rate = droplet_drag;

            if (kind == KIND_MIST) {
                // Layered buoyant waterfall mist (M_WaterSplash / NS_FluxSplashArea FluidDrag = 3.0)
                // coupled to curtain entrained-air downdraft + radial plunge-pool surface flare.
                let target_h = mix(0.65 + 8.35 * pow(mist_tier, 1.15), 0.95 + 1.75 * mist_tier, curtain_infl);
                let lift_base = max(mist_updraft, 2.50) * (1.0 - 0.85 * curtain_infl);
                let height_gate = 1.0 - smoothstep(target_h * 0.50, target_h, h_above_pool);
                let over_cap = smoothstep(target_h * 0.82, target_h + 0.9, h_above_pool);
                let over_cap_sink = over_cap * (2.2 + 1.6 * curtain_infl);
                let updraft_acc = lift_base * (0.45 + 1.75 * mist_tier) * height_gate * (1.0 - age_norm * 0.40)
                    - over_cap_sink;
                let mist_curl = max(curl_amp, 2.8) * (1.15 + 0.55 * mist_tier);
                let damped_curl = vec3<f32>(curl_raw.x, curl_raw.y * (1.0 - over_cap), curl_raw.z);
                acc = vec3<f32>(0.0, updraft_acc, 0.0) + damped_curl * mist_curl;
                drag_rate = clamp(mist_drag, 0.1, 4.0) * (0.85 + 0.35 * (1.0 - mist_tier) + 1.5 * over_cap + 0.55 * curtain_infl);
            } else if (kind == KIND_WATERFALL_STREAM) {
                acc = vec3<f32>(0.0, gravity, 0.0) + curl_raw * (curl_amp * 0.18);
                drag_rate = droplet_drag * 0.45;
            } else if (kind == KIND_PLUNGE_SPRAY) {
                acc = vec3<f32>(0.0, gravity, 0.0) + curl_raw * (curl_amp * 0.16);
                drag_rate = droplet_drag;
            } else if (kind == KIND_SURF_FOAM) {
                acc = vec3<f32>(0.0, gravity * 0.58 + 0.45 * (1.0 - age_norm), 0.0) + curl_raw * (curl_amp * 0.78);
                drag_rate = mix(droplet_drag, mist_drag, 0.55);
            } else if (kind == KIND_CREST_SPRAY) {
                acc = vec3<f32>(0.0, gravity * 0.78, 0.0) + curl_raw * (curl_amp * 0.58);
                drag_rate = mix(droplet_drag, mist_drag, 0.35);
            } else {
                // KIND_WADE_SPLASH
                acc = vec3<f32>(0.0, gravity, 0.0) + curl_raw * (curl_amp * 0.12);
                drag_rate = droplet_drag;
            }

            var swe_shallow_t = 0.0;
            // 2. Analytic exponential aerodynamic drag relative to ambient wind field + optional SWE drift.
            if (swe_enabled) {
                let swe_w = max(swe_u.dims_flags.x, 1u);
                let swe_h = max(swe_u.dims_flags.y, 1u);
                let u_along_neg_z = swe_u.dims_flags.w != 0u;
                let origin_x = swe_u.origin_size.x;
                let origin_z = swe_u.origin_size.y;
                let size_x = max(swe_u.origin_size.z, 0.01);
                let size_z = max(swe_u.origin_size.w, 0.01);
                let u_p = select(
                    (pos.x - origin_x) / size_x + 0.5,
                    0.5 - (pos.z - origin_z) / size_z,
                    u_along_neg_z,
                );
                let v_p = select(
                    (pos.z - origin_z) / size_z + 0.5,
                    (pos.x - origin_x) / size_x + 0.5,
                    u_along_neg_z,
                );
                if (u_p >= 0.0 && u_p <= 1.0 && v_p >= 0.0 && v_p <= 1.0) {
                    let ix = i32(clamp(floor(u_p * f32(swe_w)), 0.0, f32(swe_w - 1u)));
                    let iy = i32(clamp(floor(v_p * f32(swe_h)), 0.0, f32(swe_h - 1u)));
                    let ic = swe_cell_idx(ix, iy, swe_w, swe_h);
                    let st = swe_vel_state[ic];
                    if (st.z > 0.5) {
                        if (st.z < 140.0) {
                            swe_shallow_t = 1.0 - smoothstep(25.0, 140.0, st.z);
                        }
                        let surf_y = swe_u.params.x - swe_ground_cm[ic] * 0.01 + max(st.z, 0.0) * 0.01;
                        let prox = 1.0 - smoothstep(0.0, 8.0, max(pos.y - surf_y, 0.0));
                        let raw_flow_xz = select(vec2<f32>(st.x, st.y), vec2<f32>(st.y, -st.x), u_along_neg_z);
                        let flow_len = length(raw_flow_xz);
                        let flow_xz = select(
                            vec2<f32>(0.0),
                            raw_flow_xz * (min(flow_len, 12.0) / max(flow_len, 1e-4)),
                            flow_len > 1e-4,
                        );
                        let drift_scale = select(0.22, 0.42, kind == KIND_MIST);
                        let updraft_boost = (0.18 * min(flow_len, 8.0) + 0.55 * clamp(st.w, 0.0, 2.0))
                            * select(0.35, 1.0, kind == KIND_MIST);
                        acc = acc + vec3<f32>(
                            flow_xz.x * drift_scale * prox,
                            updraft_boost * prox,
                            flow_xz.y * drift_scale * prox,
                        );
                    }
                }
            }
            let wind_coupling = select(
                0.22,
                1.0,
                kind == KIND_MIST || kind == KIND_SURF_FOAM || kind == KIND_CREST_SPRAY,
            );
            let air_coupling = select(0.35, 1.0, kind == KIND_MIST);
            let target_air = wind * wind_coupling + curtain_air * air_coupling;
            let rel_vel = vel - target_air;
            vel = target_air + rel_vel * exp(-drag_rate * dt) + acc * dt;

            // 2a. Physical Weber-Number Breakup & Continuous Aeration (α_air):
            // We = (1.225 * |v_rel|^2 * (2 * radius)) / 0.0728.
            let v_air_full = wind * wind_coupling + curtain_air + curl_raw * select(0.25, 0.65, kind == KIND_MIST);
            let v_rel_air = vel - v_air_full;
            let v_rel_sq = dot(v_rel_air, v_rel_air);
            let weber = (1.225 * v_rel_sq * max(2.0 * size_m, 0.01)) / 0.0728;
            let we_crit = max(lip_air_u.params.x, 1.0);
            if ((kind == KIND_WATERFALL_STREAM || kind == KIND_PLUNGE_SPRAY || kind == KIND_WADE_SPLASH || kind == KIND_CREST_SPRAY)
                && weber > we_crit) {
                let we_excess = sqrt(max(weber - we_crit, 0.0));
                aeration = clamp(aeration + we_excess * 0.032 * dt, 0.0, 1.0);
                if (kind == KIND_WATERFALL_STREAM || kind == KIND_PLUNGE_SPRAY || kind == KIND_CREST_SPRAY) {
                    let min_eq_r = select(0.045, 0.035, kind == KIND_CREST_SPRAY);
                    let r_eq = clamp((we_crit * 0.0728) / max(2.0 * 1.225 * v_rel_sq, 0.1), min_eq_r, 0.30);
                    if (size_m > r_eq) {
                        let breakup_rate = clamp(we_excess * 0.055, 0.0, 2.8);
                        size_m = max(mix(r_eq, size_m, exp(-breakup_rate * dt)), select(0.055, 0.040, kind == KIND_CREST_SPRAY));
                    }
                    if (kind == KIND_WATERFALL_STREAM && aeration > 0.72 && weber > 75.0 && age_norm > 0.30) {
                        let s_we = wang_hash(seed ^ 1928374651u);
                        let p_break = clamp((aeration - 0.72) * 4.5 * dt, 0.0, 0.22);
                        if (rand01(s_we) < p_break) {
                            let h_we = rand01(wang_hash(s_we ^ 2654435761u));
                            let ang_we = rand01(wang_hash(s_we ^ 2246822519u)) * TAU;
                            flags_life = flags_life | FLAG_WEBER_BROKEN;
                            if (h_we < 0.15) {
                                kind = KIND_MIST;
                                size_m = clamp(size_m * 2.4 + 0.25, 0.42, 0.95);
                                vel = vel * 0.55 + vec3<f32>(cos(ang_we) * 1.8, 0.4, sin(ang_we) * 1.8) + curl_raw * 1.2;
                            } else {
                                kind = KIND_PLUNGE_SPRAY;
                                size_m = clamp(size_m * 0.68, 0.055, 0.20);
                                vel = vel + vec3<f32>(cos(ang_we) * 1.9, (h_we - 0.35) * 2.1, sin(ang_we) * 1.9);
                            }
                        }
                    } else if ((kind == KIND_CREST_SPRAY || kind == KIND_PLUNGE_SPRAY)
                        && (flags_life & FLAG_WEBER_BROKEN) == 0u
                        && weber > we_crit * 2.2
                        && age_norm > 0.08) {
                        let s_we = wang_hash(seed ^ 1928374651u);
                        let p_break = clamp(we_excess * 0.35 * dt, 0.0, 0.45);
                        if (rand01(s_we) < p_break) {
                            let h_we = rand01(wang_hash(s_we ^ 2654435761u));
                            let ang_we = rand01(wang_hash(s_we ^ 2246822519u)) * TAU;
                            flags_life = flags_life | FLAG_WEBER_BROKEN;
                            size_m = clamp(size_m * (0.58 + 0.18 * h_we), 0.038, 0.18);
                            vel = vel + vec3<f32>(cos(ang_we) * 1.35, (h_we - 0.30) * 1.4, sin(ang_we) * 1.35);
                        }
                    }
                }
            }

            // Clamp extreme velocities so numerical integration stays strictly finite.
            let spd = length(vel);
            if (spd > 45.0) {
                vel = vel * (45.0 / spd);
            }
            pos = pos + vel * dt;

            // 2b. Live SWE rock-bed bounce against `top_y_m - ground_cm * 0.01`.
            if (swe_enabled) {
                let swe_w = max(swe_u.dims_flags.x, 1u);
                let swe_h = max(swe_u.dims_flags.y, 1u);
                let u_along_neg_z = swe_u.dims_flags.w != 0u;
                let origin_x = swe_u.origin_size.x;
                let origin_z = swe_u.origin_size.y;
                let size_x = max(swe_u.origin_size.z, 0.01);
                let size_z = max(swe_u.origin_size.w, 0.01);
                let u_p = select(
                    (pos.x - origin_x) / size_x + 0.5,
                    0.5 - (pos.z - origin_z) / size_z,
                    u_along_neg_z,
                );
                let v_p = select(
                    (pos.z - origin_z) / size_z + 0.5,
                    (pos.x - origin_x) / size_x + 0.5,
                    u_along_neg_z,
                );
                if (u_p >= 0.0 && u_p <= 1.0 && v_p >= 0.0 && v_p <= 1.0) {
                    let ix = i32(clamp(floor(u_p * f32(swe_w)), 0.0, f32(swe_w - 1u)));
                    let iy = i32(clamp(floor(v_p * f32(swe_h)), 0.0, f32(swe_h - 1u)));
                    let ic = swe_cell_idx(ix, iy, swe_w, swe_h);
                    let bed_y = swe_u.params.x - swe_ground_cm[ic] * 0.01;
                    if (pos.y < bed_y + 0.04) {
                        let g_l = swe_ground_cm[swe_cell_idx(ix - 1, iy, swe_w, swe_h)];
                        let g_r = swe_ground_cm[swe_cell_idx(ix + 1, iy, swe_w, swe_h)];
                        let g_t = swe_ground_cm[swe_cell_idx(ix, iy - 1, swe_w, swe_h)];
                        let g_b = swe_ground_cm[swe_cell_idx(ix, iy + 1, swe_w, swe_h)];
                        let du_m = select(size_x / f32(swe_w), size_z / f32(swe_w), u_along_neg_z);
                        let dv_m = select(size_z / f32(swe_h), size_x / f32(swe_h), u_along_neg_z);
                        let grad_u = (g_r - g_l) * 0.01 / max(2.0 * du_m, 1e-4);
                        let grad_v = (g_b - g_t) * 0.01 / max(2.0 * dv_m, 1e-4);
                        let down_xz = select(vec2<f32>(grad_u, grad_v), vec2<f32>(grad_v, -grad_u), u_along_neg_z);
                        let bed_n = safe_normalize_wgsl(
                            vec3<f32>(down_xz.x, 1.0, down_xz.y),
                            vec3<f32>(0.0, 1.0, 0.0),
                        );
                        pos.y = bed_y + 0.05;
                        let vn = dot(vel, bed_n);
                        if (vn < 0.0) {
                            vel = vel - bed_n * ((1.0 + max(restitution, 0.25)) * vn);
                            vel = vel * 0.86;
                            let post_spd = length(vel);
                            if (post_spd > 45.0) {
                                vel = vel * (45.0 / post_spd);
                            }
                        }
                    }
                }
            }

            // 3a. Mid-fall waterfall rock-ledge capsule collisions (up to 3 ledges):
            //     fast-falling parcels deflect outward, shatter into finer high-velocity droplets,
            //     and burst into turbulent mist vapor.
            if ((kind == KIND_PLUNGE_SPRAY || kind == KIND_WATERFALL_STREAM)
                && ((flags_life & FLAG_IMPACTED_LEDGE) == 0u)
                && (vel.y < 1.0)) {
                for (var li = 0u; li < 3u; li = li + 1u) {
                    let l_cr = u.ledge_centers_radius[li];
                    let l_r = l_cr.w;
                    if (l_r <= 0.001 || abs(pos.y - l_cr.y) > l_r + 0.65) {
                        continue;
                    }
                    let l_nh = u.ledge_normals_half_w[li];
                    let out_n = safe_normalize_wgsl(l_nh.xyz, vec3<f32>(0.0, 0.45, 0.89));
                    let lat_axis = safe_normalize_wgsl(
                        cross(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(out_n.x, 0.0, out_n.z)),
                        vec3<f32>(1.0, 0.0, 0.0)
                    );
                    let rel = pos - l_cr.xyz;
                    let lat_proj = clamp(dot(rel, lat_axis), -l_nh.w, l_nh.w);
                    let closest = l_cr.xyz + lat_axis * lat_proj;
                    let delta = pos - closest;
                    let dist_sq = dot(delta, delta);
                    if (dist_sq < l_r * l_r) {
                        let dist = max(sqrt(dist_sq), 0.0001);
                        let surf_n = safe_normalize_wgsl(mix(delta / dist, out_n, 0.58), out_n);
                        pos = closest + surf_n * (l_r + 0.05);
                        flags_life = flags_life | FLAG_IMPACTED_LEDGE;

                        let s_l0 = wang_hash(seed ^ (li * 1597334677u + 3812015801u));
                        let s_l1 = wang_hash(s_l0 ^ 2654435761u);
                        let s_l2 = wang_hash(s_l1 ^ 2246822519u);
                        let h0 = rand01(s_l0);
                        let h1 = rand01(s_l1);
                        let h2 = rand01(s_l2);
                        seed = s_l2;

                        let impact_spd = length(vel);
                        let vn = min(dot(vel, surf_n), 0.0);
                        let v_deflect = vel - surf_n * (1.42 * vn);
                        let ortho_tan = safe_normalize_wgsl(
                            cross(surf_n, lat_axis),
                            vec3<f32>(0.0, 0.0, 1.0),
                        );
                        let fan_phi = (h1 - 0.5) * 2.65; // wide 3D boulder splash fan azimuth
                        let fan_tan = lat_axis * sin(fan_phi) + ortho_tan * cos(fan_phi);
                        let ricochet_dir = safe_normalize_wgsl(
                            surf_n * (0.42 + 0.58 * h2) + fan_tan * (0.78 + 0.45 * h0),
                            surf_n,
                        );
                        aeration = clamp(max(aeration + 0.45, 0.55), 0.0, 1.0);

                        if (h0 < 0.36) {
                            kind = KIND_MIST;
                            vel = v_deflect * 0.25
                                + ricochet_dir * (2.2 + 2.8 * h1 + impact_spd * 0.16);
                            vel.y = max(vel.y, 0.7 + 1.6 * h1);
                            size_m = 0.55 + 0.55 * h2;
                            p.color_alpha = vec4<f32>(0.91, 0.94, 0.98, 0.24);
                        } else {
                            kind = KIND_PLUNGE_SPRAY;
                            let fan_spd = 2.6 + 3.8 * h1 + impact_spd * 0.42;
                            vel = v_deflect * 0.35 + ricochet_dir * fan_spd;
                            vel.y = max(vel.y, select(-0.4, 1.3 + 2.6 * h2, h2 > 0.58));
                            size_m = clamp(size_m * (0.45 + 0.32 * h2), 0.055, 0.22);
                            p.color_alpha = vec4<f32>(0.93, 0.97, 1.0, 0.35);
                        }
                        new_age = min(new_age, max_life_s * 0.42);
                        break;
                    }
                }
            }

            // 3b. Plunge-pool / sea-level slam eruption, radial whitewater spray & mist expansion.
            if (pos.y <= water_y) {
                pos.y = water_y + 0.02;
                let first_water_hit = (flags_life & FLAG_IMPACTED_WATER) == 0u;
                flags_life = flags_life | FLAG_IMPACTED_WATER;

                var radial_xz = vec2<f32>(1.0, 0.0);
                if (u.counts.y > 0u) {
                    let em_origin = emitters[e_idx].origin_radius.xz;
                    let away = pos.xz - em_origin;
                    let away_len = length(away);
                    if (away_len > 0.05) {
                        radial_xz = away / away_len;
                    } else {
                        let ang = rand01(seed) * TAU;
                        radial_xz = vec2<f32>(cos(ang), sin(ang));
                    }
                } else {
                    let ang = rand01(seed) * TAU;
                    radial_xz = vec2<f32>(cos(ang), sin(ang));
                }

                let u_jit = rand01(wang_hash(seed));
                let u_jit2 = rand01(wang_hash(seed ^ 2654435761u));
                if (vel.y < 0.0) {
                    let impact_vy = abs(vel.y);
                    if ((kind == KIND_PLUNGE_SPRAY || kind == KIND_WATERFALL_STREAM)
                        && first_water_hit
                        && impact_vy > 4.0) {
                        let target_mist_max = max(mist_max_radius, 1.65);
                        if (u_jit < 0.28) {
                            // Erupt into staggered billowing WaterfallMist plunge clouds!
                            kind = KIND_MIST;
                            let radial_spd = max(impact_radial_expand, 2.4) * (0.75 + 1.05 * u_jit2)
                                + min(impact_vy * 0.18, 3.0);
                            vel.x = vel.x * 0.25 + radial_xz.x * radial_spd;
                            vel.z = vel.z * 0.25 + radial_xz.y * radial_spd;
                            vel.y = 1.4 + 4.4 * mist_tier + min(impact_vy * 0.15, 2.2);
                            pos.y = water_y + 0.12 + 0.35 * mist_tier;
                            size_m = clamp(0.60 + 0.52 * u_jit2, 0.46, target_mist_max);
                            p.color_alpha = vec4<f32>(0.91, 0.94, 0.98, 0.24);
                            new_age = min(new_age, max_life_s * (0.20 + 0.25 * mist_tier));
                        } else {
                            // Rebound as frothy radial whitewater crown spray veils!
                            kind = KIND_PLUNGE_SPRAY;
                            let radial_spd = impact_radial_expand * (0.90 + 0.75 * u_jit2)
                                + min(impact_vy * 0.16, 2.8);
                            vel.y = impact_vy * restitution + 1.8 + 2.8 * u_jit2;
                            vel.x = vel.x * 0.45 + radial_xz.x * radial_spd;
                            vel.z = vel.z * 0.45 + radial_xz.y * radial_spd;
                            size_m = clamp(size_m * 0.85, 0.08, 0.28);
                            p.color_alpha = vec4<f32>(0.92, 0.96, 0.99, 0.36);
                            new_age = min(new_age, max_life_s * 0.52);
                        }
                    } else if (kind == KIND_MIST) {
                        pos.y = water_y + 0.08 + 0.25 * u_jit;
                        vel.y = max(impact_vy * 0.35, 0.85 + 1.65 * mist_tier) + impact_radial_expand * 0.25;
                        vel.x = vel.x + radial_xz.x * max(impact_radial_expand, 2.2) * (0.65 + 0.60 * u_jit);
                        vel.z = vel.z + radial_xz.y * max(impact_radial_expand, 2.2) * (0.65 + 0.60 * u_jit);
                        size_m = min(size_m + max(mist_growth_rate, 0.40) * dt * 2.5, max(mist_max_radius, 1.65));
                    } else if (kind == KIND_PLUNGE_SPRAY || kind == KIND_WATERFALL_STREAM) {
                        kind = KIND_PLUNGE_SPRAY;
                        vel.y = impact_vy * restitution + 1.15 * (0.45 + 0.55 * u_jit);
                        vel.x = vel.x * 0.72 + radial_xz.x * impact_radial_expand * 0.75;
                        vel.z = vel.z * 0.72 + radial_xz.y * impact_radial_expand * 0.75;
                        size_m = clamp(size_m + 0.04 * dt, 0.08, 0.36);
                    } else if (kind == KIND_SURF_FOAM || kind == KIND_CREST_SPRAY) {
                        vel.y = impact_vy * restitution * 0.25;
                        vel.x = vel.x * 0.85 + radial_xz.x * impact_radial_expand * 0.55;
                        vel.z = vel.z * 0.85 + radial_xz.y * impact_radial_expand * 0.55;
                        let is_surf_em = u.counts.y > 0u && emitters[e_idx].flags.x == EMIT_SURF_ROLLER;
                        let em_low_t = select(
                            0.0,
                            1.0 - smoothstep(0.45, 1.35, max(emitters[e_idx].origin_radius.y - water_y, 0.0)),
                            is_surf_em,
                        );
                        let flag_shallow_t = select(0.0, 0.90, (flags_life & FLAG_SHALLOW_BORE) != 0u);
                        let shallow_impact_t = clamp(max(flag_shallow_t, max(swe_shallow_t, em_low_t)), 0.0, 1.0);
                        if (shallow_impact_t > 0.35) {
                            flags_life = flags_life | FLAG_SHALLOW_BORE;
                        }
                        let bore_rgb = mix(
                            vec3<f32>(0.92, 0.98, 1.0),
                            vec3<f32>(0.95, 0.90, 0.80),
                            shallow_impact_t,
                        );
                        p.color_alpha = vec4<f32>(bore_rgb, p.color_alpha.w);
                    } else {
                        vel.y = impact_vy * restitution * 0.65 + 0.35 * u_jit;
                        vel.x = vel.x * 0.80 + radial_xz.x * impact_radial_expand * 0.45;
                        vel.z = vel.z * 0.80 + radial_xz.y * impact_radial_expand * 0.45;
                    }
                }
            }

            // 4. Continuous mist billowing expansion & life-curve alpha shaping.
            let final_age_norm = clamp(new_age / max_life_s, 0.0, 1.0);
            var alpha = p.color_alpha.w;
            if (kind == KIND_MIST) {
                let target_max_r = max(mist_max_radius, 1.25);
                let growth_r = max(mist_growth_rate, 0.42);
                size_m = min(size_m + growth_r * dt, target_max_r);
                let curve = mist_alpha_curve(final_age_norm);
                // Softer plunge-mist density so lower rocks & whitewater pool stay visible through light vapor.
                let wisp_alpha = 0.23 + 0.09 * (1.0 - mist_tier);
                alpha = clamp(curve * wisp_alpha, 0.0, 0.45);
                if ((flags_life & FLAG_SHALLOW_BORE) != 0u) {
                    p.color_alpha.x = 0.95;
                    p.color_alpha.y = 0.90;
                    p.color_alpha.z = 0.80;
                } else if (u.counts.y > 0u && emitters[e_idx].flags.x == EMIT_SURF_ROLLER) {
                    p.color_alpha.x = 0.92;
                    p.color_alpha.y = 0.98;
                    p.color_alpha.z = 1.0;
                } else {
                    p.color_alpha.x = 0.91;
                    p.color_alpha.y = 0.94;
                    p.color_alpha.z = 0.98;
                }
            } else if (kind == KIND_WATERFALL_STREAM) {
                size_m = clamp(size_m + select(0.0, 0.04 * dt, aeration < 0.20), 0.05, 0.42);
                let fade_in = smoothstep(0.0, 0.05, final_age_norm);
                let fade_out = 1.0 - smoothstep(0.70, 1.0, final_age_norm);
                alpha = clamp(fade_in * fade_out * 0.40, 0.0, 0.44);
                p.color_alpha = vec4<f32>(
                    mix(p.color_alpha.rgb, vec3<f32>(0.98, 0.99, 1.0), aeration * 0.65),
                    alpha,
                );
            } else if (kind == KIND_PLUNGE_SPRAY) {
                size_m = clamp(size_m + select(0.0, 0.02 * dt, aeration < 0.20), 0.05, 0.36);
                let fade_in = smoothstep(0.0, 0.06, final_age_norm);
                let fade_out = 1.0 - smoothstep(0.68, 1.0, final_age_norm);
                alpha = clamp(fade_in * fade_out * 0.38, 0.0, 0.42);
                p.color_alpha = vec4<f32>(
                    mix(p.color_alpha.rgb, vec3<f32>(0.98, 0.99, 1.0), aeration * 0.65),
                    alpha,
                );
            } else if (kind == KIND_SURF_FOAM) {
                size_m = clamp(size_m + 0.085 * dt, 0.08, 0.46);
                let fade_in = smoothstep(0.0, 0.08, final_age_norm);
                let fade_out = 1.0 - smoothstep(0.48, 1.0, final_age_norm);
                alpha = clamp(fade_in * fade_out * 0.48, 0.0, 0.56);
            } else if (kind == KIND_CREST_SPRAY) {
                size_m = clamp(size_m + 0.04 * dt, 0.040, 0.22);
                let fade_in = smoothstep(0.0, 0.12, final_age_norm);
                let fade_out = 1.0 - smoothstep(0.42, 1.0, final_age_norm);
                alpha = clamp(fade_in * fade_out * 0.30, 0.0, 0.34);
            } else {
                size_m = max(size_m * (1.0 - 0.05 * dt), 0.03);
                alpha = clamp((1.0 - smoothstep(0.58, 1.0, final_age_norm)) * 0.44, 0.0, 0.48);
            }

            let aer_q = clamp(u32(round(clamp(aeration, 0.0, 1.0) * 255.0)), 0u, 255u);
            flags_life = (flags_life & AERATION_KEEP_MASK) | (aer_q << AERATION_SHIFT);
            p.pos_age = vec4<f32>(pos, new_age);
            p.vel_size = vec4<f32>(vel, size_m);
            p.color_alpha.w = alpha;
            p.kind_seed.x = kind;
            p.kind_seed.w = flags_life;
            particles[idx] = p;
            alive_out = true;
        }
    }
    return alive_out;
}
"#
    };
}

/// Complete portable Metal-safe WGSL compute shader for [`FluidParticlesGpu`].
///
/// Entry points: `cs_reset_fluid_indirect`, `cs_step_fluid_particles`,
/// `cs_step_fluid_particles_fast`, and `cs_compact_alive_particles`.
pub const FLUID_PARTICLES_GPU_WGSL: &str = concat!(
    fluid_particles_core_wgsl!(),
    r#"
var<workgroup> wg_alive_count: atomic<u32>;
var<workgroup> wg_base_offset: u32;
var<workgroup> wg_local_indices: array<u32, 64>;

@compute @workgroup_size(1, 1, 1)
fn cs_reset_fluid_indirect() {
    indirect.vertex_count = 6u;
    atomicStore(&indirect.instance_count, 0u);
    indirect.first_vertex = 0u;
    indirect.first_instance = 0u;
}

fn compact_alive_portable(idx: u32, lid: u32, alive_out: bool) {
    if (alive_out) {
        let local_slot = atomicAdd(&wg_alive_count, 1u);
        wg_local_indices[local_slot] = idx;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let wg_count = atomicLoad(&wg_alive_count);
        if (wg_count > 0u) {
            wg_base_offset = atomicAdd(&indirect.instance_count, wg_count);
        }
    }
    workgroupBarrier();

    let wg_count = atomicLoad(&wg_alive_count);
    if (lid < wg_count) {
        alive_indices[wg_base_offset + lid] = wg_local_indices[lid];
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_fluid_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx = gid.x;
    let lid = lid_v.x;
    let total = u.counts.x;

    if (lid == 0u) {
        atomicStore(&wg_alive_count, 0u);
    }
    workgroupBarrier();

    var alive_out = false;
    if (idx < total) {
        alive_out = step_fluid_particle_cell(idx, true);
    }
    compact_alive_portable(idx, lid, alive_out);
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_fluid_particles_fast(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx = gid.x;
    let lid = lid_v.x;
    let total = u.counts.x;

    if (lid == 0u) {
        atomicStore(&wg_alive_count, 0u);
    }
    workgroupBarrier();

    var alive_out = false;
    if (idx < total) {
        alive_out = step_fluid_particle_cell(idx, false);
    }
    compact_alive_portable(idx, lid, alive_out);
}

@compute @workgroup_size(64, 1, 1)
fn cs_compact_alive_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx = gid.x;
    let lid = lid_v.x;
    let total = u.counts.x;

    if (lid == 0u) {
        atomicStore(&wg_alive_count, 0u);
    }
    workgroupBarrier();

    var alive_out = false;
    if (idx < total) {
        alive_out = (particles[idx].kind_seed.w & FLAG_ALIVE) != 0u;
    }
    compact_alive_portable(idx, lid, alive_out);
}
"#
);

/// Subgroup-accelerated WGSL compute shader for [`FluidParticlesGpu`] (`wgpu::Features::SUBGROUP`).
///
/// Uses `subgroupExclusiveAdd` + `subgroupBallot` + `subgroupBroadcastFirst` to compact alive
/// particles with zero `var<workgroup>` allocations and zero `workgroupBarrier()` synchronizations.
pub const FLUID_PARTICLES_SUBGROUP_WGSL: &str = concat!(
    fluid_particles_core_wgsl!(),
    r#"
@compute @workgroup_size(1, 1, 1)
fn cs_reset_fluid_indirect() {
    indirect.vertex_count = 6u;
    atomicStore(&indirect.instance_count, 0u);
    indirect.first_vertex = 0u;
    indirect.first_instance = 0u;
}

fn compact_alive_subgroup(idx: u32, alive_out: bool, sg_lid: u32, sg_size: u32) {
    let alive_u = select(0u, 1u, alive_out);
    let lane_off = subgroupExclusiveAdd(alive_u);
    let ballot = subgroupBallot(alive_out);
    let sg_count = select(
        subgroupAdd(alive_u),
        countOneBits(ballot.x),
        sg_size <= 32u,
    );
    var sg_base = 0u;
    if (sg_lid == 0u && sg_count > 0u) {
        sg_base = atomicAdd(&indirect.instance_count, sg_count);
    }
    let base = subgroupBroadcastFirst(sg_base);
    if (alive_out) {
        alive_indices[base + lane_off] = idx;
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_fluid_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let idx = gid.x;
    let total = u.counts.x;
    var alive_out = false;
    if (idx < total) {
        alive_out = step_fluid_particle_cell(idx, true);
    }
    compact_alive_subgroup(idx, alive_out, sg_lid, sg_size);
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_fluid_particles_fast(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let idx = gid.x;
    let total = u.counts.x;
    var alive_out = false;
    if (idx < total) {
        alive_out = step_fluid_particle_cell(idx, false);
    }
    compact_alive_subgroup(idx, alive_out, sg_lid, sg_size);
}

@compute @workgroup_size(64, 1, 1)
fn cs_compact_alive_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let idx = gid.x;
    let total = u.counts.x;
    var alive_out = false;
    if (idx < total) {
        alive_out = (particles[idx].kind_seed.w & FLAG_ALIVE) != 0u;
    }
    compact_alive_subgroup(idx, alive_out, sg_lid, sg_size);
}
"#
);

// ============================================================================
// 4. WGSL Indirect Billboard Render Shader & Pipeline (`FluidParticlesRenderPass`)
// ============================================================================

/// 112-byte GPU uniform block bound at `@group(0) @binding(0)` by [`FluidParticlesRenderPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluidRenderUniforms {
    /// Column-major clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = normalized camera right vector, `w` = simulated elapsed time (s).
    pub camera_right_time: [f32; 4],
    /// `xyz` = normalized camera up vector, `w` = `1.0` when target expects linear color (`Rgba16Float`/sRGB).
    pub camera_up_meta: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = world water level Y (m).
    pub sun_dir_water: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFluidRenderUniforms>() == 112);

/// 80-byte directional shadow uniform block bound at `@group(2) @binding(0)` by
/// [`FluidParticlesRenderPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuFluidShadowUniforms {
    /// Column-major directional light clip matrix (`light_proj * light_view`).
    light_view_proj: [[f32; 4]; 4],
    /// `[enabled (0.0/1.0), depth_bias, shadow_strength, 0.0]`
    shadow_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFluidShadowUniforms>() == 80);

impl GpuFluidShadowUniforms {
    #[inline]
    fn disabled() -> Self {
        Self {
            light_view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            shadow_params: [0.0, 0.0025, 1.0, 0.0],
        }
    }

    #[inline]
    fn active(light_view_proj: [[f32; 4]; 4], enabled: bool) -> Self {
        Self {
            light_view_proj,
            shadow_params: [if enabled { 1.0 } else { 0.0 }, 0.0025, 1.0, 0.0],
        }
    }
}

#[inline]
fn target_expects_linear(format: wgpu::TextureFormat) -> bool {
    format.is_srgb()
        || matches!(
            format,
            wgpu::TextureFormat::Rgba16Float
                | wgpu::TextureFormat::Rgba32Float
                | wgpu::TextureFormat::Rg11b10Ufloat
        )
}

#[inline]
fn orthogonalize_up(right: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let dot = right[0] * up[0] + right[1] * up[1] + right[2] * up[2];
    let ortho = [
        up[0] - right[0] * dot,
        up[1] - right[1] * dot,
        up[2] - right[2] * dot,
    ];
    normalize_or(ortho, [0.0, 1.0, 0.0])
}

/// Complete Metal-safe WGSL indirect billboard vertex + fragment shader for [`FluidParticlesGpu`].
///
/// Entry points: `vs_fluid_particle` and `fs_fluid_particle`.
pub const FLUID_PARTICLES_RENDER_WGSL: &str = r#"
struct FluidRenderUniforms {
    view_proj: mat4x4<f32>,
    camera_right_time: vec4<f32>, // xyz = unit camera right, w = elapsed_time_s
    camera_up_meta: vec4<f32>,    // xyz = unit camera up, w = linear_target (1.0 = HDR/sRGB, 0.0 = gamma)
    sun_dir_water: vec4<f32>,     // xyz = unit sun dir (toward sun), w = water_level_y
};

struct FluidParticle {
    pos_age: vec4<f32>,     // xyz = world position (m), w = age (s)
    vel_size: vec4<f32>,    // xyz = velocity (m/s), w = radius/size (m)
    color_alpha: vec4<f32>, // rgb = linear color, a = alpha
    kind_seed: vec4<u32>,   // [kind, emitter_index, rng_seed, flags_and_life_ms]
};

struct FluidShadowUniforms {
    light_view_proj: mat4x4<f32>,
    shadow_params: vec4<f32>, // [enabled (0/1), depth_bias, shadow_strength, 0.0]
};

@group(0) @binding(0) var<uniform> draw_u: FluidRenderUniforms;
@group(0) @binding(1) var<storage, read> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> alive_indices: array<u32>;
@group(1) @binding(0) var splash_flipbook_tex: texture_2d<f32>;
@group(1) @binding(1) var foam_atlas_tex: texture_2d<f32>;
@group(1) @binding(2) var niagara_samp: sampler;
@group(1) @binding(3) var scene_depth_tex: texture_depth_2d;
@group(2) @binding(0) var<uniform> shadow_u: FluidShadowUniforms;
@group(2) @binding(1) var shadow_map_tex: texture_depth_2d;
@group(2) @binding(2) var shadow_samp: sampler_comparison;

const KIND_MIST: u32 = 0u;
const KIND_PLUNGE_SPRAY: u32 = 1u;
const KIND_SURF_FOAM: u32 = 2u;
const KIND_WADE_SPLASH: u32 = 3u;
const KIND_WATERFALL_STREAM: u32 = 4u;
const KIND_CREST_SPRAY: u32 = 5u;

const FLAG_ALIVE: u32 = 131072u; // 1 << 17
const FLAG_WEBER_BROKEN: u32 = 524288u; // 1 << 19
const LIFE_MS_MASK: u32 = 65535u; // 0xFFFF
const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;

struct FluidParticleVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) rot_uv: vec2<f32>,
    @location(2) color_alpha: vec4<f32>,
    @location(3) sun_local: vec3<f32>,
    @location(4) scatter_meta: vec4<f32>, // [cos_forward, sun_elev, speed_norm, age_s]
    @location(5) height_meta: vec2<f32>,  // [center_height_above_water, pixel_height_above_water]
    @location(6) @interpolate(flat) kind_seed: vec3<u32>,
    @location(7) world_pos: vec3<f32>,
    @location(8) life_meta: vec2<f32>,    // [age_norm, stretch_factor]
    @location(9) axis_x: vec3<f32>,
    @location(10) axis_y: vec3<f32>,
    @location(11) to_cam: vec3<f32>,
};

fn wang_hash_render(seed_in: u32) -> u32 {
    var x = seed_in * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

fn rand01_render(seed: u32) -> f32 {
    return f32(wang_hash_render(seed) & 16777215u) / 16777216.0;
}

fn hash21_render(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let q = p3 + dot(p3, vec3<f32>(p3.y, p3.z, p3.x) + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise2_render(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_render(i);
    let b = hash21_render(i + vec2<f32>(1.0, 0.0));
    let c = hash21_render(i + vec2<f32>(0.0, 1.0));
    let d = hash21_render(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn noise2_grad_render(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = hash21_render(i);
    let b = hash21_render(i + vec2<f32>(1.0, 0.0));
    let c = hash21_render(i + vec2<f32>(0.0, 1.0));
    let d = hash21_render(i + vec2<f32>(1.0, 1.0));
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;
    return vec3<f32>(
        a + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du.x * (k1 + k3 * u.y),
        du.y * (k2 + k3 * u.x),
    );
}

fn fbm3_render(p: vec2<f32>) -> f32 {
    var val = 0.0;
    var amp = 0.54;
    var freq_p = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    val = val + amp * noise2_render(freq_p);
    freq_p = rot * freq_p * 2.03 + vec2<f32>(17.1, 31.7);
    amp = amp * 0.50;
    val = val + amp * noise2_render(freq_p);
    freq_p = rot * freq_p * 2.07 + vec2<f32>(11.3, 23.9);
    amp = amp * 0.50;
    val = val + amp * noise2_render(freq_p);
    return val;
}

fn fbm3_grad_render(p: vec2<f32>) -> vec3<f32> {
    var val = 0.0;
    var grad = vec2<f32>(0.0);
    var amp = 0.54;
    var m = mat2x2<f32>(1.0, 0.0, 0.0, 1.0);
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);

    var n = noise2_grad_render(p);
    val = val + amp * n.x;
    grad = grad + amp * n.yz;

    let p1 = rot * p * 2.03 + vec2<f32>(17.1, 31.7);
    m = transpose(rot * 2.03) * m;
    amp = amp * 0.50;
    n = noise2_grad_render(p1);
    val = val + amp * n.x;
    grad = grad + amp * (m * n.yz);

    let p2 = rot * p1 * 2.07 + vec2<f32>(11.3, 23.9);
    m = transpose(rot * 2.07) * m;
    amp = amp * 0.50;
    n = noise2_grad_render(p2);
    val = val + amp * n.x;
    grad = grad + amp * (m * n.yz);

    return vec3<f32>(val, grad.x, grad.y);
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-8) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn mist_alpha_curve_render(age_norm: f32) -> f32 {
    let fade_in = smoothstep(0.0, 0.16, age_norm);
    let mid_dip = mix(1.0, 0.95, smoothstep(0.16, 0.50, age_norm));
    let fade_out = 1.0 - smoothstep(0.50, 1.0, age_norm);
    return fade_in * mid_dip * fade_out;
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn ggx_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 0.004);
    let a2 = a * a;
    let d = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn sample_directional_shadow(world_pos: vec3<f32>) -> f32 {
    if (shadow_u.shadow_params.x < 0.5) {
        return 1.0;
    }
    let light_clip = shadow_u.light_view_proj * vec4<f32>(world_pos, 1.0);
    if (abs(light_clip.w) < 1e-5) {
        return 1.0;
    }
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.001 || uv.x > 0.999 || uv.y < 0.001 || uv.y > 0.999 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let bias = shadow_u.shadow_params.y;
    let ref_z = clamp(ndc.z - bias, 0.0, 1.0);
    // Hardware bilinear PCF shadow compare (5x faster than 5-tap manual PCF on overlapping mist billboards)
    let vis = textureSampleCompareLevel(shadow_map_tex, shadow_samp, uv, ref_z);
    return mix(1.0, clamp(vis, 0.0, 1.0), clamp(shadow_u.shadow_params.z, 0.0, 1.0));
}

@vertex
fn vs_fluid_particle(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> FluidParticleVertexOut {
    var quad_offsets = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let quad = quad_offsets[vert_idx % 6u];

    if (inst_idx >= arrayLength(&alive_indices)) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec3<u32>(0u, 0u, 0u),
            vec3<f32>(0.0),
            vec2<f32>(0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }

    let p_idx = alive_indices[inst_idx];
    if (p_idx >= arrayLength(&particles)) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec3<u32>(0u, 0u, 0u),
            vec3<f32>(0.0),
            vec2<f32>(0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }

    let p = particles[p_idx];
    let is_alive = (p.kind_seed.w & FLAG_ALIVE) != 0u;
    let size_m = p.vel_size.w;
    if (!is_alive || p.color_alpha.w <= 0.001 || size_m <= 0.0005) {
        return FluidParticleVertexOut(
            vec4<f32>(0.0, 0.0, 2.0, 1.0),
            quad,
            quad,
            vec4<f32>(0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec4<f32>(0.0),
            vec2<f32>(0.0),
            vec3<u32>(0u, 0u, 0u),
            vec3<f32>(0.0),
            vec2<f32>(0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }

    let center = p.pos_age.xyz;
    let age_s = p.pos_age.w;
    let vel = p.vel_size.xyz;
    let kind = p.kind_seed.x;
    let seed = p.kind_seed.z;
    let max_life_s = max(f32(p.kind_seed.w & LIFE_MS_MASK) * 0.001, 0.05);
    let age_norm = clamp(age_s / max_life_s, 0.0, 1.0);
    let elapsed_t = draw_u.camera_right_time.w;

    let cam_right = safe_normalize(draw_u.camera_right_time.xyz, vec3<f32>(1.0, 0.0, 0.0));
    let raw_up = safe_normalize(draw_u.camera_up_meta.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let cam_up = safe_normalize(raw_up - cam_right * dot(raw_up, cam_right), vec3<f32>(0.0, 1.0, 0.0));

    // Recover camera-facing axis invariant to caller handedness.
    let cam_cross = safe_normalize(cross(cam_right, cam_up), vec3<f32>(0.0, 0.0, 1.0));
    let test_clip = draw_u.view_proj * vec4<f32>(cam_cross, 0.0);
    let points_away = select(test_clip.z > 0.0, test_clip.w > 0.0, abs(test_clip.w) > 1e-5);
    let to_cam = select(cam_cross, -cam_cross, points_away);

    let sun_dir = safe_normalize(draw_u.sun_dir_water.xyz, vec3<f32>(0.45, 0.80, 0.39));

    let rot_spin = (rand01_render(seed ^ 2654435761u) - 0.5) * 0.45;
    let rot_angle = rand01_render(seed) * TAU + elapsed_t * rot_spin;
    let c_rot = cos(rot_angle);
    let s_rot = sin(rot_angle);
    let rot_uv = vec2<f32>(
        quad.x * c_rot - quad.y * s_rot,
        quad.x * s_rot + quad.y * c_rot,
    );

    // Project 3D velocity onto camera plane for UE 5.9 Drops_0 ScaleSpriteSizeBySpeed.
    let vx = dot(vel, cam_right);
    let vy = dot(vel, cam_up);
    let vel_2d = vec2<f32>(vx, vy);
    let speed_2d = length(vel_2d);
    let speed_3d = length(vel);
    let proj_ratio = clamp(speed_2d / max(speed_3d, 0.01), 0.0, 1.0);
    let speed_t = smoothstep(1.2, 10.5, speed_3d);
    let proj_t = smoothstep(0.05, 0.34, proj_ratio);

    var axis_x = cam_right * c_rot + cam_up * s_rot;
    var axis_y = -cam_right * s_rot + cam_up * c_rot;
    var half_w = size_m;
    var half_h = size_m;
    var stretch_factor = 0.0;
    var life_curve = mist_alpha_curve_render(age_norm);
    let op_var = rand01_render(seed ^ 192837465u);
    var base_op = mix(0.038, 0.064, op_var);

    if (kind == KIND_MIST) {
        // Mode 1: M_WaterSplash / NS_FluxSplashArea — volumetric expanding waterfall plumes.
        let mist_expand = 0.62 + 0.48 * age_norm;
        let mist_r = size_m * mist_expand;
        let aspect_var = mix(0.92, 1.10, rand01_render(seed ^ 44321987u));
        half_w = mist_r * aspect_var;
        half_h = mist_r * (2.0 - aspect_var);
        life_curve = mist_alpha_curve_render(age_norm);
        base_op = max(p.color_alpha.a, 0.36);
    } else if (kind == KIND_SURF_FOAM || kind == KIND_CREST_SPRAY) {
        // Mode 3: M_SplashFlipbook / Splash_0 — 4x2 animated flipbook + river foam / fine ocean spindrift wisps.
        let is_crest = kind == KIND_CREST_SPRAY;
        let flip_scale = mix(1.07, 3.2, age_norm);
        let base_flip_r = select(
            clamp(size_m, 0.08, 0.34),
            clamp(size_m * 0.84, 0.07, 0.26),
            is_crest,
        );
        var surf_w_scale = 1.0;
        var surf_h_scale = 1.0;
        if (!is_crest && speed_3d > 2.2 && speed_2d > 0.25) {
            let foam_stretch = smoothstep(2.2, 10.0, speed_3d) * proj_t;
            stretch_factor = foam_stretch;
            let dir_2d = vel_2d / speed_2d;
            axis_y = safe_normalize(cam_right * dir_2d.x + cam_up * dir_2d.y, cam_up);
            axis_x = safe_normalize(cam_right * dir_2d.y - cam_up * dir_2d.x, cam_right);
            surf_w_scale = mix(1.0, 0.72, foam_stretch);
            surf_h_scale = mix(1.0, 1.95, foam_stretch);
        } else if (is_crest && speed_3d > 0.8 && speed_2d > 0.15) {
            let wisp_shear = smoothstep(0.8, 7.5, speed_3d) * proj_t;
            stretch_factor = wisp_shear;
            let dir_2d = vel_2d / speed_2d;
            axis_y = safe_normalize(cam_right * dir_2d.x + cam_up * dir_2d.y, cam_up);
            axis_x = safe_normalize(cam_right * dir_2d.y - cam_up * dir_2d.x, cam_right);
            surf_w_scale = mix(1.0, 0.58, wisp_shear);
            surf_h_scale = mix(1.0, 1.55, wisp_shear);
        }
        half_w = base_flip_r * flip_scale * surf_w_scale;
        half_h = base_flip_r * flip_scale * surf_h_scale;
        life_curve = select(
            smoothstep(0.0, 0.12, age_norm) * (1.0 - smoothstep(0.45, 1.0, age_norm)),
            smoothstep(0.0, 0.12, age_norm) * (1.0 - smoothstep(0.45, 1.0, age_norm)),
            is_crest,
        );
        base_op = select(mix(0.44, 0.64, op_var), mix(0.28, 0.38, op_var), is_crest);
    } else {
        // Mode 2: M_SplashDrop / Drops_0 — feathered multi-droplet spray bursts & silky falling filaments.
        // Dampen velocity stretch on slow splashes and upward plunge-pool rebounds so droplets
        // never stiffen into rigid vertical sticks protruding out of the plunge pool or cliff.
        let drop_speed_t = smoothstep(3.0, 10.8, speed_3d);
        let fall_stretch = mix(0.28, 1.0, smoothstep(1.2, -4.5, vel.y));
        let drop_stretch_t = drop_speed_t * proj_t * fall_stretch;
        stretch_factor = drop_stretch_t;
        let len_var = rand01_render(seed ^ 719283641u);
        let max_along = mix(4.6, 6.2, len_var);
        let perp_mult = mix(0.90, 0.38, pow(drop_stretch_t, 0.80));
        let along_mult = mix(1.20, max_along, pow(drop_stretch_t, 0.72));
        let size_curve = select(
            0.87 * (1.0 - smoothstep(0.70, 1.0, age_norm) * 0.85),
            mix(1.0, 0.87, age_norm / 0.70),
            age_norm < 0.70,
        );
        if (drop_stretch_t > 0.02 && speed_2d > 0.15) {
            let dir_2d = vel_2d / speed_2d;
            axis_y = safe_normalize(cam_right * dir_2d.x + cam_up * dir_2d.y, cam_up);
            axis_x = safe_normalize(cam_right * dir_2d.y - cam_up * dir_2d.x, cam_right);
        }
        let base_r = max(size_m, select(0.11, 0.04, kind == KIND_WADE_SPLASH)) * size_curve;
        half_w = base_r * perp_mult;
        half_h = base_r * along_mult;
        life_curve = smoothstep(0.0, 0.07, age_norm) * (1.0 - smoothstep(0.66, 1.0, age_norm));
        base_op = mix(0.38, 0.54, op_var);
    }

    var world_pos = center + axis_x * (quad.x * half_w) + axis_y * (quad.y * half_h);

    // Exact M_WaterSplash.vs.hlsl (lines 11-21) Camera-Pull WPO:
    // Recover world-space camera origin from perspective view_proj and pull splash/plume/mist
    // sprites toward the camera by normalize(world_pos - camera_pos) * (-0.40 * length(sprite_size)),
    // clamped safely so vertices stay >= 0.35 m ahead of the near plane.
    let vp_r0 = vec3<f32>(draw_u.view_proj[0].x, draw_u.view_proj[1].x, draw_u.view_proj[2].x);
    let vp_r1 = vec3<f32>(draw_u.view_proj[0].y, draw_u.view_proj[1].y, draw_u.view_proj[2].y);
    let vp_r3 = vec3<f32>(draw_u.view_proj[0].w, draw_u.view_proj[1].w, draw_u.view_proj[2].w);
    let c13 = cross(vp_r1, vp_r3);
    let c30 = cross(vp_r3, vp_r0);
    let c01 = cross(vp_r0, vp_r1);
    let vp_det = dot(vp_r0, c13);
    let has_cam_pos = abs(vp_det) > 1e-6;
    let cam_pos = select(
        center + to_cam * 100.0,
        (-draw_u.view_proj[3].x * c13 - draw_u.view_proj[3].y * c30 - draw_u.view_proj[3].w * c01) / vp_det,
        has_cam_pos,
    );
    let to_vert = world_pos - cam_pos;
    let cam_dist = length(to_vert);
    let sprite_size = vec2<f32>(half_w * 2.0, half_h * 2.0);
    let desired_pull = 0.40 * length(sprite_size);
    let safe_pull = min(desired_pull, max(cam_dist - 0.35, 0.0));
    let wpo = select(
        -to_cam * min(desired_pull, 5.0),
        normalize(to_vert) * (-safe_pull),
        has_cam_pos && cam_dist > 1e-4,
    );
    world_pos = world_pos + wpo;

    let clip_pos = draw_u.view_proj * vec4<f32>(world_pos, 1.0);
    let center_clip = draw_u.view_proj * vec4<f32>(center, 1.0);
    let near_fade = smoothstep(0.12, 0.80, center_clip.w);

    let sun_local = vec3<f32>(
        dot(sun_dir, axis_x),
        dot(sun_dir, axis_y),
        dot(sun_dir, to_cam),
    );
    // View ray from camera toward particle = -to_cam, so backlit alignment is dot(-to_cam, sun_dir).
    let cos_forward = -sun_local.z;
    let speed_norm = clamp(speed_3d / 18.0, 0.0, 1.0);
    let water_y = draw_u.sun_dir_water.w;
    let height_meta = vec2<f32>(
        max(center.y - water_y, 0.0),
        max(world_pos.y - water_y, 0.0),
    );

    var color_alpha = p.color_alpha;
    color_alpha.w = select(base_op * life_curve * near_fade, p.color_alpha.a * near_fade, kind == KIND_MIST);

    return FluidParticleVertexOut(
        clip_pos,
        quad,
        rot_uv,
        color_alpha,
        sun_local,
        vec4<f32>(cos_forward, sun_dir.y, speed_norm, age_s),
        height_meta,
        vec3<u32>(kind, seed, p.kind_seed.w),
        world_pos,
        vec2<f32>(age_norm, stretch_factor),
        axis_x,
        axis_y,
        to_cam,
    );
}

@fragment
fn fs_fluid_particle(in: FluidParticleVertexOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    let sun_local = safe_normalize(in.sun_local, vec3<f32>(0.3, 0.7, 0.6));

    let cos_forward = in.scatter_meta.x;
    let sun_elev = in.scatter_meta.y;
    let speed_norm = in.scatter_meta.z;
    let age_s = in.scatter_meta.w;
    let kind = in.kind_seed.x;
    let seed = in.kind_seed.y;
    let age_norm = in.life_meta.x;
    let stretch_factor = in.life_meta.y;

    let day = clamp(sun_elev * 2.5 + 0.35, 0.14, 1.0);
    let warm_t = clamp(sun_elev * 2.2, 0.0, 1.0);
    // Natural daylight key sun & cool sky-lit wrap.
    let sun_warm = mix(
        vec3<f32>(1.55, 1.24, 0.92),
        vec3<f32>(1.65, 1.56, 1.44),
        warm_t
    ) * day;
    let cliff_sky_wrap = vec3<f32>(0.58, 0.68, 0.80) * (0.50 + 0.50 * day);
    let gorge_shadow_slate = vec3<f32>(0.22, 0.33, 0.49) * (0.45 + 0.55 * day);
    let sun_vis = sample_directional_shadow(in.world_pos);
    let backlit_pow4 = pow(max(cos_forward, 0.0), 4.0);

    let foam_dims = textureDimensions(foam_atlas_tex, 0);
    let has_real_foam = foam_dims.x > 2u && foam_dims.y > 2u;
    let splash_dims = textureDimensions(splash_flipbook_tex, 0);
    let has_real_splash = splash_dims.x > 2u && splash_dims.y > 2u;
    let depth_dims = textureDimensions(scene_depth_tex, 0);
    let has_scene_depth = depth_dims.x > 2u && depth_dims.y > 2u;

    // Depth-buffer soft-particle fade (M_WaterSplash FadeDistance = 1.0m = 100cm, 0.75m for streams).
    var linear_depth_diff = 100.0;
    var soft_depth_fade = 1.0;
    if (has_scene_depth) {
        let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        let part_z = in.clip_pos.z;
        let dz = scene_z - part_z;
        if (dz <= 0.0) {
            discard;
        }
        let near_p = 0.15;
        let far_p = 2500.0;
        let lin_scene = (near_p * far_p) / max(far_p - scene_z * (far_p - near_p), 1e-4);
        let lin_part = (near_p * far_p) / max(far_p - part_z * (far_p - near_p), 1e-4);
        linear_depth_diff = max(lin_scene - lin_part, 0.0);
        let fade_span = select(0.75, 1.0, kind == KIND_MIST);
        let d_norm = clamp(linear_depth_diff / fade_span, 0.0, 1.0);
        soft_depth_fade = d_norm * d_norm * (3.0 - 2.0 * d_norm);
    }

    let seed_off = vec2<f32>(
        rand01_render(seed ^ 2654435761u),
        rand01_render(seed ^ 2246822519u)
    ) * 24.0;

    var premul_rgb = vec3<f32>(0.0);
    var out_alpha = 0.0;

    if (kind == KIND_MIST) {
        // Mode 1: M_WaterSplash — sunlit vaporizing waterfall mist plumes with silky FBM vapor
        // smoothing, HG rim forward-scattering, warm-white top hemisphere & cool sky undersides.
        if (r2 >= 1.0) {
            discard;
        }
        let uv0 = in.local_uv * 0.5 + vec2<f32>(0.5);
        let d = uv0 - vec2<f32>(0.5);
        let r = length(d);
        let jit_uv = uv0 * 4.2 + seed_off * 0.25 + vec2<f32>(age_s * 0.18, -age_s * 0.14);
        let flow_jitter = (vec2<f32>(noise2_render(jit_uv), noise2_render(jit_uv + vec2<f32>(13.7, 7.9))) - vec2<f32>(0.5)) * 0.028;
        let zoom = (1.0 - pow(max(age_norm, 1e-5), 0.20)) * 5.0 + 1.0;
        let seed_tile = vec2<f32>(
            rand01_render(seed ^ 1029384756u),
            rand01_render(seed ^ 564738291u),
        );
        let uv_exp = ((d / (r + 3.0)) * zoom + vec2<f32>(0.5) + flow_jitter) * 2.0 + vec2<f32>(0.08) + seed_tile;

        let p_uv = uv_exp * 2.0 + seed_tile * 1.7;
        let fg = fbm3_grad_render(p_uv);
        let s_val = clamp(fg.x * 1.05, 0.0, 1.0);
        let vapor_r = pow(s_val, 1.65);
        let d_foam = 1.65 * pow(max(s_val, 1e-4), 0.65) * 1.05 * 2.0;
        let vapor_grad = clamp(-fg.yz * d_foam * 0.35, vec2<f32>(-0.80), vec2<f32>(0.80));

        var foam_r = vapor_r;
        var foam_grad = vapor_grad;
        if (has_real_foam) {
            let tex_uv = uv_exp * 0.75;
            let tex_r = textureSampleLevel(foam_atlas_tex, niagara_samp, tex_uv, 0.0).r;
            let eps = 4.0 / f32(max(foam_dims.x, 64u));
            let f_px = textureSampleLevel(foam_atlas_tex, niagara_samp, tex_uv + vec2<f32>(eps, 0.0), 0.0).r;
            let f_py = textureSampleLevel(foam_atlas_tex, niagara_samp, tex_uv + vec2<f32>(0.0, eps), 0.0).r;
            let tex_grad = clamp(vec2<f32>(tex_r - f_px, tex_r - f_py) * 9.0, vec2<f32>(-0.80), vec2<f32>(0.80));
            // Smooth cellular wave-foam texture with soft FBM vapor puffs so overlapping clouds blend like mist.
            let vapor_soft = smoothstep(0.10, 0.76, s_val);
            foam_r = mix(vapor_soft, tex_r, 0.72);
            foam_grad = mix(vapor_grad, tex_grad, 0.42);
        }

        // Dual normal-mapped 3D cloud normal: billowing vapor micro-normal + SphereRenderNormalsMap * 0.52 -> world space
        let dome_n = vec3<f32>(d.x * 2.0, d.y * 2.0, sqrt(max(1.0 - 4.0 * dot(d, d), 0.01))) * 0.52;
        let foam_n = vec3<f32>(foam_grad.x, foam_grad.y, 0.0);
        let n_local = safe_normalize(foam_n + dome_n, vec3<f32>(0.0, 0.0, 1.0));
        let n_world = safe_normalize(
            in.axis_x * n_local.x + in.axis_y * n_local.y + in.to_cam * n_local.z,
            vec3<f32>(0.0, 1.0, 0.0),
        );

        // Age-eroding cloud density (M_WaterSplash.ps.hlsl) with organic edge warp
        let t2 = age_norm * age_norm;
        let r_organic = clamp(r + (0.45 - foam_r) * 0.045, 0.0, 0.72);
        let rad_max = mix(0.80, 0.85, t2);
        let radial = clamp((1.0 - r_organic / rad_max) * 1.6666666, 0.0, 1.0);
        let peak = mix(0.45, 0.19, t2);
        let erosion = (1.0 - foam_r) * mix(0.55, 0.45, t2);
        let density = radial * peak - erosion;
        let base_color = clamp(((1.0 - clamp(density, 0.0, 1.0)) + 0.32) * 0.62, 0.38, 0.94);

        // Volumetric sunlit vapor scattering: HG forward + thin-edge rim scatter, warm-white top & cool sky underside
        let sun_dir_w = safe_normalize(draw_u.sun_dir_water.xyz, vec3<f32>(0.45, 0.80, 0.39));
        let wrap_ndl = clamp((dot(n_world, sun_dir_w) + 0.46) / 1.46, 0.0, 1.0);
        let hg = clamp(hg_phase(cos_forward, 0.60), 0.0, 1.60);
        let edge_thin = pow(clamp(1.0 - density * 1.8, 0.0, 1.0), 1.30) * smoothstep(0.49, 0.18, r_organic);
        let rim_scatter = edge_thin * (0.22 + 0.46 * hg + 0.38 * backlit_pow4);
        let fwd_scatter = (hg * 0.48 + backlit_pow4 * 0.35) * (0.30 + 0.70 * wrap_ndl) + rim_scatter * 0.70;
        let sky_bounce_t = clamp(0.5 + 0.5 * n_world.y, 0.0, 1.0);
        let center_h = clamp(in.height_meta.x / 6.5, 0.0, 1.0);
        let sky_hemi = clamp(sky_bounce_t * 0.74 + center_h * 0.26, 0.0, 1.0);

        let shaded_underside = vec3<f32>(0.25, 0.38, 0.59) * (0.50 + 0.50 * day);
        let cool_sky_top = mix(
            vec3<f32>(0.60, 0.76, 0.94) * (0.52 + 0.48 * day),
            vec3<f32>(0.98, 0.96, 0.92) * day,
            0.34 * sky_bounce_t,
        );
        let ambient_sky = mix(shaded_underside, cool_sky_top, sky_hemi);
        let shadow_ambient = mix(
            gorge_shadow_slate * vec3<f32>(0.85, 0.96, 1.16),
            ambient_sky,
            0.28 + 0.72 * sun_vis,
        );
        let sun_radiance = mix(sun_warm, vec3<f32>(1.65, 1.63, 1.61) * day, 0.42)
            * (0.48 + 0.78 * wrap_ndl + fwd_scatter)
            * sun_vis;
        let lit_rgb = in.color_alpha.rgb * base_color * (shadow_ambient * 0.65 + sun_radiance);

        // Silky cloud-puff edge feathering so overlapping plumes dissolve seamlessly with zero circular rims
        let circle_feather = smoothstep(0.49, 0.23, r_organic) * exp(-r_organic * r_organic * 0.90);
        let op = clamp(clamp(density, 0.0, 1.0) * in.color_alpha.a * 2.8 * circle_feather, 0.0, 1.0);
        out_alpha = op * soft_depth_fade;
        premul_rgb = lit_rgb * out_alpha;
    } else if (kind == KIND_SURF_FOAM || kind == KIND_CREST_SPRAY) {
        // Mode 3: M_SplashFlipbook / Splash_0 + porous coastal surf foam bursts & GGX-glinting crest droplets.
        let is_crest = kind == KIND_CREST_SPRAY;
        let is_weber_broken = (in.kind_seed.z & FLAG_WEBER_BROKEN) != 0u;
        let frame_f = clamp(age_norm * 7.0, 0.0, 6.999);
        let f0 = u32(floor(frame_f));
        let f1 = min(f0 + 1u, 7u);
        let frac_f = fract(frame_f);
        let mirror_x = select(1.0, -1.0, (seed & 1u) == 0u);
        let local01 = vec2<f32>(
            in.local_uv.x * mirror_x * 0.5 + 0.5,
            0.5 - in.local_uv.y * 0.5,
        );
        let r = sqrt(max(r2, 1e-6));
        let wisp_uv = in.rot_uv * 2.0 + seed_off + vec2<f32>(0.0, -age_s * 0.40);
        let froth_fbm = fbm3_render(wisp_uv);
        var froth_tex = froth_fbm;
        if (has_real_foam) {
            let foam_uv = clamp(
                in.rot_uv * 0.40 + vec2<f32>(0.5) + (seed_off - vec2<f32>(12.0)) * 0.006,
                vec2<f32>(0.02),
                vec2<f32>(0.98),
            );
            let fs = textureSampleLevel(foam_atlas_tex, niagara_samp, foam_uv, 0.0);
            let tex_luma = dot(fs.rgb, vec3<f32>(0.299, 0.587, 0.114));
            froth_tex = mix(froth_fbm, tex_luma, 0.42);
        }

        // Softer porous edge breakup on SurfFoam bursts (multi-scale lacy cellular pores)
        let porous_fg = fbm3_grad_render(wisp_uv * 2.15 + vec2<f32>(3.7, 8.1));
        let porous_cells = smoothstep(0.18, 0.80, froth_tex * 0.62 + porous_fg.x * 0.38);
        let r_porous = clamp(
            r + (0.46 - porous_cells) * select(0.13, 0.05, is_crest) * (0.45 + 0.55 * age_norm),
            0.0,
            1.15,
        );
        let radial_soft = exp(-r_porous * r_porous * select(1.45, 1.90, is_crest))
            * smoothstep(select(0.98, 0.96, is_crest), select(0.24, 0.18, is_crest), r_porous);
        let edge_fade = smoothstep(0.0, 0.10, local01.x)
            * smoothstep(1.0, 0.90, local01.x)
            * smoothstep(0.0, 0.10, local01.y)
            * smoothstep(1.0, 0.90, local01.y)
            * smoothstep(select(0.98, 0.96, is_crest), select(0.24, 0.18, is_crest), r_porous)
            * smoothstep(0.99, 0.72, r);
        if (edge_fade <= 0.001) {
            discard;
        }

        var sp_rgb = vec3<f32>(0.5, 0.5, 1.0);
        var sp_a = 0.0;
        if (has_real_splash) {
            let clamped01 = clamp(local01, vec2<f32>(0.004), vec2<f32>(0.996));
            let uv0 = (vec2<f32>(f32(f0 % 4u), f32(f0 / 4u)) + clamped01) * vec2<f32>(0.25, 0.5);
            let uv1 = (vec2<f32>(f32(f1 % 4u), f32(f1 / 4u)) + clamped01) * vec2<f32>(0.25, 0.5);
            let s0 = textureSampleLevel(splash_flipbook_tex, niagara_samp, uv0, 0.0);
            let s1 = textureSampleLevel(splash_flipbook_tex, niagara_samp, uv1, 0.0);
            let sp = mix(s0, s1, frac_f);
            sp_rgb = sp.rgb;
            let froth_mod = smoothstep(0.14, 0.78, froth_tex * 0.75 + 0.25);
            let froth_erode = smoothstep(0.16, 0.80, porous_cells * 0.65 + froth_tex * 0.35);
            let surf_fill = select(
                mix(sp.a * (0.50 + 0.50 * froth_erode), radial_soft * froth_erode * 0.86, 0.44),
                max(sp.a, radial_soft * froth_mod * 0.68),
                !is_crest,
            );
            sp_a = surf_fill * edge_fade;
        } else {
            let crown_r = mix(0.28, 0.84, age_norm);
            let ring = exp(-pow((r - crown_r) * 3.4, 2.0));
            let core_mist = exp(-r2 * 3.4) * (1.0 - age_norm * 0.55);
            let froth_mod = smoothstep(0.16, 0.76, froth_tex);
            let froth_erode = smoothstep(0.16, 0.80, porous_cells * 0.65 + froth_tex * 0.35);
            let surf_raw = clamp((ring * 0.52 + core_mist * 0.60) * (0.34 + 0.66 * froth_erode) * radial_soft * edge_fade, 0.0, 1.0);
            let crest_raw = clamp((ring * 0.28 + core_mist * 0.72) * (0.32 + 0.68 * froth_mod) * radial_soft * edge_fade, 0.0, 1.0);
            sp_a = select(surf_raw, crest_raw, is_crest);
            let nx_p = in.local_uv.x * 0.65 + (froth_fbm - 0.5) * 0.35;
            let ny_p = in.local_uv.y * 0.65 + (froth_tex - 0.5) * 0.35;
            let nz_p = sqrt(max(1.0 - r2 * 0.6, 0.15));
            sp_rgb = normalize(vec3<f32>(nx_p, ny_p, nz_p)) * 0.5 + vec3<f32>(0.5);
        }

        let n_tan = safe_normalize(
            vec3<f32>(sp_rgb.x * 2.0 - 1.0, sp_rgb.y * 2.0 - 1.0, max(sp_rgb.z * 2.0 - 1.0, 0.15)),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        // Sharp GGX micro-glint highlights on CrestSpray droplets + subtle porous foam micro-facets
        let droplet_micro = fbm3_grad_render(wisp_uv * 3.4 + vec2<f32>(11.2, 5.4));
        let n_micro = safe_normalize(
            n_tan + vec3<f32>(droplet_micro.y, droplet_micro.z, 0.0) * select(0.28, 0.58, is_crest),
            n_tan,
        );
        let half_vec_flip = safe_normalize(sun_local + vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
        let ndh_flip = max(dot(n_micro, half_vec_flip), 0.0);
        let ggx_flip = clamp(ggx_ndf(ndh_flip, select(0.26, 0.09, is_crest)), 0.0, 18.0);
        let fresnel_flip = 0.02 + 0.98 * pow(clamp(1.0 - max(n_micro.z, 0.0), 0.0, 1.0), 5.0);
        let twinkle_phase = rand01_render(seed ^ 918273645u) * TAU + age_s * 13.5;
        let twinkle = 0.55 + 0.85 * pow(0.5 + 0.5 * sin(twinkle_phase), 2.5);
        let weber_glint_boost = select(1.0, 1.48, is_weber_broken);
        let glint_flip = sun_warm
            * (ggx_flip * fresnel_flip * twinkle * weber_glint_boost * select(0.04, 0.22, is_crest) * (0.25 + 0.75 * sun_vis));

        let sun_scatter = clamp(pow(max(dot(n_tan, sun_local) + 0.12, 0.0), 12.0), 0.0, 1.0);
        let flip_depth_fade = select(
            1.0,
            clamp(pow(linear_depth_diff * 0.9, 2.0), 0.0, 1.0),
            has_scene_depth,
        );
        let base_mod = clamp(sun_scatter * 0.40 + sp_a * 0.32 + 0.62, 0.45, 1.08);
        let wrap_ndl = clamp(dot(n_tan, sun_local) * 0.5 + 0.5, 0.0, 1.0);
        let cool_flip = mix(gorge_shadow_slate * 1.15, vec3<f32>(0.56, 0.74, 0.90) * day, 0.58);
        let warm_flip = mix(sun_warm, vec3<f32>(1.56, 1.60, 1.66) * day, 0.40)
            * (1.0 + sun_scatter * 0.55 + backlit_pow4 * 0.25);
        let lit_mix = clamp(wrap_ndl * 0.65 + 0.22, 0.0, 1.0) * (0.20 + 0.80 * sun_vis);
        let flip_rgb = in.color_alpha.rgb * base_mod * mix(cool_flip, warm_flip, lit_mix) + glint_flip;

        let raw_op = sp_a * clamp(sun_scatter * 0.45 * flip_depth_fade + flip_depth_fade, 0.0, 1.30);
        out_alpha = select(
            clamp(in.color_alpha.a * raw_op * 0.54, 0.0, 0.50),
            clamp(in.color_alpha.a * raw_op * 0.78, 0.0, 0.34),
            is_crest,
        );
        premul_rgb = flip_rgb * out_alpha;
    } else {
        // Mode 2: M_SplashDrop — feathered multi-droplet spray bursts & sparkling airborne filaments.
        let v01 = (1.0 - in.local_uv.y) * 0.5;
        let flutter_phase = rand01_render(seed ^ 518273641u) * TAU;
        let flutter = sin(v01 * mix(3.5, 7.5, stretch_factor) + flutter_phase + age_s * 4.5)
            * 0.045 * stretch_factor * sin(clamp(v01, 0.0, 1.0) * PI);
        let u_c = in.local_uv.x + flutter;
        let head_v = 0.15;
        let profile_r = select(
            mix(0.94, 0.50, smoothstep(head_v, 0.96, v01)),
            sqrt(max(1.0 - pow((head_v - v01) / head_v, 2.0), 0.0)) * 0.94,
            v01 < head_v,
        );
        let x_norm = abs(u_c) / max(profile_r * 0.92, 0.06);
        if (x_norm >= 1.0 || v01 <= 0.002 || v01 >= 0.998) {
            discard;
        }
        let nx_base = clamp(u_c / max(profile_r * 0.92, 0.06), -1.0, 1.0);
        let ny_base = select(0.0, -(head_v - v01) / head_v * 0.55, v01 < head_v);
        let nz_base = sqrt(max(1.0 - nx_base * nx_base - ny_base * ny_base * 0.45, 0.04));

        // Silky longitudinal water-filament modulation + multi-droplet bead breakup along flow axis
        let fil_uv = mix(
            in.rot_uv * 2.1 + seed_off,
            vec2<f32>(u_c * 2.65 + seed_off.x, in.local_uv.y * 0.55 - age_s * 0.65 + seed_off.y),
            stretch_factor,
        );
        let fil_a = fbm3_render(fil_uv);
        let fil_b = fbm3_render(fil_uv * vec2<f32>(1.85, 0.72) + vec2<f32>(3.7, 9.1));
        let fil_mix = fil_a * 0.65 + fil_b * 0.35;
        let filament_strands = smoothstep(0.16, 0.78, fil_mix * 0.72 + (1.0 - x_norm * 0.55) * 0.28);
        let stream_env = mix(0.92, 0.52 + 0.62 * filament_strands, smoothstep(0.18, 0.78, stretch_factor));

        // Multi-droplet pearl breakup along stretched trajectory so quads read as shattering water droplets & mist
        let bead_seed = rand01_render(seed ^ 371928411u) * 19.3;
        let bead_freq = mix(2.4, 6.2, stretch_factor);
        let bead_v1 = v01 * bead_freq + bead_seed + age_s * 1.1;
        let cell1 = floor(bead_v1);
        let frac1 = fract(bead_v1);
        let off_u1 = (hash21_render(vec2<f32>(cell1, bead_seed)) - 0.5) * 0.28 * stretch_factor;
        let off_v1 = (hash21_render(vec2<f32>(cell1 + 7.3, bead_seed)) - 0.5) * 0.24;
        let du1 = (in.local_uv.x - off_u1) * 1.65;
        let dv1 = (frac1 - 0.5 - off_v1) * 1.85;
        let bead1 = exp(-(du1 * du1 + dv1 * dv1) * 5.2);

        let bead_v2 = v01 * (bead_freq * 1.65) + bead_seed * 2.17 + 3.7 - age_s * 0.8;
        let cell2 = floor(bead_v2);
        let frac2 = fract(bead_v2);
        let off_u2 = (hash21_render(vec2<f32>(cell2, bead_seed + 4.1)) - 0.5) * 0.30 * stretch_factor;
        let off_v2 = (hash21_render(vec2<f32>(cell2 + 11.7, bead_seed + 4.1)) - 0.5) * 0.24;
        let du2 = (in.local_uv.x - off_u2) * 1.85;
        let dv2 = (frac2 - 0.5 - off_v2) * 2.0;
        let bead2 = exp(-(du2 * du2 + dv2 * dv2) * 6.2);

        let bead_mask = clamp(bead1 * 0.82 + bead2 * 0.58, 0.0, 1.0);
        let bead_n = safe_normalize(
            vec3<f32>(
                nx_base + (du1 * bead1 + du2 * bead2 * 0.7) * 0.85,
                ny_base - (dv1 * bead1 + dv2 * bead2 * 0.7) * 0.85,
                nz_base,
            ),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        let n_drop = safe_normalize(
            mix(vec3<f32>(nx_base, ny_base, nz_base), bead_n, smoothstep(0.10, 0.65, stretch_factor)),
            vec3<f32>(0.0, 0.0, 1.0),
        );

        // Soft Gaussian lateral falloff + feathered ends (continuous gossamer core + discrete droplet beads)
        let lat_bell = exp(-x_norm * x_norm * 1.55) * smoothstep(1.0, 0.08, x_norm);
        let head_aa = smoothstep(0.0, 0.10, v01);
        let tail_fade = pow(smoothstep(1.0, 0.06, v01), 0.88);

        let shatter_w = smoothstep(0.12, 0.65, stretch_factor);
        let gossamer_core = lat_bell * (0.44 + 0.14 * filament_strands);
        let spray_shape = mix(lat_bell, clamp(gossamer_core + bead_mask * lat_bell * 0.72, 0.0, 1.0), shatter_w);

        let fresnel_rim = pow(clamp(1.0 - n_drop.z, 0.0, 1.0), 1.6);
        let base_a = mix(0.76, 0.56, fresnel_rim * 0.50);

        // Suprasurfer SpraySheets (GaussianSpray.js:131-145): 2D value-noise tearing shreds
        // fast-falling airborne sheets/streaks into discrete filaments/droplets as age progresses.
        let sheet_u = u_c * 0.5 + 0.5;
        let sheet_seed = rand01_render(seed ^ 84729103u) * 37.0;
        let tear = noise2_render(vec2<f32>(sheet_u * 9.0, v01 * 6.0) + vec2<f32>(sheet_seed, age_s * 0.35));
        let sheet_edge = 1.0 - abs(u_c);
        let sil = smoothstep(0.025, 0.23, sheet_edge - (tear - 0.4) * 0.23);
        let emerge = smoothstep(0.0, 0.085, v01);
        let tip = 1.0 - smoothstep(tear * 0.18 + 0.66, 1.0, v01);
        let tear_prog = smoothstep(0.28, 0.95, age_norm);
        let holes = smoothstep(tear_prog * 0.76 - 0.10, tear_prog * 0.76 + 0.08, tear);
        let is_sheet_streak = select(0.0, 1.0, kind == KIND_WATERFALL_STREAM || kind == KIND_PLUNGE_SPRAY);
        let tear_weight = is_sheet_streak * smoothstep(0.12, 0.55, stretch_factor) * tear_prog;
        let sheet_tear_alpha = mix(1.0, sil * emerge * tip * holes, tear_weight);
        let sheet_tear_luma = mix(1.0, 0.94 + tear * 0.22, 0.45 * is_sheet_streak * smoothstep(0.12, 0.55, stretch_factor));

        let raw_alpha = clamp(base_a * spray_shape * head_aa * tail_fade * stream_env * sheet_tear_alpha, 0.0, 1.0);
        let drop_opacity = clamp(pow(raw_alpha, 1.15) * 1.15, 0.0, 1.0);

        let is_weber_drop = (in.kind_seed.z & FLAG_WEBER_BROKEN) != 0u;
        let ndl = clamp(dot(n_drop, sun_local) * 0.50 + 0.50, 0.0, 1.0);
        let fresnel_edge = pow(clamp(1.0 - n_drop.z, 0.0, 1.0), 2.0);
        let half_vec = safe_normalize(sun_local + vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
        let ndh_drop = max(dot(n_drop, half_vec), 0.0);
        let spec_glint = pow(ndh_drop, 20.0) + clamp(ggx_ndf(ndh_drop, 0.10), 0.0, 14.0) * 0.12;
        let glint_seed = rand01_render(seed ^ 918273645u);
        let drop_twinkle = 0.70 + 0.65 * pow(0.5 + 0.5 * sin(glint_seed * TAU + age_s * 12.5), 2.0);
        let sparkle_boost = (0.65 + 0.90 * pow(glint_seed, 2.2)) * select(1.0, 1.35 * drop_twinkle, is_weber_drop);

        // Luminous airy sky-white / pale mist-blue shadow bounce (eliminates stiff dark-grey needles over whitewater!)
        let sky_shadow = mix(vec3<f32>(0.50, 0.64, 0.80) * day, vec3<f32>(0.74, 0.84, 0.95) * day, 0.65)
            * (0.72 + 0.28 * sun_vis);
        let broad_trans = pow(clamp(cos_forward * 0.5 + 0.5, 0.0, 1.0), 1.35) * 0.44;
        let scatter_trans = clamp(hg_phase(cos_forward, 0.54) * 0.40 + backlit_pow4 * 0.34 + broad_trans, 0.0, 0.98);
        let silver_sun = mix(sun_warm, vec3<f32>(1.62, 1.65, 1.70) * day, 0.46);
        let sunlit_water = silver_sun * (0.90 + scatter_trans * 0.45) * (0.36 + 0.64 * sun_vis);
        let lit_weight = clamp((pow(ndl, 0.85) * 0.68 + scatter_trans * 0.48) * (0.34 + 0.66 * sun_vis), 0.0, 1.0);
        let body_col = mix(sky_shadow, in.color_alpha.rgb * sunlit_water, lit_weight) * sheet_tear_luma;
        let rim_col = mix(
            vec3<f32>(0.74, 0.88, 1.0) * day,
            vec3<f32>(1.24, 1.28, 1.32) * silver_sun,
            0.48 + 0.52 * sun_vis,
        );
        let head_glint = smoothstep(0.32, 0.05, v01) * (0.40 + 0.60 * n_drop.z);
        let bead_glint = bead_mask * (0.28 + 0.72 * spec_glint) * shatter_w;
        let lit_rgb = body_col + rim_col * (fresnel_edge * 0.36);
        let glint_hdr = silver_sun
            * ((spec_glint * sparkle_boost * 0.58 + bead_glint * sparkle_boost * 0.42 + head_glint * 0.32 * sparkle_boost + fresnel_edge * 0.24)
                * (0.34 + 0.66 * sun_vis));

        out_alpha = clamp(in.color_alpha.a * drop_opacity * soft_depth_fade, 0.0, 0.48);
        premul_rgb = (lit_rgb + glint_hdr) * out_alpha;
    }

    if (out_alpha < 0.002) {
        discard;
    }

    let safe_rgb = max(premul_rgb, vec3<f32>(0.0));
    if (draw_u.camera_up_meta.w > 0.5) {
        return vec4<f32>(safe_rgb, out_alpha);
    }
    let straight = safe_rgb / max(out_alpha, 1e-4);
    let mapped = straight / (vec3<f32>(1.0) + straight);
    let gamma_rgb = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(gamma_rgb * out_alpha, out_alpha);
}
"#;

/// Built-in zero-readback `wgpu 30` GPU indirect billboard render pass for [`FluidParticlesGpu`].
///
/// Binds the simulation's `particle_buffer` and compacted `alive_indices_buffer` directly as
/// read-only vertex storage buffers and issues `render_pass.draw_indirect(indirect_args_buffer, 0)`
/// into an `Rgba16Float` HDR + `Depth32Float` render pass (`depth_write_enabled: false`,
/// `CompareFunction::LessEqual`, `BlendState::PREMULTIPLIED_ALPHA_BLENDING`).
#[derive(Debug)]
pub struct FluidParticlesRenderPass {
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    uniform_buf: wgpu::Buffer,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    tex_sampler: wgpu::Sampler,
    splash_tex: wgpu::Texture,
    splash_view: wgpu::TextureView,
    foam_tex: wgpu::Texture,
    foam_view: wgpu::TextureView,
    _fallback_depth_tex: wgpu::Texture,
    fallback_depth_view: wgpu::TextureView,
    tex_bind_group: wgpu::BindGroup,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_uniform_buf: wgpu::Buffer,
    _fallback_shadow_tex: wgpu::Texture,
    fallback_shadow_view: wgpu::TextureView,
    fallback_shadow_sampler: wgpu::Sampler,
    shadow_bind_group: wgpu::BindGroup,
    shadow_enabled: bool,
}

impl FluidParticlesRenderPass {
    /// Compile `FLUID_PARTICLES_RENDER_WGSL` and bind `particle_buffer` + `alive_indices_buffer`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        particle_buffer: &wgpu::Buffer,
        alive_indices_buffer: &wgpu::Buffer,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let initial_uniforms = GpuFluidRenderUniforms::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_render_uniforms"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_particles_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_RENDER_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_niagara_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_particles_render_pl"),
            bind_group_layouts: &[Some(&bgl), Some(&tex_bgl), Some(&shadow_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_particles_billboard_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fluid_particle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fluid_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_render_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alive_indices_buffer.as_entire_binding(),
                },
            ],
        });

        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_particles_niagara_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let make_1x1_rgba = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (splash_tex, splash_view) = make_1x1_rgba("fluid_particles_fallback_splash");
        let (foam_tex, foam_view) = make_1x1_rgba("fluid_particles_fallback_foam");
        let fallback_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_fallback_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_depth_view = fallback_depth_tex.create_view(&Default::default());
        let tex_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_niagara_tex_bg"),
            layout: &tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&splash_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&foam_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&tex_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&fallback_depth_view),
                },
            ],
        });

        let initial_shadow_uniforms = GpuFluidShadowUniforms::disabled();
        let shadow_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_shadow_uniforms"),
            contents: bytemuck::bytes_of(&initial_shadow_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let fallback_shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_fallback_shadow"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_shadow_view = fallback_shadow_tex.create_view(&Default::default());
        let fallback_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_particles_fallback_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_shadow_bg"),
            layout: &shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&fallback_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&fallback_shadow_sampler),
                },
            ],
        });

        Self {
            color_format,
            depth_format,
            uniform_buf,
            pipeline,
            bind_group,
            tex_bgl,
            tex_sampler,
            splash_tex,
            splash_view,
            foam_tex,
            foam_view,
            _fallback_depth_tex: fallback_depth_tex,
            fallback_depth_view,
            tex_bind_group,
            shadow_bgl,
            shadow_uniform_buf,
            _fallback_shadow_tex: fallback_shadow_tex,
            fallback_shadow_view,
            fallback_shadow_sampler,
            shadow_bind_group,
            shadow_enabled: false,
        }
    }

    /// Upload real extracted FluidFlux Niagara flipbook (`T_Splash_N.png`) and foam (`T_WaveFoam.png`)
    /// RGBA8 textures onto GPU and optionally bind a pre-particle `Depth32Float` view for soft-particle fading.
    #[allow(clippy::too_many_arguments)]
    pub fn set_niagara_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splash_rgba: Option<(&[u8], u32, u32)>,
        foam_rgba: Option<(&[u8], u32, u32)>,
        scene_depth_view: Option<&wgpu::TextureView>,
    ) {
        if let Some((bytes, w, h)) = splash_rgba
            && w > 0
            && h > 0
            && bytes.len() == (w as usize) * (h as usize) * 4
        {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fluid_particles_splash_flipbook"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                tex.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.splash_view = tex.create_view(&Default::default());
            self.splash_tex = tex;
        }
        if let Some((bytes, w, h)) = foam_rgba
            && w > 0
            && h > 0
            && bytes.len() == (w as usize) * (h as usize) * 4
        {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fluid_particles_foam_atlas"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                tex.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.foam_view = tex.create_view(&Default::default());
            self.foam_tex = tex;
        }
        self.rebuild_tex_bind_group(device, scene_depth_view);
    }

    /// Rebind the scene `Depth32Float` view (e.g., after swapchain resize) for soft-particle depth fade.
    pub fn set_scene_depth_view(
        &mut self,
        device: &wgpu::Device,
        scene_depth_view: Option<&wgpu::TextureView>,
    ) {
        self.rebuild_tex_bind_group(device, scene_depth_view);
    }

    /// Bind an external directional `Depth32Float` shadow map texture view, comparison sampler,
    /// and light-space clip matrix (`light_view_proj`) for volumetric mist/spray shadow receiving.
    pub fn set_shadow_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        light_view_proj: [[f32; 4]; 4],
    ) {
        self.shadow_enabled = true;
        let uniforms = GpuFluidShadowUniforms::active(light_view_proj, true);
        queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_shadow_bg"),
            layout: &self.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.shadow_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        });
    }

    /// Update the directional light view-projection matrix on the GPU without rebuilding bind groups.
    pub fn update_shadow_matrix(&mut self, queue: &wgpu::Queue, light_view_proj: [[f32; 4]; 4]) {
        let uniforms = GpuFluidShadowUniforms::active(light_view_proj, self.shadow_enabled);
        queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Detach any external shadow map and revert to the built-in 1×1 fallback depth texture
    /// (shadow receiving disabled).
    pub fn clear_shadow_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.shadow_enabled = false;
        let uniforms = GpuFluidShadowUniforms::disabled();
        queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_shadow_bg"),
            layout: &self.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.shadow_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.fallback_shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.fallback_shadow_sampler),
                },
            ],
        });
    }

    fn rebuild_tex_bind_group(
        &mut self,
        device: &wgpu::Device,
        scene_depth_view: Option<&wgpu::TextureView>,
    ) {
        let depth_view = scene_depth_view.unwrap_or(&self.fallback_depth_view);
        self.tex_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_niagara_tex_bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.splash_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.foam_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.tex_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });
    }

    /// Target color attachment format this render pipeline was compiled for.
    #[inline]
    #[must_use]
    pub const fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// Target depth attachment format this render pipeline was compiled for.
    #[inline]
    #[must_use]
    pub const fn depth_format(&self) -> wgpu::TextureFormat {
        self.depth_format
    }

    /// Upload camera/sun uniforms and record a zero-readback `draw_indirect` billboard draw.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        queue: &wgpu::Queue,
        indirect_args_buffer: &wgpu::Buffer,
        view_proj: [[f32; 4]; 4],
        camera_right: [f32; 3],
        camera_up: [f32; 3],
        sun_dir: [f32; 3],
        elapsed_time_s: f32,
        water_level_y: f32,
    ) {
        let right = normalize_or(camera_right, [1.0, 0.0, 0.0]);
        let up = orthogonalize_up(right, camera_up);
        let sun = normalize_or(sun_dir, [0.45, 0.80, 0.39]);
        let linear_flag = if target_expects_linear(self.color_format) {
            1.0
        } else {
            0.0
        };

        let uniforms = GpuFluidRenderUniforms {
            view_proj,
            camera_right_time: [right[0], right[1], right[2], elapsed_time_s],
            camera_up_meta: [up[0], up[1], up[2], linear_flag],
            sun_dir_water: [sun[0], sun[1], sun[2], water_level_y],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_bind_group(1, &self.tex_bind_group, &[]);
        render_pass.set_bind_group(2, &self.shadow_bind_group, &[]);
        render_pass.draw_indirect(indirect_args_buffer, 0);
    }
}

// ============================================================================
// 5. Hardware `wgpu 30` Persistent Compute + Indirect Render (`FluidParticlesGpu`)
// ============================================================================

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_mapped_bytes(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|_| RenderHardwareError::Execution("GPU readback channel closed".into()))??;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| RenderHardwareError::Execution(format!("GPU buffer map failed: {e}")))?;
    let out = mapped[..byte_len.min(mapped.len())].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// Persistent `wgpu 30` GPU particle-physics fluid solver (`24,576+` particles on Apple Silicon Metal).
///
/// Allocates particle, emitter, indirect-draw, and alive-compaction buffers once at startup and
/// executes [`Self::step_gpu`] / [`Self::step_substeps`] / [`Self::encode_step`] with zero
/// steady-state heap allocations.
#[derive(Debug)]
pub struct FluidParticlesGpu {
    config: FluidParticlesConfig,
    niagara_params: FluidParticlesNiagaraParams,
    rock_ledges: [FluidRockLedgeCollider; MAX_FLUID_ROCK_LEDGES],
    custom_rock_ledges: bool,
    emitter_count: u32,
    step_counter: u32,
    elapsed_time_s: f32,
    uniform_buf: wgpu::Buffer,
    particle_buf: wgpu::Buffer,
    emitter_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    alive_indices_buf: wgpu::Buffer,
    has_subgroups: bool,
    reset_indirect_pipeline: wgpu::ComputePipeline,
    compute_pipeline: wgpu::ComputePipeline,
    compute_pipeline_fast: wgpu::ComputePipeline,
    compact_alive_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    swe_bgl: wgpu::BindGroupLayout,
    swe_table_bgl: wgpu::BindGroupLayout,
    swe_uniform_buf: wgpu::Buffer,
    dummy_swe_vel_buf: wgpu::Buffer,
    dummy_swe_ground_buf: wgpu::Buffer,
    swe_spawn_table_buf: wgpu::Buffer,
    swe_bind_group: wgpu::BindGroup,
    swe_table_bind_group: wgpu::BindGroup,
    swe_table_reset_pipeline: wgpu::ComputePipeline,
    swe_table_pipeline: wgpu::ComputePipeline,
    swe_field_desc: Option<SweSplashFieldDesc>,
    lip_step_bgl: wgpu::BindGroupLayout,
    air_bgl: wgpu::BindGroupLayout,
    lip_air_uniform_buf: wgpu::Buffer,
    owned_lip_segments_buf: wgpu::Buffer,
    owned_lip_count_buf: wgpu::Buffer,
    air_field_buf: wgpu::Buffer,
    lip_step_bind_group: wgpu::BindGroup,
    air_bind_group: wgpu::BindGroup,
    air_prepare_pipeline: wgpu::ComputePipeline,
    air_update_pipeline: wgpu::ComputePipeline,
    lip_enabled: bool,
    external_lip_segments: bool,
    cpu_lip_count: u32,
    air_field_dirty: bool,
    last_air_water_y: f32,
    render_pass: Option<FluidParticlesRenderPass>,
}

impl FluidParticlesGpu {
    /// Allocate GPU buffers and compile `cs_step_fluid_particles` on `device`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        config: FluidParticlesConfig,
        emitters: &[FluidParticleEmitter],
    ) -> Self {
        let count = config.particle_count.max(1);
        let clamped_emitters = &emitters[..emitters.len().min(MAX_FLUID_EMITTERS)];
        let emitter_count = clamped_emitters.len() as u32;

        let mut padded_emitters = vec![FluidParticleEmitter::default(); MAX_FLUID_EMITTERS];
        padded_emitters[..clamped_emitters.len()].copy_from_slice(clamped_emitters);

        let niagara_params = FluidParticlesNiagaraParams::default();
        let rock_ledges = derive_rock_ledges_from_emitters(clamped_emitters, config.water_level_y);
        let initial_particles =
            build_initial_fluid_particles(count, clamped_emitters, config.water_level_y);
        let uniforms = config.to_gpu_uniforms_with_ledges(
            emitter_count,
            0,
            1.0 / 60.0,
            0.0,
            &niagara_params,
            &rock_ledges,
        );
        let cleared_indirect = GpuFluidIndirectArgs::cleared(6);
        let zero_indices = vec![0_u32; count as usize];

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_buffer"),
            contents: bytemuck::cast_slice(&initial_particles),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let emitter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_emitters"),
            contents: bytemuck::cast_slice(&padded_emitters),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_indirect_args"),
            contents: bytemuck::bytes_of(&cleared_indirect),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let alive_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_alive_indices"),
            contents: bytemuck::cast_slice(&zero_indices),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        // Probe device subgroup capability directly (matches NeptuneCapabilities::has_subgroups).
        let has_subgroups = device.features().contains(wgpu::Features::SUBGROUP);
        let shader_src = if has_subgroups {
            FLUID_PARTICLES_SUBGROUP_WGSL
        } else {
            FLUID_PARTICLES_GPU_WGSL
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if has_subgroups {
                "fluid_particles_subgroup_wgsl"
            } else {
                "fluid_particles_gpu_wgsl"
            }),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });
        let air_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_air_field_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_AIR_FIELD_WGSL.into()),
        });
        let swe_table_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_swe_spawn_table_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SWE_SPAWN_TABLE_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ],
        });

        let swe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_swe_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
            ],
        });

        let swe_table_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_swe_table_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_uniform(4),
            ],
        });

        let lip_step_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_lip_step_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
            ],
        });

        let air_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_particles_air_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_uniform(2),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_particles_pl"),
            bind_group_layouts: &[Some(&bgl), Some(&swe_bgl), Some(&lip_step_bgl)],
            immediate_size: 0,
        });
        let air_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_particles_air_pl"),
            bind_group_layouts: &[Some(&air_bgl)],
            immediate_size: 0,
        });
        let swe_table_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("fluid_particles_swe_table_pl"),
                bind_group_layouts: &[Some(&swe_table_bgl)],
                immediate_size: 0,
            });

        let compute_opts = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let reset_indirect_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_reset_fluid_indirect"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_reset_fluid_indirect"),
                compilation_options: compute_opts.clone(),
                cache: None,
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_step_fluid_particles"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_step_fluid_particles"),
            compilation_options: compute_opts.clone(),
            cache: None,
        });
        let compute_pipeline_fast = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_step_fluid_particles_fast"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_step_fluid_particles_fast"),
            compilation_options: compute_opts.clone(),
            cache: None,
        });
        let compact_alive_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_compact_alive_particles"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_compact_alive_particles"),
                compilation_options: compute_opts.clone(),
                cache: None,
            });
        let air_prepare_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_prepare_air_field"),
            layout: Some(&air_pipeline_layout),
            module: &air_shader,
            entry_point: Some("cs_prepare_air_field"),
            compilation_options: compute_opts.clone(),
            cache: None,
        });
        let air_update_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_update_air_field"),
            layout: Some(&air_pipeline_layout),
            module: &air_shader,
            entry_point: Some("cs_update_air_field"),
            compilation_options: compute_opts.clone(),
            cache: None,
        });
        let swe_table_reset_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_reset_swe_table"),
                layout: Some(&swe_table_pipeline_layout),
                module: &swe_table_shader,
                entry_point: Some("cs_reset_swe_table"),
                compilation_options: compute_opts.clone(),
                cache: None,
            });
        let swe_table_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_build_swe_spawn_table"),
            layout: Some(&swe_table_pipeline_layout),
            module: &swe_table_shader,
            entry_point: Some("cs_build_swe_spawn_table"),
            compilation_options: compute_opts,
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: alive_indices_buf.as_entire_binding(),
                },
            ],
        });

        let swe_uniforms = GpuSweSplashUniforms::disabled();
        let swe_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_swe_uniforms"),
            contents: bytemuck::bytes_of(&swe_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_swe_vel = [0.0_f32; 4];
        let dummy_swe_vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_dummy_swe_vel"),
            contents: bytemuck::cast_slice(&dummy_swe_vel),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_swe_ground = [0.0_f32; 4];
        let dummy_swe_ground_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_dummy_swe_ground"),
            contents: bytemuck::cast_slice(&dummy_swe_ground),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let swe_spawn_table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_swe_spawn_table"),
            size: SWE_SPAWN_TABLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let swe_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_bg"),
            layout: &swe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_swe_vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy_swe_ground_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: swe_spawn_table_buf.as_entire_binding(),
                },
            ],
        });
        let swe_table_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_table_bg"),
            layout: &swe_table_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_swe_vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy_swe_ground_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: swe_spawn_table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });

        let lip_air_uniforms = GpuLipAirUniforms::new(false, 0, 70);
        let lip_air_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_lip_air_uniforms"),
            contents: bytemuck::bytes_of(&lip_air_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let zero_lips = vec![GpuLipSegment::zeroed(); MAX_FLUID_LIP_SEGMENTS];
        let owned_lip_segments_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_owned_lip_segments"),
            contents: bytemuck::cast_slice(&zero_lips),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let zero_lip_count = [0_u32; 4];
        let owned_lip_count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_owned_lip_count"),
            contents: bytemuck::cast_slice(&zero_lip_count),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let zero_air_storage = vec![[0.0_f32; 4]; AIR_STORAGE_VEC4_LEN];
        let air_field_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_particles_air_storage"),
            contents: bytemuck::cast_slice(&zero_air_storage),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let lip_step_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_lip_step_bg"),
            layout: &lip_step_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: owned_lip_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: owned_lip_count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: air_field_buf.as_entire_binding(),
                },
            ],
        });
        let air_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_air_bg"),
            layout: &air_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: owned_lip_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: owned_lip_count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: air_field_buf.as_entire_binding(),
                },
            ],
        });

        let last_air_water_y = config.water_level_y;
        Self {
            config: FluidParticlesConfig {
                particle_count: count,
                ..config
            },
            niagara_params,
            rock_ledges,
            custom_rock_ledges: false,
            emitter_count,
            step_counter: 0,
            elapsed_time_s: 0.0,
            uniform_buf,
            particle_buf,
            emitter_buf,
            indirect_buf,
            alive_indices_buf,
            has_subgroups,
            reset_indirect_pipeline,
            compute_pipeline,
            compute_pipeline_fast,
            compact_alive_pipeline,
            bind_group,
            swe_bgl,
            swe_table_bgl,
            swe_uniform_buf,
            dummy_swe_vel_buf,
            dummy_swe_ground_buf,
            swe_spawn_table_buf,
            swe_bind_group,
            swe_table_bind_group,
            swe_table_reset_pipeline,
            swe_table_pipeline,
            swe_field_desc: None,
            lip_step_bgl,
            air_bgl,
            lip_air_uniform_buf,
            owned_lip_segments_buf,
            owned_lip_count_buf,
            air_field_buf,
            lip_step_bind_group,
            air_bind_group,
            air_prepare_pipeline,
            air_update_pipeline,
            lip_enabled: false,
            external_lip_segments: false,
            cpu_lip_count: 0,
            air_field_dirty: true,
            last_air_water_y,
            render_pass: None,
        }
    }

    /// Construct a default `24,576`-particle waterfall sheet stream, crest, rock ledges, plunge boil,
    /// surf roller, and wading splash simulation preset.
    #[must_use]
    pub fn new_waterfall_and_surf_preset(device: &wgpu::Device, particle_count: u32) -> Self {
        let config = FluidParticlesConfig {
            particle_count: particle_count.max(1),
            ..FluidParticlesConfig::default()
        };
        let emitters = default_waterfall_and_surf_emitters(config.water_level_y);
        Self::new(device, config, &emitters)
    }

    /// Active mid-fall waterfall rock-ledge collision shelves (`MAX_FLUID_ROCK_LEDGES`).
    #[inline]
    #[must_use]
    pub const fn rock_ledges(&self) -> &[FluidRockLedgeCollider; MAX_FLUID_ROCK_LEDGES] {
        &self.rock_ledges
    }

    /// Builder-style override for explicit mid-fall waterfall rock-ledge colliders (up to `3`).
    #[must_use]
    pub fn with_rock_ledges(mut self, ledges: &[FluidRockLedgeCollider]) -> Self {
        self.set_rock_ledges(ledges);
        self
    }

    /// Override mid-fall waterfall rock-ledge colliders explicitly (disables auto-derivation from
    /// emitters until [`Self::clear_rock_ledges_override`] is called).
    pub fn set_rock_ledges(&mut self, ledges: &[FluidRockLedgeCollider]) {
        self.rock_ledges = [FluidRockLedgeCollider::default(); MAX_FLUID_ROCK_LEDGES];
        for (dst, src) in self.rock_ledges.iter_mut().zip(ledges.iter()) {
            *dst = *src;
        }
        self.custom_rock_ledges = true;
    }

    /// Re-enable automatic rock-ledge collider derivation from `LedgeImpact` / waterfall emitters.
    pub fn clear_rock_ledges_override(&mut self) {
        self.custom_rock_ledges = false;
    }

    /// Mutable handle to the built-in GPU indirect billboard render pass (for binding extracted
    /// Niagara splash/foam textures and pre-particle scene depth views).
    #[inline]
    pub fn render_pass_mut(&mut self) -> Option<&mut FluidParticlesRenderPass> {
        self.render_pass.as_mut()
    }

    /// Couple dead/respawning particles and active rock-bed bounce/entrainment to a live SWE
    /// (`FluidFluxExactGpu`) velocity-state + ground-depth storage buffer pair (`NS_FluxSplashArea` parity).
    ///
    /// When `desc.width == 0 || desc.height == 0`, SWE coupling is safely disabled and the built-in
    /// 1-element dummy storage buffers remain bound.
    pub fn set_swe_field(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vel_state_buf: &wgpu::Buffer,
        ground_cm_buf: &wgpu::Buffer,
        desc: SweSplashFieldDesc,
    ) {
        if desc.width == 0 || desc.height == 0 {
            self.clear_swe_field(device, queue);
            return;
        }
        let uniforms = GpuSweSplashUniforms::from_desc(desc);
        queue.write_buffer(&self.swe_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.swe_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_bg"),
            layout: &self.swe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vel_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ground_cm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.swe_spawn_table_buf.as_entire_binding(),
                },
            ],
        });
        self.swe_table_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_table_bg"),
            layout: &self.swe_table_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vel_state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ground_cm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.swe_spawn_table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.uniform_buf.as_entire_binding(),
                },
            ],
        });
        self.swe_field_desc = Some(desc);
    }

    /// Detach any bound SWE field and revert to the built-in 1-element dummy storage buffers.
    pub fn clear_swe_field(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let uniforms = GpuSweSplashUniforms::disabled();
        queue.write_buffer(&self.swe_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.swe_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_bg"),
            layout: &self.swe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dummy_swe_vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.dummy_swe_ground_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.swe_spawn_table_buf.as_entire_binding(),
                },
            ],
        });
        self.swe_table_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_swe_table_bg"),
            layout: &self.swe_table_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.swe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dummy_swe_vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.dummy_swe_ground_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.swe_spawn_table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.uniform_buf.as_entire_binding(),
                },
            ],
        });
        self.swe_field_desc = None;
    }

    /// Active SWE splash field descriptor, if coupled via [`Self::set_swe_field`].
    #[inline]
    #[must_use]
    pub const fn swe_field_desc(&self) -> Option<SweSplashFieldDesc> {
        self.swe_field_desc
    }

    /// Bind an external directional `Depth32Float` shadow map view, comparison sampler, and
    /// `light_view_proj` matrix onto the built-in billboard render pass (requires
    /// [`Self::init_render_pipeline`] to have been called first).
    pub fn set_shadow_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        light_view_proj: [[f32; 4]; 4],
    ) {
        if let Some(rp) = &mut self.render_pass {
            rp.set_shadow_map(device, queue, shadow_view, shadow_sampler, light_view_proj);
        }
    }

    /// Update the directional `light_view_proj` matrix on the built-in billboard render pass without
    /// rebuilding bind groups.
    pub fn update_shadow_matrix(&mut self, queue: &wgpu::Queue, light_view_proj: [[f32; 4]; 4]) {
        if let Some(rp) = &mut self.render_pass {
            rp.update_shadow_matrix(queue, light_view_proj);
        }
    }

    /// Detach any external shadow map from the built-in billboard render pass.
    pub fn clear_shadow_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(rp) = &mut self.render_pass {
            rp.clear_shadow_map(device, queue);
        }
    }

    /// Active solver configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidParticlesConfig {
        &self.config
    }

    /// Mutable access to simulation parameters (applied on next [`Self::step_gpu`] or upload).
    #[inline]
    pub fn config_mut(&mut self) -> &mut FluidParticlesConfig {
        &mut self.config
    }

    /// Niagara mist lifecycle parameters.
    #[inline]
    #[must_use]
    pub const fn niagara_params(&self) -> &FluidParticlesNiagaraParams {
        &self.niagara_params
    }

    /// Builder-style override for Niagara mist parameters.
    #[inline]
    #[must_use]
    pub const fn with_niagara_params(mut self, params: FluidParticlesNiagaraParams) -> Self {
        self.niagara_params = params;
        self
    }

    /// Update Niagara mist parameters in-place.
    #[inline]
    pub fn set_niagara_params(&mut self, params: FluidParticlesNiagaraParams) {
        self.niagara_params = params;
    }

    /// Number of configured emitters currently active (`<= MAX_FLUID_EMITTERS`).
    #[inline]
    #[must_use]
    pub const fn emitter_count(&self) -> u32 {
        self.emitter_count
    }

    /// Total GPU steps executed since initialization.
    #[inline]
    #[must_use]
    pub const fn step_counter(&self) -> u32 {
        self.step_counter
    }

    /// Simulated elapsed time in seconds.
    #[inline]
    #[must_use]
    pub const fn elapsed_time_s(&self) -> f32 {
        self.elapsed_time_s
    }

    /// GPU particle storage buffer (`particle_count * 64` bytes).
    #[inline]
    #[must_use]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buf
    }

    /// GPU indirect draw arguments buffer (`16` bytes).
    #[inline]
    #[must_use]
    pub fn indirect_args_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buf
    }

    /// GPU compacted alive particle index buffer (`particle_count * 4` bytes).
    #[inline]
    #[must_use]
    pub fn alive_indices_buffer(&self) -> &wgpu::Buffer {
        &self.alive_indices_buf
    }

    /// Initialize (or rebuild on format change) the built-in zero-readback indirect billboard
    /// render pipeline targeting `(color_format, depth_format)`.
    pub fn init_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) {
        let already_matches = self
            .render_pass
            .as_ref()
            .is_some_and(|rp| rp.color_format == color_format && rp.depth_format == depth_format);
        if already_matches {
            return;
        }
        self.render_pass = Some(FluidParticlesRenderPass::new(
            device,
            &self.particle_buf,
            &self.alive_indices_buf,
            color_format,
            depth_format,
        ));
    }

    /// Builder-style initialization of the built-in indirect billboard render pipeline.
    #[must_use]
    pub fn with_render_pipeline(
        mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        self.init_render_pipeline(device, color_format, depth_format);
        self
    }

    /// Returns `true` when the built-in indirect billboard render pipeline is initialized.
    #[inline]
    #[must_use]
    pub const fn has_render_pipeline(&self) -> bool {
        self.render_pass.is_some()
    }

    /// Access the compiled [`FluidParticlesRenderPass`], if initialized via [`Self::init_render_pipeline`].
    #[inline]
    #[must_use]
    pub const fn render_pass(&self) -> Option<&FluidParticlesRenderPass> {
        self.render_pass.as_ref()
    }

    /// Encode a 100% GPU-driven `draw_indirect` billboard render pass (`6` verts × `alive_count`
    /// instances, zero CPU readback) into `render_pass`.
    ///
    /// [`Self::init_render_pipeline`] must have been called for `(color_format, depth_format)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        queue: &wgpu::Queue,
        view_proj: [[f32; 4]; 4],
        camera_right: [f32; 3],
        camera_up: [f32; 3],
        sun_dir: [f32; 3],
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) {
        let Some(rp) = &self.render_pass else {
            return;
        };
        if rp.color_format != color_format || rp.depth_format != depth_format {
            return;
        }
        rp.encode_draw(
            render_pass,
            queue,
            &self.indirect_buf,
            view_proj,
            camera_right,
            camera_up,
            sun_dir,
            self.elapsed_time_s,
            self.config.water_level_y,
        );
    }

    /// Update configured emitters in-place on the GPU with zero buffer reallocations.
    pub fn update_emitters(&mut self, queue: &wgpu::Queue, emitters: &[FluidParticleEmitter]) {
        let clamped = &emitters[..emitters.len().min(MAX_FLUID_EMITTERS)];
        self.emitter_count = clamped.len() as u32;
        if !self.custom_rock_ledges {
            self.rock_ledges = derive_rock_ledges_from_emitters(clamped, self.config.water_level_y);
        }
        if !clamped.is_empty() {
            queue.write_buffer(&self.emitter_buf, 0, bytemuck::cast_slice(clamped));
        }
        self.air_field_dirty = true;
    }

    /// Builder-style binding of an external GPU-populated `GpuLipSegment` storage buffer and
    /// atomic `u32` segment-count buffer (e.g. from `FluidLipExtractorGpu`) for pulsing
    /// Rayleigh–Taylor cluster emission (`0.8–2.5 Hz`) and curtain-driven entrained-air downdraft.
    #[must_use]
    pub fn with_lip_segments_buffer(
        mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        segments_buf: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
    ) -> Self {
        self.set_lip_segments_buffer(device, queue, segments_buf, count_buf);
        self
    }

    /// Bind an external GPU-populated `GpuLipSegment` storage buffer and `u32` segment-count buffer.
    pub fn set_lip_segments_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        segments_buf: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
    ) {
        let prefer_pct = if self.emitter_count == 0 { 100 } else { 72 };
        let lip_u = GpuLipAirUniforms::new(true, u32::MAX, prefer_pct);
        queue.write_buffer(&self.lip_air_uniform_buf, 0, bytemuck::bytes_of(&lip_u));
        self.lip_step_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_lip_step_ext_bg"),
            layout: &self.lip_step_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.air_field_buf.as_entire_binding(),
                },
            ],
        });
        self.air_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_air_ext_bg"),
            layout: &self.air_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.air_field_buf.as_entire_binding(),
                },
            ],
        });
        self.lip_enabled = true;
        self.external_lip_segments = true;
        self.air_field_dirty = true;
    }

    /// Detach any external lip-segment buffers and revert to the internal owned buffers.
    pub fn clear_lip_segments_buffer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.external_lip_segments = false;
        self.lip_enabled = self.cpu_lip_count > 0;
        let prefer_pct = if self.emitter_count == 0 { 100 } else { 72 };
        let lip_u = GpuLipAirUniforms::new(self.lip_enabled, self.cpu_lip_count, prefer_pct);
        queue.write_buffer(&self.lip_air_uniform_buf, 0, bytemuck::bytes_of(&lip_u));
        self.lip_step_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_lip_step_bg"),
            layout: &self.lip_step_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.owned_lip_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.owned_lip_count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.air_field_buf.as_entire_binding(),
                },
            ],
        });
        self.air_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_particles_air_bg"),
            layout: &self.air_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.lip_air_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.owned_lip_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.owned_lip_count_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.air_field_buf.as_entire_binding(),
                },
            ],
        });
        self.air_field_dirty = true;
    }

    /// Upload CPU-extracted [`GpuLipSegment`]s into the internal GPU lip buffer with zero
    /// buffer reallocations, enabling pulsing Rayleigh–Taylor emission & entrained-air downdraft.
    ///
    /// Pass `&[]` to disable lip-segment emission.
    pub fn update_lip_segments(&mut self, queue: &wgpu::Queue, segments: &[GpuLipSegment]) {
        let count = segments.len().min(MAX_FLUID_LIP_SEGMENTS);
        if count > 0 {
            queue.write_buffer(
                &self.owned_lip_segments_buf,
                0,
                bytemuck::cast_slice(&segments[..count]),
            );
        }
        let header = [count as u32, count as u32, 0, 0];
        queue.write_buffer(&self.owned_lip_count_buf, 0, bytemuck::cast_slice(&header));
        self.cpu_lip_count = count as u32;
        self.lip_enabled = count > 0;
        let prefer_pct = if self.emitter_count == 0 { 100 } else { 72 };
        let lip_u = GpuLipAirUniforms::new(self.lip_enabled, count as u32, prefer_pct);
        queue.write_buffer(&self.lip_air_uniform_buf, 0, bytemuck::bytes_of(&lip_u));
        self.air_field_dirty = true;
    }

    /// Number of CPU-uploaded lip segments currently active (`0` when external buffer or disabled).
    #[inline]
    #[must_use]
    pub const fn lip_segment_count(&self) -> u32 {
        self.cpu_lip_count
    }

    /// Coarse `32×32` 2D entrained-air downdraft + radial pool flare storage buffer (`1024 × vec4<f32>`).
    #[inline]
    #[must_use]
    pub fn air_field_buffer(&self) -> &wgpu::Buffer {
        &self.air_field_buf
    }

    /// Read back the `32×32` 2D entrained-air downdraft velocity grid `[flare_vx, v_down_y, flare_vz, mask]`.
    pub fn readback_air_field(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>, RenderHardwareError> {
        let byte_len = u64::from(AIR_FIELD_GRID_DIM * AIR_FIELD_GRID_DIM) * 16;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_air_field_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_air_field_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.air_field_buf, 32, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back the active `32×32` entrained-air grid world XZ bounds `[origin_x, origin_z, size_x, size_z]`.
    pub fn readback_air_bounds(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<[f32; 4], RenderHardwareError> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_air_bounds_staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_air_bounds_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.air_field_buf, 0, &staging, 0, 16);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, 16)?;
        Ok(*bytemuck::from_bytes(&raw))
    }

    /// Upload an explicit particle array to the GPU particle buffer.
    pub fn upload_particles(&self, queue: &wgpu::Queue, particles: &[FluidParticle]) {
        assert_eq!(
            particles.len(),
            self.config.particle_count as usize,
            "particles length ({}) must equal particle_count ({})",
            particles.len(),
            self.config.particle_count
        );
        queue.write_buffer(&self.particle_buf, 0, bytemuck::cast_slice(particles));
    }

    /// Whether this solver uses hardware subgroup/SIMD intrinsics (`wgpu::Features::SUBGROUP`)
    /// for alive-particle compaction instead of the portable workgroup-memory fallback.
    #[inline]
    #[must_use]
    pub const fn uses_subgroups(&self) -> bool {
        self.has_subgroups
    }

    /// Exact persistent GPU VRAM allocated by this [`FluidParticlesGpu`] compute solver in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        (self.uniform_buf.size()
            + self.particle_buf.size()
            + self.emitter_buf.size()
            + self.indirect_buf.size()
            + self.alive_indices_buf.size()
            + self.swe_uniform_buf.size()
            + self.dummy_swe_vel_buf.size()
            + self.dummy_swe_ground_buf.size()
            + self.swe_spawn_table_buf.size()
            + self.lip_air_uniform_buf.size()
            + self.owned_lip_segments_buf.size()
            + self.owned_lip_count_buf.size()
            + self.air_field_buf.size()) as usize
    }

    /// Encode standalone alive-particle index compaction (`cs_compact_alive_particles`) into `encoder`.
    pub fn encode_compact_alive(&self, encoder: &mut wgpu::CommandEncoder) {
        let wg_x = self
            .config
            .particle_count
            .div_ceil(FLUID_PARTICLE_WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_particles_compact_alive_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compact_alive_pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &self.swe_bind_group, &[]);
        pass.set_bind_group(2, &self.lip_step_bind_group, &[]);
        pass.set_pipeline(&self.reset_indirect_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.compact_alive_pipeline);
        pass.dispatch_workgroups(wg_x, 1, 1);
    }

    fn encode_step_into_pass(&mut self, pass: &mut wgpu::ComputePass<'_>) {
        if self.air_field_dirty {
            pass.set_pipeline(&self.air_prepare_pipeline);
            pass.set_bind_group(0, &self.air_bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.air_update_pipeline);
            pass.set_bind_group(0, &self.air_bind_group, &[]);
            let air_wg = AIR_FIELD_GRID_DIM.div_ceil(8);
            pass.dispatch_workgroups(air_wg, air_wg, 1);
            self.air_field_dirty = false;
        }
        if self.swe_field_desc.is_some() {
            pass.set_pipeline(&self.swe_table_reset_pipeline);
            pass.set_bind_group(0, &self.swe_table_bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.swe_table_pipeline);
            pass.set_bind_group(0, &self.swe_table_bind_group, &[]);
            pass.dispatch_workgroups(4, 1, 1);
        }
        let wg_x = self
            .config
            .particle_count
            .div_ceil(FLUID_PARTICLE_WORKGROUP_SIZE);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &self.swe_bind_group, &[]);
        pass.set_bind_group(2, &self.lip_step_bind_group, &[]);
        pass.set_pipeline(&self.reset_indirect_pipeline);
        pass.dispatch_workgroups(1, 1, 1);

        let pipeline = if self.swe_field_desc.is_some() {
            &self.compute_pipeline
        } else {
            &self.compute_pipeline_fast
        };
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(wg_x, 1, 1);
        self.step_counter = self.step_counter.wrapping_add(1);
    }

    /// Encode one `cs_step_fluid_particles` dispatch (and indirect counter reset) inside a single `ComputePass`.
    ///
    /// Callers should write uniforms beforehand via [`Self::upload_uniforms`].
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_particles_step_pass"),
            timestamp_writes: None,
        });
        self.encode_step_into_pass(&mut pass);
    }

    /// Upload current configuration uniforms for timestep `dt`.
    pub fn upload_uniforms(&mut self, queue: &wgpu::Queue, dt: f32) {
        let dt_clamped = dt.clamp(1e-5, 0.1);
        self.elapsed_time_s += dt_clamped;
        if self.external_lip_segments
            || (self.config.water_level_y - self.last_air_water_y).abs() > 1e-4
        {
            self.air_field_dirty = true;
            self.last_air_water_y = self.config.water_level_y;
        }
        let uniforms = self.config.to_gpu_uniforms_with_ledges(
            self.emitter_count,
            self.step_counter,
            dt_clamped,
            self.elapsed_time_s,
            &self.niagara_params,
            &self.rock_ledges,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Execute one GPU compute simulation step of duration `dt` seconds.
    pub fn step_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        self.upload_uniforms(queue, dt);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_step_encoder"),
        });
        self.encode_step(&mut encoder);
        queue.submit(Some(encoder.finish()));
    }

    /// Execute `substeps` consecutive compute steps of `sub_dt` seconds in a single GPU submission
    /// inside one fused `ComputePass` (eliminating Blit/Compute encoder transitions).
    pub fn step_substeps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sub_dt: f32,
        substeps: u32,
    ) {
        if substeps == 0 || sub_dt <= 0.0 || !sub_dt.is_finite() {
            return;
        }
        let dt_clamped = sub_dt.clamp(1e-5, 0.1);
        self.elapsed_time_s += dt_clamped * (substeps as f32);
        if self.external_lip_segments
            || (self.config.water_level_y - self.last_air_water_y).abs() > 1e-4
        {
            self.air_field_dirty = true;
            self.last_air_water_y = self.config.water_level_y;
        }
        let uniforms = self.config.to_gpu_uniforms_with_ledges(
            self.emitter_count,
            self.step_counter,
            dt_clamped,
            self.elapsed_time_s,
            &self.niagara_params,
            &self.rock_ledges,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_substeps_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_particles_substeps_pass"),
                timestamp_writes: None,
            });
            for _ in 0..substeps {
                self.encode_step_into_pass(&mut pass);
            }
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Read back all [`FluidParticle`] records from GPU memory to CPU.
    pub fn readback_particles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<FluidParticle>, RenderHardwareError> {
        let byte_len = self.particle_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.particle_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back the GPU [`GpuFluidIndirectArgs`] counter populated by the last compute pass.
    pub fn readback_indirect_args(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuFluidIndirectArgs, RenderHardwareError> {
        let byte_len = self.indirect_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_indirect_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_indirect_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.indirect_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(*bytemuck::from_bytes(&raw[..std::mem::size_of::<GpuFluidIndirectArgs>()]))
    }

    /// Read back particles and compute aggregate [`FluidParticlesStats`].
    pub fn readback_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FluidParticlesStats, RenderHardwareError> {
        let particles = self.readback_particles(device, queue)?;
        Ok(FluidParticlesStats::from_particles(&particles))
    }
}

// ============================================================================
// 6. Live Metal `wgpu 30` Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::WgpuRenderDevice;

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127_u32 - 15 + 1;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (e << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | (0xFF << 23) | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    fn readback_rgba16f_pixels(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 4]> {
        let bytes_per_pixel = 8_u32;
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let byte_len = (padded_row as usize) * (height as usize);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_particles_hdr_readback"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_hdr_copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len).expect("HDR texture readback");
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
        for y in 0..(height as usize) {
            let row = y * (padded_row as usize);
            for x in 0..(width as usize) {
                let off = row + x * 8;
                let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                let a = f16_to_f32(u16::from_le_bytes([raw[off + 6], raw[off + 7]]));
                pixels.push([r, g, b, a]);
            }
        }
        pixels
    }

    #[test]
    fn fluid_particle_struct_is_64_bytes_and_aligned() {
        assert_eq!(std::mem::size_of::<FluidParticle>(), 64);
        assert_eq!(std::mem::size_of::<FluidParticleEmitter>(), 80);
        assert_eq!(std::mem::size_of::<GpuFluidParticlesUniforms>(), 176);
        assert_eq!(std::mem::size_of::<GpuFluidIndirectArgs>(), 16);
        assert_eq!(std::mem::size_of::<GpuFluidRenderUniforms>(), 112);

        let p = FluidParticle::new(
            [1.0, 2.0, 3.0],
            [0.5, -2.0, 0.25],
            0.18,
            [0.9, 0.96, 1.0, 0.55],
            FluidParticleKind::WaterfallMist,
            2,
            12345,
            2.5,
        );
        assert_eq!(p.kind(), FluidParticleKind::WaterfallMist);
        assert_eq!(p.emitter_index(), 2);
        assert_eq!(p.seed(), 12345);
        assert!(p.is_alive());
        assert!(!p.has_impacted_water());
        assert!(!p.has_impacted_ledge());
        assert!((p.max_lifetime_s() - 2.5).abs() < 0.002);
        assert!(p.is_finite());
    }

    static METAL_GPU_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn fluid_particles_wgsl_validates_on_metal() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for FluidParticles WGSL validation");
            }
            return;
        };

        let no_zero_init = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_particles_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_GPU_WGSL.into()),
        });
        for entry in [
            "cs_reset_fluid_indirect",
            "cs_step_fluid_particles",
            "cs_step_fluid_particles_fast",
            "cs_compact_alive_particles",
        ] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &sm,
                entry_point: Some(entry),
                compilation_options: no_zero_init.clone(),
                cache: None,
            });
        }
        if device.features().contains(wgpu::Features::SUBGROUP) {
            let sg_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("validate_fluid_particles_subgroup_wgsl"),
                source: wgpu::ShaderSource::Wgsl(FLUID_PARTICLES_SUBGROUP_WGSL.into()),
            });
            for entry in [
                "cs_reset_fluid_indirect",
                "cs_step_fluid_particles",
                "cs_step_fluid_particles_fast",
                "cs_compact_alive_particles",
            ] {
                let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &sg_sm,
                    entry_point: Some(entry),
                    compilation_options: no_zero_init.clone(),
                    cache: None,
                });
            }
        }
        let air_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_air_field_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_AIR_FIELD_WGSL.into()),
        });
        for entry in ["cs_prepare_air_field", "cs_update_air_field"] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &air_sm,
                entry_point: Some(entry),
                compilation_options: no_zero_init.clone(),
                cache: None,
            });
        }
        let swe_tbl_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_swe_spawn_table_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SWE_SPAWN_TABLE_WGSL.into()),
        });
        for entry in ["cs_reset_swe_table", "cs_build_swe_spawn_table"] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &swe_tbl_sm,
                entry_point: Some(entry),
                compilation_options: no_zero_init.clone(),
                cache: None,
            });
        }
        let solver = FluidParticlesGpu::new_waterfall_and_surf_preset(device, 64)
            .with_render_pipeline(
                device,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Depth32Float,
            );
        assert!(solver.has_render_pipeline());
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "FLUID_PARTICLES_GPU_WGSL / FLUID_PARTICLES_RENDER_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_fluid_particles_24576_step_and_boil() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute 24,576 fluid particles Metal compute test");
            }
            return;
        };

        let mut solver =
            FluidParticlesGpu::new_waterfall_and_surf_preset(device, DEFAULT_FLUID_PARTICLE_COUNT);
        let initial_stats = solver
            .readback_stats(device, queue)
            .expect("initial particle readback must succeed");
        assert_eq!(initial_stats.total_count, 24_576);
        assert_eq!(initial_stats.alive_count, 24_576);
        assert!(initial_stats.all_finite);
        assert!(initial_stats.waterfall_stream_count > 3_000);
        assert!(initial_stats.waterfall_mist_count > 500);
        assert!(initial_stats.plunge_spray_count > 500);
        assert!(initial_stats.surf_foam_count > 500);
        assert!(initial_stats.wade_splash_count > 500);

        // Warm up Metal pipeline once before measuring per-step timing.
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal warmup poll must succeed");

        // Measure 60 steps (1.0 s of simulation) encoded in GPU frames on Metal.
        let steps = 60_u32;
        let dt = 1.0 / 60.0;
        let t_start = Instant::now();
        solver.step_substeps(device, queue, dt, steps);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal 60-step poll must succeed");
        let batched_ms_per_step = (t_start.elapsed().as_secs_f64() * 1000.0) / f64::from(steps);

        // Also benchmark individual per-frame step submissions.
        let frame_steps = 20_u32;
        let t_frame = Instant::now();
        for _ in 0..frame_steps {
            solver.step_gpu(device, queue, dt);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal per-frame poll must succeed");
        let per_frame_ms = (t_frame.elapsed().as_secs_f64() * 1000.0) / f64::from(frame_steps);

        let after_stats = solver
            .readback_stats(device, queue)
            .expect("post-step particle readback must succeed");
        let indirect = solver
            .readback_indirect_args(device, queue)
            .expect("indirect args readback must succeed");

        println!(
            "FluidParticlesGpu 24576 Metal compute: batched={batched_ms_per_step:.4} ms/step, per_frame={per_frame_ms:.4} ms/frame | mist_size: {:.3} -> {:.3} m (max {:.3} m) | mist_spread: {:.3} -> {:.3} m | impacted_ledge={}, impacted_water={}",
            initial_stats.mean_mist_size_m,
            after_stats.mean_mist_size_m,
            after_stats.max_mist_size_m,
            initial_stats.mist_radial_spread_m,
            after_stats.mist_radial_spread_m,
            after_stats.impacted_ledge_count,
            after_stats.impacted_water_count
        );

        assert!(
            after_stats.all_finite,
            "all 24,576 particles must remain strictly finite after stepping"
        );
        assert_eq!(after_stats.alive_count, 24_576);
        assert_eq!(indirect.instance_count, 24_576);
        assert_eq!(indirect.vertex_count, 6);
        assert!(
            batched_ms_per_step < 0.5 && per_frame_ms < 0.5,
            "24,576-particle Metal GPU step must stay under 0.5 ms/frame (batched={batched_ms_per_step:.4} ms, per_frame={per_frame_ms:.4} ms)"
        );
        assert!(
            after_stats.mean_mist_size_m > initial_stats.mean_mist_size_m + 0.15,
            "mist particle sizes must expand positively during billowing/boil: before={}, after={}",
            initial_stats.mean_mist_size_m,
            after_stats.mean_mist_size_m
        );
        assert!(
            after_stats.mist_radial_spread_m > initial_stats.mist_radial_spread_m + 0.25,
            "mist plume radial spread must expand positively: before={}, after={}",
            initial_stats.mist_radial_spread_m,
            after_stats.mist_radial_spread_m
        );
        assert!(
            after_stats.impacted_water_count > 500,
            "ballistic waterfall/plunge/surf droplets must impact water surface and trigger radial bounce/mist eruption, got {}",
            after_stats.impacted_water_count
        );
        assert!(
            after_stats.impacted_ledge_count > 200,
            "falling waterfall parcels must collide with mid-fall rock ledges and deflect/shatter, got {}",
            after_stats.impacted_ledge_count
        );
    }

    #[test]
    fn live_metal_fluid_particles_rock_ledge_deflection_and_plunge_eruption() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute rock-ledge collision & plunge eruption test");
            }
            return;
        };

        let config = FluidParticlesConfig {
            particle_count: 4_096,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let emitters = [FluidParticleEmitter::waterfall_sheet_stream(
            [0.0, 18.0, 0.0],
            [3.2, 0.0, 0.0],
            [0.0, -0.42, 0.90],
            2.0,
            12.0,
            0.45,
        )];
        let ledges = [
            FluidRockLedgeCollider::new([0.0, 11.0, 3.0], 1.6, [0.0, 0.45, 0.89], 3.5),
            FluidRockLedgeCollider::new([0.0, 5.2, 5.8], 1.8, [0.0, 0.42, 0.90], 3.8),
        ];

        let mut solver = FluidParticlesGpu::new(device, config, &emitters).with_rock_ledges(&ledges);
        let init_stats = solver
            .readback_stats(device, queue)
            .expect("initial readback must succeed");
        assert!(init_stats.waterfall_stream_count > 2_500);
        let init_mist = init_stats.waterfall_mist_count;

        // Run 150 steps (2.5 s) so falling streams hit both rock ledges and slam into y=0.
        solver.step_substeps(device, queue, 1.0 / 60.0, 150);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");

        let after_stats = solver
            .readback_stats(device, queue)
            .expect("post-step readback must succeed");

        println!(
            "Rock-ledge + plunge eruption (4096 WaterfallSheetStream): impacted_ledge={}, impacted_water={}, mist_count: {} -> {}, mist_mean={:.3} m",
            after_stats.impacted_ledge_count,
            after_stats.impacted_water_count,
            init_mist,
            after_stats.waterfall_mist_count,
            after_stats.mean_mist_size_m
        );

        assert!(after_stats.all_finite);
        assert!(
            after_stats.impacted_ledge_count > 150,
            "falling WaterfallSheetStream parcels must collide with mid-fall rock ledges, got {}",
            after_stats.impacted_ledge_count
        );
        assert!(
            after_stats.impacted_water_count > 400,
            "falling waterfall parcels must reach and slam into water_level_y, got {}",
            after_stats.impacted_water_count
        );
        assert!(
            after_stats.waterfall_mist_count > init_mist + 300,
            "rock-ledge shatter and plunge-pool slam must spawn billowing WaterfallMist clouds (before={}, after={})",
            init_mist,
            after_stats.waterfall_mist_count
        );
        assert!(
            after_stats.mean_mist_size_m >= 1.1,
            "erupted WaterfallMist must grow into >=1.1 m volumetric clouds, got {:.3} m",
            after_stats.mean_mist_size_m
        );
    }

    #[test]
    fn live_metal_fluid_particles_deterministic_respawn_and_bounce() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute deterministic respawn test");
            }
            return;
        };

        let config = FluidParticlesConfig {
            particle_count: 512,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let emitters = [FluidParticleEmitter::waterfall_crest(
            [0.0, 6.0, 0.0],
            [0.0, 0.0, 1.5],
            [0.5, -0.86, 0.0],
            4.0,
            0.25,
            0.40,
        )];

        let mut solver_a = FluidParticlesGpu::new(device, config, &emitters);
        let mut solver_b = FluidParticlesGpu::new(device, config, &emitters);

        // Run past maximum particle lifetime (2.8 s) to trigger multiple full deterministic respawn cycles.
        for _ in 0..180 {
            solver_a.step_gpu(device, queue, 1.0 / 60.0);
            solver_b.step_gpu(device, queue, 1.0 / 60.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");

        let particles_a = solver_a
            .readback_particles(device, queue)
            .expect("solver_a readback must succeed");
        let particles_b = solver_b
            .readback_particles(device, queue)
            .expect("solver_b readback must succeed");

        assert_eq!(
            particles_a, particles_b,
            "identical GPU inputs and emitters must produce bit-identical deterministic respawns"
        );
        assert!(
            particles_a.iter().all(|p| p.is_finite() && p.is_alive() && p.pos_age[1] >= 0.0),
            "respawned particles must stay alive, finite, and clamped at/above plunge-pool water level"
        );
    }

    #[test]
    fn live_metal_fluid_particles_indirect_billboard_draw_renders_to_hdr() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute indirect billboard HDR render test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let mut solver =
            FluidParticlesGpu::new_waterfall_and_surf_preset(device, DEFAULT_FLUID_PARTICLE_COUNT);
        solver.init_render_pipeline(device, color_format, depth_format);
        assert!(solver.has_render_pipeline());

        // Advance 20 frames so mist expands, droplets fall/bounce, and all 4 particle kinds are live.
        solver.step_substeps(device, queue, 1.0 / 60.0, 20);

        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_hdr_target"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_particles_depth_target"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let mut cam = crate::PerspectiveCamera3D::new(
            bevy_math::Vec3::new(9.0, 7.5, 19.0),
            60.0,
            1.0,
        );
        cam.look_at(bevy_math::Vec3::new(-7.0, 4.0, -7.0), bevy_math::Vec3::Y);
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let cam_right = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cam_up = (cam.rotation * bevy_math::Vec3::Y).to_array();
        // Low sun behind the waterfall triggers backlit mist forward-scattering + droplet specular glints.
        let sun_dir = [-0.45, 0.32, -0.83];

        // Single-encoder compute step -> zero-readback draw_indirect into Rgba16Float + Depth32Float.
        solver.upload_uniforms(queue, 1.0 / 60.0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_compute_plus_indirect_hdr_encoder"),
        });
        solver.encode_step(&mut encoder);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_particles_hdr_indirect_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            solver.encode_draw(
                &mut rpass,
                queue,
                view_proj,
                cam_right,
                cam_up,
                sun_dir,
                color_format,
                depth_format,
            );
        }
        queue.submit(Some(encoder.finish()));

        let pixels = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
        let mut lit_pixels = 0_usize;
        let mut max_channel = 0.0_f32;
        let mut total_energy = 0.0_f64;
        for px in &pixels {
            assert!(
                px.iter().all(|c| c.is_finite()),
                "Rgba16Float HDR particle pixel must remain finite: {px:?}"
            );
            let lum = px[0].max(px[1]).max(px[2]);
            if lum > 0.01 {
                lit_pixels += 1;
            }
            max_channel = max_channel.max(lum);
            total_energy += f64::from(px[0] + px[1] + px[2]);
        }

        // Verify Depth32Float LessEqual occlusion: clearing depth to 0.0 represents an opaque cliff
        // rock right at the near plane, so all particles behind it must be cleanly depth-rejected.
        let mut occ_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_particles_depth_occlusion_encoder"),
        });
        {
            let mut rpass = occ_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_particles_depth_occluded_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            solver.encode_draw(
                &mut rpass,
                queue,
                view_proj,
                cam_right,
                cam_up,
                sun_dir,
                color_format,
                depth_format,
            );
        }
        queue.submit(Some(occ_encoder.finish()));

        let occluded_pixels = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
        let occluded_lit = occluded_pixels
            .iter()
            .filter(|px| px[0].max(px[1]).max(px[2]) > 1e-4)
            .count();

        let validation_err = pollster::block_on(scope.pop());
        println!(
            "FluidParticlesGpu 24576 Metal indirect HDR billboard draw ({width}x{height} Rgba16Float): lit_pixels={lit_pixels}/{}, max_hdr_channel={max_channel:.3}, total_energy={total_energy:.2}, occluded_lit={occluded_lit}",
            pixels.len()
        );

        assert!(
            validation_err.is_none(),
            "Metal indirect billboard draw must emit zero validation errors: {validation_err:?}"
        );
        assert!(
            lit_pixels > 250,
            "24,576 live GPU particles must illuminate >250 HDR pixels via draw_indirect, got {lit_pixels}"
        );
        assert!(
            max_channel > 0.25,
            "HDR particle radiance must show substantial sunlit scattering/glint (>0.25), got {max_channel:.4}"
        );
        assert_eq!(
            occluded_lit, 0,
            "Depth32Float LessEqual test must reject all particles behind opaque cliff depth=0.0, got {occluded_lit} lit pixels"
        );

        // Verify steady-state PlungePoolBoil mist billowing height variance (0.5..9.0 m) &
        // individual particle translucent alpha caps even under heavy drag / weak updraft config.
        let boil_cfg = FluidParticlesConfig {
            particle_count: 1_024,
            water_level_y: 0.0,
            wind_velocity: [0.02, 0.0, 0.28],
            curl_frequency: 0.55,
            curl_amplitude: 2.2,
            mist_drag: 3.4,
            mist_growth_rate: 0.16,
            mist_updraft: 0.22,
            ..FluidParticlesConfig::default()
        };
        let boil_emitters = [FluidParticleEmitter::plunge_pool_boil([0.0, 0.15, -6.0], 2.7, 2.5, 1.0)];
        let mut mist_solver = FluidParticlesGpu::new(device, boil_cfg, &boil_emitters)
            .with_niagara_params(FluidParticlesNiagaraParams {
                mist_max_radius_m: 0.90,
            })
            .with_render_pipeline(device, color_format, depth_format);
        mist_solver.step_substeps(device, queue, 1.0 / 60.0, 180);
        let mist_particles = mist_solver
            .readback_particles(device, queue)
            .expect("mist particles readback must succeed");
        let (mut low_band, mut mid_band, mut high_band) = (0_usize, 0_usize, 0_usize);
        let mut max_mist_y = 0.0_f32;
        let mut max_mist_a = 0.0_f32;
        for p in &mist_particles {
            if p.is_alive() && p.kind() == FluidParticleKind::WaterfallMist {
                assert!(
                    p.alpha() <= 0.72,
                    "WaterfallMist particle alpha must stay in un-crushed UE5 range <= 0.72, got {}",
                    p.alpha()
                );
                max_mist_a = max_mist_a.max(p.alpha());
                let h = p.position()[1];
                max_mist_y = max_mist_y.max(h);
                if (0.3..2.0).contains(&h) {
                    low_band += 1;
                } else if (2.0..4.5).contains(&h) {
                    mid_band += 1;
                } else if h >= 4.5 && h <= 11.0 {
                    high_band += 1;
                }
            }
        }
        assert!(
            max_mist_a > 0.20,
            "WaterfallMist particle alpha must NOT be crushed <= 0.20, got max={max_mist_a:.3}"
        );
        assert!(
            low_band > 40 && mid_band > 60 && high_band > 25 && (4.5..=10.5).contains(&max_mist_y),
            "PlungePoolBoil mist must billow across layered heights (0.5..9.0 m) instead of flattening onto a bar: low={low_band}, mid={mid_band}, high={high_band}, max_y={max_mist_y:.2}"
        );

        // Helper rendering an isolated particle layer into clear-transparent Rgba16Float HDR.
        // Returns (lit_pixels, mean_lum, max_channel, mean_alpha, max_alpha).
        let render_isolated_hdr = |layer_solver: &mut FluidParticlesGpu,
                                   cam_pos: bevy_math::Vec3,
                                   look_target: bevy_math::Vec3|
         -> (usize, f32, f32, f32, f32) {
            let mut layer_cam = crate::PerspectiveCamera3D::new(cam_pos, 60.0, 1.0);
            layer_cam.look_at(look_target, bevy_math::Vec3::Y);
            let vp = layer_cam.view_projection_matrix().to_cols_array_2d();
            let cr = (layer_cam.rotation * bevy_math::Vec3::X).to_array();
            let cu = (layer_cam.rotation * bevy_math::Vec3::Y).to_array();
            layer_solver.upload_uniforms(queue, 1.0 / 60.0);
            let mut enc = device.create_command_encoder(&Default::default());
            layer_solver.encode_step(&mut enc);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fluid_particles_isolated_hdr_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                layer_solver.encode_draw(
                    &mut rp,
                    queue,
                    vp,
                    cr,
                    cu,
                    sun_dir,
                    color_format,
                    depth_format,
                );
            }
            queue.submit(Some(enc.finish()));
            let out_px = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
            let mut count = 0_usize;
            let mut lum_sum = 0.0_f64;
            let mut alpha_sum = 0.0_f64;
            let mut max_c = 0.0_f32;
            let mut max_a = 0.0_f32;
            for px in &out_px {
                let lum = px[0].max(px[1]).max(px[2]);
                if lum > 0.004 || px[3] > 0.004 {
                    count += 1;
                    lum_sum += f64::from(lum);
                    alpha_sum += f64::from(px[3]);
                    max_c = max_c.max(lum);
                    max_a = max_a.max(px[3]);
                }
            }
            let mean_lum = if count > 0 { (lum_sum / count as f64) as f32 } else { 0.0 };
            let mean_a = if count > 0 { (alpha_sum / count as f64) as f32 } else { 0.0 };
            (count, mean_lum, max_c, mean_a, max_a)
        };

        let (mist_lit_px, mist_mean_lum, mist_max_c, mist_mean_a, mist_max_a) = render_isolated_hdr(
            &mut mist_solver,
            bevy_math::Vec3::new(0.0, 4.0, 8.0),
            bevy_math::Vec3::new(0.0, 3.0, -6.0),
        );
        assert!(
            mist_lit_px > 200
                && (0.015..=0.55).contains(&mist_mean_lum)
                && mist_max_c > 0.04
                && mist_max_c < 1.35
                && mist_mean_a <= 0.45
                && mist_max_a <= 0.99,
            "HDR mist must render soft translucent vapor letting rock/water show through: px={mist_lit_px}, mean_lum={mist_mean_lum:.3}, max_c={mist_max_c:.3}, mean_a={mist_mean_a:.3}, max_a={mist_max_a:.3}"
        );

        let spray_cfg = FluidParticlesConfig {
            particle_count: 1_024,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let spray_emitters = [FluidParticleEmitter::waterfall_sheet_stream(
            [0.0, 14.0, -6.0],
            [2.4, 0.0, 0.0],
            [0.0, -0.35, 0.93],
            2.5,
            8.0,
            0.35,
        )];
        let mut spray_solver = FluidParticlesGpu::new(device, spray_cfg, &spray_emitters)
            .with_render_pipeline(device, color_format, depth_format);
        spray_solver.step_substeps(device, queue, 1.0 / 60.0, 60);
        let spray_particles = spray_solver
            .readback_particles(device, queue)
            .expect("spray readback must succeed");
        for p in &spray_particles {
            if p.is_alive()
                && matches!(
                    p.kind(),
                    FluidParticleKind::WaterfallStream
                        | FluidParticleKind::PlungeSpray
                        | FluidParticleKind::WadeSplash
                )
            {
                assert!(
                    p.alpha() <= 0.48,
                    "spray/stream particle alpha must stay <= 0.48, got {}",
                    p.alpha()
                );
            }
        }
        let (spray_lit_px, spray_mean_lum, spray_max_c, spray_mean_a, spray_max_a) = render_isolated_hdr(
            &mut spray_solver,
            bevy_math::Vec3::new(0.0, 6.0, 10.0),
            bevy_math::Vec3::new(0.0, 6.0, -4.0),
        );
        assert!(
            spray_lit_px > 200
                && (0.02..=0.75).contains(&spray_mean_lum)
                && spray_max_c > 0.08
                && spray_max_c < 2.20
                && spray_mean_a <= 0.72
                && spray_max_a <= 1.0,
            "HDR spray veils must render silky translucent aerated sheets without confetti spikes: px={spray_lit_px}, mean_lum={spray_mean_lum:.3}, max_c={spray_max_c:.3}, mean_a={spray_mean_a:.3}, max_a={spray_max_a:.3}"
        );
        let mist_indirect = mist_solver
            .readback_indirect_args(device, queue)
            .expect("mist indirect args readback must succeed");
        assert_eq!(mist_indirect.instance_count, 1_024);
        let spray_indirect = spray_solver
            .readback_indirect_args(device, queue)
            .expect("spray indirect args readback must succeed");
        assert_eq!(spray_indirect.instance_count, 1_024);
        println!(
            "Translucent HDR checks: mist(px={mist_lit_px}, mean={mist_mean_lum:.3}, max={mist_max_c:.3}, mean_a={mist_mean_a:.3}, max_a={mist_max_a:.3}, bands={low_band}/{mid_band}/{high_band}, max_y={max_mist_y:.2}m) | spray(px={spray_lit_px}, mean={spray_mean_lum:.3}, max={spray_max_c:.3}, mean_a={spray_mean_a:.3}, max_a={spray_max_a:.3})"
        );
    }

    #[test]
    fn live_metal_swe_coupled_cliff_lip_spawning() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute SWE-coupled cliff-lip spawning test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let w = 64_u32;
        let h = 32_u32;
        let cell_count = (w * h) as usize;
        let mut ground_cm = vec![0.0_f32; cell_count];
        let mut vel_state = vec![[0.0_f32; 4]; cell_count];

        // Synthetic 64x32 cliff drop:
        // - ix in 0..24: flat upper plateau (ground_cm = 0), mostly dry + slow flat trickle (must NOT spawn)
        // - ix in 24..32: steep cliff drop (ground_cm ramps 0 -> 1600 cm = 16 m drop over 4 m => slope ~4.0),
        //   wet ONLY in channel rows iy in 10..22 (h_cm = 18.0, vx = 4.5, foam = 0.5), dry outside
        // - ix in 32..64: flat lower dry shelf (ground_cm = 1600, h_cm = 0)
        for iy in 0..h {
            for ix in 0..w {
                let ic = (iy * w + ix) as usize;
                let g = if ix < 24 {
                    0.0
                } else if ix < 32 {
                    ((ix - 24) as f32 / 8.0) * 1600.0
                } else {
                    1600.0
                };
                ground_cm[ic] = g;

                if (24..32).contains(&ix) && (10..22).contains(&iy) {
                    vel_state[ic] = [4.5, 0.0, 18.0, 0.5];
                } else if ix < 22 && (12..20).contains(&iy) {
                    // Slow flat wet approach (slope == 0, speed == 0.4 < speed_threshold) -> must NOT spawn
                    vel_state[ic] = [0.4, 0.0, 10.0, 0.0];
                } else {
                    vel_state[ic] = [0.0, 0.0, 0.0, 0.0];
                }
            }
        }

        let vel_state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_swe_vel_state"),
            contents: bytemuck::cast_slice(&vel_state),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let ground_cm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_swe_ground_cm"),
            contents: bytemuck::cast_slice(&ground_cm),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let particle_count = 1_024_u32;
        let cfg = FluidParticlesConfig {
            particle_count,
            water_level_y: 0.0,
            respawn_enabled: true,
            ..FluidParticlesConfig::default()
        };
        // No static emitters: ALL respawns must originate exclusively from the live SWE cliff field.
        let mut solver = FluidParticlesGpu::new(device, cfg, &[]);
        let dead_pool: Vec<FluidParticle> = (0..particle_count)
            .map(|i| FluidParticle {
                pos_age: [0.0, 0.0, 0.0, 0.0],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, i.wrapping_mul(2_654_435_761) ^ 0x9E37_79B9, 0],
            })
            .collect();
        solver.upload_particles(queue, &dead_pool);

        let desc_std = SweSplashFieldDesc {
            width: w,
            height: h,
            origin_xz: [0.0, 0.0],
            size_xz: [32.0, 16.0], // x in [-16, +16], z in [-8, +8]; cliff ix 24..32 => x in [-4, 0], iy 10..22 => z in [-3, +3]
            top_y_m: 20.0,
            u_along_neg_z: false,
            slope_threshold: 0.35,
            speed_threshold: 2.5,
        };
        solver.set_swe_field(device, queue, &vel_state_buf, &ground_cm_buf, desc_std);
        assert_eq!(solver.swe_field_desc(), Some(desc_std));

        // Step 1 frame so dead particles sample candidate SWE cells and respawn on the steep wet cliff.
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal SWE respawn poll must succeed");

        let spawned = solver
            .readback_particles(device, queue)
            .expect("SWE particle readback must succeed");
        let indirect = solver
            .readback_indirect_args(device, queue)
            .expect("SWE indirect args readback must succeed");

        let mut alive_count = 0_usize;
        let mut on_cliff_band = 0_usize;
        let mut on_dry_cells = 0_usize;
        let mut vx_sum = 0.0_f64;
        for p in &spawned {
            assert!(p.is_finite(), "SWE-respawned particle must stay strictly finite: {p:?}");
            if !p.is_alive() {
                continue;
            }
            alive_count += 1;
            let [x, y, z] = p.position();
            let [vx, vy, vz] = p.velocity();
            assert!(
                vx.is_finite() && vy.is_finite() && vz.is_finite(),
                "SWE-respawned particle velocity must be finite"
            );
            vx_sum += f64::from(vx);
            // Wet cliff drop spans ix 24..32 -> x in [-4.0, 0.0], iy 10..22 -> z in [-3.0, +3.0], y in [4.0, 20.5].
            if (-4.05..=0.05).contains(&x) && (-3.05..=3.05).contains(&z) && (3.8..=21.0).contains(&y)
            {
                on_cliff_band += 1;
            } else {
                on_dry_cells += 1;
            }
        }
        let mean_vx = if alive_count > 0 {
            (vx_sum / alive_count as f64) as f32
        } else {
            0.0
        };
        assert_eq!(indirect.instance_count as usize, alive_count);
        assert!(
            alive_count > 750,
            "SWE cliff-lip field should respawn >750/1024 particles on first step, got {alive_count}"
        );
        assert_eq!(
            on_dry_cells, 0,
            "ZERO particles may spawn on dry or flat-slow cells (got {on_dry_cells} off-cliff out of {alive_count})"
        );
        assert_eq!(on_cliff_band, alive_count);
        assert!(
            mean_vx > 2.5,
            "SWE-spawned cliff particles must inherit positive downhill/flow +X velocity, got mean_vx={mean_vx:.3}"
        );

        // Step 30 more frames to verify active SWE entrainment + rock-bed bounce stays strictly finite.
        solver.step_substeps(device, queue, 1.0 / 60.0, 30);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal SWE multi-step poll must succeed");
        let stepped = solver
            .readback_particles(device, queue)
            .expect("post-step SWE readback must succeed");
        assert!(
            stepped.iter().all(|p| p.is_finite()),
            "all SWE-coupled particles must remain finite across 30 active physics steps"
        );

        // Also verify UE 5.9 FluxWaterfallMap orientation (`u_along_neg_z == true`):
        // fp_x = origin_x + (v - 0.5) * size_x, fp_z = origin_z + (0.5 - u) * size_z.
        // Here ix in 24..32 => u in [0.375, 0.5] => 0.5 - u in [0.0, 0.125] => fp_z in [10.0, 14.0] (with origin_z=10, size_z=32),
        // iy in 10..22 => v in [0.3125, 0.6875] => v - 0.5 in [-0.1875, +0.1875] => fp_x in [2.0, 8.0] (with origin_x=5, size_x=16).
        let desc_ue = SweSplashFieldDesc {
            width: w,
            height: h,
            origin_xz: [5.0, 10.0],
            size_xz: [16.0, 32.0],
            top_y_m: 20.0,
            u_along_neg_z: true,
            slope_threshold: 0.35,
            speed_threshold: 2.5,
        };
        solver.upload_particles(queue, &dead_pool);
        solver.set_swe_field(device, queue, &vel_state_buf, &ground_cm_buf, desc_ue);
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal SWE u_along_neg_z poll must succeed");
        let spawned_ue = solver
            .readback_particles(device, queue)
            .expect("UE-oriented SWE readback must succeed");
        let mut ue_alive = 0_usize;
        let mut vz_sum = 0.0_f64;
        for p in &spawned_ue {
            assert!(p.is_finite());
            if !p.is_alive() {
                continue;
            }
            ue_alive += 1;
            let [x, y, z] = p.position();
            let [_, _, vz] = p.velocity();
            vz_sum += f64::from(vz);
            assert!(
                (1.95..=8.05).contains(&x) && (9.95..=14.05).contains(&z) && (3.8..=21.0).contains(&y),
                "u_along_neg_z=true particle must map to fp_x in [2,8], fp_z in [10,14], got [{x:.2}, {y:.2}, {z:.2}]"
            );
        }
        let mean_vz = if ue_alive > 0 {
            (vz_sum / ue_alive as f64) as f32
        } else {
            0.0
        };
        assert!(ue_alive > 750, "u_along_neg_z=true must respawn >750 particles, got {ue_alive}");
        assert!(
            mean_vz < -2.5,
            "u_along_neg_z=true +u flow must launch along -Z, got mean_vz={mean_vz:.3}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "SWE-coupled cliff-lip spawning must emit zero Metal validation errors: {err:?}"
        );
        println!(
            "SWE cliff-lip spawning (64x32): std_alive={alive_count}/1024 (dry={on_dry_cells}, mean_vx={mean_vx:.2} m/s) | ue_neg_z_alive={ue_alive}/1024 (mean_vz={mean_vz:.2} m/s)"
        );
    }

    #[test]
    fn live_metal_shadowed_mist_billboard_draw() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute shadowed mist billboard draw test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;

        let cfg = FluidParticlesConfig {
            particle_count: 1_024,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let emitters = [
            FluidParticleEmitter::plunge_pool_boil([0.0, 0.2, -5.0], 2.5, 3.6, 0.80),
            FluidParticleEmitter::waterfall_sheet_stream(
                [0.0, 10.0, -6.0],
                [2.2, 0.0, 0.0],
                [0.0, -0.85, 0.52],
                2.5,
                8.0,
                0.35,
            ),
        ];
        let mut solver = FluidParticlesGpu::new(device, cfg, &emitters)
            .with_render_pipeline(device, color_format, depth_format);
        solver.step_substeps(device, queue, 1.0 / 60.0, 35);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal particle warmup poll must succeed");

        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_shadowed_mist_hdr"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_shadowed_mist_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        // Real 256x256 Depth32Float directional shadow map + comparison sampler.
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_dir_shadow_map"),
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("test_dir_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let sun_dir = [0.25, 0.72, -0.65];
        let sun_vec = bevy_math::Vec3::from_array(sun_dir).normalize();
        let target = bevy_math::Vec3::new(0.0, 4.0, -5.0);
        let light_pos = target + sun_vec * 28.0;
        let f = (target - light_pos).normalize();
        let s = f.cross(bevy_math::Vec3::Y).normalize();
        let u = s.cross(f);
        let light_view = bevy_math::Mat4::from_cols_array_2d(&[
            [s.x, u.x, -f.x, 0.0],
            [s.y, u.y, -f.y, 0.0],
            [s.z, u.z, -f.z, 0.0],
            [-s.dot(light_pos), -u.dot(light_pos), f.dot(light_pos), 1.0],
        ]);
        let half_ext = 18.0_f32;
        let z_near = 1.0_f32;
        let z_far = 80.0_f32;
        let light_proj = bevy_math::Mat4::from_cols_array_2d(&[
            [1.0 / half_ext, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_ext, 0.0, 0.0],
            [0.0, 0.0, -1.0 / (z_far - z_near), 0.0],
            [0.0, 0.0, -z_near / (z_far - z_near), 1.0],
        ]);
        let light_view_proj = (light_proj * light_view).to_cols_array_2d();

        let mut cam = crate::PerspectiveCamera3D::new(
            bevy_math::Vec3::new(0.0, 4.5, 9.0),
            60.0,
            1.0,
        );
        cam.look_at(bevy_math::Vec3::new(0.0, 3.8, -5.0), bevy_math::Vec3::Y);
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let cam_right = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cam_up = (cam.rotation * bevy_math::Vec3::Y).to_array();

        solver.set_shadow_map(device, queue, &shadow_view, &shadow_sampler, light_view_proj);

        let render_with_shadow_depth = |solver: &mut FluidParticlesGpu, shadow_clear: f32| {
            solver.update_shadow_matrix(queue, light_view_proj);
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let _shadow_clear_pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_clear_shadow_map"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &shadow_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(shadow_clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_shadowed_mist_hdr_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                solver.encode_draw(
                    &mut rp,
                    queue,
                    view_proj,
                    cam_right,
                    cam_up,
                    sun_dir,
                    color_format,
                    depth_format,
                );
            }
            queue.submit(Some(enc.finish()));
            let px = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
            let mut count = 0_usize;
            let mut r_sum = 0.0_f64;
            let mut g_sum = 0.0_f64;
            let mut b_sum = 0.0_f64;
            for p in &px {
                assert!(
                    p.iter().all(|c| c.is_finite()),
                    "shadowed HDR mist pixel must remain finite: {p:?}"
                );
                if p[0].max(p[1]).max(p[2]) > 0.005 {
                    count += 1;
                    r_sum += f64::from(p[0]);
                    g_sum += f64::from(p[1]);
                    b_sum += f64::from(p[2]);
                }
            }
            let n = (count.max(1)) as f64;
            ((r_sum / n) as f32, (g_sum / n) as f32, (b_sum / n) as f32, count)
        };

        // Pass A: sunlit (shadow map depth = 1.0 -> fully unoccluded)
        let (lit_r, lit_g, lit_b, lit_count) = render_with_shadow_depth(&mut solver, 1.0);
        // Pass B: deep gorge shadow (shadow map depth = 0.01 -> occluded by cliff wall)
        let (sh_r, sh_g, sh_b, sh_count) = render_with_shadow_depth(&mut solver, 0.01);

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Shadowed mist billboard draw must emit zero Metal validation errors: {err:?}"
        );
        assert!(
            lit_count > 150 && sh_count > 150,
            "both sunlit ({lit_count}) and gorge-shadowed ({sh_count}) mist passes must emit >150 non-zero HDR pixels"
        );
        let lit_luma = 0.2126 * lit_r + 0.7152 * lit_g + 0.0722 * lit_b;
        let sh_luma = 0.2126 * sh_r + 0.7152 * sh_g + 0.0722 * sh_b;
        assert!(
            sh_luma < lit_luma * 0.78,
            "gorge shadow map must visibly darken mist luminance: sunlit={lit_luma:.4}, shadowed={sh_luma:.4}"
        );
        let lit_blue_ratio = lit_b / lit_r.max(1e-4);
        let sh_blue_ratio = sh_b / sh_r.max(1e-4);
        assert!(
            sh_blue_ratio > lit_blue_ratio,
            "gorge-shadowed mist must shift cooler blue-slate than sunlit plumes: sunlit B/R={lit_blue_ratio:.3}, shadowed B/R={sh_blue_ratio:.3}"
        );
        println!(
            "Shadowed mist HDR draw: sunlit=({lit_r:.3},{lit_g:.3},{lit_b:.3}, px={lit_count}, luma={lit_luma:.3}, B/R={lit_blue_ratio:.3}) | shadowed=({sh_r:.3},{sh_g:.3},{sh_b:.3}, px={sh_count}, luma={sh_luma:.3}, B/R={sh_blue_ratio:.3})"
        );
    }

    #[test]
    fn live_metal_three_niagara_visual_modes_splash_drop_flipbook_mist() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute three Niagara visual modes test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_3modes_hdr"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_3modes_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        // Scene depth texture for FadeDistance=1.0m (mist) and DepthFade=saturate(((d)*0.9)^2) (flipbook).
        let scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_3modes_scene_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene_depth_view = scene_depth_tex.create_view(&Default::default());

        // Synthetic 4x2 (256x128) T_Splash_N flipbook (8 frames, each 64x64 with growing splash ring).
        let fb_w = 256_u32;
        let fb_h = 128_u32;
        let mut splash_rgba = vec![0_u8; (fb_w * fb_h * 4) as usize];
        for fy in 0..2_u32 {
            for fx in 0..4_u32 {
                let frame = fy * 4 + fx;
                let ring_r = 0.20 + 0.10 * (frame as f32);
                for py in 0..64_u32 {
                    for px in 0..64_u32 {
                        let gx = fx * 64 + px;
                        let gy = fy * 64 + py;
                        let u = (px as f32 + 0.5) / 64.0 * 2.0 - 1.0;
                        let v = (py as f32 + 0.5) / 64.0 * 2.0 - 1.0;
                        let r = (u * u + v * v).sqrt();
                        let ring = (-((r - ring_r) * 5.0).powi(2)).exp();
                        let core = (-r * r * 5.5).exp() * (1.0 - (frame as f32) * 0.08);
                        let alpha = ((ring * 0.85 + core * 0.65).clamp(0.0, 1.0) * 255.0) as u8;
                        let len = (u * u + v * v + 0.35).sqrt();
                        let nx = ((u / len) * 0.5 + 0.5).clamp(0.0, 1.0);
                        let ny = ((v / len) * 0.5 + 0.5).clamp(0.0, 1.0);
                        let nz = ((0.6 / len) * 0.5 + 0.5).clamp(0.0, 1.0);
                        let off = ((gy * fb_w + gx) * 4) as usize;
                        splash_rgba[off] = (nx * 255.0) as u8;
                        splash_rgba[off + 1] = (ny * 255.0) as u8;
                        splash_rgba[off + 2] = (nz * 255.0) as u8;
                        splash_rgba[off + 3] = alpha;
                    }
                }
            }
        }
        // Synthetic 64x64 T_WaveFoam texture.
        let foam_w = 64_u32;
        let foam_h = 64_u32;
        let mut foam_rgba = vec![0_u8; (foam_w * foam_h * 4) as usize];
        for y in 0..foam_h {
            for x in 0..foam_w {
                let u = x as f32 * 0.25;
                let v = y as f32 * 0.25;
                let val = (0.55 + 0.35 * (u.sin() * v.cos())).clamp(0.0, 1.0);
                let b = (val * 255.0) as u8;
                let off = ((y * foam_w + x) * 4) as usize;
                foam_rgba[off] = b;
                foam_rgba[off + 1] = b;
                foam_rgba[off + 2] = b;
                foam_rgba[off + 3] = 255;
            }
        }

        let mut cam = crate::PerspectiveCamera3D::new(bevy_math::Vec3::new(0.0, 2.0, 10.0), 60.0, 1.0);
        cam.look_at(bevy_math::Vec3::new(0.0, 2.0, 0.0), bevy_math::Vec3::Y);
        let view_proj = cam.view_projection_matrix().to_cols_array_2d();
        let cam_right = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cam_up = (cam.rotation * bevy_math::Vec3::Y).to_array();
        let sun_dir = [0.45, 0.72, -0.52];

        let draw_particles = |solver: &mut FluidParticlesGpu, scene_depth_clear: f32| -> (usize, u32, u32, u32, u32, f32, f32) {
            solver.upload_uniforms(queue, 1.0 / 1000.0);
            let mut enc = device.create_command_encoder(&Default::default());
            solver.encode_step(&mut enc);
            {
                let _dp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_3modes_scene_depth_clear"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &scene_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(scene_depth_clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_3modes_hdr_draw"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                solver.encode_draw(
                    &mut rp,
                    queue,
                    view_proj,
                    cam_right,
                    cam_up,
                    sun_dir,
                    color_format,
                    depth_format,
                );
            }
            queue.submit(Some(enc.finish()));
            let pixels = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (width, 0_u32, height, 0_u32);
            let mut count = 0_usize;
            let mut max_lum = 0.0_f32;
            let mut max_alpha = 0.0_f32;
            for y in 0..height {
                for x in 0..width {
                    let px = pixels[(y * width + x) as usize];
                    assert!(px.iter().all(|c| c.is_finite()));
                    let lum = px[0].max(px[1]).max(px[2]);
                    if lum > 0.008 || px[3] > 0.008 {
                        count += 1;
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                        max_lum = max_lum.max(lum);
                        max_alpha = max_alpha.max(px[3]);
                    }
                }
            }
            (count, min_x, max_x, min_y, max_y, max_lum, max_alpha)
        };

        // 1) PlungeSpray (M_SplashDrop) high-speed falling streak vs slow droplet aspect ratio!
        let mut drop_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 64,
                respawn_enabled: false,
                ..FluidParticlesConfig::default()
            },
            &[],
        )
        .with_render_pipeline(device, color_format, depth_format);
        drop_solver.render_pass_mut().unwrap().set_niagara_textures(
            device,
            queue,
            Some((&splash_rgba, fb_w, fb_h)),
            Some((&foam_rgba, foam_w, foam_h)),
            Some(&scene_depth_view),
        );
        let mut drop_pool = vec![
            FluidParticle {
                pos_age: [0.0, 0.0, 0.0, 0.0],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, 1, 0],
            };
            64
        ];
        // Fast falling 16 m/s PlungeSpray droplet at (0, 2, 0), radius 0.25m, mid-life.
        let mut fast_drop = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, -16.0, 0.0],
            0.25,
            [0.95, 0.98, 1.0, 0.40],
            FluidParticleKind::PlungeSpray,
            0,
            42,
            1.0,
        );
        fast_drop.pos_age[3] = 0.25;
        drop_pool[0] = fast_drop;
        drop_solver.upload_particles(queue, &drop_pool);
        let (fast_px, f_minx, f_maxx, f_miny, f_maxy, fast_lum, fast_max_a) =
            draw_particles(&mut drop_solver, 0.999);
        let fast_w = f_maxx.saturating_sub(f_minx) + 1;
        let fast_h = f_maxy.saturating_sub(f_miny) + 1;
        let aspect = (fast_h as f32) / (fast_w.max(1) as f32);
        let fast_straight_lum = fast_lum / fast_max_a.max(1e-4);
        assert!(
            fast_px > 20 && aspect >= 6.0 && fast_lum > 0.05 && fast_straight_lum > 0.95,
            "16 m/s PlungeSpray must stretch into narrow, tall velocity-aligned water streak (px={fast_px}, w={fast_w}, h={fast_h}, aspect={aspect:.2}, lum={fast_lum:.3}, straight_lum={fast_straight_lum:.3})"
        );

        // 2) CrestSpray / SurfFoam (M_SplashFlipbook) 4x2 animated flipbook & 1.07 -> 3.2 growth + DepthFade!
        let mut early_flip = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, 0.2, 0.0],
            0.25,
            [0.95, 0.98, 1.0, 0.45],
            FluidParticleKind::CrestSpray,
            0,
            77,
            1.0,
        );
        early_flip.pos_age[3] = 0.12;
        drop_pool[0] = early_flip;
        drop_solver.upload_particles(queue, &drop_pool);
        let (early_px, _, _, _, _, _, early_max_a) = draw_particles(&mut drop_solver, 0.999);

        let mut late_flip = early_flip;
        late_flip.pos_age[3] = 0.55;
        drop_pool[0] = late_flip;
        drop_solver.upload_particles(queue, &drop_pool);
        let (late_px, _, _, _, _, _, _) = draw_particles(&mut drop_solver, 0.999);
        assert!(
            early_px > 4 && late_px > early_px * 2 && early_max_a <= 0.35,
            "M_SplashFlipbook ScaleFactor 1.07->3.2 must expand wispy CrestSpray area with soft alpha <= 0.35 (early_px={early_px}, late_px={late_px}, early_max_a={early_max_a:.3})"
        );

        // Test DepthFade when scene depth is very close to particle clip depth (~0.9855 at z=10m).
        // Perspective depth at 10.0 m with near=0.15, far=2500: z_ndc = (2500/2499.85)*(1 - 0.15/10) = 0.98506.
        // Putting scene_depth slightly behind particle (e.g. +0.25 m at 10.25 m => z_ndc = 0.98542) must fade!
        let (_, _, _, _, _, _, close_depth_a) = draw_particles(&mut drop_solver, 0.98542);
        assert!(
            close_depth_a < early_max_a * 0.65,
            "M_SplashFlipbook DepthFade must softly attenuate near scene geometry: open_a={early_max_a:.3}, close_a={close_depth_a:.3}"
        );

        // 3) WaterfallMist (M_WaterSplash) alpha curve (0 -> 1.0 @ 0.16 -> 0.95 @ 0.50 -> 0 @ 1.0) & subtlety!
        let mut mist_p = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, 0.3, 0.0],
            0.9,
            [0.90, 0.93, 0.96, 0.09],
            FluidParticleKind::WaterfallMist,
            0,
            99,
            1.0,
        );
        mist_p.pos_age[3] = 0.16;
        drop_pool[0] = mist_p;
        drop_solver.upload_particles(queue, &drop_pool);
        let (_, _, _, _, _, _, mist_peak_a) = draw_particles(&mut drop_solver, 0.999);

        mist_p.pos_age[3] = 0.50;
        drop_pool[0] = mist_p;
        drop_solver.upload_particles(queue, &drop_pool);
        let (_, _, _, _, _, _, mist_mid_a) = draw_particles(&mut drop_solver, 0.999);

        mist_p.pos_age[3] = 0.90;
        drop_pool[0] = mist_p;
        drop_solver.upload_particles(queue, &drop_pool);
        let (_, _, _, _, _, _, mist_tail_a) = draw_particles(&mut drop_solver, 0.999);

        assert!(
            mist_peak_a > 0.20
                && mist_peak_a <= 0.95
                && mist_mid_a >= mist_peak_a * 0.55
                && mist_tail_a < mist_mid_a * 0.40,
            "WaterfallMist must follow un-crushed UE5 M_WaterSplash Alpha=2.8 density erosion curve: peak={mist_peak_a:.4}, mid={mist_mid_a:.4}, tail={mist_tail_a:.4}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Three Niagara visual modes Metal test must emit zero validation errors: {err:?}"
        );
        println!(
            "3 Niagara modes verified: Drop(px={fast_px}, {fast_w}x{fast_h}, aspect={aspect:.2}x, lum={fast_lum:.3}) | Flipbook(px {early_px}->{late_px}, DepthFade {early_max_a:.3}->{close_depth_a:.3}) | Mist(alpha {mist_peak_a:.3}->{mist_mid_a:.3}->{mist_tail_a:.3})"
        );
    }

    #[test]
    fn live_metal_swe_waterfall_spawns_70_plunge_spray_and_30_mist() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute SWE 70/30 waterfall spawn test");
            }
            return;
        };

        let w = 64_u32;
        let h = 32_u32;
        let mut ground_cm = vec![0.0_f32; (w * h) as usize];
        let mut vel_state = vec![[0.0_f32; 4]; (w * h) as usize];
        for iy in 0..h {
            for ix in 0..w {
                let ic = (iy * w + ix) as usize;
                let g = if ix < 20 {
                    0.0
                } else if ix < 36 {
                    ((ix - 20) as f32 / 16.0) * 1600.0
                } else {
                    1600.0
                };
                ground_cm[ic] = g;
                if (20..36).contains(&ix) && (8..24).contains(&iy) {
                    vel_state[ic] = [4.0, 0.0, 16.0, 0.4];
                }
            }
        }
        let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_70_30_vel"),
            contents: bytemuck::cast_slice(&vel_state),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ground_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_70_30_ground"),
            contents: bytemuck::cast_slice(&ground_cm),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let particle_count = 2_048_u32;
        let mut solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count,
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        let dead: Vec<FluidParticle> = (0..particle_count)
            .map(|i| FluidParticle {
                pos_age: [0.0; 4],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, i.wrapping_mul(747_796_405) ^ 0x9E37_79B9, 0],
            })
            .collect();
        solver.upload_particles(queue, &dead);
        solver.set_swe_field(
            device,
            queue,
            &vel_buf,
            &ground_buf,
            SweSplashFieldDesc {
                width: w,
                height: h,
                origin_xz: [0.0, 0.0],
                size_xz: [32.0, 16.0],
                top_y_m: 20.0,
                u_along_neg_z: false,
                slope_threshold: 0.35,
                speed_threshold: 2.5,
            },
        );
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");

        let spawned = solver.readback_particles(device, queue).expect("readback");
        let (mut drop_n, mut mist_n) = (0_usize, 0_usize);
        for p in &spawned {
            if !p.is_alive() {
                continue;
            }
            match p.kind() {
                FluidParticleKind::PlungeSpray => {
                    drop_n += 1;
                    let vy = p.velocity()[1];
                    assert!(
                        (-19.5..=-7.0).contains(&vy),
                        "SWE PlungeSpray must launch downward at 8..18 m/s (with curl), got vy={vy:.2}"
                    );
                    assert!(
                        (0.139..=0.321).contains(&p.size()),
                        "SWE PlungeSpray radius must be 0.14..0.32 m, got {:.3}",
                        p.size()
                    );
                    assert!(
                        (0.54..=1.16).contains(&p.max_lifetime_s()),
                        "SWE PlungeSpray lifetime must be 0.55..1.15 s, got {:.3}",
                        p.max_lifetime_s()
                    );
                }
                FluidParticleKind::WaterfallMist => {
                    mist_n += 1;
                    assert!(
                        (0.44..=1.11).contains(&p.size()),
                        "SWE WaterfallMist radius must be 0.45..1.10 m, got {:.3}",
                        p.size()
                    );
                    assert!(
                        (0.99..=1.81).contains(&p.max_lifetime_s()),
                        "SWE WaterfallMist lifetime must be 1.0..1.8 s, got {:.3}",
                        p.max_lifetime_s()
                    );
                }
                other => panic!("Unexpected particle kind on steep waterfall chute: {other:?}"),
            }
        }
        let total = drop_n + mist_n;
        let drop_frac = drop_n as f32 / (total.max(1) as f32);
        assert!(
            total > 1500 && (0.63..=0.77).contains(&drop_frac),
            "Steep SWE waterfall must spawn ~70% PlungeSpray & ~30% WaterfallMist (drop={drop_n}, mist={mist_n}, frac={drop_frac:.3})"
        );
        println!(
            "SWE 70/30 waterfall spawning verified: total={total}/2048, PlungeSpray={drop_n} ({:.1}%), WaterfallMist={mist_n} ({:.1}%)",
            drop_frac * 100.0,
            (1.0 - drop_frac) * 100.0
        );
    }

    #[test]
    fn live_metal_silky_waterfall_plumes_and_zero_stipple() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute silky waterfall plumes & zero-stipple test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        // 1) Verify steep SWE chutes (slope > 0.25 && speed > 1.8, h_cm = 1.4) concentrate particles
        //    even when caller passes high thresholds (slope_threshold = 1.55, speed_threshold = 4.8),
        //    while calm flat water (slope = 0, speed = 0.5) spawns zero phantom particles!
        let w = 64_u32;
        let h = 32_u32;
        let mut ground_cm = vec![0.0_f32; (w * h) as usize];
        let mut vel_state = vec![[0.0_f32; 4]; (w * h) as usize];
        for iy in 0..h {
            for ix in 0..w {
                let ic = (iy * w + ix) as usize;
                // ix 0..20: calm flat lake/reservoir (g = 0, h = 80 cm, speed = 0.5) -> ZERO spawns!
                // ix 20..36: upper steep spillway chute (slope ~ 0.50 m/m, h = 1.4 cm, speed = 2.4 m/s) -> HIGH density!
                // ix 36..64: wide flat fast outflow (g = 400, h = 18 cm, speed = 5.5 m/s) -> secondary fallback!
                let g = if ix < 20 {
                    0.0
                } else if ix < 36 {
                    ((ix - 20) as f32 / 16.0) * 400.0
                } else {
                    400.0
                };
                ground_cm[ic] = g;
                if ix < 20 {
                    vel_state[ic] = [0.5, 0.0, 80.0, 0.0];
                } else if (20..36).contains(&ix) && (8..24).contains(&iy) {
                    vel_state[ic] = [2.4, 0.0, 1.4, 0.2];
                } else if (36..64).contains(&ix) && (4..28).contains(&iy) {
                    vel_state[ic] = [5.5, 0.0, 18.0, 0.45];
                }
            }
        }
        let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_chute_vel"),
            contents: bytemuck::cast_slice(&vel_state),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ground_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_chute_ground"),
            contents: bytemuck::cast_slice(&ground_cm),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let particle_count = 2_048_u32;
        let mut solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count,
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        let dead: Vec<FluidParticle> = (0..particle_count)
            .map(|i| FluidParticle {
                pos_age: [0.0; 4],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, i.wrapping_mul(2_654_435_761) ^ 0xA511_E9B3, 0],
            })
            .collect();
        solver.upload_particles(queue, &dead);
        solver.set_swe_field(
            device,
            queue,
            &vel_buf,
            &ground_buf,
            SweSplashFieldDesc {
                width: w,
                height: h,
                origin_xz: [0.0, 0.0],
                size_xz: [32.0, 16.0],
                top_y_m: 10.0,
                u_along_neg_z: false,
                slope_threshold: 1.55,
                speed_threshold: 4.8,
            },
        );
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal SWE chute poll must succeed");

        let spawned = solver.readback_particles(device, queue).expect("readback");
        let (mut calm_lake_n, mut steep_chute_n, mut flat_rapids_n) = (0_usize, 0_usize, 0_usize);
        for p in &spawned {
            if !p.is_alive() {
                continue;
            }
            let x = p.position()[0];
            if x < -6.05 {
                calm_lake_n += 1;
            } else if (-6.05..=2.05).contains(&x) {
                steep_chute_n += 1;
            } else {
                flat_rapids_n += 1;
            }
        }
        assert_eq!(
            calm_lake_n, 0,
            "calm flat water (slope=0, speed=0.5) must spawn ZERO phantom particles, got {calm_lake_n}"
        );
        assert!(
            steep_chute_n > 1400 && steep_chute_n > flat_rapids_n * 3,
            "steep SWE chute (slope>0.25, speed>1.8) must dominate emission density even over wider flat rapids: steep={steep_chute_n}, flat_rapids={flat_rapids_n}"
        );

        // 2) Verify silky continuous streak shading (zero polka-dot stipple holes) and smooth
        //    zero-hard-edge SurfFoam & WaterfallMist borders in Rgba16Float HDR.
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_silky_hdr"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_silky_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let mut render_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 64,
                respawn_enabled: false,
                ..FluidParticlesConfig::default()
            },
            &[],
        )
        .with_render_pipeline(device, color_format, depth_format);

        let mut cam = crate::PerspectiveCamera3D::new(bevy_math::Vec3::new(0.0, 2.0, 8.0), 60.0, 1.0);
        cam.look_at(bevy_math::Vec3::new(0.0, 2.0, 0.0), bevy_math::Vec3::Y);
        let vp = cam.view_projection_matrix().to_cols_array_2d();
        let cr = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cu = (cam.rotation * bevy_math::Vec3::Y).to_array();
        let sun_dir = [0.35, 0.72, -0.58];

        let render_single = |rs: &mut FluidParticlesGpu, p: FluidParticle| -> Vec<[f32; 4]> {
            let mut pool = vec![
                FluidParticle {
                    pos_age: [0.0; 4],
                    vel_size: [0.0, 0.0, 0.0, 0.1],
                    color_alpha: [0.0; 4],
                    kind_seed: [0, 0, 1, 0],
                };
                64
            ];
            pool[0] = p;
            rs.upload_particles(queue, &pool);
            rs.upload_uniforms(queue, 1.0 / 1000.0);
            let mut enc = device.create_command_encoder(&Default::default());
            rs.encode_step(&mut enc);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_silky_single_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rs.encode_draw(&mut rp, queue, vp, cr, cu, sun_dir, color_format, depth_format);
            }
            queue.submit(Some(enc.finish()));
            readback_rgba16f_pixels(device, queue, &hdr_tex, width, height)
        };

        // Test A: Fast falling PlungeSpray streak (11 m/s) has continuous vertical spine (zero stipple gaps)
        // and aspect ratio in 4.5x..12.0x.
        let mut streak = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, -11.0, 0.0],
            0.24,
            [0.95, 0.98, 1.0, 0.40],
            FluidParticleKind::PlungeSpray,
            0,
            1337,
            1.0,
        );
        streak.pos_age[3] = 0.25;
        let streak_px = render_single(&mut render_solver, streak);
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (width, 0_u32, height, 0_u32);
        let mut active_rows = 0_usize;
        let mut gap_rows = 0_usize;
        for y in 0..height {
            let mut row_max_a = 0.0_f32;
            for x in 0..width {
                let px = streak_px[(y * width + x) as usize];
                if px[3] > 0.01 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    row_max_a = row_max_a.max(px[3]);
                }
            }
            if row_max_a > 0.01 {
                active_rows += 1;
            } else if active_rows > 0 && y < height - 1 {
                // Only check continuity inside the active vertical span below
            }
        }
        for y in (min_y + 1)..max_y {
            let mut row_max_a = 0.0_f32;
            for x in min_x..=max_x {
                row_max_a = row_max_a.max(streak_px[(y * width + x) as usize][3]);
            }
            if row_max_a <= 0.005 {
                gap_rows += 1;
            }
        }
        let sw = max_x.saturating_sub(min_x) + 1;
        let sh = max_y.saturating_sub(min_y) + 1;
        let s_aspect = (sh as f32) / (sw.max(1) as f32);
        assert!(
            active_rows >= 14 && gap_rows == 0 && (4.5..=10.5).contains(&s_aspect),
            "PlungeSpray falling streak must be continuous (gap_rows={gap_rows}) with aspect 4.5x..10.5x (got {sw}x{sh} = {s_aspect:.2}x)"
        );

        // Test B: SurfFoam particle fades smoothly to zero before its bounding perimeter (zero hard box edges!).
        let mut foam = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [3.2, 0.4, 0.0],
            0.25,
            [0.95, 0.98, 1.0, 0.42],
            FluidParticleKind::SurfFoam,
            0,
            2026,
            1.0,
        );
        foam.pos_age[3] = 0.35;
        let foam_px = render_single(&mut render_solver, foam);
        let mut f_min_x = width;
        let mut f_max_x = 0_u32;
        let mut f_min_y = height;
        let mut f_max_y = 0_u32;
        let mut f_max_a = 0.0_f32;
        for y in 0..height {
            for x in 0..width {
                let a = foam_px[(y * width + x) as usize][3];
                if a > 0.005 {
                    f_min_x = f_min_x.min(x);
                    f_max_x = f_max_x.max(x);
                    f_min_y = f_min_y.min(y);
                    f_max_y = f_max_y.max(y);
                    f_max_a = f_max_a.max(a);
                }
            }
        }
        // Check corner pixels of the SurfFoam bounding box are strictly 0 (smooth radial/elliptical falloff!)
        let corners = [
            foam_px[(f_min_y * width + f_min_x) as usize][3],
            foam_px[(f_min_y * width + f_max_x) as usize][3],
            foam_px[(f_max_y * width + f_min_x) as usize][3],
            foam_px[(f_max_y * width + f_max_x) as usize][3],
        ];
        assert!(
            f_max_a > 0.04 && corners.iter().all(|&c| c < 0.005),
            "SurfFoam corners must be 0.0 (zero hard billboard box edges!), max_a={f_max_a:.3}, corners={corners:?}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        println!(
            "Silky waterfall & zero-stipple verified: SWE steep_chute={steep_chute_n}/2048 (calm_lake={calm_lake_n}, flat_rapids={flat_rapids_n}) | Streak({sw}x{sh}, aspect={s_aspect:.2}x, gaps={gap_rows}) | SurfFoam(max_a={f_max_a:.3}, corners={corners:?})"
        );
    }

    #[test]
    fn live_metal_m_watersplash_camera_pull_wpo_and_spray_sheets_and_stratified_swe() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute M_WaterSplash WPO + SpraySheets + Stratified SWE test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let color_format = wgpu::TextureFormat::Rgba16Float;
        let depth_format = wgpu::TextureFormat::Depth32Float;
        let width = 128_u32;
        let height = 128_u32;
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_wpo_hdr"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_wpo_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        // 1) M_WaterSplash.vs.hlsl Camera-Pull WPO:
        // Place camera at (0, 2, 10) looking at (0, 2, 0).
        // Put opaque cliff depth at z = 0.25 (distance 9.75 m from camera, so ndc_z = (2500/2499.85)*(1 - 0.15/9.75) = 0.98467).
        // Place a WaterfallMist puff at (0, 2, 0) (distance 10.0 m, 0.25 m BEHIND the cliff!).
        // With M_WaterSplash camera-pull WPO (-0.40 * length(sprite_size) ~ -1.0 m for size=0.9m),
        // the puff pulls forward to distance ~9.0 m IN FRONT of the cliff and illuminates HDR pixels!
        let mut cam = crate::PerspectiveCamera3D::new(bevy_math::Vec3::new(0.0, 2.0, 10.0), 60.0, 1.0);
        cam.look_at(bevy_math::Vec3::new(0.0, 2.0, 0.0), bevy_math::Vec3::Y);
        let vp = cam.view_projection_matrix().to_cols_array_2d();
        let cr = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cu = (cam.rotation * bevy_math::Vec3::Y).to_array();
        let sun_dir = [0.45, 0.72, -0.52];

        let mut render_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 64,
                respawn_enabled: false,
                ..FluidParticlesConfig::default()
            },
            &[],
        )
        .with_render_pipeline(device, color_format, depth_format);

        let draw_with_depth = |rs: &mut FluidParticlesGpu, p: FluidParticle, depth_clear: f32| -> (usize, f32) {
            let mut pool = vec![
                FluidParticle {
                    pos_age: [0.0; 4],
                    vel_size: [0.0, 0.0, 0.0, 0.1],
                    color_alpha: [0.0; 4],
                    kind_seed: [0, 0, 1, 0],
                };
                64
            ];
            pool[0] = p;
            rs.upload_particles(queue, &pool);
            rs.upload_uniforms(queue, 1.0 / 1000.0);
            let mut enc = device.create_command_encoder(&Default::default());
            rs.encode_step(&mut enc);
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_wpo_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(depth_clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rs.encode_draw(&mut rp, queue, vp, cr, cu, sun_dir, color_format, depth_format);
            }
            queue.submit(Some(enc.finish()));
            let px = readback_rgba16f_pixels(device, queue, &hdr_tex, width, height);
            let lit = px.iter().filter(|c| c[3] > 0.01).count();
            let alpha_sum: f32 = px.iter().map(|c| c[3]).sum();
            (lit, alpha_sum)
        };

        let mut cliff_mist = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, 0.2, 0.0],
            0.95,
            [0.93, 0.96, 1.0, 0.45],
            FluidParticleKind::WaterfallMist,
            0,
            101,
            1.0,
        );
        cliff_mist.pos_age[3] = 0.20;
        let vp_mat = cam.view_projection_matrix();
        let cliff_clip = vp_mat * bevy_math::Vec4::new(0.0, 2.0, 0.25, 1.0);
        let cliff_z_975m = cliff_clip.z / cliff_clip.w;
        let (wpo_lit_px, _) = draw_with_depth(&mut render_solver, cliff_mist, cliff_z_975m);
        let front_clip = vp_mat * bevy_math::Vec4::new(0.0, 2.0, 2.0, 1.0);
        let (occluded_px, _) = draw_with_depth(&mut render_solver, cliff_mist, front_clip.z / front_clip.w);
        assert!(
            wpo_lit_px > 50 && occluded_px == 0,
            "M_WaterSplash Camera-Pull WPO must pull plume in front of z=9.75m cliff rock while remaining occluded at z=8.0m: wpo_lit={wpo_lit_px}, occluded={occluded_px}"
        );

        // 2) Suprasurfer SpraySheets tearing progression:
        // Compare early cohesive WaterfallStream (age=0.18s) vs late tearing ribbon (age=0.88s).
        let mut early_sheet = FluidParticle::new(
            [0.0, 2.0, 0.0],
            [0.0, -12.0, 0.0],
            0.28,
            [0.95, 0.98, 1.0, 0.40],
            FluidParticleKind::WaterfallStream,
            0,
            404,
            1.0,
        );
        early_sheet.pos_age[3] = 0.18;
        let (early_sheet_px, early_alpha_sum) = draw_with_depth(&mut render_solver, early_sheet, 1.0);

        let mut late_sheet = early_sheet;
        late_sheet.pos_age[3] = 0.88;
        let (_late_sheet_px, late_alpha_sum) = draw_with_depth(&mut render_solver, late_sheet, 1.0);
        assert!(
            early_sheet_px > 15 && late_alpha_sum < early_alpha_sum * 0.45,
            "Suprasurfer SpraySheets tearing must shred late-age WaterfallStream ribbons into sparse droplets: early(px={early_sheet_px}, sum={early_alpha_sum:.2}) vs late(sum={late_alpha_sum:.2})"
        );

        // 3) Stratified 16x8 SWE Active-Zone Probing on a 256x128 (32,768-cell) domain
        // with ONLY a ~2% narrow active cascade strip (ix 160..176, iy 48..64 -> 256/32768 = 0.78%!)
        let sw = 256_u32;
        let sh = 128_u32;
        let mut ground_cm = vec![0.0_f32; (sw * sh) as usize];
        let mut vel_state = vec![[0.0_f32; 4]; (sw * sh) as usize];
        for iy in 0..sh {
            for ix in 0..sw {
                let ic = (iy * sw + ix) as usize;
                let g = if ix < 160 {
                    0.0
                } else if ix < 176 {
                    ((ix - 160) as f32 / 16.0) * 1600.0
                } else {
                    1600.0
                };
                ground_cm[ic] = g;
                if (160..176).contains(&ix) && (48..64).contains(&iy) {
                    vel_state[ic] = [4.5, 0.0, 14.0, 0.45];
                }
            }
        }
        let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_strat_vel"),
            contents: bytemuck::cast_slice(&vel_state),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ground_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("swe_strat_ground"),
            contents: bytemuck::cast_slice(&ground_cm),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let p_count = 1_024_u32;
        let mut swe_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: p_count,
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        let dead_swe: Vec<FluidParticle> = (0..p_count)
            .map(|i| FluidParticle {
                pos_age: [0.0; 4],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, i.wrapping_mul(1_664_525) ^ 0x517C_C1B7, 0],
            })
            .collect();
        swe_solver.upload_particles(queue, &dead_swe);
        swe_solver.set_swe_field(
            device,
            queue,
            &vel_buf,
            &ground_buf,
            SweSplashFieldDesc {
                width: sw,
                height: sh,
                origin_xz: [0.0, 0.0],
                size_xz: [128.0, 64.0],
                top_y_m: 20.0,
                u_along_neg_z: false,
                slope_threshold: 0.35,
                speed_threshold: 2.0,
            },
        );
        swe_solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal stratified SWE poll must succeed");
        let swe_particles = swe_solver.readback_particles(device, queue).expect("readback");
        let alive_strat = swe_particles.iter().filter(|p| p.is_alive()).count();
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        assert!(
            alive_strat > 850,
            "128-stratum SWE probing must locate 0.78%-area cascade on 256x128 grid (>850/1024), got {alive_strat}"
        );
        println!(
            "WPO + SpraySheets + Stratified SWE verified: wpo_lit={wpo_lit_px} px in front of cliff | SpraySheets alpha_sum {early_alpha_sum:.2}->{late_alpha_sum:.2} | 256x128 (0.78% chute) alive={alive_strat}/1024"
        );
    }

    #[test]
    fn live_metal_65536_lip_pulse_emission_and_weber_breakup() {
        use crate::lip_extractor::{
            extract_lip_segments_cpu, FluidLipExtractorConfig, FluidLipExtractorGpu,
        };
        use crate::swe::GpuFluxCell;

        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute 65,536 lip pulse & Weber breakup test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        // Build synthetic 32x32 cliff lip grid feeding FluidLipExtractorGpu -> FluidParticlesGpu (65,536).
        let gw = 32_u32;
        let gh = 32_u32;
        let mut cells = vec![GpuFluxCell::default(); (gw * gh) as usize];
        for z in 0..gh {
            for x in 0..gw {
                let idx = (z * gw + x) as usize;
                let bed = if x <= 10 {
                    18.0
                } else if x <= 14 {
                    18.0 * (1.0 - (x - 10) as f32 / 4.0)
                } else {
                    -2.0
                };
                let wet = (8..24).contains(&z) && x <= 12;
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: if wet { 0.36 } else { 0.0 },
                    vel_x: if wet { 3.5 } else { 0.0 },
                    ..GpuFluxCell::default()
                };
            }
        }
        let lip_cfg = FluidLipExtractorConfig {
            grid_w: gw,
            grid_h: gh,
            domain_origin_xz: [-8.0, -8.0],
            cell_size_m: 0.5,
            water_level_y: 0.0,
            ..FluidLipExtractorConfig::default()
        };
        let cpu_lips = extract_lip_segments_cpu(&cells, &lip_cfg);
        assert!(!cpu_lips.is_empty());

        let mut extractor = FluidLipExtractorGpu::new(device, lip_cfg);
        extractor.upload_segments(queue, &cpu_lips);

        let p_count = DEFAULT_HIGH_DENSITY_FLUID_PARTICLE_COUNT;
        let cfg = FluidParticlesConfig {
            particle_count: p_count,
            water_level_y: 0.0,
            respawn_enabled: true,
            ..FluidParticlesConfig::default()
        };
        let mut solver = FluidParticlesGpu::new(device, cfg, &[]).with_lip_segments_buffer(
            device,
            queue,
            extractor.segments_buffer(),
            extractor.segment_count_buffer(),
        );

        // Warm up & spawn 65,536 particles from live GPU lip segments.
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("65k warmup poll");

        let steps = 40_u32;
        let t0 = Instant::now();
        solver.step_substeps(device, queue, 1.0 / 60.0, steps);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("65k benchmark poll");
        let ms_per_step = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(steps);

        let stats = solver
            .readback_stats(device, queue)
            .expect("65k stats readback");
        assert_eq!(stats.total_count, 65_536);
        assert_eq!(stats.alive_count, 65_536);
        assert!(stats.all_finite);

        // Direct Weber-number breakup verification:
        // Compare high-speed falling stream packet (We >> 12) vs calm low-speed droplet (We < 12).
        let mut weber_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 512,
                water_level_y: 0.0,
                wind_velocity: [0.0, 0.0, 0.0],
                curl_amplitude: 0.2,
                droplet_drag: 0.05,
                respawn_enabled: false,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        let mut pool = Vec::with_capacity(512);
        for i in 0..256_u32 {
            // High Weber: |v_rel| = 16 m/s, diameter = 0.56 m -> We ~ 2,400 >> 12
            let mut p = FluidParticle::new(
                [0.0, 34.0, (i as f32) * 0.02],
                [2.0, -16.0, 0.0],
                0.28,
                [0.95, 0.98, 1.0, 0.36],
                FluidParticleKind::WaterfallStream,
                0,
                i + 100,
                4.0,
            );
            p.pos_age[3] = 1.4;
            pool.push(p);
        }
        for i in 256..512_u32 {
            // Sub-critical Weber: gentle toss (|v| <= 3.5 m/s, d = 0.010 m -> We < 2.0 << 12)
            pool.push(FluidParticle::new(
                [20.0, 34.0, ((i - 256) as f32) * 0.02],
                [0.2, 3.8, 0.0],
                0.005,
                [0.95, 0.98, 1.0, 0.36],
                FluidParticleKind::WadeSplash,
                0,
                i + 100,
                4.0,
            ));
        }
        weber_solver.upload_particles(queue, &pool);
        weber_solver.step_substeps(device, queue, 1.0 / 60.0, 48);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Weber step poll");
        let after = weber_solver
            .readback_particles(device, queue)
            .expect("Weber readback");
        let hi_aeration: f32 = after[..256].iter().map(FluidParticle::aeration).sum::<f32>() / 256.0;
        let hi_mean_size: f32 = after[..256].iter().map(FluidParticle::size).sum::<f32>() / 256.0;
        let hi_broken_n: usize = after[..256].iter().filter(|p| p.has_weber_broken()).count();
        let lo_aeration: f32 = after[256..].iter().map(FluidParticle::aeration).sum::<f32>() / 256.0;

        // Also test update_lip_segments CPU convenience path + verify Rayleigh-Taylor pulse emission.
        solver.clear_lip_segments_buffer(device, queue);
        solver.update_lip_segments(queue, &cpu_lips);
        assert_eq!(solver.lip_segment_count() as usize, cpu_lips.len());
        solver.step_gpu(device, queue, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("update_lip_segments poll");

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        assert!(
            hi_aeration > 0.25 && lo_aeration < 0.01 && hi_broken_n > 0,
            "High-Weber stream (We >> 12) must gain aeration ({hi_aeration:.3}) and shatter ({hi_broken_n} broken) while We < 12 stays near zero ({lo_aeration:.3})"
        );
        assert!(
            hi_mean_size < 0.26,
            "High-Weber breakup must shrink coherent stream radius from 0.28 m, got {hi_mean_size:.3} m"
        );
        assert!(
            ms_per_step < 0.75,
            "65,536-particle Metal compute step must run smoothly (< 0.75 ms/step), got {ms_per_step:.4} ms"
        );
        println!(
            "65,536 Lip-Pulse & Weber breakup verified: {ms_per_step:.4} ms/step | hi_aeration={hi_aeration:.3} (lo={lo_aeration:.3}), broken={hi_broken_n}/256 | hi_size: 0.280 -> {hi_mean_size:.3} m"
        );
    }

    #[test]
    fn live_metal_rock_ledge_radial_ricochet_fan() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute rock-ledge radial ricochet fan test");
            }
            return;
        };

        let cfg = FluidParticlesConfig {
            particle_count: 1_024,
            water_level_y: 0.0,
            curl_amplitude: 0.1,
            respawn_enabled: false,
            ..FluidParticlesConfig::default()
        };
        let ledge = FluidRockLedgeCollider::new([0.0, 8.0, 0.0], 1.6, [0.0, 0.45, 0.89], 3.5);
        let mut solver = FluidParticlesGpu::new(device, cfg, &[]).with_rock_ledges(&[ledge]);

        let pool: Vec<FluidParticle> = (0..1_024_u32)
            .map(|i| {
                let lat = ((i as f32 / 1024.0) - 0.5) * 4.0;
                FluidParticle::new(
                    [lat, 10.2, 0.0],
                    [0.0, -10.0, 0.15],
                    0.22,
                    [0.95, 0.98, 1.0, 0.36],
                    FluidParticleKind::WaterfallStream,
                    0,
                    i.wrapping_mul(747_796_405) ^ 0x1357_9BDF,
                    4.0,
                )
            })
            .collect();
        solver.upload_particles(queue, &pool);
        solver.step_substeps(device, queue, 1.0 / 60.0, 20);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("ledge ricochet poll");

        let after = solver.readback_particles(device, queue).expect("readback");
        let mut hit_ledge = 0_usize;
        let mut mist_promoted = 0_usize;
        let (mut pos_x, mut neg_x, mut pos_z) = (0_usize, 0_usize, 0_usize);
        let mut aer_sum = 0.0_f64;
        for p in &after {
            if p.has_impacted_ledge() {
                hit_ledge += 1;
                aer_sum += f64::from(p.aeration());
                if p.kind() == FluidParticleKind::WaterfallMist {
                    mist_promoted += 1;
                }
                let [vx, _, vz] = p.velocity();
                if vx > 1.0 {
                    pos_x += 1;
                } else if vx < -1.0 {
                    neg_x += 1;
                }
                if vz > 1.2 {
                    pos_z += 1;
                }
            }
        }
        let mean_aer = if hit_ledge > 0 {
            (aer_sum / hit_ledge as f64) as f32
        } else {
            0.0
        };
        assert!(
            hit_ledge > 700,
            "falling WaterfallStream must impact rock ledge (>700/1024), got {hit_ledge}"
        );
        assert!(
            pos_x > 80 && neg_x > 80 && pos_z > 200,
            "rock-ledge shatter must produce wide 3D outward radial splash fan (+X={pos_x}, -X={neg_x}, +Z={pos_z})"
        );
        assert!(
            mist_promoted > 150 && mean_aer > 0.45,
            "rock-ledge shatter must spike aeration ({mean_aer:.3}) and promote fine spray to mist ({mist_promoted})"
        );
        println!(
            "Rock-ledge 3D radial ricochet fan verified: hits={hit_ledge}/1024 | fan(+X={pos_x}, -X={neg_x}, +Z={pos_z}) | mist_promoted={mist_promoted} | mean_aeration={mean_aer:.3}"
        );
    }

    #[test]
    fn live_metal_entrained_air_downdraft_and_radial_mist_flare() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute entrained-air downdraft test");
            }
            return;
        };

        let cfg = FluidParticlesConfig {
            particle_count: 1_024,
            water_level_y: 0.0,
            wind_velocity: [0.0, 0.0, 0.0],
            curl_amplitude: 1.5,
            mist_drag: 3.2,
            respawn_enabled: false,
            ..FluidParticlesConfig::default()
        };
        // Straight falling waterfall curtain at (0, 14, 0) impacting around (2.0, 0, 0).
        let emitters = [FluidParticleEmitter::waterfall_sheet_stream(
            [0.0, 14.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.18, -0.98, 0.0],
            6.0,
            8.0,
            0.3,
        )];
        let mut solver = FluidParticlesGpu::new(device, cfg, &emitters);

        // Seed mist right at the plunge-pool entry column (x=1.8..2.6, y=0.6..2.2, z=-1.5..1.5).
        let mist_seed: Vec<FluidParticle> = (0..1_024_u32)
            .map(|i| {
                let ang = (i as f32 / 1024.0) * std::f32::consts::TAU;
                let r = 0.6 + 0.9 * ((i % 17) as f32 / 16.0);
                FluidParticle::new(
                    [2.0 + ang.cos() * r, 0.45 + ((i % 9) as f32) * 0.22, ang.sin() * r],
                    [0.0, 0.2, 0.0],
                    0.55,
                    [0.91, 0.94, 0.98, 0.24],
                    FluidParticleKind::WaterfallMist,
                    0,
                    i + 42,
                    4.0,
                )
            })
            .collect();
        solver.upload_particles(queue, &mist_seed);

        solver.step_substeps(device, queue, 1.0 / 60.0, 75);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("entrained air poll");

        let air_grid = solver
            .readback_air_field(device, queue)
            .expect("air field readback");
        assert_eq!(air_grid.len(), (AIR_FIELD_GRID_DIM * AIR_FIELD_GRID_DIM) as usize);

        let mut min_vy = 0.0_f32;
        let mut max_flare = 0.0_f32;
        for cell in &air_grid {
            assert!(cell.iter().all(|v| v.is_finite()));
            min_vy = min_vy.min(cell[1]);
            max_flare = max_flare.max(cell[0].hypot(cell[2]));
        }
        assert!(
            (-7.2..=-4.3).contains(&min_vy),
            "32x32 entrained-air downdraft inside curtain column must be in [-7.0, -4.5] m/s, got min_vy={min_vy:.3}"
        );
        assert!(
            (2.5..=5.2).contains(&max_flare),
            "32x32 plunge-pool radial flare speed must be in [2.5, 5.0] m/s, got max_flare={max_flare:.3}"
        );

        let after_stats = solver
            .readback_stats(device, queue)
            .expect("mist stats readback");
        let after_particles = solver
            .readback_particles(device, queue)
            .expect("mist readback");
        let mean_y: f32 = after_particles
            .iter()
            .filter(|p| p.is_alive())
            .map(|p| p.position()[1])
            .sum::<f32>()
            / (after_stats.alive_count.max(1) as f32);

        assert!(
            after_stats.mist_radial_spread_m > 3.0,
            "entrained-air radial pool flare must billow mist outward horizontally (> 3.0 m), got {:.3} m",
            after_stats.mist_radial_spread_m
        );
        assert!(
            mean_y < 3.4,
            "entrained-air downdraft + radial flare must keep waterfall mist billowing over the pool surface (< 3.4 m) instead of shooting straight into sky, got mean_y={mean_y:.3} m"
        );
        println!(
            "32x32 Entrained-Air Downdraft verified: col_vy={min_vy:.2} m/s | radial_flare={max_flare:.2} m/s | mist_spread={:.2} m | mean_y={mean_y:.2} m",
            after_stats.mist_radial_spread_m
        );
    }

    #[test]
    fn live_metal_subgroup_and_portable_fallback_compaction() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((sg_device, sg_queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute subgroup vs fallback compaction test");
            }
            return;
        };

        // Construct an explicit Features::empty() device to force the portable WGSL fallback path.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("wgpu adapter required");
        let (fb_device, fb_queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fluid_particles_fallback_features_empty"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("fallback Features::empty() device required");

        // Non-multiple-of-64 count with alternating sparse alive/dead pattern across workgroups
        let total_count = 1003_u32;
        let mut pool = Vec::with_capacity(total_count as usize);
        let mut expected_alive = Vec::new();
        for i in 0..total_count {
            let alive = (i % 3 != 0) && ((i / 32) % 5 != 2);
            let mut p = FluidParticle::new(
                [0.0, 5.0 + (i as f32) * 0.01, 0.0],
                [0.2, -1.0, 0.0],
                0.15,
                [0.95, 0.98, 1.0, 0.40],
                FluidParticleKind::PlungeSpray,
                0,
                i + 1,
                3.0,
            );
            if !alive {
                p.kind_seed[3] &= !(1_u32 << 17);
            } else {
                expected_alive.push(i);
            }
            pool.push(p);
        }

        let read_alive_indices = |dev: &wgpu::Device, q: &wgpu::Queue, solver: &FluidParticlesGpu, n: usize| -> Vec<u32> {
            let byte_len = (n * 4) as u64;
            let staging = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("compact_alive_staging"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(solver.alive_indices_buffer(), 0, &staging, 0, byte_len);
            q.submit(Some(enc.finish()));
            let raw = read_mapped_bytes(dev, &staging, byte_len as usize).expect("readback alive_indices");
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let cfg = FluidParticlesConfig {
            particle_count: total_count,
            respawn_enabled: false,
            ..FluidParticlesConfig::default()
        };

        // 1. Subgroup-accelerated path (when supported by hardware adapter — true on Apple M5 Metal)
        let scope_sg = sg_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut solver_sg = FluidParticlesGpu::new(sg_device, cfg, &[]);
        if cfg!(target_os = "macos") {
            assert!(
                solver_sg.uses_subgroups(),
                "Apple Silicon Metal must enable wgpu::Features::SUBGROUP compaction path"
            );
        }
        solver_sg.upload_particles(sg_queue, &pool);
        solver_sg.upload_uniforms(sg_queue, 1.0 / 60.0);
        let mut enc_sg = sg_device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        solver_sg.encode_compact_alive(&mut enc_sg);
        sg_queue.submit(Some(enc_sg.finish()));
        let sg_indirect = solver_sg.readback_indirect_args(sg_device, sg_queue).expect("sg indirect");
        let mut sg_indices = read_alive_indices(sg_device, sg_queue, &solver_sg, sg_indirect.instance_count as usize);
        sg_indices.sort_unstable();
        solver_sg.step_substeps(sg_device, sg_queue, 1.0 / 60.0, 4);
        let sg_after_step = solver_sg.readback_indirect_args(sg_device, sg_queue).expect("sg step indirect");
        if let Some(err) = pollster::block_on(scope_sg.pop()) {
            panic!("subgroup WGSL validation failed: {err}");
        }

        // 2. Portable Features::empty() fallback path
        let scope_fb = fb_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut solver_fb = FluidParticlesGpu::new(&fb_device, cfg, &[]);
        assert!(
            !solver_fb.uses_subgroups(),
            "Features::empty() device must select portable workgroup-memory compaction fallback"
        );
        solver_fb.upload_particles(&fb_queue, &pool);
        solver_fb.upload_uniforms(&fb_queue, 1.0 / 60.0);
        let mut enc_fb = fb_device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        solver_fb.encode_compact_alive(&mut enc_fb);
        fb_queue.submit(Some(enc_fb.finish()));
        let fb_indirect = solver_fb.readback_indirect_args(&fb_device, &fb_queue).expect("fb indirect");
        let mut fb_indices = read_alive_indices(&fb_device, &fb_queue, &solver_fb, fb_indirect.instance_count as usize);
        fb_indices.sort_unstable();
        solver_fb.step_substeps(&fb_device, &fb_queue, 1.0 / 60.0, 4);
        let fb_after_step = solver_fb.readback_indirect_args(&fb_device, &fb_queue).expect("fb step indirect");
        if let Some(err) = pollster::block_on(scope_fb.pop()) {
            panic!("portable fallback WGSL validation failed: {err}");
        }

        assert_eq!(sg_indirect.vertex_count, 6);
        assert_eq!(fb_indirect.vertex_count, 6);
        assert_eq!(sg_indirect.instance_count as usize, expected_alive.len());
        assert_eq!(fb_indirect.instance_count as usize, expected_alive.len());
        assert_eq!(sg_indices, expected_alive, "subgroup compaction mismatch");
        assert_eq!(fb_indices, expected_alive, "portable fallback compaction mismatch");
        assert_eq!(sg_after_step.instance_count, fb_after_step.instance_count);
        println!(
            "Subgroup vs Portable Compaction verified: alive={}/{} | uses_subgroups(default={}, fallback={}) | vram={} B",
            expected_alive.len(),
            total_count,
            solver_sg.uses_subgroups(),
            solver_fb.uses_subgroups(),
            solver_sg.allocated_vram_bytes(),
        );
    }

    #[test]
    fn live_metal_coastal_wave_lip_spindrift_weber_and_bore_tint() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute coastal wave lip test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dead_pool: Vec<FluidParticle> = (0..1024_u32)
            .map(|i| FluidParticle {
                pos_age: [0.0; 4],
                vel_size: [0.0, 0.0, 0.0, 0.1],
                color_alpha: [0.0; 4],
                kind_seed: [0, 0, i.wrapping_mul(1_664_525) ^ 0x9E37_79B9, 0],
            })
            .collect();

        // 1) Deep-water breaking wave lip (crest_y = 2.4 m above sea_y=0, thick lip crest_depth=0.45 m, shoreward +X)
        let deep_lip = GpuLipSegment {
            pos_q: [0.0, 2.4, 0.0, 1.2],
            vel_tau: [5.5, 0.42, 0.0, 0.75],
            outward_meta: [1.0, 0.0, 4.0, 0.45],
        };
        let mut deep_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 1024,
                water_level_y: 0.0,
                wind_velocity: [-2.2, 0.1, 0.0], // offshore wind blowing seaward (-X)
                droplet_drag: 0.12,
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        deep_solver.upload_particles(queue, &dead_pool);
        deep_solver.update_lip_segments(queue, &[deep_lip]);
        deep_solver.step_gpu(device, queue, 1.0 / 60.0);
        let deep_spawned = deep_solver.readback_particles(device, queue).expect("deep spawned");

        let mut spindrift_seaward = 0_usize;
        let mut crest_ballistic = 0_usize;
        let mut cool_turquoise_cnt = 0_usize;
        for p in &deep_spawned {
            assert!(p.is_alive());
            let [vx, _, _] = p.velocity();
            let [r, _g, b, _a] = p.color_alpha;
            if (p.kind() == FluidParticleKind::SurfFoam || p.kind() == FluidParticleKind::WaterfallMist)
                && vx < -0.5
            {
                spindrift_seaward += 1;
            }
            if (p.kind() == FluidParticleKind::CrestSpray || p.kind() == FluidParticleKind::PlungeSpray)
                && vx > 2.5
            {
                crest_ballistic += 1;
            }
            if b > r + 0.04 {
                cool_turquoise_cnt += 1;
            }
        }
        assert!(
            spindrift_seaward > 150 && crest_ballistic > 250 && cool_turquoise_cnt > 700,
            "Deep wave lip must split into seaward spindrift ({spindrift_seaward}), outward ballistic droplets ({crest_ballistic}), and cool turquoise-white tint ({cool_turquoise_cnt}/1024)"
        );

        // Step 20 substeps and verify ballistic CrestSpray / PlungeSpray arcs undergo Weber-number breakup
        deep_solver.step_substeps(device, queue, 1.0 / 60.0, 20);
        let deep_after = deep_solver.readback_particles(device, queue).expect("deep after");
        let weber_broken_n = deep_after.iter().filter(|p| p.has_weber_broken()).count();
        assert!(
            weber_broken_n > 20,
            "High-speed ballistic coastal droplet arcs must undergo Weber breakup (FLUID_PARTICLE_FLAG_WEBER_BROKEN), got {weber_broken_n}"
        );

        // 2) Shallow sand-churned bore lip (pos.y = 0.35 m above sea_y=0, thin crest_depth=0.10 m)
        let shallow_lip = GpuLipSegment {
            pos_q: [0.0, 0.35, 0.0, 0.65],
            vel_tau: [3.2, 0.25, 0.0, 0.55],
            outward_meta: [1.0, 0.0, 4.0, 0.10],
        };
        let mut bore_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 1024,
                water_level_y: 0.0,
                wind_velocity: [-1.5, 0.0, 0.0],
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[],
        );
        bore_solver.upload_particles(queue, &dead_pool);
        bore_solver.update_lip_segments(queue, &[shallow_lip]);
        bore_solver.step_substeps(device, queue, 1.0 / 60.0, 12);
        let bore_after = bore_solver.readback_particles(device, queue).expect("bore after");
        let mineral_cream_cnt = bore_after
            .iter()
            .filter(|p| p.is_alive() && p.color_alpha[0] > p.color_alpha[2] + 0.06)
            .count();
        assert!(
            mineral_cream_cnt > 700,
            "Shallow sand-churned bore plumes must tint toward warm sunlit mineral cream [0.95, 0.90, 0.80] (r > b), got {mineral_cream_cnt}/1024"
        );

        // 3) SurfRoller emitter + GGX micro-glint & porous foam rendering on Metal
        let surf_em = FluidParticleEmitter::surf_roller(
            [0.0, 1.6, 0.0],
            [0.0, 0.0, 4.0],
            [0.85, 0.52, 0.0],
            5.2,
            0.5,
        );
        let mut render_solver = FluidParticlesGpu::new(
            device,
            FluidParticlesConfig {
                particle_count: 256,
                water_level_y: 0.0,
                wind_velocity: [-1.8, 0.0, 0.0],
                respawn_enabled: true,
                ..FluidParticlesConfig::default()
            },
            &[surf_em],
        )
        .with_render_pipeline(
            device,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        );
        render_solver.step_substeps(device, queue, 1.0 / 60.0, 10);

        let mut cam = crate::PerspectiveCamera3D::new(bevy_math::Vec3::new(0.0, 2.5, 9.0), 55.0, 1.0);
        cam.look_at(bevy_math::Vec3::new(0.0, 1.2, 0.0), bevy_math::Vec3::Y);
        let vp = cam.view_projection_matrix().to_cols_array_2d();
        let cr = (cam.rotation * bevy_math::Vec3::X).to_array();
        let cu = (cam.rotation * bevy_math::Vec3::Y).to_array();
        let tex_size = wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("coastal_test_hdr"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("coastal_test_depth"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("coastal_test_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            render_solver.encode_draw(
                &mut rp,
                queue,
                vp,
                cr,
                cu,
                [0.45, 0.28, -0.85],
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Depth32Float,
            );
        }
        queue.submit(Some(enc.finish()));
        let px = readback_rgba16f_pixels(device, queue, &hdr_tex, 128, 128);
        let lit_px = px.iter().filter(|c| c[3] > 0.01).count();
        let max_lum = px
            .iter()
            .filter(|c| c[3] > 0.01)
            .map(|c| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / c[3].max(1e-4))
            .fold(0.0_f32, f32::max);
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        assert!(
            lit_px > 50 && max_lum > 0.85,
            "Coastal SurfRoller GGX droplets & porous foam must render brightly: lit_px={lit_px}, max_lum={max_lum:.3}"
        );
    }
}
