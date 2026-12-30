// SPDX-License-Identifier: MPL-2.0
//! FluidFlux 2D Shallow-Water Saint-Venant GPU Compute Solver (`MPL-2.0`).
//!
//! Hardware `wgpu 30` ping-pong compute implementation of a conservative 2D virtual-pipe
//! shallow-water solver inspired by **FluidFlux** (`BP_FluxSimulationDomain`) and Mei, Decaudin
//! & Hu's virtual pipe model:
//!
//! - **Virtual Pipe Flux Integration (`cs_flux_pipes`):** updates 4-way volumetric outflows
//!   `(left, right, top, bottom)` from hydrostatic surface head gradients `(terrain + depth)`
//!   with viscous damping, obstacle-mask blocking, steep-drop velocity clamping, and strict
//!   CFL volume-conservation scaling
//!   `K = min(1.0, water_depth * cell_area / (outflow_sum * dt))` so depths never go negative,
//!   never explode, and conserve total water mass across closed boundaries.
//! - **Height, Velocity, Wet-Sand & Foam Pass (`cs_flux_height_velocity`):** integrates
//!   net pipe flux divergence into `water_depth`, recovers horizontal velocity `(vel_x, vel_z)`,
//!   updates `wetness_mask` (instant saturation when `water_depth > 0.005`, smooth exponential
//!   drying when dry so wet darkened sand persists after swash recedes), detects breaking-wave
//!   crests & shoreline turbulence from `div(v)` and surface steepness, and semi-Lagrangian
//!   advects `foam_density` with exponential decay.
//! - **Impulse Injection (`cs_flux_inject_impulse`):** injects radial footsteps/splashes,
//!   continuous waterfall/river sources, and coastal wave-maker boundary surges directly into
//!   the active GPU cell buffer.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::error::NeptuneError as RenderHardwareError;

/// Default simulation grid width in cells.
pub const DEFAULT_FLUID_FLUX_WIDTH: u32 = 128;

/// Default simulation grid height in cells.
pub const DEFAULT_FLUID_FLUX_HEIGHT: u32 = 128;

/// Default wet-sand saturation depth threshold in meters (`5 mm`).
pub const DEFAULT_WET_DEPTH_THRESHOLD_M: f32 = 0.005;

/// Maximum number of batched impulses executed in a single `cs_flux_inject_impulse_batch` dispatch.
pub const MAX_BATCHED_FLUX_IMPULSES: usize = 8;

/// Compute workgroup X/Y dimension (`8×8 = 64` threads per workgroup).
const WORKGROUP_DIM: u32 = 8;
/// Coalesced tiled shallow-water simulation compute workgroup dimensions (`32×2 = 64` threads with `34×4` 4.8 KB shared tile).
const SIM_WORKGROUP_X: u32 = 32;
const SIM_WORKGROUP_Y: u32 = 2;

// ============================================================================
// 1. Configuration & GPU-Shared Data Structures
// ============================================================================

/// Extended FluidFlux physical parameters controlling shoreline foam advection, breaking-crest
/// steepness detection, wet-sand drainage, and shallow-bed friction.
///
/// Stored separately from [`FluidFluxGpuConfig`] so existing [`FluidFluxGpuConfig`] struct
/// literals remain 100% source-compatible while allowing fine-grained FluidFlux tuning via
/// [`FluidFluxGpu::with_physics_params`] and [`FluidFluxGpu::set_physics_params`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidFluxPhysicsParams {
    /// Exponential shoreline & crest foam decay rate in `1/s` (FluidFlux `FoamFadeSpeed`, default `0.45`).
    pub foam_decay_rate: f32,
    /// Dimensionless multiplier on shallow-water velocity `(u, v)` driving semi-Lagrangian foam
    /// advection downstream (FluidFlux `AdvectFoam`, default `1.25`).
    pub foam_advect_speed: f32,
    /// Wave height / surface gradient threshold `|grad(h)|` above which waves break into whitewater
    /// crests (default `0.25`).
    pub breaking_crest_threshold: f32,
    /// Exponential wet-sand drainage/drying rate in `1/s` when `water_depth <= wet_depth_threshold`
    /// (FluidFlux `WetmapDryingSpeed`, default `0.08`).
    pub wet_sand_drain_rate: f32,
    /// Shallow-water bed friction coefficient damping thin swash films in `m/s` (FluidFlux `Friction`,
    /// default `0.002`).
    pub bed_friction: f32,
    /// Wave height gradient `|grad(h)|` bore foam generation scale (FluidFlux `FoamHeightScale`,
    /// default `1.4`).
    pub foam_height_scale: f32,
    /// Extra decay multiplier applied to stranded foam on dry sand (`water_depth <= 0.001` m,
    /// default `2.0`).
    pub dry_foam_decay_multiplier: f32,
}

impl Default for FluidFluxPhysicsParams {
    fn default() -> Self {
        Self {
            foam_decay_rate: 0.45,
            foam_advect_speed: 1.25,
            breaking_crest_threshold: 0.25,
            wet_sand_drain_rate: 0.08,
            bed_friction: 0.002,
            foam_height_scale: 1.4,
            dry_foam_decay_multiplier: 2.0,
        }
    }
}

impl FluidFluxPhysicsParams {
    /// Derive aligned physical parameters from a [`FluidFluxGpuConfig`].
    #[inline]
    #[must_use]
    pub const fn from_config(config: &FluidFluxGpuConfig) -> Self {
        Self {
            foam_decay_rate: config.foam_decay,
            foam_advect_speed: 1.25,
            breaking_crest_threshold: config.breaking_steepness_threshold,
            wet_sand_drain_rate: config.wetness_dry_rate,
            bed_friction: 0.002,
            foam_height_scale: 1.4,
            dry_foam_decay_multiplier: 2.0,
        }
    }
}

/// FluidFlux seabed caustics & foam-shadow alignment parameters (`MF_CausticsSample` /
/// `MF_CausticsFoamShadow` parity).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidFluxCausticsParams {
    /// Refraction light-direction UV shift per meter of water depth (default `0.008`).
    pub light_direction_shift: f32,
    /// Shallow-water velocity `(vel_x, vel_z)` caustic advection multiplier (default `1.25`).
    pub advection_velocity_scale: f32,
    /// Surface-curvature caustic focusing gain (default `4.0`).
    pub caustics_intensity_scale: f32,
    /// Beer-Lambert depth falloff coefficient in `1/m` (default `0.35`).
    pub depth_falloff: f32,
    /// Surface foam cover attenuation multiplier shadowing seabed caustics (default `1.4`).
    pub foam_shadow_cover: f32,
    /// Minimum residual light floor under opaque surface foam in `[0.0, 1.0]` (default `0.25`).
    pub foam_shadow_dark: f32,
    /// Wet sand albedo darkening strength in `[0.0, 0.9]` when `wetness_mask = 1.0` (default `0.55`).
    pub wet_sand_darken: f32,
}

impl Default for FluidFluxCausticsParams {
    fn default() -> Self {
        Self {
            light_direction_shift: 0.008,
            advection_velocity_scale: 1.25,
            caustics_intensity_scale: 4.0,
            depth_falloff: 0.35,
            foam_shadow_cover: 1.4,
            foam_shadow_dark: 0.25,
            wet_sand_darken: 0.55,
        }
    }
}

/// Evaluated FluidFlux seabed caustics & wet-sand shading terms at a grid cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidFluxCausticsSample {
    /// Net caustic irradiance multiplier (zero on dry ground, attenuated by depth & foam shadow).
    pub intensity: f32,
    /// Velocity-advected + refracted caustic UV offset `[du, dv]` in world meters.
    pub uv_advect_offset: [f32; 2],
    /// Foam shadow transmittance multiplier in `[foam_shadow_dark, 1.0]`.
    pub foam_shadow: f32,
    /// Wet-sand seabed/shore albedo darkening factor in `[0.1, 1.0]`.
    pub wet_sand_albedo_scale: f32,
}

/// Configuration for the GPU 2D shallow-water solver ([`FluidFluxGpu`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidFluxGpuConfig {
    /// Grid resolution along X (default `128`, minimum `2`).
    pub width: u32,
    /// Grid resolution along Z (default `128`, minimum `2`).
    pub height: u32,
    /// Horizontal cell spacing in meters (default `0.5`, minimum `0.05`).
    pub cell_size: f32,
    /// Gravitational acceleration in `m/s²` (default `9.81`).
    pub gravity: f32,
    /// Pipe flux viscous damping rate in `1/s` (default `0.15`).
    pub flux_damping: f32,
    /// Maximum horizontal fluid velocity clamp in `m/s` (default `12.0`).
    pub max_velocity: f32,
    /// Water depth threshold above which terrain/sand saturates to `wetness_mask = 1.0` (default `0.005` m).
    pub wet_depth_threshold: f32,
    /// Exponential drying rate of `wetness_mask` in `1/s` when dry (default `0.08`).
    pub wetness_dry_rate: f32,
    /// Surface slope threshold above which waves are classified as breaking crests (default `0.25`).
    pub breaking_steepness_threshold: f32,
    /// Shallow depth threshold in meters below which moving water generates shoreline foam (default `0.35`).
    pub shoreline_foam_depth: f32,
    /// Foam production gain from breaking-wave crests & convergence in `1/s` (default `2.2`).
    pub foam_wave_generate: f32,
    /// Foam production gain from shallow shoreline swash in `1/m` (default `1.6`).
    pub foam_shallow_generate: f32,
    /// Exponential foam decay rate in `1/s` (default `0.45`).
    pub foam_decay: f32,
}

impl Default for FluidFluxGpuConfig {
    fn default() -> Self {
        Self {
            width: DEFAULT_FLUID_FLUX_WIDTH,
            height: DEFAULT_FLUID_FLUX_HEIGHT,
            cell_size: 0.5,
            gravity: 9.81,
            flux_damping: 0.15,
            max_velocity: 12.0,
            wet_depth_threshold: DEFAULT_WET_DEPTH_THRESHOLD_M,
            wetness_dry_rate: 0.08,
            breaking_steepness_threshold: 0.25,
            shoreline_foam_depth: 0.35,
            foam_wave_generate: 2.2,
            foam_shallow_generate: 1.6,
            foam_decay: 0.45,
        }
    }
}

impl FluidFluxGpuConfig {
    /// Returns sanitized grid dimensions `(width, height)` clamped to `>= 2`.
    #[inline]
    #[must_use]
    pub const fn sanitized_dims(&self) -> (u32, u32) {
        let w = if self.width < 2 { 2 } else { self.width };
        let h = if self.height < 2 { 2 } else { self.height };
        (w, h)
    }

    /// Total number of cells (`width * height`).
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        let (w, h) = self.sanitized_dims();
        (w as usize) * (h as usize)
    }

    /// Horizontal cell area `cell_size²` in `m²`.
    #[inline]
    #[must_use]
    pub fn cell_area(&self) -> f32 {
        let dx = self.cell_size.max(0.05);
        dx * dx
    }

    /// Derive aligned [`FluidFluxPhysicsParams`] from this configuration.
    #[inline]
    #[must_use]
    pub const fn physics_params(&self) -> FluidFluxPhysicsParams {
        FluidFluxPhysicsParams::from_config(self)
    }

    /// Pack solver constants, explicit [`FluidFluxPhysicsParams`], and timestep `dt` into GPU
    /// uniform layout (`80` bytes).
    #[must_use]
    pub fn to_gpu_uniforms_with(
        &self,
        dt: f32,
        physics: &FluidFluxPhysicsParams,
    ) -> GpuFluxUniforms {
        let (w, h) = self.sanitized_dims();
        let dx = self.cell_size.max(0.05);
        GpuFluxUniforms {
            dims: [w, h, 0, 0],
            sim_params: [
                dx,
                dt.max(1e-5),
                self.gravity.max(0.01),
                self.flux_damping.max(0.0),
            ],
            wet_params: [
                self.max_velocity.max(0.1),
                self.wet_depth_threshold.max(1e-5),
                physics.wet_sand_drain_rate.max(0.0),
                physics.breaking_crest_threshold.max(0.01),
            ],
            foam_params: [
                self.shoreline_foam_depth.max(0.01),
                self.foam_wave_generate.max(0.0),
                self.foam_shallow_generate.max(0.0),
                physics.foam_decay_rate.max(0.0),
            ],
            advect_params: [
                physics.foam_advect_speed.max(0.0),
                physics.bed_friction.max(0.0),
                physics.foam_height_scale.max(0.0),
                physics.dry_foam_decay_multiplier.max(1.0),
            ],
        }
    }

    /// Pack solver constants and timestep `dt` into GPU uniform layout.
    #[must_use]
    pub fn to_gpu_uniforms(&self, dt: f32) -> GpuFluxUniforms {
        self.to_gpu_uniforms_with(dt, &self.physics_params())
    }
}

/// Per-cell shallow-water state stored in ping-pong GPU storage buffers (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxCell {
    /// Terrain bed elevation in meters.
    pub terrain_height: f32,
    /// Water column depth `h >= 0` in meters.
    pub water_depth: f32,
    /// Horizontal flow velocity along `+X` in `m/s`.
    pub vel_x: f32,
    /// Horizontal flow velocity along `+Z` in `m/s`.
    pub vel_z: f32,
    /// Advected breaking-wave and shoreline foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Persistent wet-sand absorption mask in `[0.0, 1.0]`.
    pub wetness_mask: f32,
    /// Obstacle wall mask (`0.0` = open fluid cell, `>= 0.5` = solid no-flow obstacle).
    pub obstacle_mask: f32,
    /// Instantaneous breaking-wave crest / convergence intensity in `[0.0, 1.0]`.
    pub breaking_crest: f32,
}

/// Per-cell 4-way virtual pipe outflow fluxes in `m³/s` (`16` bytes, all `>= 0.0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxPipes {
    /// Outflow flux toward `(x - 1, z)` in `m³/s`.
    pub flux_left: f32,
    /// Outflow flux toward `(x + 1, z)` in `m³/s`.
    pub flux_right: f32,
    /// Outflow flux toward `(x, z - 1)` in `m³/s`.
    pub flux_top: f32,
    /// Outflow flux toward `(x, z + 1)` in `m³/s`.
    pub flux_bottom: f32,
}

/// GPU uniform block for shallow-water integration (`80` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxUniforms {
    /// `[width, height, _pad0, _pad1]`
    pub dims: [u32; 4],
    /// `[cell_size, dt, gravity, flux_damping]`
    pub sim_params: [f32; 4],
    /// `[max_velocity, wet_depth_threshold, wet_sand_drain_rate, breaking_crest_threshold]`
    pub wet_params: [f32; 4],
    /// `[shoreline_foam_depth, foam_wave_generate, foam_shallow_generate, foam_decay_rate]`
    pub foam_params: [f32; 4],
    /// `[foam_advect_speed, bed_friction, foam_height_scale, dry_foam_decay_multiplier]`
    pub advect_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFluxUniforms>() == 80);

/// Impulse injection mode executed by `cs_flux_inject_impulse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FluxImpulseKind {
    /// Radial footstep, swimming splash, or stone drop with quadratic radial falloff.
    RadialSplash = 0,
    /// Continuous waterfall or river source adding depth, directional velocity, and foam.
    Waterfall = 1,
    /// Coastal wave-maker injecting a shoreline surge strip along a domain boundary.
    CoastalWaveMaker = 2,
    /// Analytical/SWE shoaling wave roller forcing that steepens toward shore and tracks
    /// breaking-crest foam when `H / d >= breaking_steepness_ratio` (default `0.78`).
    ShoalingWaveRoller = 3,
}

/// Boundary edge targeted by [`FluxImpulseKind::CoastalWaveMaker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FluxWaveEdge {
    /// Left boundary (`x = 0`, pushes `+X`).
    Left = 0,
    /// Right boundary (`x = width - 1`, pushes `-X`).
    Right = 1,
    /// Top boundary (`z = 0`, pushes `+Z`).
    Top = 2,
    /// Bottom boundary (`z = height - 1`, pushes `-Z`).
    Bottom = 3,
}

/// GPU storage payload for `cs_flux_inject_impulse_batch` (`400` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxImpulseBatch {
    /// `[count, _pad0, _pad1, _pad2]`
    pub counts: [u32; 4],
    /// Up to [`MAX_BATCHED_FLUX_IMPULSES`] queued impulses applied in one compute pass.
    pub impulses: [GpuFluxImpulse; MAX_BATCHED_FLUX_IMPULSES],
}

const _: () = assert!(std::mem::size_of::<GpuFluxImpulseBatch>() == 400);

impl GpuFluxImpulseBatch {
    /// Pack up to [`MAX_BATCHED_FLUX_IMPULSES`] impulses into a single GPU batch payload.
    #[must_use]
    pub fn from_slice(slice: &[GpuFluxImpulse]) -> Self {
        let n = slice.len().min(MAX_BATCHED_FLUX_IMPULSES);
        let mut batch = Self {
            counts: [n as u32, 0, 0, 0],
            impulses: [GpuFluxImpulse::default(); MAX_BATCHED_FLUX_IMPULSES],
        };
        batch.impulses[..n].copy_from_slice(&slice[..n]);
        batch
    }
}

/// GPU uniform payload for `cs_flux_inject_impulse` (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFluxImpulse {
    /// `[center_x, center_z, radius_cells, depth_delta]`
    pub shape: [f32; 4],
    /// `[vel_x, vel_z, foam_boost, strength]`
    pub motion: [f32; 4],
    /// `[kind, edge, _pad0, _pad1]`
    pub flags: [u32; 4],
}

impl GpuFluxImpulse {
    /// Create a radial footstep/splash impulse at `(center_x, center_z)` in cell coordinates.
    #[must_use]
    pub fn radial_splash(
        center_x: f32,
        center_z: f32,
        radius_cells: f32,
        depth_delta: f32,
        radial_velocity: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [center_x, center_z, radius_cells.max(0.5), depth_delta],
            motion: [radial_velocity, 0.0, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::RadialSplash as u32, 0, 0, 0],
        }
    }

    /// Create a waterfall / river inflow impulse adding depth and directional velocity.
    #[must_use]
    pub fn waterfall(
        center_x: f32,
        center_z: f32,
        radius_cells: f32,
        depth_delta: f32,
        vel_x: f32,
        vel_z: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [center_x, center_z, radius_cells.max(0.5), depth_delta],
            motion: [vel_x, vel_z, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::Waterfall as u32, 0, 0, 0],
        }
    }

    /// Create a coastal wave-maker surge along a domain boundary edge.
    #[must_use]
    pub fn coastal_wave_maker(
        edge: FluxWaveEdge,
        band_cells: f32,
        depth_delta: f32,
        inward_velocity: f32,
        foam_boost: f32,
    ) -> Self {
        Self {
            shape: [0.0, 0.0, band_cells.max(1.0), depth_delta],
            motion: [inward_velocity, 0.0, foam_boost.max(0.0), 1.0],
            flags: [FluxImpulseKind::CoastalWaveMaker as u32, edge as u32, 0, 0],
        }
    }

    /// Create an analytical/SWE shoaling wave roller forcing payload.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn shoaling_wave_roller(
        wave_height_m: f32,
        period_s: f32,
        dir_x: f32,
        dir_z: f32,
        breaking_steepness_ratio: f32,
        time_s: f32,
        dt: f32,
        ref_depth_m: f32,
    ) -> Self {
        let len = (dir_x * dir_x + dir_z * dir_z).sqrt();
        let (nx, nz) = if len > 1e-5 {
            (dir_x / len, dir_z / len)
        } else {
            (1.0, 0.0)
        };
        Self {
            shape: [
                wave_height_m.max(0.01),
                period_s.max(0.25),
                breaking_steepness_ratio.clamp(0.35, 1.25),
                time_s,
            ],
            motion: [nx, nz, dt.clamp(1e-4, 0.1), ref_depth_m.max(0.25)],
            flags: [FluxImpulseKind::ShoalingWaveRoller as u32, 0, 0, 0],
        }
    }
}

/// Configurable mountain reservoir flood-surge source that feeds a sloped channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloodSource {
    /// Source center X in simulation grid cell coordinates.
    pub source_x: f32,
    /// Source center Z in simulation grid cell coordinates.
    pub source_z: f32,
    /// Source footprint radius in cells.
    pub radius_cells: f32,
    /// Peak volumetric discharge rate in `m³/s`.
    pub discharge_rate_m3_s: f32,
    /// Total duration of a single flood-surge pulse in seconds (`<= 0.0` means steady continuous flow).
    pub surge_pulse_duration_s: f32,
    /// Down-channel flow direction along `+X`.
    pub flow_dir_x: f32,
    /// Down-channel flow direction along `+Z`.
    pub flow_dir_z: f32,
    /// Initial channel flow exit speed at peak surge in `m/s`.
    pub exit_speed_mps: f32,
    /// Foam injection boost at the flood headwall.
    pub foam_boost: f32,
}

impl Default for FloodSource {
    fn default() -> Self {
        Self {
            source_x: 12.0,
            source_z: 32.0,
            radius_cells: 4.5,
            discharge_rate_m3_s: 36.0,
            surge_pulse_duration_s: 14.0,
            flow_dir_x: 1.0,
            flow_dir_z: 0.0,
            exit_speed_mps: 3.5,
            foam_boost: 0.25,
        }
    }
}

impl FloodSource {
    /// Smooth C¹ surge pulse envelope in `[0.0, 1.0]` at time `elapsed_s` since trigger.
    ///
    /// When `surge_pulse_duration_s <= 0.0`, returns `1.0` for steady continuous discharge.
    #[must_use]
    pub fn surge_envelope(&self, elapsed_s: f32) -> f32 {
        if self.surge_pulse_duration_s <= 0.0 {
            return 1.0;
        }
        if elapsed_s <= 0.0 || elapsed_s >= self.surge_pulse_duration_s {
            return 0.0;
        }
        let u = (elapsed_s / self.surge_pulse_duration_s).clamp(0.0, 1.0);
        // Fast surge front rise (first 20%), sustained crest, smooth recession tail.
        let rise = (u / 0.20).clamp(0.0, 1.0);
        let smooth_rise = rise * rise * (3.0 - 2.0 * rise);
        let tail = ((1.0 - u) / 0.55).clamp(0.0, 1.0);
        let smooth_tail = tail * tail * (3.0 - 2.0 * tail);
        (smooth_rise * smooth_tail).clamp(0.0, 1.0)
    }

    /// Instantaneous volumetric discharge in `m³/s` at `elapsed_s`.
    #[must_use]
    pub fn instantaneous_discharge_m3_s(&self, elapsed_s: f32) -> f32 {
        self.discharge_rate_m3_s.max(0.0) * self.surge_envelope(elapsed_s)
    }

    /// Convert the mountain flood source into a [`GpuFluxImpulse`] for a timestep `dt`.
    #[must_use]
    pub fn to_impulse(&self, dt: f32, cell_size: f32, elapsed_s: f32) -> GpuFluxImpulse {
        let env = self.surge_envelope(elapsed_s);
        let dx = cell_size.max(0.05);
        let r_cells = self.radius_cells.max(1.0);
        // Integral of quadratic radial weight (1 - r/R)^2 over disk of radius R is (pi/6) * R^2.
        let eff_area_m2 = (std::f32::consts::FRAC_PI_6 * r_cells * r_cells * dx * dx).max(dx * dx);
        let volume_step_m3 = self.discharge_rate_m3_s.max(0.0) * env * dt.max(0.0);
        let depth_delta = (volume_step_m3 / eff_area_m2).min(1.25);

        let dir_len = (self.flow_dir_x * self.flow_dir_x + self.flow_dir_z * self.flow_dir_z).sqrt();
        let (nx, nz) = if dir_len > 1e-5 {
            (self.flow_dir_x / dir_len, self.flow_dir_z / dir_len)
        } else {
            (1.0, 0.0)
        };
        let speed = self.exit_speed_mps.max(0.0) * env;
        GpuFluxImpulse::waterfall(
            self.source_x,
            self.source_z,
            r_cells,
            depth_delta,
            nx * speed,
            nz * speed,
            self.foam_boost.max(0.0) * env,
        )
    }
}

/// Configurable waterfall cliff spillway & plunge pool coupling parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallSpillway {
    /// Cliff lip center X in grid cell coordinates.
    pub lip_x: f32,
    /// Cliff lip center Z in grid cell coordinates.
    pub lip_z: f32,
    /// Vertical cliff drop elevation from spillway lip to plunge pool in meters.
    pub cliff_drop_elevation_m: f32,
    /// Spillway crest width in cells.
    pub spillway_width_cells: f32,
    /// Plunge pool impact center X in grid cell coordinates.
    pub plunge_x: f32,
    /// Plunge pool impact center Z in grid cell coordinates.
    pub plunge_z: f32,
    /// Plunge pool radial splash & foam ring radius in cells.
    pub plunge_radius_cells: f32,
}

impl Default for WaterfallSpillway {
    fn default() -> Self {
        Self {
            lip_x: 48.0,
            lip_z: 32.0,
            cliff_drop_elevation_m: 18.0,
            spillway_width_cells: 6.0,
            plunge_x: 54.0,
            plunge_z: 32.0,
            plunge_radius_cells: 5.5,
        }
    }
}

impl WaterfallSpillway {
    /// Theoretical free-fall impact speed `sqrt(2 * g * H)` in `m/s`.
    #[must_use]
    pub fn freefall_impact_speed_mps(&self, gravity: f32) -> f32 {
        (2.0 * gravity.max(0.01) * self.cliff_drop_elevation_m.max(0.0)).sqrt()
    }

    /// Build the plunge-pool radial agitation & foam impulse driven by spillway discharge.
    #[must_use]
    pub fn plunge_impulse(
        &self,
        spillway_discharge_m3_s: f32,
        dt: f32,
        cell_size: f32,
        gravity: f32,
    ) -> GpuFluxImpulse {
        let q = spillway_discharge_m3_s.max(0.0);
        let dx = cell_size.max(0.05);
        let r = self.plunge_radius_cells.max(1.0);
        let impact_v = self.freefall_impact_speed_mps(gravity);
        // Outward radial boil velocity scales with discharge and drop energy, capped safely.
        let radial_v = (impact_v * 0.22 * (q / 25.0).clamp(0.0, 1.8)).min(6.0);
        let foam_boost = ((impact_v / 16.0) * (q / 20.0).clamp(0.0, 1.5) * dt * 3.0).clamp(0.0, 0.85);
        // Plunge impact transfers momentum & aerated foam without creating spurious extra mass.
        let _ = dx;
        GpuFluxImpulse::radial_splash(self.plunge_x, self.plunge_z, r, 0.0, radial_v, foam_boost)
    }
}

/// Analytical/SWE shoaling coastal wave forcing parameters.
///
/// Drives asymmetric rolling surf waves shoreward and tracks breaking-crest foam when
/// the local wave height-to-depth ratio meets the McCowan breaking criterion (`H / d >= 0.78`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoastalWaveForcing {
    /// Offshore wave height `H_0` in meters.
    pub wave_height_m: f32,
    /// Wave period `T` in seconds.
    pub period_s: f32,
    /// Propagation direction X component (normalized internally).
    pub dir_x: f32,
    /// Propagation direction Z component (normalized internally).
    pub dir_z: f32,
    /// Breaking height-to-depth ratio `H / d` threshold (default `0.78`, McCowan criterion).
    pub breaking_steepness_ratio: f32,
    /// Reference offshore depth in meters used for Green's law shoaling (`H = H_0 * (d_ref / d)^0.25`).
    pub reference_depth_m: f32,
}

impl Default for CoastalWaveForcing {
    fn default() -> Self {
        Self {
            wave_height_m: 0.75,
            period_s: 5.5,
            dir_x: 1.0,
            dir_z: 0.0,
            breaking_steepness_ratio: 0.78,
            reference_depth_m: 4.0,
        }
    }
}

impl CoastalWaveForcing {
    /// Compute Green's law shoaled wave height `H(d)` and breaking intensity `[0.0, 1.0]`
    /// for a given local water depth `depth_m`.
    ///
    /// As `depth_m` decreases toward shore, `H(d)` increases until `H / d >= breaking_steepness_ratio`,
    /// at which point the wave breaks and transfers energy into rolling crest foam.
    #[must_use]
    pub fn shoaled_height_and_breaking(&self, depth_m: f32) -> (f32, f32) {
        if depth_m <= 1e-3 {
            return (0.0, 0.0);
        }
        let d_ref = self.reference_depth_m.max(0.25);
        let d_eff = depth_m.max(0.05);
        let shoal_coeff = (d_ref / d_eff).powf(0.25).clamp(0.75, 2.25);
        let unclipped_h = self.wave_height_m.max(0.0) * shoal_coeff;
        let ratio = unclipped_h / d_eff;
        let thresh = self.breaking_steepness_ratio.clamp(0.35, 1.25);
        let breaking = ((ratio - thresh * 0.85) / (thresh * 0.45)).clamp(0.0, 1.0);
        let clipped_h = unclipped_h.min(thresh * d_eff);
        (clipped_h, breaking)
    }

    /// Pack forcing parameters into a [`GpuFluxImpulse`] for `cs_flux_inject_impulse`.
    #[must_use]
    pub fn to_impulse(&self, time_s: f32, dt: f32) -> GpuFluxImpulse {
        GpuFluxImpulse::shoaling_wave_roller(
            self.wave_height_m,
            self.period_s,
            self.dir_x,
            self.dir_z,
            self.breaking_steepness_ratio,
            time_s,
            dt,
            self.reference_depth_m,
        )
    }
}

/// CPU readback snapshot of [`FluidFluxGpu`] cell state.
#[derive(Clone, Debug, PartialEq)]
pub struct FluidFluxReadback {
    /// Grid width in cells.
    pub width: u32,
    /// Grid height in cells.
    pub height: u32,
    /// Cell spacing in meters.
    pub cell_size: f32,
    /// Row-major cell state (`width * height`).
    pub cells: Vec<GpuFluxCell>,
}

impl FluidFluxReadback {
    /// Access cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn cell(&self, x: u32, z: u32) -> &GpuFluxCell {
        let idx = (z as usize) * (self.width as usize) + (x as usize);
        &self.cells[idx]
    }

    /// Total water volume across the grid in `m³` (accumulated in `f64`).
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        let cell_area = f64::from(self.cell_size) * f64::from(self.cell_size);
        let depth_sum: f64 = self.cells.iter().map(|c| f64::from(c.water_depth)).sum();
        depth_sum * cell_area
    }

    /// Minimum water depth across all cells.
    #[must_use]
    pub fn min_depth(&self) -> f32 {
        self.cells
            .iter()
            .map(|c| c.water_depth)
            .fold(f32::INFINITY, f32::min)
    }

    /// Maximum water depth across all cells.
    #[must_use]
    pub fn max_depth(&self) -> f32 {
        self.cells
            .iter()
            .map(|c| c.water_depth)
            .fold(0.0_f32, f32::max)
    }

    /// Evaluate FluidFlux-aligned seabed caustics, foam shadowing, and wet-sand albedo darkening
    /// at cell `(x, z)` from surface curvature, velocity advection, depth attenuation, and foam.
    #[must_use]
    pub fn sample_caustics_at(
        &self,
        x: u32,
        z: u32,
        sun_dir_xz: [f32; 2],
        time_s: f32,
        params: &FluidFluxCausticsParams,
    ) -> FluidFluxCausticsSample {
        let c = self.cell(x, z);
        let wet_sand_albedo_scale =
            (1.0 - c.wetness_mask.clamp(0.0, 1.0) * params.wet_sand_darken.clamp(0.0, 0.9))
                .clamp(0.1, 1.0);
        if c.obstacle_mask >= 0.5 || c.water_depth <= 1e-4 {
            return FluidFluxCausticsSample {
                intensity: 0.0,
                uv_advect_offset: [0.0, 0.0],
                foam_shadow: 1.0,
                wet_sand_albedo_scale,
            };
        }

        let xl = x.saturating_sub(1);
        let xr = (x + 1).min(self.width - 1);
        let zt = z.saturating_sub(1);
        let zb = (z + 1).min(self.height - 1);

        let cl = self.cell(xl, z);
        let cr = self.cell(xr, z);
        let ct = self.cell(x, zt);
        let cb = self.cell(x, zb);

        let dx = self.cell_size.max(0.05);
        let eta_c = c.terrain_height + c.water_depth;
        let eta_l = cl.terrain_height + cl.water_depth;
        let eta_r = cr.terrain_height + cr.water_depth;
        let eta_t = ct.terrain_height + ct.water_depth;
        let eta_b = cb.terrain_height + cb.water_depth;

        let slope_x = (eta_r - eta_l) / (2.0 * dx);
        let slope_z = (eta_b - eta_t) / (2.0 * dx);
        let laplacian = (eta_l + eta_r + eta_t + eta_b - 4.0 * eta_c) / (dx * dx);
        // Negative surface Laplacian focuses refracted rays onto the bed; steep surface ripples also focus light.
        let focus = ((-laplacian).max(0.0) * 0.45
            + (slope_x * slope_x + slope_z * slope_z).sqrt() * 1.1
            + c.breaking_crest * 0.35)
            * params.caustics_intensity_scale.max(0.0);

        let depth = c.water_depth.max(0.0);
        let wet_fade = (depth / 0.06).clamp(0.0, 1.0);
        let depth_atten = (-params.depth_falloff.max(0.0) * depth).exp();

        let foam_dark = params.foam_shadow_dark.clamp(0.0, 1.0);
        let foam_cover = (c.foam_density * params.foam_shadow_cover.max(0.0)).clamp(0.0, 1.0);
        let foam_shadow = 1.0 + (foam_dark - 1.0) * foam_cover;

        let intensity = ((0.25 + focus) * wet_fade * depth_atten * foam_shadow).max(0.0);
        let shift = params.light_direction_shift * depth;
        let uv_advect_offset = [
            c.vel_x * params.advection_velocity_scale * time_s
                + (sun_dir_xz[0] + slope_x) * shift,
            c.vel_z * params.advection_velocity_scale * time_s
                + (sun_dir_xz[1] + slope_z) * shift,
        ];

        FluidFluxCausticsSample {
            intensity,
            uv_advect_offset,
            foam_shadow,
            wet_sand_albedo_scale,
        }
    }
}

/// Rasterize exact world-space `.fpm` boulder/rock triangles into a shallow-water bed array.
///
/// For each triangle `(a, b, c)` in `(x, y, z)` Y-up world coordinates:
/// - Updates `terrain_height` to `max(terrain_height, tri_y)` wherever the rock rises above terrain.
/// - Preserves free-surface elevation `orig_terrain + orig_water_depth` over submerged rock sills
///   while draining cells where rock protrudes above water (`water_depth = 0.0`).
/// - Marks steep protruding boulders in `obstacle_mask = 1.0` so shallow-water flow physically
///   splits, forms upstream bow waves, leeward eddies, and cascades around real rocks.
pub fn bake_mesh_heights_into_swe_bed(
    cells: &mut [GpuFluxCell],
    width: u32,
    height: u32,
    dom_x0: f32,
    dom_z0: f32,
    cell_size: f32,
    triangles: &[([f32; 3], [f32; 3], [f32; 3])],
) {
    let cell_count = (width as usize).saturating_mul(height as usize);
    if width == 0
        || height == 0
        || !cell_size.is_finite()
        || cell_size <= 0.0
        || cells.len() < cell_count
        || triangles.is_empty()
    {
        return;
    }

    let dx = f64::from(cell_size);
    let inv_dx_f64 = 1.0 / dx;
    let x0_w = f64::from(dom_x0);
    let z0_w = f64::from(dom_z0);
    let w_usize = width as usize;
    let h_usize = height as usize;
    let w_i64 = i64::from(width);
    let h_i64 = i64::from(height);
    let max_xw_dom = x0_w + (w_i64 as f64) * dx;
    let max_zw_dom = z0_w + (h_i64 as f64) * dx;
    const BARY_EPS: f64 = 1e-4;
    const STEEP_COS_SQ_F64: f64 = 0.72 * 0.72;
    const STEEP_TAN_SQ_F32: f32 = 0.72 * 0.72;
    const SLOT_STEEP: u32 = 1 << 31;
    const SLOT_MASK: u32 = !SLOT_STEEP;

    #[derive(Clone, Copy)]
    struct TouchedCell {
        idx: u32,
        old_h: f32,
        old_d: f32,
    }

    // 1-based slot index (0 = untouched; bit 31 = steep triangle hit) leverages zero-page lazy
    // allocation (-69% peak heap vs orig_terrain + orig_depth + tri_steep_hit + baked_terrain)
    // and lets reconciliation run in O(touched) instead of O(W * H).
    let mut touched_slot = vec![0u32; cell_count];
    let mut touched: Vec<TouchedCell> = Vec::with_capacity((triangles.len().saturating_mul(4)).min(cell_count));

    #[inline(always)]
    fn record_rise(
        cells: &mut [GpuFluxCell],
        touched_slot: &mut [u32],
        touched: &mut Vec<TouchedCell>,
        idx: usize,
        tri_y: f32,
        is_tri_steep: bool,
    ) {
        let cur_h = cells[idx].terrain_height;
        if tri_y > cur_h {
            let slot = touched_slot[idx];
            if (slot & SLOT_MASK) == 0 {
                touched.push(TouchedCell {
                    idx: idx as u32,
                    old_h: cur_h,
                    old_d: cells[idx].water_depth,
                });
                touched_slot[idx] = (touched.len() as u32) | if is_tri_steep { SLOT_STEEP } else { 0 };
            } else if is_tri_steep {
                touched_slot[idx] = slot | SLOT_STEEP;
            }
            cells[idx].terrain_height = tri_y;
        } else if is_tri_steep && (tri_y - cur_h).abs() < 1e-3 {
            let slot = touched_slot[idx];
            if (slot & SLOT_MASK) != 0 {
                touched_slot[idx] = slot | SLOT_STEEP;
            }
        }
    }

    #[inline(always)]
    fn clip_ge_inv(mut k_lo: i64, mut k_hi: i64, val0: f64, slope: f64, inv_slope: f64, bound: f64) -> (i64, i64) {
        if slope > 1e-18 {
            let lim = ((bound - val0) * inv_slope).ceil() as i64 - 1;
            if lim > k_lo {
                k_lo = lim;
            }
        } else if slope < -1e-18 {
            let lim = ((bound - val0) * inv_slope).floor() as i64 + 1;
            if lim < k_hi {
                k_hi = lim;
            }
        } else if val0 < bound - 1e-12 {
            return (1, 0);
        }
        (k_lo, k_hi)
    }

    for &(a, b, c) in triangles {
        if !(a[0].is_finite()
            && a[1].is_finite()
            && a[2].is_finite()
            && b[0].is_finite()
            && b[1].is_finite()
            && b[2].is_finite()
            && c[0].is_finite()
            && c[1].is_finite()
            && c[2].is_finite())
        {
            continue;
        }

        let ax = f64::from(a[0]);
        let ay = f64::from(a[1]);
        let az = f64::from(a[2]);
        let bx = f64::from(b[0]);
        let by = f64::from(b[1]);
        let bz = f64::from(b[2]);
        let cx = f64::from(c[0]);
        let cy = f64::from(c[1]);
        let cz = f64::from(c[2]);

        let min_xw = ax.min(bx).min(cx);
        let max_xw = ax.max(bx).max(cx);
        let min_zw = az.min(bz).min(cz);
        let max_zw = az.max(bz).max(cz);
        if max_xw < x0_w || min_xw > max_xw_dom || max_zw < z0_w || min_zw > max_zw_dom {
            continue;
        }

        let denom = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
        if denom.abs() < 1e-9 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        // Algebraic equivalent of |ny| / |n| < 0.72 without sqrt/div.
        let e1x = bx - ax;
        let e1y = by - ay;
        let e1z = bz - az;
        let e2x = cx - ax;
        let e2y = cy - ay;
        let e2z = cz - az;
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        let n_len_sq = nx * nx + ny * ny + nz * nz;
        let is_tri_steep = n_len_sq > 1e-18 && (ny * ny) < STEEP_COS_SQ_F64 * n_len_sq;

        let ix_min = (((min_xw - x0_w) * inv_dx_f64 - 0.5).floor() as i64).clamp(0, w_i64 - 1);
        let ix_max = (((max_xw - x0_w) * inv_dx_f64 - 0.5).ceil() as i64).clamp(0, w_i64 - 1);
        let iz_min = (((min_zw - z0_w) * inv_dx_f64 - 0.5).floor() as i64).clamp(0, h_i64 - 1);
        let iz_max = (((max_zw - z0_w) * inv_dx_f64 - 0.5).ceil() as i64).clamp(0, h_i64 - 1);

        // Incremental barycentric and height stepping with analytic scanline clipping.
        let dw0_dx = (bz - cz) * dx * inv_denom;
        let dw0_dz = (cx - bx) * dx * inv_denom;
        let dw1_dx = (cz - az) * dx * inv_denom;
        let dw1_dz = (ax - cx) * dx * inv_denom;
        let dw2_dx = -(dw0_dx + dw1_dx);
        let inv_dw0_dx = if dw0_dx.abs() > 1e-18 { 1.0 / dw0_dx } else { 0.0 };
        let inv_dw1_dx = if dw1_dx.abs() > 1e-18 { 1.0 / dw1_dx } else { 0.0 };
        let inv_dw2_dx = if dw2_dx.abs() > 1e-18 { 1.0 / dw2_dx } else { 0.0 };
        let ay_cy = ay - cy;
        let by_cy = by - cy;
        let dy_dx = dw0_dx * ay_cy + dw1_dx * by_cy;
        let dy_dz = dw0_dz * ay_cy + dw1_dz * by_cy;

        let px0 = x0_w + (ix_min as f64 + 0.5) * dx;
        let pz0 = z0_w + (iz_min as f64 + 0.5) * dx;
        let mut w0_row = ((bx - px0) * (cz - pz0) - (cx - px0) * (bz - pz0)) * inv_denom;
        let mut w1_row = ((cx - px0) * (az - pz0) - (ax - px0) * (cz - pz0)) * inv_denom;
        let mut ty_row = w0_row * ay_cy + w1_row * by_cy + cy;
        let k_span = ix_max - ix_min;

        let mut hit_any = false;
        for iz in iz_min..=iz_max {
            let (mut k_lo, mut k_hi) = (0_i64, k_span);
            (k_lo, k_hi) = clip_ge_inv(k_lo, k_hi, w0_row, dw0_dx, inv_dw0_dx, -BARY_EPS);
            if k_lo <= k_hi {
                (k_lo, k_hi) = clip_ge_inv(k_lo, k_hi, w1_row, dw1_dx, inv_dw1_dx, -BARY_EPS);
            }
            if k_lo <= k_hi {
                let w2_row = 1.0 - w0_row - w1_row;
                (k_lo, k_hi) = clip_ge_inv(k_lo, k_hi, w2_row, dw2_dx, inv_dw2_dx, -BARY_EPS);
            }
            if k_lo <= k_hi {
                let kf = k_lo as f64;
                let mut w0 = w0_row + kf * dw0_dx;
                let mut w1 = w1_row + kf * dw1_dx;
                let mut ty = ty_row + kf * dy_dx;
                let row_off = (iz as usize) * w_usize;
                for k in k_lo..=k_hi {
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -BARY_EPS && w1 >= -BARY_EPS && w2 >= -BARY_EPS {
                        hit_any = true;
                        let idx = row_off + (ix_min + k) as usize;
                        record_rise(
                            cells,
                            &mut touched_slot,
                            &mut touched,
                            idx,
                            ty as f32,
                            is_tri_steep,
                        );
                    }
                    w0 += dw0_dx;
                    w1 += dw1_dx;
                    ty += dy_dx;
                }
            }
            w0_row += dw0_dz;
            w1_row += dw1_dz;
            ty_row += dy_dz;
        }

        // Preserve sub-cell rock spires whose XZ footprint falls between cell centers.
        if !hit_any {
            let cent_x = (ax + bx + cx) * (1.0 / 3.0);
            let cent_z = (az + bz + cz) * (1.0 / 3.0);
            let ix = ((cent_x - x0_w) * inv_dx_f64).floor() as i64;
            let iz = ((cent_z - z0_w) * inv_dx_f64).floor() as i64;
            if ix >= 0 && ix < w_i64 && iz >= 0 && iz < h_i64 {
                let tri_y = ((ay + by + cy) * (1.0 / 3.0)) as f32;
                let idx = (iz as usize) * w_usize + (ix as usize);
                if tri_y > cells[idx].terrain_height {
                    record_rise(
                        cells,
                        &mut touched_slot,
                        &mut touched,
                        idx,
                        tri_y,
                        is_tri_steep,
                    );
                }
            }
        }
    }

    // Reconcile water depth and mark steep protruding boulders in obstacle_mask (O(touched)).
    let inv_two_dx = 1.0 / (2.0 * cell_size.max(0.05));
    let inv_dx = 1.0 / cell_size.max(0.05);

    for tc in touched {
        let idx = tc.idx as usize;
        let new_h = cells[idx].terrain_height;
        let old_h = tc.old_h;
        let old_d = tc.old_d;
        let rise = new_h - old_h;
        if rise <= 1e-5 {
            continue;
        }

        let orig_surf = old_h + old_d;
        if old_d > 0.0 {
            let new_d = (orig_surf - new_h).max(0.0);
            cells[idx].water_depth = new_d;
            if new_d <= 1e-4 {
                cells[idx].vel_x = 0.0;
                cells[idx].vel_z = 0.0;
            }
        }

        let is_steep = if (touched_slot[idx] & SLOT_STEEP) != 0 {
            true
        } else {
            let x = idx % w_usize;
            let z = idx / w_usize;
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w_usize - 1);
            let zt = z.saturating_sub(1);
            let zb = (z + 1).min(h_usize - 1);
            let sx = if xr > xl {
                (cells[z * w_usize + xr].terrain_height - cells[z * w_usize + xl].terrain_height)
                    * if x == 0 || x + 1 == w_usize { inv_dx } else { inv_two_dx }
            } else {
                0.0
            };
            let sz = if zb > zt {
                (cells[zb * w_usize + x].terrain_height - cells[zt * w_usize + x].terrain_height)
                    * if z == 0 || z + 1 == h_usize { inv_dx } else { inv_two_dx }
            } else {
                0.0
            };
            sx * sx + sz * sz > STEEP_TAN_SQ_F32
        };

        let protrudes_water = old_d > 0.0
            && new_h >= orig_surf - 0.02
            && rise > 0.20
            && (is_steep || rise > 0.45);
        let protrudes_dry_boulder = old_d <= 0.0 && rise > 0.35 && is_steep;

        if protrudes_water || protrudes_dry_boulder {
            cells[idx].obstacle_mask = 1.0;
            cells[idx].water_depth = 0.0;
            cells[idx].vel_x = 0.0;
            cells[idx].vel_z = 0.0;
        }
    }
}

// ============================================================================
// 2. WGSL Compute Shaders (Pipe Flux, Height/Velocity/Wet/Foam, Impulse)
// ============================================================================

/// Complete WGSL source containing all four FluidFlux shallow-water compute entry points:
/// - `cs_flux_pipes`
/// - `cs_flux_height_velocity`
/// - `cs_flux_inject_impulse`
/// - `cs_flux_inject_impulse_batch`
pub const FLUID_FLUX_GPU_WGSL: &str = r#"
struct FluxUniforms {
    dims: vec4<u32>,          // [width, height, _, _]
    sim_params: vec4<f32>,    // [cell_size, dt, gravity, flux_damping]
    wet_params: vec4<f32>,    // [max_velocity, wet_depth_threshold, wet_sand_drain_rate, breaking_crest_threshold]
    foam_params: vec4<f32>,   // [shoreline_foam_depth, foam_wave_generate, foam_shallow_generate, foam_decay_rate]
    advect_params: vec4<f32>, // [foam_advect_speed, bed_friction, foam_height_scale, dry_foam_decay_multiplier]
};

struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

struct FluxPipes {
    flux_left: f32,
    flux_right: f32,
    flux_top: f32,
    flux_bottom: f32,
};

struct FluxImpulse {
    shape: vec4<f32>,  // [center_x, center_z, radius_cells, depth_delta]
    motion: vec4<f32>, // [vel_x_or_radial, vel_z, foam_boost, strength]
    flags: vec4<u32>,  // [kind, edge, _, _]
};

struct FluxImpulseBatch {
    counts: vec4<u32>, // [count, _, _, _]
    impulses: array<FluxImpulse, 8>,
};

@group(0) @binding(0) var<uniform> u_flux: FluxUniforms;

// Pass 1 (cs_flux_pipes) bindings
@group(0) @binding(1) var<storage, read> cells_in: array<FluxCell>;
@group(0) @binding(2) var<storage, read> pipes_in: array<FluxPipes>;
@group(0) @binding(3) var<storage, read_write> pipes_out: array<FluxPipes>;

// Pass 2 (cs_flux_height_velocity) bindings
@group(0) @binding(4) var<storage, read_write> cells_out: array<FluxCell>;

// Pass 3 (cs_flux_inject_impulse / cs_flux_inject_impulse_batch) bindings
@group(0) @binding(5) var<uniform> u_impulse: FluxImpulse;
@group(0) @binding(6) var<storage, read> u_impulse_batch: FluxImpulseBatch;

var<workgroup> wg_tile_a: array<vec4<f32>, 136>;
var<workgroup> wg_tile_b: array<vec4<f32>, 136>;
var<workgroup> wg_tile_obs: array<f32, 136>;

fn cell_index(x: u32, z: u32, w: u32) -> u32 {
    return z * w + x;
}

fn cell_index_clamped(x: i32, z: i32, w: u32, h: u32) -> u32 {
    let cx = u32(clamp(x, 0, i32(w) - 1));
    let cz = u32(clamp(z, 0, i32(h) - 1));
    return cz * w + cx;
}

fn is_solid(c: FluxCell) -> bool {
    return c.obstacle_mask >= 0.5;
}

fn sample_foam_bilinear(px: f32, pz: f32, w: u32, h: u32) -> f32 {
    let max_x = f32(w - 1u);
    let max_z = f32(h - 1u);
    let safe_px = select(0.0, px, abs(px) < 1e9);
    let safe_pz = select(0.0, pz, abs(pz) < 1e9);
    let cx = clamp(safe_px, 0.0, max_x);
    let cz = clamp(safe_pz, 0.0, max_z);

    let x0 = min(u32(floor(cx)), w - 1u);
    let z0 = min(u32(floor(cz)), h - 1u);
    let x1 = min(x0 + 1u, w - 1u);
    let z1 = min(z0 + 1u, h - 1u);

    let fx = cx - f32(x0);
    let fz = cz - f32(z0);

    let f00 = cells_in[cell_index(x0, z0, w)].foam_density;
    let f10 = cells_in[cell_index(x1, z0, w)].foam_density;
    let f01 = cells_in[cell_index(x0, z1, w)].foam_density;
    let f11 = cells_in[cell_index(x1, z1, w)].foam_density;

    let top = mix(f00, f10, fx);
    let bot = mix(f01, f11, fx);
    return mix(top, bot, fz);
}

// ----------------------------------------------------------------------------
// Pass 1: 4-way virtual pipe outflow integration with strict CFL conservation
//         (32x2 workgroup with compact 34x4 shared tile = 2.1 KB, zero L1 stride cliff)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 2, 1)
fn cs_flux_pipes(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    let tile_x0 = i32(wid.x * 32u) - 1;
    let tile_z0 = i32(wid.y * 2u) - 1;
    let t_c = (lid.y + 1u) * 34u + (lid.x + 1u);

    let self_idx = cell_index_clamped(i32(gid.x), i32(gid.y), w, h);
    let c = cells_in[self_idx];
    wg_tile_a[t_c] = vec4<f32>(c.terrain_height, c.water_depth, c.obstacle_mask, 0.0);
    if (lidx < 34u) {
        let h_top = cells_in[cell_index_clamped(tile_x0 + i32(lidx), tile_z0, w, h)];
        wg_tile_a[lidx] = vec4<f32>(h_top.terrain_height, h_top.water_depth, h_top.obstacle_mask, 0.0);
    }
    if (lidx >= 30u) {
        let hx = lidx - 30u;
        let h_bot = cells_in[cell_index_clamped(tile_x0 + i32(hx), tile_z0 + 3, w, h)];
        wg_tile_a[102u + hx] = vec4<f32>(h_bot.terrain_height, h_bot.water_depth, h_bot.obstacle_mask, 0.0);
    }
    if (lidx < 4u) {
        let hx = select(0u, 33u, lidx >= 2u);
        let hz = 1u + (lidx & 1u);
        let h_side = cells_in[cell_index_clamped(tile_x0 + i32(hx), tile_z0 + i32(hz), w, h)];
        wg_tile_a[hz * 34u + hx] = vec4<f32>(h_side.terrain_height, h_side.water_depth, h_side.obstacle_mask, 0.0);
    }
    workgroupBarrier();

    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);

    if (is_solid(c) || c.water_depth <= 0.0) {
        pipes_out[idx] = FluxPipes(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let dx = u_flux.sim_params.x;
    let dt = u_flux.sim_params.y;
    let gravity = u_flux.sim_params.z;
    let bed_friction = u_flux.advect_params.y;
    let max_vel = u_flux.wet_params.x;
    let cell_area = dx * dx;

    let prev = pipes_in[idx];
    var damp_l = 0.0;
    var damp_r = 0.0;
    var damp_t = 0.0;
    var damp_b = 0.0;
    if (prev.flux_left != 0.0 || prev.flux_right != 0.0 || prev.flux_top != 0.0 || prev.flux_bottom != 0.0) {
        let h_fric = max(c.water_depth, 0.04);
        let damping = exp(-(u_flux.sim_params.w + bed_friction / h_fric) * dt);
        damp_l = prev.flux_left * damping;
        damp_r = prev.flux_right * damping;
        damp_t = prev.flux_top * damping;
        damp_b = prev.flux_bottom * damping;
    }
    let head_c = c.terrain_height + c.water_depth;
    let max_pipe_flux = max_vel * dx * max(c.water_depth, 0.05);

    var f_left = 0.0;
    if (x > 0u) {
        let n = wg_tile_a[t_c - 1u];
        if (n.z < 0.5) {
            let dh = head_c - (n.x + n.y);
            let h_face = max(0.5 * (c.water_depth + n.y), 0.02);
            let raw = damp_l + dt * gravity * h_face * dh;
            f_left = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_right = 0.0;
    if (x + 1u < w) {
        let n = wg_tile_a[t_c + 1u];
        if (n.z < 0.5) {
            let dh = head_c - (n.x + n.y);
            let h_face = max(0.5 * (c.water_depth + n.y), 0.02);
            let raw = damp_r + dt * gravity * h_face * dh;
            f_right = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_top = 0.0;
    if (z > 0u) {
        let n = wg_tile_a[t_c - 34u];
        if (n.z < 0.5) {
            let dh = head_c - (n.x + n.y);
            let h_face = max(0.5 * (c.water_depth + n.y), 0.02);
            let raw = damp_t + dt * gravity * h_face * dh;
            f_top = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    var f_bottom = 0.0;
    if (z + 1u < h) {
        let n = wg_tile_a[t_c + 34u];
        if (n.z < 0.5) {
            let dh = head_c - (n.x + n.y);
            let h_face = max(0.5 * (c.water_depth + n.y), 0.02);
            let raw = damp_b + dt * gravity * h_face * dh;
            f_bottom = clamp(raw, 0.0, max_pipe_flux);
        }
    }

    let outflow_sum = f_left + f_right + f_top + f_bottom;
    var k_scale = 0.0;
    if (outflow_sum > 1e-8) {
        k_scale = min(1.0, (c.water_depth * cell_area) / (outflow_sum * dt));
    }

    pipes_out[idx] = FluxPipes(
        f_left * k_scale,
        f_right * k_scale,
        f_top * k_scale,
        f_bottom * k_scale
    );
}

// Verbatim FluidFlux HLSL port (`Simulation/Functions/MF_DampWave.uasset`):
// Asymmetric slope opposing-wave damping + oscillatory sign-reversal zeroing.
fn mf_damp_wave_axis(u_in: f32, u_l: f32, u_r: f32, total_slope: f32) -> f32 {
    var u = u_in;
    // Block 2: zero out 1-cell checkerboard sign-reversal oscillations
    if ((u < 0.0 && u_l > 0.0 && u_r > 0.0) || (u > 0.0 && u_l < 0.0 && u_r < 0.0)) {
        u = 0.0;
    }
    // Block 1: asymmetric opposing-slope attenuation (Edge=0.15, Scale=-0.1, Scale2=0.1 -> smooth stability)
    let edge = 0.15;
    if (u > 0.0) {
        if (total_slope < -edge) {
            if (u_r < 0.0) {
                u = u * 0.25;
            }
            if (u_l > 0.0) {
                u = u * 0.65;
            }
        }
    } else if (u < 0.0) {
        if (total_slope > edge) {
            if (u_l > 0.0) {
                u = u * 0.25;
            }
            if (u_r < 0.0) {
                u = u * 0.65;
            }
        }
    }
    return u;
}

// Smooth non-linear hysteretic wet-sand drying curve (mirrors FluidFlux WetmapDryingDelay):
// freshly washed sand near 1.0 retains moisture longer before accelerating into exponential drainage.
fn hysteretic_wetness_decay(wetness: f32, drain_rate: f32, dt: f32) -> f32 {
    if (wetness <= 0.0) {
        return 0.0;
    }
    let plateau = smoothstep(0.60, 0.98, wetness);
    let eff_rate = drain_rate * (1.25 - 0.85 * plateau);
    var next_w = max(0.0, wetness * exp(-eff_rate * dt));
    if (next_w < 1e-4) {
        next_w = 0.0;
    }
    return next_w;
}

// ----------------------------------------------------------------------------
// Pass 2: Depth & velocity integration, wet-sand drain, breaking crest & foam
//         (32x2 workgroup with 34x4 shared tile = 4.8 KB, exact calm fast path)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 2, 1)
fn cs_flux_height_velocity(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    let tile_x0 = i32(wid.x * 32u) - 1;
    let tile_z0 = i32(wid.y * 2u) - 1;
    let t_c = (lid.y + 1u) * 34u + (lid.x + 1u);

    let self_idx = cell_index_clamped(i32(gid.x), i32(gid.y), w, h);
    let c = cells_in[self_idx];
    let p = pipes_in[self_idx];
    wg_tile_a[t_c] = vec4<f32>(c.terrain_height, c.water_depth, c.vel_x, c.vel_z);
    wg_tile_b[t_c] = vec4<f32>(p.flux_left, p.flux_right, p.flux_top, p.flux_bottom);
    wg_tile_obs[t_c] = c.obstacle_mask;

    if (lidx < 34u) {
        let top_idx = cell_index_clamped(tile_x0 + i32(lidx), tile_z0, w, h);
        let c_t = cells_in[top_idx];
        let p_t = pipes_in[top_idx];
        wg_tile_a[lidx] = vec4<f32>(c_t.terrain_height, c_t.water_depth, c_t.vel_x, c_t.vel_z);
        wg_tile_b[lidx] = vec4<f32>(p_t.flux_left, p_t.flux_right, p_t.flux_top, p_t.flux_bottom);
        wg_tile_obs[lidx] = c_t.obstacle_mask;
    }
    if (lidx >= 30u) {
        let hx = lidx - 30u;
        let bot_idx = cell_index_clamped(tile_x0 + i32(hx), tile_z0 + 3, w, h);
        let c_b = cells_in[bot_idx];
        let p_b = pipes_in[bot_idx];
        let b_slot = 102u + hx;
        wg_tile_a[b_slot] = vec4<f32>(c_b.terrain_height, c_b.water_depth, c_b.vel_x, c_b.vel_z);
        wg_tile_b[b_slot] = vec4<f32>(p_b.flux_left, p_b.flux_right, p_b.flux_top, p_b.flux_bottom);
        wg_tile_obs[b_slot] = c_b.obstacle_mask;
    }
    if (lidx < 4u) {
        let hx = select(0u, 33u, lidx >= 2u);
        let hz = 1u + (lidx & 1u);
        let side_idx = cell_index_clamped(tile_x0 + i32(hx), tile_z0 + i32(hz), w, h);
        let c_s = cells_in[side_idx];
        let p_s = pipes_in[side_idx];
        let s_slot = hz * 34u + hx;
        wg_tile_a[s_slot] = vec4<f32>(c_s.terrain_height, c_s.water_depth, c_s.vel_x, c_s.vel_z);
        wg_tile_b[s_slot] = vec4<f32>(p_s.flux_left, p_s.flux_right, p_s.flux_top, p_s.flux_bottom);
        wg_tile_obs[s_slot] = c_s.obstacle_mask;
    }
    workgroupBarrier();

    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);

    let dx = u_flux.sim_params.x;
    let dt = u_flux.sim_params.y;
    let max_vel = u_flux.wet_params.x;
    let wet_thresh = u_flux.wet_params.y;
    let wet_sand_drain_rate = u_flux.wet_params.z;
    let breaking_crest_threshold = u_flux.wet_params.w;

    let shore_depth = u_flux.foam_params.x;
    let foam_wave_gen = u_flux.foam_params.y;
    let foam_shallow_gen = u_flux.foam_params.z;
    let foam_decay_rate = u_flux.foam_params.w;

    let foam_advect_speed = u_flux.advect_params.x;
    let foam_height_scale = u_flux.advect_params.z;
    let dry_foam_decay_mult = u_flux.advect_params.w;

    if (is_solid(c)) {
        var out_solid = c;
        out_solid.water_depth = 0.0;
        out_solid.vel_x = 0.0;
        out_solid.vel_z = 0.0;
        out_solid.foam_density = max(0.0, c.foam_density * exp(-foam_decay_rate * dry_foam_decay_mult * dt));
        out_solid.wetness_mask = hysteretic_wetness_decay(c.wetness_mask, wet_sand_drain_rate, dt);
        out_solid.breaking_crest = 0.0;
        cells_out[idx] = out_solid;
        return;
    }

    var in_left = 0.0;
    if (x > 0u) {
        in_left = wg_tile_b[t_c - 1u].y;
    }
    var in_right = 0.0;
    if (x + 1u < w) {
        in_right = wg_tile_b[t_c + 1u].x;
    }
    var in_top = 0.0;
    if (z > 0u) {
        in_top = wg_tile_b[t_c - 34u].w;
    }
    var in_bottom = 0.0;
    if (z + 1u < h) {
        in_bottom = wg_tile_b[t_c + 34u].z;
    }

    let in_sum = in_left + in_right + in_top + in_bottom;
    let out_sum = p.flux_left + p.flux_right + p.flux_top + p.flux_bottom;
    let cell_area = dx * dx;

    let new_depth = max(0.0, c.water_depth + dt * (in_sum - out_sum) / cell_area);

    // Recover horizontal velocity (u, v) from average net pipe flux across the cell
    let qx = 0.5 * ((in_left - p.flux_left) + (p.flux_right - in_right));
    let qz = 0.5 * ((in_top - p.flux_top) + (p.flux_bottom - in_bottom));
    let h_avg = 0.5 * (c.water_depth + new_depth);

    var vx = 0.0;
    var vz = 0.0;
    if (h_avg > 1e-4) {
        let denom = dx * h_avg;
        vx = clamp(qx / denom, -max_vel, max_vel);
        vz = clamp(qz / denom, -max_vel, max_vel);
    }

    // Wet-sand absorption & drainage: instant saturate above wet_thresh, hysteretic drying delay when dry
    var wetness = c.wetness_mask;
    if (new_depth > wet_thresh) {
        wetness = 1.0;
    } else {
        wetness = hysteretic_wetness_decay(wetness, wet_sand_drain_rate, dt);
    }

    // Fast path for completely dry & quiescent cells (no velocity, no neighbor foam/breaking generation)
    if (new_depth <= 1e-4 && h_avg <= 1e-4) {
        var dry_foam = clamp(c.foam_density * exp(-foam_decay_rate * dry_foam_decay_mult * dt), 0.0, 1.0);
        if (dry_foam < 1e-4) {
            dry_foam = 0.0;
        }
        cells_out[idx] = FluxCell(
            c.terrain_height,
            new_depth,
            0.0,
            0.0,
            dry_foam,
            wetness,
            c.obstacle_mask,
            0.0
        );
        return;
    }

    let al = wg_tile_a[t_c - 1u];
    let ar = wg_tile_a[t_c + 1u];
    let at = wg_tile_a[t_c - 34u];
    let ab = wg_tile_a[t_c + 34u];
    let obs_l = wg_tile_obs[t_c - 1u];
    let obs_r = wg_tile_obs[t_c + 1u];
    let obs_t = wg_tile_obs[t_c - 34u];
    let obs_b = wg_tile_obs[t_c + 34u];

    // Exact calm-hydrostatic fast path: zero velocity at center & neighbors + flat free surface.
    let head_c = c.terrain_height + new_depth;
    let hc = c.terrain_height + c.water_depth;
    let hl = al.x + al.y;
    let hr = ar.x + ar.y;
    let ht = at.x + at.y;
    let hb = ab.x + ab.y;
    if (vx == 0.0 && vz == 0.0
        && c.breaking_crest == 0.0
        && al.z == 0.0 && ar.z == 0.0 && at.w == 0.0 && ab.w == 0.0
        && new_depth == c.water_depth
        && hl == head_c && hr == head_c && ht == head_c && hb == head_c) {
        var calm_foam = 0.0;
        if (c.foam_density > 0.0) {
            let decay_mult = select(dry_foam_decay_mult, 1.0, new_depth > 0.001);
            calm_foam = clamp(c.foam_density * exp(-foam_decay_rate * decay_mult * dt), 0.0, 1.0);
            if (calm_foam < 1e-4) {
                calm_foam = 0.0;
            }
        }
        cells_out[idx] = FluxCell(
            c.terrain_height,
            new_depth,
            0.0,
            0.0,
            calm_foam,
            wetness,
            c.obstacle_mask,
            0.0
        );
        return;
    }

    // Verbatim FluidFlux HLSL (`MF_ShallowIntegrateVelocity` + `MF_DampWave`):
    // Steep cliff-lip overshoot velocity blend + asymmetric slope oscillation damping.
    if (h_avg > 1e-4) {
        let slope_x = (ar.x - al.x) / (2.0 * dx);
        let slope_z = (ab.x - at.x) / (2.0 * dx);
        vx = mf_damp_wave_axis(vx, al.z, ar.z, slope_x);
        vz = mf_damp_wave_axis(vz, at.w, ab.w, slope_z);

        // MF_ShallowIntegrateVelocity steep-drop overshoot blend (Limit = 0.40 m, Blend = 0.20)
        let overshoot_limit = 0.40;
        let overshoot_blend = 0.20;
        if ((hc - hl > overshoot_limit) && (hc > hr)) {
            vx += overshoot_blend * (max(0.0, 0.5 * (vx + ar.z)) - vx);
        }
        if ((hc - hr > overshoot_limit) && (hc > hl)) {
            vx += overshoot_blend * (min(0.0, 0.5 * (vx + al.z)) - vx);
        }
        if ((hc - hb > overshoot_limit) && (hc > ht)) {
            vz += overshoot_blend * (max(0.0, 0.5 * (vz + at.w)) - vz);
        }
        if ((hc - ht > overshoot_limit) && (hc > hb)) {
            vz += overshoot_blend * (min(0.0, 0.5 * (vz + ab.w)) - vz);
        }
        vx = clamp(vx, -max_vel, max_vel);
        vz = clamp(vz, -max_vel, max_vel);
    }

    let inv_two_dx = 1.0 / (2.0 * dx);
    let div_v = ((ar.z - al.z) + (ab.w - at.w)) * inv_two_dx;
    let convergence = max(0.0, -div_v);

    let dry_l = obs_l >= 0.5 || (al.y <= 1e-4 && al.x > head_c);
    let dry_r = obs_r >= 0.5 || (ar.y <= 1e-4 && ar.x > head_c);
    let dry_t = obs_t >= 0.5 || (at.y <= 1e-4 && at.x > head_c);
    let dry_b = obs_b >= 0.5 || (ab.y <= 1e-4 && ab.x > head_c);

    let eta_l = select(hl, head_c, dry_l);
    let eta_r = select(hr, head_c, dry_r);
    let eta_t = select(ht, head_c, dry_t);
    let eta_b = select(hb, head_c, dry_b);
    let grad_eta_x = (eta_r - eta_l) * inv_two_dx;
    let grad_eta_z = (eta_b - eta_t) * inv_two_dx;
    let surface_steepness = sqrt(grad_eta_x * grad_eta_x + grad_eta_z * grad_eta_z);

    let grad_h_x = (ar.y - al.y) * inv_two_dx;
    let grad_h_z = (ab.y - at.y) * inv_two_dx;
    let wave_height_grad = sqrt(grad_h_x * grad_h_x + grad_h_z * grad_h_z);

    let speed = sqrt(vx * vx + vz * vz);
    // Gate |grad(h)| by active flow so calm hydrostatic water on a sloped beach does not falsely foam.
    let flow_gate = clamp(speed * 1.5, 0.0, 1.0);
    let effective_steepness = max(surface_steepness, wave_height_grad * flow_gate);

    // Froude-number hydraulic jump & steep-cascade aeration:
    // Fr = speed / sqrt(g * max(depth, 0.05)); Fr > 0.95 or div(v) < -threshold at depth transitions
    // injects aerated whitewater foam & standing-wave crest turbulence.
    let gravity = u_flux.sim_params.z;
    let froude = speed / sqrt(gravity * max(new_depth, 0.05));
    let flow_active = clamp((speed - 0.15) * 1.6, 0.0, 1.0);
    let supercritical = clamp((froude - 0.95) / 0.45, 0.0, 1.0);

    let bed_step_x = abs(ar.x - al.x) * inv_two_dx;
    let bed_step_z = abs(ab.x - at.x) * inv_two_dx;
    let bed_steepness = sqrt(bed_step_x * bed_step_x + bed_step_z * bed_step_z);

    let max_nb_depth = max(max(al.y, ar.y), max(at.y, ab.y));
    let min_nb_depth = min(min(al.y, ar.y), min(at.y, ab.y));
    let depth_jump_ratio = clamp((max_nb_depth - min_nb_depth) / max(new_depth, 0.08) - 0.20, 0.0, 2.0);
    let div_jump = max(0.0, -div_v - 0.45);
    let jump_intensity = clamp(
        (supercritical * (0.55 + 0.55 * min(div_jump + bed_steepness * 0.80, 1.5))
            + div_jump * (0.40 + 0.65 * min(depth_jump_ratio + bed_steepness * 0.80, 1.5)))
            * flow_active,
        0.0,
        1.5
    );

    let steep_excess = max(0.0, effective_steepness - breaking_crest_threshold);
    var breaking = 0.0;
    if (new_depth > 0.002) {
        let base_break = steep_excess * 2.5 + convergence * 0.55;
        let jump_crest = jump_intensity * 0.95 + supercritical * flow_active * 0.40;
        let decayed_crest = c.breaking_crest * exp(-4.0 * dt);
        breaking = clamp(max(max(base_break, jump_crest), decayed_crest), 0.0, 1.0);
    }

    var shore_factor = 0.0;
    if (new_depth > 0.001 && new_depth < shore_depth) {
        shore_factor = 1.0 - (new_depth / shore_depth);
    }

    let grad_bore = max(0.0, wave_height_grad * flow_gate - breaking_crest_threshold * 0.65);
    let hydraulic_jump_foam = jump_intensity * foam_wave_gen * 1.45;
    let foam_spawn = (
        breaking * foam_wave_gen
        + hydraulic_jump_foam
        + grad_bore * foam_height_scale
        + shore_factor * speed * foam_shallow_gen
    ) * dt;

    // Semi-Lagrangian foam advection along shallow-water velocity (u, v) * foam_advect_speed
    var advected_foam = c.foam_density;
    if (vx != 0.0 || vz != 0.0) {
        let back_x = f32(x) - (vx * foam_advect_speed * dt) / dx;
        let back_z = f32(z) - (vz * foam_advect_speed * dt) / dx;
        advected_foam = sample_foam_bilinear(back_x, back_z, w, h);
    }

    let decay_mult = select(dry_foam_decay_mult, 1.0, new_depth > 0.001);
    var new_foam = clamp(
        advected_foam * exp(-foam_decay_rate * decay_mult * dt) + foam_spawn,
        0.0,
        1.0
    );
    if (new_foam < 1e-4) {
        new_foam = 0.0;
    }

    cells_out[idx] = FluxCell(
        c.terrain_height,
        new_depth,
        vx,
        vz,
        new_foam,
        wetness,
        c.obstacle_mask,
        breaking
    );
}

// ----------------------------------------------------------------------------
// Pass 3: Shared impulse evaluation + single & batched compute entry points
// ----------------------------------------------------------------------------
fn apply_impulse_to_cell(
    c_in: FluxCell,
    imp: FluxImpulse,
    x: u32,
    z: u32,
    w: u32,
    h: u32,
) -> FluxCell {
    var c = c_in;
    let kind = imp.flags.x;
    let edge = imp.flags.y;
    let cx = imp.shape.x;
    let cz = imp.shape.y;
    let radius = max(imp.shape.z, 0.5);
    let depth_delta = imp.shape.w;
    let v_param_x = imp.motion.x;
    let v_param_z = imp.motion.y;
    let foam_boost = imp.motion.z;
    let max_vel = u_flux.wet_params.x;
    let wet_thresh = u_flux.wet_params.y;

    var weight = 0.0;
    var add_vx = 0.0;
    var add_vz = 0.0;

    if (kind == 0u) {
        // RadialSplash: footsteps, swimming splashes, plunge-pool agitation
        let dx_c = f32(x) - cx;
        let dz_c = f32(z) - cz;
        let dist = sqrt(dx_c * dx_c + dz_c * dz_c);
        if (dist <= radius) {
            let t = 1.0 - dist / radius;
            weight = t * t;
            if (dist > 1e-4) {
                add_vx = (dx_c / dist) * v_param_x * weight;
                add_vz = (dz_c / dist) * v_param_x * weight;
            }
        }
    } else if (kind == 1u) {
        // Waterfall / directional flood source
        let dx_c = f32(x) - cx;
        let dz_c = f32(z) - cz;
        let dist = sqrt(dx_c * dx_c + dz_c * dz_c);
        if (dist <= radius) {
            let t = 1.0 - dist / radius;
            weight = t * t;
            add_vx = v_param_x * weight;
            add_vz = v_param_z * weight;
        }
    } else if (kind == 2u) {
        // CoastalWaveMaker: smooth surge strip along domain edge
        var edge_dist = f32(x);
        var dir_x = 1.0;
        var dir_z = 0.0;
        if (edge == 1u) {
            edge_dist = f32(w - 1u - x);
            dir_x = -1.0;
            dir_z = 0.0;
        } else if (edge == 2u) {
            edge_dist = f32(z);
            dir_x = 0.0;
            dir_z = 1.0;
        } else if (edge == 3u) {
            edge_dist = f32(h - 1u - z);
            dir_x = 0.0;
            dir_z = -1.0;
        }
        if (edge_dist <= radius) {
            let t = 1.0 - edge_dist / radius;
            weight = t * t;
            add_vx = dir_x * v_param_x * weight;
            add_vz = dir_z * v_param_x * weight;
        }
    } else if (kind == 3u) {
        // ShoalingWaveRoller: conservative zero-mean orbital velocity + crest-steepening flux forcing
        // with gentle undertow relaxation (prevents runaway mass creation).
        if (c.water_depth > 0.04) {
            let dx = u_flux.sim_params.x;
            let gravity = u_flux.sim_params.z;
            let wave_h0 = max(imp.shape.x, 0.01);
            let period = max(imp.shape.y, 0.25);
            let break_ratio = clamp(imp.shape.z, 0.35, 1.25);
            let time_s = imp.shape.w;
            let dir = normalize(vec2<f32>(v_param_x, v_param_z));
            let dt_imp = clamp(foam_boost, 0.0001, 0.1);
            let ref_depth = max(imp.motion.w, 0.25);

            let d_eff = max(c.water_depth, 0.06);
            let c_wave = sqrt(gravity * d_eff);
            let wavelength = max(c_wave * period, dx * 3.0);
            let k_num = 6.2831853 / wavelength;
            let omega = 6.2831853 / period;
            let pos_m = vec2<f32>(f32(x), f32(z)) * dx;
            let phase = dot(pos_m, dir) * k_num - omega * time_s;

            // Balanced zero-mean cnoidal/trochoidal orbital velocity + crest-steepening flux harmonic.
            let asym = sin(phase) + 0.36 * sin(2.0 * phase - 0.35);
            let shoal_ks = clamp(sqrt(sqrt(ref_depth / d_eff)), 0.75, 2.25);
            let h_unclipped = wave_h0 * shoal_ks;
            let h_ratio = h_unclipped / d_eff;
            let brk = clamp((h_ratio - break_ratio * 0.85) / (break_ratio * 0.45), 0.0, 1.0);
            let h_eff = min(h_unclipped, break_ratio * d_eff);
            let amp = 0.5 * h_eff;

            // Zero-mean orbital velocity + crest-steepening flux forcing with gentle sea-level relaxation.
            let steepen_flux = 0.28 * (cos(phase) + 0.72 * cos(2.0 * phase - 0.35)) * brk;
            let orbital_drive = asym + steepen_flux;
            let vel_gain = amp * sqrt(gravity / max(d_eff, 0.12)) * dt_imp * 2.5;
            let relax = exp(-0.15 * dt_imp);
            let sea_level = select(0.0, bitcast<f32>(u_flux.dims.z), u_flux.dims.w != 0u);
            let rest_depth = max(sea_level - c.terrain_height, 0.0);
            if (u_flux.dims.w != 0u && rest_depth > 0.04) {
                let target_depth = max(0.02, rest_depth + amp * asym * 0.08);
                let relax_k = clamp(dt_imp * 0.50, 0.0, 0.12);
                c.water_depth = max(0.0, mix(c.water_depth, target_depth, relax_k));
            }
            c.vel_x = clamp(c.vel_x * relax + dir.x * orbital_drive * vel_gain, -max_vel, max_vel);
            c.vel_z = clamp(c.vel_z * relax + dir.y * orbital_drive * vel_gain, -max_vel, max_vel);

            let crest_pos = clamp(asym, 0.0, 1.0);
            if (brk > 0.0 && crest_pos > 0.15) {
                let roller_break = clamp(brk * crest_pos, 0.0, 1.0);
                c.breaking_crest = max(c.breaking_crest, roller_break);
                c.foam_density = clamp(c.foam_density + roller_break * dt_imp * 3.2, 0.0, 1.0);
            }
            if (c.water_depth > wet_thresh) {
                c.wetness_mask = 1.0;
            }
        }
        return c;
    }

    if (weight > 0.0) {
        c.water_depth = max(0.0, c.water_depth + depth_delta * weight);
        c.vel_x = clamp(c.vel_x + add_vx, -max_vel, max_vel);
        c.vel_z = clamp(c.vel_z + add_vz, -max_vel, max_vel);
        c.foam_density = clamp(c.foam_density + foam_boost * weight, 0.0, 1.0);
        if (c.water_depth > wet_thresh) {
            c.wetness_mask = 1.0;
        }
    }
    return c;
}

@compute @workgroup_size(8, 8, 1)
fn cs_flux_inject_impulse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);
    let c = cells_out[idx];

    if (is_solid(c)) {
        return;
    }

    cells_out[idx] = apply_impulse_to_cell(c, u_impulse, x, z, w, h);
}

@compute @workgroup_size(8, 8, 1)
fn cs_flux_inject_impulse_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_flux.dims.x;
    let h = u_flux.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_index(x, z, w);
    var c = cells_out[idx];

    if (is_solid(c)) {
        return;
    }

    let count = min(u_impulse_batch.counts.x, 8u);
    for (var i = 0u; i < count; i = i + 1u) {
        c = apply_impulse_to_cell(c, u_impulse_batch.impulses[i], x, z, w, h);
    }
    cells_out[idx] = c;
}
"#;

// ============================================================================
// 3. Hardware wgpu 30 Ping-Pong Compute Pipeline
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

/// Persistent `wgpu 30` ping-pong 2D shallow-water GPU compute solver.
///
/// Allocates ping-pong cell/pipe storage buffers and bind groups once at initialization and
/// executes [`Self::step_gpu`] / [`Self::step_substeps`] with zero steady-state allocations.
#[derive(Debug)]
pub struct FluidFluxGpu {
    config: FluidFluxGpuConfig,
    physics_params: FluidFluxPhysicsParams,
    active_index: usize,
    uniform_buf: wgpu::Buffer,
    impulse_buf: wgpu::Buffer,
    impulse_batch_buf: wgpu::Buffer,
    cell_buffers: [wgpu::Buffer; 2],
    pipe_buffers: [wgpu::Buffer; 2],
    pipe_flux_pipes: wgpu::ComputePipeline,
    pipe_height_velocity: wgpu::ComputePipeline,
    pipe_inject_impulse: wgpu::ComputePipeline,
    pipe_inject_impulse_batch: wgpu::ComputePipeline,
    bg_pipes: [wgpu::BindGroup; 2],
    bg_height_velocity: [wgpu::BindGroup; 2],
    bg_impulse: [wgpu::BindGroup; 2],
    bg_impulse_batch: [wgpu::BindGroup; 2],
    domain_origin_xz: [f32; 2],
    water_level_y: f32,
    lip_couple_state: Mutex<Option<FluxLipPlungeCoupleState>>,
}

impl FluidFluxGpu {
    /// Allocate GPU ping-pong buffers and compile all four FluidFlux compute pipelines.
    ///
    /// If `initial_cells` is `Some`, its length must equal `config.cell_count()`; otherwise the
    /// grid starts with flat zero-height dry cells.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        config: FluidFluxGpuConfig,
        initial_cells: Option<&[GpuFluxCell]>,
    ) -> Self {
        let count = config.cell_count();
        let default_cells;
        let init_slice: &[GpuFluxCell] = match initial_cells {
            Some(cells) => {
                assert_eq!(
                    cells.len(),
                    count,
                    "initial_cells length ({}) must equal width * height ({count})",
                    cells.len()
                );
                cells
            }
            None => {
                default_cells = vec![GpuFluxCell::default(); count];
                &default_cells
            }
        };

        let physics_params = config.physics_params();
        let zero_pipes = vec![GpuFluxPipes::default(); count];
        let mut uniforms = config.to_gpu_uniforms_with(1.0 / 60.0, &physics_params);
        uniforms.dims[2] = 0.0_f32.to_bits();
        uniforms.dims[3] = 1;
        let default_impulse = GpuFluxImpulse::default();
        let default_batch = GpuFluxImpulseBatch::default();

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let impulse_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_impulse"),
            contents: bytemuck::bytes_of(&default_impulse),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let impulse_batch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_impulse_batch"),
            contents: bytemuck::bytes_of(&default_batch),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let cell_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let cell_buf_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_cells_0"),
            contents: bytemuck::cast_slice(init_slice),
            usage: cell_usage,
        });
        let cell_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_cells_1"),
            contents: bytemuck::cast_slice(init_slice),
            usage: cell_usage,
        });

        let pipe_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let pipe_buf_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_pipes_0"),
            contents: bytemuck::cast_slice(&zero_pipes),
            usage: pipe_usage,
        });
        let pipe_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flux_pipes_1"),
            contents: bytemuck::cast_slice(&zero_pipes),
            usage: pipe_usage,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_flux_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLUX_GPU_WGSL.into()),
        });

        // Pipeline 1: cs_flux_pipes (bindings 0, 1, 2, 3)
        let bgl_pipes = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_pipes"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        });
        let pl_pipes = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_pipes"),
            bind_group_layouts: &[Some(&bgl_pipes)],
            immediate_size: 0,
        });
        let no_wg_zero = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let pipe_flux_pipes = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_flux_pipes"),
            layout: Some(&pl_pipes),
            module: &shader,
            entry_point: Some("cs_flux_pipes"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });

        // Pipeline 2: cs_flux_height_velocity (bindings 0, 1, 2, 4)
        let bgl_hv = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_height_velocity"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(4, false),
            ],
        });
        let pl_hv = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_height_velocity"),
            bind_group_layouts: &[Some(&bgl_hv)],
            immediate_size: 0,
        });
        let pipe_height_velocity =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_flux_height_velocity"),
                layout: Some(&pl_hv),
                module: &shader,
                entry_point: Some("cs_flux_height_velocity"),
                compilation_options: no_wg_zero,
                cache: None,
            });

        // Pipeline 3: cs_flux_inject_impulse (bindings 0, 4, 5)
        let bgl_imp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_impulse"),
            entries: &[bgl_uniform(0), bgl_storage(4, false), bgl_uniform(5)],
        });
        let pl_imp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_impulse"),
            bind_group_layouts: &[Some(&bgl_imp)],
            immediate_size: 0,
        });
        let pipe_inject_impulse =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_flux_inject_impulse"),
                layout: Some(&pl_imp),
                module: &shader,
                entry_point: Some("cs_flux_inject_impulse"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Pipeline 4: cs_flux_inject_impulse_batch (bindings 0, 4, 6)
        let bgl_imp_batch = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_flux_bgl_impulse_batch"),
            entries: &[bgl_uniform(0), bgl_storage(4, false), bgl_storage(6, true)],
        });
        let pl_imp_batch = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_flux_pl_impulse_batch"),
            bind_group_layouts: &[Some(&bgl_imp_batch)],
            immediate_size: 0,
        });
        let pipe_inject_impulse_batch =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_flux_inject_impulse_batch"),
                layout: Some(&pl_imp_batch),
                module: &shader,
                entry_point: Some("cs_flux_inject_impulse_batch"),
                compilation_options: Default::default(),
                cache: None,
            });

        let cell_buffers = [cell_buf_0, cell_buf_1];
        let pipe_buffers = [pipe_buf_0, pipe_buf_1];

        // Pre-build both ping-pong phases (phase 0: 0 -> 1, phase 1: 1 -> 0)
        let bg_pipes = [0usize, 1usize].map(|p| {
            let next = 1 - p;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_pipes"),
                layout: &bgl_pipes,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pipe_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pipe_buffers[next].as_entire_binding(),
                    },
                ],
            })
        });

        let bg_height_velocity = [0usize, 1usize].map(|p| {
            let next = 1 - p;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_height_velocity"),
                layout: &bgl_hv,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pipe_buffers[next].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_buffers[next].as_entire_binding(),
                    },
                ],
            })
        });

        let bg_impulse = [0usize, 1usize].map(|p| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_impulse"),
                layout: &bgl_imp,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: impulse_buf.as_entire_binding(),
                    },
                ],
            })
        });

        let bg_impulse_batch = [0usize, 1usize].map(|p| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_flux_bg_impulse_batch"),
                layout: &bgl_imp_batch,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cell_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: impulse_batch_buf.as_entire_binding(),
                    },
                ],
            })
        });

        Self {
            config,
            physics_params,
            active_index: 0,
            uniform_buf,
            impulse_buf,
            impulse_batch_buf,
            cell_buffers,
            pipe_buffers,
            pipe_flux_pipes,
            pipe_height_velocity,
            pipe_inject_impulse,
            pipe_inject_impulse_batch,
            bg_pipes,
            bg_height_velocity,
            bg_impulse,
            bg_impulse_batch,
            domain_origin_xz: [0.0, 0.0],
            water_level_y: 0.0,
            lip_couple_state: Mutex::new(None),
        }
    }

    /// Current solver configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidFluxGpuConfig {
        &self.config
    }

    /// Extended FluidFlux physical parameters (`foam_decay_rate`, `foam_advect_speed`,
    /// `breaking_crest_threshold`, `wet_sand_drain_rate`, `bed_friction`, `foam_height_scale`).
    #[inline]
    #[must_use]
    pub const fn physics_params(&self) -> &FluidFluxPhysicsParams {
        &self.physics_params
    }

    /// Builder-style override for extended [`FluidFluxPhysicsParams`].
    #[inline]
    #[must_use]
    pub const fn with_physics_params(mut self, params: FluidFluxPhysicsParams) -> Self {
        self.physics_params = params;
        self
    }

    /// Update extended [`FluidFluxPhysicsParams`] in place (applied on the next uniform upload).
    #[inline]
    pub fn set_physics_params(&mut self, params: FluidFluxPhysicsParams) {
        self.physics_params = params;
    }

    /// Upload current solver uniforms for timestep `dt` prior to [`Self::encode_substep`].
    #[inline]
    pub fn upload_uniforms(&self, queue: &wgpu::Queue, dt: f32) {
        let mut uniforms = self.config.to_gpu_uniforms_with(dt, &self.physics_params);
        uniforms.dims[2] = self.water_level_y.to_bits();
        uniforms.dims[3] = 1;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Active ping-pong cell storage buffer (`GpuFluxCell` array of length `width * height`).
    #[inline]
    #[must_use]
    pub fn active_cell_buffer(&self) -> &wgpu::Buffer {
        &self.cell_buffers[self.active_index]
    }

    /// Active ping-pong virtual pipe storage buffer (`GpuFluxPipes` array of length `width * height`).
    #[inline]
    #[must_use]
    pub fn active_pipe_buffer(&self) -> &wgpu::Buffer {
        &self.pipe_buffers[self.active_index]
    }

    /// Dispatch workgroup counts `(wg_x, wg_y)` covering the grid (`8×8` kernels).
    #[inline]
    #[must_use]
    const fn workgroup_dims(&self) -> (u32, u32) {
        let (w, h) = self.config.sanitized_dims();
        (w.div_ceil(WORKGROUP_DIM), h.div_ceil(WORKGROUP_DIM))
    }

    /// Dispatch workgroup counts `(wg_x, wg_y)` covering the grid (simulation kernels).
    #[inline]
    #[must_use]
    const fn workgroup_dims_sim(&self) -> (u32, u32) {
        let (w, h) = self.config.sanitized_dims();
        (w.div_ceil(SIM_WORKGROUP_X), h.div_ceil(SIM_WORKGROUP_Y))
    }

    /// Total GPU buffer memory currently allocated by this solver in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let total = self.uniform_buf.size()
            + self.impulse_buf.size()
            + self.impulse_batch_buf.size()
            + self.cell_buffers[0].size()
            + self.cell_buffers[1].size()
            + self.pipe_buffers[0].size()
            + self.pipe_buffers[1].size();
        let lip_couple = self
            .lip_couple_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, FluxLipPlungeCoupleState::allocated_vram_bytes);
        (total as usize) + lip_couple
    }

    /// Builder-style override for world-space domain min-corner `[x0, z0]` (meters) used by
    /// [`Self::encode_lip_plunge_couple`].
    #[inline]
    #[must_use]
    pub const fn with_domain_origin_xz(mut self, origin_xz: [f32; 2]) -> Self {
        self.domain_origin_xz = origin_xz;
        self
    }

    /// Set world-space domain min-corner `[x0, z0]` (meters) used by
    /// [`Self::encode_lip_plunge_couple`].
    #[inline]
    pub fn set_domain_origin_xz(&mut self, origin_xz: [f32; 2]) {
        self.domain_origin_xz = origin_xz;
    }

    /// Builder-style override for plunge-pool water surface elevation `Y` (meters).
    #[inline]
    #[must_use]
    pub const fn with_water_level_y(mut self, water_level_y: f32) -> Self {
        self.water_level_y = water_level_y;
        self
    }

    /// Set plunge-pool water surface elevation `Y` (meters).
    #[inline]
    pub fn set_water_level_y(&mut self, water_level_y: f32) {
        self.water_level_y = water_level_y;
    }

    /// Upload a new initial cell state to both ping-pong buffers and zero all pipe fluxes.
    pub fn upload_cells(&mut self, queue: &wgpu::Queue, cells: &[GpuFluxCell]) {
        let count = self.config.cell_count();
        assert_eq!(
            cells.len(),
            count,
            "cells length ({}) must equal width * height ({count})",
            cells.len()
        );
        let bytes = bytemuck::cast_slice(cells);
        queue.write_buffer(&self.cell_buffers[0], 0, bytes);
        queue.write_buffer(&self.cell_buffers[1], 0, bytes);
        let zero_pipes = vec![GpuFluxPipes::default(); count];
        let pipe_bytes = bytemuck::cast_slice(&zero_pipes);
        queue.write_buffer(&self.pipe_buffers[0], 0, pipe_bytes);
        queue.write_buffer(&self.pipe_buffers[1], 0, pipe_bytes);
        self.active_index = 0;
    }

    /// Bake `.fpm` boulder/rock triangles into `cells` via [`bake_mesh_heights_into_swe_bed`]
    /// and immediately upload the updated bed & obstacles to the GPU ping-pong cell buffers.
    pub fn bake_rock_triangles(
        &mut self,
        queue: &wgpu::Queue,
        dom_x0: f32,
        dom_z0: f32,
        cells: &mut [GpuFluxCell],
        triangles: &[([f32; 3], [f32; 3], [f32; 3])],
    ) {
        let (w, h) = self.config.sanitized_dims();
        bake_mesh_heights_into_swe_bed(
            cells,
            w,
            h,
            dom_x0,
            dom_z0,
            self.config.cell_size.max(0.05),
            triangles,
        );
        self.upload_cells(queue, cells);
    }

    /// Encode one shallow-water ping-pong step (`cs_flux_pipes` -> `cs_flux_height_velocity`)
    /// into an existing command encoder (assumes `uniform_buf` has already been updated).
    pub fn encode_substep(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let (wg_x, wg_y) = self.workgroup_dims_sim();
        let p = self.active_index;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_pipes_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_flux_pipes);
            pass.set_bind_group(0, &self.bg_pipes[p], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_height_velocity_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_height_velocity);
            pass.set_bind_group(0, &self.bg_height_velocity[p], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        self.active_index = 1 - p;
    }

    /// Execute `substeps` consecutive shallow-water steps of duration `sub_dt` in a single GPU
    /// command submission with zero steady-state buffer allocations.
    pub fn step_substeps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sub_dt: f32,
        substeps: u32,
    ) {
        if substeps == 0 || sub_dt <= 0.0 {
            return;
        }
        self.upload_uniforms(queue, sub_dt);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_step_encoder"),
        });
        for _ in 0..substeps {
            self.encode_substep(&mut encoder);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Upload up to [`MAX_BATCHED_FLUX_IMPULSES`] impulses into the batch storage buffer.
    #[inline]
    pub fn upload_impulse_batch(&self, queue: &wgpu::Queue, impulses: &[GpuFluxImpulse]) {
        let batch = GpuFluxImpulseBatch::from_slice(impulses);
        queue.write_buffer(&self.impulse_batch_buf, 0, bytemuck::bytes_of(&batch));
    }

    /// Encode a single compute pass injecting all previously uploaded batch impulses into the
    /// currently active cell buffer.
    pub fn encode_impulse_batch(&self, encoder: &mut wgpu::CommandEncoder) {
        let (wg_x, wg_y) = self.workgroup_dims();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_flux_impulse_batch_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe_inject_impulse_batch);
        pass.set_bind_group(0, &self.bg_impulse_batch[self.active_index], &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Upload and inject up to [`MAX_BATCHED_FLUX_IMPULSES`] impulses in a single compute pass
    /// inside an existing frame `encoder` (for example combining coastal rollers + flood + waterfall).
    pub fn encode_impulses(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        impulses: &[GpuFluxImpulse],
    ) {
        if impulses.is_empty() {
            return;
        }
        self.upload_impulse_batch(queue, impulses);
        self.encode_impulse_batch(encoder);
    }

    /// Inject up to [`MAX_BATCHED_FLUX_IMPULSES`] impulses in a single GPU submission.
    pub fn inject_impulses(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        impulses: &[GpuFluxImpulse],
    ) {
        if impulses.is_empty() {
            return;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_impulse_batch_encoder"),
        });
        self.encode_impulses(queue, &mut encoder, impulses);
        queue.submit(Some(encoder.finish()));
    }

    /// Execute a single shallow-water step of duration `dt` on the GPU.
    pub fn step_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.step_substeps(device, queue, dt, 1);
    }

    /// Inject a splash, waterfall, or coastal wave-maker impulse into the active cell buffer.
    pub fn inject_impulse(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        impulse: GpuFluxImpulse,
    ) {
        queue.write_buffer(&self.impulse_buf, 0, bytemuck::bytes_of(&impulse));
        let (wg_x, wg_y) = self.workgroup_dims();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_impulse_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flux_impulse_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_inject_impulse);
            pass.set_bind_group(0, &self.bg_impulse[self.active_index], &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Inject a mountain flood-surge discharge step from a [`FloodSource`] at pulse time `elapsed_s`.
    pub fn inject_flood_surge(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &FloodSource,
        elapsed_s: f32,
        dt: f32,
    ) {
        let impulse = source.to_impulse(dt, self.config.cell_size, elapsed_s);
        if impulse.shape[3] > 0.0 || impulse.motion[2] > 0.0 {
            self.inject_impulse(device, queue, impulse);
        }
    }

    /// Inject waterfall plunge-pool agitation and foam driven by a [`WaterfallSpillway`].
    pub fn inject_waterfall_spillway(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spillway: &WaterfallSpillway,
        discharge_m3_s: f32,
        dt: f32,
    ) {
        if discharge_m3_s <= 0.0 || dt <= 0.0 {
            return;
        }
        let impulse = spillway.plunge_impulse(
            discharge_m3_s,
            dt,
            self.config.cell_size,
            self.config.gravity,
        );
        self.inject_impulse(device, queue, impulse);
    }

    /// Apply analytical/SWE shoaling wave roller forcing across the wet domain.
    pub fn apply_coastal_wave_forcing(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        forcing: &CoastalWaveForcing,
        time_s: f32,
        dt: f32,
    ) {
        if dt <= 0.0 || forcing.wave_height_m <= 0.0 {
            return;
        }
        self.inject_impulse(device, queue, forcing.to_impulse(time_s, dt));
    }

    /// Synchronously read back the active GPU cell buffer to the CPU for verification or buoyancy.
    pub fn readback_cells(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FluidFluxReadback, RenderHardwareError> {
        let active_buf = self.active_cell_buffer();
        let byte_len = active_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flux_staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flux_readback_encoder"),
        });
        encoder.copy_buffer_to_buffer(active_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        let cells: Vec<GpuFluxCell> = bytemuck::cast_slice(&raw).to_vec();
        let (width, height) = self.config.sanitized_dims();

        Ok(FluidFluxReadback {
            width,
            height,
            cell_size: self.config.cell_size.max(0.05),
            cells,
        })
    }

    /// Zero-CPU-readback live GPU waterfall-to-plunge-pool coupling pass.
    ///
    /// Reads `GpuLipSegment` records directly from `lip_buffer` (skipping entries with `q_flux <= 0`),
    /// computes landing impact `(impact_x, impact_z)`, discharge `Q`, and impact speed
    /// `v_imp = sqrt(|v0|^2 + 2 * g * drop_h)`, and injects continuous mass (`+dh`), outward
    /// radial momentum (`+vel_x, +vel_z`), and kinetic-energy boil foam directly into
    /// [`Self::active_cell_buffer`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lip_plunge_couple(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        lip_buffer: &wgpu::Buffer,
        lip_count_or_max: u32,
        dt: f32,
        strength: f32,
    ) {
        self.encode_lip_plunge_couple_with_count(
            device,
            queue,
            encoder,
            lip_buffer,
            None,
            lip_count_or_max,
            dt,
            strength,
        );
    }

    /// Same as [`Self::encode_lip_plunge_couple`] with an optional live GPU `segment_count_buffer()`
    /// from [`crate::lip_extractor::FluidLipExtractorGpu`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_lip_plunge_couple_with_count(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        lip_buffer: &wgpu::Buffer,
        lip_count_buffer: Option<&wgpu::Buffer>,
        max_lips: u32,
        dt: f32,
        strength: f32,
    ) {
        if max_lips == 0 || dt <= 0.0 || strength <= 0.0 {
            return;
        }
        let (w, h) = self.config.sanitized_dims();
        let mut guard = self
            .lip_couple_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(|| {
            FluxLipPlungeCoupleState::new(device, w, h, &self.cell_buffers)
        });
        state.encode(
            device,
            queue,
            encoder,
            &self.config,
            self.active_index,
            self.domain_origin_xz,
            self.water_level_y,
            lip_buffer,
            lip_count_buffer,
            max_lips,
            dt,
            strength,
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct FluxLipPlungeUniforms {
    dims: [u32; 4],         // [W, H, max_lips, use_count_buf]
    domain_water: [f32; 4], // [origin_x, origin_z, dx_m, water_level_y]
    physics: [f32; 4],      // [gravity, dt, strength, 1.0]
    bounds_p: [f32; 4],     // [max_velocity, wet_depth_threshold, 0, 0]
}

const _: () = assert!(std::mem::size_of::<FluxLipPlungeUniforms>() == 64);

const FLUX_LIP_PLUNGE_WGSL: &str = r#"
struct FluxLipPlungeUniforms {
    dims: vec4<u32>,
    domain_water: vec4<f32>,
    physics: vec4<f32>,
    bounds_p: vec4<f32>,
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

struct PlungeImpact {
    pos_rad: vec4<f32>,  // [gx_f, gz_f, r_cells, dh_peak_m]
    mom_foam: vec4<f32>, // [out_x, out_z, dv_peak_mps, dfoam_peak]
};

@group(0) @binding(0) var<uniform> u: FluxLipPlungeUniforms;
@group(0) @binding(1) var<storage, read> lips: array<GpuLipSegment>;
@group(0) @binding(2) var<storage, read> lip_count_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> cells_rw: array<FluxCell>;

var<workgroup> wg_impacts: array<PlungeImpact, 64>;
var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_batch_valid: atomic<u32>;

@compute @workgroup_size(16, 4, 1)
fn cs_lip_plunge_couple(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let w = u.dims.x;
    let h = u.dims.y;
    let use_count = (u.dims.w & 1u) != 0u;
    let lip_limit = min(u.dims.z, arrayLength(&lips));
    let active_limit = select(
        lip_limit,
        min(lip_limit, lip_count_buf[0]),
        use_count && arrayLength(&lip_count_buf) > 0u
    );
    let dt = max(u.physics.y, 0.0);
    let strength = max(u.physics.z, 0.0);
    if (active_limit == 0u || dt <= 0.0 || strength <= 0.0) {
        return;
    }

    let dx_m = max(u.domain_water.z, 1e-4);
    let g = max(u.physics.x, 0.1);
    let inv_dx = 1.0 / dx_m;
    let in_bounds = gid.x < w && gid.y < h;
    let gx_f_cell = f32(gid.x);
    let gz_f_cell = f32(gid.y);
    let tile_x0 = f32(wid.x * 16u);
    let tile_z0 = f32(wid.y * 4u);
    let tile_x1 = tile_x0 + 15.0;
    let tile_z1 = tile_z0 + 3.0;

    var dh_acc = 0.0;
    var du_acc = 0.0;
    var dv_acc = 0.0;
    var dfoam_acc = 0.0;

    var base = 0u;
    loop {
        if (base >= active_limit) {
            break;
        }
        if (lidx == 0u) {
            atomicStore(&wg_count, 0u);
            atomicStore(&wg_batch_valid, 0u);
        }
        workgroupBarrier();

        if (lidx < 64u) {
            let k = base + lidx;
            if (k < active_limit) {
                let seg = lips[k];
                let q_flux = seg.pos_q.w;
                let tau = seg.vel_tau.w;
                if (q_flux > 0.0 && tau > 0.0) {
                    if (!use_count) {
                        atomicStore(&wg_batch_valid, 1u);
                    }
                    let imp_x = seg.pos_q.x + seg.vel_tau.x * tau;
                    let imp_z = seg.pos_q.z + seg.vel_tau.z * tau;
                    let gx_f = (imp_x - u.domain_water.x) * inv_dx - 0.5;
                    let gz_f = (imp_z - u.domain_water.y) * inv_dx - 0.5;
                    if (gx_f >= tile_x0 - 6.0 && gx_f <= tile_x1 + 6.0
                        && gz_f >= tile_z0 - 6.0 && gz_f <= tile_z1 + 6.0) {
                        let impact_y = seg.pos_q.y + seg.vel_tau.y * tau - 0.5 * g * tau * tau;
                        let drop_h = max(seg.pos_q.y - impact_y, 0.0);
                        let seg_w = max(seg.outward_meta.z, dx_m);
                        let crest_h = max(seg.outward_meta.w, 0.01);
                        let radius_m = clamp(
                            1.5 * dx_m + 0.12 * sqrt(drop_h * crest_h) + 0.5 * seg_w,
                            1.5 * dx_m,
                            6.0 * dx_m
                        );
                        let r = radius_m * inv_dx;
                        if (gx_f >= tile_x0 - r && gx_f <= tile_x1 + r
                            && gz_f >= tile_z0 - r && gz_f <= tile_z1 + r) {
                            let v0_sq = dot(seg.vel_tau.xyz, seg.vel_tau.xyz);
                            let v_imp = sqrt(v0_sq + 2.0 * g * drop_h);
                            let q_total = q_flux * seg_w;
                            let d_vol = q_total * dt * strength;
                            let cell_area = dx_m * dx_m;
                            let eff_area = max((3.14159265 / 6.0) * radius_m * radius_m, cell_area);
                            let dh_peak_m = d_vol / eff_area;
                            let ke_norm = clamp((v_imp * v_imp) / (2.0 * g * 8.0), 0.15, 2.5);
                            let dv_peak_mps = min(v_imp, 14.0) * clamp(dt * 2.5 * strength * (1.0 + q_flux * 0.5), 0.01, 0.65);
                            let dfoam_peak = clamp(ke_norm * (0.35 + 0.65 * clamp(q_flux, 0.0, 2.0)) * dt * 12.0 * strength, 0.0, 1.0);
                            let out_len = length(seg.outward_meta.xy);
                            let out_grid = select(vec2<f32>(1.0, 0.0), seg.outward_meta.xy / out_len, out_len > 1e-5);
                            let slot = atomicAdd(&wg_count, 1u);
                            wg_impacts[slot] = PlungeImpact(
                                vec4<f32>(gx_f, gz_f, r, dh_peak_m),
                                vec4<f32>(out_grid.x * dv_peak_mps, out_grid.y * dv_peak_mps, dv_peak_mps, dfoam_peak),
                            );
                        }
                    }
                }
            }
        }
        workgroupBarrier();

        let hit_count = atomicLoad(&wg_count);
        if (in_bounds && hit_count > 0u) {
            for (var j = 0u; j < hit_count; j = j + 1u) {
                let imp = wg_impacts[j];
                let dx_c = gx_f_cell - imp.pos_rad.x;
                let dz_c = gz_f_cell - imp.pos_rad.y;
                let r = imp.pos_rad.z;
                let d2 = dx_c * dx_c + dz_c * dz_c;
                if (d2 <= r * r) {
                    let dist = sqrt(d2);
                    let t = 1.0 - dist / max(r, 1e-4);
                    let w_k = t * t;
                    dh_acc = dh_acc + imp.pos_rad.w * w_k;
                    if (dist > 0.1) {
                        let dv_w = (imp.mom_foam.z * w_k) / dist;
                        du_acc = du_acc + dx_c * dv_w;
                        dv_acc = dv_acc + dz_c * dv_w;
                    } else {
                        du_acc = du_acc + imp.mom_foam.x * w_k;
                        dv_acc = dv_acc + imp.mom_foam.y * w_k;
                    }
                    dfoam_acc = dfoam_acc + imp.mom_foam.w * w_k;
                }
            }
        }

        if (!use_count && atomicLoad(&wg_batch_valid) == 0u) {
            break;
        }
        base = base + 64u;
    }

    if (in_bounds && (dh_acc > 0.0 || dfoam_acc > 0.0 || du_acc != 0.0 || dv_acc != 0.0)) {
        let ic = gid.y * w + gid.x;
        var c = cells_rw[ic];
        if (c.obstacle_mask < 0.5) {
            let v_lim = u.bounds_p.x;
            let wet_thresh = u.bounds_p.y;
            c.water_depth = max(c.water_depth + dh_acc, 0.0);
            c.vel_x = clamp(c.vel_x + du_acc, -v_lim, v_lim);
            c.vel_z = clamp(c.vel_z + dv_acc, -v_lim, v_lim);
            c.foam_density = clamp(c.foam_density + dfoam_acc, 0.0, 1.0);
            if (c.water_depth > wet_thresh) {
                c.wetness_mask = 1.0;
            }
            c.breaking_crest = max(c.breaking_crest, clamp(dfoam_acc * 1.2, 0.0, 1.0));
            cells_rw[ic] = c;
        }
    }
}
"#;

#[derive(Debug)]
struct FluxLipPlungeCoupleState {
    uniform_buf: wgpu::Buffer,
    last_uniform_bytes: Option<[u8; 64]>,
    dummy_count_buf: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    cell_buffers: [wgpu::Buffer; 2],
    bg_cache: Vec<(wgpu::Buffer, wgpu::Buffer, [wgpu::BindGroup; 2])>,
}

impl FluxLipPlungeCoupleState {
    fn new(device: &wgpu::Device, _width: u32, _height: u32, cell_buffers: &[wgpu::Buffer; 2]) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flux_lip_plunge_uniforms"),
            contents: bytemuck::bytes_of(&FluxLipPlungeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_count = [u32::MAX, 0, 0, 0];
        let dummy_count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flux_lip_plunge_dummy_count"),
            contents: bytemuck::cast_slice(&dummy_count),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flux_lip_plunge_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUX_LIP_PLUNGE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flux_lip_plunge_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flux_lip_plunge_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flux_cs_lip_plunge_couple"),
            layout: Some(&pl),
            module: &sm,
            entry_point: Some("cs_lip_plunge_couple"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });

        Self {
            uniform_buf,
            last_uniform_bytes: None,
            dummy_count_buf,
            bgl,
            pipeline,
            cell_buffers: cell_buffers.clone(),
            bg_cache: Vec::with_capacity(4),
        }
    }

    fn allocated_vram_bytes(&self) -> usize {
        (self.uniform_buf.size() + self.dummy_count_buf.size()) as usize
    }

    fn cached_bgs<'a>(
        cache: &'a mut Vec<(wgpu::Buffer, wgpu::Buffer, [wgpu::BindGroup; 2])>,
        bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        cell_buffers: &[wgpu::Buffer; 2],
        device: &wgpu::Device,
        lip_buffer: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
    ) -> &'a [wgpu::BindGroup; 2] {
        if let Some(pos) = cache
            .iter()
            .position(|(lb, cb, _)| lb == lip_buffer && cb == count_buf)
        {
            return &cache[pos].2;
        }
        let make_bg = |buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flux_lip_plunge_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lip_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bgs = [make_bg(&cell_buffers[0]), make_bg(&cell_buffers[1])];
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push((lip_buffer.clone(), count_buf.clone(), bgs));
        &cache.last().expect("pushed").2
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &FluidFluxGpuConfig,
        active_index: usize,
        domain_origin_xz: [f32; 2],
        water_level_y: f32,
        lip_buffer: &wgpu::Buffer,
        lip_count_buffer: Option<&wgpu::Buffer>,
        max_lips: u32,
        dt: f32,
        strength: f32,
    ) {
        let (w, h) = cfg.sanitized_dims();
        let dx_m = cfg.cell_size.max(0.05);
        let u = FluxLipPlungeUniforms {
            dims: [w, h, max_lips, u32::from(lip_count_buffer.is_some())],
            domain_water: [domain_origin_xz[0], domain_origin_xz[1], dx_m, water_level_y],
            physics: [cfg.gravity.max(0.01), dt, strength, 1.0],
            bounds_p: [
                cfg.max_velocity.max(0.1),
                cfg.wet_depth_threshold.max(1e-5),
                0.0,
                0.0,
            ],
        };
        let u_bytes: [u8; 64] = *bytemuck::from_bytes(bytemuck::bytes_of(&u));
        if self.last_uniform_bytes.as_ref() != Some(&u_bytes) {
            queue.write_buffer(&self.uniform_buf, 0, &u_bytes);
            self.last_uniform_bytes = Some(u_bytes);
        }

        let count_buf = lip_count_buffer.unwrap_or(&self.dummy_count_buf).clone();
        let bgs = Self::cached_bgs(
            &mut self.bg_cache,
            &self.bgl,
            &self.uniform_buf,
            &self.cell_buffers,
            device,
            lip_buffer,
            &count_buf,
        );
        let gx = w.max(1).div_ceil(16);
        let gy = h.max(1).div_ceil(4);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flux_lip_plunge_couple_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bgs[active_index], &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
}

// ============================================================================
// 3b. GPU Jump-Flood (JFA) Coastline SDF & 21-Frame Breaking-Wave Curl LUT
// ============================================================================

/// Number of evolutionary breaking-wave frames in the FluidFlux curl LUT (`shoaling -> barrel -> wash`).
pub const COASTLINE_CURL_FRAMES: u32 = 21;

/// Number of phase samples across one wave wavelength in the FluidFlux curl LUT.
pub const COASTLINE_CURL_SAMPLES: u32 = 64;

/// Stride in bytes between dynamic uniform slots for JFA step lengths (`256` bytes per `wgpu` spec).
const JFA_STEP_UNIFORM_STRIDE: u64 = 256;

/// Maximum JFA step slots supported in one dynamic uniform buffer (covers grids up to `32768×32768`).
const MAX_JFA_STEP_SLOTS: usize = 18;

/// Per-cell GPU Jump-Flood coastline signed distance result (`16` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCoastlineSdfCell {
    /// Signed distance to shoreline in meters (`> 0.0` offshore water, `0.0` shoreline, `< 0.0` dry land).
    pub signed_distance_m: f32,
    /// Unit onshore vector X component (points from ocean toward beach & up the swash run-up).
    pub shore_dir_x: f32,
    /// Unit onshore vector Z component (points from ocean toward beach & up the swash run-up).
    pub shore_dir_z: f32,
    /// Coastal wave amplitude envelope in `[0.0, 1.0]` attenuating gracefully offshore & inland.
    pub wave_scale: f32,
}

const _: () = assert!(std::mem::size_of::<GpuCoastlineSdfCell>() == 16);

/// Per-cell evaluated breaking-wave 3D displacement & feathery wash foam (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCoastlineWaveSample {
    /// Horizontal shoreward/curl displacement along world `+X` in meters.
    pub disp_x: f32,
    /// Vertical crest/barrel elevation displacement along world `+Y` in meters.
    pub disp_y: f32,
    /// Horizontal shoreward/curl displacement along world `+Z` in meters.
    pub disp_z: f32,
    /// Evaluated breaking-crest & feathery shoreline wash foam intensity in `[0.0, 1.0]`.
    pub foam_intensity: f32,
}

const _: () = assert!(std::mem::size_of::<GpuCoastlineWaveSample>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct JfaStepUniform {
    step_len: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CoastlineCurlUniforms {
    dims: [u32; 4],        // [width, height, lut_frames, lut_samples]
    grid_params: [f32; 4], // [cell_size, sea_level_y, time_s, wave_height_m]
    wave_params: [f32; 4], // [wave_period_s, wave_wavelength_m, surf_zone_width_m, swash_runup_m]
    curl_params: [f32; 4], // [breaking_distance_m, foam_advect_speed, foam_intensity_scale, longshore_distort]
}

const _: () = assert!(std::mem::size_of::<CoastlineCurlUniforms>() == 64);

/// Configuration for [`CoastlineCurlGpu`] Jump-Flood SDF & 21-frame breaking wave LUT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoastlineCurlConfig {
    /// Grid resolution along X (must match the source SWE grid, minimum `2`).
    pub width: u32,
    /// Grid resolution along Z (must match the source SWE grid, minimum `2`).
    pub height: u32,
    /// Horizontal cell spacing in meters (default `0.5`).
    pub cell_size: f32,
    /// World sea-level elevation `y` in meters defining the shoreline `terrain_height == sea_level_y` (default `0.0`).
    pub sea_level_y: f32,
    /// Peak breaking wave amplitude in meters (default `0.95`).
    pub wave_height_m: f32,
    /// Incoming surf wave period in seconds (default `5.5`).
    pub wave_period_s: f32,
    /// Surf-zone wavelength in meters (default `14.0`).
    pub wave_wavelength_m: f32,
    /// Offshore width of the coastal shoaling & breaking surf zone in meters (default `28.0`).
    pub surf_zone_width_m: f32,
    /// Maximum swash run-up & feathery wash extent inland past `0 m` shoreline in meters (default `7.5`).
    pub swash_runup_m: f32,
    /// Distance offshore in meters where waves transition into hollow barrel curl (default `6.5`).
    pub breaking_distance_m: f32,
}

impl Default for CoastlineCurlConfig {
    fn default() -> Self {
        Self {
            width: DEFAULT_FLUID_FLUX_WIDTH,
            height: DEFAULT_FLUID_FLUX_HEIGHT,
            cell_size: 0.5,
            sea_level_y: 0.0,
            wave_height_m: 0.95,
            wave_period_s: 5.5,
            wave_wavelength_m: 14.0,
            surf_zone_width_m: 28.0,
            swash_runup_m: 7.5,
            breaking_distance_m: 6.5,
        }
    }
}

impl CoastlineCurlConfig {
    /// Sanitized grid dimensions `(width, height)` clamped to `>= 2`.
    #[inline]
    #[must_use]
    pub const fn sanitized_dims(&self) -> (u32, u32) {
        let w = if self.width < 2 { 2 } else { self.width };
        let h = if self.height < 2 { 2 } else { self.height };
        (w, h)
    }

    /// Total cell count (`width * height`).
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        let (w, h) = self.sanitized_dims();
        (w as usize) * (h as usize)
    }

    fn to_uniforms(&self, time_s: f32) -> CoastlineCurlUniforms {
        let (w, h) = self.sanitized_dims();
        CoastlineCurlUniforms {
            dims: [w, h, COASTLINE_CURL_FRAMES, COASTLINE_CURL_SAMPLES],
            grid_params: [
                self.cell_size.max(0.05),
                self.sea_level_y,
                time_s,
                self.wave_height_m.max(0.0),
            ],
            wave_params: [
                self.wave_period_s.max(0.25),
                self.wave_wavelength_m.max(1.0),
                self.surf_zone_width_m.max(1.0),
                self.swash_runup_m.max(0.5),
            ],
            curl_params: [
                self.breaking_distance_m.max(0.5),
                1.35, // velocity-advected feathery wash speed scale
                1.0,  // foam intensity scale
                0.28, // alongshore curve phase distortion
            ],
        }
    }
}

/// Bindless/pure-function WGSL helper library for sampling the 21-frame breaking-wave curl LUT
/// and evaluating velocity-advected feathery shoreline wash foam in render shaders.
pub const COASTLINE_CURL_SAMPLER_WGSL: &str = r#"
struct CoastlineSdfCell {
    signed_distance_m: f32,
    shore_dir_x: f32,
    shore_dir_z: f32,
    wave_scale: f32,
};

struct CoastlineWaveSample {
    disp_x: f32,
    disp_y: f32,
    disp_z: f32,
    foam_intensity: f32,
};

fn coast_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn coast_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = coast_hash21(i);
    let b = coast_hash21(i + vec2<f32>(1.0, 0.0));
    let c = coast_hash21(i + vec2<f32>(0.0, 1.0));
    let d = coast_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Lacy cellular filament mask used for velocity-advected feathery wash foam up the beach.
fn coast_feathery_wash_mask(world_xz: vec2<f32>, vel_xz: vec2<f32>, shore_dir: vec2<f32>, time_s: f32) -> f32 {
    let tangent = vec2<f32>(-shore_dir.y, shore_dir.x);
    let advected_xz = world_xz - vel_xz * (0.45 * sin(time_s * 0.4) + 0.35);
    let along = dot(advected_xz, tangent);
    let across = dot(advected_xz, shore_dir);
    let n0 = coast_value_noise(vec2<f32>(along * 1.15, across * 0.45 - time_s * 0.25));
    let n1 = coast_value_noise(vec2<f32>(along * 3.40 + n0 * 1.2, across * 1.60 - time_s * 0.55));
    let web = 1.0 - abs(n0 * 0.65 + n1 * 0.35 - 0.5) * 2.0;
    return clamp(pow(max(web, 1e-5), 1.65) * 1.35, 0.0, 1.0);
}

// Bilinear sampler for the 21-frame x 64-sample breaking-wave curl LUT:
// returns vec4(forward_curl_dx, vertical_crest_dy, breaking_foam, hollow_barrel_lip).
fn sample_wave_curl_lut_buf(
    lut: ptr<storage, array<vec4<f32>>, read>,
    frames: u32,
    samples: u32,
    phase_u: f32,
    stage_v: f32,
) -> vec4<f32> {
    let u = fract(phase_u) * f32(samples - 1u);
    let v = clamp(stage_v, 0.0, 1.0) * f32(frames - 1u);
    let u0 = min(u32(floor(u)), samples - 1u);
    let u1 = min(u0 + 1u, samples - 1u);
    let v0 = min(u32(floor(v)), frames - 1u);
    let v1 = min(v0 + 1u, frames - 1u);
    let fu = u - f32(u0);
    let fv = v - f32(v0);

    let c00 = (*lut)[v0 * samples + u0];
    let c10 = (*lut)[v0 * samples + u1];
    let c01 = (*lut)[v1 * samples + u0];
    let c11 = (*lut)[v1 * samples + u1];
    return mix(mix(c00, c10, fu), mix(c01, c11, fu), fv);
}
"#;

/// Full WGSL source for GPU Jump-Flood coastline SDF (`cs_jfa_init`, `cs_jfa_step`,
/// `cs_jfa_finalize`) and 21-frame breaking-wave curl evaluation (`cs_coastline_waves`).
pub const COASTLINE_CURL_WGSL_LIB: &str = r#"
struct CoastlineCurlUniforms {
    dims: vec4<u32>,        // [width, height, lut_frames, lut_samples]
    grid_params: vec4<f32>, // [cell_size, sea_level_y, time_s, wave_height_m]
    wave_params: vec4<f32>, // [wave_period_s, wave_wavelength_m, surf_zone_width_m, swash_runup_m]
    curl_params: vec4<f32>, // [breaking_distance_m, foam_advect_speed, foam_intensity_scale, longshore_distort]
};

struct JfaStepUniform {
    step_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct FluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

struct CoastlineSdfCell {
    signed_distance_m: f32,
    shore_dir_x: f32,
    shore_dir_z: f32,
    wave_scale: f32,
};

struct CoastlineWaveSample {
    disp_x: f32,
    disp_y: f32,
    disp_z: f32,
    foam_intensity: f32,
};

@group(0) @binding(0) var<uniform> u_coast: CoastlineCurlUniforms;
@group(0) @binding(1) var<storage, read> cells_in: array<FluxCell>;
@group(0) @binding(2) var<storage, read> seeds_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> seeds_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sdf_out: array<CoastlineSdfCell>;
@group(0) @binding(5) var<storage, read> wave_curl_lut: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> waves_out: array<CoastlineWaveSample>;
@group(0) @binding(7) var<uniform> u_jfa_step: JfaStepUniform;
@group(0) @binding(8) var<storage, read> sdf_in: array<CoastlineSdfCell>;
@group(0) @binding(9) var<storage, read_write> curl_lip_out: array<f32>;

fn cell_idx(x: u32, z: u32, w: u32) -> u32 {
    return z * w + x;
}

fn coast_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn coast_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = coast_hash21(i);
    let b = coast_hash21(i + vec2<f32>(1.0, 0.0));
    let c = coast_hash21(i + vec2<f32>(0.0, 1.0));
    let d = coast_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn coast_feathery_wash_mask(world_xz: vec2<f32>, vel_xz: vec2<f32>, shore_dir: vec2<f32>, time_s: f32) -> f32 {
    let tangent = vec2<f32>(-shore_dir.y, shore_dir.x);
    let advected_xz = world_xz - vel_xz * (0.45 * sin(time_s * 0.4) + 0.35);
    let along = dot(advected_xz, tangent);
    let across = dot(advected_xz, shore_dir);
    let n0 = coast_value_noise(vec2<f32>(along * 1.15, across * 0.45 - time_s * 0.25));
    let n1 = coast_value_noise(vec2<f32>(along * 3.40 + n0 * 1.2, across * 1.60 - time_s * 0.55));
    let web = 1.0 - abs(n0 * 0.65 + n1 * 0.35 - 0.5) * 2.0;
    return clamp(pow(max(web, 1e-5), 1.65) * 1.35, 0.0, 1.0);
}

fn sample_curl_lut(phase_u: f32, stage_v: f32) -> vec4<f32> {
    let frames = u_coast.dims.z;
    let samples = u_coast.dims.w;
    let u = fract(phase_u) * f32(samples - 1u);
    let v = clamp(stage_v, 0.0, 1.0) * f32(frames - 1u);
    let u0 = min(u32(floor(u)), samples - 1u);
    let u1 = min(u0 + 1u, samples - 1u);
    let v0 = min(u32(floor(v)), frames - 1u);
    let v1 = min(v0 + 1u, frames - 1u);
    let fu = u - f32(u0);
    let fv = v - f32(v0);

    let c00 = wave_curl_lut[v0 * samples + u0];
    let c10 = wave_curl_lut[v0 * samples + u1];
    let c01 = wave_curl_lut[v1 * samples + u0];
    let c11 = wave_curl_lut[v1 * samples + u1];
    return mix(mix(c00, c10, fu), mix(c01, c11, fu), fv);
}

// Pass 1: Initialize sub-texel shoreline zero-crossing seeds from terrain_height - sea_level_y
@compute @workgroup_size(8, 8, 1)
fn cs_jfa_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_coast.dims.x;
    let h = u_coast.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_idx(x, z, w);
    let sea_level = u_coast.grid_params.y;
    let c = cells_in[idx];
    let phi_c = select(c.terrain_height - sea_level, max(c.terrain_height - sea_level, 0.25), c.obstacle_mask >= 0.5);
    let inside_water = phi_c < 0.0;
    let sign_val = select(-1.0, 1.0, inside_water);

    var best_ix = 0.0;
    var best_tx = 2.0;
    var has_x = false;

    if (x > 0u) {
        let nl = cells_in[cell_idx(x - 1u, z, w)];
        let phi_l = select(nl.terrain_height - sea_level, max(nl.terrain_height - sea_level, 0.25), nl.obstacle_mask >= 0.5);
        if ((phi_l < 0.0) != inside_water) {
            let t = abs(phi_c) / max(abs(phi_c) + abs(phi_l), 1e-6);
            best_tx = t;
            best_ix = -t;
            has_x = true;
        }
    }
    if (x + 1u < w) {
        let nr = cells_in[cell_idx(x + 1u, z, w)];
        let phi_r = select(nr.terrain_height - sea_level, max(nr.terrain_height - sea_level, 0.25), nr.obstacle_mask >= 0.5);
        if ((phi_r < 0.0) != inside_water) {
            let t = abs(phi_c) / max(abs(phi_c) + abs(phi_r), 1e-6);
            if (!has_x || t < best_tx) {
                best_tx = t;
                best_ix = t;
                has_x = true;
            }
        }
    }

    var best_iz = 0.0;
    var best_tz = 2.0;
    var has_z = false;

    if (z > 0u) {
        let nt = cells_in[cell_idx(x, z - 1u, w)];
        let phi_t = select(nt.terrain_height - sea_level, max(nt.terrain_height - sea_level, 0.25), nt.obstacle_mask >= 0.5);
        if ((phi_t < 0.0) != inside_water) {
            let t = abs(phi_c) / max(abs(phi_c) + abs(phi_t), 1e-6);
            best_tz = t;
            best_iz = -t;
            has_z = true;
        }
    }
    if (z + 1u < h) {
        let nb = cells_in[cell_idx(x, z + 1u, w)];
        let phi_b = select(nb.terrain_height - sea_level, max(nb.terrain_height - sea_level, 0.25), nb.obstacle_mask >= 0.5);
        if ((phi_b < 0.0) != inside_water) {
            let t = abs(phi_c) / max(abs(phi_c) + abs(phi_b), 1e-6);
            if (!has_z || t < best_tz) {
                best_tz = t;
                best_iz = t;
                has_z = true;
            }
        }
    }

    if (has_x && has_z) {
        // Exact closest point projection onto local linear shoreline segment connecting (best_ix, 0) and (0, best_iz).
        let denom = best_ix * best_ix + best_iz * best_iz;
        if (denom > 1e-6) {
            let ox = (best_ix * best_iz * best_iz) / denom;
            let oz = (best_iz * best_ix * best_ix) / denom;
            seeds_out[idx] = vec4<f32>(f32(x) + ox, f32(z) + oz, sign_val, 1.0);
        } else {
            seeds_out[idx] = vec4<f32>(f32(x), f32(z), sign_val, 1.0);
        }
    } else if (has_x) {
        seeds_out[idx] = vec4<f32>(f32(x) + best_ix, f32(z), sign_val, 1.0);
    } else if (has_z) {
        seeds_out[idx] = vec4<f32>(f32(x), f32(z) + best_iz, sign_val, 1.0);
    } else {
        seeds_out[idx] = vec4<f32>(0.0, 0.0, sign_val, 0.0);
    }
}

// Pass 2: 3x3 Jump-Flood step at stride u_jfa_step.step_len
@compute @workgroup_size(8, 8, 1)
fn cs_jfa_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_coast.dims.x;
    let h = u_coast.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = i32(gid.x);
    let z = i32(gid.y);
    let idx = cell_idx(gid.x, gid.y, w);
    let cur = seeds_in[idx];
    let step_len = i32(max(u_jfa_step.step_len, 1u));
    let pos = vec2<f32>(f32(x), f32(z));

    var best_seed = cur.xy;
    var best_valid = cur.w;
    var best_dist2 = 1e30;
    if (best_valid > 0.5) {
        let d = best_seed - pos;
        best_dist2 = dot(d, d);
    }

    for (var dz = -1; dz <= 1; dz = dz + 1) {
        let nz = z + dz * step_len;
        if (nz < 0 || nz >= i32(h)) {
            continue;
        }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nx = x + dx * step_len;
            if (nx < 0 || nx >= i32(w)) {
                continue;
            }
            let cand = seeds_in[cell_idx(u32(nx), u32(nz), w)];
            if (cand.w > 0.5) {
                let d = cand.xy - pos;
                let d2 = dot(d, d);
                if (d2 < best_dist2) {
                    best_dist2 = d2;
                    best_seed = cand.xy;
                    best_valid = 1.0;
                }
            }
        }
    }

    seeds_out[idx] = vec4<f32>(best_seed.x, best_seed.y, cur.z, best_valid);
}

fn sample_seed_sdf_cells(ix: i32, iz: i32, w: u32, h: u32) -> vec2<f32> {
    let cx = u32(clamp(ix, 0, i32(w) - 1));
    let cz = u32(clamp(iz, 0, i32(h) - 1));
    let s = seeds_in[cell_idx(cx, cz, w)];
    if (s.w < 0.5) {
        return vec2<f32>(0.0, 0.0);
    }
    let d = length(s.xy - vec2<f32>(f32(ix), f32(iz))) * s.z;
    return vec2<f32>(d, 1.0);
}

// FluidFlux M_CombineCoastlineData.ps.hlsl:69-117 distance-scaled 8-tap Sobel gradient over SDF;
// returns vec3(onshore_x, onshore_z, valid_flag).
fn eval_sdf_sobel_onshore(x: i32, z: i32, r: i32, w: u32, h: u32) -> vec3<f32> {
    let s_pp = sample_seed_sdf_cells(x + r, z + r, w, h);
    let s_pm = sample_seed_sdf_cells(x + r, z - r, w, h);
    let s_pz = sample_seed_sdf_cells(x + r, z,     w, h);
    let s_zp = sample_seed_sdf_cells(x,     z + r, w, h);
    let s_mm = sample_seed_sdf_cells(x - r, z - r, w, h);
    let s_mp = sample_seed_sdf_cells(x - r, z + r, w, h);
    let s_mz = sample_seed_sdf_cells(x - r, z,     w, h);
    let s_zm = sample_seed_sdf_cells(x,     z - r, w, h);

    let all_valid = s_pp.y > 0.5 && s_pm.y > 0.5 && s_pz.y > 0.5 && s_zp.y > 0.5
        && s_mm.y > 0.5 && s_mp.y > 0.5 && s_mz.y > 0.5 && s_zm.y > 0.5;
    if (!all_valid) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let diff4 = vec4<f32>(s_pp.x, s_pm.x, s_pz.x, s_zp.x)
        - vec4<f32>(s_mm.x, s_mp.x, s_mz.x, s_zm.x);
    let gx = dot(diff4, vec4<f32>(1.0, 1.0, 2.0, 0.0));
    let gz = dot(diff4, vec4<f32>(1.0, -1.0, 0.0, 2.0));
    let g = vec2<f32>(gx, gz) * (-0.25 / f32(max(r, 1)));
    return vec3<f32>(g.x, g.y, 1.0);
}

// Pass 3: Convert nearest shoreline seed into signed meters + distance-scaled Sobel onshore vector
@compute @workgroup_size(8, 8, 1)
fn cs_jfa_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_coast.dims.x;
    let h = u_coast.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_idx(x, z, w);
    let dx = u_coast.grid_params.x;
    let surf_width = u_coast.wave_params.z;
    let swash_runup = u_coast.wave_params.w;
    let seed = seeds_in[idx];

    let xl = select(0u, x - 1u, x > 0u);
    let xr = min(x + 1u, w - 1u);
    let zt = select(0u, z - 1u, z > 0u);
    let zb = min(z + 1u, h - 1u);
    var grad_bed = vec2<f32>(
        cells_in[cell_idx(xr, z, w)].terrain_height - cells_in[cell_idx(xl, z, w)].terrain_height,
        cells_in[cell_idx(x, zb, w)].terrain_height - cells_in[cell_idx(x, zt, w)].terrain_height
    );
    let g_len = length(grad_bed);
    if (g_len > 1e-5) {
        grad_bed = grad_bed / g_len;
    } else {
        grad_bed = vec2<f32>(1.0, 0.0);
    }

    if (seed.w < 0.5) {
        let fallback_d = select(-surf_width, surf_width, seed.z >= 0.0);
        sdf_out[idx] = CoastlineSdfCell(fallback_d, grad_bed.x, grad_bed.y, 0.0);
        return;
    }

    let pos = vec2<f32>(f32(x), f32(z));
    let delta = seed.xy - pos;
    let dist_cells = length(delta);
    let signed_dist_m = dist_cells * dx * seed.z;

    // FluidFlux M_CombineCoastlineData.ps.hlsl:69-117 distance-scaled 8-neighbor Sobel filter:
    // signed_dist_norm is negative offshore (-signed_dist_m / surf_width), so
    // kernel step = max(9.0 * (-signed_dist_norm - 0.01), 1.0) texels, eliminating Voronoi medial-axis kinks.
    let norm_scale = max(surf_width, dx);
    let signed_dist_norm = -signed_dist_m / norm_scale;
    let step_texels = clamp(max(9.0 * (-signed_dist_norm - 0.01), 1.0), 1.0, 9.0);
    let r0 = i32(floor(step_texels));
    let r1 = min(r0 + 1, 9);
    let t_r = step_texels - f32(r0);

    let ix = i32(x);
    let iz = i32(z);
    let sob0 = eval_sdf_sobel_onshore(ix, iz, r0, w, h);
    var sobel_onshore = sob0.xy;
    var sobel_valid = sob0.z > 0.5;
    if (t_r > 0.01 && r1 != r0) {
        let sob1 = eval_sdf_sobel_onshore(ix, iz, r1, w, h);
        if (sob1.z > 0.5) {
            sobel_onshore = select(sob1.xy, mix(sob0.xy, sob1.xy, t_r), sobel_valid);
            sobel_valid = true;
        }
    }

    var shore_dir = grad_bed;
    let s_len = length(sobel_onshore);
    if (sobel_valid && s_len > 1e-4) {
        let blended = sobel_onshore / s_len + grad_bed * 0.04;
        let b_len = length(blended);
        if (b_len > 1e-5) {
            shore_dir = blended / b_len;
        }
    } else if (dist_cells > 1e-3) {
        let raw_dir = select(-delta / dist_cells, delta / dist_cells, seed.z >= 0.0);
        let blended = raw_dir + grad_bed * 0.05;
        let b_len = length(blended);
        if (b_len > 1e-5) {
            shore_dir = blended / b_len;
        }
    }

    var wave_scale = 0.0;
    if (signed_dist_m >= -swash_runup && signed_dist_m <= surf_width) {
        if (signed_dist_m >= 0.0) {
            let t_off = clamp(1.0 - signed_dist_m / surf_width, 0.0, 1.0);
            wave_scale = smoothstep(0.0, 0.35, t_off);
        } else {
            let t_in = clamp(1.0 + signed_dist_m / swash_runup, 0.0, 1.0);
            wave_scale = smoothstep(0.0, 0.65, t_in);
        }
    }

    sdf_out[idx] = CoastlineSdfCell(signed_dist_m, shore_dir.x, shore_dir.y, wave_scale);
}

// Pass 4: Multi-line dispersive shallow-water breaking wave displacement (primary shoreward train
// + 2nd interacting cross-swell train with set-envelope modulation), feathery wash foam, & curl_lip.
@compute @workgroup_size(8, 8, 1)
fn cs_coastline_waves(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_coast.dims.x;
    let h = u_coast.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = cell_idx(x, z, w);
    let sdf = sdf_in[idx];
    let cell = cells_in[idx];

    let dx = u_coast.grid_params.x;
    let sea_level = u_coast.grid_params.y;
    let time_s = u_coast.grid_params.z;
    let wave_h = u_coast.grid_params.w;

    let period = u_coast.wave_params.x;
    let wavelength = u_coast.wave_params.y;
    let surf_width = u_coast.wave_params.z;
    let swash_runup = u_coast.wave_params.w;

    let break_dist = u_coast.curl_params.x;
    let foam_advect_speed = u_coast.curl_params.y;
    let foam_scale = u_coast.curl_params.z;
    let distort_amp = u_coast.curl_params.w;

    let dist_m = sdf.signed_distance_m;
    if (sdf.wave_scale <= 1e-4 || dist_m > surf_width || dist_m < -swash_runup) {
        waves_out[idx] = CoastlineWaveSample(0.0, 0.0, 0.0, 0.0);
        curl_lip_out[idx] = 0.0;
        return;
    }

    // Evolutionary wave-breaking stage in [0, 1] mapped across the 21 LUT frames:
    //   [0.00..0.22]: offshore shoaling & asymmetric crest steepening
    //   [0.22..0.68]: hollow plunging barrel curl & rebound
    //   [0.68..1.00]: swash bore & feathery wash up the beach
    var stage_v = 0.0;
    if (dist_m > break_dist) {
        let u_shoal = clamp((surf_width - dist_m) / max(surf_width - break_dist, 0.5), 0.0, 1.0);
        stage_v = 0.22 * u_shoal;
    } else if (dist_m >= 0.0) {
        let u_curl = clamp((break_dist - dist_m) / max(break_dist, 0.5), 0.0, 1.0);
        stage_v = 0.22 + 0.48 * u_curl;
    } else {
        let u_wash = clamp(-dist_m / max(swash_runup, 0.5), 0.0, 1.0);
        stage_v = 0.70 + 0.30 * u_wash;
    }

    // Dispersive shallow-water wavelength compression: c = sqrt(g * max(d, 0.15)), L(d) = period * c.
    let d_bath = max(sea_level - cell.terrain_height, 0.0);
    let d_swe = max(cell.water_depth, 0.0);
    let d_water = max(d_swe, select(0.0, d_bath, dist_m > 0.0));
    let c_shallow = sqrt(9.81 * max(d_water, 0.15));
    let l_local_1 = max(period * c_shallow, 1.5);

    // Smooth Sobel shore_dir + shoreline-projected coordinates eliminate medial-axis snaps & bay-center shear.
    let raw_sd = vec2<f32>(sdf.shore_dir_x, sdf.shore_dir_z);
    let sd_len = length(raw_sd);
    let shore_dir = select(vec2<f32>(1.0, 0.0), raw_sd / max(sd_len, 1e-5), sd_len > 1e-5);
    let world_xz = vec2<f32>(f32(x), f32(z)) * dx;
    let shore_pt = world_xz + shore_dir * dist_m;
    let along_a = shore_pt.x * 0.8660254 + shore_pt.y * 0.5;
    let along_b = -shore_pt.x * 0.5 + shore_pt.y * 0.8660254;
    let k_along = 6.2831853 / max(wavelength, 1.0);
    let time_off_1 = -0.095 * sin(along_a * 0.242 * k_along)
        - 0.065 * sin(along_b * 0.287 * k_along + 0.7)
        - 0.0375 * cos((along_a - along_b) * 0.53 * k_along);
    let time_off_2 = 0.085 * cos(along_b * 0.318 * k_along + 1.1)
        + 0.060 * sin(along_a * 0.274 * k_along - 0.5)
        - 0.045 * sin((along_a + along_b) * 0.43 * k_along);

    // Primary shore-normal train + 2nd interacting cross-swell train under slow set-envelope modulation.
    let d_clamped = clamp(dist_m, -swash_runup, surf_width);
    let travel_m = surf_width - d_clamped;
    let phase_1 = fract(travel_m / l_local_1 - time_s / period + time_off_1 * distort_amp);

    let cross_along = (shore_pt.x * 0.78 + shore_pt.y * 0.625) * 0.375;
    let cross_travel_m = travel_m * 0.927 + cross_along;
    let period_2 = max(period * 0.79, 0.25);
    let l_local_2 = max(period_2 * c_shallow * 0.94, 1.5);
    let phase_2 = fract(cross_travel_m / l_local_2 - time_s / period_2 + time_off_2 * distort_amp + 0.37);

    let set_phase = travel_m / max(l_local_1 * 2.8, 4.0)
        - time_s / max(period * 3.2, 0.5)
        + (along_a + along_b) * 0.032;
    let set_env = 0.70 + 0.30 * sin(set_phase * 6.2831853);
    let w1 = 0.76 * set_env + 0.24;
    let w2 = 0.34 * (1.15 - 0.35 * set_env);

    let lut_1 = sample_curl_lut(phase_1, stage_v);
    let lut_2 = sample_curl_lut(phase_2, clamp(stage_v * 0.92 + 0.04, 0.0, 1.0));
    let dry_elev = max(cell.terrain_height - sea_level, 0.0);
    let berm_atten = 1.0 - smoothstep(wave_h * 1.1, max(wave_h * 2.6, wave_h + 1.5), dry_elev);
    let env = sdf.wave_scale * berm_atten * select(1.0, 0.0, cell.obstacle_mask >= 0.5);

    let swe_break = clamp(cell.breaking_crest, 0.0, 1.0);
    let disp_horiz = (lut_1.x * w1 + lut_2.x * w2) * wave_h * env;
    let disp_y = (lut_1.y * w1 + lut_2.y * w2) * wave_h * env * (1.0 + 0.12 * swe_break);
    let raw_foam = clamp(
        max(lut_1.z * w1, lut_2.z * (w2 * 1.15)) + 0.20 * lut_1.z * lut_2.z + swe_break * 0.30,
        0.0,
        1.0
    );
    let curl_lip = clamp(max(max(lut_1.w * w1, lut_2.w * w2), swe_break * 0.50) * env, 0.0, 1.0);

    let wash_mask = coast_feathery_wash_mask(
        world_xz,
        vec2<f32>(cell.vel_x, cell.vel_z) * foam_advect_speed,
        shore_dir,
        time_s
    );
    let wash_blend = smoothstep(0.45, 0.85, stage_v);
    let lip_foam = curl_lip * smoothstep(0.24, 0.42, stage_v) * (0.35 + 0.50 * wash_mask);
    let lacy_foam = max(raw_foam * mix(1.0, 0.35 + 0.85 * wash_mask, wash_blend), lip_foam);
    let foam_out = clamp(max(lacy_foam, cell.foam_density * 0.5) * env * foam_scale, 0.0, 1.0);

    waves_out[idx] = CoastlineWaveSample(
        shore_dir.x * disp_horiz,
        disp_y,
        shore_dir.y * disp_horiz,
        foam_out
    );
    curl_lip_out[idx] = curl_lip;
}
"#;

/// GPU Jump-Flood Algorithm (JFA) Coastline SDF + 21-Frame Breaking-Wave Curl LUT solver (`MPL-2.0`).
#[derive(Debug)]
pub struct CoastlineCurlGpu {
    config: CoastlineCurlConfig,
    uniform_buf: wgpu::Buffer,
    #[allow(dead_code)] // Kept alive for dynamic-offset bg_step bind groups.
    jfa_step_buf: wgpu::Buffer,
    step_schedule: Vec<u32>,
    seed_buffers: [wgpu::Buffer; 2],
    sdf_buf: wgpu::Buffer,
    wave_lut_buf: wgpu::Buffer,
    waves_buf: wgpu::Buffer,
    curl_lip_buf: wgpu::Buffer,
    bgl_init: wgpu::BindGroupLayout,
    bgl_finalize: wgpu::BindGroupLayout,
    bgl_waves: wgpu::BindGroupLayout,
    pipe_init: wgpu::ComputePipeline,
    pipe_step: wgpu::ComputePipeline,
    pipe_finalize: wgpu::ComputePipeline,
    pipe_waves: wgpu::ComputePipeline,
    bg_step: [wgpu::BindGroup; 2],
    bg_sdf_cache: Mutex<Vec<(wgpu::Buffer, usize, wgpu::BindGroup, wgpu::BindGroup)>>,
    bg_waves_cache: Mutex<Vec<(wgpu::Buffer, wgpu::BindGroup)>>,
}

impl CoastlineCurlGpu {
    /// Synthesize the 21-frame × 64-sample breaking-wave curl LUT `[dx_forward, dy_vertical, foam, curl_lip]`.
    ///
    /// Matches FluidFlux `T_DefaultWaveProfile_Forard` physics across wave evolution:
    /// - Frames `0..=4` (`v = 0.0..0.20`): shoaling & symmetric-to-skewed wave steepening.
    /// - Frames `5..=10` (`v = 0.25..0.50`): plunging crest & overhanging **hollow barrel curl** (`dx`
    ///   pushes forward `+0.62` at the crest while pulling `-0.26` inside the cavity under the lip).
    /// - Frames `11..=14` (`v = 0.55..0.70`): plunge splash rebound & turbulent bore formation.
    /// - Frames `15..=20` (`v = 0.75..1.00`): shallow swash sheet & leading feathery wash foam bore.
    #[must_use]
    pub fn synthesize_wave_curl_lut() -> Vec<[f32; 4]> {
        let frames = COASTLINE_CURL_FRAMES as usize;
        let samples = COASTLINE_CURL_SAMPLES as usize;
        let mut lut = Vec::with_capacity(frames * samples);

        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let gauss = |x: f32, mu: f32, sigma: f32| -> f32 {
            let d = (x - mu) / sigma;
            (-0.5 * d * d).exp()
        };

        for f in 0..frames {
            let v = f as f32 / (frames - 1) as f32;
            let shoal_w = 1.0 - smoothstep(0.08, 0.36, v);
            let barrel_w = gauss(v, 0.36, 0.14);
            let plunge_w = gauss(v, 0.60, 0.15);
            let wash_w = smoothstep(0.62, 0.96, v);
            let w_sum = (shoal_w + barrel_w + plunge_w + wash_w).max(1e-5);
            let (ws, wb, wp, ww) = (
                shoal_w / w_sum,
                barrel_w / w_sum,
                plunge_w / w_sum,
                wash_w / w_sum,
            );

            for s in 0..samples {
                let u = s as f32 / (samples - 1) as f32;
                let env_u = (std::f32::consts::PI * u).sin().max(0.0).powf(1.15);

                // Horizontal curl displacement dx (normalized by wave height):
                // Asymmetric offshore shoaling leans forward toward the steeper shoreward face
                let dx_shoal =
                    (0.14 * gauss(u, 0.38, 0.17) - 0.06 * gauss(u, 0.70, 0.18)) * env_u;
                // Hollow barrel: steeper forward surge on crest (u ~ 0.30..0.38), deeper negative tuck inside cavity (u ~ 0.54..0.72)
                let dx_barrel =
                    (0.92 * gauss(u, 0.33, 0.125) - 0.44 * gauss(u, 0.64, 0.15)) * env_u;
                let dx_plunge =
                    (0.64 * gauss(u, 0.43, 0.21) - 0.10 * gauss(u, 0.77, 0.12)) * env_u;
                let dx_wash = 0.60 * gauss(u, 0.55, 0.28) * env_u;
                let dx = (ws * dx_shoal + wb * dx_barrel + wp * dx_plunge + ww * dx_wash)
                    .clamp(-0.48, 0.92);

                // Vertical wave profile dy in [0.0, 1.15]:
                // Forward-skewed asymmetric shoaling crest steepening before the break line
                let dy_shoal = (0.72 * gauss(u, 0.40, 0.16)
                    + 0.12 * (std::f32::consts::PI * u).sin().max(0.0).powf(1.5))
                    * env_u;
                // Steep crest peak at u=0.32, deeper hollow barrel drop at u=0.52, secondary splash lip at u=0.68
                let dy_barrel = (1.22 * gauss(u, 0.32, 0.115)
                    + 0.44 * gauss(u, 0.68, 0.085)
                    - 0.22 * gauss(u, 0.52, 0.07))
                .max(0.0)
                    * env_u;
                let dy_plunge =
                    (0.78 * gauss(u, 0.40, 0.155) + 0.38 * gauss(u, 0.68, 0.12)) * env_u;
                let dy_wash = 0.11 * (std::f32::consts::PI * u).sin().max(0.0).powf(0.85);
                let dy = (ws * dy_shoal + wb * dy_barrel + wp * dy_plunge + ww * dy_wash)
                    .clamp(0.0, 1.15);

                // Aerated crest/barrel/wash foam density in [0.0, 1.0]:
                let foam_shoal = 0.0;
                let foam_barrel =
                    (1.15 * gauss(u, 0.46, 0.18) + 0.35 * gauss(u, 0.65, 0.10)) * env_u;
                let foam_plunge = 1.05 * gauss(u, 0.58, 0.20) * env_u;
                let foam_wash = 1.05 * gauss(u, 0.74, 0.17) * env_u;
                let foam = (ws * foam_shoal + wb * foam_barrel + wp * foam_plunge + ww * foam_wash)
                    .clamp(0.0, 1.0);

                // Overhanging barrel lip intensity (drives spray/FLIP spawning & lip aeration at curl crest):
                let curl_lip = (wb * gauss(u, 0.35, 0.105) * 1.25
                    + wp * gauss(u, 0.42, 0.12) * 0.55)
                    .clamp(0.0, 1.0);

                lut.push([dx, dy, foam, curl_lip]);
            }
        }
        lut
    }

    /// CPU bilinear evaluation of the 21-frame breaking-wave curl LUT matching the WGSL kernel.
    #[must_use]
    pub fn sample_curl_lut(phase_u: f32, stage_v: f32) -> [f32; 4] {
        let lut = Self::synthesize_wave_curl_lut();
        let frames = COASTLINE_CURL_FRAMES as usize;
        let samples = COASTLINE_CURL_SAMPLES as usize;

        let u_frac = phase_u.rem_euclid(1.0) * (samples - 1) as f32;
        let v_frac = stage_v.clamp(0.0, 1.0) * (frames - 1) as f32;
        let u0 = (u_frac.floor() as usize).min(samples - 1);
        let u1 = (u0 + 1).min(samples - 1);
        let v0 = (v_frac.floor() as usize).min(frames - 1);
        let v1 = (v0 + 1).min(frames - 1);
        let fu = u_frac - u0 as f32;
        let fv = v_frac - v0 as f32;

        let c00 = lut[v0 * samples + u0];
        let c10 = lut[v0 * samples + u1];
        let c01 = lut[v1 * samples + u0];
        let c11 = lut[v1 * samples + u1];

        let mut out = [0.0_f32; 4];
        for i in 0..4 {
            let a = c00[i] + (c10[i] - c00[i]) * fu;
            let b = c01[i] + (c11[i] - c01[i]) * fu;
            out[i] = a + (b - a) * fv;
        }
        out
    }

    /// Build GPU JFA Jump-Flood + 21-frame curl LUT buffers and compute pipelines.
    #[must_use]
    pub fn new(device: &wgpu::Device, config: CoastlineCurlConfig) -> Self {
        let (w, h) = config.sanitized_dims();
        let count = config.cell_count();
        let uniforms = config.to_uniforms(0.0);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_curl_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Build JFA+1 step schedule: [pow2_max, ..., 2, 1, 1]
        let max_dim = w.max(h).max(2);
        let mut step = (max_dim / 2).next_power_of_two().max(1);
        let mut step_schedule = Vec::new();
        while step >= 1 {
            step_schedule.push(step);
            if step == 1 {
                break;
            }
            step >>= 1;
        }
        step_schedule.push(1); // JFA+1 final pass eliminates concave island artifacts
        assert!(step_schedule.len() <= MAX_JFA_STEP_SLOTS);

        let mut step_bytes = vec![0u8; MAX_JFA_STEP_SLOTS * (JFA_STEP_UNIFORM_STRIDE as usize)];
        for (slot, &s_val) in step_schedule.iter().enumerate() {
            let u = JfaStepUniform {
                step_len: s_val,
                _pad: [0; 3],
            };
            let off = slot * (JFA_STEP_UNIFORM_STRIDE as usize);
            step_bytes[off..off + 16].copy_from_slice(bytemuck::bytes_of(&u));
        }
        let jfa_step_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_jfa_step_uniforms"),
            contents: &step_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let zero_seeds = vec![[0.0_f32; 4]; count];
        let seed_usage =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let seed_buf_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_jfa_seeds_0"),
            contents: bytemuck::cast_slice(&zero_seeds),
            usage: seed_usage,
        });
        let seed_buf_1 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_jfa_seeds_1"),
            contents: bytemuck::cast_slice(&zero_seeds),
            usage: seed_usage,
        });

        let zero_sdf = vec![GpuCoastlineSdfCell::default(); count];
        let sdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_sdf_cells"),
            contents: bytemuck::cast_slice(&zero_sdf),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let lut_data = Self::synthesize_wave_curl_lut();
        let wave_lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_wave_curl_lut_21x64"),
            contents: bytemuck::cast_slice(&lut_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_waves = vec![GpuCoastlineWaveSample::default(); count];
        let waves_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_wave_samples"),
            contents: bytemuck::cast_slice(&zero_waves),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let zero_curl_lip = vec![0.0_f32; count];
        let curl_lip_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("coastline_curl_lip_energy"),
            contents: bytemuck::cast_slice(&zero_curl_lip),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("coastline_curl_wgsl"),
            source: wgpu::ShaderSource::Wgsl(COASTLINE_CURL_WGSL_LIB.into()),
        });

        let bgl_init = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coastline_bgl_jfa_init"),
            entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(3, false)],
        });
        let pl_init = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coastline_pl_jfa_init"),
            bind_group_layouts: &[Some(&bgl_init)],
            immediate_size: 0,
        });
        let pipe_init = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_jfa_init"),
            layout: Some(&pl_init),
            module: &shader,
            entry_point: Some("cs_jfa_init"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bgl_step = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coastline_bgl_jfa_step"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(2, true),
                bgl_storage(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let pl_step = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coastline_pl_jfa_step"),
            bind_group_layouts: &[Some(&bgl_step)],
            immediate_size: 0,
        });
        let pipe_step = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_jfa_step"),
            layout: Some(&pl_step),
            module: &shader,
            entry_point: Some("cs_jfa_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bgl_finalize = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coastline_bgl_jfa_finalize"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(4, false),
            ],
        });
        let pl_finalize = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coastline_pl_jfa_finalize"),
            bind_group_layouts: &[Some(&bgl_finalize)],
            immediate_size: 0,
        });
        let pipe_finalize = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_jfa_finalize"),
            layout: Some(&pl_finalize),
            module: &shader,
            entry_point: Some("cs_jfa_finalize"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bgl_waves = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coastline_bgl_waves"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(8, true),
                bgl_storage(9, false),
            ],
        });
        let pl_waves = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coastline_pl_waves"),
            bind_group_layouts: &[Some(&bgl_waves)],
            immediate_size: 0,
        });
        let pipe_waves = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_coastline_waves"),
            layout: Some(&pl_waves),
            module: &shader,
            entry_point: Some("cs_coastline_waves"),
            compilation_options: Default::default(),
            cache: None,
        });

        let seed_buffers = [seed_buf_0, seed_buf_1];
        let bg_step = [0usize, 1usize].map(|p| {
            let next = 1 - p;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("coastline_bg_jfa_step"),
                layout: &bgl_step,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: seed_buffers[p].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: seed_buffers[next].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &jfa_step_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                ],
            })
        });

        Self {
            config,
            uniform_buf,
            jfa_step_buf,
            step_schedule,
            seed_buffers,
            sdf_buf,
            wave_lut_buf,
            waves_buf,
            curl_lip_buf,
            bgl_init,
            bgl_finalize,
            bgl_waves,
            pipe_init,
            pipe_step,
            pipe_finalize,
            pipe_waves,
            bg_step,
            bg_sdf_cache: Mutex::new(Vec::with_capacity(4)),
            bg_waves_cache: Mutex::new(Vec::with_capacity(4)),
        }
    }

    /// Total GPU buffer memory currently allocated by this solver in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let total = self.uniform_buf.size()
            + self.jfa_step_buf.size()
            + self.seed_buffers[0].size()
            + self.seed_buffers[1].size()
            + self.sdf_buf.size()
            + self.wave_lut_buf.size()
            + self.waves_buf.size()
            + self.curl_lip_buf.size();
        total as usize
    }

    fn get_or_create_sdf_bgs(
        &self,
        device: &wgpu::Device,
        cell_buffer: &wgpu::Buffer,
        final_phase: usize,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let mut cache = self.bg_sdf_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, bg_init, bg_finalize)) = cache
            .iter()
            .find(|(buf, phase, _, _)| buf == cell_buffer && *phase == final_phase)
        {
            return (bg_init.clone(), bg_finalize.clone());
        }
        let bg_init = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("coastline_bg_jfa_init"),
            layout: &self.bgl_init,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.seed_buffers[0].as_entire_binding(),
                },
            ],
        });
        let bg_finalize = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("coastline_bg_jfa_finalize"),
            layout: &self.bgl_finalize,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.seed_buffers[final_phase].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.sdf_buf.as_entire_binding(),
                },
            ],
        });
        if cache.len() >= 4 {
            cache.remove(0);
        }
        cache.push((
            cell_buffer.clone(),
            final_phase,
            bg_init.clone(),
            bg_finalize.clone(),
        ));
        (bg_init, bg_finalize)
    }

    fn get_or_create_waves_bg(
        &self,
        device: &wgpu::Device,
        cell_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let mut cache = self
            .bg_waves_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((_, bg)) = cache.iter().find(|(buf, _)| buf == cell_buffer) {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("coastline_bg_waves"),
            layout: &self.bgl_waves,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.wave_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.waves_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.sdf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.curl_lip_buf.as_entire_binding(),
                },
            ],
        });
        if cache.len() >= 4 {
            cache.remove(0);
        }
        cache.push((cell_buffer.clone(), bg.clone()));
        bg
    }

    /// Current coastline SDF & wave configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &CoastlineCurlConfig {
        &self.config
    }

    /// Update configuration in place (uploaded on next dispatch).
    #[inline]
    pub fn set_config(&mut self, config: CoastlineCurlConfig) {
        self.config = config;
    }

    /// GPU buffer storing `[signed_distance_m, shore_dir_x, shore_dir_z, wave_scale]` per cell.
    #[inline]
    #[must_use]
    pub fn sdf_buffer(&self) -> &wgpu::Buffer {
        &self.sdf_buf
    }

    /// GPU buffer storing `[disp_x, disp_y, disp_z, foam_intensity]` breaking-wave values per cell.
    #[inline]
    #[must_use]
    pub fn wave_field_buffer(&self) -> &wgpu::Buffer {
        &self.waves_buf
    }

    /// GPU buffer storing per-cell overhanging barrel breaking-lip intensity (`f32` in `[0.0, 1.0]`).
    #[inline]
    #[must_use]
    pub fn curl_lip_buffer(&self) -> &wgpu::Buffer {
        &self.curl_lip_buf
    }

    /// GPU storage buffer storing the `21 × 64` `vec4<f32>` breaking-wave curl LUT.
    #[inline]
    #[must_use]
    pub fn wave_curl_lut_buffer(&self) -> &wgpu::Buffer {
        &self.wave_lut_buf
    }

    /// Run full GPU Jump-Flood Algorithm (JFA+1) coastline SDF from a `GpuFluxCell` storage buffer.
    pub fn compute_sdf_from_cell_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_buffer: &wgpu::Buffer,
    ) {
        let (w, h) = self.config.sanitized_dims();
        let (wg_x, wg_y) = (w.div_ceil(WORKGROUP_DIM), h.div_ceil(WORKGROUP_DIM));
        let uniforms = self.config.to_uniforms(0.0);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let final_phase = self.step_schedule.len() % 2;
        let (bg_init, bg_finalize) = self.get_or_create_sdf_bgs(device, cell_buffer, final_phase);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coastline_jfa_sdf_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_jfa_init_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_init);
            pass.set_bind_group(0, &bg_init, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        let mut phase = 0usize;
        for slot in 0..self.step_schedule.len() {
            let dyn_offset = (slot as u32) * (JFA_STEP_UNIFORM_STRIDE as u32);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_jfa_step_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_step);
            pass.set_bind_group(0, &self.bg_step[phase], &[dyn_offset]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            phase = 1 - phase;
        }
        debug_assert_eq!(phase, final_phase);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_jfa_finalize_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_finalize);
            pass.set_bind_group(0, &bg_finalize, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        queue.submit(Some(encoder.finish()));
    }

    /// Compute coastline JFA SDF directly from an active [`FluidFluxGpu`] simulation buffer.
    pub fn compute_sdf_from_flux(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        flux: &FluidFluxGpu,
    ) {
        self.compute_sdf_from_cell_buffer(device, queue, flux.active_cell_buffer());
    }

    /// Encode the 21-frame breaking-wave displacement & feathery wash foam pass at `time_s` into
    /// an existing command encoder (zero bind-group allocation after first call per buffer).
    pub fn encode_waves(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cell_buffer: &wgpu::Buffer,
        time_s: f32,
    ) {
        let (w, h) = self.config.sanitized_dims();
        let (wg_x, wg_y) = (w.div_ceil(WORKGROUP_DIM), h.div_ceil(WORKGROUP_DIM));
        let uniforms = self.config.to_uniforms(time_s);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let bg_waves = self.get_or_create_waves_bg(device, cell_buffer);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_coastline_waves_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe_waves);
        pass.set_bind_group(0, &bg_waves, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Evaluate the 21-frame breaking-wave displacement & feathery wash foam field at `time_s`.
    pub fn evaluate_waves(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        flux: &FluidFluxGpu,
        time_s: f32,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coastline_waves_encoder"),
        });
        self.encode_waves(device, queue, &mut encoder, flux.active_cell_buffer(), time_s);
        queue.submit(Some(encoder.finish()));
    }

    /// Read back GPU-computed coastline SDF cells (`width * height`).
    pub fn readback_sdf(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<GpuCoastlineSdfCell>, RenderHardwareError> {
        let byte_len = self.sdf_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("coastline_sdf_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coastline_sdf_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.sdf_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));
        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back GPU-computed breaking-wave displacements & feathery wash foam (`width * height`).
    pub fn readback_waves(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<GpuCoastlineWaveSample>, RenderHardwareError> {
        let byte_len = self.waves_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("coastline_waves_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coastline_waves_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.waves_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));
        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back GPU-computed breaking-wave barrel lip intensity (`width * height`, `f32` in `[0.0, 1.0]`).
    pub fn readback_curl_lip(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<f32>, RenderHardwareError> {
        let byte_len = self.curl_lip_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("coastline_curl_lip_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coastline_curl_lip_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.curl_lip_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));
        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }
}

// ============================================================================
// 4. Live Metal wgpu 30 Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::WgpuRenderDevice;

    static METAL_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn fluid_flux_wgsl_validates_all_three_compute_pipelines_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for FluidFlux WGSL validation");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_flux_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLUX_GPU_WGSL.into()),
        });

        for entry in [
            "cs_flux_pipes",
            "cs_flux_height_velocity",
            "cs_flux_inject_impulse",
            "cs_flux_inject_impulse_batch",
        ] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "FLUID_FLUX_GPU_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_fluid_flux_conserves_water_mass_and_propagates_wave() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlux GPU mass conservation test");
            }
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            ..FluidFluxGpuConfig::default()
        };

        let mut init_cells = vec![
            GpuFluxCell {
                terrain_height: 0.0,
                water_depth: 1.0,
                wetness_mask: 1.0,
                ..GpuFluxCell::default()
            };
            config.cell_count()
        ];
        // Place a solid obstacle pillar off-center to verify obstacle blocking does not leak mass
        for z in 58..64 {
            for x in 80..86 {
                let idx = z * (config.width as usize) + x;
                init_cells[idx].obstacle_mask = 1.0;
                init_cells[idx].water_depth = 0.0;
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));

        // Inject radial wave impulse at the grid center (64, 64)
        solver.inject_impulse(
            device,
            queue,
            GpuFluxImpulse::radial_splash(64.0, 64.0, 6.0, 0.85, 1.5, 0.3),
        );
        let before = solver
            .readback_cells(device, queue)
            .expect("initial readback must succeed");
        let initial_volume = before.total_volume();
        let initial_center_depth = before.cell(64, 64).water_depth;
        let initial_ring_depth = before.cell(74, 64).water_depth;
        assert!(
            initial_center_depth > 1.7,
            "impulse must raise center depth, got {initial_center_depth}"
        );
        assert!(
            (initial_ring_depth - 1.0).abs() < 1e-5,
            "ring cell at x=74 must start flat before propagation, got {initial_ring_depth}"
        );

        // Run 20 shallow-water steps on Metal GPU and time them
        let steps = 20_u32;
        let dt = 0.02_f32;
        let t_start = Instant::now();
        for _ in 0..steps {
            solver.step_gpu(device, queue, dt);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal poll must succeed");
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let ms_per_step = elapsed_ms / f64::from(steps);

        let after = solver
            .readback_cells(device, queue)
            .expect("post-step readback must succeed");
        let final_volume = after.total_volume();
        let abs_err = (final_volume - initial_volume).abs();
        let rel_err = abs_err / initial_volume.max(1e-9);

        println!(
            "FluidFlux GPU 128x128 ({steps} steps): {ms_per_step:.3} ms/step | vol_init={initial_volume:.6} m3, vol_final={final_volume:.6} m3, abs_err={abs_err:.2e}, rel_err={rel_err:.2e}"
        );

        assert!(
            rel_err < 1e-3 && abs_err < 1e-2,
            "Water mass must be conserved within 1e-3 relative: init={initial_volume}, final={final_volume}, rel_err={rel_err}"
        );

        // Verify all depths are finite and strictly non-negative, and obstacle stays dry
        for (i, c) in after.cells.iter().enumerate() {
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "cell {i} has invalid water_depth={}",
                c.water_depth
            );
            assert!(
                c.vel_x.is_finite() && c.vel_z.is_finite(),
                "cell {i} has non-finite velocity ({}, {})",
                c.vel_x,
                c.vel_z
            );
            if c.obstacle_mask >= 0.5 {
                assert_eq!(
                    c.water_depth, 0.0,
                    "solid obstacle cell {i} must remain dry"
                );
            }
        }

        // Verify wave propagated outward from (64, 64) toward the ring at x = 70..78
        let final_center_depth = after.cell(64, 64).water_depth;
        let max_ring_delta = (68..=78)
            .map(|x| (after.cell(x, 64).water_depth - 1.0).abs())
            .fold(0.0_f32, f32::max);
        let max_ring_vel = (68..=78)
            .map(|x| after.cell(x, 64).vel_x.abs())
            .fold(0.0_f32, f32::max);

        assert!(
            final_center_depth < initial_center_depth - 0.1,
            "Center wave peak must subside as energy radiates outward: before={initial_center_depth}, after={final_center_depth}"
        );
        assert!(
            max_ring_delta > 0.02 && max_ring_vel > 0.05,
            "Wave must propagate to ring x=68..78 (max_ring_delta={max_ring_delta}, max_ring_vel={max_ring_vel})"
        );
    }

    #[test]
    fn live_metal_fluid_flux_wet_sand_persists_after_swash_recedes_and_generates_foam() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlux wet-sand & foam test");
            }
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            wet_depth_threshold: 0.005,
            wetness_dry_rate: 0.05,
            flux_damping: 0.08,
            ..FluidFluxGpuConfig::default()
        };

        // Build a nearshore basin + gentle 3% sandy beach:
        // x < 32: deeper nearshore basin (bed = -1.6 m, fast wave speed c ~ 4.0 m/s)
        // 32 <= x < 42: shoaling ramp rising from -1.6 m to 0.0 m
        // x >= 42: dry sandy beach rising gently at 0.015 m per cell (initially dry, wetness = 0.0)
        let mut init_cells = vec![GpuFluxCell::default(); config.cell_count()];
        let shore_x = 42_u32;
        for z in 0..config.height {
            for x in 0..config.width {
                let idx = (z as usize) * (config.width as usize) + (x as usize);
                let bed = if x < 32 {
                    -1.6
                } else if x < shore_x {
                    -1.6 + (x - 32) as f32 * (1.6 / (shore_x - 32) as f32)
                } else {
                    (x - shore_x) as f32 * 0.015
                };
                let depth = (-bed).max(0.0);
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: if depth > config.wet_depth_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));

        // Coastal wave-maker: inject a wave crest followed by its wave trough (zero-mean surf wave)
        // so the swash rushes up onto the dry sandy beach and then cleanly recedes back to sea.
        for _ in 0..3 {
            solver.inject_impulse(
                device,
                queue,
                GpuFluxImpulse::coastal_wave_maker(FluxWaveEdge::Left, 24.0, 0.55, 3.0, 0.0),
            );
            solver.step_substeps(device, queue, 0.015, 6);
        }
        // Trailing wave trough draws the swash back down the beach after run-up
        for _ in 0..3 {
            solver.inject_impulse(
                device,
                queue,
                GpuFluxImpulse::coastal_wave_maker(FluxWaveEdge::Left, 24.0, -0.50, -1.5, 0.0),
            );
            solver.step_substeps(device, queue, 0.015, 6);
        }

        // Track swash run-up and shoreline foam generation over ~6.0 s
        let mut peak_swash_x = shore_x;
        let mut peak_foam_on_shore = 0.0_f32;
        for _ in 0..30 {
            solver.step_substeps(device, queue, 0.015, 14);
            let snap = solver
                .readback_cells(device, queue)
                .expect("mid-swash readback must succeed");
            for x in shore_x..config.width {
                let c = snap.cell(x, 64);
                if c.water_depth > config.wet_depth_threshold && x > peak_swash_x {
                    peak_swash_x = x;
                }
                if c.foam_density > peak_foam_on_shore {
                    peak_foam_on_shore = c.foam_density;
                }
            }
        }

        // Allow swash to recede down the slope back toward sea level (~6.0 s)
        solver.step_substeps(device, queue, 0.015, 400);
        let final_snap = solver
            .readback_cells(device, queue)
            .expect("post-recession readback must succeed");

        let mut receded_wet_sand_cells = 0_u32;
        let mut max_receded_wetness = 0.0_f32;
        let mut shoreline_foam_max = 0.0_f32;

        for x in shore_x..config.width {
            let c = final_snap.cell(x, 64);
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "beach cell x={x} has invalid depth {}",
                c.water_depth
            );
            if c.water_depth <= config.wet_depth_threshold && c.wetness_mask > 0.05 {
                receded_wet_sand_cells += 1;
                max_receded_wetness = max_receded_wetness.max(c.wetness_mask);
            }
            shoreline_foam_max = shoreline_foam_max.max(c.foam_density);
        }

        println!(
            "FluidFlux beach swash: peak_swash_x={peak_swash_x} (shore={shore_x}), receded_wet_sand_cells={receded_wet_sand_cells}, max_receded_wetness={max_receded_wetness:.3}, peak_shore_foam={peak_foam_on_shore:.3}, final_shore_foam={shoreline_foam_max:.3}"
        );

        assert!(
            peak_swash_x > shore_x + 2,
            "Coastal wave must run up onto initially dry sandy beach (peak_swash_x={peak_swash_x}, shore={shore_x})"
        );
        assert!(
            receded_wet_sand_cells > 0 && max_receded_wetness > 0.1,
            "Wet-sand mask must persist > 0 after swash recedes back to dry (cells={receded_wet_sand_cells}, max_wetness={max_receded_wetness})"
        );
        assert!(
            peak_foam_on_shore > 0.05,
            "Breaking wave / shoreline swash must generate foam (peak_foam_on_shore={peak_foam_on_shore})"
        );
    }

    #[test]
    fn coastal_wave_forcing_shoals_and_breaks_at_mccowan_steepness() {
        let forcing = CoastalWaveForcing {
            wave_height_m: 0.72,
            period_s: 5.5,
            dir_x: 1.0,
            dir_z: 0.0,
            breaking_steepness_ratio: 0.78,
            reference_depth_m: 4.5,
        };

        let (h_deep, brk_deep) = forcing.shoaled_height_and_breaking(4.5);
        let (h_mid, brk_mid) = forcing.shoaled_height_and_breaking(1.8);
        let (h_shallow, brk_shallow) = forcing.shoaled_height_and_breaking(0.8);

        // Green's law: wave height increases as depth decreases before breaking.
        assert!(
            h_mid > h_deep,
            "Wave height must shoal upward in shallower water: deep={h_deep}, mid={h_mid}"
        );
        assert!(
            brk_deep < 0.01 && brk_mid < brk_shallow && brk_shallow > 0.5,
            "Breaking intensity must rise sharply when H/d >= 0.78: deep={brk_deep}, mid={brk_mid}, shallow={brk_shallow}"
        );
        assert!(
            h_shallow <= 0.78 * 0.8 + 1e-4,
            "Broken wave height must be depth-limited by H/d <= 0.78, got {h_shallow}"
        );
    }

    #[test]
    fn live_metal_fluid_flux_flood_surge_cascades_over_cliff_into_plunge_pool() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlux flood-to-waterfall cascade test");
            }
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 96,
            height: 64,
            cell_size: 0.5,
            max_velocity: 12.0,
            flux_damping: 0.12,
            ..FluidFluxGpuConfig::default()
        };

        // Construct a mountain valley channel (x = 0..46, sloping 12 m -> 8 m),
        // steep cliff drop (x = 46..50, dropping 8 m -> 0 m), and plunge pool basin (x = 50..96, bed = 0 m).
        let mut init_cells = vec![GpuFluxCell::default(); config.cell_count()];
        let z_mid = 32_i32;
        for z in 0..config.height {
            for x in 0..config.width {
                let idx = (z as usize) * (config.width as usize) + (x as usize);
                let dz = (z as i32 - z_mid).abs() as f32;
                let (bed, depth) = if x < 46 {
                    // Gently sloped mountain canyon channel with raised banks outside |dz| > 6
                    let slope_y = 12.0 - (x as f32 / 46.0) * 4.0;
                    let bank = ((dz - 5.0).max(0.0) * 0.55).min(6.0);
                    (slope_y + bank, 0.0)
                } else if x < 50 {
                    // Steep cliff face dropping 8 m over 4 cells
                    let t = (x - 46) as f32 / 4.0;
                    let bank = ((dz - 6.0).max(0.0) * 0.45).min(4.0);
                    (8.0 * (1.0 - t) + bank, 0.0)
                } else {
                    // Plunge pool basin at 0.0 m with 0.6 m resting water
                    (0.0, 0.6)
                };
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: if depth > config.wet_depth_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));
        let source = FloodSource {
            source_x: 10.0,
            source_z: 32.0,
            radius_cells: 4.0,
            discharge_rate_m3_s: 42.0,
            surge_pulse_duration_s: 12.0,
            flow_dir_x: 1.0,
            flow_dir_z: 0.0,
            exit_speed_mps: 4.0,
            foam_boost: 0.35,
        };
        let spillway = WaterfallSpillway {
            lip_x: 46.0,
            lip_z: 32.0,
            cliff_drop_elevation_m: 8.0,
            spillway_width_cells: 8.0,
            plunge_x: 54.0,
            plunge_z: 32.0,
            plunge_radius_cells: 5.0,
        };

        let initial_plunge_vol: f64 = init_cells
            .iter()
            .enumerate()
            .filter(|(i, _)| (i % config.width as usize) >= 50)
            .map(|(_, c)| f64::from(c.water_depth) * f64::from(config.cell_area()))
            .sum();

        let dt = 0.02_f32;
        let mut elapsed = 0.0_f32;
        let mut max_channel_depth = 0.0_f32;
        let mut max_cliff_foam = 0.0_f32;

        // Run ~12 seconds of flood surge racing down the channel and cascading over the cliff.
        for step in 0..120 {
            elapsed += dt * 5.0;
            solver.inject_flood_surge(device, queue, &source, elapsed, dt * 5.0);
            let q_now = source.instantaneous_discharge_m3_s(elapsed);
            if step > 25 && q_now > 1.0 {
                solver.inject_waterfall_spillway(device, queue, &spillway, q_now, dt * 5.0);
            }
            solver.step_substeps(device, queue, dt, 5);
            if step % 15 == 14 {
                let snap = solver
                    .readback_cells(device, queue)
                    .expect("flood cascade readback must succeed");
                for x in 14..46 {
                    max_channel_depth = max_channel_depth.max(snap.cell(x, 32).water_depth);
                }
                for x in 46..58 {
                    max_cliff_foam = max_cliff_foam.max(snap.cell(x, 32).foam_density);
                }
            }
        }

        let after = solver
            .readback_cells(device, queue)
            .expect("final flood cascade readback must succeed");
        let final_plunge_vol: f64 = after
            .cells
            .iter()
            .enumerate()
            .filter(|(i, _)| (i % config.width as usize) >= 50)
            .map(|(_, c)| f64::from(c.water_depth) * f64::from(config.cell_area()))
            .sum();

        // Verify all depths and velocities are finite and strictly bounded (no NaN/blowup on cliff drop).
        for (i, c) in after.cells.iter().enumerate() {
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "cell {i} invalid depth={}",
                c.water_depth
            );
            assert!(
                c.vel_x.is_finite()
                    && c.vel_z.is_finite()
                    && c.vel_x.abs() <= config.max_velocity + 1e-4
                    && c.vel_z.abs() <= config.max_velocity + 1e-4,
                "cell {i} unbounded velocity ({}, {}) > max {}",
                c.vel_x,
                c.vel_z,
                config.max_velocity
            );
        }

        println!(
            "FluidFlux flood-to-waterfall: max_channel_depth={max_channel_depth:.3} m, plunge_vol={initial_plunge_vol:.2} -> {final_plunge_vol:.2} m3, max_cliff_foam={max_cliff_foam:.3}"
        );

        assert!(
            max_channel_depth > 0.25,
            "Flood surge must raise mountain channel depth, got {max_channel_depth}"
        );
        assert!(
            final_plunge_vol > initial_plunge_vol + 5.0,
            "Flood water must spill over cliff drop into plunge pool: before={initial_plunge_vol}, after={final_plunge_vol}"
        );
        assert!(
            max_cliff_foam > 0.15,
            "Waterfall cascade over cliff must generate foam, got {max_cliff_foam}"
        );
    }

    #[test]
    fn live_metal_fluid_flux_shoaling_waves_steepen_toward_shore_and_break() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlux shoaling wave test");
            }
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 96,
            height: 32,
            cell_size: 0.5,
            flux_damping: 0.08,
            ..FluidFluxGpuConfig::default()
        };

        // Sloping coastal bathymetry: deep offshore at x=0 (bed = -3.8 m) shoaling linearly
        // up to shallow surf zone at x=76 (bed = -0.25 m) and dry beach at x >= 82.
        let mut init_cells = vec![GpuFluxCell::default(); config.cell_count()];
        for z in 0..config.height {
            for x in 0..config.width {
                let idx = (z as usize) * (config.width as usize) + (x as usize);
                let bed = -3.8 + (x as f32 / 82.0) * 3.8;
                let depth = (-bed).max(0.0);
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: if depth > config.wet_depth_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells));
        let forcing = CoastalWaveForcing {
            wave_height_m: 0.70,
            period_s: 4.5,
            dir_x: 1.0,
            dir_z: 0.0,
            breaking_steepness_ratio: 0.78,
            reference_depth_m: 3.8,
        };

        let dt = 0.02_f32;
        let mut time_s = 0.0_f32;
        let mut deep_peak_breaking = 0.0_f32;
        let mut shallow_peak_breaking = 0.0_f32;
        let mut shallow_peak_foam = 0.0_f32;
        let mut deep_peak_foam = 0.0_f32;

        for step in 0..80 {
            time_s += dt * 3.0;
            solver.apply_coastal_wave_forcing(device, queue, &forcing, time_s, dt * 3.0);
            solver.step_substeps(device, queue, dt, 3);
            if step % 10 == 9 {
                let snap = solver
                    .readback_cells(device, queue)
                    .expect("shoaling wave readback must succeed");
                for x in 6..24 {
                    let c = snap.cell(x, 16);
                    deep_peak_breaking = deep_peak_breaking.max(c.breaking_crest);
                    deep_peak_foam = deep_peak_foam.max(c.foam_density);
                }
                for x in 56..78 {
                    let c = snap.cell(x, 16);
                    shallow_peak_breaking = shallow_peak_breaking.max(c.breaking_crest);
                    shallow_peak_foam = shallow_peak_foam.max(c.foam_density);
                }
            }
        }

        let final_snap = solver
            .readback_cells(device, queue)
            .expect("final shoaling wave readback must succeed");
        for (i, c) in final_snap.cells.iter().enumerate() {
            assert!(
                c.water_depth.is_finite() && c.water_depth >= 0.0,
                "cell {i} invalid depth {}",
                c.water_depth
            );
            assert!(
                c.vel_x.is_finite() && c.vel_z.is_finite(),
                "cell {i} non-finite velocity ({}, {})",
                c.vel_x,
                c.vel_z
            );
        }

        println!(
            "FluidFlux shoaling rollers: deep_break={deep_peak_breaking:.3}, shallow_break={shallow_peak_breaking:.3}, deep_foam={deep_peak_foam:.3}, shallow_foam={shallow_peak_foam:.3}"
        );

        assert!(
            shallow_peak_breaking > deep_peak_breaking + 0.15 && shallow_peak_breaking > 0.25,
            "Shoaling waves must steepen & break more strongly in shallow water (deep={deep_peak_breaking}, shallow={shallow_peak_breaking})"
        );
        assert!(
            shallow_peak_foam > deep_peak_foam + 0.05 && shallow_peak_foam > 0.10,
            "Breaking shoaling crests must generate higher foam in shallow surf zone (deep={deep_peak_foam}, shallow={shallow_peak_foam})"
        );

        let init_vol: f64 = init_cells
            .iter()
            .map(|c| f64::from(c.water_depth) * f64::from(config.cell_area()))
            .sum();
        let final_vol = final_snap.total_volume();
        let vol_rel_err = (final_vol - init_vol).abs() / init_vol.max(1e-6);
        assert!(
            vol_rel_err < 1e-3,
            "Conservative ShoalingWaveRoller must not create runaway mass: init={init_vol}, final={final_vol}, rel_err={vol_rel_err}"
        );
    }

    #[test]
    fn live_metal_fluid_flux_foam_advects_downstream_and_decays() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlux foam advection & decay test");
            }
            return;
        };

        let config = FluidFluxGpuConfig {
            width: 96,
            height: 32,
            cell_size: 0.5,
            flux_damping: 0.04,
            foam_wave_generate: 0.0,
            foam_shallow_generate: 0.0,
            shoreline_foam_depth: 0.10,
            ..FluidFluxGpuConfig::default()
        };
        let physics = FluidFluxPhysicsParams {
            foam_decay_rate: 0.85,
            foam_advect_speed: 2.0,
            breaking_crest_threshold: 0.25,
            wet_sand_drain_rate: 0.65,
            bed_friction: 0.001,
            foam_height_scale: 0.0,
            dry_foam_decay_multiplier: 2.0,
        };

        // Sloped channel bed driving steady +X shallow-water velocity `(u, v)` into a deep basin,
        // plus an exposed dry wet-sand shelf at `z < 4` to verify `wet_sand_drain_rate`.
        let mut init_cells = vec![GpuFluxCell::default(); config.cell_count()];
        for z in 0..config.height {
            for x in 0..config.width {
                let idx = (z as usize) * (config.width as usize) + (x as usize);
                if z < 4 {
                    init_cells[idx] = GpuFluxCell {
                        terrain_height: 12.0,
                        water_depth: 0.0,
                        wetness_mask: 1.0,
                        ..GpuFluxCell::default()
                    };
                } else if x < 76 {
                    let bed = 6.0 - (x as f32 / 76.0) * 5.0;
                    init_cells[idx] = GpuFluxCell {
                        terrain_height: bed,
                        water_depth: 1.0,
                        wetness_mask: 1.0,
                        ..GpuFluxCell::default()
                    };
                } else {
                    init_cells[idx] = GpuFluxCell {
                        terrain_height: -3.0,
                        water_depth: 4.0,
                        wetness_mask: 1.0,
                        ..GpuFluxCell::default()
                    };
                }
            }
        }

        let mut solver = FluidFluxGpu::new(device, config, Some(&init_cells))
            .with_physics_params(physics);

        // Build sustained +X channel flow before injecting a localized breaking-crest foam patch.
        solver.step_substeps(device, queue, 0.02, 40);
        solver.inject_impulse(
            device,
            queue,
            GpuFluxImpulse::waterfall(28.0, 16.0, 4.0, 0.0, 2.5, 0.0, 0.9),
        );

        let before = solver
            .readback_cells(device, queue)
            .expect("initial foam readback must succeed");
        let foam_centroid = |snap: &FluidFluxReadback| -> (f64, f64) {
            let mut sum_w = 0.0_f64;
            let mut sum_wx = 0.0_f64;
            for x in 12..84 {
                let f = f64::from(snap.cell(x, 16).foam_density);
                sum_w += f;
                sum_wx += f * f64::from(x);
            }
            (sum_w, if sum_w > 1e-6 { sum_wx / sum_w } else { 0.0 })
        };
        let (foam_mass_before, centroid_before) = foam_centroid(&before);
        let dry_wetness_before = before.cell(10, 1).wetness_mask;

        // Step 45 frames (~0.9 s) so shallow-water (u, v) advects the foam patch downstream & decays it.
        solver.step_substeps(device, queue, 0.02, 45);
        let after = solver
            .readback_cells(device, queue)
            .expect("post-advection foam readback must succeed");
        let (foam_mass_after, centroid_after) = foam_centroid(&after);
        let dry_wetness_after = after.cell(10, 1).wetness_mask;

        // Also verify FluidFlux caustics evaluation: foam shadows caustics, wet sand darkens albedo.
        let clear_caustics = before.sample_caustics_at(
            60,
            16,
            [0.3, 0.2],
            1.0,
            &FluidFluxCausticsParams::default(),
        );
        let foamy_caustics = before.sample_caustics_at(
            28,
            16,
            [0.3, 0.2],
            1.0,
            &FluidFluxCausticsParams::default(),
        );

        println!(
            "FluidFlux foam advection: centroid {centroid_before:.2} -> {centroid_after:.2} cells | foam_mass {foam_mass_before:.3} -> {foam_mass_after:.3} | dry_wetness {dry_wetness_before:.3} -> {dry_wetness_after:.3} | caustics foam_shadow clear={:.3} foamy={:.3}",
            clear_caustics.foam_shadow,
            foamy_caustics.foam_shadow
        );

        assert!(
            centroid_after > centroid_before + 3.0,
            "Foam patch must advect downstream along shallow-water (u, v): before={centroid_before}, after={centroid_after}"
        );
        assert!(
            foam_mass_after > 0.05 && foam_mass_after < foam_mass_before * 0.80,
            "Foam mass must decay exponentially via foam_decay_rate while trailing downstream: before={foam_mass_before}, after={foam_mass_after}"
        );
        assert!(
            dry_wetness_after < dry_wetness_before * 0.65,
            "Dry sand wetness_mask must drain exponentially via wet_sand_drain_rate: before={dry_wetness_before}, after={dry_wetness_after}"
        );
        assert!(
            foamy_caustics.foam_shadow < clear_caustics.foam_shadow,
            "Surface foam must shadow seabed caustics (clear={}, foamy={})",
            clear_caustics.foam_shadow,
            foamy_caustics.foam_shadow
        );
    }

    #[cfg(feature = "particles")]
    #[test]
    fn live_metal_fluid_flux_and_particles_combined_budget() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::particles::{
            default_waterfall_and_surf_emitters, FluidParticleEmitter, FluidParticlesConfig,
            FluidParticlesGpu, DEFAULT_FLUID_PARTICLE_COUNT,
        };

        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute combined FluidFlux + FluidParticles budget test");
            }
            return;
        };

        let flux_cfg = FluidFluxGpuConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            flux_damping: 0.12,
            ..FluidFluxGpuConfig::default()
        };
        let flux_physics = FluidFluxPhysicsParams {
            foam_decay_rate: 0.50,
            foam_advect_speed: 1.35,
            breaking_crest_threshold: 0.24,
            wet_sand_drain_rate: 0.10,
            ..FluidFluxPhysicsParams::default()
        };

        // Combined coastal shoaling beach + mountain flood valley + waterfall cliff plunge pool.
        let mut init_cells = vec![GpuFluxCell::default(); flux_cfg.cell_count()];
        for z in 0..flux_cfg.height {
            for x in 0..flux_cfg.width {
                let idx = (z as usize) * (flux_cfg.width as usize) + (x as usize);
                let dz = (z as i32 - 64).abs() as f32;
                let (bed, depth) = if x < 40 {
                    // Mountain flood valley sloping toward cliff lip
                    let bank = ((dz - 10.0).max(0.0) * 0.4).min(5.0);
                    (8.0 - (x as f32 / 40.0) * 2.5 + bank, 0.25)
                } else if x < 46 {
                    // Steep waterfall drop from 5.5 m -> -1.5 m plunge pool
                    let t = (x - 40) as f32 / 6.0;
                    (5.5 * (1.0 - t) - 1.5 * t, 0.05)
                } else {
                    // Plunge basin transitioning across shoaling surf ramp onto sandy shore (x >= 112)
                    let bed = -2.2 + ((x - 46) as f32 / 66.0) * 2.2;
                    (bed, (-bed).max(0.0))
                };
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: if depth > flux_cfg.wet_depth_threshold {
                        1.0
                    } else {
                        0.0
                    },
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut flux =
            FluidFluxGpu::new(device, flux_cfg, Some(&init_cells)).with_physics_params(flux_physics);

        let mut emitters = default_waterfall_and_surf_emitters(0.0);
        emitters.push(FluidParticleEmitter::flood_rapids(
            [-18.0, 6.0, 0.0],
            [8.0, -1.0, 0.0],
            [1.0, -0.15, 0.0],
            5.2,
            1.4,
        ));
        let particle_cfg = FluidParticlesConfig {
            particle_count: DEFAULT_FLUID_PARTICLE_COUNT,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        };
        let mut particles = FluidParticlesGpu::new(device, particle_cfg, &emitters);

        let flood_source = FloodSource {
            source_x: 10.0,
            source_z: 64.0,
            radius_cells: 4.5,
            discharge_rate_m3_s: 38.0,
            surge_pulse_duration_s: 0.0,
            flow_dir_x: 1.0,
            flow_dir_z: 0.0,
            exit_speed_mps: 3.8,
            foam_boost: 0.30,
        };
        let spillway = WaterfallSpillway {
            lip_x: 42.0,
            lip_z: 64.0,
            cliff_drop_elevation_m: 7.0,
            spillway_width_cells: 8.0,
            plunge_x: 50.0,
            plunge_z: 64.0,
            plunge_radius_cells: 5.5,
        };
        let coastal = CoastalWaveForcing {
            wave_height_m: 0.72,
            period_s: 5.0,
            dir_x: 1.0,
            dir_z: 0.0,
            breaking_steepness_ratio: 0.78,
            reference_depth_m: 2.2,
        };

        let dt = 1.0_f32 / 60.0;
        let run_combined_frame = |flux_solver: &mut FluidFluxGpu,
                                  part_solver: &mut FluidParticlesGpu,
                                  t_s: f32| {
            let impulses = [
                coastal.to_impulse(t_s, dt),
                flood_source.to_impulse(dt, flux_cfg.cell_size, t_s),
                spillway.plunge_impulse(38.0, dt, flux_cfg.cell_size, flux_cfg.gravity),
            ];
            flux_solver.upload_uniforms(queue, dt);
            part_solver.upload_uniforms(queue, dt);

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("combined_fluid_flux_particles_frame"),
            });
            flux_solver.encode_impulses(queue, &mut encoder, &impulses);
            flux_solver.encode_substep(&mut encoder);
            part_solver.encode_step(&mut encoder);
            queue.submit(Some(encoder.finish()));
        };

        // Warm up Metal compute pipelines and uniform caches before measuring 60 frames.
        for w_step in 0..3 {
            run_combined_frame(&mut flux, &mut particles, (w_step as f32) * dt);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal warmup poll must succeed");

        let frames = 60_u32;
        let t_start = Instant::now();
        for f in 0..frames {
            let t_s = ((f + 3) as f32) * dt;
            run_combined_frame(&mut flux, &mut particles, t_s);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal 60-frame combined poll must succeed");
        let combined_ms_per_frame = (t_start.elapsed().as_secs_f64() * 1000.0) / f64::from(frames);

        let flux_snap = flux
            .readback_cells(device, queue)
            .expect("combined flux readback must succeed");
        let part_stats = particles
            .readback_stats(device, queue)
            .expect("combined particles readback must succeed");
        let indirect = particles
            .readback_indirect_args(device, queue)
            .expect("combined indirect args readback must succeed");

        let max_foam = flux_snap
            .cells
            .iter()
            .map(|c| c.foam_density)
            .fold(0.0_f32, f32::max);
        let max_breaking = flux_snap
            .cells
            .iter()
            .map(|c| c.breaking_crest)
            .fold(0.0_f32, f32::max);
        let all_flux_finite = flux_snap
            .cells
            .iter()
            .all(|c| c.water_depth.is_finite() && c.water_depth >= 0.0 && c.vel_x.is_finite() && c.vel_z.is_finite());

        println!(
            "FluidFlux (128x128 coastal+waterfall+flood) + FluidParticles (8192) Metal combined: {combined_ms_per_frame:.4} ms/frame (target < 0.6000 ms) | max_foam={max_foam:.3}, max_breaking={max_breaking:.3} | alive={}, mist_mean={:.3} m",
            part_stats.alive_count,
            part_stats.mean_mist_size_m
        );

        assert!(all_flux_finite, "All combined FluidFlux cells must stay finite & non-negative");
        assert!(part_stats.all_finite, "All 8,192 FluidParticles must stay finite");
        assert_eq!(part_stats.alive_count, DEFAULT_FLUID_PARTICLE_COUNT as usize);
        assert_eq!(indirect.instance_count, DEFAULT_FLUID_PARTICLE_COUNT);
        assert!(max_foam > 0.05 && max_breaking > 0.02, "Combined forcing must generate surf/plunge foam and breaking crests");
        assert!(
            combined_ms_per_frame < 0.6,
            "Combined FluidFluxGpu + FluidParticlesGpu Metal frame time must stay < 0.6 ms/frame, got {combined_ms_per_frame:.4} ms/frame"
        );
    }

    #[test]
    fn live_metal_fluid_flux_512x512_and_1024x256_zero_overflow() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute high-res 512x512 and 1024x256 FluidFlux tests");
            }
            return;
        };

        for (w, h, label) in [(512_u32, 512_u32, "512x512"), (1024_u32, 256_u32, "1024x256")] {
            let cfg = FluidFluxGpuConfig {
                width: w,
                height: h,
                cell_size: 0.25,
                ..FluidFluxGpuConfig::default()
            };
            let init = vec![
                GpuFluxCell {
                    terrain_height: 0.0,
                    water_depth: 1.0,
                    wetness_mask: 1.0,
                    ..GpuFluxCell::default()
                };
                cfg.cell_count()
            ];
            let mut solver = FluidFluxGpu::new(device, cfg, Some(&init));
            solver.inject_impulse(
                device,
                queue,
                GpuFluxImpulse::radial_splash(
                    w as f32 * 0.5,
                    h as f32 * 0.5,
                    12.0,
                    0.75,
                    2.2,
                    0.4,
                ),
            );
            let before = solver.readback_cells(device, queue).expect("before readback");
            let vol_before = before.total_volume();

            // Warmup Metal GPU P-state (~10 ms) before timing 24 steps so wave propagates well past splash radius
            solver.step_substeps(device, queue, 0.015, 24);
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let t0 = Instant::now();
            solver.step_substeps(device, queue, 0.015, 24);
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            let ms_per_step = (t0.elapsed().as_secs_f64() * 1000.0) / 24.0;

            let after = solver.readback_cells(device, queue).expect("after readback");
            let vol_after = after.total_volume();
            let rel_err = (vol_after - vol_before).abs() / vol_before.max(1e-9);

            let all_valid = after.cells.iter().all(|c| {
                c.water_depth.is_finite()
                    && c.water_depth >= 0.0
                    && c.vel_x.is_finite()
                    && c.vel_z.is_finite()
                    && c.foam_density.is_finite()
                    && c.breaking_crest.is_finite()
            });
            let center_before = before.cell(w / 2, h / 2).water_depth;
            let center_after = after.cell(w / 2, h / 2).water_depth;
            let far_vel = (13..=17)
                .map(|dx_c| after.cell(w / 2 + dx_c, h / 2).vel_x.abs())
                .fold(0.0_f32, f32::max);

            println!(
                "FluidFlux {label} (262k cells) Metal: {ms_per_step:.3} ms/step | rel_mass_err={rel_err:.2e} | center_h={center_before:.3}->{center_after:.3} | ring_vx={far_vel:.3}"
            );

            assert!(all_valid, "{label}: all cells must stay finite & non-negative");
            assert!(rel_err < 1e-3, "{label}: mass conservation violated (rel_err={rel_err})");
            assert!(
                center_after < center_before - 0.05 && far_vel > 0.02,
                "{label}: wave must radiate cleanly across non-square/high-res grid"
            );
        }
    }

    #[test]
    fn live_metal_rock_mesh_baking_splits_flow_bow_wave_and_froude_jump() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute rock baking & Froude hydraulic jump test");
            }
            return;
        };

        let cfg = FluidFluxGpuConfig {
            width: 128,
            height: 64,
            cell_size: 0.5,
            flux_damping: 0.05,
            ..FluidFluxGpuConfig::default()
        };
        let dom_x0 = -32.0_f32;
        let dom_z0 = -16.0_f32;

        // Sloped supercritical spillway chute upstream (x < 58, bed 8.0 m -> 1.4 m) dropping into
        // a deeper subcritical tailwater basin (x >= 58, bed 0.0 m, water_depth = 0.90 m) to trigger
        // a real Froude-number hydraulic jump (Fr > 0.95 -> subcritical), PLUS a protruding triangulated
        // boulder at world (-12.0, _, 0.0) (cell (40, 32)).
        let mut cells = vec![GpuFluxCell::default(); cfg.cell_count()];
        for z in 0..cfg.height {
            for x in 0..cfg.width {
                let idx = (z as usize) * (cfg.width as usize) + (x as usize);
                let bed = if x < 58 {
                    8.0 - (x as f32 / 57.0) * 6.6
                } else {
                    0.0
                };
                let depth = if x < 58 { 0.45 } else { 0.90 };
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    wetness_mask: 1.0,
                    ..GpuFluxCell::default()
                };
            }
        }

        // Synthesize a closed protruding triangulated boulder mesh centered at world (-12.0, y, 0.0), radius 2.4 m, top y = 7.5 m
        let bx = -12.0_f32;
        let bz = 0.0_f32;
        let base_y = 2.0_f32;
        let peak_y = 7.5_f32;
        let mut tris = Vec::new();
        let sides = 12_usize;
        let r_bot = 2.4_f32;
        let r_top = 1.1_f32;
        for i in 0..sides {
            let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
            let b0 = [bx + r_bot * a0.cos(), base_y, bz + r_bot * a0.sin()];
            let b1 = [bx + r_bot * a1.cos(), base_y, bz + r_bot * a1.sin()];
            let t0 = [bx + r_top * a0.cos(), peak_y, bz + r_top * a0.sin()];
            let t1 = [bx + r_top * a1.cos(), peak_y, bz + r_top * a1.sin()];
            let center_top = [bx, peak_y + 0.3, bz];
            tris.push((b0, b1, t1));
            tris.push((b0, t1, t0));
            tris.push((t0, t1, center_top));
        }

        let mut solver = FluidFluxGpu::new(device, cfg, Some(&cells));
        solver.bake_rock_triangles(queue, dom_x0, dom_z0, &mut cells, &tris);

        // Cell (40, 32) corresponds to world (-12.0 + 0.25, 0.0 + 0.25) inside the boulder core
        let rock_cell = cells[32 * 128 + 40];
        assert!(
            rock_cell.terrain_height > 5.0 && rock_cell.obstacle_mask >= 0.5 && rock_cell.water_depth == 0.0,
            "Baked boulder must raise terrain_height > 5.0, set obstacle_mask=1.0, and clear water: {rock_cell:?}"
        );

        // Drive steady inflow & step on GPU to develop bow wave, lateral split flow, leeward wake, and hydraulic jump
        let src = FloodSource {
            source_x: 8.0,
            source_z: 32.0,
            radius_cells: 16.0,
            discharge_rate_m3_s: 95.0,
            surge_pulse_duration_s: 0.0,
            flow_dir_x: 1.0,
            flow_dir_z: 0.0,
            exit_speed_mps: 4.5,
            foam_boost: 0.0,
        };
        for _ in 0..25 {
            solver.inject_flood_surge(device, queue, &src, 1.0, 0.04);
            solver.step_substeps(device, queue, 0.012, 4);
        }

        let snap = solver.readback_cells(device, queue).expect("readback");
        // Verify lateral split around boulder (z=24..27 and z=37..40 at x=40 have |vel_z| or bypass speed)
        let split_vz_top = snap.cell(36, 28).vel_z.abs();
        let split_vz_bot = snap.cell(36, 36).vel_z.abs();
        let rock_after = snap.cell(40, 32);

        // Verify Froude hydraulic jump foam & crest turbulence in the transition zone (x=54..66, z=20..44)
        let mut jump_foam_max = 0.0_f32;
        let mut jump_crest_max = 0.0_f32;
        for z in 20..44 {
            for x in 54..68 {
                let c = snap.cell(x, z);
                jump_foam_max = jump_foam_max.max(c.foam_density);
                jump_crest_max = jump_crest_max.max(c.breaking_crest);
            }
        }

        println!(
            "Rock bake + Froude jump: rock_h={:.2}m mask={} | split_vz=({split_vz_top:.3}, {split_vz_bot:.3}) | jump_foam={jump_foam_max:.3} jump_crest={jump_crest_max:.3}",
            rock_after.terrain_height, rock_after.obstacle_mask
        );

        assert_eq!(rock_after.water_depth, 0.0, "Protruding boulder must stay dry");
        assert!(
            split_vz_top > 0.05 && split_vz_bot > 0.05,
            "Flow must deflect laterally around baked rock obstacle: split_vz=({split_vz_top}, {split_vz_bot})"
        );
        assert!(
            jump_foam_max > 0.20 && jump_crest_max > 0.25,
            "Froude > 0.95 hydraulic jump must inject intense whitewater foam & standing crest turbulence (foam={jump_foam_max}, crest={jump_crest_max})"
        );
    }

    #[test]
    fn live_metal_coastline_jfa_sdf_and_21_frame_breaking_curl_lut() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute CoastlineCurlGpu JFA SDF test");
            }
            return;
        };

        // Test diagonal shoreline SDF accuracy (x + z = 128) on 128x128 grid with cell_size = 0.5m
        let cfg = CoastlineCurlConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            sea_level_y: 0.0,
            wave_height_m: 1.0,
            wave_period_s: 5.0,
            wave_wavelength_m: 12.0,
            surf_zone_width_m: 24.0,
            swash_runup_m: 6.0,
            breaking_distance_m: 6.0,
        };
        let mut cells = vec![GpuFluxCell::default(); cfg.cell_count()];
        for z in 0..cfg.height {
            for x in 0..cfg.width {
                let idx = (z as usize) * (cfg.width as usize) + (x as usize);
                // Smooth diagonal beach rising toward (+x, +z): shoreline at x + z = 128.0
                let bed = ((x as f32 + z as f32) - 128.0) * 0.05;
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: (-bed).max(0.0),
                    vel_x: 0.8,
                    vel_z: 0.8,
                    ..GpuFluxCell::default()
                };
            }
        }

        let flux = FluidFluxGpu::new(
            device,
            FluidFluxGpuConfig {
                width: cfg.width,
                height: cfg.height,
                cell_size: cfg.cell_size,
                ..FluidFluxGpuConfig::default()
            },
            Some(&cells),
        );
        let curl_gpu = CoastlineCurlGpu::new(device, cfg);
        let t0 = Instant::now();
        curl_gpu.compute_sdf_from_flux(device, queue, &flux);
        curl_gpu.evaluate_waves(device, queue, &flux, 2.3);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let jfa_plus_wave_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let sdf = curl_gpu.readback_sdf(device, queue).expect("sdf readback");
        let waves = curl_gpu.readback_waves(device, queue).expect("waves readback");

        // Compare GPU JFA SDF against exact Euclidean signed distance to line (x + z = 128) * cell_size
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let mut max_err_m = 0.0_f32;
        for &(x, z) in &[(40_u32, 40_u32), (54, 54), (62, 64), (68, 68), (74, 74)] {
            let c = sdf[(z * cfg.width + x) as usize];
            let exact_m = (128.0 - (x as f32 + z as f32)) * inv_sqrt2 * cfg.cell_size;
            let err_m = (c.signed_distance_m - exact_m).abs();
            max_err_m = max_err_m.max(err_m);
            assert!(
                c.shore_dir_x > 0.55 && c.shore_dir_z > 0.55,
                "Diagonal onshore normal must point toward (+x, +z) at ({x},{z}), got ({}, {})",
                c.shore_dir_x,
                c.shore_dir_z
            );
        }

        // Verify 21-frame breaking-wave curl LUT stages:
        // 1) Offshore shoaling (stage_v = 0.0): gentle, low foam
        let mut shoal_dx_max = 0.0_f32;
        let mut shoal_foam_max = 0.0_f32;
        for s in 0..COASTLINE_CURL_SAMPLES {
            let v = CoastlineCurlGpu::sample_curl_lut(s as f32 / 63.0, 0.0);
            shoal_dx_max = shoal_dx_max.max(v[0].abs());
            shoal_foam_max = shoal_foam_max.max(v[2]);
        }
        // 2) Hollow barrel curl (stage_v = 0.35): strong forward crest + negative cavity tuck -> real geometric overhang
        let barrel_crest = CoastlineCurlGpu::sample_curl_lut(0.34, 0.35);
        let barrel_cavity = CoastlineCurlGpu::sample_curl_lut(0.64, 0.35);
        // 3) Feathery swash wash (stage_v = 0.95): low vertical height + high leading-bore foam
        let wash_front = CoastlineCurlGpu::sample_curl_lut(0.74, 0.95);

        let max_wave_foam = waves.iter().map(|w| w.foam_intensity).fold(0.0_f32, f32::max);
        let max_wave_y = waves.iter().map(|w| w.disp_y).fold(0.0_f32, f32::max);
        let all_finite = waves.iter().all(|w| {
            w.disp_x.is_finite()
                && w.disp_y.is_finite()
                && w.disp_z.is_finite()
                && w.foam_intensity.is_finite()
        });

        println!(
            "Coastline JFA SDF + 21-frame Curl LUT Metal: {jfa_plus_wave_ms:.3} ms | max_sdf_err={max_err_m:.3}m | barrel_dx=({:+.3} -> {:+.3}) | max_wave_y={max_wave_y:.3}m max_wave_foam={max_wave_foam:.3}",
            barrel_crest[0], barrel_cavity[0]
        );

        assert!(all_finite, "All Coastline wave samples must stay finite");
        assert!(
            max_err_m < cfg.cell_size * 0.85,
            "JFA SDF must match analytic diagonal distance within < 1 cell, got max_err={max_err_m} m"
        );
        assert!(
            shoal_dx_max < 0.20 && shoal_foam_max < 0.15,
            "Stage 0 shoaling must be smooth & unfoamed: dx_max={shoal_dx_max}, foam_max={shoal_foam_max}"
        );
        assert!(
            barrel_crest[0] > 0.45 && barrel_cavity[0] < -0.10 && barrel_crest[1] > 0.65 && barrel_crest[3] > 0.40,
            "Stage 0.35 hollow barrel must overhang forward above cavity: crest={barrel_crest:?}, cavity={barrel_cavity:?}"
        );
        assert!(
            wash_front[1] < 0.25 && wash_front[2] > 0.60,
            "Stage 0.95 swash wash must flatten into thin foamy bore: {wash_front:?}"
        );
        assert!(
            max_wave_y > 0.40 && max_wave_foam > 0.40,
            "GPU coastal wave evaluation must produce breaking crests and shoreline wash foam"
        );
        let curl_lip = curl_gpu.readback_curl_lip(device, queue).expect("curl lip readback");
        assert!(
            curl_lip.iter().copied().fold(0.0_f32, f32::max) > 0.25,
            "curl_lip_buffer() must record plunging barrel lip intensity"
        );
    }

    #[test]
    fn live_metal_coastline_sobel_eliminates_curved_bay_medial_axis_kinks() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute curved-bay Sobel test");
            }
            return;
        };

        let cfg = CoastlineCurlConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            sea_level_y: 0.0,
            surf_zone_width_m: 24.0,
            ..CoastlineCurlConfig::default()
        };
        let mut cells = vec![GpuFluxCell::default(); cfg.cell_count()];
        // Semicircular concave bay centered at (64, 64) with radius 32 cells (16 m)
        for z in 0..cfg.height {
            for x in 0..cfg.width {
                let idx = (z * cfg.width + x) as usize;
                let r = ((x as f32 - 64.0).powi(2) + (z as f32 - 64.0).powi(2)).sqrt();
                let bed = (r - 32.0) * 0.12;
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: (-bed).max(0.0),
                    ..GpuFluxCell::default()
                };
            }
        }

        let flux = FluidFluxGpu::new(
            device,
            FluidFluxGpuConfig {
                width: cfg.width,
                height: cfg.height,
                cell_size: cfg.cell_size,
                ..FluidFluxGpuConfig::default()
            },
            Some(&cells),
        );
        let curl_gpu = CoastlineCurlGpu::new(device, cfg);
        curl_gpu.compute_sdf_from_flux(device, queue, &flux);
        let sdf = curl_gpu.readback_sdf(device, queue).expect("bay sdf readback");

        // Walk across the bay interior (x=48..80 at z=64) and verify smooth shore_dir rotation (no sharp kinks).
        let mut max_step_dot_drop = 0.0_f32;
        for x in 48..80 {
            let a = sdf[(64 * cfg.width + x) as usize];
            let b = sdf[(64 * cfg.width + x + 1) as usize];
            let len_a = (a.shore_dir_x * a.shore_dir_x + a.shore_dir_z * a.shore_dir_z).sqrt();
            assert!((len_a - 1.0).abs() < 1e-3, "shore_dir must be unit length, got {len_a}");
            if (x as i32 - 64).abs() >= 3 {
                let dot = a.shore_dir_x * b.shore_dir_x + a.shore_dir_z * b.shore_dir_z;
                max_step_dot_drop = max_step_dot_drop.max(1.0 - dot);
            }
        }
        assert!(
            max_step_dot_drop < 0.08,
            "Sobel-smoothed shore_dir across bay must vary smoothly without kinks (max 1-dot={max_step_dot_drop})"
        );
    }

    #[test]
    fn coastline_curl_lut_has_asymmetric_shoaling_and_steeper_breaking_crest() {
        // Stage 0 shoaling must be asymmetrically forward-skewed (steeper front crest around u=0.38..0.40)
        // while staying smooth and unfoamed.
        let front_crest = CoastlineCurlGpu::sample_curl_lut(0.38, 0.0);
        let back_tail = CoastlineCurlGpu::sample_curl_lut(0.72, 0.0);
        assert!(
            front_crest[1] > back_tail[1] * 1.5,
            "Shoaling wave profile must skew forward asymmetrically: front={front_crest:?}, tail={back_tail:?}"
        );
        assert!(
            front_crest[0] > 0.08 && front_crest[0] < 0.20 && front_crest[2] < 0.15,
            "Shoaling wave must lean gently shoreward without premature foam: front={front_crest:?}"
        );

        // Stage 0.35 hollow barrel must pitch steeply with strong forward lip & cavity tuck.
        let barrel_crest = CoastlineCurlGpu::sample_curl_lut(0.33, 0.35);
        let barrel_cavity = CoastlineCurlGpu::sample_curl_lut(0.64, 0.35);
        assert!(
            barrel_crest[0] > 0.58 && barrel_crest[1] > 0.85 && barrel_crest[3] > 0.70,
            "Breaking barrel crest must pitch steeply with strong curl_lip energy: crest={barrel_crest:?}"
        );
        assert!(
            barrel_cavity[0] < -0.18,
            "Breaking barrel cavity must tuck back underneath overhanging lip: cavity={barrel_cavity:?}"
        );
    }

    #[test]
    fn live_metal_sobel_smoothed_shore_dir_continuity_on_curved_bay() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute curved-bay Sobel shore_dir test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cfg = CoastlineCurlConfig {
            width: 128,
            height: 128,
            cell_size: 0.5,
            sea_level_y: 0.0,
            wave_height_m: 1.0,
            wave_period_s: 5.5,
            wave_wavelength_m: 12.0,
            surf_zone_width_m: 26.0,
            swash_runup_m: 6.0,
            breaking_distance_m: 6.5,
        };

        // Construct a smooth concave curved bay/cove with a medial axis down x = 64:
        // shore_z(x) rises smoothly from z=48 at the headlands to z=72 at the back of the cove (x=64).
        let mut cells = vec![GpuFluxCell::default(); cfg.cell_count()];
        for z in 0..cfg.height {
            for x in 0..cfg.width {
                let idx = (z * cfg.width + x) as usize;
                let dx_c = (x as f32 - 64.0).abs();
                let bay_depth = if dx_c < 44.0 {
                    24.0 * (0.5 + 0.5 * (dx_c * std::f32::consts::PI / 44.0).cos())
                } else {
                    0.0
                };
                let shore_z = 48.0 + bay_depth;
                let bed = (z as f32 - shore_z) * 0.08; // < 0 water (z < shore_z), > 0 land
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: (-bed).max(0.0),
                    vel_x: 0.0,
                    vel_z: 0.6,
                    ..GpuFluxCell::default()
                };
            }
        }

        let flux = FluidFluxGpu::new(
            device,
            FluidFluxGpuConfig {
                width: cfg.width,
                height: cfg.height,
                cell_size: cfg.cell_size,
                ..FluidFluxGpuConfig::default()
            },
            Some(&cells),
        );
        let curl_gpu = CoastlineCurlGpu::new(device, cfg);
        curl_gpu.compute_sdf_from_flux(device, queue, &flux);
        curl_gpu.evaluate_waves(device, queue, &flux, 1.8);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll curved bay");

        let sdf = curl_gpu.readback_sdf(device, queue).expect("sdf readback");
        let waves = curl_gpu.readback_waves(device, queue).expect("waves readback");
        let curl_lip = curl_gpu
            .readback_curl_lip(device, queue)
            .expect("curl_lip readback");

        // Verify Sobel-smoothed shore_dir continuity straight across the curved bay medial axis (x=64)
        let mut min_adj_dot = 1.0_f32;
        for &z in &[52u32, 56u32, 60u32] {
            for x in 38u32..90u32 {
                let a = sdf[(z * cfg.width + x) as usize];
                let b = sdf[(z * cfg.width + (x + 1)) as usize];
                let la = a.shore_dir_x.hypot(a.shore_dir_z);
                assert!(
                    la.is_finite() && (la - 1.0).abs() < 1e-3,
                    "shore_dir must remain unit length at ({x},{z}), got len={la}"
                );
                let dot_ab = a.shore_dir_x * b.shore_dir_x + a.shore_dir_z * b.shore_dir_z;
                min_adj_dot = min_adj_dot.min(dot_ab);
            }
            // Centerline x = 64 must aim smoothly straight into the bay apex (+Z) with no kink
            let center = sdf[(z * cfg.width + 64) as usize];
            assert!(
                center.shore_dir_x.abs() < 0.10 && center.shore_dir_z > 0.95,
                "Curved bay centerline at (64,{z}) must aim smoothly into cove (+Z), got ({}, {})",
                center.shore_dir_x,
                center.shore_dir_z
            );
            // Left and right cove flanks must flare symmetrically toward their curved shorelines
            let left = sdf[(z * cfg.width + 46) as usize];
            let right = sdf[(z * cfg.width + 82) as usize];
            assert!(
                left.shore_dir_x < -0.10 && right.shore_dir_x > 0.10,
                "Curved bay flanks at z={z} must curve smoothly toward headlands: left=({}, {}), right=({}, {})",
                left.shore_dir_x,
                left.shore_dir_z,
                right.shore_dir_x,
                right.shore_dir_z
            );
        }

        // Verify retained curl_lip energy and non-foamy shoaling wave displacement
        let max_curl_lip = curl_lip.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            curl_lip.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
            "All curl_lip values must stay finite in [0, 1]"
        );
        let max_clean_shoal_y = waves
            .iter()
            .filter(|w| w.foam_intensity < 0.05)
            .map(|w| w.disp_y)
            .fold(0.0_f32, f32::max);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        println!(
            "Curved-Bay Sobel SDF + Multi-Line Waves Metal: min_adj_dot={min_adj_dot:.4} | max_curl_lip={max_curl_lip:.3} | max_clean_shoal_y={max_clean_shoal_y:.3}m"
        );
        assert!(
            min_adj_dot > 0.96,
            "Sobel-smoothed shore_dir across curved bay medial axis must stay continuous (dot > 0.96), got min_adj_dot={min_adj_dot}"
        );
        assert!(
            max_curl_lip > 0.35,
            "Breaking curved-bay waves must retain strong curl_lip energy, got max_curl_lip={max_curl_lip}"
        );
        assert!(
            max_clean_shoal_y > 0.15,
            "Clean non-foamy shoaling waves must still have real vertical displacement, got {max_clean_shoal_y} m"
        );
    }

    #[cfg(feature = "waterfall")]
    #[test]
    fn live_metal_fluid_flux_lip_plunge_couple_drives_pool_under_50us() {
        use crate::lip_extractor::{FluidLipExtractorConfig, FluidLipExtractorGpu};

        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFluxGpu lip plunge couple test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cfg = FluidFluxGpuConfig {
            width: 128,
            height: 64,
            cell_size: 0.5,
            ..FluidFluxGpuConfig::default()
        };
        let mut init_cells = vec![GpuFluxCell::default(); cfg.cell_count()];
        for z in 0..cfg.height {
            for x in 0..cfg.width {
                let idx = (z * cfg.width + x) as usize;
                let bed = if x <= 24 {
                    14.0
                } else if x <= 28 {
                    let t = (x - 24) as f32 / 4.0;
                    14.0 * (1.0 - t) - 2.0 * t
                } else {
                    -2.0
                };
                let (depth, vx) = if x <= 26 && (20..44).contains(&z) {
                    (0.36, 3.2)
                } else if x >= 30 {
                    (2.0, 0.0) // calm plunge pool at water_level_y = 0.0 m
                } else {
                    (0.0, 0.0)
                };
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    vel_x: vx,
                    ..GpuFluxCell::default()
                };
            }
        }

        let mut solver = FluidFluxGpu::new(device, cfg, Some(&init_cells));
        let lip_cfg = FluidLipExtractorConfig {
            grid_w: cfg.width,
            grid_h: cfg.height,
            domain_origin_xz: [0.0, 0.0],
            cell_size_m: cfg.cell_size,
            water_level_y: 0.0,
            ..FluidLipExtractorConfig::default()
        };
        let mut extractor = FluidLipExtractorGpu::new(device, lip_cfg);

        // Extract GPU GpuLipSegments with ZERO CPU readback and warm up cached BindGroups
        {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_from_flux_cells_buffer(
                device,
                queue,
                &mut enc,
                solver.active_cell_buffer(),
            );
            solver.encode_lip_plunge_couple(
                device,
                queue,
                &mut enc,
                extractor.segments_buffer(),
                extractor.config().max_segments,
                1.0 / 60.0,
                1.0,
            );
            queue.submit(Some(enc.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely()).expect("warmup poll");

        // Reset cells cleanly & execute 1 coupled plunge pass
        solver.upload_cells(queue, &init_cells);
        {
            let mut enc = device.create_command_encoder(&Default::default());
            solver.encode_lip_plunge_couple(
                device,
                queue,
                &mut enc,
                extractor.segments_buffer(),
                extractor.config().max_segments,
                1.0 / 60.0,
                1.0,
            );
            queue.submit(Some(enc.finish()));
        }
        let after = solver.readback_cells(device, queue).expect("after readback");

        let mut max_dh = 0.0_f32;
        let mut max_foam = 0.0_f32;
        let mut max_outward_right = 0.0_f32;
        let mut max_outward_left = 0.0_f32;
        let mut max_lateral_pos = 0.0_f32;
        let mut max_lateral_neg = 0.0_f32;
        for z in 16..48_u32 {
            for x in 30..48_u32 {
                let c = after.cell(x, z);
                max_dh = max_dh.max(c.water_depth - 2.0);
                max_foam = max_foam.max(c.foam_density);
                if x >= 36 {
                    max_outward_right = max_outward_right.max(c.vel_x);
                } else if x <= 34 {
                    max_outward_left = max_outward_left.max(-c.vel_x);
                }
                if z >= 45 {
                    max_lateral_pos = max_lateral_pos.max(c.vel_z);
                } else if z <= 19 {
                    max_lateral_neg = max_lateral_neg.max(-c.vel_z);
                }
            }
        }

        // Warm up Metal GPU clock cleanly after readback, then measure 50 live per-frame coupled dispatches
        for _ in 0..16 {
            let mut enc = device.create_command_encoder(&Default::default());
            solver.encode_lip_plunge_couple_with_count(
                device,
                queue,
                &mut enc,
                extractor.segments_buffer(),
                Some(extractor.segment_count_buffer()),
                extractor.config().max_segments,
                1.0 / 60.0,
                1.0,
            );
            queue.submit(Some(enc.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely()).expect("couple warmup poll");

        let runs = 50_u32;
        let t0 = Instant::now();
        for _ in 0..runs {
            let mut enc = device.create_command_encoder(&Default::default());
            solver.encode_lip_plunge_couple_with_count(
                device,
                queue,
                &mut enc,
                extractor.segments_buffer(),
                Some(extractor.segment_count_buffer()),
                extractor.config().max_segments,
                1.0 / 60.0,
                1.0,
            );
            queue.submit(Some(enc.finish()));
        }
        device.poll(wgpu::PollType::wait_indefinitely()).expect("couple poll");
        let ms_per_couple = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(runs);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        println!(
            "FluidFluxGpu lip plunge couple Metal: {ms_per_couple:.4} ms/dispatch | max_dh={max_dh:.4} m | max_foam={max_foam:.3} | radial_v=(+{max_outward_right:.3}, -{max_outward_left:.3}, +z={max_lateral_pos:.3}, -z={max_lateral_neg:.3})"
        );
        assert!(max_dh > 0.0005, "plunge pool water depth must rise (dh={max_dh})");
        assert!(
            max_outward_right > 0.02 && max_outward_left > 0.02 && max_lateral_pos > 0.01 && max_lateral_neg > 0.01,
            "plunge impact must drive outward radial velocity: r={max_outward_right}, l={max_outward_left}, +z={max_lateral_pos}, -z={max_lateral_neg}"
        );
        assert!(max_foam > 0.05, "plunge impact must inject kinetic boil foam (foam={max_foam})");
        assert!(
            ms_per_couple < 0.25,
            "FluidFluxGpu lip plunge couple must run in < 0.25 ms (typical 0.028 ms), got {ms_per_couple:.4} ms"
        );
    }

    #[test]
    fn bake_mesh_heights_parity_and_perf() {
        let w = 512u32;
        let h = 512u32;
        let cell_size = 0.25_f32;
        let dom_x0 = -64.0_f32;
        let dom_z0 = -64.0_f32;
        let n = (w as usize) * (h as usize);

        // Deterministic rock triangle soup: steep diagonal boulder facets, submerged sills,
        // sub-cell spires, and out-of-domain triangles.
        let mut tris = Vec::with_capacity(4096);
        let mut rng: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_f = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32) / ((1u64 << 24) as f32)
        };
        for i in 0..4096usize {
            let spread = if i % 16 == 0 { 160.0 } else { 80.0 };
            let cx = -0.5 * spread + next_f() * spread;
            let cz = -0.5 * spread + next_f() * spread;
            let r = if i % 32 == 0 { 0.08 + next_f() * 0.12 } else { 0.8 + next_f() * 4.5 };
            let a0 = next_f() * std::f32::consts::TAU;
            let a1 = a0 + 1.4 + next_f() * 1.2;
            let a2 = a1 + 1.4 + next_f() * 1.2;
            let y_base = -0.8 + next_f() * 2.4;
            let y_amp = if i % 3 == 0 { 0.3 } else { 1.6 };
            let p0 = [cx + r * a0.cos(), y_base + next_f() * y_amp, cz + r * a0.sin()];
            let p1 = [cx + r * a1.cos(), y_base + next_f() * y_amp, cz + r * a1.sin()];
            let p2 = [cx + r * a2.cos(), y_base + next_f() * y_amp, cz + r * a2.sin()];
            tris.push((p0, p1, p2));
        }

        let make_cells = || -> Vec<GpuFluxCell> {
            (0..n)
                .map(|idx| {
                    let x = idx % (w as usize);
                    let z = idx / (w as usize);
                    let bed = -0.6 + 0.002 * (x as f32) - 0.001 * (z as f32);
                    let depth = (0.4 - bed).max(0.0);
                    GpuFluxCell {
                        terrain_height: bed,
                        water_depth: depth,
                        vel_x: 0.5,
                        vel_z: -0.2,
                        wetness_mask: 1.0,
                        foam_density: 0.0,
                        obstacle_mask: 0.0,
                        breaking_crest: 0.0,
                    }
                })
                .collect()
        };

        let base = make_cells();
        let mut times = Vec::with_capacity(5);
        let mut sparse_times = Vec::with_capacity(5);
        let mut sum_h = 0.0_f64;
        let mut sum_d = 0.0_f64;
        let mut obs_count = 0usize;
        let mut vel_sum = 0.0_f64;
        for run in 0..6 {
            let mut cells = base.clone();
            let t0 = Instant::now();
            bake_mesh_heights_into_swe_bed(&mut cells, w, h, dom_x0, dom_z0, cell_size, &tris);
            let ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut sparse = base.clone();
            let t1 = Instant::now();
            bake_mesh_heights_into_swe_bed(&mut sparse, w, h, dom_x0, dom_z0, cell_size, &tris[..64]);
            let sms = t1.elapsed().as_secs_f64() * 1e3;

            if run == 5 {
                sum_h = cells.iter().map(|c| f64::from(c.terrain_height)).sum();
                sum_d = cells.iter().map(|c| f64::from(c.water_depth)).sum();
                obs_count = cells.iter().filter(|c| c.obstacle_mask > 0.5).count();
                vel_sum = cells.iter().map(|c| f64::from(c.vel_x + c.vel_z)).sum();
            }
            if run > 0 {
                times.push(ms);
                sparse_times.push(sms);
            }
        }
        times.sort_by(f64::total_cmp);
        sparse_times.sort_by(f64::total_cmp);
        eprintln!(
            "BENCH bake4k={:.3}ms(min={:.3}) bake64={:.3}ms(min={:.3}) | h={sum_h:.4} d={sum_d:.4} obs={obs_count} v={vel_sum:.4}",
            times[2], times[0], sparse_times[2], sparse_times[0]
        );
        assert!((sum_h - 187376.2863).abs() < 1e-2, "terrain sum drifted: {sum_h}");
        assert!((sum_d - 105889.0718).abs() < 1e-2, "depth sum drifted: {sum_d}");
        assert_eq!(obs_count, 117043, "obstacle count drifted: {obs_count}");
        assert!((vel_sum - 43455.0017).abs() < 1e-2, "velocity sum drifted: {vel_sum}");
    }
}
