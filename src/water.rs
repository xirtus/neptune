//! Clean-room Universal Water Toolkit for Foreplay (`MPL-2.0`).
//!
//! Synthesizes:
//! - **Multi-cascade JONSWAP/Gerstner ocean waves** ([`WaterCascadeConfig`], [`OceanWaveField`])
//!   with 1:1 CPU/WGSL analytical displacement, normal, Jacobian, and orbital velocity evaluation.
//! - **6-slot ring-buffered impact field** ([`WaterImpactField`], [`WaterImpact`]) for wakes,
//!   splashes, and barrel impulses shared directly between CPU physics and GPU WGSL uniforms.
//! - **FluidFlux-inspired shallow-water solver** ([`ShallowWaterGrid`]) with staggered face fluxes,
//!   terrain bed height, CFL-clamped sub-stepping, shoreline foam accumulation, dynamic/static
//!   obstacle deflection ([`FluxObstacleMask`]), continuous volume/spline emitters
//!   ([`FluxSourceEmitter`], [`RiverSplineEmitter`]), coarse-to-fine nested domain borders
//!   ([`MultiDomainFluxBorder`]), and exact mass conservation.
//! - **Jerlov 1C/3C/Coastal water optics** ([`JerlovWaterOptics`]) with RGB Beer-Lambert
//!   extinction, Petzold / Henyey-Greenstein (`g = 0.924`) phase function, and Schlick Fresnel.
//! - **Underwater waterline meniscus & chromatic caustics** ([`UnderwaterMeniscusAndCaustics`])
//!   with 1:1 CPU/WGSL evaluation for half-submerged camera waterline refraction/aberration and
//!   refracted RGB seabed caustics.
//! - **Multi-probe buoyancy solver** ([`BuoyancySolver`]) for rigid bodies, surfboards, and boats.
//! - **Unified WGSL compute + render shader** ([`UNIVERSAL_WATER_WGSL`]).
//! - **Live `FeelSpecKnob` export** ([`WaterFeelSpec`]).

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use crate::error::FeelSpecKnob;
use serde::{Deserialize, Serialize};

/// Number of directional wave cascades in [`OceanWaveField`].
pub const NUM_WATER_CASCADES: usize = 3;

/// Number of ring-buffered wake/splash/barrel impulse slots in [`WaterImpactField`].
pub const MAX_WATER_IMPACTS: usize = 6;

/// Default Petzold ocean-water scattering asymmetry parameter (`g = 0.924`).
pub const PETZOLD_ASYMMETRY_G: f32 = 0.924;

/// Standard seawater index of refraction (`n ≈ 1.333`).
pub const WATER_IOR: f32 = 1.333;

/// Schlick Fresnel reflectance at normal incidence for air-to-water (`((n-1)/(n+1))^2`).
pub const WATER_F0: f32 = 0.020_373_188;

/// Maximum per-cascade horizontal steepness product `k * h_amp` so 3 cascades never fold (`3 * 0.30 < 1.0`).
const MAX_CASCADE_KH: f32 = 0.30;

// ============================================================================
// 1. Multi-Cascade JONSWAP / Gerstner Ocean Waves
// ============================================================================

/// Configuration for a single directional JONSWAP/Gerstner ocean wave cascade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterCascadeConfig {
    /// Horizontal propagation direction on the XZ plane (normalized internally).
    pub direction: Vec2,
    /// Wavelength in meters (`> 0.01`).
    pub wavelength: f32,
    /// Wave crest amplitude in meters (`>= 0.0`).
    pub amplitude: f32,
    /// Gerstner steepness / choppiness in `[0.0, 1.0]`.
    pub steepness: f32,
    /// Initial phase offset in radians.
    pub phase_offset: f32,
    /// JONSWAP peak-enhancement factor `gamma` (typically `1.0..7.0`, standard `3.3`).
    pub jonswap_gamma: f32,
}

impl WaterCascadeConfig {
    /// Returns the unit propagation direction on the XZ plane.
    #[must_use]
    pub fn normalized_direction(&self) -> Vec2 {
        let len_sq = self.direction.length_squared();
        if len_sq > 1e-8 {
            self.direction / len_sq.sqrt()
        } else {
            Vec2::X
        }
    }

    /// Spatial wave number `k = 2π / λ` (rad/m).
    #[must_use]
    pub fn wave_number(&self) -> f32 {
        TAU / self.wavelength.max(0.01)
    }

    /// Deep-water dispersion angular frequency `ω = sqrt(g * k)` (rad/s).
    #[must_use]
    pub fn angular_frequency(&self, gravity: f32) -> f32 {
        (gravity.max(0.01) * self.wave_number()).sqrt()
    }

    /// Deep-water phase speed `c = ω / k = sqrt(g / k)` (m/s).
    #[must_use]
    pub fn phase_speed(&self, gravity: f32) -> f32 {
        self.angular_frequency(gravity) / self.wave_number()
    }

    /// JONSWAP peak-enhancement amplitude scale factor (1.0 at `gamma = 3.3`).
    #[must_use]
    pub fn jonswap_energy_scale(&self) -> f32 {
        (self.jonswap_gamma.clamp(1.0, 7.0) / 3.3).sqrt()
    }
}

/// Evaluated ocean surface sample at a world `(x, z)` coordinate and `time`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSample {
    /// Total 3D Gerstner + impact displacement `[dx, dy, dz]` in meters.
    pub displacement: Vec3,
    /// Final world-space surface elevation `base_level + displacement.y` in meters.
    pub height: f32,
    /// Unit surface normal pointing upward (`+Y` on flat water).
    pub normal: Vec3,
    /// Analytical partial derivative `∂P / ∂x`.
    pub tangent: Vec3,
    /// Analytical partial derivative `∂P / ∂z`.
    pub bitangent: Vec3,
    /// Horizontal Jacobian determinant (`< 1.0` at compressed wave crests).
    pub jacobian: f32,
    /// Crest + impact whitecap foam intensity in `[0.0, 1.0]`.
    pub foam: f32,
    /// Surface orbital particle velocity `∂P / ∂t` in m/s.
    pub orbital_velocity: Vec3,
}

/// GPU-ready uniform representation of one wave cascade (`32` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuWaterCascade {
    /// `[dir_x, dir_z, wave_number, angular_frequency]`
    pub dir_k_omega: [f32; 4],
    /// `[effective_amplitude, horizontal_amp, phase_offset, _pad]`
    pub amp_hamp_phase: [f32; 4],
}

/// GPU-ready uniform block for [`OceanWaveField`] (`112` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuOceanUniforms {
    /// `[time, base_level, foam_threshold, gravity]`
    pub params: [f32; 4],
    /// Three packed directional cascades.
    pub cascades: [GpuWaterCascade; NUM_WATER_CASCADES],
}

/// 3-cascade directional JONSWAP/Gerstner ocean wave field.
///
/// The CPU [`OceanWaveField::sample_surface`] math matches `eval_ocean_surface` in
/// [`UNIVERSAL_WATER_WGSL`] 1:1 so buoyancy physics and GPU vertex shading stay locked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanWaveField {
    /// Primary swell, secondary cross-swell, and high-frequency wind chop cascades.
    pub cascades: [WaterCascadeConfig; NUM_WATER_CASCADES],
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
    /// Surface wind speed in m/s (default `12.0`).
    pub wind_speed: f32,
    /// Global swell amplitude multiplier (default `1.0`).
    pub swell_scale: f32,
    /// Global Gerstner choppiness multiplier (default `1.0`).
    pub choppiness: f32,
    /// Mean sea level Y elevation in meters (default `0.0`).
    pub base_level: f32,
    /// Jacobian crest threshold below which whitecap foam forms (default `0.78`).
    pub foam_threshold: f32,
}

impl Default for OceanWaveField {
    fn default() -> Self {
        Self {
            cascades: [
                // Primary groundswell
                WaterCascadeConfig {
                    direction: Vec2::new(0.86, 0.51),
                    wavelength: 48.0,
                    amplitude: 0.85,
                    steepness: 0.52,
                    phase_offset: 0.0,
                    jonswap_gamma: 3.3,
                },
                // Secondary cross-swell
                WaterCascadeConfig {
                    direction: Vec2::new(0.32, -0.95),
                    wavelength: 21.0,
                    amplitude: 0.34,
                    steepness: 0.45,
                    phase_offset: 1.37,
                    jonswap_gamma: 2.8,
                },
                // Wind chop
                WaterCascadeConfig {
                    direction: Vec2::new(-0.74, 0.67),
                    wavelength: 7.5,
                    amplitude: 0.11,
                    steepness: 0.38,
                    phase_offset: 2.91,
                    jonswap_gamma: 2.2,
                },
            ],
            gravity: 9.81,
            wind_speed: 12.0,
            swell_scale: 1.0,
            choppiness: 1.0,
            base_level: 0.0,
            foam_threshold: 0.78,
        }
    }
}

impl OceanWaveField {
    /// Calm coastal lagoon preset with gentle ripples.
    #[must_use]
    pub fn calm_lagoon() -> Self {
        Self {
            cascades: [
                WaterCascadeConfig {
                    direction: Vec2::new(1.0, 0.2),
                    wavelength: 26.0,
                    amplitude: 0.14,
                    steepness: 0.22,
                    phase_offset: 0.0,
                    jonswap_gamma: 2.0,
                },
                WaterCascadeConfig {
                    direction: Vec2::new(0.4, -0.9),
                    wavelength: 11.0,
                    amplitude: 0.06,
                    steepness: 0.18,
                    phase_offset: 0.8,
                    jonswap_gamma: 1.8,
                },
                WaterCascadeConfig {
                    direction: Vec2::new(-0.6, 0.8),
                    wavelength: 4.5,
                    amplitude: 0.025,
                    steepness: 0.15,
                    phase_offset: 2.1,
                    jonswap_gamma: 1.5,
                },
            ],
            wind_speed: 4.0,
            swell_scale: 1.0,
            choppiness: 0.7,
            foam_threshold: 0.82,
            ..Self::default()
        }
    }

    /// High-energy surf-barrel swell preset inspired by `suprasurfer`'s `PerfectWave`.
    #[must_use]
    pub fn surf_barrel() -> Self {
        Self {
            cascades: [
                WaterCascadeConfig {
                    direction: Vec2::new(1.0, 0.0),
                    wavelength: 62.0,
                    amplitude: 1.65,
                    steepness: 0.82,
                    phase_offset: 0.0,
                    jonswap_gamma: 4.5,
                },
                WaterCascadeConfig {
                    direction: Vec2::new(0.92, 0.39),
                    wavelength: 24.0,
                    amplitude: 0.42,
                    steepness: 0.58,
                    phase_offset: 1.15,
                    jonswap_gamma: 3.3,
                },
                WaterCascadeConfig {
                    direction: Vec2::new(0.65, -0.76),
                    wavelength: 8.0,
                    amplitude: 0.14,
                    steepness: 0.42,
                    phase_offset: 2.45,
                    jonswap_gamma: 2.4,
                },
            ],
            wind_speed: 18.0,
            swell_scale: 1.0,
            choppiness: 1.15,
            foam_threshold: 0.85,
            ..Self::default()
        }
    }

    /// Flat still-water preset (zero wave amplitude), useful for deterministic baseline tests.
    #[must_use]
    pub fn flat(base_level: f32) -> Self {
        Self {
            base_level,
            swell_scale: 0.0,
            ..Self::default()
        }
    }

    /// Compute the effective vertical and horizontal Gerstner amplitudes for a cascade.
    #[must_use]
    fn effective_cascade_params(&self, c: &WaterCascadeConfig) -> (Vec2, f32, f32, f32, f32) {
        let dir = c.normalized_direction();
        let k = c.wave_number();
        let omega = c.angular_frequency(self.gravity);
        let wind_factor = (self.wind_speed.max(0.0) / 12.0).clamp(0.25, 2.5).sqrt();
        let amp = (c.amplitude * self.swell_scale * c.jonswap_energy_scale() * wind_factor).max(0.0);
        let q_eff = (c.steepness * self.choppiness).clamp(0.0, 0.95);
        let max_h = MAX_CASCADE_KH / k;
        let h_amp = (amp * q_eff).min(max_h);
        (dir, k, omega, amp, h_amp)
    }

    /// Pack the wave field into GPU uniform layout matching [`UNIVERSAL_WATER_WGSL`].
    #[must_use]
    pub fn to_gpu_uniforms(&self, time: f32) -> GpuOceanUniforms {
        let mut gpu_cascades = [GpuWaterCascade::zeroed(); NUM_WATER_CASCADES];
        for (dst, src) in gpu_cascades.iter_mut().zip(self.cascades.iter()) {
            let (dir, k, omega, amp, h_amp) = self.effective_cascade_params(src);
            *dst = GpuWaterCascade {
                dir_k_omega: [dir.x, dir.y, k, omega],
                amp_hamp_phase: [amp, h_amp, src.phase_offset, 0.0],
            };
        }
        GpuOceanUniforms {
            params: [time, self.base_level, self.foam_threshold, self.gravity],
            cascades: gpu_cascades,
        }
    }

    /// Evaluate exact 3-cascade ocean surface displacement, analytical normal, Jacobian,
    /// crest foam, and orbital velocity at world `(x, z)` and `time`.
    #[must_use]
    pub fn sample_surface(&self, x: f32, z: f32, time: f32) -> WaterSample {
        let mut disp = Vec3::ZERO;
        let mut tangent = Vec3::new(1.0, 0.0, 0.0);
        let mut bitangent = Vec3::new(0.0, 0.0, 1.0);
        let mut velocity = Vec3::ZERO;

        for c in &self.cascades {
            let (dir, k, omega, amp, h_amp) = self.effective_cascade_params(c);
            let theta = k * (dir.x * x + dir.y * z) - omega * time + c.phase_offset;
            let (s, cs) = theta.sin_cos();

            disp.x += dir.x * h_amp * cs;
            disp.y += amp * s;
            disp.z += dir.y * h_amp * cs;

            let k_h_s = k * h_amp * s;
            let k_a_c = k * amp * cs;

            // ∂P / ∂x
            tangent.x -= dir.x * dir.x * k_h_s;
            tangent.y += dir.x * k_a_c;
            tangent.z -= dir.x * dir.y * k_h_s;

            // ∂P / ∂z
            bitangent.x -= dir.x * dir.y * k_h_s;
            bitangent.y += dir.y * k_a_c;
            bitangent.z -= dir.y * dir.y * k_h_s;

            // ∂P / ∂t
            velocity.x += dir.x * h_amp * omega * s;
            velocity.y -= amp * omega * cs;
            velocity.z += dir.y * h_amp * omega * s;
        }

        let normal = bitangent.cross(tangent).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-6 {
            normal
        } else {
            Vec3::Y
        };

        let jacobian = tangent.x * bitangent.z - tangent.z * bitangent.x;
        let foam = ((self.foam_threshold - jacobian) / self.foam_threshold.max(0.05)).clamp(0.0, 1.0);

        WaterSample {
            displacement: disp,
            height: self.base_level + disp.y,
            normal,
            tangent,
            bitangent,
            jacobian,
            foam,
            orbital_velocity: velocity,
        }
    }

    /// Evaluate ocean surface combined with the 6-slot [`WaterImpactField`].
    #[must_use]
    pub fn sample_surface_with_impacts(
        &self,
        x: f32,
        z: f32,
        time: f32,
        impacts: &WaterImpactField,
    ) -> WaterSample {
        let mut sample = self.sample_surface(x, z, time);
        let (impact_h, impact_foam) = impacts.sample_height_and_foam(x, z);
        if impact_h.abs() > 1e-6 || impact_foam > 1e-6 {
            let eps = 0.1;
            let (hx, _) = impacts.sample_height_and_foam(x + eps, z);
            let (hz, _) = impacts.sample_height_and_foam(x, z + eps);
            let dh_dx = (hx - impact_h) / eps;
            let dh_dz = (hz - impact_h) / eps;

            sample.displacement.y += impact_h;
            sample.height += impact_h;
            sample.tangent.y += dh_dx;
            sample.bitangent.y += dh_dz;
            sample.normal = sample.bitangent.cross(sample.tangent).normalize_or_zero();
            if sample.normal.length_squared() <= 1e-6 {
                sample.normal = Vec3::Y;
            }
            sample.foam = (sample.foam + impact_foam).clamp(0.0, 1.0);
        }
        sample
    }
}

// ============================================================================
// 2. 6-Slot Ring-Buffered WaterImpactField (Wake / Splash / Barrel Impulses)
// ============================================================================

/// A single wake, splash, or barrel impulse packet shared between CPU physics and GPU WGSL.
///
/// Layout is `32` bytes (`8 × f32`), naturally aligned to 16-byte WGSL `uniform` strides.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct WaterImpact {
    /// World XZ center of the impact.
    pub position_xz: [f32; 2],
    /// Current expanding ring radius in meters.
    pub radius: f32,
    /// Peak vertical impulse amplitude in meters (`0.0` = inactive slot).
    pub amplitude: f32,
    /// Elapsed age in seconds.
    pub age: f32,
    /// Total lifetime in seconds.
    pub lifetime: f32,
    /// Radial expansion speed in m/s.
    pub wave_speed: f32,
    /// Exponential temporal damping rate in `1/s`.
    pub damping: f32,
}

impl WaterImpact {
    /// Returns `true` if this slot currently carries live wave energy.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.amplitude.abs() > 1e-5 && self.lifetime > 0.0 && self.age < self.lifetime
    }

    /// Remaining normalized life in `[0.0, 1.0]` (`1.0` at birth, `0.0` at expiry).
    #[must_use]
    pub fn life_fraction(&self) -> f32 {
        if !self.is_active() {
            return 0.0;
        }
        (1.0 - self.age / self.lifetime).clamp(0.0, 1.0)
    }
}

/// GPU-ready uniform block for [`WaterImpactField`] (`192` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuWaterImpactUniforms {
    /// Six ring-buffered impact slots.
    pub slots: [WaterImpact; MAX_WATER_IMPACTS],
}

/// 6-slot ring-buffered wake, splash, and barrel impulse field (`suprasurfer`-inspired).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterImpactField {
    /// Fixed 6-slot impulse ring buffer.
    pub slots: [WaterImpact; MAX_WATER_IMPACTS],
    /// Next slot index to overwrite on [`Self::push_impact`].
    pub next_slot: usize,
}

impl Default for WaterImpactField {
    fn default() -> Self {
        Self::new()
    }
}

impl WaterImpactField {
    /// Create an empty 6-slot impact field.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: [WaterImpact::default(); MAX_WATER_IMPACTS],
            next_slot: 0,
        }
    }

    /// Push a new wake/splash/barrel impulse into the ring buffer, returning the assigned slot index.
    pub fn push_impact(
        &mut self,
        position_xz: Vec2,
        amplitude: f32,
        wave_speed: f32,
        lifetime: f32,
        damping: f32,
    ) -> usize {
        let idx = self.next_slot % MAX_WATER_IMPACTS;
        self.slots[idx] = WaterImpact {
            position_xz: [position_xz.x, position_xz.y],
            radius: 0.0,
            amplitude,
            age: 0.0,
            lifetime: lifetime.max(0.05),
            wave_speed: wave_speed.max(0.1),
            damping: damping.max(0.0),
        };
        self.next_slot = (idx + 1) % MAX_WATER_IMPACTS;
        idx
    }

    /// Advance all active impact rings by `dt` seconds and retire expired slots.
    pub fn step(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        for slot in &mut self.slots {
            if !slot.is_active() {
                continue;
            }
            slot.age += dt;
            slot.radius += slot.wave_speed * dt;
            if slot.age >= slot.lifetime {
                *slot = WaterImpact::default();
            }
        }
    }

    /// Count of currently active impact slots.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_active()).count()
    }

    /// Evaluate combined vertical displacement and splash foam at `(x, z)`.
    ///
    /// Matches `eval_impact_field` in [`UNIVERSAL_WATER_WGSL`] 1:1.
    #[must_use]
    pub fn sample_height_and_foam(&self, x: f32, z: f32) -> (f32, f32) {
        let mut total_height = 0.0_f32;
        let mut total_foam = 0.0_f32;

        for slot in &self.slots {
            if !slot.is_active() {
                continue;
            }
            let dx = x - slot.position_xz[0];
            let dz = z - slot.position_xz[1];
            let dist = (dx * dx + dz * dz).sqrt();
            let ring_dist = dist - slot.radius;
            let ring_width = 1.2 + slot.radius * 0.18;
            let env = (-((ring_dist / ring_width).powi(2))).exp();
            let decay = (-slot.damping * slot.age).exp() * (1.0 - slot.age / slot.lifetime).clamp(0.0, 1.0);
            let ripple = (ring_dist * 2.4).cos();

            total_height += slot.amplitude * env * decay * ripple;
            total_foam += slot.amplitude.abs() * env * decay * 0.85;
        }

        (total_height, total_foam.clamp(0.0, 1.0))
    }

    /// Export the 6 impact slots for GPU uniform upload.
    #[must_use]
    pub fn to_gpu_uniforms(&self) -> GpuWaterImpactUniforms {
        GpuWaterImpactUniforms { slots: self.slots }
    }
}

// ============================================================================
// 3. FluidFlux-Inspired ShallowWaterGrid (Conservative Staggered-Flux SWE)
// ============================================================================

/// 2D shallow-water heightfield & staggered-flux solver (`FluidFlux`-inspired).
///
/// Uses a conservative finite-volume staggered face-flux formulation with automatic CFL
/// sub-stepping and dry-bed outflow limiting, guaranteeing non-negative depths and exact
/// water-volume conservation on closed boundaries.
#[derive(Clone, Debug, PartialEq)]
pub struct ShallowWaterGrid {
    /// Grid resolution along X (`>= 2`).
    pub width: usize,
    /// Grid resolution along Z (`>= 2`).
    pub height: usize,
    /// Cell spacing in meters (`> 0.01`).
    pub cell_size: f32,
    /// World-space XZ origin of cell `(0, 0)`.
    pub origin_xz: Vec2,
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
    /// Velocity/flux viscous damping rate in `1/s` (default `0.12`).
    pub flux_damping: f32,
    /// Water depth threshold below which shoreline foam accumulates (meters).
    pub shoreline_foam_depth: f32,
    /// Foam decay rate in `1/s`.
    pub foam_decay: f32,
    /// Terrain bed elevation per cell (`width * height`).
    pub bed_height: Vec<f32>,
    /// Water column depth `h >= 0` per cell (`width * height`).
    pub water_depth: Vec<f32>,
    /// Staggered face flux `q_x` between `(x, z)` and `(x + 1, z)` (`width * height`).
    pub flux_x: Vec<f32>,
    /// Staggered face flux `q_z` between `(x, z)` and `(x, z + 1)` (`width * height`).
    pub flux_z: Vec<f32>,
    /// Accumulated shoreline & convergence foam in `[0.0, 1.0]` (`width * height`).
    pub foam: Vec<f32>,
    /// Optional static/dynamic obstacle height & velocity deflection mask.
    pub obstacle_mask: Option<FluxObstacleMask>,
}

impl ShallowWaterGrid {
    /// Create a new shallow-water grid with flat bed (`0.0`) and uniform initial water depth.
    #[must_use]
    pub fn new(
        width: usize,
        height: usize,
        cell_size: f32,
        origin_xz: Vec2,
        initial_depth: f32,
    ) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let count = w * h;
        let depth = initial_depth.max(0.0);
        Self {
            width: w,
            height: h,
            cell_size: cell_size.max(0.01),
            origin_xz,
            gravity: 9.81,
            flux_damping: 0.12,
            shoreline_foam_depth: 0.35,
            foam_decay: 0.65,
            bed_height: vec![0.0; count],
            water_depth: vec![depth; count],
            flux_x: vec![0.0; count],
            flux_z: vec![0.0; count],
            foam: vec![0.0; count],
            obstacle_mask: None,
        }
    }

    #[inline]
    fn idx(&self, x: usize, z: usize) -> usize {
        z * self.width + x
    }

    /// World-space XZ center coordinate of cell `(x, z)`.
    #[must_use]
    pub fn cell_world_center(&self, x: usize, z: usize) -> Vec2 {
        self.origin_xz + Vec2::new(x as f32 + 0.5, z as f32 + 0.5) * self.cell_size
    }

    /// Enable and return a mutable reference to the internal [`FluxObstacleMask`],
    /// allocating one matching this grid's dimensions if not yet present.
    pub fn enable_obstacles(&mut self) -> &mut FluxObstacleMask {
        let w = self.width;
        let h = self.height;
        let needs_new = self
            .obstacle_mask
            .as_ref()
            .is_none_or(|m| m.width != w || m.height != h);
        if needs_new {
            self.obstacle_mask = Some(FluxObstacleMask::new(w, h));
        }
        self.obstacle_mask.as_mut().expect("obstacle_mask initialized")
    }

    /// Attach or detach a [`FluxObstacleMask`] (resized if dimensions differ).
    pub fn set_obstacle_mask(&mut self, mask: Option<FluxObstacleMask>) {
        self.obstacle_mask = mask.map(|mut m| {
            if m.width != self.width || m.height != self.height {
                m.resize(self.width, self.height);
            }
            m
        });
    }

    /// Returns `true` if cell `(x, z)` is marked full-height solid by `obstacle_mask`.
    #[must_use]
    pub fn is_cell_solid(&self, x: usize, z: usize) -> bool {
        if x >= self.width || z >= self.height {
            return true;
        }
        let i = self.idx(x, z);
        self.obstacle_mask
            .as_ref()
            .is_some_and(|m| m.width == self.width && m.height == self.height && m.is_solid_idx(i))
    }

    /// Effective bed elevation at `(x, z)` factoring in any obstacle height override.
    #[must_use]
    pub fn effective_bed_height(&self, x: usize, z: usize) -> f32 {
        let i = self.idx(x.min(self.width - 1), z.min(self.height - 1));
        self.effective_bed_idx(i)
    }

    #[inline]
    fn effective_bed_idx(&self, i: usize) -> f32 {
        let base = self.bed_height[i];
        match self.obstacle_mask.as_ref() {
            Some(m) if m.width == self.width && m.height == self.height => {
                base.max(m.obstacle_height[i])
            }
            _ => base,
        }
    }

    /// Set terrain bed elevation at cell `(x, z)`.
    pub fn set_bed_height(&mut self, x: usize, z: usize, elevation: f32) {
        if x < self.width && z < self.height {
            let i = self.idx(x, z);
            self.bed_height[i] = elevation;
        }
    }

    /// Set water depth (`>= 0.0`) at cell `(x, z)`.
    pub fn set_water_depth(&mut self, x: usize, z: usize, depth: f32) {
        if x < self.width && z < self.height {
            let i = self.idx(x, z);
            self.water_depth[i] = depth.max(0.0);
        }
    }

    /// Add a smooth radial water-depth splat (e.g., raindrop, wave surge, or splash).
    pub fn add_water_splat(&mut self, center_x: usize, center_z: usize, radius_cells: f32, peak_depth: f32) {
        let r = radius_cells.max(0.5);
        let r_ceil = r.ceil() as isize;
        for dz in -r_ceil..=r_ceil {
            for dx in -r_ceil..=r_ceil {
                let cx = center_x as isize + dx;
                let cz = center_z as isize + dz;
                if cx < 0 || cz < 0 || cx >= self.width as isize || cz >= self.height as isize {
                    continue;
                }
                let dist = ((dx * dx + dz * dz) as f32).sqrt();
                if dist <= r {
                    let w = (1.0 - dist / r).powi(2);
                    let i = self.idx(cx as usize, cz as usize);
                    self.water_depth[i] = (self.water_depth[i] + peak_depth * w).max(0.0);
                }
            }
        }
    }

    /// Total water volume across the entire grid in `m^3`.
    #[must_use]
    pub fn total_volume(&self) -> f32 {
        let cell_area = self.cell_size * self.cell_size;
        let sum_depth: f64 = self.water_depth.iter().map(|&d| f64::from(d)).sum();
        (sum_depth * f64::from(cell_area)) as f32
    }

    /// World-space water surface elevation `effective_bed + water_depth` at cell `(x, z)`.
    #[must_use]
    pub fn surface_elevation(&self, x: usize, z: usize) -> f32 {
        let i = self.idx(x.min(self.width - 1), z.min(self.height - 1));
        self.effective_bed_idx(i) + self.water_depth[i]
    }

    /// Apply a batch of [`FluxSourceEmitter`]s and [`RiverSplineEmitter`]s over `dt` seconds,
    /// returning net water volume delta in `m^3`.
    pub fn apply_flux_sources(
        &mut self,
        sources: &mut [FluxSourceEmitter],
        splines: &[RiverSplineEmitter],
        dt: f32,
    ) -> f32 {
        let mut net_vol = 0.0_f32;
        for src in sources {
            net_vol += src.apply(self, dt);
        }
        for sp in splines {
            net_vol += sp.apply(self, dt);
        }
        net_vol
    }

    /// Advance the shallow-water simulation by `dt` seconds using CFL-clamped sub-stepping
    /// and honoring [`Self::obstacle_mask`] if attached.
    ///
    /// Returns the number of stable sub-steps executed.
    pub fn step(&mut self, dt: f32) -> u32 {
        if dt <= 0.0 {
            return 0;
        }

        let max_depth = self
            .water_depth
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let c_max = (self.gravity * max_depth.max(0.01)).sqrt();
        let dt_cfl = (0.40 * self.cell_size / c_max.max(1e-3)).max(1e-4);

        let substeps = ((dt / dt_cfl).ceil() as u32).clamp(1, 32);
        let sub_dt = (dt / substeps as f32).min(dt_cfl);

        for _ in 0..substeps {
            self.step_substep(sub_dt);
        }
        substeps
    }

    /// Temporarily attach `obstacles`, step by `dt`, and restore the previous obstacle mask.
    pub fn step_with_obstacles(&mut self, obstacles: &FluxObstacleMask, dt: f32) -> u32 {
        let prev = self.obstacle_mask.replace(obstacles.clone());
        if let Some(ref mut m) = self.obstacle_mask
            && (m.width != self.width || m.height != self.height)
        {
            m.resize(self.width, self.height);
        }
        let steps = self.step(dt);
        self.obstacle_mask = prev;
        steps
    }

    fn displace_solid_cell_water(&mut self) {
        let Some(obs) = self.obstacle_mask.as_ref() else {
            return;
        };
        if obs.width != self.width || obs.height != self.height {
            return;
        }
        let w = self.width;
        let h = self.height;
        for z in 0..h {
            for x in 0..w {
                let i = self.idx(x, z);
                if !obs.is_solid_idx(i) || self.water_depth[i] <= 1e-7 {
                    continue;
                }
                let mut open_neighbors = [0usize; 4];
                let mut open_count = 0usize;
                if x > 0 && !obs.is_solid_idx(i - 1) {
                    open_neighbors[open_count] = i - 1;
                    open_count += 1;
                }
                if x + 1 < w && !obs.is_solid_idx(i + 1) {
                    open_neighbors[open_count] = i + 1;
                    open_count += 1;
                }
                if z > 0 && !obs.is_solid_idx(i - w) {
                    open_neighbors[open_count] = i - w;
                    open_count += 1;
                }
                if z + 1 < h && !obs.is_solid_idx(i + w) {
                    open_neighbors[open_count] = i + w;
                    open_count += 1;
                }
                if open_count > 0 {
                    let share = self.water_depth[i] / open_count as f32;
                    for &n_idx in &open_neighbors[..open_count] {
                        self.water_depth[n_idx] += share;
                    }
                    self.water_depth[i] = 0.0;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn deflect_solid_face(
        obs: &FluxObstacleMask,
        w: usize,
        h: usize,
        is_x_axis: bool,
        open_x: usize,
        open_z: usize,
        open_idx: usize,
        open_depth: f32,
        impact_q: f32,
        deflect_normal: &mut [f32],
        deflect_tangent: &mut [f32],
        obs_foam_boost: &mut [f32],
        outward_sign: f32,
    ) {
        if impact_q <= 1e-6 {
            return;
        }
        if is_x_axis {
            if outward_sign > 0.0 {
                if open_x + 1 < w && !obs.is_solid_idx(open_idx + 1) {
                    deflect_normal[open_idx] += impact_q;
                }
            } else if open_x > 0 && !obs.is_solid_idx(open_idx - 1) {
                deflect_normal[open_idx - 1] -= impact_q;
            }
            let lateral = impact_q * 0.45;
            if open_z + 1 < h && !obs.is_solid_idx(open_idx + w) {
                deflect_tangent[open_idx] += lateral;
            }
            if open_z > 0 && !obs.is_solid_idx(open_idx - w) {
                deflect_tangent[open_idx - w] -= lateral;
            }
        } else {
            if outward_sign > 0.0 {
                if open_z + 1 < h && !obs.is_solid_idx(open_idx + w) {
                    deflect_normal[open_idx] += impact_q;
                }
            } else if open_z > 0 && !obs.is_solid_idx(open_idx - w) {
                deflect_normal[open_idx - w] -= impact_q;
            }
            let lateral = impact_q * 0.45;
            if open_x + 1 < w && !obs.is_solid_idx(open_idx + 1) {
                deflect_tangent[open_idx] += lateral;
            }
            if open_x > 0 && !obs.is_solid_idx(open_idx - 1) {
                deflect_tangent[open_idx - 1] -= lateral;
            }
        }
        obs_foam_boost[open_idx] += (impact_q / open_depth.max(0.05)) * obs.splash_foam_gain;
    }

    fn step_substep(&mut self, dt: f32) {
        let w = self.width;
        let h = self.height;
        let dx = self.cell_size;
        let damp = (-self.flux_damping * dt).exp();
        let inv_dx = 1.0 / dx;

        let has_obs = self
            .obstacle_mask
            .as_ref()
            .is_some_and(|m| m.width == w && m.height == h);
        if has_obs {
            self.displace_solid_cell_water();
        }

        let mut obs_foam_boost = if has_obs { vec![0.0_f32; w * h] } else { Vec::new() };
        let mut deflect_x = if has_obs { vec![0.0_f32; w * h] } else { Vec::new() };
        let mut deflect_z = if has_obs { vec![0.0_f32; w * h] } else { Vec::new() };

        // 1. Update internal X-face fluxes between (x, z) and (x + 1, z)
        for z in 0..h {
            for x in 0..(w - 1) {
                let l = self.idx(x, z);
                let r = l + 1;

                if has_obs {
                    let obs = self.obstacle_mask.as_ref().expect("checked");
                    let sl = obs.is_solid_idx(l);
                    let sr = obs.is_solid_idx(r);
                    if sl || sr {
                        let prev_q = self.flux_x[l];
                        self.flux_x[l] = 0.0;
                        if sl && !sr {
                            let hr = self.water_depth[r];
                            let iq = ((-prev_q).max(0.0) * obs.deflection_restitution
                                + obs.obstacle_velocity[l].x.max(0.0) * hr)
                                .max(0.0);
                            Self::deflect_solid_face(
                                obs, w, h, true, x + 1, z, r, hr, iq,
                                &mut deflect_x, &mut deflect_z, &mut obs_foam_boost, 1.0,
                            );
                        } else if sr && !sl {
                            let hl = self.water_depth[l];
                            let iq = (prev_q.max(0.0) * obs.deflection_restitution
                                + (-obs.obstacle_velocity[r].x).max(0.0) * hl)
                                .max(0.0);
                            Self::deflect_solid_face(
                                obs, w, h, true, x, z, l, hl, iq,
                                &mut deflect_x, &mut deflect_z, &mut obs_foam_boost, -1.0,
                            );
                        }
                        continue;
                    }
                }

                let hl = self.water_depth[l];
                let hr = self.water_depth[r];
                let eta_l = self.effective_bed_idx(l) + hl;
                let eta_r = self.effective_bed_idx(r) + hr;
                let h_face = 0.5 * (hl + hr);

                let mut q = self.flux_x[l] * damp - dt * self.gravity * h_face * (eta_r - eta_l) * inv_dx;
                if has_obs {
                    let obs = self.obstacle_mask.as_ref().expect("checked");
                    let bed_vel_x = 0.5 * (obs.obstacle_velocity[l].x + obs.obstacle_velocity[r].x);
                    if bed_vel_x.abs() > 1e-6 && h_face > 1e-4 {
                        q += (bed_vel_x * h_face - q) * (dt * 2.5).clamp(0.0, 0.5);
                    }
                }
                if (q > 0.0 && hl <= 1e-6) || (q < 0.0 && hr <= 1e-6) {
                    q = 0.0;
                }
                self.flux_x[l] = q;
            }
            // Closed right boundary
            let right_edge = self.idx(w - 1, z);
            self.flux_x[right_edge] = 0.0;
        }

        // 2. Update internal Z-face fluxes between (x, z) and (x, z + 1)
        for z in 0..(h - 1) {
            for x in 0..w {
                let t = self.idx(x, z);
                let b = t + w;

                if has_obs {
                    let obs = self.obstacle_mask.as_ref().expect("checked");
                    let st = obs.is_solid_idx(t);
                    let sb = obs.is_solid_idx(b);
                    if st || sb {
                        let prev_q = self.flux_z[t];
                        self.flux_z[t] = 0.0;
                        if st && !sb {
                            let hb = self.water_depth[b];
                            let iq = ((-prev_q).max(0.0) * obs.deflection_restitution
                                + obs.obstacle_velocity[t].y.max(0.0) * hb)
                                .max(0.0);
                            Self::deflect_solid_face(
                                obs, w, h, false, x, z + 1, b, hb, iq,
                                &mut deflect_z, &mut deflect_x, &mut obs_foam_boost, 1.0,
                            );
                        } else if sb && !st {
                            let ht = self.water_depth[t];
                            let iq = (prev_q.max(0.0) * obs.deflection_restitution
                                + (-obs.obstacle_velocity[b].y).max(0.0) * ht)
                                .max(0.0);
                            Self::deflect_solid_face(
                                obs, w, h, false, x, z, t, ht, iq,
                                &mut deflect_z, &mut deflect_x, &mut obs_foam_boost, -1.0,
                            );
                        }
                        continue;
                    }
                }

                let ht = self.water_depth[t];
                let hb = self.water_depth[b];
                let eta_t = self.effective_bed_idx(t) + ht;
                let eta_b = self.effective_bed_idx(b) + hb;
                let h_face = 0.5 * (ht + hb);

                let mut q = self.flux_z[t] * damp - dt * self.gravity * h_face * (eta_b - eta_t) * inv_dx;
                if has_obs {
                    let obs = self.obstacle_mask.as_ref().expect("checked");
                    let bed_vel_z = 0.5 * (obs.obstacle_velocity[t].y + obs.obstacle_velocity[b].y);
                    if bed_vel_z.abs() > 1e-6 && h_face > 1e-4 {
                        q += (bed_vel_z * h_face - q) * (dt * 2.5).clamp(0.0, 0.5);
                    }
                }
                if (q > 0.0 && ht <= 1e-6) || (q < 0.0 && hb <= 1e-6) {
                    q = 0.0;
                }
                self.flux_z[t] = q;
            }
        }
        // Closed bottom boundary
        for x in 0..w {
            let bottom_edge = self.idx(x, h - 1);
            self.flux_z[bottom_edge] = 0.0;
        }

        // Apply obstacle boundary deflection impulses strictly to open faces (never into solid cells)
        if has_obs {
            let obs = self.obstacle_mask.as_ref().expect("checked");
            for z in 0..h {
                for x in 0..(w - 1) {
                    let l = self.idx(x, z);
                    if !obs.is_solid_idx(l) && !obs.is_solid_idx(l + 1) {
                        let mut q = self.flux_x[l] + deflect_x[l];
                        if (q > 0.0 && self.water_depth[l] <= 1e-6)
                            || (q < 0.0 && self.water_depth[l + 1] <= 1e-6)
                        {
                            q = 0.0;
                        }
                        self.flux_x[l] = q;
                    }
                }
            }
            for z in 0..(h - 1) {
                for x in 0..w {
                    let t = self.idx(x, z);
                    if !obs.is_solid_idx(t) && !obs.is_solid_idx(t + w) {
                        let mut q = self.flux_z[t] + deflect_z[t];
                        if (q > 0.0 && self.water_depth[t] <= 1e-6)
                            || (q < 0.0 && self.water_depth[t + w] <= 1e-6)
                        {
                            q = 0.0;
                        }
                        self.flux_z[t] = q;
                    }
                }
            }
        }

        // 3. Positivity-preserving per-cell outflow limiter so water_depth never becomes negative
        let mut scale = vec![1.0_f32; w * h];
        let dt_inv_dx = dt * inv_dx;
        for z in 0..h {
            for x in 0..w {
                let i = self.idx(x, z);
                let mut out_flux = 0.0_f32;
                if x + 1 < w {
                    out_flux += self.flux_x[i].max(0.0);
                }
                if x > 0 {
                    out_flux += (-self.flux_x[i - 1]).max(0.0);
                }
                if z + 1 < h {
                    out_flux += self.flux_z[i].max(0.0);
                }
                if z > 0 {
                    out_flux += (-self.flux_z[i - w]).max(0.0);
                }

                let outflow_depth = out_flux * dt_inv_dx;
                if outflow_depth > self.water_depth[i] && outflow_depth > 1e-8 {
                    scale[i] = (self.water_depth[i] / outflow_depth).clamp(0.0, 1.0);
                }
            }
        }

        for z in 0..h {
            for x in 0..(w - 1) {
                let l = self.idx(x, z);
                let q = self.flux_x[l];
                self.flux_x[l] = if q >= 0.0 {
                    q * scale[l]
                } else {
                    q * scale[l + 1]
                };
            }
        }
        for z in 0..(h - 1) {
            for x in 0..w {
                let t = self.idx(x, z);
                let q = self.flux_z[t];
                self.flux_z[t] = if q >= 0.0 {
                    q * scale[t]
                } else {
                    q * scale[t + w]
                };
            }
        }

        // 4. Conservative depth update + shoreline foam accumulation
        let foam_decay_mul = (-self.foam_decay * dt).exp();
        for z in 0..h {
            for x in 0..w {
                let i = self.idx(x, z);
                let q_right = if x + 1 < w { self.flux_x[i] } else { 0.0 };
                let q_left = if x > 0 { self.flux_x[i - 1] } else { 0.0 };
                let q_down = if z + 1 < h { self.flux_z[i] } else { 0.0 };
                let q_up = if z > 0 { self.flux_z[i - w] } else { 0.0 };

                let div = (q_right - q_left) + (q_down - q_up);
                let new_h = (self.water_depth[i] - dt_inv_dx * div).max(0.0);
                self.water_depth[i] = new_h;

                // Shoreline foam: shallow moving water + converging flux
                let flux_mag = (q_right.abs() + q_left.abs() + q_down.abs() + q_up.abs()) * 0.25;
                let shallow_factor = if new_h > 1e-4 && new_h < self.shoreline_foam_depth {
                    1.0 - new_h / self.shoreline_foam_depth
                } else {
                    0.0
                };
                let convergence = (-div * inv_dx).max(0.0);
                let obs_boost = if has_obs { obs_foam_boost[i] } else { 0.0 };
                let foam_add = (shallow_factor * (0.6 + flux_mag * 2.0) + convergence * 0.4 + obs_boost) * dt;
                self.foam[i] = (self.foam[i] * foam_decay_mul + foam_add).clamp(0.0, 1.0);
            }
        }
    }

    /// Bilinearly sample staggered horizontal flux `(q_x, q_z)` at world `(x, z)`.
    ///
    /// Returns `None` if `(x, z)` lies outside the grid footprint.
    #[must_use]
    pub fn sample_flux_world(&self, x: f32, z: f32) -> Option<Vec2> {
        let fx = (x - self.origin_xz.x) / self.cell_size;
        let fz = (z - self.origin_xz.y) / self.cell_size;
        if fx < 0.0 || fz < 0.0 || fx > (self.width - 1) as f32 || fz > (self.height - 1) as f32 {
            return None;
        }
        let x0 = (fx.floor() as usize).min(self.width - 2);
        let z0 = (fz.floor() as usize).min(self.height - 2);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let i00 = self.idx(x0, z0);
        let i10 = self.idx(x0 + 1, z0);
        let i01 = self.idx(x0, z0 + 1);
        let i11 = self.idx(x0 + 1, z0 + 1);

        let qx0 = self.flux_x[i00] + (self.flux_x[i10] - self.flux_x[i00]) * tx;
        let qx1 = self.flux_x[i01] + (self.flux_x[i11] - self.flux_x[i01]) * tx;
        let qx = qx0 + (qx1 - qx0) * tz;

        let qz0 = self.flux_z[i00] + (self.flux_z[i10] - self.flux_z[i00]) * tx;
        let qz1 = self.flux_z[i01] + (self.flux_z[i11] - self.flux_z[i01]) * tx;
        let qz = qz0 + (qz1 - qz0) * tz;

        Some(Vec2::new(qx, qz))
    }

    /// Bilinearly sample `(surface_elevation, normal, foam)` at world `(x, z)`.
    ///
    /// Returns `None` if `(x, z)` lies outside the grid footprint.
    #[must_use]
    pub fn sample_world(&self, x: f32, z: f32) -> Option<(f32, Vec3, f32)> {
        let fx = (x - self.origin_xz.x) / self.cell_size;
        let fz = (z - self.origin_xz.y) / self.cell_size;
        if fx < 0.0 || fz < 0.0 || fx > (self.width - 1) as f32 || fz > (self.height - 1) as f32 {
            return None;
        }

        let x0 = (fx.floor() as usize).min(self.width - 2);
        let z0 = (fz.floor() as usize).min(self.height - 2);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let e00 = self.surface_elevation(x0, z0);
        let e10 = self.surface_elevation(x0 + 1, z0);
        let e01 = self.surface_elevation(x0, z0 + 1);
        let e11 = self.surface_elevation(x0 + 1, z0 + 1);

        let e0 = e00 + (e10 - e00) * tx;
        let e1 = e01 + (e11 - e01) * tx;
        let elev = e0 + (e1 - e0) * tz;

        let f00 = self.foam[self.idx(x0, z0)];
        let f10 = self.foam[self.idx(x0 + 1, z0)];
        let f01 = self.foam[self.idx(x0, z0 + 1)];
        let f11 = self.foam[self.idx(x0 + 1, z0 + 1)];
        let f0 = f00 + (f10 - f00) * tx;
        let f1 = f01 + (f11 - f01) * tx;
        let foam = (f0 + (f1 - f0) * tz).clamp(0.0, 1.0);

        let dh_dx = ((e10 - e00) * (1.0 - tz) + (e11 - e01) * tz) / self.cell_size;
        let dh_dz = ((e01 - e00) * (1.0 - tx) + (e11 - e10) * tx) / self.cell_size;
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();

        Some((elev, normal, foam))
    }
}

// ============================================================================
// 3B. FluidFlux Emitters, River Splines, Obstacles & Multi-Domain Borders
// ============================================================================

/// Spatial footprint shape for [`FluxSourceEmitter`] (mirrors FluidFlux `BE_FluxShape`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluxEmitterShape {
    /// Circular/radial emitter footprint with `radius` in meters.
    Circle { radius: f32 },
    /// Oriented rectangular emitter footprint with `half_extents` (m) and XZ yaw `rotation_rad`.
    Rect { half_extents: Vec2, rotation_rad: f32 },
    /// Domain-wide uniform fill/drain modifier.
    Fill,
}

/// Application mode for [`FluxSourceEmitter`] (mirrors FluidFlux `BE_FluxMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FluxEmitterMode {
    /// Continuous volumetric injection (`flow_rate > 0`) or sink drain (`flow_rate < 0`).
    SourceSink,
    /// Relaxes water surface toward `target_elevation` without exceeding or draining dry.
    MaintainElevation,
}

/// Continuous water volume source/sink & momentum emitter (`BP_FluxModifierSourceComponent`).
#[derive(Clone, Debug, PartialEq)]
pub struct FluxSourceEmitter {
    /// World-space XZ center position.
    pub position_xz: Vec2,
    /// Geometric footprint shape.
    pub shape: FluxEmitterShape,
    /// Volumetric source/sink vs. elevation-maintaining fill mode.
    pub mode: FluxEmitterMode,
    /// Depth rate (`m/s` for `SourceSink`) or relaxation rate (`1/s` for `MaintainElevation`).
    pub flow_rate: f32,
    /// Target world-space surface elevation in meters (used by `MaintainElevation` or cap).
    pub target_elevation: f32,
    /// If `true` in `SourceSink` mode, caps surface elevation at `target_elevation`.
    pub cap_to_target_elevation: bool,
    /// Target horizontal flow velocity `(vx, vz)` in `m/s` imparted to fluid inside the footprint.
    pub momentum_velocity: Vec2,
    /// Edge hardness in `[0.0, 1.0]` (`0.0` = soft smoothstep falloff, `1.0` = crisp edge).
    pub edge_hardness: f32,
    /// Active duration remaining in seconds (`< 0.0` = infinite, `0.0` = expired unless `single_shot`).
    pub active_time: f32,
    /// When `true`, fires once on the next `apply` call and then deactivates.
    pub single_shot: bool,
    /// Master enable switch.
    pub enabled: bool,
}

impl FluxSourceEmitter {
    /// Create an infinite circular continuous source emitter with optional directional outflow.
    #[must_use]
    pub fn circle_source(
        position_xz: Vec2,
        radius: f32,
        flow_rate: f32,
        momentum_velocity: Vec2,
    ) -> Self {
        Self {
            position_xz,
            shape: FluxEmitterShape::Circle {
                radius: radius.max(0.05),
            },
            mode: FluxEmitterMode::SourceSink,
            flow_rate: flow_rate.max(0.0),
            target_elevation: 0.0,
            cap_to_target_elevation: false,
            momentum_velocity,
            edge_hardness: 0.35,
            active_time: -1.0,
            single_shot: false,
            enabled: true,
        }
    }

    /// Create an infinite circular sink/drain emitter.
    #[must_use]
    pub fn circle_sink(position_xz: Vec2, radius: f32, drain_rate: f32) -> Self {
        Self {
            position_xz,
            shape: FluxEmitterShape::Circle {
                radius: radius.max(0.05),
            },
            mode: FluxEmitterMode::SourceSink,
            flow_rate: -drain_rate.abs(),
            target_elevation: 0.0,
            cap_to_target_elevation: false,
            momentum_velocity: Vec2::ZERO,
            edge_hardness: 0.4,
            active_time: -1.0,
            single_shot: false,
            enabled: true,
        }
    }

    /// Create an oriented rectangular waterfall/weir source emitter.
    #[must_use]
    pub fn rect_source(
        position_xz: Vec2,
        half_extents: Vec2,
        rotation_rad: f32,
        flow_rate: f32,
        momentum_velocity: Vec2,
    ) -> Self {
        Self {
            position_xz,
            shape: FluxEmitterShape::Rect {
                half_extents: half_extents.max(Vec2::splat(0.05)),
                rotation_rad,
            },
            mode: FluxEmitterMode::SourceSink,
            flow_rate,
            target_elevation: 0.0,
            cap_to_target_elevation: false,
            momentum_velocity,
            edge_hardness: 0.5,
            active_time: -1.0,
            single_shot: false,
            enabled: true,
        }
    }

    /// Create a domain-wide elevation-maintaining vessel/basin fill modifier.
    #[must_use]
    pub fn fill_to_elevation(target_elevation: f32, rate: f32) -> Self {
        Self {
            position_xz: Vec2::ZERO,
            shape: FluxEmitterShape::Fill,
            mode: FluxEmitterMode::MaintainElevation,
            flow_rate: rate.max(0.05),
            target_elevation,
            cap_to_target_elevation: true,
            momentum_velocity: Vec2::ZERO,
            edge_hardness: 1.0,
            active_time: -1.0,
            single_shot: false,
            enabled: true,
        }
    }

    /// Evaluate smooth spatial weight in `[0.0, 1.0]` at world coordinate `world_xz`.
    #[must_use]
    pub fn evaluate_weight(&self, world_xz: Vec2) -> f32 {
        let norm_dist = match self.shape {
            FluxEmitterShape::Fill => return 1.0,
            FluxEmitterShape::Circle { radius } => {
                (world_xz - self.position_xz).length() / radius.max(0.01)
            }
            FluxEmitterShape::Rect {
                half_extents,
                rotation_rad,
            } => {
                let d = world_xz - self.position_xz;
                let (s, c) = (-rotation_rad).sin_cos();
                let lx = d.x * c - d.y * s;
                let lz = d.x * s + d.y * c;
                let hx = half_extents.x.max(0.01);
                let hz = half_extents.y.max(0.01);
                (lx.abs() / hx).max(lz.abs() / hz)
            }
        };

        if norm_dist >= 1.0 {
            return 0.0;
        }
        let hard = self.edge_hardness.clamp(0.0, 0.999);
        if norm_dist <= hard {
            return 1.0;
        }
        let u = ((1.0 - norm_dist) / (1.0 - hard).max(1e-4)).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    }

    /// Apply volumetric inflow/drain and directional momentum to `grid` over `dt` seconds.
    ///
    /// Returns net volume added (`> 0`) or drained (`< 0`) in `m^3`.
    pub fn apply(&mut self, grid: &mut ShallowWaterGrid, dt: f32) -> f32 {
        if !self.enabled || dt <= 0.0 {
            return 0.0;
        }
        if self.active_time == 0.0 && !self.single_shot {
            return 0.0;
        }

        let step_dt = if self.active_time > 0.0 {
            dt.min(self.active_time)
        } else {
            dt
        };

        let w = grid.width;
        let h = grid.height;
        let cell_area = grid.cell_size * grid.cell_size;
        let has_momentum = self.momentum_velocity.length_squared() > 1e-8;
        let mom_blend_base = 1.0 - (-4.0 * step_dt).exp();

        let mut net_depth_delta = 0.0_f64;

        for z in 0..h {
            for x in 0..w {
                if grid.is_cell_solid(x, z) {
                    continue;
                }
                let center = grid.cell_world_center(x, z);
                let weight = self.evaluate_weight(center);
                if weight <= 1e-5 {
                    continue;
                }

                let i = grid.idx(x, z);
                let old_d = grid.water_depth[i];
                let eff_bed = grid.effective_bed_idx(i);

                let new_d = match self.mode {
                    FluxEmitterMode::SourceSink => {
                        let mut d = (old_d + self.flow_rate * weight * step_dt).max(0.0);
                        if self.cap_to_target_elevation && self.flow_rate > 0.0 {
                            let max_d = (self.target_elevation - eff_bed).max(0.0);
                            d = d.min(max_d.max(old_d));
                        }
                        d
                    }
                    FluxEmitterMode::MaintainElevation => {
                        let target_d = (self.target_elevation - eff_bed).max(0.0);
                        let alpha = (1.0 - (-self.flow_rate.abs() * weight * step_dt).exp())
                            .clamp(0.0, 1.0);
                        (old_d + (target_d - old_d) * alpha).max(0.0)
                    }
                };

                grid.water_depth[i] = new_d;
                net_depth_delta += f64::from(new_d - old_d);

                if has_momentum && new_d > 1e-4 {
                    let b = (weight * mom_blend_base).clamp(0.0, 1.0);
                    let target_qx = self.momentum_velocity.x * new_d;
                    let target_qz = self.momentum_velocity.y * new_d;
                    if x + 1 < w && !grid.is_cell_solid(x + 1, z) {
                        grid.flux_x[i] += (target_qx - grid.flux_x[i]) * b;
                    }
                    if z + 1 < h && !grid.is_cell_solid(x, z + 1) {
                        grid.flux_z[i] += (target_qz - grid.flux_z[i]) * b;
                    }
                }
            }
        }

        if self.single_shot {
            self.single_shot = false;
            self.active_time = 0.0;
        } else if self.active_time > 0.0 {
            self.active_time = (self.active_time - dt).max(0.0);
        }

        (net_depth_delta * f64::from(cell_area)) as f32
    }
}

/// Spline-directed river/waterfall channel emitter injecting headwater volume, tangent
/// downstream momentum, and optional tail outflow drain into [`ShallowWaterGrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct RiverSplineEmitter {
    /// Ordered 3D world waypoints `(x, y_elevation, z)` defining the river centerline.
    pub control_points: Vec<Vec3>,
    /// Total river channel width in meters (`> 0.1`).
    pub channel_width: f32,
    /// Target downstream flow speed along spline tangent in `m/s`.
    pub flow_speed: f32,
    /// Desired river depth along the headwater/channel in meters.
    pub target_depth: f32,
    /// Headwater inflow relaxation rate in `1/s`.
    pub inflow_rate: f32,
    /// Tail outflow drain rate in `1/s` for `s >= 0.88` (`0.0` disables tail drain).
    pub outflow_sink_rate: f32,
    /// Cross-channel edge softness in `[0.0, 1.0]`.
    pub bank_softness: f32,
    /// Momentum coupling gain in `1/s` aligning grid flux with spline tangent.
    pub momentum_gain: f32,
    /// Master enable switch.
    pub enabled: bool,
}

impl RiverSplineEmitter {
    /// Construct a new spline river emitter from 3D world waypoints, channel width, and flow speed.
    #[must_use]
    pub fn new(control_points: Vec<Vec3>, channel_width: f32, flow_speed: f32) -> Self {
        Self {
            control_points,
            channel_width: channel_width.max(0.2),
            flow_speed,
            target_depth: 0.75,
            inflow_rate: 3.0,
            outflow_sink_rate: 2.0,
            bank_softness: 0.45,
            momentum_gain: 6.0,
            enabled: true,
        }
    }

    /// Evaluate the closest point on the piecewise-linear XZ spline to `world_xz`.
    ///
    /// Returns `Some((distance_m, unit_tangent_xz, interpolated_y, normalized_s))` or `None`
    /// if fewer than 2 control points are present.
    #[must_use]
    pub fn closest_point(&self, world_xz: Vec2) -> Option<(f32, Vec2, f32, f32)> {
        if self.control_points.len() < 2 {
            return None;
        }

        let mut total_len = 0.0_f32;
        for seg in self.control_points.windows(2) {
            let a = Vec2::new(seg[0].x, seg[0].z);
            let b = Vec2::new(seg[1].x, seg[1].z);
            total_len += (b - a).length();
        }
        let inv_total = 1.0 / total_len.max(1e-4);

        let mut best_dist_sq = f32::MAX;
        let mut best_tangent = Vec2::X;
        let mut best_y = self.control_points[0].y;
        let mut best_s = 0.0_f32;
        let mut accum_len = 0.0_f32;

        for seg in self.control_points.windows(2) {
            let a_xz = Vec2::new(seg[0].x, seg[0].z);
            let b_xz = Vec2::new(seg[1].x, seg[1].z);
            let ab = b_xz - a_xz;
            let seg_len_sq = ab.length_squared();
            let seg_len = seg_len_sq.sqrt();
            let t = if seg_len_sq > 1e-8 {
                ((world_xz - a_xz).dot(ab) / seg_len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = a_xz + ab * t;
            let d_sq = (world_xz - proj).length_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_tangent = if seg_len > 1e-5 { ab / seg_len } else { Vec2::X };
                best_y = seg[0].y + (seg[1].y - seg[0].y) * t;
                best_s = ((accum_len + seg_len * t) * inv_total).clamp(0.0, 1.0);
            }
            accum_len += seg_len;
        }

        Some((best_dist_sq.sqrt(), best_tangent, best_y, best_s))
    }

    /// Inject headwater volume, tangent downstream momentum, and optional tail drain into `grid`.
    ///
    /// Returns net water volume change in `m^3`.
    pub fn apply(&self, grid: &mut ShallowWaterGrid, dt: f32) -> f32 {
        if !self.enabled || dt <= 0.0 || self.control_points.len() < 2 {
            return 0.0;
        }

        let half_w = (self.channel_width * 0.5).max(0.1);
        let soft_edge = (1.0 - self.bank_softness.clamp(0.0, 0.98)) * half_w;
        let cell_area = grid.cell_size * grid.cell_size;
        let mut net_depth_delta = 0.0_f64;

        for z in 0..grid.height {
            for x in 0..grid.width {
                if grid.is_cell_solid(x, z) {
                    continue;
                }
                let center = grid.cell_world_center(x, z);
                let Some((dist, tangent, _spline_y, s)) = self.closest_point(center) else {
                    continue;
                };
                if dist >= half_w {
                    continue;
                }

                let bank_w = if dist <= soft_edge {
                    1.0
                } else {
                    let u = ((half_w - dist) / (half_w - soft_edge).max(1e-4)).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                };

                let i = grid.idx(x, z);
                let old_d = grid.water_depth[i];
                let mut new_d = old_d;

                // Headwater inflow (`s <= 0.25`)
                if s <= 0.25 && self.inflow_rate > 0.0 {
                    let head_w = (1.0 - s / 0.25).clamp(0.0, 1.0);
                    let alpha = (1.0 - (-self.inflow_rate * bank_w * head_w * dt).exp()).clamp(0.0, 1.0);
                    new_d += (self.target_depth.max(0.0) - new_d) * alpha;
                }

                // Tail mouth drain (`s >= 0.88`)
                if self.outflow_sink_rate > 0.0 && s >= 0.88 {
                    let tail_w = ((s - 0.88) / 0.12).clamp(0.0, 1.0);
                    new_d *= (-self.outflow_sink_rate * bank_w * tail_w * dt).exp();
                }

                new_d = new_d.max(0.0);
                grid.water_depth[i] = new_d;
                net_depth_delta += f64::from(new_d - old_d);

                // Downstream tangent momentum injection along full spline channel
                if new_d > 1e-4 && self.momentum_gain > 0.0 {
                    let mom_alpha = (1.0 - (-self.momentum_gain * bank_w * dt).exp()).clamp(0.0, 1.0);
                    let target_qx = tangent.x * self.flow_speed * new_d;
                    let target_qz = tangent.y * self.flow_speed * new_d;

                    if x + 1 < grid.width && !grid.is_cell_solid(x + 1, z) {
                        grid.flux_x[i] += (target_qx - grid.flux_x[i]) * mom_alpha;
                    }
                    if z + 1 < grid.height && !grid.is_cell_solid(x, z + 1) {
                        grid.flux_z[i] += (target_qz - grid.flux_z[i]) * mom_alpha;
                    }
                    if self.flow_speed.abs() > 1.5 {
                        let rapids = ((self.flow_speed.abs() - 1.5) * 0.08 * bank_w * dt).clamp(0.0, 0.25);
                        grid.foam[i] = (grid.foam[i] + rapids).clamp(0.0, 1.0);
                    }
                }
            }
        }

        (net_depth_delta * f64::from(cell_area)) as f32
    }
}

/// Static & dynamic obstacle height + solid-wall velocity deflection mask for [`ShallowWaterGrid`].
///
/// Mirrors and extends FluidFlux's `M_PhantomMesh` + `GroundMap` + dynamic rigid-body interaction
/// directly inside [`ShallowWaterGrid::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct FluxObstacleMask {
    /// Grid resolution along X (must match [`ShallowWaterGrid::width`]).
    pub width: usize,
    /// Grid resolution along Z (must match [`ShallowWaterGrid::height`]).
    pub height: usize,
    /// Per-cell solid barrier flag (`0` = open fluid cell, `1` = full-height solid wall/pillar).
    pub solid_mask: Vec<u8>,
    /// Per-cell obstacle top elevation in meters (`f32::NEG_INFINITY` when inactive).
    pub obstacle_height: Vec<f32>,
    /// Per-cell obstacle horizontal velocity `(vx, vz)` in `m/s` for moving-body deflection.
    pub obstacle_velocity: Vec<Vec2>,
    /// Fraction of normal momentum reflected/deflected back into open neighbors (`[0.0, 1.0]`).
    pub deflection_restitution: f32,
    /// Splash foam multiplier generated when water collides with obstacles.
    pub splash_foam_gain: f32,
}

impl FluxObstacleMask {
    /// Create an empty obstacle mask with dimensions `(width, height)`.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let count = w * h;
        Self {
            width: w,
            height: h,
            solid_mask: vec![0; count],
            obstacle_height: vec![f32::NEG_INFINITY; count],
            obstacle_velocity: vec![Vec2::ZERO; count],
            deflection_restitution: 0.35,
            splash_foam_gain: 0.65,
        }
    }

    /// Resize the mask buffers (clearing previous contents).
    pub fn resize(&mut self, width: usize, height: usize) {
        let w = width.max(2);
        let h = height.max(2);
        let count = w * h;
        self.width = w;
        self.height = h;
        self.solid_mask.resize(count, 0);
        self.obstacle_height.resize(count, f32::NEG_INFINITY);
        self.obstacle_velocity.resize(count, Vec2::ZERO);
        self.clear();
    }

    /// Reset all cells to open fluid with zero velocity and `-inf` obstacle elevation.
    pub fn clear(&mut self) {
        self.solid_mask.fill(0);
        self.obstacle_height.fill(f32::NEG_INFINITY);
        self.obstacle_velocity.fill(Vec2::ZERO);
    }

    #[inline]
    fn idx(&self, x: usize, z: usize) -> usize {
        z * self.width + x
    }

    #[inline]
    pub(crate) fn is_solid_idx(&self, i: usize) -> bool {
        self.solid_mask.get(i).copied().unwrap_or(0) != 0
    }

    /// Returns `true` if cell `(x, z)` is marked full-height solid.
    #[must_use]
    pub fn is_solid(&self, x: usize, z: usize) -> bool {
        x < self.width && z < self.height && self.is_solid_idx(self.idx(x, z))
    }

    /// Configure a single cell as solid/submerged obstacle with top elevation and velocity.
    pub fn set_cell(
        &mut self,
        x: usize,
        z: usize,
        solid: bool,
        top_height: f32,
        velocity_xz: Vec2,
    ) {
        if x < self.width && z < self.height {
            let i = self.idx(x, z);
            self.solid_mask[i] = u8::from(solid);
            self.obstacle_height[i] = top_height;
            self.obstacle_velocity[i] = velocity_xz;
        }
    }

    /// Rasterize an axis-aligned solid or submerged rigid obstacle box in world space.
    #[allow(clippy::too_many_arguments)]
    pub fn rasterize_box_world(
        &mut self,
        grid: &ShallowWaterGrid,
        center_xz: Vec2,
        half_extents_xz: Vec2,
        top_height: f32,
        velocity_xz: Vec2,
        full_wall: bool,
    ) {
        let hx = half_extents_xz.x.max(0.0);
        let hz = half_extents_xz.y.max(0.0);
        for z in 0..self.height.min(grid.height) {
            for x in 0..self.width.min(grid.width) {
                let p = grid.cell_world_center(x, z);
                if (p.x - center_xz.x).abs() <= hx && (p.y - center_xz.y).abs() <= hz {
                    let i = self.idx(x, z);
                    if full_wall {
                        self.solid_mask[i] = 1;
                    }
                    self.obstacle_height[i] = self.obstacle_height[i].max(top_height);
                    self.obstacle_velocity[i] = velocity_xz;
                }
            }
        }
    }

    /// Rasterize a cylindrical pillar, rock, or moving buoy/hull obstacle in world space.
    pub fn rasterize_cylinder_world(
        &mut self,
        grid: &ShallowWaterGrid,
        center_xz: Vec2,
        radius: f32,
        top_height: f32,
        velocity_xz: Vec2,
        full_wall: bool,
    ) {
        let r_sq = radius.max(0.0) * radius.max(0.0);
        for z in 0..self.height.min(grid.height) {
            for x in 0..self.width.min(grid.width) {
                let p = grid.cell_world_center(x, z);
                if (p - center_xz).length_squared() <= r_sq {
                    let i = self.idx(x, z);
                    if full_wall {
                        self.solid_mask[i] = 1;
                    }
                    self.obstacle_height[i] = self.obstacle_height[i].max(top_height);
                    self.obstacle_velocity[i] = velocity_xz;
                }
            }
        }
    }
}

/// Coarse-to-fine nested shallow-water simulation domain boundary coupler.
///
/// Replaces FluidFlux's visual-only `MF_FluidStateBlend` / `BS_FluxRectBlend` border mask with
/// live two-way shallow-water boundary relaxation and downsampling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiDomainFluxBorder {
    /// Width of the sponge relaxation boundary band around the fine grid (cells, `>= 1`).
    pub border_cells: usize,
    /// Border blending curve hardness in `[0.0, 1.0]` (mirrors `MF_RectBlend` hardness).
    pub blending_hardness: f32,
    /// Active coupling edges `[-X, +X, -Z, +Z]` (mirrors FluidFlux `BS_FluxRectBlend`).
    pub edge_mask: [bool; 4],
    /// Sponge relaxation rate in `1/s` toward the coarse domain boundary state.
    pub relaxation_rate: f32,
}

impl Default for MultiDomainFluxBorder {
    fn default() -> Self {
        Self {
            border_cells: 3,
            blending_hardness: 0.75,
            edge_mask: [true, true, true, true],
            relaxation_rate: 18.0,
        }
    }
}

impl MultiDomainFluxBorder {
    /// Evaluate smooth sponge boundary weight in `[0.0, 1.0]` for cell `(x, z)` inside a grid
    /// of size `(width, height)` (`1.0` on enabled outer rim, `0.0` in interior).
    #[must_use]
    pub fn border_weight(&self, x: usize, z: usize, width: usize, height: usize) -> f32 {
        if self.border_cells == 0 || width < 2 || height < 2 {
            return 0.0;
        }
        let mut min_dist = usize::MAX;
        if self.edge_mask[0] {
            min_dist = min_dist.min(x);
        }
        if self.edge_mask[1] {
            min_dist = min_dist.min(width - 1 - x);
        }
        if self.edge_mask[2] {
            min_dist = min_dist.min(z);
        }
        if self.edge_mask[3] {
            min_dist = min_dist.min(height - 1 - z);
        }
        if min_dist >= self.border_cells {
            return 0.0;
        }
        let t = (1.0 - (min_dist as f32 / self.border_cells as f32)).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let exp = 1.5 - self.blending_hardness.clamp(0.0, 1.0);
        smooth.powf(exp).clamp(0.0, 1.0)
    }

    /// Interpolate surface elevation, flux, and foam from `coarse` into `fine`'s active border
    /// sponge band over `dt` seconds. Returns the count of coupled fine boundary cells.
    pub fn coarse_to_fine_relaxation(
        &self,
        coarse: &ShallowWaterGrid,
        fine: &mut ShallowWaterGrid,
        dt: f32,
    ) -> usize {
        if dt <= 0.0 || self.border_cells == 0 {
            return 0;
        }

        let rate_alpha = (1.0 - (-self.relaxation_rate.max(0.0) * dt).exp()).clamp(0.0, 1.0);
        let mut coupled = 0usize;

        for z in 0..fine.height {
            for x in 0..fine.width {
                if fine.is_cell_solid(x, z) {
                    continue;
                }
                let w = self.border_weight(x, z, fine.width, fine.height);
                if w <= 1e-5 {
                    continue;
                }

                let pos = fine.cell_world_center(x, z);
                let Some((coarse_elev, _, coarse_foam)) = coarse.sample_world(pos.x, pos.y) else {
                    continue;
                };
                let coarse_flux = coarse.sample_flux_world(pos.x, pos.y).unwrap_or(Vec2::ZERO);

                let i = fine.idx(x, z);
                let alpha = (w * rate_alpha).clamp(0.0, 1.0);
                let target_depth = (coarse_elev - fine.effective_bed_idx(i)).max(0.0);

                fine.water_depth[i] =
                    (fine.water_depth[i] + (target_depth - fine.water_depth[i]) * alpha).max(0.0);
                fine.flux_x[i] += (coarse_flux.x - fine.flux_x[i]) * alpha;
                fine.flux_z[i] += (coarse_flux.y - fine.flux_z[i]) * alpha;
                fine.foam[i] = (fine.foam[i] + (coarse_foam - fine.foam[i]) * alpha).clamp(0.0, 1.0);
                coupled += 1;
            }
        }

        coupled
    }

    /// Downsample interior fine-grid surface elevation, fluxes, and foam back into `coarse`
    /// (`blend in [0.0, 1.0]`). Returns the count of updated coarse cells.
    pub fn fine_to_coarse_downsample(
        &self,
        fine: &ShallowWaterGrid,
        coarse: &mut ShallowWaterGrid,
        blend: f32,
    ) -> usize {
        let blend = blend.clamp(0.0, 1.0);
        if blend <= 0.0 {
            return 0;
        }

        let count = coarse.width * coarse.height;
        let mut sum_elev = vec![0.0_f64; count];
        let mut sum_qx = vec![0.0_f64; count];
        let mut sum_qz = vec![0.0_f64; count];
        let mut sum_foam = vec![0.0_f64; count];
        let mut hits = vec![0usize; count];

        let use_interior_only =
            fine.width > self.border_cells * 2 && fine.height > self.border_cells * 2;

        for z in 0..fine.height {
            for x in 0..fine.width {
                if fine.is_cell_solid(x, z) {
                    continue;
                }
                if use_interior_only && self.border_weight(x, z, fine.width, fine.height) > 0.0 {
                    continue;
                }
                let pos = fine.cell_world_center(x, z);
                let cx_f = (pos.x - coarse.origin_xz.x) / coarse.cell_size;
                let cz_f = (pos.y - coarse.origin_xz.y) / coarse.cell_size;
                if cx_f < 0.0
                    || cz_f < 0.0
                    || cx_f >= coarse.width as f32
                    || cz_f >= coarse.height as f32
                {
                    continue;
                }
                let cx = (cx_f.floor() as usize).min(coarse.width - 1);
                let cz = (cz_f.floor() as usize).min(coarse.height - 1);
                if coarse.is_cell_solid(cx, cz) {
                    continue;
                }

                let fi = fine.idx(x, z);
                let ci = coarse.idx(cx, cz);
                sum_elev[ci] += f64::from(fine.effective_bed_idx(fi) + fine.water_depth[fi]);
                sum_qx[ci] += f64::from(fine.flux_x[fi]);
                sum_qz[ci] += f64::from(fine.flux_z[fi]);
                sum_foam[ci] += f64::from(fine.foam[fi]);
                hits[ci] += 1;
            }
        }

        let mut updated = 0usize;
        for ci in 0..count {
            let n = hits[ci];
            if n == 0 {
                continue;
            }
            let inv_n = 1.0 / n as f64;
            let avg_elev = (sum_elev[ci] * inv_n) as f32;
            let avg_qx = (sum_qx[ci] * inv_n) as f32;
            let avg_qz = (sum_qz[ci] * inv_n) as f32;
            let avg_foam = (sum_foam[ci] * inv_n) as f32;

            let target_d = (avg_elev - coarse.effective_bed_idx(ci)).max(0.0);
            coarse.water_depth[ci] =
                (coarse.water_depth[ci] + (target_d - coarse.water_depth[ci]) * blend).max(0.0);
            coarse.flux_x[ci] += (avg_qx - coarse.flux_x[ci]) * blend;
            coarse.flux_z[ci] += (avg_qz - coarse.flux_z[ci]) * blend;
            coarse.foam[ci] = (coarse.foam[ci] + (avg_foam - coarse.foam[ci]) * blend).clamp(0.0, 1.0);
            updated += 1;
        }
        updated
    }

    /// Seamlessly sample surface `(elevation, normal, foam)` across nested `coarse` and `fine`
    /// domains with C1 border blending (`MF_FluidStateBlend`).
    #[must_use]
    pub fn sample_blended_surface(
        &self,
        coarse: &ShallowWaterGrid,
        fine: &ShallowWaterGrid,
        world_x: f32,
        world_z: f32,
    ) -> Option<(f32, Vec3, f32)> {
        let fine_s = fine.sample_world(world_x, world_z);
        let coarse_s = coarse.sample_world(world_x, world_z);
        match (fine_s, coarse_s) {
            (Some((fe, fnm, ff)), Some((ce, cnm, cf))) => {
                let fx = (world_x - fine.origin_xz.x) / fine.cell_size;
                let fz = (world_z - fine.origin_xz.y) / fine.cell_size;
                let border_m = (self.border_cells as f32 * fine.cell_size).max(1e-4);

                let mut min_dist_m = f32::MAX;
                if self.edge_mask[0] {
                    min_dist_m = min_dist_m.min(fx * fine.cell_size);
                }
                if self.edge_mask[1] {
                    min_dist_m = min_dist_m.min(((fine.width - 1) as f32 - fx) * fine.cell_size);
                }
                if self.edge_mask[2] {
                    min_dist_m = min_dist_m.min(fz * fine.cell_size);
                }
                if self.edge_mask[3] {
                    min_dist_m = min_dist_m.min(((fine.height - 1) as f32 - fz) * fine.cell_size);
                }

                let t = (1.0 - min_dist_m / border_m).clamp(0.0, 1.0);
                let w_coarse = t * t * (3.0 - 2.0 * t);
                let elev = fe + (ce - fe) * w_coarse;
                let norm = fnm.lerp(cnm, w_coarse).normalize_or_zero();
                let norm = if norm.length_squared() > 1e-6 { norm } else { Vec3::Y };
                let foam = (ff + (cf - ff) * w_coarse).clamp(0.0, 1.0);
                Some((elev, norm, foam))
            }
            (Some(f), None) => Some(f),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
}

// ============================================================================
// 4. Jerlov Water Optics (Beer-Lambert + Petzold g=0.924 + Schlick Fresnel)
// ============================================================================

/// Standard Jerlov optical water classifications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JerlovWaterType {
    /// Open-ocean clear blue water (Jerlov Type I).
    OceanicI,
    /// Clear coastal water (Jerlov Type 1C).
    Coastal1C,
    /// Moderate coastal green-teal water (Jerlov Type 3C).
    Coastal3C,
    /// Turbid nearshore water (Jerlov Type 5C).
    Coastal5C,
}

/// GPU-ready uniform block for [`JerlovWaterOptics`] (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuWaterOpticsUniforms {
    /// `[absorption_r, absorption_g, absorption_b, petzold_g]`
    pub absorption_g: [f32; 4],
    /// `[scattering_r, scattering_g, scattering_b, fresnel_f0]`
    pub scattering_f0: [f32; 4],
    /// `[deep_color_r, deep_color_g, deep_color_b, foam_albedo]`
    pub deep_color_foam: [f32; 4],
}

/// Physically-based Jerlov RGB Beer-Lambert extinction + Petzold (`g = 0.924`) scattering
/// + Schlick Fresnel reflectance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JerlovWaterOptics {
    /// RGB absorption coefficients `σ_a` in `m^-1`.
    pub absorption: Vec3,
    /// RGB scattering coefficients `σ_s` in `m^-1`.
    pub scattering: Vec3,
    /// Henyey-Greenstein / Petzold phase asymmetry `g` (default `0.924`).
    pub petzold_g: f32,
    /// Fresnel reflectance at normal incidence (`0.02037` for IOR `1.333`).
    pub fresnel_f0: f32,
    /// Deep-water asymptotic scatter color.
    pub deep_scatter_color: Vec3,
}

impl Default for JerlovWaterOptics {
    fn default() -> Self {
        Self::from_jerlov_type(JerlovWaterType::Coastal1C)
    }
}

impl JerlovWaterOptics {
    /// Construct physically-based optical coefficients for a Jerlov water classification.
    #[must_use]
    pub fn from_jerlov_type(kind: JerlovWaterType) -> Self {
        match kind {
            JerlovWaterType::OceanicI => Self {
                absorption: Vec3::new(0.065, 0.020, 0.010),
                scattering: Vec3::new(0.005, 0.009, 0.018),
                petzold_g: PETZOLD_ASYMMETRY_G,
                fresnel_f0: WATER_F0,
                deep_scatter_color: Vec3::new(0.012, 0.065, 0.145),
            },
            JerlovWaterType::Coastal1C => Self {
                absorption: Vec3::new(0.35, 0.095, 0.055),
                scattering: Vec3::new(0.025, 0.042, 0.052),
                petzold_g: PETZOLD_ASYMMETRY_G,
                fresnel_f0: WATER_F0,
                deep_scatter_color: Vec3::new(0.018, 0.115, 0.165),
            },
            JerlovWaterType::Coastal3C => Self {
                absorption: Vec3::new(0.52, 0.19, 0.14),
                scattering: Vec3::new(0.055, 0.082, 0.088),
                petzold_g: PETZOLD_ASYMMETRY_G,
                fresnel_f0: WATER_F0,
                deep_scatter_color: Vec3::new(0.032, 0.145, 0.135),
            },
            JerlovWaterType::Coastal5C => Self {
                absorption: Vec3::new(0.78, 0.36, 0.30),
                scattering: Vec3::new(0.11, 0.145, 0.15),
                petzold_g: PETZOLD_ASYMMETRY_G,
                fresnel_f0: WATER_F0,
                deep_scatter_color: Vec3::new(0.065, 0.155, 0.115),
            },
        }
    }

    /// Interpolate smoothly across Jerlov turbidity `t in [0.0, 1.0]`
    /// (`0.0 = OceanicI`, `0.33 = Coastal1C`, `0.66 = Coastal3C`, `1.0 = Coastal5C`).
    #[must_use]
    pub fn from_turbidity(turbidity: f32) -> Self {
        let t = turbidity.clamp(0.0, 1.0) * 3.0;
        let (a, b, frac) = if t <= 1.0 {
            (
                Self::from_jerlov_type(JerlovWaterType::OceanicI),
                Self::from_jerlov_type(JerlovWaterType::Coastal1C),
                t,
            )
        } else if t <= 2.0 {
            (
                Self::from_jerlov_type(JerlovWaterType::Coastal1C),
                Self::from_jerlov_type(JerlovWaterType::Coastal3C),
                t - 1.0,
            )
        } else {
            (
                Self::from_jerlov_type(JerlovWaterType::Coastal3C),
                Self::from_jerlov_type(JerlovWaterType::Coastal5C),
                t - 2.0,
            )
        };
        Self {
            absorption: a.absorption.lerp(b.absorption, frac),
            scattering: a.scattering.lerp(b.scattering, frac),
            petzold_g: PETZOLD_ASYMMETRY_G,
            fresnel_f0: WATER_F0,
            deep_scatter_color: a.deep_scatter_color.lerp(b.deep_scatter_color, frac),
        }
    }

    /// Total RGB extinction coefficient `σ_t = σ_a + σ_s` (`m^-1`).
    #[must_use]
    pub fn extinction(&self) -> Vec3 {
        self.absorption + self.scattering
    }

    /// Beer-Lambert RGB transmittance `T(d) = exp(-σ_t * d)` over optical path `depth_m >= 0`.
    #[must_use]
    pub fn transmittance(&self, depth_m: f32) -> Vec3 {
        let d = depth_m.max(0.0);
        let ext = self.extinction();
        Vec3::new((-ext.x * d).exp(), (-ext.y * d).exp(), (-ext.z * d).exp())
    }

    /// Henyey-Greenstein / Petzold phase function `P(cos_theta, g)`.
    #[must_use]
    pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
        let g = g.clamp(-0.99, 0.99);
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * cos_theta.clamp(-1.0, 1.0)).max(1e-5);
        (1.0 - g2) / (4.0 * PI * denom * denom.sqrt())
    }

    /// Schlick Fresnel reflectance `F(cos_theta)` in `[f0, 1.0]`.
    #[must_use]
    pub fn fresnel_schlick(&self, cos_theta: f32) -> f32 {
        let c = (1.0 - cos_theta.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let c2 = c * c;
        self.fresnel_f0 + (1.0 - self.fresnel_f0) * c2 * c2 * c
    }

    /// Evaluate linear-RGB shaded water color combining Beer-Lambert transmission, Petzold
    /// forward in-scattering, Schlick Fresnel sky reflection, and foam blend.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn shade_water(
        &self,
        view_dir: Vec3,
        normal: Vec3,
        sun_dir: Vec3,
        depth_m: f32,
        sky_color: Vec3,
        sun_color: Vec3,
        seabed_color: Vec3,
        foam: f32,
    ) -> Vec3 {
        let v = view_dir.normalize_or_zero();
        let n = normal.normalize_or_zero();
        let l = sun_dir.normalize_or_zero();

        let n_dot_v = n.dot(v).clamp(0.0, 1.0);
        let fresnel = self.fresnel_schlick(n_dot_v);
        let transmittance = self.transmittance(depth_m);

        // Single-scatter subsurface glow using Petzold forward phase function
        let phase = Self::henyey_greenstein((-v).dot(l), self.petzold_g).min(4.0);
        let in_scatter = self.deep_scatter_color * (Vec3::ONE - transmittance)
            + self.scattering * sun_color * (phase * 0.15) * (Vec3::ONE - transmittance);

        let refracted = seabed_color * transmittance + in_scatter;
        let water_rgb = refracted.lerp(sky_color, fresnel);
        let foam_rgb = Vec3::splat(0.92) * (0.35 + 0.65 * n.dot(l).clamp(0.0, 1.0));
        water_rgb.lerp(foam_rgb, foam.clamp(0.0, 1.0))
    }

    /// Pack optics into GPU uniform layout matching [`UNIVERSAL_WATER_WGSL`].
    #[must_use]
    pub fn to_gpu_uniforms(&self) -> GpuWaterOpticsUniforms {
        GpuWaterOpticsUniforms {
            absorption_g: [self.absorption.x, self.absorption.y, self.absorption.z, self.petzold_g],
            scattering_f0: [self.scattering.x, self.scattering.y, self.scattering.z, self.fresnel_f0],
            deep_color_foam: [
                self.deep_scatter_color.x,
                self.deep_scatter_color.y,
                self.deep_scatter_color.z,
                0.92,
            ],
        }
    }

    /// Schlick's fast rational approximation to the Henyey-Greenstein phase function
    /// (matches FluidFlux `MF_FogScatteringVolume` HLSL).
    #[must_use]
    pub fn schlick_henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
        let gc = g.clamp(-0.99, 0.99);
        let k = 1.55 * gc - 0.55 * gc * gc * gc;
        let f = (1.0 + k * cos_theta.clamp(-1.0, 1.0)).max(1e-4);
        (1.0 - k * k) / (4.0 * PI * f * f)
    }
}

// ============================================================================
// 4B. Underwater Waterline Meniscus & Chromatic Caustics (CPU + WGSL)
// ============================================================================

/// Configuration for half-submerged camera waterline meniscus and chromatic seabed caustics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnderwaterMeniscusConfig {
    /// Reference water level Y in meters (used when sampling flat waterline fallback).
    pub water_level: f32,
    /// Half-thickness of the air/water camera crossing meniscus band in meters (`> 0.002`).
    pub meniscus_thickness_m: f32,
    /// Screen-space UV refraction offset amplitude across the meniscus band.
    pub meniscus_refraction: f32,
    /// Total-internal-reflection dark rim strength along the meniscus (`[0.0, 0.95]`).
    pub meniscus_darkening: f32,
    /// Underwater/meniscus RGB chromatic aberration dispersion scale.
    pub chromatic_aberration: f32,
    /// Spatial caustic pattern frequency in cycles per meter.
    pub caustics_scale: f32,
    /// Caustic wave phase animation speed multiplier.
    pub caustics_speed: f32,
    /// Peak caustic radiance multiplier on submerged seabed surfaces.
    pub caustics_intensity: f32,
    /// RGB chromatic UV separation strength for refracted caustics.
    pub caustics_dispersion: f32,
    /// Exponential caustic contrast attenuation rate with depth (`1/m`).
    pub caustics_depth_falloff: f32,
    /// Caustic shadow attenuation factor under surface whitecap/shoreline foam (`[0.0, 1.0]`).
    pub foam_shadow_strength: f32,
}

impl Default for UnderwaterMeniscusConfig {
    fn default() -> Self {
        Self {
            water_level: 0.0,
            meniscus_thickness_m: 0.035,
            meniscus_refraction: 0.045,
            meniscus_darkening: 0.42,
            chromatic_aberration: 0.012,
            caustics_scale: 0.45,
            caustics_speed: 1.15,
            caustics_intensity: 1.35,
            caustics_dispersion: 0.065,
            caustics_depth_falloff: 0.14,
            foam_shadow_strength: 0.75,
        }
    }
}

/// GPU-ready uniform block for [`UnderwaterMeniscusAndCaustics`] (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeniscusCausticsUniforms {
    /// `[water_level, meniscus_thickness_m, meniscus_refraction, meniscus_darkening]`
    pub meniscus_params: [f32; 4],
    /// `[chromatic_aberration, caustics_scale, caustics_speed, caustics_intensity]`
    pub aberration_caustics: [f32; 4],
    /// `[caustics_dispersion, caustics_depth_falloff, foam_shadow_strength, _pad]`
    pub dispersion_falloff_foam: [f32; 4],
}

/// Evaluated half-submerged camera waterline meniscus sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeniscusSample {
    /// Signed vertical distance above the local water surface in meters (`< 0.0` = underwater).
    pub signed_distance_m: f32,
    /// Smooth submersion blend in `[0.0, 1.0]` (`0.0` = air, `0.5` = crossing, `1.0` = submerged).
    pub underwater_mask: f32,
    /// Gaussian meniscus band intensity peaking at `1.0` on the air/water crossing line.
    pub meniscus_band: f32,
    /// Screen-space UV refraction offset induced by meniscus curvature.
    pub refraction_uv_offset: Vec2,
    /// Per-channel `(R, G, B)` chromatic aberration UV scale multipliers.
    pub aberration_rgb_uv_scale: Vec3,
    /// Beer-Lambert RGB transmittance over the underwater camera ray distance.
    pub transmittance_rgb: Vec3,
    /// Multiplicative dark TIR rim tint along the meniscus band.
    pub edge_tint: Vec3,
}

/// Evaluated chromatic seabed caustic sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CausticsSample {
    /// Linear RGB chromatic caustic radiance multiplier.
    pub rgb: Vec3,
    /// Mean caustic intensity `(R + G + B) / 3`.
    pub intensity: f32,
    /// Refracted caustic pattern UV coordinates on the water surface plane.
    pub projected_uv: Vec2,
    /// Foam-shadow transmission factor in `[0.0, 1.0]`.
    pub foam_attenuation: f32,
}

/// Half-submerged camera waterline meniscus + chromatic caustic projection evaluator with
/// 1:1 CPU and WGSL (`UNIVERSAL_WATER_WGSL`) parity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnderwaterMeniscusAndCaustics {
    /// Meniscus and caustic parameters.
    pub config: UnderwaterMeniscusConfig,
    /// Jerlov optical absorption/scattering properties.
    pub optics: JerlovWaterOptics,
}

impl UnderwaterMeniscusAndCaustics {
    /// Create an evaluator with custom meniscus/caustic settings and Jerlov water optics.
    #[must_use]
    pub fn new(config: UnderwaterMeniscusConfig, optics: JerlovWaterOptics) -> Self {
        Self { config, optics }
    }

    #[must_use]
    fn caustic_interference_lobe(uv: Vec2, t: f32) -> f32 {
        let ax = uv.x * TAU + t * 1.35 + (uv.y * 4.1 - t * 0.9).sin();
        let ay = uv.y * TAU - t * 1.15 + (uv.x * 3.7 + t * 0.8).cos();
        let bx = (uv.x * 0.866 - uv.y * 0.5) * 9.424_778 - t * 1.7;
        let by = (uv.x * 0.5 + uv.y * 0.866) * 9.424_778 + t * 1.45;
        let w1 = 1.0 - (ax.sin() + ay.cos()).abs() * 0.5;
        let w2 = 1.0 - (bx.cos() + by.sin()).abs() * 0.5;
        let c = (0.55 * w1 + 0.45 * w2).clamp(0.0, 1.0);
        c * c * c
    }

    /// Evaluate half-submerged camera waterline meniscus mask, UV refraction, chromatic
    /// aberration scale, and Beer-Lambert transmittance (matches `eval_waterline_meniscus` in WGSL).
    #[must_use]
    pub fn evaluate_meniscus(
        &self,
        pixel_world_y: f32,
        water_height_at_pixel: f32,
        view_distance_m: f32,
        screen_uv: Vec2,
    ) -> MeniscusSample {
        let signed_distance_m = pixel_world_y - water_height_at_pixel;
        let thick = self.config.meniscus_thickness_m.max(0.002);
        let u = signed_distance_m / thick;
        let meniscus_band = (-(u * u)).exp();
        let t = ((-u) * 0.5 + 0.5).clamp(0.0, 1.0);
        let underwater_mask = t * t * (3.0 - 2.0 * t);

        let refract_scale = self.config.meniscus_refraction;
        let radial_x = screen_uv.x - 0.5;
        let refraction_uv_offset = Vec2::new(
            radial_x * meniscus_band * refract_scale * 0.35,
            -u * meniscus_band * refract_scale,
        );

        let aber =
            self.config.chromatic_aberration * (underwater_mask * 0.6 + meniscus_band * 0.8);
        let aberration_rgb_uv_scale = Vec3::new(1.0 + aber, 1.0, (1.0 - aber).max(0.0));
        let transmittance_rgb = self
            .optics
            .transmittance(view_distance_m.max(0.0) * underwater_mask);
        let dark = self.config.meniscus_darkening.clamp(0.0, 0.95);
        let edge_tint = Vec3::splat(1.0 - meniscus_band * dark);

        MeniscusSample {
            signed_distance_m,
            underwater_mask,
            meniscus_band,
            refraction_uv_offset,
            aberration_rgb_uv_scale,
            transmittance_rgb,
            edge_tint,
        }
    }

    /// Evaluate refracted chromatic RGB caustics at a seabed world coordinate
    /// (matches `eval_chromatic_caustics` in WGSL).
    #[must_use]
    pub fn evaluate_caustics(
        &self,
        bed_world_pos: Vec3,
        water_height: f32,
        water_normal: Vec3,
        sun_dir: Vec3,
        foam: f32,
        time: f32,
    ) -> CausticsSample {
        let depth = (water_height - bed_world_pos.y).max(0.0);
        if depth <= 1e-4 {
            return CausticsSample {
                rgb: Vec3::ZERO,
                intensity: 0.0,
                projected_uv: Vec2::ZERO,
                foam_attenuation: 1.0,
            };
        }

        let n = water_normal.normalize_or_zero();
        let n = if n.length_squared() > 1e-6 { n } else { Vec3::Y };
        let l = sun_dir.normalize_or_zero();
        let l = if l.length_squared() > 1e-6 { l } else { Vec3::Y };

        let incident = -l;
        let eta = 1.0 / WATER_IOR;
        let cos_i = (-incident).dot(n).clamp(0.0, 1.0);
        let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
        let refracted = if k >= 0.0 {
            (eta * incident + (eta * cos_i - k.sqrt()) * n).normalize_or_zero()
        } else {
            Vec3::NEG_Y
        };

        let t_hit = depth / refracted.y.abs().max(0.20);
        let proj_xz = Vec2::new(
            bed_world_pos.x - refracted.x * t_hit,
            bed_world_pos.z - refracted.z * t_hit,
        );
        let uv = proj_xz * self.config.caustics_scale.max(0.01);
        let t_anim = time * self.config.caustics_speed;

        let refr_xz = Vec2::new(refracted.x, refracted.z);
        let disp_dir = if refr_xz.length_squared() > 1e-6 {
            refr_xz.normalize()
        } else {
            Vec2::X
        };
        let disp = disp_dir * self.config.caustics_dispersion * (1.0 + depth * 0.25);

        let r = Self::caustic_interference_lobe(uv + disp, t_anim);
        let g = Self::caustic_interference_lobe(uv, t_anim);
        let b = Self::caustic_interference_lobe(uv - disp, t_anim);

        let wet_fade = (depth / 0.08).clamp(0.0, 1.0);
        let depth_falloff = (-self.config.caustics_depth_falloff.max(0.0) * depth).exp();
        let foam_attenuation =
            (1.0 - foam.clamp(0.0, 1.0) * self.config.foam_shadow_strength.clamp(0.0, 1.0))
                .clamp(0.0, 1.0);
        let trans = self.optics.transmittance(depth);
        let gain = self.config.caustics_intensity.max(0.0)
            * wet_fade
            * depth_falloff
            * foam_attenuation;
        let rgb = Vec3::new(r, g, b) * trans * gain;
        let intensity = (rgb.x + rgb.y + rgb.z) / 3.0;

        CausticsSample {
            rgb,
            intensity,
            projected_uv: uv,
            foam_attenuation,
        }
    }

    /// Apply Beer-Lambert absorption, Schlick-HG forward in-scattering, and waterline meniscus
    /// darkening to a linear-RGB background scene sample (matches `apply_underwater_meniscus_post`).
    #[must_use]
    pub fn apply_underwater_post_rgb(
        &self,
        scene_rgb: Vec3,
        meniscus: &MeniscusSample,
        sun_cos_theta: f32,
        sun_color: Vec3,
    ) -> Vec3 {
        let trans = meniscus.transmittance_rgb;
        let phase =
            JerlovWaterOptics::schlick_henyey_greenstein(sun_cos_theta, self.optics.petzold_g);
        let in_scatter = (self.optics.deep_scatter_color
            + self.optics.scattering * sun_color * (phase * 0.15))
            * (Vec3::ONE - trans);
        let submerged_rgb = scene_rgb * trans + in_scatter;
        let blended = scene_rgb.lerp(submerged_rgb, meniscus.underwater_mask);
        blended * meniscus.edge_tint
    }

    /// Pack meniscus & caustics parameters into GPU uniform layout matching [`UNIVERSAL_WATER_WGSL`].
    #[must_use]
    pub fn to_gpu_uniforms(&self) -> GpuMeniscusCausticsUniforms {
        GpuMeniscusCausticsUniforms {
            meniscus_params: [
                self.config.water_level,
                self.config.meniscus_thickness_m,
                self.config.meniscus_refraction,
                self.config.meniscus_darkening,
            ],
            aberration_caustics: [
                self.config.chromatic_aberration,
                self.config.caustics_scale,
                self.config.caustics_speed,
                self.config.caustics_intensity,
            ],
            dispersion_falloff_foam: [
                self.config.caustics_dispersion,
                self.config.caustics_depth_falloff,
                self.config.foam_shadow_strength,
                0.0,
            ],
        }
    }

    /// Export meniscus and caustic parameters as live `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "water.meniscus_thickness".to_owned(),
                intent: "Half-submerged camera waterline meniscus band thickness".to_owned(),
                unit: "m".to_owned(),
                min: 0.005,
                max: 0.25,
                default_value: f64::from(self.config.meniscus_thickness_m),
            },
            FeelSpecKnob {
                key: "water.chromatic_aberration".to_owned(),
                intent: "Underwater and meniscus spectral UV dispersion".to_owned(),
                unit: "ratio".to_owned(),
                min: 0.0,
                max: 0.08,
                default_value: f64::from(self.config.chromatic_aberration),
            },
            FeelSpecKnob {
                key: "water.caustics_intensity".to_owned(),
                intent: "Chromatic seabed caustic irradiance gain".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 4.0,
                default_value: f64::from(self.config.caustics_intensity),
            },
            FeelSpecKnob {
                key: "water.caustics_dispersion".to_owned(),
                intent: "RGB chromatic separation across refracted caustics".to_owned(),
                unit: "ratio".to_owned(),
                min: 0.0,
                max: 0.25,
                default_value: f64::from(self.config.caustics_dispersion),
            },
        ]
    }
}

// ============================================================================
// 5. Multi-Probe BuoyancySolver (Rigid Bodies / Surfboards / Boats)
// ============================================================================

/// A single buoyancy probe attached to a rigid body in local coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuoyancyProbe {
    /// Local offset from the body's center of mass (meters).
    pub local_offset: Vec3,
    /// Displaced water volume when fully submerged (`m^3`).
    pub volume: f32,
    /// Vertical half-height / radius over which submersion ramps smoothly from `0` to `1` (meters).
    pub radius: f32,
}

/// Kinematic & inertial state of a floating rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuoyancyBodyState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub inertia_diag: Vec3,
}

impl Default for BuoyancyBodyState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 80.0,
            inertia_diag: Vec3::new(15.0, 12.0, 20.0),
        }
    }
}

/// Output forces, torques, and submersion telemetry from [`BuoyancySolver::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BuoyancyResult {
    /// Upward Archimedes buoyancy force (N).
    pub buoyancy_force: Vec3,
    /// Hydrodynamic linear drag force (N).
    pub drag_force: Vec3,
    /// Combined fluid force (`buoyancy_force + drag_force`) (N).
    pub total_force: Vec3,
    /// Combined world-space buoyancy + hydrodynamic drag torque (N·m).
    pub total_torque: Vec3,
    /// Average submerged fraction across all probes in `[0.0, 1.0]`.
    pub submerged_fraction: f32,
    /// Number of probes currently below the water surface.
    pub submerged_probes: usize,
}

/// Multi-probe rigid-body / surfboard / boat buoyancy integrator against
/// [`OceanWaveField`] + optional [`ShallowWaterGrid`] + optional [`WaterImpactField`].
#[derive(Clone, Debug, PartialEq)]
pub struct BuoyancySolver {
    /// Fluid density in `kg/m^3` (default `1025.0` seawater).
    pub water_density: f32,
    /// Gravitational acceleration in `m/s^2` (default `9.81`).
    pub gravity: f32,
    /// Linear hydrodynamic drag coefficient (`N·s/m` per unit submerged volume).
    pub linear_drag: f32,
    /// Angular hydrodynamic damping coefficient.
    pub angular_drag: f32,
    /// Local-space buoyancy probes distributed across the hull or board.
    pub probes: Vec<BuoyancyProbe>,
}

impl Default for BuoyancySolver {
    fn default() -> Self {
        Self::surfboard()
    }
}

impl BuoyancySolver {
    /// 4-probe surfboard preset (nose, tail, left rail, right rail).
    #[must_use]
    pub fn surfboard() -> Self {
        Self {
            water_density: 1025.0,
            gravity: 9.81,
            linear_drag: 2.8,
            angular_drag: 1.6,
            probes: vec![
                BuoyancyProbe { local_offset: Vec3::new(0.0, 0.0, 0.95), volume: 0.045, radius: 0.12 },
                BuoyancyProbe { local_offset: Vec3::new(0.0, 0.0, -0.95), volume: 0.045, radius: 0.12 },
                BuoyancyProbe { local_offset: Vec3::new(-0.28, 0.0, 0.0), volume: 0.045, radius: 0.12 },
                BuoyancyProbe { local_offset: Vec3::new(0.28, 0.0, 0.0), volume: 0.045, radius: 0.12 },
            ],
        }
    }

    /// 6-probe boat hull preset (bow, stern, port/starboard midships & aft).
    #[must_use]
    pub fn boat_hull(length: f32, beam: f32, total_volume: f32) -> Self {
        let hl = length.max(0.5) * 0.42;
        let hb = beam.max(0.3) * 0.42;
        let probe_vol = total_volume.max(0.01) / 6.0;
        let radius = (beam * 0.25).clamp(0.15, 1.0);
        Self {
            water_density: 1025.0,
            gravity: 9.81,
            linear_drag: 3.2,
            angular_drag: 2.2,
            probes: vec![
                BuoyancyProbe { local_offset: Vec3::new(0.0, 0.0, hl), volume: probe_vol, radius },
                BuoyancyProbe { local_offset: Vec3::new(0.0, 0.0, -hl), volume: probe_vol, radius },
                BuoyancyProbe { local_offset: Vec3::new(-hb, 0.0, hl * 0.35), volume: probe_vol, radius },
                BuoyancyProbe { local_offset: Vec3::new(hb, 0.0, hl * 0.35), volume: probe_vol, radius },
                BuoyancyProbe { local_offset: Vec3::new(-hb, 0.0, -hl * 0.35), volume: probe_vol, radius },
                BuoyancyProbe { local_offset: Vec3::new(hb, 0.0, -hl * 0.35), volume: probe_vol, radius },
            ],
        }
    }

    /// Evaluate buoyancy and hydrodynamic drag forces & torques at the current state.
    #[must_use]
    pub fn evaluate(
        &self,
        body: &BuoyancyBodyState,
        ocean: &OceanWaveField,
        shallow: Option<&ShallowWaterGrid>,
        impacts: Option<&WaterImpactField>,
        time: f32,
    ) -> BuoyancyResult {
        if self.probes.is_empty() {
            return BuoyancyResult::default();
        }

        let mut buoyancy_force = Vec3::ZERO;
        let mut drag_force = Vec3::ZERO;
        let mut total_torque = Vec3::ZERO;
        let mut submerged_sum = 0.0_f32;
        let mut submerged_probes = 0usize;

        for probe in &self.probes {
            let world_offset = body.rotation * probe.local_offset;
            let world_pos = body.position + world_offset;

            let ocean_sample = match impacts {
                Some(imp) => ocean.sample_surface_with_impacts(world_pos.x, world_pos.z, time, imp),
                None => ocean.sample_surface(world_pos.x, world_pos.z, time),
            };

            let (surface_height, surface_vel) = match shallow.and_then(|g| g.sample_world(world_pos.x, world_pos.z)) {
                Some((shallow_h, _, _)) => (ocean_sample.height.max(shallow_h), ocean_sample.orbital_velocity),
                None => (ocean_sample.height, ocean_sample.orbital_velocity),
            };

            let r = probe.radius.max(0.01);
            let depth = surface_height - world_pos.y;
            let h_sub = (depth + r).clamp(0.0, 2.0 * r);
            let submersion = if h_sub <= 0.0 {
                0.0
            } else if h_sub >= 2.0 * r {
                1.0
            } else {
                (h_sub * h_sub * (3.0 * r - h_sub) / (4.0 * r * r * r)).clamp(0.0, 1.0)
            };

            if submersion > 0.0 {
                submerged_probes += 1;
                submerged_sum += submersion;

                let displaced_mass = self.water_density * probe.volume * submersion;
                let f_buoy = Vec3::Y * (displaced_mass * self.gravity);

                // Point velocity relative to local wave orbital velocity
                let point_vel = body.linear_velocity + body.angular_velocity.cross(world_offset);
                let rel_vel = point_vel - surface_vel;
                let f_drag = -rel_vel * (self.linear_drag * displaced_mass);

                let f_probe = f_buoy + f_drag;
                buoyancy_force += f_buoy;
                drag_force += f_drag;
                total_torque += world_offset.cross(f_probe);
            }
        }

        let submerged_fraction = submerged_sum / self.probes.len() as f32;
        if submerged_fraction > 0.0 {
            total_torque -= body.angular_velocity * (self.angular_drag * submerged_fraction * body.mass);
        }

        BuoyancyResult {
            buoyancy_force,
            drag_force,
            total_force: buoyancy_force + drag_force,
            total_torque,
            submerged_fraction,
            submerged_probes,
        }
    }

    /// Integrate `body` forward by `dt` seconds under gravity + buoyancy + hydrodynamic drag.
    pub fn step_body(
        &self,
        body: &mut BuoyancyBodyState,
        ocean: &OceanWaveField,
        shallow: Option<&ShallowWaterGrid>,
        impacts: Option<&WaterImpactField>,
        time: f32,
        dt: f32,
    ) -> BuoyancyResult {
        let res = self.evaluate(body, ocean, shallow, impacts, time);
        if dt <= 0.0 || body.mass <= 1e-6 {
            return res;
        }

        let gravity_force = Vec3::new(0.0, -body.mass * self.gravity, 0.0);
        let accel = (res.total_force + gravity_force) / body.mass;
        body.linear_velocity += accel * dt;
        body.position += body.linear_velocity * dt;

        // Apply angular acceleration in body local space
        let inv_rot = body.rotation.conjugate();
        let local_torque = inv_rot * res.total_torque;
        let local_ang_accel = Vec3::new(
            local_torque.x / body.inertia_diag.x.max(1e-4),
            local_torque.y / body.inertia_diag.y.max(1e-4),
            local_torque.z / body.inertia_diag.z.max(1e-4),
        );
        body.angular_velocity += (body.rotation * local_ang_accel) * dt;

        let omega_len = body.angular_velocity.length();
        if omega_len > 1e-6 {
            let axis = body.angular_velocity / omega_len;
            body.rotation = (Quat::from_axis_angle(axis, omega_len * dt) * body.rotation).normalize();
        }

        res
    }

    /// Evaluate multi-pontoon spherical-cap buoyancy & drag against any unified [`crate::surface::SampleFluidSurface`].
    #[must_use]
    pub fn evaluate_on_surface<S: crate::surface::SampleFluidSurface + ?Sized>(
        &self,
        body: &BuoyancyBodyState,
        surface: &S,
        time: f32,
    ) -> BuoyancyResult {
        if self.probes.is_empty() {
            return BuoyancyResult::default();
        }

        let mut buoyancy_force = Vec3::ZERO;
        let mut drag_force = Vec3::ZERO;
        let mut total_torque = Vec3::ZERO;
        let mut submerged_sum = 0.0_f32;
        let mut submerged_probes = 0usize;

        for probe in &self.probes {
            let world_offset = body.rotation * probe.local_offset;
            let world_pos = body.position + world_offset;
            let sample = surface.sample_fluid_surface([world_pos.x, world_pos.y, world_pos.z], time);

            let r = probe.radius.max(0.01);
            let h_sub = (sample.height - (world_pos.y - r)).clamp(0.0, 2.0 * r);
            let submersion = if h_sub <= 0.0 {
                0.0
            } else if h_sub >= 2.0 * r {
                1.0
            } else {
                (h_sub * h_sub * (3.0 * r - h_sub) / (4.0 * r * r * r)).clamp(0.0, 1.0)
            };

            if submersion > 0.0 {
                submerged_probes += 1;
                submerged_sum += submersion;

                let displaced_mass = self.water_density * probe.volume * submersion;
                let f_buoy = Vec3::Y * (displaced_mass * self.gravity);

                let point_vel = body.linear_velocity + body.angular_velocity.cross(world_offset);
                let flow_vel = Vec3::from_array(sample.flow_velocity);
                let rel_vel = point_vel - flow_vel;
                let f_drag = -rel_vel * (self.linear_drag * displaced_mass);

                let f_probe = f_buoy + f_drag;
                buoyancy_force += f_buoy;
                drag_force += f_drag;
                total_torque += world_offset.cross(f_probe);
            }
        }

        let submerged_fraction = submerged_sum / self.probes.len() as f32;
        if submerged_fraction > 0.0 {
            total_torque -= body.angular_velocity * (self.angular_drag * submerged_fraction * body.mass);
        }

        BuoyancyResult {
            buoyancy_force,
            drag_force,
            total_force: buoyancy_force + drag_force,
            total_torque,
            submerged_fraction,
            submerged_probes,
        }
    }

    /// Integrate `body` forward by `dt` seconds against any [`crate::surface::SampleFluidSurface`].
    pub fn step_body_on_surface<S: crate::surface::SampleFluidSurface + ?Sized>(
        &self,
        body: &mut BuoyancyBodyState,
        surface: &S,
        time: f32,
        dt: f32,
    ) -> BuoyancyResult {
        let res = self.evaluate_on_surface(body, surface, time);
        if dt <= 0.0 || body.mass <= 1e-6 {
            return res;
        }

        let gravity_force = Vec3::new(0.0, -body.mass * self.gravity, 0.0);
        let accel = (res.total_force + gravity_force) / body.mass;
        body.linear_velocity += accel * dt;
        body.position += body.linear_velocity * dt;

        let inv_rot = body.rotation.conjugate();
        let local_torque = inv_rot * res.total_torque;
        let local_ang_accel = Vec3::new(
            local_torque.x / body.inertia_diag.x.max(1e-4),
            local_torque.y / body.inertia_diag.y.max(1e-4),
            local_torque.z / body.inertia_diag.z.max(1e-4),
        );
        body.angular_velocity += (body.rotation * local_ang_accel) * dt;

        let omega_len = body.angular_velocity.length();
        if omega_len > 1e-6 {
            let axis = body.angular_velocity / omega_len;
            body.rotation = (Quat::from_axis_angle(axis, omega_len * dt) * body.rotation).normalize();
        }

        res
    }
}

// ============================================================================
// 6. Live WaterFeelSpec (FeelSpecKnob Export)
// ============================================================================

/// Live-tunable water design parameters exported as `foreplay-ir` [`FeelSpecKnob`]s.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterFeelSpec {
    /// Surface wind speed in m/s (`0.0..35.0`).
    pub wind_speed: f32,
    /// Primary swell height scale (`0.0..4.0`).
    pub swell_height: f32,
    /// Gerstner wave choppiness multiplier (`0.0..1.5`).
    pub choppiness: f32,
    /// Normalized Jerlov turbidity (`0.0` = Oceanic I, `0.33` = 1C, `0.66` = 3C, `1.0` = 5C).
    pub jerlov_turbidity: f32,
    /// Jacobian crest foam threshold (`0.3..1.0`).
    pub foam_threshold: f32,
    /// Hydrodynamic buoyancy damping (`0.1..10.0`).
    pub buoyancy_damping: f32,
}

impl Default for WaterFeelSpec {
    fn default() -> Self {
        Self {
            wind_speed: 12.0,
            swell_height: 1.0,
            choppiness: 1.0,
            jerlov_turbidity: 0.33,
            foam_threshold: 0.78,
            buoyancy_damping: 2.8,
        }
    }
}

impl WaterFeelSpec {
    /// Export all 6 live water parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "water.wind_speed".to_owned(),
                intent: "Surface wind speed driving JONSWAP ocean energy and wave chop".to_owned(),
                unit: "m/s".to_owned(),
                min: 0.0,
                max: 35.0,
                default_value: f64::from(self.wind_speed),
            },
            FeelSpecKnob {
                key: "water.swell_height".to_owned(),
                intent: "Global vertical swell amplitude multiplier across all 3 wave cascades".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 4.0,
                default_value: f64::from(self.swell_height),
            },
            FeelSpecKnob {
                key: "water.choppiness".to_owned(),
                intent: "Gerstner horizontal steepness controlling wave crest sharpness".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 1.5,
                default_value: f64::from(self.choppiness),
            },
            FeelSpecKnob {
                key: "water.jerlov_turbidity".to_owned(),
                intent: "Jerlov water optical clarity (0.0=Oceanic I, 0.33=1C, 0.66=3C, 1.0=5C)".to_owned(),
                unit: "ratio".to_owned(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.jerlov_turbidity),
            },
            FeelSpecKnob {
                key: "water.foam_threshold".to_owned(),
                intent: "Wave crest Jacobian threshold triggering whitecap and shoreline foam".to_owned(),
                unit: "ratio".to_owned(),
                min: 0.3,
                max: 1.0,
                default_value: f64::from(self.foam_threshold),
            },
            FeelSpecKnob {
                key: "water.buoyancy_damping".to_owned(),
                intent: "Hydrodynamic linear damping for floating boards, boats, and rigid bodies".to_owned(),
                unit: "1/s".to_owned(),
                min: 0.1,
                max: 10.0,
                default_value: f64::from(self.buoyancy_damping),
            },
        ]
    }

    /// Apply wind, swell, choppiness, and foam threshold to an [`OceanWaveField`].
    pub fn apply_to_ocean(&self, ocean: &mut OceanWaveField) {
        ocean.wind_speed = self.wind_speed.clamp(0.0, 35.0);
        ocean.swell_scale = self.swell_height.clamp(0.0, 4.0);
        ocean.choppiness = self.choppiness.clamp(0.0, 1.5);
        ocean.foam_threshold = self.foam_threshold.clamp(0.3, 1.0);
    }

    /// Build matching [`JerlovWaterOptics`] from `jerlov_turbidity`.
    #[must_use]
    pub fn to_optics(&self) -> JerlovWaterOptics {
        JerlovWaterOptics::from_turbidity(self.jerlov_turbidity)
    }

    /// Apply hydrodynamic damping to a [`BuoyancySolver`].
    pub fn apply_to_buoyancy(&self, solver: &mut BuoyancySolver) {
        solver.linear_drag = self.buoyancy_damping.clamp(0.1, 10.0);
    }
}

// ============================================================================
// 7. UNIVERSAL_WATER_WGSL (Compute + Render Shader)
// ============================================================================

/// Clean-room WGSL compute + render shader implementing:
/// - 3-cascade JONSWAP/Gerstner ocean wave displacement & analytical normals
/// - 6-slot ring-buffered `WaterImpactField` wake/splash/barrel ripples
/// - Jerlov Beer-Lambert RGB optical absorption & Petzold (`g = 0.924`) subsurface scattering
/// - Half-submerged camera waterline meniscus + chromatic caustic projection (`UnderwaterMeniscusAndCaustics`)
/// - Schlick Fresnel reflectance & shoreline/crest foam
pub const UNIVERSAL_WATER_WGSL: &str = r#"
// Foreplay Universal Water Toolkit — Clean-Room WGSL Compute + Render Shader (MPL-2.0)

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const NUM_CASCADES: u32 = 3u;
const MAX_IMPACTS: u32 = 6u;

struct WaterCascade {
    // [dir_x, dir_z, wave_number, angular_frequency]
    dir_k_omega: vec4<f32>,
    // [amplitude, horizontal_amp, phase_offset, _pad]
    amp_hamp_phase: vec4<f32>,
};

struct OceanUniforms {
    // [time, base_level, foam_threshold, gravity]
    params: vec4<f32>,
    cascades: array<WaterCascade, 3>,
};

struct WaterImpactSlot {
    // [pos_x, pos_z, radius, amplitude]
    pos_rad_amp: vec4<f32>,
    // [age, lifetime, wave_speed, damping]
    age_life_speed_damp: vec4<f32>,
};

struct WaterImpactUniforms {
    slots: array<WaterImpactSlot, 6>,
};

struct WaterOpticsUniforms {
    // [absorption_r, absorption_g, absorption_b, petzold_g]
    absorption_g: vec4<f32>,
    // [scattering_r, scattering_g, scattering_b, fresnel_f0]
    scattering_f0: vec4<f32>,
    // [deep_color_r, deep_color_g, deep_color_b, foam_albedo]
    deep_color_foam: vec4<f32>,
};

struct WaterCameraUniforms {
    view_proj: mat4x4<f32>,
    camera_pos_depth: vec4<f32>, // xyz = camera_pos, w = default_water_depth
    sun_dir_energy: vec4<f32>,   // xyz = sun_dir, w = sun_energy
    sky_color: vec4<f32>,
    seabed_color: vec4<f32>,
};

struct MeniscusCausticsUniforms {
    // [water_level, meniscus_thickness_m, meniscus_refraction, meniscus_darkening]
    meniscus_params: vec4<f32>,
    // [chromatic_aberration, caustics_scale, caustics_speed, caustics_intensity]
    aberration_caustics: vec4<f32>,
    // [caustics_dispersion, caustics_depth_falloff, foam_shadow_strength, _pad]
    dispersion_falloff_foam: vec4<f32>,
};

struct WaterGridSample {
    // xyz = displaced world position, w = foam
    pos_foam: vec4<f32>,
    // xyz = surface normal, w = jacobian
    normal_jacobian: vec4<f32>,
};

struct WaterGridConfig {
    // [origin_x, origin_z, cell_size, grid_width]
    origin_cell_width: vec4<f32>,
    // [grid_height, shoreline_depth, _pad, _pad]
    height_shore: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ocean: OceanUniforms;
@group(0) @binding(1) var<uniform> u_impacts: WaterImpactUniforms;
@group(0) @binding(2) var<uniform> u_optics: WaterOpticsUniforms;
@group(0) @binding(3) var<uniform> u_camera: WaterCameraUniforms;
@group(0) @binding(4) var<uniform> u_meniscus: MeniscusCausticsUniforms;

@group(1) @binding(0) var<uniform> u_grid_cfg: WaterGridConfig;
@group(1) @binding(1) var<storage, read_write> s_grid_out: array<WaterGridSample>;

struct WaterSurfaceEval {
    displacement: vec3<f32>,
    normal: vec3<f32>,
    jacobian: f32,
    foam: f32,
};

fn eval_impact_field(world_xz: vec2<f32>) -> vec2<f32> {
    var total_height: f32 = 0.0;
    var total_foam: f32 = 0.0;

    for (var i: u32 = 0u; i < MAX_IMPACTS; i = i + 1u) {
        let slot = u_impacts.slots[i];
        let amp = slot.pos_rad_amp.w;
        let age = slot.age_life_speed_damp.x;
        let lifetime = slot.age_life_speed_damp.y;
        if (abs(amp) <= 1e-5 || lifetime <= 0.0 || age >= lifetime) {
            continue;
        }
        let radius = slot.pos_rad_amp.z;
        let damping = slot.age_life_speed_damp.w;
        let d = world_xz - slot.pos_rad_amp.xy;
        let dist = length(d);
        let ring_dist = dist - radius;
        let ring_width = 1.2 + radius * 0.18;
        let ratio = ring_dist / ring_width;
        let env = exp(-(ratio * ratio));
        let decay = exp(-damping * age) * clamp(1.0 - age / lifetime, 0.0, 1.0);
        let ripple = cos(ring_dist * 2.4);

        total_height = total_height + amp * env * decay * ripple;
        total_foam = total_foam + abs(amp) * env * decay * 0.85;
    }

    return vec2<f32>(total_height, clamp(total_foam, 0.0, 1.0));
}

fn eval_ocean_surface(world_xz: vec2<f32>, time: f32) -> WaterSurfaceEval {
    var disp = vec3<f32>(0.0, 0.0, 0.0);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var bitangent = vec3<f32>(0.0, 0.0, 1.0);

    for (var i: u32 = 0u; i < NUM_CASCADES; i = i + 1u) {
        let c = u_ocean.cascades[i];
        let dir = c.dir_k_omega.xy;
        let k = c.dir_k_omega.z;
        let omega = c.dir_k_omega.w;
        let amp = c.amp_hamp_phase.x;
        let h_amp = c.amp_hamp_phase.y;
        let phase_offset = c.amp_hamp_phase.z;

        let theta = k * dot(dir, world_xz) - omega * time + phase_offset;
        let s = sin(theta);
        let cs = cos(theta);

        disp.x = disp.x + dir.x * h_amp * cs;
        disp.y = disp.y + amp * s;
        disp.z = disp.z + dir.y * h_amp * cs;

        let k_h_s = k * h_amp * s;
        let k_a_c = k * amp * cs;

        tangent.x = tangent.x - dir.x * dir.x * k_h_s;
        tangent.y = tangent.y + dir.x * k_a_c;
        tangent.z = tangent.z - dir.x * dir.y * k_h_s;

        bitangent.x = bitangent.x - dir.x * dir.y * k_h_s;
        bitangent.y = bitangent.y + dir.y * k_a_c;
        bitangent.z = bitangent.z - dir.y * dir.y * k_h_s;
    }

    let impact = eval_impact_field(world_xz);
    disp.y = disp.y + impact.x;

    let normal = normalize(cross(bitangent, tangent));
    let jacobian = tangent.x * bitangent.z - tangent.z * bitangent.x;
    let foam_thresh = max(u_ocean.params.z, 0.05);
    let crest_foam = clamp((foam_thresh - jacobian) / foam_thresh, 0.0, 1.0);

    var out: WaterSurfaceEval;
    out.displacement = disp;
    out.normal = normal;
    out.jacobian = jacobian;
    out.foam = clamp(crest_foam + impact.y, 0.0, 1.0);
    return out;
}

fn jerlov_transmittance(depth_m: f32) -> vec3<f32> {
    let ext = u_optics.absorption_g.xyz + u_optics.scattering_f0.xyz;
    return exp(-ext * max(depth_m, 0.0));
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let gc = clamp(g, -0.99, 0.99);
    let g2 = gc * gc;
    let denom = max(1.0 + g2 - 2.0 * gc * clamp(cos_theta, -1.0, 1.0), 1e-5);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let c = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    let c2 = c * c;
    return f0 + (1.0 - f0) * c2 * c2 * c;
}

fn schlick_phase_hg(cos_theta: f32, g: f32) -> f32 {
    let gc = clamp(g, -0.99, 0.99);
    let k = 1.55 * gc - 0.55 * gc * gc * gc;
    let f = max(1.0 + k * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - k * k) / (4.0 * PI * f * f);
}

struct MeniscusSample {
    signed_distance_m: f32,
    underwater_mask: f32,
    meniscus_band: f32,
    refraction_uv_offset: vec2<f32>,
    aberration_rgb_uv_scale: vec3<f32>,
    transmittance_rgb: vec3<f32>,
    edge_tint: vec3<f32>,
};

struct CausticsSample {
    rgb: vec3<f32>,
    intensity: f32,
    projected_uv: vec2<f32>,
    foam_attenuation: f32,
};

fn eval_waterline_meniscus(
    pixel_world_y: f32,
    water_height_at_pixel: f32,
    view_distance_m: f32,
    screen_uv: vec2<f32>,
) -> MeniscusSample {
    let signed_dist = pixel_world_y - water_height_at_pixel;
    let thick = max(u_meniscus.meniscus_params.y, 0.002);
    let u = signed_dist / thick;
    let meniscus_band = exp(-(u * u));
    let t = clamp((-u) * 0.5 + 0.5, 0.0, 1.0);
    let underwater_mask = t * t * (3.0 - 2.0 * t);

    let refract_scale = u_meniscus.meniscus_params.z;
    let radial_x = screen_uv.x - 0.5;
    let refract_offset = vec2<f32>(
        radial_x * meniscus_band * refract_scale * 0.35,
        -u * meniscus_band * refract_scale,
    );

    let aber = u_meniscus.aberration_caustics.x * (underwater_mask * 0.6 + meniscus_band * 0.8);
    let aberration_rgb = vec3<f32>(1.0 + aber, 1.0, max(1.0 - aber, 0.0));
    let transmittance = jerlov_transmittance(max(view_distance_m, 0.0) * underwater_mask);
    let dark = clamp(u_meniscus.meniscus_params.w, 0.0, 0.95);
    let edge_tint = vec3<f32>(1.0 - meniscus_band * dark);

    var out: MeniscusSample;
    out.signed_distance_m = signed_dist;
    out.underwater_mask = underwater_mask;
    out.meniscus_band = meniscus_band;
    out.refraction_uv_offset = refract_offset;
    out.aberration_rgb_uv_scale = aberration_rgb;
    out.transmittance_rgb = transmittance;
    out.edge_tint = edge_tint;
    return out;
}

fn caustic_interference_lobe(uv: vec2<f32>, t: f32) -> f32 {
    let a = vec2<f32>(
        uv.x * TAU + t * 1.35 + sin(uv.y * 4.1 - t * 0.9),
        uv.y * TAU - t * 1.15 + cos(uv.x * 3.7 + t * 0.8),
    );
    let b = vec2<f32>(
        (uv.x * 0.866 - uv.y * 0.5) * 9.424778 - t * 1.7,
        (uv.x * 0.5 + uv.y * 0.866) * 9.424778 + t * 1.45,
    );
    let w1 = 1.0 - abs(sin(a.x) + cos(a.y)) * 0.5;
    let w2 = 1.0 - abs(cos(b.x) + sin(b.y)) * 0.5;
    let c = clamp(0.55 * w1 + 0.45 * w2, 0.0, 1.0);
    return c * c * c;
}

fn eval_chromatic_caustics(
    bed_world_pos: vec3<f32>,
    water_height: f32,
    water_normal: vec3<f32>,
    sun_dir: vec3<f32>,
    foam: f32,
    time: f32,
) -> CausticsSample {
    let depth = max(water_height - bed_world_pos.y, 0.0);
    if (depth <= 1e-4) {
        return CausticsSample(vec3<f32>(0.0), 0.0, vec2<f32>(0.0), 1.0);
    }

    let n = normalize(water_normal);
    let l = normalize(sun_dir);
    let incident = -l;
    let eta = 1.0 / 1.333;
    let cos_i = clamp(dot(-incident, n), 0.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    var refracted = vec3<f32>(0.0, -1.0, 0.0);
    if (k >= 0.0) {
        refracted = normalize(eta * incident + (eta * cos_i - sqrt(k)) * n);
    }

    let t_hit = depth / max(abs(refracted.y), 0.20);
    let proj_xz = bed_world_pos.xz - refracted.xz * t_hit;
    let uv = proj_xz * max(u_meniscus.aberration_caustics.y, 0.01);
    let t_anim = time * u_meniscus.aberration_caustics.z;

    var disp_dir = vec2<f32>(1.0, 0.0);
    if (dot(refracted.xz, refracted.xz) > 1e-6) {
        disp_dir = normalize(refracted.xz);
    }
    let disp = disp_dir * u_meniscus.dispersion_falloff_foam.x * (1.0 + depth * 0.25);

    let r = caustic_interference_lobe(uv + disp, t_anim);
    let g = caustic_interference_lobe(uv, t_anim);
    let b = caustic_interference_lobe(uv - disp, t_anim);

    let wet_fade = clamp(depth / 0.08, 0.0, 1.0);
    let depth_falloff = exp(-max(u_meniscus.dispersion_falloff_foam.y, 0.0) * depth);
    let foam_att = clamp(
        1.0 - clamp(foam, 0.0, 1.0) * clamp(u_meniscus.dispersion_falloff_foam.z, 0.0, 1.0),
        0.0,
        1.0,
    );
    let trans = jerlov_transmittance(depth);
    let gain = max(u_meniscus.aberration_caustics.w, 0.0) * wet_fade * depth_falloff * foam_att;
    let rgb = vec3<f32>(r, g, b) * trans * gain;
    let intensity = (rgb.x + rgb.y + rgb.z) / 3.0;

    return CausticsSample(rgb, intensity, uv, foam_att);
}

fn apply_underwater_meniscus_post(
    scene_rgb: vec3<f32>,
    meniscus: MeniscusSample,
    sun_cos_theta: f32,
) -> vec3<f32> {
    let trans = meniscus.transmittance_rgb;
    let phase = schlick_phase_hg(sun_cos_theta, u_optics.absorption_g.w);
    let sun_rgb = vec3<f32>(1.0, 0.96, 0.88) * u_camera.sun_dir_energy.w;
    let in_scatter = (u_optics.deep_color_foam.xyz + u_optics.scattering_f0.xyz * sun_rgb * (phase * 0.15))
        * (vec3<f32>(1.0) - trans);
    let submerged_rgb = scene_rgb * trans + in_scatter;
    let blended = mix(scene_rgb, submerged_rgb, meniscus.underwater_mask);
    return blended * meniscus.edge_tint;
}

@compute @workgroup_size(8, 8, 1)
fn cs_water_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u32(u_grid_cfg.origin_cell_width.w);
    let height = u32(u_grid_cfg.height_shore.x);
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let cell = u_grid_cfg.origin_cell_width.z;
    let world_xz = u_grid_cfg.origin_cell_width.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell;
    let eval = eval_ocean_surface(world_xz, u_ocean.params.x);
    let world_pos = vec3<f32>(
        world_xz.x + eval.displacement.x,
        u_ocean.params.y + eval.displacement.y,
        world_xz.y + eval.displacement.z,
    );

    let idx = gid.y * width + gid.x;
    s_grid_out[idx] = WaterGridSample(
        vec4<f32>(world_pos, eval.foam),
        vec4<f32>(eval.normal, eval.jacobian),
    );
}

struct WaterVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct WaterVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) foam: f32,
    @location(3) local_depth: f32,
};

@vertex
fn vs_water(in: WaterVertexInput) -> WaterVertexOutput {
    let eval = eval_ocean_surface(in.position.xz, u_ocean.params.x);
    let world_pos = vec3<f32>(
        in.position.x + eval.displacement.x,
        u_ocean.params.y + eval.displacement.y,
        in.position.z + eval.displacement.z,
    );

    var out: WaterVertexOutput;
    out.clip_pos = u_camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.normal = eval.normal;
    out.foam = eval.foam;
    out.local_depth = max(u_camera.camera_pos_depth.w + eval.displacement.y, 0.0);
    return out;
}

@fragment
fn fs_water(in: WaterVertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let v = normalize(u_camera.camera_pos_depth.xyz - in.world_pos);
    let l = normalize(u_camera.sun_dir_energy.xyz);

    let n_dot_v = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = fresnel_schlick(n_dot_v, u_optics.scattering_f0.w);
    let transmittance = jerlov_transmittance(in.local_depth);

    let phase = min(henyey_greenstein(dot(-v, l), u_optics.absorption_g.w), 4.0);
    let sun_rgb = vec3<f32>(1.0, 0.96, 0.88) * u_camera.sun_dir_energy.w;
    let in_scatter = u_optics.deep_color_foam.xyz * (vec3<f32>(1.0) - transmittance)
        + u_optics.scattering_f0.xyz * sun_rgb * (phase * 0.15) * (vec3<f32>(1.0) - transmittance);

    let refracted = u_camera.seabed_color.xyz * transmittance + in_scatter;
    let water_rgb = mix(refracted, u_camera.sky_color.xyz, fresnel);

    // Shoreline foam boost in very shallow water
    let shore_foam = clamp(1.0 - in.local_depth / 0.45, 0.0, 1.0) * 0.65;
    let total_foam = clamp(in.foam + shore_foam, 0.0, 1.0);
    let foam_rgb = vec3<f32>(u_optics.deep_color_foam.w) * (0.35 + 0.65 * clamp(dot(n, l), 0.0, 1.0));

    let bed_pos = vec3<f32>(in.world_pos.x, in.world_pos.y - in.local_depth, in.world_pos.z);
    let caustics = eval_chromatic_caustics(bed_pos, in.world_pos.y, n, l, total_foam, u_ocean.params.x);
    let lit_refracted = (u_camera.seabed_color.xyz * (vec3<f32>(1.0) + caustics.rgb)) * transmittance + in_scatter;
    let lit_water_rgb = mix(lit_refracted, u_camera.sky_color.xyz, fresnel);

    let final_rgb = mix(lit_water_rgb, foam_rgb, total_foam);
    return vec4<f32>(final_rgb, 1.0);
}

@fragment
fn fs_underwater_meniscus(in: WaterVertexOutput) -> @location(0) vec4<f32> {
    let view_vec = in.world_pos - u_camera.camera_pos_depth.xyz;
    let view_dist = length(view_vec);
    let view_dir = normalize(view_vec);
    let sun_dir = normalize(u_camera.sun_dir_energy.xyz);
    let water_eval = eval_ocean_surface(in.world_pos.xz, u_ocean.params.x);
    let water_y = u_meniscus.meniscus_params.x + water_eval.displacement.y;
    let meniscus = eval_waterline_meniscus(
        in.world_pos.y,
        water_y,
        view_dist,
        clamp(in.clip_pos.xy * 0.001, vec2<f32>(0.0), vec2<f32>(1.0)),
    );
    let post_rgb = apply_underwater_meniscus_post(
        u_camera.sky_color.xyz,
        meniscus,
        dot(view_dir, sun_dir),
    );
    return vec4<f32>(post_rgb, 1.0);
}
"#;

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_dispersion_and_normal_orthogonality() {
        let ocean = OceanWaveField::default();

        // Deep-water dispersion relation: omega^2 == g * k, longer waves travel faster
        let c0 = ocean.cascades[0];
        let c1 = ocean.cascades[1];
        let c2 = ocean.cascades[2];
        assert!(c0.wavelength > c1.wavelength && c1.wavelength > c2.wavelength);
        assert!(c0.phase_speed(ocean.gravity) > c1.phase_speed(ocean.gravity));
        assert!(c1.phase_speed(ocean.gravity) > c2.phase_speed(ocean.gravity));

        let k0 = c0.wave_number();
        let w0 = c0.angular_frequency(ocean.gravity);
        assert!((w0 * w0 - ocean.gravity * k0).abs() < 1e-4);

        // Analytical normal must be unit-length, upward-facing, and orthogonal to tangent & bitangent
        for &(x, z, t) in &[
            (0.0, 0.0, 0.0),
            (12.5, -7.25, 1.4),
            (-31.0, 44.0, 9.75),
            (105.3, 18.9, 25.0),
        ] {
            let s = ocean.sample_surface(x, z, t);
            assert!((s.normal.length() - 1.0).abs() < 1e-5, "normal must be unit length");
            assert!(s.normal.y > 0.0, "ocean normal must face upward");
            assert!(s.normal.dot(s.tangent).abs() < 1e-4, "normal must be orthogonal to tangent");
            assert!(s.normal.dot(s.bitangent).abs() < 1e-4, "normal must be orthogonal to bitangent");
            assert!(s.jacobian > 0.0, "3-cascade steepness clamp must prevent folding (J > 0)");
        }
    }

    #[test]
    fn impact_field_six_slot_ring_and_decay() {
        let mut field = WaterImpactField::new();
        assert_eq!(field.active_count(), 0);

        // Push 8 impacts into a 6-slot ring buffer; oldest 2 wrap around cleanly
        for i in 0..8 {
            let slot = field.push_impact(
                Vec2::new(i as f32 * 5.0, 0.0),
                0.6,
                4.0,
                2.0,
                1.2,
            );
            assert_eq!(slot, i % MAX_WATER_IMPACTS);
        }
        assert_eq!(field.active_count(), MAX_WATER_IMPACTS);

        // Peak displacement at a freshly pushed impact center
        let (h0, foam0) = field.sample_height_and_foam(35.0, 0.0);
        assert!(h0.abs() > 0.2, "fresh impact must displace water surface");
        assert!(foam0 > 0.1, "fresh impact must generate splash foam");

        // Advance time: impact decays and eventually retires
        field.step(0.8);
        let (h_mid, foam_mid) = field.sample_height_and_foam(35.0 + 4.0 * 0.8, 0.0);
        assert!(h_mid.abs() < h0.abs(), "damped impact ring must decay over time");
        assert!(foam_mid < foam0, "impact foam must decay over time");

        field.step(1.5);
        assert_eq!(field.active_count(), 0, "all impacts must retire past lifetime");
        let (h_end, foam_end) = field.sample_height_and_foam(35.0, 0.0);
        assert_eq!(h_end, 0.0);
        assert_eq!(foam_end, 0.0);
    }

    #[test]
    fn shallow_water_mass_conservation_and_shoreline_foam() {
        let mut grid = ShallowWaterGrid::new(24, 24, 0.5, Vec2::ZERO, 0.0);

        // Sloping beach bed on the right side (x >= 16 rises above water level)
        for z in 0..24 {
            for x in 0..24 {
                let bed = if x >= 16 { (x - 15) as f32 * 0.18 } else { 0.0 };
                grid.set_bed_height(x, z, bed);
                let depth = (0.6 - bed).max(0.0);
                grid.set_water_depth(x, z, depth);
            }
        }

        // Inject a surge wave in the deeper basin
        grid.add_water_splat(8, 12, 3.0, 0.45);
        let initial_volume = grid.total_volume();
        assert!(initial_volume > 0.0);

        // Step for 3 seconds (60 frames of 50ms)
        let mut total_substeps = 0u32;
        for _ in 0..60 {
            total_substeps += grid.step(0.05);
        }
        assert!(total_substeps >= 60);

        // Verify strict mass conservation & non-negative water depths
        let final_volume = grid.total_volume();
        let rel_err = (final_volume - initial_volume).abs() / initial_volume;
        assert!(
            rel_err < 1e-4,
            "shallow-water volume must be conserved (initial={initial_volume}, final={final_volume}, rel_err={rel_err})"
        );
        assert!(
            grid.water_depth.iter().all(|&d| d >= 0.0 && d.is_finite()),
            "all cell depths must remain finite and non-negative"
        );

        // Shoreline zone must accumulate foam
        let max_foam = grid.foam.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_foam > 0.01, "shallow shoreline cells must accumulate foam");

        // Bilinear world sampling works inside grid and returns None outside
        let sample = grid.sample_world(4.2, 6.1).expect("inside grid");
        assert!(sample.0.is_finite());
        assert!((sample.1.length() - 1.0).abs() < 1e-4);
        assert!(grid.sample_world(-1.0, 0.0).is_none());
    }

    #[test]
    fn jerlov_beer_lambert_monotonicity_and_petzold_phase() {
        let j1c = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal1C);
        let j3c = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);

        // Transmittance at depth 0 is (1, 1, 1) and monotonically decreases with depth
        let t0 = j1c.transmittance(0.0);
        let t2 = j1c.transmittance(2.0);
        let t8 = j1c.transmittance(8.0);
        assert_eq!(t0, Vec3::ONE);
        assert!(t2.x < t0.x && t2.y < t0.y && t2.z < t0.z);
        assert!(t8.x < t2.x && t8.y < t2.y && t8.z < t2.z);

        // In Jerlov 1C, red absorbs much faster than green/blue
        assert!(t2.x < t2.y && t2.y < t2.z);

        // Jerlov 3C is more turbid than 1C at the same depth
        let t2_3c = j3c.transmittance(2.0);
        assert!(t2_3c.x < t2.x && t2_3c.y < t2.y && t2_3c.z < t2.z);

        // Petzold (g = 0.924) phase function is strongly forward-peaked
        let p_fwd = JerlovWaterOptics::henyey_greenstein(1.0, PETZOLD_ASYMMETRY_G);
        let p_side = JerlovWaterOptics::henyey_greenstein(0.0, PETZOLD_ASYMMETRY_G);
        let p_back = JerlovWaterOptics::henyey_greenstein(-1.0, PETZOLD_ASYMMETRY_G);
        assert!(p_fwd > p_side * 10.0 && p_side > p_back);

        // Schlick Fresnel increases from F0 at normal incidence to 1.0 at grazing
        let f_normal = j1c.fresnel_schlick(1.0);
        let f_grazing = j1c.fresnel_schlick(0.0);
        assert!((f_normal - WATER_F0).abs() < 1e-5);
        assert!((f_grazing - 1.0).abs() < 1e-5);
    }

    #[test]
    fn buoyancy_reaches_hydrostatic_equilibrium() {
        let ocean = OceanWaveField::flat(0.0);
        let solver = BuoyancySolver::surfboard(); // total volume = 4 * 0.045 = 0.18 m^3 -> max lift = 184.5 kg

        // 92.25 kg body -> exactly 50% submerged -> equilibrium at y = 0.0
        let mut body = BuoyancyBodyState {
            position: Vec3::new(0.0, 0.35, 0.0),
            rotation: Quat::from_rotation_x(0.18),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 92.25,
            inertia_diag: Vec3::new(12.0, 10.0, 16.0),
        };

        for step in 0..400 {
            let t = step as f32 * 0.016;
            solver.step_body(&mut body, &ocean, None, None, t, 0.016);
        }

        // Body settles near y = 0.0 with near-zero vertical velocity and righted orientation
        assert!(
            body.position.y.abs() < 0.03,
            "body must settle near hydrostatic equilibrium y=0 (got y={})",
            body.position.y
        );
        assert!(
            body.linear_velocity.y.abs() < 0.05,
            "vertical velocity must damp out (got vy={})",
            body.linear_velocity.y
        );
        let up = body.rotation * Vec3::Y;
        assert!(up.y > 0.99, "buoyancy torque must right the tilted board (got up.y={})", up.y);
    }

    #[test]
    fn feel_spec_knobs_export_and_apply() {
        let spec = WaterFeelSpec::default();
        let knobs = spec.to_feel_spec_knobs();
        assert_eq!(knobs.len(), 6);

        let keys: Vec<&str> = knobs.iter().map(|k| k.key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "water.wind_speed",
                "water.swell_height",
                "water.choppiness",
                "water.jerlov_turbidity",
                "water.foam_threshold",
                "water.buoyancy_damping",
            ]
        );
        for k in &knobs {
            assert!(k.min < k.max, "knob {} must have valid range", k.key);
            assert!(
                k.default_value >= k.min && k.default_value <= k.max,
                "knob {} default must be in [min, max]",
                k.key
            );
            assert!(!k.intent.is_empty());
        }

        let mut ocean = OceanWaveField::default();
        let custom = WaterFeelSpec {
            wind_speed: 22.0,
            swell_height: 1.8,
            choppiness: 1.2,
            jerlov_turbidity: 0.75,
            foam_threshold: 0.88,
            buoyancy_damping: 4.5,
        };
        custom.apply_to_ocean(&mut ocean);
        assert_eq!(ocean.wind_speed, 22.0);
        assert_eq!(ocean.swell_scale, 1.8);
        assert_eq!(ocean.choppiness, 1.2);
        assert_eq!(ocean.foam_threshold, 0.88);

        let mut buoyancy = BuoyancySolver::surfboard();
        custom.apply_to_buoyancy(&mut buoyancy);
        assert_eq!(buoyancy.linear_drag, 4.5);

        let optics = custom.to_optics();
        assert!(optics.absorption.x > optics.absorption.y);
    }

    #[test]
    fn universal_water_wgsl_parses_and_validates() {
        // Structural checks for all entry points and physics helpers
        assert!(UNIVERSAL_WATER_WGSL.contains("fn eval_ocean_surface"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn eval_impact_field"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn jerlov_transmittance"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn henyey_greenstein"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn schlick_phase_hg"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn fresnel_schlick"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn eval_waterline_meniscus"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn eval_chromatic_caustics"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn apply_underwater_meniscus_post"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn cs_water_grid"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn vs_water"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn fs_water"));
        assert!(UNIVERSAL_WATER_WGSL.contains("fn fs_underwater_meniscus"));

        // Verify GPU uniform structs match expected 16-byte aligned WGSL sizes
        assert_eq!(std::mem::size_of::<GpuOceanUniforms>(), 112);
        assert_eq!(std::mem::size_of::<GpuWaterImpactUniforms>(), 192);
        assert_eq!(std::mem::size_of::<GpuWaterOpticsUniforms>(), 48);
        assert_eq!(std::mem::size_of::<GpuMeniscusCausticsUniforms>(), 48);

        // Full WGSL parse & type-check through wgpu's naga frontend when a device is available
        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if let Some(device) = render_device.device() {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("universal_water_wgsl_validation"),
                source: wgpu::ShaderSource::Wgsl(UNIVERSAL_WATER_WGSL.into()),
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "UNIVERSAL_WATER_WGSL failed wgpu/naga validation: {err:?}"
            );
        }
    }

    #[test]
    fn flux_source_and_river_spline_emitters_inject_volume_and_momentum() {
        // 1. Circle source, rect waterfall, fill vessel, and circular sink
        let mut grid = ShallowWaterGrid::new(24, 24, 1.0, Vec2::ZERO, 0.0);
        let mut source = FluxSourceEmitter::circle_source(
            Vec2::new(6.0, 12.0),
            3.0,
            1.2,
            Vec2::new(2.5, 0.0),
        );
        let added = source.apply(&mut grid, 0.5);
        assert!(added > 1.0, "circle source must add positive water volume");
        let center_idx = grid.idx(6, 12);
        assert!(grid.water_depth[center_idx] > 0.4);
        assert!(grid.flux_x[center_idx] > 0.1, "source must impart downstream X momentum");

        // Timed emitter expires cleanly after active_time elapses
        let mut timed = FluxSourceEmitter::rect_source(
            Vec2::new(16.0, 12.0),
            Vec2::new(2.0, 2.0),
            0.35,
            1.0,
            Vec2::new(0.0, 1.5),
        );
        timed.active_time = 0.25;
        let v1 = timed.apply(&mut grid, 0.5);
        assert!(v1 > 0.0);
        assert_eq!(timed.active_time, 0.0);
        let v2 = timed.apply(&mut grid, 0.5);
        assert_eq!(v2, 0.0, "expired timed emitter must emit zero volume");

        // Sink drains without ever producing negative depth
        let mut sink = FluxSourceEmitter::circle_sink(Vec2::new(6.0, 12.0), 3.5, 5.0);
        let drained = sink.apply(&mut grid, 1.0);
        assert!(drained < 0.0);
        assert!(grid.water_depth.iter().all(|&d| d >= 0.0));

        // MaintainElevation vessel fill stabilizes at target elevation
        let mut fill = FluxSourceEmitter::fill_to_elevation(1.2, 4.0);
        for _ in 0..20 {
            fill.apply(&mut grid, 0.1);
        }
        assert!((grid.surface_elevation(12, 12) - 1.2).abs() < 0.02);

        // 2. RiverSplineEmitter drives headwater inflow + curved tangent downstream flow
        let mut river_grid = ShallowWaterGrid::new(32, 24, 1.0, Vec2::ZERO, 0.0);
        let spline = RiverSplineEmitter::new(
            vec![
                Vec3::new(3.0, 0.0, 12.0),
                Vec3::new(15.0, 0.0, 12.0),
                Vec3::new(27.0, 0.0, 18.0),
            ],
            5.0,
            3.2,
        );
        for _ in 0..100 {
            spline.apply(&mut river_grid, 0.05);
            river_grid.step(0.05);
        }

        // Water must arrive downstream along the bent spline channel with aligned flux
        let (elev_mid, _, _) = river_grid.sample_world(18.0, 13.5).expect("mid spline");
        assert!(elev_mid > 0.05, "river flow must travel downstream along spline (elev={elev_mid})");
        let mid_flux = river_grid.sample_flux_world(12.0, 12.0).expect("mid flux");
        assert!(mid_flux.x > 0.1, "downstream spline segment must maintain +X flux (qx={})", mid_flux.x);
    }

    #[test]
    fn flux_obstacle_mask_deflects_velocity_and_conserves_mass() {
        let mut grid = ShallowWaterGrid::new(24, 24, 0.5, Vec2::ZERO, 0.5);

        // Place a solid pillar wall via rasterize_box_world + submerged reef via rasterize_cylinder_world
        {
            let obs = grid.enable_obstacles();
            obs.deflection_restitution = 0.5;
            obs.rasterize_box_world(
                &ShallowWaterGrid::new(24, 24, 0.5, Vec2::ZERO, 0.0),
                Vec2::new(6.0, 6.0),
                Vec2::new(0.6, 1.6),
                3.0,
                Vec2::new(-1.2, 0.0),
                true,
            );
            obs.rasterize_cylinder_world(
                &ShallowWaterGrid::new(24, 24, 0.5, Vec2::ZERO, 0.0),
                Vec2::new(3.5, 6.0),
                0.8,
                0.25,
                Vec2::ZERO,
                false,
            );
        }
        // Displace any water initially under solid cells once, then measure conserved volume
        grid.step(0.01);
        let initial_vol = grid.total_volume();

        // Impart rightward flow on the left side approaching the obstacle
        for z in 6..18 {
            for x in 4..10 {
                let i = grid.idx(x, z);
                grid.flux_x[i] = 1.5 * grid.water_depth[i];
            }
        }

        for _ in 0..45 {
            grid.step(0.02);
        }

        // Solid cells must stay dry (zero penetration) and total water mass must stay conserved
        let obs = grid.obstacle_mask.as_ref().expect("obstacles enabled");
        for z in 0..grid.height {
            for x in 0..grid.width {
                if obs.is_solid(x, z) {
                    assert_eq!(
                        grid.water_depth[grid.idx(x, z)],
                        0.0,
                        "solid obstacle cell ({x},{z}) must never fill with water"
                    );
                }
            }
        }

        let final_vol = grid.total_volume();
        let rel_err = (final_vol - initial_vol).abs() / initial_vol.max(1e-5);
        assert!(
            rel_err < 1e-4,
            "obstacle deflection must conserve total water mass (init={initial_vol}, final={final_vol}, err={rel_err})"
        );

        // Lateral deflection & splash foam must appear adjacent to the obstacle face
        let lateral_top = grid.flux_z[grid.idx(10, 9)];
        let lateral_bot = grid.flux_z[grid.idx(10, 14)];
        assert!(
            lateral_top.abs() > 1e-3 || lateral_bot.abs() > 1e-3,
            "impinging flow must deflect laterally around obstacle"
        );
        let max_foam = grid.foam.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_foam > 0.01, "obstacle impact must generate splash foam");
    }

    #[test]
    fn underwater_meniscus_and_chromatic_caustics_behavior() {
        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal1C);
        let eval = UnderwaterMeniscusAndCaustics::new(UnderwaterMeniscusConfig::default(), optics);

        // Air -> crossing -> submerged meniscus monotonicity & TIR darkening at boundary
        let m_air = eval.evaluate_meniscus(0.25, 0.0, 5.0, Vec2::new(0.5, 0.2));
        let m_line = eval.evaluate_meniscus(0.0, 0.0, 5.0, Vec2::new(0.5, 0.5));
        let m_sub = eval.evaluate_meniscus(-0.25, 0.0, 5.0, Vec2::new(0.5, 0.8));

        assert!(m_air.underwater_mask < 0.01);
        assert!((m_line.underwater_mask - 0.5).abs() < 1e-4);
        assert!(m_sub.underwater_mask > 0.99);
        assert!(m_line.meniscus_band > m_air.meniscus_band && m_line.meniscus_band > m_sub.meniscus_band);
        assert!(m_line.edge_tint.x < 1.0 && m_sub.transmittance_rgb.x < m_sub.transmittance_rgb.z);

        let post_sub = eval.apply_underwater_post_rgb(Vec3::ONE, &m_sub, 0.8, Vec3::ONE);
        assert!(post_sub.z > post_sub.x, "Jerlov 1C underwater post must absorb red faster than blue");

        // Chromatic caustics: zero on dry ground, non-zero underwater with RGB dispersion & foam shadow
        let dry = eval.evaluate_caustics(Vec3::new(2.0, 0.2, 2.0), 0.0, Vec3::Y, Vec3::new(0.3, 0.9, 0.2), 0.0, 1.2);
        assert_eq!(dry.intensity, 0.0);

        let wet_clear = eval.evaluate_caustics(
            Vec3::new(2.0, -2.5, 2.0),
            0.0,
            Vec3::new(0.12, 0.98, 0.14).normalize(),
            Vec3::new(0.35, 0.90, 0.25).normalize(),
            0.0,
            1.2,
        );
        let wet_foamy = eval.evaluate_caustics(
            Vec3::new(2.0, -2.5, 2.0),
            0.0,
            Vec3::new(0.12, 0.98, 0.14).normalize(),
            Vec3::new(0.35, 0.90, 0.25).normalize(),
            0.9,
            1.2,
        );
        assert!(wet_clear.intensity > 0.01, "submerged seabed must receive caustic irradiance");
        assert!(
            (wet_clear.rgb.x - wet_clear.rgb.z).abs() > 1e-4,
            "refracted caustics must exhibit RGB chromatic dispersion"
        );
        assert!(
            wet_foamy.intensity < wet_clear.intensity,
            "surface foam must attenuate seabed caustics"
        );

        let meniscus_knobs = eval.to_feel_spec_knobs();
        assert_eq!(meniscus_knobs.len(), 4);
    }

    #[test]
    fn multi_domain_flux_border_couples_coarse_and_fine_grids() {
        // Coarse domain: 20x20 cells of 2.0 m covering [0..40] x [0..40], deep surge at x < 16
        let mut coarse = ShallowWaterGrid::new(20, 20, 2.0, Vec2::ZERO, 0.8);
        coarse.add_water_splat(5, 10, 3.0, 0.9);
        for _ in 0..10 {
            coarse.step(0.05);
        }

        // Fine nested domain: 24x24 cells of 0.5 m covering [8..20] x [14..26], initially flat 0.8 m
        let mut fine = ShallowWaterGrid::new(24, 24, 0.5, Vec2::new(8.0, 14.0), 0.8);
        let coupler = MultiDomainFluxBorder {
            border_cells: 3,
            blending_hardness: 0.75,
            edge_mask: [true, true, true, true],
            relaxation_rate: 20.0,
        };

        assert!((coupler.border_weight(0, 12, 24, 24) - 1.0).abs() < 1e-5);
        assert_eq!(coupler.border_weight(12, 12, 24, 24), 0.0);

        let mut coupled_cells = 0usize;
        for _ in 0..30 {
            coupled_cells = coupler.coarse_to_fine_relaxation(&coarse, &mut fine, 0.02);
            fine.step(0.02);
        }
        assert!(coupled_cells > 0);

        // Coarse surge wave must propagate across the boundary into the interior of the fine domain
        let fine_interior_elev = fine.surface_elevation(6, 12);
        assert!(
            fine_interior_elev > 0.81,
            "coarse surge must couple across border into fine domain (elev={fine_interior_elev})"
        );

        // Two-way feedback: inject a strong localized disturbance inside fine interior and downsample to coarse
        fine.add_water_splat(14, 14, 4.0, 1.8);
        let coarse_before = coarse.surface_elevation(7, 10);
        let updated = coupler.fine_to_coarse_downsample(&fine, &mut coarse, 1.0);
        let coarse_after = coarse.surface_elevation(7, 10);
        assert!(updated > 0);
        assert!(
            coarse_after > coarse_before,
            "fine interior splash must downsample back into overlapping coarse cells (before={coarse_before}, after={coarse_after})"
        );

        // Seamless blended world sampling inside fine domain & fallback in coarse-only zone
        let blended_border = coupler
            .sample_blended_surface(&coarse, &fine, 8.2, 20.0)
            .expect("inside both domains");
        let blended_outer = coupler
            .sample_blended_surface(&coarse, &fine, 2.0, 2.0)
            .expect("coarse-only zone");
        assert!(blended_border.0.is_finite() && blended_outer.0.is_finite());
    }
}
