// SPDX-License-Identifier: MPL-2.0
//! Unified Convergence Fluid Surface Sampling (`MPL-2.0`).
//!
//! Composites three fluid domains behind a single deterministic [`SampleFluidSurface`] trait so
//! gameplay buoyancy, character wading, shoreline audio, and GPU water shaders query one truth:
//!
//! 1. **Open Ocean ([`OceanCascade6`])**: 6-cascade spectral Gerstner/IFFT-style directional
//!    waves with analytical normals, orbital velocity, and deterministic Jacobian whitecap foam.
//! 2. **Procedural Rivers ([`RiverFlowSegment`])**: spline/channel segments with terrain bed
//!    carve depth, parabolic cross-channel downstream flow velocity, and smooth bank-to-ocean
//!    blending.
//! 3. **Local FluxFluid Basins ([`LocalFluxBasin`])**: wraps [`ShallowWaterGrid`] for local
//!    high-resolution shallow-water pools, waterfalls, and interactive basins with smooth
//!    domain-border blending and top override priority.

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::water::{ShallowWaterGrid, WaterCascadeConfig};

/// Number of directional spectral cascades in [`OceanCascade6`].
pub const NUM_OCEAN_CASCADES_6: usize = 6;

/// Maximum per-cascade horizontal steepness product `k * h_amp` so 6 cascades never fold
/// (`6 * 0.14 = 0.84 < 1.0`).
const MAX_CASCADE6_KH: f32 = 0.14;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_vec3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

#[inline]
fn normalize_or_up(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1e-8 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Dominant fluid simulation domain at a sampled world position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FluidDomain {
    /// Infinite open ocean driven by 6-cascade spectral waves.
    #[default]
    Ocean,
    /// Procedural river channel with carved bed and directional downstream flow.
    River,
    /// Local FluxFluid shallow-water simulation basin overriding ocean/river.
    LocalFluxPool,
}

/// Unified fluid surface query result returned by [`SampleFluidSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSurfaceSample {
    /// World-space water surface Y elevation in meters.
    pub height: f32,
    /// Unit surface normal pointing upward (`+Y` on still water).
    pub normal: [f32; 3],
    /// Surface fluid flow / orbital velocity `[vx, vy, vz]` in m/s.
    pub flow_velocity: [f32; 3],
    /// Crest, rapids, or shoreline foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Dominant fluid domain at the sampled location.
    pub domain: FluidDomain,
}

impl Default for FluidSurfaceSample {
    fn default() -> Self {
        Self {
            height: 0.0,
            normal: [0.0, 1.0, 0.0],
            flow_velocity: [0.0, 0.0, 0.0],
            foam_density: 0.0,
            domain: FluidDomain::Ocean,
        }
    }
}

/// Water column sample evaluated above a terrain/seabed elevation (`WorldQuery::water` seam).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoastalWaterSample {
    /// World-space water surface Y elevation in meters.
    pub surface_height: f32,
    /// Exact water column depth above `bed_height_y` in meters (`surface_height - bed_height_y`).
    pub depth: f32,
    /// Unit surface normal pointing upward (`+Y` on still water).
    pub normal: [f32; 3],
    /// Surface fluid flow / orbital velocity `[vx, vy, vz]` in m/s.
    pub flow_velocity: [f32; 3],
    /// Crest, rapids, or shoreline foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Estimated wave-breaking intensity in `[0.0, 1.0]`.
    pub breaking_intensity: f32,
    /// Bed/sand wetness mask in `[0.0, 1.0]` (`1.0` when submerged).
    pub wetness: f32,
    /// Dominant fluid domain at the sampled location.
    pub domain: FluidDomain,
}

impl Default for CoastalWaterSample {
    fn default() -> Self {
        Self {
            surface_height: 0.0,
            depth: 0.0,
            normal: [0.0, 1.0, 0.0],
            flow_velocity: [0.0, 0.0, 0.0],
            foam_density: 0.0,
            breaking_intensity: 0.0,
            wetness: 0.0,
            domain: FluidDomain::Ocean,
        }
    }
}

/// Unified fluid surface sampling interface across ocean, river, and local FluxFluid domains.
pub trait SampleFluidSurface: std::fmt::Debug {
    /// Sample the fluid surface elevation, normal, flow velocity, foam, and domain at
    /// `world_pos = [x, y, z]` and simulation timestamp `time_secs`.
    fn sample_fluid_surface(&self, world_pos: [f32; 3], time_secs: f32) -> FluidSurfaceSample;
}

/// Pure-Rust query for water column state over a terrain/seabed height `bed_height_y`.
///
/// Returns `None` when dry (`surface_height <= bed_height_y + 0.002`) or when any input or
/// sampled field is non-finite, and `Some(CoastalWaterSample)` with exact
/// `depth = surface_height - bed_height_y` when submerged.
#[must_use]
pub fn sample_water_over_bed(
    sampler: &(impl SampleFluidSurface + ?Sized),
    world_x: f32,
    world_z: f32,
    time_secs: f32,
    bed_height_y: f32,
) -> Option<CoastalWaterSample> {
    if !world_x.is_finite()
        || !world_z.is_finite()
        || !time_secs.is_finite()
        || !bed_height_y.is_finite()
    {
        return None;
    }

    let sample = sampler.sample_fluid_surface([world_x, bed_height_y, world_z], time_secs);
    if !sample.height.is_finite()
        || !sample.foam_density.is_finite()
        || !sample.normal.iter().all(|v| v.is_finite())
        || !sample.flow_velocity.iter().all(|v| v.is_finite())
    {
        return None;
    }

    if sample.height <= bed_height_y + 0.002 {
        return None;
    }

    let depth = sample.height - bed_height_y;
    let normal = normalize_or_up(sample.normal);
    let foam_density = sample.foam_density.clamp(0.0, 1.0);
    let slope_break = ((1.0 - normal[1].clamp(0.0, 1.0)) * 3.5).clamp(0.0, 1.0);
    let shallow_cue = if depth < 0.75 {
        (1.0 - depth / 0.75) * foam_density
    } else {
        0.0
    };
    let breaking_intensity =
        (foam_density * 0.65 + slope_break * 0.55 + shallow_cue * 0.35).clamp(0.0, 1.0);

    Some(CoastalWaterSample {
        surface_height: sample.height,
        depth,
        normal,
        flow_velocity: sample.flow_velocity,
        foam_density,
        breaking_intensity,
        wetness: 1.0,
        domain: sample.domain,
    })
}

// ============================================================================
// 1. 6-Cascade Spectral Gerstner / IFFT-Style Open Ocean
// ============================================================================

/// 6-cascade spectral Gerstner/IFFT-style open ocean wave field with deterministic Jacobian foam.
///
/// Spans six octave-separated bands from long deep-water groundswell (`96 m`) down to high-frequency
/// wind ripples (`2.8 m`) with bounded horizontal steepness so the surface never self-intersects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanCascade6 {
    /// Six directional spectral wave cascades (reusing [`WaterCascadeConfig`]).
    pub cascades: [WaterCascadeConfig; NUM_OCEAN_CASCADES_6],
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
    /// Surface wind speed in m/s (default `12.0`).
    pub wind_speed: f32,
    /// Global swell amplitude multiplier (default `1.0`).
    pub swell_scale: f32,
    /// Global Gerstner horizontal choppiness multiplier (default `1.0`).
    pub choppiness: f32,
    /// Mean sea level Y elevation in meters (default `0.0`).
    pub base_level: f32,
    /// Horizontal Jacobian threshold below which whitecap foam forms (default `0.82`).
    pub foam_threshold: f32,
}

impl Default for OceanCascade6 {
    fn default() -> Self {
        Self {
            cascades: [
                // Cascade 0: Long ocean groundswell (96 m)
                WaterCascadeConfig {
                    direction: Vec2::new(0.89, 0.45),
                    wavelength: 96.0,
                    amplitude: 0.92,
                    steepness: 0.48,
                    phase_offset: 0.0,
                    jonswap_gamma: 3.6,
                },
                // Cascade 1: Primary swell (48 m)
                WaterCascadeConfig {
                    direction: Vec2::new(0.74, 0.67),
                    wavelength: 48.0,
                    amplitude: 0.54,
                    steepness: 0.45,
                    phase_offset: 1.13,
                    jonswap_gamma: 3.3,
                },
                // Cascade 2: Secondary cross-swell (23 m)
                WaterCascadeConfig {
                    direction: Vec2::new(0.28, -0.96),
                    wavelength: 23.0,
                    amplitude: 0.26,
                    steepness: 0.42,
                    phase_offset: 2.41,
                    jonswap_gamma: 2.9,
                },
                // Cascade 3: Mid-band wind sea (11.5 m)
                WaterCascadeConfig {
                    direction: Vec2::new(-0.62, 0.78),
                    wavelength: 11.5,
                    amplitude: 0.13,
                    steepness: 0.38,
                    phase_offset: 3.77,
                    jonswap_gamma: 2.5,
                },
                // Cascade 4: Short wind chop (5.6 m)
                WaterCascadeConfig {
                    direction: Vec2::new(0.95, -0.31),
                    wavelength: 5.6,
                    amplitude: 0.055,
                    steepness: 0.34,
                    phase_offset: 4.89,
                    jonswap_gamma: 2.1,
                },
                // Cascade 5: Fine capillary / wind ripples (2.8 m)
                WaterCascadeConfig {
                    direction: Vec2::new(-0.41, -0.91),
                    wavelength: 2.8,
                    amplitude: 0.022,
                    steepness: 0.28,
                    phase_offset: 5.63,
                    jonswap_gamma: 1.8,
                },
            ],
            gravity: 9.81,
            wind_speed: 12.0,
            swell_scale: 1.0,
            choppiness: 1.0,
            base_level: 0.0,
            foam_threshold: 0.82,
        }
    }
}

impl OceanCascade6 {
    /// Calm coastal ocean preset with gentle swell and minimal foam.
    #[must_use]
    pub fn calm_coastal(base_level: f32) -> Self {
        Self {
            wind_speed: 5.0,
            swell_scale: 0.35,
            choppiness: 0.65,
            base_level,
            foam_threshold: 0.78,
            ..Self::default()
        }
    }

    /// Energetic storm-swell preset with steep crests and active whitecap foam.
    #[must_use]
    pub fn storm_swell(base_level: f32) -> Self {
        Self {
            wind_speed: 22.0,
            swell_scale: 1.45,
            choppiness: 1.25,
            base_level,
            foam_threshold: 0.92,
            ..Self::default()
        }
    }

    /// Perfectly flat ocean baseline at `base_level` for deterministic reference tests.
    #[must_use]
    pub fn flat(base_level: f32) -> Self {
        Self {
            swell_scale: 0.0,
            base_level,
            ..Self::default()
        }
    }

    #[inline]
    fn effective_cascade_params(&self, c: &WaterCascadeConfig) -> (Vec2, f32, f32, f32, f32) {
        let dir = c.normalized_direction();
        let k = c.wave_number();
        let omega = c.angular_frequency(self.gravity);
        let wind_factor = (self.wind_speed.max(0.0) / 12.0).clamp(0.25, 2.5).sqrt();
        let amp = (c.amplitude * self.swell_scale * c.jonswap_energy_scale() * wind_factor).max(0.0);
        let q_eff = (c.steepness * self.choppiness).clamp(0.0, 0.95);
        let max_h = MAX_CASCADE6_KH / k;
        let h_amp = (amp * q_eff).min(max_h);
        (dir, k, omega, amp, h_amp)
    }

    /// Evaluate exact 6-cascade ocean surface height, analytical normal, orbital velocity, and
    /// Jacobian foam at world `(x, z)` and `time_secs`.
    #[must_use]
    pub fn sample_ocean(&self, x: f32, z: f32, time_secs: f32) -> FluidSurfaceSample {
        let x = if x.is_finite() { x } else { 0.0 };
        let z = if z.is_finite() { z } else { 0.0 };
        let t = if time_secs.is_finite() { time_secs } else { 0.0 };

        let mut disp_y = 0.0_f32;
        let mut tangent = Vec3::new(1.0, 0.0, 0.0);
        let mut bitangent = Vec3::new(0.0, 0.0, 1.0);
        let mut velocity = Vec3::ZERO;

        for c in &self.cascades {
            let (dir, k, omega, amp, h_amp) = self.effective_cascade_params(c);
            let theta = k * (dir.x * x + dir.y * z) - omega * t + c.phase_offset;
            let (s, cs) = theta.sin_cos();

            disp_y += amp * s;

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

            // ∂P / ∂t (orbital velocity)
            velocity.x += dir.x * h_amp * omega * s;
            velocity.y -= amp * omega * cs;
            velocity.z += dir.y * h_amp * omega * s;
        }

        let raw_n = bitangent.cross(tangent);
        let normal = normalize_or_up([raw_n.x, raw_n.y, raw_n.z]);

        let jacobian = tangent.x * bitangent.z - tangent.z * bitangent.x;
        let foam_density =
            ((self.foam_threshold - jacobian) / self.foam_threshold.max(0.05)).clamp(0.0, 1.0);

        FluidSurfaceSample {
            height: self.base_level + disp_y,
            normal,
            flow_velocity: [velocity.x, velocity.y, velocity.z],
            foam_density,
            domain: FluidDomain::Ocean,
        }
    }
}

impl SampleFluidSurface for OceanCascade6 {
    fn sample_fluid_surface(&self, world_pos: [f32; 3], time_secs: f32) -> FluidSurfaceSample {
        self.sample_ocean(world_pos[0], world_pos[2], time_secs)
    }
}

// ============================================================================
// 2. Procedural Spline/Channel River Flow Field
// ============================================================================

/// Evaluated river channel sample along a [`RiverFlowSegment`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiverSegmentSample {
    /// Smooth spatial domain weight in `[0.0, 1.0]` (`1.0` in channel interior, `0.0` outside bank).
    pub blend_weight: f32,
    /// Water surface elevation in meters.
    pub surface_height: f32,
    /// Carved terrain riverbed elevation in meters (`surface_height - carve_depth * profile`).
    pub carved_bed_height: f32,
    /// Unit surface normal including channel slope and downstream ripples.
    pub normal: [f32; 3],
    /// Downstream 3D flow velocity vector in m/s.
    pub flow_velocity: [f32; 3],
    /// Rapids/bank turbulence foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
}

/// Procedural river spline/channel segment with terrain carve depth and downstream flow field.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverFlowSegment {
    /// Upstream start point `[x, z]` in world meters.
    pub start_xz: [f32; 2],
    /// Downstream end point `[x, z]` in world meters.
    pub end_xz: [f32; 2],
    /// Water surface Y elevation at `start_xz` in meters.
    pub start_surface_y: f32,
    /// Water surface Y elevation at `end_xz` in meters.
    pub end_surface_y: f32,
    /// Half-width of the active river channel core in meters (`> 0.1`).
    pub half_width: f32,
    /// Width of the smooth bank/estuary blend band outside `half_width` in meters (`>= 0.1`).
    pub bank_blend_width: f32,
    /// Maximum carved riverbed depth below the river water surface in meters (`>= 0.0`).
    pub carve_depth: f32,
    /// Peak thalweg downstream flow speed in m/s (`>= 0.0`).
    pub flow_speed: f32,
    /// Base rapids/turbulence foam factor in `[0.0, 1.0]`.
    pub turbulence_foam: f32,
}

impl RiverFlowSegment {
    /// Construct a new river channel segment flowing from `start_xz` to `end_xz`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        start_xz: [f32; 2],
        end_xz: [f32; 2],
        start_surface_y: f32,
        end_surface_y: f32,
        half_width: f32,
        bank_blend_width: f32,
        carve_depth: f32,
        flow_speed: f32,
    ) -> Self {
        Self {
            start_xz,
            end_xz,
            start_surface_y,
            end_surface_y,
            half_width: half_width.max(0.1),
            bank_blend_width: bank_blend_width.max(0.1),
            carve_depth: carve_depth.max(0.0),
            flow_speed: flow_speed.max(0.0),
            turbulence_foam: 0.25,
        }
    }

    /// Horizontal segment length in meters.
    #[must_use]
    pub fn length(&self) -> f32 {
        let dx = self.end_xz[0] - self.start_xz[0];
        let dz = self.end_xz[1] - self.start_xz[1];
        (dx * dx + dz * dz).sqrt()
    }

    /// Unit horizontal downstream direction `[dx, dz]`.
    #[must_use]
    pub fn downstream_dir_xz(&self) -> [f32; 2] {
        let dx = self.end_xz[0] - self.start_xz[0];
        let dz = self.end_xz[1] - self.start_xz[1];
        let len = (dx * dx + dz * dz).sqrt();
        if len > 1e-6 {
            [dx / len, dz / len]
        } else {
            [1.0, 0.0]
        }
    }

    /// Continuous end-to-start reaches share horizontal and vertical endpoints.
    /// A level break at the same XZ coordinate is a fall, not a joint.
    fn joins(&self, other: &Self) -> bool {
        const JOINT_TOLERANCE_M: f32 = 0.001;
        let matches = |end: [f32; 2], end_y: f32, start: [f32; 2], start_y: f32| {
            (end[0] - start[0]).hypot(end[1] - start[1]) <= JOINT_TOLERANCE_M
                && (end_y - start_y).abs() <= JOINT_TOLERANCE_M
        };
        matches(
            self.end_xz,
            self.end_surface_y,
            other.start_xz,
            other.start_surface_y,
        ) || matches(
            other.end_xz,
            other.end_surface_y,
            self.start_xz,
            self.start_surface_y,
        )
    }

    /// Evaluate the river channel at `world_xz` and `time_secs`.
    ///
    /// Returns `None` if `(x, z)` lies completely outside the segment's channel + bank blend band.
    #[must_use]
    pub fn evaluate(&self, world_xz: [f32; 2], time_secs: f32) -> Option<RiverSegmentSample> {
        if !world_xz[0].is_finite()
            || !world_xz[1].is_finite()
            || !self.start_xz[0].is_finite()
            || !self.start_xz[1].is_finite()
            || !self.end_xz[0].is_finite()
            || !self.end_xz[1].is_finite()
            || !self.start_surface_y.is_finite()
            || !self.end_surface_y.is_finite()
        {
            return None;
        }
        let seg_len = self.length();
        if !seg_len.is_finite() || seg_len <= 1e-5 {
            return None;
        }
        let dir = self.downstream_dir_xz();
        let rel_x = world_xz[0] - self.start_xz[0];
        let rel_z = world_xz[1] - self.start_xz[1];

        let along = rel_x * dir[0] + rel_z * dir[1];
        let blend = self.bank_blend_width.max(0.1);
        if along < -blend || along > seg_len + blend {
            return None;
        }

        let t_clamped = (along / seg_len).clamp(0.0, 1.0);
        let closest_x = self.start_xz[0] + dir[0] * (t_clamped * seg_len);
        let closest_z = self.start_xz[1] + dir[1] * (t_clamped * seg_len);
        let cross_dx = world_xz[0] - closest_x;
        let cross_dz = world_xz[1] - closest_z;
        let lateral_dist = (cross_dx * cross_dx + cross_dz * cross_dz).sqrt();

        let hw = self.half_width.max(0.1);
        let outer_radius = hw + blend;
        if lateral_dist >= outer_radius {
            return None;
        }

        // Smooth lateral weight (1.0 inside channel core, smoothstep to 0.0 across bank_blend_width)
        let lateral_weight = 1.0 - smoothstep(hw, outer_radius, lateral_dist);
        // Smooth longitudinal cap fade at segment start/end for ocean estuary transitions
        let start_cap = smoothstep(-blend, 0.0, along);
        let end_cap = 1.0 - smoothstep(seg_len, seg_len + blend, along);
        let blend_weight = (lateral_weight * start_cap * end_cap).clamp(0.0, 1.0);
        if !blend_weight.is_finite() || blend_weight <= 1e-5 {
            return None;
        }

        // Base water elevation interpolated linearly along the channel
        let base_surface_y = lerp_f32(self.start_surface_y, self.end_surface_y, t_clamped);
        let slope_dy_ds = (self.end_surface_y - self.start_surface_y) / seg_len;

        // Parabolic cross-channel profile: 1.0 at thalweg center, tapering toward banks
        let cross_norm = (lateral_dist / hw).clamp(0.0, 1.0);
        let channel_profile = (1.0 - cross_norm * cross_norm).max(0.0);
        let carved_bed_height = base_surface_y - self.carve_depth * channel_profile;

        // Advected deterministic surface ripples along downstream flow
        let t = if time_secs.is_finite() { time_secs } else { 0.0 };
        let phase1 = (along - self.flow_speed * t) * 1.15 + lateral_dist * 0.45;
        let phase2 = (along - self.flow_speed * 0.72 * t) * 2.4 - lateral_dist * 0.9;
        let ripple_amp = 0.025 * (0.35 + 0.65 * self.turbulence_foam.clamp(0.0, 1.0)) * channel_profile;
        let ripple_y = ripple_amp * (phase1.sin() * 0.65 + phase2.sin() * 0.35);

        let dripple_ds =
            ripple_amp * (phase1.cos() * 0.65 * 1.15 + phase2.cos() * 0.35 * 2.4);
        let total_slope_s = slope_dy_ds + dripple_ds;

        // Surface normal tilted by channel slope and ripple gradient
        let normal = normalize_or_up([-dir[0] * total_slope_s, 1.0, -dir[1] * total_slope_s]);

        // Parabolic flow velocity: fastest in center, slower near banks
        let speed_here = self.flow_speed * (0.35 + 0.65 * channel_profile);
        let flow_velocity = [
            dir[0] * speed_here,
            slope_dy_ds * speed_here,
            dir[1] * speed_here,
        ];

        // Foam increases along steep rapids and near shallow banks
        let bank_shear = smoothstep(0.55, 1.0, cross_norm) * 0.35;
        let slope_foam = (slope_dy_ds.abs() * 3.0).clamp(0.0, 0.5);
        let foam_density =
            (self.turbulence_foam.clamp(0.0, 1.0) * 0.5 + bank_shear + slope_foam).clamp(0.0, 1.0);

        Some(RiverSegmentSample {
            blend_weight,
            surface_height: base_surface_y + ripple_y,
            carved_bed_height,
            normal,
            flow_velocity,
            foam_density,
        })
    }
}

// ============================================================================
// 3. Local FluxFluid Shallow-Water Override Basin
// ============================================================================

/// Local FluxFluid shallow-water simulation basin wrapping [`ShallowWaterGrid`] with smooth
/// domain-border blending and top override priority.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalFluxBasin {
    /// Underlying conservative staggered-flux shallow-water grid.
    pub grid: ShallowWaterGrid,
    /// Width of the smooth border blend rim in world meters (`>= 0.05`).
    pub border_blend_m: f32,
    /// Priority tie-breaker when multiple local basins overlap (higher wins).
    pub priority: u32,
}

/// Evaluated local FluxFluid basin sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxBasinSample {
    /// Smooth interior weight in `[0.0, 1.0]` (`1.0` in core, `0.0` at outer edge).
    pub blend_weight: f32,
    /// Water surface elevation in meters.
    pub height: f32,
    /// Unit surface normal.
    pub normal: [f32; 3],
    /// Horizontal flow velocity `[vx, 0.0, vz]` derived from staggered face fluxes.
    pub flow_velocity: [f32; 3],
    /// Shoreline / impact foam density in `[0.0, 1.0]`.
    pub foam_density: f32,
}

impl LocalFluxBasin {
    /// Wrap a [`ShallowWaterGrid`] in a local override basin with `border_blend_m` transition rim.
    #[must_use]
    pub fn new(grid: ShallowWaterGrid, border_blend_m: f32) -> Self {
        Self {
            grid,
            border_blend_m: border_blend_m.max(0.05),
            priority: 1,
        }
    }

    /// World-space `[min_x, max_x, min_z, max_z]` footprint of this basin.
    #[must_use]
    pub fn world_bounds_xz(&self) -> [f32; 4] {
        let min_x = self.grid.origin_xz.x;
        let min_z = self.grid.origin_xz.y;
        let max_x = min_x + (self.grid.width.saturating_sub(1) as f32) * self.grid.cell_size;
        let max_z = min_z + (self.grid.height.saturating_sub(1) as f32) * self.grid.cell_size;
        [min_x, max_x, min_z, max_z]
    }

    /// Evaluate the basin at world `(x, z)`, returning `None` outside the grid footprint.
    #[must_use]
    pub fn evaluate(&self, x: f32, z: f32) -> Option<FluxBasinSample> {
        let (elev, normal_v, foam) = self.grid.sample_world(x, z)?;
        let bounds = self.world_bounds_xz();
        let edge_dist = (x - bounds[0])
            .min(bounds[1] - x)
            .min(z - bounds[2])
            .min(bounds[3] - z)
            .max(0.0);

        let blend_weight = smoothstep(0.0, self.border_blend_m.max(0.05), edge_dist);
        if blend_weight <= 1e-5 {
            return None;
        }

        // Convert staggered volume flux q = h * v into velocity v = q / max(h, 0.05)
        let flux = self.grid.sample_flux_world(x, z).unwrap_or(Vec2::ZERO);
        let gx = (((x - self.grid.origin_xz.x) / self.grid.cell_size).round() as usize)
            .min(self.grid.width - 1);
        let gz = (((z - self.grid.origin_xz.y) / self.grid.cell_size).round() as usize)
            .min(self.grid.height - 1);
        let depth = self.grid.water_depth[gz * self.grid.width + gx].max(0.05);
        let vel_x = flux.x / depth;
        let vel_z = flux.y / depth;

        Some(FluxBasinSample {
            blend_weight,
            height: elev,
            normal: normalize_or_up([normal_v.x, normal_v.y, normal_v.z]),
            flow_velocity: [vel_x, 0.0, vel_z],
            foam_density: foam.clamp(0.0, 1.0),
        })
    }
}

// ============================================================================
// 4. Unified Fluid World & Deterministic Buoyancy Query
// ============================================================================

/// Result of a unified buoyancy probe query against any [`SampleFluidSurface`] implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidBuoyancyQuery {
    /// Underlying fluid surface sample at the probe's XZ location.
    pub surface: FluidSurfaceSample,
    /// Positive submersion depth below the fluid surface (`0.0` when dry).
    pub submersion_depth: f32,
    /// Normalized probe submersion fraction in `[0.0, 1.0]`.
    pub submerged_fraction: f32,
    /// Upward hydrostatic buoyancy force `[fx, fy, fz]` in Newtons.
    pub buoyancy_force: [f32; 3],
    /// Flow-coupled hydrodynamic drag force `[fx, fy, fz]` in Newtons.
    pub drag_force: [f32; 3],
}

/// Unified Convergence fluid world compositing 6-cascade ocean, procedural rivers, and local
/// FluxFluid shallow-water override basins behind [`SampleFluidSurface`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnifiedFluidWorld {
    /// Global 6-cascade spectral ocean wave field.
    pub ocean: OceanCascade6,
    /// Procedural river channels blended smoothly into the ocean.
    pub rivers: Vec<RiverFlowSegment>,
    /// Local FluxFluid shallow-water override pools (highest priority).
    pub flux_basins: Vec<LocalFluxBasin>,
}

impl UnifiedFluidWorld {
    /// Create a new unified fluid world with the given 6-cascade ocean baseline.
    #[must_use]
    pub fn new(ocean: OceanCascade6) -> Self {
        Self {
            ocean,
            rivers: Vec::new(),
            flux_basins: Vec::new(),
        }
    }

    /// Add a procedural river segment to the world.
    pub fn add_river(&mut self, segment: RiverFlowSegment) {
        self.rivers.push(segment);
    }

    /// Add a local FluxFluid shallow-water override basin to the world.
    pub fn add_flux_basin(&mut self, basin: LocalFluxBasin) {
        self.flux_basins.push(basin);
    }

    /// Query the deepest carved riverbed elevation at `world_xz` if inside any river channel.
    #[must_use]
    pub fn sample_river_carve_bed_y(&self, world_xz: [f32; 2], time_secs: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        for seg in &self.rivers {
            if let Some(ev) = seg.evaluate(world_xz, time_secs) {
                best = Some(match best {
                    Some(prev) => prev.min(ev.carved_bed_height),
                    None => ev.carved_bed_height,
                });
            }
        }
        best
    }

    fn sample_river(&self, xz: [f32; 2], time_secs: f32) -> Option<RiverSegmentSample> {
        let mut active = self.rivers.iter().filter_map(|segment| {
            segment
                .evaluate(xz, time_secs)
                .map(|sample| (segment, sample))
        });
        let first = active.next()?;
        let Some(second) = active.next() else {
            return Some(first.1);
        };
        let mut reaches = vec![first, second];
        reaches.extend(active);

        // Start with the strongest reach (keeping input priority at a tie),
        // then gather just its connected component among the active reaches.
        let mut strongest = 0;
        for (i, (_, sample)) in reaches.iter().enumerate().skip(1) {
            if sample.blend_weight > reaches[strongest].1.blend_weight {
                strongest = i;
            }
        }
        reaches.swap(0, strongest);
        let mut connected = 1;
        let mut visited = 0;
        while visited < connected {
            let reach = reaches[visited].0;
            let first_unlinked = connected;
            for candidate in first_unlinked..reaches.len() {
                if reach.joins(reaches[candidate].0) {
                    reaches.swap(connected, candidate);
                    connected += 1;
                }
            }
            visited += 1;
        }

        // Weight every adjoining reach by its smooth bank/cap falloff.
        // Keep the strongest coverage for the outer river-to-ocean blend.
        let mut combined = reaches[0].1;
        let mut total_weight = combined.blend_weight;
        for (_, sample) in reaches.into_iter().take(connected).skip(1) {
            total_weight += sample.blend_weight;
            let w = sample.blend_weight / total_weight;
            combined.surface_height = lerp_f32(combined.surface_height, sample.surface_height, w);
            combined.normal = lerp_vec3(combined.normal, sample.normal, w);
            combined.flow_velocity = lerp_vec3(combined.flow_velocity, sample.flow_velocity, w);
            combined.foam_density = lerp_f32(combined.foam_density, sample.foam_density, w);
        }
        if connected > 1 {
            combined.normal = normalize_or_up(combined.normal);
        }
        Some(combined)
    }

    /// Perform a deterministic buoyancy and hydrodynamic drag query for a spherical probe of
    /// `probe_radius` (m) at `world_pos` moving at `body_velocity` (m/s).
    #[must_use]
    pub fn query_buoyancy_probe(
        &self,
        world_pos: [f32; 3],
        body_velocity: [f32; 3],
        time_secs: f32,
        probe_radius: f32,
        fluid_density: f32,
        linear_drag: f32,
    ) -> FluidBuoyancyQuery {
        let surface = self.sample_fluid_surface(world_pos, time_secs);
        let radius = probe_radius.max(0.05);
        let h_sub = (surface.height - (world_pos[1] - radius)).clamp(0.0, 2.0 * radius);
        let sphere_volume = (4.0 / 3.0) * std::f32::consts::PI * radius * radius * radius;
        let displaced_volume = if h_sub <= 0.0 {
            0.0
        } else if h_sub >= 2.0 * radius {
            sphere_volume
        } else {
            std::f32::consts::PI * h_sub * h_sub * (3.0 * radius - h_sub) / 3.0
        };
        let submerged_fraction = (displaced_volume / sphere_volume.max(1e-6)).clamp(0.0, 1.0);

        if submerged_fraction <= 0.0 {
            return FluidBuoyancyQuery {
                surface,
                submersion_depth: 0.0,
                submerged_fraction: 0.0,
                buoyancy_force: [0.0, 0.0, 0.0],
                drag_force: [0.0, 0.0, 0.0],
            };
        }

        let submersion_depth = h_sub;
        let buoyancy_mag = fluid_density.max(1.0) * self.ocean.gravity * displaced_volume;
        // Buoyancy acts primarily vertically (+Y), slightly tilted by wave slope normal
        let buoyancy_force = [
            surface.normal[0] * buoyancy_mag * 0.15,
            buoyancy_mag,
            surface.normal[2] * buoyancy_mag * 0.15,
        ];

        // Relative velocity between fluid flow and moving body
        let rel_vel = [
            surface.flow_velocity[0] - body_velocity[0],
            surface.flow_velocity[1] - body_velocity[1],
            surface.flow_velocity[2] - body_velocity[2],
        ];
        let drag_coeff = linear_drag.max(0.0) * submerged_fraction;
        let drag_force = [
            rel_vel[0] * drag_coeff,
            rel_vel[1] * drag_coeff,
            rel_vel[2] * drag_coeff,
        ];

        FluidBuoyancyQuery {
            surface,
            submersion_depth,
            submerged_fraction,
            buoyancy_force,
            drag_force,
        }
    }
}

impl SampleFluidSurface for UnifiedFluidWorld {
    fn sample_fluid_surface(&self, world_pos: [f32; 3], time_secs: f32) -> FluidSurfaceSample {
        let x = world_pos[0];
        let z = world_pos[2];

        // 1. Base layer: infinite 6-cascade spectral ocean
        let mut out = self.ocean.sample_ocean(x, z, time_secs);

        // 2. River layer: join connected reaches before the bank/estuary blend.
        if let Some(river) = self.sample_river([x, z], time_secs) {
            let w = river.blend_weight;
            out.height = lerp_f32(out.height, river.surface_height, w);
            out.normal = normalize_or_up(lerp_vec3(out.normal, river.normal, w));
            out.flow_velocity = lerp_vec3(out.flow_velocity, river.flow_velocity, w);
            out.foam_density = lerp_f32(out.foam_density, river.foam_density, w).clamp(0.0, 1.0);
            if w >= 0.5 {
                out.domain = FluidDomain::River;
            }
        }

        // 3. Local FluxFluid shallow-water override basin (highest priority)
        let mut best_basin: Option<(u32, FluxBasinSample)> = None;
        for basin in &self.flux_basins {
            if let Some(sample) = basin.evaluate(x, z) {
                let take = match best_basin {
                    Some((prev_prio, prev_s)) => {
                        basin.priority > prev_prio
                            || (basin.priority == prev_prio
                                && sample.blend_weight > prev_s.blend_weight)
                    }
                    None => true,
                };
                if take {
                    best_basin = Some((basin.priority, sample));
                }
            }
        }
        if let Some((_, basin)) = best_basin {
            let w = basin.blend_weight;
            out.height = lerp_f32(out.height, basin.height, w);
            out.normal = normalize_or_up(lerp_vec3(out.normal, basin.normal, w));
            out.flow_velocity = lerp_vec3(out.flow_velocity, basin.flow_velocity, w);
            out.foam_density = lerp_f32(out.foam_density, basin.foam_density, w).clamp(0.0, 1.0);
            if w >= 0.5 {
                out.domain = FluidDomain::LocalFluxPool;
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocean_6_cascade_continuity_and_unit_normal() {
        let ocean = OceanCascade6::storm_swell(1.5);
        assert_eq!(ocean.cascades.len(), 6);

        let mut max_step_delta = 0.0_f32;
        let mut saw_foam = false;
        let mut prev_h: Option<f32> = None;

        for i in 0..240 {
            let x = i as f32 * 0.45;
            let z = i as f32 * 0.22;
            let sample = ocean.sample_fluid_surface([x, 0.0, z], 4.25);

            assert_eq!(sample.domain, FluidDomain::Ocean);
            assert!(sample.height.is_finite());
            assert!((0.0..=1.0).contains(&sample.foam_density));
            if sample.foam_density > 0.01 {
                saw_foam = true;
            }

            let n_len = (sample.normal[0] * sample.normal[0]
                + sample.normal[1] * sample.normal[1]
                + sample.normal[2] * sample.normal[2])
                .sqrt();
            assert!(
                (n_len - 1.0).abs() < 1e-4,
                "ocean normal must be unit length, got {n_len}"
            );
            assert!(sample.normal[1] > 0.0, "ocean normal must point upward");

            if let Some(ph) = prev_h {
                let delta = (sample.height - ph).abs();
                max_step_delta = max_step_delta.max(delta);
            }
            prev_h = Some(sample.height);
        }

        assert!(
            max_step_delta < 0.35,
            "6-cascade ocean surface must be spatially continuous, max step delta={max_step_delta}"
        );
        assert!(
            saw_foam,
            "storm_swell 6-cascade ocean should produce deterministic Jacobian crest foam"
        );

        // Determinism check
        let a = ocean.sample_fluid_surface([12.3, 0.0, -7.8], 9.5);
        let b = ocean.sample_fluid_surface([12.3, 0.0, -7.8], 9.5);
        assert_eq!(a, b);
    }

    #[test]
    fn river_flow_velocity_and_smooth_ocean_to_river_blend() {
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        let river = RiverFlowSegment::new(
            [0.0, 0.0],
            [100.0, 0.0],
            6.0,
            2.0,
            6.0, // half_width
            4.0, // bank_blend_width
            2.5, // carve_depth
            4.5, // flow_speed m/s
        );
        world.add_river(river);

        // Center of river at x = 50 -> surface ~ 4.0m, downstream velocity along +X
        let center = world.sample_fluid_surface([50.0, 0.0, 0.0], 2.0);
        assert_eq!(center.domain, FluidDomain::River);
        assert!((center.height - 4.0).abs() < 0.1);
        assert!(
            center.flow_velocity[0] > 4.0,
            "expected strong +X downstream flow, got {:?}",
            center.flow_velocity
        );
        assert!(center.flow_velocity[2].abs() < 1e-4);

        let bed_y = world
            .sample_river_carve_bed_y([50.0, 0.0], 2.0)
            .expect("river center must have carved bed");
        assert!(
            (bed_y - (4.0 - 2.5)).abs() < 1e-3,
            "expected carved bed near 1.5m, got {bed_y}"
        );

        // Transect across the bank blend zone from z = 6.0 (edge of core) to z = 11.0 (open ocean)
        let mut prev_h = center.height;
        let mut prev_vx = center.flow_velocity[0];
        for step in 1..=20 {
            let z = 6.0 + (step as f32) * 0.25;
            let s = world.sample_fluid_surface([50.0, 0.0, z], 2.0);
            assert!(
                s.height <= prev_h + 0.05,
                "height should decrease smoothly from river to ocean (z={z}, h={}, prev={prev_h})",
                s.height
            );
            assert!(
                s.flow_velocity[0] <= prev_vx + 1e-3,
                "downstream flow should taper smoothly across bank (z={z})"
            );
            prev_h = s.height;
            prev_vx = s.flow_velocity[0];
        }

        // Far outside river bank -> pure ocean
        let ocean_side = world.sample_fluid_surface([50.0, 0.0, 12.0], 2.0);
        assert_eq!(ocean_side.domain, FluidDomain::Ocean);
        assert!(ocean_side.height.abs() < 1e-5);
        assert!(ocean_side.flow_velocity[0].abs() < 1e-5);
    }

    #[test]
    fn connected_river_bends_turn_current_continuously() {
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        let inlet = RiverFlowSegment::new([0.0, 0.0], [20.0, 0.0], 3.0, 2.0, 4.0, 3.0, 2.0, 3.0);
        let outlet = RiverFlowSegment::new([20.0, 0.0], [20.0, 20.0], 2.0, 1.0, 4.0, 3.0, 2.0, 3.0);
        world.add_river(inlet);
        world.add_river(outlet);
        let sample = |x, z| world.sample_fluid_surface([x, 0.0, z], 1.0);
        let upstream = sample(10.0, 0.0).flow_velocity;
        let at_joint = sample(20.0, 0.0).flow_velocity;
        let downstream = sample(20.0, 10.0).flow_velocity;
        assert!(upstream[0] > 2.9 && upstream[2].abs() < 1e-5);
        assert!(at_joint[0] > 1.0 && at_joint[2] > 1.0);
        assert!(downstream[0].abs() < 1e-5 && downstream[2] > 2.9);

        for x in [20.0, 21.0] {
            let mut last = sample(x, 0.0);
            for step in 1..=800 {
                let z = step as f32 * 0.01;
                let next = sample(x, z);
                let delta = Vec3::from(next.flow_velocity) - Vec3::from(last.flow_velocity);
                assert!(
                    delta.length() < 0.05,
                    "abrupt current at ({x}, {z}): {delta}"
                );
                assert!((next.height - last.height).abs() < 0.01);
                assert!((Vec3::from(next.normal).length() - 1.0).abs() < 1e-5);
                assert!((0.0..=1.0).contains(&next.foam_density));
                last = next;
            }
        }
    }

    #[test]
    fn crossed_and_stacked_rivers_keep_reach_priority() {
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        let primary = RiverFlowSegment::new([0.0, 0.0], [20.0, 0.0], 3.0, 2.0, 4.0, 3.0, 2.0, 3.0);
        world.add_river(primary);
        for (x, z, other) in [
            (
                10.0,
                0.0,
                RiverFlowSegment::new([10.0, -10.0], [10.0, 10.0], 3.0, 2.0, 4.0, 3.0, 2.0, 3.0),
            ),
            (
                20.0,
                0.0,
                RiverFlowSegment::new([20.0, 0.0], [20.0, 20.0], 0.5, 0.0, 4.0, 3.0, 2.0, 3.0),
            ),
        ] {
            let before_overlap = world.sample_fluid_surface([x, 0.0, z], 1.0);
            world.add_river(other);
            assert_eq!(world.sample_fluid_surface([x, 0.0, z], 1.0), before_overlap);
            assert!(world.rivers.pop().is_some());
        }
    }

    #[test]
    fn local_flux_basin_override_priority_and_border_blend() {
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        // Add a river passing through x in [0, 60], z = 0 at y = 3.0m
        world.add_river(RiverFlowSegment::new(
            [0.0, 0.0],
            [60.0, 0.0],
            3.0,
            3.0,
            8.0,
            3.0,
            2.0,
            2.5,
        ));

        // Add a local FluxFluid shallow-water pool centered over [20..40, -10..10] at elevation 5.5m
        let mut grid = ShallowWaterGrid::new(21, 21, 1.0, Vec2::new(20.0, -10.0), 1.5);
        for z in 0..grid.height {
            for x in 0..grid.width {
                grid.set_bed_height(x, z, 4.0);
            }
        }
        // Add a central water splash and step the conservative SWE solver
        grid.add_water_splat(10, 10, 3.0, 0.8);
        grid.step(0.05);

        let basin = LocalFluxBasin::new(grid, 2.5);
        world.add_flux_basin(basin);

        // Inside basin core (30, 0): must override river with LocalFluxPool and elevation > 5.5m
        let core = world.sample_fluid_surface([30.0, 0.0, 0.0], 1.0);
        assert_eq!(core.domain, FluidDomain::LocalFluxPool);
        assert!(
            core.height > 5.4,
            "local FluxFluid basin should override river height (3.0m) with pool height (>5.4m), got {}",
            core.height
        );

        // Near basin border (20.8, 0): smoothly blended between river (3.0m) and basin (5.5m)
        let border = world.sample_fluid_surface([20.8, 0.0, 0.0], 1.0);
        assert!(
            border.height > 3.1 && border.height < core.height - 0.5,
            "border height should smoothly interpolate between river and pool, got {}",
            border.height
        );

        // Outside basin (10.0, 0.0): reverts to river
        let upstream = world.sample_fluid_surface([10.0, 0.0, 0.0], 1.0);
        assert_eq!(upstream.domain, FluidDomain::River);
        assert!((upstream.height - 3.0).abs() < 0.1);
    }

    #[test]
    fn deterministic_buoyancy_query_across_all_three_domains() {
        let mut world = UnifiedFluidWorld::new(OceanCascade6::calm_coastal(0.0));
        world.add_river(RiverFlowSegment::new(
            [100.0, 0.0],
            [180.0, 0.0],
            5.0,
            4.0,
            6.0,
            3.0,
            2.0,
            3.5,
        ));

        let mut pool_grid = ShallowWaterGrid::new(16, 16, 1.0, Vec2::new(250.0, -8.0), 2.0);
        for z in 0..pool_grid.height {
            for x in 0..pool_grid.width {
                pool_grid.set_bed_height(x, z, 8.0);
            }
        }
        world.add_flux_basin(LocalFluxBasin::new(pool_grid, 2.0));

        // 1. Ocean probe submerged at y = -0.3
        let q_ocean_1 = world.query_buoyancy_probe([10.0, -0.3, 5.0], [0.0, 0.0, 0.0], 3.0, 0.5, 1025.0, 40.0);
        let q_ocean_2 = world.query_buoyancy_probe([10.0, -0.3, 5.0], [0.0, 0.0, 0.0], 3.0, 0.5, 1025.0, 40.0);
        assert_eq!(q_ocean_1, q_ocean_2);
        assert_eq!(q_ocean_1.surface.domain, FluidDomain::Ocean);
        assert!(q_ocean_1.submerged_fraction > 0.2);
        assert!(q_ocean_1.buoyancy_force[1] > 1000.0);

        // 2. River probe submerged at y = 4.2 -> upward buoyancy AND downstream +X drag
        let q_river = world.query_buoyancy_probe([140.0, 4.2, 0.0], [0.0, 0.0, 0.0], 3.0, 0.5, 1000.0, 50.0);
        assert_eq!(q_river.surface.domain, FluidDomain::River);
        assert!(q_river.buoyancy_force[1] > 1500.0);
        assert!(
            q_river.drag_force[0] > 50.0,
            "river current must exert downstream +X hydrodynamic drag, got {:?}",
            q_river.drag_force
        );

        // 3. Local FluxFluid pool probe submerged at y = 9.7 (surface is 10.0m)
        let q_pool = world.query_buoyancy_probe([258.0, 9.7, 0.0], [0.0, -1.0, 0.0], 3.0, 0.5, 1000.0, 50.0);
        assert_eq!(q_pool.surface.domain, FluidDomain::LocalFluxPool);
        assert!(q_pool.buoyancy_force[1] > 2000.0);
        assert!(q_pool.drag_force[1] > 0.0, "downward velocity must experience upward damping drag");
    }

    #[test]
    fn sample_water_over_bed_handles_dry_wet_threshold_and_non_finite() {
        let world = UnifiedFluidWorld::new(OceanCascade6::flat(1.0));

        // Dry bed above surface and within +0.002 m threshold -> None
        assert!(sample_water_over_bed(&world, 0.0, 0.0, 0.0, 1.2).is_none());
        assert!(sample_water_over_bed(&world, 0.0, 0.0, 0.0, 0.9985).is_none());
        assert!(sample_water_over_bed(&world, f32::NAN, 0.0, 0.0, 0.0).is_none());
        assert!(sample_water_over_bed(&world, 0.0, 0.0, 0.0, f32::INFINITY).is_none());

        // Submerged bed -> Some with exact depth = surface_height - bed_height_y
        let wet = sample_water_over_bed(&world, 4.0, -2.0, 1.5, 0.25)
            .expect("bed 0.75 m below flat 1.0 m ocean must return Some");
        assert!((wet.surface_height - 1.0).abs() < 1e-6);
        assert!((wet.depth - 0.75).abs() < 1e-6);
        assert_eq!(wet.normal, [0.0, 1.0, 0.0]);
        assert_eq!(wet.wetness, 1.0);
        assert_eq!(wet.domain, FluidDomain::Ocean);

        // Non-finite sampler output -> None
        #[derive(Debug)]
        struct BadSampler;
        impl SampleFluidSurface for BadSampler {
            fn sample_fluid_surface(&self, _world_pos: [f32; 3], _time_secs: f32) -> FluidSurfaceSample {
                FluidSurfaceSample {
                    height: f32::NAN,
                    ..Default::default()
                }
            }
        }
        assert!(sample_water_over_bed(&BadSampler, 0.0, 0.0, 0.0, 0.0).is_none());
    }

    #[test]
    fn river_junction_rejects_non_finite_and_normalizes_steep_bends() {
        // Non-finite query coords or endpoints must not poison river blends with NaN.
        let mut world = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        world.add_river(RiverFlowSegment::new(
            [0.0, 0.0],
            [20.0, 0.0],
            3.0,
            2.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        world.add_river(RiverFlowSegment::new(
            [20.0, 0.0],
            [20.0, 20.0],
            2.0,
            1.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        let nan_q = world.sample_fluid_surface([f32::NAN, 0.0, 0.0], 0.0);
        assert!(nan_q.height.is_finite(), "NaN query leaked height={}", nan_q.height);
        assert!(Vec3::from(nan_q.flow_velocity).is_finite());
        assert!(nan_q.foam_density.is_finite());
        assert_eq!(nan_q.domain, FluidDomain::Ocean);

        let mut bad_endpoint = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        bad_endpoint.add_river(RiverFlowSegment::new(
            [0.0, 0.0],
            [20.0, 0.0],
            f32::NAN,
            2.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        bad_endpoint.add_river(RiverFlowSegment::new(
            [20.0, 0.0],
            [20.0, 20.0],
            2.0,
            1.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        let s_bad = bad_endpoint.sample_fluid_surface([20.0, 0.0, 0.0], 0.0);
        assert!(s_bad.height.is_finite(), "NaN endpoint leaked height={}", s_bad.height);
        assert!(Vec3::from(s_bad.flow_velocity).is_finite());
        assert!(s_bad.foam_density.is_finite());

        // Steep 90-degree bend must return a unit-length river normal before bank blending.
        let mut steep = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        steep.add_river(RiverFlowSegment::new(
            [0.0, 0.0],
            [10.0, 0.0],
            12.0,
            2.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        steep.add_river(RiverFlowSegment::new(
            [10.0, 0.0],
            [10.0, 10.0],
            2.0,
            -8.0,
            4.0,
            3.0,
            2.0,
            3.0,
        ));
        let r_mid = steep.sample_river([10.0, 0.0], 0.0).expect("steep bend sample");
        let nlen = Vec3::from(r_mid.normal).length();
        assert!(
            (nlen - 1.0).abs() < 1e-5,
            "connected river normal must be unit length, got {nlen}"
        );

        // Sharp 170-deg hairpin, zero-flow + zero-length, 3-reach chain, and Y-confluence stay finite.
        let mut hairpin = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        hairpin.add_river(RiverFlowSegment::new([0.0, 0.0], [20.0, 0.0], 3.0, 2.0, 4.0, 3.0, 2.0, 3.0));
        hairpin.add_river(RiverFlowSegment::new([20.0, 0.0], [0.0, 3.5], 2.0, 1.0, 4.0, 3.0, 2.0, 3.0));
        for step in 0..=200 {
            let s = hairpin.sample_fluid_surface([20.0 - step as f32 * 0.04, 0.0, step as f32 * 0.01], 0.5);
            assert!(s.height.is_finite() && Vec3::from(s.flow_velocity).is_finite());
            assert!((Vec3::from(s.normal).length() - 1.0).abs() < 1e-5);
            assert!((0.0..=1.0).contains(&s.foam_density));
        }

        let mut zero_flow = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        zero_flow.add_river(RiverFlowSegment::new([0.0, 0.0], [20.0, 0.0], 2.0, 2.0, 4.0, 3.0, 2.0, 0.0));
        zero_flow.add_river(RiverFlowSegment::new([20.0, 0.0], [20.0, 20.0], 2.0, 2.0, 4.0, 3.0, 2.0, 0.0));
        zero_flow.add_river(RiverFlowSegment::new([20.0, 0.0], [20.0, 0.0], 2.0, 2.0, 4.0, 3.0, 2.0, 0.0));
        let zf = zero_flow.sample_fluid_surface([20.0, 0.0, 0.0], 0.0);
        assert_eq!(zf.flow_velocity, [0.0, 0.0, 0.0]);
        assert!((Vec3::from(zf.normal).length() - 1.0).abs() < 1e-5);

        let mut chain = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        chain.add_river(RiverFlowSegment::new([0.0, 0.0], [10.0, 0.0], 4.0, 3.0, 4.0, 4.0, 2.0, 3.0));
        chain.add_river(RiverFlowSegment::new([10.0, 0.0], [12.0, 0.0], 3.0, 2.5, 4.0, 4.0, 2.0, 3.0));
        chain.add_river(RiverFlowSegment::new([12.0, 0.0], [12.0, 12.0], 2.5, 1.0, 4.0, 4.0, 2.0, 3.0));
        let sc = chain.sample_river([11.0, 0.0], 0.0).expect("3-reach chain");
        assert!((Vec3::from(sc.normal).length() - 1.0).abs() < 1e-5);
        assert!(sc.flow_velocity[0] > 0.5 && sc.flow_velocity[2] > 0.5);

        let mut confluence = UnifiedFluidWorld::new(OceanCascade6::flat(0.0));
        confluence.add_river(RiverFlowSegment::new([0.0, -10.0], [10.0, 0.0], 3.0, 2.0, 4.0, 3.0, 2.0, 2.0));
        confluence.add_river(RiverFlowSegment::new([0.0, 10.0], [10.0, 0.0], 3.0, 2.0, 4.0, 3.0, 2.0, 2.0));
        confluence.add_river(RiverFlowSegment::new([10.0, 0.0], [25.0, 0.0], 2.0, 1.0, 4.0, 3.0, 2.0, 4.0));
        let sy = confluence.sample_river([10.0, 0.0], 0.0).expect("Y-confluence");
        assert!((Vec3::from(sy.normal).length() - 1.0).abs() < 1e-5);
        assert!(sy.flow_velocity[2].abs() < 1e-4 && sy.flow_velocity[0] > 2.0);
    }
}
