// SPDX-License-Identifier: MPL-2.0
//! Headless Multi-Pontoon Spherical-Cap Buoyancy & Swimming Hysteresis (`MPL-2.0`).
//!
//! Clean-room Rust port of `BP_FluxBuoyancyComponent` (`DA_BuoyancyBoat`,
//! `DA_BuoyancyCrate`, `DA_BuoyancyRagdoll`) and `BP_FluxSwimmingComponent`:
//! - Exact analytical sphere-under-plane submerged cap volume
//!   $V(h) = \frac{\pi h^2 (3R - h)}{3}$ for $h \in [0, 2R]$.
//! - Anisotropic body-local directional drag (`map_resistance`) with optional
//!   quadratic velocity damping (`-area * drag * v * |v|`) or linear-in-`v`
//!   FluidFlux `AreaInFluid` drag.
//! - Wading / Swimming / Diving state machine with `1.45 m` / `1.30 m` depth
//!   hysteresis so characters at chest depth never flicker between modes.

use std::f32::consts::PI;

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Standard seawater density in `kg/m^3`.
pub const DEFAULT_SEAWATER_DENSITY_KG_M3: f32 = 1025.0;

/// Standard freshwater density in `kg/m^3`.
pub const DEFAULT_FRESHWATER_DENSITY_KG_M3: f32 = 1000.0;

/// Standard gravitational acceleration in `m/s^2`.
pub const DEFAULT_GRAVITY_M_S2: f32 = 9.81;

// ============================================================================
// 1. Analytical Sphere-Cap Submerged Volume & Area
// ============================================================================

/// Full sphere volume $\frac{4}{3} \pi R^3$ in `m^3`.
#[inline]
#[must_use]
pub fn sphere_volume(radius: f32) -> f32 {
    let r = radius.max(0.0);
    (4.0 / 3.0) * PI * r * r * r
}

/// Analytical submerged spherical-cap volume $V = \frac{\pi h^2 (3R - h)}{3}$
/// where `submerged_height = h` is measured upward from the bottom of the sphere
/// (`0.0` = dry, `2R` = fully submerged).
#[inline]
#[must_use]
pub fn sphere_cap_submerged_volume(submerged_height: f32, radius: f32) -> f32 {
    if !radius.is_finite() || radius <= 0.0 || !submerged_height.is_finite() {
        return 0.0;
    }
    let h = submerged_height.clamp(0.0, 2.0 * radius);
    if h <= 0.0 {
        return 0.0;
    }
    if h >= 2.0 * radius {
        return sphere_volume(radius);
    }
    PI * h * h * (3.0 * radius - h) / 3.0
}

/// Analytical submerged volume given signed plane distance
/// `plane_distance = sphere_center_y - fluid_surface_y` (matches FluidFlux
/// `GetSphereUnderPlaneVolume`: `<= -R` is full sphere, `>= R` is `0.0`).
#[inline]
#[must_use]
pub fn sphere_under_plane_volume(plane_distance: f32, radius: f32) -> f32 {
    if !plane_distance.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return 0.0;
    }
    sphere_cap_submerged_volume(radius - plane_distance, radius)
}

/// Wetted circular horizontal cross-section area $\pi (2Rh - h^2)$ at the
/// waterline for `h <= R`, saturating at $\pi R^2$ once past the equator
/// (plus FluidFlux `V^(2/3)` projected drag area helper).
#[inline]
#[must_use]
pub fn sphere_push_area(submerged_height: f32, radius: f32) -> f32 {
    if !radius.is_finite() || radius <= 0.0 || !submerged_height.is_finite() {
        return 0.0;
    }
    let h = submerged_height.clamp(0.0, 2.0 * radius);
    if h <= 0.0 {
        return 0.0;
    }
    if h >= radius {
        PI * radius * radius
    } else {
        PI * h * (2.0 * radius - h)
    }
}

/// FluidFlux `AreaInFluid = VolumeInFluid^(2/3)` approximation from
/// `BP_FluxBuoyancyComponent::UpdateBuoyancy`.
#[inline]
#[must_use]
pub fn fluidflux_area_in_fluid(submerged_volume: f32) -> f32 {
    if !submerged_volume.is_finite() || submerged_volume <= 0.0 {
        return 0.0;
    }
    submerged_volume.powf(2.0 / 3.0)
}

// ============================================================================
// 2. Headless Fluid Surface Sampling Contract
// ============================================================================

/// Dominant fluid simulation domain at a sampled world location.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FluidDomainKind {
    #[default]
    Ocean,
    River,
    LocalFluxPool,
}

/// Headless fluid surface query output consumed by buoyancy, swimming, and ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidSample {
    /// World-space water surface elevation (`+Y` up) in meters.
    pub surface_height: f32,
    /// Unit surface normal (`+Y` on still water).
    pub normal: Vec3,
    /// Fluid current / orbital velocity in `m/s`.
    pub flow_velocity: Vec3,
    /// Surface foam / turbulence density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Dominant fluid domain.
    pub domain: FluidDomainKind,
}

impl Default for FluidSample {
    fn default() -> Self {
        Self {
            surface_height: 0.0,
            normal: Vec3::Y,
            flow_velocity: Vec3::ZERO,
            foam_density: 0.0,
            domain: FluidDomainKind::Ocean,
        }
    }
}

/// Pure-Rust, zero-rendering trait for sampling a fluid surface in headless physics/ECS.
pub trait FluidSurfaceSampler: std::fmt::Debug + Send + Sync {
    /// Sample fluid surface elevation, normal, current velocity, and foam at `world_pos` and `time_secs`.
    fn sample_fluid(&self, world_pos: Vec3, time_secs: f32) -> FluidSample;
}

/// Hollow-barrel tube geometry query output for surfboards, boats, and swimmers inside plunging waves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidTubeSample {
    /// World-space elevation of the water trough/floor beneath the barrel pocket in meters.
    pub floor_y: f32,
    /// World-space elevation of the overhanging curling lip ceiling in meters.
    pub ceiling_y: f32,
    /// Vertical clearance between the queried point and the overhanging lip ceiling in meters.
    pub ceiling_gap: f32,
    /// Physical overhanging lip water thickness overhead in meters.
    pub lip_thickness: f32,
    /// Normalized barrel enclosure coverage in `[0.0, 1.0]` (`0.0` = open face, `1.0` = deep hollow tube).
    pub tube_cover: f32,
    /// `true` when the queried 3D position sits inside an open hollow air pocket beneath the curling lip.
    pub is_inside_air_pocket: bool,
    /// Unit inward surface normal pointing from the barrel wall into the hollow air cavity.
    pub inner_normal: Vec3,
}

impl Default for FluidTubeSample {
    fn default() -> Self {
        Self {
            floor_y: 0.0,
            ceiling_y: 0.0,
            ceiling_gap: 0.0,
            lip_thickness: 0.0,
            tube_cover: 0.0,
            is_inside_air_pocket: false,
            inner_normal: Vec3::Y,
        }
    }
}

/// Optional extension trait for [`FluidSurfaceSampler`] providers that also model 3D hollow curling barrels.
pub trait FluidTubeSampler: FluidSurfaceSampler {
    /// Sample hollow-barrel tube cavity geometry at `world_pos` and `time_secs`, returning `None`
    /// when no curling barrel exists or the fluid domain is single-valued.
    fn sample_tube(&self, _world_pos: Vec3, _time_secs: f32) -> Option<FluidTubeSample> {
        None
    }
}

/// Simple flat-plane fluid surface for deterministic headless unit tests & benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlatFluidSurface {
    pub surface_height: f32,
    pub flow_velocity: Vec3,
    pub domain: FluidDomainKind,
}

impl Default for FlatFluidSurface {
    fn default() -> Self {
        Self {
            surface_height: 0.0,
            flow_velocity: Vec3::ZERO,
            domain: FluidDomainKind::LocalFluxPool,
        }
    }
}

impl FluidSurfaceSampler for FlatFluidSurface {
    #[inline]
    fn sample_fluid(&self, _world_pos: Vec3, _time_secs: f32) -> FluidSample {
        FluidSample {
            surface_height: self.surface_height,
            normal: Vec3::Y,
            flow_velocity: self.flow_velocity,
            foam_density: 0.0,
            domain: self.domain,
        }
    }
}

impl FluidTubeSampler for FlatFluidSurface {}

/// Deterministic traveling sinusoidal swell sampler for pure-headless wave-response tests.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SineWaveFluidSurface {
    pub mean_height: f32,
    pub amplitude: f32,
    pub wavelength: f32,
    pub angular_freq: f32,
    pub flow_velocity: Vec3,
}

impl Default for SineWaveFluidSurface {
    fn default() -> Self {
        Self {
            mean_height: 0.0,
            amplitude: 0.35,
            wavelength: 12.0,
            angular_freq: 1.8,
            flow_velocity: Vec3::new(0.4, 0.0, 0.0),
        }
    }
}

impl FluidSurfaceSampler for SineWaveFluidSurface {
    #[inline]
    fn sample_fluid(&self, world_pos: Vec3, time_secs: f32) -> FluidSample {
        let k = (2.0 * PI) / self.wavelength.max(0.1);
        let phase = k * world_pos.x - self.angular_freq * time_secs;
        let (s, c) = phase.sin_cos();
        let slope_x = self.amplitude * k * c;
        FluidSample {
            surface_height: self.mean_height + self.amplitude * s,
            normal: Vec3::new(-slope_x, 1.0, 0.0).normalize_or_zero(),
            flow_velocity: self.flow_velocity,
            foam_density: (s * 0.5 + 0.5) * 0.25,
            domain: FluidDomainKind::Ocean,
        }
    }
}

impl FluidTubeSampler for SineWaveFluidSurface {}

// ============================================================================
// 3. Multi-Pontoon Buoyancy Solver (BP_FluxBuoyancyComponent)
// ============================================================================

/// Single spherical pontoon / bone probe (`BS_FluxBuoyancyPontoon`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyPontoon {
    /// Optional skeletal bone / socket identifier (`"None"` for rigid hull pontoons).
    pub socket: String,
    /// Offset in local body/bone space (meters, `+Y` up).
    pub offset: Vec3,
    /// Pontoon sphere radius (meters).
    pub radius: f32,
    /// Relative Archimedes buoyancy weight (default `1.0`).
    pub density_weight: f32,
    /// Relative hydrodynamic drag weight (default `1.0`).
    pub drag_weight: f32,
}

impl BuoyancyPontoon {
    #[must_use]
    pub fn rigid(offset: Vec3, radius: f32) -> Self {
        Self {
            socket: String::new(),
            offset,
            radius,
            density_weight: 1.0,
            drag_weight: 1.0,
        }
    }

    #[must_use]
    pub fn bone(socket: impl Into<String>, offset: Vec3, radius: f32) -> Self {
        Self {
            socket: socket.into(),
            offset,
            radius,
            density_weight: 1.0,
            drag_weight: 1.0,
        }
    }
}

/// Buoyancy preset / DataAsset configuration (`PDA_FluxBuoyancyData`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyConfig {
    /// Spherical pontoons distributed across the hull or skeleton.
    pub pontoons: Vec<BuoyancyPontoon>,
    /// Nominal body-to-fluid relative density factor (`0.24` boat, `0.8` crate/ragdoll).
    pub body_density: f32,
    /// Fluid density in `kg/m^3` (`1025.0` seawater, `1000.0` freshwater).
    pub fluid_density: f32,
    /// Gravity acceleration magnitude in `m/s^2`.
    pub gravity: f32,
    /// Global drag coefficient scalar (`0.1` boat, `0.005` crate, `0.017` ragdoll).
    pub drag: f32,
    /// Anisotropic local-space drag multipliers `[forward_x, vertical_y, lateral_z]`.
    pub drag_axes: Vec3,
    /// Whether to use quadratic velocity drag `v * |v|` (true) or linear FluidFlux drag (false).
    pub quadratic_drag: bool,
    /// Fluid current coupling scale (`DataAsset.Current`, default `1.0`).
    pub current_scale: f32,
    /// Angular damping applied when submerged.
    pub angular_drag: f32,
    /// Reference data-asset mass in `kg`.
    pub reference_mass: f32,
    /// Local center of mass offset in meters.
    pub center_of_mass: Vec3,
}

impl Default for BuoyancyConfig {
    fn default() -> Self {
        Self::crate_preset()
    }
}

impl BuoyancyConfig {
    /// `DA_BuoyancyBoat` 5-pontoon boat preset converted from UE cm to Foreplay meters (`+Y` up).
    #[must_use]
    pub fn boat_5_pontoon() -> Self {
        let mut center = BuoyancyPontoon::rigid(Vec3::new(-0.30, 0.50, 0.0), 1.20);
        center.density_weight = 0.05;
        center.drag_weight = 0.5;
        Self {
            pontoons: vec![
                BuoyancyPontoon::rigid(Vec3::new(1.10, 0.50, 0.60), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(-1.90, 0.50, 0.80), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(1.15, 0.50, -0.60), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(-1.90, 0.50, -0.80), 0.70),
                center,
            ],
            body_density: 0.24,
            fluid_density: DEFAULT_SEAWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.1,
            drag_axes: Vec3::new(0.15, 1.0, 0.5),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.8,
            reference_mass: 6108.93,
            center_of_mass: Vec3::new(-0.3823, 0.50, 0.0),
        }
    }

    /// `DA_BuoyancyCrate` single-pontoon crate preset converted from UE cm to meters.
    #[must_use]
    pub fn crate_preset() -> Self {
        Self {
            pontoons: vec![BuoyancyPontoon::rigid(Vec3::new(0.0, 0.05, 0.0), 0.70)],
            body_density: 0.8,
            fluid_density: DEFAULT_FRESHWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.005,
            drag_axes: Vec3::ONE,
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.2,
            reference_mass: 1436.75,
            center_of_mass: Vec3::ZERO,
        }
    }

    /// 8-corner wooden crate preset (`BP_FluxCrate_C`) with overlapping upper/lower corner
    /// spherical pontoons for smooth waterline righting torque and bobbing across arbitrary scales.
    #[must_use]
    pub fn crate_8_corner(half_extents: Vec3) -> Self {
        let hx_raw = if half_extents.x.is_finite() {
            half_extents.x.abs().max(0.1)
        } else {
            0.5
        };
        let hy_raw = if half_extents.y.is_finite() {
            half_extents.y.abs().max(0.1)
        } else {
            0.5
        };
        let hz_raw = if half_extents.z.is_finite() {
            half_extents.z.abs().max(0.1)
        } else {
            0.5
        };

        let hx = hx_raw * 0.76;
        let hy = hy_raw * 0.52;
        let hz = hz_raw * 0.76;
        let avg_h = (hx_raw + hy_raw + hz_raw) / 3.0;
        // Radius exceeds `hy` so upper & lower corner spheres overlap across the waterline with no deadband.
        let r = (0.68 * avg_h).max(0.58 * hy_raw);

        let mut pontoons = Vec::with_capacity(8);
        for sx in [-1.0_f32, 1.0] {
            for sy in [-1.0_f32, 1.0] {
                for sz in [-1.0_f32, 1.0] {
                    pontoons.push(BuoyancyPontoon::rigid(
                        Vec3::new(sx * hx, sy * hy, sz * hz),
                        r,
                    ));
                }
            }
        }

        let total_vol = 8.0 * sphere_volume(r);
        let body_density = 0.52;
        let fluid_density = DEFAULT_SEAWATER_DENSITY_KG_M3;
        let reference_mass = (total_vol * fluid_density * body_density).max(1.0);
        let avg_side = avg_h * 2.0;

        Self {
            pontoons,
            body_density,
            fluid_density,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.42,
            drag_axes: Vec3::new(0.9, 1.35, 0.9),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: (1.1 * avg_side * avg_side).clamp(0.15, 2.5),
            reference_mass,
            center_of_mass: Vec3::new(0.0, -0.16 * hy_raw, 0.0),
        }
    }

    /// `DA_BuoyancyRagdoll` 8-bone skeletal pontoon preset converted from UE cm to meters.
    #[must_use]
    pub fn ragdoll_8_bone() -> Self {
        Self {
            pontoons: vec![
                BuoyancyPontoon::bone("spine_02", Vec3::ZERO, 0.40),
                BuoyancyPontoon::bone("neck_01", Vec3::new(0.0, 0.10, 0.0), 0.30),
                BuoyancyPontoon::bone("lowerarm_l", Vec3::ZERO, 0.17),
                BuoyancyPontoon::bone("lowerarm_r", Vec3::ZERO, 0.17),
                BuoyancyPontoon::bone("thigh_l", Vec3::ZERO, 0.205),
                BuoyancyPontoon::bone("thigh_r", Vec3::ZERO, 0.205),
                BuoyancyPontoon::bone("calf_l", Vec3::ZERO, 0.18),
                BuoyancyPontoon::bone("calf_r", Vec3::ZERO, 0.18),
            ],
            body_density: 0.8,
            fluid_density: DEFAULT_FRESHWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.017,
            drag_axes: Vec3::new(0.5, 1.0, 0.5),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.5,
            reference_mass: 543.37,
            center_of_mass: Vec3::ZERO,
        }
    }
}

/// Rigid-body kinematic state for multi-pontoon buoyancy integration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBuoyancyState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub inertia_diag: Vec3,
}

impl Default for RigidBuoyancyState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 500.0,
            inertia_diag: Vec3::new(400.0, 600.0, 400.0),
        }
    }
}

/// Output forces, torques, and submerged telemetry from evaluating a [`BuoyancyConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyStepOutcome {
    pub buoyancy_force: Vec3,
    pub drag_force: Vec3,
    pub total_force: Vec3,
    pub total_torque: Vec3,
    pub total_submerged_volume: f32,
    pub submerged_fraction: f32,
    pub submerged_pontoons: usize,
}

/// Transform `velocity` into body-local space, scale by anisotropic `resistance_axes`,
/// and rotate back to world space (`BP_FluxBuoyancyComponent::MapResistance`).
#[inline]
#[must_use]
pub fn map_directional_resistance(rotation: Quat, velocity: Vec3, resistance_axes: Vec3) -> Vec3 {
    if (resistance_axes - Vec3::ONE).length_squared() <= 1e-6 {
        return velocity;
    }
    let local_v = rotation.conjugate() * velocity;
    rotation * (local_v * resistance_axes)
}

fn evaluate_pontoon_buoyancy_with_fn<F>(
    config: &BuoyancyConfig,
    body: &RigidBuoyancyState,
    bone_world_poses: Option<&[(Vec3, Quat)]>,
    sample_fn: &mut F,
) -> (BuoyancyStepOutcome, f32, [f32; 2])
where
    F: FnMut(Vec3) -> FluidSample,
{
    if config.pontoons.is_empty() {
        return (BuoyancyStepOutcome::default(), body.position.y, [0.0, 0.0]);
    }

    let mut buoyancy_force = Vec3::ZERO;
    let mut drag_force = Vec3::ZERO;
    let mut total_torque = Vec3::ZERO;
    let mut total_submerged_volume = 0.0_f32;
    let mut total_capacity = 0.0_f32;
    let mut submerged_pontoons = 0usize;
    let mut surface_sum = 0.0_f32;
    let mut flow_sum_x = 0.0_f32;
    let mut flow_sum_z = 0.0_f32;

    let com_world = body.position + (body.rotation * config.center_of_mass);

    for (idx, pontoon) in config.pontoons.iter().enumerate() {
        let r = pontoon.radius.max(0.01);
        total_capacity += sphere_volume(r);

        let world_pos = if let Some(poses) = bone_world_poses.and_then(|p| p.get(idx)) {
            poses.0 + (poses.1 * pontoon.offset)
        } else {
            body.position + (body.rotation * pontoon.offset)
        };
        let arm = world_pos - com_world;

        let sample = sample_fn(world_pos);
        surface_sum += sample.surface_height;
        flow_sum_x += sample.flow_velocity.x;
        flow_sum_z += sample.flow_velocity.z;

        let h_sub = (sample.surface_height - (world_pos.y - r)).clamp(0.0, 2.0 * r);
        let vol = sphere_cap_submerged_volume(h_sub, r);
        if vol <= 0.0 {
            continue;
        }

        submerged_pontoons += 1;
        total_submerged_volume += vol;

        // Archimedes lift: rho * g * V_sub * density_weight
        let lift_mag = config.fluid_density.max(1.0)
            * config.gravity.max(0.0)
            * vol
            * pontoon.density_weight.max(0.0);
        let f_buoy = Vec3::Y * lift_mag;

        // Relative velocity at pontoon arm (body motion minus fluid current)
        let point_vel = body.linear_velocity + body.angular_velocity.cross(arm);
        let rel_vel = point_vel - (sample.flow_velocity * config.current_scale);
        let mapped_vel = map_directional_resistance(body.rotation, rel_vel, config.drag_axes);

        let area = fluidflux_area_in_fluid(vol);
        let f_drag = if config.quadratic_drag {
            let speed = rel_vel.length();
            -mapped_vel
                * (0.5
                    * config.fluid_density.max(1.0)
                    * area
                    * pontoon.drag_weight.max(0.0)
                    * config.drag.max(0.0)
                    * speed)
        } else {
            -mapped_vel
                * (config.fluid_density.max(1.0)
                    * area
                    * pontoon.drag_weight.max(0.0)
                    * config.drag.max(0.0))
        };

        let f_total = f_buoy + f_drag;
        buoyancy_force += f_buoy;
        drag_force += f_drag;
        total_torque += arm.cross(f_total);
    }

    let submerged_fraction = if total_capacity > 1e-6 {
        (total_submerged_volume / total_capacity).clamp(0.0, 1.0)
    } else {
        0.0
    };

    if submerged_fraction > 0.0 {
        total_torque -= body.angular_velocity * (config.angular_drag * submerged_fraction * body.mass);
    }

    let inv_count = 1.0 / (config.pontoons.len() as f32);
    let outcome = BuoyancyStepOutcome {
        buoyancy_force,
        drag_force,
        total_force: buoyancy_force + drag_force,
        total_torque,
        total_submerged_volume,
        submerged_fraction,
        submerged_pontoons,
    };
    (
        outcome,
        surface_sum * inv_count,
        [flow_sum_x * inv_count, flow_sum_z * inv_count],
    )
}

/// Evaluate exact spherical-cap buoyancy lift + anisotropic hydrodynamic drag across all
/// pontoons against any [`FluidSurfaceSampler`].
#[must_use]
pub fn evaluate_pontoon_buoyancy<S: FluidSurfaceSampler + ?Sized>(
    config: &BuoyancyConfig,
    body: &RigidBuoyancyState,
    sampler: &S,
    time_secs: f32,
    bone_world_poses: Option<&[(Vec3, Quat)]>,
) -> BuoyancyStepOutcome {
    evaluate_pontoon_buoyancy_with_fn(config, body, bone_world_poses, &mut |world_pos| {
        sampler.sample_fluid(world_pos, time_secs)
    })
    .0
}

/// Integrate `body` forward by `dt` seconds under gravity + multi-pontoon buoyancy & drag.
pub fn step_pontoon_buoyancy<S: FluidSurfaceSampler + ?Sized>(
    config: &BuoyancyConfig,
    body: &mut RigidBuoyancyState,
    sampler: &S,
    time_secs: f32,
    dt: f32,
) -> BuoyancyStepOutcome {
    let outcome = evaluate_pontoon_buoyancy(config, body, sampler, time_secs, None);
    if dt <= 0.0 || body.mass <= 1e-6 {
        return outcome;
    }

    let gravity_force = Vec3::new(0.0, -body.mass * config.gravity, 0.0);
    let accel = (outcome.total_force + gravity_force) / body.mass;
    body.linear_velocity += accel * dt;
    body.position += body.linear_velocity * dt;

    let inv_rot = body.rotation.conjugate();
    let local_torque = inv_rot * outcome.total_torque;
    let local_ang_accel = Vec3::new(
        local_torque.x / body.inertia_diag.x.max(1e-4),
        local_torque.y / body.inertia_diag.y.max(1e-4),
        local_torque.z / body.inertia_diag.z.max(1e-4),
    );
    body.angular_velocity += (body.rotation * local_ang_accel) * dt;

    let omega = body.angular_velocity.length();
    if omega > 1e-6 {
        let axis = body.angular_velocity / omega;
        body.rotation = (Quat::from_axis_angle(axis, omega * dt) * body.rotation).normalize();
    }

    outcome
}

/// High-level floating rigid-body stepper (`BP_FluxBoatPawn_C` / `BP_FluxCrate_C`) wrapping
/// the analytical spherical-cap multi-pontoon solver ([`evaluate_pontoon_buoyancy`]) for
/// live SWE / IFFT / `FluxAsyncQueryRing` water surface and current queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatingRigidBody {
    pub config: BuoyancyConfig,
    pub state: RigidBuoyancyState,
    pub scale: Vec3,
    pub anchor_xz: [f32; 2],
    pub tether_radius: f32,
    pub tether_stiffness: f32,
    pub linear_viscous_damping: Vec3,
    pub keel_righting_arm: f32,
    pub characteristic_radius: f32,
    pub wake_gain: f32,
    pub last_outcome: BuoyancyStepOutcome,
    pub last_surface_y: f32,
    pub last_water_vel_xz: [f32; 2],
}

impl FloatingRigidBody {
    /// Construct a 5-pontoon floating boat matching `BP_FluxBoatPawn_C` from a world transform.
    #[must_use]
    pub fn boat_from_matrix(model: Mat4, water_y: f32) -> Self {
        let (raw_scale, raw_rot, raw_tr) = model.to_scale_rotation_translation();
        let scale = sanitize_positive_scale(raw_scale);
        let rot = sanitize_quat(raw_rot);
        let safe_water_y = if water_y.is_finite() { water_y } else { 0.0 };
        let tr = sanitize_vec3(raw_tr, Vec3::new(0.0, safe_water_y, 0.0));

        let avg_scale = (scale.x + scale.y + scale.z) / 3.0;
        let mut config = BuoyancyConfig::boat_5_pontoon();
        if (scale - Vec3::ONE).length_squared() > 1e-4 {
            for p in &mut config.pontoons {
                p.offset *= scale;
                p.radius *= avg_scale;
            }
            config.center_of_mass *= scale;
        }
        let s3 = (avg_scale * avg_scale * avg_scale).max(0.01);
        let s5 = (s3 * avg_scale * avg_scale).max(0.01);

        let init_y = if (tr.y - safe_water_y).abs() <= 3.0 {
            tr.y
        } else {
            safe_water_y - 0.35 * scale.y
        };
        let position = Vec3::new(tr.x, init_y, tr.z);

        Self {
            config,
            state: RigidBuoyancyState {
                position,
                rotation: rot,
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass: 2400.0 * s3,
                inertia_diag: Vec3::new(3500.0, 4500.0, 2200.0) * s5,
            },
            scale,
            anchor_xz: [position.x, position.z],
            tether_radius: 0.0,
            tether_stiffness: 0.0,
            linear_viscous_damping: Vec3::new(0.35, 2.2, 0.75),
            keel_righting_arm: 0.25 * scale.y,
            characteristic_radius: 1.6 * avg_scale,
            wake_gain: 1.0,
            last_outcome: BuoyancyStepOutcome::default(),
            last_surface_y: safe_water_y,
            last_water_vel_xz: [0.0, 0.0],
        }
    }

    /// Construct an 8-corner floating wooden crate matching `BP_FluxCrate_C` (`scale ~ 1.0–1.5 m`)
    /// with realistic bobbing, pitch/roll, current drift, and a default soft showcase tether.
    #[must_use]
    pub fn crate_from_matrix(model: Mat4, water_y: f32) -> Self {
        let (raw_scale, raw_rot, raw_tr) = model.to_scale_rotation_translation();
        let scale = sanitize_positive_scale(raw_scale);
        let rot = sanitize_quat(raw_rot);
        let safe_water_y = if water_y.is_finite() { water_y } else { 0.0 };
        let tr = sanitize_vec3(raw_tr, Vec3::new(0.0, safe_water_y, 0.0));

        let half_extents = scale * 0.5;
        let config = BuoyancyConfig::crate_8_corner(half_extents);
        let mass = config.reference_mass;
        let sx2 = scale.x * scale.x;
        let sy2 = scale.y * scale.y;
        let sz2 = scale.z * scale.z;
        // Hollow/plank-reinforced wooden crate moment of inertia (~ m * (a^2 + b^2) / 6).
        let inertia_diag = Vec3::new(
            (mass * (sy2 + sz2) / 6.0).max(1.0),
            (mass * (sx2 + sz2) / 6.0).max(1.0),
            (mass * (sx2 + sy2) / 6.0).max(1.0),
        );

        let init_y = if (tr.y - safe_water_y).abs() <= 3.0 {
            tr.y
        } else {
            safe_water_y
        };
        let position = Vec3::new(tr.x, init_y, tr.z);
        let avg_scale = (scale.x + scale.y + scale.z) / 3.0;

        Self {
            config,
            state: RigidBuoyancyState {
                position,
                rotation: rot,
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass,
                inertia_diag,
            },
            scale,
            anchor_xz: [position.x, position.z],
            tether_radius: 6.0,
            tether_stiffness: 1.2,
            linear_viscous_damping: Vec3::new(0.85, 2.0, 0.85),
            keel_righting_arm: 0.14 * scale.y,
            characteristic_radius: 0.65 * avg_scale,
            wake_gain: 0.85,
            last_outcome: BuoyancyStepOutcome::default(),
            last_surface_y: safe_water_y,
            last_water_vel_xz: [0.0, 0.0],
        }
    }

    /// Configure an optional soft planar tether around the initial spawn `(x, z)` anchor.
    /// Pass `radius_m <= 0.0` or `stiffness <= 0.0` to disable tethering.
    #[must_use]
    pub fn with_soft_tether(mut self, radius_m: f32, stiffness: f32) -> Self {
        self.set_soft_tether(radius_m, stiffness);
        self
    }

    /// Update the soft planar tether radius and stiffness in-place.
    pub fn set_soft_tether(&mut self, radius_m: f32, stiffness: f32) {
        self.tether_radius = if radius_m.is_finite() {
            radius_m.max(0.0)
        } else {
            0.0
        };
        self.tether_stiffness = if stiffness.is_finite() {
            stiffness.max(0.0)
        } else {
            0.0
        };
    }

    /// Current world-space model transform (`scale * rotation * translation`).
    #[must_use]
    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.state.rotation, self.state.position)
    }

    /// Current `(pitch_rad, roll_rad)` extracted in `YXZ` Euler order.
    #[must_use]
    pub fn pitch_roll_rad(&self) -> (f32, f32) {
        let (_yaw, pitch, roll) = self.state.rotation.to_euler(EulerRot::YXZ);
        (pitch, roll)
    }

    /// Advance the floating rigid body by `dt` seconds using live `(surface_y_m, vel_xz_mps)`
    /// water queries from SWE / IFFT / `FluxAsyncQueryRing` and return the updated world `Mat4`.
    pub fn step_with_sampler<F>(&mut self, dt: f32, mut sample_water: F) -> Mat4
    where
        F: FnMut(f32, f32) -> (f32, [f32; 2]),
    {
        if !dt.is_finite() || dt <= 0.0 || self.state.mass <= 1e-6 {
            return self.model_matrix();
        }

        let clamped_dt = dt.min(0.1);
        let max_substep = 1.0_f32 / 120.0;
        let substeps = ((clamped_dt / max_substep).ceil() as usize).clamp(1, 16);
        let h = clamped_dt / (substeps as f32);

        let fallback_surface_y = self.last_surface_y;

        for _ in 0..substeps {
            let (outcome, avg_surface_y, avg_vel_xz) =
                evaluate_pontoon_buoyancy_with_fn(&self.config, &self.state, None, &mut |pos| {
                    let (sy, vxz) = sample_water(pos.x, pos.z);
                    let surface_height = if sy.is_finite() { sy } else { fallback_surface_y };
                    let vx = if vxz[0].is_finite() { vxz[0].clamp(-30.0, 30.0) } else { 0.0 };
                    let vz = if vxz[1].is_finite() { vxz[1].clamp(-30.0, 30.0) } else { 0.0 };
                    FluidSample {
                        surface_height,
                        normal: Vec3::Y,
                        flow_velocity: Vec3::new(vx, 0.0, vz),
                        foam_density: 0.0,
                        domain: FluidDomainKind::LocalFluxPool,
                    }
                });

            let mut total_force = outcome.total_force
                + Vec3::new(0.0, -self.state.mass * self.config.gravity, 0.0);
            let mut total_torque = outcome.total_torque;

            // Stokes viscous damping relative to local water flow for smooth equilibrium settling
            if outcome.submerged_fraction > 0.0 {
                let water_vel = Vec3::new(avg_vel_xz[0], 0.0, avg_vel_xz[1]) * self.config.current_scale;
                let rel_lin = self.state.linear_velocity - water_vel;
                let viscous = map_directional_resistance(
                    self.state.rotation,
                    rel_lin,
                    self.linear_viscous_damping,
                );
                total_force -= viscous * (outcome.submerged_fraction * self.state.mass);

                // Subtle keel-ballast righting torque prevents permanent capsize on steep surf spikes
                if self.keel_righting_arm > 0.0 {
                    let up_world = self.state.rotation * Vec3::Y;
                    let righting_axis = up_world.cross(Vec3::Y);
                    total_torque += righting_axis
                        * (self.state.mass
                            * self.config.gravity
                            * self.keel_righting_arm
                            * outcome.submerged_fraction);
                }
            }

            // Optional soft planar tether to keep showcase crates/props inside frame
            if self.tether_radius > 0.0 && self.tether_stiffness > 0.0 {
                let dx = self.state.position.x - self.anchor_xz[0];
                let dz = self.state.position.z - self.anchor_xz[1];
                let dist = dx.hypot(dz);
                if dist > self.tether_radius && dist > 1e-5 {
                    let excess = dist - self.tether_radius;
                    let nx = dx / dist;
                    let nz = dz / dist;
                    let radial_vel =
                        self.state.linear_velocity.x * nx + self.state.linear_velocity.z * nz;
                    let pull =
                        (excess * self.tether_stiffness + radial_vel.max(0.0) * 1.5) * self.state.mass;
                    total_force.x -= nx * pull;
                    total_force.z -= nz * pull;
                }
            }

            let accel = total_force / self.state.mass;
            if accel.is_finite() {
                self.state.linear_velocity += accel * h;
                let speed = self.state.linear_velocity.length();
                if speed > 25.0 {
                    self.state.linear_velocity *= 25.0 / speed;
                }
                self.state.position += self.state.linear_velocity * h;
            }

            let inv_rot = self.state.rotation.conjugate();
            let local_torque = inv_rot * total_torque;
            let local_ang_accel = Vec3::new(
                local_torque.x / self.state.inertia_diag.x.max(1e-4),
                local_torque.y / self.state.inertia_diag.y.max(1e-4),
                local_torque.z / self.state.inertia_diag.z.max(1e-4),
            );
            let world_ang_accel = self.state.rotation * local_ang_accel;
            if world_ang_accel.is_finite() {
                self.state.angular_velocity += world_ang_accel * h;
                let omega = self.state.angular_velocity.length();
                if omega > 8.0 {
                    self.state.angular_velocity *= 8.0 / omega;
                }
                let clamped_omega = self.state.angular_velocity.length();
                if clamped_omega > 1e-6 {
                    let axis = self.state.angular_velocity / clamped_omega;
                    self.state.rotation =
                        (Quat::from_axis_angle(axis, clamped_omega * h) * self.state.rotation)
                            .normalize();
                }
            }

            self.last_outcome = outcome;
            self.last_surface_y = avg_surface_y;
            self.last_water_vel_xz = avg_vel_xz;
        }

        self.model_matrix()
    }

    /// Return `(world_pos, vel_xz, splash_strength)` for injecting real concentric ripples into
    /// `FluxInteractionRippleGpu` when the body is moving, bobbing, or pitching in water.
    #[must_use]
    pub fn wake_impulses(&self) -> ([f32; 3], [f32; 2], f32) {
        let pos = self.state.position;
        let vel_xz = [self.state.linear_velocity.x, self.state.linear_velocity.z];
        if self.last_outcome.submerged_fraction <= 1e-4 {
            return ([pos.x, pos.y, pos.z], vel_xz, 0.0);
        }

        let rel_vx = vel_xz[0] - self.last_water_vel_xz[0];
        let rel_vz = vel_xz[1] - self.last_water_vel_xz[1];
        let rel_planar_speed = rel_vx.hypot(rel_vz);
        let body_planar_speed = vel_xz[0].hypot(vel_xz[1]);
        let vertical_speed = self.state.linear_velocity.y.abs();
        let angular_slap = self.state.angular_velocity.length() * self.characteristic_radius;

        let raw_energy = rel_planar_speed * 0.45
            + body_planar_speed * 0.20
            + vertical_speed * 0.90
            + angular_slap * 0.35;
        let waterline_factor = (self.last_outcome.submerged_fraction * 2.5).clamp(0.15, 1.0);
        let splash_strength = (raw_energy * waterline_factor * self.wake_gain).clamp(0.0, 2.0);

        ([pos.x, self.last_surface_y, pos.z], vel_xz, splash_strength)
    }
}

#[inline]
fn sanitize_positive_scale(scale: Vec3) -> Vec3 {
    Vec3::new(
        if scale.x.is_finite() && scale.x.abs() > 1e-3 { scale.x.abs() } else { 1.0 },
        if scale.y.is_finite() && scale.y.abs() > 1e-3 { scale.y.abs() } else { 1.0 },
        if scale.z.is_finite() && scale.z.abs() > 1e-3 { scale.z.abs() } else { 1.0 },
    )
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-6 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() { v } else { fallback }
}

// ============================================================================
// 4. Swimming & Wading Depth Hysteresis (BP_FluxSwimmingComponent)
// ============================================================================

/// Locomotion water-immersion state derived from `BP_FluxSwimmingComponent`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwimmingMode {
    #[default]
    Dry,
    Wading,
    Swimming,
    Diving,
}

/// Configuration for [`SwimmingState`] matching `BP_FluxSwimmingComponent` defaults
/// (converted from UE cm to Foreplay meters).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwimmingConfig {
    /// Minimum water depth above ground to enter `Wading` (m, default `0.15`).
    pub wading_depth_threshold: f32,
    /// Water depth required to activate `Swimming` when currently `Dry`/`Wading` (m, default `1.45`).
    pub fluid_depth_to_activation: f32,
    /// Water depth below which an active swimmer exits back to `Wading`/`Dry` (m, default `1.30`).
    pub fluid_depth_to_deactivation: f32,
    /// Distance below surface required to enter `Swimming` (m, default `0.50`).
    pub distance_to_fluid_activation: f32,
    /// Submersion depth below surface at which `Swimming` becomes `Diving` (m, default `0.35`).
    pub diving_submersion_threshold: f32,
    /// Hysteresis exit depth below surface to return from `Diving` to `Swimming` (m, default `0.15`).
    pub diving_exit_threshold: f32,
    /// Surface-treading vertical spring gain (`BP_FluxSwimmingComponent.FloatingForce`, default `35.0`).
    pub floating_force: f32,
    /// Vertical water damping (`BP_FluxSwimmingComponent.FloatingDamping`, default `8.0`).
    pub floating_damping: f32,
    /// Target vertical offset relative to water surface when treading (m, default `-0.30`).
    pub actor_surface_y_offset: f32,
    /// Max yaw rotation rate in `deg/s` while swimming (`180.0`).
    pub swimming_rotation_speed_deg: f32,
    /// Minimum planar velocity/acceleration magnitude to rotate yaw (m/s, default `0.02`).
    pub min_direction_length: f32,
    /// Horizontal swim thrust acceleration in `m/s^2`.
    pub swim_accel: f32,
    /// Vertical dive/ascend input acceleration in `m/s^2`.
    pub vertical_swim_accel: f32,
}

impl Default for SwimmingConfig {
    fn default() -> Self {
        Self {
            wading_depth_threshold: 0.15,
            fluid_depth_to_activation: 1.45,
            fluid_depth_to_deactivation: 1.30,
            distance_to_fluid_activation: 0.50,
            diving_submersion_threshold: 0.35,
            diving_exit_threshold: 0.15,
            floating_force: 35.0,
            floating_damping: 8.0,
            actor_surface_y_offset: -0.30,
            swimming_rotation_speed_deg: 180.0,
            min_direction_length: 0.02,
            swim_accel: 12.0,
            vertical_swim_accel: 9.0,
        }
    }
}

/// Per-frame player/AI swimming control input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmingInput {
    /// Planar movement direction in world XZ (`x`, `z`).
    pub move_dir: Vec3,
    /// Vertical dive (`< 0`) / surface (`> 0`) input in `[-1.0, 1.0]`.
    pub swim_up: f32,
}

/// Mutable runtime state of an actor governed by [`SwimmingConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwimmingState {
    pub active: bool,
    pub allow_swimming: bool,
    pub deactivation_stack: u32,
    pub mode: SwimmingMode,
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw_rad: f32,
    pub ground_height: f32,
    pub last_water_depth: f32,
    pub last_submersion: f32,
}

impl Default for SwimmingState {
    fn default() -> Self {
        Self {
            active: true,
            allow_swimming: true,
            deactivation_stack: 0,
            mode: SwimmingMode::Dry,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            ground_height: -10.0,
            last_water_depth: 0.0,
            last_submersion: 0.0,
        }
    }
}

impl SwimmingState {
    /// Reference-counted swimming suppression stack (`BP_FluxSwimmingComponent::SetDeactivationStack`).
    pub fn set_deactivation_stack(&mut self, deactivate: bool) {
        if deactivate {
            self.deactivation_stack = self.deactivation_stack.saturating_add(1);
        } else {
            self.deactivation_stack = self.deactivation_stack.saturating_sub(1);
        }
    }
}

/// Telemetry returned by [`step_swimming`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmingStepOutcome {
    pub mode: SwimmingMode,
    pub mode_changed: bool,
    pub water_depth: f32,
    pub submersion: f32,
    pub underwater_buoyancy_factor: f32,
    pub surface_height: f32,
}

/// Evaluate & advance [`SwimmingState`] by `dt` seconds against any [`FluidSurfaceSampler`].
pub fn step_swimming<S: FluidSurfaceSampler + ?Sized>(
    config: &SwimmingConfig,
    state: &mut SwimmingState,
    input: &SwimmingInput,
    sampler: &S,
    time_secs: f32,
    dt: f32,
) -> SwimmingStepOutcome {
    let sample = sampler.sample_fluid(state.position, time_secs);
    let water_depth = (sample.surface_height - state.ground_height).max(0.0);
    // Positive when actor's reference point is below the target treading line.
    let target_y = sample.surface_height + config.actor_surface_y_offset;
    let actor_to_surface_dist = target_y - state.position.y;
    let submersion = sample.surface_height - state.position.y;
    state.last_water_depth = water_depth;
    state.last_submersion = submersion;

    let prev_mode = state.mode;
    let can_swim = state.active && state.allow_swimming && state.deactivation_stack == 0;

    let next_mode = if !can_swim || water_depth < config.wading_depth_threshold {
        SwimmingMode::Dry
    } else {
        let was_swimming = matches!(prev_mode, SwimmingMode::Swimming | SwimmingMode::Diving);
        let in_swimming_depth = if was_swimming {
            water_depth > config.fluid_depth_to_deactivation
        } else {
            water_depth >= config.fluid_depth_to_activation
                && submersion > -config.distance_to_fluid_activation
        };

        if !in_swimming_depth {
            SwimmingMode::Wading
        } else if prev_mode == SwimmingMode::Diving {
            if submersion < config.diving_exit_threshold && input.swim_up >= 0.0 {
                SwimmingMode::Swimming
            } else {
                SwimmingMode::Diving
            }
        } else if submersion >= config.diving_submersion_threshold || (input.swim_up < -0.1 && submersion > 0.0) {
            SwimmingMode::Diving
        } else {
            SwimmingMode::Swimming
        }
    };
    state.mode = next_mode;

    // BP_FluxSwimmingComponent::UpdateMovementInput vertical floating + swim thrust
    let underwater_factor = (1.0 - (actor_to_surface_dist / 0.50 - 0.10)).clamp(0.0, 1.0);
    if dt > 0.0 {
        match state.mode {
            SwimmingMode::Swimming | SwimmingMode::Diving => {
                // Yaw alignment toward movement direction
                let planar_dir = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
                if planar_dir.length() > config.min_direction_length {
                    let target_yaw = planar_dir.z.atan2(planar_dir.x);
                    let mut diff = target_yaw - state.yaw_rad;
                    while diff > PI {
                        diff -= 2.0 * PI;
                    }
                    while diff < -PI {
                        diff += 2.0 * PI;
                    }
                    let max_step = config.swimming_rotation_speed_deg.to_radians() * dt;
                    state.yaw_rad += diff.clamp(-max_step, max_step);
                }

                // Planar thrust + water current drift + quadratic/linear damping
                let planar_norm = if planar_dir.length_squared() > 1e-6 {
                    planar_dir.normalize()
                } else {
                    Vec3::ZERO
                };
                state.velocity.x += (planar_norm.x * config.swim_accel
                    + (sample.flow_velocity.x - state.velocity.x) * config.floating_damping)
                    * dt;
                state.velocity.z += (planar_norm.z * config.swim_accel
                    + (sample.flow_velocity.z - state.velocity.z) * config.floating_damping)
                    * dt;

                // Vertical floating spring + dive input (mirrors BP_FluxSwimmingComponent)
                let spring_vy = actor_to_surface_dist * config.floating_force;
                let damped_vy = state.velocity.y * (1.0 - (config.floating_damping * dt).clamp(0.0, 1.0));
                let target_vy = damped_vy + spring_vy * dt;
                let dive_vy = input.swim_up.clamp(-1.0, 1.0) * config.vertical_swim_accel * dt;
                let blend_v = target_vy * (1.0 - underwater_factor) + (state.velocity.y + dive_vy) * underwater_factor;
                state.velocity.y = if input.swim_up < 0.0 {
                    blend_v + dive_vy
                } else {
                    blend_v.max(target_vy)
                };

                state.position += state.velocity * dt;
                // Keep actor above seabed
                if state.position.y < state.ground_height {
                    state.position.y = state.ground_height;
                    state.velocity.y = state.velocity.y.max(0.0);
                }
            }
            SwimmingMode::Wading => {
                // Wading slows movement smoothly by depth fraction
                let wading_drag = (water_depth / config.fluid_depth_to_activation.max(0.1)).clamp(0.0, 1.0) * 3.0;
                state.velocity.x += (sample.flow_velocity.x * 0.35 - state.velocity.x * wading_drag) * dt;
                state.velocity.z += (sample.flow_velocity.z * 0.35 - state.velocity.z * wading_drag) * dt;
                state.position += state.velocity * dt;
            }
            SwimmingMode::Dry => {}
        }
    }

    SwimmingStepOutcome {
        mode: state.mode,
        mode_changed: state.mode != prev_mode,
        water_depth,
        submersion,
        underwater_buoyancy_factor: underwater_factor,
        surface_height: sample.surface_height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_sphere_cap_volume_matches_calculus_to_1e5() {
        let r = 0.70_f32;
        assert!((sphere_cap_submerged_volume(0.0, r)).abs() < 1e-7);
        assert!((sphere_cap_submerged_volume(r, r) - 0.5 * sphere_volume(r)).abs() < 1e-6);
        assert!((sphere_cap_submerged_volume(2.0 * r, r) - sphere_volume(r)).abs() < 1e-6);

        // Numerical slice integration check across 20_000 slices over h in (0, 2R)
        for frac in [0.15_f32, 0.37, 0.5, 0.73, 0.91] {
            let h = 2.0 * r * frac;
            let exact = sphere_cap_submerged_volume(h, r);
            let slices = 20_000;
            let dz = h / slices as f32;
            let mut numeric = 0.0_f64;
            for i in 0..slices {
                let y = (i as f64 + 0.5) * dz as f64;
                let area = std::f64::consts::PI * y * (2.0 * r as f64 - y);
                numeric += area * dz as f64;
            }
            assert!(
                (exact as f64 - numeric).abs() < 1e-5,
                "frac={frac} exact={exact} numeric={numeric}"
            );
        }
    }

    #[test]
    fn boat_crate_ragdoll_presets_float_and_stabilize() {
        let sampler = FlatFluidSurface {
            surface_height: 0.0,
            flow_velocity: Vec3::new(0.8, 0.0, 0.0),
            domain: FluidDomainKind::River,
        };

        // 1. 5-pontoon boat
        let boat_cfg = BuoyancyConfig::boat_5_pontoon();
        assert_eq!(boat_cfg.pontoons.len(), 5);
        let mut boat = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.35, 0.0),
            rotation: Quat::from_euler(bevy_math::EulerRot::XYZ, 0.15, 0.0, -0.1),
            mass: 2400.0,
            inertia_diag: Vec3::new(3500.0, 4500.0, 2200.0),
            ..Default::default()
        };
        for i in 0..1200 {
            let out = step_pontoon_buoyancy(&boat_cfg, &mut boat, &sampler, i as f32 / 120.0, 1.0 / 120.0);
            assert!(out.total_force.is_finite() && boat.position.is_finite());
        }
        assert!(boat.position.y > -0.7 && boat.position.y < 0.5);
        assert!(
            boat.linear_velocity.x > 0.02 && boat.linear_velocity.x < 0.85,
            "river current should drift boat (vx={})",
            boat.linear_velocity.x
        );

        // 2. Crate
        let crate_cfg = BuoyancyConfig::crate_preset();
        assert_eq!(crate_cfg.pontoons.len(), 1);
        let mut crate_body = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.5, 0.0),
            mass: 650.0,
            ..Default::default()
        };
        for i in 0..480 {
            step_pontoon_buoyancy(&crate_cfg, &mut crate_body, &sampler, i as f32 / 120.0, 1.0 / 120.0);
        }
        assert!(crate_body.position.y > -0.4 && crate_body.position.y < 0.4);

        // 3. 8-bone ragdoll
        let rag_cfg = BuoyancyConfig::ragdoll_8_bone();
        assert_eq!(rag_cfg.pontoons.len(), 8);
        let mut rag_body = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.3, 0.0),
            mass: 85.0,
            ..Default::default()
        };
        let out = evaluate_pontoon_buoyancy(&rag_cfg, &rag_body, &sampler, 0.0, None);
        assert_eq!(out.submerged_pontoons, 8);
        assert!(out.buoyancy_force.y > 0.0);
        step_pontoon_buoyancy(&rag_cfg, &mut rag_body, &sampler, 0.0, 1.0 / 120.0);
        assert!(rag_body.position.is_finite());
    }

    #[test]
    fn swimming_hysteresis_prevents_boundary_chatter() {
        let cfg = SwimmingConfig::default();
        let sampler = FlatFluidSurface {
            surface_height: 0.0,
            flow_velocity: Vec3::ZERO,
            domain: FluidDomainKind::LocalFluxPool,
        };
        let mut st = SwimmingState {
            position: Vec3::new(0.0, -0.25, 0.0),
            ground_height: -1.40, // water depth = 1.40 m (inside [1.30, 1.45] hysteresis band)
            ..Default::default()
        };

        // Entering from Dry at 1.40 m (< 1.45 m activation) -> Wading, NOT Swimming
        let out1 = step_swimming(&cfg, &mut st, &SwimmingInput::default(), &sampler, 0.0, 1.0 / 60.0);
        assert_eq!(out1.mode, SwimmingMode::Wading);

        // Deepen bed to 1.50 m (>= 1.45 m) -> activates Swimming
        st.ground_height = -1.50;
        let out2 = step_swimming(&cfg, &mut st, &SwimmingInput::default(), &sampler, 0.0, 1.0 / 60.0);
        assert_eq!(out2.mode, SwimmingMode::Swimming);

        // Return to 1.38 m (inside [1.30, 1.45]) -> remains Swimming due to hysteresis
        st.ground_height = -1.38;
        let out3 = step_swimming(&cfg, &mut st, &SwimmingInput::default(), &sampler, 0.0, 1.0 / 60.0);
        assert_eq!(out3.mode, SwimmingMode::Swimming);

        // Drop below 1.30 m deactivation -> returns to Wading
        st.ground_height = -1.25;
        let out4 = step_swimming(&cfg, &mut st, &SwimmingInput::default(), &sampler, 0.0, 1.0 / 60.0);
        assert_eq!(out4.mode, SwimmingMode::Wading);

        // Diving transition when deeply submerged
        st.ground_height = -3.0;
        st.position.y = -0.50;
        let out5 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput {
                move_dir: Vec3::X,
                swim_up: -0.5,
            },
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out5.mode, SwimmingMode::Diving);
    }

    #[test]
    fn floating_boat_reaches_equilibrium_responds_to_waves_current_and_emits_wake() {
        let water_y = 2.0_f32;
        let init_model = Mat4::from_rotation_translation(
            Quat::from_euler(EulerRot::YXZ, 0.25, 0.14, -0.12),
            Vec3::new(10.0, water_y + 0.15, -4.0),
        );
        let mut boat = FloatingRigidBody::boat_from_matrix(init_model, water_y);
        assert_eq!(boat.config.pontoons.len(), 5);

        // 1. Calm flat water: settles to stable upright equilibrium over 600 steps (10 s @ 60 Hz)
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let m = boat.step_with_sampler(dt, |_x, _z| (water_y, [0.0, 0.0]));
            assert!(m.is_finite(), "boat transform must remain finite");
        }
        let (eq_pitch, eq_roll) = boat.pitch_roll_rad();
        assert!(
            eq_pitch.abs() < 0.08 && eq_roll.abs() < 0.08,
            "calm boat should level out: pitch={eq_pitch:.4}, roll={eq_roll:.4}"
        );
        assert!(
            boat.state.linear_velocity.y.abs() < 0.05,
            "calm boat vertical velocity should damp out: vy={}",
            boat.state.linear_velocity.y
        );
        assert!(
            boat.state.position.y > water_y - 0.8 && boat.state.position.y < water_y + 0.4,
            "calm boat equilibrium y={} out of expected waterline band",
            boat.state.position.y
        );

        // 2. Traveling sloped wave + river current: responds with bounded pitch/roll, drifts, emits wake
        let start_x = boat.state.position.x;
        let start_z = boat.state.position.z;
        let mut max_tilt = 0.0_f32;
        let mut max_wake = 0.0_f32;
        for step in 0..600 {
            let t = step as f32 * dt;
            let m = boat.step_with_sampler(dt, |x, z| {
                let h = water_y
                    + 0.28 * (0.45 * x - 1.6 * t).sin()
                    + 0.14 * (0.55 * z + 1.1 * t).cos();
                (h, [1.25, 0.35])
            });
            assert!(m.is_finite(), "wave boat transform must remain finite at step {step}");
            let (p, r) = boat.pitch_roll_rad();
            max_tilt = max_tilt.max(p.abs().max(r.abs()));
            assert!(
                p.abs() < 0.75 && r.abs() < 0.75,
                "boat pitch/roll must stay bounded: pitch={p:.3}, roll={r:.3}"
            );
            let (wpos, _wvel, strength) = boat.wake_impulses();
            assert!(wpos[0].is_finite() && wpos[1].is_finite() && wpos[2].is_finite());
            max_wake = max_wake.max(strength);
        }

        assert!(max_tilt > 0.02, "boat should tilt on sloped waves (max_tilt={max_tilt:.4})");
        assert!(
            boat.state.position.x - start_x > 1.0 && boat.state.position.z - start_z > 0.2,
            "boat should drift with current: dx={}, dz={}",
            boat.state.position.x - start_x,
            boat.state.position.z - start_z
        );
        assert!(max_wake > 0.05, "moving/bobbing boat must emit non-zero wake (max_wake={max_wake:.4})");
    }

    #[test]
    fn floating_crate_8_corner_equilibrium_wave_current_tether_and_wake() {
        let water_y = -1.5_f32;
        let init_model = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.25),
            Quat::from_euler(EulerRot::YXZ, 0.4, 0.22, -0.18),
            Vec3::new(-3.0, water_y + 0.35, 6.0),
        );
        let mut crate_body = FloatingRigidBody::crate_from_matrix(init_model, water_y)
            .with_soft_tether(4.0, 1.5);
        assert_eq!(crate_body.config.pontoons.len(), 8);

        // 1. Calm flat water: settles upright and stops bouncing
        let dt = 1.0 / 60.0;
        let mut initial_splash = 0.0_f32;
        for step in 0..600 {
            let m = crate_body.step_with_sampler(dt, |_x, _z| (water_y, [0.0, 0.0]));
            assert!(m.is_finite(), "crate transform must remain finite at step {step}");
            if step < 30 {
                initial_splash = initial_splash.max(crate_body.wake_impulses().2);
            }
        }
        assert!(initial_splash > 0.05, "dropping crate into water should emit splash wake");
        let (eq_pitch, eq_roll) = crate_body.pitch_roll_rad();
        assert!(
            eq_pitch.abs() < 0.06 && eq_roll.abs() < 0.06,
            "calm crate should settle upright: pitch={eq_pitch:.4}, roll={eq_roll:.4}"
        );
        assert!(
            (crate_body.state.position.y - water_y).abs() < 0.45,
            "calm crate should float near waterline: y={}, water_y={water_y}",
            crate_body.state.position.y
        );

        // 2. Sloped wave + strong current with soft tether: pitches/rolls, drifts then stays in frame
        let start_x = crate_body.state.position.x;
        let mut max_tilt = 0.0_f32;
        let mut max_wake = 0.0_f32;
        for step in 0..600 {
            let t = step as f32 * dt;
            let m = crate_body.step_with_sampler(dt, |x, z| {
                let h = water_y
                    + 0.24 * (0.7 * x - 2.0 * t).sin()
                    + 0.16 * (0.8 * z - 1.5 * t).cos();
                (h, [1.6, 0.0])
            });
            assert!(m.is_finite(), "wave crate transform must remain finite at step {step}");
            let (p, r) = crate_body.pitch_roll_rad();
            max_tilt = max_tilt.max(p.abs().max(r.abs()));
            assert!(
                p.abs() < 0.85 && r.abs() < 0.85,
                "crate pitch/roll must remain bounded: pitch={p:.3}, roll={r:.3}"
            );
            let (_, _, strength) = crate_body.wake_impulses();
            max_wake = max_wake.max(strength);
        }

        let drifted_x = crate_body.state.position.x - start_x;
        let anchor_dist = (crate_body.state.position.x - crate_body.anchor_xz[0])
            .hypot(crate_body.state.position.z - crate_body.anchor_xz[1]);
        assert!(max_tilt > 0.03, "crate should pitch/roll on sloped waves (max_tilt={max_tilt:.4})");
        assert!(drifted_x > 1.0, "crate should drift with current (dx={drifted_x:.3})");
        assert!(
            anchor_dist < 7.0,
            "soft tether should keep showcase crate bounded near anchor (dist={anchor_dist:.3})"
        );
        assert!(max_wake > 0.05, "moving crate should emit non-zero wake (max_wake={max_wake:.4})");

        // 3. Dry crate above water emits zero wake
        let dry_m = crate_body.step_with_sampler(dt, |_x, _z| (water_y - 10.0, [0.0, 0.0]));
        assert!(dry_m.is_finite());
        assert_eq!(crate_body.wake_impulses().2, 0.0);
    }

    #[test]
    fn fluid_tube_sampler_default_and_hollow_barrel_opt_in() {
        let flat = FlatFluidSurface::default();
        assert!(flat.sample_tube(Vec3::ZERO, 0.0).is_none());

        let sine = SineWaveFluidSurface::default();
        assert!(sine.sample_tube(Vec3::new(1.0, 0.0, 2.0), 0.5).is_none());

        #[derive(Debug)]
        struct BarrelTester;
        impl FluidSurfaceSampler for BarrelTester {
            fn sample_fluid(&self, _world_pos: Vec3, _time_secs: f32) -> FluidSample {
                FluidSample::default()
            }
        }
        impl FluidTubeSampler for BarrelTester {
            fn sample_tube(&self, world_pos: Vec3, _time_secs: f32) -> Option<FluidTubeSample> {
                Some(FluidTubeSample {
                    floor_y: 0.0,
                    ceiling_y: 2.2,
                    ceiling_gap: 2.2 - world_pos.y,
                    lip_thickness: 0.25,
                    tube_cover: 0.85,
                    is_inside_air_pocket: world_pos.y > 0.0 && world_pos.y < 2.2,
                    inner_normal: Vec3::NEG_Y,
                })
            }
        }

        let tube = BarrelTester
            .sample_tube(Vec3::new(0.0, 1.1, 0.0), 0.0)
            .expect("custom barrel sampler must return tube geometry");
        assert!(tube.is_inside_air_pocket);
        assert!((tube.ceiling_gap - 1.1).abs() < 1e-6);
        assert!((tube.tube_cover - 0.85).abs() < 1e-6);
    }
}
