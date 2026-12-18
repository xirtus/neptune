// SPDX-License-Identifier: MPL-2.0
//! Narrow-Band GPU 3D APIC/FLIP & Unified Whitewater Solver (`FluidFlipGpu`, `MPL-2.0`).
//!
//! Hardware `wgpu 30` Apple Silicon Metal / Vulkan / WebGPU compute simulation of a narrow-band
//! 3D Fluid-Implicit-Particle (FLIP) + Affine Particle-In-Cell (APIC) solver paired with
//! Ihmsen et al. (2012) unified whitewater (`Spray`, `Foam`, `Bubble`) classification,
//! 2-level Multigrid Red-Black SOR pressure projection, micropolar vorticity confinement,
//! smooth 2.5D rock/bed SDF boundary slip, and optional Drucker-Prager granular wet-sand mode:
//!
//! - **`cs_flip_build_sdf` / `cs_flip_build_sdf_grad`:** Builds a continuous 3D signed distance
//!   and smooth surface normal field `(∇sdf, sdf)` from the 2.5D SWE/rock bed heightfield so
//!   liquid glides tangentially around curved boulders without stair-stepped stagnation.
//! - **`cs_flip_p2g`:** Quadratic B-spline (`3×3×3`) APIC particle-to-grid transfer scattering
//!   particle mass and affine momentum `m_p (v_p + C_p (x_i - x_p))` (with Drucker-Prager shear
//!   yield resistance on granular `WetSand` particles) onto the narrow-band 3D grid using
//!   overflow-safe fixed-point `atomic<i32>` accumulators.
//! - **`cs_flip_grid_normalize` / `cs_flip_build_mac` / `cs_flip_vorticity` / `cs_flip_apply_forces`:**
//!   Normalizes fluid cell velocities, builds staggered MAC face velocities, computes 3D curl
//!   `ω = ∇ × v`, applies gravity + clamped vorticity confinement `f_vort = ε · dt · dx · (N × ω)`
//!   and smooth SDF tangential slip while snapshotting pre-force MAC velocities for FLIP.
//! - **`cs_flip_divergence` / 2-Level Multigrid V-Cycle (`cs_flip_pressure_rb_{red,black}`,
//!   `cs_flip_mg_restrict`, `cs_flip_mg_coarse_rb_{red,black}`, `cs_flip_mg_prolongate`) /
//!   `cs_flip_pressure_jacobi` / `cs_flip_project_velocity`:** Solves the 3D Poisson pressure
//!   equation `∇²p = ∇·v` with free-surface Dirichlet (`p = 0`) and solid Neumann (`∂p/∂n = 0`)
//!   boundaries and projects velocities onto a divergence-free field.
//! - **`cs_flip_g2p`:** Hybrid `95% FLIP + 5% PIC` velocity transfer, APIC `C_p = (4/Δx²) Σ w v dposᵀ`
//!   reconstruction, Drucker-Prager yield projection for `WetSand`, smooth 3D SDF rock/bed
//!   collision slip with Coulomb friction, bubble buoyancy, and Ihmsen et al. (2012) unified
//!   whitewater (`trapped_air`, `wave_crest`, `kinetic_energy`) classification.

use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::swe::GpuFluxCell;
use crate::error::NeptuneError as RenderHardwareError;

/// Default narrow-band 3D MAC grid resolution `[nx, ny, nz]`.
pub const DEFAULT_FLIP_GRID_DIMS: [u32; 3] = [64, 48, 64];

/// Default particle count allocated for narrow-band 3D FLIP plunge/surf simulation.
pub const DEFAULT_FLIP_PARTICLE_COUNT: u32 = 8_192;

/// Exact byte stride of [`GpuFlipParticle`] (`96` bytes, 16-byte aligned).
pub const FLIP_PARTICLE_STRIDE_BYTES: usize = 96;

/// Particle `meta[1]` flag bit indicating an active simulated FLIP particle.
pub const FLIP_FLAG_ACTIVE: u32 = 1 << 0;

/// Particle `meta[1]` flag bit indicating the particle has collided/splashed off the bed or rocks.
pub const FLIP_FLAG_SPLASHED: u32 = 1 << 1;

/// Particle `meta[1]` flag bit indicating a granular wet-sand / sediment particle governed by
/// Drucker-Prager elastoplasticity rather than inviscid liquid whitewater dynamics.
pub const FLIP_FLAG_GRANULAR: u32 = 1 << 2;

/// Fixed-point integer scale used for race-free `atomic<i32>` P2G scatter in WGSL.
pub const FLIP_FIXED_POINT_SCALE: f32 = 8192.0;

/// Compute workgroup dimensions for 3D grid passes (`8×4×2 = 64` threads, coalesced along X).
const GRID_WG_X: u32 = 8;
const GRID_WG_Y: u32 = 4;
const GRID_WG_Z: u32 = 2;

/// Compute workgroup size for 1D particle passes (`64` threads per workgroup).
const PARTICLE_WG_SIZE: u32 = 64;

/// Number of 3D Morton Z-order buckets (`16 × 16 × 16 = 4,096`, `12` bits).
const FLIP_MORTON_BUCKETS: u32 = 4096;

// ============================================================================
// 1. Enums, 96-Byte GPU Particle, Configuration & Stats
// ============================================================================

/// Pressure Poisson solver algorithm used by [`FluidFlipGpu`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlipPressureSolver {
    /// Legacy multi-pass damped Jacobi iteration (`cs_flip_pressure_jacobi`).
    Jacobi = 0,
    /// 2-level Multigrid V-cycle with Red-Black Gauss-Seidel SOR smoother,
    /// 2×2×2 residual restriction, coarse RB-SOR solve, and trilinear prolongation.
    #[default]
    MultigridVcycle = 1,
}

/// Unified whitewater, liquid, and granular particle phase per Ihmsen et al. (2012)
/// plus optional Drucker-Prager wet-sand phase.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlipParticlePhase {
    /// Core incompressible liquid splash parcel governed by full 3D FLIP/APIC pressure projection.
    #[default]
    Liquid = 0,
    /// Airborne ejected droplet / mist spray above the free surface (`ρ_ratio < 0.25`).
    Spray = 1,
    /// Surface-riding aerated whitewater foam (`0.25 <= ρ_ratio <= 0.75`).
    Foam = 2,
    /// Submerged entrained air bubble rising buoyantly toward the free surface (`ρ_ratio > 0.75`).
    Bubble = 3,
    /// Granular riverbank / wet-sand sediment governed by Drucker-Prager shear yield plasticity.
    WetSand = 4,
}

impl FlipParticlePhase {
    /// Decode a raw `u32` tag into [`FlipParticlePhase`], defaulting unknown tags to `Liquid`.
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::Liquid,
            1 => Self::Spray,
            2 => Self::Foam,
            3 => Self::Bubble,
            4 => Self::WetSand,
            _ => Self::Liquid,
        }
    }
}

/// 96-byte GPU-aligned 3D APIC/FLIP particle record (`bytemuck::Pod`).
///
/// Layout matches `FlipParticle` in [`FLUID_FLIP_GPU_WGSL`]:
/// - `pos_age`: `xyz` = world position (m), `w` = age (s)
/// - `vel_mass`: `xyz` = velocity (m/s), `w` = mass (default `1.0`)
/// - `c_col0_phase`: `xyz` = APIC `C` matrix column 0, `w` = [`FlipParticlePhase`] as `f32`
/// - `c_col1_foam`: `xyz` = APIC `C` matrix column 1, `w` = whitewater foam intensity (liquid) or
///   water saturation `[0, 1]` (`WetSand`)
/// - `c_col2_size`: `xyz` = APIC `C` matrix column 2, `w` = render particle radius (m)
/// - `meta`: `[phase_u32, flags, rng_seed, life_ms]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFlipParticle {
    /// `xyz` = world-space position (m), `w` = elapsed age (s).
    pub pos_age: [f32; 4],
    /// `xyz` = world-space velocity (m/s), `w` = particle mass (kg normalized).
    pub vel_mass: [f32; 4],
    /// `xyz` = APIC affine matrix `C` column 0 (`∂v/∂x`), `w` = phase ID as `f32`.
    pub c_col0_phase: [f32; 4],
    /// `xyz` = APIC affine matrix `C` column 1 (`∂v/∂y`), `w` = whitewater intensity or wet-sand saturation `[0.0, 1.0]`.
    pub c_col1_foam: [f32; 4],
    /// `xyz` = APIC affine matrix `C` column 2 (`∂v/∂z`), `w` = billboard radius (m).
    pub c_col2_size: [f32; 4],
    /// `[phase_u32, flags, rng_seed, life_ms]`.
    pub meta: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFlipParticle>() == FLIP_PARTICLE_STRIDE_BYTES);

impl GpuFlipParticle {
    /// Construct an active liquid particle at `pos` with initial `vel`, `radius_m`, and `seed`.
    #[must_use]
    pub const fn new_liquid(pos: [f32; 3], vel: [f32; 3], radius_m: f32, seed: u32) -> Self {
        Self {
            pos_age: [pos[0], pos[1], pos[2], 0.0],
            vel_mass: [vel[0], vel[1], vel[2], 1.0],
            c_col0_phase: [0.0, 0.0, 0.0, 0.0],
            c_col1_foam: [0.0, 0.0, 0.0, 0.0],
            c_col2_size: [0.0, 0.0, 0.0, radius_m],
            meta: [FlipParticlePhase::Liquid as u32, FLIP_FLAG_ACTIVE, seed, 5000],
        }
    }

    /// Construct an active Drucker-Prager granular wet-sand particle with default damp saturation (`0.35`).
    #[must_use]
    pub const fn new_wet_sand(pos: [f32; 3], vel: [f32; 3], radius_m: f32, seed: u32) -> Self {
        Self::new_wet_sand_with_saturation(pos, vel, radius_m, 0.35, seed)
    }

    /// Construct an active Drucker-Prager granular wet-sand particle with explicit water saturation in `[0.0, 1.0]`.
    ///
    /// Higher saturation lowers effective friction angle and capillary cohesion so saturated
    /// riverbanks slump farther than dry sand.
    #[must_use]
    pub const fn new_wet_sand_with_saturation(
        pos: [f32; 3],
        vel: [f32; 3],
        radius_m: f32,
        saturation: f32,
        seed: u32,
    ) -> Self {
        let sat = if saturation < 0.0 {
            0.0
        } else if saturation > 1.0 {
            1.0
        } else {
            saturation
        };
        Self {
            pos_age: [pos[0], pos[1], pos[2], 0.0],
            vel_mass: [vel[0], vel[1], vel[2], 1.6],
            c_col0_phase: [0.0, 0.0, 0.0, FlipParticlePhase::WetSand as u32 as f32],
            c_col1_foam: [0.0, 0.0, 0.0, sat],
            c_col2_size: [0.0, 0.0, 0.0, radius_m],
            meta: [
                FlipParticlePhase::WetSand as u32,
                FLIP_FLAG_ACTIVE | FLIP_FLAG_GRANULAR,
                seed,
                60000,
            ],
        }
    }

    /// World-space particle position `[x, y, z]`.
    #[inline]
    #[must_use]
    pub const fn position(&self) -> [f32; 3] {
        [self.pos_age[0], self.pos_age[1], self.pos_age[2]]
    }

    /// World-space particle velocity `[vx, vy, vz]`.
    #[inline]
    #[must_use]
    pub const fn velocity(&self) -> [f32; 3] {
        [self.vel_mass[0], self.vel_mass[1], self.vel_mass[2]]
    }

    /// Current whitewater / liquid / granular phase classification.
    #[inline]
    #[must_use]
    pub const fn phase(&self) -> FlipParticlePhase {
        FlipParticlePhase::from_u32(self.meta[0])
    }

    /// Current whitewater intensity in `[0.0, 1.0]` (for liquid/whitewater phases).
    #[inline]
    #[must_use]
    pub const fn whitewater_intensity(&self) -> f32 {
        self.c_col1_foam[3]
    }

    /// Current water saturation in `[0.0, 1.0]` (for `WetSand` granular particles).
    #[inline]
    #[must_use]
    pub const fn wet_saturation(&self) -> f32 {
        self.c_col1_foam[3]
    }

    /// True if particle is marked active (`FLIP_FLAG_ACTIVE`).
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        (self.meta[1] & FLIP_FLAG_ACTIVE) != 0
    }

    /// True if particle has impacted/splashed off the solid bed or rock obstacles.
    #[inline]
    #[must_use]
    pub const fn has_splashed(&self) -> bool {
        (self.meta[1] & FLIP_FLAG_SPLASHED) != 0
    }

    /// True if particle is tagged as Drucker-Prager granular / wet-sand material.
    #[inline]
    #[must_use]
    pub const fn is_granular(&self) -> bool {
        (self.meta[1] & FLIP_FLAG_GRANULAR) != 0
            || self.meta[0] == FlipParticlePhase::WetSand as u32
    }
}

/// Configuration for [`FluidFlipGpu`] narrow-band 3D APIC/FLIP solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipGridConfig {
    /// Narrow-band 3D MAC grid resolution `[nx, ny, nz]` (default `[64, 48, 64]`, min `4`).
    pub dims: [u32; 3],
    /// Isotropic 3D voxel spacing in meters (default `0.25`).
    pub voxel_size: f32,
    /// World-space minimum corner `(x0, y0, z0)` of the narrow-band grid in meters.
    pub grid_origin: [f32; 3],
    /// Number of simulated FLIP particles (default `8192`).
    pub particle_count: u32,
    /// Hybrid FLIP/PIC blending ratio in `[0.0, 1.0]` (`0.95` = 95% FLIP + 5% PIC).
    pub flip_ratio: f32,
    /// Gravitational acceleration magnitude in `m/s²` (default `9.81`).
    pub gravity: f32,
    /// Number of Jacobi pressure projection iterations (in `Jacobi` mode) or budget used to derive
    /// 2-level Multigrid V-cycle iterations (`(jacobi_iterations / 8).clamp(1, 6)` in `MultigridVcycle` mode).
    pub jacobi_iterations: u32,
    /// Whether the outer X/Z and floor Y boundaries of the narrow-band grid act as solid walls.
    pub solid_walls: bool,
    /// Fallback solid floor elevation in meters if no bed heightfield is uploaded (default `-1.5`).
    pub bed_floor_y: f32,
    /// Maximum velocity clamp in `m/s` (default `28.0`).
    pub max_velocity: f32,
    /// Normalized rest particle mass per fluid voxel for free-surface/whitewater density ratio (default `2.5`).
    pub rest_density: f32,
    /// Upward buoyancy acceleration applied to submerged `Bubble` particles in `m/s²` (default `7.5`).
    pub buoyancy: f32,
    /// Aerodynamic drag rate applied to airborne `Spray` droplets in `1/s` (default `0.45`).
    pub air_drag: f32,
    /// Bed/rock normal restitution coefficient in `[0.0, 0.95]` (default `0.35`).
    pub restitution: f32,
    /// Tangential bed/rock Coulomb friction coefficient in `[0.0, 0.95]` (default `0.08`).
    pub friction: f32,
    /// Minimum kinetic energy `0.5 * v²` threshold for Ihmsen whitewater spawning (default `2.0`).
    pub whitewater_ke_min: f32,
    /// Saturation kinetic energy `0.5 * v²` threshold for maximum whitewater intensity (default `16.0`).
    pub whitewater_ke_max: f32,
    /// Pressure solver strategy (default [`FlipPressureSolver::MultigridVcycle`]).
    pub pressure_solver: FlipPressureSolver,
    /// Red-Black Gauss-Seidel SOR relaxation factor `ω ∈ [0.5, 1.85]` (default `1.45`).
    pub sor_omega: f32,
    /// Micropolar vorticity confinement strength `ε >= 0.0` in `1/s` (`0.0` disables; default `1.5`).
    pub vorticity_confinement: f32,
    /// Enable smooth 2.5D rock/bed SDF normal & tangential boundary slip (default `true`).
    pub smooth_sdf_boundaries: bool,
    /// Drucker-Prager internal friction angle `φ_f` in degrees for dry `WetSand` particles (default `32.0`).
    pub granular_friction_angle_deg: f32,
    /// Capillary cohesion factor for damp `WetSand` particles (default `0.15`).
    pub granular_cohesion: f32,
    /// Cadence (in simulation steps) for GPU 3D Morton Z-order spatial particle sorting (`0` disables, default `4`).
    pub morton_sort_interval: u32,
}

impl Default for FlipGridConfig {
    fn default() -> Self {
        Self {
            dims: DEFAULT_FLIP_GRID_DIMS,
            voxel_size: 0.25,
            grid_origin: [-8.0, -2.0, -8.0],
            particle_count: DEFAULT_FLIP_PARTICLE_COUNT,
            flip_ratio: 0.95,
            gravity: 9.81,
            jacobi_iterations: 16,
            solid_walls: true,
            bed_floor_y: -1.5,
            max_velocity: 28.0,
            rest_density: 2.5,
            buoyancy: 7.5,
            air_drag: 0.45,
            restitution: 0.35,
            friction: 0.08,
            whitewater_ke_min: 2.0,
            whitewater_ke_max: 16.0,
            pressure_solver: FlipPressureSolver::MultigridVcycle,
            sor_omega: 1.45,
            vorticity_confinement: 1.5,
            smooth_sdf_boundaries: true,
            granular_friction_angle_deg: 32.0,
            granular_cohesion: 0.15,
            morton_sort_interval: 4,
        }
    }
}

impl FlipGridConfig {
    /// Sanitized grid dimensions `[nx, ny, nz]` clamped to `>= 4`.
    #[inline]
    #[must_use]
    pub const fn sanitized_dims(&self) -> [u32; 3] {
        let nx = if self.dims[0] < 4 { 4 } else { self.dims[0] };
        let ny = if self.dims[1] < 4 { 4 } else { self.dims[1] };
        let nz = if self.dims[2] < 4 { 4 } else { self.dims[2] };
        [nx, ny, nz]
    }

    /// Coarse 2-level multigrid dimensions `[ceil(nx/2), ceil(ny/2), ceil(nz/2)]`.
    #[inline]
    #[must_use]
    pub const fn coarse_dims(&self) -> [u32; 3] {
        let [nx, ny, nz] = self.sanitized_dims();
        [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)]
    }

    /// Total 3D voxel count (`nx * ny * nz`).
    #[inline]
    #[must_use]
    pub const fn voxel_count(&self) -> usize {
        let [nx, ny, nz] = self.sanitized_dims();
        (nx as usize) * (ny as usize) * (nz as usize)
    }

    /// Total coarse multigrid 3D voxel count (`cnx * cny * cnz`).
    #[inline]
    #[must_use]
    pub const fn coarse_voxel_count(&self) -> usize {
        let [cnx, cny, cnz] = self.coarse_dims();
        (cnx as usize) * (cny as usize) * (cnz as usize)
    }

    /// Total 2D XZ bed column count (`nx * nz`).
    #[inline]
    #[must_use]
    pub const fn bed_count(&self) -> usize {
        let [nx, _, nz] = self.sanitized_dims();
        (nx as usize) * (nz as usize)
    }

    /// Sanitized particle count (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn sanitized_particle_count(&self) -> u32 {
        if self.particle_count == 0 {
            1
        } else {
            self.particle_count
        }
    }

    /// Number of 2-level Multigrid V-cycles derived from `jacobi_iterations`.
    #[inline]
    #[must_use]
    pub const fn v_cycle_count(&self) -> u32 {
        let iters = if self.jacobi_iterations < 2 {
            2
        } else if self.jacobi_iterations > 64 {
            64
        } else {
            self.jacobi_iterations
        };
        let cycles = iters / 8;
        if cycles < 1 {
            1
        } else if cycles > 6 {
            6
        } else {
            cycles
        }
    }

    fn to_uniforms(&self, dt: f32) -> GpuFlipUniforms {
        let [nx, ny, nz] = self.sanitized_dims();
        let [cnx, cny, cnz] = self.coarse_dims();
        let p_count = self.sanitized_particle_count();
        let phi_rad = self.granular_friction_angle_deg.clamp(5.0, 60.0).to_radians();
        GpuFlipUniforms {
            dims: [nx, ny, nz, p_count],
            grid_origin: [
                self.grid_origin[0],
                self.grid_origin[1],
                self.grid_origin[2],
                self.voxel_size.max(0.05),
            ],
            sim_params: [
                dt.clamp(1e-5, 0.05),
                self.gravity.max(0.0),
                self.flip_ratio.clamp(0.0, 1.0),
                self.max_velocity.max(1.0),
            ],
            phys_params: [
                self.rest_density.max(0.1),
                self.buoyancy.max(0.0),
                self.air_drag.max(0.0),
                self.bed_floor_y,
            ],
            collision_params: [
                self.restitution.clamp(0.0, 0.95),
                self.friction.clamp(0.0, 0.95),
                self.whitewater_ke_min.max(0.0),
                self.whitewater_ke_max.max(self.whitewater_ke_min + 0.1),
            ],
            flags_pad: [
                u32::from(self.solid_walls),
                self.jacobi_iterations.clamp(2, 64),
                self.pressure_solver as u32,
                u32::from(self.smooth_sdf_boundaries),
            ],
            mg_vort_params: [
                self.sor_omega.clamp(0.5, 1.85),
                self.vorticity_confinement.clamp(0.0, 12.0),
                phi_rad,
                self.granular_cohesion.clamp(0.0, 2.0),
            ],
            coarse_dims: [cnx, cny, cnz, self.v_cycle_count()],
        }
    }
}

/// GPU uniform block for [`FluidFlipGpu`] (`128` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuFlipUniforms {
    /// `[nx, ny, nz, particle_count]`
    pub dims: [u32; 4],
    /// `[origin_x, origin_y, origin_z, voxel_size]`
    pub grid_origin: [f32; 4],
    /// `[dt, gravity, flip_ratio, max_velocity]`
    pub sim_params: [f32; 4],
    /// `[rest_density, buoyancy, air_drag, bed_floor_y]`
    pub phys_params: [f32; 4],
    /// `[restitution, friction, whitewater_ke_min, whitewater_ke_max]`
    pub collision_params: [f32; 4],
    /// `[solid_walls, jacobi_iterations, solver_mode, smooth_sdf_flag]`
    pub flags_pad: [u32; 4],
    /// `[sor_omega, vorticity_confinement, granular_phi_rad, granular_cohesion]`
    pub mg_vort_params: [f32; 4],
    /// `[cnx, cny, cnz, v_cycle_count]`
    pub coarse_dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuFlipUniforms>() == 128);

/// Readback summary statistics of [`FluidFlipGpu`] particle state & whitewater/granular phases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlipReadbackStats {
    pub total_count: usize,
    pub active_count: usize,
    pub liquid_count: usize,
    pub spray_count: usize,
    pub foam_count: usize,
    pub bubble_count: usize,
    pub wet_sand_count: usize,
    pub splashed_count: usize,
    pub all_finite: bool,
    pub min_pos: [f32; 3],
    pub max_pos: [f32; 3],
    pub max_speed: f32,
    pub mean_foam: f32,
}

// ============================================================================
// 2. WGSL 3D APIC/FLIP + 2-Level Multigrid RB-SOR + Vorticity + SDF + WetSand
// ============================================================================

/// Complete WGSL source for [`FluidFlipGpu`] containing all 18 compute stages:
/// - `cs_flip_build_sdf` / `cs_flip_build_sdf_grad` (smooth 2.5D rock/bed SDF & gradient)
/// - `cs_flip_clear_grid`
/// - `cs_flip_p2g` (APIC quadratic B-spline + Drucker-Prager granular shear stress)
/// - `cs_flip_grid_normalize`
/// - `cs_flip_build_mac`
/// - `cs_flip_vorticity` (3D MAC curl `ω = ∇ × v`)
/// - `cs_flip_apply_forces` (gravity + micropolar vorticity confinement + smooth SDF slip)
/// - `cs_flip_divergence`
/// - `cs_flip_pressure_jacobi` (legacy Jacobi reference)
/// - `cs_flip_pressure_rb_red` / `cs_flip_pressure_rb_black` (fine RB-SOR smoother)
/// - `cs_flip_mg_restrict` (fused fine residual + 2×2×2 restriction)
/// - `cs_flip_mg_coarse_rb_red` / `cs_flip_mg_coarse_rb_black` (coarse RB-SOR solve)
/// - `cs_flip_mg_prolongate` (trilinear prolongation & correction)
/// - `cs_flip_project_velocity`
/// - `cs_flip_g2p` (hybrid FLIP/PIC + APIC `C_p` + Drucker-Prager `WetSand` + SDF slip + Ihmsen whitewater)
pub const FLUID_FLIP_GPU_WGSL: &str = r#"
struct FlipUniforms {
    dims: vec4<u32>,             // [nx, ny, nz, particle_count]
    grid_origin: vec4<f32>,      // [ox, oy, oz, voxel_size]
    sim_params: vec4<f32>,       // [dt, gravity, flip_ratio, max_velocity]
    phys_params: vec4<f32>,      // [rest_density, buoyancy, air_drag, bed_floor_y]
    collision_params: vec4<f32>, // [restitution, friction, ke_min, ke_max]
    flags_pad: vec4<u32>,        // [solid_walls, jacobi_iters, solver_mode, smooth_sdf_flag]
    mg_vort_params: vec4<f32>,   // [sor_omega, vort_eps, granular_phi_rad, granular_cohesion]
    coarse_dims: vec4<u32>,      // [cnx, cny, cnz, v_cycle_count]
};

struct FlipParticle {
    pos_age: vec4<f32>,
    vel_mass: vec4<f32>,
    c_col0_phase: vec4<f32>,
    c_col1_foam: vec4<f32>,
    c_col2_size: vec4<f32>,
    kind_flags: vec4<u32>, // [phase, flags, rng_seed, life_ms]
};

const CELL_AIR: u32 = 0u;
const CELL_FLUID: u32 = 1u;
const CELL_SOLID: u32 = 2u;

const PHASE_LIQUID: u32 = 0u;
const PHASE_SPRAY: u32 = 1u;
const PHASE_FOAM: u32 = 2u;
const PHASE_BUBBLE: u32 = 3u;
const PHASE_WET_SAND: u32 = 4u;

const FLAG_ACTIVE: u32 = 1u;
const FLAG_SPLASHED: u32 = 2u;
const FLAG_GRANULAR: u32 = 4u;

const FIXED_SCALE: f32 = 8192.0;

@group(0) @binding(0) var<uniform> u_flip: FlipUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<FlipParticle>;
@group(0) @binding(2) var<storage, read_write> mac_accum: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> mac_vel_rw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> mac_vel_ro: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> mac_prev_ro: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> pressure_rw: array<f32>;
@group(0) @binding(7) var<storage, read> pressure_ro: array<f32>;
@group(0) @binding(8) var<storage, read_write> cell_density_rw: array<f32>;
@group(0) @binding(9) var<storage, read> cell_density_ro: array<f32>;
@group(0) @binding(10) var<storage, read_write> cell_flags_rw: array<u32>;
@group(0) @binding(11) var<storage, read> cell_flags_ro: array<u32>;
@group(0) @binding(12) var<storage, read> bed_height_mask: array<vec2<f32>>;
@group(0) @binding(13) var<storage, read_write> coarse_pressure_rw: array<f32>;
@group(0) @binding(14) var<storage, read> coarse_pressure_ro: array<f32>;
@group(0) @binding(15) var<storage, read_write> coarse_rhs_rw: array<f32>;
@group(0) @binding(16) var<storage, read_write> coarse_flags_rw: array<u32>;
@group(0) @binding(17) var<storage, read_write> bed_sdf_rw: array<vec2<u32>>;
@group(0) @binding(18) var<storage, read> bed_sdf_ro: array<vec2<u32>>;
@group(0) @binding(19) var<storage, read_write> vorticity_rw: array<vec4<f32>>;
@group(0) @binding(20) var<storage, read> vorticity_ro: array<vec4<f32>>;
@group(0) @binding(21) var<storage, read> coarse_rhs_ro: array<f32>;
@group(0) @binding(22) var<storage, read> coarse_flags_ro: array<u32>;
@group(0) @binding(23) var<storage, read> particles_ro: array<FlipParticle>;
@group(0) @binding(24) var<storage, read_write> morton_counts_rw: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read_write> morton_tags_rw: array<u32>;
@group(0) @binding(26) var<storage, read_write> particles_scratch_rw: array<FlipParticle>;

fn pack_sdf_vec4(v: vec4<f32>) -> vec2<u32> {
    let clamped = vec4<f32>(
        clamp(v.xyz, vec3<f32>(-1.0), vec3<f32>(1.0)),
        clamp(v.w, -60000.0, 60000.0),
    );
    return vec2<u32>(pack2x16float(clamped.xy), pack2x16float(clamped.zw));
}

fn unpack_sdf_vec4(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn voxel_idx(x: u32, y: u32, z: u32) -> u32 {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    return (z * ny + y) * nx + x;
}

fn coarse_idx(x: u32, y: u32, z: u32) -> u32 {
    let cnx = u_flip.coarse_dims.x;
    let cny = u_flip.coarse_dims.y;
    return (z * cny + y) * cnx + x;
}

fn bed_idx(x: u32, z: u32) -> u32 {
    return z * u_flip.dims.x + x;
}

fn quad_bspline_weights(f: f32) -> vec3<f32> {
    let a = 0.5 - f;
    let b = 0.5 + f;
    return vec3<f32>(0.5 * a * a, 0.75 - f * f, 0.5 * b * b);
}

// ----------------------------------------------------------------------------
// Pass S0/S1: Smooth 2.5D Rock/Bed Signed Distance Field & Sobel Gradient
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_build_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let dx = u_flip.grid_origin.w;
    let floor_y = u_flip.phys_params.w;
    let wy = u_flip.grid_origin.y + (f32(gid.y) + 0.5) * dx;
    let h_self = max(bed_height_mask[bed_idx(gid.x, gid.z)].x, floor_y);

    let xl = select(0u, gid.x - 1u, gid.x > 0u);
    let xr = min(gid.x + 1u, nx - 1u);
    let zt = select(0u, gid.z - 1u, gid.z > 0u);
    let zb = min(gid.z + 1u, nz - 1u);
    let hl = max(bed_height_mask[bed_idx(xl, gid.z)].x, floor_y);
    let hr = max(bed_height_mask[bed_idx(xr, gid.z)].x, floor_y);
    let ht = max(bed_height_mask[bed_idx(gid.x, zt)].x, floor_y);
    let hb = max(bed_height_mask[bed_idx(gid.x, zb)].x, floor_y);
    let sx = (hr - hl) / max(f32(xr - xl) * dx, dx);
    let sz = (hb - ht) / max(f32(zb - zt) * dx, dx);
    let n_hf = normalize(vec3<f32>(-sx, 1.0, -sz));
    let sdf_local = (wy - h_self) * n_hf.y;

    let inside = wy < h_self;
    var min_dist = abs(sdf_local);

    let gx_i = i32(gid.x);
    let gz_i = i32(gid.z);
    let nx_m1 = i32(nx) - 1;
    let nz_m1 = i32(nz) - 1;

    for (var oz = -4; oz <= 4; oz = oz + 1) {
        let nz_c = u32(clamp(gz_i + oz, 0, nz_m1));
        let foz = f32(oz);
        for (var ox = -4; ox <= 4; ox = ox + 1) {
            if (ox == 0 && oz == 0) {
                continue;
            }
            let nx_c = u32(clamp(gx_i + ox, 0, nx_m1));
            let hn = max(bed_height_mask[bed_idx(nx_c, nz_c)].x, floor_y);
            let r_center = length(vec2<f32>(f32(ox), foz)) * dx;
            let r_edge = max(r_center - 0.5 * dx, 0.0);

            if (!inside) {
                let dy = max(wy - hn, 0.0);
                let d = sqrt(r_edge * r_edge + dy * dy);
                min_dist = min(min_dist, d);
            } else {
                if (hn < wy) {
                    min_dist = min(min_dist, r_edge);
                } else {
                    let dy = hn - wy;
                    let d = sqrt(r_center * r_center + dy * dy);
                    min_dist = min(min_dist, d);
                }
            }
        }
    }

    let sdf = select(min_dist, -min_dist, inside);
    bed_sdf_rw[voxel_idx(gid.x, gid.y, gid.z)] = pack_sdf_vec4(vec4<f32>(n_hf.x, n_hf.y, n_hf.z, sdf));
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_build_sdf_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let center = unpack_sdf_vec4(bed_sdf_ro[idx]);
    let gx_i = i32(gid.x);
    let gy_i = i32(gid.y);
    let gz_i = i32(gid.z);
    let nx_m1 = i32(nx) - 1;
    let ny_m1 = i32(ny) - 1;
    let nz_m1 = i32(nz) - 1;

    // 3x3x3 Sobel-weighted smooth gradient of the 3D SDF for C1 curved boulder normals
    var grad = vec3<f32>(0.0);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        let wz_s = select(1.0, 2.0, dz == 0);
        let sz_u = u32(clamp(gz_i + dz, 0, nz_m1));
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let wy_s = select(1.0, 2.0, dy == 0);
            let sy_u = u32(clamp(gy_i + dy, 0, ny_m1));
            for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
                let wx_s = select(1.0, 2.0, dx_i == 0);
                let sx_u = u32(clamp(gx_i + dx_i, 0, nx_m1));
                let s_val = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(sx_u, sy_u, sz_u)]).w;
                grad.x += f32(dx_i) * wy_s * wz_s * s_val;
                grad.y += f32(dy) * wx_s * wz_s * s_val;
                grad.z += f32(dz) * wx_s * wy_s * s_val;
            }
        }
    }

    let glen = length(grad);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), grad / glen, glen > 1e-5);
    bed_sdf_rw[idx] = pack_sdf_vec4(vec4<f32>(n.x, n.y, n.z, center.w));
}

// ----------------------------------------------------------------------------
// Pass M0/M1/M2: 12-bit 3D Morton Z-Order Particle Spatial Sort (4,096 buckets)
// ----------------------------------------------------------------------------
fn expand_morton_4bits(v_in: u32) -> u32 {
    var v = v_in & 15u;
    v = (v | (v << 4u)) & 0x00C3u;
    v = (v | (v << 2u)) & 0x0249u;
    return v;
}

fn particle_morton_bucket(pos: vec3<f32>) -> u32 {
    let origin = u_flip.grid_origin.xyz;
    let dx = u_flip.grid_origin.w;
    let span = vec3<f32>(f32(u_flip.dims.x), f32(u_flip.dims.y), f32(u_flip.dims.z)) * dx;
    let norm = clamp((pos - origin) / max(span, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(0.9999));
    let mx = u32(norm.x * 16.0);
    let my = u32(norm.y * 16.0);
    let mz = u32(norm.z * 16.0);
    return expand_morton_4bits(mx) | (expand_morton_4bits(mz) << 1u) | (expand_morton_4bits(my) << 2u);
}

@compute @workgroup_size(256, 1, 1)
fn cs_flip_morton_clear(@builtin(local_invocation_index) lid: u32) {
    let base = lid * 16u;
    for (var k = 0u; k < 16u; k = k + 1u) {
        atomicStore(&morton_counts_rw[base + k], 0u);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_flip_morton_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= u_flip.dims.w) {
        return;
    }
    let pos = particles_ro[pid].pos_age.xyz;
    let bucket = particle_morton_bucket(pos);
    let slot = atomicAdd(&morton_counts_rw[bucket], 1u);
    morton_tags_rw[pid] = (bucket << 20u) | (slot & 0xFFFFFu);
}

var<workgroup> wg_morton_scan: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_flip_morton_prefix(@builtin(local_invocation_index) lid: u32) {
    let base = lid * 16u;
    var local_counts: array<u32, 16>;
    var block_sum = 0u;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let c = atomicLoad(&morton_counts_rw[base + k]);
        local_counts[k] = c;
        block_sum = block_sum + c;
    }
    wg_morton_scan[lid] = block_sum;
    workgroupBarrier();

    for (var stride = 1u; stride < 256u; stride = stride << 1u) {
        var add_v = 0u;
        if (lid >= stride) {
            add_v = wg_morton_scan[lid - stride];
        }
        workgroupBarrier();
        wg_morton_scan[lid] = wg_morton_scan[lid] + add_v;
        workgroupBarrier();
    }

    var running = select(0u, wg_morton_scan[lid - 1u], lid > 0u);
    for (var k = 0u; k < 16u; k = k + 1u) {
        atomicStore(&morton_counts_rw[base + k], running);
        running = running + local_counts[k];
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_flip_morton_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= u_flip.dims.w) {
        return;
    }
    let tag = morton_tags_rw[pid];
    let bucket = tag >> 20u;
    let slot = tag & 0xFFFFFu;
    let dst = atomicLoad(&morton_counts_rw[bucket]) + slot;
    if (dst < u_flip.dims.w) {
        particles_scratch_rw[dst] = particles_ro[pid];
    }
}

// ----------------------------------------------------------------------------
// Pass 0: Mark solid bed/rock/wall boundary voxels (mac_accum cleared via DMA)
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let dx = u_flip.grid_origin.w;
    let voxel_y = u_flip.grid_origin.y + (f32(gid.y) + 0.5) * dx;
    let bed = bed_height_mask[bed_idx(gid.x, gid.z)];
    let bed_y = max(bed.x, u_flip.phys_params.w);
    let solid_walls = u_flip.flags_pad.x != 0u;
    let smooth_sdf = u_flip.flags_pad.w != 0u;

    var is_solid = voxel_y <= bed_y;
    if (smooth_sdf) {
        let sdf = unpack_sdf_vec4(bed_sdf_ro[idx]).w;
        is_solid = sdf <= -0.15 * dx;
    }
    if (gid.y == 0u) {
        is_solid = true;
    }
    if (solid_walls && (gid.x == 0u || gid.x + 1u == nx || gid.z == 0u || gid.z + 1u == nz)) {
        is_solid = true;
    }

    let flag = select(CELL_AIR, CELL_SOLID, is_solid);
    cell_flags_rw[idx] = flag;
    cell_density_rw[idx] = 0.0;
    pressure_rw[idx] = 0.0;
    mac_vel_rw[idx] = vec4<f32>(0.0, 0.0, 0.0, f32(flag));
    let m_base = idx * 4u;
    atomicStore(&mac_accum[m_base + 0u], 0);
    atomicStore(&mac_accum[m_base + 1u], 0);
    atomicStore(&mac_accum[m_base + 2u], 0);
    atomicStore(&mac_accum[m_base + 3u], 0);
}

// ----------------------------------------------------------------------------
// Pass 1: Quadratic B-spline APIC P2G scatter (+ Drucker-Prager WetSand stress)
// ----------------------------------------------------------------------------
fn drucker_prager_effective_c(
    c_mat: mat3x3<f32>,
    saturation: f32,
    phi_rad: f32,
    cohesion: f32
) -> mat3x3<f32> {
    let c_t = transpose(c_mat);
    let d_sym = 0.5 * (c_mat + c_t);
    let w_spin = 0.5 * (c_mat - c_t);

    let trace_d = d_sym[0].x + d_sym[1].y + d_sym[2].z;
    let mean_d = trace_d / 3.0;
    let iso = mat3x3<f32>(
        vec3<f32>(mean_d, 0.0, 0.0),
        vec3<f32>(0.0, mean_d, 0.0),
        vec3<f32>(0.0, 0.0, mean_d)
    );
    let d_dev = d_sym - iso;
    let dev_norm = sqrt(
        dot(d_dev[0], d_dev[0]) + dot(d_dev[1], d_dev[1]) + dot(d_dev[2], d_dev[2])
    );

    let s_wet = clamp(saturation, 0.0, 1.0);
    let phi_eff = clamp(phi_rad * (1.0 - 0.65 * s_wet), 0.05, 1.2);
    let sin_phi = sin(phi_eff);
    let alpha_dp = 0.81649658 * (2.0 * sin_phi) / max(3.0 - sin_phi, 0.5);
    let eff_coh = cohesion * (1.0 - 0.70 * s_wet);

    // Confining pressure proxy from volumetric compression + overburden gravity weight
    let p_conf = max(-trace_d, 0.0) + 2.4 * (1.0 - 0.55 * s_wet);
    let yield_rate = alpha_dp * (p_conf + eff_coh) * 4.5;

    var shear_resist = 0.0;
    if (dev_norm > 1e-5) {
        let yield_ratio = min(1.0, yield_rate / dev_norm);
        shear_resist = 0.85 * yield_ratio;
    } else {
        shear_resist = 0.85;
    }

    // Resist shear below Drucker-Prager cone; yield plastically above cone.
    let vol_scale = select(1.0, 0.65, trace_d < 0.0);
    return w_spin + iso * vol_scale + d_dev * (1.0 - shear_resist);
}

// 8x6x8 workgroup-local atomic accumulator tile: 384 voxels * 4 atomic<i32> = 6,144 B + 16 B anchor <= 8 KB.
var<workgroup> wg_p2g_tile: array<atomic<i32>, 1536>;
var<workgroup> wg_p2g_origin: vec3<i32>;
var<workgroup> wg_p2g_has_anchor: u32;

@compute @workgroup_size(64, 1, 1)
fn cs_flip_p2g(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let pid = gid.x;
    let lid = lid_v.x;
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let total_p = u_flip.dims.w;
    let origin = u_flip.grid_origin.xyz;
    let dx = u_flip.grid_origin.w;
    let g_max = vec3<f32>(f32(nx) - 2.001, f32(ny) - 2.001, f32(nz) - 2.001);

    // Clear 384-voxel workgroup tile (6 voxels per thread) + select workgroup anchor from median particle.
    let clear_base = lid * 24u;
    for (var k = 0u; k < 24u; k = k + 1u) {
        atomicStore(&wg_p2g_tile[clear_base + k], 0);
    }
    if (lid == 0u) {
        let mid_pid = min(wg_id.x * 64u + 32u, total_p - 1u);
        let anchor_p = particles[mid_pid];
        if ((anchor_p.kind_flags.y & FLAG_ACTIVE) != 0u) {
            let g_a = clamp((anchor_p.pos_age.xyz - origin) / dx, vec3<f32>(1.0), g_max);
            wg_p2g_origin = vec3<i32>(floor(g_a)) - vec3<i32>(3, 2, 3);
            wg_p2g_has_anchor = 1u;
        } else {
            wg_p2g_origin = vec3<i32>(0);
            wg_p2g_has_anchor = 0u;
        }
    }
    workgroupBarrier();

    if (pid < total_p) {
        let p = particles[pid];
        if ((p.kind_flags.y & FLAG_ACTIVE) != 0u) {
            let max_vel = u_flip.sim_params.w * 2.0;
            let pos = p.pos_age.xyz;
            let vel = p.vel_mass.xyz;
            let mass = clamp(p.vel_mass.w, 0.05, 10.0);
            let is_granular = ((p.kind_flags.y & FLAG_GRANULAR) != 0u) || (p.kind_flags.x == PHASE_WET_SAND);
            var c_mat = mat3x3<f32>(
                p.c_col0_phase.xyz,
                p.c_col1_foam.xyz,
                p.c_col2_size.xyz
            );
            if (is_granular) {
                c_mat = drucker_prager_effective_c(
                    c_mat,
                    p.c_col1_foam.w,
                    u_flip.mg_vort_params.z,
                    u_flip.mg_vort_params.w
                );
            }

            let g = (pos - origin) / dx;
            let g_safe = clamp(g, vec3<f32>(1.0, 1.0, 1.0), g_max);
            let cell_base = vec3<i32>(floor(g_safe));
            let f = g_safe - (vec3<f32>(cell_base) + 0.5);

            let wx = quad_bspline_weights(f.x);
            let wy = quad_bspline_weights(f.y);
            let wz = quad_bspline_weights(f.z);

            let tile_origin = wg_p2g_origin;
            let rel_base = cell_base - tile_origin;
            let fits_tile = (wg_p2g_has_anchor != 0u)
                && (rel_base.x >= 1 && rel_base.x <= 6)
                && (rel_base.y >= 1 && rel_base.y <= 4)
                && (rel_base.z >= 1 && rel_base.z <= 6);

            if (fits_tile) {
                for (var dz = -1; dz <= 1; dz = dz + 1) {
                    let wz_v = wz[u32(dz + 1)];
                    let lz = u32(rel_base.z + dz);
                    let gz = u32(cell_base.z + dz);
                    for (var dy = -1; dy <= 1; dy = dy + 1) {
                        let wyz_v = wy[u32(dy + 1)] * wz_v;
                        let ly = u32(rel_base.y + dy);
                        let gy = u32(cell_base.y + dy);
                        for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
                            let w = wx[u32(dx_i + 1)] * wyz_v;
                            if (w < 1e-5) {
                                continue;
                            }
                            let mw = mass * w;
                            let m_fixed = i32(round(clamp(mw * FIXED_SCALE, 0.0, 2000000.0)));
                            if (m_fixed <= 0) {
                                continue;
                            }
                            let lx = u32(rel_base.x + dx_i);
                            let gx = u32(cell_base.x + dx_i);
                            let node_g = vec3<f32>(f32(gx) + 0.5, f32(gy) + 0.5, f32(gz) + 0.5);
                            let dpos = (node_g - g_safe) * dx;
                            let v_apic = clamp(vel + c_mat * dpos, vec3<f32>(-max_vel), vec3<f32>(max_vel));

                            let t_base = ((lz * 6u + ly) * 8u + lx) * 4u;
                            let mx_fixed = i32(round(clamp(mw * v_apic.x * FIXED_SCALE, -10000000.0, 10000000.0)));
                            let my_fixed = i32(round(clamp(mw * v_apic.y * FIXED_SCALE, -10000000.0, 10000000.0)));
                            let mz_fixed = i32(round(clamp(mw * v_apic.z * FIXED_SCALE, -10000000.0, 10000000.0)));

                            atomicAdd(&wg_p2g_tile[t_base + 0u], mx_fixed);
                            atomicAdd(&wg_p2g_tile[t_base + 1u], my_fixed);
                            atomicAdd(&wg_p2g_tile[t_base + 2u], mz_fixed);
                            atomicAdd(&wg_p2g_tile[t_base + 3u], m_fixed);
                        }
                    }
                }
            } else {
                for (var dz = -1; dz <= 1; dz = dz + 1) {
                    let wz_v = wz[u32(dz + 1)];
                    let gz = u32(cell_base.z + dz);
                    for (var dy = -1; dy <= 1; dy = dy + 1) {
                        let wyz_v = wy[u32(dy + 1)] * wz_v;
                        let gy = u32(cell_base.y + dy);
                        for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
                            let w = wx[u32(dx_i + 1)] * wyz_v;
                            if (w < 1e-5) {
                                continue;
                            }
                            let gx = u32(cell_base.x + dx_i);
                            let n_idx = voxel_idx(gx, gy, gz);
                            if (cell_flags_ro[n_idx] == CELL_SOLID) {
                                continue;
                            }

                            let node_g = vec3<f32>(f32(gx) + 0.5, f32(gy) + 0.5, f32(gz) + 0.5);
                            let dpos = (node_g - g_safe) * dx;
                            let v_apic = clamp(vel + c_mat * dpos, vec3<f32>(-max_vel), vec3<f32>(max_vel));

                            let mw = mass * w;
                            let m_fixed = i32(round(clamp(mw * FIXED_SCALE, 0.0, 2000000.0)));
                            if (m_fixed <= 0) {
                                continue;
                            }

                            let base = n_idx * 4u;
                            let mx_fixed = i32(round(clamp(mw * v_apic.x * FIXED_SCALE, -10000000.0, 10000000.0)));
                            let my_fixed = i32(round(clamp(mw * v_apic.y * FIXED_SCALE, -10000000.0, 10000000.0)));
                            let mz_fixed = i32(round(clamp(mw * v_apic.z * FIXED_SCALE, -10000000.0, 10000000.0)));

                            atomicAdd(&mac_accum[base + 0u], mx_fixed);
                            atomicAdd(&mac_accum[base + 1u], my_fixed);
                            atomicAdd(&mac_accum[base + 2u], mz_fixed);
                            atomicAdd(&mac_accum[base + 3u], m_fixed);
                        }
                    }
                }
            }
        }
    }

    workgroupBarrier();

    if (wg_p2g_has_anchor != 0u) {
        let tile_origin = wg_p2g_origin;
        let nx_i = i32(nx);
        let ny_i = i32(ny);
        let nz_i = i32(nz);
        for (var v = lid; v < 384u; v = v + 64u) {
            let t_base = v * 4u;
            let m_sum = atomicLoad(&wg_p2g_tile[t_base + 3u]);
            if (m_sum <= 0) {
                continue;
            }
            let lx = i32(v & 7u);
            let ly = i32((v >> 3u) % 6u);
            let lz = i32(v >> 3u) / 6;
            let gx = tile_origin.x + lx;
            let gy = tile_origin.y + ly;
            let gz = tile_origin.z + lz;
            if (gx >= 0 && gx < nx_i && gy >= 0 && gy < ny_i && gz >= 0 && gz < nz_i) {
                let n_idx = voxel_idx(u32(gx), u32(gy), u32(gz));
                if (cell_flags_ro[n_idx] != CELL_SOLID) {
                    let g_base = n_idx * 4u;
                    atomicAdd(&mac_accum[g_base + 0u], atomicLoad(&wg_p2g_tile[t_base + 0u]));
                    atomicAdd(&mac_accum[g_base + 1u], atomicLoad(&wg_p2g_tile[t_base + 1u]));
                    atomicAdd(&mac_accum[g_base + 2u], atomicLoad(&wg_p2g_tile[t_base + 2u]));
                    atomicAdd(&mac_accum[g_base + 3u], m_sum);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Pass 2+3 Fused: Normalize P2G grid momentum -> cell_flags, cell_density & staggered MAC faces
// ----------------------------------------------------------------------------
fn eval_norm_cell(gx: u32, gy: u32, gz: u32) -> vec4<f32> {
    let idx = voxel_idx(gx, gy, gz);
    if (u32(mac_vel_ro[idx].w + 0.5) == CELL_SOLID) {
        return vec4<f32>(0.0, 0.0, 0.0, f32(CELL_SOLID));
    }
    let base = idx * 4u;
    let m_fixed = atomicLoad(&mac_accum[base + 3u]);
    if (m_fixed > 0) {
        let inv_m = 1.0 / f32(m_fixed);
        let vx = f32(atomicLoad(&mac_accum[base + 0u])) * inv_m;
        let vy = f32(atomicLoad(&mac_accum[base + 1u])) * inv_m;
        let vz = f32(atomicLoad(&mac_accum[base + 2u])) * inv_m;
        let max_v = u_flip.sim_params.w;
        let v = clamp(vec3<f32>(vx, vy, vz), vec3<f32>(-max_v), vec3<f32>(max_v));
        return vec4<f32>(v, f32(CELL_FLUID));
    }
    return vec4<f32>(0.0, 0.0, 0.0, f32(CELL_AIR));
}

var<workgroup> wg_norm_tile: array<vec4<f32>, 64>;

@compute @workgroup_size(8, 4, 2)
fn cs_flip_normalize_and_build_mac(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let in_bounds = gid.x < nx && gid.y < ny && gid.z < nz;
    let lid_flat = (lid.z * 4u + lid.y) * 8u + lid.x;

    var self_val = vec4<f32>(0.0, 0.0, 0.0, f32(CELL_AIR));
    if (in_bounds) {
        let idx = voxel_idx(gid.x, gid.y, gid.z);
        if (u32(mac_vel_ro[idx].w + 0.5) == CELL_SOLID) {
            self_val = vec4<f32>(0.0, 0.0, 0.0, f32(CELL_SOLID));
            cell_flags_rw[idx] = CELL_SOLID;
            cell_density_rw[idx] = 0.0;
        } else {
            let base = idx * 4u;
            let m_fixed = atomicLoad(&mac_accum[base + 3u]);
            if (m_fixed > 0) {
                let inv_m = 1.0 / f32(m_fixed);
                let vx = f32(atomicLoad(&mac_accum[base + 0u])) * inv_m;
                let vy = f32(atomicLoad(&mac_accum[base + 1u])) * inv_m;
                let vz = f32(atomicLoad(&mac_accum[base + 2u])) * inv_m;
                let max_v = u_flip.sim_params.w;
                let v = clamp(vec3<f32>(vx, vy, vz), vec3<f32>(-max_v), vec3<f32>(max_v));
                self_val = vec4<f32>(v, f32(CELL_FLUID));
                cell_flags_rw[idx] = CELL_FLUID;
                cell_density_rw[idx] = f32(m_fixed) / FIXED_SCALE;
            } else {
                cell_flags_rw[idx] = CELL_AIR;
                cell_density_rw[idx] = 0.0;
            }
        }
    }
    wg_norm_tile[lid_flat] = self_val;
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let f_c = u32(self_val.w + 0.5);
    let v_c = self_val.xyz;
    let solid_walls = u_flip.flags_pad.x != 0u;

    var u_face = 0.0;
    if (gid.x > 0u) {
        let nb = select(
            eval_norm_cell(gid.x - 1u, gid.y, gid.z),
            wg_norm_tile[lid_flat - 1u],
            lid.x > 0u
        );
        u_face = face_avg(u32(nb.w + 0.5), nb.x, f_c, v_c.x);
    } else if (!solid_walls && f_c == CELL_FLUID) {
        u_face = v_c.x;
    }

    var v_face = 0.0;
    if (gid.y > 0u) {
        let nb = select(
            eval_norm_cell(gid.x, gid.y - 1u, gid.z),
            wg_norm_tile[lid_flat - 8u],
            lid.y > 0u
        );
        v_face = face_avg(u32(nb.w + 0.5), nb.y, f_c, v_c.y);
    }

    var w_face = 0.0;
    if (gid.z > 0u) {
        let nb = select(
            eval_norm_cell(gid.x, gid.y, gid.z - 1u),
            wg_norm_tile[lid_flat - 32u],
            lid.z > 0u
        );
        w_face = face_avg(u32(nb.w + 0.5), nb.z, f_c, v_c.z);
    } else if (!solid_walls && f_c == CELL_FLUID) {
        w_face = v_c.z;
    }

    mac_vel_rw[idx] = vec4<f32>(u_face, v_face, w_face, 0.0);
}

// ----------------------------------------------------------------------------
// Pass 2: Normalize P2G grid momentum -> cell velocities & fluid flags
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_grid_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    if (cell_flags_rw[idx] == CELL_SOLID) {
        cell_density_rw[idx] = 0.0;
        mac_vel_rw[idx] = vec4<f32>(0.0, 0.0, 0.0, f32(CELL_SOLID));
        return;
    }

    let base = idx * 4u;
    let m_fixed = atomicLoad(&mac_accum[base + 3u]);
    if (m_fixed > 0) {
        let inv_m = 1.0 / f32(m_fixed);
        let vx = f32(atomicLoad(&mac_accum[base + 0u])) * inv_m;
        let vy = f32(atomicLoad(&mac_accum[base + 1u])) * inv_m;
        let vz = f32(atomicLoad(&mac_accum[base + 2u])) * inv_m;
        let max_v = u_flip.sim_params.w;
        let v = clamp(vec3<f32>(vx, vy, vz), vec3<f32>(-max_v), vec3<f32>(max_v));

        cell_flags_rw[idx] = CELL_FLUID;
        cell_density_rw[idx] = f32(m_fixed) / FIXED_SCALE;
        mac_vel_rw[idx] = vec4<f32>(v, f32(CELL_FLUID));
    } else {
        cell_flags_rw[idx] = CELL_AIR;
        cell_density_rw[idx] = 0.0;
        mac_vel_rw[idx] = vec4<f32>(0.0, 0.0, 0.0, f32(CELL_AIR));
    }
}

// ----------------------------------------------------------------------------
// Pass 3: Convert cell velocities -> staggered pre-force MAC faces (mac_vel_prev)
// ----------------------------------------------------------------------------
fn face_avg(f_a: u32, v_a: f32, f_b: u32, v_b: f32) -> f32 {
    if (f_a == CELL_SOLID || f_b == CELL_SOLID) {
        return 0.0;
    }
    if (f_a == CELL_FLUID && f_b == CELL_FLUID) {
        return 0.5 * (v_a + v_b);
    }
    if (f_a == CELL_FLUID) {
        return v_a;
    }
    if (f_b == CELL_FLUID) {
        return v_b;
    }
    return 0.0;
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_build_mac(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let f_c = cell_flags_ro[idx];
    let v_c = mac_vel_ro[idx].xyz;
    let solid_walls = u_flip.flags_pad.x != 0u;

    var u_face = 0.0;
    if (gid.x > 0u) {
        let l_idx = voxel_idx(gid.x - 1u, gid.y, gid.z);
        u_face = face_avg(cell_flags_ro[l_idx], mac_vel_ro[l_idx].x, f_c, v_c.x);
    } else if (!solid_walls && f_c == CELL_FLUID) {
        u_face = v_c.x;
    }

    var v_face = 0.0;
    if (gid.y > 0u) {
        let b_idx = voxel_idx(gid.x, gid.y - 1u, gid.z);
        v_face = face_avg(cell_flags_ro[b_idx], mac_vel_ro[b_idx].y, f_c, v_c.y);
    }

    var w_face = 0.0;
    if (gid.z > 0u) {
        let n_idx = voxel_idx(gid.x, gid.y, gid.z - 1u);
        w_face = face_avg(cell_flags_ro[n_idx], mac_vel_ro[n_idx].z, f_c, v_c.z);
    } else if (!solid_walls && f_c == CELL_FLUID) {
        w_face = v_c.z;
    }

    mac_vel_rw[idx] = vec4<f32>(u_face, v_face, w_face, 0.0);
}

// ----------------------------------------------------------------------------
// Pass 3b: Compute 3D curl ω = ∇ × v and |ω| on fluid cells (micropolar vorticity)
// ----------------------------------------------------------------------------
fn cell_center_prev_vel(gx: u32, gy: u32, gz: u32) -> vec3<f32> {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let c = mac_prev_ro[voxel_idx(gx, gy, gz)].xyz;
    let ur = select(0.0, mac_prev_ro[voxel_idx(gx + 1u, gy, gz)].x, gx + 1u < nx);
    let vt = select(0.0, mac_prev_ro[voxel_idx(gx, gy + 1u, gz)].y, gy + 1u < ny);
    let wf = select(0.0, mac_prev_ro[voxel_idx(gx, gy, gz + 1u)].z, gz + 1u < nz);
    return 0.5 * vec3<f32>(c.x + ur, c.y + vt, c.z + wf);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_vorticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        return;
    }

    let dx = u_flip.grid_origin.w;
    let inv_2dx = 0.5 / dx;
    let vc = cell_center_prev_vel(gid.x, gid.y, gid.z);

    var vl = vc;
    if (gid.x > 0u && cell_flags_ro[voxel_idx(gid.x - 1u, gid.y, gid.z)] == CELL_FLUID) {
        vl = cell_center_prev_vel(gid.x - 1u, gid.y, gid.z);
    }
    var vr = vc;
    if (gid.x + 1u < nx && cell_flags_ro[voxel_idx(gid.x + 1u, gid.y, gid.z)] == CELL_FLUID) {
        vr = cell_center_prev_vel(gid.x + 1u, gid.y, gid.z);
    }
    var vb = vc;
    if (gid.y > 0u && cell_flags_ro[voxel_idx(gid.x, gid.y - 1u, gid.z)] == CELL_FLUID) {
        vb = cell_center_prev_vel(gid.x, gid.y - 1u, gid.z);
    }
    var vt = vc;
    if (gid.y + 1u < ny && cell_flags_ro[voxel_idx(gid.x, gid.y + 1u, gid.z)] == CELL_FLUID) {
        vt = cell_center_prev_vel(gid.x, gid.y + 1u, gid.z);
    }
    var vn = vc;
    if (gid.z > 0u && cell_flags_ro[voxel_idx(gid.x, gid.y, gid.z - 1u)] == CELL_FLUID) {
        vn = cell_center_prev_vel(gid.x, gid.y, gid.z - 1u);
    }
    var vf = vc;
    if (gid.z + 1u < nz && cell_flags_ro[voxel_idx(gid.x, gid.y, gid.z + 1u)] == CELL_FLUID) {
        vf = cell_center_prev_vel(gid.x, gid.y, gid.z + 1u);
    }

    let dw_dy = (vt.z - vb.z) * inv_2dx;
    let dv_dz = (vf.y - vn.y) * inv_2dx;
    let du_dz = (vf.x - vn.x) * inv_2dx;
    let dw_dx = (vr.z - vl.z) * inv_2dx;
    let dv_dx = (vr.y - vl.y) * inv_2dx;
    let du_dy = (vt.x - vb.x) * inv_2dx;

    let max_omega = u_flip.sim_params.w / max(dx, 0.05);
    var omega = vec3<f32>(dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy);
    let mag = length(omega);
    if (mag > max_omega) {
        omega = omega * (max_omega / mag);
    }
    vorticity_rw[idx] = vec4<f32>(omega, min(mag, max_omega));
}

// ----------------------------------------------------------------------------
// Pass 4: Apply gravity, micropolar vorticity confinement & smooth SDF slip
// ----------------------------------------------------------------------------
fn vort_dv_for_cell(gx: u32, gy: u32, gz: u32) -> vec3<f32> {
    let eps = u_flip.mg_vort_params.y;
    if (eps <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let idx = voxel_idx(gx, gy, gz);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        return vec3<f32>(0.0);
    }
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let dx = u_flip.grid_origin.w;
    let dt = u_flip.sim_params.x;
    let max_v = u_flip.sim_params.w;

    let vc = vorticity_ro[idx];
    let mag_c = vc.w;
    if (mag_c <= 1e-5) {
        return vec3<f32>(0.0);
    }

    var mag_l = mag_c;
    if (gx > 0u && cell_flags_ro[voxel_idx(gx - 1u, gy, gz)] == CELL_FLUID) {
        mag_l = vorticity_ro[voxel_idx(gx - 1u, gy, gz)].w;
    }
    var mag_r = mag_c;
    if (gx + 1u < nx && cell_flags_ro[voxel_idx(gx + 1u, gy, gz)] == CELL_FLUID) {
        mag_r = vorticity_ro[voxel_idx(gx + 1u, gy, gz)].w;
    }
    var mag_b = mag_c;
    if (gy > 0u && cell_flags_ro[voxel_idx(gx, gy - 1u, gz)] == CELL_FLUID) {
        mag_b = vorticity_ro[voxel_idx(gx, gy - 1u, gz)].w;
    }
    var mag_t = mag_c;
    if (gy + 1u < ny && cell_flags_ro[voxel_idx(gx, gy + 1u, gz)] == CELL_FLUID) {
        mag_t = vorticity_ro[voxel_idx(gx, gy + 1u, gz)].w;
    }
    var mag_n = mag_c;
    if (gz > 0u && cell_flags_ro[voxel_idx(gx, gy, gz - 1u)] == CELL_FLUID) {
        mag_n = vorticity_ro[voxel_idx(gx, gy, gz - 1u)].w;
    }
    var mag_f = mag_c;
    if (gz + 1u < nz && cell_flags_ro[voxel_idx(gx, gy, gz + 1u)] == CELL_FLUID) {
        mag_f = vorticity_ro[voxel_idx(gx, gy, gz + 1u)].w;
    }

    let grad_mag = vec3<f32>(mag_r - mag_l, mag_t - mag_b, mag_f - mag_n) / (2.0 * dx);
    let n_vort = grad_mag / (length(grad_mag) + 1e-5);
    var dv = (eps * dt * dx) * cross(n_vort, vc.xyz);

    // Energy-safe clamp so vorticity confinement boosts rotational swirls without blowups
    let dv_cap = clamp(max_v * 0.25 * dt * 10.0, 0.15, max_v * 0.15);
    let dv_len = length(dv);
    if (dv_len > dv_cap) {
        dv = dv * (dv_cap / dv_len);
    }
    return dv;
}

fn sdf_slip_corr_for_cell(gx: u32, gy: u32, gz: u32) -> vec3<f32> {
    if (u_flip.flags_pad.w == 0u) {
        return vec3<f32>(0.0);
    }
    let idx = voxel_idx(gx, gy, gz);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        return vec3<f32>(0.0);
    }
    let dx = u_flip.grid_origin.w;
    let sdf_v = unpack_sdf_vec4(bed_sdf_ro[idx]);
    let sdf = sdf_v.w;
    let band = 1.15 * dx;
    if (sdf >= band || sdf <= -0.15 * dx) {
        return vec3<f32>(0.0);
    }
    let v_cell = cell_center_prev_vel(gx, gy, gz);
    let n_sdf = sdf_v.xyz;
    let vn = dot(v_cell, n_sdf);
    if (vn >= 0.0) {
        return vec3<f32>(0.0);
    }
    let w_slip = (1.0 - smoothstep(0.0, band, max(sdf, 0.0))) * 0.65;
    return -vn * n_sdf * w_slip;
}

var<workgroup> wg_dv_tile: array<vec3<f32>, 64>;

@compute @workgroup_size(8, 4, 2)
fn cs_flip_apply_forces(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let in_bounds = gid.x < nx && gid.y < ny && gid.z < nz;
    let lid_flat = (lid.z * 4u + lid.y) * 8u + lid.x;

    var f_c = CELL_SOLID;
    var dv_c = vec3<f32>(0.0);
    if (in_bounds) {
        let idx = voxel_idx(gid.x, gid.y, gid.z);
        f_c = cell_flags_ro[idx];
        if (f_c == CELL_FLUID) {
            dv_c = vort_dv_for_cell(gid.x, gid.y, gid.z) + sdf_slip_corr_for_cell(gid.x, gid.y, gid.z);
        }
    }
    wg_dv_tile[lid_flat] = dv_c;
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let dt = u_flip.sim_params.x;
    let gravity = u_flip.sim_params.y;
    let max_v = u_flip.sim_params.w;

    var v = mac_prev_ro[idx].xyz;

    if (gid.x > 0u) {
        let l_idx = voxel_idx(gid.x - 1u, gid.y, gid.z);
        let f_l = cell_flags_ro[l_idx];
        if (f_c != CELL_SOLID && f_l != CELL_SOLID && (f_c == CELL_FLUID || f_l == CELL_FLUID)) {
            var dv_l = vec3<f32>(0.0);
            if (lid.x > 0u) {
                dv_l = wg_dv_tile[lid_flat - 1u];
            } else if (f_l == CELL_FLUID) {
                dv_l = vort_dv_for_cell(gid.x - 1u, gid.y, gid.z) + sdf_slip_corr_for_cell(gid.x - 1u, gid.y, gid.z);
            }
            let dv_x = face_avg(f_l, dv_l.x, f_c, dv_c.x);
            v.x = clamp(v.x + dv_x, -max_v, max_v);
        }
    }

    if (gid.y > 0u) {
        let b_idx = voxel_idx(gid.x, gid.y - 1u, gid.z);
        let f_b = cell_flags_ro[b_idx];
        if (f_c != CELL_SOLID && f_b != CELL_SOLID && (f_c == CELL_FLUID || f_b == CELL_FLUID)) {
            var dv_b = vec3<f32>(0.0);
            if (lid.y > 0u) {
                dv_b = wg_dv_tile[lid_flat - 8u];
            } else if (f_b == CELL_FLUID) {
                dv_b = vort_dv_for_cell(gid.x, gid.y - 1u, gid.z) + sdf_slip_corr_for_cell(gid.x, gid.y - 1u, gid.z);
            }
            let dv_y = face_avg(f_b, dv_b.y, f_c, dv_c.y);
            v.y = clamp(v.y - gravity * dt + dv_y, -max_v, max_v);
        }
    }

    if (gid.z > 0u) {
        let n_idx = voxel_idx(gid.x, gid.y, gid.z - 1u);
        let f_n = cell_flags_ro[n_idx];
        if (f_c != CELL_SOLID && f_n != CELL_SOLID && (f_c == CELL_FLUID || f_n == CELL_FLUID)) {
            var dv_n = vec3<f32>(0.0);
            if (lid.z > 0u) {
                dv_n = wg_dv_tile[lid_flat - 32u];
            } else if (f_n == CELL_FLUID) {
                dv_n = vort_dv_for_cell(gid.x, gid.y, gid.z - 1u) + sdf_slip_corr_for_cell(gid.x, gid.y, gid.z - 1u);
            }
            let dv_z = face_avg(f_n, dv_n.z, f_c, dv_c.z);
            v.z = clamp(v.z + dv_z, -max_v, max_v);
        }
    }

    mac_vel_rw[idx] = vec4<f32>(v, f32(f_c));
}

// ----------------------------------------------------------------------------
// Pass 5: Compute MAC velocity divergence into mac_vel_prev.w
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let f_c = cell_flags_ro[idx];
    if (f_c != CELL_FLUID) {
        mac_vel_rw[idx].w = 0.0;
        return;
    }

    let dx = u_flip.grid_origin.w;
    let c_mac = mac_vel_ro[idx].xyz;
    let u_r = select(0.0, mac_vel_ro[voxel_idx(gid.x + 1u, gid.y, gid.z)].x, gid.x + 1u < nx);
    let v_t = select(0.0, mac_vel_ro[voxel_idx(gid.x, gid.y + 1u, gid.z)].y, gid.y + 1u < ny);
    let w_f = select(0.0, mac_vel_ro[voxel_idx(gid.x, gid.y, gid.z + 1u)].z, gid.z + 1u < nz);

    let div = ((u_r - c_mac.x) + (v_t - c_mac.y) + (w_f - c_mac.z)) / dx;
    mac_vel_rw[idx].w = div;
}

// ----------------------------------------------------------------------------
// Pass 6a: Legacy Jacobi Poisson pressure solver (reference / A-B baseline)
// ----------------------------------------------------------------------------
fn fine_pressure_stencil_ro(gx: u32, gy: u32, gz: u32) -> vec2<f32> {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let solid_walls = u_flip.flags_pad.x != 0u;
    var p_sum = 0.0;
    var valid_faces = 0.0;

    if (gx > 0u) {
        let nb = voxel_idx(gx - 1u, gy, gz);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (gx + 1u < nx) {
        let nb = voxel_idx(gx + 1u, gy, gz);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gy > 0u) {
        let nb = voxel_idx(gx, gy - 1u, gz);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gy + 1u < ny) {
        let nb = voxel_idx(gx, gy + 1u, gz);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gz > 0u) {
        let nb = voxel_idx(gx, gy, gz - 1u);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (gz + 1u < nz) {
        let nb = voxel_idx(gx, gy, gz + 1u);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_ro[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    return vec2<f32>(p_sum, valid_faces);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_pressure_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        pressure_rw[idx] = 0.0;
        return;
    }

    let dx = u_flip.grid_origin.w;
    let st = fine_pressure_stencil_ro(gid.x, gid.y, gid.z);
    if (st.y < 0.5) {
        pressure_rw[idx] = 0.0;
        return;
    }

    let div = mac_prev_ro[idx].w;
    let p_new = (st.x - div * dx * dx) / st.y;
    pressure_rw[idx] = clamp(p_new, -100000.0, 100000.0);
}

// ----------------------------------------------------------------------------
// Pass 6b: 2-Level Multigrid V-Cycle — Fine Red-Black Gauss-Seidel SOR Smoother
// ----------------------------------------------------------------------------
fn fine_rb_sor_pass(gid: vec3<u32>, color: u32) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let gx = gid.x * 2u + ((gid.y + gid.z + color) & 1u);
    if (gx >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gx, gid.y, gid.z);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        return;
    }

    let solid_walls = u_flip.flags_pad.x != 0u;
    var p_sum = 0.0;
    var valid_faces = 0.0;

    if (gx > 0u) {
        let nb = voxel_idx(gx - 1u, gid.y, gid.z);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (gx + 1u < nx) {
        let nb = voxel_idx(gx + 1u, gid.y, gid.z);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.y > 0u) {
        let nb = voxel_idx(gx, gid.y - 1u, gid.z);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.y + 1u < ny) {
        let nb = voxel_idx(gx, gid.y + 1u, gid.z);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.z > 0u) {
        let nb = voxel_idx(gx, gid.y, gid.z - 1u);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (gid.z + 1u < nz) {
        let nb = voxel_idx(gx, gid.y, gid.z + 1u);
        let f_nb = cell_flags_ro[nb];
        if (f_nb == CELL_FLUID) { p_sum += pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (valid_faces < 0.5) {
        pressure_rw[idx] = 0.0;
        return;
    }

    let dx = u_flip.grid_origin.w;
    let omega = u_flip.mg_vort_params.x;
    let div = mac_prev_ro[idx].w;
    let p_old = pressure_rw[idx];
    let p_gs = (p_sum - div * dx * dx) / valid_faces;
    let p_new = p_old + omega * (p_gs - p_old);
    pressure_rw[idx] = clamp(p_new, -100000.0, 100000.0);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_pressure_rb_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    fine_rb_sor_pass(gid, 0u);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_pressure_rb_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    fine_rb_sor_pass(gid, 1u);
}

// Fused 2-sweep 8x8x8 tile-local Fine Red-Black SOR smoother in var<workgroup> (<= 8 KB: 6,308 B)
var<workgroup> fg_p: array<f32, 1000>;
var<workgroup> fg_flag_packed: array<atomic<u32>, 64>;
var<workgroup> fg_div: array<f32, 512>;
var<workgroup> fg_has_fluid: atomic<u32>;

fn fg_get_flag(tile_idx: u32) -> u32 {
    return (atomicLoad(&fg_flag_packed[tile_idx >> 4u]) >> ((tile_idx & 15u) * 2u)) & 3u;
}

@compute @workgroup_size(8, 8, 4)
fn cs_flip_pressure_rb_fused(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = (lid.z * 8u + lid.y) * 8u + lid.x; // 0..255
    if (tid == 0u) {
        atomicStore(&fg_has_fluid, 0u);
    }
    if (tid < 64u) {
        atomicStore(&fg_flag_packed[tid], 0u);
    }
    workgroupBarrier();

    let nx = i32(u_flip.dims.x);
    let ny = i32(u_flip.dims.y);
    let nz = i32(u_flip.dims.z);
    let solid_walls = u_flip.flags_pad.x != 0u;
    let base = vec3<i32>(i32(wg_id.x) * 8, i32(wg_id.y) * 8, i32(wg_id.z) * 8);

    // Load 8x8x8 interior flags first to detect empty tiles early
    for (var j = tid; j < 512u; j = j + 256u) {
        let ix = j & 7u;
        let iy = (j >> 3u) & 7u;
        let iz = j >> 6u;
        let gx = base.x + i32(ix);
        let gy = base.y + i32(iy);
        let gz = base.z + i32(iz);
        var f_val = CELL_SOLID;
        var d_val = 0.0;
        var p_val = 0.0;
        if (gx < nx && gy < ny && gz < nz) {
            let vid = voxel_idx(u32(gx), u32(gy), u32(gz));
            f_val = cell_flags_ro[vid];
            if (f_val == CELL_FLUID) {
                atomicStore(&fg_has_fluid, 1u);
                d_val = mac_prev_ro[vid].w;
                p_val = pressure_rw[vid];
            }
        }
        let tile_idx = (iz + 1u) * 100u + (iy + 1u) * 10u + (ix + 1u);
        if (f_val != 0u) {
            atomicOr(&fg_flag_packed[tile_idx >> 4u], (f_val & 3u) << ((tile_idx & 15u) * 2u));
        }
        fg_p[tile_idx] = p_val;
        fg_div[j] = d_val;
    }

    if (workgroupUniformLoad(&fg_has_fluid) == 0u) {
        return;
    }

    // Load the 6 halo faces of the 10x10x10 tile (only outer shell indices where lx/ly/lz in {0, 9})
    for (var i = tid; i < 1000u; i = i + 256u) {
        let lx = i % 10u;
        let ly = (i / 10u) % 10u;
        let lz = i / 100u;
        if (lx == 0u || lx == 9u || ly == 0u || ly == 9u || lz == 0u || lz == 9u) {
            let gx = base.x + i32(lx) - 1;
            let gy = base.y + i32(ly) - 1;
            let gz = base.z + i32(lz) - 1;
            var p_val = 0.0;
            var f_val = CELL_SOLID;
            if (gx >= 0 && gx < nx && gy >= 0 && gy < ny && gz >= 0 && gz < nz) {
                let vid = voxel_idx(u32(gx), u32(gy), u32(gz));
                f_val = cell_flags_ro[vid];
                if (f_val == CELL_FLUID) {
                    p_val = pressure_rw[vid];
                }
            } else if (!solid_walls && gy >= 0 && gy < ny && gx < nx && gz < nz && (gx < 0 || gz < 0)) {
                f_val = CELL_AIR;
            }
            fg_p[i] = p_val;
            if (f_val != 0u) {
                atomicOr(&fg_flag_packed[i >> 4u], (f_val & 3u) << ((i & 15u) * 2u));
            }
        }
    }
    workgroupBarrier();

    let pair_x = (tid & 3u) * 2u;
    let iy = (tid >> 2u) & 7u;
    let iz = tid >> 5u;
    let red_ix = pair_x + ((iy + iz) & 1u);
    let blk_ix = pair_x + ((iy + iz + 1u) & 1u);

    let r_tile = (iz + 1u) * 100u + (iy + 1u) * 10u + (red_ix + 1u);
    let b_tile = (iz + 1u) * 100u + (iy + 1u) * 10u + (blk_ix + 1u);

    let r_gx = base.x + i32(red_ix);
    let b_gx = base.x + i32(blk_ix);
    let gy = base.y + i32(iy);
    let gz = base.z + i32(iz);

    let r_fluid = (r_gx < nx && gy < ny && gz < nz) && (fg_get_flag(r_tile) == CELL_FLUID);
    let b_fluid = (b_gx < nx && gy < ny && gz < nz) && (fg_get_flag(b_tile) == CELL_FLUID);

    var r_inv_faces = 0.0;
    if (r_fluid) {
        let nf = f32(fg_get_flag(r_tile - 1u) != CELL_SOLID)
               + f32(fg_get_flag(r_tile + 1u) != CELL_SOLID)
               + f32(fg_get_flag(r_tile - 10u) != CELL_SOLID)
               + f32(fg_get_flag(r_tile + 10u) != CELL_SOLID)
               + f32(fg_get_flag(r_tile - 100u) != CELL_SOLID)
               + f32(fg_get_flag(r_tile + 100u) != CELL_SOLID);
        if (nf > 0.5) { r_inv_faces = 1.0 / nf; }
    }
    var b_inv_faces = 0.0;
    if (b_fluid) {
        let nf = f32(fg_get_flag(b_tile - 1u) != CELL_SOLID)
               + f32(fg_get_flag(b_tile + 1u) != CELL_SOLID)
               + f32(fg_get_flag(b_tile - 10u) != CELL_SOLID)
               + f32(fg_get_flag(b_tile + 10u) != CELL_SOLID)
               + f32(fg_get_flag(b_tile - 100u) != CELL_SOLID)
               + f32(fg_get_flag(b_tile + 100u) != CELL_SOLID);
        if (nf > 0.5) { b_inv_faces = 1.0 / nf; }
    }

    let dx = u_flip.grid_origin.w;
    let dx2 = dx * dx;
    let omega = u_flip.mg_vort_params.x;
    let r_div_dx2 = fg_div[(iz << 6u) | (iy << 3u) | red_ix] * dx2;
    let b_div_dx2 = fg_div[(iz << 6u) | (iy << 3u) | blk_ix] * dx2;

    for (var sweep = 0u; sweep < 2u; sweep = sweep + 1u) {
        if (r_fluid && r_inv_faces > 0.0) {
            let p_sum = fg_p[r_tile - 1u] + fg_p[r_tile + 1u]
                      + fg_p[r_tile - 10u] + fg_p[r_tile + 10u]
                      + fg_p[r_tile - 100u] + fg_p[r_tile + 100u];
            let p_gs = (p_sum - r_div_dx2) * r_inv_faces;
            let p_old = fg_p[r_tile];
            fg_p[r_tile] = clamp(p_old + omega * (p_gs - p_old), -100000.0, 100000.0);
        }
        workgroupBarrier();

        if (b_fluid && b_inv_faces > 0.0) {
            let p_sum = fg_p[b_tile - 1u] + fg_p[b_tile + 1u]
                      + fg_p[b_tile - 10u] + fg_p[b_tile + 10u]
                      + fg_p[b_tile - 100u] + fg_p[b_tile + 100u];
            let p_gs = (p_sum - b_div_dx2) * b_inv_faces;
            let p_old = fg_p[b_tile];
            fg_p[b_tile] = clamp(p_old + omega * (p_gs - p_old), -100000.0, 100000.0);
        }
        workgroupBarrier();
    }

    if (r_fluid) {
        pressure_rw[voxel_idx(u32(r_gx), u32(gy), u32(gz))] = select(0.0, fg_p[r_tile], r_inv_faces > 0.0);
    }
    if (b_fluid) {
        pressure_rw[voxel_idx(u32(b_gx), u32(gy), u32(gz))] = select(0.0, fg_p[b_tile], b_inv_faces > 0.0);
    }
}

// ----------------------------------------------------------------------------
// Pass 6c: Fused Fine Residual Computation & 2x2x2 Restriction to Coarse Grid
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_mg_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cnx = u_flip.coarse_dims.x;
    let cny = u_flip.coarse_dims.y;
    let cnz = u_flip.coarse_dims.z;
    if (gid.x >= cnx || gid.y >= cny || gid.z >= cnz) {
        return;
    }

    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let dx = u_flip.grid_origin.w;
    let inv_dx2 = 1.0 / (dx * dx);

    var res_sum = 0.0;
    var n_fluid = 0u;
    var n_air = 0u;

    for (var oz = 0u; oz < 2u; oz = oz + 1u) {
        let fz = gid.z * 2u + oz;
        if (fz >= nz) { continue; }
        for (var oy = 0u; oy < 2u; oy = oy + 1u) {
            let fy = gid.y * 2u + oy;
            if (fy >= ny) { continue; }
            for (var ox = 0u; ox < 2u; ox = ox + 1u) {
                let fx = gid.x * 2u + ox;
                if (fx >= nx) { continue; }

                let f_idx = voxel_idx(fx, fy, fz);
                let flag = cell_flags_ro[f_idx];
                if (flag == CELL_FLUID) {
                    n_fluid = n_fluid + 1u;
                    let st = fine_pressure_stencil_ro(fx, fy, fz);
                    let p_f = pressure_ro[f_idx];
                    let div_f = mac_prev_ro[f_idx].w;
                    let res_f = -div_f - (st.y * p_f - st.x) * inv_dx2;
                    res_sum += res_f;
                } else if (flag == CELL_AIR) {
                    n_air = n_air + 1u;
                }
            }
        }
    }

    let c_idx = coarse_idx(gid.x, gid.y, gid.z);
    var c_flag = CELL_SOLID;
    if (n_fluid > 0u) {
        c_flag = CELL_FLUID;
    } else if (n_air > 0u) {
        c_flag = CELL_AIR;
    }
    coarse_flags_rw[c_idx] = c_flag;
    coarse_rhs_rw[c_idx] = select(0.0, res_sum * 0.125, c_flag == CELL_FLUID);
    coarse_pressure_rw[c_idx] = 0.0;
}

// ----------------------------------------------------------------------------
// Pass 6d: Coarse-Grid Red-Black Gauss-Seidel SOR Solve (h_c = 2 * dx)
// ----------------------------------------------------------------------------
fn coarse_rb_sor_pass(gid: vec3<u32>, color: u32) {
    let cnx = u_flip.coarse_dims.x;
    let cny = u_flip.coarse_dims.y;
    let cnz = u_flip.coarse_dims.z;
    let cx = gid.x * 2u + ((gid.y + gid.z + color) & 1u);
    if (cx >= cnx || gid.y >= cny || gid.z >= cnz) {
        return;
    }

    let c_idx = coarse_idx(cx, gid.y, gid.z);
    if (coarse_flags_ro[c_idx] != CELL_FLUID) {
        coarse_pressure_rw[c_idx] = 0.0;
        return;
    }

    let solid_walls = u_flip.flags_pad.x != 0u;
    var e_sum = 0.0;
    var valid_faces = 0.0;

    if (cx > 0u) {
        let nb = coarse_idx(cx - 1u, gid.y, gid.z);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (cx + 1u < cnx) {
        let nb = coarse_idx(cx + 1u, gid.y, gid.z);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.y > 0u) {
        let nb = coarse_idx(cx, gid.y - 1u, gid.z);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.y + 1u < cny) {
        let nb = coarse_idx(cx, gid.y + 1u, gid.z);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (gid.z > 0u) {
        let nb = coarse_idx(cx, gid.y, gid.z - 1u);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    } else if (!solid_walls) {
        valid_faces += 1.0;
    }

    if (gid.z + 1u < cnz) {
        let nb = coarse_idx(cx, gid.y, gid.z + 1u);
        let f_nb = coarse_flags_ro[nb];
        if (f_nb == CELL_FLUID) { e_sum += coarse_pressure_rw[nb]; valid_faces += 1.0; }
        else if (f_nb == CELL_AIR) { valid_faces += 1.0; }
    }

    if (valid_faces < 0.5) {
        coarse_pressure_rw[c_idx] = 0.0;
        return;
    }

    let dx = u_flip.grid_origin.w;
    let dx_c2 = 4.0 * dx * dx;
    let omega = u_flip.mg_vort_params.x;
    let rhs = coarse_rhs_ro[c_idx];
    let e_old = coarse_pressure_rw[c_idx];
    let e_gs = (e_sum + rhs * dx_c2) / valid_faces;
    let e_new = e_old + omega * (e_gs - e_old);
    coarse_pressure_rw[c_idx] = clamp(e_new, -100000.0, 100000.0);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_mg_coarse_rb_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    coarse_rb_sor_pass(gid, 0u);
}

@compute @workgroup_size(8, 4, 2)
fn cs_flip_mg_coarse_rb_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    coarse_rb_sor_pass(gid, 1u);
}

// Fused 8x8x8 tile-local Red-Black SOR coarse-grid solver in var<workgroup> (<= 8 KB: 6,304 B, 4 sweeps/dispatch)
var<workgroup> cg_p: array<f32, 1000>;
var<workgroup> cg_flag_packed: array<atomic<u32>, 64>;
var<workgroup> cg_rhs: array<f32, 512>;

fn cg_get_flag(tile_idx: u32) -> u32 {
    return (atomicLoad(&cg_flag_packed[tile_idx >> 4u]) >> ((tile_idx & 15u) * 2u)) & 3u;
}

@compute @workgroup_size(8, 8, 4)
fn cs_flip_mg_coarse_rb_fused(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cnx = i32(u_flip.coarse_dims.x);
    let cny = i32(u_flip.coarse_dims.y);
    let cnz = i32(u_flip.coarse_dims.z);
    let solid_walls = u_flip.flags_pad.x != 0u;
    let base = vec3<i32>(i32(wg_id.x) * 8, i32(wg_id.y) * 8, i32(wg_id.z) * 8);
    let tid = (lid.z * 8u + lid.y) * 8u + lid.x; // 0..255

    if (tid < 64u) {
        atomicStore(&cg_flag_packed[tid], 0u);
    }
    workgroupBarrier();

    for (var i = tid; i < 1000u; i = i + 256u) {
        let lx = i % 10u;
        let ly = (i / 10u) % 10u;
        let lz = i / 100u;
        let gx = base.x + i32(lx) - 1;
        let gy = base.y + i32(ly) - 1;
        let gz = base.z + i32(lz) - 1;
        var p_val = 0.0;
        var f_val = CELL_SOLID;
        if (gx >= 0 && gx < cnx && gy >= 0 && gy < cny && gz >= 0 && gz < cnz) {
            let cid = coarse_idx(u32(gx), u32(gy), u32(gz));
            f_val = coarse_flags_ro[cid];
            if (f_val == CELL_FLUID) {
                p_val = coarse_pressure_rw[cid];
            }
        } else if (!solid_walls && gy >= 0 && gy < cny && gx < cnx && gz < cnz && (gx < 0 || gz < 0)) {
            f_val = CELL_AIR;
        }
        cg_p[i] = p_val;
        if (f_val != 0u) {
            atomicOr(&cg_flag_packed[i >> 4u], (f_val & 3u) << ((i & 15u) * 2u));
        }
    }

    for (var j = tid; j < 512u; j = j + 256u) {
        let ix = j & 7u;
        let iy = (j >> 3u) & 7u;
        let iz = j >> 6u;
        let gx = base.x + i32(ix);
        let gy = base.y + i32(iy);
        let gz = base.z + i32(iz);
        var rhs_v = 0.0;
        if (gx < cnx && gy < cny && gz < cnz) {
            rhs_v = coarse_rhs_ro[coarse_idx(u32(gx), u32(gy), u32(gz))];
        }
        cg_rhs[j] = rhs_v;
    }

    workgroupBarrier();

    let pair_x = (tid & 3u) * 2u;
    let iy = (tid >> 2u) & 7u;
    let iz = tid >> 5u;
    let red_ix = pair_x + ((iy + iz) & 1u);
    let blk_ix = pair_x + ((iy + iz + 1u) & 1u);

    let r_tile = (iz + 1u) * 100u + (iy + 1u) * 10u + (red_ix + 1u);
    let b_tile = (iz + 1u) * 100u + (iy + 1u) * 10u + (blk_ix + 1u);

    let r_gx = base.x + i32(red_ix);
    let b_gx = base.x + i32(blk_ix);
    let gy = base.y + i32(iy);
    let gz = base.z + i32(iz);

    let r_in = r_gx < cnx && gy < cny && gz < cnz;
    let b_in = b_gx < cnx && gy < cny && gz < cnz;
    let r_fluid = r_in && (cg_get_flag(r_tile) == CELL_FLUID);
    let b_fluid = b_in && (cg_get_flag(b_tile) == CELL_FLUID);

    var r_inv_faces = 0.0;
    if (r_fluid) {
        let nf = f32(cg_get_flag(r_tile - 1u) != CELL_SOLID)
               + f32(cg_get_flag(r_tile + 1u) != CELL_SOLID)
               + f32(cg_get_flag(r_tile - 10u) != CELL_SOLID)
               + f32(cg_get_flag(r_tile + 10u) != CELL_SOLID)
               + f32(cg_get_flag(r_tile - 100u) != CELL_SOLID)
               + f32(cg_get_flag(r_tile + 100u) != CELL_SOLID);
        if (nf > 0.5) { r_inv_faces = 1.0 / nf; }
    }
    var b_inv_faces = 0.0;
    if (b_fluid) {
        let nf = f32(cg_get_flag(b_tile - 1u) != CELL_SOLID)
               + f32(cg_get_flag(b_tile + 1u) != CELL_SOLID)
               + f32(cg_get_flag(b_tile - 10u) != CELL_SOLID)
               + f32(cg_get_flag(b_tile + 10u) != CELL_SOLID)
               + f32(cg_get_flag(b_tile - 100u) != CELL_SOLID)
               + f32(cg_get_flag(b_tile + 100u) != CELL_SOLID);
        if (nf > 0.5) { b_inv_faces = 1.0 / nf; }
    }

    let dx = u_flip.grid_origin.w;
    let dx_c2 = 4.0 * dx * dx;
    let omega = u_flip.mg_vort_params.x;
    let r_rhs_dx2 = cg_rhs[(iz << 6u) | (iy << 3u) | red_ix] * dx_c2;
    let b_rhs_dx2 = cg_rhs[(iz << 6u) | (iy << 3u) | blk_ix] * dx_c2;

    for (var sweep = 0u; sweep < 4u; sweep = sweep + 1u) {
        if (r_fluid && r_inv_faces > 0.0) {
            let e_sum = cg_p[r_tile - 1u] + cg_p[r_tile + 1u]
                      + cg_p[r_tile - 10u] + cg_p[r_tile + 10u]
                      + cg_p[r_tile - 100u] + cg_p[r_tile + 100u];
            let e_gs = (e_sum + r_rhs_dx2) * r_inv_faces;
            let e_old = cg_p[r_tile];
            cg_p[r_tile] = clamp(e_old + omega * (e_gs - e_old), -100000.0, 100000.0);
        }
        workgroupBarrier();

        if (b_fluid && b_inv_faces > 0.0) {
            let e_sum = cg_p[b_tile - 1u] + cg_p[b_tile + 1u]
                      + cg_p[b_tile - 10u] + cg_p[b_tile + 10u]
                      + cg_p[b_tile - 100u] + cg_p[b_tile + 100u];
            let e_gs = (e_sum + b_rhs_dx2) * b_inv_faces;
            let e_old = cg_p[b_tile];
            cg_p[b_tile] = clamp(e_old + omega * (e_gs - e_old), -100000.0, 100000.0);
        }
        workgroupBarrier();
    }

    if (r_in) {
        coarse_pressure_rw[coarse_idx(u32(r_gx), u32(gy), u32(gz))] = select(0.0, cg_p[r_tile], r_fluid && r_inv_faces > 0.0);
    }
    if (b_in) {
        coarse_pressure_rw[coarse_idx(u32(b_gx), u32(gy), u32(gz))] = select(0.0, cg_p[b_tile], b_fluid && b_inv_faces > 0.0);
    }
}

// ----------------------------------------------------------------------------
// Pass 6e: Cell-Centered Trilinear Prolongation & Fine Pressure Correction
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_mg_prolongate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    if (cell_flags_ro[idx] != CELL_FLUID) {
        return;
    }

    let cnx = u_flip.coarse_dims.x;
    let cny = u_flip.coarse_dims.y;
    let cnz = u_flip.coarse_dims.z;

    let c_pos = clamp(
        vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) * 0.5 - 0.25,
        vec3<f32>(0.0),
        vec3<f32>(f32(cnx - 1u), f32(cny - 1u), f32(cnz - 1u))
    );
    let i0 = min(u32(floor(c_pos.x)), cnx - 1u);
    let j0 = min(u32(floor(c_pos.y)), cny - 1u);
    let k0 = min(u32(floor(c_pos.z)), cnz - 1u);
    let i1 = min(i0 + 1u, cnx - 1u);
    let j1 = min(j0 + 1u, cny - 1u);
    let k1 = min(k0 + 1u, cnz - 1u);
    let f = c_pos - vec3<f32>(f32(i0), f32(j0), f32(k0));

    let wx = vec2<f32>(1.0 - f.x, f.x);
    let wy = vec2<f32>(1.0 - f.y, f.y);
    let wz = vec2<f32>(1.0 - f.z, f.z);
    let ix = vec2<u32>(i0, i1);
    let iy = vec2<u32>(j0, j1);
    let iz = vec2<u32>(k0, k1);

    var corr_sum = 0.0;
    var w_sum = 0.0;
    for (var kz = 0u; kz < 2u; kz = kz + 1u) {
        for (var ky = 0u; ky < 2u; ky = ky + 1u) {
            for (var kx = 0u; kx < 2u; kx = kx + 1u) {
                let w = wx[kx] * wy[ky] * wz[kz];
                let c_id = coarse_idx(ix[kx], iy[ky], iz[kz]);
                let cf = coarse_flags_ro[c_id];
                if (cf != CELL_SOLID) {
                    let val = select(0.0, coarse_pressure_ro[c_id], cf == CELL_FLUID);
                    corr_sum += w * val;
                    w_sum += w;
                }
            }
        }
    }

    var corr = 0.0;
    if (w_sum > 1e-4) {
        corr = corr_sum / w_sum;
    } else {
        corr = coarse_pressure_ro[coarse_idx(min(gid.x / 2u, cnx - 1u), min(gid.y / 2u, cny - 1u), min(gid.z / 2u, cnz - 1u))];
    }
    pressure_rw[idx] = clamp(pressure_rw[idx] + corr, -100000.0, 100000.0);
}

// ----------------------------------------------------------------------------
// Pass 7: Subtract pressure gradient from staggered MAC faces
// ----------------------------------------------------------------------------
@compute @workgroup_size(8, 4, 2)
fn cs_flip_project_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let idx = voxel_idx(gid.x, gid.y, gid.z);
    let f_c = cell_flags_ro[idx];
    let p_c = pressure_ro[idx];
    let dx = u_flip.grid_origin.w;
    let inv_dx = 1.0 / dx;
    let max_v = u_flip.sim_params.w;

    var mac = mac_vel_rw[idx].xyz;

    if (gid.x > 0u) {
        let l_idx = voxel_idx(gid.x - 1u, gid.y, gid.z);
        let f_l = cell_flags_ro[l_idx];
        if (f_c != CELL_SOLID && f_l != CELL_SOLID && (f_c == CELL_FLUID || f_l == CELL_FLUID)) {
            mac.x -= (p_c - pressure_ro[l_idx]) * inv_dx;
        } else {
            mac.x = 0.0;
        }
    } else if (f_c == CELL_FLUID && u_flip.flags_pad.x == 0u) {
        mac.x -= p_c * inv_dx;
    } else {
        mac.x = 0.0;
    }

    if (gid.y > 0u) {
        let b_idx = voxel_idx(gid.x, gid.y - 1u, gid.z);
        let f_b = cell_flags_ro[b_idx];
        if (f_c != CELL_SOLID && f_b != CELL_SOLID && (f_c == CELL_FLUID || f_b == CELL_FLUID)) {
            mac.y -= (p_c - pressure_ro[b_idx]) * inv_dx;
        } else {
            mac.y = 0.0;
        }
    } else {
        mac.y = 0.0;
    }

    if (gid.z > 0u) {
        let n_idx = voxel_idx(gid.x, gid.y, gid.z - 1u);
        let f_n = cell_flags_ro[n_idx];
        if (f_c != CELL_SOLID && f_n != CELL_SOLID && (f_c == CELL_FLUID || f_n == CELL_FLUID)) {
            mac.z -= (p_c - pressure_ro[n_idx]) * inv_dx;
        } else {
            mac.z = 0.0;
        }
    } else if (f_c == CELL_FLUID && u_flip.flags_pad.x == 0u) {
        mac.z -= p_c * inv_dx;
    } else {
        mac.z = 0.0;
    }

    mac_vel_rw[idx] = vec4<f32>(clamp(mac, vec3<f32>(-max_v), vec3<f32>(max_v)), f32(f_c));
}

// ----------------------------------------------------------------------------
// Pass 8: Hybrid FLIP/PIC G2P, APIC C_p, Drucker-Prager WetSand, SDF Slip & Whitewater
// ----------------------------------------------------------------------------
fn sample_mac_axis(pos_grid: vec3<f32>, axis: u32, use_prev: bool) -> f32 {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    var shifted = pos_grid;
    if (axis == 0u) {
        shifted = vec3<f32>(pos_grid.x, pos_grid.y - 0.5, pos_grid.z - 0.5);
    } else if (axis == 1u) {
        shifted = vec3<f32>(pos_grid.x - 0.5, pos_grid.y, pos_grid.z - 0.5);
    } else {
        shifted = vec3<f32>(pos_grid.x - 0.5, pos_grid.y - 0.5, pos_grid.z);
    }

    let c = clamp(shifted, vec3<f32>(0.0), vec3<f32>(f32(nx - 1u), f32(ny - 1u), f32(nz - 1u)));
    let i0 = min(u32(floor(c.x)), nx - 1u);
    let j0 = min(u32(floor(c.y)), ny - 1u);
    let k0 = min(u32(floor(c.z)), nz - 1u);
    let i1 = min(i0 + 1u, nx - 1u);
    let j1 = min(j0 + 1u, ny - 1u);
    let k1 = min(k0 + 1u, nz - 1u);
    let f = c - vec3<f32>(f32(i0), f32(j0), f32(k0));

    var s000 = 0.0; var s100 = 0.0; var s010 = 0.0; var s110 = 0.0;
    var s001 = 0.0; var s101 = 0.0; var s011 = 0.0; var s111 = 0.0;
    if (use_prev) {
        s000 = mac_prev_ro[voxel_idx(i0, j0, k0)][axis];
        s100 = mac_prev_ro[voxel_idx(i1, j0, k0)][axis];
        s010 = mac_prev_ro[voxel_idx(i0, j1, k0)][axis];
        s110 = mac_prev_ro[voxel_idx(i1, j1, k0)][axis];
        s001 = mac_prev_ro[voxel_idx(i0, j0, k1)][axis];
        s101 = mac_prev_ro[voxel_idx(i1, j0, k1)][axis];
        s011 = mac_prev_ro[voxel_idx(i0, j1, k1)][axis];
        s111 = mac_prev_ro[voxel_idx(i1, j1, k1)][axis];
    } else {
        s000 = mac_vel_ro[voxel_idx(i0, j0, k0)][axis];
        s100 = mac_vel_ro[voxel_idx(i1, j0, k0)][axis];
        s010 = mac_vel_ro[voxel_idx(i0, j1, k0)][axis];
        s110 = mac_vel_ro[voxel_idx(i1, j1, k0)][axis];
        s001 = mac_vel_ro[voxel_idx(i0, j0, k1)][axis];
        s101 = mac_vel_ro[voxel_idx(i1, j0, k1)][axis];
        s011 = mac_vel_ro[voxel_idx(i0, j1, k1)][axis];
        s111 = mac_vel_ro[voxel_idx(i1, j1, k1)][axis];
    }

    let z0 = mix(mix(s000, s100, f.x), mix(s010, s110, f.x), f.y);
    let z1 = mix(mix(s001, s101, f.x), mix(s011, s111, f.x), f.y);
    return mix(z0, z1, f.z);
}

fn sample_mac_vec(pos_grid: vec3<f32>, use_prev: bool) -> vec3<f32> {
    return vec3<f32>(
        sample_mac_axis(pos_grid, 0u, use_prev),
        sample_mac_axis(pos_grid, 1u, use_prev),
        sample_mac_axis(pos_grid, 2u, use_prev)
    );
}

fn sample_bed_sdf(pos_world: vec3<f32>) -> vec4<f32> {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let dx = u_flip.grid_origin.w;
    let g = (pos_world - u_flip.grid_origin.xyz) / dx - 0.5;
    let c = clamp(g, vec3<f32>(0.0), vec3<f32>(f32(nx - 1u), f32(ny - 1u), f32(nz - 1u)));
    let i0 = min(u32(floor(c.x)), nx - 1u);
    let j0 = min(u32(floor(c.y)), ny - 1u);
    let k0 = min(u32(floor(c.z)), nz - 1u);
    let i1 = min(i0 + 1u, nx - 1u);
    let j1 = min(j0 + 1u, ny - 1u);
    let k1 = min(k0 + 1u, nz - 1u);
    let f = c - vec3<f32>(f32(i0), f32(j0), f32(k0));

    let s000 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i0, j0, k0)]);
    let s100 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i1, j0, k0)]);
    let s010 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i0, j1, k0)]);
    let s110 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i1, j1, k0)]);
    let s001 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i0, j0, k1)]);
    let s101 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i1, j0, k1)]);
    let s011 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i0, j1, k1)]);
    let s111 = unpack_sdf_vec4(bed_sdf_ro[voxel_idx(i1, j1, k1)]);

    let z0 = mix(mix(s000, s100, f.x), mix(s010, s110, f.x), f.y);
    let z1 = mix(mix(s001, s101, f.x), mix(s011, s111, f.x), f.y);
    let interp = mix(z0, z1, f.z);
    let nlen = length(interp.xyz);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), interp.xyz / nlen, nlen > 1e-5);
    return vec4<f32>(n, interp.w);
}

fn cell_center_post_vel(gx: u32, gy: u32, gz: u32) -> vec3<f32> {
    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let c = mac_vel_ro[voxel_idx(gx, gy, gz)].xyz;
    let ur = select(0.0, mac_vel_ro[voxel_idx(gx + 1u, gy, gz)].x, gx + 1u < nx);
    let vt = select(0.0, mac_vel_ro[voxel_idx(gx, gy + 1u, gz)].y, gy + 1u < ny);
    let wf = select(0.0, mac_vel_ro[voxel_idx(gx, gy, gz + 1u)].z, gz + 1u < nz);
    return 0.5 * vec3<f32>(c.x + ur, c.y + vt, c.z + wf);
}

fn sample_bed_height_and_normal(world_x: f32, world_z: f32) -> vec4<f32> {
    let nx = u_flip.dims.x;
    let nz = u_flip.dims.z;
    let dx = u_flip.grid_origin.w;
    let floor_y = u_flip.phys_params.w;

    let gx = clamp((world_x - u_flip.grid_origin.x) / dx - 0.5, 0.0, f32(nx - 1u));
    let gz = clamp((world_z - u_flip.grid_origin.z) / dx - 0.5, 0.0, f32(nz - 1u));
    let x0 = min(u32(floor(gx)), nx - 1u);
    let z0 = min(u32(floor(gz)), nz - 1u);
    let x1 = min(x0 + 1u, nx - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let fx = gx - f32(x0);
    let fz = gz - f32(z0);

    let b00 = max(bed_height_mask[bed_idx(x0, z0)].x, floor_y);
    let b10 = max(bed_height_mask[bed_idx(x1, z0)].x, floor_y);
    let b01 = max(bed_height_mask[bed_idx(x0, z1)].x, floor_y);
    let b11 = max(bed_height_mask[bed_idx(x1, z1)].x, floor_y);
    let h = mix(mix(b00, b10, fx), mix(b01, b11, fx), fz);

    let xl = select(0u, x0 - 1u, x0 > 0u);
    let xr = min(x0 + 1u, nx - 1u);
    let zt = select(0u, z0 - 1u, z0 > 0u);
    let zb = min(z0 + 1u, nz - 1u);
    let hl = max(bed_height_mask[bed_idx(xl, z0)].x, floor_y);
    let hr = max(bed_height_mask[bed_idx(xr, z0)].x, floor_y);
    let ht = max(bed_height_mask[bed_idx(x0, zt)].x, floor_y);
    let hb = max(bed_height_mask[bed_idx(x0, zb)].x, floor_y);
    let sx = (hr - hl) / max(f32(xr - xl) * dx, dx);
    let sz = (hb - ht) / max(f32(zb - zt) * dx, dx);
    let n = normalize(vec3<f32>(-sx, 1.0, -sz));
    return vec4<f32>(n.x, n.y, n.z, h);
}

fn run_g2p_particle(p_in: FlipParticle) -> FlipParticle {
    var p = p_in;
    if ((p.kind_flags.y & FLAG_ACTIVE) == 0u) {
        return p;
    }

    let nx = u_flip.dims.x;
    let ny = u_flip.dims.y;
    let nz = u_flip.dims.z;
    let origin = u_flip.grid_origin.xyz;
    let dx = u_flip.grid_origin.w;
    let dt = u_flip.sim_params.x;
    let flip_ratio = u_flip.sim_params.z;
    let max_vel = u_flip.sim_params.w;

    let rest_density = u_flip.phys_params.x;
    let buoyancy = u_flip.phys_params.y;
    let air_drag = u_flip.phys_params.z;
    let floor_y = u_flip.phys_params.w;
    let restitution = u_flip.collision_params.x;
    let friction = u_flip.collision_params.y;
    let ke_min = u_flip.collision_params.z;
    let ke_max = u_flip.collision_params.w;
    let smooth_sdf = u_flip.flags_pad.w != 0u;
    let is_granular = ((p.kind_flags.y & FLAG_GRANULAR) != 0u) || (p.kind_flags.x == PHASE_WET_SAND);

    let pos = p.pos_age.xyz;
    let vel_old = p.vel_mass.xyz;
    let g = (pos - origin) / dx;

    // 1. Hybrid FLIP/PIC velocity update from staggered MAC grid
    let v_mac_new = sample_mac_vec(g, false);
    let v_mac_old = sample_mac_vec(g, true);
    let dv_mac = v_mac_new - v_mac_old;
    let eff_flip = select(flip_ratio, min(flip_ratio, 0.45), is_granular);
    var v_new = mix(v_mac_new, vel_old + dv_mac, eff_flip);

    // 2. Quadratic B-spline APIC C_p reconstruction & local fluid density gradient
    let g_safe = clamp(
        g,
        vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(f32(nx) - 2.001, f32(ny) - 2.001, f32(nz) - 2.001)
    );
    let cell_base = vec3<i32>(floor(g_safe));
    let f = g_safe - (vec3<f32>(cell_base) + 0.5);
    let wx = quad_bspline_weights(f.x);
    let wy = quad_bspline_weights(f.y);
    let wz = quad_bspline_weights(f.z);

    let d_inv = 4.0 / (dx * dx);
    var c0 = vec3<f32>(0.0);
    var c1 = vec3<f32>(0.0);
    var c2 = vec3<f32>(0.0);
    var local_density = 0.0;
    var grad_density = vec3<f32>(0.0);

    for (var dz = -1; dz <= 1; dz = dz + 1) {
        let wz_v = wz[u32(dz + 1)];
        let gz = u32(cell_base.z + dz);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let wyz_v = wy[u32(dy + 1)] * wz_v;
            let gy = u32(cell_base.y + dy);
            for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
                let w = wx[u32(dx_i + 1)] * wyz_v;
                if (w < 1e-5) {
                    continue;
                }
                let gx = u32(cell_base.x + dx_i);
                let n_idx = voxel_idx(gx, gy, gz);
                let node_g = vec3<f32>(f32(gx) + 0.5, f32(gy) + 0.5, f32(gz) + 0.5);
                let dpos = (node_g - g_safe) * dx;
                let v_cell = cell_center_post_vel(gx, gy, gz);
                let scale = w * d_inv;

                c0 += v_cell * (dpos.x * scale);
                c1 += v_cell * (dpos.y * scale);
                c2 += v_cell * (dpos.z * scale);

                let dens = cell_density_ro[n_idx];
                local_density += w * dens;
                grad_density += (w * dens) * dpos;
            }
        }
    }

    let rho_ratio = local_density / rest_density;
    var foam_val = p.c_col1_foam.w;
    var phase = PHASE_LIQUID;
    var eff_restitution = restitution;
    var eff_friction = friction;

    if (is_granular) {
        // 3a. Optional Drucker-Prager granular / wet-sand constitutive update
        phase = PHASE_WET_SAND;
        let s_wet = clamp(p.c_col1_foam.w, 0.0, 1.0);
        let phi_rad = u_flip.mg_vort_params.z;
        let coh = u_flip.mg_vort_params.w * (1.0 - 0.70 * s_wet);
        let phi_eff = clamp(phi_rad * (1.0 - 0.65 * s_wet), 0.05, 1.2);
        let sin_phi = sin(phi_eff);
        let tan_phi = tan(phi_eff);
        let alpha_dp = 0.81649658 * (2.0 * sin_phi) / max(3.0 - sin_phi, 0.5);

        // Project APIC velocity gradient C_p deviatoric part onto Drucker-Prager yield cone
        let c_rec = mat3x3<f32>(c0, c1, c2);
        let c_t = transpose(c_rec);
        let d_sym = 0.5 * (c_rec + c_t);
        let w_spin = 0.5 * (c_rec - c_t);
        let trace_d = d_sym[0].x + d_sym[1].y + d_sym[2].z;
        let mean_d = trace_d / 3.0;
        let iso = mat3x3<f32>(
            vec3<f32>(mean_d, 0.0, 0.0),
            vec3<f32>(0.0, mean_d, 0.0),
            vec3<f32>(0.0, 0.0, mean_d)
        );
        var d_dev = d_sym - iso;
        let dev_norm = sqrt(
            dot(d_dev[0], d_dev[0]) + dot(d_dev[1], d_dev[1]) + dot(d_dev[2], d_dev[2])
        );
        let p_conf = max(rho_ratio - 0.25, 0.0) * 6.0 + max(-trace_d, 0.0) + coh;
        let yield_rate = alpha_dp * p_conf * 4.0;
        if (dev_norm > yield_rate && dev_norm > 1e-5) {
            d_dev = d_dev * (yield_rate / dev_norm);
        }
        let c_proj = w_spin + iso + d_dev;
        c0 = c_proj[0];
        c1 = c_proj[1];
        c2 = c_proj[2];

        // Internal granular Coulomb damping stabilizes slopes below the friction angle
        let pack = clamp((rho_ratio - 0.20) / 0.80, 0.0, 1.0);
        let gran_damp = exp(-dt * (2.0 + 16.0 * tan_phi * pack));
        v_new.x *= gran_damp;
        v_new.z *= gran_damp;
        if (v_new.y > 0.0) {
            v_new.y *= exp(-dt * 8.0 * pack);
        }

        eff_restitution = 0.04;
        eff_friction = clamp(max(friction, tan_phi * 0.90), 0.10, 0.96);
        foam_val = s_wet;
    } else {
        // 3b. Ihmsen et al. (2012) unified whitewater potentials (liquid particles untouched by granular mode)
        let speed = length(v_new);
        let ke = 0.5 * speed * speed;
        let phi_ke = clamp((ke - ke_min) / max(ke_max - ke_min, 0.1), 0.0, 1.0);

        let cx_u = u32(clamp(cell_base.x, 0, i32(nx - 1u)));
        let cy_u = u32(clamp(cell_base.y, 0, i32(ny - 1u)));
        let cz_u = u32(clamp(cell_base.z, 0, i32(nz - 1u)));
        let local_div = mac_prev_ro[voxel_idx(cx_u, cy_u, cz_u)].w;
        let shock = length(dv_mac) / max(dt, 1e-4);
        let v_diff = length(v_new - v_mac_new) + max(0.0, -local_div) * dx + max(0.0, shock - u_flip.sim_params.y * 1.4) * 0.06;
        let phi_ta = clamp((v_diff - 0.6) / 4.5, 0.0, 1.0);

        var surf_normal = vec3<f32>(0.0, 1.0, 0.0);
        let grad_len = length(grad_density);
        if (grad_len > 1e-4) {
            surf_normal = -grad_density / grad_len;
        }
        let v_dir = select(vec3<f32>(0.0, 1.0, 0.0), v_new / max(speed, 1e-5), speed > 1e-4);
        let crest_align = max(0.0, dot(v_dir, surf_normal));
        let phi_wc = clamp(crest_align * clamp(1.2 - rho_ratio, 0.0, 1.0) * 1.5, 0.0, 1.0);

        let inst_whitewater = clamp(phi_ke * (0.65 * phi_ta + 0.55 * phi_wc + 0.20), 0.0, 1.0);
        foam_val = clamp(mix(p.c_col1_foam.w * exp(-0.45 * dt), 1.0, inst_whitewater), 0.0, 1.0);

        if (rho_ratio < 0.25 && (speed > 1.2 || foam_val > 0.10)) {
            phase = PHASE_SPRAY;
            v_new = v_new * exp(-air_drag * dt);
        } else if (rho_ratio <= 0.78 && foam_val > 0.14) {
            phase = PHASE_FOAM;
        } else if (rho_ratio > 0.78 && foam_val > 0.12) {
            phase = PHASE_BUBBLE;
            v_new.y += buoyancy * dt;
            v_new = mix(v_new, v_mac_new + vec3<f32>(0.0, buoyancy * dt, 0.0), clamp(2.0 * dt, 0.0, 0.35));
        }
    }

    v_new = clamp(v_new, vec3<f32>(-max_vel), vec3<f32>(max_vel));

    // 4. Advect + Smooth 2.5D SDF rock/bed tangential slip collision
    var pos_new = pos + v_new * dt;
    var flags = p.kind_flags.y;
    if (is_granular) {
        flags = flags | FLAG_GRANULAR;
    }

    let radius = max(p.c_col2_size.w, 0.03);
    if (smooth_sdf) {
        let sdf_sample = sample_bed_sdf(pos_new);
        let sdf_n = sdf_sample.xyz;
        let sdf_d = sdf_sample.w;
        if (sdf_d < radius) {
            pos_new += sdf_n * (radius - sdf_d);
            flags = flags | FLAG_SPLASHED;
            let vn = dot(v_new, sdf_n);
            if (vn < 0.0) {
                v_new = v_new - vn * (eff_restitution + 1.0) * sdf_n;
                let v_tan = v_new - dot(v_new, sdf_n) * sdf_n;
                v_new -= v_tan * eff_friction;
            }
        } else if (sdf_d <= radius + dx * 0.85 && (dv_mac.y > 0.08 || length(dv_mac.xz) > 0.08)) {
            flags = flags | FLAG_SPLASHED;
        }
        // Guarantee strict floor floor_y safety clamp
        if (pos_new.y < floor_y + radius) {
            pos_new.y = floor_y + radius;
            flags = flags | FLAG_SPLASHED;
            if (v_new.y < 0.0) {
                v_new.y = -v_new.y * eff_restitution;
                v_new.x *= (1.0 - eff_friction);
                v_new.z *= (1.0 - eff_friction);
            }
        }
    } else {
        let bed_sample = sample_bed_height_and_normal(pos_new.x, pos_new.z);
        let bed_y = bed_sample.w;
        if (pos_new.y < bed_y + radius) {
            pos_new.y = bed_y + radius;
            flags = flags | FLAG_SPLASHED;
            let bed_n = bed_sample.xyz;
            let vn = dot(v_new, bed_n);
            if (vn < 0.0) {
                v_new = v_new - vn * (eff_restitution + 1.0) * bed_n;
                let v_tan = v_new - dot(v_new, bed_n) * bed_n;
                v_new -= v_tan * eff_friction;
            }
        } else if (pos_new.y <= bed_y + dx * 1.05 && (dv_mac.y > 0.08 || length(dv_mac.xz) > 0.08)) {
            flags = flags | FLAG_SPLASHED;
        }
    }

    // Domain containment bounds (keeps particles safely inside the narrow-band MAC grid)
    let min_b = origin + vec3<f32>(dx * 1.05, dx * 1.05, dx * 1.05);
    let max_b = origin + vec3<f32>(f32(nx) - 1.05, f32(ny) - 1.05, f32(nz) - 1.05) * dx;
    if (u_flip.flags_pad.x != 0u) {
        if (pos_new.x < min_b.x) { pos_new.x = min_b.x; v_new.x = abs(v_new.x) * eff_restitution; flags = flags | FLAG_SPLASHED; }
        if (pos_new.x > max_b.x) { pos_new.x = max_b.x; v_new.x = -abs(v_new.x) * eff_restitution; flags = flags | FLAG_SPLASHED; }
        if (pos_new.z < min_b.z) { pos_new.z = min_b.z; v_new.z = abs(v_new.z) * eff_restitution; flags = flags | FLAG_SPLASHED; }
        if (pos_new.z > max_b.z) { pos_new.z = max_b.z; v_new.z = -abs(v_new.z) * eff_restitution; flags = flags | FLAG_SPLASHED; }
    } else {
        pos_new.x = clamp(pos_new.x, min_b.x, max_b.x);
        pos_new.z = clamp(pos_new.z, min_b.z, max_b.z);
    }
    if (pos_new.y > max_b.y) {
        pos_new.y = max_b.y;
        v_new.y = min(v_new.y, 0.0);
    }

    v_new = clamp(v_new, vec3<f32>(-max_vel), vec3<f32>(max_vel));
    let c_clamp = max_vel * 8.0;

    p.pos_age = vec4<f32>(pos_new, p.pos_age.w + dt);
    p.vel_mass = vec4<f32>(v_new, p.vel_mass.w);
    p.c_col0_phase = vec4<f32>(clamp(c0, vec3<f32>(-c_clamp), vec3<f32>(c_clamp)), f32(phase));
    p.c_col1_foam = vec4<f32>(clamp(c1, vec3<f32>(-c_clamp), vec3<f32>(c_clamp)), foam_val);
    p.c_col2_size = vec4<f32>(clamp(c2, vec3<f32>(-c_clamp), vec3<f32>(c_clamp)), radius);
    p.kind_flags = vec4<u32>(phase, flags, p.kind_flags.z, p.kind_flags.w);
    return p;
}

@compute @workgroup_size(64, 1, 1)
fn cs_flip_g2p(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= u_flip.dims.w) {
        return;
    }
    let p_in = particles[pid];
    if ((p_in.kind_flags.y & FLAG_ACTIVE) == 0u) {
        return;
    }
    particles[pid] = run_g2p_particle(p_in);
}

@compute @workgroup_size(64, 1, 1)
fn cs_flip_g2p_sorted(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= u_flip.dims.w) {
        return;
    }
    particles[pid] = run_g2p_particle(particles_ro[pid]);
}
"#;

// ============================================================================
// 3. Hardware wgpu 30 Narrow-Band 3D FLIP Compute Pipeline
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

/// Persistent narrow-band `wgpu 30` 3D APIC/FLIP + unified whitewater GPU compute solver (`MPL-2.0`).
#[derive(Debug)]
pub struct FluidFlipGpu {
    config: FlipGridConfig,
    uniform_buf: wgpu::Buffer,
    particle_buf: wgpu::Buffer,
    particle_scratch_buf: wgpu::Buffer,
    morton_counts_buf: wgpu::Buffer,
    morton_tags_buf: wgpu::Buffer,
    mac_accum_buf: wgpu::Buffer,
    mac_vel_curr_buf: wgpu::Buffer,
    mac_vel_prev_buf: wgpu::Buffer,
    pressure_0: wgpu::Buffer,
    pressure_1: Option<wgpu::Buffer>,
    #[allow(dead_code)] // Kept alive for pre-built G2P whitewater bind group.
    cell_density_buf: wgpu::Buffer,
    cell_flags_buf: wgpu::Buffer,
    bed_height_mask_buf: wgpu::Buffer,
    #[allow(dead_code)]
    bed_sdf_buf: wgpu::Buffer,
    #[allow(dead_code)]
    coarse_pressure_buf: wgpu::Buffer,
    #[allow(dead_code)]
    coarse_rhs_buf: wgpu::Buffer,
    #[allow(dead_code)]
    coarse_flags_buf: wgpu::Buffer,
    sdf_dirty: AtomicBool,
    sort_dirty: AtomicBool,
    step_counter: u32,

    pipe_morton_clear: wgpu::ComputePipeline,
    pipe_morton_count: wgpu::ComputePipeline,
    pipe_morton_prefix: wgpu::ComputePipeline,
    pipe_morton_scatter: wgpu::ComputePipeline,
    pipe_build_sdf: wgpu::ComputePipeline,
    pipe_build_sdf_grad: wgpu::ComputePipeline,
    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_p2g: wgpu::ComputePipeline,
    pipe_normalize_and_build_mac: wgpu::ComputePipeline,
    pipe_vorticity: wgpu::ComputePipeline,
    pipe_apply_forces: wgpu::ComputePipeline,
    pipe_divergence: wgpu::ComputePipeline,
    pipe_pressure_jacobi: wgpu::ComputePipeline,
    pipe_pressure_rb_fused: wgpu::ComputePipeline,
    pipe_mg_restrict: wgpu::ComputePipeline,
    pipe_mg_coarse_rb_fused: wgpu::ComputePipeline,
    pipe_mg_prolongate: wgpu::ComputePipeline,
    pipe_project_velocity: wgpu::ComputePipeline,
    pipe_g2p: wgpu::ComputePipeline,
    pipe_g2p_sorted: wgpu::ComputePipeline,

    bg_morton_count: wgpu::BindGroup,
    bg_morton_prefix: wgpu::BindGroup,
    bg_morton_scatter: wgpu::BindGroup,
    bg_build_sdf: wgpu::BindGroup,
    bg_build_sdf_grad: wgpu::BindGroup,
    bg_clear_grid: wgpu::BindGroup,
    bg_p2g: wgpu::BindGroup,
    bg_p2g_sorted: wgpu::BindGroup,
    bg_normalize_and_build_mac: wgpu::BindGroup,
    bg_vorticity: wgpu::BindGroup,
    bg_apply_forces: wgpu::BindGroup,
    bg_divergence: wgpu::BindGroup,
    bg_pressure_jacobi: [Option<wgpu::BindGroup>; 2],
    bg_pressure_rb: wgpu::BindGroup,
    bg_mg_restrict: wgpu::BindGroup,
    bg_mg_coarse_rb: wgpu::BindGroup,
    bg_mg_prolongate: wgpu::BindGroup,
    bg_project_velocity: [Option<wgpu::BindGroup>; 2],
    bg_g2p: wgpu::BindGroup,
    bg_g2p_sorted: wgpu::BindGroup,
}

impl FluidFlipGpu {
    /// Allocate narrow-band 3D MAC grid buffers and compile all FLIP/APIC compute pipelines.
    ///
    /// If `initial_particles` is `Some`, its length must equal `config.sanitized_particle_count()`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        config: FlipGridConfig,
        initial_particles: Option<&[GpuFlipParticle]>,
    ) -> Self {
        let p_count = config.sanitized_particle_count() as usize;
        let v_count = config.voxel_count();
        let bed_count = config.bed_count();

        let default_particles;
        let init_slice: &[GpuFlipParticle] = match initial_particles {
            Some(parts) => {
                assert_eq!(
                    parts.len(),
                    p_count,
                    "initial_particles length ({}) must equal particle_count ({p_count})",
                    parts.len()
                );
                parts
            }
            None => {
                default_particles = vec![GpuFlipParticle::default(); p_count];
                &default_particles
            }
        };

        let uniforms = config.to_uniforms(1.0 / 60.0);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_particles"),
            contents: bytemuck::cast_slice(init_slice),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let particle_scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flip_particles_scratch"),
            size: (p_count * FLIP_PARTICLE_STRIDE_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let morton_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flip_morton_counts"),
            size: u64::from(FLIP_MORTON_BUCKETS) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let morton_tags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flip_morton_tags"),
            size: (p_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // mac_accum_buf aliases vorticity_buf cleanly (unused after normalize_and_build_mac).
        let zero_i32_4 = vec![0_i32; v_count * 4];
        let mac_accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_mac_accum"),
            contents: bytemuck::cast_slice(&zero_i32_4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // mac_vel_curr_buf also aliases transient bed_sdf_tmp during sdf_dirty rebuilds
        // immediately before cs_flip_clear_grid overwrites it.
        let zero_vec4 = vec![[0.0_f32; 4]; v_count];
        let mac_vel_curr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_mac_vel_curr"),
            contents: bytemuck::cast_slice(&zero_vec4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let mac_vel_prev_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_mac_vel_prev"),
            contents: bytemuck::cast_slice(&zero_vec4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let zero_f32 = vec![0.0_f32; v_count];
        let pressure_0 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_pressure_0"),
            contents: bytemuck::cast_slice(&zero_f32),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        // MultigridVcycle uses in-place Red-Black SOR on pressure_0, so pressure_1 is only needed for Jacobi.
        let pressure_1 = if config.pressure_solver == FlipPressureSolver::Jacobi {
            Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fluid_flip_pressure_1"),
                contents: bytemuck::cast_slice(&zero_f32),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }))
        } else {
            None
        };
        let cell_density_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_cell_density"),
            contents: bytemuck::cast_slice(&zero_f32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_u32 = vec![0_u32; v_count];
        let cell_flags_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_cell_flags"),
            contents: bytemuck::cast_slice(&zero_u32),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let default_bed = vec![[config.bed_floor_y, 0.0_f32]; bed_count];
        let bed_height_mask_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_bed_height_mask"),
            contents: bytemuck::cast_slice(&default_bed),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_u32_2 = vec![[0_u32; 2]; v_count];
        let bed_sdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_bed_sdf"),
            contents: bytemuck::cast_slice(&zero_u32_2),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let coarse_count = config.coarse_voxel_count().max(1);
        let zero_coarse_f32 = vec![0.0_f32; coarse_count];
        let zero_coarse_u32 = vec![0_u32; coarse_count];
        let coarse_pressure_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_coarse_pressure"),
            contents: bytemuck::cast_slice(&zero_coarse_f32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let coarse_rhs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_coarse_rhs"),
            contents: bytemuck::cast_slice(&zero_coarse_f32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let coarse_flags_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_flip_coarse_flags"),
            contents: bytemuck::cast_slice(&zero_coarse_u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_flip_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLIP_GPU_WGSL.into()),
        });

        let make_pipeline = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(label),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            (bgl, pipe)
        };

        let (bgl_morton_count, pipe_morton_count) = make_pipeline(
            "cs_flip_morton_count",
            &[
                bgl_uniform(0),
                bgl_storage(23, true),
                bgl_storage(24, false),
                bgl_storage(25, false),
            ],
        );
        let (bgl_morton_prefix, pipe_morton_prefix) = make_pipeline(
            "cs_flip_morton_prefix",
            &[bgl_storage(24, false)],
        );
        let (_, pipe_morton_clear) = make_pipeline(
            "cs_flip_morton_clear",
            &[bgl_storage(24, false)],
        );
        let (bgl_morton_scatter, pipe_morton_scatter) = make_pipeline(
            "cs_flip_morton_scatter",
            &[
                bgl_uniform(0),
                bgl_storage(23, true),
                bgl_storage(24, false),
                bgl_storage(25, false),
                bgl_storage(26, false),
            ],
        );
        let (bgl_build_sdf, pipe_build_sdf) = make_pipeline(
            "cs_flip_build_sdf",
            &[bgl_uniform(0), bgl_storage(12, true), bgl_storage(17, false)],
        );
        let (bgl_build_sdf_grad, pipe_build_sdf_grad) = make_pipeline(
            "cs_flip_build_sdf_grad",
            &[bgl_uniform(0), bgl_storage(17, false), bgl_storage(18, true)],
        );
        let (bgl_clear, pipe_clear_grid) = make_pipeline(
            "cs_flip_clear_grid",
            &[
                bgl_uniform(0),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(6, false),
                bgl_storage(8, false),
                bgl_storage(10, false),
                bgl_storage(12, true),
                bgl_storage(18, true),
            ],
        );
        let (bgl_p2g, pipe_p2g) = make_pipeline(
            "cs_flip_p2g",
            &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(11, true),
            ],
        );
        let (bgl_norm_mac, pipe_normalize_and_build_mac) = make_pipeline(
            "cs_flip_normalize_and_build_mac",
            &[
                bgl_uniform(0),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(8, false),
                bgl_storage(10, false),
            ],
        );
        let (bgl_vorticity, pipe_vorticity) = make_pipeline(
            "cs_flip_vorticity",
            &[
                bgl_uniform(0),
                bgl_storage(5, true),
                bgl_storage(11, true),
                bgl_storage(19, false),
            ],
        );
        let (bgl_forces, pipe_apply_forces) = make_pipeline(
            "cs_flip_apply_forces",
            &[
                bgl_uniform(0),
                bgl_storage(3, false),
                bgl_storage(5, true),
                bgl_storage(11, true),
                bgl_storage(18, true),
                bgl_storage(20, true),
            ],
        );
        let (bgl_div, pipe_divergence) = make_pipeline(
            "cs_flip_divergence",
            &[
                bgl_uniform(0),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(11, true),
            ],
        );
        let (bgl_jacobi, pipe_pressure_jacobi) = make_pipeline(
            "cs_flip_pressure_jacobi",
            &[
                bgl_uniform(0),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, true),
                bgl_storage(11, true),
            ],
        );
        let rb_entries = [
            bgl_uniform(0),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(11, true),
        ];
        let (bgl_rb, pipe_pressure_rb_fused) = make_pipeline("cs_flip_pressure_rb_fused", &rb_entries);
        let (bgl_mg_restrict, pipe_mg_restrict) = make_pipeline(
            "cs_flip_mg_restrict",
            &[
                bgl_uniform(0),
                bgl_storage(5, true),
                bgl_storage(7, true),
                bgl_storage(11, true),
                bgl_storage(13, false),
                bgl_storage(15, false),
                bgl_storage(16, false),
            ],
        );
        let coarse_rb_entries = [
            bgl_uniform(0),
            bgl_storage(13, false),
            bgl_storage(21, true),
            bgl_storage(22, true),
        ];
        let (bgl_mg_coarse_rb, pipe_mg_coarse_rb_fused) =
            make_pipeline("cs_flip_mg_coarse_rb_fused", &coarse_rb_entries);
        let (bgl_mg_prolongate, pipe_mg_prolongate) = make_pipeline(
            "cs_flip_mg_prolongate",
            &[
                bgl_uniform(0),
                bgl_storage(6, false),
                bgl_storage(11, true),
                bgl_storage(14, true),
                bgl_storage(22, true),
            ],
        );
        let (bgl_project, pipe_project_velocity) = make_pipeline(
            "cs_flip_project_velocity",
            &[
                bgl_uniform(0),
                bgl_storage(3, false),
                bgl_storage(7, true),
                bgl_storage(11, true),
            ],
        );
        let (bgl_g2p, pipe_g2p) = make_pipeline(
            "cs_flip_g2p",
            &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(9, true),
                bgl_storage(11, true),
                bgl_storage(12, true),
                bgl_storage(18, true),
            ],
        );
        let (bgl_g2p_sorted, pipe_g2p_sorted) = make_pipeline(
            "cs_flip_g2p_sorted",
            &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(9, true),
                bgl_storage(11, true),
                bgl_storage(12, true),
                bgl_storage(18, true),
                bgl_storage(23, true),
            ],
        );

        let bg_morton_count = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_morton_count"),
            layout: &bgl_morton_count,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: morton_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 25, resource: morton_tags_buf.as_entire_binding() },
            ],
        });
        let bg_morton_prefix = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_morton_prefix"),
            layout: &bgl_morton_prefix,
            entries: &[
                wgpu::BindGroupEntry { binding: 24, resource: morton_counts_buf.as_entire_binding() },
            ],
        });
        let bg_morton_scatter = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_morton_scatter"),
            layout: &bgl_morton_scatter,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: morton_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 25, resource: morton_tags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: particle_scratch_buf.as_entire_binding() },
            ],
        });

        let bg_build_sdf = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_build_sdf"),
            layout: &bgl_build_sdf,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: bed_height_mask_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: mac_vel_curr_buf.as_entire_binding() },
            ],
        });
        let bg_build_sdf_grad = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_build_sdf_grad"),
            layout: &bgl_build_sdf_grad,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: bed_sdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: mac_vel_curr_buf.as_entire_binding() },
            ],
        });

        let bg_clear_grid = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_clear"),
            layout: &bgl_clear,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mac_accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: pressure_0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: cell_density_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: bed_height_mask_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: bed_sdf_buf.as_entire_binding() },
            ],
        });

        let bg_p2g = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_p2g"),
            layout: &bgl_p2g,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mac_accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
            ],
        });
        let bg_p2g_sorted = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_p2g_sorted"),
            layout: &bgl_p2g,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_scratch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mac_accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
            ],
        });

        let bg_normalize_and_build_mac = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_norm_mac"),
            layout: &bgl_norm_mac,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mac_accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: cell_density_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: cell_flags_buf.as_entire_binding() },
            ],
        });

        let bg_vorticity = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_vorticity"),
            layout: &bgl_vorticity,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 19, resource: mac_accum_buf.as_entire_binding() },
            ],
        });

        let bg_apply_forces = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_forces"),
            layout: &bgl_forces,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: bed_sdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 20, resource: mac_accum_buf.as_entire_binding() },
            ],
        });

        let bg_divergence = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_div"),
            layout: &bgl_div,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
            ],
        });

        let bg_pressure_jacobi = match pressure_1.as_ref() {
            Some(p1) => {
                let bufs = [&pressure_0, p1];
                [0usize, 1usize].map(|p| {
                    let next = 1 - p;
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("flip_bg_jacobi"),
                        layout: &bgl_jacobi,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: bufs[next].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: bufs[p].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                        ],
                    }))
                })
            }
            None => [None, None],
        };
        let bg_pressure_rb = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_pressure_rb"),
            layout: &bgl_rb,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: pressure_0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
            ],
        });
        let bg_mg_restrict = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_mg_restrict"),
            layout: &bgl_mg_restrict,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: pressure_0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: coarse_pressure_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: coarse_rhs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: coarse_flags_buf.as_entire_binding() },
            ],
        });
        let bg_mg_coarse_rb = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_mg_coarse_rb"),
            layout: &bgl_mg_coarse_rb,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: coarse_pressure_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: coarse_rhs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: coarse_flags_buf.as_entire_binding() },
            ],
        });
        let bg_mg_prolongate = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_mg_prolongate"),
            layout: &bgl_mg_prolongate,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: pressure_0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: coarse_pressure_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: coarse_flags_buf.as_entire_binding() },
            ],
        });

        let make_project_bg = |p_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("flip_bg_project"),
                layout: &bgl_project,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: mac_vel_curr_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                ],
            })
        };
        let bg_project_velocity = [
            Some(make_project_bg(&pressure_0)),
            pressure_1.as_ref().map(make_project_bg),
        ];

        let bg_g2p = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_g2p"),
            layout: &bgl_g2p,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: cell_density_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: bed_height_mask_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: bed_sdf_buf.as_entire_binding() },
            ],
        });
        let bg_g2p_sorted = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flip_bg_g2p_sorted"),
            layout: &bgl_g2p_sorted,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mac_vel_curr_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mac_vel_prev_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: cell_density_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: cell_flags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: bed_height_mask_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: bed_sdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 23, resource: particle_scratch_buf.as_entire_binding() },
            ],
        });

        Self {
            config,
            uniform_buf,
            particle_buf,
            particle_scratch_buf,
            morton_counts_buf,
            morton_tags_buf,
            mac_accum_buf,
            mac_vel_curr_buf,
            mac_vel_prev_buf,
            pressure_0,
            pressure_1,
            cell_density_buf,
            cell_flags_buf,
            bed_height_mask_buf,
            bed_sdf_buf,
            coarse_pressure_buf,
            coarse_rhs_buf,
            coarse_flags_buf,
            sdf_dirty: AtomicBool::new(true),
            sort_dirty: AtomicBool::new(true),
            step_counter: 0,
            pipe_morton_clear,
            pipe_morton_count,
            pipe_morton_prefix,
            pipe_morton_scatter,
            pipe_build_sdf,
            pipe_build_sdf_grad,
            pipe_clear_grid,
            pipe_p2g,
            pipe_normalize_and_build_mac,
            pipe_vorticity,
            pipe_apply_forces,
            pipe_divergence,
            pipe_pressure_jacobi,
            pipe_pressure_rb_fused,
            pipe_mg_restrict,
            pipe_mg_coarse_rb_fused,
            pipe_mg_prolongate,
            pipe_project_velocity,
            pipe_g2p,
            pipe_g2p_sorted,
            bg_morton_count,
            bg_morton_prefix,
            bg_morton_scatter,
            bg_build_sdf,
            bg_build_sdf_grad,
            bg_clear_grid,
            bg_p2g,
            bg_p2g_sorted,
            bg_normalize_and_build_mac,
            bg_vorticity,
            bg_apply_forces,
            bg_divergence,
            bg_pressure_jacobi,
            bg_pressure_rb,
            bg_mg_restrict,
            bg_mg_coarse_rb,
            bg_mg_prolongate,
            bg_project_velocity,
            bg_g2p,
            bg_g2p_sorted,
        }
    }

    /// Current solver configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FlipGridConfig {
        &self.config
    }

    /// GPU storage/vertex buffer of simulated [`GpuFlipParticle`] records (`96` bytes/particle).
    ///
    /// Directly bindable by `fluid_flux_v2` render passes to draw 3D FLIP splashes, spray & bubbles.
    #[inline]
    #[must_use]
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buf
    }

    /// Number of particles allocated in [`Self::particle_buffer`].
    #[inline]
    #[must_use]
    pub const fn particle_count(&self) -> u32 {
        self.config.sanitized_particle_count()
    }

    /// GPU storage buffer storing `[terrain_height, obstacle_mask]` per `(x, z)` column.
    #[inline]
    #[must_use]
    pub fn bed_buffer(&self) -> &wgpu::Buffer {
        &self.bed_height_mask_buf
    }

    /// GPU storage buffer storing post-projection staggered MAC velocities `[u, v, w, cell_flag]`.
    #[inline]
    #[must_use]
    pub fn mac_velocity_buffer(&self) -> &wgpu::Buffer {
        &self.mac_vel_curr_buf
    }

    /// GPU storage buffer storing solved pressure field `p`.
    #[inline]
    #[must_use]
    pub fn pressure_buffer(&self) -> &wgpu::Buffer {
        match self.config.pressure_solver {
            FlipPressureSolver::MultigridVcycle => &self.pressure_0,
            FlipPressureSolver::Jacobi => {
                let phase = (self.config.jacobi_iterations.clamp(2, 64) & 1) as usize;
                if phase == 1 {
                    self.pressure_1.as_ref().unwrap_or(&self.pressure_0)
                } else {
                    &self.pressure_0
                }
            }
        }
    }

    /// Exact total persistent GPU VRAM allocated by this [`FluidFlipGpu`] instance in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let p1 = self.pressure_1.as_ref().map_or(0, wgpu::Buffer::size);
        (self.uniform_buf.size()
            + self.particle_buf.size()
            + self.particle_scratch_buf.size()
            + self.morton_counts_buf.size()
            + self.morton_tags_buf.size()
            + self.mac_accum_buf.size()
            + self.mac_vel_curr_buf.size()
            + self.mac_vel_prev_buf.size()
            + self.pressure_0.size()
            + p1
            + self.cell_density_buf.size()
            + self.cell_flags_buf.size()
            + self.bed_height_mask_buf.size()
            + self.bed_sdf_buf.size()
            + self.coarse_pressure_buf.size()
            + self.coarse_rhs_buf.size()
            + self.coarse_flags_buf.size()) as usize
    }

    /// Upload a particle array (`particles.len() == particle_count()`) to the GPU particle buffer.
    pub fn upload_particles(&self, queue: &wgpu::Queue, particles: &[GpuFlipParticle]) {
        let expected = self.config.sanitized_particle_count() as usize;
        assert_eq!(
            particles.len(),
            expected,
            "particles length ({}) must equal particle_count ({expected})",
            particles.len()
        );
        queue.write_buffer(&self.particle_buf, 0, bytemuck::cast_slice(particles));
        self.sort_dirty.store(true, Ordering::Release);
    }

    /// Upload `[terrain_height, obstacle_mask]` per XZ column (`dims[0] * dims[2]`) to the GPU bed buffer.
    pub fn upload_bed_heights(&self, queue: &wgpu::Queue, bed_height_and_obstacle: &[[f32; 2]]) {
        let expected = self.config.bed_count();
        assert_eq!(
            bed_height_and_obstacle.len(),
            expected,
            "bed slice length ({}) must equal nx * nz ({expected})",
            bed_height_and_obstacle.len()
        );
        queue.write_buffer(
            &self.bed_height_mask_buf,
            0,
            bytemuck::cast_slice(bed_height_and_obstacle),
        );
        self.sdf_dirty.store(true, Ordering::Release);
    }

    /// Resample SWE terrain + baked rock heights & `obstacle_mask` from [`GpuFluxCell`]s onto the
    /// narrow-band 3D FLIP `(nx, nz)` bed grid and upload to GPU.
    pub fn sync_bed_from_flux_cells(
        &self,
        queue: &wgpu::Queue,
        cells: &[GpuFluxCell],
        flux_width: u32,
        flux_height: u32,
        dom_x0: f32,
        dom_z0: f32,
        cell_size: f32,
    ) {
        let [nx, _, nz] = self.config.sanitized_dims();
        let mut bed = vec![[self.config.bed_floor_y, 0.0_f32]; (nx as usize) * (nz as usize)];
        if flux_width == 0
            || flux_height == 0
            || cell_size <= 0.0
            || cells.len() < (flux_width as usize) * (flux_height as usize)
        {
            self.upload_bed_heights(queue, &bed);
            return;
        }

        let vox_dx = self.config.voxel_size.max(0.05);
        for gz in 0..nz {
            let wz = self.config.grid_origin[2] + (gz as f32 + 0.5) * vox_dx;
            let fz = ((wz - dom_z0) / cell_size - 0.5).clamp(0.0, (flux_height - 1) as f32);
            let z0 = (fz.floor() as u32).min(flux_height - 1);
            let z1 = (z0 + 1).min(flux_height - 1);
            let tz = fz - z0 as f32;

            for gx in 0..nx {
                let wx = self.config.grid_origin[0] + (gx as f32 + 0.5) * vox_dx;
                let fx = ((wx - dom_x0) / cell_size - 0.5).clamp(0.0, (flux_width - 1) as f32);
                let x0 = (fx.floor() as u32).min(flux_width - 1);
                let x1 = (x0 + 1).min(flux_width - 1);
                let tx = fx - x0 as f32;

                let c00 = &cells[(z0 * flux_width + x0) as usize];
                let c10 = &cells[(z0 * flux_width + x1) as usize];
                let c01 = &cells[(z1 * flux_width + x0) as usize];
                let c11 = &cells[(z1 * flux_width + x1) as usize];

                let h_top = c00.terrain_height + (c10.terrain_height - c00.terrain_height) * tx;
                let h_bot = c01.terrain_height + (c11.terrain_height - c01.terrain_height) * tx;
                let h = h_top + (h_bot - h_top) * tz;

                let obs = c00
                    .obstacle_mask
                    .max(c10.obstacle_mask)
                    .max(c01.obstacle_mask)
                    .max(c11.obstacle_mask);
                bed[(gz * nx + gx) as usize] = [h, if obs >= 0.5 { 1.0 } else { 0.0 }];
            }
        }
        self.upload_bed_heights(queue, &bed);
    }

    /// Upload current FLIP/APIC uniforms for timestep `dt` prior to [`Self::encode_step`].
    #[inline]
    pub fn upload_uniforms(&self, queue: &wgpu::Queue, dt: f32) {
        let uniforms = self.config.to_uniforms(dt);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Encode one complete 3D APIC/FLIP step (`P2G -> MAC -> Forces -> Pressure -> Project -> G2P`)
    /// into an existing `wgpu::CommandEncoder` with zero allocations inside a single `ComputePass`.
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(ref p1) = self.pressure_1 {
            encoder.clear_buffer(p1, 0, None);
        }
        let step_idx = self.step_counter;
        self.step_counter = step_idx.wrapping_add(1);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_flip_step_fused"),
            timestamp_writes: None,
        });
        self.encode_step_into_pass(&mut pass, step_idx);
    }

    fn encode_step_into_pass(&self, pass: &mut wgpu::ComputePass<'_>, step_idx: u32) {
        let [nx, ny, nz] = self.config.sanitized_dims();
        let [cnx, cny, cnz] = self.config.coarse_dims();
        let (wg_x, wg_y, wg_z) = (
            nx.div_ceil(GRID_WG_X),
            ny.div_ceil(GRID_WG_Y),
            nz.div_ceil(GRID_WG_Z),
        );
        let (ftile_x, ftile_y, ftile_z) = (nx.div_ceil(8), ny.div_ceil(8), nz.div_ceil(8));
        let (cwg_x, cwg_y, cwg_z) = (
            cnx.div_ceil(GRID_WG_X),
            cny.div_ceil(GRID_WG_Y),
            cnz.div_ceil(GRID_WG_Z),
        );
        let (ctile_x, ctile_y, ctile_z) = (cnx.div_ceil(8), cny.div_ceil(8), cnz.div_ceil(8));
        let wg_p = self.config.sanitized_particle_count().div_ceil(PARTICLE_WG_SIZE);
        let jacobi_iters = self.config.jacobi_iterations.clamp(2, 64);
        let sdf_dirty = self.sdf_dirty.swap(false, Ordering::AcqRel);
        let interval = self.config.morton_sort_interval;
        let sort_dirty = self.sort_dirty.swap(false, Ordering::AcqRel);
        let do_morton_sort = interval > 0 && (sort_dirty || step_idx % interval == 0);

        // 3D Morton Z-order spatial bucket sort inside the single ComputePass
        if do_morton_sort {
            pass.set_pipeline(&self.pipe_morton_clear);
            pass.set_bind_group(0, &self.bg_morton_prefix, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipe_morton_count);
            pass.set_bind_group(0, &self.bg_morton_count, &[]);
            pass.dispatch_workgroups(wg_p, 1, 1);

            pass.set_pipeline(&self.pipe_morton_prefix);
            pass.set_bind_group(0, &self.bg_morton_prefix, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipe_morton_scatter);
            pass.set_bind_group(0, &self.bg_morton_scatter, &[]);
            pass.dispatch_workgroups(wg_p, 1, 1);
        }

        // Rebuild smooth 2.5D rock/bed SDF & gradient whenever bed heights changed
        if sdf_dirty {
            pass.set_pipeline(&self.pipe_build_sdf);
            pass.set_bind_group(0, &self.bg_build_sdf, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);

            pass.set_pipeline(&self.pipe_build_sdf_grad);
            pass.set_bind_group(0, &self.bg_build_sdf_grad, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        pass.set_pipeline(&self.pipe_clear_grid);
        pass.set_bind_group(0, &self.bg_clear_grid, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, wg_z);

        pass.set_pipeline(&self.pipe_p2g);
        pass.set_bind_group(
            0,
            if do_morton_sort { &self.bg_p2g_sorted } else { &self.bg_p2g },
            &[],
        );
        pass.dispatch_workgroups(wg_p, 1, 1);

        pass.set_pipeline(&self.pipe_normalize_and_build_mac);
        pass.set_bind_group(0, &self.bg_normalize_and_build_mac, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, wg_z);

        if self.config.vorticity_confinement > 1e-5 {
            pass.set_pipeline(&self.pipe_vorticity);
            pass.set_bind_group(0, &self.bg_vorticity, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        pass.set_pipeline(&self.pipe_apply_forces);
        pass.set_bind_group(0, &self.bg_apply_forces, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, wg_z);

        pass.set_pipeline(&self.pipe_divergence);
        pass.set_bind_group(0, &self.bg_divergence, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, wg_z);

        let mut p_phase = 0usize;
        match self.config.pressure_solver {
            FlipPressureSolver::MultigridVcycle => {
                let v_cycles = self.config.v_cycle_count();
                for _ in 0..v_cycles {
                    // 2 fused fine RB-SOR pre-smooths in var<workgroup> (with empty-tile skip)
                    pass.set_pipeline(&self.pipe_pressure_rb_fused);
                    pass.set_bind_group(0, &self.bg_pressure_rb, &[]);
                    pass.dispatch_workgroups(ftile_x, ftile_y, ftile_z);

                    // Residual restriction 2x2x2 -> coarse grid
                    pass.set_pipeline(&self.pipe_mg_restrict);
                    pass.set_bind_group(0, &self.bg_mg_restrict, &[]);
                    pass.dispatch_workgroups(cwg_x, cwg_y, cwg_z);

                    // Fused coarse RB-SOR solve: 2 dispatches x 4 tile-local sweeps = 8 global-coupled sweeps
                    pass.set_pipeline(&self.pipe_mg_coarse_rb_fused);
                    pass.set_bind_group(0, &self.bg_mg_coarse_rb, &[]);
                    for _ in 0..2 {
                        pass.dispatch_workgroups(ctile_x, ctile_y, ctile_z);
                    }

                    // Trilinear prolongation + correction
                    pass.set_pipeline(&self.pipe_mg_prolongate);
                    pass.set_bind_group(0, &self.bg_mg_prolongate, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, wg_z);

                    // 2 fused fine RB-SOR post-smooths in var<workgroup> (with empty-tile skip)
                    pass.set_pipeline(&self.pipe_pressure_rb_fused);
                    pass.set_bind_group(0, &self.bg_pressure_rb, &[]);
                    pass.dispatch_workgroups(ftile_x, ftile_y, ftile_z);
                }
                p_phase = 0;
            }
            FlipPressureSolver::Jacobi => {
                for _ in 0..jacobi_iters {
                    if let Some(ref bg) = self.bg_pressure_jacobi[p_phase] {
                        pass.set_pipeline(&self.pipe_pressure_jacobi);
                        pass.set_bind_group(0, bg, &[]);
                        pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                    }
                    p_phase = 1 - p_phase;
                }
            }
        }

        if let Some(ref bg_proj) = self.bg_project_velocity[p_phase] {
            pass.set_pipeline(&self.pipe_project_velocity);
            pass.set_bind_group(0, bg_proj, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        if do_morton_sort {
            pass.set_pipeline(&self.pipe_g2p_sorted);
            pass.set_bind_group(0, &self.bg_g2p_sorted, &[]);
        } else {
            pass.set_pipeline(&self.pipe_g2p);
            pass.set_bind_group(0, &self.bg_g2p, &[]);
        }
        pass.dispatch_workgroups(wg_p, 1, 1);
    }

    /// Execute one 3D FLIP/APIC step of duration `dt` on the GPU.
    pub fn step_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.step_substeps(device, queue, dt, 1);
    }

    /// Execute `substeps` consecutive 3D FLIP/APIC steps of duration `sub_dt` in a single GPU submission.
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
            label: Some("fluid_flip_step_encoder"),
        });
        if self.pressure_1.is_some() {
            for _ in 0..substeps {
                self.encode_step(&mut encoder);
            }
        } else {
            let base_step = self.step_counter;
            self.step_counter = base_step.wrapping_add(substeps);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_flip_substeps_fused"),
                timestamp_writes: None,
            });
            for s in 0..substeps {
                self.encode_step_into_pass(&mut pass, base_step.wrapping_add(s));
            }
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Synchronously read back all [`GpuFlipParticle`] records from GPU memory.
    pub fn readback_particles(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<GpuFlipParticle>, RenderHardwareError> {
        let byte_len = self.particle_buf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_flip_particles_staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_flip_particles_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.particle_buf, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));
        let raw = read_mapped_bytes(device, &staging, byte_len as usize)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }

    /// Read back particle positions, velocities, splash flags, and Spray/Foam/Bubble counts.
    pub fn readback_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<FlipReadbackStats, RenderHardwareError> {
        let particles = self.readback_particles(device, queue)?;
        let mut stats = FlipReadbackStats {
            total_count: particles.len(),
            all_finite: true,
            min_pos: [f32::INFINITY; 3],
            max_pos: [f32::NEG_INFINITY; 3],
            ..FlipReadbackStats::default()
        };
        let mut foam_sum = 0.0_f64;

        for p in &particles {
            let finite_p = p.pos_age.iter().all(|v| v.is_finite())
                && p.vel_mass.iter().all(|v| v.is_finite())
                && p.c_col0_phase.iter().all(|v| v.is_finite())
                && p.c_col1_foam.iter().all(|v| v.is_finite())
                && p.c_col2_size.iter().all(|v| v.is_finite());
            if !finite_p {
                stats.all_finite = false;
            }
            if !p.is_active() {
                continue;
            }
            stats.active_count += 1;
            if p.has_splashed() {
                stats.splashed_count += 1;
            }
            match p.phase() {
                FlipParticlePhase::Liquid => stats.liquid_count += 1,
                FlipParticlePhase::Spray => stats.spray_count += 1,
                FlipParticlePhase::Foam => stats.foam_count += 1,
                FlipParticlePhase::Bubble => stats.bubble_count += 1,
                FlipParticlePhase::WetSand => stats.wet_sand_count += 1,
            }
            for i in 0..3 {
                stats.min_pos[i] = stats.min_pos[i].min(p.pos_age[i]);
                stats.max_pos[i] = stats.max_pos[i].max(p.pos_age[i]);
            }
            let spd = (p.vel_mass[0] * p.vel_mass[0]
                + p.vel_mass[1] * p.vel_mass[1]
                + p.vel_mass[2] * p.vel_mass[2])
                .sqrt();
            stats.max_speed = stats.max_speed.max(spd);
            foam_sum += f64::from(p.whitewater_intensity());
        }
        if stats.active_count > 0 {
            stats.mean_foam = (foam_sum / stats.active_count as f64) as f32;
        }
        Ok(stats)
    }

    /// Evaluate and read back maximum absolute divergence `max |∇·v|` across fluid voxels
    /// after projection (verifying Jacobi incompressibility).
    pub fn readback_max_divergence(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<f32, RenderHardwareError> {
        let [nx, ny, nz] = self.config.sanitized_dims();
        let (wg_x, wg_y, wg_z) = (
            nx.div_ceil(GRID_WG_X),
            ny.div_ceil(GRID_WG_Y),
            nz.div_ceil(GRID_WG_Z),
        );
        let div_bytes = self.mac_vel_prev_buf.size();
        let flag_bytes = self.cell_flags_buf.size();
        let staging_div = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flip_div_staging"),
            size: div_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_flags = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flip_flags_staging"),
            size: flag_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("flip_read_div_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("flip_post_divergence"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_divergence);
            pass.set_bind_group(0, &self.bg_divergence, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
        encoder.copy_buffer_to_buffer(&self.mac_vel_prev_buf, 0, &staging_div, 0, div_bytes);
        encoder.copy_buffer_to_buffer(&self.cell_flags_buf, 0, &staging_flags, 0, flag_bytes);
        queue.submit(Some(encoder.finish()));

        let raw_div = read_mapped_bytes(device, &staging_div, div_bytes as usize)?;
        let raw_flags = read_mapped_bytes(device, &staging_flags, flag_bytes as usize)?;
        let mac: &[[f32; 4]] = bytemuck::cast_slice(&raw_div);
        let flags: &[u32] = bytemuck::cast_slice(&raw_flags);

        let max_div = mac
            .iter()
            .zip(flags.iter())
            .filter(|&(_, &f)| f == 1)
            .map(|(v, _)| v[3].abs())
            .fold(0.0_f32, f32::max);
        Ok(max_div)
    }
}

// ============================================================================
// 4. Live Metal wgpu 30 Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::swe::bake_mesh_heights_into_swe_bed;
    use crate::WgpuRenderDevice;

    static METAL_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn fluid_flip_wgsl_validates_all_pipelines_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must be available for FluidFlip WGSL validation");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_fluid_flip_gpu_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_FLIP_GPU_WGSL.into()),
        });

        for entry in [
            "cs_flip_morton_clear",
            "cs_flip_morton_count",
            "cs_flip_morton_prefix",
            "cs_flip_morton_scatter",
            "cs_flip_clear_grid",
            "cs_flip_p2g",
            "cs_flip_grid_normalize",
            "cs_flip_build_mac",
            "cs_flip_normalize_and_build_mac",
            "cs_flip_apply_forces",
            "cs_flip_divergence",
            "cs_flip_pressure_jacobi",
            "cs_flip_pressure_rb_fused",
            "cs_flip_mg_coarse_rb_fused",
            "cs_flip_project_velocity",
            "cs_flip_g2p",
            "cs_flip_g2p_sorted",
        ] {
            let _pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &sm,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
        }

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "FLUID_FLIP_GPU_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_fluid_flip_p2g_pressure_g2p_splashes_and_whitewater() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlip P2G -> Pressure -> G2P test");
            }
            return;
        };

        let config = FlipGridConfig {
            dims: [64, 48, 64],
            voxel_size: 0.25,
            grid_origin: [-8.0, 0.0, -8.0],
            particle_count: DEFAULT_FLIP_PARTICLE_COUNT,
            bed_floor_y: 0.25,
            jacobi_iterations: 16,
            ..FlipGridConfig::default()
        };

        // Initialize a dense waterfall column plunging down onto a shallow plunge pool on the bed
        let mut init_particles = Vec::with_capacity(config.particle_count as usize);
        for i in 0..config.particle_count {
            let hash0 = ((i.wrapping_mul(1664525).wrapping_add(1013904223)) as f32) / u32::MAX as f32;
            let hash1 = ((i.wrapping_mul(22695477).wrapping_add(1)) as f32) / u32::MAX as f32;
            let hash2 = ((i.wrapping_mul(1103515245).wrapping_add(12345)) as f32) / u32::MAX as f32;

            let p = if i < 5_120 {
                // Fast downward waterfall jet hitting plunge floor at y = 0.25..1.0
                let r = 1.6 * hash0.sqrt();
                let theta = hash1 * std::f32::consts::TAU;
                let y = 0.45 + hash2 * 6.5;
                GpuFlipParticle::new_liquid(
                    [r * theta.cos(), y, r * theta.sin()],
                    [(hash0 - 0.5) * 0.4, -7.5, (hash1 - 0.5) * 0.4],
                    0.09,
                    i,
                )
            } else {
                // Standing plunge pool water cushion around the impact zone
                let r = 4.5 * hash0.sqrt();
                let theta = hash1 * std::f32::consts::TAU;
                let y = 0.35 + hash2 * 1.1;
                GpuFlipParticle::new_liquid(
                    [r * theta.cos(), y, r * theta.sin()],
                    [0.0, 0.0, 0.0],
                    0.09,
                    i,
                )
            };
            init_particles.push(p);
        }

        let mut flip = FluidFlipGpu::new(device, config, Some(&init_particles));
        let vram_bytes = flip.allocated_vram_bytes();
        // 22.06 MiB - 6.75 MiB = 15.31 MiB (16,056,448 B)
        assert!(
            vram_bytes <= 16_060_000,
            "expected <=15.32 MiB after -6.75 MiB VRAM diet, got {vram_bytes} B"
        );
        let initial_stats = flip
            .readback_stats(device, queue)
            .expect("initial FLIP readback must succeed");
        let initial_spread_xz = (initial_stats.max_pos[0] - initial_stats.min_pos[0])
            .max(initial_stats.max_pos[2] - initial_stats.min_pos[2]);

        // Warmup then time 12 FLIP substeps on live Metal
        flip.step_substeps(device, queue, 1.0 / 60.0, 3);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");

        let t0 = Instant::now();
        flip.step_substeps(device, queue, 1.0 / 60.0, 12);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let ms_per_step = (t0.elapsed().as_secs_f64() * 1000.0) / 12.0;

        // Run an additional 30 steps (~0.5 s total) so waterfall impact erupts & radiates splashes
        flip.step_substeps(device, queue, 1.0 / 60.0, 30);
        let final_stats = flip
            .readback_stats(device, queue)
            .expect("final FLIP readback must succeed");
        let particles = flip
            .readback_particles(device, queue)
            .expect("particle buffer readback");
        let post_div = flip
            .readback_max_divergence(device, queue)
            .expect("divergence readback");

        let final_spread_xz = (final_stats.max_pos[0] - final_stats.min_pos[0])
            .max(final_stats.max_pos[2] - final_stats.min_pos[2]);
        let max_radial_outflow = particles
            .iter()
            .map(|p| (p.vel_mass[0] * p.vel_mass[0] + p.vel_mass[2] * p.vel_mass[2]).sqrt())
            .fold(0.0_f32, f32::max);
        let whitewater_count =
            final_stats.spray_count + final_stats.foam_count + final_stats.bubble_count;

        println!(
            "FluidFlip GPU 64x48x64 (8192 particles): {ms_per_step:.3} ms/step | vram={:.2} MiB ({vram_bytes} B) | spread_xz={initial_spread_xz:.2}->{final_spread_xz:.2}m | max_radial_v={max_radial_outflow:.2} m/s | splashed={} | phases(L={}, S={}, F={}, B={}) | mean_foam={:.3} | post_max_div={post_div:.3}",
            vram_bytes as f64 / (1024.0 * 1024.0),
            final_stats.splashed_count,
            final_stats.liquid_count,
            final_stats.spray_count,
            final_stats.foam_count,
            final_stats.bubble_count,
            final_stats.mean_foam
        );

        assert!(final_stats.all_finite, "All 8192 FLIP particles must remain finite");
        assert_eq!(final_stats.active_count, DEFAULT_FLIP_PARTICLE_COUNT as usize);
        assert!(
            final_stats.splashed_count > 100,
            "Plunging particles must impact bed and splash, got {}",
            final_stats.splashed_count
        );
        assert!(
            final_spread_xz > initial_spread_xz + 1.0 && max_radial_outflow > 1.5,
            "Pressure projection must redirect vertical plunge impact radially outward (spread {initial_spread_xz}->{final_spread_xz}, max_radial_v={max_radial_outflow})"
        );
        assert!(
            whitewater_count > 200 && final_stats.spray_count > 0 && final_stats.foam_count + final_stats.bubble_count > 0,
            "Ihmsen whitewater classifier must spawn spray/foam/bubbles on plunge impact (S={}, F={}, B={})",
            final_stats.spray_count,
            final_stats.foam_count,
            final_stats.bubble_count
        );
    }

    #[test]
    fn live_metal_fluid_flip_rock_bed_collision_and_buoyancy() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlip rock bed collision test");
            }
            return;
        };

        // Sync SWE bed containing a raised triangulated rock mound into narrow-band 3D FLIP
        let flux_w = 32_u32;
        let flux_h = 32_u32;
        let flux_dx = 0.5_f32;
        let dom_x0 = -8.0_f32;
        let dom_z0 = -8.0_f32;
        let mut cells = vec![
            GpuFluxCell {
                terrain_height: 0.0,
                water_depth: 1.5,
                ..GpuFluxCell::default()
            };
            (flux_w * flux_h) as usize
        ];
        // Rock pyramid centered at (0, 0) rising to y = 3.2 m
        let apex = [0.0_f32, 3.2, 0.0];
        let p0 = [-2.5_f32, 0.0, -2.5];
        let p1 = [2.5_f32, 0.0, -2.5];
        let p2 = [2.5_f32, 0.0, 2.5];
        let p3 = [-2.5_f32, 0.0, 2.5];
        let rock_tris = [
            (p0, p1, apex),
            (p1, p2, apex),
            (p2, p3, apex),
            (p3, p0, apex),
        ];
        bake_mesh_heights_into_swe_bed(&mut cells, flux_w, flux_h, dom_x0, dom_z0, flux_dx, &rock_tris);

        let config = FlipGridConfig {
            dims: [32, 32, 32],
            voxel_size: 0.5,
            grid_origin: [-8.0, -0.5, -8.0],
            particle_count: 1024,
            bed_floor_y: 0.0,
            jacobi_iterations: 16,
            ..FlipGridConfig::default()
        };

        let mut init_particles = Vec::with_capacity(config.particle_count as usize);
        for i in 0..config.particle_count {
            let rx = ((i % 32) as f32 - 15.5) * 0.14;
            let rz = (((i / 32) % 32) as f32 - 15.5) * 0.14;
            init_particles.push(GpuFlipParticle::new_liquid(
                [rx, 4.2 + (i % 5) as f32 * 0.15, rz],
                [0.0, -6.0, 0.0],
                0.08,
                i,
            ));
        }

        let mut flip = FluidFlipGpu::new(device, config, Some(&init_particles));
        flip.sync_bed_from_flux_cells(queue, &cells, flux_w, flux_h, dom_x0, dom_z0, flux_dx);
        flip.step_substeps(device, queue, 1.0 / 60.0, 45);

        let stats = flip.readback_stats(device, queue).expect("stats");
        let particles = flip.readback_particles(device, queue).expect("particles");
        let center_elevated = particles
            .iter()
            .filter(|p| p.pos_age[0].hypot(p.pos_age[2]) < 1.2 && p.pos_age[1] > 1.8)
            .count();
        let max_radial_deflect = particles
            .iter()
            .map(|p| p.vel_mass[0].hypot(p.vel_mass[2]))
            .fold(0.0_f32, f32::max);

        println!(
            "FluidFlip rock-bed collision: all_finite={}, splashed={}, center_elevated_above_rock={center_elevated}, max_radial_deflect={max_radial_deflect:.2} m/s",
            stats.all_finite, stats.splashed_count
        );

        assert!(stats.all_finite, "All rock-colliding FLIP particles must remain finite");
        assert!(
            stats.splashed_count > 100 && center_elevated > 5 && max_radial_deflect > 1.5,
            "Falling waterfall particles must collide with and deflect off the baked rock pyramid (splashed={}, elevated={center_elevated}, radial={max_radial_deflect})",
            stats.splashed_count
        );
    }

    #[test]
    fn live_metal_fluid_flip_morton_sort_preserves_mass_energy_and_improves_locality() {
        let _gpu_guard = METAL_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidFlip Morton sort test");
            }
            return;
        };

        let config = FlipGridConfig {
            dims: [64, 48, 64],
            voxel_size: 0.25,
            grid_origin: [-8.0, 0.0, -8.0],
            particle_count: DEFAULT_FLIP_PARTICLE_COUNT,
            bed_floor_y: 0.25,
            jacobi_iterations: 16,
            morton_sort_interval: 1,
            ..FlipGridConfig::default()
        };

        let mut init_particles = Vec::with_capacity(config.particle_count as usize);
        let mut initial_total_mass = 0.0_f64;
        let mut initial_seeds = Vec::with_capacity(config.particle_count as usize);
        for i in 0..config.particle_count {
            // Deliberately scrambled pseudo-random positions across the 16x12x16m domain
            let h0 = ((i.wrapping_mul(1664525).wrapping_add(1013904223)) as f32) / u32::MAX as f32;
            let h1 = ((i.wrapping_mul(22695477).wrapping_add(1)) as f32) / u32::MAX as f32;
            let h2 = ((i.wrapping_mul(1103515245).wrapping_add(12345)) as f32) / u32::MAX as f32;
            let mut p = GpuFlipParticle::new_liquid(
                [-6.5 + h0 * 13.0, 0.75 + h1 * 9.0, -6.5 + h2 * 13.0],
                [(h0 - 0.5) * 2.0, -1.5, (h2 - 0.5) * 2.0],
                0.09,
                i + 1,
            );
            p.vel_mass[3] = 0.8 + h0 * 0.4;
            initial_total_mass += f64::from(p.vel_mass[3]);
            initial_seeds.push(p.meta[2]);
            init_particles.push(p);
        }

        let avg_consecutive_dist = |parts: &[GpuFlipParticle]| -> f64 {
            let mut sum = 0.0_f64;
            for w in parts.windows(2) {
                let dx = w[1].pos_age[0] - w[0].pos_age[0];
                let dy = w[1].pos_age[1] - w[0].pos_age[1];
                let dz = w[1].pos_age[2] - w[0].pos_age[2];
                sum += f64::from((dx * dx + dy * dy + dz * dz).sqrt());
            }
            sum / ((parts.len().saturating_sub(1)).max(1) as f64)
        };
        let dist_before = avg_consecutive_dist(&init_particles);

        let mut flip = FluidFlipGpu::new(device, config, Some(&init_particles));
        flip.step_gpu(device, queue, 1.0 / 60.0);
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");

        let sorted = flip.readback_particles(device, queue).expect("readback");
        let dist_after = avg_consecutive_dist(&sorted);
        let final_total_mass: f64 = sorted.iter().map(|p| f64::from(p.vel_mass[3])).sum();
        let mut final_seeds: Vec<u32> = sorted.iter().map(|p| p.meta[2]).collect();
        initial_seeds.sort_unstable();
        final_seeds.sort_unstable();

        let total_ke: f64 = sorted
            .iter()
            .map(|p| {
                let v2 = p.vel_mass[0] * p.vel_mass[0]
                    + p.vel_mass[1] * p.vel_mass[1]
                    + p.vel_mass[2] * p.vel_mass[2];
                0.5 * f64::from(p.vel_mass[3]) * f64::from(v2)
            })
            .sum();

        println!(
            "FluidFlip Morton Z-order sort (8192 particles): consecutive_dist {dist_before:.3}m -> {dist_after:.3}m ({:.1}x tighter) | mass_err={:.2e} | total_ke={total_ke:.1} J",
            dist_before / dist_after.max(1e-6),
            (final_total_mass - initial_total_mass).abs(),
        );

        assert_eq!(sorted.len(), init_particles.len());
        assert_eq!(final_seeds, initial_seeds, "Morton scatter must be an exact bijection");
        assert!(
            (final_total_mass - initial_total_mass).abs() < 1e-2,
            "Morton sort must preserve exact total mass: before={initial_total_mass}, after={final_total_mass}"
        );
        assert!(total_ke.is_finite() && total_ke > 0.0, "total kinetic energy must remain finite and positive");
        assert!(
            dist_after < dist_before * 0.25,
            "Morton Z-order sorting must dramatically tighten consecutive particle spatial locality: {dist_before:.3} -> {dist_after:.3}"
        );
    }
}
