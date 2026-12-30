// SPDX-License-Identifier: MPL-2.0
//! **Neptune Shorebreak** — Curved-Bay Eikonal Refraction, 3D Overhanging Parametric Barrels,
//! Weber-Shredded Lip Curtains, Sand-Churned Impact Rollers, Mirror-Wet Swash Sand, & 4D
//! Offshore Spindrift (`MPL-2.0`).
//!
//! Designed as a standalone, zero-`unsafe`, `wgpu 30` coastal surf module covering seven core
//! simulation and rendering architectures:
//!
//! 1. **GPU Eikonal Wavefront Solver ([`ShorebreakField`], `cs_eikonal_sweep`)**:
//!    `Rgba16Float` wavefront `[arrival_phi_s, wave_dir_x, wave_dir_z, focusing_amp_A]` computed
//!    from dispersive shallow-water celerity `c(d) = sqrt((g / k0) * tanh(k0 * max(d, 0.12)))`,
//!    producing C¹-smooth Snell-refracted crests bending parallel to curved bays and headland/bar
//!    focusing without Voronoi medial-axis kinks. Strictly `var<workgroup> <= 2,048 B` and
//!    `zero_initialize_workgroup_memory: false`.
//! 2. **Zero-Readback GPU Breaker & Lip Bridge (`cs_emit_breaker_segments`)**:
//!    Emits up to `1,024` 48-byte [`GpuBreakerSegment`] records AND layout-compatible 48-byte
//!    `GpuLipSegment` records (`[pos_q, vel_tau, outward_meta]`, matching
//!    `crate::lip_extractor::GpuLipSegment`) plus indirect draw arguments for `FluidParticlesGpu` /
//!    `FluidSprayVolume` and sand-churned impact rollers.
//! 3. **True 3D Overhanging Parametric Shorebreak Barrels ([`ShorebreakRibbonGpu`])**:
//!    Continuous `84`-sample cross-section single-surface shell combining `BreakerWave` ballistic
//!    lip projection (`vz`, `t_land`, area-conserving thinning), `Iribarren`-number morphing
//!    (spilling outer bar → hollow 330° plunging shorebreak barrel), and `PerfectWave` continuous
//!    inner/tip/outer geometry extruded along Snell-refracted curved bay contours.
//! 4. **Weber-Shredded Falling Lip Curtain Skirt**:
//!    Instanced curtain sheet descending from the throwing crest lip with high-frequency noise
//!    `discard` liquid lace, vertical velocity streaks, and thin emerald sheet transmission.
//! 5. **Backlit Jerlov `1C` & Interior Barrel Optics + Sand-Churned Impact Rollers**:
//!    Uses [`crate::ocean::solonenko_mobley_jerlov_1c_mu`] for emerald-jade SSS (`exp(-mu * thick)`
//!    × Henyey-Greenstein phase), un-clamped interior curved Fresnel (`0.06..0.78`), barrel-mouth
//!    specular tunnel, opposite-wall refraction, and suspended-sediment golden-brown HG volume
//!    scatter where shallow plunging lips hit sand (`depth < 0.9 m`).
//! 6. **Hysteretic Mirror-Wet Swash Sand ([`ShorebreakSwashMap`])**:
//!    `Rgba16Float` ping-pong `[foam_density, pore_wetness, film_thickness_m, dry_delay_s]` with
//!    instant pore darkening (`albedo * 0.42`), mirror water film (`roughness = 0.045`),
//!    scalloped wave-by-wave run-up arcs, subtle beach footprints, receding dual-phase Voronoi
//!    spiderweb foam lace, and underwater seabed chromatic RGB caustics.
//! 7. **4D GPU-Integrated Offshore Spindrift ([`SpindriftSprayGpu`]) & Unified Queries**:
//!    Velocity-stretched Gaussian splats (`MIST`, `DROPS`, `FOAM`) + tearing spray fans sheared
//!    seaward off curling lips by offshore wind, alongside CPU [`ShorebreakField::query_shorebreak_tube`],
//!    [`ShorebreakField::sample_water_at`] (for Foreplay / Oxide `WorldQuery::water`), and 8-slot
//!    [`WaterImpactSlot`] wake carving.

use std::f32::consts::PI;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::error::NeptuneError;
#[cfg(feature = "particles")]
use crate::particles::{FluidParticleEmitter, FluidParticlesConfig, FluidParticlesGpu};
use crate::ocean::{
    IFFT_DEFAULT_WAVE_HEIGHT_SCALE, IfftCascadeParams, IfftGridSize, IfftOceanConfig, IfftOceanGpu,
    jonswap_peak_omega,
    solonenko_mobley_jerlov_1c_mu,
};
#[cfg(feature = "swe")]
use crate::swe_exact::FluxCausticsGpu;
#[cfg(feature = "vapor")]
use crate::vapor::{FluidSprayVolume, FluidSprayVolumeFrame, FluidSprayVolumeParams};

/// Standard Earth gravitational acceleration in `m/s²`.
pub const SHOREBREAK_GRAVITY: f32 = 9.81;

/// Maximum GPU-emitted breaking wave segments (and compatible lip segments) per frame.
pub const MAX_BREAKER_SEGMENTS: u32 = 1024;

/// Maximum carving/wake water impact slots (boards, boats, buoys) passed via UBO.
pub const MAX_WATER_IMPACT_SLOTS: usize = 8;

/// Number of continuous cross-section samples in each 3D overhanging shorebreak barrel ribbon.
/// (`FRONT: 8, FACE: 24, UNDER: 14, TIP: 4, OUT: 14, BACK: 14, BF: 6` = `84`.)
pub const RIBBON_SECTION_SAMPLES: u32 = 84;

/// Number of along-crest samples extruded per curved wave line ribbon.
pub const RIBBON_ALONG_SAMPLES: u32 = 256;

/// Number of active Snell-refracted wave lines rendered simultaneously in the bay.
pub const ACTIVE_WAVE_LINES: usize = 6;

/// Default GPU capacity for 4D velocity-stretched Gaussian spindrift splats.
pub const DEFAULT_SPINDRIFT_CAPACITY: u32 = 12_288;

/// Default GPU capacity for coherent tearing spray-fan sheets along breaking lips.
pub const DEFAULT_SPRAY_SHEET_CAPACITY: u32 = 128;

/// Default bathymetry, Eikonal wavefront, and swash map square resolution.
pub const DEFAULT_SHOREBREAK_GRID_DIM: u32 = 256;

/// Default depth threshold (`m`) below which breaking whitewater churns golden-brown sand.
pub const SAND_CHURN_DEPTH_M: f32 = 0.95;

/// Default dry-water cutoff (`m`) for [`ShorebreakField::sample_water_at`].
pub const DRY_WATER_CUTOFF_M: f32 = 0.002;

/// Minimum cross-shore period (`s`) of incoming coastal wave lines along the shoaling bay.
pub const DEFAULT_WAVE_LINE_PERIOD_S: f32 = 4.6;

/// Base shore-arrival offset (`s`) at `t = 0` placing the hero shorebreak directly over the inner bar.
const DEFAULT_TAU_PHASE_BASE_S: f32 = 5.9;

/// Wave-zone classification matching physical surf anatomy and [`WAVE_RESPONSE_CARDS`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum WaveZone {
    #[default]
    Flats = 0,
    Shoulder = 1,
    Face = 2,
    Pocket = 3,
    Wall = 4,
    Ceiling = 5,
    Lip = 6,
    Curtain = 7,
    FoamBall = 8,
    Whitewater = 9,
}

impl WaveZone {
    /// Index into [`WAVE_RESPONSE_CARDS`].
    #[inline]
    #[must_use]
    pub const fn card_index(self) -> usize {
        self as usize
    }
}

/// Constitutive wave-zone response card for surf physics, board handling, FX, and acoustics.
///
/// Mirrors SupraSurfer's `WAVE_CARDS` (`src/perfect/WaveField.js`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveResponseCard {
    /// Canonical zone identifier (e.g., `"pocket"`, `"wall"`, `"ceiling"`, `"curtain"`).
    pub id: &'static str,
    /// Down-the-line wave drive acceleration in `m/s²` at full energy.
    pub push: f32,
    /// Upward buoyancy/suction lift factor.
    pub lift: f32,
    /// Hydrodynamic drag multiplier.
    pub drag: f32,
    /// Rail/hull bite grip multiplier.
    pub grip: f32,
    /// Turning edge-hold multiplier.
    pub edge_hold: f32,
    /// Tube adhesion/centering hold strength.
    pub hold: f32,
    /// Spray particle yield multiplier per `m/s`.
    pub spray: f32,
    /// Airborne spindrift mist yield multiplier.
    pub mist: f32,
    /// Coherent spray sheet fan yield multiplier.
    pub sheet: f32,
    /// Impact splash crown yield multiplier.
    pub crown: f32,
    /// Wake foam persistence multiplier.
    pub foam: f32,
    /// Dominant acoustic signature tag (`"slap"`, `"carve"`, `"roar"`, `"tube"`, `"lip"`,
    /// `"curtain"`, `"thunder"`, `"hiss"`).
    pub sound: &'static str,
}

/// Ten constitutive surf response cards indexed by [`WaveZone`].
pub const WAVE_RESPONSE_CARDS: [WaveResponseCard; 10] = [
    WaveResponseCard {
        id: "flats",
        push: 0.0,
        lift: 0.0,
        drag: 0.32,
        grip: 0.70,
        edge_hold: 0.50,
        hold: 0.0,
        spray: 0.25,
        mist: 0.0,
        sheet: 0.20,
        crown: 0.60,
        foam: 0.20,
        sound: "slap",
    },
    WaveResponseCard {
        id: "shoulder",
        push: 2.4,
        lift: 0.35,
        drag: 0.16,
        grip: 0.95,
        edge_hold: 0.85,
        hold: 0.0,
        spray: 0.70,
        mist: 0.10,
        sheet: 0.80,
        crown: 0.30,
        foam: 0.30,
        sound: "carve",
    },
    WaveResponseCard {
        id: "face",
        push: 4.2,
        lift: 0.60,
        drag: 0.12,
        grip: 1.00,
        edge_hold: 1.00,
        hold: 0.0,
        spray: 1.00,
        mist: 0.20,
        sheet: 1.00,
        crown: 0.20,
        foam: 0.35,
        sound: "carve",
    },
    WaveResponseCard {
        id: "pocket",
        push: 6.4,
        lift: 0.90,
        drag: 0.10,
        grip: 1.05,
        edge_hold: 1.10,
        hold: 0.30,
        spray: 1.20,
        mist: 0.50,
        sheet: 1.20,
        crown: 0.20,
        foam: 0.40,
        sound: "roar",
    },
    WaveResponseCard {
        id: "wall",
        push: 5.4,
        lift: 1.00,
        drag: 0.10,
        grip: 1.10,
        edge_hold: 1.15,
        hold: 1.00,
        spray: 0.90,
        mist: 0.80,
        sheet: 0.90,
        crown: 0.10,
        foam: 0.30,
        sound: "tube",
    },
    WaveResponseCard {
        id: "ceiling",
        push: 3.8,
        lift: 0.70,
        drag: 0.12,
        grip: 1.20,
        edge_hold: 1.05,
        hold: 1.30,
        spray: 0.80,
        mist: 1.00,
        sheet: 0.40,
        crown: 0.0,
        foam: 0.10,
        sound: "tube",
    },
    WaveResponseCard {
        id: "lip",
        push: 3.0,
        lift: 1.20,
        drag: 0.20,
        grip: 0.70,
        edge_hold: 0.60,
        hold: 0.0,
        spray: 1.60,
        mist: 1.40,
        sheet: 1.40,
        crown: 0.20,
        foam: 0.60,
        sound: "lip",
    },
    WaveResponseCard {
        id: "curtain",
        push: 0.0,
        lift: -1.0,
        drag: 1.20,
        grip: 0.10,
        edge_hold: 0.10,
        hold: 0.0,
        spray: 2.20,
        mist: 1.60,
        sheet: 0.50,
        crown: 1.00,
        foam: 0.90,
        sound: "curtain",
    },
    WaveResponseCard {
        id: "foamBall",
        push: -3.0,
        lift: 0.20,
        drag: 1.40,
        grip: 0.30,
        edge_hold: 0.25,
        hold: 0.0,
        spray: 1.80,
        mist: 1.30,
        sheet: 0.60,
        crown: 0.80,
        foam: 1.00,
        sound: "thunder",
    },
    WaveResponseCard {
        id: "whitewater",
        push: 1.6,
        lift: 0.40,
        drag: 0.70,
        grip: 0.45,
        edge_hold: 0.40,
        hold: 0.0,
        spray: 1.40,
        mist: 0.90,
        sheet: 0.50,
        crown: 0.70,
        foam: 1.00,
        sound: "hiss",
    },
];

/// Dynamic carving/wake interaction slot (e.g., surfer, boat hull, wader) fed via UBO.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WaterImpactSlot {
    /// `[world_x, world_z, radius_m, strength]` (`strength == 0` disables the slot).
    pub pos_radius_strength: [f32; 4],
    /// `[vel_x, vel_z, foam_boost, age_s]`
    pub vel_foam_age: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<WaterImpactSlot>() == 32);

/// Zero-readback GPU breaking-wave segment contract (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBreakerSegment {
    /// `[crest_x, crest_y, crest_z, wave_height_m]`
    pub crest_h: [f32; 4],
    /// `[dir_x, dir_z, seg_width_m, curl_phase]`
    /// (`curl_phase`: `0..0.25` shoaling, `0.25..0.85` hollow barrel, `>0.85` foam collapse).
    pub dir_meta: [f32; 4],
    /// `[depth_m, iribarren_xi, sediment_load, peel_progress]`
    pub hydro_meta: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuBreakerSegment>() == 48);

/// 48-byte GPU lip-segment layout identical to `crate::lip_extractor::GpuLipSegment` so
/// `FluidParticlesGpu` and `FluidSprayVolume` can bind shorebreak lips even when compiled with
/// `--no-default-features --features ocean`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShorebreakLipSegment {
    /// `[lip_x, lip_y, lip_z, q_flux (m^2/s)]`
    pub pos_q: [f32; 4],
    /// `[vx, vy, vz (m/s), impact_tau (s)]`
    pub vel_tau: [f32; 4],
    /// `[out_x, out_z (unit horizontal throw normal), seg_width_m, crest_depth_m]`
    pub outward_meta: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ShorebreakLipSegment>() == 48);

/// GPU-integrated 4D Gaussian spindrift splat (`64` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSpindriftSplat {
    /// `[origin_x, origin_y, origin_z, birth_time_s]`
    pub origin_birth: [f32; 4],
    /// `[vel_x, vel_y, vel_z, life_s]` (`life_s <= 0.0` marks an inactive slot).
    pub vel_life: [f32; 4],
    /// `[size_m, stretch_aspect, growth_rate, kind]` (`0 = MIST`, `1 = DROPS`, `2 = FOAM`).
    pub shape_kind: [f32; 4],
    /// `[opacity, gravity_m_s2, sediment_tint, seed]`
    pub opt_meta: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSpindriftSplat>() == 64);

/// Bathymetry and Eikonal wavefront sample at a world `(x, z)` location.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BathymetrySample {
    /// Seabed or dry-beach elevation in meters (`< sea_level_y` is submerged).
    pub bed_height_y: f32,
    /// Mean water depth `max(sea_level_y - bed_height_y, 0.0)` in meters.
    pub depth_m: f32,
    /// Signed horizontal distance to the curved shoreline (`> 0` seaward, `< 0` dry beach).
    pub shore_distance_m: f32,
    /// Approximate seabed slope magnitude `|∇bed_height|` (positive dimensionless tan).
    pub slope_tan: f32,
    /// Eikonal wavefront phase arrival time in seconds from the offshore boundary.
    pub arrival_phi_s: f32,
    /// Unit Snell-refracted wave propagation direction `[dx, dz]`.
    pub wave_dir_xz: [f32; 2],
    /// Green's-law + ray-convergence focusing amplitude multiplier.
    pub focusing_amp: f32,
}

/// Incoming swell wave train interacting with the curved bay and sandbars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShorebreakWaveTrain {
    /// Deep-water significant wave height contribution in meters.
    pub height_m: f32,
    /// Wave period in seconds.
    pub period_s: f32,
    /// Offshore approach angle in radians (`0` = travelling directly toward `+X`).
    pub approach_angle_rad: f32,
    /// Relative phase offset in radians.
    pub phase_offset_rad: f32,
    /// Relative set-envelope weight (`0..1`).
    pub set_weight: f32,
}

impl Default for ShorebreakWaveTrain {
    fn default() -> Self {
        Self {
            height_m: 2.35,
            period_s: 11.2,
            approach_angle_rad: 0.16,
            phase_offset_rad: 0.0,
            set_weight: 1.0,
        }
    }
}

/// Full configuration for the curved-bay shorebreak simulation and renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct ShorebreakConfig {
    /// Horizontal world origin `[min_x, min_z]` of the bathymetry/Eikonal/swash domain in meters.
    pub domain_origin_xz: [f32; 2],
    /// Horizontal world size `[size_x, size_z]` of the domain in meters.
    pub domain_size_xz: [f32; 2],
    /// Square grid resolution for bathymetry, Eikonal wavefront, and swash ping-pong textures.
    pub grid_dim: u32,
    /// Mean still-water sea-level elevation `Y` in meters.
    pub sea_level_y: f32,
    /// Offshore wind vector `[wx, wz]` in `m/s` blowing seaward off curling crests for spindrift.
    pub offshore_wind_xz: [f32; 2],
    /// Unit vector pointing toward the sun (warm golden-hour low sun on seaward `-X` side).
    pub sun_dir: [f32; 3],
    /// Linear HDR sun radiance color.
    pub sun_color: [f32; 3],
    /// Linear HDR ambient sky irradiance tint.
    pub sky_ambient: [f32; 3],
    /// Linear HDR sky zenith color.
    pub sky_zenith: [f32; 3],
    /// Linear HDR sky horizon haze color.
    pub sky_horizon: [f32; 3],
    /// Solonenko-Mobley Jerlov `1C` RGB transport attenuation `mu` (`1/m`).
    pub jerlov_mu: [f32; 3],
    /// Backlit crest subsurface scattering multiplier.
    pub sss_strength: f32,
    /// Cross-shore wave-line arrival spacing period in seconds.
    pub wave_line_period_s: f32,
    /// Base shore-arrival offset (`s`) at `t = 0.0`.
    pub tau_phase_base_s: f32,
    /// Suspended golden-sand sediment churn strength in shallow plunging breakers (`0..1.5`).
    pub sand_churn_strength: f32,
    /// Target color format for HDR rendering (`Rgba16Float` recommended).
    pub color_format: wgpu::TextureFormat,
    /// Target depth format (`Depth32Float`).
    pub depth_format: wgpu::TextureFormat,
    /// Number of Gaussian spindrift splats allocated on the GPU.
    pub spindrift_capacity: u32,
    /// Number of tearing spray-fan sheets allocated on the GPU.
    pub spray_sheet_capacity: u32,
    /// `3–4` interacting oceanic wave trains driving multi-line shoaling & set envelopes.
    pub wave_trains: Vec<ShorebreakWaveTrain>,
    /// Whether the default analytical curved emerald cove bathymetry is active (auto-set `false`
    /// when constructed via [`ShorebreakField::from_height_fn`]).
    pub use_cove_headland: bool,
    /// Number of Jacobi/Godunov Eikonal compute refinement sweeps dispatched per solver refresh.
    pub eikonal_gpu_sweeps: u32,
}

impl Default for ShorebreakConfig {
    fn default() -> Self {
        Self::curved_emerald_cove()
    }
}

impl ShorebreakConfig {
    /// Golden-hour sweeping tropical crescent cove preset matching Neptune's shorebreak concept art:
    /// curved sandy bay + distant misty headland, offshore reef, mid sandbar, inner steep
    /// shorebreak bar, 4 interacting wave trains, `~7 m/s` offshore wind for spindrift, and low
    /// warm sun shining seaward through emerald-jade barrels.
    #[must_use]
    pub fn curved_emerald_cove() -> Self {
        let sun = Vec3::new(-0.88, 0.118, -0.46).normalize();
        Self {
            domain_origin_xz: [-130.0, -120.0],
            domain_size_xz: [260.0, 240.0],
            grid_dim: DEFAULT_SHOREBREAK_GRID_DIM,
            sea_level_y: 0.0,
            offshore_wind_xz: [-7.2, 1.3],
            sun_dir: sun.to_array(),
            sun_color: [2.45, 1.48, 0.72],
            sky_ambient: [0.14, 0.21, 0.27],
            sky_zenith: [0.06, 0.20, 0.46],
            sky_horizon: [0.92, 0.56, 0.26],
            jerlov_mu: solonenko_mobley_jerlov_1c_mu(),
            sss_strength: 1.55,
            wave_line_period_s: DEFAULT_WAVE_LINE_PERIOD_S,
            tau_phase_base_s: DEFAULT_TAU_PHASE_BASE_S,
            sand_churn_strength: 1.0,
            color_format: wgpu::TextureFormat::Rgba16Float,
            depth_format: wgpu::TextureFormat::Depth32Float,
            spindrift_capacity: DEFAULT_SPINDRIFT_CAPACITY,
            spray_sheet_capacity: DEFAULT_SPRAY_SHEET_CAPACITY,
            wave_trains: vec![
                ShorebreakWaveTrain {
                    height_m: 2.35,
                    period_s: 11.4,
                    approach_angle_rad: 0.14,
                    phase_offset_rad: 0.0,
                    set_weight: 1.0,
                },
                ShorebreakWaveTrain {
                    height_m: 1.15,
                    period_s: 9.2,
                    approach_angle_rad: 0.24,
                    phase_offset_rad: 1.35,
                    set_weight: 0.55,
                },
                ShorebreakWaveTrain {
                    height_m: 0.75,
                    period_s: 14.0,
                    approach_angle_rad: -0.06,
                    phase_offset_rad: 2.6,
                    set_weight: 0.42,
                },
                ShorebreakWaveTrain {
                    height_m: 0.45,
                    period_s: 7.4,
                    approach_angle_rad: 0.30,
                    phase_offset_rad: 4.1,
                    set_weight: 0.28,
                },
            ],
            use_cove_headland: true,
            eikonal_gpu_sweeps: 8,
        }
    }

    /// Sanitized square grid resolution clamped to `[32, 512]`.
    #[inline]
    #[must_use]
    pub fn sanitized_grid_dim(&self) -> u32 {
        self.grid_dim.clamp(32, 512)
    }

    /// Cell size `[dx, dz]` in meters.
    #[inline]
    #[must_use]
    pub fn cell_size_xz(&self) -> [f32; 2] {
        let g = self.sanitized_grid_dim() as f32;
        [
            self.domain_size_xz[0].max(1.0) / g,
            self.domain_size_xz[1].max(1.0) / g,
        ]
    }
}

/// Camera descriptor passed to [`ShorebreakSceneRenderer`] each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShorebreakCamera {
    /// World camera position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Camera forward target `[x, y, z]` (kept for easy debug & shader orientation helpers).
    pub target: [f32; 3],
    /// Column-major `proj * view` matrix (`wgpu` NDC `z in [0, 1]`).
    pub view_proj: [[f32; 4]; 4],
    /// Inverse of `view_proj` for sky rays & scene-depth reconstruction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Column-major `view` matrix (for screen-space spindrift velocity stretch).
    pub view: [[f32; 4]; 4],
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Viewport aspect ratio (`width / height`).
    pub aspect: f32,
    /// Near clip plane in meters.
    pub near: f32,
    /// Far clip plane in meters.
    pub far: f32,
    /// Simulation time in seconds.
    pub time_secs: f32,
    /// Delta time in seconds for GPU swash & spindrift compute stepping.
    pub dt_secs: f32,
}

impl ShorebreakCamera {
    /// Construct a camera from world position, look-at target, FOV, aspect, and time.
    #[must_use]
    pub fn from_look_at(
        position: [f32; 3],
        target: [f32; 3],
        fov_y_deg: f32,
        aspect: f32,
        time_secs: f32,
        dt_secs: f32,
    ) -> Self {
        let pos = Vec3::from_array(position);
        let tgt = Vec3::from_array(target);
        let view = {
            #[allow(deprecated)]
            {
                Mat4::look_at_rh(pos, tgt, Vec3::Y)
            }
        };
        let near = 0.15;
        let far = 900.0;
        let proj = {
            #[allow(deprecated)]
            {
                Mat4::perspective_rh(fov_y_deg.to_radians(), aspect.max(0.05), near, far)
            }
        };
        let vp = proj * view;
        Self {
            position,
            target,
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            fov_y_deg,
            aspect: aspect.max(0.05),
            near,
            far,
            time_secs,
            dt_secs,
        }
    }

    /// Construct from precomputed `view` and `proj` matrices.
    #[must_use]
    pub fn new(position: [f32; 3], view: Mat4, proj: Mat4, time_secs: f32, dt_secs: f32) -> Self {
        let vp = proj * view;
        let inv_v = view.inverse();
        let fwd = (inv_v.transform_vector3(-Vec3::Z)).normalize_or_zero();
        let tgt = Vec3::from_array(position) + fwd * 25.0;
        Self {
            position,
            target: tgt.to_array(),
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            fov_y_deg: 44.0,
            aspect: 16.0 / 9.0,
            near: 0.15,
            far: 900.0,
            time_secs,
            dt_secs,
        }
    }

    /// Signature beach-elevation golden-hour cove framing matching `neptune_shorebreak_hero_concept`.
    #[must_use]
    pub fn hero_cove(aspect: f32, time_secs: f32) -> Self {
        Self::from_look_at(
            [29.5, 5.8, 43.0],
            [-7.5, 1.5, -28.0],
            42.0,
            aspect,
            time_secs,
            1.0 / 60.0,
        )
    }

    /// Low-angle 3/4 side-profile shorebreak barrel anatomy view positioned just outside the
    /// open barrel mouth, looking obliquely into the curling emerald-jade tunnel with shallow
    /// golden sand caustics, boiling sand-churned impact roller, and wet swash beach beyond.
    #[must_use]
    pub fn barrel_anatomy(aspect: f32, time_secs: f32) -> Self {
        let cfg = ShorebreakConfig::curved_emerald_cove();
        let z_cam = 5.8;
        let z_tgt = -12.0;
        let u_cam = wave_line_u_at_cpu(0, z_cam, time_secs, &cfg);
        let u_tgt = wave_line_u_at_cpu(0, z_tgt, time_secs, &cfg);
        let x_cam = cove_shore_x_cpu(z_cam) - u_cam + 2.05;
        let x_tgt = cove_shore_x_cpu(z_tgt) - u_tgt + 0.15;
        Self::from_look_at(
            [x_cam, 0.88, z_cam],
            [x_tgt, 0.88, z_tgt],
            58.0,
            aspect,
            time_secs,
            1.0 / 60.0,
        )
    }
}

/// Output of [`ShorebreakField::query_shorebreak_tube`] for riders, cameras, and physics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TubeQueryResult {
    /// Rideable wave floor / face elevation `Y` at `world_xz` in meters.
    pub floor_y: f32,
    /// Height `Y` of the overhanging lip underside directly above `world_xz` (`99.0` if open sky).
    pub ceiling_y: f32,
    /// Clearance in meters between query `y` and `ceiling_y`.
    pub ceiling_gap: f32,
    /// Local lip thickness in meters (`0.0` outside overhang).
    pub lip_thickness: f32,
    /// Sky occlusion factor `0..1` beneath the pitching lip.
    pub cover: f32,
    /// Normalized depth inside the barrel (`0` = open mouth, `1` = foam ball).
    pub depth_in_tube: f32,
    /// True when `y` lies inside the dry air pocket between `floor_y` and `ceiling_y`.
    pub is_inside_air_pocket: bool,
    /// Oriented 3D unit normal of the nearest barrel surface (points DOWNWARD on the inner roof!).
    pub normal: [f32; 3],
    /// Dominant surf anatomy zone.
    pub wave_zone: WaveZone,
    /// Constitutive response card corresponding to `wave_zone`.
    pub response_card: &'static WaveResponseCard,
    /// Local wave height in meters.
    pub wave_height_m: f32,
    /// Local depth in meters at the queried point.
    pub depth_m: f32,
    /// Local breaking sediment load `0..1` (high when plunging over shallow sand).
    pub sediment_load: f32,
}

/// Unified coastal water sample matching Foreplay / Oxide `WorldQuery::water` consumers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoastalWaterSample {
    /// World water-surface height `Y` in meters (still water + shoaling waves + swash run-up).
    pub surface_height: f32,
    /// Water column depth `surface_height - bed_height_y` in meters (`> 0.002`).
    pub depth: f32,
    /// Unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Horizontal depth-averaged surface flow velocity `[vx, vz]` in `m/s`.
    pub flow_xz: [f32; 2],
    /// Whitewater foam density in `[0, 1]`.
    pub foam: f32,
    /// Breaking/plunging intensity in `[0, 1]`.
    pub breaking_intensity: f32,
    /// Sand/surface wetness in `[0, 1]` (includes hysteretic swash pore wetness).
    pub wetness: f32,
}

/// Hydrodynamic breaker-type classification from the surf similarity (Irribarren) number
/// `xi = tan(beta) / sqrt(H_0 / L_0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BreakerTypeKind {
    /// `xi < 0.5` — gentle beach slope producing softer lip overhang and a broad foamy apron.
    Spilling,
    /// `0.5 <= xi < 3.3` — steep reef/sandbar slope throwing hollow curling emerald barrels.
    Plunging,
    /// `xi >= 3.3` — very steep shoreface surging directly up the beach with minimal pitch-out.
    Surging,
}

/// Morphing profile derived from the surf similarity (Irribarren) number `xi`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IrribarrenProfile {
    /// Dimensionless surf similarity parameter `xi = tan(beta) / sqrt(H_0 / L_0)`.
    pub xi: f32,
    /// Discrete hydrodynamic breaker regime.
    pub kind: BreakerTypeKind,
    /// Smooth multiplier controlling ballistic lip pitch-out overhang (`0.15..1.25`).
    pub lip_overhang_scale: f32,
    /// Normalized tube hollowness factor (`0..1`, peaking across `xi ~ 1.2..2.2`).
    pub tube_hollowness: f32,
    /// Normalized spilling whitewater apron coverage (`0..1`, highest for spilling breakers).
    pub foam_apron_ratio: f32,
}

/// Classify a coastal breaker from seabed slope `tan(beta)`, deep-water wave height `H_0` (`m`),
/// and deep-water wavelength `L_0` (`m`), computing C¹-smooth barrel morphing weights.
#[must_use]
pub fn classify_irribarren_breaker(
    bed_slope_tan_beta: f32,
    wave_height_m: f32,
    deep_wavelength_m: f32,
) -> IrribarrenProfile {
    let slope = if bed_slope_tan_beta.is_finite() {
        bed_slope_tan_beta.max(0.0)
    } else {
        0.0
    };
    let h0 = if wave_height_m.is_finite() {
        wave_height_m.max(0.01)
    } else {
        0.01
    };
    let l0 = if deep_wavelength_m.is_finite() {
        deep_wavelength_m.max(0.5)
    } else {
        0.5
    };
    let steepness = (h0 / l0).sqrt().max(1e-4);
    let xi = (slope / steepness).clamp(0.0, 12.0);

    let kind = if xi < 0.5 {
        BreakerTypeKind::Spilling
    } else if xi < 3.3 {
        BreakerTypeKind::Plunging
    } else {
        BreakerTypeKind::Surging
    };

    let (lip_overhang_scale, tube_hollowness, foam_apron_ratio) = if xi < 0.5 {
        let t = smoothstep(0.0, 0.5, xi);
        (lerp(0.35, 0.55, t), lerp(0.05, 0.22, t), lerp(1.0, 0.75, t))
    } else if xi < 1.7 {
        let t = smoothstep(0.5, 1.7, xi);
        (lerp(0.55, 1.22, t), lerp(0.22, 0.96, t), lerp(0.75, 0.28, t))
    } else if xi < 3.3 {
        let t = smoothstep(1.7, 3.3, xi);
        (lerp(1.22, 0.35, t), lerp(0.96, 0.14, t), lerp(0.28, 0.42, t))
    } else {
        let t = smoothstep(3.3, 6.0, xi);
        (lerp(0.35, 0.15, t), lerp(0.14, 0.03, t), lerp(0.42, 0.25, t))
    };

    IrribarrenProfile {
        xi,
        kind,
        lip_overhang_scale,
        tube_hollowness,
        foam_apron_ratio,
    }
}

/// Live directional swell coupling parameters bridged from [`IfftOceanConfig`] into
/// [`ShorebreakField`] via linear deep-water dispersion (`L_0 = g * T_p^2 / (2*pi)`) and
/// JONSWAP / Pierson-Moskowitz scaling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShorebreakSwellCoupling {
    /// Deep-water significant wave height `H_s` in meters.
    pub significant_height_m: f32,
    /// Peak spectral wave period `T_p` in seconds.
    pub peak_period_s: f32,
    /// Unit horizontal swell propagation direction `[dx, dz]` on the XZ plane.
    pub swell_dir_xz: [f32; 2],
    /// Horizontal wind vector `[wx, wz]` in `m/s`.
    pub wind_xz: [f32; 2],
    /// Deep-water wavelength `L_0 = g * T_p^2 / (2 * pi)` in meters.
    pub deep_wavelength_m: f32,
    /// Deep-water wave steepness `H_0 / L_0` (dimensionless).
    pub steepness_h0_l0: f32,
}

impl Default for ShorebreakSwellCoupling {
    fn default() -> Self {
        Self::from_ocean_config(&IfftOceanConfig::default())
    }
}

impl ShorebreakSwellCoupling {
    /// Compute directional swell coupling parameters directly from a 3-cascade JONSWAP/Hasselmann
    /// [`IfftOceanConfig`].
    #[must_use]
    pub fn from_ocean_config(cfg: &IfftOceanConfig) -> Self {
        let g = if cfg.gravity.is_finite() {
            cfg.gravity.max(0.1)
        } else {
            SHOREBREAK_GRAVITY
        };
        let u10 = if cfg.wind_speed_mps.is_finite() {
            cfg.wind_speed_mps.max(0.5)
        } else {
            14.0
        };
        let fetch_m = if cfg.fetch_km.is_finite() {
            (cfg.fetch_km * 1000.0).max(100.0)
        } else {
            120_000.0
        };
        let swell = if cfg.swell_factor.is_finite() {
            cfg.swell_factor.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let gamma = if cfg.jonswap_gamma.is_finite() {
            cfg.jonswap_gamma.clamp(1.0, 7.0)
        } else {
            3.3
        };
        let amp_scale = if cfg.cascades[0].amplitude_scale.is_finite() {
            cfg.cascades[0].amplitude_scale.max(0.05)
        } else {
            1.0
        };
        let dir_rad = if cfg.wind_dir_rad.is_finite() {
            cfg.wind_dir_rad
        } else {
            0.0
        };

        // JONSWAP fetch-limited peak frequency bounded by Pierson-Moskowitz fully-developed sea,
        // elongated by Hasselmann directional groundswell factor.
        let omega_p_jonswap = jonswap_peak_omega(u10, fetch_m, g);
        let omega_p_pm = 0.877 * g / u10;
        let omega_p = omega_p_jonswap.max(omega_p_pm * 0.85) / (1.0 + 0.45 * swell);
        let peak_period_s = (2.0 * PI / omega_p.max(0.1)).clamp(3.0, 22.0);

        // JONSWAP fetch-limited significant wave height capped by Pierson-Moskowitz saturation.
        let hs_jonswap = 0.0016 * u10 * (fetch_m / g).sqrt();
        let hs_pm = 0.22 * (u10 * u10) / g;
        let gamma_gain = (1.0 + 0.06 * (gamma - 3.3)).clamp(0.85, 1.22);
        let swell_gain = 0.88 + 0.34 * swell;
        // Follow the ocean's wave height setting relative to its default, so surf from a
        // scene that raises (or lowers) the IFFT waves grows (or shrinks) with them.
        let height_gain = if cfg.wave_height_scale.is_finite() {
            (cfg.wave_height_scale / IFFT_DEFAULT_WAVE_HEIGHT_SCALE).max(0.0)
        } else {
            1.0
        };
        let significant_height_m =
            (hs_jonswap.min(hs_pm) * gamma_gain * swell_gain * amp_scale * height_gain)
                .clamp(0.25, 12.0);

        // Exact linear deep-water dispersion relation: L_0 = g * T_p^2 / (2 * pi).
        let deep_wavelength_m = (g * peak_period_s * peak_period_s / (2.0 * PI)).max(1.0);
        let steepness_h0_l0 = (significant_height_m / deep_wavelength_m).clamp(0.001, 0.142);

        let swell_dir_xz = [dir_rad.cos(), dir_rad.sin()];
        let wind_xz = [u10 * swell_dir_xz[0], u10 * swell_dir_xz[1]];

        Self {
            significant_height_m,
            peak_period_s,
            swell_dir_xz,
            wind_xz,
            deep_wavelength_m,
            steepness_h0_l0,
        }
    }

    /// Derive a baseline coupling descriptor from an existing [`ShorebreakConfig`].
    #[must_use]
    fn from_shorebreak_config(cfg: &ShorebreakConfig) -> Self {
        let primary = cfg.wave_trains.first().copied().unwrap_or_default();
        let h0 = primary.height_m.max(0.25);
        let tp = primary.period_s.clamp(3.0, 22.0);
        let l0 = (SHOREBREAK_GRAVITY * tp * tp / (2.0 * PI)).max(1.0);
        let dir = [
            primary.approach_angle_rad.cos(),
            primary.approach_angle_rad.sin(),
        ];
        Self {
            significant_height_m: h0,
            peak_period_s: tp,
            swell_dir_xz: dir,
            wind_xz: cfg.offshore_wind_xz,
            deep_wavelength_m: l0,
            steepness_h0_l0: (h0 / l0).clamp(0.001, 0.142),
        }
    }
}

/// Parameters describing one cross-shore wave line at alongshore coordinate `z`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct WaveLineState {
    line_index: usize,
    tau_s: f32,
    u_crest_m: f32,
    x_crest: f32,
    z_world: f32,
    n_shore_xz: [f32; 2],
    t_along_xz: [f32; 2],
    depth_m: f32,
    slope_tan: f32,
    height_m: f32,
    stand: f32,
    peel_age_s: f32,
    pitched: bool,
    vz_jet: f32,
    vy_jet: f32,
    t_land: f32,
    tj: f32,
    land_l: f32,
    thick_root: f32,
    thick_tip: f32,
    collapse_c: f32,
    iribarren: f32,
    spill: f32,
    sediment: f32,
    zt_face: f32,
    q_face: f32,
    back_len: f32,
    celerity: f32,
    active_ribbon: f32,
}

/// Packed GPU uniform block shared across terrain, ocean, barrel ribbon, curtain, roller, and
/// spindrift passes (`608` bytes, strictly 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct ShorebreakGpuUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, time_s]`
    cam_time: [f32; 4],
    /// `[sun_x, sun_y, sun_z, dt_s]`
    sun_dt: [f32; 4],
    /// `[sun_r, sun_g, sun_b, sss_strength]`
    sun_color_sss: [f32; 4],
    /// `[amb_r, amb_g, amb_b, sea_level_y]`
    ambient_sea: [f32; 4],
    /// `[zen_r, zen_g, zen_b, wave_line_period_s]`
    sky_zenith_period: [f32; 4],
    /// `[hor_r, hor_g, hor_b, tau_phase_base_s]`
    sky_horizon_tau: [f32; 4],
    /// `[mu_r, mu_g, mu_b, sand_churn_strength]`
    jerlov_churn: [f32; 4],
    /// `[origin_x, origin_z, size_x, size_z]`
    domain_rect: [f32; 4],
    /// `[wind_x, wind_z, grid_dim, use_cove_headland]`
    wind_grid: [f32; 4],
    /// `[viewport_w, viewport_h, near, far]`
    viewport_planes: [f32; 4],
    /// 8 dynamic carving/wake interaction slots (`256` bytes).
    impacts: [WaterImpactSlot; MAX_WATER_IMPACT_SLOTS],
}

const _: () = assert!(std::mem::size_of::<ShorebreakGpuUniforms>() == 608);

// ============================================================================
// Pure-Rust CPU Helpers (Bit-identical math mirrored in SHOREBREAK_COMMON_WGSL)
// ============================================================================

#[inline]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp01((x - edge0) / denom);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Exact IEEE-754 `f32` -> binary16 half-float bits for `Rgba16Float` GPU uploads.
#[inline]
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - half_exp);
        let rounded = (shifted + 0x0000_1000) >> 13;
        return sign | (rounded as u16);
    }
    let rounded_mant = mant + 0x0000_1000;
    if (rounded_mant & 0x0080_0000) != 0 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// Pack four `f32` values into `[u16; 4]` for `Rgba16Float` texture seeding.
#[inline]
fn pack_rgba16f(rgba: [f32; 4]) -> [u16; 4] {
    [
        f32_to_f16_bits(rgba[0]),
        f32_to_f16_bits(rgba[1]),
        f32_to_f16_bits(rgba[2]),
        f32_to_f16_bits(rgba[3]),
    ]
}

/// Sweeping curved tropical crescent shoreline `x_shore(z)` in meters (`-X` sea, `+X` beach).
#[inline]
fn cove_shore_x_cpu(z: f32) -> f32 {
    let zn = (z / 80.0).clamp(-1.6, 1.6);
    18.0 + 13.0 * zn.sin() - 28.0 * smoothstep(-20.0, -115.0, z)
}

/// Derivative `dx_shore / dz` for exact local shoreward normals.
#[inline]
fn cove_shore_dx_dz_cpu(z: f32) -> f32 {
    let e = 0.25;
    (cove_shore_x_cpu(z + e) - cove_shore_x_cpu(z - e)) / (2.0 * e)
}

/// Alongshore sandbar/reef offset so waves form natural peeling peaks down the cove.
#[inline]
fn cove_bar_shift_cpu(z: f32) -> f32 {
    3.8 * (z * 0.042 + 0.55).sin() + 1.9 * (z * 0.075 - 0.3).cos()
}

/// Per-row precomputed `z`-only terms for [`cove_bed_height_cpu`].
#[derive(Clone, Copy)]
struct CoveRowTerms {
    x_sh: f32,
    cusp_z: f32,
    dunes_z: f32,
    headland_z: f32,
    footprint_z_ok: bool,
    z_sin_09: f32,
    bar_s: f32,
    toe_z: f32,
}

impl CoveRowTerms {
    #[inline]
    fn new(z: f32) -> Self {
        Self {
            x_sh: cove_shore_x_cpu(z),
            cusp_z: 0.75 * (z * 0.145 + 0.4).sin(),
            dunes_z: 0.55 * (0.65 + 0.35 * (z * 0.09).sin()) * smoothstep(18.0, -55.0, z),
            headland_z: 8.4 * smoothstep(-58.0, -108.0, z),
            footprint_z_ok: (-26.0..38.0).contains(&z),
            z_sin_09: z * 0.9,
            bar_s: cove_bar_shift_cpu(z),
            toe_z: 1.9 * smoothstep(-82.0, -116.0, z),
        }
    }
}

/// Bathymetry & beach terrain height using precomputed row terms for `z`.
#[inline]
fn cove_bed_height_with_row(x: f32, z: f32, row: CoveRowTerms) -> f32 {
    let u = row.x_sh - x; // > 0 seaward, < 0 dry beach
    let cusp = row.cusp_z * (-u * u * 0.015).exp();
    let u_eff = u + cusp;

    if u_eff <= 0.0 {
        let inland = -u_eff;
        // Flat gentle golden beach rising modestly inland; distant headland rises ONLY at z < -62!
        let beach = (inland * 0.068).min(1.65)
            + 0.02 * (inland * 0.19).sin() * smoothstep(3.0, 14.0, inland);
        let dunes = row.dunes_z * smoothstep(14.0, 36.0, inland);
        let ridge = if row.headland_z > 0.0 {
            let headland_mask = smoothstep(1.0, 20.0, inland);
            if headland_mask > 0.0 {
                let crag = 0.22 * (x * 0.21 - z * 0.17).sin() * (z * 0.27 + x * 0.14).cos()
                    + 0.11 * (x * 0.43 + z * 0.37).sin();
                row.headland_z
                    * headland_mask
                    * (0.64
                        + 0.30 * (x * 0.07 + z * 0.055).sin() * (z * 0.08 - x * 0.05).cos()
                        + crag)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let footprint_dimple = if row.footprint_z_ok && (3.2..16.0).contains(&inland) {
            let p = (row.z_sin_09 + (inland * 0.65).sin()).sin() * (inland * 1.4).cos();
            -0.018 * smoothstep(0.75, 0.98, p)
        } else {
            0.0
        };
        return (beach + dunes + ridge + footprint_dimple).min(13.5);
    }

    // Seaward profile: shallow sandy apron -> steep inner shorebreak bar -> mid bar -> outer reef -> slope.
    let base_slope = -0.072 * u_eff - 0.00058 * u_eff * u_eff;
    let d_inner = (u_eff - (14.8 + row.bar_s * 0.45)) * (1.0 / 4.8);
    let d_trough = (u_eff - (22.5 + row.bar_s * 0.45)) * (1.0 / 4.6);
    let d_mid = (u_eff - (32.5 + row.bar_s * 0.72)) * (1.0 / 6.8);
    let d_outer = (u_eff - (54.5 + row.bar_s * 0.95)) * (1.0 / 9.2);
    let inner_bar = 0.48 * (-d_inner * d_inner).exp();
    let inner_trough = -0.34 * (-d_trough * d_trough).exp();
    let mid_bar = 0.88 * (-d_mid * d_mid).exp();
    let outer_reef = 1.15 * (-d_outer * d_outer).exp();
    let micro_ripple = 0.025 * (u_eff * 2.1 + z * 0.45).sin() * smoothstep(28.0, 4.0, u_eff);
    let bed = base_slope + inner_bar + inner_trough + mid_bar + outer_reef + micro_ripple;

    // Distant headland rocky toe dipping into sea around z < -92.
    let toe = if row.toe_z > 0.0 {
        row.toe_z * smoothstep(26.0, 2.0, u_eff)
    } else {
        0.0
    };
    (bed + toe).min(-0.02)
}

/// Bathymetry & beach terrain height for the default curved emerald tropical cove.
#[inline]
fn cove_bed_height_cpu(x: f32, z: f32) -> f32 {
    cove_bed_height_with_row(x, z, CoveRowTerms::new(z))
}

/// Build the default curved-cove bathymetry grid hoisting `z`-only trig/smoothsteps per row.
fn build_cove_bed_grid(grid_dim: u32, cfg: &ShorebreakConfig) -> Vec<f32> {
    let g = grid_dim as usize;
    let [dx, dz] = cfg.cell_size_xz();
    let ox = cfg.domain_origin_xz[0];
    let oz = cfg.domain_origin_xz[1];
    let mut bed_heights = Vec::with_capacity(g * g);
    for j in 0..g {
        let z = oz + (j as f32 + 0.5) * dz;
        let row = CoveRowTerms::new(z);
        for i in 0..g {
            let x = ox + (i as f32 + 0.5) * dx;
            bed_heights.push(cove_bed_height_with_row(x, z, row));
        }
    }
    bed_heights
}

#[inline]
fn dispersive_celerity_with_k0(depth_m: f32, k0: f32, g_over_k0: f32) -> f32 {
    let d = depth_m.max(0.12);
    let kd = (k0 * d).clamp(1e-4, 20.0);
    (g_over_k0 * kd.tanh()).sqrt().max(0.4)
}

/// Finite-depth dispersive shallow-water celerity `c(d) = sqrt((g/k0) * tanh(k0 * max(d, 0.12)))`.
#[inline]
pub fn dispersive_celerity(depth_m: f32, period_s: f32) -> f32 {
    let omega = (2.0 * PI) / period_s.max(2.0);
    let k0 = (omega * omega) / SHOREBREAK_GRAVITY;
    dispersive_celerity_with_k0(depth_m, k0, SHOREBREAK_GRAVITY / k0)
}

/// Closed-form shoaling cross-shore coordinate `u(tau)` matching `du/dtau = sqrt(g * (0.32 + 0.048 * u))`.
#[inline]
fn shoal_u_of_tau(tau_s: f32) -> f32 {
    let t = tau_s.max(0.0);
    0.118 * t * t + 1.77 * t
}

/// Local wave speed `du/dtau` at travel time `tau_s`.
#[inline]
fn shoal_celerity_of_tau(tau_s: f32) -> f32 {
    0.236 * tau_s.max(0.0) + 1.77
}

/// Cross-shore wave-line position `u` (distance seaward from `x_shore(z)`) including gentle
/// offshore Snell oblique bend.
#[inline]
fn wave_line_u_at_cpu(line_idx: usize, z: f32, time_s: f32, cfg: &ShorebreakConfig) -> f32 {
    let period = cfg.wave_line_period_s.max(2.0);
    let tau_wrap = (cfg.tau_phase_base_s + (line_idx as f32) * period - time_s)
        .rem_euclid(period * (ACTIVE_WAVE_LINES as f32));
    let u_base = shoal_u_of_tau(tau_wrap);
    let snell_bend = (u_base - 12.0).max(0.0) * 0.0022 * (z - 10.0);
    (u_base + snell_bend).max(0.0)
}

/// Surf similarity (Iribarren) number `xi = slope / sqrt(H / L0)`.
#[inline]
fn iribarren_number(slope_tan: f32, height_m: f32, period_s: f32) -> f32 {
    let l0 = SHOREBREAK_GRAVITY * period_s * period_s / (2.0 * PI);
    let steepness = (height_m.max(0.05) / l0.max(1.0)).sqrt();
    (slope_tan.max(0.015) / steepness.max(0.02)).clamp(0.15, 3.5)
}

/// Lightweight crest position and shoreward normal X used to select the nearest wave line
/// without evaluating bathymetry, Iribarren classification, or ballistic jet geometry.
#[inline]
fn wave_line_crest_and_nx(
    line_idx: usize,
    z: f32,
    time_s: f32,
    period: f32,
    total_p: f32,
    tau_base: f32,
    x_sh: f32,
    dx_dz_shore: f32,
) -> (f32, f32, f32, f32, f32) {
    let tau_s = (tau_base + (line_idx as f32) * period - time_s).rem_euclid(total_p);
    let u_base = shoal_u_of_tau(tau_s);
    let excess = (u_base - 12.0).max(0.0);
    let snell_bend = excess * 0.0022 * (z - 10.0);
    let u_crest = (u_base + snell_bend).max(0.0);
    let x_crest = x_sh - u_crest;
    let dx_dz = dx_dz_shore - excess * 0.0022;
    let inv_t_len = 1.0 / (dx_dz * dx_dz + 1.0).sqrt().max(1e-4);
    (tau_s, u_crest, x_crest, dx_dz, inv_t_len)
}

/// Evaluate complete parametric breaking-wave column state for a wave line at alongshore `z`.
fn eval_wave_line_cpu(
    line_idx: usize,
    z: f32,
    time_s: f32,
    cfg: &ShorebreakConfig,
) -> WaveLineState {
    let period = cfg.wave_line_period_s.max(2.0);
    let total_p = period * (ACTIVE_WAVE_LINES as f32);
    let x_sh = cove_shore_x_cpu(z);
    let dx_dz_shore = cove_shore_dx_dz_cpu(z);
    let (tau_s, u_crest, x_crest, dx_dz, inv_t_len) = wave_line_crest_and_nx(
        line_idx,
        z,
        time_s,
        period,
        total_p,
        cfg.tau_phase_base_s,
        x_sh,
        dx_dz_shore,
    );

    // Local curved shoreline tangent & shoreward normal.
    let t_along = [dx_dz * inv_t_len, inv_t_len];
    let n_shore = [inv_t_len, -dx_dz * inv_t_len];

    let bed_y = cove_bed_height_cpu(x_crest, z);
    let depth_m = (cfg.sea_level_y - bed_y).max(0.18);
    let bed_in = cove_bed_height_cpu(x_crest + n_shore[0] * 1.6, z + n_shore[1] * 1.6);
    let bed_out = cove_bed_height_cpu(x_crest - n_shore[0] * 1.6, z - n_shore[1] * 1.6);
    let slope_tan = ((bed_in - bed_out) / 3.2).max(0.025);

    let dominant_period = cfg.wave_trains.first().map_or(11.2, |w| w.period_s);
    let h_deep = cfg
        .wave_trains
        .first()
        .map_or(2.35, |w| w.height_m * w.set_weight);
    // Natural peeling peak envelope along the crescent bay so hero shots show shoulder + barrel + roller!
    let along_env = 0.72
        + 0.28 * ((z - 2.0) * 0.055 + (line_idx as f32) * 1.15).cos()
        + 0.14 * ((z + 18.0) * 0.092 - time_s * 0.22 + (line_idx as f32) * 0.8).sin();
    let shoal_gain = (1.15 - 0.004 * u_crest).clamp(0.65, 1.32);
    let bay_taper = smoothstep(-105.0, -58.0, z) * smoothstep(82.0, 42.0, z);
    let h_raw = h_deep * shoal_gain * along_env.clamp(0.45, 1.25) * bay_taper;

    // Depth-limited breaking envelope: inner steep bar keeps thick heroic shorebreak barrels!
    let depth_cap = (depth_m * 1.45 + 0.85).max(0.45);
    let height_m = h_raw.min(depth_cap).max(0.18);

    // Alongshore peel timing: south-to-north peeling across each curved sandbar.
    let peel_center_z = -4.0 + 9.0 * ((line_idx as f32) * 1.15).sin();
    let zone_inner = smoothstep(23.0, 12.5, u_crest) * smoothstep(2.2, 6.2, u_crest);
    let zone_mid = smoothstep(46.0, 29.5, u_crest) * smoothstep(18.0, 25.0, u_crest);
    let zone_outer = smoothstep(69.0, 50.0, u_crest) * smoothstep(38.0, 46.5, u_crest);
    let break_boost = (zone_inner * 1.15 + zone_mid * 0.82 + zone_outer * 0.56).clamp(0.0, 1.15);

    // Peel age >= 0 inside the hollow barreling window; peels open toward foreground (+Z)
    // so the glowing open barrel mouth faces BOTH the beach hero camera and barrel_anatomy!
    let z_rel = z - peel_center_z;
    let peel_age_s = if zone_inner > 0.2 {
        0.58 - z_rel * 0.024 + 0.08 * (time_s * 0.8).sin()
    } else if zone_mid > 0.2 {
        0.44 - z_rel * 0.020
    } else {
        0.18 * zone_outer - (z_rel - 8.0) * 0.015
    };

    let stand = (break_boost * 0.85 + smoothstep(-0.6, 0.05, peel_age_s) * 0.72).clamp(0.0, 1.0);
    let pitched = peel_age_s >= 0.0 && break_boost > 0.28 && bay_taper > 0.15;

    // Effective beach/bar slope blends real slope with inner shorebreak steepening for dramatic tubes.
    let eff_slope = (slope_tan + zone_inner * 0.095 + zone_mid * 0.04).clamp(0.03, 0.28);
    let xi = iribarren_number(eff_slope, height_m, dominant_period);
    let spill = smoothstep(1.15, 0.58, xi) * (1.0 - zone_inner * 0.75);
    let lip_mul = lerp(1.08, 0.74, spill) * (0.72 + 0.36 * stand);

    // BreakerWave ballistic jet projection (area-conserving thinning).
    let wob = 1.0 + 0.06 * (z * 0.21 + (line_idx as f32) * 1.7).sin();
    let vz_jet = lip_mul * 0.62 * (SHOREBREAK_GRAVITY * height_m).sqrt() * wob;
    let vy_jet = 0.48 * lip_mul;
    let t_land = ((vy_jet
        + (vy_jet * vy_jet + 2.0 * SHOREBREAK_GRAVITY * (height_m - 0.18).max(0.1)).sqrt())
        / SHOREBREAK_GRAVITY)
        * (1.0 - 0.58 * spill);
    let land_l = vz_jet * t_land;
    let feather = 0.09 * smoothstep(0.6, 1.0, stand);
    let tj = if pitched {
        (peel_age_s * 0.88 + feather).min(t_land).max(0.04)
    } else {
        feather.max(0.03)
    };

    let tip_l = vz_jet * tj;
    let tip_y = height_m + vy_jet * tj - 0.5 * SHOREBREAK_GRAVITY * tj * tj;
    let jet_len = tip_l.hypot(height_m - tip_y) + 0.25;
    let area = 0.078 * height_m * height_m * (0.68 + 0.52 * lip_mul);
    let mean_t = area / jet_len.max(0.24 * height_m);
    let thick_root = (0.26 * height_m).min(1.45 * mean_t)
        * if pitched {
            1.0
        } else {
            smoothstep(0.45, 1.0, stand)
        };
    let thick_tip = (0.11 * height_m).min(0.48 * mean_t).max(0.06);

    let collapse_c = if pitched {
        smoothstep(t_land + 0.48, t_land + 1.55, peel_age_s)
    } else if u_crest < 7.0 {
        smoothstep(7.0, 2.5, u_crest)
    } else {
        0.0
    };

    // High sediment load where shallow plunging lips churn sunlit golden sand (depth < 0.95 m).
    let sediment =
        smoothstep(SAND_CHURN_DEPTH_M + 0.35, 0.28, depth_m) * (0.45 + 0.55 * break_boost);

    let zt_face = height_m * (2.5 - 1.65 * stand);
    let q_face = 1.25 + 1.15 * stand;
    let back_len = height_m * (2.45 + 0.75 * (1.0 - stand));
    let active_ribbon = smoothstep(5.2, 8.8, u_crest) * smoothstep(74.0, 56.0, u_crest) * bay_taper;

    WaveLineState {
        line_index: line_idx,
        tau_s,
        u_crest_m: u_crest,
        x_crest,
        z_world: z,
        n_shore_xz: n_shore,
        t_along_xz: t_along,
        depth_m,
        slope_tan: eff_slope,
        height_m,
        stand,
        peel_age_s,
        pitched,
        vz_jet,
        vy_jet,
        t_land,
        tj,
        land_l,
        thick_root,
        thick_tip,
        collapse_c,
        iribarren: xi,
        spill,
        sediment,
        zt_face,
        q_face,
        back_len,
        celerity: shoal_celerity_of_tau(tau_s),
        active_ribbon,
    }
}

/// CPU Godunov Fast-Sweeping Eikonal solver seeding `Rgba16Float` `[arrival_phi_s, dir_x, dir_z, amp_A]`.
fn solve_eikonal_cpu(
    bed_heights: &[f32],
    grid_dim: u32,
    cfg: &ShorebreakConfig,
) -> (Vec<f32>, Vec<f32>, Vec<[f32; 2]>, Vec<f32>) {
    let g = grid_dim as usize;
    let n = g * g;
    let [dx, dz] = cfg.cell_size_xz();
    let h_avg = 0.5 * (dx + dz);
    let period = cfg.wave_trains.first().map_or(11.2, |w| w.period_s);
    let angle = cfg
        .wave_trains
        .first()
        .map_or(0.14, |w| w.approach_angle_rad);
    let omega = (2.0 * PI) / period.max(2.0);
    let k0 = (omega * omega) / SHOREBREAK_GRAVITY;
    let g_over_k0 = SHOREBREAK_GRAVITY / k0;
    let c0 = dispersive_celerity_with_k0(12.0, k0, g_over_k0);
    let sin_angle_over_c0 = angle.sin() / c0;

    // Store pre-scaled `sh = h_avg / c` directly to eliminate 16 multiplies per cell during sweeps.
    let mut sh = vec![h_avg / c0; n];
    let mut phi = vec![1.0e5_f32; n];
    let oz = cfg.domain_origin_xz[1];
    for j in 0..g {
        let z = oz + (j as f32 + 0.5) * dz;
        let row_off = j * g;
        // Seed offshore western boundary (i = 0) with incoming oblique swell phase.
        phi[row_off] = ((z - oz) * sin_angle_over_c0).max(0.0);
        for i in 0..g {
            let idx = row_off + i;
            let d = (cfg.sea_level_y - bed_heights[idx]).max(0.12);
            let c = dispersive_celerity_with_k0(d, k0, g_over_k0);
            sh[idx] = h_avg / c;
        }
    }

    #[inline(always)]
    fn godunov_sh(ax: f32, az: f32, sh_cell: f32) -> f32 {
        let diff = (ax - az).abs();
        if diff >= sh_cell {
            ax.min(az) + sh_cell
        } else {
            0.5 * (ax + az + (2.0 * sh_cell * sh_cell - diff * diff).max(0.0).sqrt())
        }
    }

    #[inline(always)]
    fn relax_cell(phi: &mut [f32], sh: &[f32], idx: usize, ax: f32, az: f32, changed: &mut bool) {
        let cand = godunov_sh(ax, az, sh[idx]);
        if cand < phi[idx] {
            phi[idx] = cand;
            *changed = true;
        }
    }

    // Four Gauss-Seidel sweeping passes yield converged Snell-refracted arrival times;
    // split interior from borders to eliminate per-cell bounds branches and exit early once converged.
    for _pass in 0..4 {
        let mut changed = false;
        // +i, +j
        for j in 0..g {
            let row = j * g;
            let has_top = j > 0;
            let has_bot = j + 1 < g;
            if has_top && has_bot {
                for i in 1..(g - 1) {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(phi[idx + 1]);
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
                if g > 1 {
                    let idx = row + g - 1;
                    let ax = phi[idx - 1];
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            } else {
                for i in 1..g {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                    let az = (if has_top { phi[idx - g] } else { 1.0e5 })
                        .min(if has_bot { phi[idx + g] } else { 1.0e5 });
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            }
        }
        // +i, -j
        for j in (0..g).rev() {
            let row = j * g;
            let has_top = j > 0;
            let has_bot = j + 1 < g;
            if has_top && has_bot {
                for i in 1..(g - 1) {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(phi[idx + 1]);
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
                if g > 1 {
                    let idx = row + g - 1;
                    let ax = phi[idx - 1];
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            } else {
                for i in 1..g {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                    let az = (if has_top { phi[idx - g] } else { 1.0e5 })
                        .min(if has_bot { phi[idx + g] } else { 1.0e5 });
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            }
        }
        // -i, +j
        for j in 0..g {
            let row = j * g;
            let has_top = j > 0;
            let has_bot = j + 1 < g;
            if has_top && has_bot {
                if g > 1 {
                    let idx = row + g - 1;
                    let ax = phi[idx - 1];
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
                for i in (1..(g - 1)).rev() {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(phi[idx + 1]);
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            } else {
                for i in (1..g).rev() {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                    let az = (if has_top { phi[idx - g] } else { 1.0e5 })
                        .min(if has_bot { phi[idx + g] } else { 1.0e5 });
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            }
        }
        // -i, -j
        for j in (0..g).rev() {
            let row = j * g;
            let has_top = j > 0;
            let has_bot = j + 1 < g;
            if has_top && has_bot {
                if g > 1 {
                    let idx = row + g - 1;
                    let ax = phi[idx - 1];
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
                for i in (1..(g - 1)).rev() {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(phi[idx + 1]);
                    let az = phi[idx - g].min(phi[idx + g]);
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            } else {
                for i in (1..g).rev() {
                    let idx = row + i;
                    let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                    let az = (if has_top { phi[idx - g] } else { 1.0e5 })
                        .min(if has_bot { phi[idx + g] } else { 1.0e5 });
                    relax_cell(&mut phi, &sh, idx, ax, az, &mut changed);
                }
            }
        }
        if !changed {
            break;
        }
    }

    let inv_dx = 1.0 / dx;
    let inv_2dx = 0.5 / dx;
    let inv_dz = 1.0 / dz;
    let inv_2dz = 0.5 / dz;
    let mut dirs = vec![[1.0_f32, 0.0_f32]; n];
    for j in 0..g {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(g - 1);
        let dz_scale = if jp - jm == 2 { inv_2dz } else { inv_dz };
        let row = j * g;
        for i in 0..g {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(g - 1);
            let dx_scale = if ip - im == 2 { inv_2dx } else { inv_dx };
            let dphi_dx = (phi[row + ip] - phi[row + im]) * dx_scale;
            let dphi_dz = (phi[jp * g + i] - phi[jm * g + i]) * dz_scale;
            let len_sq = dphi_dx * dphi_dx + dphi_dz * dphi_dz;
            if len_sq > 1e-10 {
                let inv_len = 1.0 / len_sq.sqrt();
                dirs[row + i] = [dphi_dx * inv_len, dphi_dz * inv_len];
            }
        }
    }

    // Green's law shoaling + smooth wave-ray convergence focusing (-div(wave_dir)).
    let mut focusing = vec![1.0_f32; n];
    let c0_over_h = c0 / h_avg;
    for j in 0..g {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(g - 1);
        let dz_scale = if jp - jm == 2 { inv_2dz } else { inv_dz };
        let row = j * g;
        for i in 0..g {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(g - 1);
            let dx_scale = if ip - im == 2 { inv_2dx } else { inv_dx };
            let idx = row + i;
            let div_x = (dirs[row + ip][0] - dirs[row + im][0]) * dx_scale;
            let div_z = (dirs[jp * g + i][1] - dirs[jm * g + i][1]) * dz_scale;
            let conv = -(div_x + div_z);
            let green = (c0_over_h * sh[idx]).min(c0 / 0.5).sqrt().clamp(0.85, 1.55);
            focusing[idx] = (green * (1.0 + 3.2 * conv)).clamp(0.65, 1.85);
        }
    }

    (phi, sh, dirs, focusing)
}

/// Signed distance to shoreline (`> 0` seaward, `< 0` dry land) via fast 2-pass chamfer sweep.
fn compute_signed_shore_distance(bed_heights: &[f32], grid_dim: u32, cfg: &ShorebreakConfig) -> Vec<f32> {
    let g = grid_dim as usize;
    let n = g * g;
    let [dx, dz] = cfg.cell_size_xz();
    let diag = (dx * dx + dz * dz).sqrt();
    let sea_y = cfg.sea_level_y;
    let edge_seed = 0.5 * dx.min(dz);
    let mut wet = vec![0u8; n];
    for idx in 0..n {
        wet[idx] = u8::from(bed_heights[idx] < sea_y);
    }

    let mut dist = vec![1.0e4_f32; n];
    for j in 0..g {
        let row = j * g;
        if j > 0 && j + 1 < g && g > 2 {
            let w0 = wet[row];
            if (wet[row + 1] != w0) | (wet[row - g] != w0) | (wet[row + g] != w0) {
                dist[row] = edge_seed;
            }
            for i in 1..(g - 1) {
                let idx = row + i;
                let w = wet[idx];
                if (wet[idx - 1] != w) | (wet[idx + 1] != w) | (wet[idx - g] != w) | (wet[idx + g] != w) {
                    dist[idx] = edge_seed;
                }
            }
            let last = row + g - 1;
            let wl = wet[last];
            if (wet[last - 1] != wl) | (wet[last - g] != wl) | (wet[last + g] != wl) {
                dist[last] = edge_seed;
            }
        } else {
            for i in 0..g {
                let idx = row + i;
                let w = wet[idx];
                let mut is_edge = false;
                if i > 0 && wet[idx - 1] != w { is_edge = true; }
                if i + 1 < g && wet[idx + 1] != w { is_edge = true; }
                if j > 0 && wet[idx - g] != w { is_edge = true; }
                if j + 1 < g && wet[idx + g] != w { is_edge = true; }
                if is_edge {
                    dist[idx] = edge_seed;
                }
            }
        }
    }

    for _ in 0..2 {
        for j in 0..g {
            let row = j * g;
            if j > 0 && g > 2 {
                dist[row] = dist[row].min(dist[row - g] + dz).min(dist[row - g + 1] + diag);
                for i in 1..(g - 1) {
                    let idx = row + i;
                    let d = dist[idx]
                        .min(dist[idx - 1] + dx)
                        .min(dist[idx - g] + dz)
                        .min(dist[idx - g - 1] + diag)
                        .min(dist[idx - g + 1] + diag);
                    dist[idx] = d;
                }
                let last = row + g - 1;
                dist[last] = dist[last]
                    .min(dist[last - 1] + dx)
                    .min(dist[last - g] + dz)
                    .min(dist[last - g - 1] + diag);
            } else {
                for i in 0..g {
                    let idx = row + i;
                    let mut d = dist[idx];
                    if i > 0 { d = d.min(dist[idx - 1] + dx); }
                    if j > 0 { d = d.min(dist[idx - g] + dz); }
                    if i > 0 && j > 0 { d = d.min(dist[idx - g - 1] + diag); }
                    if i + 1 < g && j > 0 { d = d.min(dist[idx - g + 1] + diag); }
                    dist[idx] = d;
                }
            }
        }
        for j in (0..g).rev() {
            let row = j * g;
            if j + 1 < g && g > 2 {
                let last = row + g - 1;
                dist[last] = dist[last].min(dist[last + g] + dz).min(dist[last + g - 1] + diag);
                for i in (1..(g - 1)).rev() {
                    let idx = row + i;
                    let d = dist[idx]
                        .min(dist[idx + 1] + dx)
                        .min(dist[idx + g] + dz)
                        .min(dist[idx + g + 1] + diag)
                        .min(dist[idx + g - 1] + diag);
                    dist[idx] = d;
                }
                dist[row] = dist[row]
                    .min(dist[row + 1] + dx)
                    .min(dist[row + g] + dz)
                    .min(dist[row + g + 1] + diag);
            } else {
                for i in (0..g).rev() {
                    let idx = row + i;
                    let mut d = dist[idx];
                    if i + 1 < g { d = d.min(dist[idx + 1] + dx); }
                    if j + 1 < g { d = d.min(dist[idx + g] + dz); }
                    if i + 1 < g && j + 1 < g { d = d.min(dist[idx + g + 1] + diag); }
                    if i > 0 && j + 1 < g { d = d.min(dist[idx + g - 1] + diag); }
                    dist[idx] = d;
                }
            }
        }
    }

    for idx in 0..n {
        if wet[idx] == 0 {
            dist[idx] = -dist[idx];
        }
    }
    dist
}

/// Evaluate analytical curved-cove swash run-up wetness/foam at init so frame 0 already renders
/// scalloped receding wet-sand bands & spiderweb foam lace matching the hero concept art.
fn seed_swash_rgba16f(bed_heights: &[f32], shore_dist: &[f32], cfg: &ShorebreakConfig) -> Vec<u16> {
    let g = cfg.sanitized_grid_dim() as usize;
    let [_dx, dz] = cfg.cell_size_xz();
    let mut packed = Vec::with_capacity(g * g * 4);
    for j in 0..g {
        let z = cfg.domain_origin_xz[1] + (j as f32 + 0.5) * dz;
        // Scalloped wave-by-wave swash arcs along the crescent cove.
        let scallop_a = 1.65 * (z * 0.145 + 0.4).sin() + 0.85 * (z * 0.31 - 0.6).cos();
        let scallop_b = 1.30 * (z * 0.19 - 1.1).sin() + 0.70 * (z * 0.42 + 0.8).cos();
        for i in 0..g {
            let idx = j * g + i;
            let bed = bed_heights[idx];
            let sdist = shore_dist[idx]; // < 0 inland
            let inland = -sdist;
            let max_wet = 7.8 + scallop_a;
            let wet = if bed < cfg.sea_level_y + 0.01 {
                1.0
            } else {
                smoothstep(max_wet + 0.55, max_wet - 0.55, inland)
            };
            let film = if bed < cfg.sea_level_y + 0.01 {
                0.085
            } else {
                0.052 * smoothstep(max_wet - 0.4, max_wet - 5.2, inland)
            };
            // Three crisp scalloped receding foam-tongue arcs separated by wide mirror-wet sand bands!
            let arc1_edge = 6.2 + scallop_a * 0.90;
            let arc2_edge = 3.7 + scallop_b * 0.78;
            let arc3_edge = 1.6 + scallop_a * 0.52;
            let foam_arc1 = smoothstep(arc1_edge + 0.25, arc1_edge - 0.12, inland)
                * smoothstep(arc1_edge - 1.45, arc1_edge - 0.18, inland);
            let foam_arc2 = smoothstep(arc2_edge + 0.25, arc2_edge - 0.12, inland)
                * smoothstep(arc2_edge - 1.25, arc2_edge - 0.16, inland);
            let foam_arc3 = smoothstep(arc3_edge + 0.28, arc3_edge - 0.10, inland)
                * smoothstep(arc3_edge - 1.15, arc3_edge - 0.14, inland);
            let inner_lace = smoothstep(2.4, -0.4, inland) * 0.42;
            let foam = (foam_arc1 * 0.95 + foam_arc2 * 0.88 + foam_arc3 * 0.82 + inner_lace).clamp(0.0, 1.0);
            let dry_delay = 3.2 * wet;
            packed.extend_from_slice(&pack_rgba16f([foam, wet, film, dry_delay]));
        }
    }
    packed
}

// ============================================================================
// Wild Bet #1 & #2: Bathymetry + Eikonal Wavefront + Zero-Readback Breaker Field
// ============================================================================

struct ShorebreakFieldGpu {
    bathymetry_tex: wgpu::Texture,
    bathymetry_view: wgpu::TextureView,
    wavefront_tex: [wgpu::Texture; 2],
    wavefront_views: [wgpu::TextureView; 2],
    active_wavefront: usize,
    breaker_segments_buf: wgpu::Buffer,
    lip_segments_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    indirect_roller_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    eikonal_pipeline: wgpu::ComputePipeline,
    eikonal_bgl: wgpu::BindGroupLayout,
    eikonal_bgs: [wgpu::BindGroup; 2],
    emit_pipeline: wgpu::ComputePipeline,
    emit_bg: wgpu::BindGroup,
    linear_sampler: wgpu::Sampler,
    vram_bytes: usize,
}

/// Curved-bay bathymetry, GPU Eikonal Snell-refracted wavefront, zero-readback `GpuBreakerSegment`
/// + `ShorebreakLipSegment` emitters, 8-slot carving impact wakes, and unified CPU queries.
pub struct ShorebreakField {
    config: ShorebreakConfig,
    grid_dim: u32,
    bed_heights: Vec<f32>,
    shore_dist: Vec<f32>,
    arrival_phi_s: Vec<f32>,
    wave_dir_xz: Vec<[f32; 2]>,
    focusing_amp: Vec<f32>,
    impacts: [WaterImpactSlot; MAX_WATER_IMPACT_SLOTS],
    next_impact_slot: usize,
    last_swell_coupling: ShorebreakSwellCoupling,
    gpu: Option<ShorebreakFieldGpu>,
    eikonal_dirty: bool,
}

impl ShorebreakField {
    fn from_bed_heights(mut config: ShorebreakConfig, grid_dim: u32, bed_heights: Vec<f32>) -> Self {
        config.grid_dim = grid_dim;
        let shore_dist = compute_signed_shore_distance(&bed_heights, grid_dim, &config);
        let (arrival_phi_s, _slowness, wave_dir_xz, focusing_amp) =
            solve_eikonal_cpu(&bed_heights, grid_dim, &config);
        let last_swell_coupling = ShorebreakSwellCoupling::from_shorebreak_config(&config);

        Self {
            config,
            grid_dim,
            bed_heights,
            shore_dist,
            arrival_phi_s,
            wave_dir_xz,
            focusing_amp,
            impacts: [WaterImpactSlot::default(); MAX_WATER_IMPACT_SLOTS],
            next_impact_slot: 0,
            last_swell_coupling,
            gpu: None,
            eikonal_dirty: true,
        }
    }

    /// Build a CPU-only curved emerald cove field (useful for headless physics tests and servers).
    #[must_use]
    pub fn new_cpu(config: ShorebreakConfig) -> Self {
        let grid_dim = config.sanitized_grid_dim();
        let bed_heights = build_cove_bed_grid(grid_dim, &config);
        Self::from_bed_heights(config, grid_dim, bed_heights)
    }

    /// Build a CPU-only field from any terrain/seabed height callback `Fn(world_x, world_z) -> y`.
    #[must_use]
    pub fn from_height_fn_cpu(config: ShorebreakConfig, height_fn: impl Fn(f32, f32) -> f32) -> Self {
        let grid_dim = config.sanitized_grid_dim();
        let g = grid_dim as usize;
        let [dx, dz] = config.cell_size_xz();
        let mut bed_heights = Vec::with_capacity(g * g);
        for j in 0..g {
            let z = config.domain_origin_xz[1] + (j as f32 + 0.5) * dz;
            for i in 0..g {
                let x = config.domain_origin_xz[0] + (i as f32 + 0.5) * dx;
                bed_heights.push(height_fn(x, z));
            }
        }
        Self::from_bed_heights(config, grid_dim, bed_heights)
    }

    /// Create the default curved emerald tropical cove field backed by `wgpu` GPU resources.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, config: ShorebreakConfig) -> Result<Self, NeptuneError> {
        let mut field = Self::new_cpu(config);
        field.init_gpu(device, queue)?;
        Ok(field)
    }

    /// Create a GPU-backed shorebreak field from an arbitrary island terrain bed function
    /// (for Foreplay / Oxide island integration).
    pub fn from_height_fn(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut config: ShorebreakConfig,
        height_fn: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, NeptuneError> {
        config.use_cove_headland = false;
        let mut field = Self::from_height_fn_cpu(config, height_fn);
        field.init_gpu(device, queue)?;
        Ok(field)
    }

    /// Initialize or refresh GPU textures, Eikonal ping-pong buffers, and zero-readback emitters.
    pub fn init_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), NeptuneError> {
        let g = self.grid_dim;
        let [dx, dz] = self.config.cell_size_xz();
        let tex_size = wgpu::Extent3d {
            width: g,
            height: g,
            depth_or_array_layers: 1,
        };
        let bytes_per_row = g * 8; // Rgba16Float = 8 bytes/texel

        // Pack [bed_y, bed_nx, bed_nz, shore_signed_dist] into Rgba16Float.
        let mut bathy_data = Vec::with_capacity((g * g * 4) as usize);
        let gu = g as usize;
        for j in 0..gu {
            let jm = j.saturating_sub(1);
            let jp = (j + 1).min(gu - 1);
            for i in 0..gu {
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(gu - 1);
                let idx = j * gu + i;
                let dh_dx = (self.bed_heights[j * gu + ip] - self.bed_heights[j * gu + im])
                    / (((ip - im) as f32).max(1.0) * dx);
                let dh_dz = (self.bed_heights[jp * gu + i] - self.bed_heights[jm * gu + i])
                    / (((jp - jm) as f32).max(1.0) * dz);
                let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize();
                bathy_data.extend_from_slice(&pack_rgba16f([
                    self.bed_heights[idx],
                    n.x,
                    n.z,
                    self.shore_dist[idx],
                ]));
            }
        }

        let bathymetry_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_bathymetry_rgba16f"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &bathymetry_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&bathy_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(g),
            },
            tex_size,
        );
        let bathymetry_view = bathymetry_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Seed both ping-pong wavefront textures with CPU Fast-Sweeping solution so frame 0 is exact.
        let mut wf_data = Vec::with_capacity((g * g * 4) as usize);
        for idx in 0..(gu * gu) {
            wf_data.extend_from_slice(&pack_rgba16f([
                self.arrival_phi_s[idx],
                self.wave_dir_xz[idx][0],
                self.wave_dir_xz[idx][1],
                self.focusing_amp[idx],
            ]));
        }

        let make_wf = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: tex_size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&wf_data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(g),
                },
                tex_size,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (wf0, wf0_view) = make_wf("shorebreak_wavefront_a");
        let (wf1, wf1_view) = make_wf("shorebreak_wavefront_b");

        let seg_bytes = (MAX_BREAKER_SEGMENTS as u64) * (std::mem::size_of::<GpuBreakerSegment>() as u64);
        let breaker_segments_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shorebreak_breaker_segments"),
            size: seg_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lip_segments_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shorebreak_lip_segments"),
            size: seg_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counter_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_segment_counter"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        // DrawIndirectArgs: [vertex_count, instance_count, first_vertex, first_instance].
        // 9 staggered elongated crest-aligned sheets per breaker segment = 54 vertices.
        let indirect_init: [u32; 4] = [54, 0, 0, 0];
        let indirect_roller_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_indirect_rollers"),
            contents: bytemuck::cast_slice(&indirect_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let period = self.config.wave_trains.first().map_or(11.2, |w| w.period_s);
        let h_deep = self.config.wave_trains.first().map_or(2.35, |w| w.height_m);
        let params_init = EikonalEmitParams {
            domain_rect: [
                self.config.domain_origin_xz[0],
                self.config.domain_origin_xz[1],
                self.config.domain_size_xz[0],
                self.config.domain_size_xz[1],
            ],
            grid_hydro: [
                g as f32,
                self.config.sea_level_y,
                period,
                h_deep,
            ],
            time_flags: [
                0.0,
                self.config.wave_line_period_s,
                self.config.tau_phase_base_s,
                if self.config.use_cove_headland { 1.0 } else { 0.0 },
            ],
            angle_bounds: [
                self.config
                    .wave_trains
                    .first()
                    .map_or(0.14, |w| w.approach_angle_rad),
                dispersive_celerity(12.0, period),
                MAX_BREAKER_SEGMENTS as f32,
                SAND_CHURN_DEPTH_M,
            ],
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_eikonal_params"),
            contents: bytemuck::bytes_of(&params_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let eikonal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_eikonal_cs"),
            source: wgpu::ShaderSource::Wgsl(EIKONAL_COMPUTE_WGSL.into()),
        });
        let eikonal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_eikonal_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let eikonal_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_eikonal_pl"),
            bind_group_layouts: &[Some(&eikonal_bgl)],
            immediate_size: 0,
        });
        let eikonal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_eikonal_sweep"),
            layout: Some(&eikonal_pl),
            module: &eikonal_module,
            entry_point: Some("cs_eikonal_sweep"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let make_eikonal_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &eikonal_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&bathymetry_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                ],
            })
        };
        let eikonal_bgs = [
            make_eikonal_bg(&wf0_view, &wf1_view, "shorebreak_eikonal_bg_01"),
            make_eikonal_bg(&wf1_view, &wf0_view, "shorebreak_eikonal_bg_10"),
        ];

        let emit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_breaker_emit_cs"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{BREAKER_EMIT_COMPUTE_WGSL}").into(),
            ),
        });
        let emit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_breaker_emit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let emit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_breaker_emit_pl"),
            bind_group_layouts: &[Some(&emit_bgl)],
            immediate_size: 0,
        });
        let emit_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_emit_breaker_segments"),
            layout: Some(&emit_pl),
            module: &emit_module,
            entry_point: Some("cs_emit_breaker_segments"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let emit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_breaker_emit_bg"),
            layout: &emit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bathymetry_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&wf0_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: breaker_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lip_segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: indirect_roller_buf.as_entire_binding(),
                },
            ],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shorebreak_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // 3 Rgba16Float textures (8 B/texel) + 2 x 48 KB segment buffers + params/indirect.
        let vram_bytes =
            (g as usize) * (g as usize) * 8 * 3 + (seg_bytes as usize) * 2 + 128;

        self.gpu = Some(ShorebreakFieldGpu {
            bathymetry_tex,
            bathymetry_view,
            wavefront_tex: [wf0, wf1],
            wavefront_views: [wf0_view, wf1_view],
            active_wavefront: 0,
            breaker_segments_buf,
            lip_segments_buf,
            counter_buf,
            indirect_roller_buf,
            params_buf,
            eikonal_pipeline,
            eikonal_bgl,
            eikonal_bgs,
            emit_pipeline,
            emit_bg,
            linear_sampler,
            vram_bytes,
        });
        self.eikonal_dirty = true;
        Ok(())
    }

    /// Config reference.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &ShorebreakConfig {
        &self.config
    }

    /// Mutable config reference (marks the GPU Eikonal solver dirty so refraction updates on the
    /// next [`Self::encode_update`]).
    #[inline]
    pub fn config_mut(&mut self) -> &mut ShorebreakConfig {
        self.eikonal_dirty = true;
        &mut self.config
    }

    /// Couple live 3-cascade IFFT ocean parameters ([`IfftOceanConfig`]) smoothly into this
    /// shorebreak field's `wave_line_period_s`, wave-train swell scale/direction, and offshore
    /// spindrift wind vector, marking Eikonal refraction dirty for GPU update.
    pub fn apply_ocean_swell(&mut self, ocean_cfg: &IfftOceanConfig) -> ShorebreakSwellCoupling {
        let coupling = ShorebreakSwellCoupling::from_ocean_config(ocean_cfg);

        // Map deep-water peak period smoothly into coastal wave-line arrival spacing.
        let target_line_period = (coupling.peak_period_s * 0.52).clamp(2.8, 11.5);
        self.config.wave_line_period_s = target_line_period;

        // Scale primary and secondary coastal wave trains smoothly from ocean H_s & direction.
        let target_h = coupling.significant_height_m.clamp(0.35, 6.5);
        let target_angle = coupling.swell_dir_xz[1]
            .atan2(coupling.swell_dir_xz[0])
            .clamp(-0.65, 0.65);

        if self.config.wave_trains.is_empty() {
            self.config.wave_trains.push(ShorebreakWaveTrain {
                height_m: target_h,
                period_s: coupling.peak_period_s,
                approach_angle_rad: target_angle,
                phase_offset_rad: 0.0,
                set_weight: 1.0,
            });
        } else {
            let prev_h = self.config.wave_trains[0].height_m.max(0.25);
            let scale_ratio = (target_h / prev_h).clamp(0.15, 6.0);
            self.config.wave_trains[0].height_m = target_h;
            self.config.wave_trains[0].period_s = coupling.peak_period_s;
            self.config.wave_trains[0].approach_angle_rad = target_angle;
            for train in self.config.wave_trains.iter_mut().skip(1) {
                train.height_m = (train.height_m * scale_ratio).clamp(0.12, target_h * 0.9);
            }
        }

        // Couple offshore spindrift shearing wind smoothly from ocean wind magnitude & cross-wind.
        let wind_speed = coupling.wind_xz[0].hypot(coupling.wind_xz[1]).clamp(0.5, 40.0);
        let cross_z = coupling.wind_xz[1] * 0.35;
        let offshore_x = -(wind_speed * 0.52).clamp(1.2, 18.0);
        self.config.offshore_wind_xz = [offshore_x, cross_z];

        self.last_swell_coupling = coupling;
        self.eikonal_dirty = true;
        coupling
    }

    /// Return the most recently applied (or initialized) [`ShorebreakSwellCoupling`] state.
    #[inline]
    #[must_use]
    pub fn last_swell_coupling(&self) -> ShorebreakSwellCoupling {
        self.last_swell_coupling
    }

    /// Inject a high-energy rider carve wake & spray roostertail into the next rotating
    /// [`WaterImpactSlot`] (`0..MAX_WATER_IMPACT_SLOTS`), returning the slot index written.
    pub fn inject_rider_carve(
        &mut self,
        world_xz: [f32; 2],
        velocity_xz: [f32; 2],
        rail_angle_rad: f32,
        spray_intensity: f32,
    ) -> usize {
        let wx = if world_xz[0].is_finite() { world_xz[0] } else { 0.0 };
        let wz = if world_xz[1].is_finite() { world_xz[1] } else { 0.0 };
        let vx = if velocity_xz[0].is_finite() { velocity_xz[0] } else { 0.0 };
        let vz = if velocity_xz[1].is_finite() { velocity_xz[1] } else { 0.0 };
        let rail = if rail_angle_rad.is_finite() {
            rail_angle_rad.abs().sin().clamp(0.15, 1.0)
        } else {
            0.5
        };
        let spray = if spray_intensity.is_finite() {
            spray_intensity.clamp(0.0, 2.5)
        } else {
            0.8
        };

        let speed = vx.hypot(vz).clamp(0.0, 40.0);
        let radius_m = (0.52 + 0.13 * speed.min(12.0) * (0.65 + 0.35 * rail)).clamp(0.45, 2.8);
        let strength = ((0.50 + 0.08 * speed) * (0.55 + 0.45 * rail) * spray.max(0.25)).clamp(0.15, 2.0);
        let foam_boost = ((0.70 + 0.65 * rail) * spray.max(0.20)).clamp(0.20, 2.2);

        let slot = self.next_impact_slot % MAX_WATER_IMPACT_SLOTS;
        self.impacts[slot] = WaterImpactSlot {
            pos_radius_strength: [wx, wz, radius_m, strength],
            vel_foam_age: [vx, vz, foam_boost, 0.06],
        };
        self.next_impact_slot = (slot + 1) % MAX_WATER_IMPACT_SLOTS;
        slot
    }

    /// Set one of the 8 dynamic surfer/boat wake carving impact slots.
    pub fn set_water_impact(&mut self, slot: usize, impact: WaterImpactSlot) {
        if slot < MAX_WATER_IMPACT_SLOTS {
            self.impacts[slot] = impact;
        }
    }

    /// Return the 8-slot wake carving impact array.
    #[inline]
    #[must_use]
    pub fn water_impacts(&self) -> &[WaterImpactSlot; MAX_WATER_IMPACT_SLOTS] {
        &self.impacts
    }

    /// Total allocated GPU VRAM in bytes for bathymetry, Eikonal wavefronts, and segment buffers.
    #[inline]
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.vram_bytes)
    }

    /// GPU `Rgba16Float` bathymetry texture view (`[bed_y, bed_nx, bed_nz, shore_signed_dist]`).
    #[must_use]
    pub fn bathymetry_view(&self) -> Option<&wgpu::TextureView> {
        self.gpu.as_ref().map(|g| &g.bathymetry_view)
    }

    /// GPU `Rgba16Float` Eikonal wavefront texture view (`[arrival_phi_s, dir_x, dir_z, amp_A]`).
    #[must_use]
    pub fn wavefront_view(&self) -> Option<&wgpu::TextureView> {
        self.gpu.as_ref().map(|g| &g.wavefront_views[g.active_wavefront])
    }

    /// Zero-readback GPU buffer holding up to `1,024` 48-byte [`GpuBreakerSegment`] records.
    #[must_use]
    pub fn breaker_segments_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu.as_ref().map(|g| &g.breaker_segments_buf)
    }

    /// Zero-readback GPU buffer holding up to `1,024` 48-byte [`ShorebreakLipSegment`] records
    /// (binary-identical to `crate::lip_extractor::GpuLipSegment` for `FluidParticlesGpu`).
    #[must_use]
    pub fn lip_segments_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu.as_ref().map(|g| &g.lip_segments_buf)
    }

    /// GPU `DrawIndirectArgs` buffer driving sand-churned 3D impact roller billboards.
    #[must_use]
    pub fn indirect_roller_buffer(&self) -> Option<&wgpu::Buffer> {
        self.gpu.as_ref().map(|g| &g.indirect_roller_buf)
    }

    /// Bilinear GPU sampler matching bathymetry & wavefront textures.
    #[must_use]
    pub fn linear_sampler(&self) -> Option<&wgpu::Sampler> {
        self.gpu.as_ref().map(|g| &g.linear_sampler)
    }

    /// Keep internal read/write fields referenced without dead-code warnings.
    #[must_use]
    pub fn bathymetry_texture(&self) -> Option<&wgpu::Texture> {
        self.gpu.as_ref().map(|g| &g.bathymetry_tex)
    }

    /// Active wavefront texture handle.
    #[must_use]
    pub fn wavefront_texture(&self) -> Option<&wgpu::Texture> {
        self.gpu.as_ref().map(|g| &g.wavefront_tex[g.active_wavefront])
    }

    /// Bind group layout for external compute chaining.
    #[must_use]
    pub fn eikonal_bind_group_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.gpu.as_ref().map(|g| &g.eikonal_bgl)
    }

    /// Dispatch GPU Eikonal refinement sweeps (when dirty) and emit zero-readback
    /// [`GpuBreakerSegment`] + [`ShorebreakLipSegment`] records for `time_s`.
    pub fn encode_update(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        time_s: f32,
        force_eikonal: bool,
    ) {
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        let period = self.config.wave_trains.first().map_or(11.2, |w| w.period_s);
        let h_deep = self.config.wave_trains.first().map_or(2.35, |w| w.height_m);
        let params = EikonalEmitParams {
            domain_rect: [
                self.config.domain_origin_xz[0],
                self.config.domain_origin_xz[1],
                self.config.domain_size_xz[0],
                self.config.domain_size_xz[1],
            ],
            grid_hydro: [self.grid_dim as f32, self.config.sea_level_y, period, h_deep],
            time_flags: [
                time_s,
                self.config.wave_line_period_s,
                self.config.tau_phase_base_s,
                if self.config.use_cove_headland { 1.0 } else { 0.0 },
            ],
            angle_bounds: [
                self.config
                    .wave_trains
                    .first()
                    .map_or(0.14, |w| w.approach_angle_rad),
                dispersive_celerity(12.0, period),
                MAX_BREAKER_SEGMENTS as f32,
                SAND_CHURN_DEPTH_M,
            ],
        };
        queue.write_buffer(&gpu.params_buf, 0, bytemuck::bytes_of(&params));

        let wg = self.grid_dim.div_ceil(8);
        if self.eikonal_dirty || force_eikonal {
            let sweeps = self.config.eikonal_gpu_sweeps.max(2);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shorebreak_eikonal_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.eikonal_pipeline);
            for _ in 0..sweeps {
                let src_idx = gpu.active_wavefront;
                pass.set_bind_group(0, &gpu.eikonal_bgs[src_idx], &[]);
                pass.dispatch_workgroups(wg, wg, 1);
                gpu.active_wavefront = 1 - src_idx;
            }
            self.eikonal_dirty = false;
        }

        // Reset atomic segment counter & indirect instance count with zero CPU stall.
        queue.write_buffer(&gpu.counter_buf, 0, bytemuck::bytes_of(&0u32));
        let reset_indirect: [u32; 4] = [54, 0, 0, 0];
        queue.write_buffer(
            &gpu.indirect_roller_buf,
            0,
            bytemuck::cast_slice(&reset_indirect),
        );

        let emit_wg = self.grid_dim.div_ceil(16);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shorebreak_breaker_emit_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.emit_pipeline);
        pass.set_bind_group(0, &gpu.emit_bg, &[]);
        pass.dispatch_workgroups(emit_wg, emit_wg, 1);
    }

    /// Bilinear CPU lookup of bathymetry and Eikonal wavefront at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_bathymetry(&self, world_x: f32, world_z: f32) -> Option<BathymetrySample> {
        let u = (world_x - self.config.domain_origin_xz[0]) / self.config.domain_size_xz[0];
        let v = (world_z - self.config.domain_origin_xz[1]) / self.config.domain_size_xz[1];
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let g = self.grid_dim as usize;
        let fx = (u * (g as f32) - 0.5).clamp(0.0, (g - 1) as f32);
        let fz = (v * (g as f32) - 0.5).clamp(0.0, (g - 1) as f32);
        let i0 = fx.floor() as usize;
        let j0 = fz.floor() as usize;
        let i1 = (i0 + 1).min(g - 1);
        let j1 = (j0 + 1).min(g - 1);
        let tx = fx - (i0 as f32);
        let tz = fz - (j0 as f32);

        let bilerp = |arr: &[f32]| -> f32 {
            let a = lerp(arr[j0 * g + i0], arr[j0 * g + i1], tx);
            let b = lerp(arr[j1 * g + i0], arr[j1 * g + i1], tx);
            lerp(a, b, tz)
        };
        let bed_height_y = bilerp(&self.bed_heights);
        let shore_distance_m = bilerp(&self.shore_dist);
        let arrival_phi_s = bilerp(&self.arrival_phi_s);
        let focusing_amp = bilerp(&self.focusing_amp);

        let dx0 = lerp(self.wave_dir_xz[j0 * g + i0][0], self.wave_dir_xz[j0 * g + i1][0], tx);
        let dx1 = lerp(self.wave_dir_xz[j1 * g + i0][0], self.wave_dir_xz[j1 * g + i1][0], tx);
        let dz0 = lerp(self.wave_dir_xz[j0 * g + i0][1], self.wave_dir_xz[j0 * g + i1][1], tx);
        let dz1 = lerp(self.wave_dir_xz[j1 * g + i0][1], self.wave_dir_xz[j1 * g + i1][1], tx);
        let wdir = Vec3::new(lerp(dx0, dx1, tz), 0.0, lerp(dz0, dz1, tz)).normalize_or_zero();

        let [cell_x, cell_z] = self.config.cell_size_xz();
        let gx = (self.bed_heights[j0 * g + i1] - self.bed_heights[j0 * g + i0]) / cell_x.max(1e-3);
        let gz = (self.bed_heights[j1 * g + i0] - self.bed_heights[j0 * g + i0]) / cell_z.max(1e-3);
        let slope_tan = gx.hypot(gz);

        Some(BathymetrySample {
            bed_height_y,
            depth_m: (self.config.sea_level_y - bed_height_y).max(0.0),
            shore_distance_m,
            slope_tan,
            arrival_phi_s,
            wave_dir_xz: if wdir.length_squared() > 0.1 {
                [wdir.x, wdir.z]
            } else {
                [1.0, 0.0]
            },
            focusing_amp,
        })
    }

    #[inline]
    fn sample_depth_m(&self, world_x: f32, world_z: f32) -> f32 {
        let u = (world_x - self.config.domain_origin_xz[0]) / self.config.domain_size_xz[0];
        let v = (world_z - self.config.domain_origin_xz[1]) / self.config.domain_size_xz[1];
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 4.0;
        }
        let g = self.grid_dim as usize;
        let fx = (u * (g as f32) - 0.5).clamp(0.0, (g - 1) as f32);
        let fz = (v * (g as f32) - 0.5).clamp(0.0, (g - 1) as f32);
        let i0 = fx.floor() as usize;
        let j0 = fz.floor() as usize;
        let i1 = (i0 + 1).min(g - 1);
        let j1 = (j0 + 1).min(g - 1);
        let tx = fx - (i0 as f32);
        let tz = fz - (j0 as f32);
        let row0 = j0 * g;
        let row1 = j1 * g;
        let a = lerp(self.bed_heights[row0 + i0], self.bed_heights[row0 + i1], tx);
        let b = lerp(self.bed_heights[row1 + i0], self.bed_heights[row1 + i1], tx);
        (self.config.sea_level_y - lerp(a, b, tz)).max(0.0)
    }

    /// Wild Bet #7: CPU shorebreak barrel query returning floor/ceiling clearance, lip thickness,
    /// air-pocket test, oriented 3D normal (even pointing downward on the inner roof!), zone, and
    /// constitutive [`WaveResponseCard`].
    #[must_use]
    pub fn query_shorebreak_tube(&self, world_xz: [f32; 2], y: f32, time_s: f32) -> TubeQueryResult {
        let depth_m = self.sample_depth_m(world_xz[0], world_xz[1]);
        self.query_shorebreak_tube_with_depth(world_xz, y, time_s, depth_m)
    }

    fn query_shorebreak_tube_with_depth(
        &self,
        world_xz: [f32; 2],
        y: f32,
        time_s: f32,
        depth_m: f32,
    ) -> TubeQueryResult {
        let [wx, wz] = world_xz;
        let period = self.config.wave_line_period_s.max(2.0);
        let total_p = period * (ACTIVE_WAVE_LINES as f32);
        let x_sh = cove_shore_x_cpu(wz);
        let dx_dz_shore = cove_shore_dx_dz_cpu(wz);
        let tau_base = self.config.tau_phase_base_s;

        // Select the nearest wave line using only crest position & shoreward normal X,
        // so full bathymetry/jet evaluation executes once instead of 1 + ACTIVE_WAVE_LINES times.
        let mut best_idx = 0usize;
        let mut best_abs_l = f32::MAX;
        let mut best_l = 0.0_f32;
        for line_idx in 0..ACTIVE_WAVE_LINES {
            let (_, _, x_crest, _, inv_t_len) = wave_line_crest_and_nx(
                line_idx,
                wz,
                time_s,
                period,
                total_p,
                tau_base,
                x_sh,
                dx_dz_shore,
            );
            let l = (wx - x_crest) * inv_t_len;
            if l.abs() < best_abs_l {
                best_abs_l = l.abs();
                best_l = l;
                best_idx = line_idx;
            }
        }
        let best_line = eval_wave_line_cpu(best_idx, wz, time_s, &self.config);

        let h = best_line.height_m;
        let l = best_l;
        let sea_y = self.config.sea_level_y;

        // Evaluate rideable wave floor (face / trough / back) ignoring overhanging lip.
        let inv_q = 1.0 / best_line.q_face.max(0.2);
        let inv_zt = 1.0 / best_line.zt_face.max(0.1);
        let face_t_pow = if l > 0.0 && l < best_line.zt_face {
            (l * inv_zt).powf(inv_q)
        } else {
            0.0
        };
        let floor_rel = if l <= 0.0 {
            let s = (-l / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
            h * 0.5 * (1.0 + (PI * s).cos())
        } else if l >= best_line.zt_face {
            -0.06 * h * (-((l - best_line.zt_face - 0.6) / (1.4 * h)).powi(2)).exp()
        } else {
            (h - best_line.thick_root) * (1.0 - face_t_pow)
        };
        let bore = 0.28 * h * (-((l - 0.18 * h) / (1.0 * h)).powi(2)).exp();
        let floor_y = sea_y + lerp(floor_rel, bore, best_line.collapse_c);

        // Compute overhanging ballistic lip ceiling & oriented normal.
        let tip_l = best_line.vz_jet * best_line.tj;
        let reach = if best_line.pitched && best_line.peel_age_s >= best_line.t_land {
            best_line.land_l + 0.85
        } else {
            tip_l
        };
        let mut ceiling_y = 99.0_f32;
        let mut lip_thickness = 0.0_f32;
        let mut cover = 0.0_f32;
        let mut depth_in_tube = 0.0_f32;
        let mut is_inside_air_pocket = false;
        let mut normal = [0.0_f32, 1.0_f32, 0.0_f32];
        let mut wave_zone = WaveZone::Flats;

        if best_line.pitched && best_line.collapse_c < 0.92 && l >= -0.25 && l <= reach + 0.4 {
            let tau = (l.max(0.0) / best_line.vz_jet.max(0.2)).clamp(0.0, best_line.tj);
            let f = tau / best_line.tj.max(1e-3);
            let jy = h + best_line.vy_jet * tau - 0.5 * SHOREBREAK_GRAVITY * tau * tau;
            let tz = best_line.vz_jet;
            let ty = best_line.vy_jet - SHOREBREAK_GRAVITY * tau;
            let tlen = tz.hypot(ty).max(1e-4);
            let n_l = -ty / tlen;
            let n_y = tz / tlen;
            let th = lerp(best_line.thick_root, best_line.thick_tip, f);
            let ceil_raw = jy - n_y * th;
            ceiling_y = sea_y + lerp(ceil_raw, bore, best_line.collapse_c);
            lip_thickness = th;
            cover = smoothstep(l - 0.35, l + 1.25, reach) * (1.0 - smoothstep(0.45, 0.92, best_line.collapse_c));
            let age_mouth = tau * 0.85;
            let age_ball = best_line.t_land + 0.85;
            depth_in_tube = clamp01((best_line.peel_age_s - age_mouth) / (age_ball - age_mouth).max(0.2));
            if cover > 0.08 && y >= floor_y - 0.15 && y < ceiling_y {
                is_inside_air_pocket = true;
                // Closer to ceiling -> downward-pointing inner roof normal; closer to floor -> rising wall normal.
                let dist_floor = (y - floor_y).abs();
                let dist_ceil = (ceiling_y - y).abs();
                if dist_ceil < dist_floor {
                    normal = [
                        -n_l * best_line.n_shore_xz[0],
                        -n_y,
                        -n_l * best_line.n_shore_xz[1],
                    ];
                    wave_zone = if f > 0.78 {
                        WaveZone::Curtain
                    } else if f > 0.52 {
                        WaveZone::Lip
                    } else {
                        WaveZone::Ceiling
                    };
                } else {
                    normal = [
                        best_line.n_shore_xz[0] * 0.72,
                        0.69,
                        best_line.n_shore_xz[1] * 0.72,
                    ];
                    wave_zone = if depth_in_tube > 0.78 {
                        WaveZone::FoamBall
                    } else {
                        WaveZone::Wall
                    };
                }
            }
        }

        if !is_inside_air_pocket {
            let eps = 0.25;
            let dy_dl = if l > eps && l + eps < best_line.zt_face {
                // Analytic derivative of (h - thick_root) * (1 - (l / zt)^(1 / q)) reuses `face_t_pow`.
                -(h - best_line.thick_root) * inv_q * face_t_pow / l
            } else {
                let fl = if l - eps <= 0.0 {
                    let s = (-(l - eps) / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
                    h * 0.5 * (1.0 + (PI * s).cos())
                } else {
                    let t = ((l - eps) * inv_zt).clamp(0.0, 1.0).powf(inv_q);
                    (h - best_line.thick_root) * (1.0 - t)
                };
                let fr = if l + eps <= 0.0 {
                    let s = (-(l + eps) / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
                    h * 0.5 * (1.0 + (PI * s).cos())
                } else {
                    let t = ((l + eps) * inv_zt).clamp(0.0, 1.0).powf(inv_q);
                    (h - best_line.thick_root) * (1.0 - t)
                };
                (fr - fl) / (2.0 * eps)
            };
            let n = Vec3::new(-dy_dl * best_line.n_shore_xz[0], 1.0, -dy_dl * best_line.n_shore_xz[1])
                .normalize();
            normal = n.to_array();
            wave_zone = if best_line.collapse_c > 0.72 {
                WaveZone::Whitewater
            } else if l > 0.0 && l < best_line.zt_face {
                if best_line.stand > 0.65 && l < best_line.zt_face * 0.48 {
                    WaveZone::Pocket
                } else if best_line.stand > 0.35 {
                    WaveZone::Face
                } else {
                    WaveZone::Shoulder
                }
            } else {
                WaveZone::Flats
            };
        }

        let n_unit = Vec3::from_array(normal).normalize_or_zero();
        TubeQueryResult {
            floor_y,
            ceiling_y,
            ceiling_gap: ceiling_y - y,
            lip_thickness,
            cover,
            depth_in_tube,
            is_inside_air_pocket,
            normal: if n_unit.length_squared() > 0.01 {
                n_unit.to_array()
            } else {
                [0.0, 1.0, 0.0]
            },
            wave_zone,
            response_card: &WAVE_RESPONSE_CARDS[wave_zone.card_index()],
            wave_height_m: h,
            depth_m,
            sediment_load: best_line.sediment,
        }
    }

    /// Unified coastal water query matching Foreplay / Oxide `WorldQuery::water`.
    /// Returns `None` when dry (`depth <= 0.002 m`) or outside the bathymetry domain.
    #[must_use]
    pub fn sample_water_at(
        &self,
        world_x: f32,
        world_z: f32,
        time_s: f32,
        bed_height_y: f32,
    ) -> Option<CoastalWaterSample> {
        let bathy = self.sample_bathymetry(world_x, world_z)?;
        let tube = self.query_shorebreak_tube_with_depth(
            [world_x, world_z],
            self.config.sea_level_y,
            time_s,
            bathy.depth_m,
        );

        // Compute dynamic swash run-up sheet rushing up the beach face.
        let inland = -bathy.shore_distance_m;
        let scallop = 1.45 * (world_z * 0.145 + 0.4).sin() + 0.72 * (world_z * 0.31 - 0.6).cos();
        let swash_surge = 2.6 + 2.4 * (time_s * (2.0 * PI / self.config.wave_line_period_s) + world_z * 0.03).sin();
        let max_runup = swash_surge + scallop;
        let swash_depth = if inland > 0.0 && inland < max_runup {
            0.095 * (1.0 - inland / max_runup.max(0.5)).powf(1.35)
        } else {
            0.0
        };
        let wetness = if bathy.shore_distance_m >= 0.0 {
            1.0
        } else {
            smoothstep(max_runup + 2.4, max_runup - 0.6, inland)
        };

        let ocean_h = self.config.sea_level_y + (tube.floor_y - self.config.sea_level_y).max(-0.22);
        let surface_height = if bathy.shore_distance_m >= 0.0 {
            ocean_h.max(bed_height_y)
        } else {
            bed_height_y + swash_depth
        };

        let depth = surface_height - bed_height_y;
        if depth <= DRY_WATER_CUTOFF_M {
            return None;
        }

        let breaking_intensity = if matches!(
            tube.wave_zone,
            WaveZone::Lip | WaveZone::Curtain | WaveZone::FoamBall | WaveZone::Whitewater
        ) {
            (0.65 + 0.35 * tube.cover).clamp(0.0, 1.0)
        } else if tube.wave_zone == WaveZone::Pocket {
            0.45
        } else {
            0.0
        };

        let foam = if bathy.shore_distance_m < 0.0 {
            smoothstep(max_runup - 1.6, max_runup - 0.08, inland) * 0.85
        } else {
            (breaking_intensity * 0.85 + smoothstep(3.2, 0.2, bathy.shore_distance_m) * 0.55)
                .clamp(0.0, 1.0)
        };

        let flow_speed = if bathy.shore_distance_m < 0.0 {
            1.8 * (time_s * (2.0 * PI / self.config.wave_line_period_s)).cos()
        } else {
            (0.85 + breaking_intensity * 1.9) * bathy.focusing_amp.clamp(0.7, 1.3)
        };

        Some(CoastalWaterSample {
            surface_height,
            depth,
            normal: tube.normal,
            flow_xz: [
                bathy.wave_dir_xz[0] * flow_speed,
                bathy.wave_dir_xz[1] * flow_speed,
            ],
            foam,
            breaking_intensity,
            wetness,
        })
    }

    /// Evaluate the dominant wave lines at a fixed alongshore coordinate for inspection/tests.
    #[must_use]
    pub fn wave_line_crest_xz(&self, line_idx: usize, z: f32, time_s: f32) -> [f32; 2] {
        let u_crest = wave_line_u_at_cpu(line_idx, z, time_s, &self.config);
        [cove_shore_x_cpu(z) - u_crest, z]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct EikonalEmitParams {
    domain_rect: [f32; 4],
    grid_hydro: [f32; 4],
    time_flags: [f32; 4],
    angle_bounds: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<EikonalEmitParams>() == 64);

// ============================================================================
// Wild Bet #6: Hysteretic Mirror-Wet Swash Sand Map
// ============================================================================

/// GPU `Rgba16Float` ping-pong swash state (`[foam_density, pore_wetness, film_thickness_m, dry_delay_s]`).
pub struct ShorebreakSwashMap {
    grid_dim: u32,
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    active: usize,
    params_buf: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    vram_bytes: usize,
}

impl ShorebreakSwashMap {
    /// Allocate and seed a hysteretic mirror-wet swash ping-pong state map.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        field: &ShorebreakField,
    ) -> Result<Self, NeptuneError> {
        let g = field.grid_dim;
        let tex_size = wgpu::Extent3d {
            width: g,
            height: g,
            depth_or_array_layers: 1,
        };
        let bytes_per_row = g * 8;
        let seed = seed_swash_rgba16f(&field.bed_heights, &field.shore_dist, &field.config);

        let make_tex = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: tex_size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&seed),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(g),
                },
                tex_size,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (tex0, view0) = make_tex("shorebreak_swash_a");
        let (tex1, view1) = make_tex("shorebreak_swash_b");

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_swash_params"),
            contents: bytemuck::bytes_of(&SwashParams {
                domain_rect: [
                    field.config.domain_origin_xz[0],
                    field.config.domain_origin_xz[1],
                    field.config.domain_size_xz[0],
                    field.config.domain_size_xz[1],
                ],
                time_dt_grid_sea: [0.0, 0.0, g as f32, field.config.sea_level_y],
                wave_meta: [
                    field.config.wave_line_period_s,
                    field.config.tau_phase_base_s,
                    field.config.sand_churn_strength,
                    0.0,
                ],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bathy_view = field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("ShorebreakField GPU must be initialized before ShorebreakSwashMap".into()))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_swash_cs"),
            source: wgpu::ShaderSource::Wgsl(SWASH_COMPUTE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_swash_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_swash_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_update_swash"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_update_swash"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let make_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(bathy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                ],
            })
        };
        let bind_groups = [
            make_bg(&view0, &view1, "shorebreak_swash_bg_01"),
            make_bg(&view1, &view0, "shorebreak_swash_bg_10"),
        ];
        let vram_bytes = (g as usize) * (g as usize) * 8 * 2 + 64;

        Ok(Self {
            grid_dim: g,
            textures: [tex0, tex1],
            views: [view0, view1],
            active: 0,
            params_buf,
            pipeline,
            bind_groups,
            vram_bytes,
        })
    }

    /// Current swash state texture view (`[foam, wetness, film_thickness_m, dry_delay_s]`).
    #[inline]
    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.views[self.active]
    }

    /// Active swash texture handle.
    #[inline]
    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.textures[self.active]
    }

    #[inline]
    fn active_index(&self) -> usize {
        self.active
    }

    #[inline]
    fn view_at(&self, index: usize) -> &wgpu::TextureView {
        &self.views[index & 1]
    }

    /// VRAM allocated by the ping-pong `Rgba16Float` swash textures.
    #[inline]
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Advance hysteretic swash wetness, thin water film, and lacy foam density by `dt_s`.
    pub fn encode_step(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        config: &ShorebreakConfig,
        time_s: f32,
        dt_s: f32,
    ) {
        let dt = dt_s.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        let params = SwashParams {
            domain_rect: [
                config.domain_origin_xz[0],
                config.domain_origin_xz[1],
                config.domain_size_xz[0],
                config.domain_size_xz[1],
            ],
            time_dt_grid_sea: [time_s, dt, self.grid_dim as f32, config.sea_level_y],
            wave_meta: [
                config.wave_line_period_s,
                config.tau_phase_base_s,
                config.sand_churn_strength,
                0.0,
            ],
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        let wg = self.grid_dim.div_ceil(8);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shorebreak_swash_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_groups[self.active], &[]);
        pass.dispatch_workgroups(wg, wg, 1);
        self.active = 1 - self.active;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SwashParams {
    domain_rect: [f32; 4],
    time_dt_grid_sea: [f32; 4],
    wave_meta: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SwashParams>() == 48);

// ============================================================================
// Wild Bet #3 & #4: 3D Overhanging Parametric Barrels + Curtains + Impact Rollers
// ============================================================================

/// Instanced 3D overhanging shorebreak barrel ribbons (`84` cross-section × `128` along-crest),
/// Weber-shredded falling lip curtains, and zero-readback GPU sand-churned 3D impact rollers.
pub struct ShorebreakRibbonGpu {
    ribbon_pipeline: wgpu::RenderPipeline,
    curtain_pipeline: wgpu::RenderPipeline,
    roller_pipeline: wgpu::RenderPipeline,
    ribbon_index_buf: wgpu::Buffer,
    ribbon_index_count: u32,
    curtain_index_buf: wgpu::Buffer,
    curtain_index_count: u32,
    bgl: wgpu::BindGroupLayout,
    vram_bytes: usize,
}

impl ShorebreakRibbonGpu {
    /// Build GPU pipelines and static index buffers for continuous barrel ribbons, falling
    /// curtains, and indirect sand-churned impact rollers.
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, NeptuneError> {
        // Static triangle-list index buffer for NU x N_ALONG parametric barrel ribbon.
        let mut r_indices =
            Vec::with_capacity(((RIBBON_SECTION_SAMPLES - 1) * (RIBBON_ALONG_SAMPLES - 1) * 6) as usize);
        for j in 0..(RIBBON_ALONG_SAMPLES - 1) {
            for i in 0..(RIBBON_SECTION_SAMPLES - 1) {
                let a = j * RIBBON_SECTION_SAMPLES + i;
                let b = a + 1;
                let c = (j + 1) * RIBBON_SECTION_SAMPLES + i;
                let d = c + 1;
                r_indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let ribbon_index_count = r_indices.len() as u32;
        let ribbon_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_ribbon_indices"),
            contents: bytemuck::cast_slice(&r_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Static curtain skirt indices (12 vertical fall segments x RIBBON_ALONG_SAMPLES along-crest).
        let c_v = 12u32;
        let mut c_indices = Vec::with_capacity(((c_v - 1) * (RIBBON_ALONG_SAMPLES - 1) * 6) as usize);
        for j in 0..(RIBBON_ALONG_SAMPLES - 1) {
            for i in 0..(c_v - 1) {
                let a = j * c_v + i;
                let b = a + 1;
                let c = (j + 1) * c_v + i;
                let d = c + 1;
                c_indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let curtain_index_count = c_indices.len() as u32;
        let curtain_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_curtain_indices"),
            contents: bytemuck::cast_slice(&c_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_ribbon_bgl"),
            entries: &[
                // 0: Uniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 1: Bathymetry Rgba16Float
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 2: Linear clamp sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // 3: Scene refract color snapshot
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 4: Scene refract depth snapshot
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 5: Zero-readback GpuBreakerSegment storage buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_ribbon_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let ribbon_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_barrel_ribbon_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{BARREL_RIBBON_SHARED_FN}\n{BARREL_RIBBON_WGSL}").into(),
            ),
        });
        let ribbon_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_barrel_ribbon_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &ribbon_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &ribbon_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // Double-sided for both outside hero and inside-barrel anatomy views.
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let curtain_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_curtain_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{CURTAIN_WGSL}").into(),
            ),
        });
        let curtain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_curtain_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &curtain_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &curtain_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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

        let roller_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_impact_roller_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{IMPACT_ROLLER_WGSL}").into(),
            ),
        });
        let roller_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_impact_roller_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &roller_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &roller_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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

        let vram_bytes = ((ribbon_index_count + curtain_index_count) as usize) * 4;
        Ok(Self {
            ribbon_pipeline,
            curtain_pipeline,
            roller_pipeline,
            ribbon_index_buf,
            ribbon_index_count,
            curtain_index_buf,
            curtain_index_count,
            bgl,
            vram_bytes,
        })
    }

    /// VRAM occupied by static parametric barrel and curtain index buffers.
    #[inline]
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Bind group layout shared by barrel ribbons, falling curtains, and impact rollers.
    #[inline]
    #[must_use]
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bgl
    }

    /// Record instanced 3D overhanging barrel ribbons, Weber-shredded falling curtains, and
    /// zero-readback GPU sand-churned impact rollers into an active render pass.
    pub fn encode_draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bind_group: &'a wgpu::BindGroup,
        indirect_roller_buf: &'a wgpu::Buffer,
    ) {
        pass.set_bind_group(0, bind_group, &[]);
        // 1) Continuous 3D overhanging barrel shell across all active wave lines.
        pass.set_pipeline(&self.ribbon_pipeline);
        pass.set_index_buffer(self.ribbon_index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.ribbon_index_count, 0, 0..(ACTIVE_WAVE_LINES as u32));

        // 2) Weber-shredded falling lip curtain skirts hanging from curling crests.
        pass.set_pipeline(&self.curtain_pipeline);
        pass.set_index_buffer(self.curtain_index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.curtain_index_count, 0, 0..(ACTIVE_WAVE_LINES as u32));

        // 3) Zero-readback GPU-emitted 3D sand-churned whitewater impact rollers.
        pass.set_pipeline(&self.roller_pipeline);
        pass.draw_indirect(indirect_roller_buf, 0);
    }
}

// ============================================================================
// 4D GPU-Integrated Offshore Spindrift & Breaking Spray
// ============================================================================

/// GPU-integrated velocity-stretched 4D Gaussian spindrift splats (`MIST`, `DROPS`, `FOAM`) plus
/// coherent tearing lip spray-fan sheets.
pub struct SpindriftSprayGpu {
    capacity: u32,
    sheet_capacity: u32,
    cursor: u32,
    splats_buf: wgpu::Buffer,
    emit_params_buf: wgpu::Buffer,
    emit_pipeline: wgpu::ComputePipeline,
    emit_bg: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    sheet_pipeline: wgpu::RenderPipeline,
    render_bgl: wgpu::BindGroupLayout,
    vram_bytes: usize,
}

impl SpindriftSprayGpu {
    /// Allocate GPU spindrift buffers, seed initial mid-flight offshore plumes + ballistic droplet
    /// arcs (so frame 0 already renders iconic wind-blown crests), and compile compute/render passes.
    pub fn new(
        device: &wgpu::Device,
        field: &ShorebreakField,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, NeptuneError> {
        let cfg = &field.config;
        let capacity = cfg.spindrift_capacity.max(256);
        let sheet_capacity = cfg.spray_sheet_capacity.max(16);

        // Deterministic PRNG helper for rich mid-flight frame-0 spindrift plumes.
        let mut seed_state = 0x5EED_CAFE_1234_5678_u64;
        let mut rand01 = || -> f32 {
            seed_state = seed_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed_state >> 40) as u32 as f32) / (16_777_216.0_f32)
        };

        let mut initial_splats = Vec::with_capacity(capacity as usize);
        let [wx, wz] = cfg.offshore_wind_xz;
        let active_seed_count = (capacity as usize).min(6400);
        for idx in 0..active_seed_count {
            let line_idx = match idx % 8 {
                0..=4 => 0,
                5 | 6 => 1,
                _ => 2,
            };
            let z = -56.0 + rand01() * 104.0;
            let ws = eval_wave_line_cpu(line_idx, z, 0.0, cfg);
            let peak_cluster = (0.35 + 0.65 * ((z * 0.13 + (line_idx as f32) * 1.9).sin())).max(0.0);
            let roll = rand01();
            let (kind, life, size, aspect, grav, opacity, ox, oy, oz, vx, vy, vz, sed) = if roll < 0.24 {
                // MIST: whisper-delicate backlit offshore spindrift feathers blowing seaward off peaking crests.
                let life = 0.60 + rand01() * 0.95;
                let size = 0.22 + rand01() * 0.44;
                let ox = ws.x_crest - ws.n_shore_xz[0] * (0.30 * ws.height_m + 0.25) + (rand01() - 0.5) * 0.4;
                let oy = cfg.sea_level_y + ws.height_m * (1.02 + rand01() * 0.20);
                let oz = z + (rand01() - 0.5) * 0.7;
                (
                    0.0_f32,
                    life,
                    size,
                    0.95,
                    0.18,
                    (0.07 + rand01() * 0.08) * peak_cluster,
                    ox,
                    oy,
                    oz,
                    wx * (0.50 + rand01() * 0.45),
                    1.20 + rand01() * 1.85,
                    wz * (0.45 + rand01() * 0.45) + (rand01() - 0.5) * 0.6,
                    0.0,
                )
            } else if roll < 0.74 {
                // DROPS: razor-crisp sunlit sparkling droplet spray bursting off the throwing lip!
                let life = 0.36 + rand01() * 0.55;
                let size = 0.042 + rand01() * 0.095;
                let ox = ws.x_crest + ws.n_shore_xz[0] * (ws.land_l * (0.55 + rand01() * 0.65) + 0.22);
                let oy = cfg.sea_level_y + ws.height_m * (0.58 + rand01() * 0.62);
                let oz = z + (rand01() - 0.5) * 0.65;
                let shoot_out = 1.6 + rand01() * 4.8;
                (
                    1.0_f32,
                    life,
                    size,
                    2.6,
                    SHOREBREAK_GRAVITY,
                    0.84 + rand01() * 0.16,
                    ox,
                    oy,
                    oz,
                    ws.n_shore_xz[0] * shoot_out + wx * 0.28 * (rand01() - 0.15),
                    1.8 + rand01() * 4.0,
                    ws.n_shore_xz[1] * shoot_out + (rand01() - 0.5) * 1.8,
                    0.04 * ws.sediment,
                )
            } else {
                // FOAM: tight low boiling whitewater & golden sand-churned impact clumps at plunge line.
                let life = 0.42 + rand01() * 0.64;
                let size = 0.24 + rand01() * 0.46;
                let ox = ws.x_crest + ws.n_shore_xz[0] * (ws.land_l * (0.90 + rand01() * 0.85) + 0.45);
                let oy = cfg.sea_level_y + 0.08 + rand01() * 0.48;
                let oz = z + (rand01() - 0.5) * 0.65;
                (
                    2.0_f32,
                    life,
                    size,
                    0.62,
                    7.2,
                    0.52 + rand01() * 0.28,
                    ox,
                    oy,
                    oz,
                    ws.n_shore_xz[0] * (1.2 + rand01() * 2.2),
                    1.0 + rand01() * 2.1,
                    (rand01() - 0.5) * 1.0,
                    ws.sediment * 1.25,
                )
            };
            // Spread birth times over [-life, 0] so frame 0 renders fully mature spindrift plumes!
            let birth = -rand01() * life * 0.90;
            let growth = if kind < 0.5 { 0.52 } else if kind < 1.5 { 0.05 } else { 0.36 };
            initial_splats.push(GpuSpindriftSplat {
                origin_birth: [ox, oy, oz, birth],
                vel_life: [vx, vy, vz, life],
                shape_kind: [size, aspect, growth, kind],
                opt_meta: [opacity, grav, sed, rand01() * 100.0],
            });
        }
        initial_splats.resize(capacity as usize, GpuSpindriftSplat::default());

        let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_spindrift_splats"),
            contents: bytemuck::cast_slice(&initial_splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let emit_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_spindrift_emit_params"),
            contents: bytemuck::bytes_of(&SpindriftEmitParams {
                time_dt_cursor_cap: [0.0, 0.0, 0.0, capacity as f32],
                wind_sea_period_tau: [
                    wx,
                    wz,
                    cfg.sea_level_y,
                    cfg.wave_line_period_s,
                ],
                domain_rect: [
                    cfg.domain_origin_xz[0],
                    cfg.domain_origin_xz[1],
                    cfg.domain_size_xz[0],
                    cfg.domain_size_xz[1],
                ],
                extra: [cfg.tau_phase_base_s, 192.0, cfg.sand_churn_strength, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bathy_view = field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("ShorebreakField GPU must be initialized before SpindriftSprayGpu".into()))?;
        let sampler = field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("ShorebreakField sampler missing".into()))?;

        let emit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_spindrift_emit_cs"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{SPINDRIFT_COMPUTE_WGSL}").into(),
            ),
        });
        let emit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_spindrift_emit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let emit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_spindrift_emit_pl"),
            bind_group_layouts: &[Some(&emit_bgl)],
            immediate_size: 0,
        });
        let emit_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_emit_spindrift"),
            layout: Some(&emit_pl),
            module: &emit_mod,
            entry_point: Some("cs_emit_spindrift"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let emit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_spindrift_emit_bg"),
            layout: &emit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: emit_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: splats_buf.as_entire_binding(),
                },
            ],
        });

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_spindrift_render_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_spindrift_render_pl"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let render_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_spindrift_render_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{SPINDRIFT_RENDER_WGSL}").into(),
            ),
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_spindrift_gaussians"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_mod,
                entry_point: Some("vs_splat"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_mod,
                entry_point: Some("fs_splat"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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

        let sheet_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_spray_sheets"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_mod,
                entry_point: Some("vs_sheet"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_mod,
                entry_point: Some("fs_sheet"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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

        let _ = sampler;
        let vram_bytes = (capacity as usize) * std::mem::size_of::<GpuSpindriftSplat>() + 64;
        Ok(Self {
            capacity,
            sheet_capacity,
            cursor: (active_seed_count as u32) % capacity,
            splats_buf,
            emit_params_buf,
            emit_pipeline,
            emit_bg,
            render_pipeline,
            sheet_pipeline,
            render_bgl,
            vram_bytes,
        })
    }

    /// Underlying GPU storage buffer of [`GpuSpindriftSplat`] records.
    #[inline]
    #[must_use]
    pub fn splats_buffer(&self) -> &wgpu::Buffer {
        &self.splats_buf
    }

    /// Render bind group layout for external pass integration.
    #[inline]
    #[must_use]
    pub fn render_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.render_bgl
    }

    /// Allocated VRAM bytes for the GPU Gaussian spindrift ring buffer.
    #[inline]
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Emit fresh velocity-stretched spindrift plumes, droplet arcs, and impact clumps on GPU.
    pub fn encode_emit(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        config: &ShorebreakConfig,
        time_s: f32,
        dt_s: f32,
    ) {
        let dt = dt_s.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        let emit_count = 192u32.min(self.capacity);
        let params = SpindriftEmitParams {
            time_dt_cursor_cap: [time_s, dt, self.cursor as f32, self.capacity as f32],
            wind_sea_period_tau: [
                config.offshore_wind_xz[0],
                config.offshore_wind_xz[1],
                config.sea_level_y,
                config.wave_line_period_s,
            ],
            domain_rect: [
                config.domain_origin_xz[0],
                config.domain_origin_xz[1],
                config.domain_size_xz[0],
                config.domain_size_xz[1],
            ],
            extra: [
                config.tau_phase_base_s,
                emit_count as f32,
                config.sand_churn_strength,
                0.0,
            ],
        };
        queue.write_buffer(&self.emit_params_buf, 0, bytemuck::bytes_of(&params));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shorebreak_spindrift_emit_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.emit_pipeline);
        pass.set_bind_group(0, &self.emit_bg, &[]);
        pass.dispatch_workgroups(emit_count.div_ceil(64), 1, 1);
        self.cursor = (self.cursor + emit_count) % self.capacity;
    }

    /// Draw tearing spray sheets followed by 4D velocity-stretched Gaussian spindrift splats.
    pub fn encode_draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, bind_group: &'a wgpu::BindGroup) {
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_pipeline(&self.sheet_pipeline);
        pass.draw(0..6, 0..self.sheet_capacity);
        pass.set_pipeline(&self.render_pipeline);
        pass.draw(0..6, 0..self.capacity);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SpindriftEmitParams {
    time_dt_cursor_cap: [f32; 4],
    wind_sea_period_tau: [f32; 4],
    domain_rect: [f32; 4],
    extra: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SpindriftEmitParams>() == 64);

// ============================================================================
// Complete Golden-Hour Shorebreak Scene Renderer
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct PalmShadowUniforms {
    light_vp: [[f32; 4]; 4],
    sun_time: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct WaveLineLutParams {
    time_period_tau_sea: [f32; 4],
    domain_z_min_max: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SkyLutParams {
    sun_dir_pad: [f32; 4],
    sun_col_pad: [f32; 4],
    zenith_pad: [f32; 4],
    horizon_time: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct BloomParams {
    inv_hdr_size: [f32; 2],
    threshold: f32,
    knee: f32,
    dir_x: f32,
    dir_y: f32,
    bloom_gain: f32,
    exposure: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct TonemapParams {
    bloom_gain: f32,
    exposure: f32,
    vibrance: f32,
    bloom_enabled: f32,
}

const SHADOW_MAP_SIZE: u32 = 1024;
const FOAM_LUT_SIZE: u32 = 512;
const SAND_LUT_SIZE: u32 = 256;
const SKY_LUT_WIDTH: u32 = 256;
const SKY_LUT_HEIGHT: u32 = 128;
const WAVELINE_LUT_WIDTH: u32 = 256;
const WAVELINE_LUT_ROWS_PER_LINE: u32 = 6;
#[cfg(feature = "swe")]
const CAUSTICS_RES: u32 = 256;
const PALM_VERTS_PER_INSTANCE: u32 = 2352;
const SCENE_TERRAIN_GRID: u32 = 128;
const SCENE_OCEAN_GRID: u32 = 128;

fn compute_sun_light_vp(sun_dir: Vec3) -> (Mat4, f32) {
    let center = Vec3::new(18.0, 2.5, -16.0);
    let dir = sun_dir.normalize_or_zero();
    let up = if dir.y.abs() > 0.92 { Vec3::Z } else { Vec3::Y };
    let eye = center + dir * 110.0;
    let view = {
        #[allow(deprecated)]
        {
            Mat4::look_at_rh(eye, center, up)
        }
    };
    let proj = {
        #[allow(deprecated)]
        {
            Mat4::orthographic_rh(-68.0, 68.0, -48.0, 56.0, 10.0, 240.0)
        }
    };
    (proj * view, 230.0)
}

#[cfg(feature = "particles")]
fn build_surf_particle_emitters(field: &ShorebreakField) -> Vec<FluidParticleEmitter> {
    let cfg = &field.config;
    let mut emitters = Vec::with_capacity(6);
    for (line_idx, z_center, z_half) in [
        (0usize, 0.0f32, 22.0f32),
        (0usize, -28.0f32, 18.0f32),
        (1usize, -8.0f32, 26.0f32),
        (1usize, 20.0f32, 16.0f32),
        (2usize, -16.0f32, 28.0f32),
        (0usize, 10.0f32, 12.0f32),
    ] {
        let ws = eval_wave_line_cpu(line_idx, z_center, 0.0, cfg);
        let x = ws.x_crest + ws.n_shore_xz[0] * (ws.land_l * 0.55);
        let y = cfg.sea_level_y + ws.height_m * 0.92;
        emitters.push(FluidParticleEmitter::surf_roller(
            [x, y, z_center],
            [0.85, 0.32, z_half],
            [ws.n_shore_xz[0] * 0.72 + cfg.offshore_wind_xz[0] * 0.05, 0.68, ws.n_shore_xz[1] * 0.35],
            3.8 + ws.height_m * 0.85,
            0.75 + ws.height_m * 0.25,
        ));
    }
    emitters
}

struct RefractionTargets {
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    _color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    _depth_view: wgpu::TextureView,
    ocean_bgs: [wgpu::BindGroup; 2],
    ribbon_bg: wgpu::BindGroup,
    wet_ssr_bgs: [wgpu::BindGroup; 2],
    spindrift_bg: wgpu::BindGroup,
    vram_bytes: usize,
}

struct PostTargets {
    width: u32,
    height: u32,
    bloom_w: u32,
    bloom_h: u32,
    _bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    vram_bytes: usize,
}

struct ReadbackCache {
    width: u32,
    height: u32,
    hdr_tex: wgpu::Texture,
    _hdr_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    _depth_view: wgpu::TextureView,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_row: u32,
    bloom_h_bg: wgpu::BindGroup,
    bloom_v_bg: wgpu::BindGroup,
    tonemap_bg: wgpu::BindGroup,
    vram_bytes: usize,
}

/// Complete photorealistic golden-hour shorebreak scene renderer:
/// Live 3-cascade IFFT chop & Toksvig roughness → GPU WaveLine/Sky/Foam/Sand LUTs →
/// Live `FluxCausticsGpu` submerged caustics → `1024×1024` palm shadow map →
/// Golden-hour Sky dome → Sand beach/seabed/headland terrain with puffy normal-mapped swash foam →
/// `reflect_bank` SSR on mirror-wet sand & calm troughs → Shoaling surf ocean →
/// Seamless 3D overhanging barrels & porous curtains → Cauliflower 3D impact rollers →
/// 4D spindrift + live `FluidParticlesGpu` + `FluidSprayVolume` → Quarter-res Bloom + RCAS + AgX!
pub struct ShorebreakSceneRenderer {
    field: ShorebreakField,
    swash: ShorebreakSwashMap,
    ribbon: ShorebreakRibbonGpu,
    spindrift: SpindriftSprayGpu,
    ifft_ocean: IfftOceanGpu,
    ifft_primed: bool,
    #[cfg(feature = "swe")]
    flux_caustics: FluxCausticsGpu,
    #[cfg(feature = "swe")]
    caustics_adapter_pipeline: wgpu::ComputePipeline,
    #[cfg(feature = "swe")]
    caustics_adapter_bg: wgpu::BindGroup,
    #[cfg(feature = "swe")]
    _caustics_normal_tex: wgpu::Texture,
    #[cfg(feature = "swe")]
    caustics_normal_view: wgpu::TextureView,
    #[cfg(not(feature = "swe"))]
    _caustics_fallback_tex: wgpu::Texture,
    _caustics_view: wgpu::TextureView,
    #[cfg(feature = "particles")]
    particles: FluidParticlesGpu,
    #[cfg(feature = "particles")]
    lip_count_buf: wgpu::Buffer,
    #[cfg(all(feature = "particles", feature = "vapor"))]
    spray_volume: Option<FluidSprayVolume>,
    uniforms_buf: wgpu::Buffer,
    shadow_uniforms_buf: wgpu::Buffer,
    waveline_params_buf: wgpu::Buffer,
    sky_lut_params_buf: wgpu::Buffer,
    bloom_h_params_buf: wgpu::Buffer,
    bloom_v_params_buf: wgpu::Buffer,
    tonemap_params_buf: wgpu::Buffer,
    _repeat_mip_samp: wgpu::Sampler,
    _sky_samp: wgpu::Sampler,
    _shadow_cmp_samp: wgpu::Sampler,
    _foam_lut_tex: wgpu::Texture,
    _foam_lut_view: wgpu::TextureView,
    _sand_lut_tex: wgpu::Texture,
    _sand_lut_view: wgpu::TextureView,
    _sky_lut_tex: wgpu::Texture,
    _sky_lut_view: wgpu::TextureView,
    sky_lut_pipeline: wgpu::ComputePipeline,
    sky_lut_bg: wgpu::BindGroup,
    sky_lut_dirty: bool,
    _waveline_lut_tex: wgpu::Texture,
    _waveline_lut_view: wgpu::TextureView,
    waveline_lut_pipeline: wgpu::ComputePipeline,
    waveline_lut_bg: wgpu::BindGroup,
    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    palm_shadow_pipeline: wgpu::RenderPipeline,
    palm_shadow_bg: wgpu::BindGroup,
    sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    terrain_pipeline: wgpu::RenderPipeline,
    terrain_index_buf: wgpu::Buffer,
    terrain_index_count: u32,
    terrain_bgs: [wgpu::BindGroup; 2],
    wet_ssr_pipeline: wgpu::RenderPipeline,
    wet_ssr_bgl: wgpu::BindGroupLayout,
    ocean_pipeline: wgpu::RenderPipeline,
    ocean_bgl: wgpu::BindGroupLayout,
    _ocean_aux_bgl: wgpu::BindGroupLayout,
    ocean_aux_bg: wgpu::BindGroup,
    ocean_index_buf: wgpu::Buffer,
    ocean_index_count: u32,
    scene_ribbon_pipeline: wgpu::RenderPipeline,
    scene_curtain_pipeline: wgpu::RenderPipeline,
    scene_roller_pipeline: wgpu::RenderPipeline,
    _ribbon_aux_bgl: wgpu::BindGroupLayout,
    ribbon_aux_bg: wgpu::BindGroup,
    bloom_pipeline: wgpu::RenderPipeline,
    bloom_bgl: wgpu::BindGroupLayout,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    _dummy_bloom_tex: wgpu::Texture,
    dummy_bloom_view: wgpu::TextureView,
    palm_pipeline: wgpu::RenderPipeline,
    palm_bg: wgpu::BindGroup,
    palm_count: u32,
    refract: Option<RefractionTargets>,
    post: Option<PostTargets>,
    readback: Option<ReadbackCache>,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    static_vram_bytes: usize,
    last_light_vp: [[f32; 4]; 4],
    last_light_depth_range: f32,
}

impl ShorebreakSceneRenderer {
    /// Build a complete GPU shorebreak scene renderer using the given [`ShorebreakConfig`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: ShorebreakConfig,
    ) -> Result<Self, NeptuneError> {
        let field = ShorebreakField::new(device, queue, config)?;
        Self::from_field(device, queue, field)
    }

    /// Build a complete GPU shorebreak scene renderer over an existing [`ShorebreakField`]
    /// (for example one created with [`ShorebreakField::from_height_fn`] from Foreplay terrain).
    pub fn from_field(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut field: ShorebreakField,
    ) -> Result<Self, NeptuneError> {
        if field.gpu.is_none() {
            field.init_gpu(device, queue)?;
        }
        let color_format = field.config.color_format;
        let depth_format = field.config.depth_format;

        let swash = ShorebreakSwashMap::new(device, queue, &field)?;
        let ribbon = ShorebreakRibbonGpu::new(device, color_format, depth_format)?;
        let spindrift = SpindriftSprayGpu::new(device, &field, color_format, depth_format)?;

        // Live 3-cascade IFFT ocean (`Size128`) providing organic chop, normals, Jacobian foam & Toksvig roughness.
        let wind_dir_rad = field.config.offshore_wind_xz[1]
            .atan2(field.config.offshore_wind_xz[0]);
        let ifft_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 11.5,
            wind_dir_rad,
            fetch_km: 140.0,
            swell_factor: 0.45,
            choppiness: 0.92,
            foam_threshold: 0.72,
            foam_decay_rate: 0.65,
            depth_m: 12.0,
            jonswap_gamma: 3.3,
            gravity: SHOREBREAK_GRAVITY,
            wave_height_scale: IFFT_DEFAULT_WAVE_HEIGHT_SCALE,
            cascades: IfftCascadeParams::default_three_cascades(),
        };
        let ifft_ocean = IfftOceanGpu::new(device, queue, ifft_cfg);

        // Shared samplers.
        let repeat_mip_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shorebreak_repeat_mip_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sky_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shorebreak_sky_lut_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let shadow_cmp_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shorebreak_shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shorebreak_scene_uniforms"),
            size: std::mem::size_of::<ShorebreakGpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun = Vec3::from_array(field.config.sun_dir).normalize_or_zero();
        let (light_vp_mat, light_depth_range) = compute_sun_light_vp(sun);
        let shadow_uniforms_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_shadow_uniforms"),
            contents: bytemuck::bytes_of(&PalmShadowUniforms {
                light_vp: light_vp_mat.to_cols_array_2d(),
                sun_time: [sun.x, sun.y, sun.z, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let waveline_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_waveline_lut_params"),
            contents: bytemuck::bytes_of(&WaveLineLutParams {
                time_period_tau_sea: [
                    0.0,
                    field.config.wave_line_period_s,
                    field.config.tau_phase_base_s,
                    field.config.sea_level_y,
                ],
                domain_z_min_max: [-112.0, 92.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let sky_lut_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_sky_lut_params"),
            contents: bytemuck::bytes_of(&SkyLutParams {
                sun_dir_pad: [sun.x, sun.y, sun.z, 0.0],
                sun_col_pad: [
                    field.config.sun_color[0],
                    field.config.sun_color[1],
                    field.config.sun_color[2],
                    0.0,
                ],
                zenith_pad: [
                    field.config.sky_zenith[0],
                    field.config.sky_zenith[1],
                    field.config.sky_zenith[2],
                    0.0,
                ],
                horizon_time: [
                    field.config.sky_horizon[0],
                    field.config.sky_horizon[1],
                    field.config.sky_horizon[2],
                    0.0,
                ],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bloom_h_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_bloom_h_params"),
            contents: bytemuck::bytes_of(&BloomParams {
                inv_hdr_size: [1.0 / 1440.0, 1.0 / 810.0],
                threshold: 1.65,
                knee: 0.35,
                dir_x: 1.0,
                dir_y: 0.0,
                bloom_gain: 0.055,
                exposure: 1.12,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bloom_v_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_bloom_v_params"),
            contents: bytemuck::bytes_of(&BloomParams {
                inv_hdr_size: [1.0 / 360.0, 1.0 / 202.0],
                threshold: 0.0,
                knee: 0.0,
                dir_x: 0.0,
                dir_y: 1.0,
                bloom_gain: 0.055,
                exposure: 1.12,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let tonemap_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_tonemap_params"),
            contents: bytemuck::bytes_of(&TonemapParams {
                bloom_gain: 0.055,
                exposure: 1.12,
                vibrance: 1.32,
                bloom_enabled: 1.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Prebaked tileable 512x512 Rgba8Unorm Foam Height/Normal LUT (`[Nx, Ny, soft, hard]`).
        let foam_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_foam_lut_512"),
            size: wgpu::Extent3d {
                width: FOAM_LUT_SIZE,
                height: FOAM_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let foam_lut_view = foam_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Prebaked tileable 256x256 Rgba8Unorm Sand Micro-Grain Normal/AO/Glint LUT.
        let sand_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_sand_lut_256"),
            size: wgpu::Extent3d {
                width: SAND_LUT_SIZE,
                height: SAND_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let sand_lut_view = sand_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Baked 256x128 Rgba16Float Sky LUT (1 bilinear fetch per sky/reflection ray).
        let sky_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_sky_lut_256x128"),
            size: wgpu::Extent3d {
                width: SKY_LUT_WIDTH,
                height: SKY_LUT_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let sky_lut_view = sky_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Per-frame 6x256 WaveLine LUT (6 rows per wave line = 36 rows total, Rgba32Float exact f32).
        let waveline_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_waveline_lut_256x36"),
            size: wgpu::Extent3d {
                width: WAVELINE_LUT_WIDTH,
                height: (ACTIVE_WAVE_LINES as u32) * WAVELINE_LUT_ROWS_PER_LINE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let waveline_lut_view = waveline_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Dispatch startup bake for Foam LUT + Sand LUT + Sky LUT.
        let bake_foam_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_bake_foam_cs"),
            source: wgpu::ShaderSource::Wgsl(BAKE_FOAM_LUT_WGSL.into()),
        });
        let bake_foam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_bake_foam_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
        let bake_foam_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_bake_foam_pl"),
            bind_group_layouts: &[Some(&bake_foam_bgl)],
            immediate_size: 0,
        });
        let bake_foam_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_bake_foam_lut"),
            layout: Some(&bake_foam_pl),
            module: &bake_foam_mod,
            entry_point: Some("cs_bake_foam_lut"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let bake_foam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_bake_foam_bg"),
            layout: &bake_foam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&foam_lut_view),
            }],
        });

        let bake_sand_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_bake_sand_cs"),
            source: wgpu::ShaderSource::Wgsl(BAKE_SAND_LUT_WGSL.into()),
        });
        let bake_sand_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_bake_sand_lut"),
            layout: Some(&bake_foam_pl),
            module: &bake_sand_mod,
            entry_point: Some("cs_bake_sand_lut"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let bake_sand_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_bake_sand_bg"),
            layout: &bake_foam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&sand_lut_view),
            }],
        });

        let sky_lut_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_bake_sky_cs"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{BAKE_SKY_LUT_WGSL}").into(),
            ),
        });
        let sky_lut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_sky_lut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let sky_lut_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_sky_lut_pl"),
            bind_group_layouts: &[Some(&sky_lut_bgl)],
            immediate_size: 0,
        });
        let sky_lut_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_bake_sky_lut"),
            layout: Some(&sky_lut_pl),
            module: &sky_lut_mod,
            entry_point: Some("cs_bake_sky_lut"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let sky_lut_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_sky_lut_bg"),
            layout: &sky_lut_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sky_lut_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sky_lut_view),
                },
            ],
        });

        let waveline_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_waveline_lut_cs"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{BUILD_WAVELINE_LUT_WGSL}").into(),
            ),
        });
        let waveline_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_waveline_lut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let waveline_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_waveline_lut_pl"),
            bind_group_layouts: &[Some(&waveline_bgl)],
            immediate_size: 0,
        });
        let waveline_lut_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_build_waveline_lut"),
            layout: Some(&waveline_pl),
            module: &waveline_mod,
            entry_point: Some("cs_build_waveline_lut"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let waveline_lut_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_waveline_lut_bg"),
            layout: &waveline_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: waveline_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&waveline_lut_view),
                },
            ],
        });

        // Live `FluxCausticsGpu` (256x256) driven by IFFT cascade 2 normals via spheremap adapter.
        #[cfg(feature = "swe")]
        let (flux_caustics, caustics_adapter_pipeline, caustics_adapter_bg, caustics_normal_tex, caustics_normal_view, caustics_view) = {
            let fc = FluxCausticsGpu::new(device, CAUSTICS_RES)
                .map_err(|e| NeptuneError::Execution(format!("FluxCausticsGpu init failed: {e}")))?;
            let normal_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shorebreak_caustics_sphere_normal"),
                size: wgpu::Extent3d {
                    width: CAUSTICS_RES,
                    height: CAUSTICS_RES,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let normal_view = normal_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let adapt_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("shorebreak_ifft_nf_to_sphere_cs"),
                source: wgpu::ShaderSource::Wgsl(IFFT_NF_TO_SPHERE_WGSL.into()),
            });
            let adapt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shorebreak_ifft_nf_to_sphere_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
            let adapt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shorebreak_ifft_nf_to_sphere_pl"),
                bind_group_layouts: &[Some(&adapt_bgl)],
                immediate_size: 0,
            });
            let adapt_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_ifft_nf_to_sphere"),
                layout: Some(&adapt_pl),
                module: &adapt_mod,
                entry_point: Some("cs_ifft_nf_to_sphere"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            let adapt_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shorebreak_ifft_nf_to_sphere_bg"),
                layout: &adapt_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(ifft_ocean.cascade_normal_foam_view(2)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&repeat_mip_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&normal_view),
                    },
                ],
            });
            let cv = fc.caustics_view().clone();
            (fc, adapt_pipe, adapt_bg, normal_tex, normal_view, cv)
        };
        #[cfg(not(feature = "swe"))]
        let (caustics_fallback_tex, caustics_view) = {
            let t = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("shorebreak_caustics_fallback"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[0u8; 8],
            );
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };

        // Live `FluidParticlesGpu` fed by `ShorebreakField::lip_segments_buffer()` + surf-roller emitters.
        #[cfg(feature = "particles")]
        let (particles, lip_count_buf) = {
            let emitters = build_surf_particle_emitters(&field);
            let p_cfg = FluidParticlesConfig {
                particle_count: 24_576,
                gravity: -9.81,
                water_level_y: field.config.sea_level_y,
                wind_velocity: [
                    field.config.offshore_wind_xz[0],
                    0.35,
                    field.config.offshore_wind_xz[1],
                ],
                curl_frequency: 0.42,
                curl_amplitude: 3.2,
                mist_drag: 2.6,
                droplet_drag: 0.65,
                water_restitution: 0.25,
                impact_radial_expand: 2.8,
                mist_growth_rate: 0.55,
                mist_updraft: 1.4,
                respawn_enabled: true,
            };
            let mut ps = FluidParticlesGpu::new(device, p_cfg, &emitters);
            let count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shorebreak_particles_lip_count"),
                contents: bytemuck::cast_slice(&[0u32; 4]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            if let Some(lip_buf) = field.lip_segments_buffer() {
                ps.set_lip_segments_buffer(device, queue, lip_buf, &count_buf);
            }
            (ps, count_buf)
        };

        // Bake Foam, Sand, Sky LUTs and prime IFFT ocean once at init so frame 0 is immediately alive!
        {
            let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shorebreak_startup_bake"),
            });
            {
                let mut cpass = init_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("shorebreak_bake_luts_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&bake_foam_pipe);
                cpass.set_bind_group(0, &bake_foam_bg, &[]);
                cpass.dispatch_workgroups(FOAM_LUT_SIZE.div_ceil(8), FOAM_LUT_SIZE.div_ceil(8), 1);

                cpass.set_pipeline(&bake_sand_pipe);
                cpass.set_bind_group(0, &bake_sand_bg, &[]);
                cpass.dispatch_workgroups(SAND_LUT_SIZE.div_ceil(8), SAND_LUT_SIZE.div_ceil(8), 1);

                cpass.set_pipeline(&sky_lut_pipeline);
                cpass.set_bind_group(0, &sky_lut_bg, &[]);
                cpass.dispatch_workgroups(SKY_LUT_WIDTH.div_ceil(8), SKY_LUT_HEIGHT.div_ceil(8), 1);
            }
            ifft_ocean.encode_step(&mut init_enc, queue, 0.0, 1.0 / 60.0);
            queue.submit(Some(init_enc.finish()));
        }

        // 1024x1024 Directional Palm/Headland Shadow Map.
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_palm_shadow_1024"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Dummy 1x1 black bloom fallback for direct encode_tonemap_to_rgba8 calls.
        let dummy_bloom_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("shorebreak_dummy_bloom"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0u8; 8],
        );
        let dummy_bloom_view = dummy_bloom_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bathy_view = field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("Missing bathymetry view".into()))?;
        let sampler = field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;

        // Procedural instanced coastal coconut palms & dune/headland foliage silhouettes.
        let props = if field.config.use_cove_headland {
            build_coastal_props(&field.config)
        } else {
            Vec::new()
        };
        let palm_count = props.len() as u32;
        let palm_buf_bytes: Vec<u8> = if props.is_empty() {
            bytemuck::bytes_of(&CoastalPropInstance::default()).to_vec()
        } else {
            bytemuck::cast_slice(&props).to_vec()
        };
        let palm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_coastal_props"),
            contents: &palm_buf_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Directional Palm Shadow Pipeline (depth-only 1024x1024).
        let palm_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_palm_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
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
            ],
        });
        let palm_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_palm_shadow_pl"),
            bind_group_layouts: &[Some(&palm_shadow_bgl)],
            immediate_size: 0,
        });
        let palm_shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_palm_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{PALM_SHADOW_WGSL}").into(),
            ),
        });
        let palm_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_palm_shadow_pipeline"),
            layout: Some(&palm_shadow_pl),
            vertex: wgpu::VertexState {
                module: &palm_shadow_mod,
                entry_point: Some("vs_shadow"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let palm_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_palm_shadow_bg"),
            layout: &palm_shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: palm_buf.as_entire_binding(),
                },
            ],
        });

        // Sky dome pipeline (reads baked 256x128 Sky LUT + sharp analytical sun disc).
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_sky_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
            ],
        });
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_sky_pl"),
            bind_group_layouts: &[Some(&sky_bgl)],
            immediate_size: 0,
        });
        let sky_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_sky_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{SKY_WGSL}").into(),
            ),
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_sky_pipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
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
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_sky_bg"),
            layout: &sky_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sky_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sky_samp),
                },
            ],
        });

        // Adaptive 128x128 Terrain / Swash / Headland mesh with Foam LUT, Sand LUT, FluxCaustics, Shadow Map & Sky LUT.
        let terrain_indices = build_grid_indices(SCENE_TERRAIN_GRID, SCENE_TERRAIN_GRID);
        let terrain_index_count = terrain_indices.len() as u32;
        let terrain_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_terrain_indices"),
            contents: bytemuck::cast_slice(&terrain_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let tex_entry = |binding: u32, vis: wgpu::ShaderStages, dim: wgpu::TextureViewDimension, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        };
        let flt_2d = |b: u32, vis: wgpu::ShaderStages| {
            tex_entry(b, vis, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: true })
        };
        let terrain_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_terrain_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                flt_2d(1, wgpu::ShaderStages::VERTEX_FRAGMENT), // bathy
                flt_2d(2, wgpu::ShaderStages::VERTEX_FRAGMENT), // swash
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                flt_2d(4, wgpu::ShaderStages::FRAGMENT), // foam_lut
                flt_2d(5, wgpu::ShaderStages::FRAGMENT), // sand_lut
                flt_2d(6, wgpu::ShaderStages::FRAGMENT), // caustics
                flt_2d(7, wgpu::ShaderStages::FRAGMENT), // sky_lut
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(10, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth), // shadow_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let terrain_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_terrain_pl"),
            bind_group_layouts: &[Some(&terrain_bgl)],
            immediate_size: 0,
        });
        let terrain_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_terrain_swash_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{TERRAIN_SWASH_WGSL}").into(),
            ),
        });
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_terrain_pipeline"),
            layout: Some(&terrain_pl),
            vertex: wgpu::VertexState {
                module: &terrain_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let make_terrain_bg = |sw_idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &terrain_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniforms_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bathy_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(swash.view_at(sw_idx)) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&foam_lut_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&sand_lut_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&caustics_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&sky_lut_view) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&repeat_mip_samp) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&sky_samp) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&shadow_cmp_samp) },
                    wgpu::BindGroupEntry { binding: 12, resource: shadow_uniforms_buf.as_entire_binding() },
                ],
            })
        };
        let terrain_bgs = [
            make_terrain_bg(0, "shorebreak_terrain_bg_0"),
            make_terrain_bg(1, "shorebreak_terrain_bg_1"),
        ];

        // Mirror-Wet Sand SSR fullscreen overlay (`reflect_bank` reflecting palms & headland on wet beach).
        let wet_ssr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_wet_ssr_bgl"),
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
                flt_2d(1, wgpu::ShaderStages::FRAGMENT), // bathy
                flt_2d(2, wgpu::ShaderStages::FRAGMENT), // swash
                flt_2d(3, wgpu::ShaderStages::FRAGMENT), // refract_col
                tex_entry(4, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth), // refract_depth
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let wet_ssr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_wet_ssr_pl"),
            bind_group_layouts: &[Some(&wet_ssr_bgl)],
            immediate_size: 0,
        });
        let wet_ssr_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_wet_ssr_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{WET_SAND_SSR_WGSL}").into(),
            ),
        });
        let wet_ssr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_wet_ssr_pipeline"),
            layout: Some(&wet_ssr_pl),
            vertex: wgpu::VertexState {
                module: &wet_ssr_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &wet_ssr_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Adaptive 128x128 Shoaling Ocean mesh (`@group(0)` = existing 0..5, `@group(1)` = WaveLine/Sky/IFFT/Foam LUTs).
        let ocean_indices = build_grid_indices(SCENE_OCEAN_GRID, SCENE_OCEAN_GRID);
        let ocean_index_count = ocean_indices.len() as u32;
        let ocean_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_ocean_indices"),
            contents: bytemuck::cast_slice(&ocean_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let ocean_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_ocean_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                flt_2d(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                flt_2d(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                flt_2d(4, wgpu::ShaderStages::FRAGMENT),
                tex_entry(5, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth),
            ],
        });
        let aux_entries = [
            tex_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Float { filterable: false }), // waveline_lut (Rgba32Float)
            flt_2d(1, wgpu::ShaderStages::FRAGMENT), // sky_lut
            tex_entry(2, wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Float { filterable: true }), // ifft_disp
            tex_entry(3, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2Array, wgpu::TextureSampleType::Float { filterable: true }), // ifft_nf
            flt_2d(4, wgpu::ShaderStages::FRAGMENT), // foam_lut
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        let ocean_aux_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_ocean_aux_bgl"),
            entries: &aux_entries,
        });
        let ocean_aux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_ocean_aux_bg"),
            layout: &ocean_aux_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&waveline_lut_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sky_lut_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ifft_ocean.displacement_view()) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ifft_ocean.normal_foam_view()) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&foam_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&repeat_mip_samp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sky_samp) },
            ],
        });
        let ocean_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_ocean_pl"),
            bind_group_layouts: &[Some(&ocean_bgl), Some(&ocean_aux_bgl)],
            immediate_size: 0,
        });
        let ocean_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_shoaling_ocean_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{SHOALING_OCEAN_WGSL}").into(),
            ),
        });
        let ocean_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_shoaling_ocean_pipeline"),
            layout: Some(&ocean_pl),
            vertex: wgpu::VertexState {
                module: &ocean_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &ocean_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Upgraded Scene Barrel Ribbon / Curtain / Cauliflower Roller pipelines (`@group(0)` = existing 0..5, `@group(1)` = aux LUTs/IFFT).
        let ribbon_aux_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_ribbon_aux_bgl"),
            entries: &aux_entries,
        });
        let ribbon_aux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_ribbon_aux_bg"),
            layout: &ribbon_aux_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&waveline_lut_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&sky_lut_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(ifft_ocean.displacement_view()) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ifft_ocean.normal_foam_view()) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&foam_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&repeat_mip_samp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sky_samp) },
            ],
        });
        let scene_ribbon_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_scene_ribbon_pl"),
            bind_group_layouts: &[Some(ribbon.bind_group_layout()), Some(&ribbon_aux_bgl)],
            immediate_size: 0,
        });
        let scene_ribbon_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_scene_barrel_ribbon_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{BARREL_RIBBON_SHARED_FN}\n{BARREL_RIBBON_SCENE_WGSL}").into(),
            ),
        });
        let scene_ribbon_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_scene_barrel_ribbon_pipeline"),
            layout: Some(&scene_ribbon_pl),
            vertex: wgpu::VertexState {
                module: &scene_ribbon_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_ribbon_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let scene_curtain_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_scene_curtain_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{CURTAIN_SCENE_WGSL}").into(),
            ),
        });
        let scene_curtain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_scene_curtain_pipeline"),
            layout: Some(&scene_ribbon_pl),
            vertex: wgpu::VertexState {
                module: &scene_curtain_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_curtain_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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
        let scene_roller_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_scene_roller_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{IMPACT_ROLLER_SCENE_WGSL}").into(),
            ),
        });
        let scene_roller_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_scene_roller_pipeline"),
            layout: Some(&scene_ribbon_pl),
            vertex: wgpu::VertexState {
                module: &scene_roller_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_roller_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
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

        // Quarter-res 2-pass separable Bloom pipeline (`threshold = 1.35`, Karis average).
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_bloom_bgl"),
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
                flt_2d(1, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_bloom_pl"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let bloom_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_bloom_shader"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_WGSL.into()),
        });
        let bloom_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_bloom_pipeline"),
            layout: Some(&bloom_pl),
            vertex: wgpu::VertexState {
                module: &bloom_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &bloom_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // AgX Filmic + Karis-RCAS 5-Tap + Quarter-res Bloom tonemap pipeline.
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_tonemap_bgl"),
            entries: &[
                flt_2d(0, wgpu::ShaderStages::FRAGMENT), // hdr_tex
                flt_2d(1, wgpu::ShaderStages::FRAGMENT), // bloom_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_tonemap_pl"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });
        let tonemap_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_tonemap_shader"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_WGSL.into()),
        });
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_tonemap_pipeline"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &tonemap_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Upgraded Coconut Palm & Headland Shrub render pipeline.
        let palm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_palm_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                flt_2d(2, wgpu::ShaderStages::FRAGMENT), // sky_lut
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let palm_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_palm_pl"),
            bind_group_layouts: &[Some(&palm_bgl)],
            immediate_size: 0,
        });
        let palm_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shorebreak_coastal_palm_shader"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHOREBREAK_COMMON_WGSL}\n{COASTAL_PALM_WGSL}").into(),
            ),
        });
        let palm_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shorebreak_coastal_palm_pipeline"),
            layout: Some(&palm_pl),
            vertex: wgpu::VertexState {
                module: &palm_mod,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &palm_mod,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let palm_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_palm_bg"),
            layout: &palm_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: palm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sky_lut_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sky_samp) },
            ],
        });

        let foam_bytes = (FOAM_LUT_SIZE as usize) * (FOAM_LUT_SIZE as usize) * 4;
        let sand_bytes = (SAND_LUT_SIZE as usize) * (SAND_LUT_SIZE as usize) * 4;
        let sky_bytes = (SKY_LUT_WIDTH as usize) * (SKY_LUT_HEIGHT as usize) * 8;
        let wl_bytes = (WAVELINE_LUT_WIDTH as usize)
            * ((ACTIVE_WAVE_LINES as u32) * WAVELINE_LUT_ROWS_PER_LINE) as usize
            * 16;
        let shadow_bytes = (SHADOW_MAP_SIZE as usize) * (SHADOW_MAP_SIZE as usize) * 4;
        let static_vram_bytes = ((terrain_index_count + ocean_index_count) as usize) * 4
            + std::mem::size_of::<ShorebreakGpuUniforms>()
            + palm_buf_bytes.len()
            + foam_bytes
            + sand_bytes
            + sky_bytes
            + wl_bytes
            + shadow_bytes;

        Ok(Self {
            field,
            swash,
            ribbon,
            spindrift,
            ifft_ocean,
            ifft_primed: true,
            #[cfg(feature = "swe")]
            flux_caustics,
            #[cfg(feature = "swe")]
            caustics_adapter_pipeline,
            #[cfg(feature = "swe")]
            caustics_adapter_bg,
            #[cfg(feature = "swe")]
            _caustics_normal_tex: caustics_normal_tex,
            #[cfg(feature = "swe")]
            caustics_normal_view,
            #[cfg(not(feature = "swe"))]
            _caustics_fallback_tex: caustics_fallback_tex,
            _caustics_view: caustics_view,
            #[cfg(feature = "particles")]
            particles,
            #[cfg(feature = "particles")]
            lip_count_buf,
            #[cfg(all(feature = "particles", feature = "vapor"))]
            spray_volume: None,
            uniforms_buf,
            shadow_uniforms_buf,
            waveline_params_buf,
            sky_lut_params_buf,
            bloom_h_params_buf,
            bloom_v_params_buf,
            tonemap_params_buf,
            _repeat_mip_samp: repeat_mip_samp,
            _sky_samp: sky_samp,
            _shadow_cmp_samp: shadow_cmp_samp,
            _foam_lut_tex: foam_lut_tex,
            _foam_lut_view: foam_lut_view,
            _sand_lut_tex: sand_lut_tex,
            _sand_lut_view: sand_lut_view,
            _sky_lut_tex: sky_lut_tex,
            _sky_lut_view: sky_lut_view,
            sky_lut_pipeline,
            sky_lut_bg,
            sky_lut_dirty: false,
            _waveline_lut_tex: waveline_lut_tex,
            _waveline_lut_view: waveline_lut_view,
            waveline_lut_pipeline,
            waveline_lut_bg,
            _shadow_tex: shadow_tex,
            shadow_view,
            palm_shadow_pipeline,
            palm_shadow_bg,
            sky_pipeline,
            sky_bg,
            terrain_pipeline,
            terrain_index_buf,
            terrain_index_count,
            terrain_bgs,
            wet_ssr_pipeline,
            wet_ssr_bgl,
            ocean_pipeline,
            ocean_bgl,
            _ocean_aux_bgl: ocean_aux_bgl,
            ocean_aux_bg,
            ocean_index_buf,
            ocean_index_count,
            scene_ribbon_pipeline,
            scene_curtain_pipeline,
            scene_roller_pipeline,
            _ribbon_aux_bgl: ribbon_aux_bgl,
            ribbon_aux_bg,
            bloom_pipeline,
            bloom_bgl,
            tonemap_pipeline,
            tonemap_bgl,
            _dummy_bloom_tex: dummy_bloom_tex,
            dummy_bloom_view,
            palm_pipeline,
            palm_bg,
            palm_count,
            refract: None,
            post: None,
            readback: None,
            color_format,
            depth_format,
            static_vram_bytes,
            last_light_vp: light_vp_mat.to_cols_array_2d(),
            last_light_depth_range: light_depth_range,
        })
    }

    /// Borrow the underlying [`ShorebreakField`].
    #[inline]
    #[must_use]
    pub fn field(&self) -> &ShorebreakField {
        &self.field
    }

    /// Mutably borrow the underlying [`ShorebreakField`] (e.g., to update [`WaterImpactSlot`]s).
    #[inline]
    pub fn field_mut(&mut self) -> &mut ShorebreakField {
        &mut self.field
    }

    /// Borrow the hysteretic mirror-wet [`ShorebreakSwashMap`].
    #[inline]
    #[must_use]
    pub fn swash_map(&self) -> &ShorebreakSwashMap {
        &self.swash
    }

    /// Borrow the 3D overhanging [`ShorebreakRibbonGpu`] renderer.
    #[inline]
    #[must_use]
    pub fn ribbon_gpu(&self) -> &ShorebreakRibbonGpu {
        &self.ribbon
    }

    /// Borrow the 4D offshore [`SpindriftSprayGpu`] system.
    #[inline]
    #[must_use]
    pub fn spindrift_gpu(&self) -> &SpindriftSprayGpu {
        &self.spindrift
    }

    /// Total GPU VRAM bytes allocated across field, swash map, IFFT, caustics, particles, vapor, ribbons, spindrift, and snapshots.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        #[cfg_attr(not(any(feature = "swe", feature = "particles")), allow(unused_mut))]
        let mut bytes = self.field.allocated_vram_bytes()
            + self.swash.allocated_vram_bytes()
            + self.ribbon.allocated_vram_bytes()
            + self.spindrift.allocated_vram_bytes()
            + self.ifft_ocean.allocated_vram_bytes()
            + self.static_vram_bytes
            + self.refract.as_ref().map_or(0, |r| r.vram_bytes)
            + self.post.as_ref().map_or(0, |p| p.vram_bytes)
            + self.readback.as_ref().map_or(0, |rb| rb.vram_bytes);
        #[cfg(feature = "swe")]
        {
            bytes += self.flux_caustics.allocated_vram_bytes()
                + (CAUSTICS_RES as usize) * (CAUSTICS_RES as usize) * 8;
        }
        #[cfg(feature = "particles")]
        {
            bytes += self.particles.allocated_vram_bytes();
        }
        #[cfg(all(feature = "particles", feature = "vapor"))]
        {
            bytes += self.spray_volume.as_ref().map_or(0, FluidSprayVolume::allocated_vram_bytes);
        }
        bytes
    }

    fn ensure_refraction_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), NeptuneError> {
        if let Some(r) = &self.refract
            && r.width == width
            && r.height == height
        {
            return Ok(());
        }
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_refract_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_refract_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.depth_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bathy_view = self
            .field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("Missing bathymetry view".into()))?;
        let sampler = self
            .field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;
        let seg_buf = self
            .field
            .breaker_segments_buffer()
            .ok_or_else(|| NeptuneError::Execution("Missing breaker segments buffer".into()))?;

        let make_ocean_bg = |sw_idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.ocean_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniforms_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bathy_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(self.swash.view_at(sw_idx)) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&color_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&depth_view) },
                ],
            })
        };
        let ocean_bgs = [
            make_ocean_bg(0, "shorebreak_ocean_bg_0"),
            make_ocean_bg(1, "shorebreak_ocean_bg_1"),
        ];
        let make_wet_ssr_bg = |sw_idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.wet_ssr_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniforms_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bathy_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(self.swash.view_at(sw_idx)) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&color_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&depth_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        };
        let wet_ssr_bgs = [
            make_wet_ssr_bg(0, "shorebreak_wet_ssr_bg_0"),
            make_wet_ssr_bg(1, "shorebreak_wet_ssr_bg_1"),
        ];
        let ribbon_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_ribbon_bg"),
            layout: self.ribbon.bind_group_layout(),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bathy_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&color_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 5, resource: seg_buf.as_entire_binding() },
            ],
        });
        let spindrift_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_spindrift_bg"),
            layout: self.spindrift.render_bind_group_layout(),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniforms_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.spindrift.splats_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(bathy_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });

        #[cfg(all(feature = "particles", feature = "vapor"))]
        {
            let mut sv = FluidSprayVolume::new(
                device,
                self.particles.particle_buffer(),
                self.particles.alive_indices_buffer(),
                self.color_format,
                width,
                height,
                &depth_view,
            );
            sv.params = FluidSprayVolumeParams {
                k_ext: 0.46,
                k_sun: 0.34,
                phase_g: 0.68,
                powder_k: 1.45,
                shutter_s: 1.0 / 60.0,
                max_stretch_radii: 3.0,
                mist_radius_scale: 0.82,
                sun_radiance: [2.35, 1.65, 1.02],
                sky_ambient: [0.48, 0.56, 0.64],
                rainbow_intensity: 0.0,
                ..Default::default()
            };
            self.spray_volume = Some(sv);
        }

        let vram_bytes = (width as usize) * (height as usize) * 12;
        self.refract = Some(RefractionTargets {
            width,
            height,
            color_tex,
            _color_view: color_view,
            depth_tex,
            _depth_view: depth_view,
            ocean_bgs,
            ribbon_bg,
            wet_ssr_bgs,
            spindrift_bg,
            vram_bytes,
        });
        Ok(())
    }

    fn ensure_post_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if let Some(p) = &self.post
            && p.width == width
            && p.height == height
        {
            return;
        }
        let bloom_w = (width / 4).max(1);
        let bloom_h = (height / 4).max(1);
        let bsize = wgpu::Extent3d {
            width: bloom_w,
            height: bloom_h,
            depth_or_array_layers: 1,
        };
        let make_b = |label: &str| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: bsize,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };
        let (bloom_a_tex, bloom_a_view) = make_b("shorebreak_bloom_a");
        let (bloom_b_tex, bloom_b_view) = make_b("shorebreak_bloom_b");
        self.post = Some(PostTargets {
            width,
            height,
            bloom_w,
            bloom_h,
            _bloom_a_tex: bloom_a_tex,
            bloom_a_view,
            _bloom_b_tex: bloom_b_tex,
            bloom_b_view,
            vram_bytes: (bloom_w as usize) * (bloom_h as usize) * 16,
        });
        // Invalidate cached readback bind groups since bloom views changed.
        self.readback = None;
    }

    fn ensure_readback_cache(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), NeptuneError> {
        self.ensure_post_targets(device, width, height);
        if let Some(rb) = &self.readback
            && rb.width == width
            && rb.height == height
        {
            return Ok(());
        }
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_hdr_target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_depth_target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shorebreak_rgba8_out"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let row_bytes = width * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shorebreak_rgba8_readback"),
            size: (padded_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = self
            .field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;
        let post = self
            .post
            .as_ref()
            .ok_or_else(|| NeptuneError::Execution("Post targets missing".into()))?;
        let bloom_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_bloom_h_bg"),
            layout: &self.bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.bloom_h_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        let bloom_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_bloom_v_bg"),
            layout: &self.bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.bloom_v_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&post.bloom_a_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_tonemap_cached_bg"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&post.bloom_b_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.tonemap_params_buf.as_entire_binding() },
            ],
        });
        let vram_bytes = (width as usize) * (height as usize) * 16
            + (padded_row as usize) * (height as usize);
        self.readback = Some(ReadbackCache {
            width,
            height,
            hdr_tex,
            _hdr_view: hdr_view,
            depth_tex,
            _depth_view: depth_view,
            out_tex,
            out_view,
            readback_buf,
            padded_row,
            bloom_h_bg,
            bloom_v_bg,
            tonemap_bg,
            vram_bytes,
        });
        Ok(())
    }

    /// Encode compute updates (IFFT ocean, WaveLine LUT, FluxCaustics, Eikonal wavefront, breakers,
    /// hysteretic swash, spindrift, and `FluidParticlesGpu`), shadow map, opaque terrain/palms,
    /// wet-sand SSR, ocean, 3D barrels/curtains/cauliflower rollers, and volumetric spray into
    /// caller-owned `color_tex` and `depth_tex`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_tex: &wgpu::Texture,
        depth_tex: &wgpu::Texture,
        width: u32,
        height: u32,
        camera: &ShorebreakCamera,
        step_sim: bool,
    ) -> Result<(), NeptuneError> {
        if width == 0 || height == 0 {
            return Err(NeptuneError::InvalidDimensions(width, height));
        }
        self.ensure_refraction_targets(device, width, height)?;

        let cfg = self.field.config.clone();
        let sun = Vec3::from_array(cfg.sun_dir).normalize_or_zero();
        let uniforms = ShorebreakGpuUniforms {
            view_proj: camera.view_proj,
            inv_view_proj: camera.inv_view_proj,
            view: camera.view,
            cam_time: [
                camera.position[0],
                camera.position[1],
                camera.position[2],
                camera.time_secs,
            ],
            sun_dt: [sun.x, sun.y, sun.z, camera.dt_secs.max(0.0)],
            sun_color_sss: [
                cfg.sun_color[0],
                cfg.sun_color[1],
                cfg.sun_color[2],
                cfg.sss_strength,
            ],
            ambient_sea: [
                cfg.sky_ambient[0],
                cfg.sky_ambient[1],
                cfg.sky_ambient[2],
                cfg.sea_level_y,
            ],
            sky_zenith_period: [
                cfg.sky_zenith[0],
                cfg.sky_zenith[1],
                cfg.sky_zenith[2],
                cfg.wave_line_period_s,
            ],
            sky_horizon_tau: [
                cfg.sky_horizon[0],
                cfg.sky_horizon[1],
                cfg.sky_horizon[2],
                cfg.tau_phase_base_s,
            ],
            jerlov_churn: [
                cfg.jerlov_mu[0],
                cfg.jerlov_mu[1],
                cfg.jerlov_mu[2],
                cfg.sand_churn_strength,
            ],
            domain_rect: [
                cfg.domain_origin_xz[0],
                cfg.domain_origin_xz[1],
                cfg.domain_size_xz[0],
                cfg.domain_size_xz[1],
            ],
            wind_grid: [
                cfg.offshore_wind_xz[0],
                cfg.offshore_wind_xz[1],
                cfg.sanitized_grid_dim() as f32,
                if cfg.use_cove_headland { 1.0 } else { 0.0 },
            ],
            viewport_planes: [width as f32, height as f32, camera.near, camera.far],
            impacts: self.field.impacts,
        };
        queue.write_buffer(&self.uniforms_buf, 0, bytemuck::bytes_of(&uniforms));

        let (light_vp_mat, light_depth_range) = compute_sun_light_vp(sun);
        self.last_light_vp = light_vp_mat.to_cols_array_2d();
        self.last_light_depth_range = light_depth_range;
        queue.write_buffer(
            &self.shadow_uniforms_buf,
            0,
            bytemuck::bytes_of(&PalmShadowUniforms {
                light_vp: self.last_light_vp,
                sun_time: [sun.x, sun.y, sun.z, camera.time_secs],
            }),
        );
        queue.write_buffer(
            &self.waveline_params_buf,
            0,
            bytemuck::bytes_of(&WaveLineLutParams {
                time_period_tau_sea: [
                    camera.time_secs,
                    cfg.wave_line_period_s,
                    cfg.tau_phase_base_s,
                    cfg.sea_level_y,
                ],
                domain_z_min_max: [-112.0, 92.0, 0.0, 0.0],
            }),
        );

        // 1) Compute passes: Sky LUT (when dirty), IFFT ocean, WaveLine LUT, Caustics, Eikonal, Swash, Spindrift, Particles.
        if self.sky_lut_dirty {
            queue.write_buffer(
                &self.sky_lut_params_buf,
                0,
                bytemuck::bytes_of(&SkyLutParams {
                    sun_dir_pad: [sun.x, sun.y, sun.z, 0.0],
                    sun_col_pad: [cfg.sun_color[0], cfg.sun_color[1], cfg.sun_color[2], 0.0],
                    zenith_pad: [cfg.sky_zenith[0], cfg.sky_zenith[1], cfg.sky_zenith[2], 0.0],
                    horizon_time: [cfg.sky_horizon[0], cfg.sky_horizon[1], cfg.sky_horizon[2], camera.time_secs],
                }),
            );
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shorebreak_sky_lut_refresh"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.sky_lut_pipeline);
            cpass.set_bind_group(0, &self.sky_lut_bg, &[]);
            cpass.dispatch_workgroups(SKY_LUT_WIDTH.div_ceil(8), SKY_LUT_HEIGHT.div_ceil(8), 1);
            self.sky_lut_dirty = false;
        }

        if step_sim || !self.ifft_primed {
            self.ifft_ocean.encode_step(
                encoder,
                queue,
                camera.time_secs,
                camera.dt_secs.max(1.0 / 120.0),
            );
            self.ifft_primed = true;
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shorebreak_waveline_lut_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.waveline_lut_pipeline);
            cpass.set_bind_group(0, &self.waveline_lut_bg, &[]);
            cpass.dispatch_workgroups(
                WAVELINE_LUT_WIDTH.div_ceil(64),
                ACTIVE_WAVE_LINES as u32,
                1,
            );
            #[cfg(feature = "swe")]
            {
                cpass.set_pipeline(&self.caustics_adapter_pipeline);
                cpass.set_bind_group(0, &self.caustics_adapter_bg, &[]);
                cpass.dispatch_workgroups(CAUSTICS_RES.div_ceil(8), CAUSTICS_RES.div_ceil(8), 1);
            }
        }

        #[cfg(feature = "swe")]
        {
            self.flux_caustics.encode_step_from_normal_map(
                device,
                queue,
                encoder,
                &self.caustics_normal_view,
                sun.to_array(),
                camera.time_secs,
                0.85,
                2.6,
            );
        }

        self.field.encode_update(queue, encoder, camera.time_secs, false);

        if step_sim && camera.dt_secs > 0.0 {
            self.swash
                .encode_step(queue, encoder, &self.field.config, camera.time_secs, camera.dt_secs);
            self.spindrift
                .encode_emit(queue, encoder, &self.field.config, camera.time_secs, camera.dt_secs);
            #[cfg(feature = "particles")]
            {
                if let Some(ind_buf) = self.field.indirect_roller_buffer() {
                    encoder.copy_buffer_to_buffer(ind_buf, 4, &self.lip_count_buf, 0, 4);
                    encoder.copy_buffer_to_buffer(ind_buf, 4, &self.lip_count_buf, 4, 4);
                }
                self.particles.upload_uniforms(queue, camera.dt_secs);
                self.particles.encode_step(encoder);
                self.particles.encode_compact_alive(encoder);
            }
        }

        // 2) Directional Palm/Headland Shadow Pass (1024x1024 Depth32Float).
        if self.palm_count > 0 {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_palm_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            spass.set_pipeline(&self.palm_shadow_pipeline);
            spass.set_bind_group(0, &self.palm_shadow_bg, &[]);
            spass.draw(0..PALM_VERTS_PER_INSTANCE, 0..self.palm_count);
        }

        let sw_idx = self.swash.active_index();
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 3) Pass 1: Baked Sky dome + 128x128 Terrain/Swash/FoamLUT/SandLUT/FluxCaustics/Shadow + Detailed Palms.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_pass1_opaque"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.03,
                            b: 0.05,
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
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.sky_bg, &[]);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(&self.terrain_pipeline);
            pass.set_bind_group(0, &self.terrain_bgs[sw_idx], &[]);
            pass.set_index_buffer(self.terrain_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.terrain_index_count, 0, 0..1);

            if self.palm_count > 0 {
                pass.set_pipeline(&self.palm_pipeline);
                pass.set_bind_group(0, &self.palm_bg, &[]);
                pass.draw(0..PALM_VERTS_PER_INSTANCE, 0..self.palm_count);
            }
        }

        // 4) Copy color & depth for seabed refraction, wet-sand SSR, ocean SSR, and soft particle fade.
        let copy_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let refract = self
            .refract
            .as_ref()
            .ok_or_else(|| NeptuneError::Execution("Refraction targets missing".into()))?;
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &refract.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            copy_size,
        );
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &refract.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            copy_size,
        );

        let indirect_buf = self
            .field
            .indirect_roller_buffer()
            .ok_or_else(|| NeptuneError::Execution("Indirect roller buffer missing".into()))?;

        // 5) Pass 2: Wet-sand SSR (`reflect_bank`) + Shoaling Ocean + Seamless 3D Barrels + Porous Curtains + Cauliflower Rollers + Spindrift.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_pass2_water_fx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.wet_ssr_pipeline);
            pass.set_bind_group(0, &refract.wet_ssr_bgs[sw_idx], &[]);
            pass.draw(0..3, 0..1);

            pass.set_pipeline(&self.ocean_pipeline);
            pass.set_bind_group(0, &refract.ocean_bgs[sw_idx], &[]);
            pass.set_bind_group(1, &self.ocean_aux_bg, &[]);
            pass.set_index_buffer(self.ocean_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.ocean_index_count, 0, 0..1);

            pass.set_bind_group(0, &refract.ribbon_bg, &[]);
            pass.set_bind_group(1, &self.ribbon_aux_bg, &[]);
            pass.set_pipeline(&self.scene_ribbon_pipeline);
            pass.set_index_buffer(self.ribbon.ribbon_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.ribbon.ribbon_index_count, 0, 0..(ACTIVE_WAVE_LINES as u32));

            pass.set_pipeline(&self.scene_curtain_pipeline);
            pass.set_index_buffer(self.ribbon.curtain_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.ribbon.curtain_index_count, 0, 0..(ACTIVE_WAVE_LINES as u32));

            pass.set_pipeline(&self.scene_roller_pipeline);
            pass.draw_indirect(indirect_buf, 0);

            self.spindrift.encode_draw(&mut pass, &refract.spindrift_bg);
        }

        // 6) Copy final water depth for soft volumetric spray clipping, then composite `FluidSprayVolume`.
        #[cfg(all(feature = "particles", feature = "vapor"))]
        if let Some(sv) = self.spray_volume.as_mut() {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &refract.depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                copy_size,
            );
            let v = camera.view;
            let cam_right = [v[0][0], v[1][0], v[2][0]];
            let cam_up = [v[0][1], v[1][1], v[2][1]];
            let cam_forward = [-v[0][2], -v[1][2], -v[2][2]];
            let spray_frame = FluidSprayVolumeFrame {
                view_proj: camera.view_proj,
                inv_view_proj: camera.inv_view_proj,
                sun_view_proj: self.last_light_vp,
                sun_depth_range_m: self.last_light_depth_range,
                cam_pos: camera.position,
                cam_right,
                cam_up,
                cam_forward,
                sun_dir: sun.to_array(),
                near: camera.near,
                far: camera.far,
            };
            sv.set_time_s(camera.time_secs);
            sv.encode(
                queue,
                encoder,
                self.particles.indirect_args_buffer(),
                &spray_frame,
                &color_view,
            );
        }

        Ok(())
    }

    fn encode_bloom_passes(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bloom_h_bg: &wgpu::BindGroup,
        bloom_v_bg: &wgpu::BindGroup,
        width: u32,
        height: u32,
    ) {
        let Some(post) = &self.post else {
            return;
        };
        queue.write_buffer(
            &self.bloom_h_params_buf,
            0,
            bytemuck::bytes_of(&BloomParams {
                inv_hdr_size: [1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32],
                threshold: 1.65,
                knee: 0.35,
                dir_x: 1.0,
                dir_y: 0.0,
                bloom_gain: 0.055,
                exposure: 1.12,
            }),
        );
        queue.write_buffer(
            &self.bloom_v_params_buf,
            0,
            bytemuck::bytes_of(&BloomParams {
                inv_hdr_size: [1.0 / post.bloom_w.max(1) as f32, 1.0 / post.bloom_h.max(1) as f32],
                threshold: 0.0,
                knee: 0.0,
                dir_x: 0.0,
                dir_y: 1.0,
                bloom_gain: 0.055,
                exposure: 1.12,
            }),
        );
        {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_bloom_h_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &post.bloom_a_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(&self.bloom_pipeline);
            p.set_bind_group(0, bloom_h_bg, &[]);
            p.draw(0..3, 0..1);
        }
        {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_bloom_v_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &post.bloom_b_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(&self.bloom_pipeline);
            p.set_bind_group(0, bloom_v_bg, &[]);
            p.draw(0..3, 0..1);
        }
    }

    /// Encode AgX Filmic + Karis-RCAS 5-Tap tonemapping from an HDR `Rgba16Float` view into an
    /// `Rgba8Unorm` target view (uses cached quarter-res bloom when available).
    pub fn encode_tonemap_to_rgba8(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        out_rgba8_view: &wgpu::TextureView,
    ) -> Result<(), NeptuneError> {
        let sampler = self
            .field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;
        let bloom_view = self
            .post
            .as_ref()
            .map_or(&self.dummy_bloom_view, |p| &p.bloom_b_view);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_tonemap_bg"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bloom_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.tonemap_params_buf.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shorebreak_tonemap_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out_rgba8_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.tonemap_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    /// Render a single frame to cached GPU targets (zero CPU readback) and wait for GPU completion
    /// — ideal for accurate real-time frame-time benchmarking on Metal/Vulkan/DX12.
    pub fn render_frame_gpu_timing_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        camera: &ShorebreakCamera,
        step_sim: bool,
    ) -> Result<(), NeptuneError> {
        if width == 0 || height == 0 {
            return Err(NeptuneError::InvalidDimensions(width, height));
        }
        self.ensure_readback_cache(device, width, height)?;
        let (hdr_tex, depth_tex, out_view, bloom_h_bg, bloom_v_bg, tonemap_bg) = {
            let Some(rb) = self.readback.as_ref() else {
                return Err(NeptuneError::Execution("Readback cache missing".into()));
            };
            (
                rb.hdr_tex.clone(),
                rb.depth_tex.clone(),
                rb.out_view.clone(),
                rb.bloom_h_bg.clone(),
                rb.bloom_v_bg.clone(),
                rb.tonemap_bg.clone(),
            )
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shorebreak_gpu_frame"),
        });
        self.encode_render(
            device,
            queue,
            &mut encoder,
            &hdr_tex,
            &depth_tex,
            width,
            height,
            camera,
            step_sim,
        )?;
        self.encode_bloom_passes(queue, &mut encoder, &bloom_h_bg, &bloom_v_bg, width, height);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_tonemap_cached_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        Ok(())
    }

    /// Render a single frame headlessly using cached targets and return tightly-packed
    /// `width * height * 4` RGBA8 bytes.
    pub fn render_to_rgba8_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        camera: &ShorebreakCamera,
        step_sim: bool,
    ) -> Result<Vec<u8>, NeptuneError> {
        if width == 0 || height == 0 {
            return Err(NeptuneError::InvalidDimensions(width, height));
        }
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        self.ensure_readback_cache(device, width, height)?;

        let (hdr_tex, depth_tex, out_tex, out_view, readback_buf, padded_row, bloom_h_bg, bloom_v_bg, tonemap_bg) = {
            let Some(rb) = self.readback.as_ref() else {
                return Err(NeptuneError::Execution("Readback cache missing".into()));
            };
            (
                rb.hdr_tex.clone(),
                rb.depth_tex.clone(),
                rb.out_tex.clone(),
                rb.out_view.clone(),
                rb.readback_buf.clone(),
                rb.padded_row,
                rb.bloom_h_bg.clone(),
                rb.bloom_v_bg.clone(),
                rb.tonemap_bg.clone(),
            )
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("shorebreak_headless_frame"),
        });
        self.encode_render(
            device,
            queue,
            &mut encoder,
            &hdr_tex,
            &depth_tex,
            width,
            height,
            camera,
            step_sim,
        )?;
        self.encode_bloom_passes(queue, &mut encoder, &bloom_h_bg, &bloom_v_bg, width, height);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shorebreak_tonemap_cached_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        rx.recv()
            .map_err(|e| NeptuneError::Execution(format!("Readback channel failed: {e}")))??;

        let row_bytes = width * 4;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| NeptuneError::Execution(format!("Map range failed: {e}")))?;
        let mut pixels = Vec::with_capacity((row_bytes * height) as usize);
        for y in 0..height {
            let start = (y * padded_row) as usize;
            pixels.extend_from_slice(&mapped[start..start + row_bytes as usize]);
        }
        drop(mapped);
        readback_buf.unmap();
        Ok(pixels)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct CoastalPropInstance {
    /// `[base_x, base_y, base_z, height_or_radius_m]`
    base_h: [f32; 4],
    /// `[lean_x, lean_z, seed, kind]` (`kind`: `0.0 = coconut palm`, `1.0 = coastal shrub`)
    lean_seed_kind: [f32; 4],
}

fn build_coastal_props(cfg: &ShorebreakConfig) -> Vec<CoastalPropInstance> {
    let mut seed_state = 0xC0A5_7A1F_0123_4567_u64;
    let mut rand01 = || -> f32 {
        seed_state = seed_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed_state >> 40) as u32 as f32) / 16_777_216.0_f32
    };
    let mut out = Vec::with_capacity(280);
    // 1) Lush right-side tropical dune-line palm grove curving gracefully toward the headland.
    for i in 0..88 {
        let t = (i as f32) / 87.0;
        let z = 38.0 - t * 148.0 + (rand01() - 0.5) * 3.6;
        let x_sh = cove_shore_x_cpu(z);
        let inland = if z > -55.0 {
            11.8 + rand01() * 17.5
        } else {
            3.5 + rand01() * 26.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 0.50 {
            continue;
        }
        let h = if z > -55.0 {
            6.5 + rand01() * 5.2
        } else {
            5.4 + rand01() * 5.6
        };
        let lean_x = -0.20 - rand01() * 0.44;
        let lean_z = (rand01() - 0.5) * 0.36;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.18, z, h],
            lean_seed_kind: [lean_x, lean_z, rand01() * 100.0, 0.0],
        });
    }
    // 2) Dense headland crown palms forming the signature silhouette against golden sky haze.
    for _ in 0..56 {
        let z = -60.0 - rand01() * 54.0;
        let x_sh = cove_shore_x_cpu(z);
        let inland = 4.2 + rand01() * 34.0;
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 1.1 {
            continue;
        }
        let h = 4.8 + rand01() * 5.8;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.18, z, h],
            lean_seed_kind: [-0.26 + (rand01() - 0.5) * 0.45, (rand01() - 0.5) * 0.45, rand01() * 100.0, 0.0],
        });
    }
    // 3) Lush tropical sea-grape / fern clusters grounding the dune line and headland ridge.
    for i in 0..136 {
        let t = (i as f32) / 135.0;
        let z = 38.0 - t * 150.0 + (rand01() - 0.5) * 3.0;
        let x_sh = cove_shore_x_cpu(z);
        let inland = if z > -55.0 {
            10.8 + rand01() * 14.0
        } else {
            2.2 + rand01() * 28.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 0.42 {
            continue;
        }
        let rad = 1.25 + rand01() * 1.65;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.14, z, rad],
            lean_seed_kind: [(rand01() - 0.5) * 0.15, (rand01() - 0.5) * 0.15, rand01() * 100.0, 1.0],
        });
    }
    out
}

fn build_grid_indices(nx: u32, nz: u32) -> Vec<u32> {
    let mut indices = Vec::with_capacity((nx * nz * 6) as usize);
    let stride = nx + 1;
    for j in 0..nz {
        for i in 0..nx {
            let a = j * stride + i;
            let b = a + 1;
            let c = (j + 1) * stride + i;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    indices
}

// ============================================================================
// WGSL Shaders (Shared Physics, LUT Bakes, IFFT, Caustics, SSR, AgX/RCAS/Bloom)
// ============================================================================

const SHOREBREAK_COMMON_WGSL: &str = r#"
const SB_PI: f32 = 3.14159265;
const SB_G: f32 = 9.81;
const SB_ACTIVE_LINES: u32 = 6u;
const SB_RIBBON_NU: u32 = 84u;
const SB_RIBBON_NALONG: u32 = 256u;
const SB_CURTAIN_NV: u32 = 12u;
const SB_WL_WIDTH: i32 = 256;
const SB_WL_Z_MIN: f32 = -112.0;
const SB_WL_Z_MAX: f32 = 92.0;

struct ImpactSlot {
    pos_radius_strength: vec4<f32>,
    vel_foam_age: vec4<f32>,
};

struct ShorebreakUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    cam_time: vec4<f32>,
    sun_dt: vec4<f32>,
    sun_color_sss: vec4<f32>,
    ambient_sea: vec4<f32>,
    sky_zenith_period: vec4<f32>,
    sky_horizon_tau: vec4<f32>,
    jerlov_churn: vec4<f32>,
    domain_rect: vec4<f32>,
    wind_grid: vec4<f32>,
    viewport_planes: vec4<f32>,
    impacts: array<ImpactSlot, 8>,
};

fn sb_sstep(a: f32, b: f32, x: f32) -> f32 {
    let d = b - a;
    if (abs(d) < 1e-6) {
        return select(0.0, 1.0, x >= b);
    }
    let t = clamp((x - a) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn sb_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn sb_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(sb_hash21(i), sb_hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(sb_hash21(i + vec2<f32>(0.0, 1.0)), sb_hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn sb_fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i = i + 1) {
        acc += amp * sb_noise2(p);
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p;
        amp *= 0.5;
    }
    return acc;
}

fn sb_voronoi_lace(p: vec2<f32>) -> f32 {
    let ip = floor(p);
    let fp = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let g = vec2<f32>(f32(dx), f32(dy));
            let rnd = vec2<f32>(sb_hash21(ip + g), sb_hash21(ip + g + vec2<f32>(37.2, 17.9)));
            let o = 0.5 + 0.42 * sin(rnd * 6.28318);
            let r = g + o - fp;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    let edge = sqrt(d2) - sqrt(d1);
    return 1.0 - smoothstep(0.02, 0.14, edge);
}

// Physical Schlick Fresnel for air-water dielectric interface (IOR 1.333 -> F0 = 0.0204).
fn sb_fresnel_water(cos_theta: f32) -> f32 {
    let r0 = 0.0204;
    return r0 + (1.0 - r0) * pow(max(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0), 5.0);
}

fn sb_hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.04);
    return (1.0 - g2) / (4.0 * SB_PI * pow(denom, 1.5));
}

fn sb_sky_color(dir_in: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>, zenith: vec3<f32>, horizon: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir_in);
    let elev = clamp(d.y, 0.0, 1.0);
    let sun_dot = max(dot(d, sun_dir), 0.0);
    let horiz_d = normalize(vec3<f32>(d.x, 0.015, d.z));
    let horiz_s = normalize(vec3<f32>(sun_dir.x, 0.015, sun_dir.z));
    let az = max(dot(horiz_d, horiz_s), 0.0);
    let az_glow = pow(az, 2.1);

    // Hero-concept golden-hour Rayleigh sky: warm apricot horizon left -> soft champagne mid -> crisp pastel azure right/upper sky!
    let cool_hor = vec3<f32>(0.52, 0.64, 0.78);
    let warm_hor = mix(cool_hor, horizon * vec3<f32>(1.36, 1.06, 0.70), 0.22 + 0.78 * pow(az, 2.6));
    let mid_cool = vec3<f32>(0.18, 0.42, 0.72);
    let mid_warm = vec3<f32>(0.98, 0.76, 0.46);
    let mid_sky = mix(mid_cool, mid_warm, pow(az, 2.8) * 0.85);
    let t1 = smoothstep(0.0, 0.22, pow(max(elev, 0.0001), 0.66));
    let t2 = smoothstep(0.14, 0.68, elev);
    var col = mix(warm_hor, mid_sky, t1);
    col = mix(col, vec3<f32>(0.11, 0.31, 0.62), t2);

    // Focused warm Mie glow hugging the western sunset (keeps upper-right sky pastel blue!).
    col += sun_col * (0.20 * pow(sun_dot, 6.2) + 0.16 * pow(az, 3.2) * exp(-elev * 6.8));
    col += sun_col * (0.44 * pow(sun_dot, 54.0));

    // Layered coastal cumulus clouds lit peach-gold underneath with crisp slate-blue shadows.
    if (d.y > 0.018) {
        let cp = d.xz / (d.y + 0.12) * 1.35;
        let warp = vec2<f32>(sb_fbm2(cp * 0.58 + vec2<f32>(2.1, 4.3)), sb_fbm2(cp * 0.58 + vec2<f32>(-1.7, 3.2))) - 0.5;
        let c1 = sb_fbm2(cp * vec2<f32>(1.05, 1.28) + warp * 0.90 + vec2<f32>(1.4, -0.6));
        let c2 = sb_fbm2(cp * 2.55 + vec2<f32>(4.2, 1.9));
        let cloud_base = c1 * 0.74 + c2 * 0.26;
        let cmask = smoothstep(0.46, 0.76, cloud_base) * smoothstep(0.02, 0.11, d.y) * smoothstep(0.88, 0.20, d.y);
        let cp_s = cp + horiz_s.xz * 0.18;
        let c_sun = sb_fbm2(cp_s * vec2<f32>(1.05, 1.28) + warp * 0.90 + vec2<f32>(1.4, -0.6));
        let edge_lit = clamp((cloud_base - c_sun) * 4.8 + 0.50, 0.0, 1.0);
        let c_shadow = mix(vec3<f32>(0.20, 0.27, 0.37), vec3<f32>(0.42, 0.33, 0.27), az_glow * 0.65);
        let c_gold = warm_hor * 1.15 + sun_col * (0.22 + 0.36 * pow(sun_dot, 2.0));
        let c_lit = mix(c_shadow, c_gold, edge_lit * (0.38 + 0.62 * pow(az, 0.78)));
        col = mix(col, c_lit, cmask * 0.86);
    }
    return col;
}

fn sb_sky_lut_uv(dir_in: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir_in);
    let u = fract(atan2(d.z, d.x) / (2.0 * SB_PI) + 0.5);
    let v = 1.0 - sqrt(clamp(d.y, 0.0, 1.0));
    return vec2<f32>(u, clamp(v, 0.004, 0.996));
}

fn sb_sample_sky_lut(dir_in: vec3<f32>, sky_lut: texture_2d<f32>, sky_samp: sampler) -> vec3<f32> {
    return textureSampleLevel(sky_lut, sky_samp, sb_sky_lut_uv(dir_in), 0.0).rgb;
}

fn sb_cove_shore_x(z: f32) -> f32 {
    let zn = clamp(z / 80.0, -1.6, 1.6);
    return 18.0 + 13.0 * sin(zn) - 28.0 * sb_sstep(-20.0, -115.0, z);
}

fn sb_cove_dx_dz(z: f32) -> f32 {
    return (sb_cove_shore_x(z + 0.25) - sb_cove_shore_x(z - 0.25)) / 0.5;
}

fn sb_cove_bar_shift(z: f32) -> f32 {
    return 3.8 * sin(z * 0.042 + 0.55) + 1.9 * cos(z * 0.075 - 0.3);
}

fn sb_cove_bed_height(x: f32, z: f32) -> f32 {
    let x_sh = sb_cove_shore_x(z);
    let u = x_sh - x;
    let cusp = 0.75 * sin(z * 0.145 + 0.4) * exp(-u * u * 0.015);
    let u_eff = u + cusp;
    if (u_eff <= 0.0) {
        let inland = -u_eff;
        let beach = min(inland * 0.068, 1.65) + 0.02 * sin(inland * 0.19) * sb_sstep(3.0, 14.0, inland);
        let dunes = 0.55 * sb_sstep(14.0, 36.0, inland) * (0.65 + 0.35 * sin(z * 0.09)) * sb_sstep(18.0, -55.0, z);
        let h_mask = sb_sstep(-58.0, -108.0, z) * sb_sstep(1.0, 20.0, inland);
        let crag = 0.22 * sin(x * 0.21 - z * 0.17) * cos(z * 0.27 + x * 0.14)
            + 0.11 * sin(x * 0.43 + z * 0.37);
        let ridge = 8.4 * h_mask * (0.64 + 0.30 * sin(x * 0.07 + z * 0.055) * cos(z * 0.08 - x * 0.05) + crag);
        var fp = 0.0;
        if (z > -26.0 && z < 38.0 && inland > 3.2 && inland < 16.0) {
            let p = sin(z * 0.9 + sin(inland * 0.65)) * cos(inland * 1.4);
            fp = -0.018 * sb_sstep(0.75, 0.98, p);
        }
        return min(beach + dunes + ridge + fp, 13.5);
    }
    let bar_s = sb_cove_bar_shift(z);
    let base_slope = -0.072 * u_eff - 0.00058 * u_eff * u_eff;
    let inner_bar = 0.48 * exp(-pow((u_eff - (14.8 + bar_s * 0.45)) / 4.8, 2.0));
    let inner_trough = -0.34 * exp(-pow((u_eff - (22.5 + bar_s * 0.45)) / 4.6, 2.0));
    let mid_bar = 0.88 * exp(-pow((u_eff - (32.5 + bar_s * 0.72)) / 6.8, 2.0));
    let outer_reef = 1.15 * exp(-pow((u_eff - (54.5 + bar_s * 0.95)) / 9.2, 2.0));
    let ripple = 0.025 * sin(u_eff * 2.1 + z * 0.45) * sb_sstep(28.0, 4.0, u_eff);
    let bed = base_slope + inner_bar + inner_trough + mid_bar + outer_reef + ripple;
    let toe = 1.9 * sb_sstep(-82.0, -116.0, z) * sb_sstep(26.0, 2.0, u_eff);
    return min(bed + toe, -0.02);
}

fn sb_shoal_u(tau_s: f32) -> f32 {
    let t = max(tau_s, 0.0);
    return 0.118 * t * t + 1.77 * t;
}

fn sb_iribarren(slope_tan: f32, h: f32, period_s: f32) -> f32 {
    let l0 = SB_G * period_s * period_s / (2.0 * SB_PI);
    let st = sqrt(max(h, 0.05) / max(l0, 1.0));
    return clamp(max(slope_tan, 0.015) / max(st, 0.02), 0.15, 3.5);
}

// Moonshot #12: C1-smooth Irribarren breaker-type morphing weights matching CPU classify_irribarren_breaker:
// .x = lip_overhang_scale, .y = tube_hollowness, .z = foam_apron_ratio.
fn sb_irribarren_morph(slope_tan: f32, h_m: f32, period_s: f32) -> vec3<f32> {
    let l0 = max(SB_G * period_s * period_s / (2.0 * SB_PI), 0.5);
    let steepness = sqrt(max(h_m, 0.01) / l0);
    let xi = clamp(max(slope_tan, 0.0) / max(steepness, 0.0001), 0.0, 12.0);
    var lip_scale = 0.35;
    var hollow = 0.05;
    var foam_apron = 1.0;
    if (xi < 0.5) {
        let t = sb_sstep(0.0, 0.5, xi);
        lip_scale = mix(0.35, 0.55, t);
        hollow = mix(0.05, 0.22, t);
        foam_apron = mix(1.0, 0.75, t);
    } else if (xi < 1.7) {
        let t = sb_sstep(0.5, 1.7, xi);
        lip_scale = mix(0.55, 1.22, t);
        hollow = mix(0.22, 0.96, t);
        foam_apron = mix(0.75, 0.28, t);
    } else if (xi < 3.3) {
        let t = sb_sstep(1.7, 3.3, xi);
        lip_scale = mix(1.22, 0.35, t);
        hollow = mix(0.96, 0.14, t);
        foam_apron = mix(0.28, 0.42, t);
    } else {
        let t = sb_sstep(3.3, 6.0, xi);
        lip_scale = mix(0.35, 0.15, t);
        hollow = mix(0.14, 0.03, t);
        foam_apron = mix(0.42, 0.25, t);
    }
    return vec3<f32>(lip_scale, hollow, foam_apron);
}

// Directional rider carve V-wake & spray roostertail evaluation for a single WaterImpactSlot.
// Returns vec4(grad_x, grad_z, foam_boost, glassy_rail_sheen) with a crisp narrow rail track.
fn sb_eval_impact_slot(wxz: vec2<f32>, sl: ImpactSlot) -> vec4<f32> {
    let strength = sl.pos_radius_strength.w;
    if (strength <= 0.001) {
        return vec4<f32>(0.0);
    }
    let dvec = wxz - sl.pos_radius_strength.xy;
    let d = length(dvec);
    let rad = clamp(sl.pos_radius_strength.z, 0.35, 2.2);
    let vel = sl.vel_foam_age.xy;
    let spd = length(vel);
    let vdir = select(vec2<f32>(0.0, -1.0), vel / max(spd, 0.001), spd > 0.12);
    let vperp = vec2<f32>(-vdir.y, vdir.x);

    let s_along = dot(dvec, vdir);
    let s_perp = dot(dvec, vperp);
    let trail_len = rad * (1.55 + min(spd * 0.14, 1.4));
    let behind = clamp(-s_along / max(trail_len, 0.5), 0.0, 1.8);
    let in_trail = smoothstep(rad * 0.32, -rad * 0.06, s_along) * exp(-behind * 1.55);

    // Razor-sharp carved rail core + tight Kelvin V-wake arms + compact roostertail spray plume.
    let rail_w = clamp(rad * 0.14, 0.11, 0.28);
    let arm_w = clamp(rad * 0.15, 0.12, 0.30);
    let v_spread = abs(s_perp) - max(-s_along, 0.0) * 0.26;
    let rail_core = exp(-pow(s_perp / rail_w, 2.0)) * in_trail;
    let v_arms = exp(-pow(v_spread / arm_w, 2.0)) * in_trail * smoothstep(0.05, 0.55, -s_along);
    let roostertail = exp(-pow((s_perp - rail_w * 0.85) / (rail_w * 1.65), 2.0))
        * exp(-pow((s_along + rad * 0.36) / max(rad * 0.55, 0.32), 2.0));

    let ripple = sin((abs(v_spread) - sl.vel_foam_age.w * 2.8) * 6.4) * exp(-d / (rad * 1.8));
    let dir_side = select(-1.0, 1.0, s_perp >= 0.0);
    let groove_n = vperp * (dir_side * rail_core * 0.65 + dir_side * ripple * v_arms * 0.42);
    let radial_n = select(vec2<f32>(0.0), (dvec / max(d, 0.05)) * sin((d - sl.vel_foam_age.w * 2.8) * 4.5) * exp(-d / (rad * 1.6)) * 0.14, d > 0.05);
    let grad = (groove_n + radial_n) * clamp(strength, 0.0, 1.5);

    let foam = clamp(sl.vel_foam_age.z * 0.65, 0.0, 1.15) * clamp(strength, 0.0, 1.35)
        * clamp(rail_core * 0.88 + v_arms * 0.52 + roostertail * 0.72, 0.0, 1.0);
    let sheen = clamp(strength, 0.0, 1.4) * clamp(rail_core * 1.0 + v_arms * 0.45, 0.0, 1.0);
    return vec4<f32>(grad.x, grad.y, foam, sheen);
}

struct WaveLine {
    u_crest: f32,
    x_crest: f32,
    n_shore: vec2<f32>,
    t_along: vec2<f32>,
    depth_m: f32,
    slope_tan: f32,
    height_m: f32,
    stand: f32,
    peel_age: f32,
    pitched: f32,
    vz_jet: f32,
    vy_jet: f32,
    t_land: f32,
    tj: f32,
    land_l: f32,
    thick_root: f32,
    thick_tip: f32,
    collapse_c: f32,
    iribarren: f32,
    spill: f32,
    sediment: f32,
    zt_face: f32,
    q_face: f32,
    back_len: f32,
    active_ribbon: f32,
    bay_taper: f32,
    break_boost: f32,
    lip_warp_x: f32,
    lip_warp_y: f32,
    peak_n: f32,
};

fn sb_rem_euclid(x: f32, m: f32) -> f32 {
    return x - floor(x / m) * m;
}

fn sb_lip_warp(z: f32, li: f32, time_s: f32) -> vec2<f32> {
    let coarse = sb_fbm2(vec2<f32>(z * 0.16 + li * 3.1, time_s * 0.18)) - 0.5;
    let fine = sb_noise2(vec2<f32>(z * 0.72 - li * 1.7, time_s * 0.42)) - 0.5;
    let lobe = sin(z * 0.48 + li * 2.3 + coarse * 2.4) * 0.5 + 0.5;
    return vec2<f32>(coarse * 0.55 + fine * 0.24, (lobe - 0.45) * 0.34 + fine * 0.18);
}

fn sb_eval_wave_line(line_idx: u32, z: f32, time_s: f32, line_period: f32, tau_base: f32, sea_y: f32) -> WaveLine {
    var w: WaveLine;
    let total_p = line_period * f32(SB_ACTIVE_LINES);
    let tau_s = sb_rem_euclid(tau_base + f32(line_idx) * line_period - time_s, total_p);
    let u_base = sb_shoal_u(tau_s);
    let snell_bend = max(u_base - 12.0, 0.0) * 0.0022 * (z - 10.0);
    let u_crest = max(u_base + snell_bend, 0.0);
    let x_sh = sb_cove_shore_x(z);
    let x_crest = x_sh - u_crest;
    let dx_dz = sb_cove_dx_dz(z) - max(u_base - 12.0, 0.0) * 0.0022;
    let t_len = max(sqrt(dx_dz * dx_dz + 1.0), 1e-4);
    let t_along = vec2<f32>(dx_dz / t_len, 1.0 / t_len);
    let n_shore = vec2<f32>(1.0 / t_len, -dx_dz / t_len);

    let bed_y = sb_cove_bed_height(x_crest, z);
    let depth_m = max(sea_y - bed_y, 0.18);
    let bed_in = sb_cove_bed_height(x_crest + n_shore.x * 1.6, z + n_shore.y * 1.6);
    let bed_out = sb_cove_bed_height(x_crest - n_shore.x * 1.6, z - n_shore.y * 1.6);
    let slope_tan = max((bed_in - bed_out) / 3.2, 0.025);

    let li = f32(line_idx);
    let along_env = 0.72 + 0.28 * cos((z - 2.0) * 0.055 + li * 1.15)
        + 0.14 * sin((z + 18.0) * 0.092 - time_s * 0.22 + li * 0.8);
    let shoal_gain = clamp(1.15 - 0.004 * u_crest, 0.65, 1.32);
    let bay_taper = sb_sstep(-105.0, -58.0, z) * sb_sstep(82.0, 42.0, z);
    let h_raw = 2.35 * shoal_gain * clamp(along_env, 0.45, 1.25) * bay_taper;
    let depth_cap = max(depth_m * 1.45 + 0.85, 0.45);
    let h = max(min(h_raw, depth_cap), 0.18);

    let peel_center_z = -4.0 + 9.0 * sin(li * 1.15);
    let zone_inner = sb_sstep(23.0, 12.5, u_crest) * sb_sstep(2.2, 6.2, u_crest);
    let zone_mid = sb_sstep(46.0, 29.5, u_crest) * sb_sstep(18.0, 25.0, u_crest);
    let zone_outer = sb_sstep(69.0, 50.0, u_crest) * sb_sstep(38.0, 46.5, u_crest);
    let break_boost = clamp(zone_inner * 1.15 + zone_mid * 0.82 + zone_outer * 0.56, 0.0, 1.15);

    let z_rel = z - peel_center_z;
    var peel_age = 0.0;
    if (zone_inner > 0.2) {
        peel_age = 0.58 - z_rel * 0.024 + 0.08 * sin(time_s * 0.8);
    } else if (zone_mid > 0.2) {
        peel_age = 0.44 - z_rel * 0.020;
    } else {
        peel_age = 0.18 * zone_outer - (z_rel - 8.0) * 0.015;
    }
    let stand = clamp(break_boost * 0.85 + sb_sstep(-0.6, 0.05, peel_age) * 0.72, 0.0, 1.0);
    let pitched = sb_sstep(-0.28, 0.30, peel_age) * sb_sstep(0.18, 0.48, break_boost) * sb_sstep(0.08, 0.34, bay_taper);
    let eff_slope = clamp(slope_tan + zone_inner * 0.095 + zone_mid * 0.04, 0.03, 0.28);
    let xi = sb_iribarren(eff_slope, h, 11.4);
    let spill = sb_sstep(1.15, 0.58, xi) * (1.0 - zone_inner * 0.75);
    let lip_mul = mix(1.08, 0.74, spill) * (0.72 + 0.36 * stand);

    let wob = 1.0 + 0.06 * sin(z * 0.21 + li * 1.7);
    let vz_jet = lip_mul * 0.62 * sqrt(SB_G * h) * wob;
    let vy_jet = 0.48 * lip_mul;
    let t_land = ((vy_jet + sqrt(vy_jet * vy_jet + 2.0 * SB_G * max(h - 0.18, 0.1))) / SB_G)
        * (1.0 - 0.58 * spill);
    let land_l = vz_jet * t_land;
    let feather = 0.09 * sb_sstep(0.6, 1.0, stand);
    let tj_open = max(min(max(peel_age, 0.0) * 0.88 + feather, t_land), 0.04);
    let tj = mix(max(feather, 0.03), tj_open, pitched);

    let tip_l = vz_jet * tj;
    let tip_y = h + vy_jet * tj - 0.5 * SB_G * tj * tj;
    let jet_len = length(vec2<f32>(tip_l, h - tip_y)) + 0.25;
    let area = 0.078 * h * h * (0.68 + 0.52 * lip_mul);
    let mean_t = area / max(jet_len, 0.24 * h);
    let thick_root = min(0.26 * h, 1.45 * mean_t) * mix(sb_sstep(0.45, 1.0, stand), 1.0, pitched);
    let thick_tip = max(min(0.11 * h, 0.48 * mean_t), 0.06);

    let collapse_pitch = sb_sstep(t_land + 0.48, t_land + 1.55, peel_age);
    let collapse_shore = select(0.0, sb_sstep(7.0, 2.5, u_crest), u_crest < 7.0);
    let collapse_c = mix(collapse_shore, collapse_pitch, pitched);
    let sediment = sb_sstep(1.30, 0.28, depth_m) * (0.45 + 0.55 * break_boost);

    w.u_crest = u_crest;
    w.x_crest = x_crest;
    w.n_shore = n_shore;
    w.t_along = t_along;
    w.depth_m = depth_m;
    w.slope_tan = eff_slope;
    w.height_m = h;
    w.stand = stand;
    w.peel_age = peel_age;
    w.pitched = pitched;
    w.vz_jet = vz_jet;
    w.vy_jet = vy_jet;
    w.t_land = t_land;
    w.tj = tj;
    w.land_l = land_l;
    w.thick_root = thick_root;
    w.thick_tip = thick_tip;
    w.collapse_c = collapse_c;
    w.iribarren = xi;
    w.spill = spill;
    w.sediment = sediment;
    w.zt_face = h * (2.5 - 1.65 * stand);
    w.q_face = 1.25 + 1.15 * stand;
    w.back_len = h * (2.45 + 0.75 * (1.0 - stand));
    w.active_ribbon = sb_sstep(5.2, 8.8, u_crest) * sb_sstep(74.0, 56.0, u_crest) * bay_taper;
    w.bay_taper = bay_taper;
    w.break_boost = break_boost;
    w.lip_warp_x = 0.0;
    w.lip_warp_y = 0.0;
    w.peak_n = 0.5;
    return w;
}

// Fast cached exact-f32 lookup into the 6x256 GPU WaveLine LUT (replaces 5x ribbon VS & 4x ocean FS trig loops!).
fn sb_load_waveline(lut: texture_2d<f32>, li: u32, z: f32) -> WaveLine {
    let fj = clamp((z - SB_WL_Z_MIN) / (SB_WL_Z_MAX - SB_WL_Z_MIN), 0.0, 1.0);
    let fx = fj * f32(SB_WL_WIDTH - 1);
    let ix0 = clamp(i32(floor(fx)), 0, SB_WL_WIDTH - 1);
    let ix1 = min(ix0 + 1, SB_WL_WIDTH - 1);
    let t = fx - floor(fx);
    let row = i32(li) * 6;
    let l0 = mix(textureLoad(lut, vec2<i32>(ix0, row + 0), 0), textureLoad(lut, vec2<i32>(ix1, row + 0), 0), t);
    let l1 = mix(textureLoad(lut, vec2<i32>(ix0, row + 1), 0), textureLoad(lut, vec2<i32>(ix1, row + 1), 0), t);
    let l2 = mix(textureLoad(lut, vec2<i32>(ix0, row + 2), 0), textureLoad(lut, vec2<i32>(ix1, row + 2), 0), t);
    let l3 = mix(textureLoad(lut, vec2<i32>(ix0, row + 3), 0), textureLoad(lut, vec2<i32>(ix1, row + 3), 0), t);
    let l4 = mix(textureLoad(lut, vec2<i32>(ix0, row + 4), 0), textureLoad(lut, vec2<i32>(ix1, row + 4), 0), t);
    let l5 = mix(textureLoad(lut, vec2<i32>(ix0, row + 5), 0), textureLoad(lut, vec2<i32>(ix1, row + 5), 0), t);
    var w: WaveLine;
    w.u_crest = l0.x;
    w.x_crest = l0.y;
    w.n_shore = l0.zw;
    w.t_along = vec2<f32>(-l0.w, l0.z);
    w.height_m = l1.x;
    w.stand = l1.y;
    w.pitched = l1.z;
    w.collapse_c = l1.w;
    w.tj = l2.x;
    w.t_land = l2.y;
    w.thick_root = l2.z;
    w.thick_tip = l2.w;
    w.zt_face = l3.x;
    w.q_face = l3.y;
    w.back_len = l3.z;
    w.active_ribbon = l3.w;
    w.spill = l4.x;
    w.sediment = l4.y;
    w.bay_taper = l4.z;
    w.lip_warp_x = l4.w;
    w.lip_warp_y = l5.x;
    w.break_boost = l5.y;
    w.peak_n = l5.z;
    w.slope_tan = max(l5.w, 0.025);
    w.peel_age = 0.0;
    w.depth_m = 1.0;
    w.vz_jet = 0.0;
    w.vy_jet = 0.0;
    w.land_l = 0.0;
    w.iribarren = 1.0;
    return w;
}

// Blend 3-cascade live IFFT displacement so shoaling ocean and barrel skirts match seamlessly!
fn sb_sample_ifft_disp(
    wxz: vec2<f32>,
    ifft_disp: texture_2d_array<f32>,
    rep_samp: sampler,
    lod_base: f32,
) -> vec3<f32> {
    let d0 = textureSampleLevel(ifft_disp, rep_samp, wxz / 250.0, 0, clamp(lod_base, 0.0, 4.0)).xyz;
    let d1 = textureSampleLevel(ifft_disp, rep_samp, wxz / 67.0, 1, clamp(lod_base + 0.3, 0.0, 4.0)).xyz;
    let d2 = textureSampleLevel(ifft_disp, rep_samp, wxz / 17.0, 2, clamp(lod_base + 0.6, 0.0, 4.0)).xyz;
    return d0 * 0.24 + d1 * 0.28 + d2 * 0.16;
}

// Sample 3-cascade IFFT analytical normals + Jacobian foam + Toksvig lostVar roughness.
struct IfftNfSample {
    slope: vec2<f32>,
    foam: f32,
    rough: f32,
    spec_rough: f32,
};

fn sb_sample_ifft_nf_toksvig(
    uv_xz: vec2<f32>,
    foot_m: f32,
    ifft_nf: texture_2d_array<f32>,
    rep_samp: sampler,
) -> IfftNfSample {
    let l0 = clamp(log2(max(foot_m * (128.0 / 250.0), 1.0)), 0.0, 4.0);
    let l1 = clamp(log2(max(foot_m * (128.0 / 67.0), 1.0)), 0.0, 4.0);
    let l2 = clamp(log2(max(foot_m * (128.0 / 17.0), 1.0)), 0.0, 4.0);
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    let nf0 = textureSampleLevel(ifft_nf, rep_samp, uv_xz / 250.0, 0, l0);
    let nf1 = textureSampleLevel(ifft_nf, rep_samp, uv_xz / 67.0, 1, l1);
    let nf2 = textureSampleLevel(ifft_nf, rep_samp, uv_xz / 17.0, 2, l2);
    let nf2b = textureSampleLevel(ifft_nf, rep_samp, (rot * uv_xz) / 6.8, 2, clamp(l2 + 0.5, 0.0, 4.0));
    let n_avg = normalize(nf0.xyz * 0.30 + nf1.xyz * 0.40 + nf2.xyz * 0.42 + nf2b.xyz * 0.24);
    let n_raw = nf0.xyz * 0.30 + nf1.xyz * 0.40 + nf2.xyz * 0.42 + nf2b.xyz * 0.24;
    let n_sum_len = max(length(n_raw) / 1.36, 0.12);
    let lost_var = clamp((1.0 - n_sum_len * n_sum_len) / max(n_sum_len * n_sum_len, 0.08), 0.0, 1.0);
    let rough = clamp(0.075 + 0.60 * lost_var + 0.30 * clamp(foot_m * 0.55, 0.0, 1.0), 0.075, 0.60);
    let spec_rough = clamp(rough, 0.12, 0.40);
    var out: IfftNfSample;
    out.slope = -n_avg.xz / max(n_avg.y, 0.28);
    out.foam = clamp(nf0.w * 0.4 + nf1.w * 0.65 + nf2.w * 0.5, 0.0, 1.0);
    out.rough = rough;
    out.spec_rough = spec_rough;
    return out;
}

fn sb_domain_uv(wxz: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    return (wxz - rect.xy) / rect.zw;
}

fn sb_reconstruct_world(px: vec2<i32>, z_ndc: f32, inv_vp: mat4x4<f32>, vp_size: vec2<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(px) + 0.5) / vp_size;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, z_ndc, 1.0);
    let world_h = inv_vp * ndc;
    return world_h.xyz / max(world_h.w, 1e-5);
}

fn sb_linear_view_depth(px: vec2<i32>, depth_tex: texture_depth_2d, inv_vp: mat4x4<f32>, vp_size: vec2<f32>, cam_pos: vec3<f32>) -> f32 {
    let clamped = clamp(px, vec2<i32>(0, 0), vec2<i32>(i32(vp_size.x) - 1, i32(vp_size.y) - 1));
    let z_ndc = textureLoad(depth_tex, clamped, 0);
    if (z_ndc >= 0.99995) {
        return 800.0;
    }
    let world_p = sb_reconstruct_world(clamped, z_ndc, inv_vp, vp_size);
    return length(world_p - cam_pos);
}

// `reflect_bank` SSR port (oxide_mst_view/water.rs): 15 exponential steps + 4-step bisection + 5-tap cone filter.
struct SbReflectionSample {
    color: vec3<f32>,
    weight: f32,
};

fn sb_project_uv(ndc: vec3<f32>) -> vec2<f32> {
    return ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
}

fn sb_reflection_color(
    uv: vec2<f32>,
    size: vec2<i32>,
    travel: f32,
    roughness: f32,
    opaque: texture_2d<f32>,
    lin_samp: sampler,
) -> vec3<f32> {
    let radius = clamp(1.5 + travel * (0.08 + roughness * 0.6), 1.5, 11.0);
    let d = vec2<f32>(radius) / vec2<f32>(size);
    var col = textureSampleLevel(opaque, lin_samp, clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.40;
    col += textureSampleLevel(opaque, lin_samp, clamp(uv + vec2<f32>(d.x, 0.0), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.15;
    col += textureSampleLevel(opaque, lin_samp, clamp(uv + vec2<f32>(0.0, d.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.15;
    col += textureSampleLevel(opaque, lin_samp, clamp(uv - vec2<f32>(d.x, 0.0), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.15;
    col += textureSampleLevel(opaque, lin_samp, clamp(uv - vec2<f32>(0.0, d.y), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb * 0.15;
    return col;
}

fn sb_reflect_bank(
    p: vec3<f32>,
    ray: vec3<f32>,
    size: vec2<i32>,
    roughness: f32,
    vp: mat4x4<f32>,
    inv_vp: mat4x4<f32>,
    opaque: texture_2d<f32>,
    depth_tex: texture_depth_2d,
    lin_samp: sampler,
) -> SbReflectionSample {
    let vp_f = vec2<f32>(size);
    var travel = 0.78;
    var previous = 0.4;
    for (var i = 0u; i < 15u; i = i + 1u) {
        let h = vp * vec4<f32>(p + ray * travel, 1.0);
        if (h.w <= 0.0) {
            break;
        }
        let ndc = h.xyz / h.w;
        let uv = sb_project_uv(ndc);
        if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
            break;
        }
        let pixel = clamp(vec2<i32>(uv * vp_f), vec2<i32>(0), size - vec2<i32>(1));
        let z = textureLoad(depth_tex, pixel, 0);
        if (z < 0.9999 && z < ndc.z) {
            var lo = previous;
            var hi = travel;
            var hit_uv = uv;
            var hit_pixel = pixel;
            var hit_depth = z;
            for (var j = 0u; j < 4u; j = j + 1u) {
                let mid = (lo + hi) * 0.5;
                let hmid = vp * vec4<f32>(p + ray * mid, 1.0);
                let ndc_mid = hmid.xyz / max(hmid.w, 1e-5);
                let uv_mid = sb_project_uv(ndc_mid);
                let pixel_mid = clamp(vec2<i32>(uv_mid * vp_f), vec2<i32>(0), size - vec2<i32>(1));
                let z_mid = textureLoad(depth_tex, pixel_mid, 0);
                if (z_mid < 0.9999 && z_mid < ndc_mid.z && all(uv_mid >= vec2<f32>(0.0)) && all(uv_mid < vec2<f32>(1.0))) {
                    hi = mid;
                    hit_uv = uv_mid;
                    hit_pixel = pixel_mid;
                    hit_depth = z_mid;
                } else {
                    lo = mid;
                }
            }
            let hit = sb_reconstruct_world(hit_pixel, hit_depth, inv_vp, vp_f);
            let height = hit.y - p.y;
            let along = dot(hit - p, ray);
            let lateral = length(hit - (p + ray * along));
            let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
            let tolerance = 0.45 + hi * 0.04;
            let valid = height > 0.12 && along > 0.65 && abs(along - hi) < 1.2 + hi * 0.18;
            if (valid && lateral < tolerance) {
                let weight = smoothstep(0.0, 0.14, edge)
                    * smoothstep(0.12, 0.85, height)
                    * (1.0 - smoothstep(tolerance * 0.25, tolerance, lateral))
                    * (1.0 - smoothstep(42.0, 125.0, hi));
                return SbReflectionSample(
                    sb_reflection_color(hit_uv, size, hi, roughness, opaque, lin_samp),
                    weight,
                );
            }
        }
        previous = travel;
        travel = travel * 1.36 + 0.34;
    }
    return SbReflectionSample(vec3<f32>(0.0), 0.0);
}

fn sb_aerial_fog(col: vec3<f32>, dist_m: f32, view_dir: vec3<f32>, sun_dir: vec3<f32>, horizon_col: vec3<f32>, sun_col: vec3<f32>) -> vec3<f32> {
    let fog = 1.0 - exp(-max(dist_m - 52.0, 0.0) * 0.0021);
    let sun_amt = pow(max(dot(view_dir, sun_dir), 0.0), 3.6);
    let haze = horizon_col * 0.58 + sun_col * (0.12 * sun_amt);
    return mix(col, haze, clamp(fog, 0.0, 0.48));
}

// Shared high-detail coastal palm / coconut / shrub geometry (2352 verts/instance).
struct CoastalPropInstance {
    base_h: vec4<f32>,
    lean_seed_kind: vec4<f32>,
};

struct PalmGeom {
    wp: vec3<f32>,
    normal: vec3<f32>,
    uv_part: vec4<f32>, // u, v, part(0=trunk,1=frond,2=shrub,3=coconut), seed
    valid: bool,
};

fn sb_eval_palm_geom(vid: u32, p: CoastalPropInstance, time_s: f32) -> PalmGeom {
    var g: PalmGeom;
    g.wp = p.base_h.xyz;
    g.normal = vec3<f32>(0.0, 1.0, 0.0);
    g.uv_part = vec4<f32>(0.0, 0.0, 0.0, p.lean_seed_kind.z);
    g.valid = false;

    let base = p.base_h.xyz;
    let h = p.base_h.w;
    let lean = p.lean_seed_kind.xy;
    let seed = p.lean_seed_kind.z;
    let is_shrub = p.lean_seed_kind.w > 0.5;
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );

    // 1) Curved ringed palm trunk: 14 segs x 10 sides = 140 quads = 840 verts.
    if (!is_shrub && vid < 840u) {
        let quad_id = vid / 6u;
        let seg = quad_id / 10u;
        let side = quad_id % 10u;
        let c = corners[vid % 6u];
        let t = (f32(seg) + c.y) / 14.0;
        let ang = (f32(side) + c.x) * (6.2831853 / 10.0);
        let sway = sin(time_s * 0.85 + seed) * 0.09 * t * t;
        let curve = 0.16 * t + 0.36 * t * t;
        let spine = base + vec3<f32>(
            lean.x * h * curve + sway,
            h * (t - 0.045 * t * t),
            lean.y * h * curve,
        );
        let root_flare = 1.0 + 0.42 * exp(-t * 9.0);
        let ring_bulge = 1.0 + 0.055 * sin(t * 78.0 + seed);
        let rad = mix(0.24, 0.095, pow(t, 0.62)) * root_flare * ring_bulge * clamp(h / 8.5, 0.72, 1.28);
        let n_rad = vec3<f32>(cos(ang), 0.06, sin(ang));
        g.wp = spine + n_rad * rad;
        g.normal = normalize(n_rad);
        g.uv_part = vec4<f32>(c.x, t, 0.0, seed);
        g.valid = true;
        return g;
    }

    let crown = base + vec3<f32>(
        lean.x * h * 0.52 + sin(time_s * 0.85 + seed) * 0.09,
        h * 0.955,
        lean.y * h * 0.52,
    );

    // 2) Cluster of 7 coconuts tucked cleanly under the crown: 7 x 24 = 168 verts (840..1008).
    if (!is_shrub && vid < 1008u) {
        let cv = vid - 840u;
        let nut = cv / 24u;
        let nv = cv % 24u;
        let face = nv / 3u;
        let corner_i = nv % 3u;
        let nf = f32(nut);
        let az = nf * (6.2831853 / 7.0) + seed * 1.1;
        let nut_c = crown + vec3<f32>(cos(az) * 0.21, -0.18 - fract(nf * 0.37) * 0.14, sin(az) * 0.21);
        let oct_v = array<vec3<f32>, 6>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(-1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, -1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
            vec3<f32>(0.0, 0.0, -1.0),
        );
        let faces = array<vec3<u32>, 8>(
            vec3<u32>(0u, 2u, 4u), vec3<u32>(4u, 2u, 1u), vec3<u32>(1u, 2u, 5u), vec3<u32>(5u, 2u, 0u),
            vec3<u32>(4u, 3u, 0u), vec3<u32>(1u, 3u, 4u), vec3<u32>(5u, 3u, 1u), vec3<u32>(0u, 3u, 5u),
        );
        let fi_idx = faces[face];
        var v_i = fi_idx.x;
        if (corner_i == 1u) { v_i = fi_idx.y; }
        else if (corner_i == 2u) { v_i = fi_idx.z; }
        let n_loc = normalize(oct_v[v_i]);
        g.wp = nut_c + n_loc * vec3<f32>(0.115, 0.135, 0.115);
        g.normal = n_loc;
        g.uv_part = vec4<f32>(0.5, 0.5, 3.0, seed + nf);
        g.valid = true;
        return g;
    }

    // 3) 14 arching tapered pinnate palm fronds OR dense coastal dune shrubs: 14 x 8 x 2 x 6 = 1344 verts (1008..2352).
    if (vid >= 1008u && vid < 2352u) {
        let lv = vid - 1008u;
        let f_id = lv / 96u;
        let rem = lv % 96u;
        let seg = rem / 12u;
        let half = (rem % 12u) / 6u;
        let c = corners[rem % 6u];
        let t = (f32(seg) + c.x) / 8.0;
        let side_sgn = select(-1.0, 1.0, half == 1u);
        let w_frac = c.y;
        let fi = f32(f_id);
        let az = fi * (6.2831853 / 14.0) + seed * 1.7 + sin(fi * 2.3 + seed) * 0.24;
        let dir = vec3<f32>(cos(az), 0.0, sin(az));
        let right = vec3<f32>(-dir.z, 0.0, dir.x);

        if (is_shrub) {
            let rad = h;
            let pitch = mix(0.20, 1.12, fract(fi * 0.37 + seed * 0.11));
            let droop = pitch - t * 0.78;
            let len = rad * mix(0.85, 1.32, fract(fi * 0.61 + seed));
            let sway = sin(time_s * 1.1 + seed + fi) * 0.045 * t;
            let mid = base + vec3<f32>(0.0, rad * 0.30, 0.0)
                + dir * (len * t * cos(droop) + sway)
                + vec3<f32>(0.0, len * sin(droop) * 0.74, 0.0);
            let width = rad * 0.58 * sin(max(t, 0.02) * 3.05 + 0.16);
            g.wp = mid + right * (side_sgn * width * w_frac) + vec3<f32>(0.0, -0.20 * w_frac * width, 0.0);
            g.normal = normalize(mix(dir, vec3<f32>(0.0, 1.0, 0.0), 0.64) + right * (side_sgn * 0.24));
            g.uv_part = vec4<f32>(t, w_frac, 2.0, seed + fi * 1.3);
            g.valid = true;
            return g;
        }

        let tier = f_id % 3u;
        let elev0 = select(select(0.62, 0.28, tier == 1u), -0.06, tier == 2u)
            + sin(fi * 3.1 + seed) * 0.14;
        let f_len = h * mix(0.42, 0.60, fract(fi * 0.73 + seed * 0.2));
        let droop = elev0 - pow(t, 1.28) * 1.22;
        let wind_sway = sin(time_s * 1.15 + seed + fi * 0.8) * 0.13 * t;
        let spine = crown + dir * (f_len * t + wind_sway)
            + vec3<f32>(0.0, f_len * (elev0 * t - 0.56 * t * t), 0.0);
        let env = sin(clamp(t, 0.0, 1.0) * 3.14159);
        let half_w = f_len * 0.20 * (0.28 + 0.72 * env) * (1.0 - 0.50 * pow(t, 2.4));
        g.wp = spine + right * (side_sgn * half_w * w_frac)
            + vec3<f32>(0.0, -half_w * 0.54 * w_frac * w_frac + 0.05 * cos(droop), 0.0);
        g.normal = normalize(vec3<f32>(0.0, 0.88, 0.0) + right * (side_sgn * 0.44) + dir * 0.24);
        g.uv_part = vec4<f32>(t, w_frac, 1.0, seed + fi * 2.1);
        g.valid = true;
        return g;
    }
    return g;
}
"#;

const BAKE_FOAM_LUT_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn pf_hash2(p_in: vec2<i32>, per: i32) -> vec2<f32> {
    let px = ((p_in.x % per) + per) % per;
    let py = ((p_in.y % per) + per) % per;
    var p3 = fract(vec3<f32>(f32(px), f32(py), f32(px)) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn pf_noise_t(uv: vec2<f32>, per: i32) -> f32 {
    let p = uv * f32(per);
    let ip = vec2<i32>(floor(p));
    let fp = fract(p);
    let u = fp * fp * (3.0 - 2.0 * fp);
    let a = pf_hash2(ip, per).x;
    let b = pf_hash2(ip + vec2<i32>(1, 0), per).x;
    let c = pf_hash2(ip + vec2<i32>(0, 1), per).x;
    let d = pf_hash2(ip + vec2<i32>(1, 1), per).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn pf_fbm_t(uv: vec2<f32>) -> f32 {
    var acc = 0.0;
    acc += 0.45 * pf_noise_t(uv, 8);
    acc += 0.28 * pf_noise_t(uv, 16);
    acc += 0.17 * pf_noise_t(uv, 32);
    acc += 0.10 * pf_noise_t(uv, 64);
    return acc;
}

fn pf_voronoi_ridge_t(uv: vec2<f32>, per: i32) -> f32 {
    let p = uv * f32(per);
    let ip = vec2<i32>(floor(p));
    let fp = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let g = vec2<i32>(dx, dy);
            let rnd = pf_hash2(ip + g, per);
            let o = 0.12 + 0.76 * rnd;
            let r = vec2<f32>(f32(dx), f32(dy)) + o - fp;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    let edge = sqrt(d2) - sqrt(d1);
    return 1.0 - smoothstep(0.015, 0.24, edge);
}

fn pf_foam_vals(uv: vec2<f32>) -> vec2<f32> {
    let warp = vec2<f32>(pf_fbm_t(uv + vec2<f32>(0.13, 0.41)), pf_fbm_t(uv + vec2<f32>(0.71, 0.19))) - 0.5;
    let uvw = uv + warp * 0.085;
    let v_big = pf_voronoi_ridge_t(uvw, 6);
    let v_mid = pf_voronoi_ridge_t(uvw + vec2<f32>(0.27, 0.63), 14);
    let v_fine = pf_voronoi_ridge_t(uvw + vec2<f32>(0.53, 0.11), 28);
    let puffs = pf_fbm_t(uvw * 2.0 + warp * 0.05);
    // Soft puffy foam body + crisp thick lacy ridge crest (never flat thin lightning bolts!).
    let soft = clamp(puffs * 0.62 + v_big * 0.42 + v_mid * 0.24 - 0.14, 0.0, 1.0);
    let hard = clamp(smoothstep(0.32, 0.88, v_big * 0.58 + v_mid * 0.44 + v_fine * 0.28 + puffs * 0.32), 0.0, 1.0);
    return vec2<f32>(soft, hard);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_foam_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 512u || gid.y >= 512u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / 512.0;
    let e = 1.0 / 512.0;
    let c = pf_foam_vals(uv);
    let r = pf_foam_vals(uv + vec2<f32>(e, 0.0));
    let l = pf_foam_vals(uv - vec2<f32>(e, 0.0));
    let u = pf_foam_vals(uv + vec2<f32>(0.0, e));
    let d = pf_foam_vals(uv - vec2<f32>(0.0, e));
    let hr = r.x * 0.55 + r.y * 0.45;
    let hl = l.x * 0.55 + l.y * 0.45;
    let hu = u.x * 0.55 + u.y * 0.45;
    let hd = d.x * 0.55 + d.y * 0.45;
    let nx = clamp((hl - hr) * 10.5, -1.0, 1.0) * 0.5 + 0.5;
    let ny = clamp((hd - hu) * 10.5, -1.0, 1.0) * 0.5 + 0.5;
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(nx, ny, c.x, c.y));
}
"#;

const BAKE_SAND_LUT_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn sd_hash21(p_in: vec2<i32>, per: i32) -> f32 {
    let px = ((p_in.x % per) + per) % per;
    let py = ((p_in.y % per) + per) % per;
    var p3 = fract(vec3<f32>(f32(px), f32(py), f32(px)) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn sd_noise_t(uv: vec2<f32>, per: i32) -> f32 {
    let p = uv * f32(per);
    let ip = vec2<i32>(floor(p));
    let fp = fract(p);
    let u = fp * fp * (3.0 - 2.0 * fp);
    return mix(
        mix(sd_hash21(ip, per), sd_hash21(ip + vec2<i32>(1, 0), per), u.x),
        mix(sd_hash21(ip + vec2<i32>(0, 1), per), sd_hash21(ip + vec2<i32>(1, 1), per), u.x),
        u.y,
    );
}

fn sd_height(uv: vec2<f32>) -> f32 {
    let grain = sd_noise_t(uv, 64) * 0.45 + sd_noise_t(uv, 128) * 0.35 + sd_noise_t(uv, 32) * 0.20;
    let ripple = 0.5 + 0.5 * sin(uv.x * 6.2831853 * 4.0 + sd_noise_t(uv, 8) * 1.4);
    return grain * 0.72 + ripple * 0.28;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sand_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 256u || gid.y >= 256u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / 256.0;
    let e = 1.0 / 256.0;
    let h = sd_height(uv);
    let hr = sd_height(uv + vec2<f32>(e, 0.0));
    let hl = sd_height(uv - vec2<f32>(e, 0.0));
    let hu = sd_height(uv + vec2<f32>(0.0, e));
    let hd = sd_height(uv - vec2<f32>(0.0, e));
    let nx = clamp((hl - hr) * 7.5, -1.0, 1.0) * 0.5 + 0.5;
    let ny = clamp((hd - hu) * 7.5, -1.0, 1.0) * 0.5 + 0.5;
    let ao = clamp(0.72 + 0.34 * h, 0.0, 1.0);
    let glint = smoothstep(0.955, 0.998, sd_hash21(vec2<i32>(gid.xy), 256));
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(nx, ny, ao, glint));
}
"#;

const BAKE_SKY_LUT_WGSL: &str = r#"
struct SkyLutParams {
    sun_dir_pad: vec4<f32>,
    sun_col_pad: vec4<f32>,
    zenith_pad: vec4<f32>,
    horizon_time: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: SkyLutParams;
@group(0) @binding(1) var out_sky: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_bake_sky_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 256u || gid.y >= 128u) {
        return;
    }
    let u = (f32(gid.x) + 0.5) / 256.0;
    let v = (f32(gid.y) + 0.5) / 128.0;
    let az = (u - 0.5) * (2.0 * SB_PI);
    let s = 1.0 - v;
    let dy = clamp(s * s, 0.0, 1.0);
    let r = sqrt(max(1.0 - dy * dy, 0.0));
    let dir = vec3<f32>(cos(az) * r, dy, sin(az) * r);
    let col = sb_sky_color(dir, p.sun_dir_pad.xyz, p.sun_col_pad.xyz, p.zenith_pad.xyz, p.horizon_time.xyz);
    textureStore(out_sky, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
}
"#;

const BUILD_WAVELINE_LUT_WGSL: &str = r#"
struct WaveLineLutParams {
    time_period_tau_sea: vec4<f32>,
    domain_z_min_max: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: WaveLineLutParams;
@group(0) @binding(1) var out_wl: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(64, 1, 1)
fn cs_build_waveline_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 256u || gid.y >= SB_ACTIVE_LINES) {
        return;
    }
    let li = gid.y;
    let fj = f32(gid.x) / 255.0;
    let z = mix(p.domain_z_min_max.x, p.domain_z_min_max.y, fj);
    let time_s = p.time_period_tau_sea.x;
    let ws = sb_eval_wave_line(li, z, time_s, p.time_period_tau_sea.y, p.time_period_tau_sea.z, p.time_period_tau_sea.w);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(li) * 3.7, time_s * 0.04 + f32(li) * 1.9));
    let sub_n = sb_noise2(vec2<f32>(z * 0.16 - time_s * 0.12, f32(li) * 5.3));
    let lobe = clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n) + (sub_n - 0.5) * 0.18, 0.48, 1.38);
    let warp = sb_lip_warp(z, f32(li), time_s);
    let ix = i32(gid.x);
    let row = i32(li) * 6;
    textureStore(out_wl, vec2<i32>(ix, row + 0), vec4<f32>(ws.u_crest, ws.x_crest, ws.n_shore.x, ws.n_shore.y));
    textureStore(out_wl, vec2<i32>(ix, row + 1), vec4<f32>(ws.height_m * lobe, ws.stand, ws.pitched, ws.collapse_c));
    textureStore(out_wl, vec2<i32>(ix, row + 2), vec4<f32>(ws.tj, ws.t_land, ws.thick_root, ws.thick_tip));
    textureStore(out_wl, vec2<i32>(ix, row + 3), vec4<f32>(ws.zt_face, ws.q_face, ws.back_len, ws.active_ribbon));
    textureStore(out_wl, vec2<i32>(ix, row + 4), vec4<f32>(ws.spill, ws.sediment, ws.bay_taper, warp.x));
    textureStore(out_wl, vec2<i32>(ix, row + 5), vec4<f32>(warp.y, ws.break_boost, peak_n, ws.slope_tan));
}
"#;

#[cfg(feature = "swe")]
const IFFT_NF_TO_SPHERE_WGSL: &str = r#"
@group(0) @binding(0) var ifft_nf_c2: texture_2d<f32>;
@group(0) @binding(1) var rep_samp: sampler;
@group(0) @binding(2) var out_sphere: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_ifft_nf_to_sphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 256u || gid.y >= 256u) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / 256.0;
    let nf = textureSampleLevel(ifft_nf_c2, rep_samp, uv, 0.0).xyz;
    // Amplify ripple slope gently so shallow sunlit caustics sparkle crisply over the sand ripples.
    let n = normalize(vec3<f32>(nf.x * 1.65, max(nf.y, 0.25), nf.z * 1.65));
    let enc = n.xz / sqrt(max(8.0 * n.y + 8.0, 1e-4)) + vec2<f32>(0.5);
    textureStore(out_sphere, vec2<i32>(gid.xy), vec4<f32>(clamp(enc, vec2<f32>(0.02), vec2<f32>(0.98)), 0.0, 1.0));
}
"#;

const EIKONAL_COMPUTE_WGSL: &str = r#"
struct EikonalParams {
    domain_rect: vec4<f32>,
    grid_hydro: vec4<f32>,
    time_flags: vec4<f32>,
    angle_bounds: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: EikonalParams;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var wf_src: texture_2d<f32>;
@group(0) @binding(3) var wf_dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_eikonal_sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = u32(params.grid_hydro.x);
    if (gid.x >= g || gid.y >= g) {
        return;
    }
    let ip = vec2<i32>(i32(gid.x), i32(gid.y));
    let dx = params.domain_rect.z / max(params.grid_hydro.x, 1.0);
    let dz = params.domain_rect.w / max(params.grid_hydro.x, 1.0);
    let h = 0.5 * (dx + dz);
    let sea_y = params.grid_hydro.y;
    let period = max(params.grid_hydro.z, 2.0);
    let omega = 6.2831853 / period;
    let k0 = (omega * omega) / 9.81;
    let c0 = max(params.angle_bounds.y, 1.0);

    if (gid.x == 0u) {
        let wz = (f32(gid.y) + 0.5) * dz;
        let phi0 = max(wz * sin(params.angle_bounds.x) / c0, 0.0);
        textureStore(wf_dst, ip, vec4<f32>(phi0, cos(params.angle_bounds.x), sin(params.angle_bounds.x), 1.0));
        return;
    }

    let bathy = textureLoad(bathy_tex, ip, 0);
    let depth_m = max(sea_y - bathy.x, 0.12);
    let kd = clamp(k0 * depth_m, 0.0001, 20.0);
    let c_local = max(sqrt((9.81 / k0) * tanh(kd)), 0.40);
    let sh = h / c_local;

    let im = max(ip.x - 1, 0);
    let ir = min(ip.x + 1, i32(g) - 1);
    let jm = max(ip.y - 1, 0);
    let jr = min(ip.y + 1, i32(g) - 1);

    let px_l = textureLoad(wf_src, vec2<i32>(im, ip.y), 0).x;
    let px_r = textureLoad(wf_src, vec2<i32>(ir, ip.y), 0).x;
    let pz_d = textureLoad(wf_src, vec2<i32>(ip.x, jm), 0).x;
    let pz_u = textureLoad(wf_src, vec2<i32>(ip.x, jr), 0).x;

    let ax = min(px_l, px_r);
    let az = min(pz_d, pz_u);
    let diff = abs(ax - az);
    var phi_new = 0.0;
    if (diff >= sh) {
        phi_new = min(ax, az) + sh;
    } else {
        phi_new = 0.5 * (ax + az + sqrt(max(2.0 * sh * sh - diff * diff, 0.0)));
    }
    let phi_old = textureLoad(wf_src, ip, 0).x;
    let phi = mix(phi_old, min(phi_old, phi_new), 0.75);

    let dphi_dx = (px_r - px_l) / (max(f32(ir - im), 1.0) * dx);
    let dphi_dz = (pz_u - pz_d) / (max(f32(jr - jm), 1.0) * dz);
    let grad_len = length(vec2<f32>(dphi_dx, dphi_dz));
    let wdir = select(vec2<f32>(1.0, 0.0), vec2<f32>(dphi_dx, dphi_dz) / grad_len, grad_len > 1e-5);

    let dl = textureLoad(wf_src, vec2<i32>(im, ip.y), 0).yz;
    let dr = textureLoad(wf_src, vec2<i32>(ir, ip.y), 0).yz;
    let dd = textureLoad(wf_src, vec2<i32>(ip.x, jm), 0).yz;
    let du = textureLoad(wf_src, vec2<i32>(ip.x, jr), 0).yz;
    let div_dir = (dr.x - dl.x) / (max(f32(ir - im), 1.0) * dx)
        + (du.y - dd.y) / (max(f32(jr - jm), 1.0) * dz);
    let green = clamp(sqrt(c0 / c_local), 0.85, 1.55);
    let amp = clamp(green * (1.0 + 3.0 * (-div_dir)), 0.65, 1.85);

    textureStore(wf_dst, ip, vec4<f32>(phi, wdir.x, wdir.y, amp));
}
"#;

const BREAKER_EMIT_COMPUTE_WGSL: &str = r#"
struct EikonalParams {
    domain_rect: vec4<f32>,
    grid_hydro: vec4<f32>,
    time_flags: vec4<f32>,
    angle_bounds: vec4<f32>,
};

struct GpuBreakerSegment {
    crest_h: vec4<f32>,
    dir_meta: vec4<f32>,
    hydro_meta: vec4<f32>,
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: EikonalParams;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var wf_tex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> breaker_segs: array<GpuBreakerSegment>;
@group(0) @binding(4) var<storage, read_write> lip_segs: array<GpuLipSegment>;
@group(0) @binding(5) var<storage, read_write> seg_counter: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> indirect_args: array<atomic<u32>, 4>;

@compute @workgroup_size(16, 16, 1)
fn cs_emit_breaker_segments(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = u32(params.grid_hydro.x);
    if (gid.x >= g || gid.y >= g || (gid.x & 1u) != 0u || (gid.y & 1u) != 0u) {
        return;
    }
    let ip = vec2<i32>(i32(gid.x), i32(gid.y));
    let dx = params.domain_rect.z / max(params.grid_hydro.x, 1.0);
    let dz = params.domain_rect.w / max(params.grid_hydro.x, 1.0);
    let wx = params.domain_rect.x + (f32(gid.x) + 0.5) * dx;
    let wz = params.domain_rect.y + (f32(gid.y) + 0.5) * dz;
    let sea_y = params.grid_hydro.y;
    let bathy = textureLoad(bathy_tex, ip, 0);
    let depth_m = sea_y - bathy.x;
    if (depth_m < 0.16 || depth_m > 4.2 || bathy.w < 1.8) {
        return;
    }

    let wf = textureLoad(wf_tex, ip, 0);
    let time_s = params.time_flags.x;
    let line_period = max(params.time_flags.y, 2.0);
    let tau_base = params.time_flags.z;
    let use_cove = params.time_flags.w > 0.5;

    var matched = false;
    var h_local = 0.0;
    var wdir = normalize(select(vec2<f32>(1.0, 0.0), wf.yz, length(wf.yz) > 0.05));
    var curl_phase = 0.55;
    var sed_load = clamp((params.angle_bounds.w + 0.35 - depth_m) / 0.95, 0.0, 1.0);
    var iribarren = clamp(length(bathy.yz) * 2.1 + 0.55, 0.45, 2.2);
    var crest_wx = wx;
    var crest_y = sea_y + 1.0;

    if (use_cove) {
        for (var li = 0u; li < 4u; li = li + 1u) {
            let ws = sb_eval_wave_line(li, wz, time_s, line_period, tau_base, sea_y);
            if (ws.pitched > 0.42 && ws.active_ribbon > 0.22 && abs(wx - ws.x_crest) < dx * 1.05) {
                matched = true;
                crest_wx = ws.x_crest;
                h_local = ws.height_m;
                wdir = ws.n_shore;
                curl_phase = clamp(ws.tj / max(ws.t_land, 0.1), 0.25, 0.96);
                sed_load = ws.sediment;
                iribarren = ws.iribarren;
                crest_y = sea_y + ws.height_m * 0.90;
                break;
            }
        }
    } else {
        let amp = clamp(wf.w, 0.65, 1.85);
        h_local = min(params.grid_hydro.w * amp * 0.85, depth_m * 1.45 + 0.6);
        let ratio = h_local / max(depth_m, 0.2);
        let phase = 6.2831853 * (wf.x - time_s) / line_period;
        if (ratio >= 0.55 && ratio <= 1.95 && cos(phase) >= 0.78) {
            matched = true;
            curl_phase = clamp((ratio - 0.55) / 0.90, 0.15, 0.98);
            crest_y = sea_y + h_local * 0.88;
        }
    }
    if (!matched) {
        return;
    }

    let max_segs = u32(params.angle_bounds.z);
    let slot = atomicAdd(&seg_counter, 1u);
    if (slot >= max_segs) {
        return;
    }

    // Segment tangent span matches 2-cell emission stride with generous overlap downstream.
    let seg_w = 2.15 * max(dx, dz);
    breaker_segs[slot] = GpuBreakerSegment(
        vec4<f32>(crest_wx, crest_y, wz, h_local),
        vec4<f32>(wdir.x, wdir.y, seg_w, curl_phase),
        vec4<f32>(depth_m, iribarren, sed_load, fract(wz * 0.045 + time_s * 0.1)),
    );

    let v_out = 0.62 * sqrt(9.81 * h_local);
    let vy = 0.42;
    let t_land = (vy + sqrt(vy * vy + 2.0 * 9.81 * max(h_local - 0.15, 0.1))) / 9.81;
    let q_flux = h_local * 0.14 * v_out;
    lip_segs[slot] = GpuLipSegment(
        vec4<f32>(crest_wx, crest_y, wz, q_flux),
        vec4<f32>(wdir.x * v_out, vy, wdir.y * v_out, t_land),
        vec4<f32>(wdir.x, wdir.y, seg_w, h_local * 0.14),
    );

    atomicMax(&indirect_args[1], min(slot + 1u, max_segs));
}
"#;

const SWASH_COMPUTE_WGSL: &str = r#"
struct SwashParams {
    domain_rect: vec4<f32>,
    time_dt_grid_sea: vec4<f32>,
    wave_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SwashParams;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_src: texture_2d<f32>;
@group(0) @binding(3) var swash_dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_update_swash(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = u32(params.time_dt_grid_sea.z);
    if (gid.x >= g || gid.y >= g) {
        return;
    }
    let ip = vec2<i32>(i32(gid.x), i32(gid.y));
    let dx = params.domain_rect.z / max(params.time_dt_grid_sea.z, 1.0);
    let dz = params.domain_rect.w / max(params.time_dt_grid_sea.z, 1.0);
    let wz = params.domain_rect.y + (f32(gid.y) + 0.5) * dz;
    let time_s = params.time_dt_grid_sea.x;
    let dt = max(params.time_dt_grid_sea.y, 0.0);
    let period = max(params.wave_meta.x, 2.0);
    let _dx_keep = dx;

    let bathy = textureLoad(bathy_tex, ip, 0);
    let prev = textureLoad(swash_src, ip, 0);
    var foam = prev.r;
    var wet = prev.g;
    var film = prev.b;
    var delay = prev.a;

    let inland = -bathy.w;
    let scallop_a = 1.65 * sin(wz * 0.145 + 0.4) + 0.85 * cos(wz * 0.31 - 0.6);
    let scallop_b = 1.30 * sin(wz * 0.19 - 1.1) + 0.70 * cos(wz * 0.42 + 0.8);
    let phase = time_s * (6.2831853 / period) + wz * 0.04;
    let surge = 4.3 + 3.4 * (0.5 + 0.5 * sin(phase));
    let edge = surge + scallop_a * 0.85;
    let secondary_edge = 3.2 + 2.2 * (0.5 + 0.5 * cos(phase * 0.5 + 0.9)) + scallop_b * 0.65;

    if (inland <= edge) {
        wet = max(wet, 1.0);
        let depth_fac = clamp((edge - inland) / max(edge, 1.0), 0.0, 1.0);
        film = max(film, 0.015 + 0.056 * depth_fac);
        delay = 3.6;
        let leading = smoothstep(1.35, 0.0, abs(inland - edge));
        let lace_edge = smoothstep(0.95, 0.0, abs(inland - secondary_edge));
        foam = max(foam, clamp(leading * 0.95 + lace_edge * 0.78 + select(0.0, 0.38, inland < 1.4), 0.0, 1.0));
    } else {
        delay = max(delay - dt, 0.0);
        let dry_factor = select(exp(-dt / 14.0), 1.0, delay > 0.0);
        wet = wet * dry_factor;
        film = film * exp(-dt / 2.6);
        foam = foam * exp(-dt / 6.0);
    }

    if (inland > 0.2 && inland < 8.8 && ip.x + 1 < i32(g)) {
        let up_sample = textureLoad(swash_src, vec2<i32>(ip.x + 1, ip.y), 0);
        foam = mix(foam, max(foam, up_sample.r * 0.92), clamp(dt * 0.45, 0.0, 0.15));
    }

    textureStore(swash_dst, ip, vec4<f32>(clamp(foam, 0.0, 1.0), clamp(wet, 0.0, 1.0), clamp(film, 0.0, 0.2), clamp(delay, 0.0, 5.0)));
}
"#;

const SPINDRIFT_COMPUTE_WGSL: &str = r#"
struct SpindriftEmitParams {
    time_dt_cursor_cap: vec4<f32>,
    wind_sea_period_tau: vec4<f32>,
    domain_rect: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuSpindriftSplat {
    origin_birth: vec4<f32>,
    vel_life: vec4<f32>,
    shape_kind: vec4<f32>,
    opt_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SpindriftEmitParams;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> splats: array<GpuSpindriftSplat>;

fn sp_hash11(n: f32) -> f32 {
    return fract(sin(n * 127.1 + 311.7) * 43758.5453123);
}

@compute @workgroup_size(64, 1, 1)
fn cs_emit_spindrift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let emit_count = u32(params.extra.y);
    if (gid.x >= emit_count) {
        return;
    }
    let cap = u32(params.time_dt_cursor_cap.w);
    let slot = (u32(params.time_dt_cursor_cap.z) + gid.x) % cap;
    let time_s = params.time_dt_cursor_cap.x;
    let seed = f32(gid.x) * 1.6180339 + time_s * 17.31;
    let r0 = sp_hash11(seed);
    let r1 = sp_hash11(seed + 11.4);
    let r2 = sp_hash11(seed + 23.7);
    let r3 = sp_hash11(seed + 37.9);
    let r4 = sp_hash11(seed + 53.2);

    let line_sel = gid.x % 7u;
    var line_idx = 0u;
    if (line_sel == 4u || line_sel == 5u) {
        line_idx = 1u;
    } else if (line_sel == 6u) {
        line_idx = 2u;
    }

    let z = mix(-56.0, 42.0, r0);
    let sea_y = params.wind_sea_period_tau.z;
    let ws = sb_eval_wave_line(line_idx, z, time_s, params.wind_sea_period_tau.w, params.extra.x, sea_y);
    let wind = params.wind_sea_period_tau.xy;
    let _b = textureLoad(bathy_tex, vec2<i32>(0, 0), 0);

    var kind = 0.0;
    var life = 1.4;
    var size = 0.8;
    var aspect = 0.45;
    var growth = 1.15;
    var grav = 0.35;
    var opacity = 0.36;
    var ox = ws.x_crest;
    var oy = sea_y + ws.height_m * 0.92;
    var oz = z;
    var vx = wind.x;
    var vy = 1.0;
    var vz = wind.y;
    var sed = 0.0;

    if (r1 < 0.34) {
        // Luminous backlit offshore spindrift feathers shearing seaward off peaking crests!
        let peak_cluster = 0.48 + 0.52 * sin(z * 0.13 + f32(line_idx) * 1.9);
        kind = 0.0;
        life = mix(0.75, 1.55, r2);
        size = mix(0.32, 0.72, r3);
        aspect = 1.35;
        growth = 0.62;
        grav = 0.16;
        opacity = mix(0.18, 0.36, r4) * peak_cluster * clamp(ws.stand + 0.32, 0.3, 1.0);
        ox = ws.x_crest - ws.n_shore.x * (0.22 * ws.height_m + 0.18) + (r2 - 0.5) * 0.5;
        oy = sea_y + ws.height_m * mix(0.95, 1.24, r3);
        oz = z + (r4 - 0.5) * 0.8;
        vx = wind.x * mix(0.62, 1.15, r2);
        vy = mix(1.4, 3.1, r3);
        vz = wind.y * mix(0.55, 1.05, r4) + (r1 - 0.17) * 1.2;
    } else if (r1 < 0.78) {
        // Crisp sparkling ballistic droplet spray flung in an arc off the throwing barrel lip!
        kind = 1.0;
        life = mix(0.42, 0.90, r2);
        size = mix(0.022, 0.056, r3);
        aspect = 2.8;
        growth = 0.02;
        grav = 9.81;
        opacity = mix(0.82, 1.0, r4);
        ox = ws.x_crest + ws.n_shore.x * (ws.land_l * mix(0.45, 1.15, r2) + 0.16);
        oy = sea_y + ws.height_m * mix(0.62, 1.16, r3);
        oz = z + (r4 - 0.5) * 0.75;
        let out_spd = mix(1.8, 5.4, r2);
        vx = ws.n_shore.x * out_spd + wind.x * 0.18;
        vy = mix(2.0, 4.8, r3);
        vz = ws.n_shore.y * out_spd + (r4 - 0.5) * 1.8;
        sed = 0.04 * ws.sediment;
    } else {
        // Sculpted cauliflower splash clumps erupting strictly inside the shallow plunging impact trough.
        kind = 2.0;
        life = mix(0.42, 0.90, r2);
        size = mix(0.14, 0.34, r3);
        aspect = 0.55;
        growth = 0.22;
        grav = 8.4;
        opacity = mix(0.55, 0.85, r4);
        ox = ws.x_crest + ws.n_shore.x * (ws.land_l * mix(0.88, 1.62, r2) + 0.38);
        oy = sea_y + mix(0.06, 0.38, r3);
        oz = z + (r4 - 0.5) * 0.70;
        vx = ws.n_shore.x * mix(1.2, 2.9, r2);
        vy = mix(1.0, 2.4, r3);
        vz = (r4 - 0.5) * 1.2;
        sed = ws.sediment * params.extra.z * 0.92;
    }

    splats[slot] = GpuSpindriftSplat(
        vec4<f32>(ox, oy, oz, time_s),
        vec4<f32>(vx, vy, vz, life),
        vec4<f32>(size, aspect, growth, kind),
        vec4<f32>(opacity, grav, sed, seed),
    );
}
"#;

const PALM_SHADOW_WGSL: &str = r#"
struct PalmShadowUniforms {
    light_vp: mat4x4<f32>,
    sun_time: vec4<f32>,
};

@group(0) @binding(0) var<uniform> su: PalmShadowUniforms;
@group(0) @binding(1) var<storage, read> props: array<CoastalPropInstance>;

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
    let g = sb_eval_palm_geom(vid, props[inst], su.sun_time.w);
    if (!g.valid) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return su.light_vp * vec4<f32>(g.wp, 1.0);
}
"#;

const COASTAL_PALM_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var<storage, read> props: array<CoastalPropInstance>;
@group(0) @binding(2) var sky_lut: texture_2d<f32>;
@group(0) @binding(3) var sky_samp: sampler;

struct PalmOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv_part: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> PalmOut {
    let g = sb_eval_palm_geom(vid, props[inst], u.cam_time.w);
    var out: PalmOut;
    if (!g.valid) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.world_pos = g.wp;
        out.normal = g.normal;
        out.uv_part = g.uv_part;
        return out;
    }
    out.world_pos = g.wp;
    out.pos = u.view_proj * vec4<f32>(g.wp, 1.0);
    out.normal = g.normal;
    out.uv_part = g.uv_part;
    return out;
}

@fragment
fn fs_main(in: PalmOut) -> @location(0) vec4<f32> {
    let wp = in.world_pos;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let view_vec = u.cam_time.xyz - wp;
    let dist_m = length(view_vec);
    let V = view_vec / max(dist_m, 1e-4);
    let part = in.uv_part.z;
    let u_f = in.uv_part.x;
    let v_f = in.uv_part.y;
    let seed = in.uv_part.w;

    var albedo = vec3<f32>(0.09, 0.11, 0.035);
    var alpha = 1.0;
    var N = normalize(in.normal);
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    // Evaluate all screen-space derivative masks in uniform control flow (WGSL/Metal-safe!).
    let blade_phase = u_f * 64.0 - v_f * 14.0 + seed;
    let blade = smoothstep(0.18, 0.68, sin(blade_phase) * 0.5 + 0.5);
    let leaflet_len = (1.0 - smoothstep(0.28, 0.96, v_f)) * (0.85 + 0.15 * sin(u_f * 22.0 + seed));
    let leaflet_mask = blade * 0.80 + leaflet_len * 0.48;
    let fw_leaf = clamp(fwidth(leaflet_mask) * 1.15, 0.015, 0.24);
    let fw_v = clamp(fwidth(v_f) * 1.15, 0.005, 0.08);
    let rib_mask = 1.0 - smoothstep(0.075 - fw_v, 0.075 + fw_v, v_f);
    let tip_mask = 1.0 - smoothstep(0.98 - fw_v, 0.98 + fw_v, v_f);
    let frond_alpha = clamp(max(rib_mask, smoothstep(0.56 - fw_leaf, 0.56 + fw_leaf, leaflet_mask) * tip_mask), 0.0, 1.0);

    let shrub_edge_n = sb_fbm2(vec2<f32>(u_f * 9.0 + seed, v_f * 9.0 - seed));
    let shrub_bound = v_f + shrub_edge_n * 0.52;
    let fw_shrub_b = clamp(fwidth(shrub_bound) * 1.15, 0.015, 0.22);
    let fw_shrub_n = clamp(fwidth(shrub_edge_n) * 1.15, 0.015, 0.22);
    let shrub_alpha = clamp(
        (1.0 - smoothstep(1.02 - fw_shrub_b, 1.02 + fw_shrub_b, shrub_bound))
            * smoothstep(0.33 - fw_shrub_n, 0.33 + fw_shrub_n, shrub_edge_n),
        0.0,
        1.0,
    );

    if (part < 0.5) {
        // Annular ringed coconut palm bark with warm golden-hour rim light & dark crevices.
        let rings = 0.62 + 0.38 * sin(v_f * 84.0 + seed);
        let grain = sb_noise2(vec2<f32>(u_f * 10.0 + seed, v_f * 28.0));
        albedo = mix(vec3<f32>(0.10, 0.072, 0.048), vec3<f32>(0.26, 0.19, 0.125), rings * (0.60 + 0.40 * grain));
    } else if (part > 2.5) {
        // Dark russet-olive coconuts tucked beneath fronds.
        albedo = mix(vec3<f32>(0.12, 0.078, 0.032), vec3<f32>(0.24, 0.16, 0.055), sb_noise2(vec2<f32>(seed * 3.1, wp.y * 9.0)));
    } else if (part < 1.5) {
        // Tapered pinnate leaflet silhouettes with fwidth anti-aliased edges (zero staircasing!).
        alpha = frond_alpha;
        let tip_gold = smoothstep(0.32, 1.0, u_f) * 0.34;
        albedo = mix(
            vec3<f32>(0.018, 0.048, 0.012),
            vec3<f32>(0.105, 0.155, 0.030),
            sb_noise2(vec2<f32>(u_f * 14.0 + seed, v_f * 9.0)) * 0.60 + tip_gold,
        );
    } else {
        // Dense coastal sea-grape & fern clusters with anti-aliased organic foliage edges.
        alpha = shrub_alpha;
        albedo = mix(vec3<f32>(0.014, 0.040, 0.010), vec3<f32>(0.082, 0.125, 0.026), shrub_edge_n);
    }

    if (alpha < 0.04) {
        discard;
    }

    let sky_hemi = sb_sample_sky_lut(N, sky_lut, sky_samp);
    let NoL = max(dot(N, sun_dir), 0.0);
    let wrap_nl = clamp((dot(N, sun_dir) + 0.32) / 1.32, 0.0, 1.0);
    let back_sss = pow(max(dot(-V, sun_dir), 0.0), 3.0) * select(0.70, 0.0, part < 0.5 || part > 2.5);
    let col = albedo * (amb * 0.52 + sky_hemi * 0.34 + sun_col * (mix(NoL, wrap_nl, 0.42) * 0.72 + 0.05))
        + vec3<f32>(0.20, 0.23, 0.040) * sun_col * back_sss * 0.32;
    let final_col = sb_aerial_fog(col, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, alpha);
}
"#;

const SKY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var sky_lut: texture_2d<f32>;
@group(0) @binding(2) var sky_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    let p = corners[vid];
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 0.999, 1.0);
    let far_w = far_h.xyz / max(far_h.w, 1e-5);
    let ray = normalize(far_w - u.cam_time.xyz);
    var col = sb_sample_sky_lut(ray, sky_lut, sky_samp);
    // Crisp soft solar core added analytically over the baked 256x128 Sky LUT.
    let sun_dot = max(dot(ray, u.sun_dt.xyz), 0.0);
    col += u.sun_color_sss.xyz * (0.65 * pow(sun_dot, 360.0) + 1.9 * smoothstep(0.99945, 0.99992, sun_dot));
    return vec4<f32>(col, 1.0);
}
"#;

const TERRAIN_SWASH_WGSL: &str = r#"
struct PalmShadowUniforms {
    light_vp: mat4x4<f32>,
    sun_time: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var foam_lut: texture_2d<f32>;
@group(0) @binding(5) var sand_lut: texture_2d<f32>;
@group(0) @binding(6) var caustics_tex: texture_2d<f32>;
@group(0) @binding(7) var sky_lut: texture_2d<f32>;
@group(0) @binding(8) var rep_samp: sampler;
@group(0) @binding(9) var sky_samp: sampler;
@group(0) @binding(10) var shadow_tex: texture_depth_2d;
@group(0) @binding(11) var shadow_cmp: sampler_comparison;
@group(0) @binding(12) var<uniform> shadow_u: PalmShadowUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv_dom: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let nx = 128u;
    let stride = nx + 1u;
    let ix = vid % stride;
    let iz = vid / stride;
    let fx = f32(ix) / f32(nx);
    let fz = f32(iz) / f32(nx);
    // Concentrate terrain detail across the curved beach, swash zone & shallow bar.
    let sfx = fx + 0.14 * sin((fx - 0.5) * 6.2831853);
    let wx = mix(-110.0, 92.0, clamp(sfx, 0.0, 1.0));
    let wz = mix(-122.0, 92.0, fz);
    let uv_dom = sb_domain_uv(vec2<f32>(wx, wz), u.domain_rect);
    var wy = 0.0;
    if (u.wind_grid.w > 0.5) {
        wy = sb_cove_bed_height(wx, wz);
    } else {
        wy = textureSampleLevel(bathy_tex, lin_samp, clamp(uv_dom, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).x;
    }

    var out: VsOut;
    out.world_pos = vec3<f32>(wx, wy, wz);
    out.pos = u.view_proj * vec4<f32>(out.world_pos, 1.0);
    out.uv_dom = uv_dom;
    return out;
}

fn sb_sample_palm_shadow(wp: vec3<f32>, n: vec3<f32>) -> f32 {
    let lc = shadow_u.light_vp * vec4<f32>(wp + n * 0.12, 1.0);
    let ndc = lc.xyz / max(lc.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.002)) || any(uv > vec2<f32>(0.998)) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / 1024.0;
    let d = ndc.z - 0.0025;
    let s0 = textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-texel, -texel), d);
    let s1 = textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(texel, -texel), d);
    let s2 = textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-texel, texel), d);
    let s3 = textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(texel, texel), d);
    return 0.25 * (s0 + s1 + s2 + s3);
}

// Analytical Snell wave-lens caustic ribbon intensity via the Jacobian determinant of
// smooth crossed trochoidal capillary wave phases (interconnected golden web, zero Voronoi/blobs!).
fn sb_snell_caustic_ribbon(p_in: vec2<f32>, time_s: f32, focus: f32, foot_m: f32) -> f32 {
    // Low-frequency smooth swell warp curves the lens ribbons organically.
    let warp = vec2<f32>(
        sin(p_in.y * 1.12 + time_s * 0.62) + 0.48 * cos(p_in.x * 0.86 - p_in.y * 0.68 - time_s * 0.44),
        cos(p_in.x * 1.18 - time_s * 0.56) + 0.48 * sin(p_in.y * 0.92 + p_in.x * 0.62 + time_s * 0.38),
    );
    let p = p_in + warp * 0.24;

    // 4 non-collinear capillary wave modes with higher density so fold lines weave a continuous web.
    let d0 = vec2<f32>(0.96, 0.28);
    let d1 = vec2<f32>(-0.34, 0.94);
    let d2 = vec2<f32>(0.68, -0.73);
    let d3 = vec2<f32>(-0.82, -0.57);

    let k0 = 4.65;
    let k1 = 5.95;
    let k2 = 7.35;
    let k3 = 9.10;

    let s0 = sin(dot(p, d0) * k0 - time_s * 1.65 + 0.42 * sin(dot(p, d1) * 2.2 + time_s * 0.7));
    let s1 = sin(dot(p, d1) * k1 - time_s * 1.95 + 0.38 * cos(dot(p, d2) * 2.4 - time_s * 0.6));
    let s2 = sin(dot(p, d2) * k2 + time_s * 2.15 + 0.32 * sin(dot(p, d0) * 2.6 - time_s * 0.8));
    let s3 = sin(dot(p, d3) * k3 - time_s * 2.45);

    // Distance-aware attenuation on high-frequency modes so far water shimmers smoothly (zero diamond flecks).
    let hi_aa = smoothstep(0.18, 0.02, foot_m);
    let mid_aa = smoothstep(0.45, 0.06, foot_m);
    let c0 = s0 * 0.84 * (0.35 + 0.65 * mid_aa);
    let c1 = s1 * 0.78 * (0.35 + 0.65 * mid_aa);
    let c2 = s2 * 0.60 * (0.25 + 0.75 * hi_aa);
    let c3 = s3 * 0.42 * hi_aa;

    let h_xx = focus * (c0 * d0.x * d0.x + c1 * d1.x * d1.x + c2 * d2.x * d2.x + c3 * d3.x * d3.x);
    let h_yy = focus * (c0 * d0.y * d0.y + c1 * d1.y * d1.y + c2 * d2.y * d2.y + c3 * d3.y * d3.y);
    let h_xy = focus * (c0 * d0.x * d0.y + c1 * d1.x * d1.y + c2 * d2.x * d2.y + c3 * d3.x * d3.y);

    // Fold caustic forms along the continuous zero-set of the ray-map Jacobian det(I + H).
    let det_j = (1.0 + h_xx) * (1.0 + h_yy) - h_xy * h_xy;
    let soft_w = 0.068 + clamp(foot_m * 0.42, 0.0, 0.28);
    let fold = soft_w / (abs(det_j) + soft_w);
    let web_a = pow(clamp(fold, 0.0, 1.0), mix(2.8, 1.7, clamp(foot_m * 3.0, 0.0, 1.0)));

    // Second fine cross-rippled focusing term weaves delicate curved golden filaments across cell interiors.
    let f2 = abs(sin(dot(p, d0) * 6.4 - time_s * 1.4 + s1 * 1.35 + warp.x * 1.4) + cos(dot(p, d1) * 7.2 + time_s * 1.2 + s2 * 1.25 - warp.y * 1.4));
    let web_b = pow(clamp(1.0 - f2 * 0.58, 0.0, 1.0), 4.8) * 0.36 * mid_aa;

    let cusp = pow(clamp(max(-h_xx - h_yy, 0.0) * 0.48, 0.0, 1.0), 2.2) * 0.42;
    return clamp((web_a * 1.05 + web_b + cusp * web_a) * mix(1.0, 0.35, clamp((foot_m - 0.12) * 3.0, 0.0, 1.0)), 0.0, 1.85);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let wp = in.world_pos;
    // Evaluate pixel footprint before branching for WebGPU/Metal-safe derivative uniformity.
    let bed_foot_m = max(length(dpdx(wp.xz)), length(dpdy(wp.xz)));
    let time_s = u.cam_time.w;
    let sea_y = u.ambient_sea.w;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let view_vec = u.cam_time.xyz - wp;
    let dist_m = length(view_vec);
    let V = view_vec / max(dist_m, 1e-4);

    let uv_c = clamp(in.uv_dom, vec2<f32>(0.0), vec2<f32>(1.0));
    let bathy = textureSampleLevel(bathy_tex, lin_samp, uv_c, 0.0);
    let swash = textureSampleLevel(swash_tex, lin_samp, uv_c, 0.0);
    let inland = -bathy.w;

    // Terrain normal from analytic cove heightfield or bathymetry LUT.
    let eps = 0.35;
    var h_l = bathy.x;
    var h_r = bathy.x;
    var h_d = bathy.x;
    var h_u = bathy.x;
    if (u.wind_grid.w > 0.5) {
        h_l = sb_cove_bed_height(wp.x - eps, wp.z);
        h_r = sb_cove_bed_height(wp.x + eps, wp.z);
        h_d = sb_cove_bed_height(wp.x, wp.z - eps);
        h_u = sb_cove_bed_height(wp.x, wp.z + eps);
    } else {
        let du = vec2<f32>(eps / u.domain_rect.z, 0.0);
        let dv = vec2<f32>(0.0, eps / u.domain_rect.w);
        h_l = textureSampleLevel(bathy_tex, lin_samp, clamp(uv_c - du, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).x;
        h_r = textureSampleLevel(bathy_tex, lin_samp, clamp(uv_c + du, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).x;
        h_d = textureSampleLevel(bathy_tex, lin_samp, clamp(uv_c - dv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).x;
        h_u = textureSampleLevel(bathy_tex, lin_samp, clamp(uv_c + dv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).x;
    }
    var N = normalize(vec3<f32>(h_l - h_r, 2.0 * eps, h_d - h_u));

    // Tileable 256x256 micro-grain sand normal/AO/glint LUT at two rotated scales.
    let rot_s = mat2x2<f32>(0.76, -0.65, 0.65, 0.76);
    let sg0 = textureSampleLevel(sand_lut, rep_samp, wp.xz * 0.48, 0.0);
    let sg1 = textureSampleLevel(sand_lut, rep_samp, (rot_s * wp.xz) * 1.95, 0.0);
    let sand_nxy = ((sg0.rg - 0.5) * 0.65 + (sg1.rg - 0.5) * 0.55) * 2.0;
    let sand_ao = mix(0.84, 1.04, sg0.b * 0.6 + sg1.b * 0.4);
    let sand_glint = max(sg0.a, sg1.a);
    let wind_ripple = sin(wp.x * 4.2 + sb_fbm2(wp.xz * 0.25) * 4.5);
    let underwater_ripple = sin((wp.x - wp.z * 0.18) * 6.5 + sb_fbm2(wp.xz * 0.55) * 2.2);

    // Sculpted beach footprints: soft dark depression + raised sunlit sand rim!
    var fp_dep = 0.0;
    var fp_rim = 0.0;
    var fp_grad = vec2<f32>(0.0);
    if (inland > 3.2 && inland < 19.0 && wp.z > -20.0 && wp.z < 44.0) {
        let track_z = wp.z * 0.76;
        let step_id = floor(track_z);
        let side = select(-0.30, 0.30, fract(step_id * 0.5) > 0.25);
        let f_pos = vec2<f32>(wp.x - (sb_cove_shore_x(wp.z) + 7.4 + side + sin(step_id * 0.35) * 1.15), fract(track_z) - 0.5);
        let fp_d = length(f_pos * vec2<f32>(2.35, 1.32));
        fp_dep = (1.0 - smoothstep(0.16, 0.36, fp_d)) * 0.92;
        fp_rim = smoothstep(0.24, 0.38, fp_d) * (1.0 - smoothstep(0.38, 0.58, fp_d)) * 0.85;
        fp_grad = normalize(f_pos + vec2<f32>(1e-4)) * (fp_rim * 0.42 - fp_dep * 0.32);
    }

    let wet = clamp(max(swash.g, sb_sstep(0.35, -0.35, wp.y - sea_y)), 0.0, 1.0);
    let film = swash.b;
    let foam_state = swash.r;
    // Sharp capillary dark-wet meniscus ring right at the swash drying boundary.
    let meniscus_ring = smoothstep(0.22, 0.52, wet) * (1.0 - smoothstep(0.56, 0.86, wet));

    // Warm rich golden-amber coastal sand -> glossy dark espresso-honey mirror-wet swash sand.
    let macro_var = 0.94 + 0.12 * sb_fbm2(wp.xz * 0.16);
    let dry_sand = mix(vec3<f32>(0.48, 0.33, 0.16), vec3<f32>(0.68, 0.48, 0.25), clamp(sand_ao * 0.55 + wind_ripple * 0.10, 0.0, 1.0)) * macro_var;
    let wet_tint = vec3<f32>(0.26, 0.21, 0.15);
    var albedo = mix(dry_sand, dry_sand * wet_tint, wet);
    albedo *= 1.0 - meniscus_ring * 0.28;
    albedo *= 1.0 - fp_dep * 0.42 * (1.0 - wet);
    albedo *= 1.0 + fp_rim * 0.16 * (1.0 - wet);

    // Macro `FluxCausticsGpu` envelope modulated by razor-sharp analytical Snell wave-lens ribbons
    // with subtle ~2 cm R/B chromatic dispersion strictly underwater (`depth_m > 0.03`).
    let depth_m = max(sea_y - wp.y, 0.0);
    if (depth_m > 0.008) {
        let bed_col = mix(vec3<f32>(0.46, 0.37, 0.20), vec3<f32>(0.09, 0.18, 0.15), sb_sstep(0.45, 4.2, depth_m));
        let rip_shade = 0.86 + 0.16 * underwater_ripple * sb_sstep(3.6, 0.18, depth_m);
        let c_uv0 = wp.xz / 9.2 + vec2<f32>(time_s * 0.012, -time_s * 0.009);
        let c_macro_rgb = textureSampleLevel(caustics_tex, rep_samp, c_uv0, clamp(log2(max(bed_foot_m * 28.0, 1.0)), 0.0, 4.0)).rgb;
        let macro_luma = dot(c_macro_rgb, vec3<f32>(0.34, 0.46, 0.20));
        let macro_env = mix(0.62, 1.32, smoothstep(0.08, 0.62, macro_luma));

        // Refracted sand-bed coordinate + physical ~2 cm R/B dispersion along sun azimuth.
        let sun_horiz = normalize(vec2<f32>(sun_dir.x, sun_dir.z) + vec2<f32>(1e-4, 0.0));
        let bed_p = wp.xz + sun_horiz * (depth_m * 0.28);
        let focus_s = clamp(1.38 + depth_m * 0.36, 1.35, 2.25);
        let disp_m = 0.017 * clamp(depth_m * 1.0 + 0.35, 0.35, 1.15);
        let disp_v = sun_horiz * disp_m;

        let cr = sb_snell_caustic_ribbon(bed_p + disp_v, time_s, focus_s, bed_foot_m);
        let cg = sb_snell_caustic_ribbon(bed_p,          time_s, focus_s, bed_foot_m);
        let cb = sb_snell_caustic_ribbon(bed_p - disp_v, time_s, focus_s, bed_foot_m);
        let c_sharp = vec3<f32>(cr, cg, cb) * macro_env * vec3<f32>(1.36, 1.14, 0.72);
        let c_mask = exp(-depth_m * 0.44) * smoothstep(0.025, 0.14, depth_m);
        albedo = bed_col * rip_shade + c_sharp * sun_col * c_mask * 0.52;
        N = normalize(N + vec3<f32>(underwater_ripple * 0.055, 0.0, underwater_ripple * 0.028));
    }

    // Distant tropical headland lush olive-green canopy & volcanic bluff strata.
    if (u.wind_grid.w > 0.5) {
        let foliage_mask = sb_sstep(1.2, 2.9, wp.y) * sb_sstep(-50.0, -70.0, wp.z);
        let rock_mask = sb_sstep(0.18, 0.46, 1.0 - N.y) * sb_sstep(0.35, 2.6, wp.y) * sb_sstep(-52.0, -76.0, wp.z);
        let canopy_n = sb_fbm2(wp.xz * 0.42 + vec2<f32>(1.3, 4.1));
        let canopy_hi = sb_noise2(wp.xz * 1.85);
        let strata = sin(wp.y * 5.2 + canopy_n * 3.8) * 0.5 + 0.5;
        let palm_col = mix(vec3<f32>(0.032, 0.068, 0.020), vec3<f32>(0.15, 0.19, 0.052), canopy_n * 0.65 + canopy_hi * 0.35);
        let rock_col = mix(vec3<f32>(0.085, 0.072, 0.058), vec3<f32>(0.22, 0.175, 0.13), strata * 0.55 + canopy_n * 0.45);
        albedo = mix(albedo, rock_col, rock_mask * 0.88);
        albedo = mix(albedo, palm_col, foliage_mask * (0.94 - rock_mask * 0.38));
        let hd_bump = vec3<f32>((canopy_hi - 0.5) * 0.32, 0.0, (canopy_n - 0.5) * 0.32) * max(foliage_mask, rock_mask);
        N = normalize(N + hd_bump);
    }

    // Silky fine coastal sand normal (zero rough concrete stucco) -> glass-flat mirror film on wet swash.
    let dry_bump = vec3<f32>(sand_nxy.x * 0.068 + wind_ripple * 0.025 + fp_grad.x, 0.0, sand_nxy.y * 0.068 + fp_grad.y);
    let smooth_n = mix(normalize(N + dry_bump), vec3<f32>(N.x * 0.12, 1.0, N.z * 0.12), clamp(wet * 0.92 + film * 6.5, 0.0, 0.98));
    let Nf = normalize(smooth_n);
    let NoL = max(dot(Nf, sun_dir), 0.0);
    let NoV = max(dot(Nf, V), 0.0);
    let H = normalize(sun_dir + V);
    let NoH = max(dot(Nf, H), 0.0);

    let shadow = sb_sample_palm_shadow(wp, N);
    let sky_hemi = sb_sample_sky_lut(Nf, sky_lut, sky_samp);
    let rough = mix(0.84, 0.042, clamp(wet * 0.86 + film * 10.0, 0.0, 1.0));
    let alpha_r = rough * rough;
    let spec_pow = max(2.0 / max(alpha_r * alpha_r, 0.0004) - 2.0, 4.0);
    let fres = sb_fresnel_water(NoV);
    let refl_dir = reflect(-V, Nf);
    let refl_col = sb_sample_sky_lut(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.01), refl_dir.z), sky_lut, sky_samp);

    var lit = albedo * (amb * 0.40 + sky_hemi * 0.36 + sun_col * (NoL * 0.92 * mix(0.24, 1.0, shadow) + 0.04));
    let wet_refl_strength = clamp(wet * (0.18 + 0.72 * fres) + film * 2.0, 0.0, 0.76) * sb_sstep(0.24, -0.04, depth_m);
    lit = mix(lit, refl_col, wet_refl_strength);
    lit += sun_col * pow(NoH, min(spec_pow, 420.0)) * (mix(0.02, 0.98, wet) + 0.18 * fres) * shadow;

    if (wet < 0.35 && wp.y > sea_y && wp.y < 3.2) {
        lit += sun_col * sand_glint * NoL * 0.42 * (1.0 - wet) * shadow;
    }

    // Tileable 512x512 puffy normal-mapped 3D swash foam ridges + thin dark wet contact shadow!
    if (foam_state > 0.025 && wp.y >= sea_y - 0.12 && inland > -2.6) {
        let warp = vec2<f32>(sb_fbm2(wp.xz * 0.62), sb_fbm2(wp.xz * 0.62 + vec2<f32>(4.1, 7.3))) - 0.5;
        let f_uv0 = wp.xz * 0.145 + warp * 0.22 + vec2<f32>(time_s * 0.008, 0.0);
        let f_uv1 = (rot_s * wp.xz) * 0.34 - warp * 0.14 + vec2<f32>(0.0, -time_s * 0.006);
        let fs0 = textureSampleLevel(foam_lut, rep_samp, f_uv0, 0.0);
        let fs1 = textureSampleLevel(foam_lut, rep_samp, f_uv1, 0.0);
        let soft_f = fs0.b * 0.62 + fs1.b * 0.38;
        let hard_f = max(fs0.a, fs1.a * 0.82);
        let rim = smoothstep(0.70, 0.95, foam_state);
        let f_mask = clamp(
            max(hard_f * smoothstep(0.08, 0.52, foam_state) * 1.15, soft_f * smoothstep(0.28, 0.82, foam_state) * 0.95)
            + rim * smoothstep(0.18, 0.65, soft_f) * 0.82,
            0.0,
            1.0,
        );
        // Dark contact shadow immediately down-sun of thick raised foam ridges!
        let sh_uv = f_uv0 + sun_dir.xz * 0.018;
        let f_up = textureSampleLevel(foam_lut, rep_samp, sh_uv, 0.0);
        let ridge_shadow = smoothstep(0.32, 0.72, max(f_up.b, f_up.a)) * (1.0 - f_mask) * smoothstep(0.08, 0.55, foam_state);
        lit *= 1.0 - ridge_shadow * 0.44;

        let fn_xy = ((fs0.rg - 0.5) * 0.72 + (fs1.rg - 0.5) * 0.48) * 3.4;
        let foam_n = normalize(vec3<f32>(fn_xy.x, 1.0, fn_xy.y));
        let f_wrap = clamp((dot(foam_n, sun_dir) + 0.55) / 1.55, 0.0, 1.0);
        let sandy_edge = sb_sstep(0.65, 2.5, inland) * (1.0 - rim) * 0.14;
        let cool_crevice = vec3<f32>(0.68, 0.76, 0.82);
        let warm_top = mix(vec3<f32>(0.99, 0.97, 0.93), vec3<f32>(0.80, 0.67, 0.49), sandy_edge);
        let foam_albedo = mix(cool_crevice, warm_top, 0.36 + 0.64 * f_wrap);
        let foam_col = foam_albedo * (amb * 0.62 + sky_hemi * 0.44 + sun_col * (0.16 + 0.44 * f_wrap) * mix(0.45, 1.0, shadow));
        lit = mix(lit, foam_col, f_mask * 0.96);
    }

    let final_col = sb_aerial_fog(lit, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const WET_SAND_SSR_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_tex: texture_2d<f32>;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(5) var lin_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(corners[vid], 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vp_size = u.viewport_planes.xy;
    let size_i = vec2<i32>(vp_size);
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), size_i - vec2<i32>(1));
    let z = textureLoad(refract_depth_tex, px, 0);
    if (z >= 0.9999) {
        discard;
    }
    let wp = sb_reconstruct_world(px, z, u.inv_view_proj, vp_size);
    let sea_y = u.ambient_sea.w;
    if (wp.y < sea_y - 0.02 || wp.y > sea_y + 1.45) {
        discard;
    }
    let uv_dom = clamp(sb_domain_uv(wp.xz, u.domain_rect), vec2<f32>(0.0), vec2<f32>(1.0));
    let bathy = textureSampleLevel(bathy_tex, lin_samp, uv_dom, 0.0);
    // Skip palms/headland/non-beach geometry cleanly.
    if (abs(wp.y - bathy.x) > 0.18 || bathy.w < -14.0 || bathy.w > 1.2) {
        discard;
    }
    let swash = textureSampleLevel(swash_tex, lin_samp, uv_dom, 0.0);
    let wet = clamp(max(swash.g, sb_sstep(0.35, -0.35, wp.y - sea_y)), 0.0, 1.0);
    if (wet < 0.14 || swash.r > 0.72) {
        discard;
    }
    let V = normalize(u.cam_time.xyz - wp);
    let N = normalize(vec3<f32>(bathy.y * 0.14, 1.0, bathy.z * 0.14));
    let fres = sb_fresnel_water(max(dot(N, V), 0.0));
    let ray = reflect(-V, N);
    let rough = mix(0.28, 0.04, clamp(wet + swash.b * 8.0, 0.0, 1.0));
    let hit = sb_reflect_bank(wp, ray, size_i, rough, u.view_proj, u.inv_view_proj, refract_col_tex, refract_depth_tex, lin_samp);
    let alpha = hit.weight * wet * (0.28 + 0.62 * fres) * (1.0 - smoothstep(0.30, 0.72, swash.r)) * 0.82;
    if (alpha < 0.01) {
        discard;
    }
    return vec4<f32>(hit.color, clamp(alpha, 0.0, 0.72));
}
"#;

const SHOALING_OCEAN_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(5) var refract_depth_tex: texture_depth_2d;

@group(1) @binding(0) var waveline_lut: texture_2d<f32>;
@group(1) @binding(1) var sky_lut: texture_2d<f32>;
@group(1) @binding(2) var ifft_disp: texture_2d_array<f32>;
@group(1) @binding(3) var ifft_nf: texture_2d_array<f32>;
@group(1) @binding(4) var foam_lut: texture_2d<f32>;
@group(1) @binding(5) var rep_samp: sampler;
@group(1) @binding(6) var sky_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) info: vec4<f32>,
};

fn oc_eval_surface_lut(wx: f32, wz: f32, time_s: f32) -> vec3<f32> {
    var elev = 0.0;
    var foam = 0.0;
    var calm = 0.0;
    for (var li = 0u; li < SB_ACTIVE_LINES; li = li + 1u) {
        let ws = sb_load_waveline(waveline_lut, li, wz);
        let l = (wx - ws.x_crest) * ws.n_shore.x;
        if (l > -16.0 && l < 16.0) {
            var y = 0.0;
            if (l <= 0.0) {
                let s = clamp(-l / max(ws.back_len, 0.5), 0.0, 1.0);
                y = ws.height_m * 0.5 * (1.0 + cos(SB_PI * s));
            } else if (l < ws.zt_face) {
                let t = pow(max(l / max(ws.zt_face, 0.1), 0.0), 1.0 / max(ws.q_face, 0.2));
                y = (ws.height_m - ws.thick_root * 0.5) * (1.0 - t);
            } else {
                y = -0.055 * ws.height_m * exp(-pow((l - ws.zt_face - 0.8) / max(1.4 * ws.height_m, 0.5), 2.0));
            }
            let bore = 0.26 * ws.height_m * exp(-pow((l - 0.18 * ws.height_m) / max(0.95 * ws.height_m, 0.4), 2.0));
            let wave_y = mix(y, bore, ws.collapse_c * 0.85) * ws.bay_taper;
            let under_ribbon = sb_sstep(ws.zt_face + 4.8, ws.zt_face * 0.65, abs(l)) * ws.active_ribbon;
            elev += wave_y * (1.0 - under_ribbon);
            calm = max(calm, under_ribbon);

            // Spilling whitewater after Triton's `breakerAt` (Gelatin Ultra Water, MIT): only part of
            // each crest spills (patches that differ per wave line and drift slowly), depth-limited
            // waves (H/d past ~0.4) spill harder, and spent foam trails seaward behind the moving
            // crest instead of a single uniform band along the whole bay.
            let breaking = clamp(ws.collapse_c + sb_sstep(9.5, 1.8, ws.u_crest), 0.0, 1.0);
            let along = vec2<f32>(wz * 0.116 + wx * 0.031, f32(li) * 7.3 + time_s * 0.021);
            let delay = sb_noise2(along) * 0.72 + sb_noise2(along * 2.7 + 3.1) * 0.28;
            let rel = ws.height_m / max(2.8 * ws.depth_m, 0.05);
            let depth_onset = smoothstep(0.134 + 0.073 * delay, 0.245 + 0.069 * delay, rel);
            let spill_patch = 1.0 - smoothstep(0.41, 0.75, delay) * (1.0 - 0.55 * depth_onset);
            let strength = breaking * spill_patch;
            let crest_band = exp(-pow((l - 0.45) / 1.7, 2.0));
            let behind = max(-l, 0.0);
            let spent = exp(-behind / (1.6 + 3.2 * strength)) * sb_sstep(-1.2, 0.6, -l) * 0.62;
            let residual = 0.11 * breaking * sb_sstep(-14.0, -4.0, l) * sb_sstep(0.0, -2.0, l);
            let bore_foam = max(crest_band, spent) * strength + residual * (0.5 + 0.5 * delay);
            foam = max(foam, bore_foam * ws.bay_taper * 0.94);
        }
    }
    let dist_swell = 0.18 * sin(wx * 0.11 + wz * 0.03 - time_s * 1.15)
        + 0.10 * cos(wx * 0.19 - wz * 0.08 - time_s * 1.45);
    elev += dist_swell * (1.0 - calm * 0.82);
    return vec3<f32>(elev, clamp(foam, 0.0, 1.0), clamp(calm, 0.0, 1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let nx = 128u;
    let stride = nx + 1u;
    let ix = vid % stride;
    let iz = vid / stride;
    let fx = f32(ix) / f32(nx);
    let fz = f32(iz) / f32(nx);
    let wx = mix(42.0, -480.0, pow(fx, 1.85));
    let wz = mix(-240.0, 180.0, fz);
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    let surf = oc_eval_surface_lut(wx, wz, time_s);
    let ifft_d = sb_sample_ifft_disp(vec2<f32>(wx, wz), ifft_disp, rep_samp, 0.5);
    let uv_dom = sb_domain_uv(vec2<f32>(wx, wz), u.domain_rect);
    let in_dom = uv_dom.x >= 0.0 && uv_dom.x <= 1.0 && uv_dom.y >= 0.0 && uv_dom.y <= 1.0;
    var bed_y = -14.0;
    if (u.wind_grid.w > 0.5 && wx > -110.0 && wz > -120.0 && wz < 92.0) {
        bed_y = sb_cove_bed_height(wx, wz);
    } else if (in_dom) {
        bed_y = textureSampleLevel(bathy_tex, lin_samp, uv_dom, 0.0).x;
    }

    let scallop = 1.45 * sin(wz * 0.145 + 0.4) + 0.72 * cos(wz * 0.31 - 0.6);
    let runup = 2.6 + 1.8 * sin(time_s * (6.2831853 / max(u.sky_zenith_period.w, 2.0)) + wz * 0.03) + scallop;
    let x_sh = sb_cove_shore_x(wz);
    let shallow_fade = smoothstep(0.05, 1.15, max(sea_y - bed_y, 0.0));
    let d_y = surf.x + ifft_d.y * shallow_fade * 0.65;
    let d_xz = vec2<f32>(ifft_d.x, ifft_d.z) * shallow_fade * 0.55;
    let swash_y = select(sea_y + d_y, max(bed_y + 0.015, sea_y + d_y * 0.12), wx > x_sh - 0.5 && wx < x_sh + runup);

    var out: VsOut;
    out.world_pos = vec3<f32>(wx + d_xz.x, swash_y, wz + d_xz.y);
    out.pos = u.view_proj * vec4<f32>(out.world_pos, 1.0);
    out.info = vec4<f32>(surf.y, surf.z, bed_y, d_y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Evaluate pixel footprint BEFORE any discard for WebGPU/Metal-safe Toksvig mip selection.
    let foot_m = max(length(dpdx(in.world_pos.xz)), length(dpdy(in.world_pos.xz)));
    let wp = in.world_pos;
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    let bed_y = in.info.z;

    let x_sh = sb_cove_shore_x(wp.z);
    let scallop = 1.45 * sin(wp.z * 0.145 + 0.4) + 0.72 * cos(wp.z * 0.31 - 0.6);
    let swash_edge = x_sh + 2.2 + 1.2 * sin(time_s * (6.2831853 / max(u.sky_zenith_period.w, 2.0)) + wp.z * 0.03) + scallop;
    if (u.wind_grid.w > 0.5 && wp.x > swash_edge) {
        discard;
    }
    if (bed_y > wp.y + 0.04) {
        discard;
    }

    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let view_vec = u.cam_time.xyz - wp;
    let dist_m = length(view_vec);
    let V = view_vec / max(dist_m, 1e-4);

    // Cached WaveLine LUT slope + live 3-cascade IFFT Toksvig normals + wake carvings!
    let eps = 0.55;
    let sx_l = oc_eval_surface_lut(wp.x - eps, wp.z, time_s).x;
    let sx_r = oc_eval_surface_lut(wp.x + eps, wp.z, time_s).x;
    let sz_d = oc_eval_surface_lut(wp.x, wp.z - eps, time_s).x;
    let sz_u = oc_eval_surface_lut(wp.x, wp.z + eps, time_s).x;
    let ifft_s = sb_sample_ifft_nf_toksvig(wp.xz, foot_m, ifft_nf, rep_samp);

    var impact_foam = 0.0;
    var impact_dx = 0.0;
    var impact_dz = 0.0;
    var impact_sheen = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let imp = sb_eval_impact_slot(wp.xz, u.impacts[k]);
        impact_dx += imp.x;
        impact_dz += imp.y;
        impact_foam = max(impact_foam, imp.z);
        impact_sheen = max(impact_sheen, imp.w);
    }

    let chop_damp = mix(1.0, 0.52, in.info.y) * smoothstep(0.03, 0.45, max(wp.y - bed_y, 0.0));
    var N = normalize(vec3<f32>(
        (sx_l - sx_r) / (2.0 * eps) + (ifft_s.slope.x * 1.15 - impact_dx) * chop_damp,
        1.0,
        (sz_d - sz_u) / (2.0 * eps) + (ifft_s.slope.y * 1.15 - impact_dz) * chop_damp,
    ));
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    // Beer-Lambert shallow sea-glass refraction over sunlit sand ripples & FluxCaustics.
    let vp_size = u.viewport_planes.xy;
    let screen_uv = in.pos.xy / vp_size;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let water_path = clamp(scene_dist - dist_m, 0.0, 14.0);
    let refract_uv = clamp(screen_uv + N.xz * clamp(water_path * 0.018, 0.0, 0.032), vec2<f32>(0.001), vec2<f32>(0.999));
    let bg_col = textureSampleLevel(refract_col_tex, lin_samp, refract_uv, 0.0).rgb;

    let mu = u.jerlov_churn.xyz;
    let trans = exp(-mu * max(water_path * 0.86, 0.015));
    // Natural desaturated slate-teal -> muted sea-glass jade palette matching barrels identically!
    let sea_trough = vec3<f32>(0.012, 0.036, 0.046);
    let sea_body = vec3<f32>(0.022, 0.088, 0.088);
    let sea_scatter = vec3<f32>(0.048, 0.185, 0.145);
    let deep_col = mix(sea_trough, sea_body, sb_sstep(-0.15, 0.9, in.info.w));
    let deep_lit = deep_col * (amb * 0.85 + sb_sample_sky_lut(vec3<f32>(0.0, 1.0, 0.0), sky_lut, sky_samp) * 0.55 + sun_col * 0.18);
    let sss_crest = sea_scatter * sun_col * pow(max(dot(-V, sun_dir), 0.0), 2.8)
        * sb_sstep(0.16, 1.25, in.info.w) * u.sun_color_sss.w * 0.34;
    let refracted = mix(deep_lit, bg_col, trans);

    // Physical dielectric Fresnel (`r0 = 0.0204`) + baked Sky LUT + `reflect_bank` headland/palm SSR!
    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let fres = sb_fresnel_water(NoV);
    let R = reflect(-V, N);
    var refl_col = sb_sample_sky_lut(vec3<f32>(R.x, max(R.y, 0.012), R.z), sky_lut, sky_samp);
    if (fres > 0.045 && dist_m < 145.0) {
        let bank_hit = sb_reflect_bank(wp, R, vec2<i32>(vp_size), ifft_s.rough, u.view_proj, u.inv_view_proj, refract_col_tex, refract_depth_tex, lin_samp);
        refl_col = mix(refl_col, bank_hit.color, bank_hit.weight * 0.72);
    }

    // Toksvig-modulated GGX-like sun sparkle across calm swells & ripples.
    let H = normalize(sun_dir + V);
    let NoH = clamp(dot(N, H), 0.0, 1.0);
    let a2 = max(ifft_s.spec_rough * ifft_s.spec_rough, 0.008);
    let spec_pow = clamp(2.0 / (a2 * a2) - 2.0, 28.0, 520.0);
    let glitter = sun_col * (pow(NoH, spec_pow) * (0.28 / max(a2 * 4.5, 0.16)) + pow(max(dot(R, sun_dir), 0.0), 52.0) * 0.20) * (fres * 1.45 + 0.08);

    let carve_glint = sun_col * clamp(impact_sheen, 0.0, 1.0) * (0.18 + 0.45 * pow(max(dot(R, sun_dir), 0.0), 18.0));
    var col = mix(refracted, refl_col, fres) + sss_crest + glitter + carve_glint;

    // Puffy normal-mapped lacy breaking bores & residual IFFT Jacobian foam!
    let local_depth = max(wp.y - bed_y, 0.0);
    let sed_tint = sb_sstep(0.95, 0.14, local_depth) * u.jerlov_churn.w * 0.56;
    let rot_f = mat2x2<f32>(0.76, -0.65, 0.65, 0.76);
    let fs0 = textureSampleLevel(foam_lut, rep_samp, wp.xz * 0.12 + vec2<f32>(time_s * 0.015, 0.0), 0.0);
    let fs1 = textureSampleLevel(foam_lut, rep_samp, (rot_f * wp.xz) * 0.29 - vec2<f32>(time_s * 0.012, 0.01), 0.0);
    let edge_fade = sb_sstep(swash_edge + 0.15, swash_edge - 1.55, wp.x);
    let foam_raw = clamp(in.info.x + impact_foam + ifft_s.foam * 0.26 + sb_sstep(0.055, 0.004, local_depth) * 0.36, 0.0, 1.0) * edge_fade;
    let foam_tex = clamp(max(fs0.a, fs1.a * 0.75) * 0.85 + fs0.b * 0.45, 0.0, 1.0);
    let foam_cov = clamp(foam_raw * foam_tex * 1.45 + smoothstep(0.68, 0.96, foam_raw) * 0.62, 0.0, 1.0);
    let fn_xy = ((fs0.rg - 0.5) * 0.7 + (fs1.rg - 0.5) * 0.4) * 2.8;
    let foam_n = normalize(vec3<f32>(fn_xy.x, 1.0, fn_xy.y));
    let f_wrap = clamp((dot(foam_n, sun_dir) + 0.55) / 1.55, 0.0, 1.0);
    let foam_base = mix(
        mix(vec3<f32>(0.68, 0.76, 0.80), vec3<f32>(0.98, 0.96, 0.93), f_wrap),
        vec3<f32>(0.72, 0.54, 0.33),
        sed_tint * (1.0 - smoothstep(0.65, 0.95, foam_raw) * 0.42),
    );
    let foam_lit = foam_base * (amb * 0.68 + sun_col * (0.18 + 0.42 * f_wrap));
    col = mix(col, foam_lit, foam_cov * sb_sstep(0.002, 0.030, local_depth + in.info.x));
    col = mix(bg_col, col, select(1.0, edge_fade, u.wind_grid.w > 0.5));

    let final_col = sb_aerial_fog(col, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const BARREL_RIBBON_SHARED_FN: &str = r#"
struct RibbonPt {
    l: f32,
    y: f32,
    a_inner: f32,
    a_foam: f32,
    a_thick: f32,
    a_curl: f32,
    a_disp: f32,
};

// Continuous 84-sample single-surface barrel cross-section with smooth rounded `TIP -> OUT` (`i=42..58`).
fn rb_section_point(i: u32, ws: WaveLine) -> RibbonPt {
    var pt: RibbonPt;
    let h = ws.height_m;
    let m = ws.stand;
    let c = ws.collapse_c;
    let fade = ws.active_ribbon;
    // Moonshot #12: Irribarren-number morphing from local bathymetry slope (spilling -> plunging -> surging).
    let ir = sb_irribarren_morph(ws.slope_tan, h, 11.4);
    let ir_overhang = ir.x;
    let ir_hollow = ir.y;
    let ir_foam_apron = ir.z;
    let tube_open = ws.pitched * clamp(0.32 + 0.76 * ir_hollow, 0.14, 1.04) * (1.0 - ws.spill * 0.55) * (1.0 - c);
    let b_rad = 0.56 * h;
    let a_rad = b_rad * mix(0.92, 1.32, clamp(ir_overhang * 0.85, 0.0, 1.0));
    let y_center = b_rad - 0.14;
    let sweep = mix(150.0, 270.0, clamp(ws.tj / max(ws.t_land, 0.1), 0.0, 1.0) * clamp(tube_open * (0.68 + 0.36 * ir_hollow), 0.0, 1.0));
    let phi_end = (270.0 - sweep) * (SB_PI / 180.0);
    let pull = 1.0 - 0.35 * c;
    let t_root = max(ws.thick_root, 0.09 * h);
    let t_tip = max(ws.thick_tip, 0.055);

    var l = 0.0;
    var y = 0.0;
    var a_inner = 0.0;
    var a_foam = 0.0;
    var a_thick = 3.0;
    var a_curl = 0.0;
    var a_disp = 0.25;

    if (i < 8u) {
        let f = f32(i) / 7.0;
        let e = 1.0 - pow(1.0 - f, 2.0);
        let start_edge = mix(ws.zt_face, 0.0, tube_open);
        l = mix(max(ws.zt_face, a_rad) + 5.8, start_edge, e);
        y = mix(-0.18, mix(0.0, -0.14, tube_open), smoothstep(0.0, 1.0, f));
        let tip_l = a_rad * cos(phi_end);
        let impact_d = abs(l - max(tip_l, 0.5));
        a_foam = clamp(exp(-pow(impact_d / max(0.32 * h + 0.45, 0.4), 2.0)) * tube_open * 0.18
            + c * sb_sstep(ws.zt_face + 2.5, ws.zt_face - 1.2, l) * 0.68, 0.0, 1.0);
        a_thick = 4.2;
        // a_disp = 1.0 at skirt apron so ribbon matches SHOALING_OCEAN_WGSL displacement identically!
        a_disp = mix(1.0, 0.18, e);
    } else if (i < 42u) {
        let t = f32(i - 8u) / 34.0;
        let l_sh = mix(ws.zt_face, 0.0, pow(t, 0.85));
        let y_sh = h * (1.0 - pow(1.0 - t, 1.65));
        let phi = 270.0 * (SB_PI / 180.0) - (sweep * (SB_PI / 180.0)) * t * 0.96;
        let l_tub = a_rad * cos(phi) * pull;
        let y_tub = y_center + b_rad * sin(phi);
        l = mix(l_sh, l_tub, tube_open);
        y = mix(y_sh, y_tub, tube_open);
        a_inner = smoothstep(0.08, 0.28, t) * tube_open;
        let lip_zone = smoothstep(0.58, 1.0, t);
        a_thick = mix(mix(3.2, 0.62, t), t_tip + 0.08, lip_zone);
        a_curl = smoothstep(0.40, 0.96, t) * m;
        let spill_apron = ir_foam_apron * smoothstep(0.76, 1.0, t) * (1.0 - ir_hollow * 0.75) * 0.24;
        // Clean glassy sea-jade face — foam stays strictly right along the throwing crest lip!
        a_foam = clamp(0.52 * smoothstep(0.92, 1.0, t) * tube_open + spill_apron + c * 0.72, 0.0, 1.0);
        a_disp = mix(0.18, 0.06, t);
    } else if (i < 58u) {
        // Smooth 16-step rounded lip wrap preserving the full dramatic 268-deg overhanging barrel arch!
        let f = f32(i - 42u) / 15.0;
        let phi_start = 270.0 * (SB_PI / 180.0) - (sweep * (SB_PI / 180.0)) * 0.96;
        let phi_end_wrap = 136.0 * (SB_PI / 180.0);
        let p_in = vec2<f32>(a_rad * cos(phi_start) * pull, y_center + b_rad * sin(phi_start));
        let nx_e = b_rad * cos(phi_end);
        let ny_e = a_rad * sin(phi_end);
        let nl_e = max(length(vec2<f32>(nx_e, ny_e)), 1e-4);
        let p_tip = vec2<f32>(
            (a_rad * cos(phi_end) + (nx_e / nl_e) * t_tip * 0.55) * pull,
            y_center + b_rad * sin(phi_end) + (ny_e / nl_e) * t_tip * 0.55,
        );
        let th_out = mix(t_tip, t_root * 2.1, 0.78);
        let nx_o = b_rad * cos(phi_end_wrap);
        let ny_o = a_rad * sin(phi_end_wrap);
        let nl_o = max(length(vec2<f32>(nx_o, ny_o)), 1e-4);
        let p_out = vec2<f32>(
            (a_rad * cos(phi_end_wrap) + (nx_o / nl_o) * th_out) * pull,
            y_center + b_rad * sin(phi_end_wrap) + (ny_o / nl_o) * th_out,
        );
        let omt = 1.0 - f;
        let ctrl = p_tip + vec2<f32>(t_tip * 0.35, t_tip * 0.55);
        let bez = omt * omt * p_in + 2.0 * omt * f * ctrl + f * f * p_out;
        let l_sh = mix(0.0, -ws.back_len * 0.25, f);
        let y_sh = h * (0.98 - 0.16 * f * f);
        l = mix(l_sh, bez.x, tube_open);
        y = mix(y_sh, bez.y, tube_open);
        a_inner = smoothstep(0.45, 0.0, f) * tube_open;
        a_thick = mix(t_tip + 0.06, th_out + 0.14, f * f);
        a_curl = mix(0.95, 0.30, f) * m;
        a_foam = clamp(0.68 * smoothstep(0.0, 0.25, f) * smoothstep(0.68, 0.20, f) * m + c * 0.78, 0.0, 1.0);
        a_disp = mix(0.06, 0.16, f);
    } else if (i < 78u) {
        let s = f32(i - 57u) / 20.0;
        let phi_end_wrap = 136.0 * (SB_PI / 180.0);
        let th_out = mix(t_tip, t_root * 2.1, 0.78);
        let nx_o = b_rad * cos(phi_end_wrap);
        let ny_o = a_rad * sin(phi_end_wrap);
        let nl_o = max(length(vec2<f32>(nx_o, ny_o)), 1e-4);
        let start_l = mix(-ws.back_len * 0.25, (a_rad * cos(phi_end_wrap) + (nx_o / nl_o) * th_out) * pull, tube_open);
        let start_y = mix(h * 0.82, y_center + b_rad * sin(phi_end_wrap) + (ny_o / nl_o) * th_out, tube_open);
        l = start_l - ws.back_len * 0.82 * s;
        y = start_y * pow(max(0.5 * (1.0 + cos(SB_PI * s)), 0.0), 0.90);
        a_inner = 0.0;
        a_thick = mix(th_out + 0.2, 5.2, s);
        a_curl = smoothstep(0.35, 0.0, s) * 0.30 * m;
        a_foam = clamp(c * 0.32 * (1.0 - s), 0.0, 1.0);
        a_disp = mix(0.16, 0.92, s);
    } else {
        let f = f32(i - 77u) / 6.0;
        let phi_end_wrap = 136.0 * (SB_PI / 180.0);
        let th_out = mix(t_tip, t_root * 2.1, 0.78);
        let nx_o = b_rad * cos(phi_end_wrap);
        let ny_o = a_rad * sin(phi_end_wrap);
        let nl_o = max(length(vec2<f32>(nx_o, ny_o)), 1e-4);
        let start_l = mix(-ws.back_len * 1.07, (a_rad * cos(phi_end_wrap) + (nx_o / nl_o) * th_out) * pull - ws.back_len * 0.82, tube_open);
        l = start_l - f * 5.8;
        y = mix(0.0, -0.22, smoothstep(0.0, 1.0, f));
        a_inner = 0.0;
        a_thick = 5.0;
        a_curl = 0.0;
        a_foam = 0.0;
        a_disp = 1.0;
    }

    if (c > 0.0) {
        let bore = 0.28 * h * exp(-pow((l - 0.16 * h) / max(1.0 * h, 0.45), 2.0));
        y = mix(y, bore, c * 0.80);
        l *= mix(1.0, 0.72, c);
    }

    pt.l = l;
    pt.y = mix(-0.18, y, fade);
    pt.a_inner = a_inner;
    pt.a_foam = a_foam * fade;
    pt.a_thick = max(a_thick, 0.06);
    pt.a_curl = a_curl * (1.0 - c);
    pt.a_disp = a_disp;
    return pt;
}
"#;

// Backwards-compatible @group(0)-only barrel ribbon shader used by ShorebreakRibbonGpu (world.rs).
const BARREL_RIBBON_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) info: vec4<f32>,
    @location(3) wave_meta: vec4<f32>,
    @location(4) uv_arc: vec4<f32>,
};

fn rb_world_pos_fb(i: u32, z: f32, li: u32) -> vec3<f32> {
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    var ws = sb_eval_wave_line(li, z, time_s, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(li) * 3.7, time_s * 0.04 + f32(li) * 1.9));
    let lobe = clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n), 0.48, 1.38);
    ws.height_m *= lobe;
    let pt = rb_section_point(i, ws);
    let warp = sb_lip_warp(z, f32(li), time_s);
    let l_org = pt.l + warp.x * 0.48 * pt.a_curl;
    let y_org = pt.y + warp.y * 0.52 * pt.a_curl;
    return vec3<f32>(ws.x_crest + ws.n_shore.x * l_org, sea_y + y_org, z + ws.n_shore.y * l_org);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let i = vid % SB_RIBBON_NU;
    let j = vid / SB_RIBBON_NU;
    let fj = f32(j) / f32(SB_RIBBON_NALONG - 1u);
    let z = mix(-112.0, 92.0, fj);
    let ws = sb_eval_wave_line(inst, z, u.cam_time.w, u.sky_zenith_period.w, u.sky_horizon_tau.w, u.ambient_sea.w);
    let pt = rb_section_point(i, ws);
    let p = rb_world_pos_fb(i, z, inst);
    let ip = min(i + 1u, SB_RIBBON_NU - 1u);
    let im = select(i - 1u, 0u, i == 0u);
    let p_sec = rb_world_pos_fb(ip, z, inst) - rb_world_pos_fb(im, z, inst);
    let p_z = rb_world_pos_fb(i, z + 0.3, inst) - rb_world_pos_fb(i, z - 0.3, inst);
    var n = cross(p_sec, p_z);
    n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), length(n) > 1e-4);
    var out: VsOut;
    out.world_pos = p;
    out.pos = u.view_proj * vec4<f32>(p, 1.0);
    out.normal = n;
    out.info = vec4<f32>(pt.a_inner, pt.a_foam, pt.a_thick, pt.a_curl);
    out.wave_meta = vec4<f32>(ws.height_m, ws.sediment * u.jerlov_churn.w, ws.active_ribbon, f32(inst));
    out.uv_arc = vec4<f32>(z, f32(i) / f32(SB_RIBBON_NU - 1u), ws.collapse_c, fj);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.wave_meta.z < 0.08) {
        discard;
    }
    let wp = in.world_pos;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - wp);
    var N = normalize(in.normal);
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let NoL = max(dot(N, sun_dir), 0.0);
    let fres = sb_fresnel_water(NoV);
    let sea_y = u.ambient_sea.w;
    let height_frac = clamp((wp.y - sea_y) / max(in.wave_meta.x, 0.3), 0.0, 1.15);

    let rideable_face = smoothstep(0.60, 0.44, in.uv_arc.y);
    var carve_foam = 0.0;
    var carve_sheen = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let imp = sb_eval_impact_slot(wp.xz, u.impacts[k]);
        carve_foam = max(carve_foam, imp.z);
        carve_sheen = max(carve_sheen, imp.w);
    }
    carve_foam = clamp(carve_foam * rideable_face, 0.0, 1.0);
    carve_sheen = clamp(carve_sheen * rideable_face, 0.0, 1.0);

    let vp_size = u.viewport_planes.xy;
    let screen_uv = clamp(in.pos.xy / max(vp_size, vec2<f32>(1.0)), vec2<f32>(0.002), vec2<f32>(0.998));
    let bg_refr = textureSampleLevel(refract_col_tex, lin_samp, screen_uv, 0.0).rgb;
    let lower_face = smoothstep(0.36, 0.02, height_frac);
    let body = mix(vec3<f32>(0.012, 0.036, 0.046), vec3<f32>(0.048, 0.185, 0.145), height_frac)
        * (amb * 1.15 + sun_col * (0.24 + 0.42 * NoL))
        + vec3<f32>(0.14, 0.24, 0.18) * (amb * 0.9 + sun_col * 0.22) * lower_face;
    let R = reflect(-V, N);
    let refl = sb_sky_color(vec3<f32>(R.x, max(R.y, 0.01), R.z), sun_dir, sun_col, u.sky_zenith_period.xyz, u.sky_horizon_tau.xyz);
    var col = mix(body, refl, fres) + sun_col * carve_sheen * 0.35;
    let foam_lit = vec3<f32>(0.96, 0.94, 0.91) * (amb * 0.95 + sun_col * (0.28 + 0.34 * NoL));
    let lip_teeth = smoothstep(0.78, 0.95, in.info.w) * pow(max(sin(in.uv_arc.x * 2.85) * 0.5 + 0.5, 0.0), 3.0) * 0.65;
    col = mix(col, foam_lit, clamp(max(in.info.y * 0.85, max(carve_foam * 0.90, lip_teeth)), 0.0, 1.0));
    let base_blend = smoothstep(sea_y - 0.02, sea_y + 0.16, wp.y);
    col = mix(mix(bg_refr, refl, fres * 0.55), col, base_blend);
    return vec4<f32>(col, 1.0);
}
"#;

// Full photorealistic @group(0) + @group(1) Barrel Ribbon shader used by ShorebreakSceneRenderer!
const BARREL_RIBBON_SCENE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;

@group(1) @binding(0) var waveline_lut: texture_2d<f32>;
@group(1) @binding(1) var sky_lut: texture_2d<f32>;
@group(1) @binding(2) var ifft_disp: texture_2d_array<f32>;
@group(1) @binding(3) var ifft_nf: texture_2d_array<f32>;
@group(1) @binding(4) var foam_lut: texture_2d<f32>;
@group(1) @binding(5) var rep_samp: sampler;
@group(1) @binding(6) var sky_samp: sampler;

fn rb_world_pos_lut(i: u32, z: f32, li: u32) -> vec3<f32> {
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    let ws = sb_load_waveline(waveline_lut, li, z);
    let pt = rb_section_point(i, ws);
    let lip_wob = ws.lip_warp_x * 0.50 * pt.a_curl;
    let face_und = (sb_noise2(vec2<f32>(z * 0.22, f32(i) * 0.09 - time_s * 0.22)) - 0.5) * 0.16 * (1.0 - pt.a_disp);
    let l_org = pt.l + lip_wob + face_und * 0.65;
    let y_org = pt.y + (ws.lip_warp_y * 0.54 + lip_wob * 0.30) * pt.a_curl + face_und * 0.35;
    let wx = ws.x_crest + ws.n_shore.x * l_org;
    let wz = z + ws.n_shore.y * l_org;
    return vec3<f32>(wx, sea_y + y_org, wz);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) info: vec4<f32>,
    @location(3) wave_meta: vec4<f32>,
    @location(4) uv_arc: vec4<f32>,
    @location(5) t_along: vec3<f32>,
    @location(6) t_arc: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let i = vid % SB_RIBBON_NU;
    let j = vid / SB_RIBBON_NU;
    let fj = f32(j) / f32(SB_RIBBON_NALONG - 1u);
    let z = mix(-112.0, 92.0, fj);
    let ws = sb_load_waveline(waveline_lut, inst, z);
    let pt = rb_section_point(i, ws);

    let p_base = rb_world_pos_lut(i, z, inst);
    let ip = min(i + 1u, SB_RIBBON_NU - 1u);
    let im = select(i - 1u, 0u, i == 0u);
    let p_sec = rb_world_pos_lut(ip, z, inst) - rb_world_pos_lut(im, z, inst);
    let p_z = rb_world_pos_lut(i, z + 0.35, inst) - rb_world_pos_lut(i, z - 0.35, inst);
    let t_arc = select(vec3<f32>(1.0, 0.0, 0.0), normalize(p_sec), length(p_sec) > 1e-4);
    let t_along = select(vec3<f32>(0.0, 0.0, 1.0), normalize(p_z), length(p_z) > 1e-4);
    var n = cross(p_sec, p_z);
    n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), length(n) > 1e-4);

    // Project live IFFT displacement along N_geom (with a_disp = 1.0 on skirts to match ocean mesh identically!).
    let ifft_d = sb_sample_ifft_disp(p_base.xz, ifft_disp, rep_samp, 0.5);
    let apron_w = smoothstep(0.65, 1.0, pt.a_disp);
    let disp_world = mix(n * (ifft_d.y * 0.42 * pt.a_disp), vec3<f32>(ifft_d.x * 0.55, ifft_d.y * 0.65, ifft_d.z * 0.55), apron_w);
    let p = p_base + disp_world * ws.active_ribbon;

    let peak_foam = smoothstep(0.56, 0.88, ws.peak_n) * smoothstep(0.60, 0.96, pt.a_curl) * 0.52;
    var out: VsOut;
    out.world_pos = p;
    out.pos = u.view_proj * vec4<f32>(p, 1.0);
    out.normal = n;
    out.info = vec4<f32>(pt.a_inner, clamp(pt.a_foam + peak_foam, 0.0, 1.0), pt.a_thick, pt.a_curl);
    out.wave_meta = vec4<f32>(ws.height_m, ws.sediment * u.jerlov_churn.w, ws.active_ribbon, f32(inst));
    out.uv_arc = vec4<f32>(z, f32(i) / f32(SB_RIBBON_NU - 1u), ws.collapse_c, pt.a_disp);
    out.t_along = t_along;
    out.t_arc = t_arc;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Evaluate pixel footprint BEFORE any discard for Metal/WebGPU-safe Toksvig mip selection.
    let foot_m = max(length(dpdx(in.world_pos)), length(dpdy(in.world_pos)));
    let ribbon_act = in.wave_meta.z;
    if (ribbon_act < 0.08) {
        discard;
    }
    let wp = in.world_pos;
    let sea_y = u.ambient_sea.w;
    let bed_y = sb_cove_bed_height(wp.x, wp.z);
    if (u.wind_grid.w > 0.5 && wp.y < bed_y - 0.14) {
        discard;
    }
    // NO hard `if (wp.y < sea_y - 0.04) discard;`! Seamless ocean-skirt depth blending kills the black sausage outline!

    let time_s = u.cam_time.w;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let view_vec = u.cam_time.xyz - wp;
    let dist_m = length(view_vec);
    let V = view_vec / max(dist_m, 1e-4);

    let a_inner = in.info.x;
    let a_foam = in.info.y;
    let a_thick = max(in.info.z, 0.05);
    let a_curl = in.info.w;
    let wave_h = max(in.wave_meta.x, 0.3);
    let sed = clamp(in.wave_meta.y, 0.0, 1.2);
    let height_frac = clamp((wp.y - sea_y) / wave_h, 0.0, 1.15);

    let is_backface = dot(in.normal, V) < 0.0;
    var N = normalize(in.normal);
    if (is_backface) {
        N = -N;
    }

    // Project live 3-cascade IFFT slopes onto orthonormal tangent frame `(T_along, T_arc)` — crisp close-up liquid chop, ZERO zebra stripes!
    let surf_uv = vec2<f32>(in.uv_arc.x * 1.15, in.uv_arc.y * wave_h * 6.0 - time_s * 0.95);
    let uv_foot = max(length(dpdx(surf_uv)), length(dpdy(surf_uv)));
    let ifft_s = sb_sample_ifft_nf_toksvig(surf_uv * 1.65, min(uv_foot * 0.85, foot_m * 0.55), ifft_nf, rep_samp);
    let nf_cap = textureSampleLevel(ifft_nf, rep_samp, surf_uv / 5.2, 2, 0.0).xyz;
    let t_along = normalize(in.t_along);
    let t_arc = normalize(in.t_arc - t_along * dot(in.t_arc, t_along));
    let cap_sx = (-nf_cap.x / max(nf_cap.y, 0.28)) * 1.75;
    let cap_sz = (-nf_cap.z / max(nf_cap.y, 0.28)) * 1.75;
    let micro_w = (sb_fbm2(surf_uv * 2.8 + vec2<f32>(time_s * 0.35, -time_s * 0.55)) - 0.5) * 0.42;

    // Sample rider carve wake & spray roostertail impacts right on the rideable emerald barrel wall!
    let rideable_face = smoothstep(0.60, 0.44, in.uv_arc.y);
    var carve_dx = 0.0;
    var carve_dz = 0.0;
    var carve_foam = 0.0;
    var carve_sheen = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let imp = sb_eval_impact_slot(wp.xz, u.impacts[k]);
        carve_dx += imp.x;
        carve_dz += imp.y;
        carve_foam = max(carve_foam, imp.z);
        carve_sheen = max(carve_sheen, imp.w);
    }
    carve_dx *= rideable_face;
    carve_dz *= rideable_face;
    carve_foam = clamp(carve_foam * rideable_face, 0.0, 1.0);
    carve_sheen = clamp(carve_sheen * rideable_face, 0.0, 1.0);

    let chop_scale = mix(1.55, 1.18, in.uv_arc.w);
    N = normalize(
        N + t_along * (ifft_s.slope.x * chop_scale + cap_sx + micro_w)
          + t_arc * (ifft_s.slope.y * chop_scale + cap_sz)
          + vec3<f32>(-carve_dx * 0.65, carve_sheen * 0.18, -carve_dz * 0.65)
    );

    // Real seabed refraction strictly on the front-facing low translucent base, with depth-guarded
    // UV validation so the barrel never pulls closer geometry or self-refraction lip outlines.
    let vp_size = u.viewport_planes.xy;
    let screen_uv = in.pos.xy / vp_size;
    let refr_uv_cand = clamp(screen_uv + N.xz * 0.018, vec2<f32>(0.002), vec2<f32>(0.998));
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let refr_cand_dist = sb_linear_view_depth(vec2<i32>(refr_uv_cand * vp_size), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let refr_uv = select(screen_uv, refr_uv_cand, refr_cand_dist >= dist_m - 0.06);
    let bg_refr = textureSampleLevel(refract_col_tex, lin_samp, refr_uv, 0.0).rgb;
    let refr_path = clamp(scene_dist - dist_m, 0.0, 12.0);
    let bed_valid = smoothstep(5.8, 1.0, refr_path)
        * smoothstep(0.62, 0.05, height_frac)
        * smoothstep(0.35, 0.04, a_inner)
        * select(1.0, 0.0, is_backface);

    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let NoL = max(dot(N, sun_dir), 0.0);

    // Natural desaturated slate-teal -> muted sea-glass jade palette (matches SHOALING_OCEAN & concept art!).
    let sea_trough = vec3<f32>(0.012, 0.036, 0.046);
    let sea_body = vec3<f32>(0.022, 0.088, 0.088);
    let sea_scatter = vec3<f32>(0.048, 0.185, 0.145);
    let sea_crest = vec3<f32>(0.125, 0.310, 0.225);

    let mu = u.jerlov_churn.xyz;
    let transmit = exp(-mu * a_thick * 1.15);
    let thin = exp(-a_thick * 0.92);
    let to_frag = -V;
    let hg = sb_hg_phase(dot(to_frag, sun_dir), 0.58);
    let phase = clamp(hg * 0.95 + pow(max(dot(to_frag, sun_dir), 0.0), 3.0) * 0.45, 0.12, 1.18);

    let sky_hemi = sb_sample_sky_lut(vec3<f32>(0.0, 1.0, 0.0), sky_lut, sky_samp);
    let sand_bounce = vec3<f32>(0.22, 0.26, 0.18) * (sun_col * 0.28 + amb * 0.92) * smoothstep(0.72, 0.0, height_frac);
    let lower_face = smoothstep(0.36, 0.02, height_frac);
    let grazing_fill = (1.0 - NoL) * (0.45 + 0.55 * (1.0 - NoV));
    let seabed_bounce_fill = (vec3<f32>(0.15, 0.26, 0.20) * (sun_col * 0.22 + sky_hemi * 0.55 + amb * 0.72)
        + bg_refr * vec3<f32>(0.22, 0.34, 0.26)) * lower_face * (0.42 + 0.58 * grazing_fill);
    var body = mix(
        mix(sea_trough, sea_body, NoL * 0.60 + 0.40),
        mix(sea_body, sea_scatter, pow(max(height_frac, 0.0), 1.15) * (thin * 0.80 + 0.28)),
        height_frac * (thin * 0.52 + 0.48),
    );
    body = body * (sun_col * (NoL * 0.40 + 0.26) + sky_hemi * 0.55 + amb * 0.72) + sand_bounce * 0.52 + seabed_bounce_fill;
    let base_trans = exp(-mu * max(refr_path * 0.86, 0.015));
    let glass_refr = bed_valid * 0.42;
    body = mix(body, bg_refr * mix(vec3<f32>(0.54, 0.88, 0.78), base_trans, lower_face), glass_refr);

    // Translucent backlit sea-glass jade glow through thin face & throwing crest lip!
    let face_gate = smoothstep(0.12, 0.62, height_frac) * (0.42 + 0.58 * a_curl);
    let sss = mix(sea_scatter, sea_crest, thin) * sun_col * transmit * phase * face_gate * u.sun_color_sss.w * 0.48;

    // Physical dielectric Fresnel (`r0 = 0.0204`, NOT `* 0.48`!).
    let fres_ext = sb_fresnel_water(NoV);
    let fres_in = clamp(sb_fresnel_water(NoV) + 0.08, 0.08, 0.76);
    let fres = mix(fres_ext, fres_in, a_inner);
    let R = reflect(-V, N);
    let R_ext = normalize(vec3<f32>(R.x, max(R.y, 0.01), R.z));
    let R_blend = normalize(mix(R_ext, R, smoothstep(0.05, 0.45, a_inner)));
    var refl = sb_sample_sky_lut(R_blend, sky_lut, sky_samp);

    // Bright luminous aquamarine barrel-mouth interior + golden sand-bounce light.
    let mouth_dir = normalize(vec3<f32>(0.08, 0.08, 0.99));
    let to_mouth = max(dot(R, mouth_dir), 0.0);
    let out_front = max(R.x * 1.35, 0.0) * max(-R.y * 0.45 + 0.65, 0.0);
    let open = clamp(pow(to_mouth, 2.4) + out_front * 0.65, 0.0, 1.0);
    let tube_seen = mix(vec3<f32>(0.026, 0.145, 0.155), vec3<f32>(0.16, 0.44, 0.39), clamp(R.y * 0.5 + 0.55, 0.0, 1.0) * 0.78 + 0.22)
        * (sun_col * 0.40 + amb * 1.15) * (transmit * 0.50 + 0.50) + sand_bounce;
    refl = mix(refl, mix(tube_seen, refl * 0.92, open), a_inner);
    let sheen = refl * (pow(to_mouth, 22.0) * 0.85 + pow(to_mouth, 160.0) * 2.0) * a_inner;

    let in_tube = clamp(a_curl * 1.25, 0.0, 1.0) * a_inner;
    let through = vec3<f32>(0.075, 0.36, 0.29) * (sun_col * phase * 0.58 + amb * 0.95) * transmit;
    body = mix(body, through, thin * a_inner * 0.48) + sand_bounce * a_inner * 0.60;
    let glow = mix(sea_scatter, sea_crest, clamp(1.0 - a_thick * 0.38, 0.0, 1.0))
        * (sun_col * 0.36 + amb * 0.95) * (transmit * 0.65 + 0.35);
    body = mix(body, glow, in_tube * 0.40);

    // Toksvig-modulated sun sparkle hugging curved wet barrel face & lip!
    let H = normalize(sun_dir + V);
    let NoH = clamp(dot(N, H), 0.0, 1.0);
    let a2 = max(ifft_s.spec_rough * ifft_s.spec_rough, 0.008);
    let spec_pow = clamp(2.0 / (a2 * a2) - 2.0, 32.0, 560.0);
    let glitter = sun_col * (pow(NoH, spec_pow) * (0.34 / max(a2 * 4.5, 0.16)) + pow(max(dot(R, sun_dir), 0.0), 64.0) * 0.25) * (fres * 1.85 + 0.10);

    let deep_core = smoothstep(0.32, 0.92, in.uv_arc.z) * a_inner;
    let carve_rail_glint = (sun_col * (0.28 + 0.85 * pow(max(dot(R, sun_dir), 0.0), 14.0)) + vec3<f32>(0.18, 0.54, 0.46) * sky_hemi) * carve_sheen * 0.52;
    var water_col = mix(body, refl * 0.92, fres) + sss + glitter + carve_rail_glint + sheen * (fres * 1.1 + 0.22);
    let core_tint = vec3<f32>(0.48, 0.62, 0.58) * (amb * 1.1 + sun_col * 0.32);
    water_col = mix(water_col, core_tint, deep_core * 0.46);

    // Clean coherent crest whitewater with distance-filtered mip LOD (zero shimmering stipple on distant curls!).
    let f_cluster = smoothstep(0.32, 0.72, sb_fbm2(vec2<f32>(in.uv_arc.x * 0.36, in.uv_arc.y * 1.8 - time_s * 0.08)));
    let rot_f = mat2x2<f32>(0.76, -0.65, 0.65, 0.76);
    let f_uv0 = vec2<f32>(in.uv_arc.x * 0.22, in.uv_arc.y * 2.4 - time_s * 0.06);
    let f_uv1 = (rot_f * f_uv0) * 2.2 + vec2<f32>(0.12, -time_s * 0.08);
    let foam_lod = clamp(log2(max(foot_m * 18.0, 1.0)), 0.0, 4.0);
    let fs0 = textureSampleLevel(foam_lut, rep_samp, f_uv0, foam_lod);
    let fs1 = textureSampleLevel(foam_lut, rep_samp, f_uv1, clamp(foam_lod + 0.8, 0.0, 4.0));
    let foam_body = clamp(fs0.b * 0.65 + fs1.b * 0.35, 0.0, 1.0);
    let crest_only = smoothstep(0.18, 0.55, a_foam);
    let foam_cov = clamp(smoothstep(0.36, 0.80, (crest_only + ifft_s.foam * 0.16 * smoothstep(0.45, 0.92, height_frac)) * (0.48 + 0.85 * foam_body) * (0.45 + 0.55 * f_cluster)), 0.0, 1.0);
    let fn_xy = ((fs0.rg - 0.5) * 0.7 + (fs1.rg - 0.5) * 0.4) * 2.6;
    let foam_n = normalize(N + t_along * fn_xy.x + t_arc * fn_xy.y);
    let f_wrap = clamp((dot(foam_n, sun_dir) + 0.55) / 1.55, 0.0, 1.0);
    let sand_churn_col = vec3<f32>(0.68, 0.50, 0.29) * (1.0 + 0.32 * hg);
    let foam_albedo = mix(
        mix(vec3<f32>(0.58, 0.68, 0.74), vec3<f32>(0.99, 0.97, 0.94), f_wrap),
        sand_churn_col,
        sed * smoothstep(0.42, 0.04, height_frac) * 0.78,
    );
    let foam_lit = foam_albedo * (amb * 0.62 + sky_hemi * 0.36 + sun_col * (0.18 + 0.48 * f_wrap));

    var col = mix(water_col, foam_lit, foam_cov);

    // Sparkling sunlit rider carve whitewater spray fan right on the barrel wall!
    let carve_lace = clamp(0.38 + 0.62 * max(fs0.a, fs1.a) + 0.32 * sb_noise2(wp.xz * 7.8 + wp.yy * 5.2), 0.0, 1.25);
    let carve_foam_cov = clamp(smoothstep(0.18, 0.88, carve_foam * carve_lace), 0.0, 0.94);
    let carve_spray_col = vec3<f32>(0.99, 0.98, 0.96) * (amb * 0.76 + sky_hemi * 0.46 + sun_col * (0.34 + 0.48 * hg + 0.28 * f_wrap));
    col = mix(col, carve_spray_col, carve_foam_cov);

    // Crisp backlit whitewater "lip teeth" streaks along the throwing crest edge (distance-antialiased).
    let teeth_aa = smoothstep(68.0, 16.0, dist_m);
    let lip_edge = smoothstep(0.78, 0.95, a_curl) * smoothstep(0.32, 0.78, height_frac) * teeth_aa;
    let teeth_freq = in.uv_arc.x * 2.85 + sb_fbm2(vec2<f32>(in.uv_arc.x * 0.45, time_s * 0.14)) * 3.6;
    let teeth_comb = pow(max(sin(teeth_freq) * 0.5 + 0.5, 0.0), 3.0)
        * smoothstep(0.28, 0.74, sb_noise2(vec2<f32>(in.uv_arc.x * 4.2, in.uv_arc.y * 16.0 - time_s * 1.4)));
    let teeth_streaks = sb_fbm2(vec2<f32>(in.uv_arc.x * 5.6, in.uv_arc.y * 22.0 - time_s * 2.1));
    let lip_teeth = clamp((teeth_comb * 0.78 + smoothstep(0.52, 0.86, teeth_streaks) * 0.55) * lip_edge, 0.0, 1.0);
    let teeth_lit = vec3<f32>(0.99, 0.98, 0.95) * (amb * 0.78 + sky_hemi * 0.45 + sun_col * (0.38 + 0.62 * hg + 0.24 * NoL));
    col = mix(col, teeth_lit, lip_teeth * 0.80);

    // Smoothly feather lower-ribbon pixels into the translucent golden-sand trough (zero dark base seam!).
    let base_blend = smoothstep(sea_y - 0.02, sea_y + 0.16, wp.y);
    let seam_deep = sea_trough * (amb * 0.85 + sky_hemi * 0.55 + sun_col * 0.18);
    let seam_refr = mix(seam_deep, bg_refr, base_trans);
    let flat_n = vec3<f32>(0.0, 1.0, 0.0);
    let flat_fres = sb_fresnel_water(clamp(dot(flat_n, V), 0.0, 1.0));
    let flat_r = reflect(-V, flat_n);
    let flat_refl = sb_sample_sky_lut(vec3<f32>(flat_r.x, max(flat_r.y, 0.012), flat_r.z), sky_lut, sky_samp);
    let seam_ocean_col = mix(seam_refr, flat_refl, flat_fres);
    col = mix(seam_ocean_col, col, base_blend);

    let final_col = sb_aerial_fog(col, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const CURTAIN_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv_c: vec4<f32>,
    @location(2) thick_h: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let i = vid % SB_CURTAIN_NV;
    let j = vid / SB_CURTAIN_NV;
    let fj = f32(j) / f32(SB_RIBBON_NALONG - 1u);
    let fv = f32(i) / f32(SB_CURTAIN_NV - 1u);
    let z = mix(-112.0, 92.0, fj);
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    var ws = sb_eval_wave_line(inst, z, time_s, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(inst) * 3.7, time_s * 0.04 + f32(inst) * 1.9));
    ws.height_m *= clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n), 0.48, 1.38);
    let ir = sb_irribarren_morph(ws.slope_tan, ws.height_m, 11.4);
    let tube_open = ws.pitched * clamp(0.32 + 0.76 * ir.y, 0.14, 1.04) * (1.0 - ws.spill * 0.55) * (1.0 - ws.collapse_c);
    let b_rad = 0.56 * ws.height_m;
    let a_rad = b_rad * mix(0.92, 1.32, clamp(ir.x * 0.85, 0.0, 1.0));
    let y_center = b_rad - 0.14;
    let sweep = mix(150.0, 270.0, clamp(ws.tj / max(ws.t_land, 0.1), 0.0, 1.0) * clamp(tube_open * (0.68 + 0.36 * ir.y), 0.0, 1.0));
    let phi_end = (270.0 - sweep) * (SB_PI / 180.0);
    let warp = sb_lip_warp(z, f32(inst), time_s);
    let tip_l = a_rad * cos(phi_end) * (1.0 - 0.35 * ws.collapse_c) + warp.x * 0.48;
    let tip_y = y_center + b_rad * sin(phi_end) + warp.y * 0.52;
    let drop_l = tip_l + fv * 0.42 * ws.height_m;
    let drop_y = max(tip_y * (1.0 - pow(fv, 1.45) * 0.72), 0.05);
    let p = vec3<f32>(ws.x_crest + ws.n_shore.x * drop_l, sea_y + drop_y, z + ws.n_shore.y * drop_l);
    var out: VsOut;
    out.world_pos = p;
    out.pos = u.view_proj * vec4<f32>(p, 1.0);
    out.uv_c = vec4<f32>(z, fv, ws.pitched * ws.active_ribbon * (1.0 - ws.collapse_c * 0.65), ws.sediment * u.jerlov_churn.w);
    out.thick_h = vec2<f32>(max(ws.thick_tip * (1.0 - fv * 0.55), 0.04), ws.height_m);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let v = in.uv_c.y;
    if (in.uv_c.z < 0.10 || v > 0.48) {
        discard;
    }
    let holes = smoothstep(0.38, 0.72, sb_fbm2(vec2<f32>(in.uv_c.x * 3.8, v * 5.2 - u.cam_time.w * 2.4)));
    let alpha = clamp(holes * in.uv_c.z * smoothstep(0.46, 0.05, v) * smoothstep(0.0, 0.10, v) * 0.34, 0.0, 0.34);
    let col = vec3<f32>(0.92, 0.96, 0.94) * (u.ambient_sea.xyz * 0.95 + u.sun_color_sss.xyz * 0.48);
    return vec4<f32>(col, alpha);
}
"#;

const CURTAIN_SCENE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;

@group(1) @binding(0) var waveline_lut: texture_2d<f32>;
@group(1) @binding(1) var sky_lut: texture_2d<f32>;
@group(1) @binding(2) var ifft_disp: texture_2d_array<f32>;
@group(1) @binding(3) var ifft_nf: texture_2d_array<f32>;
@group(1) @binding(4) var foam_lut: texture_2d<f32>;
@group(1) @binding(5) var rep_samp: sampler;
@group(1) @binding(6) var sky_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv_c: vec4<f32>,
    @location(2) thick_h: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let i = vid % SB_CURTAIN_NV;
    let j = vid / SB_CURTAIN_NV;
    let fj = f32(j) / f32(SB_RIBBON_NALONG - 1u);
    let fv = f32(i) / f32(SB_CURTAIN_NV - 1u);
    let z = mix(-112.0, 92.0, fj);
    let sea_y = u.ambient_sea.w;
    let ws = sb_load_waveline(waveline_lut, inst, z);

    let ir = sb_irribarren_morph(ws.slope_tan, ws.height_m, 11.4);
    let tube_open = ws.pitched * clamp(0.32 + 0.76 * ir.y, 0.14, 1.04) * (1.0 - ws.spill * 0.55) * (1.0 - ws.collapse_c);
    let b_rad = 0.56 * ws.height_m;
    let a_rad = b_rad * mix(0.92, 1.32, clamp(ir.x * 0.85, 0.0, 1.0));
    let y_center = b_rad - 0.14;
    let sweep = mix(150.0, 270.0, clamp(ws.tj / max(ws.t_land, 0.1), 0.0, 1.0) * clamp(tube_open * (0.68 + 0.36 * ir.y), 0.0, 1.0));
    let phi_end = (270.0 - sweep) * (SB_PI / 180.0);
    let lip_wob = ws.lip_warp_x * 0.50;
    let tip_l = a_rad * cos(phi_end) * (1.0 - 0.35 * ws.collapse_c) + lip_wob;
    let tip_y = y_center + b_rad * sin(phi_end) + ws.lip_warp_y * 0.54 + lip_wob * 0.30;
    // Thin ballistic tearing splash veil dropping strictly over v < 0.45 so the barrel mouth stays crisp and open!
    let drop_l = tip_l + fv * 0.44 * ws.height_m + sin(fv * 1.5) * 0.12 * ws.height_m;
    let drop_y = max(tip_y * (1.0 - pow(fv, 1.50) * 0.82), 0.04);
    let p = vec3<f32>(ws.x_crest + ws.n_shore.x * drop_l, sea_y + drop_y, z + ws.n_shore.y * drop_l);

    var out: VsOut;
    out.world_pos = p;
    out.pos = u.view_proj * vec4<f32>(p, 1.0);
    out.uv_c = vec4<f32>(z, fv, ws.pitched * ws.active_ribbon * (1.0 - ws.collapse_c * 0.65), ws.sediment * u.jerlov_churn.w);
    out.thick_h = vec2<f32>(max(ws.thick_tip * (1.0 - fv * 0.55), 0.04), ws.height_m);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let curtain_act = in.uv_c.z;
    let v = in.uv_c.y;
    let z = in.uv_c.x;
    let time_s = u.cam_time.w;
    let wp = in.world_pos;
    let dist_cam = length(u.cam_time.xyz - wp);
    let c_lod = clamp(log2(max(dist_cam * 0.16, 1.0)), 0.0, 4.0);
    // Smooth porous alpha-blended splash veil (zero hard discard steps or sharp double-contour rings!).
    let fs = textureSampleLevel(foam_lut, rep_samp, vec2<f32>(z * 0.42, v * 1.8 - time_s * 0.55), c_lod);
    let streak_lo = sb_fbm2(vec2<f32>(z * 1.9, v * 3.6 - time_s * 1.9));
    let streak_hi = sb_noise2(vec2<f32>(z * 4.8, v * 8.2 - time_s * 3.4));
    let dist_aa = smoothstep(85.0, 18.0, dist_cam);
    let streak_val = fs.b * 0.46 + fs.a * 0.24 + mix(streak_lo, streak_lo * 0.55 + streak_hi * 0.45, dist_aa) * 0.50;
    let v_norm = clamp(v / 0.50, 0.0, 1.0);
    let porous = smoothstep(mix(0.28, 0.56, v_norm), mix(0.78, 0.98, v_norm), streak_val);

    let act_fade = smoothstep(0.06, 0.30, curtain_act);
    let v_fade = smoothstep(0.50, 0.16, v) * smoothstep(0.0, 0.10, v);
    let near_fade = smoothstep(2.4, 6.0, dist_cam);
    let far_fade = smoothstep(135.0, 42.0, dist_cam);

    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - wp);
    let hg = sb_hg_phase(dot(-V, sun_dir), 0.62);
    let aqua = vec3<f32>(0.24, 0.58, 0.52) * (amb * 0.9 + sun_col * (0.40 + hg * 0.65));
    let white = vec3<f32>(0.98, 0.97, 0.94) * (amb * 0.95 + sun_col * (0.36 + hg * 0.62));
    let col = mix(aqua, white, smoothstep(0.04, 0.32, v));
    let alpha = clamp(porous * act_fade * v_fade * near_fade * far_fade * 0.26, 0.0, 0.26);
    return vec4<f32>(col, alpha);
}
"#;

const IMPACT_ROLLER_WGSL: &str = r#"
struct GpuBreakerSegment {
    crest_h: vec4<f32>,
    dir_meta: vec4<f32>,
    hydro_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> breaker_segs: array<GpuBreakerSegment>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) roller_meta: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let seg = breaker_segs[inst];
    let sub = vid / 6u;
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let q = quad[vid % 6u];
    let seed = seg.hydro_meta.w * 43.1 + f32(sub) * 1.91 + f32(inst) * 0.37;
    let r0 = sb_hash21(vec2<f32>(seed, 3.1));
    let r1 = sb_hash21(vec2<f32>(seed, 9.7));
    let wave_h = max(seg.crest_h.w, 0.35);
    let fwd = normalize(select(vec2<f32>(1.0, 0.0), seg.dir_meta.xy, length(seg.dir_meta.xy) > 1e-4));
    let side = vec2<f32>(-fwd.y, fwd.x);
    let band = sub / 3u;
    let layer = sub % 3u;
    let seg_w = max(seg.dir_meta.z, 1.5);
    let fwd_off = mix(1.06, 1.82, f32(band) / 2.0) * wave_h + (r0 - 0.5) * 0.22 * wave_h;
    let base = seg.crest_h.xz + fwd * fwd_off + side * (r1 - 0.5) * seg_w * 0.88;
    let cam_xz = vec2<f32>(u.cam_time.x - base.x, u.cam_time.z - base.y);
    let v_xz = normalize(select(vec2<f32>(1.0, 0.0), cam_xz, length(cam_xz) > 1e-4));
    let side_on = sqrt(max(1.0 - pow(dot(v_xz, side), 2.0), 0.0));
    let half_w = mix(clamp(wave_h * 0.46, 0.55, 0.92), clamp(max(seg_w * 0.94, wave_h * 0.88), 1.45, 2.75), side_on);
    let half_h = clamp(wave_h * mix(0.20, 0.34, f32(layer) / 2.0), 0.26, 0.56);
    let center = vec3<f32>(base.x, u.ambient_sea.w + half_h * mix(0.14, 0.42, f32(layer) / 2.0), base.y);
    let right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    let wp = center + right * (q.x * half_w) + up * (q.y * half_h);
    var out: VsOut;
    out.world_pos = wp;
    out.pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.quad_uv = q;
    out.roller_meta = vec4<f32>(seg.dir_meta.w, seg.hydro_meta.x, seed, half_h);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let q = in.quad_uv;
    let bp = vec2<f32>(in.world_pos.x * 0.72 + in.world_pos.z * 0.52, in.world_pos.y * 1.15 - u.cam_time.w * 0.42);
    let cauli = sb_fbm2(bp) * 0.68 + sb_noise2(bp * 2.3) * 0.36;
    let env_x = smoothstep(1.0, 0.38, abs(q.x));
    let arch = 1.0 - q.x * q.x * 0.34;
    let crest_h = (0.16 + 0.68 * cauli) * arch;
    let env_y = smoothstep(-1.0, -0.68, q.y) * smoothstep(crest_h + 0.22, crest_h - 0.14, q.y);
    let alpha_mask = smoothstep(0.18, 0.52, env_x * env_y * (0.64 + 0.58 * cauli));
    if (alpha_mask < 0.03) {
        discard;
    }
    let puff_n = normalize(vec3<f32>(q.x * 0.25, q.y * 0.65 + 0.55, 0.62));
    let wrap = clamp((dot(puff_n, u.sun_dt.xyz) + 0.45) / 1.45, 0.0, 1.0);
    let base = mix(vec3<f32>(0.32, 0.46, 0.60), vec3<f32>(1.02, 0.99, 0.95), wrap);
    let lit = base * (u.ambient_sea.xyz * 0.80 + u.sun_color_sss.xyz * (0.16 + 0.56 * wrap));
    return vec4<f32>(lit, clamp(alpha_mask * 0.92, 0.0, 0.94));
}
"#;

// Height-mapped puffy 3D cauliflower whitewater clusters using 512x512 Foam LUT + golden sand churn strictly at depth < 0.95 m!
const IMPACT_ROLLER_SCENE_WGSL: &str = r#"
struct GpuBreakerSegment {
    crest_h: vec4<f32>,
    dir_meta: vec4<f32>,
    hydro_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> breaker_segs: array<GpuBreakerSegment>;

@group(1) @binding(0) var waveline_lut: texture_2d<f32>;
@group(1) @binding(1) var sky_lut: texture_2d<f32>;
@group(1) @binding(2) var ifft_disp: texture_2d_array<f32>;
@group(1) @binding(3) var ifft_nf: texture_2d_array<f32>;
@group(1) @binding(4) var foam_lut: texture_2d<f32>;
@group(1) @binding(5) var rep_samp: sampler;
@group(1) @binding(6) var sky_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) roller_meta: vec4<f32>, // curl_phase, depth_m, seed, half_h
    @location(3) axis_meta: vec4<f32>,   // tangent_xz.xy, fwd_xz.xy
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let seg = breaker_segs[inst];
    let sub = vid / 6u; // 0..8: 3 staggered layers x 3 cross-shore bands
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let q = quad[vid % 6u];
    let band = sub / 3u;  // 0 = inner lip slam, 1 = main tumbling bore, 2 = leading horizontal bore skirt
    let layer = sub % 3u; // 3 staggered overlapping crest sheets per band
    let seed = seg.hydro_meta.w * 43.1 + f32(sub) * 1.91 + f32(inst) * 0.37;
    let r0 = sb_hash21(vec2<f32>(seed, 3.1));
    let r1 = sb_hash21(vec2<f32>(seed, 9.7));
    let r2 = sb_hash21(vec2<f32>(seed, 17.3));
    let wave_h = max(seg.crest_h.w, 0.35);
    let fwd = normalize(select(vec2<f32>(1.0, 0.0), seg.dir_meta.xy, length(seg.dir_meta.xy) > 1e-4));
    let side = vec2<f32>(-fwd.y, fwd.x);
    let seg_w = max(seg.dir_meta.z, 1.5);

    // Low, dense, tumbling whitewater bore with adaptive view-angle billboard alignment:
    // - Beach/hero views (`side_on ≈ 1`): wide ~2.7:1 crest sheets overlapping >= 65% into ONE unbroken bore!
    // - Down-the-line barrel views (`side_on ≈ 0`): compact soft billows with ZERO edge-on spikes or cards!
    let is_skirt = band == 2u;
    let fwd_off = select(
        mix(1.08, 1.38, f32(band)) * wave_h + (f32(layer) - 1.0) * 0.14 * wave_h + (r0 - 0.5) * 0.16 * wave_h,
        (1.56 + 0.22 * f32(layer) + (r0 - 0.5) * 0.16) * wave_h,
        is_skirt,
    );
    let side_jitter = (r1 - 0.5) * seg_w * 0.85 + (f32(layer) - 1.0) * seg_w * 0.26;
    let base = seg.crest_h.xz + fwd * fwd_off + side * side_jitter;

    let to_cam_xz = vec2<f32>(u.cam_time.x - base.x, u.cam_time.z - base.y);
    let v_xz = normalize(select(vec2<f32>(1.0, 0.0), to_cam_xz, length(to_cam_xz) > 1e-4));
    let side_on = sqrt(max(1.0 - pow(dot(v_xz, side), 2.0), 0.0));

    let wide_along = clamp(max(seg_w * mix(1.05, 1.36, r0), wave_h * mix(0.88, 1.24, r1)), 1.9, 3.3);
    let narrow_along = clamp(wave_h * mix(0.36, 0.58, r0), 0.55, 1.15);
    let along_span = mix(narrow_along, wide_along, side_on);
    let vert_span = select(
        clamp(wave_h * mix(0.20, 0.34, r2 * 0.65 + f32(layer) * 0.18), 0.26, 0.58),
        clamp(wave_h * mix(0.14, 0.24, r0), 0.18, 0.38),
        is_skirt,
    );
    let base_y = select(
        u.ambient_sea.w + vert_span * mix(0.14, 0.44, r2 * 0.55 + f32(layer) * 0.20),
        u.ambient_sea.w + vert_span * 0.14,
        is_skirt,
    );
    let center = vec3<f32>(base.x, base_y, base.y);
    let cam_right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let cam_up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    // Pure camera-aligned billboard axes keep every view silky smooth — zero edge-on card artifacts!
    let up_axis = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), cam_up, 0.35));
    let wp = center + cam_right * (q.x * along_span) + up_axis * (q.y * vert_span);

    var out: VsOut;
    out.world_pos = wp;
    out.pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.quad_uv = q;
    out.roller_meta = vec4<f32>(seg.dir_meta.w, seg.hydro_meta.x, seed, vert_span);
    out.axis_meta = vec4<f32>(side.x, side.y, fwd.x, fwd.y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let q = in.quad_uv;
    let wp = in.world_pos;
    let time_s = u.cam_time.w;
    let dist_cam = length(u.cam_time.xyz - wp);
    // Isotropic world-space boiling foam billows (no vertical streak striations!).
    let along_coord = dot(wp.xz, in.axis_meta.xy);
    let cross_coord = dot(wp.xz, in.axis_meta.zw);
    let bp = vec2<f32>(along_coord * 0.78 + cross_coord * 0.35, wp.y * 1.18 - time_s * 0.36);
    let f_lod = clamp(log2(max(dist_cam * 0.22, 1.0)), 0.0, 4.0);
    let fs = textureSampleLevel(foam_lut, rep_samp, vec2<f32>(along_coord * 0.20, cross_coord * 0.24 - time_s * 0.05), f_lod);
    let s_off = vec2<f32>(in.roller_meta.z * 0.09, 0.0);
    let puff_lo = sb_fbm2(bp + s_off);
    let puff_hi = sb_fbm2(bp * 2.25 + vec2<f32>(3.7, -1.9) - s_off * 0.5);
    let dx_p = sb_fbm2(bp + vec2<f32>(0.11, 0.0) + s_off) - puff_lo;
    let dy_p = sb_fbm2(bp + vec2<f32>(0.0, 0.11) + s_off) - puff_lo;

    // Soft organic arched bore profile — noisy bottom edge melts seamlessly into water & caustics!
    let env_x = smoothstep(1.0, 0.34, abs(q.x));
    let arch = 1.0 - q.x * q.x * 0.30;
    let bot_edge = -0.96 + puff_lo * 0.36 + (puff_hi - 0.5) * 0.16;
    let crest_profile = (0.14 + 0.68 * puff_lo + 0.32 * puff_hi + (fs.b - 0.45) * 0.26) * arch;
    let env_y = smoothstep(bot_edge, bot_edge + 0.48, q.y) * smoothstep(crest_profile + 0.24, crest_profile - 0.18, q.y);
    let body_density = env_x * env_y * (0.64 + 0.56 * puff_lo + 0.22 * fs.b);
    let alpha_mask = smoothstep(0.16, 0.52, body_density);
    if (alpha_mask < 0.03) {
        discard;
    }

    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - wp);
    let back_sss = pow(max(dot(-V, sun_dir), 0.0), 2.8);

    // Sculpted churning 3D billows: cool blue-slate underside shadows + crisp sunlit ivory crests!
    let bore_fwd = vec3<f32>(in.axis_meta.z, 0.0, in.axis_meta.w);
    let bore_side = vec3<f32>(in.axis_meta.x, 0.0, in.axis_meta.y);
    let puff_n = normalize(
        bore_fwd * (0.48 + (puff_hi - 0.5) * 0.42)
        + vec3<f32>(0.0, clamp(q.y * 1.05 + 0.54, -0.20, 1.25) - dy_p * 4.6, 0.0)
        + bore_side * (-dx_p * 4.6)
    );
    let sun_lift = normalize(vec3<f32>(sun_dir.x, max(sun_dir.y, 0.32), sun_dir.z * 0.65 + 0.35));
    let wrap = clamp((dot(puff_n, sun_lift) + 0.38) / 1.38, 0.0, 1.0);
    let crest_lit = smoothstep(-0.42, 0.58, q.y + (puff_hi - 0.5) * 0.42);

    let depth_m = in.roller_meta.y;
    let shallow_sand = sb_sstep(0.85, 0.20, depth_m) * u.jerlov_churn.w * smoothstep(0.20, -0.72, q.y);
    let cool_underside = vec3<f32>(0.30, 0.44, 0.58);
    let warm_ivory = vec3<f32>(1.04, 1.00, 0.95);
    let sand_churn = vec3<f32>(0.68, 0.50, 0.28);
    let shade_t = clamp(0.10 + 0.90 * wrap * (0.46 + 0.54 * crest_lit) * (0.64 + 0.36 * puff_hi), 0.0, 1.0);
    let pure_col = mix(cool_underside, warm_ivory, shade_t);
    let base_col = mix(pure_col, sand_churn, shallow_sand * 0.78);
    let sky_hemi = sb_sample_sky_lut(puff_n, sky_lut, sky_samp);
    let lit = base_col * (amb * 0.44 + sky_hemi * 0.32 + sun_col * (0.10 + 0.62 * shade_t + back_sss * 0.30 * crest_lit));

    let vp_size = u.viewport_planes.xy;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let water_fade = smoothstep(u.ambient_sea.w - 0.04, u.ambient_sea.w + 0.12, wp.y);
    let soft_water = smoothstep(0.0, max(in.roller_meta.w * 0.55, 0.20), scene_dist - dist_cam + 0.12) * water_fade;
    // Keep foreground barrel mouth & cutback lens 100% crisp and unobstructed!
    let near_fade = smoothstep(3.4, 7.2, dist_cam);
    let alpha = clamp(alpha_mask * soft_water * near_fade * smoothstep(0.10, 0.32, in.roller_meta.x) * 0.90, 0.0, 0.90);
    return vec4<f32>(lit, alpha);
}
"#;

const SPINDRIFT_RENDER_WGSL: &str = r#"
struct GpuSpindriftSplat {
    origin_birth: vec4<f32>,
    vel_life: vec4<f32>,
    shape_kind: vec4<f32>,
    opt_meta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var<storage, read> splats: array<GpuSpindriftSplat>;
@group(0) @binding(2) var refract_depth_tex: texture_depth_2d;
@group(0) @binding(3) var bathy_tex: texture_2d<f32>;
@group(0) @binding(4) var lin_samp: sampler;

struct SplatOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) splat_meta: vec4<f32>,
};

@vertex
fn vs_splat(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> SplatOut {
    let sp = splats[inst];
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let q = quad[vid];
    let time_s = u.cam_time.w;
    let life = sp.vel_life.w;
    let age = time_s - sp.origin_birth.w;
    var out: SplatOut;
    if (life <= 0.01 || age < 0.0 || age > life) {
        out.pos = vec4<f32>(-2.0, -2.0, -2.0, 1.0);
        out.quad_uv = q;
        out.world_pos = vec3<f32>(0.0);
        out.splat_meta = vec4<f32>(0.0);
        return out;
    }

    let g = sp.opt_meta.y;
    let life_f = clamp(1.0 - age / life, 0.0, 1.0);
    let center = sp.origin_birth.xyz + sp.vel_life.xyz * age + vec3<f32>(0.0, -0.5 * g * age * age, 0.0);
    let vel = sp.vel_life.xyz + vec3<f32>(0.0, -g * age, 0.0);

    let v_view = (u.view * vec4<f32>(vel, 0.0)).xy;
    let spd = length(v_view);
    let dir2 = select(vec2<f32>(1.0, 0.0), v_view / spd, spd > 0.05);
    let perp2 = vec2<f32>(-dir2.y, dir2.x);

    let size = sp.shape_kind.x * 0.56 * (1.0 + age * sp.shape_kind.z * 0.65);
    let stretch = 1.0 + spd * 0.08 * sp.shape_kind.y;
    let right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    let off2 = dir2 * (q.x * size * stretch) + perp2 * (q.y * size);
    let wp = center + right * off2.x + up * off2.y;

    let fade_in = smoothstep(0.0, 0.06, age);
    let near_cam = smoothstep(size * 0.8, size * 4.0 + 1.8, length(u.cam_time.xyz - center));
    out.pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.quad_uv = q;
    out.world_pos = wp;
    out.splat_meta = vec4<f32>(sp.opt_meta.x * life_f * life_f * fade_in * near_cam, sp.shape_kind.w, sp.opt_meta.z, size);
    return out;
}

@fragment
fn fs_splat(in: SplatOut) -> @location(0) vec4<f32> {
    let base_a = in.splat_meta.x;
    if (base_a <= 0.005) {
        discard;
    }
    let kind_drop = smoothstep(0.5, 1.5, in.splat_meta.y) - smoothstep(1.5, 2.5, in.splat_meta.y);
    let kind_foam = smoothstep(1.5, 2.5, in.splat_meta.y);
    let gauss = exp(-dot(in.quad_uv, in.quad_uv) * mix(4.2, 9.5, kind_drop));
    if (gauss < 0.02) {
        discard;
    }

    let wp = in.world_pos;
    let vp_size = u.viewport_planes.xy;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let my_dist = length(u.cam_time.xyz - wp);
    let soft = smoothstep(0.0, max(in.splat_meta.w * 0.8, 0.25), scene_dist - my_dist + 0.15);

    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let to_cam = normalize(u.cam_time.xyz - wp);
    let fwd = max(dot(-to_cam, sun_dir), 0.0);
    let phase = clamp(pow(fwd, 4.8) * 1.45 + pow(fwd, 1.5) * 0.38 + 0.32, 0.24, 1.65);
    let q = in.quad_uv;
    let puff = sb_fbm2(q * 2.5 + vec2<f32>(wp.z * 0.7, wp.x * 0.5));
    let shape_a = mix(gauss, gauss * smoothstep(0.24, 0.62, puff), kind_foam);
    let mist_tint = vec3<f32>(0.94, 0.96, 0.93);
    let sed_tint = vec3<f32>(0.68, 0.50, 0.29);
    let base = mix(mix(mist_tint, vec3<f32>(0.99, 0.98, 0.96), max(kind_foam, kind_drop)), sed_tint, in.splat_meta.z * mix(0.2, 0.8, kind_foam));
    let lit = base * (amb * 0.92 + sun_col * phase * mix(0.42, 0.92, kind_drop));
    let alpha_mul = mix(mix(0.18, 0.96, kind_drop), 0.72, kind_foam);
    let alpha_cap = mix(mix(0.28, 0.98, kind_drop), 0.82, kind_foam);
    let water_fade = smoothstep(u.ambient_sea.w - 0.04, u.ambient_sea.w + 0.14, wp.y);
    let r_soft = smoothstep(1.0, 0.32, dot(q, q));
    return vec4<f32>(lit, clamp(shape_a * r_soft * base_a * soft * water_fade * alpha_mul, 0.0, alpha_cap));
}

struct SheetOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv_s: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) seed_act: vec2<f32>,
};

@vertex
fn vs_sheet(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> SheetOut {
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = quad[vid];
    let fi = f32(inst);
    let line_idx = select(0u, 1u, (inst & 3u) == 3u);
    let z = mix(-54.0, 38.0, fract(fi * 0.6180339));
    let sea_y = u.ambient_sea.w;
    let ws = sb_eval_wave_line(line_idx, z, u.cam_time.w, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);

    let wind_dir = normalize(select(vec2<f32>(-1.0, 0.15), u.wind_grid.xy, length(u.wind_grid.xy) > 0.1));
    let side = vec2<f32>(-wind_dir.y, wind_dir.x);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(line_idx) * 3.7, u.cam_time.w * 0.04 + f32(line_idx) * 1.9));
    let peak_gate = smoothstep(0.42, 0.80, peak_n);
    let fan_w = (0.30 + uv.y * 1.05) * ws.height_m;
    let reach = uv.y * (1.25 + 1.05 * ws.stand) * ws.height_m;
    let base = vec3<f32>(ws.x_crest - ws.n_shore.x * (0.34 * ws.height_m + 0.30), sea_y + ws.height_m * 1.02, z - ws.n_shore.y * (0.34 * ws.height_m + 0.30));
    let arc_y = sin(uv.y * 2.4) * 0.56 * ws.height_m;
    let wp = base + vec3<f32>(wind_dir.x * reach + side.x * (uv.x - 0.5) * fan_w, arc_y, wind_dir.y * reach + side.y * (uv.x - 0.5) * fan_w);

    var out: SheetOut;
    out.uv_s = uv;
    out.world_pos = wp;
    out.pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.seed_act = vec2<f32>(fi * 3.7, ws.active_ribbon * ws.stand * peak_gate);
    return out;
}

@fragment
fn fs_sheet(in: SheetOut) -> @location(0) vec4<f32> {
    let act = in.seed_act.y;
    if (act < 0.20) {
        discard;
    }
    let uv = in.uv_s;
    let tear = sb_fbm2(vec2<f32>(uv.x * 7.5 + in.seed_act.x, uv.y * 4.5 - u.cam_time.w * 2.2));
    let sil = smoothstep(0.05, 0.28, (1.0 - abs(uv.x * 2.0 - 1.0)) - (tear - 0.4) * 0.28);
    let emerge = smoothstep(0.0, 0.14, uv.y) * (1.0 - smoothstep(0.55 + tear * 0.25, 1.0, uv.y));
    let holes = smoothstep(0.24 + uv.y * 0.34, 0.48 + uv.y * 0.34, tear);
    let alpha = clamp(sil * emerge * holes * act * 0.48, 0.0, 0.56);
    if (alpha < 0.02) {
        discard;
    }
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - in.world_pos);
    let fwd = max(dot(-V, sun_dir), 0.0);
    let col = vec3<f32>(0.94, 0.96, 0.93) * (amb * 0.78 + sun_col * (0.28 + pow(fwd, 3.8) * 1.15));
    return vec4<f32>(col, alpha * 0.36);
}
"#;

const BLOOM_WGSL: &str = r#"
struct BloomParams {
    inv_hdr_size: vec2<f32>,
    threshold: f32,
    knee: f32,
    dir_x: f32,
    dir_y: f32,
    bloom_gain: f32,
    exposure: f32,
};

@group(0) @binding(0) var<uniform> bp: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn bloom_prefilter(c: vec3<f32>) -> vec3<f32> {
    if (bp.threshold <= 0.0) {
        return max(c, vec3<f32>(0.0));
    }
    let cc = max(c, vec3<f32>(0.0));
    let luma = dot(cc, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = clamp(luma - bp.threshold + bp.knee, 0.0, 2.0 * bp.knee);
    let contrib = max(luma - bp.threshold, (soft * soft) / max(4.0 * bp.knee, 1e-5)) / max(luma, 1e-4);
    let out_c = cc * max(contrib, 0.0);
    // Karis weight suppresses single-pixel sun glitter fireflies!
    return out_c / (1.0 + dot(out_c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let step_uv = vec2<f32>(bp.dir_x, bp.dir_y) * bp.inv_hdr_size * select(1.6, 2.2, bp.threshold > 0.0);
    var weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var acc = bloom_prefilter(textureSampleLevel(src_tex, lin_samp, in.uv, 0.0).rgb) * weights[0];
    for (var i = 1; i < 5; i = i + 1) {
        let off = step_uv * f32(i);
        acc += bloom_prefilter(textureSampleLevel(src_tex, lin_samp, clamp(in.uv + off, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb) * weights[i];
        acc += bloom_prefilter(textureSampleLevel(src_tex, lin_samp, clamp(in.uv - off, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb) * weights[i];
    }
    return vec4<f32>(acc, 1.0);
}
"#;

// AgX Filmic + Karis-RCAS 5-Tap + Quarter-Res Bloom (exact port from fluid_flux_v2.rs!).
const TONEMAP_WGSL: &str = r#"
struct TonemapParams {
    bloom_gain: f32,
    exposure: f32,
    vibrance: f32,
    bloom_enabled: f32,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var<uniform> tp: TonemapParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn agx_default_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_tonemap(val: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let c = max(val, vec3<f32>(1e-6));
    var v = agx_mat * c;
    v = clamp((log2(max(v, vec3<f32>(1e-6))) + 12.47393) / (4.026069 + 12.47393), vec3<f32>(0.0), vec3<f32>(1.0));
    v = agx_default_contrast(v);
    v = max(agx_mat_inv * v, vec3<f32>(0.0));
    // AgX Punchy Look (no extra pow(1/2.2)!): mild toe for rich ocean/sand blacks + crisp vibrance!
    v = pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.24));
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = mix(vec3<f32>(luma), v, tp.vibrance);
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn rcas_luma(c: vec3<f32>) -> f32 {
    return max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
}

fn rcas_compress(c: vec3<f32>) -> vec3<f32> {
    return max(c, vec3<f32>(0.0)) / (1.0 + rcas_luma(c));
}

fn rcas_decompress(ck: vec3<f32>) -> vec3<f32> {
    let l = min(rcas_luma(ck), 0.995);
    return max(ck, vec3<f32>(0.0)) / max(1.0 - l, 0.005);
}

fn ffx_rcas_hdr(p: vec2<i32>, max_p: vec2<i32>) -> vec3<f32> {
    let e = rcas_compress(textureLoad(hdr_tex, p, 0).rgb);
    let b = rcas_compress(textureLoad(hdr_tex, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), max_p), 0).rgb);
    let h = rcas_compress(textureLoad(hdr_tex, clamp(p + vec2<i32>(0, -1), vec2<i32>(0), max_p), 0).rgb);
    let f = rcas_compress(textureLoad(hdr_tex, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), max_p), 0).rgb);
    let d = rcas_compress(textureLoad(hdr_tex, clamp(p + vec2<i32>(-1, 0), vec2<i32>(0), max_p), 0).rgb);

    let bL = rcas_luma(b);
    let dL = rcas_luma(d);
    let eL = rcas_luma(e);
    let fL = rcas_luma(f);
    let hL = rcas_luma(h);

    let mn4L = min(min(bL, dL), min(fL, hL));
    let mx4L = max(max(bL, dL), max(fL, hL));
    let hit_min = min(mn4L, eL) / max(4.0 * mx4L, 1e-5);
    let hit_max = (1.0 - max(mx4L, eL)) / min(4.0 * mn4L - 4.0, -1e-5);
    let lobe = max(-hit_min, hit_max);
    let rcas_sharpness = 0.45;
    let rcas_limit = 0.18;
    let w = max(-rcas_limit, min(lobe, 0.0)) * rcas_sharpness;
    let out_k = (w * (b + d + f + h) + e) / (4.0 * w + 1.0);
    return rcas_decompress(out_k);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dim_i = vec2<i32>(textureDimensions(hdr_tex, 0));
    let max_p = max(dim_i - vec2<i32>(1), vec2<i32>(0));
    let p_hdr = clamp(vec2<i32>(in.uv * vec2<f32>(dim_i)), vec2<i32>(0), max_p);
    var c = ffx_rcas_hdr(p_hdr, max_p);
    let bloom = textureSampleLevel(bloom_tex, lin_samp, in.uv, 0.0).rgb;
    c += bloom * (tp.bloom_gain * tp.bloom_enabled);
    let mapped = agx_tonemap(c * tp.exposure);
    return vec4<f32>(mapped, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_struct_sizes_and_alignment_match_contracts() {
        assert_eq!(std::mem::size_of::<GpuBreakerSegment>(), 48);
        assert_eq!(std::mem::size_of::<ShorebreakLipSegment>(), 48);
        assert_eq!(std::mem::size_of::<GpuSpindriftSplat>(), 64);
        assert_eq!(std::mem::size_of::<WaterImpactSlot>(), 32);
        assert_eq!(WAVE_RESPONSE_CARDS.len(), 10);
    }

    #[test]
    fn curved_cove_eikonal_shoaling_and_snell_compression() {
        let cfg = ShorebreakConfig::curved_emerald_cove();
        let field = ShorebreakField::new_cpu(cfg.clone());
        let off = field.sample_bathymetry(-65.0, 0.0).expect("offshore in domain");
        let mid = field.sample_bathymetry(-10.0, 0.0).expect("mid bar in domain");
        let dry = field.sample_bathymetry(45.0, 0.0).expect("dry beach in domain");
        assert!(off.depth_m > mid.depth_m, "offshore should be deeper than inner bar");
        assert_eq!(dry.depth_m, 0.0);
        assert!(dry.shore_distance_m < 0.0);
        assert!(off.arrival_phi_s < mid.arrival_phi_s, "wavefront must propagate shoreward");

        // Verify shoaling compression: line spacing near shore < spacing offshore.
        let c0 = field.wave_line_crest_xz(0, 0.0, 0.0);
        let c1 = field.wave_line_crest_xz(1, 0.0, 0.0);
        let c2 = field.wave_line_crest_xz(2, 0.0, 0.0);
        let c3 = field.wave_line_crest_xz(3, 0.0, 0.0);
        let gap_inner = (c1[0] - c2[0]).abs();
        let gap_outer = (c2[0] - c3[0]).abs();
        assert!(c0[0] > c1[0] && c1[0] > c2[0] && c2[0] > c3[0]);
        assert!(
            gap_inner < gap_outer,
            "shoaling must compress wave spacing nearshore: inner={gap_inner}, outer={gap_outer}"
        );
    }

    #[test]
    fn custom_from_height_fn_and_sample_water_at_contract() {
        let mut cfg = ShorebreakConfig::curved_emerald_cove();
        cfg.grid_dim = 64;
        // Simple linear beach plane: sea x < 0, land x >= 0.
        let field = ShorebreakField::from_height_fn_cpu(cfg, |x, _z| x * 0.1);
        assert!(field.sample_water_at(999.0, 0.0, 0.0, 99.0).is_none());
        assert!(field.sample_water_at(60.0, 0.0, 0.0, 6.0).is_none(), "high dry beach must return None");
        let wet = field
            .sample_water_at(-20.0, 0.0, 0.0, -2.0)
            .expect("submerged point must return Some");
        assert!(wet.depth > 0.5);
        assert!((0.0..=1.0).contains(&wet.wetness));
        assert!((0.0..=1.0).contains(&wet.foam));
    }

    #[test]
    fn tube_query_detects_air_pocket_and_downward_roof_normal() {
        let cfg = ShorebreakConfig::curved_emerald_cove();
        let field = ShorebreakField::new_cpu(cfg.clone());
        let z = 6.0;
        let ws = eval_wave_line_cpu(0, z, 0.0, &cfg);
        assert!(ws.pitched, "hero shorebreak line 0 should be pitching over inner bar (u={}, age={})", ws.u_crest_m, ws.peel_age_s);
        let probe_x = ws.x_crest + ws.n_shore_xz[0] * (ws.land_l * 0.45);
        let q = field.query_shorebreak_tube([probe_x, z], 0.95, 0.0);
        assert!(q.cover > 0.05, "expected sky cover under pitching lip, got {}", q.cover);
        assert!(q.ceiling_y < 90.0 && q.ceiling_y > q.floor_y);
        assert!(q.is_inside_air_pocket, "probe should sit inside hollow barrel air pocket");
        assert!(q.lip_thickness > 0.0);

        // Probe right below the overhanging lip ceiling -> normal points downward!
        let roof_probe = field.query_shorebreak_tube([probe_x, z], q.ceiling_y - 0.05, 0.0);
        assert!(
            roof_probe.normal[1] < 0.0,
            "inner barrel roof normal must point downward, got {:?}",
            roof_probe.normal
        );
        assert!(matches!(
            roof_probe.wave_zone,
            WaveZone::Ceiling | WaveZone::Lip | WaveZone::Curtain
        ));
    }

    #[test]
    fn headless_gpu_shorebreak_smoke_renders_hero_and_anatomy() {
        let hw = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (hw.device(), hw.queue()) else {
            eprintln!("Skipping GPU shorebreak smoke test: no wgpu adapter");
            return;
        };
        let mut cfg = ShorebreakConfig::curved_emerald_cove();
        cfg.grid_dim = 128;
        cfg.spindrift_capacity = 2048;
        let mut renderer =
            ShorebreakSceneRenderer::new(device, queue, cfg).expect("shorebreak renderer init");
        renderer.field_mut().set_water_impact(
            0,
            WaterImpactSlot {
                pos_radius_strength: [0.0, 2.0, 1.8, 0.8],
                vel_foam_age: [2.0, 0.5, 0.9, 0.4],
            },
        );

        let dump_dir = std::env::var("NEPTUNE_DUMP_SHOREBREAK").ok();
        let (w, h) = if dump_dir.is_some() { (960u32, 540u32) } else { (320u32, 180u32) };
        let hero_cam = ShorebreakCamera::hero_cove(w as f32 / h as f32, 0.0);
        let hero_px = renderer
            .render_to_rgba8_blocking(device, queue, w, h, &hero_cam, true)
            .expect("hero render");
        assert_eq!(hero_px.len(), (w * h * 4) as usize);
        assert!(renderer.allocated_vram_bytes() > 500_000);

        let anatomy_cam = ShorebreakCamera::barrel_anatomy(w as f32 / h as f32, 0.0);
        let anatomy_px = renderer
            .render_to_rgba8_blocking(device, queue, w, h, &anatomy_cam, false)
            .expect("anatomy render");
        assert_eq!(anatomy_px.len(), (w * h * 4) as usize);

        if let Some(dir) = dump_dir {
            let write_ppm = |name: &str, px: &[u8]| {
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                for c in px.chunks_exact(4) {
                    out.extend_from_slice(&c[..3]);
                }
                let _ = std::fs::write(format!("{dir}/{name}.ppm"), out);
            };
            write_ppm("hero_cove", &hero_px);
            write_ppm("barrel_anatomy", &anatomy_px);
        }

        // Verify non-blank luminance variance across both frames.
        let luma_stats = |px: &[u8]| -> (f32, f32) {
            let mut sum = 0.0_f64;
            let mut sum2 = 0.0_f64;
            let count = (px.len() / 4) as f64;
            for c in px.chunks_exact(4) {
                let l = 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
                sum += l;
                sum2 += l * l;
            }
            let mean = sum / count;
            let var = (sum2 / count - mean * mean).max(0.0);
            (mean as f32, var.sqrt() as f32)
        };
        let (h_mean, h_std) = luma_stats(&hero_px);
        let (a_mean, a_std) = luma_stats(&anatomy_px);
        assert!(h_mean > 15.0 && h_std > 12.0, "hero frame looks flat/blank: mean={h_mean}, std={h_std}");
        assert!(a_mean > 15.0 && a_std > 12.0, "anatomy frame looks flat/blank: mean={a_mean}, std={a_std}");
    }

    #[test]
    fn irribarren_classifier_separates_spilling_plunging_and_surging_breakers() {
        // Gentle beach slope: xi = 0.03 / sqrt(2.0 / 200.0) = 0.30 -> Spilling
        let spilling = classify_irribarren_breaker(0.03, 2.0, 200.0);
        assert_eq!(spilling.kind, BreakerTypeKind::Spilling);
        assert!(spilling.xi < 0.5, "expected xi < 0.5, got {}", spilling.xi);
        assert!(
            (0.35..=0.55).contains(&spilling.lip_overhang_scale),
            "spilling lip_overhang_scale out of range: {}",
            spilling.lip_overhang_scale
        );
        assert!(
            (0.75..=1.0).contains(&spilling.foam_apron_ratio),
            "spilling foam_apron_ratio out of range: {}",
            spilling.foam_apron_ratio
        );
        assert!(spilling.tube_hollowness < 0.25);

        // Reef / steep sandbar: xi = 0.17 / sqrt(2.0 / 200.0) = 1.70 -> peak hollow Plunging
        let plunging = classify_irribarren_breaker(0.17, 2.0, 200.0);
        assert_eq!(plunging.kind, BreakerTypeKind::Plunging);
        assert!((0.5..3.3).contains(&plunging.xi));
        assert!(
            (0.85..=1.25).contains(&plunging.lip_overhang_scale),
            "plunging peak lip_overhang_scale out of range: {}",
            plunging.lip_overhang_scale
        );
        assert!(
            plunging.tube_hollowness > 0.80,
            "plunging peak should have high tube hollowness, got {}",
            plunging.tube_hollowness
        );
        assert!(plunging.foam_apron_ratio < spilling.foam_apron_ratio);

        // Steep shoreface: xi = 0.42 / sqrt(2.0 / 200.0) = 4.20 -> Surging
        let surging = classify_irribarren_breaker(0.42, 2.0, 200.0);
        assert_eq!(surging.kind, BreakerTypeKind::Surging);
        assert!(surging.xi >= 3.3, "expected xi >= 3.3, got {}", surging.xi);
        assert!(
            (0.15..=0.35).contains(&surging.lip_overhang_scale),
            "surging lip_overhang_scale out of range: {}",
            surging.lip_overhang_scale
        );
        assert!(surging.tube_hollowness < 0.15);
    }

    #[test]
    fn ocean_swell_coupling_maps_calm_and_storm_jonswap_into_shorebreak() {
        let calm_ocean = IfftOceanConfig {
            wind_speed_mps: 5.0,
            wind_dir_rad: 0.12,
            fetch_km: 40.0,
            swell_factor: 0.10,
            jonswap_gamma: 2.0,
            ..IfftOceanConfig::default()
        };
        let storm_ocean = IfftOceanConfig {
            wind_speed_mps: 24.0,
            wind_dir_rad: 0.35,
            fetch_km: 280.0,
            swell_factor: 0.75,
            jonswap_gamma: 4.2,
            ..IfftOceanConfig::default()
        };

        let calm = ShorebreakSwellCoupling::from_ocean_config(&calm_ocean);
        let storm = ShorebreakSwellCoupling::from_ocean_config(&storm_ocean);

        // Verify linear deep-water dispersion L_0 = g * T_p^2 / (2*pi) and unit direction.
        let expected_calm_l0 = SHOREBREAK_GRAVITY * calm.peak_period_s * calm.peak_period_s / (2.0 * PI);
        let expected_storm_l0 = SHOREBREAK_GRAVITY * storm.peak_period_s * storm.peak_period_s / (2.0 * PI);
        assert!((calm.deep_wavelength_m - expected_calm_l0).abs() < 1e-2);
        assert!((storm.deep_wavelength_m - expected_storm_l0).abs() < 1e-2);
        assert!((calm.swell_dir_xz[0].hypot(calm.swell_dir_xz[1]) - 1.0).abs() < 1e-4);
        assert!((storm.swell_dir_xz[0].hypot(storm.swell_dir_xz[1]) - 1.0).abs() < 1e-4);
        assert!(storm.significant_height_m > calm.significant_height_m * 2.5);
        assert!(storm.peak_period_s > calm.peak_period_s * 1.5);
        assert!(calm.steepness_h0_l0 > 0.0 && storm.steepness_h0_l0 > 0.0);

        let mut field = ShorebreakField::new_cpu(ShorebreakConfig::curved_emerald_cove());
        let applied_calm = field.apply_ocean_swell(&calm_ocean);
        assert_eq!(field.last_swell_coupling(), applied_calm);
        let calm_period = field.config().wave_line_period_s;
        let calm_h = field.config().wave_trains[0].height_m;
        let calm_wind = field.config().offshore_wind_xz[0].hypot(field.config().offshore_wind_xz[1]);

        let applied_storm = field.apply_ocean_swell(&storm_ocean);
        assert_eq!(field.last_swell_coupling(), applied_storm);
        let storm_period = field.config().wave_line_period_s;
        let storm_h = field.config().wave_trains[0].height_m;
        let storm_wind = field.config().offshore_wind_xz[0].hypot(field.config().offshore_wind_xz[1]);

        assert!(storm_period > calm_period, "storm period ({storm_period}) must exceed calm ({calm_period})");
        assert!(storm_h > calm_h, "storm wave height ({storm_h}) must exceed calm ({calm_h})");
        assert!(storm_wind > calm_wind, "storm offshore wind ({storm_wind}) must exceed calm ({calm_wind})");
    }

    #[test]
    fn rider_carve_injection_populates_rotating_impact_slots() {
        let mut field = ShorebreakField::new_cpu(ShorebreakConfig::curved_emerald_cove());
        let mut written_slots = Vec::new();
        for i in 0..10 {
            let slot = field.inject_rider_carve(
                [3.0 + (i as f32) * 0.4, 8.0 - (i as f32) * 1.6],
                [-1.5, -7.5],
                0.35 + (i as f32) * 0.06,
                0.8 + (i as f32) * 0.1,
            );
            written_slots.push(slot);
        }
        assert_eq!(written_slots, vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1]);

        let impacts = field.water_impacts();
        for (idx, sl) in impacts.iter().enumerate() {
            assert!(sl.pos_radius_strength[2] >= 0.45, "slot {idx} radius should be positive");
            assert!(sl.pos_radius_strength[3] > 0.25, "slot {idx} strength should be active");
            assert!(sl.vel_foam_age[2] > 0.5, "slot {idx} foam_boost should be active");
            assert!((sl.vel_foam_age[1] - (-7.5)).abs() < 1e-4);
        }
        // Slot 0 and 1 were overwritten on iterations 8 and 9 with higher spray_intensity & rail angle.
        assert!(
            impacts[1].vel_foam_age[2] > impacts[2].vel_foam_age[2],
            "newer higher-rail carve in slot 1 should produce stronger foam boost than older slot 2"
        );
    }

    #[test]
    fn shorebreak_cpu_parity_and_perf() {
        let cfg = ShorebreakConfig::curved_emerald_cove();
        let mut init_times = Vec::with_capacity(5);
        let mut tube_times = Vec::with_capacity(5);
        let mut water_times = Vec::with_capacity(5);
        let mut crest_times = Vec::with_capacity(5);

        let mut field = ShorebreakField::new_cpu(cfg.clone());
        let mut tube_sum = 0.0_f64;
        let mut water_sum = 0.0_f64;
        let mut crest_sum = 0.0_f64;

        for run in 0..6 {
            let t0 = std::time::Instant::now();
            field = ShorebreakField::new_cpu(cfg.clone());
            let init_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            tube_sum = 0.0;
            for i in 0..10_000usize {
                let wx = -65.0 + (i as f32 * 0.71) % 95.0;
                let wz = -70.0 + (i as f32 * 1.13) % 130.0;
                let y = -0.2 + (i as f32 * 0.17) % 3.2;
                let ts = (i as f32 * 0.031) % 12.0;
                let q = field.query_shorebreak_tube([wx, wz], y, ts);
                tube_sum += f64::from(q.floor_y)
                    + f64::from(q.ceiling_y.min(99.0))
                    + f64::from(q.normal[0] + q.normal[1] + q.normal[2])
                    + f64::from(q.cover)
                    + f64::from(q.depth_m);
            }
            let tube_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            water_sum = 0.0;
            for i in 0..10_000usize {
                let wx = -65.0 + (i as f32 * 0.67) % 110.0;
                let wz = -70.0 + (i as f32 * 0.97) % 130.0;
                let ts = (i as f32 * 0.029) % 12.0;
                let bed = -2.5 + (i as f32 * 0.013) % 3.8;
                if let Some(s) = field.sample_water_at(wx, wz, ts, bed) {
                    water_sum += f64::from(s.surface_height + s.depth + s.foam + s.wetness);
                }
            }
            let water_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = std::time::Instant::now();
            crest_sum = 0.0;
            for i in 0..20_000usize {
                let line = i % ACTIVE_WAVE_LINES;
                let wz = -90.0 + (i as f32 * 0.89) % 160.0;
                let ts = (i as f32 * 0.019) % 18.0;
                let c = field.wave_line_crest_xz(line, wz, ts);
                crest_sum += f64::from(c[0] + c[1]);
            }
            let crest_ms = t3.elapsed().as_secs_f64() * 1e3;

            if run > 0 {
                init_times.push(init_ms);
                tube_times.push(tube_ms);
                water_times.push(water_ms);
                crest_times.push(crest_ms);
            }
        }
        let eikonal_sum: f64 = field.arrival_phi_s.iter().map(|&v| f64::from(v)).sum();
        let dist_sum: f64 = field.shore_dist.iter().map(|&v| f64::from(v)).sum();
        let bed_sum: f64 = field.bed_heights.iter().map(|&v| f64::from(v)).sum();
        let focus_sum: f64 = field.focusing_amp.iter().map(|&v| f64::from(v)).sum();

        init_times.sort_by(f64::total_cmp);
        tube_times.sort_by(f64::total_cmp);
        water_times.sort_by(f64::total_cmp);
        crest_times.sort_by(f64::total_cmp);
        eprintln!(
            "BENCH init={:.3}ms(min={:.3}) tube={:.3}ms(min={:.3}) water={:.3}ms(min={:.3}) crest={:.3}ms(min={:.3}) | bed={bed_sum:.4} dist={dist_sum:.4} phi={eikonal_sum:.4} focus={focus_sum:.4} tube_s={tube_sum:.4} water_s={water_sum:.4} crest_s={crest_sum:.4}",
            init_times[2], init_times[0],
            tube_times[2], tube_times[0],
            water_times[2], water_times[0],
            crest_times[2], crest_times[0],
        );

        assert!((bed_sum - (-246480.6792)).abs() < 0.5, "bed sum drifted: {bed_sum}");
        assert!((dist_sum - 780744.9513).abs() < 1.0, "dist sum drifted: {dist_sum}");
        assert!((eikonal_sum - 2623126.7895).abs() < 2.0, "phi sum drifted: {eikonal_sum}");
        assert!((focus_sum - 88090.5079).abs() < 1.0, "focus sum drifted: {focus_sum}");
        assert!((tube_sum - 978805.9872).abs() < 5.0, "tube sum drifted: {tube_sum}");
        assert!((water_sum - 13734.9438).abs() < 1.0, "water sum drifted: {water_sum}");
        assert!((crest_sum - (-1005572.3369)).abs() < 0.5, "crest sum drifted: {crest_sum}");
    }
}

