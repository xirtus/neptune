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
use wgpu::util::DeviceExt;

use crate::error::NeptuneError;
use crate::ocean::solonenko_mobley_jerlov_1c_mu;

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

/// Bathymetry & beach terrain height for the default curved emerald tropical cove.
fn cove_bed_height_cpu(x: f32, z: f32) -> f32 {
    let x_sh = cove_shore_x_cpu(z);
    let u = x_sh - x; // > 0 seaward, < 0 dry beach
    let cusp = 0.75 * (z * 0.145 + 0.4).sin() * (-u * u * 0.015).exp();
    let u_eff = u + cusp;

    if u_eff <= 0.0 {
        let inland = -u_eff;
        // Flat gentle golden beach rising modestly inland; distant headland rises ONLY at z < -62!
        let beach = (inland * 0.068).min(1.65)
            + 0.02 * (inland * 0.19).sin() * smoothstep(3.0, 14.0, inland);
        let dunes = 0.55 * smoothstep(14.0, 36.0, inland) * (0.65 + 0.35 * (z * 0.09).sin())
            * smoothstep(18.0, -55.0, z);
        let headland_mask = smoothstep(-58.0, -108.0, z) * smoothstep(1.0, 20.0, inland);
        let crag = 0.22 * (x * 0.21 - z * 0.17).sin() * (z * 0.27 + x * 0.14).cos()
            + 0.11 * (x * 0.43 + z * 0.37).sin();
        let ridge = 8.4
            * headland_mask
            * (0.64 + 0.30 * (x * 0.07 + z * 0.055).sin() * (z * 0.08 - x * 0.05).cos() + crag);
        let footprint_dimple = if (-26.0..38.0).contains(&z) && (3.2..16.0).contains(&inland) {
            let p = (z * 0.9 + (inland * 0.65).sin()).sin() * (inland * 1.4).cos();
            -0.018 * smoothstep(0.75, 0.98, p)
        } else {
            0.0
        };
        return (beach + dunes + ridge + footprint_dimple).min(13.5);
    }

    // Seaward profile: shallow sandy apron -> steep inner shorebreak bar -> mid bar -> outer reef -> slope.
    let bar_s = cove_bar_shift_cpu(z);
    let base_slope = -0.072 * u_eff - 0.00058 * u_eff * u_eff;
    let inner_bar = 0.48 * (-((u_eff - (14.8 + bar_s * 0.45)) / 4.8).powi(2)).exp();
    let inner_trough = -0.34 * (-((u_eff - (22.5 + bar_s * 0.45)) / 4.6).powi(2)).exp();
    let mid_bar = 0.88 * (-((u_eff - (32.5 + bar_s * 0.72)) / 6.8).powi(2)).exp();
    let outer_reef = 1.15 * (-((u_eff - (54.5 + bar_s * 0.95)) / 9.2).powi(2)).exp();
    let micro_ripple = 0.025 * (u_eff * 2.1 + z * 0.45).sin() * smoothstep(28.0, 4.0, u_eff);
    let bed = base_slope + inner_bar + inner_trough + mid_bar + outer_reef + micro_ripple;

    // Distant headland rocky toe dipping into sea around z < -92.
    let toe = 1.9 * smoothstep(-82.0, -116.0, z) * smoothstep(26.0, 2.0, u_eff);
    (bed + toe).min(-0.02)
}

/// Finite-depth dispersive shallow-water celerity `c(d) = sqrt((g/k0) * tanh(k0 * max(d, 0.12)))`.
#[inline]
pub fn dispersive_celerity(depth_m: f32, period_s: f32) -> f32 {
    let d = depth_m.max(0.12);
    let omega = (2.0 * PI) / period_s.max(2.0);
    let k0 = (omega * omega) / SHOREBREAK_GRAVITY;
    let kd = (k0 * d).clamp(1e-4, 20.0);
    ((SHOREBREAK_GRAVITY / k0) * kd.tanh()).sqrt().max(0.4)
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

/// Evaluate complete parametric breaking-wave column state for a wave line at alongshore `z`.
fn eval_wave_line_cpu(
    line_idx: usize,
    z: f32,
    time_s: f32,
    cfg: &ShorebreakConfig,
) -> WaveLineState {
    let period = cfg.wave_line_period_s.max(2.0);
    let total_p = period * (ACTIVE_WAVE_LINES as f32);
    let tau_s = (cfg.tau_phase_base_s + (line_idx as f32) * period - time_s).rem_euclid(total_p);
    let u_base = shoal_u_of_tau(tau_s);
    let snell_bend = (u_base - 12.0).max(0.0) * 0.0022 * (z - 10.0);
    let u_crest = (u_base + snell_bend).max(0.0);
    let x_sh = cove_shore_x_cpu(z);
    let x_crest = x_sh - u_crest;

    // Local curved shoreline tangent & shoreward normal.
    let dx_dz = cove_shore_dx_dz_cpu(z) - (u_base - 12.0).max(0.0) * 0.0022;
    let t_len = (dx_dz * dx_dz + 1.0).sqrt().max(1e-4);
    let t_along = [dx_dz / t_len, 1.0 / t_len];
    let n_shore = [1.0 / t_len, -dx_dz / t_len];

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
    let c0 = dispersive_celerity(12.0, period);

    let mut slowness = vec![1.0_f32 / c0; n];
    let mut phi = vec![1.0e5_f32; n];
    for j in 0..g {
        let z = cfg.domain_origin_xz[1] + (j as f32 + 0.5) * dz;
        // Seed offshore western boundary (i = 0) with incoming oblique swell phase.
        phi[j * g] = ((z - cfg.domain_origin_xz[1]) * angle.sin() / c0).max(0.0);
        for i in 0..g {
            let idx = j * g + i;
            let d = (cfg.sea_level_y - bed_heights[idx]).max(0.12);
            let c = dispersive_celerity(d, period);
            slowness[idx] = 1.0 / c;
        }
    }

    let godunov = |ax: f32, az: f32, s: f32, h: f32| -> f32 {
        let sh = s * h;
        let diff = (ax - az).abs();
        if diff >= sh {
            ax.min(az) + sh
        } else {
            0.5 * (ax + az + (2.0 * sh * sh - diff * diff).max(0.0).sqrt())
        }
    };

    // Four Gauss-Seidel sweeping passes yield converged Snell-refracted arrival times.
    for _pass in 0..4 {
        // +i, +j
        for j in 0..g {
            for i in 1..g {
                let idx = j * g + i;
                let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                let az = (if j > 0 { phi[idx - g] } else { 1.0e5 })
                    .min(if j + 1 < g { phi[idx + g] } else { 1.0e5 });
                let cand = godunov(ax, az, slowness[idx], h_avg);
                if cand < phi[idx] {
                    phi[idx] = cand;
                }
            }
        }
        // +i, -j
        for j in (0..g).rev() {
            for i in 1..g {
                let idx = j * g + i;
                let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                let az = (if j > 0 { phi[idx - g] } else { 1.0e5 })
                    .min(if j + 1 < g { phi[idx + g] } else { 1.0e5 });
                let cand = godunov(ax, az, slowness[idx], h_avg);
                if cand < phi[idx] {
                    phi[idx] = cand;
                }
            }
        }
        // -i, +j
        for j in 0..g {
            for i in (1..g).rev() {
                let idx = j * g + i;
                let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                let az = (if j > 0 { phi[idx - g] } else { 1.0e5 })
                    .min(if j + 1 < g { phi[idx + g] } else { 1.0e5 });
                let cand = godunov(ax, az, slowness[idx], h_avg);
                if cand < phi[idx] {
                    phi[idx] = cand;
                }
            }
        }
        // -i, -j
        for j in (0..g).rev() {
            for i in (1..g).rev() {
                let idx = j * g + i;
                let ax = phi[idx - 1].min(if i + 1 < g { phi[idx + 1] } else { 1.0e5 });
                let az = (if j > 0 { phi[idx - g] } else { 1.0e5 })
                    .min(if j + 1 < g { phi[idx + g] } else { 1.0e5 });
                let cand = godunov(ax, az, slowness[idx], h_avg);
                if cand < phi[idx] {
                    phi[idx] = cand;
                }
            }
        }
    }

    let mut dirs = vec![[1.0_f32, 0.0_f32]; n];
    for j in 0..g {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(g - 1);
        for i in 0..g {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(g - 1);
            let dphi_dx = (phi[j * g + ip] - phi[j * g + im]) / (((ip - im) as f32).max(1.0) * dx);
            let dphi_dz = (phi[jp * g + i] - phi[jm * g + i]) / (((jp - jm) as f32).max(1.0) * dz);
            let len = dphi_dx.hypot(dphi_dz);
            if len > 1e-5 {
                dirs[j * g + i] = [dphi_dx / len, dphi_dz / len];
            }
        }
    }

    // Green's law shoaling + smooth wave-ray convergence focusing (-div(wave_dir)).
    let mut focusing = vec![1.0_f32; n];
    for j in 0..g {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(g - 1);
        for i in 0..g {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(g - 1);
            let idx = j * g + i;
            let div_x =
                (dirs[j * g + ip][0] - dirs[j * g + im][0]) / (((ip - im) as f32).max(1.0) * dx);
            let div_z =
                (dirs[jp * g + i][1] - dirs[jm * g + i][1]) / (((jp - jm) as f32).max(1.0) * dz);
            let conv = -(div_x + div_z);
            let c_local = (1.0 / slowness[idx]).max(0.5);
            let green = (c0 / c_local).sqrt().clamp(0.85, 1.55);
            focusing[idx] = (green * (1.0 + 3.2 * conv)).clamp(0.65, 1.85);
        }
    }

    (phi, slowness, dirs, focusing)
}

/// Signed distance to shoreline (`> 0` seaward, `< 0` dry land) via fast 2-pass chamfer sweep.
fn compute_signed_shore_distance(bed_heights: &[f32], grid_dim: u32, cfg: &ShorebreakConfig) -> Vec<f32> {
    let g = grid_dim as usize;
    let n = g * g;
    let [dx, dz] = cfg.cell_size_xz();
    let diag = dx.hypot(dz);
    let mut dist = vec![1.0e4_f32; n];
    for j in 0..g {
        for i in 0..g {
            let idx = j * g + i;
            let wet = bed_heights[idx] < cfg.sea_level_y;
            let mut is_edge = false;
            for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ni = i as isize + di;
                let nj = j as isize + dj;
                if ni >= 0 && ni < g as isize && nj >= 0 && nj < g as isize {
                    let n_wet = bed_heights[nj as usize * g + ni as usize] < cfg.sea_level_y;
                    if n_wet != wet {
                        is_edge = true;
                        break;
                    }
                }
            }
            if is_edge {
                dist[idx] = 0.5 * dx.min(dz);
            }
        }
    }

    for _ in 0..2 {
        for j in 0..g {
            for i in 0..g {
                let idx = j * g + i;
                let mut d = dist[idx];
                if i > 0 {
                    d = d.min(dist[idx - 1] + dx);
                }
                if j > 0 {
                    d = d.min(dist[idx - g] + dz);
                }
                if i > 0 && j > 0 {
                    d = d.min(dist[idx - g - 1] + diag);
                }
                if i + 1 < g && j > 0 {
                    d = d.min(dist[idx - g + 1] + diag);
                }
                dist[idx] = d;
            }
        }
        for j in (0..g).rev() {
            for i in (0..g).rev() {
                let idx = j * g + i;
                let mut d = dist[idx];
                if i + 1 < g {
                    d = d.min(dist[idx + 1] + dx);
                }
                if j + 1 < g {
                    d = d.min(dist[idx + g] + dz);
                }
                if i + 1 < g && j + 1 < g {
                    d = d.min(dist[idx + g + 1] + diag);
                }
                if i > 0 && j + 1 < g {
                    d = d.min(dist[idx + g - 1] + diag);
                }
                dist[idx] = d;
            }
        }
    }

    for idx in 0..n {
        if bed_heights[idx] >= cfg.sea_level_y {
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
    gpu: Option<ShorebreakFieldGpu>,
    eikonal_dirty: bool,
}

impl ShorebreakField {
    /// Build a CPU-only curved emerald cove field (useful for headless physics tests and servers).
    #[must_use]
    pub fn new_cpu(config: ShorebreakConfig) -> Self {
        Self::from_height_fn_cpu(config, cove_bed_height_cpu)
    }

    /// Build a CPU-only field from any terrain/seabed height callback `Fn(world_x, world_z) -> y`.
    #[must_use]
    pub fn from_height_fn_cpu(mut config: ShorebreakConfig, height_fn: impl Fn(f32, f32) -> f32) -> Self {
        let grid_dim = config.sanitized_grid_dim();
        config.grid_dim = grid_dim;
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
        let shore_dist = compute_signed_shore_distance(&bed_heights, grid_dim, &config);
        let (arrival_phi_s, _slowness, wave_dir_xz, focusing_amp) =
            solve_eikonal_cpu(&bed_heights, grid_dim, &config);

        Self {
            config,
            grid_dim,
            bed_heights,
            shore_dist,
            arrival_phi_s,
            wave_dir_xz,
            focusing_amp,
            impacts: [WaterImpactSlot::default(); MAX_WATER_IMPACT_SLOTS],
            gpu: None,
            eikonal_dirty: true,
        }
    }

    /// Create the default curved emerald tropical cove field backed by `wgpu` GPU resources.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, config: ShorebreakConfig) -> Result<Self, NeptuneError> {
        let mut field = Self::from_height_fn_cpu(config, cove_bed_height_cpu);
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
        let indirect_init: [u32; 4] = [36, 0, 0, 0];
        let indirect_roller_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_indirect_rollers"),
            contents: bytemuck::cast_slice(&indirect_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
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
        let reset_indirect: [u32; 4] = [36, 0, 0, 0];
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

    /// Wild Bet #7: CPU shorebreak barrel query returning floor/ceiling clearance, lip thickness,
    /// air-pocket test, oriented 3D normal (even pointing downward on the inner roof!), zone, and
    /// constitutive [`WaveResponseCard`].
    #[must_use]
    pub fn query_shorebreak_tube(&self, world_xz: [f32; 2], y: f32, time_s: f32) -> TubeQueryResult {
        let [wx, wz] = world_xz;
        let bathy = self.sample_bathymetry(wx, wz).unwrap_or(BathymetrySample {
            bed_height_y: -4.0,
            depth_m: 4.0,
            shore_distance_m: 40.0,
            slope_tan: 0.06,
            arrival_phi_s: 0.0,
            wave_dir_xz: [1.0, 0.0],
            focusing_amp: 1.0,
        });

        let mut best_line = eval_wave_line_cpu(0, wz, time_s, &self.config);
        let mut best_abs_l = f32::MAX;
        let mut best_l = 0.0_f32;
        for line_idx in 0..ACTIVE_WAVE_LINES {
            let ws = eval_wave_line_cpu(line_idx, wz, time_s, &self.config);
            let rel_x = wx - ws.x_crest;
            let l = rel_x * ws.n_shore_xz[0];
            if l.abs() < best_abs_l {
                best_abs_l = l.abs();
                best_l = l;
                best_line = ws;
            }
        }

        let h = best_line.height_m;
        let l = best_l;
        let sea_y = self.config.sea_level_y;

        // Evaluate rideable wave floor (face / trough / back) ignoring overhanging lip.
        let floor_rel = if l <= 0.0 {
            let s = (-l / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
            h * 0.5 * (1.0 + (PI * s).cos())
        } else if l >= best_line.zt_face {
            -0.06 * h * (-((l - best_line.zt_face - 0.6) / (1.4 * h)).powi(2)).exp()
        } else {
            let t = (l / best_line.zt_face.max(0.1)).powf(1.0 / best_line.q_face.max(0.2));
            (h - best_line.thick_root) * (1.0 - t)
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
            let fl = if l - eps <= 0.0 {
                let s = (-(l - eps) / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
                h * 0.5 * (1.0 + (PI * s).cos())
            } else {
                let t = ((l - eps) / best_line.zt_face.max(0.1))
                    .clamp(0.0, 1.0)
                    .powf(1.0 / best_line.q_face.max(0.2));
                (h - best_line.thick_root) * (1.0 - t)
            };
            let fr = if l + eps <= 0.0 {
                let s = (-(l + eps) / best_line.back_len.max(0.5)).clamp(0.0, 1.0);
                h * 0.5 * (1.0 + (PI * s).cos())
            } else {
                let t = ((l + eps) / best_line.zt_face.max(0.1))
                    .clamp(0.0, 1.0)
                    .powf(1.0 / best_line.q_face.max(0.2));
                (h - best_line.thick_root) * (1.0 - t)
            };
            let dy_dl = (fr - fl) / (2.0 * eps);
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
            depth_m: bathy.depth_m,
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
        let tube = self.query_shorebreak_tube([world_x, world_z], self.config.sea_level_y, time_s);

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
        let ws = eval_wave_line_cpu(line_idx, z, time_s, &self.config);
        [ws.x_crest, z]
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
                format!("{SHOREBREAK_COMMON_WGSL}\n{BARREL_RIBBON_WGSL}").into(),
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

struct RefractionTargets {
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    ocean_bg: wgpu::BindGroup,
    ribbon_bg: wgpu::BindGroup,
    spindrift_bg: wgpu::BindGroup,
    vram_bytes: usize,
}

/// Complete photorealistic golden-hour shorebreak scene renderer:
/// Sky dome → Sand beach/seabed/headland terrain with mirror-wet swash & RGB caustics →
/// Scene refraction copy → Shoaling surf ocean mesh → 3D overhanging barrels & curtains →
/// Zero-readback sand-churned impact rollers → 4D offshore spindrift & spray sheets.
pub struct ShorebreakSceneRenderer {
    field: ShorebreakField,
    swash: ShorebreakSwashMap,
    ribbon: ShorebreakRibbonGpu,
    spindrift: SpindriftSprayGpu,
    uniforms_buf: wgpu::Buffer,
    sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    terrain_pipeline: wgpu::RenderPipeline,
    terrain_index_buf: wgpu::Buffer,
    terrain_index_count: u32,
    terrain_bg: wgpu::BindGroup,
    ocean_pipeline: wgpu::RenderPipeline,
    ocean_bgl: wgpu::BindGroupLayout,
    ocean_index_buf: wgpu::Buffer,
    ocean_index_count: u32,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    palm_pipeline: wgpu::RenderPipeline,
    palm_bg: wgpu::BindGroup,
    palm_count: u32,
    refract: Option<RefractionTargets>,
    hdr_fallback: Option<(u32, u32, wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView)>,
    color_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    static_vram_bytes: usize,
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

        let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shorebreak_scene_uniforms"),
            size: std::mem::size_of::<ShorebreakGpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bathy_view = field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("Missing bathymetry view".into()))?;
        let sampler = field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;

        // Sky dome pipeline.
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_sky_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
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
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms_buf.as_entire_binding(),
            }],
        });

        // Terrain / seabed / mirror-wet swash sand mesh (`192x192` quads).
        let grid_t = 192u32;
        let terrain_indices = build_grid_indices(grid_t, grid_t);
        let terrain_index_count = terrain_indices.len() as u32;
        let terrain_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shorebreak_terrain_indices"),
            contents: bytemuck::cast_slice(&terrain_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
        let terrain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_terrain_bg"),
            layout: &terrain_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(swash.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        // Shoaling surf ocean + horizon apron mesh (`192x192` quads).
        let grid_o = 192u32;
        let ocean_indices = build_grid_indices(grid_o, grid_o);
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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
        let ocean_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shorebreak_ocean_pl"),
            bind_group_layouts: &[Some(&ocean_bgl)],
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

        // Optional ACES Filmic HDR -> RGBA8 tonemap helper pipeline.
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shorebreak_tonemap_bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
        let palm_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_palm_bg"),
            layout: &palm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: palm_buf.as_entire_binding(),
                },
            ],
        });

        let static_vram_bytes = ((terrain_index_count + ocean_index_count) as usize) * 4
            + std::mem::size_of::<ShorebreakGpuUniforms>()
            + palm_buf_bytes.len();

        Ok(Self {
            field,
            swash,
            ribbon,
            spindrift,
            uniforms_buf,
            sky_pipeline,
            sky_bg,
            terrain_pipeline,
            terrain_index_buf,
            terrain_index_count,
            terrain_bg,
            ocean_pipeline,
            ocean_bgl,
            ocean_index_buf,
            ocean_index_count,
            tonemap_pipeline,
            tonemap_bgl,
            palm_pipeline,
            palm_bg,
            palm_count,
            refract: None,
            hdr_fallback: None,
            color_format,
            depth_format,
            static_vram_bytes,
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

    /// Total GPU VRAM bytes allocated across field, swash map, ribbons, spindrift, and snapshots.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        self.field.allocated_vram_bytes()
            + self.swash.allocated_vram_bytes()
            + self.ribbon.allocated_vram_bytes()
            + self.spindrift.allocated_vram_bytes()
            + self.static_vram_bytes
            + self.refract.as_ref().map_or(0, |r| r.vram_bytes)
            + self.hdr_fallback.as_ref().map_or(0, |(w, h, ..)| (*w as usize) * (*h as usize) * 12)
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

        let ocean_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_ocean_bg"),
            layout: &self.ocean_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(self.swash.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
            ],
        });
        let ribbon_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_ribbon_bg"),
            layout: self.ribbon.bind_group_layout(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: seg_buf.as_entire_binding(),
                },
            ],
        });
        let spindrift_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_spindrift_bg"),
            layout: self.spindrift.render_bind_group_layout(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.spindrift.splats_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        let vram_bytes = (width as usize) * (height as usize) * 12; // Rgba16Float (8) + Depth32Float (4)
        self.refract = Some(RefractionTargets {
            width,
            height,
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            ocean_bg,
            ribbon_bg,
            spindrift_bg,
            vram_bytes,
        });
        Ok(())
    }

    fn rebuild_swash_bind_groups(&mut self, device: &wgpu::Device) -> Result<(), NeptuneError> {
        let bathy_view = self
            .field
            .bathymetry_view()
            .ok_or_else(|| NeptuneError::Execution("Missing bathymetry view".into()))?;
        let sampler = self
            .field
            .linear_sampler()
            .ok_or_else(|| NeptuneError::Execution("Missing linear sampler".into()))?;
        let terrain_bgl = self.terrain_pipeline.get_bind_group_layout(0);
        self.terrain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_terrain_bg"),
            layout: &terrain_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(bathy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(self.swash.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        if let Some(r) = &mut self.refract {
            r.ocean_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shorebreak_ocean_bg"),
                layout: &self.ocean_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(bathy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(self.swash.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&r.color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&r.depth_view),
                    },
                ],
            });
        }
        Ok(())
    }

    /// Encode compute updates (Eikonal wavefront, zero-readback breakers, hysteretic swash, and
    /// spindrift emission) followed by the two-pass HDR coastal render into caller-owned
    /// `color_tex` (`COPY_SRC | RENDER_ATTACHMENT`) and `depth_tex` (`COPY_SRC | RENDER_ATTACHMENT`).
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

        // 1) Compute passes: Eikonal refinement, zero-readback breaker/lip emit, swash, spindrift.
        self.field.encode_update(queue, encoder, camera.time_secs, false);
        if step_sim && camera.dt_secs > 0.0 {
            self.swash
                .encode_step(queue, encoder, &self.field.config, camera.time_secs, camera.dt_secs);
            self.rebuild_swash_bind_groups(device)?;
            self.spindrift
                .encode_emit(queue, encoder, &self.field.config, camera.time_secs, camera.dt_secs);
        }

        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 2) Pass 1: Golden-hour Rayleigh/Mie sky + sand beach/seabed/headland/swash/RGB caustics.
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
            pass.set_bind_group(0, &self.terrain_bg, &[]);
            pass.set_index_buffer(self.terrain_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.terrain_index_count, 0, 0..1);

            if self.palm_count > 0 {
                pass.set_pipeline(&self.palm_pipeline);
                pass.set_bind_group(0, &self.palm_bg, &[]);
                pass.draw(0..1284, 0..self.palm_count);
            }
        }

        // 3) Copy color & depth for Beer-Lambert shallow seabed refraction and soft particle fade.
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

        // 4) Pass 2: Shoaling surf ocean + 3D barrels + falling curtains + rollers + spindrift.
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
            pass.set_pipeline(&self.ocean_pipeline);
            pass.set_bind_group(0, &refract.ocean_bg, &[]);
            pass.set_index_buffer(self.ocean_index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.ocean_index_count, 0, 0..1);

            self.ribbon.encode_draw(&mut pass, &refract.ribbon_bg, indirect_buf);
            self.spindrift.encode_draw(&mut pass, &refract.spindrift_bg);
        }

        let _ = (refract.color_tex.width(), refract.depth_tex.width());
        Ok(())
    }

    /// Encode ACES Filmic tonemapping + subtle golden highlight roll-off from an HDR `Rgba16Float`
    /// view into an `Rgba8Unorm` target view (convenient for headless PNG capture).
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
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shorebreak_tonemap_bg"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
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

    /// Render a single frame headlessly and return tightly-packed `width * height * 4` RGBA8 bytes.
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
        let need_fallback = !matches!(&self.hdr_fallback, Some((w, h, ..)) if *w == width && *h == height);
        if need_fallback {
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
            self.hdr_fallback = Some((width, height, hdr_tex, hdr_view, depth_tex, depth_view));
        }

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

        // Clone lightweight texture handles via split borrow.
        let (hdr_tex, hdr_view, depth_tex) = {
            let Some((_, _, ht, hv, dt, _)) = self.hdr_fallback.as_ref() else {
                return Err(NeptuneError::Execution("HDR target missing".into()));
            };
            (ht.clone(), hv.clone(), dt.clone())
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
        self.encode_tonemap_to_rgba8(device, &mut encoder, &hdr_view, &out_view)?;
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
    let mut out = Vec::with_capacity(240);
    // 1) Right-side tropical dune-line palm grove curving toward the headland.
    for i in 0..76 {
        let t = (i as f32) / 75.0;
        let z = 34.0 - t * 144.0 + (rand01() - 0.5) * 3.8;
        let x_sh = cove_shore_x_cpu(z);
        let inland = if z > -55.0 {
            16.0 + rand01() * 14.5
        } else {
            3.8 + rand01() * 24.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 0.55 {
            continue;
        }
        let h = if z > -55.0 {
            6.8 + rand01() * 4.4
        } else {
            5.6 + rand01() * 5.2
        };
        let lean_x = -0.22 - rand01() * 0.42;
        let lean_z = (rand01() - 0.5) * 0.36;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.15, z, h],
            lean_seed_kind: [lean_x, lean_z, rand01() * 100.0, 0.0],
        });
    }
    // 2) Dense headland crown palms forming the classic silhouette against golden sky.
    for _ in 0..48 {
        let z = -62.0 - rand01() * 52.0;
        let x_sh = cove_shore_x_cpu(z);
        let inland = 5.0 + rand01() * 34.0;
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 1.2 {
            continue;
        }
        let h = 4.8 + rand01() * 5.4;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.15, z, h],
            lean_seed_kind: [-0.28 + (rand01() - 0.5) * 0.45, (rand01() - 0.5) * 0.45, rand01() * 100.0, 0.0],
        });
    }
    // 3) Low tropical shrub/fern clusters grounding the dune line and headland ridge.
    for i in 0..108 {
        let t = (i as f32) / 107.0;
        let z = 36.0 - t * 148.0 + (rand01() - 0.5) * 3.2;
        let x_sh = cove_shore_x_cpu(z);
        let inland = if z > -55.0 {
            14.2 + rand01() * 12.0
        } else {
            2.5 + rand01() * 28.0
        };
        let x = x_sh + inland;
        let y = cove_bed_height_cpu(x, z);
        if y < cfg.sea_level_y + 0.45 {
            continue;
        }
        let rad = 1.25 + rand01() * 1.45;
        out.push(CoastalPropInstance {
            base_h: [x, y - 0.12, z, rad],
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
// WGSL Shaders (Shared Physics, Eikonal, Breaker Emit, Swash, Spindrift, Render)
// ============================================================================

const SHOREBREAK_COMMON_WGSL: &str = r#"
const SB_PI: f32 = 3.14159265;
const SB_G: f32 = 9.81;
const SB_ACTIVE_LINES: u32 = 6u;
const SB_RIBBON_NU: u32 = 84u;
const SB_RIBBON_NALONG: u32 = 256u;
const SB_CURTAIN_NV: u32 = 12u;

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
    let horiz_d = normalize(vec3<f32>(d.x, 0.02, d.z));
    let horiz_s = normalize(vec3<f32>(sun_dir.x, 0.02, sun_dir.z));
    let az = max(dot(horiz_d, horiz_s), 0.0);
    let az_glow = pow(az, 2.4);

    // 3-stop golden-hour Rayleigh sky: warm amber horizon -> luminous champagne/pale powder-blue mid-sky -> clear azure zenith.
    // Avoids linear orange-to-blue mixing through muddy purple!
    let warm_hor = mix(horizon * vec3<f32>(0.84, 0.90, 1.04), horizon * vec3<f32>(1.24, 1.05, 0.80), az_glow);
    let mid_cool = vec3<f32>(0.38, 0.56, 0.72);
    let mid_warm = vec3<f32>(0.92, 0.78, 0.58);
    let mid_sky = mix(mid_cool, mid_warm, pow(az, 1.55) * 0.82);
    let t1 = smoothstep(0.0, 0.22, pow(max(elev, 0.0001), 0.72));
    let t2 = smoothstep(0.16, 0.72, elev);
    var col = mix(warm_hor, mid_sky, t1);
    col = mix(col, zenith * vec3<f32>(1.10, 1.18, 1.24), t2);

    // Soft golden Mie horizon scatter + sun-kissed haze wrapping low sky.
    col += sun_col * (0.20 * pow(sun_dot, 5.5) + 0.12 * pow(az, 2.8) * exp(-elev * 7.5));
    // Soft diffused low golden sun disc (no harsh pasted-on white circle!).
    col += sun_col * (0.48 * pow(sun_dot, 72.0) + 1.15 * pow(sun_dot, 320.0) + 2.2 * smoothstep(0.99945, 0.99992, sun_dot));

    // Layered warm golden-hour coastal cumulus clouds lit bright peach-gold on sunward undersides.
    if (d.y > 0.025) {
        let cp = d.xz / (d.y + 0.14) * 1.45;
        let warp = vec2<f32>(sb_fbm2(cp * 0.6 + vec2<f32>(2.1, 4.3)), sb_fbm2(cp * 0.6 + vec2<f32>(-1.7, 3.2))) - 0.5;
        let c1 = sb_fbm2(cp * vec2<f32>(1.1, 1.35) + warp * 0.85 + vec2<f32>(1.4, -0.6));
        let c2 = sb_fbm2(cp * 2.4 + vec2<f32>(4.2, 1.9));
        let cloud_base = c1 * 0.76 + c2 * 0.24;
        let cmask = smoothstep(0.47, 0.76, cloud_base) * smoothstep(0.03, 0.14, d.y) * smoothstep(0.86, 0.24, d.y);
        let cp_s = cp + horiz_s.xz * 0.16;
        let c_sun = sb_fbm2(cp_s * vec2<f32>(1.1, 1.35) + warp * 0.85 + vec2<f32>(1.4, -0.6));
        let edge_lit = clamp((cloud_base - c_sun) * 4.2 + 0.50, 0.0, 1.0);
        let c_shadow = mix(vec3<f32>(0.24, 0.31, 0.40), vec3<f32>(0.42, 0.35, 0.30), az_glow * 0.72);
        let c_gold = warm_hor * 1.05 + sun_col * (0.16 + 0.30 * pow(sun_dot, 2.2));
        let c_lit = mix(c_shadow, c_gold, edge_lit * (0.45 + 0.55 * pow(az, 0.8)));
        col = mix(col, c_lit, cmask * 0.78);
    }
    return col;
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

struct WaveLine {
    u_crest: f32,
    x_crest: f32,
    n_shore: vec2<f32>,
    t_along: vec2<f32>,
    depth_m: f32,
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
};

fn sb_rem_euclid(x: f32, m: f32) -> f32 {
    return x - floor(x / m) * m;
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
    // C1-smooth continuous pitching transition (eliminates vertical step seam between shoulder and barrel!)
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
    return w;
}

fn sb_domain_uv(wxz: vec2<f32>, rect: vec4<f32>) -> vec2<f32> {
    return (wxz - rect.xy) / rect.zw;
}

// Reconstruct world-space linear distance to camera from non-linear Depth32Float value.
fn sb_linear_view_depth(px: vec2<i32>, depth_tex: texture_depth_2d, inv_vp: mat4x4<f32>, vp_size: vec2<f32>, cam_pos: vec3<f32>) -> f32 {
    let clamped = clamp(px, vec2<i32>(0, 0), vec2<i32>(i32(vp_size.x) - 1, i32(vp_size.y) - 1));
    let z_ndc = textureLoad(depth_tex, clamped, 0);
    if (z_ndc >= 0.99995) {
        return 800.0;
    }
    let uv = (vec2<f32>(clamped) + 0.5) / vp_size;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, z_ndc, 1.0);
    let world_h = inv_vp * ndc;
    let world_p = world_h.xyz / max(world_h.w, 1e-5);
    return length(world_p - cam_pos);
}

// Organic domain-warped chromatic RGB seabed caustics for shallow tropical sand ripples.
// Produces shimmering bright golden filament webs with subtle prism dispersion (no dry cracked-mud polygons!).
fn sb_rgb_caustics(wxz: vec2<f32>, time_s: f32) -> vec3<f32> {
    let w1 = vec2<f32>(sb_fbm2(wxz * 0.68 + vec2<f32>(time_s * 0.11, 1.4)), sb_fbm2(wxz * 0.68 + vec2<f32>(5.2, -time_s * 0.13))) - 0.5;
    let w2 = vec2<f32>(sb_fbm2(wxz * 1.22 + vec2<f32>(-2.1, time_s * 0.15)), sb_fbm2(wxz * 1.22 + vec2<f32>(3.4, 7.1))) - 0.5;
    let p = wxz * 1.65 + w1 * 3.45 + vec2<f32>(time_s * 0.32, -time_s * 0.22);
    let p2 = mat2x2<f32>(0.76, 0.65, -0.65, 0.76) * wxz * 2.75 + w2 * 2.85 + vec2<f32>(-time_s * 0.26, time_s * 0.34);
    let mod_mask = smoothstep(0.26, 0.78, sb_fbm2(wxz * 0.52 + vec2<f32>(time_s * 0.09, -time_s * 0.07)));
    let r = pow(max(sb_voronoi_lace(p + vec2<f32>(0.012, 0.0)), 0.0), 8.2) * 1.15
        + 0.65 * pow(max(sb_voronoi_lace(p2 + vec2<f32>(-0.010, 0.008)), 0.0), 7.5);
    let g = pow(max(sb_voronoi_lace(p), 0.0), 8.2) * 1.15
        + 0.65 * pow(max(sb_voronoi_lace(p2), 0.0), 7.5);
    let b = pow(max(sb_voronoi_lace(p - vec2<f32>(0.012, 0.006)), 0.0), 8.2) * 1.15
        + 0.65 * pow(max(sb_voronoi_lace(p2 + vec2<f32>(0.010, -0.008)), 0.0), 7.5);
    let warm_tint = vec3<f32>(1.28, 1.06, 0.68);
    return clamp(vec3<f32>(r, g, b) * warm_tint * (0.30 + 1.05 * mod_mask) * 1.65, vec3<f32>(0.0), vec3<f32>(2.4));
}

// Shared organic alongshore lip/crest warp locking BARREL_RIBBON_WGSL and CURTAIN_WGSL seamlessly.
fn sb_lip_warp(z: f32, li: f32, time_s: f32) -> vec2<f32> {
    let coarse = sb_fbm2(vec2<f32>(z * 0.16 + li * 3.1, time_s * 0.18)) - 0.5;
    let fine = sb_noise2(vec2<f32>(z * 0.72 - li * 1.7, time_s * 0.42)) - 0.5;
    let lobe = sin(z * 0.48 + li * 2.3 + coarse * 2.4) * 0.5 + 0.5;
    return vec2<f32>(coarse * 0.55 + fine * 0.24, (lobe - 0.45) * 0.34 + fine * 0.18);
}

fn sb_aerial_fog(col: vec3<f32>, dist_m: f32, view_dir: vec3<f32>, sun_dir: vec3<f32>, horizon_col: vec3<f32>, sun_col: vec3<f32>) -> vec3<f32> {
    let fog = 1.0 - exp(-max(dist_m - 48.0, 0.0) * 0.0024);
    let sun_amt = pow(max(dot(view_dir, sun_dir), 0.0), 3.8);
    let haze = horizon_col * 0.64 + sun_col * (0.14 * sun_amt);
    return mix(col, haze, clamp(fog, 0.0, 0.52));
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

    // Offshore western boundary holds incoming oblique swell phase.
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

    // Focusing amplitude from Green's law shoaling + smooth neighbor ray convergence.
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
    if (gid.x >= g || gid.y >= g || (gid.x & 3u) != 0u || (gid.y & 3u) != 0u) {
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
        // Align emitted breaker & lip segments directly to the visible pitching barrels!
        for (var li = 0u; li < 4u; li = li + 1u) {
            let ws = sb_eval_wave_line(li, wz, time_s, line_period, tau_base, sea_y);
            if (ws.pitched > 0.5 && ws.active_ribbon > 0.25 && abs(wx - ws.x_crest) < dx * 2.2) {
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

    let seg_w = 2.0 * max(dx, dz);
    breaker_segs[slot] = GpuBreakerSegment(
        vec4<f32>(crest_wx, crest_y, wz, h_local),
        vec4<f32>(wdir.x, wdir.y, seg_w, curl_phase),
        vec4<f32>(depth_m, iribarren, sed_load, fract(wz * 0.045 + time_s * 0.1)),
    );

    // Compatible 48-byte GpuLipSegment layout for FluidParticlesGpu / FluidSprayVolume interop.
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

    let inland = -bathy.w; // > 0 dry sand, <= 0 sea
    let scallop_a = 1.65 * sin(wz * 0.145 + 0.4) + 0.85 * cos(wz * 0.31 - 0.6);
    let scallop_b = 1.30 * sin(wz * 0.19 - 1.1) + 0.70 * cos(wz * 0.42 + 0.8);
    let phase = time_s * (6.2831853 / period) + wz * 0.04;
    let surge = 4.1 + 3.2 * (0.5 + 0.5 * sin(phase));
    let edge = surge + scallop_a * 0.85;
    let secondary_edge = 3.2 + 2.1 * (0.5 + 0.5 * cos(phase * 0.5 + 0.9)) + scallop_b * 0.65;

    if (inland <= edge) {
        // Active bore washes over pores: instant wetting + foam edge deposit + dry-delay reset.
        wet = max(wet, 1.0);
        let depth_fac = clamp((edge - inland) / max(edge, 1.0), 0.0, 1.0);
        film = max(film, 0.012 + 0.052 * depth_fac);
        delay = 3.6;
        let leading = smoothstep(1.3, 0.0, abs(inland - edge));
        let lace_edge = smoothstep(0.9, 0.0, abs(inland - secondary_edge));
        foam = max(foam, clamp(leading * 0.92 + lace_edge * 0.72 + select(0.0, 0.35, inland < 1.2), 0.0, 1.0));
    } else {
        // Hysteretic drying: delay timer holds full mirror wetness before slow evaporation.
        delay = max(delay - dt, 0.0);
        let dry_factor = select(exp(-dt / 14.0), 1.0, delay > 0.0);
        wet = wet * dry_factor;
        film = film * exp(-dt / 2.6);
        foam = foam * exp(-dt / 6.0);
    }

    // Advect thin residual foam gently seaward during backwash.
    if (inland > 0.2 && inland < 8.5 && ip.x + 1 < i32(g)) {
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

    if (r1 < 0.30) {
        // MIST: airy backlit offshore spindrift feathers blowing seaward (-X) off peaking crests.
        let peak_cluster = 0.55 + 0.45 * sin(z * 0.13 + f32(line_idx) * 1.9);
        kind = 0.0;
        life = mix(0.65, 1.45, r2);
        size = mix(0.28, 0.58, r3);
        aspect = 0.85;
        growth = 0.52;
        grav = 0.18;
        opacity = mix(0.11, 0.24, r4) * peak_cluster * clamp(ws.stand + 0.25, 0.25, 1.0);
        ox = ws.x_crest - ws.n_shore.x * (0.28 * ws.height_m + 0.25) + (r2 - 0.5) * 0.4;
        oy = sea_y + ws.height_m * mix(0.98, 1.22, r3);
        oz = z + (r4 - 0.5) * 0.7;
        vx = wind.x * mix(0.55, 1.05, r2);
        vy = mix(1.25, 2.85, r3);
        vz = wind.y * mix(0.50, 1.00, r4) + (r1 - 0.15) * 1.2;
    } else if (r1 < 0.72) {
        // DROPS: crisp sparkling ballistic droplet spray flung off the throwing lip.
        kind = 1.0;
        life = mix(0.38, 0.88, r2);
        size = mix(0.032, 0.088, r3);
        aspect = 2.8;
        growth = 0.05;
        grav = 9.81;
        opacity = mix(0.68, 0.96, r4);
        ox = ws.x_crest + ws.n_shore.x * (ws.land_l * mix(0.45, 1.15, r2) + 0.18);
        oy = sea_y + ws.height_m * mix(0.52, 1.18, r3);
        oz = z + (r4 - 0.5) * 0.65;
        let out_spd = mix(1.6, 5.2, r2);
        vx = ws.n_shore.x * out_spd + wind.x * 0.22;
        vy = mix(1.8, 4.6, r3);
        vz = ws.n_shore.y * out_spd + (r4 - 0.5) * 1.8;
        sed = 0.05 * ws.sediment;
    } else {
        // FOAM: sculpted billowing whitewater & golden sand-churned impact clumps.
        kind = 2.0;
        life = mix(0.45, 1.05, r2);
        size = mix(0.26, 0.62, r3);
        aspect = 0.62;
        growth = 0.36;
        grav = 6.8;
        opacity = mix(0.54, 0.86, r4);
        ox = ws.x_crest + ws.n_shore.x * (ws.land_l * mix(0.72, 1.55, r2) + 0.35);
        oy = sea_y + mix(0.10, 0.68, r3);
        oz = z + (r4 - 0.5) * 0.65;
        vx = ws.n_shore.x * mix(1.2, 2.8, r2);
        vy = mix(1.3, 3.0, r3);
        vz = (r4 - 0.5) * 1.2;
        sed = ws.sediment * params.extra.z * 1.1;
    }

    splats[slot] = GpuSpindriftSplat(
        vec4<f32>(ox, oy, oz, time_s),
        vec4<f32>(vx, vy, vz, life),
        vec4<f32>(size, aspect, growth, kind),
        vec4<f32>(opacity, grav, sed, seed),
    );
}
"#;

const COASTAL_PALM_WGSL: &str = r#"
struct CoastalPropInstance {
    base_h: vec4<f32>,
    lean_seed_kind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var<storage, read> props: array<CoastalPropInstance>;

struct PalmOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv_part: vec4<f32>, // u, v, part(0=trunk,1=frond,2=shrub), seed
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> PalmOut {
    let p = props[inst];
    let base = p.base_h.xyz;
    let h = p.base_h.w;
    let lean = p.lean_seed_kind.xy;
    let seed = p.lean_seed_kind.z;
    let is_shrub = p.lean_seed_kind.w > 0.5;
    let time_s = u.cam_time.w;

    var out: PalmOut;
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.world_pos = base;
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv_part = vec4<f32>(0.0, 0.0, 0.0, seed);

    let corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );

    if (!is_shrub && vid < 360u) {
        let quad_id = vid / 6u;
        let seg = quad_id / 6u;
        let side = quad_id % 6u;
        let c = corners[vid % 6u];
        let t = (f32(seg) + c.y) / 10.0;
        let ang = (f32(side) + c.x) * (6.2831853 / 6.0);
        let sway = sin(time_s * 0.85 + seed) * 0.08 * t * t;
        let spine = base + vec3<f32>(
            lean.x * h * (0.18 * t + 0.34 * t * t) + sway,
            h * (t - 0.04 * t * t),
            lean.y * h * (0.18 * t + 0.34 * t * t),
        );
        let rad = mix(0.24, 0.095, pow(t, 0.65)) * clamp(h / 8.5, 0.72, 1.25);
        let n_rad = vec3<f32>(cos(ang), 0.06, sin(ang));
        let wp = spine + n_rad * rad;
        out.world_pos = wp;
        out.pos = u.view_proj * vec4<f32>(wp, 1.0);
        out.normal = normalize(n_rad);
        out.uv_part = vec4<f32>(c.x, t, 0.0, seed);
        return out;
    }

    if (vid >= 360u) {
        let lv = vid - 360u;
        let f_id = lv / 84u;
        let rem = lv % 84u;
        let seg = rem / 12u;
        let half = (rem % 12u) / 6u;
        let c = corners[rem % 6u];
        let s0 = f32(seg);
        let t = (s0 + c.x) / 7.0;
        let side_sgn = select(-1.0, 1.0, half == 1u);
        let w_frac = c.y;

        let fi = f32(f_id);
        let az = fi * (6.2831853 / 11.0) + seed * 1.7 + sin(fi * 2.3 + seed) * 0.22;
        let dir = vec3<f32>(cos(az), 0.0, sin(az));
        let right = vec3<f32>(-dir.z, 0.0, dir.x);

        if (is_shrub) {
            let rad = h;
            let pitch = mix(0.18, 1.05, fract(fi * 0.37 + seed * 0.11));
            let droop = pitch - t * 0.72;
            let len = rad * mix(0.85, 1.25, fract(fi * 0.61 + seed));
            let sway = sin(time_s * 1.1 + seed + fi) * 0.04 * t;
            let mid = base + vec3<f32>(0.0, rad * 0.28, 0.0)
                + dir * (len * t * cos(droop) + sway)
                + vec3<f32>(0.0, len * sin(droop) * 0.72, 0.0);
            let width = rad * 0.56 * sin(max(t, 0.02) * 3.05 + 0.18);
            let wp = mid + right * (side_sgn * width * w_frac) + vec3<f32>(0.0, -0.18 * w_frac * width, 0.0);
            out.world_pos = wp;
            out.pos = u.view_proj * vec4<f32>(wp, 1.0);
            out.normal = normalize(mix(dir, vec3<f32>(0.0, 1.0, 0.0), 0.62) + right * (side_sgn * 0.25));
            out.uv_part = vec4<f32>(t, w_frac, 2.0, seed + fi * 1.3);
            return out;
        }

        let crown = base + vec3<f32>(
            lean.x * h * 0.52 + sin(time_s * 0.85 + seed) * 0.08,
            h * 0.96,
            lean.y * h * 0.52,
        );
        let tier = f_id % 3u;
        let elev0 = select(select(0.58, 0.26, tier == 1u), -0.05, tier == 2u)
            + sin(fi * 3.1 + seed) * 0.12;
        let f_len = h * mix(0.42, 0.58, fract(fi * 0.73 + seed * 0.2));
        let droop = elev0 - pow(t, 1.25) * 1.18;
        let wind_sway = sin(time_s * 1.15 + seed + fi * 0.8) * 0.12 * t;
        let spine = crown + dir * (f_len * t + wind_sway)
            + vec3<f32>(0.0, f_len * (elev0 * t - 0.52 * t * t), 0.0);
        let env = sin(clamp(t, 0.0, 1.0) * 3.14159);
        let half_w = f_len * 0.21 * (0.35 + 0.65 * env) * (1.0 - 0.45 * pow(t, 2.5));
        let wp = spine + right * (side_sgn * half_w * w_frac)
            + vec3<f32>(0.0, -half_w * 0.48 * w_frac * w_frac + 0.05 * cos(droop), 0.0);
        out.world_pos = wp;
        out.pos = u.view_proj * vec4<f32>(wp, 1.0);
        out.normal = normalize(vec3<f32>(0.0, 0.88, 0.0) + right * (side_sgn * 0.42) + dir * 0.25);
        out.uv_part = vec4<f32>(t, w_frac, 1.0, seed + fi * 2.1);
        return out;
    }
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

    var albedo = vec3<f32>(0.10, 0.12, 0.04);
    var N = normalize(in.normal);
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    if (part < 0.5) {
        let rings = 0.72 + 0.28 * sin(v_f * 78.0 + seed);
        let grain = sb_noise2(vec2<f32>(u_f * 8.0 + seed, v_f * 26.0));
        albedo = mix(vec3<f32>(0.11, 0.08, 0.055), vec3<f32>(0.24, 0.18, 0.12), rings * (0.65 + 0.35 * grain));
    } else if (part < 1.5) {
        let rib = v_f < 0.085;
        let blade = sin(u_f * 52.0 - v_f * 10.0 + seed) * 0.5 + 0.5;
        let taper = 1.0 - smoothstep(0.32, 0.96, v_f);
        let leaf_mask = blade * 0.85 + taper * 0.35;
        if (!rib && (v_f > 0.98 || leaf_mask < 0.44)) {
            discard;
        }
        let tip_gold = smoothstep(0.35, 1.0, u_f) * 0.35;
        albedo = mix(vec3<f32>(0.035, 0.075, 0.022), vec3<f32>(0.13, 0.18, 0.045), sb_noise2(vec2<f32>(u_f * 12.0 + seed, v_f * 8.0)) * 0.65 + tip_gold);
    } else {
        // Dense serrated coastal dune shrub / sea-grape cluster.
        let edge_n = sb_fbm2(vec2<f32>(u_f * 8.5 + seed, v_f * 8.5 - seed));
        if (v_f + edge_n * 0.55 > 1.02 || edge_n < 0.34) {
            discard;
        }
        albedo = mix(vec3<f32>(0.025, 0.058, 0.018), vec3<f32>(0.10, 0.145, 0.038), edge_n);
    }

    let NoL = max(dot(N, sun_dir), 0.0);
    let back_sss = pow(max(dot(-V, sun_dir), 0.0), 3.0) * select(0.55, 0.0, part < 0.5);
    let col = albedo * (amb * 0.88 + sun_col * (NoL * 0.62 + 0.12))
        + vec3<f32>(0.18, 0.22, 0.04) * sun_col * back_sss * 0.36;
    let final_col = sb_aerial_fog(col, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const SKY_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;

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
    let col = sb_sky_color(
        ray,
        u.sun_dt.xyz,
        u.sun_color_sss.xyz,
        u.sky_zenith_period.xyz,
        u.sky_horizon_tau.xyz,
    );
    return vec4<f32>(col, 1.0);
}
"#;

const TERRAIN_SWASH_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv_dom: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let nx = 192u;
    let stride = nx + 1u;
    let ix = vid % stride;
    let iz = vid / stride;
    let fx = f32(ix) / f32(nx);
    let fz = f32(iz) / f32(nx);

    // Concentrate mesh resolution across the curved swash beach, sandbars, and inner cove.
    let wx = mix(-110.0, 92.0, fx);
    let wz = mix(-122.0, 92.0, fz);
    let uv_dom = sb_domain_uv(vec2<f32>(wx, wz), u.domain_rect);
    let use_cove = u.wind_grid.w > 0.5;
    var wy = 0.0;
    if (use_cove) {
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let wp = in.world_pos;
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
    let shore_dist = bathy.w;
    let inland = -shore_dist;

    // High-resolution terrain normal + subtle sand ripples & footprint dimples on foreground dry beach.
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

    let sand_grain = sb_noise2(wp.xz * 18.0) * 0.5 + sb_noise2(wp.xz * 47.0 + vec2<f32>(5.2, -3.1)) * 0.5;
    let wind_ripple = sin(wp.x * 4.2 + sb_fbm2(wp.xz * 0.25) * 4.5);
    let underwater_ripple = sin((wp.x - wp.z * 0.18) * 6.5 + sb_fbm2(wp.xz * 0.55) * 2.2);

    // Subtle procedural footprints along dry foreground beach sand.
    var footprint = 0.0;
    if (inland > 3.5 && inland < 18.0 && wp.z > -18.0 && wp.z < 42.0) {
        let track_z = wp.z * 0.72;
        let step_id = floor(track_z);
        let side = select(-0.28, 0.28, fract(step_id * 0.5) > 0.25);
        let f_pos = vec2<f32>(wp.x - (sb_cove_shore_x(wp.z) + 7.2 + side + sin(step_id * 0.35) * 1.1), fract(track_z) - 0.5);
        let fp_d = length(f_pos * vec2<f32>(2.4, 1.35));
        footprint = (1.0 - smoothstep(0.18, 0.42, fp_d)) * 0.85;
    }

    // Wild Bet #6: Hysteretic mirror-wet swash state with scalloped run-up & Voronoi foam lace.
    let wet = clamp(max(swash.g, sb_sstep(0.35, -0.35, wp.y - sea_y)), 0.0, 1.0);
    let film = swash.b;
    let foam_state = swash.r;

    // Warm golden dry beach sand -> dark rich glossy honey-brown mirror-wet sand.
    let dry_sand = mix(vec3<f32>(0.54, 0.39, 0.22), vec3<f32>(0.70, 0.52, 0.31), sand_grain * 0.55 + wind_ripple * 0.14);
    let wet_tint = vec3<f32>(0.36, 0.31, 0.24);
    var albedo = mix(dry_sand, dry_sand * wet_tint, wet);
    albedo *= 1.0 - footprint * 0.34 * (1.0 - wet);

    // Underwater sunlit golden sand ripples + delicate sparkling chromatic caustics!
    let depth_m = max(sea_y - wp.y, 0.0);
    if (depth_m > 0.008) {
        let bed_col = mix(vec3<f32>(0.48, 0.40, 0.23), vec3<f32>(0.18, 0.24, 0.16), sb_sstep(0.4, 3.8, depth_m));
        let rip_shade = 0.84 + 0.26 * underwater_ripple * sb_sstep(3.6, 0.18, depth_m);
        let caustics = sb_rgb_caustics(wp.xz, time_s) * exp(-depth_m * 0.52) * sb_sstep(0.03, 0.20, depth_m);
        albedo = bed_col * rip_shade + caustics * sun_col * 0.34;
        N = normalize(N + vec3<f32>(underwater_ripple * 0.12, 0.0, underwater_ripple * 0.05));
    }

    // Distant tropical headland lush olive-green canopy, volcanic bluff strata & sunlit mossy ridges.
    if (u.wind_grid.w > 0.5) {
        let foliage_mask = sb_sstep(1.25, 3.0, wp.y) * sb_sstep(-52.0, -72.0, wp.z);
        let rock_mask = sb_sstep(0.18, 0.46, 1.0 - N.y) * sb_sstep(0.4, 2.8, wp.y) * sb_sstep(-54.0, -78.0, wp.z);
        let canopy_n = sb_fbm2(wp.xz * 0.42 + vec2<f32>(1.3, 4.1));
        let canopy_hi = sb_noise2(wp.xz * 1.85);
        let strata = sin(wp.y * 5.2 + canopy_n * 3.8) * 0.5 + 0.5;
        let palm_col = mix(vec3<f32>(0.035, 0.072, 0.022), vec3<f32>(0.16, 0.20, 0.055), canopy_n * 0.65 + canopy_hi * 0.35);
        let rock_col = mix(vec3<f32>(0.09, 0.075, 0.06), vec3<f32>(0.24, 0.19, 0.14), strata * 0.55 + canopy_n * 0.45);
        albedo = mix(albedo, rock_col, rock_mask * 0.88);
        albedo = mix(albedo, palm_col, foliage_mask * (0.94 - rock_mask * 0.38));
        let hd_bump = vec3<f32>((canopy_hi - 0.5) * 0.32, 0.0, (canopy_n - 0.5) * 0.32) * max(foliage_mask, rock_mask);
        N = normalize(N + hd_bump);
    }

    // Subtle sand-grain normal perturbation on dry beach vs glass-flat mirror water film on wet swash.
    let dry_bump = vec3<f32>((sand_grain - 0.5) * 0.18 + wind_ripple * 0.04, 0.0, (sb_noise2(wp.xz * 23.0) - 0.5) * 0.18);
    let smooth_n = mix(normalize(N + dry_bump), vec3<f32>(N.x * 0.18, 1.0, N.z * 0.18), clamp(wet * 0.88 + film * 6.5, 0.0, 0.97));
    let Nf = normalize(smooth_n);
    let NoL = max(dot(Nf, sun_dir), 0.0);
    let NoV = max(dot(Nf, V), 0.0);
    let H = normalize(sun_dir + V);
    let NoH = max(dot(Nf, H), 0.0);

    let rough = mix(0.84, 0.045, clamp(wet * 0.85 + film * 10.0, 0.0, 1.0));
    let alpha_r = rough * rough;
    let spec_pow = max(2.0 / max(alpha_r * alpha_r, 0.0004) - 2.0, 4.0);
    let fres = sb_fresnel_water(NoV);
    let refl_dir = reflect(-V, Nf);
    var refl_col = sb_sky_color(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.012), refl_dir.z), sun_dir, sun_col, u.sky_zenith_period.xyz, u.sky_horizon_tau.xyz);
    let wave_band = sb_sstep(6.5, 0.5, inland) * sb_sstep(-0.5, 0.25, inland) * smoothstep(0.18, 0.0, refl_dir.y);
    refl_col = mix(refl_col, vec3<f32>(0.08, 0.26, 0.20) * (sun_col * 0.45 + amb * 1.1) + sun_col * 0.14, wave_band * 0.48);

    var lit = albedo * (amb * 0.92 + sun_col * (NoL * 0.82 + 0.08));
    let wet_refl_strength = clamp(wet * (0.16 + 0.62 * fres) + film * 1.8, 0.0, 0.68) * sb_sstep(0.24, -0.04, depth_m);
    lit = mix(lit, refl_col, wet_refl_strength);
    let spec = sun_col * pow(NoH, min(spec_pow, 360.0)) * (mix(0.03, 0.92, wet) + 0.14 * fres);
    lit += spec;

    if (wet < 0.35 && wp.y > sea_y && wp.y < 3.0) {
        let spark = smoothstep(0.985, 0.999, sb_hash21(floor(wp.xz * 85.0)));
        lit += sun_col * spark * NoL * 0.35 * (1.0 - wet);
    }

    // Lush creamy multi-scale bubbly whitewater bores & dual-phase spiderweb foam lace draped over dark mirror sand!
    if (foam_state > 0.03 && wp.y >= sea_y - 0.12 && inland > -2.4) {
        let warp = vec2<f32>(sb_fbm2(wp.xz * 0.85), sb_fbm2(wp.xz * 0.85 + vec2<f32>(4.1, 7.3))) - 0.5;
        let flow_p = wp.xz + warp * 1.85 + vec2<f32>(time_s * 0.05, 0.0);
        let lace_a = sb_voronoi_lace(flow_p * 1.75);
        let lace_b = sb_voronoi_lace(mat2x2<f32>(0.76, -0.65, 0.65, 0.76) * flow_p * 3.55 + vec2<f32>(1.7, -time_s * 0.04));
        let bubbles = sb_fbm2(wp.xz * 6.5 + warp * 1.6);
        let breakup = sb_fbm2(wp.xz * 1.8 + warp * 2.2);
        let web = clamp((lace_a * 0.85 + lace_b * 0.62) * smoothstep(0.28, 0.74, breakup), 0.0, 1.0);
        let rim = smoothstep(0.76, 0.96, foam_state);
        let creamy_body = rim * smoothstep(0.32, 0.72, bubbles);
        let lace_cov = clamp(max(web * smoothstep(0.08, 0.56, foam_state) * 1.25, creamy_body * 0.92), 0.0, 1.0);
        let f_shade = 0.88 + 0.18 * bubbles + 0.18 * rim;
        let sandy_edge = sb_sstep(0.45, 2.2, inland) * (1.0 - rim) * 0.16;
        let foam_tint = mix(vec3<f32>(0.98, 0.96, 0.92), vec3<f32>(0.78, 0.66, 0.48), sandy_edge);
        let foam_col = foam_tint * f_shade * (amb * 0.92 + sun_col * (0.30 + 0.36 * NoL));
        lit = mix(lit, foam_col, lace_cov * 0.94);
    }

    let final_col = sb_aerial_fog(lit, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const SHOALING_OCEAN_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var swash_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(5) var refract_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) info: vec4<f32>, // x = foam, y = sea_calm, z = bed_y, w = wave_elev
};

fn oc_eval_surface(wx: f32, wz: f32, time_s: f32, sea_y: f32, line_period: f32, tau_base: f32) -> vec3<f32> {
    var elev = 0.0;
    var foam = 0.0;
    var calm = 0.0;
    for (var li = 0u; li < SB_ACTIVE_LINES; li = li + 1u) {
        let ws = sb_eval_wave_line(li, wz, time_s, line_period, tau_base, sea_y);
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
            // Completely hand over to ShorebreakRibbonGpu directly under active curling crests!
            let under_ribbon = sb_sstep(ws.zt_face + 4.8, ws.zt_face * 0.65, abs(l)) * ws.active_ribbon;
            elev += wave_y * (1.0 - under_ribbon);
            calm = max(calm, under_ribbon);

            // Broken whitewater bore & spilling foam ahead of the crest and in shallow swash.
            let bore_foam = exp(-pow((l - 0.5) / 2.2, 2.0)) * clamp(ws.collapse_c + sb_sstep(9.0, 1.8, ws.u_crest), 0.0, 1.0);
            foam = max(foam, bore_foam * ws.bay_taper * 0.92);
        }
    }
    // Gentle distant swell & multi-directional capillary wind chop.
    let dist_swell = 0.22 * sin(wx * 0.11 + wz * 0.03 - time_s * 1.15)
        + 0.12 * cos(wx * 0.19 - wz * 0.08 - time_s * 1.45);
    elev += dist_swell * (1.0 - calm * 0.8);
    return vec3<f32>(elev, clamp(foam, 0.0, 1.0), clamp(calm, 0.0, 1.0));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let nx = 192u;
    let stride = nx + 1u;
    let ix = vid % stride;
    let iz = vid / stride;
    let fx = f32(ix) / f32(nx);
    let fz = f32(iz) / f32(nx);

    // Non-linear offshore expansion reaches deep horizon while staying crisp through the surf zone.
    let wx = mix(42.0, -480.0, pow(fx, 1.85));
    let wz = mix(-240.0, 180.0, fz);
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    let surf = oc_eval_surface(wx, wz, time_s, sea_y, u.sky_zenith_period.w, u.sky_horizon_tau.w);
    let uv_dom = sb_domain_uv(vec2<f32>(wx, wz), u.domain_rect);
    let in_dom = uv_dom.x >= 0.0 && uv_dom.x <= 1.0 && uv_dom.y >= 0.0 && uv_dom.y <= 1.0;
    var bed_y = -14.0;
    if (u.wind_grid.w > 0.5 && wx > -110.0 && wz > -120.0 && wz < 92.0) {
        bed_y = sb_cove_bed_height(wx, wz);
    } else if (in_dom) {
        bed_y = textureSampleLevel(bathy_tex, lin_samp, uv_dom, 0.0).x;
    }

    // Dynamic swash bore run-up sheet tongue reaching gently over shallow wet sand.
    let scallop = 1.45 * sin(wz * 0.145 + 0.4) + 0.72 * cos(wz * 0.31 - 0.6);
    let runup = 2.6 + 1.8 * sin(time_s * (6.2831853 / max(u.sky_zenith_period.w, 2.0)) + wz * 0.03) + scallop;
    let x_sh = sb_cove_shore_x(wz);
    let swash_y = select(sea_y + surf.x, max(bed_y + 0.015, sea_y + surf.x * 0.15), wx > x_sh - 0.5 && wx < x_sh + runup);

    var out: VsOut;
    out.world_pos = vec3<f32>(wx, swash_y, wz);
    out.pos = u.view_proj * vec4<f32>(out.world_pos, 1.0);
    out.info = vec4<f32>(surf.y, surf.z, bed_y, surf.x);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let wp = in.world_pos;
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    let bed_y = in.info.z;

    // Discard fragments strictly over dry beach behind the active swash edge.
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

    // Analytic wave gradient + dual-phase advected micro-chop + dynamic wake impact ripples.
    let eps = 0.45;
    let sx_l = oc_eval_surface(wp.x - eps, wp.z, time_s, sea_y, u.sky_zenith_period.w, u.sky_horizon_tau.w).x;
    let sx_r = oc_eval_surface(wp.x + eps, wp.z, time_s, sea_y, u.sky_zenith_period.w, u.sky_horizon_tau.w).x;
    let sz_d = oc_eval_surface(wp.x, wp.z - eps, time_s, sea_y, u.sky_zenith_period.w, u.sky_horizon_tau.w).x;
    let sz_u = oc_eval_surface(wp.x, wp.z + eps, time_s, sea_y, u.sky_zenith_period.w, u.sky_horizon_tau.w).x;

    let rip_p1 = wp.xz * 0.68 + vec2<f32>(time_s * 0.42, -time_s * 0.16);
    let rip_p2 = mat2x2<f32>(0.78, 0.62, -0.62, 0.78) * wp.xz * 2.15 + vec2<f32>(-time_s * 0.48, time_s * 0.29);
    let rip_p3 = mat2x2<f32>(0.54, -0.84, 0.84, 0.54) * wp.xz * 5.2 + vec2<f32>(time_s * 0.72, time_s * 0.41);
    let rip_gx = (sb_fbm2(rip_p1 + vec2<f32>(0.09, 0.0)) - sb_fbm2(rip_p1)) * 0.85
        + (sb_noise2(rip_p2 + vec2<f32>(0.10, 0.0)) - sb_noise2(rip_p2)) * 0.52
        + (sb_noise2(rip_p3 + vec2<f32>(0.08, 0.0)) - sb_noise2(rip_p3)) * 0.28;
    let rip_gz = (sb_fbm2(rip_p1 + vec2<f32>(0.0, 0.09)) - sb_fbm2(rip_p1)) * 0.85
        + (sb_noise2(rip_p2 + vec2<f32>(0.0, 0.10)) - sb_noise2(rip_p2)) * 0.52
        + (sb_noise2(rip_p3 + vec2<f32>(0.0, 0.08)) - sb_noise2(rip_p3)) * 0.28;

    var impact_foam = 0.0;
    var impact_dx = 0.0;
    var impact_dz = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let sl = u.impacts[k];
        if (sl.pos_radius_strength.w > 0.001) {
            let dvec = wp.xz - sl.pos_radius_strength.xy;
            let d = length(dvec);
            let rad = max(sl.pos_radius_strength.z, 0.3);
            let ring = sin((d - sl.vel_foam_age.w * 2.8) * 3.8) * exp(-d / (rad * 2.5));
            impact_foam += sl.vel_foam_age.z * exp(-pow(d / rad, 2.0)) * sl.pos_radius_strength.w;
            if (d > 0.05) {
                impact_dx += ring * (dvec.x / d) * sl.pos_radius_strength.w * 0.22;
                impact_dz += ring * (dvec.y / d) * sl.pos_radius_strength.w * 0.22;
            }
        }
    }

    let chop_damp = (1.0 - in.info.y * 0.55) * exp(-dist_m * 0.004);
    var N = normalize(vec3<f32>(
        (sx_l - sx_r) / (2.0 * eps) - (rip_gx + impact_dx) * chop_damp,
        1.0,
        (sz_d - sz_u) / (2.0 * eps) - (rip_gz + impact_dz) * chop_damp,
    ));
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    // Beer-Lambert shallow turquoise refraction over sunlit sand ripples & RGB caustics.
    let vp_size = u.viewport_planes.xy;
    let screen_uv = in.pos.xy / vp_size;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let water_path = clamp(scene_dist - dist_m, 0.0, 14.0);
    let refract_uv = clamp(screen_uv + N.xz * clamp(water_path * 0.018, 0.0, 0.032), vec2<f32>(0.001), vec2<f32>(0.999));
    let bg_col = textureSampleLevel(refract_col_tex, lin_samp, refract_uv, 0.0).rgb;

    let mu = u.jerlov_churn.xyz;
    let trans = exp(-mu * max(water_path * 0.86, 0.015));
    let deep_col = mix(vec3<f32>(0.008, 0.046, 0.072), vec3<f32>(0.016, 0.112, 0.118), sb_sstep(-0.2, 1.4, in.info.w));
    let sss_crest = vec3<f32>(0.05, 0.35, 0.26) * sun_col * pow(max(dot(-V, sun_dir), 0.0), 3.0)
        * sb_sstep(0.18, 1.40, in.info.w) * u.sun_color_sss.w * 0.44;
    let refracted = mix(deep_col * (amb * 1.15 + sun_col * 0.22), bg_col, trans);

    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let fres = clamp(sb_fresnel_water(NoV) * 0.74 + 0.03, 0.03, 0.78);
    let R = reflect(-V, N);
    let refl_col = sb_sky_color(vec3<f32>(R.x, max(R.y, 0.012), R.z), sun_dir, sun_col, u.sky_zenith_period.xyz, u.sky_horizon_tau.xyz);

    let sun_r = max(dot(R, sun_dir), 0.0);
    let glitter = sun_col * (pow(sun_r, 95.0) * 0.34 + pow(sun_r, 720.0) * 2.4) * (fres * 1.7 + 0.12);

    let meniscus = sb_sstep(0.14, 0.015, water_path) * 0.20;
    var col = mix(refracted, refl_col, fres) + sss_crest + glitter + sun_col * meniscus * 0.22;

    // Creamy multi-scale bubbly whitewater bores & lacy surf foam + sand-churned shallow swash tint.
    let local_depth = max(wp.y - bed_y, 0.0);
    let sed_tint = sb_sstep(1.15, 0.16, local_depth) * u.jerlov_churn.w * 0.58;
    let warp = sb_fbm2(wp.xz * 0.72);
    let lace = sb_voronoi_lace(wp.xz * 1.85 + vec2<f32>(warp * 2.1, -time_s * 0.10));
    let lace2 = sb_voronoi_lace(wp.xz * 3.6 + vec2<f32>(-warp * 1.4, time_s * 0.07));
    let billow = sb_fbm2(wp.xz * 4.4 + vec2<f32>(warp * 1.8, time_s * 0.08));
    let breakup = smoothstep(0.22, 0.76, sb_fbm2(wp.xz * 1.15 - vec2<f32>(0.0, time_s * 0.08)));
    let edge_fade = sb_sstep(swash_edge + 0.15, swash_edge - 1.65, wp.x);
    let foam_raw = clamp(in.info.x + impact_foam + sb_sstep(0.055, 0.004, local_depth) * 0.38, 0.0, 1.0) * edge_fade;
    let foam_cov = clamp(foam_raw * (lace * 0.65 + lace2 * 0.45) * breakup * 1.35 + smoothstep(0.72, 0.96, foam_raw) * 0.65, 0.0, 1.0);
    let foam_base = mix(vec3<f32>(0.94, 0.92, 0.88), vec3<f32>(0.68, 0.52, 0.34), sed_tint * (1.0 - smoothstep(0.65, 0.95, foam_raw) * 0.4));
    let foam_lit = foam_base * (0.86 + 0.22 * billow) * (amb * 0.95 + sun_col * (0.28 + 0.32 * max(dot(N, sun_dir), 0.0)));
    col = mix(col, foam_lit, foam_cov * sb_sstep(0.002, 0.030, local_depth + in.info.x));
    // Smoothly feather the very landward swash sheet edge into background sand so no hard cutoff seam shows!
    col = mix(bg_col, col, select(1.0, edge_fade, u.wind_grid.w > 0.5));

    // Crisp blend at the very thin edge of the swash tongue.
    let final_col = sb_aerial_fog(col, dist_m, -V, sun_dir, u.sky_horizon_tau.xyz, sun_col);
    return vec4<f32>(final_col, 1.0);
}
"#;

const BARREL_RIBBON_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> u: ShorebreakUniforms;
@group(0) @binding(1) var bathy_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_samp: sampler;
@group(0) @binding(3) var refract_col_tex: texture_2d<f32>;
@group(0) @binding(4) var refract_depth_tex: texture_depth_2d;

struct RibbonPt {
    l: f32,
    y: f32,
    a_inner: f32,
    a_foam: f32,
    a_thick: f32,
    a_curl: f32,
    a_disp: f32,
};

// 84-sample continuous single-surface parametric barrel cross-section combining
// PerfectWave elliptical hollow tube sweep (260..320 deg) + BreakerWave area-conserving lip:
// FRONT(8) + FACE(24) + UNDER(14) + TIP(4) + OUT(14) + BACK(14) + BF(6) = 84.
fn rb_section_point(i: u32, ws: WaveLine) -> RibbonPt {
    var pt: RibbonPt;
    let h = ws.height_m;
    let m = ws.stand;
    let c = ws.collapse_c;
    let fade = ws.active_ribbon;
    let tube_open = ws.pitched * (1.0 - ws.spill * 0.85) * (1.0 - c);
    let b_rad = 0.56 * h;
    let a_rad = b_rad * 1.24;
    let y_center = b_rad - 0.14;
    // Sweep phi from 270 deg (submerged smooth floor) -> ~-45 deg (deep curling shoreward lip tip!).
    let sweep = mix(155.0, 268.0, clamp(ws.tj / max(ws.t_land, 0.1), 0.0, 1.0) * tube_open);
    let phi_end = (270.0 - sweep) * (SB_PI / 180.0);
    let pull = 1.0 - 0.35 * c;
    let t_root = max(ws.thick_root, 0.09 * h);
    let t_tip = max(ws.thick_tip, 0.045);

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
        // Smooth trough dish sinking gently below sea_y with zero tangent kink into UNDER phi=270 deg!
        y = mix(-0.34, mix(0.0, -0.14, tube_open), smoothstep(0.0, 1.0, f));
        let tip_l = a_rad * cos(phi_end);
        let impact_d = abs(l - max(tip_l, 0.5));
        a_foam = clamp(exp(-pow(impact_d / max(0.32 * h + 0.45, 0.4), 2.0)) * tube_open * 0.55
            + c * sb_sstep(ws.zt_face + 2.5, ws.zt_face - 1.2, l) * 0.72, 0.0, 1.0);
        a_thick = 4.2;
        a_disp = mix(1.0, 0.22, e);
    } else if (i < 46u) {
        let t = f32(i - 8u) / 37.0;
        let l_sh = mix(ws.zt_face, 0.0, pow(t, 0.85));
        let y_sh = h * (1.0 - pow(1.0 - t, 1.65));
        let phi = 270.0 * (SB_PI / 180.0) - (sweep * (SB_PI / 180.0)) * t;
        let l_tub = a_rad * cos(phi) * pull;
        let y_tub = y_center + b_rad * sin(phi);
        l = mix(l_sh, l_tub, tube_open);
        y = mix(y_sh, y_tub, tube_open);
        a_inner = smoothstep(0.08, 0.28, t) * tube_open;
        let lip_zone = smoothstep(0.58, 1.0, t);
        a_thick = mix(mix(3.2, 0.62, t), t_tip + 0.07, lip_zone);
        a_curl = smoothstep(0.40, 0.96, t) * m;
        a_foam = clamp(0.76 * smoothstep(0.86, 1.0, t) * tube_open + c * 0.82, 0.0, 1.0);
        a_disp = mix(0.22, 0.03, t);
    } else if (i < 50u) {
        let f = f32(i - 46u) / 3.0;
        let cz = a_rad * cos(phi_end) * pull;
        let cy = y_center + b_rad * sin(phi_end);
        let nx = b_rad * cos(phi_end);
        let ny = a_rad * sin(phi_end);
        let nl = max(length(vec2<f32>(nx, ny)), 1e-4);
        let nz_u = nx / nl;
        let ny_u = ny / nl;
        let r = t_tip * 0.55;
        let ang = SB_PI * f;
        l = cz + nz_u * r * (1.0 - cos(ang));
        y = cy + ny_u * r * (1.0 - cos(ang)) - r * 0.2 * sin(ang);
        a_inner = 0.25 * tube_open;
        a_thick = t_tip;
        a_curl = 1.0;
        a_foam = clamp(0.72 * m + c * 0.9, 0.0, 1.0);
        a_disp = 0.02;
    } else if (i < 64u) {
        let f = f32(i - 50u) / 13.0;
        let phi_out_end = 148.0 * (SB_PI / 180.0);
        let phi = phi_end + (phi_out_end - phi_end) * f;
        let nx = b_rad * cos(phi);
        let ny = a_rad * sin(phi);
        let nl = max(length(vec2<f32>(nx, ny)), 1e-4);
        let nz_u = nx / nl;
        let ny_u = ny / nl;
        let th = mix(t_tip, t_root * 2.2, smoothstep(0.0, 0.85, f));
        let l_tub = (a_rad * cos(phi) + nz_u * th) * pull;
        let y_tub = y_center + b_rad * sin(phi) + ny_u * th;
        let l_sh = mix(0.0, -ws.back_len * 0.45, f);
        let y_sh = h * 0.5 * (1.0 + cos(SB_PI * f * 0.5));
        l = mix(l_sh, l_tub, tube_open);
        y = mix(y_sh, y_tub, tube_open);
        a_inner = 0.0;
        a_thick = th + 0.14;
        a_curl = smoothstep(0.85, 0.0, f);
        a_foam = clamp(0.64 * smoothstep(0.18, 0.0, f) * m + c * 0.78, 0.0, 1.0);
        a_disp = mix(0.04, 0.22, f);
    } else if (i < 78u) {
        let s = f32(i - 63u) / 14.0;
        let start_l = mix(-ws.back_len * 0.45, -(a_rad * 0.86 + t_root * 1.8) * pull, tube_open);
        let start_y = mix(h * 0.5, y_center + b_rad * sin(148.0 * SB_PI / 180.0) + t_root * 1.1, tube_open);
        l = start_l - ws.back_len * 0.72 * s;
        y = start_y * pow(max(0.5 * (1.0 + cos(SB_PI * s)), 0.0), 0.92);
        a_inner = 0.0;
        a_thick = mix(1.6, 5.2, s);
        a_curl = 0.0;
        a_foam = clamp(c * 0.35 * (1.0 - s), 0.0, 1.0);
        a_disp = mix(0.22, 0.85, s);
    } else {
        let f = f32(i - 77u) / 6.0;
        let start_l = mix(-ws.back_len * 1.17, -(a_rad * 0.86 + t_root * 1.8) * pull - ws.back_len * 0.72, tube_open);
        l = start_l - f * 5.8;
        y = mix(0.0, -0.35, smoothstep(0.0, 1.0, f));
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
    // Sink ribbon ends smoothly below ocean plane as fade -> 0 (zero hard bottom-left cutoff!).
    pt.y = mix(-0.18, y, fade);
    pt.a_inner = a_inner;
    pt.a_foam = a_foam * fade;
    pt.a_thick = max(a_thick, 0.05);
    pt.a_curl = a_curl * (1.0 - c);
    pt.a_disp = a_disp;
    return pt;
}

fn rb_world_pos(i: u32, z: f32, li: u32) -> vec3<f32> {
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    var ws = sb_eval_wave_line(li, z, time_s, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(li) * 3.7, time_s * 0.04 + f32(li) * 1.9));
    let sub_n = sb_noise2(vec2<f32>(z * 0.16 - time_s * 0.12, f32(li) * 5.3));
    let lobe = clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n) + (sub_n - 0.5) * 0.18, 0.48, 1.38);
    ws.height_m *= lobe;
    let pt = rb_section_point(i, ws);
    let warp = sb_lip_warp(z, f32(li), time_s);
    let lip_wob = warp.x * 0.52 * pt.a_curl + (sb_noise2(vec2<f32>(z * 0.56 + f32(i) * 0.17, time_s * 0.6)) - 0.5) * 0.18 * pt.a_curl;
    let face_und = (sb_fbm2(vec2<f32>(z * 0.19, f32(i) * 0.08 - time_s * 0.22)) - 0.5) * 0.22 * (1.0 - pt.a_disp);
    let l_org = pt.l + lip_wob + face_und * 0.65;
    let y_org = pt.y + (warp.y * 0.58 + lip_wob * 0.35) * pt.a_curl + face_und * 0.35;
    let wx = ws.x_crest + ws.n_shore.x * l_org;
    let wz = z + ws.n_shore.y * l_org;
    return vec3<f32>(wx, sea_y + y_org, wz);
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) info: vec4<f32>,    // inner, foam, thick, curl
    @location(3) wave_meta: vec4<f32>,    // height_m, sediment, active_ribbon, line_idx
    @location(4) uv_arc: vec4<f32>,  // z, i_norm, collapse_c, along_t
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let i = vid % SB_RIBBON_NU;
    let j = vid / SB_RIBBON_NU;
    let fj = f32(j) / f32(SB_RIBBON_NALONG - 1u);
    let z = mix(-112.0, 92.0, fj);
    let sea_y = u.ambient_sea.w;
    let time_s = u.cam_time.w;
    var ws = sb_eval_wave_line(inst, z, time_s, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(inst) * 3.7, time_s * 0.04 + f32(inst) * 1.9));
    let sub_n = sb_noise2(vec2<f32>(z * 0.16 - time_s * 0.12, f32(inst) * 5.3));
    let lobe = clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n) + (sub_n - 0.5) * 0.18, 0.48, 1.38);
    ws.height_m *= lobe;
    let pt = rb_section_point(i, ws);

    let p = rb_world_pos(i, z, inst);
    let ip = min(i + 1u, SB_RIBBON_NU - 1u);
    let im = select(i - 1u, 0u, i == 0u);
    let p_sec = rb_world_pos(ip, z, inst) - rb_world_pos(im, z, inst);
    let dz = 0.28;
    let p_z = rb_world_pos(i, z + dz, inst) - rb_world_pos(i, z - dz, inst);
    var n = cross(p_sec, p_z);
    if (length(n) < 1e-4) {
        n = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        n = normalize(n);
    }

    // Add natural spilling whitewater foam patches on peaking shoulders & breaking lobes (keep lower wall glassy!)
    let peak_foam = smoothstep(0.60, 0.90, peak_n) * smoothstep(0.62, 0.98, pt.a_curl) * 0.58;
    var out: VsOut;
    out.world_pos = p;
    out.pos = u.view_proj * vec4<f32>(p, 1.0);
    out.normal = n;
    out.info = vec4<f32>(pt.a_inner, clamp(pt.a_foam + peak_foam, 0.0, 1.0), pt.a_thick, pt.a_curl);
    out.wave_meta = vec4<f32>(ws.height_m, ws.sediment * u.jerlov_churn.w, ws.active_ribbon, f32(inst));
    out.uv_arc = vec4<f32>(z, f32(i) / f32(SB_RIBBON_NU - 1u), ws.collapse_c, fj);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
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
    // Clip submerged apron cleanly against the ocean mesh depth buffer (no raw bg_refr rectangle!)
    if (wp.y < sea_y - 0.04) {
        discard;
    }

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

    // Orient geometric normal cleanly toward camera so curved inner tube roofs shade accurately.
    var N = normalize(in.normal);
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    // Crisp multi-scale liquid-glass flow streaks & fine capillary ripples across BOTH barrel wall & outer wave face!
    let sc = 3.6 / wave_h;
    let flow_v = in.uv_arc.y * sc * 7.5 - time_s * 1.15;
    let warp = sb_fbm2(wp.xz * 0.28 + vec2<f32>(0.0, -time_s * 0.12)) * 2.8;
    let streak = sb_fbm2(vec2<f32>(in.uv_arc.x * sc * 1.45 + warp, flow_v));
    let streak2 = sb_noise2(vec2<f32>(in.uv_arc.x * sc * 3.8 - warp, flow_v * 2.4 + 2.1));
    let shim = sb_fbm2(wp.xy * 4.8 + wp.zz * 2.4 + vec2<f32>(time_s * 0.65, -time_s * 0.42));
    let micro_cap = sb_noise2(wp.xz * 9.5 + wp.yy * 6.0 - vec2<f32>(time_s * 1.1, time_s * 0.8));
    let flow_zone = clamp(a_curl + 0.65, 0.45, 1.0);
    let rip_v = vec3<f32>(
        (streak - 0.5) * 0.68 + (shim - 0.5) * 0.34 + (micro_cap - 0.5) * 0.18,
        (streak2 - 0.5) * 0.46 + (micro_cap - 0.5) * 0.14,
        (shim - 0.5) * 0.52 + (streak - 0.5) * 0.24,
    ) * flow_zone;
    N = normalize(N + rip_v - N * dot(rip_v, N));

    // Real scene seabed refraction strictly on the low submerged base (never bleed sky/hills through upper lip!)
    let vp_size = u.viewport_planes.xy;
    let screen_uv = in.pos.xy / vp_size;
    let refr_uv = clamp(screen_uv + N.xz * 0.022, vec2<f32>(0.002), vec2<f32>(0.998));
    let bg_refr = textureSampleLevel(refract_col_tex, lin_samp, refr_uv, 0.0).rgb;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let refr_path = clamp(scene_dist - dist_m, 0.0, 12.0);
    let bed_valid = smoothstep(5.5, 1.2, refr_path) * smoothstep(0.58, 0.06, height_frac);

    let NoV = clamp(dot(N, V), 0.0, 1.0);
    let NoL = max(dot(N, sun_dir), 0.0);

    // Rich jewel-toned deep oceanic teal -> luminous emerald -> backlit sunlit jade (zero flat pastel mint!).
    let sea_trough = vec3<f32>(0.004, 0.026, 0.042);
    let sea_body = vec3<f32>(0.008, 0.072, 0.088);
    let sea_scatter = vec3<f32>(0.016, 0.228, 0.175);
    let sea_crest = vec3<f32>(0.052, 0.420, 0.285);

    let mu = u.jerlov_churn.xyz;
    let transmit = exp(-mu * a_thick * 1.40);
    let thin = exp(-a_thick * 1.15);
    let to_frag = -V;
    let hg = sb_hg_phase(dot(to_frag, sun_dir), 0.56);
    let phase = clamp(hg * 0.95 + pow(max(dot(to_frag, sun_dir), 0.0), 3.2) * 0.45, 0.08, 1.15);

    var body = mix(
        mix(sea_trough, sea_body, NoL * 0.65 + 0.35),
        mix(sea_body, sea_scatter, pow(max(height_frac, 0.0), 1.25) * (thin * 0.85 + 0.24)),
        height_frac * (thin * 0.55 + 0.45),
    );
    body *= sun_col * (NoL * 0.42 + 0.24) + amb * 0.95;
    body *= mix(1.0, 0.52 + 0.92 * streak, flow_zone * 0.92);
    // Blend refracted sunlit seabed & caustics strictly near the shallow base!
    let glass_refr = bed_valid * 0.58;
    body = mix(body, bg_refr * vec3<f32>(0.36, 0.82, 0.72), glass_refr);

    // Backlit Solonenko-Mobley Jerlov 1C emerald-jade SSS glowing strictly through the thin upper lip & crest!
    let face_gate = smoothstep(0.14, 0.64, height_frac) * (0.40 + 0.60 * a_curl);
    let rib_sss = 0.55 + 0.85 * streak;
    let sss = vec3<f32>(0.10, 0.62, 0.46) * sun_col * transmit * phase * face_gate * rib_sss * u.sun_color_sss.w * 0.34
        + sea_crest * sun_col * transmit * a_curl * 0.18;

    // Curved interior barrel optics — NO R.y >= 0.004 clamp on inner faces!
    let fres_ext = min(sb_fresnel_water(NoV) * 0.48, 0.72);
    let fres_in = min(sb_fresnel_water(NoV) * 0.62 + 0.08, 0.68);
    let fres = mix(fres_ext, fres_in, a_inner);
    let R = reflect(-V, N);
    let R_ext = normalize(vec3<f32>(R.x, max(R.y, R.y * -0.35 + 0.007), R.z));
    var refl = sb_sky_color(select(R_ext, R, a_inner > 0.2), sun_dir, sun_col, u.sky_zenith_period.xyz, u.sky_horizon_tau.xyz);

    // Interior barrel-mouth bright luminous aquamarine tunnel + golden sand-bounce light (NO pitch-black cave!).
    let mouth_dir = normalize(vec3<f32>(0.08, 0.08, 0.99));
    let to_mouth = max(dot(R, mouth_dir), 0.0);
    let out_front = max(R.x * 1.35, 0.0) * max(-R.y * 0.45 + 0.65, 0.0);
    let open = clamp(pow(to_mouth, 2.6) + out_front * 0.62, 0.0, 1.0);
    let sand_bounce = vec3<f32>(0.18, 0.28, 0.20) * (sun_col * 0.28 + amb * 0.85) * smoothstep(0.65, 0.05, height_frac);
    let tube_seen = mix(vec3<f32>(0.015, 0.145, 0.165), vec3<f32>(0.12, 0.44, 0.40), clamp(R.y * 0.5 + 0.55, 0.0, 1.0) * 0.78 + 0.22)
        * (sun_col * 0.40 + amb * 1.15) * (transmit * 0.50 + 0.50) + sand_bounce;
    refl = mix(refl, mix(tube_seen, refl * 0.92, open), a_inner);
    let mouth_spec = pow(to_mouth, 24.0) * 0.90 + pow(to_mouth, 180.0) * 2.2;
    let sheen = refl * mouth_spec * a_inner;

    // Translucent emerald-aquamarine ribbed glow inside curling tunnel!
    let in_tube = clamp(a_curl * 1.25, 0.0, 1.0) * a_inner;
    let through = vec3<f32>(0.06, 0.36, 0.30) * (sun_col * phase * 0.58 + amb * 0.90) * transmit;
    body = mix(body, through, thin * a_inner * 0.46) + sand_bounce * a_inner * 0.55;
    let glow = mix(sea_scatter, sea_crest, clamp(1.0 - a_thick * 0.38, 0.0, 1.0))
        * (sun_col * 0.36 + amb * 0.90) * (transmit * 0.65 + 0.35);
    body = mix(body, glow, in_tube * 0.42);

    // Golden sun glitter hugging the curved wet face & ribbed water streaks.
    let sun_r = max(dot(R, sun_dir), 0.0);
    let glitter = sun_col * (pow(sun_r, 64.0) * 0.45 + pow(sun_r, 620.0) * 3.0) * (fres * 2.1 + 0.14);

    // Swirling bright foamy-aqua core deep inside collapsing tunnel instead of pitch-black interior!
    let deep_core = smoothstep(0.32, 0.92, in.uv_arc.z) * a_inner;
    var water_col = mix(body, refl * 0.78, fres) + sss + glitter + sheen * (fres * 1.2 + 0.24);
    let core_tint = vec3<f32>(0.42, 0.56, 0.54) * (amb * 1.1 + sun_col * 0.34);
    water_col = mix(water_col, core_tint, deep_core * 0.48);

    // Sample foam in isotropic along-wave (z, arc) coords so vertical wave walls NEVER stretch/smear!
    let surf_uv = vec2<f32>(in.uv_arc.x * 0.85, in.uv_arc.y * 9.5);
    let foam_warp = vec2<f32>(sb_fbm2(surf_uv * 0.65), sb_fbm2(surf_uv * 0.65 + vec2<f32>(3.9, 6.2))) - 0.5;
    let foam_p = surf_uv * 1.45 + foam_warp * 1.95 + vec2<f32>(0.0, -time_s * 0.45);
    let lace_a = sb_voronoi_lace(foam_p);
    let billow = sb_fbm2(surf_uv * 2.45 + foam_warp * 2.2 - vec2<f32>(time_s * 0.25, time_s * 0.28));
    let foam_tex = clamp(billow * 0.72 + lace_a * 0.54 * smoothstep(0.22, 0.78, billow), 0.0, 1.0);
    let foam_cov = clamp(smoothstep(0.12, 0.86, a_foam * (0.48 + 0.96 * foam_tex)) + smoothstep(0.84, 0.98, a_foam) * 0.62, 0.0, 1.0);
    let sand_churn_col = vec3<f32>(0.64, 0.47, 0.27) * (1.0 + 0.38 * hg);
    let foam_albedo = mix(vec3<f32>(0.95, 0.94, 0.91), sand_churn_col, sed * smoothstep(0.45, 0.04, height_frac) * 0.82);
    let foam_lit = foam_albedo * (0.88 + 0.20 * billow) * (amb * 0.95 + sun_col * (0.28 + 0.34 * NoL));

    let col = mix(water_col, foam_lit, foam_cov);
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
    @location(1) uv_c: vec4<f32>, // along_z, v_drop(0=lip,1=base), pitched, sediment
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
    let sub_n = sb_noise2(vec2<f32>(z * 0.16 - time_s * 0.12, f32(inst) * 5.3));
    let lobe = clamp(0.68 + 0.62 * smoothstep(0.18, 0.82, peak_n) + (sub_n - 0.5) * 0.18, 0.48, 1.38);
    ws.height_m *= lobe;

    // Lock falling spray sheet seamlessly onto the exact organic curling lip tip!
    let tube_open = ws.pitched * (1.0 - ws.spill * 0.85) * (1.0 - ws.collapse_c);
    let b_rad = 0.56 * ws.height_m;
    let a_rad = b_rad * 1.24;
    let y_center = b_rad - 0.14;
    let sweep = mix(155.0, 268.0, clamp(ws.tj / max(ws.t_land, 0.1), 0.0, 1.0) * tube_open);
    let phi_end = (270.0 - sweep) * (SB_PI / 180.0);
    let warp = sb_lip_warp(z, f32(inst), time_s);
    let lip_wob = warp.x * 0.52;
    let tip_l = a_rad * cos(phi_end) * (1.0 - 0.35 * ws.collapse_c) + lip_wob;
    let tip_y = y_center + b_rad * sin(phi_end) + warp.y * 0.58 + lip_wob * 0.35;
    // Ballistic parabolic plunge curve outward into the shallow boiling impact roller!
    let drop_l = tip_l + fv * 0.52 * ws.height_m + sin(fv * 1.6) * 0.16 * ws.height_m;
    let drop_y = max(tip_y * (1.0 - pow(fv, 1.65) * 0.94), -0.02);
    let wx = ws.x_crest + ws.n_shore.x * drop_l;
    let wz = z + ws.n_shore.y * drop_l;
    let p = vec3<f32>(wx, sea_y + drop_y, wz);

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
    if (curtain_act < 0.10) {
        discard;
    }
    let v = in.uv_c.y;
    let z = in.uv_c.x;
    let time_s = u.cam_time.w;
    // Bright backlit frothy shredding water sheet & mist plumes (no dark vertical icicle spikes!).
    let warp_n = sb_fbm2(vec2<f32>(z * 0.85, v * 1.8 - time_s * 1.6)) - 0.5;
    let billow = sb_fbm2(vec2<f32>(z * 1.9 + warp_n * 2.2, v * 3.2 - time_s * 2.6));
    let fine = sb_noise2(vec2<f32>(z * 5.8 - warp_n * 1.6, v * 5.4 - time_s * 3.8));
    let density = clamp(billow * 0.72 + fine * 0.38, 0.0, 1.0);
    let soft_mask = smoothstep(mix(0.22, 0.42, v), mix(0.62, 0.84, v), density);
    if (soft_mask < 0.02) {
        discard;
    }

    let wp = in.world_pos;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - wp);
    let hg = sb_hg_phase(dot(-V, sun_dir), 0.58);
    let trans = exp(-u.jerlov_churn.xyz * in.thick_h.x * 1.1);

    // Luminous sunlit emerald-aqua tearing lip -> creamy backlit mist & warm sand-churned foam below.
    let dist_cam = length(u.cam_time.xyz - wp);
    let near_fade = smoothstep(2.6, 6.2, dist_cam);
    let emerald = vec3<f32>(0.10, 0.48, 0.38) * trans * (amb * 1.0 + sun_col * (0.42 + hg * 0.72));
    let sed_col = mix(vec3<f32>(0.96, 0.95, 0.92), vec3<f32>(0.72, 0.55, 0.34), in.uv_c.w * smoothstep(0.35, 0.95, v) * 0.75);
    let froth = sed_col * (amb * 0.98 + sun_col * (0.36 + hg * 0.52));
    let col = mix(emerald, froth, smoothstep(0.06, 0.58, v + (density - 0.5) * 0.35));
    let alpha = clamp(soft_mask * curtain_act * near_fade * smoothstep(1.0, 0.58, v) * smoothstep(0.0, 0.18, v) * 0.46, 0.0, 0.52);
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
    @location(2) roller_meta: vec4<f32>, // curl_phase, sediment_load, seed, size_m
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> VsOut {
    let seg = breaker_segs[inst];
    let sub = vid / 6u;     // 6 billowing sub-puffs per GPU-emitted breaker segment (36 verts total)
    let corner = vid % 6u;
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );
    let q = quad[corner];
    let seed = seg.hydro_meta.w * 43.1 + f32(sub) * 1.91 + f32(inst) * 0.37;
    let r0 = sb_hash21(vec2<f32>(seed, 3.1));
    let r1 = sb_hash21(vec2<f32>(seed, 9.7));
    let wave_h = max(seg.crest_h.w, 0.35);
    let size = clamp(wave_h * mix(0.24, 0.50, r0), 0.24, 0.98);

    // Offset strictly forward into the low boiling impact roller so the open barrel mouth stays crystal clear!
    let fwd = seg.dir_meta.xy;
    let side = vec2<f32>(-fwd.y, fwd.x);
    let base = seg.crest_h.xz + fwd * (wave_h * mix(0.84, 1.72, f32(sub) / 5.0)) + side * (r1 - 0.5) * seg.dir_meta.z * 0.95;
    let center = vec3<f32>(base.x, u.ambient_sea.w + size * mix(0.14, 0.42, r0), base.y);

    let right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    let wp = center + right * (q.x * size * 1.25) + up * (q.y * size * 0.85);

    var out: VsOut;
    out.world_pos = wp;
    out.pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.quad_uv = q;
    out.roller_meta = vec4<f32>(seg.dir_meta.w, seg.hydro_meta.z * u.jerlov_churn.w, seed, size);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let q = in.quad_uv;
    let r2 = dot(q, q);
    if (r2 > 1.0) {
        discard;
    }
    let bp = q * 2.5 + vec2<f32>(in.roller_meta.z, u.cam_time.w * 0.85);
    let billow = sb_fbm2(bp);
    let bx = sb_fbm2(bp + vec2<f32>(0.12, 0.0)) - billow;
    let by = sb_fbm2(bp + vec2<f32>(0.0, 0.12)) - billow;
    // Soft radial feather hitting EXACT 0.0 well inside the circular billboard (zero flat bottom quad line!)
    let radial_soft = smoothstep(0.96, 0.28, r2);
    let dens = exp(-r2 * 1.95) * radial_soft * smoothstep(0.16, 0.68, billow);
    if (dens < 0.025) {
        discard;
    }

    let wp = in.world_pos;
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - wp);
    let hg = sb_hg_phase(dot(-V, sun_dir), 0.55);

    // Sculpted 3D foam-curl lighting (bright sunlit cauliflower tops + cool blue-teal crevices + sandy churn base!)
    let puff_n = normalize(vec3<f32>(q.x * 0.65 - bx * 2.4, q.y * 0.72 + 0.45 - by * 2.4, sqrt(max(1.0 - r2, 0.05))));
    let foam_ndl = clamp(dot(puff_n, normalize(vec3<f32>(sun_dir.x, max(sun_dir.y, 0.25), 0.45))), 0.0, 1.0);
    let sed = clamp(in.roller_meta.y, 0.0, 1.0);
    let pure_foam = mix(vec3<f32>(0.68, 0.78, 0.82), vec3<f32>(0.97, 0.96, 0.94), 0.35 + 0.65 * foam_ndl);
    let sandy_foam = vec3<f32>(0.62, 0.45, 0.26);
    let base_col = mix(pure_foam, sandy_foam, sed * smoothstep(0.45, -0.55, q.y) * 0.88);
    let lit = base_col * (amb * 0.92 + sun_col * (0.20 + foam_ndl * 0.36 + hg * 0.38));

    let dist_cam = length(u.cam_time.xyz - wp);
    let vp_size = u.viewport_planes.xy;
    let scene_dist = sb_linear_view_depth(vec2<i32>(in.pos.xy), refract_depth_tex, u.inv_view_proj, vp_size, u.cam_time.xyz);
    let water_plane_fade = smoothstep(u.ambient_sea.w - 0.04, u.ambient_sea.w + 0.22, wp.y);
    let soft_water = smoothstep(0.0, max(in.roller_meta.w * 0.72, 0.28), scene_dist - dist_cam + 0.12) * water_plane_fade;
    let near_fade = smoothstep(1.2, 2.8, dist_cam);
    let alpha = clamp(dens * 0.72 * soft_water * near_fade * smoothstep(0.10, 0.36, in.roller_meta.x), 0.0, 0.80);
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
    @location(2) splat_meta: vec4<f32>, // alpha, kind, sed, size
};

@vertex
fn vs_splat(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> SplatOut {
    let sp = splats[inst];
    let quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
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

    // Project velocity into view space to stretch splats along screen-space flight streaks!
    let v_view = (u.view * vec4<f32>(vel, 0.0)).xy;
    let spd = length(v_view);
    let dir2 = select(vec2<f32>(1.0, 0.0), v_view / spd, spd > 0.05);
    let perp2 = vec2<f32>(-dir2.y, dir2.x);

    let size = sp.shape_kind.x * 0.54 * (1.0 + age * sp.shape_kind.z * 0.65);
    let stretch = 1.0 + spd * 0.09 * sp.shape_kind.y;
    let right = vec3<f32>(u.view[0][0], u.view[1][0], u.view[2][0]);
    let up = vec3<f32>(u.view[0][1], u.view[1][1], u.view[2][1]);
    let off2 = dir2 * (q.x * size * stretch) + perp2 * (q.y * size);
    let wp = center + right * off2.x + up * off2.y;

    let fade_in = smoothstep(0.0, 0.08, age);
    let near_cam = smoothstep(size * 0.8, size * 4.0 + 2.2, length(u.cam_time.xyz - center));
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
    let gauss = exp(-dot(in.quad_uv, in.quad_uv) * 4.2);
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
    // Dramatic Mie forward-scattering glow when looking across backlit offshore spindrift toward the low sun!
    let phase = clamp(pow(fwd, 5.2) * 1.35 + pow(fwd, 1.5) * 0.35 + 0.28, 0.2, 1.55);
    let kind_drop = smoothstep(0.5, 1.5, in.splat_meta.y) - smoothstep(1.5, 2.5, in.splat_meta.y);
    let kind_foam = smoothstep(1.5, 2.5, in.splat_meta.y);
    let q = in.quad_uv;
    let puff = sb_fbm2(q * 2.4 + vec2<f32>(in.world_pos.z * 0.7, in.world_pos.x * 0.5));
    let shape_a = mix(gauss, gauss * smoothstep(0.18, 0.72, puff), kind_foam);
    let mist_tint = vec3<f32>(0.90, 0.93, 0.91);
    let sed_tint = vec3<f32>(0.66, 0.50, 0.30);
    let base = mix(mix(mist_tint, vec3<f32>(0.97, 0.96, 0.94), max(kind_foam, kind_drop)), sed_tint, in.splat_meta.z * mix(0.25, 0.85, kind_foam));
    let lit = base * (amb * 0.92 + sun_col * phase * mix(0.32, 0.85, kind_drop));
    let alpha_mul = mix(mix(0.10, 0.92, kind_drop), 0.56, kind_foam);
    let alpha_cap = mix(mix(0.16, 0.96, kind_drop), 0.68, kind_foam);
    let water_fade = smoothstep(u.ambient_sea.w - 0.04, u.ambient_sea.w + 0.14, wp.y);
    let r_soft = smoothstep(1.0, 0.35, dot(q, q));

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
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let uv = quad[vid];
    let fi = f32(inst);
    let line_idx = select(0u, 1u, (inst & 3u) == 3u);
    let z = mix(-54.0, 38.0, fract(fi * 0.6180339));
    let sea_y = u.ambient_sea.w;
    let ws = sb_eval_wave_line(line_idx, z, u.cam_time.w, u.sky_zenith_period.w, u.sky_horizon_tau.w, sea_y);

    // Coherent tearing fans shearing seaward off the breaking crest lip into the wind.
    let wind_dir = normalize(select(vec2<f32>(-1.0, 0.15), u.wind_grid.xy, length(u.wind_grid.xy) > 0.1));
    let side = vec2<f32>(-wind_dir.y, wind_dir.x);
    // Localize offshore spindrift plumes ONLY to peaking wave lobes so deep ocean troughs stay crystal-clear!
    let peak_n = sb_fbm2(vec2<f32>(z * 0.042 + f32(line_idx) * 3.7, u.cam_time.w * 0.04 + f32(line_idx) * 1.9));
    let peak_gate = smoothstep(0.46, 0.84, peak_n);
    let fan_w = (0.28 + uv.y * 0.95) * ws.height_m;
    let reach = uv.y * (1.1 + 0.9 * ws.stand) * ws.height_m;
    let base = vec3<f32>(ws.x_crest - ws.n_shore.x * (0.36 * ws.height_m + 0.35), sea_y + ws.height_m * 1.04, z - ws.n_shore.y * (0.36 * ws.height_m + 0.35));
    let arc_y = sin(uv.y * 2.4) * 0.48 * ws.height_m;
    let wp = base
        + vec3<f32>(wind_dir.x * reach + side.x * (uv.x - 0.5) * fan_w, arc_y, wind_dir.y * reach + side.y * (uv.x - 0.5) * fan_w);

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
    if (act < 0.25) {
        discard;
    }
    let uv = in.uv_s;
    let tear = sb_fbm2(vec2<f32>(uv.x * 7.5 + in.seed_act.x, uv.y * 4.5 - u.cam_time.w * 2.2));
    let sil = smoothstep(0.05, 0.28, (1.0 - abs(uv.x * 2.0 - 1.0)) - (tear - 0.4) * 0.28);
    let emerge = smoothstep(0.0, 0.14, uv.y) * (1.0 - smoothstep(0.55 + tear * 0.25, 1.0, uv.y));
    let holes = smoothstep(0.28 + uv.y * 0.35, 0.52 + uv.y * 0.35, tear);
    let alpha = clamp(sil * emerge * holes * act * 0.42, 0.0, 0.52);
    if (alpha < 0.02) {
        discard;
    }
    let sun_dir = u.sun_dt.xyz;
    let sun_col = u.sun_color_sss.xyz;
    let amb = u.ambient_sea.xyz;
    let V = normalize(u.cam_time.xyz - in.world_pos);
    let fwd = max(dot(-V, sun_dir), 0.0);
    let col = vec3<f32>(0.88, 0.91, 0.90) * (amb * 0.78 + sun_col * (0.22 + pow(fwd, 4.0) * 0.85));
    return vec4<f32>(col, alpha * 0.24);
}
"#;

const TONEMAP_WGSL: &str = r#"
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var lin_samp: sampler;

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

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var hdr = textureSampleLevel(hdr_tex, lin_samp, in.uv, 0.0).rgb * 0.48;
    // Wide 8-tap golden highlight bloom proxy strictly above bright sun/glitter/crest peaks.
    let o1 = vec2<f32>(0.0032, 0.0052);
    let o2 = vec2<f32>(0.0085, 0.0140);
    let thr = vec3<f32>(1.65);
    var bloom = vec3<f32>(0.0);
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv + vec2<f32>(o1.x, 0.0), 0.0).rgb - thr, vec3<f32>(0.0));
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv - vec2<f32>(o1.x, 0.0), 0.0).rgb - thr, vec3<f32>(0.0));
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv + vec2<f32>(0.0, o1.y), 0.0).rgb - thr, vec3<f32>(0.0));
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv - vec2<f32>(0.0, o1.y), 0.0).rgb - thr, vec3<f32>(0.0));
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv + vec2<f32>(o2.x, o2.y), 0.0).rgb - thr, vec3<f32>(0.0)) * 0.65;
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv - vec2<f32>(o2.x, o2.y), 0.0).rgb - thr, vec3<f32>(0.0)) * 0.65;
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv + vec2<f32>(o2.x, -o2.y), 0.0).rgb - thr, vec3<f32>(0.0)) * 0.65;
    bloom += max(textureSampleLevel(hdr_tex, lin_samp, in.uv + vec2<f32>(-o2.x, o2.y), 0.0).rgb - thr, vec3<f32>(0.0)) * 0.65;
    hdr += bloom * 0.018;
    let mapped = aces_filmic(max(hdr, vec3<f32>(0.0)));
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, 1.0);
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
}

