// SPDX-License-Identifier: MPL-2.0
//! Real-Time 3-Cascade JONSWAP/Hasselmann Stockham Radix-2 IFFT Ocean Compute Pipeline (`MPL-2.0`).
//!
//! Inspired by `directed-games/directed-ocean` (MIT), `owenyuwono/poseidon` (Suprasurfer / Poseidon),
//! and `konyogony/ocean` (MIT), implemented 100% in safe Rust + WGSL compute shaders on `wgpu 30`
//! (Apple Silicon Metal / Vulkan / WebGPU):
//! - **3 non-harmonic spectral cascades** (`250.0 m` primary swell, `67.0 m` mid-chop, `17.0 m`
//!   capillary detail) with strictly non-overlapping wavenumber bands (`[k_min, k_max)`) so
//!   cascades sum with zero double-counting and zero visible tiling.
//! - **JONSWAP + Hasselmann directional spreading spectrum** with finite-depth dispersion
//!   `omega = sqrt(g * k * tanh(k * depth))` and TMA shallow-water attenuation.
//! - **Quartic `chop(k)` lowpass + downwind crest lean (`chopLean = 0.62`)** in the frequency domain
//!   so gravity swells sculpt authentic forward-leaning sharp crests while short micro-ripples stay
//!   smooth and free of self-intersection folds.
//! - **8 real spatial fields packed into 4 complex spectra (`2 x vec4<f32>` per cascade)**
//!   using Hermitian conjugate symmetry:
//!   - Slice 0: `(H + i*Dx, Dz + i*dH/dx)`
//!   - Slice 1: `(dH/dz + i*dDx/dx, dDz/dz + i*dDx/dz)`
//! - **Coalesced in-place shared-memory Radix-2 IFFT** (`cs_stockham_ifft_horizontal` &
//!   `cs_stockham_ifft_vertical`, `16 KB` shared memory, `256` threads/workgroup at 100%
//!   occupancy across `N = 64`, `128`, or `256`, coalesced `K`-column vertical tiles, zero
//!   intermediate `_fft_temp_buf`).
//! - **Analytic `lambda_min` Jacobian foam + 4-tap `±0.5` texel spatial tent blur + `0.03 * U10`
//!   downwind surface drift** using `R16Float` ping-pong history textures for smooth coherent
//!   lacy whitecap streaks.
//! - **Toksvig variance-preserving roughness (`lostVar`) & Solonenko-Mobley Jerlov `1C` 2-tap
//!   crest subsurface scattering** (both CPU reference and [`IFFT_OCEAN_SHADING_WGSL`]) over the
//!   5-level `Rgba16Float` `2DArray` mip chain generated via single-pass shared-memory mip pyramid
//!   (`cs_ocean_downsample_chain`) inside a batched `ComputePass`.

use std::f32::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::error::NeptuneError as RenderHardwareError;

/// Number of spectral ocean cascades (primary swell, mid-chop, capillary detail).
pub const IFFT_CASCADE_COUNT: usize = 3;

/// Number of `vec4<f32>` complex-packed slices per cascade (2 slices = 4 complex = 8 real fields).
pub const IFFT_PACKED_SLICES_PER_CASCADE: usize = 2;

/// Total complex-packed slices dispatched through the horizontal and vertical Stockham IFFT passes.
pub const IFFT_TOTAL_PACKED_SLICES: usize = IFFT_CASCADE_COUNT * IFFT_PACKED_SLICES_PER_CASCADE;

/// Standard Earth gravitational acceleration in m/s^2.
pub const IFFT_OCEAN_GRAVITY: f32 = 9.81;

/// Default [`IfftOceanConfig::wave_height_scale`]: `sqrt(2)`, the wave height every scene had
/// before the `h0(k)` normalisation was corrected, so existing seas look exactly the same.
/// `1.0` is the physical sea, whose height variance equals the JONSWAP spectrum's integral.
pub const IFFT_DEFAULT_WAVE_HEIGHT_SCALE: f32 = std::f32::consts::SQRT_2;

/// Maximum supported 1D FFT grid dimension (matches WGSL `var<workgroup>` capacity).
pub const IFFT_MAX_GRID_SIZE: u32 = 256;

/// Target number of GPU mipmap levels generated for ocean displacement and normal/foam textures.
pub const IFFT_OCEAN_MIP_LEVELS: u32 = 5;

/// Quartic `chop(k)` lowpass knee wavenumber in rad/m (~22.4 m waves; Poseidon `chopFalloff = 0.28`).
pub const IFFT_CHOP_FALLOFF_RAD_PER_M: f32 = 0.28;

/// Residual choppiness floor on short capillary ripples (Poseidon `chopFloor = 0.20`).
pub const IFFT_CHOP_FLOOR: f32 = 0.20;

/// Downwind fore-aft crest lean factor (`chopLean = 0.62`, ~32 deg forward phase shift).
pub const IFFT_CHOP_LEAN: f32 = 0.62;

/// Surface foam drift speed as a fraction of `U_10` wind speed (`0.03 * U_10`).
pub const IFFT_FOAM_DRIFT_FRACTION: f32 = 0.03;

/// Spatial foam dissipation rate in `1/s` for the 4-tap `±0.5` texel tent blur (Poseidon `foamSpread = 1.32`).
pub const IFFT_FOAM_SPREAD_RATE: f32 = 1.32;

/// Maximum per-step spatial tent blur blend weight (hitch guard).
pub const IFFT_FOAM_BLUR_W_MAX: f32 = 0.30;

/// Area-loss compensation gain on injected `lambda_min` foaminess (`FOAM_INJECT_GAIN = 1.048`).
pub const IFFT_FOAM_INJECT_GAIN: f32 = 1.048;

/// Minimum effective foam decay time constant in seconds (`dt = 0` pause guard).
pub const IFFT_FOAM_TAU_FLOOR_S: f32 = 1e-3;

/// Maximum effective foam decay time constant in frames (`f16` round-to-nearest stall guard).
pub const IFFT_FOAM_TAU_MAX_STEPS: f32 = 1500.0;

/// Ceiling on internal accumulated foam depth before `[0, 1]` surface clamping.
pub const IFFT_FOAM_HISTORY_MAX: f32 = 8.0;

/// Cascade footprint divisor for Toksvig normal band-limiting (`FEATURE_DIV = 45.0`).
pub const IFFT_TOKSVIG_FEATURE_DIV: f32 = 45.0;

/// Minimum surface micro-roughness floor (`ROUGH_FLOOR = 0.075`).
pub const IFFT_ROUGH_FLOOR: f32 = 0.075;

/// Sub-pixel slope variance weight into roughness (`ROUGH_FROM_VAR = 0.60`).
pub const IFFT_ROUGH_FROM_VAR: f32 = 0.60;

/// Distance footprint variance weight into roughness (`ROUGH_FROM_FOOT = 0.30`).
pub const IFFT_ROUGH_FROM_FOOT: f32 = 0.30;

/// Footprint saturation scale in `1/m` (`ROUGH_FOOT_SCALE = 0.55`).
pub const IFFT_ROUGH_FOOT_SCALE: f32 = 0.55;

/// Upper ceiling for Toksvig ocean surface roughness (`ROUGH_MAX = 0.60`).
pub const IFFT_ROUGH_MAX: f32 = 0.60;

/// Minimum GGX specular glitter roughness (`SPEC_ROUGH_MIN = 0.12`).
pub const IFFT_SPEC_ROUGH_MIN: f32 = 0.12;

/// Maximum GGX specular glitter roughness (`SPEC_ROUGH_MAX = 0.40`).
pub const IFFT_SPEC_ROUGH_MAX: f32 = 0.40;

/// Distance in meters over which horizon specular spread reaches `IFFT_SPEC_SPREAD`.
pub const IFFT_SPEC_SPREAD_RANGE_M: f32 = 4000.0;

/// Additional roughness^2 added at `IFFT_SPEC_SPREAD_RANGE_M` (`SPEC_SPREAD = 0.035`).
pub const IFFT_SPEC_SPREAD: f32 = 0.035;

/// Solonenko & Mobley (2015) Jerlov `1C` spectral absorption `a(600, 550, 450 nm)` in `1/m`.
pub const IFFT_JERLOV_1C_ABSORPTION: [f32; 3] = [0.2360, 0.0760, 0.1050];

/// Solonenko & Mobley (2015) Jerlov `1C` spectral scattering `b(600, 550, 450 nm)` in `1/m`.
pub const IFFT_JERLOV_1C_SCATTERING: [f32; 3] = [0.3140, 0.3650, 0.5140];

/// Petzold average marine particle scattering asymmetry factor `g = 0.924`.
pub const IFFT_PETZOLD_PARTICLE_G: f32 = 0.924;

/// Refractive index of seawater at 35 PSU / 589 nm (`n = 1.34`, Quan & Fry 1995).
pub const IFFT_WATER_IOR: f32 = 1.34;

/// Local mean height filter radius in meters for the 2-tap crest thickness probe (`CREST_RADIUS = 5.0`).
pub const IFFT_SSS_CREST_RADIUS_M: f32 = 5.0;

/// Crest proudness depth scale in meters (`SSS_DEPTH = 0.80`).
pub const IFFT_SSS_DEPTH_M: f32 = 0.80;

/// Subsurface scatter knee gain (`SSS_GAIN = 1.7`).
pub const IFFT_SSS_GAIN: f32 = 1.7;

/// Maximum subsurface scatter asymptotic transmittance multiplier (`SSS_MAX = 0.75`).
pub const IFFT_SSS_MAX: f32 = 0.75;

/// Effective multiple-scattering Henyey-Greenstein forward asymmetry (`SSS_G = 0.62`).
pub const IFFT_SSS_FORWARD_G: f32 = 0.62;

/// Optical path length in meters at the thinnest crest lip (`LIP_TIP = 0.60`).
pub const IFFT_SSS_LIP_TIP_M: f32 = 0.60;

/// Optical path length in meters at the thick crest base (`LIP_BASE = 3.00`).
pub const IFFT_SSS_LIP_BASE_M: f32 = 3.00;

/// Clamp the target 5-level ocean mipmap chain safely to `<= 1 + log2(N)` for grid dimension `N`.
#[inline]
#[must_use]
pub const fn clamped_ocean_mip_levels(grid_size: u32) -> u32 {
    let n = if grid_size == 0 { 1 } else { grid_size };
    let max_mips = 1 + n.ilog2();
    if IFFT_OCEAN_MIP_LEVELS < max_mips {
        IFFT_OCEAN_MIP_LEVELS
    } else {
        max_mips
    }
}

// ============================================================================
// 1. Configuration & GPU Uniform Structures
// ============================================================================

/// Supported power-of-two per-cascade FFT grid resolutions (`64`, `128`, or `256`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IfftGridSize {
    /// `64 x 64` per cascade (`12,288` total spectral frequencies across 3 cascades).
    Size64 = 64,
    /// `128 x 128` per cascade (`49,152` total spectral frequencies across 3 cascades).
    #[default]
    Size128 = 128,
    /// `256 x 256` per cascade (`196,608` total spectral frequencies across 3 cascades).
    Size256 = 256,
}

impl IfftGridSize {
    /// Grid width/height `N` as `u32`.
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Grid width/height `N` as `usize`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Number of Radix-2 Stockham stages (`log2(N)`).
    #[inline]
    #[must_use]
    pub const fn log2_n(self) -> u32 {
        match self {
            Self::Size64 => 6,
            Self::Size128 => 7,
            Self::Size256 => 8,
        }
    }

    /// Total texels per cascade (`N * N`).
    #[inline]
    #[must_use]
    pub const fn texels_per_cascade(self) -> usize {
        let n = self.as_usize();
        n * n
    }

    /// Number of GPU mipmap levels generated for ocean textures (`5`, clamped to `<= 1 + log2(N)`).
    #[inline]
    #[must_use]
    pub const fn mip_level_count(self) -> u32 {
        clamped_ocean_mip_levels(self.as_u32())
    }
}

/// Spectral domain parameters for a single non-harmonic ocean cascade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IfftCascadeParams {
    /// World-space tileable patch length `L` in meters.
    pub patch_length_m: f32,
    /// Inclusive lower wavenumber cutoff `k_min` (rad/m).
    pub k_min: f32,
    /// Exclusive upper wavenumber cutoff `k_max` (rad/m).
    pub k_max: f32,
    /// Horizontal Gerstner/Lagrange choppiness multiplier `lambda`.
    pub choppiness: f32,
    /// Spectral amplitude scale (default `1.0`).
    pub amplitude_scale: f32,
    /// Deterministic PRNG seed offset so each cascade has uncorrelated Gaussian phases.
    pub seed_offset: f32,
}

impl IfftCascadeParams {
    /// Default 3 non-harmonic cascades with non-overlapping wavenumber bands `[k_min, k_max)`.
    #[must_use]
    pub const fn default_three_cascades() -> [Self; IFFT_CASCADE_COUNT] {
        [
            // Cascade 0: Primary ocean swell (250 m patch, wavelengths > ~11.4 m)
            Self {
                patch_length_m: 250.0,
                k_min: 0.0001,
                k_max: 0.55,
                choppiness: 1.15,
                amplitude_scale: 1.0,
                seed_offset: 17.0,
            },
            // Cascade 1: Mid-scale wind chop (67 m patch, wavelengths ~2.6 m .. 11.4 m)
            Self {
                patch_length_m: 67.0,
                k_min: 0.55,
                k_max: 2.40,
                choppiness: 1.05,
                amplitude_scale: 1.0,
                seed_offset: 131.0,
            },
            // Cascade 2: Fine capillary & short-gravity ripples (17 m patch, wavelengths < ~2.6 m)
            Self {
                patch_length_m: 17.0,
                k_min: 2.40,
                k_max: 24.0,
                choppiness: 0.85,
                amplitude_scale: 1.0,
                seed_offset: 509.0,
            },
        ]
    }
}

/// Complete physical configuration for the 3-cascade JONSWAP/Hasselmann IFFT ocean solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IfftOceanConfig {
    /// Per-cascade FFT resolution (`64`, `128`, or `256`; default `128`).
    pub grid_size: IfftGridSize,
    /// Wind speed at 10 m reference height `U_10` in m/s (default `14.0`).
    pub wind_speed_mps: f32,
    /// Wind propagation direction in radians on the XZ plane (default `0.45`).
    pub wind_dir_rad: f32,
    /// Wind fetch distance in kilometers (default `120.0`).
    pub fetch_km: f32,
    /// Swell elongation factor in `[0.0, 1.0]` for Hasselmann directional narrowing (default `0.35`).
    pub swell_factor: f32,
    /// Global choppiness multiplier combined with each cascade's `choppiness` (default `1.0`).
    pub choppiness: f32,
    /// Jacobian foam onset threshold (`foam = clamp(max(prev * decay, threshold - J), 0, 1)`).
    pub foam_threshold: f32,
    /// Exponential temporal foam decay rate in `1/s` (default `0.85`).
    pub foam_decay_rate: f32,
    /// Mean ocean depth in meters for finite-depth dispersion `omega = sqrt(g * k * tanh(k * d))`.
    pub depth_m: f32,
    /// JONSWAP peak-enhancement factor `gamma` (standard `3.3`).
    pub jonswap_gamma: f32,
    /// Gravitational acceleration in m/s^2 (default `9.81`).
    pub gravity: f32,
    /// Wave height multiplier on every cascade. `1.0` is the physical sea for the wind, fetch
    /// and depth above (height variance = spectrum integral, Hs on the JONSWAP fetch law).
    /// Default [`IFFT_DEFAULT_WAVE_HEIGHT_SCALE`] (`sqrt(2)`) keeps the look scenes were tuned
    /// with. Raise it per scene for bigger surf; horizontal choppy displacement and Jacobian
    /// foam scale with it.
    pub wave_height_scale: f32,
    /// Three non-harmonic cascade definitions.
    pub cascades: [IfftCascadeParams; IFFT_CASCADE_COUNT],
}

impl Default for IfftOceanConfig {
    fn default() -> Self {
        Self {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 14.0,
            wind_dir_rad: 0.45,
            fetch_km: 120.0,
            swell_factor: 0.35,
            choppiness: 1.0,
            foam_threshold: 0.85,
            foam_decay_rate: 0.85,
            depth_m: 120.0,
            jonswap_gamma: 3.3,
            gravity: IFFT_OCEAN_GRAVITY,
            wave_height_scale: IFFT_DEFAULT_WAVE_HEIGHT_SCALE,
            cascades: IfftCascadeParams::default_three_cascades(),
        }
    }
}

impl IfftOceanConfig {
    /// Pack into a 16-byte-aligned GPU uniform block (`160` bytes).
    #[must_use]
    pub fn to_gpu_uniforms(&self, time_secs: f32, dt_secs: f32) -> GpuIfftOceanUniforms {
        let mut gpu_cascades = [GpuIfftCascadeParams::zeroed(); IFFT_CASCADE_COUNT];
        for (dst, src) in gpu_cascades.iter_mut().zip(self.cascades.iter()) {
            *dst = GpuIfftCascadeParams {
                length_k_chop: [
                    src.patch_length_m.max(1.0),
                    src.k_min.max(0.0),
                    src.k_max.max(src.k_min + 1e-4),
                    (src.choppiness * self.choppiness).max(0.0),
                ],
                scale_seed_pad: [
                    src.amplitude_scale.max(0.0) * self.wave_height_scale.max(0.0),
                    src.seed_offset,
                    0.0,
                    0.0,
                ],
            };
        }

        GpuIfftOceanUniforms {
            grid: [
                self.grid_size.as_u32(),
                self.grid_size.log2_n(),
                IFFT_CASCADE_COUNT as u32,
                0,
            ],
            wind_fetch_swell: [
                self.wind_speed_mps.max(0.5),
                self.wind_dir_rad,
                (self.fetch_km * 1000.0).max(100.0),
                self.swell_factor.clamp(0.0, 1.0),
            ],
            env_foam: [
                self.depth_m.max(0.5),
                self.gravity.max(0.1),
                self.foam_threshold,
                self.foam_decay_rate.max(0.0),
            ],
            time_gamma: [
                time_secs,
                dt_secs.max(0.0),
                self.jonswap_gamma.clamp(1.0, 7.0),
                0.0,
            ],
            cascades: gpu_cascades,
        }
    }
}

/// GPU-packed per-cascade spectral parameters (`32` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuIfftCascadeParams {
    /// `[patch_length_m, k_min, k_max, effective_choppiness]`
    pub length_k_chop: [f32; 4],
    /// `[amplitude_scale, seed_offset, 0.0, 0.0]`
    pub scale_seed_pad: [f32; 4],
}

/// GPU-packed uniform buffer for all 4 IFFT ocean compute stages (`160` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuIfftOceanUniforms {
    /// `[grid_size, log2_n, cascade_count, flags]`
    pub grid: [u32; 4],
    /// `[wind_speed_mps, wind_dir_rad, fetch_m, swell_factor]`
    pub wind_fetch_swell: [f32; 4],
    /// `[depth_m, gravity, foam_threshold, foam_decay_rate]`
    pub env_foam: [f32; 4],
    /// `[time_secs, dt_secs, jonswap_gamma, foam_sharpness]` (`0` = `1`, see
    /// [`IfftOceanGpu::set_foam_sharpness`])
    pub time_gamma: [f32; 4],
    /// Per-cascade spectral parameters.
    pub cascades: [GpuIfftCascadeParams; IFFT_CASCADE_COUNT],
}

// ============================================================================
// 2. CPU Reference Math (JONSWAP, Hasselmann, Finite-Depth Dispersion, Stockham)
// ============================================================================

/// Finite-depth gravity-wave dispersion relation:
/// `omega = sqrt(g * k * tanh(k * depth))` and group velocity `d(omega)/dk`.
#[must_use]
pub fn finite_depth_dispersion(k: f32, depth_m: f32, gravity: f32) -> (f32, f32) {
    let k_safe = k.max(1e-6);
    let g = gravity.max(0.1);
    let d = depth_m.max(0.5);
    let kd = (k_safe * d).min(20.0);
    let th = kd.tanh();
    let omega = (g * k_safe * th).sqrt().max(1e-6);
    let sech = 1.0 / kd.cosh();
    let d_omega_dk = g * (th + kd * sech * sech) / (2.0 * omega);
    (omega, d_omega_dk)
}

/// JONSWAP peak angular frequency `omega_p` (rad/s) for wind speed `U_10` (m/s) and fetch `F` (m).
#[must_use]
pub fn jonswap_peak_omega(wind_speed_mps: f32, fetch_m: f32, gravity: f32) -> f32 {
    let u = wind_speed_mps.max(0.5);
    let f = fetch_m.max(100.0);
    let g = gravity.max(0.1);
    22.0 * ((g * g) / (u * f)).powf(1.0 / 3.0)
}

/// 1D JONSWAP wave energy density `S_JONSWAP(omega)` (m^2 s / rad), always `>= 0.0`.
#[must_use]
pub fn jonswap_spectrum(
    omega: f32,
    wind_speed_mps: f32,
    fetch_m: f32,
    jonswap_gamma: f32,
    gravity: f32,
) -> f32 {
    if omega <= 1e-5 {
        return 0.0;
    }
    let u = wind_speed_mps.max(0.5);
    let f = fetch_m.max(100.0);
    let g = gravity.max(0.1);
    let gamma = jonswap_gamma.clamp(1.0, 7.0);

    let alpha = (0.076 * ((u * u) / (f * g)).powf(0.22)).clamp(0.001, 0.12);
    let omega_p = jonswap_peak_omega(u, f, g);
    let sigma = if omega <= omega_p { 0.07 } else { 0.09 };

    let rel = (omega - omega_p) / (sigma * omega_p);
    let peak_exp = (-0.5 * rel * rel).exp();
    let pm_exp = (-1.25 * (omega_p / omega).powi(4)).exp();

    let omega5 = omega * omega * omega * omega * omega;
    let s = (alpha * g * g / omega5) * pm_exp * gamma.powf(peak_exp);
    if s.is_finite() && s > 0.0 {
        s
    } else {
        0.0
    }
}

/// TMA shallow-water attenuation factor `Phi(omega, depth)` in `[0.0, 1.0]`.
#[must_use]
pub fn tma_depth_attenuation(omega: f32, depth_m: f32, gravity: f32) -> f32 {
    let omega_h = omega * (depth_m.max(0.5) / gravity.max(0.1)).sqrt();
    if omega_h <= 1.0 {
        0.5 * omega_h * omega_h
    } else if omega_h < 2.0 {
        let t = 2.0 - omega_h;
        1.0 - 0.5 * t * t
    } else {
        1.0
    }
}

/// Hasselmann (1980) cosine-2s directional spreading function `D(theta, omega)` with swell narrowing.
#[must_use]
pub fn hasselmann_directional_spread(
    theta_rel: f32,
    omega: f32,
    omega_p: f32,
    wind_speed_mps: f32,
    swell_factor: f32,
    gravity: f32,
) -> f32 {
    let u = wind_speed_mps.max(0.5);
    let g = gravity.max(0.1);
    let ratio = (omega / omega_p.max(1e-5)).max(1e-4);

    let s_base = if ratio < 1.0 {
        6.97 * ratio.powf(4.06)
    } else {
        let exp_term = -2.33 - 1.45 * ((u * omega_p / g) - 1.17);
        9.77 * ratio.powf(exp_term.clamp(-8.0, -0.5))
    };

    let sw = swell_factor.clamp(0.0, 1.0);
    let s_swell = 16.0 * (1.0 / ratio).tanh() * sw * sw;
    let s = (s_base + s_swell).clamp(0.5, 64.0);

    // Accurate normalization Q(s) = Gamma(s + 1) / (2 * sqrt(pi) * Gamma(s + 0.5))
    let q_s = (0.5 / PI.sqrt()) * (s + 0.25 + 1.0 / (32.0 * (s + 0.5))).sqrt();
    let c = (0.5 * theta_rel).cos().abs();
    q_s * c.powf(2.0 * s)
}

/// Reference 1D Radix-2 Stockham auto-sort inverse FFT on CPU (unnormalized, `+i 2pi k n / N`).
///
/// Mirrors the exact butterfly indexing of `cs_stockham_ifft_horizontal` / `cs_stockham_ifft_vertical`.
#[must_use]
pub fn stockham_ifft_1d_cpu(input: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = input.len();
    assert!(n.is_power_of_two() && n >= 2, "FFT length must be a power of 2 >= 2");
    let log2_n = n.trailing_zeros();
    let half_n = n >> 1;

    let mut ping = input.to_vec();
    let mut pong = vec![[0.0_f32; 2]; n];

    for stage in 0..log2_n {
        let m = 1usize << stage;
        let (src, dst) = if stage.is_multiple_of(2) {
            (&ping, &mut pong)
        } else {
            (&pong, &mut ping)
        };

        for tid in 0..half_n {
            let j = tid & (m - 1);
            let k = tid >> stage;
            let in0 = tid;
            let in1 = tid + half_n;
            let out0 = (k << (stage + 1)) + j;
            let out1 = out0 + m;

            let angle = PI * (j as f32) / (m as f32);
            let (sin_a, cos_a) = angle.sin_cos();

            let u = src[in0];
            let v_raw = src[in1];
            let v = [
                v_raw[0] * cos_a - v_raw[1] * sin_a,
                v_raw[0] * sin_a + v_raw[1] * cos_a,
            ];

            dst[out0] = [u[0] + v[0], u[1] + v[1]];
            dst[out1] = [u[0] - v[0], u[1] - v[1]];
        }
    }

    if log2_n.is_multiple_of(2) {
        ping
    } else {
        pong
    }
}

/// Exact `O(N^2)` 1D inverse DFT (`sum_k X[k] * exp(+i 2pi k n / N)`) for verification.
#[must_use]
pub fn exact_dft_1d_inverse_cpu(input: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = input.len();
    let mut out = vec![[0.0_f32; 2]; n];
    for (idx_n, dst) in out.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (idx_k, &[x_re, x_im]) in input.iter().enumerate() {
            let angle =
                (std::f64::consts::TAU * (idx_k as f64) * (idx_n as f64)) / (n as f64);
            let (sin_a, cos_a) = angle.sin_cos();
            re += (x_re as f64) * cos_a - (x_im as f64) * sin_a;
            im += (x_re as f64) * sin_a + (x_im as f64) * cos_a;
        }
        *dst = [re as f32, im as f32];
    }
    out
}

/// Poseidon quartic wavenumber choppiness lowpass `chop(k) = floor + (1 - floor) / (1 + (k / 0.28)^4)`.
///
/// Preserves full horizontal displacement on gravity swells while tapering short ripples toward
/// `0.20` so micro-ripples never fold into self-intersecting spikes.
#[inline]
#[must_use]
pub fn quartic_chop_lowpass(k_len: f32) -> f32 {
    let r = k_len.max(0.0) / IFFT_CHOP_FALLOFF_RAD_PER_M;
    let r2 = r * r;
    let r4 = r2 * r2;
    IFFT_CHOP_FLOOR + (1.0 - IFFT_CHOP_FLOOR) / (1.0 + r4)
}

/// Downwind fore-aft crest lean weight `(k_hat . wind_hat) * 0.62 * chop(k)`.
///
/// Odd in `k` so the real in-phase displacement term preserves Hermitian conjugate symmetry while
/// shifting peak horizontal compression forward of the wave crest.
#[inline]
#[must_use]
pub fn crest_lean_weight(k_hat: [f32; 2], wind_dir_rad: f32, chop: f32) -> f32 {
    let (sin_w, cos_w) = wind_dir_rad.sin_cos();
    (k_hat[0] * cos_w + k_hat[1] * sin_w) * IFFT_CHOP_LEAN * chop
}

/// Measured open-sea whitecap fraction for a 10 m wind `u10` (m/s), active plus decaying caps:
/// Monahan & O'Muircheartaigh (1980), `W = 3.84e-6 * U10^3.41` (0.69 % at 9 m/s, 3.1 % at 14 m/s).
#[inline]
#[must_use]
pub fn monahan_whitecap_fraction(u10: f32) -> f32 {
    3.84e-6 * u10.max(0.0).powf(3.41)
}

/// Share of open sea whose rendered deep-water foam (`max` over cascades, times `foam_strength`,
/// as `InfiniteOceanRenderer` shades it) is at least half opaque. Each cascade tiles independently,
/// so a sea point is modelled by an independent random texel per cascade.
#[must_use]
pub fn whitecap_coverage(readback: &IfftOceanReadback, foam_strength: f32, samples: usize) -> f32 {
    let n2 = (readback.grid_size as usize).pow(2);
    if n2 == 0 || samples == 0 {
        return 0.0;
    }
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n2 as u64) as usize
    };
    let hits = (0..samples)
        .filter(|_| {
            let foam = (0..IFFT_CASCADE_COUNT).map(|c| readback.cascade_normal_foam(c)[next()][3]).fold(0.0_f32, f32::max);
            (foam * foam_strength).clamp(0.0, 1.0) >= 0.5
        })
        .count();
    hits as f32 / samples as f32
}

/// Foam injection sharpness [`IfftOceanGpu::calibrate_whitecaps`] sets: foam goes from none to
/// opaque over about `0.15` of `lambda_min`, so whitecaps sit on the steepest crests (their
/// memory then leaves decaying patches behind) and the rest of the sea stays clear.
pub const WHITECAP_SHARPNESS: f32 = 6.0;

/// Result of [`IfftOceanGpu::calibrate_whitecaps`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhitecapCalibration {
    /// Foam onset threshold now in the ocean's config.
    pub foam_threshold: f32,
    /// Coverage measured with that threshold.
    pub coverage: f32,
    /// Monahan target for the configured wind.
    pub target: f32,
}

/// Analytic minimum eigenvalue `lambda_min` of the symmetric 2x2 horizontal deformation Jacobian
/// `[[jxx, jxz], [jxz, jzz]]`.
///
/// Returns `1.0` on flat water, approaches `0.0` at a breaking cusp, and goes negative on folds.
#[inline]
#[must_use]
pub fn analytic_jacobian_lambda_min(jxx: f32, jzz: f32, jxz: f32) -> f32 {
    let half = 0.5 * (jxx + jzz);
    let diff = jxx - jzz;
    let disc = 0.5 * (diff * diff + 4.0 * jxz * jxz).sqrt();
    half - disc
}

/// Exact unpolarized dielectric Fresnel reflectance for air/water (`eta = n_incident / n_transmitted`).
#[inline]
#[must_use]
pub fn fresnel_dielectric_water(cos_i: f32, eta: f32) -> f32 {
    let ci = cos_i.abs().clamp(0.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - ci * ci);
    let ct = k.max(0.0).sqrt();
    let ec = eta * ci;
    let et = eta * ct;
    let rs = (ec - ct) / (ec + ct).max(1e-5);
    let rp = (et - ci) / (et + ci).max(1e-5);
    0.5 * (rs * rs + rp * rp)
}

/// Peak-normalized Henyey-Greenstein forward scattering lobe `p(cos_theta) / p(1)`.
#[inline]
#[must_use]
pub fn henyey_greenstein_peak_norm(g: f32, cos_theta: f32) -> f32 {
    let one_minus_g = 1.0 - g;
    let denom = (1.0 + g * g - 2.0 * g * cos_theta).max(1e-4);
    let r = (one_minus_g * one_minus_g) / denom;
    r * r.sqrt()
}

/// Solonenko & Mobley (2015) Jerlov `1C` diffusion (transport) attenuation `mu` (`1/m` per RGB).
///
/// Computed via `mu = sqrt(3 * a * (a + b * (1 - g_particle)))` at 600 / 550 / 450 nm with
/// Petzold marine particle asymmetry `g = 0.924`.
#[must_use]
pub fn solonenko_mobley_jerlov_1c_mu() -> [f32; 3] {
    let one_minus_g = 1.0 - IFFT_PETZOLD_PARTICLE_G;
    let mut mu = [0.0_f32; 3];
    for c in 0..3 {
        let a = IFFT_JERLOV_1C_ABSORPTION[c];
        let b = IFFT_JERLOV_1C_SCATTERING[c];
        mu[c] = (3.0 * a * (a + b * one_minus_g)).sqrt();
    }
    mu
}

/// Output of CPU Toksvig variance-preserving multi-cascade normal & roughness evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToksvigOceanNormalSample {
    /// Band-limited unit surface normal `[Nx, Ny, Nz]`.
    pub normal: [f32; 3],
    /// Accumulated band-limited height slope `[dH/dx, dH/dz]`.
    pub slope: [f32; 2],
    /// Total sub-pixel normal/slope variance folded into roughness (`lostVar`).
    pub lost_var: f32,
    /// Toksvig variance-preserving surface roughness in `[IFFT_ROUGH_FLOOR, IFFT_ROUGH_MAX]`.
    pub roughness: f32,
    /// GGX specular glitter roughness including distance spread & foam broadening.
    pub spec_roughness: f32,
}

/// Evaluate Poseidon/Toksvig variance-preserving ocean roughness (`lostVar`) from per-cascade
/// mip-sampled normals `[Nx, Ny, Nz]` and pixel world footprint.
///
/// Matches `eval_ifft_toksvig_roughness_from_textures` in [`IFFT_OCEAN_SHADING_WGSL`] 1:1.
#[must_use]
pub fn eval_toksvig_ocean_roughness(
    cascade_normals: &[[f32; 3]; IFFT_CASCADE_COUNT],
    cascade_patch_lengths: &[f32; IFFT_CASCADE_COUNT],
    footprint_m: f32,
    view_dist_m: f32,
    foam: f32,
) -> ToksvigOceanNormalSample {
    let foot = footprint_m.max(1e-3);
    let mut slope_x = 0.0_f32;
    let mut slope_z = 0.0_f32;
    let mut lost_var = 0.0_f32;

    for i in 0..IFFT_CASCADE_COUNT {
        let n = cascade_normals[i];
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let toksvig_len_var = if n_len > 1e-4 {
            ((1.0 - n_len.min(1.0)) / n_len).max(0.0)
        } else {
            0.0
        };
        let ny_safe = n[1].max(0.25);
        let sx = -n[0] / ny_safe;
        let sz = -n[2] / ny_safe;
        let w = ((cascade_patch_lengths[i] / IFFT_TOKSVIG_FEATURE_DIV) / foot).clamp(0.0, 1.0);
        slope_x += sx * w;
        slope_z += sz * w;
        lost_var += (sx * sx + sz * sz) * (1.0 - w * w) + toksvig_len_var;
    }

    let inv_len = 1.0 / (slope_x * slope_x + 1.0 + slope_z * slope_z).sqrt();
    let normal = [-slope_x * inv_len, inv_len, -slope_z * inv_len];

    let foot_term = (foot * IFFT_ROUGH_FOOT_SCALE).clamp(0.0, 1.0) * IFFT_ROUGH_FROM_FOOT;
    let roughness = (IFFT_ROUGH_FLOOR * IFFT_ROUGH_FLOOR
        + lost_var * IFFT_ROUGH_FROM_VAR
        + foot_term)
        .sqrt()
        .min(IFFT_ROUGH_MAX);

    let dist_spread =
        (view_dist_m.max(0.0) / IFFT_SPEC_SPREAD_RANGE_M).clamp(0.0, 1.0) * IFFT_SPEC_SPREAD;
    let foam_broaden = foam.clamp(0.0, 1.0) * 0.22;
    let spec_roughness = (roughness * roughness + dist_spread + foam_broaden)
        .sqrt()
        .clamp(IFFT_SPEC_ROUGH_MIN, IFFT_SPEC_ROUGH_MAX);

    ToksvigOceanNormalSample {
        normal,
        slope: [slope_x, slope_z],
        lost_var,
        roughness,
        spec_roughness,
    }
}

/// Evaluate Solonenko-Mobley Jerlov `1C` 2-tap backlit crest subsurface scatter glow (RGB).
///
/// `crest_rel_m` is the sharp-minus-wide displacement height difference `(h_sharp - h_wide)`
/// summed over the swell and mid-chop cascades (blur radius `5.0 m`), `view_dir_to_cam` points
/// surface-to-camera, and `sun_dir` points surface-to-sun. Matches
/// `eval_ifft_jerlov_1c_2tap_crest_sss` in [`IFFT_OCEAN_SHADING_WGSL`] 1:1.
#[must_use]
pub fn eval_jerlov_1c_2tap_crest_sss(
    crest_rel_m: f32,
    world_height_m: f32,
    normal: [f32; 3],
    view_dir_to_cam: [f32; 3],
    sun_dir: [f32; 3],
    sun_color: [f32; 3],
    sss_strength: f32,
) -> [f32; 3] {
    let crest_n = crest_rel_m / IFFT_SSS_DEPTH_M;
    let crest_p = 0.5 * (crest_n + (crest_n * crest_n + 0.15 * 0.15).sqrt());
    let thin_p = crest_p / (crest_p + 0.70);

    let h_n = world_height_m / 2.6;
    let lift = (h_n / (h_n.abs() + 1.3)) * 0.5 + 0.5;
    let thin = thin_p * (0.25 + 0.90 * lift);

    let n_dot_sun = normal[0] * sun_dir[0] + normal[1] * sun_dir[1] + normal[2] * sun_dir[2];
    let cos_in = (-n_dot_sun).clamp(0.0, 1.0);
    let eta_aw = 1.0 / IFFT_WATER_IOR;
    let t_in = 1.0 - fresnel_dielectric_water(cos_in, eta_aw);

    let v_dot_neg_sun = -(view_dir_to_cam[0] * sun_dir[0]
        + view_dir_to_cam[1] * sun_dir[1]
        + view_dir_to_cam[2] * sun_dir[2]);
    let fwd = henyey_greenstein_peak_norm(IFFT_SSS_FORWARD_G, v_dot_neg_sun.clamp(0.0, 1.0));

    let nov = (normal[0] * view_dir_to_cam[0]
        + normal[1] * view_dir_to_cam[1]
        + normal[2] * view_dir_to_cam[2])
        .clamp(0.0, 1.0);
    let eta2 = eta_aw * eta_aw;
    let cos_t = (1.0 - eta2 * (1.0 - nov * nov)).max(0.0).sqrt();
    let lip_d =
        (IFFT_SSS_LIP_BASE_M + (IFFT_SSS_LIP_TIP_M - IFFT_SSS_LIP_BASE_M) * thin_p) / cos_t.max(0.1);

    let mu = solonenko_mobley_jerlov_1c_mu();
    let sss = fwd * cos_in * t_in * thin * sss_strength.max(0.0) * IFFT_SSS_GAIN;
    let amp = (sss / (sss + 1.0)) * IFFT_SSS_MAX;

    [
        (-mu[0] * lip_d).exp() * sun_color[0] * amp,
        (-mu[1] * lip_d).exp() * sun_color[1] * amp,
        (-mu[2] * lip_d).exp() * sun_color[2] * amp,
    ]
}

// ============================================================================
// 3. WGSL Compute Shaders (4-Pass 3-Cascade JONSWAP Stockham IFFT Pipeline)
// ============================================================================

/// Complete WGSL source for the 3-cascade JONSWAP/Hasselmann Radix-2 IFFT ocean pipeline.
///
/// Entry points:
/// 1. `cs_init_h0_spectrum` — Box-Muller Gaussian `h0(k)` weighted by JONSWAP + Hasselmann + TMA.
/// 2. `cs_time_evolve_spectrum` — Finite-depth dispersion, quartic `chop(k)` lowpass, crest lean (`0.62`), and 8-field packing.
/// 3. `cs_stockham_ifft_horizontal` — Coalesced in-place shared-memory row IFFT (`256` threads, `K` rows/workgroup).
/// 4. `cs_stockham_ifft_vertical` — Coalesced in-place tiled shared-memory column IFFT (`K = 8` @ `N <= 128`, `K = 4` @ `N = 256`).
/// 5. `cs_merge_displacement_normal_foam` — Sign shift `(-1)^(x+y)`, exact normals, analytic `lambda_min` foam with 4-tap `±0.5` tent blur & `0.03 * U10` wind drift into `R16Float` history.
/// 6. `cs_downsample_ocean_mip` — Single-level `2x2` box-filter mip downsample fallback.
/// 7. `cs_extract_readback_fields` — On-demand exact `f32` readback extraction for [`IfftOceanGpu::readback_cascade_fields`].
///
///Note: `cs_ocean_downsample_chain` lives in [`IFFT_OCEAN_MIP_CHAIN_WGSL`] so this FFT module
/// allocates ONLY `s_tile` (`8,192 B` `<= 8 KB` Metal threadgroup limit).
pub const IFFT_OCEAN_WGSL: &str = r#"
const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const MAX_FFT_SIZE: u32 = 256u;
const CHOP_FALLOFF: f32 = 0.28;
const CHOP_FLOOR: f32 = 0.20;
const CHOP_LEAN: f32 = 0.62;
const FOAM_DRIFT_FRACTION: f32 = 0.03;
const FOAM_SPREAD_RATE: f32 = 1.32;
const FOAM_BLUR_W_MAX: f32 = 0.30;
const FOAM_INJECT_GAIN: f32 = 1.048;
const FOAM_TAU_FLOOR: f32 = 0.001;
const FOAM_TAU_STEPS: f32 = 1500.0;
const FOAM_HISTORY_MAX: f32 = 8.0;

struct CascadeParams {
    length_k_chop: vec4<f32>,
    scale_seed_pad: vec4<f32>,
}

struct OceanUniforms {
    grid: vec4<u32>,
    wind_fetch_swell: vec4<f32>,
    env_foam: vec4<f32>,
    time_gamma: vec4<f32>,
    cascades: array<CascadeParams, 3>,
}

@group(0) @binding(0) var<uniform> params: OceanUniforms;

// Pass 1 output / Pass 2 input: (h0.re, h0.im, omega, k_len)
@group(0) @binding(1) var<storage, read_write> h0_spectrum_rw: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> h0_spectrum_ro: array<vec4<f32>>;

// Pass 2 output / Pass 3a & 3b in-place FFT buffer: 6 packed slices (2 per cascade) of vec4<f32> = 2 complex numbers
@group(0) @binding(3) var<storage, read_write> spectrum_packed_rw: array<vec4<f32>>;

// Pass 4 & on-demand readback inputs/outputs
@group(0) @binding(6) var<storage, read> spectrum_final_ro: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> displacement_buf: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> normal_foam_buf: array<vec4<f32>>;
@group(0) @binding(10) var displacement_tex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(11) var normal_foam_tex: texture_storage_2d_array<rgba16float, write>;

// Pass 5: 2x2 mipmap downsample inputs & outputs (mip 0 -> mips 1..=4 across all 3 array layers)
@group(0) @binding(12) var src_displacement_mip: texture_2d_array<f32>;
@group(0) @binding(13) var src_normal_foam_mip: texture_2d_array<f32>;
@group(0) @binding(14) var dst_displacement_mip: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(15) var dst_normal_foam_mip: texture_storage_2d_array<rgba16float, write>;

// Pass 4 ping-pong foam history textures for 4-tap +-0.5 texel spatial tent blur + 0.03*U10 drift
@group(0) @binding(16) var foam_hist_src: texture_2d_array<f32>;
@group(0) @binding(17) var foam_hist_dst: texture_storage_2d_array<r16float, write>;
@group(0) @binding(18) var foam_hist_sampler: sampler;

// Shared memory for coalesced in-place tiled 1D IFFT (8 KB = 512 x vec4<f32>, high occupancy on Metal/WebGPU)
var<workgroup> s_tile: array<vec4<f32>, 512>;

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_uniform01(seed: u32) -> f32 {
    return (f32(pcg_hash(seed)) + 0.5) * (1.0 / 4294967296.0);
}

fn box_muller_gaussian(x: u32, y: u32, cascade: u32, seed_offset: f32) -> vec2<f32> {
    let base = (x + 1u) * 1973u + (y + 1u) * 9277u + (cascade + 1u) * 26699u + u32(seed_offset) * 104729u;
    let u1 = clamp(rand_uniform01(base), 1e-6, 1.0 - 1e-6);
    let u2 = rand_uniform01(base ^ 0x9e3779b9u);
    let r = sqrt(-2.0 * log(u1));
    let phi = TAU * u2;
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_conj(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x, -a.y);
}

// Multiply a complex number by +i: i * (a + i b) = (-b, a)
fn c_mul_i(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.y, a.x);
}

fn jonswap_eval(omega: f32, wind_u: f32, fetch_m: f32, gamma: f32, g: f32) -> f32 {
    if (omega <= 1e-5) {
        return 0.0;
    }
    let alpha = clamp(0.076 * pow((wind_u * wind_u) / (fetch_m * g), 0.22), 0.001, 0.12);
    let omega_p = 22.0 * pow((g * g) / (wind_u * fetch_m), 1.0 / 3.0);
    let sigma = select(0.09, 0.07, omega <= omega_p);
    let rel = (omega - omega_p) / (sigma * omega_p);
    let peak_exp = exp(-0.5 * rel * rel);
    let r = omega_p / omega;
    let r2 = r * r;
    let pm_exp = exp(-1.25 * r2 * r2);
    let omega2 = omega * omega;
    let omega5 = omega2 * omega2 * omega;
    return max((alpha * g * g / omega5) * pm_exp * pow(gamma, peak_exp), 0.0);
}

fn tma_attenuation(omega: f32, depth_m: f32, g: f32) -> f32 {
    let omega_h = omega * sqrt(depth_m / g);
    if (omega_h <= 1.0) {
        return 0.5 * omega_h * omega_h;
    }
    if (omega_h < 2.0) {
        let t = 2.0 - omega_h;
        return 1.0 - 0.5 * t * t;
    }
    return 1.0;
}

fn hasselmann_spread(theta_rel: f32, omega: f32, omega_p: f32, wind_u: f32, swell: f32, g: f32) -> f32 {
    let ratio = max(omega / max(omega_p, 1e-5), 1e-4);
    var s_base: f32;
    if (ratio < 1.0) {
        s_base = 6.97 * pow(ratio, 4.06);
    } else {
        let exp_term = clamp(-2.33 - 1.45 * ((wind_u * omega_p / g) - 1.17), -8.0, -0.5);
        s_base = 9.77 * pow(ratio, exp_term);
    }
    let s_swell = 16.0 * tanh(1.0 / ratio) * swell * swell;
    let s = clamp(s_base + s_swell, 0.5, 64.0);
    let q_s = (0.5 / sqrt(PI)) * sqrt(s + 0.25 + 1.0 / (32.0 * (s + 0.5)));
    let c = abs(cos(0.5 * theta_rel));
    return q_s * pow(c, 2.0 * s);
}

// ============================================================================
// Pass 1: Initialize Stationary JONSWAP + Hasselmann h0(k) Spectrum
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_init_h0_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid.x;
    let cascade = gid.z;
    if (gid.x >= n || gid.y >= n || cascade >= params.grid.z) {
        return;
    }

    let c = params.cascades[cascade];
    let patch_len = c.length_k_chop.x;
    let k_min = c.length_k_chop.y;
    let k_max = c.length_k_chop.z;
    let amp_scale = c.scale_seed_pad.x;
    let seed_offset = c.scale_seed_pad.y;

    let half_n = i32(n / 2u);
    let nx = f32(i32(gid.x) - half_n);
    let nz = f32(i32(gid.y) - half_n);
    let dk = TAU / patch_len;
    let kx = nx * dk;
    let kz = nz * dk;
    let k_len = sqrt(kx * kx + kz * kz);

    let idx = cascade * n * n + gid.y * n + gid.x;

    // Exclude DC and frequencies outside this cascade's non-overlapping [k_min, k_max) band
    if (k_len < max(k_min, 1e-5) || k_len >= k_max) {
        h0_spectrum_rw[idx] = vec4<f32>(0.0, 0.0, 0.0, k_len);
        return;
    }

    let wind_u = params.wind_fetch_swell.x;
    let wind_dir = params.wind_fetch_swell.y;
    let fetch_m = params.wind_fetch_swell.z;
    let swell = params.wind_fetch_swell.w;
    let depth_m = params.env_foam.x;
    let g = params.env_foam.y;
    let gamma = params.time_gamma.z;

    // Finite-depth dispersion: omega = sqrt(g * k * tanh(k * depth))
    let kd = min(k_len * depth_m, 20.0);
    let th = tanh(kd);
    let omega = max(sqrt(g * k_len * th), 1e-5);
    let ch = cosh(kd);
    let sech2 = 1.0 / (ch * ch);
    let d_omega_dk = g * (th + kd * sech2) / (2.0 * omega);

    let omega_p = 22.0 * pow((g * g) / (wind_u * fetch_m), 1.0 / 3.0);
    let s_1d = jonswap_eval(omega, wind_u, fetch_m, gamma, g) * tma_attenuation(omega, depth_m, g);

    let theta_k = atan2(kz, kx);
    let theta_rel = theta_k - wind_dir;
    let d_dir = hasselmann_spread(theta_rel, omega, omega_p, wind_u, swell, g);

    // 2D wavenumber spectral density S(k) = S(omega) * D(theta) * (d_omega / dk) / k
    let s_2d = max(s_1d * d_dir * (d_omega_dk / k_len), 0.0);
    // E|h0|^2 = S(k) dk^2 / 2: the update pass sums h0(k) and conj(h0(-k)), so each
    // wavevector then carries S(k) dk^2 of height variance (Tessendorf 2001, eq. 42).
    let amp = amp_scale * sqrt(0.25 * s_2d) * dk;
    let gauss = box_muller_gaussian(gid.x, gid.y, cascade, seed_offset);

    h0_spectrum_rw[idx] = vec4<f32>(gauss.x * amp, gauss.y * amp, omega, k_len);
}

fn quartic_chop_lowpass(k_len: f32) -> f32 {
    let r = max(k_len, 0.0) / CHOP_FALLOFF;
    let r2 = r * r;
    let r4 = r2 * r2;
    return CHOP_FLOOR + (1.0 - CHOP_FLOOR) / (1.0 + r4);
}

fn crest_lean_weight(k_hat: vec2<f32>, wind_dir: f32, chop: f32) -> f32 {
    let wind_hat = vec2<f32>(cos(wind_dir), sin(wind_dir));
    return dot(k_hat, wind_hat) * CHOP_LEAN * chop;
}

fn analytic_jacobian_lambda_min(jxx: f32, jzz: f32, jxz: f32) -> f32 {
    let half_tr = 0.5 * (jxx + jzz);
    let diff = jxx - jzz;
    let disc = 0.5 * sqrt(diff * diff + 4.0 * jxz * jxz);
    return half_tr - disc;
}

// ============================================================================
// Pass 2: Time-Evolve Spectrum & Pack 8 Hermitian Fields into 2 vec4<f32> Slices
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_time_evolve_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid.x;
    let cascade = gid.z;
    if (gid.x >= n || gid.y >= n || cascade >= params.grid.z) {
        return;
    }

    let n2 = n * n;
    let base_c = cascade * n2;
    let idx = base_c + gid.y * n + gid.x;
    let cx = (n - gid.x) % n;
    let cy = (n - gid.y) % n;
    let conj_idx = base_c + cy * n + cx;

    let h0_pos = h0_spectrum_ro[idx];
    let h0_neg = h0_spectrum_ro[conj_idx];

    let omega = h0_pos.z;
    let t = params.time_gamma.x;
    let phase = omega * t;
    // Propagate waves downwind along +wind_dir: h(k, t) = h0(k) e^(-i*w*t) + conj(h0(-k)) e^(+i*w*t)
    let exp_pos = vec2<f32>(cos(phase), -sin(phase));
    let exp_neg = vec2<f32>(exp_pos.x, -exp_pos.y);

    // Conjugate-symmetric height spectrum h(k, t)
    let h_k = c_mul(h0_pos.xy, exp_pos) + c_mul(c_conj(h0_neg.xy), exp_neg);

    let patch_len = params.cascades[cascade].length_k_chop.x;
    let half_n = i32(n / 2u);
    let dk = TAU / patch_len;
    let kx = f32(i32(gid.x) - half_n) * dk;
    let kz = f32(i32(gid.y) - half_n) * dk;
    let k_len = sqrt(kx * kx + kz * kz);
    let inv_k = select(0.0, 1.0 / k_len, k_len > 1e-6);
    let k_hat = vec2<f32>(kx * inv_k, kz * inv_k);

    // Quartic chop(k) lowpass + downwind fore-aft crest lean (chopLean = 0.62)
    let chop = quartic_chop_lowpass(k_len);
    let lean = crest_lean_weight(k_hat, params.wind_fetch_swell.y, chop);
    let hc = c_mul(h_k, vec2<f32>(lean, chop));
    let ihc = c_mul_i(hc);

    // Horizontal displacements: (lean + i * chop) * (k_a / k) * h(k, t)
    let dx_k = hc * k_hat.x;
    let dz_k = hc * k_hat.y;

    // Analytical height slopes: i * k_a * h(k, t)
    let ih = c_mul_i(h_k);
    let dh_dx_k = ih * kx;
    let dh_dz_k = ih * kz;

    // Exact analytical horizontal displacement derivatives: i * k_a * d_b(k, t)
    let ddx_dx_k = ihc * (kx * k_hat.x);
    let ddz_dz_k = ihc * (kz * k_hat.y);
    let ddx_dz_k = ihc * (kx * k_hat.y);

    // Pack 2 Hermitian-symmetric real fields per complex number: C = A + i * B -> IFFT(C) = A_real + i * B_real
    let packed_h_dx = h_k + c_mul_i(dx_k);
    let packed_dz_dhx = dz_k + c_mul_i(dh_dx_k);
    let packed_dhz_ddxx = dh_dz_k + c_mul_i(ddx_dx_k);
    let packed_ddzz_ddxz = ddz_dz_k + c_mul_i(ddx_dz_k);

    let slice0 = (cascade * 2u) * n2 + gid.y * n + gid.x;
    let slice1 = (cascade * 2u + 1u) * n2 + gid.y * n + gid.x;
    spectrum_packed_rw[slice0] = vec4<f32>(packed_h_dx, packed_dz_dhx);
    spectrum_packed_rw[slice1] = vec4<f32>(packed_dhz_ddxx, packed_ddzz_ddxz);
}

// ============================================================================
// Pass 3a & 3b: Coalesced In-Place Shared-Memory Radix-4/2 IFFT (8 KB tile, 128 threads)
// ============================================================================
const INV_SQRT2: f32 = 0.70710678118654752440;

fn stage2_twiddle(j: u32) -> vec2<f32> {
    // Exact twiddles for m = 4 (j in 0..4): exp(+i * pi * j / 4)
    switch (j) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(INV_SQRT2, INV_SQRT2); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        default: { return vec2<f32>(-INV_SQRT2, INV_SQRT2); }
    }
}

@compute @workgroup_size(128, 1, 1)
fn cs_stockham_ifft_horizontal(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = params.grid.x;
    let log2_n = params.grid.y;
    let half_n = n >> 1u;
    let k_rows = select(select(4u, 8u, n == 64u), 2u, n == 256u);
    let total_elems_tile = k_rows << log2_n;
    let total_butterflies = total_elems_tile >> 1u;
    let total_r4 = total_elems_tile >> 2u;
    let slice = wid.z;
    let row_base = wid.y * k_rows;
    let row_mask = n - 1u;
    let half_mask = half_n - 1u;
    let bitrev_shift = 32u - log2_n;
    let buf_len = arrayLength(&spectrum_packed_rw);

    for (var idx: u32 = lid.x; idx < total_elems_tile; idx = idx + 128u) {
        let local_row = idx >> log2_n;
        let col = idx & row_mask;
        let g_idx = (slice * n + (row_base + local_row)) * n + col;
        if (g_idx < buf_len) {
            let br_col = reverseBits(col) >> bitrev_shift;
            s_tile[(local_row << log2_n) + br_col] = spectrum_packed_rw[g_idx];
        }
    }
    workgroupBarrier();

    // Fused Stages 0 + 1 (Radix-4, zero trig, zero intermediate barrier)
    if (lid.x < total_r4) {
        let base4 = lid.x << 2u;
        let x0 = s_tile[base4];
        let x1 = s_tile[base4 + 1u];
        let x2 = s_tile[base4 + 2u];
        let x3 = s_tile[base4 + 3u];

        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        let ia3 = vec4<f32>(-a3.y, a3.x, -a3.w, a3.z);

        s_tile[base4] = a0 + a2;
        s_tile[base4 + 1u] = a1 + ia3;
        s_tile[base4 + 2u] = a0 - a2;
        s_tile[base4 + 3u] = a1 - ia3;
    }
    workgroupBarrier();

    // Stage 2 (m = 4, exact lookup twiddles, zero trig)
    if (log2_n > 2u) {
        let shift_r = log2_n - 1u;
        for (var b: u32 = lid.x; b < total_butterflies; b = b + 128u) {
            let local_row = b >> shift_r;
            let tid_row = b & half_mask;
            let j = tid_row & 3u;
            let k = tid_row >> 2u;
            let row_off = local_row << log2_n;
            let i0 = row_off + (k << 3u) + j;
            let i1 = i0 + 4u;

            let w = stage2_twiddle(j);
            let u = s_tile[i0];
            let v_raw = s_tile[i1];
            let v = vec4<f32>(c_mul(v_raw.xy, w), c_mul(v_raw.zw, w));
            s_tile[i0] = u + v;
            s_tile[i1] = u - v;
        }
        workgroupBarrier();
    }

    // Remaining Radix-2 stages (3 .. log2_n)
    for (var stage: u32 = 3u; stage < log2_n; stage = stage + 1u) {
        let m = 1u << stage;
        let j_mask = m - 1u;
        let pi_over_m = PI / f32(m);
        for (var b: u32 = lid.x; b < total_butterflies; b = b + 128u) {
            let local_row = b >> (log2_n - 1u);
            let tid_row = b & half_mask;
            let j = tid_row & j_mask;
            let k = tid_row >> stage;
            let row_off = local_row << log2_n;
            let i0 = row_off + (k << (stage + 1u)) + j;
            let i1 = i0 + m;

            let angle = pi_over_m * f32(j);
            let w = vec2<f32>(cos(angle), sin(angle));

            let u = s_tile[i0];
            let v_raw = s_tile[i1];
            let v = vec4<f32>(c_mul(v_raw.xy, w), c_mul(v_raw.zw, w));
            s_tile[i0] = u + v;
            s_tile[i1] = u - v;
        }
        workgroupBarrier();
    }

    for (var idx: u32 = lid.x; idx < total_elems_tile; idx = idx + 128u) {
        let local_row = idx >> log2_n;
        let col = idx & row_mask;
        let g_idx = (slice * n + (row_base + local_row)) * n + col;
        if (g_idx < buf_len) {
            spectrum_packed_rw[g_idx] = s_tile[idx];
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn cs_stockham_ifft_vertical(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = params.grid.x;
    let log2_n = params.grid.y;
    let k_cols = select(select(4u, 8u, n == 64u), 2u, n == 256u);
    let log2_k = select(select(2u, 3u, n == 64u), 1u, n == 256u);
    let col_mask = k_cols - 1u;

    let slice = wid.z;
    let col_base = wid.x << log2_k;
    let slice_base = slice * n * n;
    let total_elems_tile = n << log2_k;
    let total_butterflies = total_elems_tile >> 1u;
    let total_r4 = total_elems_tile >> 2u;
    let bitrev_shift = 32u - log2_n;

    for (var idx: u32 = lid.x; idx < total_elems_tile; idx = idx + 128u) {
        let row = idx >> log2_k;
        let local_col = idx & col_mask;
        let br_row = reverseBits(row) >> bitrev_shift;
        s_tile[(br_row << log2_k) + local_col] =
            spectrum_packed_rw[slice_base + row * n + col_base + local_col];
    }
    workgroupBarrier();

    // Fused Stages 0 + 1 (Radix-4 across K columns, zero trig)
    if (lid.x < total_r4) {
        let q = lid.x >> log2_k;
        let local_col = lid.x & col_mask;
        let r0 = q << 2u;
        let i0 = (r0 << log2_k) + local_col;
        let i1 = i0 + k_cols;
        let i2 = i1 + k_cols;
        let i3 = i2 + k_cols;

        let x0 = s_tile[i0];
        let x1 = s_tile[i1];
        let x2 = s_tile[i2];
        let x3 = s_tile[i3];

        let a0 = x0 + x1;
        let a1 = x0 - x1;
        let a2 = x2 + x3;
        let a3 = x2 - x3;
        let ia3 = vec4<f32>(-a3.y, a3.x, -a3.w, a3.z);

        s_tile[i0] = a0 + a2;
        s_tile[i1] = a1 + ia3;
        s_tile[i2] = a0 - a2;
        s_tile[i3] = a1 - ia3;
    }
    workgroupBarrier();

    // Stage 2 (m = 4, exact lookup twiddles, zero trig)
    if (log2_n > 2u) {
        let stride4 = 4u << log2_k;
        for (var b: u32 = lid.x; b < total_butterflies; b = b + 128u) {
            let b_row = b >> log2_k;
            let local_col = b & col_mask;
            let j = b_row & 3u;
            let k = b_row >> 2u;
            let r0 = (k << 3u) + j;
            let i0 = (r0 << log2_k) + local_col;
            let i1 = i0 + stride4;

            let w = stage2_twiddle(j);
            let u = s_tile[i0];
            let v_raw = s_tile[i1];
            let v = vec4<f32>(c_mul(v_raw.xy, w), c_mul(v_raw.zw, w));
            s_tile[i0] = u + v;
            s_tile[i1] = u - v;
        }
        workgroupBarrier();
    }

    // Remaining Radix-2 stages (3 .. log2_n)
    for (var stage: u32 = 3u; stage < log2_n; stage = stage + 1u) {
        let m = 1u << stage;
        let j_mask = m - 1u;
        let pi_over_m = PI / f32(m);
        for (var b: u32 = lid.x; b < total_butterflies; b = b + 128u) {
            let b_row = b >> log2_k;
            let local_col = b & col_mask;
            let j = b_row & j_mask;
            let k = b_row >> stage;
            let r0 = (k << (stage + 1u)) + j;
            let r1 = r0 + m;

            let i0 = (r0 << log2_k) + local_col;
            let i1 = (r1 << log2_k) + local_col;

            let angle = pi_over_m * f32(j);
            let w = vec2<f32>(cos(angle), sin(angle));

            let u = s_tile[i0];
            let v_raw = s_tile[i1];
            let v = vec4<f32>(c_mul(v_raw.xy, w), c_mul(v_raw.zw, w));
            s_tile[i0] = u + v;
            s_tile[i1] = u - v;
        }
        workgroupBarrier();
    }

    for (var idx: u32 = lid.x; idx < total_elems_tile; idx = idx + 128u) {
        let row = idx >> log2_k;
        let local_col = idx & col_mask;
        spectrum_packed_rw[slice_base + row * n + col_base + local_col] = s_tile[idx];
    }
}

// ============================================================================
// Pass 4: Sign Shift, Exact Displacement, Analytical Normal & Jacobian Foam
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_merge_displacement_normal_foam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid.x;
    let cascade = gid.z;
    if (gid.x >= n || gid.y >= n || cascade >= params.grid.z) {
        return;
    }

    let n2 = n * n;
    let local_idx = gid.y * n + gid.x;
    let slice0_idx = (cascade * 2u) * n2 + local_idx;
    let slice1_idx = (cascade * 2u + 1u) * n2 + local_idx;

    // Centered-frequency sign shift (-1)^(x + y)
    let sign = select(1.0, -1.0, ((gid.x + gid.y) & 1u) != 0u);
    let ab = spectrum_final_ro[slice0_idx] * sign;
    let cd = spectrum_final_ro[slice1_idx] * sign;

    let h = ab.x;
    let dx = ab.y;
    let dz = ab.z;
    let dh_dx = ab.w;

    let dh_dz = cd.x;
    let ddx_dx = cd.y;
    let ddz_dz = cd.z;
    let ddx_dz = cd.w;

    let lambda = params.cascades[cascade].length_k_chop.w;
    let patch_len = params.cascades[cascade].length_k_chop.x;
    let wind_u = params.wind_fetch_swell.x;
    let wind_dir = params.wind_fetch_swell.y;
    let foam_threshold = params.env_foam.z;
    let foam_decay_rate = params.env_foam.w;
    let dt = params.time_gamma.y;

    // Analytic minimum eigenvalue lambda_min of the symmetric 2x2 horizontal deformation Jacobian
    let jxx = 1.0 + lambda * ddx_dx;
    let jzz = 1.0 + lambda * ddz_dz;
    let jxz = lambda * ddx_dz;
    let lambda_min = analytic_jacobian_lambda_min(jxx, jzz, jxz);

    // Exact analytical surface normal: normalize(-dH/dx, 1.0, -dH/dz)
    let normal = normalize(vec3<f32>(-dh_dx, 1.0, -dh_dz));

    // Semi-Lagrangian 0.03 * U10 downwind drift + 4-tap +-0.5 texel spatial tent blur
    let drift_vel = vec2<f32>(cos(wind_dir), sin(wind_dir)) * (FOAM_DRIFT_FRACTION * wind_u);
    let tx = 1.0 / f32(n);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5)) * tx
        - (drift_vel * dt) / max(patch_len, 1.0);
    let l_i = i32(cascade);
    let t_center = textureSampleLevel(foam_hist_src, foam_hist_sampler, uv, l_i, 0.0).x;
    let t_pp = textureSampleLevel(foam_hist_src, foam_hist_sampler, uv + vec2<f32>( 0.5 * tx,  0.5 * tx), l_i, 0.0).x;
    let t_np = textureSampleLevel(foam_hist_src, foam_hist_sampler, uv + vec2<f32>(-0.5 * tx,  0.5 * tx), l_i, 0.0).x;
    let t_pn = textureSampleLevel(foam_hist_src, foam_hist_sampler, uv + vec2<f32>( 0.5 * tx, -0.5 * tx), l_i, 0.0).x;
    let t_nn = textureSampleLevel(foam_hist_src, foam_hist_sampler, uv + vec2<f32>(-0.5 * tx, -0.5 * tx), l_i, 0.0).x;
    let f_tent = 0.25 * (t_pp + t_np + t_pn + t_nn);
    let blur_w = min(dt * FOAM_SPREAD_RATE, FOAM_BLUR_W_MAX);
    let prev_foam = mix(t_center, f_tent, blur_w);

    // Cascade-period-scaled exponential decay with f16 round-to-nearest stall & dt=0 pause guards
    let tau_base = select(1e6, 1.0 / max(foam_decay_rate, 1e-5), foam_decay_rate > 1e-5);
    let tau_scale = sqrt(max(patch_len, 1.0) / 144.0);
    let tau_eff = max(min(tau_base * tau_scale, dt * FOAM_TAU_STEPS), FOAM_TAU_FLOOR);
    let decay = select(exp(-dt / tau_eff), 1.0, foam_decay_rate <= 0.0 || dt <= 0.0);

    // time_gamma.w = foam_sharpness (0 from older hosts packing their own uniforms = 1)
    let foam_gain = FOAM_INJECT_GAIN * select(1.0, params.time_gamma.w, params.time_gamma.w > 0.0);
    let foam_inj = max((foam_threshold - lambda_min) * foam_gain, 0.0);
    let foam_acc = min(max(prev_foam * decay, foam_inj), FOAM_HISTORY_MAX);
    let foam = clamp(foam_acc, 0.0, 1.0);

    let disp_val = vec4<f32>(lambda * dx, h, lambda * dz, lambda_min);
    let nf_val = vec4<f32>(normal, foam);

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(displacement_tex, coord, l_i, disp_val);
    textureStore(normal_foam_tex, coord, l_i, nf_val);
    textureStore(foam_hist_dst, coord, l_i, vec4<f32>(foam_acc, 0.0, 0.0, 1.0));
}

// ============================================================================
// On-Demand CPU Readback Helper (Exact f32 Displacement, Normal & Foam)
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_extract_readback_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid.x;
    let cascade = gid.z;
    if (gid.x >= n || gid.y >= n || cascade >= params.grid.z) {
        return;
    }

    let n2 = n * n;
    let local_idx = gid.y * n + gid.x;
    let slice0_idx = (cascade * 2u) * n2 + local_idx;
    let slice1_idx = (cascade * 2u + 1u) * n2 + local_idx;

    let sign = select(1.0, -1.0, ((gid.x + gid.y) & 1u) != 0u);
    let ab = spectrum_final_ro[slice0_idx] * sign;
    let cd = spectrum_final_ro[slice1_idx] * sign;

    let h = ab.x;
    let dx = ab.y;
    let dz = ab.z;
    let dh_dx = ab.w;
    let dh_dz = cd.x;
    let ddx_dx = cd.y;
    let ddz_dz = cd.z;
    let ddx_dz = cd.w;

    let lambda = params.cascades[cascade].length_k_chop.w;
    let jxx = 1.0 + lambda * ddx_dx;
    let jzz = 1.0 + lambda * ddz_dz;
    let jxz = lambda * ddx_dz;
    let lambda_min = analytic_jacobian_lambda_min(jxx, jzz, jxz);
    let normal = normalize(vec3<f32>(-dh_dx, 1.0, -dh_dz));
    let foam_acc = textureLoad(foam_hist_src, vec2<i32>(i32(gid.x), i32(gid.y)), i32(cascade), 0).x;
    let foam = clamp(foam_acc, 0.0, 1.0);

    let out_idx = cascade * n2 + local_idx;
    displacement_buf[out_idx] = vec4<f32>(lambda * dx, h, lambda * dz, lambda_min);
    normal_foam_buf[out_idx] = vec4<f32>(normal, foam);
}

fn mip_renorm_nf(nf_avg: vec4<f32>) -> vec4<f32> {
    let n_len2 = dot(nf_avg.xyz, nf_avg.xyz);
    let n_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        nf_avg.xyz * inverseSqrt(max(n_len2, 1e-8)),
        n_len2 > 1e-8
    );
    return vec4<f32>(n_norm, clamp(nf_avg.w, 0.0, 1.0));
}

// ============================================================================
// Pass 5b: Single-Level 2x2 Box-Filter Mipmap Downsample Fallback
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_downsample_ocean_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dim = textureDimensions(dst_displacement_mip);
    let layer = gid.z;
    let num_layers = textureNumLayers(dst_displacement_mip);
    if (gid.x >= dst_dim.x || gid.y >= dst_dim.y || layer >= num_layers) {
        return;
    }

    let src_dim = vec2<i32>(textureDimensions(src_displacement_mip, 0));
    let sx0 = min(i32(gid.x * 2u), src_dim.x - 1);
    let sy0 = min(i32(gid.y * 2u), src_dim.y - 1);
    let sx1 = min(sx0 + 1, src_dim.x - 1);
    let sy1 = min(sy0 + 1, src_dim.y - 1);
    let l = i32(layer);

    let d00 = textureLoad(src_displacement_mip, vec2<i32>(sx0, sy0), l, 0);
    let d10 = textureLoad(src_displacement_mip, vec2<i32>(sx1, sy0), l, 0);
    let d01 = textureLoad(src_displacement_mip, vec2<i32>(sx0, sy1), l, 0);
    let d11 = textureLoad(src_displacement_mip, vec2<i32>(sx1, sy1), l, 0);
    let disp_avg = 0.25 * (d00 + d10 + d01 + d11);

    let nf00 = textureLoad(src_normal_foam_mip, vec2<i32>(sx0, sy0), l, 0);
    let nf10 = textureLoad(src_normal_foam_mip, vec2<i32>(sx1, sy0), l, 0);
    let nf01 = textureLoad(src_normal_foam_mip, vec2<i32>(sx0, sy1), l, 0);
    let nf11 = textureLoad(src_normal_foam_mip, vec2<i32>(sx1, sy1), l, 0);
    let nf_avg = mip_renorm_nf(0.25 * (nf00 + nf10 + nf01 + nf11));

    let dst_coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(dst_displacement_mip, dst_coord, l, disp_avg);
    textureStore(dst_normal_foam_mip, dst_coord, l, nf_avg);
}
"#;

/// Separate WGSL compute shader for single-pass shared-memory 4-level mip pyramid reduction
/// (`cs_ocean_downsample_chain`, `2,048 B` workgroup memory). Split from [`IFFT_OCEAN_WGSL`]
/// so the FFT module stays `<= 8,192 B` (`s_tile` only) on Apple Metal.
pub const IFFT_OCEAN_MIP_CHAIN_WGSL: &str = r#"
@group(0) @binding(12) var src_displacement_mip: texture_2d_array<f32>;
@group(0) @binding(13) var src_normal_foam_mip: texture_2d_array<f32>;
@group(0) @binding(14) var dst_displacement_mip: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(15) var dst_normal_foam_mip: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(19) var dst_disp_mip2: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(20) var dst_nf_mip2: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(21) var dst_disp_mip3: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(22) var dst_nf_mip3: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(23) var dst_disp_mip4: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(24) var dst_nf_mip4: texture_storage_2d_array<rgba16float, write>;

// Shared memory for single-pass 4-level mip pyramid reduction (2 KB total)
var<workgroup> s_mip_disp: array<vec4<f32>, 64>;
var<workgroup> s_mip_nf: array<vec4<f32>, 64>;

fn mip_renorm_nf(nf_avg: vec4<f32>) -> vec4<f32> {
    let n_len2 = dot(nf_avg.xyz, nf_avg.xyz);
    let n_norm = select(
        vec3<f32>(0.0, 1.0, 0.0),
        nf_avg.xyz * inverseSqrt(max(n_len2, 1e-8)),
        n_len2 > 1e-8
    );
    return vec4<f32>(n_norm, clamp(nf_avg.w, 0.0, 1.0));
}

// ============================================================================
// Pass 5a: Single-Pass Shared-Memory Mip Pyramid (mip 0 -> mips 1..=4, 16x16 tiles)
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_ocean_downsample_chain(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let layer = wid.z;
    let num_layers = textureNumLayers(dst_displacement_mip);
    if (layer >= num_layers) {
        return;
    }

    let l = i32(layer);
    let lx = lid.x;
    let ly = lid.y;
    let src_dim = vec2<i32>(textureDimensions(src_displacement_mip, 0));
    let dst1_dim = textureDimensions(dst_displacement_mip);

    // Level 1: 8x8 texels per 16x16 mip-0 tile
    let m1_x = wid.x * 8u + lx;
    let m1_y = wid.y * 8u + ly;
    var d1 = vec4<f32>(0.0);
    var nf1 = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    if (m1_x < dst1_dim.x && m1_y < dst1_dim.y) {
        let sx0 = min(i32(m1_x * 2u), src_dim.x - 1);
        let sy0 = min(i32(m1_y * 2u), src_dim.y - 1);
        let sx1 = min(sx0 + 1, src_dim.x - 1);
        let sy1 = min(sy0 + 1, src_dim.y - 1);

        let d00 = textureLoad(src_displacement_mip, vec2<i32>(sx0, sy0), l, 0);
        let d10 = textureLoad(src_displacement_mip, vec2<i32>(sx1, sy0), l, 0);
        let d01 = textureLoad(src_displacement_mip, vec2<i32>(sx0, sy1), l, 0);
        let d11 = textureLoad(src_displacement_mip, vec2<i32>(sx1, sy1), l, 0);
        d1 = 0.25 * (d00 + d10 + d01 + d11);

        let nf00 = textureLoad(src_normal_foam_mip, vec2<i32>(sx0, sy0), l, 0);
        let nf10 = textureLoad(src_normal_foam_mip, vec2<i32>(sx1, sy0), l, 0);
        let nf01 = textureLoad(src_normal_foam_mip, vec2<i32>(sx0, sy1), l, 0);
        let nf11 = textureLoad(src_normal_foam_mip, vec2<i32>(sx1, sy1), l, 0);
        nf1 = mip_renorm_nf(0.25 * (nf00 + nf10 + nf01 + nf11));

        let coord1 = vec2<i32>(i32(m1_x), i32(m1_y));
        textureStore(dst_displacement_mip, coord1, l, d1);
        textureStore(dst_normal_foam_mip, coord1, l, nf1);
    }
    let sm_idx = ly * 8u + lx;
    s_mip_disp[sm_idx] = d1;
    s_mip_nf[sm_idx] = nf1;
    workgroupBarrier();

    // Level 2: 4x4 texels
    var d_acc = vec4<f32>(0.0);
    var nf_acc = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    if (lx < 4u && ly < 4u) {
        let i00 = (ly * 2u) * 8u + (lx * 2u);
        let i10 = i00 + 1u;
        let i01 = i00 + 8u;
        let i11 = i01 + 1u;
        d_acc = 0.25 * (s_mip_disp[i00] + s_mip_disp[i10] + s_mip_disp[i01] + s_mip_disp[i11]);
        nf_acc = mip_renorm_nf(0.25 * (s_mip_nf[i00] + s_mip_nf[i10] + s_mip_nf[i01] + s_mip_nf[i11]));
        let dst2_dim = textureDimensions(dst_disp_mip2);
        let m2_x = wid.x * 4u + lx;
        let m2_y = wid.y * 4u + ly;
        if (m2_x < dst2_dim.x && m2_y < dst2_dim.y) {
            let coord2 = vec2<i32>(i32(m2_x), i32(m2_y));
            textureStore(dst_disp_mip2, coord2, l, d_acc);
            textureStore(dst_nf_mip2, coord2, l, nf_acc);
        }
    }
    workgroupBarrier();
    if (lx < 4u && ly < 4u) {
        let idx2 = ly * 4u + lx;
        s_mip_disp[idx2] = d_acc;
        s_mip_nf[idx2] = nf_acc;
    }
    workgroupBarrier();

    // Level 3: 2x2 texels
    if (lx < 2u && ly < 2u) {
        let i00 = (ly * 2u) * 4u + (lx * 2u);
        let i10 = i00 + 1u;
        let i01 = i00 + 4u;
        let i11 = i01 + 1u;
        d_acc = 0.25 * (s_mip_disp[i00] + s_mip_disp[i10] + s_mip_disp[i01] + s_mip_disp[i11]);
        nf_acc = mip_renorm_nf(0.25 * (s_mip_nf[i00] + s_mip_nf[i10] + s_mip_nf[i01] + s_mip_nf[i11]));
        let dst3_dim = textureDimensions(dst_disp_mip3);
        let m3_x = wid.x * 2u + lx;
        let m3_y = wid.y * 2u + ly;
        if (m3_x < dst3_dim.x && m3_y < dst3_dim.y) {
            let coord3 = vec2<i32>(i32(m3_x), i32(m3_y));
            textureStore(dst_disp_mip3, coord3, l, d_acc);
            textureStore(dst_nf_mip3, coord3, l, nf_acc);
        }
    }
    workgroupBarrier();
    if (lx < 2u && ly < 2u) {
        let idx3 = ly * 2u + lx;
        s_mip_disp[idx3] = d_acc;
        s_mip_nf[idx3] = nf_acc;
    }
    workgroupBarrier();

    // Level 4: 1x1 texel
    if (lx == 0u && ly == 0u) {
        d_acc = 0.25 * (s_mip_disp[0] + s_mip_disp[1] + s_mip_disp[2] + s_mip_disp[3]);
        nf_acc = mip_renorm_nf(0.25 * (s_mip_nf[0] + s_mip_nf[1] + s_mip_nf[2] + s_mip_nf[3]));
        let dst4_dim = textureDimensions(dst_disp_mip4);
        if (wid.x < dst4_dim.x && wid.y < dst4_dim.y) {
            let coord4 = vec2<i32>(i32(wid.x), i32(wid.y));
            textureStore(dst_disp_mip4, coord4, l, d_acc);
            textureStore(dst_nf_mip4, coord4, l, nf_acc);
        }
    }
}
"#;

/// Reusable WGSL surface-shading library implementing Poseidon / Suprasurfer
/// **Toksvig Variance-Preserving Roughness (`lostVar`)** and
/// **Solonenko-Mobley Jerlov `1C` 2-Tap Crest Subsurface Scattering** over the 5-level
/// `Rgba16Float` `2DArray` textures produced by [`IfftOceanGpu`].
pub const IFFT_OCEAN_SHADING_WGSL: &str = r#"
const IFFT_SHADE_FEATURE_DIV: f32 = 45.0;
const IFFT_SHADE_ROUGH_FLOOR: f32 = 0.075;
const IFFT_SHADE_ROUGH_FROM_VAR: f32 = 0.60;
const IFFT_SHADE_ROUGH_FROM_FOOT: f32 = 0.30;
const IFFT_SHADE_ROUGH_FOOT_SCALE: f32 = 0.55;
const IFFT_SHADE_ROUGH_MAX: f32 = 0.60;
const IFFT_SHADE_SPEC_ROUGH_MIN: f32 = 0.12;
const IFFT_SHADE_SPEC_ROUGH_MAX: f32 = 0.40;
const IFFT_SHADE_SPEC_SPREAD_RANGE: f32 = 4000.0;
const IFFT_SHADE_SPEC_SPREAD: f32 = 0.035;

const IFFT_SHADE_WATER_IOR: f32 = 1.34;
const IFFT_SHADE_PETZOLD_G: f32 = 0.924;
const IFFT_SHADE_CREST_RADIUS: f32 = 5.0;
const IFFT_SHADE_SSS_DEPTH: f32 = 0.80;
const IFFT_SHADE_SSS_GAIN: f32 = 1.7;
const IFFT_SHADE_SSS_MAX: f32 = 0.75;
const IFFT_SHADE_SSS_G: f32 = 0.62;
const IFFT_SHADE_LIP_TIP: f32 = 0.60;
const IFFT_SHADE_LIP_BASE: f32 = 3.00;

struct IfftOceanSurfaceShadingSample {
    displacement: vec3<f32>,
    normal: vec3<f32>,
    slope: vec2<f32>,
    foam: f32,
    lost_var: f32,
    roughness: f32,
    spec_roughness: f32,
    crest_rel_m: f32,
    sss_glow: vec3<f32>,
}

fn ifft_fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let ci = clamp(abs(cos_i), 0.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - ci * ci);
    let ct = sqrt(max(k, 0.0));
    let ec = eta * ci;
    let et = eta * ct;
    let rs = (ec - ct) / max(ec + ct, 1e-5);
    let rp = (et - ci) / max(et + ci, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

fn ifft_hg_forward_peak_norm(g: f32, cos_theta: f32) -> f32 {
    let omg = 1.0 - g;
    let r = (omg * omg) / max(1.0 + g * g - 2.0 * g * cos_theta, 1e-4);
    return r * sqrt(r);
}

fn ifft_solonenko_mobley_jerlov_1c_mu() -> vec3<f32> {
    let a = vec3<f32>(0.2360, 0.0760, 0.1050);
    let b = vec3<f32>(0.3140, 0.3650, 0.5140);
    let omg = 1.0 - IFFT_SHADE_PETZOLD_G;
    return sqrt(3.0 * a * (a + b * omg));
}

fn eval_ifft_jerlov_1c_2tap_crest_sss(
    crest_rel_m: f32,
    world_height_m: f32,
    normal: vec3<f32>,
    view_dir_to_cam: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
    sss_strength: f32,
) -> vec3<f32> {
    let crest_n = crest_rel_m / IFFT_SHADE_SSS_DEPTH;
    let crest_p = 0.5 * (crest_n + sqrt(crest_n * crest_n + 0.15 * 0.15));
    let thin_p = crest_p / (crest_p + 0.70);

    let h_n = world_height_m / 2.6;
    let lift = (h_n / (abs(h_n) + 1.3)) * 0.5 + 0.5;
    let thin = thin_p * (0.25 + 0.90 * lift);

    let cos_in = clamp(-dot(normal, sun_dir), 0.0, 1.0);
    let eta_aw = 1.0 / IFFT_SHADE_WATER_IOR;
    let t_in = 1.0 - ifft_fresnel_dielectric(cos_in, eta_aw);

    let fwd = ifft_hg_forward_peak_norm(IFFT_SHADE_SSS_G, clamp(dot(view_dir_to_cam, -sun_dir), 0.0, 1.0));
    let nov = clamp(dot(normal, view_dir_to_cam), 0.0, 1.0);
    let eta2 = eta_aw * eta_aw;
    let cos_t = sqrt(max(1.0 - eta2 * (1.0 - nov * nov), 0.0));
    let lip_d = mix(IFFT_SHADE_LIP_BASE, IFFT_SHADE_LIP_TIP, thin_p) / max(cos_t, 0.1);

    let mu = ifft_solonenko_mobley_jerlov_1c_mu();
    let t_vol = exp(-mu * lip_d);
    let sss = fwd * cos_in * t_in * thin * max(sss_strength, 0.0) * IFFT_SHADE_SSS_GAIN;
    return t_vol * sun_color * ((sss / (sss + 1.0)) * IFFT_SHADE_SSS_MAX);
}

fn eval_ifft_ocean_toksvig_and_sss(
    disp_tex: texture_2d_array<f32>,
    nf_tex: texture_2d_array<f32>,
    ocean_samp: sampler,
    world_xz: vec2<f32>,
    patch_lengths: vec3<f32>,
    grid_size: f32,
    footprint_m: f32,
    view_dist_m: f32,
    view_dir_to_cam: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
    sss_strength: f32,
) -> IfftOceanSurfaceShadingSample {
    let foot = max(footprint_m, 1e-3);
    let lens = array<f32, 3>(patch_lengths.x, patch_lengths.y, patch_lengths.z);

    var disp_sum = vec3<f32>(0.0);
    var slope_sum = vec2<f32>(0.0);
    var lost_var = 0.0;
    var foam = 0.0;
    var crest_rel_m = 0.0;

    for (var c: i32 = 0; c < 3; c = c + 1) {
        let patch_l = lens[c];
        let texel_m = patch_l / max(grid_size, 1.0);
        let lod = max(log2(foot / max(texel_m, 1e-4)), 0.0);
        let uv = world_xz / max(patch_l, 1.0);

        let d_sharp = textureSampleLevel(disp_tex, ocean_samp, uv, c, lod);
        disp_sum = disp_sum + d_sharp.xyz;

        // 2-tap crest thickness probe across swell & mid-chop cascades (0 and 1)
        if (c < 2) {
            let blur_lod = max(0.0, log2(IFFT_SHADE_CREST_RADIUS / max(texel_m, 1e-4)));
            let h_wide = textureSampleLevel(disp_tex, ocean_samp, uv, c, max(lod, blur_lod)).y;
            crest_rel_m = crest_rel_m + (d_sharp.y - h_wide);
        }

        let nf_c = textureSampleLevel(nf_tex, ocean_samp, uv, c, lod);
        let n_len = length(nf_c.xyz);
        let toksvig_len_var = select(0.0, max((1.0 - min(n_len, 1.0)) / n_len, 0.0), n_len > 1e-4);
        let slope_c = -nf_c.xz / max(nf_c.y, 0.25);
        let w = clamp((patch_l / IFFT_SHADE_FEATURE_DIV) / foot, 0.0, 1.0);

        slope_sum = slope_sum + slope_c * w;
        lost_var = lost_var + dot(slope_c, slope_c) * (1.0 - w * w) + toksvig_len_var;
        foam = max(foam, nf_c.w);
    }

    let normal = normalize(vec3<f32>(-slope_sum.x, 1.0, -slope_sum.y));
    let foot_term = clamp(foot * IFFT_SHADE_ROUGH_FOOT_SCALE, 0.0, 1.0) * IFFT_SHADE_ROUGH_FROM_FOOT;
    let roughness = min(
        sqrt(
            IFFT_SHADE_ROUGH_FLOOR * IFFT_SHADE_ROUGH_FLOOR
                + lost_var * IFFT_SHADE_ROUGH_FROM_VAR
                + foot_term
        ),
        IFFT_SHADE_ROUGH_MAX,
    );
    let dist_spread = clamp(max(view_dist_m, 0.0) / IFFT_SHADE_SPEC_SPREAD_RANGE, 0.0, 1.0)
        * IFFT_SHADE_SPEC_SPREAD;
    let spec_roughness = clamp(
        sqrt(roughness * roughness + dist_spread + clamp(foam, 0.0, 1.0) * 0.22),
        IFFT_SHADE_SPEC_ROUGH_MIN,
        IFFT_SHADE_SPEC_ROUGH_MAX,
    );

    let sss_glow = eval_ifft_jerlov_1c_2tap_crest_sss(
        crest_rel_m,
        disp_sum.y,
        normal,
        view_dir_to_cam,
        sun_dir,
        sun_color,
        sss_strength,
    );

    return IfftOceanSurfaceShadingSample(
        disp_sum,
        normal,
        slope_sum,
        clamp(foam, 0.0, 1.0),
        lost_var,
        roughness,
        spec_roughness,
        crest_rel_m,
        sss_glow,
    );
}
"#;

// ============================================================================
// 4. Hardware `wgpu 30` 3-Cascade IFFT Ocean Pipeline
// ============================================================================

/// CPU readback snapshot of all 3 cascades from [`IfftOceanGpu`].
#[derive(Clone, Debug)]
pub struct IfftOceanReadback {
    /// Grid dimension `N` per cascade.
    pub grid_size: u32,
    /// `3 * N * N` displacement entries `[lambda*Dx, H, lambda*Dz, Jacobian]`.
    pub displacement: Vec<[f32; 4]>,
    /// `3 * N * N` normal/foam entries `[Nx, Ny, Nz, foam]`.
    pub normal_foam: Vec<[f32; 4]>,
}

impl IfftOceanReadback {
    /// Slice of displacement entries for cascade `0..3`.
    #[must_use]
    pub fn cascade_displacement(&self, cascade: usize) -> &[[f32; 4]] {
        let n2 = (self.grid_size as usize) * (self.grid_size as usize);
        let start = cascade * n2;
        &self.displacement[start..start + n2]
    }

    /// Slice of normal/foam entries for cascade `0..3`.
    #[must_use]
    pub fn cascade_normal_foam(&self, cascade: usize) -> &[[f32; 4]] {
        let n2 = (self.grid_size as usize) * (self.grid_size as usize);
        let start = cascade * n2;
        &self.normal_foam[start..start + n2]
    }
}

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

fn bgl_sampled_tex_2d_array(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_filterable_tex_2d_array(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_filtering_sampler(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn bgl_storage_tex_2d_array_fmt(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    }
}

fn bgl_storage_tex_2d_array(binding: u32) -> wgpu::BindGroupLayoutEntry {
    bgl_storage_tex_2d_array_fmt(binding, wgpu::TextureFormat::Rgba16Float)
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

/// Persistent `wgpu 30` 3-cascade JONSWAP/Hasselmann Radix-2 IFFT ocean GPU pipeline.
///
/// Allocates all buffers and `Rgba16Float` `2DArray` textures once at creation time, runs
/// [`Self::step_gpu`] or [`Self::encode_step`] with zero steady-state allocations, and exposes
/// filterable displacement and normal/foam [`wgpu::TextureView`]s for direct scene shader binding.
#[derive(Debug)]
pub struct IfftOceanGpu {
    config: IfftOceanConfig,
    foam_sharpness: f32,
    mip_level_count: u32,
    uniform_buf: wgpu::Buffer,
    _h0_buf: wgpu::Buffer,
    _spectrum_packed_buf: wgpu::Buffer,
    _foam_hist_tex: [wgpu::Texture; 2],
    foam_hist_views: [wgpu::TextureView; 2],
    _foam_hist_sampler: wgpu::Sampler,
    foam_parity: AtomicUsize,
    displacement_tex: wgpu::Texture,
    normal_foam_tex: wgpu::Texture,
    displacement_array_view: wgpu::TextureView,
    normal_foam_array_view: wgpu::TextureView,
    cascade_displacement_views: [wgpu::TextureView; IFFT_CASCADE_COUNT],
    cascade_normal_foam_views: [wgpu::TextureView; IFFT_CASCADE_COUNT],
    pipe_init_h0: wgpu::ComputePipeline,
    pipe_time_evolve: wgpu::ComputePipeline,
    pipe_ifft_horiz: wgpu::ComputePipeline,
    pipe_ifft_vert: wgpu::ComputePipeline,
    pipe_merge: wgpu::ComputePipeline,
    pipe_downsample_chain: Option<wgpu::ComputePipeline>,
    pipe_downsample: wgpu::ComputePipeline,
    bgl_readback: wgpu::BindGroupLayout,
    pipe_readback: wgpu::ComputePipeline,
    bg_init_h0: wgpu::BindGroup,
    bg_time_evolve: wgpu::BindGroup,
    bg_ifft: wgpu::BindGroup,
    bg_merge: [wgpu::BindGroup; 2],
    bg_downsample_chain: Option<wgpu::BindGroup>,
    bg_downsample_mips: Vec<wgpu::BindGroup>,
}

impl IfftOceanGpu {
    /// Allocate all GPU resources for the 3-cascade IFFT ocean and initialize the stationary
    /// JONSWAP + Hasselmann `h0(k)` spectrum on the GPU.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, config: IfftOceanConfig) -> Self {
        let n = config.grid_size.as_u32();
        let n2 = config.grid_size.texels_per_cascade();
        let total_texels = IFFT_CASCADE_COUNT * n2;
        let packed_texels = IFFT_TOTAL_PACKED_SLICES * n2;

        let uniforms = config.to_gpu_uniforms(0.0, 0.0);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ifft_ocean_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let vec4_bytes = std::mem::size_of::<[f32; 4]>() as u64;

        let h0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_h0_spectrum"),
            size: (total_texels as u64) * vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let spectrum_packed_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_spectrum_packed"),
            size: (packed_texels as u64) * vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let mip_level_count = config.grid_size.mip_level_count();
        let tex_extent = wgpu::Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: IFFT_CASCADE_COUNT as u32,
        };
        let displacement_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ifft_ocean_displacement_tex"),
            size: tex_extent,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let normal_foam_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ifft_ocean_normal_foam_tex"),
            size: tex_extent,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let supports_r16f_storage = device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let foam_hist_format = if supports_r16f_storage {
            wgpu::TextureFormat::R16Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let make_foam_hist_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: tex_extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: foam_hist_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let foam_hist_tex = [
            make_foam_hist_tex("ifft_ocean_foam_hist_0"),
            make_foam_hist_tex("ifft_ocean_foam_hist_1"),
        ];
        let foam_hist_views = [
            foam_hist_tex[0].create_view(&wgpu::TextureViewDescriptor {
                label: Some("ifft_ocean_foam_hist_view_0"),
                format: Some(foam_hist_format),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(IFFT_CASCADE_COUNT as u32),
                usage: None,
            }),
            foam_hist_tex[1].create_view(&wgpu::TextureViewDescriptor {
                label: Some("ifft_ocean_foam_hist_view_1"),
                format: Some(foam_hist_format),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(IFFT_CASCADE_COUNT as u32),
                usage: None,
            }),
        ];
        let foam_hist_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ifft_ocean_foam_hist_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let array_view_desc = wgpu::TextureViewDescriptor {
            label: Some("ifft_ocean_array_view"),
            format: Some(wgpu::TextureFormat::Rgba16Float),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: Some(IFFT_CASCADE_COUNT as u32),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        };
        let displacement_array_view = displacement_tex.create_view(&array_view_desc);
        let normal_foam_array_view = normal_foam_tex.create_view(&array_view_desc);

        let make_mip_array_views = |tex: &wgpu::Texture, label: &str| -> Vec<wgpu::TextureView> {
            (0..mip_level_count)
                .map(|mip| {
                    tex.create_view(&wgpu::TextureViewDescriptor {
                        label: Some(label),
                        format: Some(wgpu::TextureFormat::Rgba16Float),
                        dimension: Some(wgpu::TextureViewDimension::D2Array),
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: Some(IFFT_CASCADE_COUNT as u32),
                        usage: None,
                    })
                })
                .collect()
        };
        let disp_mip_views = make_mip_array_views(&displacement_tex, "ifft_ocean_disp_mip_view");
        let nf_mip_views = make_mip_array_views(&normal_foam_tex, "ifft_ocean_nf_mip_view");

        let make_layer_view = |tex: &wgpu::Texture, layer: u32| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("ifft_ocean_cascade_layer_view"),
                format: Some(wgpu::TextureFormat::Rgba16Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                usage: None,
            })
        };
        let cascade_displacement_views = [
            make_layer_view(&displacement_tex, 0),
            make_layer_view(&displacement_tex, 1),
            make_layer_view(&displacement_tex, 2),
        ];
        let cascade_normal_foam_views = [
            make_layer_view(&normal_foam_tex, 0),
            make_layer_view(&normal_foam_tex, 1),
            make_layer_view(&normal_foam_tex, 2),
        ];

        let wgsl_source: std::borrow::Cow<'static, str> = if supports_r16f_storage {
            std::borrow::Cow::Borrowed(IFFT_OCEAN_WGSL)
        } else {
            std::borrow::Cow::Owned(IFFT_OCEAN_WGSL.replace(
                "texture_storage_2d_array<r16float, write>",
                "texture_storage_2d_array<rgba16float, write>",
            ))
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ifft_ocean_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_source),
        });

        // Pass 1: cs_init_h0_spectrum (bindings 0, 1)
        let bgl_init_h0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_init_h0"),
            entries: &[bgl_uniform(0), bgl_storage(1, false)],
        });
        let pl_init_h0 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_init_h0"),
            bind_group_layouts: &[Some(&bgl_init_h0)],
            immediate_size: 0,
        });
        let pipe_init_h0 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_init_h0_spectrum"),
            layout: Some(&pl_init_h0),
            module: &shader,
            entry_point: Some("cs_init_h0_spectrum"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg_init_h0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ifft_ocean_bg_init_h0"),
            layout: &bgl_init_h0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h0_buf.as_entire_binding(),
                },
            ],
        });

        // Pass 2: cs_time_evolve_spectrum (bindings 0, 2, 3)
        let bgl_time_evolve = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_time_evolve"),
            entries: &[bgl_uniform(0), bgl_storage(2, true), bgl_storage(3, false)],
        });
        let pl_time_evolve = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_time_evolve"),
            bind_group_layouts: &[Some(&bgl_time_evolve)],
            immediate_size: 0,
        });
        let pipe_time_evolve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_time_evolve_spectrum"),
            layout: Some(&pl_time_evolve),
            module: &shader,
            entry_point: Some("cs_time_evolve_spectrum"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg_time_evolve = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ifft_ocean_bg_time_evolve"),
            layout: &bgl_time_evolve,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: h0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: spectrum_packed_buf.as_entire_binding(),
                },
            ],
        });

        // Pass 3a & 3b: Coalesced In-Place Horizontal & Vertical IFFT (bindings 0, 3)
        let bgl_ifft = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_ifft"),
            entries: &[bgl_uniform(0), bgl_storage(3, false)],
        });
        let pl_ifft = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_ifft"),
            bind_group_layouts: &[Some(&bgl_ifft)],
            immediate_size: 0,
        });
        let no_wg_zero = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let pipe_ifft_horiz = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_stockham_ifft_horizontal"),
            layout: Some(&pl_ifft),
            module: &shader,
            entry_point: Some("cs_stockham_ifft_horizontal"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let pipe_ifft_vert = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_stockham_ifft_vertical"),
            layout: Some(&pl_ifft),
            module: &shader,
            entry_point: Some("cs_stockham_ifft_vertical"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let bg_ifft = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ifft_ocean_bg_ifft"),
            layout: &bgl_ifft,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: spectrum_packed_buf.as_entire_binding(),
                },
            ],
        });

        // Pass 4: cs_merge_displacement_normal_foam (bindings 0, 6, 10, 11, 16, 17, 18)
        let bgl_merge = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_merge"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(6, true),
                bgl_storage_tex_2d_array(10),
                bgl_storage_tex_2d_array(11),
                bgl_filterable_tex_2d_array(16),
                bgl_storage_tex_2d_array_fmt(17, foam_hist_format),
                bgl_filtering_sampler(18),
            ],
        });
        let pl_merge = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_merge"),
            bind_group_layouts: &[Some(&bgl_merge)],
            immediate_size: 0,
        });
        let pipe_merge = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_merge_displacement_normal_foam"),
            layout: Some(&pl_merge),
            module: &shader,
            entry_point: Some("cs_merge_displacement_normal_foam"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make_merge_bg = |label: &str, hist_src: &wgpu::TextureView, hist_dst: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl_merge,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: spectrum_packed_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: wgpu::BindingResource::TextureView(hist_src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: wgpu::BindingResource::TextureView(hist_dst),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: wgpu::BindingResource::Sampler(&foam_hist_sampler),
                    },
                ],
            })
        };
        let bg_merge = [
            make_merge_bg("ifft_ocean_bg_merge_0", &foam_hist_views[0], &foam_hist_views[1]),
            make_merge_bg("ifft_ocean_bg_merge_1", &foam_hist_views[1], &foam_hist_views[0]),
        ];

        // On-demand readback pipeline: cs_extract_readback_fields (bindings 0, 6, 8, 9, 16)
        let bgl_readback = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_readback"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(6, true),
                bgl_storage(8, false),
                bgl_storage(9, false),
                bgl_sampled_tex_2d_array(16),
            ],
        });
        let pl_readback = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_readback"),
            bind_group_layouts: &[Some(&bgl_readback)],
            immediate_size: 0,
        });
        let pipe_readback = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_extract_readback_fields"),
            layout: Some(&pl_readback),
            module: &shader,
            entry_point: Some("cs_extract_readback_fields"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Pass 5a: Single-pass shared-memory mip pyramid (cs_ocean_downsample_chain) when >= 8 storage textures supported
        let can_fuse_mip_chain = mip_level_count == IFFT_OCEAN_MIP_LEVELS
            && device.limits().max_storage_textures_per_shader_stage >= 8;
        let (pipe_downsample_chain, bg_downsample_chain) = if can_fuse_mip_chain {
            let bgl_chain = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ifft_ocean_bgl_downsample_chain"),
                entries: &[
                    bgl_sampled_tex_2d_array(12),
                    bgl_sampled_tex_2d_array(13),
                    bgl_storage_tex_2d_array(14),
                    bgl_storage_tex_2d_array(15),
                    bgl_storage_tex_2d_array(19),
                    bgl_storage_tex_2d_array(20),
                    bgl_storage_tex_2d_array(21),
                    bgl_storage_tex_2d_array(22),
                    bgl_storage_tex_2d_array(23),
                    bgl_storage_tex_2d_array(24),
                ],
            });
            let pl_chain = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ifft_ocean_pl_downsample_chain"),
                bind_group_layouts: &[Some(&bgl_chain)],
                immediate_size: 0,
            });
            let mip_chain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ifft_ocean_mip_chain_wgsl"),
                source: wgpu::ShaderSource::Wgsl(IFFT_OCEAN_MIP_CHAIN_WGSL.into()),
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_ocean_downsample_chain"),
                layout: Some(&pl_chain),
                module: &mip_chain_shader,
                entry_point: Some("cs_ocean_downsample_chain"),
                compilation_options: no_wg_zero,
                cache: None,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ifft_ocean_bg_downsample_chain"),
                layout: &bgl_chain,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 19,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 20,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 21,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[3]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[3]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 23,
                        resource: wgpu::BindingResource::TextureView(&disp_mip_views[4]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: wgpu::BindingResource::TextureView(&nf_mip_views[4]),
                    },
                ],
            });
            (Some(pipe), Some(bg))
        } else {
            (None, None)
        };

        // Pass 5b: Fallback per-mip downsample (cs_downsample_ocean_mip, bindings 12, 13, 14, 15)
        let bgl_downsample = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ifft_ocean_bgl_downsample"),
            entries: &[
                bgl_sampled_tex_2d_array(12),
                bgl_sampled_tex_2d_array(13),
                bgl_storage_tex_2d_array(14),
                bgl_storage_tex_2d_array(15),
            ],
        });
        let pl_downsample = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ifft_ocean_pl_downsample"),
            bind_group_layouts: &[Some(&bgl_downsample)],
            immediate_size: 0,
        });
        let pipe_downsample = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_downsample_ocean_mip"),
            layout: Some(&pl_downsample),
            module: &shader,
            entry_point: Some("cs_downsample_ocean_mip"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut bg_downsample_mips = Vec::new();
        if pipe_downsample_chain.is_none() {
            bg_downsample_mips.reserve((mip_level_count as usize).saturating_sub(1));
            for mip in 0..(mip_level_count as usize).saturating_sub(1) {
                bg_downsample_mips.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ifft_ocean_bg_downsample_mip"),
                    layout: &bgl_downsample,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::TextureView(&disp_mip_views[mip]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::TextureView(&nf_mip_views[mip]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(&disp_mip_views[mip + 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: wgpu::BindingResource::TextureView(&nf_mip_views[mip + 1]),
                        },
                    ],
                }));
            }
        }

        let ocean = Self {
            config,
            foam_sharpness: 1.0,
            mip_level_count,
            uniform_buf,
            _h0_buf: h0_buf,
            _spectrum_packed_buf: spectrum_packed_buf,
            _foam_hist_tex: foam_hist_tex,
            foam_hist_views,
            _foam_hist_sampler: foam_hist_sampler,
            foam_parity: AtomicUsize::new(0),
            displacement_tex,
            normal_foam_tex,
            displacement_array_view,
            normal_foam_array_view,
            cascade_displacement_views,
            cascade_normal_foam_views,
            pipe_init_h0,
            pipe_time_evolve,
            pipe_ifft_horiz,
            pipe_ifft_vert,
            pipe_merge,
            pipe_downsample_chain,
            pipe_downsample,
            bgl_readback,
            pipe_readback,
            bg_init_h0,
            bg_time_evolve,
            bg_ifft,
            bg_merge,
            bg_downsample_chain,
            bg_downsample_mips,
        };
        ocean.dispatch_init_h0(device, queue);
        ocean
    }

    /// Recompute the stationary `h0(k)` JONSWAP + Hasselmann spectrum after changing wind,
    /// fetch, swell, depth, or cascade parameters (keeping the allocated `grid_size`).
    pub fn rebuild_h0_spectrum(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut new_config: IfftOceanConfig,
    ) {
        new_config.grid_size = self.config.grid_size;
        self.config = new_config;
        let uniforms = self.config.to_gpu_uniforms(0.0, 0.0);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.dispatch_init_h0(device, queue);
    }

    fn dispatch_init_h0(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let n = self.config.grid_size.as_u32();
        let wg = n.div_ceil(8);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ifft_ocean_init_h0_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_init_h0_spectrum_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_init_h0);
            pass.set_bind_group(0, &self.bg_init_h0, &[]);
            pass.dispatch_workgroups(wg, wg, IFFT_CASCADE_COUNT as u32);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Encode Passes 2 -> 3a -> 3b -> 4 -> 5 (mip pyramid) into a single batched [`wgpu::ComputePass`]
    /// on an existing [`wgpu::CommandEncoder`] with zero steady-state allocations.
    pub fn encode_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        time_secs: f32,
        dt: f32,
    ) {
        let mut uniforms = self.config.to_gpu_uniforms(time_secs, dt);
        uniforms.time_gamma[3] = self.foam_sharpness;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let n = self.config.grid_size.as_u32();
        let wg8 = n.div_ceil(8);
        let cascades = IFFT_CASCADE_COUNT as u32;
        let slices = IFFT_TOTAL_PACKED_SLICES as u32;
        let tile_k = match n {
            64 => 8,
            256 => 2,
            _ => 4,
        };
        let merge_parity = self.foam_parity.fetch_xor(1, Ordering::AcqRel) & 1;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ifft_ocean_step_pass"),
            timestamp_writes: None,
        });

        // Pass 2: Time-evolve spectrum & pack 8 Hermitian fields into 6 vec4 slices
        pass.set_pipeline(&self.pipe_time_evolve);
        pass.set_bind_group(0, &self.bg_time_evolve, &[]);
        pass.dispatch_workgroups(wg8, wg8, cascades);

        // Pass 3a: Coalesced in-place horizontal IFFT (tile_k rows per 256-thread workgroup)
        pass.set_pipeline(&self.pipe_ifft_horiz);
        pass.set_bind_group(0, &self.bg_ifft, &[]);
        pass.dispatch_workgroups(1, n / tile_k, slices);

        // Pass 3b: Coalesced in-place vertical IFFT (tile_k adjacent columns per 256-thread workgroup)
        pass.set_pipeline(&self.pipe_ifft_vert);
        pass.set_bind_group(0, &self.bg_ifft, &[]);
        pass.dispatch_workgroups(n / tile_k, 1, slices);

        // Pass 4: Sign shift, exact displacement, analytical normal, lambda_min & tent-blurred wind-drifted foam
        pass.set_pipeline(&self.pipe_merge);
        pass.set_bind_group(0, &self.bg_merge[merge_parity], &[]);
        pass.dispatch_workgroups(wg8, wg8, cascades);

        // Pass 5: Single-pass shared-memory mip pyramid (mips 1..=4) or fallback per-level downsample
        if let (Some(pipe_chain), Some(bg_chain)) =
            (&self.pipe_downsample_chain, &self.bg_downsample_chain)
        {
            let tile_16 = n.div_ceil(16);
            pass.set_pipeline(pipe_chain);
            pass.set_bind_group(0, bg_chain, &[]);
            pass.dispatch_workgroups(tile_16, tile_16, cascades);
        } else {
            let mut mip_w = n;
            let mut mip_h = n;
            pass.set_pipeline(&self.pipe_downsample);
            for bg_downsample in &self.bg_downsample_mips {
                mip_w = (mip_w / 2).max(1);
                mip_h = (mip_h / 2).max(1);
                pass.set_bind_group(0, bg_downsample, &[]);
                pass.dispatch_workgroups(mip_w.div_ceil(8), mip_h.div_ceil(8), cascades);
            }
        }
    }

    /// Execute one full 3-cascade IFFT ocean frame on the GPU with zero steady-state allocations.
    pub fn step_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        time_secs: f32,
        dt: f32,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ifft_ocean_step_encoder"),
        });
        self.encode_step(&mut encoder, queue, time_secs, dt);
        queue.submit(Some(encoder.finish()));
    }

    /// Current ocean configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &IfftOceanConfig {
        &self.config
    }

    /// How sharply foam goes from none to opaque as `lambda_min` drops below the threshold: a
    /// multiplier on the injection gain (default `1.0`; [`Self::calibrate_whitecaps`] uses
    /// [`WHITECAP_SHARPNESS`] so foam gathers on the breaking crests instead of hazing the sea).
    pub fn set_foam_sharpness(&mut self, sharpness: f32) {
        self.foam_sharpness = sharpness.max(0.01);
    }

    /// Current foam injection sharpness (see [`Self::set_foam_sharpness`]).
    #[must_use]
    pub const fn foam_sharpness(&self) -> f32 {
        self.foam_sharpness
    }

    /// Change only the Jacobian foam onset threshold (no spectrum rebuild; takes effect next step).
    pub fn set_foam_threshold(&mut self, threshold: f32) {
        self.config.foam_threshold = threshold;
    }

    /// Fraction of open sea under half-opaque whitecaps right now (blocking readback);
    /// see [`whitecap_coverage`].
    ///
    /// # Errors
    /// GPU readback failure.
    pub fn measure_whitecap_coverage(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        foam_strength: f32,
    ) -> Result<f32, RenderHardwareError> {
        Ok(whitecap_coverage(&self.readback_cascade_fields(device, queue)?, foam_strength, 131_072))
    }

    /// Set the foam threshold so the open sea carries the whitecap share measured at sea for the
    /// configured wind ([`monahan_whitecap_fraction`]), for an `InfiniteOceanRenderer` with
    /// `foam_strength`. Bisects the threshold while running the simulation forward (about
    /// 2000 steps from `time_secs`, so the foam memory and decay are part of the measurement).
    /// Call at load and after changing the wind; it advances the ocean's foam history.
    ///
    /// # Errors
    /// GPU readback failure.
    pub fn calibrate_whitecaps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        foam_strength: f32,
        time_secs: f32,
    ) -> Result<WhitecapCalibration, RenderHardwareError> {
        const DT: f32 = 1.0 / 60.0;
        const WARM: u32 = 150;
        const READS: u32 = 3;
        const GAP: u32 = 30;
        let target = monahan_whitecap_fraction(self.config.wind_speed_mps);
        self.set_foam_sharpness(WHITECAP_SHARPNESS);
        let (mut lo, mut hi) = (0.40_f32, 1.20_f32);
        let mut t = time_secs;
        let mut best = WhitecapCalibration { foam_threshold: self.config.foam_threshold, coverage: f32::NAN, target };
        for _ in 0..9 {
            let thr = 0.5 * (lo + hi);
            self.set_foam_threshold(thr);
            for _ in 0..WARM {
                self.step_gpu(device, queue, t, DT);
                t += DT;
            }
            let mut cov = 0.0;
            for _ in 0..READS {
                for _ in 0..GAP {
                    self.step_gpu(device, queue, t, DT);
                    t += DT;
                }
                cov += self.measure_whitecap_coverage(device, queue, foam_strength)?;
            }
            cov /= READS as f32;
            if best.coverage.is_nan() || (cov - target).abs() < (best.coverage - target).abs() {
                best = WhitecapCalibration { foam_threshold: thr, coverage: cov, target };
            }
            // higher threshold => more of the sea injects foam
            if cov < target {
                lo = thr;
            } else {
                hi = thr;
            }
        }
        self.set_foam_threshold(best.foam_threshold);
        Ok(best)
    }

    /// Per-cascade grid dimension `N`.
    #[inline]
    #[must_use]
    pub const fn grid_size(&self) -> u32 {
        self.config.grid_size.as_u32()
    }

    /// Number of GPU mipmap levels in [`Self::displacement_texture`] and [`Self::normal_foam_texture`].
    #[inline]
    #[must_use]
    pub const fn mip_level_count(&self) -> u32 {
        self.mip_level_count
    }

    /// Total steady-state GPU VRAM (buffers + mipmapped textures) allocated by this pipeline, in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let buffer_bytes = self.uniform_buf.size() as usize
            + self._h0_buf.size() as usize
            + self._spectrum_packed_buf.size() as usize;

        let n = self.config.grid_size.as_u32();
        let layers = IFFT_CASCADE_COUNT;
        let foam_hist_bpp = match self._foam_hist_tex[0].format() {
            wgpu::TextureFormat::R16Float => 2usize,
            _ => 8usize,
        };
        let foam_hist_bytes = 2 * layers * (n as usize) * (n as usize) * foam_hist_bpp;

        let mut mip_texels_per_layer = 0usize;
        for mip in 0..self.mip_level_count {
            let dim = (n >> mip).max(1) as usize;
            mip_texels_per_layer += dim * dim;
        }
        let ocean_tex_bytes = 2 * layers * mip_texels_per_layer * 8;

        buffer_bytes + foam_hist_bytes + ocean_tex_bytes
    }

    /// 3-layer `Rgba16Float` displacement texture (`[lambda*Dx, H, lambda*Dz, Jacobian]`).
    #[inline]
    #[must_use]
    pub const fn displacement_texture(&self) -> &wgpu::Texture {
        &self.displacement_tex
    }

    /// 3-layer `Rgba16Float` normal & foam texture (`[Nx, Ny, Nz, foam]`).
    #[inline]
    #[must_use]
    pub const fn normal_foam_texture(&self) -> &wgpu::Texture {
        &self.normal_foam_tex
    }

    /// Full-mip-chain `D2Array` `TextureView` (3 layers) of displacement + Jacobian for `hyper_land.rs` binding.
    #[inline]
    #[must_use]
    pub const fn displacement_view(&self) -> &wgpu::TextureView {
        &self.displacement_array_view
    }

    /// Full-mip-chain `D2Array` `TextureView` (3 layers) of analytical normal + foam for `hyper_land.rs` binding.
    #[inline]
    #[must_use]
    pub const fn normal_foam_view(&self) -> &wgpu::TextureView {
        &self.normal_foam_array_view
    }

    /// Single-cascade `D2` displacement `TextureView` (`cascade` in `0..3`).
    #[inline]
    #[must_use]
    pub fn cascade_displacement_view(&self, cascade: usize) -> &wgpu::TextureView {
        &self.cascade_displacement_views[cascade]
    }

    /// Single-cascade `D2` normal & foam `TextureView` (`cascade` in `0..3`).
    #[inline]
    #[must_use]
    pub fn cascade_normal_foam_view(&self, cascade: usize) -> &wgpu::TextureView {
        &self.cascade_normal_foam_views[cascade]
    }

    /// Read back all 3 cascades' exact `f32` displacement and normal/foam fields from the GPU.
    ///
    /// Uses on-demand temporary storage/staging buffers so steady-state ocean execution retains zero
    /// readback buffer VRAM overhead.
    pub fn readback_cascade_fields(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<IfftOceanReadback, RenderHardwareError> {
        let n = self.config.grid_size.as_u32();
        let n2 = self.config.grid_size.texels_per_cascade();
        let total_texels = IFFT_CASCADE_COUNT * n2;
        let byte_len = (total_texels as u64) * (std::mem::size_of::<[f32; 4]>() as u64);

        let temp_disp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_readback_disp_tmp"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let temp_nf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_readback_nf_tmp"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_disp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_staging_disp"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_nf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_staging_nf"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let current_foam_idx = self.foam_parity.load(Ordering::Acquire) & 1;
        let bg_readback = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ifft_ocean_bg_readback"),
            layout: &self.bgl_readback,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self._spectrum_packed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: temp_disp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: temp_nf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(
                        &self.foam_hist_views[current_foam_idx],
                    ),
                },
            ],
        });

        let wg8 = n.div_ceil(8);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ifft_ocean_readback_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_extract_readback_fields_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_readback);
            pass.set_bind_group(0, &bg_readback, &[]);
            pass.dispatch_workgroups(wg8, wg8, IFFT_CASCADE_COUNT as u32);
        }
        encoder.copy_buffer_to_buffer(&temp_disp, 0, &staging_disp, 0, byte_len);
        encoder.copy_buffer_to_buffer(&temp_nf, 0, &staging_nf, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let disp_raw = read_mapped_bytes(device, &staging_disp, byte_len as usize)?;
        let nf_raw = read_mapped_bytes(device, &staging_nf, byte_len as usize)?;

        let displacement: Vec<[f32; 4]> = bytemuck::cast_slice(&disp_raw).to_vec();
        let normal_foam: Vec<[f32; 4]> = bytemuck::cast_slice(&nf_raw).to_vec();

        Ok(IfftOceanReadback {
            grid_size: n,
            displacement,
            normal_foam,
        })
    }
}

// ============================================================================
// 5. Verification Tests (CPU Math + Live Apple Silicon Metal `wgpu 30`)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::time::Instant;

    #[test]
    fn monahan_whitecap_fraction_matches_published_values() {
        assert!((monahan_whitecap_fraction(9.0) - 0.00689).abs() < 2e-5);
        assert!((monahan_whitecap_fraction(14.0) - 0.0311).abs() < 1e-4);
        assert_eq!(monahan_whitecap_fraction(-3.0), 0.0);
    }

    #[test]
    fn calibrated_whitecaps_follow_monahan_and_keep_the_sea_clear() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        let mut ocean = IfftOceanGpu::new(&device, &queue, IfftOceanConfig { wind_speed_mps: 9.0, ..IfftOceanConfig::default() });
        // the stock threshold leaves the open sea without a single half-opaque cap
        for f in 0..300 {
            ocean.step_gpu(&device, &queue, f as f32 / 60.0, 1.0 / 60.0);
        }
        let before = ocean.measure_whitecap_coverage(&device, &queue, 1.15).expect("readback");
        let cal = ocean.calibrate_whitecaps(&device, &queue, 1.15, 5.0).expect("calibrate");
        println!("whitecaps at 9 m/s: before {:.3}%, calibrated {:.3}% (target {:.3}%), threshold {:.3}", before * 100.0, cal.coverage * 100.0, cal.target * 100.0, cal.foam_threshold);
        assert!(before < cal.target * 0.25, "stock foam already near Monahan: {before}");
        assert!((cal.coverage / cal.target - 1.0).abs() < 0.3, "calibrated coverage {} vs target {}", cal.coverage, cal.target);
        assert_eq!(ocean.config().foam_threshold, cal.foam_threshold);
        // whitecaps sit on the crests: most of the sea carries no visible foam
        let rb = ocean.readback_cascade_fields(&device, &queue).expect("readback");
        let mut foam: Vec<f32> = rb.cascade_normal_foam(0).iter().map(|v| v[3]).collect();
        foam.sort_by(f32::total_cmp);
        assert!(foam[foam.len() / 2] < 0.05, "median foam {}", foam[foam.len() / 2]);
    }

    use super::*;
    use crate::WgpuRenderDevice;

    #[test]
    fn jonswap_spectrum_peaks_near_peak_frequency_and_is_non_negative() {
        let wind_u = 14.0_f32;
        let fetch_m = 120_000.0_f32;
        let gamma = 3.3_f32;
        let g = IFFT_OCEAN_GRAVITY;
        let omega_p = jonswap_peak_omega(wind_u, fetch_m, g);

        let mut max_s = -1.0_f32;
        let mut argmax_omega = 0.0_f32;
        for step in 1..=2000 {
            let omega = (step as f32) * 0.005;
            let s = jonswap_spectrum(omega, wind_u, fetch_m, gamma, g);
            assert!(
                s.is_finite() && s >= 0.0,
                "JONSWAP must be finite and non-negative at omega={omega}, got {s}"
            );
            if s > max_s {
                max_s = s;
                argmax_omega = omega;
            }
        }

        assert!(max_s > 0.1, "JONSWAP peak energy too small: {max_s}");
        assert!(
            (argmax_omega - omega_p).abs() / omega_p < 0.03,
            "JONSWAP peak omega={argmax_omega:.4} deviates from theoretical omega_p={omega_p:.4}"
        );

        // Verify directional spreading integrates to ~1.0 over [-pi, pi] and is non-negative
        let samples = 1024;
        let d_theta = TAU / (samples as f32);
        let mut integral = 0.0_f32;
        for i in 0..samples {
            let theta = -PI + (i as f32 + 0.5) * d_theta;
            let d = hasselmann_directional_spread(theta, omega_p, omega_p, wind_u, 0.35, g);
            assert!(d.is_finite() && d >= 0.0);
            integral += d * d_theta;
        }
        assert!(
            (integral - 1.0).abs() < 0.02,
            "Hasselmann directional spread must integrate to ~1.0, got {integral:.5}"
        );

        // Verify finite-depth dispersion approaches deep-water sqrt(g * k) for large depth
        let (omega_deep, cg_deep) = finite_depth_dispersion(0.5, 500.0, g);
        let expected_deep = (g * 0.5).sqrt();
        assert!((omega_deep - expected_deep).abs() < 1e-4);
        assert!((cg_deep - 0.5 * expected_deep / 0.5).abs() < 1e-4);
    }

    #[test]
    fn stockham_ifft_1d_matches_exact_dft_on_cpu_and_gpu() {
        for &grid_size in &[
            IfftGridSize::Size64,
            IfftGridSize::Size128,
            IfftGridSize::Size256,
        ] {
            let n = grid_size.as_usize();
            let mut input_a = Vec::with_capacity(n);
            let mut input_b = Vec::with_capacity(n);
            for k in 0..n {
                let kf = k as f32;
                input_a.push([(kf * 0.37).sin() * 0.8 + 0.1, (kf * 0.71).cos() * 0.6]);
                input_b.push([(kf * 0.53).cos() * 0.5, (kf * 0.19).sin() * 0.9 - 0.2]);
            }

            let dft_a = exact_dft_1d_inverse_cpu(&input_a);
            let dft_b = exact_dft_1d_inverse_cpu(&input_b);
            let stockham_a = stockham_ifft_1d_cpu(&input_a);
            let stockham_b = stockham_ifft_1d_cpu(&input_b);

            let mut max_cpu_err = 0.0_f32;
            for i in 0..n {
                max_cpu_err = max_cpu_err
                    .max((stockham_a[i][0] - dft_a[i][0]).abs())
                    .max((stockham_a[i][1] - dft_a[i][1]).abs())
                    .max((stockham_b[i][0] - dft_b[i][0]).abs())
                    .max((stockham_b[i][1] - dft_b[i][1]).abs());
            }
            assert!(
                max_cpu_err < 1e-3,
                "CPU Stockham vs exact DFT error too large for N={n}: {max_cpu_err}"
            );

            // Live GPU verification of cs_stockham_ifft_horizontal on Metal/Vulkan
            let device_wrap = WgpuRenderDevice::new_or_fallback();
            let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
                assert!(
                    !cfg!(target_os = "macos"),
                    "macOS Metal hardware adapter must be available for GPU Stockham IFFT test"
                );
                continue;
            };

            let config = IfftOceanConfig {
                grid_size,
                ..IfftOceanConfig::default()
            };
            let uniforms = config.to_gpu_uniforms(0.0, 0.0);

            let packed_in: Vec<[f32; 4]> = (0..n)
                .map(|i| [input_a[i][0], input_a[i][1], input_b[i][0], input_b[i][1]])
                .collect();

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test_stockham_wgsl"),
                source: wgpu::ShaderSource::Wgsl(IFFT_OCEAN_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test_stockham_bgl"),
                entries: &[bgl_uniform(0), bgl_storage(3, false)],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test_stockham_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("test_cs_stockham_ifft_horizontal"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("cs_stockham_ifft_horizontal"),
                compilation_options: Default::default(),
                cache: None,
            });

            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test_stockham_u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let io_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test_stockham_io"),
                contents: bytemuck::cast_slice(&packed_in),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
            let byte_len = std::mem::size_of_val(packed_in.as_slice()) as u64;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_stockham_staging"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test_stockham_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: io_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_stockham_enc"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("test_stockham_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&io_buf, 0, &staging, 0, byte_len);
            queue.submit(Some(encoder.finish()));

            let raw = read_mapped_bytes(device, &staging, byte_len as usize)
                .expect("GPU Stockham readback must succeed");
            let gpu_out: &[[f32; 4]] = bytemuck::cast_slice(&raw);

            let mut max_gpu_err = 0.0_f32;
            for i in 0..n {
                max_gpu_err = max_gpu_err
                    .max((gpu_out[i][0] - dft_a[i][0]).abs())
                    .max((gpu_out[i][1] - dft_a[i][1]).abs())
                    .max((gpu_out[i][2] - dft_b[i][0]).abs())
                    .max((gpu_out[i][3] - dft_b[i][1]).abs());
            }
            println!(
                "Stockham 1D IFFT N={n}: max_cpu_err={max_cpu_err:.2e}, max_gpu_err={max_gpu_err:.2e}"
            );
            assert!(
                max_gpu_err < 1e-3,
                "GPU Stockham IFFT vs exact DFT error too large for N={n}: {max_gpu_err}"
            );
        }
    }

    #[test]
    fn ifft_ocean_wgsl_validates_all_four_compute_pipelines_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must be available"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_ifft_ocean_wgsl"),
            source: wgpu::ShaderSource::Wgsl(IFFT_OCEAN_WGSL.into()),
        });
        let sm_mip = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("validate_ifft_ocean_mip_chain_wgsl"),
            source: wgpu::ShaderSource::Wgsl(IFFT_OCEAN_MIP_CHAIN_WGSL.into()),
        });

        for entry in [
            "cs_init_h0_spectrum",
            "cs_time_evolve_spectrum",
            "cs_stockham_ifft_horizontal",
            "cs_stockham_ifft_vertical",
            "cs_merge_displacement_normal_foam",
            "cs_downsample_ocean_mip",
            "cs_extract_readback_fields",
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
        let _pipe_mip_chain = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_ocean_downsample_chain"),
            layout: None,
            module: &sm_mip,
            entry_point: Some("cs_ocean_downsample_chain"),
            compilation_options: Default::default(),
            cache: None,
        });

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "IFFT_OCEAN_WGSL validation error on Metal: {err:?}"
        );
    }

    #[test]
    fn live_metal_3cascade_ifft_ocean_produces_chaotic_waves_unit_normals_and_jacobian_foam() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live 3-cascade IFFT ocean"
            );
            return;
        };

        let config = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 16.0,
            fetch_km: 150.0,
            choppiness: 1.35,
            foam_threshold: 0.90,
            ..IfftOceanConfig::default()
        };

        let ocean = IfftOceanGpu::new(device, queue, config);

        // Warm-up step so Metal pipelines & caches are hot
        ocean.step_gpu(device, queue, 0.5, 1.0 / 60.0);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("warm-up poll must succeed");

        // Measure 20 steady-state GPU frames (Passes 2 + 3a + 3b + 4 across all 3 cascades)
        let bench_frames = 20_u32;
        let t_start = Instant::now();
        for f in 1..=bench_frames {
            let time_secs = 0.5 + (f as f32) * (1.0 / 60.0);
            ocean.step_gpu(device, queue, time_secs, 1.0 / 60.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("benchmark poll must succeed");
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let ms_per_frame = elapsed_ms / (bench_frames as f64);

        let readback = ocean
            .readback_cascade_fields(device, queue)
            .expect("GPU IFFT ocean readback must succeed");

        let n = config.grid_size.as_usize();
        assert_eq!(readback.displacement.len(), IFFT_CASCADE_COUNT * n * n);
        assert_eq!(readback.normal_foam.len(), IFFT_CASCADE_COUNT * n * n);

        let mut total_foam_nonzero = 0usize;
        for c in 0..IFFT_CASCADE_COUNT {
            let disp = readback.cascade_displacement(c);
            let nf = readback.cascade_normal_foam(c);

            let mut sum_h2 = 0.0_f64;
            let mut min_h = f32::INFINITY;
            let mut max_h = f32::NEG_INFINITY;
            let mut min_j = f32::INFINITY;
            let mut max_j = f32::NEG_INFINITY;
            let mut min_foam = f32::INFINITY;
            let mut max_foam = f32::NEG_INFINITY;
            let mut max_norm_err = 0.0_f32;
            let mut non_vertical_normals = 0usize;

            for i in 0..(n * n) {
                let d = disp[i];
                let nfv = nf[i];
                for v in d.iter().chain(nfv.iter()) {
                    assert!(v.is_finite(), "NaN/Inf detected in cascade {c} texel {i}");
                }

                let h = d[1];
                let j = d[3];
                sum_h2 += (h as f64) * (h as f64);
                min_h = min_h.min(h);
                max_h = max_h.max(h);
                min_j = min_j.min(j);
                max_j = max_j.max(j);

                let n_len = (nfv[0] * nfv[0] + nfv[1] * nfv[1] + nfv[2] * nfv[2]).sqrt();
                max_norm_err = max_norm_err.max((n_len - 1.0).abs());
                assert!(nfv[1] > 0.0, "Normal Y must point upward in cascade {c}");
                if nfv[0].abs() > 1e-3 || nfv[2].abs() > 1e-3 {
                    non_vertical_normals += 1;
                }

                let foam = nfv[3];
                assert!(
                    (0.0..=1.0).contains(&foam),
                    "Foam out of [0, 1] range: {foam}"
                );
                min_foam = min_foam.min(foam);
                max_foam = max_foam.max(foam);
                if foam > 0.01 {
                    total_foam_nonzero += 1;
                }
            }

            let rms_h = (sum_h2 / ((n * n) as f64)).sqrt();
            println!(
                "IFFT Ocean Cascade {c} (L={:.0}m): rms_h={rms_h:.4}m, h=[{min_h:.3}, {max_h:.3}]m, J=[{min_j:.3}, {max_j:.3}], foam=[{min_foam:.3}, {max_foam:.3}], max_|N|-1={max_norm_err:.2e}",
                config.cascades[c].patch_length_m,
            );

            assert!(
                rms_h > 1e-3,
                "Cascade {c} produced flat waves (rms_h={rms_h})"
            );
            assert!(
                max_norm_err < 1e-5,
                "Cascade {c} normals not unit length (max_err={max_norm_err})"
            );
            assert!(
                non_vertical_normals > (n * n) / 2,
                "Cascade {c} normals appear flat ({non_vertical_normals} sloped)"
            );
            assert!(
                (max_j - min_j) > 1e-2,
                "Cascade {c} Jacobian has no spatial variation: [{min_j}, {max_j}]"
            );
        }

        println!(
            "Live Metal 3-Cascade IFFT Ocean (N={n}, 3x{n}x{n} = {} freqs): avg GPU frame time = {ms_per_frame:.3} ms/frame, foam_texels={total_foam_nonzero}",
            IFFT_CASCADE_COUNT * n * n,
        );

        assert!(
            total_foam_nonzero > 0,
            "Expected Jacobian folding whitecap foam under 16 m/s storm wind"
        );
    }

    fn readback_rgba16f_mip_layer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        mip_level: u32,
        layer: u32,
        mip_size: u32,
    ) -> Vec<[f32; 4]> {
        let unpadded_bytes_per_row = mip_size * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let total_bytes = (padded_bytes_per_row * mip_size) as u64;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ifft_ocean_mip_staging"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ifft_ocean_mip_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(mip_size),
                },
            },
            wgpu::Extent3d {
                width: mip_size,
                height: mip_size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, total_bytes as usize)
            .expect("GPU mip texture readback must succeed");
        let mut out = Vec::with_capacity((mip_size * mip_size) as usize);
        for y in 0..mip_size as usize {
            let row_off = y * (padded_bytes_per_row as usize);
            for x in 0..mip_size as usize {
                let off = row_off + x * 8;
                let r = crate::f16_bits_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g =
                    crate::f16_bits_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b =
                    crate::f16_bits_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                let a =
                    crate::f16_bits_to_f32(u16::from_le_bytes([raw[off + 6], raw[off + 7]]));
                out.push([r, g, b, a]);
            }
        }
        out
    }

    #[test]
    fn ocean_mip_level_count_clamps_safely_to_grid_dimensions() {
        assert_eq!(clamped_ocean_mip_levels(1), 1);
        assert_eq!(clamped_ocean_mip_levels(4), 3);
        assert_eq!(clamped_ocean_mip_levels(8), 4);
        assert_eq!(clamped_ocean_mip_levels(16), 5);
        assert_eq!(clamped_ocean_mip_levels(32), 5);
        assert_eq!(clamped_ocean_mip_levels(64), 5);
        assert_eq!(clamped_ocean_mip_levels(128), 5);
        assert_eq!(clamped_ocean_mip_levels(256), 5);
        assert_eq!(IfftGridSize::Size64.mip_level_count(), 5);
        assert_eq!(IfftGridSize::Size128.mip_level_count(), 5);
        assert_eq!(IfftGridSize::Size256.mip_level_count(), 5);
    }

    #[test]
    fn live_metal_ocean_textures_have_populated_5_level_mipmaps_and_valid_normals() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live ocean mipmap test"
            );
            return;
        };

        for &grid_size in &[IfftGridSize::Size64, IfftGridSize::Size128] {
            let config = IfftOceanConfig {
                grid_size,
                wind_speed_mps: 16.0,
                fetch_km: 150.0,
                choppiness: 1.35,
                foam_threshold: 0.90,
                ..IfftOceanConfig::default()
            };

            let ocean = IfftOceanGpu::new(device, queue, config);
            let expected_mips = grid_size.mip_level_count();
            assert!(
                ocean.normal_foam_texture().mip_level_count() > 1,
                "normal_foam_tex must have > 1 mip level"
            );
            assert_eq!(ocean.normal_foam_texture().mip_level_count(), expected_mips);
            assert_eq!(ocean.displacement_texture().mip_level_count(), expected_mips);
            assert_eq!(ocean.mip_level_count(), expected_mips);

            // Verify full-mip-chain D2Array views bind cleanly with a trilinear sampler.
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("test_ifft_trilinear_sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            });
            let sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test_ifft_sample_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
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
            let _sample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test_ifft_sample_bg"),
                layout: &sample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(ocean.displacement_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(ocean.normal_foam_view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });

            for step in 0..3 {
                ocean.step_gpu(device, queue, 0.5 + (step as f32) * (1.0 / 60.0), 1.0 / 60.0);
            }
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("ocean mipmap step poll must succeed");
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "wgpu validation error during mipmap ocean step/binding: {err:?}"
            );

            let n = grid_size.as_u32();
            for layer in 0..(IFFT_CASCADE_COUNT as u32) {
                let mut prev_nf: Option<(u32, Vec<[f32; 4]>)> = None;
                let mut prev_disp: Option<(u32, Vec<[f32; 4]>)> = None;

                for mip in 0..expected_mips {
                    let mip_size = (n >> mip).max(1);
                    let nf_texels = readback_rgba16f_mip_layer(
                        device,
                        queue,
                        ocean.normal_foam_texture(),
                        mip,
                        layer,
                        mip_size,
                    );
                    let disp_texels = readback_rgba16f_mip_layer(
                        device,
                        queue,
                        ocean.displacement_texture(),
                        mip,
                        layer,
                        mip_size,
                    );

                    assert_eq!(nf_texels.len(), (mip_size * mip_size) as usize);
                    assert_eq!(disp_texels.len(), (mip_size * mip_size) as usize);

                    let mut min_nx = f32::INFINITY;
                    let mut max_nx = f32::NEG_INFINITY;
                    let mut sum_h2 = 0.0_f64;

                    for (idx, (&nf, &disp)) in nf_texels.iter().zip(disp_texels.iter()).enumerate() {
                        for v in nf.iter().chain(disp.iter()) {
                            assert!(
                                v.is_finite(),
                                "Non-finite value at grid={n}, cascade={layer}, mip={mip}, texel={idx}: {v}"
                            );
                        }
                        assert!(
                            nf[1] > 0.0,
                            "Normal Y must point upward at grid={n}, cascade={layer}, mip={mip}, texel={idx}: {:?}",
                            nf
                        );
                        let n_len = (nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]).sqrt();
                        assert!(
                            (n_len - 1.0).abs() < 0.02,
                            "Normal must be unit length within f16 precision at grid={n}, cascade={layer}, mip={mip}, texel={idx}: len={n_len}, nf={:?}",
                            nf
                        );
                        assert!(
                            (0.0..=1.0).contains(&nf[3]),
                            "Foam out of [0, 1] at grid={n}, cascade={layer}, mip={mip}: {}",
                            nf[3]
                        );
                        min_nx = min_nx.min(nf[0]);
                        max_nx = max_nx.max(nf[0]);
                        sum_h2 += (disp[1] as f64) * (disp[1] as f64);
                    }

                    let rms_h = (sum_h2 / ((mip_size * mip_size) as f64)).sqrt();
                    assert!(
                        (max_nx - min_nx) > 1e-3,
                        "Normal mip level {mip} (grid={n}, cascade={layer}) appears unpopulated/constant: nx in [{min_nx}, {max_nx}]"
                    );
                    assert!(
                        rms_h > 1e-4,
                        "Displacement mip level {mip} (grid={n}, cascade={layer}) appears flat/empty: rms_h={rms_h}"
                    );

                    // Verify exact 2x2 box filter + normal renormalization against previous mip
                    if let (Some((prev_size, ref p_nf)), Some((_, ref p_disp))) =
                        (prev_nf, prev_disp)
                    {
                        let mut max_nf_diff = 0.0_f32;
                        let mut max_disp_diff = 0.0_f32;
                        for y in 0..mip_size {
                            for x in 0..mip_size {
                                let sx0 = x * 2;
                                let sy0 = y * 2;
                                let idx00 = (sy0 * prev_size + sx0) as usize;
                                let idx10 = (sy0 * prev_size + sx0 + 1) as usize;
                                let idx01 = ((sy0 + 1) * prev_size + sx0) as usize;
                                let idx11 = ((sy0 + 1) * prev_size + sx0 + 1) as usize;

                                let mut avg_nf = [0.0_f32; 4];
                                let mut avg_disp = [0.0_f32; 4];
                                for c in 0..4 {
                                    avg_nf[c] = 0.25
                                        * (p_nf[idx00][c]
                                            + p_nf[idx10][c]
                                            + p_nf[idx01][c]
                                            + p_nf[idx11][c]);
                                    avg_disp[c] = 0.25
                                        * (p_disp[idx00][c]
                                            + p_disp[idx10][c]
                                            + p_disp[idx01][c]
                                            + p_disp[idx11][c]);
                                }
                                let len = (avg_nf[0] * avg_nf[0]
                                    + avg_nf[1] * avg_nf[1]
                                    + avg_nf[2] * avg_nf[2])
                                    .sqrt();
                                let expected_nf = if len > 1e-4 {
                                    [
                                        avg_nf[0] / len,
                                        avg_nf[1] / len,
                                        avg_nf[2] / len,
                                        avg_nf[3].clamp(0.0, 1.0),
                                    ]
                                } else {
                                    [0.0, 1.0, 0.0, avg_nf[3].clamp(0.0, 1.0)]
                                };

                                let dst_idx = (y * mip_size + x) as usize;
                                for c in 0..4 {
                                    max_nf_diff = max_nf_diff
                                        .max((nf_texels[dst_idx][c] - expected_nf[c]).abs());
                                    max_disp_diff = max_disp_diff
                                        .max((disp_texels[dst_idx][c] - avg_disp[c]).abs());
                                }
                            }
                        }
                        assert!(
                            max_nf_diff < 0.02,
                            "2x2 box-filter normal/foam mismatch at grid={n}, cascade={layer}, mip={mip}: max_diff={max_nf_diff}"
                        );
                        assert!(
                            max_disp_diff < 0.02,
                            "2x2 box-filter displacement mismatch at grid={n}, cascade={layer}, mip={mip}: max_diff={max_disp_diff}"
                        );
                    }

                    prev_nf = Some((mip_size, nf_texels));
                    prev_disp = Some((mip_size, disp_texels));
                }
            }
        }
    }

    #[test]
    fn quartic_chop_lowpass_and_downwind_crest_lean_physics_on_cpu_and_metal() {
        // 1. CPU math checks: quartic chop(k) knee & floor, odd downwind crest lean
        assert!((quartic_chop_lowpass(0.0) - 1.0).abs() < 1e-6);
        assert!(
            quartic_chop_lowpass(0.05) > 0.99,
            "125 m swell must keep >99% choppiness"
        );
        assert!(
            (quartic_chop_lowpass(IFFT_CHOP_FALLOFF_RAD_PER_M) - 0.60).abs() < 1e-5,
            "Knee k=0.28 must land at midpoint (1.0 + 0.20)/2 = 0.60"
        );
        assert!(
            quartic_chop_lowpass(5.0) < 0.2001,
            "Short capillary ripples must sit at chopFloor=0.20"
        );
        assert!(quartic_chop_lowpass(0.1) > quartic_chop_lowpass(0.5));
        assert!(quartic_chop_lowpass(0.5) > quartic_chop_lowpass(2.5));

        let lean_fwd = crest_lean_weight([1.0, 0.0], 0.0, 1.0);
        let lean_back = crest_lean_weight([-1.0, 0.0], 0.0, 1.0);
        let lean_perp = crest_lean_weight([0.0, 1.0], 0.0, 1.0);
        assert!((lean_fwd - IFFT_CHOP_LEAN).abs() < 1e-6);
        assert!((lean_back + IFFT_CHOP_LEAN).abs() < 1e-6);
        assert!(lean_perp.abs() < 1e-6);

        // 2. Live Metal GPU check: monochromatic downwind mode (kx > 0, kz = 0, wind_dir = 0)
        //    proves downwind propagation, forward crest lean (Dx > 0 at peak), and max
        //    compression (min lambda_min) shifting ahead (+X) of the height crest.
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must validate quartic chop + crest lean");
            }
            return;
        };

        let n = 64usize;
        let patch_len = 250.0_f32;
        let config = IfftOceanConfig {
            grid_size: IfftGridSize::Size64,
            wind_speed_mps: 14.0,
            wind_dir_rad: 0.0,
            choppiness: 1.0,
            foam_threshold: 0.85,
            cascades: [
                IfftCascadeParams {
                    patch_length_m: patch_len,
                    k_min: 0.0001,
                    k_max: 0.55,
                    choppiness: 1.0,
                    amplitude_scale: 1.0,
                    seed_offset: 1.0,
                },
                IfftCascadeParams::default_three_cascades()[1],
                IfftCascadeParams::default_three_cascades()[2],
            ],
            ..IfftOceanConfig::default()
        };

        // Inject a clean monochromatic wave at centered index (nx = +2, nz = 0) -> k = 4pi/250 = 0.0503 rad/m.
        // Both +k and -k carry omega in .z (matching Pass 1 cs_init_h0_spectrum).
        let mut h0_init = vec![[0.0_f32; 4]; IFFT_CASCADE_COUNT * n * n];
        let half_n = n / 2;
        let kx = 2.0 * std::f32::consts::TAU / patch_len;
        let (omega, _) = finite_depth_dispersion(kx, config.depth_m, config.gravity);
        let mono_idx = half_n * n + (half_n + 2);
        let conj_idx = half_n * n + (half_n - 2);
        h0_init[mono_idx] = [1.25, 0.0, omega, kx];
        h0_init[conj_idx] = [0.0, 0.0, omega, kx];

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test_mono_chop_lean_wgsl"),
            source: wgpu::ShaderSource::Wgsl(IFFT_OCEAN_WGSL.into()),
        });
        let vec4_bytes = std::mem::size_of::<[f32; 4]>() as u64;
        let total_texels = IFFT_CASCADE_COUNT * n * n;
        let packed_texels = IFFT_TOTAL_PACKED_SLICES * n * n;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mono_u"),
            contents: bytemuck::bytes_of(&config.to_gpu_uniforms(0.0, 1.0 / 60.0)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let h0_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mono_h0"),
            contents: bytemuck::cast_slice(&h0_init),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let spec_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mono_spec"),
            size: (packed_texels as u64) * vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let disp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mono_disp"),
            size: (total_texels as u64) * vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let nf_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mono_nf"),
            size: (total_texels as u64) * vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tex_extent = wgpu::Extent3d {
            width: n as u32,
            height: n as u32,
            depth_or_array_layers: IFFT_CASCADE_COUNT as u32,
        };
        let make_tex = |label: &str, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: tex_extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let disp_tex = make_tex("mono_disp_tex", wgpu::TextureFormat::Rgba16Float);
        let nf_tex = make_tex("mono_nf_tex", wgpu::TextureFormat::Rgba16Float);
        let hist_src_tex = make_tex("mono_hist_src", wgpu::TextureFormat::R16Float);
        let hist_dst_tex = make_tex("mono_hist_dst", wgpu::TextureFormat::R16Float);
        let view_desc = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(IFFT_CASCADE_COUNT as u32),
            ..Default::default()
        };
        let hist_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bgl_te = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[bgl_uniform(0), bgl_storage(2, true), bgl_storage(3, false)],
        });
        let bgl_ifft = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[bgl_uniform(0), bgl_storage(3, false)],
        });
        let bgl_merge = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                bgl_uniform(0),
                bgl_storage(6, true),
                bgl_storage_tex_2d_array(10),
                bgl_storage_tex_2d_array(11),
                bgl_filterable_tex_2d_array(16),
                bgl_storage_tex_2d_array_fmt(17, wgpu::TextureFormat::R16Float),
                bgl_filtering_sampler(18),
            ],
        });
        let bgl_rb = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                bgl_uniform(0),
                bgl_storage(6, true),
                bgl_storage(8, false),
                bgl_storage(9, false),
                bgl_sampled_tex_2d_array(16),
            ],
        });
        let make_pipe = |entry: &str, bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_te = make_pipe("cs_time_evolve_spectrum", &bgl_te);
        let p_h = make_pipe("cs_stockham_ifft_horizontal", &bgl_ifft);
        let p_v = make_pipe("cs_stockham_ifft_vertical", &bgl_ifft);
        let p_m = make_pipe("cs_merge_displacement_normal_foam", &bgl_merge);
        let p_rb = make_pipe("cs_extract_readback_fields", &bgl_rb);

        let bg_te = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl_te,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: h0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: spec_buf.as_entire_binding() },
            ],
        });
        let bg_ifft = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl_ifft,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: spec_buf.as_entire_binding() },
            ],
        });
        let disp_v = disp_tex.create_view(&view_desc);
        let nf_v = nf_tex.create_view(&view_desc);
        let hs_v = hist_src_tex.create_view(&view_desc);
        let hd_v = hist_dst_tex.create_view(&view_desc);
        let bg_m = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl_merge,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: spec_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&disp_v) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&nf_v) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&hs_v) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&hd_v) },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::Sampler(&hist_samp) },
            ],
        });
        let bg_rb = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl_rb,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: spec_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: disp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: nf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&hd_v) },
            ],
        });

        let run_at_time = |time_s: f32| -> Vec<[f32; 4]> {
            queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&config.to_gpu_uniforms(time_s, 1.0 / 60.0)));
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (n * n) as u64 * vec4_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_te);
                pass.set_bind_group(0, &bg_te, &[]);
                pass.dispatch_workgroups((n as u32).div_ceil(8), (n as u32).div_ceil(8), 3);

                pass.set_pipeline(&p_h);
                pass.set_bind_group(0, &bg_ifft, &[]);
                pass.dispatch_workgroups(1, (n as u32) / 8, IFFT_TOTAL_PACKED_SLICES as u32);

                pass.set_pipeline(&p_v);
                pass.set_bind_group(0, &bg_ifft, &[]);
                pass.dispatch_workgroups((n as u32) / 8, 1, IFFT_TOTAL_PACKED_SLICES as u32);

                pass.set_pipeline(&p_m);
                pass.set_bind_group(0, &bg_m, &[]);
                pass.dispatch_workgroups((n as u32).div_ceil(8), (n as u32).div_ceil(8), 3);

                pass.set_pipeline(&p_rb);
                pass.set_bind_group(0, &bg_rb, &[]);
                pass.dispatch_workgroups((n as u32).div_ceil(8), (n as u32).div_ceil(8), 3);
            }
            enc.copy_buffer_to_buffer(&disp_buf, 0, &staging, 0, (n * n) as u64 * vec4_bytes);
            queue.submit(Some(enc.finish()));
            let raw = read_mapped_bytes(device, &staging, n * n * 16).expect("readback");
            bytemuck::cast_slice(&raw).to_vec()
        };

        let row_t0 = run_at_time(0.0);
        // At x = 0 (index 0, row 0), H = 1.25 (peak) and Dx = 1.25 * chop * 0.62 > 0 (forward lean!)
        let d0 = row_t0[0];
        let expected_chop = quartic_chop_lowpass(kx);
        let expected_dx0 = d0[1] * IFFT_CHOP_LEAN * expected_chop;
        assert!(
            (d0[0] - expected_dx0).abs() < 1e-4 && d0[0] > 0.70,
            "Monochromatic crest at x=0 must lean forward (+X): Dx={}, expected={}",
            d0[0],
            expected_dx0
        );
        // Minimum lambda_min (maximum horizontal compression) must sit AHEAD of the crest (x in 1..16), NOT at x=0
        let (min_x, min_l) = (0..n / 2)
            .map(|x| (x, row_t0[x][3]))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("non-empty");
        assert!(
            (1..16).contains(&min_x) && min_l < row_t0[0][3],
            "Max compression (min lambda_min) must sit ahead of crest in +X: min_x={min_x}, min_l={min_l}, crest_l={}",
            row_t0[0][3]
        );

        // Advance time: crest phase (mode 2 across 64 texels -> wavelength = 32 texels) must move DOWNWIND (+X)
        let row_t1 = run_at_time(1.0);
        let (peak_x_t1, _) = (0..n / 2)
            .map(|x| (x, row_t1[x][1]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("non-empty");
        assert!(
            (1..16).contains(&peak_x_t1),
            "Wave crest must propagate downwind (+X) as time advances: peak_x_t1={peak_x_t1}"
        );
    }

    #[test]
    fn analytic_lambda_min_tent_blur_and_wind_drift_foam_on_cpu_and_metal() {
        // 1. CPU analytic lambda_min checks
        assert!((analytic_jacobian_lambda_min(1.0, 1.0, 0.0) - 1.0).abs() < 1e-6);
        // Uniaxial compression: det(J) = 0.4 * 1.6 = 0.64, while lambda_min = 0.40
        let l_uni = analytic_jacobian_lambda_min(0.4, 1.6, 0.0);
        assert!((l_uni - 0.4).abs() < 1e-6 && l_uni < 0.4 * 1.6);
        // Pure shear: [[1, 0.5], [0.5, 1]] -> eigenvalues 1.5 and 0.5
        assert!((analytic_jacobian_lambda_min(1.0, 1.0, 0.5) - 0.5).abs() < 1e-6);

        // 2. Live Metal verification of 4-tap +-0.5 tent blur + 0.03*U10 downwind drift
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must test live foam tent blur & wind drift");
            }
            return;
        };

        let n = 64usize;
        let mut config = IfftOceanConfig {
            grid_size: IfftGridSize::Size64,
            wind_speed_mps: 35.0,
            wind_dir_rad: 0.0, // +X downwind
            choppiness: 1.55,
            foam_threshold: 0.90,
            foam_decay_rate: 0.20,
            ..IfftOceanConfig::default()
        };
        let mut ocean = IfftOceanGpu::new(device, queue, config);
        for s in 0..3 {
            ocean.step_gpu(device, queue, 0.2 + (s as f32) * (1.0 / 60.0), 1.0 / 60.0);
        }

        // Freeze new wave injection (amplitude_scale = 0.0) so existing foam evolves purely under
        // 4-tap +-0.5 tent blur, 0.03*U10 wind drift, and exponential decay.
        for c in &mut config.cascades {
            c.amplitude_scale = 0.0;
        }
        ocean.rebuild_h0_spectrum(device, queue, config);

        // Verify dt = 0.0 pause guard preserves finite foam without NaN
        ocean.step_gpu(device, queue, 0.5, 0.0);
        let rb_before = ocean
            .readback_cascade_fields(device, queue)
            .expect("before readback");

        // Measure Cascade 2 (L = 17 m -> 0.03 * 35 m/s * 0.40 s = 0.42 m ~ 1.58 texels downwind)
        // Use Cascade 0 if Cascade 2 had sparse initial foam; pick the cascade with highest initial foam sum.
        let mut best_c = 0usize;
        let mut best_sum = -1.0_f64;
        for c in 0..IFFT_CASCADE_COUNT {
            let s: f64 = rb_before
                .cascade_normal_foam(c)
                .iter()
                .map(|v| v[3] as f64)
                .sum();
            if s > best_sum {
                best_sum = s;
                best_c = c;
            }
        }
        assert!(best_sum > 0.5, "Expected initial foam to track drift/blur: sum={best_sum}");

        let circular_phase_x = |nf: &[[f32; 4]]| -> (f64, f64, f64, f64) {
            let mut sum_f = 0.0_f64;
            let mut max_f = 0.0_f64;
            let mut cx = 0.0_f64;
            let mut sx = 0.0_f64;
            for y in 0..n {
                for x in 0..n {
                    let f = nf[y * n + x][3] as f64;
                    assert!(f.is_finite() && (0.0..=1.0).contains(&f));
                    sum_f += f;
                    max_f = max_f.max(f);
                    let ang = std::f64::consts::TAU * (x as f64) / (n as f64);
                    cx += f * ang.cos();
                    sx += f * ang.sin();
                }
            }
            let mean_f = sum_f / ((n * n) as f64);
            (sx.atan2(cx), max_f, mean_f, sum_f)
        };

        let (phase_before, max_before, mean_before, _) =
            circular_phase_x(rb_before.cascade_normal_foam(best_c));

        let step_dt = 0.15_f32;
        let num_steps = 8u32;
        for s in 1..=num_steps {
            ocean.step_gpu(device, queue, 0.5 + (s as f32) * step_dt, step_dt);
        }
        let rb_after = ocean
            .readback_cascade_fields(device, queue)
            .expect("after readback");

        let (phase_after, max_after, mean_after, _) =
            circular_phase_x(rb_after.cascade_normal_foam(best_c));

        // Unwrap circular delta in (-pi, pi]
        let mut d_phase = phase_after - phase_before;
        while d_phase <= -std::f64::consts::PI {
            d_phase += std::f64::consts::TAU;
        }
        while d_phase > std::f64::consts::PI {
            d_phase -= std::f64::consts::TAU;
        }
        let patch_l = config.cascades[best_c].patch_length_m as f64;
        let expected_drift_m =
            (IFFT_FOAM_DRIFT_FRACTION as f64) * (config.wind_speed_mps as f64) * ((num_steps as f64) * (step_dt as f64));
        let measured_drift_m = d_phase * patch_l / std::f64::consts::TAU;
        println!(
            "Foam tent blur + wind drift (cascade={best_c}, L={patch_l}m): expected_drift={expected_drift_m:.3}m, measured_drift={measured_drift_m:.3}m, peak/mean: {:.3} -> {:.3}",
            max_before / mean_before.max(1e-6),
            max_after / mean_after.max(1e-6),
        );

        assert!(
            measured_drift_m > 0.0 && (measured_drift_m - expected_drift_m).abs() < 0.35 * expected_drift_m.max(0.5),
            "Foam must drift downwind by ~0.03*U10*t: expected={expected_drift_m:.3}m, measured={measured_drift_m:.3}m"
        );
        assert!(
            (max_after / mean_after.max(1e-6)) < (max_before / mean_before.max(1e-6)),
            "4-tap tent blur must smooth foam peaks relative to mean"
        );
    }

    #[test]
    fn toksvig_roughness_and_jerlov_1c_2tap_crest_sss_on_cpu_and_live_metal() {
        // 1. CPU Solonenko-Mobley Jerlov 1C & Toksvig roughness checks
        let mu = solonenko_mobley_jerlov_1c_mu();
        assert!((mu[0] - 0.428933).abs() < 1e-4, "Jerlov 1C R mu={}", mu[0]);
        assert!((mu[1] - 0.153794).abs() < 1e-4, "Jerlov 1C G mu={}", mu[1]);
        assert!((mu[2] - 0.213026).abs() < 1e-4, "Jerlov 1C B mu={}", mu[2]);
        assert!(mu[1] < mu[2] && mu[2] < mu[0], "1C must transmit green/blue far better than red");

        let sss_backlit = eval_jerlov_1c_2tap_crest_sss(
            0.9,
            1.6,
            [0.0, 0.707, -0.707],
            [0.0, 0.2, -0.98],
            [0.0, 0.2, 0.98],
            [1.0, 0.96, 0.88],
            1.0,
        );
        assert!(
            sss_backlit[1] > sss_backlit[0] && sss_backlit[2] > sss_backlit[0],
            "Backlit Jerlov 1C crest must glow emerald-teal: {:?}",
            sss_backlit
        );
        let sss_frontlit = eval_jerlov_1c_2tap_crest_sss(
            0.9,
            1.6,
            [0.0, 0.707, 0.707],
            [0.0, 0.2, -0.98],
            [0.0, 0.2, 0.98],
            [1.0, 0.96, 0.88],
            1.0,
        );
        assert!(sss_frontlit.iter().all(|&v| v.abs() < 1e-6));

        let patch_lengths = [250.0, 67.0, 17.0];
        let sloped_normals = [
            [0.12, 0.985, -0.12],
            [-0.22, 0.965, 0.14],
            [0.30, 0.92, -0.25],
        ];
        let near_cpu = eval_toksvig_ocean_roughness(&sloped_normals, &patch_lengths, 0.03, 8.0, 0.0);
        let far_cpu = eval_toksvig_ocean_roughness(&sloped_normals, &patch_lengths, 8.0, 2500.0, 0.0);
        assert!(
            far_cpu.lost_var > near_cpu.lost_var
                && far_cpu.roughness > near_cpu.roughness
                && far_cpu.spec_roughness > near_cpu.spec_roughness,
            "Toksvig lostVar must raise distant horizon roughness: near={near_cpu:?}, far={far_cpu:?}"
        );

        // 2. Live Metal validation & execution of IFFT_OCEAN_SHADING_WGSL over real IfftOceanGpu mipmaps
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute IFFT_OCEAN_SHADING_WGSL probe");
            }
            return;
        };

        let config = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 16.0,
            choppiness: 1.25,
            ..IfftOceanConfig::default()
        };
        let ocean = IfftOceanGpu::new(device, queue, config);
        for s in 0..4 {
            ocean.step_gpu(device, queue, 0.4 + (s as f32) * (1.0 / 60.0), 1.0 / 60.0);
        }

        let rb = ocean
            .readback_cascade_fields(device, queue)
            .expect("readback must succeed");
        let n = config.grid_size.as_usize();
        let disp0 = rb.cascade_displacement(0);
        let nf0 = rb.cascade_normal_foam(0);
        let nf1 = rb.cascade_normal_foam(1);
        let nf2 = rb.cascade_normal_foam(2);
        // Find a steep upper-crest location in world space across all 3 cascades so the wave wall
        // has a genuine steep face backlit by a low golden-hour sun.
        let mut best_score = f32::NEG_INFINITY;
        let mut best_xz = [0.0_f32; 2];
        let mut best_n = [0.0_f32, 1.0, 0.0];
        let dx0 = config.cascades[0].patch_length_m / n as f32;
        for gy in 0..n {
            for gx in 0..n {
                let idx0 = gy * n + gx;
                let h0 = disp0[idx0][1];
                if h0 < 1.5 {
                    continue;
                }
                let wx = (gx as f32 + 0.5) * dx0;
                let wz = (gy as f32 + 0.5) * dx0;
                let sample_slope = |nf: &[[f32; 4]], patch_l: f32| -> [f32; 2] {
                    let u = (wx / patch_l).rem_euclid(1.0) * (n as f32);
                    let v = (wz / patch_l).rem_euclid(1.0) * (n as f32);
                    let ix = (u as usize).min(n - 1);
                    let iy = (v as usize).min(n - 1);
                    let nv = nf[iy * n + ix];
                    let ny = nv[1].max(0.25);
                    [-nv[0] / ny, -nv[2] / ny]
                };
                let s0 = sample_slope(nf0, config.cascades[0].patch_length_m);
                let s1 = sample_slope(nf1, config.cascades[1].patch_length_m);
                let s2 = sample_slope(nf2, config.cascades[2].patch_length_m);
                let sx = s0[0] + s1[0] + s2[0];
                let sz = s0[1] + s1[1] + s2[1];
                let inv_l = 1.0 / (sx * sx + 1.0 + sz * sz).sqrt();
                let n_tot = [-sx * inv_l, inv_l, -sz * inv_l];
                let slope_mag = (n_tot[0] * n_tot[0] + n_tot[2] * n_tot[2]).sqrt();
                let score = h0 + 4.0 * slope_mag;
                if score > best_score {
                    best_score = score;
                    best_xz = [wx, wz];
                    best_n = n_tot;
                }
            }
        }
        let world_x = best_xz[0];
        let world_z = best_xz[1];
        let horiz_len = (best_n[0] * best_n[0] + best_n[2] * best_n[2]).sqrt().max(1e-4);
        let hx = best_n[0] / horiz_len;
        let hz = best_n[2] / horiz_len;

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct ShadeProbeIn {
            world_xz_foot_dist: [f32; 4],
            view_dir_sss: [f32; 4],
            sun_dir_pad: [f32; 4],
            sun_col_pad: [f32; 4],
        }

        #[repr(C)]
        #[derive(Clone, Copy, Debug, Pod, Zeroable)]
        struct ShadeProbeOut {
            normal_rough: [f32; 4],
            lost_spec_crest_foam: [f32; 4],
            sss_glow_pad: [f32; 4],
        }

        let probes = [
            // 0: Near-field open water
            ShadeProbeIn {
                world_xz_foot_dist: [42.0, 19.0, 0.04, 10.0],
                view_dir_sss: [0.0, 0.25, -0.968, 1.0],
                sun_dir_pad: [0.0, 0.20, 0.98, 0.0],
                sun_col_pad: [1.0, 0.96, 0.88, 0.0],
            },
            // 1: Distant horizon (large footprint + long view distance)
            ShadeProbeIn {
                world_xz_foot_dist: [42.0, 19.0, 8.0, 2500.0],
                view_dir_sss: [0.0, 0.05, -0.998, 1.0],
                sun_dir_pad: [0.0, 0.20, 0.98, 0.0],
                sun_col_pad: [1.0, 0.96, 0.88, 0.0],
            },
            // 2: Backlit wave crest wall (low golden-hour sun behind wave face, camera facing wall)
            ShadeProbeIn {
                world_xz_foot_dist: [world_x, world_z, 0.12, 25.0],
                view_dir_sss: [hx * 0.99, 0.14, hz * 0.99, 1.0],
                sun_dir_pad: [-hx * 0.995, 0.08, -hz * 0.995, 0.0],
                sun_col_pad: [1.0, 0.96, 0.88, 0.0],
            },
            // 3: Front-lit wave crest (sun aligned with normal: dot(N, sun_dir) > 0 -> 0 SSS)
            ShadeProbeIn {
                world_xz_foot_dist: [world_x, world_z, 0.12, 25.0],
                view_dir_sss: [hx * 0.99, 0.14, hz * 0.99, 1.0],
                sun_dir_pad: [hx * 0.35, 0.93, hz * 0.35, 0.0],
                sun_col_pad: [1.0, 0.96, 0.88, 0.0],
            },
        ];

        let probe_wgsl = format!(
            "{IFFT_OCEAN_SHADING_WGSL}
struct ProbeIn {{
    world_xz_foot_dist: vec4<f32>,
    view_dir_sss: vec4<f32>,
    sun_dir_pad: vec4<f32>,
    sun_col_pad: vec4<f32>,
}}
struct ProbeOut {{
    normal_rough: vec4<f32>,
    lost_spec_crest_foam: vec4<f32>,
    sss_glow_pad: vec4<f32>,
}}
@group(0) @binding(0) var disp_tex: texture_2d_array<f32>;
@group(0) @binding(1) var nf_tex: texture_2d_array<f32>;
@group(0) @binding(2) var ocean_samp: sampler;
@group(0) @binding(3) var<storage, read> probes_in: array<ProbeIn>;
@group(0) @binding(4) var<storage, read_write> probes_out: array<ProbeOut>;

@compute @workgroup_size(4, 1, 1)
fn cs_test_ocean_shading_probe(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= 4u) {{ return; }}
    let p = probes_in[i];
    let s = eval_ifft_ocean_toksvig_and_sss(
        disp_tex,
        nf_tex,
        ocean_samp,
        p.world_xz_foot_dist.xy,
        vec3<f32>(250.0, 67.0, 17.0),
        128.0,
        p.world_xz_foot_dist.z,
        p.world_xz_foot_dist.w,
        normalize(p.view_dir_sss.xyz),
        normalize(p.sun_dir_pad.xyz),
        p.sun_col_pad.xyz,
        p.view_dir_sss.w,
    );
    probes_out[i] = ProbeOut(
        vec4<f32>(s.normal, s.roughness),
        vec4<f32>(s.lost_var, s.spec_roughness, s.crest_rel_m, s.foam),
        vec4<f32>(s.sss_glow, 1.0),
    );
}}
"
        );

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test_ifft_ocean_shading_wgsl"),
            source: wgpu::ShaderSource::Wgsl(probe_wgsl.into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("test_shade_trilinear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("probe_in"),
            contents: bytemuck::cast_slice(&probes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = std::mem::size_of::<[ShadeProbeOut; 4]>() as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_test_ocean_shading_probe"),
            layout: None,
            module: &sm,
            entry_point: Some("cs_test_ocean_shading_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe_bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ocean.displacement_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(ocean.normal_foam_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        queue.submit(Some(enc.finish()));
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "IFFT_OCEAN_SHADING_WGSL Metal validation error: {err:?}");

        let raw = read_mapped_bytes(device, &staging, out_bytes as usize).expect("probe readback");
        let gpu_out: &[ShadeProbeOut] = bytemuck::cast_slice(&raw);

        let near = gpu_out[0];
        let horizon = gpu_out[1];
        let backlit_crest = gpu_out[2];
        let frontlit_crest = gpu_out[3];

        assert!(
            horizon.normal_rough[3] > near.normal_rough[3]
                && horizon.lost_spec_crest_foam[0] > near.lost_spec_crest_foam[0]
                && horizon.lost_spec_crest_foam[1] > near.lost_spec_crest_foam[1],
            "Distant horizon must gain Toksvig roughness & lostVar: near={near:?}, horizon={horizon:?}"
        );
        assert!(
            backlit_crest.lost_spec_crest_foam[2] > 0.1,
            "2-tap crest probe must detect positive proudness at wave crest: crest_rel_m={}",
            backlit_crest.lost_spec_crest_foam[2]
        );
        assert!(
            backlit_crest.sss_glow_pad[1] > backlit_crest.sss_glow_pad[0]
                && backlit_crest.sss_glow_pad[2] > backlit_crest.sss_glow_pad[0]
                && backlit_crest.sss_glow_pad[1] > 0.01,
            "Backlit wave crest must emit emerald-teal Jerlov 1C SSS glow on Metal: {:?}",
            backlit_crest.sss_glow_pad
        );
        assert!(
            frontlit_crest.sss_glow_pad[0].abs() < 1e-5
                && frontlit_crest.sss_glow_pad[1].abs() < 1e-5
                && frontlit_crest.sss_glow_pad[2].abs() < 1e-5,
            "Front-lit slope must have 0 backlit SSS glow: {:?}",
            frontlit_crest.sss_glow_pad
        );
    }

    #[test]
    fn wave1_vram_diet_capabilities_and_m5_metal_perf_report() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute Wave 1 VRAM & perf verification"
            );
            return;
        };

        let caps = device_wrap
            .capabilities()
            .expect("NeptuneDevice capabilities must be populated");
        assert!(
            caps.max_compute_workgroup_storage_size >= 16_384,
            "Workgroup storage size too small: {}",
            caps.max_compute_workgroup_storage_size
        );
        assert!(
            caps.subgroup_min_size >= 4 && caps.subgroup_max_size >= caps.subgroup_min_size,
            "Invalid subgroup size range: {:?}",
            caps
        );
        println!("Wave 1 Hardware Capabilities: {caps:?}");

        // Verify steady-state VRAM across all 3 supported grid resolutions
        let ocean_64 = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size64,
                ..IfftOceanConfig::default()
            },
        );
        let ocean_128 = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size128,
                wind_speed_mps: 16.0,
                fetch_km: 150.0,
                choppiness: 1.35,
                foam_threshold: 0.90,
                ..IfftOceanConfig::default()
            },
        );
        let ocean_256 = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size256,
                ..IfftOceanConfig::default()
            },
        );

        let vram_64 = ocean_64.allocated_vram_bytes();
        let vram_128 = ocean_128.allocated_vram_bytes();
        let vram_256 = ocean_256.allocated_vram_bytes();

        // Wave 0 baseline @ Size128 was 7,535,776 B (7.187 MiB)
        const WAVE0_VRAM_128_BYTES: usize = 7_535_776;
        const MAX_ALLOWED_128_BYTES: usize = (4.5 * 1024.0 * 1024.0) as usize;
        let reduction_pct =
            100.0 * (1.0 - (vram_128 as f64) / (WAVE0_VRAM_128_BYTES as f64));
        println!(
            "Wave 1 Steady-State VRAM: Size64={:.3} MiB ({} B), Size128={:.3} MiB ({} B, -{:.2}% vs Wave 0 {:.3} MiB), Size256={:.3} MiB ({} B)",
            vram_64 as f64 / (1024.0 * 1024.0),
            vram_64,
            vram_128 as f64 / (1024.0 * 1024.0),
            vram_128,
            reduction_pct,
            WAVE0_VRAM_128_BYTES as f64 / (1024.0 * 1024.0),
            vram_256 as f64 / (1024.0 * 1024.0),
            vram_256,
        );
        assert!(
            vram_128 < MAX_ALLOWED_128_BYTES,
            "Size128 steady-state VRAM must be < 4.5 MiB, got {vram_128} B"
        );
        assert!(
            reduction_pct >= 45.0,
            "Expected >= 45% VRAM reduction vs Wave 0, got {reduction_pct:.2}%"
        );

        // End-to-end validation on Size256 as well (verifies 256-wide coalesced IFFT & 16x16 mip pyramid)
        ocean_256.step_gpu(device, queue, 0.5, 1.0 / 60.0);
        let rb_256 = ocean_256
            .readback_cascade_fields(device, queue)
            .expect("Size256 readback must succeed");
        assert_eq!(rb_256.displacement.len(), IFFT_CASCADE_COUNT * 256 * 256);
        let max_norm_err_256 = rb_256
            .cascade_normal_foam(0)
            .iter()
            .map(|n| ((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() - 1.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_norm_err_256 < 1e-5,
            "Size256 unit normal error too large: {max_norm_err_256}"
        );

        // Warm up GPU DVFS clocks, then measure steady-state Wave 1 frame time vs Wave 0 (0.275 ms/frame)
        for w in 0..16 {
            ocean_128.step_gpu(device, queue, 0.25 + (w as f32) * (1.0 / 60.0), 1.0 / 60.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("warm-up poll");

        let frames = 100_u32;
        let t_submit = Instant::now();
        for f in 1..=frames {
            ocean_128.step_gpu(device, queue, 0.6 + (f as f32) * (1.0 / 60.0), 1.0 / 60.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("step_gpu bench poll");
        let step_ms = t_submit.elapsed().as_secs_f64() * 1000.0 / (frames as f64);

        let t_batched = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        for f in 1..=frames {
            ocean_128.encode_step(&mut enc, queue, 2.5 + (f as f32) * (1.0 / 60.0), 1.0 / 60.0);
        }
        queue.submit(Some(enc.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("batched bench poll");
        let batched_ms = t_batched.elapsed().as_secs_f64() * 1000.0 / (frames as f64);

        const WAVE0_BASELINE_MS: f64 = 0.275;
        println!(
            "Wave 1 Apple M5 Metal Perf (N=128, 100 frames): step_gpu={step_ms:.3} ms/frame, batched_encode_step={batched_ms:.3} ms/frame vs Wave 0 baseline={WAVE0_BASELINE_MS:.3} ms/frame (batched speedup={:.2}x)",
            WAVE0_BASELINE_MS / batched_ms,
        );
    }

    #[test]
    fn ocean_supports_baseline_webgpu_limits_and_empty_features_fallback() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) else {
            assert!(!cfg!(target_os = "macos"), "macOS Metal adapter expected");
            return;
        };

        // Explicitly verify NeptuneCapabilities::detect + baseline Features::empty() / Limits::default()
        let _caps = crate::NeptuneCapabilities::detect(&adapter);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ocean_baseline_webgpu_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }))
        .expect("baseline WebGPU device creation must succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ocean = IfftOceanGpu::new(
            &device,
            &queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size64,
                wind_speed_mps: 16.0,
                choppiness: 1.25,
                ..IfftOceanConfig::default()
            },
        );
        ocean.step_gpu(&device, &queue, 0.5, 1.0 / 60.0);
        let rb = ocean
            .readback_cascade_fields(&device, &queue)
            .expect("baseline readback must succeed");
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Validation error under baseline Features::empty()/Limits::default(): {err:?}"
        );
        assert_eq!(rb.displacement.len(), IFFT_CASCADE_COUNT * 64 * 64);
    }

    #[test]
    fn wave_height_scale_defaults_to_legacy_look_and_scales_height() {
        // The default keeps the pre-fix amplitude: sqrt(2) * sqrt(0.25 S) == sqrt(0.5 S).
        let cfg = IfftOceanConfig::default();
        assert!((cfg.wave_height_scale - std::f32::consts::SQRT_2).abs() < 1e-7);
        let u = cfg.to_gpu_uniforms(0.0, 0.0);
        for (gpu, cpu) in u.cascades.iter().zip(cfg.cascades.iter()) {
            assert!((gpu.scale_seed_pad[0] - cpu.amplitude_scale * std::f32::consts::SQRT_2).abs() < 1e-6);
        }

        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) else {
            return;
        };
        let height_variance = |scale: f32| -> f64 {
            let ocean = IfftOceanGpu::new(
                &device,
                &queue,
                IfftOceanConfig { grid_size: IfftGridSize::Size64, wave_height_scale: scale, ..IfftOceanConfig::default() },
            );
            ocean.step_gpu(&device, &queue, 3.5, 0.125);
            let rb = ocean.readback_cascade_fields(&device, &queue).expect("readback");
            rb.displacement.iter().map(|d| f64::from(d[1]) * f64::from(d[1])).sum::<f64>() / rb.displacement.len() as f64
        };
        let (v1, v2) = (height_variance(1.0), height_variance(2.0));
        assert!(v1 > 0.0);
        assert!((v2 / v1 - 4.0).abs() < 1e-3, "doubling wave_height_scale must quadruple height variance, got {}", v2 / v1);
    }
}
