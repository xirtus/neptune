// SPDX-License-Identifier: MPL-2.0
//! 64-byte GPU-to-CPU asynchronous hydrodynamic acoustic telemetry ring (`NeptuneAcousticRing`, `MPL-2.0`).
//!
//! Performs single-pass workgroup-shared (`2.25 KB <= 4 KB`, `zero_initialize_workgroup_memory: false`)
//! GPU reductions directly over:
//! - [`crate::lip_extractor::GpuLipSegment`] cliff-lip outflow records (`cs_acoustic_reduce_lips`)
//! - [`crate::swe::GpuFluxCell`] shallow-water surf/rapids cells (`cs_acoustic_reduce_swe`)
//! - [`crate::ocean::IfftOceanGpu`] 3-cascade displacement & whitecap foam textures (`cs_acoustic_reduce_ocean`)
//!
//! Accumulates into a 64-byte [`NeptuneAcousticTelemetry`] GPU buffer and streams snapshots back
//! to the CPU through a 3-frame non-blocking `map_async` staging ring (`< 1 KB` total VRAM)
//! so game audio engines never stall the GPU pipeline.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::error::NeptuneError;
use crate::lip_extractor::GpuLipSegment;
use crate::ocean::IfftOceanGpu;
use crate::swe::GpuFluxCell;

/// Number of staging buffers in the non-blocking GPU-to-CPU telemetry ring.
pub const ACOUSTIC_RING_FRAMES: usize = 3;

/// Water density in `kg/m³` used to compute plunge-pool kinetic impact power (`0.5 * rho * Q * v_imp²`).
const WATER_DENSITY_KG_M3: f32 = 1000.0;

/// Compute workgroup thread count (1D `64` / 2D `8×8 = 64`).
const ACOUSTIC_WG_SIZE: u32 = 64;
const ACOUSTIC_WG_2D: u32 = 8;
const MAX_CACHED_BIND_GROUPS: usize = 8;

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_ERROR: u8 = 2;

/// 64-byte GPU-reduced hydrodynamic acoustic telemetry packet driving procedural/spatial water audio.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct NeptuneAcousticTelemetry {
    /// Integrated waterfall cliff discharge `Q` in `m³/s`.
    pub total_discharge_q: f32,
    /// Total plunge-pool kinetic impact power `W = 0.5 * rho * sum(Q * v_imp²)` in Watts (drives waterfall roar).
    pub impact_power_watts: f32,
    /// Integrated shallow-water surf/rapids breaking foam and flow energy (drives river rush & surf crash).
    pub swe_breaking_energy: f32,
    /// Open-ocean whitecap foam fraction in `0.0..=1.0` (drives open-ocean wind/swell hiss).
    pub ocean_whitecap_coverage: f32,
    /// Energy-weighted 3D acoustic source centroid X coordinate in world meters.
    pub submerged_centroid_x: f32,
    /// Energy-weighted 3D acoustic source centroid Y coordinate in world meters.
    pub submerged_centroid_y: f32,
    /// Energy-weighted 3D acoustic source centroid Z coordinate in world meters.
    pub submerged_centroid_z: f32,
    /// Discharge-weighted mean plunge impact speed in `m/s` (drives splash pitch / high-frequency hiss).
    pub mean_impact_velocity: f32,
    /// Number of active cliff-lip waterfall segments reduced on the GPU.
    pub active_lip_count: u32,
    /// Number of active fluid/spray particles reported by GPU simulation indirect args.
    pub active_particle_count: u32,
    /// Peak positive wave elevation above resting water level in meters.
    pub peak_wave_height_m: f32,
    /// Estimated Minnaert bubble / surf dominant frequency heuristic in Hertz for procedural audio synthesis.
    pub dominant_frequency_hz: f32,
    /// Monotonic simulation frame index corresponding to this GPU reduction snapshot.
    pub frame_index: u32,
    /// Packed `f16x2` coastal bands: low 16 bits = `swell_rumble`, high 16 bits = `lip_thunder_impact`.
    pub coastal_bands_ab: u32,
    /// Packed `f16x2` coastal bands: low 16 bits = `whitewater_hiss`, high 16 bits = `swash_pebble_recede`.
    pub coastal_bands_cd: u32,
    /// Barrel tube acoustic enclosure: low 16 bits = `tube_cover` quantized to `0..=65535`, upper 16 bits = flags.
    pub tube_enclosure_q16: u32,
}

const _: () = assert!(std::mem::size_of::<NeptuneAcousticTelemetry>() == 64);

/// Convert an `f32` value into an IEEE-754 binary16 half-float bit pattern.
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { ((frac >> 13) as u16).max(1) } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp);
        let rounded = (mant + 0x1000) >> 13;
        return sign | (rounded as u16);
    }
    let half_mant = (frac + 0x1000) >> 13;
    if half_mant >= 0x0400 {
        let inc_exp = new_exp + 1;
        if inc_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((inc_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | (half_mant as u16)
}

#[inline]
#[must_use]
fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16_bits(lo)) | (u32::from(f32_to_f16_bits(hi)) << 16)
}

impl NeptuneAcousticTelemetry {
    /// Unpack low-frequency deep/shoaling ocean swell rumble intensity (`coastal_bands_ab` low f16).
    #[inline]
    #[must_use]
    pub fn swell_rumble(&self) -> f32 {
        crate::error::f16_bits_to_f32((self.coastal_bands_ab & 0xFFFF) as u16)
    }

    /// Unpack plunging lip / heavy breaking-crest thunder impact (`coastal_bands_ab` high f16).
    #[inline]
    #[must_use]
    pub fn lip_thunder_impact(&self) -> f32 {
        crate::error::f16_bits_to_f32(((self.coastal_bands_ab >> 16) & 0xFFFF) as u16)
    }

    /// Unpack aerated surf / whitewater foam hiss (`coastal_bands_cd` low f16).
    #[inline]
    #[must_use]
    pub fn whitewater_hiss(&self) -> f32 {
        crate::error::f16_bits_to_f32((self.coastal_bands_cd & 0xFFFF) as u16)
    }

    /// Unpack shallow beach swash run-up / pebble-recede percolation (`coastal_bands_cd` high f16).
    #[inline]
    #[must_use]
    pub fn swash_pebble_recede(&self) -> f32 {
        crate::error::f16_bits_to_f32(((self.coastal_bands_cd >> 16) & 0xFFFF) as u16)
    }

    /// Unpack normalized barrel tube acoustic enclosure in `[0.0, 1.0]` (`tube_enclosure_q16` low u16).
    #[inline]
    #[must_use]
    pub fn tube_enclosure(&self) -> f32 {
        ((self.tube_enclosure_q16 & 0xFFFF) as f32) / 65535.0
    }

    /// Upper 16-bit coastal/tube acoustic status flags from `tube_enclosure_q16`.
    #[inline]
    #[must_use]
    pub const fn tube_enclosure_flags(&self) -> u16 {
        ((self.tube_enclosure_q16 >> 16) & 0xFFFF) as u16
    }

    /// Pack all 4 coastal frequency bands (`f16x2`) and quantized barrel tube enclosure into this 64-byte packet.
    #[inline]
    pub fn pack_coastal_bands(
        &mut self,
        swell_rumble: f32,
        lip_thunder_impact: f32,
        whitewater_hiss: f32,
        swash_pebble_recede: f32,
        tube_cover: f32,
        flags: u16,
    ) {
        self.coastal_bands_ab = pack_f16x2(swell_rumble, lip_thunder_impact);
        self.coastal_bands_cd = pack_f16x2(whitewater_hiss, swash_pebble_recede);
        let q16 = (tube_cover.clamp(0.0, 1.0) * 65535.0).round() as u32;
        self.tube_enclosure_q16 = (q16 & 0xFFFF) | (u32::from(flags) << 16);
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct AcousticUniforms {
    /// `[lip_max, swe_w, swe_h, ocean_n]`
    dims: [u32; 4],
    /// `[frame_index, particle_count_fallback, has_particle_indirect, ocean_cascades]`
    flags: [u32; 4],
    /// `[gravity, rho_kg_m3, water_level_y, cell_size_m]`
    phys: [f32; 4],
    /// `[dom_origin_x, dom_origin_z, swe_energy_scale, _pad]`
    domain: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<AcousticUniforms>() == 64);

/// Input GPU buffers & textures bound for a [`NeptuneAcousticRing::encode_reduce`] frame pass.
#[derive(Clone, Copy, Debug)]
pub struct AcousticReduceSources<'a> {
    /// Optional waterfall lip buffer pair: `(segments_buffer, optional_count_buffer, max_segments)`.
    pub lips: Option<(&'a wgpu::Buffer, Option<&'a wgpu::Buffer>, u32)>,
    /// Optional shallow-water cell field: `(active_cell_buffer, width, height, cell_size_m, domain_origin_xz)`.
    pub swe_cells: Option<(&'a wgpu::Buffer, u32, u32, f32, [f32; 2])>,
    /// Optional 3-cascade IFFT ocean solver supplying displacement and whitecap foam textures.
    pub ocean: Option<&'a IfftOceanGpu>,
    /// Optional shorebreak breaker buffer pair: `(breakers_buffer, optional_count_buffer, max_breakers)`.
    pub shorebreak_breakers: Option<(&'a wgpu::Buffer, Option<&'a wgpu::Buffer>, u32)>,
    /// Optional `DrawIndirectArgs` buffer (`FluidParticlesGpu::indirect_args_buffer()`), whose `u32[1]` holds alive count.
    pub particle_indirect_args: Option<&'a wgpu::Buffer>,
    /// Fallback active particle count when `particle_indirect_args` is `None` (e.g. `FluidFlipGpu::particle_count()`).
    pub particle_count_fallback: u32,
    /// Resting plunge-pool / ocean surface elevation `Y` in meters.
    pub water_level_y: f32,
    /// Gravitational acceleration magnitude in `m/s²` (`9.81` default).
    pub gravity: f32,
    /// Monotonic frame index stamped onto [`NeptuneAcousticTelemetry::frame_index`].
    pub frame_index: u32,
}

impl Default for AcousticReduceSources<'_> {
    fn default() -> Self {
        Self {
            lips: None,
            swe_cells: None,
            ocean: None,
            shorebreak_breakers: None,
            particle_indirect_args: None,
            particle_count_fallback: 0,
            water_level_y: 0.0,
            gravity: 9.81,
            frame_index: 0,
        }
    }
}

/// WGSL GPU parallel reduction kernels (`cs_acoustic_reduce_lips`, `cs_acoustic_reduce_swe`,
/// `cs_acoustic_reduce_ocean`, `cs_acoustic_finalize`).
///
/// Total module-wide `var<workgroup>` shared memory is strictly `2,304` bytes (`2.25 KB <= 4 KB`):
/// - `wg_f0: array<vec4<f32>, 64>` = `1,024` bytes
/// - `wg_f1: array<vec4<f32>, 64>` = `1,024` bytes
/// - `wg_u0: array<u32, 64>`       = `256` bytes
pub const ACOUSTIC_REDUCE_WGSL: &str = r#"
struct AcousticUniforms {
    dims: vec4<u32>,
    flags: vec4<u32>,
    phys: vec4<f32>,
    domain: vec4<f32>,
};

struct NeptuneAcousticTelemetry {
    total_discharge_q: f32,
    impact_power_watts: f32,
    swe_breaking_energy: f32,
    ocean_whitecap_coverage: f32,
    submerged_centroid_x: f32,
    submerged_centroid_y: f32,
    submerged_centroid_z: f32,
    mean_impact_velocity: f32,
    active_lip_count: u32,
    active_particle_count: u32,
    peak_wave_height_m: f32,
    dominant_frequency_hz: f32,
    frame_index: u32,
    coastal_bands_ab: u32,
    coastal_bands_cd: u32,
    tube_enclosure_q16: u32,
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

struct GpuFluxCell {
    terrain_height: f32,
    water_depth: f32,
    vel_x: f32,
    vel_z: f32,
    foam_density: f32,
    wetness_mask: f32,
    obstacle_mask: f32,
    breaking_crest: f32,
};

const ACCUM_Q_SUM: u32 = 0u;
const ACCUM_POWER_SUM: u32 = 1u;
const ACCUM_SWE_ENERGY: u32 = 2u;
const ACCUM_OCEAN_FOAM_SUM: u32 = 3u;
const ACCUM_CENTROID_WX: u32 = 4u;
const ACCUM_CENTROID_WY: u32 = 5u;
const ACCUM_CENTROID_WZ: u32 = 6u;
const ACCUM_CENTROID_W: u32 = 7u;
const ACCUM_VEL_Q_SUM: u32 = 8u;
const ACCUM_ACTIVE_LIP_COUNT: u32 = 9u;
const ACCUM_PEAK_WAVE_HEIGHT: u32 = 10u;
const ACCUM_OCEAN_SAMPLE_COUNT: u32 = 11u;
const ACCUM_SWE_FOAM_WEIGHT: u32 = 12u;
const ACCUM_SWE_WET_COUNT: u32 = 13u;
const ACCUM_COASTAL_SWELL: u32 = 14u;
const ACCUM_COASTAL_THUNDER: u32 = 15u;
const ACCUM_COASTAL_HISS: u32 = 16u;
const ACCUM_COASTAL_SWASH: u32 = 17u;

@group(0) @binding(0) var<uniform> u: AcousticUniforms;
@group(0) @binding(1) var<storage, read_write> accum: array<atomic<u32>, 24>;
@group(0) @binding(2) var<storage, read_write> telemetry: NeptuneAcousticTelemetry;

// Reused across all reduction kernels: 64*16 + 64*16 + 64*4 = 2,304 bytes (2.25 KB <= 4 KB).
var<workgroup> wg_f0: array<vec4<f32>, 64>;
var<workgroup> wg_f1: array<vec4<f32>, 64>;
var<workgroup> wg_u0: array<u32, 64>;

fn is_finite_f32(x: f32) -> bool {
    let b = bitcast<u32>(x);
    return (b & 0x7f800000u) != 0x7f800000u;
}

fn atomic_add_f32(slot_idx: u32, delta: f32) {
    if (delta == 0.0 || !is_finite_f32(delta)) {
        return;
    }
    var old_bits = atomicLoad(&accum[slot_idx]);
    loop {
        let old_val = bitcast<f32>(old_bits);
        let new_val = old_val + delta;
        if (!is_finite_f32(new_val)) {
            break;
        }
        let new_bits = bitcast<u32>(new_val);
        let res = atomicCompareExchangeWeak(&accum[slot_idx], old_bits, new_bits);
        if (res.exchanged) {
            break;
        }
        old_bits = res.old_value;
    }
}

fn atomic_max_f32_nonneg(slot_idx: u32, val: f32) {
    if (!is_finite_f32(val) || val <= 0.0) {
        return;
    }
    atomicMax(&accum[slot_idx], bitcast<u32>(val));
}

@group(1) @binding(0) var<storage, read> lip_segments: array<GpuLipSegment>;
@group(1) @binding(1) var<storage, read> lip_counts: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cs_acoustic_reduce_lips(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    var f0 = vec4<f32>(0.0); // (q_seg, power_w, vel_q, cent_w)
    var f1 = vec4<f32>(0.0); // (w*x, w*y, w*z, 0)
    var cnt = 0u;

    let raw_count = select(u.dims.x, min(lip_counts[0], u.dims.x), arrayLength(&lip_counts) > 0u);
    let max_idx = min(raw_count, arrayLength(&lip_segments));
    let stride_x = max(nwg.x * 64u, 64u);
    let g = max(u.phys.x, 0.01);
    let rho = max(u.phys.y, 1.0);
    let water_y = u.phys.z;

    for (var idx = gid.x; idx < max_idx; idx = idx + stride_x) {
        let seg = lip_segments[idx];
        let q_flux = seg.pos_q.w;
        let seg_w = seg.outward_meta.z;
        if (q_flux > 0.0 && seg_w > 0.0 && is_finite_f32(q_flux) && is_finite_f32(seg_w)) {
            let q_seg = q_flux * seg_w;
            let v0 = seg.vel_tau.xyz;
            let tau = max(seg.vel_tau.w, 0.0);

            var v_imp2 = dot(v0, v0);
            var imp_pos = seg.pos_q.xyz;
            if (tau > 1e-4) {
                let v_imp = vec3<f32>(v0.x, v0.y - g * tau, v0.z);
                v_imp2 = dot(v_imp, v_imp);
                imp_pos = seg.pos_q.xyz + v0 * tau + vec3<f32>(0.0, -0.5 * g * tau * tau, 0.0);
            } else {
                let drop_h = max(seg.pos_q.y - water_y, 0.0);
                v_imp2 = v_imp2 + 2.0 * g * drop_h;
                imp_pos.y = min(seg.pos_q.y, water_y);
            }
            let v_imp = sqrt(max(v_imp2, 0.0));
            let power_w = 0.5 * rho * q_seg * v_imp2;

            if (is_finite_f32(power_w) && is_finite_f32(imp_pos.x) && is_finite_f32(imp_pos.y) && is_finite_f32(imp_pos.z)) {
                f0 = f0 + vec4<f32>(q_seg, power_w, q_seg * v_imp, power_w);
                f1 = f1 + vec4<f32>(power_w * imp_pos.x, power_w * imp_pos.y, power_w * imp_pos.z, 0.0);
                cnt = cnt + 1u;
            }
        }
    }

    // Unconditional initialization before barrier (zero_initialize_workgroup_memory = false).
    wg_f0[lid] = f0;
    wg_f1[lid] = f1;
    wg_u0[lid] = cnt;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_f0[lid] = wg_f0[lid] + wg_f0[lid + stride];
            wg_f1[lid] = wg_f1[lid] + wg_f1[lid + stride];
            wg_u0[lid] = wg_u0[lid] + wg_u0[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        let s0 = wg_f0[0];
        let s1 = wg_f1[0];
        let sc = wg_u0[0];
        if (sc > 0u) {
            atomic_add_f32(ACCUM_Q_SUM, s0.x);
            atomic_add_f32(ACCUM_POWER_SUM, s0.y);
            atomic_add_f32(ACCUM_VEL_Q_SUM, s0.z);
            atomic_add_f32(ACCUM_CENTROID_W, s0.w);
            atomic_add_f32(ACCUM_CENTROID_WX, s1.x);
            atomic_add_f32(ACCUM_CENTROID_WY, s1.y);
            atomic_add_f32(ACCUM_CENTROID_WZ, s1.z);
            atomicAdd(&accum[ACCUM_ACTIVE_LIP_COUNT], sc);
        }
    }
}

@group(1) @binding(0) var<storage, read> swe_cells: array<GpuFluxCell>;

@compute @workgroup_size(8, 8, 1)
fn cs_acoustic_reduce_swe(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    var f0 = vec4<f32>(0.0); // (swe_energy, foam_weight, wave_height_max, lip_thunder_e)
    var f1 = vec4<f32>(0.0); // (w*x, w*y, w*z, swash_recede_e)
    var f2 = vec4<f32>(0.0); // (swell_rumble_e, whitewater_hiss_e, 0, 0)
    var wet_cnt = 0u;

    let w = u.dims.y;
    let h = u.dims.z;
    let stride_x = max(nwg.x * 8u, 8u);
    let stride_y = max(nwg.y * 8u, 8u);
    let total_cells = arrayLength(&swe_cells);
    let g = max(u.phys.x, 0.01);
    let rho = max(u.phys.y, 1.0);
    let water_y = u.phys.z;
    let dx = max(u.phys.w, 0.05);
    let area = dx * dx;
    let e_scale = max(u.domain.z, 1.0);

    for (var gy = gid.y; gy < h; gy = gy + stride_y) {
        for (var gx = gid.x; gx < w; gx = gx + stride_x) {
            let idx = gy * w + gx;
            if (idx < total_cells) {
                let c = swe_cells[idx];
                let wetness = clamp(select(0.0, c.wetness_mask, is_finite_f32(c.wetness_mask)), 0.0, 1.0);
                let foam = clamp(select(0.0, c.foam_density, is_finite_f32(c.foam_density)), 0.0, 1.0);
                if (c.water_depth > 0.005 && c.obstacle_mask < 0.5 && is_finite_f32(c.water_depth)) {
                    let vx = select(0.0, c.vel_x, is_finite_f32(c.vel_x));
                    let vz = select(0.0, c.vel_z, is_finite_f32(c.vel_z));
                    let v2 = vx * vx + vz * vz;
                    let speed = sqrt(v2);
                    let crest = clamp(select(0.0, c.breaking_crest, is_finite_f32(c.breaking_crest)), 0.0, 1.0);

                    let ke = 0.5 * rho * area * c.water_depth * v2;
                    let break_e = rho * g * area * max(c.water_depth, 0.05) * (0.25 * foam + 0.50 * crest);
                    let cell_energy = (ke + break_e) * e_scale;
                    let foam_w = foam + crest;

                    let wx = u.domain.x + (f32(gx) + 0.5) * dx;
                    let wy = c.terrain_height + 0.5 * c.water_depth;
                    let wz = u.domain.y + (f32(gy) + 0.5) * dx;

                    // Only treat basin/coastal elevation (not elevated cliff plateaus) as local wave height.
                    let is_basin = c.terrain_height < water_y + 1.0;
                    let local_wave = select(0.0, max(c.terrain_height + c.water_depth - water_y, 0.0), is_basin);

                    let deep_w = smoothstep(0.15, 0.85, c.water_depth);
                    let swell_e = (ke * deep_w + local_wave * area * 250.0) * e_scale;
                    let thunder_e = rho * g * area * max(c.water_depth, 0.08) * crest * crest * e_scale;
                    let hiss_e = area * (foam * (200.0 + 150.0 * speed) + crest * 300.0) * e_scale;
                    let shallow_w = clamp(1.0 - c.water_depth / 0.35, 0.0, 1.0);
                    let swash_e = area * shallow_w * speed * (0.4 + 0.6 * wetness) * 800.0 * e_scale;

                    f0 = vec4<f32>(
                        f0.x + cell_energy,
                        f0.y + foam_w,
                        max(f0.z, local_wave),
                        f0.w + thunder_e,
                    );
                    f1 = f1 + vec4<f32>(cell_energy * wx, cell_energy * wy, cell_energy * wz, swash_e);
                    f2 = f2 + vec4<f32>(swell_e, hiss_e, 0.0, 0.0);
                    wet_cnt = wet_cnt + 1u;
                } else if (c.obstacle_mask < 0.5 && wetness > 0.15) {
                    // Freshly exposed receding wet beach sand percolation hiss.
                    let recede_e = area * wetness * (0.2 + foam) * 40.0 * e_scale;
                    f1.w = f1.w + recede_e;
                }
            }
        }
    }

    wg_f0[lid] = f0;
    wg_f1[lid] = f1;
    wg_u0[lid] = wet_cnt;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            let a0 = wg_f0[lid];
            let b0 = wg_f0[lid + stride];
            wg_f0[lid] = vec4<f32>(a0.x + b0.x, a0.y + b0.y, max(a0.z, b0.z), a0.w + b0.w);
            wg_f1[lid] = wg_f1[lid] + wg_f1[lid + stride];
            wg_u0[lid] = wg_u0[lid] + wg_u0[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        let s0 = wg_f0[0];
        let s1 = wg_f1[0];
        let sc = wg_u0[0];
        if (sc > 0u) {
            atomic_add_f32(ACCUM_SWE_ENERGY, s0.x);
            atomic_add_f32(ACCUM_SWE_FOAM_WEIGHT, s0.y);
            atomic_max_f32_nonneg(ACCUM_PEAK_WAVE_HEIGHT, s0.z);
            atomic_add_f32(ACCUM_COASTAL_THUNDER, s0.w);
            atomic_add_f32(ACCUM_CENTROID_W, s0.x);
            atomic_add_f32(ACCUM_CENTROID_WX, s1.x);
            atomic_add_f32(ACCUM_CENTROID_WY, s1.y);
            atomic_add_f32(ACCUM_CENTROID_WZ, s1.z);
            atomicAdd(&accum[ACCUM_SWE_WET_COUNT], sc);
        }
        if (s1.w > 0.0) {
            atomic_add_f32(ACCUM_COASTAL_SWASH, s1.w);
        }
    }

    // Round 2: reuse wg_f0 (zero extra shared memory) for swell_rumble & whitewater_hiss.
    wg_f0[lid] = f2;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_f0[lid] = wg_f0[lid] + wg_f0[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        let s2 = wg_f0[0];
        if (s2.x > 0.0) {
            atomic_add_f32(ACCUM_COASTAL_SWELL, s2.x);
        }
        if (s2.y > 0.0) {
            atomic_add_f32(ACCUM_COASTAL_HISS, s2.y);
        }
    }
}

@group(1) @binding(0) var ocean_disp_tex: texture_2d_array<f32>;
@group(1) @binding(1) var ocean_nf_tex: texture_2d_array<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_acoustic_reduce_ocean(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    var f0 = vec4<f32>(0.0); // (foam_sum, wave_h_max, 0, 0)
    var cnt = 0u;

    let ocean_n = u.dims.w;
    let cascades = clamp(u.flags.w, 1u, 3u);
    let stride_x = max(nwg.x * 8u, 8u);
    let stride_y = max(nwg.y * 8u, 8u);
    for (var gy = gid.y; gy < ocean_n; gy = gy + stride_y) {
        for (var gx = gid.x; gx < ocean_n; gx = gx + stride_x) {
            let coord = vec2<i32>(i32(gx), i32(gy));
            var foam = 0.0;
            var h_sum = 0.0;
            for (var c = 0u; c < cascades; c = c + 1u) {
                let nf = textureLoad(ocean_nf_tex, coord, i32(c), 0);
                let disp = textureLoad(ocean_disp_tex, coord, i32(c), 0);
                foam = max(foam, clamp(select(0.0, nf.w, is_finite_f32(nf.w)), 0.0, 1.0));
                h_sum = h_sum + select(0.0, disp.y, is_finite_f32(disp.y));
            }
            f0 = vec4<f32>(f0.x + foam, max(f0.y, max(h_sum, 0.0)), 0.0, 0.0);
            cnt = cnt + 1u;
        }
    }

    wg_f0[lid] = f0;
    wg_f1[lid] = vec4<f32>(0.0);
    wg_u0[lid] = cnt;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            let a0 = wg_f0[lid];
            let b0 = wg_f0[lid + stride];
            wg_f0[lid] = vec4<f32>(a0.x + b0.x, max(a0.y, b0.y), 0.0, 0.0);
            wg_u0[lid] = wg_u0[lid] + wg_u0[lid + stride];
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        let s0 = wg_f0[0];
        let sc = wg_u0[0];
        if (sc > 0u) {
            atomic_add_f32(ACCUM_OCEAN_FOAM_SUM, s0.x);
            atomic_max_f32_nonneg(ACCUM_PEAK_WAVE_HEIGHT, s0.y);
            atomicAdd(&accum[ACCUM_OCEAN_SAMPLE_COUNT], sc);
        }
    }
}

@group(1) @binding(0) var<storage, read> particle_indirect_args: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_acoustic_finalize() {
    let q = bitcast<f32>(atomicLoad(&accum[ACCUM_Q_SUM]));
    let power = bitcast<f32>(atomicLoad(&accum[ACCUM_POWER_SUM]));
    let swe_e = bitcast<f32>(atomicLoad(&accum[ACCUM_SWE_ENERGY]));
    let foam_sum = bitcast<f32>(atomicLoad(&accum[ACCUM_OCEAN_FOAM_SUM]));
    let ocean_n = atomicLoad(&accum[ACCUM_OCEAN_SAMPLE_COUNT]);
    let whitecap = select(0.0, clamp(foam_sum / f32(ocean_n), 0.0, 1.0), ocean_n > 0u);

    let cw = bitcast<f32>(atomicLoad(&accum[ACCUM_CENTROID_W]));
    let cx = bitcast<f32>(atomicLoad(&accum[ACCUM_CENTROID_WX]));
    let cy = bitcast<f32>(atomicLoad(&accum[ACCUM_CENTROID_WY]));
    let cz = bitcast<f32>(atomicLoad(&accum[ACCUM_CENTROID_WZ]));
    let has_c = cw > 1e-6;
    let cent = select(vec3<f32>(0.0, u.phys.z, 0.0), vec3<f32>(cx, cy, cz) / cw, has_c);

    let vel_q = bitcast<f32>(atomicLoad(&accum[ACCUM_VEL_Q_SUM]));
    let mean_v = select(0.0, vel_q / q, q > 1e-6);
    let lip_cnt = atomicLoad(&accum[ACCUM_ACTIVE_LIP_COUNT]);
    let peak_wave = bitcast<f32>(atomicLoad(&accum[ACCUM_PEAK_WAVE_HEIGHT]));

    let p_indirect = select(0u, particle_indirect_args[1], u.flags.z != 0u && arrayLength(&particle_indirect_args) >= 2u);
    let p_count = select(u.flags.y, p_indirect, u.flags.z != 0u);

    // Minnaert bubble resonance + surf energy dominant frequency heuristic (Hz).
    let wet_cnt = max(atomicLoad(&accum[ACCUM_SWE_WET_COUNT]), 1u);
    let swe_foam_avg = clamp(bitcast<f32>(atomicLoad(&accum[ACCUM_SWE_FOAM_WEIGHT])) / f32(wet_cnt), 0.0, 1.0);

    var w_total = 0.0;
    var f_accum = 0.0;
    if (q > 1e-5 && power > 1e-3) {
        // Hinze/Minnaert plunge bubble breakup scales upward with impact speed and downward with log2(Q).
        let f_wf = clamp(95.0 + 48.0 * mean_v - 14.0 * log2(1.0 + q), 60.0, 2400.0);
        f_accum = f_accum + power * f_wf;
        w_total = w_total + power;
    }
    if (swe_e > 1e-3) {
        let f_swe = clamp(120.0 + 260.0 * swe_foam_avg + 14.0 * log2(1.0 + swe_e * 0.001), 80.0, 1200.0);
        f_accum = f_accum + swe_e * f_swe;
        w_total = w_total + swe_e;
    }
    if (ocean_n > 0u && (whitecap > 1e-4 || peak_wave > 1e-3)) {
        let f_ocean = clamp(65.0 + 950.0 * whitecap + 18.0 * peak_wave, 55.0, 1600.0);
        let ocean_w = 500.0 * (0.1 + whitecap + 0.05 * peak_wave);
        f_accum = f_accum + ocean_w * f_ocean;
        w_total = w_total + ocean_w;
    }
    let dom_freq = select(0.0, f_accum / w_total, w_total > 1e-6);

    let e_swell = max(bitcast<f32>(atomicLoad(&accum[ACCUM_COASTAL_SWELL])), 0.0);
    let e_thunder = max(bitcast<f32>(atomicLoad(&accum[ACCUM_COASTAL_THUNDER])), 0.0);
    let e_hiss = max(bitcast<f32>(atomicLoad(&accum[ACCUM_COASTAL_HISS])), 0.0);
    let e_swash = max(bitcast<f32>(atomicLoad(&accum[ACCUM_COASTAL_SWASH])), 0.0);

    let swell_rumble = clamp(1.0 - exp(-(e_swell + peak_wave * 1500.0) / 25000.0), 0.0, 1.0);
    let lip_thunder = clamp(1.0 - exp(-(e_thunder + power * 0.25) / 20000.0), 0.0, 1.0);
    let whitewater_hiss = clamp(1.0 - exp(-(e_hiss + whitecap * 8000.0 + swe_e * 0.05) / 12000.0), 0.0, 1.0);
    let swash_recede = clamp(1.0 - exp(-e_swash / 6000.0), 0.0, 1.0);

    // Quantize curling-lip / barrel enclosure heuristic into low 16 bits; reserve upper 16 bits for flags.
    let tube_cover_est = clamp(lip_thunder * 0.65 + whitewater_hiss * 0.20, 0.0, 1.0);
    let tube_q16 = u32(round(tube_cover_est * 65535.0)) & 0xFFFFu;
    let acoustic_flags = select(0u, 1u, (swe_e > 1e-3) || (power > 1e-3) || (whitecap > 1e-4));

    telemetry.total_discharge_q = q;
    telemetry.impact_power_watts = power;
    telemetry.swe_breaking_energy = swe_e;
    telemetry.ocean_whitecap_coverage = whitecap;
    telemetry.submerged_centroid_x = cent.x;
    telemetry.submerged_centroid_y = cent.y;
    telemetry.submerged_centroid_z = cent.z;
    telemetry.mean_impact_velocity = mean_v;
    telemetry.active_lip_count = lip_cnt;
    telemetry.active_particle_count = p_count;
    telemetry.peak_wave_height_m = peak_wave;
    telemetry.dominant_frequency_hz = dom_freq;
    telemetry.frame_index = u.flags.x;
    telemetry.coastal_bands_ab = pack2x16float(vec2<f32>(swell_rumble, lip_thunder));
    telemetry.coastal_bands_cd = pack2x16float(vec2<f32>(whitewater_hiss, swash_recede));
    telemetry.tube_enclosure_q16 = tube_q16 | (acoustic_flags << 16u);

    for (var i = 0u; i < 24u; i = i + 1u) {
        atomicStore(&accum[i], 0u);
    }
}
"#;

#[derive(Debug)]
enum RingSlotState {
    Idle,
    PendingSubmit,
    Mapping { flag: Arc<AtomicU8> },
}

#[derive(Debug)]
struct StagingSlot {
    buf: wgpu::Buffer,
    state: RingSlotState,
}

#[derive(Debug, Default)]
struct AcousticBindGroupCache {
    lips: Vec<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
    swe: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    ocean: Vec<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    finalize: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
}

#[derive(Debug)]
struct RingMutableState {
    slots: [StagingSlot; ACOUSTIC_RING_FRAMES],
    next_slot: usize,
    latest: NeptuneAcousticTelemetry,
    cache: AcousticBindGroupCache,
}

/// 64-byte GPU-to-CPU asynchronous hydrodynamic acoustic telemetry ring (`< 1 KB` VRAM).
#[derive(Debug)]
pub struct NeptuneAcousticRing {
    uniform_buf: wgpu::Buffer,
    accum_buf: wgpu::Buffer,
    telemetry_buf: wgpu::Buffer,
    dummy_lips_buf: wgpu::Buffer,
    dummy_swe_buf: wgpu::Buffer,
    dummy_u32_buf: wgpu::Buffer,
    _dummy_ocean_disp_tex: wgpu::Texture,
    _dummy_ocean_nf_tex: wgpu::Texture,
    _dummy_ocean_disp_view: wgpu::TextureView,
    _dummy_ocean_nf_view: wgpu::TextureView,
    common_bg: wgpu::BindGroup,
    lips_bgl: wgpu::BindGroupLayout,
    swe_bgl: wgpu::BindGroupLayout,
    ocean_bgl: wgpu::BindGroupLayout,
    finalize_bgl: wgpu::BindGroupLayout,
    reduce_lips_pipeline: wgpu::ComputePipeline,
    reduce_swe_pipeline: wgpu::ComputePipeline,
    reduce_ocean_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    state: Mutex<RingMutableState>,
}

impl NeptuneAcousticRing {
    /// Allocate the 64-byte GPU reduction targets, 3-frame staging ring (`192` bytes), and compile
    /// all 4 `cs_acoustic_*` compute pipelines (`<= 4 KB` `var<workgroup>`, `zero_initialize_workgroup_memory: false`).
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_uniforms"),
            contents: bytemuck::bytes_of(&AcousticUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_accum"),
            contents: &[0u8; 96],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let telemetry_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_telemetry"),
            contents: bytemuck::bytes_of(&NeptuneAcousticTelemetry::zeroed()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let dummy_lips_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_dummy_lips"),
            contents: bytemuck::bytes_of(&GpuLipSegment::zeroed()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_swe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_dummy_swe"),
            contents: bytemuck::bytes_of(&GpuFluxCell::zeroed()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_u32_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_acoustic_dummy_u32"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE,
        });

        let make_dummy_ocean_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 3,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let dummy_ocean_disp_tex = make_dummy_ocean_tex("neptune_acoustic_dummy_disp");
        let dummy_ocean_nf_tex = make_dummy_ocean_tex("neptune_acoustic_dummy_nf");
        let view_desc = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(3),
            ..Default::default()
        };
        let dummy_ocean_disp_view = dummy_ocean_disp_tex.create_view(&view_desc);
        let dummy_ocean_nf_view = dummy_ocean_nf_tex.create_view(&view_desc);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neptune_acoustic_reduce_wgsl"),
            source: wgpu::ShaderSource::Wgsl(ACOUSTIC_REDUCE_WGSL.into()),
        });

        let buf_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_array_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };

        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_acoustic_common_bgl"),
            entries: &[
                buf_entry(0, wgpu::BufferBindingType::Uniform),
                buf_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                buf_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let common_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neptune_acoustic_common_bg"),
            layout: &common_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: telemetry_buf.as_entire_binding(),
                },
            ],
        });

        let lips_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_acoustic_lips_bgl"),
            entries: &[
                buf_entry(0, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let swe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_acoustic_swe_bgl"),
            entries: &[buf_entry(
                0,
                wgpu::BufferBindingType::Storage { read_only: true },
            )],
        });
        let ocean_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_acoustic_ocean_bgl"),
            entries: &[tex_array_entry(0), tex_array_entry(1)],
        });
        let finalize_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_acoustic_finalize_bgl"),
            entries: &[buf_entry(
                0,
                wgpu::BufferBindingType::Storage { read_only: true },
            )],
        });

        let cs_opts = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let make_pipe = |label: &str, entry: &str, g1_bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&common_bgl), Some(g1_bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: cs_opts.clone(),
                cache: None,
            })
        };

        let reduce_lips_pipeline = make_pipe(
            "cs_acoustic_reduce_lips",
            "cs_acoustic_reduce_lips",
            &lips_bgl,
        );
        let reduce_swe_pipeline =
            make_pipe("cs_acoustic_reduce_swe", "cs_acoustic_reduce_swe", &swe_bgl);
        let reduce_ocean_pipeline = make_pipe(
            "cs_acoustic_reduce_ocean",
            "cs_acoustic_reduce_ocean",
            &ocean_bgl,
        );
        let finalize_pipeline =
            make_pipe("cs_acoustic_finalize", "cs_acoustic_finalize", &finalize_bgl);

        let make_slot = |idx: usize| StagingSlot {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("neptune_acoustic_ring_{idx}")),
                size: 64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: RingSlotState::Idle,
        };
        let slots = [make_slot(0), make_slot(1), make_slot(2)];

        Self {
            uniform_buf,
            accum_buf,
            telemetry_buf,
            dummy_lips_buf,
            dummy_swe_buf,
            dummy_u32_buf,
            _dummy_ocean_disp_tex: dummy_ocean_disp_tex,
            _dummy_ocean_nf_tex: dummy_ocean_nf_tex,
            _dummy_ocean_disp_view: dummy_ocean_disp_view,
            _dummy_ocean_nf_view: dummy_ocean_nf_view,
            common_bg,
            lips_bgl,
            swe_bgl,
            ocean_bgl,
            finalize_bgl,
            reduce_lips_pipeline,
            reduce_swe_pipeline,
            reduce_ocean_pipeline,
            finalize_pipeline,
            state: Mutex::new(RingMutableState {
                slots,
                next_slot: 0,
                latest: NeptuneAcousticTelemetry::default(),
                cache: AcousticBindGroupCache::default(),
            }),
        }
    }

    /// Total GPU VRAM allocated by [`NeptuneAcousticRing`] in bytes (`< 1 KB`).
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let staging_bytes = ACOUSTIC_RING_FRAMES * 64;
        let dummy_ocean_tex_bytes = 2 * (3 * 8); // two 1x1x3 Rgba16Float textures
        (self.uniform_buf.size()
            + self.accum_buf.size()
            + self.telemetry_buf.size()
            + self.dummy_lips_buf.size()
            + self.dummy_swe_buf.size()
            + self.dummy_u32_buf.size()) as usize
            + staging_bytes
            + dummy_ocean_tex_bytes
    }

    /// Underlying 64-byte GPU [`NeptuneAcousticTelemetry`] storage buffer.
    #[inline]
    #[must_use]
    pub fn telemetry_buffer(&self) -> &wgpu::Buffer {
        &self.telemetry_buf
    }

    /// Latest asynchronously harvested telemetry packet (**NEVER stalls the GPU pipeline**).
    #[must_use]
    pub fn latest_telemetry(&self) -> NeptuneAcousticTelemetry {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .latest
    }

    /// Arm non-blocking `map_async(Read)` for any staging slot whose `CommandEncoder` copy was just
    /// submitted to `queue`. Calling this right after `queue.submit(...)` reduces async latency
    /// from ~2 frames to ~1 frame while remaining optional.
    pub fn notify_submitted(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::arm_pending_slots_locked(&mut guard);
    }

    fn arm_pending_slots_locked(guard: &mut RingMutableState) {
        for slot in &mut guard.slots {
            if matches!(slot.state, RingSlotState::PendingSubmit) {
                let flag = Arc::new(AtomicU8::new(MAP_PENDING));
                let flag_cb = Arc::clone(&flag);
                slot.buf.slice(..64).map_async(wgpu::MapMode::Read, move |res| {
                    flag_cb.store(
                        if res.is_ok() { MAP_READY } else { MAP_ERROR },
                        Ordering::Release,
                    );
                });
                slot.state = RingSlotState::Mapping { flag };
            }
        }
    }

    fn harvest_completed_locked(guard: &mut RingMutableState) -> bool {
        let mut updated = false;
        let mut newest_frame = guard.latest.frame_index;
        let had_any = guard.latest.frame_index != 0
            || guard.latest.total_discharge_q != 0.0
            || guard.latest.swe_breaking_energy != 0.0
            || guard.latest.ocean_whitecap_coverage != 0.0
            || guard.latest.peak_wave_height_m != 0.0;

        for slot in &mut guard.slots {
            let status = match &slot.state {
                RingSlotState::Mapping { flag } => {
                    let st = flag.load(Ordering::Acquire);
                    if st == MAP_PENDING { None } else { Some(st) }
                }
                _ => None,
            };
            if let Some(st) = status {
                if st == MAP_READY {
                    if let Ok(view) = slot.buf.slice(..64).get_mapped_range() {
                        let pkt: &NeptuneAcousticTelemetry = bytemuck::from_bytes(&view[..64]);
                        if !had_any || pkt.frame_index >= newest_frame || !updated {
                            guard.latest = *pkt;
                            newest_frame = pkt.frame_index;
                            updated = true;
                        }
                    }
                    slot.buf.unmap();
                }
                slot.state = RingSlotState::Idle;
            }
        }
        updated
    }

    /// Non-blocking poll (`wgpu::PollType::Poll` ONLY — zero GPU stalls).
    ///
    /// Harvests any completed staging ring slots and returns `Some(telemetry)` if a newer snapshot
    /// arrived during this poll.
    pub fn poll_nonblocking(&self, device: &wgpu::Device) -> Option<NeptuneAcousticTelemetry> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if Self::harvest_completed_locked(&mut guard) {
            Some(guard.latest)
        } else {
            None
        }
    }

    fn cached_lips_bg(
        &self,
        device: &wgpu::Device,
        cache: &mut AcousticBindGroupCache,
        lips_buf: &wgpu::Buffer,
        count_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        if let Some((_, _, bg)) = cache
            .lips
            .iter()
            .find(|(lb, cb, _)| lb == lips_buf && cb == count_buf)
        {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neptune_acoustic_lips_bg"),
            layout: &self.lips_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lips_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: count_buf.as_entire_binding(),
                },
            ],
        });
        if cache.lips.len() >= MAX_CACHED_BIND_GROUPS {
            cache.lips.remove(0);
        }
        cache
            .lips
            .push((lips_buf.clone(), count_buf.clone(), bg.clone()));
        bg
    }

    fn cached_swe_bg(
        &self,
        device: &wgpu::Device,
        cache: &mut AcousticBindGroupCache,
        swe_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        if let Some((_, bg)) = cache.swe.iter().find(|(sb, _)| sb == swe_buf) {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neptune_acoustic_swe_bg"),
            layout: &self.swe_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: swe_buf.as_entire_binding(),
            }],
        });
        if cache.swe.len() >= MAX_CACHED_BIND_GROUPS {
            cache.swe.remove(0);
        }
        cache.swe.push((swe_buf.clone(), bg.clone()));
        bg
    }

    fn cached_ocean_bg(
        &self,
        device: &wgpu::Device,
        cache: &mut AcousticBindGroupCache,
        disp_view: &wgpu::TextureView,
        nf_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        if let Some((_, _, bg)) = cache
            .ocean
            .iter()
            .find(|(dv, nv, _)| dv == disp_view && nv == nf_view)
        {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neptune_acoustic_ocean_bg"),
            layout: &self.ocean_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(disp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(nf_view),
                },
            ],
        });
        if cache.ocean.len() >= MAX_CACHED_BIND_GROUPS {
            cache.ocean.remove(0);
        }
        cache
            .ocean
            .push((disp_view.clone(), nf_view.clone(), bg.clone()));
        bg
    }

    fn cached_finalize_bg(
        &self,
        device: &wgpu::Device,
        cache: &mut AcousticBindGroupCache,
        indirect_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        if let Some((_, bg)) = cache.finalize.iter().find(|(ib, _)| ib == indirect_buf) {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neptune_acoustic_finalize_bg"),
            layout: &self.finalize_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: indirect_buf.as_entire_binding(),
            }],
        });
        if cache.finalize.len() >= MAX_CACHED_BIND_GROUPS {
            cache.finalize.remove(0);
        }
        cache.finalize.push((indirect_buf.clone(), bg.clone()));
        bg
    }

    /// Encode GPU reductions for all provided sources inside a single `ComputePass`, followed by
    /// a non-blocking 64-byte copy into the next idle slot of the 3-frame staging ring.
    pub fn encode_reduce(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sources: &AcousticReduceSources<'_>,
    ) {
        self.write_uniforms(queue, sources);
        self.encode_reduce_with_uploaded_uniforms(device, encoder, sources, true);
    }

    /// Upload reduction uniforms for `sources` into `uniform_buf`.
    pub fn write_uniforms(&self, queue: &wgpu::Queue, sources: &AcousticReduceSources<'_>) {
        let lip_max = sources.lips.map_or(0, |(_, _, max_s)| max_s);
        let (swe_w, swe_h, cell_size, dom_origin) = sources
            .swe_cells
            .map_or((0, 0, 0.5, [0.0, 0.0]), |(_, w, h, dx, orig)| {
                (w, h, dx.max(0.05), orig)
            });
        let ocean_n = sources.ocean.map_or(0, IfftOceanGpu::grid_size);

        let uniforms = AcousticUniforms {
            dims: [lip_max, swe_w, swe_h, ocean_n],
            flags: [
                sources.frame_index,
                sources.particle_count_fallback,
                u32::from(sources.particle_indirect_args.is_some()),
                3,
            ],
            phys: [
                sources.gravity.max(0.01),
                WATER_DENSITY_KG_M3,
                sources.water_level_y,
                cell_size,
            ],
            domain: [dom_origin[0], dom_origin[1], 1.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Encode reduction compute dispatches assuming uniforms were already uploaded via [`Self::write_uniforms`].
    pub fn encode_reduce_with_uploaded_uniforms(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        sources: &AcousticReduceSources<'_>,
        copy_to_ring: bool,
    ) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if copy_to_ring {
            // Any PendingSubmit slot came from an earlier submitted frame; arm its non-blocking map_async now.
            Self::arm_pending_slots_locked(&mut guard);
            let _ = device.poll(wgpu::PollType::Poll);
            let _ = Self::harvest_completed_locked(&mut guard);
        }

        let lips_bg = sources.lips.map(|(seg_buf, count_opt, _)| {
            let cnt_buf = count_opt.unwrap_or(&self.dummy_u32_buf);
            self.cached_lips_bg(device, &mut guard.cache, seg_buf, cnt_buf)
        });
        let swe_bg = sources
            .swe_cells
            .map(|(cell_buf, _, _, _, _)| self.cached_swe_bg(device, &mut guard.cache, cell_buf));
        let ocean_bg = sources.ocean.map(|oc| {
            self.cached_ocean_bg(
                device,
                &mut guard.cache,
                oc.displacement_view(),
                oc.normal_foam_view(),
            )
        });
        let finalize_buf = sources
            .particle_indirect_args
            .unwrap_or(&self.dummy_u32_buf);
        let finalize_bg = self.cached_finalize_bg(device, &mut guard.cache, finalize_buf);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("neptune_acoustic_reduce_pass"),
                timestamp_writes: None,
            });
            Self::encode_dispatches_into_pass(
                &self.reduce_lips_pipeline,
                &self.reduce_swe_pipeline,
                &self.reduce_ocean_pipeline,
                &self.finalize_pipeline,
                &self.common_bg,
                &mut pass,
                sources,
                lips_bg.as_ref(),
                swe_bg.as_ref(),
                ocean_bg.as_ref(),
                &finalize_bg,
            );
        }

        if copy_to_ring {
            let mut chosen = None;
            for offset in 0..ACOUSTIC_RING_FRAMES {
                let idx = (guard.next_slot + offset) % ACOUSTIC_RING_FRAMES;
                if matches!(guard.slots[idx].state, RingSlotState::Idle) {
                    chosen = Some(idx);
                    break;
                }
            }
            if let Some(slot_idx) = chosen {
                encoder.copy_buffer_to_buffer(
                    &self.telemetry_buf,
                    0,
                    &guard.slots[slot_idx].buf,
                    0,
                    64,
                );
                guard.slots[slot_idx].state = RingSlotState::PendingSubmit;
                guard.next_slot = (slot_idx + 1) % ACOUSTIC_RING_FRAMES;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dispatches_into_pass(
        reduce_lips_pipeline: &wgpu::ComputePipeline,
        reduce_swe_pipeline: &wgpu::ComputePipeline,
        reduce_ocean_pipeline: &wgpu::ComputePipeline,
        finalize_pipeline: &wgpu::ComputePipeline,
        common_bg: &wgpu::BindGroup,
        pass: &mut wgpu::ComputePass<'_>,
        sources: &AcousticReduceSources<'_>,
        lips_bg: Option<&wgpu::BindGroup>,
        swe_bg: Option<&wgpu::BindGroup>,
        ocean_bg: Option<&wgpu::BindGroup>,
        finalize_bg: &wgpu::BindGroup,
    ) {
        pass.set_bind_group(0, common_bg, &[]);

        if let (Some((_, _, max_s)), Some(bg)) = (sources.lips, lips_bg)
            && max_s > 0
        {
            pass.set_pipeline(reduce_lips_pipeline);
            pass.set_bind_group(1, bg, &[]);
            pass.dispatch_workgroups(max_s.div_ceil(ACOUSTIC_WG_SIZE).min(2), 1, 1);
        }

        if let (Some((_, w, h, _, _)), Some(bg)) = (sources.swe_cells, swe_bg)
            && w > 0
            && h > 0
        {
            pass.set_pipeline(reduce_swe_pipeline);
            pass.set_bind_group(1, bg, &[]);
            pass.dispatch_workgroups(
                w.div_ceil(ACOUSTIC_WG_2D).min(4),
                h.div_ceil(ACOUSTIC_WG_2D).min(4),
                1,
            );
        }

        if let (Some(oc), Some(bg)) = (sources.ocean, ocean_bg) {
            let n = oc.grid_size();
            if n > 0 {
                pass.set_pipeline(reduce_ocean_pipeline);
                pass.set_bind_group(1, bg, &[]);
                pass.dispatch_workgroups(
                    n.div_ceil(ACOUSTIC_WG_2D).min(4),
                    n.div_ceil(ACOUSTIC_WG_2D).min(4),
                    1,
                );
            }
        }

        pass.set_pipeline(finalize_pipeline);
        pass.set_bind_group(1, finalize_bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Encode multiple reduction iterations into a single existing `ComputePass` (used for
    /// zero-pass-overhead profiling and pipelined compute passes).
    #[cfg(test)]
    fn encode_batch_into_single_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        sources: &AcousticReduceSources<'_>,
        repeats: u32,
    ) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let lips_bg = sources.lips.map(|(seg_buf, count_opt, _)| {
            let cnt_buf = count_opt.unwrap_or(&self.dummy_u32_buf);
            self.cached_lips_bg(device, &mut guard.cache, seg_buf, cnt_buf)
        });
        let swe_bg = sources
            .swe_cells
            .map(|(cell_buf, _, _, _, _)| self.cached_swe_bg(device, &mut guard.cache, cell_buf));
        let ocean_bg = sources.ocean.map(|oc| {
            self.cached_ocean_bg(
                device,
                &mut guard.cache,
                oc.displacement_view(),
                oc.normal_foam_view(),
            )
        });
        let finalize_buf = sources
            .particle_indirect_args
            .unwrap_or(&self.dummy_u32_buf);
        let finalize_bg = self.cached_finalize_bg(device, &mut guard.cache, finalize_buf);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("neptune_acoustic_batch_pass"),
            timestamp_writes: None,
        });
        for _ in 0..repeats {
            Self::encode_dispatches_into_pass(
                &self.reduce_lips_pipeline,
                &self.reduce_swe_pipeline,
                &self.reduce_ocean_pipeline,
                &self.finalize_pipeline,
                &self.common_bg,
                &mut pass,
                sources,
                lips_bg.as_ref(),
                swe_bg.as_ref(),
                ocean_bg.as_ref(),
                &finalize_bg,
            );
        }
    }

    /// Synchronously copy and read back the latest GPU [`NeptuneAcousticTelemetry`] packet.
    ///
    /// Intended for deterministic offline verification and tests; game loops should use
    /// [`Self::latest_telemetry`] + [`Self::poll_nonblocking`] for zero-stall readback.
    pub fn readback_blocking(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<NeptuneAcousticTelemetry, NeptuneError> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neptune_acoustic_blocking_staging"),
            size: 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("neptune_acoustic_blocking_copy"),
        });
        encoder.copy_buffer_to_buffer(&self.telemetry_buf, 0, &staging, 0, 64);
        queue.submit(Some(encoder.finish()));

        let status = Arc::new(AtomicU8::new(MAP_PENDING));
        let status_cb = Arc::clone(&status);
        staging.slice(..64).map_async(wgpu::MapMode::Read, move |res| {
            status_cb.store(
                if res.is_ok() { MAP_READY } else { MAP_ERROR },
                Ordering::Release,
            );
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        if status.load(Ordering::Acquire) != MAP_READY {
            return Err(NeptuneError::Execution(
                "neptune acoustic blocking staging map failed".into(),
            ));
        }

        let pkt = {
            let view = staging
                .slice(..64)
                .get_mapped_range()
                .map_err(|e| NeptuneError::Execution(format!("acoustic staging view: {e}")))?;
            *bytemuck::from_bytes::<NeptuneAcousticTelemetry>(&view[..64])
        };
        staging.unmap();

        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .latest = pkt;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Instant;

    use crate::WgpuRenderDevice;
    use crate::lip_extractor::{FluidLipExtractorConfig, FluidLipExtractorGpu};
    use crate::ocean::{IfftGridSize, IfftOceanConfig};
    use crate::swe::{FluidFluxGpu, FluidFluxGpuConfig};

    static ACOUSTIC_METAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn acoustic_telemetry_struct_is_exact_64_bytes() {
        assert_eq!(std::mem::size_of::<NeptuneAcousticTelemetry>(), 64);
        assert_eq!(std::mem::align_of::<NeptuneAcousticTelemetry>(), 4);
        assert_eq!(std::mem::size_of::<AcousticUniforms>(), 64);

        let sample = NeptuneAcousticTelemetry {
            total_discharge_q: 18.5,
            impact_power_watts: 254_000.0,
            swe_breaking_energy: 42_100.0,
            ocean_whitecap_coverage: 0.17,
            submerged_centroid_x: -1.5,
            submerged_centroid_y: 0.0,
            submerged_centroid_z: 2.25,
            mean_impact_velocity: 16.4,
            active_lip_count: 40,
            active_particle_count: 24_576,
            peak_wave_height_m: 1.85,
            dominant_frequency_hz: 642.0,
            frame_index: 42,
            coastal_bands_ab: 0,
            coastal_bands_cd: 0,
            tube_enclosure_q16: 0,
        };
        let mut packed = sample;
        packed.pack_coastal_bands(0.35, 0.72, 0.58, 0.21, 0.85, 0x0003);
        assert!((packed.swell_rumble() - 0.35).abs() < 2e-3);
        assert!((packed.lip_thunder_impact() - 0.72).abs() < 2e-3);
        assert!((packed.whitewater_hiss() - 0.58).abs() < 2e-3);
        assert!((packed.swash_pebble_recede() - 0.21).abs() < 2e-3);
        assert!((packed.tube_enclosure() - 0.85).abs() < 1e-4);
        assert_eq!(packed.tube_enclosure_flags(), 0x0003);

        let bytes = bytemuck::bytes_of(&packed);
        assert_eq!(bytes.len(), 64);
        let decoded: &NeptuneAcousticTelemetry = bytemuck::from_bytes(bytes);
        assert_eq!(*decoded, packed);
    }

    #[test]
    fn live_metal_acoustic_ring_reduces_lips_and_swe_under_50us() {
        let _gpu_guard = ACOUSTIC_METAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter required for NeptuneAcousticRing test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        // 1. Build a live cliff + waterfall river + plunge pool FluidFluxGpu field.
        let swe_cfg = FluidFluxGpuConfig {
            width: 128,
            height: 64,
            cell_size: 0.5,
            ..FluidFluxGpuConfig::default()
        };
        let origin_xz = [-32.0_f32, -16.0_f32];
        let mut init_cells = vec![GpuFluxCell::default(); swe_cfg.cell_count()];
        for z in 0..swe_cfg.height {
            for x in 0..swe_cfg.width {
                let idx = (z * swe_cfg.width + x) as usize;
                let bed = if x <= 24 {
                    14.0
                } else if x <= 28 {
                    let t = (x - 24) as f32 / 4.0;
                    14.0 * (1.0 - t) - 2.0 * t
                } else {
                    -2.0
                };
                let (depth, vx, foam, crest) = if x <= 26 && (18..46).contains(&z) {
                    (0.40, 3.4, 0.25, 0.15)
                } else if x >= 30 {
                    (2.0, 0.4, 0.35, 0.20)
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                init_cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    vel_x: vx,
                    foam_density: foam,
                    breaking_crest: crest,
                    ..GpuFluxCell::default()
                };
            }
        }
        let mut swe = FluidFluxGpu::new(device, swe_cfg, Some(&init_cells))
            .with_domain_origin_xz(origin_xz)
            .with_water_level_y(0.0);

        let lip_cfg = FluidLipExtractorConfig {
            grid_w: swe_cfg.width,
            grid_h: swe_cfg.height,
            domain_origin_xz: origin_xz,
            cell_size_m: swe_cfg.cell_size,
            water_level_y: 0.0,
            ..FluidLipExtractorConfig::default()
        };
        let mut lip_extractor = FluidLipExtractorGpu::new(device, lip_cfg);

        // 2. Build & step a 3-cascade IfftOceanGpu field so displacement & whitecap foam are active.
        let ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size64,
            wind_speed_mps: 18.0,
            ..IfftOceanConfig::default()
        };
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        for step_i in 0..4 {
            ocean.step_gpu(device, queue, 0.5 + step_i as f32 * 0.25, 1.0 / 60.0);
        }

        // Extract live GPU lip segments and couple into plunge pool once.
        {
            let mut enc = device.create_command_encoder(&Default::default());
            swe.upload_uniforms(queue, 1.0 / 60.0);
            swe.encode_substep(&mut enc);
            lip_extractor.extract_from_flux_cells_buffer(
                device,
                queue,
                &mut enc,
                swe.active_cell_buffer(),
            );
            swe.encode_lip_plunge_couple_with_count(
                device,
                queue,
                &mut enc,
                lip_extractor.segments_buffer(),
                Some(lip_extractor.segment_count_buffer()),
                lip_cfg.max_segments,
                1.0 / 60.0,
                1.0,
            );
            queue.submit(Some(enc.finish()));
        }

        let lip_cnt_diag = lip_extractor
            .readback_segment_count(device, queue)
            .expect("lip count readback");

        // 3. Create NeptuneAcousticRing and verify < 1 KB VRAM footprint.
        let mut ring = NeptuneAcousticRing::new(device);
        assert!(
            ring.allocated_vram_bytes() < 1024,
            "acoustic ring VRAM must stay < 1 KB, got {} B",
            ring.allocated_vram_bytes()
        );

        let sources = AcousticReduceSources {
            lips: Some((
                lip_extractor.segments_buffer(),
                Some(lip_extractor.segment_count_buffer()),
                lip_cfg.max_segments,
            )),
            swe_cells: Some((
                swe.active_cell_buffer(),
                swe_cfg.width,
                swe_cfg.height,
                swe_cfg.cell_size,
                origin_xz,
            )),
            ocean: Some(&ocean),
            shorebreak_breakers: None,
            particle_indirect_args: None,
            particle_count_fallback: 24_576,
            water_level_y: 0.0,
            gravity: 9.81,
            frame_index: 1,
        };

        // Run blocking verification first.
        {
            let mut enc = device.create_command_encoder(&Default::default());
            ring.encode_reduce(device, queue, &mut enc, &sources);
            queue.submit(Some(enc.finish()));
        }
        let blocking = ring
            .readback_blocking(device, queue)
            .expect("blocking acoustic readback must succeed");

        assert_eq!(blocking.active_lip_count, lip_cnt_diag);
        assert!(
            blocking.total_discharge_q > 0.0,
            "expected positive waterfall discharge Q, got {}",
            blocking.total_discharge_q
        );
        assert!(
            blocking.impact_power_watts > 0.0,
            "expected positive plunge impact power, got {}",
            blocking.impact_power_watts
        );
        assert!(
            blocking.swe_breaking_energy > 0.0,
            "expected positive SWE rapids/surf energy, got {}",
            blocking.swe_breaking_energy
        );
        assert!(
            (0.0..=1.0).contains(&blocking.ocean_whitecap_coverage),
            "ocean whitecap coverage must be in [0, 1], got {}",
            blocking.ocean_whitecap_coverage
        );
        assert!(
            blocking.submerged_centroid_x.is_finite()
                && blocking.submerged_centroid_y.is_finite()
                && blocking.submerged_centroid_z.is_finite(),
            "centroid must be finite: ({}, {}, {})",
            blocking.submerged_centroid_x,
            blocking.submerged_centroid_y,
            blocking.submerged_centroid_z
        );
        assert!(blocking.mean_impact_velocity > 5.0);
        assert!(blocking.active_lip_count > 0);
        assert_eq!(blocking.active_particle_count, 24_576);
        assert!(blocking.peak_wave_height_m > 0.0);
        assert!(blocking.dominant_frequency_hz > 50.0);
        assert!(
            (0.0..=1.0).contains(&blocking.swell_rumble())
                && (0.0..=1.0).contains(&blocking.lip_thunder_impact())
                && (0.0..=1.0).contains(&blocking.whitewater_hiss())
                && (0.0..=1.0).contains(&blocking.swash_pebble_recede())
                && (0.0..=1.0).contains(&blocking.tube_enclosure())
        );
        assert!(
            blocking.lip_thunder_impact() > 0.0 && blocking.whitewater_hiss() > 0.0,
            "waterfall + SWE breaking surf must drive coastal acoustic bands: thunder={}, hiss={}",
            blocking.lip_thunder_impact(),
            blocking.whitewater_hiss()
        );

        // 4. Verify non-blocking 3-frame async staging ring retrieval.
        for frame in 2..=4_u32 {
            let mut f_src = sources;
            f_src.frame_index = frame;
            let mut enc = device.create_command_encoder(&Default::default());
            ring.encode_reduce(device, queue, &mut enc, &f_src);
            queue.submit(Some(enc.finish()));
            ring.notify_submitted();
            let _ = ring.poll_nonblocking(device);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("flush 3 async acoustic frames");
        let async_pkt = ring
            .poll_nonblocking(device)
            .unwrap_or_else(|| ring.latest_telemetry());
        assert!(async_pkt.frame_index >= 2);
        assert!(async_pkt.total_discharge_q > 0.0);
        assert!(async_pkt.impact_power_watts > 0.0);

        // 5. Benchmark GPU dispatch latency (< 0.05 ms / 50 us per dispatch).
        ring.write_uniforms(queue, &sources);
        for _ in 0..8 {
            let mut enc = device.create_command_encoder(&Default::default());
            ring.encode_reduce_with_uploaded_uniforms(device, &mut enc, &sources, false);
            queue.submit(Some(enc.finish()));
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("warmup poll");

        // Warm up caches & Metal GPU clocks cleanly.
        for _ in 0..16 {
            let mut enc = device.create_command_encoder(&Default::default());
            ring.encode_batch_into_single_pass(device, &mut enc, &sources, 1);
            queue.submit(Some(enc.finish()));
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("warmup poll");

        let runs = 200_u32;
        let dispatches_per_frame = 4_u32; // lips + swe + ocean + finalize
        let mut enc = device.create_command_encoder(&Default::default());
        ring.encode_batch_into_single_pass(device, &mut enc, &sources, runs);
        let cmd_buf = enc.finish();

        let t0 = Instant::now();
        queue.submit(Some(cmd_buf));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("benchmark poll");
        let ms_per_frame = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(runs);
        let ms_per_dispatch = ms_per_frame / f64::from(dispatches_per_frame);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");

        println!(
            "[ACOUSTICS METAL] {ms_per_dispatch:.4} ms/dispatch ({:.2} us/dispatch, {ms_per_frame:.4} ms full 4-dispatch pass) | vram={} B | Q={:.2} m^3/s | P={:.1} kW | SWE_E={:.1} J | whitecap={:.3} | peak_wave={:.2} m | f_dom={:.1} Hz | lips={} | centroid=({:.2}, {:.2}, {:.2})",
            ms_per_dispatch * 1000.0,
            ring.allocated_vram_bytes(),
            async_pkt.total_discharge_q,
            async_pkt.impact_power_watts * 0.001,
            async_pkt.swe_breaking_energy,
            async_pkt.ocean_whitecap_coverage,
            async_pkt.peak_wave_height_m,
            async_pkt.dominant_frequency_hz,
            async_pkt.active_lip_count,
            async_pkt.submerged_centroid_x,
            async_pkt.submerged_centroid_y,
            async_pkt.submerged_centroid_z
        );

        assert!(
            ms_per_dispatch < 0.05,
            "acoustic GPU reduction must run under 0.05 ms/dispatch (50 us), got {ms_per_dispatch:.4} ms"
        );
    }
}
