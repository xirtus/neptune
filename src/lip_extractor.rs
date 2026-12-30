// SPDX-License-Identifier: MPL-2.0
//! Live GPU & CPU SWE Cliff-Lip Outflow Extractor (`FluidLipExtractorGpu`, `MPL-2.0`).
//!
//! Scans 2D shallow-water height/velocity fields (`GpuFluxCell` from `FluidFluxGpu` or
//! `vec4<f32>` + `ground_cm` buffers from `FluidFluxExactGpu`) to detect true convex waterfall
//! brink cells, compute initial critical/SWE outflow velocity `v0` and unit discharge `q_flux`,
//! and march a 3D parabolic free-fall trajectory to solve exact `impact_tau` against intermediate
//! rock ledges and the plunge-pool surface `water_level_y`.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::swe_exact::{FluidFluxExactConfig, FluidFluxExactGpu};
use crate::swe::GpuFluxCell;
use crate::error::NeptuneError as RenderHardwareError;

/// Shared 48-byte 16-byte-aligned waterfall cliff-lip segment contract between
/// `FluidLipExtractorGpu`, `FluidWaterfallStreaks`, `FluidParticlesGpu`, and Claude's `FluidFallNappe`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLipSegment {
    /// `[lip_x, lip_y, lip_z, q_flux (h0 * |v0|, m^2/s)]`
    pub pos_q: [f32; 4],
    /// `[vx, vy, vz (initial outflow vel, m/s), impact_tau (time to first rock/pool hit, s)]`
    pub vel_tau: [f32; 4],
    /// `[out_x, out_z (unit horizontal lip normal), seg_width_m, crest_depth_m]`
    pub outward_meta: [f32; 4],
}

pub const LIP_SEGMENT_STRIDE_BYTES: usize = 48;
const _: () = assert!(std::mem::size_of::<GpuLipSegment>() == LIP_SEGMENT_STRIDE_BYTES);

/// Compute workgroup dimension (`8×8 = 64` threads) for 2D grid lip scanning.
const LIP_WORKGROUP_DIM: u32 = 8;

/// Parabolic free-fall integration step (`0.04 s`) and horizon (`100` steps = `4.0 s`).
const PARABOLA_DT_S: f32 = 0.04;
const PARABOLA_MAX_STEPS: u32 = 100;

/// Steep rock-ledge downhill slope threshold (`tan(48°) ≈ 1.1106`) for secondary nappe relaunch.
const LEDGE_RELAUNCH_SLOPE_TAN: f32 = 1.11;
/// Minimum secondary cliff drop in meters below a rock-ledge impact to relaunch a Hop-1 cascade.
const LEDGE_RELAUNCH_MIN_DROP_M: f32 = 1.5;

/// Configuration for CPU and GPU cliff-lip waterfall extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidLipExtractorConfig {
    /// Shallow-water grid width in cells along `X` (or `U` for `FluidFluxExactGpu`).
    pub grid_w: u32,
    /// Shallow-water grid height in cells along `Z` (or `V` for `FluidFluxExactGpu`).
    pub grid_h: u32,
    /// World-space domain min-corner `[x0, z0]` in meters.
    pub domain_origin_xz: [f32; 2],
    /// Horizontal cell spacing in meters.
    pub cell_size_m: f32,
    /// Downstream plunge-pool / sea-level elevation `Y` in meters.
    pub water_level_y: f32,
    /// Minimum water column depth at the brink in meters (`0.015` default).
    pub min_depth_m: f32,
    /// Minimum terrain slope tangent `|∇bed_y|` (`~0.78` = ~38° default).
    pub min_slope_tan: f32,
    /// Minimum unit discharge `q = depth * |v0|` in `m²/s` (`0.015` default).
    pub min_flux_q: f32,
    /// Maximum extracted lip segments stored & sorted per frame (`1024` default).
    pub max_segments: u32,
    /// Gravitational acceleration magnitude in `m/s²` (`9.81` default).
    pub gravity: f32,
    /// Minimum drop height above `water_level_y` in meters (`1.5` default).
    pub min_drop_m: f32,
}

impl Default for FluidLipExtractorConfig {
    fn default() -> Self {
        Self {
            grid_w: 128,
            grid_h: 128,
            domain_origin_xz: [0.0, 0.0],
            cell_size_m: 0.5,
            water_level_y: 0.0,
            min_depth_m: 0.015,
            min_slope_tan: 0.78,
            min_flux_q: 0.015,
            max_segments: 1024,
            gravity: 9.81,
            min_drop_m: 1.5,
        }
    }
}

impl FluidLipExtractorConfig {
    /// Derive extractor configuration from a [`FluidFluxExactConfig`].
    #[must_use]
    pub fn from_exact_config(
        exact: &FluidFluxExactConfig,
        domain_origin_xz: [f32; 2],
        water_level_y: f32,
    ) -> Self {
        Self {
            grid_w: exact.width,
            grid_h: exact.height,
            domain_origin_xz,
            cell_size_m: (exact.area_world_pixel_size * 0.01).max(0.05),
            water_level_y,
            ..Self::default()
        }
    }

    /// Derive extractor configuration from a domain center `[cx, cz]` in meters.
    #[must_use]
    pub fn from_centered_domain(
        grid_w: u32,
        grid_h: u32,
        domain_center_xz: [f32; 2],
        cell_size_m: f32,
        water_level_y: f32,
    ) -> Self {
        let dx = cell_size_m.max(1e-4);
        let half_x = 0.5 * (grid_w as f32) * dx;
        let half_z = 0.5 * (grid_h as f32) * dx;
        Self {
            grid_w,
            grid_h,
            domain_origin_xz: [domain_center_xz[0] - half_x, domain_center_xz[1] - half_z],
            cell_size_m: dx,
            water_level_y,
            ..Self::default()
        }
    }
}

#[inline]
fn cell_index_clamped(x: i32, z: i32, w: u32, h: u32) -> usize {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cz = z.clamp(0, h as i32 - 1) as usize;
    cz * (w as usize) + cx
}

#[inline]
fn bed_grad_cpu(cells: &[GpuFluxCell], x: i32, z: i32, w: u32, h: u32, dx: f32) -> (f32, f32) {
    let bl = cells[cell_index_clamped(x - 1, z, w, h)].terrain_height;
    let br = cells[cell_index_clamped(x + 1, z, w, h)].terrain_height;
    let bt = cells[cell_index_clamped(x, z - 1, w, h)].terrain_height;
    let bb = cells[cell_index_clamped(x, z + 1, w, h)].terrain_height;
    let inv_2dx = 0.5 / dx;
    ((br - bl) * inv_2dx, (bb - bt) * inv_2dx)
}

#[inline]
fn sample_bed_grad_world_cpu(
    cells: &[GpuFluxCell],
    wx: f32,
    wz: f32,
    origin_xz: [f32; 2],
    w: u32,
    h: u32,
    dx: f32,
) -> (f32, f32) {
    let eps = 0.5 * dx;
    let bl = sample_bed_bilinear_cpu(cells, wx - eps, wz, origin_xz, w, h, dx);
    let br = sample_bed_bilinear_cpu(cells, wx + eps, wz, origin_xz, w, h, dx);
    let bt = sample_bed_bilinear_cpu(cells, wx, wz - eps, origin_xz, w, h, dx);
    let bb = sample_bed_bilinear_cpu(cells, wx, wz + eps, origin_xz, w, h, dx);
    ((br - bl) / dx, (bb - bt) / dx)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_ledge_relaunch_kinematics_cpu(
    v0_x: f32,
    v0_z: f32,
    vy0: f32,
    tau0: f32,
    g: f32,
    q_flux0: f32,
    grad_x: f32,
    grad_z: f32,
    flow_tan_x: f32,
    flow_tan_z: f32,
    effective_tan: f32,
) -> ([f32; 3], [f32; 2], f32, f32) {
    let grad_len = grad_x.hypot(grad_z);
    let (mut out_x, mut out_z) = if grad_len > 0.20 {
        (-grad_x / grad_len, -grad_z / grad_len)
    } else {
        (flow_tan_x, flow_tan_z)
    };
    if out_x * flow_tan_x + out_z * flow_tan_z < 0.0 {
        out_x = flow_tan_x;
        out_z = flow_tan_z;
    }

    let slope_mag = grad_len.max(effective_tan);
    let (nx_raw, ny_raw, nz_raw) = if grad_len > 0.35 {
        (-grad_x, 1.0_f32, -grad_z)
    } else {
        (-out_x * slope_mag, 1.0_f32, -out_z * slope_mag)
    };
    let n_len = (nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)
        .sqrt()
        .max(1e-5);
    let (nx, ny, nz) = (nx_raw / n_len, ny_raw / n_len, nz_raw / n_len);

    let v_in_x = v0_x;
    let v_in_y = vy0 - g * tau0;
    let v_in_z = v0_z;
    let speed_in = (v_in_x * v_in_x + v_in_y * v_in_y + v_in_z * v_in_z).sqrt();
    let v_n_dot = v_in_x * nx + v_in_y * ny + v_in_z * nz;

    let (mut def_x, mut def_y, mut def_z) = if v_n_dot < 0.0 {
        let vt_x = v_in_x - nx * v_n_dot;
        let vt_y = v_in_y - ny * v_n_dot;
        let vt_z = v_in_z - nz * v_n_dot;
        let bounce = -v_n_dot * 0.16;
        (
            vt_x * 0.72 + nx * bounce,
            vt_y * 0.72 + ny * bounce,
            vt_z * 0.72 + nz * bounce,
        )
    } else {
        (v_in_x * 0.72, v_in_y * 0.72, v_in_z * 0.72)
    };

    let v_out_proj = def_x * out_x + def_z * out_z;
    let min_horiz = v0_x.hypot(v0_z).mul_add(0.75, 0.0).max(0.28 * speed_in);
    if v_out_proj < min_horiz {
        let boost = min_horiz - v_out_proj;
        def_x += out_x * boost;
        def_z += out_z * boost;
    }

    let horiz_speed = def_x.hypot(def_z).max(0.25);
    let max_down = effective_tan.max(1.11) * 0.85 * horiz_speed;
    def_y = def_y.clamp(-max_down.max(4.0), -0.15 * horiz_speed);

    let max_speed = 0.85 * speed_in;
    let cur_speed = (def_x * def_x + def_y * def_y + def_z * def_z).sqrt();
    if cur_speed > max_speed && cur_speed > 1e-5 {
        let s = max_speed / cur_speed;
        def_x *= s;
        def_y *= s;
        def_z *= s;
    }

    let speed_xz_1 = def_x.hypot(def_z).max(0.25);
    let q_flux_1 = q_flux0;
    let depth_1 = (q_flux_1 / speed_xz_1).max(0.002);
    ([def_x, def_y, def_z], [out_x, out_z], depth_1, q_flux_1)
}

#[inline]
fn sample_bed_bilinear_cpu(
    cells: &[GpuFluxCell],
    wx: f32,
    wz: f32,
    origin_xz: [f32; 2],
    w: u32,
    h: u32,
    dx: f32,
) -> f32 {
    let fx = (wx - origin_xz[0]) / dx - 0.5;
    let fz = (wz - origin_xz[1]) / dx - 0.5;
    let x0 = fx.floor() as i32;
    let z0 = fz.floor() as i32;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);
    let b00 = cells[cell_index_clamped(x0, z0, w, h)].terrain_height;
    let b10 = cells[cell_index_clamped(x0 + 1, z0, w, h)].terrain_height;
    let b01 = cells[cell_index_clamped(x0, z0 + 1, w, h)].terrain_height;
    let b11 = cells[cell_index_clamped(x0 + 1, z0 + 1, w, h)].terrain_height;
    let b0 = b00 + (b10 - b00) * tx;
    let b1 = b01 + (b11 - b01) * tx;
    b0 + (b1 - b0) * tz
}

/// Deterministic CPU cliff-lip extractor operating on [`GpuFluxCell`] grids.
///
/// Selects convex brink cells (`depth >= min_depth_m`, `bed_y >= water_level_y + min_drop_m`,
/// `|∇bed_y| >= min_slope_tan`, sharp immediate downhill drop, and gentler uphill neighbor so
/// flat upper shelves, mid-cliff walls, and plunge pools are rejected), computes critical-blended
/// outflow velocity `v0`, unit flux `q_flux`, and parabolic `impact_tau`, then sorts and caps
/// deterministically up to `cfg.max_segments`.
#[must_use]
pub fn extract_lip_segments_cpu(
    cells: &[GpuFluxCell],
    cfg: &FluidLipExtractorConfig,
) -> Vec<GpuLipSegment> {
    let w = cfg.grid_w;
    let h = cfg.grid_h;
    let cell_count = (w as usize).saturating_mul(h as usize);
    if w < 3
        || h < 3
        || cfg.max_segments == 0
        || !cfg.cell_size_m.is_finite()
        || cfg.cell_size_m <= 1e-4
        || cells.len() < cell_count
    {
        return Vec::new();
    }

    let dx = cfg.cell_size_m.max(1e-4);
    let inv_dx = 1.0 / dx;
    let inv_2dx = 0.5 * inv_dx;
    let g = cfg.gravity.max(0.1);
    let min_bed_y = cfg.water_level_y + cfg.min_drop_m;
    let min_depth = cfg.min_depth_m;
    let min_slope_tan = cfg.min_slope_tan;
    let min_slope_tan_sq = if min_slope_tan > 0.0 {
        min_slope_tan * min_slope_tan
    } else {
        0.0
    };
    let min_down_tan = min_slope_tan * 0.75;
    let w_usize = w as usize;
    let origin_x = cfg.domain_origin_xz[0];
    let origin_z = cfg.domain_origin_xz[1];
    let hdist0_sq = (0.35 * dx) * (0.35 * dx);
    let hdist1_sq = (0.45 * dx) * (0.45 * dx);

    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const NEIGHBORS_8: [(i32, i32, f32, f32, f32); 8] = [
        (-1, -1, -INV_SQRT2, -INV_SQRT2, INV_SQRT2),
        (0, -1, 0.0, -1.0, 1.0),
        (1, -1, INV_SQRT2, -INV_SQRT2, INV_SQRT2),
        (-1, 0, -1.0, 0.0, 1.0),
        (1, 0, 1.0, 0.0, 1.0),
        (-1, 1, -INV_SQRT2, INV_SQRT2, INV_SQRT2),
        (0, 1, 0.0, 1.0, 1.0),
        (1, 1, INV_SQRT2, INV_SQRT2, INV_SQRT2),
    ];

    let sample_bed_inv = |wx: f32, wz: f32| -> f32 {
        let fx = (wx - origin_x) * inv_dx - 0.5;
        let fz = (wz - origin_z) * inv_dx - 0.5;
        let x0 = fx.floor() as i32;
        let z0 = fz.floor() as i32;
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        let b00 = cells[cell_index_clamped(x0, z0, w, h)].terrain_height;
        let b10 = cells[cell_index_clamped(x0 + 1, z0, w, h)].terrain_height;
        let b01 = cells[cell_index_clamped(x0, z0 + 1, w, h)].terrain_height;
        let b11 = cells[cell_index_clamped(x0 + 1, z0 + 1, w, h)].terrain_height;
        let b0 = b00 + (b10 - b00) * tx;
        let b1 = b01 + (b11 - b01) * tx;
        b0 + (b1 - b0) * tz
    };

    let mut candidates: Vec<(u32, u32, u8, GpuLipSegment)> = Vec::new();

    for z in 1..(h - 1) {
        let row_off = (z as usize) * w_usize;
        for x in 1..(w - 1) {
            let idx = row_off + (x as usize);
            let cell = &cells[idx];
            if cell.obstacle_mask >= 0.5
                || cell.water_depth < min_depth
                || cell.terrain_height < min_bed_y
                || !cell.water_depth.is_finite()
                || !cell.terrain_height.is_finite()
            {
                continue;
            }
            let depth = cell.water_depth;
            let bed_y = cell.terrain_height;

            // Interior cell: direct neighbor indexing without clamping.
            let dh_dx = (cells[idx + 1].terrain_height - cells[idx - 1].terrain_height) * inv_2dx;
            let dh_dz = (cells[idx + w_usize].terrain_height - cells[idx - w_usize].terrain_height)
                * inv_2dx;
            let grad_sq = dh_dx * dh_dx + dh_dz * dh_dz;
            if grad_sq < min_slope_tan_sq || !grad_sq.is_finite() {
                continue;
            }
            let grad_mag = grad_sq.sqrt();
            if grad_mag < min_slope_tan {
                continue;
            }

            let inv_grad = 1.0 / grad_mag;
            let out_x = -dh_dx * inv_grad;
            let out_z = -dh_dz * inv_grad;

            // Verify immediate downhill drop in outward half-space using precomputed unit offsets.
            let mut max_down_tan = 0.0_f32;
            for &(dx_i, dz_i, dir_x, dir_z, step_inv) in &NEIGHBORS_8 {
                if dir_x * out_x + dir_z * out_z > 0.25 {
                    let nb_idx =
                        ((z as isize + dz_i as isize) as usize) * w_usize + (x as isize + dx_i as isize) as usize;
                    let drop_tan = (bed_y - cells[nb_idx].terrain_height) * (inv_dx * step_inv);
                    if drop_tan > max_down_tan {
                        max_down_tan = drop_tan;
                    }
                }
            }
            if max_down_tan < min_down_tan {
                continue;
            }

            // True brink convexity check: reject mid-cliff walls whose uphill neighbor is already
            // as steep as the current cell.
            let ux = (x as i32) - out_x.round() as i32;
            let uz = (z as i32) - out_z.round() as i32;
            let (udh_dx, udh_dz) = bed_grad_cpu(cells, ux, uz, w, h, dx);
            let uphill_grad_sq = udh_dx * udh_dx + udh_dz * udh_dz;
            let grad_limit = 0.65 * grad_mag;
            if uphill_grad_sq >= grad_limit * grad_limit {
                continue;
            }

            let wx = origin_x + (x as f32 + 0.5) * dx;
            let wz = origin_z + (z as f32 + 0.5) * dx;
            let bed_up = sample_bed_inv(wx - out_x * dx, wz - out_z * dx);
            let uphill_one_sided_tan = (bed_up - bed_y) * inv_dx;
            let is_convex_brink = uphill_grad_sq < min_slope_tan_sq
                || uphill_one_sided_tan < 0.65 * max_down_tan;
            if !is_convex_brink {
                continue;
            }

            // Initial outflow velocity v0: blend SWE velocity with critical brink speed sqrt(g*h).
            let v_crit = (g * depth).sqrt();
            let vx_cell = if cell.vel_x.is_finite() {
                cell.vel_x
            } else {
                0.0
            };
            let vz_cell = if cell.vel_z.is_finite() {
                cell.vel_z
            } else {
                0.0
            };
            let v_swe_out = vx_cell * out_x + vz_cell * out_z;
            let v_n = v_swe_out.max(v_crit);
            let vx_tan = vx_cell - v_swe_out * out_x;
            let vz_tan = vz_cell - v_swe_out * out_z;
            let vx0 = vx_tan * 0.85 + out_x * v_n;
            let vz0 = vz_tan * 0.85 + out_z * v_n;
            let upstream_slope_y = ((bed_y - bed_up) * inv_dx).clamp(-0.45, 0.0);
            let vy0 = (upstream_slope_y * v_n - 0.10 * v_crit).clamp(-4.5, -0.02);

            let speed_xz = vx0.hypot(vz0);
            let q_flux = depth * speed_xz;
            if q_flux < cfg.min_flux_q || !q_flux.is_finite() {
                continue;
            }

            let lip_y = bed_y + 0.5 * depth;
            let mut impact_tau = PARABOLA_DT_S * (PARABOLA_MAX_STEPS as f32);
            let mut prev_t = 0.0_f32;
            let mut prev_clear = lip_y - bed_y.max(cfg.water_level_y);
            let mut hit_rock = false;
            let mut hit_bed = cfg.water_level_y;

            for step in 1..=PARABOLA_MAX_STEPS {
                let t = (step as f32) * PARABOLA_DT_S;
                let px = wx + vx0 * t;
                let pz = wz + vz0 * t;
                let py = lip_y + vy0 * t - 0.5 * g * t * t;
                let dpx = px - wx;
                let dpz = pz - wz;
                let surface_y = if t >= 0.08 || dpx * dpx + dpz * dpz >= hdist0_sq {
                    sample_bed_inv(px, pz).max(cfg.water_level_y)
                } else {
                    cfg.water_level_y
                };
                let clear = py - surface_y;
                if clear <= 0.0 {
                    let frac = if prev_clear > 0.0 {
                        (prev_clear / (prev_clear - clear).max(1e-5)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    impact_tau = prev_t + frac * PARABOLA_DT_S;
                    let hx = wx + vx0 * impact_tau;
                    let hz = wz + vz0 * impact_tau;
                    hit_bed = sample_bed_inv(hx, hz);
                    hit_rock = hit_bed > cfg.water_level_y + 0.15;
                    break;
                }
                prev_t = t;
                prev_clear = clear;
            }

            let seg_width_m = dx / out_x.abs().max(out_z.abs()).max(0.5);
            candidates.push((
                z,
                x,
                0,
                GpuLipSegment {
                    pos_q: [wx, lip_y, wz, q_flux],
                    vel_tau: [vx0, vy0, vz0, impact_tau],
                    outward_meta: [out_x, out_z, seg_width_m, depth],
                },
            ));

            // Hop 1: secondary deflected ledge cascade if impact hits a protruding rock ledge
            // whose local downhill slope > tan(48°) or drops > 1.5 m ahead into a deeper tier.
            if hit_rock
                && (hit_bed - cfg.water_level_y) > cfg.min_drop_m.max(LEDGE_RELAUNCH_MIN_DROP_M)
            {
                let imp_x = wx + vx0 * impact_tau;
                let imp_z = wz + vz0 * impact_tau;
                let flow_len = speed_xz.max(1e-5);
                let flow_tan_x = vx0 / flow_len;
                let flow_tan_z = vz0 / flow_len;
                let (lg_x, lg_z) = sample_bed_grad_world_cpu(
                    cells,
                    imp_x,
                    imp_z,
                    cfg.domain_origin_xz,
                    w,
                    h,
                    dx,
                );
                let local_slope_tan = lg_x.hypot(lg_z);
                let local_down_tan = -(lg_x * flow_tan_x + lg_z * flow_tan_z);

                let look_max = (4.5 * dx).min(2.5);
                let mut max_ahead_tan = 0.0_f32;
                let mut max_ahead_drop = 0.0_f32;
                let mut shoulder_found = false;
                let mut shoulder_x = imp_x;
                let mut shoulder_z = imp_z;
                let mut shoulder_bed = hit_bed;
                for k in 1..=5_u32 {
                    let dk = (k as f32) * 0.2 * look_max;
                    let ax = imp_x + flow_tan_x * dk;
                    let az = imp_z + flow_tan_z * dk;
                    let abed =
                        sample_bed_bilinear_cpu(cells, ax, az, cfg.domain_origin_xz, w, h, dx);
                    let drop_k = hit_bed - abed;
                    let tan_k = drop_k / dk.max(1e-4);
                    max_ahead_tan = max_ahead_tan.max(tan_k);
                    max_ahead_drop = max_ahead_drop.max(drop_k);
                    if !shoulder_found
                        && (tan_k > LEDGE_RELAUNCH_SLOPE_TAN || drop_k > 0.35 * dx)
                    {
                        shoulder_found = true;
                        shoulder_x = ax;
                        shoulder_z = az;
                        shoulder_bed = abed;
                    }
                }

                let steep_slope =
                    local_down_tan.max(local_slope_tan).max(max_ahead_tan) > LEDGE_RELAUNCH_SLOPE_TAN;
                let deep_drop = max_ahead_drop > LEDGE_RELAUNCH_MIN_DROP_M;
                let active_drop = max_ahead_drop > 0.35 * dx;
                if active_drop && (steep_slope || deep_drop) {
                    let use_imp = local_down_tan > LEDGE_RELAUNCH_SLOPE_TAN;
                    let base_x = if use_imp { imp_x } else { shoulder_x };
                    let base_z = if use_imp { imp_z } else { shoulder_z };
                    let base_bed = if use_imp { hit_bed } else { shoulder_bed };
                    let (eg_x, eg_z) = sample_bed_grad_world_cpu(
                        cells,
                        base_x,
                        base_z,
                        cfg.domain_origin_xz,
                        w,
                        h,
                        dx,
                    );
                    let eff_tan = local_down_tan.max(max_ahead_tan);
                    let (v1, out1, depth1, q1) = compute_ledge_relaunch_kinematics_cpu(
                        vx0,
                        vz0,
                        vy0,
                        impact_tau,
                        g,
                        q_flux,
                        eg_x,
                        eg_z,
                        flow_tan_x,
                        flow_tan_z,
                        eff_tan,
                    );
                    let launch_x = base_x + out1[0] * (0.35 * dx);
                    let launch_z = base_z + out1[1] * (0.35 * dx);
                    let launch_bed = sample_bed_bilinear_cpu(
                        cells,
                        launch_x,
                        launch_z,
                        cfg.domain_origin_xz,
                        w,
                        h,
                        dx,
                    )
                    .min(base_bed);
                    let lip_y_1 = launch_bed.max(cfg.water_level_y + 0.1) + 0.5 * depth1;
                    if lip_y_1 > cfg.water_level_y + 0.5 {
                        let mut tau1 = PARABOLA_DT_S * (PARABOLA_MAX_STEPS as f32);
                        let mut prev_t1 = 0.0_f32;
                        let mut prev_clear1 = lip_y_1 - launch_bed.max(cfg.water_level_y);
                        for step1 in 1..=PARABOLA_MAX_STEPS {
                            let t1 = (step1 as f32) * PARABOLA_DT_S;
                            let px1 = launch_x + v1[0] * t1;
                            let pz1 = launch_z + v1[2] * t1;
                            let py1 = lip_y_1 + v1[1] * t1 - 0.5 * g * t1 * t1;
                            let dpx1 = px1 - launch_x;
                            let dpz1 = pz1 - launch_z;
                            let surf1 = if t1 >= 0.08 || dpx1 * dpx1 + dpz1 * dpz1 >= hdist1_sq {
                                sample_bed_inv(px1, pz1).max(cfg.water_level_y)
                            } else {
                                cfg.water_level_y
                            };
                            let clear1 = py1 - surf1;
                            if clear1 <= 0.0 {
                                let frac1 = if prev_clear1 > 0.0 {
                                    (prev_clear1 / (prev_clear1 - clear1).max(1e-5)).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                tau1 = prev_t1 + frac1 * PARABOLA_DT_S;
                                break;
                            }
                            prev_t1 = t1;
                            prev_clear1 = clear1;
                        }
                        if tau1 > 0.02 {
                            candidates.push((
                                z,
                                x,
                                1,
                                GpuLipSegment {
                                    pos_q: [launch_x, lip_y_1, launch_z, q1],
                                    vel_tau: [v1[0], v1[1], v1[2], tau1],
                                    outward_meta: [out1[0], out1[1], seg_width_m, depth1],
                                },
                            ));
                        }
                    }
                }
            }
        }
    }

    let cmp = |a: &(u32, u32, u8, GpuLipSegment), b: &(u32, u32, u8, GpuLipSegment)| {
        b.3.pos_q[3]
            .total_cmp(&a.3.pos_q[3])
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    };
    let cap = cfg.max_segments as usize;
    if candidates.len() > cap {
        candidates.select_nth_unstable_by(cap, cmp);
        candidates.truncate(cap);
    }
    candidates.sort_by(cmp);
    candidates.into_iter().map(|(_, _, _, seg)| seg).collect()
}

/// 64-byte GPU uniform block for [`FluidLipExtractorGpu`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct LipExtractorUniforms {
    /// `[grid_w, grid_h, max_segments, u_along_neg_z]`
    dims_flags: [u32; 4],
    /// `[origin_x, origin_z, cell_size_m, water_level_y]`
    domain_water: [f32; 4],
    /// `[min_depth_m, min_slope_tan, min_flux_q, min_drop_m]`
    thresholds: [f32; 4],
    /// `[gravity, top_y_m, vel_scale_mps, max_hops]`
    physics: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LipExtractorUniforms>() == 64);

impl LipExtractorUniforms {
    fn from_config(
        cfg: &FluidLipExtractorConfig,
        top_y_m: f32,
        vel_scale_mps: f32,
        u_along_neg_z: bool,
        max_hops: u32,
    ) -> Self {
        Self {
            dims_flags: [
                cfg.grid_w.max(1),
                cfg.grid_h.max(1),
                cfg.max_segments.max(1),
                u32::from(u_along_neg_z),
            ],
            domain_water: [
                cfg.domain_origin_xz[0],
                cfg.domain_origin_xz[1],
                cfg.cell_size_m.max(1e-4),
                cfg.water_level_y,
            ],
            thresholds: [
                cfg.min_depth_m.max(0.0),
                cfg.min_slope_tan.max(0.0),
                cfg.min_flux_q.max(0.0),
                cfg.min_drop_m.max(0.0),
            ],
            physics: [
                cfg.gravity.max(0.1),
                top_y_m,
                vel_scale_mps,
                max_hops.clamp(1, 2) as f32,
            ],
        }
    }
}

/// Shared WGSL core + entry point for `FluidFluxExactGpu` buffers (`vec4<f32>` + `ground_cm`).
const LIP_EXTRACT_COMMON_WGSL: &str = r#"
struct LipExtractorUniforms {
    dims_flags: vec4<u32>,   // [grid_w, grid_h, max_segments, u_along_neg_z]
    domain_water: vec4<f32>, // [origin_x, origin_z, cell_size_m, water_level_y]
    thresholds: vec4<f32>,   // [min_depth_m, min_slope_tan, min_flux_q, min_drop_m]
    physics: vec4<f32>,      // [gravity, top_y_m, vel_scale_mps, max_hops]
};

struct GpuLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

struct LipCounter {
    count: atomic<u32>,
    raw_count: atomic<u32>,
    pad0: u32,
    pad1: u32,
};

struct LedgeRelaunchKinematics {
    v_relaunch: vec3<f32>,
    out_xz: vec2<f32>,
    depth_1: f32,
    q_flux_1: f32,
};

@group(0) @binding(0) var<uniform> u: LipExtractorUniforms;
@group(0) @binding(1) var<storage, read_write> segments: array<GpuLipSegment>;
@group(0) @binding(2) var<storage, read_write> counter: LipCounter;

fn idx_clamped(ix: i32, iz: i32, w: u32, h: u32) -> u32 {
    let cx = u32(clamp(ix, 0, i32(w) - 1));
    let cz = u32(clamp(iz, 0, i32(h) - 1));
    return cz * w + cx;
}

fn emit_lip_segment(seg: GpuLipSegment) {
    let max_segs = min(u.dims_flags.z, arrayLength(&segments));
    let raw_idx = atomicAdd(&counter.raw_count, 1u);
    if (raw_idx < max_segs) {
        segments[raw_idx] = seg;
        atomicMax(&counter.count, raw_idx + 1u);
    }
}

fn compute_ledge_relaunch_kinematics(
    v0_xz: vec2<f32>,
    vy0: f32,
    tau0: f32,
    g: f32,
    q_flux0: f32,
    grad_edge: vec2<f32>,
    flow_tan: vec2<f32>,
    effective_tan: f32,
) -> LedgeRelaunchKinematics {
    let grad_len = length(grad_edge);
    var out_1 = select(flow_tan, -grad_edge / max(grad_len, 1e-5), grad_len > 0.20);
    if (dot(out_1, flow_tan) < 0.0) {
        out_1 = flow_tan;
    }

    let slope_mag = max(grad_len, effective_tan);
    let n_vec = select(
        normalize(vec3<f32>(-out_1.x * slope_mag, 1.0, -out_1.y * slope_mag)),
        normalize(vec3<f32>(-grad_edge.x, 1.0, -grad_edge.y)),
        grad_len > 0.35
    );

    let v_in = vec3<f32>(v0_xz.x, vy0 - g * tau0, v0_xz.y);
    let speed_in = length(v_in);
    let v_n_dot = dot(v_in, n_vec);
    var v_deflect = v_in * 0.72;
    if (v_n_dot < 0.0) {
        let v_t = v_in - n_vec * v_n_dot;
        v_deflect = v_t * 0.72 + n_vec * (-v_n_dot * 0.16);
    }

    var vh = vec2<f32>(v_deflect.x, v_deflect.z);
    let v_out_proj = dot(vh, out_1);
    let min_horiz = max(length(v0_xz) * 0.75, 0.28 * speed_in);
    if (v_out_proj < min_horiz) {
        vh = vh + out_1 * (min_horiz - v_out_proj);
    }
    let horiz_speed = max(length(vh), 0.25);
    let max_down = max(max(effective_tan, 1.11) * 0.85 * horiz_speed, 4.0);
    let vy1 = clamp(v_deflect.y, -max_down, -0.15 * horiz_speed);
    var v_relaunch = vec3<f32>(vh.x, vy1, vh.y);

    let max_speed = 0.85 * speed_in;
    let cur_speed = length(v_relaunch);
    if (cur_speed > max_speed && cur_speed > 1e-5) {
        v_relaunch = v_relaunch * (max_speed / cur_speed);
    }

    let speed_xz_1 = max(length(vec2<f32>(v_relaunch.x, v_relaunch.z)), 0.25);
    let q_flux_1 = q_flux0;
    let depth_1 = max(q_flux_1 / speed_xz_1, 0.002);
    return LedgeRelaunchKinematics(v_relaunch, out_1, depth_1, q_flux_1);
}
"#;

const LIP_EXTRACT_EXACT_ENTRY_WGSL: &str = r#"
@group(1) @binding(0) var<storage, read> exact_state: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> exact_ground_cm: array<f32>;

fn exact_bed_at(ix: i32, iy: i32, w: u32, h: u32) -> f32 {
    let ic = idx_clamped(ix, iy, w, h);
    let safe_ic = min(ic, max(arrayLength(&exact_ground_cm), 1u) - 1u);
    return u.physics.y - exact_ground_cm[safe_ic] * 0.01;
}

fn exact_grad_world(ix: i32, iy: i32, w: u32, h: u32, dx: f32, u_neg_z: bool) -> vec2<f32> {
    let bl = exact_bed_at(ix - 1, iy, w, h);
    let br = exact_bed_at(ix + 1, iy, w, h);
    let bt = exact_bed_at(ix, iy - 1, w, h);
    let bb = exact_bed_at(ix, iy + 1, w, h);
    let inv_2dx = 0.5 / dx;
    let du = (br - bl) * inv_2dx;
    let dv = (bb - bt) * inv_2dx;
    if (u_neg_z) {
        return vec2<f32>(dv, -du);
    }
    return vec2<f32>(du, dv);
}

fn exact_sample_bed_bilinear(wx: f32, wz: f32, w: u32, h: u32, dx: f32, u_neg_z: bool) -> f32 {
    let fx = select(
        (wx - u.domain_water.x) / dx - 0.5,
        f32(w) - (wz - u.domain_water.y) / dx - 0.5,
        u_neg_z,
    );
    let fy = select(
        (wz - u.domain_water.y) / dx - 0.5,
        (wx - u.domain_water.x) / dx - 0.5,
        u_neg_z,
    );
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let ty = clamp(fy - f32(y0), 0.0, 1.0);
    let b00 = exact_bed_at(x0, y0, w, h);
    let b10 = exact_bed_at(x0 + 1, y0, w, h);
    let b01 = exact_bed_at(x0, y0 + 1, w, h);
    let b11 = exact_bed_at(x0 + 1, y0 + 1, w, h);
    return mix(mix(b00, b10, tx), mix(b01, b11, tx), ty);
}

fn exact_sample_bed_grad_world(wx: f32, wz: f32, w: u32, h: u32, dx: f32, u_neg_z: bool) -> vec2<f32> {
    let eps = 0.5 * dx;
    let bl = exact_sample_bed_bilinear(wx - eps, wz, w, h, dx, u_neg_z);
    let br = exact_sample_bed_bilinear(wx + eps, wz, w, h, dx, u_neg_z);
    let bt = exact_sample_bed_bilinear(wx, wz - eps, w, h, dx, u_neg_z);
    let bb = exact_sample_bed_bilinear(wx, wz + eps, w, h, dx, u_neg_z);
    return vec2<f32>((br - bl) / dx, (bb - bt) / dx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_extract_lips_exact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_flags.x;
    let h = u.dims_flags.y;
    if (w < 3u || h < 3u || gid.x == 0u || gid.y == 0u || gid.x >= w - 1u || gid.y >= h - 1u) {
        return;
    }
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let ic = gid.y * w + gid.x;
    if (ic >= arrayLength(&exact_state) || ic >= arrayLength(&exact_ground_cm)) {
        return;
    }

    let dx = max(u.domain_water.z, 1e-4);
    let water_y = u.domain_water.w;
    let min_depth = u.thresholds.x;
    let min_slope = u.thresholds.y;
    let min_flux = u.thresholds.z;
    let min_drop = u.thresholds.w;
    let g = max(u.physics.x, 0.1);
    let vel_scale = u.physics.z;
    let u_neg_z = u.dims_flags.w != 0u;

    let st = exact_state[ic];
    let depth = max(st.z, 0.0) * 0.01;
    let bed_y = exact_bed_at(ix, iy, w, h);
    if (depth < min_depth || bed_y < water_y + min_drop) {
        return;
    }

    let grad = exact_grad_world(ix, iy, w, h, dx, u_neg_z);
    let grad_mag = length(grad);
    if (grad_mag < min_slope) {
        return;
    }
    let out_xz = -grad / grad_mag;

    var max_down_tan = 0.0;
    for (var dy_i = -1; dy_i <= 1; dy_i = dy_i + 1) {
        for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
            if (dx_i == 0 && dy_i == 0) {
                continue;
            }
            let step_vec = select(
                vec2<f32>(f32(dx_i), f32(dy_i)),
                vec2<f32>(f32(dy_i), f32(-dx_i)),
                u_neg_z,
            );
            let step_len = length(step_vec);
            let align = dot(step_vec, out_xz) / step_len;
            if (align > 0.25) {
                let nb_bed = exact_bed_at(ix + dx_i, iy + dy_i, w, h);
                max_down_tan = max(max_down_tan, (bed_y - nb_bed) / (dx * step_len));
            }
        }
    }
    if (max_down_tan < min_slope * 0.75) {
        return;
    }

    let up_step = select(
        vec2<f32>(-out_xz.x, -out_xz.y),
        vec2<f32>(out_xz.y, -out_xz.x),
        u_neg_z,
    );
    let ux = ix + i32(round(up_step.x));
    let uy = iy + i32(round(up_step.y));
    let up_grad = exact_grad_world(ux, uy, w, h, dx, u_neg_z);
    let up_grad_mag = length(up_grad);

    let wx = select(
        u.domain_water.x + (f32(ix) + 0.5) * dx,
        u.domain_water.x + (f32(iy) + 0.5) * dx,
        u_neg_z,
    );
    let wz = select(
        u.domain_water.y + (f32(iy) + 0.5) * dx,
        u.domain_water.y + (f32(w) - 0.5 - f32(ix)) * dx,
        u_neg_z,
    );
    let bed_up = exact_sample_bed_bilinear(wx - out_xz.x * dx, wz - out_xz.y * dx, w, h, dx, u_neg_z);
    let uphill_one_sided_tan = (bed_up - bed_y) / dx;
    let is_convex = up_grad_mag < 0.65 * grad_mag
        && (up_grad_mag < min_slope || uphill_one_sided_tan < 0.65 * max_down_tan);
    if (!is_convex) {
        return;
    }

    let v_crit = sqrt(g * depth);
    let v_swe = select(
        vec2<f32>(st.x, st.y),
        vec2<f32>(st.y, -st.x),
        u_neg_z,
    ) * vel_scale;
    let v_swe_out = dot(v_swe, out_xz);
    let v_n = max(v_swe_out, v_crit);
    let v_tan = v_swe - out_xz * v_swe_out;
    let v_xz = v_tan * 0.85 + out_xz * v_n;
    let up_slope_y = clamp((bed_y - bed_up) / dx, -0.45, 0.0);
    let vy0 = clamp(up_slope_y * v_n - 0.10 * v_crit, -4.5, -0.02);

    let q_flux = depth * length(v_xz);
    if (q_flux < min_flux) {
        return;
    }

    let lip_y = bed_y + 0.5 * depth;
    var impact_tau = 4.0;
    var prev_t = 0.0;
    var prev_clear = lip_y - max(bed_y, water_y);
    var hit_rock = false;
    var hit_bed = water_y;
    for (var s = 1u; s <= 100u; s = s + 1u) {
        let t = f32(s) * 0.04;
        let px = wx + v_xz.x * t;
        let pz = wz + v_xz.y * t;
        let py = lip_y + vy0 * t - 0.5 * g * t * t;
        let horiz_dist = length(vec2<f32>(px - wx, pz - wz));
        var surface_y = water_y;
        if (t >= 0.08 || horiz_dist >= 0.35 * dx) {
            surface_y = max(exact_sample_bed_bilinear(px, pz, w, h, dx, u_neg_z), water_y);
        }
        let clear = py - surface_y;
        if (clear <= 0.0) {
            let frac = select(0.0, clamp(prev_clear / max(prev_clear - clear, 1e-5), 0.0, 1.0), prev_clear > 0.0);
            impact_tau = prev_t + frac * 0.04;
            let hx = wx + v_xz.x * impact_tau;
            let hz = wz + v_xz.y * impact_tau;
            hit_bed = exact_sample_bed_bilinear(hx, hz, w, h, dx, u_neg_z);
            hit_rock = hit_bed > water_y + 0.15;
            break;
        }
        prev_t = t;
        prev_clear = clear;
    }

    let seg_width = dx / max(max(abs(out_xz.x), abs(out_xz.y)), 0.5);
    emit_lip_segment(GpuLipSegment(
        vec4<f32>(wx, lip_y, wz, q_flux),
        vec4<f32>(v_xz.x, vy0, v_xz.y, impact_tau),
        vec4<f32>(out_xz.x, out_xz.y, seg_width, depth),
    ));

    if (u.physics.w >= 1.5 && hit_rock && (hit_bed - water_y) > max(min_drop, 1.5)) {
        let imp_x = wx + v_xz.x * impact_tau;
        let imp_z = wz + v_xz.y * impact_tau;
        let flow_tan = v_xz / max(length(v_xz), 1e-5);
        let local_grad = exact_sample_bed_grad_world(imp_x, imp_z, w, h, dx, u_neg_z);
        let local_slope_tan = length(local_grad);
        let local_down_tan = -dot(local_grad, flow_tan);

        let look_max = min(4.5 * dx, 2.5);
        var max_ahead_tan = 0.0;
        var max_ahead_drop = 0.0;
        var shoulder_found = false;
        var shoulder_x = imp_x;
        var shoulder_z = imp_z;
        var shoulder_bed = hit_bed;
        for (var k = 1u; k <= 5u; k = k + 1u) {
            let dk = f32(k) * 0.2 * look_max;
            let ax = imp_x + flow_tan.x * dk;
            let az = imp_z + flow_tan.y * dk;
            let abed = exact_sample_bed_bilinear(ax, az, w, h, dx, u_neg_z);
            let drop_k = hit_bed - abed;
            let tan_k = drop_k / max(dk, 1e-4);
            max_ahead_tan = max(max_ahead_tan, tan_k);
            max_ahead_drop = max(max_ahead_drop, drop_k);
            if (!shoulder_found && (tan_k > 1.11 || drop_k > 0.35 * dx)) {
                shoulder_found = true;
                shoulder_x = ax;
                shoulder_z = az;
                shoulder_bed = abed;
            }
        }

        let steep_slope = max(max(local_down_tan, local_slope_tan), max_ahead_tan) > 1.11;
        let deep_drop = max_ahead_drop > 1.5;
        let active_drop = max_ahead_drop > 0.35 * dx;
        if (active_drop && (steep_slope || deep_drop)) {
            let use_imp = local_down_tan > 1.11;
            let base_x = select(shoulder_x, imp_x, use_imp);
            let base_z = select(shoulder_z, imp_z, use_imp);
            let base_bed = select(shoulder_bed, hit_bed, use_imp);
            let grad_edge = exact_sample_bed_grad_world(base_x, base_z, w, h, dx, u_neg_z);
            let eff_tan = max(local_down_tan, max_ahead_tan);
            let kin = compute_ledge_relaunch_kinematics(
                v_xz,
                vy0,
                impact_tau,
                g,
                q_flux,
                grad_edge,
                flow_tan,
                eff_tan,
            );
            let launch_x = base_x + kin.out_xz.x * (0.35 * dx);
            let launch_z = base_z + kin.out_xz.y * (0.35 * dx);
            let launch_bed = min(exact_sample_bed_bilinear(launch_x, launch_z, w, h, dx, u_neg_z), base_bed);
            let lip_y_1 = max(launch_bed, water_y + 0.1) + 0.5 * kin.depth_1;
            if (lip_y_1 > water_y + 0.5) {
                var tau1 = 4.0;
                var prev_t1 = 0.0;
                var prev_clear1 = lip_y_1 - max(launch_bed, water_y);
                for (var s1 = 1u; s1 <= 100u; s1 = s1 + 1u) {
                    let t1 = f32(s1) * 0.04;
                    let px1 = launch_x + kin.v_relaunch.x * t1;
                    let pz1 = launch_z + kin.v_relaunch.z * t1;
                    let py1 = lip_y_1 + kin.v_relaunch.y * t1 - 0.5 * g * t1 * t1;
                    let hdist1 = length(vec2<f32>(px1 - launch_x, pz1 - launch_z));
                    var surf1 = water_y;
                    if (t1 >= 0.08 || hdist1 >= 0.45 * dx) {
                        surf1 = max(exact_sample_bed_bilinear(px1, pz1, w, h, dx, u_neg_z), water_y);
                    }
                    let clear1 = py1 - surf1;
                    if (clear1 <= 0.0) {
                        let frac1 = select(0.0, clamp(prev_clear1 / max(prev_clear1 - clear1, 1e-5), 0.0, 1.0), prev_clear1 > 0.0);
                        tau1 = prev_t1 + frac1 * 0.04;
                        break;
                    }
                    prev_t1 = t1;
                    prev_clear1 = clear1;
                }
                if (tau1 > 0.02) {
                    emit_lip_segment(GpuLipSegment(
                        vec4<f32>(launch_x, lip_y_1, launch_z, kin.q_flux_1),
                        vec4<f32>(kin.v_relaunch.x, kin.v_relaunch.y, kin.v_relaunch.z, tau1),
                        vec4<f32>(kin.out_xz.x, kin.out_xz.y, seg_width, kin.depth_1),
                    ));
                }
            }
        }
    }
}
"#;

const LIP_EXTRACT_FLUX_ENTRY_WGSL: &str = r#"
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

@group(1) @binding(0) var<storage, read> flux_cells: array<GpuFluxCell>;

fn flux_bed_at(ix: i32, iz: i32, w: u32, h: u32) -> f32 {
    let ic = idx_clamped(ix, iz, w, h);
    let safe_ic = min(ic, max(arrayLength(&flux_cells), 1u) - 1u);
    return flux_cells[safe_ic].terrain_height;
}

fn flux_grad(ix: i32, iz: i32, w: u32, h: u32, dx: f32) -> vec2<f32> {
    let bl = flux_bed_at(ix - 1, iz, w, h);
    let br = flux_bed_at(ix + 1, iz, w, h);
    let bt = flux_bed_at(ix, iz - 1, w, h);
    let bb = flux_bed_at(ix, iz + 1, w, h);
    let inv_2dx = 0.5 / dx;
    return vec2<f32>((br - bl) * inv_2dx, (bb - bt) * inv_2dx);
}

fn flux_sample_bed_bilinear(wx: f32, wz: f32, w: u32, h: u32, dx: f32) -> f32 {
    let fx = (wx - u.domain_water.x) / dx - 0.5;
    let fz = (wz - u.domain_water.y) / dx - 0.5;
    let x0 = i32(floor(fx));
    let z0 = i32(floor(fz));
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let tz = clamp(fz - f32(z0), 0.0, 1.0);
    let b00 = flux_bed_at(x0, z0, w, h);
    let b10 = flux_bed_at(x0 + 1, z0, w, h);
    let b01 = flux_bed_at(x0, z0 + 1, w, h);
    let b11 = flux_bed_at(x0 + 1, z0 + 1, w, h);
    return mix(mix(b00, b10, tx), mix(b01, b11, tx), tz);
}

fn flux_sample_bed_grad_world(wx: f32, wz: f32, w: u32, h: u32, dx: f32) -> vec2<f32> {
    let eps = 0.5 * dx;
    let bl = flux_sample_bed_bilinear(wx - eps, wz, w, h, dx);
    let br = flux_sample_bed_bilinear(wx + eps, wz, w, h, dx);
    let bt = flux_sample_bed_bilinear(wx, wz - eps, w, h, dx);
    let bb = flux_sample_bed_bilinear(wx, wz + eps, w, h, dx);
    return vec2<f32>((br - bl) / dx, (bb - bt) / dx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_extract_lips_flux_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_flags.x;
    let h = u.dims_flags.y;
    if (w < 3u || h < 3u || gid.x == 0u || gid.y == 0u || gid.x >= w - 1u || gid.y >= h - 1u) {
        return;
    }
    let ix = i32(gid.x);
    let iz = i32(gid.y);
    let ic = gid.y * w + gid.x;
    if (ic >= arrayLength(&flux_cells)) {
        return;
    }

    let cell = flux_cells[ic];
    if (cell.obstacle_mask >= 0.5) {
        return;
    }

    let dx = max(u.domain_water.z, 1e-4);
    let water_y = u.domain_water.w;
    let min_depth = u.thresholds.x;
    let min_slope = u.thresholds.y;
    let min_flux = u.thresholds.z;
    let min_drop = u.thresholds.w;
    let g = max(u.physics.x, 0.1);

    let depth = cell.water_depth;
    let bed_y = cell.terrain_height;
    if (depth < min_depth || bed_y < water_y + min_drop) {
        return;
    }

    let grad = flux_grad(ix, iz, w, h, dx);
    let grad_mag = length(grad);
    if (grad_mag < min_slope) {
        return;
    }
    let out_xz = -grad / grad_mag;

    var max_down_tan = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dx_i = -1; dx_i <= 1; dx_i = dx_i + 1) {
            if (dx_i == 0 && dz == 0) {
                continue;
            }
            let step_len = sqrt(f32(dx_i * dx_i + dz * dz));
            let align = (f32(dx_i) * out_xz.x + f32(dz) * out_xz.y) / step_len;
            if (align > 0.25) {
                let nb_bed = flux_bed_at(ix + dx_i, iz + dz, w, h);
                max_down_tan = max(max_down_tan, (bed_y - nb_bed) / (dx * step_len));
            }
        }
    }
    if (max_down_tan < min_slope * 0.75) {
        return;
    }

    let ux = ix - i32(round(out_xz.x));
    let uz = iz - i32(round(out_xz.y));
    let up_grad = flux_grad(ux, uz, w, h, dx);
    let up_grad_mag = length(up_grad);

    let wx = u.domain_water.x + (f32(ix) + 0.5) * dx;
    let wz = u.domain_water.y + (f32(iz) + 0.5) * dx;
    let bed_up = flux_sample_bed_bilinear(wx - out_xz.x * dx, wz - out_xz.y * dx, w, h, dx);
    let uphill_one_sided_tan = (bed_up - bed_y) / dx;
    let is_convex = up_grad_mag < 0.65 * grad_mag
        && (up_grad_mag < min_slope || uphill_one_sided_tan < 0.65 * max_down_tan);
    if (!is_convex) {
        return;
    }

    let v_crit = sqrt(g * depth);
    let v_swe = vec2<f32>(cell.vel_x, cell.vel_z);
    let v_swe_out = dot(v_swe, out_xz);
    let v_n = max(v_swe_out, v_crit);
    let v_tan = v_swe - out_xz * v_swe_out;
    let v_xz = v_tan * 0.85 + out_xz * v_n;
    let up_slope_y = clamp((bed_y - bed_up) / dx, -0.45, 0.0);
    let vy0 = clamp(up_slope_y * v_n - 0.10 * v_crit, -4.5, -0.02);

    let q_flux = depth * length(v_xz);
    if (q_flux < min_flux) {
        return;
    }

    let lip_y = bed_y + 0.5 * depth;
    var impact_tau = 4.0;
    var prev_t = 0.0;
    var prev_clear = lip_y - max(bed_y, water_y);
    var hit_rock = false;
    var hit_bed = water_y;
    for (var s = 1u; s <= 100u; s = s + 1u) {
        let t = f32(s) * 0.04;
        let px = wx + v_xz.x * t;
        let pz = wz + v_xz.y * t;
        let py = lip_y + vy0 * t - 0.5 * g * t * t;
        let horiz_dist = length(vec2<f32>(px - wx, pz - wz));
        var surface_y = water_y;
        if (t >= 0.08 || horiz_dist >= 0.35 * dx) {
            surface_y = max(flux_sample_bed_bilinear(px, pz, w, h, dx), water_y);
        }
        let clear = py - surface_y;
        if (clear <= 0.0) {
            let frac = select(0.0, clamp(prev_clear / max(prev_clear - clear, 1e-5), 0.0, 1.0), prev_clear > 0.0);
            impact_tau = prev_t + frac * 0.04;
            let hx = wx + v_xz.x * impact_tau;
            let hz = wz + v_xz.y * impact_tau;
            hit_bed = flux_sample_bed_bilinear(hx, hz, w, h, dx);
            hit_rock = hit_bed > water_y + 0.15;
            break;
        }
        prev_t = t;
        prev_clear = clear;
    }

    let seg_width = dx / max(max(abs(out_xz.x), abs(out_xz.y)), 0.5);
    emit_lip_segment(GpuLipSegment(
        vec4<f32>(wx, lip_y, wz, q_flux),
        vec4<f32>(v_xz.x, vy0, v_xz.y, impact_tau),
        vec4<f32>(out_xz.x, out_xz.y, seg_width, depth),
    ));

    if (u.physics.w >= 1.5 && hit_rock && (hit_bed - water_y) > max(min_drop, 1.5)) {
        let imp_x = wx + v_xz.x * impact_tau;
        let imp_z = wz + v_xz.y * impact_tau;
        let flow_tan = v_xz / max(length(v_xz), 1e-5);
        let local_grad = flux_sample_bed_grad_world(imp_x, imp_z, w, h, dx);
        let local_slope_tan = length(local_grad);
        let local_down_tan = -dot(local_grad, flow_tan);

        let look_max = min(4.5 * dx, 2.5);
        var max_ahead_tan = 0.0;
        var max_ahead_drop = 0.0;
        var shoulder_found = false;
        var shoulder_x = imp_x;
        var shoulder_z = imp_z;
        var shoulder_bed = hit_bed;
        for (var k = 1u; k <= 5u; k = k + 1u) {
            let dk = f32(k) * 0.2 * look_max;
            let ax = imp_x + flow_tan.x * dk;
            let az = imp_z + flow_tan.y * dk;
            let abed = flux_sample_bed_bilinear(ax, az, w, h, dx);
            let drop_k = hit_bed - abed;
            let tan_k = drop_k / max(dk, 1e-4);
            max_ahead_tan = max(max_ahead_tan, tan_k);
            max_ahead_drop = max(max_ahead_drop, drop_k);
            if (!shoulder_found && (tan_k > 1.11 || drop_k > 0.35 * dx)) {
                shoulder_found = true;
                shoulder_x = ax;
                shoulder_z = az;
                shoulder_bed = abed;
            }
        }

        let steep_slope = max(max(local_down_tan, local_slope_tan), max_ahead_tan) > 1.11;
        let deep_drop = max_ahead_drop > 1.5;
        let active_drop = max_ahead_drop > 0.35 * dx;
        if (active_drop && (steep_slope || deep_drop)) {
            let use_imp = local_down_tan > 1.11;
            let base_x = select(shoulder_x, imp_x, use_imp);
            let base_z = select(shoulder_z, imp_z, use_imp);
            let base_bed = select(shoulder_bed, hit_bed, use_imp);
            let grad_edge = flux_sample_bed_grad_world(base_x, base_z, w, h, dx);
            let eff_tan = max(local_down_tan, max_ahead_tan);
            let kin = compute_ledge_relaunch_kinematics(
                v_xz,
                vy0,
                impact_tau,
                g,
                q_flux,
                grad_edge,
                flow_tan,
                eff_tan,
            );
            let launch_x = base_x + kin.out_xz.x * (0.35 * dx);
            let launch_z = base_z + kin.out_xz.y * (0.35 * dx);
            let launch_bed = min(flux_sample_bed_bilinear(launch_x, launch_z, w, h, dx), base_bed);
            let lip_y_1 = max(launch_bed, water_y + 0.1) + 0.5 * kin.depth_1;
            if (lip_y_1 > water_y + 0.5) {
                var tau1 = 4.0;
                var prev_t1 = 0.0;
                var prev_clear1 = lip_y_1 - max(launch_bed, water_y);
                for (var s1 = 1u; s1 <= 100u; s1 = s1 + 1u) {
                    let t1 = f32(s1) * 0.04;
                    let px1 = launch_x + kin.v_relaunch.x * t1;
                    let pz1 = launch_z + kin.v_relaunch.z * t1;
                    let py1 = lip_y_1 + kin.v_relaunch.y * t1 - 0.5 * g * t1 * t1;
                    let hdist1 = length(vec2<f32>(px1 - launch_x, pz1 - launch_z));
                    var surf1 = water_y;
                    if (t1 >= 0.08 || hdist1 >= 0.45 * dx) {
                        surf1 = max(flux_sample_bed_bilinear(px1, pz1, w, h, dx), water_y);
                    }
                    let clear1 = py1 - surf1;
                    if (clear1 <= 0.0) {
                        let frac1 = select(0.0, clamp(prev_clear1 / max(prev_clear1 - clear1, 1e-5), 0.0, 1.0), prev_clear1 > 0.0);
                        tau1 = prev_t1 + frac1 * 0.04;
                        break;
                    }
                    prev_t1 = t1;
                    prev_clear1 = clear1;
                }
                if (tau1 > 0.02) {
                    emit_lip_segment(GpuLipSegment(
                        vec4<f32>(launch_x, lip_y_1, launch_z, kin.q_flux_1),
                        vec4<f32>(kin.v_relaunch.x, kin.v_relaunch.y, kin.v_relaunch.z, tau1),
                        vec4<f32>(kin.out_xz.x, kin.out_xz.y, seg_width, kin.depth_1),
                    ));
                }
            }
        }
    }
}
"#;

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

/// Live `wgpu 30` GPU compute cliff-lip outflow extractor producing [`GpuLipSegment`] buffers.
#[derive(Debug)]
pub struct FluidLipExtractorGpu {
    config: FluidLipExtractorConfig,
    uniform_buf: wgpu::Buffer,
    segments_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    count_clear_buf: wgpu::Buffer,
    out_bg: wgpu::BindGroup,
    exact_bgl: wgpu::BindGroupLayout,
    flux_bgl: wgpu::BindGroupLayout,
    exact_pipeline: wgpu::ComputePipeline,
    flux_pipeline: wgpu::ComputePipeline,
    bound_exact_bg: Option<wgpu::BindGroup>,
    bound_flux_bg: Option<wgpu::BindGroup>,
    segment_count_hint: u32,
    max_hops: u32,
}

impl FluidLipExtractorGpu {
    /// Allocate storage buffers and compile `cs_extract_lips_exact` + `cs_extract_lips_flux_cells`.
    #[must_use]
    pub fn new(device: &wgpu::Device, config: FluidLipExtractorConfig) -> Self {
        let max_segs = config.max_segments.max(1);
        let max_hops = 2_u32;
        let init_u = LipExtractorUniforms::from_config(&config, 0.0, 1.0, false, max_hops);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_lip_extractor_uniforms"),
            contents: bytemuck::bytes_of(&init_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let zero_segs = vec![GpuLipSegment::zeroed(); max_segs as usize];
        let segments_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_lip_segments"),
            contents: bytemuck::cast_slice(&zero_segs),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });

        let zero_count = [0_u32; 4];
        let count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_lip_segment_count"),
            contents: bytemuck::cast_slice(&zero_count),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let count_clear_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_lip_segment_count_clear"),
            contents: bytemuck::cast_slice(&zero_count),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        let out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_lip_out_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, false),
                bgl_storage(2, false),
            ],
        });
        let exact_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_lip_exact_bgl"),
            entries: &[bgl_storage(0, true), bgl_storage(1, true)],
        });
        let flux_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_lip_flux_bgl"),
            entries: &[bgl_storage(0, true)],
        });

        let out_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_lip_out_bg"),
            layout: &out_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: segments_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: count_buf.as_entire_binding(),
                },
            ],
        });

        let exact_src = format!("{LIP_EXTRACT_COMMON_WGSL}\n{LIP_EXTRACT_EXACT_ENTRY_WGSL}");
        let exact_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_lip_exact_wgsl"),
            source: wgpu::ShaderSource::Wgsl(exact_src.into()),
        });
        let exact_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_lip_exact_pl"),
            bind_group_layouts: &[Some(&out_bgl), Some(&exact_bgl)],
            immediate_size: 0,
        });
        let no_wg_zero = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let exact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_extract_lips_exact"),
            layout: Some(&exact_pl),
            module: &exact_sm,
            entry_point: Some("cs_extract_lips_exact"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });

        let flux_src = format!("{LIP_EXTRACT_COMMON_WGSL}\n{LIP_EXTRACT_FLUX_ENTRY_WGSL}");
        let flux_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_lip_flux_wgsl"),
            source: wgpu::ShaderSource::Wgsl(flux_src.into()),
        });
        let flux_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_lip_flux_pl"),
            bind_group_layouts: &[Some(&out_bgl), Some(&flux_bgl)],
            immediate_size: 0,
        });
        let flux_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_extract_lips_flux_cells"),
            layout: Some(&flux_pl),
            module: &flux_sm,
            entry_point: Some("cs_extract_lips_flux_cells"),
            compilation_options: no_wg_zero,
            cache: None,
        });

        Self {
            config: FluidLipExtractorConfig {
                max_segments: max_segs,
                ..config
            },
            uniform_buf,
            segments_buf,
            count_buf,
            count_clear_buf,
            out_bg,
            exact_bgl,
            flux_bgl,
            exact_pipeline,
            flux_pipeline,
            bound_exact_bg: None,
            bound_flux_bg: None,
            segment_count_hint: 0,
            max_hops,
        }
    }

    /// Total GPU buffer memory currently allocated by this extractor in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        (self.uniform_buf.size()
            + self.segments_buf.size()
            + self.count_buf.size()
            + self.count_clear_buf.size()) as usize
    }

    /// Maximum waterfall nappe hop count (`1` = primary lip only, `2` = primary + rock-ledge relaunch).
    #[inline]
    #[must_use]
    pub const fn max_hops(&self) -> u32 {
        self.max_hops
    }

    /// Builder-style override for maximum nappe hop count (clamped to `1..=2`, default `2`).
    #[inline]
    #[must_use]
    pub fn with_max_hops(mut self, max_hops: u32) -> Self {
        self.max_hops = max_hops.clamp(1, 2);
        self
    }

    /// Update maximum nappe hop count (clamped to `1..=2`, default `2`).
    #[inline]
    pub fn set_max_hops(&mut self, max_hops: u32) {
        self.max_hops = max_hops.clamp(1, 2);
    }

    /// Active extractor configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidLipExtractorConfig {
        &self.config
    }

    /// Update extractor parameters (reserving buffer capacity up to initial `max_segments`).
    pub fn set_config(&mut self, config: FluidLipExtractorConfig) {
        let cap = (self.segments_buf.size() / LIP_SEGMENT_STRIDE_BYTES as u64) as u32;
        self.config = FluidLipExtractorConfig {
            max_segments: config.max_segments.clamp(1, cap.max(1)),
            ..config
        };
    }

    /// GPU storage buffer holding `array<GpuLipSegment>` (up to `max_segments`).
    #[inline]
    #[must_use]
    pub fn segments_buffer(&self) -> &wgpu::Buffer {
        &self.segments_buf
    }

    /// GPU atomic counter buffer whose leading `u32` stores the active segment count.
    #[inline]
    #[must_use]
    pub fn segment_count_buffer(&self) -> &wgpu::Buffer {
        &self.count_buf
    }

    /// Last CPU-observed lip segment count (updated on `upload_segments` and readback calls).
    #[inline]
    #[must_use]
    pub const fn segment_count_cpu_hint(&self) -> u32 {
        self.segment_count_hint
    }

    /// Convenience CPU upload path populating `segments_buffer` and `segment_count_buffer`.
    pub fn upload_segments(&mut self, queue: &wgpu::Queue, segments: &[GpuLipSegment]) {
        let cap = (self.segments_buf.size() / LIP_SEGMENT_STRIDE_BYTES as u64) as usize;
        let count = segments.len().min(self.config.max_segments as usize).min(cap);
        if count > 0 {
            queue.write_buffer(&self.segments_buf, 0, bytemuck::cast_slice(&segments[..count]));
        }
        let header = [count as u32, count as u32, 0, 0];
        queue.write_buffer(&self.count_buf, 0, bytemuck::cast_slice(&header));
        self.segment_count_hint = count as u32;
    }

    /// Pre-bind `FluidFluxExactGpu` `velocity_state_buffer()` and `ground_buffer()` for zero-device
    /// per-frame dispatches via [`Self::extract_bound_exact`].
    pub fn bind_exact_buffers(
        &mut self,
        device: &wgpu::Device,
        state_buf: &wgpu::Buffer,
        bed_h_buf: &wgpu::Buffer,
    ) {
        self.bound_exact_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_lip_exact_bg"),
            layout: &self.exact_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bed_h_buf.as_entire_binding(),
                },
            ],
        }));
    }

    /// Dispatch extraction against buffers previously bound via [`Self::bind_exact_buffers`].
    pub fn extract_bound_exact(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        top_y_m: f32,
        vel_scale_mps: f32,
        u_along_neg_z: bool,
    ) {
        let Some(exact_bg) = &self.bound_exact_bg else {
            return;
        };
        let u = LipExtractorUniforms::from_config(
            &self.config,
            top_y_m,
            vel_scale_mps,
            u_along_neg_z,
            self.max_hops,
        );
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        encoder.clear_buffer(&self.segments_buf, 0, None);
        encoder.copy_buffer_to_buffer(&self.count_clear_buf, 0, &self.count_buf, 0, 16);

        let wg_x = self.config.grid_w.max(1).div_ceil(LIP_WORKGROUP_DIM);
        let wg_y = self.config.grid_h.max(1).div_ceil(LIP_WORKGROUP_DIM);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_lip_extract_exact_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.exact_pipeline);
        pass.set_bind_group(0, &self.out_bg, &[]);
        pass.set_bind_group(1, exact_bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Bind `state_buf` (`vec4<f32> = (u, v, h_cm, foam)`) and `bed_h_buf` (`ground_cm`, downward
    /// cm from `top_y_m`) from `FluidFluxExactGpu` and encode one GPU lip extraction pass.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_from_exact_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        state_buf: &wgpu::Buffer,
        bed_h_buf: &wgpu::Buffer,
        top_y_m: f32,
        vel_scale_mps: f32,
        u_along_neg_z: bool,
    ) {
        self.bind_exact_buffers(device, state_buf, bed_h_buf);
        self.extract_bound_exact(encoder, queue, top_y_m, vel_scale_mps, u_along_neg_z);
    }

    /// Convenience wrapper extracting directly from a live [`FluidFluxExactGpu`] solver.
    pub fn extract_from_exact_solver(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        solver: &FluidFluxExactGpu,
        u_along_neg_z: bool,
    ) {
        let cfg = solver.config();
        let top_y_m = cfg.capture_height_cm * 0.01;
        let dx_m = cfg.area_world_pixel_size * 0.01;
        let vel_scale_mps = dx_m / cfg.simulation_delta_time.max(1e-4);
        self.extract_from_exact_buffers(
            device,
            queue,
            encoder,
            solver.velocity_state_buffer(),
            solver.ground_buffer(),
            top_y_m,
            vel_scale_mps,
            u_along_neg_z,
        );
    }

    /// Pre-bind a [`GpuFluxCell`] storage buffer (`FluidFluxGpu::active_cells_buffer()`) for
    /// zero-device per-frame dispatches via [`Self::extract_bound_flux_cells`].
    pub fn bind_flux_cells_buffer(&mut self, device: &wgpu::Device, cells_buf: &wgpu::Buffer) {
        self.bound_flux_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_lip_flux_bg"),
            layout: &self.flux_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cells_buf.as_entire_binding(),
            }],
        }));
    }

    /// Dispatch extraction against a [`GpuFluxCell`] buffer bound via [`Self::bind_flux_cells_buffer`].
    pub fn extract_bound_flux_cells(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
    ) {
        let Some(flux_bg) = &self.bound_flux_bg else {
            return;
        };
        let u = LipExtractorUniforms::from_config(&self.config, 0.0, 1.0, false, self.max_hops);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        encoder.clear_buffer(&self.segments_buf, 0, None);
        encoder.copy_buffer_to_buffer(&self.count_clear_buf, 0, &self.count_buf, 0, 16);

        let wg_x = self.config.grid_w.max(1).div_ceil(LIP_WORKGROUP_DIM);
        let wg_y = self.config.grid_h.max(1).div_ceil(LIP_WORKGROUP_DIM);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fluid_lip_extract_flux_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.flux_pipeline);
        pass.set_bind_group(0, &self.out_bg, &[]);
        pass.set_bind_group(1, flux_bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Bind a [`GpuFluxCell`] storage buffer and encode one GPU lip extraction pass.
    pub fn extract_from_flux_cells_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cells_buf: &wgpu::Buffer,
    ) {
        self.bind_flux_cells_buffer(device, cells_buf);
        self.extract_bound_flux_cells(encoder, queue);
    }

    /// Read back the active lip segment count and update [`Self::segment_count_cpu_hint`].
    pub fn readback_segment_count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<u32, RenderHardwareError> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_lip_count_staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_lip_count_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.count_buf, 0, &staging, 0, 16);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, 16)?;
        let words: [u32; 4] = *bytemuck::from_bytes(&raw);
        let count = words[0].min(self.config.max_segments);
        self.segment_count_hint = count;
        Ok(count)
    }

    /// Read back all active GPU-extracted [`GpuLipSegment`]s and update [`Self::segment_count_cpu_hint`].
    pub fn readback_segments(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<GpuLipSegment>, RenderHardwareError> {
        let count = self.readback_segment_count(device, queue)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (count as usize) * LIP_SEGMENT_STRIDE_BYTES;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_lip_segments_staging"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fluid_lip_segments_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.segments_buf, 0, &staging, 0, byte_len as u64);
        queue.submit(Some(encoder.finish()));

        let raw = read_mapped_bytes(device, &staging, byte_len)?;
        Ok(bytemuck::cast_slice(&raw).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::WgpuRenderDevice;

    static METAL_GPU_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn make_cliff_flux_grid(
        w: u32,
        h: u32,
        _cell_size: f32,
        cliff_y: f32,
        water_level_y: f32,
        ledge_y: Option<(u32, u32, f32)>,
    ) -> Vec<GpuFluxCell> {
        let mut cells = vec![GpuFluxCell::default(); (w * h) as usize];
        let lip_x = w / 3;
        let chan_z0 = h / 4;
        let chan_z1 = (3 * h) / 4;
        for z in 0..h {
            for x in 0..w {
                let idx = (z * w + x) as usize;
                let mut bed = if x <= lip_x {
                    cliff_y
                } else if x <= lip_x + 4 {
                    // Steep 4-cell cliff wall dropping smoothly from cliff_y down to -2.0 m
                    let t = (x - lip_x) as f32 / 4.0;
                    cliff_y * (1.0 - t) - 2.0 * t
                } else {
                    -2.0
                };
                if let Some((lx0, lx1, ly)) = ledge_y {
                    if x >= lx0 && x <= lx1 {
                        bed = bed.max(ly);
                    }
                }
                let in_chan = z >= chan_z0 && z < chan_z1;
                let (depth, vx, vz) = if in_chan && x <= lip_x + 3 {
                    // Flowing river channel over shelf & brink (mid-cliff wall x > lip_x also wet to verify wall rejection)
                    (0.32, 3.2, 0.0)
                } else if x > lip_x + 4 {
                    // Flat lower plunge pool
                    ((water_level_y - bed).max(0.0), 0.15, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    vel_x: vx,
                    vel_z: vz,
                    ..GpuFluxCell::default()
                };
            }
        }
        cells
    }

    #[test]
    fn gpu_lip_segment_is_48_bytes_and_aligned() {
        assert_eq!(std::mem::size_of::<GpuLipSegment>(), 48);
        assert_eq!(std::mem::size_of::<LipExtractorUniforms>(), 64);
        let cfg = FluidLipExtractorConfig::default();
        assert!((cfg.min_depth_m - 0.015).abs() < 1e-6);
        assert!((cfg.min_slope_tan - 0.78).abs() < 1e-6);
        assert!((cfg.min_flux_q - 0.015).abs() < 1e-6);
        assert_eq!(cfg.max_segments, 1024);
        assert!((cfg.gravity - 9.81).abs() < 1e-6);
        assert!((cfg.min_drop_m - 1.5).abs() < 1e-6);
    }

    #[test]
    fn cpu_lip_extractor_detects_brink_rejects_shelf_wall_pool_and_matches_parabola() {
        let w = 64_u32;
        let h = 48_u32;
        let cell_size = 0.5_f32;
        let cliff_y = 16.0_f32;
        let water_level_y = 0.0_f32;
        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: h,
            domain_origin_xz: [0.0, 0.0],
            cell_size_m: cell_size,
            water_level_y,
            ..FluidLipExtractorConfig::default()
        };

        let cells = make_cliff_flux_grid(w, h, cell_size, cliff_y, water_level_y, None);
        let lips = extract_lip_segments_cpu(&cells, &cfg);

        // Channel spans z in 12..36 -> 24 lip cells along x == lip_x.
        let expected_lip_x = (w / 3) as f32 + 0.5;
        let expected_lip_world_x = expected_lip_x * cell_size;
        assert_eq!(
            lips.len(),
            (h / 2) as usize,
            "expected exactly {} brink lip cells (flat shelf, mid-cliff wall, and pool must emit zero), got {}",
            h / 2,
            lips.len()
        );

        let tau_analytical = (2.0 * cliff_y / cfg.gravity).sqrt();
        for seg in &lips {
            let [lx, ly, lz, q] = seg.pos_q;
            let [vx, vy, vz, tau] = seg.vel_tau;
            let [ox, oz, seg_w, depth] = seg.outward_meta;
            assert!(
                (lx - expected_lip_world_x).abs() < 1e-4,
                "lip must sit on brink x={expected_lip_world_x}, got {lx}"
            );
            assert!((ly - (cliff_y + 0.5 * depth)).abs() < 1e-4);
            assert!(lz >= 12.0 * cell_size && lz <= 36.0 * cell_size);
            assert!((q - 0.32 * 3.2).abs() < 0.02, "expected q ~ 1.024, got {q}");
            assert!((ox - 1.0).abs() < 1e-3 && oz.abs() < 1e-3);
            assert!(vx > 2.5 && vz.abs() < 1e-3 && vy < 0.0);
            assert!((seg_w - cell_size).abs() < 1e-4);
            let rel_err = ((tau - tau_analytical) / tau_analytical).abs();
            assert!(
                rel_err < 0.05,
                "parabolic impact_tau ({tau:.4} s) must match sqrt(2H/g) ({tau_analytical:.4} s) within 5%, rel_err={rel_err:.4}"
            );
        }

        // Verify intermediate rock ledge shortens impact_tau cleanly!
        let cells_with_ledge =
            make_cliff_flux_grid(w, h, cell_size, cliff_y, water_level_y, Some((25, 36, 9.5)));
        let ledge_lips = extract_lip_segments_cpu(&cells_with_ledge, &cfg);
        assert_eq!(ledge_lips.len(), lips.len());
        let tau_ledge_expected = (2.0 * (cliff_y - 9.5) / cfg.gravity).sqrt();
        for seg in &ledge_lips {
            let tau = seg.vel_tau[3];
            assert!(
                tau < tau_analytical * 0.78 && ((tau - tau_ledge_expected) / tau_ledge_expected).abs() < 0.08,
                "rock ledge at y=9.5 m must shorten impact_tau from {tau_analytical:.3}s to ~{tau_ledge_expected:.3}s, got {tau:.3}s"
            );
        }
    }

    #[test]
    fn live_metal_lip_extractor_matches_cpu_and_under_half_ms() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute FluidLipExtractorGpu test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let w = 128_u32;
        let h = 128_u32;
        let cell_size = 0.5_f32;
        let cliff_y = 14.0_f32;
        let water_level_y = 0.0_f32;
        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: h,
            domain_origin_xz: [-16.0, -32.0],
            cell_size_m: cell_size,
            water_level_y,
            ..FluidLipExtractorConfig::default()
        };
        let cells = make_cliff_flux_grid(w, h, cell_size, cliff_y, water_level_y, None);
        let cpu_lips = extract_lip_segments_cpu(&cells, &cfg);
        assert_eq!(cpu_lips.len(), (h / 2) as usize);

        // 1) Test GPU extraction from GpuFluxCell buffer + measure dispatch latency.
        let cells_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_lip_flux_cells"),
            contents: bytemuck::cast_slice(&cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut extractor = FluidLipExtractorGpu::new(device, cfg);
        extractor.bind_flux_cells_buffer(device, &cells_buf);

        // Warmup dispatch
        {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_bound_flux_cells(&mut enc, queue);
            queue.submit(Some(enc.finish()));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("warmup poll");
        }

        let runs = 30_u32;
        let t0 = Instant::now();
        for _ in 0..runs {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_bound_flux_cells(&mut enc, queue);
            queue.submit(Some(enc.finish()));
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("Metal benchmark poll");
        let ms_per_dispatch = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(runs);

        let gpu_lips = extractor
            .readback_segments(device, queue)
            .expect("GPU lip readback must succeed");
        assert_eq!(extractor.segment_count_cpu_hint() as usize, gpu_lips.len());
        assert_eq!(gpu_lips.len(), cpu_lips.len());

        let cpu_flux_sum: f64 = cpu_lips.iter().map(|s| f64::from(s.pos_q[3])).sum();
        let gpu_flux_sum: f64 = gpu_lips.iter().map(|s| f64::from(s.pos_q[3])).sum();
        assert!(
            (cpu_flux_sum - gpu_flux_sum).abs() < 1e-2,
            "GPU total flux ({gpu_flux_sum:.4}) must match CPU ({cpu_flux_sum:.4})"
        );
        let mean_tau_gpu: f32 =
            gpu_lips.iter().map(|s| s.vel_tau[3]).sum::<f32>() / (gpu_lips.len() as f32);
        let tau_analytical = (2.0 * cliff_y / cfg.gravity).sqrt();
        assert!(
            ((mean_tau_gpu - tau_analytical) / tau_analytical).abs() < 0.05,
            "GPU impact_tau ({mean_tau_gpu:.4}) must match analytical ({tau_analytical:.4}) within 5%"
        );

        // 2) Test GPU extraction from FluidFluxExactGpu-format buffers (vec4<f32> = (u, v, h_cm, foam) + ground_cm).
        let top_y_m = 20.0_f32;
        let exact_state: Vec<[f32; 4]> = cells
            .iter()
            .map(|c| [c.vel_x, c.vel_z, c.water_depth * 100.0, 0.25])
            .collect();
        let exact_ground_cm: Vec<f32> = cells
            .iter()
            .map(|c| (top_y_m - c.terrain_height) * 100.0)
            .collect();
        let state_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_exact_state"),
            contents: bytemuck::cast_slice(&exact_state),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ground_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_exact_ground"),
            contents: bytemuck::cast_slice(&exact_ground_cm),
            usage: wgpu::BufferUsages::STORAGE,
        });
        {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_from_exact_buffers(
                device,
                queue,
                &mut enc,
                &state_buf,
                &ground_buf,
                top_y_m,
                1.0,
                false,
            );
            queue.submit(Some(enc.finish()));
        }
        let exact_gpu_lips = extractor
            .readback_segments(device, queue)
            .expect("exact GPU lip readback must succeed");
        assert_eq!(exact_gpu_lips.len(), cpu_lips.len());
        let exact_flux_sum: f64 = exact_gpu_lips.iter().map(|s| f64::from(s.pos_q[3])).sum();
        assert!((exact_flux_sum - cpu_flux_sum).abs() < 1e-2);

        // 3) Test GPU extraction from a live FluidFluxExactGpu solver (u_along_neg_z = true)
        //    and verify upload_segments convenience path + cpu hint.
        let mut exact_cfg = FluidFluxExactConfig::ue59_waterfall();
        exact_cfg.width = 64;
        exact_cfg.height = 32;
        exact_cfg.area_world_pixel_size = 50.0;
        exact_cfg.capture_height_cm = 1800.0;
        let mut exact_ground_solver = vec![0.0_f32; (exact_cfg.width * exact_cfg.height) as usize];
        let mut exact_state_solver = vec![[0.0_f32, 0.0, 0.0, 0.0]; exact_ground_solver.len()];
        for iy in 0..exact_cfg.height {
            for ix in 0..exact_cfg.width {
                let ic = (iy * exact_cfg.width + ix) as usize;
                let bed_m = if ix <= 20 {
                    15.0
                } else if ix <= 24 {
                    15.0 * (1.0 - (ix - 20) as f32 / 4.0)
                } else {
                    -2.0
                };
                exact_ground_solver[ic] = (exact_cfg.capture_height_cm * 0.01 - bed_m) * 100.0;
                if ix <= 22 && (8..24).contains(&iy) {
                    exact_state_solver[ic] = [1.2, 0.0, 30.0, 0.3];
                }
            }
        }
        let exact_solver = FluidFluxExactGpu::new(device, exact_cfg, &exact_ground_solver)
            .expect("FluidFluxExactGpu init");
        exact_solver.upload_velocity_state(queue, &exact_state_solver);
        let solver_lip_cfg = FluidLipExtractorConfig::from_exact_config(&exact_cfg, [0.0, 0.0], 0.0);
        let mut solver_extractor = FluidLipExtractorGpu::new(device, solver_lip_cfg);
        {
            let mut enc = device.create_command_encoder(&Default::default());
            solver_extractor.extract_from_exact_solver(device, queue, &mut enc, &exact_solver, true);
            queue.submit(Some(enc.finish()));
        }
        let neg_z_lips = solver_extractor
            .readback_segments(device, queue)
            .expect("exact_solver neg_z lip readback");
        assert_eq!(neg_z_lips.len(), 16);
        for seg in &neg_z_lips {
            assert!(
                seg.outward_meta[1] < -0.9 && seg.vel_tau[2] < -1.0,
                "u_along_neg_z=true lip normal & outflow vel must point along -Z, got {:?}",
                seg
            );
        }

        // 4) Verify upload_segments convenience path + cpu hint.
        extractor.upload_segments(queue, &cpu_lips[..8]);
        assert_eq!(extractor.segment_count_cpu_hint(), 8);
        let read_hint = extractor
            .readback_segment_count(device, queue)
            .expect("count readback");
        assert_eq!(read_hint, 8);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        assert!(
            ms_per_dispatch < 0.5,
            "128x128 Metal lip extraction must complete in < 0.5 ms, got {ms_per_dispatch:.4} ms"
        );
        println!(
            "FluidLipExtractorGpu 128x128 Metal: {ms_per_dispatch:.4} ms/dispatch | lips={}/{} | flux_sum={gpu_flux_sum:.2} m^2/s | tau={mean_tau_gpu:.3}s (analytical {tau_analytical:.3}s)",
            gpu_lips.len(),
            cpu_lips.len()
        );
    }

    #[test]
    fn live_metal_two_tier_stepped_cliff_relaunches_secondary_ledge_cascade() {
        let _gpu_guard = METAL_GPU_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter must execute multi-hop stepped-cliff test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let w = 96_u32;
        let h = 48_u32;
        let cell_size = 0.5_f32;
        let water_level_y = 0.0_f32;

        // 2-tier stepped cliff:
        // - Upper plateau (x <= 18): bed = 20.0 m, wet flowing channel (z in 16..32, vx = 3.2 m/s)
        // - Upper cliff face (19..=22): drops steeply from 20.0 m -> 11.0 m
        // - Protruding mid-ledge terrace (23..=29): 11.0 -> 10.0 m, ending in steep secondary drop (>48°)
        //   down to -2.0 m plunge pool across x = 30..=33!
        let mut cells = vec![GpuFluxCell::default(); (w * h) as usize];
        for z in 0..h {
            for x in 0..w {
                let idx = (z * w + x) as usize;
                let bed = if x <= 18 {
                    20.0
                } else if x <= 22 {
                    let t = (x - 18) as f32 / 4.0;
                    20.0 * (1.0 - t) + 11.0 * t
                } else if x <= 29 {
                    // Gently sloped protruding rock ledge terrace (11.0 -> 10.0 m)
                    let t = (x - 22) as f32 / 7.0;
                    11.0 * (1.0 - t) + 10.0 * t
                } else if x <= 33 {
                    // Steep secondary cliff drop (> 48 deg: 12.0 m over 2.0 m -> tan = 6.0 >> 1.11)
                    let t = (x - 29) as f32 / 4.0;
                    10.0 * (1.0 - t) - 2.0 * t
                } else {
                    -2.0
                };
                let in_chan = (16..32).contains(&z);
                let (depth, vx) = if in_chan && x <= 20 {
                    (0.36, 3.2)
                } else if x > 33 {
                    ((water_level_y - bed).max(0.0), 0.0)
                } else {
                    (0.0, 0.0)
                };
                cells[idx] = GpuFluxCell {
                    terrain_height: bed,
                    water_depth: depth,
                    vel_x: vx,
                    ..GpuFluxCell::default()
                };
            }
        }

        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: h,
            domain_origin_xz: [0.0, 0.0],
            cell_size_m: cell_size,
            water_level_y,
            ..FluidLipExtractorConfig::default()
        };
        let cpu_lips = extract_lip_segments_cpu(&cells, &cfg);

        let cells_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_two_tier_flux_cells"),
            contents: bytemuck::cast_slice(&cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut extractor = FluidLipExtractorGpu::new(device, cfg);
        assert!(extractor.allocated_vram_bytes() >= 48 * 1024);
        extractor.bind_flux_cells_buffer(device, &cells_buf);
        {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_bound_flux_cells(&mut enc, queue);
            queue.submit(Some(enc.finish()));
        }
        let gpu_lips = extractor
            .readback_segments(device, queue)
            .expect("2-tier GPU lip readback must succeed");

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");

        // Primary lips sit on upper plateau brink (~20 m); secondary relaunched lips sit on mid-ledge (~7..9.5 m).
        let primary_lips: Vec<&GpuLipSegment> =
            gpu_lips.iter().filter(|s| s.pos_q[1] > 15.0).collect();
        let secondary_lips: Vec<&GpuLipSegment> = gpu_lips
            .iter()
            .filter(|s| s.pos_q[1] > 4.0 && s.pos_q[1] <= 12.0)
            .collect();
        let expected_chan_count = 16_usize;
        assert_eq!(
            primary_lips.len(),
            expected_chan_count,
            "expected {expected_chan_count} upper cliff primary lips, got {}",
            primary_lips.len()
        );
        assert_eq!(
            secondary_lips.len(),
            expected_chan_count,
            "expected {expected_chan_count} mid-ledge relaunched secondary lips, got {}",
            secondary_lips.len()
        );
        assert_eq!(gpu_lips.len(), cpu_lips.len());

        // Verify discharge/mass conservation (`h_lip * v_lip * width`), energy restitution, and valid impact_tau.
        for s0 in &primary_lips {
            let z0 = s0.pos_q[2];
            let s1 = secondary_lips
                .iter()
                .min_by(|a, b| (a.pos_q[2] - z0).abs().total_cmp(&(b.pos_q[2] - z0).abs()))
                .expect("matching secondary lip");

            let q0_total = s0.outward_meta[3] * s0.vel_tau[0].hypot(s0.vel_tau[2]) * s0.outward_meta[2];
            let q1_total = s1.outward_meta[3] * s1.vel_tau[0].hypot(s1.vel_tau[2]) * s1.outward_meta[2];
            assert!(
                s1.pos_q[3] > 0.0 && (q1_total - q0_total).abs() < 1e-3,
                "secondary relaunched lip must conserve discharge h*v*w: q0={q0_total:.4}, q1={q1_total:.4}"
            );
            assert!(
                s1.vel_tau[3] > 0.15 && s1.vel_tau[3] < 3.5,
                "secondary lip impact_tau must be physically valid free-fall to plunge pool, got {}",
                s1.vel_tau[3]
            );
            assert!(
                s1.pos_q[0] > s0.pos_q[0] + 1.5 && s1.vel_tau[0] > 1.0 && s1.vel_tau[1] < 0.0,
                "secondary lip must launch downstream off ledge with outward+downward velocity: {:?}",
                s1
            );

            // Verify strict energy restitution (|v_relaunch| < |v_impact_0|)
            let v_imp_0_sq = s0.vel_tau[0].powi(2)
                + (s0.vel_tau[1] - cfg.gravity * s0.vel_tau[3]).powi(2)
                + s0.vel_tau[2].powi(2);
            let v_rel_1_sq =
                s1.vel_tau[0].powi(2) + s1.vel_tau[1].powi(2) + s1.vel_tau[2].powi(2);
            assert!(
                v_rel_1_sq < v_imp_0_sq,
                "energy restitution violated: v_relaunch^2 ({v_rel_1_sq:.2}) >= v_impact_0^2 ({v_imp_0_sq:.2})"
            );
        }

        // Also verify max_hops(1) cleanly disables secondary relaunch.
        extractor.set_max_hops(1);
        {
            let mut enc = device.create_command_encoder(&Default::default());
            extractor.extract_bound_flux_cells(&mut enc, queue);
            queue.submit(Some(enc.finish()));
        }
        let one_hop_lips = extractor
            .readback_segments(device, queue)
            .expect("1-hop readback");
        assert_eq!(one_hop_lips.len(), expected_chan_count);

        println!(
            "2-tier stepped cliff Metal: primary={} (y={:.1}m, tau={:.3}s) + secondary={} (y={:.1}m, tau={:.3}s) | vram={} KB",
            primary_lips.len(),
            primary_lips[0].pos_q[1],
            primary_lips[0].vel_tau[3],
            secondary_lips.len(),
            secondary_lips[0].pos_q[1],
            secondary_lips[0].vel_tau[3],
            extractor.allocated_vram_bytes() / 1024
        );
    }

    #[test]
    fn lip_extractor_cpu_parity_and_perf() {
        let w = 512_u32;
        let h = 512_u32;
        let cell_size = 0.5_f32;
        let cliff_y = 18.0_f32;
        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: h,
            domain_origin_xz: [-64.0, -64.0],
            cell_size_m: cell_size,
            water_level_y: 0.0,
            max_segments: 128,
            ..FluidLipExtractorConfig::default()
        };
        // Full 512x512 stepped-cliff river plateau (upper shelf, brink, rock ledge, plunge pool).
        let cells = make_cliff_flux_grid(w, h, cell_size, cliff_y, 0.0, Some((185, 220, 9.0)));

        let mut times = Vec::with_capacity(5);
        let mut lips = Vec::new();
        for run in 0..6 {
            let t0 = Instant::now();
            lips = extract_lip_segments_cpu(&cells, &cfg);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if run > 0 {
                times.push(ms);
            }
        }
        times.sort_by(f64::total_cmp);
        let flux_sum: f64 = lips.iter().map(|s| f64::from(s.pos_q[3])).sum();
        let tau_sum: f64 = lips.iter().map(|s| f64::from(s.vel_tau[3])).sum();
        eprintln!(
            "BENCH lip512={:.3}ms(min={:.3}) count={} flux={flux_sum:.4} tau={tau_sum:.4}",
            times[2], times[0], lips.len()
        );
        assert_eq!(lips.len(), 128);
        assert!((flux_sum - 131.0720).abs() < 1e-3, "flux drifted: {flux_sum}");
        assert!((tau_sum - 243.9779).abs() < 1e-3, "tau drifted: {tau_sum}");
    }

    #[test]
    fn capped_extraction_preserves_primary_hop_over_secondary_ledge() {
        let (w, h) = (64_u32, 48_u32);
        let cell_size = 0.5_f32;
        let cliff_y = 18.0_f32;
        let cells = make_cliff_flux_grid(w, h, cell_size, cliff_y, 0.0, Some((24, 30, 9.0)));
        let cfg = FluidLipExtractorConfig {
            grid_w: w,
            grid_h: h,
            domain_origin_xz: [0.0, 0.0],
            cell_size_m: cell_size,
            water_level_y: 0.0,
            max_segments: 1,
            ..FluidLipExtractorConfig::default()
        };
        let uncapped_cfg = FluidLipExtractorConfig {
            max_segments: 64,
            ..cfg
        };
        let uncapped = extract_lip_segments_cpu(&cells, &uncapped_cfg);
        assert!(
            uncapped.iter().any(|s| s.pos_q[1] > 15.0)
                && uncapped.iter().any(|s| s.pos_q[1] < 12.0),
            "fixture must emit both upper primary brink and lower secondary ledge"
        );
        let capped = extract_lip_segments_cpu(&cells, &cfg);
        assert_eq!(capped.len(), 1);
        assert!(
            capped[0].pos_q[1] > 15.0,
            "max_segments=1 must retain upper primary brink (y>15), got y={}",
            capped[0].pos_q[1]
        );
        assert_eq!(capped[0].pos_q, uncapped[0].pos_q);
    }
}
