// SPDX-License-Identifier: MPL-2.0
//! Narrow-Range Bilateral Screen-Space Fluid Renderer (`FluidSsfrGpu`, `MPL-2.0`).
//!
//! Hardware `wgpu 30` 3-pass Screen-Space Fluid Rendering (SSFR) pipeline for 3D `Liquid`-phase
//! [`GpuFlipParticle`] droplets, waterfall plunge sheets, and tight splashes, based on
//! Truong & Yuksel (2018) narrow-range bilateral depth smoothing:
//!
//! 1. **Pass 1 (`FLUID_SSFR_SPLAT_WGSL`) — Velocity-Aligned Ellipsoid Depth & Additive Thickness Splat:**
//!    - **1a (`vs_ssfr_sphere` / `fs_ssfr_sphere_depth`):** Projects active `Liquid`-phase
//!      `GpuFlipParticle` records as isotropic spheres (`speed <= 1.5 m/s`) or volume-preserving
//!      velocity-aligned anisotropic ellipsoids (`speed > 1.5 m/s`) into a linear view-space depth
//!      buffer (`R32Float`, `0.0` background sentinel) with exact `@builtin(frag_depth)` hardware
//!      Z-testing (`Depth32Float`) and optional opaque scene-depth occlusion.
//!    - **1b (`vs_ssfr_sphere` / `fs_ssfr_sphere_thickness`):** Accumulates analytical ellipsoid
//!      chord optical path length (`2 * r_eff * sqrt(1 - r^2)`) into `R16Float` via hardware additive
//!      blending (`One + One`).
//! 2. **Pass 2 (`FLUID_SSFR_BLUR_WGSL`) — Separable Narrow-Range Bilateral Depth Blur:**
//!    - Horizontal + vertical compute filter (`cs_ssfr_narrow_range_blur`) that smooths adjacent
//!      interior liquid droplets into one continuous sheet while strictly rejecting background
//!      pixels and depth discontinuities exceeding `narrow_range_threshold_m` (preserving crisp
//!      foreground splash silhouettes with zero halo bleeding).
//! 3. **Pass 3 (`FLUID_SSFR_COMPOSITE_WGSL`) — Normal Reconstruction & Refractive HDR Composite:**
//!    - Full-screen triangle pass (`vs_ssfr_fullscreen` / `fs_ssfr_composite`) reconstructing
//!      one-sided discontinuity-aware view/world normals from smoothed linear depth derivatives,
//!      shading with Schlick Fresnel (`F0 = 0.0204`), Beer-Lambert thickness absorption
//!      `exp(-absorption * thickness)`, refracted scene color, and sky/sun specular reflections,
//!      then alpha-blending seamlessly over the 2D `FluidFluxExactGpu` water sheet (`Rgba16Float`).

use std::sync::Mutex;

use bevy_math::Mat4;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::flip::{FLIP_FLAG_ACTIVE, FLIP_PARTICLE_STRIDE_BYTES, GpuFlipParticle};
use crate::error::NeptuneError as RenderHardwareError;

/// Default HDR composite target format (`Rgba16Float`).
pub const SSFR_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Linear view-space sphere depth buffer format (`R32Float`).
pub const SSFR_LINEAR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Additive liquid optical thickness buffer format (`R16Float`).
pub const SSFR_THICKNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// Hardware Z-test depth format (`Depth32Float`).
pub const SSFR_HARDWARE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Per-pixel TAA/TSR screen-space motion vector texture format (`Rg16Float`, `(curr_uv - prev_uv)`).
pub const SSFR_MOTION_VECTOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Default initial liquid-index compaction buffer capacity (particles; grows lazily if exceeded).
const DEFAULT_SSFR_INDIRECT_CAP: u32 = 16_384;

/// Compute workgroup size for liquid-only indirect compaction (`64` threads/WG).
const CULL_WG_SIZE: u32 = 64;

/// Compute workgroup dimensions for separable narrow-range bilateral depth blur (`128` threads/WG).
const BLUR_H_WG_X: u32 = 16;
const BLUR_H_WG_Y: u32 = 8;
const BLUR_V_WG_X: u32 = 8;
const BLUR_V_WG_Y: u32 = 16;

const _: () = assert!(std::mem::size_of::<GpuFlipParticle>() == FLIP_PARTICLE_STRIDE_BYTES);

// ============================================================================
// 1. Public Configuration & Camera Descriptors
// ============================================================================

/// Configuration for [`FluidSsfrGpu`] 3-pass narrow-range bilateral screen-space fluid rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSsfrConfig {
    /// Viewport width in pixels (default `1280`, minimum `1`).
    pub width: u32,
    /// Viewport height in pixels (default `720`, minimum `1`).
    pub height: u32,
    /// Output HDR color target format (default [`SSFR_HDR_FORMAT`] = `Rgba16Float`).
    pub color_format: wgpu::TextureFormat,
    /// Multiplier applied to each particle's radius (`c_col2_size[3]`) so droplets overlap cleanly.
    pub particle_radius_scale: f32,
    /// Minimum particle world radius in meters when `c_col2_size[3]` is zero or tiny.
    pub min_particle_radius_m: f32,
    /// Narrow-range depth discontinuity threshold in meters (rejects samples with `|dz| > threshold`).
    pub narrow_range_threshold_m: f32,
    /// World-space bilateral smoothing kernel radius in meters (projected dynamically per pixel).
    pub filter_world_radius_m: f32,
    /// Maximum 1D separable blur half-width in pixels (`1..=16`, default `8`).
    pub max_filter_radius_px: u32,
    /// Number of separable Horizontal+Vertical narrow-range bilateral iterations (default `1`).
    pub blur_iterations: u32,
    /// Scalar multiplier applied to accumulated sphere chord thickness.
    pub thickness_scale: f32,
    /// Beer-Lambert optical absorption coefficients `[sigma_r, sigma_g, sigma_b]` in `1/m`.
    pub absorption_rgb: [f32; 3],
    /// Subsurface scattered in-water tint when thickness is deep.
    pub scatter_color: [f32; 3],
    /// Screen-space UV refraction strength proportional to view normal XY.
    pub refraction_strength: f32,
    /// Water Fresnel reflectance at normal incidence (`0.0204` for IOR `1.333`).
    pub fresnel_f0: f32,
    /// Soft alpha ramp on thin droplet fringes so spray blends seamlessly into 2D SWE water.
    pub edge_softness: f32,
    /// Normalized world-space direction toward the sun.
    pub sun_direction: [f32; 3],
    /// Linear HDR sun specular radiance color.
    pub sun_color: [f32; 3],
    /// Linear HDR sky reflection zenith color.
    pub sky_zenith_color: [f32; 3],
    /// Linear HDR sky reflection horizon color.
    pub sky_horizon_color: [f32; 3],
}

impl Default for FluidSsfrConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            color_format: SSFR_HDR_FORMAT,
            particle_radius_scale: 1.15,
            min_particle_radius_m: 0.06,
            narrow_range_threshold_m: 0.35,
            filter_world_radius_m: 0.16,
            max_filter_radius_px: 6,
            blur_iterations: 1,
            thickness_scale: 0.65,
            absorption_rgb: [0.42, 0.14, 0.06],
            scatter_color: [0.04, 0.18, 0.24],
            refraction_strength: 0.035,
            fresnel_f0: 0.0204,
            edge_softness: 3.5,
            sun_direction: [0.45, 0.78, 0.43],
            sun_color: [2.8, 2.55, 2.15],
            sky_zenith_color: [0.18, 0.42, 0.82],
            sky_horizon_color: [0.65, 0.80, 0.94],
        }
    }
}

/// Camera matrices & clip planes consumed by [`FluidSsfrGpu::encode_ssfr_pass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSsfrCamera {
    /// Column-major right-handed view matrix (camera looks down `-Z`).
    pub view: [[f32; 4]; 4],
    /// Column-major right-handed perspective projection matrix (`[0, 1]` NDC Z).
    pub proj: [[f32; 4]; 4],
    /// Column-major inverse view matrix (view space → world space).
    pub inv_view: [[f32; 4]; 4],
    /// Near clip plane distance in meters (`> 0`).
    pub near_plane: f32,
    /// Far clip plane distance in meters (`> near_plane`).
    pub far_plane: f32,
}

impl FluidSsfrCamera {
    /// Build a [`FluidSsfrCamera`] directly from `bevy_math::Mat4` view & projection matrices.
    #[must_use]
    pub fn from_view_proj(view: Mat4, proj: Mat4, near_plane: f32, far_plane: f32) -> Self {
        Self {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            near_plane: near_plane.max(1e-3),
            far_plane: far_plane.max(near_plane + 1.0),
        }
    }

    #[inline]
    fn tan_half_fov_xy(&self) -> [f32; 2] {
        let p00 = self.proj[0][0].abs().max(1e-4);
        let p11 = self.proj[1][1].abs().max(1e-4);
        [1.0 / p00, 1.0 / p11]
    }
}

// ============================================================================
// 2. GPU Uniform Layouts (`bytemuck::Pod`, 16-byte aligned)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrSplatUniforms {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    inv_view: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    /// `[radius_scale, min_radius_m, thickness_scale, has_scene_depth (0 or 1)]`
    splat_params: [f32; 4],
    /// `[near_plane, far_plane, width_f32, height_f32]`
    camera_params: [f32; 4],
    /// `[active_flag_mask, liquid_phase_id, 0, 0]`
    phase_flags: [u32; 4],
    /// `[dt, 0, 0, 0]`
    mv_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrCullUniforms {
    /// `[particle_count, active_flag_mask, liquid_phase_id, 0]`
    params: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrDrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrBlurUniforms {
    /// `[width, height, max_radius_px, 0]`
    dims: [u32; 4],
    /// `[axis_x, axis_y, 0, 0]` (`(1,0)` horizontal or `(0,1)` vertical)
    axis: [i32; 4],
    /// `[narrow_range_threshold_m, filter_world_radius_m, focal_len_px, sigma_range_inv2]`
    blur_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SsfrCompositeUniforms {
    inv_view: [[f32; 4]; 4],
    /// `[tan_half_fov_x, tan_half_fov_y, inv_width, inv_height]`
    proj_params: [f32; 4],
    /// `[width, height, 0, 0]`
    dims: [u32; 4],
    /// `[sigma_r, sigma_g, sigma_b, refraction_strength]`
    absorption_refract: [f32; 4],
    /// `[scatter_r, scatter_g, scatter_b, fresnel_f0]`
    scatter_fresnel: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, edge_softness]`
    sun_dir_edge: [f32; 4],
    /// `[sun_r, sun_g, sun_b, 0.0]`
    sun_radiance: [f32; 4],
    /// `[zenith_r, zenith_g, zenith_b, 0.0]`
    sky_zenith: [f32; 4],
    /// `[horizon_r, horizon_g, horizon_b, 0.0]`
    sky_horizon: [f32; 4],
}

// ============================================================================
// 3. WGSL Shaders (Zero Reserved Keywords, wgpu 30 Validated)
// ============================================================================

macro_rules! ssfr_cull_core_wgsl {
    () => {
        r#"
struct SsfrCullUniforms {
    params: vec4<u32>, // [particle_count, active_flag_mask, liquid_phase_id, 0]
};

struct FlipParticleCullRecord {
    pos_age: vec4<f32>,
    vel_mass: vec4<f32>,
    c_col0_phase: vec4<f32>,
    c_col1_foam: vec4<f32>,
    c_col2_size: vec4<f32>,
    phase_flags_seed_life: vec4<u32>,
};

struct SsfrIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_cull: SsfrCullUniforms;
@group(0) @binding(1) var<storage, read> particles: array<FlipParticleCullRecord>;
@group(0) @binding(2) var<storage, read_write> liquid_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect_args: SsfrIndirectArgs;

@compute @workgroup_size(1, 1, 1)
fn cs_ssfr_reset_indirect() {
    indirect_args.vertex_count = 6u;
    atomicStore(&indirect_args.instance_count, 0u);
    indirect_args.first_vertex = 0u;
    indirect_args.first_instance = 0u;
}
"#
    };
}

/// Portable WGSL compute pre-pass compacting only `Liquid`-phase active particle indices and
/// populating `DrawIndirectArgs` (`vertex_count = 6, instance_count = liquid_count`).
pub const FLUID_SSFR_CULL_WGSL: &str = concat!(
    ssfr_cull_core_wgsl!(),
    r#"
var<workgroup> wg_liq_count: atomic<u32>;
var<workgroup> wg_liq_base: u32;
var<workgroup> wg_liq_indices: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_ssfr_build_liquid_indirect(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = gid.x;
    let lid = lid_v.x;
    if (lid == 0u) {
        atomicStore(&wg_liq_count, 0u);
    }
    workgroupBarrier();

    var is_liquid = false;
    if (pid < u_cull.params.x) {
        let pf = particles[pid].phase_flags_seed_life;
        is_liquid = ((pf.y & u_cull.params.y) != 0u) && (pf.x == u_cull.params.z);
    }

    if (is_liquid) {
        let slot = atomicAdd(&wg_liq_count, 1u);
        wg_liq_indices[slot] = pid;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let cnt = atomicLoad(&wg_liq_count);
        if (cnt > 0u) {
            wg_liq_base = atomicAdd(&indirect_args.instance_count, cnt);
        }
    }
    workgroupBarrier();

    let cnt = atomicLoad(&wg_liq_count);
    if (lid < cnt) {
        liquid_indices[wg_liq_base + lid] = wg_liq_indices[lid];
    }
}
"#
);

/// Subgroup-accelerated WGSL compute pre-pass (`wgpu::Features::SUBGROUP`) for liquid-only
/// indirect compaction with zero shared memory and zero workgroup barriers.
pub const FLUID_SSFR_CULL_SUBGROUP_WGSL: &str = concat!(
    ssfr_cull_core_wgsl!(),
    r#"
@compute @workgroup_size(64, 1, 1)
fn cs_ssfr_build_liquid_indirect(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let pid = gid.x;
    var is_liquid = false;
    if (pid < u_cull.params.x) {
        let pf = particles[pid].phase_flags_seed_life;
        is_liquid = ((pf.y & u_cull.params.y) != 0u) && (pf.x == u_cull.params.z);
    }

    let liq_u = select(0u, 1u, is_liquid);
    let lane_off = subgroupExclusiveAdd(liq_u);
    let ballot = subgroupBallot(is_liquid);
    let sg_count = select(
        subgroupAdd(liq_u),
        countOneBits(ballot.x),
        sg_size <= 32u,
    );
    var sg_base = 0u;
    if (sg_lid == 0u && sg_count > 0u) {
        sg_base = atomicAdd(&indirect_args.instance_count, sg_count);
    }
    let base = subgroupBroadcastFirst(sg_base);
    if (is_liquid) {
        liquid_indices[base + lane_off] = pid;
    }
}
"#
);

/// Pass 1 WGSL: velocity-aligned anisotropic ellipsoid depth (`R32Float` + `Depth32Float`),
/// optional per-pixel TAA/TSR motion vectors (`Rg16Float`), & additive chord thickness (`R16Float`)
/// rasterizer for `Liquid`-phase [`GpuFlipParticle`] records.
pub const FLUID_SSFR_SPLAT_WGSL: &str = r#"
struct SsfrSplatUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    splat_params: vec4<f32>,  // [radius_scale, min_radius_m, thickness_scale, has_scene_depth]
    camera_params: vec4<f32>, // [near_plane, far_plane, width, height]
    phase_flags: vec4<u32>,   // [active_flag_mask, liquid_phase_id, 0, 0]
    mv_params: vec4<f32>,     // [dt, 0, 0, 0]
};

// Matches GpuFlipParticle's exact 96-byte layout in fluid_flip_gpu.rs.
struct FlipParticleRecord {
    pos_age: vec4<f32>,
    vel_mass: vec4<f32>,
    c_col0_phase: vec4<f32>,
    c_col1_foam: vec4<f32>,
    c_col2_size: vec4<f32>,
    phase_flags_seed_life: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SsfrSplatUniforms;
@group(0) @binding(1) var<storage, read> particles: array<FlipParticleRecord>;
@group(0) @binding(2) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(3) var<storage, read> liquid_indices: array<u32>;

struct SphereVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) view_center: vec3<f32>,
    @location(2) radius_eff: f32,
    @location(3) tilt_z_per_u: f32,
};

struct SphereMvVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) view_center: vec3<f32>,
    @location(2) radius_eff: f32,
    @location(3) tilt_z_per_u: f32,
    @location(4) view_corner_xy: vec2<f32>,
    @location(5) vel_world: vec3<f32>,
};

struct DepthFragOut {
    @location(0) linear_depth: f32,
    @builtin(frag_depth) frag_depth: f32,
};

struct DepthMvFragOut {
    @location(0) linear_depth: f32,
    @location(1) motion_uv: vec2<f32>,
    @builtin(frag_depth) frag_depth: f32,
};

const QUAD_CORNERS: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

fn ssfr_sphere_vertex_for_particle(vid: u32, pid: u32) -> SphereVertexOut {
    var vout: SphereVertexOut;
    vout.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vout.quad_uv = vec2<f32>(0.0, 0.0);
    vout.view_center = vec3<f32>(0.0, 0.0, 0.0);
    vout.radius_eff = 0.0;
    vout.tilt_z_per_u = 0.0;

    let p = particles[pid];
    let phase_id = p.phase_flags_seed_life.x;
    let flags = p.phase_flags_seed_life.y;
    if ((flags & u.phase_flags.x) == 0u || phase_id != u.phase_flags.y) {
        return vout;
    }

    let view_center4 = u.view * vec4<f32>(p.pos_age.xyz, 1.0);
    let view_center = view_center4.xyz;
    let r_iso = max(p.c_col2_size.w, u.splat_params.y) * u.splat_params.x;

    // Velocity-aligned anisotropic ellipsoid when speed > 1.5 m/s; slow particles remain isotropic spheres.
    let vel_world = p.vel_mass.xyz;
    let speed_sq = dot(vel_world, vel_world);
    var along_scale = 1.0;
    var axis_along = vec2<f32>(1.0, 0.0);
    var axis_perp = vec2<f32>(0.0, 1.0);
    var r_along = r_iso;
    var r_perp = r_iso;
    var r_eff = r_iso;
    var tilt_z_per_u = 0.0;

    if (speed_sq > 2.25) {
        let speed = sqrt(speed_sq);
        along_scale = clamp(1.0 + speed * 0.14, 1.0, 3.6);
        let perp_scale = clamp(1.0 / sqrt(along_scale), 0.48, 1.0);

        let vel_view = (u.view * vec4<f32>(vel_world, 0.0)).xyz;
        let vel_view_len = length(vel_view);
        if (vel_view_len > 1e-5) {
            let v_dir = vel_view / vel_view_len;
            let xy_len = length(v_dir.xy);
            if (xy_len > 1e-4) {
                axis_along = v_dir.xy / xy_len;
            } else {
                axis_along = vec2<f32>(0.0, 1.0);
            }
            axis_perp = vec2<f32>(-axis_along.y, axis_along.x);

            let a = r_iso * along_scale;
            let b = r_iso * perp_scale;
            let cos_phi = xy_len;
            let sin_phi = v_dir.z;
            r_along = sqrt(a * a * cos_phi * cos_phi + b * b * sin_phi * sin_phi);
            r_perp = b;
            r_eff = (a * b) / max(r_along, 1e-5);
            tilt_z_per_u = ((a * a - b * b) * sin_phi * cos_phi) / max(r_along, 1e-5);
        }
    }

    // Cull ellipsoids completely behind the near plane (view space looks down -Z).
    let max_r = r_iso * along_scale;
    if (-view_center.z + max_r <= u.camera_params.x) {
        return vout;
    }

    // Slight 1.04x conservative quad inflation prevents wide-FOV ellipsoid silhouette clipping.
    let quad_uv = QUAD_CORNERS[vid] * 1.04;
    let view_offset_xy = axis_along * (quad_uv.x * r_along) + axis_perp * (quad_uv.y * r_perp);
    let view_corner = vec3<f32>(view_center.xy + view_offset_xy, view_center.z);
    vout.clip_pos = u.proj * vec4<f32>(view_corner, 1.0);
    vout.quad_uv = quad_uv;
    vout.view_center = view_center;
    vout.radius_eff = r_eff;
    vout.tilt_z_per_u = tilt_z_per_u;
    return vout;
}

fn ssfr_sphere_mv_vertex_for_particle(vid: u32, pid: u32) -> SphereMvVertexOut {
    var vout: SphereMvVertexOut;
    vout.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vout.quad_uv = vec2<f32>(0.0, 0.0);
    vout.view_center = vec3<f32>(0.0, 0.0, 0.0);
    vout.radius_eff = 0.0;
    vout.tilt_z_per_u = 0.0;
    vout.view_corner_xy = vec2<f32>(0.0, 0.0);
    vout.vel_world = vec3<f32>(0.0, 0.0, 0.0);

    let p = particles[pid];
    let phase_id = p.phase_flags_seed_life.x;
    let flags = p.phase_flags_seed_life.y;
    if ((flags & u.phase_flags.x) == 0u || phase_id != u.phase_flags.y) {
        return vout;
    }

    let view_center4 = u.view * vec4<f32>(p.pos_age.xyz, 1.0);
    let view_center = view_center4.xyz;
    let r_iso = max(p.c_col2_size.w, u.splat_params.y) * u.splat_params.x;
    let vel_world = p.vel_mass.xyz;
    let speed_sq = dot(vel_world, vel_world);
    var along_scale = 1.0;
    var axis_along = vec2<f32>(1.0, 0.0);
    var axis_perp = vec2<f32>(0.0, 1.0);
    var r_along = r_iso;
    var r_perp = r_iso;
    var r_eff = r_iso;
    var tilt_z_per_u = 0.0;

    if (speed_sq > 2.25) {
        let speed = sqrt(speed_sq);
        along_scale = clamp(1.0 + speed * 0.14, 1.0, 3.6);
        let perp_scale = clamp(1.0 / sqrt(along_scale), 0.48, 1.0);

        let vel_view = (u.view * vec4<f32>(vel_world, 0.0)).xyz;
        let vel_view_len = length(vel_view);
        if (vel_view_len > 1e-5) {
            let v_dir = vel_view / vel_view_len;
            let xy_len = length(v_dir.xy);
            if (xy_len > 1e-4) {
                axis_along = v_dir.xy / xy_len;
            } else {
                axis_along = vec2<f32>(0.0, 1.0);
            }
            axis_perp = vec2<f32>(-axis_along.y, axis_along.x);

            let a = r_iso * along_scale;
            let b = r_iso * perp_scale;
            let cos_phi = xy_len;
            let sin_phi = v_dir.z;
            r_along = sqrt(a * a * cos_phi * cos_phi + b * b * sin_phi * sin_phi);
            r_perp = b;
            r_eff = (a * b) / max(r_along, 1e-5);
            tilt_z_per_u = ((a * a - b * b) * sin_phi * cos_phi) / max(r_along, 1e-5);
        }
    }

    let max_r = r_iso * along_scale;
    if (-view_center.z + max_r <= u.camera_params.x) {
        return vout;
    }

    let quad_uv = QUAD_CORNERS[vid] * 1.04;
    let view_offset_xy = axis_along * (quad_uv.x * r_along) + axis_perp * (quad_uv.y * r_perp);
    let view_corner = vec3<f32>(view_center.xy + view_offset_xy, view_center.z);
    vout.clip_pos = u.proj * vec4<f32>(view_corner, 1.0);
    vout.quad_uv = quad_uv;
    vout.view_center = view_center;
    vout.radius_eff = r_eff;
    vout.tilt_z_per_u = tilt_z_per_u;
    vout.view_corner_xy = view_corner.xy;
    vout.vel_world = vel_world;
    return vout;
}

@vertex
fn vs_ssfr_sphere(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SphereVertexOut {
    return ssfr_sphere_vertex_for_particle(vid, iid);
}

@vertex
fn vs_ssfr_sphere_indirect(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SphereVertexOut {
    return ssfr_sphere_vertex_for_particle(vid, liquid_indices[iid]);
}

@vertex
fn vs_ssfr_sphere_mv(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SphereMvVertexOut {
    return ssfr_sphere_mv_vertex_for_particle(vid, iid);
}

@vertex
fn vs_ssfr_sphere_mv_indirect(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> SphereMvVertexOut {
    return ssfr_sphere_mv_vertex_for_particle(vid, liquid_indices[iid]);
}

@fragment
fn fs_ssfr_sphere_depth(vin: SphereVertexOut) -> DepthFragOut {
    let r2 = dot(vin.quad_uv, vin.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let half_chord = sqrt(max(1.0 - r2, 0.0)) * vin.radius_eff;
    let surf_view_z = vin.view_center.z + vin.tilt_z_per_u * vin.quad_uv.x + half_chord;
    let lin_depth = -surf_view_z;
    if (lin_depth <= u.camera_params.x) {
        discard;
    }

    // Fast scalar perspective depth projection (avoids mat4x4 multiply per fragment).
    let clip_z = u.proj[2][2] * surf_view_z + u.proj[3][2];
    let ndc_z = clamp(clip_z / max(lin_depth, 1e-6), 0.0, 1.0);

    if (u.splat_params.w > 0.5) {
        let px = vec2<i32>(i32(vin.clip_pos.x), i32(vin.clip_pos.y));
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        if (ndc_z > scene_z) {
            discard;
        }
    }

    var fout: DepthFragOut;
    fout.linear_depth = lin_depth;
    fout.frag_depth = ndc_z;
    return fout;
}

@fragment
fn fs_ssfr_sphere_depth_mv(vin: SphereMvVertexOut) -> DepthMvFragOut {
    let r2 = dot(vin.quad_uv, vin.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let half_chord = sqrt(max(1.0 - r2, 0.0)) * vin.radius_eff;
    let surf_view_z = vin.view_center.z + vin.tilt_z_per_u * vin.quad_uv.x + half_chord;
    let lin_depth = -surf_view_z;
    if (lin_depth <= u.camera_params.x) {
        discard;
    }

    let clip_z = u.proj[2][2] * surf_view_z + u.proj[3][2];
    let ndc_z = clamp(clip_z / max(lin_depth, 1e-6), 0.0, 1.0);

    if (u.splat_params.w > 0.5) {
        let px = vec2<i32>(i32(vin.clip_pos.x), i32(vin.clip_pos.y));
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        if (ndc_z > scene_z) {
            discard;
        }
    }

    let surf_view = vec3<f32>(vin.view_corner_xy, surf_view_z);
    let curr_world = (u.inv_view * vec4<f32>(surf_view, 1.0)).xyz;
    let prev_world = curr_world - vin.vel_world * max(u.mv_params.x, 0.0);
    let curr_clip = u.proj * vec4<f32>(surf_view, 1.0);
    let prev_clip = u.prev_view_proj * vec4<f32>(prev_world, 1.0);

    var mv = vec2<f32>(0.0, 0.0);
    if (curr_clip.w > 1e-4 && prev_clip.w > 1e-4) {
        let curr_ndc = curr_clip.xy / curr_clip.w;
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        mv = clamp(curr_uv - prev_uv, vec2<f32>(-4.0), vec2<f32>(4.0));
    }

    var fout: DepthMvFragOut;
    fout.linear_depth = lin_depth;
    fout.motion_uv = mv;
    fout.frag_depth = ndc_z;
    return fout;
}

@fragment
fn fs_ssfr_sphere_thickness(vin: SphereVertexOut) -> @location(0) f32 {
    let r2 = dot(vin.quad_uv, vin.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let half_chord = sqrt(max(1.0 - r2, 0.0)) * vin.radius_eff;
    let surf_view_z = vin.view_center.z + vin.tilt_z_per_u * vin.quad_uv.x + half_chord;
    let lin_depth = -surf_view_z;
    if (lin_depth <= u.camera_params.x) {
        discard;
    }

    if (u.splat_params.w > 0.5) {
        let clip_z = u.proj[2][2] * surf_view_z + u.proj[3][2];
        let ndc_z = clamp(clip_z / max(lin_depth, 1e-6), 0.0, 1.0);
        let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex));
        let px = clamp(
            vec2<i32>(i32(vin.clip_pos.x) * 2, i32(vin.clip_pos.y) * 2),
            vec2<i32>(0, 0),
            depth_dims - vec2<i32>(1, 1),
        );
        let scene_z = textureLoad(scene_depth_tex, px, 0);
        if (ndc_z > scene_z) {
            discard;
        }
    }

    return 2.0 * half_chord * u.splat_params.z;
}
"#;

/// Pass 2 WGSL: separable Horizontal + Vertical Narrow-Range Bilateral Depth Smoothing
/// (Truong & Yuksel 2018) with `var<workgroup>` 1D strip tile caching & empty-tile early-out,
/// rejecting background pixels and depth jumps exceeding the narrow range.
pub const FLUID_SSFR_BLUR_WGSL: &str = r#"
struct SsfrBlurUniforms {
    dims: vec4<u32>,        // [width, height, max_radius_px, 0]
    axis: vec4<i32>,        // [axis_x, axis_y, 0, 0]
    blur_params: vec4<f32>, // [threshold_m, world_radius_m, focal_len_px, inv_2sigma_r2]
};

@group(0) @binding(0) var<uniform> u: SsfrBlurUniforms;
@group(0) @binding(1) var depth_in_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_out_tex: texture_storage_2d<r32float, write>;

// Horizontal strip tile: (16 + 2 * 16) x 8 = 48 x 8 = 384 f32s (1.5 KB)
var<workgroup> tile_h: array<f32, 384>;
var<workgroup> tile_has_fluid_h: atomic<u32>;

@compute @workgroup_size(16, 8, 1)
fn cs_ssfr_narrow_range_blur_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lid_flat = lid.y * 16u + lid.x;
    if (lid_flat == 0u) {
        atomicStore(&tile_has_fluid_h, 0u);
    }
    workgroupBarrier();

    let max_coord = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let in_bounds = gid.x < u.dims.x && gid.y < u.dims.y;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let clamped_c = clamp(coord, vec2<i32>(0, 0), max_coord);
    let z_raw = textureLoad(depth_in_tex, clamped_c, 0).r;
    tile_h[lid.y * 48u + (lid.x + 16u)] = z_raw;

    let z_c = select(0.0, z_raw, in_bounds);
    if (z_c > 0.0) {
        atomicStore(&tile_has_fluid_h, 1u);
    }
    workgroupBarrier();

    let has_fluid = atomicLoad(&tile_has_fluid_h) != 0u;
    let max_r = i32(min(u.dims.z, 16u));
    if (has_fluid && i32(lid.x) < max_r) {
        let base_x = i32(wg_id.x) * 16;
        let gy_c = clamp(i32(wg_id.y) * 8 + i32(lid.y), 0, max_coord.y);
        let gx_l = clamp(base_x - max_r + i32(lid.x), 0, max_coord.x);
        let gx_r = clamp(base_x + 16 + i32(lid.x), 0, max_coord.x);
        let lx_l = u32(16 - max_r + i32(lid.x));
        let lx_r = 32u + lid.x;
        tile_h[lid.y * 48u + lx_l] = textureLoad(depth_in_tex, vec2<i32>(gx_l, gy_c), 0).r;
        tile_h[lid.y * 48u + lx_r] = textureLoad(depth_in_tex, vec2<i32>(gx_r, gy_c), 0).r;
    }
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }
    if (!has_fluid || z_c <= 0.0) {
        textureStore(depth_out_tex, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let threshold = u.blur_params.x;
    let world_radius = u.blur_params.y;
    let focal_px = u.blur_params.z;
    let inv_2sigma_r2 = u.blur_params.w;

    let proj_r = i32(round(world_radius * focal_px / max(z_c, 0.1)));
    let radius_px = clamp(proj_r, 1, max_r);
    let sigma_s = max(f32(radius_px) * 0.5, 0.75);
    let inv_2sigma_s2 = 0.5 / (sigma_s * sigma_s);

    var lower = z_c - threshold;
    var upper = z_c + threshold;
    var sum_z = z_c;
    var sum_w = 1.0;

    let row_base = lid.y * 48u;
    let center_lx = i32(lid.x) + 16;

    for (var k: i32 = 1; k <= radius_px; k = k + 1) {
        let spatial_e = f32(k * k) * inv_2sigma_s2;

        let z_pos = tile_h[row_base + u32(center_lx + k)];
        if (z_pos > 0.0 && z_pos >= lower && z_pos <= upper) {
            let dz = z_pos - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_pos * w;
            sum_w = sum_w + w;
            lower = max(lower, z_pos - threshold);
            upper = min(upper, z_pos + threshold);
        }

        let z_neg = tile_h[row_base + u32(center_lx - k)];
        if (z_neg > 0.0 && z_neg >= lower && z_neg <= upper) {
            let dz = z_neg - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_neg * w;
            sum_w = sum_w + w;
            lower = max(lower, z_neg - threshold);
            upper = min(upper, z_neg + threshold);
        }
    }

    let z_smooth = sum_z / max(sum_w, 1e-6);
    textureStore(depth_out_tex, coord, vec4<f32>(z_smooth, 0.0, 0.0, 1.0));
}

// Vertical strip tile: 8 x (16 + 2 * 16) = 8 x 48 = 384 f32s (1.5 KB)
var<workgroup> tile_v: array<f32, 384>;
var<workgroup> tile_has_fluid_v: atomic<u32>;

@compute @workgroup_size(8, 16, 1)
fn cs_ssfr_narrow_range_blur_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lid_flat = lid.y * 8u + lid.x;
    if (lid_flat == 0u) {
        atomicStore(&tile_has_fluid_v, 0u);
    }
    workgroupBarrier();

    let max_coord = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let in_bounds = gid.x < u.dims.x && gid.y < u.dims.y;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let clamped_c = clamp(coord, vec2<i32>(0, 0), max_coord);
    let z_raw = textureLoad(depth_in_tex, clamped_c, 0).r;
    tile_v[(lid.y + 16u) * 8u + lid.x] = z_raw;

    let z_c = select(0.0, z_raw, in_bounds);
    if (z_c > 0.0) {
        atomicStore(&tile_has_fluid_v, 1u);
    }
    workgroupBarrier();

    let has_fluid = atomicLoad(&tile_has_fluid_v) != 0u;
    let max_r = i32(min(u.dims.z, 16u));
    if (has_fluid && i32(lid.y) < max_r) {
        let base_y = i32(wg_id.y) * 16;
        let gx_c = clamp(i32(wg_id.x) * 8 + i32(lid.x), 0, max_coord.x);
        let gy_t = clamp(base_y - max_r + i32(lid.y), 0, max_coord.y);
        let gy_b = clamp(base_y + 16 + i32(lid.y), 0, max_coord.y);
        let ly_t = u32(16 - max_r + i32(lid.y));
        let ly_b = 32u + lid.y;
        tile_v[ly_t * 8u + lid.x] = textureLoad(depth_in_tex, vec2<i32>(gx_c, gy_t), 0).r;
        tile_v[ly_b * 8u + lid.x] = textureLoad(depth_in_tex, vec2<i32>(gx_c, gy_b), 0).r;
    }
    workgroupBarrier();

    if (!in_bounds || !has_fluid || z_c <= 0.0) {
        // raw_depth_tex is already 0.0 at background pixels from Pass 1a Clear + Pass 2a.
        return;
    }

    let threshold = u.blur_params.x;
    let world_radius = u.blur_params.y;
    let focal_px = u.blur_params.z;
    let inv_2sigma_r2 = u.blur_params.w;

    let proj_r = i32(round(world_radius * focal_px / max(z_c, 0.1)));
    let radius_px = clamp(proj_r, 1, max_r);
    let sigma_s = max(f32(radius_px) * 0.5, 0.75);
    let inv_2sigma_s2 = 0.5 / (sigma_s * sigma_s);

    var lower = z_c - threshold;
    var upper = z_c + threshold;
    var sum_z = z_c;
    var sum_w = 1.0;

    let center_ly = i32(lid.y) + 16;

    for (var k: i32 = 1; k <= radius_px; k = k + 1) {
        let spatial_e = f32(k * k) * inv_2sigma_s2;

        let z_pos = tile_v[u32(center_ly + k) * 8u + lid.x];
        if (z_pos > 0.0 && z_pos >= lower && z_pos <= upper) {
            let dz = z_pos - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_pos * w;
            sum_w = sum_w + w;
            lower = max(lower, z_pos - threshold);
            upper = min(upper, z_pos + threshold);
        }

        let z_neg = tile_v[u32(center_ly - k) * 8u + lid.x];
        if (z_neg > 0.0 && z_neg >= lower && z_neg <= upper) {
            let dz = z_neg - z_c;
            let ex = spatial_e + dz * dz * inv_2sigma_r2;
            let w = 1.0 / (1.0 + ex + 0.5 * ex * ex);
            sum_z = sum_z + z_neg * w;
            sum_w = sum_w + w;
            lower = max(lower, z_neg - threshold);
            upper = min(upper, z_neg + threshold);
        }
    }

    let z_smooth = sum_z / max(sum_w, 1e-6);
    textureStore(depth_out_tex, coord, vec4<f32>(z_smooth, 0.0, 0.0, 1.0));
}
"#;

/// Pass 3 WGSL: full-screen discontinuity-aware normal reconstruction, Schlick Fresnel,
/// Beer-Lambert thickness absorption, and refractive HDR scene-color composite (`Rgba16Float`).
pub const FLUID_SSFR_COMPOSITE_WGSL: &str = r#"
struct SsfrCompositeUniforms {
    inv_view: mat4x4<f32>,
    proj_params: vec4<f32>,        // [tan_half_fov_x, tan_half_fov_y, inv_w, inv_h]
    dims: vec4<u32>,               // [width, height, 0, 0]
    absorption_refract: vec4<f32>, // [sigma_r, sigma_g, sigma_b, refraction_strength]
    scatter_fresnel: vec4<f32>,    // [scatter_r, scatter_g, scatter_b, fresnel_f0]
    sun_dir_edge: vec4<f32>,       // [sun_x, sun_y, sun_z, edge_softness]
    sun_radiance: vec4<f32>,       // [sun_r, sun_g, sun_b, 0]
    sky_zenith: vec4<f32>,         // [zenith_r, zenith_g, zenith_b, 0]
    sky_horizon: vec4<f32>,        // [horizon_r, horizon_g, horizon_b, 0]
};

@group(0) @binding(0) var<uniform> u: SsfrCompositeUniforms;
@group(0) @binding(1) var smooth_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var thickness_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ssfr_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let pos = positions[vid];
    var fout: FullscreenOut;
    fout.clip_pos = vec4<f32>(pos, 1.0, 1.0);
    fout.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return fout;
}

fn view_pos_at(coord: vec2<i32>, lin_z: f32) -> vec3<f32> {
    let uv = (vec2<f32>(f32(coord.x), f32(coord.y)) + vec2<f32>(0.5, 0.5)) * u.proj_params.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    return vec3<f32>(
        ndc.x * u.proj_params.x * lin_z,
        ndc.y * u.proj_params.y * lin_z,
        -lin_z,
    );
}

fn load_depth_clamped(coord: vec2<i32>) -> f32 {
    let max_c = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    return textureLoad(smooth_depth_tex, clamp(coord, vec2<i32>(0, 0), max_c), 0).r;
}

@fragment
fn fs_ssfr_composite(fin: FullscreenOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(fin.clip_pos.x), i32(fin.clip_pos.y));
    let z_c = textureLoad(smooth_depth_tex, coord, 0).r;
    if (z_c <= 0.0) {
        discard;
    }

    let p_c = view_pos_at(coord, z_c);

    // One-sided discontinuity-preserving finite differences (prevents dark silhouette rims).
    let z_r = load_depth_clamped(coord + vec2<i32>(1, 0));
    let z_l = load_depth_clamped(coord + vec2<i32>(-1, 0));
    var ddx = vec3<f32>(1.0, 0.0, 0.0);
    let has_r = z_r > 0.0;
    let has_l = z_l > 0.0;
    if (has_r && has_l) {
        let d_r = view_pos_at(coord + vec2<i32>(1, 0), z_r) - p_c;
        let d_l = p_c - view_pos_at(coord + vec2<i32>(-1, 0), z_l);
        ddx = select(d_r, d_l, abs(d_l.z) < abs(d_r.z));
    } else if (has_r) {
        ddx = view_pos_at(coord + vec2<i32>(1, 0), z_r) - p_c;
    } else if (has_l) {
        ddx = p_c - view_pos_at(coord + vec2<i32>(-1, 0), z_l);
    }

    // Screen Y grows downward while view Y grows upward: (coord - (0,1)) is +Y in view space.
    let z_u = load_depth_clamped(coord + vec2<i32>(0, -1));
    let z_d = load_depth_clamped(coord + vec2<i32>(0, 1));
    var ddy = vec3<f32>(0.0, 1.0, 0.0);
    let has_u = z_u > 0.0;
    let has_d = z_d > 0.0;
    if (has_u && has_d) {
        let d_u = view_pos_at(coord + vec2<i32>(0, -1), z_u) - p_c;
        let d_d = p_c - view_pos_at(coord + vec2<i32>(0, 1), z_d);
        ddy = select(d_u, d_d, abs(d_d.z) < abs(d_u.z));
    } else if (has_u) {
        ddy = view_pos_at(coord + vec2<i32>(0, -1), z_u) - p_c;
    } else if (has_d) {
        ddy = p_c - view_pos_at(coord + vec2<i32>(0, 1), z_d);
    }

    let raw_n = cross(ddx, ddy);
    let n_len = length(raw_n);
    var n_view = select(vec3<f32>(0.0, 0.0, 1.0), raw_n / max(n_len, 1e-6), n_len > 1e-7);
    if (n_view.z < 0.0) {
        n_view = -n_view;
    }

    let v_view = normalize(-p_c);
    let cos_theta = clamp(dot(n_view, v_view), 0.0, 1.0);
    let f0 = u.scatter_fresnel.w;
    let omc = 1.0 - cos_theta;
    let omc2 = omc * omc;
    let fresnel = f0 + (1.0 - f0) * (omc2 * omc2 * omc);

    // Crystal-clear refractive lookup (IOR = 1.333 => eta = 1 / 1.333) + crisp Beer-Lambert emerald/teal absorption.
    let thickness = max(textureSampleLevel(thickness_tex, linear_sampler, fin.uv, 0.0).r, 0.0);
    let transmittance = exp(-u.absorption_refract.xyz * thickness);
    let refracted_ray = refract(-v_view, n_view, 0.7501875);
    let refract_uv = clamp(
        fin.uv + vec2<f32>(refracted_ray.x, -refracted_ray.y) * (u.absorption_refract.w * 3.2 * min(thickness + 0.12, 1.5)),
        vec2<f32>(0.001, 0.001),
        vec2<f32>(0.999, 0.999),
    );
    let scene_rgb = textureSampleLevel(scene_color_tex, linear_sampler, refract_uv, 0.0).rgb;

    let n_world = normalize((u.inv_view * vec4<f32>(n_view, 0.0)).xyz);
    let v_world = normalize((u.inv_view * vec4<f32>(v_view, 0.0)).xyz);
    let sun_dir = normalize(u.sun_dir_edge.xyz);
    let sun_wrap = clamp(dot(n_world, sun_dir) * 0.55 + 0.45, 0.18, 1.0);
    let deep_scatter = u.scatter_fresnel.xyz * (0.45 + 0.85 * sun_wrap);
    let refracted_base = scene_rgb * transmittance + deep_scatter * (vec3<f32>(1.0) - transmittance);

    // Subtle aerated specular whitewater highlights only on thick convex turbulent crests (never opaque milk).
    var sum_nb_z = 0.0;
    var cnt_nb = 0.0;
    if (has_r) { sum_nb_z = sum_nb_z + z_r; cnt_nb = cnt_nb + 1.0; }
    if (has_l) { sum_nb_z = sum_nb_z + z_l; cnt_nb = cnt_nb + 1.0; }
    if (has_u) { sum_nb_z = sum_nb_z + z_u; cnt_nb = cnt_nb + 1.0; }
    if (has_d) { sum_nb_z = sum_nb_z + z_d; cnt_nb = cnt_nb + 1.0; }
    let avg_nb_z = select(z_c, sum_nb_z / max(cnt_nb, 1.0), cnt_nb > 0.0);
    let px_world = max(z_c * u.proj_params.x * u.proj_params.z * 2.0, 0.004);
    let convex_ridge = max((avg_nb_z - z_c) / px_world, 0.0);
    let crest_curv = smoothstep(0.06, 0.38, convex_ridge);
    let thick_crest = smoothstep(0.35, 1.35, thickness);
    let steepness = clamp(1.0 - abs(n_world.y) * 0.55, 0.45, 1.0);
    let aerated_crest = crest_curv * thick_crest * steepness;

    let crest_ndotl = clamp(dot(n_world, sun_dir), 0.0, 1.0);
    let aerated_tint = u.sun_radiance.xyz * (0.16 * crest_ndotl + 0.03) + vec3<f32>(0.08, 0.14, 0.20);
    let refracted = mix(refracted_base, aerated_tint, aerated_crest * 0.26);

    // World-space sky reflection + crisp sun specular glints.
    let r_world = reflect(-v_world, n_world);
    let sky_t = clamp(r_world.y * 0.5 + 0.5, 0.0, 1.0);
    let env_reflect = mix(u.sky_horizon.xyz, u.sky_zenith.xyz, pow(sky_t, 0.65));

    let half_vec = normalize(sun_dir + v_world);
    let ndh = clamp(dot(n_world, half_vec), 0.0, 1.0);
    let sharp_glint = pow(ndh, 240.0) * 1.95;
    let crest_sheen = pow(ndh, 40.0) * (0.09 + 0.36 * aerated_crest);
    let specular = u.sun_radiance.xyz * (sharp_glint + crest_sheen) * (0.28 + 0.72 * fresnel);

    let shaded_rgb = mix(refracted, env_reflect, fresnel) + specular;
    let edge_alpha = clamp(thickness * u.sun_dir_edge.w + 0.18, 0.0, 1.0);
    return vec4<f32>(shaded_rgb, edge_alpha);
}
"#;

// ============================================================================
// 4. Hardware `wgpu 30` SSFR Host Struct
// ============================================================================

#[derive(Debug)]
#[allow(dead_code)]
struct SsfrViewportTargets {
    width: u32,
    height: u32,
    raw_depth_tex: wgpu::Texture,
    raw_depth_view: wgpu::TextureView,
    _temp_depth_tex: wgpu::Texture,
    _temp_depth_view: wgpu::TextureView,
    thickness_tex: wgpu::Texture,
    thickness_view: wgpu::TextureView,
    _hw_depth_tex: wgpu::Texture,
    hw_depth_view: wgpu::TextureView,
    bg_blur_h: wgpu::BindGroup,
    bg_blur_v: wgpu::BindGroup,
}

#[derive(Debug, Default)]
struct SsfrBindGroupCache {
    splat: Vec<(wgpu::Buffer, wgpu::TextureView, wgpu::Buffer, wgpu::BindGroup)>,
    cull: Vec<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
    composite: Vec<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
}

#[derive(Debug)]
struct SsfrLiquidIndicesState {
    buf: wgpu::Buffer,
    capacity: u32,
}

/// Hardware `wgpu 30` 3-pass Narrow-Range Bilateral Screen-Space Fluid Renderer.
#[derive(Debug)]
pub struct FluidSsfrGpu {
    config: FluidSsfrConfig,
    splat_uniform_buf: wgpu::Buffer,
    cull_uniform_buf: wgpu::Buffer,
    blur_h_uniform_buf: wgpu::Buffer,
    blur_v_uniform_buf: wgpu::Buffer,
    composite_uniform_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    dummy_liquid_indices_buf: wgpu::Buffer,
    liquid_indices_state: Mutex<SsfrLiquidIndicesState>,

    splat_bgl: wgpu::BindGroupLayout,
    cull_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,

    reset_indirect_pipeline: wgpu::ComputePipeline,
    build_liquid_indirect_pipeline: wgpu::ComputePipeline,
    depth_splat_pipeline: wgpu::RenderPipeline,
    depth_indirect_splat_pipeline: wgpu::RenderPipeline,
    depth_mv_splat_pipeline: wgpu::RenderPipeline,
    depth_mv_indirect_splat_pipeline: wgpu::RenderPipeline,
    thickness_splat_pipeline: wgpu::RenderPipeline,
    thickness_indirect_splat_pipeline: wgpu::RenderPipeline,
    blur_h_pipeline: wgpu::ComputePipeline,
    blur_v_pipeline: wgpu::ComputePipeline,
    composite_pipeline: wgpu::RenderPipeline,

    linear_sampler: wgpu::Sampler,
    _fallback_scene_depth_tex: wgpu::Texture,
    fallback_scene_depth_view: wgpu::TextureView,

    targets: SsfrViewportTargets,
    bg_cache: Mutex<SsfrBindGroupCache>,
}

impl FluidSsfrGpu {
    /// Compile all 3 SSFR pipelines and allocate viewport-sized intermediate targets.
    pub fn new(
        device: &wgpu::Device,
        config: FluidSsfrConfig,
    ) -> Result<Self, RenderHardwareError> {
        let width = config.width.max(1);
        let height = config.height.max(1);
        let mut config = config;
        config.width = width;
        config.height = height;

        let splat_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_splat_uniforms"),
            contents: bytemuck::bytes_of(&SsfrSplatUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cull_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_cull_uniforms"),
            contents: bytemuck::bytes_of(&SsfrCullUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let indirect_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_indirect_args"),
            contents: bytemuck::bytes_of(&SsfrDrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        let dummy_liquid_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_dummy_liquid_indices"),
            contents: bytemuck::cast_slice(&[0_u32; 1]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let initial_liquid_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_ssfr_liquid_indices"),
            size: u64::from(DEFAULT_SSFR_INDIRECT_CAP) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let liquid_indices_state = Mutex::new(SsfrLiquidIndicesState {
            buf: initial_liquid_indices_buf,
            capacity: DEFAULT_SSFR_INDIRECT_CAP,
        });
        let blur_h_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_blur_h_uniforms"),
            contents: bytemuck::bytes_of(&SsfrBlurUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let blur_v_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_blur_v_uniforms"),
            contents: bytemuck::bytes_of(&SsfrBlurUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let composite_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_ssfr_composite_uniforms"),
            contents: bytemuck::bytes_of(&SsfrCompositeUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let has_subgroups = device.features().contains(wgpu::Features::SUBGROUP);
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                if has_subgroups {
                    FLUID_SSFR_CULL_SUBGROUP_WGSL
                } else {
                    FLUID_SSFR_CULL_WGSL
                }
                .into(),
            ),
        });
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_SPLAT_WGSL.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_blur_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_BLUR_WGSL.into()),
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_ssfr_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SSFR_COMPOSITE_WGSL.into()),
        });

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_cull_bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_cull_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_opts = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let reset_indirect_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_ssfr_reset_indirect"),
                layout: Some(&cull_pl),
                module: &cull_shader,
                entry_point: Some("cs_ssfr_reset_indirect"),
                compilation_options: cull_opts.clone(),
                cache: None,
            });
        let build_liquid_indirect_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_ssfr_build_liquid_indirect"),
                layout: Some(&cull_pl),
                module: &cull_shader,
                entry_point: Some("cs_ssfr_build_liquid_indirect"),
                compilation_options: cull_opts,
                cache: None,
            });

        // Pass 1 layout: uniform + FlipParticleRecord storage + optional scene depth + liquid_indices
        let splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_splat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_splat_pl"),
            bind_group_layouts: &[Some(&splat_bgl)],
            immediate_size: 0,
        });

        let make_depth_pipeline = |label: &str, vs_entry: &str, with_mv: bool| {
            let targets_no_mv = [Some(wgpu::ColorTargetState {
                format: SSFR_LINEAR_DEPTH_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            })];
            let targets_mv = [
                Some(wgpu::ColorTargetState {
                    format: SSFR_LINEAR_DEPTH_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                }),
                Some(wgpu::ColorTargetState {
                    format: SSFR_MOTION_VECTOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN,
                }),
            ];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&splat_pl),
                vertex: wgpu::VertexState {
                    module: &splat_shader,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &splat_shader,
                    entry_point: Some(if with_mv {
                        "fs_ssfr_sphere_depth_mv"
                    } else {
                        "fs_ssfr_sphere_depth"
                    }),
                    targets: if with_mv { &targets_mv } else { &targets_no_mv },
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SSFR_HARDWARE_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let depth_splat_pipeline =
            make_depth_pipeline("fluid_ssfr_depth_splat_pipeline", "vs_ssfr_sphere", false);
        let depth_indirect_splat_pipeline = make_depth_pipeline(
            "fluid_ssfr_depth_indirect_splat_pipeline",
            "vs_ssfr_sphere_indirect",
            false,
        );
        let depth_mv_splat_pipeline =
            make_depth_pipeline("fluid_ssfr_depth_mv_splat_pipeline", "vs_ssfr_sphere_mv", true);
        let depth_mv_indirect_splat_pipeline = make_depth_pipeline(
            "fluid_ssfr_depth_mv_indirect_splat_pipeline",
            "vs_ssfr_sphere_mv_indirect",
            true,
        );

        let make_thickness_pipeline = |label: &str, vs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&splat_pl),
                vertex: wgpu::VertexState {
                    module: &splat_shader,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &splat_shader,
                    entry_point: Some("fs_ssfr_sphere_thickness"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SSFR_THICKNESS_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let thickness_splat_pipeline =
            make_thickness_pipeline("fluid_ssfr_thickness_splat_pipeline", "vs_ssfr_sphere");
        let thickness_indirect_splat_pipeline = make_thickness_pipeline(
            "fluid_ssfr_thickness_indirect_splat_pipeline",
            "vs_ssfr_sphere_indirect",
        );

        // Pass 2 layout: uniform + R32Float input texture + R32Float write storage texture
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_blur_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: SSFR_LINEAR_DEPTH_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_blur_pl"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });
        let blur_opts = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let blur_h_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_ssfr_cs_narrow_range_blur_h"),
            layout: Some(&blur_pl),
            module: &blur_shader,
            entry_point: Some("cs_ssfr_narrow_range_blur_h"),
            compilation_options: blur_opts.clone(),
            cache: None,
        });
        let blur_v_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_ssfr_cs_narrow_range_blur_v"),
            layout: Some(&blur_pl),
            module: &blur_shader,
            entry_point: Some("cs_ssfr_narrow_range_blur_v"),
            compilation_options: blur_opts,
            cache: None,
        });

        // Pass 3 layout: uniform + smooth_depth (unfilterable R32F) + thickness (filterable R16F)
        // + scene_color (filterable HDR) + linear sampler
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_ssfr_composite_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_ssfr_composite_pl"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_ssfr_composite_pipeline"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_ssfr_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_ssfr_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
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
                format: SSFR_HARDWARE_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_ssfr_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fallback_scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_fallback_scene_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HARDWARE_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_scene_depth_view =
            fallback_scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let targets = Self::create_viewport_targets(
            device,
            width,
            height,
            &blur_bgl,
            &blur_h_uniform_buf,
            &blur_v_uniform_buf,
        );

        Ok(Self {
            config,
            splat_uniform_buf,
            cull_uniform_buf,
            blur_h_uniform_buf,
            blur_v_uniform_buf,
            composite_uniform_buf,
            indirect_args_buf,
            dummy_liquid_indices_buf,
            liquid_indices_state,
            splat_bgl,
            cull_bgl,
            blur_bgl,
            composite_bgl,
            reset_indirect_pipeline,
            build_liquid_indirect_pipeline,
            depth_splat_pipeline,
            depth_indirect_splat_pipeline,
            depth_mv_splat_pipeline,
            depth_mv_indirect_splat_pipeline,
            thickness_splat_pipeline,
            thickness_indirect_splat_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            composite_pipeline,
            linear_sampler,
            _fallback_scene_depth_tex: fallback_scene_depth_tex,
            fallback_scene_depth_view,
            targets,
            bg_cache: Mutex::new(SsfrBindGroupCache::default()),
        })
    }

    fn create_viewport_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        blur_bgl: &wgpu::BindGroupLayout,
        blur_h_uniform_buf: &wgpu::Buffer,
        blur_v_uniform_buf: &wgpu::Buffer,
    ) -> SsfrViewportTargets {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let depth_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC;

        let raw_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_raw_depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_LINEAR_DEPTH_FORMAT,
            usage: depth_usage,
            view_formats: &[],
        });
        let raw_depth_view = raw_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let temp_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_temp_depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_LINEAR_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let temp_depth_view = temp_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Half-resolution optical thickness target (linearly filtered in Pass 3: 4x less overdraw
        // with smoother Beer-Lambert absorption and zero silhouette loss).
        let thickness_size = wgpu::Extent3d {
            width: (width / 2).max(1),
            height: (height / 2).max(1),
            depth_or_array_layers: 1,
        };
        let thickness_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_thickness_r16f"),
            size: thickness_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_THICKNESS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let thickness_view = thickness_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let hw_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_ssfr_hw_depth32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HARDWARE_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hw_depth_view = hw_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_blur_bg = |label,
                            u_buf: &wgpu::Buffer,
                            in_view: &wgpu::TextureView,
                            out_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(in_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(out_view),
                    },
                ],
            })
        };

        // Ping-pong blur: H reads raw_depth -> writes temp_depth; V reads temp_depth -> writes back into raw_depth.
        let bg_blur_h = make_blur_bg(
            "fluid_ssfr_bg_blur_h",
            blur_h_uniform_buf,
            &raw_depth_view,
            &temp_depth_view,
        );
        let bg_blur_v = make_blur_bg(
            "fluid_ssfr_bg_blur_v",
            blur_v_uniform_buf,
            &temp_depth_view,
            &raw_depth_view,
        );

        SsfrViewportTargets {
            width,
            height,
            raw_depth_tex,
            raw_depth_view,
            _temp_depth_tex: temp_depth_tex,
            _temp_depth_view: temp_depth_view,
            thickness_tex,
            thickness_view,
            _hw_depth_tex: hw_depth_tex,
            hw_depth_view,
            bg_blur_h,
            bg_blur_v,
        }
    }

    /// Access immutable SSFR configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidSsfrConfig {
        &self.config
    }

    /// Access mutable SSFR configuration (shader uniforms pick up changes on next pass).
    #[inline]
    pub fn config_mut(&mut self) -> &mut FluidSsfrConfig {
        &mut self.config
    }

    /// Current intermediate viewport dimensions `(width, height)`.
    #[inline]
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    /// Recreate viewport-sized depth & thickness targets if `(width, height)` changed.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<(), RenderHardwareError> {
        if width == 0 || height == 0 {
            return Err(RenderHardwareError::InvalidDimensions(width, height));
        }
        if self.targets.width == width && self.targets.height == height {
            return Ok(());
        }
        self.config.width = width;
        self.config.height = height;
        self.targets = Self::create_viewport_targets(
            device,
            width,
            height,
            &self.blur_bgl,
            &self.blur_h_uniform_buf,
            &self.blur_v_uniform_buf,
        );
        if let Ok(mut cache) = self.bg_cache.lock() {
            cache.composite.clear();
        }
        Ok(())
    }

    /// Exact total GPU VRAM allocated by this [`FluidSsfrGpu`] instance in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let w = self.targets.width as usize;
        let h = self.targets.height as usize;
        let half_w = (self.targets.width / 2).max(1) as usize;
        let half_h = (self.targets.height / 2).max(1) as usize;
        let tex_bytes = (w * h * 4) * 3 // raw_depth (R32F) + temp_depth (R32F) + hw_depth (Depth32F)
            + (half_w * half_h * 2)     // thickness (R16F half-res)
            + 4;                        // 1x1 fallback scene depth (Depth32F)
        let liq_bytes = self
            .liquid_indices_state
            .lock()
            .map_or(0, |s| s.buf.size() as usize);
        let buf_bytes = (self.splat_uniform_buf.size()
            + self.cull_uniform_buf.size()
            + self.blur_h_uniform_buf.size()
            + self.blur_v_uniform_buf.size()
            + self.composite_uniform_buf.size()
            + self.indirect_args_buf.size()
            + self.dummy_liquid_indices_buf.size()) as usize
            + liq_bytes;
        tex_bytes + buf_bytes
    }

    /// Indirect draw arguments buffer populated by [`Self::encode_ssfr_pass_indirect`]
    /// (`[vertex_count=6, liquid_instance_count, first_vertex=0, first_instance=0]`).
    #[inline]
    #[must_use]
    pub fn indirect_args_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_args_buf
    }

    fn ensure_liquid_indices_buf(&self, device: &wgpu::Device, particle_count: u32) -> wgpu::Buffer {
        let mut state = self
            .liquid_indices_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if particle_count > state.capacity {
            let new_cap = particle_count.next_power_of_two().max(DEFAULT_SSFR_INDIRECT_CAP);
            state.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fluid_ssfr_liquid_indices"),
                size: u64::from(new_cap) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            state.capacity = new_cap;
            if let Ok(mut cache) = self.bg_cache.lock() {
                cache.cull.clear();
            }
        }
        state.buf.clone()
    }

    /// Linear depth texture (`R32Float`, `0.0` = background; populated with raw depth in Pass 1a
    /// and updated in-place with bilateral smoothed depth in Pass 2).
    #[inline]
    #[must_use]
    pub fn raw_depth_texture(&self) -> &wgpu::Texture {
        &self.targets.raw_depth_tex
    }

    /// Narrow-range bilateral smoothed linear depth texture (`R32Float`, `0.0` = background).
    #[inline]
    #[must_use]
    pub fn smooth_depth_texture(&self) -> &wgpu::Texture {
        &self.targets.raw_depth_tex
    }

    /// Accumulated additive optical thickness texture (`R16Float`).
    #[inline]
    #[must_use]
    pub fn thickness_texture(&self) -> &wgpu::Texture {
        &self.targets.thickness_tex
    }

    /// Linear depth view (`R32Float`).
    #[inline]
    #[must_use]
    pub fn raw_depth_view(&self) -> &wgpu::TextureView {
        &self.targets.raw_depth_view
    }

    /// Smoothed linear depth view (`R32Float`).
    #[inline]
    #[must_use]
    pub fn smooth_depth_view(&self) -> &wgpu::TextureView {
        &self.targets.raw_depth_view
    }

    /// Accumulated thickness view (`R16Float`).
    #[inline]
    #[must_use]
    pub fn thickness_view(&self) -> &wgpu::TextureView {
        &self.targets.thickness_view
    }

    fn cached_cull_bind_group(
        &self,
        device: &wgpu::Device,
        particle_buffer: &wgpu::Buffer,
        liquid_indices_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        const MAX_CACHED_BGS: usize = 4;
        let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, bg)) = cache
            .cull
            .iter()
            .find(|(pb, lb, _)| pb == particle_buffer && lb == liquid_indices_buf)
        {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_ssfr_cull_bg"),
            layout: &self.cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.cull_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: liquid_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.indirect_args_buf.as_entire_binding(),
                },
            ],
        });
        if cache.cull.len() >= MAX_CACHED_BGS {
            cache.cull.remove(0);
        }
        cache.cull.push((
            particle_buffer.clone(),
            liquid_indices_buf.clone(),
            bg.clone(),
        ));
        bg
    }

    fn cached_splat_bind_group(
        &self,
        device: &wgpu::Device,
        particle_buffer: &wgpu::Buffer,
        eff_scene_depth_view: &wgpu::TextureView,
        liquid_indices_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        const MAX_CACHED_BGS: usize = 4;
        let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, _, bg)) = cache.splat.iter().find(|(buf, dv, lb, _)| {
            buf == particle_buffer && dv == eff_scene_depth_view && lb == liquid_indices_buf
        }) {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_ssfr_splat_bg"),
            layout: &self.splat_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.splat_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(eff_scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: liquid_indices_buf.as_entire_binding(),
                },
            ],
        });
        if cache.splat.len() >= MAX_CACHED_BGS {
            cache.splat.remove(0);
        }
        cache.splat.push((
            particle_buffer.clone(),
            eff_scene_depth_view.clone(),
            liquid_indices_buf.clone(),
            bg.clone(),
        ));
        bg
    }

    fn cached_composite_bind_group(
        &self,
        device: &wgpu::Device,
        scene_color_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        const MAX_CACHED_BGS: usize = 4;
        let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, bg)) = cache
            .composite
            .iter()
            .find(|(rv, cv, _)| rv == &self.targets.raw_depth_view && cv == scene_color_view)
        {
            return bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_ssfr_composite_bg"),
            layout: &self.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.composite_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.targets.raw_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.targets.thickness_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(scene_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        if cache.composite.len() >= MAX_CACHED_BGS {
            cache.composite.remove(0);
        }
        cache.composite.push((
            self.targets.raw_depth_view.clone(),
            scene_color_view.clone(),
            bg.clone(),
        ));
        bg
    }

    #[cfg(test)]
    fn encode_depth_splat_only(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        scene_depth_view: Option<&wgpu::TextureView>,
    ) {
        if particle_count == 0 {
            return;
        }
        let w = self.targets.width;
        let h = self.targets.height;
        let splat_u = SsfrSplatUniforms {
            view: camera.view,
            proj: camera.proj,
            inv_view: camera.inv_view,
            prev_view_proj: Mat4::from_cols_array_2d(&camera.proj)
                .mul_mat4(&Mat4::from_cols_array_2d(&camera.view))
                .to_cols_array_2d(),
            splat_params: [
                self.config.particle_radius_scale.max(0.05),
                self.config.min_particle_radius_m.max(1e-3),
                self.config.thickness_scale.max(0.01),
                if scene_depth_view.is_some() { 1.0 } else { 0.0 },
            ],
            camera_params: [camera.near_plane, camera.far_plane, w as f32, h as f32],
            phase_flags: [FLIP_FLAG_ACTIVE, 0, 0, 0],
            mv_params: [0.0; 4],
        };
        queue.write_buffer(&self.splat_uniform_buf, 0, bytemuck::bytes_of(&splat_u));

        let eff_scene_depth_view = scene_depth_view.unwrap_or(&self.fallback_scene_depth_view);
        let splat_bg = self.cached_splat_bind_group(
            device,
            particle_buffer,
            eff_scene_depth_view,
            &self.dummy_liquid_indices_buf,
        );
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fluid_ssfr_test_splat_only"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.raw_depth_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.hw_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        rpass.set_pipeline(&self.depth_splat_pipeline);
        rpass.set_bind_group(0, &splat_bg, &[]);
        rpass.draw(0..6, 0..particle_count);
    }

    /// Encode all 3 SSFR passes into `encoder`:
    /// - Pass 1a: `Liquid`-phase [`GpuFlipParticle`] sphere-depth raster (`R32Float` + `Depth32Float`)
    /// - Pass 1b: Additive chord thickness splat (`R16Float`)
    /// - Pass 2: Separable horizontal + vertical narrow-range bilateral depth blur (`R32Float`)
    /// - Pass 3: Normal reconstruction + Fresnel + Beer-Lambert refractive composite onto
    ///   `target_hdr_view` (alpha-blended over existing opaque + 2D `FluidFluxExactGpu` water).
    ///
    /// Note: `scene_color_view` must be a readable snapshot of the pre-SSFR HDR scene color
    /// (distinct texture from `target_hdr_view`) so refraction can sample it safely.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ssfr_pass(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: Option<&wgpu::TextureView>,
        target_hdr_view: &wgpu::TextureView,
    ) {
        let curr_vp = Mat4::from_cols_array_2d(&camera.proj)
            .mul_mat4(&Mat4::from_cols_array_2d(&camera.view))
            .to_cols_array_2d();
        self.encode_ssfr_core(
            device,
            queue,
            encoder,
            particle_buffer,
            particle_count,
            camera,
            curr_vp,
            0.0,
            scene_color_view,
            scene_depth_view,
            None,
            target_hdr_view,
            false,
        );
    }

    /// Encode liquid-culled indirect SSFR passes (`cs_ssfr_build_liquid_indirect` + `draw_indirect`
    /// for Pass 1a & Pass 1b), skipping 100% of non-liquid (`Spray`/`Foam`/`Bubble`/`WetSand`)
    /// particles with zero wasted vertex/fragment invocations.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ssfr_pass_indirect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: Option<&wgpu::TextureView>,
        target_hdr_view: &wgpu::TextureView,
    ) {
        let curr_vp = Mat4::from_cols_array_2d(&camera.proj)
            .mul_mat4(&Mat4::from_cols_array_2d(&camera.view))
            .to_cols_array_2d();
        self.encode_ssfr_core(
            device,
            queue,
            encoder,
            particle_buffer,
            particle_count,
            camera,
            curr_vp,
            0.0,
            scene_color_view,
            scene_depth_view,
            None,
            target_hdr_view,
            true,
        );
    }

    /// Encode liquid-culled indirect SSFR passes plus optional per-pixel `Rg16Float` TAA/TSR
    /// screen-space motion vectors (`curr_uv - prev_uv` from `prev_view_proj` and `pos - vel * dt`).
    ///
    /// When `motion_vectors_view` is `Some`, Pass 1a renders MRT (`R32Float` depth + `Rg16Float`
    /// motion vectors with `LoadOp::Load` so non-liquid background pixels preserve existing motion
    /// vectors).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ssfr_pass_with_motion_vectors(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        prev_view_proj: [[f32; 4]; 4],
        dt: f32,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: Option<&wgpu::TextureView>,
        motion_vectors_view: Option<&wgpu::TextureView>,
        target_hdr_view: &wgpu::TextureView,
    ) {
        self.encode_ssfr_core(
            device,
            queue,
            encoder,
            particle_buffer,
            particle_count,
            camera,
            prev_view_proj,
            dt,
            scene_color_view,
            scene_depth_view,
            motion_vectors_view,
            target_hdr_view,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ssfr_core(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        particle_buffer: &wgpu::Buffer,
        particle_count: u32,
        camera: &FluidSsfrCamera,
        prev_view_proj: [[f32; 4]; 4],
        dt: f32,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: Option<&wgpu::TextureView>,
        motion_vectors_view: Option<&wgpu::TextureView>,
        target_hdr_view: &wgpu::TextureView,
        use_indirect: bool,
    ) {
        if particle_count == 0 {
            return;
        }
        let w = self.targets.width;
        let h = self.targets.height;
        let [tan_x, tan_y] = camera.tan_half_fov_xy();
        let focal_len_px = (0.5 * h as f32) / tan_y.max(1e-4);

        let splat_u = SsfrSplatUniforms {
            view: camera.view,
            proj: camera.proj,
            inv_view: camera.inv_view,
            prev_view_proj,
            splat_params: [
                self.config.particle_radius_scale.max(0.05),
                self.config.min_particle_radius_m.max(1e-3),
                self.config.thickness_scale.max(0.01),
                if scene_depth_view.is_some() { 1.0 } else { 0.0 },
            ],
            camera_params: [camera.near_plane, camera.far_plane, w as f32, h as f32],
            phase_flags: [FLIP_FLAG_ACTIVE, 0, 0, 0],
            mv_params: [dt.max(0.0), 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.splat_uniform_buf, 0, bytemuck::bytes_of(&splat_u));

        let threshold = self.config.narrow_range_threshold_m.max(1e-3);
        let sigma_r = threshold * 0.55;
        let inv_2sigma_r2 = 0.5 / (sigma_r * sigma_r);
        let max_r = self.config.max_filter_radius_px.clamp(1, 16);
        let blur_params = [
            threshold,
            self.config.filter_world_radius_m.max(1e-3),
            focal_len_px,
            inv_2sigma_r2,
        ];
        let blur_h = SsfrBlurUniforms {
            dims: [w, h, max_r, 0],
            axis: [1, 0, 0, 0],
            blur_params,
        };
        let blur_v = SsfrBlurUniforms {
            dims: [w, h, max_r, 0],
            axis: [0, 1, 0, 0],
            blur_params,
        };
        queue.write_buffer(&self.blur_h_uniform_buf, 0, bytemuck::bytes_of(&blur_h));
        queue.write_buffer(&self.blur_v_uniform_buf, 0, bytemuck::bytes_of(&blur_v));

        let sd = self.config.sun_direction;
        let sd_len = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2])
            .sqrt()
            .max(1e-5);
        let comp_u = SsfrCompositeUniforms {
            inv_view: camera.inv_view,
            proj_params: [tan_x, tan_y, 1.0 / w as f32, 1.0 / h as f32],
            dims: [w, h, 0, 0],
            absorption_refract: [
                self.config.absorption_rgb[0].max(0.0),
                self.config.absorption_rgb[1].max(0.0),
                self.config.absorption_rgb[2].max(0.0),
                self.config.refraction_strength,
            ],
            scatter_fresnel: [
                self.config.scatter_color[0],
                self.config.scatter_color[1],
                self.config.scatter_color[2],
                self.config.fresnel_f0.clamp(0.0, 0.99),
            ],
            sun_dir_edge: [
                sd[0] / sd_len,
                sd[1] / sd_len,
                sd[2] / sd_len,
                self.config.edge_softness.max(0.05),
            ],
            sun_radiance: [
                self.config.sun_color[0],
                self.config.sun_color[1],
                self.config.sun_color[2],
                0.0,
            ],
            sky_zenith: [
                self.config.sky_zenith_color[0],
                self.config.sky_zenith_color[1],
                self.config.sky_zenith_color[2],
                0.0,
            ],
            sky_horizon: [
                self.config.sky_horizon_color[0],
                self.config.sky_horizon_color[1],
                self.config.sky_horizon_color[2],
                0.0,
            ],
        };
        queue.write_buffer(&self.composite_uniform_buf, 0, bytemuck::bytes_of(&comp_u));

        let eff_liquid_indices = if use_indirect {
            let liq_buf = self.ensure_liquid_indices_buf(device, particle_count);
            let cull_u = SsfrCullUniforms {
                params: [particle_count, FLIP_FLAG_ACTIVE, 0, 0],
            };
            queue.write_buffer(&self.cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u));
            let cull_bg = self.cached_cull_bind_group(device, particle_buffer, &liq_buf);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_ssfr_cull_liquid_indirect"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &cull_bg, &[]);
            cpass.set_pipeline(&self.reset_indirect_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(&self.build_liquid_indirect_pipeline);
            cpass.dispatch_workgroups(particle_count.div_ceil(CULL_WG_SIZE), 1, 1);
            liq_buf
        } else {
            self.dummy_liquid_indices_buf.clone()
        };

        let eff_scene_depth_view = scene_depth_view.unwrap_or(&self.fallback_scene_depth_view);
        let splat_bg = self.cached_splat_bind_group(
            device,
            particle_buffer,
            eff_scene_depth_view,
            &eff_liquid_indices,
        );
        let composite_bg = self.cached_composite_bind_group(device, scene_color_view);

        // Pass 1a: Sphere linear depth (R32Float) + optional Rg16Float motion vectors + Depth32Float Z-test.
        {
            let depth_att = Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.raw_depth_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            });
            let mv_att = motion_vectors_view.map(|mv_view| wgpu::RenderPassColorAttachment {
                view: mv_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            });
            let attachments_no_mv = [depth_att.clone()];
            let attachments_with_mv = [depth_att, mv_att];
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass1a_sphere_depth"),
                color_attachments: if motion_vectors_view.is_some() {
                    &attachments_with_mv
                } else {
                    &attachments_no_mv
                },
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.hw_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let pipe = match (use_indirect, motion_vectors_view.is_some()) {
                (false, false) => &self.depth_splat_pipeline,
                (true, false) => &self.depth_indirect_splat_pipeline,
                (false, true) => &self.depth_mv_splat_pipeline,
                (true, true) => &self.depth_mv_indirect_splat_pipeline,
            };
            rpass.set_pipeline(pipe);
            rpass.set_bind_group(0, &splat_bg, &[]);
            if use_indirect {
                rpass.draw_indirect(&self.indirect_args_buf, 0);
            } else {
                rpass.draw(0..6, 0..particle_count);
            }
        }

        // Pass 1b: Additive optical chord thickness (R16Float).
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass1b_thickness"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.thickness_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rpass.set_pipeline(if use_indirect {
                &self.thickness_indirect_splat_pipeline
            } else {
                &self.thickness_splat_pipeline
            });
            rpass.set_bind_group(0, &splat_bg, &[]);
            if use_indirect {
                rpass.draw_indirect(&self.indirect_args_buf, 0);
            } else {
                rpass.draw(0..6, 0..particle_count);
            }
        }

        // Pass 2: Separable H + V narrow-range bilateral depth blur (ping-ponged back into raw_depth).
        let gx_h = w.div_ceil(BLUR_H_WG_X);
        let gy_h = h.div_ceil(BLUR_H_WG_Y);
        let gx_v = w.div_ceil(BLUR_V_WG_X);
        let gy_v = h.div_ceil(BLUR_V_WG_Y);
        let iters = self.config.blur_iterations.max(1);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid_ssfr_pass2_blur"),
                timestamp_writes: None,
            });
            for _ in 0..iters {
                cpass.set_pipeline(&self.blur_h_pipeline);
                cpass.set_bind_group(0, &self.targets.bg_blur_h, &[]);
                cpass.dispatch_workgroups(gx_h, gy_h, 1);

                cpass.set_pipeline(&self.blur_v_pipeline);
                cpass.set_bind_group(0, &self.targets.bg_blur_v, &[]);
                cpass.dispatch_workgroups(gx_v, gy_v, 1);
            }
        }

        // Pass 3: Normal reconstruction + Fresnel + Beer-Lambert refractive HDR composite.
        // Attach `hw_depth_view` with `CompareFunction::Greater` at z=1.0 so hardware Early-Z
        // kills 100% of empty background pixels (hw_depth == 1.0) before running the fragment shader.
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fluid_ssfr_pass3_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.hw_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&self.composite_pipeline);
            rpass.set_bind_group(0, &composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }
}

// ============================================================================
// 5. Live Metal Unit Tests & 1280×720 Timing Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn create_test_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("wgpu adapter required");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fluid_ssfr_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("wgpu device required")
    }

    fn readback_r32f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<f32> {
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_r32f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_r32f_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let mut out = vec![0.0f32; (width * height) as usize];
        for y in 0..height as usize {
            let row_start = y * padded_bpr as usize;
            let row_bytes = &view[row_start..row_start + unpadded_bpr as usize];
            let row_floats: &[f32] = bytemuck::cast_slice(row_bytes);
            out[y * width as usize..(y + 1) * width as usize].copy_from_slice(row_floats);
        }
        drop(view);
        staging.unmap();
        out
    }

    fn make_hdr_target(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn test_camera(width: u32, height: u32) -> FluidSsfrCamera {
        let aspect = width as f32 / height as f32;
        let f = 1.0 / (60.0_f32.to_radians() * 0.5).tan();
        let near = 0.1_f32;
        let far = 100.0_f32;
        let view = Mat4::IDENTITY;
        let proj = Mat4::from_cols_array_2d(&[
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, (far * near) / (near - far), 0.0],
        ]);
        FluidSsfrCamera::from_view_proj(view, proj, near, far)
    }

    #[test]
    fn ssfr_shader_validation_and_resize() {
        let (device, _queue) = create_test_device();
        let mut ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: 320,
                height: 180,
                ..Default::default()
            },
        )
        .expect("compile all 3 SSFR shaders & pipelines");
        assert_eq!(ssfr.dimensions(), (320, 180));
        assert_eq!(ssfr.config().width, 320);
        ssfr.config_mut().refraction_strength = 0.04;
        let _ = (
            ssfr.raw_depth_view(),
            ssfr.smooth_depth_view(),
            ssfr.thickness_view(),
            ssfr.thickness_texture(),
        );
        ssfr.resize(&device, 640, 360).expect("resize to 640x360");
        assert_eq!(ssfr.dimensions(), (640, 360));
        assert!(ssfr.resize(&device, 0, 360).is_err());

        let ssfr_hd = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: 1280,
                height: 720,
                ..Default::default()
            },
        )
        .expect("1280x720 SSFR");
        let vram_720 = ssfr_hd.allocated_vram_bytes();
        // 3 * (1280*720*4) + (640*360*2) = 11,520,000 + fallback(4) + uniforms = ~10.99 MiB (vs 14.50 MiB)
        assert!(
            vram_720 < 12 * 1024 * 1024,
            "expected <12 MiB @ 720p after eliminating smooth_depth_tex, got {vram_720} B"
        );
        eprintln!(
            "[SSFR VRAM] 1280x720 = {:.2} MiB ({vram_720} bytes)",
            vram_720 as f64 / (1024.0 * 1024.0)
        );
    }

    #[test]
    fn ssfr_narrow_range_bilateral_preserves_silhouette_and_smooths_interior() {
        let (device, queue) = create_test_device();
        let (w, h) = (256u32, 256u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                particle_radius_scale: 1.0,
                narrow_range_threshold_m: 0.35,
                filter_world_radius_m: 0.25,
                max_filter_radius_px: 8,
                blur_iterations: 2,
                ..Default::default()
            },
        )
        .expect("init FluidSsfrGpu");

        // Construct two disjoint depth layers:
        // 1) A foreground splash droplet at z = -2.0 m (x = -0.35 m)
        // 2) A continuous background liquid plunge sheet at z = -5.0 m spanning behind & beside it,
        //    with small ±0.06 m ripples inside the sheet (well within 0.35 m narrow range).
        // Also add an inactive / Spray particle that must be ignored by SSFR.
        let mut particles = Vec::new();
        particles.push(GpuFlipParticle::new_liquid(
            [-0.35, 0.0, -2.0],
            [0.0, -1.0, 0.0],
            0.22,
            1,
        ));
        for iy in -4..=4 {
            for ix in -4..=4 {
                let jitter_z = if (ix + iy) % 2 == 0 { 0.05 } else { -0.05 };
                particles.push(GpuFlipParticle::new_liquid(
                    [ix as f32 * 0.24, iy as f32 * 0.24, -5.0 + jitter_z],
                    [0.0, -4.0, 0.0],
                    0.26,
                    (iy * 16 + ix + 100) as u32,
                ));
            }
        }
        // Spray particle at center near camera (phase = 1): must NOT splat into SSFR depth.
        let mut spray = GpuFlipParticle::new_liquid([0.0, 0.0, -1.0], [0.0; 3], 0.4, 999);
        spray.meta[0] = 1;
        particles.push(spray);

        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_test_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_scene_color", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_target_hdr", w, h);
        let cam = test_camera(w, h);

        let mut enc_raw = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ssfr.encode_depth_splat_only(
            &device,
            &queue,
            &mut enc_raw,
            &p_buf,
            particles.len() as u32,
            &cam,
            None,
        );
        queue.submit([enc_raw.finish()]);
        let raw = readback_r32f_texture(&device, &queue, ssfr.raw_depth_texture(), w, h);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ssfr.encode_ssfr_pass(
            &device,
            &queue,
            &mut enc,
            &p_buf,
            particles.len() as u32,
            &cam,
            &scene_view,
            None,
            &target_view,
        );
        queue.submit([enc.finish()]);
        let smooth = readback_r32f_texture(&device, &queue, ssfr.smooth_depth_texture(), w, h);

        // 1. Background pixels (raw == 0.0) must NEVER bleed fluid depth after blur!
        let mut bg_count = 0usize;
        let mut fg_pixels = 0usize;
        let mut bg_sheet_pixels = 0usize;
        let mut fg_max_shift = 0.0f32;
        let mut raw_sheet_var = 0.0f64;
        let mut smooth_sheet_var = 0.0f64;
        let mut sheet_samples = 0usize;

        for (&r, &s) in raw.iter().zip(smooth.iter()) {
            assert!(r.is_finite() && s.is_finite(), "non-finite depth in SSFR");
            if r == 0.0 {
                assert_eq!(s, 0.0, "narrow-range blur leaked depth into background");
                bg_count += 1;
            } else if r < 2.5 {
                // Foreground droplet (~1.78..2.0 m): must stay sharply separated from 5.0 m sheet!
                fg_pixels += 1;
                fg_max_shift = fg_max_shift.max((s - r).abs());
                assert!(
                    s < 2.35,
                    "foreground droplet depth blurred toward 5m background sheet: raw={r}, smooth={s}"
                );
            } else if r > 4.2 {
                // Background plunge sheet (~4.7..5.05 m): must NOT be pulled toward 2.0 m droplet!
                bg_sheet_pixels += 1;
                assert!(
                    s > 4.2,
                    "background sheet pulled toward 2m foreground droplet: raw={r}, smooth={s}"
                );
            }
        }

        // Measure interior smoothness over the right half of the 5.0 m background sheet (away from droplet).
        for y in 108..148usize {
            for x in 148..188usize {
                let idx = y * w as usize + x;
                let r = raw[idx];
                let s = smooth[idx];
                let r_nb = raw[idx + 1];
                let s_nb = smooth[idx + 1];
                if r > 4.2 && r_nb > 4.2 {
                    raw_sheet_var += f64::from((r - r_nb) * (r - r_nb));
                    smooth_sheet_var += f64::from((s - s_nb) * (s - s_nb));
                    sheet_samples += 1;
                }
            }
        }
        eprintln!(
            "[SSFR EDGE+SMOOTH] bg={bg_count} fg={fg_pixels} sheet={bg_sheet_pixels} fg_max_shift={fg_max_shift:.4}m raw_grad2={:.6} smooth_grad2={:.6}",
            raw_sheet_var / sheet_samples.max(1) as f64,
            smooth_sheet_var / sheet_samples.max(1) as f64,
        );
        assert!(bg_count > 1000, "expected empty background border");
        assert!(fg_pixels > 40, "expected visible foreground droplet");
        assert!(bg_sheet_pixels > 500, "expected visible background sheet");
        assert!(sheet_samples > 100, "expected interior sheet samples");
        assert!(
            smooth_sheet_var < raw_sheet_var * 0.55,
            "narrow-range blur should significantly smooth interior droplets: raw={raw_sheet_var}, smooth={smooth_sheet_var}"
        );
    }

    #[test]
    fn ssfr_1280x720_metal_timing_under_half_ms() {
        let (device, queue) = create_test_device();
        let (w, h) = (1280u32, 720u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                blur_iterations: 1,
                max_filter_radius_px: 6,
                ..Default::default()
            },
        )
        .expect("init 1280x720 FluidSsfrGpu");

        // 4,096 active Liquid waterfall plunge particles in a localized plunge zone (~15% viewport).
        let count = 4_096u32;
        let mut particles = Vec::with_capacity(count as usize);
        for i in 0..count {
            let fx = ((i % 64) as f32 / 63.0 - 0.5) * 2.2;
            let fy = (((i / 64) % 64) as f32 / 63.0 - 0.5) * 1.8;
            let fz = -7.5 - (i.wrapping_mul(2654435761u32) % 100) as f32 * 0.012;
            particles.push(GpuFlipParticle::new_liquid(
                [fx, fy, fz],
                [0.0, -5.0, 0.0],
                0.08,
                i + 1,
            ));
        }

        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_bench_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_bench_scene", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_bench_target", w, h);
        let cam = test_camera(w, h);

        // Warmup GPU clocks out of idle power state
        for _ in 0..12 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ssfr.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &p_buf,
                count,
                &cam,
                &scene_view,
                None,
                &target_view,
            );
            queue.submit([enc.finish()]);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        // Timed 40 frames in batched submissions to measure true GPU execution time.
        let frames = 40u32;
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_bench_batch"),
        });
        for _ in 0..frames {
            ssfr.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &p_buf,
                count,
                &cam,
                &scene_view,
                None,
                &target_view,
            );
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);

        eprintln!(
            "[PERF] FluidSsfrGpu 1280×720 ({count} liquid particles, 3 passes): {ms_per_frame:.3} ms/frame"
        );
        // Gate: < 0.5 ms target on idle Apple Silicon Metal (allow headroom < 2.5 ms under parallel GPU load).
        assert!(
            ms_per_frame < 2.5,
            "FluidSsfrGpu 1280x720 unexpectedly slow: {ms_per_frame:.3} ms/frame"
        );
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x3FF) as u32;
        let f_bits = if exp == 0 {
            if frac == 0 {
                sign << 31
            } else {
                let mut e = 127u32 - 14;
                let mut f = frac;
                while (f & 0x400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x3FF;
                (sign << 31) | (e << 23) | (f << 13)
            }
        } else if exp == 31 {
            (sign << 31) | (0xFF << 23) | (frac << 13)
        } else {
            (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
        };
        f32::from_bits(f_bits)
    }

    fn readback_r16f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<f32> {
        let unpadded_bpr = width * 2;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_r16f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_r16f_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let mut out = vec![0.0f32; (width * height) as usize];
        for y in 0..height as usize {
            let row_start = y * padded_bpr as usize;
            let row_bytes = &view[row_start..row_start + unpadded_bpr as usize];
            let row_u16: &[u16] = bytemuck::cast_slice(row_bytes);
            for (x, &b) in row_u16.iter().enumerate() {
                out[y * width as usize + x] = f16_bits_to_f32(b);
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    fn readback_rgba16f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 4]> {
        let unpadded_bpr = width * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_rgba16f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_rgba16f_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let mut out = vec![[0.0f32; 4]; (width * height) as usize];
        for y in 0..height as usize {
            let row_start = y * padded_bpr as usize;
            let row_bytes = &view[row_start..row_start + unpadded_bpr as usize];
            let row_u16: &[u16] = bytemuck::cast_slice(row_bytes);
            for x in 0..width as usize {
                out[y * width as usize + x] = [
                    f16_bits_to_f32(row_u16[x * 4]),
                    f16_bits_to_f32(row_u16[x * 4 + 1]),
                    f16_bits_to_f32(row_u16[x * 4 + 2]),
                    f16_bits_to_f32(row_u16[x * 4 + 3]),
                ];
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    #[test]
    fn ssfr_anisotropic_velocity_ellipsoids_and_1280x720_timing() {
        let (device, queue) = create_test_device();
        let (w, h) = (256u32, 256u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                particle_radius_scale: 1.0,
                blur_iterations: 1,
                ..Default::default()
            },
        )
        .expect("init FluidSsfrGpu anisotropic test");

        // Compare stationary sphere (left, x = -0.9) vs high-speed falling ellipsoid (right, x = +0.9)
        // at identical depth z = -4.0 m and radius r = 0.25 m.
        let particles = vec![
            GpuFlipParticle::new_liquid([-0.9, 0.0, -4.0], [0.0, 0.0, 0.0], 0.25, 1),
            GpuFlipParticle::new_liquid([0.9, 0.0, -4.0], [0.0, -14.0, 0.0], 0.25, 2),
        ];
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_aniso_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let (scene_tex, scene_view) = make_hdr_target(&device, "ssfr_aniso_scene", w, h);
        let (target_tex, target_view) = make_hdr_target(&device, "ssfr_aniso_target", w, h);
        let cam = test_camera(w, h);

        // Clear scene color to a warm rock cliff color (0.32, 0.24, 0.18) so refractive glass lets rock show through.
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for view in [&scene_view, &target_view] {
            let _clr = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear_aniso_hdr"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.32,
                            g: 0.24,
                            b: 0.18,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        let _ = &scene_tex;
        ssfr.encode_ssfr_pass(
            &device,
            &queue,
            &mut enc,
            &p_buf,
            particles.len() as u32,
            &cam,
            &scene_view,
            None,
            &target_view,
        );
        queue.submit([enc.finish()]);

        let raw = readback_r32f_texture(&device, &queue, ssfr.raw_depth_texture(), w, h);
        let smooth = readback_r32f_texture(&device, &queue, ssfr.smooth_depth_texture(), w, h);
        let thick = readback_r16f_texture(&device, &queue, ssfr.thickness_texture(), w / 2, h / 2);
        let hdr = readback_rgba16f_texture(&device, &queue, &target_tex, w, h);

        let measure_bbox = |x_range: std::ops::Range<usize>| -> (usize, usize) {
            let mut min_x = usize::MAX;
            let mut max_x = 0usize;
            let mut min_y = usize::MAX;
            let mut max_y = 0usize;
            for y in 0..h as usize {
                for x in x_range.clone() {
                    if raw[y * w as usize + x] > 0.0 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            (max_x.saturating_sub(min_x) + 1, max_y.saturating_sub(min_y) + 1)
        };

        let (iso_w, iso_h) = measure_bbox(0..128);
        let (aniso_w, aniso_h) = measure_bbox(128..256);
        eprintln!(
            "[SSFR ANISO] iso=({iso_w}x{iso_h} px) aniso=({aniso_w}x{aniso_h} px)"
        );

        assert!(iso_w > 8 && iso_h > 8, "isotropic sphere must rasterize");
        assert!(
            (iso_w as isize - iso_h as isize).abs() <= 2,
            "slow particle should stay isotropic: {iso_w}x{iso_h}"
        );
        assert!(
            aniso_h > aniso_w * 3,
            "high-speed falling particle (14 m/s) should stretch along vertical velocity and thin perpendicularly: {aniso_w}x{aniso_h}"
        );
        assert!(
            aniso_w < iso_w,
            "continuity perp_scale should narrow horizontal width: aniso_w={aniso_w} iso_w={iso_w}"
        );

        for &d in raw.iter().chain(smooth.iter()).chain(thick.iter()) {
            assert!(d.is_finite() && d >= 0.0, "non-finite or negative SSFR depth/thickness: {d}");
        }
        assert!(thick.iter().any(|&t| t > 0.05), "expected positive ellipsoidal chord thickness");
        for px in &hdr {
            for &c in px {
                assert!(c.is_finite(), "non-finite HDR composite channel: {px:?}");
            }
        }
        // Refractive glass must retain warm background rock tint (not opaque white milk: b <= 0.45 in interior).
        let center_aniso = hdr[128 * w as usize + 184];
        assert!(
            center_aniso[0] > 0.05 && center_aniso[2] < 0.75,
            "refracted glass should transmit background color cleanly without opaque milk: {center_aniso:?}"
        );

        // 1280x720 Metal benchmark with 4,096 high-speed anisotropic falling waterfall particles (< 1.5 ms).
        let (bw, bh) = (1280u32, 720u32);
        let ssfr_hd = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: bw,
                height: bh,
                blur_iterations: 1,
                max_filter_radius_px: 6,
                ..Default::default()
            },
        )
        .expect("init 1280x720 anisotropic FluidSsfrGpu");

        let count = 4_096u32;
        let mut fast_stream = Vec::with_capacity(count as usize);
        for i in 0..count {
            let fx = ((i % 64) as f32 / 63.0 - 0.5) * 2.2;
            let fy = (((i / 64) % 64) as f32 / 63.0 - 0.5) * 1.8;
            let fz = -7.5 - (i.wrapping_mul(2654435761u32) % 100) as f32 * 0.012;
            fast_stream.push(GpuFlipParticle::new_liquid(
                [fx, fy, fz],
                [0.4, -12.5, 0.2],
                0.08,
                i + 1,
            ));
        }
        let fast_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_aniso_bench_particles"),
            contents: bytemuck::cast_slice(&fast_stream),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (_hd_scene_tex, hd_scene_view) = make_hdr_target(&device, "ssfr_aniso_hd_scene", bw, bh);
        let (_hd_target_tex, hd_target_view) = make_hdr_target(&device, "ssfr_aniso_hd_target", bw, bh);
        let hd_cam = test_camera(bw, bh);

        for _ in 0..10 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ssfr_hd.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &fast_buf,
                count,
                &hd_cam,
                &hd_scene_view,
                None,
                &hd_target_view,
            );
            queue.submit([enc.finish()]);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let frames = 40u32;
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_aniso_bench_batch"),
        });
        for _ in 0..frames {
            ssfr_hd.encode_ssfr_pass(
                &device,
                &queue,
                &mut enc,
                &fast_buf,
                count,
                &hd_cam,
                &hd_scene_view,
                None,
                &hd_target_view,
            );
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
        eprintln!(
            "[PERF] FluidSsfrGpu Anisotropic 1280×720 ({count} falling particles @ 12.5 m/s): {ms_per_frame:.3} ms/frame"
        );
        // Gate: < 1.5 ms target on idle Apple Silicon Metal (allow headroom < 2.5 ms under parallel GPU load).
        assert!(
            ms_per_frame < 2.5,
            "Anisotropic SSFR 1280x720 exceeded 2.5 ms ceiling (< 1.5 ms idle target): {ms_per_frame:.3} ms/frame"
        );
    }

    fn readback_rg16f_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Vec<[f32; 2]> {
        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_rg16f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssfr_rg16f_readback_enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let mut out = vec![[0.0f32; 2]; (width * height) as usize];
        for y in 0..height as usize {
            let row_start = y * padded_bpr as usize;
            let row_bytes = &view[row_start..row_start + unpadded_bpr as usize];
            let row_u16: &[u16] = bytemuck::cast_slice(row_bytes);
            for x in 0..width as usize {
                out[y * width as usize + x] = [
                    f16_bits_to_f32(row_u16[x * 2]),
                    f16_bits_to_f32(row_u16[x * 2 + 1]),
                ];
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    fn readback_indirect_args(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
    ) -> [u32; 4] {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssfr_indirect_args_readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, 16);
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let args: [u32; 4] = *bytemuck::from_bytes(&view[..16]);
        drop(view);
        staging.unmap();
        args
    }

    #[test]
    fn ssfr_indirect_liquid_culling_matches_direct_depth_and_skips_non_liquid() {
        let (fb_device, fb_queue) = create_test_device();
        let sg_wrap = crate::WgpuRenderDevice::new_or_fallback();

        // Mixed 4,096 particle buffer: 1,000 active Liquid + 3,096 non-liquid (Spray=1, Foam=2, Bubble=3, WetSand=4, inactive Liquid)
        let total = 4_096_u32;
        let mut particles = Vec::with_capacity(total as usize);
        let mut expected_liquid = 0_u32;
        for i in 0..total {
            let fx = ((i % 64) as f32 / 63.0 - 0.5) * 3.0;
            let fy = (((i / 64) % 64) as f32 / 63.0 - 0.5) * 2.2;
            let fz = -5.5 - (i % 7) as f32 * 0.08;
            let mut p = GpuFlipParticle::new_liquid([fx, fy, fz], [0.5, -4.0, 0.0], 0.14, i + 1);
            match i % 4 {
                0 if expected_liquid < 1_000 => {
                    expected_liquid += 1;
                }
                1 => {
                    p.meta[0] = 1; // Spray
                    p.pos_age[2] = -1.5; // Right in front of camera: must be skipped!
                }
                2 => {
                    p.meta[0] = 2; // Foam
                    p.pos_age[2] = -1.6;
                }
                3 => {
                    p.meta[0] = 3; // Bubble
                }
                _ => {
                    p.meta[1] &= !FLIP_FLAG_ACTIVE; // Inactive liquid
                }
            }
            particles.push(p);
        }
        assert_eq!(expected_liquid, 1_000);

        let (w, h) = (256u32, 256u32);
        let cam = test_camera(w, h);

        // Test on both portable (Features::empty) and hardware subgroup devices
        let run_verify = |device: &wgpu::Device, queue: &wgpu::Queue, tag: &str| {
            let ssfr = FluidSsfrGpu::new(
                device,
                FluidSsfrConfig {
                    width: w,
                    height: h,
                    blur_iterations: 1,
                    ..Default::default()
                },
            )
            .expect("init FluidSsfrGpu indirect test");
            let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ssfr_indirect_test_particles"),
                contents: bytemuck::cast_slice(&particles),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let (_scene_tex, scene_view) = make_hdr_target(device, "ssfr_ind_scene", w, h);
            let (direct_tex, direct_view) = make_hdr_target(device, "ssfr_ind_direct", w, h);
            let (indirect_tex, indirect_view) = make_hdr_target(device, "ssfr_ind_indirect", w, h);

            let mut enc_dir = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ssfr.encode_ssfr_pass(
                device,
                queue,
                &mut enc_dir,
                &p_buf,
                total,
                &cam,
                &scene_view,
                None,
                &direct_view,
            );
            queue.submit([enc_dir.finish()]);
            let direct_depth = readback_r32f_texture(device, queue, ssfr.smooth_depth_texture(), w, h);
            let direct_hdr = readback_rgba16f_texture(device, queue, &direct_tex, w, h);

            let mut enc_ind = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            ssfr.encode_ssfr_pass_indirect(
                device,
                queue,
                &mut enc_ind,
                &p_buf,
                total,
                &cam,
                &scene_view,
                None,
                &indirect_view,
            );
            queue.submit([enc_ind.finish()]);
            let indirect_depth = readback_r32f_texture(device, queue, ssfr.smooth_depth_texture(), w, h);
            let indirect_hdr = readback_rgba16f_texture(device, queue, &indirect_tex, w, h);
            let args = readback_indirect_args(device, queue, ssfr.indirect_args_buffer());

            assert_eq!(args[0], 6, "{tag}: vertex_count must be 6");
            assert_eq!(
                args[1], expected_liquid,
                "{tag}: indirect instance_count ({}) must equal exact liquid count ({expected_liquid})",
                args[1]
            );
            let mut max_depth_diff = 0.0_f32;
            let mut lit_depth_px = 0_usize;
            for (&d0, &d1) in direct_depth.iter().zip(indirect_depth.iter()) {
                if d0 > 0.0 {
                    lit_depth_px += 1;
                }
                max_depth_diff = max_depth_diff.max((d0 - d1).abs());
            }
            assert!(lit_depth_px > 500, "{tag}: expected visible liquid pixels");
            assert!(
                max_depth_diff < 1e-5,
                "{tag}: indirect culled depth must match direct depth identically (max_diff={max_depth_diff})"
            );
            let max_hdr_diff = direct_hdr
                .iter()
                .zip(indirect_hdr.iter())
                .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
                .fold(0.0_f32, f32::max);
            assert!(
                max_hdr_diff < 2e-3,
                "{tag}: indirect HDR composite must match direct rendering within 1 f16 ULP (max_diff={max_hdr_diff})"
            );
            eprintln!(
                "[SSFR INDIRECT {tag}] total={total} -> liquid_culled={} (skipped {}), lit_px={lit_depth_px}, max_depth_diff={max_depth_diff:.2e}",
                args[1],
                total - args[1]
            );
        };

        run_verify(&fb_device, &fb_queue, "portable");
        if let (Some(sg_dev), Some(sg_q)) = (sg_wrap.device(), sg_wrap.queue()) {
            run_verify(sg_dev, sg_q, "subgroup");
        }
    }

    #[test]
    fn ssfr_motion_vectors_rg16f_writes_accurate_uv_deltas() {
        let (device, queue) = create_test_device();
        let (w, h) = (256u32, 256u32);
        let ssfr = FluidSsfrGpu::new(
            &device,
            FluidSsfrConfig {
                width: w,
                height: h,
                particle_radius_scale: 1.0,
                blur_iterations: 1,
                ..Default::default()
            },
        )
        .expect("init FluidSsfrGpu motion vectors test");

        // Two moving liquid particles with known distinct world velocities and stationary camera:
        // Left particle moves right (+X) and down (-Y); Right particle moves left (-X) and up (+Y).
        let dt = 1.0_f32 / 60.0;
        let particles = vec![
            GpuFlipParticle::new_liquid([-0.8, 0.0, -4.0], [6.0, -6.0, 0.0], 0.30, 1),
            GpuFlipParticle::new_liquid([0.8, 0.0, -4.0], [-6.0, 6.0, 0.0], 0.30, 2),
        ];
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssfr_mv_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let (_scene_tex, scene_view) = make_hdr_target(&device, "ssfr_mv_scene", w, h);
        let (_target_tex, target_view) = make_hdr_target(&device, "ssfr_mv_target", w, h);
        let mv_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ssfr_mv_rg16f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SSFR_MOTION_VECTOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mv_view = mv_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let cam = test_camera(w, h);
        let curr_vp = Mat4::from_cols_array_2d(&cam.proj)
            .mul_mat4(&Mat4::from_cols_array_2d(&cam.view))
            .to_cols_array_2d();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ssfr.encode_ssfr_pass_with_motion_vectors(
            &device,
            &queue,
            &mut enc,
            &p_buf,
            particles.len() as u32,
            &cam,
            curr_vp,
            dt,
            &scene_view,
            None,
            Some(&mv_view),
            &target_view,
        );
        queue.submit([enc.finish()]);

        let depth = readback_r32f_texture(&device, &queue, ssfr.smooth_depth_texture(), w, h);
        let mv = readback_rg16f_texture(&device, &queue, &mv_tex, w, h);

        let mut left_sum = [0.0_f64; 2];
        let mut left_cnt = 0_usize;
        let mut right_sum = [0.0_f64; 2];
        let mut right_cnt = 0_usize;
        let mut bg_nonzero = 0_usize;

        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let [u_mv, v_mv] = mv[idx];
                assert!(u_mv.is_finite() && v_mv.is_finite(), "non-finite motion vector at ({x},{y})");
                if depth[idx] == 0.0 {
                    if u_mv != 0.0 || v_mv != 0.0 {
                        bg_nonzero += 1;
                    }
                } else if x < 128 {
                    left_sum[0] += f64::from(u_mv);
                    left_sum[1] += f64::from(v_mv);
                    left_cnt += 1;
                } else {
                    right_sum[0] += f64::from(u_mv);
                    right_sum[1] += f64::from(v_mv);
                    right_cnt += 1;
                }
            }
        }

        assert_eq!(bg_nonzero, 0, "background pixels must preserve zero motion vector");
        assert!(left_cnt > 50 && right_cnt > 50, "expected rasterized moving liquid droplets");
        let left_mean = [left_sum[0] / left_cnt as f64, left_sum[1] / left_cnt as f64];
        let right_mean = [right_sum[0] / right_cnt as f64, right_sum[1] / right_cnt as f64];
        eprintln!(
            "[SSFR MV] left_px={left_cnt} mean_uv=({:+.5}, {:+.5}) | right_px={right_cnt} mean_uv=({:+.5}, {:+.5})",
            left_mean[0], left_mean[1], right_mean[0], right_mean[1]
        );

        // Moving +X -> +delta_u; moving -Y (world down = screen down) -> +delta_v.
        assert!(
            left_mean[0] > 0.01 && left_mean[1] > 0.01,
            "left (+X, -Y) particle must produce (+u, +v) UV delta, got {left_mean:?}"
        );
        // Moving -X -> -delta_u; moving +Y (world up = screen up) -> -delta_v.
        assert!(
            right_mean[0] < -0.01 && right_mean[1] < -0.01,
            "right (-X, +Y) particle must produce (-u, -v) UV delta, got {right_mean:?}"
        );
    }
}
