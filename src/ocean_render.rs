// SPDX-License-Identifier: MPL-2.0
//! Infinite CDLOD / Geometry-Clipmap GPU ocean renderer (`MPL-2.0`).
//!
//! Renders an effectively infinite (`16 m → 50 km+`) ocean surface from [`IfftOceanGpu`]'s
//! 3-cascade mipmapped displacement and normal/foam textures using:
//!
//! - **GPU Frustum-Culled Concentric Clipmap Rings (`cs_ocean_cdlod_cull`)**: Snaps each LOD
//!   ring (`0..ring_count`) to twice its tile stride so vertices stay world-locked with zero
//!   swimming, applies 6-plane AABB frustum culling with `zero_initialize_workgroup_memory: false`,
//!   preserves deterministic ring order, and emits `DrawIndexedIndirectArgs` (`draw_indexed_indirect`).
//! - **Zero-Crack Continuous CDLOD Border Morphing**: Smoothly slides odd boundary vertices onto
//!   even coarse-ring vertices along each ring perimeter before displacement evaluation so adjacent
//!   rings share bit-identical coordinates and mip levels with zero T-junction cracks.
//! - **HPG 2024 Hexagonal Barycentric Aperiodic Tiling**: Samples Cascade-0 (and Cascades 1–2)
//!   via 3 hashed rotated/offset taps over a triangular simplex dual grid with variance-preserving
//!   weight normalization (`sum(vp_i^2) = 1`) and world-space vector back-rotation, breaking visible
//!   square tiling from aerial altitudes while keeping a tunable `hex_tiling_strength` uniform.
//! - **Photorealistic Ocean Optics & Aerial Horizon**: Schlick Fresnel (`IOR = 1.333`, `F0 = 0.02`),
//!   GGX sun specular glint with Toksvig variance-preserving distant roughness, Solonenko-Mobley
//!   Jerlov `1C` turquoise crest subsurface scattering, foam whitecaps, Rayleigh/Mie sky
//!   reflection & horizon fade, optional `Rgba16Float` coastal SWE / [`CoastlineCurlGpu`] shore
//!   blending, and optional `Rg16Float` TAA motion vectors.

use std::sync::Mutex;

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::error::NeptuneError;
use crate::ocean::{solonenko_mobley_jerlov_1c_mu, IfftOceanGpu};
use crate::ocean_rt::{GpuOceanRtParams, OceanRayTracedScene, OceanRayTracingConfig};
#[cfg(feature = "swe")]
use crate::swe::CoastlineCurlGpu;

/// Default local quad resolution per CDLOD ocean tile (`32×32` quads = `1,089` vertices, `6,144` indices).
pub const OCEAN_TILE_GRID_SIZE: u32 = 32;

/// Default world size in meters of an innermost Ring-0 tile (`8.0 m` -> `0.25 m` vertex spacing,
/// covering at least `16 m` around the camera in every horizontal direction).
pub const OCEAN_DEFAULT_INNER_TILE_SIZE_M: f32 = 8.0;

/// Default concentric clipmap ring count (`13` rings covering `16 m` out to `65.5 km > 50 km`).
pub const OCEAN_DEFAULT_RING_COUNT: u32 = 13;

/// Maximum supported ring count (`512` candidate slots in shared-memory prefix compaction).
pub const OCEAN_MAX_RING_COUNT: u32 = 18;

/// Maximum candidate tiles handled by `cs_ocean_cdlod_cull`.
const OCEAN_MAX_CANDIDATE_PATCHES: u32 = 512;

/// Default aerial horizon distance in meters (`50 km`).
pub const OCEAN_DEFAULT_HORIZON_M: f32 = 50_000.0;

/// Default motion-vector render target format matching Neptune's TAA velocity buffer.
pub const OCEAN_MOTION_VECTOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Configuration for [`InfiniteOceanRenderer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfiniteOceanConfig {
    /// Target color buffer format (default `Rgba16Float` HDR).
    pub color_format: wgpu::TextureFormat,
    /// Optional depth buffer format (default `Some(Depth32Float)`).
    pub depth_format: Option<wgpu::TextureFormat>,
    /// Motion-vector attachment format for [`InfiniteOceanRenderer::encode_render_with_motion_vectors`]
    /// (default `Rg16Float`).
    pub motion_vector_format: wgpu::TextureFormat,
    /// Quads per tile edge (even, clamped to `[8, 64]`, default `32`).
    pub tile_grid_size: u32,
    /// Ring-0 tile width in meters (default `8.0`, guaranteeing `>= 16 m` finest-ring reach).
    pub inner_tile_size_m: f32,
    /// Concentric ring count (default `13`, covering `16 m → 65.5 km`).
    pub ring_count: u32,
    /// Atmospheric horizon blend distance in meters (default `50_000.0`).
    pub horizon_distance_m: f32,
    /// World sea-level elevation in meters (default `0.0`).
    pub sea_level_y: f32,
    /// Conservative horizontal chop padding in meters for 6-plane AABB frustum culling (default `6.0`).
    pub max_horiz_chop_m: f32,
    /// Conservative vertical wave half-height in meters for 6-plane AABB frustum culling (default `6.0`).
    pub max_vert_amp_m: f32,
    /// Surface-to-sun unit direction (default `[0.42, 0.36, -0.83]` normalized).
    pub sun_dir: [f32; 3],
    /// Linear HDR sun radiance color (default `[3.4, 3.05, 2.55]`).
    pub sun_color: [f32; 3],
    /// Sky zenith RGB radiance (default `[0.12, 0.32, 0.68]`).
    pub sky_zenith: [f32; 3],
    /// Sky horizon RGB radiance (default `[0.62, 0.78, 0.92]`).
    pub sky_horizon: [f32; 3],
    /// Deep-water volume upwelling scatter RGB color (default `[0.012, 0.085, 0.145]`).
    pub deep_scatter_color: [f32; 3],
    /// Solonenko-Mobley Jerlov `1C` RGB transport attenuation `mu` (`1/m`).
    pub jerlov_absorption: [f32; 3],
    /// Jerlov `1C` backlit crest subsurface scattering strength (default `1.0`).
    pub sss_strength: f32,
    /// Dielectric water Schlick `F0` (`((1 - 1.333)/(1 + 1.333))^2 ≈ 0.02`).
    pub fresnel_f0: f32,
    /// Foam whitecap albedo contribution scale (default `1.15`).
    pub foam_strength: f32,
    /// HPG 2024 hexagonal aperiodic tiling strength in `[0.0, 1.0]` (default `1.0`).
    pub hex_tiling_strength: f32,
    /// Hexagonal lattice scale relative to cascade patch length (default `1.15`).
    pub hex_scale: f32,
    /// Hexagonal barycentric weight sharpening exponent in `[1.0, 8.0]` (default `4.0`).
    pub hex_sharpness: f32,
    /// Rayleigh/Mie aerial perspective extinction coefficient in `1/m` (default `0.000042`).
    pub aerial_haze_density: f32,
    /// Coastal SWE domain XZ bounds `[origin_x, origin_z, size_x, size_z]` in meters.
    pub swe_shore_bounds: [f32; 4],
    /// Edge feather width in meters for blending coastal SWE into open ocean (default `12.0`).
    pub swe_blend_width_m: f32,
    /// Coastal shoaling distance scale in meters (default `24.0`).
    pub swe_shore_fade_m: f32,
    /// Coastal whitewater foam boost multiplier (default `1.0`).
    pub swe_coastal_foam_boost: f32,
    /// Whether `encode_render` draws the fullscreen Rayleigh/Mie sky backdrop before ocean tiles.
    pub render_sky_backdrop: bool,
    /// Whether `encode_render` clears the color attachment before drawing (set `false` when compositing).
    pub clear_color_on_render: bool,
    /// Whether `encode_render` clears the depth attachment to `1.0` before drawing.
    pub clear_depth_on_render: bool,
    /// Enable 6-plane frustum culling in `cs_ocean_cdlod_cull` (set `false` for full 360° reference).
    pub enable_frustum_cull: bool,
}

impl Default for InfiniteOceanConfig {
    fn default() -> Self {
        let sun = Vec3::new(0.42, 0.36, -0.83).normalize();
        Self {
            color_format: wgpu::TextureFormat::Rgba16Float,
            depth_format: Some(wgpu::TextureFormat::Depth32Float),
            motion_vector_format: OCEAN_MOTION_VECTOR_FORMAT,
            tile_grid_size: OCEAN_TILE_GRID_SIZE,
            inner_tile_size_m: OCEAN_DEFAULT_INNER_TILE_SIZE_M,
            ring_count: OCEAN_DEFAULT_RING_COUNT,
            horizon_distance_m: OCEAN_DEFAULT_HORIZON_M,
            sea_level_y: 0.0,
            max_horiz_chop_m: 6.0,
            max_vert_amp_m: 6.0,
            sun_dir: sun.to_array(),
            sun_color: [3.4, 3.05, 2.55],
            sky_zenith: [0.12, 0.32, 0.68],
            sky_horizon: [0.62, 0.78, 0.92],
            deep_scatter_color: [0.012, 0.085, 0.145],
            jerlov_absorption: solonenko_mobley_jerlov_1c_mu(),
            sss_strength: 1.0,
            fresnel_f0: 0.02,
            foam_strength: 1.15,
            hex_tiling_strength: 1.0,
            hex_scale: 1.15,
            hex_sharpness: 4.0,
            aerial_haze_density: 0.000042,
            swe_shore_bounds: [0.0, 0.0, 0.0, 0.0],
            swe_blend_width_m: 12.0,
            swe_shore_fade_m: 24.0,
            swe_coastal_foam_boost: 1.0,
            render_sky_backdrop: true,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            enable_frustum_cull: true,
        }
    }
}

impl InfiniteOceanConfig {
    /// Sanitized even tile grid resolution in `[8, 64]`.
    #[inline]
    #[must_use]
    pub const fn sanitized_tile_grid_size(&self) -> u32 {
        let clamped = if self.tile_grid_size < 8 {
            8
        } else if self.tile_grid_size > 64 {
            64
        } else {
            self.tile_grid_size
        };
        // Even grid size guarantees shared parity across adjacent CDLOD ring borders.
        clamped & !1u32
    }

    /// Sanitized concentric ring count clamped to `[1, OCEAN_MAX_RING_COUNT]`.
    #[inline]
    #[must_use]
    pub const fn sanitized_ring_count(&self) -> u32 {
        if self.ring_count < 1 {
            1
        } else if self.ring_count > OCEAN_MAX_RING_COUNT {
            OCEAN_MAX_RING_COUNT
        } else {
            self.ring_count
        }
    }

    /// Total candidate tile count emitted before frustum culling (`36 + (rings - 1) * 27`).
    #[inline]
    #[must_use]
    pub const fn total_candidate_patches(&self) -> u32 {
        36 + (self.sanitized_ring_count() - 1) * 27
    }
}

/// Camera and temporal state passed to [`InfiniteOceanRenderer`] per frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfiniteOceanCamera {
    /// World camera position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Column-major `proj * view` matrix for current frame (`wgpu` NDC `z in [0, 1]`).
    pub view_proj: [[f32; 4]; 4],
    /// Column-major `proj * view` matrix from previous frame (for `Rg16Float` TAA motion vectors).
    pub prev_view_proj: [[f32; 4]; 4],
    /// Current simulation time in seconds.
    pub time_secs: f32,
}

impl InfiniteOceanCamera {
    /// Create a camera with `prev_view_proj == view_proj`.
    #[must_use]
    pub const fn new(position: [f32; 3], view_proj: [[f32; 4]; 4], time_secs: f32) -> Self {
        Self {
            position,
            view_proj,
            prev_view_proj: view_proj,
            time_secs,
        }
    }

    /// Construct from separate `view` and `proj` matrices.
    #[must_use]
    pub fn from_view_proj(
        view: Mat4,
        proj: Mat4,
        position: [f32; 3],
        time_secs: f32,
    ) -> Self {
        let vp = (proj * view).to_cols_array_2d();
        Self::new(position, vp, time_secs)
    }

    /// Attach previous frame's `view_proj` matrix for `Rg16Float` motion vectors.
    #[must_use]
    pub const fn with_prev_view_proj(mut self, prev_view_proj: [[f32; 4]; 4]) -> Self {
        self.prev_view_proj = prev_view_proj;
        self
    }
}

/// GPU-packed uniform buffer for CDLOD culling, ocean vertex displacement, hexagonal tiling,
/// coastal SWE blending, caustics projection, and sky/ocean PBR shading (`416` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct InfiniteOceanUniforms {
    /// Current frame `proj * view` matrix (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// Previous frame `proj * view` matrix (`64` B).
    pub prev_view_proj: [[f32; 4]; 4],
    /// Inverse `view_proj` matrix for analytical sky rays & sky motion vectors (`64` B).
    pub inv_view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, sea_level_y]`
    pub cam_pos_sea_level: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, fresnel_f0]`
    pub sun_dir_f0: [f32; 4],
    /// `[sun_r, sun_g, sun_b, sss_strength]`
    pub sun_color_sss: [f32; 4],
    /// `[sky_zenith_r, sky_zenith_g, sky_zenith_b, aerial_haze_density]`
    pub sky_zenith_haze: [f32; 4],
    /// `[sky_horizon_r, sky_horizon_g, sky_horizon_b, horizon_distance_m]`
    pub sky_horizon_dist: [f32; 4],
    /// `[L0_m, L1_m, L2_m, fft_grid_size]`
    pub cascade_patch_sizes: [f32; 4],
    /// `[jerlov_mu_r, jerlov_mu_g, jerlov_mu_b, water_ior]`
    pub jerlov_absorption_ior: [f32; 4],
    /// `[deep_r, deep_g, deep_b, foam_strength]`
    pub deep_color_foam: [f32; 4],
    /// `[hex_tiling_strength, hex_scale, hex_sharpness, time_secs]`
    pub hex_params: [f32; 4],
    /// `[swe_origin_x, swe_origin_z, swe_size_x, swe_size_z]`
    pub swe_shore_bounds: [f32; 4],
    /// `[blend_width_m, shore_fade_m, swe_enabled (0/1), coastal_foam_boost]`
    pub swe_blend_params: [f32; 4],
    /// `[uv_scale_x, uv_scale_z, intensity, enabled (0/1)]` (world-XZ chromatic caustics)
    pub caustics_params: [f32; 4],
    /// `[inner_tile_size_m, tile_grid_size, max_horiz_chop_m, max_vert_amp_m]`
    pub cdlod_params: [f32; 4],
    /// `[ring_count, tile_index_count, back_to_front, enable_frustum_cull]`
    pub cdlod_counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<InfiniteOceanUniforms>() == 416);

/// GPU per-visible-tile descriptor emitted by `cs_ocean_cdlod_cull` (`32` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuOceanPatchInstance {
    /// `[tile_min_x, tile_min_z, tile_size_m, ring_level_f32]`
    pub origin_size_ring: [f32; 4],
    /// `[ring_box_center_x, ring_box_center_z, ring_half_extent_m, morph_width_m]`
    pub ring_box_center_half: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuOceanPatchInstance>() == 32);

/// GPU indirect draw + visible patch readback snapshot for diagnostics & frustum-cull tests.
#[derive(Clone, Debug, PartialEq)]
pub struct OceanCullReadback {
    /// Indices per tile (`tile_grid_size * tile_grid_size * 6`).
    pub index_count: u32,
    /// Surviving visible tile instance count written to `DrawIndexedIndirectArgs`.
    pub instance_count: u32,
    /// First index (`0`).
    pub first_index: u32,
    /// Base vertex (`0`).
    pub base_vertex: i32,
    /// First instance (`0`).
    pub first_instance: u32,
    /// Total candidate tile patches before culling.
    pub total_candidates: u32,
    /// Visible tile descriptors emitted by the GPU compute cull kernel.
    pub patches: Vec<GpuOceanPatchInstance>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CoastlinePackUniforms {
    dims: [u32; 4],
}

const OCEAN_PACK_COASTLINE_WGSL: &str = r#"
struct PackUniforms {
    dims: vec4<u32>, // [width, height, 0, 0]
};

struct CoastlineSdfCell {
    signed_distance_m: f32,
    shore_dir_x: f32,
    shore_dir_z: f32,
    wave_scale: f32,
};

struct CoastlineWaveSample {
    disp_x: f32,
    disp_y: f32,
    disp_z: f32,
    foam_intensity: f32,
};

@group(0) @binding(0) var<uniform> u_pack: PackUniforms;
@group(0) @binding(1) var<storage, read> waves_in: array<CoastlineWaveSample>;
@group(0) @binding(2) var<storage, read> sdf_in: array<CoastlineSdfCell>;
@group(0) @binding(3) var coastal_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> curl_lip_in: array<f32>;
@group(0) @binding(5) var coastal_meta_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_pack_coastline_curl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_pack.dims.x;
    let h = u_pack.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let wave = waves_in[idx];
    let sdf = sdf_in[idx];
    let lip = curl_lip_in[idx];

    // Decoupled geometric surf-zone mask [0, 1] — zero leakage offshore!
    let surf_mask = clamp(sdf.wave_scale * smoothstep(-36.0, -4.0, sdf.signed_distance_m), 0.0, 1.0);
    // Real foam only inside active surf/swash (no max(..., 0.25) offshore leak).
    let foam = clamp(wave.foam_intensity * surf_mask, 0.0, 1.0);
    let breaking_crest = clamp(lip * surf_mask, 0.0, 1.0);
    let sediment_or_wet = clamp((1.0 - smoothstep(0.0, 18.0, max(sdf.signed_distance_m, 0.0))) * surf_mask, 0.0, 1.0);
    let shore_fade = clamp(smoothstep(-8.0, 2.0, sdf.signed_distance_m) * surf_mask, 0.0, 1.0);

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    textureStore(
        coastal_out,
        coord,
        vec4<f32>(wave.disp_x, wave.disp_y, wave.disp_z, surf_mask),
    );
    textureStore(
        coastal_meta_out,
        coord,
        vec4<f32>(foam, breaking_crest, sediment_or_wet, shore_fade),
    );
}
"#;

const OCEAN_CDLOD_CULL_WGSL: &str = r#"
struct OceanUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos_sea_level: vec4<f32>,
    sun_dir_f0: vec4<f32>,
    sun_color_sss: vec4<f32>,
    sky_zenith_haze: vec4<f32>,
    sky_horizon_dist: vec4<f32>,
    cascade_patch_sizes: vec4<f32>,
    jerlov_absorption_ior: vec4<f32>,
    deep_color_foam: vec4<f32>,
    hex_params: vec4<f32>,
    swe_shore_bounds: vec4<f32>,
    swe_blend_params: vec4<f32>,
    caustics_params: vec4<f32>,
    cdlod_params: vec4<f32>,
    cdlod_counts: vec4<u32>,
};

struct OceanPatchInstance {
    origin_size_ring: vec4<f32>,
    ring_box_center_half: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OceanUniforms;
@group(0) @binding(1) var<storage, read_write> indirect_args: array<u32>;
@group(0) @binding(2) var<storage, read_write> visible_patches: array<OceanPatchInstance>;

const MAX_CANDIDATES: u32 = 512u;

var<workgroup> wg_keep: array<u32, 512>;
var<workgroup> wg_offsets: array<u32, 512>;

fn norm_plane(p: vec4<f32>) -> vec4<f32> {
    let l2 = dot(p.xyz, p.xyz);
    if (l2 > 1e-12) {
        return p * inverseSqrt(l2);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn extract_planes(m: mat4x4<f32>) -> array<vec4<f32>, 6> {
    let row0 = vec4<f32>(m[0].x, m[1].x, m[2].x, m[3].x);
    let row1 = vec4<f32>(m[0].y, m[1].y, m[2].y, m[3].y);
    let row2 = vec4<f32>(m[0].z, m[1].z, m[2].z, m[3].z);
    let row3 = vec4<f32>(m[0].w, m[1].w, m[2].w, m[3].w);
    return array<vec4<f32>, 6>(
        norm_plane(row3 + row0),
        norm_plane(row3 - row0),
        norm_plane(row3 + row1),
        norm_plane(row3 - row1),
        norm_plane(row2),
        norm_plane(row3 - row2),
    );
}

fn aabb_in_frustum(bmin: vec3<f32>, bmax: vec3<f32>, planes: array<vec4<f32>, 6>) -> bool {
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let pl = planes[i];
        let p_vert = vec3<f32>(
            select(bmin.x, bmax.x, pl.x >= 0.0),
            select(bmin.y, bmax.y, pl.y >= 0.0),
            select(bmin.z, bmax.z, pl.z >= 0.0),
        );
        if (dot(pl.xyz, p_vert) + pl.w < 0.0) {
            return false;
        }
    }
    return true;
}

fn build_candidate_patch(
    cand_idx: u32,
    cam_xz: vec2<f32>,
    inner_tile_m: f32,
    ring_count: u32,
) -> OceanPatchInstance {
    var ring: u32 = 0u;
    var gx: i32 = 0;
    var gz: i32 = 0;

    if (cand_idx < 36u) {
        ring = 0u;
        gx = i32(cand_idx % 6u) - 2;
        gz = i32(cand_idx / 6u) - 2;
    } else {
        let rem = cand_idx - 36u;
        ring = 1u + rem / 27u;
        let slot = rem % 27u;

        let tile_size_r = inner_tile_m * exp2(f32(ring));
        let next_size_r = 2.0 * tile_size_r;
        let origin_prev = floor(cam_xz / tile_size_r) * tile_size_r;
        let origin_cur = floor(cam_xz / next_size_r) * next_size_r;
        let delta_x = i32(round((origin_prev.x - origin_cur.x) / tile_size_r));
        let delta_z = i32(round((origin_prev.y - origin_cur.y) / tile_size_r));
        let hole_min_x = delta_x - 1;
        let hole_max_x = delta_x + 2;
        let hole_min_z = delta_z - 1;
        let hole_max_z = delta_z + 2;

        var count: u32 = 0u;
        for (var kz: i32 = -2; kz < 4; kz = kz + 1) {
            for (var kx: i32 = -2; kx < 4; kx = kx + 1) {
                let in_hole = (kx >= hole_min_x && kx < hole_max_x && kz >= hole_min_z && kz < hole_max_z);
                if (!in_hole) {
                    if (count == slot) {
                        gx = kx;
                        gz = kz;
                    }
                    count = count + 1u;
                }
            }
        }
    }

    let tile_size = inner_tile_m * exp2(f32(ring));
    let next_tile_size = 2.0 * tile_size;
    let ring_origin = floor(cam_xz / next_tile_size) * next_tile_size;
    let tile_origin = ring_origin + vec2<f32>(f32(gx), f32(gz)) * tile_size;
    let box_center = ring_origin + vec2<f32>(tile_size, tile_size);
    let half_extent = 3.0 * tile_size;
    let morph_width = select(0.58 * tile_size, 0.0, ring + 1u >= ring_count);

    return OceanPatchInstance(
        vec4<f32>(tile_origin.x, tile_origin.y, tile_size, f32(ring)),
        vec4<f32>(box_center.x, box_center.y, half_extent, morph_width),
    );
}

@compute @workgroup_size(256, 1, 1)
fn cs_ocean_cdlod_cull(@builtin(local_invocation_index) lid: u32) {
    let ring_count = max(u.cdlod_counts.x, 1u);
    let total_candidates = min(36u + (ring_count - 1u) * 27u, MAX_CANDIDATES);
    let back_to_front = u.cdlod_counts.z != 0u;
    let do_cull = u.cdlod_counts.w != 0u;

    let cam_xz = u.cam_pos_sea_level.xz;
    let sea_y = u.cam_pos_sea_level.w;
    let inner_tile_m = max(u.cdlod_params.x, 1.0);
    let horiz_pad = max(u.cdlod_params.z, 0.0);
    let vert_pad = max(u.cdlod_params.w, 0.1);
    let horizon_m = max(u.sky_horizon_dist.w, 100.0);
    let planes = extract_planes(u.view_proj);

    for (var i: u32 = lid; i < MAX_CANDIDATES; i = i + 256u) {
        var keep: u32 = 0u;
        if (i < total_candidates) {
            let cand_idx = select(i, total_candidates - 1u - i, back_to_front);
            let tile_patch = build_candidate_patch(cand_idx, cam_xz, inner_tile_m, ring_count);
            let tmin = tile_patch.origin_size_ring.xy;
            let tsize = tile_patch.origin_size_ring.z;
            let tmax = tmin + vec2<f32>(tsize, tsize);

            // Distance from camera XZ to tile AABB
            let nearest_xz = clamp(cam_xz, tmin, tmax);
            let min_dist = length(nearest_xz - cam_xz);

            var visible = true;
            if (do_cull) {
                if (min_dist > horizon_m) {
                    visible = false;
                } else {
                    let bmin = vec3<f32>(tmin.x - horiz_pad, sea_y - vert_pad, tmin.y - horiz_pad);
                    let bmax = vec3<f32>(tmax.x + horiz_pad, sea_y + vert_pad, tmax.y + horiz_pad);
                    visible = aabb_in_frustum(bmin, bmax, planes);
                }
            }
            keep = select(0u, 1u, visible);
        }
        wg_keep[i] = keep;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var running: u32 = 0u;
        for (var i: u32 = 0u; i < total_candidates; i = i + 1u) {
            wg_offsets[i] = running;
            running = running + wg_keep[i];
        }
        indirect_args[0u] = u.cdlod_counts.y;
        indirect_args[1u] = running;
        indirect_args[2u] = 0u;
        indirect_args[3u] = 0u;
        indirect_args[4u] = 0u;
    }
    workgroupBarrier();

    for (var i: u32 = lid; i < total_candidates; i = i + 256u) {
        if (wg_keep[i] != 0u) {
            let cand_idx = select(i, total_candidates - 1u - i, back_to_front);
            let tile_patch = build_candidate_patch(cand_idx, cam_xz, inner_tile_m, ring_count);
            visible_patches[wg_offsets[i]] = tile_patch;
        }
    }
}
"#;

/// Raster ocean WGSL source (tests use it to build the ray-query variant).
#[cfg(test)]
pub(crate) const fn ocean_render_wgsl_source() -> &'static str {
    OCEAN_RENDER_WGSL
}

const OCEAN_RENDER_WGSL: &str = r#"
struct OceanUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos_sea_level: vec4<f32>,
    sun_dir_f0: vec4<f32>,
    sun_color_sss: vec4<f32>,
    sky_zenith_haze: vec4<f32>,
    sky_horizon_dist: vec4<f32>,
    cascade_patch_sizes: vec4<f32>,
    jerlov_absorption_ior: vec4<f32>,
    deep_color_foam: vec4<f32>,
    hex_params: vec4<f32>,
    swe_shore_bounds: vec4<f32>,
    swe_blend_params: vec4<f32>,
    caustics_params: vec4<f32>,
    cdlod_params: vec4<f32>,
    cdlod_counts: vec4<u32>,
};

struct OceanPatchInstance {
    origin_size_ring: vec4<f32>,
    ring_box_center_half: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OceanUniforms;
@group(0) @binding(1) var<storage, read> visible_patches: array<OceanPatchInstance>;
@group(0) @binding(2) var disp_tex: texture_2d_array<f32>;
@group(0) @binding(3) var nf_tex: texture_2d_array<f32>;
@group(0) @binding(4) var ocean_samp: sampler;
@group(0) @binding(5) var coastal_swe_tex: texture_2d<f32>;
@group(0) @binding(6) var coastal_samp: sampler;
@group(0) @binding(7) var coastal_meta_tex: texture_2d<f32>;
@group(0) @binding(8) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(9) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(10) var caustics_tex: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const SHADE_FEATURE_DIV: f32 = 45.0;
const SHADE_ROUGH_FLOOR: f32 = 0.075;
const SHADE_ROUGH_FROM_VAR: f32 = 0.60;
const SHADE_ROUGH_FROM_FOOT: f32 = 0.30;
const SHADE_ROUGH_FOOT_SCALE: f32 = 0.55;
const SHADE_ROUGH_MAX: f32 = 0.60;
const SHADE_SPEC_ROUGH_MIN: f32 = 0.12;
const SHADE_SPEC_ROUGH_MAX: f32 = 0.45;
const SHADE_SPEC_SPREAD_RANGE: f32 = 4000.0;
const SHADE_SPEC_SPREAD: f32 = 0.040;
const SHADE_CREST_RADIUS: f32 = 5.0;
const SHADE_SSS_DEPTH: f32 = 0.80;
const SHADE_SSS_GAIN: f32 = 1.7;
const SHADE_SSS_MAX: f32 = 0.75;
const SHADE_SSS_G: f32 = 0.62;
const SHADE_LIP_TIP: f32 = 0.60;
const SHADE_LIP_BASE: f32 = 3.00;

struct OceanVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) rest_xz: vec2<f32>,
    @location(2) prev_clip: vec4<f32>,
    @location(3) curr_clip: vec4<f32>,
    @location(4) coastal_meta: vec4<f32>, // [swe_disp_x, swe_disp_y, swe_disp_z, surf_mask]
};

struct OceanMvOut {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec4<f32>,
};

struct SkyVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct HexBasis {
    id0: vec2<f32>,
    id1: vec2<f32>,
    id2: vec2<f32>,
    b: vec3<f32>,
    vp: vec3<f32>,
};

fn ocean_rot2(theta: f32, v: vec2<f32>) -> vec2<f32> {
    let c = cos(theta);
    let s = sin(theta);
    return vec2<f32>(c * v.x - s * v.y, s * v.x + c * v.y);
}

fn ocean_hash3(cell: vec2<f32>, cascade_seed: f32) -> vec3<f32> {
    var p = vec3<f32>(
        cell.x + cascade_seed * 13.7,
        cell.y - cascade_seed * 29.3,
        cell.x + cell.y + cascade_seed * 7.1,
    );
    p = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p = p + dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

fn compute_hex_basis(tile_uv: vec2<f32>, hex_scale: f32, hex_sharpness: f32) -> HexBasis {
    let p = tile_uv * max(hex_scale, 0.1);
    let skew = vec2<f32>(p.x - 0.57735027 * p.y, 1.15470054 * p.y);
    let v = floor(skew);
    let f = fract(skew);
    var id0: vec2<f32>;
    var id1: vec2<f32>;
    var id2: vec2<f32>;
    var w: vec3<f32>;
    if (f.x + f.y <= 1.0) {
        id0 = v;
        id1 = v + vec2<f32>(1.0, 0.0);
        id2 = v + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(1.0 - f.x - f.y, f.x, f.y);
    } else {
        id0 = v + vec2<f32>(1.0, 1.0);
        id1 = v + vec2<f32>(1.0, 0.0);
        id2 = v + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    let sharp = clamp(hex_sharpness, 1.0, 8.0);
    let pw = pow(max(w, vec3<f32>(1e-5)), vec3<f32>(sharp));
    let b = pw / max(pw.x + pw.y + pw.z, 1e-6);
    let vp = b * inverseSqrt(max(dot(b, b), 1e-6));
    return HexBasis(id0, id1, id2, b, vp);
}

fn hex_tap_uv_and_angle(
    cell_id: vec2<f32>,
    tile_uv: vec2<f32>,
    hex_scale: f32,
    cascade_seed: f32,
) -> vec3<f32> {
    let h = ocean_hash3(cell_id, cascade_seed);
    let theta = (h.x - 0.5) * 1.90;
    let inv_s = 1.0 / max(hex_scale, 0.1);
    let center_uv = vec2<f32>(
        (cell_id.x + 0.5 * cell_id.y) * inv_s,
        (0.86602540 * cell_id.y) * inv_s,
    );
    let uv = fract(ocean_rot2(theta, tile_uv - center_uv) + h.yz);
    return vec3<f32>(uv.x, uv.y, theta);
}

fn sample_cascade_disp(
    world_xz: vec2<f32>,
    patch_l: f32,
    cascade_idx: i32,
    lod: f32,
) -> vec3<f32> {
    let tile_uv = world_xz / max(patch_l, 1.0);
    let hex_str = clamp(u.hex_params.x, 0.0, 1.0);
    if (hex_str <= 1e-4) {
        return textureSampleLevel(disp_tex, ocean_samp, fract(tile_uv), cascade_idx, lod).xyz;
    }

    let hb = compute_hex_basis(tile_uv, u.hex_params.y, u.hex_params.z);
    let cseed = f32(cascade_idx) + 1.0;
    let t0 = hex_tap_uv_and_angle(hb.id0, tile_uv, u.hex_params.y, cseed);
    let t1 = hex_tap_uv_and_angle(hb.id1, tile_uv, u.hex_params.y, cseed);
    let t2 = hex_tap_uv_and_angle(hb.id2, tile_uv, u.hex_params.y, cseed);

    let d0 = textureSampleLevel(disp_tex, ocean_samp, t0.xy, cascade_idx, lod).xyz;
    let d1 = textureSampleLevel(disp_tex, ocean_samp, t1.xy, cascade_idx, lod).xyz;
    let d2 = textureSampleLevel(disp_tex, ocean_samp, t2.xy, cascade_idx, lod).xyz;

    let w0 = ocean_rot2(-t0.z, d0.xz);
    let w1 = ocean_rot2(-t1.z, d1.xz);
    let w2 = ocean_rot2(-t2.z, d2.xz);

    let hex_disp = vec3<f32>(w0.x, d0.y, w0.y) * hb.vp.x
        + vec3<f32>(w1.x, d1.y, w1.y) * hb.vp.y
        + vec3<f32>(w2.x, d2.y, w2.y) * hb.vp.z;

    if (hex_str >= 0.9999) {
        return hex_disp;
    }
    let single = textureSampleLevel(disp_tex, ocean_samp, fract(tile_uv), cascade_idx, lod).xyz;
    return mix(single, hex_disp, hex_str);
}

struct CascadeShadeSample {
    nf: vec4<f32>,
    crest_delta_m: f32,
};

fn sample_cascade_shading(
    world_xz: vec2<f32>,
    patch_l: f32,
    cascade_idx: i32,
    lod: f32,
    blur_lod: f32,
    sample_crest: bool,
    use_hex: bool,
) -> CascadeShadeSample {
    let tile_uv = world_xz / max(patch_l, 1.0);
    let hex_str = clamp(u.hex_params.x, 0.0, 1.0);
    var crest_delta = 0.0;

    if (!use_hex || hex_str <= 1e-4) {
        let uv = fract(tile_uv);
        let nf = textureSampleLevel(nf_tex, ocean_samp, uv, cascade_idx, lod);
        if (sample_crest) {
            let h_sharp = textureSampleLevel(disp_tex, ocean_samp, uv, cascade_idx, lod).y;
            let h_wide = textureSampleLevel(disp_tex, ocean_samp, uv, cascade_idx, max(lod, blur_lod)).y;
            crest_delta = h_sharp - h_wide;
        }
        return CascadeShadeSample(nf, crest_delta);
    }

    let hb = compute_hex_basis(tile_uv, u.hex_params.y, u.hex_params.z);
    let cseed = f32(cascade_idx) + 1.0;
    let t0 = hex_tap_uv_and_angle(hb.id0, tile_uv, u.hex_params.y, cseed);
    let t1 = hex_tap_uv_and_angle(hb.id1, tile_uv, u.hex_params.y, cseed);
    let t2 = hex_tap_uv_and_angle(hb.id2, tile_uv, u.hex_params.y, cseed);

    let s0 = textureSampleLevel(nf_tex, ocean_samp, t0.xy, cascade_idx, lod);
    let s1 = textureSampleLevel(nf_tex, ocean_samp, t1.xy, cascade_idx, lod);
    let s2 = textureSampleLevel(nf_tex, ocean_samp, t2.xy, cascade_idx, lod);

    let n0 = ocean_rot2(-t0.z, s0.xz);
    let n1 = ocean_rot2(-t1.z, s1.xz);
    let n2 = ocean_rot2(-t2.z, s2.xz);

    let n_hex_xz = n0 * hb.vp.x + n1 * hb.vp.y + n2 * hb.vp.z;
    let n_hex_y = s0.y * hb.b.x + s1.y * hb.b.y + s2.y * hb.b.z;
    let foam_hex = s0.w * hb.b.x + s1.w * hb.b.y + s2.w * hb.b.z;
    var nf_out = vec4<f32>(n_hex_xz.x, n_hex_y, n_hex_xz.y, foam_hex);

    if (sample_crest) {
        let h0 = textureSampleLevel(disp_tex, ocean_samp, t0.xy, cascade_idx, lod).y;
        let h1 = textureSampleLevel(disp_tex, ocean_samp, t1.xy, cascade_idx, lod).y;
        let h2 = textureSampleLevel(disp_tex, ocean_samp, t2.xy, cascade_idx, lod).y;
        let h_sharp_hex = h0 * hb.vp.x + h1 * hb.vp.y + h2 * hb.vp.z;

        let w_lod = max(lod, blur_lod);
        let hw0 = textureSampleLevel(disp_tex, ocean_samp, t0.xy, cascade_idx, w_lod).y;
        let hw1 = textureSampleLevel(disp_tex, ocean_samp, t1.xy, cascade_idx, w_lod).y;
        let hw2 = textureSampleLevel(disp_tex, ocean_samp, t2.xy, cascade_idx, w_lod).y;
        let h_wide_hex = hw0 * hb.vp.x + hw1 * hb.vp.y + hw2 * hb.vp.z;
        crest_delta = h_sharp_hex - h_wide_hex;
    }

    if (hex_str < 0.9999) {
        let uv = fract(tile_uv);
        let nf_s = textureSampleLevel(nf_tex, ocean_samp, uv, cascade_idx, lod);
        nf_out = mix(nf_s, nf_out, hex_str);
        if (sample_crest) {
            let h_s = textureSampleLevel(disp_tex, ocean_samp, uv, cascade_idx, lod).y;
            let hw_s = textureSampleLevel(disp_tex, ocean_samp, uv, cascade_idx, max(lod, blur_lod)).y;
            crest_delta = mix(h_s - hw_s, crest_delta, hex_str);
        }
    }
    return CascadeShadeSample(nf_out, crest_delta);
}

struct CoastalSweSample {
    disp: vec3<f32>,
    surf_mask: f32,
    edge_w: f32,
    uv: vec2<f32>,
};

fn eval_coastal_swe_sample(world_xz: vec2<f32>) -> CoastalSweSample {
    if (u.swe_blend_params.z < 0.5 || u.swe_shore_bounds.z <= 0.1 || u.swe_shore_bounds.w <= 0.1) {
        return CoastalSweSample(vec3<f32>(0.0), 0.0, 0.0, vec2<f32>(0.0));
    }
    let rel = world_xz - u.swe_shore_bounds.xy;
    let size = u.swe_shore_bounds.zw;
    if (rel.x <= 0.0 || rel.y <= 0.0 || rel.x >= size.x || rel.y >= size.y) {
        return CoastalSweSample(vec3<f32>(0.0), 0.0, 0.0, vec2<f32>(0.0));
    }
    let uv = rel / size;
    let edge_d = min(min(rel.x, size.x - rel.x), min(rel.y, size.y - rel.y));
    let edge_w = smoothstep(0.0, max(u.swe_blend_params.x, 0.5), edge_d);
    let raw = textureSampleLevel(coastal_swe_tex, coastal_samp, uv, 0.0);
    let disp = raw.xyz * edge_w;
    // Support both decoupled surf_mask in raw.w and legacy 1-texture displacement-only callers.
    let disp_activity = smoothstep(0.012, 0.32, length(raw.xyz));
    let surf_mask = clamp(max(raw.w, disp_activity) * edge_w, 0.0, 1.0);
    return CoastalSweSample(disp, surf_mask, edge_w, uv);
}

fn eval_coastal_meta_sample(coastal: CoastalSweSample) -> vec4<f32> {
    if (coastal.edge_w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let raw_meta = textureSampleLevel(coastal_meta_tex, coastal_samp, coastal.uv, 0.0);
    return clamp(raw_meta * coastal.edge_w, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn eval_coastal_swe_slope(coastal: CoastalSweSample) -> vec2<f32> {
    if (coastal.edge_w <= 1e-4) {
        return vec2<f32>(0.0);
    }
    let tex_dims = max(vec2<f32>(textureDimensions(coastal_swe_tex, 0)), vec2<f32>(2.0));
    let duv = vec2<f32>(1.0) / tex_dims;
    let uv_l = clamp(coastal.uv - vec2<f32>(duv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_r = clamp(coastal.uv + vec2<f32>(duv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_b = clamp(coastal.uv - vec2<f32>(0.0, duv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_t = clamp(coastal.uv + vec2<f32>(0.0, duv.y), vec2<f32>(0.0), vec2<f32>(1.0));

    let s_l = textureSampleLevel(coastal_swe_tex, coastal_samp, uv_l, 0.0).xyz;
    let s_r = textureSampleLevel(coastal_swe_tex, coastal_samp, uv_r, 0.0).xyz;
    let s_b = textureSampleLevel(coastal_swe_tex, coastal_samp, uv_b, 0.0).xyz;
    let s_t = textureSampleLevel(coastal_swe_tex, coastal_samp, uv_t, 0.0).xyz;

    let span_x = max((uv_r.x - uv_l.x) * u.swe_shore_bounds.z, 1e-3);
    let span_z = max((uv_t.y - uv_b.y) * u.swe_shore_bounds.w, 1e-3);
    // Horizontal curl compression steepens pitching breaking wave faces without flipping normals.
    let dx_eff = max(span_x + (s_r.x - s_l.x) * coastal.edge_w, span_x * 0.35);
    let dz_eff = max(span_z + (s_t.z - s_b.z) * coastal.edge_w, span_z * 0.35);
    let raw_slope = vec2<f32>(
        (s_r.y - s_l.y) * coastal.edge_w / dx_eff,
        (s_t.y - s_b.y) * coastal.edge_w / dz_eff,
    );
    return clamp(raw_slope, vec2<f32>(-4.5), vec2<f32>(4.5));
}

@vertex
fn vs_ocean_cdlod(
    @location(0) local_grid: vec2<f32>,
    @builtin(instance_index) iid: u32,
) -> OceanVsOut {
    let tile_patch = visible_patches[iid];
    let tile_origin = tile_patch.origin_size_ring.xy;
    let tile_size = tile_patch.origin_size_ring.z;
    let grid_n = max(u.cdlod_params.y, 2.0);
    let d_fine = tile_size / grid_n;
    let raw_xz = tile_origin + local_grid * d_fine;

    let box_center = tile_patch.ring_box_center_half.xy;
    let half_extent = tile_patch.ring_box_center_half.z;
    let morph_width = tile_patch.ring_box_center_half.w;

    var morph = 0.0;
    if (morph_width > 1e-4) {
        let dist_center = max(abs(raw_xz.x - box_center.x), abs(raw_xz.y - box_center.y));
        let d_edge = half_extent - dist_center;
        morph = 1.0 - smoothstep(0.02 * tile_size, morph_width, d_edge);
    }

    let vx_i = u32(round(local_grid.x));
    let vz_i = u32(round(local_grid.y));
    let odd_xz = vec2<f32>(f32(vx_i & 1u), f32(vz_i & 1u));
    let rest_xz = raw_xz - odd_xz * (morph * d_fine);

    let d_eff = d_fine * (1.0 + morph);
    let fft_grid = max(u.cascade_patch_sizes.w, 16.0);
    let lens = array<f32, 3>(
        u.cascade_patch_sizes.x,
        u.cascade_patch_sizes.y,
        u.cascade_patch_sizes.z,
    );

    var disp = vec3<f32>(0.0);
    for (var c: i32 = 0; c < 3; c = c + 1) {
        let patch_l = lens[c];
        let texel_m = patch_l / fft_grid;
        let lod = max(log2(d_eff / max(texel_m, 1e-4)), 0.0);
        disp = disp + sample_cascade_disp(rest_xz, patch_l, c, lod);
    }

    let coastal = eval_coastal_swe_sample(rest_xz);
    if (coastal.surf_mask > 1e-4) {
        let sea_calm = 1.0 - 0.68 * coastal.surf_mask;
        disp = disp * sea_calm + coastal.disp;
    }

    let horiz_dist = length(rest_xz - u.cam_pos_sea_level.xz);
    let horizon_m = max(u.sky_horizon_dist.w, 100.0);
    let disp_fade = 1.0 - smoothstep(horizon_m * 0.45, horizon_m * 0.92, horiz_dist);
    disp = disp * disp_fade;

    let world_pos = vec3<f32>(
        rest_xz.x + disp.x,
        u.cam_pos_sea_level.w + disp.y,
        rest_xz.y + disp.z,
    );

    let curr_clip = u.view_proj * vec4<f32>(world_pos, 1.0);
    let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);

    return OceanVsOut(
        curr_clip,
        world_pos,
        rest_xz,
        prev_clip,
        curr_clip,
        vec4<f32>(coastal.disp, coastal.surf_mask),
    );
}

fn hg_phase(g: f32, cos_theta: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn hg_forward_peak_norm(g: f32, cos_theta: f32) -> f32 {
    let omg = 1.0 - g;
    let r = (omg * omg) / max(1.0 + g * g - 2.0 * g * cos_theta, 1e-4);
    return r * sqrt(r);
}

fn eval_ocean_sky(ray_dir: vec3<f32>, sun_dir: vec3<f32>, sun_color: vec3<f32>) -> vec3<f32> {
    let d = normalize(ray_dir);
    let up_y = clamp(d.y, 0.0, 1.0);
    let t_rayleigh = 1.0 - exp(-3.4 * up_y);
    var sky = mix(u.sky_horizon_dist.xyz, u.sky_zenith_haze.xyz, pow(t_rayleigh, 0.85));

    let cos_sun = clamp(dot(d, sun_dir), -1.0, 1.0);
    let mie = hg_phase(0.76, cos_sun);
    let sun_disc = smoothstep(0.9993, 0.99985, cos_sun);
    sky = sky + sun_color * (mie * 0.42 + sun_disc * 14.0);
    return sky;
}

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let ci = clamp(abs(cos_i), 0.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - ci * ci);
    let ct = sqrt(max(k, 0.0));
    let ec = eta * ci;
    let et = eta * ct;
    let rs = (ec - ct) / max(ec + ct, 1e-5);
    let rp = (et - ci) / max(et + ci, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

fn eval_crest_sss(
    crest_rel_m: f32,
    world_height_m: f32,
    normal: vec3<f32>,
    view_dir_to_cam: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
    sss_strength: f32,
) -> vec3<f32> {
    let crest_n = crest_rel_m / SHADE_SSS_DEPTH;
    let crest_p = 0.5 * (crest_n + sqrt(crest_n * crest_n + 0.15 * 0.15));
    let thin_p = crest_p / (crest_p + 0.70);

    let h_n = world_height_m / 2.6;
    let lift = (h_n / (abs(h_n) + 1.3)) * 0.5 + 0.5;
    let thin = thin_p * (0.25 + 0.90 * lift);

    let cos_in_direct = clamp(-dot(normal, sun_dir), 0.0, 1.0);
    let sun_horiz = max(length(sun_dir.xz), 0.05);
    let back_face = clamp(-dot(normal.xz, sun_dir.xz) / sun_horiz, 0.0, 1.0);
    let cos_in = max(
        cos_in_direct,
        back_face * (0.55 + 0.45 * clamp(sun_dir.y, 0.0, 1.0)),
    );
    let eta_aw = 1.0 / max(u.jerlov_absorption_ior.w, 1.05);
    let t_in = 1.0 - fresnel_dielectric(cos_in, eta_aw);

    let fwd = hg_forward_peak_norm(SHADE_SSS_G, clamp(dot(view_dir_to_cam, -sun_dir), 0.0, 1.0));
    let nov = clamp(dot(normal, view_dir_to_cam), 0.0, 1.0);
    let eta2 = eta_aw * eta_aw;
    let cos_t = sqrt(max(1.0 - eta2 * (1.0 - nov * nov), 0.0));
    let lip_d = mix(SHADE_LIP_BASE, SHADE_LIP_TIP, thin_p) / max(cos_t, 0.1);

    let mu = u.jerlov_absorption_ior.xyz;
    let t_vol = exp(-mu * lip_d);
    let sss = fwd * cos_in * t_in * thin * max(sss_strength, 0.0) * SHADE_SSS_GAIN;
    return t_vol * sun_color * ((sss / (sss + 1.0)) * SHADE_SSS_MAX);
}

struct OceanReflectionSample {
    color: vec3<f32>,
    weight: f32,
};

fn ocean_value_hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn ocean_water_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u_s = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(ocean_value_hash(i), ocean_value_hash(i + vec2<f32>(1.0, 0.0)), u_s.x),
        mix(
            ocean_value_hash(i + vec2<f32>(0.0, 1.0)),
            ocean_value_hash(i + vec2<f32>(1.0, 1.0)),
            u_s.x,
        ),
        u_s.y,
    );
}

fn reconstruct_scene_world(pixel: vec2<i32>, ndc_z: f32, depth_dims: vec2<u32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / max(vec2<f32>(depth_dims), vec2<f32>(1.0));
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = u.inv_view_proj * vec4<f32>(ndc_xy.x, ndc_xy.y, ndc_z, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn ocean_reflection_color(
    uv: vec2<f32>,
    color_dims: vec2<u32>,
    travel: f32,
    roughness: f32,
) -> vec3<f32> {
    // Finite cone filter softens distant reflected geometry and suppresses pixel snapping.
    let radius = clamp(1.5 + travel * (0.08 + roughness * 0.6), 1.5, 11.0);
    let d = vec2<f32>(radius) / max(vec2<f32>(color_dims), vec2<f32>(1.0));
    let uv_lo = vec2<f32>(0.001);
    let uv_hi = vec2<f32>(0.999);
    var color = textureSampleLevel(scene_color_tex, coastal_samp, clamp(uv, uv_lo, uv_hi), 0.0).rgb * 0.40;
    color = color + textureSampleLevel(scene_color_tex, coastal_samp, clamp(uv + vec2<f32>(d.x, 0.0), uv_lo, uv_hi), 0.0).rgb * 0.15;
    color = color + textureSampleLevel(scene_color_tex, coastal_samp, clamp(uv + vec2<f32>(0.0, d.y), uv_lo, uv_hi), 0.0).rgb * 0.15;
    color = color + textureSampleLevel(scene_color_tex, coastal_samp, clamp(uv - vec2<f32>(d.x, 0.0), uv_lo, uv_hi), 0.0).rgb * 0.15;
    color = color + textureSampleLevel(scene_color_tex, coastal_samp, clamp(uv - vec2<f32>(0.0, d.y), uv_lo, uv_hi), 0.0).rgb * 0.15;
    return max(color, vec3<f32>(0.0));
}

// @@NEPTUNE_RT_BEGIN
// Hardware ray-query hooks. The raster-only build keeps these no-op stubs (the optimizer drops
// them); `ocean_rt.rs` swaps this region for real `wgpu_ray_query` code when a host binds its
// scene TLAS through `InfiniteOceanRenderer::bind_ray_traced_scene`.
fn rt_sun_visibility(p: vec3<f32>, l: vec3<f32>) -> f32 {
    return 1.0;
}

fn rt_reflection(
    p: vec3<f32>,
    ray: vec3<f32>,
    roughness: f32,
    sky_amb: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
) -> OceanReflectionSample {
    return OceanReflectionSample(vec3<f32>(0.0), 0.0);
}
// @@NEPTUNE_RT_END

fn reflect_bank(
    p: vec3<f32>,
    ray: vec3<f32>,
    depth_dims: vec2<u32>,
    color_dims: vec2<u32>,
    roughness: f32,
) -> OceanReflectionSample {
    let d_dims_i = vec2<i32>(depth_dims);
    let d_dims_f = vec2<f32>(depth_dims);
    var travel = 0.85;
    var previous = 0.35;
    for (var i: u32 = 0u; i < 10u; i = i + 1u) {
        let h = u.view_proj * vec4<f32>(p + ray * travel, 1.0);
        if (h.w <= 0.0) { break; }
        let ndc = h.xyz / h.w;
        let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { break; }
        let pixel = clamp(vec2<i32>(uv * d_dims_f), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
        let z = textureLoad(scene_depth_tex, pixel, 0);
        if (z < 0.99995 && z < ndc.z) {
            // Refine inside the coarse depth crossing (3 binary steps) to prevent visible strips.
            var lo = previous;
            var hi = travel;
            var hit_uv = uv;
            var hit_pixel = pixel;
            var hit_depth = z;
            for (var j: u32 = 0u; j < 3u; j = j + 1u) {
                let mid = (lo + hi) * 0.5;
                let hmid = u.view_proj * vec4<f32>(p + ray * mid, 1.0);
                if (hmid.w <= 0.0) {
                    lo = mid;
                    continue;
                }
                let ndc_mid = hmid.xyz / hmid.w;
                let uv_mid = ndc_mid.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
                let in_bounds = all(uv_mid >= vec2<f32>(0.0)) && all(uv_mid < vec2<f32>(1.0));
                let pixel_mid = clamp(vec2<i32>(uv_mid * d_dims_f), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
                let z_mid = textureLoad(scene_depth_tex, pixel_mid, 0);
                if (in_bounds && z_mid < 0.99995 && z_mid < ndc_mid.z) {
                    hi = mid;
                    hit_uv = uv_mid;
                    hit_pixel = pixel_mid;
                    hit_depth = z_mid;
                } else {
                    lo = mid;
                }
            }
            let hit = reconstruct_scene_world(hit_pixel, hit_depth, depth_dims);
            let height = hit.y - p.y;
            let along = dot(hit - p, ray);
            let lateral = length(hit - (p + ray * along));
            let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
            let tolerance = 0.45 + hi * 0.045;
            let valid = height > 0.14 && along > 0.55 && abs(along - hi) < 1.25 + hi * 0.18;
            if (valid && lateral < tolerance) {
                let weight = smoothstep(0.0, 0.16, edge)
                    * smoothstep(0.14, 0.85, height)
                    * (1.0 - smoothstep(tolerance * 0.25, tolerance, lateral))
                    * (1.0 - smoothstep(42.0, 112.0, hi));
                return OceanReflectionSample(ocean_reflection_color(hit_uv, color_dims, hi, roughness), weight);
            }
        }
        previous = travel;
        travel = travel * 1.56 + 0.55;
    }
    return OceanReflectionSample(vec3<f32>(0.0), 0.0);
}

fn eval_ocean_fragment_hdr(fin: OceanVsOut) -> vec4<f32> {
    let to_cam = u.cam_pos_sea_level.xyz - fin.world_pos;
    let view_dist = max(length(to_cam), 1e-3);
    let V = to_cam / view_dist;
    let sun_dir = normalize(u.sun_dir_f0.xyz);
    // Scene shadow on the water (cliffs, piers, rocks) from the hardware ray-query hook; 1.0 when raster-only.
    let sun_vis = rt_sun_visibility(fin.world_pos, sun_dir);
    let sun_color = u.sun_color_sss.xyz * sun_vis;

    let dpx = dpdx(fin.world_pos.xz);
    let dpy = dpdy(fin.world_pos.xz);
    let foot = max(max(length(dpx), length(dpy)), 0.02);

    let fft_grid = max(u.cascade_patch_sizes.w, 16.0);
    let lens = array<f32, 3>(
        u.cascade_patch_sizes.x,
        u.cascade_patch_sizes.y,
        u.cascade_patch_sizes.z,
    );

    let coastal = eval_coastal_swe_sample(fin.rest_xz);
    let surf_mask_px = max(coastal.surf_mask, fin.coastal_meta.w);
    let skip_hex_surf = surf_mask_px > 0.75;
    let cam_alt = abs(u.cam_pos_sea_level.y - u.cam_pos_sea_level.w);
    let hex_dist_limit_c0 = max(140.0, cam_alt * 2.5);

    var slope_swell = vec2<f32>(0.0);
    var slope_capillary = vec2<f32>(0.0);
    var lost_var = 0.0;
    var foam = 0.0;
    var crest_rel_m = 0.0;

    for (var c: i32 = 0; c < 3; c = c + 1) {
        let patch_l = lens[c];
        let texel_m = patch_l / fft_grid;
        let lod = max(log2(foot / max(texel_m, 1e-4)), 0.0);
        let blur_lod = max(0.0, log2(SHADE_CREST_RADIUS / max(texel_m, 1e-4)));
        let dist_limit_c = select(140.0, hex_dist_limit_c0, c == 0);
        let use_hex = (u.hex_params.x > 1e-4) && !skip_hex_surf && (view_dist <= dist_limit_c);
        let sample_crest = select(c == 0 && !skip_hex_surf, c < 2, use_hex);
        let samp = sample_cascade_shading(fin.rest_xz, patch_l, c, lod, blur_lod, sample_crest, use_hex);
        crest_rel_m = crest_rel_m + samp.crest_delta_m;

        let nf_c = samp.nf;
        let n_len = length(nf_c.xyz);
        let toksvig_len_var = select(0.0, max((1.0 - min(n_len, 1.0)) / n_len, 0.0), n_len > 1e-4);
        let slope_c = -nf_c.xz / max(nf_c.y, 0.25);
        let w = clamp((patch_l / SHADE_FEATURE_DIV) / foot, 0.0, 1.0);

        if (c < 2) {
            slope_swell = slope_swell + slope_c * w;
        } else {
            slope_capillary = slope_capillary + slope_c * w;
        }
        lost_var = lost_var + dot(slope_c, slope_c) * (1.0 - w * w) + toksvig_len_var;
        foam = max(foam, nf_c.w);
    }

    // Coastal SWE 4-tap finite-difference slopes, decoupled foam/breaking_crest/sediment, & crest SSS
    var slope_sum = slope_swell + slope_capillary;
    var coastal_sediment = 0.0;
    var coastal_sss_boost = 1.0;
    if (coastal.edge_w > 1e-4) {
        let coastal_slope = eval_coastal_swe_slope(coastal);
        let cmeta = eval_coastal_meta_sample(coastal);
        let coastal_foam = cmeta.x;
        let breaking_crest = cmeta.y;
        let surf_w = surf_mask_px;
        coastal_sediment = cmeta.z * surf_w;
        let swell_calm = 1.0 - 0.72 * surf_w;
        // Keep high-frequency IFFT capillary chop crisp on clean glossy peaking wave faces;
        // blend real sharp coastal finite-difference slopes into slope_sum.
        let cap_calm = (1.0 - 0.12 * surf_w) * (1.0 - 0.45 * coastal_foam);
        slope_sum = slope_swell * swell_calm + slope_capillary * cap_calm + coastal_slope;
        foam = clamp(foam * (1.0 - 0.35 * surf_w) + coastal_foam * u.swe_blend_params.w, 0.0, 1.0);
        let coastal_crest_m = max(coastal.disp.y, 0.0) * (1.35 + 1.25 * breaking_crest)
            + 0.45 * breaking_crest * surf_w;
        crest_rel_m = crest_rel_m * swell_calm + coastal_crest_m;
        coastal_sss_boost = 1.0 + 1.65 * smoothstep(0.15, 0.95, max(coastal.disp.y, 0.0));
    }

    let N = normalize(vec3<f32>(-slope_sum.x, 1.0, -slope_sum.y));
    let foot_term = clamp(foot * SHADE_ROUGH_FOOT_SCALE, 0.0, 1.0) * SHADE_ROUGH_FROM_FOOT;
    let roughness = min(
        sqrt(SHADE_ROUGH_FLOOR * SHADE_ROUGH_FLOOR + lost_var * SHADE_ROUGH_FROM_VAR + foot_term),
        SHADE_ROUGH_MAX,
    );
    let dist_spread = clamp(view_dist / SHADE_SPEC_SPREAD_RANGE, 0.0, 1.0) * SHADE_SPEC_SPREAD;
    let spec_roughness = clamp(
        sqrt(roughness * roughness + dist_spread + clamp(foam, 0.0, 1.0) * 0.22),
        SHADE_SPEC_ROUGH_MIN,
        SHADE_SPEC_ROUGH_MAX,
    );

    // Schlick Fresnel (IOR = 1.333 -> F0 = 0.02)
    let NdotV = max(dot(N, V), 0.001);
    let f0 = u.sun_dir_f0.w;
    let fresnel = f0 + (1.0 - f0) * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);

    // Sky reflection with soft horizon folding (no hard max(0.004) cutoff on steep/curling faces)
    let R = reflect(-V, N);
    let r_y_soft = 0.5 * (R.y + sqrt(R.y * R.y + 0.02 * 0.02));
    let R_sky = normalize(vec3<f32>(R.x, r_y_soft, R.z));
    let sky_amb = mix(u.sky_horizon_dist.xyz, u.sky_zenith_haze.xyz, 0.45);
    let trough_fold = smoothstep(0.02, -0.45, R.y);
    let trough_bounce = u.deep_color_foam.xyz * (0.85 + 0.45 * dot(N, sun_dir)) + sky_amb * 0.16;
    var refl_color = mix(eval_ocean_sky(R_sky, sun_dir, sun_color), trough_bounce, trough_fold * 0.65);

    // GGX specular sun glint with analytical Toksvig distant roughness
    let foam_clamped = clamp(foam, 0.0, 1.0);
    let foam_clear = 1.0 - foam_clamped;
    let H = normalize(V + sun_dir);
    let NdotL = max(dot(N, sun_dir), 0.0);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);
    let alpha = spec_roughness * spec_roughness;
    let a2 = alpha * alpha;
    let denom_ndf = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / max(PI * denom_ndf * denom_ndf, 1e-5);
    let k = alpha * 0.5;
    let gv = NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
    let gl = NdotL / max(NdotL * (1.0 - k) + k, 1e-5);
    let vis = (gv * gl) / max(4.0 * NdotV * max(NdotL, 1e-4), 1e-5);
    let F_sun = f0 + (1.0 - f0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
    let ggx_spec = sun_color * (D * vis * F_sun * NdotL) * (1.0 - 0.75 * foam_clamped);

    // Dual-exponent micro-facet sun glitter: pinpoint diamond sparkle (pow 280) + golden sheen (pow 32)
    // modulated by footprint detail so close/mid waves shimmer while far/aerial rings hand off to GGX.
    let detail = 1.0 - smoothstep(0.07, 0.35, foot);
    let glint_detail = 1.0 - smoothstep(0.15, 0.90, foot);
    let alignment = max(dot(R, sun_dir), 1e-5);
    let sparkle_exp = mix(280.0, 95.0, clamp(roughness * 3.0, 0.0, 1.0));
    let sparkle = pow(alignment, sparkle_exp) * (0.58 + 0.64 * detail) * glint_detail;
    let sheen = pow(alignment, 32.0) * 0.16 * glint_detail;
    let glint_gate = foam_clear * smoothstep(-0.02, 0.08, R.y) * smoothstep(0.0, 0.08, NdotL);
    let sun_glitter = sun_color * (sparkle + sheen) * glint_gate;

    // Jerlov 1C subsurface scattering + deep water upwelling + shallow seabed optics
    let sss_glow = eval_crest_sss(
        crest_rel_m,
        fin.world_pos.y - u.cam_pos_sea_level.w,
        N,
        V,
        sun_dir,
        sun_color,
        u.sun_color_sss.w * coastal_sss_boost,
    );
    let diffuse_sun = sun_color * (0.06 + 0.16 * NdotL) + sky_amb * 0.25;
    let body_albedo = mix(u.deep_color_foam.xyz, vec3<f32>(0.018, 0.145, 0.155), 0.55 * coastal_sediment);
    var water_body = body_albedo * diffuse_sun + sss_glow;
    var fresnel_eff = clamp(fresnel, 0.0, 1.0);
    var shore_depth_blend = 1.0;
    var gap_m = 50.0;
    var has_bed_hit = false;
    var seabed_rgb = vec3<f32>(0.0);
    var meniscus_glow = vec3<f32>(0.0);
    var ssr_used = 0.0;

    let depth_dims = textureDimensions(scene_depth_tex, 0);
    let color_dims = textureDimensions(scene_color_tex, 0);
    let has_scene_depth = depth_dims.x > 1u && depth_dims.y > 1u;
    let has_scene_color = color_dims.x > 1u && color_dims.y > 1u;

    if (has_scene_depth) {
        let d_dims_i = vec2<i32>(depth_dims);
        let d_dims_f = vec2<f32>(depth_dims);
        let screen_uv = clamp(fin.clip_pos.xy / d_dims_f, vec2<f32>(0.0), vec2<f32>(1.0));
        let px = clamp(vec2<i32>(fin.clip_pos.xy), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
        let scene_ndc_z = textureLoad(scene_depth_tex, px, 0);

        var bed_world = fin.world_pos - vec3<f32>(0.0, 50.0, 0.0);
        var ray_water_dist = 50.0;
        var vertical_depth_m = 50.0;
        has_bed_hit = scene_ndc_z < 0.99995;
        if (has_bed_hit) {
            bed_world = reconstruct_scene_world(px, scene_ndc_z, depth_dims);
            let cam_to_seabed = length(bed_world - u.cam_pos_sea_level.xyz);
            ray_water_dist = max(cam_to_seabed - view_dist, 0.0);
            vertical_depth_m = fin.world_pos.y - bed_world.y;
        }
        gap_m = max(vertical_depth_m, 0.0);
        let bank = smoothstep(0.0, 0.45, gap_m);

        // Smooth shoreline depth blend so water never hard-Z-clips into beaches
        shore_depth_blend = smoothstep(0.0, 0.14, gap_m);
        fresnel_eff = fresnel_eff * smoothstep(0.0, 0.08, gap_m);

        // Depth-discontinuity-safe shallow refraction (bend_weight rejects foreground & ledge halos)
        var bottom_world = bed_world;
        var bottom_depth_m = gap_m;
        var refr_ray_dist = ray_water_dist;
        var refr_uv = clamp(screen_uv, vec2<f32>(0.001), vec2<f32>(0.999));

        if (has_scene_color && has_bed_hit && gap_m > 0.025) {
            let refract_limit = mix(10.0, 4.0, clamp(coastal_sediment, 0.0, 1.0));
            let pixel_offset = clamp(
                slope_sum * d_dims_f.y * 0.055 * bank * foam_clear,
                vec2<f32>(-refract_limit),
                vec2<f32>(refract_limit),
            );
            let sample_center = clamp(
                vec2<f32>(px) + vec2<f32>(0.5) + pixel_offset,
                vec2<f32>(0.5),
                d_dims_f - vec2<f32>(0.5),
            );
            let sample_xy = clamp(vec2<i32>(sample_center), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
            let rz = textureLoad(scene_depth_tex, sample_xy, 0);
            // Also guard the full 2x2 bilinear footprint of `coastal_samp` so sub-texel taps
            // straddling a foreground rock/pier or sky silhouette never bleed a halo into water.
            let foot_p00 = clamp(
                vec2<i32>(floor(sample_center - vec2<f32>(0.5))),
                vec2<i32>(0, 0),
                d_dims_i - vec2<i32>(1, 1),
            );
            let foot_p10 = clamp(foot_p00 + vec2<i32>(1, 0), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
            let foot_p01 = clamp(foot_p00 + vec2<i32>(0, 1), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
            let foot_p11 = clamp(foot_p00 + vec2<i32>(1, 1), vec2<i32>(0, 0), d_dims_i - vec2<i32>(1, 1));
            let z00 = textureLoad(scene_depth_tex, foot_p00, 0);
            let z10 = textureLoad(scene_depth_tex, foot_p10, 0);
            let z01 = textureLoad(scene_depth_tex, foot_p01, 0);
            let z11 = textureLoad(scene_depth_tex, foot_p11, 0);
            let z_foot_min = min(min(z00, z10), min(z01, z11));
            let z_foot_max = max(max(z00, z10), max(z01, z11));
            let candidate = reconstruct_scene_world(sample_xy, min(rz, 0.999999), depth_dims);
            let cand_near = reconstruct_scene_world(sample_xy, min(z_foot_min, 0.999999), depth_dims);
            let cand_far = reconstruct_scene_world(sample_xy, min(z_foot_max, 0.999999), depth_dims);
            let depth_difference = max(
                abs(candidate.y - bed_world.y),
                max(abs(cand_near.y - bed_world.y), abs(cand_far.y - bed_world.y)),
            );
            let valid = rz < 0.99995
                && z_foot_max < 0.99995
                && z_foot_min > fin.clip_pos.z
                && candidate.y < fin.world_pos.y;
            let bend_weight = select(0.0, 1.0 - smoothstep(0.16, 0.65, depth_difference), valid);
            bottom_world = mix(bed_world, candidate, bend_weight);
            bottom_depth_m = max(fin.world_pos.y - bottom_world.y, 0.0);
            refr_ray_dist = max(length(bottom_world - u.cam_pos_sea_level.xyz) - view_dist, 0.0);
            refr_uv = clamp(
                mix(vec2<f32>(px) + vec2<f32>(0.5), sample_center, bend_weight) / d_dims_f,
                vec2<f32>(0.001),
                vec2<f32>(0.999),
            );
        }

        // Shallow-water Beer-Lambert turquoise seabed attenuation
        let mu_shallow = u.jerlov_absorption_ior.xyz
            + vec3<f32>(0.16, 0.04, 0.08) * coastal_sediment;
        let beer_trans = exp(-mu_shallow * min(refr_ray_dist, 40.0));

        // Optional world-XZ chromatic RGB seabed caustics projection
        var caustics_rgb = vec3<f32>(0.0);
        if (u.caustics_params.w > 0.5 && u.caustics_params.z > 1e-4 && has_bed_hit && bottom_depth_m > 0.0 && bottom_depth_m < 14.0) {
            let caustics_uv = fract(bottom_world.xz * u.caustics_params.xy);
            let caustics_raw = max(
                textureSampleLevel(caustics_tex, ocean_samp, caustics_uv, 0.0).rgb,
                vec3<f32>(0.0),
            );
            let bank_fade = smoothstep(0.0, 0.45, bottom_depth_m);
            let caustics_w = exp(-bottom_depth_m * 0.75) * bank_fade * foam_clear * u.caustics_params.z;
            caustics_rgb = caustics_raw * caustics_w;
        }

        if (has_scene_color) {
            seabed_rgb = textureSampleLevel(scene_color_tex, coastal_samp, refr_uv, 0.0).rgb;
            let lit_seabed = seabed_rgb * (vec3<f32>(1.0) + caustics_rgb);
            water_body = mix(water_body, lit_seabed * beer_trans + sss_glow, beer_trans);
        } else {
            let shallow_jade = vec3<f32>(0.04, 0.28, 0.30) * diffuse_sun;
            let lit_jade = shallow_jade * (vec3<f32>(1.0) + caustics_rgb);
            water_body = mix(water_body, lit_jade + sss_glow, beer_trans * 0.65);
        }

        // Depth-binary-refined screen-space cliff/headland/pier reflection (skipped on far rings > 140 m)
        if (has_scene_color && view_dist <= 140.0 && fresnel_eff > 0.045 && shore_depth_blend > 0.25) {
            let quiet_n = normalize(vec3<f32>(-slope_sum.x * 0.56, 1.0, -slope_sum.y * 0.56));
            let refl_ray = reflect(-V, quiet_n);
            if (refl_ray.y > -0.05) {
                let bank_hit = reflect_bank(fin.world_pos, refl_ray, depth_dims, color_dims, roughness);
                let ssr_dist_fade = 1.0 - smoothstep(95.0, 140.0, view_dist);
                let ssr_w = bank_hit.weight * 0.78 * ssr_dist_fade * (1.0 - foam_clamped * 0.85);
                refl_color = mix(refl_color, bank_hit.color, ssr_w);
                ssr_used = clamp(ssr_w, 0.0, 1.0);
            }
        }

        // Capillary shoreline meniscus along the thin beach contact edge
        let meniscus = smoothstep(0.0, 0.015, vertical_depth_m)
            * (1.0 - smoothstep(0.015, 0.075, gap_m));
        meniscus_glow = (refl_color * 0.45 + sun_color * 0.12) * meniscus * foam_clear;
    }

    // Hybrid reflection (Gelatin-native idea): keep the screen-space hit where it was confident and
    // trace a hardware ray where it missed, so off-screen cliffs no longer turn into bright sky.
    let rt_quiet_n = normalize(vec3<f32>(-slope_sum.x * 0.56, 1.0, -slope_sum.y * 0.56));
    let rt_refl = rt_reflection(
        fin.world_pos,
        reflect(-V, rt_quiet_n),
        roughness,
        sky_amb,
        sun_dir,
        u.sun_color_sss.xyz,
    );
    refl_color = mix(refl_color, rt_refl.color, rt_refl.weight * (1.0 - ssr_used) * (1.0 - foam_clamped * 0.85));

    let sun_spec = ggx_spec + sun_glitter * (0.35 + 0.65 * shore_depth_blend);
    var ocean_rgb = mix(water_body, refl_color, fresnel_eff) + sun_spec + meniscus_glow;

    // Whitecap & coastal foam
    let foam_factor = clamp(foam * u.deep_color_foam.w, 0.0, 1.0)
        * smoothstep(0.0, 0.05, shore_depth_blend);
    let foam_lit = vec3<f32>(0.88, 0.93, 0.96) * (sun_color * (0.28 * NdotL + 0.08) + sky_amb * 0.48);
    ocean_rgb = mix(ocean_rgb, foam_lit, foam_factor);

    // Layered shoreline lace driven by real surface-to-bed gap, retaining organic breaks
    // rather than drawing a continuous white contour ring.
    if (has_scene_depth && has_bed_hit && gap_m < 0.44 && detail > 0.0) {
        let t_s = u.hex_params.w;
        let xz = fin.world_pos.xz;
        let runup = ocean_water_noise(xz * 1.35 + vec2<f32>(t_s * 0.13, -t_s * 0.19));
        let lace = ocean_water_noise(
            xz * 6.8 - vec2<f32>(t_s * 0.28, -t_s * 0.23) + runup * vec2<f32>(1.8, -2.3),
        );
        let foamy_gap = gap_m + (runup - 0.5) * 0.085;
        let margin = smoothstep(0.015, 0.075, foamy_gap)
            * (1.0 - smoothstep(0.10, 0.37, foamy_gap));
        let lace_cov = margin
            * smoothstep(0.56, 0.85, runup * 0.53 + lace * 0.55 + length(slope_sum) * 0.24)
            * detail
            * smoothstep(0.0, 0.05, shore_depth_blend);
        let lace_rgb = foam_lit * vec3<f32>(0.96, 1.0, 0.98);
        ocean_rgb = mix(ocean_rgb, lace_rgb, lace_cov * 0.68);
    }

    if (has_scene_depth && has_scene_color) {
        ocean_rgb = mix(seabed_rgb, ocean_rgb, shore_depth_blend);
    }

    // Smooth Rayleigh/Mie aerial perspective horizon fade (16 m -> 50 km)
    let view_ray = normalize(fin.world_pos - u.cam_pos_sea_level.xyz);
    let horizon_ray = normalize(vec3<f32>(view_ray.x, max(view_ray.y, 0.0002), view_ray.z));
    // aerial perspective is the air between the eye and the water: the sun that lights it is not
    // occluded by whatever shadows the surface (keeps fogged pixels converging to the sky)
    let horizon_sky = eval_ocean_sky(horizon_ray, sun_dir, u.sun_color_sss.xyz);

    let horizon_m = max(u.sky_horizon_dist.w, 100.0);
    let exp_fog = 1.0 - exp(-view_dist * max(u.sky_zenith_haze.w, 0.0));
    let edge_fade = smoothstep(horizon_m * 0.62, horizon_m * 0.96, view_dist);
    let fog = clamp(max(exp_fog, edge_fade), 0.0, 1.0);

    let final_rgb = mix(ocean_rgb, horizon_sky, fog);
    return vec4<f32>(final_rgb, 1.0);
}

@fragment
fn fs_ocean_cdlod(fin: OceanVsOut) -> @location(0) vec4<f32> {
    return eval_ocean_fragment_hdr(fin);
}

@fragment
fn fs_ocean_cdlod_mv(fin: OceanVsOut) -> OceanMvOut {
    let col = eval_ocean_fragment_hdr(fin);
    var mv = vec2<f32>(0.0);
    if (fin.curr_clip.w > 1e-4 && fin.prev_clip.w > 1e-4) {
        let curr_ndc = fin.curr_clip.xy / fin.curr_clip.w;
        let prev_ndc = fin.prev_clip.xy / fin.prev_clip.w;
        let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        mv = clamp(curr_uv - prev_uv, vec2<f32>(-2.0), vec2<f32>(2.0));
    }
    return OceanMvOut(col, vec4<f32>(mv, 0.0, 1.0));
}

@vertex
fn vs_ocean_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    let pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    return SkyVsOut(vec4<f32>(p.x, p.y, 1.0, 1.0), p);
}

fn eval_sky_fragment(fin: SkyVsOut) -> vec4<f32> {
    let world_h = u.inv_view_proj * vec4<f32>(fin.ndc.x, fin.ndc.y, 1.0, 1.0);
    let world_pt = world_h.xyz / max(abs(world_h.w), 1e-5);
    let ray_dir = normalize(world_pt - u.cam_pos_sea_level.xyz);
    let sun_dir = normalize(u.sun_dir_f0.xyz);
    let sky = eval_ocean_sky(ray_dir, sun_dir, u.sun_color_sss.xyz);
    return vec4<f32>(sky, 1.0);
}

@fragment
fn fs_ocean_sky(fin: SkyVsOut) -> @location(0) vec4<f32> {
    return eval_sky_fragment(fin);
}

@fragment
fn fs_ocean_sky_mv(fin: SkyVsOut) -> OceanMvOut {
    let sky = eval_sky_fragment(fin);
    let world_h = u.inv_view_proj * vec4<f32>(fin.ndc.x, fin.ndc.y, 1.0, 1.0);
    let world_pt = world_h.xyz / max(abs(world_h.w), 1e-5);
    let ray_dir = normalize(world_pt - u.cam_pos_sea_level.xyz);
    let far_world = u.cam_pos_sea_level.xyz + ray_dir * max(u.sky_horizon_dist.w, 1000.0);
    let prev_clip = u.prev_view_proj * vec4<f32>(far_world, 1.0);
    var mv = vec2<f32>(0.0);
    if (prev_clip.w > 1e-4) {
        let curr_uv = vec2<f32>(fin.ndc.x * 0.5 + 0.5, 0.5 - fin.ndc.y * 0.5);
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        mv = clamp(curr_uv - prev_uv, vec2<f32>(-2.0), vec2<f32>(2.0));
    }
    return OceanMvOut(sky, vec4<f32>(mv, 0.0, 1.0));
}
"#;

#[allow(dead_code)]
#[derive(Debug)]
struct CoastalTextureState {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    _meta_tex: wgpu::Texture,
    meta_view: wgpu::TextureView,
    width: u32,
    height: u32,
    pack_uniform_buf: wgpu::Buffer,
}

#[allow(dead_code)]
#[derive(Debug)]
struct RenderBgEntry {
    disp_view: wgpu::TextureView,
    nf_view: wgpu::TextureView,
    coastal_view: wgpu::TextureView,
    coastal_meta_view: wgpu::TextureView,
    scene_color_view: wgpu::TextureView,
    scene_depth_view: wgpu::TextureView,
    caustics_view: wgpu::TextureView,
    bg: wgpu::BindGroup,
}

#[allow(dead_code)]
#[derive(Debug)]
struct PackBgEntry {
    waves_buf: wgpu::Buffer,
    sdf_buf: wgpu::Buffer,
    lip_buf: wgpu::Buffer,
    coastal_view: wgpu::TextureView,
    coastal_meta_view: wgpu::TextureView,
    bg: wgpu::BindGroup,
}

#[allow(dead_code)]
#[derive(Debug, Default)]
struct OceanBgCache {
    render_entries: Vec<RenderBgEntry>,
    pack_entries: Vec<PackBgEntry>,
}

/// Ray-query ocean pipelines and the host scene bound to them (see [`crate::ocean_rt`]).
#[derive(Debug)]
struct OceanRtState {
    bgl: wgpu::BindGroupLayout,
    pipeline_depth: Option<wgpu::RenderPipeline>,
    pipeline_nodepth: wgpu::RenderPipeline,
    mv_pipeline_depth: Option<wgpu::RenderPipeline>,
    mv_pipeline_nodepth: wgpu::RenderPipeline,
    params_buf: wgpu::Buffer,
    palette_len: u32,
    config: OceanRayTracingConfig,
    bind_group: Option<wgpu::BindGroup>,
}

/// Hardware `wgpu 30` GPU frustum-culled CDLOD / geometry-clipmap infinite ocean renderer.
#[derive(Debug)]
pub struct InfiniteOceanRenderer {
    config: InfiniteOceanConfig,
    uniform_buf: wgpu::Buffer,
    tile_vertex_buf: wgpu::Buffer,
    tile_index_buf: wgpu::Buffer,
    tile_index_count: u32,
    indirect_args_buf: wgpu::Buffer,
    visible_patches_buf: wgpu::Buffer,
    ocean_sampler: wgpu::Sampler,
    coastal_sampler: wgpu::Sampler,
    _fallback_coastal_tex: wgpu::Texture,
    fallback_coastal_view: wgpu::TextureView,
    _fallback_coastal_meta_tex: wgpu::Texture,
    fallback_coastal_meta_view: wgpu::TextureView,
    _fallback_scene_color_tex: wgpu::Texture,
    fallback_scene_color_view: wgpu::TextureView,
    _fallback_scene_depth_tex: wgpu::Texture,
    fallback_scene_depth_view: wgpu::TextureView,
    _fallback_caustics_tex: wgpu::Texture,
    fallback_caustics_view: wgpu::TextureView,
    bound_coastal_view: Option<wgpu::TextureView>,
    bound_coastal_meta_view: Option<wgpu::TextureView>,
    bound_scene_color_view: Option<wgpu::TextureView>,
    bound_scene_depth_view: Option<wgpu::TextureView>,
    bound_caustics_view: Option<wgpu::TextureView>,
    caustics_params: [f32; 4],
    coastal_state: Option<CoastalTextureState>,
    cull_pipeline: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,
    #[allow(dead_code)]
    pack_bgl: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    pack_pipeline: wgpu::ComputePipeline,
    render_bgl: wgpu::BindGroupLayout,
    ocean_pipeline_depth: Option<wgpu::RenderPipeline>,
    ocean_pipeline_nodepth: wgpu::RenderPipeline,
    ocean_mv_pipeline_depth: Option<wgpu::RenderPipeline>,
    ocean_mv_pipeline_nodepth: wgpu::RenderPipeline,
    sky_pipeline_depth: Option<wgpu::RenderPipeline>,
    sky_pipeline_nodepth: wgpu::RenderPipeline,
    sky_mv_pipeline_depth: Option<wgpu::RenderPipeline>,
    sky_mv_pipeline_nodepth: wgpu::RenderPipeline,
    bg_cache: Mutex<OceanBgCache>,
    rt: Option<OceanRtState>,
}

impl InfiniteOceanRenderer {
    /// Allocate the reusable `N×N` CDLOD patch mesh, indirect cull buffers, samplers,
    /// fallback coastal texture, and compute/render pipelines.
    pub fn new(device: &wgpu::Device, config: InfiniteOceanConfig) -> Result<Self, NeptuneError> {
        let tile_grid_size = config.sanitized_tile_grid_size();
        let verts_per_side = tile_grid_size + 1;
        let mut vertices = Vec::with_capacity((verts_per_side * verts_per_side) as usize);
        for z in 0..verts_per_side {
            for x in 0..verts_per_side {
                vertices.push([x as f32, z as f32]);
            }
        }
        let mut indices = Vec::with_capacity((tile_grid_size * tile_grid_size * 6) as usize);
        for z in 0..tile_grid_size {
            for x in 0..tile_grid_size {
                let i00 = z * verts_per_side + x;
                let i10 = i00 + 1;
                let i01 = i00 + verts_per_side;
                let i11 = i01 + 1;
                // Diagonal (0,0)-(1,1) matches CDLOD odd-vertex border morphing with zero flips.
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }
        let tile_index_count = indices.len() as u32;

        let tile_vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_cdlod_tile_vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let tile_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_cdlod_tile_indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let init_uniforms = InfiniteOceanUniforms::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_cdlod_uniforms"),
            contents: bytemuck::bytes_of(&init_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let indirect_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_cdlod_indirect_args"),
            contents: &[0u8; 32],
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        let visible_patches_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_cdlod_visible_patches"),
            size: u64::from(OCEAN_MAX_CANDIDATE_PATCHES)
                * (std::mem::size_of::<GpuOceanPatchInstance>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let ocean_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ocean_ifft_trilinear_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let coastal_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ocean_coastal_swe_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fallback_coastal_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_fallback_coastal_1x1"),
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
        });
        let fallback_coastal_view =
            fallback_coastal_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_coastal_meta_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_fallback_coastal_meta_1x1"),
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
        });
        let fallback_coastal_meta_view =
            fallback_coastal_meta_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_scene_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_fallback_scene_color_1x1"),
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
        });
        let fallback_scene_color_view =
            fallback_scene_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_scene_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_fallback_scene_depth_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let fallback_scene_depth_view =
            fallback_scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let fallback_caustics_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_fallback_caustics_1x1"),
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
        });
        let fallback_caustics_view =
            fallback_caustics_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Compute pipeline: CDLOD frustum culling & DrawIndexedIndirectArgs emission
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_cdlod_cull_wgsl"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_CDLOD_CULL_WGSL.into()),
        });
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_cdlod_cull_bgl"),
            entries: &[
                bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_cdlod_cull_pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_ocean_cdlod_cull"),
            layout: Some(&cull_pl),
            module: &cull_shader,
            entry_point: Some("cs_ocean_cdlod_cull"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_cdlod_cull_bg"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indirect_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: visible_patches_buf.as_entire_binding(),
                },
            ],
        });

        // Compute pipeline: optional CoastlineCurlGpu -> Rgba16Float shore texture adapter
        let pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_pack_coastline_wgsl"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_PACK_COASTLINE_WGSL.into()),
        });
        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_pack_coastline_bgl"),
            entries: &[
                bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                bgl_storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                bgl_storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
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
                bgl_storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_pack_coastline_pl"),
            bind_group_layouts: &[Some(&pack_bgl)],
            immediate_size: 0,
        });
        let pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_pack_coastline_curl"),
            layout: Some(&pack_pl),
            module: &pack_shader,
            entry_point: Some("cs_pack_coastline_curl"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });

        // Render pipelines: CDLOD ocean + sky backdrop (with/without depth, with/without Rg16Float MV)
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_RENDER_WGSL.into()),
        });
        let vf_stages = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_render_bgl"),
            entries: &[
                bgl_uniform_entry(0, vf_stages),
                bgl_storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vf_stages,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: vf_stages,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: vf_stages,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: vf_stages,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: vf_stages,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_render_pl"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });

        let make_ocean_pipe =
            |label: &str, depth_fmt: Option<wgpu::TextureFormat>, with_mv: bool| {
                create_ocean_surface_pipeline(
                    device,
                    &config,
                    &render_pl,
                    &render_shader,
                    label,
                    depth_fmt,
                    with_mv,
                )
            };

        let make_sky_pipe = |label: &str,
                             depth_fmt: Option<wgpu::TextureFormat>,
                             with_mv: bool| {
            let targets_no_mv = [Some(wgpu::ColorTargetState {
                format: config.color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            let targets_mv = [
                Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: config.motion_vector_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN,
                }),
            ];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&render_pl),
                vertex: wgpu::VertexState {
                    module: &render_shader,
                    entry_point: Some("vs_ocean_sky"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_shader,
                    entry_point: Some(if with_mv {
                        "fs_ocean_sky_mv"
                    } else {
                        "fs_ocean_sky"
                    }),
                    targets: if with_mv { &targets_mv } else { &targets_no_mv },
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: depth_fmt.map(|format| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let ocean_pipeline_depth = config
            .depth_format
            .map(|fmt| make_ocean_pipe("ocean_cdlod_pipeline_depth", Some(fmt), false));
        let ocean_pipeline_nodepth = make_ocean_pipe("ocean_cdlod_pipeline_nodepth", None, false);
        let ocean_mv_pipeline_depth = config
            .depth_format
            .map(|fmt| make_ocean_pipe("ocean_cdlod_mv_pipeline_depth", Some(fmt), true));
        let ocean_mv_pipeline_nodepth =
            make_ocean_pipe("ocean_cdlod_mv_pipeline_nodepth", None, true);

        let sky_pipeline_depth = config
            .depth_format
            .map(|fmt| make_sky_pipe("ocean_sky_pipeline_depth", Some(fmt), false));
        let sky_pipeline_nodepth = make_sky_pipe("ocean_sky_pipeline_nodepth", None, false);
        let sky_mv_pipeline_depth = config
            .depth_format
            .map(|fmt| make_sky_pipe("ocean_sky_mv_pipeline_depth", Some(fmt), true));
        let sky_mv_pipeline_nodepth = make_sky_pipe("ocean_sky_mv_pipeline_nodepth", None, true);

        Ok(Self {
            config,
            uniform_buf,
            tile_vertex_buf,
            tile_index_buf,
            tile_index_count,
            indirect_args_buf,
            visible_patches_buf,
            ocean_sampler,
            coastal_sampler,
            _fallback_coastal_tex: fallback_coastal_tex,
            fallback_coastal_view,
            _fallback_coastal_meta_tex: fallback_coastal_meta_tex,
            fallback_coastal_meta_view,
            _fallback_scene_color_tex: fallback_scene_color_tex,
            fallback_scene_color_view,
            _fallback_scene_depth_tex: fallback_scene_depth_tex,
            fallback_scene_depth_view,
            _fallback_caustics_tex: fallback_caustics_tex,
            fallback_caustics_view,
            bound_coastal_view: None,
            bound_coastal_meta_view: None,
            bound_scene_color_view: None,
            bound_scene_depth_view: None,
            bound_caustics_view: None,
            caustics_params: [0.0, 0.0, 0.0, 0.0],
            coastal_state: None,
            cull_pipeline,
            cull_bg,
            pack_bgl,
            pack_pipeline,
            render_bgl,
            ocean_pipeline_depth,
            ocean_pipeline_nodepth,
            ocean_mv_pipeline_depth,
            ocean_mv_pipeline_nodepth,
            sky_pipeline_depth,
            sky_pipeline_nodepth,
            sky_mv_pipeline_depth,
            sky_mv_pipeline_nodepth,
            bg_cache: Mutex::new(OceanBgCache::default()),
            rt: None,
        })
    }

    /// Current renderer configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &InfiniteOceanConfig {
        &self.config
    }

    /// Replace runtime shading/culling parameters in place (format changes require recreating the renderer).
    #[inline]
    pub fn set_config(&mut self, config: InfiniteOceanConfig) {
        self.config = config;
    }

    /// Adjust HPG 2024 hexagonal aperiodic tiling strength (`0.0` = periodic, `1.0` = full aperiodic).
    #[inline]
    pub fn set_hex_tiling_strength(&mut self, strength: f32) {
        self.config.hex_tiling_strength = strength.clamp(0.0, 1.0);
    }

    /// Toggle whether `encode_render` draws the fullscreen Rayleigh/Mie sky backdrop.
    #[inline]
    pub fn set_render_sky_backdrop(&mut self, enabled: bool) {
        self.config.render_sky_backdrop = enabled;
    }

    /// Toggle 6-plane GPU frustum culling (`false` keeps all 360° rings active).
    #[inline]
    pub fn set_enable_frustum_cull(&mut self, enabled: bool) {
        self.config.enable_frustum_cull = enabled;
    }

    /// Bind an external `Rgba16Float` shallow-water/shoreline displacement+mask texture
    /// (`[disp_x, disp_y, disp_z, surf_mask]`) with world XZ bounds `[origin_x, origin_z, size_x, size_z]`.
    /// Callers binding only this 1 texture cleanly fall back to the 1x1 zeroed `coastal_meta_tex`.
    pub fn bind_coastal_swe_texture(
        &mut self,
        coastal_view: &wgpu::TextureView,
        bounds_xz_size: [f32; 4],
        blend_width_m: f32,
    ) {
        self.bound_coastal_view = Some(coastal_view.clone());
        self.bound_coastal_meta_view = None;
        self.config.swe_shore_bounds = bounds_xz_size;
        self.config.swe_blend_width_m = blend_width_m.max(0.5);
    }

    /// Disable coastal SWE shore blending and revert to pure open-ocean IFFT waves.
    pub fn clear_coastal_swe_texture(&mut self) {
        self.bound_coastal_view = None;
        self.bound_coastal_meta_view = None;
        self.config.swe_shore_bounds = [0.0, 0.0, 0.0, 0.0];
    }

    /// Whether `device` was opened with [`wgpu::Features::EXPERIMENTAL_RAY_QUERY`], which
    /// [`Self::bind_ray_traced_scene`] needs.
    #[must_use]
    pub fn supports_ray_tracing(device: &wgpu::Device) -> bool {
        device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    }

    /// Bind (or with `None`, unbind) a host scene TLAS for hardware ray-traced scene shadows on
    /// the water and hybrid SSR + ray-traced reflections (see [`crate::ocean_rt`]).
    ///
    /// The ray-query pipelines are compiled on the first call. The TLAS must already be built
    /// (or be built in the same submission, before `encode_render`). Rebind after rebuilding
    /// the TLAS with a different instance count or a new palette; per-frame instance transform
    /// updates of the same TLAS need no rebind.
    ///
    /// # Errors
    /// [`NeptuneError::Execution`] when the device lacks `EXPERIMENTAL_RAY_QUERY`.
    pub fn bind_ray_traced_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Option<OceanRayTracedScene<'_>>,
        config: OceanRayTracingConfig,
    ) -> Result<(), NeptuneError> {
        let Some(scene) = scene else {
            if let Some(rt) = self.rt.as_mut() {
                rt.bind_group = None;
                rt.config = config;
            }
            return Ok(());
        };
        if !Self::supports_ray_tracing(device) {
            return Err(NeptuneError::Execution(
                "ray-traced ocean needs wgpu::Features::EXPERIMENTAL_RAY_QUERY on the device"
                    .into(),
            ));
        }
        if self.rt.is_none() {
            self.rt = Some(self.create_rt_state(device, config)?);
        }
        let rt = self.rt.as_mut().expect("rt state just created");

        let palette: Vec<[f32; 4]> = if scene.instance_albedo.is_empty() {
            vec![[0.18, 0.17, 0.16, 1.0]]
        } else {
            scene.instance_albedo.to_vec()
        };
        rt.palette_len = scene.instance_albedo.len() as u32;
        let albedo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_rt_albedo_palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: wgpu::BufferUsages::STORAGE,
        });
        rt.config = config;
        queue.write_buffer(
            &rt.params_buf,
            0,
            bytemuck::bytes_of(&config.to_gpu(rt.palette_len)),
        );
        rt.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_rt_bg"),
            layout: &rt.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::AccelerationStructure(scene.tlas),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: albedo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rt.params_buf.as_entire_binding(),
                },
            ],
        }));
        Ok(())
    }

    /// Change ray-tracing tuning (shadow softness, which effects run) without rebinding the TLAS.
    pub fn set_ray_tracing_config(&mut self, queue: &wgpu::Queue, config: OceanRayTracingConfig) {
        if let Some(rt) = self.rt.as_mut() {
            rt.config = config;
            queue.write_buffer(
                &rt.params_buf,
                0,
                bytemuck::bytes_of(&config.to_gpu(rt.palette_len)),
            );
        }
    }

    /// Whether `encode_render` currently uses the ray-query pipelines.
    #[must_use]
    pub fn ray_traced_scene_bound(&self) -> bool {
        self.rt.as_ref().is_some_and(|rt| rt.bind_group.is_some())
    }

    fn create_rt_state(
        &self,
        device: &wgpu::Device,
        config: OceanRayTracingConfig,
    ) -> Result<OceanRtState, NeptuneError> {
        let src = crate::ocean_rt::ray_traced_wgsl(OCEAN_RENDER_WGSL).ok_or_else(|| {
            NeptuneError::Execution("ocean WGSL lost its ray-query hook region".into())
        })?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_render_rt_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_rt_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                bgl_storage_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                bgl_uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_render_rt_pl"),
            bind_group_layouts: &[Some(&self.render_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let cfg = &self.config;
        let make = |label: &str, depth: Option<wgpu::TextureFormat>, mv: bool| {
            create_ocean_surface_pipeline(device, cfg, &layout, &module, label, depth, mv)
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_rt_params"),
            contents: bytemuck::bytes_of(&GpuOceanRtParams::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Ok(OceanRtState {
            pipeline_depth: cfg
                .depth_format
                .map(|f| make("ocean_cdlod_rt_pipeline_depth", Some(f), false)),
            pipeline_nodepth: make("ocean_cdlod_rt_pipeline_nodepth", None, false),
            mv_pipeline_depth: cfg
                .depth_format
                .map(|f| make("ocean_cdlod_rt_mv_pipeline_depth", Some(f), true)),
            mv_pipeline_nodepth: make("ocean_cdlod_rt_mv_pipeline_nodepth", None, true),
            bgl,
            params_buf,
            palette_len: 0,
            config,
            bind_group: None,
        })
    }

    /// Bind optional pre-ocean opaque `scene_color` (`Rgba16Float` / filterable) and `scene_depth`
    /// (`Depth32Float`) snapshots for depth-binary-refined screen-space cliff/shoreline reflection
    /// (`reflect_bank`), depth-discontinuity-safe Beer-Lambert shallow seabed refraction
    /// (`bend_weight`), capillary shoreline meniscus, layered shoreline lace, and smooth depth
    /// feathering.
    ///
    /// Pass `None` to either parameter to revert that channel to its 1x1 fallback view.
    /// When bound, views must be readable snapshots distinct from the active render pass targets.
    pub fn bind_scene_optics(
        &mut self,
        scene_color: Option<&wgpu::TextureView>,
        scene_depth: Option<&wgpu::TextureView>,
    ) {
        self.bound_scene_color_view = scene_color.cloned();
        self.bound_scene_depth_view = scene_depth.cloned();
    }

    /// Bind an optional `Rgba16Float` chromatic caustics texture (for example,
    /// `FluxCausticsGpu::caustics_view()`) projected across world-XZ onto refracted shallow
    /// seabeds weighted by `exp(-depth * 0.75) * bank_fade * (1.0 - foam)`.
    ///
    /// `scale_and_intensity` packs `[uv_scale_x, uv_scale_z, intensity, _reserved]`.
    /// Pass `None` to revert to the 1x1 black fallback texture with zero sampling cost.
    pub fn bind_caustics_texture(
        &mut self,
        caustics_view: Option<&wgpu::TextureView>,
        scale_and_intensity: [f32; 4],
    ) {
        self.bound_caustics_view = caustics_view.cloned();
        self.caustics_params = if caustics_view.is_some() {
            [
                scale_and_intensity[0].max(0.0),
                scale_and_intensity[1].max(0.0),
                scale_and_intensity[2].max(0.0),
                1.0,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
    }

    /// Pack live [`CoastlineCurlGpu`] breaking-wave displacement, surf-zone mask, foam,
    /// breaking-crest lip, and sediment masks into internal `Rgba16Float` textures and activate
    /// seamless coastal ocean blending.
    #[cfg(feature = "swe")]
    pub fn update_from_coastline_curl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        curl: &CoastlineCurlGpu,
        domain_origin_xz: [f32; 2],
        blend_width_m: f32,
    ) {
        let cfg = curl.config();
        let (w, h) = cfg.sanitized_dims();
        let recreate = self
            .coastal_state
            .as_ref()
            .is_none_or(|st| st.width != w || st.height != h);
        if recreate {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ocean_coastal_curl_rgba16f"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let meta_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ocean_coastal_meta_rgba16f"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let meta_view = meta_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let pack_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ocean_pack_coastline_uniforms"),
                contents: bytemuck::bytes_of(&CoastlinePackUniforms {
                    dims: [w, h, 0, 0],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            self.coastal_state = Some(CoastalTextureState {
                _tex: tex,
                view,
                _meta_tex: meta_tex,
                meta_view,
                width: w,
                height: h,
                pack_uniform_buf,
            });
        }

        let st = self
            .coastal_state
            .as_ref()
            .expect("coastal state initialized");
        let pack_u = CoastlinePackUniforms {
            dims: [w, h, 0, 0],
        };
        queue.write_buffer(&st.pack_uniform_buf, 0, bytemuck::bytes_of(&pack_u));

        let waves_buf = curl.wave_field_buffer();
        let sdf_buf = curl.sdf_buffer();
        let lip_buf = curl.curl_lip_buffer();
        let pack_bg = {
            let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.pack_entries.iter().find(|e| {
                &e.waves_buf == waves_buf
                    && &e.sdf_buf == sdf_buf
                    && &e.lip_buf == lip_buf
                    && e.coastal_view == st.view
                    && e.coastal_meta_view == st.meta_view
            }) {
                entry.bg.clone()
            } else {
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ocean_pack_coastline_bg"),
                    layout: &self.pack_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: st.pack_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: waves_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sdf_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&st.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: lip_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&st.meta_view),
                        },
                    ],
                });
                if cache.pack_entries.len() >= 4 {
                    cache.pack_entries.remove(0);
                }
                cache.pack_entries.push(PackBgEntry {
                    waves_buf: waves_buf.clone(),
                    sdf_buf: sdf_buf.clone(),
                    lip_buf: lip_buf.clone(),
                    coastal_view: st.view.clone(),
                    coastal_meta_view: st.meta_view.clone(),
                    bg: bg.clone(),
                });
                bg
            }
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ocean_pack_coastline_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pack_pipeline);
            pass.set_bind_group(0, &pack_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        let cell_m = cfg.cell_size.max(0.05);
        self.bound_coastal_view = Some(st.view.clone());
        self.bound_coastal_meta_view = Some(st.meta_view.clone());
        self.config.swe_shore_bounds = [
            domain_origin_xz[0],
            domain_origin_xz[1],
            (w as f32) * cell_m,
            (h as f32) * cell_m,
        ];
        self.config.swe_blend_width_m = blend_width_m.max(0.5);
    }

    fn build_uniforms(
        &self,
        ocean: &IfftOceanGpu,
        camera: &InfiniteOceanCamera,
        back_to_front: bool,
    ) -> InfiniteOceanUniforms {
        let vp = Mat4::from_cols_array_2d(&camera.view_proj);
        let inv_vp = vp.inverse().to_cols_array_2d();
        let sun = Vec3::from_array(self.config.sun_dir).normalize_or(Vec3::new(0.42, 0.36, -0.83));
        let ocfg = ocean.config();
        let tile_grid = self.config.sanitized_tile_grid_size();
        let ring_count = self.config.sanitized_ring_count();
        let swe_enabled = if self.bound_coastal_view.is_some()
            && self.config.swe_shore_bounds[2] > 0.1
            && self.config.swe_shore_bounds[3] > 0.1
        {
            1.0
        } else {
            0.0
        };

        InfiniteOceanUniforms {
            view_proj: camera.view_proj,
            prev_view_proj: camera.prev_view_proj,
            inv_view_proj: inv_vp,
            cam_pos_sea_level: [
                camera.position[0],
                camera.position[1],
                camera.position[2],
                self.config.sea_level_y,
            ],
            sun_dir_f0: [sun.x, sun.y, sun.z, self.config.fresnel_f0.clamp(0.0, 0.25)],
            sun_color_sss: [
                self.config.sun_color[0],
                self.config.sun_color[1],
                self.config.sun_color[2],
                self.config.sss_strength.max(0.0),
            ],
            sky_zenith_haze: [
                self.config.sky_zenith[0],
                self.config.sky_zenith[1],
                self.config.sky_zenith[2],
                self.config.aerial_haze_density.max(0.0),
            ],
            sky_horizon_dist: [
                self.config.sky_horizon[0],
                self.config.sky_horizon[1],
                self.config.sky_horizon[2],
                self.config.horizon_distance_m.max(100.0),
            ],
            cascade_patch_sizes: [
                ocfg.cascades[0].patch_length_m.max(1.0),
                ocfg.cascades[1].patch_length_m.max(1.0),
                ocfg.cascades[2].patch_length_m.max(1.0),
                ocean.grid_size() as f32,
            ],
            jerlov_absorption_ior: [
                self.config.jerlov_absorption[0].max(0.0),
                self.config.jerlov_absorption[1].max(0.0),
                self.config.jerlov_absorption[2].max(0.0),
                1.333,
            ],
            deep_color_foam: [
                self.config.deep_scatter_color[0],
                self.config.deep_scatter_color[1],
                self.config.deep_scatter_color[2],
                self.config.foam_strength.max(0.0),
            ],
            hex_params: [
                self.config.hex_tiling_strength.clamp(0.0, 1.0),
                self.config.hex_scale.max(0.1),
                self.config.hex_sharpness.clamp(1.0, 8.0),
                camera.time_secs,
            ],
            swe_shore_bounds: self.config.swe_shore_bounds,
            swe_blend_params: [
                self.config.swe_blend_width_m.max(0.5),
                self.config.swe_shore_fade_m.max(1.0),
                swe_enabled,
                self.config.swe_coastal_foam_boost.max(0.0),
            ],
            caustics_params: self.caustics_params,
            cdlod_params: [
                self.config.inner_tile_size_m.max(1.0),
                tile_grid as f32,
                self.config.max_horiz_chop_m.max(0.0),
                self.config.max_vert_amp_m.max(0.1),
            ],
            cdlod_counts: [
                ring_count,
                self.tile_index_count,
                u32::from(back_to_front),
                u32::from(self.config.enable_frustum_cull),
            ],
        }
    }

    fn get_or_create_render_bg(
        &self,
        device: &wgpu::Device,
        disp_view: &wgpu::TextureView,
        nf_view: &wgpu::TextureView,
        active_depth_view: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let coastal_view = self
            .bound_coastal_view
            .as_ref()
            .unwrap_or(&self.fallback_coastal_view);
        let coastal_meta_view = self
            .bound_coastal_meta_view
            .as_ref()
            .unwrap_or(&self.fallback_coastal_meta_view);
        let scene_color_view = self
            .bound_scene_color_view
            .as_ref()
            .unwrap_or(&self.fallback_scene_color_view);
        let scene_depth_view = match (&self.bound_scene_depth_view, active_depth_view) {
            (Some(sd), Some(dv)) if sd == dv => &self.fallback_scene_depth_view,
            (Some(sd), _) => sd,
            (None, _) => &self.fallback_scene_depth_view,
        };
        let caustics_view = self
            .bound_caustics_view
            .as_ref()
            .unwrap_or(&self.fallback_caustics_view);
        let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.render_entries.iter().find(|e| {
            &e.disp_view == disp_view
                && &e.nf_view == nf_view
                && &e.coastal_view == coastal_view
                && &e.coastal_meta_view == coastal_meta_view
                && &e.scene_color_view == scene_color_view
                && &e.scene_depth_view == scene_depth_view
                && &e.caustics_view == caustics_view
        }) {
            return entry.bg.clone();
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_render_bg"),
            layout: &self.render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.visible_patches_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(disp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(nf_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.ocean_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(coastal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.coastal_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(coastal_meta_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(scene_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(caustics_view),
                },
            ],
        });
        if cache.render_entries.len() >= 4 {
            cache.render_entries.remove(0);
        }
        cache.render_entries.push(RenderBgEntry {
            disp_view: disp_view.clone(),
            nf_view: nf_view.clone(),
            coastal_view: coastal_view.clone(),
            coastal_meta_view: coastal_meta_view.clone(),
            scene_color_view: scene_color_view.clone(),
            scene_depth_view: scene_depth_view.clone(),
            caustics_view: caustics_view.clone(),
            bg: bg.clone(),
        });
        bg
    }

    /// Update uniforms and dispatch `cs_ocean_cdlod_cull` to build visible ring patches &
    /// `DrawIndexedIndirectArgs` (`index_count, instance_count, 0, 0, 0`).
    pub fn encode_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ocean: &IfftOceanGpu,
        camera: &InfiniteOceanCamera,
        back_to_front: bool,
    ) {
        let uniforms = self.build_uniforms(ocean, camera, back_to_front);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ocean_cdlod_cull_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.cull_pipeline);
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Cull concentric CDLOD rings and render the infinite ocean surface (plus optional sky backdrop)
    /// into `color_view` using `draw_indexed_indirect`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ocean: &IfftOceanGpu,
        camera: &InfiniteOceanCamera,
        color_view: &wgpu::TextureView,
        depth_view: Option<&wgpu::TextureView>,
    ) {
        self.encode_render_core(
            device,
            queue,
            encoder,
            ocean,
            camera,
            color_view,
            None,
            depth_view,
        );
    }

    /// Cull concentric CDLOD rings and render the infinite ocean surface together with `Rg16Float`
    /// TAA UV-space motion vectors (`curr_uv - prev_uv`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_render_with_motion_vectors(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ocean: &IfftOceanGpu,
        camera: &InfiniteOceanCamera,
        color_view: &wgpu::TextureView,
        motion_vectors_view: &wgpu::TextureView,
        depth_view: Option<&wgpu::TextureView>,
    ) {
        self.encode_render_core(
            device,
            queue,
            encoder,
            ocean,
            camera,
            color_view,
            Some(motion_vectors_view),
            depth_view,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_render_core(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ocean: &IfftOceanGpu,
        camera: &InfiniteOceanCamera,
        color_view: &wgpu::TextureView,
        motion_vectors_view: Option<&wgpu::TextureView>,
        depth_view: Option<&wgpu::TextureView>,
    ) {
        let use_depth = depth_view.is_some() && self.config.depth_format.is_some();
        // When no hardware depth buffer is attached, emit rings back-to-front for clean occlusion.
        self.encode_cull(queue, encoder, ocean, camera, !use_depth);

        let render_bg = self.get_or_create_render_bg(
            device,
            ocean.displacement_view(),
            ocean.normal_foam_view(),
            if use_depth { depth_view } else { None },
        );

        let color_load = if self.config.clear_color_on_render {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(self.config.sky_horizon[0]),
                g: f64::from(self.config.sky_horizon[1]),
                b: f64::from(self.config.sky_horizon[2]),
                a: 1.0,
            })
        } else {
            wgpu::LoadOp::Load
        };
        let color_att = Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: color_load,
                store: wgpu::StoreOp::Store,
            },
        });
        let mv_att = motion_vectors_view.map(|mv| wgpu::RenderPassColorAttachment {
            view: mv,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        });
        let attachments_no_mv = [color_att.clone()];
        let attachments_mv = [color_att, mv_att];

        let depth_attachment = if use_depth {
            depth_view.map(|dv| wgpu::RenderPassDepthStencilAttachment {
                view: dv,
                depth_ops: Some(wgpu::Operations {
                    load: if self.config.clear_depth_on_render {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            })
        } else {
            None
        };

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("infinite_ocean_cdlod_render_pass"),
            color_attachments: if motion_vectors_view.is_some() {
                &attachments_mv
            } else {
                &attachments_no_mv
            },
            depth_stencil_attachment: depth_attachment,
            ..Default::default()
        });

        if self.config.render_sky_backdrop {
            let sky_pipe = match (use_depth, motion_vectors_view.is_some()) {
                (true, false) => self
                    .sky_pipeline_depth
                    .as_ref()
                    .unwrap_or(&self.sky_pipeline_nodepth),
                (false, false) => &self.sky_pipeline_nodepth,
                (true, true) => self
                    .sky_mv_pipeline_depth
                    .as_ref()
                    .unwrap_or(&self.sky_mv_pipeline_nodepth),
                (false, true) => &self.sky_mv_pipeline_nodepth,
            };
            rpass.set_pipeline(sky_pipe);
            rpass.set_bind_group(0, &render_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        let ocean_pipe = match (use_depth, motion_vectors_view.is_some()) {
            (true, false) => self
                .ocean_pipeline_depth
                .as_ref()
                .unwrap_or(&self.ocean_pipeline_nodepth),
            (false, false) => &self.ocean_pipeline_nodepth,
            (true, true) => self
                .ocean_mv_pipeline_depth
                .as_ref()
                .unwrap_or(&self.ocean_mv_pipeline_nodepth),
            (false, true) => &self.ocean_mv_pipeline_nodepth,
        };
        let rt_bound = self
            .rt
            .as_ref()
            .and_then(|rt| rt.bind_group.as_ref().map(|bg| (rt, bg)));
        if let Some((rt, rt_bg)) = rt_bound {
            let rt_pipe = match (use_depth, motion_vectors_view.is_some()) {
                (true, false) => rt.pipeline_depth.as_ref().unwrap_or(&rt.pipeline_nodepth),
                (false, false) => &rt.pipeline_nodepth,
                (true, true) => rt
                    .mv_pipeline_depth
                    .as_ref()
                    .unwrap_or(&rt.mv_pipeline_nodepth),
                (false, true) => &rt.mv_pipeline_nodepth,
            };
            rpass.set_pipeline(rt_pipe);
            rpass.set_bind_group(1, rt_bg, &[]);
        } else {
            rpass.set_pipeline(ocean_pipe);
        }
        rpass.set_bind_group(0, &render_bg, &[]);
        rpass.set_vertex_buffer(0, self.tile_vertex_buf.slice(..));
        rpass.set_index_buffer(self.tile_index_buf.slice(..), wgpu::IndexFormat::Uint32);
        rpass.draw_indexed_indirect(&self.indirect_args_buf, 0);
    }

    /// GPU indirect draw argument buffer (`DrawIndexedIndirectArgs` at offset 0).
    #[inline]
    #[must_use]
    pub const fn indirect_args_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_args_buf
    }

    /// GPU buffer of surviving visible [`GpuOceanPatchInstance`] descriptors.
    #[inline]
    #[must_use]
    pub const fn visible_patches_buffer(&self) -> &wgpu::Buffer {
        &self.visible_patches_buf
    }

    /// Total steady-state GPU VRAM (buffers + textures) allocated by [`InfiniteOceanRenderer`] in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let base = self.uniform_buf.size()
            + self.tile_vertex_buf.size()
            + self.tile_index_buf.size()
            + self.indirect_args_buf.size()
            + self.visible_patches_buf.size()
            + 8 // 1x1 Rgba16Float fallback coastal texture
            + 8 // 1x1 Rgba16Float fallback coastal meta texture
            + 8 // 1x1 Rgba16Float fallback scene color texture
            + 4 // 1x1 Depth32Float fallback scene depth texture
            + 8; // 1x1 Rgba16Float fallback caustics texture
        let coastal = self.coastal_state.as_ref().map_or(0, |st| {
            u64::from(st.width) * u64::from(st.height) * 16 + st.pack_uniform_buf.size()
        });
        (base + coastal) as usize
    }

    /// Read back GPU cull statistics and surviving visible [`GpuOceanPatchInstance`] entries.
    pub fn readback_cull_stats(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<OceanCullReadback, NeptuneError> {
        let args_bytes = 20u64;
        let args_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_cull_args_readback"),
            size: args_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let patch_stride = std::mem::size_of::<GpuOceanPatchInstance>() as u64;
        let patches_bytes = u64::from(OCEAN_MAX_CANDIDATE_PATCHES) * patch_stride;
        let patches_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_cull_patches_readback"),
            size: patches_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ocean_cull_readback_enc"),
        });
        enc.copy_buffer_to_buffer(&self.indirect_args_buf, 0, &args_staging, 0, args_bytes);
        enc.copy_buffer_to_buffer(
            &self.visible_patches_buf,
            0,
            &patches_staging,
            0,
            patches_bytes,
        );
        queue.submit(Some(enc.finish()));

        let args_raw = read_staging_bytes(device, &args_staging)?;
        let args_words: &[u32] = bytemuck::cast_slice(&args_raw);
        let index_count = args_words[0];
        let instance_count = args_words[1];
        let first_index = args_words[2];
        let base_vertex = args_words[3] as i32;
        let first_instance = args_words[4];

        let patches_raw = read_staging_bytes(device, &patches_staging)?;
        let all_patches: &[GpuOceanPatchInstance] = bytemuck::cast_slice(&patches_raw);
        let count = (instance_count as usize).min(all_patches.len());

        Ok(OceanCullReadback {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
            total_candidates: self.config.total_candidate_patches(),
            patches: all_patches[..count].to_vec(),
        })
    }
}

/// Build one CDLOD ocean surface pipeline (raster or ray-query variant share this descriptor).
#[allow(clippy::too_many_arguments)]
fn create_ocean_surface_pipeline(
    device: &wgpu::Device,
    config: &InfiniteOceanConfig,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
    depth_fmt: Option<wgpu::TextureFormat>,
    with_mv: bool,
) -> wgpu::RenderPipeline {
    let vertex_buffers = [Some(wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<[f32; 2]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        }],
    })];

    let targets_no_mv = [Some(wgpu::ColorTargetState {
        format: config.color_format,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let targets_mv = [
        Some(wgpu::ColorTargetState {
            format: config.color_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: config.motion_vector_format,
            blend: None,
            write_mask: wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN,
        }),
    ];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_ocean_cdlod"),
            buffers: &vertex_buffers,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(if with_mv {
                "fs_ocean_cdlod_mv"
            } else {
                "fs_ocean_cdlod"
            }),
            targets: if with_mv { &targets_mv } else { &targets_no_mv },
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        // Winding verified: indices [i00, i01, i11, i00, i11, i10] with +X right, +Z forward, +Y up
        // yield geometric normal (0, +d^2, 0), which is CCW front-facing from above water.
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: depth_fmt.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn bgl_uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_staging_bytes(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
) -> Result<Vec<u8>, NeptuneError> {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()
        .map_err(|e| NeptuneError::Execution(format!("readback channel error: {e}")))??;
    let view = slice
        .get_mapped_range()
        .map_err(|e| NeptuneError::Execution(format!("mapped range error: {e}")))?;
    let out = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    use crate::error::f16_bits_to_f32;
    use crate::ocean::{IfftGridSize, IfftOceanConfig};
    use crate::WgpuRenderDevice;

    fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            bevy_math::Vec4::new(s.x, u.x, -f.x, 0.0),
            bevy_math::Vec4::new(s.y, u.y, -f.y, 0.0),
            bevy_math::Vec4::new(s.z, u.z, -f.z, 0.0),
            bevy_math::Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    fn perspective_rh_wgpu(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let inv_nf = 1.0 / (near - far);
        Mat4::from_cols(
            bevy_math::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, f, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
            bevy_math::Vec4::new(0.0, 0.0, near * far * inv_nf, 0.0),
        )
    }

    fn readback_rgba16f_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<[f32; 4]> {
        let bpp = 8u32;
        let unpadded = w * bpp;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_test_rgba16f_staging"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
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
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let raw = read_staging_bytes(device, &staging).expect("rgba16f readback");
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            let base = (row * padded) as usize;
            let row_slice = &raw[base..base + unpadded as usize];
            let words: &[u16] = bytemuck::cast_slice(row_slice);
            for c in words.chunks_exact(4) {
                out.push([
                    f16_bits_to_f32(c[0]),
                    f16_bits_to_f32(c[1]),
                    f16_bits_to_f32(c[2]),
                    f16_bits_to_f32(c[3]),
                ]);
            }
        }
        out
    }

    fn readback_rg16f_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<[f32; 2]> {
        let bpp = 4u32;
        let unpadded = w * bpp;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean_test_rg16f_staging"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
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
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let raw = read_staging_bytes(device, &staging).expect("rg16f readback");
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            let base = (row * padded) as usize;
            let row_slice = &raw[base..base + unpadded as usize];
            let words: &[u16] = bytemuck::cast_slice(row_slice);
            for c in words.chunks_exact(2) {
                out.push([f16_bits_to_f32(c[0]), f16_bits_to_f32(c[1])]);
            }
        }
        out
    }

    #[test]
    fn cdlod_frustum_cull_and_zero_crack_horizon() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute CDLOD frustum cull test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ocean = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size128,
                ..Default::default()
            },
        );
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let mut renderer = InfiniteOceanRenderer::new(device, InfiniteOceanConfig::default())
            .expect("init InfiniteOceanRenderer");

        let cam_pos = Vec3::new(13.7, 12.0, -7.3);
        let proj = perspective_rh_wgpu(60.0_f32.to_radians(), 16.0 / 9.0, 0.2, 70_000.0);
        let view_fwd = look_at_rh(cam_pos, cam_pos + Vec3::new(0.0, -0.04, -1.0), Vec3::Y);
        let cam_fwd = InfiniteOceanCamera::from_view_proj(view_fwd, proj, cam_pos.to_array(), 1.0);

        // 1. Full 360° rings (frustum cull off): verify coverage from <= 16 m to >= 50,000 m and zero cracks.
        renderer.set_enable_frustum_cull(false);
        let mut enc_all = device.create_command_encoder(&Default::default());
        renderer.encode_cull(queue, &mut enc_all, &ocean, &cam_fwd, false);
        queue.submit(Some(enc_all.finish()));
        let full = renderer
            .readback_cull_stats(device, queue)
            .expect("full 360 cull readback");

        assert_eq!(full.instance_count, full.total_candidates);
        assert_eq!(full.index_count, 32 * 32 * 6);

        let mut max_neg_x = f32::INFINITY;
        let mut max_pos_x = f32::NEG_INFINITY;
        let mut max_neg_z = f32::INFINITY;
        let mut max_pos_z = f32::NEG_INFINITY;
        let mut r0_min_x = f32::INFINITY;
        let mut r0_max_x = f32::NEG_INFINITY;
        let mut r0_min_z = f32::INFINITY;
        let mut r0_max_z = f32::NEG_INFINITY;

        for p in &full.patches {
            let x0 = p.origin_size_ring[0];
            let z0 = p.origin_size_ring[1];
            let s = p.origin_size_ring[2];
            let r = p.origin_size_ring[3].round() as u32;
            max_neg_x = max_neg_x.min(x0);
            max_pos_x = max_pos_x.max(x0 + s);
            max_neg_z = max_neg_z.min(z0);
            max_pos_z = max_pos_z.max(z0 + s);
            if r == 0 {
                r0_min_x = r0_min_x.min(x0);
                r0_max_x = r0_max_x.max(x0 + s);
                r0_min_z = r0_min_z.min(z0);
                r0_max_z = r0_max_z.max(z0 + s);
            }
        }
        // Finest Ring-0 extends >= 16 m in all 4 directions around camera
        assert!(cam_pos.x - r0_min_x >= 16.0 && r0_max_x - cam_pos.x >= 16.0);
        assert!(cam_pos.z - r0_min_z >= 16.0 && r0_max_z - cam_pos.z >= 16.0);
        // Outermost ring extends >= 50,000 m in all 4 directions around camera
        assert!(
            cam_pos.x - max_neg_x >= 50_000.0
                && max_pos_x - cam_pos.x >= 50_000.0
                && cam_pos.z - max_neg_z >= 50_000.0
                && max_pos_z - cam_pos.z >= 50_000.0,
            "rings must reach >= 50 km in every direction: x=[{max_neg_x},{max_pos_x}], z=[{max_neg_z},{max_pos_z}]"
        );

        // Verify zero T-junction cracks: every morphed outer boundary vertex of ring r
        // lies on the exact even coarse grid of ring r+1 (spacing = tile_size_{r+1} / 32).
        for p in &full.patches {
            let r = p.origin_size_ring[3].round() as u32;
            if r + 1 >= renderer.config().sanitized_ring_count() {
                continue;
            }
            let x0 = p.origin_size_ring[0];
            let z0 = p.origin_size_ring[1];
            let s = p.origin_size_ring[2];
            let d_fine = s / 32.0;
            let d_coarse = 2.0 * d_fine;
            let box_cx = p.ring_box_center_half[0];
            let box_cz = p.ring_box_center_half[1];
            let half = p.ring_box_center_half[2];

            for vz in 0..=32u32 {
                for vx in 0..=32u32 {
                    let rx = x0 + (vx as f32) * d_fine;
                    let rz = z0 + (vz as f32) * d_fine;
                    let dist_c = (rx - box_cx).abs().max((rz - box_cz).abs());
                    if (half - dist_c).abs() < 1e-3 {
                        // At ring r outer boundary (morph == 1.0): odd indices snap to previous even index.
                        let mx = rx - ((vx & 1) as f32) * d_fine;
                        let mz = rz - ((vz & 1) as f32) * d_fine;
                        let rem_x = (mx / d_coarse) - (mx / d_coarse).round();
                        let rem_z = (mz / d_coarse) - (mz / d_coarse).round();
                        assert!(
                            rem_x.abs() < 1e-4 && rem_z.abs() < 1e-4,
                            "outer ring {r} seam vertex must match ring {} coarse grid: ({mx}, {mz})",
                            r + 1
                        );
                    }
                }
            }
        }

        // 2. Forward frustum cull must prune >= 50% of 360° patches.
        renderer.set_enable_frustum_cull(true);
        let mut enc_fwd = device.create_command_encoder(&Default::default());
        renderer.encode_cull(queue, &mut enc_fwd, &ocean, &cam_fwd, false);
        queue.submit(Some(enc_fwd.finish()));
        let fwd = renderer
            .readback_cull_stats(device, queue)
            .expect("forward cull readback");
        assert!(
            fwd.instance_count > 0 && fwd.instance_count * 2 <= full.instance_count,
            "forward frustum cull must cut patches by >= 50%: fwd={}, full={}",
            fwd.instance_count,
            full.instance_count
        );

        // 3. Turning camera straight up (+Y) must cleanly cull all ocean patches (0 instances).
        let view_up = look_at_rh(cam_pos, cam_pos + Vec3::Y, -Vec3::Z);
        let cam_up = InfiniteOceanCamera::from_view_proj(view_up, proj, cam_pos.to_array(), 1.0);
        let mut enc_up = device.create_command_encoder(&Default::default());
        renderer.encode_cull(queue, &mut enc_up, &ocean, &cam_up, false);
        queue.submit(Some(enc_up.finish()));
        let up = renderer
            .readback_cull_stats(device, queue)
            .expect("upward cull readback");
        assert_eq!(
            up.instance_count, 0,
            "looking straight up above waves must cull all ocean patches cleanly, got {}",
            up.instance_count
        );

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!(
            "[OCEAN CDLOD CULL] full_360={}, forward={} (-{:.1}%), look_up={}",
            full.instance_count,
            fwd.instance_count,
            100.0 * (1.0 - fwd.instance_count as f64 / full.instance_count as f64),
            up.instance_count
        );
    }

    #[test]
    fn hexagonal_aperiodic_tiling_breaks_cascade0_periodicity() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute hex tiling autocorrelation test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            wind_speed_mps: 18.0,
            swell_factor: 0.75,
            choppiness: 1.25,
            ..Default::default()
        };
        // Isolate Cascade-0 swell signal strongly so L0 periodicity is dominant when untiled.
        ocean_cfg.cascades[1].amplitude_scale = 0.08;
        ocean_cfg.cascades[2].amplitude_scale = 0.04;

        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 2.4, 1.0 / 60.0);

        let (w, h) = (512u32, 512u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_hex_test_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_hex_test_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.75, 0.35, 0.56).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: false,
            ..Default::default()
        };
        cfg.hex_tiling_strength = 0.0;
        let mut renderer =
            InfiniteOceanRenderer::new(device, cfg).expect("init aerial InfiniteOceanRenderer");

        // Aerial top-down camera at y = 400 m (75° FOV -> ~614 m world span across 512 px -> L0=250 m fits cleanly).
        let cam_pos = Vec3::new(0.0, 400.0, 0.0);
        let fov_y = 75.0_f32.to_radians();
        let proj = perspective_rh_wgpu(fov_y, 1.0, 1.0, 5000.0);
        let view = look_at_rh(cam_pos, Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let cam = InfiniteOceanCamera::from_view_proj(view, proj, cam_pos.to_array(), 2.4);

        let mut enc0 = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc0,
            &ocean,
            &cam,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc0.finish()));
        let pixels_tiled = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        renderer.set_hex_tiling_strength(1.0);
        let mut enc1 = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc1,
            &ocean,
            &cam,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc1.finish()));
        let pixels_hex = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        let world_span_m = 2.0 * cam_pos.y * (fov_y * 0.5).tan();
        let l0_m = ocean.config().cascades[0].patch_length_m;
        let lag_px = ((w as f32) * l0_m / world_span_m).round() as usize;
        assert!(lag_px > 64 && lag_px < (w as usize) - 64);

        let l0_autocorr = |pixels: &[[f32; 4]]| -> f64 {
            let wu = w as usize;
            let hu = h as usize;
            let mut sum_a = 0.0_f64;
            let mut sum_b = 0.0_f64;
            let mut n = 0usize;
            for y in 48..(hu - 48) {
                for x in 24..(wu - lag_px - 24) {
                    let a = pixels[y * wu + x];
                    let b = pixels[y * wu + x + lag_px];
                    let la = f64::from(0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]);
                    let lb = f64::from(0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2]);
                    sum_a += la;
                    sum_b += lb;
                    n += 1;
                }
            }
            let mean_a = sum_a / n as f64;
            let mean_b = sum_b / n as f64;
            let mut cov = 0.0_f64;
            let mut va = 0.0_f64;
            let mut vb = 0.0_f64;
            for y in 48..(hu - 48) {
                for x in 24..(wu - lag_px - 24) {
                    let a = pixels[y * wu + x];
                    let b = pixels[y * wu + x + lag_px];
                    let da = f64::from(0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]) - mean_a;
                    let db = f64::from(0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2]) - mean_b;
                    cov += da * db;
                    va += da * da;
                    vb += db * db;
                }
            }
            cov / (va * vb).sqrt().max(1e-12)
        };

        let corr_tiled = l0_autocorr(&pixels_tiled);
        let corr_hex = l0_autocorr(&pixels_hex);
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");

        eprintln!(
            "[OCEAN HEX TILING] y=400m lag={lag_px}px (L0={l0_m}m): corr_tiled={corr_tiled:.4}, corr_hex={corr_hex:.4}"
        );
        assert!(
            corr_tiled > 0.65,
            "untiled ocean at y=400m must exhibit strong L0 periodicity: corr_tiled={corr_tiled}"
        );
        assert!(
            corr_hex.abs() < 0.28 && corr_hex < corr_tiled * 0.4,
            "HPG 2024 hex tiling must break L0 periodic autocorrelation sharply: corr_tiled={corr_tiled}, corr_hex={corr_hex}"
        );
    }

    #[test]
    fn infinite_ocean_1280x720_metal_timing_and_horizon_blend() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute 1280x720 ocean timing & horizon test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ocean = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size128,
                wind_speed_mps: 15.0,
                choppiness: 1.25,
                ..Default::default()
            },
        );
        ocean.step_gpu(device, queue, 3.2, 1.0 / 60.0);

        let renderer = InfiniteOceanRenderer::new(device, InfiniteOceanConfig::default())
            .expect("init 1280x720 InfiniteOceanRenderer");

        let (w, h) = (1280u32, 720u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_1280x720_hdr"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mv_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_1280x720_mv"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OCEAN_MOTION_VECTOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mv_view = mv_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_1280x720_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let cam_pos = Vec3::new(0.0, 14.0, 0.0);
        let prev_pos = Vec3::new(-0.35, 14.0, 0.25);
        let proj = perspective_rh_wgpu(58.0_f32.to_radians(), w as f32 / h as f32, 0.2, 70_000.0);
        let curr_view = look_at_rh(cam_pos, cam_pos + Vec3::new(0.0, -0.08, -1.0), Vec3::Y);
        let prev_view = look_at_rh(prev_pos, prev_pos + Vec3::new(0.03, -0.08, -1.0), Vec3::Y);
        let cam = InfiniteOceanCamera::from_view_proj(curr_view, proj, cam_pos.to_array(), 3.2)
            .with_prev_view_proj((proj * prev_view).to_cols_array_2d());

        // Warmup GPU clocks + shader caches
        for _ in 0..8 {
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.encode_render_with_motion_vectors(
                device,
                queue,
                &mut enc,
                &ocean,
                &cam,
                &color_view,
                &mv_view,
                Some(&depth_view),
            );
            queue.submit(Some(enc.finish()));
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let frames = 20u32;
        let t0 = Instant::now();
        for _ in 0..frames {
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.encode_render_with_motion_vectors(
                device,
                queue,
                &mut enc,
                &ocean,
                &cam,
                &color_view,
                &mv_view,
                Some(&depth_view),
            );
            queue.submit(Some(enc.finish()));
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);

        let hdr = readback_rgba16f_tex(device, queue, &color_tex, w, h);
        let mv = readback_rg16f_tex(device, queue, &mv_tex, w, h);

        for (i, px) in hdr.iter().enumerate() {
            assert!(
                px[0].is_finite()
                    && px[1].is_finite()
                    && px[2].is_finite()
                    && px[0] >= 0.0
                    && px[1] >= 0.0
                    && px[2] >= 0.0,
                "invalid HDR ocean pixel at {i}: {px:?}"
            );
        }

        let mut mv_nonzero = 0usize;
        for (i, v) in mv.iter().enumerate() {
            assert!(
                v[0].is_finite() && v[1].is_finite(),
                "non-finite motion vector at {i}: {v:?}"
            );
            if v[0].hypot(v[1]) > 1e-4 {
                mv_nonzero += 1;
            }
        }
        assert!(
            mv_nonzero > (w * h / 2) as usize,
            "camera pan must produce valid Rg16Float motion vectors across screen: mv_nonzero={mv_nonzero}"
        );

        // Verify sky-to-ocean horizon continuity right across the horizon line (pitch = atan(-0.08) -> y ~ 308 at 720p).
        let mid_x = (w / 2) as usize;
        let row_mean_rgb = |y: u32| -> [f32; 3] {
            let mut acc = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for dx in -16_i32..=16_i32 {
                let x = (mid_x as i32 + dx) as usize;
                let p = hdr[(y as usize) * (w as usize) + x];
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                cnt += 1.0;
            }
            [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt]
        };
        let mut max_adj_horizon_jump = 0.0_f32;
        for y in 300..312_u32 {
            let a = row_mean_rgb(y);
            let b = row_mean_rgb(y + 1);
            let d = (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs());
            max_adj_horizon_jump = max_adj_horizon_jump.max(d);
        }
        assert!(
            max_adj_horizon_jump < 0.04,
            "sky-to-ocean horizon must fade continuously without a hard step: max_jump={max_adj_horizon_jump}"
        );
        // Verify foreground ocean rows exhibit real wave shading contrast distinct from sky horizon
        let fg_top = row_mean_rgb(420);
        let fg_bot = row_mean_rgb(660);
        let sky_top = row_mean_rgb(80);
        assert!(
            fg_top[0] < sky_top[0] + 0.5 && (fg_bot[2] - sky_top[2]).abs() > 0.05,
            "foreground ocean must render distinct deep/lit wave water: fg_bot={fg_bot:?}, sky_top={sky_top:?}"
        );

        let renderer_vram = renderer.allocated_vram_bytes();
        let ocean_vram = ocean.allocated_vram_bytes();

        eprintln!(
            "[OCEAN 1280x720 M5] {ms_per_frame:.3} ms/frame | max_horizon_jump={max_adj_horizon_jump:.4} | renderer_vram={renderer_vram} B ({:.3} KiB) | ifft_vram={ocean_vram} B ({:.2} MiB)",
            renderer_vram as f64 / 1024.0,
            ocean_vram as f64 / (1024.0 * 1024.0),
        );

        #[cfg(feature = "swe")]
        {
            // Also exercise live CoastlineCurlGpu -> InfiniteOceanRenderer coastal shore transition.
            let mut renderer_swe = renderer;
            let coast_cfg = crate::swe::CoastlineCurlConfig {
                width: 64,
                height: 64,
                cell_size: 1.0,
                sea_level_y: 0.0,
                ..Default::default()
            };
            let curl = crate::swe::CoastlineCurlGpu::new(device, coast_cfg);
            let mut cells = Vec::with_capacity(64 * 64);
            for z in 0..64u32 {
                for _x in 0..64u32 {
                    let bed_h = (z as f32 - 32.0) * 0.25;
                    let depth = (0.0 - bed_h).max(0.0);
                    cells.push(crate::swe::GpuFluxCell {
                        terrain_height: bed_h,
                        water_depth: depth,
                        vel_x: 0.0,
                        vel_z: 0.2,
                        foam_density: if depth > 0.0 && depth < 1.2 { 0.65 } else { 0.0 },
                        wetness_mask: if depth > 0.0 { 1.0 } else { 0.0 },
                        obstacle_mask: 0.0,
                        breaking_crest: 0.0,
                    });
                }
            }
            let cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ocean_test_swe_cells"),
                contents: bytemuck::cast_slice(&cells),
                usage: wgpu::BufferUsages::STORAGE,
            });
            curl.compute_sdf_from_cell_buffer(device, queue, &cell_buf);
            let mut swe_enc = device.create_command_encoder(&Default::default());
            curl.encode_waves(device, queue, &mut swe_enc, &cell_buf, 1.5);
            renderer_swe.update_from_coastline_curl(
                device,
                queue,
                &mut swe_enc,
                &curl,
                [-32.0, -96.0],
                8.0,
            );
            renderer_swe.encode_render(
                device,
                queue,
                &mut swe_enc,
                &ocean,
                &cam,
                &color_view,
                Some(&depth_view),
            );
            queue.submit(Some(swe_enc.finish()));
            let swe_hdr = readback_rgba16f_tex(device, queue, &color_tex, w, h);
            assert!(swe_hdr.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
            assert!(renderer_swe.allocated_vram_bytes() > renderer_vram);
        }

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let mant = (frac | 0x0080_0000) >> (14 - new_exp);
            return sign | ((mant + 1) >> 1) as u16;
        }
        sign | ((new_exp as u16) << 10) | ((frac + 0x0000_1000) >> 13) as u16
    }

    fn upload_rgba16f_coastal_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        pixels: &[[f32; 4]],
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_test_coastal_rgba16f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut words = Vec::with_capacity((w * h * 4) as usize);
        for p in pixels {
            words.push(f32_to_f16_bits(p[0]));
            words.push(f32_to_f16_bits(p[1]));
            words.push(f32_to_f16_bits(p[2]));
            words.push(f32_to_f16_bits(p[3]));
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    #[test]
    fn non_foamy_shoaling_wave_displaces_vertices_and_tilts_coastal_normals() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute non-foamy coastal displacement & normal test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        // Zero open-ocean IFFT amplitude so coastal displacement & finite-difference normals are 100% isolated.
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        // Synthetic 64x64 coastal wave ridge along X centered at z = 0 with ZERO foam (A = 0.0)!
        let (tw, th) = (64u32, 64u32);
        let mut coastal_px = Vec::with_capacity((tw * th) as usize);
        for z in 0..th {
            let wz = -32.0 + (z as f32 + 0.5);
            let dy = 1.8 * (-0.5 * (wz / 4.0).powi(2)).exp();
            let dz = 0.25 * dy;
            for _x in 0..tw {
                coastal_px.push([0.0, dy, dz, 0.0]);
            }
        }
        let (_coastal_tex, coastal_view) =
            upload_rgba16f_coastal_tex(device, queue, tw, th, &coastal_px);

        let (w, h) = (256u32, 256u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_nonfoamy_test_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_nonfoamy_test_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let base_cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.0, 0.42, -0.91).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: false,
            clear_color_on_render: false,
            clear_depth_on_render: true,
            ..Default::default()
        };
        let mut renderer =
            InfiniteOceanRenderer::new(device, base_cfg).expect("init non-foamy test renderer");

        let clear_sentinel_magenta = |enc: &mut wgpu::CommandEncoder| {
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ocean_nonfoamy_clear_sentinel"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 0.0,
                            b: 1.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        };

        // Part A: Low horizontal camera at y = 1.2 m looking straight horizontally along -Z.
        // Flat y = 0 water sits strictly below center row y = 128; a 1.8 m wave crest with foam == 0
        // MUST displace vertices above y = 1.2 m into rows y < 126!
        let cam_horiz_pos = Vec3::new(0.0, 1.2, 22.0);
        let proj = perspective_rh_wgpu(50.0_f32.to_radians(), 1.0, 0.2, 5000.0);
        let view_horiz = look_at_rh(cam_horiz_pos, Vec3::new(0.0, 1.2, 0.0), Vec3::Y);
        let cam_horiz =
            InfiniteOceanCamera::from_view_proj(view_horiz, proj, cam_horiz_pos.to_array(), 1.0);

        let mut enc_flat = device.create_command_encoder(&Default::default());
        clear_sentinel_magenta(&mut enc_flat);
        renderer.encode_render(
            device,
            queue,
            &mut enc_flat,
            &ocean,
            &cam_horiz,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc_flat.finish()));
        let flat_px = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        renderer.bind_coastal_swe_texture(&coastal_view, [-32.0, -32.0, 64.0, 64.0], 4.0);
        let mut enc_wave = device.create_command_encoder(&Default::default());
        clear_sentinel_magenta(&mut enc_wave);
        renderer.encode_render(
            device,
            queue,
            &mut enc_wave,
            &ocean,
            &cam_horiz,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc_wave.finish()));
        let wave_px = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        let count_ocean_above_horizon = |pixels: &[[f32; 4]]| -> usize {
            let mut n = 0usize;
            for y in 90..126usize {
                for x in 48..208usize {
                    let p = pixels[y * (w as usize) + x];
                    let is_sentinel = (p[0] - 1.0).abs() < 0.02
                        && p[1].abs() < 0.02
                        && (p[2] - 1.0).abs() < 0.02;
                    if !is_sentinel {
                        n += 1;
                    }
                }
            }
            n
        };
        let flat_above = count_ocean_above_horizon(&flat_px);
        let wave_above = count_ocean_above_horizon(&wave_px);
        assert_eq!(
            flat_above, 0,
            "flat y=0 ocean must stay strictly below y=1.2m camera horizon, got {flat_above}"
        );
        assert!(
            wave_above > 400,
            "non-foamy (foam==0) coastal wave crest must displace vertices above camera horizon: wave_above={wave_above}"
        );

        // Part B: Top-down camera verifying 4-tap finite-difference normal tilt on opposite slopes
        // of the foam==0 wave ridge under directional -Z sunlight (SSS off to isolate normal tilt).
        let mut top_cfg = base_cfg;
        top_cfg.clear_color_on_render = true;
        top_cfg.sss_strength = 0.0;
        renderer.set_config(top_cfg);
        renderer.bind_coastal_swe_texture(&coastal_view, [-32.0, -32.0, 64.0, 64.0], 4.0);

        let cam_top_pos = Vec3::new(0.0, 26.0, 0.0);
        let view_top = look_at_rh(cam_top_pos, Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let cam_top =
            InfiniteOceanCamera::from_view_proj(view_top, proj, cam_top_pos.to_array(), 1.0);

        let mut enc_top = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc_top,
            &ocean,
            &cam_top,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc_top.finish()));
        let top_wave_px = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        let mean_lum_band = |pixels: &[[f32; 4]], y0: usize, y1: usize| -> f32 {
            let mut sum = 0.0_f32;
            let mut cnt = 0.0_f32;
            for y in y0..y1 {
                for x in 96..160usize {
                    let p = pixels[y * (w as usize) + x];
                    sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    cnt += 1.0;
                }
            }
            sum / cnt.max(1.0)
        };
        // -Z slope faces the sun (y ~ 92..118), +Z slope faces away from sun (y ~ 138..164)
        let lum_sunward_slope = mean_lum_band(&top_wave_px, 92, 118);
        let lum_leeward_slope = mean_lum_band(&top_wave_px, 138, 164);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!(
            "[COASTAL NON-FOAMY] above_horizon: flat={flat_above}, wave={wave_above} | slopes: sunward={lum_sunward_slope:.4}, leeward={lum_leeward_slope:.4} (ratio={:.2}x)",
            lum_sunward_slope / lum_leeward_slope.max(1e-5),
        );
        assert!(
            lum_sunward_slope > lum_leeward_slope * 1.20
                && (lum_sunward_slope - lum_leeward_slope) > 0.008,
            "4-tap finite-difference coastal normals must tilt sunward slope brighter than leeward slope on foam==0 wave ridge: sunward={lum_sunward_slope}, leeward={lum_leeward_slope}"
        );
    }

    #[test]
    fn coastal_crest_jerlov_1c_sss_boosts_backlit_emerald_jade_luminance() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute coastal Jerlov 1C SSS test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        // Clean steep backlit breaking wave face (coastal.y peaks at 1.5 m > 0.5, foam == 0.0)
        let (tw, th) = (64u32, 64u32);
        let mut coastal_px = Vec::with_capacity((tw * th) as usize);
        for z in 0..th {
            let wz = -32.0 + (z as f32 + 0.5);
            let dy = 1.5 * (-0.5 * (wz / 1.9).powi(2)).exp();
            for _x in 0..tw {
                coastal_px.push([0.0, dy, 0.0, 0.0]);
            }
        }
        let (_coastal_tex, coastal_view) =
            upload_rgba16f_coastal_tex(device, queue, tw, th, &coastal_px);

        let (w, h) = (256u32, 256u32);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_sss_test_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ocean_sss_test_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Backlit geometry: camera at +Z looking -Z at the wave face; sun low behind wave in -Z.
        let cam_pos = Vec3::new(0.0, 1.8, 12.0);
        let proj = perspective_rh_wgpu(45.0_f32.to_radians(), 1.0, 0.2, 5000.0);
        let view = look_at_rh(cam_pos, Vec3::new(0.0, 0.6, 0.0), Vec3::Y);
        let cam = InfiniteOceanCamera::from_view_proj(view, proj, cam_pos.to_array(), 1.0);

        let mut cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.0, 0.24, -0.97).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: false,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            sss_strength: 0.0,
            ..Default::default()
        };
        let mut renderer =
            InfiniteOceanRenderer::new(device, cfg).expect("init coastal SSS test renderer");
        renderer.bind_coastal_swe_texture(&coastal_view, [-32.0, -32.0, 64.0, 64.0], 4.0);

        // 1) Coastal wave face with SSS disabled (control)
        let mut enc_no_sss = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc_no_sss,
            &ocean,
            &cam,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc_no_sss.finish()));
        let px_no_sss = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        // 2) Same coastal wave face with Jerlov 1C SSS enabled
        cfg.sss_strength = 1.0;
        renderer.set_config(cfg);
        renderer.bind_coastal_swe_texture(&coastal_view, [-32.0, -32.0, 64.0, 64.0], 4.0);
        let mut enc_sss = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc_sss,
            &ocean,
            &cam,
            &color_view,
            Some(&depth_view),
        );
        queue.submit(Some(enc_sss.finish()));
        let px_sss = readback_rgba16f_tex(device, queue, &color_tex, w, h);

        // Measure pure SSS radiance delta across the backlit front face of the wave crest
        let mut sum_dr = 0.0_f32;
        let mut sum_dg = 0.0_f32;
        let mut sum_db = 0.0_f32;
        let mut peak_dg = 0.0_f32;
        let mut cnt = 0.0_f32;
        for y in 108..146usize {
            for x in 80..176usize {
                let a = px_no_sss[y * (w as usize) + x];
                let b = px_sss[y * (w as usize) + x];
                let dg_px = b[1] - a[1];
                peak_dg = peak_dg.max(dg_px);
                sum_dr += b[0] - a[0];
                sum_dg += dg_px;
                sum_db += b[2] - a[2];
                cnt += 1.0;
            }
        }
        let dr = sum_dr / cnt;
        let dg = sum_dg / cnt;
        let db = sum_db / cnt;

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!(
            "[COASTAL JERLOV 1C SSS] backlit crest mean delta RGB = ({dr:+.4}, {dg:+.4}, {db:+.4}) | peak_dg={peak_dg:+.4}"
        );
        assert!(
            dg > 0.05 && db > 0.035 && peak_dg > 0.12,
            "backlit coastal wave crest (coastal.y > 0.5) must glow strongly in emerald-jade/turquoise via Jerlov 1C SSS: delta=({dr}, {dg}, {db}), peak_dg={peak_dg}"
        );
        assert!(
            dg > db && db > dr && dg > dr * 1.45,
            "Solonenko-Mobley Jerlov 1C absorption must transmit emerald-jade green strongest and attenuate red most: delta=({dr}, {dg}, {db})"
        );
    }

    #[cfg(feature = "swe")]
    #[test]
    fn coastal_pack_decouples_surf_mask_from_foam_without_offshore_leak() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute coastal pack decoupling test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (w, h) = (64u32, 64u32);
        let coast_cfg = crate::swe::CoastlineCurlConfig {
            width: w,
            height: h,
            cell_size: 1.0,
            sea_level_y: 0.0,
            surf_zone_width_m: 12.0,
            swash_runup_m: 6.0,
            ..Default::default()
        };
        let curl = crate::swe::CoastlineCurlGpu::new(device, coast_cfg);

        // Shoreline along z = 48: z < 36 is deep offshore (beyond surf_zone_width_m=12),
        // z in 36..48 is active surf zone, z > 48 is beach.
        let mut cells = Vec::with_capacity((w * h) as usize);
        for z in 0..h {
            let bed_h = (z as f32 - 48.0) * 0.2;
            let depth = (0.0 - bed_h).max(0.0);
            for _x in 0..w {
                cells.push(crate::swe::GpuFluxCell {
                    terrain_height: bed_h,
                    water_depth: depth,
                    vel_x: 0.0,
                    vel_z: 0.1,
                    foam_density: 0.0,
                    wetness_mask: if depth > 0.0 { 1.0 } else { 0.0 },
                    obstacle_mask: 0.0,
                    breaking_crest: 0.0,
                });
            }
        }
        let cell_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_pack_test_cells"),
            contents: bytemuck::cast_slice(&cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        curl.compute_sdf_from_cell_buffer(device, queue, &cell_buf);

        let mut renderer = InfiniteOceanRenderer::new(device, InfiniteOceanConfig::default())
            .expect("init coastal pack test renderer");
        let mut enc = device.create_command_encoder(&Default::default());
        curl.encode_waves(device, queue, &mut enc, &cell_buf, 2.0);
        renderer.update_from_coastline_curl(device, queue, &mut enc, &curl, [0.0, 0.0], 4.0);
        queue.submit(Some(enc.finish()));

        let st = renderer
            .coastal_state
            .as_ref()
            .expect("coastal state populated");
        let swe_px = readback_rgba16f_tex(device, queue, &st._tex, w, h);
        let meta_px = readback_rgba16f_tex(device, queue, &st._meta_tex, w, h);

        // Deep offshore rows (z = 2..12, > 36 m from shore) must have 0.0 surf_mask AND 0.0 foam!
        for z in 2..12usize {
            let p_swe = swe_px[z * (w as usize) + 32];
            let p_meta = meta_px[z * (w as usize) + 32];
            assert!(
                p_swe[3] < 1e-4,
                "offshore surf_mask must be zero (no leak), got {} at z={z}",
                p_swe[3]
            );
            assert!(
                p_meta[0] < 1e-4,
                "offshore foam must be zero (no 0.25 leak), got {} at z={z}",
                p_meta[0]
            );
        }

        // Active surf zone (z = 38..47) must have nonzero surf_mask decoupled from foam.
        let mut max_surf = 0.0_f32;
        for z in 38..47usize {
            max_surf = max_surf.max(swe_px[z * (w as usize) + 32][3]);
        }
        assert!(
            max_surf > 0.5,
            "active surf zone must populate coastal_swe_tex.w surf_mask: max_surf={max_surf}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
    }

    #[test]
    fn bind_scene_optics_refracts_shallow_seabed_and_feathers_shoreline() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute bind_scene_optics test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ocean = IfftOceanGpu::new(
            device,
            queue,
            IfftOceanConfig {
                grid_size: IfftGridSize::Size128,
                ..Default::default()
            },
        );
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let (w, h) = (256u32, 256u32);
        let make_color = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let scene_color_tex = make_color("ocean_optics_scene_color");
        let scene_color_view = scene_color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let out_color_tex = make_color("ocean_optics_out_color");
        let out_color_view = out_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_depth = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let scene_depth_tex = make_depth("ocean_optics_scene_depth");
        let scene_depth_view = scene_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let pass_depth_tex = make_depth("ocean_optics_pass_depth");
        let pass_depth_view = pass_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Populate warm sandy seabed scene_color and shallow constant depth (~0.85 NDC)
        let mut enc_init = device.create_command_encoder(&Default::default());
        {
            let _rp = enc_init.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ocean_optics_seed_scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scene_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.78,
                            g: 0.68,
                            b: 0.48,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.95),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        queue.submit(Some(enc_init.finish()));

        let mut renderer = InfiniteOceanRenderer::new(device, InfiniteOceanConfig::default())
            .expect("init scene optics renderer");
        renderer.bind_scene_optics(Some(&scene_color_view), Some(&scene_depth_view));

        let cam_pos = Vec3::new(0.0, 6.0, 18.0);
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), 1.0, 0.2, 5000.0);
        let view = look_at_rh(cam_pos, Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        let cam = InfiniteOceanCamera::from_view_proj(view, proj, cam_pos.to_array(), 1.0);

        let mut enc = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc,
            &ocean,
            &cam,
            &out_color_view,
            Some(&pass_depth_view),
        );
        queue.submit(Some(enc.finish()));
        let pixels = readback_rgba16f_tex(device, queue, &out_color_tex, w, h);
        assert!(
            pixels
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()),
            "all scene-optics refracted ocean pixels must be finite"
        );

        // Also verify reverting to None fallback renders cleanly.
        renderer.bind_scene_optics(None, None);
        let mut enc_fb = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc_fb,
            &ocean,
            &cam,
            &out_color_view,
            Some(&pass_depth_view),
        );
        queue.submit(Some(enc_fb.finish()));

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
    }

    fn make_test_ocean_targets(
        device: &wgpu::Device,
        w: u32,
        h: u32,
        prefix: &str,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
    ) {
        let mk_col = |suffix: &str| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("{prefix}_{suffix}")),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };
        let mk_dep = |suffix: &str| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("{prefix}_{suffix}")),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };
        let (sc, scv) = mk_col("scene_color");
        let (oc, ocv) = mk_col("out_color");
        let (sd, sdv) = mk_dep("scene_depth");
        let (pd, pdv) = mk_dep("pass_depth");
        (sc, scv, oc, ocv, sd, sdv, pd, pdv)
    }

    #[test]
    fn bind_caustics_texture_projects_chromatic_rgb_on_shallow_seabed() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute bind_caustics_texture test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let (w, h) = (128u32, 128u32);
        let (_sc, scv, oc, ocv, _sd, sdv, _pd, pdv) =
            make_test_ocean_targets(device, w, h, "ocean_caustics");

        let (cw, ch) = (16u32, 16u32);
        let caustics_px = vec![[0.05_f32, 1.80, 0.35, 1.0]; (cw * ch) as usize];
        let (_caustics_tex, caustics_view) =
            upload_rgba16f_coastal_tex(device, queue, cw, ch, &caustics_px);

        let near = 0.5_f32;
        let far = 100.0_f32;
        let depth_ndc = |dist_m: f32| far * (dist_m - near) / (dist_m * (far - near));
        let seed_scene = |enc: &mut wgpu::CommandEncoder, ndc_z: f32| {
            let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ocean_caustics_seed_scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.80,
                            g: 0.78,
                            b: 0.74,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &sdv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(ndc_z),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        };

        let cam_pos = Vec3::new(0.0, 6.0, 0.0);
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), 1.0, near, far);
        let view = look_at_rh(cam_pos, Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let cam = InfiniteOceanCamera::from_view_proj(view, proj, cam_pos.to_array(), 1.0);

        let cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.65, 0.58, 0.49).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: false,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            sss_strength: 0.0,
            ..Default::default()
        };
        let mut renderer =
            InfiniteOceanRenderer::new(device, cfg).expect("init caustics renderer");
        renderer.bind_scene_optics(Some(&scv), Some(&sdv));

        // 1) Shallow seabed (y = -0.8 m -> dist = 6.8 m), caustics unbound (1x1 black fallback)
        let mut enc_base = device.create_command_encoder(&Default::default());
        seed_scene(&mut enc_base, depth_ndc(6.8));
        renderer.encode_render(device, queue, &mut enc_base, &ocean, &cam, &ocv, Some(&pdv));
        queue.submit(Some(enc_base.finish()));
        let px_base = readback_rgba16f_tex(device, queue, &oc, w, h);

        // 2) Same shallow seabed with chromatic caustics bound
        renderer.bind_caustics_texture(Some(&caustics_view), [0.125, 0.125, 1.25, 0.0]);
        let mut enc_caust = device.create_command_encoder(&Default::default());
        renderer.encode_render(device, queue, &mut enc_caust, &ocean, &cam, &ocv, Some(&pdv));
        queue.submit(Some(enc_caust.finish()));
        let px_caust = readback_rgba16f_tex(device, queue, &oc, w, h);

        // 3) Deep seabed (y = -40.0 m -> dist = 46.0 m): exp(-40 * 0.75) ~ 0
        let mut enc_deep_off = device.create_command_encoder(&Default::default());
        seed_scene(&mut enc_deep_off, depth_ndc(46.0));
        renderer.bind_caustics_texture(None, [0.0; 4]);
        renderer.encode_render(
            device,
            queue,
            &mut enc_deep_off,
            &ocean,
            &cam,
            &ocv,
            Some(&pdv),
        );
        queue.submit(Some(enc_deep_off.finish()));
        let px_deep_off = readback_rgba16f_tex(device, queue, &oc, w, h);

        renderer.bind_caustics_texture(Some(&caustics_view), [0.125, 0.125, 1.25, 0.0]);
        let mut enc_deep_on = device.create_command_encoder(&Default::default());
        renderer.encode_render(
            device,
            queue,
            &mut enc_deep_on,
            &ocean,
            &cam,
            &ocv,
            Some(&pdv),
        );
        queue.submit(Some(enc_deep_on.finish()));
        let px_deep_on = readback_rgba16f_tex(device, queue, &oc, w, h);

        // 4) Revert back to None on shallow seabed and verify exact match to baseline
        let mut enc_rev = device.create_command_encoder(&Default::default());
        seed_scene(&mut enc_rev, depth_ndc(6.8));
        renderer.bind_caustics_texture(None, [0.0; 4]);
        renderer.encode_render(device, queue, &mut enc_rev, &ocean, &cam, &ocv, Some(&pdv));
        queue.submit(Some(enc_rev.finish()));
        let px_rev = readback_rgba16f_tex(device, queue, &oc, w, h);

        let center_mean = |px: &[[f32; 4]]| -> [f32; 3] {
            let mut acc = [0.0_f32; 3];
            let mut n = 0.0_f32;
            for y in 48..80usize {
                for x in 48..80usize {
                    let p = px[y * (w as usize) + x];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    n += 1.0;
                }
            }
            [acc[0] / n, acc[1] / n, acc[2] / n]
        };
        let b = center_mean(&px_base);
        let c = center_mean(&px_caust);
        let dr = c[0] - b[0];
        let dg = c[1] - b[1];
        let db = c[2] - b[2];
        let d_off = center_mean(&px_deep_off);
        let d_on = center_mean(&px_deep_on);
        let deep_dg = (d_on[1] - d_off[1]).abs();
        let rev = center_mean(&px_rev);
        let rev_diff = (rev[0] - b[0])
            .abs()
            .max((rev[1] - b[1]).abs())
            .max((rev[2] - b[2]).abs());

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!(
            "[OCEAN CAUSTICS] shallow delta RGB=({dr:+.4}, {dg:+.4}, {db:+.4}) | deep_dg={deep_dg:.6} | revert_diff={rev_diff:.6}"
        );
        assert!(
            dr > 0.0 && dg > 0.20 && dg > db * 2.0 && dg > dr * 5.0,
            "chromatic caustics must project RGB channels onto shallow seabed: delta=({dr}, {dg}, {db})"
        );
        assert!(
            deep_dg < 0.005,
            "caustics must attenuate exponentially in deep water: deep_dg={deep_dg}"
        );
        assert!(
            rev_diff < 1e-4,
            "reverting bind_caustics_texture(None) must match unbound baseline: rev_diff={rev_diff}"
        );
    }

    #[test]
    fn reflect_bank_ssr_reflects_cliff_and_skips_far_rings() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute reflect_bank SSR test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let (w, h) = (256u32, 256u32);
        let (_sc, scv, oc, ocv, _sd, sdv, _pd, pdv) =
            make_test_ocean_targets(device, w, h, "ocean_ssr");

        let cliff_wgsl = r#"
struct U {
    mvp: mat4x4<f32>,
    color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;

@vertex
fn vs(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return u.mvp * vec4<f32>(pos, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return u.color;
}
"#;
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct CliffUniform {
            mvp: [[f32; 4]; 4],
            color: [f32; 4],
        }
        let cliff_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_ssr_cliff_wgsl"),
            source: wgpu::ShaderSource::Wgsl(cliff_wgsl.into()),
        });
        let cliff_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_ssr_cliff_ubuf"),
            contents: bytemuck::bytes_of(&CliffUniform {
                mvp: Mat4::IDENTITY.to_cols_array_2d(),
                color: [2.4, 0.15, 0.05, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cliff_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_ssr_cliff_bgl"),
            entries: &[bgl_uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let cliff_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_ssr_cliff_bg"),
            layout: &cliff_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cliff_ubuf.as_entire_binding(),
            }],
        });
        let cliff_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_ssr_cliff_pl"),
            bind_group_layouts: &[Some(&cliff_bgl)],
            immediate_size: 0,
        });
        let cliff_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ocean_ssr_cliff_pipe"),
            layout: Some(&cliff_pl),
            vertex: wgpu::VertexState {
                module: &cliff_shader,
                entry_point: Some("vs"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cliff_shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cliff_verts: [[f32; 3]; 6] = [
            [-18.0, -0.2, -6.0],
            [18.0, -0.2, -6.0],
            [18.0, 14.0, -6.0],
            [-18.0, -0.2, -6.0],
            [18.0, 14.0, -6.0],
            [-18.0, 14.0, -6.0],
        ];
        let cliff_vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_ssr_cliff_vbuf"),
            contents: bytemuck::cast_slice(&cliff_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let render_cliff = |enc: &mut wgpu::CommandEncoder, mvp: [[f32; 4]; 4]| {
            queue.write_buffer(
                &cliff_ubuf,
                0,
                bytemuck::bytes_of(&CliffUniform {
                    mvp,
                    color: [2.4, 0.15, 0.05, 1.0],
                }),
            );
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ocean_ssr_draw_cliff"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.12,
                            g: 0.32,
                            b: 0.68,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &sdv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&cliff_pipe);
            rp.set_bind_group(0, &cliff_bg, &[]);
            rp.set_vertex_buffer(0, cliff_vbuf.slice(..));
            rp.draw(0..6, 0..1);
        };

        let cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.75, 0.45, 0.48).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: true,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            sss_strength: 0.0,
            ..Default::default()
        };
        let mut renderer = InfiniteOceanRenderer::new(device, cfg).expect("init SSR renderer");
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), 1.0, 0.2, 5000.0);

        // Part A: Near camera (view_dist ~ 14 m << 140 m) must reflect the crimson cliff!
        let cam_near_pos = Vec3::new(0.0, 4.0, 18.0);
        let view_near = look_at_rh(cam_near_pos, Vec3::new(0.0, 1.0, -8.0), Vec3::Y);
        let cam_near =
            InfiniteOceanCamera::from_view_proj(view_near, proj, cam_near_pos.to_array(), 1.0);

        let mut enc_off = device.create_command_encoder(&Default::default());
        renderer.bind_scene_optics(None, None);
        renderer.encode_render(device, queue, &mut enc_off, &ocean, &cam_near, &ocv, Some(&pdv));
        queue.submit(Some(enc_off.finish()));
        let near_off = readback_rgba16f_tex(device, queue, &oc, w, h);

        let mut enc_on = device.create_command_encoder(&Default::default());
        render_cliff(&mut enc_on, cam_near.view_proj);
        renderer.bind_scene_optics(Some(&scv), Some(&sdv));
        renderer.encode_render(device, queue, &mut enc_on, &ocean, &cam_near, &ocv, Some(&pdv));
        queue.submit(Some(enc_on.finish()));
        let near_on = readback_rgba16f_tex(device, queue, &oc, w, h);

        let band_mean = |px: &[[f32; 4]], y0: usize, y1: usize| -> [f32; 3] {
            let mut acc = [0.0_f32; 3];
            let mut n = 0.0_f32;
            for y in y0..y1 {
                for x in 96..160usize {
                    let p = px[y * (w as usize) + x];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    n += 1.0;
                }
            }
            [acc[0] / n, acc[1] / n, acc[2] / n]
        };
        let n0 = band_mean(&near_off, 160, 192);
        let n1 = band_mean(&near_on, 160, 192);
        let dr = n1[0] - n0[0];
        let db = n1[2] - n0[2];

        // Part B: Far camera (view_dist > 180 m > 140 m) must cleanly skip reflect_bank SSR.
        let cam_far_pos = Vec3::new(0.0, 40.0, 190.0);
        let view_far = look_at_rh(cam_far_pos, Vec3::new(0.0, 1.0, -6.0), Vec3::Y);
        let cam_far =
            InfiniteOceanCamera::from_view_proj(view_far, proj, cam_far_pos.to_array(), 1.0);

        let mut enc_far_off = device.create_command_encoder(&Default::default());
        renderer.bind_scene_optics(None, None);
        renderer.encode_render(device, queue, &mut enc_far_off, &ocean, &cam_far, &ocv, Some(&pdv));
        queue.submit(Some(enc_far_off.finish()));
        let far_off = readback_rgba16f_tex(device, queue, &oc, w, h);

        let mut enc_far_on = device.create_command_encoder(&Default::default());
        render_cliff(&mut enc_far_on, cam_far.view_proj);
        renderer.bind_scene_optics(Some(&scv), Some(&sdv));
        renderer.encode_render(device, queue, &mut enc_far_on, &ocean, &cam_far, &ocv, Some(&pdv));
        queue.submit(Some(enc_far_on.finish()));
        let far_on = readback_rgba16f_tex(device, queue, &oc, w, h);

        let f0 = band_mean(&far_off, 134, 152);
        let f1 = band_mean(&far_on, 134, 152);
        let far_max_diff = (f1[0] - f0[0])
            .abs()
            .max((f1[1] - f0[1]).abs())
            .max((f1[2] - f0[2]).abs());

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!(
            "[OCEAN SSR reflect_bank] near delta_r={dr:+.4}, delta_b={db:+.4} | far_skip max_diff={far_max_diff:.6}"
        );
        assert!(
            dr > 0.12 && dr > db.abs() * 2.0,
            "near calm water must reflect crimson cliff via reflect_bank SSR: n0={n0:?}, n1={n1:?}"
        );
        assert!(
            far_max_diff < 0.01,
            "far ocean rings (> 140 m) must skip reflect_bank SSR cleanly: f0={f0:?}, f1={f1:?}"
        );
    }

    #[test]
    fn bend_weight_rejects_foreground_depth_discontinuity_halo() {
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute bend_weight halo rejection test"
            );
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let (w, h) = (128u32, 128u32);
        let (_sc, scv, oc, ocv, _sd, sdv, _pd, pdv) =
            make_test_ocean_targets(device, w, h, "ocean_bend");

        // Strong +X coastal wave slope pushing refraction taps right across x = w/2!
        let (tw, th) = (64u32, 64u32);
        let mut coastal_px = Vec::with_capacity((tw * th) as usize);
        for _z in 0..th {
            for x in 0..tw {
                let wx = -32.0 + (x as f32 + 0.5);
                let dy = 0.35 * wx.clamp(-10.0, 10.0);
                coastal_px.push([0.0, dy, 0.0, 0.0]);
            }
        }
        let (_coastal_tex, coastal_view) =
            upload_rgba16f_coastal_tex(device, queue, tw, th, &coastal_px);

        let split_wgsl = r#"
struct P {
    sand_ndc_z: f32,
    rock_ndc_z: f32,
    rock_on: f32,
    _pad: f32,
};
@group(0) @binding(0) var<uniform> p: P;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> Out {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let q = corners[vid % 6u];
    let is_rock = vid >= 6u;
    let x = select(q.x, q.x + 1.0, is_rock);
    let z = select(p.sand_ndc_z, select(p.sand_ndc_z, p.rock_ndc_z, p.rock_on > 0.5), is_rock);
    let c = select(
        vec3<f32>(0.75, 0.68, 0.50),
        select(vec3<f32>(0.75, 0.68, 0.50), vec3<f32>(3.0, 0.0, 3.0), p.rock_on > 0.5),
        is_rock,
    );
    return Out(vec4<f32>(x, q.y, z, 1.0), c);
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
"#;
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct SplitParams {
            sand_ndc_z: f32,
            rock_ndc_z: f32,
            rock_on: f32,
            _pad: f32,
        }
        let split_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean_bend_split_wgsl"),
            source: wgpu::ShaderSource::Wgsl(split_wgsl.into()),
        });
        let split_ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ocean_bend_split_ubuf"),
            contents: bytemuck::bytes_of(&SplitParams {
                sand_ndc_z: 0.9,
                rock_ndc_z: 0.5,
                rock_on: 0.0,
                _pad: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let split_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean_bend_split_bgl"),
            entries: &[bgl_uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let split_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean_bend_split_bg"),
            layout: &split_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: split_ubuf.as_entire_binding(),
            }],
        });
        let split_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ocean_bend_split_pl"),
            bind_group_layouts: &[Some(&split_bgl)],
            immediate_size: 0,
        });
        let split_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ocean_bend_split_pipe"),
            layout: Some(&split_pl),
            vertex: wgpu::VertexState {
                module: &split_shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &split_shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let near = 0.5_f32;
        let far = 100.0_f32;
        let depth_ndc = |dist_m: f32| far * (dist_m - near) / (dist_m * (far - near));
        let seed_split = |enc: &mut wgpu::CommandEncoder, rock_on: bool| {
            queue.write_buffer(
                &split_ubuf,
                0,
                bytemuck::bytes_of(&SplitParams {
                    sand_ndc_z: depth_ndc(6.8),
                    rock_ndc_z: depth_ndc(4.0),
                    rock_on: if rock_on { 1.0 } else { 0.0 },
                    _pad: 0.0,
                }),
            );
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ocean_bend_seed_split"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &scv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &sdv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&split_pipe);
            rp.set_bind_group(0, &split_bg, &[]);
            rp.draw(0..12, 0..1);
        };

        let cam_pos = Vec3::new(0.0, 6.0, 0.0);
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), 1.0, near, far);
        let view = look_at_rh(cam_pos, Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0));
        let cam = InfiniteOceanCamera::from_view_proj(view, proj, cam_pos.to_array(), 1.0);

        let cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.65, 0.58, 0.49).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: false,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            sss_strength: 0.0,
            ..Default::default()
        };
        let mut renderer =
            InfiniteOceanRenderer::new(device, cfg).expect("init bend_weight renderer");
        renderer.bind_coastal_swe_texture(&coastal_view, [-32.0, -32.0, 64.0, 64.0], 4.0);
        renderer.bind_scene_optics(Some(&scv), Some(&sdv));

        let mut enc_sand = device.create_command_encoder(&Default::default());
        seed_split(&mut enc_sand, false);
        renderer.encode_render(device, queue, &mut enc_sand, &ocean, &cam, &ocv, Some(&pdv));
        queue.submit(Some(enc_sand.finish()));
        let px_sand = readback_rgba16f_tex(device, queue, &oc, w, h);

        let mut enc_rock = device.create_command_encoder(&Default::default());
        seed_split(&mut enc_rock, true);
        renderer.encode_render(device, queue, &mut enc_rock, &ocean, &cam, &ocv, Some(&pdv));
        queue.submit(Some(enc_rock.finish()));
        let px_rock = readback_rgba16f_tex(device, queue, &oc, w, h);

        let mut max_halo_db = 0.0_f32;
        let mut worst = (0usize, 0usize, [0.0_f32; 4], [0.0_f32; 4]);
        for y in 40..88usize {
            for x in 60..64usize {
                let a = px_sand[y * (w as usize) + x];
                let b = px_rock[y * (w as usize) + x];
                let db = (b[2] - a[2]).abs();
                if db > max_halo_db {
                    max_halo_db = db;
                    worst = (x, y, a, b);
                }
            }
        }

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");
        eprintln!("[OCEAN bend_weight] max foreground discontinuity halo delta_b={max_halo_db:.6}");
        assert!(
            max_halo_db < 0.01,
            "bend_weight must reject foreground neon-magenta rock halo across depth discontinuity: max_halo_db={max_halo_db} at ({}, {}): sand={:?}, rock={:?}",
            worst.0, worst.1, worst.2, worst.3
        );
    }

    /// Device with `EXPERIMENTAL_RAY_QUERY`, or `None` where the adapter has no ray queries.
    /// Neptune's library code stays `unsafe`-free; only this test opts into wgpu's experimental
    /// feature token, exactly as a host engine would.
    #[allow(unsafe_code)]
    fn ray_query_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let feats = adapter.features();
        if !feats.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return None;
        }
        let required = wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | (feats & (wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP));
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("neptune_rt_test_device"),
            required_features: required,
            required_limits: adapter.limits(),
            // SAFETY: test-only opt-in to wgpu's experimental ray-query API.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .ok()
    }

    /// Axis-aligned box as 12 opaque triangles in a BLAS, placed by `TlasInstance` transform.
    fn build_box_tlas(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        boxes: &[([f32; 3], [f32; 3], u32)],
    ) -> wgpu::Tlas {
        let v: [[f32; 3]; 8] = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let idx: [u32; 36] = [
            0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 3, 2, 6, 3, 6, 7, 0, 3, 7, 0, 7,
            4, 1, 5, 6, 1, 6, 2,
        ];
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_test_box_v"),
            contents: bytemuck::cast_slice(&v),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt_test_box_i"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: 8,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(36),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("rt_test_box_blas"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("rt_test_tlas"),
            max_instances: boxes.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        for (i, (c, half, custom)) in boxes.iter().enumerate() {
            tlas[i] = Some(wgpu::TlasInstance::new(
                &blas,
                [
                    half[0], 0.0, 0.0, c[0], //
                    0.0, half[1], 0.0, c[1], //
                    0.0, 0.0, half[2], c[2],
                ],
                *custom,
                0xFF,
            ));
        }
        let mut enc = device.create_command_encoder(&Default::default());
        enc.build_acceleration_structures(
            [&wgpu::BlasBuildEntry {
                blas: &blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &size,
                        vertex_buffer: &vbuf,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: Some(&ibuf),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            }],
            [&tlas],
        );
        queue.submit(Some(enc.finish()));
        tlas
    }

    fn rows_mean(
        px: &[[f32; 4]],
        w: usize,
        y0: usize,
        y1: usize,
        x0: usize,
        x1: usize,
    ) -> [f32; 3] {
        let mut acc = [0.0_f32; 3];
        let mut n = 0.0_f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = px[y * w + x];
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                n += 1.0;
            }
        }
        [acc[0] / n, acc[1] / n, acc[2] / n]
    }

    #[test]
    fn ray_traced_scene_shadows_and_offscreen_reflections() {
        let Some((device, queue)) = ray_query_device() else {
            eprintln!("[OCEAN RT] adapter has no EXPERIMENTAL_RAY_QUERY; skipping");
            return;
        };
        let (device, queue) = (&device, &queue);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let mut ocean_cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size128,
            ..Default::default()
        };
        for c in &mut ocean_cfg.cascades {
            c.amplitude_scale = 0.0;
        }
        let ocean = IfftOceanGpu::new(device, queue, ocean_cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        let (w, h) = (256u32, 256u32);
        let (_sc, _scv, oc, ocv, _sd, _sdv, _pd, pdv) =
            make_test_ocean_targets(device, w, h, "ocean_rt");
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), 1.0, 0.2, 5000.0);
        let wu = w as usize;

        // Scene A: a sea wall at z = -30 (custom_data 0, grey) that shades the water towards the
        // camera when the sun sits behind it. Scene B: a red overhang far ahead (custom_data 1)
        // that stays above the second camera's frustum, so screen-space reflection can't see it.
        let tlas_a = build_box_tlas(device, queue, &[([0.0, 7.5, -31.0], [30.0, 7.5, 1.0], 0)]);
        let tlas_b = build_box_tlas(
            device,
            queue,
            &[([0.0, 102.0, -70.0], [200.0, 98.0, 8.0], 1)],
        );
        let palette = [[0.5, 0.5, 0.5, 1.0], [0.85, 0.06, 0.04, 1.0]];

        let render = |renderer: &InfiniteOceanRenderer, cam: &InfiniteOceanCamera| {
            let mut enc = device.create_command_encoder(&Default::default());
            renderer.encode_render(device, queue, &mut enc, &ocean, cam, &ocv, Some(&pdv));
            queue.submit(Some(enc.finish()));
            readback_rgba16f_tex(device, queue, &oc, w, h)
        };

        // --- Part A: shadows. Sun low behind the wall (towards -Z), camera looking at it. ---
        let cfg = InfiniteOceanConfig {
            sun_dir: Vec3::new(0.0, 0.5, -0.866).normalize().to_array(),
            aerial_haze_density: 0.0,
            render_sky_backdrop: true,
            clear_color_on_render: true,
            clear_depth_on_render: true,
            ..Default::default()
        };
        let mut renderer = InfiniteOceanRenderer::new(device, cfg).expect("init RT renderer");
        let cam_pos = Vec3::new(0.0, 6.0, 20.0);
        let cam = InfiniteOceanCamera::from_view_proj(
            look_at_rh(cam_pos, Vec3::new(0.0, 0.0, -10.0), Vec3::Y),
            proj,
            cam_pos.to_array(),
            1.0,
        );
        let raster = render(&renderer, &cam);

        // RT pipelines with both effects off must match the raster pipeline exactly.
        let off = crate::OceanRayTracingConfig {
            shadows: false,
            reflections: false,
            ..Default::default()
        };
        renderer
            .bind_ray_traced_scene(
                device,
                queue,
                Some(crate::OceanRayTracedScene {
                    tlas: &tlas_a,
                    instance_albedo: &palette,
                }),
                off,
            )
            .expect("bind RT scene");
        assert!(renderer.ray_traced_scene_bound());
        let rt_off = render(&renderer, &cam);
        let max_off_diff = raster
            .iter()
            .zip(&rt_off)
            .map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0_f32, f32::max))
            .fold(0.0_f32, f32::max);

        renderer.set_ray_tracing_config(
            queue,
            crate::OceanRayTracingConfig {
                reflections: false,
                ..Default::default()
            },
        );
        let shadowed = render(&renderer, &cam);
        // Water just in front of the wall (z ~ -27..-6) vs near water (z > 0) outside the shadow.
        let sh_raster = rows_mean(&raster, wu, 112, 136, 100, 156);
        let sh_rt = rows_mean(&shadowed, wu, 112, 136, 100, 156);
        let near_raster = rows_mean(&raster, wu, 175, 250, 100, 156);
        let near_rt = rows_mean(&shadowed, wu, 175, 250, 100, 156);
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let shade_ratio = lum(sh_rt) / lum(sh_raster).max(1e-6);
        let near_ratio = lum(near_rt) / lum(near_raster).max(1e-6);

        // --- Part B: reflections of geometry above the frustum (screen-space can't see it). ---
        renderer
            .bind_ray_traced_scene(
                device,
                queue,
                Some(crate::OceanRayTracedScene {
                    tlas: &tlas_b,
                    instance_albedo: &palette,
                }),
                crate::OceanRayTracingConfig {
                    shadows: false,
                    ..Default::default()
                },
            )
            .expect("rebind RT scene B");
        renderer.set_config(InfiniteOceanConfig {
            sun_dir: Vec3::new(0.6, 0.7, 0.4).normalize().to_array(),
            ..cfg
        });
        let cam2_pos = Vec3::new(0.0, 3.0, 0.0);
        let cam2 = InfiniteOceanCamera::from_view_proj(
            look_at_rh(cam2_pos, Vec3::new(0.0, 0.0, -4.0), Vec3::Y),
            proj,
            cam2_pos.to_array(),
            1.0,
        );
        let refl_rt = render(&renderer, &cam2);
        renderer
            .bind_ray_traced_scene(device, queue, None, crate::OceanRayTracingConfig::default())
            .expect("unbind RT scene");
        assert!(!renderer.ray_traced_scene_bound());
        let refl_raster = render(&renderer, &cam2);
        // Camera pitched 37 deg down: the frustum top is below the horizon, so the overhang
        // (bottom 4 m up at z = -62) is off-screen, yet every grazing mirror ray hits it.
        let r_raster = rows_mean(&refl_raster, wu, 0, 48, 64, 192);
        let r_rt = rows_mean(&refl_rt, wu, 0, 48, 64, 192);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "validation error: {err:?}");
        eprintln!(
            "[OCEAN RT] rt_off_max_diff={max_off_diff:.6} | shadow lum ratio={shade_ratio:.3} near ratio={near_ratio:.3} \
             | refl raster={r_raster:?} rt={r_rt:?}"
        );
        assert!(
            max_off_diff < 1e-3,
            "RT pipeline with effects off must equal raster output, max diff {max_off_diff}"
        );
        assert!(
            shade_ratio < 0.7,
            "water behind the sea wall must darken in its ray-traced shadow: {sh_raster:?} -> {sh_rt:?}"
        );
        assert!(
            (near_ratio - 1.0).abs() < 0.03,
            "sunlit near water must stay unchanged: {near_raster:?} -> {near_rt:?}"
        );
        assert!(
            r_rt[2] < r_raster[2] * 0.85
                && (r_rt[0] - r_rt[2]) > (r_raster[0] - r_raster[2]) + 0.01,
            "water must reflect the off-screen red overhang instead of blue sky: raster={r_raster:?} rt={r_rt:?}"
        );
    }
}
