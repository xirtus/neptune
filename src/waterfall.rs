// SPDX-License-Identifier: MPL-2.0
//! Detached Analytic Glassy Nappe Ribbons & Stateless 262k Sparkling Micro-Droplet Streaks (`MPL-2.0`).
//!
//! Zero-compute-overhead, real-photography-based free-fall waterfall renderer driven directly by
//! [`GpuLipSegment`] (`crate::lip_extractor::GpuLipSegment`):
//!
//! 1. **Sub-pass A — Detached Analytic Free-Fall Glassy Nappe Ribbons (`render_nappe`):**
//!    - Instanced `4 × 24` parametric ribbon strip per active `GpuLipSegment` (`τ ∈ [0, min(impact_tau, max_fall_tau_s)]`)
//!      evaluating the true detached 3D free-fall parabola `p(u, τ) = p_lip + t*u + v0*τ + 0.5*g*τ²`
//!      with Rayleigh–Taylor / wind-wave lateral undulation and continuity thickness `h(τ) = q / |v(τ)|`.
//!    - **Anti-milk real-photography optics (`fs_nappe`):**
//!      - *Zone 1 (`τ < 0.35 s`):* Crystal-clear `IOR = 1.333` refractive glass (`F0 = 0.0204`) bending
//!        the real opaque scene color behind the sheet with subtle emerald/teal Beer-Lambert absorption
//!        and near-zero foam so dark wet cliff rock shows clearly through.
//!      - *Zone 2 (`τ ∈ [0.35, 1.35 s]`):* Dynamic Rayleigh–Taylor & Kelvin–Helmholtz breakup eroding the
//!        ribbon into pulsing vertical curtains with `20–45%` open porous air gaps (`discard`) revealing
//!        shadowed rock and sky behind the veil.
//!      - *Zone 3 (Aerated heads):* Steep directional sun lighting + cool slate-blue shadowed undersides
//!        + razor-sharp GGX micro-specular glints (never flat uniform white milk), softly depth-tested
//!        against opaque scene depth.
//! 2. **Sub-pass B — Stateless 262,144 `1/120 s` Motion-Blurred Sparkling Streaks (`render_streaks`):**
//!    - Zero compute pass: instanced `droplet_count` (default `262,144`, up to `524,288`) 6-vertex
//!      screen-aligned velocity-capsule quads driven by deterministic integer hashes of `@builtin(instance_index)`.
//!    - Evaluates `1.0–2.4 Hz` pulsing Rayleigh–Taylor "water bombs", closed-form parabolic free-fall,
//!      and analytical 3D outward rock-ledge bounce splash for `τ > impact_tau` above the plunge pool.
//!    - Projects `1/120 s` shutter motion streak (`2.0..26.0 px` length, razor-thin `1.1..2.6 px` width)
//!      shaded with anti-aliased capsule SDF, animated tumbling GGX diamond sun glints, dual-lobe Mie
//!      forward scattering (`HG(g = +0.85)`), premultiplied alpha blending, and hardware `DepthCompare::Less`
//!      testing (`depth_write_enabled: false`).

use bevy_math::Mat4;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::lip_extractor::GpuLipSegment;
use crate::error::NeptuneError as RenderHardwareError;

/// Default HDR render target format (`Rgba16Float`).
pub const WATERFALL_STREAKS_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Default hardware depth buffer format (`Depth32Float`).
pub const WATERFALL_STREAKS_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Default stateless micro-droplet streak instance count (`262,144`).
pub const DEFAULT_DROPLET_COUNT: u32 = 262_144;

/// Maximum supported stateless micro-droplet streak instance count (`524,288`).
pub const MAX_DROPLET_COUNT: u32 = 524_288;

/// Default maximum `GpuLipSegment` capacity allocated in the internal GPU storage buffer.
pub const DEFAULT_MAX_LIP_SEGMENTS: u32 = 1024;

/// Parametric ribbon subdivisions across lip segment width.
pub const NAPPE_U_SEGMENTS: u32 = 4;

/// Parametric ribbon subdivisions along free-fall time `τ`.
pub const NAPPE_V_SEGMENTS: u32 = 24;

/// Total vertices drawn per `GpuLipSegment` ribbon (`4 × 24 × 6 = 576`).
pub const NAPPE_VERTEX_COUNT: u32 = NAPPE_U_SEGMENTS * NAPPE_V_SEGMENTS * 6;

/// Gravitational acceleration (`m/s²`).
pub const WATERFALL_GRAVITY_MPS2: f32 = 9.81;

/// Default `1/120 s` camera shutter exposure for micro-droplet motion-blur streaks.
pub const DEFAULT_SHUTTER_DT_S: f32 = 1.0 / 120.0;

const _: () = assert!(std::mem::size_of::<GpuLipSegment>() == 48);

// ============================================================================
// 1. Public Configuration & Camera Descriptor
// ============================================================================

/// Configuration for [`FluidWaterfallStreaksGpu`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidWaterfallStreaksConfig {
    /// Target HDR color format (default `Rgba16Float`).
    pub color_format: wgpu::TextureFormat,
    /// Hardware depth buffer format for streak testing (default `Depth32Float`).
    pub depth_format: wgpu::TextureFormat,
    /// Number of stateless micro-droplet streak instances drawn (`1..=524_288`, default `262_144`).
    pub droplet_count: u32,
    /// Internal `GpuLipSegment` buffer capacity (default `1024`).
    pub max_lip_segments: u32,
    /// Maximum free-fall ribbon integration time `τ_max` in seconds (default `1.85`).
    pub max_fall_tau_s: f32,
    /// Virtual shutter integration time in seconds for droplet streaks (default `1.0 / 120.0`).
    pub shutter_dt_s: f32,
    /// Minimum screen-space streak length in pixels (default `2.0`).
    pub min_streak_len_px: f32,
    /// Maximum screen-space streak length in pixels (default `26.0`).
    pub max_streak_len_px: f32,
    /// Minimum screen-space streak width in pixels (default `1.1`).
    pub min_streak_width_px: f32,
    /// Maximum screen-space streak width in pixels (default `2.6`).
    pub max_streak_width_px: f32,
    /// Linear HDR sun radiance color.
    pub sun_color: [f32; 3],
    /// Linear HDR sky zenith color.
    pub sky_zenith_color: [f32; 3],
    /// Linear HDR sky horizon color.
    pub sky_horizon_color: [f32; 3],
    /// Beer-Lambert optical absorption `[sigma_r, sigma_g, sigma_b]` in `1/m` for nappe glass.
    pub absorption_rgb: [f32; 3],
    /// Screen-space refraction offset strength for Zone 1/2 glassy nappe curtains.
    pub refraction_strength: f32,
    /// Water Fresnel reflectance at normal incidence (`0.0204` for IOR `1.333`).
    pub fresnel_f0: f32,
    /// Multiplier for tumbling HDR diamond sun glints on micro-droplets.
    pub sparkle_intensity: f32,
}

impl Default for FluidWaterfallStreaksConfig {
    fn default() -> Self {
        Self {
            color_format: WATERFALL_STREAKS_HDR_FORMAT,
            depth_format: WATERFALL_STREAKS_DEPTH_FORMAT,
            droplet_count: DEFAULT_DROPLET_COUNT,
            max_lip_segments: DEFAULT_MAX_LIP_SEGMENTS,
            max_fall_tau_s: 1.85,
            shutter_dt_s: DEFAULT_SHUTTER_DT_S,
            min_streak_len_px: 2.0,
            max_streak_len_px: 26.0,
            min_streak_width_px: 1.1,
            max_streak_width_px: 2.6,
            sun_color: [3.95, 3.62, 3.04],
            sky_zenith_color: [0.22, 0.48, 0.90],
            sky_horizon_color: [0.72, 0.85, 0.98],
            absorption_rgb: [0.38, 0.12, 0.06],
            refraction_strength: 0.032,
            fresnel_f0: 0.0204,
            sparkle_intensity: 1.0,
        }
    }
}

/// Per-frame camera, lighting, and simulation time parameters consumed by
/// [`FluidWaterfallStreaksGpu::render_nappe`] and [`FluidWaterfallStreaksGpu::render_streaks`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidWaterfallStreaksCamera {
    /// Column-major combined `proj * view` clip matrix (`[0, 1]` NDC Z).
    pub view_proj: [[f32; 4]; 4],
    /// Column-major inverse `(proj * view)^(-1)` matrix.
    pub inv_view_proj: [[f32; 4]; 4],
    /// World-space camera eye position in meters.
    pub camera_pos: [f32; 3],
    /// Normalized world-space direction vector pointing toward the sun.
    pub sun_dir: [f32; 3],
    /// Viewport width in pixels.
    pub viewport_w: u32,
    /// Viewport height in pixels.
    pub viewport_h: u32,
    /// Elapsed simulation time in seconds.
    pub time_s: f32,
    /// World-space plunge-pool water surface Y coordinate in meters.
    pub water_level_y: f32,
    /// Linear HDR exposure scalar (default `1.0`).
    pub exposure: f32,
    /// Perspective near clip plane in meters.
    pub near_plane: f32,
    /// Perspective far clip plane in meters.
    pub far_plane: f32,
}

impl Default for FluidWaterfallStreaksCamera {
    fn default() -> Self {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        Self {
            view_proj: id,
            inv_view_proj: id,
            camera_pos: [0.0, 4.0, 10.0],
            sun_dir: [0.45, 0.78, 0.43],
            viewport_w: 1280,
            viewport_h: 720,
            time_s: 0.0,
            water_level_y: 0.0,
            exposure: 1.0,
            near_plane: 0.1,
            far_plane: 2500.0,
        }
    }
}

impl FluidWaterfallStreaksCamera {
    /// Build a [`FluidWaterfallStreaksCamera`] from `bevy_math::Mat4` view & projection matrices.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_view_proj(
        view: Mat4,
        proj: Mat4,
        camera_pos: [f32; 3],
        sun_dir: [f32; 3],
        viewport_w: u32,
        viewport_h: u32,
        time_s: f32,
        water_level_y: f32,
    ) -> Self {
        let vp = proj * view;
        Self {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            camera_pos,
            sun_dir,
            viewport_w: viewport_w.max(1),
            viewport_h: viewport_h.max(1),
            time_s,
            water_level_y,
            exposure: 1.0,
            near_plane: 0.1,
            far_plane: 2500.0,
        }
    }
}

// ============================================================================
// 2. GPU Uniform Layout (288 bytes, 16-byte aligned)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuWaterfallStreaksUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, time_s]`
    camera_time: [f32; 4],
    /// `[sun_x, sun_y, sun_z, water_level_y]`
    sun_water: [f32; 4],
    /// `[viewport_w, viewport_h, inv_w, inv_h]`
    viewport: [f32; 4],
    /// `[exposure, max_fall_tau_s, shutter_dt_s, sparkle_intensity]`
    sim_params: [f32; 4],
    /// `[min_len_px, max_len_px, min_width_px, max_width_px]`
    streak_clamp: [f32; 4],
    /// `[sun_r, sun_g, sun_b, fresnel_f0]`
    sun_fresnel: [f32; 4],
    /// `[zenith_r, zenith_g, zenith_b, refraction_strength]`
    sky_zenith_refract: [f32; 4],
    /// `[horizon_r, horizon_g, horizon_b, near_plane]`
    sky_horizon_near: [f32; 4],
    /// `[sigma_r, sigma_g, sigma_b, far_plane]`
    absorption_far: [f32; 4],
    /// `[lip_count, droplet_count, u_seg, v_seg]`
    counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuWaterfallStreaksUniforms>() == 288);

// ============================================================================
// 3. WGSL Shaders (wgpu 30 Validated, Zero Reserved Keywords)
// ============================================================================

/// Sub-pass A WGSL: Detached Analytic Free-Fall Glassy Nappe Ribbons (`vs_nappe` / `fs_nappe`).
pub const FLUID_WATERFALL_NAPPE_WGSL: &str = r#"
struct WaterfallUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_time: vec4<f32>,        // [cam_x, cam_y, cam_z, time_s]
    sun_water: vec4<f32>,          // [sun_x, sun_y, sun_z, water_level_y]
    viewport: vec4<f32>,           // [w, h, inv_w, inv_h]
    sim_params: vec4<f32>,         // [exposure, max_fall_tau_s, shutter_dt_s, sparkle_intensity]
    streak_clamp: vec4<f32>,       // [min_len_px, max_len_px, min_width_px, max_width_px]
    sun_fresnel: vec4<f32>,        // [sun_r, sun_g, sun_b, fresnel_f0]
    sky_zenith_refract: vec4<f32>, // [zenith_r, zenith_g, zenith_b, refraction_strength]
    sky_horizon_near: vec4<f32>,   // [horizon_r, horizon_g, horizon_b, near_plane]
    absorption_far: vec4<f32>,     // [sigma_r, sigma_g, sigma_b, far_plane]
    counts: vec4<u32>,             // [lip_count, droplet_count, u_seg, v_seg]
};

struct GpuLipSegment {
    pos_q: vec4<f32>,        // [lip_x, lip_y, lip_z, q_flux]
    vel_tau: vec4<f32>,      // [vx, vy, vz, impact_tau]
    outward_meta: vec4<f32>, // [out_x, out_z, seg_width_m, crest_depth_m]
};

@group(0) @binding(0) var<uniform> u: WaterfallUniforms;
@group(0) @binding(1) var<storage, read> lips: array<GpuLipSegment>;
@group(0) @binding(2) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(3) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(4) var linear_sampler: sampler;

struct NappeVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) tangent_dir: vec3<f32>,
    @location(3) flow_dir: vec3<f32>,
    @location(4) ribbon_meta: vec4<f32>, // [tau, tau_max, h_tau, q_flux]
    @location(5) lip_coord: vec2<f32>,   // [world_lateral_m, u_frac]
};

const PI: f32 = 3.14159265359;
const GRAVITY_Y: f32 = -9.81;

fn safe_norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

@vertex
fn vs_nappe(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> NappeVertexOut {
    var vout: NappeVertexOut;
    vout.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vout.world_pos = vec3<f32>(0.0);
    vout.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    vout.tangent_dir = vec3<f32>(1.0, 0.0, 0.0);
    vout.flow_dir = vec3<f32>(0.0, -1.0, 0.0);
    vout.ribbon_meta = vec4<f32>(0.0, 1.0, 0.1, 0.5);
    vout.lip_coord = vec2<f32>(0.0, 0.5);

    if (iid >= u.counts.x || iid >= arrayLength(&lips)) {
        return vout;
    }

    let u_seg = max(u.counts.z, 1u);
    let v_seg = max(u.counts.w, 1u);
    let u_verts = u_seg + 1u;
    let iu = vid % u_verts;
    let iv = vid / u_verts;
    if (iv > v_seg) {
        return vout;
    }

    let u_frac = f32(iu) / f32(u_seg);
    let v_frac = f32(iv) / f32(v_seg);

    let seg = lips[iid];
    let p_lip = seg.pos_q.xyz;
    let q_flux = max(seg.pos_q.w, 0.02);
    let v0 = seg.vel_tau.xyz;
    let impact_tau = max(seg.vel_tau.w, 0.05);
    let tau_max = clamp(min(impact_tau, u.sim_params.y), 0.05, 3.0);
    let tau = v_frac * tau_max;

    let out_xz_raw = seg.outward_meta.xy;
    let out_xz_len2 = dot(out_xz_raw, out_xz_raw);
    let out_xz = select(
        vec2<f32>(0.0, 1.0),
        out_xz_raw * inverseSqrt(out_xz_len2),
        out_xz_len2 > 1e-6,
    );
    let seg_width = max(seg.outward_meta.z, 0.08);
    let tangent = vec3<f32>(out_xz.y, 0.0, -out_xz.x);
    let out_3d = vec3<f32>(out_xz.x, 0.0, out_xz.y);

    // Natural aerodynamic lateral flare as water falls and spreads into the air (fuses adjacent chutes organically).
    let flare = 1.16 + 0.38 * tau;
    let u_m = (u_frac - 0.5) * seg_width * flare;
    let lip_world = p_lip + tangent * u_m;
    let lat_coord = dot(lip_world.xz, tangent.xz) + lip_world.y * 0.35;

    let g_vec = vec3<f32>(0.0, GRAVITY_Y, 0.0);
    let vel_tau = v0 + g_vec * tau;
    let spd_tau = max(length(vel_tau), 0.5);
    let h_tau = q_flux / spd_tau;

    let p_base = lip_world + v0 * tau + 0.5 * g_vec * tau * tau;
    let n_base = safe_norm3(cross(vel_tau, tangent), out_3d);

    // Animated Rayleigh-Taylor & wind-wave lateral undulation (anchored to 0 at cliff lip).
    let t = u.camera_time.w;
    let phase1 = lat_coord * 2.1 + (tau - t * 0.95) * 4.4;
    let phase2 = lat_coord * 4.6 + (tau - t * 1.25) * 7.8;
    let wave = sin(phase1) + 0.42 * sin(phase2);
    let dwave_dlat = cos(phase1) * 2.1 + 0.42 * cos(phase2) * 4.6;
    let dwave_dtau = cos(phase1) * 4.4 + 0.42 * cos(phase2) * 7.8;

    let amp = smoothstep(0.03, 0.72, tau) * (0.09 + 0.055 * clamp(q_flux * 0.25, 0.0, 1.4));
    let world_pos = p_base + n_base * (wave * amp);

    // Perturbed analytical sheet normal from undulation slopes.
    let flow_unit = vel_tau / spd_tau;
    let slope_lat = dwave_dlat * amp;
    let slope_flow = (dwave_dtau * amp) / spd_tau;
    let n_perturbed = safe_norm3(
        n_base - tangent * slope_lat - flow_unit * slope_flow,
        n_base,
    );

    vout.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    vout.world_pos = world_pos;
    vout.world_normal = n_perturbed;
    vout.tangent_dir = tangent;
    vout.flow_dir = flow_unit;
    vout.ribbon_meta = vec4<f32>(tau, tau_max, h_tau, q_flux);
    vout.lip_coord = vec2<f32>(lat_coord, u_frac);
    return vout;
}

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, vec3<f32>(p3.y + 33.33, p3.z + 33.33, p3.x + 33.33));
    return fract((p3.x + p3.y) * (p3.z + d));
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

// Speed-invariant advected octave cross-fade (inspired by Claude's fluid_fall_nappe.rs):
// keeps liquid clumps & strands at natural physical meter length as gravity accelerates them.
fn advected_noise2(lat_m: f32, birth_t: f32, speed: f32, len_m: f32, per_m: f32, seed: f32) -> f32 {
    let lod = log2(max(speed / max(len_m, 0.05), 1.0));
    let k = floor(lod);
    let w = smoothstep(0.0, 1.0, lod - k);
    let fa = exp2(k);
    let na = value_noise2(vec2<f32>(lat_m * per_m + k * 17.31 + seed, birth_t * fa));
    let nb = value_noise2(vec2<f32>(lat_m * per_m + (k + 1.0) * 17.31 + seed, birth_t * fa * 2.0));
    let gain = inverseSqrt(w * w + (1.0 - w) * (1.0 - w));
    return clamp(0.5 + (mix(na, nb, w) - 0.5) * gain, 0.0, 1.0);
}

fn linearize_ndc_z(ndc_z: f32) -> f32 {
    let near_p = u.sky_horizon_near.w;
    let far_p = u.absorption_far.w;
    return (near_p * far_p) / max(far_p - ndc_z * (far_p - near_p), 1e-4);
}

fn ggx_ndf(ndh: f32, roughness: f32) -> f32 {
    let a = max(roughness * roughness, 0.002);
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

@fragment
fn fs_nappe(fin: NappeVertexOut) -> @location(0) vec4<f32> {
    let tau = fin.ribbon_meta.x;
    let tau_max = fin.ribbon_meta.y;
    let h_tau = fin.ribbon_meta.z;
    let q_flux = fin.ribbon_meta.w;
    let lat_m = fin.lip_coord.x;
    let time_s = u.camera_time.w;

    // 1. Fast scalar soft depth-test against opaque scene depth buffer.
    let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex));
    let px = clamp(
        vec2<i32>(i32(fin.clip_pos.x), i32(fin.clip_pos.y)),
        vec2<i32>(0, 0),
        depth_dims - vec2<i32>(1, 1),
    );
    let scene_ndc_z = textureLoad(scene_depth_tex, px, 0);
    let frag_ndc_z = fin.clip_pos.z;
    if (frag_ndc_z > scene_ndc_z) {
        discard;
    }

    var depth_soft = 1.0;
    if (scene_ndc_z < 0.9999) {
        let gap_m = linearize_ndc_z(scene_ndc_z) - linearize_ndc_z(frag_ndc_z);
        depth_soft = smoothstep(0.0, 0.28, gap_m);
        if (depth_soft <= 0.005) {
            discard;
        }
    }

    let pool_fade = smoothstep(u.sun_water.w - 0.15, u.sun_water.w + 0.45, fin.world_pos.y);
    let tau_end_fade = 1.0 - smoothstep(tau_max * 0.78, tau_max * 1.00, tau);
    let geom_fade = depth_soft * pool_fade * tau_end_fade;
    if (geom_fade <= 0.005) {
        discard;
    }

    // 2. Multi-scale advected fields: lean macro sheet variation (3-5m) + speed-invariant lobes & strands
    // so water naturally forms irregular wide pouring curtains AND delicate slender side streams.
    let birth_t = time_s - tau;
    let fall_spd = max(q_flux / max(h_tau, 0.01), 1.5);
    let macro_sheet = value_noise2(vec2<f32>(lat_m * 0.42 + 19.3, birth_t * 0.55));
    let lobe_coarse = advected_noise2(lat_m, birth_t, fall_spd, 1.5, 1.35, 0.0);
    let lobe_detail = advected_noise2(lat_m, birth_t, fall_spd, 0.55, 3.4, 41.7);
    let strand_noise = value_noise2(vec2<f32>(lat_m * 7.8 + 93.1, birth_t * 1.45));

    // Organic irregular sheet silhouette: macro_sheet varies local thickness while preserving 15-35% Zone 2 porosity.
    let zone2_t = smoothstep(0.26, 1.10, tau);
    let flux_hold = clamp(q_flux * 0.05, 0.0, 0.09);
    let lobe_fbm = 0.52 * lobe_coarse + 0.48 * lobe_detail;
    let breakup_field = clamp(0.62 * lobe_fbm + 0.38 * strand_noise, 0.0, 1.0);
    let hole_threshold = zone2_t * (0.50 - flux_hold) * mix(0.84, 1.24, 1.0 - macro_sheet);
    if (breakup_field < hole_threshold) {
        discard;
    }
    // Noise-warped organic lateral edge so fused wide curtains blend seamlessly without uniform tube stripes.
    let u_warp = fin.lip_coord.y + (macro_sheet - 0.5) * 0.28 + (lobe_coarse - 0.5) * 0.14;
    let u_edge = smoothstep(0.0, 0.26, u_warp) * smoothstep(1.0, 0.74, u_warp);
    let edge_cutout = smoothstep(hole_threshold, hole_threshold + 0.16, breakup_field) * u_edge;
    if (edge_cutout <= 0.005) {
        discard;
    }

    // 3. World-space continuous multi-scale curved liquid-curtain normal (NOT identical per-cell cylinders!).
    let v_world = safe_norm3(u.camera_time.xyz - fin.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let macro_curve = (macro_sheet - 0.5) * 0.65 + (lobe_coarse - 0.5) * 0.42;
    var ng = safe_norm3(fin.world_normal + fin.tangent_dir * macro_curve, fin.world_normal);
    if (dot(ng, v_world) < 0.0) {
        ng = -ng;
    }
    // Surface-gradient height relief (crisp poured-glass macro bulges, medium lobes & flowing capillary ripples).
    let dpx = dpdx(fin.world_pos);
    let dpy = dpdy(fin.world_pos);
    let bump_h = macro_sheet * 0.095 + lobe_coarse * 0.050 + lobe_detail * 0.022 + strand_noise * 0.010;
    let r1 = cross(dpy, ng);
    let r2 = cross(ng, dpx);
    let det = dot(dpx, r1);
    var n_world = ng;
    if (abs(det) > 1e-7) {
        let grad = (dpdx(bump_h) * r1 + dpdy(bump_h) * r2) * sign(det);
        n_world = safe_norm3(abs(det) * ng - grad, ng);
    }
    if (dot(n_world, v_world) < 0.06) {
        n_world = safe_norm3(n_world + v_world * (0.06 - dot(n_world, v_world)), ng);
    }
    let sun_dir = safe_norm3(u.sun_water.xyz, vec3<f32>(0.45, 0.78, 0.43));

    // 4. True 3D projected optical lens refraction (IOR = 1.333, depth-validated so foreground rocks never bleed!).
    let screen_uv = clamp(fin.clip_pos.xy * u.viewport.zw, vec2<f32>(0.001), vec2<f32>(0.999));
    let f0 = u.sun_fresnel.w;
    let cos_theta = clamp(dot(n_world, v_world), 0.0, 1.0);
    let omc = 1.0 - cos_theta;
    let omc2 = omc * omc;
    let fresnel = f0 + (1.0 - f0) * (omc2 * omc2 * omc);

    let frag_lin_z = linearize_ndc_z(frag_ndc_z);
    var behind_gap_m = 2.2;
    if (scene_ndc_z < 0.9999) {
        behind_gap_m = clamp(linearize_ndc_z(scene_ndc_z) - frag_lin_z, 0.08, 8.0);
    }
    let lens_travel_m = clamp(behind_gap_m * 0.55, 0.16, 1.65) * clamp(u.sky_zenith_refract.w * 28.0, 0.45, 2.2);

    let r_refr_g = refract(-v_world, n_world, 0.7501875); // 1.0 / 1.333
    let r_refr_r = refract(-v_world, n_world, 0.7524454); // 1.0 / 1.329
    let r_refr_b = refract(-v_world, n_world, 0.7473842); // 1.0 / 1.338

    let c_rg = u.view_proj * vec4<f32>(fin.world_pos + r_refr_g * lens_travel_m, 1.0);
    let c_rr = u.view_proj * vec4<f32>(fin.world_pos + r_refr_r * lens_travel_m, 1.0);
    let c_rb = u.view_proj * vec4<f32>(fin.world_pos + r_refr_b * lens_travel_m, 1.0);

    let uv_g_raw = vec2<f32>(c_rg.x / max(c_rg.w, 0.05) * 0.5 + 0.5, 0.5 - c_rg.y / max(c_rg.w, 0.05) * 0.5);
    let uv_r_raw = vec2<f32>(c_rr.x / max(c_rr.w, 0.05) * 0.5 + 0.5, 0.5 - c_rr.y / max(c_rr.w, 0.05) * 0.5);
    let uv_b_raw = vec2<f32>(c_rb.x / max(c_rb.w, 0.05) * 0.5 + 0.5, 0.5 - c_rb.y / max(c_rb.w, 0.05) * 0.5);

    var uv_g = clamp(screen_uv + clamp(uv_g_raw - screen_uv, vec2<f32>(-0.075), vec2<f32>(0.075)), vec2<f32>(0.002), vec2<f32>(0.998));
    var uv_r = clamp(screen_uv + clamp(uv_r_raw - screen_uv, vec2<f32>(-0.078), vec2<f32>(0.078)), vec2<f32>(0.002), vec2<f32>(0.998));
    var uv_b = clamp(screen_uv + clamp(uv_b_raw - screen_uv, vec2<f32>(-0.078), vec2<f32>(0.078)), vec2<f32>(0.002), vec2<f32>(0.998));

    // Depth-validate refracted texel: reject foreground rocks closer than the water sheet!
    let px_g = clamp(vec2<i32>(uv_g * u.viewport.xy), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let refr_lin_z = linearize_ndc_z(textureLoad(scene_depth_tex, px_g, 0));
    if (refr_lin_z <= frag_lin_z || c_rg.w <= 0.05) {
        uv_g = screen_uv;
        uv_r = screen_uv;
        uv_b = screen_uv;
    }

    let behind_rgb = vec3<f32>(
        textureSampleLevel(scene_color_tex, linear_sampler, uv_r, 0.0).r,
        textureSampleLevel(scene_color_tex, linear_sampler, uv_g, 0.0).g,
        textureSampleLevel(scene_color_tex, linear_sampler, uv_b, 0.0).b,
    );

    // Crystal-clear glass Beer-Lambert transmission + subtle turquoise volume tint (like UE5.1 690s poured glass).
    let optical_path = h_tau * (1.10 + 0.55 * zone2_t);
    let beer_transmittance = exp(-u.absorption_far.xyz * optical_path);
    let caustic_focus = 1.0 + 0.30 * clamp(lobe_detail - 0.42, 0.0, 0.58) * (1.0 - fresnel);
    let deep_water_tint = vec3<f32>(0.04, 0.22, 0.30) * (0.48 + 0.52 * clamp(dot(n_world, sun_dir) * 0.5 + 0.5, 0.0, 1.0));
    let refracted_glass = behind_rgb * beer_transmittance * caustic_focus
        + deep_water_tint * (vec3<f32>(1.0) - beer_transmittance) * 0.85;

    // Mirror sky reflection & grazing liquid meniscus rim (makes clear glass water unmistakably legible!).
    let r_world = reflect(-v_world, n_world);
    let sky_t = clamp(r_world.y * 0.5 + 0.5, 0.0, 1.0);
    let env_sky_raw = mix(u.sky_horizon_near.xyz, u.sky_zenith_refract.xyz, pow(sky_t, 0.65));
    let env_sky = mix(env_sky_raw, u.sky_horizon_near.xyz * 0.28, smoothstep(0.0, -0.25, r_world.y));
    let meniscus_rim = pow(omc, 2.8) * (0.40 + 0.60 * edge_cutout);

    let half_vec = safe_norm3(sun_dir + v_world, sun_dir);
    let ndh = clamp(dot(n_world, half_vec), 0.0, 1.0);
    let ndl = clamp(dot(n_world, sun_dir), 0.0, 1.0);

    // 5. COLLISION-CURATED WHITEWATER GOLDEN RATIO:
    // Upper lip & smooth troughs stay crystal-clear poured glass refracting wet rock;
    // luminous whitewater ignites on turbulent shear crests, rock-ledge impacts, close rock grazes & plunge-pool boil!
    let rock_impact = smoothstep(tau_max - 0.28, tau_max - 0.02, tau);
    let rock_graze = (1.0 - smoothstep(0.18, 1.15, behind_gap_m)) * smoothstep(0.14, 0.48, tau);
    let pool_collision = 1.0 - smoothstep(u.sun_water.w + 0.4, u.sun_water.w + 5.2, fin.world_pos.y);
    let shear_vein = smoothstep(0.56, 0.88, breakup_field) * smoothstep(0.42, 0.84, strand_noise) * smoothstep(0.35, 1.05, tau);

    let collision_energy = clamp(
        max(max(rock_impact * 0.94, pool_collision * 0.95), max(rock_graze * 0.78, shear_vein * 0.68)),
        0.0,
        0.95,
    );
    let aeration = collision_energy * (0.42 + 0.58 * smoothstep(0.28, 0.78, breakup_field));

    let slate_shadow = vec3<f32>(0.09, 0.17, 0.26) * (0.62 + 0.38 * sky_t);
    let sun_lit_foam = u.sun_fresnel.xyz * (0.24 + 0.76 * pow(ndl, 1.35)) + env_sky * 0.16;
    let backlit_mie = pow(clamp(dot(sun_dir, -v_world), 0.0, 1.0), 4.0) * 0.45 * u.sun_fresnel.xyz;
    let aerated_head_rgb = mix(slate_shadow, sun_lit_foam, smoothstep(0.04, 0.68, ndl)) + backlit_mie;

    let glass_rgb = mix(refracted_glass, env_sky, clamp(fresnel * 0.92 + meniscus_rim * 0.42, 0.0, 0.94));
    let base_surface = mix(glass_rgb, aerated_head_rgb, aeration);

    // Dual-lobe poured-glass mirror sun highlight: tight pinpoint crystal glint + soft sheen.
    let spec_pin = pow(ndh, 720.0) * 32.0 + pow(ndh, 64.0) * 0.65;
    let ggx_rough = mix(0.032, 0.11, aeration);
    let spec_d = ggx_ndf(ndh, ggx_rough);
    let spec_glint = u.sun_fresnel.xyz
        * ((spec_pin * (1.0 - aeration * 0.75) * 0.025 + spec_d * 0.024)
            * (0.18 + 0.82 * ndl) * (0.45 + 0.55 * fresnel + 0.35 * aeration));

    let final_rgb = (base_surface + spec_glint) * u.sim_params.x;
    // Output full lens replacement inside the stream body (feathered cleanly at cutouts/edges) so
    // refracted rock replaces un-refracted rock sharply with zero muddy double-image ghosting!
    let alpha = clamp(edge_cutout * geom_fade, 0.0, 0.98);

    return vec4<f32>(final_rgb, alpha);
}
"#;

/// Sub-pass B WGSL: Stateless 262k `1/120 s` Motion-Blurred Sparkling Micro-Droplet Streaks (`vs_streak` / `fs_streak`).
pub const FLUID_WATERFALL_STREAKS_WGSL: &str = r#"
struct WaterfallUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_time: vec4<f32>,        // [cam_x, cam_y, cam_z, time_s]
    sun_water: vec4<f32>,          // [sun_x, sun_y, sun_z, water_level_y]
    viewport: vec4<f32>,           // [w, h, inv_w, inv_h]
    sim_params: vec4<f32>,         // [exposure, max_fall_tau_s, shutter_dt_s, sparkle_intensity]
    streak_clamp: vec4<f32>,       // [min_len_px, max_len_px, min_width_px, max_width_px]
    sun_fresnel: vec4<f32>,        // [sun_r, sun_g, sun_b, fresnel_f0]
    sky_zenith_refract: vec4<f32>, // [zenith_r, zenith_g, zenith_b, refraction_strength]
    sky_horizon_near: vec4<f32>,   // [horizon_r, horizon_g, horizon_b, near_plane]
    absorption_far: vec4<f32>,     // [sigma_r, sigma_g, sigma_b, far_plane]
    counts: vec4<u32>,             // [lip_count, droplet_count, u_seg, v_seg]
};

struct GpuLipSegment {
    pos_q: vec4<f32>,        // [lip_x, lip_y, lip_z, q_flux]
    vel_tau: vec4<f32>,      // [vx, vy, vz, impact_tau]
    outward_meta: vec4<f32>, // [out_x, out_z, seg_width_m, crest_depth_m]
};

@group(0) @binding(0) var<uniform> u: WaterfallUniforms;
@group(0) @binding(1) var<storage, read> lips: array<GpuLipSegment>;

struct StreakVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_dims: vec4<f32>,  // [along_px, perp_px, half_seg_px, radius_px]
    @location(1) premul_rgba: vec4<f32>, // [premul_r, premul_g, premul_b, base_alpha]
};

const PI: f32 = 3.14159265359;
const TAU_2PI: f32 = 6.28318530718;
const GRAVITY_Y: f32 = -9.81;

fn pcg_hash(x_in: u32) -> u32 {
    let x = x_in * 747796405u + 2891336453u;
    let word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_bits(h: u32, shift: u32) -> f32 {
    return f32((h >> shift) & 0x3FFu) * 0.0009775171;
}

fn safe_norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-8) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn fast_neg_exp(x: f32) -> f32 {
    return 1.0 / (1.0 + x + 0.5 * x * x);
}

fn hg_fwd(cos_theta: f32) -> f32 {
    // Schlick approximation to Henyey-Greenstein (g = +0.85) with zero sqrt.
    let denom = max(1.0 - 0.85 * cos_theta, 0.08);
    return 0.0220827 / (denom * denom);
}

@vertex
fn vs_streak(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> StreakVertexOut {
    var vout: StreakVertexOut;
    vout.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vout.local_dims = vec4<f32>(0.0, 0.0, 1.0, 0.6);
    vout.premul_rgba = vec4<f32>(0.0);

    let lip_count = min(u.counts.x, arrayLength(&lips));
    if (lip_count == 0u || iid >= u.counts.y) {
        return vout;
    }

    // 4 fast hashes provide 12 independent [0, 1] random numbers via 10-bit slices.
    let h0 = pcg_hash(iid + 1u);
    let h1 = pcg_hash(h0 ^ 0x9E3779B9u);
    let h2 = pcg_hash(h1 ^ 0x85EBCA6Bu);
    let h3 = pcg_hash(h2 ^ 0xC2B2AE35u);

    // O(1) flux-weighted + uniform-coverage segment selection across active GpuLipSegments (branchless).
    let seg_a = iid % lip_count;
    let seg_b = h0 % lip_count;
    let seg_c = h1 % lip_count;
    let pick_weighted = select(seg_b, seg_c, lips[seg_c].pos_q.w > lips[seg_b].pos_q.w);
    let seg_idx = select(seg_a, pick_weighted, rand_bits(h0, 20u) >= 0.30);
    let seg = lips[seg_idx];

    let p_lip = seg.pos_q.xyz;
    let q_flux = max(seg.pos_q.w, 0.02);
    let v0_lip = seg.vel_tau.xyz;
    let impact_tau = max(seg.vel_tau.w, 0.08);
    let out_xz_raw = seg.outward_meta.xy;
    let out_len2 = dot(out_xz_raw, out_xz_raw);
    let out_xz = select(
        vec2<f32>(0.0, 1.0),
        out_xz_raw * inverseSqrt(out_len2),
        out_len2 > 1e-6,
    );
    let out_3d = vec3<f32>(out_xz.x, 0.0, out_xz.y);
    let tangent = vec3<f32>(out_xz.y, 0.0, -out_xz.x);
    let seg_width = max(seg.outward_meta.z, 0.08);
    let crest_depth = clamp(seg.outward_meta.w, 0.04, 0.45);

    let r_lat = rand_bits(h1, 0u);
    let r_dep = rand_bits(h1, 10u);
    let r_spd = rand_bits(h1, 20u);
    let r_vx = rand_bits(h2, 0u);
    let r_vy = rand_bits(h2, 10u);
    let r_vz = rand_bits(h2, 20u);
    let r_phase = rand_bits(h0, 0u);
    let r_freq = rand_bits(h0, 10u);
    let r_rate = rand_bits(h3, 0u);
    let r_core = rand_bits(h3, 10u);
    let r_seed = rand_bits(h3, 20u);

    let u_lat = (r_lat - 0.5) * seg_width;
    let u_depth = (r_dep - 0.5) * crest_depth;
    let p_spawn = p_lip + tangent * u_lat + out_3d * (u_depth * 0.65) + vec3<f32>(0.0, u_depth * 0.35, 0.0);

    // Velocity jitter: +/-18% speed and +/-0.8 m/s spread.
    let speed_jit = 0.82 + 0.36 * r_spd;
    let spread = (vec3<f32>(r_vx, r_vy, r_vz) - vec3<f32>(0.5)) * 1.6;
    let v0 = v0_lip * speed_jit + spread;

    // Pulsing 1.0-2.4 Hz Rayleigh-Taylor "water bomb" cluster modulation + birth phase.
    let time_s = u.camera_time.w;
    let cluster_freq = 1.0 + 1.4 * r_freq;
    let cluster_id = floor(r_lat * 5.0) + f32(seg_idx) * 3.17;
    let bounce_window_s = 0.45;
    let life_s = clamp(impact_tau + bounce_window_s, 0.50, 2.35);
    let cycle_rate = (1.0 / life_s) * (0.90 + 0.22 * r_rate);
    let pulse_wave = sin(time_s * cluster_freq * TAU_2PI + cluster_id + r_phase * 2.5);
    let cycle_pos = fract(time_s * cycle_rate + r_phase + 0.11 * pulse_wave);
    let tau = cycle_pos * life_s;

    let g_vec = vec3<f32>(0.0, GRAVITY_Y, 0.0);
    var p = vec3<f32>(0.0);
    var v = vec3<f32>(0.0);
    var life_fade = 1.0;
    var is_collision = 0.0;

    if (tau <= impact_tau) {
        p = p_spawn + v0 * tau + 0.5 * g_vec * tau * tau;
        v = v0 + g_vec * tau;
        let impact_prox = smoothstep(impact_tau - 0.22, impact_tau, tau);
        let pool_prox = 1.0 - smoothstep(u.sun_water.w + 0.4, u.sun_water.w + 4.8, p.y);
        is_collision = clamp(max(impact_prox, pool_prox), 0.0, 1.0);
        // Keep open free-fall transparent so the poured-glass nappe lens shines through;
        // retain silky shimmering free-fall water filaments (~52%) while unleashing 100% frothy spray at collisions!
        if (is_collision < 0.05 && r_core < 0.48) {
            return vout;
        }
        life_fade = smoothstep(0.0, 0.08, tau) * (0.85 + 0.15 * clamp(q_flux * 0.4, 0.0, 1.0));
    } else {
        is_collision = 1.0;
        let p_hit = p_spawn + v0 * impact_tau + 0.5 * g_vec * impact_tau * impact_tau;
        let v_hit = v0 + g_vec * impact_tau;
        let dt_b = tau - impact_tau;
        let impact_spd = length(v_hit);

        if (p_hit.y > u.sun_water.w + 0.05) {
            let out_kick = (2.1 + 0.28 * impact_spd) * (0.55 + 0.75 * r_vx);
            let up_kick = (1.5 + 0.18 * impact_spd) * (0.35 + 0.90 * r_vy);
            let tan_kick = (r_vz - 0.5) * (3.2 + 0.34 * impact_spd);
            let v_bounce = out_3d * out_kick + vec3<f32>(0.0, up_kick, 0.0) + tangent * tan_kick;
            p = p_hit + v_bounce * (dt_b * fast_neg_exp(1.15 * dt_b)) + 0.5 * g_vec * dt_b * dt_b;
            v = v_bounce * fast_neg_exp(1.75 * dt_b) + g_vec * dt_b;
            life_fade = 1.0 - smoothstep(0.14, bounce_window_s, dt_b);
        } else {
            let crown_r = (1.4 + 0.20 * impact_spd) * (0.4 + 0.8 * r_vx);
            let ang = r_vz * TAU_2PI;
            let v_bounce = vec3<f32>(cos(ang) * crown_r, 1.4 + 2.4 * r_vy, sin(ang) * crown_r);
            p = vec3<f32>(p_hit.x, u.sun_water.w + 0.02, p_hit.z)
                + v_bounce * (dt_b * fast_neg_exp(1.6 * dt_b)) + 0.5 * g_vec * dt_b * dt_b;
            v = v_bounce * fast_neg_exp(2.0 * dt_b) + g_vec * dt_b;
            life_fade = (1.0 - smoothstep(0.08, 0.34, dt_b)) * 0.85;
        }
    }

    if (life_fade <= 0.015) {
        return vout;
    }

    let clip0 = u.view_proj * vec4<f32>(p, 1.0);
    if (clip0.w <= 0.05) {
        return vout;
    }
    let ndc0 = clip0.xyz / clip0.w;
    if (ndc0.z < 0.0 || ndc0.z > 1.0 || abs(ndc0.x) > 1.02 || abs(ndc0.y) > 1.02) {
        return vout;
    }

    let shutter_dt = u.sim_params.z * (0.24 + 0.52 * r_seed);
    let clip1 = clip0 + u.view_proj * vec4<f32>(v * shutter_dt, 0.0);
    if (clip1.w <= 0.05) {
        return vout;
    }
    let ndc1 = clip1.xyz / clip1.w;

    let vp = u.viewport.xy;
    let scr0 = vec2<f32>((ndc0.x * 0.5 + 0.5) * vp.x, (0.5 - ndc0.y * 0.5) * vp.y);
    let scr1 = vec2<f32>((ndc1.x * 0.5 + 0.5) * vp.x, (0.5 - ndc1.y * 0.5) * vp.y);
    let delta_px = scr1 - scr0;
    let raw_len = length(delta_px);
    let dir_px = select(vec2<f32>(0.0, 1.0), delta_px / max(raw_len, 1e-4), raw_len > 1e-4);
    let perp_px = vec2<f32>(-dir_px.y, dir_px.x);

    // Perspective sub-pixel softening (Claude's fluid_fall_nappe insight): distant droplets dim smoothly
    // instead of staying razor-sharp 2px pins; tumbling droplets vary in dash length (never uniform rain!).
    let len_px = clamp(raw_len, u.streak_clamp.x * 0.85, u.streak_clamp.y * 0.85);
    let w_t = r_core * r_core;
    let world_diam_m = mix(0.018, 0.055, w_t) * mix(0.85, 1.25, is_collision);
    let proj_w_px = (world_diam_m * vp.y * 0.72) / max(clip0.w, 0.25);
    let width_px = clamp(proj_w_px, u.streak_clamp.z, u.streak_clamp.w * 1.15);
    let sub_pixel_fade = clamp(proj_w_px / max(u.streak_clamp.z, 0.8), 0.22, 1.0);
    let radius_px = 0.5 * width_px;
    let half_seg = 0.5 * len_px;
    let aa_pad = 0.95;

    var quad_corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let qc = quad_corners[vid & 3u];
    let local_px = vec2<f32>(qc.x * (half_seg + radius_px + aa_pad), qc.y * (radius_px + aa_pad));
    let scr_mid = 0.5 * (scr0 + scr1);
    let scr_pos = scr_mid + dir_px * local_px.x + perp_px * local_px.y;

    let out_ndc_x = scr_pos.x * u.viewport.z * 2.0 - 1.0;
    let out_ndc_y = 1.0 - scr_pos.y * u.viewport.w * 2.0;
    let out_ndc_z = clamp(mix(ndc0.z, ndc1.z, clamp(qc.x * 0.5 + 0.5, 0.0, 1.0)), 0.0, 1.0);
    let out_w = mix(clip0.w, clip1.w, 0.5);

    // Dual-lobe Mie scattering (HG g = +0.85 silver backlit rim + smooth backscatter).
    let view_ray = safe_norm3(p - u.camera_time.xyz, vec3<f32>(0.0, 0.0, -1.0));
    let sun_dir = u.sun_water.xyz;
    let cos_theta = clamp(dot(sun_dir, view_ray), -1.0, 1.0);
    let mie_fwd = hg_fwd(cos_theta);
    let mie_back = 0.06 + 0.08 * (1.0 - cos_theta);
    let mie_lobe = min(mie_fwd * 0.55 + mie_back * 1.45, 3.2);

    let sky_ambient = mix(u.sky_horizon_near.xyz, u.sky_zenith_refract.xyz, 0.45) * 0.42;
    let watery_core_rgb = (u.sun_fresnel.xyz * mie_lobe + sky_ambient) * vec3<f32>(0.88, 0.95, 1.0);

    // Animated per-droplet tumbling GGX diamond sun glint (flashes 2.5-4.5 HDR on subset).
    let half_vec = (sun_dir - view_ray) * inverseSqrt(max(2.0 - 2.0 * cos_theta, 1e-4));
    let phi = r_seed * TAU_2PI + time_s * (6.5 + 11.0 * r_core);
    let n_rand = vec3<f32>(cos(phi) * 0.78, 0.625, sin(phi) * 0.78);
    let n_facet = safe_norm3(mix(n_rand, half_vec, 0.24), half_vec);
    let ndh = clamp(dot(n_facet, half_vec), 0.0, 1.0);

    let a2 = 0.007225; // 0.085^2
    let d_denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggx_raw = a2 / max(PI * d_denom * d_denom, 1e-5);
    let glint_gate = smoothstep(0.955, 0.996, ndh);
    let glint_hdr = clamp(ggx_raw * 0.095 * glint_gate * u.sim_params.w, 0.0, 4.5) * u.sun_fresnel.xyz;

    let freefall_alpha = mix(0.075, 0.24, r_core);
    let collision_alpha = mix(0.28, 0.72, r_core);
    let alpha_base = mix(freefall_alpha, collision_alpha, is_collision) * life_fade * sub_pixel_fade;
    let exp_scale = u.sim_params.x;
    let glint_boost = mix(1.30, 0.95, is_collision) * sub_pixel_fade;
    let premul_rgb = (watery_core_rgb * alpha_base + glint_hdr * glint_boost * life_fade) * exp_scale;

    vout.clip_pos = vec4<f32>(out_ndc_x * out_w, out_ndc_y * out_w, out_ndc_z * out_w, out_w);
    vout.local_dims = vec4<f32>(local_px.x, local_px.y, half_seg, radius_px);
    vout.premul_rgba = vec4<f32>(premul_rgb, alpha_base * 0.72);
    return vout;
}

@fragment
fn fs_streak(fin: StreakVertexOut) -> @location(0) vec4<f32> {
    let q_along = abs(fin.local_dims.x) - fin.local_dims.z;
    let sdf = length(vec2<f32>(max(q_along, 0.0), fin.local_dims.y)) - fin.local_dims.w;
    // Silky motion-blurred droplet feathering + bright head fading smoothly into soft tail (no sharp rain pins).
    let radial_soft = 1.0 - smoothstep(-0.65, 0.95, sdf);
    let along_signed = clamp(fin.local_dims.x / max(fin.local_dims.z + fin.local_dims.w + 0.95, 1.0), -1.0, 1.0);
    let head_to_tail = mix(0.28, 1.0, smoothstep(-1.0, 0.55, along_signed)) * (1.0 - smoothstep(0.65, 1.0, along_signed));
    let aa = radial_soft * radial_soft * head_to_tail;
    if (aa <= 0.002) {
        discard;
    }
    return fin.premul_rgba * aa;
}
"#;

// ============================================================================
// 4. Hardware `wgpu 30` Host Renderer (`FluidWaterfallStreaksGpu`)
// ============================================================================

/// Hardware `wgpu 30` detached analytic glassy nappe & stateless `262k` micro-droplet streak renderer.
#[derive(Debug)]
pub struct FluidWaterfallStreaksGpu {
    config: FluidWaterfallStreaksConfig,
    nappe_uniform_buf: wgpu::Buffer,
    streaks_uniform_buf: wgpu::Buffer,
    nappe_index_buf: wgpu::Buffer,
    quad_index_buf: wgpu::Buffer,
    lip_buffer: wgpu::Buffer,
    lip_capacity: u32,
    uploaded_lip_count: u32,

    nappe_bgl: wgpu::BindGroupLayout,
    streaks_bgl: wgpu::BindGroupLayout,
    streaks_internal_bg: wgpu::BindGroup,
    nappe_pipeline: wgpu::RenderPipeline,
    streaks_pipeline: wgpu::RenderPipeline,
    linear_sampler: wgpu::Sampler,
}

impl FluidWaterfallStreaksGpu {
    /// Compile both nappe and streak pipelines and allocate the internal `GpuLipSegment` storage buffer.
    pub fn new(
        device: &wgpu::Device,
        config: FluidWaterfallStreaksConfig,
    ) -> Result<Self, RenderHardwareError> {
        let mut config = config;
        config.droplet_count = config.droplet_count.clamp(1, MAX_DROPLET_COUNT);
        config.max_lip_segments = config.max_lip_segments.max(1);
        config.max_fall_tau_s = config.max_fall_tau_s.clamp(0.1, 3.0);
        config.shutter_dt_s = config.shutter_dt_s.max(1e-4);
        config.min_streak_len_px = config.min_streak_len_px.max(0.5);
        config.max_streak_len_px = config.max_streak_len_px.max(config.min_streak_len_px);
        config.min_streak_width_px = config.min_streak_width_px.max(0.5);
        config.max_streak_width_px = config.max_streak_width_px.max(config.min_streak_width_px);

        let nappe_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_waterfall_nappe_uniforms"),
            contents: bytemuck::bytes_of(&GpuWaterfallStreaksUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let streaks_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_waterfall_streaks_uniforms"),
            contents: bytemuck::bytes_of(&GpuWaterfallStreaksUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let mut nappe_indices = Vec::with_capacity(NAPPE_VERTEX_COUNT as usize);
        let u_verts = NAPPE_U_SEGMENTS + 1;
        for iv in 0..NAPPE_V_SEGMENTS {
            for iu in 0..NAPPE_U_SEGMENTS {
                let i0 = (iv * u_verts + iu) as u16;
                let i1 = i0 + 1;
                let i2 = i0 + u_verts as u16 + 1;
                let i3 = i0 + u_verts as u16;
                nappe_indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
            }
        }
        let nappe_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_waterfall_nappe_grid_idx"),
            contents: bytemuck::cast_slice(&nappe_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let quad_index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_waterfall_streaks_quad_idx"),
            contents: bytemuck::cast_slice(&quad_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let lip_capacity = config.max_lip_segments;
        let lip_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_waterfall_lip_segments_buf"),
            size: u64::from(lip_capacity) * std::mem::size_of::<GpuLipSegment>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let nappe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_waterfall_nappe_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_WATERFALL_NAPPE_WGSL.into()),
        });
        let streaks_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_waterfall_streaks_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_WATERFALL_STREAKS_WGSL.into()),
        });

        // Nappe BGL: uniform + GpuLipSegment storage + scene color + scene depth + linear sampler
        let nappe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_waterfall_nappe_bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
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
        let nappe_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_waterfall_nappe_pl"),
            bind_group_layouts: &[Some(&nappe_bgl)],
            immediate_size: 0,
        });
        let nappe_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_waterfall_nappe_pipeline"),
            layout: Some(&nappe_pl),
            vertex: wgpu::VertexState {
                module: &nappe_shader,
                entry_point: Some("vs_nappe"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &nappe_shader,
                entry_point: Some("fs_nappe"),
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Streaks BGL: uniform + GpuLipSegment storage
        let streaks_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_waterfall_streaks_bgl"),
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
            ],
        });
        let streaks_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_waterfall_streaks_pl"),
            bind_group_layouts: &[Some(&streaks_bgl)],
            immediate_size: 0,
        });
        let streaks_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fluid_waterfall_streaks_pipeline"),
            layout: Some(&streaks_pl),
            vertex: wgpu::VertexState {
                module: &streaks_shader,
                entry_point: Some("vs_streak"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &streaks_shader,
                entry_point: Some("fs_streak"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.color_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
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
                format: config.depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let streaks_internal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_waterfall_streaks_internal_bg"),
            layout: &streaks_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: streaks_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lip_buffer.as_entire_binding(),
                },
            ],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_waterfall_streaks_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        Ok(Self {
            config,
            nappe_uniform_buf,
            streaks_uniform_buf,
            nappe_index_buf,
            quad_index_buf,
            lip_buffer,
            lip_capacity,
            uploaded_lip_count: 0,
            nappe_bgl,
            streaks_bgl,
            streaks_internal_bg,
            nappe_pipeline,
            streaks_pipeline,
            linear_sampler,
        })
    }

    /// Access immutable configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &FluidWaterfallStreaksConfig {
        &self.config
    }

    /// Access mutable configuration (applied on subsequent render calls).
    #[inline]
    pub fn config_mut(&mut self) -> &mut FluidWaterfallStreaksConfig {
        &mut self.config
    }

    /// Number of CPU-uploaded `GpuLipSegment` records currently active.
    #[inline]
    #[must_use]
    pub const fn uploaded_lip_count(&self) -> u32 {
        self.uploaded_lip_count
    }

    /// Internal storage buffer holding CPU-uploaded [`GpuLipSegment`] records.
    #[inline]
    #[must_use]
    pub fn lip_buffer(&self) -> &wgpu::Buffer {
        &self.lip_buffer
    }

    /// Upload CPU-side [`GpuLipSegment`] records into the internal GPU buffer (clamped to capacity).
    pub fn upload_lip_segments(&mut self, queue: &wgpu::Queue, segments: &[GpuLipSegment]) -> u32 {
        let count = segments.len().min(self.lip_capacity as usize);
        self.uploaded_lip_count = count as u32;
        if count > 0 {
            queue.write_buffer(&self.lip_buffer, 0, bytemuck::cast_slice(&segments[..count]));
        }
        self.uploaded_lip_count
    }

    fn build_uniforms(
        &self,
        camera: &FluidWaterfallStreaksCamera,
        lip_count: u32,
    ) -> GpuWaterfallStreaksUniforms {
        let w = camera.viewport_w.max(1) as f32;
        let h = camera.viewport_h.max(1) as f32;
        let sd = camera.sun_dir;
        let sd_len = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2])
            .sqrt()
            .max(1e-5);
        GpuWaterfallStreaksUniforms {
            view_proj: camera.view_proj,
            inv_view_proj: camera.inv_view_proj,
            camera_time: [
                camera.camera_pos[0],
                camera.camera_pos[1],
                camera.camera_pos[2],
                camera.time_s,
            ],
            sun_water: [
                sd[0] / sd_len,
                sd[1] / sd_len,
                sd[2] / sd_len,
                camera.water_level_y,
            ],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            sim_params: [
                camera.exposure.max(0.01),
                self.config.max_fall_tau_s.clamp(0.1, 3.0),
                self.config.shutter_dt_s.max(1e-4),
                self.config.sparkle_intensity.max(0.0),
            ],
            streak_clamp: [
                self.config.min_streak_len_px.max(0.5),
                self.config.max_streak_len_px.max(self.config.min_streak_len_px),
                self.config.min_streak_width_px.max(0.5),
                self.config
                    .max_streak_width_px
                    .max(self.config.min_streak_width_px),
            ],
            sun_fresnel: [
                self.config.sun_color[0],
                self.config.sun_color[1],
                self.config.sun_color[2],
                self.config.fresnel_f0.clamp(0.0, 0.99),
            ],
            sky_zenith_refract: [
                self.config.sky_zenith_color[0],
                self.config.sky_zenith_color[1],
                self.config.sky_zenith_color[2],
                self.config.refraction_strength,
            ],
            sky_horizon_near: [
                self.config.sky_horizon_color[0],
                self.config.sky_horizon_color[1],
                self.config.sky_horizon_color[2],
                camera.near_plane.max(1e-3),
            ],
            absorption_far: [
                self.config.absorption_rgb[0].max(0.0),
                self.config.absorption_rgb[1].max(0.0),
                self.config.absorption_rgb[2].max(0.0),
                camera.far_plane.max(camera.near_plane + 1.0),
            ],
            counts: [
                lip_count,
                self.config.droplet_count.clamp(1, MAX_DROPLET_COUNT),
                NAPPE_U_SEGMENTS,
                NAPPE_V_SEGMENTS,
            ],
        }
    }

    /// Sub-pass A: Render detached analytic free-fall glassy nappe ribbons onto `target_hdr_view`.
    ///
    /// Pass `external_lips = Some((buffer, count))` to read GPU-extracted `GpuLipSegment` records
    /// directly, or `None` to draw segments previously uploaded via [`Self::upload_lip_segments`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_nappe(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &FluidWaterfallStreaksCamera,
        scene_color_view: &wgpu::TextureView,
        scene_depth_view: &wgpu::TextureView,
        target_hdr_view: &wgpu::TextureView,
        external_lips: Option<(&wgpu::Buffer, u32)>,
    ) {
        let (lip_buf, lip_count) = match external_lips {
            Some((buf, count)) => (buf, count),
            None => (&self.lip_buffer, self.uploaded_lip_count),
        };
        if lip_count == 0 {
            return;
        }

        let uniforms = self.build_uniforms(camera, lip_count);
        queue.write_buffer(&self.nappe_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_waterfall_nappe_bg"),
            layout: &self.nappe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.nappe_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(scene_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fluid_waterfall_pass_a_nappe"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        rpass.set_pipeline(&self.nappe_pipeline);
        rpass.set_bind_group(0, &bind_group, &[]);
        rpass.set_index_buffer(self.nappe_index_buf.slice(..), wgpu::IndexFormat::Uint16);
        rpass.draw_indexed(0..NAPPE_VERTEX_COUNT, 0, 0..lip_count);
    }

    /// Sub-pass B: Render stateless `262,144` `1/120 s` motion-blurred sparkling micro-droplet
    /// streaks onto `target_hdr_view` with hardware `DepthCompare::Less` testing (`depth_write_enabled: false`).
    ///
    /// Pass `external_lips = Some((buffer, count))` to read GPU-extracted `GpuLipSegment` records
    /// directly, or `None` to draw segments previously uploaded via [`Self::upload_lip_segments`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_streaks(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &FluidWaterfallStreaksCamera,
        scene_depth_view: &wgpu::TextureView,
        target_hdr_view: &wgpu::TextureView,
        external_lips: Option<(&wgpu::Buffer, u32)>,
    ) {
        let (lip_buf, lip_count) = match external_lips {
            Some((buf, count)) => (buf, count),
            None => (&self.lip_buffer, self.uploaded_lip_count),
        };
        if lip_count == 0 {
            return;
        }

        let droplet_count = self.config.droplet_count.clamp(1, MAX_DROPLET_COUNT);
        let uniforms = self.build_uniforms(camera, lip_count);
        queue.write_buffer(&self.streaks_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let temp_bg = if external_lips.is_some() {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid_waterfall_streaks_bg"),
                layout: &self.streaks_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.streaks_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lip_buf.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };
        let bg = temp_bg.as_ref().unwrap_or(&self.streaks_internal_bg);

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fluid_waterfall_pass_b_streaks"),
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
                view: scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        rpass.set_pipeline(&self.streaks_pipeline);
        rpass.set_bind_group(0, bg, &[]);
        rpass.set_index_buffer(self.quad_index_buf.slice(..), wgpu::IndexFormat::Uint16);
        rpass.draw_indexed(0..6, 0, 0..droplet_count);
    }
}

// ============================================================================
// 5. Live Metal Hardware GPU Tests & 1280×720 262k Performance Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;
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
            label: Some("fluid_waterfall_streaks_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("wgpu device required")
    }

    fn make_hdr_tex(
        device: &wgpu::Device,
        label: &str,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: WATERFALL_STREAKS_HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn make_depth_tex(
        device: &wgpu::Device,
        label: &str,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: WATERFALL_STREAKS_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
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

    fn readback_rgba16f(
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
            label: Some("waterfall_streaks_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("waterfall_streaks_readback_enc"),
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

    fn build_horseshoe_lip_segments(count: usize) -> Vec<GpuLipSegment> {
        let mut segs = Vec::with_capacity(count);
        let span_m = 14.0_f32;
        for i in 0..count {
            let t = (i as f32 + 0.5) / count as f32;
            let x = (t - 0.5) * span_m;
            // Gentle horseshoe curve curving back slightly at edges.
            let z = -11.0 - (x * 0.10) * (x * 0.10) * 1.4;
            let y = 13.5 - 0.15 * (t * std::f32::consts::TAU).cos();
            let q_flux = 1.15 + 0.65 * (1.0 - (2.0 * t - 1.0).abs());
            let impact_tau = if i % 5 == 2 { 0.78 } else { 1.68 };
            let out_x = (-x * 0.04).clamp(-0.35, 0.35);
            let out_z = (1.0 - out_x * out_x).sqrt();
            segs.push(GpuLipSegment {
                pos_q: [x, y, z, q_flux],
                vel_tau: [out_x * 2.8, -0.6, out_z * 3.1, impact_tau],
                outward_meta: [out_x, out_z, span_m / count as f32, 0.36],
            });
        }
        segs
    }

    fn look_at_rh_mat4(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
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

    fn waterfall_test_camera(w: u32, h: u32, time_s: f32) -> FluidWaterfallStreaksCamera {
        let eye = Vec3::new(0.0, 6.8, 5.5);
        let target = Vec3::new(0.0, 6.2, -9.5);
        let view = look_at_rh_mat4(eye, target, Vec3::Y);
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), w as f32 / h as f32, 0.2, 200.0);
        let mut cam = FluidWaterfallStreaksCamera::from_view_proj(
            view,
            proj,
            eye.to_array(),
            [0.35, 0.68, -0.64], // Slightly backlit sun for crushed-diamond + Mie rim glow
            w,
            h,
            time_s,
            0.0,
        );
        cam.near_plane = 0.2;
        cam.far_plane = 200.0;
        cam
    }

    #[test]
    fn waterfall_streaks_pipeline_compiles_and_validates() {
        let (device, queue) = create_test_device();
        let mut renderer = FluidWaterfallStreaksGpu::new(
            &device,
            FluidWaterfallStreaksConfig {
                droplet_count: 999_999, // clamps cleanly to MAX_DROPLET_COUNT
                ..Default::default()
            },
        )
        .expect("compile FluidWaterfallStreaksGpu pipelines on Metal");
        assert_eq!(renderer.config().droplet_count, MAX_DROPLET_COUNT);
        assert_eq!(renderer.uploaded_lip_count(), 0);

        let lips = build_horseshoe_lip_segments(16);
        let uploaded = renderer.upload_lip_segments(&queue, &lips);
        assert_eq!(uploaded, 16);
        assert_eq!(renderer.uploaded_lip_count(), 16);
        let _ = renderer.lip_buffer();
        renderer.config_mut().sparkle_intensity = 1.25;
    }

    #[test]
    fn waterfall_nappe_and_262k_streaks_1280x720_hdr_and_metal_timing() {
        let (device, queue) = create_test_device();
        let (w, h) = (1280u32, 720u32);
        let mut renderer =
            FluidWaterfallStreaksGpu::new(&device, FluidWaterfallStreaksConfig::default())
                .expect("init 1280x720 FluidWaterfallStreaksGpu");

        let lips = build_horseshoe_lip_segments(64);
        let lip_count = renderer.upload_lip_segments(&queue, &lips);
        assert_eq!(lip_count, 64);

        let (_scene_tex, scene_view) = make_hdr_tex(&device, "wf_scene_color", w, h);
        let (target_tex, target_view) = make_hdr_tex(&device, "wf_target_hdr", w, h);
        let (_depth_tex, depth_view) = make_depth_tex(&device, "wf_scene_depth", w, h);
        let cam = waterfall_test_camera(w, h, 1.35);

        // Clear scene color to dark wet basalt cliff rock (0.04, 0.04, 0.05) and depth = 1.0.
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c1 = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear_wf_scene"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &scene_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.04,
                                b: 0.05,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
            }
            {
                let _c2 = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear_wf_target"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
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
                    ..Default::default()
                });
            }
            renderer.render_nappe(
                &device,
                &queue,
                &mut enc,
                &cam,
                &scene_view,
                &depth_view,
                &target_view,
                None,
            );
            renderer.render_streaks(
                &device,
                &queue,
                &mut enc,
                &cam,
                &depth_view,
                &target_view,
                None,
            );
            queue.submit([enc.finish()]);
        }

        let pixels = readback_rgba16f(&device, &queue, &target_tex, w, h);
        let mut lum_vals = Vec::with_capacity(pixels.len());
        let mut non_zero = 0usize;
        let mut sparkle_peaks = 0usize;
        for px in &pixels {
            for &c in px {
                assert!(c.is_finite(), "non-finite HDR pixel in waterfall render: {px:?}");
            }
            let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            if lum > 0.005 {
                non_zero += 1;
                lum_vals.push(lum);
                if lum > 1.2 {
                    sparkle_peaks += 1;
                }
            }
        }
        lum_vals.sort_by(|a, b| a.total_cmp(b));
        assert!(
            non_zero > 20_000,
            "expected large luminous waterfall coverage, got {non_zero} px"
        );
        let p10 = lum_vals[lum_vals.len() / 10];
        let p95 = lum_vals[(lum_vals.len() * 95) / 100];
        let max_lum = *lum_vals.last().unwrap();
        eprintln!(
            "[WATERFALL HDR] active_px={non_zero} p10={p10:.4} p95={p95:.4} max={max_lum:.4} sparkles(>1.2)={sparkle_peaks}"
        );
        assert!(p95 > p10 * 1.5, "expected crisp dynamic range: p10={p10}, p95={p95}");
        assert!(max_lum > 1.2, "expected crushed-diamond HDR sparkle highlights, max={max_lum}");

        // Metal GPU timing benchmark: 64 detached nappe ribbons + 262,144 stateless streaks at 1280x720 (< 2.0 ms).
        for i in 0..10u32 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let c = waterfall_test_camera(w, h, 1.0 + i as f32 * 0.016);
            renderer.render_nappe(&device, &queue, &mut enc, &c, &scene_view, &depth_view, &target_view, None);
            renderer.render_streaks(&device, &queue, &mut enc, &c, &depth_view, &target_view, None);
            queue.submit([enc.finish()]);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let frames = 24u32;
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wf_262k_bench_batch"),
        });
        for i in 0..frames {
            let c = waterfall_test_camera(w, h, 2.0 + i as f32 * 0.016);
            renderer.render_nappe(&device, &queue, &mut enc, &c, &scene_view, &depth_view, &target_view, None);
            renderer.render_streaks(&device, &queue, &mut enc, &c, &depth_view, &target_view, None);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
        eprintln!(
            "[PERF] FluidWaterfallStreaksGpu 1280×720 (64 nappe ribbons + 262,144 stateless streaks): {ms_per_frame:.3} ms/frame"
        );
        // Gate: < 2.0 ms target on idle Apple Silicon Metal (allow headroom < 4.0 ms under parallel GPU load).
        assert!(
            ms_per_frame < 4.0,
            "FluidWaterfallStreaksGpu 1280x720 exceeded 4.0 ms ceiling (< 2.0 ms idle target): {ms_per_frame:.3} ms/frame"
        );
    }

    #[test]
    fn waterfall_external_buffer_nappe_porosity_and_depth_occlusion() {
        let (device, queue) = create_test_device();
        let (w, h) = (320u32, 180u32);
        let renderer = FluidWaterfallStreaksGpu::new(
            &device,
            FluidWaterfallStreaksConfig {
                droplet_count: 16_384,
                ..Default::default()
            },
        )
        .expect("init occlusion test renderer");

        let lips = build_horseshoe_lip_segments(16);
        let ext_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_lip_buf"),
            contents: bytemuck::cast_slice(&lips),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let (_scene_tex, scene_view) = make_hdr_tex(&device, "occ_scene", w, h);
        let (target_tex, target_view) = make_hdr_tex(&device, "occ_target", w, h);
        let (_depth_tex, depth_view) = make_depth_tex(&device, "occ_depth", w, h);
        let cam = waterfall_test_camera(w, h, 0.75);

        // 1. Render nappe alone with clear depth = 1.0 and verify Zone 2 porous air gaps exist.
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c1 = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("occ_clear_scene"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &scene_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.25,
                                g: 0.12,
                                b: 0.08,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
            }
            {
                let _c2 = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("occ_clear_target"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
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
                    ..Default::default()
                });
            }
            renderer.render_nappe(
                &device,
                &queue,
                &mut enc,
                &cam,
                &scene_view,
                &depth_view,
                &target_view,
                Some((&ext_buf, lips.len() as u32)),
            );
            queue.submit([enc.finish()]);
        }
        let nappe_pixels = readback_rgba16f(&device, &queue, &target_tex, w, h);
        let mut min_x = usize::MAX;
        let mut max_x = 0usize;
        let mut min_y = usize::MAX;
        let mut max_y = 0usize;
        let mut nappe_lit = 0usize;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let px = nappe_pixels[y * w as usize + x];
                if px[3] > 0.02 {
                    nappe_lit += 1;
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        assert!(nappe_lit > 500, "nappe ribbons should cover waterfall zone: {nappe_lit}");

        // Verify Zone 2 mid-fall curtain actually carves open porous air gaps (not a solid opaque slab).
        let mid_y0 = min_y + (max_y - min_y) / 3;
        let mid_y1 = min_y + ((max_y - min_y) * 3) / 4;
        let mid_x0 = min_x + (max_x - min_x) / 6;
        let mid_x1 = max_x - (max_x - min_x) / 6;
        let mut zone2_total = 0usize;
        let mut zone2_holes = 0usize;
        for y in mid_y0..mid_y1 {
            for x in mid_x0..mid_x1 {
                zone2_total += 1;
                if nappe_pixels[y * w as usize + x][3] <= 0.005 {
                    zone2_holes += 1;
                }
            }
        }
        let hole_frac = zone2_holes as f32 / zone2_total.max(1) as f32;
        eprintln!("[NAPPE ZONE2 POROSITY] total={zone2_total} holes={zone2_holes} ({:.1}%)", hole_frac * 100.0);
        assert!(
            zone2_holes > 20 && hole_frac > 0.05 && hole_frac < 0.85,
            "expected porous open air gaps in Zone 2 mid-fall curtain: holes={zone2_holes}/{zone2_total} ({hole_frac:.3})"
        );

        // 2. Occlude everything with foreground boulder depth = 0.05: both nappe and streaks must clip to 0!
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("occ_clear_near_depth"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.05),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            renderer.render_nappe(
                &device,
                &queue,
                &mut enc,
                &cam,
                &scene_view,
                &depth_view,
                &target_view,
                Some((&ext_buf, lips.len() as u32)),
            );
            renderer.render_streaks(
                &device,
                &queue,
                &mut enc,
                &cam,
                &depth_view,
                &target_view,
                Some((&ext_buf, lips.len() as u32)),
            );
            queue.submit([enc.finish()]);
        }
        let occluded = readback_rgba16f(&device, &queue, &target_tex, w, h);
        let leaked = occluded
            .iter()
            .filter(|px| px[0] > 1e-4 || px[1] > 1e-4 || px[2] > 1e-4 || px[3] > 1e-4)
            .count();
        assert_eq!(leaked, 0, "foreground depth=0.05 must completely occlude nappe & streaks");
    }
}
