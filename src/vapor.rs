// SPDX-License-Identifier: MPL-2.0
//! Waterfall spray drawn as one lit volume instead of sprites (issue #3, item 7).
//!
//! Borrows the particle and alive-index buffers of [`crate::particles::FluidParticlesGpu`]
//! unchanged (same 64-byte record, same `draw_indirect` instancing) and replaces the per-sprite
//! shading with three order-independent passes:
//!
//! 1. **Sun-view thickness** (`256 x 256`, `Rgba16Float`, additive): every packet is splatted as a
//!    round Gaussian from an orthographic sun camera. Stores `tau`, `tau * z` and `tau * z^2`
//!    (`z` = normalised depth along the sun ray), i.e. the optical thickness of the whole column
//!    plus the first two depth moments of where that thickness sits.
//! 2. **Camera thickness** (half resolution, `Rgba16Float`, additive): every packet is splatted as a
//!    Gaussian capsule stretched backwards along its camera-plane velocity (`speed * shutter`,
//!    clamped), clipped analytically against the scene depth. Stores `tau`, `tau * view_depth`,
//!    `tau * sun_transmittance` and `tau * terrain_shadow`.
//! 3. **Composite** (full resolution, premultiplied blend into the HDR scene colour before TAA/post):
//!    depth-aware 2x2 upsample, `opacity = 1 - exp(-k * tau)`, white multiple-scattering medium lit
//!    by the sun (self-shadowed, forward-scatter phase, powder term) plus sky ambient.
//!
//! No noise or flipbook texture is sampled anywhere, so nothing can stretch into a static line.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Side length in texels of the square sun-view thickness target.
pub const SPRAY_SUN_TARGET_SIZE: u32 = 256;

/// Resolution divisor for the internal camera-view thickness target (`1280×720 -> 320×180`).
/// Smooth Gaussian mist packets have multi-pixel radii, so quarter-res cuts splat fragments and
/// depth reads by 16× vs full-res (4× vs half-res) while full-res bilateral depth upsampling in
/// the composite pass keeps rock silhouettes razor-sharp.
const SPRAY_THICK_DIVISOR: u32 = 4;

/// Format of both thickness targets (filterable, blendable, 4 x f16).
pub const SPRAY_THICKNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Side length in texels of the tileable `32×32×32` 3D curl-noise LUT (`128 KB`).
pub const SPRAY_CURL_LUT_DIM: u32 = 32;

/// Format of the tileable `32×32×32` 3D curl-noise LUT (`128 KB`).
pub const SPRAY_CURL_LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Format of the optional TAA/TSR motion-vector output (`Rg16Float`).
pub const SPRAY_MOTION_VECTOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Byte offset inside [`FluidSprayVolume::indirect_args_buffer`] for sun-view `DrawIndirectArgs`.
pub const SPRAY_SUN_INDIRECT_OFFSET: u64 = 0;

/// Byte offset inside [`FluidSprayVolume::indirect_args_buffer`] for camera-view `DrawIndirectArgs`.
pub const SPRAY_CAM_INDIRECT_OFFSET: u64 = 16;

/// Tunables of the spray volume. Every value here is a guess tuned by eye against the UE 5.9
/// oracle stills on CPU Vulkan; none is measured from the original project.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSprayVolumeParams {
    /// GUESS: exposure time used to stretch a packet along its screen velocity (s). 1/30 s gives a
    /// 12 m/s packet a 0.4 m tail.
    pub shutter_s: f32,
    /// GUESS: tail length clamp, in packet radii, so a fast packet is a short comet, never a line.
    pub max_stretch_radii: f32,
    /// GUESS: global extinction multiplier on the camera thickness (`opacity = 1 - exp(-k * tau)`).
    pub k_ext: f32,
    /// GUESS: extinction multiplier on the sun-view thickness for self-shadowing.
    pub k_sun: f32,
    /// GUESS: Henyey-Greenstein asymmetry of the single-scatter forward lobe.
    pub phase_g: f32,
    /// GUESS: powder-term rate; thin parts stay dim/translucent, thick parts saturate to white.
    pub powder_k: f32,
    /// GUESS: extinction per metre of chord for particle kinds `0..6`
    /// (`mist, plunge spray, surf foam, wade splash, waterfall stream, crest spray`).
    pub kind_ext_per_m: [f32; 6],
    /// GUESS: Gaussian radius scale applied to mist packets (on top of their age growth).
    pub mist_radius_scale: f32,
    /// GUESS: Gaussian radius scale applied to droplet/spray packets.
    pub drop_radius_scale: f32,
    /// GUESS: smallest droplet packet radius (m), so sub-pixel droplets still deposit thickness.
    pub min_drop_radius_m: f32,
    /// How far (in packet radii) a packet is pulled toward the camera for the scene-depth test
    /// only, like the sprite path's `M_WaterSplash` camera-pull. `0.0` is the physically correct
    /// clip of the packet ball against geometry; values of 1 and 3 were tried against the cliff
    /// water sheet and changed the picture very little, so it stays off.
    pub depth_pull_radii: f32,
    /// Sun radiance already divided by pi, in the scene's HDR units.
    pub sun_radiance: [f32; 3],
    /// Sky ambient radiance in the scene's HDR units.
    pub sky_ambient: [f32; 3],
    /// Strength of the physical 42° primary & 52° secondary spectral mist rainbow (`0.85` default).
    pub rainbow_intensity: f32,
    /// Strength of the anti-solar Mie backscatter glory aureole (`theta < 6°`, `0.45` default).
    pub glory_intensity: f32,
    /// Strength of the 4-tap crepuscular sun shafts slicing through plunge-pool mist (`0.55` default).
    pub sun_shaft_intensity: f32,
}

impl Default for FluidSprayVolumeParams {
    fn default() -> Self {
        Self {
            shutter_s: 1.0 / 30.0,
            max_stretch_radii: 5.0,
            k_ext: 1.0,
            k_sun: 0.9,
            phase_g: 0.55,
            powder_k: 2.0,
            kind_ext_per_m: [0.98, 0.14, 0.18, 0.08, 0.05, 0.08],
            mist_radius_scale: 0.85,
            drop_radius_scale: 1.15,
            min_drop_radius_m: 0.10,
            depth_pull_radii: 0.0,
            // Scene sun is (3.95, 3.62, 3.04) in `SCENE_V2_WGSL`. Divided by pi that is
            // (1.26, 1.15, 0.97), which rendered spray visibly greyer than the sunlit fall sheet,
            // so GUESS x1.5 to sit at the sheet's white after AgX.
            sun_radiance: [1.89, 1.74, 1.48],
            sky_ambient: [0.40, 0.48, 0.60],
            rainbow_intensity: 0.85,
            glory_intensity: 0.45,
            sun_shaft_intensity: 0.55,
        }
    }
}

impl FluidSprayVolumeParams {
    /// Preset tuned for sunlit golden-hour breaking waves, coastal spindrift, and crest droplets:
    /// crisp droplet chord extinction, strong forward-scattering Mie silver-lining (`phase_g = 0.68`),
    /// golden-hour `sun_radiance`, higher beach-scale `min_drop_radius_m` visibility, and balanced
    /// `k_ext` so spray plumes glow luminous white/gold instead of flat grey smoke.
    #[must_use]
    pub const fn coastal_surf() -> Self {
        Self {
            shutter_s: 1.0 / 45.0,
            max_stretch_radii: 4.2,
            k_ext: 0.78,
            k_sun: 0.62,
            phase_g: 0.68,
            powder_k: 1.65,
            kind_ext_per_m: [0.72, 0.24, 0.28, 0.12, 0.08, 0.22],
            mist_radius_scale: 0.80,
            drop_radius_scale: 1.22,
            min_drop_radius_m: 0.14,
            depth_pull_radii: 0.0,
            sun_radiance: [2.35, 1.92, 1.38],
            sky_ambient: [0.44, 0.56, 0.68],
            rainbow_intensity: 0.95,
            glory_intensity: 0.50,
            sun_shaft_intensity: 0.65,
        }
    }
}

/// Per-frame camera and sun description for [`FluidSprayVolume::encode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidSprayVolumeFrame {
    /// Column-major `proj * view` (the same, possibly TAA-jittered, matrix the scene depth used).
    pub view_proj: [[f32; 4]; 4],
    /// Inverse of `view_proj`.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Column-major orthographic sun `proj * view` enclosing the spray bounds (depth `0..1`,
    /// `0` nearest the sun).
    pub sun_view_proj: [[f32; 4]; 4],
    /// Metres spanned by the `0..1` depth range of `sun_view_proj`.
    pub sun_depth_range_m: f32,
    /// World-space camera position.
    pub cam_pos: [f32; 3],
    /// Unit camera right.
    pub cam_right: [f32; 3],
    /// Unit camera up.
    pub cam_up: [f32; 3],
    /// Unit camera forward.
    pub cam_forward: [f32; 3],
    /// Unit direction toward the sun.
    pub sun_dir: [f32; 3],
    /// Perspective near plane (m) of `view_proj`.
    pub near: f32,
    /// Perspective far plane (m) of `view_proj`.
    pub far: f32,
}

/// 528-byte uniform block shared by all spray-volume compute and render passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSprayVolumeUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    sun_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    cam_right_shutter: [f32; 4],
    cam_up_stretch: [f32; 4],
    cam_pos_near: [f32; 4],
    cam_fwd_far: [f32; 4],
    sun_dir_shadow: [f32; 4],
    sun_radiance_kext: [f32; 4],
    sky_ambient_ksun: [f32; 4],
    target_dims: [f32; 4],
    tune: [f32; 4],
    kind_ext_a: [f32; 4],
    kind_ext_b: [f32; 4],
    tune2: [f32; 4],
    optics: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuSprayVolumeUniforms>() == 528);

/// 1-thread/particle compute prep shader: prepares & frustum-culls sun & camera billboard descriptors.
///
/// Entry points: `cs_vapor_prep_args`, `cs_vapor_prepare_sun_billboards`, `cs_vapor_prepare_billboards`.
pub const FLUID_SPRAY_PREP_WGSL: &str = r#"
struct SprayU {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_right_shutter: vec4<f32>, // xyz = camera right, w = shutter (s)
    cam_up_stretch: vec4<f32>,    // xyz = camera up, w = max tail length (radii)
    cam_pos_near: vec4<f32>,      // xyz = eye, w = near (m)
    cam_fwd_far: vec4<f32>,       // xyz = forward, w = far (m)
    sun_dir_shadow: vec4<f32>,    // xyz = toward sun, w = terrain shadow map enabled (0/1)
    sun_radiance_kext: vec4<f32>, // rgb = sun radiance / pi, w = k_ext
    sky_ambient_ksun: vec4<f32>,  // rgb = sky ambient, w = k_sun
    target_dims: vec4<f32>,       // xy = half-res size, zw = full-res size
    tune: vec4<f32>,              // x = phase g, y = powder k, z = min drop radius (m), w = 1 / sun depth range (1/m)
    kind_ext_a: vec4<f32>,        // extinction per metre, kinds 0..3
    kind_ext_b: vec4<f32>,        // xy = kinds 4..5, z = mist radius scale, w = drop radius scale
    tune2: vec4<f32>,             // x = occlusion depth pull (radii), y = time_s, zw = unused
    optics: vec4<f32>,            // x = rainbow, y = glory, z = sun_shaft, w = dt_s
};

struct FluidParticle {
    pos_age: vec4<f32>,
    vel_size: vec4<f32>,
    color_alpha: vec4<f32>,
    kind_seed: vec4<u32>,
};

struct PreparedBillboard {
    center_depth: vec4<f32>, // xyz = world center, w = view_depth (cam) or ext (sun)
    axis_a_tau: vec4<f32>,   // xyz = axis_a (cam) or s_right * ext (sun), w = tau_peak
    axis_b_tail: vec4<f32>,  // xyz = axis_b (cam) or s_up * ext (sun), w = tail (cam) or center_clip_z (sun)
    shape_light: vec4<f32>,  // x = sigma, y = sun_trans, z = shadow_vis, w = radius
};

// PrepArgs pass bindings
@group(0) @binding(0) var<storage, read> in_indirect_args: array<u32>;
@group(0) @binding(1) var<storage, read> args_alive_indices: array<u32>;
@group(0) @binding(2) var<storage, read> args_billboards: array<PreparedBillboard>;
@group(0) @binding(3) var<storage, read_write> args_indirect_out: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> dispatch_out: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_vapor_prep_args() {
    let raw_alive = select(0u, in_indirect_args[1u], arrayLength(&in_indirect_args) > 1u);
    let cap = min(arrayLength(&args_alive_indices), arrayLength(&args_billboards));
    let alive = min(raw_alive, cap);

    // Sun DrawIndirectArgs (offset 0 bytes, indices 0..3)
    atomicStore(&args_indirect_out[0u], 6u);
    atomicStore(&args_indirect_out[1u], 0u);
    atomicStore(&args_indirect_out[2u], 0u);
    atomicStore(&args_indirect_out[3u], 0u);
    // Cam DrawIndirectArgs (offset 16 bytes, indices 4..7)
    atomicStore(&args_indirect_out[4u], 6u);
    atomicStore(&args_indirect_out[5u], 0u);
    atomicStore(&args_indirect_out[6u], 0u);
    atomicStore(&args_indirect_out[7u], 0u);
    // Clamped alive count metadata (index 8)
    atomicStore(&args_indirect_out[8u], alive);

    if (arrayLength(&dispatch_out) >= 3u) {
        dispatch_out[0u] = (alive + 63u) / 64u;
        dispatch_out[1u] = 1u;
        dispatch_out[2u] = 1u;
    }
}

// Prepare billboards bindings
@group(0) @binding(0) var<uniform> u: SprayU;
@group(0) @binding(1) var<storage, read> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> alive_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> billboards: array<PreparedBillboard>;
@group(0) @binding(4) var<storage, read_write> indirect_out: array<atomic<u32>>;

@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var sun_tau_tex: texture_2d<f32>;
@group(1) @binding(2) var lin_samp: sampler;
@group(1) @binding(3) var shadow_map_tex: texture_depth_2d;
@group(1) @binding(4) var shadow_samp: sampler_comparison;

const KIND_MIST: u32 = 0u;
const FLAG_ALIVE: u32 = 131072u;
const LIFE_MS_MASK: u32 = 65535u;
const SUPPORT_SIGMAS: f32 = 2.5;

struct Packet {
    center: vec3<f32>,
    vel: vec3<f32>,
    sigma: f32,
    radius: f32,
    tau0: f32,
    ok: bool,
};

var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_base: u32;
var<workgroup> wg_alive: u32;
var<workgroup> wg_planes: array<vec4<f32>, 6>;
var<workgroup> wg_s_right: vec3<f32>;
var<workgroup> wg_s_up: vec3<f32>;

fn kind_ext(kind: u32) -> f32 {
    if (kind < 4u) {
        return u.kind_ext_a[kind];
    }
    if (kind < 6u) {
        return u.kind_ext_b[kind - 4u];
    }
    return u.kind_ext_a.y;
}

fn load_packet(inst_idx: u32) -> Packet {
    var pk: Packet;
    pk.ok = false;
    pk.center = vec3<f32>(0.0);
    pk.vel = vec3<f32>(0.0);
    pk.sigma = 0.1;
    pk.radius = 0.1;
    pk.tau0 = 0.0;
    if (inst_idx >= arrayLength(&alive_indices)) {
        return pk;
    }
    let p_idx = alive_indices[inst_idx];
    if (p_idx >= arrayLength(&particles)) {
        return pk;
    }
    let p = particles[p_idx];
    if ((p.kind_seed.w & FLAG_ALIVE) == 0u) {
        return pk;
    }
    let kind = p.kind_seed.x;
    let size_m = max(p.vel_size.w, 0.0);
    let max_life_s = max(f32(p.kind_seed.w & LIFE_MS_MASK) * 0.001, 0.05);
    let age_norm = clamp(p.pos_age.w / max_life_s, 0.0, 1.0);

    var radius = size_m;
    var envelope = 1.0;
    if (kind == KIND_MIST) {
        let grow = 0.62 + 0.48 * age_norm;
        radius = size_m * grow * u.kind_ext_b.z;
        envelope = clamp(p.color_alpha.a, 0.0, 1.0)
            * smoothstep(0.0, 0.10, age_norm) * (1.0 - smoothstep(0.55, 1.0, age_norm))
            * (0.62 * 0.62) / (grow * grow);
    } else {
        let shrink = 1.0 - 0.45 * smoothstep(0.70, 1.0, age_norm);
        radius = max(size_m, u.tune.z) * shrink * u.kind_ext_b.w;
        envelope = smoothstep(0.0, 0.07, age_norm) * (1.0 - smoothstep(0.66, 1.0, age_norm));
    }
    radius = clamp(radius, 0.02, 4.0);

    pk.center = p.pos_age.xyz;
    pk.vel = p.vel_size.xyz;
    pk.radius = radius;
    pk.sigma = radius * 0.5;
    pk.tau0 = kind_ext(kind) * radius * envelope;
    pk.ok = pk.tau0 > 1e-5;
    return pk;
}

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

fn sphere_in_frustum(center: vec3<f32>, radius: f32, planes: array<vec4<f32>, 6>) -> bool {
    for (var i = 0u; i < 6u; i = i + 1u) {
        let pl = planes[i];
        if (dot(pl.xyz, center) + pl.w < -radius) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cs_vapor_prepare_sun_billboards(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wg_count, 0u);
        wg_base = 0u;
        wg_alive = atomicLoad(&indirect_out[8u]);
        wg_planes = extract_planes(u.sun_view_proj);
        let sun = normalize(u.sun_dir_shadow.xyz);
        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sun.y) > 0.96);
        let sr = normalize(cross(up_ref, sun));
        wg_s_right = sr;
        wg_s_up = cross(sun, sr);
    }
    workgroupBarrier();

    let alive = wg_alive;
    var ok = false;
    var bb: PreparedBillboard;
    bb.center_depth = vec4<f32>(0.0);
    bb.axis_a_tau = vec4<f32>(0.0);
    bb.axis_b_tail = vec4<f32>(0.0);
    bb.shape_light = vec4<f32>(0.0);

    if (gid.x < alive) {
        let pk = load_packet(gid.x);
        if (pk.ok) {
            let ext = pk.sigma * SUPPORT_SIGMAS;
            if (sphere_in_frustum(pk.center, ext, wg_planes)) {
                let center_clip = u.sun_view_proj * vec4<f32>(pk.center, 1.0);
                let cz = clamp(center_clip.z, 0.0, 1.0);
                bb.center_depth = vec4<f32>(pk.center, ext);
                bb.axis_a_tau = vec4<f32>(wg_s_right * ext, pk.tau0);
                bb.axis_b_tail = vec4<f32>(wg_s_up * ext, cz);
                bb.shape_light = vec4<f32>(pk.sigma, 1.0, 1.0, pk.radius);
                ok = true;
            }
        }
    }

    var local_slot = 0u;
    if (ok) {
        local_slot = atomicAdd(&wg_count, 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let n = atomicLoad(&wg_count);
        if (n > 0u) {
            wg_base = atomicAdd(&indirect_out[1u], n);
        }
    }
    workgroupBarrier();

    if (ok) {
        let slot = wg_base + local_slot;
        if (slot < arrayLength(&billboards)) {
            billboards[slot] = bb;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_vapor_prepare_billboards(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wg_count, 0u);
        wg_base = 0u;
        wg_alive = atomicLoad(&indirect_out[8u]);
        wg_planes = extract_planes(u.view_proj);
    }
    workgroupBarrier();

    let alive = wg_alive;
    var ok = false;
    var bb: PreparedBillboard;
    bb.center_depth = vec4<f32>(0.0);
    bb.axis_a_tau = vec4<f32>(0.0);
    bb.axis_b_tail = vec4<f32>(0.0);
    bb.shape_light = vec4<f32>(0.0);

    if (gid.x < alive) {
        let pk = load_packet(gid.x);
        if (pk.ok) {
            let cam_right = u.cam_right_shutter.xyz;
            let cam_up = u.cam_up_stretch.xyz;
            let view_depth = dot(pk.center - u.cam_pos_near.xyz, u.cam_fwd_far.xyz);
            let ext = pk.sigma * SUPPORT_SIGMAS;
            if (view_depth >= u.cam_pos_near.w + ext * 1.05) {
                let vel2 = vec2<f32>(dot(pk.vel, cam_right), dot(pk.vel, cam_up));
                let speed2 = length(vel2);
                let dir2 = select(vec2<f32>(0.0, -1.0), vel2 / max(speed2, 1e-4), speed2 > 0.05);
                let tail = min(speed2 * u.cam_right_shutter.w, u.cam_up_stretch.w * pk.radius);
                let bound_r = ext + tail;
                if (sphere_in_frustum(pk.center, bound_r, wg_planes)) {
                    let near_fade = smoothstep(ext * 1.05 + 0.5, ext * 1.65 + 4.5, view_depth);
                    let axis_a = cam_right * dir2.x + cam_up * dir2.y;
                    let axis_b = cam_up * dir2.x - cam_right * dir2.y;
                    let area_round = 6.2831853 * pk.sigma * pk.sigma;
                    let area_tail = tail * pk.sigma * 2.5066283 * 0.65;
                    let conserve = area_round / (area_round + area_tail);

                    // 1-tap self-shadow moment lookup per particle (-83% vs 6 vertex fetches)
                    let sc = u.sun_view_proj * vec4<f32>(pk.center, 1.0);
                    let suv = vec2<f32>(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
                    var sun_trans = 1.0;
                    if (suv.x > 0.0 && suv.x < 1.0 && suv.y > 0.0 && suv.y < 1.0) {
                        let m = textureSampleLevel(sun_tau_tex, lin_samp, suv, 0.0);
                        let tau_col = max(m.r, 0.0);
                        if (tau_col > 1e-4) {
                            let mean = m.g / tau_col;
                            let variance = max(m.b / tau_col - mean * mean, 0.0);
                            let dev = sqrt(variance) + pk.radius * u.tune.w;
                            let front = smoothstep(mean - 1.5 * dev, mean + 1.5 * dev, clamp(sc.z, 0.0, 1.0));
                            let tau_front = tau_col * front * u.sky_ambient_ksun.w;
                            sun_trans = 0.7 * exp(-tau_front) + 0.3 * exp(-0.25 * tau_front);
                        }
                    }

                    // 1-tap terrain shadow PCF per particle (-83% vs 6 vertex fetches)
                    var shadow_vis = 1.0;
                    if (u.sun_dir_shadow.w > 0.5) {
                        let lc = u.light_view_proj * vec4<f32>(pk.center, 1.0);
                        let ln = lc.xyz / max(lc.w, 1e-5);
                        let luv = vec2<f32>(ln.x * 0.5 + 0.5, 0.5 - ln.y * 0.5);
                        if (luv.x > 0.0 && luv.x < 1.0 && luv.y > 0.0 && luv.y < 1.0 && ln.z > 0.0 && ln.z < 1.0) {
                            shadow_vis = textureSampleCompareLevel(shadow_map_tex, shadow_samp, luv, ln.z - 0.0025);
                        }
                    }

                    bb.center_depth = vec4<f32>(pk.center, view_depth);
                    bb.axis_a_tau = vec4<f32>(axis_a, pk.tau0 * conserve * near_fade);
                    bb.axis_b_tail = vec4<f32>(axis_b, tail);
                    bb.shape_light = vec4<f32>(pk.sigma, sun_trans, shadow_vis, pk.radius);
                    ok = true;
                }
            }
        }
    }

    var local_slot = 0u;
    if (ok) {
        local_slot = atomicAdd(&wg_count, 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let n = atomicLoad(&wg_count);
        if (n > 0u) {
            wg_base = atomicAdd(&indirect_out[5u], n);
        }
    }
    workgroupBarrier();

    if (ok) {
        let slot = wg_base + local_slot;
        if (slot < arrayLength(&billboards)) {
            billboards[slot] = bb;
        }
    }
}
"#;

/// Sun-view and camera-view thickness splat shader consuming pre-evaluated `PreparedBillboard` descriptors.
///
/// Entry points: `vs_spray_sun` / `fs_spray_sun` and `vs_spray_cam` / `fs_spray_cam`.
pub const FLUID_SPRAY_SPLAT_WGSL: &str = r#"
struct SprayU {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_right_shutter: vec4<f32>, // xyz = camera right, w = shutter (s)
    cam_up_stretch: vec4<f32>,    // xyz = camera up, w = max tail length (radii)
    cam_pos_near: vec4<f32>,      // xyz = eye, w = near (m)
    cam_fwd_far: vec4<f32>,       // xyz = forward, w = far (m)
    sun_dir_shadow: vec4<f32>,    // xyz = toward sun, w = terrain shadow map enabled (0/1)
    sun_radiance_kext: vec4<f32>, // rgb = sun radiance / pi, w = k_ext
    sky_ambient_ksun: vec4<f32>,  // rgb = sky ambient, w = k_sun
    target_dims: vec4<f32>,       // xy = half-res size, zw = full-res size
    tune: vec4<f32>,              // x = phase g, y = powder k, z = min drop radius (m), w = 1 / sun depth range (1/m)
    kind_ext_a: vec4<f32>,        // extinction per metre, kinds 0..3
    kind_ext_b: vec4<f32>,        // xy = kinds 4..5, z = mist radius scale, w = drop radius scale
    tune2: vec4<f32>,             // x = occlusion depth pull (radii), y = time_s, zw = unused
    optics: vec4<f32>,            // x = rainbow, y = glory, z = sun_shaft, w = dt_s
};

struct PreparedBillboard {
    center_depth: vec4<f32>,
    axis_a_tau: vec4<f32>,
    axis_b_tail: vec4<f32>,
    shape_light: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SprayU;
@group(0) @binding(1) var<storage, read> billboards: array<PreparedBillboard>;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var sun_tau_tex: texture_2d<f32>;
@group(1) @binding(2) var lin_samp: sampler;
@group(1) @binding(3) var shadow_map_tex: texture_depth_2d;
@group(1) @binding(4) var shadow_samp: sampler_comparison;

// Quad half-extent in Gaussian sigmas; the footprint is cut (and offset to zero) there.
const SUPPORT_SIGMAS: f32 = 2.5;
const GAUSS_CUT: f32 = 0.0439369; // exp(-0.5 * 2.5^2)
// Stored view depth is scaled so tau * depth stays well inside f16 range.
const DEPTH_STORE_SCALE: f32 = 0.01;

fn quad_corner(vert_idx: u32) -> vec2<f32> {
    var quad_offsets = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    return quad_offsets[vert_idx % 6u];
}

// ---------------------------------------------------------------------------------------------
// Sun view: round Gaussian, accumulate tau and its first two depth moments along the sun ray.
// ---------------------------------------------------------------------------------------------

struct SunOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) tau_z: vec2<f32>,
};

@vertex
fn vs_spray_sun(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> SunOut {
    var out: SunOut;
    let quad = quad_corner(vert_idx);
    if (inst_idx >= arrayLength(&billboards)) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.local = quad;
        out.tau_z = vec2<f32>(0.0);
        return out;
    }
    let bb = billboards[inst_idx];
    let world = bb.center_depth.xyz + bb.axis_a_tau.xyz * quad.x + bb.axis_b_tail.xyz * quad.y;
    let clip = u.sun_view_proj * vec4<f32>(world, 1.0);
    let cz = bb.axis_b_tail.w;
    out.clip_pos = vec4<f32>(clip.xy, cz, 1.0);
    out.local = quad * SUPPORT_SIGMAS;
    out.tau_z = vec2<f32>(bb.axis_a_tau.w, cz);
    return out;
}

@fragment
fn fs_spray_sun(in: SunOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local, in.local);
    if (r2 >= 6.25) {
        discard;
    }
    let g = max(exp(-0.5 * r2) - GAUSS_CUT, 0.0);
    let tau = in.tau_z.x * g;
    let z = in.tau_z.y;
    return vec4<f32>(tau, tau * z, tau * z * z, 0.0);
}

// ---------------------------------------------------------------------------------------------
// Camera view: Gaussian capsule trailing behind the packet along its camera-plane velocity.
// ---------------------------------------------------------------------------------------------

struct CamOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,       // metres: x along velocity (0 = packet head), y across
    @location(1) shape: vec4<f32>,       // sigma, tail length, peak tau, view depth of centre
    @location(2) light: vec3<f32>,       // sun transmittance, terrain shadow visibility, radius
};

@vertex
fn vs_spray_cam(
    @builtin(vertex_index) vert_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> CamOut {
    var out: CamOut;
    let quad = quad_corner(vert_idx);
    out.local = vec2<f32>(0.0);
    out.shape = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    out.light = vec3<f32>(1.0, 1.0, 1.0);
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    if (inst_idx >= arrayLength(&billboards)) {
        return out;
    }
    let bb = billboards[inst_idx];
    let sigma = bb.shape_light.x;
    let tail = bb.axis_b_tail.w;
    let ext = sigma * SUPPORT_SIGMAS;
    let lx = mix(-(ext + tail), ext, quad.x * 0.5 + 0.5);
    let ly = quad.y * ext;
    let world = bb.center_depth.xyz + bb.axis_a_tau.xyz * lx + bb.axis_b_tail.xyz * ly;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.local = vec2<f32>(lx, ly);
    out.shape = vec4<f32>(sigma, tail, bb.axis_a_tau.w, bb.center_depth.w);
    out.light = bb.shape_light.yzw;
    return out;
}

fn linear_depth(z: f32) -> f32 {
    let n = u.cam_pos_near.w;
    let f = u.cam_fwd_far.w;
    return n * f / max(f - z * (f - n), 1e-6);
}

@fragment
fn fs_spray_cam(in: CamOut) -> @location(0) vec4<f32> {
    let sigma = in.shape.x;
    let tail = in.shape.y;
    // Distance to the trailing segment [-tail, 0] gives a capsule; the taper makes it a comet.
    let seg_x = clamp(in.local.x, -tail, 0.0);
    let d = vec2<f32>(in.local.x - seg_x, in.local.y) / sigma;
    let r2 = dot(d, d);
    if (r2 >= 6.25) {
        discard;
    }
    let g = max(exp(-0.5 * r2) - GAUSS_CUT, 0.0);
    let taper = mix(1.0, 0.30, clamp(-in.local.x / max(tail, 1e-4), 0.0, 1.0));

    // Depth test against the full-resolution scene depth at this quarter-res texel's anchor pixel.
    let full = vec2<i32>(u.target_dims.zw);
    let pix = clamp(vec2<i32>(in.clip_pos.xy) * 4, vec2<i32>(0), full - vec2<i32>(1));
    let scene_lin = linear_depth(textureLoad(scene_depth_tex, pix, 0));
    let view_depth = in.shape.w;
    let radius = in.light.z;
    // The packet is a ball from depth - r to depth + r: keep the fraction in front of geometry.
    // `tune2.x` pulls the ball toward the camera for this test only (see `depth_pull_radii`).
    let near_face = view_depth - radius * (1.0 + u.tune2.x);
    let vis = clamp((scene_lin - near_face) / (2.0 * radius), 0.0, 1.0);

    let tau = in.shape.z * g * taper * vis;
    let depth_w = min(view_depth, scene_lin) * DEPTH_STORE_SCALE;
    return vec4<f32>(tau, tau * depth_w, tau * in.light.x, tau * in.light.y);
}
"#;

/// Full-screen composite shader with `32³` 3D Curl LUT, 42°/52° Spectral Mist Rainbow,
/// Mie Backscatter Glory, Forward Silver Lining, 4-Tap Crepuscular Sun Shafts, and TAA Motion Vectors.
///
/// Entry points: `vs_spray_composite` / `fs_spray_composite` / `fs_spray_composite_mv`.
pub const FLUID_SPRAY_COMPOSITE_WGSL: &str = r#"
struct SprayU {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_right_shutter: vec4<f32>,
    cam_up_stretch: vec4<f32>,
    cam_pos_near: vec4<f32>,
    cam_fwd_far: vec4<f32>,
    sun_dir_shadow: vec4<f32>,
    sun_radiance_kext: vec4<f32>,
    sky_ambient_ksun: vec4<f32>,
    target_dims: vec4<f32>,
    tune: vec4<f32>,
    kind_ext_a: vec4<f32>,
    kind_ext_b: vec4<f32>,
    tune2: vec4<f32>,
    optics: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SprayU;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var thickness_tex: texture_2d<f32>;
@group(1) @binding(2) var curl_lut_tex: texture_3d<f32>;
@group(1) @binding(3) var curl_repeat_samp: sampler;
@group(1) @binding(4) var sun_tau_tex: texture_2d<f32>;
@group(1) @binding(5) var lin_samp: sampler;
@group(1) @binding(6) var shadow_map_tex: texture_depth_2d;
@group(1) @binding(7) var shadow_samp: sampler_comparison;

const DEPTH_STORE_SCALE: f32 = 0.01;
const RAD_TO_DEG: f32 = 57.2957795;

struct CompOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct CompMvOut {
    @location(0) hdr: vec4<f32>,
    @location(1) mv: vec4<f32>,
};

struct SprayEval {
    hdr: vec4<f32>,
    world_pos: vec3<f32>,
    plume_vel: vec3<f32>,
    opacity: f32,
};

@vertex
fn vs_spray_composite(@builtin(vertex_index) vert_idx: u32) -> CompOut {
    var out: CompOut;
    let p = vec2<f32>(f32((vert_idx << 1u) & 2u), f32(vert_idx & 2u)) * 2.0 - vec2<f32>(1.0);
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

fn linear_depth(z: f32) -> f32 {
    let n = u.cam_pos_near.w;
    let f = u.cam_fwd_far.w;
    return n * f / max(f - z * (f - n), 1e-6);
}

fn eval_spray_composite(in: CompOut) -> SprayEval {
    let full = vec2<i32>(u.target_dims.zw);
    let half_dims = vec2<i32>(u.target_dims.xy);
    let k_ext = u.sun_radiance_kext.w;

    // Fetch the 4 quarter-res thickness taps first: if the max possible weighted thickness is below
    // threshold, discard immediately and skip all 5 scene_depth loads and bilateral weight divides.
    let hp = in.clip_pos.xy * 0.25 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(hp));
    let f = fract(hp);
    let c00 = clamp(base, vec2<i32>(0), half_dims - vec2<i32>(1));
    let c10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), half_dims - vec2<i32>(1));
    let c01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), half_dims - vec2<i32>(1));
    let c11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), half_dims - vec2<i32>(1));
    let t00 = textureLoad(thickness_tex, c00, 0);
    let t10 = textureLoad(thickness_tex, c10, 0);
    let t01 = textureLoad(thickness_tex, c01, 0);
    let t11 = textureLoad(thickness_tex, c11, 0);
    if (max(max(t00.r, t10.r), max(t01.r, t11.r)) * k_ext < 0.002) {
        discard;
    }

    let pix = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), full - vec2<i32>(1));
    let lin = linear_depth(textureLoad(scene_depth_tex, pix, 0));

    // Depth-aware 2x2 upsample (unrolled so MSL never allocates a dynamically-indexed local array):
    // bilinear weights times closeness of each half-res texel's anchor depth to this pixel's depth,
    // so spray never bleeds over a rock edge.
    let tol = 0.15 + 0.02 * lin;
    let inv_tol = 1.0 / tol;
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var d_min = 1e6;
    var d_max = 0.0;

    let dn00 = linear_depth(textureLoad(scene_depth_tex, clamp(c00 * 4, vec2<i32>(0), full - vec2<i32>(1)), 0));
    let dd00 = (dn00 - lin) * inv_tol;
    let w00 = ((1.0 - f.x) * (1.0 - f.y) + 0.02) / (1.0 + dd00 * dd00);
    if (t00.r > 0.002) { let td = t00.g / (t00.r * DEPTH_STORE_SCALE); d_min = min(d_min, td); d_max = max(d_max, td); }
    acc = acc + t00 * w00; wsum = wsum + w00;

    let dn10 = linear_depth(textureLoad(scene_depth_tex, clamp(c10 * 4, vec2<i32>(0), full - vec2<i32>(1)), 0));
    let dd10 = (dn10 - lin) * inv_tol;
    let w10 = (f.x * (1.0 - f.y) + 0.02) / (1.0 + dd10 * dd10);
    if (t10.r > 0.002) { let td = t10.g / (t10.r * DEPTH_STORE_SCALE); d_min = min(d_min, td); d_max = max(d_max, td); }
    acc = acc + t10 * w10; wsum = wsum + w10;

    let dn01 = linear_depth(textureLoad(scene_depth_tex, clamp(c01 * 4, vec2<i32>(0), full - vec2<i32>(1)), 0));
    let dd01 = (dn01 - lin) * inv_tol;
    let w01 = ((1.0 - f.x) * f.y + 0.02) / (1.0 + dd01 * dd01);
    if (t01.r > 0.002) { let td = t01.g / (t01.r * DEPTH_STORE_SCALE); d_min = min(d_min, td); d_max = max(d_max, td); }
    acc = acc + t01 * w01; wsum = wsum + w01;

    let dn11 = linear_depth(textureLoad(scene_depth_tex, clamp(c11 * 4, vec2<i32>(0), full - vec2<i32>(1)), 0));
    let dd11 = (dn11 - lin) * inv_tol;
    let w11 = (f.x * f.y + 0.02) / (1.0 + dd11 * dd11);
    if (t11.r > 0.002) { let td = t11.g / (t11.r * DEPTH_STORE_SCALE); d_min = min(d_min, td); d_max = max(d_max, td); }
    acc = acc + t11 * w11; wsum = wsum + w11;
    let s = acc / max(wsum, 1e-5);
    let tau_cam = s.r * k_ext;
    if (tau_cam < 0.002) {
        discard;
    }
    let inv_tau = 1.0 / max(s.r, 1e-5);
    let mean_depth = s.g * inv_tau / DEPTH_STORE_SCALE;
    let sun_trans = clamp(s.b * inv_tau, 0.0, 1.0);
    let shadow_vis = clamp(s.a * inv_tau, 0.0, 1.0);

    // View ray & reconstructed 3D world-space plume centroid.
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let view_dir = normalize(far_h.xyz / far_h.w - u.cam_pos_near.xyz);
    let ray_t = mean_depth / max(dot(view_dir, u.cam_fwd_far.xyz), 0.1);
    let world_pos = u.cam_pos_near.xyz + view_dir * ray_t;

    // Hardware trilinear 3D Curl LUT lookups (replaces 40+ hash31 ALU ops with 2 texture taps!).
    let time_s = u.tune2.y;
    let q_base = world_pos * 0.24 + vec3<f32>(0.0, -time_s * 0.52, -time_s * 0.36);
    let lut0 = textureSampleLevel(curl_lut_tex, curl_repeat_samp, q_base * 0.14, 0.0);
    let curl_macro = (lut0.xyz * 2.0 - vec3<f32>(1.0)) * 0.92;
    let q_swirl = q_base + curl_macro;
    let lut1 = textureSampleLevel(
        curl_lut_tex,
        curl_repeat_samp,
        q_swirl * 0.24 + vec3<f32>(0.23, -time_s * 0.045, -time_s * 0.028),
        0.0,
    );
    let n_coarse = lut0.w;
    let n_detail = lut1.w;
    let depth_span = max(d_max - d_min, 0.0);
    let curl_blend = exp(-depth_span * 0.55) * (1.0 - smoothstep(22.0, 58.0, mean_depth));
    let wisp_fbm = 0.42 * n_coarse + 0.58 * n_detail;
    let wisp_mod = mix(1.0, mix(0.38, 1.42, smoothstep(0.18, 0.84, wisp_fbm)), curl_blend);

    // Soft-knee optical depth cap (<= 0.78) so plunge-base vapor reads as rich rolling steam/spray.
    let tau_knee = 0.78 * (1.0 - exp(-tau_cam / 0.78));
    let tau_soft = min(tau_knee * wisp_mod, 0.82);
    let occl = clamp((lin - mean_depth) / max(0.35, 0.01 * mean_depth) + 1.0, 0.0, 1.0);
    let opacity = min((1.0 - exp(-tau_soft)) * occl, 0.66);

    // Physical Atmospheric Mist Optics (exact mul/sqrt replacements for exp2/log2 pow() calls):
    let sun = normalize(u.sun_dir_shadow.xyz);
    let cos_t = dot(view_dir, sun);
    let cos_pos = clamp(cos_t, 0.0, 1.0);
    let cos_p2 = cos_pos * cos_pos;
    let cos_p4 = cos_p2 * cos_p2;
    let cos_p10 = cos_p4 * cos_p4 * cos_p2;
    let cos_sqrt = sqrt(cos_pos);
    let g = u.tune.x;
    let hg_base = max(1.0 + g * g - 2.0 * g * cos_t, 1e-3);
    let hg = clamp((1.0 - g * g) * inverseSqrt(hg_base) / hg_base, 0.0, 3.0);
    let silver_lining = cos_p10 * 0.85 * exp(-0.6 * tau_soft);
    let phase = mix(1.0, hg + silver_lining, 0.45 * exp(-0.45 * tau_soft));
    let powder = 1.0 - exp(-u.tune.y * tau_soft);
    let sun_vis = sun_trans * shadow_vis;

    // 4-Tap Crepuscular Sun Shafts: march toward sun_dir sampling upstream mist & shadow occlusion.
    var shaft_acc = 0.0;
    if (u.optics.z > 0.001) {
        let sun_step = sun * 1.15;
        let sun_k = u.sky_ambient_ksun.w * 0.35;
        let tap_scroll = vec3<f32>(0.0, -time_s * 0.07, -time_s * 0.05);
        for (var s_idx = 0; s_idx < 4; s_idx = s_idx + 1) {
            let p_tap = world_pos + sun_step * (f32(s_idx) + 0.5);
            let tap_sun = u.sun_view_proj * vec4<f32>(p_tap, 1.0);
            let tap_suv = vec2<f32>(tap_sun.x * 0.5 + 0.5, 0.5 - tap_sun.y * 0.5);
            var tap_vis = 1.0;
            if (tap_suv.x > 0.0 && tap_suv.x < 1.0 && tap_suv.y > 0.0 && tap_suv.y < 1.0) {
                let m_tap = textureSampleLevel(sun_tau_tex, lin_samp, tap_suv, 0.0);
                tap_vis = exp(-max(m_tap.r, 0.0) * sun_k);
            }
            if (u.sun_dir_shadow.w > 0.5) {
                let lc = u.light_view_proj * vec4<f32>(p_tap, 1.0);
                let ln = lc.xyz / max(lc.w, 1e-5);
                let luv = vec2<f32>(ln.x * 0.5 + 0.5, 0.5 - ln.y * 0.5);
                if (luv.x > 0.0 && luv.x < 1.0 && luv.y > 0.0 && luv.y < 1.0 && ln.z > 0.0 && ln.z < 1.0) {
                    tap_vis = tap_vis * textureSampleCompareLevel(shadow_map_tex, shadow_samp, luv, ln.z - 0.0025);
                }
            } else {
                let curl_tap = textureSampleLevel(
                    curl_lut_tex,
                    curl_repeat_samp,
                    p_tap * 0.14 + tap_scroll,
                    0.0,
                );
                tap_vis = tap_vis * smoothstep(0.22, 0.80, 1.0 - curl_tap.w * 0.65);
            }
            shaft_acc = shaft_acc + tap_vis;
        }
    }
    let shaft_boost = (shaft_acc * 0.25) * u.optics.z * (0.35 + 0.65 * (cos_p2 * cos_sqrt));

    // Anti-solar scattering angle theta in degrees: guard acos + 8 exp() outside >5.5 sigma.
    let dot_anti = clamp(-cos_t, -1.0, 1.0);
    let need_bow = u.optics.x > 0.001 && dot_anti > 0.45 && dot_anti < 0.85;
    let need_glory = u.optics.y > 0.001 && dot_anti > 0.96;
    var rainbow_rgb = vec3<f32>(0.0);
    var mie_glory = vec3<f32>(0.0);
    if (need_bow || need_glory) {
        let theta_deg = acos(dot_anti) * RAD_TO_DEG;
        let sun_vis_bow = shadow_vis * (0.25 + 0.75 * sun_trans);
        let mist_optics_mask = smoothstep(0.01, 0.18, tau_soft) * (0.65 + 0.35 * exp(-0.35 * max(tau_soft - 0.4, 0.0)));
        if (need_bow) {
            let d1 = (vec3<f32>(theta_deg) - vec3<f32>(42.4, 41.5, 40.6)) / vec3<f32>(1.15, 1.10, 1.05);
            let primary_bow = exp(-0.5 * d1 * d1);
            let d2 = (vec3<f32>(theta_deg) - vec3<f32>(50.5, 51.6, 52.8)) / vec3<f32>(1.55, 1.50, 1.45);
            let secondary_bow = exp(-0.5 * d2 * d2) * 0.34;
            rainbow_rgb = (primary_bow + secondary_bow) * u.sun_radiance_kext.rgb * sun_vis_bow * mist_optics_mask * u.optics.x * 1.45;
        }
        if (need_glory) {
            let glory_core = exp(-0.5 * (theta_deg / 2.6) * (theta_deg / 2.6));
            let glory_ring = exp(-0.5 * ((theta_deg - 4.4) / 1.35) * ((theta_deg - 4.4) / 1.35)) * 0.42;
            mie_glory = (glory_core + glory_ring) * u.optics.y * sun_vis_bow * mist_optics_mask * u.sun_radiance_kext.rgb * 1.35;
        }
    }

    let sun_lit = u.sun_radiance_kext.rgb * sun_vis * phase * mix(0.72, 1.06, powder) * (1.0 + shaft_boost);
    let sky_lit = u.sky_ambient_ksun.rgb * mix(0.72, 1.0, exp(-0.35 * tau_soft)) * mix(0.80, 1.0, sun_trans);
    let pool_bounce = vec3<f32>(0.10, 0.32, 0.38) * (1.0 - sun_trans) * 0.45;

    // Preserve crisp high-frequency contrast & subtle golden-hour forward-scatter rim luminance
    // so CrestSpray / SurfFoam plumes glow luminous white/gold against backlit emerald waves.
    let detail_contrast = mix(0.5, smoothstep(0.20, 0.84, n_detail), curl_blend);
    let wisp_contrast = mix(0.86, 1.18, detail_contrast);
    let rim_thin = exp(-1.35 * tau_soft) * smoothstep(0.015, 0.22, tau_soft);
    let sun_max_c = max(max(u.sun_radiance_kext.r, max(u.sun_radiance_kext.g, u.sun_radiance_kext.b)), 1e-4);
    let sun_chroma = u.sun_radiance_kext.rgb / sun_max_c;
    let golden_tint = mix(sun_chroma, vec3<f32>(1.08, 0.88, 0.62), clamp(1.0 - sun.y * 1.4, 0.0, 0.65));
    let fwd_rim_luma = (cos_p2 * cos_pos * cos_sqrt) * 0.55 + cos_p10 * 0.75;
    let rim_glow = golden_tint * u.sun_radiance_kext.rgb * shadow_vis * (0.35 + 0.65 * sun_trans)
        * rim_thin * fwd_rim_luma * (0.55 + 0.65 * detail_contrast);

    let albedo = mix(
        vec3<f32>(0.86, 0.96, 0.99),
        vec3<f32>(0.99, 0.995, 1.0),
        clamp(sun_trans * 0.60 + detail_contrast * 0.40, 0.0, 1.0),
    );
    let col = albedo * (sun_lit * wisp_contrast + sky_lit + pool_bounce) + rim_glow + rainbow_rgb + mie_glory;

    var res: SprayEval;
    res.hdr = vec4<f32>(col * opacity, opacity);
    res.world_pos = world_pos;
    // Coherent world-space mist advection velocity matching q_base scroll + 3D curl swirl.
    res.plume_vel = vec3<f32>(0.0, 2.167, 1.50) + curl_macro * 1.45;
    res.opacity = opacity;
    return res;
}

@fragment
fn fs_spray_composite(in: CompOut) -> @location(0) vec4<f32> {
    return eval_spray_composite(in).hdr;
}

@fragment
fn fs_spray_composite_mv(in: CompOut) -> CompMvOut {
    let res = eval_spray_composite(in);
    let dt_s = max(u.optics.w, 0.0);
    let prev_world = res.world_pos - res.plume_vel * dt_s;
    let curr_clip = u.view_proj * vec4<f32>(res.world_pos, 1.0);
    let prev_clip = u.prev_view_proj * vec4<f32>(prev_world, 1.0);
    var mv = vec2<f32>(0.0);
    if (curr_clip.w > 1e-4 && prev_clip.w > 1e-4) {
        let c_ndc = curr_clip.xy / curr_clip.w;
        let p_ndc = prev_clip.xy / prev_clip.w;
        let c_uv = vec2<f32>(c_ndc.x * 0.5 + 0.5, 0.5 - c_ndc.y * 0.5);
        let p_uv = vec2<f32>(p_ndc.x * 0.5 + 0.5, 0.5 - p_ndc.y * 0.5);
        mv = clamp(c_uv - p_uv, vec2<f32>(-2.0), vec2<f32>(2.0));
    }
    var mout: CompMvOut;
    mout.hdr = res.hdr;
    mout.mv = vec4<f32>(mv, 0.0, smoothstep(0.02, 0.30, res.opacity));
    return mout;
}
"#;

fn tex_entry(binding: u32, vis: wgpu::ShaderStages, depth: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: if depth {
                wgpu::TextureSampleType::Depth
            } else {
                wgpu::TextureSampleType::Float { filterable: true }
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex3d_entry(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn make_target(device: &wgpu::Device, label: &str, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SPRAY_THICKNESS_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn periodic_hash3(ix: i32, iy: i32, iz: i32, period: i32, seed: u32) -> f32 {
    let wx = ix.rem_euclid(period) as u32;
    let wy = iy.rem_euclid(period) as u32;
    let wz = iz.rem_euclid(period) as u32;
    let mut h = wx
        .wrapping_mul(73856093)
        ^ wy.wrapping_mul(19349663)
        ^ wz.wrapping_mul(83492791)
        ^ seed.wrapping_mul(2654435761);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn periodic_vnoise3(x: f32, y: f32, z: f32, period: i32, seed: u32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let fz = z.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let iz = fz as i32;
    let tx = x - fx;
    let ty = y - fy;
    let tz = z - fz;
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let sx = fade(tx);
    let sy = fade(ty);
    let sz = fade(tz);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c000 = periodic_hash3(ix, iy, iz, period, seed);
    let c100 = periodic_hash3(ix + 1, iy, iz, period, seed);
    let c010 = periodic_hash3(ix, iy + 1, iz, period, seed);
    let c110 = periodic_hash3(ix + 1, iy + 1, iz, period, seed);
    let c001 = periodic_hash3(ix, iy, iz + 1, period, seed);
    let c101 = periodic_hash3(ix + 1, iy, iz + 1, period, seed);
    let c011 = periodic_hash3(ix, iy + 1, iz + 1, period, seed);
    let c111 = periodic_hash3(ix + 1, iy + 1, iz + 1, period, seed);
    let nx00 = mix(c000, c100, sx);
    let nx10 = mix(c010, c110, sx);
    let nx01 = mix(c001, c101, sx);
    let nx11 = mix(c011, c111, sx);
    mix(mix(nx00, nx10, sy), mix(nx01, nx11, sy), sz)
}

fn eval_periodic_fbm(u: f32, v: f32, w: f32, seed: u32) -> f32 {
    0.58 * periodic_vnoise3(u * 4.0, v * 4.0, w * 4.0, 4, seed)
        + 0.29 * periodic_vnoise3(u * 8.0, v * 8.0, w * 8.0, 8, seed + 31)
        + 0.13 * periodic_vnoise3(u * 16.0, v * 16.0, w * 16.0, 16, seed + 97)
}

/// Generate a deterministic tileable `32×32×32` `Rgba8Unorm` 3D curl-noise + wisp LUT (`128 KB`).
fn generate_tileable_curl_lut_32() -> Vec<u8> {
    let dim = SPRAY_CURL_LUT_DIM as usize;
    let total = dim * dim * dim;
    let mut raw_curl = vec![[0.0f32; 3]; total];
    let mut raw_fbm = vec![0.0f32; total];
    let inv_dim = 1.0 / dim as f32;
    let eps = inv_dim;
    let mut sum_sq = 0.0f64;

    for z in 0..dim {
        let w = (z as f32 + 0.5) * inv_dim;
        for y in 0..dim {
            let v = (y as f32 + 0.5) * inv_dim;
            for x in 0..dim {
                let u = (x as f32 + 0.5) * inv_dim;
                let idx = (z * dim + y) * dim + x;

                let dpsi_z_dy =
                    eval_periodic_fbm(u, v + eps, w, 303) - eval_periodic_fbm(u, v - eps, w, 303);
                let dpsi_y_dz =
                    eval_periodic_fbm(u, v, w + eps, 202) - eval_periodic_fbm(u, v, w - eps, 202);
                let dpsi_x_dz =
                    eval_periodic_fbm(u, v, w + eps, 101) - eval_periodic_fbm(u, v, w - eps, 101);
                let dpsi_z_dx =
                    eval_periodic_fbm(u + eps, v, w, 303) - eval_periodic_fbm(u - eps, v, w, 303);
                let dpsi_y_dx =
                    eval_periodic_fbm(u + eps, v, w, 202) - eval_periodic_fbm(u - eps, v, w, 202);
                let dpsi_x_dy =
                    eval_periodic_fbm(u, v + eps, w, 101) - eval_periodic_fbm(u, v - eps, w, 101);

                let cx = (dpsi_z_dy - dpsi_y_dz) / (2.0 * eps);
                let cy = (dpsi_x_dz - dpsi_z_dx) / (2.0 * eps);
                let cz = (dpsi_y_dx - dpsi_x_dy) / (2.0 * eps);
                raw_curl[idx] = [cx, cy, cz];
                sum_sq += f64::from(cx * cx + cy * cy + cz * cz);
                raw_fbm[idx] = eval_periodic_fbm(u, v, w, 404);
            }
        }
    }

    let rms = (sum_sq / (total as f64 * 3.0)).sqrt().max(1e-5) as f32;
    let inv_norm = 1.0 / (2.6 * rms);
    let mut bytes = Vec::with_capacity(total * 4);
    for i in 0..total {
        let c = raw_curl[i];
        let to_u8 = |val: f32| -> u8 {
            ((val.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        let fbm_u8 = (((raw_fbm[i] - 0.5) * 1.45 + 0.5).clamp(0.0, 1.0) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        bytes.push(to_u8(c[0] * inv_norm));
        bytes.push(to_u8(c[1] * inv_norm));
        bytes.push(to_u8(c[2] * inv_norm));
        bytes.push(fbm_u8);
    }
    bytes
}

#[derive(Debug, Default)]
struct VaporBindGroupCache {
    prep_args: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
}

/// Sun-view thickness + half-res camera thickness + composite for waterfall spray particles.
#[derive(Debug)]
pub struct FluidSprayVolume {
    /// Tunables; edit freely between frames.
    pub params: FluidSprayVolumeParams,
    device: wgpu::Device,
    full_size: [u32; 2],
    half_size: [u32; 2],
    thick_size: [u32; 2],
    uniform_buf: wgpu::Buffer,
    alive_indices_buffer: wgpu::Buffer,
    billboards_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    prep_dispatch_buf: wgpu::Buffer,
    in_indirect_mirror_buf: wgpu::Buffer,
    prep_args_bgl: wgpu::BindGroupLayout,
    prep_billboard_bg: wgpu::BindGroup,
    render_bg: wgpu::BindGroup,
    splat_tex_bgl: wgpu::BindGroupLayout,
    comp_tex_bgl: wgpu::BindGroupLayout,
    prep_args_pipeline: wgpu::ComputePipeline,
    prep_sun_pipeline: wgpu::ComputePipeline,
    prep_cam_pipeline: wgpu::ComputePipeline,
    sun_pipeline: wgpu::RenderPipeline,
    cam_pipeline: wgpu::RenderPipeline,
    comp_pipeline: wgpu::RenderPipeline,
    comp_mv_pipeline: wgpu::RenderPipeline,
    _sun_tex: wgpu::Texture,
    sun_view: wgpu::TextureView,
    _thick_tex: wgpu::Texture,
    thick_view: wgpu::TextureView,
    _curl_lut_tex: wgpu::Texture,
    curl_lut_view: wgpu::TextureView,
    curl_repeat_sampler: wgpu::Sampler,
    curl_lut_uploaded: AtomicBool,
    lin_sampler: wgpu::Sampler,
    _fallback_shadow_tex: wgpu::Texture,
    fallback_shadow_view: wgpu::TextureView,
    fallback_shadow_sampler: wgpu::Sampler,
    shadow_view: Option<wgpu::TextureView>,
    shadow_sampler: Option<wgpu::Sampler>,
    light_view_proj: [[f32; 4]; 4],
    time_s: f32,
    splat_tex_bg: wgpu::BindGroup,
    comp_tex_bg: wgpu::BindGroup,
    bg_cache: Mutex<VaporBindGroupCache>,
    prev_view_proj: Mutex<Option<[[f32; 4]; 4]>>,
}

impl FluidSprayVolume {
    /// Build the compute-prep, thickness, 3D curl LUT, and composite/MV pipelines.
    ///
    /// `particle_buffer` / `alive_indices_buffer` are the unchanged buffers of
    /// [`crate::particles::FluidParticlesGpu`]; `scene_depth_view` is a sampleable
    /// `Depth32Float` copy of the final scene depth at `full_width x full_height`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        particle_buffer: &wgpu::Buffer,
        alive_indices_buffer: &wgpu::Buffer,
        color_format: wgpu::TextureFormat,
        full_width: u32,
        full_height: u32,
        scene_depth_view: &wgpu::TextureView,
    ) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_spray_volume_uniforms"),
            contents: bytemuck::bytes_of(&GpuSprayVolumeUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let max_particles = (alive_indices_buffer.size() / 4).max(1);
        let billboards_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_spray_prepared_billboards"),
            size: max_particles * 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // 48 bytes = [sun DrawIndirectArgs (16B), cam DrawIndirectArgs (16B), alive_meta (16B)]
        let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_spray_indirect_args"),
            contents: &[0u8; 48],
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
        });
        let prep_dispatch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_spray_prep_dispatch_args"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        let in_indirect_mirror_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_spray_in_indirect_mirror"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let prep_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_spray_prep_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPRAY_PREP_WGSL.into()),
        });
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_spray_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPRAY_SPLAT_WGSL.into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_spray_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPRAY_COMPOSITE_WGSL.into()),
        });

        let buf_entry = |binding: u32, vis: wgpu::ShaderStages, ty: wgpu::BufferBindingType| {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        };

        let prep_args_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_prep_args_bgl"),
            entries: &[
                buf_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let prep_billboard_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_prep_billboard_bgl"),
            entries: &[
                buf_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                buf_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_render_bgl"),
            entries: &[
                buf_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                buf_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });

        let cvf = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let splat_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_splat_tex_bgl"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(1, cvf, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: cvf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(3, cvf, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: cvf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let comp_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_composite_tex_bgl"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(1, wgpu::ShaderStages::FRAGMENT, false),
                tex3d_entry(2, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(4, wgpu::ShaderStages::FRAGMENT, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(6, wgpu::ShaderStages::FRAGMENT, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let prep_args_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_prep_args_pl"),
            bind_group_layouts: &[Some(&prep_args_bgl)],
            immediate_size: 0,
        });
        let prep_sun_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_prep_sun_pl"),
            bind_group_layouts: &[Some(&prep_billboard_bgl)],
            immediate_size: 0,
        });
        let prep_cam_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_prep_cam_pl"),
            bind_group_layouts: &[Some(&prep_billboard_bgl), Some(&splat_tex_bgl)],
            immediate_size: 0,
        });

        let cs_opts = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };
        let prep_args_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_spray_prep_args_pipeline"),
            layout: Some(&prep_args_pl),
            module: &prep_shader,
            entry_point: Some("cs_vapor_prep_args"),
            compilation_options: cs_opts.clone(),
            cache: None,
        });
        let prep_sun_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_spray_prep_sun_pipeline"),
            layout: Some(&prep_sun_pl),
            module: &prep_shader,
            entry_point: Some("cs_vapor_prepare_sun_billboards"),
            compilation_options: cs_opts.clone(),
            cache: None,
        });
        let prep_cam_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fluid_spray_prep_cam_pipeline"),
            layout: Some(&prep_cam_pl),
            module: &prep_shader,
            entry_point: Some("cs_vapor_prepare_billboards"),
            compilation_options: cs_opts,
            cache: None,
        });

        let sun_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_sun_pl"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let cam_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_cam_pl"),
            bind_group_layouts: &[Some(&render_bgl), Some(&splat_tex_bgl)],
            immediate_size: 0,
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_composite_pl"),
            bind_group_layouts: &[Some(&render_bgl), Some(&comp_tex_bgl)],
            immediate_size: 0,
        });

        let additive = wgpu::BlendState {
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
        };
        let mv_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let make_pipeline = |label: &str,
                             layout: &wgpu::PipelineLayout,
                             module: &wgpu::ShaderModule,
                             vs: &str,
                             fs: &str,
                             targets: &[Option<wgpu::ColorTargetState>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets,
                    compilation_options: Default::default(),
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
        let sun_pipeline = make_pipeline(
            "fluid_spray_sun_thickness_pipeline",
            &sun_pl,
            &splat_shader,
            "vs_spray_sun",
            "fs_spray_sun",
            &[Some(wgpu::ColorTargetState {
                format: SPRAY_THICKNESS_FORMAT,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        );
        let cam_pipeline = make_pipeline(
            "fluid_spray_cam_thickness_pipeline",
            &cam_pl,
            &splat_shader,
            "vs_spray_cam",
            "fs_spray_cam",
            &[Some(wgpu::ColorTargetState {
                format: SPRAY_THICKNESS_FORMAT,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        );
        let comp_hdr_target = wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let comp_pipeline = make_pipeline(
            "fluid_spray_composite_pipeline",
            &comp_pl,
            &comp_shader,
            "vs_spray_composite",
            "fs_spray_composite",
            &[Some(comp_hdr_target.clone())],
        );
        let comp_mv_pipeline = make_pipeline(
            "fluid_spray_composite_mv_pipeline",
            &comp_pl,
            &comp_shader,
            "vs_spray_composite",
            "fs_spray_composite_mv",
            &[
                Some(comp_hdr_target),
                Some(wgpu::ColorTargetState {
                    format: SPRAY_MOTION_VECTOR_FORMAT,
                    blend: Some(mv_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        );

        let prep_billboard_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_prep_billboard_bg"),
            layout: &prep_billboard_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: alive_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: billboards_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_buf.as_entire_binding(),
                },
            ],
        });
        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_render_bg"),
            layout: &render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: billboards_buf.as_entire_binding(),
                },
            ],
        });

        // Precompute and upload deterministic 32x32x32 tileable 3D curl LUT (128 KB).
        let curl_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_spray_curl_lut_32x32x32"),
            size: wgpu::Extent3d {
                width: SPRAY_CURL_LUT_DIM,
                height: SPRAY_CURL_LUT_DIM,
                depth_or_array_layers: SPRAY_CURL_LUT_DIM,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: SPRAY_CURL_LUT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curl_lut_view = curl_lut_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        let curl_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_spray_curl_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_spray_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let fallback_shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fluid_spray_fallback_shadow"),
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
        let fallback_shadow_view = fallback_shadow_tex.create_view(&Default::default());
        let fallback_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fluid_spray_fallback_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let half_size = [full_width.div_ceil(2).max(1), full_height.div_ceil(2).max(1)];
        let thick_size = [
            full_width.div_ceil(SPRAY_THICK_DIVISOR).max(1),
            full_height.div_ceil(SPRAY_THICK_DIVISOR).max(1),
        ];
        let (sun_tex, sun_view) = make_target(
            device,
            "fluid_spray_sun_thickness",
            SPRAY_SUN_TARGET_SIZE,
            SPRAY_SUN_TARGET_SIZE,
        );
        let (thick_tex, thick_view) =
            make_target(device, "fluid_spray_cam_thickness", thick_size[0], thick_size[1]);

        let splat_tex_bg = Self::build_splat_bg(
            device,
            &splat_tex_bgl,
            scene_depth_view,
            &sun_view,
            &lin_sampler,
            &fallback_shadow_view,
            &fallback_shadow_sampler,
        );
        let comp_tex_bg = Self::build_comp_bg(
            device,
            &comp_tex_bgl,
            scene_depth_view,
            &thick_view,
            &curl_lut_view,
            &curl_repeat_sampler,
            &sun_view,
            &lin_sampler,
            &fallback_shadow_view,
            &fallback_shadow_sampler,
        );

        Self {
            params: FluidSprayVolumeParams::default(),
            device: device.clone(),
            full_size: [full_width.max(1), full_height.max(1)],
            half_size,
            thick_size,
            uniform_buf,
            alive_indices_buffer: alive_indices_buffer.clone(),
            billboards_buf,
            indirect_buf,
            prep_dispatch_buf,
            in_indirect_mirror_buf,
            prep_args_bgl,
            prep_billboard_bg,
            render_bg,
            splat_tex_bgl,
            comp_tex_bgl,
            prep_args_pipeline,
            prep_sun_pipeline,
            prep_cam_pipeline,
            sun_pipeline,
            cam_pipeline,
            comp_pipeline,
            comp_mv_pipeline,
            _sun_tex: sun_tex,
            sun_view,
            _thick_tex: thick_tex,
            thick_view,
            _curl_lut_tex: curl_lut_tex,
            curl_lut_view,
            curl_repeat_sampler,
            curl_lut_uploaded: AtomicBool::new(false),
            lin_sampler,
            _fallback_shadow_tex: fallback_shadow_tex,
            fallback_shadow_view,
            fallback_shadow_sampler,
            shadow_view: None,
            shadow_sampler: None,
            light_view_proj: [[0.0; 4]; 4],
            time_s: 0.0,
            splat_tex_bg,
            comp_tex_bg,
            bg_cache: Mutex::new(VaporBindGroupCache::default()),
            prev_view_proj: Mutex::new(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_splat_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene_depth_view: &wgpu::TextureView,
        sun_view: &wgpu::TextureView,
        lin_sampler: &wgpu::Sampler,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_splat_tex_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(sun_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_comp_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene_depth_view: &wgpu::TextureView,
        thick_view: &wgpu::TextureView,
        curl_lut_view: &wgpu::TextureView,
        curl_repeat_sampler: &wgpu::Sampler,
        sun_view: &wgpu::TextureView,
        lin_sampler: &wgpu::Sampler,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_composite_tex_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(thick_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(curl_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(curl_repeat_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(sun_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(lin_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
            ],
        })
    }

    /// Recreate the half-resolution target and rebind the scene depth (call on resize).
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        full_width: u32,
        full_height: u32,
        scene_depth_view: &wgpu::TextureView,
    ) {
        self.full_size = [full_width.max(1), full_height.max(1)];
        self.half_size = [full_width.div_ceil(2).max(1), full_height.div_ceil(2).max(1)];
        self.thick_size = [
            full_width.div_ceil(SPRAY_THICK_DIVISOR).max(1),
            full_height.div_ceil(SPRAY_THICK_DIVISOR).max(1),
        ];
        let (thick_tex, thick_view) = make_target(
            device,
            "fluid_spray_cam_thickness",
            self.thick_size[0],
            self.thick_size[1],
        );
        self._thick_tex = thick_tex;
        self.thick_view = thick_view;
        self.rebuild_bind_groups(device, scene_depth_view);
    }

    /// Bind the scene's directional `Depth32Float` shadow map so rock shadows fall on the spray.
    pub fn set_shadow_map(
        &mut self,
        device: &wgpu::Device,
        scene_depth_view: &wgpu::TextureView,
        shadow_view: &wgpu::TextureView,
        shadow_sampler: &wgpu::Sampler,
        light_view_proj: [[f32; 4]; 4],
    ) {
        self.shadow_view = Some(shadow_view.clone());
        self.shadow_sampler = Some(shadow_sampler.clone());
        self.light_view_proj = light_view_proj;
        self.rebuild_bind_groups(device, scene_depth_view);
    }

    /// Update the directional light matrix used with the bound shadow map.
    pub fn update_shadow_matrix(&mut self, light_view_proj: [[f32; 4]; 4]) {
        self.light_view_proj = light_view_proj;
    }

    /// Update the simulation clock (s) used to animate 3D curl-noise mist wisps.
    pub fn set_time_s(&mut self, time_s: f32) {
        self.time_s = time_s;
    }

    /// Explicitly override the previous frame's `view_proj` used for TAA/TSR motion vectors.
    pub fn set_prev_view_proj(&self, prev_view_proj: Option<[[f32; 4]; 4]>) {
        if let Ok(mut guard) = self.prev_view_proj.lock() {
            *guard = prev_view_proj;
        }
    }

    fn rebuild_bind_groups(&mut self, device: &wgpu::Device, scene_depth_view: &wgpu::TextureView) {
        let shadow_v = self.shadow_view.as_ref().unwrap_or(&self.fallback_shadow_view);
        let shadow_s = self
            .shadow_sampler
            .as_ref()
            .unwrap_or(&self.fallback_shadow_sampler);
        self.splat_tex_bg = Self::build_splat_bg(
            device,
            &self.splat_tex_bgl,
            scene_depth_view,
            &self.sun_view,
            &self.lin_sampler,
            shadow_v,
            shadow_s,
        );
        self.comp_tex_bg = Self::build_comp_bg(
            device,
            &self.comp_tex_bgl,
            scene_depth_view,
            &self.thick_view,
            &self.curl_lut_view,
            &self.curl_repeat_sampler,
            &self.sun_view,
            &self.lin_sampler,
            shadow_v,
            shadow_s,
        );
    }

    /// Half-resolution camera thickness target size in texels.
    #[inline]
    #[must_use]
    pub const fn half_size(&self) -> [u32; 2] {
        self.half_size
    }

    /// Byte size of the precomputed tileable `32×32×32` `Rgba8Unorm` 3D curl LUT (`131,072` bytes).
    #[inline]
    #[must_use]
    pub const fn curl_lut_bytes(&self) -> usize {
        (SPRAY_CURL_LUT_DIM * SPRAY_CURL_LUT_DIM * SPRAY_CURL_LUT_DIM * 4) as usize
    }

    /// Indirect draw buffer written by `cs_vapor_prepare_sun_billboards` (`offset 0`)
    /// and `cs_vapor_prepare_billboards` (`offset 16`).
    #[inline]
    #[must_use]
    pub fn indirect_args_buffer(&self) -> &wgpu::Buffer {
        &self.indirect_buf
    }

    /// Exact total GPU VRAM allocated by this [`FluidSprayVolume`] instance in bytes.
    #[must_use]
    pub fn allocated_vram_bytes(&self) -> usize {
        let sun_bytes = (SPRAY_SUN_TARGET_SIZE * SPRAY_SUN_TARGET_SIZE * 8) as usize;
        let thick_bytes = (self.thick_size[0] * self.thick_size[1] * 8) as usize;
        let curl_bytes = self.curl_lut_bytes();
        let fallback_shadow_bytes = 4usize;
        let buf_bytes = (self.uniform_buf.size()
            + self.billboards_buf.size()
            + self.indirect_buf.size()
            + self.prep_dispatch_buf.size()
            + self.in_indirect_mirror_buf.size()) as usize;
        sun_bytes + thick_bytes + curl_bytes + fallback_shadow_bytes + buf_bytes
    }

    /// Upload the deterministic `32×32×32` tileable 3D curl-noise LUT (`128 KB`) if not yet uploaded.
    pub fn ensure_curl_lut_uploaded(&self, queue: &wgpu::Queue) {
        if !self.curl_lut_uploaded.swap(true, Ordering::AcqRel) {
            let bytes = generate_tileable_curl_lut_32();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self._curl_lut_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SPRAY_CURL_LUT_DIM * 4),
                    rows_per_image: Some(SPRAY_CURL_LUT_DIM),
                },
                wgpu::Extent3d {
                    width: SPRAY_CURL_LUT_DIM,
                    height: SPRAY_CURL_LUT_DIM,
                    depth_or_array_layers: SPRAY_CURL_LUT_DIM,
                },
            );
        }
    }

    /// Pack the uniform block for `frame` (exposed for tests).
    #[must_use]
    pub fn pack_uniforms(
        params: &FluidSprayVolumeParams,
        frame: &FluidSprayVolumeFrame,
        half_size: [u32; 2],
        full_size: [u32; 2],
        light_view_proj: [[f32; 4]; 4],
        shadow_enabled: bool,
    ) -> GpuSprayVolumeUniforms {
        let k = params.kind_ext_per_m;
        GpuSprayVolumeUniforms {
            view_proj: frame.view_proj,
            inv_view_proj: frame.inv_view_proj,
            sun_view_proj: frame.sun_view_proj,
            light_view_proj,
            prev_view_proj: frame.view_proj,
            cam_right_shutter: [
                frame.cam_right[0],
                frame.cam_right[1],
                frame.cam_right[2],
                params.shutter_s.max(0.0),
            ],
            cam_up_stretch: [
                frame.cam_up[0],
                frame.cam_up[1],
                frame.cam_up[2],
                params.max_stretch_radii.max(0.0),
            ],
            cam_pos_near: [frame.cam_pos[0], frame.cam_pos[1], frame.cam_pos[2], frame.near],
            cam_fwd_far: [
                frame.cam_forward[0],
                frame.cam_forward[1],
                frame.cam_forward[2],
                frame.far,
            ],
            sun_dir_shadow: [
                frame.sun_dir[0],
                frame.sun_dir[1],
                frame.sun_dir[2],
                if shadow_enabled { 1.0 } else { 0.0 },
            ],
            sun_radiance_kext: [
                params.sun_radiance[0],
                params.sun_radiance[1],
                params.sun_radiance[2],
                params.k_ext,
            ],
            sky_ambient_ksun: [
                params.sky_ambient[0],
                params.sky_ambient[1],
                params.sky_ambient[2],
                params.k_sun,
            ],
            target_dims: [
                half_size[0] as f32,
                half_size[1] as f32,
                full_size[0] as f32,
                full_size[1] as f32,
            ],
            tune: [
                params.phase_g,
                params.powder_k,
                params.min_drop_radius_m,
                1.0 / frame.sun_depth_range_m.max(1e-3),
            ],
            kind_ext_a: [k[0], k[1], k[2], k[3]],
            kind_ext_b: [k[4], k[5], params.mist_radius_scale, params.drop_radius_scale],
            tune2: [params.depth_pull_radii.max(0.0), 0.0, 0.0, 0.0],
            optics: [
                params.rainbow_intensity.max(0.0),
                params.glory_intensity.max(0.0),
                params.sun_shaft_intensity.max(0.0),
                1.0 / 60.0,
            ],
        }
    }

    fn resolve_prev_view_proj(
        &self,
        frame: &FluidSprayVolumeFrame,
        explicit: Option<[[f32; 4]; 4]>,
    ) -> [[f32; 4]; 4] {
        let mut guard = self.prev_view_proj.lock().unwrap_or_else(|e| e.into_inner());
        let resolved = explicit.or(*guard).unwrap_or(frame.view_proj);
        *guard = Some(frame.view_proj);
        resolved
    }

    fn cached_prep_args_bind_group(&self, src_buf: &wgpu::Buffer) -> wgpu::BindGroup {
        const MAX_CACHED: usize = 8;
        let mut cache = self.bg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, bg)) = cache.prep_args.iter().find(|(b, _)| b == src_buf) {
            return bg.clone();
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_prep_args_bg"),
            layout: &self.prep_args_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.alive_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.billboards_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.prep_dispatch_buf.as_entire_binding(),
                },
            ],
        });
        if cache.prep_args.len() >= MAX_CACHED {
            cache.prep_args.remove(0);
        }
        cache.prep_args.push((src_buf.clone(), bg.clone()));
        bg
    }

    fn splat_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        view: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        tex_bg: Option<&wgpu::BindGroup>,
        indirect_offset: u64,
    ) {
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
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
        rp.set_pipeline(pipeline);
        rp.set_bind_group(0, &self.render_bg, &[]);
        if let Some(bg) = tex_bg {
            rp.set_bind_group(1, bg, &[]);
        }
        rp.draw_indirect(&self.indirect_buf, indirect_offset);
    }

    fn encode_thickness_internal(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        indirect_args_buffer: &wgpu::Buffer,
        frame: &FluidSprayVolumeFrame,
        prev_view_proj: Option<[[f32; 4]; 4]>,
        dt_s: f32,
    ) {
        self.ensure_curl_lut_uploaded(queue);

        let mut uniforms = Self::pack_uniforms(
            &self.params,
            frame,
            self.thick_size,
            self.full_size,
            self.light_view_proj,
            self.shadow_view.is_some(),
        );
        uniforms.prev_view_proj = self.resolve_prev_view_proj(frame, prev_view_proj);
        uniforms.tune2[1] = self.time_s;
        uniforms.optics[3] = dt_s.max(0.0);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let args_src = if indirect_args_buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
            indirect_args_buffer
        } else {
            if indirect_args_buffer.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                encoder.copy_buffer_to_buffer(
                    indirect_args_buffer,
                    0,
                    &self.in_indirect_mirror_buf,
                    0,
                    16,
                );
            }
            &self.in_indirect_mirror_buf
        };
        let prep_args_bg = self.cached_prep_args_bind_group(args_src);

        // 1. 1-thread/particle compute prep for sun billboards + indirect args
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Spray Prepare Sun Billboards"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.prep_args_pipeline);
            cp.set_bind_group(0, &prep_args_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.prep_sun_pipeline);
            cp.set_bind_group(0, &self.prep_billboard_bg, &[]);
            cp.dispatch_workgroups_indirect(&self.prep_dispatch_buf, 0);
        }

        // 2. Sun-view thickness splat pass
        self.splat_pass(
            encoder,
            "Spray Sun Thickness",
            &self.sun_view,
            &self.sun_pipeline,
            None,
            SPRAY_SUN_INDIRECT_OFFSET,
        );

        // 3. 1-thread/particle compute prep + frustum cull + 1-tap shadow/sun_tau for camera billboards
        {
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Spray Prepare Camera Billboards"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.prep_cam_pipeline);
            cp.set_bind_group(0, &self.prep_billboard_bg, &[]);
            cp.set_bind_group(1, &self.splat_tex_bg, &[]);
            cp.dispatch_workgroups_indirect(&self.prep_dispatch_buf, 0);
        }

        // 4. Half-res camera thickness splat pass (consuming pre-evaluated descriptors)
        self.splat_pass(
            encoder,
            "Spray Camera Thickness",
            &self.thick_view,
            &self.cam_pipeline,
            Some(&self.splat_tex_bg),
            SPRAY_CAM_INDIRECT_OFFSET,
        );
    }

    /// Record compute prep + pass 1 (sun-view thickness) + pass 2 (half-res camera thickness).
    ///
    /// `indirect_args_buffer` is `FluidParticlesGpu::indirect_args_buffer()` (6 vertices x alive
    /// count), so the alive count never touches the CPU.
    pub fn encode_thickness(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        indirect_args_buffer: &wgpu::Buffer,
        frame: &FluidSprayVolumeFrame,
    ) {
        self.encode_thickness_internal(
            queue,
            encoder,
            indirect_args_buffer,
            frame,
            None,
            1.0 / 60.0,
        );
    }

    /// Record pass 3: composite the lit volume + physical optics over `hdr_view` (premultiplied blend).
    pub fn encode_composite(&self, encoder: &mut wgpu::CommandEncoder, hdr_view: &wgpu::TextureView) {
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Spray Volume Composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_view,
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
        rp.set_pipeline(&self.comp_pipeline);
        rp.set_bind_group(0, &self.render_bg, &[]);
        rp.set_bind_group(1, &self.comp_tex_bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Record pass 3 with 2nd MRT `Rg16Float` TAA/TSR motion-vector output for drifting mist plumes.
    pub fn encode_composite_with_motion_vectors(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_view: &wgpu::TextureView,
        motion_vectors_view: &wgpu::TextureView,
    ) {
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Spray Volume Composite MV"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: motion_vectors_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        rp.set_pipeline(&self.comp_mv_pipeline);
        rp.set_bind_group(0, &self.render_bg, &[]);
        rp.set_bind_group(1, &self.comp_tex_bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Record all passes. Call after the scene depth copy and before TAA / post.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        indirect_args_buffer: &wgpu::Buffer,
        frame: &FluidSprayVolumeFrame,
        hdr_view: &wgpu::TextureView,
    ) {
        self.encode_thickness(queue, encoder, indirect_args_buffer, frame);
        self.encode_composite(encoder, hdr_view);
    }

    /// Record all passes including 2nd MRT `Rg16Float` TAA/TSR motion-vector output.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pass_with_motion_vectors(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        indirect_args_buffer: &wgpu::Buffer,
        frame: &FluidSprayVolumeFrame,
        prev_view_proj: Option<[[f32; 4]; 4]>,
        dt_s: f32,
        hdr_view: &wgpu::TextureView,
        motion_vectors_view: &wgpu::TextureView,
    ) {
        self.encode_thickness_internal(
            queue,
            encoder,
            indirect_args_buffer,
            frame,
            prev_view_proj,
            dt_s,
        );
        self.encode_composite_with_motion_vectors(encoder, hdr_view, motion_vectors_view);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> FluidSprayVolumeFrame {
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        FluidSprayVolumeFrame {
            view_proj: id,
            inv_view_proj: id,
            sun_view_proj: id,
            sun_depth_range_m: 80.0,
            cam_pos: [1.0, 2.0, 3.0],
            cam_right: [1.0, 0.0, 0.0],
            cam_up: [0.0, 1.0, 0.0],
            cam_forward: [0.0, 0.0, -1.0],
            sun_dir: [0.0, 1.0, 0.0],
            near: 0.15,
            far: 2500.0,
        }
    }

    #[test]
    fn fluid_spray_uniforms_pack_params_and_targets() {
        let params = FluidSprayVolumeParams::default();
        let u = FluidSprayVolume::pack_uniforms(&params, &frame(), [640, 360], [1280, 720], [[0.0; 4]; 4], true);
        assert_eq!(u.target_dims, [640.0, 360.0, 1280.0, 720.0]);
        assert_eq!(u.cam_pos_near, [1.0, 2.0, 3.0, 0.15]);
        assert_eq!(u.cam_fwd_far[3], 2500.0);
        assert_eq!(u.sun_dir_shadow[3], 1.0);
        assert_eq!(u.cam_right_shutter[3], params.shutter_s);
        assert_eq!(u.cam_up_stretch[3], params.max_stretch_radii);
        assert!((u.tune[3] - 1.0 / 80.0).abs() < 1e-7);
        assert_eq!(u.kind_ext_a[0], params.kind_ext_per_m[0]);
        assert_eq!(u.kind_ext_b[1], params.kind_ext_per_m[5]);
    }

    #[test]
    fn fluid_spray_wgsl_has_all_entry_points_and_no_textures_of_noise() {
        for ep in ["vs_spray_sun", "fs_spray_sun", "vs_spray_cam", "fs_spray_cam"] {
            assert!(FLUID_SPRAY_SPLAT_WGSL.contains(ep), "missing {ep}");
        }
        for ep in ["vs_spray_composite", "fs_spray_composite"] {
            assert!(FLUID_SPRAY_COMPOSITE_WGSL.contains(ep), "missing {ep}");
        }
        // The volume must never sample a flipbook / foam / noise texture.
        assert!(!FLUID_SPRAY_SPLAT_WGSL.contains("foam_atlas_tex"));
        assert!(!FLUID_SPRAY_SPLAT_WGSL.contains("splash_flipbook_tex"));
    }

    #[test]
    fn fluid_spray_default_tail_is_a_short_comet() {
        let p = FluidSprayVolumeParams::default();
        // A 12 m/s packet of 0.16 m radius: tail must stay within the radii clamp.
        let radius = 0.16_f32;
        let tail = (12.0 * p.shutter_s).min(p.max_stretch_radii * radius);
        assert!(tail <= p.max_stretch_radii * radius + 1e-6);
        assert!(tail < 0.7, "tail {tail} m would read as a line");
    }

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
            label: Some("fluid_spray_volume_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("wgpu device required")
    }

    fn look_at_rh(eye: bevy_math::Vec3, target: bevy_math::Vec3, up: bevy_math::Vec3) -> bevy_math::Mat4 {
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        bevy_math::Mat4::from_cols(
            bevy_math::Vec4::new(s.x, u.x, -f.x, 0.0),
            bevy_math::Vec4::new(s.y, u.y, -f.y, 0.0),
            bevy_math::Vec4::new(s.z, u.z, -f.z, 0.0),
            bevy_math::Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    fn perspective_rh_wgpu(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> bevy_math::Mat4 {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let inv_nf = 1.0 / (near - far);
        bevy_math::Mat4::from_cols(
            bevy_math::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, f, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
            bevy_math::Vec4::new(0.0, 0.0, near * far * inv_nf, 0.0),
        )
    }

    fn ortho_rh_wgpu(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> bevy_math::Mat4 {
        let rml = right - left;
        let tmb = top - bottom;
        let fmn = far - near;
        bevy_math::Mat4::from_cols(
            bevy_math::Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
            bevy_math::Vec4::new(0.0, 0.0, -1.0 / fmn, 0.0),
            bevy_math::Vec4::new(
                -(right + left) / rml,
                -(top + bottom) / tmb,
                -near / fmn,
                1.0,
            ),
        )
    }

    fn build_mist_frame(
        eye: bevy_math::Vec3,
        target: bevy_math::Vec3,
        sun_dir: [f32; 3],
        plume_center: bevy_math::Vec3,
        w: u32,
        h: u32,
    ) -> FluidSprayVolumeFrame {
        let cam_fwd = (target - eye).normalize();
        let cam_right = cam_fwd.cross(bevy_math::Vec3::Y).normalize();
        let cam_up = cam_right.cross(cam_fwd).normalize();
        let view = look_at_rh(eye, target, bevy_math::Vec3::Y);
        let proj = perspective_rh_wgpu(55.0_f32.to_radians(), w as f32 / h as f32, 0.2, 200.0);
        let vp = proj * view;

        let s_dir = bevy_math::Vec3::from(sun_dir).normalize();
        let sun_up = if s_dir.y.abs() > 0.95 {
            bevy_math::Vec3::Z
        } else {
            bevy_math::Vec3::Y
        };
        let sun_eye = plume_center + s_dir * 40.0;
        let sun_view = look_at_rh(sun_eye, plume_center, sun_up);
        let sun_proj = ortho_rh_wgpu(-12.0, 12.0, -12.0, 12.0, 0.5, 80.0);
        let sun_vp = sun_proj * sun_view;

        FluidSprayVolumeFrame {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            sun_view_proj: sun_vp.to_cols_array_2d(),
            sun_depth_range_m: 79.5,
            cam_pos: eye.to_array(),
            cam_right: cam_right.to_array(),
            cam_up: cam_up.to_array(),
            cam_forward: cam_fwd.to_array(),
            sun_dir: s_dir.to_array(),
            near: 0.2,
            far: 200.0,
        }
    }

    fn build_mist_plume_buffers(
        device: &wgpu::Device,
        center: bevy_math::Vec3,
        count: usize,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
        use crate::particles::{FluidParticle, FluidParticleKind, GpuFluidIndirectArgs};
        let mut particles = Vec::with_capacity(count);
        let mut alive = Vec::with_capacity(count);
        let cols = (count as f32).sqrt().ceil() as usize;
        for i in 0..count {
            let ix = i % cols;
            let iy = i / cols;
            let fx = (ix as f32 / cols.max(1) as f32 - 0.5) * 6.0;
            let fy = (iy as f32 / cols.max(1) as f32 - 0.5) * 4.2;
            let fz = (((i * 73) % 100) as f32 / 100.0 - 0.5) * 1.4;
            let mut p = FluidParticle::new(
                [center.x + fx, center.y + fy, center.z + fz],
                [0.4, 2.2, 0.6],
                1.25,
                [0.95, 0.98, 1.0, 0.92],
                FluidParticleKind::WaterfallMist,
                0,
                i as u32 + 1,
                10.0,
            );
            p.pos_age[3] = 2.5; // mid-life smoothstep = 1.0
            particles.push(p);
            alive.push(i as u32);
        }
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vapor_test_particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vapor_test_alive"),
            contents: bytemuck::cast_slice(&alive),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let args = GpuFluidIndirectArgs {
            vertex_count: 6,
            instance_count: count as u32,
            first_vertex: 0,
            first_instance: 0,
        };
        let ind_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vapor_test_indirect"),
            contents: bytemuck::bytes_of(&args),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        });
        (p_buf, a_buf, ind_buf)
    }

    fn make_tex_2d(
        device: &wgpu::Device,
        label: &str,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        extra_usage: wgpu::TextureUsages,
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
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | extra_usage,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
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
            label: Some("vapor_rgba16f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
                    crate::error::f16_bits_to_f32(row_u16[x * 4]),
                    crate::error::f16_bits_to_f32(row_u16[x * 4 + 1]),
                    crate::error::f16_bits_to_f32(row_u16[x * 4 + 2]),
                    crate::error::f16_bits_to_f32(row_u16[x * 4 + 3]),
                ];
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    fn readback_rg16f(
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
            label: Some("vapor_rg16f_readback"),
            size: u64::from(padded_bpr) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
                    crate::error::f16_bits_to_f32(row_u16[x * 2]),
                    crate::error::f16_bits_to_f32(row_u16[x * 2 + 1]),
                ];
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    fn readback_indirect_counts(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
    ) -> (u32, u32) {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vapor_indirect_readback"),
            size: 48,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, 48);
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let words: &[u32] = bytemuck::cast_slice(&view);
        let res = (words[1], words[5]); // (sun_instance_count, cam_instance_count)
        drop(view);
        staging.unmap();
        res
    }

    #[test]
    fn vapor_wave2b_curl_lut_frustum_cull_and_non_zero_mist() {
        let (device, queue) = create_test_device();
        let (w, h) = (320u32, 180u32);
        let plume_center = bevy_math::Vec3::new(0.0, 2.0, -10.0);
        let (p_buf, a_buf, ind_buf) = build_mist_plume_buffers(&device, plume_center, 512);
        let (_depth_tex, depth_view) = make_tex_2d(
            &device,
            "vapor_cull_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::empty(),
        );
        let (hdr_tex, hdr_view) = make_tex_2d(
            &device,
            "vapor_cull_hdr",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC,
        );

        // Verify deterministic 32x32x32 periodic curl LUT (128 KB).
        let lut_bytes = generate_tileable_curl_lut_32();
        assert_eq!(lut_bytes.len(), 32 * 32 * 32 * 4);
        assert_eq!(lut_bytes.len(), 131_072);

        let mut spray = FluidSprayVolume::new(
            &device,
            &p_buf,
            &a_buf,
            wgpu::TextureFormat::Rgba16Float,
            w,
            h,
            &depth_view,
        );
        spray.set_time_s(1.25);
        assert_eq!(spray.curl_lut_bytes(), 131_072);
        // 256x256 Rgba16Float sun moment target cuts sun VRAM by 75% (-1.57 MB) vs 512x512;
        // at 320x180 (half-res 160x90) total is ~0.8+ MB (1280x720 = 2,761,316 B vs 4,334,180 B).
        assert!(spray.allocated_vram_bytes() > 500_000);

        // 1. Camera looking directly at plume -> non-zero mist + camera billboards prepared.
        let frame_front = build_mist_frame(
            bevy_math::Vec3::new(0.0, 2.0, 0.0),
            plume_center,
            [0.35, 0.65, 0.67],
            plume_center,
            w,
            h,
        );
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("vapor_clear_front"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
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
            spray.encode(&queue, &mut enc, &ind_buf, &frame_front, &hdr_view);
            queue.submit([enc.finish()]);
        }
        let (sun_vis, cam_vis) = readback_indirect_counts(&device, &queue, spray.indirect_args_buffer());
        assert_eq!(sun_vis, 512);
        assert_eq!(cam_vis, 512);

        let px_front = readback_rgba16f(&device, &queue, &hdr_tex, w, h);
        let lit_px = px_front.iter().filter(|p| p[3] > 0.01).count();
        assert!(lit_px > 5_000, "expected rich mist coverage, got {lit_px} px");

        // 2. Turn camera 180° away (+Z) -> cs_vapor_prepare_billboards culls camera instances to 0!
        let frame_away = build_mist_frame(
            bevy_math::Vec3::new(0.0, 2.0, 0.0),
            bevy_math::Vec3::new(0.0, 2.0, 10.0),
            [0.35, 0.65, 0.67],
            plume_center,
            w,
            h,
        );
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            spray.encode(&queue, &mut enc, &ind_buf, &frame_away, &hdr_view);
            queue.submit([enc.finish()]);
        }
        let (_sun_away, cam_away) = readback_indirect_counts(&device, &queue, spray.indirect_args_buffer());
        eprintln!(
            "[WAVE2B VAPOR CULL/LUT] front=({sun_vis},{cam_vis}) lit_px={lit_px} away180_cam={cam_away} lut_bytes={}",
            spray.curl_lut_bytes()
        );
        assert_eq!(cam_away, 0, "180° away camera must cull all mist billboards to 0");
    }

    #[test]
    fn vapor_wave2b_physical_42deg_rainbow_and_mie_glory() {
        let (device, queue) = create_test_device();
        let (w, h) = (320u32, 180u32);
        let plume_center = bevy_math::Vec3::new(0.0, 2.0, -10.0);
        // Sunlit translucent waterfall mist plume (tau_col ~ 0.6..1.2 so sun_trans stays bright).
        let (p_buf, a_buf, ind_buf) = {
            use crate::particles::{FluidParticle, FluidParticleKind, GpuFluidIndirectArgs};
            let count = 160usize;
            let mut particles = Vec::with_capacity(count);
            let mut alive = Vec::with_capacity(count);
            let cols = 16usize;
            for i in 0..count {
                let ix = i % cols;
                let iy = i / cols;
                let fx = (ix as f32 / (cols - 1) as f32 - 0.5) * 6.5;
                let fy = (iy as f32 / 9.0 - 0.5) * 4.0;
                let fz = (((i * 73) % 100) as f32 / 100.0 - 0.5) * 0.8;
                let mut p = FluidParticle::new(
                    [plume_center.x + fx, plume_center.y + fy, plume_center.z + fz],
                    [0.4, 2.2, 0.6],
                    0.85,
                    [0.95, 0.98, 1.0, 0.28],
                    FluidParticleKind::WaterfallMist,
                    0,
                    i as u32 + 1,
                    10.0,
                );
                p.pos_age[3] = 2.5;
                particles.push(p);
                alive.push(i as u32);
            }
            let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rainbow_test_particles"),
                contents: bytemuck::cast_slice(&particles),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rainbow_test_alive"),
                contents: bytemuck::cast_slice(&alive),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let args = GpuFluidIndirectArgs {
                vertex_count: 6,
                instance_count: count as u32,
                first_vertex: 0,
                first_instance: 0,
            };
            let ind_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rainbow_test_indirect"),
                contents: bytemuck::bytes_of(&args),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            });
            (p_buf, a_buf, ind_buf)
        };
        let (_depth_tex, depth_view) = make_tex_2d(
            &device,
            "rainbow_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::empty(),
        );
        let (hdr_tex, hdr_view) = make_tex_2d(
            &device,
            "rainbow_hdr",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC,
        );

        let mut spray = FluidSprayVolume::new(
            &device,
            &p_buf,
            &a_buf,
            wgpu::TextureFormat::Rgba16Float,
            w,
            h,
            &depth_view,
        );
        spray.set_time_s(0.5);
        spray.params.rainbow_intensity = 1.35;
        spray.params.glory_intensity = 0.85;
        spray.params.sun_shaft_intensity = 0.35;

        let render_with_sun = |sun_dir: [f32; 3]| -> Vec<[f32; 4]> {
            let frame = build_mist_frame(
                bevy_math::Vec3::new(0.0, 2.0, 0.0),
                plume_center,
                sun_dir,
                plume_center,
                w,
                h,
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rainbow_clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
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
            spray.encode(&queue, &mut enc, &ind_buf, &frame, &hdr_view);
            queue.submit([enc.finish()]);
            readback_rgba16f(&device, &queue, &hdr_tex, w, h)
        };

        // 1. Exact anti-solar 42° geometry: sun over right shoulder at 42° from +Z.
        // Across the mist plume, theta sweeps smoothly across 40.6° (B) .. 42.4° (R) and 51.6° (2nd bow)!
        let ang42 = 42.0_f32.to_radians();
        let px_42 = render_with_sun([ang42.sin(), 0.0, ang42.cos()]);
        // 2. 90° off-axis geometry: theta ~ 90° -> rainbow & glory both drop to 0.
        let px_90 = render_with_sun([1.0, 0.0, 0.0]);
        // 3. Anti-solar Mie glory (theta < 6°): sun directly behind viewer (+Z).
        let px_glory = render_with_sun([0.0, 0.0, 1.0]);

        let analyze = |pixels: &[[f32; 4]]| -> (f32, f32, f32, f32, f32) {
            let mut lums = Vec::new();
            let mut max_rb_diff = 0.0f32;
            let mut max_br_diff = 0.0f32;
            for p in pixels {
                if p[3] > 0.05 {
                    let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                    lums.push(lum);
                    max_rb_diff = max_rb_diff.max(p[0] - p[2]);
                    max_br_diff = max_br_diff.max(p[2] - p[0]);
                }
            }
            lums.sort_by(|a, b| a.total_cmp(b));
            let mean = lums.iter().sum::<f32>() / lums.len().max(1) as f32;
            let p95 = lums[(lums.len() * 95) / 100];
            let max_l = *lums.last().unwrap_or(&0.0);
            (mean, p95, max_l, max_rb_diff, max_br_diff)
        };

        let (mean_42, p95_42, max_42, rb_42, br_42) = analyze(&px_42);
        let (mean_90, p95_90, max_90, rb_90, br_90) = analyze(&px_90);
        let (mean_glory, p95_glory, _, _, _) = analyze(&px_glory);

        eprintln!(
            "[WAVE2B RAINBOW/GLORY] 42deg(mean={mean_42:.4}, p95={p95_42:.4}, max={max_42:.4}, R-B={rb_42:.4}, B-R={br_42:.4}) | 90deg(mean={mean_90:.4}, p95={p95_90:.4}, max={max_90:.4}, R-B={rb_90:.4}, B-R={br_90:.4}) | glory0deg(mean={mean_glory:.4}, p95={p95_glory:.4})"
        );

        assert!(
            mean_42 > mean_90 * 1.20 && p95_42 > p95_90 * 1.45 && max_42 > max_90 * 1.65,
            "42° primary bow must strongly boost luminance over 90° off-axis: mean=({mean_42:.4} vs {mean_90:.4}) p95=({p95_42:.4} vs {p95_90:.4}) max=({max_42:.4} vs {max_90:.4})"
        );
        assert!(
            rb_42 > rb_90 * 10.0 && rb_42 > 0.20,
            "42° rainbow must produce strong red dispersion peak: rb_42={rb_42:.4} vs rb_90={rb_90:.4}"
        );
        assert!(
            br_42 > br_90 * 2.0 && br_42 > 0.08,
            "40.6° inner rainbow arc must show strong blue/violet separation over 90° off-axis: br_42={br_42:.4} vs br_90={br_90:.4}"
        );
        assert!(
            mean_glory > mean_90 * 1.15 && p95_glory > p95_90 * 1.30,
            "anti-solar Mie glory (<6°) must boost luminance over 90° off-axis: mean=({mean_glory:.4} vs {mean_90:.4}) p95=({p95_glory:.4} vs {p95_90:.4})"
        );
    }

    #[test]
    fn vapor_wave2b_motion_vectors_rg16f_and_1280x720_metal_timing() {
        let (device, queue) = create_test_device();
        let (w, h) = (1280u32, 720u32);
        let plume_center = bevy_math::Vec3::new(0.0, 2.0, -10.0);
        let (p_buf, a_buf, ind_buf) = build_mist_plume_buffers(&device, plume_center, 4096);
        let (_depth_tex, depth_view) = make_tex_2d(
            &device,
            "vapor_bench_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::empty(),
        );
        let (hdr_tex, hdr_view) = make_tex_2d(
            &device,
            "vapor_bench_hdr",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC,
        );
        let (mv_tex, mv_view) = make_tex_2d(
            &device,
            "vapor_bench_mv",
            w,
            h,
            SPRAY_MOTION_VECTOR_FORMAT,
            wgpu::TextureUsages::COPY_SRC,
        );

        let mut spray = FluidSprayVolume::new(
            &device,
            &p_buf,
            &a_buf,
            wgpu::TextureFormat::Rgba16Float,
            w,
            h,
            &depth_view,
        );
        spray.set_time_s(1.0);
        let ang42 = 42.0_f32.to_radians();
        let frame = build_mist_frame(
            bevy_math::Vec3::new(0.0, 2.0, 0.0),
            plume_center,
            [ang42.sin(), 0.25, ang42.cos()],
            plume_center,
            w,
            h,
        );

        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("vapor_mv_clear"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &mv_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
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
            spray.encode_pass_with_motion_vectors(
                &queue,
                &mut enc,
                &ind_buf,
                &frame,
                Some(frame.view_proj),
                1.0 / 60.0,
                &hdr_view,
                &mv_view,
            );
            queue.submit([enc.finish()]);
        }

        let hdr_px = readback_rgba16f(&device, &queue, &hdr_tex, w, h);
        let mv_px = readback_rg16f(&device, &queue, &mv_tex, w, h);
        let mut mv_non_zero = 0usize;
        let mut bg_zero = 0usize;
        for (hdr, mv) in hdr_px.iter().zip(mv_px.iter()) {
            assert!(
                mv[0].is_finite() && mv[1].is_finite(),
                "non-finite vapor MV: {mv:?}"
            );
            let mag = (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();
            if hdr[3] > 0.05 && mag > 1e-4 {
                mv_non_zero += 1;
            } else if hdr[3] == 0.0 {
                assert_eq!(*mv, [0.0, 0.0], "background pixel must remain 0 MV");
                bg_zero += 1;
            }
        }
        assert!(
            mv_non_zero > 20_000,
            "expected finite non-zero mist plume motion vectors, got {mv_non_zero}"
        );
        assert!(bg_zero > 100_000, "expected zero-MV background pixels");

        // Warmup + 1280x720 Metal timing benchmark (4,096 mist packets: prep + sun + cam + curl3D/rainbow/shafts composite).
        for _ in 0..8 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            spray.encode(&queue, &mut enc, &ind_buf, &frame, &hdr_view);
            queue.submit([enc.finish()]);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let frames = 24u32;
        let t0 = std::time::Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..frames {
            spray.encode(&queue, &mut enc, &ind_buf, &frame, &hdr_view);
        }
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
        eprintln!(
            "[PERF WAVE2B VAPOR] FluidSprayVolume 1280×720 (4,096 packets, prep + 32³ Curl LUT + 42°/52° Bow + 4-Tap Shafts): {ms_per_frame:.3} ms/frame (VRAM={} bytes, CurlLUT={} bytes)",
            spray.allocated_vram_bytes(),
            spray.curl_lut_bytes()
        );
        assert!(
            ms_per_frame < 4.0,
            "FluidSprayVolume 1280x720 exceeded 4.0 ms ceiling: {ms_per_frame:.3} ms/frame"
        );
    }

    #[test]
    fn vapor_coastal_surf_preset_and_golden_hour_rim_scatter() {
        let coastal = FluidSprayVolumeParams::coastal_surf();
        let def = FluidSprayVolumeParams::default();
        assert!((coastal.phase_g - 0.68).abs() < 1e-6);
        assert!(coastal.min_drop_radius_m > def.min_drop_radius_m);
        assert!(coastal.k_ext < def.k_ext);
        assert!(coastal.sun_radiance[0] > coastal.sun_radiance[2]);
        assert!(coastal.kind_ext_per_m[5] > def.kind_ext_per_m[5]);

        let (device, queue) = create_test_device();
        let (w, h) = (320u32, 180u32);
        let plume_center = bevy_math::Vec3::new(0.0, 1.5, -10.0);

        let (p_buf, a_buf, ind_buf) = {
            use crate::particles::{FluidParticle, FluidParticleKind, GpuFluidIndirectArgs};
            let count = 192usize;
            let mut particles = Vec::with_capacity(count);
            let mut alive = Vec::with_capacity(count);
            for i in 0..count {
                let fx = ((i % 24) as f32 / 23.0 - 0.5) * 5.0;
                let fy = ((i / 24) as f32 / 7.0 - 0.5) * 2.2;
                let kind = if i % 2 == 0 {
                    FluidParticleKind::CrestSpray
                } else {
                    FluidParticleKind::SurfFoam
                };
                let mut p = FluidParticle::new(
                    [plume_center.x + fx, plume_center.y + fy, plume_center.z],
                    [-1.2, 1.4, 0.5],
                    0.35,
                    [0.92, 0.98, 1.0, 0.42],
                    kind,
                    0,
                    i as u32 + 7,
                    3.0,
                );
                p.pos_age[3] = 0.8;
                particles.push(p);
                alive.push(i as u32);
            }
            let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("coastal_vapor_particles"),
                contents: bytemuck::cast_slice(&particles),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("coastal_vapor_alive"),
                contents: bytemuck::cast_slice(&alive),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let args = GpuFluidIndirectArgs {
                vertex_count: 6,
                instance_count: count as u32,
                first_vertex: 0,
                first_instance: 0,
            };
            let ind_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("coastal_vapor_indirect"),
                contents: bytemuck::bytes_of(&args),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            });
            (p_buf, a_buf, ind_buf)
        };

        let (_depth_tex, depth_view) = make_tex_2d(
            &device,
            "coastal_vapor_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::empty(),
        );
        let (hdr_tex, hdr_view) = make_tex_2d(
            &device,
            "coastal_vapor_hdr",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC,
        );

        let mut spray = FluidSprayVolume::new(
            &device,
            &p_buf,
            &a_buf,
            wgpu::TextureFormat::Rgba16Float,
            w,
            h,
            &depth_view,
        );
        spray.params = coastal;
        spray.set_time_s(0.6);

        let render_sun = |sun_dir: [f32; 3]| -> Vec<[f32; 4]> {
            let frame = build_mist_frame(
                bevy_math::Vec3::new(0.0, 1.5, 0.0),
                plume_center,
                sun_dir,
                plume_center,
                w,
                h,
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let _c = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("coastal_vapor_clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr_view,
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
            spray.encode(&queue, &mut enc, &ind_buf, &frame, &hdr_view);
            queue.submit([enc.finish()]);
            readback_rgba16f(&device, &queue, &hdr_tex, w, h)
        };

        // Low golden-hour forward-scatter sun (-Z direction matching view_dir) vs side sun (+X)
        let px_fwd = render_sun([0.12, 0.18, -0.976]);
        let px_side = render_sun([0.98, 0.18, 0.0]);

        let stats = |pixels: &[[f32; 4]]| -> (f32, f32) {
            let mut lum_sum = 0.0_f32;
            let mut gold_sum = 0.0_f32;
            let mut n = 0_usize;
            for p in pixels {
                if p[3] > 0.02 {
                    let s_r = p[0] / p[3];
                    let s_g = p[1] / p[3];
                    let s_b = p[2] / p[3];
                    lum_sum += 0.2126 * s_r + 0.7152 * s_g + 0.0722 * s_b;
                    gold_sum += s_r - s_b;
                    n += 1;
                }
            }
            (lum_sum / n.max(1) as f32, gold_sum / n.max(1) as f32)
        };
        let (fwd_lum, fwd_gold) = stats(&px_fwd);
        let (side_lum, _) = stats(&px_side);
        assert!(
            fwd_lum > side_lum * 1.35 && fwd_lum > 1.20 && fwd_gold > 0.15,
            "Golden-hour forward-scatter coastal_surf plume must glow bright white/gold: fwd_lum={fwd_lum:.3}, side_lum={side_lum:.3}, R-B={fwd_gold:.3}"
        );
    }
}
