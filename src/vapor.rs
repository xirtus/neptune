// SPDX-License-Identifier: MPL-2.0
//! Waterfall spray drawn as one lit volume instead of sprites (issue #3, item 7).
//!
//! Borrows the particle and alive-index buffers of [`crate::particles::FluidParticlesGpu`]
//! unchanged (same 64-byte record, same `draw_indirect` instancing) and replaces the per-sprite
//! shading with three order-independent passes:
//!
//! 1. **Sun-view thickness** (`512 x 512`, `Rgba16Float`, additive): every packet is splatted as a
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

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Side length in texels of the square sun-view thickness target.
pub const SPRAY_SUN_TARGET_SIZE: u32 = 512;

/// Format of both thickness targets (filterable, blendable, 4 x f16).
pub const SPRAY_THICKNESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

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

/// 448-byte uniform block shared by all three spray-volume passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSprayVolumeUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    sun_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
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
}

const _: () = assert!(std::mem::size_of::<GpuSprayVolumeUniforms>() == 448);

/// Sun-view and camera-view thickness splat shader.
///
/// Entry points: `vs_spray_sun` / `fs_spray_sun` and `vs_spray_cam` / `fs_spray_cam`.
pub const FLUID_SPRAY_SPLAT_WGSL: &str = r#"
struct SprayU {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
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
};

struct FluidParticle {
    pos_age: vec4<f32>,
    vel_size: vec4<f32>,
    color_alpha: vec4<f32>,
    kind_seed: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SprayU;
@group(0) @binding(1) var<storage, read> particles: array<FluidParticle>;
@group(0) @binding(2) var<storage, read> alive_indices: array<u32>;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var sun_tau_tex: texture_2d<f32>;
@group(1) @binding(2) var lin_samp: sampler;
@group(1) @binding(3) var shadow_map_tex: texture_depth_2d;
@group(1) @binding(4) var shadow_samp: sampler_comparison;

const KIND_MIST: u32 = 0u;
const FLAG_ALIVE: u32 = 131072u;
const LIFE_MS_MASK: u32 = 65535u;
// Quad half-extent in Gaussian sigmas; the footprint is cut (and offset to zero) there.
const SUPPORT_SIGMAS: f32 = 2.5;
const GAUSS_CUT: f32 = 0.0439369; // exp(-0.5 * 2.5^2)
// Stored view depth is scaled so tau * depth stays well inside f16 range.
const DEPTH_STORE_SCALE: f32 = 0.01;

struct Packet {
    center: vec3<f32>,
    vel: vec3<f32>,
    sigma: f32,    // Gaussian sigma of the packet (m)
    radius: f32,   // nominal packet radius (m)
    tau0: f32,     // peak optical thickness through the packet centre
    ok: bool,
};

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

fn kind_ext(kind: u32) -> f32 {
    if (kind < 4u) {
        return u.kind_ext_a[kind];
    }
    if (kind < 6u) {
        return u.kind_ext_b[kind - 4u];
    }
    return u.kind_ext_a.y;
}

// Shared packet model for both views: radius, opacity envelope and peak thickness per kind.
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
        // Mist packets grow as they age (same growth law the sprite path uses) and thin out
        // with the inverse of their cross-section so a puff keeps its water mass.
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
    // Chord through the packet ~ its radius; extinction per metre is per kind.
    pk.tau0 = kind_ext(kind) * radius * envelope;
    pk.ok = pk.tau0 > 1e-5;
    return pk;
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
    let pk = load_packet(inst_idx);
    if (!pk.ok) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.local = quad;
        out.tau_z = vec2<f32>(0.0);
        return out;
    }
    let sun = normalize(u.sun_dir_shadow.xyz);
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sun.y) > 0.96);
    let s_right = normalize(cross(up_ref, sun));
    let s_up = cross(sun, s_right);
    let ext = pk.sigma * SUPPORT_SIGMAS;
    let world = pk.center + (s_right * quad.x + s_up * quad.y) * ext;
    let clip = u.sun_view_proj * vec4<f32>(world, 1.0);
    let center_clip = u.sun_view_proj * vec4<f32>(pk.center, 1.0);
    out.clip_pos = vec4<f32>(clip.xy, clamp(center_clip.z, 0.0, 1.0), 1.0);
    out.local = quad * SUPPORT_SIGMAS;
    out.tau_z = vec2<f32>(pk.tau0, clamp(center_clip.z, 0.0, 1.0));
    return out;
}

@fragment
fn fs_spray_sun(in: SunOut) -> @location(0) vec4<f32> {
    let g = max(exp(-0.5 * dot(in.local, in.local)) - GAUSS_CUT, 0.0);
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
    let pk = load_packet(inst_idx);
    out.local = vec2<f32>(0.0);
    out.shape = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    out.light = vec3<f32>(1.0, 1.0, 1.0);
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    if (!pk.ok) {
        return out;
    }
    let cam_right = u.cam_right_shutter.xyz;
    let cam_up = u.cam_up_stretch.xyz;
    let view_depth = dot(pk.center - u.cam_pos_near.xyz, u.cam_fwd_far.xyz);
    let ext = pk.sigma * SUPPORT_SIGMAS;
    // Never let billboard corners cross behind the near plane (prevents sky wedge clipping)
    // and dissolve mist packets cleanly as the lens enters the plunge bowl.
    if (view_depth < u.cam_pos_near.w + ext * 1.05) {
        return out;
    }
    let near_fade = smoothstep(ext * 1.05 + 0.5, ext * 1.65 + 4.5, view_depth);

    let vel2 = vec2<f32>(dot(pk.vel, cam_right), dot(pk.vel, cam_up));
    let speed2 = length(vel2);
    let dir2 = select(vec2<f32>(0.0, -1.0), vel2 / max(speed2, 1e-4), speed2 > 0.05);
    let tail = min(speed2 * u.cam_right_shutter.w, u.cam_up_stretch.w * pk.radius);
    let axis_a = cam_right * dir2.x + cam_up * dir2.y;
    let axis_b = cam_up * dir2.x - cam_right * dir2.y;
    let lx = mix(-(ext + tail), ext, quad.x * 0.5 + 0.5);
    let ly = quad.y * ext;
    let world = pk.center + axis_a * lx + axis_b * ly;
    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.local = vec2<f32>(lx, ly);

    // Smearing the same water over a longer footprint must not add thickness: scale the peak by
    // the area ratio of the round Gaussian to the tapered capsule (mean taper = 0.65).
    let area_round = 6.2831853 * pk.sigma * pk.sigma;
    let area_tail = tail * pk.sigma * 2.5066283 * 0.65;
    let conserve = area_round / (area_round + area_tail);
    out.shape = vec4<f32>(pk.sigma, tail, pk.tau0 * conserve * near_fade, view_depth);

    // Self-shadow from the sun-view moments: how much of the column lies between this packet
    // and the sun. The column's depth distribution is modelled by its mean and deviation.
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
            // Two-octave multiple-scattering transmittance: light keeps leaking deep into spray.
            sun_trans = 0.7 * exp(-tau_front) + 0.3 * exp(-0.25 * tau_front);
        }
    }

    // Terrain / prop shadow from the scene's directional shadow map, one tap per packet.
    var shadow_vis = 1.0;
    if (u.sun_dir_shadow.w > 0.5) {
        let lc = u.light_view_proj * vec4<f32>(pk.center, 1.0);
        let ln = lc.xyz / max(lc.w, 1e-5);
        let luv = vec2<f32>(ln.x * 0.5 + 0.5, 0.5 - ln.y * 0.5);
        if (luv.x > 0.0 && luv.x < 1.0 && luv.y > 0.0 && luv.y < 1.0 && ln.z > 0.0 && ln.z < 1.0) {
            shadow_vis = textureSampleCompareLevel(shadow_map_tex, shadow_samp, luv, ln.z - 0.0025);
        }
    }
    out.light = vec3<f32>(sun_trans, shadow_vis, pk.radius);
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
    let g = max(exp(-0.5 * dot(d, d)) - GAUSS_CUT, 0.0);
    let taper = mix(1.0, 0.30, clamp(-in.local.x / max(tail, 1e-4), 0.0, 1.0));

    // Depth test against the full-resolution scene depth at this half-res texel's anchor pixel.
    let full = vec2<i32>(u.target_dims.zw);
    let pix = clamp(vec2<i32>(in.clip_pos.xy) * 2, vec2<i32>(0), full - vec2<i32>(1));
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

/// Full-screen composite shader. Entry points: `vs_spray_composite` / `fs_spray_composite`.
pub const FLUID_SPRAY_COMPOSITE_WGSL: &str = r#"
struct SprayU {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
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
};

@group(0) @binding(0) var<uniform> u: SprayU;
@group(1) @binding(0) var scene_depth_tex: texture_depth_2d;
@group(1) @binding(1) var thickness_tex: texture_2d<f32>;

const DEPTH_STORE_SCALE: f32 = 0.01;

struct CompOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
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

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

@fragment
fn fs_spray_composite(in: CompOut) -> @location(0) vec4<f32> {
    let full = vec2<i32>(u.target_dims.zw);
    let half = vec2<i32>(u.target_dims.xy);
    let pix = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), full - vec2<i32>(1));
    let lin = linear_depth(textureLoad(scene_depth_tex, pix, 0));

    // Depth-aware 2x2 upsample: bilinear weights times closeness of the depth each half-res
    // texel was tested against to this pixel's own depth, so spray never bleeds over a rock edge.
    let hp = in.clip_pos.xy * 0.5 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(hp));
    let f = fract(hp);
    let tol = 0.15 + 0.02 * lin;
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let off = vec2<i32>(i & 1, i >> 1);
        let c = clamp(base + off, vec2<i32>(0), half - vec2<i32>(1));
        let wb = mix(1.0 - f.x, f.x, f32(off.x)) * mix(1.0 - f.y, f.y, f32(off.y));
        let anchor = clamp(c * 2, vec2<i32>(0), full - vec2<i32>(1));
        let dn = linear_depth(textureLoad(scene_depth_tex, anchor, 0));
        let dd = (dn - lin) / tol;
        let w = (wb + 0.02) / (1.0 + dd * dd);
        acc = acc + textureLoad(thickness_tex, c, 0) * w;
        wsum = wsum + w;
    }
    let s = acc / max(wsum, 1e-5);
    let tau_cam = s.r * u.sun_radiance_kext.w;
    if (tau_cam < 0.002) {
        discard;
    }
    let inv_tau = 1.0 / max(s.r, 1e-5);
    let mean_depth = s.g * inv_tau / DEPTH_STORE_SCALE;
    let sun_trans = clamp(s.b * inv_tau, 0.0, 1.0);
    let shadow_vis = clamp(s.a * inv_tau, 0.0, 1.0);

    // View ray & reconstructed 3D world-space plume centroid for animated curl-noise wisps.
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let view_dir = normalize(far_h.xyz / far_h.w - u.cam_pos_near.xyz);
    let ray_t = mean_depth / max(dot(view_dir, u.cam_fwd_far.xyz), 0.1);
    let world_pos = u.cam_pos_near.xyz + view_dir * ray_t;

    // Suprasurfer elemental 3D curl-swirled vapor: billows upward & radially outward from the plunge line.
    // Smooth single-fold curl at 0.24/m avoids amplifying Rgba16Float mean_depth steps into contour rings up close!
    let time_s = u.tune2.y;
    let q_base = world_pos * 0.24 + vec3<f32>(0.0, -time_s * 0.52, -time_s * 0.36);
    let wx = vnoise3(q_base * 0.65 + vec3<f32>(3.1, 7.4, 1.9)) - 0.5;
    let wy = vnoise3(q_base * 0.65 + vec3<f32>(11.7, 2.3, 8.6)) - 0.5;
    let wz = vnoise3(q_base * 0.65 + vec3<f32>(5.9, 14.2, 4.1)) - 0.5;
    let curl_macro = vec3<f32>(wy - wz, wz - wx, wx - wy) * 0.92;
    let q_swirl = q_base + curl_macro;
    let n_coarse = vnoise3(q_swirl);
    let n_detail = vnoise3(q_swirl * 1.85 + vec3<f32>(7.3, -time_s * 0.72, -time_s * 0.42));
    let wisp_fbm = 0.65 * n_coarse + 0.35 * n_detail;
    // Silky rolling wisps: dense sunlit elemental vapor cores alternating with translucent swirling eddies.
    let wisp_mod = mix(0.38, 1.42, smoothstep(0.18, 0.84, wisp_fbm));

    // Soft-knee optical depth cap (<= 0.78) so plunge-base vapor reads as rich rolling elemental steam/spray
    // mixing with the water (peak opacity <= 0.66) without turning into a solid opaque milk wall.
    let tau_knee = 0.78 * (1.0 - exp(-tau_cam / 0.78));
    let tau_soft = min(tau_knee * wisp_mod, 0.82);
    let occl = clamp((lin - mean_depth) / max(0.35, 0.01 * mean_depth) + 1.0, 0.0, 1.0);
    let opacity = min((1.0 - exp(-tau_soft)) * occl, 0.66);

    // View ray for the phase function.
    let sun = normalize(u.sun_dir_shadow.xyz);
    let cos_t = dot(view_dir, sun);
    let g = u.tune.x;
    let hg = clamp((1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_t, 1e-3), 1.5), 0.0, 3.0);
    // Multiple scattering washes the lobe out: only thin spray keeps the forward peak.
    let phase = mix(1.0, hg, 0.42 * exp(-0.5 * tau_soft));
    // Powder term: thin spray scatters little toward the eye, thick spray saturates to white.
    let powder = 1.0 - exp(-u.tune.y * tau_soft);
    let sun_lit = u.sun_radiance_kext.rgb * sun_trans * shadow_vis * phase * mix(0.72, 1.06, powder);
    // Sky light + subtle turquoise plunge-pool bounce tint on shaded vapor undersides for real water-vapor mixing!
    let sky_lit = u.sky_ambient_ksun.rgb * mix(0.72, 1.0, exp(-0.35 * tau_soft)) * mix(0.80, 1.0, sun_trans);
    let pool_bounce = vec3<f32>(0.10, 0.32, 0.38) * (1.0 - sun_trans) * 0.45;
    let albedo = mix(vec3<f32>(0.84, 0.95, 0.98), vec3<f32>(0.98, 0.99, 1.0), clamp(sun_trans * 0.65 + n_detail * 0.35, 0.0, 1.0));
    let col = albedo * (sun_lit + sky_lit + pool_bounce);
    return vec4<f32>(col * opacity, opacity);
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

/// Sun-view thickness + half-res camera thickness + composite for waterfall spray particles.
#[derive(Debug)]
pub struct FluidSprayVolume {
    /// Tunables; edit freely between frames.
    pub params: FluidSprayVolumeParams,
    full_size: [u32; 2],
    half_size: [u32; 2],
    uniform_buf: wgpu::Buffer,
    particle_bg: wgpu::BindGroup,
    splat_tex_bgl: wgpu::BindGroupLayout,
    comp_tex_bgl: wgpu::BindGroupLayout,
    sun_pipeline: wgpu::RenderPipeline,
    cam_pipeline: wgpu::RenderPipeline,
    comp_pipeline: wgpu::RenderPipeline,
    _sun_tex: wgpu::Texture,
    sun_view: wgpu::TextureView,
    _thick_tex: wgpu::Texture,
    thick_view: wgpu::TextureView,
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
}

impl FluidSprayVolume {
    /// Build the three pipelines and both thickness targets.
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
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_spray_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPRAY_SPLAT_WGSL.into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_spray_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPRAY_COMPOSITE_WGSL.into()),
        });

        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let particle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_particle_bgl"),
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
                storage_entry(1),
                storage_entry(2),
            ],
        });
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let splat_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid_spray_splat_tex_bgl"),
            entries: &[
                tex_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                tex_entry(1, vf, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(3, vf, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: vf,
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
            ],
        });

        let sun_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_sun_pl"),
            bind_group_layouts: &[Some(&particle_bgl)],
            immediate_size: 0,
        });
        let cam_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_cam_pl"),
            bind_group_layouts: &[Some(&particle_bgl), Some(&splat_tex_bgl)],
            immediate_size: 0,
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid_spray_composite_pl"),
            bind_group_layouts: &[Some(&particle_bgl), Some(&comp_tex_bgl)],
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
        let make_pipeline = |label: &str,
                             layout: &wgpu::PipelineLayout,
                             module: &wgpu::ShaderModule,
                             vs: &str,
                             fs: &str,
                             format: wgpu::TextureFormat,
                             blend: wgpu::BlendState| {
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
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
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
            SPRAY_THICKNESS_FORMAT,
            additive,
        );
        let cam_pipeline = make_pipeline(
            "fluid_spray_cam_thickness_pipeline",
            &cam_pl,
            &splat_shader,
            "vs_spray_cam",
            "fs_spray_cam",
            SPRAY_THICKNESS_FORMAT,
            additive,
        );
        let comp_pipeline = make_pipeline(
            "fluid_spray_composite_pipeline",
            &comp_pl,
            &comp_shader,
            "vs_spray_composite",
            "fs_spray_composite",
            color_format,
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );

        let particle_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fluid_spray_particle_bg"),
            layout: &particle_bgl,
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
            ],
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
        let (sun_tex, sun_view) = make_target(
            device,
            "fluid_spray_sun_thickness",
            SPRAY_SUN_TARGET_SIZE,
            SPRAY_SUN_TARGET_SIZE,
        );
        let (thick_tex, thick_view) =
            make_target(device, "fluid_spray_cam_thickness", half_size[0], half_size[1]);

        let splat_tex_bg = Self::build_splat_bg(
            device,
            &splat_tex_bgl,
            scene_depth_view,
            &sun_view,
            &lin_sampler,
            &fallback_shadow_view,
            &fallback_shadow_sampler,
        );
        let comp_tex_bg = Self::build_comp_bg(device, &comp_tex_bgl, scene_depth_view, &thick_view);

        Self {
            params: FluidSprayVolumeParams::default(),
            full_size: [full_width.max(1), full_height.max(1)],
            half_size,
            uniform_buf,
            particle_bg,
            splat_tex_bgl,
            comp_tex_bgl,
            sun_pipeline,
            cam_pipeline,
            comp_pipeline,
            _sun_tex: sun_tex,
            sun_view,
            _thick_tex: thick_tex,
            thick_view,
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

    fn build_comp_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene_depth_view: &wgpu::TextureView,
        thick_view: &wgpu::TextureView,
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
        let (thick_tex, thick_view) = make_target(
            device,
            "fluid_spray_cam_thickness",
            self.half_size[0],
            self.half_size[1],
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

    fn rebuild_bind_groups(&mut self, device: &wgpu::Device, scene_depth_view: &wgpu::TextureView) {
        self.splat_tex_bg = Self::build_splat_bg(
            device,
            &self.splat_tex_bgl,
            scene_depth_view,
            &self.sun_view,
            &self.lin_sampler,
            self.shadow_view.as_ref().unwrap_or(&self.fallback_shadow_view),
            self.shadow_sampler.as_ref().unwrap_or(&self.fallback_shadow_sampler),
        );
        self.comp_tex_bg =
            Self::build_comp_bg(device, &self.comp_tex_bgl, scene_depth_view, &self.thick_view);
    }

    /// Half-resolution camera thickness target size in texels.
    #[inline]
    #[must_use]
    pub const fn half_size(&self) -> [u32; 2] {
        self.half_size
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
        }
    }

    fn splat_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        view: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        tex_bg: Option<&wgpu::BindGroup>,
        indirect_args_buffer: &wgpu::Buffer,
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
        rp.set_bind_group(0, &self.particle_bg, &[]);
        if let Some(bg) = tex_bg {
            rp.set_bind_group(1, bg, &[]);
        }
        rp.draw_indirect(indirect_args_buffer, 0);
    }

    /// Record pass 1 (sun-view thickness) and pass 2 (half-res camera thickness).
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
        let mut uniforms = Self::pack_uniforms(
            &self.params,
            frame,
            self.half_size,
            self.full_size,
            self.light_view_proj,
            self.shadow_view.is_some(),
        );
        uniforms.tune2[1] = self.time_s;
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.splat_pass(
            encoder,
            "Spray Sun Thickness",
            &self.sun_view,
            &self.sun_pipeline,
            None,
            indirect_args_buffer,
        );
        self.splat_pass(
            encoder,
            "Spray Camera Thickness",
            &self.thick_view,
            &self.cam_pipeline,
            Some(&self.splat_tex_bg),
            indirect_args_buffer,
        );
    }

    /// Record pass 3: composite the lit volume over `hdr_view` (premultiplied blend).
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
        rp.set_bind_group(0, &self.particle_bg, &[]);
        rp.set_bind_group(1, &self.comp_tex_bg, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Record all three passes. Call after the scene depth copy and before TAA / post.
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
}
