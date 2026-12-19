//! Hardware ray-traced ocean shadows and reflections (`wgpu_ray_query`).
//!
//! Idea credit: Gelatin-native's `rt-shaders` (MIT, Ian Cadle) showed that a portable
//! `enable wgpu_ray_query;` path can sit beside a raster renderer: keep the screen-space result
//! where it is confident and trace a real ray where it is not. This module is Neptune's own
//! implementation of that idea for water; no Gelatin code is copied.
//!
//! What it adds to [`crate::InfiniteOceanRenderer`] when a host binds its scene TLAS:
//!
//! - **Scene shadows on the water.** One or more sun rays per pixel (soft penumbra from the sun's
//!   angular radius) dim the sun glint, glitter, subsurface glow and diffuse sun on water that a
//!   cliff, pier or rock shades. The raster-only path has no scene shadows at all.
//! - **Hybrid reflections.** Where `reflect_bank` screen-space reflection missed (off-screen,
//!   disoccluded, or beyond its 140 m range), a hardware reflection ray finds the real occluder.
//!   An on-screen hit reuses the scene colour; an off-screen hit is shaded from a per-instance
//!   albedo palette, lit by sky ambient plus a second sun ray, and hazed by distance.
//!
//! The host owns the TLAS (Neptune stays engine-agnostic). `TlasInstance::custom_data` indexes
//! the albedo palette passed to [`crate::InfiniteOceanRenderer::bind_ray_traced_scene`].

use bytemuck::{Pod, Zeroable};

/// Marker that opens the replaceable ray-query hook region in `OCEAN_RENDER_WGSL`.
pub(crate) const RT_REGION_BEGIN: &str = "// @@NEPTUNE_RT_BEGIN";
/// Marker that closes the replaceable ray-query hook region in `OCEAN_RENDER_WGSL`.
pub(crate) const RT_REGION_END: &str = "// @@NEPTUNE_RT_END";

/// Real ray-query implementations of the `rt_sun_visibility` / `rt_reflection` hooks.
pub(crate) const OCEAN_RT_WGSL: &str = r#"
struct OceanRtParams {
    // x = tan(sun angular radius), y = shadow max distance m, z = reflection max distance m, w = shadow strength
    shadow: vec4<f32>,
    // x = shadows on, y = reflections on, z = palette length, w = ray origin bias m
    flags: vec4<f32>,
    // x = shadow rays per pixel (1..4), y = reflection roughness cutoff, z = ambient scale, w = sun scale
    tuning: vec4<f32>,
};

@group(1) @binding(0) var rt_scene: acceleration_structure;
@group(1) @binding(1) var<storage, read> rt_albedo: array<vec4<f32>>;
@group(1) @binding(2) var<uniform> rt: OceanRtParams;

fn rt_occluded(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        rt_scene,
        RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, t_max, origin, dir),
    );
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    return hit.kind != RAY_QUERY_INTERSECTION_NONE;
}

// Fixed Vogel pattern over the sun disk (no per-pixel or per-frame rotation): the penumbra is a few
// clean steps instead of speckle, and it never crawls frame to frame (no TAA dependency).
fn rt_sun_basis_offset(l: vec3<f32>, k: u32, count: u32, tan_r: f32) -> vec3<f32> {
    if (count <= 1u) {
        return l;
    }
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(l.y) > 0.95);
    let t = normalize(cross(up, l));
    let b = cross(l, t);
    // Vogel disk over the sun's angular radius.
    let fi = f32(k) + 0.5;
    let rad = sqrt(fi / f32(count)) * tan_r;
    let ang = fi * 2.39996323;
    return normalize(l + (t * cos(ang) + b * sin(ang)) * rad);
}

fn rt_sun_visibility(p: vec3<f32>, l: vec3<f32>) -> f32 {
    if (rt.flags.x < 0.5 || l.y <= 0.0) {
        return 1.0;
    }
    let count = u32(clamp(rt.tuning.x, 1.0, 4.0));
    let origin = p + vec3<f32>(0.0, rt.flags.w, 0.0);
    var lit = 0.0;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let d = rt_sun_basis_offset(l, k, count, rt.shadow.x);
        if (!rt_occluded(origin, d, rt.shadow.y)) {
            lit = lit + 1.0;
        }
    }
    let vis = lit / f32(count);
    return mix(1.0, vis, clamp(rt.shadow.w, 0.0, 1.0));
}

fn rt_reflection(
    p: vec3<f32>,
    ray: vec3<f32>,
    roughness: f32,
    sky_amb: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_color: vec3<f32>,
) -> OceanReflectionSample {
    let none = OceanReflectionSample(vec3<f32>(0.0), 0.0);
    if (rt.flags.y < 0.5 || ray.y <= 0.002) {
        return none;
    }
    let rough_w = 1.0 - smoothstep(rt.tuning.y * 0.5, rt.tuning.y, roughness);
    if (rough_w <= 0.0) {
        return none;
    }
    let dir = normalize(ray);
    let origin = p + vec3<f32>(0.0, rt.flags.w, 0.0);

    var rq: ray_query;
    rayQueryInitialize(&rq, rt_scene, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.0, rt.shadow.z, origin, dir));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
        return none;
    }
    let t = hit.t;
    let hp = origin + dir * t;

    // 1. On-screen hit: reuse the opaque scene colour when its depth agrees with the ray hit.
    let depth_dims = textureDimensions(scene_depth_tex, 0);
    let color_dims = textureDimensions(scene_color_tex, 0);
    if (depth_dims.x > 1u && color_dims.x > 1u) {
        let h = u.view_proj * vec4<f32>(hp, 1.0);
        if (h.w > 0.0) {
            let ndc = h.xyz / h.w;
            let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
            if (all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
                let px = clamp(
                    vec2<i32>(uv * vec2<f32>(depth_dims)),
                    vec2<i32>(0, 0),
                    vec2<i32>(depth_dims) - vec2<i32>(1, 1),
                );
                let z = textureLoad(scene_depth_tex, px, 0);
                let seen = reconstruct_scene_world(px, z, depth_dims);
                if (z < 0.99995 && distance(seen, hp) < 0.25 + t * 0.02) {
                    return OceanReflectionSample(ocean_reflection_color(uv, color_dims, t, roughness), rough_w);
                }
            }
        }
    }

    // 2. Off-screen or hidden hit: palette albedo, sky ambient + ray-traced sun, aerial haze.
    let n_pal = u32(rt.flags.z);
    var albedo = vec3<f32>(0.18, 0.17, 0.16);
    if (n_pal > 0u) {
        albedo = rt_albedo[min(hit.instance_custom_data, n_pal - 1u)].rgb;
    }
    var sun_lit = 0.0;
    if (sun_dir.y > 0.0 && !rt_occluded(hp - dir * 0.05, sun_dir, rt.shadow.y)) {
        sun_lit = 1.0;
    }
    var c = albedo * (sky_amb * rt.tuning.z + sun_color * (rt.tuning.w * sun_lit));
    let haze = 1.0 - exp(-t * max(u.sky_zenith_haze.w, 0.0));
    c = mix(c, u.sky_horizon_dist.xyz, clamp(haze, 0.0, 1.0));
    return OceanReflectionSample(max(c, vec3<f32>(0.0)), rough_w);
}
"#;

/// Build the ray-query variant of an ocean WGSL module by swapping the hook region for
/// [`OCEAN_RT_WGSL`] and enabling `wgpu_ray_query`.
///
/// Returns `None` when `base` has no hook region.
pub(crate) fn ray_traced_wgsl(base: &str) -> Option<String> {
    let begin = base.find(RT_REGION_BEGIN)?;
    let end = base.find(RT_REGION_END)? + RT_REGION_END.len();
    if end <= begin {
        return None;
    }
    let mut out = String::with_capacity(base.len() + OCEAN_RT_WGSL.len() + 32);
    out.push_str("enable wgpu_ray_query;\n");
    out.push_str(&base[..begin]);
    out.push_str(OCEAN_RT_WGSL);
    out.push_str(&base[end..]);
    Some(out)
}

/// Tuning for hardware ray-traced ocean shadows and reflections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanRayTracingConfig {
    /// Trace sun rays for scene shadows on the water (default `true`).
    pub shadows: bool,
    /// Trace reflection rays where screen-space reflection missed (default `true`).
    pub reflections: bool,
    /// Sun rays per water pixel, `1..=4` (default `2`; 1 gives hard shadows).
    pub shadow_rays: u32,
    /// Sun angular radius in radians for the soft penumbra (default `0.0093`, about twice the real
    /// sun so wave-scale penumbrae read on screen).
    pub sun_angular_radius_rad: f32,
    /// How dark full shadow gets, `0..=1` (default `1.0`; sky light still reaches shaded water).
    pub shadow_strength: f32,
    /// Longest shadow ray in meters (default `4000`).
    pub shadow_max_distance_m: f32,
    /// Longest reflection ray in meters (default `3000`).
    pub reflection_max_distance_m: f32,
    /// Shading roughness above which traced reflections fade out (default `0.45`).
    pub reflection_roughness_cutoff: f32,
    /// Sky-ambient scale for off-screen reflected geometry (default `0.65`).
    pub reflected_ambient_scale: f32,
    /// Direct-sun scale for off-screen reflected geometry (default `0.30`; no normals are known,
    /// so this stands for an average facing).
    pub reflected_sun_scale: f32,
    /// Ray origin lift above the water surface in meters (default `0.03`).
    pub origin_bias_m: f32,
}

impl Default for OceanRayTracingConfig {
    fn default() -> Self {
        Self {
            shadows: true,
            reflections: true,
            shadow_rays: 2,
            sun_angular_radius_rad: 0.0093,
            shadow_strength: 1.0,
            shadow_max_distance_m: 4000.0,
            reflection_max_distance_m: 3000.0,
            reflection_roughness_cutoff: 0.45,
            reflected_ambient_scale: 0.65,
            reflected_sun_scale: 0.30,
            origin_bias_m: 0.03,
        }
    }
}

/// GPU uniform mirror of `OceanRtParams` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuOceanRtParams {
    pub shadow: [f32; 4],
    pub flags: [f32; 4],
    pub tuning: [f32; 4],
}

impl OceanRayTracingConfig {
    pub(crate) fn to_gpu(self, palette_len: u32) -> GpuOceanRtParams {
        GpuOceanRtParams {
            shadow: [
                self.sun_angular_radius_rad.clamp(0.0, 0.2).tan(),
                self.shadow_max_distance_m.max(0.1),
                self.reflection_max_distance_m.max(0.1),
                self.shadow_strength.clamp(0.0, 1.0),
            ],
            flags: [
                if self.shadows { 1.0 } else { 0.0 },
                if self.reflections { 1.0 } else { 0.0 },
                palette_len as f32,
                self.origin_bias_m.max(0.0),
            ],
            tuning: [
                self.shadow_rays.clamp(1, 4) as f32,
                self.reflection_roughness_cutoff.max(0.01),
                self.reflected_ambient_scale.max(0.0),
                self.reflected_sun_scale.max(0.0),
            ],
        }
    }
}

/// A host scene for ray-traced ocean shadows and reflections.
#[derive(Clone, Copy, Debug)]
pub struct OceanRayTracedScene<'a> {
    /// Built top-level acceleration structure of the opaque scene (cliffs, piers, rocks, boats).
    /// The ocean surface itself must not be in it.
    pub tlas: &'a wgpu::Tlas,
    /// Linear RGB(A) albedo per `TlasInstance::custom_data` index, used to shade off-screen
    /// reflected geometry. Empty means a neutral rock grey.
    pub instance_albedo: &'a [[f32; 4]],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_traced_wgsl_swaps_hooks_and_validates() {
        let src = ray_traced_wgsl(crate::ocean_render::ocean_render_wgsl_source())
            .expect("ocean WGSL must contain the ray-query hook region");
        assert!(src.starts_with("enable wgpu_ray_query;"));
        assert!(!src.contains(RT_REGION_BEGIN));
        assert_eq!(src.matches("fn rt_sun_visibility(").count(), 1);
        assert_eq!(src.matches("fn rt_reflection(").count(), 1);

        let module = naga::front::wgsl::parse_str(&src).expect("ray-traced ocean WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("ray-traced ocean WGSL validates");
    }

    #[test]
    fn config_packs_into_gpu_params() {
        let p = OceanRayTracingConfig {
            shadow_rays: 9,
            shadows: false,
            ..Default::default()
        }
        .to_gpu(3);
        assert_eq!(p.tuning[0], 4.0);
        assert_eq!(p.flags, [0.0, 1.0, 3.0, 0.03]);
        assert!((p.shadow[0] - 0.0093_f32.tan()).abs() < 1e-7);
        assert_eq!(std::mem::size_of::<GpuOceanRtParams>(), 48);
    }
}
