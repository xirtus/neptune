// SPDX-License-Identifier: MPL-2.0
//! High-level plug-and-play [`NeptuneWorld`] facade and preset builders (`MPL-2.0`).
//!
//! Orchestrates all Neptune GPU fluid physics, rendering, and acoustic telemetry subsystems
//! in minimal compute and render passes:
//! 1. [`IfftOceanGpu`] (3-cascade JONSWAP/Hasselmann spectrum + Jacobian foam)
//! 2. [`FluidFluxGpu`] (2.5D shallow-water solver + [`CoastlineCurlGpu`])
//! 3. [`FluidLipExtractorGpu`] (live GPU cliff-lip waterfall extraction)
//! 4. Two-way GPU plunge-pool coupling (`encode_lip_plunge_couple_with_count`)
//! 5. [`FluidParticlesGpu`] (ballistic mist/spray packets + entrained-air downdraft)
//! 6. [`FluidFlipGpu`] (narrow-band 3D APIC/FLIP + 2-level multigrid pressure + whitewater)
//! 7. [`NeptuneAcousticRing`] (64-byte non-blocking 3-frame GPU-to-CPU audio telemetry)
//! 8. Rendering: [`FluidSsfrGpu`] → [`FluidWaterfallStreaksGpu`] → [`FluidSprayVolume`]
//!    (with optional `Rg16Float` TAA/TSR motion-vector MRT output).

use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::acoustics::{AcousticReduceSources, NeptuneAcousticRing, NeptuneAcousticTelemetry};
use crate::error::NeptuneError;
use crate::flip::{FlipGridConfig, FluidFlipGpu, GpuFlipParticle};
use crate::lip_extractor::{
    FluidLipExtractorConfig, FluidLipExtractorGpu, extract_lip_segments_cpu,
};
use crate::ocean::{IfftOceanConfig, IfftOceanGpu};
use crate::ocean_render::{InfiniteOceanCamera, InfiniteOceanConfig, InfiniteOceanRenderer};
use crate::particles::{
    FluidParticlesConfig, FluidParticlesGpu, default_waterfall_and_surf_emitters,
};
use crate::shorebreak::{
    MAX_BREAKER_SEGMENTS, ShorebreakConfig, ShorebreakField, ShorebreakRibbonGpu,
    ShorebreakSwashMap, ShorebreakSwellCoupling, SpindriftSprayGpu, TubeQueryResult,
    WaterImpactSlot,
};
use crate::ssfr::{FluidSsfrCamera, FluidSsfrConfig, FluidSsfrGpu};
use crate::surface::{CoastalWaterSample, FluidDomain};
use crate::swe::{
    CoastalWaveForcing, CoastlineCurlConfig, CoastlineCurlGpu, FluidFluxGpu, FluidFluxGpuConfig,
    GpuFluxCell, GpuFluxImpulse,
};
use crate::vapor::{FluidSprayVolume, FluidSprayVolumeFrame, FluidSprayVolumeParams};
use crate::waterfall::{
    FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu,
};

/// Preset topologies for single-line [`NeptuneWorld`] construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NeptunePreset {
    /// Cliff waterfall + two-way SWE plunge pool + ribbons/streaks + curl vapor + acoustics.
    WaterfallAndPlungePool,
    /// 3-cascade IFFT open ocean + coastal shallow-water surf + 21-frame curl waves + acoustics.
    OpenOceanAndCoast,
    /// Full convergence world wiring every simulation, rendering, and acoustic subsystem.
    FullConvergence,
}

/// Camera, lighting, and viewport descriptor consumed by [`NeptuneWorld::step`] and [`NeptuneWorld::render`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeptuneCameraView {
    /// World-space camera eye position in meters.
    pub position: Vec3,
    /// Current frame combined `proj * view` clip-space matrix (`[0, 1]` NDC Z).
    pub view_proj: Mat4,
    /// Previous frame combined `proj * view` matrix for `Rg16Float` TAA/TSR motion vectors.
    pub prev_view_proj: Mat4,
    /// Inverse of `view_proj` (`(proj * view)^(-1)`).
    pub inv_view_proj: Mat4,
    /// Normalized world-space direction vector pointing toward the sun.
    pub sun_direction: Vec3,
    /// Linear HDR directional sunlight radiance color.
    pub sun_color: Vec3,
    /// Viewport width in pixels.
    pub viewport_width: u32,
    /// Viewport height in pixels.
    pub viewport_height: u32,
    /// Perspective near clip distance in meters.
    pub near: f32,
    /// Perspective far clip distance in meters.
    pub far: f32,
}

impl Default for NeptuneCameraView {
    fn default() -> Self {
        Self::look_at(
            Vec3::new(14.0, 7.5, 18.0),
            Vec3::new(-4.0, 5.5, 0.0),
            Vec3::Y,
            55.0,
            1280,
            720,
            0.1,
            2000.0,
        )
    }
}

impl NeptuneCameraView {
    /// Construct a right-handed perspective [`NeptuneCameraView`] from eye, target, and FOV.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn look_at(
        position: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y_degrees: f32,
        viewport_width: u32,
        viewport_height: u32,
        near: f32,
        far: f32,
    ) -> Self {
        let w = viewport_width.max(1);
        let h = viewport_height.max(1);
        let near_c = near.max(1e-3);
        let far_c = far.max(near_c + 1.0);
        let aspect = w as f32 / h as f32;
        let up_n = up.normalize_or(Vec3::Y);
        let forward = (target - position).normalize_or(Vec3::NEG_Z);
        let view = look_to_rh_mat4(position, forward, up_n);
        let proj = perspective_rh_mat4(fov_y_degrees.to_radians(), aspect, near_c, far_c);
        let view_proj = proj * view;
        Self {
            position,
            view_proj,
            prev_view_proj: view_proj,
            inv_view_proj: view_proj.inverse(),
            sun_direction: Vec3::new(0.45, 0.78, 0.43).normalize(),
            sun_color: Vec3::new(3.95, 3.62, 3.04),
            viewport_width: w,
            viewport_height: h,
            near: near_c,
            far: far_c,
        }
    }

    /// Builder-style override for directional sun vector and linear HDR radiance color.
    #[must_use]
    pub fn with_sun(mut self, sun_direction: Vec3, sun_color: Vec3) -> Self {
        self.sun_direction = sun_direction.normalize_or(Vec3::Y);
        self.sun_color = sun_color;
        self
    }

    /// Advance camera history (`prev_view_proj <- view_proj`) with a new world position and `view_proj`.
    pub fn advance_frame(&mut self, next_position: Vec3, next_view_proj: Mat4) {
        self.prev_view_proj = self.view_proj;
        self.position = next_position;
        self.view_proj = next_view_proj;
        self.inv_view_proj = next_view_proj.inverse();
    }

    /// Advance camera history using a look-at target and vertical FOV in degrees.
    pub fn advance_look_at(
        &mut self,
        next_position: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y_degrees: f32,
    ) {
        let w = self.viewport_width.max(1);
        let h = self.viewport_height.max(1);
        let aspect = w as f32 / h as f32;
        let forward = (target - next_position).normalize_or(Vec3::NEG_Z);
        let view = look_to_rh_mat4(next_position, forward, up.normalize_or(Vec3::Y));
        let proj = perspective_rh_mat4(
            fov_y_degrees.to_radians(),
            aspect,
            self.near.max(1e-3),
            self.far.max(self.near + 1.0),
        );
        self.advance_frame(next_position, proj * view);
    }

    /// Reconstruct `(view, proj, right, up, forward)` cleanly from `view_proj` & `inv_view_proj`.
    fn extract_basis_and_mats(&self) -> (Mat4, Mat4, Vec3, Vec3, Vec3) {
        let p_near = self.inv_view_proj.project_point3(Vec3::new(0.0, 0.0, 0.0));
        let p_mid = self.inv_view_proj.project_point3(Vec3::new(0.0, 0.0, 0.5));
        let p_far = self.inv_view_proj.project_point3(Vec3::new(0.0, 0.0, 0.99));
        let mut forward = (p_far - p_near).normalize_or(Vec3::NEG_Z);
        if forward.dot(p_mid - self.position) < 0.0 {
            forward = -forward;
        }
        let p_right = self.inv_view_proj.project_point3(Vec3::new(1.0, 0.0, 0.5));
        let raw_right = (p_right - p_mid).normalize_or(Vec3::X);
        let right = (raw_right - forward * raw_right.dot(forward)).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let view = look_to_rh_mat4(self.position, forward, up);
        let proj = self.view_proj * view.inverse();
        (view, proj, right, up, forward)
    }
}

/// Complete configuration used by [`NeptuneWorld::new`] and preset builders.
#[derive(Clone, Debug)]
pub struct NeptuneWorldConfig {
    /// Active preset identity.
    pub preset: NeptunePreset,
    /// Target viewport width in pixels.
    pub viewport_width: u32,
    /// Target viewport height in pixels.
    pub viewport_height: u32,
    /// Target HDR color texture format (`Rgba16Float` default).
    pub color_format: wgpu::TextureFormat,
    /// Scene depth texture format (`Depth32Float` default).
    pub depth_format: wgpu::TextureFormat,
    /// World-space plunge-pool / sea surface elevation `Y` in meters.
    pub water_level_y: f32,
    /// World-space SWE domain min corner `[x0, z0]` in meters.
    pub swe_domain_origin_xz: [f32; 2],
    /// SWE grid configuration.
    pub swe_config: FluidFluxGpuConfig,
    /// 3-cascade IFFT ocean configuration.
    pub ocean_config: IfftOceanConfig,
    /// Infinite CDLOD / hexagonal ocean renderer configuration.
    pub ocean_render_config: InfiniteOceanConfig,
    /// GPU cliff-lip extractor configuration.
    pub lip_config: FluidLipExtractorConfig,
    /// Ballistic GPU spray/mist particle configuration.
    pub particles_config: FluidParticlesConfig,
    /// Poured-glass waterfall ribbons & droplet streaks configuration.
    pub waterfall_config: FluidWaterfallStreaksConfig,
    /// Volumetric curl-noise vapor & optical scattering parameters.
    pub vapor_params: FluidSprayVolumeParams,
    /// Narrow-band 3D APIC/FLIP configuration.
    pub flip_config: FlipGridConfig,
    /// Screen-Space Fluid Rendering configuration.
    pub ssfr_config: FluidSsfrConfig,
    /// Coastline JFA SDF & 21-frame curl wave configuration.
    pub coastline_config: CoastlineCurlConfig,
    /// Curved-bay Eikonal shorebreak simulation, overhanging barrels, and spindrift configuration.
    pub shorebreak_config: ShorebreakConfig,
    /// Enable 2.5D shallow-water simulation.
    pub enable_swe: bool,
    /// Enable 3-cascade IFFT ocean simulation.
    pub enable_ocean: bool,
    /// Enable GPU cliff-lip extraction.
    pub enable_lip_extractor: bool,
    /// Enable ballistic mist/spray particle simulation.
    pub enable_particles: bool,
    /// Enable waterfall nappe ribbons & droplet streak rendering.
    pub enable_waterfall: bool,
    /// Enable volumetric curl-LUT mist + 42°/52° rainbow compositing.
    pub enable_vapor: bool,
    /// Enable narrow-band 3D APIC/FLIP liquid simulation.
    pub enable_flip: bool,
    /// Enable Truong & Yuksel indirect SSFR rendering over FLIP liquid particles.
    pub enable_ssfr: bool,
    /// Enable coastal JFA SDF + 21-frame curl surf wave evaluation.
    pub enable_coastline_curl: bool,
    /// Enable curved-bay Eikonal shorebreak barrels, hysteretic swash, and 4D offshore spindrift.
    pub enable_shorebreak: bool,
    /// Enable 64-byte GPU-to-CPU async hydrodynamic acoustic telemetry ring.
    pub enable_acoustics: bool,
    /// Number of SWE substeps executed per [`NeptuneWorld::step`] call.
    pub swe_substeps: u32,
    /// Strength multiplier for GPU two-way lip-to-plunge-pool coupling.
    pub plunge_couple_strength: f32,
}

impl NeptuneWorldConfig {
    /// Build a [`NeptuneWorldConfig`] tuned for [`NeptunePreset::WaterfallAndPlungePool`].
    #[must_use]
    pub fn waterfall_and_plunge_pool(width: u32, height: u32) -> Self {
        Self::for_preset(NeptunePreset::WaterfallAndPlungePool, width, height)
    }

    /// Build a [`NeptuneWorldConfig`] tuned for [`NeptunePreset::OpenOceanAndCoast`].
    #[must_use]
    pub fn open_ocean_and_coast(width: u32, height: u32) -> Self {
        Self::for_preset(NeptunePreset::OpenOceanAndCoast, width, height)
    }

    /// Build a [`NeptuneWorldConfig`] tuned for [`NeptunePreset::FullConvergence`].
    #[must_use]
    pub fn full_convergence(width: u32, height: u32) -> Self {
        Self::for_preset(NeptunePreset::FullConvergence, width, height)
    }

    /// Build a default configuration for any [`NeptunePreset`] and viewport resolution.
    #[must_use]
    pub fn for_preset(preset: NeptunePreset, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let swe_config = FluidFluxGpuConfig::default();
        let swe_origin = [-32.0_f32, -32.0_f32];
        let water_level_y = 0.0_f32;
        let lip_config = FluidLipExtractorConfig {
            grid_w: swe_config.width,
            grid_h: swe_config.height,
            domain_origin_xz: swe_origin,
            cell_size_m: swe_config.cell_size,
            water_level_y,
            ..FluidLipExtractorConfig::default()
        };
        let ssfr_config = FluidSsfrConfig {
            width: w,
            height: h,
            ..FluidSsfrConfig::default()
        };
        let coastline_config = CoastlineCurlConfig {
            width: swe_config.width,
            height: swe_config.height,
            cell_size: swe_config.cell_size,
            sea_level_y: water_level_y,
            ..CoastlineCurlConfig::default()
        };
        let shorebreak_config = ShorebreakConfig {
            sea_level_y: water_level_y,
            color_format: wgpu::TextureFormat::Rgba16Float,
            depth_format: wgpu::TextureFormat::Depth32Float,
            ..ShorebreakConfig::curved_emerald_cove()
        };
        let flip_config = FlipGridConfig {
            grid_origin: [-8.0, -2.0, -8.0],
            ..FlipGridConfig::default()
        };

        let (
            enable_ocean,
            enable_swe,
            enable_lip,
            enable_particles,
            enable_wf,
            enable_vapor,
            enable_flip,
            enable_ssfr,
            enable_coast,
            enable_shorebreak,
        ) = match preset {
            NeptunePreset::WaterfallAndPlungePool => {
                (false, true, true, true, true, true, false, false, false, false)
            }
            NeptunePreset::OpenOceanAndCoast => {
                (true, true, false, true, false, true, false, false, true, true)
            }
            NeptunePreset::FullConvergence => {
                (true, true, true, true, true, true, true, true, true, true)
            }
        };

        Self {
            preset,
            viewport_width: w,
            viewport_height: h,
            color_format: wgpu::TextureFormat::Rgba16Float,
            depth_format: wgpu::TextureFormat::Depth32Float,
            water_level_y,
            swe_domain_origin_xz: swe_origin,
            swe_config,
            ocean_config: IfftOceanConfig::default(),
            ocean_render_config: InfiniteOceanConfig {
                color_format: wgpu::TextureFormat::Rgba16Float,
                depth_format: Some(wgpu::TextureFormat::Depth32Float),
                sea_level_y: water_level_y,
                render_sky_backdrop: matches!(preset, NeptunePreset::OpenOceanAndCoast),
                clear_color_on_render: matches!(preset, NeptunePreset::OpenOceanAndCoast),
                clear_depth_on_render: matches!(preset, NeptunePreset::OpenOceanAndCoast),
                ..InfiniteOceanConfig::default()
            },
            lip_config,
            particles_config: FluidParticlesConfig::default(),
            waterfall_config: FluidWaterfallStreaksConfig::default(),
            vapor_params: FluidSprayVolumeParams::default(),
            flip_config,
            ssfr_config,
            coastline_config,
            shorebreak_config,
            enable_swe,
            enable_ocean,
            enable_lip_extractor: enable_lip,
            enable_particles,
            enable_waterfall: enable_wf,
            enable_vapor,
            enable_flip,
            enable_ssfr,
            enable_coastline_curl: enable_coast,
            enable_shorebreak,
            enable_acoustics: true,
            swe_substeps: 2,
            plunge_couple_strength: 1.0,
        }
    }
}

impl Default for NeptuneWorldConfig {
    fn default() -> Self {
        Self::full_convergence(1280, 720)
    }
}

/// External GPU render targets bound during [`NeptuneWorld::render`].
///
/// Note: when `scene_color` is `Some`, it must reference a distinct texture from `color`
/// (e.g., an opaque/background snapshot) so refractive SSFR and waterfall passes can sample
/// it without aliasing `color`.
#[derive(Clone, Copy)]
pub struct NeptuneRenderTargets<'a> {
    /// Target HDR color view receiving rendered fluid surfaces, waterfall ribbons, and mist.
    pub color: &'a wgpu::TextureView,
    /// Optional scene hardware depth view (`Depth32Float`) used for occlusion & soft fringes.
    pub scene_depth: Option<&'a wgpu::TextureView>,
    /// Optional readable background scene color snapshot (`Rgba16Float`) used for refraction.
    pub scene_color: Option<&'a wgpu::TextureView>,
    /// Optional `Rg16Float` TAA/TSR screen-space motion-vector target.
    pub motion_vectors: Option<&'a wgpu::TextureView>,
}

/// Unified plug-and-play Neptune GPU fluid simulation, rendering, and acoustic telemetry world.
pub struct NeptuneWorld {
    config: NeptuneWorldConfig,
    ocean: Option<IfftOceanGpu>,
    ocean_renderer: Option<InfiniteOceanRenderer>,
    shorebreak: Option<ShorebreakField>,
    shorebreak_swash: Option<ShorebreakSwashMap>,
    shorebreak_ribbon: Option<ShorebreakRibbonGpu>,
    shorebreak_spindrift: Option<SpindriftSprayGpu>,
    shorebreak_resources: Option<ShorebreakWorldGpuResources>,
    swe: Option<FluidFluxGpu>,
    coastline: Option<CoastlineCurlGpu>,
    lip_extractor: Option<FluidLipExtractorGpu>,
    particles: Option<FluidParticlesGpu>,
    waterfall: Option<FluidWaterfallStreaksGpu>,
    vapor: Option<FluidSprayVolume>,
    flip: Option<FluidFlipGpu>,
    ssfr: Option<FluidSsfrGpu>,
    acoustics: NeptuneAcousticRing,
    fallback_size: [u32; 2],
    fallback_scene_color_tex: wgpu::Texture,
    fallback_scene_color_view: wgpu::TextureView,
    fallback_scene_depth_tex: wgpu::Texture,
    fallback_scene_depth_view: wgpu::TextureView,
    vapor_bound_depth: Option<wgpu::TextureView>,
    initial_lip_count: u32,
    elapsed_time_s: f32,
    last_dt_s: f32,
    frame_index: u32,
}

impl NeptuneWorld {
    /// Construct the cliff-waterfall + plunge-pool preset in a single call.
    pub fn waterfall_and_plunge_pool(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Result<Self, NeptuneError> {
        Self::new(
            device,
            queue,
            NeptuneWorldConfig::waterfall_and_plunge_pool(width, height),
        )
    }

    /// Construct the 3-cascade IFFT open-ocean + coastal surf preset in a single call.
    pub fn open_ocean_and_coast(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Result<Self, NeptuneError> {
        Self::new(
            device,
            queue,
            NeptuneWorldConfig::open_ocean_and_coast(width, height),
        )
    }

    /// Construct the full-convergence Neptune preset wiring every simulation, rendering, and
    /// acoustic subsystem in a single call.
    pub fn full_convergence(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
    ) -> Result<Self, NeptuneError> {
        Self::new(
            device,
            queue,
            NeptuneWorldConfig::full_convergence(width, height),
        )
    }

    /// Construct a [`NeptuneWorld`] from an explicit [`NeptuneWorldConfig`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut config: NeptuneWorldConfig,
    ) -> Result<Self, NeptuneError> {
        if config.viewport_width == 0 || config.viewport_height == 0 {
            return Err(NeptuneError::InvalidDimensions(
                config.viewport_width,
                config.viewport_height,
            ));
        }

        let w = config.viewport_width;
        let h = config.viewport_height;
        config.ssfr_config.width = w;
        config.ssfr_config.height = h;
        config.ssfr_config.color_format = config.color_format;
        config.waterfall_config.color_format = config.color_format;
        config.waterfall_config.depth_format = config.depth_format;
        config.ocean_render_config.color_format = config.color_format;
        config.ocean_render_config.depth_format = Some(config.depth_format);
        config.ocean_render_config.sea_level_y = config.water_level_y;
        config.shorebreak_config.sea_level_y = config.water_level_y;
        config.shorebreak_config.color_format = config.color_format;
        config.shorebreak_config.depth_format = config.depth_format;

        let (fallback_scene_color_tex, fallback_scene_color_view) =
            create_fallback_scene_color(device, w, h, config.color_format);
        let (fallback_scene_depth_tex, fallback_scene_depth_view) =
            create_fallback_scene_depth(device, w, h, config.depth_format);

        let ocean = if config.enable_ocean {
            let oc = IfftOceanGpu::new(device, queue, config.ocean_config);
            oc.step_gpu(device, queue, 0.75, 1.0 / 60.0);
            Some(oc)
        } else {
            None
        };
        let ocean_renderer = if ocean.is_some() {
            Some(InfiniteOceanRenderer::new(device, config.ocean_render_config)?)
        } else {
            None
        };

        let (
            shorebreak,
            shorebreak_swash,
            shorebreak_ribbon,
            shorebreak_spindrift,
            shorebreak_resources,
        ) = if config.enable_shorebreak {
            let sb = ShorebreakField::new(device, queue, config.shorebreak_config.clone())?;
            let swash = ShorebreakSwashMap::new(device, queue, &sb)?;
            let ribbon = ShorebreakRibbonGpu::new(device, config.color_format, config.depth_format)?;
            let spindrift =
                SpindriftSprayGpu::new(device, &sb, config.color_format, config.depth_format)?;
            let res = ShorebreakWorldGpuResources::new(device, &sb)?;
            (Some(sb), Some(swash), Some(ribbon), Some(spindrift), Some(res))
        } else {
            (None, None, None, None, None)
        };

        // Clear fallback targets (and 1x1 shorebreak dummy depth) once so Metal never samples uninitialized textures.
        {
            let mut init_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("neptune_world_init_fallbacks"),
            });
            encode_clear_fallbacks(
                &mut init_enc,
                &fallback_scene_color_view,
                &fallback_scene_depth_view,
            );
            if let Some(ref res) = shorebreak_resources {
                encode_clear_depth_only(&mut init_enc, &res.dummy_depth_view);
            }
            queue.submit(Some(init_enc.finish()));
        }

        let swe_cells_init = if config.enable_swe {
            Some(build_preset_swe_cells(&config, shorebreak.as_ref()))
        } else {
            None
        };

        let swe = swe_cells_init.as_ref().map(|cells| {
            FluidFluxGpu::new(device, config.swe_config, Some(cells))
                .with_domain_origin_xz(config.swe_domain_origin_xz)
                .with_water_level_y(config.water_level_y)
        });

        let coastline = if config.enable_coastline_curl {
            let cc = CoastlineCurlGpu::new(device, config.coastline_config);
            if let Some(ref swe_solver) = swe {
                cc.compute_sdf_from_flux(device, queue, swe_solver);
            }
            Some(cc)
        } else {
            None
        };

        let mut initial_lip_count = 0_u32;
        let mut initial_lips = Vec::new();
        let lip_extractor = if config.enable_lip_extractor {
            let mut ext = FluidLipExtractorGpu::new(device, config.lip_config);
            if let Some(ref cells) = swe_cells_init {
                initial_lips = extract_lip_segments_cpu(cells, &config.lip_config);
                initial_lip_count = initial_lips.len() as u32;
                if !initial_lips.is_empty() {
                    ext.upload_segments(queue, &initial_lips);
                }
            }
            Some(ext)
        } else {
            None
        };

        let particles = if config.enable_particles {
            let emitters = if !config.enable_lip_extractor && config.enable_shorebreak {
                Vec::new()
            } else {
                default_waterfall_and_surf_emitters(config.water_level_y)
            };
            let mut p_cfg = config.particles_config;
            p_cfg.water_level_y = config.water_level_y;
            let mut p = FluidParticlesGpu::new(device, p_cfg, &emitters);
            if let Some(ref ext) = lip_extractor {
                p.set_lip_segments_buffer(
                    device,
                    queue,
                    ext.segments_buffer(),
                    ext.segment_count_buffer(),
                );
            } else if let (Some(sb), Some(res)) = (&shorebreak, &shorebreak_resources)
                && let Some(lip_buf) = sb.lip_segments_buffer()
            {
                p.set_lip_segments_buffer(device, queue, lip_buf, &res.lip_count_buf);
            }
            Some(p)
        } else {
            None
        };

        let waterfall = if config.enable_waterfall {
            let mut wf = FluidWaterfallStreaksGpu::new(device, config.waterfall_config)?;
            if !initial_lips.is_empty() {
                wf.upload_lip_segments(queue, &initial_lips);
            }
            Some(wf)
        } else {
            None
        };

        let (vapor, vapor_bound_depth) = if config.enable_vapor {
            if let Some(ref p) = particles {
                let mut v = FluidSprayVolume::new(
                    device,
                    p.particle_buffer(),
                    p.alive_indices_buffer(),
                    config.color_format,
                    w,
                    h,
                    &fallback_scene_depth_view,
                );
                v.params = config.vapor_params;
                v.ensure_curl_lut_uploaded(queue);
                (Some(v), Some(fallback_scene_depth_view.clone()))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let flip = if config.enable_flip {
            let p_init = build_initial_flip_particles(&config.flip_config, config.water_level_y);
            let f = FluidFlipGpu::new(device, config.flip_config, Some(&p_init));
            if let Some(ref cells) = swe_cells_init {
                let (sw, sh) = config.swe_config.sanitized_dims();
                f.sync_bed_from_flux_cells(
                    queue,
                    cells,
                    sw,
                    sh,
                    config.swe_domain_origin_xz[0],
                    config.swe_domain_origin_xz[1],
                    config.swe_config.cell_size,
                );
            }
            Some(f)
        } else {
            None
        };

        let ssfr = if config.enable_ssfr && flip.is_some() {
            Some(FluidSsfrGpu::new(device, config.ssfr_config)?)
        } else {
            None
        };

        let acoustics = NeptuneAcousticRing::new(device);

        let mut world = Self {
            config,
            ocean,
            ocean_renderer,
            shorebreak,
            shorebreak_swash,
            shorebreak_ribbon,
            shorebreak_spindrift,
            shorebreak_resources,
            swe,
            coastline,
            lip_extractor,
            particles,
            waterfall,
            vapor,
            flip,
            ssfr,
            acoustics,
            fallback_size: [w, h],
            fallback_scene_color_tex,
            fallback_scene_color_view,
            fallback_scene_depth_tex,
            fallback_scene_depth_view,
            vapor_bound_depth,
            initial_lip_count,
            elapsed_time_s: 0.0,
            last_dt_s: 1.0 / 60.0,
            frame_index: 0,
        };
        if world.ocean.is_some() && world.shorebreak.is_some() {
            world.sync_shorebreak_to_ocean();
        }
        Ok(world)
    }

    /// Encode one complete simulation step across all enabled Neptune subsystems in physical
    /// dependency order:
    /// `Ocean IFFT → SWE → Lip Extraction → Two-Way Plunge Coupling → Particles → FLIP → Acoustics`.
    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        _camera: &NeptuneCameraView,
    ) {
        let dt_s = if dt.is_finite() && dt > 0.0 {
            dt.clamp(1e-4, 0.05)
        } else {
            1.0 / 60.0
        };
        self.elapsed_time_s += dt_s;
        self.last_dt_s = dt_s;
        self.frame_index = self.frame_index.wrapping_add(1);

        // 1. 3-cascade IFFT Ocean step
        if let Some(ref ocean) = self.ocean {
            ocean.encode_step(encoder, queue, self.elapsed_time_s, dt_s);
        }

        // 1b. Curved-bay Eikonal shorebreak, hysteretic swash, and 4D offshore spindrift
        if let Some(ref mut sb) = self.shorebreak {
            if sb.config() != &self.config.shorebreak_config {
                *sb.config_mut() = self.config.shorebreak_config.clone();
            }
            sb.encode_update(queue, encoder, self.elapsed_time_s, false);
            if self.lip_extractor.is_none()
                && self.particles.is_some()
                && let Some(ref res) = self.shorebreak_resources
                && let Some(ref count_bg) = res.lip_count_bg
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("neptune_world_shorebreak_lip_count"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&res.lip_count_pipeline);
                cpass.set_bind_group(0, count_bg, &[]);
                cpass.dispatch_workgroups(1, 1, 1);
            }
        }
        if let Some(ref mut swash) = self.shorebreak_swash {
            swash.encode_step(
                queue,
                encoder,
                &self.config.shorebreak_config,
                self.elapsed_time_s,
                dt_s,
            );
        }
        if let Some(ref mut spindrift) = self.shorebreak_spindrift {
            spindrift.encode_emit(
                queue,
                encoder,
                &self.config.shorebreak_config,
                self.elapsed_time_s,
                dt_s,
            );
        }

        // 2. Shallow-water inflow forcing + substeps + coastline curl waves
        if let Some(ref mut swe) = self.swe {
            let (sw, sh) = self.config.swe_config.sanitized_dims();
            match self.config.preset {
                NeptunePreset::WaterfallAndPlungePool | NeptunePreset::FullConvergence => {
                    let inflow = GpuFluxImpulse::waterfall(
                        (sw as f32) * 0.14,
                        (sh as f32) * 0.5,
                        (sh as f32) * 0.12,
                        0.18 * dt_s,
                        2.6 * dt_s,
                        0.0,
                        0.02 * dt_s,
                    );
                    swe.encode_impulses(queue, encoder, &[inflow]);
                }
                NeptunePreset::OpenOceanAndCoast => {
                    let surf = CoastalWaveForcing {
                        dir_x: 1.0,
                        dir_z: 0.0,
                        ..CoastalWaveForcing::default()
                    }
                    .to_impulse(self.elapsed_time_s, dt_s);
                    swe.encode_impulses(queue, encoder, &[surf]);
                }
            }

            let substeps = self.config.swe_substeps.max(1);
            swe.upload_uniforms(queue, dt_s / (substeps as f32));
            for _ in 0..substeps {
                swe.encode_substep(encoder);
            }

            if let Some(ref coastline) = self.coastline {
                coastline.encode_waves(
                    device,
                    queue,
                    encoder,
                    swe.active_cell_buffer(),
                    self.elapsed_time_s,
                );
            }
        }

        // 3. Live GPU cliff-lip waterfall extraction
        if let (Some(ext), Some(swe)) = (&mut self.lip_extractor, &self.swe) {
            ext.extract_from_flux_cells_buffer(device, queue, encoder, swe.active_cell_buffer());
        }

        // 4. Two-way GPU waterfall-to-plunge-pool coupling
        if let (Some(ext), Some(swe)) = (&self.lip_extractor, &self.swe) {
            swe.encode_lip_plunge_couple_with_count(
                device,
                queue,
                encoder,
                ext.segments_buffer(),
                Some(ext.segment_count_buffer()),
                ext.config().max_segments,
                dt_s,
                self.config.plunge_couple_strength,
            );
        }

        // 5. Ballistic fluid particles + entrained-air downdraft
        if let Some(ref mut particles) = self.particles {
            particles.upload_uniforms(queue, dt_s);
            particles.encode_step(encoder);
        }

        // 6. Narrow-band 3D APIC/FLIP pressure & whitewater step
        if let Some(ref mut flip) = self.flip {
            flip.upload_uniforms(queue, dt_s);
            flip.encode_step(encoder);
        }

        // 7. 64-byte GPU hydrodynamic acoustic telemetry reduction + async staging copy
        if self.config.enable_acoustics {
            let (sw, sh) = self.config.swe_config.sanitized_dims();
            let lips = self.lip_extractor.as_ref().map(|ext| {
                (
                    ext.segments_buffer(),
                    Some(ext.segment_count_buffer()),
                    ext.config().max_segments,
                )
            });
            let swe_cells = self.swe.as_ref().map(|s| {
                (
                    s.active_cell_buffer(),
                    sw,
                    sh,
                    self.config.swe_config.cell_size,
                    self.config.swe_domain_origin_xz,
                )
            });
            let particle_indirect = self
                .particles
                .as_ref()
                .map(FluidParticlesGpu::indirect_args_buffer);
            let particle_fallback = self.flip.as_ref().map_or(0, FluidFlipGpu::particle_count);
            let shorebreak_breakers = self.shorebreak.as_ref().and_then(|sb| {
                sb.breaker_segments_buffer()
                    .map(|buf| (buf, None, MAX_BREAKER_SEGMENTS))
            });

            let sources = AcousticReduceSources {
                lips,
                swe_cells,
                ocean: self.ocean.as_ref(),
                shorebreak_breakers,
                particle_indirect_args: particle_indirect,
                particle_count_fallback: particle_fallback,
                water_level_y: self.config.water_level_y,
                gravity: self.config.swe_config.gravity,
                frame_index: self.frame_index,
            };
            self.acoustics.encode_reduce(device, queue, encoder, &sources);
        }
    }

    /// Encode all enabled Neptune fluid render passes into `encoder`:
    /// `SSFR indirect liquid → Waterfall frustum-culled ribbons & streaks → Vapor curl-LUT mist + 42°/52° rainbow`.
    ///
    /// When `targets.motion_vectors` is `Some`, all active passes emit `Rg16Float` screen-space
    /// motion vectors into the second MRT attachment.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &NeptuneCameraView,
        targets: &NeptuneRenderTargets<'_>,
    ) {
        let w = camera.viewport_width.max(1);
        let h = camera.viewport_height.max(1);
        if self.fallback_size != [w, h] {
            let (c_tex, c_view) =
                create_fallback_scene_color(device, w, h, self.config.color_format);
            let (d_tex, d_view) =
                create_fallback_scene_depth(device, w, h, self.config.depth_format);
            encode_clear_fallbacks(encoder, &c_view, &d_view);
            self.fallback_scene_color_tex = c_tex;
            self.fallback_scene_color_view = c_view;
            self.fallback_scene_depth_tex = d_tex;
            self.fallback_scene_depth_view = d_view;
            self.fallback_size = [w, h];
        }

        let scene_color_view = targets
            .scene_color
            .unwrap_or(&self.fallback_scene_color_view);
        let scene_depth_view = targets
            .scene_depth
            .unwrap_or(&self.fallback_scene_depth_view);
        let (view, proj, cam_right, cam_up, cam_forward) = camera.extract_basis_and_mats();
        let sun_dir = camera.sun_direction.normalize_or(Vec3::Y);

        // 0. Infinite CDLOD / hexagonal aperiodic ocean surface (16 m → 50 km)
        if let (Some(ocean_ren), Some(ocean)) = (&mut self.ocean_renderer, &self.ocean) {
            ocean_ren.bind_scene_optics(targets.scene_color, targets.scene_depth);
            if let Some(ref coastline) = self.coastline {
                ocean_ren.update_from_coastline_curl(
                    device,
                    queue,
                    encoder,
                    coastline,
                    self.config.swe_domain_origin_xz,
                    self.config.ocean_render_config.swe_blend_width_m,
                );
            }
            let ocean_cam = InfiniteOceanCamera::new(
                camera.position.to_array(),
                camera.view_proj.to_cols_array_2d(),
                self.elapsed_time_s,
            )
            .with_prev_view_proj(camera.prev_view_proj.to_cols_array_2d());
            if let Some(mv_view) = targets.motion_vectors {
                ocean_ren.encode_render_with_motion_vectors(
                    device,
                    queue,
                    encoder,
                    ocean,
                    &ocean_cam,
                    targets.color,
                    mv_view,
                    Some(scene_depth_view),
                );
            } else {
                ocean_ren.encode_render(
                    device,
                    queue,
                    encoder,
                    ocean,
                    &ocean_cam,
                    targets.color,
                    Some(scene_depth_view),
                );
            }
        }

        // 1. SSFR indirect refractive liquid over 3D APIC/FLIP particles
        if let (Some(ssfr), Some(flip)) = (&mut self.ssfr, &self.flip) {
            if ssfr.config().width != w || ssfr.config().height != h {
                let _ = ssfr.resize(device, w, h);
            }
            let ssfr_cam = FluidSsfrCamera::from_view_proj(view, proj, camera.near, camera.far);
            if let Some(mv_view) = targets.motion_vectors {
                ssfr.encode_ssfr_pass_with_motion_vectors(
                    device,
                    queue,
                    encoder,
                    flip.particle_buffer(),
                    flip.particle_count(),
                    &ssfr_cam,
                    camera.prev_view_proj.to_cols_array_2d(),
                    self.last_dt_s,
                    scene_color_view,
                    targets.scene_depth,
                    Some(mv_view),
                    targets.color,
                );
            } else {
                ssfr.encode_ssfr_pass_indirect(
                    device,
                    queue,
                    encoder,
                    flip.particle_buffer(),
                    flip.particle_count(),
                    &ssfr_cam,
                    scene_color_view,
                    targets.scene_depth,
                    targets.color,
                );
            }
        }

        // 2. Waterfall frustum-culled glassy nappe ribbons & 262k micro-droplet streaks
        if let Some(ref wf) = self.waterfall {
            let external_lips = self.lip_extractor.as_ref().map(|ext| {
                (
                    ext.segments_buffer(),
                    ext.config().max_segments.min(self.initial_lip_count.max(64)),
                )
            });
            let wf_cam = FluidWaterfallStreaksCamera {
                view_proj: camera.view_proj.to_cols_array_2d(),
                inv_view_proj: camera.inv_view_proj.to_cols_array_2d(),
                camera_pos: camera.position.to_array(),
                sun_dir: sun_dir.to_array(),
                viewport_w: w,
                viewport_h: h,
                time_s: self.elapsed_time_s,
                water_level_y: self.config.water_level_y,
                exposure: 1.0,
                near_plane: camera.near.max(1e-3),
                far_plane: camera.far.max(camera.near + 1.0),
            };
            if let Some(mv_view) = targets.motion_vectors {
                wf.encode_pass_with_motion_vectors(
                    device,
                    queue,
                    encoder,
                    &wf_cam,
                    Some(camera.prev_view_proj.to_cols_array_2d()),
                    self.last_dt_s,
                    scene_color_view,
                    scene_depth_view,
                    targets.color,
                    mv_view,
                    external_lips,
                );
            } else {
                wf.encode_pass(
                    device,
                    queue,
                    encoder,
                    &wf_cam,
                    scene_color_view,
                    scene_depth_view,
                    targets.color,
                    external_lips,
                );
            }
        }

        // 2b. Curved-bay 3D overhanging shorebreak barrels, falling curtains, impact rollers & 4D spindrift
        if let (Some(sb), Some(res)) = (&self.shorebreak, &mut self.shorebreak_resources)
            && let (Some(bathy_view), Some(sampler), Some(seg_buf), Some(indirect_buf)) = (
                sb.bathymetry_view(),
                sb.linear_sampler(),
                sb.breaker_segments_buffer(),
                sb.indirect_roller_buffer(),
            )
        {
            let sb_cfg = &self.config.shorebreak_config;
            let uniforms = WorldShorebreakUniforms {
                view_proj: camera.view_proj.to_cols_array_2d(),
                inv_view_proj: camera.inv_view_proj.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                cam_time: [
                    camera.position.x,
                    camera.position.y,
                    camera.position.z,
                    self.elapsed_time_s,
                ],
                sun_dt: [sun_dir.x, sun_dir.y, sun_dir.z, self.last_dt_s.max(0.0)],
                sun_color_sss: [
                    camera.sun_color.x,
                    camera.sun_color.y,
                    camera.sun_color.z,
                    sb_cfg.sss_strength,
                ],
                ambient_sea: [
                    sb_cfg.sky_ambient[0],
                    sb_cfg.sky_ambient[1],
                    sb_cfg.sky_ambient[2],
                    self.config.water_level_y,
                ],
                sky_zenith_period: [
                    sb_cfg.sky_zenith[0],
                    sb_cfg.sky_zenith[1],
                    sb_cfg.sky_zenith[2],
                    sb_cfg.wave_line_period_s,
                ],
                sky_horizon_tau: [
                    sb_cfg.sky_horizon[0],
                    sb_cfg.sky_horizon[1],
                    sb_cfg.sky_horizon[2],
                    sb_cfg.tau_phase_base_s,
                ],
                jerlov_churn: [
                    sb_cfg.jerlov_mu[0],
                    sb_cfg.jerlov_mu[1],
                    sb_cfg.jerlov_mu[2],
                    sb_cfg.sand_churn_strength,
                ],
                domain_rect: [
                    sb_cfg.domain_origin_xz[0],
                    sb_cfg.domain_origin_xz[1],
                    sb_cfg.domain_size_xz[0],
                    sb_cfg.domain_size_xz[1],
                ],
                wind_grid: [
                    sb_cfg.offshore_wind_xz[0],
                    sb_cfg.offshore_wind_xz[1],
                    sb_cfg.sanitized_grid_dim() as f32,
                    if sb_cfg.use_cove_headland { 1.0 } else { 0.0 },
                ],
                viewport_planes: [w as f32, h as f32, camera.near, camera.far],
                impacts: *sb.water_impacts(),
            };
            queue.write_buffer(&res.uniforms_buf, 0, bytemuck::bytes_of(&uniforms));

            if let Some(ref ribbon) = self.shorebreak_ribbon {
                let ribbon_bg = res.get_or_create_ribbon_bg(
                    device,
                    ribbon.bind_group_layout(),
                    bathy_view,
                    sampler,
                    scene_color_view,
                    seg_buf,
                );
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("neptune_world_shorebreak_ribbon_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: targets.color,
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
                ribbon.encode_draw(&mut rpass, ribbon_bg, indirect_buf);
            }

            if let Some(ref spindrift) = self.shorebreak_spindrift {
                let spindrift_bg = res.get_or_create_spindrift_bg(
                    device,
                    spindrift.render_bind_group_layout(),
                    spindrift.splats_buffer(),
                    scene_depth_view,
                    bathy_view,
                    sampler,
                );
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("neptune_world_shorebreak_spindrift_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: targets.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: scene_depth_view,
                        depth_ops: None,
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                spindrift.encode_draw(&mut rpass, spindrift_bg);
            }
        }

        // 3. Volumetric curl-LUT mist + 42°/52° spectral rainbow composite
        if let (Some(vapor), Some(particles)) = (&mut self.vapor, &self.particles) {
            let expected_half = [w.div_ceil(2).max(1), h.div_ceil(2).max(1)];
            if vapor.half_size() != expected_half
                || self.vapor_bound_depth.as_ref() != Some(scene_depth_view)
            {
                vapor.resize(device, w, h, scene_depth_view);
                self.vapor_bound_depth = Some(scene_depth_view.clone());
            }
            vapor.set_time_s(self.elapsed_time_s);

            let (sw, sh) = self.config.swe_config.sanitized_dims();
            let domain_center = Vec3::new(
                self.config.swe_domain_origin_xz[0]
                    + 0.5 * (sw as f32) * self.config.swe_config.cell_size,
                self.config.water_level_y + 6.0,
                self.config.swe_domain_origin_xz[1]
                    + 0.5 * (sh as f32) * self.config.swe_config.cell_size,
            );
            let sun_up = if sun_dir.y.abs() > 0.95 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            let sun_forward = (domain_center - (domain_center + sun_dir * 60.0)).normalize_or(Vec3::NEG_Y);
            let sun_view = look_to_rh_mat4(domain_center + sun_dir * 60.0, sun_forward, sun_up);
            let sun_proj = orthographic_rh_mat4(-48.0, 48.0, -48.0, 48.0, 0.5, 120.5);
            let spray_frame = FluidSprayVolumeFrame {
                view_proj: camera.view_proj.to_cols_array_2d(),
                inv_view_proj: camera.inv_view_proj.to_cols_array_2d(),
                sun_view_proj: (sun_proj * sun_view).to_cols_array_2d(),
                sun_depth_range_m: 120.0,
                cam_pos: camera.position.to_array(),
                cam_right: cam_right.to_array(),
                cam_up: cam_up.to_array(),
                cam_forward: cam_forward.to_array(),
                sun_dir: sun_dir.to_array(),
                near: camera.near.max(1e-3),
                far: camera.far.max(camera.near + 1.0),
            };
            if let Some(mv_view) = targets.motion_vectors {
                vapor.encode_pass_with_motion_vectors(
                    queue,
                    encoder,
                    particles.indirect_args_buffer(),
                    &spray_frame,
                    Some(camera.prev_view_proj.to_cols_array_2d()),
                    self.last_dt_s,
                    targets.color,
                    mv_view,
                );
            } else {
                vapor.encode(
                    queue,
                    encoder,
                    particles.indirect_args_buffer(),
                    &spray_frame,
                    targets.color,
                );
            }
        }
    }

    /// Arm non-blocking `map_async` immediately after `queue.submit(...)` (optional helper to
    /// reduce acoustic ring readback latency to ~1 frame).
    pub fn notify_submitted(&self) {
        self.acoustics.notify_submitted();
    }

    /// Poll non-blockingly (`wgpu::PollType::Poll`) and return the latest asynchronously harvested
    /// 64-byte [`NeptuneAcousticTelemetry`] packet (**NEVER stalls the GPU pipeline**).
    #[must_use]
    pub fn latest_acoustics(&self, device: &wgpu::Device) -> NeptuneAcousticTelemetry {
        let _ = self.acoustics.poll_nonblocking(device);
        self.acoustics.latest_telemetry()
    }

    /// Exact live total GPU VRAM allocated across all active Neptune subsystems and fallback
    /// textures, in bytes.
    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        let fallback_color = (self.fallback_size[0] as usize)
            * (self.fallback_size[1] as usize)
            * match self.config.color_format {
                wgpu::TextureFormat::Rgba32Float => 16,
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => 4,
                _ => 8,
            };
        let fallback_depth = (self.fallback_size[0] as usize) * (self.fallback_size[1] as usize) * 4;
        self.ocean.as_ref().map_or(0, IfftOceanGpu::allocated_vram_bytes)
            + self
                .ocean_renderer
                .as_ref()
                .map_or(0, InfiniteOceanRenderer::allocated_vram_bytes)
            + self
                .shorebreak
                .as_ref()
                .map_or(0, ShorebreakField::allocated_vram_bytes)
            + self
                .shorebreak_swash
                .as_ref()
                .map_or(0, ShorebreakSwashMap::allocated_vram_bytes)
            + self
                .shorebreak_ribbon
                .as_ref()
                .map_or(0, ShorebreakRibbonGpu::allocated_vram_bytes)
            + self
                .shorebreak_spindrift
                .as_ref()
                .map_or(0, SpindriftSprayGpu::allocated_vram_bytes)
            + self.swe.as_ref().map_or(0, FluidFluxGpu::allocated_vram_bytes)
            + self
                .coastline
                .as_ref()
                .map_or(0, CoastlineCurlGpu::allocated_vram_bytes)
            + self
                .lip_extractor
                .as_ref()
                .map_or(0, FluidLipExtractorGpu::allocated_vram_bytes)
            + self
                .particles
                .as_ref()
                .map_or(0, FluidParticlesGpu::allocated_vram_bytes)
            + self
                .waterfall
                .as_ref()
                .map_or(0, FluidWaterfallStreaksGpu::allocated_vram_bytes)
            + self
                .vapor
                .as_ref()
                .map_or(0, FluidSprayVolume::allocated_vram_bytes)
            + self.flip.as_ref().map_or(0, FluidFlipGpu::allocated_vram_bytes)
            + self.ssfr.as_ref().map_or(0, FluidSsfrGpu::allocated_vram_bytes)
            + self.acoustics.allocated_vram_bytes()
            + fallback_color
            + fallback_depth
    }

    /// Active world configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &NeptuneWorldConfig {
        &self.config
    }

    /// Active preset topology.
    #[inline]
    #[must_use]
    pub const fn preset(&self) -> NeptunePreset {
        self.config.preset
    }

    /// Total simulated elapsed time in seconds.
    #[inline]
    #[must_use]
    pub const fn elapsed_time_s(&self) -> f32 {
        self.elapsed_time_s
    }

    /// Monotonic simulation step counter.
    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u32 {
        self.frame_index
    }

    /// Borrow the 3-cascade IFFT ocean solver, if enabled.
    #[inline]
    #[must_use]
    pub const fn ocean(&self) -> Option<&IfftOceanGpu> {
        self.ocean.as_ref()
    }

    /// Mutably borrow the 3-cascade IFFT ocean solver, if enabled.
    #[inline]
    pub fn ocean_mut(&mut self) -> Option<&mut IfftOceanGpu> {
        self.ocean.as_mut()
    }

    /// Borrow the infinite CDLOD / hexagonal ocean renderer, if enabled.
    #[inline]
    #[must_use]
    pub const fn ocean_renderer(&self) -> Option<&InfiniteOceanRenderer> {
        self.ocean_renderer.as_ref()
    }

    /// Mutably borrow the infinite CDLOD / hexagonal ocean renderer, if enabled.
    #[inline]
    pub fn ocean_renderer_mut(&mut self) -> Option<&mut InfiniteOceanRenderer> {
        self.ocean_renderer.as_mut()
    }

    /// Borrow the 2.5D shallow-water solver, if enabled.
    #[inline]
    #[must_use]
    pub const fn swe(&self) -> Option<&FluidFluxGpu> {
        self.swe.as_ref()
    }

    /// Mutably borrow the 2.5D shallow-water solver, if enabled.
    #[inline]
    pub fn swe_mut(&mut self) -> Option<&mut FluidFluxGpu> {
        self.swe.as_mut()
    }

    /// Borrow the coastal JFA SDF & 21-frame curl wave solver, if enabled.
    #[inline]
    #[must_use]
    pub const fn coastline(&self) -> Option<&CoastlineCurlGpu> {
        self.coastline.as_ref()
    }

    /// Mutably borrow the coastal JFA SDF & 21-frame curl wave solver, if enabled.
    #[inline]
    pub fn coastline_mut(&mut self) -> Option<&mut CoastlineCurlGpu> {
        self.coastline.as_mut()
    }

    /// Borrow the live GPU cliff-lip waterfall extractor, if enabled.
    #[inline]
    #[must_use]
    pub const fn lip_extractor(&self) -> Option<&FluidLipExtractorGpu> {
        self.lip_extractor.as_ref()
    }

    /// Mutably borrow the live GPU cliff-lip waterfall extractor, if enabled.
    #[inline]
    pub fn lip_extractor_mut(&mut self) -> Option<&mut FluidLipExtractorGpu> {
        self.lip_extractor.as_mut()
    }

    /// Borrow the GPU ballistic mist/spray particle solver, if enabled.
    #[inline]
    #[must_use]
    pub const fn particles(&self) -> Option<&FluidParticlesGpu> {
        self.particles.as_ref()
    }

    /// Mutably borrow the GPU ballistic mist/spray particle solver, if enabled.
    #[inline]
    pub fn particles_mut(&mut self) -> Option<&mut FluidParticlesGpu> {
        self.particles.as_mut()
    }

    /// Borrow the poured-glass waterfall nappe & micro-droplet streak renderer, if enabled.
    #[inline]
    #[must_use]
    pub const fn waterfall(&self) -> Option<&FluidWaterfallStreaksGpu> {
        self.waterfall.as_ref()
    }

    /// Mutably borrow the poured-glass waterfall nappe & micro-droplet streak renderer, if enabled.
    #[inline]
    pub fn waterfall_mut(&mut self) -> Option<&mut FluidWaterfallStreaksGpu> {
        self.waterfall.as_mut()
    }

    /// Borrow the volumetric curl-LUT vapor + rainbow renderer, if enabled.
    #[inline]
    #[must_use]
    pub const fn vapor(&self) -> Option<&FluidSprayVolume> {
        self.vapor.as_ref()
    }

    /// Mutably borrow the volumetric curl-LUT vapor + rainbow renderer, if enabled.
    #[inline]
    pub fn vapor_mut(&mut self) -> Option<&mut FluidSprayVolume> {
        self.vapor.as_mut()
    }

    /// Borrow the narrow-band 3D APIC/FLIP solver, if enabled.
    #[inline]
    #[must_use]
    pub const fn flip(&self) -> Option<&FluidFlipGpu> {
        self.flip.as_ref()
    }

    /// Mutably borrow the narrow-band 3D APIC/FLIP solver, if enabled.
    #[inline]
    pub fn flip_mut(&mut self) -> Option<&mut FluidFlipGpu> {
        self.flip.as_mut()
    }

    /// Borrow the Truong & Yuksel anisotropic SSFR liquid renderer, if enabled.
    #[inline]
    #[must_use]
    pub const fn ssfr(&self) -> Option<&FluidSsfrGpu> {
        self.ssfr.as_ref()
    }

    /// Mutably borrow the Truong & Yuksel anisotropic SSFR liquid renderer, if enabled.
    #[inline]
    pub fn ssfr_mut(&mut self) -> Option<&mut FluidSsfrGpu> {
        self.ssfr.as_mut()
    }

    /// Borrow the 64-byte GPU-to-CPU async hydrodynamic acoustic telemetry ring.
    #[inline]
    #[must_use]
    pub const fn acoustics(&self) -> &NeptuneAcousticRing {
        &self.acoustics
    }

    /// Mutably borrow the 64-byte GPU-to-CPU async hydrodynamic acoustic telemetry ring.
    #[inline]
    pub fn acoustics_mut(&mut self) -> &mut NeptuneAcousticRing {
        &mut self.acoustics
    }

    /// Borrow the curved-bay Eikonal shorebreak field, if enabled.
    #[inline]
    #[must_use]
    pub const fn shorebreak(&self) -> Option<&ShorebreakField> {
        self.shorebreak.as_ref()
    }

    /// Mutably borrow the curved-bay Eikonal shorebreak field, if enabled.
    #[inline]
    pub fn shorebreak_mut(&mut self) -> Option<&mut ShorebreakField> {
        self.shorebreak.as_mut()
    }

    /// Mutably borrow the world's [`ShorebreakConfig`] (synchronized into [`ShorebreakField`] on
    /// the next [`Self::step`] / [`Self::render`]).
    #[inline]
    pub fn shorebreak_config_mut(&mut self) -> &mut ShorebreakConfig {
        &mut self.config.shorebreak_config
    }

    /// Couple the live 3-cascade IFFT ocean configuration (`ocean_config`) into the curved-bay
    /// [`ShorebreakField`] (updating coastal period, wave-train swell scale/direction, and
    /// offshore spindrift wind), returning the computed [`ShorebreakSwellCoupling`].
    pub fn sync_shorebreak_to_ocean(&mut self) -> Option<ShorebreakSwellCoupling> {
        let ocean_cfg = self
            .ocean
            .as_ref()
            .map_or(self.config.ocean_config, |oc| *oc.config());
        self.config.ocean_config = ocean_cfg;
        let sb = self.shorebreak.as_mut()?;
        let coupling = sb.apply_ocean_swell(&ocean_cfg);
        self.config.shorebreak_config = sb.config().clone();
        Some(coupling)
    }

    /// Update the 3-cascade IFFT ocean configuration, rebuild the stationary `h0(k)` spectrum on
    /// GPU when the ocean solver is active, and automatically couple directional swell into
    /// [`ShorebreakField`].
    pub fn set_ocean_config(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ocean_config: IfftOceanConfig,
    ) -> Option<ShorebreakSwellCoupling> {
        self.config.ocean_config = ocean_config;
        if let Some(ref mut ocean) = self.ocean {
            ocean.rebuild_h0_spectrum(device, queue, ocean_config);
            self.config.ocean_config = *ocean.config();
        }
        self.sync_shorebreak_to_ocean()
    }

    /// Inject a high-energy rider rail-carve wake & spray roostertail into the next rotating
    /// [`WaterImpactSlot`] of [`ShorebreakField`], returning the slot index written.
    pub fn inject_rider_carve(
        &mut self,
        world_xz: [f32; 2],
        velocity_xz: [f32; 2],
        rail_angle_rad: f32,
        spray_intensity: f32,
    ) -> Option<usize> {
        self.shorebreak.as_mut().map(|sb| {
            sb.inject_rider_carve(world_xz, velocity_xz, rail_angle_rad, spray_intensity)
        })
    }

    /// Borrow the hysteretic mirror-wet shorebreak swash map, if enabled.
    #[inline]
    #[must_use]
    pub const fn shorebreak_swash(&self) -> Option<&ShorebreakSwashMap> {
        self.shorebreak_swash.as_ref()
    }

    /// Borrow the 3D overhanging shorebreak barrel ribbon & impact roller renderer, if enabled.
    #[inline]
    #[must_use]
    pub const fn shorebreak_ribbon(&self) -> Option<&ShorebreakRibbonGpu> {
        self.shorebreak_ribbon.as_ref()
    }

    /// Borrow the 4D offshore spindrift spray system, if enabled.
    #[inline]
    #[must_use]
    pub const fn shorebreak_spindrift(&self) -> Option<&SpindriftSprayGpu> {
        self.shorebreak_spindrift.as_ref()
    }

    /// Query hollow-barrel tube floor/ceiling clearance, lip thickness, air-pocket test,
    /// inward normal, and constitutive wave zone at `(world_xz, y)` for the current frame time.
    #[inline]
    #[must_use]
    pub fn query_shorebreak_tube(&self, world_xz: [f32; 2], y: f32) -> Option<TubeQueryResult> {
        self.shorebreak
            .as_ref()
            .map(|sb| sb.query_shorebreak_tube(world_xz, y, self.elapsed_time_s))
    }

    /// Evaluate Foreplay / Oxide `WorldQuery::water` coastal water column state over a terrain/seabed
    /// elevation `bed_height_y` at `(world_x, world_z)` for the current world timestamp.
    ///
    /// Returns `None` when dry (`surface_height <= bed_height_y + 0.002 m`) or when inputs are
    /// non-finite.
    #[must_use]
    pub fn sample_water_over_bed(
        &self,
        world_x: f32,
        world_z: f32,
        bed_height_y: f32,
    ) -> Option<CoastalWaterSample> {
        if !world_x.is_finite() || !world_z.is_finite() || !bed_height_y.is_finite() {
            return None;
        }
        if let Some(ref sb) = self.shorebreak {
            if sb.sample_bathymetry(world_x, world_z).is_some() {
                return sb
                    .sample_water_at(world_x, world_z, self.elapsed_time_s, bed_height_y)
                    .map(|s| CoastalWaterSample {
                        surface_height: s.surface_height,
                        depth: s.depth,
                        normal: s.normal,
                        flow_velocity: [s.flow_xz[0], 0.0, s.flow_xz[1]],
                        foam_density: s.foam,
                        breaking_intensity: s.breaking_intensity,
                        wetness: s.wetness,
                        domain: FluidDomain::Ocean,
                    });
            }
        }
        if self.ocean.is_some() || self.swe.is_some() {
            let surface_height = self.config.water_level_y;
            let depth = surface_height - bed_height_y;
            if depth > 0.002 {
                return Some(CoastalWaterSample {
                    surface_height,
                    depth,
                    normal: [0.0, 1.0, 0.0],
                    flow_velocity: [0.0, 0.0, 0.0],
                    foam_density: 0.0,
                    breaking_intensity: 0.0,
                    wetness: 1.0,
                    domain: if self.ocean.is_some() {
                        FluidDomain::Ocean
                    } else {
                        FluidDomain::LocalFluxPool
                    },
                });
            }
        }
        None
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct WorldShorebreakUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    cam_time: [f32; 4],
    sun_dt: [f32; 4],
    sun_color_sss: [f32; 4],
    ambient_sea: [f32; 4],
    sky_zenith_period: [f32; 4],
    sky_horizon_tau: [f32; 4],
    jerlov_churn: [f32; 4],
    domain_rect: [f32; 4],
    wind_grid: [f32; 4],
    viewport_planes: [f32; 4],
    impacts: [WaterImpactSlot; 8],
}

const _: () = assert!(std::mem::size_of::<WorldShorebreakUniforms>() == 608);

const SHOREBREAK_LIP_COUNT_WGSL: &str = r#"
struct ShorebreakLipSegment {
    pos_q: vec4<f32>,
    vel_tau: vec4<f32>,
    outward_meta: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> lip_segs: array<ShorebreakLipSegment>;
@group(0) @binding(1) var<storage, read_write> out_count: array<u32>;

var<workgroup> wg_sum: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_count_shorebreak_lips(@builtin(local_invocation_index) tid: u32) {
    let n = arrayLength(&lip_segs);
    var local_cnt = 0u;
    var i = tid;
    loop {
        if (i >= n) {
            break;
        }
        if (lip_segs[i].pos_q.w > 0.0005) {
            local_cnt += 1u;
        }
        i += 64u;
    }
    wg_sum[tid] = local_cnt;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] += wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    if (tid == 0u) {
        out_count[0] = wg_sum[0];
        out_count[1] = wg_sum[0];
    }
}
"#;

struct ShorebreakWorldGpuResources {
    uniforms_buf: wgpu::Buffer,
    _dummy_depth_tex: wgpu::Texture,
    dummy_depth_view: wgpu::TextureView,
    lip_count_buf: wgpu::Buffer,
    lip_count_pipeline: wgpu::ComputePipeline,
    lip_count_bg: Option<wgpu::BindGroup>,
    cached_ribbon_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    cached_spindrift_bg: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl ShorebreakWorldGpuResources {
    fn new(device: &wgpu::Device, sb: &ShorebreakField) -> Result<Self, NeptuneError> {
        let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neptune_world_shorebreak_uniforms"),
            size: std::mem::size_of::<WorldShorebreakUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("neptune_world_shorebreak_dummy_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: sb.config().depth_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let lip_count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neptune_world_shorebreak_lip_count"),
            contents: bytemuck::cast_slice(&[0_u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neptune_world_shorebreak_lip_count_cs"),
            source: wgpu::ShaderSource::Wgsl(SHOREBREAK_LIP_COUNT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neptune_world_shorebreak_lip_count_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("neptune_world_shorebreak_lip_count_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let lip_count_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_count_shorebreak_lips"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_count_shorebreak_lips"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let lip_count_bg = sb.lip_segments_buffer().map(|lip_buf| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neptune_world_shorebreak_lip_count_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lip_count_buf.as_entire_binding(),
                    },
                ],
            })
        });

        Ok(Self {
            uniforms_buf,
            _dummy_depth_tex: dummy_depth_tex,
            dummy_depth_view,
            lip_count_buf,
            lip_count_pipeline,
            lip_count_bg,
            cached_ribbon_bg: None,
            cached_spindrift_bg: None,
        })
    }

    fn get_or_create_ribbon_bg(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        bathy_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        scene_color_view: &wgpu::TextureView,
        seg_buf: &wgpu::Buffer,
    ) -> &wgpu::BindGroup {
        let needs_rebuild = !matches!(
            &self.cached_ribbon_bg,
            Some((cached_view, _)) if cached_view == scene_color_view
        );
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neptune_world_shorebreak_ribbon_bg"),
                layout,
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
                        resource: wgpu::BindingResource::TextureView(scene_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.dummy_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: seg_buf.as_entire_binding(),
                    },
                ],
            });
            self.cached_ribbon_bg = Some((scene_color_view.clone(), bg));
        }
        &self
            .cached_ribbon_bg
            .as_ref()
            .expect("ribbon bind group just populated")
            .1
    }

    fn get_or_create_spindrift_bg(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        splats_buf: &wgpu::Buffer,
        scene_depth_view: &wgpu::TextureView,
        bathy_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> &wgpu::BindGroup {
        let needs_rebuild = !matches!(
            &self.cached_spindrift_bg,
            Some((cached_view, _)) if cached_view == scene_depth_view
        );
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neptune_world_shorebreak_spindrift_bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: splats_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(scene_depth_view),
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
            self.cached_spindrift_bg = Some((scene_depth_view.clone(), bg));
        }
        &self
            .cached_spindrift_bg
            .as_ref()
            .expect("spindrift bind group just populated")
            .1
    }
}

fn look_to_rh_mat4(eye: Vec3, forward: Vec3, up: Vec3) -> Mat4 {
    let f = forward.normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

fn perspective_rh_mat4(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan().max(1e-4);
    let inv_nf = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect.max(1e-4), 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
        Vec4::new(0.0, 0.0, near * far * inv_nf, 0.0),
    )
}

fn orthographic_rh_mat4(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rml = right - left;
    let tmb = top - bottom;
    let nmf = near - far;
    Mat4::from_cols(
        Vec4::new(2.0 / rml, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / tmb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / nmf, 0.0),
        Vec4::new(-(right + left) / rml, -(top + bottom) / tmb, near / nmf, 1.0),
    )
}

fn create_fallback_scene_color(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("neptune_world_fallback_scene_color"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn create_fallback_scene_depth(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("neptune_world_fallback_scene_depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn encode_clear_fallbacks(
    encoder: &mut wgpu::CommandEncoder,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
) {
    let _cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("neptune_world_clear_fallbacks"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.10,
                    g: 0.14,
                    b: 0.18,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
}

fn encode_clear_depth_only(encoder: &mut wgpu::CommandEncoder, depth_view: &wgpu::TextureView) {
    let _dpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("neptune_world_clear_shorebreak_dummy_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
}

fn build_preset_swe_cells(
    config: &NeptuneWorldConfig,
    shorebreak: Option<&ShorebreakField>,
) -> Vec<GpuFluxCell> {
    let (w, h) = config.swe_config.sanitized_dims();
    let mut cells = vec![GpuFluxCell::default(); (w as usize) * (h as usize)];
    let water_y = config.water_level_y;

    match config.preset {
        NeptunePreset::WaterfallAndPlungePool | NeptunePreset::FullConvergence => {
            let cliff_x = (w * 3) / 8;
            let ramp_end = cliff_x + 4;
            let z_lo = (h * 5) / 16;
            let z_hi = (h * 11) / 16;
            let cliff_y = water_y + 14.0;
            let pool_bed_y = water_y - 2.0;

            for z in 0..h {
                for x in 0..w {
                    let idx = (z * w + x) as usize;
                    let bed = if x <= cliff_x {
                        cliff_y
                    } else if x <= ramp_end {
                        let t = (x - cliff_x) as f32 / ((ramp_end - cliff_x).max(1) as f32);
                        cliff_y * (1.0 - t) + pool_bed_y * t
                    } else {
                        pool_bed_y
                    };
                    let (depth, vx, foam, crest) = if x <= cliff_x + 2 && (z_lo..z_hi).contains(&z)
                    {
                        (0.44, 3.5, 0.25, 0.15)
                    } else if x >= ramp_end + 2 {
                        (water_y - pool_bed_y, 0.2, 0.18, 0.10)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    cells[idx] = GpuFluxCell {
                        terrain_height: bed,
                        water_depth: depth,
                        vel_x: vx,
                        foam_density: foam,
                        breaking_crest: crest,
                        ..GpuFluxCell::default()
                    };
                }
            }
        }
        NeptunePreset::OpenOceanAndCoast => {
            // Curved tropical crescent cove + shallow offshore sandbar matching ShorebreakConfig::curved_emerald_cove().
            let owned_sb;
            let sb = if let Some(existing) = shorebreak {
                existing
            } else {
                owned_sb = ShorebreakField::new_cpu(config.shorebreak_config.clone());
                &owned_sb
            };
            let ox = config.swe_domain_origin_xz[0];
            let oz = config.swe_domain_origin_xz[1];
            let dx = config.swe_config.cell_size.max(1e-3);
            let sea_delta = water_y - sb.config().sea_level_y;

            for z in 0..h {
                let wz = oz + ((z as f32) + 0.5) * dx;
                for x in 0..w {
                    let wx = ox + ((x as f32) + 0.5) * dx;
                    let idx = (z * w + x) as usize;
                    if let Some(bathy) = sb.sample_bathymetry(wx, wz) {
                        let bed = bathy.bed_height_y + sea_delta;
                        let depth = (water_y - bed).max(0.0);
                        let in_surf = (0.0..=24.0).contains(&bathy.shore_distance_m);
                        let speed = if depth > 0.05 { 1.25 } else { 0.0 };
                        cells[idx] = GpuFluxCell {
                            terrain_height: bed,
                            water_depth: depth,
                            vel_x: speed * bathy.wave_dir_xz[0],
                            vel_z: speed * bathy.wave_dir_xz[1],
                            foam_density: if in_surf { 0.42 } else { 0.0 },
                            breaking_crest: if in_surf { 0.30 } else { 0.0 },
                            wetness_mask: if bathy.shore_distance_m >= -3.0 { 1.0 } else { 0.0 },
                            ..GpuFluxCell::default()
                        };
                    } else {
                        let shore_x = (w * 7) / 16;
                        let bed = if x < shore_x {
                            water_y - 0.08 * ((shore_x - x) as f32)
                        } else {
                            water_y + 0.06 * ((x - shore_x) as f32)
                        };
                        let depth = (water_y - bed).max(0.0);
                        let in_surf = x <= shore_x && x + 24 >= shore_x;
                        cells[idx] = GpuFluxCell {
                            terrain_height: bed,
                            water_depth: depth,
                            vel_x: if depth > 0.05 { 1.25 } else { 0.0 },
                            foam_density: if in_surf { 0.42 } else { 0.0 },
                            breaking_crest: if in_surf { 0.30 } else { 0.0 },
                            wetness_mask: if x <= shore_x + 6 { 1.0 } else { 0.0 },
                            ..GpuFluxCell::default()
                        };
                    }
                }
            }
        }
    }
    cells
}

fn build_initial_flip_particles(cfg: &FlipGridConfig, water_level_y: f32) -> Vec<GpuFlipParticle> {
    let count = cfg.sanitized_particle_count() as usize;
    let [nx, ny, nz] = cfg.sanitized_dims();
    let dx = cfg.voxel_size.max(0.05);
    let span_x = (nx as f32) * dx * 0.5;
    let span_y = (ny as f32) * dx * 0.45;
    let span_z = (nz as f32) * dx * 0.6;
    let cx = cfg.grid_origin[0] + 0.5 * (nx as f32) * dx;
    let cz = cfg.grid_origin[2] + 0.5 * (nz as f32) * dx;

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let h1 = ((i as u32).wrapping_mul(747_796_405).wrapping_add(2_891_336_453)) as f32
            / u32::MAX as f32;
        let h2 = ((i as u32).wrapping_mul(265_443_576_1).wrapping_add(1_013_904_223)) as f32
            / u32::MAX as f32;
        let h3 = ((i as u32).wrapping_mul(2_246_822_519).wrapping_add(326_648_991_7)) as f32
            / u32::MAX as f32;

        let px = cx + (h1 - 0.5) * span_x;
        let py = water_level_y + 0.15 + h2 * span_y;
        let pz = cz + (h3 - 0.5) * span_z;
        out.push(GpuFlipParticle::new_liquid(
            [px, py, pz],
            [1.6, -4.5 - 3.5 * h2, (h3 - 0.5) * 1.2],
            0.16,
            (i as u32) + 1,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Instant;

    use crate::{WgpuRenderDevice, f16_bits_to_f32};

    static WORLD_METAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn make_hdr_target(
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
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn make_mv_target(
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
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn make_depth_target(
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
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn clear_targets(
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        hdr_view: &wgpu::TextureView,
        mv_view: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
    ) {
        {
            let _c1 = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world_test_clear_scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.11,
                            b: 0.15,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        let mut color_atts = vec![Some(wgpu::RenderPassColorAttachment {
            view: hdr_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })];
        if let Some(mv) = mv_view {
            color_atts.push(Some(wgpu::RenderPassColorAttachment {
                view: mv,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }));
        }
        let _c2 = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world_test_clear_targets"),
            color_attachments: &color_atts,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }

    fn readback_rgba16f(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<[f32; 4]> {
        let row_bytes = w * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = row_bytes.div_ceil(align) * align;
        let buf_size = u64::from(padded_row) * u64::from(h);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_test_rgba16f_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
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
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll rgba16f");
        let view = staging.slice(..).get_mapped_range().expect("map rgba16f");
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let row = &view[y * padded_row as usize..y * padded_row as usize + row_bytes as usize];
            for x in 0..w as usize {
                let p = &row[x * 8..x * 8 + 8];
                let r = f16_bits_to_f32(u16::from_le_bytes([p[0], p[1]]));
                let g = f16_bits_to_f32(u16::from_le_bytes([p[2], p[3]]));
                let b = f16_bits_to_f32(u16::from_le_bytes([p[4], p[5]]));
                let a = f16_bits_to_f32(u16::from_le_bytes([p[6], p[7]]));
                out.push([r, g, b, a]);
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
        w: u32,
        h: u32,
    ) -> Vec<[f32; 2]> {
        let row_bytes = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = row_bytes.div_ceil(align) * align;
        let buf_size = u64::from(padded_row) * u64::from(h);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world_test_rg16f_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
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
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll rg16f");
        let view = staging.slice(..).get_mapped_range().expect("map rg16f");
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let row = &view[y * padded_row as usize..y * padded_row as usize + row_bytes as usize];
            for x in 0..w as usize {
                let p = &row[x * 4..x * 4 + 4];
                let u = f16_bits_to_f32(u16::from_le_bytes([p[0], p[1]]));
                let v = f16_bits_to_f32(u16::from_le_bytes([p[2], p[3]]));
                out.push([u, v]);
            }
        }
        drop(view);
        staging.unmap();
        out
    }

    #[test]
    fn neptune_world_waterfall_preset_steps_renders_and_reports_acoustics() {
        let _gpu_guard = WORLD_METAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter required for NeptuneWorld waterfall test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (w, h) = (1280_u32, 720_u32);
        let mut world = NeptuneWorld::waterfall_and_plunge_pool(device, queue, w, h)
            .expect("init WaterfallAndPlungePool NeptuneWorld");

        let mut camera = NeptuneCameraView::look_at(
            Vec3::new(14.0, 7.5, 18.0),
            Vec3::new(-4.0, 5.5, 0.0),
            Vec3::Y,
            55.0,
            w,
            h,
            0.1,
            2000.0,
        );

        let (_scene_tex, scene_view) = make_hdr_target(device, "wf_scene_hdr", w, h);
        let (hdr_tex, hdr_view) = make_hdr_target(device, "wf_target_hdr", w, h);
        let (mv_tex, mv_view) = make_mv_target(device, "wf_target_mv", w, h);
        let (_depth_tex, depth_view) = make_depth_target(device, "wf_depth", w, h);

        // Verify camera basis reconstruction matches look_at accurately.
        let (v_mat, p_mat, right, up, fwd) = camera.extract_basis_and_mats();
        assert!((right.length() - 1.0).abs() < 1e-4);
        assert!((up.length() - 1.0).abs() < 1e-4);
        assert!((fwd.length() - 1.0).abs() < 1e-4);
        assert!(((p_mat * v_mat) - camera.view_proj).abs_diff_eq(Mat4::ZERO, 1e-3));

        // Run 5 frames: frame 0 minimal targets (None depth/color/MV), frames 1..=2 standard, frames 3..=4 with Rg16Float motion vectors!
        let t0 = Instant::now();
        for frame in 0..5_u32 {
            let mut enc = device.create_command_encoder(&Default::default());
            let use_mv = frame >= 3;
            clear_targets(
                &mut enc,
                &scene_view,
                &hdr_view,
                use_mv.then_some(&mv_view),
                &depth_view,
            );
            world.step(device, queue, &mut enc, 1.0 / 60.0, &camera);
            let targets = if frame == 0 {
                NeptuneRenderTargets {
                    color: &hdr_view,
                    scene_depth: None,
                    scene_color: None,
                    motion_vectors: None,
                }
            } else {
                NeptuneRenderTargets {
                    color: &hdr_view,
                    scene_depth: Some(&depth_view),
                    scene_color: Some(&scene_view),
                    motion_vectors: use_mv.then_some(&mv_view),
                }
            };
            world.render(device, queue, &mut enc, &camera, &targets);
            queue.submit(Some(enc.finish()));
            world.notify_submitted();

            let x = 14.0 + 0.12 * (frame as f32 + 1.0);
            camera.advance_look_at(Vec3::new(x, 7.5, 18.0), Vec3::new(-4.0, 5.5, 0.0), Vec3::Y, 55.0);
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("flush 5 waterfall world frames");
        let ms_per_frame = (t0.elapsed().as_secs_f64() * 1000.0) / 5.0;

        let acoustics = world.latest_acoustics(device);
        assert!(
            acoustics.total_discharge_q > 0.0,
            "expected positive waterfall discharge Q, got {}",
            acoustics.total_discharge_q
        );
        assert!(
            acoustics.impact_power_watts > 0.0,
            "expected positive plunge impact power, got {}",
            acoustics.impact_power_watts
        );
        assert!(acoustics.swe_breaking_energy > 0.0);
        assert!(acoustics.active_lip_count > 0);
        assert!(acoustics.active_particle_count > 0);
        assert!(acoustics.dominant_frequency_hz > 50.0);

        let hdr_px = readback_rgba16f(device, queue, &hdr_tex, w, h);
        let mv_px = readback_rg16f(device, queue, &mv_tex, w, h);
        let non_zero_hdr = hdr_px
            .iter()
            .filter(|px| {
                px.iter().all(|c| c.is_finite())
                    && (px[0] + px[1] + px[2] + px[3]).abs() > 1e-3
            })
            .count();
        let non_zero_mv = mv_px
            .iter()
            .filter(|mv| mv[0].is_finite() && mv[1].is_finite() && (mv[0].abs() + mv[1].abs()) > 1e-4)
            .count();
        assert!(
            non_zero_hdr > 2_000,
            "expected non-zero rendered waterfall/vapor pixels, got {non_zero_hdr}"
        );
        assert!(
            non_zero_mv > 1_000,
            "expected non-zero Rg16Float motion vectors, got {non_zero_mv}"
        );

        let total_vram = world.total_vram_bytes();
        assert!(total_vram > 0);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");

        println!(
            "[WORLD WATERFALL METAL 720p] {ms_per_frame:.2} ms/frame | vram={:.2} MB ({total_vram} B) | hdr_px={non_zero_hdr} | mv_px={non_zero_mv} | Q={:.2} m^3/s | P={:.1} kW | lips={} | particles={} | f_dom={:.1} Hz",
            total_vram as f64 / (1024.0 * 1024.0),
            acoustics.total_discharge_q,
            acoustics.impact_power_watts * 0.001,
            acoustics.active_lip_count,
            acoustics.active_particle_count,
            acoustics.dominant_frequency_hz
        );
    }

    #[test]
    fn neptune_world_open_ocean_and_full_convergence_presets_step_cleanly() {
        let _gpu_guard = WORLD_METAL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dev_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
            if cfg!(target_os = "macos") {
                panic!("macOS Metal adapter required for NeptuneWorld ocean & convergence test");
            }
            return;
        };

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (w, h) = (1280_u32, 720_u32);
        let camera = NeptuneCameraView::look_at(
            Vec3::new(14.0, 7.5, 18.0),
            Vec3::new(-4.0, 5.5, 0.0),
            Vec3::Y,
            55.0,
            w,
            h,
            0.1,
            2000.0,
        );
        let (_scene_tex, scene_view) = make_hdr_target(device, "conv_scene_hdr", w, h);
        let (hdr_tex, hdr_view) = make_hdr_target(device, "conv_target_hdr", w, h);
        let (mv_tex, mv_view) = make_mv_target(device, "conv_target_mv", w, h);
        let (_depth_tex, depth_view) = make_depth_target(device, "conv_depth", w, h);

        // 1. OpenOceanAndCoast preset
        let mut ocean_world = NeptuneWorld::open_ocean_and_coast(device, queue, w, h)
            .expect("init OpenOceanAndCoast NeptuneWorld");
        assert!(ocean_world.ocean().is_some());
        assert!(ocean_world.ocean_renderer().is_some());
        assert!(ocean_world.shorebreak().is_some());
        assert!(ocean_world.shorebreak_swash().is_some());
        assert!(ocean_world.shorebreak_ribbon().is_some());
        assert!(ocean_world.shorebreak_spindrift().is_some());
        assert!(ocean_world.swe().is_some());
        assert!(ocean_world.coastline().is_some());
        assert!(ocean_world.particles().is_some());
        assert!(ocean_world.vapor().is_some());
        assert!(ocean_world.config().ocean_render_config.clear_color_on_render);
        assert!(ocean_world.config().ocean_render_config.clear_depth_on_render);

        let t_oc_0 = Instant::now();
        for _ in 0..4 {
            let mut enc = device.create_command_encoder(&Default::default());
            clear_targets(&mut enc, &scene_view, &hdr_view, None, &depth_view);
            ocean_world.step(device, queue, &mut enc, 1.0 / 60.0, &camera);
            let targets = NeptuneRenderTargets {
                color: &hdr_view,
                scene_depth: Some(&depth_view),
                scene_color: Some(&scene_view),
                motion_vectors: None,
            };
            ocean_world.render(device, queue, &mut enc, &camera, &targets);
            queue.submit(Some(enc.finish()));
            ocean_world.notify_submitted();
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("flush OpenOceanAndCoast");
        let ocean_ms_per_frame = (t_oc_0.elapsed().as_secs_f64() * 1000.0) / 4.0;
        let ocean_acoustics = ocean_world.latest_acoustics(device);
        assert!(ocean_acoustics.swe_breaking_energy > 0.0);
        assert!(ocean_acoustics.peak_wave_height_m > 0.0);
        assert!((0.0..=1.0).contains(&ocean_acoustics.ocean_whitecap_coverage));
        assert!(ocean_world.query_shorebreak_tube([-6.0, 0.0], 0.4).is_some());
        assert!(ocean_world.sample_water_over_bed(-18.0, 0.0, -2.5).is_some());
        assert!(ocean_world.sample_water_over_bed(55.0, 0.0, 3.0).is_none());

        let expected_ocean_vram = ocean_world.ocean().unwrap().allocated_vram_bytes()
            + ocean_world.ocean_renderer().unwrap().allocated_vram_bytes()
            + ocean_world.shorebreak().unwrap().allocated_vram_bytes()
            + ocean_world.shorebreak_swash().unwrap().allocated_vram_bytes()
            + ocean_world.shorebreak_ribbon().unwrap().allocated_vram_bytes()
            + ocean_world.shorebreak_spindrift().unwrap().allocated_vram_bytes()
            + ocean_world.swe().unwrap().allocated_vram_bytes()
            + ocean_world.coastline().unwrap().allocated_vram_bytes()
            + ocean_world.particles().unwrap().allocated_vram_bytes()
            + ocean_world.vapor().unwrap().allocated_vram_bytes()
            + ocean_world.acoustics().allocated_vram_bytes()
            + (w as usize) * (h as usize) * 12;
        assert_eq!(ocean_world.total_vram_bytes(), expected_ocean_vram);

        // 2. FullConvergence preset (all subsystems active!)
        let mut full_world = NeptuneWorld::full_convergence(device, queue, w, h)
            .expect("init FullConvergence NeptuneWorld");
        assert!(full_world.ocean().is_some());
        assert!(full_world.ocean_renderer().is_some());
        assert!(full_world.shorebreak().is_some());
        assert!(full_world.shorebreak_swash().is_some());
        assert!(full_world.shorebreak_ribbon().is_some());
        assert!(full_world.shorebreak_spindrift().is_some());
        assert!(full_world.swe().is_some());
        assert!(full_world.coastline().is_some());
        assert!(full_world.lip_extractor().is_some());
        assert!(full_world.particles().is_some());
        assert!(full_world.waterfall().is_some());
        assert!(full_world.vapor().is_some());
        assert!(full_world.flip().is_some());
        assert!(full_world.ssfr().is_some());
        assert!(!full_world.config().ocean_render_config.clear_color_on_render);
        assert!(!full_world.config().ocean_render_config.clear_depth_on_render);

        let t_fc_0 = Instant::now();
        for frame in 0..4_u32 {
            let mut enc = device.create_command_encoder(&Default::default());
            clear_targets(&mut enc, &scene_view, &hdr_view, Some(&mv_view), &depth_view);
            full_world.step(device, queue, &mut enc, 1.0 / 60.0, &camera);
            let targets = NeptuneRenderTargets {
                color: &hdr_view,
                scene_depth: Some(&depth_view),
                scene_color: Some(&scene_view),
                motion_vectors: (frame >= 2).then_some(&mv_view),
            };
            full_world.render(device, queue, &mut enc, &camera, &targets);
            queue.submit(Some(enc.finish()));
            full_world.notify_submitted();
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("flush FullConvergence");
        let full_ms_per_frame = (t_fc_0.elapsed().as_secs_f64() * 1000.0) / 4.0;
        let full_acoustics = full_world.latest_acoustics(device);
        assert!(full_acoustics.total_discharge_q > 0.0);
        assert!(full_acoustics.impact_power_watts > 0.0);
        assert!(full_acoustics.peak_wave_height_m > 0.0);

        let hdr_px = readback_rgba16f(device, queue, &hdr_tex, w, h);
        let mv_px = readback_rg16f(device, queue, &mv_tex, w, h);
        let non_zero_hdr = hdr_px
            .iter()
            .filter(|px| px.iter().all(|c| c.is_finite()) && (px[0] + px[1] + px[2] + px[3]).abs() > 1e-3)
            .count();
        let non_zero_mv = mv_px
            .iter()
            .filter(|mv| mv[0].is_finite() && mv[1].is_finite() && (mv[0].abs() + mv[1].abs()) > 1e-4)
            .count();
        assert!(non_zero_hdr > 2_000, "FullConvergence must draw non-zero HDR pixels");
        assert!(non_zero_mv > 1_000, "FullConvergence must draw non-zero Rg16Float motion vectors");

        let expected_full_vram = full_world.ocean().unwrap().allocated_vram_bytes()
            + full_world.ocean_renderer().unwrap().allocated_vram_bytes()
            + full_world.shorebreak().unwrap().allocated_vram_bytes()
            + full_world.shorebreak_swash().unwrap().allocated_vram_bytes()
            + full_world.shorebreak_ribbon().unwrap().allocated_vram_bytes()
            + full_world.shorebreak_spindrift().unwrap().allocated_vram_bytes()
            + full_world.swe().unwrap().allocated_vram_bytes()
            + full_world.coastline().unwrap().allocated_vram_bytes()
            + full_world.lip_extractor().unwrap().allocated_vram_bytes()
            + full_world.particles().unwrap().allocated_vram_bytes()
            + full_world.waterfall().unwrap().allocated_vram_bytes()
            + full_world.vapor().unwrap().allocated_vram_bytes()
            + full_world.flip().unwrap().allocated_vram_bytes()
            + full_world.ssfr().unwrap().allocated_vram_bytes()
            + full_world.acoustics().allocated_vram_bytes()
            + (w as usize) * (h as usize) * 12;
        assert_eq!(full_world.total_vram_bytes(), expected_full_vram);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error: {err:?}");

        println!(
            "[WORLD OPEN OCEAN 720p] {ocean_ms_per_frame:.2} ms/frame | vram={:.2} MB ({expected_ocean_vram} B) | SWE_E={:.1} J | whitecap={:.3} | peak_wave={:.2} m",
            expected_ocean_vram as f64 / (1024.0 * 1024.0),
            ocean_acoustics.swe_breaking_energy,
            ocean_acoustics.ocean_whitecap_coverage,
            ocean_acoustics.peak_wave_height_m
        );
        println!(
            "[WORLD FULL CONVERGENCE 720p] {full_ms_per_frame:.2} ms/frame | vram={:.2} MB ({expected_full_vram} B) | hdr_px={non_zero_hdr} | mv_px={non_zero_mv} | Q={:.2} m^3/s | P={:.1} kW | peak_wave={:.2} m | f_dom={:.1} Hz",
            expected_full_vram as f64 / (1024.0 * 1024.0),
            full_acoustics.total_discharge_q,
            full_acoustics.impact_power_watts * 0.001,
            full_acoustics.peak_wave_height_m,
            full_acoustics.dominant_frequency_hz
        );
    }
}
