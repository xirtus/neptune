// SPDX-License-Identifier: MPL-2.0
//! **Neptune** — Pure-Rust Real-Time GPU Liquid, Waterfall & Ocean Simulation Engine (`MPL-2.0`).
//!
//! Neptune is a standalone, engine-agnostic `wgpu 30` fluid physics and rendering library designed
//! to plug cleanly into any Rust graphics stack (Metal, Vulkan, DirectX 12, WebGPU):
//!
//! - [`swe`] & [`swe_exact`]: Real-time 2.5D Shallow Water Equations (rivers, plunge pools,
//!   coastlines, beaches), GPU Jacobian chromatic caustics, normal maps, inverse SDF masks,
//!   interaction ripples, and coastline curl waves.
//! - [`ocean`]: 3-cascade GPU IFFT ocean spectrum solver (quartic chop, Jacobian foam, Toksvig
//!   roughness, Jerlov 1C crest subsurface scattering).
//! - [`flip`]: Narrow-band 3D GPU APIC/FLIP solver with 2-level Multigrid Red-Black SOR pressure
//!   projection, smooth 3D SDF boulder collision, Ihmsen whitewater, and Drucker-Prager granular
//!   wet sand.
//! - [`ssfr`]: Truong & Yuksel narrow-range bilateral + velocity-aligned anisotropic ellipsoid
//!   Screen-Space Fluid Rendering (`IOR = 1.333` Snell refraction, Beer-Lambert absorption).
//! - [`lip_extractor`]: Sub-0.1 ms live GPU SWE cliff-lip outflow & parabolic rock-impact detector
//!   emitting 48-byte [`lip_extractor::GpuLipSegment`] records.
//! - [`waterfall`]: Detached curved 3D poured-glass lens nappe ribbons (depth-validated refraction,
//!   speed-invariant advected octaves, collision-curated whitewater) + `262,144` stateless `1/120 s`
//!   silky motion-blurred micro-droplet streaks.
//! - [`particles`]: 65,536-packet GPU ballistic fluid particles with physical Weber-number breakup,
//!   3D rock-ledge outward ricochet fans, and a `32×32` 2D entrained-air downdraft velocity field.
//! - [`vapor`]: 3-pass sun-view self-shadowing + half-res optical-depth thickness + 3D curl-swirled
//!   elemental vapor volumetric composite.
//! - [`water`], [`surface`], & [`buoyancy`]: Multi-cascade JONSWAP/Gerstner CPU/GPU water,
//!   unified [`surface::SampleFluidSurface`] queries, and rigid-body Archimedes buoyancy.

#[cfg(feature = "acoustics")]
pub mod acoustics;
pub mod buoyancy;
pub mod error;
#[cfg(feature = "flip")]
pub mod flip;
#[cfg(feature = "waterfall")]
pub mod lip_extractor;
#[cfg(feature = "ocean")]
pub mod ocean;
#[cfg(feature = "ocean")]
pub mod ocean_query;
#[cfg(feature = "ocean")]
pub mod ocean_render;
#[cfg(feature = "ocean")]
pub mod ocean_rt;
#[cfg(feature = "ocean")]
pub mod shorebreak;
#[cfg(feature = "particles")]
pub mod particles;
#[cfg(feature = "ssfr")]
pub mod ssfr;
pub mod surface;
#[cfg(feature = "swe")]
pub mod swe;
#[cfg(feature = "swe")]
pub mod swe_exact;
#[cfg(feature = "vapor")]
pub mod vapor;
pub mod water;
#[cfg(feature = "waterfall")]
pub mod waterfall;
#[cfg(feature = "world")]
pub mod world;

pub use buoyancy::{
    FloatingRigidBody, FluidTubeSample, FluidTubeSampler, SurfRiderInput, SurfboardConfig,
    SurfboardState, TubeRideTelemetry, step_surfboard_on_tube,
};
pub use error::{f16_bits_to_f32, FeelSpecKnob, NeptuneCapabilities, NeptuneDevice, NeptuneError};

#[cfg(test)]
pub(crate) struct WgpuRenderDevice {
    inner: Option<NeptuneDevice>,
}

#[cfg(test)]
impl WgpuRenderDevice {
    pub(crate) fn new_or_fallback() -> Self {
        Self {
            inner: NeptuneDevice::new_headless_blocking().ok(),
        }
    }

    pub(crate) fn device(&self) -> Option<&wgpu::Device> {
        self.inner.as_ref().map(NeptuneDevice::device)
    }

    pub(crate) fn queue(&self) -> Option<&wgpu::Queue> {
        self.inner.as_ref().map(NeptuneDevice::queue)
    }

    #[allow(dead_code)]
    pub(crate) fn capabilities(&self) -> Option<NeptuneCapabilities> {
        self.inner.as_ref().map(NeptuneDevice::capabilities)
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) struct PerspectiveCamera3D {
    pub(crate) position: bevy_math::Vec3,
    pub(crate) rotation: bevy_math::Quat,
    pub(crate) fov_y_degrees: f32,
    pub(crate) aspect: f32,
    pub(crate) near: f32,
    pub(crate) far: f32,
}

#[cfg(test)]
#[allow(dead_code)]
impl PerspectiveCamera3D {
    pub(crate) fn new(position: bevy_math::Vec3, fov_y_degrees: f32, aspect: f32) -> Self {
        Self {
            position,
            rotation: bevy_math::Quat::IDENTITY,
            fov_y_degrees,
            aspect,
            near: 0.1,
            far: 500.0,
        }
    }

    #[allow(deprecated)]
    pub(crate) fn look_at(&mut self, target: bevy_math::Vec3, up: bevy_math::Vec3) {
        let view = bevy_math::Mat4::look_at_rh(self.position, target, up);
        let (_, rot, _) = view.inverse().to_scale_rotation_translation();
        self.rotation = rot;
    }

    #[allow(deprecated)]
    pub(crate) fn view_projection_matrix(&self) -> bevy_math::Mat4 {
        let forward = self.rotation * -bevy_math::Vec3::Z;
        let up = self.rotation * bevy_math::Vec3::Y;
        let view = bevy_math::Mat4::look_to_rh(self.position, forward, up);
        let proj = bevy_math::Mat4::perspective_rh(
            self.fov_y_degrees.to_radians(),
            self.aspect,
            self.near,
            self.far,
        );
        proj * view
    }
}
#[cfg(feature = "acoustics")]
pub use acoustics::{AcousticReduceSources, NeptuneAcousticRing, NeptuneAcousticTelemetry};
#[cfg(feature = "flip")]
pub use flip::{FlipGridConfig, FlipParticlePhase, FlipPressureSolver, FluidFlipGpu, GpuFlipParticle};
#[cfg(feature = "waterfall")]
pub use lip_extractor::{
    extract_lip_segments_cpu, FluidLipExtractorConfig, FluidLipExtractorGpu, GpuLipSegment,
    LIP_SEGMENT_STRIDE_BYTES,
};
#[cfg(feature = "ocean")]
pub use ocean::{IfftOceanConfig, IfftOceanGpu, WhitecapCalibration, monahan_whitecap_fraction};
#[cfg(feature = "ocean")]
pub use ocean_query::{OceanQueryBatch, OceanQueryRing, OceanQueryStamp};
#[cfg(feature = "ocean")]
pub use ocean_render::{InfiniteOceanCamera, InfiniteOceanConfig, InfiniteOceanRenderer};
#[cfg(feature = "ocean")]
pub use ocean_rt::{OceanRayTracedScene, OceanRayTracingConfig};
#[cfg(feature = "ocean")]
pub use shorebreak::{
    BathymetrySample, BreakerTypeKind, GpuBreakerSegment, IrribarrenProfile, ShorebreakCamera,
    ShorebreakConfig, ShorebreakField, ShorebreakLipSegment, ShorebreakRibbonGpu,
    ShorebreakSceneRenderer, ShorebreakSwashMap, ShorebreakSwellCoupling, ShorebreakWaveTrain,
    SpindriftSprayGpu, TubeQueryResult, WAVE_RESPONSE_CARDS, WaterImpactSlot, WaveResponseCard,
    WaveZone, classify_irribarren_breaker,
};
#[cfg(feature = "particles")]
pub use particles::{
    FluidParticle, FluidParticleEmitter, FluidParticleKind, FluidParticlesConfig,
    FluidParticlesGpu, FluidParticlesNiagaraParams, FluidRockLedgeCollider,
};
#[cfg(feature = "ssfr")]
pub use ssfr::{FluidSsfrCamera, FluidSsfrConfig, FluidSsfrGpu};
pub use surface::{
    CoastalWaterSample, FluidSurfaceSample, SampleFluidSurface, sample_water_over_bed,
};
#[cfg(feature = "swe")]
pub use swe::{CoastlineCurlConfig, CoastlineCurlGpu, FluidFluxGpu, FluidFluxGpuConfig, GpuFluxCell};
#[cfg(feature = "swe")]
pub use swe_exact::{
    eval_inverse_sdf_cpu, FluidFluxExactConfig, FluidFluxExactGpu, FluxCausticsGpu,
    FluxExactModifier, FluxExactModifierKind, FluxInteractionRippleConfig, FluxInteractionRippleGpu,
    FluxInverseMaskGpu, FluxInverseVolumeKind, FluxInverseVolumePrimitive, FluxNormalMapGpu,
};
#[cfg(feature = "vapor")]
pub use vapor::{FluidSprayVolume, FluidSprayVolumeParams};
pub use water::{OceanWaveField, ShallowWaterGrid, WaterCascadeConfig, WaterFeelSpec};
#[cfg(feature = "waterfall")]
pub use waterfall::{
    FluidWaterfallStreaksCamera, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu,
};
#[cfg(feature = "world")]
pub use world::{
    NeptuneCameraView, NeptunePreset, NeptuneRenderTargets, NeptuneWorld, NeptuneWorldConfig,
};
