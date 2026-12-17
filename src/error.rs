// SPDX-License-Identifier: MPL-2.0
//! Error types and live-tunable parameter descriptors for Neptune (`MPL-2.0`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Hardware GPU and resource error type returned by Neptune simulation & render passes.
#[derive(Debug, Error)]
pub enum NeptuneError {
    /// GPU device was lost during execution.
    #[error("Device lost: {0}")]
    DeviceLost(String),

    /// Staging buffer readback mapping failed.
    #[error("Buffer mapping failed: {0}")]
    BufferMap(#[from] wgpu::BufferAsyncError),

    /// Device poll wait failed.
    #[error("Poll error: {0}")]
    Poll(#[from] wgpu::PollError),

    /// Texture or render-target allocation failed.
    #[error("Texture creation error: {0}")]
    TextureCreation(String),

    /// WGSL shader validation or pipeline creation failed.
    #[error("Shader compilation error: {0}")]
    ShaderCompilation(String),

    /// Caller passed invalid viewport or grid dimensions.
    #[error("Invalid render dimensions: {0}x{1}")]
    InvalidDimensions(u32, u32),

    /// General GPU dispatch or runtime execution error.
    #[error("Hardware execution error: {0}")]
    Execution(String),
}

/// Engine-agnostic live-tunable fluid parameter descriptor for UI inspectors and editors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelSpecKnob {
    /// Dot-separated identifier (e.g. `"water.wind_speed"`).
    pub key: String,
    /// Human-readable description of what the knob controls.
    pub intent: String,
    /// Display unit (e.g. `"m"`, `"m/s"`, `"x"`, `"ratio"`).
    pub unit: String,
    /// Minimum valid value.
    pub min: f64,
    /// Maximum valid value.
    pub max: f64,
    /// Default value.
    pub default_value: f64,
}

/// Hardware compute capability flags & limits probed from a `wgpu::Adapter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeptuneCapabilities {
    /// Whether the adapter supports `wgpu::Features::SHADER_F16` (`enable f16;` in WGSL).
    pub has_f16: bool,
    /// Whether the adapter supports `wgpu::Features::SUBGROUP` (wave/simdgroup intrinsics).
    pub has_subgroups: bool,
    /// Minimum subgroup/simdgroup lane count reported by the adapter.
    pub subgroup_min_size: u32,
    /// Maximum subgroup/simdgroup lane count reported by the adapter.
    pub subgroup_max_size: u32,
    /// Maximum workgroup (`var<workgroup>`) shared memory per compute workgroup in bytes.
    pub max_compute_workgroup_storage_size: u32,
}

impl NeptuneCapabilities {
    /// Probe hardware compute capabilities and limits from a `wgpu::Adapter`.
    #[must_use]
    pub fn detect(adapter: &wgpu::Adapter) -> Self {
        let features = adapter.features();
        let info = adapter.get_info();
        let limits = adapter.limits();
        Self {
            has_f16: features.contains(wgpu::Features::SHADER_F16),
            has_subgroups: features.contains(wgpu::Features::SUBGROUP),
            subgroup_min_size: info.subgroup_min_size,
            subgroup_max_size: info.subgroup_max_size,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        }
    }
}

/// Lightweight headless `wgpu 30` hardware GPU device + queue wrapper for standalone Neptune runs and tests.
pub struct NeptuneDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    backend: wgpu::Backend,
    capabilities: NeptuneCapabilities,
}

impl NeptuneDevice {
    /// Open a hardware (or fallback) `wgpu 30` device synchronously using `pollster`.
    pub fn new_headless_blocking() -> Result<Self, NeptuneError> {
        pollster::block_on(Self::new_headless())
    }

    /// Open a hardware (or fallback) `wgpu 30` device asynchronously.
    pub async fn new_headless() -> Result<Self, NeptuneError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| NeptuneError::Execution(format!("no wgpu adapter available: {e}")))?;
        let info = adapter.get_info();
        let mut capabilities = NeptuneCapabilities::detect(&adapter);
        let adapter_features = adapter.features();
        let limits = adapter.limits();

        let preferred_features = adapter_features
            & (wgpu::Features::SHADER_F16
                | wgpu::Features::SUBGROUP
                | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let core_optional_features =
            adapter_features & (wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP);

        let (device, queue) = match adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Neptune GPU Device"),
                required_features: preferred_features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
        {
            Ok(pair) => pair,
            Err(_) => match adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("Neptune GPU Device"),
                    required_features: core_optional_features,
                    required_limits: limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    ..Default::default()
                })
                .await
            {
                Ok(pair) => pair,
                Err(_) => adapter
                    .request_device(&wgpu::DeviceDescriptor {
                        label: Some("Neptune GPU Device"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        memory_hints: wgpu::MemoryHints::Performance,
                        ..Default::default()
                    })
                    .await
                    .map_err(|e| {
                        NeptuneError::Execution(format!("failed to open wgpu device: {e}"))
                    })?,
            },
        };

        let enabled_features = device.features();
        capabilities.has_f16 = enabled_features.contains(wgpu::Features::SHADER_F16);
        capabilities.has_subgroups = enabled_features.contains(wgpu::Features::SUBGROUP);

        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            backend: info.backend,
            capabilities,
        })
    }

    /// Borrow the underlying `wgpu::Device`.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue`.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Human-readable GPU adapter name.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Active `wgpu::Backend` (Metal, Vulkan, Dx12, Gl, BrowserWebGpu).
    #[must_use]
    pub fn backend(&self) -> wgpu::Backend {
        self.backend
    }

    /// Hardware compute capabilities probed from the active GPU adapter & device.
    #[must_use]
    pub const fn capabilities(&self) -> NeptuneCapabilities {
        self.capabilities
    }
}

/// Convert an IEEE-754 binary16 half-float bit pattern to `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}
