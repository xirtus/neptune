// SPDX-License-Identifier: MPL-2.0
//! Standalone Neptune v0.2 quickstart: initializes a real `wgpu 30` hardware GPU device and runs
//! Neptune's single-call [`NeptuneWorld::full_convergence`] facade (3-cascade IFFT Ocean +
//! infinite CDLOD hexagonal ocean renderer + 2.5D SWE + multi-hop GPU cliff-lip extraction +
//! live GPU two-way plunge coupling + 24k Weber/entrained-air particles + 262k frustum-culled
//! poured-glass waterfall streaks + 32³ curl-LUT volumetric vapor with 42°/52° mist rainbow +
//! 3D APIC/FLIP + indirect SSFR + 64-byte async hydrodynamic acoustic telemetry).

use bevy_math::Vec3;
use neptune::{NeptuneCameraView, NeptuneDevice, NeptuneRenderTargets, NeptuneWorld};

fn main() {
    let gpu = NeptuneDevice::new_headless_blocking().expect("no hardware wgpu adapter found");
    let device = gpu.device();
    let queue = gpu.queue();
    let caps = gpu.capabilities();
    println!(
        "Neptune v0.3 initialized on {} ({:?}) | subgroups={} f16={}",
        gpu.adapter_name(),
        gpu.backend(),
        caps.has_subgroups,
        caps.has_f16
    );

    let (w, h) = (1280u32, 720u32);
    let mut world = NeptuneWorld::full_convergence(device, queue, w, h)
        .expect("failed to initialize NeptuneWorld");
    let mut camera = NeptuneCameraView::look_at(
        Vec3::new(0.0, 12.0, 34.0),
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::Y,
        55.0_f32.to_radians(),
        w,
        h,
        0.1,
        50_000.0,
    );

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quickstart_hdr_color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let mv_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quickstart_motion_vectors"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let mv_view = mv_tex.create_view(&Default::default());
    let targets = NeptuneRenderTargets {
        color: &color_view,
        scene_depth: None,
        scene_color: None,
        motion_vectors: Some(&mv_view),
    };

    for frame in 0..4u32 {
        let mut encoder = device.create_command_encoder(&Default::default());
        world.step(device, queue, &mut encoder, 1.0 / 60.0, &camera);
        world.render(device, queue, &mut encoder, &camera, &targets);
        queue.submit(Some(encoder.finish()));
        world.notify_submitted();
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        camera.advance_frame(camera.position, camera.view_proj);
        if frame == 3 {
            let audio = world.latest_acoustics(device);
            println!(
                "  [OK] FullConvergence @ {}x{} | VRAM = {:.2} MiB | lips={} | Q={:.2} m^3/s | P={:.1} kW | peak_wave={:.2} m | f_dom={:.0} Hz",
                w,
                h,
                world.total_vram_bytes() as f64 / (1024.0 * 1024.0),
                audio.active_lip_count,
                audio.total_discharge_q,
                audio.impact_power_watts * 1e-3,
                audio.peak_wave_height_m,
                audio.dominant_frequency_hz,
            );
        }
    }
}
