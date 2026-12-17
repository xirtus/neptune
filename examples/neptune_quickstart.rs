// SPDX-License-Identifier: MPL-2.0
//! Standalone Neptune quickstart: initializes a real `wgpu 30` hardware GPU device and steps
//! Neptune's 3-cascade IFFT Ocean, GPU SWE Cliff-Lip Extractor, 65k Weber/Air Particle Solver,
//! and Detached Poured-Glass Waterfall + 262k Stateless Streaks Renderer.

use neptune::{
    extract_lip_segments_cpu, FluidLipExtractorConfig, FluidParticleEmitter, FluidParticlesConfig,
    FluidParticlesGpu, FluidWaterfallStreaksConfig, FluidWaterfallStreaksGpu, GpuFluxCell,
    IfftOceanConfig, IfftOceanGpu, NeptuneDevice,
};

fn main() {
    let gpu = NeptuneDevice::new_headless_blocking().expect("no hardware wgpu adapter found");
    let device = gpu.device();
    let queue = gpu.queue();
    println!(
        "Neptune GPU initialized on {} ({:?})",
        gpu.adapter_name(),
        gpu.backend()
    );

    // 1. 3-Cascade GPU IFFT Ocean
    let ocean = IfftOceanGpu::new(device, queue, IfftOceanConfig::default());
    ocean.step_gpu(device, queue, 0.0, 1.0 / 60.0);
    println!("  [OK] IfftOceanGpu stepped 3 spectral cascades");

    // 2. Synthetic cliff-lip SWE bed -> live lip extraction (48-byte GpuLipSegment)
    let (gw, gh) = (64u32, 64u32);
    let mut cells = vec![GpuFluxCell::default(); (gw * gh) as usize];
    for z in 0..gh {
        for x in 0..gw {
            let bed_y = if z < 28 { 16.0 } else { 0.0 };
            let depth = if z <= 28 { 0.55 } else { 1.2 };
            let vz = if z <= 28 { 3.2 } else { 0.4 };
            cells[(z * gw + x) as usize] = GpuFluxCell {
                terrain_height: bed_y,
                water_depth: depth,
                vel_x: 0.0,
                vel_z: vz,
                ..GpuFluxCell::default()
            };
        }
    }
    let lip_cfg = FluidLipExtractorConfig::from_centered_domain(gw, gh, [0.0, 0.0], 0.5, 0.0);
    let lips = extract_lip_segments_cpu(&cells, &lip_cfg);
    println!("  [OK] Extracted {} waterfall cliff-lip segments", lips.len());

    // 3. 65k-capable Weber-breakup + 2D entrained-air ballistic particle solver
    let emitters = vec![FluidParticleEmitter::plunge_pool_boil([0.0, 0.4, 14.0], 3.8, 2.5, 0.5)];
    let mut particles = FluidParticlesGpu::new(
        device,
        FluidParticlesConfig {
            particle_count: 16_384,
            water_level_y: 0.0,
            ..FluidParticlesConfig::default()
        },
        &emitters,
    );
    particles.update_lip_segments(queue, &lips);
    particles.upload_uniforms(queue, 1.0 / 60.0);
    let mut enc = device.create_command_encoder(&Default::default());
    particles.encode_step(&mut enc);
    queue.submit([enc.finish()]);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    println!("  [OK] FluidParticlesGpu stepped 16,384 Weber/entrained-air packets");

    // 4. Detached Poured-Glass 3D Lens Nappe + 262k Stateless Sparkling Streaks
    let mut waterfall = FluidWaterfallStreaksGpu::new(
        device,
        FluidWaterfallStreaksConfig::default(),
    )
    .expect("failed to initialize FluidWaterfallStreaksGpu");
    waterfall.upload_lip_segments(queue, &lips);
    println!(
        "  [OK] FluidWaterfallStreaksGpu ready ({} lips, 262,144 stateless streaks)",
        lips.len()
    );
}
