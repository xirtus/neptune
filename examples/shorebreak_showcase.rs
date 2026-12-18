// SPDX-License-Identifier: MPL-2.0
//! **Neptune `v0.3.0` Shorebreak Visual Proof & Showcase (`MPL-2.0`).**
//!
//! Renders four `1440×810` hardware GPU PNG captures demonstrating Neptune's real-time 3D
//! Eikonal-refracted shorebreak curling barrels, backlit Jerlov 1C jade subsurface scattering,
//! shallow RGB sand caustics, mirror-wet swash sand, dual-phase spiderweb foam lace,
//! sand-churned 3D impact rollers, velocity-stretched offshore spindrift spray, and two-way
//! rider rail-carve wakes:
//!
//! 1. `01_emerald_beach_hero.png` — Wide golden-hour curved tropical bay hero view.
//! 2. `02_barrel_anatomy_closeup.png` — Low-angle side profile looking straight down the hollow
//!    curling jade barrel mouth with refracted golden sand caustics & sand-churned impact roller.
//! 3. `03_swash_mirror_sand.png` — Beach-level player view across mirror-wet reflective sand,
//!    scalloped receding spiderweb foam lace, and rising turquoise shorebreak wall.
//! 4. `04_barrel_rider_cutback.png` — Low-angle surf-action view down a dynamic curved arc of
//!    injected rider carve wakes slicing across the shallow face and glowing emerald barrel wall.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use neptune::shorebreak::{
    ShorebreakCamera, ShorebreakConfig, ShorebreakSceneRenderer, WaterImpactSlot,
};
use neptune::NeptuneDevice;

const CAPTURE_WIDTH: u32 = 1440;
const CAPTURE_HEIGHT: u32 = 810;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn write_png_chunk<W: Write>(
    w: &mut W,
    chunk_type: &[u8; 4],
    payload: &[u8],
) -> std::io::Result<()> {
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(chunk_type)?;
    w.write_all(payload)?;
    let mut crc_buf = Vec::with_capacity(4 + payload.len());
    crc_buf.extend_from_slice(chunk_type);
    crc_buf.extend_from_slice(payload);
    w.write_all(&crc32(&crc_buf).to_be_bytes())
}

fn write_rgb_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    let row_rgb_len = (width as usize) * 3;
    let mut raw_scanlines = Vec::with_capacity((row_rgb_len + 1) * height as usize);
    for y in 0..height as usize {
        raw_scanlines.push(0u8);
        let row_start = y * (width as usize) * 4;
        let row = &rgba[row_start..row_start + (width as usize) * 4];
        for px in row.chunks_exact(4) {
            raw_scanlines.push(px[0]);
            raw_scanlines.push(px[1]);
            raw_scanlines.push(px[2]);
        }
    }

    let mut zlib =
        Vec::with_capacity(raw_scanlines.len() + (raw_scanlines.len() / 65_535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw_scanlines.len() {
        let remaining = raw_scanlines.len() - offset;
        let block_len = remaining.min(65_535);
        let is_final = if offset + block_len >= raw_scanlines.len() {
            1u8
        } else {
            0u8
        };
        let len_u16 = block_len as u16;
        zlib.push(is_final);
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines[offset..offset + block_len]);
        offset += block_len;
    }
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let file = File::create(path)?;
    let mut out = BufWriter::new(file);
    out.write_all(b"\x89PNG\r\n\x1a\n")?;

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    write_png_chunk(&mut out, b"IHDR", &ihdr)?;
    write_png_chunk(&mut out, b"IDAT", &zlib)?;
    write_png_chunk(&mut out, b"IEND", &[])?;
    out.flush()
}

fn parse_capture_dir() -> PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--capture-dir" {
            if let Some(dir) = args.next() {
                return PathBuf::from(dir);
            }
        }
    }
    PathBuf::from("captures_neptune_shorebreak")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = parse_capture_dir();
    fs::create_dir_all(&out_dir)?;

    let gpu = NeptuneDevice::new_headless_blocking()?;
    let device = gpu.device();
    let queue = gpu.queue();

    let cfg = ShorebreakConfig::curved_emerald_cove();
    let mut renderer = ShorebreakSceneRenderer::new(device, queue, cfg)?;
    renderer.field_mut().set_water_impact(
        0,
        WaterImpactSlot {
            pos_radius_strength: [0.0, 2.0, 1.8, 0.85],
            vel_foam_age: [2.4, 0.4, 0.9, 0.35],
        },
    );

    let aspect = CAPTURE_WIDTH as f32 / CAPTURE_HEIGHT as f32;
    let sim_t = 0.0_f32;
    let dt = 1.0_f32 / 60.0_f32;

    // Warm up IFFT ocean, swash hysteresis, spindrift splats, and live FluidParticlesGpu /
    // FluidSprayVolume for 32 ticks leading right up to t = 0.0 so all 3 captures show lush
    // backlit offshore spindrift and ballistic lip droplets!
    const WARMUP_TICKS: usize = 32;
    let warmup_start = Instant::now();
    for tick in 0..WARMUP_TICKS {
        let t_tick = sim_t - ((WARMUP_TICKS - 1 - tick) as f32) * dt;
        let cam = ShorebreakCamera::hero_cove(aspect, t_tick);
        renderer.render_frame_gpu_timing_blocking(
            device,
            queue,
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
            &cam,
            true,
        )?;
    }
    println!(
        "[NEPTUNE SHOREBREAK] warmup {} ticks done in {:.1} ms ({:.2} ms/tick)",
        WARMUP_TICKS,
        warmup_start.elapsed().as_secs_f64() * 1000.0,
        (warmup_start.elapsed().as_secs_f64() * 1000.0) / WARMUP_TICKS as f64,
    );

    let shots: [(&str, ShorebreakCamera); 3] = [
        (
            "01_emerald_beach_hero.png",
            ShorebreakCamera::hero_cove(aspect, sim_t),
        ),
        (
            "02_barrel_anatomy_closeup.png",
            ShorebreakCamera::barrel_anatomy(aspect, sim_t),
        ),
        (
            "03_swash_mirror_sand.png",
            ShorebreakCamera::from_look_at(
                [24.8, 1.48, 22.0],
                [1.2, 0.95, -14.0],
                48.0,
                aspect,
                sim_t,
                dt,
            ),
        ),
    ];

    for (name, cam) in shots {
        // Measure steady-state GPU frame time (zero CPU readback, matching 60+ FPS render loop).
        let t_gpu = Instant::now();
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.render_frame_gpu_timing_blocking(
            device,
            queue,
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
            &cam,
            true,
        )?;
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(format!("GPU validation error on {name}: {err}").into());
        }

        let t0 = Instant::now();
        let rgba = renderer.render_to_rgba8_blocking(
            device,
            queue,
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
            &cam,
            false,
        )?;
        let path = out_dir.join(name);
        write_rgb_png(&path, CAPTURE_WIDTH, CAPTURE_HEIGHT, &rgba)?;
        println!(
            "[NEPTUNE SHOREBREAK] {} ({}x{}, gpu={:.2} ms [{:.1} FPS], capture={:.1} ms, vram={:.2} MiB)",
            path.display(),
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
            gpu_ms,
            1000.0 / gpu_ms.max(0.01),
            t0.elapsed().as_secs_f64() * 1000.0,
            renderer.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
        );
    }

    // 4th capture: Inject a dynamic sweeping S-carve & high-line barrel rail track across all 8
    // rotating rider carve impact slots, then capture an exhilarating low-angle surf-action shot!
    let carve_arc: [(f32, f32, f32, f32); 8] = [
        // (alongshore_z, shoreward_offset_m, rail_angle_rad, spray_intensity)
        (11.5, 4.10, 0.55, 0.85),
        (9.0, 3.25, 0.70, 0.95),
        (6.4, 2.25, 0.86, 1.10),
        (3.8, 1.32, 1.02, 1.25),
        (1.2, 0.65, 1.10, 1.35),
        (-1.4, 0.32, 1.05, 1.30),
        (-4.0, 0.28, 0.95, 1.20),
        (-6.6, 0.58, 0.82, 1.05),
    ];
    let arc_pts: Vec<[f32; 2]> = carve_arc
        .iter()
        .map(|&(z, l_off, _, _)| {
            let crest = renderer.field().wave_line_crest_xz(0, z, sim_t);
            [crest[0] + l_off, z]
        })
        .collect();
    for (idx, &(_, _, rail_rad, spray)) in carve_arc.iter().enumerate() {
        let p = arc_pts[idx];
        let p_next = if idx + 1 < arc_pts.len() {
            arc_pts[idx + 1]
        } else {
            [p[0] + (p[0] - arc_pts[idx - 1][0]), p[1] + (p[1] - arc_pts[idx - 1][1])]
        };
        let dx = p_next[0] - p[0];
        let dz = p_next[1] - p[1];
        let len = dx.hypot(dz).max(1e-3);
        let speed = 8.5;
        renderer.field_mut().inject_rider_carve(
            p,
            [(dx / len) * speed, (dz / len) * speed],
            rail_rad,
            spray,
        );
    }

    let crest_cam = renderer.field().wave_line_crest_xz(0, 14.0, sim_t);
    let crest_tgt = renderer.field().wave_line_crest_xz(0, -6.5, sim_t);
    let cutback_cam = ShorebreakCamera::from_look_at(
        [crest_cam[0] + 5.8, 2.05, 14.5],
        [crest_tgt[0] + 0.65, 0.95, -7.2],
        52.0,
        aspect,
        sim_t,
        1.0 / 60.0,
    );
    let cutback_name = "04_barrel_rider_cutback.png";
    let t0 = Instant::now();
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let rgba = renderer.render_to_rgba8_blocking(
        device,
        queue,
        CAPTURE_WIDTH,
        CAPTURE_HEIGHT,
        &cutback_cam,
        false,
    )?;
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("GPU validation error on {cutback_name}: {err}").into());
    }
    let path = out_dir.join(cutback_name);
    write_rgb_png(&path, CAPTURE_WIDTH, CAPTURE_HEIGHT, &rgba)?;
    println!(
        "[NEPTUNE SHOREBREAK] {} ({}x{}, {:.1} ms, vram={:.2} MiB)",
        path.display(),
        CAPTURE_WIDTH,
        CAPTURE_HEIGHT,
        t0.elapsed().as_secs_f64() * 1000.0,
        renderer.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
    );

    Ok(())
}
