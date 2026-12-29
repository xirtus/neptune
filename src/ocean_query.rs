// SPDX-License-Identifier: MPL-2.0
//! Nonblocking sparse gameplay queries against the latest submitted IFFT displacement field.

use std::mem::size_of;
use std::sync::mpsc::{self, Receiver, TryRecvError};

use bytemuck::{Pod, Zeroable};

use crate::{IfftOceanGpu, NeptuneError};

const RING_SIZE: usize = 3;
const WORKGROUP_SIZE: u32 = 64;
const RESULT_STRIDE: u64 = size_of::<[f32; 4]>() as u64;

const QUERY_WGSL: &str = r#"
struct Query {
    patch_lengths_m: vec3f,
    point_count: u32,
}

@group(0) @binding(0) var displacements: texture_2d_array<f32>;
@group(0) @binding(1) var repeat_linear: sampler;
@group(0) @binding(2) var<storage, read> points: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(4) var<uniform> query: Query;

@compute @workgroup_size(64)
fn sample_displacements(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= query.point_count) {
        return;
    }
    let xz = points[gid.x];
    var displacement = vec3f(0);
    for (var layer = 0; layer < 3; layer += 1) {
        let uv = fract(xz / query.patch_lengths_m[layer]);
        displacement += textureSampleLevel(displacements, repeat_linear, uv, layer, 0.0).xyz;
    }
    results[gid.x] = vec4f(displacement, 0.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct QueryUniform {
    patch_lengths_m: [f32; 3],
    point_count: u32,
}

/// Caller-supplied identity of the ocean step queued before a batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanQueryStamp {
    /// Host simulation or render frame that produced the sampled field.
    pub frame_index: u64,
    /// The time in seconds passed to the ocean step.
    pub time_s: f32,
}

/// Ready displacements from one completed ocean query.
#[derive(Clone, Debug)]
pub struct OceanQueryBatch {
    /// Identity of the sampled ocean step.
    pub stamp: OceanQueryStamp,
    /// Combined `[dx, dy, dz]` metre displacements, ordered like the input points.
    pub displacements_m: Vec<[f32; 3]>,
}

#[derive(Debug)]
struct PendingBatch {
    stamp: OceanQueryStamp,
    byte_len: u64,
    mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
}

#[derive(Debug)]
struct Slot {
    staging: wgpu::Buffer,
    pending: Option<PendingBatch>,
}

/// Bounded asynchronous query for three-cascade IFFT displacement.
///
/// Submit after the corresponding ocean step has been submitted on the same queue and
/// before submitting the next ocean step. Poll on subsequent frames to collect ordered
/// results without a GPU wait. All points sample the same displacement snapshot.
/// Input coordinates are undisplaced world-plane positions in metres. Each cascade uses
/// repeat-addressed linear filtering at mip zero. Add `dy` to the host sea level for height
/// at that position on the parametric surface. View-dependent tiling, coastal modifiers,
/// and inversion of the horizontal displacement are left to the host.
#[derive(Debug)]
pub struct OceanQueryRing {
    point_capacity: usize,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    binding: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    slots: [Slot; RING_SIZE],
    submit_index: usize,
    read_index: usize,
}

impl OceanQueryRing {
    /// Allocate a query ring with a fixed capacity per batch.
    /// Returns an error for zero capacity or capacity exceeding the device's dispatch
    /// or buffer limits. The ocean, device and queue used for submissions must match.
    pub fn new(device: &wgpu::Device, point_capacity: usize) -> Result<Self, NeptuneError> {
        let limits = device.limits();
        let max_points = (u64::from(limits.max_compute_workgroups_per_dimension)
            * u64::from(WORKGROUP_SIZE))
        .min(limits.max_buffer_size / RESULT_STRIDE)
        .min(limits.max_storage_buffer_binding_size / RESULT_STRIDE)
        .min(u64::from(u32::MAX));
        if point_capacity == 0 || point_capacity as u64 > max_points {
            return Err(NeptuneError::Execution(format!(
                "ocean query capacity {point_capacity} exceeds valid range 1..={max_points}"
            )));
        }
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean query points"),
            size: (point_capacity * size_of::<[f32; 2]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean query displacement"),
            size: point_capacity as u64 * RESULT_STRIDE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean query parameters"),
            size: size_of::<QueryUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ocean query repeat sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ocean query"),
            source: wgpu::ShaderSource::Wgsl(QUERY_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ocean query"),
            layout: None,
            module: &shader,
            entry_point: Some("sample_displacements"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let slots = std::array::from_fn(|_| Slot {
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ocean query staging"),
                size: point_capacity as u64 * RESULT_STRIDE,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            pending: None,
        });
        Ok(Self {
            point_capacity,
            input,
            output,
            uniform,
            sampler,
            pipeline,
            layout,
            binding: None,
            slots,
            submit_index: 0,
            read_index: 0,
        })
    }

    /// Submit one sparse batch. Returns `Ok(false)` if all staging slots are occupied.
    /// Empty, oversized or non-finite batches return an error and consume no slot.
    pub fn try_submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ocean: &IfftOceanGpu,
        stamp: OceanQueryStamp,
        points_xz: &[[f32; 2]],
    ) -> Result<bool, NeptuneError> {
        if points_xz.is_empty() || points_xz.len() > self.point_capacity {
            return Err(NeptuneError::Execution(format!(
                "ocean query batch has {} points, expected 1..={}",
                points_xz.len(),
                self.point_capacity
            )));
        }
        if !stamp.time_s.is_finite() || points_xz.iter().flatten().any(|value| !value.is_finite()) {
            return Err(NeptuneError::Execution(
                "ocean query uses non-finite coordinates or time".into(),
            ));
        }
        let slot = &mut self.slots[self.submit_index];
        if slot.pending.is_some() {
            return Ok(false);
        }

        let view = ocean.displacement_view();
        let binding = match &self.binding {
            Some((bound_view, binding)) if bound_view == view => binding.clone(),
            _ => {
                let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ocean query resources"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.output.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.uniform.as_entire_binding(),
                        },
                    ],
                });
                self.binding = Some((view.clone(), binding.clone()));
                binding
            }
        };

        let patch_lengths_m = ocean
            .config()
            .cascades
            .map(|cascade| cascade.patch_length_m.max(1.0));
        let point_count = points_xz.len() as u32;
        let byte_len = u64::from(point_count) * RESULT_STRIDE;
        queue.write_buffer(&self.input, 0, bytemuck::cast_slice(points_xz));
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&QueryUniform {
                patch_lengths_m,
                point_count,
            }),
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ocean query dispatch"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &binding, &[]);
            pass.dispatch_workgroups(point_count.div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &slot.staging, 0, Some(byte_len));
        queue.submit([encoder.finish()]);

        let (send, mapped) = mpsc::channel();
        slot.staging
            .slice(..byte_len)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        slot.pending = Some(PendingBatch {
            stamp,
            byte_len,
            mapped,
        });
        self.submit_index = (self.submit_index + 1) % RING_SIZE;
        Ok(true)
    }

    /// Collect the oldest ready batch without waiting for the GPU.
    pub fn poll_nonblocking(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<Option<OceanQueryBatch>, NeptuneError> {
        if self.slots[self.read_index].pending.is_none() {
            return Ok(None);
        }
        device.poll(wgpu::PollType::Poll)?;
        let slot = &mut self.slots[self.read_index];
        let Some(pending) = &slot.pending else {
            return Ok(None);
        };
        let result = match pending.mapped.try_recv() {
            Ok(result) => result.map_err(NeptuneError::from),
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => Err(NeptuneError::Execution(
                "ocean query map callback dropped".into(),
            )),
        };
        let PendingBatch {
            stamp, byte_len, ..
        } = *pending;
        slot.pending = None;
        self.read_index = (self.read_index + 1) % RING_SIZE;
        result?;
        let displacements_m = {
            let data = slot.staging.slice(..byte_len).get_mapped_range();
            data.map(|bytes| {
                bytes
                    .chunks_exact(RESULT_STRIDE as usize)
                    .map(|sample| {
                        let [x, y, z, _]: [f32; 4] = bytemuck::pod_read_unaligned(sample);
                        [x, y, z]
                    })
                    .collect()
            })
        };
        slot.staging.unmap();
        let displacements_m = displacements_m.map_err(|e| {
            NeptuneError::Execution(format!("failed to read ocean query mapping: {e}"))
        })?;
        Ok(Some(OceanQueryBatch {
            stamp,
            displacements_m,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NeptuneDevice;
    use crate::ocean::{IfftGridSize, IfftOceanConfig, IfftOceanReadback};
    use std::time::{Duration, Instant};

    fn reference(ocean: &IfftOceanGpu, exact: &IfftOceanReadback, p: [f32; 2]) -> [f32; 3] {
        let n = exact.grid_size as i32;
        let mut total = [0.0; 3];
        for (layer, cascade) in ocean.config().cascades.iter().enumerate() {
            let coord = p.map(|x| x / cascade.patch_length_m.max(1.0) * n as f32 - 0.5);
            let [x, z] = coord.map(|x| x.floor() as i32);
            let [u, v] = coord.map(|x| x - x.floor());
            let texels = exact.cascade_displacement(layer);
            let texel = |x: i32, z: i32| texels[(z.rem_euclid(n) * n + x.rem_euclid(n)) as usize];
            for (c, sum) in total.iter_mut().enumerate() {
                *sum += texel(x, z)[c] * (1.0 - u) * (1.0 - v)
                    + texel(x + 1, z)[c] * u * (1.0 - v)
                    + texel(x, z + 1)[c] * (1.0 - u) * v
                    + texel(x + 1, z + 1)[c] * u * v;
            }
        }
        total
    }

    fn wait_for_batch(ring: &mut OceanQueryRing, device: &wgpu::Device) -> OceanQueryBatch {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(batch) = ring.poll_nonblocking(device).expect("poll query") {
                return batch;
            }
            assert!(Instant::now() < deadline, "ocean query never became ready");
            std::thread::yield_now();
        }
    }

    #[test]
    fn sparse_ocean_query_matches_displacement_and_drains_in_order() {
        let gpu = match NeptuneDevice::new_headless_blocking() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipped sparse ocean query test: {e}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        eprintln!(
            "sparse ocean query: {} {:?}",
            gpu.adapter_name(),
            gpu.backend()
        );
        let config = IfftOceanConfig {
            grid_size: IfftGridSize::Size64,
            wind_speed_mps: 13.0,
            ..Default::default()
        };
        let ocean = IfftOceanGpu::new(device, queue, config);
        let mut ring = OceanQueryRing::new(device, 70).expect("query ring");
        let points: Vec<_> = [[0.0, 0.0], [-0.01, -0.01], [-250.01, 67.0], [93.1, -72.25]]
            .into_iter()
            .chain((0..66).map(|i| [i as f32 * 23.41, i as f32 * -10.71]))
            .collect();
        let stamp = |frame_index, time_s| OceanQueryStamp {
            frame_index,
            time_s,
        };
        assert!(ring.poll_nonblocking(device).unwrap().is_none());

        let old = stamp(90, 0.25);
        assert!(ring.try_submit(device, queue, &ocean, old, &[]).is_err());
        assert!(
            ring.try_submit(device, queue, &ocean, old, &[[0.0; 2]; 71])
                .is_err()
        );
        assert!(
            ring.try_submit(device, queue, &ocean, old, &[[f32::NAN, 0.0]])
                .is_err()
        );
        ocean.step_gpu(device, queue, old.time_s, 1.0 / 60.0);
        assert!(
            ring.try_submit(device, queue, &ocean, old, &points)
                .unwrap()
        );
        let old_exact = ocean
            .readback_cascade_fields(device, queue)
            .expect("old full field");

        let new = stamp(91, 5.75);
        ocean.step_gpu(device, queue, new.time_s, 1.0 / 60.0);
        assert!(
            ring.try_submit(device, queue, &ocean, new, &points[..4])
                .unwrap()
        );
        assert!(
            ring.try_submit(device, queue, &ocean, new, &points[2..5])
                .unwrap()
        );
        assert!(
            !ring
                .try_submit(device, queue, &ocean, new, &points[..1])
                .unwrap()
        );
        let new_exact = ocean
            .readback_cascade_fields(device, queue)
            .expect("new full field");

        let old_batch = wait_for_batch(&mut ring, device);
        let new_batch = wait_for_batch(&mut ring, device);
        let tail_batch = wait_for_batch(&mut ring, device);
        let mut max_error = 0.0_f32;
        let mut check = |batch: OceanQueryBatch,
                         stamp,
                         points: &[[f32; 2]],
                         ocean: &IfftOceanGpu,
                         exact: &IfftOceanReadback| {
            assert_eq!(batch.stamp, stamp);
            assert_eq!(batch.displacements_m.len(), points.len());
            for (&point, actual) in points.iter().zip(batch.displacements_m) {
                for (a, b) in actual.into_iter().zip(reference(ocean, exact, point)) {
                    max_error = max_error.max((a - b).abs());
                    assert!(
                        (a - b).abs() < 0.003,
                        "{point:?}: GPU got {a}, expected {b}"
                    );
                }
            }
        };
        assert!((old_batch.displacements_m[0][1] - new_batch.displacements_m[0][1]).abs() > 0.01);
        check(old_batch, old, &points, &ocean, &old_exact);
        check(new_batch, new, &points[..4], &ocean, &new_exact);
        check(tail_batch, new, &points[2..5], &ocean, &new_exact);
        assert!(ring.poll_nonblocking(device).unwrap().is_none());

        // Wrap the ring and switch the underlying ocean without rebuilding the query pipeline.
        let mut calm_config = config;
        calm_config.cascades[0].patch_length_m *= 0.8;
        calm_config.cascades[1].amplitude_scale = 0.25;
        let calm = IfftOceanGpu::new(device, queue, calm_config);
        let switched = stamp(150, 13.0);
        calm.step_gpu(device, queue, switched.time_s, 1.0 / 60.0);
        assert!(
            ring.try_submit(device, queue, &calm, switched, &points[..3])
                .unwrap()
        );
        let calm_exact = calm
            .readback_cascade_fields(device, queue)
            .expect("switched full field");
        check(
            wait_for_batch(&mut ring, device),
            switched,
            &points[..3],
            &calm,
            &calm_exact,
        );
        eprintln!("largest sparse-to-full-field displacement delta: {max_error:.6} m");
    }

    #[test]
    fn sparse_ocean_query_handles_edge_shapes_and_ring_soak() {
        let gpu = match NeptuneDevice::new_headless_blocking() {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipped sparse ocean query edge test: {e}");
                return;
            }
        };
        let device = gpu.device();
        let queue = gpu.queue();
        let mut cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size64,
            wind_speed_mps: 13.0,
            ..Default::default()
        };
        let ocean = IfftOceanGpu::new(device, queue, cfg);
        ocean.step_gpu(device, queue, 1.0, 1.0 / 60.0);

        for cap in [1usize, 64, 65] {
            let mut ring = OceanQueryRing::new(device, cap).expect("ring");
            let pts: Vec<[f32; 2]> = (0..cap)
                .map(|i| [i as f32 * 3.7, -(i as f32 * 2.1)])
                .collect();
            let stamp = OceanQueryStamp {
                frame_index: cap as u64,
                time_s: 1.0,
            };
            assert!(ring.try_submit(device, queue, &ocean, stamp, &pts).unwrap());
            let batch = wait_for_batch(&mut ring, device);
            assert_eq!(batch.displacements_m.len(), cap);
            assert!(batch.displacements_m.iter().flatten().all(|v| v.is_finite()));
        }

        let mut ring = OceanQueryRing::new(device, 4).expect("edge ring");
        let edge_pts = [[-0.0, -0.0], [1e12, -1e12], [-1e6, 1e6], [0.0, 250.0]];
        assert!(
            ring.try_submit(
                device,
                queue,
                &ocean,
                OceanQueryStamp {
                    frame_index: 1,
                    time_s: -1.0,
                },
                &edge_pts
            )
            .unwrap()
        );
        let eb = wait_for_batch(&mut ring, device);
        assert!(eb.displacements_m.iter().flatten().all(|v| v.is_finite()));

        cfg.cascades[0].patch_length_m = 0.0;
        cfg.cascades[1].patch_length_m = f32::NAN;
        cfg.cascades[2].patch_length_m = f32::INFINITY;
        let degenerate = IfftOceanGpu::new(device, queue, cfg);
        degenerate.step_gpu(device, queue, 1.0, 1.0 / 60.0);
        assert!(
            ring.try_submit(
                device,
                queue,
                &degenerate,
                OceanQueryStamp {
                    frame_index: 2,
                    time_s: 1.0,
                },
                &[[1.0, 2.0]]
            )
            .unwrap()
        );
        let db = wait_for_batch(&mut ring, device);
        assert!(db.displacements_m.iter().flatten().all(|v| v.is_finite()));

        // Verify nonblocking idle poll + ring wraparound without stalling.
        let mut soak = OceanQueryRing::new(device, 64).expect("soak ring");
        let pts: Vec<[f32; 2]> = (0..64)
            .map(|i| [i as f32 * 4.1, i as f32 * -2.9])
            .collect();
        let mut submitted = 0usize;
        let mut ready = 0usize;
        for f in 0..200u64 {
            if soak.poll_nonblocking(device).unwrap().is_some() {
                ready += 1;
            }
            if soak
                .try_submit(
                    device,
                    queue,
                    &ocean,
                    OceanQueryStamp {
                        frame_index: f,
                        time_s: f as f32 * 0.016,
                    },
                    &pts,
                )
                .unwrap()
            {
                submitted += 1;
            }
        }
        while ready < submitted {
            let _ = wait_for_batch(&mut soak, device);
            ready += 1;
        }
        assert!(submitted >= 3);
        assert!(soak.poll_nonblocking(device).unwrap().is_none());
        let idle_t0 = Instant::now();
        for _ in 0..1000 {
            assert!(soak.poll_nonblocking(device).unwrap().is_none());
        }
        eprintln!(
            "edge+soak OK: submitted={submitted} ready={ready} idle_poll={:.3} us/call",
            idle_t0.elapsed().as_secs_f64() * 1e3
        );
    }
}
