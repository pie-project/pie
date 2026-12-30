//! Whether a device's subgroups lie in a workgroup as the subgroup kernels
//! take them to. Their folds add the lanes of a run by `subgroupShuffleXor`,
//! which adds a run's own only where the invocations of a subgroup are
//! neighbours by their local index, in order. WebGPU states a subgroup's size
//! and not that, and lanes laid otherwise fold another row's values with no
//! error said: so a device that states 32 lanes is asked once, at its opening,
//! in every shape of workgroup those kernels run, and one that answers
//! otherwise is taken for a device without subgroups.

use super::host::{Poller, Signal};
use super::pipelines::handed;
use backend_gpu::error::{Fault, Result};

/// The workgroups the WGSL kernels at the subgroup tier run in: one laid
/// otherwise may be walked in another order
/// (`every_subgroup_kernel_runs_in_a_shape_the_device_is_asked`).
const SHAPES: [[u32; 2]; 3] = [[128, 1], [32, 8], [16, 16]];

/// The folds' steps: a run of 32 lanes and every shorter one.
const STEPS: [u32; 5] = [1, 2, 4, 8, 16];

/// The words an invocation answers: its subgroup's size, and the local index
/// each step's shuffle hands it. Not its lane: Naga refuses the builtin in a
/// workgroup of two dimensions.
const WORDS: usize = 1 + STEPS.len();

/// The least lanes a subgroup kernel folds over.
const LANES: u32 = 32;

/// The narrowest subgroup the device is taken to run: what it states,
/// `stated`, or `None` where its lanes don't fold as the kernels take them to.
pub(super) fn narrowest(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    poller: &Poller,
    stated: Option<u32>,
) -> Option<u32> {
    if stated.is_none_or(|lanes| lanes < LANES) {
        return stated;
    }
    let refused = SHAPES.into_iter().find_map(|shape| {
        told(device, queue, poller, shape, &question(shape))
            .map_err(|fault| fault.to_string())
            .and_then(|told| folds(&told))
            .err()
            .map(|why| (shape, why))
    });
    let Some(([x, y], why)) = refused else {
        return stated;
    };
    tracing::info!(
        workgroup = %format_args!("{x}x{y}"),
        "the device's subgroups are not used: {why}; every kernel runs without them"
    );
    None
}

/// Whether every invocation's answer, `WORDS` each by local index, is the one
/// the folds count on.
fn folds(told: &[u32]) -> std::result::Result<(), String> {
    for (at, told) in (0u32..).zip(told.as_chunks::<WORDS>().0) {
        let (size, from) = (told[0], &told[1..]);
        if size < LANES {
            return Err(format!("invocation {at} runs in a subgroup of {size}"));
        }
        for (step, from) in STEPS.into_iter().zip(from) {
            if *from != at ^ step {
                return Err(format!(
                    "a shuffle by {step} hands invocation {at} the value of {from}, not of {}",
                    at ^ step
                ));
            }
        }
    }
    Ok(())
}

/// What a workgroup of `shape` is asked.
fn question([x, y]: [u32; 2]) -> String {
    let shuffles: String = (STEPS.iter().zip(1..))
        .map(|(step, word)| format!("told[at + {word}u] = subgroupShuffleXor(i, {step}u);\n"))
        .collect();
    format!(
        "@group(0) @binding(0) var<storage, read_write> told: array<u32>;\n\
         @compute @workgroup_size({x}, {y}, 1)\n\
         fn main(\n\
         @builtin(local_invocation_index) i: u32,\n\
         @builtin(subgroup_size) size: u32\n\
         ) {{\n\
         let at = i * {WORDS}u;\n\
         told[at] = size;\n\
         {shuffles}}}\n"
    )
}

/// One workgroup of `shape` asked `wgsl`, each invocation's answer by its local
/// index. What the device refuses of it is caught here: it is an answer too, and
/// no error of the load's.
fn told(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    poller: &Poller,
    [x, y]: [u32; 2],
    wgsl: &str,
) -> Result<Vec<u32>> {
    let label = Some("pie subgroup order");
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: None,
        module: &device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(handed(wgsl)),
        }),
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let size = u64::from(x * y) * 4 * WORDS as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let told = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: told.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&told, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    let mapped = Signal::new();
    let deliver = mapped.clone();
    poller.map(read.slice(..), move |mapped| deliver.notify(mapped));
    let unread = |detail: String| Fault::Device {
        call: "subgroup order",
        why: detail,
    };
    if let Some(error) = super::host::block_on("subgroup order", scope.pop())? {
        return Err(unread(error.to_string()));
    }
    mapped.park("subgroup order")?.map_err(unread)?;
    let view = read.slice(..).get_mapped_range();
    let bytes = view.map_err(|e| unread(e.to_string()))?;
    Ok(bytes
        .as_chunks()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{SHAPES, STEPS, folds};

    /// What `count` invocations answer whose subgroups are `size` wide, the
    /// invocation of local index `i` at place `place(i)` of the workgroup's
    /// lanes, counted subgroup by subgroup.
    fn answers(count: u32, size: u32, place: impl Fn(u32) -> u32) -> Vec<u32> {
        let at = |lane: u32| (0..count).find(|&i| place(i) == lane).unwrap();
        (0..count)
            .flat_map(|i| {
                let mine = place(i);
                let shuffled = STEPS.map(|step| at(mine ^ step));
                [size].into_iter().chain(shuffled)
            })
            .collect()
    }

    #[test]
    fn neighbours_in_order_fold() {
        for size in [32, 64, 128] {
            assert_eq!(folds(&answers(128, size, |i| i)), Ok(()), "{size}");
        }
        // (a run's lanes backwards: each step still hands its own neighbour)
        assert_eq!(folds(&answers(128, 32, |i| i ^ 31)), Ok(()), "backwards");
    }

    /// Lanes laid otherwise, each a whole and even deal of the workgroup.
    #[test]
    fn a_shuffled_answer_is_no() {
        let dealt = answers(128, 32, |i| i / 4 + i % 4 * 32);
        // (a 16 x 16 walked in squares of 8 x 8)
        let squares = answers(256, 64, |i| {
            let (x, y) = (i % 16, i / 16);
            (x / 8 + y / 8 * 2) * 64 + y % 8 * 8 + x % 8
        });
        let swapped = answers(128, 32, |i| match i {
            40 => 41,
            41 => 40,
            _ => i,
        });
        for (what, told) in [
            ("dealt", dealt),
            ("squares", squares),
            ("two swapped", swapped),
            ("narrow", answers(128, 16, |i| i)),
        ] {
            assert!(folds(&told).is_err(), "{what}");
        }
    }

    /// A device that refuses the question, or a part of it, still opens and
    /// answers the next: the refusal is the guard's to read, not an error left
    /// on the load.
    #[test]
    fn a_refused_question_leaves_the_device_as_it_was() {
        if std::env::var_os("VK_ICD_FILENAMES").is_none() {
            eprintln!("not asked: no device");
            return;
        }
        let boot = crate::api::DeviceBoot::default();
        let allowance = engine::Allowance {
            budget: Some(1 << 30),
        };
        let context = crate::device::Context::bind(&boot, allowance).expect("a device binds");
        let core = context.core();
        if !core.enabled.subgroups {
            return;
        }
        let asked =
            |shape, wgsl: &str| super::told(&core.device, &core.queue, &core.poller, shape, wgsl);
        assert!(asked([128, 1], "fn main() {").is_err(), "no module");
        let two = super::question([32, 8])
            .replace("size: u32", "size: u32, @builtin(subgroup_id) id: u32");
        assert!(asked([32, 8], &two).is_err(), "a builtin of one dimension");
        for shape in SHAPES {
            let told = asked(shape, &super::question(shape)).expect("an answer");
            assert_eq!(told.len() as u32, shape[0] * shape[1] * super::WORDS as u32);
        }
        assert_eq!(*core.last_error.lock().unwrap(), None);
    }

    /// Each WGSL kernel built at the subgroup tier runs in a workgroup of one
    /// of `SHAPES`.
    #[test]
    fn every_subgroup_kernel_runs_in_a_shape_the_device_is_asked() {
        let mut seen = 0;
        for (key, ..) in backend_gpu::kernels_slang::WGSL {
            let wgsl = backend_gpu::kernels_slang::wgsl(key).expect("a key of the table");
            if !wgsl.contains("subgroupShuffleXor") {
                continue;
            }
            seen += 1;
            let (_, tail) = wgsl.split_once("@workgroup_size(").expect(key);
            let (size, _) = tail.split_once(')').expect(key);
            let size: Vec<u32> = size.split(',').map(|n| n.trim().parse().unwrap()).collect();
            assert!(
                size[2] == 1 && SHAPES.contains(&[size[0], size[1]]),
                "{key}: {size:?}"
            );
        }
        assert!(seen > 0, "no kernel at the subgroup tier was read");
    }
}
