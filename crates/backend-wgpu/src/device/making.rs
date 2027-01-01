//! Compute pipelines in the making. Natively one is made where it is asked
//! for. In the tab every pipeline is compiled in the GPU process, which takes
//! the ones asked for one by one in turn, and the ones asked for
//! asynchronously side by side: there a pipeline is started, and waited for
//! where it is first used.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
use super::ctx::Core;

/// What a pipeline is made of.
pub(crate) struct Ask<'a> {
    pub(crate) label: &'static str,
    pub(crate) wgsl: Cow<'a, str>,
    pub(crate) layout: &'a wgpu::PipelineLayout,
    pub(crate) entry: &'static str,
    /// Ahead of every pipeline started and not urgent.
    #[cfg_attr(not(target_arch = "wasm32"), expect(dead_code, reason = "the tab's"))]
    pub(crate) urgent: bool,
}

type Made = std::result::Result<wgpu::ComputePipeline, String>;

/// A pipeline made, refused, or on its way.
#[derive(Clone)]
pub(crate) struct Making(Arc<Inner>);

struct Inner {
    made: OnceLock<Made>,
    #[cfg(target_arch = "wasm32")]
    tab: tab::Waiting,
}

impl Making {
    /// One refused before it was asked for.
    pub(crate) fn refused(why: String) -> Making {
        Making(Arc::new(Inner {
            made: OnceLock::from(Err(why)),
            #[cfg(target_arch = "wasm32")]
            tab: Default::default(),
        }))
    }

    /// Made before every other not compiling yet.
    pub(crate) fn ahead(&self) {
        #[cfg(target_arch = "wasm32")]
        self.first();
    }

    /// The pipeline or why it was refused, where that is known by now.
    pub(crate) fn landed(&self) -> Option<&Made> {
        self.0.made.get()
    }
}

/// `label`'s pipeline over `wgsl`.
fn create(
    device: &wgpu::Device,
    label: &'static str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn module(device: &wgpu::Device, label: &'static str, wgsl: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}

#[cfg(not(target_arch = "wasm32"))]
impl Making {
    pub(crate) fn start(core: &Arc<Core>, ask: Ask<'_>) -> Making {
        let made = crate::guest::validated(core, "create_compute_pipeline", || {
            let module = module(&core.device, ask.label, &ask.wgsl);
            create(&core.device, ask.label, &module, ask.layout, ask.entry)
        });
        Making(Arc::new(Inner {
            made: OnceLock::from(made),
        }))
    }

    /// The pipeline, or why it was refused.
    pub(crate) fn made(&self) -> std::result::Result<&wgpu::ComputePipeline, String> {
        let made = self.0.made.get().expect("made where it was asked for");
        made.as_ref().map_err(Clone::clone)
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) use tab::Line;

#[cfg(target_arch = "wasm32")]
mod tab {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    use std::task::{Poll, Waker};

    use wasm_bindgen::prelude::*;

    use super::{Ask, Inner, Making, create, module};
    use crate::device::ctx::Core;

    /// The pipelines started and not made yet.
    pub(crate) struct Line {
        most: usize,
        asked: Mutex<Asked>,
    }

    #[derive(Default)]
    struct Asked {
        urgent: VecDeque<Job>,
        behind: VecDeque<Job>,
        compiling: usize,
        /// Whether an urgent one was ever asked for.
        urged: bool,
    }

    struct Job {
        /// Nothing is made for one nobody holds any more.
        making: Weak<Inner>,
        device: wgpu::Device,
        label: &'static str,
        wgsl: String,
        layout: wgpu::PipelineLayout,
        entry: &'static str,
    }

    #[derive(Default)]
    pub(super) struct Waiting {
        line: Weak<Line>,
        wakers: Mutex<Vec<Waker>>,
    }

    impl Line {
        /// At most as many at once as the machine has cores, and eight: the
        /// drivers compile under locks they share, and more take longer.
        pub(crate) fn new() -> Line {
            let cores = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
                .and_then(|navigator| {
                    js_sys::Reflect::get(&navigator, &"hardwareConcurrency".into())
                })
                .ok()
                .and_then(|cores| cores.as_f64())
                .unwrap_or(4.0);
            Line {
                most: (cores as usize).clamp(2, 8),
                asked: Mutex::default(),
            }
        }

        fn asked(&self) -> std::sync::MutexGuard<'_, Asked> {
            self.asked.lock().expect("the line's lock poisoned")
        }

        fn advance(self: &Arc<Self>) {
            loop {
                let job = {
                    let mut asked = self.asked();
                    if asked.compiling >= self.most {
                        return;
                    }
                    let mut next = asked.urgent.pop_front();
                    // (half the line stays free until something urgent came)
                    let open = if asked.urged {
                        self.most
                    } else {
                        self.most / 2
                    };
                    if next.is_none() && asked.compiling < open {
                        next = asked.behind.pop_front();
                    }
                    let Some(job) = next else {
                        return;
                    };
                    asked.compiling += 1;
                    job
                };
                let line = Arc::clone(self);
                web_std::spawn(async move {
                    if job.making.strong_count() > 0 {
                        let made = compile(&job).await;
                        if let Some(making) = job.making.upgrade() {
                            let _ = making.made.set(made);
                            let wakers = std::mem::take(
                                &mut *making.tab.wakers.lock().expect("wakers lock poisoned"),
                            );
                            wakers.into_iter().for_each(Waker::wake);
                        }
                    }
                    line.asked().compiling -= 1;
                    line.advance();
                });
            }
        }
    }

    impl Making {
        pub(super) fn first(&self) {
            let Some(line) = self.0.tab.line.upgrade() else {
                return;
            };
            let taken = |jobs: &mut VecDeque<Job>| {
                let at = jobs
                    .iter()
                    .position(|job| std::ptr::eq(job.making.as_ptr(), Arc::as_ptr(&self.0)));
                at.and_then(|at| jobs.remove(at))
            };
            let mut asked = line.asked();
            let job = taken(&mut asked.urgent).or_else(|| taken(&mut asked.behind));
            if let Some(job) = job {
                asked.urgent.push_front(job);
            }
        }

        pub(crate) fn start(core: &Arc<Core>, ask: Ask<'_>) -> Making {
            let inner = Arc::new(Inner {
                made: OnceLock::new(),
                tab: Waiting {
                    line: Arc::downgrade(&core.line),
                    wakers: Mutex::default(),
                },
            });
            let job = Job {
                making: Arc::downgrade(&inner),
                device: core.device.clone(),
                label: ask.label,
                wgsl: ask.wgsl.into_owned(),
                layout: ask.layout.clone(),
                entry: ask.entry,
            };
            {
                let mut asked = core.line.asked();
                asked.urged |= ask.urgent;
                let jobs = if ask.urgent {
                    &mut asked.urgent
                } else {
                    &mut asked.behind
                };
                jobs.push_back(job);
            }
            core.line.advance();
            Making(inner)
        }

        /// The pipeline, or why it was refused: waited for, ahead of every
        /// other, where it is still on its way.
        pub(crate) fn made(&self) -> Result<&wgpu::ComputePipeline, String> {
            if self.0.made.get().is_none() {
                self.first();
                crate::device::host::block_on_poll("createComputePipelineAsync", |cx| {
                    if self.0.made.get().is_some() {
                        return Poll::Ready(());
                    }
                    let mut wakers = self.0.tab.wakers.lock().expect("wakers lock poisoned");
                    wakers.push(cx.waker().clone());
                    Poll::Pending
                })
                .map_err(|fault| fault.to_string())?;
            }
            let made = self.0.made.get().expect("waited for");
            made.as_ref().map_err(Clone::clone)
        }
    }

    /// Makes `job`'s pipeline asynchronously. wgpu asks a device for
    /// pipelines synchronously alone, so its one call is taken by this
    /// module's own twice: to read the descriptor wgpu writes, and to hand
    /// wgpu the pipeline made from it.
    async fn compile(job: &Job) -> Result<wgpu::ComputePipeline, String> {
        let Some(device) = job.device.as_webgpu() else {
            return Err("the device is not the page's".into());
        };
        let device: JsValue = AsRef::<JsValue>::as_ref(device).clone();
        let scope = job.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = module(&job.device, job.label, &job.wgsl);
        let said = scope.pop();
        let asked = || create(&job.device, job.label, &module, &job.layout, job.entry);
        let (_, descriptor) = answered(&device, js_sys::Object::new().into(), asked);
        let made = async {
            let create = js_sys::Reflect::get(&device, &"createComputePipelineAsync".into())?;
            let create: js_sys::Function = create.dyn_into()?;
            let promise: js_sys::Promise = create.call1(&device, &descriptor)?.dyn_into()?;
            wasm_bindgen_futures::JsFuture::from(promise).await
        }
        .await;
        match (said.await, made) {
            (Some(error), _) => Err(error.to_string()),
            (None, Ok(pipeline)) => Ok(answered(&device, pipeline, asked).0),
            (None, Err(why)) => Err(js_sys::Reflect::get(&why, &"message".into())
                .ok()
                .and_then(|message| message.as_string())
                .unwrap_or_else(|| format!("{why:?}"))),
        }
    }

    /// `ask`, whose one `createComputePipeline` of `device` answers
    /// `pipeline`, and the descriptor it was called with.
    fn answered<T>(device: &JsValue, pipeline: JsValue, ask: impl FnOnce() -> T) -> (T, JsValue) {
        let read = std::rc::Rc::new(std::cell::RefCell::new(JsValue::UNDEFINED));
        let reads = std::rc::Rc::clone(&read);
        let answer = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |descriptor| {
            *reads.borrow_mut() = descriptor;
            pipeline.clone()
        });
        let name = JsValue::from("createComputePipeline");
        js_sys::Reflect::set(device, &name, answer.as_ref()).expect("a device takes properties");
        let value = ask();
        js_sys::Reflect::delete_property(device.unchecked_ref::<js_sys::Object>(), &name)
            .expect("a property set is deleted");
        (value, read.take())
    }
}
