pub type Result<T> = std::result::Result<T, String>;

pub trait Context<T> {
    fn context(self, what: &str) -> Result<T>;

    fn with_context<C: std::fmt::Display, F: FnOnce() -> C>(self, what: F) -> Result<T>;
}

impl<T, E: std::fmt::Display> Context<T> for std::result::Result<T, E> {
    fn context(self, what: &str) -> Result<T> {
        self.map_err(|error| format!("{what}: {error}"))
    }

    fn with_context<C: std::fmt::Display, F: FnOnce() -> C>(self, what: F) -> Result<T> {
        self.map_err(|error| format!("{}: {error}", what()))
    }
}

impl<T> Context<T> for Option<T> {
    fn context(self, what: &str) -> Result<T> {
        self.ok_or_else(|| what.to_string())
    }

    fn with_context<C: std::fmt::Display, F: FnOnce() -> C>(self, what: F) -> Result<T> {
        self.ok_or_else(|| what().to_string())
    }
}

pub use serde;
pub use serde_json;

pub use inferlet_macros::{driver, main};

wit_bindgen::generate!({
    path: "wit",
    world: "inferlet",
    pub_export_macro: true,
    generate_all,
});

pub use wit_bindgen;

/// The bindings of `world driver`: its imports are the crate's own, and it
/// exports `handler`, which [`driver`] implements.
#[doc(hidden)]
pub mod driver_world {
    wit_bindgen::generate!({
        path: "wit",
        world: "driver",
        pub_export_macro: true,
        export_macro_name: "export_driver",
        default_bindings_module: "::inferlet::driver_world",
        with: {
            "pie:inferlet/types@0.7.0": crate::pie::inferlet::types,
            "pie:inferlet/model@0.7.0": crate::pie::inferlet::model,
            "pie:inferlet/tokenizer@0.7.0": crate::pie::inferlet::tokenizer,
            "pie:inferlet/pipeline@0.7.0": crate::pie::inferlet::pipeline,
            "pie:inferlet/working-set@0.7.0": crate::pie::inferlet::working_set,
            "pie:inferlet/channel@0.7.0": crate::pie::inferlet::channel,
            "pie:inferlet/forward@0.7.0": crate::pie::inferlet::forward,
            "pie:inferlet/grammar@0.7.0": crate::pie::inferlet::grammar,
            "pie:inferlet/media@0.7.0": crate::pie::inferlet::media,
            "pie:inferlet/frames@0.7.0": crate::pie::inferlet::frames,
            "pie:inferlet/session@0.7.0": crate::pie::inferlet::session,
            "pie:inferlet/system@0.7.0": crate::pie::inferlet::system,
            "pie:inferlet/blob@0.7.0": crate::pie::inferlet::blob,
            "pie:inferlet/serve@0.7.0": crate::pie::inferlet::serve,
            "wasi:http/types@0.3.0": crate::wasi::http::types,
            "wasi:http/client@0.3.0": crate::wasi::http::client,
            "wasi:clocks/types@0.3.0": crate::wasi::clocks::types,
            "wasi:clocks/monotonic-clock@0.3.0": crate::wasi::clocks::monotonic_clock,
            "wasi:clocks/system-clock@0.3.0": crate::wasi::clocks::system_clock,
            "wasi:filesystem/types@0.3.0": crate::wasi::filesystem::types,
            "wasi:filesystem/preopens@0.3.0": crate::wasi::filesystem::preopens,
        },
    });
}

pub mod serve;
pub use serve::{Request, Response};

/// What a driver tells before its model is loaded: the pass it asks of each
/// input (`#[inferlet::driver(passes = ...)]`, a function of the route's
/// args and the model's meta, each JSON, and its voxel inputs).
pub mod passes {
    pub use crate::driver_world::exports::pie::inferlet::passes::{Input, Pass};
}

pub use pie::inferlet::types;

pub mod beam;
pub mod eta;
pub mod meta;
/// The standard sampler's stage bodies ([`eta_dsl::sampler`]).
pub use eta_dsl::sampler;
pub mod date;
pub mod demux;
pub mod guide;
pub mod holdback;
pub mod lane;
pub mod mask;
pub mod pieces;
pub mod speculative;
pub mod stand_in;
pub mod step;
pub mod tokenizer;
pub mod trigger;

pub mod latent;
pub mod vocoder;

pub mod model {
    pub use crate::meta::{
        AudioSpace, BlockDrafter, Condition, CutSpan, Encoding, Guidance, LatentSpace,
        ScheduleFact, ScheduleKind, Solver, Start, StreamShift, TextCut, TextPad, audio,
        conditions, draft_block, draft_depth, latent, meta_value, schedule, solver, start,
        text_cut, text_pad, text_reading, text_tokenizer, text_tokenizer_of,
    };
    pub use crate::pie::inferlet::model::{
        Cells, ClipCut, ClipPiece, InputAxis, InputDecl, LaneDecl, MultipleUpTo, OutputDecl,
        RowCount, SwitchDecl, adapters, channel_capacity, cut_clip, frame_size, frames_in_flight,
        holds_pass, kv_page_size, lane, max_pass_clips, max_pass_rows, max_pass_voxels,
        max_picture_blocks, max_sequence_tokens, meta, name, output_vocab_size, rs_state_size,
        run_ahead_window, switches, takes_rows_back,
    };

    impl RowCount {
        /// The most rows (a voxel input's voxels) a lane of the input
        /// binds, where its program states a bound: `most(n)`, or a padded
        /// input's `multiple-up-to`.
        #[must_use]
        pub fn most(self) -> Option<u32> {
            match self {
                RowCount::Most(most) | RowCount::MultipleUpTo(MultipleUpTo { most, .. }) => {
                    Some(most)
                }
                RowCount::Exact(_) | RowCount::Multiple(_) | RowCount::PatchesPlus(_) => None,
            }
        }
    }

    /// What a lane under these `(name, value)` switches binds.
    pub fn lane_of(switches: &[(&str, &str)]) -> Result<LaneDecl, String> {
        let pairs: Vec<(String, String)> = switches
            .iter()
            .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
            .collect();
        lane(&pairs)
    }

    /// Every working set this program makes from here on, and every pass
    /// that binds none, is computed with the served adapter `name`
    /// ([`adapters`]); with none, by the model alone.
    pub fn adapter(name: Option<&str>) -> Result<(), String> {
        crate::pie::inferlet::forward::adapter(name)
    }

    /// The switch `name` the model declares.
    #[must_use]
    pub fn switch(name: &str) -> Option<SwitchDecl> {
        switches().into_iter().find(|decl| decl.name == name)
    }
    pub use crate::pie::inferlet::tokenizer::{
        Token, decode, encode, role, special_tokens, split_regex, token_bytes, tokens_with_prefix,
        vocabs,
    };
}

pub mod runtime {
    pub use crate::pie::inferlet::system::*;
}

pub async fn sleep(duration: std::time::Duration) {
    let nanos = duration.as_nanos().min(u64::MAX as u128) as u64;
    crate::wasi::clocks::monotonic_clock::wait_for(nanos).await;
}

pub fn monotonic_now_ns() -> u64 {
    crate::wasi::clocks::monotonic_clock::now()
}

pub mod session {
    pub use crate::pie::inferlet::session::*;
}

/// The name in a `{"$handle": name}` a client wrote where a handle goes.
pub(crate) fn handle_marker<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<String, D::Error> {
    #[derive(serde::Deserialize)]
    struct Marker {
        #[serde(rename = "$handle")]
        handle: String,
    }
    Ok(<Marker as serde::Deserialize>::deserialize(deserializer)?.handle)
}

pub mod frames {
    pub use crate::pie::inferlet::blob::Blob;
    pub use crate::pie::inferlet::frames::{
        AudioFormat, Clip, Encodes, FrameBounds, Frames, ImageFormat, Pcm, encode_bounds,
    };
    use crate::pie::inferlet::session::{self, Handle, HandleKind};

    impl Frames {
        /// The handle the launch moved in under `name`.
        pub fn take(name: &str) -> Option<Frames> {
            match session::take(name, HandleKind::Frames)? {
                Handle::Frames(frames) => Some(frames),
                _ => None,
            }
        }

        /// Hands these pictures to the client under the launch's `name`.
        pub fn give(self, name: &str) -> Result<(), String> {
            session::give(name, Handle::Frames(self))
        }
    }

    impl Pcm {
        /// The handle the launch moved in under `name`.
        pub fn take(name: &str) -> Option<Pcm> {
            match session::take(name, HandleKind::Pcm)? {
                Handle::Pcm(pcm) => Some(pcm),
                _ => None,
            }
        }

        /// Hands this sound to the client under the launch's `name`.
        pub fn give(self, name: &str) -> Result<(), String> {
            session::give(name, Handle::Pcm(self))
        }
    }

    /// `Frames` in a typed input is the handle the client wrote there.
    impl<'de> serde::Deserialize<'de> for Frames {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let handle = crate::handle_marker(deserializer)?;
            Frames::take(&handle).ok_or_else(|| {
                serde::de::Error::custom(format!("the launch moved in no frames `{handle}`"))
            })
        }
    }

    /// `Pcm` in a typed input is the handle the client wrote there.
    impl<'de> serde::Deserialize<'de> for Pcm {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let handle = crate::handle_marker(deserializer)?;
            Pcm::take(&handle).ok_or_else(|| {
                serde::de::Error::custom(format!("the launch moved in no pcm `{handle}`"))
            })
        }
    }
}

pub mod grammar {
    pub use crate::pie::inferlet::grammar::*;

    impl Matcher {
        /// The handle the launch moved in under `name`.
        pub fn take(name: &str) -> Option<Matcher> {
            use crate::pie::inferlet::session::{Handle, HandleKind, take};
            match take(name, HandleKind::Matcher)? {
                Handle::Matcher(matcher) => Some(matcher),
                _ => None,
            }
        }

        /// Hands this matcher back to the client under the launch's `name`.
        pub fn give(self, name: &str) -> Result<(), String> {
            use crate::pie::inferlet::session::{Handle, give};
            give(name, Handle::Matcher(self))
        }
    }

    /// A `Matcher` in a typed input is the handle the client wrote there.
    impl<'de> serde::Deserialize<'de> for Matcher {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let handle = crate::handle_marker(deserializer)?;
            Matcher::take(&handle).ok_or_else(|| {
                serde::de::Error::custom(format!("the launch moved in no matcher `{handle}`"))
            })
        }
    }
}

pub mod media {
    pub use crate::pie::inferlet::forward::{MediaAt as At, MediaSpan as Span};
    pub use crate::pie::inferlet::frames::{Clip, Filter, Frames, MirrorEdge};
    pub use crate::pie::inferlet::media::{
        Audio, Image, LaidStill, Lay, Place, StillsRun, Strided,
    };

    /// What one run of a prompt's tokens holds: a still, or several stills
    /// laid in one run.
    pub enum Picture {
        Still(Image),
        Stills(Stills),
    }

    /// A run several stills fill (`stills-run`), its stills held: each with
    /// where it goes, the times of a clip's (none, all 0), the run's rows
    /// each mark is at, and those that are text.
    pub struct Stills {
        pub rows: u32,
        pub stills: Vec<(Image, Lay)>,
        pub times: Vec<u32>,
        pub row_ends: Vec<u32>,
        pub ends: Vec<u32>,
        pub text: Vec<u32>,
    }

    impl Stills {
        /// The run as a pass binds it.
        #[must_use]
        pub fn run(&self) -> StillsRun<'_> {
            StillsRun {
                rows: self.rows,
                stills: (self.stills.iter().enumerate())
                    .map(|(i, (still, laid))| LaidStill {
                        still,
                        laid: *laid,
                        time: self.times.get(i).copied().unwrap_or(0),
                    })
                    .collect(),
                row_ends: self.row_ends.clone(),
                ends: self.ends.clone(),
                text: self.text.clone(),
            }
        }
    }

    impl Stills {
        /// This run gone on by `next`, whose first row is this one's row
        /// `at`: the rows between them are the prompt's own text.
        pub fn go_on(&mut self, next: Stills, at: u32) {
            let past = |rows: Vec<u32>| rows.into_iter().map(move |row| at + row);
            self.times.resize(self.stills.len(), 0);
            self.times.extend(next.times);
            self.stills
                .extend(next.stills.into_iter().map(|(still, lay)| {
                    let lay = match lay {
                        Lay::At(laid) => Lay::At(Strided {
                            offset: at + laid.offset,
                            ..laid
                        }),
                        placed @ Lay::Placed(_) => placed,
                    };
                    (still, lay)
                }));
            self.times.resize(self.stills.len(), 0);
            self.text.extend(self.rows..at);
            self.text.extend(past(next.text));
            self.row_ends.extend(past(next.row_ends));
            self.ends.extend(past(next.ends));
            self.rows = at + next.rows;
        }
    }

    impl From<Image> for Picture {
        fn from(image: Image) -> Picture {
            Picture::Still(image)
        }
    }

    impl Picture {
        /// The token rows of its run.
        #[must_use]
        pub fn rows(&self) -> u32 {
            match self {
                Picture::Still(image) => image.token_count(),
                Picture::Stills(stills) => stills.rows,
            }
        }

        /// Its content hash: the still's, or the run's (every still, where
        /// each lands, the marks). A key over its rows folds it in.
        #[must_use]
        pub fn digest(&self) -> Vec<u8> {
            match self {
                Picture::Still(image) => image.digest(),
                Picture::Stills(stills) => {
                    crate::pie::inferlet::media::stills_digest(&stills.run())
                }
            }
        }

        /// The span a pass binds for it.
        #[must_use]
        pub fn span(&self) -> Span<'_> {
            match self {
                Picture::Still(image) => Span::Image(image),
                Picture::Stills(stills) => Span::Stills(stills.run()),
            }
        }
    }
}
