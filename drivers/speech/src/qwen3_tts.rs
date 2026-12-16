//! Qwen3-TTS: a talker says a frame's first code from projected text and
//! codec rows, a predictor the other fifteen, and the frame's codes, embedded
//! and summed, are the talker's next row.
//!
//! The codec's control codes, the voices and the sampling are the release's
//! `config.json`'s and `generation_config.json`'s; the text's markers are
//! read from its tokenizer.

use std::collections::VecDeque;

use inferlet::eta::prelude::*;
use inferlet::model;
use inferlet::pieces::{Pieces, encode_marked};
use inferlet::step::fresh_seed;
use inferlet_wire::emit_error;
use inferlet_wire::speech::{SpeechRequest, too_long, unknown};

use crate::Sound;
use crate::args::Args;
use crate::codec::{RATE, Voice};
use crate::lane::{Kv, Lane};

pub const BOOK: u32 = 2048;
pub const BOOKS: usize = 16;
const TALKER_CODES: u32 = 3072;
/// The codec table's zero row, a seed row's token.
const ZERO: u32 = TALKER_CODES + 15 * BOOK;
const PAD: u32 = 2148;
const BOS: u32 = 2149;
const EOS: u32 = 2150;
const THINK: u32 = 2154;
const NO_THINK: u32 = 2155;
const THINK_BOS: u32 = 2156;
const THINK_EOS: u32 = 2157;

/// The release's `max_new_tokens`.
const MOST_FRAMES: usize = 8192;
/// The frames a text's token is given room for. A frame is 80 ms.
const FRAMES_A_TOKEN: usize = 6;
/// A stream's first piece, in frames, and its longest: each piece is twice
/// the one before, as a decode reads a few frames again however short it is.
const FIRST: usize = 18;
const LONGEST: usize = 64;

const VOICE: &str = "ryan";
const AUTO: &str = "auto";
/// A voice's code, and the dialect it speaks Chinese in.
const VOICES: [(&str, u32, Option<u32>); 9] = [
    ("serena", 3066, None),
    ("vivian", 3065, None),
    ("uncle_fu", 3010, None),
    ("ryan", 3061, None),
    ("aiden", 2861, None),
    ("ono_anna", 2873, None),
    ("sohee", 2864, None),
    ("eric", 2875, Some(2062)),
    ("dylan", 2878, Some(2074)),
];
const CHINESE: u32 = 2055;
const LANGUAGES: [(&str, u32); 10] = [
    ("chinese", CHINESE),
    ("english", 2050),
    ("german", 2053),
    ("italian", 2070),
    ("portuguese", 2071),
    ("spanish", 2054),
    ("japanese", 2058),
    ("korean", 2064),
    ("french", 2061),
    ("russian", 2069),
];

#[derive(Clone, Copy)]
struct Sampling {
    /// 0: the likeliest code.
    temperature: f32,
    top_k: u32,
    repetition_penalty: f32,
}

impl Sampling {
    fn of(req: &SpeechRequest, args: &Args) -> Sampling {
        Sampling {
            temperature: req.temperature.or(args.temperature).unwrap_or(0.9),
            top_k: args.top_k.unwrap_or(50).min(BOOK),
            repetition_penalty: args.repetition_penalty.unwrap_or(1.05),
        }
    }
}

/// The codes of `voice` and of the `language` it is told to speak, if any.
fn speaker(voice: &str, language: &str) -> Result<(u32, Option<u32>)> {
    let Some((_, code, dialect)) =
        (VOICES.iter()).find(|(name, ..)| name.eq_ignore_ascii_case(voice))
    else {
        return Err(emit_error(unknown("voice", voice, VOICES.map(|v| v.0))));
    };
    let told = if language.eq_ignore_ascii_case(AUTO) {
        None
    } else {
        let known = LANGUAGES
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(language));
        let Some((_, code)) = known else {
            let names = [AUTO].into_iter().chain(LANGUAGES.map(|l| l.0));
            return Err(emit_error(unknown("language", language, names)));
        };
        Some(*code)
    };
    let told = match told {
        None | Some(CHINESE) => dialect.or(told),
        other => other,
    };
    Ok((*code, told))
}

/// The tokens of the text's markers.
struct Marks {
    pad: u32,
    bos: u32,
    eos: u32,
}

impl Marks {
    fn of_model() -> Result<Marks> {
        let one = |text: &str| match model::encode(text).as_slice() {
            [id] => Ok(*id),
            ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
        };
        Ok(Marks {
            pad: one("<tts_pad>")?,
            bos: one("<tts_text_bos>")?,
            eos: one("<tts_text_eod>")?,
        })
    }
}

/// The prefill's rows, each a token and the code beside it: the role's text
/// alone; the codec's prefix under pads and the text's start; the text and
/// its end beside the codec's pad; the codec's start.
fn rows(
    role: &[u32],
    text: &[u32],
    marks: &Marks,
    (voice, language): (u32, Option<u32>),
) -> (Vec<u32>, Vec<Option<u32>>) {
    let mut prefix = match language {
        Some(code) => vec![THINK, THINK_BOS, code, THINK_EOS],
        None => vec![NO_THINK, THINK_BOS, THINK_EOS],
    };
    prefix.extend([voice, PAD]);
    let mut tokens = role.to_vec();
    let mut codes = vec![None; role.len()];
    tokens.extend(std::iter::repeat_n(marks.pad, prefix.len() - 1));
    tokens.push(marks.bos);
    codes.extend(prefix.into_iter().map(Some));
    tokens.extend(text);
    tokens.push(marks.eos);
    codes.extend(std::iter::repeat_n(Some(PAD), text.len() + 1));
    tokens.push(marks.pad);
    codes.push(Some(BOS));
    (tokens, codes)
}

/// The most tokens of text a sequence of `most` rows (0: unbounded) speaks,
/// beside `around` rows that are not text, where one pass carries `pass`.
fn room(most: usize, pass: usize, around: usize) -> usize {
    let speaks = match most {
        0 => MOST_FRAMES / FRAMES_A_TOKEN,
        most => {
            (most.saturating_sub(around) / (1 + FRAMES_A_TOKEN)).min(MOST_FRAMES / FRAMES_A_TOKEN)
        }
    };
    speaks.min(pass.saturating_sub(around))
}

/// A code off `logits`: their argmax at temperature 0, else a draw
/// from the `top_k` likeliest, on the device.
fn draw(logits: &Tensor, by: Sampling, rng: &Tensor) -> Tensor {
    if by.temperature == 0.0 {
        return reduce_argmax(logits);
    }
    let (top, index) = top_k(logits, by.top_k);
    let pick = gumbel_max(&top / by.temperature, rng);
    cast(
        gather(&index, reshape(cast(&pick, dtype::u32), [1])),
        dtype::i32,
    )
}

/// Frames whose codes the host has yet to collect while later ones run.
const LOOKAHEAD: usize = 2;

/// What one frame's passes hand each other on the device. The host reads
/// only the codes, which land while later frames run.
struct Links {
    /// The predictor's next token: the first code, then each code drawn.
    token: Channel,
    /// The talker's hidden, the predictor's seed row.
    seed: Channel,
    /// The frame's codes as rows of the codec table: the talker's next row
    /// is their sum.
    joined: Channel,
    /// The first code, and the other fifteen.
    first: Channel,
    rest: Channel,
    /// The KV the frame's predictor passes write, held until they land.
    predicted: Option<Kv>,
}

impl Links {
    fn new(hidden: u32) -> Links {
        Links {
            token: Channel::new([1], dtype::i32).queued(),
            seed: Channel::new([1, hidden], dtype::f32).queued(),
            joined: Channel::new([1, BOOKS as u32], dtype::i32).queued(),
            first: Channel::new([1], dtype::i32),
            rest: Channel::new([1], dtype::i32).capacity(BOOKS as u32),
            predicted: None,
        }
    }

    /// The frame's codes, or none at the end of speech.
    async fn collect(&self) -> Result<Option<[u32; BOOKS]>> {
        let first = *self
            .first
            .take_host::<Vec<i32>>()
            .await?
            .first()
            .unwrap_or(&0) as u32;
        let mut frame = [0u32; BOOKS];
        frame[0] = first;
        for code in frame[1..].iter_mut() {
            *code = *self
                .rest
                .take_host::<Vec<i32>>()
                .await?
                .first()
                .unwrap_or(&0) as u32;
        }
        Ok((first != EOS).then_some(frame))
    }
}

/// The talker's draw of a frame's first code, on the device: its logits
/// with each code said before penalized once (transformers' repetition
/// penalty) and the codec's control codes masked (end of speech allowed from
/// the third frame), then the next frame's links filled in.
struct Talk {
    width: u32,
    hidden: u32,
    by: Sampling,
    seen: Channel,
    rng: Channel,
}

impl Talk {
    /// The draw after `pass`; the prefill's (`fresh`, the sampler's seed)
    /// starts the penalty and the random stream the later ones carry on.
    fn draw(&self, pass: &ForwardPass, rows: u32, frame: usize, links: &Links, fresh: Option<u32>) {
        let (width, hidden, by) = (self.width, self.hidden, self.by);
        let (seen, rng) = (self.seen, self.rng);
        let (token, seed, joined, first) = (links.token, links.seed, links.joined, links.first);
        pass.epilogue(move || {
            let all = reshape(intrinsics::output(0, "hidden"), [rows * width]);
            let last = gather(&all, iota(width) + (rows - 1) * width);
            let logits = gather(&last, iota(TALKER_CODES));
            let state = gather(&last, iota(hidden) + TALKER_CODES);
            let said = match fresh {
                Some(_) => broadcast(0.0f32, [TALKER_CODES]),
                None => seen.take(),
            };
            let penalized = select(
                gt(&said, 0.0f32),
                select(
                    lt(&logits, 0.0f32),
                    &logits * by.repetition_penalty,
                    &logits / by.repetition_penalty,
                ),
                &logits,
            );
            let index = iota(TALKER_CODES);
            let speech = lt(&index, BOOK);
            let allowed = if frame >= 2 {
                or(speech, eq(&index, EOS))
            } else {
                speech
            };
            let masked = mask_apply(&penalized, allowed);
            let r = match fresh {
                Some(start) => select(
                    eq(iota(2), 0u32),
                    broadcast(start, [2]),
                    broadcast(1u32, [2]),
                ),
                None => rng.take(),
            };
            let drawn = draw(&masked, by, &r);
            let code = reshape(drawn, [1]);
            seen.put(scatter_set(
                &said,
                cast(&code, dtype::u32),
                broadcast(1.0f32, [1]),
            ));
            rng.put(&r + iota(2));
            token.put(&code);
            first.put(&code);
            joined.put(reshape(
                scatter_set(broadcast(0i32, [BOOKS as u32]), broadcast(0u32, [1]), &code),
                [1, BOOKS as u32],
            ));
            seed.put(reshape(state, [1, hidden]));
        });
    }
}

/// A frame's predictor passes over a KV of the frame's own, drawing its
/// other fifteen books on the device: one seeds the KV with the talker's
/// hidden, the other runs fifteen times, each epilogue drawing the next code
/// from its book's logits and feeding it straight back as the next row's
/// token.
fn draw_books(
    kv: &Kv,
    links: &Links,
    by: Sampling,
    seed: u32,
) -> Result<(ForwardPass, ForwardPass)> {
    let first = kv.pass(
        &Channel::from([ZERO as i32]),
        1,
        0,
        &[("seed", &links.seed)],
    )?;
    let settled = Channel::new([1], dtype::f32).queued();
    let books = kv.lane.width("logits")?;
    first.epilogue(move || {
        settled.put(gather(
            reshape(intrinsics::output_rows(0, "logits", 1), [books]),
            broadcast(0u32, [1]),
        ))
    });

    let tok_in = links.token;
    let lane = Channel::from([0u32, 1]);
    let pos = Channel::from([1u32]);
    let kv_len = Channel::from([2u32]);
    let base = Channel::from([0u32]);
    let rng = Channel::from([seed, 1u32]);
    let width = kv.lane.input("seed")?.width;
    let zeros = Channel::from_shaped([1, width], vec![0f32; width as usize].as_slice());
    let (out, joined) = (links.rest, links.joined);

    let pass = kv.lane.pass()?;
    pass.embed(&tok_in, &lane)?;
    pass.input(0, "seed", &zeros)?;
    pass.state(
        &[&kv.ws],
        StateGeometry {
            positions: Some(&pos),
            slots: Some(&pos),
            kv_len: Some(&kv_len),
            fold: Fold::All,
            ..StateGeometry::default()
        },
    )?;
    pass.epilogue(move || {
        let at = base.take();
        let r = rng.take();
        let here = pos.take();
        let codes = reshape(joined.take(), [BOOKS as u32]);
        let book = reshape(intrinsics::output_rows(0, "logits", 1), [books]);
        let drawn = draw(&book, by, &r);
        let drawn = reshape(drawn, [1]);
        out.put(&drawn);
        let row = &drawn + cast(&at, dtype::i32) + TALKER_CODES as i32;
        tok_in.put(&row);
        joined.put(reshape(
            scatter_set(&codes, &at / BOOK + 1u32, &row),
            [1, BOOKS as u32],
        ));
        let next = &here + 1u32;
        pos.put(&next);
        kv_len.put(&next + 1u32);
        base.put(&at + BOOK);
        rng.put(&r + iota(2));
    });
    Ok((first, pass))
}

/// The seeds of the device's draws.
struct Seeds(u64);

impl Seeds {
    fn new(seed: u64) -> Seeds {
        Seeds(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64).to_bits() as u32
    }
}

/// Says `req`'s text to `sound`.
pub async fn say(req: &SpeechRequest, args: &Args, sound: &mut Sound) -> Result<()> {
    let voice = req.voice.as_deref().or(args.voice.as_deref());
    let language = req.language.as_deref().or(args.language.as_deref());
    let who = speaker(voice.unwrap_or(VOICE), language.unwrap_or(AUTO))?;
    let by = Sampling::of(req, args);

    let mut prompt = Pieces::new();
    prompt
        .control("<|im_start|>assistant\n")
        .data(&req.input)
        .control("<|im_end|>\n<|im_start|>assistant\n");
    let ids = prompt.encode(encode_marked).tokens;
    // Three tokens open the turn, five close it and open the next.
    let (role, text) = match ids.len().checked_sub(5) {
        Some(end) if end > 3 => (&ids[..3], &ids[3..end]),
        _ => return Err("the text encodes to no token".into()),
    };
    let (tokens, codes) = rows(role, text, &Marks::of_model()?, who);
    let n = tokens.len();
    let most = model::max_sequence_tokens() as usize;
    let fits = room(most, model::max_pass_rows() as usize, n - text.len());
    if text.len() > fits {
        return Err(emit_error(too_long(text.len(), fits)));
    }
    let frames = match most {
        0 => MOST_FRAMES,
        most => MOST_FRAMES.min(most - n),
    };

    // A row's codec part: its one code, or none.
    let mut beside = vec![0i32; n * BOOKS];
    let mut weights = vec![0f32; n * BOOKS];
    for (row, code) in codes.iter().enumerate() {
        if let Some(code) = code {
            beside[row * BOOKS] = *code as i32;
            weights[row * BOOKS] = 1.0;
        }
    }

    let (talker, predictor) = (Lane::of("talker")?, Lane::of("predictor")?);
    let pipe = Pipeline::new();
    let (n, books) = (n as u32, BOOKS as u32);
    let mut seeds = Seeds::new(req.seed.unwrap_or_else(|| fresh_seed().into()));
    let mut talk = Kv::new(talker, n)?;
    let talk_out = Talk {
        width: talk.lane.width("hidden")?,
        hidden: predictor.input("seed")?.width,
        by,
        seen: Channel::new([TALKER_CODES], dtype::f32).queued(),
        rng: Channel::new([2], dtype::u32).queued(),
    };
    let mut links = Links::new(talk_out.hidden);
    let prefill = talk.pass(
        &Channel::from_iter(tokens.iter().map(|&t| t as i32)),
        n,
        0,
        &[
            (
                "codes",
                &Channel::from_shaped([n, books], beside.as_slice()),
            ),
            (
                "code_weights",
                &Channel::from_shaped([n, books], weights.as_slice()),
            ),
        ],
    )?;
    talk_out.draw(&prefill, n, 0, &links, Some(seeds.next()));
    prefill.submit(&pipe).context("the talker's prefill")?;

    // Every frame's passes go in back to back, each reading what the one
    // before it left on the device; the host only collects the codes, a few
    // frames behind, and stops at the end of speech.
    let pad = tokens[n as usize - 1] as i32;
    // A frame's row sums all sixteen of its codes.
    let summed = Channel::from_shaped([1, books], [1f32; BOOKS].as_slice());
    let mut codec = Voice::new()?;
    let mut waiting: Vec<[u32; BOOKS]> = Vec::new();
    let mut piece = if sound.streams() { FIRST } else { LONGEST };
    let mut inflight: VecDeque<Links> = VecDeque::new();
    for (f, at) in (0..frames).zip(n..) {
        let predict = Kv::new(predictor.clone(), books + 1)?;
        let (seed, chain) = draw_books(&predict, &links, by, seeds.next())?;
        let next = Links::new(talk_out.hidden);
        talk.grow(at + 1)?;
        let step = talk.pass(
            &Channel::from([pad]),
            1,
            at,
            &[("codes", &links.joined), ("code_weights", &summed)],
        )?;
        talk_out.draw(&step, 1, f + 1, &next, None);
        // The frame's passes in order, as many to a submitted frame as the
        // runtime takes: the seed, the fifteen draws, the talker.
        let passes: Vec<Option<&ForwardPass>> = std::iter::once(&seed)
            .chain(std::iter::repeat_n(&chain, BOOKS - 1))
            .chain([&step])
            .map(Some)
            .collect();
        for slots in passes.chunks(frame_size()) {
            submit_frame(&pipe, slots).context("a frame's passes")?;
        }
        links.predicted = Some(predict);
        inflight.push_back(std::mem::replace(&mut links, next));
        while inflight.len() > LOOKAHEAD || (f + 1 == frames && !inflight.is_empty()) {
            let done = inflight.pop_front().expect("a frame in flight");
            let Some(frame) = done.collect().await? else {
                codec.take(&waiting, &pipe).await?;
                sound.hear(codec.hear(&pipe).await?, RATE);
                pipe.close();
                return Ok(());
            };
            waiting.push(frame);
            if waiting.len() >= piece {
                codec.take(&waiting, &pipe).await?;
                sound.hear(codec.hear(&pipe).await?, RATE);
                waiting.clear();
                piece = (piece * 2).min(LONGEST);
            }
        }
    }
    pipe.close();
    Err(format!(
        "the speech did not end within the {frames} frames it has room for"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dialect_s_voice_speaks_it_for_chinese_alone() {
        assert_eq!(speaker("Eric", "auto"), Ok((2875, Some(2062))));
        assert_eq!(speaker("eric", "chinese"), Ok((2875, Some(2062))));
        assert_eq!(speaker("eric", "English"), Ok((2875, Some(2050))));
        assert_eq!(speaker("ryan", "chinese"), Ok((3061, Some(CHINESE))));
        assert_eq!(speaker("ryan", "auto"), Ok((3061, None)));
        assert!(speaker("alloy", "auto").unwrap_err().contains("serena"));
        assert!(speaker("ryan", "latin").unwrap_err().contains("english"));
    }

    #[test]
    fn a_prefill_s_text_stands_beside_the_codec_s_pad() {
        let marks = Marks {
            pad: 90,
            bos: 91,
            eos: 92,
        };
        let (tokens, codes) = rows(&[1, 2, 3], &[10, 11], &marks, (3061, Some(2050)));
        assert_eq!(tokens, [1, 2, 3, 90, 90, 90, 90, 90, 91, 10, 11, 92, 90]);
        let prefix = [THINK, THINK_BOS, 2050, THINK_EOS, 3061, PAD];
        assert_eq!(codes[..3], [None; 3]);
        assert_eq!(codes[3..9], prefix.map(Some));
        assert_eq!(codes[9..], [PAD, PAD, PAD, BOS].map(Some));
        let (tokens, codes) = rows(&[1, 2, 3], &[10], &marks, (3061, None));
        assert_eq!(tokens.len(), codes.len());
        assert_eq!(codes[3], Some(NO_THINK));
    }

    #[test]
    fn a_text_is_given_room_for_its_speech() {
        assert_eq!(room(712, 4096, 12), 100);
        assert_eq!(room(712, 50, 12), 38);
        assert_eq!(room(4, 4096, 12), 0);
        assert_eq!(room(0, 4096, 12), MOST_FRAMES / FRAMES_A_TOKEN);
    }
}
