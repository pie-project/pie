//! A still a driver laid out goes through the host's cut exactly as the
//! models' own processors would have it: Qwen's 16-pixel patches in 2 x 2
//! merge blocks, Gemma 4's in 3 x 3 pooling blocks, each read off the
//! repository's models, not off anything in Rust. The size a still is read
//! at is the driver's (the chat drivers' `vision`); a size that is not whole
//! blocks is refused.

use media::front::{EncodedSpan, Fault, Grid, Image};
use media::still::Filter;
use poem::star::ImageSpec;
use runtime::inferlet::media_decode as decode;
use runtime::inferlet::span_digest;

/// A deployment's still front end, as the runtime assembles it.
struct Front {
    spec: ImageSpec,
}

impl Front {
    fn of(deployment: &str) -> Front {
        let d = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog lists {deployment}"));
        let spec = d
            .image()
            .expect("the model states its media")
            .expect("a vision deployment reads stills");
        Front { spec }
    }

    /// `bytes` decoded, resized to `(h, w)` as the driver asks, and cut.
    fn encode(&self, bytes: &[u8], (h, w): (u32, u32)) -> media::front::Result<EncodedSpan> {
        let rgb = decode::decode(bytes)?;
        let still = decode::resized(&rgb, (h, w), Filter::Bicubic);
        Image {
            patch: self.spec.patch,
            block: self.spec.block,
            mrope: self.spec.mrope,
            row_end: self.spec.row_end,
            end: self.spec.end,
        }
        .cut(&still)
    }
}

mod png {

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in bytes {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
        #[allow(clippy::cast_possible_truncation)]
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let mut crc_over = Vec::with_capacity(4 + body.len());
        crc_over.extend_from_slice(kind);
        crc_over.extend_from_slice(body);
        out.extend_from_slice(&crc32(&crc_over).to_be_bytes());
    }

    pub fn png_rgb(w: u32, h: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((h * (1 + w * 3)) as usize);
        for y in 0..h {
            raw.push(0u8);
            for x in 0..w {
                raw.extend_from_slice(&pixel(x, y));
            }
        }

        let mut z = vec![0x78u8, 0x01];
        let mut at = 0usize;
        while at < raw.len() {
            let take = (raw.len() - at).min(0xffff);
            let last = u8::from(at + take == raw.len());
            z.push(last);
            #[allow(clippy::cast_possible_truncation)]
            let len = take as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(&raw[at..at + take]);
            at += take;
        }
        z.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    #[must_use]
    pub fn ramp(x: u32, y: u32) -> [u8; 3] {
        [
            ((x * 7 + y * 13) % 251) as u8,
            ((x * 31 + y * 3) % 251) as u8,
            ((x + y * 97) % 251) as u8,
        ]
    }
}

mod qwen {
    use super::*;

    const DEPLOYMENT: &str = "qwen35(size=d0p8b)-vision-u4g64-kv-bf16";

    #[test]
    fn media_pipe_is_the_pinned_preprocessing_every_case() {
        a_real_png_goes_through_the_whole_pipe();
        the_digest_is_stable_and_separates_two_images_one_run_cannot();
        the_refusals_fire_by_name();
    }

    fn a_real_png_goes_through_the_whole_pipe() {
        let fe = Front::of(DEPLOYMENT);
        assert_eq!((fe.spec.patch, fe.spec.block), (16, 2));
        let bytes = png::png_rgb(200, 120, png::ramp);
        // Qwen's smart resize frames 120 x 200 so.
        let span = fe
            .encode(&bytes, (224, 352))
            .expect("a well-formed PNG encodes");
        let (gh, gw) = (14, 22);
        assert_eq!(span.rows, gh * gw, "one payload row per pre-merge patch");
        assert_eq!(span.patch_grid, Grid::still(gh, gw));
        assert_eq!(
            span.grid,
            Grid::still(gh / 2, gw / 2),
            "the merged grid is what the token rectangle sees"
        );
        assert_eq!(span.token_count, gh * gw / 4);
        assert_eq!(span.position_span, (gw / 2).max(gh / 2));
        assert!(span.uses_mrope, "qwen's trunk rotates on the triple");
        assert_eq!(
            span.payload.len(),
            span.rows as usize * 3 * 16 * 16,
            "the payload is `rows · 3 · P²` bytes"
        );
        assert_eq!(span.positions.len(), span.rows as usize * 2);
        let first = span.payload[0];
        assert!(
            span.payload.iter().any(|&v| v != first),
            "the decoded image is uniform, so nothing downstream was exercised"
        );
    }

    fn the_digest_is_stable_and_separates_two_images_one_run_cannot() {
        let fe = Front::of(DEPLOYMENT);
        let one = fe
            .encode(&png::png_rgb(96, 96, png::ramp), (96, 96))
            .expect("one");
        let again = fe
            .encode(&png::png_rgb(96, 96, png::ramp), (96, 96))
            .expect("again");
        let other = fe
            .encode(
                &png::png_rgb(96, 96, |x, y| {
                    let mut p = png::ramp(x, y);
                    if x == 5 && y == 7 {
                        p[1] = p[1].wrapping_add(1);
                    }
                    p
                }),
                (96, 96),
            )
            .expect("other");

        assert_eq!(span_digest(&one).len(), 32, "blake3");
        assert_eq!(span_digest(&one), span_digest(&again));
        assert_eq!(
            one.token_count, other.token_count,
            "the ledger cannot tell two images apart"
        );
        assert_ne!(
            span_digest(&one),
            span_digest(&other),
            "and the digest must"
        );
    }

    fn the_refusals_fire_by_name() {
        let fe = Front::of(DEPLOYMENT);
        let empty = fe
            .encode(&[], (96, 96))
            .expect_err("zero bytes are refused");
        assert_eq!(empty.name(), "Decode", "{empty}");
        let garbage = fe
            .encode(b"this is not a picture, it is a sentence", (96, 96))
            .expect_err("prose is refused");
        assert!(matches!(garbage, Fault::Decode(_)));
        let ragged = fe
            .encode(&png::png_rgb(96, 96, png::ramp), (96, 100))
            .expect_err("a size not whole blocks is refused");
        assert!(matches!(ragged, Fault::Frame(_)), "{ragged}");
    }
}

mod gemma {
    use super::*;

    const DEPLOYMENT: &str = "gemma4(size=e4b)-vision-bf16-kv-bf16";

    #[test]
    fn media_pipe_is_the_pinned_preprocessing_1_every_case() {
        let fe = Front::of(DEPLOYMENT);
        assert_eq!((fe.spec.patch, fe.spec.block), (16, 3));
        let bytes = png::png_rgb(200, 120, png::ramp);
        // Gemma 4's budget frames 120 x 200 so.
        let span = fe
            .encode(&bytes, (576, 1008))
            .expect("a well-formed PNG encodes");
        let (gh, gw) = (36, 63);
        assert_eq!(
            span.rows,
            gh * gw,
            "one payload row per patch, and no padding"
        );
        assert_eq!(span.patch_grid, Grid::still(gh, gw));
        assert_eq!(span.token_count, gh * gw / 9);
        assert!(span.token_count <= 280);
        assert_eq!(span.grid, Grid::still(gh / 3, gw / 3));
        assert_eq!(
            span.position_span, span.token_count,
            "1-D rope advances by the rows the span occupies"
        );
        assert!(!span.uses_mrope, "gemma's trunk rotates scalar");
        assert_eq!(span.payload.len(), span.rows as usize * 3 * 16 * 16);
        assert_eq!(span.positions.len(), span.rows as usize * 2);
    }
}
