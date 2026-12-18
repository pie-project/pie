use rustc_hash::FxHashMap;

/// A Unigram language model's pieces, walked as Hugging Face's `tokenizers`
/// walks them: the best-scoring path over the pieces, a character no piece
/// spells alone as `unk` (consecutive ones fused into one), and with byte
/// fallback each fused `unk` spelled as the `<0xNN>` pieces of its bytes
/// instead, where the vocabulary holds them all.
#[derive(Debug)]
pub(crate) struct UnigramScores {
    pieces: FxHashMap<Box<str>, (u32, f64)>,
    max_len: usize,
    unk_id: u32,
    unk_score: f64,
    /// The `<0xNN>` piece of each byte, when the model falls back to bytes.
    byte_ids: Option<Box<[Option<u32>; 256]>>,
}

/// What a walk's `unk` costs below the lowest-scoring piece.
const UNK_PENALTY: f64 = 10.0;

impl UnigramScores {
    pub(crate) fn new(
        pieces: &[(String, f64)],
        unk_id: u32,
        byte_fallback: bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!pieces.is_empty(), "Unigram vocabulary is empty");
        anyhow::ensure!(
            (unk_id as usize) < pieces.len(),
            "unk_id {unk_id} is outside a {}-piece vocabulary",
            pieces.len()
        );
        let mut max_len = 0usize;
        let mut min_score = f64::INFINITY;
        let mut map: FxHashMap<Box<str>, (u32, f64)> =
            FxHashMap::with_capacity_and_hasher(pieces.len(), Default::default());
        for (index, (piece, score)) in pieces.iter().enumerate() {
            min_score = min_score.min(*score);
            if piece.is_empty() {
                continue;
            }
            max_len = max_len.max(piece.len());
            let id = u32::try_from(index)
                .map_err(|_| anyhow::anyhow!("Unigram vocabulary is longer than a u32 counts"))?;
            // A piece listed twice is its last listing's, as in `tokenizers`.
            map.insert(piece.as_str().into(), (id, *score));
        }
        let byte_ids = byte_fallback.then(|| {
            let mut ids = Box::new([None; 256]);
            for (byte, slot) in ids.iter_mut().enumerate() {
                *slot = map
                    .get(format!("<0x{byte:02X}>").as_str())
                    .map(|(id, _)| *id);
            }
            ids
        });
        Ok(Self {
            pieces: map,
            max_len,
            unk_id,
            unk_score: min_score - UNK_PENALTY,
            byte_ids,
        })
    }

    pub(crate) fn scores_by_id(&self, vocab: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; vocab];
        for (id, score) in self.pieces.values() {
            if let Some(cell) = out.get_mut(*id as usize) {
                *cell = *score as f32;
            }
        }
        out
    }

    pub(crate) fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub(crate) fn byte_fallback(&self) -> bool {
        self.byte_ids.is_some()
    }

    /// The byte a `<0xNN>` piece stands for, when the model falls back to
    /// bytes.
    pub(crate) fn byte_of(&self, id: u32) -> Option<u8> {
        let ids = self.byte_ids.as_ref()?;
        ids.iter()
            .position(|slot| *slot == Some(id))
            .map(|byte| byte as u8)
    }

    pub(crate) fn from_scores(
        pieces: &[(String, f32)],
        unk_id: u32,
        byte_fallback: bool,
    ) -> anyhow::Result<Self> {
        let pieces: Vec<(String, f64)> = pieces
            .iter()
            .map(|(piece, score)| (piece.clone(), f64::from(*score)))
            .collect();
        Self::new(&pieces, unk_id, byte_fallback)
    }

    /// The walk's ids, over every piece but the `barred` ids' (sorted).
    pub(crate) fn encode(&self, text: &str, barred: &[u32], ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let piece = |text: &str| {
            let found = self.pieces.get(text);
            found.filter(|(id, _)| barred.binary_search(id).is_err())
        };
        let size = text.len();
        // The best path ending at each byte: its score, where its last piece
        // starts (`usize::MAX` while none reaches it) and that piece's id.
        let mut best = vec![(0.0f64, usize::MAX, 0u32); size + 1];
        let mut at = 0;
        while at < size {
            let here = best[at].0;
            let rest = &text[at..];
            let char_len = rest.chars().next().map_or(1, char::len_utf8);
            let mut single = false;
            for end in 1..=self.max_len.min(rest.len()) {
                if !rest.is_char_boundary(end) {
                    continue;
                }
                let Some(&(id, score)) = piece(&rest[..end]) else {
                    continue;
                };
                let node = &mut best[at + end];
                let candidate = here + score;
                if node.1 == usize::MAX || candidate > node.0 {
                    *node = (candidate, at, id);
                }
                single |= end == char_len;
            }
            if !single {
                let node = &mut best[at + char_len];
                let candidate = here + self.unk_score;
                if node.1 == usize::MAX || candidate > node.0 {
                    *node = (candidate, at, self.unk_id);
                }
            }
            at += char_len;
        }

        // Walk back, fusing each run of `unk` into one span.
        let mut spans: Vec<(usize, usize, bool)> = Vec::new();
        let mut end = size;
        while end > 0 {
            let (_, start, id) = best[end];
            let unk = id == self.unk_id;
            match spans.last_mut() {
                Some(last) if unk && last.2 => last.0 = start,
                _ => spans.push((start, end, unk)),
            }
            end = start;
        }
        for &(start, end, _) in spans.iter().rev() {
            let span = &text[start..end];
            if let Some(&(id, _)) = piece(span) {
                ids.push(id);
                continue;
            }
            if let Some(bytes) = &self.byte_ids
                && let Some(spelled) = span
                    .bytes()
                    .map(|b| bytes[b as usize])
                    .collect::<Option<Vec<u32>>>()
            {
                ids.extend(spelled);
                continue;
            }
            ids.push(self.unk_id);
        }
    }
}
