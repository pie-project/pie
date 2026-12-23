#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Runahead {
    pub frames_in_flight: u8,
}

impl Runahead {
    /// The most steps one frame carries: what a staged engine's ring lays
    /// per frame ([`Self::MAX_FRAMES`] is bounded by it).
    pub const STEPS_MAX: u8 = 4;

    #[must_use]
    pub const fn runs_ahead(&self) -> bool {
        self.frames_in_flight > 1
    }

    /// The most frames an engine with a staging ring keeps in flight: its
    /// ring's free set is one 64-bit word (`frames * STEPS_MAX + 1 <= 64`).
    pub const MAX_FRAMES: u8 = 15;

    /// The most frames in flight for an engine without a staging ring, where
    /// a posted frame is a host queue entry. An engine kind declares which
    /// bound it takes; every depth up to [`Self::MAX_FRAMES`] means what it
    /// always did.
    pub const UNSTAGED_MAX_FRAMES: u8 = 127;

    pub const F1: Runahead = Runahead {
        frames_in_flight: 1,
    };

    /// Frames in flight where the deployment states none: one landing while
    /// the next is formed, the least that runs ahead.
    pub const DEFAULT_FRAMES_IN_FLIGHT: u8 = 2;

    #[must_use]
    pub const fn of(frames_in_flight: u8) -> Runahead {
        let frames = if frames_in_flight == 0 {
            1
        } else if frames_in_flight > Runahead::MAX_FRAMES {
            Runahead::MAX_FRAMES
        } else {
            frames_in_flight
        };
        Runahead {
            frames_in_flight: frames,
        }
    }

    /// [`Runahead::of`] up to [`Runahead::UNSTAGED_MAX_FRAMES`]: the
    /// runtime's view of the configured depth (validated against the
    /// engine's own bound), equal to [`Runahead::of`] at every depth up to
    /// [`Runahead::MAX_FRAMES`].
    #[must_use]
    pub const fn unstaged(frames_in_flight: u8) -> Runahead {
        let frames = if frames_in_flight == 0 {
            1
        } else if frames_in_flight > Runahead::UNSTAGED_MAX_FRAMES {
            Runahead::UNSTAGED_MAX_FRAMES
        } else {
            frames_in_flight
        };
        Runahead {
            frames_in_flight: frames,
        }
    }

    #[must_use]
    pub const fn staging_depth(&self) -> usize {
        self.frames_in_flight as usize * Self::STEPS_MAX as usize + 1
    }

    #[must_use]
    pub const fn frames(&self) -> usize {
        self.frames_in_flight as usize
    }

    /// Frames a lane may keep submitted: the frames in flight and `cover`,
    /// the frames a lane's guest turnaround (drain the last token, submit
    /// the next frame) hides behind, as the runtime measures it at load
    /// (`runtime::scheduler::host_cover`).
    #[must_use]
    pub const fn submit_depth(&self, cover: usize) -> usize {
        self.frames_in_flight as usize + cover
    }

    #[must_use]
    pub const fn channel_capacity(&self, cover: usize, frame_size: usize) -> usize {
        self.submit_depth(cover) * frame_size + 1
    }

    /// The most cover whose channel ([`Runahead::channel_capacity`], a ring
    /// of one cell past it) fits a ring of `ring_cells`: `None` where the
    /// frames in flight alone, at no cover, do not; any cover where the
    /// engine states no bound.
    #[must_use]
    pub fn most_cover(&self, frame_size: usize, ring_cells: Option<u32>) -> Option<usize> {
        let Some(cells) = ring_cells else {
            return Some(usize::MAX);
        };
        // (frames + cover) * frame + 1 + 1 <= cells
        let frames_of = (cells as usize).checked_sub(2)? / frame_size.max(1);
        frames_of.checked_sub(self.frames())
    }
}

impl Default for Runahead {
    fn default() -> Runahead {
        Runahead::of(Runahead::DEFAULT_FRAMES_IN_FLIGHT)
    }
}

#[cfg(test)]
mod tests {
    use super::Runahead;

    /// The cover a ring of 64 cells holds at two frames in flight of two
    /// rows each: 29, whose channel of 63 takes all 64; 35's 75 does not.
    #[test]
    fn a_cover_is_held_to_the_ring() {
        let two = Runahead::of(2);
        assert_eq!(two.most_cover(2, Some(64)), Some(29));
        assert_eq!(two.channel_capacity(29, 2) + 1, 64);
        assert!(two.channel_capacity(35, 2) + 1 > 64);
        assert_eq!(two.most_cover(2, None), Some(usize::MAX));
        // frames of 32 rows: two frames alone take 65 cells
        assert_eq!(two.most_cover(32, Some(64)), None);
        assert_eq!(two.most_cover(31, Some(64)), Some(0));
    }

    #[test]
    fn every_admissible_depth_fits_one_free_word() {
        for frames in 1..=Runahead::MAX_FRAMES {
            assert!(Runahead::of(frames).staging_depth() <= 64);
        }
        assert_eq!(Runahead::of(Runahead::MAX_FRAMES).staging_depth(), 61);
        assert_eq!(Runahead::of(u8::MAX).frames_in_flight, Runahead::MAX_FRAMES);
        assert_eq!(Runahead::of(0).frames_in_flight, 1);
    }
}
