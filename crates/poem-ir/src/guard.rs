use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Guard {
    Always,
    Fact(u8),
    Not(Box<Guard>),
    And(Box<Guard>, Box<Guard>),
    Or(Box<Guard>, Box<Guard>),
}

impl std::ops::Not for Guard {
    type Output = Guard;

    fn not(self) -> Guard {
        Guard::Not(Box::new(self))
    }
}

impl Guard {
    /// `a ∧ b`, spelled as one side when its conjuncts already hold every
    /// conjunct of the other: a node narrowed twice by the same condition
    /// keeps the guard its neighbours spell, so a fusion that joins nodes
    /// of one guard sees one.
    #[must_use]
    pub fn and(a: Guard, b: Guard) -> Guard {
        match (a, b) {
            (Guard::Always, x) | (x, Guard::Always) => x,
            (a, b) if a.spells_all(&b) => a,
            (a, b) if b.spells_all(&a) => b,
            (a, b) => Guard::And(Box::new(a), Box::new(b)),
        }
    }

    /// Whether every conjunct of `other` is spelled among this guard's.
    fn spells_all(&self, other: &Guard) -> bool {
        let mut mine = Vec::new();
        self.conjuncts(&mut mine);
        let mut theirs = Vec::new();
        other.conjuncts(&mut theirs);
        theirs.iter().all(|t| mine.contains(t))
    }

    #[must_use]
    pub fn or(a: Guard, b: Guard) -> Guard {
        Guard::Or(Box::new(a), Box::new(b))
    }

    #[must_use]
    pub fn narrow(outer: Guard, inner: Guard) -> Guard {
        if matches!(outer, Guard::Always) {
            return inner;
        }
        let joined = Guard::and(outer, inner.clone());
        if joined.equivalent(&inner) {
            inner
        } else {
            joined
        }
    }

    #[must_use]
    pub fn holds(&self, word: u64) -> bool {
        match self {
            Guard::Always => true,
            Guard::Fact(bit) => word & (1 << bit) != 0,
            Guard::Not(a) => !a.holds(word),
            Guard::And(a, b) => a.holds(word) && b.holds(word),
            Guard::Or(a, b) => a.holds(word) || b.holds(word),
        }
    }

    fn bits_into(&self, bits: &mut Vec<u8>) {
        match self {
            Guard::Always => {}
            Guard::Fact(bit) => bits.push(*bit),
            Guard::Not(a) => a.bits_into(bits),
            Guard::And(a, b) | Guard::Or(a, b) => {
                a.bits_into(bits);
                b.bits_into(bits);
            }
        }
    }

    #[must_use]
    pub fn referenced_bits(&self) -> Vec<u8> {
        let mut bits = Vec::new();
        self.bits_into(&mut bits);
        bits.sort_unstable();
        bits.dedup();
        bits
    }

    #[must_use]
    pub fn equivalent(&self, other: &Guard) -> bool {
        self.agree(other, |mine, theirs| mine == theirs)
    }

    #[must_use]
    pub fn implies(&self, outer: &Guard) -> bool {
        self.agree(outer, |mine, theirs| !mine || theirs)
    }

    fn agree(&self, other: &Guard, agree: impl Fn(bool, bool) -> bool) -> bool {
        let mut bits = self.referenced_bits();
        for bit in other.referenced_bits() {
            if !bits.contains(&bit) {
                bits.push(bit);
            }
        }
        if bits.is_empty() {
            return agree(self.holds(0), other.holds(0));
        }
        assert!(bits.len() <= 20, "a condition over {} facts", bits.len());
        (0..1u64 << bits.len()).all(|assignment| {
            let mut word = 0u64;
            for (i, bit) in bits.iter().enumerate() {
                if assignment & (1 << i) != 0 {
                    word |= 1 << bit;
                }
            }
            agree(self.holds(word), other.holds(word))
        })
    }

    fn conjuncts<'a>(&'a self, out: &mut Vec<&'a Guard>) {
        match self {
            Guard::And(a, b) => {
                a.conjuncts(out);
                b.conjuncts(out);
            }
            other => out.push(other),
        }
    }

    /// The conjuncts, of any arm, that every arm implies: what the arms
    /// share in meaning however each spells it. `common` sees only a
    /// conjunct the arms spell alike, and a simplifier is free to drop one
    /// an arm already implies (`¬m ∧ ¬(b ∧ m)` is `¬m`).
    #[must_use]
    pub fn implied(arms: &[Guard]) -> Guard {
        let mut candidates: Vec<&Guard> = Vec::new();
        for arm in arms {
            arm.conjuncts(&mut candidates);
        }
        let mut kept: Vec<Guard> = Vec::new();
        for candidate in candidates {
            if !kept.contains(candidate) && arms.iter().all(|arm| arm.implies(candidate)) {
                kept.push(candidate.clone());
            }
        }
        kept.into_iter().fold(Guard::Always, Guard::and)
    }

    #[must_use]
    pub fn common(arms: &[Guard]) -> Guard {
        let Some((first, rest)) = arms.split_first() else {
            return Guard::Always;
        };
        let mut shared: Vec<&Guard> = Vec::new();
        first.conjuncts(&mut shared);
        for arm in rest {
            let mut theirs: Vec<&Guard> = Vec::new();
            arm.conjuncts(&mut theirs);
            shared.retain(|c| theirs.iter().any(|t| t == c));
        }
        shared.into_iter().cloned().fold(Guard::Always, Guard::and)
    }

    #[must_use]
    pub fn simplified(self) -> Guard {
        let bits = self.referenced_bits();
        if bits.is_empty() {
            return self;
        }
        assert!(bits.len() <= 20, "a condition over {} facts", bits.len());
        let every = (0..1u64 << bits.len()).all(|assignment| {
            let mut word = 0u64;
            for (i, bit) in bits.iter().enumerate() {
                if assignment & (1 << i) != 0 {
                    word |= 1 << bit;
                }
            }
            self.holds(word)
        });
        if every { Guard::Always } else { self }
    }
}

#[cfg(test)]
mod tests {
    use super::Guard;

    #[test]
    fn a_conjunct_already_held_is_not_spelled_again() {
        let (a, b) = (!Guard::Fact(0), !Guard::Fact(1));
        let both = Guard::and(a.clone(), b.clone());
        let again = Guard::and(Guard::and(both.clone(), a.clone()), b.clone());
        assert_eq!(again, both);
        assert_eq!(Guard::and(a.clone(), both.clone()), both);
        assert_eq!(Guard::and(both.clone(), both.clone()), both);
        let fresh = Guard::and(both.clone(), Guard::Fact(2));
        assert!(matches!(fresh, Guard::And(..)));
        assert!(fresh.equivalent(&Guard::and(Guard::Fact(2), both)));
    }
}
