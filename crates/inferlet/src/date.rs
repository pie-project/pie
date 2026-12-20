//! The calendar date of a moment, for a template that writes today's.

/// The UTC year, month and day `unix` seconds fall on.
#[must_use]
pub fn ymd(unix: u64) -> (i64, u32, u32) {
    // Days counted from 0000-03-01, so a leap day ends its year.
    let days = (unix / 86_400) as i64 + 719_468;
    let era = days / 146_097;
    let of_era = days % 146_097;
    let year = (of_era - of_era / 1_460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let day = (of_year - (153 * month + 2) / 5 + 1) as u32;
    let month = if month < 10 { month + 3 } else { month - 9 } as u32;
    (era * 400 + year + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_falls_on_its_day() {
        assert_eq!(ymd(0), (1970, 1, 1));
        assert_eq!(ymd(86_399), (1970, 1, 1));
        assert_eq!(ymd(951_782_400), (2000, 2, 29));
        assert_eq!(ymd(951_868_800), (2000, 3, 1));
        assert_eq!(ymd(1_735_689_599), (2024, 12, 31));
        assert_eq!(ymd(1_797_292_800), (2026, 12, 15));
    }
}
