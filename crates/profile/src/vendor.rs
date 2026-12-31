//! GPU vendors, as a `vendor` fact spells them.

/// Every vendor a `vendor` fact may name, for its [`crate::Domain::Enum`].
pub const NAMES: &[&str] = &[
    "nvidia",
    "amd",
    "intel",
    "apple",
    "qualcomm",
    "imagination",
    "other",
];

/// The vendor a PCI vendor id stands for.
#[must_use]
pub fn of_pci(id: u32) -> &'static str {
    match id {
        0x10DE => "nvidia",
        0x1002 | 0x1022 => "amd",
        0x8086 => "intel",
        0x106B => "apple",
        0x5143 => "qualcomm",
        0x1010 => "imagination",
        _ => "other",
    }
}

/// A device a measurement states it was taken on (`<api> <vendor>:<device>
/// driver <version>`), its driver's version cut to the branch where its
/// vendor's states a patch: NVIDIA's, `<major>.<branch>.<patch>` as text or
/// packed in 10, 8 and 14 bits. `None` where it states none: such a device is
/// itself alone.
#[must_use]
pub fn driver_branch(on: &str) -> Option<String> {
    let (device, driver) = on.split_once(" driver ")?;
    let (vendor, _) = device.rsplit(' ').next()?.split_once(':')?;
    if of_pci(u32::from_str_radix(vendor, 16).ok()?) != "nvidia" {
        return None;
    }
    let (major, branch) = if let Some(packed) = driver.strip_prefix("0x") {
        let packed = u32::from_str_radix(packed, 16).ok()?;
        (packed >> 22, (packed >> 14) & 0xff)
    } else {
        let parts: Vec<u32> = (driver.strip_prefix("NVIDIA ")?.split('.'))
            .map(|part| part.parse().ok())
            .collect::<Option<_>>()?;
        let [major, branch, _patch] = parts[..] else {
            return None;
        };
        (major, branch)
    };
    Some(format!("{device} driver {major}.{branch}"))
}

#[cfg(test)]
mod tests {
    use super::driver_branch;

    #[test]
    fn a_driver_s_branch_is_its_version_without_the_patch() {
        let of = |on: &str| driver_branch(on);
        let web = "wgpu Vulkan 10de:2c31 driver NVIDIA 595.112";
        assert_eq!(of(&format!("{web}.07")), of(&format!("{web}.13")));
        assert!(of(&format!("{web}.07")).is_some());
        assert_ne!(
            of(&format!("{web}.07")),
            of("wgpu Vulkan 10de:2c31 driver NVIDIA 595.113.07")
        );
        assert_ne!(
            of(&format!("{web}.07")),
            of("wgpu Vulkan 10de:2c32 driver NVIDIA 595.112.07")
        );
        // 595.112.07, 595.112.13 and 595.113.07, packed.
        let packed = |v: &str| of(&format!("vulkan 10de:2c31 driver {v}"));
        assert_eq!(packed("0x94dc01c0"), packed("0x94dc0340"));
        assert!(packed("0x94dc01c0").is_some());
        assert_ne!(packed("0x94dc01c0"), packed("0x94dc41c0"));
        for whole in [
            "vulkan 5143:44050a31 driver 0x8034a013",
            "wgpu Vulkan 10de:2e03 driver NVIDIA 617.21",
            "NVIDIA L40S sm_89 cuda driver 13020",
        ] {
            assert_eq!(of(whole), None, "{whole}");
        }
    }
}
