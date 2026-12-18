#[derive(Clone, Copy, Debug)]
pub(crate) struct MemberFacts {
    pub(crate) custom_mask: bool,
    pub(crate) multi_token: bool,
    pub(crate) geometry_class: eta_ir::registry::GeometryClass,
    pub(crate) arrival: usize,
}

pub(crate) fn member_order(members: &[MemberFacts]) -> Vec<usize> {
    let mut member_order: Vec<usize> = (0..members.len()).collect();
    member_order.sort_by_key(|&index| {
        let member = &members[index];
        (
            member.geometry_class,
            member.custom_mask,
            !member.multi_token,
            member.arrival,
        )
    });
    member_order
}
