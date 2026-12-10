use super::*;

pub fn all_reduce(buf: &Value) -> Value {
    let r = buf.rec();
    let buf_out = r.fresh(buf.ty().clone());
    r.push(
        Collective::AllReduce {
            buf: buf.id(),
            buf_out: buf_out.id(),
            comm: poem_ir::CommId::DEFAULT_TP,
        },
        &[buf],
    );
    buf_out
}

pub fn all_gather(x: &Value, world: u32) -> Value {
    let r = x.rec();
    let y = r.fresh(tensor(x.rows(), x.width() * u64::from(world), x.dtype()));
    r.push(
        Collective::AllGather {
            x: x.id(),
            y: y.id(),
            comm: poem_ir::CommId::DEFAULT_TP,
        },
        &[x],
    );
    y
}

pub fn reduce_scatter(x: &Value, world: u32) -> Value {
    let world = u64::from(world);
    assert!(
        x.width().is_multiple_of(world),
        "a width of {} does not scatter {world} ways",
        x.width(),
    );
    let r = x.rec();
    let y = r.fresh(tensor(x.rows(), x.width() / world, x.dtype()));
    r.push(
        Collective::ReduceScatter {
            x: x.id(),
            y: y.id(),
            comm: poem_ir::CommId::DEFAULT_TP,
        },
        &[x],
    );
    y
}

pub fn send(x: &Value, comm: poem_ir::CommId, dst_stage: u32, tag: u32) {
    let r = x.rec();
    r.push(
        Collective::Send {
            x: x.id(),
            comm,
            dst_stage,
            tag,
        },
        &[x],
    );
}

pub fn recv(
    r: &crate::Recorder,
    ty: poem_ir::Ty,
    comm: poem_ir::CommId,
    src_stage: u32,
    tag: u32,
) -> Value {
    let y = r.fresh(ty);
    r.push(
        Collective::Recv {
            comm,
            src_stage,
            tag,
            y: y.id(),
        },
        &[],
    );
    y
}
