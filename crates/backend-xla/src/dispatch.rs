//! Every `Dispatch*` trait, answered by an entry of `crate::lower::stablehlo`.

mod attn;
mod collective;
mod custom;
mod elemwise;
mod gather;
mod linear;
mod rs;
mod sampling;
mod ssm;
