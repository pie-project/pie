/** @module Interface pie:inferlet/channel@0.3.0 **/
export type Error = import('./pie-inferlet-types.js').Error;
export type Shape = import('./pie-inferlet-types.js').Shape;
export type Dtype = import('./pie-inferlet-types.js').Dtype;
export type Data = import('./pie-inferlet-types.js').Data;

/**
* A GPU-resident bounded queue of cells with full/empty bits. Guest-
* constructed and first-class: the SAME handle is bound into a forward pass
* (by dense declaration index, via `forward-pass.program`) and used for host
* `put`/`set`/`take`/`read`. `Channel::from(v)` in the DSL is constructor +
* `put(v)`.
* 
* The shape/dtype/capacity must match the container's declaration for the
* index the handle is bound at — `forward-pass.program` validates this.
* Direction comes from the container (`host-role`): a host-writer channel
* takes `put`; a host-reader channel yields `take`/`read`. Before binding,
* `put` stages freely (a seed or an early Writer cell); staged puts
* coalesce into the next submit. A poisoned channel surfaces an
* `error` instead of hanging (the `?` in `out.take().get::<T>().await?`).
*/
export class Channel {
  constructor(shape: Shape, dtype: Dtype, capacity: number)
  /**
  * Hand a value to the device. On a `seeded` channel before the first
  * fire this is the seed; on a host-writer channel it is the next
  * staged cell (empty -> fill; full -> back-pressure). `bool` payloads
  * are dtype-native (1 byte per bool); the wire packs to bits.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  put(value: Data): void;
  /**
  * Atomically replace the committed front cell without changing queue
  * occupancy. This is a fused take+put: it never exposes an empty slot,
  * never enqueues, and leaves any later put queued for the next fire
  * untouched. Errors when the channel is empty, poisoned/closed, or
  * its front is currently claimed by an in-flight fire.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  set(value: Data): void;
  /**
  * `take` for a guest whose toolchain cannot lower an `async func`
  * (componentize-js / StarlingMonkey today: "imported functions can
  * only be synchronous pending component-model-level async
  * support"). Same contract and same host path as `take`, but the
  * guest's task BLOCKS in the call instead of yielding — nothing else
  * in that instance runs while it waits, which is exactly what a
  * single-pipeline decode loop wants and what a guest juggling two
  * pipelines from one task must not use.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  takeBlocking(): Data;
  /**
  * `read` for the same guests; see `take-blocking`.
  *
  * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
  */
  readBlocking(): Data;
}
