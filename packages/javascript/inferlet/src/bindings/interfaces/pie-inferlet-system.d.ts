/** @module Interface pie:inferlet/system@0.7.0 **/
/**
 * Returns a unique identifier for the running instance
 */
export function instanceId(): string;
/**
 * Declare that this program may be re-run from the beginning by the
 * runtime, discarding everything it has produced so far.
 * 
 * The runtime reclaims KV pages from a live process only by destroying
 * its working set. Without this declaration the only honest outcome is
 * to fail the request loud, because re-running an inferlet that has
 * already written a file, sent a request or streamed output to a client
 * would duplicate those effects. A program that declares itself
 * restartable asserts that a full re-run is equivalent to its first
 * run, and in exchange the runtime restarts it instead of failing it.
 * 
 * The restarted run keeps the caller's reply channel and the program's
 * position in the FCFS admission clock, so a restart is never a
 * demotion and cannot repeat indefinitely: an aging process eventually
 * becomes the queue head, and the head is never chosen as a victim.
 */
export function declareRestartable(): void;
/**
 * `shared` for a guest that cannot lower an `async func` (see
 * `channel.take-blocking`): the guest's task blocks until it is read.
 *
 * @throws {Error} To return the error of the result, throw it, or an `Error` that has it as its `payload`.
 */
export function sharedBlocking(name: string): Blob | undefined;
export type Error = import('./pie-inferlet-types.js').Error;
export type Blob = import('./pie-inferlet-blob.js').Blob;
