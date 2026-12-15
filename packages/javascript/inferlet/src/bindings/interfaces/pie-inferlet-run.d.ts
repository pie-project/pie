/** @module Interface pie:inferlet/run@0.3.0 **/
/**
 * @throws {globalThis.Error & { payload: Error }} The error of the result, as the `payload` of the thrown error.
 */
export function run(input: string): string;
export type Error = import('./pie-inferlet-types.js').Error;
