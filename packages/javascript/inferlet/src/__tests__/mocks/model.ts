// Alias target for 'pie:inferlet/model' under vitest. See ../stubs.ts.
export * from '../stubs.js';
import { modelStub } from '../stubs.js';
export const {
  name,
  outputVocabSize, kvPageSize, frameSize, channelCapacity,
  rsStateSize, adapters,
  runAheadWindow, lane,
} = modelStub;
// Read through, so a test may state the model's meta and switches.
export const meta = () => modelStub.meta();
export const switches = () => modelStub.switches();
