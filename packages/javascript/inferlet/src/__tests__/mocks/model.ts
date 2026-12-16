// Alias target for 'pie:inferlet/model' under vitest. See ../stubs.ts.
export * from '../stubs.js';
import { modelStub } from '../stubs.js';
export const {
  name, architecture,
  outputVocabSize, kvPageSize, frameSize, channelCapacity,
  rsStateSize,
  runAheadWindow, draftDepth, switches, lane,
} = modelStub;
// Read through, so a test may state the model's facts.
export const facts = () => modelStub.facts();
