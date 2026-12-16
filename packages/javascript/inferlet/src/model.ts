// Accessors for the single bound model.
//
// The engine serves exactly one model, so these are module-level functions
// over `pie:inferlet/model` — there is no model handle to load or pass
// around.

import * as _model from 'pie:inferlet/model@0.3.0';
import type { Fact, FactValue, LaneDecl, SwitchDecl } from 'pie:inferlet/model@0.3.0';

// The tokenizer surface lives in the sibling `tokenizer` module and is
// re-exported here, so `model.encode`/`model.decode` read off `model` the way
// they do in the Rust `inferlet` crate.
export { decode, encode, role, specialTokens, splitRegex, tokenBytes, tokensWithPrefix, vocabs } from './tokenizer.js';

/** Name of the bound model. */
export function name(): string {
  return _model.name();
}

/** Model architecture identifier (e.g. "gemma4", "qwen3_6"). */
export function architecture(): string {
  return _model.architecture();
}

/** What a guest needs to seed a block drafter's draft pass. */
export interface BlockDrafter {
  rows: number;
  maskToken: number;
  proposalsFrom: number;
}

/** The bound model's block drafter (its `draft.*` facts), if it carries one. */
export function draftBlock(): BlockDrafter | undefined {
  const stated = facts();
  const rows = int(stated, 'draft.rows');
  const maskToken = int(stated, 'draft.mask_token');
  const proposalsFrom = int(stated, 'draft.proposals_from');
  if (!rows || maskToken === undefined || proposalsFrom === undefined) return undefined;
  return { rows, maskToken, proposalsFrom };
}

/** Tokens the model's draft head chains in one pass; 0 with no head. */
export function draftDepth(): number {
  return _model.draftDepth();
}

/** Fires one lane may have submitted and not yet taken. */
export function runAheadWindow(): number {
  return _model.runAheadWindow();
}

/** Logits/output dimension. May exceed the tokenizer's vocabulary size. */
export function outputVocabSize(): number {
  return _model.outputVocabSize();
}

/** Tokens per KV page for the bound model/engine. */
export function kvPageSize(): number {
  return _model.kvPageSize();
}

/** Waves per frame (k). A `submit` takes exactly this many ordered slots. */
export function frameSize(): number {
  return _model.frameSize();
}

/**
 * Host-reader channel capacity, in cells, that sustains the engine's
 * run-ahead. Read it per run — unlike `frameSize` it is not promised static.
 */
export function channelCapacity(): number {
  return _model.channelCapacity();
}

/** Bytes in one folded recurrent-state object. 0 for pure attention. */
export function rsStateSize(): number {
  return Number(_model.rsStateSize());
}

// -- generative facts ---------------------------------------------------------

/** Every switch the bound model declares; each value list's first is its default. */
export function switches(): SwitchDecl[] {
  return _model.switches();
}

/** The switch `name` the model declares, if any. */
export function switchDecl(name: string): SwitchDecl | undefined {
  return _model.switches().find((d) => d.name === name);
}

/** The lane of these `[name, value]` switches; unset ones take their defaults. */
export function lane(switches: Array<[string, string]>): LaneDecl {
  return _model.lane(switches);
}

/** Every fact the bound model states by name, in name order: what its
 *  program states (`model(..., facts = ...)`) and the block drafter the
 *  engine seeds (`draft.*`). */
export function facts(): Fact[] {
  return _model.facts();
}

/** The value of the fact `name` the bound model states, if it states one. */
export function fact(name: string): FactValue | undefined {
  return find(facts(), name);
}

function find(stated: Fact[], name: string): FactValue | undefined {
  return stated.find((f) => f.name === name)?.value;
}

function int(stated: Fact[], name: string): number | undefined {
  const v = find(stated, name);
  return v?.tag === 'int' ? Number(v.val) : undefined;
}

function float(stated: Fact[], name: string): number | undefined {
  const v = find(stated, name);
  if (v?.tag === 'float') return v.val;
  return v?.tag === 'int' ? Number(v.val) : undefined;
}

/** The VAE's `[t, h, w, channels]` latent; latent frame 0 covers
 *  `firstFrames` pixel frames, each later one `temporalCompression`. */
export interface LatentSpace {
  channels: number;
  spatialCompression: number;
  temporalCompression: number;
  firstFrames: number;
}

/** The prediction target a schedule's velocity is. */
export type ScheduleKind = 'flow' | 'epsilon' | 'v';

/** The shift one stream's sigma grid is built at. */
export interface StreamShift {
  lane: string;
  shift: number;
}

/** The noise schedule the denoiser was trained under. */
export interface ScheduleFact {
  kind: ScheduleKind;
  shift: number;
  trainSteps: number;
  boundary?: number;
  pinnedSigmas: Float32Array;
  streamShifts: StreamShift[];
}

/** The latent space a denoiser works in (its `latent.*` facts); `undefined` without one. */
export function latent(): LatentSpace | undefined {
  const stated = facts();
  const channels = int(stated, 'latent.channels');
  const spatialCompression = int(stated, 'latent.spatial_compression');
  const temporalCompression = int(stated, 'latent.temporal_compression');
  const firstFrames = int(stated, 'latent.first_frames');
  if (channels === undefined || spatialCompression === undefined
    || temporalCompression === undefined || firstFrames === undefined) return undefined;
  return { channels, spatialCompression, temporalCompression, firstFrames };
}

const STREAM = 'schedule.stream_shift.';

/** The schedule the denoiser was trained under (its `schedule.*` facts);
 *  `undefined` when nothing states one. */
export function schedule(): ScheduleFact | undefined {
  const stated = facts();
  const word = find(stated, 'schedule.kind');
  const kind = word?.tag === 'text' && ['flow', 'epsilon', 'v'].includes(word.val)
    ? (word.val as ScheduleKind)
    : undefined;
  const shift = float(stated, 'schedule.shift');
  const trainSteps = int(stated, 'schedule.train_steps');
  if (kind === undefined || shift === undefined || trainSteps === undefined) return undefined;
  const pinned = find(stated, 'schedule.pinned_sigmas');
  const pinnedSigmas = pinned?.tag === 'floats'
    ? Float32Array.from(pinned.val)
    : pinned?.tag === 'ints' ? Float32Array.from(pinned.val, Number) : new Float32Array();
  const streamShifts = stated
    .filter((f) => f.name.startsWith(STREAM))
    .map((f) => ({ lane: f.name.slice(STREAM.length), shift: float(stated, f.name) ?? 0 }));
  return { kind, shift, trainSteps, boundary: float(stated, 'schedule.boundary'), pinnedSigmas, streamShifts };
}

/** The most rows one pass may bind, across all its lanes. */
export function maxPassRows(): number {
  return _model.maxPassRows();
}

export type {
  Fact,
  FactValue,
  InputAxis,
  InputDecl,
  LaneDecl,
  OutputDecl,
  RowCount,
  SwitchDecl,
} from 'pie:inferlet/model@0.3.0';
