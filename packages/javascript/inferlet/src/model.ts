// Accessors for the single bound model.
//
// The engine serves exactly one model, so these are module-level functions
// over `pie:inferlet/model` — there is no model handle to load or pass
// around.

import * as _forward from 'pie:inferlet/forward@0.7.0';
import * as _model from 'pie:inferlet/model@0.7.0';
import type { LaneDecl, SwitchDecl } from 'pie:inferlet/model@0.7.0';

// The tokenizer surface lives in the sibling `tokenizer` module and is
// re-exported here, so `model.encode`/`model.decode` read off `model` the way
// they do in the Rust `inferlet` crate.
export { decode, encode, role, specialTokens, splitRegex, tokenBytes, tokensWithPrefix, vocabs } from './tokenizer.js';

/** Name of the bound model. */
export function name(): string {
  return _model.name();
}

/** A value of a model's meta: plain JSON. */
export type Meta = { [key: string]: unknown };

/** What the bound model publishes of itself to its guests: its program's
 *  `model(..., meta = ...)`, parsed; `{}` where it states none. */
export function meta(): Meta {
  try {
    const stated: unknown = JSON.parse(_model.meta());
    return stated !== null && typeof stated === 'object' && !Array.isArray(stated) ? (stated as Meta) : {};
  } catch {
    return {};
  }
}

function at(stated: unknown, ...path: string[]): unknown {
  return path.reduce<unknown>(
    (v, key) => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Meta)[key] : undefined),
    stated,
  );
}

function int(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isInteger(v) ? v : undefined;
}

function float(v: unknown): number | undefined {
  return typeof v === 'number' ? v : undefined;
}

/** What a guest needs to seed a block drafter's draft pass. */
export interface BlockDrafter {
  rows: number;
  maskToken: number;
  proposalsFrom: number;
}

/** The bound model's block drafter (its meta's `draft.block`), where it
 *  states one and its deployment serves it (its `reading` switch reads a
 *  `draft`). */
export function draftBlock(): BlockDrafter | undefined {
  if (!switchDecl('reading')?.values.includes('draft')) return undefined;
  const block = at(meta(), 'draft', 'block');
  const rows = int(at(block, 'rows'));
  const maskToken = int(at(block, 'mask_token'));
  const proposalsFrom = int(at(block, 'proposals_from'));
  if (!rows || maskToken === undefined || proposalsFrom === undefined) return undefined;
  return { rows, maskToken, proposalsFrom };
}

/** Tokens the model's draft head chains in one pass (its meta's
 *  `draft.depth`); 0 with no head. */
export function draftDepth(): number {
  return int(at(meta(), 'draft', 'depth')) ?? 0;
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

// -- lanes and what a model publishes -----------------------------------------

/** The adapters served beside the model, by the names `adapter` takes. */
export function adapters(): string[] {
  return _model.adapters();
}

/**
 * Compute every working set made from here on, and every pass binding none, with the
 * served adapter `name`; with none, by the model alone. Throws where none of the name
 * is served.
 */
export function adapter(name?: string): void {
  _forward.adapter(name);
}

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

/** The latent space a denoiser works in (its meta's `latent`); `undefined` without one. */
export function latent(): LatentSpace | undefined {
  const stated = at(meta(), 'latent');
  const channels = int(at(stated, 'channels'));
  const spatialCompression = int(at(stated, 'spatial_compression'));
  const temporalCompression = int(at(stated, 'temporal_compression'));
  const firstFrames = int(at(stated, 'first_frames'));
  if (channels === undefined || spatialCompression === undefined
    || temporalCompression === undefined || firstFrames === undefined) return undefined;
  return { channels, spatialCompression, temporalCompression, firstFrames };
}

/** The schedule the denoiser was trained under (its meta's `schedule`);
 *  `undefined` when nothing states one. */
export function schedule(): ScheduleFact | undefined {
  const stated = at(meta(), 'schedule');
  const word = at(stated, 'kind');
  const kind = typeof word === 'string' && ['flow', 'epsilon', 'v'].includes(word)
    ? (word as ScheduleKind)
    : undefined;
  const shift = float(at(stated, 'shift'));
  const trainSteps = int(at(stated, 'train_steps'));
  if (kind === undefined || shift === undefined || trainSteps === undefined) return undefined;
  const pinned = at(stated, 'pinned_sigmas');
  const pinnedSigmas = Array.isArray(pinned)
    ? Float32Array.from(pinned.filter((x): x is number => typeof x === 'number'))
    : new Float32Array();
  const shifts = at(stated, 'stream_shifts');
  const streamShifts = shifts !== null && typeof shifts === 'object' && !Array.isArray(shifts)
    ? Object.entries(shifts as Meta).map(([lane, shift]) => ({ lane, shift: float(shift) ?? 0 }))
    : [];
  return { kind, shift, trainSteps, boundary: float(at(stated, 'boundary')), pinnedSigmas, streamShifts };
}

/** The most rows one pass may bind, across all its lanes. */
export function maxPassRows(): number {
  return _model.maxPassRows();
}

/** The voxel clips one fire binds; 0 for no bound. */
export function maxPassClips(): number {
  return _model.maxPassClips();
}

/** The voxel rows one pass of lanes of these `[name, value]` switches binds, across all its clips; 0 for a lane that reads none. */
export function maxPassVoxels(switches: Array<[string, string]>): number {
  return _model.maxPassVoxels(switches);
}

export type {
  InputAxis,
  InputDecl,
  LaneDecl,
  OutputDecl,
  RowCount,
  SwitchDecl,
} from 'pie:inferlet/model@0.7.0';
