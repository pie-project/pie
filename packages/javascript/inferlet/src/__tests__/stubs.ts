// Stub WIT bindings for unit-testing the inferlet library's hand-written layer outside a
// jco build.
//
// `pie:inferlet/*` specifiers only resolve to real host functions inside a
// component, so vitest aliases them here (see vitest.config.ts). These stubs
// stand in for the imports the hand-written layer actually uses, and no more.
// What proves the library matches the real world is `npm run build`: tsc
// resolves every specifier through the generated bindings.

import { Blob } from './mocks/blob.js';

// ── pie:inferlet/model ──────────────────────────────────────────────────────

export const modelStub = {
  name: () => 'mock-model',
  meta: (): string => '{}',
  outputVocabSize: () => 151936,
  kvPageSize: () => 16,
  frameSize: () => 1,
  channelCapacity: () => 8,
  rsStateSize: () => 4096n,
  runAheadWindow: () => 4,
  adapters: (): string[] => ['terse'],
  switches: (): Array<{ name: string; values: string[] }> => [{ name: 'mode', values: ['encode', 'denoise'] }],
  lane: (switches: Array<[string, string]>) => ({
    inputs: switches.some(([k, v]) => k === 'mode' && v === 'denoise')
      ? [{ name: 'self_cond_ids', axis: 'row', width: 4, dtype: 'i32' }]
      : [],
    state: true,
    embeds: true,
    outputs: [{ name: 'logits', axis: 'row', width: 151936, dtype: 'f32', layers: 0, maxRows: 256, readout: true, planes: new Uint32Array() }],
  }),
};

// ── pie:inferlet/tokenizer ──────────────────────────────────────────────────

// Byte-identity codec: keeps assertions readable while still exercising the
// Uint32Array marshalling.
export const tokenizers = ['tokenizer', 'tokenizer_2'];
/** Ids `tokenId` answers past `<eos>`'s, for a test to set. */
export const tokenIds: Record<string, number> = {};
export const tokenizerStub = {
  list: () => tokenizers,
  // The codec with one added token, `<eos>`.
  get: (name: string) => {
    if (!tokenizers.includes(name)) return undefined;
    const encodeMarked = (run: { mark: 'control' | 'data'; text: string }[]) =>
      Uint32Array.from(
        run.flatMap(({ mark, text }) =>
          (mark === 'control' ? text.split('<eos>') : [text]).flatMap((part, i) => [
            ...(i ? [256] : []),
            ...[...part].map((c) => c.charCodeAt(0)),
          ]),
        ),
      );
    const decode = (tokens: Uint32Array) =>
      Array.from(tokens, (t) => (t === 256 ? '<eos>' : String.fromCharCode(t))).join('');
    return {
      encode: (text: string) => encodeMarked([{ mark: 'control', text }]),
      encodeMarked,
      decode,
      tokenId: (literal: string) => (literal === '<eos>' ? 256 : tokenIds[literal]),
      tokenBytes: (tokens: Uint32Array) =>
        Array.from(tokens, (t) => new TextEncoder().encode(decode(Uint32Array.of(t)))),
      tokensWithPrefix: (prefix: Uint8Array) => Uint32Array.from(prefix),
      specialTokens: () => [{ id: 256, bytes: new TextEncoder().encode('<eos>') }],
      vocabSize: () => 257,
      role: (role: string) => (role === 'eos' ? 256 : undefined),
    };
  },
  encode: (text: string) =>
    Uint32Array.from([...text].map((c) => c.charCodeAt(0))),
  decode: (tokens: Uint32Array) =>
    String.fromCharCode(...Array.from(tokens)),
  vocabs: () => [
    { id: 0, bytes: new Uint8Array([97]) },
    { id: 1, bytes: new Uint8Array([98]) },
  ],
  splitRegex: () => '\\w+',
  specialTokens: () => [{ id: 2, bytes: new Uint8Array([60, 62]) }],
  role: (name: string): number | undefined => (name === 'pad' ? 2 : undefined),
  tokenBytes: (tokens: Uint32Array) => Array.from(tokens, (t) => new Uint8Array([t])),
  tokensWithPrefix: (prefix: Uint8Array) => Uint32Array.from(prefix),
};

// ── pie:inferlet/session ────────────────────────────────────────────────────

export const sessionSpy = {
  sent: [] as string[],
  sentFiles: [] as Uint8Array[],
  toReceive: [] as (string | undefined)[],
  filesToReceive: [] as (Uint8Array | undefined)[],
  reset() {
    this.sent = [];
    this.sentFiles = [];
    this.toReceive = [];
    this.filesToReceive = [];
  },
};

export const sessionStub = {
  send: (message: string) => {
    sessionSpy.sent.push(message);
  },
  receive: async () => sessionSpy.toReceive.shift(),
  receiveBlocking: () => sessionSpy.toReceive.shift(),
  sendFile: (blob: Blob) => {
    sessionSpy.sentFiles.push(blob.data);
  },
  receiveFileBlocking: () => {
    const data = sessionSpy.filesToReceive.shift();
    return data && new Blob(data);
  },
};

// ── pie:inferlet/system ─────────────────────────────────────────────────────

export const systemStub = {
  sharedBlocking: (name: string) => {
    if (name.includes('/')) throw new Error("a name is one file's, not a path");
    return name === 'words' ? new Blob(new Uint8Array([1, 2])) : undefined;
  },
};

// ── the forward-pass surface ────────────────────────────────────────────────
//
// Enough for `eta/bridge.ts` to import and for its host-side plumbing to be
// exercised without a device: a channel remembers what was put and hands it
// back on `takeBlocking`; a pass keeps the container bytes it was given.

export class ChannelStub {
  static created: ChannelStub[] = [];
  cells: Uint8Array[] = [];
  constructor(
    public shape: Uint32Array,
    public dtype: string,
    public capacity: number,
  ) {
    ChannelStub.created.push(this);
  }
  put(value: Uint8Array) {
    this.cells.push(new Uint8Array(value));
  }
  set(value: Uint8Array) {
    if (!this.cells.length) throw Object.assign(new Error('set on an empty channel'), { payload: 'set on an empty channel' });
    this.cells[0] = new Uint8Array(value);
  }
  takeBlocking(): Uint8Array {
    const v = this.cells.shift();
    if (!v) throw Object.assign(new Error('take on an empty channel (stub)'), { payload: 'take on an empty channel (stub)' });
    return v;
  }
  readBlocking(): Uint8Array {
    if (!this.cells.length) throw Object.assign(new Error('read on an empty channel (stub)'), { payload: 'read on an empty channel (stub)' });
    return this.cells[0];
  }
}

export class PipelineStub {
  closed = false;
  close() {
    this.closed = true;
  }
  retract(_fires: number) {}
}

export class WorkingSetStub {
  reserve() {}
  folded() {
    return 0;
  }
  fork() {
    return new WorkingSetStub();
  }
  share() {}
  asked: unknown[] = [];
  hold(_on: unknown, prefix: unknown[]) {
    this.asked = prefix;
    return 7;
  }
}

export class ForwardPassStub {
  static submitted: [unknown, unknown[]][] = [];
  embedded: unknown[] | null = null;
  stateArgs: [unknown[], Record<string, unknown>] | null = null;
  checkpointSlots: number[] | null = null;
  programBytes: Uint8Array | null = null;
  programChannels: unknown[] | null = null;
  spans: unknown[] | null = null;
  embed(tokens: unknown, indptr: unknown) {
    this.embedded = [tokens, indptr];
  }
  readout() {}
  state(lanes: unknown[], geom: Record<string, unknown>) {
    this.stateArgs = [[...lanes], geom];
  }
  checkpoints(slots: Uint32Array) {
    this.checkpointSlots = Array.from(slots);
  }
  finalStated = 0;
  finalRefusal: string | undefined;
  finalRows() {
    if (this.finalRefusal) throw Object.assign(new Error(this.finalRefusal), { payload: this.finalRefusal });
    this.finalStated += 1;
  }
  media(lane: number, spans: unknown[]) {
    this.mediaLane = lane;
    this.spans = [...spans];
  }
  mediaLane = -1;
  heardClip: unknown[] = [];
  heard(...stated: unknown[]) {
    this.heardClip = stated;
  }
  switches: [number, string, string][] = [];
  switch(lane: number, name: string, value: string) {
    this.switches.push([lane, name, value]);
  }
  program(bytes: Uint8Array, channels: unknown[]) {
    this.programBytes = new Uint8Array(bytes);
    this.programChannels = [...channels];
  }
}

export const forwardStub = {
  ForwardPass: ForwardPassStub,
  submit: (on: unknown, slots: unknown[]) => {
    ForwardPassStub.submitted.push([on, [...slots]]);
  },
  park: () => {},
  adapter: (name?: string) => {
    if (name !== undefined && !modelStub.adapters().includes(name)) throw new Error(`no adapter \`${name}\` is served`);
  },
};

// ── pie:inferlet/grammar, media ─────────────────────────────────────────────
//
// Enough for the wrappers to import and marshal; a grammar "matches"
// everything and terminates after 3 tokens.

const witErr = (payload: string) => Object.assign(new Error(payload), { payload });

export class GrammarStub {
  constructor(readonly source: string) {}
  static fromJsonSchema(schema: string) {
    if (schema === 'bad') throw witErr('not a schema');
    return new GrammarStub(schema);
  }
  static json() {
    return new GrammarStub('json');
  }
  static fromRegex(p: string) {
    return new GrammarStub(p);
  }
  static fromEbnf(e: string) {
    return new GrammarStub(e);
  }
  toString() {
    return this.source;
  }
}

export class MatcherStub {
  accepted: number[] = [];
  constructor(readonly grammar: GrammarStub, readonly stopTokens: Uint32Array) {}
  acceptTokens(ids: Uint32Array) {
    if (Array.from(ids).includes(999)) throw witErr('token 999 is not allowed');
    this.accepted.push(...ids);
  }
  mask() {
    return Uint32Array.from([0b101]);
  }
  isTerminated() {
    return this.accepted.length >= 3;
  }
  reset() {
    this.accepted = [];
  }
  fork() {
    const m = new MatcherStub(this.grammar, this.stopTokens);
    m.accepted = [...this.accepted];
    return m;
  }
  rollback(n: number) {
    this.accepted.length -= n;
  }
  rollbackCapacity() {
    return this.accepted.length;
  }
}

export const grammarStub = { Grammar: GrammarStub, Matcher: MatcherStub };

class ImageStub {
  static decode(b: { data: Uint8Array }) {
    if (b.data.length === 0) throw witErr('empty audio');
    return new ImageStub();
  }
  static fromFrames(frames: unknown) {
    if (frames == null) throw witErr('no frames');
    return new ImageStub();
  }
  digest() {
    return new Uint8Array([1, 2]);
  }
  tokenCount() {
    return 3;
  }
  positionSpan() {
    return 1;
  }
  grid() {
    return { t: 1, h: 2, w: 3 };
  }
}

class AudioStub {
  static decode(b: { data: Uint8Array }) {
    if (b.data.length === 0) throw witErr('empty audio');
    return new AudioStub();
  }
  digest() {
    return new Uint8Array([1, 2]);
  }
  mels() {
    return 128;
  }
  frames() {
    return 3;
  }
  seconds() {
    return 0.03;
  }
}

export const mediaStub = { Image: ImageStub, Audio: AudioStub };
