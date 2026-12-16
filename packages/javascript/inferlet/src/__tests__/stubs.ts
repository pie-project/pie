// Stub WIT bindings for unit-testing the inferlet library's hand-written layer outside a
// jco build.
//
// `pie:inferlet/*` specifiers only resolve to real host functions inside a
// component, so vitest aliases them here (see vitest.config.ts). These stubs
// stand in for the imports the hand-written layer actually uses, and no more.
// What proves the library matches the real world is `npm run build`: tsc
// resolves every specifier through the generated bindings.

// ── pie:inferlet/model ──────────────────────────────────────────────────────

export const modelStub = {
  name: () => 'mock-model',
  architecture: () => 'qwen3_5',
  outputVocabSize: () => 151936,
  kvPageSize: () => 16,
  frameSize: () => 1,
  channelCapacity: () => 8,
  rsStateSize: () => 4096n,
  runAheadWindow: () => 4,
  facts: (): Array<{ name: string; value: unknown }> => [],
  draftDepth: () => 0,
  switches: () => [{ name: 'mode', values: ['encode', 'denoise'] }],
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
  sendFile: (data: Uint8Array) => {
    sessionSpy.sentFiles.push(data);
  },
  receiveFile: async () => sessionSpy.filesToReceive.shift(),
  receiveFileBlocking: () => sessionSpy.filesToReceive.shift(),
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
};

// ── pie:inferlet/chat and pie:inferlet/reasoning ────────────────────────────
//
// jco lowers a WIT variant to `{ tag, val }`, and both decoders switch on
// `tag` -- so the stub has to keep that shape exactly.

export interface Variant {
  tag: string;
  val?: unknown;
}

class ScriptedDecoder {
  static script: Variant[] = [];
  fed: number[][] = [];
  resets = 0;
  #queue: Variant[];

  constructor(script: Variant[]) {
    this.#queue = [...script];
  }

  feed(tokens: Uint32Array): Variant {
    this.fed.push(Array.from(tokens));
    const next = this.#queue.shift();
    // WIT declares `feed: func(...) -> result<event, error>`, which jco lowers
    // to "returns an event or throws". There is no empty return, so a test
    // that runs off the end of its script is a test bug, not an idle event.
    if (next === undefined) {
      throw new Error('decoder stub: script exhausted');
    }
    return next;
  }

  reset(): void {
    this.resets += 1;
  }
}

export const chatScript: { events: Variant[]; last?: ScriptedDecoder } = {
  events: [],
};

export const chatStub = {
  prefix: () => Uint32Array.from([0]),
  system: (m: string) => Uint32Array.from([1, ...[...m].map((c) => c.charCodeAt(0))]),
  firstUser: (m: string) => Uint32Array.from([2, ...[...m].map((c) => c.charCodeAt(0))]),
  user: (m: string) => Uint32Array.from([3, ...[...m].map((c) => c.charCodeAt(0))]),
  open: (s: string | undefined, tools: string[], effort?: string) =>
    Uint32Array.from([1, ...[...(s ?? '')].map((c) => c.charCodeAt(0)), tools.length, effort ? 1 : 0]),
  assistant: (m: string) => Uint32Array.from([5, ...[...m].map((c) => c.charCodeAt(0))]),
  cue: () => Uint32Array.from([6]),
  seal: () => Uint32Array.from([7]),
  stopTokens: () => Uint32Array.from([8, 9]),
  Decoder: class extends ScriptedDecoder {
    constructor() {
      super(chatScript.events);
      chatScript.last = this;
    }
  },
};

export const reasoningScript: { events: Variant[]; last?: ScriptedDecoder } = {
  events: [],
};

export const reasoningStub = {
  Decoder: class extends ScriptedDecoder {
    constructor() {
      super(reasoningScript.events);
      reasoningScript.last = this;
    }
  },
};


// ── pie:inferlet/grammar, tools, media ──────────────────────────────────────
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

export const toolsStub = {
  answers: (results: Array<[string, string]>) =>
    Uint32Array.from([11, ...results.map(([n, v]) => n.length + v.length)]),
  assistantCalls: (_m: string, calls: unknown[], current: boolean) =>
    Uint32Array.from([12, calls.length, current ? 1 : 0]),
  format: (tools: string[]) => (tools.length ? new GrammarStub('tools') : undefined),
  Decoder: class {
    n = 0;
    feed() {
      this.n += 1;
      if (this.n === 1) return { tag: 'start' };
      return { tag: 'call', val: { name: 'lookup', argumentsJson: '{"q": 1}' } };
    }
    reset() {
      this.n = 0;
    }
  },
};

class ImageStub {
  static fromBytes(data: Uint8Array) {
    if (data.length === 0) throw witErr('empty image');
    return new ImageStub();
  }
  tokens() {
    return Uint32Array.from([5, 6, 7]);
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
  prefixTokens() {
    return Uint32Array.from([5]);
  }
  suffixTokens() {
    return Uint32Array.from([7]);
  }
}

export const mediaStub = { Image: ImageStub, Audio: ImageStub, Video: ImageStub };
