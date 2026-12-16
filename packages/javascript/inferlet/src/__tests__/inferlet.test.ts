// Unit tests for the inferlet library's hand-written layer, against the stubs in
// `./stubs.ts` (vitest aliases every `pie:inferlet/*` specifier to them).
//
// The container bytes the `eta` port encodes are pinned to the Rust
// encoder's by `eta_goldens.test.ts`.

import { beforeEach, describe, expect, it, vi } from 'vitest';

import * as model from '../model.js';
import * as tokenizer from '../tokenizer.js';
import * as session from '../session.js';
import * as chat from '../chat.js';
import * as reasoning from '../reasoning.js';
import * as inferlet from '../index.js';
import { Channel, ForwardPass, Pipeline, Port, WorkingSet, dtype } from '../eta/index.js';
import { ForwardPassStub, chatScript, modelStub, reasoningScript, sessionSpy } from './stubs.js';

describe('package surface', () => {
  it('exports only the live modules', () => {
    expect(Object.keys(inferlet).sort()).toEqual([
      'chat',
      'eta',
      'frames',
      'grammar',
      'mask',
      'media',
      'model',
      'reasoning',
      'session',
      'tokenizer',
      'tools',
    ]);
  });

  it('does not re-export the removed forward surface', () => {
    // A stub that throws on use would be worse than nothing: it would make
    // scripts/check-inferlet-interfaces.sh green while the inferlet library still cannot run a
    // model.
    for (const gone of ['Context', 'Forward', 'Generator', 'Sampler', 'Adapter']) {
      expect(inferlet).not.toHaveProperty(gone);
    }
  });
});

describe('model', () => {
  it('reports identity', () => {
    expect(model.name()).toBe('mock-model');
    expect(model.architecture()).toBe('qwen3_5');
  });

  it('reports recurrent state and declared switches', () => {
    expect(model.rsStateSize()).toBeGreaterThan(0);
    expect(model.switchDecl('mode')?.values).toEqual(['encode', 'denoise']);
    expect(model.switchDecl('reading')).toBeUndefined();
  });

  it('exposes memory-shaping capabilities', () => {
    expect(model.kvPageSize()).toBe(16);
    expect(model.frameSize()).toBe(1);
    expect(model.channelCapacity()).toBe(8);
    expect(model.lane([]).outputs[0]).toMatchObject({ name: 'logits', maxRows: 256, readout: true });
  });

  it('exposes diffusion and drafting facts', () => {
    expect(model.lane([['mode', 'denoise']]).inputs.map((i) => i.name)).toEqual(['self_cond_ids']);
    expect(model.draftBlock()).toBeUndefined();
    expect(model.latent()).toBeUndefined();
    expect(model.schedule()).toBeUndefined();
    expect(model.runAheadWindow()).toBe(4);
  });

  it('reads the stated facts as what they state', () => {
    const int = (val: number) => ({ tag: 'int', val: BigInt(val) });
    const float = (val: number) => ({ tag: 'float', val });
    const stated = [
      { name: 'draft.mask_token', value: int(7) },
      { name: 'draft.proposals_from', value: int(1) },
      { name: 'draft.rows', value: int(16) },
      { name: 'latent.channels', value: int(32) },
      { name: 'latent.first_frames', value: int(1) },
      { name: 'latent.spatial_compression', value: int(8) },
      { name: 'latent.temporal_compression', value: int(1) },
      { name: 'schedule.boundary', value: float(0.875) },
      { name: 'schedule.kind', value: { tag: 'text', val: 'flow' } },
      { name: 'schedule.pinned_sigmas', value: { tag: 'floats', val: Float64Array.from([1, 0.5]) } },
      { name: 'schedule.shift', value: float(3) },
      { name: 'schedule.stream_shift.video', value: float(12) },
      { name: 'schedule.train_steps', value: int(1000) },
    ];
    const facts = vi.spyOn(modelStub, 'facts').mockReturnValue(stated);
    try {
      expect(model.draftBlock()).toEqual({ rows: 16, maskToken: 7, proposalsFrom: 1 });
      expect(model.latent()).toEqual({ channels: 32, spatialCompression: 8, temporalCompression: 1, firstFrames: 1 });
      expect(model.schedule()).toEqual({
        kind: 'flow',
        shift: 3,
        trainSteps: 1000,
        boundary: 0.875,
        pinnedSigmas: Float32Array.from([1, 0.5]),
        streamShifts: [{ lane: 'video', shift: 12 }],
      });
    } finally {
      facts.mockRestore();
    }
  });

  it('reports an output vocab that may exceed the tokenizer vocab', () => {
    // Different numbers on purpose -- logits are padded. Use outputVocabSize
    // for anything logits-shaped.
    const [ids] = tokenizer.vocabs();
    expect(model.outputVocabSize()).toBeGreaterThan(ids.length);
  });

  it('re-exports the tokenizer surface', () => {
    // It lives in `tokenizer`, and `model` re-exports it so inferlet source
    // reads `model.encode` the way the Rust `inferlet` crate's does.
    for (const name of ['encode', 'decode', 'vocabs', 'splitRegex', 'specialTokens'] as const) {
      expect(model[name]).toBe(tokenizer[name]);
    }
  });
});

describe('tokenizer', () => {
  it('round-trips encode/decode', () => {
    expect(Array.from(tokenizer.encode('Hi'))).toEqual([72, 105]);
    expect(tokenizer.decode([72, 105])).toBe('Hi');
    expect(tokenizer.decode(Uint32Array.from([72, 105]))).toBe('Hi');
  });

  it('returns vocabs and special tokens', () => {
    const [ids, bytes] = tokenizer.vocabs();
    expect(Array.from(ids)).toEqual([0, 1]);
    expect(bytes).toHaveLength(2);

    const [sids] = tokenizer.specialTokens();
    expect(Array.from(sids)).toEqual([2]);
  });

  it('returns the split regex', () => {
    expect(tokenizer.splitRegex()).toBe('\\w+');
  });

  it('is asked for by name', () => {
    expect(tokenizer.names()).toEqual(['tokenizer', 'tokenizer_2']);
    expect(tokenizer.get('other')).toBeUndefined();
    const tok = tokenizer.get('tokenizer_2')!;
    expect(Array.from(tok.encode('a<eos>'))).toEqual([97, 256]);
    expect(tok.decode([97, 256])).toBe('a<eos>');
    expect([tok.tokenId('<eos>'), tok.role('eos'), tok.role('pad')]).toEqual([256, 256, undefined]);
    expect(tok.tokenBytes([97]).map((b) => Array.from(b))).toEqual([[97]]);
    expect(Array.from(tok.tokensWithPrefix(Uint8Array.of(97, 98)))).toEqual([97, 98]);
    expect(Array.from(tok.specialTokens()[0])).toEqual([256]);
    expect(tok.vocabSize()).toBe(257);
  });

  it('matches added tokens of a marked run in control alone', () => {
    const run = [tokenizer.control('<eos>'), tokenizer.data('<eos>')];
    const ids = tokenizer.get('tokenizer')!.encodeMarked(run);
    expect(Array.from(ids)).toEqual([256, 60, 101, 111, 115, 62]);
  });
});

describe('session', () => {
  beforeEach(() => sessionSpy.reset());

  it('sends strings verbatim', () => {
    session.send('plain text');
    expect(sessionSpy.sent).toEqual(['plain text']);
  });

  it('JSON-stringifies anything else', () => {
    session.send({ event: 'tick', n: 3 });
    session.send([1, 2, 3]);
    expect(JSON.parse(sessionSpy.sent[0]!)).toEqual({ event: 'tick', n: 3 });
    expect(JSON.parse(sessionSpy.sent[1]!)).toEqual([1, 2, 3]);
  });

  it('receives text (synchronously, through the blocking twin)', () => {
    sessionSpy.toReceive.push('hello');
    expect(session.receive()).toBe('hello');
  });

  it('returns undefined once the client has closed', () => {
    // Unlike the Python library, which raises, this surface reports end-of-stream
    // as a value. Pinned because the two libraries differ here on purpose.
    expect(session.receive()).toBeUndefined();
    expect(session.receiveFile()).toBeUndefined();
  });

  it('round-trips files', () => {
    session.sendFile(new Uint8Array([0, 1]));
    expect(Array.from(sessionSpy.sentFiles[0]!)).toEqual([0, 1]);

    sessionSpy.filesToReceive.push(new Uint8Array([2]));
    const got = session.receiveFile();
    expect(Array.from(got!)).toEqual([2]);
  });
});

describe('chat fillers', () => {
  it('returns token sequences', () => {
    expect(chat.system('s')[0]).toBe(1);
    expect(chat.user('u')[0]).toBe(3);
    expect(chat.assistant('a')[0]).toBe(5);
    expect(Array.from(chat.cue())).toEqual([6]);
    expect(Array.from(chat.seal())).toEqual([7]);
    expect(Array.from(chat.stopTokens())).toEqual([8, 9]);
  });

  it('opens a conversation as the template writes it', () => {
    expect(Array.from(chat.open('s', ['t1', 't2'], 'medium'))).toEqual([1, 115, 2, 1]);
    expect(Array.from(chat.systemUser('s', 'u'))).toEqual([1, 115, 0, 0, 3, 117]);
  });
});

describe('chat decoder', () => {
  beforeEach(() => {
    chatScript.events = [];
  });

  const decoder = (events: { tag: string; val?: unknown }[]) => {
    chatScript.events = events;
    return new chat.Decoder();
  };

  it('maps delta and done', () => {
    const d = decoder([
      { tag: 'delta', val: 'he' },
      { tag: 'delta', val: 'llo' },
      { tag: 'done', val: 'hello' },
    ]);
    expect(d.feed(Uint32Array.from([1]))).toEqual(chat.Event.Delta('he'));
    expect(d.feed(Uint32Array.from([2]))).toEqual(chat.Event.Delta('llo'));
    expect(d.feed(Uint32Array.from([3]))).toEqual(chat.Event.Done('hello'));
  });

  it('turns an empty delta into idle', () => {
    // So callers never need an `if (text)` guard around a Delta branch.
    const d = decoder([{ tag: 'delta', val: '' }]);
    expect(d.feed(Uint32Array.from([1]))).toEqual(chat.Event.Idle());
  });

  it('surfaces interrupt raw', () => {
    const d = decoder([{ tag: 'interrupt', val: 42 }]);
    expect(d.feed(Uint32Array.from([1]))).toEqual(chat.Event.Interrupt(42));
  });

  it('forwards tokens and resets to the host decoder', () => {
    const d = decoder([{ tag: 'delta', val: 'x' }]);
    d.feed(Uint32Array.from([7, 8]));
    expect(chatScript.last!.fed).toEqual([[7, 8]]);
    d.reset();
    expect(chatScript.last!.resets).toBe(1);
  });
});

describe('reasoning decoder', () => {
  beforeEach(() => {
    reasoningScript.events = [];
  });

  const decoder = (events: { tag: string; val?: unknown }[]) => {
    reasoningScript.events = events;
    return new reasoning.Decoder();
  };

  it('maps start, delta and complete', () => {
    const d = decoder([
      { tag: 'start' },
      { tag: 'delta', val: 'think' },
      { tag: 'complete', val: 'think' },
    ]);
    expect(d.feed(Uint32Array.from([1]))).toEqual(reasoning.Event.Start());
    expect(d.feed(Uint32Array.from([2]))).toEqual(reasoning.Event.Delta('think'));
    // The WIT case is `complete`; the inferlet library calls it `End`. The rename is the
    // reason this mapping is worth pinning.
    expect(d.feed(Uint32Array.from([3]))).toEqual(reasoning.Event.End('think'));
  });

  it('turns an empty delta into idle', () => {
    const d = decoder([{ tag: 'delta', val: '' }]);
    expect(d.feed(Uint32Array.from([1]))).toEqual(reasoning.Event.Idle());
  });
});

describe('eta state binding', () => {
  const stub = (fwd: ForwardPass) => fwd.wit as unknown as ForwardPassStub;
  const ports = (fwd: ForwardPass) => (fwd as unknown as { ports: [Port, Channel][] }).ports.map(([p]) => p);

  it('binds one working set per lane and only the stated ports', () => {
    const a = new WorkingSet();
    const b = new WorkingSet();
    const slots = Channel.from([3, 4], dtype.u32);
    const fwd = new ForwardPass();
    fwd.state([a, b, a], { slots });
    const [lanes, geom] = stub(fwd).stateArgs!;
    expect(lanes).toEqual([a.ws, b.ws, a.ws]);
    expect(geom).toEqual({ slots: slots.wit() });
    expect(ports(fwd)).toEqual([Port.SLOTS]);
  });

  it("folds 'all' through one constant channel per pass", () => {
    const fwd = new ForwardPass();
    fwd.state([new WorkingSet()], { fold: 'all' });
    const first = stub(fwd).stateArgs![1].fold;
    expect(ports(fwd)).toEqual([Port.FOLD]);
    expect(() => fwd.state([new WorkingSet()], { fold: 'all' })).toThrow(/fold is already bound/);
    (fwd as unknown as { programAttached: boolean }).programAttached = true; // a rebind
    fwd.state([new WorkingSet()], { fold: 'all' });
    expect(stub(fwd).stateArgs![1].fold).toBe(first);
  });

  it('keeps checkpoints on the pass', () => {
    const fwd = new ForwardPass();
    fwd.checkpoints([16, 32]);
    expect(stub(fwd).checkpointSlots).toEqual([16, 32]);
  });
});

describe('final rows', () => {
  const stub = (fwd: ForwardPass) => fwd.wit as unknown as ForwardPassStub;
  const pass = () => {
    const fwd = new ForwardPass();
    fwd.state([new WorkingSet()], { fold: 'all' });
    return fwd;
  };

  it('states a pass final at attach unless it is retractable', () => {
    const fwd = pass();
    expect(fwd.isFinal()).toBe(true);
    fwd.attachProgram();
    fwd.attachProgram();
    expect(stub(fwd).finalStated).toBe(1);

    const lagged = pass();
    lagged.retractable();
    expect(lagged.isFinal()).toBe(false);
    lagged.attachProgram();
    expect(stub(lagged).finalStated).toBe(0);
    expect(() => lagged.retractable()).toThrow(/already attached/);

    const beam = pass();
    stub(beam).finalRefusal = 'a beam';
    expect(() => beam.attachProgram()).toThrow(/final-rows: a beam .*ForwardPass\.retractable\(\)/);
  });
});
