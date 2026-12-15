// world pie:inferlet/inferlet@0.3.0
export type * as PieInferletChannel030 from './interfaces/pie-inferlet-channel.js'; // import pie:inferlet/channel@0.3.0
export type * as PieInferletChat030 from './interfaces/pie-inferlet-chat.js'; // import pie:inferlet/chat@0.3.0
export type * as PieInferletForward030 from './interfaces/pie-inferlet-forward.js'; // import pie:inferlet/forward@0.3.0
export type * as PieInferletFrames030 from './interfaces/pie-inferlet-frames.js'; // import pie:inferlet/frames@0.3.0
export type * as PieInferletGrammar030 from './interfaces/pie-inferlet-grammar.js'; // import pie:inferlet/grammar@0.3.0
export type * as PieInferletMedia030 from './interfaces/pie-inferlet-media.js'; // import pie:inferlet/media@0.3.0
export type * as PieInferletModel030 from './interfaces/pie-inferlet-model.js'; // import pie:inferlet/model@0.3.0
export type * as PieInferletPipeline030 from './interfaces/pie-inferlet-pipeline.js'; // import pie:inferlet/pipeline@0.3.0
export type * as PieInferletReasoning030 from './interfaces/pie-inferlet-reasoning.js'; // import pie:inferlet/reasoning@0.3.0
export type * as PieInferletSession030 from './interfaces/pie-inferlet-session.js'; // import pie:inferlet/session@0.3.0
export type * as PieInferletSystem030 from './interfaces/pie-inferlet-system.js'; // import pie:inferlet/system@0.3.0
export type * as PieInferletTokenizer030 from './interfaces/pie-inferlet-tokenizer.js'; // import pie:inferlet/tokenizer@0.3.0
export type * as PieInferletTools030 from './interfaces/pie-inferlet-tools.js'; // import pie:inferlet/tools@0.3.0
export type * as PieInferletTypes030 from './interfaces/pie-inferlet-types.js'; // import pie:inferlet/types@0.3.0
export type * as PieInferletWorkingSet030 from './interfaces/pie-inferlet-working-set.js'; // import pie:inferlet/working-set@0.3.0
export * as run from './interfaces/pie-inferlet-run.js'; // export pie:inferlet/run@0.3.0
/** Permanently stop this instance and dispose guest-owned host resources. */
export const _util: { stop(): void; whenIdle(): Promise<void>;  /** Test whether a value is a declared WIT result error from this instance. */
isComponentError(value: unknown): value is Error & { readonly payload: unknown }; };
