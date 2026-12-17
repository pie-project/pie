// Chat formats: the prompt a release's template writes, by the format's name.
//
// A model's chat format is named as `drivers/README.md` names it,
// `<driver>/<format>` (`chatml/qwen3`); a bare format names the one driver
// that has it. The formats are the drivers' own
// (`drivers/compat/src/formats` in the Pie repository), written out as data
// in the Python package's `formats.json`, which `npm run formats` copies
// beside this module before a build or a test; a test there checks that
// table against them.
//
//   const fmt = chat.Format.named(input.format);
//   const prompt = fmt.prompt('You are terse.', 'Count from one.');
//   const stops = new Set(fmt.stopTokens());
//
// A raw completion prompt is `[...fmt.prefix(), ...model.encode(text)]`.

import table from './formats.json' with { type: 'json' };
import * as tokenizer from './tokenizer.js';
import { control, data, type Piece } from './tokenizer.js';

type Mark = 'control' | 'data';
type Slot =
  | { slot: 'system' | 'user'; mark: Mark; trim: 'none' | 'start' | 'end' | 'both' }
  | { slot: 'today' | 'yesterday'; mark: Mark; date: string };
type TablePiece = { control: string } | { data: string } | Slot;
type Written = { runs: TablePiece[][] } | { refused: string };
interface Row {
  bos: { literal: string } | { role: string } | null;
  stops: string[];
  optional_stops: string[];
  prompts: Record<'system' | 'user', Record<'default' | 'thinking' | 'no_thinking', Written>>;
}

const FORMATS = (table as { formats: Record<string, Row> }).formats;

/** Every chat format, `<driver>/<format>`. */
export const NAMES: readonly string[] = Object.keys(FORMATS).sort();

/** The full name `name` stands for: itself, or the one full name a bare format
 *  has. Throws for a name no format has, or a bare one two drivers share,
 *  listing the names it might be. */
export function resolve(name: string): string {
  if (Object.hasOwn(FORMATS, name)) return name;
  const bare = NAMES.filter((full) => full.slice(full.indexOf('/') + 1) === name);
  if (bare.length === 1) return bare[0];
  if (bare.length === 0) {
    throw new Error(`no chat format is named \`${name}\`; the formats are ${NAMES.join(', ')}`);
  }
  throw new Error(`\`${name}\` is a format of more than one driver: name one of ${bare.join(', ')}`);
}

function only(): tokenizer.Tokenizer {
  const names = tokenizer.names();
  if (names.length !== 1) {
    throw new Error(`a chat format reads one tokenizer, and the model has ${names.length}`);
  }
  return tokenizer.get(names[0])!;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** `day` (UTC) as `pattern` writes it: `%d`, `%b`, `%m`, `%Y`. */
function dated(pattern: string, day: Date): string {
  const two = (n: number) => String(n).padStart(2, '0');
  return pattern
    .replace('%d', two(day.getUTCDate()))
    .replace('%b', MONTHS[day.getUTCMonth()])
    .replace('%m', two(day.getUTCMonth() + 1))
    .replace('%Y', String(day.getUTCFullYear()).padStart(4, '0'));
}

/** `text` as the template trims a message's. */
function trimmed(text: string, how: string): string {
  switch (how) {
    case 'start':
      return text.trimStart();
    case 'end':
      return text.trimEnd();
    case 'both':
      return text.trim();
    default:
      return text;
  }
}

/** A chat format: what a release's template writes, by name. */
export class Format {
  readonly name: string;
  private readonly row: Row;
  private stops?: number[];

  private constructor(name: string) {
    this.name = resolve(name);
    this.row = FORMATS[this.name];
  }

  /** The format `name` names (see {@link resolve}). */
  static named(name: string): Format {
    return new Format(name);
  }

  /** The format an inferlet's input names; none is refused with the names. */
  static asked(name: string | undefined | null): Format {
    if (name == null) {
      throw new Error(`name the model's chat format (\`format\`), one of ${NAMES.join(', ')}`);
    }
    return new Format(name);
  }

  /** What a raw completion prompt opens on: the model's `<bos>` where the
   *  template writes one, else nothing. */
  prefix(): number[] {
    const bos = this.row.bos;
    if (bos === null) return [];
    const got = 'role' in bos ? tokenizer.role(bos.role) : only().tokenId(bos.literal);
    return got === undefined ? [] : [got];
  }

  /** The model's tokens that end its turn. Throws for one the model's
   *  tokenizer has no token for: the format is not the model's. */
  stopTokens(): number[] {
    if (this.stops === undefined) {
      const tok = only();
      const stops = this.row.stops.map((literal) => {
        const got = tok.tokenId(literal);
        if (got === undefined) {
          throw new Error(
            `the model has no token \`${literal}\`, which \`${this.name}\` ends a turn on: it ` +
              "is not this model's format",
          );
        }
        return got;
      });
      for (const literal of this.row.optional_stops) {
        const got = tok.tokenId(literal);
        if (got !== undefined) stops.push(got);
      }
      this.stops = stops;
    }
    return [...this.stops];
  }

  /** Whether `token` ends the model's turn. */
  isStop(token: number): boolean {
    return this.stopTokens().includes(token);
  }

  /** A system message (`undefined` for none) and a user's, then the cue:
   *  thinking as `thinking` asks, the model's default where it is
   *  `undefined`. Throws for what the template refuses. */
  prompt(system: string | undefined, user: string, thinking?: boolean): number[] {
    const said = system === undefined ? 'user' : 'system';
    const asked = thinking === undefined ? 'default' : thinking ? 'thinking' : 'no_thinking';
    const written = this.row.prompts[said][asked];
    if ('refused' in written) throw new Error(`\`${this.name}\`: ${written.refused}`);
    const now = new Date();
    const texts = { system: system ?? '', user };
    const tok = only();
    const tokens: number[] = [];
    for (const run of written.runs) {
      const pieces: Piece[] = run.map((piece) => {
        if ('control' in piece) return control(piece.control);
        if ('data' in piece) return data(piece.data);
        let text: string;
        if ('date' in piece) {
          const day = new Date(now.getTime() - (piece.slot === 'yesterday' ? 86_400_000 : 0));
          text = dated(piece.date, day);
        } else {
          text = trimmed(texts[piece.slot], piece.trim);
        }
        return piece.mark === 'control' ? control(text) : data(text);
      });
      tokens.push(...tok.encodeMarked(pieces));
    }
    return tokens.length ? tokens : [0];
  }
}
