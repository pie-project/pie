// The files a driver ships in the folder beside its module (`mine.wasm`,
// `mine.share/`) — wraps pie:inferlet/system WIT interface.

import * as _system from 'pie:inferlet/system@0.7.0';

/** The file `name` this program ships beside its module, read when asked;
 *  `undefined` where it ships none of that name. `name` is one file's name,
 *  not a path. Throws for a file that is there and is not read (a link out of
 *  the folder, more than 64 MiB, a failed read).
 *
 *  Synchronous, as `session.receive` is. */
export function shared(name: string): Uint8Array | undefined {
    return _system.sharedBlocking(name)?.bytes();
}
