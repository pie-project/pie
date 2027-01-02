/**
 * @module blake3
 * BLAKE3 of bytes at hand. Frames of video pass through it both ways on a
 * page's main thread, where `@noble/hashes` takes longer than the model does.
 */

const IV = Uint32Array.of(0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19);
const [BLOCK, CHUNK] = [64, 1024];
const [CHUNK_START, CHUNK_END, PARENT, ROOT] = [1, 2, 4, 8];

/** The message word each half of each quarter round adds: seven rounds of the permutation. */
const ORDER = (() => {
    const permuted = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    const order = new Uint8Array(7 * 16);
    let row = permuted.map((_, i) => i);
    for (let round = 0; round < 7; round++) {
        order.set(row, round * 16);
        row = permuted.map((i) => row[i]);
    }
    return order;
})();

/** Writes the chaining value of the block `m[at..at + 16]` after `cv` to `out`, which may be `cv`. */
function compress(cv, m, at, counter, length, flags, out) {
    let a0 = cv[0] | 0, a1 = cv[1] | 0, a2 = cv[2] | 0, a3 = cv[3] | 0;
    let b0 = cv[4] | 0, b1 = cv[5] | 0, b2 = cv[6] | 0, b3 = cv[7] | 0;
    let c0 = IV[0] | 0, c1 = IV[1] | 0, c2 = IV[2] | 0, c3 = IV[3] | 0;
    let d0 = counter | 0, d1 = (counter / 0x100000000) | 0, d2 = length | 0, d3 = flags | 0;
    for (let r = 0; r < 112; r += 16) {
        // columns
        a0 = (a0 + b0 + m[at + ORDER[r]]) | 0; d0 ^= a0; d0 = (d0 >>> 16) | (d0 << 16); c0 = (c0 + d0) | 0; b0 ^= c0; b0 = (b0 >>> 12) | (b0 << 20);
        a0 = (a0 + b0 + m[at + ORDER[r + 1]]) | 0; d0 ^= a0; d0 = (d0 >>> 8) | (d0 << 24); c0 = (c0 + d0) | 0; b0 ^= c0; b0 = (b0 >>> 7) | (b0 << 25);
        a1 = (a1 + b1 + m[at + ORDER[r + 2]]) | 0; d1 ^= a1; d1 = (d1 >>> 16) | (d1 << 16); c1 = (c1 + d1) | 0; b1 ^= c1; b1 = (b1 >>> 12) | (b1 << 20);
        a1 = (a1 + b1 + m[at + ORDER[r + 3]]) | 0; d1 ^= a1; d1 = (d1 >>> 8) | (d1 << 24); c1 = (c1 + d1) | 0; b1 ^= c1; b1 = (b1 >>> 7) | (b1 << 25);
        a2 = (a2 + b2 + m[at + ORDER[r + 4]]) | 0; d2 ^= a2; d2 = (d2 >>> 16) | (d2 << 16); c2 = (c2 + d2) | 0; b2 ^= c2; b2 = (b2 >>> 12) | (b2 << 20);
        a2 = (a2 + b2 + m[at + ORDER[r + 5]]) | 0; d2 ^= a2; d2 = (d2 >>> 8) | (d2 << 24); c2 = (c2 + d2) | 0; b2 ^= c2; b2 = (b2 >>> 7) | (b2 << 25);
        a3 = (a3 + b3 + m[at + ORDER[r + 6]]) | 0; d3 ^= a3; d3 = (d3 >>> 16) | (d3 << 16); c3 = (c3 + d3) | 0; b3 ^= c3; b3 = (b3 >>> 12) | (b3 << 20);
        a3 = (a3 + b3 + m[at + ORDER[r + 7]]) | 0; d3 ^= a3; d3 = (d3 >>> 8) | (d3 << 24); c3 = (c3 + d3) | 0; b3 ^= c3; b3 = (b3 >>> 7) | (b3 << 25);
        // diagonals
        a0 = (a0 + b1 + m[at + ORDER[r + 8]]) | 0; d3 ^= a0; d3 = (d3 >>> 16) | (d3 << 16); c2 = (c2 + d3) | 0; b1 ^= c2; b1 = (b1 >>> 12) | (b1 << 20);
        a0 = (a0 + b1 + m[at + ORDER[r + 9]]) | 0; d3 ^= a0; d3 = (d3 >>> 8) | (d3 << 24); c2 = (c2 + d3) | 0; b1 ^= c2; b1 = (b1 >>> 7) | (b1 << 25);
        a1 = (a1 + b2 + m[at + ORDER[r + 10]]) | 0; d0 ^= a1; d0 = (d0 >>> 16) | (d0 << 16); c3 = (c3 + d0) | 0; b2 ^= c3; b2 = (b2 >>> 12) | (b2 << 20);
        a1 = (a1 + b2 + m[at + ORDER[r + 11]]) | 0; d0 ^= a1; d0 = (d0 >>> 8) | (d0 << 24); c3 = (c3 + d0) | 0; b2 ^= c3; b2 = (b2 >>> 7) | (b2 << 25);
        a2 = (a2 + b3 + m[at + ORDER[r + 12]]) | 0; d1 ^= a2; d1 = (d1 >>> 16) | (d1 << 16); c0 = (c0 + d1) | 0; b3 ^= c0; b3 = (b3 >>> 12) | (b3 << 20);
        a2 = (a2 + b3 + m[at + ORDER[r + 13]]) | 0; d1 ^= a2; d1 = (d1 >>> 8) | (d1 << 24); c0 = (c0 + d1) | 0; b3 ^= c0; b3 = (b3 >>> 7) | (b3 << 25);
        a3 = (a3 + b0 + m[at + ORDER[r + 14]]) | 0; d2 ^= a3; d2 = (d2 >>> 16) | (d2 << 16); c1 = (c1 + d2) | 0; b0 ^= c1; b0 = (b0 >>> 12) | (b0 << 20);
        a3 = (a3 + b0 + m[at + ORDER[r + 15]]) | 0; d2 ^= a3; d2 = (d2 >>> 8) | (d2 << 24); c1 = (c1 + d2) | 0; b0 ^= c1; b0 = (b0 >>> 7) | (b0 << 25);
    }
    out[0] = a0 ^ c0; out[1] = a1 ^ c1; out[2] = a2 ^ c2; out[3] = a3 ^ c3;
    out[4] = b0 ^ d0; out[5] = b1 ^ d1; out[6] = b2 ^ d2; out[7] = b3 ^ d3;
}

/**
 * The BLAKE3 hash of `bytes`, in hex.
 * @param {Uint8Array} bytes
 * @returns {string}
 */
export function blake3Hex(bytes) {
    // Whole blocks of little-endian words, the last padded with zeros.
    const padded = new Uint8Array(Math.max(Math.ceil(bytes.length / BLOCK), 1) * BLOCK);
    padded.set(bytes);
    const words = new Int32Array(padded.buffer);
    if (new Uint8Array(Uint32Array.of(1).buffer)[0] !== 1) {
        const view = new DataView(padded.buffer);
        for (let i = 0; i < words.length; i++) words[i] = view.getInt32(4 * i, true);
    }
    const chunks = Math.max(Math.ceil(bytes.length / CHUNK), 1);
    // The chaining values of whole subtrees, the widest first.
    const stack = new Int32Array(8 * 56);
    const cv = new Int32Array(8);
    let depth = 0;
    for (let chunk = 0; chunk < chunks; chunk++) {
        cv.set(IV);
        const end = Math.min((chunk + 1) * CHUNK, bytes.length);
        const last = Math.max(Math.ceil((end - chunk * CHUNK) / BLOCK), 1) - 1;
        for (let block = 0; block <= last; block++) {
            const from = chunk * CHUNK + block * BLOCK;
            let flags = block === 0 ? CHUNK_START : 0;
            if (block === last) flags |= CHUNK_END | (chunks === 1 ? ROOT : 0);
            compress(cv, words, from / 4, chunk, Math.min(BLOCK, end - from), flags, cv);
        }
        stack.set(cv, 8 * depth++);
        // Two subtrees of a size make one; what is left at the end joins from the right.
        const more = chunk + 1 < chunks;
        for (let whole = chunk + 1; depth > 1 && (!more || whole % 2 === 0); whole /= 2) {
            depth--;
            cv.set(IV);
            compress(cv, stack, 8 * (depth - 1), 0, BLOCK, PARENT | (!more && depth === 1 ? ROOT : 0), cv);
            stack.set(cv, 8 * (depth - 1));
        }
    }
    let hex = '';
    for (const word of stack.subarray(0, 8)) {
        for (let shift = 0; shift < 32; shift += 8) hex += ((word >>> shift) & 255).toString(16).padStart(2, '0');
    }
    return hex;
}
