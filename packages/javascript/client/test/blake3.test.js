import { test } from 'node:test';
import assert from 'node:assert/strict';
import { blake3Hex } from '../src/blake3.js';

// BLAKE3's own test vectors: n bytes counting up to 250 and over again.
test('blake3Hex is BLAKE3', () => {
    for (const [n, hash] of [
        [0, 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262'],
        [1, '2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213'],
        [1024, '42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7'],
        [1025, 'd00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444'],
        [3073, '7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3'],
        [102400, 'bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085'],
    ]) {
        assert.equal(blake3Hex(new Uint8Array(n).map((_, i) => i % 251)), hash, `${n} bytes`);
    }
});
