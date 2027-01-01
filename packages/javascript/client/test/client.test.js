import assert from 'node:assert/strict';
import test from 'node:test';

import msgpack from 'msgpack-lite';
import { blake3 } from '@noble/hashes/blake3.js';
import { bytesToHex } from '@noble/hashes/utils.js';

import { PieClient, Process } from '../src/index.js';

test('client package import and construction work', () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    assert.equal(client.serverUri, 'ws://127.0.0.1:8080/_pie/ws');
});

test('pending requests are rejected and cleared', async () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    const pending = new Promise((resolve, reject) => {
        client.pendingRequests.set(1, { resolve, reject });
    });

    client._rejectPendingRequests(new Error('WebSocket connection closed.'));

    await assert.rejects(pending, /WebSocket connection closed/);
    assert.equal(client.pendingRequests.size, 0);
});

test('close without an open websocket rejects pending requests', async () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    const pending = new Promise((resolve, reject) => {
        client.pendingRequests.set(1, { resolve, reject });
    });

    await client.close();

    await assert.rejects(pending, /WebSocket connection closed/);
    assert.equal(client.pendingRequests.size, 0);
});

test('run leaves an input with no handle in it as it came', async () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    const sent = [];
    client.launchProcess = async (...args) => sent.push(args);
    await client.run('p@1', [1, 2]);
    await client.run('p@1', 'hi');
    await client.run('p@1', null);
    await client.run('p@1', { a: 1 });
    assert.deepEqual(sent.map(([, input]) => input), [[1, 2], 'hi', null, { a: 1 }]);
});

test('run moves a handle in, and a handle yet to exist only back', async () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    const sent = [];
    client.launchProcess = async (...args) => sent.push(args);
    client._handleOp = async () => ({ ok: true });
    const ws = await client.workingSet();
    const out = await client.frames();
    await client.run('p@1', { ws, out, n: 1 });
    const [, input, , , moved] = sent[0];
    assert.deepEqual(input, { n: 1, ws: { $handle: 'ws' } });
    assert.deepEqual(Object.keys(moved.handles), ['ws']);
    assert.deepEqual(Object.keys(moved.returns), ['ws', 'out']);
});

class Queue {
    constructor() { this.values = []; this.waiting = []; }
    put(value) { const w = this.waiting.shift(); if (w) w(value); else this.values.push(value); }
    get() { return this.values.length ? Promise.resolve(this.values.shift()) : new Promise((r) => this.waiting.push(r)); }
}

class FakeSocket {
    static OPEN = 1;
    constructor() {
        this.readyState = FakeSocket.OPEN;
        setTimeout(() => this.onopen());
    }
    close() {}
}

async function withProcesses(ids) {
    const client = new PieClient('ws://127.0.0.1:8080', { WebSocket: FakeSocket });
    await client.connect();
    const processes = ids.map((id) => {
        client.processEventQueues.set(id, new Queue());
        return new Process(client, id);
    });
    return { client, processes };
}

const frame = (message) => ({ data: new Uint8Array(msgpack.encode(message)).buffer });

test('an answer is whole however soon its parts follow each other', async () => {
    const { client } = await withProcesses([]);
    // As a browser hands them over: as Blobs where the client asks for them,
    // and a longer one read later than a shorter.
    const arrive = (message) => {
        const bytes = new Uint8Array(msgpack.encode(message));
        const read = () => new Promise((done) => setTimeout(done, bytes.length, bytes.buffer));
        const blob = Object.assign(new Blob([bytes]), { arrayBuffer: read });
        client.ws.onmessage({ data: client.ws.binaryType === 'blob' ? blob : bytes.buffer });
    };
    const answer = new Promise((resolve, reject) => {
        client.pendingServes.set('c', { chunks: [], resolve, reject });
    });
    arrive({ type: 'serve_head', corr_id: 'c', status: 200, headers: [] });
    arrive({ type: 'serve_chunk', corr_id: 'c', data: new Uint8Array(200).fill(7) });
    arrive({ type: 'serve_end', corr_id: 'c' });

    const { status, body } = await answer;
    assert.equal(status, 200);
    assert.equal(body.length, 200);
});

test('a message that fails to process fails its process alone', async () => {
    const { client, processes: [bad, good] } = await withProcesses(['bad', 'good']);
    await client.ws.onmessage(frame({
        type: 'file', process_id: 'bad', file_hash: 'h', chunk_index: 0, total_chunks: 1, chunk_data: null,
    }));
    await client.ws.onmessage(frame({ type: 'process_event', process_id: 'good', event: 'return', value: 'ok' }));

    assert.deepEqual(await good.recv(), { event: 'return', value: 'ok' });
    const failed = await bad.recv();
    assert.equal(failed.event, 'error');
    assert.match(failed.value, /could not process a `file` message/);
});

test('a closed connection fails every process on it, saying why', async () => {
    const { client, processes: [a, b] } = await withProcesses(['a', 'b']);
    client.ws.onclose({ code: 1009, reason: 'message too big' });
    for (const process of [a, b]) {
        const { event, value } = await process.recv();
        assert.equal(event, 'error');
        assert.match(value, /1009: message too big/);
    }
    assert.equal(client.processEventQueues.size, 0);
});

test('what a process sends before the client listens arrives, and its end is final', async () => {
    const { client } = await withProcesses([]);
    const data = new TextEncoder().encode('frame');
    await client.ws.onmessage(frame({
        type: 'file', process_id: 'p', file_hash: bytesToHex(blake3(data)), chunk_index: 0, total_chunks: 1, chunk_data: data,
    }));
    await client.ws.onmessage(frame({ type: 'process_event', process_id: 'p', event: 'error', value: 'it broke' }));
    client._openProcess('p');
    const process = new Process(client, 'p');
    client._replayEarly('p');

    const file = await process.recv();
    assert.equal(file.event, 'file');
    assert.deepEqual([...file.value], [...data]);
    assert.deepEqual(await process.recv(), { event: 'error', value: 'it broke' });
    await assert.rejects(process.recv(), /has ended/);
});

test('bytes go out as msgpack bin, from a Buffer or a bare Uint8Array', async () => {
    const client = new PieClient('ws://127.0.0.1:8080');
    const sent = [];
    client.ws = {
        readyState: client.Socket.OPEN,
        send: (data) => {
            const msg = msgpack.decode(data);
            sent.push(msg);
            client.pendingRequests.get(msg.corr_id)?.resolve({ ok: true, result: 'p' });
        },
    };
    const data = new Uint8Array(300 * 1024).map((_, i) => i % 251).subarray(1);
    for (const bytes of [data, Buffer.from(data)]) {
        sent.length = 0;
        await client._transferFile('p', bytes);
        await client.launchProcess('q', {}, true, { a: bytes });
        const launch = sent.pop();
        assert.ok(sent.every((msg) => Buffer.isBuffer(msg.chunk_data)));
        assert.deepEqual(new Uint8Array(Buffer.concat(sent.map((msg) => msg.chunk_data))), data);
        assert.ok(Buffer.isBuffer(launch.files.a));
        assert.deepEqual(new Uint8Array(launch.files.a), data);
    }
});
