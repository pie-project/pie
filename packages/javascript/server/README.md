# @pie-project/server

Runs Pie inside Node.js (native GPU backends) or a browser (WebGPU, through a bundler).

```bash
npm install @pie-project/server
```

On Linux and Windows, `cuda` needs NVIDIA driver 580 or newer and the CUDA 13
toolkit's libraries (`libcudart`, `libnvrtc`, `libcublas`, `libcublasLt`);
`vulkan` needs the driver only.

```js
import { Server } from '@pie-project/server';

const server = await Server.start({
  model: './qwen35-0.8b.zt',                     // Node: a path; browser: a URL
  config: {
    model: { arch: 'qwen35.poem', args: { size: 'd0p8b' } },
    routes: { '/': { driver: 'chatml.wasm' } },
  },
});

const client = await server.connect();
const answer = await client.serve('/v1/chat/completions', {
  body: { messages: [{ role: 'user', content: 'Hello' }] },
});
console.log(new TextDecoder().decode(answer.body));
await server.shutdown();
```

`config` takes the same keys as `pie-server`'s config file; `routes` mounts the
HTTP APIs, which `client.serve` asks in-process ([drivers](https://github.com/pie-project/pie/blob/main/drivers/README.md)).
In a browser a load measures nothing of the GPU unless `config` states
`measure: true`, which takes minutes on a first visit and is kept for the next.

In a browser `server.lost` resolves, with the reason, once the browser has taken
the GPU from the page: `await server.shutdown()` and another `Server.start` load
the model anew, or the page is reloaded (with `worker: false`, only that).

In a browser the page must be cross-origin isolated with WebGPU and JSPI, and
the app serves `@pie-project/server-web`'s `dist` directory (its `drivers/`) with
its bundle. Serve the `.wasm` files compressed (gzip or brotli): the engine is
tens of megabytes, and gzip takes it to about a quarter.

## Build from source

```bash
npm run build                               # default GPU backend
bash build.sh release --features metal      # explicit feature
```
