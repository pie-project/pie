# @pie-project/server

Runs Pie inside Node.js (native GPU backends) or a browser (WebGPU, through a bundler).

```bash
npm install @pie-project/server
```

```js
import { Server } from '@pie-project/server';
import '@pie-project/language-python';

const server = await Server.start({
  model: './qwen35-0.8b.zt',                     // Node: a path; browser: a URL
  config: {
    model: { arch: 'qwen35.poem', args: { size: 'd0p8b' } },
    routes: { '/': { driver: 'chatml.wasm', args: { format: 'qwen35' } } },
  },
});

const client = await server.connect();
const proc = await client.launchProcess('text-completion', { prompt: 'Hello' });
console.log(await proc.result());
await server.shutdown();
```

`config` takes the same keys as `pie-server`'s config file; `routes` mounts the
HTTP APIs ([drivers](https://github.com/pie-project/pie/blob/main/drivers/README.md)).
In a browser a load measures nothing of the GPU unless `config` states
`measure: true`, which takes minutes on a first visit and is kept for the next.

In a browser the page must be cross-origin isolated with WebGPU and JSPI, and
the app serves `@pie-project/server-web`'s `dist` directory (its `drivers/`) with
its bundle. Serve the `.wasm` files compressed (gzip or brotli): the engine is
tens of megabytes, and gzip takes it to about a quarter.

## Build from source

```bash
npm run build                               # default GPU backend
bash build.sh release --features metal      # explicit feature
```
