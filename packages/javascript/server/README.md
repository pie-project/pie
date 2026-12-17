# @pie-project/server

Embeds `pie serve` inside Node.js (native GPU backends) or the browser (WebGPU via bundler).

```bash
npm install @pie-project/server
```

```js
import { Server } from '@pie-project/server';
import '@pie-project/language-python';

const server = await Server.start({
  model: './qwen35-0.8b.zt',                     // Node: path to the artifact; browser: its URL
  config: {                                      // the same shape under Node and in the browser
    model: { arch: 'qwen35.poem', args: { size: 'd0p8b' } },
    routes: { '/': { driver: 'chatml.wasm', args: { format: 'qwen35' } } },
  },
});

const client = await server.connect();
const proc = await client.launchProcess('text-completion', { prompt: 'Hello' });
console.log(await proc.result());
await server.shutdown();
```

Under Node.js, platform packages supply CUDA, Metal, Vulkan, and WebGPU engines, and `config` takes the rest of `pie serve`'s config file as an object. Under a bundler (Vite, webpack 5), the `browser` export resolves to `@pie-project/server-web` (requires a cross-origin isolated page with WebGPU and JSPI, Chrome 137+); it reads `config.model.{arch,args}` and `config.routes` the same, along with its own knobs (`max_context`, `budget_device`, …). The drivers lie beside its bundle as `drivers/<name>.wasm`, each fetched only by a boot that mounts it: an app serves that directory of `@pie-project/server-web`'s `dist` with the bundle.

The OpenAI, Anthropic, and Gemini HTTP APIs exist only where a route mounts a driver for them (`drivers/README.md` gives each model's); with no route, only `/_pie/*` answers.

## Build from source

```bash
npm run build                               # default GPU backend
bash build.sh release --features metal      # explicit feature
```
