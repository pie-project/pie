# @pie-project/inferlet

JavaScript SDK for writing Pie inferlets.

```bash
npm install @pie-project/inferlet
```

Greedy completion, one forward pass per token:

```js
import { eta, model } from '@pie-project/inferlet';
const { ForwardPass, Pipeline, WorkingSet, intrinsics, reduceArgmax } = eta;

export function main(input) {
  const bos = model.role('bos');
  const tokens = [...(bos === undefined ? [] : [bos]), ...model.encode(input.prompt ?? 'Hello')];
  const maxTokens = Number(input.max_tokens ?? 8);
  const ws = new WorkingSet();
  const pipe = new Pipeline();

  let done = 0;
  for (let i = 0; i < maxTokens; i++) {
    const fwd = new ForwardPass();
    fwd.embed(tokens.slice(done));
    fwd.state([ws], { fold: 'all' });
    const out = fwd.epilogue(() => reduceArgmax(intrinsics.output(0, 'logits')));
    pipe.submit(fwd);
    done = tokens.length;
    tokens.push(out.takeScalar());
  }
  pipe.close();

  return { text: model.decode(tokens.slice(-maxTokens)) };
}
```

```bash
pie run index.js -- --prompt "The capital of France is"
```

Exports `eta`, `model`, `tokenizer`, `grammar`, `mask`, `chat`, `media`, `frames`,
`session` and `system` (`shared`: a file a driver ships beside its module,
`mine.wasm`'s in `mine.share/`; an inferlet installed or run by a client has
none).

## Build and test

```bash
npm ci --prefix ..
npm run generate-bindings && npm run build && npm test
```
