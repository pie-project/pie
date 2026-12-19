# pie-client

Python client for a `pie-server` or `pie-gateway`: the `PieClient` API and the
`pie-client` command line.

```bash
pip install pie-client
pie-client submit --path main.py -- --prompt "The capital of France is"
```

```python
from pie_client import PieClient

client = PieClient("ws://127.0.0.1:8080")
await client.connect()
await client.authenticate("me")
process = await client.launch_process("my-inferlet", {"prompt": "The capital of France is"})
print(await process.result())
```

`pie-client --help` lists the commands; `pie-client config init` writes the
default host, port and username.
