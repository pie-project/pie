# libpie (C API)

Pie as an in-process C library. The API and its config keys are documented in
[`include/pie.h`](include/pie.h).

## Build and install

```bash
cargo build --release -p pie-c                    # Metal on macOS/iOS, Vulkan on Android
cargo build --release -p pie-c --features vulkan  # Linux, Windows (or cuda, wgpu)

prefix=/usr/local
cp target/release/libpie.so "$prefix/lib/"        # libpie.dylib on macOS; pie.dll into bin/ on Windows
cp packages/c/include/pie.h "$prefix/include/"
scripts/build-share.sh "$prefix/share/pie"        # required: policies, drivers, models
```

The library finds `share/pie` next to where it was loaded. Otherwise, set
`"share_dir"` in the config.

## Use

```c
#include "pie.h"

const char *config =
    "{\"arch\": \"qwen35.poem\", \"args\": {\"size\": \"d0p8b\"},"
    " \"routes\": {\"/\": {\"driver\": \"chatml.wasm\"}}}";
pie_server *server = NULL;
char *error = NULL;
if (pie_server_start("qwen35-0.8b.zt", config, &server, &error) != PIE_OK) {
    fprintf(stderr, "%s\n", error);
    pie_string_free(error);
    return 1;
}
uint32_t session;
size_t received;
pie_server_open_session(server, &session, &error);
pie_server_send_frame(server, session, frame, len, &error);
pie_server_recv_frames(server, session, 5000, 64, on_frame, ctx, &received, &error);
pie_server_free(server);
```

Inferlets run without a network here: a request one sends fails, with an error
that does not give this as the reason.
