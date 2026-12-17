# libpie (C API)

In-process C ABI (`include/pie.h`) wrapping `worker::Server`.

```c
#include "pie.h"

/* As the model was imported: ztensor import --arch qwen35.poem -a size=d0p8b -a dtype=u4g64 */
const char *config =
    "{\"arch\": \"qwen35.poem\", \"args\": {\"size\": \"d0p8b\", \"dtype\": \"u4g64\"},"
    " \"routes\": {\"/\": {\"driver\": \"chatml.wasm\", \"args\": {\"format\": \"qwen35\"}}}}";
pie_server *server = NULL;
char *error = NULL;
if (pie_server_start("qwen35-0.8b-u4.zt", config, &server, &error) != PIE_OK) {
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

## Build

```bash
cargo build --release -p pie-c                    # macOS/iOS (Metal), Android (Vulkan)
cargo build --release -p pie-c --features vulkan  # Linux, Windows (or cuda, wgpu)
```

## Install

The library loads its policies, drivers and models from `share/pie`, and does not boot without them. Laid out under one prefix, it finds them from where it was loaded:

```bash
prefix=/usr/local
mkdir -p "$prefix/lib" "$prefix/include"
cp target/release/libpie.so "$prefix/lib/"   # libpie.dylib on macOS; pie.dll into bin/ on Windows
cp packages/c/include/pie.h "$prefix/include/"
scripts/build-share.sh "$prefix/share/pie"
```

An app that links `libpie.a`, or copies the library out of that layout, ships `share/pie` itself and names it in the config: `{"share_dir": "/opt/myapp/share/pie"}`.
