# Pie for Kotlin

Pie for Android and the JVM, under `org.pieproject`:

| Module | What |
|---|---|
| `server` | in-process Vulkan engine (Android arm64) |
| `client` | client for a local or remote server (JVM) |
| `language-python`, `language-javascript` | language components for `.py` and `.js` inferlets |

## Build

```bash
./build-native.sh                 # native library and share/pie into server/
../../scripts/build-languages.sh  # language components
./gradlew test assembleRelease
```

## Use

```kotlin
import org.pieproject.language.python
import org.pieproject.server.PieServer

@Serializable data class Prompt(val prompt: String)

val server = PieServer.start(
    model = File(context.filesDir, "qwen35-0.8b.zt"),
    cacheDir = File(context.cacheDir, "pie"),
    languages = listOf(PieServer.Language.python),
) {
    arch = "qwen35.poem"
    args = buildJsonObject { put("size", "d0p8b") }
    routes = mapOf("/" to PieServer.Route("chatml.wasm"))
}
val client = server.connect()
val name = server.install(File(context.filesDir, "main.py"))
println(client.launch(name, Prompt("Hi!")).result())
server.shutdown()
```

`PieClient.connect("ws://host:port")` connects to a remote server instead.
`routes` mounts the HTTP APIs ([drivers](../../drivers/README.md)).

Inferlets run without a network here: a request one sends fails, with an error
that does not give this as the reason.
