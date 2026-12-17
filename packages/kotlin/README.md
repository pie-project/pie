# Pie for Kotlin

In-process Vulkan engine (`server`, Android arm64), client (`client`, JVM), and language components (`language-python`, `language-javascript`) under `org.pieproject`.

```kotlin
import org.pieproject.client.PieProcess
import org.pieproject.language.python
import org.pieproject.server.PieServer

@Serializable data class Prompt(val prompt: String)

val server = PieServer.start(
    model = File(context.filesDir, "qwen35-0.8b-u4.zt"),
    cacheDir = File(context.cacheDir, "pie"),
    languages = listOf(PieServer.Language.python),
) {
    arch = "qwen35.poem"                       // as the model was imported
    args = buildJsonObject { put("size", "d0p8b"); put("dtype", "u4g64") }
}
val client = server.connect()
val name = server.install(File(context.filesDir, "main.py"))
client.launch(name, Prompt("Hi!")).events.collect { event ->
    when (event) {
        is PieProcess.Event.Stdout -> print(event.text)
        is PieProcess.Event.Message -> print(event.text)
        is PieProcess.Event.File -> File(context.filesDir, event.name ?: "out.bin").writeBytes(event.bytes)
        is PieProcess.Event.Returned -> println("returned ${event.value}")
        is PieProcess.Event.Stderr -> Unit
    }
}
server.shutdown()
```

`PieClient.connect("ws://host:port")` connects to a remote `pie serve`. The HTTP APIs (OpenAI, Anthropic, Gemini) are served only where a route mounts a driver for them: `routes = mapOf("/" to PieServer.Route("chatml.wasm", buildJsonObject { put("format", "qwen35") }))` in the configuration, `[routes]` for `pie serve` (`drivers/README.md` gives each model's). With no route, only `/_pie/*` answers.

## Handles

A handle is state the client owns between processes: a working set, a matcher, or media. A launch moves it in, and it cannot be used until it comes back, so fork first to keep one.

```kotlin
val turn = client.workingSet()
val picture = client.frames()                      // client.frames(bytes) uploads encoded pictures
client.launch(
    name,
    buildJsonObject { put("ws", turn.marker("ws")) },
    handles = mapOf("ws" to turn),
    returns = mapOf("ws" to turn, "picture" to picture),
).result()

val png = picture.read("png")
turn.setProps(buildJsonObject { put("priority", 3); put("deadline", JsonNull) })  // JsonNull removes a prop
val branch = turn.fork()
val shape = client.matcher(jsonSchema = schema)    // or regex =, ebnf =, or none for any JSON
turn.stat()
branch.close()

val kept = turn.save("s42/turn7")                  // tokens and bytes kept
val again = client.loadSnapshot("s42/turn7")
client.listSnapshots("s42/")
client.deleteSnapshot("s42/turn7")
```

A refusal throws `PieException.HandleFailed`, whose `code` is a `HandleErrorCode`: `UNKNOWN`, `DEAD`, `QUOTA`, `SNAPSHOT_BUDGET`, `IN_USE`, or `INVALID`, or null when the server named none. Props merge for the worker policy to read while the handle rests; sent while a process has it, they land with it.

## Build

```bash
./build-native.sh                 # core/ → server/src/main/jniLibs/arm64-v8a, share/pie → its resources
../../scripts/build-languages.sh  # language components
./gradlew test assembleRelease
```
