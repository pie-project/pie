# Pie for Swift

Pie for iOS and macOS: an in-process Metal engine (`PieServer`), a client
(`PieClient`), and language components (`PieLanguagePython`,
`PieLanguageJavaScript`).

## Build

```bash
./build-xcframework.sh            # build/PieServerCore.xcframework and share/pie
../../scripts/build-languages.sh  # language components
swift test
```

Then add this directory as a Swift package dependency.

## Use

```swift
import PieServer
import PieLanguagePython

struct Prompt: Encodable { let prompt: String }

var configuration = PieServer.Configuration()
configuration.arch = "qwen35.poem"
configuration.args = ["size": "d0p8b"]
configuration.routes = ["/": .init(driver: "chatml.wasm")]

let model = Bundle.main.url(forResource: "qwen35-0.8b", withExtension: "zt")!
let server = try await PieServer.start(model: model, configuration: configuration, languages: [.python])
let client = try await server.connect()
let name = try await server.install(contentsOf: Bundle.main.url(forResource: "main", withExtension: "py")!)
let process = try await client.launch(name, input: Prompt(prompt: "Hi!"))
print(try await process.result())
await server.shutdown()
```

`PieClient.connect(to:)` connects to a remote server instead. `routes` mounts
the HTTP APIs ([drivers](../../drivers/README.md)).

Inferlets run without a network here: a request one sends fails, with an error
that does not give this as the reason.
