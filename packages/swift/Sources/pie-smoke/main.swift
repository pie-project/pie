// One generation end to end on a Mac, either
//   PIE_ARCH=qwen35.poem PIE_ARGS=size=d0p8b,dtype=u4g64 PIE_INFERLET=<x.wasm | x.py | x.js> \
//     swift run pie-smoke <model.zt> ["prompt"]
// which boots the model in this process and runs that inferlet once with
// {"prompt", "max_tokens"} as its input, or
//   swift run pie-smoke <http://host:port> ["prompt"]
// which streams one chat turn from a `pie-server` whose `/` route mounts a
// driver (`chatml.wasm`).

import Foundation
import PieLanguageJavaScript
import PieLanguagePython
import PieServer

struct ChatRequest: Encodable {
    struct Message: Encodable {
        let role: String
        let content: String
    }

    let messages: [Message]
    let maxTokens: Int
    let stream = true

    enum CodingKeys: String, CodingKey {
        case messages, stream
        case maxTokens = "max_tokens"
    }
}

struct Chunk: Decodable {
    struct Choice: Decodable {
        struct Delta: Decodable { let content: String? }
        let delta: Delta
    }
    let choices: [Choice]
}

struct InferletInput: Encodable {
    let prompt: String
    let max_tokens: Int
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("pie-smoke: \(message)\n".utf8))
    exit(2)
}

let arguments = CommandLine.arguments
let environment = ProcessInfo.processInfo.environment
guard arguments.count >= 2 else {
    fail("usage: pie-smoke <model.zt | http://host:port> [prompt]")
}
let prompt = arguments.count >= 3 ? arguments[2] : "Explain what a KV cache is in two sentences."
let maxTokens = environment["MAX_TOKENS"].flatMap(Int.init) ?? 128
let clock = ContinuousClock()

if let url = URL(string: arguments[1]), url.scheme == "http" || url.scheme == "https" {
    var request = URLRequest(url: url.appending(path: "v1/chat/completions"))
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "content-type")
    request.httpBody = try JSONEncoder().encode(
        ChatRequest(messages: [.init(role: "user", content: prompt)], maxTokens: maxTokens)
    )
    let sent = clock.now
    let (lines, response) = try await URLSession.shared.bytes(for: request)
    guard let status = (response as? HTTPURLResponse)?.statusCode, status == 200 else {
        fail("\(url) answered \((response as? HTTPURLResponse)?.statusCode ?? 0): does its `/` route mount a driver?")
    }
    var firstToken: ContinuousClock.Instant?
    var tokens = 0
    for try await line in lines.lines {
        guard line.hasPrefix("data: ") else { continue }
        let payload = line.dropFirst("data: ".count)
        if payload == "[DONE]" { break }
        guard let text = (try? JSONDecoder().decode(Chunk.self, from: Data(payload.utf8)))?.choices.first?.delta.content else {
            continue
        }
        firstToken = firstToken ?? clock.now
        tokens += 1
        print(text, terminator: "")
        fflush(stdout)
    }
    if let firstToken {
        let ttft = sent.duration(to: firstToken) / .seconds(1)
        let decode = firstToken.duration(to: clock.now) / .seconds(1)
        print(String(format: "\nTTFT %.2fs · %.1f tok/s · %d chunks", ttft, Double(tokens - 1) / decode, tokens))
    }
    exit(0)
}

guard let arch = environment["PIE_ARCH"] else {
    fail("PIE_ARCH names the architecture the model was imported for (`qwen35.poem`)")
}
guard let inferlet = environment["PIE_INFERLET"].map({ URL(filePath: $0) }) else {
    fail("PIE_INFERLET names the inferlet to run (`text_completion.wasm`, `x.py`, `x.js`)")
}
var configuration = PieServer.Configuration()
configuration.arch = arch
configuration.args = Dictionary(
    uniqueKeysWithValues: (environment["PIE_ARGS"] ?? "").split(separator: ",").map { pair -> (String, PieServer.Arg) in
        let parts = pair.split(separator: "=", maxSplits: 1)
        guard parts.count == 2 else { fail("PIE_ARGS is `key=value,...`, not `\(pair)`") }
        return (String(parts[0]), PieServer.Arg.string(String(parts[1])))
    }
)

let booted = clock.now
let server = try await PieServer.start(model: URL(filePath: arguments[1]), configuration: configuration)
print(String(format: "booted %@ in %.2fs", server.summary.deployment, booted.duration(to: clock.now) / .seconds(1)))
switch inferlet.pathExtension {
case "py": try await server.install(.python)
case "js": try await server.install(.javascript)
default: break
}
let name = try await server.install(contentsOf: inferlet)
let client = try await server.connect()
let launched = clock.now
print(try await client.launch(name, input: InferletInput(prompt: prompt, max_tokens: maxTokens)).result())
print(String(format: "ran in %.2fs", launched.duration(to: clock.now) / .seconds(1)))
await client.close()
await server.shutdown()
print("shut down")
