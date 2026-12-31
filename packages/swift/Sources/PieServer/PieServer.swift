import Foundation
@_exported import PieClient
import PieServerCore
import Synchronization

/// pie in this process: the runtime, the Metal engine and the inferlet
/// sandbox. `connect()` hands out clients whose frames never leave it.
public final class PieServer: Sendable {
    /// What booted.
    public struct Summary: Decodable, Sendable, Equatable {
        public let model: String
        public let deployment: String
        public let trace: String
        public let weightBytes: Int
        public let kvPages: Int
        public let kvPageSize: Int
        public let maxLanes: Int
        public let maxTokens: Int
    }

    /// The boot configuration (`worker::embedded::Settings`), sized for a phone.
    public struct Configuration: Encodable, Sendable, Equatable {
        /// The most of the device's memory the model may wire, with a unit
        /// (`"2GiB"`): what the app leaves it. nil takes the device's
        /// recommended working set.
        public var budgetDevice: String? = nil
        /// The longest sequence (prompt + output) one lane holds, in tokens.
        /// nil serves 4096 at most, or the model's own where that is shorter.
        public var maxContext: Int? = nil
        /// The cap on each inferlet's linear memory.
        public var sandboxMemoryMB = 256
        public var maxConcurrentProcesses: Int? = 4
        /// Optional derived-cache directory override; nil uses the OS cache directory.
        public var cacheDirectory: URL? = nil
        /// The architecture serving the artifact (`qwen35.poem`), as it was
        /// imported with `ztensor import --arch`.
        public var arch: String? = nil
        /// The architecture's arguments (`["size": "d0p8b"]`), as `-a`
        /// states them.
        public var args: [String: Arg]? = nil
        /// The drivers that answer the HTTP API, each at a path prefix
        /// (`["/": Route(driver: "chatml.wasm", args: ["thinks": false])]`),
        /// as `pie-server`'s `[routes]`. nil mounts none: only `/_pie/*` answers.
        public var routes: [String: Route]? = nil
        /// The `share/pie` the runtime loads its policies, drivers and models from: the package's.
        var shareDirectory: URL? = nil

        public init() {}

        enum CodingKeys: String, CodingKey {
            case budgetDevice = "budget_device"
            case maxContext = "max_context"
            case sandboxMemoryMB = "sandbox_memory_mb"
            case maxConcurrentProcesses = "max_concurrent_processes"
            case cacheDirectory = "cache_dir"
            case arch
            case args
            case shareDirectory = "share_dir"
            case routes
        }

        public func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encodeIfPresent(budgetDevice, forKey: .budgetDevice)
            try c.encodeIfPresent(maxContext, forKey: .maxContext)
            try c.encode(sandboxMemoryMB, forKey: .sandboxMemoryMB)
            try c.encodeIfPresent(maxConcurrentProcesses, forKey: .maxConcurrentProcesses)
            try c.encodeIfPresent(cacheDirectory?.path(percentEncoded: false), forKey: .cacheDirectory)
            try c.encodeIfPresent(arch, forKey: .arch)
            try c.encodeIfPresent(args, forKey: .args)
            try c.encodeIfPresent(shareDirectory?.path(percentEncoded: false), forKey: .shareDirectory)
            try c.encodeIfPresent(routes, forKey: .routes)
        }
    }

    /// A route's driver: its file among the package's `drivers`
    /// (`chatml.wasm`) or a path, and the options handed to it with each
    /// request.
    public struct Route: Encodable, Sendable, Hashable {
        public var driver: String
        public var args: [String: Arg]?

        public init(driver: String, args: [String: Arg]? = nil) {
            self.driver = driver
            self.args = args
        }
    }

    /// One of a route's options.
    public enum Arg: Encodable, Sendable, Hashable, ExpressibleByStringLiteral, ExpressibleByBooleanLiteral,
        ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral
    {
        case string(String)
        case bool(Bool)
        case int(Int)
        case double(Double)

        public init(stringLiteral value: String) { self = .string(value) }
        public init(booleanLiteral value: Bool) { self = .bool(value) }
        public init(integerLiteral value: Int) { self = .int(value) }
        public init(floatLiteral value: Double) { self = .double(value) }

        public func encode(to encoder: any Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .string(let value): try c.encode(value)
            case .bool(let value): try c.encode(value)
            case .int(let value): try c.encode(value)
            case .double(let value): try c.encode(value)
            }
        }
    }

    /// A language script inferlets (`x.py`, `x.js`) run in: the component
    /// that hosts them. `PieLanguagePython` and `PieLanguageJavaScript`
    /// provide `.python` and `.javascript`.
    public struct Language: Sendable {
        public let name: String
        let component: @Sendable () throws -> Data

        public init(name: String, component: @escaping @Sendable () throws -> Data) {
            self.name = name
            self.component = component
        }

        /// The component at `url`, read when the language installs.
        public init(name: String, contentsOf url: URL) {
            self.init(name: name) { try Data(contentsOf: url) }
        }
    }

    public let summary: Summary
    let handle: Handle

    /// The C handle; every call on it is safe from any thread.
    struct Handle: @unchecked Sendable {
        let pointer: OpaquePointer
    }

    private init(handle: Handle) throws {
        self.handle = handle
        summary = try JSONDecoder.snakeCase.decode(Summary.self, from: Data(String(cString: pie_server_summary(handle.pointer)).utf8))
    }

    deinit {
        let handle = handle
        Thread.detachNewThread { pie_server_free(handle.pointer) }
    }

    /// Boots `model` (a `.zt` from `ztensor import`) with `languages`
    /// installed. One server at a time per process.
    public static func start(
        model: URL,
        configuration: Configuration = Configuration(),
        languages: [Language] = []
    ) async throws -> PieServer {
        var configuration = configuration
        if let dir = configuration.cacheDirectory {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        configuration.shareDirectory = Bundle.module.url(forResource: "pie", withExtension: nil, subdirectory: "Resources/share")
        let config = try String(decoding: JSONEncoder().encode(configuration), as: UTF8.self)
        let handle = try await blocking {
            var pointer: OpaquePointer?
            try check { error in pie_server_start(model.path(percentEncoded: false), config, &pointer, error) }
            return Handle(pointer: pointer!)
        }
        let server: PieServer
        do {
            server = try PieServer(handle: handle)
        } catch {
            pie_server_free(handle.pointer)
            throw error
        }
        do {
            for language in languages {
                try await server.install(language)
            }
        } catch {
            await server.shutdown()
            throw error
        }
        return server
    }

    public func connect() async throws -> PieClient {
        var session: UInt32 = 0
        try Self.check { error in pie_server_open_session(handle.pointer, &session, error) }
        let transport = InProcessTransport(server: self, session: session)
        do {
            return try await PieClient(transport: transport)
        } catch {
            transport.close()
            throw error
        }
    }

    /// Installs a program among the system's; `file` names it (`x.wasm`,
    /// `x.py`, `x.js`). Returns its `name@<hash>`, which `PieClient.launch`
    /// takes.
    public func install(_ program: Data, file: String) async throws -> String {
        try await Self.blocking { [handle] in
            var name: UnsafeMutablePointer<CChar>?
            try Self.check { error in
                program.withUnsafeBytes { bytes in
                    pie_server_install(handle.pointer, bytes.baseAddress, bytes.count, file, &name, error)
                }
            }
            defer { pie_string_free(name) }
            return String(cString: name!)
        }
    }

    public func install(contentsOf url: URL) async throws -> String {
        try await install(Data(contentsOf: url), file: url.lastPathComponent)
    }

    /// Installs `language`, so script inferlets in it install and run.
    public func install(_ language: Language) async throws {
        try await Self.blocking { [handle] in
            let component = try language.component()
            try Self.check { error in
                component.withUnsafeBytes { bytes in
                    pie_server_install_language(handle.pointer, language.name, bytes.baseAddress, bytes.count, error)
                }
            }
        }
    }

    /// Stops the runtime and releases the engine's memory; clients fail from
    /// then on. Another server, of any model, may start afterwards.
    public func shutdown() async {
        try? await Self.blocking { [handle] in pie_server_shutdown(handle.pointer) }
    }

    /// Runs a C call, throwing the message of a status other than `PIE_OK`.
    static func check(_ body: (UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> pie_status) throws {
        var error: UnsafeMutablePointer<CChar>?
        let status = body(&error)
        guard status != PIE_OK else { return }
        throw failure(status, error)
    }

    static func failure(_ status: pie_status, _ error: UnsafeMutablePointer<CChar>?) -> PieError {
        defer { pie_string_free(error) }
        if status == PIE_ERR_SHUT_DOWN { return .connectionClosed }
        return .server(error.map { String(cString: $0) } ?? "pie failed without a message")
    }

    /// The C calls block for as long as a boot or a compile takes, so each
    /// runs on a thread of its own rather than the cooperative pool.
    private static func blocking<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            Thread.detachNewThread {
                continuation.resume(with: Result { try body() })
            }
        }
    }
}

extension JSONDecoder {
    static var snakeCase: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }
}

/// One session, drained by a thread of its own. Closing the session wakes
/// that thread at once; the transport keeps the server alive until then.
final class InProcessTransport: PieTransport {
    let frames: AsyncThrowingStream<Data, any Error>
    private let server: PieServer
    private let session: UInt32
    private let continuation: AsyncThrowingStream<Data, any Error>.Continuation
    private let closed = Mutex(false)

    init(server: PieServer, session: UInt32) {
        self.server = server
        self.session = session
        (frames, continuation) = AsyncThrowingStream.makeStream(of: Data.self)
        Thread.detachNewThread { [self] in pump() }
    }

    func send(_ frame: Data) async throws {
        if closed.withLock({ $0 }) { throw PieError.connectionClosed }
        try PieServer.check { error in
            frame.withUnsafeBytes { bytes in
                pie_server_send_frame(server.handle.pointer, session, bytes.baseAddress, bytes.count, error)
            }
        }
    }

    func close() {
        let first = closed.withLock { closed in
            defer { closed = true }
            return !closed
        }
        if first { pie_server_close_session(server.handle.pointer, session) }
    }

    private func pump() {
        let sink = Unmanaged.passRetained(Sink(continuation))
        defer {
            sink.release()
            continuation.finish()
        }
        while !closed.withLock({ $0 }) {
            var error: UnsafeMutablePointer<CChar>?
            var received = 0
            let status = pie_server_recv_frames(server.handle.pointer, session, 5_000, 64, { context, frame, length in
                Unmanaged<Sink>.fromOpaque(context!).takeUnretainedValue().continuation.yield(Data(bytes: frame!, count: length))
            }, sink.toOpaque(), &received, &error)
            if status != PIE_OK {
                let failure = PieServer.failure(status, error)
                if !closed.withLock({ $0 }) { continuation.finish(throwing: failure) }
                return
            }
        }
    }

    private final class Sink: Sendable {
        let continuation: AsyncThrowingStream<Data, any Error>.Continuation
        init(_ continuation: AsyncThrowingStream<Data, any Error>.Continuation) { self.continuation = continuation }
    }
}
