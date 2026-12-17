package org.pieproject.server

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import org.pieproject.client.PieClient
import org.pieproject.client.PieException
import org.pieproject.client.PieTransport

/**
 * pie in this process: the runtime, the Vulkan engine and the inferlet
 * sandbox. [connect] hands out clients whose frames never leave it.
 */
public class PieServer private constructor(private val handle: Long) : AutoCloseable {
    /** What booted. */
    @Serializable
    public class Summary internal constructor(
        public val model: String,
        public val deployment: String,
        public val trace: String,
        @SerialName("weight_bytes") public val weightBytes: Long,
        @SerialName("kv_pages") public val kvPages: Int,
        @SerialName("kv_page_size") public val kvPageSize: Int,
        @SerialName("max_lanes") public val maxLanes: Int,
        @SerialName("max_tokens") public val maxTokens: Int,
    )

    /** The boot configuration (`worker::embedded::Settings`), sized for a phone. */
    @Serializable
    public class Configuration internal constructor() {
        /** The most of the device's GPU memory the model may take, with a unit (`"2GiB"`): what the app leaves it. null takes the device's own. */
        @SerialName("budget_device") public var budgetDevice: String? = null
        /** The longest sequence (prompt + output) one lane holds, in tokens. */
        @SerialName("max_context") public var maxContext: Int = 4096

        /** The cap on each inferlet's linear memory. */
        @SerialName("sandbox_memory_mb") public var sandboxMemoryMB: Int = 256
        @SerialName("max_concurrent_processes") public var maxConcurrentProcesses: Int? = 4

        /** Steps a submitted frame carries; null keeps the runtime's. */
        @SerialName("frame_size") public var frameSize: Int? = null
        /**
         * Frames the engine keeps on the GPU's queue before a submit waits for
         * the oldest to land, at most 15 (null keeps the runtime's 2): deeper
         * lets a chain of dependent passes run while the host readies the next.
         */
        @SerialName("frame_dispatch_depth") public var frameDispatchDepth: Int? = null
        /** Optional derived-cache directory override (such as `File(context.cacheDir, "pie").path` on Android). */
        @SerialName("cache_dir") public var cacheDir: String? = null
        /**
         * The architecture serving the artifact (`qwen35.poem`), as it was
         * imported with `ztensor import --arch`.
         */
        @SerialName("arch") public var arch: String? = null
        /** The architecture's arguments (`{"size": "d0p8b"}`), as `-a` states each. */
        @SerialName("args") public var args: JsonObject? = null
        /**
         * The drivers that answer the HTTP API, each at a path prefix
         * (`mapOf("/" to Route("chatml.wasm", args))`), as `pie serve`'s
         * `[routes]`. null mounts none: only `/_pie/*` answers.
         */
        @SerialName("routes") public var routes: Map<String, Route>? = null
        /** The `share/pie` the runtime loads its policies, drivers and models from: [unpackShare]'s. */
        @SerialName("share_dir") internal var shareDir: String? = null
    }

    /**
     * A route's driver: its file among [unpackShare]'s `drivers`
     * (`chatml.wasm`) or a path, and the options handed to it with each
     * request.
     */
    @Serializable
    public class Route(
        @SerialName("driver") public val driver: String,
        @SerialName("args") public val args: JsonObject? = null,
    )

    /**
     * A language script inferlets (`x.py`, `x.js`) run in: the component that
     * hosts them. `language-python` and `language-javascript` provide
     * `Language.python` and `Language.javascript`.
     */
    public class Language(public val name: String, internal val component: () -> ByteArray) {
        public companion object
    }

    public val summary: Summary = json.decodeFromString(NativeCore.summary(handle))

    public companion object {
        internal val json = Json {
            ignoreUnknownKeys = true
            encodeDefaults = true
            explicitNulls = false
        }

        /**
         * Boots [model] (a `.zt` from `ztensor import`) with [languages]
         * installed; [cacheDir] (such as `File(context.cacheDir, "pie")` on Android)
         * optionally overrides the OS derived-cache directory, and is where the
         * runtime's own files are unpacked. One server per process.
         */
        public suspend fun start(
            model: File,
            cacheDir: File? = null,
            languages: List<Language> = emptyList(),
            configure: Configuration.() -> Unit = {},
        ): PieServer = withContext(Dispatchers.IO) {
            val cfg = Configuration().apply {
                if (cacheDir != null) {
                    cacheDir.mkdirs()
                    this.cacheDir = cacheDir.path
                }
                configure()
                shareDir = unpackShare(File(this.cacheDir ?: System.getProperty("java.io.tmpdir")))?.path
            }
            val config = json.encodeToString(Configuration.serializer(), cfg)
            val server = PieServer(NativeCore.start(model.path, config))
            try {
                languages.forEach { server.install(it) }
            } catch (t: Throwable) {
                server.close()
                throw t
            }
            server
        }
    }

    public suspend fun connect(): PieClient {
        val transport = InProcessTransport(handle, NativeCore.openSession(handle))
        return PieClient.connect(transport)
    }

    /** Installs a program among the system's; [file] names it (`x.wasm`, `x.py`, `x.js`). Returns its `name@<hash>`, which `PieClient.launch` takes. */
    public suspend fun install(program: ByteArray, file: String): String =
        withContext(Dispatchers.IO) { NativeCore.install(handle, program, file) }

    public suspend fun install(file: File): String =
        install(withContext(Dispatchers.IO) { file.readBytes() }, file.name)

    /** Installs [language], so script inferlets in it install and run. */
    public suspend fun install(language: Language) {
        withContext(Dispatchers.IO) { NativeCore.installLanguage(handle, language.name, language.component()) }
    }

    /**
     * Stops the runtime and releases the engine's memory; clients fail from
     * then on. The runtime boots once per process, so no server can start
     * afterwards.
     */
    public suspend fun shutdown() {
        withContext(Dispatchers.IO) { NativeCore.shutdown(handle) }
    }

    override fun close() {
        NativeCore.shutdown(handle)
    }
}

/**
 * Writes the files this package ships (`share/pie`, which `share.index`
 * lists) under [into], since the runtime reads files and a package holds
 * resources; returns their `share/pie`. null in a build that
 * `build-native.sh` put none in.
 */
internal fun unpackShare(into: File): File? {
    fun resource(path: String) = PieServer::class.java.getResourceAsStream("/org/pieproject/server/$path")
    val files = resource("share.index")?.use { it.reader().readLines() } ?: return null
    for (path in files) {
        val file = File(into, path)
        val folder = file.parentFile!!
        folder.mkdirs()
        val written = File.createTempFile(file.name, null, folder)
        val packaged = resource(path) ?: throw PieException.Server("$path is in share.index and not in the package")
        packaged.use { from -> written.outputStream().use { from.copyTo(it) } }
        if (!written.renameTo(file)) throw PieException.Server("cannot write $file")
    }
    return File(into, "share/pie")
}

internal class InProcessTransport(private val handle: Long, private val session: Int) : PieTransport {
    private val closed = AtomicBoolean(false)

    override val frames: Flow<ByteArray> = flow {
        while (!closed.get()) {
            NativeCore.recvFrames(handle, session, 5_000, 64).forEach { emit(it) }
        }
    }.catch { error -> if (!closed.get()) throw error }.flowOn(Dispatchers.IO)

    override suspend fun send(frame: ByteArray) {
        if (closed.get()) throw PieException.ConnectionClosed()
        NativeCore.sendFrame(handle, session, frame)
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) NativeCore.closeSession(handle, session)
    }
}
