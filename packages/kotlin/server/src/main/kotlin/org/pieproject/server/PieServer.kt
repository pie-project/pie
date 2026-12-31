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
        /** The longest sequence (prompt + output) one lane holds, in tokens; null serves 4096 at most, or the model's own where that is shorter. */
        @SerialName("max_context") public var maxContext: Int? = null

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
        /** The derived-cache directory: [start]'s `cacheDir`. */
        @SerialName("cache_dir") internal var cacheDir: String? = null
        /**
         * The architecture serving the artifact (`qwen35.poem`), as it was
         * imported with `ztensor import --arch`.
         */
        @SerialName("arch") public var arch: String? = null
        /** The architecture's arguments (`{"size": "d0p8b"}`), as `-a` states each. */
        @SerialName("args") public var args: JsonObject? = null
        /**
         * The drivers that answer the HTTP API, each at a path prefix
         * (`mapOf("/" to Route("chatml.wasm", args))`), as `pie-server`'s
         * `[routes]`. null mounts none: only the `/_pie/` routes answer.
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
         * installed. [cacheDir] (such as `File(context.cacheDir, "pie")` on
         * Android) holds the derived caches and the runtime's own files,
         * unpacked there once. One server per process.
         */
        public suspend fun start(
            model: File,
            cacheDir: File,
            languages: List<Language> = emptyList(),
            configure: Configuration.() -> Unit = {},
        ): PieServer = withContext(Dispatchers.IO) {
            cacheDir.mkdirs()
            val cfg = Configuration().apply {
                configure()
                this.cacheDir = cacheDir.path
                shareDir = unpackShare(cacheDir)?.path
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
 * resources; a file already there with the same bytes is left as it is.
 * Returns their `share/pie`; null in a build that `build-native.sh` put none in.
 */
internal fun unpackShare(into: File): File? {
    fun resource(path: String) = PieServer::class.java.getResourceAsStream("/org/pieproject/server/$path")
    val files = resource("share.index")?.use { it.reader().readLines() } ?: return null
    for (path in files) {
        val file = File(into, path)
        val packaged = (resource(path) ?: throw PieException.Server("$path is in share.index and not in the package"))
            .use { it.readBytes() }
        if (file.isFile && file.length() == packaged.size.toLong() && file.readBytes().contentEquals(packaged)) continue
        val folder = file.parentFile!!
        folder.mkdirs()
        val written = File.createTempFile(file.name, null, folder)
        written.writeBytes(packaged)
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
