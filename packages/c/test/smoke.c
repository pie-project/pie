/* The C ABI end to end: the version, a refused boot, then (given models) a
   real one of each, one after another in this process, each exercised via an
   in-process session and shut down before the next boots: a shutdown frees
   the process for the next model. Every model is served by the architecture
   PIE_ARCH names (`qwen35.poem`), with PIE_ARGS, a JSON object, its arguments
   (`{"size": "d0p8b"}`), as the models were imported.
     cc test/smoke.c -Iinclude -L<target>/debug -lpie -o smoke && ./smoke [model.zt...] */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include "pie.h"

static int fail(const char *what, pie_status status, char *error) {
    fprintf(stderr, "%s: status %d: %s\n", what, (int)status, error ? error : "(no message)");
    pie_string_free(error);
    return 1;
}

static double now(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

/* What the Metal device holds for this process, in bytes; -1 off Apple. Read
   through the library's own links, so the test links nothing more. */
static long long device_bytes(void) {
#ifdef __APPLE__
    void *(*device)(void) = (void *(*)(void))dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
    void *(*sel)(const char *) = (void *(*)(const char *))dlsym(RTLD_DEFAULT, "sel_registerName");
    void *send = dlsym(RTLD_DEFAULT, "objc_msgSend");
    if (!device || !sel || !send) return -1;
    void *mtl = device();
    if (!mtl) return -1;
    return (long long)((unsigned long (*)(void *, void *))send)(mtl, sel("currentAllocatedSize"));
#else
    return -1;
#endif
}

int main(int argc, char **argv) {
    if (strcmp(pie_version(), PIE_VERSION_STRING) != 0) {
        fprintf(stderr, "pie.h is %s, the library %s\n", PIE_VERSION_STRING, pie_version());
        return 1;
    }

    pie_server *server = NULL;
    char *error = NULL;
    /* An architecture stated, so the boot reaches the artifact. */
    pie_status status = pie_server_start("/nonexistent.zt", "{\"arch\": \"qwen35.poem\"}", &server, &error);
    if (status == PIE_OK || server != NULL || error == NULL) {
        fprintf(stderr, "a missing artifact booted\n");
        return 1;
    }
    if (strstr(error, "/nonexistent.zt") == NULL) return fail("a missing artifact, refused for another reason", status, error);
    printf("refused (%d): %s\n", (int)status, error);
    pie_string_free(error);
    error = NULL;

    status = pie_server_start(NULL, NULL, &server, &error);
    if (status != PIE_ERR_INVALID_ARGUMENT) return fail("a NULL artifact", status, error);
    pie_string_free(error);
    error = NULL;

    const char *arch = getenv("PIE_ARCH");
    const char *args = getenv("PIE_ARGS");
    if (argc > 1 && arch == NULL) {
        fprintf(stderr, "PIE_ARCH names the architecture the models were imported for\n");
        return 2;
    }
    char config[4096];
    if (argc > 1) {
        int n = snprintf(config, sizeof config, "{\"budget_device\": \"1GiB\", \"arch\": \"%s\", \"args\": %s}", arch,
                         args ? args : "null");
        if (n < 0 || (size_t)n >= sizeof config) {
            fprintf(stderr, "PIE_ARCH and PIE_ARGS do not fit the config\n");
            return 2;
        }
    }

    for (int i = 1; i < argc; i++) {
        printf("boot %d: %s\ndevice bytes before boot: %lld\n", i, argv[i], device_bytes());
        double start = now();
        status = pie_server_start(argv[i], config, &server, &error);
        if (status != PIE_OK) return fail("boot", status, error);
        printf("booted in %.2f s: %s\n", now() - start, pie_server_summary(server));
        printf("device bytes serving: %lld\n", device_bytes());

        uint32_t session = 0;
        status = pie_server_open_session(server, &session, &error);
        if (status != PIE_OK) return fail("session", status, error);
        printf("session %u\n", session);
        pie_server_close_session(server, session);

        pie_server_shutdown(server);
        status = pie_server_open_session(server, &session, &error);
        if (status != PIE_ERR_SHUT_DOWN) return fail("a session after shutdown", status, error);
        pie_string_free(error);
        error = NULL;
        pie_server_free(server);
        server = NULL;
        printf("shut down; device bytes after: %lld\n", device_bytes());
    }
    return 0;
}
