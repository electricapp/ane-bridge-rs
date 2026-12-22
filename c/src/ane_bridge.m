/* ane_bridge.m — Core implementation. See ane_bridge.h for the contract. */
#import "ane_bridge.h"
#import "ane_private.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <assert.h>
#import <errno.h>
#import <fcntl.h>
#import <pthread.h>
#import <stdatomic.h>
#import <stdlib.h>
#import <string.h>
#import <sys/file.h>
#import <time.h>
#import <unistd.h>

#define ANE_BRIDGE_VERSION "0.1.0"

/* ============================================================
 * Thread-local last error
 * ============================================================ */

static pthread_key_t g_err_key;
static pthread_once_t g_err_once = PTHREAD_ONCE_INIT;
static void err_destructor(void* p) {
    free(p);
}
static void err_key_init(void) {
    pthread_key_create(&g_err_key, err_destructor);
}

__attribute__((format(printf, 1, 2))) static void set_last_error(const char* fmt, ...) {
    pthread_once(&g_err_once, err_key_init);
    char* buf = (char*)malloc(1024);
    if (!buf) {
        return;
    }
    va_list ap; // NOLINT(cppcoreguidelines-init-variables): va_list is initialized by va_start
    va_start(ap, fmt);
    /* `fmt` is forwarded from a checked vararg wrapper, not attacker input;
     * the format attribute above validates call sites. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wformat-nonliteral"
    vsnprintf(buf, 1024, fmt, ap);
#pragma clang diagnostic pop
    va_end(ap);
    char* prev = (char*)pthread_getspecific(g_err_key);
    if (prev) {
        free(prev);
    }
    pthread_setspecific(g_err_key, buf);
}

static void clear_last_error(void) {
    pthread_once(&g_err_once, err_key_init);
    char* prev = (char*)pthread_getspecific(g_err_key);
    if (prev) {
        free(prev);
        pthread_setspecific(g_err_key, NULL);
    }
}

const char* ane_last_error(void) {
    pthread_once(&g_err_once, err_key_init);
    const char* s = (const char*)pthread_getspecific(g_err_key);
    return s ? s : "";
}

const char* ane_bridge_version(void) {
    return ANE_BRIDGE_VERSION;
}

/* Format an NSError (plus any `NSUnderlyingErrorKey`) into the
 * thread-local last-error string, prefixed by `phase` (e.g. "compile
 * failed"). The underlying error carries the failure *kind*, so
 * surfacing both tells the caller whether the model is broken or just
 * not ANE-compatible. */
static void set_phase_error(const char* phase, NSError* e) {
    NSError* under = e ? e.userInfo[NSUnderlyingErrorKey] : nil;
    const char* desc = e ? [[e localizedDescription] UTF8String] : "<no NSError>";
    const char* udesc = under ? [[under localizedDescription] UTF8String] : NULL;
    if (udesc) {
        set_last_error("%s: %s | underlying: %s", phase, desc, udesc);
    } else {
        set_last_error("%s: %s", phase, desc);
    }
}

/* ============================================================
 * Dtype
 * ============================================================ */

size_t ane_dtype_size(AneDtype dt) {
    switch (dt) {
    case ANE_DTYPE_FP32:
        return 4;
    case ANE_DTYPE_FP16:
        return 2;
    case ANE_DTYPE_INT32:
        return 4;
    case ANE_DTYPE_INT64:
        return 8;
    case ANE_DTYPE_UINT8:
    case ANE_DTYPE_INT8:
        return 1;
    }
    return 0;
}

/* ============================================================
 * IOSurface helpers
 * ============================================================ */

static IOSurfaceRef make_surface(size_t bytes) {
    size_t W = 0;
    size_t H = 0;
    if (bytes == 0) {
        W = 1;
        H = 1;
    } else if (bytes <= 16384) {
        /* Single row: BytesPerRow alignment is irrelevant with H == 1 (there
         * are no inter-row gaps), so an exact-width 1xN surface is contiguous. */
        W = bytes;
        H = 1;
    } else {
        /* Multi-row: pin the row width to 4096 (page-aligned, so IOSurface
         * never rounds BytesPerRow up and inserts inter-row padding that would
         * break the ANE's linear read of the first b->nbytes bytes) and pad the
         * height. The earlier "largest power-of-two divisor" width could
         * collapse below 64 bytes for sizes with few factors of two (e.g. a
         * large prime) — risking exactly that row-alignment padding, plus a
         * pathologically tall surface. Trailing bytes of the last row are
         * unused; b->nbytes tracks the logical size. */
        W = 4096;
        H = (bytes + W - 1) / W;
    }
    /* W*H == bytes for an exact tiling, and >= bytes when the last row is
     * padded; either way it covers the logical payload. */
    size_t alloc = W * H;
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id)kIOSurfaceWidth:
            @(W), // NOLINT(readability-redundant-parentheses): @() boxing requires parens
        (id)kIOSurfaceHeight:
            @(H), // NOLINT(readability-redundant-parentheses): @() boxing requires parens
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow:
            @(W), // NOLINT(readability-redundant-parentheses): @() boxing requires parens
        (id)kIOSurfaceAllocSize:
            @(alloc), // NOLINT(readability-redundant-parentheses): @() boxing requires parens
        (id)kIOSurfacePixelFormat: @0,
    });
}

/* `_ANEClient` is constructed identically everywhere: alloc +
 * `initWithRestrictedAccessAllowed:YES`, returning a +1 owned reference
 * the caller is responsible for releasing. Centralize the objc_msgSend
 * cast so the eight construction sites cannot drift. */
static id make_ane_client(void) NS_RETURNS_RETAINED {
    // NOLINTNEXTLINE(clang-analyzer-osx.cocoa.RetainCount): analyzer can't track the +1 through the objc_msgSend cast; function returns +1 (NS_RETURNS_RETAINED)
    return ((id(*)(id, SEL, BOOL))objc_msgSend)(
        [g_AneClientCls alloc], sel_getUid("initWithRestrictedAccessAllowed:"), YES);
}

/* ============================================================
 * Buffer
 * ============================================================ */

struct AneBuffer {
    IOSurfaceRef surface;
    id wrapper; /* _ANEIOSurfaceObject */
    size_t nbytes;
    /* The IOSurface flags from the most recent `ane_buffer_lock`; replayed
     * in `ane_buffer_unlock` because IOSurfaceUnlock needs the same mask
     * that was passed to IOSurfaceLock. Single-slot by design — callers
     * must not nest two locks of differing access modes on the same
     * buffer. The Rust wrapper enforces this via `&mut Buffer` on
     * `Buffer::lock`. */
    int last_lock_flags;
};

AneStatus ane_buffer_create(size_t nbytes, AneBuffer** out) {
    clear_last_error();
    if (!out) {
        set_last_error("ane_buffer_create: null out");
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load()) {
        set_last_error("AppleNeuralEngine framework not loadable");
        return ANE_ERR_UNSUPPORTED;
    }
    AneBuffer* b = (AneBuffer*)calloc(1, sizeof(AneBuffer));
    if (!b) {
        set_last_error("oom");
        return ANE_ERR_OOM;
    }

    /* `make_surface` builds an NSDictionary and several NSNumber boxed
     * literals; `objectWithIOSurface:` returns an autoreleased wrapper.
     * Without an enclosing pool — common on Rust worker threads that
     * don't run a Cocoa runloop — those objects accumulate in some
     * outer pool that may never drain. Wrap the whole body so we
     * deterministically drop them before returning. The pieces we
     * intend to keep (`b->surface` via CFRetain, `b->wrapper` via
     * explicit retain) survive the drain. */
    @autoreleasepool {
        b->surface = make_surface(nbytes);
        if (!b->surface) {
            free(b);
            set_last_error("IOSurfaceCreate failed");
            return ANE_ERR_OOM;
        }
        b->wrapper = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            g_AneIOSurfaceCls, sel_getUid("objectWithIOSurface:"), b->surface);
        if (!b->wrapper) {
            CFRelease(b->surface);
            free(b);
            set_last_error("_ANEIOSurfaceObject wrap failed");
            return ANE_ERR_INTERNAL;
        }
        [b->wrapper retain];
        b->nbytes = nbytes;
        *out = b;
    }
    return ANE_OK;
}

void ane_buffer_release(AneBuffer* b) {
    if (!b) {
        return;
    }
    if (b->wrapper) {
        [b->wrapper release];
    }
    if (b->surface) {
        CFRelease(b->surface);
    }
    free(b);
}

AneStatus ane_buffer_lock(AneBuffer* b, AneBufferAccess access, void** out_ptr) {
    clear_last_error();
    if (!b || !out_ptr) {
        set_last_error("null arg");
        return ANE_ERR_INVALID_ARG;
    }
    uint32_t flags = 0;
    if (access == ANE_LOCK_READ) {
        flags = kIOSurfaceLockReadOnly;
    } else if (access == ANE_LOCK_WRITE_NOSYNC) {
        flags = kIOSurfaceLockAvoidSync;
    }
    if (IOSurfaceLock(b->surface, (IOSurfaceLockOptions)flags, NULL) != kIOReturnSuccess) {
        set_last_error("IOSurfaceLock failed");
        return ANE_ERR_INTERNAL;
    }
    b->last_lock_flags = (int)flags;
    *out_ptr = IOSurfaceGetBaseAddress(b->surface);
    return ANE_OK;
}

AneStatus ane_buffer_unlock(AneBuffer* b) {
    clear_last_error();
    if (!b) {
        return ANE_ERR_INVALID_ARG;
    }
    /* Replay the lock flags, but strip kIOSurfaceLockAvoidSync: a write made
     * under ANE_LOCK_WRITE_NOSYNC skips the read-side cache maintenance on
     * *lock* (the dominant cost), yet its writes must still be published to
     * the device on *unlock*. Avoiding sync on unlock too would leave CPU
     * writes stranded in cache, invisible to an ANE that later DMA-reads the
     * buffer. The kIOSurfaceLockReadOnly bit (the only other flag we set) is
     * preserved so a read lock stays non-dirtying. */
    uint32_t flags = (uint32_t)b->last_lock_flags & ~kIOSurfaceLockAvoidSync;
    if (IOSurfaceUnlock(b->surface, (IOSurfaceLockOptions)flags, NULL) != kIOReturnSuccess) {
        set_last_error("IOSurfaceUnlock failed");
        return ANE_ERR_INTERNAL;
    }
    return ANE_OK;
}

size_t ane_buffer_nbytes(const AneBuffer* b) {
    return b ? b->nbytes : 0;
}
uint32_t ane_buffer_iosurface_id(const AneBuffer* b) {
    return (b && b->surface) ? IOSurfaceGetID(b->surface) : 0;
}

/* ============================================================
 * Model schema
 * ============================================================ */

/* One input or output of a procedure. */
typedef struct {
    AneTensorSpec spec; /* the public view; `spec.shape` points at `shape` below */
    int64_t shape[5];
    size_t batches;
    size_t depth;
    size_t planes; /* channels / interleave */
    size_t height;
    size_t row_nbytes; /* one row, without its padding */
    size_t nbytes;     /* the dense tensor: every row, without padding */
} Port;

typedef struct {
    Port* ports;
    int32_t count;
    /* The number `_ANERequest` knows each port by. Ports are numbered across the
     * whole model, so these start at 0 only in the first procedure. */
    NSArray* symbols;
} PortList;

typedef struct {
    PortList inputs;
    PortList outputs;
    /* Always empty: the _ANE compile path rejects state ops. See ane_state.m. */
    PortList states;
} Procedure;

struct AneModel {
    /* The MIL and weights the program was built from. Kept alive in case the
     * framework holds an unretained reference; never read by the bridge. File
     * contents are memory-mapped, so this costs address space, not memory. */
    NSArray* sources;
    id descriptor;
    id in_memory_model;
    id xpc_model; /* `_ANEModel` from `+modelWithCacheURLIdentifier:` — NSSecureCoding-conformant;
                     used for XPC-bound paths like chain dispatch. */
    id client;
    bool is_secondary_instance; /* shares in_memory_model with its source, which unloads it */
    /* `Model` is `Send + Sync` on the Rust side, so the two fields that change
     * after open are atomic. Every other field is written once, before the
     * model is published. */
    atomic_uint perf_stats_mask;
    atomic_bool loaded; /* true from a successful load until the unload */
    NSString* hex_id;   /* content hash of MIL + weights; the compile cache key */
    AneQoS compile_qos;
    bool cache_hit;

    Procedure* procs; /* procs[0] is "main" */
    int32_t num_procs;
};

/* The framework reports dtypes by name. Returns 0 for a name we do not support
 * or a value that is not a string. */
static AneDtype parse_dtype_string(id s) {
    if ([s isKindOfClass:[NSString class]]) {
        NSString* ns = (NSString*)s;
        if ([ns isEqualToString:@"Float32"]) {
            return ANE_DTYPE_FP32;
        }
        if ([ns isEqualToString:@"Float16"]) {
            return ANE_DTYPE_FP16;
        }
        if ([ns isEqualToString:@"Int32"]) {
            return ANE_DTYPE_INT32;
        }
        if ([ns isEqualToString:@"Int64"]) {
            return ANE_DTYPE_INT64;
        }
        if ([ns isEqualToString:@"UInt8"]) {
            return ANE_DTYPE_UINT8;
        }
        if ([ns isEqualToString:@"Int8"]) {
            return ANE_DTYPE_INT8;
        }
    }
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): 0 is the documented "unknown dtype" sentinel
    return (AneDtype)0;
}

/* Copy a tensor name, without the "@output" suffix the framework appends, so
 * users see the name the MIL declared. */
static char* copy_port_name(NSString* name) {
    if ([name hasSuffix:@"@output"]) {
        name = [name substringToIndex:name.length - 7];
    }
    const char* utf8 = [name UTF8String];
    return utf8 ? strdup(utf8) : NULL;
}

/* `dict[key]`, or nil if `dict` is not a dictionary. */
static id lookup(id dict, NSString* key) {
    return [dict isKindOfClass:[NSDictionary class]] ? ((NSDictionary*)dict)[key] : nil;
}

/* Read a positive integer. False if it is missing, not a number, or below 1. */
static bool read_positive(NSDictionary* entry, NSString* key, size_t* out) {
    id value = entry[key];
    if (![value isKindOfClass:[NSNumber class]]) {
        return false;
    }
    long long n = [(NSNumber*)value longLongValue];
    if (n < 1) {
        return false;
    }
    *out = (size_t)n;
    return true;
}

/* True if `count` items of `stride` bytes fit in `limit` bytes. */
static bool fits(size_t count, size_t stride, size_t limit) {
    size_t total = 0;
    return !__builtin_mul_overflow(count, stride, &total) && total <= limit;
}

/* Read the strides and check that they nest: rows fit in planes, planes in
 * depth slices, slices in batches. From here on every element of the tensor is
 * known to lie inside `surface_nbytes`, and no size below it can overflow. */
static AneStatus parse_layout(NSDictionary* entry, const Port* port, AneTensorLayout* layout) {
    if (!read_positive(entry, @"RowStride", &layout->row_stride) ||
        !read_positive(entry, @"PlaneStride", &layout->plane_stride) ||
        !read_positive(entry, @"DepthStride", &layout->depth_stride) ||
        !read_positive(entry, @"BatchStride", &layout->batch_stride)) {
        set_last_error("port has a missing or non-positive stride");
        return ANE_ERR_INTERNAL;
    }
    if (port->row_nbytes > layout->row_stride ||
        !fits(port->height, layout->row_stride, layout->plane_stride) ||
        !fits(port->planes, layout->plane_stride, layout->depth_stride) ||
        !fits(port->depth, layout->depth_stride, layout->batch_stride) ||
        __builtin_mul_overflow(port->batches, layout->batch_stride, &layout->surface_nbytes)) {
        set_last_error("port has overlapping or overflowing strides");
        return ANE_ERR_INTERNAL;
    }
    return ANE_OK;
}

/* Parse one LiveInputList / LiveOutputList entry. The dictionary comes from a
 * private framework that may change shape, so nothing in it is trusted: every
 * value is type-checked before it is sent a message. */
static AneStatus parse_port(id entry_id, Port* port) {
    if (![entry_id isKindOfClass:[NSDictionary class]]) {
        set_last_error("port is not a dictionary");
        return ANE_ERR_INTERNAL;
    }
    NSDictionary* entry = (NSDictionary*)entry_id;
    id name = entry[@"Name"];
    id type = entry[@"Type"];
    size_t width = 0;
    size_t channels = 0;
    size_t interleave = 0;
    if (![name isKindOfClass:[NSString class]] || !type ||
        !read_positive(entry, @"Batches", &port->batches) ||
        !read_positive(entry, @"Depth", &port->depth) ||
        !read_positive(entry, @"Channels", &channels) ||
        !read_positive(entry, @"Interleave", &interleave) ||
        !read_positive(entry, @"Height", &port->height) ||
        !read_positive(entry, @"Width", &width)) {
        set_last_error("port has a missing, mistyped or non-positive Name, Type or dimension");
        return ANE_ERR_INTERNAL;
    }
    AneDtype dtype = parse_dtype_string(type);
    if (dtype == 0) {
        set_last_error("port has an unsupported dtype");
        return ANE_ERR_UNSUPPORTED;
    }
    if (channels % interleave != 0) {
        set_last_error("port interleaves %zu channels by %zu", channels, interleave);
        return ANE_ERR_UNSUPPORTED;
    }
    port->planes = channels / interleave;
    port->spec.layout.interleave = interleave;
    if (__builtin_mul_overflow(width, interleave, &port->row_nbytes) ||
        __builtin_mul_overflow(port->row_nbytes, ane_dtype_size(dtype), &port->row_nbytes)) {
        set_last_error("port has a row size that overflows");
        return ANE_ERR_INTERNAL;
    }
    AneStatus s = parse_layout(entry, port, &port->spec.layout);
    if (s != ANE_OK) {
        return s;
    }
    port->nbytes = port->batches * port->depth * port->planes * port->height * port->row_nbytes;

    int32_t rank = 0;
    port->shape[rank++] = (int64_t)port->batches;
    if (port->depth > 1) {
        port->shape[rank++] = (int64_t)port->depth;
    }
    port->shape[rank++] = (int64_t)channels;
    port->shape[rank++] = (int64_t)port->height;
    port->shape[rank++] = (int64_t)width;
    port->spec.name = copy_port_name((NSString*)name);
    port->spec.dtype = dtype;
    port->spec.rank = rank;
    port->spec.shape = port->shape;
    return ANE_OK;
}

static void free_port_list(PortList* list) {
    for (int32_t i = 0; i < list->count; i++) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr): drop the public view's const; we strdup'd it
        free((void*)(uintptr_t)list->ports[i].spec.name);
    }
    free(list->ports);
    [list->symbols release];
    *list = (PortList){0};
}

/* Parse a whole list, or fail. The caller frees `out` in either case. */
static AneStatus parse_port_list(id list_id, PortList* out) {
    if (![list_id isKindOfClass:[NSArray class]]) {
        set_last_error("LiveInputList/LiveOutputList missing or not an array");
        return ANE_ERR_INTERNAL;
    }
    NSArray* list = (NSArray*)list_id;
    out->ports = (Port*)calloc(list.count + 1, sizeof(Port));
    if (!out->ports) {
        set_last_error("oom");
        return ANE_ERR_OOM;
    }
    out->count = (int32_t)list.count;
    for (int32_t i = 0; i < out->count; i++) {
        AneStatus s = parse_port(list[(NSUInteger)i], &out->ports[i]);
        if (s != ANE_OK) {
            return s;
        }
    }
    return ANE_OK;
}

/* Attach the framework's numbering to a parsed list. */
static AneStatus parse_symbols(id symbols, PortList* list) {
    if (![symbols isKindOfClass:[NSArray class]] ||
        [(NSArray*)symbols count] != (NSUInteger)list->count) {
        set_last_error("ANEFModelProcedures does not number every port");
        return ANE_ERR_INTERNAL;
    }
    list->symbols = [(NSArray*)symbols copy];
    return ANE_OK;
}

static AneStatus parse_procedure(id ports, id numbering, Procedure* proc) {
    AneStatus s = parse_port_list(lookup(ports, @"LiveInputList"), &proc->inputs);
    if (s == ANE_OK) {
        s = parse_port_list(lookup(ports, @"LiveOutputList"), &proc->outputs);
    }
    if (s == ANE_OK) {
        s = parse_symbols(lookup(numbering, @"ANEFModelInputSymbolIndexArray"), &proc->inputs);
    }
    if (s == ANE_OK) {
        s = parse_symbols(lookup(numbering, @"ANEFModelOutputSymbolIndexArray"), &proc->outputs);
    }
    return s;
}

static void free_procedures(AneModel* m) {
    for (int32_t p = 0; p < m->num_procs; p++) {
        free_port_list(&m->procs[p].inputs);
        free_port_list(&m->procs[p].outputs);
    }
    free(m->procs);
    m->procs = NULL;
    m->num_procs = 0;
}

/* Fill `m->procs` from the framework's `modelAttributes`, the single source of
 * truth for the schema. On failure the caller still owns `m->procs`. */
static AneStatus parse_schema(id attributes, AneModel* m) {
    /* Two lists with one entry per procedure: the ports, and their numbering. */
    id ports = lookup(attributes, @"NetworkStatusList");
    id numbering = lookup(lookup(attributes, @"ANEFModelDescription"), @"ANEFModelProcedures");
    if (![ports isKindOfClass:[NSArray class]] || ![numbering isKindOfClass:[NSArray class]] ||
        [(NSArray*)ports count] == 0 || [(NSArray*)ports count] != [(NSArray*)numbering count]) {
        set_last_error("modelAttributes does not describe the model's procedures");
        return ANE_ERR_INTERNAL;
    }
    NSUInteger count = [(NSArray*)ports count];
    m->procs = (Procedure*)calloc(count, sizeof(Procedure));
    if (!m->procs) {
        set_last_error("oom");
        return ANE_ERR_OOM;
    }
    m->num_procs = (int32_t)count;
    for (NSUInteger p = 0; p < count; p++) {
        AneStatus s = parse_procedure(((NSArray*)ports)[p], ((NSArray*)numbering)[p], &m->procs[p]);
        if (s != ANE_OK) {
            return s;
        }
    }
    return ANE_OK;
}

static AneStatus parse_loaded_schema(AneModel* m) {
    return parse_schema(
        ((id(*)(id, SEL))objc_msgSend)(m->in_memory_model, sel_getUid("modelAttributes")), m);
}

static bool is_unpadded(const Port* port) {
    return port->spec.layout.surface_nbytes == port->nbytes;
}

/* Where the `row`-th row of the dense tensor starts in the surface. */
static size_t row_offset(const Port* port, size_t row) {
    const AneTensorLayout* l = &port->spec.layout;
    size_t h = row % port->height;
    row /= port->height;
    size_t p = row % port->planes;
    row /= port->planes;
    size_t d = row % port->depth;
    size_t n = row / port->depth;
    return (n * l->batch_stride) + (d * l->depth_stride) + (p * l->plane_stride) +
           (h * l->row_stride);
}

/* Copy a dense tensor into its padded surface. */
static void scatter(const Port* port, uint8_t* surface, const uint8_t* dense) {
    if (is_unpadded(port)) {
        memcpy(surface, dense, port->nbytes);
        return;
    }
    for (size_t row = 0; row < port->nbytes / port->row_nbytes; row++) {
        memcpy(surface + row_offset(port, row), dense + (row * port->row_nbytes), port->row_nbytes);
    }
}

/* Copy a padded surface out into a dense tensor. */
static void gather(const Port* port, uint8_t* dense, const uint8_t* surface) {
    if (is_unpadded(port)) {
        memcpy(dense, surface, port->nbytes);
        return;
    }
    for (size_t row = 0; row < port->nbytes / port->row_nbytes; row++) {
        memcpy(dense + (row * port->row_nbytes), surface + row_offset(port, row), port->row_nbytes);
    }
}

/* ============================================================
 * Model open
 *
 * Every entry point validates its arguments, builds the framework's model
 * object, and hands it to the same steps. Each step sets the last error on
 * failure; the entry point then closes the half-open model.
 * ============================================================ */

static NSString* const WEIGHT_ROOT = @"@model_path/";

/* The part of a weight name below "@model_path/", or nil if the name is not a
 * plain path under it. The result is safe to append to a directory. */
static NSString* weight_relative_path(NSString* name) {
    if (![name hasPrefix:WEIGHT_ROOT]) {
        return nil;
    }
    NSString* path = [name substringFromIndex:WEIGHT_ROOT.length];
    // NOLINTNEXTLINE(cppcoreguidelines-init-variables): fast-enumeration loop variable is bound by the `in` clause
    for (NSString* part in [path componentsSeparatedByString:@"/"]) {
        if (part.length == 0 || [part isEqualToString:@"."] || [part isEqualToString:@".."]) {
            return nil;
        }
    }
    return path;
}

/* Load a blob given either by path or by bytes. Files are memory-mapped: a
 * model holds its weights open for as long as it lives, and reading them in
 * would cost their full size in memory for all that time. */
static AneStatus load_blob(const char* path, const void* bytes, size_t nbytes, NSData** out) {
    if (!path) {
        if (!bytes || nbytes == 0) {
            set_last_error("blob has neither a path nor bytes");
            return ANE_ERR_INVALID_ARG;
        }
        *out = [NSData dataWithBytes:bytes length:nbytes];
        return ANE_OK;
    }
    NSString* file = [NSString stringWithUTF8String:path];
    if (!file) {
        set_last_error("path is not valid UTF-8");
        return ANE_ERR_INVALID_ARG;
    }
    NSError* e = nil;
    *out = [NSData dataWithContentsOfFile:file options:NSDataReadingMappedIfSafe error:&e];
    if (!*out) {
        set_phase_error("failed to read file", e);
        return ANE_ERR_IO;
    }
    return ANE_OK;
}

/* Build the framework's weights dictionary: name -> {offset, data}. */
static AneStatus load_weights(const AneWeightEntry* entries, int32_t count, NSDictionary** out) {
    if (count < 0 || (count > 0 && !entries)) {
        set_last_error("weights: null entries");
        return ANE_ERR_INVALID_ARG;
    }
    NSMutableDictionary* weights = [NSMutableDictionary dictionary];
    for (int32_t i = 0; i < count; i++) {
        NSString* name = entries[i].name ? [NSString stringWithUTF8String:entries[i].name] : nil;
        if (!name || !weight_relative_path(name)) {
            set_last_error("weight %d: name must be a path under \"@model_path/\"", i);
            return ANE_ERR_INVALID_ARG;
        }
        if (weights[name]) {
            set_last_error("weight %d: name \"%s\" is used twice", i, entries[i].name);
            return ANE_ERR_INVALID_ARG;
        }
        NSData* data = nil;
        AneStatus s = load_blob(entries[i].path, entries[i].bytes, entries[i].nbytes, &data);
        if (s != ANE_OK) {
            return s;
        }
        weights[name] = @{@"offset": @0, @"data": data};
    }
    *out = weights;
    return ANE_OK;
}

static AneStatus create_model(AneQoS qos, AneModel** out) {
    AneModel* m = (AneModel*)calloc(1, sizeof(AneModel));
    if (!m) {
        set_last_error("oom");
        return ANE_ERR_OOM;
    }
    m->compile_qos = qos ? qos : ANE_QOS_DEFAULT;
    m->client = make_ane_client();
    if (!m->client) {
        free(m);
        set_last_error("_ANEClient init failed");
        return ANE_ERR_INTERNAL;
    }
    *out = m;
    return ANE_OK;
}

/* Build the in-memory program object. Cheap: nothing is compiled yet. */
static AneStatus create_program(AneModel* m, NSData* mil, NSDictionary* weights, bool is_mil) {
    m->sources = [@[mil, weights] retain];
    id descriptor = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
        g_AneDescriptorCls, sel_getUid("modelWithMILText:weights:optionsPlist:"), mil, weights,
        nil);
    SEL legacy = sel_getUid("modelWithNetworkDescription:weights:optionsPlist:");
    if (!descriptor && !is_mil && [g_AneDescriptorCls respondsToSelector:legacy]) {
        descriptor = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(g_AneDescriptorCls, legacy, mil,
                                                                   weights, nil);
    }
    if (!descriptor) {
        set_last_error("_ANEInMemoryModelDescriptor creation failed");
        return ANE_ERR_COMPILE;
    }
    m->descriptor = [descriptor retain];
    m->in_memory_model = [((id(*)(Class, SEL, id))objc_msgSend)(
        g_AneInMemoryCls, sel_getUid("inMemoryModelWithDescriptor:"), descriptor) retain];
    if (!m->in_memory_model) {
        set_last_error("_ANEInMemoryModel creation failed");
        return ANE_ERR_COMPILE;
    }
    id hex_id =
        ((id(*)(id, SEL))objc_msgSend)(m->in_memory_model, sel_getUid("hexStringIdentifier"));
    if (![hex_id isKindOfClass:[NSString class]] || [(NSString*)hex_id length] < 2) {
        set_last_error("_ANEInMemoryModel has no hexStringIdentifier");
        return ANE_ERR_INTERNAL;
    }
    m->hex_id = [(NSString*)hex_id retain];
    return ANE_OK;
}

/* Whether aned already holds this program compiled. `compiledModelExists` is
 * private: if a future macOS drops it, we compile every time. */
static bool is_compiled(const AneModel* m) {
    SEL exists = sel_getUid("compiledModelExists");
    return [m->in_memory_model respondsToSelector:exists] &&
           ((BOOL(*)(id, SEL))objc_msgSend)(m->in_memory_model, exists);
}

/* Put one input where the compiler looks for it. A blob that came from a file is
 * copied by the file system, which on APFS shares the blocks instead of writing
 * them again. */
static AneStatus place_input(NSString* path, const char* source, NSData* data) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSError* e = nil;
    BOOL ok = [fm createDirectoryAtPath:[path stringByDeletingLastPathComponent]
            withIntermediateDirectories:YES
                             attributes:nil
                                  error:&e];
    if (ok && source) {
        NSString* file = [NSString stringWithUTF8String:source];
        assert(file); /* load_blob read it by this name */
        ok = [fm copyItemAtPath:[file stringByResolvingSymlinksInPath] toPath:path error:&e];
    } else if (ok) {
        ok = [data writeToFile:path options:NSDataWritingAtomic error:&e];
    }
    if (!ok) {
        set_phase_error("failed to write compiler input", e);
        return ANE_ERR_IO;
    }
    return ANE_OK;
}

static AneStatus place_inputs(NSString* dir, const AneModelOpenOptionsEx* opts, NSData* mil,
                              NSDictionary* weights) {
    const char* mil_path = opts->mil_path;
    AneStatus s = place_input([dir stringByAppendingPathComponent:@"model.mil"], mil_path, mil);
    for (int32_t i = 0; s == ANE_OK && i < opts->n_weights; i++) {
        const AneWeightEntry* entry = &opts->weights[i];
        NSString* name = [NSString stringWithUTF8String:entry->name];
        NSString* relative = name ? weight_relative_path(name) : nil;
        assert(relative); /* load_weights checked every name */
        NSString* path = [dir stringByAppendingPathComponent:relative];
        s = place_input(path, entry->path, weights[name][@"data"]);
    }
    return s;
}

/* Compile from NSTemporaryDirectory()/<hex_id>/, which the compiler both reads
 * its inputs from and writes its outputs to. aned caches the result, so the
 * directory is only needed while the compiler runs. */
static AneStatus compile_in_temp_dir(AneModel* m, const AneModelOpenOptionsEx* opts, NSData* mil,
                                     NSDictionary* weights) {
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* dir = [NSTemporaryDirectory() stringByAppendingPathComponent:m->hex_id];
    [fm removeItemAtPath:dir error:nil]; /* left behind if a compile was killed */
    AneStatus s = place_inputs(dir, opts, mil, weights);
    if (s == ANE_OK) {
        NSError* e = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
            m->in_memory_model, sel_getUid("compileWithQoS:options:error:"),
            (unsigned int)m->compile_qos, @{}, &e);
        if (!ok) {
            set_phase_error("compile failed", e);
            s = ANE_ERR_COMPILE;
        }
    }
    [fm removeItemAtPath:dir error:nil];
    return s;
}

/* Take the lock that serializes compiles of one program across threads and
 * processes, which would otherwise share — and each delete — one directory.
 * Closing the descriptor releases it, even if the process dies. Lock files are
 * never removed, so programs share 256 of them, by the first byte of the hash. */
static int lock_compile(NSString* hex_id) {
    NSString* name = [NSString stringWithFormat:@"ane-bridge-%@.lock", [hex_id substringToIndex:2]];
    NSString* path = [NSTemporaryDirectory() stringByAppendingPathComponent:name];
    int fd = open([path fileSystemRepresentation], O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    while (fd >= 0 && flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

/* Compile unless aned has the program cached: a compile can take tens of
 * seconds and would reproduce the cached result. */
static AneStatus compile_once(AneModel* m, const AneModelOpenOptionsEx* opts, NSData* mil,
                              NSDictionary* weights) {
    m->cache_hit = is_compiled(m);
    if (m->cache_hit) {
        return ANE_OK;
    }
    int lock = lock_compile(m->hex_id);
    if (lock < 0) {
        set_last_error("failed to lock the compile directory: errno %d", errno);
        return ANE_ERR_IO;
    }
    /* Someone else may have compiled it while we waited for the lock. */
    m->cache_hit = is_compiled(m);
    AneStatus s = m->cache_hit ? ANE_OK : compile_in_temp_dir(m, opts, mil, weights);
    close(lock);
    return s;
}

/* An `_ANEInMemoryModel` loads and unloads itself; an `_ANEModel` opened from a
 * file goes through the client. Both pairs of selectors take the same QoS. */
static AneStatus load_program(AneModel* m) {
    SEL own = sel_getUid("loadWithQoS:options:error:");
    unsigned int qos = (unsigned int)m->compile_qos;
    NSError* e = nil;
    BOOL ok = NO;
    if ([m->in_memory_model respondsToSelector:own]) {
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(m->in_memory_model, own,
                                                                           qos, @{}, &e);
    } else {
        ok = ((BOOL(*)(id, SEL, id, id, unsigned int, NSError**))objc_msgSend)(
            m->client, sel_getUid("loadModel:options:qos:error:"), m->in_memory_model, @{}, qos,
            &e);
    }
    if (!ok) {
        set_phase_error("load failed", e);
        return ANE_ERR_LOAD;
    }
    atomic_store(&m->loaded, true);
    return ANE_OK;
}

static AneStatus unload_program(AneModel* m) {
    /* Whoever flips `loaded` does the unload, so it happens at most once. */
    if (!atomic_exchange(&m->loaded, false)) {
        set_last_error("model is not loaded");
        return ANE_ERR_INVALID_ARG;
    }
    SEL own = sel_getUid("unloadWithQoS:error:");
    unsigned int qos = (unsigned int)m->compile_qos;
    NSError* e = nil;
    BOOL ok = NO;
    if ([m->in_memory_model respondsToSelector:own]) {
        ok = ((BOOL(*)(id, SEL, unsigned int, NSError**))objc_msgSend)(m->in_memory_model, own, qos,
                                                                       &e);
    } else {
        ok = ((BOOL(*)(id, SEL, id, id, unsigned int, NSError**))objc_msgSend)(
            m->client, sel_getUid("unloadModel:options:qos:error:"), m->in_memory_model, @{}, qos,
            &e);
    }
    if (!ok) {
        set_phase_error("unload failed", e);
        return ANE_ERR_INTERNAL;
    }
    return ANE_OK;
}

/* Try to get the `_ANEModel` handle that chain dispatch sends to aned. aned
 * refuses unentitled processes, so failure is normal and leaves it nil. */
static void attach_xpc_model(AneModel* m) {
    SEL ctor = sel_getUid("modelWithCacheURLIdentifier:");
    if (![g_AneModelCls respondsToSelector:ctor]) {
        return;
    }
    id handle = ((id(*)(Class, SEL, id))objc_msgSend)(g_AneModelCls, ctor, m->hex_id);
    if (handle && ((BOOL(*)(id, SEL, id, id, unsigned int, NSError**))objc_msgSend)(
                      m->client, sel_getUid("loadModel:options:qos:error:"), handle, @{},
                      (unsigned int)m->compile_qos, NULL)) {
        m->xpc_model = [handle retain];
    }
}

AneStatus ane_model_open_ex(const AneModelOpenOptionsEx* opts, AneModel** out_model) {
    clear_last_error();
    if (!opts || !out_model) {
        set_last_error("ane_model_open_ex: null arg");
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load()) {
        set_last_error("AppleNeuralEngine framework not loadable");
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        NSData* mil = nil;
        NSDictionary* weights = nil;
        AneModel* m = NULL;
        AneStatus s = load_blob(opts->mil_path, opts->mil_bytes, opts->mil_nbytes, &mil);
        if (s == ANE_OK) {
            s = load_weights(opts->weights, opts->n_weights, &weights);
        }
        if (s == ANE_OK) {
            s = create_model(opts->compile_qos, &m);
        }
        if (s == ANE_OK) {
            s = create_program(m, mil, weights, opts->is_mil_model);
        }
        if (s == ANE_OK) {
            s = compile_once(m, opts, mil, weights);
        }
        if (s == ANE_OK) {
            s = load_program(m);
        }
        if (s == ANE_OK) {
            s = parse_loaded_schema(m);
        }
        if (s != ANE_OK) {
            ane_model_close(m);
            return s;
        }
        attach_xpc_model(m);
        *out_model = m;
        return ANE_OK;
    }
}

AneStatus ane_model_open(const AneModelOpenOptions* opts, AneModel** out_model) {
    clear_last_error();
    if (!opts || !out_model || !opts->mil_path || !opts->weights_path) {
        set_last_error("ane_model_open: null arg");
        return ANE_ERR_INVALID_ARG;
    }
    const AneWeightEntry weights = {
        .name = "@model_path/weights/weight.bin",
        .path = opts->weights_path,
    };
    const AneModelOpenOptionsEx ex = {
        .mil_path = opts->mil_path,
        .weights = &weights,
        .n_weights = 1,
        .compile_qos = opts->compile_qos,
        .is_mil_model = true,
    };
    return ane_model_open_ex(&ex, out_model);
}

/* `+[_ANEModel <ctor>]` with an optional third argument. Returns nil if the
 * argument is nil or this macOS lacks the constructor. */
static id file_model_with(const char* ctor, NSURL* url, NSString* key, id argument) {
    SEL s = sel_getUid(ctor);
    if (!argument || ![g_AneModelCls respondsToSelector:s]) {
        return nil;
    }
    return ((id(*)(Class, SEL, id, id, id))objc_msgSend)(g_AneModelCls, s, url, key, argument);
}

AneStatus ane_model_open_file_ex(const AneModelFileOpenOptionsEx* opts, AneModel** out_model) {
    clear_last_error();
    if (!opts || !out_model || !opts->base.model_url) {
        set_last_error("ane_model_open_file: null arg");
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneModelCls) {
        set_last_error("AppleNeuralEngine framework not loadable");
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        const AneModelFileOpenOptions* base = &opts->base;
        NSURL* url = ane_file_url(base->model_url);
        NSString* key =
            base->cache_key ? [NSString stringWithUTF8String:base->cache_key] : @"default";
        NSString* cache_id = base->cache_url_identifier
                                 ? [NSString stringWithUTF8String:base->cache_url_identifier]
                                 : nil;
        if (!url || !key || (base->cache_url_identifier && !cache_id)) {
            set_last_error("model path or key is not UTF-8, or names no file");
            return ANE_ERR_INVALID_ARG;
        }
        id program =
            file_model_with("modelAtURL:key:mpsConstants:", url, key, (id)opts->mps_constants_id);
        if (!program) {
            program = file_model_with("modelAtURL:key:modelAttributes:", url, key,
                                      (id)opts->model_attributes_id);
        }
        if (!program) {
            program = file_model_with(
                "modelAtURLWithCacheURLIdentifier:key:cacheURLIdentifier:", url, key, cache_id);
        }
        if (!program) {
            program = ((id(*)(Class, SEL, id, id))objc_msgSend)(
                g_AneModelCls, sel_getUid("modelAtURL:key:"), url, key);
        }
        if (!program) {
            set_last_error("_ANEModel creation failed");
            return ANE_ERR_LOAD;
        }
        AneModel* m = NULL;
        AneStatus s = create_model(base->compile_qos, &m);
        if (s != ANE_OK) {
            return s;
        }
        m->in_memory_model = [program retain];
        s = load_program(m);
        if (s == ANE_OK) {
            s = parse_loaded_schema(m);
        }
        if (s != ANE_OK) {
            ane_model_close(m);
            return s;
        }
        *out_model = m;
        return ANE_OK;
    }
}

AneStatus ane_model_open_file(const AneModelFileOpenOptions* opts, AneModel** out_model) {
    if (!opts) {
        return ane_model_open_file_ex(NULL, out_model);
    }
    const AneModelFileOpenOptionsEx ex = {.base = *opts};
    return ane_model_open_file_ex(&ex, out_model);
}

/* The real-time scheduling class is entered per-thread via
 * `ane_realtime_task_begin`/`_end`, not at open time, so these are
 * currently thin pass-throughs kept as distinct entry points for the
 * QoS wiring that will eventually differ. */
AneStatus ane_model_open_realtime(const AneModelOpenOptions* opts, AneModel** out_model) {
    return ane_model_open(opts, out_model);
}
AneStatus ane_model_open_realtime_ex(const AneModelOpenOptionsEx* opts, AneModel** out_model) {
    return ane_model_open_ex(opts, out_model);
}

void ane_model_close(AneModel* m) {
    if (!m) {
        return;
    }
    @autoreleasepool {
        if (atomic_load(&m->loaded) && !m->is_secondary_instance && unload_program(m) != ANE_OK) {
            (void)fprintf(stderr, "ane-bridge: %s\n", ane_last_error());
        }
        [m->in_memory_model release];
        [m->descriptor release];
        [m->xpc_model release];
        [m->client release];
        [m->hex_id release];
        [m->sources release];
        free_procedures(m);
        free(m);
    }
}

/* ============================================================
 * Model schema accessors
 * ============================================================ */

static const Procedure* proc_at(const AneModel* m, int32_t p) {
    return (m && p >= 0 && p < m->num_procs) ? &m->procs[p] : NULL;
}
static const Port* port_at(const PortList* list, int32_t i) {
    return (i >= 0 && i < list->count) ? &list->ports[i] : NULL;
}
static const Port* input_at(const AneModel* m, int32_t p, int32_t i) {
    const Procedure* proc = proc_at(m, p);
    return proc ? port_at(&proc->inputs, i) : NULL;
}
static const Port* output_at(const AneModel* m, int32_t p, int32_t i) {
    const Procedure* proc = proc_at(m, p);
    return proc ? port_at(&proc->outputs, i) : NULL;
}
static const Port* state_at(const AneModel* m, int32_t p, int32_t i) {
    const Procedure* proc = proc_at(m, p);
    return proc ? port_at(&proc->states, i) : NULL;
}
static const AneTensorSpec* spec_of(const Port* port) {
    return port ? &port->spec : NULL;
}
static size_t nbytes_of(const Port* port) {
    return port ? port->nbytes : 0;
}

int32_t ane_model_num_procedures(const AneModel* m) {
    return m ? m->num_procs : 0;
}
int32_t ane_model_num_inputs_for_procedure(const AneModel* m, int32_t p) {
    const Procedure* proc = proc_at(m, p);
    return proc ? proc->inputs.count : 0;
}
int32_t ane_model_num_outputs_for_procedure(const AneModel* m, int32_t p) {
    const Procedure* proc = proc_at(m, p);
    return proc ? proc->outputs.count : 0;
}
int32_t ane_model_num_states_for_procedure(const AneModel* m, int32_t p) {
    const Procedure* proc = proc_at(m, p);
    return proc ? proc->states.count : 0;
}
const AneTensorSpec* ane_model_input_spec_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return spec_of(input_at(m, p, i));
}
const AneTensorSpec* ane_model_output_spec_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return spec_of(output_at(m, p, i));
}
const AneTensorSpec* ane_model_state_spec_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return spec_of(state_at(m, p, i));
}
size_t ane_model_input_nbytes_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return nbytes_of(input_at(m, p, i));
}
size_t ane_model_output_nbytes_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return nbytes_of(output_at(m, p, i));
}
size_t ane_model_state_nbytes_for_procedure(const AneModel* m, int32_t p, int32_t i) {
    return nbytes_of(state_at(m, p, i));
}

/* The plain accessors describe procedure 0, "main". */
int32_t ane_model_num_inputs(const AneModel* m) {
    return ane_model_num_inputs_for_procedure(m, 0);
}
int32_t ane_model_num_outputs(const AneModel* m) {
    return ane_model_num_outputs_for_procedure(m, 0);
}
int32_t ane_model_num_states(const AneModel* m) {
    return ane_model_num_states_for_procedure(m, 0);
}
const AneTensorSpec* ane_model_input_spec(const AneModel* m, int32_t i) {
    return spec_of(input_at(m, 0, i));
}
const AneTensorSpec* ane_model_output_spec(const AneModel* m, int32_t i) {
    return spec_of(output_at(m, 0, i));
}
const AneTensorSpec* ane_model_state_spec(const AneModel* m, int32_t i) {
    return spec_of(state_at(m, 0, i));
}
size_t ane_model_input_nbytes(const AneModel* m, int32_t i) {
    return nbytes_of(input_at(m, 0, i));
}
size_t ane_model_output_nbytes(const AneModel* m, int32_t i) {
    return nbytes_of(output_at(m, 0, i));
}
size_t ane_model_state_nbytes(const AneModel* m, int32_t i) {
    return nbytes_of(state_at(m, 0, i));
}

bool ane_model_was_cached(const AneModel* m) {
    return m ? m->cache_hit : false;
}

static AneStatus create_port_buffer(const Port* port, AneBuffer** out) {
    if (!port) {
        set_last_error("tensor index out of range");
        return ANE_ERR_INVALID_ARG;
    }
    return ane_buffer_create(port->spec.layout.surface_nbytes, out);
}
AneStatus ane_buffer_create_for_input(const AneModel* m, int32_t idx, AneBuffer** out) {
    return create_port_buffer(input_at(m, 0, idx), out);
}
AneStatus ane_buffer_create_for_output(const AneModel* m, int32_t idx, AneBuffer** out) {
    return create_port_buffer(output_at(m, 0, idx), out);
}
AneStatus ane_buffer_create_for_state(const AneModel* m, int32_t idx, AneBuffer** out) {
    return create_port_buffer(state_at(m, 0, idx), out);
}

/* ============================================================
 * Request
 * ============================================================ */

/* The buffer behind one input or output. */
typedef struct {
    AneBuffer* bound; /* what the next eval uses: the caller's buffer, or `owned` */
    AneBuffer* owned; /* created on first use by the byte-copy path */
} Slot;

/*            begin              finish
 *   IDLE ───────────▶ RUNNING ─────────▶ DONE
 *                        ▲                 │
 *                        └─────────────────┘
 *                               begin
 */
typedef enum {
    REQUEST_IDLE,
    REQUEST_RUNNING,
    REQUEST_DONE,
} RequestState;

struct AneRequest {
    AneModel* model;

    /* The procedure this request runs. Sizes `inputs` and `outputs`. */
    const Procedure* proc;
    int32_t procedure_index;
    Slot* inputs;
    Slot* outputs;

    /* Every eval and every callback of this request runs on this serial queue,
     * so no two of them ever overlap. */
    dispatch_queue_t queue;

    /* `lock` guards the four fields below it. `finished` is signalled when
     * `state` leaves RUNNING. */
    pthread_mutex_t lock;
    pthread_cond_t finished;
    RequestState state;
    AneStatus last_status;
    char last_err_msg[256];

    AneCompletionFn completion_fn;
    void* completion_user;

    AneBuffer* weights_buf;
    AnePerfStats* perf_stats;
    AneSharedEvents* shared_events;
    uint64_t transaction_handle;
};

static void free_slots(Slot* slots, int32_t count) {
    for (int32_t i = 0; slots && i < count; i++) {
        ane_buffer_release(slots[i].owned);
    }
    free(slots);
}

static void clear_procedure(AneRequest* r) {
    if (r->proc) {
        free_slots(r->inputs, r->proc->inputs.count);
        free_slots(r->outputs, r->proc->outputs.count);
    }
}

/* Point the request at a procedure, with every slot empty. */
static AneStatus select_procedure(AneRequest* r, int32_t index) {
    const Procedure* proc = proc_at(r->model, index);
    if (!proc) {
        set_last_error("procedure %d out of range: the model has %d", index, r->model->num_procs);
        return ANE_ERR_INVALID_ARG;
    }
    Slot* inputs = (Slot*)calloc((size_t)proc->inputs.count + 1, sizeof(Slot));
    Slot* outputs = (Slot*)calloc((size_t)proc->outputs.count + 1, sizeof(Slot));
    if (!inputs || !outputs) {
        free(inputs);
        free(outputs);
        set_last_error("oom");
        return ANE_ERR_OOM;
    }
    clear_procedure(r);
    r->proc = proc;
    r->procedure_index = index;
    r->inputs = inputs;
    r->outputs = outputs;
    r->state = REQUEST_IDLE;
    r->last_status = ANE_OK;
    return ANE_OK;
}

AneStatus ane_request_create(AneModel* m, AneRequest** out) {
    clear_last_error();
    if (!m || !out) {
        set_last_error("invalid arg");
        return ANE_ERR_INVALID_ARG;
    }
    AneRequest* r = (AneRequest*)calloc(1, sizeof(AneRequest));
    if (!r) {
        set_last_error("oom");
        return ANE_ERR_OOM;
    }
    r->model = m;
    AneStatus s = select_procedure(r, 0);
    if (s != ANE_OK) {
        free(r);
        return s;
    }
    pthread_mutex_init(&r->lock, NULL);
    pthread_cond_init(&r->finished, NULL);
    r->queue = dispatch_queue_create("ane.bridge.request", DISPATCH_QUEUE_SERIAL);
    *out = r;
    return ANE_OK;
}

/* Wait for everything queued so far, including the callbacks, to return. */
static void drain_queue(AneRequest* r) {
    dispatch_sync(r->queue, ^{
                  });
}

void ane_request_release(AneRequest* r) {
    if (!r) {
        return;
    }
    drain_queue(r);
    dispatch_release(r->queue);
    pthread_cond_destroy(&r->finished);
    pthread_mutex_destroy(&r->lock);
    clear_procedure(r);
    free(r);
}

/* ---- State machine ------------------------------------------ */

static bool is_running(AneRequest* r) {
    pthread_mutex_lock(&r->lock);
    bool running = r->state == REQUEST_RUNNING;
    pthread_mutex_unlock(&r->lock);
    return running;
}

/* Claim the request for one eval. */
static AneStatus begin_eval(AneRequest* r) {
    pthread_mutex_lock(&r->lock);
    bool claimed = r->state != REQUEST_RUNNING;
    r->state = REQUEST_RUNNING;
    pthread_mutex_unlock(&r->lock);
    if (!claimed) {
        set_last_error("request already in flight");
        return ANE_ERR_BUSY;
    }
    return ANE_OK;
}

/* Publish the result and wake the waiters. */
static void finish_eval(AneRequest* r, AneStatus status, const char* message) {
    pthread_mutex_lock(&r->lock);
    assert(r->state == REQUEST_RUNNING);
    r->last_status = status;
    strlcpy(r->last_err_msg, message, sizeof(r->last_err_msg));
    r->state = REQUEST_DONE;
    pthread_cond_broadcast(&r->finished);
    pthread_mutex_unlock(&r->lock);
}

/* The last eval's status, copying its message to this thread's last error.
 * Requires `lock` and a request that is not running. */
static AneStatus last_result(const AneRequest* r) {
    assert(r->state != REQUEST_RUNNING);
    if (r->last_status != ANE_OK) {
        set_last_error("%s", r->last_err_msg);
    }
    return r->last_status;
}

/* Sleep until the eval finishes or the timeout expires. Requires `lock`.
 * Returns whether it finished. */
static bool wait_finished(AneRequest* r, int32_t timeout_ms) {
    if (timeout_ms < 0) {
        while (r->state == REQUEST_RUNNING) {
            pthread_cond_wait(&r->finished, &r->lock);
        }
        return true;
    }
    uint64_t deadline =
        clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + ((uint64_t)timeout_ms * NSEC_PER_MSEC);
    while (r->state == REQUEST_RUNNING) {
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now >= deadline) {
            return false;
        }
        uint64_t left = deadline - now;
        struct timespec ts = {
            .tv_sec = (time_t)(left / NSEC_PER_SEC),
            .tv_nsec = (long)(left % NSEC_PER_SEC),
        };
        pthread_cond_timedwait_relative_np(&r->finished, &r->lock, &ts);
    }
    return true;
}

/* ---- Bindings ----------------------------------------------- */

/* Surfaces are read and written by DMA until the eval finishes, so nothing
 * may touch a binding — or free the buffer behind one — while it runs. */
static AneStatus check_not_running(AneRequest* r, const char* what) {
    if (is_running(r)) {
        set_last_error("cannot %s while a submission is in flight", what);
        return ANE_ERR_BUSY;
    }
    return ANE_OK;
}

static AneStatus bind_slot(AneRequest* r, const PortList* list, Slot* slots, int32_t i,
                           AneBuffer* b) {
    AneStatus s = check_not_running(r, "bind a buffer");
    if (s != ANE_OK) {
        return s;
    }
    const Port* port = port_at(list, i);
    if (!port) {
        set_last_error("tensor index %d out of range", i);
        return ANE_ERR_INVALID_ARG;
    }
    size_t need = port->spec.layout.surface_nbytes;
    if (b->nbytes < need) {
        set_last_error("tensor %d: buffer too small (%zu < %zu, including row padding)", i,
                       b->nbytes, need);
        return ANE_ERR_INVALID_ARG;
    }
    slots[i].bound = b;
    return ANE_OK;
}

AneStatus ane_request_bind_input(AneRequest* r, int32_t i, AneBuffer* b) {
    clear_last_error();
    if (!r || !b) {
        set_last_error("invalid arg");
        return ANE_ERR_INVALID_ARG;
    }
    return bind_slot(r, &r->proc->inputs, r->inputs, i, b);
}

AneStatus ane_request_bind_output(AneRequest* r, int32_t i, AneBuffer* b) {
    clear_last_error();
    if (!r || !b) {
        set_last_error("invalid arg");
        return ANE_ERR_INVALID_ARG;
    }
    return bind_slot(r, &r->proc->outputs, r->outputs, i, b);
}

AneStatus ane_request_bind_state(AneRequest* r, int32_t i, AneBuffer* b) {
    clear_last_error();
    /* How `_ANERequest` takes a state surface is not reverse-engineered. Fail
     * loudly: a silent no-op would leave the resident cache stale. */
    (void)r;
    (void)i;
    (void)b;
    set_last_error("state binding not yet wired");
    return ANE_ERR_UNSUPPORTED;
}

/* Bind the slot to a buffer the request owns, creating it on first use. */
static AneStatus bind_owned(const Port* port, Slot* slot) {
    if (!slot->owned) {
        AneStatus s = create_port_buffer(port, &slot->owned);
        if (s != ANE_OK) {
            return s;
        }
    }
    slot->bound = slot->owned;
    return ANE_OK;
}

/* The port at `i`, if `data` can hold exactly its dense bytes; else NULL. */
static const Port* check_dense(const PortList* list, int32_t i, const void* data, size_t nbytes) {
    const Port* port = port_at(list, i);
    if (!port || !data) {
        set_last_error("tensor index %d out of range, or null data", i);
        return NULL;
    }
    if (nbytes != port->nbytes) {
        set_last_error("tensor %d: byte count mismatch (%zu != %zu)", i, nbytes, port->nbytes);
        return NULL;
    }
    return port;
}

AneStatus ane_request_set_input_bytes(AneRequest* r, int32_t i, const void* data, size_t nbytes) {
    clear_last_error();
    const Port* port = r ? check_dense(&r->proc->inputs, i, data, nbytes) : NULL;
    if (!port) {
        return ANE_ERR_INVALID_ARG;
    }
    AneStatus s = check_not_running(r, "set_input_bytes");
    if (s == ANE_OK) {
        s = bind_owned(port, &r->inputs[i]);
    }
    void* surface = NULL;
    if (s == ANE_OK) {
        s = ane_buffer_lock(r->inputs[i].bound, ANE_LOCK_WRITE, &surface);
    }
    if (s != ANE_OK) {
        return s;
    }
    scatter(port, (uint8_t*)surface, (const uint8_t*)data);
    return ane_buffer_unlock(r->inputs[i].bound);
}

AneStatus ane_request_get_output_bytes(AneRequest* r, int32_t i, void* data, size_t nbytes) {
    clear_last_error();
    const Port* port = r ? check_dense(&r->proc->outputs, i, data, nbytes) : NULL;
    if (!port) {
        return ANE_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&r->lock);
    AneStatus s = r->state == REQUEST_DONE ? last_result(r) : ANE_ERR_NOT_DONE;
    pthread_mutex_unlock(&r->lock);
    if (s == ANE_ERR_NOT_DONE) {
        set_last_error("output %d: no eval has finished", i);
    }
    void* surface = NULL;
    if (s == ANE_OK) {
        s = ane_buffer_lock(r->outputs[i].bound, ANE_LOCK_READ, &surface);
    }
    if (s != ANE_OK) {
        return s;
    }
    gather(port, (uint8_t*)data, (const uint8_t*)surface);
    return ane_buffer_unlock(r->outputs[i].bound);
}

/* ---- Eval --------------------------------------------------- */

/* Build the framework's request from the current bindings. Inputs must be
 * bound; an unbound output gets a buffer the request owns. */
static AneStatus build_ane_request(AneRequest* r, id* out) {
    const Procedure* proc = r->proc;
    NSMutableArray* inputs = [NSMutableArray arrayWithCapacity:(NSUInteger)proc->inputs.count];
    NSMutableArray* outputs = [NSMutableArray arrayWithCapacity:(NSUInteger)proc->outputs.count];
    for (int32_t i = 0; i < proc->inputs.count; i++) {
        if (!r->inputs[i].bound) {
            set_last_error("input %d not bound", i);
            return ANE_ERR_INVALID_ARG;
        }
        [inputs addObject:r->inputs[i].bound->wrapper];
    }
    for (int32_t i = 0; i < proc->outputs.count; i++) {
        if (!r->outputs[i].bound) {
            AneStatus s = bind_owned(&proc->outputs.ports[i], &r->outputs[i]);
            if (s != ANE_OK) {
                return s;
            }
        }
        [outputs addObject:r->outputs[i].bound->wrapper];
    }

    id weights = r->weights_buf ? r->weights_buf->wrapper : nil;
    /* `perfStats:` wants an array with one stats object per pipeline stage. */
    id perf_stats = r->perf_stats ? (id) @[*(id*)r->perf_stats] : nil;
    id events = r->shared_events ? *(id*)r->shared_events : nil;
    NSNumber* index = [NSNumber numberWithInt:r->procedure_index];

    SEL full = sel_getUid("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:"
                          "perfStats:procedureIndex:sharedEvents:transactionHandle:");
    if ([g_AneRequestCls respondsToSelector:full]) {
        *out = ((id(*)(Class, SEL, id, id, id, id, id, id, id, id, unsigned long))objc_msgSend)(
            g_AneRequestCls, full, inputs, proc->inputs.symbols, outputs, proc->outputs.symbols,
            weights, perf_stats, index, events, (unsigned long)r->transaction_handle);
    } else {
        *out = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_AneRequestCls,
            sel_getUid("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:"
                       "perfStats:procedureIndex:"),
            inputs, proc->inputs.symbols, outputs, proc->outputs.symbols, weights, perf_stats,
            index);
    }
    if (!*out) {
        set_last_error("_ANERequest creation returned nil");
        return ANE_ERR_INTERNAL;
    }
    return ANE_OK;
}

/* Claim the request and build its `_ANERequest`, returned with a +1 retain. On
 * failure the request is left not running. */
static AneStatus prepare_eval(AneRequest* r, id* out) {
    /* The framework's worker thread aborts on a direct request with shared
     * events attached, whatever their type. Only chains honor them. */
    if (r->shared_events) {
        set_last_error("shared events on a direct request crash the framework worker; "
                       "use a chain (see ane_chain_prepare)");
        return ANE_ERR_UNSUPPORTED;
    }
    AneStatus s = begin_eval(r);
    if (s != ANE_OK) {
        return s;
    }
    @autoreleasepool {
        s = build_ane_request(r, out);
        [*out retain];
    }
    if (s != ANE_OK) {
        finish_eval(r, s, ane_last_error());
    }
    return s;
}

/* Run a prepared eval and fire the callbacks. Must run on `r->queue`. */
static AneStatus run_eval(AneRequest* r, id ane_request, AneQoS qos, AneCompletionFn notify,
                          void* notify_user) {
    dispatch_assert_queue(r->queue);
    AneStatus status = ANE_ERR_EVAL;
    @autoreleasepool {
        NSError* e = nil;
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError**))objc_msgSend)(
            r->model->client, sel_getUid("doEvaluateDirectWithModel:options:request:qos:error:"),
            r->model->in_memory_model, @{}, ane_request, (qos ? qos : ANE_QOS_DEFAULT), &e);
        [ane_request release];
        status = ok ? ANE_OK : ANE_ERR_EVAL;
        const char* message = e ? [[e localizedDescription] UTF8String] : "<no NSError>";
        finish_eval(r, status, ok ? "" : message);
    }
    if (r->completion_fn) {
        r->completion_fn(r, status, r->completion_user);
    }
    if (notify) {
        notify(r, status, notify_user);
    }
    return status;
}

AneStatus ane_request_submit_notify(AneRequest* r, AneQoS qos, AneCompletionFn fn, void* user) {
    clear_last_error();
    if (!r) {
        set_last_error("null request");
        return ANE_ERR_INVALID_ARG;
    }
    id ane_request = nil;
    AneStatus s = prepare_eval(r, &ane_request);
    if (s == ANE_OK) {
        dispatch_async(r->queue, ^{
            run_eval(r, ane_request, qos, fn, user);
        });
    }
    return s;
}

AneStatus ane_request_submit(AneRequest* r, AneQoS qos) {
    return ane_request_submit_notify(r, qos, NULL, NULL);
}

/* The framework's eval is synchronous, so running it here saves the two thread
 * switches of submit + wait: ~25 us per call, and a 1-3 ms tail under load.
 * dispatch_sync takes the queue without leaving the calling thread. */
AneStatus ane_request_run(AneRequest* r, AneQoS qos) {
    clear_last_error();
    if (!r) {
        set_last_error("null request");
        return ANE_ERR_INVALID_ARG;
    }
    id ane_request = nil;
    AneStatus s = prepare_eval(r, &ane_request);
    if (s != ANE_OK) {
        return s;
    }
    dispatch_sync(r->queue, ^{
        run_eval(r, ane_request, qos, NULL, NULL);
    });
    return ane_request_wait(r, -1);
}

AneStatus ane_request_wait(AneRequest* r, int32_t timeout_ms) {
    clear_last_error();
    if (!r) {
        set_last_error("null request");
        return ANE_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&r->lock);
    bool finished = wait_finished(r, timeout_ms);
    AneStatus s = finished ? last_result(r) : ANE_ERR_TIMEOUT;
    pthread_mutex_unlock(&r->lock);
    if (!finished && timeout_ms == 0) {
        return ANE_ERR_NOT_DONE;
    }
    if (!finished) {
        set_last_error("wait timed out after %d ms", timeout_ms);
    }
    return s;
}

/* Locking is logically const, but a pthread mutex is not. Routing the cast
 * through uintptr_t drops the qualifier without tripping -Wcast-qual. */
static AneRequest* ane_request_deconst(const AneRequest* r) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): intentional const-laundering to lock on a const accessor
    return (AneRequest*)(uintptr_t)r;
}

bool ane_request_is_done(const AneRequest* r) {
    return r && !is_running(ane_request_deconst(r));
}

AneStatus ane_request_set_completion(AneRequest* r, AneCompletionFn fn, void* user) {
    clear_last_error();
    if (!r) {
        set_last_error("null request");
        return ANE_ERR_INVALID_ARG;
    }
    /* wait() can return while the old callback is still running, and the caller
     * frees the old `user` as soon as we return. Calling this from inside a
     * callback would deadlock, which the header forbids. */
    drain_queue(r);
    r->completion_fn = fn;
    r->completion_user = user;
    return ANE_OK;
}

const char* ane_request_last_error(const AneRequest* r) {
    /* A running eval may be about to write the message, so hide it until then. */
    return ane_request_is_done(r) ? r->last_err_msg : "";
}

/* ============================================================
 * Internal fuzz harness for the spec parser. Not part of the
 * stable API; declared in ane_bridge.h purely so Rust tests can
 * link against it. See AneFuzzCase for the input model.
 * ============================================================ */

/* C gives every enumeration constant the type `int`, whatever its
 * initializer was written as, so `mask & ANE_FUZZ_*` is a signed
 * bitwise operation no matter how the enumerator is spelled. Funnel
 * the bit tests through one unsigned helper rather than repeating a
 * cast at each of them. */
static inline bool fuzz_bit(uint32_t mask, uint32_t bit) {
    return (mask & bit) != 0U;
}

static size_t fuzz_dim(NSDictionary* entry, NSString* key) {
    id value = entry[key];
    return [value isKindOfClass:[NSNumber class]] ? (size_t)[(NSNumber*)value longLongValue] : 0;
}

/* Give `entry` the strides the compiler would report for its dims: rows padded
 * to 64 bytes, everything else dense. Absurd dims wrap; the parser must cope. */
static void fuzz_put_layout(NSMutableDictionary* entry) {
    size_t row = fuzz_dim(entry, @"Width") * ane_dtype_size(parse_dtype_string(entry[@"Type"]));
    row = (row + 63) & ~(size_t)63;
    size_t plane = row * fuzz_dim(entry, @"Height");
    size_t depth = plane * fuzz_dim(entry, @"Channels");
    size_t batch = depth * fuzz_dim(entry, @"Depth");
    entry[@"RowStride"] = [NSNumber numberWithUnsignedLongLong:row];
    entry[@"PlaneStride"] = [NSNumber numberWithUnsignedLongLong:plane];
    entry[@"DepthStride"] = [NSNumber numberWithUnsignedLongLong:depth];
    entry[@"BatchStride"] = [NSNumber numberWithUnsignedLongLong:batch];
    entry[@"Interleave"] = @1;
}

/* A well-formed fp32 [1, 64, 1, 16] entry, for callers to damage. */
static NSMutableDictionary* fuzz_canonical_entry(NSString* name) {
    NSMutableDictionary* entry = [NSMutableDictionary dictionaryWithDictionary:@{
        @"Name": name,
        @"Symbol": name,
        @"Type": @"Float32",
        @"Batches": @1,
        @"Channels": @64,
        @"Depth": @1,
        @"Height": @1,
        @"Width": @16,
    }];
    fuzz_put_layout(entry);
    return entry;
}

static AneStatus fuzz_run_list(NSArray* entries) {
    PortList list = {0};
    AneStatus s = parse_port_list(entries, &list);
    free_port_list(&list);
    return s;
}

/* Run the parser on one entry, after recomputing strides for its dims. */
static AneStatus fuzz_run_leaf(NSMutableDictionary* entry) {
    fuzz_put_layout(entry);
    return fuzz_run_list(@[entry]);
}

AneStatus _ane_internal_fuzz_parse_one(const AneFuzzCase* fc) {
    if (!fc) {
        return ANE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        NSMutableDictionary* entry = [NSMutableDictionary dictionary];
        if (fuzz_bit(fc->present_mask, ANE_FUZZ_FIELD_NAME)) {
            id name_obj = nil;
            if (fuzz_bit(fc->flags, ANE_FUZZ_FLAG_NAME_AS_NUMBER)) {
                name_obj = @42;
            } else if (fc->name) {
                name_obj = [NSString stringWithUTF8String:fc->name];
                if (!name_obj) {
                    name_obj = @"";
                }
            } else {
                name_obj = @"";
            }
            entry[@"Name"] = name_obj;
            entry[@"Symbol"] = name_obj;
        }
        if (fuzz_bit(fc->present_mask, ANE_FUZZ_FIELD_TYPE)) {
            id t = nil;
            if (fuzz_bit(fc->flags, ANE_FUZZ_FLAG_TYPE_AS_NUMBER)) {
                t = @42;
            } else if (fc->type_string) {
                t = [NSString stringWithUTF8String:fc->type_string];
                if (!t) {
                    t = @"";
                }
            } else {
                t = @"Float32";
            }
            entry[@"Type"] = t;
        }
#define PUT_DIM(MASK, KEY, FIELD, FLAG)       \
    if (fuzz_bit(fc->present_mask, (MASK))) { \
        if (fuzz_bit(fc->flags, (FLAG))) {    \
            entry[KEY] = @"not_a_number";     \
        } else {                              \
            entry[KEY] = @(fc->FIELD);        \
        }                                     \
    }
        PUT_DIM(ANE_FUZZ_FIELD_BATCHES, @"Batches", batches, ANE_FUZZ_FLAG_BATCHES_AS_STRING)
        PUT_DIM(ANE_FUZZ_FIELD_CHANNELS, @"Channels", channels, ANE_FUZZ_FLAG_CHANNELS_AS_STRING)
        PUT_DIM(ANE_FUZZ_FIELD_DEPTH, @"Depth", depth, ANE_FUZZ_FLAG_DEPTH_AS_STRING)
        PUT_DIM(ANE_FUZZ_FIELD_HEIGHT, @"Height", height, ANE_FUZZ_FLAG_HEIGHT_AS_STRING)
        PUT_DIM(ANE_FUZZ_FIELD_WIDTH, @"Width", width, ANE_FUZZ_FLAG_WIDTH_AS_STRING)
#undef PUT_DIM

        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_parse_attrs(const AneFuzzAttrsCase* fc) {
    if (!fc) {
        return ANE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        /* Build a baseline procedure dict, then apply mutations. */
        NSMutableArray* lin = [NSMutableArray array];
        NSMutableArray* lout = [NSMutableArray array];
        int32_t nin = fc->n_inputs < 0 ? 0 : fc->n_inputs;
        int32_t nout = fc->n_outputs < 0 ? 0 : fc->n_outputs;
        for (int32_t i = 0; i < nin; i++) {
            NSString* nm = [NSString stringWithFormat:@"in_%d", i];
            [lin addObject:fuzz_canonical_entry(nm)];
        }
        for (int32_t i = 0; i < nout; i++) {
            NSString* nm = [NSString stringWithFormat:@"out_%d", i];
            [lout addObject:fuzz_canonical_entry(nm)];
        }

        NSMutableDictionary* proc = [[@{
            @"LiveInputList": lin,
            @"LiveOutputList": lout,
            @"Name": @"main",
        } mutableCopy] autorelease];

        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_LIVEIN_MISSING)) {
            [proc removeObjectForKey:@"LiveInputList"];
        }
        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_LIVEOUT_MISSING)) {
            [proc removeObjectForKey:@"LiveOutputList"];
        }
        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_LIVEIN_NOT_ARRAY)) {
            proc[@"LiveInputList"] = @"not_an_array";
        }
        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_LIVEOUT_NOT_ARRAY)) {
            proc[@"LiveOutputList"] = @42;
        }

        /* Wrap into a NetworkStatusList. */
        id nsl = nil;
        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_NSL_EMPTY)) {
            nsl = @[];
        } else if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_PROC_NOT_DICT)) {
            nsl = @[@"not_a_dict"];
        } else {
            nsl = @[proc];
        }
        if (fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_NSL_NOT_ARRAY)) {
            nsl = @"not_an_array";
        }

        NSMutableArray* symbols_in = [NSMutableArray array];
        NSMutableArray* symbols_out = [NSMutableArray array];
        for (int32_t i = 0; i < nin; i++) {
            [symbols_in addObject:[NSNumber numberWithInt:i]];
        }
        for (int32_t i = 0; i < nout; i++) {
            [symbols_out addObject:[NSNumber numberWithInt:i]];
        }
        NSMutableDictionary* attrs = [NSMutableDictionary dictionary];
        attrs[@"ANEFModelDescription"] = @{
            @"ANEFModelProcedures": @[@{
                @"ANEFModelInputSymbolIndexArray": symbols_in,
                @"ANEFModelOutputSymbolIndexArray": symbols_out,
            }],
        };
        if (!fuzz_bit(fc->mutations, ANE_FUZZ_ATTRS_NSL_MISSING)) {
            attrs[@"NetworkStatusList"] = nsl;
        }

        /* Call the dict-level helper directly. Avoids any
         * `objc_allocateClassPair` reuse problems and is also a more
         * faithful fuzz target — we're testing the production
         * dict-walking code, not a class-method indirection. */
        AneModel scratch = (AneModel){0}; // NOLINT(bugprone-invalid-enum-default-initialization):
                                          // compile_qos 0 means "use ANE_QOS_DEFAULT"
        AneStatus s = parse_schema(attrs, &scratch);
        free_procedures(&scratch);
        return s;
    }
}

/* Lookup table for dim-replacement helpers: maps integer index to the
 * canonical dictionary key. Returns NULL on out-of-range. */
static NSString* fuzz_dim_key(int32_t which_dim) {
    switch (which_dim) {
    case 0:
        return @"Batches";
    case 1:
        return @"Channels";
    case 2:
        return @"Depth";
    case 3:
        return @"Height";
    case 4:
        return @"Width";
    default:
        return nil;
    }
}

AneStatus _ane_internal_fuzz_dim_as_double(int32_t which_dim, double dbl_value) {
    @autoreleasepool {
        NSString* key = fuzz_dim_key(which_dim);
        if (!key) {
            return ANE_ERR_INVALID_ARG;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[key] =
            @(dbl_value); // NOLINT(readability-redundant-parentheses): @() boxing requires parens
        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_dim_as_uint64(int32_t which_dim, uint64_t value) {
    @autoreleasepool {
        NSString* key = fuzz_dim_key(which_dim);
        if (!key) {
            return ANE_ERR_INVALID_ARG;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[key] = [NSNumber numberWithUnsignedLongLong:value];
        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_dim_as_decimal(int32_t which_dim, const char* decimal_str) {
    @autoreleasepool {
        NSString* key = fuzz_dim_key(which_dim);
        if (!key || !decimal_str) {
            return ANE_ERR_INVALID_ARG;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        NSString* str = [NSString stringWithUTF8String:decimal_str];
        if (!str) {
            return ANE_ERR_INVALID_ARG;
        }
        NSDecimalNumber* d = [NSDecimalNumber decimalNumberWithString:str];
        entry[key] = d;
        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_value_is_nsnull(int32_t which_key) {
    @autoreleasepool {
        static NSString* const keys[7] = {
            @"Name", @"Type", @"Batches", @"Channels", @"Depth", @"Height", @"Width",
        };
        if (which_key < 0 || which_key >= 7) {
            return ANE_ERR_INVALID_ARG;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[keys[which_key]] = [NSNull null];
        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_name_with_embedded_nul(void) {
    @autoreleasepool {
        /* NSString *will* accept embedded NULs (it's char-based, not
         * NUL-terminated). UTF8String returns a C-string that, when
         * passed to strdup, truncates at the first NUL. */
        NSString* name = [[NSString alloc] initWithBytes:"valid\0continued"
                                                  length:15
                                                encoding:NSUTF8StringEncoding];
        if (!name) {
            return ANE_ERR_INTERNAL;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[@"Name"] = name;
        entry[@"Symbol"] = name;
        AneStatus s = fuzz_run_leaf(entry);
        [name release];
        return s;
    }
}

AneStatus _ane_internal_fuzz_huge_name(size_t length) {
    @autoreleasepool {
        /* Cap absurd sizes — proptest could send length=usize::MAX. */
        if (length > (1U << 24U)) {
            return ANE_ERR_INVALID_ARG; /* 16 MB cap */
        }
        char* buf = (char*)malloc(length + 1);
        if (!buf) {
            return ANE_ERR_OOM;
        }
        memset(buf, 'a', length);
        buf[length] = '\0';
        NSString* name = [NSString stringWithUTF8String:buf];
        free(buf);
        if (!name) {
            return ANE_ERR_INTERNAL;
        }
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[@"Name"] = name;
        entry[@"Symbol"] = name;
        return fuzz_run_leaf(entry);
    }
}

AneStatus _ane_internal_fuzz_mixed_validity_two_entries(void) {
    @autoreleasepool {
        NSMutableDictionary* good = fuzz_canonical_entry(@"x");
        NSMutableDictionary* bad = fuzz_canonical_entry(@"x");
        bad[@"Type"] = @"NotARealDtype";
        return fuzz_run_list(@[good, bad]);
    }
}

AneStatus _ane_internal_fuzz_parse_one_with_double_batches(double dbl_value) {
    return _ane_internal_fuzz_dim_as_double(0, dbl_value);
}

AneStatus _ane_internal_fuzz_strides(int64_t row, int64_t plane, int64_t depth, int64_t batch) {
    @autoreleasepool {
        NSMutableDictionary* entry = fuzz_canonical_entry(@"x");
        entry[@"RowStride"] = [NSNumber numberWithLongLong:row];
        entry[@"PlaneStride"] = [NSNumber numberWithLongLong:plane];
        entry[@"DepthStride"] = [NSNumber numberWithLongLong:depth];
        entry[@"BatchStride"] = [NSNumber numberWithLongLong:batch];
        return fuzz_run_list(@[entry]);
    }
}

/* ============================================================
 * Extended API surface
 * ============================================================ */

#include <IOSurface/IOSurfaceRef.h>

struct AnePerfStats {
    id obj; /* `_ANEPerformanceStatsIOSurface` — what goes into the perfStats: array. */
    IOSurfaceRef surface; /* backing IOSurface owned by us. */
};
struct AneSharedEvents {
    id obj;
    NSMutableArray* signals;
    NSMutableArray* waits;
};
struct AneChain {
    id obj;
    AneModel* model;
    id req_obj;
    atomic_int in_flight;
    AneStatus last_status;
};

AneStatus ane_device_info(AneDeviceInfo* out) {
    clear_last_error();
    if (!out) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneDeviceInfoCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    memset(out, 0, sizeof(*out));
    @autoreleasepool {
        Class c = g_AneDeviceInfoCls;
        SEL has = sel_getUid("hasANE");
        SEL ncores = sel_getUid("numANECores");
        SEL nanes = sel_getUid("numANEs");
        SEL board = sel_getUid("aneBoardType");
        SEL arch = sel_getUid("aneArchitectureType");
        SEL pname = sel_getUid("productName");
        if ([c respondsToSelector:has]) {
            out->has_ane = ((BOOL(*)(Class, SEL))objc_msgSend)(c, has) ? true : false;
        }
        if ([c respondsToSelector:ncores]) {
            out->num_cores = (int32_t)((unsigned int (*)(Class, SEL))objc_msgSend)(c, ncores);
        }
        if ([c respondsToSelector:nanes]) {
            out->num_anes = (int32_t)((unsigned int (*)(Class, SEL))objc_msgSend)(c, nanes);
        }
        if ([c respondsToSelector:board]) {
            out->board_type = (int64_t)((long long (*)(Class, SEL))objc_msgSend)(c, board);
        }
        /* `+aneArchitectureType` may return either an NSString or an
         * integer-wrapped NSNumber depending on macOS version. Prefer
         * the string form; fall back to `productName` for a printable
         * fallback. */
        if ([c respondsToSelector:arch]) {
            id v = ((id(*)(Class, SEL))objc_msgSend)(c, arch);
            if ([v isKindOfClass:[NSString class]]) {
                const char* u = [(NSString*)v UTF8String];
                if (u) {
                    strncpy(out->arch_type, u, sizeof(out->arch_type) - 1);
                    out->arch_type[sizeof(out->arch_type) - 1] = '\0';
                }
            } else if ([v isKindOfClass:[NSNumber class]]) {
                snprintf(out->arch_type, sizeof(out->arch_type), "%lld",
                         (long long)[(NSNumber*)v longLongValue]);
            }
        }
        if (out->arch_type[0] == '\0' && [c respondsToSelector:pname]) {
            id v = ((id(*)(Class, SEL))objc_msgSend)(c, pname);
            if ([v isKindOfClass:[NSString class]]) {
                const char* u = [(NSString*)v UTF8String];
                if (u) {
                    strncpy(out->arch_type, u, sizeof(out->arch_type) - 1);
                    out->arch_type[sizeof(out->arch_type) - 1] = '\0';
                }
            }
        }
    }
    return ANE_OK;
}

int32_t ane_model_queue_depth(const AneModel* m) {
    if (!m || !m->in_memory_model) {
        return 0;
    }
    SEL s = sel_getUid("queueDepth");
    if (![m->in_memory_model respondsToSelector:s]) {
        return 0;
    }
    return (int32_t)((char (*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
}

int64_t ane_model_in_flight(const AneModel* m) {
    if (!m || !m->in_memory_model) {
        return 0;
    }
    SEL pgm = sel_getUid("program");
    if (![m->in_memory_model respondsToSelector:pgm]) {
        return 0;
    }
    id program = ((id(*)(id, SEL))objc_msgSend)(m->in_memory_model, pgm);
    if (!program) {
        return 0;
    }
    SEL inf = sel_getUid("currentAsyncRequestsInFlight");
    if (![program respondsToSelector:inf]) {
        return 0;
    }
    return (int64_t)((long long (*)(id, SEL))objc_msgSend)(program, inf);
}

const char* ane_model_program_id(const AneModel* m) {
    if (!m) {
        return "";
    }
    if (m->hex_id) {
        const char* s = [m->hex_id UTF8String];
        return s ? s : "";
    }
    if (m->in_memory_model) {
        SEL s = sel_getUid("hexStringIdentifier");
        if ([m->in_memory_model respondsToSelector:s]) {
            id h = ((id(*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
            if ([h isKindOfClass:[NSString class]]) {
                const char* u = [(NSString*)h UTF8String];
                return u ? u : "";
            }
        }
    }
    return "";
}

const char* ane_model_weights_hash(const AneModel* m) {
    if (!m || !m->descriptor) {
        return "";
    }
    SEL s = sel_getUid("weightsHash");
    if (![m->descriptor respondsToSelector:s]) {
        return "";
    }
    id h = ((id(*)(id, SEL))objc_msgSend)(m->descriptor, s);
    if ([h isKindOfClass:[NSString class]]) {
        const char* u = [(NSString*)h UTF8String];
        return u ? u : "";
    }
    if ([h isKindOfClass:[NSData class]]) {
        static __thread char buf[129];
        const unsigned char* b = (const unsigned char*)[(NSData*)h bytes];
        size_t n = [(NSData*)h length];
        if (n > 64) {
            n = 64;
        }
        for (size_t i = 0; i < n; i++) {
            snprintf(buf + (i * 2), 3, "%02x", b[i]);
        }
        buf[n * 2] = '\0';
        return buf;
    }
    return "";
}

bool ane_model_program_handle(const AneModel* m, uint64_t* out) {
    if (!m || !out || !m->in_memory_model) {
        return false;
    }
    SEL s = sel_getUid("programHandle");
    if (![m->in_memory_model respondsToSelector:s]) {
        return false;
    }
    *out = (uint64_t)((unsigned long long (*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
    return true;
}

bool ane_model_intermediate_buffer_handle(const AneModel* m, uint64_t* out) {
    if (!m || !out || !m->in_memory_model) {
        return false;
    }
    SEL s = sel_getUid("intermediateBufferHandle");
    if (![m->in_memory_model respondsToSelector:s]) {
        return false;
    }
    *out = (uint64_t)((unsigned long long (*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
    return true;
}

bool ane_cache_exists_for_hash(const char* hex_hash) {
    if (!hex_hash || !ane_private_load() || !g_AneClientCls) {
        return false;
    }
    @autoreleasepool {
        id client = make_ane_client();
        if (!client) {
            return false;
        }
        SEL s = sel_getUid("compiledModelExistsMatchingHash:");
        BOOL r = NO;
        if ([client respondsToSelector:s]) {
            NSString* h = [NSString stringWithUTF8String:hex_hash];
            r = ((BOOL(*)(id, SEL, id))objc_msgSend)(client, s, h);
        }
        [client release];
        return r ? true : false;
    }
}

AneStatus ane_cache_purge_for_hash(const char* hex_hash) {
    clear_last_error();
    if (!hex_hash || !ane_private_load() || !g_AneClientCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id client = make_ane_client();
        if (!client) {
            return ANE_ERR_INTERNAL;
        }
        SEL s = sel_getUid("purgeCompiledModelMatchingHash:");
        if ([client respondsToSelector:s]) {
            NSString* h = [NSString stringWithUTF8String:hex_hash];
            ((void (*)(id, SEL, id))objc_msgSend)(client, s, h);
            [client release];
            return ANE_OK;
        }
        [client release];
        return ANE_ERR_UNSUPPORTED;
    }
}

AneStatus ane_perf_stats_create(AnePerfStats** out) {
    clear_last_error();
    if (!out) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load()) {
        return ANE_ERR_UNSUPPORTED;
    }
    Class iosCls = NSClassFromString(@"_ANEPerformanceStatsIOSurface");
    if (!iosCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    AnePerfStats* ps = (AnePerfStats*)calloc(1, sizeof(AnePerfStats));
    if (!ps) {
        return ANE_ERR_OOM;
    }
    /* The `perfStats:` argument of `_ANERequest` is an NSArray of
     * `_ANEPerformanceStatsIOSurface` objects — the framework writes
     * counter data into the backing IOSurface during eval, and the
     * caller reads it via `[ios stats]` (returns the IOSurface for
     * downstream `+statsWithRequestPerformanceBuffer:statsBufferSize:`
     * parsing). A bare `_ANEPerformanceStats` fails `_ANERequest
     * validate` because it has no `-statType`.
     *
     * `doEvaluateDirectWithModel:` does NOT write to the stats
     * IOSurface — stats are populated only via the daemon-routed
     * chain dispatch which requires the appleneuralengine
     * entitlement. The wiring here is correct for entitled callers;
     * unsigned binaries running direct eval will read zero counters. */
    ps->surface = make_surface(4096);
    if (!ps->surface) {
        free(ps);
        return ANE_ERR_OOM;
    }
    @autoreleasepool {
        SEL s = sel_getUid("objectWithIOSurface:statType:");
        id o = ((id(*)(Class, SEL, IOSurfaceRef, unsigned int))objc_msgSend)(iosCls, s, ps->surface,
                                                                             (unsigned int)0);
        if (!o) {
            CFRelease(ps->surface);
            free(ps);
            return ANE_ERR_INTERNAL;
        }
        ps->obj = [o retain];
    }
    *out = ps;
    return ANE_OK;
}

void ane_perf_stats_release(AnePerfStats* ps) {
    if (!ps) {
        return;
    }
    if (ps->obj) {
        [ps->obj release];
    }
    if (ps->surface) {
        CFRelease(ps->surface);
    }
    free(ps);
}

/* Parse the populated `_ANEPerformanceStats` from raw IOSurface bytes
 * via `+statsWithRequestPerformanceBuffer:statsBufferSize:`. The
 * `_ANEPerformanceStatsIOSurface.-stats` accessor returns the raw
 * IOSurface, not a parsed stats object; parsing is a separate
 * class-method call on `_ANEPerformanceStats`. Returns autoreleased.
 *
 * The framework reads a header at the start of the buffer; if the
 * IOSurface was never populated (direct eval path on a non-entitled
 * binary, or pre-eval), the all-zero header crashes the parser.
 * Skip the call when the leading 16 bytes are all zero. */
static id perf_stats_parse(const AnePerfStats* ps) {
    if (!ps || !ps->surface) {
        return nil;
    }
    Class psCls = NSClassFromString(@"_ANEPerformanceStats");
    if (!psCls) {
        return nil;
    }
    SEL ctor = sel_getUid("statsWithRequestPerformanceBuffer:statsBufferSize:");
    if (![psCls respondsToSelector:ctor]) {
        return nil;
    }
    void* base = IOSurfaceGetBaseAddress(ps->surface);
    if (!base) {
        return nil;
    }
    /* The all-zero-header probe below reads two uint64_t (16 bytes). Every
     * in-tree perf-stats surface is allocated at 4096 bytes, but guard the
     * read so a smaller surface can never make `hdr[1]` run past the mapping. */
    if (IOSurfaceGetAllocSize(ps->surface) < 2 * sizeof(uint64_t)) {
        return nil;
    }
    const uint64_t* hdr = (const uint64_t*)base;
    if (hdr[0] == 0 && hdr[1] == 0) {
        return nil;
    }
    return ((id(*)(Class, SEL, void*, unsigned int))objc_msgSend)(
        psCls, ctor, base, (unsigned int)IOSurfaceGetAllocSize(ps->surface));
}

uint64_t ane_perf_stats_hw_execution_ns(const AnePerfStats* ps) {
    @autoreleasepool {
        id inner = perf_stats_parse(ps);
        if (!inner) {
            return 0;
        }
        SEL s = sel_getUid("hwExecutionTime");
        if (![inner respondsToSelector:s]) {
            return 0;
        }
        return (uint64_t)((unsigned long long (*)(id, SEL))objc_msgSend)(inner, s);
    }
}

size_t ane_perf_stats_counters_nbytes(const AnePerfStats* ps) {
    @autoreleasepool {
        id inner = perf_stats_parse(ps);
        if (!inner) {
            return 0;
        }
        SEL s = sel_getUid("perfCounterData");
        if (![inner respondsToSelector:s]) {
            return 0;
        }
        id d = ((id(*)(id, SEL))objc_msgSend)(inner, s);
        if (![d isKindOfClass:[NSData class]]) {
            return 0;
        }
        return [(NSData*)d length];
    }
}

size_t ane_perf_stats_counters_copy(const AnePerfStats* ps, void* out, size_t cap) {
    if (!out) {
        return 0;
    }
    @autoreleasepool {
        id inner = perf_stats_parse(ps);
        if (!inner) {
            return 0;
        }
        SEL s = sel_getUid("perfCounterData");
        if (![inner respondsToSelector:s]) {
            return 0;
        }
        id d = ((id(*)(id, SEL))objc_msgSend)(inner, s);
        if (![d isKindOfClass:[NSData class]]) {
            return 0;
        }
        NSData* nd = (NSData*)d;
        size_t n = [nd length];
        if (n > cap) {
            n = cap;
        }
        memcpy(out, [nd bytes], n);
        return n;
    }
}

AneStatus ane_model_set_perf_stats_mask(AneModel* m, uint32_t mask) {
    clear_last_error();
    if (!m || !m->in_memory_model) {
        return ANE_ERR_INVALID_ARG;
    }
    atomic_store(&m->perf_stats_mask, mask);
    SEL s = sel_getUid("setPerfStatsMask:");
    if ([m->in_memory_model respondsToSelector:s]) {
        ((void (*)(id, SEL, unsigned int))objc_msgSend)(m->in_memory_model, s, mask);
    }
    return ANE_OK;
}

uint32_t ane_model_get_perf_stats_mask(const AneModel* m) {
    if (!m) {
        return 0;
    }
    if (m->in_memory_model) {
        SEL s = sel_getUid("perfStatsMask");
        if ([m->in_memory_model respondsToSelector:s]) {
            return (uint32_t)((unsigned int (*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
        }
    }
    return atomic_load(&m->perf_stats_mask);
}

/* `_ANESharedEvents` refuses construction from `+new` / empty-array
 * factories — its factory requires at least one real signal or wait
 * event. Defer building the framework object until the first event is
 * added and rebuild on every subsequent add. The cost is N small
 * rebuilds per chain setup; events are typically tiny in count. */
static void rebuild_shared_events_obj(AneSharedEvents* ev) {
    if (!ev) {
        return;
    }
    if ([ev->signals count] == 0 && [ev->waits count] == 0) {
        if (ev->obj) {
            [ev->obj release];
            ev->obj = nil;
        }
        return;
    }
    SEL s = sel_getUid("sharedEventsWithSignalEvents:waitEvents:");
    id o =
        ((id(*)(Class, SEL, id, id))objc_msgSend)(g_AneSharedEventsCls, s, ev->signals, ev->waits);
    if (!o) {
        return;
    }
    if (ev->obj) {
        [ev->obj release];
    }
    ev->obj = [o retain];
}

AneStatus ane_shared_events_create(AneSharedEvents** out) {
    clear_last_error();
    if (!out) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneSharedEventsCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    AneSharedEvents* ev = (AneSharedEvents*)calloc(1, sizeof(AneSharedEvents));
    if (!ev) {
        return ANE_ERR_OOM;
    }
    ev->signals = [[NSMutableArray alloc] init];
    ev->waits = [[NSMutableArray alloc] init];
    if (!ev->signals || !ev->waits) {
        if (ev->signals) {
            [ev->signals release];
        }
        if (ev->waits) {
            [ev->waits release];
        }
        free(ev);
        return ANE_ERR_OOM;
    }
    *out = ev;
    return ANE_OK;
}

void ane_shared_events_release(AneSharedEvents* ev) {
    if (!ev) {
        return;
    }
    if (ev->obj) {
        [ev->obj release];
    }
    if (ev->signals) {
        [ev->signals release];
    }
    if (ev->waits) {
        [ev->waits release];
    }
    free(ev);
}

AneStatus ane_shared_events_add_signal(AneSharedEvents* ev, uint64_t value, uint32_t symbol_index,
                                       AneEventType event_type, void* mtl_shared_event,
                                       uint64_t agent_mask) {
    clear_last_error();
    if (!ev || !g_AneSharedSignalEventCls) {
        return ANE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        SEL s = sel_getUid("signalEventWithValue:symbolIndex:eventType:sharedEvent:");
        id obj = ((id(*)(Class, SEL, unsigned long long, unsigned int, long long, id))objc_msgSend)(
            g_AneSharedSignalEventCls, s, (unsigned long long)value, (unsigned int)symbol_index,
            (long long)event_type, (id)mtl_shared_event);
        if (!obj) {
            return ANE_ERR_INTERNAL;
        }
        if (agent_mask) {
            SEL am = sel_getUid("setAgentMask:");
            if ([obj respondsToSelector:am]) {
                ((void (*)(id, SEL, unsigned long long))objc_msgSend)(
                    obj, am, (unsigned long long)agent_mask);
            }
        }
        [ev->signals addObject:obj];
        rebuild_shared_events_obj(ev);
    }
    return ANE_OK;
}

AneStatus ane_shared_events_add_wait(AneSharedEvents* ev, uint64_t value, void* mtl_shared_event,
                                     AneEventType event_type) {
    clear_last_error();
    if (!ev || !g_AneSharedWaitEventCls) {
        return ANE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        SEL s = sel_getUid("waitEventWithValue:sharedEvent:eventType:");
        id obj = nil;
        if ([g_AneSharedWaitEventCls respondsToSelector:s]) {
            obj = ((id(*)(Class, SEL, unsigned long long, id, unsigned long long))objc_msgSend)(
                g_AneSharedWaitEventCls, s, (unsigned long long)value, (id)mtl_shared_event,
                (unsigned long long)event_type);
        } else {
            SEL s2 = sel_getUid("waitEventWithValue:sharedEvent:");
            obj = ((id(*)(Class, SEL, unsigned long long, id))objc_msgSend)(
                g_AneSharedWaitEventCls, s2, (unsigned long long)value, (id)mtl_shared_event);
        }
        if (!obj) {
            return ANE_ERR_INTERNAL;
        }
        [ev->waits addObject:obj];
        rebuild_shared_events_obj(ev);
    }
    return ANE_OK;
}

int32_t ane_shared_events_num_signals(const AneSharedEvents* ev) {
    return (ev && ev->signals) ? (int32_t)[ev->signals count] : 0;
}
int32_t ane_shared_events_num_waits(const AneSharedEvents* ev) {
    return (ev && ev->waits) ? (int32_t)[ev->waits count] : 0;
}

/* The setters below mutate `AneRequest` fields that `build_ane_request`
 * reads on the submit/run path. Rejecting writes while it is running is what
 * stops a C-side caller from racing with the worker thread (the Rust
 * wrapper takes `&mut self`, so this is purely defense for C callers). */
#define ANE_REQUEST_SETTER_GUARD(req)   \
    do {                                \
        clear_last_error();             \
        if (!(req))                     \
            return ANE_ERR_INVALID_ARG; \
        if (is_running(req))            \
            return ANE_ERR_BUSY;        \
    } while (0)

AneStatus ane_request_set_weights(AneRequest* req, AneBuffer* weights) {
    ANE_REQUEST_SETTER_GUARD(req);
    req->weights_buf = weights;
    return ANE_OK;
}
AneStatus ane_request_set_procedure_index(AneRequest* req, int32_t proc_idx) {
    ANE_REQUEST_SETTER_GUARD(req);
    return proc_idx == req->procedure_index ? ANE_OK : select_procedure(req, proc_idx);
}
AneStatus ane_request_set_perf_stats(AneRequest* req, AnePerfStats* ps) {
    ANE_REQUEST_SETTER_GUARD(req);
    req->perf_stats = ps;
    return ANE_OK;
}
AneStatus ane_request_set_shared_events(AneRequest* req, AneSharedEvents* ev) {
    ANE_REQUEST_SETTER_GUARD(req);
    req->shared_events = ev;
    return ANE_OK;
}
AneStatus ane_request_set_transaction(AneRequest* req, uint64_t handle) {
    ANE_REQUEST_SETTER_GUARD(req);
    req->transaction_handle = handle;
    return ANE_OK;
}
int32_t ane_request_procedure_index(const AneRequest* req) {
    return req ? req->procedure_index : 0;
}
uint64_t ane_request_transaction(const AneRequest* req) {
    return req ? req->transaction_handle : 0;
}

void* ane_buffer_iosurface_ref(const AneBuffer* buf) {
    return buf ? (void*)buf->surface : NULL;
}

AneStatus ane_buffer_adopt_iosurface(void* iosurface_ref, size_t nbytes, AneBuffer** out) {
    clear_last_error();
    if (!iosurface_ref || !out) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneIOSurfaceCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    IOSurfaceRef s = (IOSurfaceRef)iosurface_ref;
    if (nbytes > IOSurfaceGetAllocSize(s)) {
        set_last_error("surface is %zu bytes, smaller than the requested %zu",
                       IOSurfaceGetAllocSize(s), nbytes);
        return ANE_ERR_INVALID_ARG;
    }
    AneBuffer* b = (AneBuffer*)calloc(1, sizeof(AneBuffer));
    if (!b) {
        return ANE_ERR_OOM;
    }
    CFRetain(s);
    b->surface = s;
    b->nbytes = nbytes;
    @autoreleasepool {
        id wrap = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            g_AneIOSurfaceCls, sel_getUid("objectWithIOSurface:"), s);
        if (!wrap) {
            CFRelease(s);
            free(b);
            return ANE_ERR_INTERNAL;
        }
        b->wrapper = [wrap retain];
    }
    *out = b;
    return ANE_OK;
}

/* `_ANEVirtualClient` is unreachable from unsigned binaries
 * (`+sharedConnection` returns nil). `_ANEClient.beginRealTimeTask` /
 * `endRealTimeTask` are exposed but call into aned over XPC and
 * require the same entitlement chain-dispatch does. Route through
 * `_ANEClient` so the call reaches the framework; on failure surface
 * the entitlement message clearly. */
static AneStatus realtime_task(const char* sel_name) {
    clear_last_error();
    if (!ane_private_load() || !g_AneClientCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id client = make_ane_client();
        if (!client) {
            return ANE_ERR_INTERNAL;
        }
        SEL s = sel_getUid(sel_name);
        AneStatus rc = ANE_OK;
        if (![client respondsToSelector:s]) {
            rc = ANE_ERR_UNSUPPORTED;
        } else {
            BOOL ok = ((BOOL(*)(id, SEL))objc_msgSend)(client, s);
            if (!ok) {
                set_last_error("%s returned NO; requires the appleneuralengine "
                               "realtime entitlement that unsigned binaries lack",
                               sel_name);
            }
            rc = ok ? ANE_OK : ANE_ERR_UNSUPPORTED;
        }
        [client release];
        return rc;
    }
}
AneStatus ane_realtime_task_begin(void) {
    return realtime_task("beginRealTimeTask");
}
AneStatus ane_realtime_task_end(void) {
    return realtime_task("endRealTimeTask");
}

static bool all_bound(const Slot* slots, int32_t count) {
    for (int32_t i = 0; i < count; i++) {
        if (!slots[i].bound) {
            return false;
        }
    }
    return true;
}

AneStatus ane_chain_create(const AneChainStep* steps, int32_t n_steps, AneChain** out) {
    clear_last_error();
    if (!steps || n_steps <= 0 || !out) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneChainingRequestCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    /* Every step must share the same model — the chain dispatch goes
     * through a single `_ANEClient.doEnqueueSetsWithModel:`, so mixing
     * models would silently drop all but the first model's stages. */
    for (int32_t i = 0; i < n_steps; i++) {
        const AneRequest* rq = steps[i].request;
        if (!rq || rq->model != steps[0].request->model) {
            set_last_error("chain step %d: null request, or one from another model", i);
            return ANE_ERR_INVALID_ARG;
        }
        if (!all_bound(rq->inputs, rq->proc->inputs.count) ||
            !all_bound(rq->outputs, rq->proc->outputs.count)) {
            set_last_error("chain step %d: every input and output must be bound", i);
            return ANE_ERR_INVALID_ARG;
        }
    }
    AneModel* anchor = steps[0].request->model;
    AneChain* c = (AneChain*)calloc(1, sizeof(AneChain));
    if (!c) {
        return ANE_ERR_OOM;
    }
    c->model = anchor;
    atomic_init(&c->in_flight, 0);

    @autoreleasepool {
        NSMutableArray* arr = [NSMutableArray array];
        Class outSetsCls = NSClassFromString(@"_ANEIOSurfaceOutputSets");
        for (int32_t i = 0; i < n_steps; i++) {
            AneRequest* rq = steps[i].request;

            /* `inputs:` — array of "input sets". Each set is itself an
             * NSArray of `_ANEIOSurfaceObject` wrappers. Both the set
             * and its members carry a -symbolIndex (stub installed at
             * load time). */
            NSMutableArray* inSets = [NSMutableArray array];
            for (int32_t k = 0; k < rq->proc->inputs.count; k++) {
                AneBuffer* b = rq->inputs[k].bound;
                NSNumber* symbol = rq->proc->inputs.symbols[(NSUInteger)k];
                objc_setAssociatedObject(b->wrapper, &g_ane_symbol_index_key, symbol,
                                         OBJC_ASSOCIATION_RETAIN);
                NSArray* set = @[b->wrapper];
                objc_setAssociatedObject(set, &g_ane_symbol_index_key, symbol,
                                         OBJC_ASSOCIATION_RETAIN);
                [inSets addObject:set];
            }

            /* `outputSets:` — array of `_ANEIOSurfaceOutputSets`. Each
             * wraps an NSArray of `_ANEIOSurfaceObject` as its
             * `outputBuffer`; `statsSurRef` may reuse the same
             * IOSurface wrapper (per probing). */
            NSMutableArray* outSets = [NSMutableArray array];
            for (int32_t k = 0; k < rq->proc->outputs.count; k++) {
                AneBuffer* b = rq->outputs[k].bound;
                NSNumber* symbol = rq->proc->outputs.symbols[(NSUInteger)k];
                objc_setAssociatedObject(b->wrapper, &g_ane_symbol_index_key, symbol,
                                         OBJC_ASSOCIATION_RETAIN);
                NSArray* inner = @[b->wrapper];
                SEL ctorO = sel_getUid("objectWithstatsSurRef:outputBuffer:");
                id setWrap =
                    ((id(*)(Class, SEL, id, id))objc_msgSend)(outSetsCls, ctorO, b->wrapper, inner);
                if (!setWrap) {
                    free(c);
                    return ANE_ERR_INTERNAL;
                }
                objc_setAssociatedObject(setWrap, &g_ane_symbol_index_key, symbol,
                                         OBJC_ASSOCIATION_RETAIN);
                [outSets addObject:setWrap];
            }

            /* `signalEvents:` takes an NSArray of `_ANESharedSignalEvent`
             * (not the `_ANESharedEvents` container). Pass empty array
             * when no events are configured. */
            NSArray* signals = (rq->shared_events && [rq->shared_events->signals count] > 0)
                                   ? (NSArray*)rq->shared_events->signals
                                   : @[];

            SEL s = sel_getUid(
                "chainingRequestWithInputs:outputSets:lbInputSymbolId:lbOutputSymbolId:"
                "procedureIndex:signalEvents:transactionHandle:fwEnqueueDelay:memoryPoolId:");
            id step = ((id(*)(Class, SEL, id, id, long long, long long, id, id, unsigned long long,
                              unsigned long long, unsigned long long))objc_msgSend)(
                g_AneChainingRequestCls, s, inSets, outSets, (long long)steps[i].lb_input_symbol_id,
                (long long)steps[i].lb_output_symbol_id,
                // NOLINTNEXTLINE(readability-redundant-parentheses): @() boxing requires parens
                @(rq->procedure_index), signals, (unsigned long long)rq->transaction_handle,
                (unsigned long long)steps[i].fw_enqueue_delay,
                (unsigned long long)steps[i].memory_pool_id);
            if (!step) {
                free(c);
                return ANE_ERR_INTERNAL;
            }
            [arr addObject:step];
        }
        c->req_obj = [arr retain];
    }
    *out = c;
    return ANE_OK;
}

/* The model object to send to `aned`, or nil with the last error set. XPC throws
 * on an object that is not NSSecureCoding, which `_ANEInMemoryModel` is not, so
 * every call that crosses to `aned` gets its model from here.
 *
 * An `_ANEModel` handle exists only in processes with Apple's
 * entitlements: `aned` demands a sandbox extension for the model's bundle. */
static id model_for_xpc(const AneModel* m) {
    id model = m->xpc_model ? m->xpc_model : m->in_memory_model;
    if (![model conformsToProtocol:@protocol(NSSecureCoding)]) {
        set_last_error("the model cannot be sent to aned: it is not NSSecureCoding, and this "
                       "process could not obtain an _ANEModel handle for it");
        return nil;
    }
    return model;
}

AneStatus ane_chain_prepare(AneChain* chain, AneQoS qos) {
    clear_last_error();
    if (!chain || !chain->model || !chain->model->client) {
        return ANE_ERR_INVALID_ARG;
    }
    id model = model_for_xpc(chain->model);
    if (!model) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        NSError* e = nil;
        id first = [(NSArray*)chain->req_obj firstObject];
        if (!first) {
            return ANE_ERR_INVALID_ARG;
        }
        SEL s = sel_getUid("doPrepareChainingWithModel:options:chainingReq:qos:error:");
        if (![chain->model->client respondsToSelector:s]) {
            return ANE_ERR_UNSUPPORTED;
        }
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError**))objc_msgSend)(
            chain->model->client, s, model, @{}, first, (qos ? qos : ANE_QOS_DEFAULT), &e);
        if (!ok) {
            if (e) {
                set_last_error("chain prepare: %s", [[e localizedDescription] UTF8String]);
            }
            return ANE_ERR_EVAL;
        }
        return ANE_OK;
    }
}

AneStatus ane_chain_enqueue(AneChain* chain, AneQoS qos) {
    clear_last_error();
    if (!chain || !chain->model || !chain->model->client) {
        return ANE_ERR_INVALID_ARG;
    }
    id model = model_for_xpc(chain->model);
    if (!model) {
        return ANE_ERR_UNSUPPORTED;
    }
    int expected = 0;
    if (!atomic_compare_exchange_strong(&chain->in_flight, &expected, 1)) {
        return ANE_ERR_BUSY;
    }
    @autoreleasepool {
        NSError* e = nil;
        SEL s = sel_getUid("doEnqueueSetsWithModel:outputSet:options:qos:error:");
        if (![chain->model->client respondsToSelector:s]) {
            atomic_store(&chain->in_flight, 0);
            return ANE_ERR_UNSUPPORTED;
        }
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError**))objc_msgSend)(
            chain->model->client, s, model, chain->req_obj, @{}, (qos ? qos : ANE_QOS_DEFAULT), &e);
        chain->last_status = ok ? ANE_OK : ANE_ERR_EVAL;
        atomic_store(&chain->in_flight, 0);
        return chain->last_status;
    }
}

/* `doEnqueueSetsWithModel:` is synchronous, so enqueue already blocks
 * until the chain completes. `wait` exists for API symmetry with
 * `ane_request_wait` and just returns the last enqueue's status.
 * `timeout_ms` is ignored. */
AneStatus ane_chain_wait(AneChain* chain, int32_t timeout_ms) {
    (void)timeout_ms;
    if (!chain) {
        return ANE_ERR_INVALID_ARG;
    }
    return chain->last_status;
}

void ane_chain_release(AneChain* chain) {
    if (!chain) {
        return;
    }
    if (chain->req_obj) {
        [chain->req_obj release];
    }
    free(chain);
}

struct AneSessionHint {
    AneSessionHintKind kind;
};

static const char* ns_string_or_empty(NSString* s) {
    if (![s isKindOfClass:[NSString class]]) {
        return "";
    }
    const char* u = [s UTF8String];
    return u ? u : "";
}

/* `_ANEInMemoryModel` doesn't expose UUID / sourceURL / modelURL /
 * key / cacheURLIdentifier / identifierSource — those live on
 * `_ANEModel`. When the bridge has a cache-derived `_ANEModel`
 * (populated by `+modelWithCacheURLIdentifier:` at open time),
 * route accessors there; otherwise return the empty/zero default. */
static id model_with_metadata(const AneModel* m) {
    if (!m) {
        return nil;
    }
    if (m->xpc_model) {
        return m->xpc_model;
    }
    return m->in_memory_model;
}

const char* ane_model_uuid(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return "";
    }
    SEL s = sel_getUid("UUID");
    if (![mdl respondsToSelector:s]) {
        return "";
    }
    id u = ((id(*)(id, SEL))objc_msgSend)(mdl, s);
    if ([u isKindOfClass:[NSUUID class]]) {
        return ns_string_or_empty([(NSUUID*)u UUIDString]);
    }
    return ns_string_or_empty(u);
}

const char* ane_model_source_url(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return "";
    }
    SEL s = sel_getUid("sourceURL");
    if (![mdl respondsToSelector:s]) {
        return "";
    }
    id u = ((id(*)(id, SEL))objc_msgSend)(mdl, s);
    if ([u isKindOfClass:[NSURL class]]) {
        return ns_string_or_empty([(NSURL*)u absoluteString]);
    }
    return ns_string_or_empty(u);
}

const char* ane_model_model_url(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return "";
    }
    SEL s = sel_getUid("modelURL");
    if (![mdl respondsToSelector:s]) {
        return "";
    }
    id u = ((id(*)(id, SEL))objc_msgSend)(mdl, s);
    if ([u isKindOfClass:[NSURL class]]) {
        return ns_string_or_empty([(NSURL*)u absoluteString]);
    }
    return ns_string_or_empty(u);
}

const char* ane_model_key(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return "";
    }
    SEL s = sel_getUid("key");
    if (![mdl respondsToSelector:s]) {
        return "";
    }
    return ns_string_or_empty(((id(*)(id, SEL))objc_msgSend)(mdl, s));
}

const char* ane_model_cache_url_identifier(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return "";
    }
    SEL s = sel_getUid("cacheURLIdentifier");
    if (![mdl respondsToSelector:s]) {
        return "";
    }
    return ns_string_or_empty(((id(*)(id, SEL))objc_msgSend)(mdl, s));
}

int64_t ane_model_identifier_source(const AneModel* m) {
    id mdl = model_with_metadata(m);
    if (!mdl) {
        return 0;
    }
    SEL s = sel_getUid("identifierSource");
    if (![mdl respondsToSelector:s]) {
        return 0;
    }
    return (int64_t)((long long (*)(id, SEL))objc_msgSend)(mdl, s);
}

AneStatus ane_model_reset_on_unload(AneModel* m) {
    clear_last_error();
    if (!m || !m->in_memory_model) {
        return ANE_ERR_INVALID_ARG;
    }
    SEL s = sel_getUid("resetOnUnload");
    if (![m->in_memory_model respondsToSelector:s]) {
        return ANE_ERR_UNSUPPORTED;
    }
    ((void (*)(id, SEL))objc_msgSend)(m->in_memory_model, s);
    return ANE_OK;
}

AneStatus ane_model_unload(AneModel* m) {
    clear_last_error();
    if (!m) {
        set_last_error("null model");
        return ANE_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        return unload_program(m);
    }
}

AneStatus ane_model_new_instance(AneModel* src, const AneModelInstanceParams* params, AneQoS qos,
                                 AneModel** out) {
    clear_last_error();
    (void)params;
    if (!src || !src->client || !src->in_memory_model || !out) {
        return ANE_ERR_INVALID_ARG;
    }
    Class mipCls = NSClassFromString(@"_ANEModelInstanceParameters");
    Class pdCls = NSClassFromString(@"_ANEProcedureData");
    if (!mipCls || !pdCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    id model = model_for_xpc(src);
    if (!model) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        NSError* e = nil;
        SEL s = sel_getUid("loadModelNewInstance:options:modelInstParams:qos:error:");
        if (![src->client respondsToSelector:s]) {
            return ANE_ERR_UNSUPPORTED;
        }

        /* The `modelInstParams:` slot expects an
         * `_ANEModelInstanceParameters` whose `procedureArray` is an
         * NSArray of `_ANEProcedureData` (one per procedure of the
         * source model). The framework reads `procedureArray` on the
         * params during load. For a plain "clone" instance with no
         * per-procedure overrides, build one empty entry per
         * procedure. */
        NSMutableArray* parr = [NSMutableArray arrayWithCapacity:(NSUInteger)src->num_procs];
        for (int32_t i = 0; i < src->num_procs; i++) {
            NSNumber* idx_obj =
                @(i); // NOLINT(readability-redundant-parentheses): @() boxing requires parens
            id pd = ((id(*)(Class, SEL, id, id))objc_msgSend)(
                pdCls, sel_getUid("procedureDataWithSymbol:weightArray:"), idx_obj, @[]);
            if (pd) {
                [parr addObject:pd];
            }
        }
        id inst_params = ((id(*)(Class, SEL, id, id))objc_msgSend)(
            mipCls, sel_getUid("withProcedureData:procedureArray:"), (id)nil, parr);
        if (!inst_params) {
            set_last_error(
                "ane_model_new_instance: _ANEModelInstanceParameters factory returned nil");
            return ANE_ERR_INTERNAL;
        }

        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError**))objc_msgSend)(
            src->client, s, model, @{}, inst_params, (qos ? qos : ANE_QOS_DEFAULT), &e);
        if (!ok) {
            if (e) {
                set_last_error("new_instance loadModelNewInstance: %s",
                               [[e localizedDescription] UTF8String]);
            }
            return ANE_ERR_LOAD;
        }

        AneModel* m = (AneModel*)calloc(1, sizeof(AneModel));
        if (!m) {
            return ANE_ERR_OOM;
        }
        m->in_memory_model = [src->in_memory_model retain];
        m->client = [src->client retain];
        m->compile_qos = qos ? qos : ANE_QOS_DEFAULT;
        atomic_store(&m->loaded, true);
        m->is_secondary_instance = true;
        AneStatus dst = parse_loaded_schema(m);
        if (dst != ANE_OK) {
            ane_model_close(m);
            return dst;
        }
        *out = m;
        return ANE_OK;
    }
}

int32_t ane_client_num_connections(void) {
    if (!ane_private_load() || !g_AneClientCls) {
        return 0;
    }
    @autoreleasepool {
        id client = make_ane_client();
        if (!client) {
            return 0;
        }
        SEL s = sel_getUid("connectionsUsedForLoadingModels");
        int32_t n = 0;
        if ([client respondsToSelector:s]) {
            id arr = ((id(*)(id, SEL))objc_msgSend)(client, s);
            if ([arr isKindOfClass:[NSArray class]]) {
                n = (int32_t)[(NSArray*)arr count];
            }
        }
        [client release];
        return n;
    }
}

bool ane_model_is_virtual_client(const AneModel* m) {
    if (!m || !m->client) {
        return false;
    }
    SEL s = sel_getUid("isVirtualClient");
    if (![m->client respondsToSelector:s]) {
        return false;
    }
    return ((BOOL(*)(id, SEL))objc_msgSend)(m->client, s) ? true : false;
}

AneStatus ane_session_hint_create(AneSessionHintKind kind, AneSessionHint** out) {
    clear_last_error();
    if (!out) {
        return ANE_ERR_INVALID_ARG;
    }
    AneSessionHint* h = (AneSessionHint*)calloc(1, sizeof(AneSessionHint));
    if (!h) {
        return ANE_ERR_OOM;
    }
    h->kind = kind;
    *out = h;
    return ANE_OK;
}

void ane_session_hint_release(AneSessionHint* h) {
    if (h) {
        free(h);
    }
}

AneStatus ane_model_apply_session_hint(AneModel* m, const AneSessionHint* h,
                                       char** out_report_json) {
    clear_last_error();
    if (!m || !m->client || !m->in_memory_model || !h) {
        return ANE_ERR_INVALID_ARG;
    }
    if (out_report_json) {
        *out_report_json = NULL;
    }
    id model = model_for_xpc(m);
    if (!model) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        SEL s = sel_getUid("sessionHintWithModel:hint:options:report:error:");
        if (![m->client respondsToSelector:s]) {
            return ANE_ERR_UNSUPPORTED;
        }
        NSError* e = nil;
        NSNumber* hint_num = @((int)h->kind);
        /* `report:` is a plain object slot — caller supplies a mutable
         * dictionary the framework populates. */
        NSMutableDictionary* report = [NSMutableDictionary dictionary];
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, id, NSError**))objc_msgSend)(
            m->client, s, model, hint_num, @{}, report, &e);
        if (!ok) {
            if (e) {
                set_last_error("sessionHintWithModel: %s", [[e localizedDescription] UTF8String]);
            }
            return ANE_ERR_INTERNAL;
        }
        if (out_report_json && report.count > 0) {
            NSError* je = nil;
            NSData* json = [NSJSONSerialization dataWithJSONObject:report
                                                           options:(NSJSONWritingOptions)0
                                                             error:&je];
            if (json) {
                size_t n = [json length];
                char* buf = (char*)malloc(n + 1);
                if (buf) {
                    memcpy(buf, [json bytes], n);
                    buf[n] = '\0';
                    *out_report_json = buf;
                }
            }
        }
        return ANE_OK;
    }
}

const char* ane_perf_counter_name(int32_t counter_idx) {
    if (!ane_private_load() || !g_AnePerfStatsCls) {
        return "";
    }
    static __thread char buf[256];
    buf[0] = '\0';
    @autoreleasepool {
        id ps = ((id(*)(Class, SEL, unsigned long long))objc_msgSend)(
            g_AnePerfStatsCls, sel_getUid("statsWithHardwareExecutionNS:"), (unsigned long long)0);
        if (!ps) {
            return "";
        }
        /* `+statsWith…` returns an autoreleased object — do NOT release. */
        SEL s = sel_getUid("stringForPerfCounter:");
        if ([ps respondsToSelector:s]) {
            id str = ((id(*)(id, SEL, int))objc_msgSend)(ps, s, (int)counter_idx);
            if ([str isKindOfClass:[NSString class]]) {
                const char* u = [(NSString*)str UTF8String];
                if (u) {
                    strncpy(buf, u, sizeof(buf) - 1);
                    buf[sizeof(buf) - 1] = '\0';
                }
            }
        }
    }
    return buf;
}

AneStatus ane_perf_stats_emit_signpost(const AnePerfStats* ps, uint64_t model_string_id) {
    clear_last_error();
    if (!ps || !ps->obj) {
        return ANE_ERR_INVALID_ARG;
    }
    SEL s = sel_getUid("emitPerfcounterSignpostsWithModelStringID:");
    if (![ps->obj respondsToSelector:s]) {
        return ANE_ERR_UNSUPPORTED;
    }
    ((void (*)(id, SEL, unsigned long long))objc_msgSend)(ps->obj, s,
                                                          (unsigned long long)model_string_id);
    return ANE_OK;
}

int32_t ane_request_num_perf_stats(const AneRequest* req) {
    if (!req) {
        return 0;
    }
    if (!req->perf_stats || !req->perf_stats->obj) {
        return 0;
    }
    return 1;
}

AnePerfStats* ane_request_perf_stats_at(const AneRequest* req, int32_t idx) {
    if (!req || idx != 0) {
        return NULL;
    }
    return req->perf_stats;
}

/* Try every documented construction path for `_ANEVirtualClient`.
 * Entitled binaries get a real instance via `+sharedConnection`;
 * unsigned binaries get nil from every path and fall through to
 * Unsupported. Returns retained reference; caller releases. */
static id ane_acquire_virtual_client(void) {
    if (!g_AneVirtualClientCls) {
        return nil;
    }
    Class c = g_AneVirtualClientCls;
    SEL shared = sel_getUid("sharedConnection");
    if ([c respondsToSelector:shared]) {
        id v = ((id(*)(Class, SEL))objc_msgSend)(c, shared);
        if (v) {
            return [v retain];
        }
    }
    SEL initSingleton = sel_getUid("initWithSingletonAccess");
    id alloced = ((id(*)(Class, SEL))objc_msgSend)(c, sel_getUid("alloc"));
    if (alloced) {
        id v = ((id(*)(id, SEL))objc_msgSend)(alloced, initSingleton);
        if (v) {
            return v;
        }
    }
    id n = ((id(*)(Class, SEL))objc_msgSend)(c, sel_getUid("new"));
    if (n) {
        return n;
    }
    return nil;
}

AneStatus ane_decompress_weights(const void* compressed, size_t cn, void** out_bytes,
                                 size_t* out_nbytes) {
    clear_last_error();
    if (!compressed || !out_bytes || !out_nbytes) {
        return ANE_ERR_INVALID_ARG;
    }
    if (!ane_private_load() || !g_AneVirtualClientCls) {
        return ANE_ERR_UNSUPPORTED;
    }
    @autoreleasepool {
        id vc = ane_acquire_virtual_client();
        if (!vc) {
            set_last_error("ane_decompress_weights: could not acquire "
                           "_ANEVirtualClient (sharedConnection returns nil "
                           "without the appleneuralengine entitlement)");
            return ANE_ERR_UNSUPPORTED;
        }
        SEL s = sel_getUid("parallelDecompressedData:");
        if (![vc respondsToSelector:s]) {
            [vc release];
            return ANE_ERR_UNSUPPORTED;
        }
        NSData* in = [NSData dataWithBytes:compressed length:cn];
        id out = ((id(*)(id, SEL, id))objc_msgSend)(vc, s, in);
        [vc release];
        if (![out isKindOfClass:[NSData class]]) {
            return ANE_ERR_INTERNAL;
        }
        NSData* od = (NSData*)out;
        size_t n = [od length];
        void* buf = malloc(n);
        if (!buf) {
            return ANE_ERR_OOM;
        }
        memcpy(buf, [od bytes], n);
        *out_bytes = buf;
        *out_nbytes = n;
        return ANE_OK;
    }
}
