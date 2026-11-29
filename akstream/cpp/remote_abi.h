// The C interface between akstream._core.io and a remote-file plugin (akstream._xrootd), so that the plugin, which links
// the XRootD client, is a separate extension: akstream._core.io loads and works without it. The plugin hands this table
// in a PyCapsule named "akstream.remote"; every function returns 0 / a handle on success, else fills `err` (and sets
// *timed_out when the server did not answer in time).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define AKS_REMOTE_ABI 1

struct aks_remote {
    int abi;  // AKS_REMOTE_ABI
    void *(*open)(const char *url, double timeout, char *err, size_t errlen, int *timed_out);
    int (*size)(void *handle, uint64_t *out, char *err, size_t errlen, int *timed_out);
    // fill dst[i] with len[i] bytes at off[i], for i < n (thread-safe)
    int (*fetch)(void *handle, size_t n, const uint64_t *off, const uint64_t *len, uint8_t *const *dst, char *err,
                 size_t errlen, int *timed_out);
    void (*close)(void *handle);
};
