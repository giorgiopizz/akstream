// akstream._xrootd5 / _xrootd6: root:// files for akstream._core.io, through the XRootD client (XrdCl) of XRootD 5 or 6.
//
// A separate extension that hands akstream._core.io the C table of cpp/remote_abi.h in a capsule. It is compiled twice,
// against the headers of the oldest supported release of each major version (cpp/xrootd5, cpp/xrootd6), with the
// module name in AKS_XRD_MODULE, and is not linked to libXrdCl: akstream.root first loads the libXrdCl of the installed
// xrootd Python package into the global symbol scope, then imports the plugin of its major version, so that akstream,
// ROOT and uproot share one XRootD client in a process. fetch() is one vector read per group of at most 1024 pieces
// (the kXR_readv limit), each piece at most 2 MB (larger ranges are split); the timeout is XrdCl's per-request timeout
// in whole seconds.
#include <nanobind/nanobind.h>

#include <XrdCl/XrdClFile.hh>
#include <XrdCl/XrdClXRootDResponses.hh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "cpp/remote_abi.h"

namespace nb = nanobind;

namespace {

constexpr size_t kMaxPieces = 1024;
constexpr uint64_t kMaxPiece = 2097136;  // XrdProto::maxRVdsz

struct Handle {
    XrdCl::File file;
    uint16_t timeout = 0;
    std::string url;
};

void report(const XrdCl::XRootDStatus &st, char *err, size_t errlen, int *timed_out) {
    std::snprintf(err, errlen, "%s", st.ToString().c_str());
    *timed_out = st.code == XrdCl::errOperationExpired || st.code == XrdCl::errSocketTimeout;
}

void *x_open(const char *url, double timeout, char *err, size_t errlen, int *timed_out) {
    auto *h = new Handle;
    h->url = url;
    h->timeout = timeout < 0 ? 0 : uint16_t(std::min(65535.0, std::max(1.0, std::ceil(timeout))));
    XrdCl::XRootDStatus st = h->file.Open(url, XrdCl::OpenFlags::Read, XrdCl::Access::None, h->timeout);
    if (!st.IsOK()) {
        report(st, err, errlen, timed_out);
        delete h;
        return nullptr;
    }
    return h;
}

int x_size(void *p, uint64_t *out, char *err, size_t errlen, int *timed_out) {
    auto *h = static_cast<Handle *>(p);
    XrdCl::StatInfo *info = nullptr;
    XrdCl::XRootDStatus st = h->file.Stat(false, info, h->timeout);
    if (!st.IsOK() || !info) {
        report(st, err, errlen, timed_out);
        delete info;
        return 1;
    }
    *out = info->GetSize();
    delete info;
    return 0;
}

int x_fetch(void *p, size_t n, const uint64_t *off, const uint64_t *len, uint8_t *const *dst, char *err, size_t errlen,
            int *timed_out) {
    auto *h = static_cast<Handle *>(p);
    XrdCl::ChunkList pieces;
    for (size_t i = 0; i < n; ++i)
        for (uint64_t at = 0; at < len[i]; at += kMaxPiece) {
            uint64_t k = std::min(kMaxPiece, len[i] - at);
            pieces.emplace_back(off[i] + at, uint32_t(k), dst[i] + at);
        }
    for (size_t g = 0; g < pieces.size(); g += kMaxPieces) {
        XrdCl::ChunkList group(pieces.begin() + g, pieces.begin() + std::min(pieces.size(), g + kMaxPieces));
        uint64_t want = 0;
        for (auto &c : group) want += c.length;
        XrdCl::VectorReadInfo *info = nullptr;
        XrdCl::XRootDStatus st = h->file.VectorRead(group, nullptr, info, h->timeout);
        if (!st.IsOK()) {
            report(st, err, errlen, timed_out);
            delete info;
            return 1;
        }
        uint64_t got = info ? info->GetSize() : 0;
        delete info;
        if (got != want) {
            std::snprintf(err, errlen, "vector read returned %llu of %llu bytes", (unsigned long long)got,
                          (unsigned long long)want);
            *timed_out = 0;
            return 1;
        }
    }
    return 0;
}

// Close is asynchronous, so that it never blocks: the XRootD Python bindings (XRootD.client, imported by uproot and
// fsspec-xrootd) stop the client's threads in an atexit handler, and a synchronous Close of a file that Python frees
// after it (at interpreter exit) would wait forever. The handle is deleted when the reply arrives; when the client is
// stopped it never does, and the handle is left to the exiting process (a read-only file: nothing to lose).
struct CloseHandler : XrdCl::ResponseHandler {
    Handle *h;
    explicit CloseHandler(Handle *h) : h(h) {}
    void HandleResponse(XrdCl::XRootDStatus *status, XrdCl::AnyObject *response) override {
        delete status;
        delete response;
        delete h;
        delete this;
    }
};

void x_close(void *p) {
    auto *h = static_cast<Handle *>(p);
    auto *handler = new CloseHandler(h);
    XrdCl::XRootDStatus st = h->file.Close(handler, h->timeout);
    if (!st.IsOK()) delete handler;  // not sent: the handle is left as it is (its destructor would close again)
}

const aks_remote kTable = {AKS_REMOTE_ABI, x_open, x_size, x_fetch, x_close};

}  // namespace

NB_MODULE(AKS_XRD_MODULE, m) {
    m.doc() = "root:// files for akstream._core.io through the XRootD client";
    m.def("table", [] { return nb::capsule(&kTable, "akstream.remote"); });
}
