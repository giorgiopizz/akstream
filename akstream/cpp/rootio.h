// rootio: ROOT TTree reading and writing, from the file format itself (no ROOT, no uproot).
//
// A C++ port of rootrs (TFile header, TKey, TDirectory key lists, TBufferFile object / class references, the
// TTree / TBranch / TBranchElement / TLeaf streamers, TBasket layout, ROOT compression blocks), cross-checked against
// ROOT's TBufferFile / TBasket sources and uproot's readers and writers. The bytes come from a Source (a mapped local
// file, or the ranges an HTTP / XRootD client fetched), so the same planning and decompression serve every protocol.
//
// Reading: every basket of every requested branch is planned first (where each lands in the output, for jagged branches
// from fLast in the basket key, without decompressing), the outputs are allocated once, then all baskets of all branches
// are decompressed in one parallel pass, flat ones straight into the output, and byte-swapped in place.
// Writing: TTree with scalar, fixed-size array and NanoAOD-style jagged (x[nX] with a counter) branches, streamed: each
// extend() is one cluster (one basket per branch, compressed in parallel), the TTree metadata is written at close().
#pragma once

#include <libdeflate.h>
#if __has_include(<lz4.h>)
#include <lz4.h>
#else  // the three functions used, from the stable LZ4 API (liblz4.so.1)
extern "C" {
int LZ4_compressBound(int inputSize);
int LZ4_compress_default(const char *src, char *dst, int srcSize, int dstCapacity);
int LZ4_decompress_safe(const char *src, char *dst, int compressedSize, int dstCapacity);
}
#endif
#include <lzma.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rootio {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

// ---------------------------------------------------------------- errors
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct TimeoutError : Error {  // a remote request that got no answer in time (Python TimeoutError)
    using Error::Error;
};
struct MissingError : Error {  // no such key / branch (Python KeyError)
    using Error::Error;
};
struct NoFileError : MissingError {  // no such file (Python FileNotFoundError)
    using MissingError::MissingError;
};
struct UsageError : Error {  // a bad argument: a name written twice, a shape that does not fit (Python ValueError)
    using Error::Error;
};

template <class... A>
std::string cat(A &&...a) {
    std::ostringstream s;
    (s << ... << a);
    return s.str();
}
template <class... A>
[[noreturn]] void fail(A &&...a) {
    throw Error(cat(std::forward<A>(a)...));
}

// ---------------------------------------------------------------- threads
// f(i) for i in [0, n) on up to `threads` threads (<= 1: inline); the first exception is rethrown after all joined
template <class F>
void parallel_for(size_t n, int threads, F &&f) {
    if (threads <= 1 || n <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::exception_ptr err;
    std::mutex m;
    auto work = [&] {
        try {
            for (;;) {
                size_t i = next++;
                if (i >= n) break;
                f(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> g(m);
            if (!err) err = std::current_exception();
            next = n;
        }
    };
    size_t k = std::min<size_t>(threads, n);
    std::vector<std::thread> pool;
    pool.reserve(k - 1);
    for (size_t t = 1; t < k; ++t) pool.emplace_back(work);
    work();
    for (auto &t : pool) t.join();
    if (err) std::rethrow_exception(err);
}

// ---------------------------------------------------------------- big-endian helpers
inline u16 bswap(u16 v) { return __builtin_bswap16(v); }
inline u32 bswap(u32 v) { return __builtin_bswap32(v); }
inline u64 bswap(u64 v) { return __builtin_bswap64(v); }

template <class T>
T load_be(const u8 *p) {
    if constexpr (sizeof(T) == 1) {
        T v;
        std::memcpy(&v, p, 1);
        return v;
    } else {
        using U = std::conditional_t<sizeof(T) == 2, u16, std::conditional_t<sizeof(T) == 4, u32, u64>>;
        U u;
        std::memcpy(&u, p, sizeof u);
        u = bswap(u);
        T v;
        std::memcpy(&v, &u, sizeof v);
        return v;
    }
}

// in place, `size` bytes per item (1, 2, 4, 8)
inline void swap_in_place(u8 *buf, size_t nbytes, size_t size) {
    switch (size) {
        case 2:
            for (size_t i = 0; i + 2 <= nbytes; i += 2) {
                u16 v;
                std::memcpy(&v, buf + i, 2);
                v = bswap(v);
                std::memcpy(buf + i, &v, 2);
            }
            break;
        case 4:
            for (size_t i = 0; i + 4 <= nbytes; i += 4) {
                u32 v;
                std::memcpy(&v, buf + i, 4);
                v = bswap(v);
                std::memcpy(buf + i, &v, 4);
            }
            break;
        case 8:
            for (size_t i = 0; i + 8 <= nbytes; i += 8) {
                u64 v;
                std::memcpy(&v, buf + i, 8);
                v = bswap(v);
                std::memcpy(buf + i, &v, 8);
            }
            break;
        default:
            break;
    }
}

// src (big-endian items of `size` bytes) to dst in native order, in one pass
template <class U>
inline void copy_swap_as(const u8 *src, u8 *dst, size_t nbytes) {
    const size_t n = nbytes / sizeof(U);
    for (size_t i = 0; i < n; ++i) {
        U v;
        std::memcpy(&v, src + i * sizeof(U), sizeof(U));
        v = bswap(v);
        std::memcpy(dst + i * sizeof(U), &v, sizeof(U));
    }
}

inline void copy_swap(const u8 *src, u8 *dst, size_t nbytes, size_t size) {
    switch (size) {
        case 2: copy_swap_as<u16>(src, dst, nbytes); break;
        case 4: copy_swap_as<u32>(src, dst, nbytes); break;
        case 8: copy_swap_as<u64>(src, dst, nbytes); break;
        default: std::memcpy(dst, src, nbytes); break;
    }
}

// ---------------------------------------------------------------- cursor (TBufferFile conventions)
constexpr u32 kByteCountMask = 0x40000000;
constexpr u16 kByteCountVMask = 0x4000;
constexpr u32 kClassMask = 0x80000000;
constexpr u32 kNewClassTag = 0xFFFFFFFF;
constexpr u64 kMapOffset = 2;
constexpr u32 kIsReferenced = 1 << 4;

struct Header {
    bool has_end;
    size_t end;
    u16 version;
};

struct Cursor {
    const u8 *buf;
    size_t len;
    size_t pos = 0;
    // added to pos for the TBufferFile displacement that keys the object / class reference map (the TKey length for
    // objects read from a key)
    size_t origin;

    Cursor(const u8 *b, size_t n, size_t origin_ = 0) : buf(b), len(n), origin(origin_) {}

    u64 displacement() const { return pos + origin; }
    const u8 *bytes(size_t n) {
        if (pos + n > len) fail("buffer overrun: need ", n, " bytes at ", pos, " of ", len);
        const u8 *p = buf + pos;
        pos += n;
        return p;
    }
    void skip(size_t n) { bytes(n); }
    void seek(size_t p) {
        if (p > len) fail("seek past the end of a buffer (", p, " > ", len, ")");
        pos = p;
    }
    template <class T>
    T be() {
        return load_be<T>(bytes(sizeof(T)));
    }
    u8 u8_() { return be<u8>(); }
    u16 u16_() { return be<u16>(); }
    i16 i16_() { return be<i16>(); }
    u32 u32_() { return be<u32>(); }
    i32 i32_() { return be<i32>(); }
    i64 i64_() { return be<i64>(); }
    u32 peek_u32() const {
        if (pos + 4 > len) fail("buffer overrun peeking 4 bytes");
        return load_be<u32>(buf + pos);
    }
    // TString: 1-byte length, or 255 followed by a 4-byte length
    std::string string() {
        size_t n = u8_();
        if (n == 255) n = u32_();
        const u8 *p = bytes(n);
        return std::string(reinterpret_cast<const char *>(p), n);
    }
    // NUL-terminated (class names after kNewClassTag)
    std::string cstring() {
        const u8 *p = buf + pos;
        const void *z = std::memchr(p, 0, len - pos);
        if (!z) fail("unterminated C string");
        size_t n = static_cast<const u8 *>(z) - p;
        pos += n + 1;
        return std::string(reinterpret_cast<const char *>(p), n);
    }
    // byte count + version
    Header header() {
        u32 first = peek_u32();
        if (first & kByteCountMask) {
            size_t start = pos;
            pos += 4;
            size_t count = first & ~kByteCountMask;
            u16 v = u16_();
            return {true, start + 4 + count, v};
        }
        return {false, 0, u16_()};
    }
    void skip_object() {
        size_t start = pos;
        Header h = header();
        if (!h.has_end) fail("cannot skip an object without a byte count at ", start);
        seek(h.end);
    }
    void finish(const Header &h) {
        if (h.has_end) seek(h.end);
    }
    // TObject base; its fUniqueID
    u32 tobject() {
        u16 v = u16_();
        if (v & kByteCountVMask) skip(4);
        u32 id = u32_();  // fUniqueID
        u32 bits = u32_();
        if (bits & kIsReferenced) skip(2);
        return id;
    }
    std::pair<std::string, std::string> tnamed() {
        Header h = header();
        tobject();
        std::string name = string();
        std::string title = string();
        finish(h);
        return {name, title};
    }
};

// ---------------------------------------------------------------- XXH64 (the checksum of ROOT's LZ4 blocks)
// the reference algorithm (xxhash.h, BSD-2), little-endian reads: here so that no xxhash header is needed
inline u64 xxh64(const u8 *p, size_t n, u64 seed = 0) {
    constexpr u64 P1 = 11400714785074694791ULL, P2 = 14029467366897019727ULL, P3 = 1609587929392839161ULL,
                  P4 = 9650029242287828579ULL, P5 = 2870177450012600261ULL;
    auto rotl = [](u64 x, int r) { return (x << r) | (x >> (64 - r)); };
    auto rd64 = [](const u8 *q) { u64 v; std::memcpy(&v, q, 8); return v; };  // little-endian hosts only (x86, arm64)
    auto rd32 = [](const u8 *q) { u32 v; std::memcpy(&v, q, 4); return v; };
    auto round = [&](u64 acc, u64 in) { return rotl(acc + in * P2, 31) * P1; };
    auto merge = [&](u64 acc, u64 v) { return (acc ^ round(0, v)) * P1 + P4; };
    const u8 *end = p + n;
    u64 h;
    if (n >= 32) {
        u64 v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        for (; p + 32 <= end; p += 32) {
            v1 = round(v1, rd64(p)), v2 = round(v2, rd64(p + 8)), v3 = round(v3, rd64(p + 16)), v4 = round(v4, rd64(p + 24));
        }
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        h = merge(merge(merge(merge(h, v1), v2), v3), v4);
    } else {
        h = seed + P5;
    }
    h += u64(n);
    for (; p + 8 <= end; p += 8) h = rotl(h ^ round(0, rd64(p)), 27) * P1 + P4;
    if (p + 4 <= end) h = rotl(h ^ (u64(rd32(p)) * P1), 23) * P2 + P3, p += 4;
    for (; p < end; ++p) h = rotl(h ^ (u64(*p) * P5), 11) * P1;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

// ---------------------------------------------------------------- compression blocks (R__unzip / R__zip)
// each block: 2-byte algorithm tag, 1-byte method, 3-byte LE compressed size, 3-byte LE uncompressed size; LZ4 blocks
// carry an 8-byte xxhash64 checksum of the compressed bytes before the LZ4 block
constexpr size_t kBlockHeader = 9;
constexpr size_t kMaxBlock = 0xFFFFFF;

struct Inflater {
    libdeflate_decompressor *p = libdeflate_alloc_decompressor();
    ~Inflater() { libdeflate_free_decompressor(p); }
};
struct ZstdD {
    ZSTD_DCtx *p = ZSTD_createDCtx();
    ~ZstdD() { ZSTD_freeDCtx(p); }
};
struct ZstdC {
    ZSTD_CCtx *p = ZSTD_createCCtx();
    ~ZstdC() { ZSTD_freeCCtx(p); }
};
struct Deflaters {
    libdeflate_compressor *p[13] = {};
    libdeflate_compressor *get(int level) {
        if (!p[level]) p[level] = libdeflate_alloc_compressor(level);
        if (!p[level]) fail("zlib: cannot make a level-", level, " compressor");
        return p[level];
    }
    ~Deflaters() {
        for (auto *c : p)
            if (c) libdeflate_free_compressor(c);
    }
};

inline void decompress_block(const char tag[2], const u8 *src, size_t n, u8 *dst, size_t m) {
    if (tag[0] == 'Z' && tag[1] == 'L') {
        thread_local Inflater inf;
        size_t got = 0;
        auto r = libdeflate_zlib_decompress(inf.p, src, n, dst, m, &got);
        if (r != LIBDEFLATE_SUCCESS || got != m) fail("zlib: corrupt block (", int(r), ", ", got, " of ", m, " bytes)");
    } else if (tag[0] == 'Z' && tag[1] == 'S') {
        thread_local ZstdD z;
        size_t got = ZSTD_decompressDCtx(z.p, dst, m, src, n);
        if (ZSTD_isError(got) || got != m) fail("zstd: corrupt block (", ZSTD_isError(got) ? ZSTD_getErrorName(got) : "size", ")");
    } else if (tag[0] == 'L' && tag[1] == '4') {
        if (n < 8) fail("lz4: block too short");  // the checksum is not verified (speed)
        int got = LZ4_decompress_safe(reinterpret_cast<const char *>(src + 8), reinterpret_cast<char *>(dst), int(n - 8), int(m));
        if (got < 0 || size_t(got) != m) fail("lz4: corrupt block");
    } else if (tag[0] == 'X' && tag[1] == 'Z') {
        u64 memlimit = UINT64_MAX;
        size_t ipos = 0, opos = 0;
        lzma_ret r = lzma_stream_buffer_decode(&memlimit, 0, nullptr, src, &ipos, n, dst, &opos, m);
        if (r != LZMA_OK || opos != m) fail("xz: corrupt block (", int(r), ")");
    } else if (tag[0] == 'C' && tag[1] == 'S') {
        fail("ROOT's old 'CS' compression is not supported");
    } else {
        fail("unknown compression tag '", std::string(tag, 2), "'");
    }
}

// src: the bytes after a TKey header; dst: fObjlen bytes. An uncompressed payload (n == m) is copied.
inline void decompress(const u8 *src, size_t n, u8 *dst, size_t m) {
    if (n == m) {
        std::memcpy(dst, src, n);
        return;
    }
    size_t ipos = 0, opos = 0;
    while (opos < m) {
        if (ipos + kBlockHeader > n) fail("truncated compression header");
        const u8 *h = src + ipos;
        size_t csize = size_t(h[3]) | size_t(h[4]) << 8 | size_t(h[5]) << 16;
        size_t usize = size_t(h[6]) | size_t(h[7]) << 8 | size_t(h[8]) << 16;
        size_t body = ipos + kBlockHeader;
        if (body + csize > n || opos + usize > m) fail("compressed block exceeds its buffer");
        char tag[2] = {char(h[0]), char(h[1])};
        decompress_block(tag, src + body, csize, dst + opos, usize);
        ipos = body + csize;
        opos += usize;
    }
}

enum class Algo { None, Zlib, Lzma, Lz4, Zstd };

struct Compression {
    Algo algo = Algo::Zlib;
    int level = 1;
    static Compression parse(const std::string &name, int level) {
        std::string a;
        for (char c : name) a += char(std::tolower(static_cast<unsigned char>(c)));
        Compression c;
        c.level = level;
        if (a == "none" || level == 0) c.algo = Algo::None, c.level = 0;
        else if (a == "zlib") c.algo = Algo::Zlib, c.level = std::min(level, 12);
        else if (a == "lzma" || a == "xz") c.algo = Algo::Lzma, c.level = std::min(level, 9);
        else if (a == "lz4") c.algo = Algo::Lz4;
        else if (a == "zstd") c.algo = Algo::Zstd, c.level = std::min(level, 22);
        else fail("unknown compression '", name, "' (zlib, lzma, lz4, zstd, none)");
        if (c.level < 0) fail("compression level ", level, " < 0");
        return c;
    }
    // fCompress = 100 * algorithm + level
    i32 code() const {
        switch (algo) {
            case Algo::None: return 0;
            case Algo::Zlib: return 100 + level;
            case Algo::Lzma: return 200 + level;
            case Algo::Lz4: return 400 + level;
            case Algo::Zstd: return 500 + level;
        }
        return 0;
    }
};

// ROOT block compression of raw into out; false (out unspecified) when it does not shrink: store raw
inline bool compress(const u8 *raw, size_t n, const Compression &c, std::vector<u8> &out) {
    out.clear();
    if (c.algo == Algo::None || n == 0) return false;
    for (size_t at = 0; at < n; at += kMaxBlock) {
        size_t bn = std::min(kMaxBlock, n - at);
        const u8 *block = raw + at;
        size_t hdr = out.size();
        u8 tag0, tag1, method;
        switch (c.algo) {
            case Algo::Zlib: tag0 = 'Z', tag1 = 'L', method = 8; break;
            case Algo::Lzma: tag0 = 'X', tag1 = 'Z', method = 0; break;
            case Algo::Lz4: tag0 = 'L', tag1 = '4', method = 1; break;
            default: tag0 = 'Z', tag1 = 'S', method = 1; break;
        }
        size_t body = hdr + kBlockHeader;
        size_t csize = 0;
        switch (c.algo) {
            case Algo::Zlib: {
                thread_local Deflaters d;
                libdeflate_compressor *z = d.get(c.level);
                size_t bound = libdeflate_zlib_compress_bound(z, bn);
                out.resize(body + bound);
                csize = libdeflate_zlib_compress(z, block, bn, out.data() + body, bound);
                if (csize == 0) return false;
                break;
            }
            case Algo::Zstd: {
                thread_local ZstdC z;
                size_t bound = ZSTD_compressBound(bn);
                out.resize(body + bound);
                csize = ZSTD_compressCCtx(z.p, out.data() + body, bound, block, bn, c.level);
                if (ZSTD_isError(csize)) fail("zstd: ", ZSTD_getErrorName(csize));
                break;
            }
            case Algo::Lz4: {
                int bound = LZ4_compressBound(int(bn));
                out.resize(body + 8 + bound);
                int k = LZ4_compress_default(reinterpret_cast<const char *>(block), reinterpret_cast<char *>(out.data() + body + 8),
                                             int(bn), bound);
                if (k <= 0) return false;
                u64 h = bswap(xxh64(out.data() + body + 8, size_t(k)));
                std::memcpy(out.data() + body, &h, 8);
                csize = 8 + size_t(k);
                break;
            }
            case Algo::Lzma: {
                size_t bound = lzma_stream_buffer_bound(bn);
                out.resize(body + bound);
                size_t opos = 0;
                lzma_ret r = lzma_easy_buffer_encode(u32(c.level), LZMA_CHECK_CRC32, nullptr, block, bn, out.data() + body, &opos, bound);
                if (r != LZMA_OK) fail("xz: compression failed (", int(r), ")");
                csize = opos;
                break;
            }
            default: return false;
        }
        if (csize >= bn || csize > kMaxBlock) return false;
        out.resize(body + csize);
        out[hdr] = tag0, out[hdr + 1] = tag1, out[hdr + 2] = method;
        out[hdr + 3] = u8(csize), out[hdr + 4] = u8(csize >> 8), out[hdr + 5] = u8(csize >> 16);
        out[hdr + 6] = u8(bn), out[hdr + 7] = u8(bn >> 8), out[hdr + 8] = u8(bn >> 16);
    }
    return out.size() < n;
}

// ---------------------------------------------------------------- sources of bytes
struct Range {
    u64 off;
    u64 len;
};

struct View {
    const u8 *data;
    size_t size;
};

class Source {
  public:
    std::string url;
    virtual ~Source() = default;
    virtual u64 size() = 0;
    // the whole file in memory (a mapped local file), else nullptr
    virtual const u8 *base() { return nullptr; }
    // fill dst[i] with the bytes of r[i] (thread-safe)
    virtual void fetch(const Range *r, size_t n, u8 *const *dst) = 0;
    // the views of these ranges are no longer needed (a mapped file drops their pages from the process: they stay in
    // the page cache, and the memory a batch system counts stays that of the arrays read)
    virtual void release(const std::vector<Range> &) {}

    // views of the ranges, valid while `store` (and the source) lives: into the mapping, or one buffer they share
    std::vector<View> read(const std::vector<Range> &r, std::vector<u8> &store) {
        u64 total = size();
        std::vector<View> out(r.size());
        size_t need = 0;
        for (auto &x : r) {
            if (x.off + x.len > total || x.off + x.len < x.off)
                fail(url, ": bytes ", x.off, "-", x.off + x.len, " are past the end of the file (", total, " bytes): truncated?");
            need += x.len;
        }
        if (const u8 *b = base()) {
            for (size_t i = 0; i < r.size(); ++i) out[i] = {b + r[i].off, size_t(r[i].len)};
            return out;
        }
        store.resize(need);
        std::vector<u8 *> dst(r.size());
        size_t at = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            dst[i] = store.data() + at;
            out[i] = {dst[i], size_t(r[i].len)};
            at += r[i].len;
        }
        if (!r.empty()) fetch(r.data(), r.size(), dst.data());
        return out;
    }
    View read1(u64 off, u64 len, std::vector<u8> &store) { return read({{off, len}}, store)[0]; }
};

// ---------------------------------------------------------------- TFile, TKey, TDirectory
struct Key {
    size_t nbytes = 0, objlen = 0, keylen = 0;
    i16 cycle = 0;
    u64 seek = 0;
    std::string classname, name, title;
};

inline Key read_key_at(Cursor &c) {
    Key k;
    i32 nbytes = c.i32_();
    i16 version = c.i16_();
    i32 objlen = c.i32_();
    c.u32_();  // fDatime
    i16 keylen = c.i16_();
    k.cycle = c.i16_();
    if (version > 1000) {
        k.seek = u64(c.i64_());
        c.i64_();
    } else {
        k.seek = u64(u32(c.i32_()));
        c.i32_();
    }
    k.classname = c.string();
    k.name = c.string();
    k.title = c.string();
    if (nbytes < 0 || objlen < 0 || keylen < 0) fail("corrupt key '", k.name, "'");
    k.nbytes = size_t(nbytes), k.objlen = size_t(objlen), k.keylen = size_t(keylen);
    return k;
}

class RootFile {
  public:
    std::shared_ptr<Source> src;
    i32 version = 0;
    std::vector<Key> keys;

    explicit RootFile(std::shared_ptr<Source> s) : src(std::move(s)) {
        u64 total = src->size();
        std::vector<u8> store;
        View h = src->read1(0, std::min<u64>(total, 64), store);
        if (h.size < 4 || std::memcmp(h.data, "root", 4) != 0) fail(src->url, ": not a ROOT file");
        Cursor c(h.data, h.size);
        c.skip(4);
        version = c.i32_();
        u64 begin = u64(c.i32_());
        u64 nbytes_name;
        if (version < 1000000) {
            c.skip(16);  // fEND, fSeekFree, fNbytesFree, nfree
            nbytes_name = u64(c.i32_());
        } else {
            c.skip(24);  // fEND (8), fSeekFree (8), fNbytesFree, nfree
            nbytes_name = u64(c.i32_());
        }
        keys = read_directory(begin + nbytes_name);
    }

    // the keys of the TDirectory record at `pos`
    std::vector<Key> read_directory(u64 pos) {
        std::vector<u8> store;
        u64 total = src->size();
        if (pos >= total) fail(src->url, ": directory record past the end of the file");
        View d = src->read1(pos, std::min<u64>(total - pos, 64), store);
        Cursor c(d.data, d.size);
        i16 version = c.i16_();
        c.skip(8);  // fDatimeC, fDatimeM
        i32 nbytes_keys = c.i32_();
        c.i32_();  // fNbytesName
        u64 seek_keys;
        if (version > 1000) {
            c.skip(16);
            seek_keys = u64(c.i64_());
        } else {
            c.skip(8);
            seek_keys = u64(u32(c.i32_()));
        }
        if (seek_keys == 0 || nbytes_keys <= 0) return {};
        // the key list: a TKey header, then the number of keys and each key
        View kl = src->read1(seek_keys, u64(nbytes_keys), store);
        Cursor k(kl.data, kl.size);
        Key header = read_key_at(k);
        k.seek(header.keylen);
        i32 nkeys = k.i32_();
        std::vector<Key> out;
        out.reserve(std::max(nkeys, 0));
        for (i32 i = 0; i < nkeys; ++i) out.push_back(read_key_at(k));
        return out;
    }

    // the uncompressed payload of a key (the streamed object, without the key header)
    std::vector<u8> key_payload(const Key &key) {
        std::vector<u8> store;
        View v = src->read1(key.seek, key.nbytes, store);
        if (key.keylen > v.size) fail("key '", key.name, "': key header longer than the key");
        std::vector<u8> out(key.objlen);
        decompress(v.data + key.keylen, v.size - key.keylen, out.data(), out.size());
        return out;
    }

    // "dir/sub/name[;cycle]" (the highest cycle when none is given)
    Key find_key(const std::string &path) {
        std::vector<std::string> parts;
        size_t a = 0;
        std::string p = path;
        while (!p.empty() && p.front() == '/') p.erase(p.begin());
        while (!p.empty() && p.back() == '/') p.pop_back();
        while (true) {
            size_t b = p.find('/', a);
            parts.push_back(p.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        std::vector<Key> ks = keys;
        for (size_t i = 0; i < parts.size(); ++i) {
            std::string name = parts[i];
            std::optional<int> cycle;
            size_t semi = name.rfind(';');
            if (semi != std::string::npos) {
                try {
                    cycle = std::stoi(name.substr(semi + 1));
                    name = name.substr(0, semi);
                } catch (...) {
                }
            }
            const Key *best = nullptr;
            for (auto &k : ks)
                if (k.name == name && (!cycle || k.cycle == *cycle) && (!best || k.cycle > best->cycle)) best = &k;
            if (!best) throw MissingError(cat(src->url, ": no object named '", path, "'"));
            if (i + 1 == parts.size()) return *best;
            if (best->classname.rfind("TDirectory", 0) != 0)
                fail(src->url, ": '", name, "' is a ", best->classname, ", not a directory");
            ks = read_directory(best->seek + best->keylen);
        }
        fail(src->url, ": empty object path");
    }
};

// ---------------------------------------------------------------- TTree / TBranch / TLeaf streamers
// only the members needed to locate and interpret baskets are decoded; the others are skipped through their byte
// counts. Object and class references (TBufferFile::ReadObjectAny) are tracked so that a leaf's fLeafCount can point
// back to an earlier leaf.
enum class LeafCount { None, Leaf, Unresolved };

struct LeafInfo {
    std::string cls, name, title;
    i32 len = 1, len_type = 0;
    bool is_unsigned = false;
    LeafCount count = LeafCount::None;
    size_t count_leaf = 0;
    i32 elem_type = -1;  // TLeafElement::fType (EDataType)
    size_t branch = SIZE_MAX;
};

struct BranchInfo {
    std::string name, title, cls, class_name;  // class_name: TBranchElement only
    i32 btype = 0, streamer_type = 0, entry_offset_len = 0;
    size_t write_basket = 0;
    i64 entries = 0;
    std::vector<i32> basket_bytes;
    std::vector<i64> basket_entry, basket_seek;
    std::vector<size_t> leaves, children;
    std::optional<size_t> parent;
    std::string file_name;
};

class TreeMeta {
  public:
    i64 entries = 0;
    std::vector<BranchInfo> branches;
    std::vector<LeafInfo> leaves;
    std::vector<size_t> top;

    static TreeMeta read(const std::vector<u8> &buf, size_t keylen) {
        TreeMeta m;
        Cursor c(buf.data(), buf.size(), keylen);
        Header h = c.header();
        if (h.version < 16 || h.version > 20) fail("unsupported TTree version ", h.version);
        c.skip_object();  // TNamed
        c.skip_object();  // TAttLine
        c.skip_object();  // TAttFill
        c.skip_object();  // TAttMarker
        if (c.len - c.pos < 8) fail("truncated TTree");
        const u8 *block = c.buf + c.pos;
        m.entries = load_be<i64>(block);
        // fixed-size block of TTree scalars (uproot models/TTree.py)
        size_t size = h.version == 16 ? 92 : h.version == 17 ? 96 : h.version == 18 ? 112 : 116;
        size_t ncluster = 0;
        if (h.version >= 19) {
            if (c.len - c.pos < 68) fail("truncated TTree");
            ncluster = load_be<u32>(block + 64);
        }
        c.skip(size);
        if (h.version >= 19)
            for (int k = 0; k < 2; ++k)  // fClusterRangeEnd, fClusterSize: speedbump + Long64_t[fNClusterRange]
                if (c.u8_() != 0) c.skip(8 * ncluster);
        if (h.version >= 20) c.skip_object();  // ROOT::TIOFeatures
        for (auto &o : m.read_objarray(c, std::nullopt))
            if (o.kind == Obj::Branch) m.top.push_back(o.index);
        return m;  // the other members (fLeaves, fAliases, ...) are not needed
    }

  private:
    enum class RefKind { Class, Leaf, Branch, Other };
    struct Ref {
        RefKind kind;
        size_t index;
    };
    struct Obj {
        enum Kind { Null, Leaf, Branch, Other, Unresolved } kind;
        size_t index = 0;
    };
    std::unordered_map<u64, Ref> refs_;
    std::vector<std::string> class_names_;

    std::vector<Obj> read_objarray(Cursor &c, std::optional<size_t> parent) {
        Header h = c.header();
        c.tobject();
        c.string();  // fName
        i32 n = c.i32_();
        c.i32_();  // fLowerBound
        std::vector<Obj> out;
        out.reserve(std::max(n, 0));
        for (i32 i = 0; i < n; ++i) out.push_back(read_object_any(c, parent));
        c.finish(h);
        return out;
    }

    Obj read_object_any(Cursor &c, std::optional<size_t> parent) {
        u64 beg = c.displacement();
        size_t beg_pos = c.pos;
        u32 first = c.u32_();
        bool has_count;
        u64 start = 0;
        u32 tag;
        size_t count = 0;
        if (!(first & kByteCountMask) || first == kNewClassTag) {
            has_count = false, tag = first;
        } else {
            has_count = true;
            start = c.displacement();
            tag = c.u32_();
            count = first & ~kByteCountMask;
        }
        size_t skip_to = beg_pos + 4 + count;
        if (!(tag & kClassMask)) {  // a reference to an object read before
            if (tag == 0) return {Obj::Null};
            auto it = refs_.find(tag);
            if (it == refs_.end()) {
                if (has_count) c.seek(skip_to);
                return {Obj::Unresolved};
            }
            if (it->second.kind == RefKind::Leaf) return {Obj::Leaf, it->second.index};
            if (it->second.kind == RefKind::Branch) return {Obj::Branch, it->second.index};
            return {Obj::Other};
        }
        size_t class_idx;
        if (tag == kNewClassTag) {
            class_names_.push_back(c.cstring());
            class_idx = class_names_.size() - 1;
            refs_[start + kMapOffset] = {RefKind::Class, class_idx};
        } else {
            auto it = refs_.find(tag & ~kClassMask);
            if (it == refs_.end() || it->second.kind != RefKind::Class) {
                if (has_count) c.seek(skip_to);
                return {Obj::Unresolved};
            }
            class_idx = it->second.index;
        }
        if (!has_count) fail("an object without a byte count (a very old file?) is not supported");
        std::string cls = class_names_[class_idx];
        u64 key = beg + kMapOffset;
        Obj obj{Obj::Other};
        if (cls == "TBranch" || cls == "TBranchElement") {
            size_t idx = branches.size();
            branches.emplace_back();
            branches[idx].cls = cls;
            branches[idx].parent = parent;
            refs_[key] = {RefKind::Branch, idx};
            if (cls == "TBranch") read_tbranch(c, idx);
            else read_tbranch_element(c, idx);
            obj = {Obj::Branch, idx};
        } else if (cls.rfind("TLeaf", 0) == 0) {
            size_t idx = leaves.size();
            leaves.emplace_back();
            leaves[idx].cls = cls;
            leaves[idx].branch = parent ? *parent : SIZE_MAX;
            refs_[key] = {RefKind::Leaf, idx};
            read_tleaf(c, idx);
            obj = {Obj::Leaf, idx};
        } else {
            refs_[key] = {RefKind::Other, 0};
        }
        c.seek(skip_to);  // resynchronise on the byte count: robust to members not decoded
        return obj;
    }

    void read_tbranch(Cursor &c, size_t idx) {
        Header h = c.header();
        if (h.version < 10 || h.version > 13) fail("unsupported TBranch version ", h.version);
        auto [name, title] = c.tnamed();
        c.skip_object();  // TAttFill
        c.i32_();         // fCompress
        c.i32_();         // fBasketSize
        i32 entry_offset_len = c.i32_();
        i32 write_basket = c.i32_();
        c.i64_();  // fEntryNumber
        if (h.version >= 13) c.skip_object();  // ROOT::TIOFeatures
        c.i32_();  // fOffset
        size_t max_baskets = c.u32_();
        c.i32_();  // fSplitLevel
        i64 entries = c.i64_();
        if (h.version >= 11) c.i64_();  // fFirstEntry
        c.i64_();                        // fTotBytes
        c.i64_();                        // fZipBytes
        auto children = read_objarray(c, idx);
        auto leaves_ = read_objarray(c, idx);
        c.skip_object();  // fBaskets (baskets left in memory: their entries fail the coverage check)
        std::vector<i32> bytes(max_baskets, 0);
        std::vector<i64> entry(max_baskets, 0), seek(max_baskets, 0);
        if (c.u8_() != 0)
            for (auto &v : bytes) v = c.i32_();
        if (c.u8_() != 0)
            for (auto &v : entry) v = c.i64_();
        u8 marker = c.u8_();
        if (marker == 1 || marker == 2) {
            for (auto &v : seek) v = c.i64_();
        } else if (marker != 0) {
            fail("unexpected fBasketSeek marker ", int(marker));
        }
        std::string file_name = c.string();
        c.finish(h);
        BranchInfo &b = branches[idx];
        b.name = name, b.title = title;
        b.entry_offset_len = entry_offset_len;
        b.write_basket = size_t(std::max(write_basket, 0));
        b.entries = entries;
        b.basket_bytes = std::move(bytes), b.basket_entry = std::move(entry), b.basket_seek = std::move(seek);
        b.file_name = file_name;
        for (auto &o : children)
            if (o.kind == Obj::Branch) b.children.push_back(o.index);
        for (auto &o : leaves_)
            if (o.kind == Obj::Leaf) b.leaves.push_back(o.index);
    }

    void read_tbranch_element(Cursor &c, size_t idx) {
        Header h = c.header();
        if (h.version < 8 || h.version > 10) fail("unsupported TBranchElement version ", h.version);
        read_tbranch(c, idx);
        std::string class_name = c.string();
        c.string();  // fParentName
        c.string();  // fClonesName
        c.u32_();    // fCheckSum
        c.skip(h.version >= 10 ? 2 : 4);  // fClassVersion
        c.i32_();                         // fID
        i32 btype = c.i32_();
        i32 streamer_type = c.i32_();
        c.finish(h);  // fMaximum, fBranchCount, fBranchCount2
        BranchInfo &b = branches[idx];
        b.class_name = class_name, b.btype = btype, b.streamer_type = streamer_type;
    }

    void read_tleaf(Cursor &c, size_t idx) {
        Header h = c.header();     // derived class (TLeafF, TLeafElement, ...)
        Header base = c.header();  // TLeaf
        auto [name, title] = c.tnamed();
        i32 len = c.i32_();
        i32 len_type = c.i32_();
        c.i32_();  // fOffset
        c.u8_();   // fIsRange
        bool is_unsigned = c.u8_() != 0;
        size_t parent = leaves[idx].branch;
        Obj lc = read_object_any(c, parent == SIZE_MAX ? std::nullopt : std::optional<size_t>(parent));
        c.finish(base);
        i32 elem_type = -1;
        if (leaves[idx].cls == "TLeafElement") {
            c.i32_();  // fID
            elem_type = c.i32_();
        }
        c.finish(h);
        LeafInfo &l = leaves[idx];
        l.name = name, l.title = title, l.len = len, l.len_type = len_type, l.is_unsigned = is_unsigned;
        l.elem_type = elem_type;
        if (lc.kind == Obj::Null) l.count = LeafCount::None;
        else if (lc.kind == Obj::Leaf) l.count = LeafCount::Leaf, l.count_leaf = lc.index;
        else l.count = LeafCount::Unresolved;
    }
};

// ---------------------------------------------------------------- branch -> numpy dtype + layout
enum class DType { Bool, I8, U8, I16, U16, I32, U32, I64, U64, F32, F64 };

inline size_t dsize(DType d) {
    switch (d) {
        case DType::Bool: case DType::I8: case DType::U8: return 1;
        case DType::I16: case DType::U16: return 2;
        case DType::I32: case DType::U32: case DType::F32: return 4;
        default: return 8;
    }
}

inline const char *dname(DType d) {
    switch (d) {
        case DType::Bool: return "bool";
        case DType::I8: return "int8";
        case DType::U8: return "uint8";
        case DType::I16: return "int16";
        case DType::U16: return "uint16";
        case DType::I32: return "int32";
        case DType::U32: return "uint32";
        case DType::I64: return "int64";
        case DType::U64: return "uint64";
        case DType::F32: return "float32";
        default: return "float64";
    }
}

inline std::optional<DType> parse_dtype(const std::string &s) {
    static const std::pair<const char *, DType> names[] = {
        {"bool", DType::Bool}, {"int8", DType::I8}, {"uint8", DType::U8}, {"int16", DType::I16},
        {"uint16", DType::U16}, {"int32", DType::I32}, {"uint32", DType::U32}, {"int64", DType::I64},
        {"uint64", DType::U64}, {"float32", DType::F32}, {"float64", DType::F64}};
    for (auto &[n, d] : names)
        if (s == n) return d;
    return std::nullopt;
}

// ROOT EDataType (TDataType.h)
inline std::optional<DType> from_edatatype(i32 t) {
    switch (t) {
        case 1: return DType::I8;
        case 2: return DType::I16;
        case 3: case 6: return DType::I32;
        case 4: case 16: return DType::I64;
        case 5: return DType::F32;
        case 8: return DType::F64;
        case 11: return DType::U8;
        case 12: return DType::U16;
        case 13: case 15: return DType::U32;
        case 14: case 17: return DType::U64;
        case 18: return DType::Bool;
        default: return std::nullopt;  // Double32_t / Float16_t / char* need streamer parameters
    }
}

inline std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

inline std::optional<DType> from_cxx(const std::string &name) {
    static const std::pair<const char *, DType> names[] = {
        {"bool", DType::Bool}, {"Bool_t", DType::Bool},
        {"char", DType::I8}, {"Char_t", DType::I8}, {"int8_t", DType::I8}, {"signed char", DType::I8},
        {"unsigned char", DType::U8}, {"UChar_t", DType::U8}, {"uint8_t", DType::U8},
        {"short", DType::I16}, {"Short_t", DType::I16}, {"int16_t", DType::I16},
        {"unsigned short", DType::U16}, {"UShort_t", DType::U16}, {"uint16_t", DType::U16},
        {"int", DType::I32}, {"Int_t", DType::I32}, {"int32_t", DType::I32},
        {"unsigned int", DType::U32}, {"UInt_t", DType::U32}, {"uint32_t", DType::U32},
        {"long", DType::I64}, {"Long_t", DType::I64}, {"Long64_t", DType::I64}, {"long long", DType::I64},
        {"int64_t", DType::I64},
        {"unsigned long", DType::U64}, {"ULong_t", DType::U64}, {"ULong64_t", DType::U64},
        {"unsigned long long", DType::U64}, {"uint64_t", DType::U64},
        {"float", DType::F32}, {"Float_t", DType::F32}, {"double", DType::F64}, {"Double_t", DType::F64}};
    std::string t = trim(name);
    for (auto &[n, d] : names)
        if (t == n) return d;
    return std::nullopt;
}

// "vector<float>" / "ROOT::VecOps::RVec<int>" -> "float" / "int"
inline std::optional<std::string> stl_vector_arg(const std::string &cls) {
    std::string c = trim(cls);
    for (const char *p : {"vector<", "std::vector<", "ROOT::VecOps::RVec<", "ROOT::RVec<"}) {
        size_t n = std::strlen(p);
        if (c.compare(0, n, p) == 0 && c.size() > n && c.back() == '>') {
            std::string inner = c.substr(n, c.size() - n - 1);
            if (inner.find('<') != std::string::npos || inner.find(',') != std::string::npos) return std::nullopt;
            return inner;
        }
    }
    return std::nullopt;
}

struct Interp {
    DType dtype;
    bool jagged;
    size_t inner;   // flat: items per entry (a fixed-size array when > 1)
    size_t header;  // jagged: bytes before each entry's items (10 for std::vector / RVec: byte count, version, size)
    bool str = false;  // TLeafC strings: jagged uint8, each entry a 1-byte length (255: then a 4-byte one) + the chars
};

// the interpretation of a branch, or the reason it has none
inline std::optional<Interp> interpret(const TreeMeta &m, const BranchInfo &b, std::string *why) {
    auto no = [&](std::string s) -> std::optional<Interp> {
        if (why) *why = std::move(s);
        return std::nullopt;
    };
    if (!b.children.empty()) return no("branch has sub-branches (read the leaves instead)");
    if (b.leaves.size() != 1) return no(cat(b.leaves.size(), " leaves (leaf lists are not supported)"));
    const LeafInfo &leaf = m.leaves[b.leaves[0]];
    if (b.cls == "TBranchElement") {
        if (auto inner = stl_vector_arg(b.class_name)) {
            auto d = from_cxx(*inner);
            if (!d) return no(cat("unsupported element type in ", b.class_name));
            return Interp{*d, true, 1, 10};
        }
        if (leaf.count == LeafCount::None && b.streamer_type > 0 && b.streamer_type < 20) {
            auto d = from_edatatype(b.streamer_type);
            if (!d) return no(cat("unsupported streamer type ", b.streamer_type));
            return Interp{*d, false, size_t(std::max(leaf.len, 1)), 0};
        }
        return no(cat("unsupported TBranchElement (class '", b.class_name, "', type ", b.btype, ", streamer type ",
                      b.streamer_type, ")"));
    }
    bool u = leaf.is_unsigned;
    DType d;
    const std::string &k = leaf.cls;
    if (k == "TLeafO") d = DType::Bool;
    else if (k == "TLeafB") d = u ? DType::U8 : DType::I8;
    else if (k == "TLeafS") d = u ? DType::U16 : DType::I16;
    else if (k == "TLeafI") d = u ? DType::U32 : DType::I32;
    else if (k == "TLeafL" || k == "TLeafG") d = u ? DType::U64 : DType::I64;
    else if (k == "TLeafF") d = DType::F32;
    else if (k == "TLeafD") d = DType::F64;
    else if (k == "TLeafC") return Interp{DType::U8, true, 1, 0, true};
    else return no(cat("unsupported leaf class ", k));
    size_t inner = size_t(std::max(leaf.len, 1));
    if (leaf.count == LeafCount::None) return Interp{d, false, inner, 0};
    if (inner > 1) return no("x[n][k] arrays (a fixed-size array per item) are not supported");
    return Interp{d, true, 1, 0};
}

inline std::string describe(const Interp &i) {
    if (i.str) return "string";
    if (i.jagged) return cat("var * ", dname(i.dtype));
    if (i.inner == 1) return dname(i.dtype);
    return cat(dname(i.dtype), "[", i.inner, "]");
}

// ---------------------------------------------------------------- reading baskets into columns
struct Buffer {  // malloc'ed bytes, handed to numpy
    u8 *p = nullptr;
    size_t n = 0;
    Buffer() = default;
    explicit Buffer(size_t bytes) : p(static_cast<u8 *>(std::malloc(bytes ? bytes : 1))), n(bytes) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(Buffer &&o) noexcept : p(o.p), n(o.n) { o.p = nullptr, o.n = 0; }
    Buffer &operator=(Buffer &&o) noexcept {
        std::swap(p, o.p), std::swap(n, o.n);
        return *this;
    }
    ~Buffer() { std::free(p); }
    u8 *release() {
        u8 *q = p;
        p = nullptr, n = 0;
        return q;
    }
};

struct Column {
    Interp it;
    size_t entries = 0;
    size_t items = 0;   // jagged: content length
    Buffer data;        // flat: entries * inner items; jagged: the content
    Buffer offsets;     // jagged: entries + 1 int64, from 0
};

struct BasketKey {
    size_t objlen, keylen, nevbuf;
    size_t border;  // end of the data in the uncompressed buffer (fLast - fKeylen)
};

inline BasketKey parse_basket_key(const View &v, u64 seek, size_t expect) {
    if (v.size < 16) fail("truncated basket key at ", seek);
    i32 nbytes = load_be<i32>(v.data);
    i32 objlen = load_be<i32>(v.data + 6);
    i16 keylen = load_be<i16>(v.data + 14);
    if (nbytes <= 0 || objlen < 0 || keylen < 19 || size_t(nbytes) != expect || size_t(keylen) > v.size)
        fail("corrupt basket key at ", seek, " (fNbytes ", nbytes, ", expected ", expect, ")");
    // the TBasket members end the key: fVersion (2) fBufferSize (4) fNevBufSize (4) fNevBuf (4) fLast (4) flag (1)
    const u8 *p = v.data + keylen - 19;
    i32 nevbuf = load_be<i32>(p + 10);
    i32 last = load_be<i32>(p + 14);
    i64 border = i64(last) - keylen;
    if (nevbuf < 0 || border < 0 || border > objlen) fail("corrupt TBasket header at ", seek);
    return {size_t(objlen), size_t(keylen), size_t(nevbuf), size_t(border)};
}

// entry byte offsets of a jagged basket (from the start of the data), the data border appended: nevbuf + 1 values
inline std::vector<size_t> entry_offsets(const u8 *raw, const BasketKey &k) {
    size_t n = k.nevbuf;
    const u8 *table = raw + k.border;
    if (k.objlen - k.border < 4 + 4 * n) fail("a basket without entry offsets for a variable-size branch");
    std::vector<size_t> out(n + 1);
    for (size_t j = 0; j < n; ++j) {
        i64 o = i64(load_be<i32>(table + 4 + 4 * j)) - i64(k.keylen);
        if (o < 0 || size_t(o) > k.border) fail("corrupt entry offset table");
        out[j] = size_t(o);
    }
    out[n] = k.border;
    return out;
}

// (start, length) of the chars of the TLeafC entry in raw[s, e)
inline std::pair<size_t, size_t> string_at(const u8 *raw, size_t s, size_t e, const std::string &name) {
    if (s >= e) fail("branch ", name, ": an empty TLeafC entry");
    size_t len = raw[s], at = s + 1;
    if (len == 255) {
        if (s + 5 > e) fail("branch ", name, ": a truncated TLeafC length");
        len = load_be<u32>(raw + s + 1), at = s + 5;
    }
    if (at + len > e) fail("branch ", name, ": a TLeafC string longer than its entry");
    return {at, len};
}

inline std::vector<u8> &scratch(size_t n) {
    thread_local std::vector<u8> s;
    if (s.size() < n) s.resize(n);
    return s;
}

// branches[i] read with interps[i] over entries [start, stop)
inline std::vector<Column> read_columns(Source &src, const std::vector<const BranchInfo *> &branches,
                                        const std::vector<Interp> &interps, i64 start, i64 stop, int threads) {
    size_t n_out = size_t(std::max<i64>(stop - start, 0));
    struct Task {
        size_t col = 0, basket = 0;
        View bytes{nullptr, 0};
        BasketKey key{};
        i64 b_lo, t_lo, t_hi;
        size_t out_pos = 0, out_entry = 0, items = 0;  // flat: byte offset; jagged: item offset + entry offset
        std::vector<u8> pre;                           // a partly covered jagged basket, decompressed in advance
        bool full() const { return t_lo == b_lo && t_hi == b_lo + i64(key.nevbuf); }
    };
    // 1. the baskets overlapping [start, stop), fetched in one request
    std::vector<Task> tasks;
    std::vector<Range> ranges;
    for (size_t col = 0; col < branches.size(); ++col) {
        const BranchInfo &b = *branches[col];
        if (!b.file_name.empty()) fail("branch ", b.name, ": baskets stored in another file (", b.file_name, ")");
        size_t nb = std::min(b.write_basket, b.basket_seek.size());
        for (size_t i = 0; i < nb; ++i) {
            i64 lo = b.basket_entry[i];
            i64 hi = i + 1 < nb ? b.basket_entry[i + 1] : b.entries;
            if (!(hi > start && lo < stop)) continue;
            Task t;
            t.col = col, t.basket = i, t.b_lo = lo, t.t_lo = 0, t.t_hi = 0;
            tasks.push_back(std::move(t));
            ranges.push_back({u64(b.basket_seek[i]), u64(std::max(b.basket_bytes[i], 0))});
        }
    }
    std::vector<u8> store;
    std::vector<View> views = src.read(ranges, store);
    for (size_t k = 0; k < tasks.size(); ++k) {
        Task &t = tasks[k];
        t.bytes = views[k];
        t.key = parse_basket_key(t.bytes, ranges[k].off, size_t(ranges[k].len));
        t.t_lo = std::max(t.b_lo, start);
        t.t_hi = std::min(t.b_lo + i64(t.key.nevbuf), stop);
    }
    tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [](const Task &t) { return t.t_hi <= t.t_lo; }), tasks.end());

    auto payload = [](const Task &t, u8 *dst) {
        decompress(t.bytes.data + t.key.keylen, t.bytes.size - t.key.keylen, dst, t.key.objlen);
    };
    // 2. partly covered jagged baskets decompressed first (at most two per branch): their sizes need the offsets
    std::vector<size_t> partial;
    for (size_t k = 0; k < tasks.size(); ++k)
        if (interps[tasks[k].col].jagged && (!tasks[k].full() || interps[tasks[k].col].str)) partial.push_back(k);
    parallel_for(partial.size(), threads, [&](size_t i) {
        Task &t = tasks[partial[i]];
        t.pre.resize(t.key.objlen);
        payload(t, t.pre.data());
    });

    // 3. output positions
    std::vector<size_t> sizes(branches.size(), 0);
    std::vector<i64> next(branches.size(), start);
    for (auto &t : tasks) {
        const Interp &it = interps[t.col];
        size_t size = dsize(it.dtype);
        const std::string &name = branches[t.col]->name;
        if (t.t_lo != next[t.col]) fail("branch ", name, ": basket entries are not contiguous");
        next[t.col] = t.t_hi;
        t.out_entry = size_t(t.t_lo - start);
        if (!it.jagged) {
            size_t row = it.inner * size;
            if (t.key.border != t.key.nevbuf * row)
                fail("branch ", name, ": a basket has ", t.key.border, " data bytes for ", t.key.nevbuf, " entries of ", row,
                     " bytes");
            t.out_pos = t.out_entry * row;
        } else if (it.str) {
            auto offs = entry_offsets(t.pre.data(), t.key);
            size_t j0 = size_t(t.t_lo - t.b_lo), j1 = size_t(t.t_hi - t.b_lo);
            size_t chars = 0;
            for (size_t j = j0; j < j1; ++j) chars += string_at(t.pre.data(), offs[j], offs[j + 1], name).second;
            t.items = chars;
            t.out_pos = sizes[t.col];
            sizes[t.col] += t.items;
        } else {
            size_t bytes;
            if (!t.full()) {
                auto offs = entry_offsets(t.pre.data(), t.key);
                size_t j0 = size_t(t.t_lo - t.b_lo), j1 = size_t(t.t_hi - t.b_lo);
                size_t span = offs[j1] - offs[j0];
                if (span < it.header * (j1 - j0)) fail("branch ", name, ": corrupt jagged basket");
                bytes = span - it.header * (j1 - j0);
            } else {
                if (t.key.border < it.header * t.key.nevbuf) fail("branch ", name, ": corrupt jagged basket");
                bytes = t.key.border - it.header * t.key.nevbuf;
            }
            if (bytes % size) fail("branch ", name, ": jagged basket size not a multiple of the item size");
            t.items = bytes / size;
            t.out_pos = sizes[t.col];
            sizes[t.col] += t.items;
        }
    }
    for (size_t col = 0; col < branches.size(); ++col)
        if (next[col] != std::max(stop, start))
            fail("branch ", branches[col]->name, ": its baskets cover entries up to ", next[col], " only (of ", stop,
                 "; a basket left in memory by a file that was not closed?)");

    // 4. outputs, allocated once
    std::vector<Column> cols(branches.size());
    for (size_t col = 0; col < branches.size(); ++col) {
        Column &c = cols[col];
        c.it = interps[col];
        c.entries = n_out;
        size_t size = dsize(c.it.dtype);
        if (!c.it.jagged) {
            c.data = Buffer(n_out * c.it.inner * size);
        } else {
            c.items = sizes[col];
            c.data = Buffer(sizes[col] * size);
            c.offsets = Buffer((n_out + 1) * sizeof(i64));
            i64 zero = 0;
            std::memcpy(c.offsets.p, &zero, sizeof zero);
        }
    }

    // 5. decompress + byte-swap everything, the largest baskets first (load balance)
    std::vector<size_t> order(tasks.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tasks[a].bytes.size > tasks[b].bytes.size; });
    parallel_for(order.size(), threads, [&](size_t oi) {
        Task &t = tasks[order[oi]];
        const Interp &it = interps[t.col];
        size_t size = dsize(it.dtype);
        Column &c = cols[t.col];
        const std::string &name = branches[t.col]->name;
        if (!it.jagged) {
            size_t row = it.inner * size;
            size_t len = size_t(t.t_hi - t.t_lo) * row;
            u8 *dst = c.data.p + t.out_pos;
            if (t.full() && t.key.objlen == len) {
                payload(t, dst);
                swap_in_place(dst, len, size);
            } else {
                auto &raw = scratch(t.key.objlen);
                payload(t, raw.data());
                size_t off = size_t(t.t_lo - t.b_lo) * row;
                copy_swap(raw.data() + off, dst, len, size);
            }
            return;
        }
        u8 *dst = c.data.p + t.out_pos * size;
        size_t dst_len = t.items * size;
        size_t n_take = size_t(t.t_hi - t.t_lo);
        i64 *offs_out = reinterpret_cast<i64 *>(c.offsets.p) + t.out_entry + 1;
        const u8 *raw;
        if (!t.pre.empty()) {
            raw = t.pre.data();
        } else {
            auto &s = scratch(t.key.objlen);
            payload(t, s.data());
            raw = s.data();
        }
        auto offs = entry_offsets(raw, t.key);
        size_t j0 = size_t(t.t_lo - t.b_lo);
        if (it.str) {
            size_t cur = 0;
            for (size_t k = 0; k < n_take; ++k) {
                auto [at, len] = string_at(raw, offs[j0 + k], offs[j0 + k + 1], name);
                if (cur + len > dst_len) fail("branch ", name, ": a string overflows its planned size");
                std::memcpy(dst + cur, raw + at, len);
                cur += len;
                offs_out[k] = i64(t.out_pos + cur);
            }
        } else if (it.header == 0) {
            size_t s = offs[j0], e = offs[j0 + n_take];
            if (e - s != dst_len) fail("branch ", name, ": jagged basket size mismatch");
            copy_swap(raw + s, dst, dst_len, size);
            i64 acc = i64(t.out_pos);
            for (size_t k = 0; k < n_take; ++k) {
                acc += i64((offs[j0 + k + 1] - offs[j0 + k]) / size);
                offs_out[k] = acc;
            }
        } else {
            size_t cur = 0;
            for (size_t k = 0; k < n_take; ++k) {
                size_t s = offs[j0 + k] + it.header, e = offs[j0 + k + 1];
                if (s > e || cur + (e - s) > dst_len) fail("branch ", name, ": a jagged entry overflows its planned size");
                size_t nb = e - s;
                if (it.header == 10) {
                    size_t n = load_be<u32>(raw + s - 4);
                    if (n * size != nb) fail("branch ", name, ": std::vector size ", n, " does not match ", nb, " bytes");
                }
                copy_swap(raw + s, dst + cur, nb, size);
                cur += nb;
                offs_out[k] = i64(t.out_pos + cur / size);
            }
            if (cur != dst_len) fail("branch ", name, ": jagged basket size mismatch");
        }
    });
    src.release(ranges);
    return cols;
}

// ---------------------------------------------------------------- writing
constexpr u64 kBegin = 100;
constexpr i32 kRootVersion = 63602;
constexpr u64 kStartBigFile = 2000000000;
constexpr u32 kIsOnHeap = 0x01000000;
constexpr u32 kNotDeleted = 0x02000000;
constexpr u32 kMustCleanup = 1 << 3;

inline const u8 kStreamerInfo[] = {
#include "streamerinfo.inc"
};

struct W {  // big-endian serialization
    std::vector<u8> b;
    void u8_(u8 v) { b.push_back(v); }
    template <class T>
    void be(T v) {
        using U = std::conditional_t<sizeof(T) == 2, u16, std::conditional_t<sizeof(T) == 4, u32, u64>>;
        U u;
        std::memcpy(&u, &v, sizeof u);
        u = bswap(u);
        const u8 *p = reinterpret_cast<const u8 *>(&u);
        b.insert(b.end(), p, p + sizeof u);
    }
    void u16_(u16 v) { be(v); }
    void i16_(i16 v) { be(v); }
    void u32_(u32 v) { be(v); }
    void i32_(i32 v) { be(v); }
    void i64_(i64 v) { be(v); }
    void f64_(double v) { be(v); }
    void raw(const void *p, size_t n) {
        const u8 *q = static_cast<const u8 *>(p);
        b.insert(b.end(), q, q + n);
    }
    void raw(const char *s) { raw(s, std::strlen(s)); }
    void raw_n(const char *s, size_t n) { raw(s, n); }
    void tstring(const std::string &s) {
        if (s.size() < 255) {
            u8_(u8(s.size()));
        } else {
            u8_(255);
            u32_(u32(s.size()));
        }
        raw(s.data(), s.size());
    }
    void cstring(const std::string &s) {
        raw(s.data(), s.size());
        u8_(0);
    }
    size_t begin() {  // a byte count to fill in at end()
        size_t p = b.size();
        u32_(0);
        return p;
    }
    void end(size_t p) {
        u32 n = bswap(u32((b.size() - p - 4) | kByteCountMask));
        std::memcpy(b.data() + p, &n, 4);
    }
    void tobject(u32 bits) {
        u16_(1);
        u32_(0);
        u32_(bits);
    }
    void tnamed(const std::string &name, const std::string &title, u32 bits) {
        size_t p = begin();
        u16_(1);
        tobject(bits | kIsOnHeap | kNotDeleted);
        tstring(name);
        tstring(title);
        end(p);
    }
    void empty_objarray() {
        size_t p = begin();
        u16_(3);
        tobject(0x03000000);
        tstring("");
        i32_(0);
        i32_(0);
        end(p);
    }
    void tiofeatures() { raw_n("@\x00\x00\x07\x00\x00\x1a\xa1/\x10\x00", 11); }  // byte count 7, version 0, checksum, fIOBits 0
};

inline size_t tstring_len(const std::string &s) { return s.size() + (s.size() < 255 ? 1 : 5); }

// big TKey header (version 1004: 64-bit seeks)
inline size_t key_len(const std::string &cls, const std::string &name, const std::string &title) {
    return 34 + tstring_len(cls) + tstring_len(name) + tstring_len(title);
}

inline void key_header(W &w, size_t nbytes, size_t objlen, u32 datime, size_t keylen, u64 seek, u64 pdir,
                       const std::string &cls, const std::string &name, const std::string &title) {
    w.i32_(i32(nbytes));
    w.i16_(1004);
    w.i32_(i32(objlen));
    w.u32_(datime);
    w.i16_(i16(keylen));
    w.i16_(1);
    w.i64_(i64(seek));
    w.i64_(i64(pdir));
    w.tstring(cls);
    w.tstring(name);
    w.tstring(title);
}

inline u32 datime_now() {
    i64 secs = i64(std::time(nullptr));
    i64 days = secs >= 0 ? secs / 86400 : (secs - 86399) / 86400, rem = secs - days * 86400;
    // civil from days (H. Hinnant)
    i64 z = days + 719468;
    i64 era = (z >= 0 ? z : z - 146096) / 146097;
    i64 doe = z - era * 146097;
    i64 yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    i64 doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    i64 mp = (5 * doy + 2) / 153;
    i64 day = doy - (153 * mp + 2) / 5 + 1;
    i64 month = mp < 10 ? mp + 3 : mp - 9;
    i64 year = yoe + era * 400 + (month <= 2 ? 1 : 0);
    return (u32(year - 1995) << 26) | (u32(month) << 22) | (u32(day) << 17) | (u32(rem / 3600) << 12) |
           (u32((rem / 60) % 60) << 6) | u32(rem % 60);
}

inline void uuid_bytes(u8 out[16]) {
    std::random_device rd;
    for (int i = 0; i < 16; i += 4) {
        u32 v = rd();
        std::memcpy(out + i, &v, 4);
    }
}

// one output branch
struct WSpec {
    std::string name;
    DType dtype;
    size_t inner = 1;     // flat: items per entry (a fixed-size array when > 1)
    i64 counter = -1;     // jagged: the index of its counter branch (an earlier one)
    bool is_counter = false;  // an int32 counter (TLeafI with fIsRange)
    bool is_string = false;   // TLeafC: uint8 chars with offsets (one string per entry)
};

// one cluster's data of a branch: native-endian items; offsets (entries + 1, any start) for jagged ones
struct WData {
    const u8 *data = nullptr;
    const i64 *offsets = nullptr;
};

// a new ROOT file, written front to back: objects (TTrees, histograms) in directories, the file header, the
// directories' records, their key lists and the StreamerInfo at close(). Layout:
//   header | TFile key + top TDirectory | (baskets, objects, subdirectory records) ... | StreamerInfo | key lists | TFree
constexpr size_t kDirLen = 2 + 4 + 4 + 4 + 4 + 8 + 8 + 8 + 2 + 16;  // a TDirectory record (version 1005, 64-bit seeks)

class FileWriter {
  public:
    FileWriter(const std::string &path, Compression comp) : path_(path), comp_(comp) {
        std::string fname = path;
        size_t slash = fname.rfind('/');
        if (slash != std::string::npos) fname = fname.substr(slash + 1);
        fname_ = fname.empty() ? "out.root" : fname;
        datime_ = datime_now();
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw NoFileError(cat(path, ": cannot create the file (", std::strerror(errno), ")"));
        std::setvbuf(f_, nullptr, _IOFBF, 8 << 20);
        tfile_keylen_ = key_len("TFile", fname_, "");
        tfile_objlen_ = tstring_len(fname_) + tstring_len("") + kDirLen;
        nbytes_name_ = tfile_keylen_ + tstring_len(fname_) + tstring_len("");
        std::vector<u8> zeros(kBegin + tfile_keylen_ + tfile_objlen_, 0);
        write(zeros.data(), zeros.size());  // header + TFile key + TDirectory, written at close()
        dirs_.push_back({"", 0, kBegin, {}, {}});
    }
    ~FileWriter() {
        if (f_) std::fclose(f_);  // not closed: an incomplete file
    }

    const Compression &compression() const { return comp_; }
    u32 datime() const { return datime_; }
    u64 pos() const { return pos_; }
    bool is_open() const { return f_ != nullptr; }
    const std::string &path() const { return path_; }

    void write(const void *p, size_t n) {
        if (!f_) fail(path_, ": the file is closed");
        if (n && std::fwrite(p, 1, n, f_) != n) fail(path_, ": write failed (", std::strerror(errno), ")");
        pos_ += n;
    }

    // the directory "a/b" (made with its parents when new): its index
    size_t dir(const std::string &path) {
        size_t d = 0, a = 0;
        while (a <= path.size()) {
            size_t b = path.find('/', a);
            if (b == std::string::npos) b = path.size();
            std::string name = path.substr(a, b - a);
            a = b + 1;
            if (name.empty()) continue;
            auto it = dirs_[d].children.find(name);
            if (it != dirs_[d].children.end()) {
                d = it->second;
                continue;
            }
            claim(d, name);
            // its key and record are reserved here (objects inside name it as their parent), written at close()
            size_t keylen = key_len("TDirectory", name, "");
            Dir sub{name, d, pos_, {}, {}};
            W k;
            key_header(k, keylen + kDirLen, kDirLen, datime_, keylen, pos_, dirs_[d].seek, "TDirectory", name, "");
            dirs_[d].keys.push_back(std::move(k.b));
            std::vector<u8> zeros(keylen + kDirLen, 0);
            write(zeros.data(), zeros.size());
            dirs_.push_back(std::move(sub));
            dirs_[d].children[name] = dirs_.size() - 1;
            d = dirs_.size() - 1;
        }
        return d;
    }
    u64 dir_seek(size_t d) const { return dirs_[d].seek; }

    // an object of class `cls` in directory d: its streamed bytes, whose byte offsets (object and class references)
    // count from the start of its key (keylen = key_len(cls, name, title) bytes before them)
    void put(size_t d, const std::string &name, const std::string &title, const std::string &cls, const std::vector<u8> &raw) {
        claim(d, name);
        size_t keylen = key_len(cls, name, title);
        std::vector<u8> comp;
        bool c = compress(raw.data(), raw.size(), comp_, comp);
        const std::vector<u8> &payload = c ? comp : raw;
        W k;
        key_header(k, keylen + payload.size(), raw.size(), datime_, keylen, pos_, dirs_[d].seek, cls, name, title);
        write(k.b.data(), k.b.size());
        write(payload.data(), payload.size());
        dirs_[d].keys.push_back(std::move(k.b));
    }

    void close() {
        if (!f_) return;
        // ---- StreamerInfo (a TList of TStreamerInfo, made by ROOT: tools/gen_streamers.py)
        std::vector<u8> si(kStreamerInfo, kStreamerInfo + sizeof kStreamerInfo);
        size_t si_keylen = key_len("TList", "StreamerInfo", "Doubly linked list");
        std::vector<u8> si_comp;
        bool sc = compress(si.data(), si.size(), comp_, si_comp);
        const std::vector<u8> &sp = sc ? si_comp : si;
        u64 si_seek = pos_;
        size_t si_nbytes = si_keylen + sp.size();
        {
            W w;
            key_header(w, si_nbytes, si.size(), datime_, si_keylen, si_seek, kBegin, "TList", "StreamerInfo",
                       "Doubly linked list");
            write(w.b.data(), w.b.size());
            write(sp.data(), sp.size());
        }
        // ---- the key list of every directory
        std::vector<u64> kl_seek(dirs_.size());
        std::vector<size_t> kl_nbytes(dirs_.size());
        for (size_t d = 0; d < dirs_.size(); ++d) {
            const std::string &cls = d == 0 ? std::string("TFile") : std::string("TDirectory");
            const std::string &name = d == 0 ? fname_ : dirs_[d].name;
            size_t keylen = key_len(cls, name, "");
            W kl;
            kl.i32_(i32(dirs_[d].keys.size()));
            for (auto &k : dirs_[d].keys) kl.raw(k.data(), k.size());
            kl_seek[d] = pos_;
            kl_nbytes[d] = keylen + kl.b.size();
            W w;
            key_header(w, kl_nbytes[d], kl.b.size(), datime_, keylen, pos_, dirs_[d].seek, cls, name, "");
            write(w.b.data(), w.b.size());
            write(kl.b.data(), kl.b.size());
        }
        // ---- free segments: one TFree covering [fEND, infinity)
        size_t fr_keylen = key_len("TFile", fname_, "");
        u64 fr_seek = pos_;
        size_t fr_nbytes = fr_keylen + 18;
        u64 end = pos_ + fr_nbytes;
        u64 infinity = kStartBigFile;
        while (infinity <= end) infinity *= 2;
        {
            W w;
            key_header(w, fr_nbytes, 18, datime_, fr_keylen, fr_seek, kBegin, "TFile", fname_, "");
            w.u16_(1001);
            w.i64_(i64(end));
            w.i64_(i64(infinity));
            write(w.b.data(), w.b.size());
        }
        if (std::fflush(f_) != 0) fail(path_, ": write failed (", std::strerror(errno), ")");
        // ---- back to the subdirectories' records
        u8 uuid[16];
        for (size_t d = 1; d < dirs_.size(); ++d) {
            const Dir &x = dirs_[d];
            size_t keylen = key_len("TDirectory", x.name, "");
            W w;
            key_header(w, keylen + kDirLen, kDirLen, datime_, keylen, x.seek, dirs_[x.parent].seek, "TDirectory", x.name, "");
            w.i16_(1005);  // TDirectory version (big)
            w.u32_(datime_);
            w.u32_(datime_);
            w.i32_(i32(kl_nbytes[d]));  // fNbytesKeys
            w.i32_(i32(keylen));        // fNbytesName: the record follows the directory's key
            w.i64_(i64(x.seek));        // fSeekDir
            w.i64_(i64(dirs_[x.parent].seek));  // fSeekParent
            w.i64_(i64(kl_seek[d]));    // fSeekKeys
            w.u16_(1);
            uuid_bytes(uuid);
            w.raw(uuid, 16);
            patch(x.seek, w.b);
        }
        // ---- the file header, TFile key, top TDirectory
        W h;
        h.raw("root");
        h.i32_(kRootVersion + 1000000);
        h.i32_(i32(kBegin));
        h.i64_(i64(end));      // fEND
        h.i64_(i64(fr_seek));  // fSeekFree
        h.i32_(i32(fr_nbytes));
        h.i32_(1);  // nfree
        h.i32_(i32(nbytes_name_));
        h.u8_(8);  // fUnits
        h.i32_(comp_.code());
        h.i64_(i64(si_seek));  // fSeekInfo
        h.i32_(i32(si_nbytes));
        h.u16_(1);
        uuid_bytes(uuid);
        h.raw(uuid, 16);
        h.b.resize(kBegin, 0);
        key_header(h, tfile_keylen_ + tfile_objlen_, tfile_objlen_, datime_, tfile_keylen_, kBegin, 0, "TFile", fname_, "");
        h.tstring(fname_);
        h.tstring("");
        h.i16_(1005);  // TDirectory version (big)
        h.u32_(datime_);
        h.u32_(datime_);
        h.i32_(i32(kl_nbytes[0]));  // fNbytesKeys
        h.i32_(i32(nbytes_name_));
        h.i64_(i64(kBegin));  // fSeekDir
        h.i64_(0);            // fSeekParent
        h.i64_(i64(kl_seek[0]));  // fSeekKeys
        h.u16_(1);
        uuid_bytes(uuid);
        h.raw(uuid, 16);
        patch(0, h.b);
        int r = std::fclose(f_);
        f_ = nullptr;
        if (r != 0) fail(path_, ": write failed (", std::strerror(errno), ")");
    }

  private:
    struct Dir {
        std::string name;
        size_t parent;
        u64 seek;  // its key (the top directory: kBegin, the TFile key)
        std::vector<std::vector<u8>> keys;  // the key headers of its objects and subdirectories, in order
        std::unordered_map<std::string, size_t> children;
    };
    std::string path_, fname_;
    Compression comp_;
    std::FILE *f_ = nullptr;
    u32 datime_;
    size_t tfile_keylen_, tfile_objlen_, nbytes_name_;
    u64 pos_ = 0;
    std::vector<Dir> dirs_;
    std::vector<std::unordered_map<std::string, bool>> names_;

    void claim(size_t d, const std::string &name) {
        if (name.empty() || name.find('/') != std::string::npos)
            throw UsageError(cat(path_, ": the object name '", name, "' is not valid"));
        if (names_.size() <= d) names_.resize(d + 1);
        if (!names_[d].emplace(name, true).second)
            throw UsageError(cat(path_, ": '", name, "' is written twice in the directory '", dirs_[d].name, "'"));
    }

    void patch(u64 at, const std::vector<u8> &bytes) {
        if (fseeko(f_, off_t(at), SEEK_SET) != 0 || std::fwrite(bytes.data(), 1, bytes.size(), f_) != bytes.size())
            fail(path_, ": write failed (", std::strerror(errno), ")");
    }
};

class TreeWriter {
  public:
    // a TTree in directory `dir` of `file`; its baskets go to the file as extend() is called, the TTree at finish()
    TreeWriter(std::shared_ptr<FileWriter> file, const std::string &dir, const std::string &tree, const std::string &title,
               std::vector<WSpec> specs, int threads)
        : file_(std::move(file)), tree_(tree), title_(title), specs_(std::move(specs)), comp_(file_->compression()),
          threads_(threads) {
        for (size_t i = 0; i < specs_.size(); ++i) {
            const WSpec &s = specs_[i];
            if (s.counter >= 0 && (size_t(s.counter) >= i || !specs_[s.counter].is_counter))
                fail("branch ", s.name, ": a jagged branch needs an earlier counter branch");
            if (s.is_counter && s.dtype != DType::I32) fail("counter branch ", s.name, " must be int32");
            if (s.is_string && (s.dtype != DType::U8 || s.counter >= 0 || s.is_counter))
                fail("string branch ", s.name, ": uint8 chars, no counter");
            if (s.inner < 1) fail("branch ", s.name, ": inner size 0");
        }
        dir_ = file_->dir(dir);
        outs_.resize(specs_.size());
        counter_max_.assign(specs_.size(), 0);
        string_max_.assign(specs_.size(), 0);
        keylens_.resize(specs_.size());
        for (size_t i = 0; i < specs_.size(); ++i) keylens_[i] = key_len("TBasket", specs_[i].name, tree_) + 19;
    }

    // one cluster of n entries: one basket per branch, compressed in parallel and written in branch order
    void extend(size_t n, const std::vector<WData> &data) {
        if (done_ || !file_->is_open()) fail(file_->path(), ": tree ", tree_, " is finished");
        if (data.size() != specs_.size()) fail("extend: ", data.size(), " branches given, the tree has ", specs_.size());
        for (size_t i = 0; i < specs_.size(); ++i) {
            const WSpec &s = specs_[i];
            if (s.counter >= 0) {
                if (!data[i].offsets) fail("branch ", s.name, ": jagged data without offsets");
                const i64 *o = data[i].offsets;
                for (size_t k = 0; k < n; ++k)
                    if (o[k + 1] < o[k]) fail("branch ", s.name, ": decreasing offsets");
                // the counter's values are the list lengths
                const i32 *cnt = reinterpret_cast<const i32 *>(data[s.counter].data);
                for (size_t k = 0; k < n; ++k)
                    if (i64(cnt[k]) != o[k + 1] - o[k])
                        fail("branch ", s.name, ": entry ", entries_ + i64(k), " has ", o[k + 1] - o[k], " items, its counter ",
                             specs_[s.counter].name, " says ", cnt[k]);
            }
            if (s.is_counter) {
                const i32 *cnt = reinterpret_cast<const i32 *>(data[i].data);
                for (size_t k = 0; k < n; ++k) counter_max_[i] = std::max(counter_max_[i], cnt[k]);
            }
            if (s.is_string) {
                if (!data[i].offsets) fail("branch ", s.name, ": string data without offsets");
                const i64 *o = data[i].offsets;
                for (size_t k = 0; k < n; ++k) {
                    if (o[k + 1] < o[k]) fail("branch ", s.name, ": decreasing offsets");
                    if (o[k + 1] - o[k] > i64(UINT32_MAX)) fail("branch ", s.name, ": a string longer than 4 GB");
                    string_max_[i] = std::max(string_max_[i], o[k + 1] - o[k]);
                }
            }
        }
        if (n == 0) return;  // nothing to write (an empty basket would share its first entry with the next one)
        struct Basket {
            std::vector<u8> raw, comp;
            size_t last = 0;
            bool compressed = false;
        };
        std::vector<Basket> bs(specs_.size());
        parallel_for(specs_.size(), threads_, [&](size_t i) {
            const WSpec &s = specs_[i];
            size_t size = dsize(s.dtype), keylen = keylens_[i];
            Basket &b = bs[i];
            if (s.is_string) {
                // per entry: a 1-byte length (255: then a 4-byte one) + the chars; the entry offset table as jagged
                const i64 *o = data[i].offsets;
                size_t len = 0;
                for (size_t k = 0; k < n; ++k) {
                    size_t m = size_t(o[k + 1] - o[k]);
                    len += m + (m < 255 ? 1 : 5);
                }
                b.raw.resize(len + 4 * (n + 2));
                u8 *d = b.raw.data(), *t = d + len;
                u32 v = bswap(u32(n + 1));
                std::memcpy(t, &v, 4);
                size_t at = 0;
                for (size_t k = 0; k < n; ++k) {
                    u32 off = bswap(u32(keylen + at));
                    std::memcpy(t + 4 + 4 * k, &off, 4);
                    size_t m = size_t(o[k + 1] - o[k]);
                    if (m < 255) {
                        d[at++] = u8(m);
                    } else {
                        d[at++] = 255;
                        u32 mm = bswap(u32(m));
                        std::memcpy(d + at, &mm, 4);
                        at += 4;
                    }
                    if (m) std::memcpy(d + at, data[i].data + o[k], m);
                    at += m;
                }
                u32 off = bswap(u32(keylen + at));
                std::memcpy(t + 4 + 4 * n, &off, 4);
                b.last = keylen + len;
            } else if (s.counter < 0) {
                size_t len = n * s.inner * size;
                b.raw.resize(len);
                if (len) copy_swap(data[i].data, b.raw.data(), len, size);
                b.last = keylen + len;
            } else {
                const i64 *o = data[i].offsets;
                size_t i0 = size_t(o[0]), i1 = size_t(o[n]);
                size_t len = (i1 - i0) * size;
                b.raw.resize(len + 4 * (n + 2));
                if (len) copy_swap(data[i].data + i0 * size, b.raw.data(), len, size);
                b.last = keylen + len;
                // the entry offset table: the count, then n + 1 offsets from the key start
                u8 *t = b.raw.data() + len;
                u32 v = bswap(u32(n + 1));
                std::memcpy(t, &v, 4);
                for (size_t k = 0; k <= n; ++k) {
                    u32 off = bswap(u32(keylen + size_t(o[k] - o[0]) * size));
                    std::memcpy(t + 4 + 4 * k, &off, 4);
                }
            }
            if (b.raw.size() > size_t(INT32_MAX) - keylen)
                fail("branch ", s.name, ": a basket larger than 2 GB: extend with fewer entries at a time");
            b.compressed = compress(b.raw.data(), b.raw.size(), comp_, b.comp);
        });
        for (size_t i = 0; i < specs_.size(); ++i) {
            const WSpec &s = specs_[i];
            Basket &b = bs[i];
            size_t keylen = keylens_[i];
            const std::vector<u8> &payload = b.compressed ? b.comp : b.raw;
            size_t nbytes = keylen + payload.size();
            W w;
            u64 pos = file_->pos();
            key_header(w, nbytes, b.raw.size(), file_->datime(), keylen, pos, file_->dir_seek(dir_), "TBasket", s.name, tree_);
            w.u16_(3);      // TBasket version
            w.i32_(32000);  // fBufferSize
            w.i32_(s.counter >= 0 || s.is_string ? i32(n + 2) : i32(dsize(s.dtype) * s.inner));  // fNevBufSize
            w.i32_(i32(n));        // fNevBuf
            w.i32_(i32(b.last));   // fLast
            w.u8_(0);
            file_->write(w.b.data(), w.b.size());
            file_->write(payload.data(), payload.size());
            Out &o = outs_[i];
            o.seek.push_back(i64(pos));
            o.bytes.push_back(i32(nbytes));
            o.first.push_back(entries_);
            o.tot += i64(keylen + b.raw.size());
            o.zip += i64(nbytes);
        }
        if (n > 0) {  // the clusters, merged into ranges of equal sizes
            if (!clusters_.empty() && clusters_.back().second == i64(n)) clusters_.back().first = entries_ + i64(n) - 1;
            else clusters_.push_back({entries_ + i64(n) - 1, i64(n)});
        }
        entries_ += i64(n);
    }

    // the TTree object (its baskets are written): once
    void finish() {
        if (done_) return;
        done_ = true;
        file_->put(dir_, tree_, title_, "TTree", tree_payload(key_len("TTree", tree_, title_)));
    }
    bool finished() const { return done_; }

    i64 entries() const { return entries_; }

  private:
    struct Out {
        std::vector<i64> seek, first;
        std::vector<i32> bytes;
        i64 tot = 0, zip = 0;
    };
    std::shared_ptr<FileWriter> file_;
    std::string tree_, title_;
    std::vector<WSpec> specs_;
    Compression comp_;
    int threads_;
    size_t dir_ = 0;
    bool done_ = false;
    i64 entries_ = 0;
    std::vector<Out> outs_;
    std::vector<i32> counter_max_;
    std::vector<i64> string_max_;
    std::vector<size_t> keylens_;
    std::vector<std::pair<i64, i64>> clusters_;  // (last entry, cluster size) of each range of equal clusters

    static void leaf_class(DType d, const char **cls, char *letter, bool *unsigned_) {
        switch (d) {
            case DType::Bool: *cls = "TLeafO", *letter = 'O', *unsigned_ = false; break;
            case DType::I8: *cls = "TLeafB", *letter = 'B', *unsigned_ = false; break;
            case DType::U8: *cls = "TLeafB", *letter = 'b', *unsigned_ = true; break;
            case DType::I16: *cls = "TLeafS", *letter = 'S', *unsigned_ = false; break;
            case DType::U16: *cls = "TLeafS", *letter = 's', *unsigned_ = true; break;
            case DType::I32: *cls = "TLeafI", *letter = 'I', *unsigned_ = false; break;
            case DType::U32: *cls = "TLeafI", *letter = 'i', *unsigned_ = true; break;
            case DType::I64: *cls = "TLeafL", *letter = 'L', *unsigned_ = false; break;
            case DType::U64: *cls = "TLeafL", *letter = 'l', *unsigned_ = true; break;
            case DType::F32: *cls = "TLeafF", *letter = 'F', *unsigned_ = false; break;
            default: *cls = "TLeafD", *letter = 'D', *unsigned_ = false; break;
        }
    }

    std::vector<u8> tree_payload(size_t keylen) {
        W w;
        std::vector<u32> leaf_refs(specs_.size(), 0);
        i64 tot = 0, zip = 0;
        for (auto &o : outs_) tot += o.tot, zip += o.zip;
        i64 nranges = i64(clusters_.size());
        i64 auto_flush = clusters_.empty() ? 1 : clusters_.back().second;

        size_t p_tree = w.begin();
        w.u16_(20);
        w.tnamed(tree_, title_, kMustCleanup);
        w.raw_n("@\x00\x00\x08\x00\x02\x02Z\x00\x01\x00\x01", 12);          // TAttLine
        w.raw_n("@\x00\x00\x06\x00\x02\x00\x00\x03\xe9", 10);              // TAttFill
        w.raw_n("@\x00\x00\n\x00\x03\x00\x01\x00\x01?\x80\x00\x00", 14);  // TAttMarker v3 (ROOT 6.40's)
        w.i64_(entries_);
        w.i64_(tot);  // fTotBytes
        w.i64_(zip);  // fZipBytes
        w.i64_(zip);  // fSavedBytes
        w.i64_(zip);  // fFlushedBytes
        w.f64_(1.0);  // fWeight
        w.i32_(0);    // fTimerInterval
        w.i32_(25);   // fScanField
        w.i32_(0);    // fUpdate
        w.i32_(1000);  // fDefaultEntryOffsetLen
        w.u32_(u32(nranges));  // fNClusterRange
        w.i64_(1000000000000);  // fMaxEntries
        w.i64_(1000000000000);  // fMaxEntryLoop
        w.i64_(0);              // fMaxVirtualSize
        w.i64_(-300000000);     // fAutoSave
        w.i64_(auto_flush);     // fAutoFlush: the last cluster size (the earlier ones are the cluster ranges)
        w.i64_(1000000);        // fEstimate
        if (nranges) {
            w.u8_(1);
            for (auto &c : clusters_) w.i64_(c.first);  // fClusterRangeEnd (last entry of each range)
            w.u8_(1);
            for (auto &c : clusters_) w.i64_(c.second);  // fClusterSize
        } else {
            w.u8_(0);
            w.u8_(0);
        }
        w.tiofeatures();

        // fBranches
        size_t p_arr = w.begin();
        w.u16_(3);
        w.tobject(0x03004000);
        w.tstring("");
        w.i32_(i32(specs_.size()));
        w.i32_(0);
        for (size_t bi = 0; bi < specs_.size(); ++bi) {
            const WSpec &b = specs_[bi];
            const Out &o = outs_[bi];
            const char *lclass;
            char letter;
            bool unsigned_;
            leaf_class(b.dtype, &lclass, &letter, &unsigned_);
            if (b.is_string) lclass = "TLeafC", letter = 'C', unsigned_ = false;
            std::string dims = b.counter >= 0 ? cat("[", specs_[b.counter].name, "]") : b.inner == 1 ? std::string() : cat("[", b.inner, "]");
            size_t p_any = w.begin();
            w.u32_(kNewClassTag);
            w.cstring("TBranch");
            size_t p_br = w.begin();
            w.u16_(13);
            w.tnamed(b.name, cat(b.name, dims, "/", letter), 0x00400000);
            w.raw_n("@\x00\x00\x06\x00\x02\x00\x00\x03\xe9", 10);  // TAttFill
            size_t nb = o.seek.size();
            w.i32_(comp_.code());  // fCompress
            w.i32_(32000);         // fBasketSize
            w.i32_(b.counter >= 0 || b.is_string ? 1000 : 0);  // fEntryOffsetLen
            w.i32_(i32(nb));       // fWriteBasket
            w.i64_(entries_);      // fEntryNumber
            w.tiofeatures();
            w.i32_(0);              // fOffset
            w.u32_(u32(nb + 1));    // fMaxBaskets
            w.i32_(0);              // fSplitLevel
            w.i64_(entries_);
            w.i64_(0);  // fFirstEntry
            w.i64_(o.tot);
            w.i64_(o.zip);
            w.empty_objarray();  // fBranches

            // fLeaves: one leaf
            size_t p_leaves = w.begin();
            w.u16_(3);
            w.tobject(0x03000000);
            w.tstring("");
            w.i32_(1);
            w.i32_(0);
            leaf_refs[bi] = u32(keylen + w.b.size()) + u32(kMapOffset);
            size_t p_lany = w.begin();
            w.u32_(kNewClassTag);
            w.cstring(lclass);
            size_t p_leafx = w.begin();
            w.u16_(1);
            size_t p_leaf = w.begin();
            w.u16_(2);
            size_t p_named = w.begin();
            w.u16_(1);
            w.tobject(0x03000000);
            w.tstring(b.name);
            w.tstring(cat(b.name, dims));
            w.end(p_named);
            // fLen: a TLeafC's is its longest string + 1 (ROOT's read buffer)
            w.i32_(b.is_string ? i32(std::min<i64>(string_max_[bi] + 1, INT32_MAX)) : b.counter >= 0 ? 1 : i32(b.inner));
            w.i32_(i32(dsize(b.dtype)));  // fLenType
            w.i32_(0);                                  // fOffset
            w.u8_(b.is_counter ? 1 : 0);                // fIsRange
            w.u8_(unsigned_ ? 1 : 0);
            w.u32_(b.counter >= 0 ? leaf_refs[b.counter] : 0);  // fLeafCount: a reference to the (earlier) counter leaf
            w.end(p_leaf);
            // fMinimum, fMaximum: ROOT sizes jagged-array buffers from the counter leaf's fMaximum (the largest count)
            if (b.is_counter) {
                w.i32_(0);
                w.i32_(counter_max_[bi]);
            } else if (b.is_string) {
                w.i32_(0);
                w.i32_(i32(std::min<i64>(string_max_[bi], INT32_MAX)));
            } else {
                std::vector<u8> zeros(2 * dsize(b.dtype), 0);
                w.raw(zeros.data(), zeros.size());
            }
            w.end(p_leafx);
            w.end(p_lany);
            w.end(p_leaves);

            w.empty_objarray();  // fBaskets
            w.u8_(1);
            for (auto v : o.bytes) w.i32_(v);
            w.i32_(0);
            w.u8_(1);
            for (auto v : o.first) w.i64_(v);
            w.i64_(entries_);
            w.u8_(1);
            for (auto v : o.seek) w.i64_(v);
            w.i64_(0);
            w.tstring("");  // fFileName
            w.end(p_br);
            w.end(p_any);
        }
        w.end(p_arr);

        // fLeaves: references to the leaves streamed above
        size_t p_l = w.begin();
        w.u16_(3);
        w.tobject(0x03000000);
        w.tstring("");
        w.i32_(i32(specs_.size()));
        w.i32_(0);
        for (u32 r : leaf_refs) w.u32_(r);
        w.end(p_l);
        // fAliases, fIndexValues, fIndex, fTreeIndex, fFriends, fUserInfo, fBranchRef
        std::vector<u8> zeros(28, 0);
        w.raw(zeros.data(), zeros.size());
        w.end(p_tree);
        return std::move(w.b);
    }
};

}  // namespace rootio
