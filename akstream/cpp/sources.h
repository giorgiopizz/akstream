// Sources of bytes for rootio: a mapped local file, plain HTTP (range requests on one keep-alive connection), and a
// remote-file plugin through the C table of remote_abi.h (XRootD).
#pragma once

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>

#include "remote_abi.h"
#include "rootio.h"

namespace rootio {

// ---------------------------------------------------------------- local file
class MmapSource : public Source {
  public:
    explicit MmapSource(const std::string &path) {
        url = path;
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            int e = errno;
            if (e == ENOENT) throw NoFileError(cat(path, ": no such file"));
            fail(path, ": ", std::strerror(e));
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            int e = errno;
            ::close(fd);
            fail(path, ": ", std::strerror(e));
        }
        size_ = u64(st.st_size);
        if (size_ > 0) {
            void *p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) {
                int e = errno;
                ::close(fd);
                fail(path, ": mmap failed (", std::strerror(e), ")");
            }
            map_ = static_cast<const u8 *>(p);
        }
        ::close(fd);
    }
    ~MmapSource() override {
        if (map_) munmap(const_cast<u8 *>(map_), size_);
    }
    u64 size() override { return size_; }
    const u8 *base() override { return map_ ? map_ : reinterpret_cast<const u8 *>(""); }
    void fetch(const Range *r, size_t n, u8 *const *dst) override {
        for (size_t i = 0; i < n; ++i) std::memcpy(dst[i], map_ + r[i].off, r[i].len);
    }
    // the pages of these ranges out of the process (MADV_DONTNEED: a read-only file mapping refaults them from the
    // page cache if read again): RSS stays the arrays read, not the part of the file touched so far
    void release(const std::vector<Range> &r) override {
        if (!map_) return;
        static const u64 page = u64(sysconf(_SC_PAGESIZE));
        for (auto &x : r) {
            if (!x.len) continue;
            u64 lo = x.off / page * page, hi = std::min(size_, (x.off + x.len + page - 1) / page * page);
            if (hi > lo) madvise(const_cast<u8 *>(map_) + lo, hi - lo, MADV_DONTNEED);
        }
    }

  private:
    const u8 *map_ = nullptr;
    u64 size_ = 0;
};

// ---------------------------------------------------------------- plain HTTP
// GET with one Range per request on a keep-alive connection; ranges closer than kMerge are fetched together. A request
// that gets no answer within `timeout` seconds (< 0: no limit) raises TimeoutError. Redirects are followed.
class HttpSource : public Source {
  public:
    HttpSource(const std::string &u, double timeout) : timeout_(timeout) {
        url = u;
        set_target(u);
        size_ = head();
    }
    ~HttpSource() override { disconnect(); }
    u64 size() override { return size_; }

    void fetch(const Range *r, size_t n, u8 *const *dst) override {
        std::lock_guard<std::mutex> g(m_);
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return r[a].off < r[b].off; });
        std::vector<u8> buf;
        for (size_t a = 0; a < n;) {
            u64 lo = r[order[a]].off, hi = lo + r[order[a]].len;
            size_t b = a + 1;
            while (b < n && r[order[b]].off <= hi + kMerge) hi = std::max(hi, r[order[b]].off + r[order[b]].len), ++b;
            if (hi > lo) {
                buf.resize(hi - lo);
                get(lo, hi - lo, buf.data());
                for (size_t k = a; k < b; ++k) std::memcpy(dst[order[k]], buf.data() + (r[order[k]].off - lo), r[order[k]].len);
            }
            a = b;
        }
    }

  private:
    static constexpr u64 kMerge = 256 << 10;
    double timeout_;
    u64 size_ = 0;
    std::string host_, port_, path_;
    int fd_ = -1;
    std::mutex m_;
    std::chrono::steady_clock::time_point deadline_;

    void set_target(const std::string &u) {
        if (u.rfind("https://", 0) == 0)
            fail(u, ": https is not supported (plain http:// and root:// are)");
        if (u.rfind("http://", 0) != 0) fail(u, ": not an http:// URL");
        std::string rest = u.substr(7);
        size_t slash = rest.find('/');
        std::string hostport = rest.substr(0, slash);
        path_ = slash == std::string::npos ? "/" : rest.substr(slash);
        size_t colon = hostport.rfind(':');
        if (colon != std::string::npos && hostport.find(']') == std::string::npos) {
            host_ = hostport.substr(0, colon), port_ = hostport.substr(colon + 1);
        } else {
            host_ = hostport, port_ = "80";
        }
        if (host_.size() > 2 && host_.front() == '[' && host_.back() == ']') host_ = host_.substr(1, host_.size() - 2);
    }

    [[noreturn]] void timed_out(const char *what) {
        disconnect();
        throw TimeoutError(cat(url, ": ", what, " timed out after ", timeout_, " s"));
    }

    int wait_ms() {
        if (timeout_ < 0) return -1;
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - std::chrono::steady_clock::now()).count();
        return int(std::max<long long>(left, 0));
    }

    void wait(short events, const char *what) {
        pollfd p{fd_, events, 0};
        for (;;) {
            int ms = wait_ms();
            if (ms == 0) timed_out(what);
            int r = poll(&p, 1, ms);
            if (r > 0) return;
            if (r == 0) timed_out(what);
            if (errno != EINTR) fail(url, ": poll failed (", std::strerror(errno), ")");
        }
    }

    void disconnect() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

    void connect() {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        int e = getaddrinfo(host_.c_str(), port_.c_str(), &hints, &res);
        if (e != 0) fail(url, ": cannot resolve ", host_, " (", gai_strerror(e), ")");
        std::string last = "no address";
        for (addrinfo *a = res; a; a = a->ai_next) {
            fd_ = socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, a->ai_protocol);
            if (fd_ < 0) continue;
            int r = ::connect(fd_, a->ai_addr, a->ai_addrlen);
            if (r != 0 && errno == EINPROGRESS) {
                try {
                    wait(POLLOUT, "connect");
                } catch (...) {
                    freeaddrinfo(res);
                    throw;
                }
                int soerr = 0;
                socklen_t len = sizeof soerr;
                getsockopt(fd_, SOL_SOCKET, SO_ERROR, &soerr, &len);
                r = soerr ? -1 : 0;
                errno = soerr;
            }
            if (r == 0) {
                int one = 1;
                setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                freeaddrinfo(res);
                return;
            }
            last = std::strerror(errno);
            disconnect();
        }
        freeaddrinfo(res);
        fail(url, ": cannot connect to ", host_, ":", port_, " (", last, ")");
    }

    void send_all(const std::string &s) {
        size_t at = 0;
        while (at < s.size()) {
            wait(POLLOUT, "request");
            ssize_t k = ::send(fd_, s.data() + at, s.size() - at, MSG_NOSIGNAL);
            if (k < 0) {
                if (errno == EAGAIN || errno == EINTR) continue;
                throw Error(cat(url, ": send failed (", std::strerror(errno), ")"));
            }
            at += size_t(k);
        }
    }

    // reads into `in` (holding bytes already received) until it holds n bytes
    void recv_some(std::string &in) {
        char buf[65536];
        for (;;) {
            wait(POLLIN, "read");
            ssize_t k = ::recv(fd_, buf, sizeof buf, 0);
            if (k > 0) {
                in.append(buf, size_t(k));
                return;
            }
            if (k == 0) throw Error(cat(url, ": the server closed the connection"));
            if (errno != EAGAIN && errno != EINTR) throw Error(cat(url, ": recv failed (", std::strerror(errno), ")"));
        }
    }

    struct Response {
        int status = 0;
        std::unordered_map<std::string, std::string> headers;
        std::string pending;  // body bytes received with the headers
    };

    Response request(const std::string &method, const std::string &extra) {
        std::string req = cat(method, " ", path_, " HTTP/1.1\r\nHost: ", host_, "\r\nUser-Agent: akstream\r\n", extra,
                              "Connection: keep-alive\r\n\r\n");
        for (int attempt = 0;; ++attempt) {
            bool fresh = fd_ < 0;
            if (fresh) connect();
            try {
                send_all(req);
                Response r;
                std::string in;
                size_t end;
                while ((end = in.find("\r\n\r\n")) == std::string::npos) recv_some(in);
                std::string head = in.substr(0, end);
                r.pending = in.substr(end + 4);
                size_t line_end = head.find("\r\n");
                std::string status = head.substr(0, line_end);
                size_t sp = status.find(' ');
                if (sp == std::string::npos) fail(url, ": bad HTTP status line '", status, "'");
                r.status = std::atoi(status.c_str() + sp + 1);
                size_t at = line_end == std::string::npos ? head.size() : line_end + 2;
                while (at < head.size()) {
                    size_t e = head.find("\r\n", at);
                    if (e == std::string::npos) e = head.size();
                    std::string line = head.substr(at, e - at);
                    size_t colon = line.find(':');
                    if (colon != std::string::npos) {
                        std::string k = line.substr(0, colon);
                        for (auto &ch : k) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                        r.headers[k] = trim(line.substr(colon + 1));
                    }
                    at = e + 2;
                }
                return r;
            } catch (TimeoutError &) {
                throw;
            } catch (Error &) {
                disconnect();
                if (fresh || attempt > 0) throw;  // a stale keep-alive connection: one retry on a new one
            }
        }
    }

    size_t content_length(const Response &r) {
        auto it = r.headers.find("content-length");
        if (it == r.headers.end()) fail(url, ": HTTP response without Content-Length");
        return size_t(std::strtoull(it->second.c_str(), nullptr, 10));
    }

    void read_body(Response &r, size_t n, u8 *dst) {
        size_t have = std::min(r.pending.size(), n);
        std::memcpy(dst, r.pending.data(), have);
        while (have < n) {
            wait(POLLIN, "read");
            ssize_t k = ::recv(fd_, dst + have, n - have, 0);
            if (k > 0) {
                have += size_t(k);
                continue;
            }
            if (k == 0) {
                disconnect();
                throw Error(cat(url, ": the server closed the connection"));
            }
            if (errno != EAGAIN && errno != EINTR) {
                disconnect();
                throw Error(cat(url, ": recv failed (", std::strerror(errno), ")"));
            }
        }
        auto c = r.headers.find("connection");
        if (c != r.headers.end() && (c->second == "close" || c->second == "Close")) disconnect();
    }

    void discard_body(Response &r) {
        auto it = r.headers.find("content-length");
        size_t n = it == r.headers.end() ? 0 : size_t(std::strtoull(it->second.c_str(), nullptr, 10));
        std::vector<u8> sink(n);
        if (n) read_body(r, n, sink.data());
        if (it == r.headers.end()) disconnect();
    }

    bool redirected(Response &r) {
        if (r.status != 301 && r.status != 302 && r.status != 303 && r.status != 307 && r.status != 308) return false;
        auto it = r.headers.find("location");
        if (it == r.headers.end()) fail(url, ": redirect without a Location");
        std::string loc = it->second;
        discard_body(r);
        disconnect();
        if (loc.rfind("/", 0) == 0) path_ = loc;
        else set_target(loc);
        return true;
    }

    [[noreturn]] void bad_status(Response &r, const char *what) {
        int s = r.status;
        disconnect();
        if (s == 404) throw NoFileError(cat(url, ": not found (HTTP 404)"));
        fail(url, ": HTTP ", s, " for ", what);
    }

    void start() {
        if (timeout_ >= 0)
            deadline_ = std::chrono::steady_clock::now() + std::chrono::microseconds(i64(timeout_ * 1e6));
    }

    u64 head() {
        for (int hops = 0; hops < 10; ++hops) {
            start();
            Response r = request("HEAD", "");
            if (redirected(r)) continue;
            if (r.status == 200) return content_length(r);
            if (r.status != 405 && r.status != 501) bad_status(r, "HEAD");
            // no HEAD: the size from the Content-Range of a one-byte GET
            start();
            Response g = request("GET", "Range: bytes=0-0\r\n");
            if (redirected(g)) continue;
            auto it = g.headers.find("content-range");
            if (g.status != 206 || it == g.headers.end()) bad_status(g, "GET bytes=0-0");
            size_t slash = it->second.rfind('/');
            discard_body(g);
            return std::strtoull(it->second.c_str() + slash + 1, nullptr, 10);
        }
        fail(url, ": too many redirects");
    }

    void get(u64 off, u64 len, u8 *dst) {
        for (int hops = 0; hops < 10; ++hops) {
            start();
            Response r = request("GET", cat("Range: bytes=", off, "-", off + len - 1, "\r\n"));
            if (redirected(r)) continue;
            if (r.status == 206) {
                size_t n = content_length(r);
                if (n != len) {
                    discard_body(r);
                    fail(url, ": asked for ", len, " bytes at ", off, ", got ", n);
                }
                read_body(r, n, dst);
                return;
            }
            if (r.status == 200) {  // the range ignored: the whole file
                size_t n = content_length(r);
                if (n < off + len) {
                    discard_body(r);
                    fail(url, ": a ", n, "-byte answer for bytes ", off, "-", off + len);
                }
                std::vector<u8> all(n);
                read_body(r, n, all.data());
                std::memcpy(dst, all.data() + off, len);
                return;
            }
            bad_status(r, "a range request");
        }
        fail(url, ": too many redirects");
    }
};

// ---------------------------------------------------------------- a remote-file plugin (remote_abi.h)
class PluginSource : public Source {
  public:
    PluginSource(const aks_remote *vt, const std::string &u, double timeout) : vt_(vt) {
        url = u;
        char err[1024] = {0};
        int to = 0;
        h_ = vt_->open(u.c_str(), timeout, err, sizeof err, &to);
        if (!h_) raise(err, to);
        if (vt_->size(h_, &size_, err, sizeof err, &to) != 0) {
            vt_->close(h_);
            h_ = nullptr;
            raise(err, to);
        }
    }
    ~PluginSource() override {
        if (h_) vt_->close(h_);
    }
    u64 size() override { return size_; }
    void fetch(const Range *r, size_t n, u8 *const *dst) override {
        std::vector<u64> off(n), len(n);
        for (size_t i = 0; i < n; ++i) off[i] = r[i].off, len[i] = r[i].len;
        char err[1024] = {0};
        int to = 0;
        if (vt_->fetch(h_, n, off.data(), len.data(), dst, err, sizeof err, &to) != 0) raise(err, to);
    }

  private:
    const aks_remote *vt_;
    void *h_ = nullptr;
    u64 size_ = 0;
    [[noreturn]] void raise(const char *err, int timed_out) {
        std::string msg = cat(url, ": ", err);
        if (timed_out) throw TimeoutError(msg);
        if (std::strstr(err, "No such file") || std::strstr(err, "not found") || std::strstr(err, "[3011]"))
            throw NoFileError(msg);
        throw Error(msg);
    }
};

}  // namespace rootio
