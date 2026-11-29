// akstream._core.io: ROOT files (TTree reading and writing) in C++, for akstream/root.py.
//
// The format code is akstream/cpp/rootio.h (a port of rootrs); the sources of bytes akstream/cpp/sources.h: a mapped
// local file, plain HTTP, or a remote-file plugin (akstream._xrootd for root://) handed in as a capsule. Arrays come
// back as numpy arrays that own their buffers (nothing points into the file). The GIL is released while reading,
// decompressing, compressing and writing.
#include "common.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "hist.h"
#include "rootio.h"
#include "sources.h"

using namespace rootio;

namespace {

nb::dlpack::dtype dl(DType d) {
    switch (d) {
        case DType::Bool: return nb::dtype<bool>();
        case DType::I8: return nb::dtype<std::int8_t>();
        case DType::U8: return nb::dtype<u8>();
        case DType::I16: return nb::dtype<i16>();
        case DType::U16: return nb::dtype<u16>();
        case DType::I32: return nb::dtype<i32>();
        case DType::U32: return nb::dtype<u32>();
        case DType::I64: return nb::dtype<i64>();
        case DType::U64: return nb::dtype<u64>();
        case DType::F32: return nb::dtype<float>();
        default: return nb::dtype<double>();
    }
}

// a numpy array owning `buf` (released into a capsule)
nb::object to_numpy(Buffer &buf, DType d, std::vector<size_t> shape) {
    u8 *p = buf.release();
    if (!p) p = static_cast<u8 *>(std::malloc(1));
    nb::capsule owner(p, [](void *q) noexcept { std::free(q); });
    nb::ndarray<nb::numpy> a(p, shape.size(), shape.data(), owner, nullptr, dl(d));
    return nb::cast(a, nb::rv_policy::reference);
}

std::shared_ptr<Source> open_source(const std::string &url, double timeout, nb::object remote) {
    if (url.rfind("root://", 0) == 0 || url.rfind("roots://", 0) == 0 || url.rfind("xroot://", 0) == 0) {
        if (remote.is_none()) fail(url, ": root:// needs akstream._xrootd (akstream built with the XRootD client)");
        nb::capsule cap = nb::cast<nb::capsule>(remote);
        auto *vt = static_cast<const aks_remote *>(cap.data());
        if (!vt || vt->abi != AKS_REMOTE_ABI) fail(url, ": the remote-file plugin has another interface version");
        nb::gil_scoped_release release;
        return std::make_shared<PluginSource>(vt, url, timeout);
    }
    nb::gil_scoped_release release;
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) return std::make_shared<HttpSource>(url, timeout);
    std::string path = url.rfind("file://", 0) == 0 ? url.substr(7) : url;
    return std::make_shared<MmapSource>(path);
}

class PyTree;

class PyFile {
  public:
    PyFile(const std::string &url, double timeout, nb::object remote) {
        auto src = open_source(url, timeout, remote);
        nb::gil_scoped_release release;
        file_ = std::make_shared<RootFile>(src);
    }
    std::string url() const { return file_->src->url; }
    std::vector<std::tuple<std::string, int, std::string>> keys() const {
        std::vector<std::tuple<std::string, int, std::string>> out;
        for (auto &k : file_->keys) out.emplace_back(k.name, int(k.cycle), k.classname);
        return out;
    }
    std::shared_ptr<RootFile> file() const { return file_; }

    std::string classname(const std::string &path) {
        nb::gil_scoped_release release;
        return file_->find_key(path).classname;
    }

    // [(name, cycle, class)] of the directory at `path` ("": the top one)
    std::vector<std::tuple<std::string, int, std::string>> dir_keys(const std::string &path) {
        std::vector<Key> ks;
        {
            nb::gil_scoped_release release;
            if (path.empty() || path == "/") {
                ks = file_->keys;
            } else {
                Key k = file_->find_key(path);
                if (k.classname.rfind("TDirectory", 0) != 0) fail(file_->src->url, ": '", path, "' is a ", k.classname, ", not a directory");
                ks = file_->read_directory(k.seek + k.keylen);
            }
        }
        std::vector<std::tuple<std::string, int, std::string>> out;
        for (auto &k : ks) out.emplace_back(k.name, int(k.cycle), k.classname);
        return out;
    }

    // the histogram at `path`: {class, name, title, axes [(name, title, nbins, xmin, xmax, edges, labels)], values,
    // sumw2 (None: no fSumw2), entries, thn, tsumw, tsumw2, tsumwx, tsumwx2}; values / sumw2 in the class's storage
    // order (TH: x fastest; THn: the last axis fastest)
    nb::dict read_hist(const std::string &path) {
        ReadHist r;
        {
            nb::gil_scoped_release release;
            Key key = file_->find_key(path);
            r = rootio::read_hist(file_->key_payload(key), key.keylen, key.classname);
        }
        auto vec = [](const std::vector<double> &v) {
            double *p = new double[v.size() ? v.size() : 1];
            std::copy(v.begin(), v.end(), p);
            nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<double *>(q); });
            size_t n = v.size();
            return nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(p, {n}, owner));
        };
        nb::dict d;
        d["class"] = r.cls;
        d["name"] = r.spec.name;
        d["title"] = r.spec.title;
        nb::list axes;
        for (auto &a : r.spec.axes)
            axes.append(nb::make_tuple(a.name, a.title, a.nbins, a.xmin, a.xmax, a.edges, a.labels));
        d["axes"] = axes;
        d["values"] = vec(r.spec.values);
        d["sumw2"] = r.spec.sumw2.empty() ? nb::none() : vec(r.spec.sumw2);
        d["entries"] = r.spec.entries ? *r.spec.entries : 0.0;
        d["thn"] = r.spec.thn;
        d["tsumw"] = r.tsumw;
        d["tsumw2"] = r.tsumw2;
        d["tsumwx"] = r.tsumwx;
        d["tsumwx2"] = r.tsumwx2;
        return d;
    }

    // (class name, key length, the uncompressed streamed object) of the key at `path` (diagnostics, tests)
    nb::tuple payload(const std::string &path) {
        Key key;
        std::vector<u8> raw;
        {
            nb::gil_scoped_release release;
            key = file_->find_key(path);
            raw = file_->key_payload(key);
        }
        return nb::make_tuple(key.classname, key.keylen,
                              nb::bytes(reinterpret_cast<const char *>(raw.data()), raw.size()));
    }

  private:
    std::shared_ptr<RootFile> file_;
};

class PyTree {
  public:
    PyTree(const PyFile &f, const std::string &name) : file_(f.file()) {
        nb::gil_scoped_release release;
        Key key = file_->find_key(name);
        if (key.classname != "TTree") throw MissingError(cat(file_->src->url, ": '", name, "' is a ", key.classname, ", not a TTree"));
        name_ = key.name;
        meta_ = TreeMeta::read(file_->key_payload(key), key.keylen);
        std::vector<size_t> stack(meta_.top.rbegin(), meta_.top.rend());
        while (!stack.empty()) {  // file order, depth first
            size_t i = stack.back();
            stack.pop_back();
            order_.push_back(i);
            auto &ch = meta_.branches[i].children;
            for (auto it = ch.rbegin(); it != ch.rend(); ++it) stack.push_back(*it);
        }
        for (size_t i : order_) by_name_.emplace(meta_.branches[i].name, i);
    }

    std::string name() const { return name_; }
    i64 num_entries() const { return meta_.entries; }

    // [(name, dtype or None, jagged, inner, reason)] in file order; dtype "string" for TLeafC (jagged uint8 chars);
    // None: not readable, `reason` says why
    std::vector<std::tuple<std::string, std::optional<std::string>, bool, size_t, std::string>> branches() const {
        std::vector<std::tuple<std::string, std::optional<std::string>, bool, size_t, std::string>> out;
        for (size_t i : order_) {
            std::string why;
            auto it = interpret(meta_, meta_.branches[i], &why);
            if (it) out.emplace_back(meta_.branches[i].name, std::string(it->str ? "string" : dname(it->dtype)), it->jagged, it->inner, "");
            else out.emplace_back(meta_.branches[i].name, std::nullopt, false, 0, why);
        }
        return out;
    }

    std::string title(const std::string &name) const { return branch(name).title; }

    // {name: array} (flat; shape (n, k) for fixed-size arrays) or {name: (offsets, content)} (jagged)
    nb::list arrays(const std::vector<std::string> &names, i64 start, i64 stop, int threads) {
        std::vector<const BranchInfo *> bs;
        std::vector<Interp> its;
        for (auto &n : names) {
            const BranchInfo &b = branch(n);
            std::string why;
            auto it = interpret(meta_, b, &why);
            if (!it) fail(file_->src->url, ": branch ", n, " cannot be read: ", why);
            bs.push_back(&b);
            its.push_back(*it);
        }
        i64 n = meta_.entries;
        auto norm = [n](i64 x) { return x < 0 ? std::max<i64>(x + n, 0) : std::min(x, n); };
        start = norm(start);
        stop = std::max(norm(stop), start);
        std::vector<Column> cols;
        {
            nb::gil_scoped_release release;
            cols = read_columns(*file_->src, bs, its, start, stop, threads);
        }
        nb::list out;
        for (auto &c : cols) {
            if (!c.it.jagged) {
                std::vector<size_t> shape = {c.entries};
                if (c.it.inner > 1) shape.push_back(c.it.inner);
                out.append(to_numpy(c.data, c.it.dtype, shape));
            } else {
                nb::object offs = to_numpy(c.offsets, DType::I64, {c.entries + 1});
                nb::object content = to_numpy(c.data, c.it.dtype, {c.items});
                out.append(nb::make_tuple(offs, content));
            }
        }
        return out;
    }

    // diagnostics of one branch (as rootrs's branch_info)
    nb::dict branch_info(const std::string &name) const {
        const BranchInfo &b = branch(name);
        nb::dict d;
        d["name"] = b.name;
        d["title"] = b.title;
        d["class"] = b.cls;
        d["class_name"] = b.class_name;
        d["entries"] = b.entries;
        d["num_baskets"] = b.write_basket;
        d["entry_offset_len"] = b.entry_offset_len;
        d["basket_seek"] = std::vector<i64>(b.basket_seek.begin(), b.basket_seek.begin() + std::min(b.write_basket, b.basket_seek.size()));
        d["basket_entry"] = std::vector<i64>(b.basket_entry.begin(), b.basket_entry.begin() + std::min(b.write_basket, b.basket_entry.size()));
        d["basket_bytes"] = std::vector<i32>(b.basket_bytes.begin(), b.basket_bytes.begin() + std::min(b.write_basket, b.basket_bytes.size()));
        nb::list leaves;
        for (size_t l : b.leaves) {
            const LeafInfo &x = meta_.leaves[l];
            nb::dict ld;
            ld["class"] = x.cls;
            ld["name"] = x.name;
            ld["title"] = x.title;
            ld["len"] = x.len;
            ld["len_type"] = x.len_type;
            ld["unsigned"] = x.is_unsigned;
            if (x.count == LeafCount::Leaf) ld["leaf_count"] = meta_.leaves[x.count_leaf].name;
            else if (x.count == LeafCount::Unresolved) ld["leaf_count"] = "?";
            else ld["leaf_count"] = nb::none();
            leaves.append(ld);
        }
        d["leaves"] = leaves;
        std::string why;
        auto it = interpret(meta_, b, &why);
        d["interpretation"] = it ? describe(*it) : "unsupported: " + why;
        return d;
    }

  private:
    std::shared_ptr<RootFile> file_;
    std::string name_;
    TreeMeta meta_;
    std::vector<size_t> order_;
    std::unordered_map<std::string, size_t> by_name_;

    const BranchInfo &branch(const std::string &name) const {
        auto it = by_name_.find(name);
        if (it == by_name_.end()) throw MissingError(cat(file_->src->url, ": no branch named '", name, "' in ", name_));
        return meta_.branches[it->second];
    }
};

using akstream::AnyArray;
using Offsets = akstream::Ids;

using Values = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
// (name, title, nbins, xmin, xmax, edges (empty: regular), labels (empty: none))
using AxisTuple = std::tuple<std::string, std::string, i32, double, double, std::vector<double>, std::vector<std::string>>;

HistSpec hist_spec(const std::string &name, const std::string &title, const std::vector<AxisTuple> &axes, Values values,
                   std::optional<Values> sumw2, std::optional<double> entries, bool thn) {
    HistSpec h;
    h.name = name, h.title = title, h.entries = entries, h.thn = thn;
    for (auto &[an, at, nbins, xmin, xmax, edges, labels] : axes) h.axes.push_back({an, at, nbins, xmin, xmax, edges, labels});
    h.values.assign(values.data(), values.data() + values.shape(0));
    if (sumw2) h.sumw2.assign(sumw2->data(), sumw2->data() + sumw2->shape(0));
    h.check();
    return h;
}

std::pair<std::string, std::string> split_path(const std::string &path) {
    size_t slash = path.rfind('/');
    if (slash == std::string::npos) return {"", path};
    return {path.substr(0, slash), path.substr(slash + 1)};
}

class PyTreeWriter {
  public:
    PyTreeWriter(std::shared_ptr<TreeWriter> w, std::vector<WSpec> specs) : w_(std::move(w)), specs_(std::move(specs)) {}

    // data: one (array, offsets or None) per branch, n entries
    void extend(size_t n, const std::vector<std::pair<AnyArray, std::optional<Offsets>>> &data) {
        if (data.size() != specs_.size()) fail("extend: ", data.size(), " branches given, the tree has ", specs_.size());
        std::vector<WData> wd(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            const WSpec &s = specs_[i];
            const AnyArray &a = data[i].first;
            if (a.dtype() != dl(s.dtype)) fail("branch ", s.name, ": data of another dtype than ", dname(s.dtype));
            size_t items = a.size();
            if (s.counter >= 0 || s.is_string) {
                if (!data[i].second) fail("branch ", s.name, ": jagged data without offsets");
                const Offsets &o = *data[i].second;
                if (o.shape(0) != n + 1) fail("branch ", s.name, ": ", o.shape(0), " offsets for ", n, " entries");
                const i64 *op = o.data();
                if (op[0] < 0 || size_t(op[n]) > items) fail("branch ", s.name, ": offsets out of the content");
                wd[i].offsets = op;
            } else if (items != n * s.inner) {
                fail("branch ", s.name, ": ", items, " items for ", n, " entries of ", s.inner);
            }
            wd[i].data = static_cast<const u8 *>(a.data());
        }
        nb::gil_scoped_release release;
        w_->extend(n, wd);
    }

    void finish() {
        nb::gil_scoped_release release;
        w_->finish();
    }
    i64 entries() const { return w_->entries(); }

  private:
    std::shared_ptr<TreeWriter> w_;
    std::vector<WSpec> specs_;
};

class PyFileWriter {
  public:
    PyFileWriter(const std::string &path, const std::string &compression, int level) {
        Compression c = Compression::parse(compression, level);
        nb::gil_scoped_release release;
        f_ = std::make_shared<FileWriter>(path, c);
    }

    // a TTree at `path` ("dir/name"); specs: [(name, dtype, inner, counter index or -1, is_counter, is_string)]
    PyTreeWriter tree(const std::string &path, const std::string &title,
                      const std::vector<std::tuple<std::string, std::string, size_t, i64, bool, bool>> &specs, int threads) {
        open();
        std::vector<WSpec> ws;
        for (auto &[name, dtype, inner, counter, is_counter, is_string] : specs) {
            auto d = parse_dtype(dtype);
            if (!d) fail("branch ", name, ": dtype ", dtype, " cannot be written");
            ws.push_back({name, *d, inner, counter, is_counter, is_string});
        }
        auto [dir, name] = split_path(path);
        auto w = std::make_shared<TreeWriter>(f_, dir, name, title, ws, threads);
        trees_.push_back(w);
        return PyTreeWriter(w, ws);
    }

    // a histogram at `path` ("dir/name"): TH1D / TH2D / TH3D, or THnD with thn
    void put_hist(const std::string &path, const std::string &title, const std::vector<AxisTuple> &axes, Values values,
                  std::optional<Values> sumw2, std::optional<double> entries, bool thn) {
        open();
        auto [dir, name] = split_path(path);
        HistSpec h = hist_spec(name, title, axes, values, sumw2, entries, thn);
        nb::gil_scoped_release release;
        std::string cls = h.cls();
        std::vector<u8> raw = serialize_hist(h, key_len(cls, name, title));
        f_->put(f_->dir(dir), name, title, cls, raw);
    }

    void mkdir(const std::string &path) {
        open();
        f_->dir(path);
    }

    // the trees not finished yet, then the file
    void close() {
        if (!f_) return;
        nb::gil_scoped_release release;
        for (auto &t : trees_) t->finish();
        f_->close();
        trees_.clear();
        f_.reset();
    }
    bool closed() const { return !f_; }

  private:
    std::shared_ptr<FileWriter> f_;
    std::vector<std::shared_ptr<TreeWriter>> trees_;
    void open() const {
        if (!f_) fail("the file is closed");
    }
};

// the bytes a histogram streams to (diagnostics, tests): its offsets counted from `origin` (the key length)
nb::bytes serialize(size_t origin, const std::string &name, const std::string &title, const std::vector<AxisTuple> &axes,
                    Values values, std::optional<Values> sumw2, std::optional<double> entries, bool thn) {
    HistSpec h = hist_spec(name, title, axes, values, sumw2, entries, thn);
    std::vector<u8> raw = serialize_hist(h, origin);
    return nb::bytes(reinterpret_cast<const char *>(raw.data()), raw.size());
}

}  // namespace

// a string branch (offsets n + 1, UTF-8 chars) as one Python str per row; bytes that are not UTF-8 are kept as
// surrogates (as awkward's to_list)
nb::list strings(Offsets offsets, nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> chars) {
    size_t n = offsets.shape(0) ? offsets.shape(0) - 1 : 0;
    const i64 *o = offsets.data();
    const char *c = reinterpret_cast<const char *>(chars.data());
    i64 size = static_cast<i64>(chars.shape(0));
    for (size_t i = 0; i < n; ++i)
        if (o[i] < 0 || o[i + 1] < o[i] || o[i + 1] > size) throw std::invalid_argument("strings: bad offsets");
    nb::list out;
    for (size_t i = 0; i < n; ++i) {
        PyObject *s = PyUnicode_DecodeUTF8(c + o[i], o[i + 1] - o[i], "surrogateescape");
        if (!s) throw nb::python_error();
        out.append(nb::steal(s));
    }
    return out;
}

void akstream::init_io(nb::module_ m) {
    m.doc() = "akstream's ROOT file reading and writing (C++, ported from rootrs)";
    nb::register_exception_translator([](const std::exception_ptr &p, void *) {
        try {
            std::rethrow_exception(p);
        } catch (const TimeoutError &e) {
            PyErr_SetString(PyExc_TimeoutError, e.what());
        } catch (const UsageError &e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const NoFileError &e) {
            PyErr_SetString(PyExc_FileNotFoundError, e.what());
        } catch (const MissingError &e) {
            PyErr_SetString(PyExc_KeyError, e.what());
        } catch (const Error &e) {
            PyErr_SetString(PyExc_OSError, e.what());
        }
    });
    nb::class_<PyFile>(m, "File")
        .def(nb::init<const std::string &, double, nb::object>(), nb::arg("url"), nb::arg("timeout") = -1.0,
             nb::arg("remote") = nb::none())
        .def_prop_ro("url", &PyFile::url)
        .def("keys", &PyFile::keys)
        .def("payload", &PyFile::payload, nb::arg("path"))
        .def("read_hist", &PyFile::read_hist, nb::arg("path"))
        .def("classname", &PyFile::classname, nb::arg("path"))
        .def("dir_keys", &PyFile::dir_keys, nb::arg("path"));
    nb::class_<PyTree>(m, "Tree")
        .def(nb::init<const PyFile &, const std::string &>(), nb::arg("file"), nb::arg("name"))
        .def_prop_ro("name", &PyTree::name)
        .def_prop_ro("num_entries", &PyTree::num_entries)
        .def("branches", &PyTree::branches)
        .def("title", &PyTree::title)
        .def("branch_info", &PyTree::branch_info)
        .def("arrays", &PyTree::arrays, nb::arg("names"), nb::arg("start"), nb::arg("stop"), nb::arg("threads") = 0);
    nb::class_<PyTreeWriter>(m, "TreeWriter")
        .def("extend", &PyTreeWriter::extend, nb::arg("n"), nb::arg("data"))
        .def("finish", &PyTreeWriter::finish)
        .def_prop_ro("entries", &PyTreeWriter::entries);
    nb::class_<PyFileWriter>(m, "FileWriter")
        .def(nb::init<const std::string &, const std::string &, int>(), nb::arg("path"), nb::arg("compression"),
             nb::arg("level"))
        .def("tree", &PyFileWriter::tree, nb::arg("path"), nb::arg("title"), nb::arg("specs"), nb::arg("threads") = 0)
        .def("put_hist", &PyFileWriter::put_hist, nb::arg("path"), nb::arg("title"), nb::arg("axes"), nb::arg("values"),
             nb::arg("sumw2").none(), nb::arg("entries").none(), nb::arg("thn"))
        .def("mkdir", &PyFileWriter::mkdir, nb::arg("path"))
        .def("close", &PyFileWriter::close)
        .def_prop_ro("closed", &PyFileWriter::closed);
    m.def("strings", &strings, nb::arg("offsets"), nb::arg("chars"));
    m.def("serialize_hist", &serialize, nb::arg("origin"), nb::arg("name"), nb::arg("title"), nb::arg("axes"),
          nb::arg("values"), nb::arg("sumw2").none(), nb::arg("entries").none(), nb::arg("thn"));
}
