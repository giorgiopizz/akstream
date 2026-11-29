// akstream._core.rows: the variation engine's row bookkeeping (akstream/rows.py) in C++.
//
// Row sets are int64 root row ids, sorted and without duplicates. Membership, differences, positions and unions are
// one linear merge over sorted inputs (a binary search per element when one side is much shorter, or when an input is
// not sorted): the results are exactly those of the numpy formulations in rows.py (searchsorted, sort + unique,
// boolean scatter) for any input those accept. The comparisons with nominal (which rows of a varied column differ)
// read flat contents and jagged lists in place, NaN equal to NaN, with no temporaries.
#include "common.h"

#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using i64 = std::int64_t;

namespace {

using akstream::Ids;
using Any1d = nb::ndarray<nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Out = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

// a new numpy array of n elements (owned by a capsule)
template <typename T>
Out<T> new_array(size_t n, T **data) {
    T *p = new T[n ? n : 1];
    *data = p;
    nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<T *>(q); });
    return Out<T>(p, {n}, owner);
}

bool is_sorted(const i64 *a, size_t n) {
    for (size_t i = 1; i < n; ++i)
        if (a[i] < a[i - 1]) return false;
    return true;
}

// a linear merge costs n + m steps, n binary searches about n log2(m)
bool merge_is_cheaper(size_t n, size_t m) {
    size_t lg = 1;
    while ((size_t(1) << lg) < m + 1 && lg < 63) ++lg;
    return n + m < n * lg;
}

// flags[i] = a[i] is in b (b sorted, as np.searchsorted needs)
void member_into(const i64 *a, size_t na, const i64 *b, size_t nb_, bool *flags) {
    if (nb_ == 0) {
        std::fill(flags, flags + na, false);
        return;
    }
    if (merge_is_cheaper(na, nb_) && is_sorted(a, na)) {
        size_t j = 0;
        for (size_t i = 0; i < na; ++i) {
            while (j < nb_ && b[j] < a[i]) ++j;
            flags[i] = j < nb_ && b[j] == a[i];
        }
    } else {
        for (size_t i = 0; i < na; ++i) flags[i] = std::binary_search(b, b + nb_, a[i]);
    }
}

// rows.member(a, b)
Out<bool> member(Ids a, Ids b) {
    bool *out;
    auto r = new_array<bool>(a.shape(0), &out);
    {
        nb::gil_scoped_release release;
        member_into(a.data(), a.shape(0), b.data(), b.shape(0), out);
    }
    return r;
}

// a[member(a, b) == keep], in a's order
Out<i64> select(Ids a, Ids b, bool keep) {
    const size_t na = a.shape(0);
    std::unique_ptr<bool[]> flags(new bool[na ? na : 1]);
    size_t count = 0;
    {
        nb::gil_scoped_release release;
        member_into(a.data(), na, b.data(), b.shape(0), flags.get());
        for (size_t i = 0; i < na; ++i) count += flags[i] == keep;
    }
    i64 *out;
    auto r = new_array<i64>(count, &out);
    {
        nb::gil_scoped_release release;
        const i64 *pa = a.data();
        for (size_t i = 0, k = 0; i < na; ++i)
            if (flags[i] == keep) out[k++] = pa[i];
    }
    return r;
}

Out<i64> difference(Ids a, Ids b) { return select(a, b, false); }
Out<i64> intersect(Ids a, Ids b) { return select(a, b, true); }

// np.searchsorted(universe, ids) (side "left")
Out<i64> positions(Ids ids, Ids universe) {
    const size_t n = ids.shape(0), m = universe.shape(0);
    i64 *out;
    auto r = new_array<i64>(n, &out);
    {
        nb::gil_scoped_release release;
        const i64 *a = ids.data(), *u = universe.data();
        if (merge_is_cheaper(n, m) && is_sorted(a, n)) {
            size_t j = 0;
            for (size_t i = 0; i < n; ++i) {
                while (j < m && u[j] < a[i]) ++j;
                out[i] = static_cast<i64>(j);
            }
        } else {
            for (size_t i = 0; i < n; ++i) out[i] = std::lower_bound(u, u + m, a[i]) - u;
        }
    }
    return r;
}

// the sorted union without duplicates of row sets (ids >= 0); None when an input is unsorted and sparse (rows.py's
// sort path handles it)
nb::object union_(const std::vector<Ids> &sets) {
    size_t total = 0;
    i64 hi = -1;
    bool all_sorted = true;
    for (auto &s : sets) {
        const size_t n = s.shape(0);
        if (!n) continue;
        const i64 *p = s.data();
        total += n;
        const bool sorted = is_sorted(p, n);
        all_sorted &= sorted;
        i64 lo = sorted ? p[0] : *std::min_element(p, p + n), mx = sorted ? p[n - 1] : *std::max_element(p, p + n);
        if (lo < 0) return nb::none();
        hi = std::max(hi, mx);
    }
    const size_t span = static_cast<size_t>(hi + 1);
    if (total * 8 > span) {  // dense: a byte map, as rows.py's boolean scatter
        std::vector<unsigned char> seen(span, 0);
        size_t count = 0;
        {
            nb::gil_scoped_release release;
            for (auto &s : sets) {
                const i64 *p = s.data();
                for (size_t i = 0, n = s.shape(0); i < n; ++i) seen[p[i]] = 1;
            }
            for (size_t i = 0; i < span; ++i) count += seen[i];
        }
        i64 *out;
        auto r = new_array<i64>(count, &out);
        {
            nb::gil_scoped_release release;
            for (size_t i = 0, k = 0; i < span; ++i) {
                out[k] = static_cast<i64>(i);
                k += seen[i];
            }
        }
        return nb::cast(r);
    }
    if (!all_sorted) return nb::none();
    // sparse and sorted: merge pairwise (a balanced tree), dropping duplicates
    std::vector<std::vector<i64>> parts;
    {
        nb::gil_scoped_release release;
        for (auto &s : sets)
            if (s.shape(0)) {
                std::vector<i64> v(s.data(), s.data() + s.shape(0));
                v.erase(std::unique(v.begin(), v.end()), v.end());
                parts.push_back(std::move(v));
            }
        while (parts.size() > 1) {
            std::vector<std::vector<i64>> next;
            for (size_t i = 0; i + 1 < parts.size(); i += 2) {
                const auto &x = parts[i], &y = parts[i + 1];
                std::vector<i64> m;
                m.reserve(x.size() + y.size());
                std::set_union(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(m));
                next.push_back(std::move(m));
            }
            if (parts.size() % 2) next.push_back(std::move(parts.back()));
            parts.swap(next);
        }
    }
    const std::vector<i64> &u = parts.empty() ? std::vector<i64>() : parts[0];
    i64 *out;
    auto r = new_array<i64>(u.size(), &out);
    std::copy(u.begin(), u.end(), out);
    return nb::cast(r);
}

// ---------------------------------------------------------------- comparisons with nominal
template <typename T>
inline bool differ(T x, T y) {
    if constexpr (std::is_floating_point_v<T>) return x != y && !(x != x && y != y);  // NaN == NaN
    else return x != y;
}

// calls f(T{}) for the element type of a numpy dtype code
template <typename F>
bool by_dtype(const nb::dlpack::dtype &dt, F &&f) {
    using C = nb::dlpack::dtype_code;
    const auto code = static_cast<C>(dt.code);
    if (dt.lanes != 1) return false;
    if (code == C::Float && dt.bits == 32) f(float{});
    else if (code == C::Float && dt.bits == 64) f(double{});
    else if (code == C::Int && dt.bits == 8) f(std::int8_t{});
    else if (code == C::Int && dt.bits == 16) f(std::int16_t{});
    else if (code == C::Int && dt.bits == 32) f(std::int32_t{});
    else if (code == C::Int && dt.bits == 64) f(std::int64_t{});
    else if (code == C::UInt && dt.bits == 8) f(std::uint8_t{});
    else if (code == C::UInt && dt.bits == 16) f(std::uint16_t{});
    else if (code == C::UInt && dt.bits == 32) f(std::uint32_t{});
    else if (code == C::UInt && dt.bits == 64) f(std::uint64_t{});
    else if (code == C::Bool && dt.bits == 8) f(bool{});
    else return false;
    return true;
}

// rows.py _numpy_differs for 1-d arrays of the same dtype: a != b, NaN == NaN
Out<bool> values_differ(Any1d a, Any1d b) {
    if (!(a.dtype() == b.dtype()) || a.shape(0) != b.shape(0)) throw std::invalid_argument("values_differ: same dtype and length");
    const size_t n = a.shape(0);
    bool *out;
    auto r = new_array<bool>(n, &out);
    bool ok = by_dtype(a.dtype(), [&](auto t) {
        using T = decltype(t);
        const T *x = static_cast<const T *>(a.data()), *y = static_cast<const T *>(b.data());
        nb::gil_scoped_release release;
        for (size_t i = 0; i < n; ++i) out[i] = differ(x[i], y[i]);
    });
    if (!ok) throw std::invalid_argument("values_differ: unsupported dtype");
    return r;
}

void check_lists(const Ids &s, const Ids &e, size_t content, size_t rows) {
    if (s.shape(0) != rows || e.shape(0) != rows) throw std::invalid_argument("starts / stops of another length");
    const i64 *ps = s.data(), *pe = e.data();
    for (size_t i = 0; i < rows; ++i)
        if (ps[i] < 0 || pe[i] < ps[i] || static_cast<size_t>(pe[i]) > content)
            throw std::invalid_argument("lists outside their contents");
}

// rows of two jagged lists of numbers (starts, stops, contents; contents of one dtype): another number of objects,
// or an object that differs (NaN == NaN)
Out<bool> list_differs(Ids sa, Ids ea, Any1d ca, Ids sb, Ids eb, Any1d cb) {
    if (!(ca.dtype() == cb.dtype())) throw std::invalid_argument("list_differs: contents of different dtypes");
    const size_t rows = sa.shape(0);
    check_lists(sa, ea, ca.shape(0), rows);
    check_lists(sb, eb, cb.shape(0), rows);
    bool *out;
    auto r = new_array<bool>(rows, &out);
    bool ok = by_dtype(ca.dtype(), [&](auto t) {
        using T = decltype(t);
        const T *x = static_cast<const T *>(ca.data()), *y = static_cast<const T *>(cb.data());
        const i64 *pa = sa.data(), *qa = ea.data(), *pb = sb.data(), *qb = eb.data();
        nb::gil_scoped_release release;
        for (size_t i = 0; i < rows; ++i) {
            const i64 n = qa[i] - pa[i];
            bool d = n != qb[i] - pb[i];
            for (i64 j = 0; j < n && !d; ++j) d = differ(x[pa[i] + j], y[pb[i] + j]);
            out[i] = d;
        }
    });
    if (!ok) throw std::invalid_argument("list_differs: unsupported dtype");
    return r;
}

// rows where xa[ma] differs from xb[mb] (jagged numbers x, jagged boolean masks m; equal counts in all four, checked
// here: None otherwise): a mask differs, or an object kept by the mask differs (rows.masked_row_differs)
nb::object masked_list_differs(Ids s0, Ids e0, Any1d xa, Ids s1, Ids e1, Any1d xb, Ids s2, Ids e2, Any1d ma, Ids s3,
                               Ids e3, Any1d mb) {
    using C = nb::dlpack::dtype_code;
    if (!(xa.dtype() == xb.dtype())) return nb::none();
    for (auto *m : {&ma, &mb})
        if (static_cast<C>(m->dtype().code) != C::Bool || m->dtype().bits != 8) return nb::none();
    const size_t rows = s0.shape(0);
    check_lists(s0, e0, xa.shape(0), rows);
    check_lists(s1, e1, xb.shape(0), rows);
    check_lists(s2, e2, ma.shape(0), rows);
    check_lists(s3, e3, mb.shape(0), rows);
    const i64 *a0 = s0.data(), *b0 = e0.data(), *a1 = s1.data(), *b1 = e1.data(), *a2 = s2.data(), *b2 = e2.data(),
              *a3 = s3.data(), *b3 = e3.data();
    for (size_t i = 0; i < rows; ++i) {
        const i64 n = b0[i] - a0[i];
        if (b1[i] - a1[i] != n || b2[i] - a2[i] != n || b3[i] - a3[i] != n) return nb::none();
    }
    bool *out;
    auto r = new_array<bool>(rows, &out);
    const bool *fa = static_cast<const bool *>(ma.data()), *fb = static_cast<const bool *>(mb.data());
    bool ok = by_dtype(xa.dtype(), [&](auto t) {
        using T = decltype(t);
        const T *x = static_cast<const T *>(xa.data()), *y = static_cast<const T *>(xb.data());
        nb::gil_scoped_release release;
        for (size_t i = 0; i < rows; ++i) {
            const i64 n = b0[i] - a0[i];
            bool d = false;
            for (i64 j = 0; j < n && !d; ++j) {
                const bool ka = fa[a2[i] + j], kb = fb[a3[i] + j];
                d = ka != kb || (ka && differ(x[a0[i] + j], y[a1[i] + j]));
            }
            out[i] = d;
        }
    });
    if (!ok) return nb::none();
    return nb::cast(r);
}

}  // namespace

void akstream::init_rows(nb::module_ m) {
    m.doc() = "akstream's row sets and comparisons with nominal (rows.py) in C++";
    m.def("member", &member, nb::arg("a"), nb::arg("b"));
    m.def("difference", &difference, nb::arg("a"), nb::arg("b"));
    m.def("intersect", &intersect, nb::arg("a"), nb::arg("b"));
    m.def("positions", &positions, nb::arg("ids"), nb::arg("universe"));
    m.def("union", &union_, nb::arg("sets"));
    m.def("values_differ", &values_differ, nb::arg("a"), nb::arg("b"));
    m.def("list_differs", &list_differs);
    m.def("masked_list_differs", &masked_list_differs);
}
