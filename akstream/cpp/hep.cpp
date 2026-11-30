// akstream._core.hep: the event loops of akstream.hep in C++.
//
// Every kernel works on the flat contents of jagged arrays and their int64 offsets (starting at 0). The arithmetic
// follows the numpy formulations operation by operation (no fused multiply-add: built with -ffp-contract=off), with the
// C math library's cos / sin / sinh / asinh / atan2 / hypot: the results are bit-identical to the equivalent numpy code
// wherever numpy uses that library too (any CPU without AVX-512), and to the RDataFrame code everywhere.
//
// Bindings: nanobind. The argument conversions are those of the former pybind11 module (array_t<T, c_style | forcecast>,
// py::array and its bool caster, None handed to the casters), so that every call resolves and converts as before (see
// the casters below); results are numpy arrays allocated by numpy.empty, as pybind11's array_t.
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using i64 = std::int64_t;

// ---------------------------------------------------------------- argument and result types
namespace hep {

// an attribute of numpy (numpy.ndarray, numpy.asarray, ...), looked up once and kept for the life of the process
inline PyObject *numpy_attr(PyObject *&slot, const char *name) {
    if (!slot) slot = nb::object(nb::module_::import_("numpy").attr(name)).release().ptr();
    return slot;
}

#define AKSTREAM_NUMPY(fn, name)              \
    inline nb::handle fn() {                  \
        static PyObject *slot = nullptr;      \
        return numpy_attr(slot, name);        \
    }
AKSTREAM_NUMPY(np_ndarray, "ndarray")
AKSTREAM_NUMPY(np_asarray, "asarray")
AKSTREAM_NUMPY(np_ascontiguousarray, "ascontiguousarray")
AKSTREAM_NUMPY(np_empty, "empty")
#undef AKSTREAM_NUMPY

// isinstance(o, numpy.ndarray), for the type checks of the casters
inline bool is_ndarray(PyObject *o) noexcept {
    try {
        return PyObject_TypeCheck(o, reinterpret_cast<PyTypeObject *>(np_ndarray().ptr()));
    } catch (...) {
        PyErr_Clear();
        return false;
    }
}

template <typename T> constexpr const char *np_name();
template <> constexpr const char *np_name<bool>() { return "bool"; }
template <> constexpr const char *np_name<float>() { return "float32"; }
template <> constexpr const char *np_name<double>() { return "float64"; }
template <> constexpr const char *np_name<std::int8_t>() { return "int8"; }
template <> constexpr const char *np_name<std::uint8_t>() { return "uint8"; }
template <> constexpr const char *np_name<std::int16_t>() { return "int16"; }
template <> constexpr const char *np_name<std::uint16_t>() { return "uint16"; }
template <> constexpr const char *np_name<std::int32_t>() { return "int32"; }
template <> constexpr const char *np_name<std::uint32_t>() { return "uint32"; }
template <> constexpr const char *np_name<i64>() { return "int64"; }
template <> constexpr const char *np_name<std::uint64_t>() { return "uint64"; }

// pybind11's py::array_t<T, c_style | forcecast>: a C-contiguous array of T, any number of dimensions. Without implicit
// conversions (the first pass over overloads) only a numpy array of that dtype, already C-contiguous, is accepted; with
// them, anything numpy.asarray(x, T, order="C") accepts (another dtype, a non-contiguous array, a list, a scalar).
template <typename T>
struct carray {
    using A = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
    A a;
    i64 size() const { return static_cast<i64>(a.size()); }
    const T *data() const { return a.data(); }
    // pybind11's unchecked<1>(): 1-d arrays only
    const T *data1d() const {
        if (a.ndim() != 1)
            throw std::domain_error("array has incorrect number of dimensions: " + std::to_string(a.ndim()) +
                                    "; expected 1");
        return a.data();
    }
};

// pybind11's py::array: any numpy array (no conversion of other objects)
struct anyarray {
    nb::object a;
};

// pybind11's bool caster: True / False, numpy.bool_; with conversions anything with __bool__ (0 / 1) and None
struct pybool {
    bool v = false;
    operator bool() const { return v; }
};

}  // namespace hep

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

template <typename T>
struct type_caster<hep::carray<T>> {
    using A = typename hep::carray<T>::A;
    NB_TYPE_CASTER(hep::carray<T>, make_caster<A>::Name)

    bool from_python(handle src, uint8_t flags, cleanup_list *cleanup) noexcept {
        const uint8_t exact = flags & ~(uint8_t) cast_flags::convert;
        make_caster<A> c;
        if (hep::is_ndarray(src.ptr()) && c.from_python(src, exact, cleanup)) {
            value.a = c.value;
            return true;
        }
        if (!(flags & (uint8_t) cast_flags::convert)) return false;
        try {
            object conv = hep::np_asarray()(src, hep::np_name<T>(), "C");
            if (c.from_python(conv, exact, cleanup)) {
                value.a = c.value;  // the ndarray holds a reference to conv
                return true;
            }
        } catch (...) {
        }
        PyErr_Clear();
        return false;
    }
};

template <>
struct type_caster<hep::anyarray> {
    NB_TYPE_CASTER(hep::anyarray, const_name("numpy.ndarray"))

    bool from_python(handle src, uint8_t, cleanup_list *) noexcept {
        if (!hep::is_ndarray(src.ptr())) return false;
        value.a = borrow(src);
        return true;
    }
};

template <>
struct type_caster<hep::pybool> {
    NB_TYPE_CASTER(hep::pybool, const_name("bool"))

    bool from_python(handle src, uint8_t flags, cleanup_list *) noexcept {
        PyObject *o = src.ptr();
        if (!o) return false;
        if (o == Py_True) {
            value.v = true;
            return true;
        }
        if (o == Py_False) {
            value.v = false;
            return true;
        }
        const char *tn = Py_TYPE(o)->tp_name;
        const bool np_bool = std::strcmp("numpy.bool", tn) == 0 || std::strcmp("numpy.bool_", tn) == 0;
        if ((flags & (uint8_t) cast_flags::convert) || np_bool) {
            Py_ssize_t res = -1;
            if (o == Py_None) {
                res = 0;
            } else if (PyNumberMethods *nm = Py_TYPE(o)->tp_as_number) {
                if (nm->nb_bool) res = (*nm->nb_bool)(o);
            }
            if (res == 0 || res == 1) {
                value.v = res != 0;
                return true;
            }
            PyErr_Clear();
        }
        return false;
    }
};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

using hep::carray;
using hep::pybool;

namespace {

// results are numpy arrays made by numpy.empty (as pybind11's array_t: arrays that own their data), written through
// their buffer
template <typename T>
using Out = nb::object;

// numpy.dtype(T), looked up once
template <typename T>
nb::handle np_dtype() {
    static PyObject *slot = nullptr;
    if (!slot) slot = nb::object(nb::module_::import_("numpy").attr("dtype")(hep::np_name<T>())).release().ptr();
    return slot;
}

// the address of a numpy array's data: the buffer protocol (no format string asked for), or __array_interface__ for
// the dtypes the buffer protocol does not export
char *data_address(const nb::object &a, bool writable) {
    Py_buffer view;
    if (PyObject_GetBuffer(a.ptr(), &view, writable ? PyBUF_WRITABLE : PyBUF_SIMPLE) == 0) {
        char *p = static_cast<char *>(view.buf);
        PyBuffer_Release(&view);
        return p;
    }
    PyErr_Clear();
    nb::object d = a.attr("__array_interface__")["data"];
    return reinterpret_cast<char *>(nb::cast<std::uintptr_t>(nb::object(d[0])));
}

// a new numpy array of n elements (uninitialised, as numpy.empty)
template <typename T>
nb::object new_array(i64 n, T **data) {
    if (n < 0) throw nb::value_error("negative dimensions are not allowed");
    nb::object a = hep::np_empty()(n, np_dtype<T>());
    *data = reinterpret_cast<T *>(data_address(a, true));
    return a;
}

// the same with the shape of a (any number of dimensions)
template <typename T, typename A>
nb::object new_array_like(const A &a, T **data) {
    const size_t nd = a.ndim();
    nb::object shape = nb::steal(PyTuple_New(static_cast<Py_ssize_t>(nd)));
    for (size_t i = 0; i < nd; ++i)
        PyTuple_SET_ITEM(shape.ptr(), i, PyLong_FromSize_t(a.shape(i)));
    nb::object out = hep::np_empty()(shape, np_dtype<T>());
    *data = reinterpret_cast<T *>(data_address(out, true));
    return out;
}

}  // namespace

// sum per event, in object order, accumulated in the values' own type (as awkward's sum)
template <typename T>
Out<T> segment_sum(carray<i64> offsets, carray<T> values) {
    const i64 n = offsets.size() - 1;
    const i64 *o = offsets.data1d();
    const T *v = values.data1d();
    T *r;
    auto out = new_array<T>(n, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) {
            T s = T(0);
            for (i64 j = o[i]; j < o[i + 1]; ++j) s += v[j];
            r[i] = s;
        }
    }
    return out;
}

// objects with keep true, ordered by key (stable insertion; descending or ascending): new offsets and the order (indices
// into the flat arrays)
template <typename K>
nb::tuple select_sort(carray<i64> offsets, carray<K> key, carray<bool> keep, pybool descending) {
    const i64 n = offsets.size() - 1;
    const i64 *o = offsets.data1d();
    const K *k = key.data1d();
    const bool *m = keep.data1d();
    i64 *no;
    auto new_offsets = new_array<i64>(n + 1, &no);
    std::unique_ptr<i64[]> order_full(new i64[key.size() ? key.size() : 1]);
    i64 *ord = order_full.get();
    i64 pos = 0;
    const bool desc = descending;
    {
        nb::gil_scoped_release release;
        no[0] = 0;
        for (i64 i = 0; i < n; ++i) {
            const i64 start = pos;
            for (i64 j = o[i]; j < o[i + 1]; ++j) {
                if (!m[j]) continue;
                i64 q = pos;
                if (desc) {
                    while (q > start && k[ord[q - 1]] < k[j]) { ord[q] = ord[q - 1]; --q; }
                } else {
                    while (q > start && k[ord[q - 1]] > k[j]) { ord[q] = ord[q - 1]; --q; }
                }
                ord[q] = j;
                ++pos;
            }
            no[i + 1] = pos;
        }
    }
    i64 *po;
    auto order = new_array<i64>(pos, &po);
    std::copy(ord, ord + pos, po);
    return nb::make_tuple(new_offsets, order);
}

// per event the pair (a < b) with the largest float32 invariant mass among those with mass > min_mass,
// |delta eta| > min_deta, max(pt) > min_lead_pt (first pair on ties); 4-vector components precomputed in double;
// genvector: the mass as ROOT's PtEtaPhiMVector sum (E from pt cosh eta, PxPyPzE4D::M2)
nb::tuple max_mass_pair(carray<i64> offsets, carray<double> px, carray<double> py_, carray<double> pz, carray<double> e,
                        carray<double> eta, carray<double> pt, float min_mass, float min_deta, double min_lead_pt,
                        pybool leading_only_, pybool genvector_) {
    const bool leading_only = leading_only_, genvector = genvector_;
    const i64 n = offsets.size() - 1;
    const i64 *o = offsets.data1d();
    const double *X = px.data1d(), *Y = py_.data1d(), *Z = pz.data1d(), *E = e.data1d();
    const double *H = eta.data1d(), *P = pt.data1d();
    bool *f;
    i64 *a1, *a2;
    float *M, *D;
    auto found = new_array<bool>(n, &f);
    auto i1 = new_array<i64>(n, &a1);
    auto i2 = new_array<i64>(n, &a2);
    auto mjj = new_array<float>(n, &M);
    auto detajj = new_array<float>(n, &D);
    {
        nb::gil_scoped_release release;
        for (i64 ev = 0; ev < n; ++ev) {
            const i64 a0 = o[ev], nj = o[ev + 1] - o[ev];
            float best = -1.0f, best_de = 0.0f;
            i64 b1 = -1, b2 = -1;
            for (i64 a = 0; a < nj; ++a) {
                for (i64 b = a + 1; b < nj; ++b) {
                    if (leading_only && !(a == 0 && b == 1)) continue;
                    const i64 ia = a0 + a, ib = a0 + b;
                    // sum(v for v in vectors) = (0 + v1) + v2, then m^2 = E^2 - (px^2 + py^2 + pz^2)
                    const double sx = (0.0 + X[ia]) + X[ib];
                    const double sy = (0.0 + Y[ia]) + Y[ib];
                    const double sz = (0.0 + Z[ia]) + Z[ib];
                    const double se = (0.0 + E[ia]) + E[ib];
                    // ROOT GenVector (PxPyPzE4D::M2): t^2 - x^2 - y^2 - z^2; numpy formula: E^2 - (px^2 + py^2 + pz^2)
                    const double m2 = genvector ? ((se * se - sx * sx) - sy * sy) - sz * sz
                                                : se * se - ((sx * sx + sy * sy) + sz * sz);
                    const double m = m2 >= 0 ? std::sqrt(std::fabs(m2)) : -std::sqrt(std::fabs(m2));
                    const float m32 = static_cast<float>(m);
                    const float de32 = static_cast<float>(std::fabs(H[ia] - H[ib]));
                    const double lead = P[ia] >= P[ib] ? P[ia] : P[ib];
                    const float cand = (m32 > min_mass && de32 > min_deta && lead > min_lead_pt) ? m32 : -1.0f;
                    if (cand > best) {  // first maximum wins (ak.argmax)
                        best = cand;
                        b1 = a;
                        b2 = b;
                        best_de = de32;
                    }
                }
            }
            if (best > 0) {
                f[ev] = true;
                a1[ev] = b1;
                a2[ev] = b2;
                M[ev] = best;
                D[ev] = best_de;
            } else {
                f[ev] = false;
                a1[ev] = -1;
                a2[ev] = -1;
                M[ev] = 0.0f;
                D[ev] = 0.0f;
            }
        }
    }
    return nb::make_tuple(found, i1, i2, mjj, detajj);
}

// ---------------------------------------------------------------- matching, ancestry, pairs
// phi2 - phi1 wrapped to (-pi, pi], as hep.delta_phi
inline double wrapped_dphi(double phi1, double phi2) {
    double d = phi2 - phi1;
    if (d > M_PI) d = d - 2.0 * M_PI;
    if (d <= -M_PI) d = d + 2.0 * M_PI;
    return d;
}

// for every object a of A, the object b of B (same event, mask_b true) with the smallest
// dR^2 = (eta_a - eta_b)^2 + dphi^2 below max_dr2 (the first on ties); unique: one-to-one, the pairs taken in increasing
// dR^2 (ties: A order, then B order), each object used once. Returns (local index in B or -1, dR^2 or -1), flat over A.
nb::tuple match_dr(carray<i64> offsets_a, carray<double> eta_a, carray<double> phi_a, carray<i64> offsets_b,
                   carray<double> eta_b, carray<double> phi_b, carray<bool> mask_b, double max_dr2, pybool unique_) {
    const bool unique = unique_;
    const i64 n = offsets_a.size() - 1;
    const i64 *oa = offsets_a.data1d(), *ob = offsets_b.data1d();
    const double *EA = eta_a.data1d(), *PA = phi_a.data1d(), *EB = eta_b.data1d(), *PB = phi_b.data1d();
    const bool *MB = mask_b.data1d();
    i64 *I;
    double *R;
    auto index = new_array<i64>(eta_a.size(), &I);
    auto dr2 = new_array<double>(eta_a.size(), &R);
    {
        nb::gil_scoped_release release;
        std::vector<std::tuple<double, i64, i64>> pairs;
        std::vector<char> used_a, used_b;
        for (i64 ev = 0; ev < n; ++ev) {
            const i64 a0 = oa[ev], na = oa[ev + 1] - oa[ev], b0 = ob[ev], nb_ = ob[ev + 1] - ob[ev];
            for (i64 a = 0; a < na; ++a) {
                I[a0 + a] = -1;
                R[a0 + a] = -1.0;
            }
            if (!unique) {
                for (i64 a = 0; a < na; ++a) {
                    double best = max_dr2;
                    i64 bi = -1;
                    for (i64 b = 0; b < nb_; ++b) {
                        if (!MB[b0 + b]) continue;
                        const double de = EA[a0 + a] - EB[b0 + b];
                        const double dp = wrapped_dphi(PB[b0 + b], PA[a0 + a]);
                        const double d2 = de * de + dp * dp;
                        if (d2 < best) {
                            best = d2;
                            bi = b;
                        }
                    }
                    if (bi >= 0) {
                        I[a0 + a] = bi;
                        R[a0 + a] = best;
                    }
                }
                continue;
            }
            pairs.clear();
            for (i64 a = 0; a < na; ++a)
                for (i64 b = 0; b < nb_; ++b) {
                    if (!MB[b0 + b]) continue;
                    const double de = EA[a0 + a] - EB[b0 + b];
                    const double dp = wrapped_dphi(PB[b0 + b], PA[a0 + a]);
                    const double d2 = de * de + dp * dp;
                    if (d2 < max_dr2) pairs.emplace_back(d2, a, b);
                }
            std::stable_sort(pairs.begin(), pairs.end(),
                             [](const auto &x, const auto &y) { return std::get<0>(x) < std::get<0>(y); });
            used_a.assign(na, 0);
            used_b.assign(nb_, 0);
            for (const auto &[d2, a, b] : pairs) {
                if (used_a[a] || used_b[b]) continue;
                used_a[a] = used_b[b] = 1;
                I[a0 + a] = b;
                R[a0 + a] = d2;
            }
        }
    }
    return nb::make_tuple(index, dr2);
}

// for every particle, the local index of its nearest ancestor (following mother indices) whose pdgId (|pdgId| with
// use_abs) is one of `targets`, or -1; the particle itself is not its own ancestor; a mother index outside the event
// (or a loop) ends the search
Out<i64> ancestor(carray<i64> offsets, carray<i64> pdg, carray<i64> mother, carray<i64> targets, pybool use_abs_) {
    const bool use_abs = use_abs_;
    const i64 n = offsets.size() - 1;
    const i64 *o = offsets.data1d();
    const i64 *P = pdg.data1d(), *M = mother.data1d(), *T = targets.data1d();
    const i64 nt = targets.size();
    i64 *A;
    auto out = new_array<i64>(pdg.size(), &A);
    {
        nb::gil_scoped_release release;
        for (i64 ev = 0; ev < n; ++ev) {
            const i64 p0 = o[ev], np_ = o[ev + 1] - o[ev];
            for (i64 j = 0; j < np_; ++j) {
                i64 found = -1, m = M[p0 + j], steps = 0;
                while (m >= 0 && m < np_ && steps++ < np_) {
                    const i64 id = use_abs ? std::llabs(P[p0 + m]) : P[p0 + m];
                    bool hit = false;
                    for (i64 t = 0; t < nt; ++t)
                        if (T[t] == id) hit = true;
                    if (hit) {
                        found = m;
                        break;
                    }
                    m = M[p0 + m];
                }
                A[p0 + j] = found;
            }
        }
    }
    return out;
}

// per event the pair (a < b) whose invariant mass is closest to target (the first on ties), among the pairs with
// opposite charges (opposite_charge) and equal flavour (same_flavour); the mass as in max_mass_pair, in double.
// Returns (found, i1, i2, mass (0 if not found)).
nb::tuple best_pair(carray<i64> offsets, carray<double> px, carray<double> py_, carray<double> pz, carray<double> e,
                    carray<i64> charge, carray<i64> flavour, double target, pybool opposite_charge_,
                    pybool same_flavour_, pybool genvector_) {
    const bool opposite_charge = opposite_charge_, same_flavour = same_flavour_, genvector = genvector_;
    const i64 n = offsets.size() - 1;
    const i64 *o = offsets.data1d();
    const double *X = px.data1d(), *Y = py_.data1d(), *Z = pz.data1d(), *E = e.data1d();
    const i64 *Q = charge.data1d(), *F = flavour.data1d();
    bool *f;
    i64 *a1, *a2;
    double *M;
    auto found = new_array<bool>(n, &f);
    auto i1 = new_array<i64>(n, &a1);
    auto i2 = new_array<i64>(n, &a2);
    auto mass = new_array<double>(n, &M);
    {
        nb::gil_scoped_release release;
        for (i64 ev = 0; ev < n; ++ev) {
            const i64 a0 = o[ev], nl = o[ev + 1] - o[ev];
            double best = INFINITY, best_m = 0.0;
            i64 b1 = -1, b2 = -1;
            for (i64 a = 0; a < nl; ++a)
                for (i64 b = a + 1; b < nl; ++b) {
                    const i64 ia = a0 + a, ib = a0 + b;
                    if (opposite_charge && !(Q[ia] * Q[ib] < 0)) continue;
                    if (same_flavour && F[ia] != F[ib]) continue;
                    const double sx = (0.0 + X[ia]) + X[ib];
                    const double sy = (0.0 + Y[ia]) + Y[ib];
                    const double sz = (0.0 + Z[ia]) + Z[ib];
                    const double se = (0.0 + E[ia]) + E[ib];
                    const double m2 = genvector ? ((se * se - sx * sx) - sy * sy) - sz * sz
                                                : se * se - ((sx * sx + sy * sy) + sz * sz);
                    const double m = m2 >= 0 ? std::sqrt(std::fabs(m2)) : -std::sqrt(std::fabs(m2));
                    const double d = std::fabs(m - target);
                    if (d < best) {
                        best = d;
                        best_m = m;
                        b1 = a;
                        b2 = b;
                    }
                }
            f[ev] = b1 >= 0;
            a1[ev] = b1;
            a2[ev] = b2;
            M[ev] = b1 >= 0 ? best_m : 0.0;
        }
    }
    return nb::make_tuple(found, i1, i2, mass);
}

// ---------------------------------------------------------------- 4-vectors (double precision, libm functions)
// The formulas of the numpy 4-vector code they replace, operation by operation: on a machine where numpy evaluates
// cos / sin / sinh / asinh / atan2 / hypot with the C math library (no AVX-512 SVML), the results are bit-identical.

// (pt, eta, phi, mass) -> (px, py, pz, E) with E = sqrt(px^2 + py^2 + pz^2 + m^2)
nb::tuple p4_cartesian(carray<double> pt, carray<double> eta, carray<double> phi, carray<double> mass) {
    const i64 n = pt.size();
    const double *P = pt.data1d(), *H = eta.data1d(), *F = phi.data1d(), *M = mass.data1d();
    double *X, *Y, *Z, *E;
    auto px = new_array<double>(n, &X);
    auto py_ = new_array<double>(n, &Y);
    auto pz = new_array<double>(n, &Z);
    auto e = new_array<double>(n, &E);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) {
            const double x = P[i] * std::cos(F[i]), y = P[i] * std::sin(F[i]), z = P[i] * std::sinh(H[i]);
            X[i] = x;
            Y[i] = y;
            Z[i] = z;
            E[i] = std::sqrt(((x * x + y * y) + z * z) + M[i] * M[i]);
        }
    }
    return nb::make_tuple(px, py_, pz, e);
}

// the C math library, elementwise (any shape): numpy's own SIMD versions (on AVX-512 CPUs) round differently from it,
// and the RDataFrame code these formulas reproduce calls it
template <double (*F)(double)>
nb::object libm1(carray<double> x) {
    double *r;
    auto out = new_array_like<double>(x.a, &r);
    const double *a = x.data();
    const i64 n = x.size();
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) r[i] = F(a[i]);
    }
    return out;
}

template <double (*F)(double, double)>
nb::object libm2(carray<double> x, carray<double> y) {
    if (x.size() != y.size()) throw std::invalid_argument("arrays of different sizes");
    double *r;
    auto out = new_array_like<double>(x.a, &r);
    const double *a = x.data(), *b = y.data();
    const i64 n = x.size();
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) r[i] = F(a[i], b[i]);
    }
    return out;
}

namespace {
double cos_(double x) { return std::cos(x); }
double sin_(double x) { return std::sin(x); }
double sinh_(double x) { return std::sinh(x); }
double cosh_(double x) { return std::cosh(x); }
double log_(double x) { return std::log(x); }
double atan2_(double y, double x) { return std::atan2(y, x); }
double hypot_(double x, double y) { return std::hypot(x, y); }
double exp_(double x) { return std::exp(x); }
double pow_(double x, double y) { return std::pow(x, y); }
}  // namespace

// m = sqrt(|E^2 - p^2|) with the sign of E^2 - p^2 (ROOT's convention for space-like vectors)
Out<double> p4_mass(carray<double> px, carray<double> py_, carray<double> pz, carray<double> e) {
    const i64 n = px.size();
    const double *X = px.data1d(), *Y = py_.data1d(), *Z = pz.data1d(), *E = e.data1d();
    double *r;
    auto out = new_array<double>(n, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) {
            const double m2 = E[i] * E[i] - ((X[i] * X[i] + Y[i] * Y[i]) + Z[i] * Z[i]);
            r[i] = m2 >= 0 ? std::sqrt(std::fabs(m2)) : -std::sqrt(std::fabs(m2));
        }
    }
    return out;
}

// pt = hypot(px, py), eta = asinh(pz / pt) (0 when pt = 0), phi = atan2(py, px); each only when asked for
nb::tuple p4_angles(carray<double> px, carray<double> py_, carray<double> pz, pybool want_eta_, pybool want_phi_) {
    const bool want_eta = want_eta_, want_phi = want_phi_;
    const i64 n = px.size();
    const double *X = px.data1d(), *Y = py_.data1d(), *Z = pz.data1d();
    double *T, *H, *F;
    auto pt = new_array<double>(n, &T);
    auto eta = new_array<double>(want_eta ? n : 0, &H);
    auto phi = new_array<double>(want_phi ? n : 0, &F);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) {
            const double t = std::hypot(X[i], Y[i]);
            T[i] = t;
            if (want_eta) H[i] = std::asinh(t > 0 ? Z[i] / t : 0.0);
            if (want_phi) F[i] = std::atan2(Y[i], X[i]);
        }
    }
    return nb::make_tuple(pt, eta, phi);
}

namespace {
// VectorUtil::boost of (x, y, z, t) by the velocity (bx, by, bz)
inline void boost(double v0, double v1, double v2, double v3, double bx, double by, double bz, double *out) {
    const double b2 = (bx * bx + by * by) + bz * bz;
    const double gamma = 1.0 / std::sqrt(1.0 - b2);
    const double bp = (bx * v0 + by * v1) + bz * v2;
    const double gamma2 = b2 > 0 ? (gamma - 1.0) / b2 : 0.0;
    out[0] = (v0 + (gamma2 * bp) * bx) + (gamma * bx) * v3;
    out[1] = (v1 + (gamma2 * bp) * by) + (gamma * by) * v3;
    out[2] = (v2 + (gamma2 * bp) * bz) + (gamma * bz) * v3;
    out[3] = gamma * (v3 + bp);
}

inline void unit(double x, double y, double z, double *out) {
    const double n = std::sqrt((x * x + y * y) + z * z);
    out[0] = n > 0 ? x / n : x;
    out[1] = n > 0 ? y / n : y;
    out[2] = n > 0 ? z / n : z;
}

inline void cross(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline double dot(const double *a, const double *b) { return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]; }
}  // namespace

// Collins-Soper angles (phi_CS, cos theta_CS) of the pair (l1, l2); the positive lepton is l1 where positive1 > 0
nb::tuple collins_soper(carray<double> px1, carray<double> py1, carray<double> pz1, carray<double> e1,
                        carray<double> px2, carray<double> py2, carray<double> pz2, carray<double> e2,
                        carray<double> positive1) {
    const i64 n = px1.size();
    const double *X1 = px1.data1d(), *Y1 = py1.data1d(), *Z1 = pz1.data1d(), *E1 = e1.data1d();
    const double *X2 = px2.data1d(), *Y2 = py2.data1d(), *Z2 = pz2.data1d(), *E2 = e2.data1d();
    const double *Q = positive1.data1d();
    double *F, *C;
    auto phi = new_array<double>(n, &F);
    auto cos_theta = new_array<double>(n, &C);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) {
            const double sx = (0.0 + X1[i]) + X2[i], sy = (0.0 + Y1[i]) + Y2[i], sz = (0.0 + Z1[i]) + Z2[i];
            const double se = (0.0 + E1[i]) + E2[i];
            const double bx = -sx / se, by = -sy / se, bz = -sz / se;
            double b1[4], b2[4], beam1[4], beam2[4], u1[3], u2[3], z[3], y[3], x[3], c[3], pos[3], upos[3];
            boost(X1[i], Y1[i], Z1[i], E1[i], bx, by, bz, b1);
            boost(X2[i], Y2[i], Z2[i], E2[i], bx, by, bz, b2);
            boost(0.0, 0.0, 1.0, 1.0, bx, by, bz, beam1);
            boost(0.0, 0.0, -1.0, 1.0, bx, by, bz, beam2);
            unit(beam1[0], beam1[1], beam1[2], u1);
            unit(beam2[0], beam2[1], beam2[2], u2);
            unit(u1[0] - u2[0], u1[1] - u2[1], u1[2] - u2[2], z);
            cross(u1, u2, c);
            unit(c[0], c[1], c[2], y);
            cross(y, z, c);
            unit(c[0], c[1], c[2], x);
            const double *src = Q[i] > 0 ? b1 : b2;
            pos[0] = src[0];
            pos[1] = src[1];
            pos[2] = src[2];
            F[i] = std::atan2(dot(pos, y), dot(pos, x));
            unit(pos[0], pos[1], pos[2], upos);
            C[i] = dot(upos, z);
        }
    }
    return nb::make_tuple(phi, cos_theta);
}

// ---------------------------------------------------------------- jagged layout (akstream.jagged)
// Row operations on (offsets, flat contents) of any dtype: elements are copied by size (1, 2, 4 or 8 bytes), so the
// results are bit for bit those of the numpy gathers they replace, in one pass without index temporaries.
namespace {

// a 1-d C-contiguous numpy array of any dtype, with its data pointer, length and element size read while holding the GIL
struct Flat {
    nb::object a;
    char *ptr = nullptr;
    i64 n = 0;
    i64 itemsize = 0;
};

Flat describe(nb::object a, bool writable) {
    Flat f;
    f.n = nb::cast<i64>(a.attr("shape")[0]);
    f.itemsize = nb::cast<i64>(a.attr("itemsize"));
    f.ptr = data_address(a, writable);
    f.a = std::move(a);
    return f;
}

// pybind11's py::array::ensure(a, c_style) of a 1-d array: a itself when C-contiguous (read through the buffer
// protocol, no format string asked for), else numpy.ascontiguousarray(a)
Flat flat1d(const hep::anyarray &x) {
    Py_buffer view;
    if (PyObject_GetBuffer(x.a.ptr(), &view, PyBUF_C_CONTIGUOUS) == 0) {
        Flat f;
        const int nd = view.ndim;
        f.n = nd == 1 ? static_cast<i64>(view.shape[0]) : 0;
        f.itemsize = static_cast<i64>(view.itemsize);
        f.ptr = static_cast<char *>(view.buf);
        PyBuffer_Release(&view);
        if (nd != 1) throw nb::value_error("1-d array expected");
        f.a = x.a;
        return f;
    }
    PyErr_Clear();
    if (nb::cast<i64>(x.a.attr("ndim")) != 1) throw nb::value_error("1-d array expected");
    return describe(hep::np_ascontiguousarray()(x.a), false);
}

// a new 1-d array of n elements of a's dtype
Flat empty_like(const Flat &a, i64 n) {
    Flat f;
    f.a = hep::np_empty()(n, a.a.attr("dtype"));
    f.n = n;
    f.itemsize = a.itemsize;
    f.ptr = data_address(f.a, true);
    return f;
}

template <typename F>
void by_size(i64 size, F &&f) {
    switch (size) {
        case 1: f(std::integral_constant<i64, 1>{}); break;
        case 2: f(std::integral_constant<i64, 2>{}); break;
        case 4: f(std::integral_constant<i64, 4>{}); break;
        case 8: f(std::integral_constant<i64, 8>{}); break;
        default: throw nb::type_error("element size not 1, 2, 4 or 8 bytes");
    }
}

// rows (start, count) of src copied one after the other into dst
template <i64 S>
void copy_rows(const char *src, char *dst, const i64 *starts, const i64 *counts, i64 n) {
    for (i64 i = 0; i < n; ++i) {
        const i64 c = counts[i];
        if (c == 1) std::memcpy(dst, src + starts[i] * S, S);
        else if (c > 0) std::memcpy(dst, src + starts[i] * S, c * S);
        dst += c * S;
    }
}

Out<i64> offsets_of(const i64 *counts, i64 n, i64 *&o) {
    auto out = new_array<i64>(n + 1, &o);
    o[0] = 0;
    for (i64 i = 0; i < n; ++i) o[i + 1] = o[i] + counts[i];
    return out;
}
}  // namespace

// rows (starts, counts) of data, contiguous: (offsets, contents)
nb::tuple gather_rows(hep::anyarray data_, carray<i64> starts, carray<i64> counts) {
    const Flat data = flat1d(data_);
    const i64 isz = data.itemsize;
    const i64 n = starts.size(), size = data.n;
    if (counts.size() != n) throw nb::value_error("starts and counts of different lengths");
    const i64 *s = starts.data(), *c = counts.data();
    for (i64 i = 0; i < n; ++i)
        if (c[i] < 0 || s[i] < 0 || s[i] + c[i] > size) throw nb::index_error("row out of the contents");
    i64 *no;
    auto offsets = offsets_of(c, n, no);
    const Flat out = empty_like(data, no[n]);
    const char *src = data.ptr;
    char *dst = out.ptr;
    {
        nb::gil_scoped_release release;
        by_size(isz, [&](auto B) { copy_rows<decltype(B)::value>(src, dst, s, c, n); });
    }
    return nb::make_tuple(offsets, out.a);
}

// rows index (negative from the end, as numpy) of the jagged (offsets, data): (offsets, contents)
nb::tuple take_rows(carray<i64> offsets, hep::anyarray data_, carray<i64> index) {
    const Flat data = flat1d(data_);
    const i64 isz = data.itemsize;
    const i64 rows = offsets.size() - 1, n = index.size();
    const i64 *o = offsets.data(), *ix = index.data();
    std::vector<i64> starts(n), counts(n);
    for (i64 i = 0; i < n; ++i) {
        i64 r = ix[i] < 0 ? ix[i] + rows : ix[i];
        if (r < 0 || r >= rows) throw nb::index_error("row index out of range");
        starts[i] = o[r];
        counts[i] = o[r + 1] - o[r];
    }
    i64 *no;
    auto out_offsets = offsets_of(counts.data(), n, no);
    const Flat out = empty_like(data, no[n]);
    const char *src = data.ptr;
    char *dst = out.ptr;
    {
        nb::gil_scoped_release release;
        by_size(isz,
                [&](auto B) { copy_rows<decltype(B)::value>(src, dst, starts.data(), counts.data(), n); });
    }
    return nb::make_tuple(out_offsets, out.a);
}

// len(from_b) rows: where from_b the next row of (ob, db), else the next row of (oa, da) (same element size):
// (offsets, contents)
nb::tuple combine_rows(carray<i64> oa, hep::anyarray da_, carray<i64> ob, hep::anyarray db_, carray<bool> from_b) {
    const Flat da = flat1d(da_);
    const Flat db = flat1d(db_);
    const i64 isz = da.itemsize;
    if (da.itemsize != db.itemsize) throw nb::value_error("contents of different element sizes");
    const i64 n = from_b.size(), na = oa.size() - 1, nb_ = ob.size() - 1;
    const bool *fb = from_b.data();
    const i64 *pa = oa.data(), *pb = ob.data();
    i64 nfb = 0;
    for (i64 i = 0; i < n; ++i) nfb += fb[i];
    if (nfb != nb_ || n - nfb != na) throw nb::value_error("from_b does not match the numbers of rows of a and b");
    std::vector<i64> counts(n);
    for (i64 i = 0, ia = 0, ib = 0; i < n; ++i) {
        counts[i] = fb[i] ? pb[ib + 1] - pb[ib] : pa[ia + 1] - pa[ia];
        if (fb[i]) ++ib; else ++ia;
    }
    i64 *no;
    auto offsets = offsets_of(counts.data(), n, no);
    const Flat out = empty_like(da, no[n]);
    const char *sa = da.ptr, *sb = db.ptr;
    char *dst = out.ptr;
    {
        nb::gil_scoped_release release;
        by_size(isz, [&](auto B) {
            constexpr i64 S = decltype(B)::value;
            for (i64 i = 0, ia = 0, ib = 0; i < n; ++i) {
                const i64 c = counts[i];
                const char *src = fb[i] ? sb + pb[ib++] * S : sa + pa[ia++] * S;
                if (c > 0) std::memcpy(dst, src, c * S);
                dst += c * S;
            }
        });
    }
    return nb::make_tuple(offsets, out.a);
}

// x[m] for the jagged (offsets, data) and a flat boolean m of the same layout: (offsets, contents)
nb::tuple mask_rows(carray<i64> offsets, hep::anyarray data_, carray<bool> keep) {
    const Flat data = flat1d(data_);
    const i64 isz = data.itemsize;
    const i64 rows = offsets.size() - 1, size = data.n;
    if (keep.size() != size) throw nb::value_error("mask and contents of different lengths");
    const i64 *o = offsets.data();
    const bool *m = keep.data();
    i64 *no;
    auto out_offsets = new_array<i64>(rows + 1, &no);
    {
        nb::gil_scoped_release release;
        no[0] = 0;
        for (i64 i = 0; i < rows; ++i) {
            // a row of up to 8 objects: the popcount of its mask bytes (0 / 1 each), no loop whose length changes
            // from row to row (its exit mispredicts once per row)
            const i64 a = o[i], n = o[i + 1] - a;
            i64 k = 0;
            if (n <= 8 && a + 8 <= size) {
                std::uint64_t w;
                std::memcpy(&w, m + a, 8);
                const std::uint64_t low = n == 8 ? ~std::uint64_t(0) : (std::uint64_t(1) << (8 * n)) - 1;
                k = __builtin_popcountll(w & low);
            } else {
                for (i64 j = a; j < a + n; ++j) k += m[j];
            }
            no[i + 1] = no[i] + k;
        }
    }
    const i64 total = no[rows];
    const Flat out = empty_like(data, total);
    const char *src = data.ptr;
    char *dst = out.ptr;
    {
        nb::gil_scoped_release release;
        by_size(isz, [&](auto B) {
            constexpr i64 S = decltype(B)::value;
            // every element is written, to the next output slot or (past the last kept one) to a scratch slot, and
            // the slot advances by the mask: no branch on the mask values (a random mask mispredicts half of them)
            char scratch[S];
            i64 k = 0;
            for (i64 j = 0; j < size; ++j) {
                std::memcpy(k < total ? dst + k * S : scratch, src + j * S, S);
                k += m[j];
            }
        });
    }
    return nb::make_tuple(out_offsets, out.a);
}

// ---------------------------------------------------------------- awkward functions (akstream.jagged)
// The values that awkward's own kernels compute for one level of lists of numbers; akstream.jagged builds the same
// layouts around them.

// ak.firsts: the flat position of each row's first object, -1 for an empty row (an IndexedOptionArray index)
Out<i64> firsts_index(carray<i64> offsets) {
    const i64 rows = offsets.size() - 1;
    const i64 *o = offsets.data();
    i64 *r;
    auto out = new_array<i64>(rows, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < rows; ++i) r[i] = o[i + 1] > o[i] ? o[i] : -1;
    }
    return out;
}

// ak.local_index(axis=1): 0, 1, ... within each row
Out<i64> local_index(carray<i64> offsets) {
    const i64 rows = offsets.size() - 1, base = rows >= 0 ? offsets.data()[0] : 0;
    const i64 *o = offsets.data();
    i64 *r;
    auto out = new_array<i64>(rows >= 0 ? o[rows] - base : 0, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < rows; ++i)
            for (i64 j = o[i]; j < o[i + 1]; ++j) r[j - base] = j - o[i];
    }
    return out;
}

// ak.argcombinations(n=2, axis=1): the pairs (a, b), a < b, of each row in awkward's order (a outer, b inner):
// (offsets, a, b)
nb::tuple combinations2(carray<i64> offsets) {
    const i64 rows = offsets.size() - 1;
    const i64 *o = offsets.data();
    i64 *no;
    auto out_offsets = new_array<i64>(rows + 1, &no);
    no[0] = 0;
    for (i64 i = 0; i < rows; ++i) {
        const i64 n = o[i + 1] - o[i];
        if (n < 0) throw nb::value_error("decreasing offsets");
        no[i + 1] = no[i] + n * (n - 1) / 2;
    }
    i64 *f, *s;
    auto first = new_array<i64>(no[rows], &f);
    auto second = new_array<i64>(no[rows], &s);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0, k = 0; i < rows; ++i) {
            const i64 n = o[i + 1] - o[i];
            for (i64 a = 0; a < n; ++a)
                for (i64 b = a + 1; b < n; ++b, ++k) {
                    f[k] = a;
                    s[k] = b;
                }
        }
    }
    return nb::make_tuple(out_offsets, first, second);
}

// ak.fill_none(x, value) of an IndexedOptionArray of numbers: content[index] converted to D (a C conversion, as numpy's
// astype), value where index < 0
template <typename S, typename D>
Out<D> fill_index(carray<i64> index, carray<S> content, D value) {
    const i64 n = index.size(), size = content.size();
    const i64 *ix = index.data();
    const S *c = content.data();
    for (i64 i = 0; i < n; ++i)
        if (ix[i] >= size) throw nb::index_error("option index beyond the contents");
    D *r;
    auto out = new_array<D>(n, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < n; ++i) r[i] = ix[i] >= 0 ? static_cast<D>(c[ix[i]]) : value;
    }
    return out;
}

// ak.argmax / ak.argmin(axis=1): each row's position of its extreme as awkward's reduction finds it -- the first
// object, replaced by a later one only when strictly greater (smaller), so a NaN in first place stays and a later NaN
// never wins; -1 for an empty row
template <typename T, bool MAX>
Out<i64> arg_extreme(carray<i64> offsets, carray<T> data) {
    const i64 rows = offsets.size() - 1;
    const i64 *o = offsets.data();
    const T *v = data.data();
    if (rows >= 0 && o[rows] > data.size()) throw nb::value_error("offsets beyond the contents");
    i64 *r;
    auto out = new_array<i64>(rows, &r);
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < rows; ++i) {
            if (o[i + 1] <= o[i]) {
                r[i] = -1;
                continue;
            }
            i64 best = o[i];
            for (i64 j = o[i] + 1; j < o[i + 1]; ++j)
                if (MAX ? v[j] > v[best] : v[j] < v[best]) best = j;
            r[i] = best - o[i];
        }
    }
    return out;
}

// ak.argsort(x, axis=1, stable=True) per row: the local indices of each row in value order, ties in their original
// order, NaN first in both directions (awkward 2.9's order); insertion sort for the short rows of object collections,
// std::stable_sort beyond 32 objects. Returns the flat indices (the offsets are the input's, from 0)
template <typename T>
bool before(T a, T b, bool descending) {  // strict "a goes before b"
    if constexpr (std::is_floating_point_v<T>) {
        const bool na = a != a, nb_ = b != b;
        if (na || nb_) return na && !nb_;
    }
    return descending ? a > b : a < b;
}

template <typename T>
Out<i64> argsort_rows(carray<i64> offsets, carray<T> data, pybool descending_) {
    const bool descending = descending_;
    const i64 rows = offsets.size() - 1;
    const i64 *o = offsets.data();
    const T *v = data.data();
    if (rows >= 0 && o[rows] > data.size()) throw nb::value_error("offsets beyond the contents");
    const i64 total = rows >= 0 ? o[rows] - o[0] : 0;
    i64 *r;
    auto out = new_array<i64>(total, &r);
    {
        nb::gil_scoped_release release;
        std::vector<i64> buf;
        for (i64 i = 0; i < rows; ++i) {
            const T *x = v + o[i];
            const i64 n = o[i + 1] - o[i];
            i64 *idx = r + (o[i] - o[0]);
            for (i64 k = 0; k < n; ++k) idx[k] = k;
            if (n <= 32) {
                for (i64 k = 1; k < n; ++k) {  // stable insertion sort
                    const i64 cur = idx[k];
                    i64 j = k;
                    while (j > 0 && before(x[cur], x[idx[j - 1]], descending)) {
                        idx[j] = idx[j - 1];
                        --j;
                    }
                    idx[j] = cur;
                }
            } else {
                std::stable_sort(idx, idx + n, [&](i64 a, i64 b) { return before(x[a], x[b], descending); });
            }
        }
    }
    return out;
}

// the flat source positions of x[i] (as index_rows, IndexError on an out-of-range position): computed once for an index
// applied to several fields of a collection, which are then plain gathers
Out<i64> index_flat(carray<i64> ox, carray<i64> oi, carray<i64> pos) {
    const i64 rows = ox.size() - 1;
    if (oi.size() != rows + 1) throw nb::value_error("index and array of different lengths");
    if (oi.data()[rows] != pos.size()) throw nb::value_error("index offsets and positions do not match");
    const i64 *a = ox.data(), *b = oi.data(), *p = pos.data();
    i64 *r;
    auto out = new_array<i64>(pos.size(), &r);
    std::uint64_t oob = 0;
    {
        nb::gil_scoped_release release;
        for (i64 i = 0; i < rows; ++i) {
            const i64 base = a[i], n = a[i + 1] - a[i];
            for (i64 j = b[i]; j < b[i + 1]; ++j) {
                const i64 q = p[j] + (p[j] < 0 ? n : 0);
                const bool ok = static_cast<std::uint64_t>(q) < static_cast<std::uint64_t>(n);
                oob |= !ok;
                r[j] = base + q;
            }
        }
    }
    if (oob) throw nb::index_error("jagged index out of range of its row");
    return out;
}

// x[i] for the jagged (ox, dx) and a jagged integer index (oi, pos) of positions inside each row (negative from the
// end): the flat contents (offsets oi); IndexError where a position is out of its row
nb::object index_rows(carray<i64> ox, hep::anyarray dx_, carray<i64> oi, carray<i64> pos) {
    const Flat dx = flat1d(dx_);
    const i64 isz = dx.itemsize;
    const i64 rows = ox.size() - 1;
    if (oi.size() != rows + 1) throw nb::value_error("index and array of different lengths");
    if (oi.data()[rows] != pos.size()) throw nb::value_error("index offsets and positions do not match");
    const i64 *a = ox.data(), *b = oi.data(), *p = pos.data();
    const Flat out = empty_like(dx, pos.size());
    const char *src = dx.ptr;
    char *dst = out.ptr;
    bool bad = false;
    if (pos.size() && !dx.n) bad = true;  // positions into rows that are all empty
    if (!bad) {
        nb::gil_scoped_release release;
        // branch-free: negative positions wrapped arithmetically, the bounds folded into one flag checked at the end
        // (an out-of-range element reads element 0 meanwhile, never outside the array)
        by_size(isz, [&](auto B) {
            constexpr i64 S = decltype(B)::value;
            using U = std::conditional_t<S == 1, std::uint8_t, std::conditional_t<S == 2, std::uint16_t,
                      std::conditional_t<S == 4, std::uint32_t, std::uint64_t>>>;
            const U *from = reinterpret_cast<const U *>(src);
            U *to = reinterpret_cast<U *>(dst);
            std::uint64_t oob = 0;
            for (i64 i = 0; i < rows; ++i) {
                const i64 base = a[i], n = a[i + 1] - a[i];
                for (i64 j = b[i]; j < b[i + 1]; ++j) {
                    const i64 q = p[j] + (p[j] < 0 ? n : 0);
                    const bool ok = static_cast<std::uint64_t>(q) < static_cast<std::uint64_t>(n);
                    oob |= !ok;
                    U v;
                    std::memcpy(&v, from + (ok ? base + q : 0), S);  // unaligned-safe typed load
                    std::memcpy(to + j, &v, S);
                }
            }
            bad = oob != 0;
        });
    }
    if (bad) throw nb::index_error("jagged index out of range of its row");
    return out.a;
}

// np.repeat(values, counts) for 1-d values of any dtype
nb::object repeat(hep::anyarray values_, carray<i64> counts) {
    const Flat values = flat1d(values_);
    const i64 isz = values.itemsize;
    const i64 n = values.n;
    if (counts.size() != n) throw nb::value_error("values and counts of different lengths");
    const i64 *c = counts.data();
    i64 total = 0;
    for (i64 i = 0; i < n; ++i) {
        if (c[i] < 0) throw nb::value_error("negative count");
        total += c[i];
    }
    const Flat out = empty_like(values, total);
    const char *src = values.ptr;
    char *dst = out.ptr;
    {
        nb::gil_scoped_release release;
        by_size(isz, [&](auto B) {
            constexpr i64 S = decltype(B)::value;
            for (i64 i = 0; i < n; ++i)
                for (i64 k = 0; k < c[i]; ++k, dst += S) std::memcpy(dst, src + i * S, S);
        });
    }
    return out.a;
}

// per row (counts objects each, in order): whether any of its flags is true
Out<bool> segment_any(carray<bool> flags, carray<i64> counts) {
    const i64 n = counts.size();
    const i64 *c = counts.data();
    const bool *f = flags.data();
    i64 total = 0;
    for (i64 i = 0; i < n; ++i) total += c[i];
    if (total != flags.size()) throw nb::value_error("counts do not add up to the number of flags");
    bool *r;
    auto out = new_array<bool>(n, &r);
    {
        nb::gil_scoped_release release;
        i64 j = 0;
        for (i64 i = 0; i < n; ++i) {
            bool any = false;
            for (const i64 e = j + c[i]; j < e; ++j) any |= f[j];
            r[i] = any;
        }
    }
    return out;
}

// m.def with every argument accepting None (as pybind11, which hands None to the casters: a bool parameter reads it
// as False, an array parameter as numpy.asarray(None, dtype)); positional only, as before (no argument names)
template <typename>
auto none_arg() {  // auto: nanobind >= 2.11 types the flags (arg_t<...>), older ones return nb::arg
    return nb::arg().none();
}

template <typename R, typename... Args>
void def(nb::module_ &m, const char *name, R (*f)(Args...)) {
    m.def(name, f, none_arg<Args>()...);
}

void akstream::init_hep(nb::module_ m) {
    m.doc() = "akstream.hep event loops (C++)";
    def(m, "gather_rows", &gather_rows);
    def(m, "take_rows", &take_rows);
    def(m, "combine_rows", &combine_rows);
    def(m, "mask_rows", &mask_rows);
    def(m, "index_rows", &index_rows);
    def(m, "index_flat", &index_flat);
    // argsort_rows_<dtype>: one name per dtype (akstream.jagged picks it; no conversions between overloads)
    def(m, "argsort_rows_f4", &argsort_rows<float>);
    def(m, "argsort_rows_f8", &argsort_rows<double>);
    def(m, "argsort_rows_i1", &argsort_rows<std::int8_t>);
    def(m, "argsort_rows_u1", &argsort_rows<std::uint8_t>);
    def(m, "argsort_rows_i2", &argsort_rows<std::int16_t>);
    def(m, "argsort_rows_u2", &argsort_rows<std::uint16_t>);
    def(m, "argsort_rows_i4", &argsort_rows<std::int32_t>);
    def(m, "argsort_rows_u4", &argsort_rows<std::uint32_t>);
    def(m, "argsort_rows_i8", &argsort_rows<i64>);
    def(m, "argsort_rows_u8", &argsort_rows<std::uint64_t>);
    def(m, "repeat", &repeat);
    def(m, "firsts_index", &firsts_index);
    def(m, "local_index", &local_index);
    def(m, "combinations2", &combinations2);
    // one overload per dtype: akstream.jagged calls them only with these dtypes (never with a converting cast)
#define AKSTREAM_ARG_EXTREME(T)                                  \
    def(m, "argmax_rows", &arg_extreme<T, true>);                 \
    def(m, "argmin_rows", &arg_extreme<T, false>);
    AKSTREAM_ARG_EXTREME(float)
    AKSTREAM_ARG_EXTREME(double)
    AKSTREAM_ARG_EXTREME(std::int8_t)
    AKSTREAM_ARG_EXTREME(std::uint8_t)
    AKSTREAM_ARG_EXTREME(std::int16_t)
    AKSTREAM_ARG_EXTREME(std::uint16_t)
    AKSTREAM_ARG_EXTREME(std::int32_t)
    AKSTREAM_ARG_EXTREME(std::uint32_t)
    AKSTREAM_ARG_EXTREME(i64)
    AKSTREAM_ARG_EXTREME(std::uint64_t)
#undef AKSTREAM_ARG_EXTREME
    // fill_index_<content>_<result>: one name per dtype pair (no overload resolution between conversions)
    def(m, "fill_index_f4_f4", &fill_index<float, float>);
    def(m, "fill_index_f4_f8", &fill_index<float, double>);
    def(m, "fill_index_f8_f8", &fill_index<double, double>);
    def(m, "fill_index_i4_i4", &fill_index<std::int32_t, std::int32_t>);
    def(m, "fill_index_i4_i8", &fill_index<std::int32_t, i64>);
    def(m, "fill_index_i4_f8", &fill_index<std::int32_t, double>);
    def(m, "fill_index_i8_i8", &fill_index<i64, i64>);
    def(m, "fill_index_i8_f8", &fill_index<i64, double>);
    def(m, "segment_any", &segment_any);
    def(m, "segment_sum", &segment_sum<float>);
    def(m, "segment_sum", &segment_sum<double>);
    def(m, "segment_sum", &segment_sum<i64>);
    def(m, "select_sort", &select_sort<float>);
    def(m, "select_sort", &select_sort<double>);
    def(m, "select_sort", &select_sort<i64>);
    def(m, "max_mass_pair", &max_mass_pair);
    def(m, "match_dr", &match_dr);
    def(m, "ancestor", &ancestor);
    def(m, "best_pair", &best_pair);
    def(m, "cos", &libm1<cos_>);
    def(m, "sin", &libm1<sin_>);
    def(m, "sinh", &libm1<sinh_>);
    def(m, "cosh", &libm1<cosh_>);
    def(m, "log", &libm1<log_>);
    def(m, "atan2", &libm2<atan2_>);
    def(m, "hypot", &libm2<hypot_>);
    def(m, "exp", &libm1<exp_>);
    def(m, "pow", &libm2<pow_>);
    def(m, "p4_cartesian", &p4_cartesian);
    def(m, "p4_mass", &p4_mass);
    def(m, "p4_angles", &p4_angles);
    def(m, "collins_soper", &collins_soper);
}
