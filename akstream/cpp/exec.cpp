// akstream._core.exec: the block interpreter of fused element-wise groups (akstream/fuse.py).
//
// A Program is a list of instructions over slots. A slot is an input array, a constant (stride 0), a temporary block
// buffer, or an output array. The rows are processed BLOCK at a time: every instruction runs on one block before the
// next block starts, so the intermediates of a group stay in cache and no full-length temporary is allocated.
//
// The arithmetic is numpy's own: a ufunc instruction calls the inner loop that numpy registered for that ufunc and
// type signature (PyUFuncObject->functions[i]), the same function numpy calls, so the results are bit-identical to the
// numpy expression on any CPU (including numpy's own SIMD float32 sin / cos and its AVX-512 paths). Casts and
// np.where are written here: they are exact operations (C conversions, a select), as numpy's.
#include "common.h"

#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/string.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/ndarraytypes.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>


namespace {

// dtype codes (fuse.py DTYPE_CODES)
enum Code { B1, I8, U8, I16, U16, I32, U32, I64, U64, F32, F64, NCODES };

enum SlotKind { INPUT = 0, CONST = 1, TEMP = 2, OUTPUT = 3 };
enum Op { UFUNC = 0, CAST = 1, WHERE = 2 };

struct Slot {
    int kind, index, itemsize;
    std::vector<char> value;  // CONST: one element
};

struct Instr {
    int op;
    PyUFuncGenericFunction fn = nullptr;
    void* data = nullptr;
    std::vector<int> slots;  // UFUNC: inputs then outputs; CAST: src, dst; WHERE: cond, a, b, out
    int a = 0, b = 0;        // CAST: src code, dst code; WHERE: itemsize
};

// ---------------------------------------------------------------- casts (C conversions, as numpy's)
template <typename S, typename D>
void cast_loop(const char* s, npy_intp ss, char* d, npy_intp n) {
    for (npy_intp i = 0; i < n; ++i) {
        S v;
        std::memcpy(&v, s + i * ss, sizeof(S));
        D o;
        if constexpr (std::is_same_v<D, npy_bool>) o = (v != 0);
        else o = static_cast<D>(v);
        std::memcpy(d + i * sizeof(D), &o, sizeof(D));
    }
}

using CastFn = void (*)(const char*, npy_intp, char*, npy_intp);

template <typename S>
CastFn cast_to(int dst) {
    switch (dst) {
        case B1: return cast_loop<S, npy_bool>;
        case I8: return cast_loop<S, int8_t>;
        case U8: return cast_loop<S, uint8_t>;
        case I16: return cast_loop<S, int16_t>;
        case U16: return cast_loop<S, uint16_t>;
        case I32: return cast_loop<S, int32_t>;
        case U32: return cast_loop<S, uint32_t>;
        case I64: return cast_loop<S, int64_t>;
        case U64: return cast_loop<S, uint64_t>;
        case F32: return cast_loop<S, float>;
        case F64: return cast_loop<S, double>;
    }
    throw std::runtime_error("bad dtype code");
}

CastFn cast_fn(int src, int dst) {
    switch (src) {
        case B1: return cast_to<npy_bool>(dst);
        case I8: return cast_to<int8_t>(dst);
        case U8: return cast_to<uint8_t>(dst);
        case I16: return cast_to<int16_t>(dst);
        case U16: return cast_to<uint16_t>(dst);
        case I32: return cast_to<int32_t>(dst);
        case U32: return cast_to<uint32_t>(dst);
        case I64: return cast_to<int64_t>(dst);
        case U64: return cast_to<uint64_t>(dst);
        case F32: return cast_to<float>(dst);
        case F64: return cast_to<double>(dst);
    }
    throw std::runtime_error("bad dtype code");
}

// ---------------------------------------------------------------- np.where (condition already bool)
template <typename T>
void where_loop(const char* c, npy_intp cs, const char* a, npy_intp as, const char* b, npy_intp bs, char* o,
                npy_intp n) {
    for (npy_intp i = 0; i < n; ++i) {
        const char* src = c[i * cs] ? a + i * as : b + i * bs;
        std::memcpy(o + i * sizeof(T), src, sizeof(T));
    }
}

class Program {
  public:
    Program(const std::vector<std::tuple<int, int, int, nb::bytes>>& slots,
            const std::vector<std::tuple<int, nb::object, int, std::vector<int>, int, int>>& instrs, int ntemps,
            int block)
        : ntemps_(ntemps), block_(block) {
        for (auto& [kind, index, itemsize, value] : slots) {
            Slot s{kind, index, itemsize, {}};
            if (kind == CONST) {
                s.value.assign(value.c_str(), value.c_str() + value.size());
                if ((int)s.value.size() != itemsize) throw std::invalid_argument("constant size");
            }
            if (kind == INPUT) ninputs_ = std::max(ninputs_, index + 1);
            if (kind == OUTPUT) noutputs_ = std::max(noutputs_, index + 1);
            slots_.push_back(std::move(s));
        }
        for (auto& [op, ufunc, loop, sl, a, b] : instrs) {
            Instr in;
            in.op = op;
            in.slots = sl;
            in.a = a;
            in.b = b;
            for (int s : sl)
                if (s < 0 || s >= (int)slots_.size()) throw std::invalid_argument("slot out of range");
            if (op == UFUNC) {
                auto* u = reinterpret_cast<PyUFuncObject*>(ufunc.ptr());
                if (loop < 0 || loop >= u->ntypes || (int)sl.size() != u->nin + u->nout)
                    throw std::invalid_argument("bad ufunc loop");
                in.fn = u->functions[loop];
                in.data = u->data ? u->data[loop] : nullptr;
                if (!in.fn) throw std::invalid_argument("ufunc loop without a function");
                ufuncs_.push_back(ufunc);  // keep the ufunc (and its loop table) alive
            } else if (op == CAST) {
                if (sl.size() != 2) throw std::invalid_argument("cast: 2 slots");
                casts_.push_back(cast_fn(a, b));
            } else if (op == WHERE) {
                if (sl.size() != 4 || (a != 1 && a != 2 && a != 4 && a != 8)) throw std::invalid_argument("where");
            } else {
                throw std::invalid_argument("bad op");
            }
            instrs_.push_back(std::move(in));
        }
    }

    // inputs / outputs: contiguous 1-d arrays of n rows (dtypes as compiled; checked by fuse.py)
    void run(const std::vector<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>& inputs,
             const std::vector<nb::ndarray<nb::c_contig, nb::device::cpu>>& outputs, int64_t n, int threads) {
        if ((int)inputs.size() != ninputs_ || (int)outputs.size() != noutputs_)
            throw std::invalid_argument("wrong number of inputs / outputs");
        std::vector<const char*> in_ptr;
        std::vector<char*> out_ptr;
        for (auto& a : inputs) {
            if (a.ndim() != 1 || (int64_t)a.shape(0) != n) throw std::invalid_argument("input length");
            in_ptr.push_back(static_cast<const char*>(a.data()));
        }
        for (auto& a : outputs) {
            if (a.ndim() != 1 || (int64_t)a.shape(0) != n) throw std::invalid_argument("output length");
            out_ptr.push_back(static_cast<char*>(a.data()));
        }
        nb::gil_scoped_release release;
        const int64_t nblocks = (n + block_ - 1) / block_;
        int nt = std::max(1, std::min<int>(threads, (int)nblocks));
        if (nt == 1) {
            run_blocks(in_ptr, out_ptr, n, 0, nblocks);
            return;
        }
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            int64_t b0 = nblocks * t / nt, b1 = nblocks * (t + 1) / nt;
            pool.emplace_back([&, b0, b1] { run_blocks(in_ptr, out_ptr, n, b0, b1); });
        }
        for (auto& th : pool) th.join();
    }

    int block() const { return block_; }
    size_t ninstrs() const { return instrs_.size(); }

  private:
    void run_blocks(const std::vector<const char*>& in_ptr, const std::vector<char*>& out_ptr, int64_t n, int64_t b0,
                    int64_t b1) const {
        // one temporary buffer per temp id, 8 bytes per element, 64-byte aligned
        const size_t tbytes = (size_t)block_ * 8;
        char* pool = static_cast<char*>(std::aligned_alloc(64, std::max<size_t>(64, tbytes * std::max(ntemps_, 1))));
        if (!pool) throw std::bad_alloc();
        std::vector<char*> ptr(slots_.size());
        std::vector<npy_intp> step(slots_.size());
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            step[i] = s.kind == CONST ? 0 : s.itemsize;
            if (s.kind == CONST) ptr[i] = const_cast<char*>(s.value.data());
            if (s.kind == TEMP) ptr[i] = pool + tbytes * s.index;
        }
        std::vector<char*> args;
        std::vector<npy_intp> steps;
        for (int64_t blk = b0; blk < b1; ++blk) {
            const int64_t start = blk * block_;
            const npy_intp len = (npy_intp)std::min<int64_t>(block_, n - start);
            for (size_t i = 0; i < slots_.size(); ++i) {
                const Slot& s = slots_[i];
                if (s.kind == INPUT) ptr[i] = const_cast<char*>(in_ptr[s.index]) + start * s.itemsize;
                else if (s.kind == OUTPUT) ptr[i] = out_ptr[s.index] + start * s.itemsize;
            }
            size_t ci = 0;
            for (const Instr& in : instrs_) {
                switch (in.op) {
                    case UFUNC: {
                        args.resize(in.slots.size());
                        steps.resize(in.slots.size());
                        for (size_t k = 0; k < in.slots.size(); ++k) {
                            args[k] = ptr[in.slots[k]];
                            steps[k] = step[in.slots[k]];
                        }
                        npy_intp dims[1] = {len};
                        in.fn(args.data(), dims, steps.data(), in.data);
                        break;
                    }
                    case CAST:
                        casts_[ci++](ptr[in.slots[0]], step[in.slots[0]], ptr[in.slots[1]], len);
                        break;
                    case WHERE: {
                        const int* s = in.slots.data();
                        auto f = in.a == 1 ? where_loop<uint8_t>
                                 : in.a == 2 ? where_loop<uint16_t>
                                 : in.a == 4 ? where_loop<uint32_t>
                                             : where_loop<uint64_t>;
                        f(ptr[s[0]], step[s[0]], ptr[s[1]], step[s[1]], ptr[s[2]], step[s[2]], ptr[s[3]], len);
                        break;
                    }
                }
            }
        }
        std::free(pool);
    }

    std::vector<Slot> slots_;
    std::vector<Instr> instrs_;
    std::vector<CastFn> casts_;
    std::vector<nb::object> ufuncs_;
    int ntemps_, block_;
    int ninputs_ = 0, noutputs_ = 0;
};

}  // namespace

void akstream::init_exec(nb::module_ m) {
    m.doc() = "the block interpreter of akstream's fused element-wise groups (numpy's own ufunc inner loops)";
    nb::class_<Program>(m, "Program")
        .def(nb::init<const std::vector<std::tuple<int, int, int, nb::bytes>>&,
                      const std::vector<std::tuple<int, nb::object, int, std::vector<int>, int, int>>&, int, int>(),
             nb::arg("slots"), nb::arg("instrs"), nb::arg("ntemps"), nb::arg("block"))
        .def("run", &Program::run, nb::arg("inputs"), nb::arg("outputs"), nb::arg("n"), nb::arg("threads") = 1)
        .def_prop_ro("block", &Program::block)
        .def_prop_ro("ninstrs", &Program::ninstrs);
}
